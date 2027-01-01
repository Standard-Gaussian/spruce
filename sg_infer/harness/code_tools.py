"""Typed, surgical code intelligence and verification tools for long-horizon SWE agents.

Eliminates brittle raw-bash ``sed``/``grep`` editing and unbounded log dumps by providing:
- ``build_repo_map``: Fast Python ``ast`` + multi-language regex symbol map ranked by
  import/reference centrality and strictly bounded to ``max_tokens``.
- ``find_symbol`` & ``read_symbol``: Bounded AST/regex symbol lookup, cross-file reference
  search, and line-numbered symbol/span reads that never blow up working context.
- ``edit_hunk``: Atomic search-and-replace with exact uniqueness checking, optional symbol
  scoping, unified diff preview, and instant Python/JSON/YAML/TOML syntax validation & rollback.
- ``run_scoped_tests``: Safe process-group-isolated test execution returning structured
  ``{passed, exit_code, failing_tests, compact_traceback}`` while archiving full raw logs
  behind an addressable ``trace_ref_id`` for lossless ``unfold_trace(...)`` retrieval.
"""

from __future__ import annotations

import ast
import difflib
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import tomllib
import uuid
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

try:
    import yaml as _yaml
except Exception:  # pragma: no cover - optional runtime fallback
    _yaml = None

# ---------------------------------------------------------------------------
# Constants & Exceptions
# ---------------------------------------------------------------------------

DEFAULT_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        ".tox",
        ".eggs",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "node_modules",
        "dist",
        "build",
        ".sg_trace_logs",
    }
)

DEFAULT_CODE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".py",
        ".pyi",
        ".js",
        ".jsx",
        ".ts",
        ".tsx",
        ".go",
        ".rs",
        ".c",
        ".h",
        ".cc",
        ".cpp",
        ".hpp",
        ".metal",
        ".sh",
        ".sql",
        ".json",
        ".yaml",
        ".yml",
        ".toml",
    }
)

_SHELL_META_RE = re.compile(r"[|&;<>()$`]")
_LINE_RANGE_RE = re.compile(r"^\s*[Ll]?(\d+)\s*(?:[-:]\s*[Ll]?(\d+))?\s*$")
_PY_REGEX_DEF_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<kind>async\s+def|def|class)\s+(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*(?P<sig>[^:\n]*)"
)
_GENERIC_REGEX_DEF_RE = re.compile(
    r"^(?P<indent>[ \t]*)"
    r"(?:export\s+)?(?:default\s+)?(?:pub(?:\([^)]*\))?\s+)?"
    r"(?:async\s+)?(?P<kind>function|class|interface|struct|enum|trait|fn|func|type)\s+"
    r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)(?P<sig>[^\n{;]*)"
)
_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_PYTEST_FAILED_RE = re.compile(r"^(?:FAILED|ERROR)\s+([^\s]+)")
_UNITTEST_FAILED_RE = re.compile(r"^(?:FAIL|ERROR):\s+([A-Za-z0-9_.\-() ]+)")
_PYTEST_SUMMARY_COUNT_RE = re.compile(r"(\d+)\s+(passed|failed|error|errors|skipped|xfailed|xpassed)\b")


class CodeToolError(Exception):
    """Base error for ``code_tools`` operations."""


class CodeToolBoundaryError(CodeToolError, PermissionError):
    """Raised when a requested path attempts to escape ``repo_root``."""


# ---------------------------------------------------------------------------
# Path Safety, Token Estimation & Syntax Validation
# ---------------------------------------------------------------------------


def estimate_tokens(text: str) -> int:
    """Fast deterministic token estimator (~4 chars/token, matching BPE averages on code)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def resolve_repo_path(repo_root: str | Path, path: str | Path) -> Path:
    """Resolve ``path`` strictly inside ``repo_root`` (blocks ``..`` and symlink escapes)."""
    root = Path(repo_root).resolve()
    raw = Path(path)
    candidate = raw.resolve() if raw.is_absolute() else (root / raw).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise CodeToolBoundaryError(
            f"Path {str(path)!r} escapes repository root {str(root)!r}."
        ) from exc
    return candidate


def _rel_posix(repo_root: Path, file_path: Path) -> str:
    return file_path.resolve().relative_to(repo_root.resolve()).as_posix()


def validate_syntax(path: str | Path, content: str) -> tuple[bool, str | None]:
    """Validate Python, JSON, YAML, or TOML syntax instantaneously in memory.

    Returns ``(True, None)`` when valid (or for extensions without a built-in validator),
    or ``(False, diagnostic_message)`` with exact line/column context on syntax error.
    """
    suffix = Path(path).suffix.lower()
    if suffix == ".py":
        try:
            ast.parse(content, filename=str(path))
            return True, None
        except SyntaxError as exc:
            lineno = exc.lineno or 1
            col = exc.offset or 1
            line_hint = f" ({exc.text.strip()!r})" if exc.text else ""
            return False, f"Python SyntaxError at {path}:{lineno}:{col}: {exc.msg}{line_hint}"

    if suffix == ".json":
        try:
            json.loads(content)
            return True, None
        except json.JSONDecodeError as exc:
            return False, f"JSONDecodeError at {path}:{exc.lineno}:{exc.colno}: {exc.msg}"

    if suffix in (".yaml", ".yml"):
        if _yaml is not None:
            try:
                _yaml.safe_load(content)
                return True, None
            except Exception as exc:
                mark = getattr(exc, "problem_mark", None)
                if mark is not None:
                    return (
                        False,
                        f"YAMLError at {path}:{mark.line + 1}:{mark.column + 1}: {exc}",
                    )
                return False, f"YAMLError in {path}: {exc}"
        # Minimal fallback structural validation if PyYAML is absent
        for idx, line in enumerate(content.splitlines(), start=1):
            if "\t" in line and line.lstrip().startswith("\t"):
                return False, f"YAMLError at {path}:{idx}: leading tab indentation is invalid YAML"
        return True, None

    if suffix == ".toml":
        try:
            tomllib.loads(content)
            return True, None
        except tomllib.TOMLDecodeError as exc:
            return False, f"TOMLDecodeError in {path}: {exc}"

    return True, None


def _atomic_write_text(target: Path, content: str) -> None:
    """Atomically write UTF-8 text via sibling temp file + ``os.replace`` preserving mode."""
    target.parent.mkdir(parents=True, exist_ok=True)
    mode: int | None = None
    if target.exists():
        try:
            mode = target.stat().st_mode
        except OSError:
            mode = None

    tmp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_name = handle.name
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        if mode is not None:
            try:
                os.chmod(tmp_name, mode)
            except OSError:
                pass
        os.replace(tmp_name, target)
    except Exception:
        if tmp_name is not None:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
        raise


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Trace Log Store (Addressable Raw Logs for ReFold `unfold_trace`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TraceRecord:
    """Metadata and content handle for an archived raw tool/test log."""

    ref_id: str
    label: str
    char_count: int
    line_count: int
    created_at: float
    file_path: str | None = None


class TraceLogStore:
    """Addressable in-memory (and optionally disk-backed) raw trace archive for ``unfold_trace``."""

    def __init__(self, log_dir: str | Path | None = None) -> None:
        self._log_dir = Path(log_dir).resolve() if log_dir is not None else None
        if self._log_dir is not None:
            self._log_dir.mkdir(parents=True, exist_ok=True)
        self._entries: dict[str, str] = {}
        self._records: dict[str, TraceRecord] = {}

    def save(
        self,
        raw_text: str,
        *,
        label: str = "test_log",
        ref_id: str | None = None,
    ) -> TraceRecord:
        rid = ref_id or f"trace://{label}_{uuid.uuid4().hex[:10]}"
        self._entries[rid] = raw_text
        file_path_str: str | None = None
        if self._log_dir is not None:
            safe_name = re.sub(r"[^A-Za-z0-9_.\-]+", "_", rid.replace("trace://", "")) + ".log"
            out_path = self._log_dir / safe_name
            out_path.write_text(raw_text, encoding="utf-8")
            file_path_str = str(out_path)
        rec = TraceRecord(
            ref_id=rid,
            label=label,
            char_count=len(raw_text),
            line_count=raw_text.count("\n") + (1 if raw_text else 0),
            created_at=time.time(),
            file_path=file_path_str,
        )
        self._records[rid] = rec
        return rec

    def has(self, ref_id: str) -> bool:
        return ref_id in self._entries

    def get(self, ref_id: str) -> str:
        if ref_id not in self._entries:
            raise KeyError(f"Unknown trace ref_id: {ref_id!r}")
        return self._entries[ref_id]

    def get_record(self, ref_id: str) -> TraceRecord:
        if ref_id not in self._records:
            raise KeyError(f"Unknown trace ref_id: {ref_id!r}")
        return self._records[ref_id]

    def list_refs(self) -> list[str]:
        return list(self._records.keys())


# ---------------------------------------------------------------------------
# Structured Result Types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SymbolInfo:
    """Extracted source symbol with signature and 1-indexed inclusive line range."""

    name: str
    qualname: str
    kind: str
    path: str
    start_line: int
    end_line: int
    signature: str = ""
    docstring: str = ""
    decorators: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SymbolReference:
    """Single cross-file or local reference to a symbol."""

    name: str
    path: str
    line: int
    col: int
    snippet: str
    ref_kind: str = "name"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FileMapEntry:
    """Per-file repository map entry ranked by centrality."""

    path: str
    language: str
    line_count: int
    centrality: float
    imports: tuple[str, ...] = ()
    symbols: tuple[SymbolInfo, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "language": self.language,
            "line_count": self.line_count,
            "centrality": round(self.centrality, 4),
            "imports": list(self.imports),
            "symbols": [s.to_dict() for s in self.symbols],
        }


@dataclass(frozen=True)
class RepoMapResult:
    """Bounded AST + regex repository map ranked by import/reference centrality."""

    repo_root: str
    rendered: str
    files: tuple[FileMapEntry, ...]
    symbols: tuple[SymbolInfo, ...]
    centrality: dict[str, float]
    total_files_scanned: int
    included_files: int
    estimated_tokens: int
    max_tokens: int
    truncated: bool

    def __str__(self) -> str:
        return self.rendered

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo_root": self.repo_root,
            "rendered": self.rendered,
            "total_files_scanned": self.total_files_scanned,
            "included_files": self.included_files,
            "estimated_tokens": self.estimated_tokens,
            "max_tokens": self.max_tokens,
            "truncated": self.truncated,
            "centrality": {k: round(v, 4) for k, v in self.centrality.items()},
            "files": [f.to_dict() for f in self.files],
        }


@dataclass(frozen=True)
class SymbolSearchResult:
    """Result of ``find_symbol`` with AST definitions and references."""

    query: str
    definitions: tuple[SymbolInfo, ...]
    references: tuple[SymbolReference, ...]
    rendered: str
    truncated: bool = False

    def __str__(self) -> str:
        return self.rendered

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "definitions": [d.to_dict() for d in self.definitions],
            "references": [r.to_dict() for r in self.references],
            "rendered": self.rendered,
            "truncated": self.truncated,
        }


@dataclass(frozen=True)
class ReadSymbolResult:
    """Bounded line-numbered code span returned by ``read_symbol``."""

    ok: bool
    path: str
    symbol: str | None
    start_line: int
    end_line: int
    total_lines: int
    content: str
    numbered_content: str
    truncated: bool = False
    error: str | None = None

    def __str__(self) -> str:
        if not self.ok:
            return f"ERROR ({self.path}): {self.error}"
        header = f"{self.path}:{self.start_line}-{self.end_line} (total {self.total_lines} lines)"
        if self.symbol:
            header += f" [symbol={self.symbol}]"
        if self.truncated:
            header += " [truncated]"
        return f"{header}\n{self.numbered_content}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EditHunkResult:
    """Structured result of atomic ``edit_hunk`` with diff preview & syntax status."""

    ok: bool
    path: str
    applied: bool
    rolled_back: bool
    diff_preview: str = ""
    lines_added: int = 0
    lines_removed: int = 0
    syntax_valid: bool = True
    syntax_error: str | None = None
    error: str | None = None
    match_lines: tuple[int, ...] = ()
    sha256_before: str = ""
    sha256_after: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ScopedTestResult:
    """Structured, bounded test execution output with addressable raw-log reference."""

    passed: bool
    exit_code: int
    timed_out: bool
    duration_s: float
    failing_tests: tuple[str, ...]
    passed_count: int
    failed_count: int
    error_count: int
    compact_traceback: str
    raw_log_chars: int
    trace_ref_id: str
    raw_log_path: str | None = None
    command: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "exit_code": self.exit_code,
            "timed_out": self.timed_out,
            "duration_s": round(self.duration_s, 4),
            "failing_tests": list(self.failing_tests),
            "passed_count": self.passed_count,
            "failed_count": self.failed_count,
            "error_count": self.error_count,
            "compact_traceback": self.compact_traceback,
            "raw_log_chars": self.raw_log_chars,
            "trace_ref_id": self.trace_ref_id,
            "raw_log_path": self.raw_log_path,
            "command": self.command,
        }


# ---------------------------------------------------------------------------
# AST & Regex Extraction Helpers
# ---------------------------------------------------------------------------


def _iter_repo_files(
    repo_root: Path,
    *,
    max_files: int = 200,
    include_extensions: frozenset[str] = DEFAULT_CODE_EXTENSIONS,
    skip_dirs: frozenset[str] = DEFAULT_SKIP_DIRS,
) -> list[Path]:
    """Deterministically walk ``repo_root`` collecting source files up to ``max_files``."""
    root = repo_root.resolve()
    collected: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if d not in skip_dirs and not d.startswith(".git")
        )
        for fname in sorted(filenames):
            fpath = Path(dirpath) / fname
            if fpath.is_symlink():
                # Guard against escaping symlinks
                try:
                    fpath.resolve().relative_to(root)
                except ValueError:
                    continue
            if include_extensions and fpath.suffix.lower() not in include_extensions:
                continue
            try:
                if fpath.stat().st_size > 1_500_000:
                    continue
            except OSError:
                continue
            collected.append(fpath)
            if len(collected) >= max_files:
                return collected
    return collected


def _format_py_func_sig(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    prefix = "async def " if isinstance(node, ast.AsyncFunctionDef) else "def "
    try:
        args_src = ast.unparse(node.args)
    except Exception:
        args_src = "..."
    ret_src = ""
    if node.returns is not None:
        try:
            ret_src = f" -> {ast.unparse(node.returns)}"
        except Exception:
            ret_src = ""
    sig = f"{prefix}{node.name}({args_src}){ret_src}"
    return sig if len(sig) <= 120 else sig[:117] + "..."


def _format_py_class_sig(node: ast.ClassDef) -> str:
    if node.bases:
        bases: list[str] = []
        for b in node.bases:
            try:
                bases.append(ast.unparse(b))
            except Exception:
                bases.append("...")
        sig = f"class {node.name}({', '.join(bases)})"
    else:
        sig = f"class {node.name}"
    return sig if len(sig) <= 120 else sig[:117] + "..."


def _first_doc_line(node: ast.AST) -> str:
    try:
        doc = ast.get_docstring(node)  # type: ignore[arg-type]
    except Exception:
        return ""
    if not doc:
        return ""
    for line in doc.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped[:100]
    return ""


def _node_start_line(node: ast.AST) -> int:
    start = int(getattr(node, "lineno", 1) or 1)
    decorators = getattr(node, "decorator_list", None) or []
    for dec in decorators:
        dec_ln = getattr(dec, "lineno", None)
        if isinstance(dec_ln, int) and dec_ln < start:
            start = dec_ln
    return start


def _extract_python_ast_file(
    rel_path: str,
    source: str,
) -> tuple[list[SymbolInfo], list[str], Counter[str], bool]:
    """Parse a Python source file with ``ast`` returning ``(symbols, imports, identifier_counts, parsed_ok)``."""
    try:
        tree = ast.parse(source, filename=rel_path)
    except SyntaxError:
        syms, imps, counts = _extract_regex_file(rel_path, source, is_python=True)
        return syms, imps, counts, False

    symbols: list[SymbolInfo] = []
    imports: list[str] = []
    ident_counts: Counter[str] = Counter()

    def _visit_body(body: Sequence[ast.stmt], class_prefix: str | None = None) -> None:
        for stmt in body:
            if isinstance(stmt, ast.ClassDef):
                qual = f"{class_prefix}.{stmt.name}" if class_prefix else stmt.name
                decs = tuple(ast.unparse(d) for d in stmt.decorator_list) if stmt.decorator_list else ()
                symbols.append(
                    SymbolInfo(
                        name=stmt.name,
                        qualname=qual,
                        kind="class",
                        path=rel_path,
                        start_line=_node_start_line(stmt),
                        end_line=int(getattr(stmt, "end_lineno", stmt.lineno) or stmt.lineno),
                        signature=_format_py_class_sig(stmt),
                        docstring=_first_doc_line(stmt),
                        decorators=decs,
                    )
                )
                _visit_body(stmt.body, class_prefix=qual)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qual = f"{class_prefix}.{stmt.name}" if class_prefix else stmt.name
                is_async = isinstance(stmt, ast.AsyncFunctionDef)
                if class_prefix:
                    kind = "async_method" if is_async else "method"
                else:
                    kind = "async_function" if is_async else "function"
                decs = tuple(ast.unparse(d) for d in stmt.decorator_list) if stmt.decorator_list else ()
                symbols.append(
                    SymbolInfo(
                        name=stmt.name,
                        qualname=qual,
                        kind=kind,
                        path=rel_path,
                        start_line=_node_start_line(stmt),
                        end_line=int(getattr(stmt, "end_lineno", stmt.lineno) or stmt.lineno),
                        signature=_format_py_func_sig(stmt),
                        docstring=_first_doc_line(stmt),
                        decorators=decs,
                    )
                )
            elif isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    imports.append(alias.name)
            elif isinstance(stmt, ast.ImportFrom):
                mod = ("." * int(stmt.level or 0)) + (stmt.module or "")
                if mod:
                    imports.append(mod)
                for alias in stmt.names:
                    if alias.name != "*":
                        ident_counts[alias.name] += 1
                        if stmt.module:
                            imports.append(f"{mod}.{alias.name}")
            elif class_prefix is None and isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if isinstance(target, ast.Name) and target.id.isupper() and len(target.id) >= 2:
                        symbols.append(
                            SymbolInfo(
                                name=target.id,
                                qualname=target.id,
                                kind="constant",
                                path=rel_path,
                                start_line=int(stmt.lineno),
                                end_line=int(getattr(stmt, "end_lineno", stmt.lineno) or stmt.lineno),
                                signature=f"{target.id} = ...",
                            )
                        )
            elif class_prefix is None and isinstance(stmt, ast.AnnAssign):
                if (
                    isinstance(stmt.target, ast.Name)
                    and stmt.target.id.isupper()
                    and len(stmt.target.id) >= 2
                ):
                    symbols.append(
                        SymbolInfo(
                            name=stmt.target.id,
                            qualname=stmt.target.id,
                            kind="constant",
                            path=rel_path,
                            start_line=int(stmt.lineno),
                            end_line=int(getattr(stmt, "end_lineno", stmt.lineno) or stmt.lineno),
                            signature=f"{stmt.target.id}: ...",
                        )
                    )

    _visit_body(tree.body)

    # Walk full AST once for identifier / attribute usage counts (drives centrality ranking)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            ident_counts[node.id] += 1
        elif isinstance(node, ast.Attribute):
            ident_counts[node.attr] += 1

    return symbols, list(dict.fromkeys(imports)), ident_counts, True


def _extract_regex_file(
    rel_path: str,
    source: str,
    *,
    is_python: bool = False,
) -> tuple[list[SymbolInfo], list[str], Counter[str]]:
    """Fast regex fallback for non-Python files or Python files with transient syntax errors."""
    lines = source.splitlines()
    symbols: list[SymbolInfo] = []
    imports: list[str] = []
    ident_counts: Counter[str] = Counter()

    def_re = _PY_REGEX_DEF_RE if is_python else _GENERIC_REGEX_DEF_RE
    current_class: tuple[int, str] | None = None

    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        if is_python:
            if stripped.startswith("import "):
                for part in stripped[len("import ") :].split(","):
                    mod = part.strip().split(" as ")[0].strip()
                    if mod:
                        imports.append(mod)
            elif stripped.startswith("from "):
                m_imp = re.match(r"^from\s+([A-Za-z0-9_.]+)\s+import\s+(.+)$", stripped)
                if m_imp:
                    imports.append(m_imp.group(1))
        else:
            m_js = re.search(r"""(?:from\s+['"]([^'"]+)['"]|require\(\s*['"]([^'"]+)['"]\s*\))""", line)
            if m_js:
                imports.append(m_js.group(1) or m_js.group(2))

        m = def_re.match(line)
        if m:
            indent_len = len(m.group("indent").expandtabs(4))
            raw_kind = " ".join(m.group("kind").split())
            name = m.group("name")
            sig_tail = m.group("sig").strip()
            if current_class is not None and indent_len <= current_class[0]:
                current_class = None

            if raw_kind == "class":
                qual = name
                current_class = (indent_len, name)
                kind = "class"
                sig = f"class {name}{sig_tail}"
            elif raw_kind in ("def", "async def"):
                is_async = raw_kind.startswith("async")
                if current_class is not None and indent_len > current_class[0]:
                    qual = f"{current_class[1]}.{name}"
                    kind = "async_method" if is_async else "method"
                else:
                    qual = name
                    kind = "async_function" if is_async else "function"
                sig = f"{raw_kind} {name}{sig_tail}"
            else:
                qual = name
                kind = raw_kind
                sig = f"{raw_kind} {name}{sig_tail}"

            # Estimate end_line until next same-or-less-indented block
            end_line = idx
            if is_python:
                for j in range(idx + 1, len(lines) + 1):
                    nxt = lines[j - 1]
                    if not nxt.strip() or nxt.lstrip().startswith("#"):
                        continue
                    nxt_indent = len(nxt[: len(nxt) - len(nxt.lstrip())].expandtabs(4))
                    if nxt_indent <= indent_len:
                        break
                    end_line = j
            symbols.append(
                SymbolInfo(
                    name=name,
                    qualname=qual,
                    kind=kind,
                    path=rel_path,
                    start_line=idx,
                    end_line=end_line,
                    signature=sig[:120],
                )
            )

        for tok in _IDENT_RE.findall(line):
            ident_counts[tok] += 1

    return symbols, list(dict.fromkeys(imports)), ident_counts


def _language_for_path(path: Path) -> str:
    ext = path.suffix.lower()
    return {
        ".py": "python",
        ".pyi": "python",
        ".js": "javascript",
        ".jsx": "javascript",
        ".ts": "typescript",
        ".tsx": "typescript",
        ".go": "go",
        ".rs": "rust",
        ".c": "c",
        ".h": "c",
        ".cc": "cpp",
        ".cpp": "cpp",
        ".hpp": "cpp",
        ".metal": "metal",
        ".sh": "shell",
        ".sql": "sql",
        ".json": "json",
        ".yaml": "yaml",
        ".yml": "yaml",
        ".toml": "toml",
    }.get(ext, "text")


def _resolve_import_targets(
    importer_rel: str,
    imports: Sequence[str],
    module_index: Mapping[str, list[str]],
    stem_index: Mapping[str, list[str]],
) -> set[str]:
    """Resolve import specifiers to candidate repo-relative file paths."""
    targets: set[str] = set()
    importer_parts = Path(importer_rel).with_suffix("").parts
    pkg_parts = importer_parts[:-1]

    for spec in imports:
        spec = spec.strip()
        if not spec:
            continue
        if spec.startswith("."):
            dots = len(spec) - len(spec.lstrip("."))
            remainder = spec.lstrip(".")
            up = max(0, dots - 1)
            base_parts = pkg_parts[: len(pkg_parts) - up] if up <= len(pkg_parts) else ()
            mod_parts = list(base_parts) + ([p for p in remainder.split(".") if p] if remainder else [])
            cand_mod = ".".join(mod_parts)
            if cand_mod in module_index:
                targets.update(module_index[cand_mod])
            elif mod_parts:
                # Try stripping trailing imported symbol name (from .foo import Bar -> foo)
                parent_mod = ".".join(mod_parts[:-1])
                if parent_mod in module_index:
                    targets.update(module_index[parent_mod])
            continue

        # Absolute dotted specifier
        parts = [p for p in spec.replace("/", ".").split(".") if p]
        matched = False
        for k in range(len(parts), 0, -1):
            prefix = ".".join(parts[:k])
            if prefix in module_index:
                targets.update(module_index[prefix])
                matched = True
                break
        if not matched and parts:
            stem = parts[-1]
            cands = stem_index.get(stem, [])
            if len(cands) == 1:
                targets.add(cands[0])

    targets.discard(importer_rel)
    return targets


def _is_test_path(rel_path: str) -> bool:
    p = Path(rel_path)
    parts_low = {part.lower() for part in p.parts}
    name_low = p.name.lower()
    return (
        "tests" in parts_low
        or "test" in parts_low
        or name_low.startswith("test_")
        or name_low.endswith("_test.py")
    )


# ---------------------------------------------------------------------------
# 1. build_repo_map
# ---------------------------------------------------------------------------


def build_repo_map(
    repo_root: str | Path,
    max_files: int = 200,
    max_tokens: int = 1500,
    *,
    focus_paths: Sequence[str] | None = None,
    focus_symbols: Sequence[str] | None = None,
    include_extensions: frozenset[str] = DEFAULT_CODE_EXTENSIONS,
    skip_dirs: frozenset[str] = DEFAULT_SKIP_DIRS,
) -> RepoMapResult:
    """Build a compact AST + regex symbol map ranked by import/reference centrality.

    Strictly respects ``max_tokens`` so the rendered map can be pinned into immutable Block 0
    or working context without exhausting small local-model sliding windows.
    """
    root = Path(repo_root).resolve()
    if not root.exists() or not root.is_dir():
        raise CodeToolError(f"Repository root does not exist or is not a directory: {root}")
    if max_files <= 0:
        raise ValueError(f"max_files must be > 0, got {max_files}")
    if max_tokens <= 0:
        raise ValueError(f"max_tokens must be > 0, got {max_tokens}")

    files = _iter_repo_files(
        root,
        max_files=max_files,
        include_extensions=include_extensions,
        skip_dirs=skip_dirs,
    )

    # First pass: parse symbols, imports, and identifier usage per file
    file_symbols: dict[str, list[SymbolInfo]] = {}
    file_imports: dict[str, list[str]] = {}
    file_idents: dict[str, Counter[str]] = {}
    file_lines: dict[str, int] = {}
    file_langs: dict[str, str] = {}
    module_index: dict[str, list[str]] = defaultdict(list)
    stem_index: dict[str, list[str]] = defaultdict(list)
    symbol_definers: dict[str, set[str]] = defaultdict(set)

    for fpath in files:
        rel = _rel_posix(root, fpath)
        try:
            source = fpath.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        file_lines[rel] = source.count("\n") + (1 if source else 0)
        lang = _language_for_path(fpath)
        file_langs[rel] = lang

        if lang == "python":
            syms, imps, idents, _ = _extract_python_ast_file(rel, source)
        else:
            syms, imps, idents = _extract_regex_file(rel, source, is_python=False)

        file_symbols[rel] = syms
        file_imports[rel] = imps
        file_idents[rel] = idents

        # Register module path variants for import resolution
        no_ext = Path(rel).with_suffix("")
        parts = list(no_ext.parts)
        if parts and parts[-1] == "__init__":
            mod_parts = parts[:-1]
        else:
            mod_parts = parts
        if mod_parts:
            for start_idx in range(len(mod_parts)):
                dotted = ".".join(mod_parts[start_idx:])
                module_index[dotted].append(rel)
            stem_index[mod_parts[-1]].append(rel)

        for sym in syms:
            if not sym.name.startswith("_") or sym.name == "__init__":
                symbol_definers[sym.name].add(rel)

    rel_paths = list(file_symbols.keys())
    if not rel_paths:
        empty_render = f"# Repo Map ({root.name})\n(no matching source files found)"
        return RepoMapResult(
            repo_root=str(root),
            rendered=empty_render,
            files=(),
            symbols=(),
            centrality={},
            total_files_scanned=0,
            included_files=0,
            estimated_tokens=estimate_tokens(empty_render),
            max_tokens=max_tokens,
            truncated=False,
        )

    # Build directed import graph + cross-file symbol reference counts
    out_edges: dict[str, set[str]] = {}
    in_degree: Counter[str] = Counter()
    for rel in rel_paths:
        targets = _resolve_import_targets(rel, file_imports[rel], module_index, stem_index)
        out_edges[rel] = targets
        for tgt in targets:
            in_degree[tgt] += 1

    cross_file_refs: Counter[str] = Counter()
    for rel in rel_paths:
        idents = file_idents[rel]
        for sym_name, count in idents.items():
            definers = symbol_definers.get(sym_name)
            if not definers:
                continue
            for def_path in definers:
                if def_path != rel:
                    cross_file_refs[def_path] += min(count, 5)

    # Two-iteration damped centrality propagation (PageRank-style) + reference centrality
    n = len(rel_paths)
    pr: dict[str, float] = {p: 1.0 / n for p in rel_paths}
    damping = 0.85
    for _ in range(3):
        next_pr: dict[str, float] = {p: (1.0 - damping) / n for p in rel_paths}
        for src in rel_paths:
            outs = out_edges[src]
            if outs:
                share = damping * pr[src] / len(outs)
                for tgt in outs:
                    if tgt in next_pr:
                        next_pr[tgt] += share
        pr = next_pr

    focus_path_set = {Path(p).as_posix().lstrip("./") for p in (focus_paths or ())}
    focus_sym_set = {s.strip() for s in (focus_symbols or ()) if s.strip()}

    centrality: dict[str, float] = {}
    for rel in rel_paths:
        score = 1.0 + 2.5 * float(in_degree[rel]) + 0.35 * float(cross_file_refs[rel]) + 5.0 * pr[rel]
        if file_symbols[rel]:
            score += min(1.5, 0.1 * len(file_symbols[rel]))
        if _is_test_path(rel) and rel not in focus_path_set:
            score *= 0.45
        if rel in focus_path_set:
            score += 50.0
        if focus_sym_set and any(
            s.name in focus_sym_set or s.qualname in focus_sym_set for s in file_symbols[rel]
        ):
            score += 35.0
        centrality[rel] = score

    ranked_paths = sorted(rel_paths, key=lambda p: (-centrality[p], p))

    # Render strictly within max_tokens
    header_line = f"# Repo Map: {root.name} (scanned {len(rel_paths)} files, ranked by centrality)"
    lines_out: list[str] = [header_line]
    used_tokens = estimate_tokens(header_line)
    included_entries: list[FileMapEntry] = []
    included_symbols: list[SymbolInfo] = []
    truncated = False

    for rel in ranked_paths:
        syms = file_symbols[rel]
        file_header = f"\n{rel} ({file_lines[rel]}L, rank={centrality[rel]:.2f}):"
        file_header_tok = estimate_tokens(file_header)
        if used_tokens + file_header_tok > max_tokens:
            truncated = True
            break

        block_lines = [file_header]
        block_tokens = file_header_tok
        kept_syms: list[SymbolInfo] = []

        # Prioritize top-level classes/functions & focused symbols first
        ordered_syms = sorted(
            syms,
            key=lambda s: (
                0 if (s.name in focus_sym_set or s.qualname in focus_sym_set) else 1,
                0 if s.kind in ("class", "function", "async_function") else 1,
                s.start_line,
            ),
        )
        for sym in ordered_syms:
            indent = "    " if sym.kind in ("method", "async_method") else "  "
            sym_line = f"{indent}- [L{sym.start_line}-L{sym.end_line}] {sym.signature}"
            tok = estimate_tokens(sym_line)
            if used_tokens + block_tokens + tok > max_tokens:
                truncated = True
                break
            block_lines.append(sym_line)
            block_tokens += tok
            kept_syms.append(sym)

        lines_out.extend(block_lines)
        used_tokens += block_tokens
        included_symbols.extend(kept_syms)
        included_entries.append(
            FileMapEntry(
                path=rel,
                language=file_langs[rel],
                line_count=file_lines[rel],
                centrality=centrality[rel],
                imports=tuple(file_imports[rel]),
                symbols=tuple(kept_syms),
            )
        )

    rendered = "\n".join(lines_out)
    # Hard safety trim if character-to-token rounding crossed max_tokens by 1-2 tokens
    while estimate_tokens(rendered) > max_tokens and "\n" in rendered:
        rendered = rendered.rsplit("\n", 1)[0]
        truncated = True
    if estimate_tokens(rendered) > max_tokens:
        rendered = rendered[: max(1, max_tokens * 4 - 4)]
        truncated = True

    return RepoMapResult(
        repo_root=str(root),
        rendered=rendered,
        files=tuple(included_entries),
        symbols=tuple(included_symbols),
        centrality=centrality,
        total_files_scanned=len(rel_paths),
        included_files=len(included_entries),
        estimated_tokens=estimate_tokens(rendered),
        max_tokens=max_tokens,
        truncated=truncated,
    )


# ---------------------------------------------------------------------------
# 2. find_symbol & read_symbol
# ---------------------------------------------------------------------------


def _find_python_references(
    rel_path: str,
    source: str,
    target_names: set[str],
    def_lines: set[int],
) -> list[SymbolReference]:
    lines = source.splitlines()
    refs: list[SymbolReference] = []
    seen: set[tuple[int, int, str]] = set()

    def _add(name: str, lineno: int, col: int, kind: str) -> None:
        if lineno in def_lines:
            return
        key = (lineno, col, name)
        if key in seen:
            return
        seen.add(key)
        snippet = lines[lineno - 1].strip()[:140] if 1 <= lineno <= len(lines) else ""
        refs.append(
            SymbolReference(
                name=name,
                path=rel_path,
                line=lineno,
                col=col + 1,
                snippet=snippet,
                ref_kind=kind,
            )
        )

    try:
        tree = ast.parse(source, filename=rel_path)
    except SyntaxError:
        pattern = re.compile(r"\b(" + "|".join(re.escape(n) for n in sorted(target_names)) + r")\b")
        for idx, line in enumerate(lines, start=1):
            if idx in def_lines:
                continue
            for m in pattern.finditer(line):
                _add(m.group(1), idx, m.start(), "regex")
        return refs

    # Identify direct call targets so we can label calls accurately
    call_nodes: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            call_nodes.add(id(node.func))

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name in target_names:
                    _add(alias.name, int(node.lineno), int(node.col_offset), "import")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                leaf = alias.name.split(".")[-1]
                if leaf in target_names:
                    _add(leaf, int(node.lineno), int(node.col_offset), "import")
        elif isinstance(node, ast.Name) and node.id in target_names:
            kind = "call" if id(node) in call_nodes else "name"
            _add(node.id, int(node.lineno), int(node.col_offset), kind)
        elif isinstance(node, ast.Attribute) and node.attr in target_names:
            kind = "call" if id(node) in call_nodes else "attribute"
            _add(node.attr, int(node.lineno), int(node.col_offset), kind)

    refs.sort(key=lambda r: (r.line, r.col))
    return refs


def find_symbol(
    repo_root: str | Path,
    name: str,
    *,
    max_results: int = 30,
    include_references: bool = True,
    max_files: int = 500,
) -> SymbolSearchResult:
    """Locate AST/regex definitions and cross-file references for ``name`` (or ``Class.method``)."""
    query = name.strip()
    if not query:
        raise ValueError("Symbol name must be non-empty.")

    root = Path(repo_root).resolve()
    files = _iter_repo_files(root, max_files=max_files)
    bare_target = query.split(".")[-1]
    exact_defs: list[SymbolInfo] = []
    fuzzy_defs: list[SymbolInfo] = []
    def_lines_by_file: dict[str, set[int]] = defaultdict(set)
    sources_cache: dict[str, tuple[str, str]] = {}

    for fpath in files:
        rel = _rel_posix(root, fpath)
        try:
            source = fpath.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        lang = _language_for_path(fpath)
        sources_cache[rel] = (source, lang)
        if lang == "python":
            syms, _, _, _ = _extract_python_ast_file(rel, source)
        else:
            syms, _, _ = _extract_regex_file(rel, source, is_python=False)

        for sym in syms:
            if sym.qualname == query or sym.name == query:
                exact_defs.append(sym)
                def_lines_by_file[rel].add(sym.start_line)
            elif "." in query and sym.qualname.endswith(f".{query}"):
                exact_defs.append(sym)
                def_lines_by_file[rel].add(sym.start_line)
            elif query.lower() in sym.qualname.lower():
                fuzzy_defs.append(sym)

    definitions = exact_defs if exact_defs else fuzzy_defs
    definitions.sort(key=lambda s: (_is_test_path(s.path), s.path, s.start_line))
    truncated = False
    if len(definitions) > max_results:
        definitions = definitions[:max_results]
        truncated = True

    references: list[SymbolReference] = []
    if include_references:
        target_names = {bare_target}
        ref_budget = max(0, max_results)
        for rel, (source, lang) in sorted(sources_cache.items()):
            if bare_target not in source:
                continue
            if lang == "python":
                file_refs = _find_python_references(
                    rel, source, target_names, def_lines_by_file.get(rel, set())
                )
            else:
                pat = re.compile(rf"\b{re.escape(bare_target)}\b")
                file_refs = []
                for idx, line in enumerate(source.splitlines(), start=1):
                    if idx in def_lines_by_file.get(rel, set()):
                        continue
                    for m in pat.finditer(line):
                        file_refs.append(
                            SymbolReference(
                                name=bare_target,
                                path=rel,
                                line=idx,
                                col=m.start() + 1,
                                snippet=line.strip()[:140],
                                ref_kind="regex",
                            )
                        )
            for ref in file_refs:
                if len(references) >= ref_budget:
                    truncated = True
                    break
                references.append(ref)
            if len(references) >= ref_budget:
                break

    lines_out = [f"# Symbol Search: {query}"]
    if definitions:
        lines_out.append("Definitions:")
        for d in definitions:
            lines_out.append(f"  - {d.path}:L{d.start_line}-L{d.end_line} [{d.kind}] {d.signature}")
    else:
        lines_out.append("Definitions: (none)")

    if include_references:
        if references:
            lines_out.append("References:")
            for r in references:
                lines_out.append(f"  - {r.path}:L{r.line} [{r.ref_kind}] {r.snippet}")
        else:
            lines_out.append("References: (none)")

    return SymbolSearchResult(
        query=query,
        definitions=tuple(definitions),
        references=tuple(references),
        rendered="\n".join(lines_out),
        truncated=truncated,
    )


def _locate_symbol_in_file(rel_path: str, source: str, symbol_name: str) -> SymbolInfo | None:
    """Locate a symbol inside a single file using Python AST with regex fallback."""
    lang = _language_for_path(Path(rel_path))
    if lang == "python":
        syms, _, _, _ = _extract_python_ast_file(rel_path, source)
    else:
        syms, _, _ = _extract_regex_file(rel_path, source, is_python=False)

    # Priority: exact qualname -> exact bare name -> suffix qualname -> case-insensitive exact
    for sym in syms:
        if sym.qualname == symbol_name:
            return sym
    for sym in syms:
        if sym.name == symbol_name:
            return sym
    for sym in syms:
        if sym.qualname.endswith(f".{symbol_name}"):
            return sym
    low = symbol_name.lower()
    for sym in syms:
        if sym.qualname.lower() == low or sym.name.lower() == low:
            return sym
    return None


def read_symbol(
    repo_root: str | Path,
    path: str | Path,
    symbol_or_lines: str | int | tuple[int, int] | Sequence[int],
    context: int = 5,
    *,
    max_lines: int = 220,
) -> ReadSymbolResult:
    """Read a bounded symbol definition or line range with 1-indexed line numbers.

    ``symbol_or_lines`` accepts:
      - a symbol name (``"calculate_tax"`` or ``"Ledger.apply_discount"``),
      - a line range string (``"10-45"``, ``"L10-L45"``, ``"10:45"``, or ``"25"``),
      - an ``int`` line number or ``(start_line, end_line)`` pair.
    """
    target = resolve_repo_path(repo_root, path)
    rel = _rel_posix(Path(repo_root), target)
    if not target.exists() or not target.is_file():
        return ReadSymbolResult(
            ok=False,
            path=rel,
            symbol=None,
            start_line=0,
            end_line=0,
            total_lines=0,
            content="",
            numbered_content="",
            error=f"File not found: {rel}",
        )

    source = target.read_text(encoding="utf-8", errors="replace")
    all_lines = source.splitlines()
    total_lines = len(all_lines)
    if total_lines == 0:
        return ReadSymbolResult(
            ok=True,
            path=rel,
            symbol=None,
            start_line=0,
            end_line=0,
            total_lines=0,
            content="",
            numbered_content="",
        )

    ctx = max(0, int(context))
    resolved_symbol: str | None = None
    start_line = 1
    end_line = total_lines

    if isinstance(symbol_or_lines, int):
        start_line = symbol_or_lines
        end_line = symbol_or_lines
    elif isinstance(symbol_or_lines, (tuple, list)) and len(symbol_or_lines) == 2:
        start_line = int(symbol_or_lines[0])
        end_line = int(symbol_or_lines[1])
    elif isinstance(symbol_or_lines, str):
        m = _LINE_RANGE_RE.match(symbol_or_lines)
        if m:
            start_line = int(m.group(1))
            end_line = int(m.group(2)) if m.group(2) is not None else start_line
        else:
            sym = _locate_symbol_in_file(rel, source, symbol_or_lines.strip())
            if sym is None:
                return ReadSymbolResult(
                    ok=False,
                    path=rel,
                    symbol=symbol_or_lines.strip(),
                    start_line=0,
                    end_line=0,
                    total_lines=total_lines,
                    content="",
                    numbered_content="",
                    error=f"Symbol {symbol_or_lines!r} not found in {rel}.",
                )
            resolved_symbol = sym.qualname
            start_line = sym.start_line
            end_line = sym.end_line
    else:
        return ReadSymbolResult(
            ok=False,
            path=rel,
            symbol=None,
            start_line=0,
            end_line=0,
            total_lines=total_lines,
            content="",
            numbered_content="",
            error=f"Unsupported symbol_or_lines specification: {symbol_or_lines!r}",
        )

    if end_line < start_line:
        start_line, end_line = end_line, start_line

    start_clamped = max(1, start_line - ctx)
    end_clamped = min(total_lines, end_line + ctx)
    truncated = False
    if max_lines > 0 and (end_clamped - start_clamped + 1) > max_lines:
        end_clamped = start_clamped + max_lines - 1
        truncated = True

    selected = all_lines[start_clamped - 1 : end_clamped]
    width = len(str(end_clamped))
    numbered = "\n".join(
        f"{ln_no:>{width}} | {line}"
        for ln_no, line in enumerate(selected, start=start_clamped)
    )
    return ReadSymbolResult(
        ok=True,
        path=rel,
        symbol=resolved_symbol,
        start_line=start_clamped,
        end_line=end_clamped,
        total_lines=total_lines,
        content="\n".join(selected),
        numbered_content=numbered,
        truncated=truncated,
    )


# ---------------------------------------------------------------------------
# 3. edit_hunk (Atomic + Exact Uniqueness + Instant Syntax Check & Rollback)
# ---------------------------------------------------------------------------


def _find_exact_occurrences(haystack: str, needle: str) -> list[tuple[int, int]]:
    """Return non-overlapping ``(start, end)`` char spans for exact matches of ``needle``."""
    spans: list[tuple[int, int]] = []
    pos = 0
    step = max(1, len(needle))
    while True:
        idx = haystack.find(needle, pos)
        if idx == -1:
            break
        spans.append((idx, idx + len(needle)))
        pos = idx + step
    return spans


def _find_trailing_ws_occurrences(haystack: str, needle: str) -> list[tuple[int, int]]:
    """Locate ``needle`` ignoring trailing horizontal spaces per line (indentation stays exact)."""
    orig_lines = haystack.splitlines(keepends=True)
    tgt_lines = needle.splitlines()
    if not orig_lines or not tgt_lines or len(tgt_lines) > len(orig_lines):
        return []

    norm_orig = [ln.rstrip(" \t\r\n") for ln in orig_lines]
    norm_tgt = [ln.rstrip(" \t\r\n") for ln in tgt_lines]
    tgt_trailing_nl = needle.endswith(("\n", "\r"))

    starts: list[int] = []
    ends: list[int] = []
    offset = 0
    for ln in orig_lines:
        starts.append(offset)
        offset += len(ln)
        ends.append(offset)

    k = len(norm_tgt)
    spans: list[tuple[int, int]] = []
    for i in range(len(norm_orig) - k + 1):
        if norm_orig[i : i + k] == norm_tgt:
            span_start = starts[i]
            last_line = orig_lines[i + k - 1]
            if tgt_trailing_nl:
                span_end = ends[i + k - 1]
            else:
                nl_len = len(last_line) - len(last_line.rstrip("\r\n"))
                span_end = ends[i + k - 1] - nl_len
            spans.append((span_start, span_end))
    return spans


def _char_offset_to_line(text: str, offset: int) -> int:
    return text.count("\n", 0, max(0, offset)) + 1


def _closest_window_hint(source: str, target: str, max_lines: int = 8) -> str:
    """Return a concise closest-match snippet to guide self-correction when ``old_str`` misses."""
    src_lines = source.splitlines()
    tgt_lines = [ln for ln in target.splitlines() if ln.strip()]
    if not src_lines or not tgt_lines:
        return ""
    win = max(1, min(len(target.splitlines()), max_lines))
    best_ratio = 0.0
    best_idx = 0
    tgt_joined = "\n".join(tgt_lines[:win])
    for i in range(max(1, len(src_lines) - win + 1)):
        chunk = "\n".join(src_lines[i : i + win])
        ratio = difflib.SequenceMatcher(None, tgt_joined, chunk).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_idx = i
    if best_ratio < 0.35:
        return ""
    preview = "\n".join(
        f"  {best_idx + j + 1}: {ln}"
        for j, ln in enumerate(src_lines[best_idx : best_idx + win])
    )
    return f"Closest region (similarity={best_ratio:.2f}):\n{preview}"


def edit_hunk(
    repo_root: str | Path,
    path: str | Path,
    old_str: str,
    new_str: str,
    check_syntax: bool = True,
    *,
    symbol: str | None = None,
    allow_whitespace_fallback: bool = True,
) -> EditHunkResult:
    """Atomically apply an exact search-and-replace hunk with uniqueness & syntax rollback guards.

    Guarantees:
    - Enforces repository boundary safety (blocks ``..`` and symlink escapes).
    - Requires an exact unique match (optionally scoped to ``symbol``'s AST line range).
    - When ``check_syntax=True``, validates Python (``ast.parse``), JSON, YAML, and TOML
      syntax and rolls back immediately (never leaving broken syntax on disk).
    - Writes atomically via temp file + ``os.replace`` and returns a clean unified diff preview.
    """
    target = resolve_repo_path(repo_root, path)
    rel = _rel_posix(Path(repo_root), target)

    if not old_str:
        return EditHunkResult(
            ok=False,
            path=rel,
            applied=False,
            rolled_back=False,
            error="old_str must be non-empty.",
        )

    if not target.exists() or not target.is_file():
        return EditHunkResult(
            ok=False,
            path=rel,
            applied=False,
            rolled_back=False,
            error=f"File not found: {rel}",
        )

    original = target.read_text(encoding="utf-8")
    sha_before = _sha256_text(original)

    # Optionally restrict search region to a single symbol's exact line range
    region_start_char = 0
    region_end_char = len(original)
    if symbol:
        sym = _locate_symbol_in_file(rel, original, symbol.strip())
        if sym is None:
            return EditHunkResult(
                ok=False,
                path=rel,
                applied=False,
                rolled_back=False,
                error=f"Symbol {symbol!r} not found in {rel}.",
                sha256_before=sha_before,
                sha256_after=sha_before,
            )
        lines_ke = original.splitlines(keepends=True)
        region_start_char = sum(len(ln) for ln in lines_ke[: max(0, sym.start_line - 1)])
        region_end_char = sum(len(ln) for ln in lines_ke[: min(len(lines_ke), sym.end_line)])

    search_region = original[region_start_char:region_end_char]
    spans = _find_exact_occurrences(search_region, old_str)
    if not spans and allow_whitespace_fallback:
        spans = _find_trailing_ws_occurrences(search_region, old_str)

    if len(spans) == 0:
        hint = _closest_window_hint(search_region, old_str)
        err = f"old_str not found in {rel}" + (f" (symbol={symbol})" if symbol else "") + "."
        if hint:
            err = f"{err}\n{hint}"
        return EditHunkResult(
            ok=False,
            path=rel,
            applied=False,
            rolled_back=False,
            error=err,
            sha256_before=sha_before,
            sha256_after=sha_before,
        )

    if len(spans) > 1:
        match_lines = tuple(
            _char_offset_to_line(original, region_start_char + sp[0]) for sp in spans
        )
        return EditHunkResult(
            ok=False,
            path=rel,
            applied=False,
            rolled_back=False,
            error=(
                f"Ambiguous old_str in {rel}: matched {len(spans)} locations at lines "
                f"{list(match_lines)}. Include 1-2 surrounding context lines or specify `symbol`."
            ),
            match_lines=match_lines,
            sha256_before=sha_before,
            sha256_after=sha_before,
        )

    abs_start = region_start_char + spans[0][0]
    abs_end = region_start_char + spans[0][1]
    match_line = _char_offset_to_line(original, abs_start)
    candidate = original[:abs_start] + new_str + original[abs_end:]

    diff_lines = list(
        difflib.unified_diff(
            original.splitlines(keepends=True),
            candidate.splitlines(keepends=True),
            fromfile=f"a/{rel}",
            tofile=f"b/{rel}",
            n=3,
        )
    )
    diff_preview = "".join(diff_lines)
    lines_added = sum(
        1 for ln in diff_lines if ln.startswith("+") and not ln.startswith("+++")
    )
    lines_removed = sum(
        1 for ln in diff_lines if ln.startswith("-") and not ln.startswith("---")
    )

    if check_syntax:
        syntax_ok, syntax_err = validate_syntax(rel, candidate)
        if not syntax_ok:
            # Explicit rollback guarantee: disk file remains untouched (verified intact)
            return EditHunkResult(
                ok=False,
                path=rel,
                applied=False,
                rolled_back=True,
                diff_preview=diff_preview,
                lines_added=lines_added,
                lines_removed=lines_removed,
                syntax_valid=False,
                syntax_error=syntax_err,
                error=f"Edit rolled back due to syntax error: {syntax_err}",
                match_lines=(match_line,),
                sha256_before=sha_before,
                sha256_after=sha_before,
            )

    try:
        _atomic_write_text(target, candidate)
    except Exception as exc:
        # Ensure original content stays intact on disk if atomic replace failed unexpectedly
        try:
            if target.read_text(encoding="utf-8") != original:
                _atomic_write_text(target, original)
        except OSError:
            pass
        return EditHunkResult(
            ok=False,
            path=rel,
            applied=False,
            rolled_back=True,
            error=f"Atomic write failed and rolled back: {exc}",
            match_lines=(match_line,),
            sha256_before=sha_before,
            sha256_after=sha_before,
        )

    sha_after = _sha256_text(candidate)
    return EditHunkResult(
        ok=True,
        path=rel,
        applied=True,
        rolled_back=False,
        diff_preview=diff_preview,
        lines_added=lines_added,
        lines_removed=lines_removed,
        syntax_valid=True,
        syntax_error=None,
        error=None,
        match_lines=(match_line,),
        sha256_before=sha_before,
        sha256_after=sha_after,
    )


# ---------------------------------------------------------------------------
# 4. run_scoped_tests (Bounded + Structured + Full Trace Archival)
# ---------------------------------------------------------------------------


def _normalize_test_command(test_cmd: str | Sequence[str]) -> tuple[list[str] | str, bool, str]:
    """Normalize a test command, transparently routing ``pytest`` to ``sys.executable -m pytest``."""
    if isinstance(test_cmd, str):
        cmd_str = test_cmd.strip()
        if not cmd_str:
            raise ValueError("test_cmd must be non-empty.")
        if _SHELL_META_RE.search(cmd_str):
            return cmd_str, True, cmd_str
        argv = shlex.split(cmd_str)
    else:
        argv = [str(part) for part in test_cmd if str(part)]
        if not argv:
            raise ValueError("test_cmd sequence must be non-empty.")
        cmd_str = shlex.join(argv)

    head = argv[0]
    if head == "pytest":
        argv = [sys.executable, "-m", "pytest", *argv[1:]]
    elif head in ("python", "python3") and shutil.which(head) is None:
        argv = [sys.executable, *argv[1:]]
    elif head in ("python", "python3") and Path(sys.executable).exists():
        # Prefer the active venv python so project dependencies match cleanly
        argv = [sys.executable, *argv[1:]]

    return argv, False, cmd_str


def _parse_test_failures(raw_output: str) -> tuple[list[str], int, int, int]:
    """Extract failing test node IDs and pass/fail/error counts from pytest/unittest output."""
    failing: list[str] = []
    seen: set[str] = set()
    passed_count = 0
    failed_count = 0
    error_count = 0

    for line in raw_output.splitlines():
        stripped = line.strip()
        m_py = _PYTEST_FAILED_RE.match(stripped)
        if m_py:
            node = m_py.group(1)
            if node not in seen:
                seen.add(node)
                failing.append(node)
            continue
        m_uni = _UNITTEST_FAILED_RE.match(stripped)
        if m_uni:
            node = m_uni.group(1).strip()
            if node not in seen:
                seen.add(node)
                failing.append(node)

    # Parse final pytest summary line (usually near the bottom)
    for line in reversed(raw_output.splitlines()):
        if "passed" in line or "failed" in line or "error" in line:
            matches = _PYTEST_SUMMARY_COUNT_RE.findall(line)
            if matches:
                for count_str, label in matches:
                    cnt = int(count_str)
                    if label == "passed":
                        passed_count = cnt
                    elif label == "failed":
                        failed_count = cnt
                    elif label in ("error", "errors"):
                        error_count = cnt
                break

    if failed_count == 0 and failing:
        failed_count = len(failing)

    return failing, passed_count, failed_count, error_count


def _compact_test_traceback(
    raw_output: str,
    *,
    max_chars: int,
    trace_ref_id: str,
) -> str:
    """Distill noisy test logs down to the exact failing frames & assertion summary."""
    cleaned = raw_output.strip()
    if not cleaned:
        return "(no test output)"
    if len(cleaned) <= max_chars:
        return cleaned

    lines = cleaned.splitlines()
    # Extract highest-signal sections: FAILURES / ERRORS / Traceback / short test summary
    selected_sections: list[str] = []

    for marker in ("=== FAILURES ===", "=== ERRORS ===", "short test summary info"):
        for idx, ln in enumerate(lines):
            if marker in ln:
                selected_sections.append("\n".join(lines[idx:]))
                break
        if selected_sections:
            break

    if not selected_sections:
        # Look for standard Python Traceback blocks
        tb_indices = [i for i, ln in enumerate(lines) if "Traceback (most recent call last):" in ln]
        if tb_indices:
            selected_sections.append("\n".join(lines[tb_indices[0] :]))

    focus_text = selected_sections[0] if selected_sections else cleaned

    pointer = (
        f"\n... [truncated from {len(cleaned)} chars; full raw log archived at "
        f"{trace_ref_id} — call unfold_trace({trace_ref_id!r}) to inspect]"
    )
    budget = max(120, max_chars - len(pointer))
    if len(focus_text) <= budget:
        return focus_text + pointer

    head_budget = int(budget * 0.65)
    tail_budget = max(60, budget - head_budget - 32)
    head = focus_text[:head_budget].rstrip()
    tail = focus_text[-tail_budget:].lstrip()
    omitted = max(0, len(focus_text) - len(head) - len(tail))
    return f"{head}\n... [{omitted} chars omitted] ...\n{tail}{pointer}"


def run_scoped_tests(
    repo_root: str | Path,
    test_cmd: str | Sequence[str],
    timeout_s: int | float = 45,
    *,
    trace_store: TraceLogStore | None = None,
    raw_log_dir: str | Path | None = None,
    max_traceback_chars: int = 2400,
    env: Mapping[str, str] | None = None,
) -> ScopedTestResult:
    """Run a scoped test command safely with process-group SIGKILL timeout isolation.

    Always archives the full raw stdout/stderr behind ``trace_ref_id`` so an agent using
    ``ActiveContextFolder`` can retrieve verbose logs losslessly via ``unfold_trace(ref_id)``
    only when actually needed.
    """
    root = Path(repo_root).resolve()
    if not root.exists() or not root.is_dir():
        raise CodeToolError(f"Repository root does not exist: {root}")
    if timeout_s <= 0:
        raise ValueError(f"timeout_s must be positive, got {timeout_s}")

    cmd_arg, use_shell, cmd_display = _normalize_test_command(test_cmd)
    run_env = os.environ.copy()
    run_env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    existing_pp = run_env.get("PYTHONPATH", "")
    root_str = str(root)
    if existing_pp:
        parts = existing_pp.split(os.pathsep)
        if not parts or parts[0] != root_str:
            run_env["PYTHONPATH"] = f"{root_str}{os.pathsep}{existing_pp}"
    else:
        run_env["PYTHONPATH"] = root_str
    if env:
        run_env.update({str(k): str(v) for k, v in env.items()})

    t0 = time.monotonic()
    timed_out = False
    exit_code = -1
    raw_output = ""

    proc = subprocess.Popen(
        cmd_arg,
        cwd=str(root),
        shell=use_shell,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=run_env,
        start_new_session=True,
    )
    try:
        stdout_data, _ = proc.communicate(timeout=float(timeout_s))
        raw_output = stdout_data or ""
        exit_code = int(proc.returncode if proc.returncode is not None else -1)
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        exit_code = 124
        try:
            pgid = os.getpgid(proc.pid)
        except OSError:
            pgid = proc.pid
        try:
            os.killpg(pgid, signal.SIGKILL)
        except OSError:
            try:
                proc.kill()
            except OSError:
                pass
        try:
            tail_out, _ = proc.communicate(timeout=5)
        except Exception:
            tail_out = ""
        if isinstance(exc.output, bytes):
            partial = exc.output.decode("utf-8", errors="replace")
        elif isinstance(exc.output, str):
            partial = exc.output
        else:
            partial = ""
        raw_output = (
            f"{partial}{tail_out}\n[TIMEOUT after {timeout_s}s executing: {cmd_display}]"
        ).strip()

    duration_s = time.monotonic() - t0
    passed = (not timed_out) and (exit_code == 0)

    # Archive complete raw log for `unfold_trace`
    store = trace_store if trace_store is not None else TraceLogStore(log_dir=raw_log_dir)
    record = store.save(raw_output, label="scoped_test")

    failing_tests, passed_count, failed_count, error_count = _parse_test_failures(raw_output)
    compact_tb = (
        f"PASSED ({passed_count} passed in {duration_s:.2f}s)"
        if passed and passed_count > 0
        else _compact_test_traceback(
            raw_output,
            max_chars=max(200, int(max_traceback_chars)),
            trace_ref_id=record.ref_id,
        )
    )

    return ScopedTestResult(
        passed=passed,
        exit_code=exit_code,
        timed_out=timed_out,
        duration_s=duration_s,
        failing_tests=tuple(failing_tests),
        passed_count=passed_count,
        failed_count=failed_count,
        error_count=error_count,
        compact_traceback=compact_tb,
        raw_log_chars=len(raw_output),
        trace_ref_id=record.ref_id,
        raw_log_path=record.file_path,
        command=cmd_display,
    )


@dataclass(frozen=True)
class GitDiffCheckResult:
    """Captured unified diff against ``HEAD`` paired with ``git diff --check`` hygiene status."""

    diff: str
    clean: bool
    check_output: str
    diff_lines: int
    changed_files: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def capture_clean_git_diff(
    repo_root: str | Path,
    *,
    timeout_s: int | float = 30,
) -> GitDiffCheckResult:
    """Capture ``git diff HEAD`` and verify patch hygiene via ``git diff --check HEAD``."""
    root = Path(repo_root).resolve()

    def _run_git(args: list[str]) -> tuple[int, str]:
        proc = subprocess.Popen(
            ["git", *args],
            cwd=str(root),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            start_new_session=True,
        )
        try:
            out, _ = proc.communicate(timeout=float(timeout_s))
            return int(proc.returncode or 0), out or ""
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except OSError:
                try:
                    proc.kill()
                except OSError:
                    pass
            try:
                proc.communicate(timeout=5)
            except Exception:
                pass
            return 124, f"[TIMEOUT after {timeout_s}s running git {' '.join(args)}]"

    _, diff_text = _run_git(["diff", "--no-color", "HEAD"])
    chk_rc, chk_out = _run_git(["diff", "--check", "HEAD"])
    _, names_out = _run_git(["diff", "--name-only", "HEAD"])
    changed_files = tuple(ln.strip() for ln in names_out.splitlines() if ln.strip())
    diff_lines = sum(
        1
        for ln in diff_text.splitlines()
        if (ln.startswith("+") or ln.startswith("-"))
        and not ln.startswith("+++")
        and not ln.startswith("---")
    )
    return GitDiffCheckResult(
        diff=diff_text,
        clean=(chk_rc == 0),
        check_output=chk_out.strip(),
        diff_lines=diff_lines,
        changed_files=changed_files,
    )


# ---------------------------------------------------------------------------
# Deterministic OpenAI Function Schemas (for Spruce / ToolRegistry Wiring)
# ---------------------------------------------------------------------------


def build_code_tool_schemas() -> list[dict[str, Any]]:
    """Return deterministically sorted OpenAI tool schemas for surgical SWE code tools."""
    schemas: list[dict[str, Any]] = [
        {
            "type": "function",
            "function": {
                "name": "build_repo_map",
                "description": (
                    "Build a centrality-ranked AST/regex map of repository symbols bounded to max_tokens."
                ),
                "parameters": {
                    "additionalProperties": False,
                    "properties": {
                        "focus_paths": {
                            "items": {"type": "string"},
                            "type": "array",
                        },
                        "focus_symbols": {
                            "items": {"type": "string"},
                            "type": "array",
                        },
                        "max_files": {"type": "integer"},
                        "max_tokens": {"type": "integer"},
                    },
                    "required": [],
                    "type": "object",
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "edit_hunk",
                "description": (
                    "Atomically replace a unique old_str hunk with new_str, validating Python/JSON/YAML/TOML "
                    "syntax and rolling back immediately on syntax errors."
                ),
                "parameters": {
                    "additionalProperties": False,
                    "properties": {
                        "check_syntax": {"type": "boolean"},
                        "new_str": {"type": "string"},
                        "old_str": {"type": "string"},
                        "path": {"type": "string"},
                        "symbol": {"type": "string"},
                    },
                    "required": ["new_str", "old_str", "path"],
                    "type": "object",
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "find_symbol",
                "description": "Find AST definitions and cross-file references for a symbol name.",
                "parameters": {
                    "additionalProperties": False,
                    "properties": {
                        "include_references": {"type": "boolean"},
                        "max_results": {"type": "integer"},
                        "name": {"type": "string"},
                    },
                    "required": ["name"],
                    "type": "object",
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_symbol",
                "description": (
                    "Read a bounded line-numbered symbol definition or line range (e.g. 'MyClass.run' or '10-40')."
                ),
                "parameters": {
                    "additionalProperties": False,
                    "properties": {
                        "context": {"type": "integer"},
                        "path": {"type": "string"},
                        "symbol_or_lines": {"type": "string"},
                    },
                    "required": ["path", "symbol_or_lines"],
                    "type": "object",
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "run_scoped_tests",
                "description": (
                    "Run a bounded pytest/python test command and return structured pass/fail counts, "
                    "compact traceback, and an addressable trace_ref_id for unfold_trace."
                ),
                "parameters": {
                    "additionalProperties": False,
                    "properties": {
                        "test_cmd": {"type": "string"},
                        "timeout_s": {"type": "integer"},
                    },
                    "required": ["test_cmd"],
                    "type": "object",
                },
            },
        },
    ]
    schemas.sort(key=lambda s: s["function"]["name"])
    return schemas


__all__ = [
    "CodeToolBoundaryError",
    "CodeToolError",
    "DEFAULT_CODE_EXTENSIONS",
    "DEFAULT_SKIP_DIRS",
    "EditHunkResult",
    "FileMapEntry",
    "GitDiffCheckResult",
    "ReadSymbolResult",
    "RepoMapResult",
    "ScopedTestResult",
    "SymbolInfo",
    "SymbolReference",
    "SymbolSearchResult",
    "TraceLogStore",
    "TraceRecord",
    "build_code_tool_schemas",
    "build_repo_map",
    "capture_clean_git_diff",
    "edit_hunk",
    "estimate_tokens",
    "find_symbol",
    "read_symbol",
    "resolve_repo_path",
    "run_scoped_tests",
    "validate_syntax",
]
