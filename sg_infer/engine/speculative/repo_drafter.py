"""Workspace-wide Tokenized N-gram + Python AST Symbol Trie Speculative Drafter.

Zero GPU cost, sub-100ms workspace indexing, and <0.1ms per-step CPU lookup for local coding agents.

Unlike prompt-only suffix drafters (`SuffixPromptDrafter`), which can only match tokens already pasted
into the active conversation prompt, `WorkspaceSymbolDrafter` builds TWO complementary O(1) lookup
tiers:

1. **Tier-0A (`_ConversationSuffixIndex`)**: Exact suffix matching over the active conversation prompt
   and incrementally generated tokens (identical behavior to `SuffixPromptDrafter`).
2. **Tier-0B (Workspace Corpus + Python AST Symbol Trie)**:
   - Scans the git workspace (respecting `.gitignore` and skipping `.git`, `.venv`, `__pycache__`,
     `node_modules`, build caches, etc.) within bounded file/byte limits for sub-100ms indexing.
   - Batch-tokenizes all source files with the active model's tokenizer and packs every `n = 2..8`
     token window into a vectorized, sorted 64-bit NumPy rolling-hash index (`(hash40 << 24) | pos`),
     ranking continuations by longest suffix match, file proximity (active file, sibling directory,
     imported modules), recency (`mtime`), and frequency.
   - Parses Python ASTs to extract imports, class headers, function/method signatures with type
     annotations, dataclass/init attributes, and module constants into a fast `SymbolTokenTrie` for
     high-confidence structural continuations.

Exposes the exact `.reset()`, `.seed(prompt_tokens)`, `.update(new_tokens)`, and
`.propose(sequence, max_draft=16) -> DraftProposal` contract as `SuffixPromptDrafter`, dropping
straight into `SpeculativeOrchestrator(target_model, suffix_drafter=workspace_drafter)`.
"""

from __future__ import annotations

import ast
import fnmatch
import os
import re
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from sg_infer.types import DraftProposal

_BOUNDARY_SENTINEL = -1

# Packed uint64 rolling-hash constants: 40-bit hash | 24-bit end position (supports up to 16.7M tokens)
_POS_BITS = np.uint64(24)
_POS_MASK = np.uint64((1 << 24) - 1)
_HASH_MASK = np.uint64((1 << 40) - 1)
_MAX_CORPUS_TOKENS = (1 << 24) - 2
_HASH_MIX = np.uint64(0x9E3779B97F4A7C15)
_HASH_MULT = np.uint64(0xBF58476D1CE4E5B9)

_PY_MASK64 = (1 << 64) - 1
_PY_HASH_MIX = 0x9E3779B97F4A7C15
_PY_HASH_MULT = 0xBF58476D1CE4E5B9
_PY_HASH_MASK = (1 << 40) - 1

DEFAULT_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "env",
        "__pycache__",
        "node_modules",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        ".tox",
        ".eggs",
        ".next",
        ".nuxt",
        ".idea",
        ".vscode",
        "dist",
        "build",
        "target",
        "site-packages",
        ".cache",
        ".gemini",
    }
)

DEFAULT_SOURCE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".py",
        ".pyi",
        ".ts",
        ".tsx",
        ".js",
        ".jsx",
        ".mjs",
        ".cjs",
        ".rs",
        ".go",
        ".c",
        ".cc",
        ".cpp",
        ".h",
        ".hpp",
        ".java",
        ".kt",
        ".swift",
        ".metal",
        ".sh",
        ".toml",
        ".yaml",
        ".yml",
        ".json",
        ".md",
    }
)

_MODULE_REF_RE = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]*(?:\.[a-zA-Z_][a-zA-Z0-9_]*){1,6})\b")
_FILE_REF_RE = re.compile(r"\b([a-zA-Z0-9_\-/]+\.(?:py|pyi|ts|tsx|js|rs|go|metal|toml|json))\b")


# ---------------------------------------------------------------------------
# Telemetry & Metadata Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class WorkspaceIndexStats:
    """Timing and coverage statistics for a workspace indexing pass."""

    workspace_root: str = ""
    files_scanned: int = 0
    files_indexed: int = 0
    files_skipped: int = 0
    total_bytes: int = 0
    total_tokens: int = 0
    ast_symbols_extracted: int = 0
    index_time_ms: float = 0.0
    tokenize_time_ms: float = 0.0
    ngram_build_time_ms: float = 0.0
    ast_time_ms: float = 0.0
    active_file: str | None = None


@dataclass
class ASTSymbolEntry:
    """A Python AST-extracted symbol signature, import, or definition indexed into the trie."""

    name: str
    kind: str  # "import" | "class" | "def" | "attr" | "const"
    snippet: str
    rel_path: str
    file_id: int
    tokens: list[int] = field(default_factory=list)


@dataclass
class _IndexedFile:
    file_id: int
    rel_path: str
    abs_path: Path
    dir_parts: tuple[str, ...]
    module_name: str
    mtime: float
    recency_score: float
    num_tokens: int
    imported_modules: set[str] = field(default_factory=set)


# ---------------------------------------------------------------------------
# .gitignore Filter & Tokenizer Helpers
# ---------------------------------------------------------------------------


class _GitIgnoreMatcher:
    """Lightweight stdlib `.gitignore` rule matcher (zero external dependencies)."""

    def __init__(self, patterns: Sequence[str]) -> None:
        self._rules: list[tuple[str, bool, bool, bool]] = []
        # Each tuple: (pattern, is_negated, dir_only, has_slash)
        for raw in patterns:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            neg = line.startswith("!")
            if neg:
                line = line[1:].strip()
                if not line:
                    continue
            dir_only = line.endswith("/")
            if dir_only:
                line = line.rstrip("/")
            anchored = line.startswith("/")
            if anchored:
                line = line.lstrip("/")
            has_slash = anchored or ("/" in line)
            self._rules.append((line, neg, dir_only, has_slash))

    @classmethod
    def from_root(
        cls, root: Path, extra_patterns: Sequence[str] | None = None
    ) -> _GitIgnoreMatcher:
        patterns: list[str] = []
        gi = root / ".gitignore"
        if gi.is_file():
            try:
                patterns.extend(gi.read_text(encoding="utf-8", errors="ignore").splitlines())
            except OSError:
                pass
        if extra_patterns:
            patterns.extend(extra_patterns)
        return cls(patterns)

    def is_ignored(self, rel_posix: str, *, is_dir: bool = False) -> bool:
        if not self._rules:
            return False
        basename = rel_posix.rsplit("/", 1)[-1]
        ignored = False
        for pat, neg, dir_only, has_slash in self._rules:
            if dir_only and not is_dir:
                # Directory rule also ignores paths inside that directory
                if rel_posix == pat or rel_posix.startswith(pat + "/") or (f"/{pat}/" in f"/{rel_posix}"):
                    ignored = not neg
                continue
            target = rel_posix if has_slash else basename
            matched = fnmatch.fnmatchcase(target, pat)
            if not matched and not has_slash and is_dir:
                matched = fnmatch.fnmatchcase(rel_posix, pat)
            if not matched and "**/" in pat:
                sub = pat.replace("**/", "")
                matched = fnmatch.fnmatchcase(rel_posix, sub) or fnmatch.fnmatchcase(basename, sub)
            if matched:
                ignored = not neg
        return ignored


def _batch_encode_texts(tokenizer: Any, texts: Sequence[str]) -> list[list[int]]:
    """Fast batch tokenization across `mlx_lm` TokenizerWrapper, HF tokenizers, or mock tokenizers."""
    if not texts:
        return []
    text_list = list(texts)

    # 1. Fast path: mlx_lm TokenizerWrapper wrapping HF PreTrainedTokenizer(Fast)
    inner = getattr(tokenizer, "_tokenizer", None)
    if inner is not None and callable(inner):
        try:
            out = inner(text_list, add_special_tokens=False)
            ids = out["input_ids"] if isinstance(out, dict) or hasattr(out, "__getitem__") else None
            if ids is not None and len(ids) == len(text_list):
                return [[int(t) for t in row] for row in ids]
        except Exception:
            pass

    # 2. Direct HF tokenizer callable
    if callable(tokenizer):
        try:
            out = tokenizer(text_list, add_special_tokens=False)
            ids = out["input_ids"] if isinstance(out, dict) or hasattr(out, "__getitem__") else None
            if ids is not None and len(ids) == len(text_list):
                return [[int(t) for t in row] for row in ids]
        except Exception:
            pass

    # 3. Rust tokenizers.Tokenizer `.encode_batch`
    encode_batch = getattr(tokenizer, "encode_batch", None)
    if callable(encode_batch):
        try:
            encs = encode_batch(text_list, add_special_tokens=False)
            return [[int(t) for t in (e.ids if hasattr(e, "ids") else e)] for e in encs]
        except TypeError:
            try:
                encs = encode_batch(text_list)
                return [[int(t) for t in (e.ids if hasattr(e, "ids") else e)] for e in encs]
            except Exception:
                pass
        except Exception:
            pass

    # 4. Per-item `.encode(...)` fallback (also works cleanly for lightweight unit-test mock tokenizers)
    encode_fn = getattr(tokenizer, "encode", None)
    if not callable(encode_fn):
        raise TypeError(f"Unsupported tokenizer object without .encode(): {type(tokenizer).__name__}")

    results: list[list[int]] = []
    supports_add_special: bool | None = None
    for text in text_list:
        if supports_add_special is not False:
            try:
                toks = encode_fn(text, add_special_tokens=False)
                supports_add_special = True
                results.append([int(t) for t in toks])
                continue
            except TypeError:
                supports_add_special = False
        toks = encode_fn(text)
        results.append([int(t) for t in toks])
    return results


def _safe_decode_tokens(tokenizer: Any, tokens: Sequence[int]) -> str:
    decode_fn = getattr(tokenizer, "decode", None)
    if not callable(decode_fn) or not tokens:
        return ""
    try:
        return str(decode_fn([int(t) for t in tokens]))
    except Exception:
        return ""


def _path_to_module_name(rel_posix: str) -> str:
    p = rel_posix
    if p.endswith(".py"):
        p = p[:-3]
    elif p.endswith(".pyi"):
        p = p[:-4]
    if p.endswith("/__init__"):
        p = p[: -len("/__init__")]
    return p.replace("/", ".").strip(".")


# ---------------------------------------------------------------------------
# Python AST Symbol & Signature Extractor
# ---------------------------------------------------------------------------


def _extract_python_ast_snippets(
    source: str,
    rel_path: str,
    file_id: int,
    max_symbols_per_file: int = 128,
) -> tuple[list[ASTSymbolEntry], set[str]]:
    """Parse Python source with `ast.parse` and extract high-signal signatures, imports, and symbols."""
    imported_modules: set[str] = set()
    entries: list[ASTSymbolEntry] = []
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, TypeError):
        return entries, imported_modules

    lines = source.splitlines()
    seen_snippets: set[str] = set()

    def _add(name: str, kind: str, snippet: str) -> None:
        if len(entries) >= max_symbols_per_file:
            return
        s = snippet.strip()
        if len(s) < 6 or s in seen_snippets:
            return
        seen_snippets.add(s)
        entries.append(
            ASTSymbolEntry(
                name=name,
                kind=kind,
                snippet=s,
                rel_path=rel_path,
                file_id=file_id,
            )
        )

    def _header_slice(node: ast.AST) -> str:
        start_ln = getattr(node, "lineno", 0)
        body = getattr(node, "body", None)
        if not start_ln or not lines:
            return ""
        if body:
            first_body_ln = getattr(body[0], "lineno", start_ln)
            if first_body_ln > start_ln:
                end_ln = min(first_body_ln - 1, start_ln + 8)
                return "\n".join(lines[start_ln - 1 : end_ln])
            raw = lines[start_ln - 1]
            body_col = getattr(body[0], "col_offset", -1)
            if body_col > 0:
                colon_idx = raw.rfind(":", 0, body_col)
                if colon_idx != -1:
                    return raw[: colon_idx + 1]
            return raw
        return lines[start_ln - 1]

    for node in ast.walk(tree):
        if len(entries) >= max_symbols_per_file:
            break

        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_modules.add(alias.name)
                if alias.asname:
                    _add(alias.name, "import", f"import {alias.name} as {alias.asname}")
                else:
                    _add(alias.name, "import", f"import {alias.name}")

        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod:
                imported_modules.add(mod)
            names = [
                f"{a.name} as {a.asname}" if a.asname else a.name
                for a in node.names
                if a.name != "*"
            ]
            if mod and names:
                joined = ", ".join(names[:8])
                _add(mod, "import", f"from {mod} import {joined}")
                for a in node.names[:8]:
                    if a.name != "*":
                        _add(a.name, "import", f"from {mod} import {a.name}")

        elif isinstance(node, ast.ClassDef):
            header = _header_slice(node)
            if header:
                _add(node.name, "class", header)
                if "\n" in header:
                    compact_cls = " ".join(part.strip() for part in header.splitlines() if part.strip())
                    if len(compact_cls) <= 180:
                        _add(node.name, "class", compact_cls)

            # Extract dataclass / annotated attributes & __init__ keyword signature
            for stmt in node.body[:24]:
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    ln = getattr(stmt, "lineno", 0)
                    if 1 <= ln <= len(lines):
                        attr_line = lines[ln - 1].strip()
                        if ":" in attr_line and len(attr_line) <= 120:
                            _add(stmt.target.id, "attr", f"self.{attr_line}")
                elif isinstance(stmt, ast.FunctionDef) and stmt.name == "__init__":
                    arg_names = [a.arg for a in stmt.args.args[1:] if a.arg]
                    arg_names.extend(a.arg for a in stmt.args.kwonlyargs if a.arg)
                    if arg_names:
                        kw_sig = ", ".join(f"{a}={a}" for a in arg_names[:6])
                        _add(node.name, "class", f"{node.name}({kw_sig})")

        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            header = _header_slice(node)
            if header:
                _add(node.name, "def", header)
                if "\n" in header:
                    compact = " ".join(part.strip() for part in header.splitlines() if part.strip())
                    if len(compact) <= 180:
                        _add(node.name, "def", compact)

    # Also capture top-level constants (UPPER_CASE assignments)
    for stmt in tree.body:
        if len(entries) >= max_symbols_per_file:
            break
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            name = stmt.targets[0].id
            if name.isupper() and len(name) >= 4:
                ln = getattr(stmt, "lineno", 0)
                if 1 <= ln <= len(lines):
                    _add(name, "const", lines[ln - 1])
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            name = stmt.target.id
            if name.isupper() and len(name) >= 4:
                ln = getattr(stmt, "lineno", 0)
                if 1 <= ln <= len(lines):
                    _add(name, "const", lines[ln - 1])

    return entries, imported_modules


# ---------------------------------------------------------------------------
# Fast Token Suffix Trie for AST Symbols & Signatures
# ---------------------------------------------------------------------------


@dataclass
class _TrieEntry:
    continuation: tuple[int, ...]
    file_id: int
    base_score: float
    kind: str


class SymbolTokenTrie:
    """O(prefix_len) token prefix table indexing AST symbol signatures, imports, and headers."""

    def __init__(self, *, min_prefix: int = 2, max_prefix: int = 8, max_per_key: int = 12) -> None:
        self.min_prefix = max(1, int(min_prefix))
        self.max_prefix = max(self.min_prefix, int(max_prefix))
        self.max_per_key = max(1, int(max_per_key))
        # prefix_len -> { tuple(prefix_tokens) : list[_TrieEntry] }
        self._tables: dict[int, dict[tuple[int, ...], list[_TrieEntry]]] = {
            n: {} for n in range(1, self.max_prefix + 1)
        }
        self._num_entries: int = 0

    @property
    def num_entries(self) -> int:
        return self._num_entries

    def clear(self) -> None:
        for tbl in self._tables.values():
            tbl.clear()
        self._num_entries = 0

    def insert(
        self,
        tokens: Sequence[int],
        *,
        file_id: int,
        base_score: float = 1.0,
        kind: str = "def",
        allow_unigram: bool = False,
        max_continuation: int = 24,
    ) -> None:
        """Index all prefixes `p in [min_prefix, max_prefix]` starting at token offset 0 (and
        syntactically aligned internal offsets) pointing to their remaining continuation tokens."""
        toks = [int(t) for t in tokens if int(t) >= 0]
        seq_len = len(toks)
        if seq_len < 2:
            return

        lo_p = 1 if allow_unigram else self.min_prefix
        hi_p = min(self.max_prefix, seq_len - 1)
        for p in range(lo_p, hi_p + 1):
            key = tuple(toks[:p])
            cont = tuple(toks[p : p + max_continuation])
            if not cont:
                continue
            tbl = self._tables[p]
            bucket = tbl.get(key)
            entry = _TrieEntry(continuation=cont, file_id=file_id, base_score=base_score, kind=kind)
            if bucket is None:
                tbl[key] = [entry]
                self._num_entries += 1
            elif len(bucket) < self.max_per_key:
                # Deduplicate identical continuation from same file
                if not any(e.continuation == cont and e.file_id == file_id for e in bucket):
                    bucket.append(entry)
                    self._num_entries += 1

    def lookup(
        self,
        context_tokens: Sequence[int],
        max_draft: int = 16,
        *,
        file_weights: Sequence[float] | None = None,
        allow_unigram: bool = False,
    ) -> tuple[list[int], int, float]:
        """Return `(draft_tokens, matched_prefix_len, best_score)` for the longest matching AST prefix."""
        if max_draft <= 0 or not context_tokens:
            return [], 0, 0.0

        ctx_len = len(context_tokens)
        lo_p = 1 if allow_unigram else self.min_prefix
        hi_p = min(self.max_prefix, ctx_len)

        for p in range(hi_p, lo_p - 1, -1):
            key = tuple(int(t) for t in context_tokens[ctx_len - p :])
            bucket = self._tables[p].get(key)
            if not bucket:
                continue

            # Aggregate weighted votes by next token, favoring active/sibling/imported files
            next_votes: dict[int, float] = {}
            best_entry: _TrieEntry | None = None
            best_pair: tuple[float, float] = (-1.0, -1.0)
            fw_len = len(file_weights) if file_weights is not None else 0

            for entry in bucket:
                fw = file_weights[entry.file_id] if (file_weights is not None and 0 <= entry.file_id < fw_len) else 1.0
                w = entry.base_score * fw
                nt = entry.continuation[0]
                next_votes[nt] = next_votes.get(nt, 0.0) + w

            for entry in bucket:
                fw = file_weights[entry.file_id] if (file_weights is not None and 0 <= entry.file_id < fw_len) else 1.0
                w = entry.base_score * fw
                nt = entry.continuation[0]
                pair = (next_votes[nt], w)
                if pair > best_pair:
                    best_pair = pair
                    best_entry = entry

            if best_entry is not None:
                return list(best_entry.continuation[: int(max_draft)]), p, best_pair[0]

        return [], 0, 0.0


# ---------------------------------------------------------------------------
# Tier-0A: Current Conversation Suffix Index (mirrors SuffixPromptDrafter)
# ---------------------------------------------------------------------------


class _ConversationSuffixIndex:
    """Fast conversation-scoped suffix index returning both draft tokens and exact match length."""

    def __init__(
        self,
        *,
        min_n: int = 2,
        max_n: int = 12,
        max_positions_per_ngram: int = 32,
    ) -> None:
        self.min_n = int(min_n)
        self.max_n = int(max_n)
        self.max_positions_per_ngram = int(max_positions_per_ngram)
        self._tokens: list[int] = []
        self._index: dict[int, dict[tuple[int, ...], deque[int]]] = {
            n: {} for n in range(self.min_n, self.max_n + 1)
        }

    @property
    def num_tokens(self) -> int:
        return len(self._tokens)

    def reset(self) -> None:
        self._tokens.clear()
        for tbl in self._index.values():
            tbl.clear()

    def _index_range(self, start_pos: int, end_pos: int) -> None:
        tokens = self._tokens
        min_n = self.min_n
        max_n = self.max_n
        max_pos = self.max_positions_per_ngram
        index = self._index
        for pos in range(max(min_n, start_pos), end_pos + 1):
            max_span = min(max_n, pos)
            for n in range(min_n, max_span + 1):
                if tokens[pos - n] == _BOUNDARY_SENTINEL:
                    break
                key = tuple(tokens[pos - n : pos])
                if _BOUNDARY_SENTINEL in key:
                    break
                table = index[n]
                dq = table.get(key)
                if dq is None:
                    dq = deque(maxlen=max_pos)
                    table[key] = dq
                dq.append(pos)

    def seed(self, prompt_tokens: Sequence[int]) -> None:
        self.reset()
        if not prompt_tokens:
            return
        self._tokens.extend(int(t) for t in prompt_tokens)
        self._index_range(self.min_n, len(self._tokens))

    def index_reference(self, reference_tokens: Sequence[int]) -> None:
        if not reference_tokens:
            return
        if self._tokens and self._tokens[-1] != _BOUNDARY_SENTINEL:
            self._tokens.append(_BOUNDARY_SENTINEL)
        start = len(self._tokens)
        self._tokens.extend(int(t) for t in reference_tokens)
        self._index_range(start + self.min_n, len(self._tokens))

    def update(self, new_tokens: Sequence[int]) -> None:
        if not new_tokens:
            return
        old_len = len(self._tokens)
        self._tokens.extend(int(t) for t in new_tokens)
        self._index_range(old_len + 1, len(self._tokens))

    def _extended_match_len(self, context: Sequence[int], end_pos: int, base_n: int) -> int:
        tokens = self._tokens
        ctx_len = len(context)
        matched = base_n
        while matched < ctx_len and end_pos - matched - 1 >= 0:
            tok = tokens[end_pos - matched - 1]
            if tok == _BOUNDARY_SENTINEL or tok != context[ctx_len - matched - 1]:
                break
            matched += 1
        return matched

    def lookup(self, context_tokens: Sequence[int], max_draft: int = 16) -> tuple[list[int], int]:
        """Return `(draft_tokens, exact_matched_suffix_len)` from conversation history."""
        if max_draft <= 0 or len(context_tokens) < self.min_n or not self._tokens:
            return [], 0

        tokens = self._tokens
        total_len = len(tokens)
        ctx_len = len(context_tokens)
        hi_n = min(self.max_n, ctx_len)

        best_end: int | None = None
        best_match_len = 0

        for n in range(hi_n, self.min_n - 1, -1):
            key = tuple(int(t) for t in context_tokens[ctx_len - n :])
            positions = self._index[n].get(key)
            if not positions:
                continue

            valid_ends = [
                pos for pos in positions if pos < total_len and tokens[pos] != _BOUNDARY_SENTINEL
            ]
            if not valid_ends:
                continue

            if n == self.max_n and ctx_len > self.max_n:
                ext_lens = {pos: self._extended_match_len(context_tokens, pos, n) for pos in valid_ends}
                best_match_len = max(ext_lens.values())
                candidates = [pos for pos in valid_ends if ext_lens[pos] == best_match_len]
            else:
                best_match_len = n
                candidates = valid_ends

            next_counts = Counter(tokens[pos] for pos in candidates)
            best_end = max(candidates, key=lambda pos: (next_counts[tokens[pos]], pos))
            break

        if best_end is None:
            return [], 0

        draft: list[int] = []
        limit = min(total_len, best_end + int(max_draft))
        for idx in range(best_end, limit):
            tok = tokens[idx]
            if tok == _BOUNDARY_SENTINEL:
                break
            draft.append(tok)
        return draft, best_match_len


# ---------------------------------------------------------------------------
# WorkspaceSymbolDrafter (Tier-0A Conversation + Tier-0B Workspace & AST)
# ---------------------------------------------------------------------------


class WorkspaceSymbolDrafter:
    """Zero-GPU workspace-wide tokenized N-gram + Python AST Symbol Trie speculative drafter.

    Drop-in replacement for `SuffixPromptDrafter` inside `SpeculativeOrchestrator`:
        orchestrator = SpeculativeOrchestrator(
            target_model,
            suffix_drafter=WorkspaceSymbolDrafter(workspace_root, tokenizer, active_file=...),
        )
    """

    def __init__(
        self,
        workspace_root: Path | str | None,
        tokenizer: Any,
        *,
        active_file: Path | str | None = None,
        active_dir: Path | str | None = None,
        min_n: int = 2,
        max_n: int = 8,
        conv_min_n: int = 2,
        conv_max_n: int = 12,
        max_files: int = 200,
        max_file_bytes: int = 64 * 1024,
        max_total_bytes: int = 1_500_000,
        max_positions_per_ngram: int = 32,
        max_candidates_scan: int = 64,
        ws_override_margin: int = 1,
        ast_boost: float = 1.5,
        enable_ast: bool = True,
        detect_prompt_context: bool = True,
        extensions: Iterable[str] | None = None,
        skip_dirs: Iterable[str] | None = None,
        extra_ignore_patterns: Sequence[str] | None = None,
        auto_index: bool = True,
    ) -> None:
        if min_n < 1 or max_n < min_n:
            raise ValueError(f"Invalid workspace n-gram bounds: min_n={min_n}, max_n={max_n}")
        if conv_min_n < 1 or conv_max_n < conv_min_n:
            raise ValueError(f"Invalid conv n-gram bounds: conv_min_n={conv_min_n}, conv_max_n={conv_max_n}")

        self.workspace_root = Path(workspace_root).resolve() if workspace_root is not None else None
        self.tokenizer = tokenizer
        self.min_n = int(min_n)
        self.max_n = int(max_n)
        self.conv_min_n = int(conv_min_n)
        self.conv_max_n = int(conv_max_n)
        self.max_files = max(1, int(max_files))
        self.max_file_bytes = max(1024, int(max_file_bytes))
        self.max_total_bytes = max(4096, int(max_total_bytes))
        self.max_positions_per_ngram = max(1, int(max_positions_per_ngram))
        self.max_candidates_scan = max(8, int(max_candidates_scan))
        self.ws_override_margin = max(0, int(ws_override_margin))
        self.ast_boost = float(ast_boost)
        self.enable_ast = bool(enable_ast)
        self.detect_prompt_context = bool(detect_prompt_context)
        self.extensions = (
            frozenset(e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions)
            if extensions is not None
            else DEFAULT_SOURCE_EXTENSIONS
        )
        self.skip_dirs = (
            frozenset(skip_dirs) if skip_dirs is not None else DEFAULT_SKIP_DIRS
        )
        self.extra_ignore_patterns = list(extra_ignore_patterns) if extra_ignore_patterns else []

        self._active_file: Path | None = Path(active_file).resolve() if active_file is not None else None
        self._active_dir: Path | None = (
            Path(active_dir).resolve()
            if active_dir is not None
            else (self._active_file.parent if self._active_file is not None else None)
        )

        # Tier-0A: conversation suffix index
        self._conv = _ConversationSuffixIndex(
            min_n=self.conv_min_n,
            max_n=self.conv_max_n,
            max_positions_per_ngram=self.max_positions_per_ngram,
        )

        # Tier-0B: workspace packed rolling-hash corpus + AST symbol trie
        self._files: list[_IndexedFile] = []
        self._module_to_file_ids: dict[str, list[int]] = {}
        self._relpath_to_file_id: dict[str, int] = {}
        self._base_weights: list[float] = []
        self._prompt_boosts: dict[int, float] = {}
        self._effective_weights: list[float] = []

        self._corpus: np.ndarray = np.empty(0, dtype=np.int32)
        self._corpus_file_ids: np.ndarray = np.empty(0, dtype=np.int32)
        self._ngram_tables: dict[int, np.ndarray] = {}

        self._ast_symbols: list[ASTSymbolEntry] = []
        self._symbol_trie = SymbolTokenTrie(min_prefix=self.min_n, max_prefix=self.max_n)

        self._stats = WorkspaceIndexStats(
            workspace_root=str(self.workspace_root) if self.workspace_root else "",
            active_file=str(self._active_file) if self._active_file else None,
        )
        self._propose_stats: dict[str, int] = {
            "calls": 0,
            "conv_hits": 0,
            "ws_ngram_hits": 0,
            "ast_hits": 0,
            "misses": 0,
            "total_tokens_proposed": 0,
        }

        if auto_index and self.workspace_root is not None and self.workspace_root.exists():
            self.index_workspace(self.workspace_root)

    # ------------------------------------------------------------------
    # Properties & Inspection
    # ------------------------------------------------------------------

    @property
    def stats(self) -> WorkspaceIndexStats:
        return self._stats

    @property
    def propose_stats(self) -> dict[str, int]:
        return dict(self._propose_stats)

    @property
    def ast_symbols(self) -> list[ASTSymbolEntry]:
        return list(self._ast_symbols)

    @property
    def num_indexed_tokens(self) -> int:
        return self._conv.num_tokens + int(self._stats.total_tokens)

    @property
    def num_workspace_tokens(self) -> int:
        return int(self._stats.total_tokens)

    # ------------------------------------------------------------------
    # Workspace Scanning & Sub-100ms Vectorized Indexing
    # ------------------------------------------------------------------

    def _compute_path_proximity(self, abs_path: Path, rel_parts: tuple[str, ...]) -> float:
        if self._active_file is not None and abs_path == self._active_file:
            return 3.0
        if self._active_dir is not None:
            if abs_path.parent == self._active_dir:
                return 2.0
            try:
                abs_path.relative_to(self._active_dir)
                return 1.6
            except ValueError:
                pass
            try:
                self._active_dir.relative_to(abs_path.parent)
                return 1.4
            except ValueError:
                pass
        return 1.0

    def _recompute_file_weights(self) -> None:
        if not self._files:
            self._base_weights = []
            self._effective_weights = []
            return

        # Identify modules imported by the active file (if any)
        active_imports: set[str] = set()
        if self._active_file is not None:
            for f in self._files:
                if f.abs_path == self._active_file:
                    active_imports = set(f.imported_modules)
                    break

        base_weights: list[float] = []
        eff_weights: list[float] = []
        for f in self._files:
            prox = self._compute_path_proximity(f.abs_path, f.dir_parts)
            # Boost files whose module is imported by the active file
            if active_imports and f.module_name:
                if f.module_name in active_imports or any(
                    imp.endswith("." + f.module_name) or f.module_name.endswith("." + imp)
                    for imp in active_imports
                ):
                    prox = max(prox, 2.5)
            base_w = prox * f.recency_score
            base_weights.append(base_w)
            eff_weights.append(base_w * self._prompt_boosts.get(f.file_id, 1.0))

        self._base_weights = base_weights
        self._effective_weights = eff_weights

    def set_active_file(self, active_file: Path | str | None) -> None:
        """Update active file proximity & imported-module boosts in <1ms without re-tokenizing."""
        self._active_file = Path(active_file).resolve() if active_file is not None else None
        self._active_dir = self._active_file.parent if self._active_file is not None else None
        self._stats.active_file = str(self._active_file) if self._active_file else None
        self._recompute_file_weights()

    def boost_modules(self, module_names: Iterable[str], multiplier: float = 2.5) -> None:
        """Dynamically boost workspace files matching any of `module_names` (or rel paths)."""
        mult = max(1.0, float(multiplier))
        for raw in module_names:
            name = raw.strip()
            if not name:
                continue
            # Match by module name or suffix
            if name in self._module_to_file_ids:
                for fid in self._module_to_file_ids[name]:
                    self._prompt_boosts[fid] = max(self._prompt_boosts.get(fid, 1.0), mult)
            else:
                for mod, fids in self._module_to_file_ids.items():
                    if mod.endswith("." + name) or name.endswith("." + mod):
                        for fid in fids:
                            self._prompt_boosts[fid] = max(self._prompt_boosts.get(fid, 1.0), mult)
            # Match by relative path / filename
            if name in self._relpath_to_file_id:
                fid = self._relpath_to_file_id[name]
                self._prompt_boosts[fid] = max(self._prompt_boosts.get(fid, 1.0), mult)
            else:
                for rel, fid in self._relpath_to_file_id.items():
                    if rel.endswith("/" + name) or rel == name:
                        self._prompt_boosts[fid] = max(self._prompt_boosts.get(fid, 1.0), mult)

        if self._base_weights:
            self._effective_weights = [
                bw * self._prompt_boosts.get(fid, 1.0) for fid, bw in enumerate(self._base_weights)
            ]

    def _clear_workspace(self) -> None:
        self._files.clear()
        self._module_to_file_ids.clear()
        self._relpath_to_file_id.clear()
        self._base_weights.clear()
        self._prompt_boosts.clear()
        self._effective_weights.clear()
        self._corpus = np.empty(0, dtype=np.int32)
        self._corpus_file_ids = np.empty(0, dtype=np.int32)
        self._ngram_tables.clear()
        self._ast_symbols.clear()
        self._symbol_trie.clear()
        self._stats = WorkspaceIndexStats(
            workspace_root=str(self.workspace_root) if self.workspace_root else "",
            active_file=str(self._active_file) if self._active_file else None,
        )

    def index_workspace(self, workspace_root: Path | str | None = None) -> WorkspaceIndexStats:
        """Scan, tokenize, build packed rolling-hash n-gram tables (n=min_n..max_n), and parse Python ASTs."""
        t_start = time.perf_counter()
        if workspace_root is not None:
            self.workspace_root = Path(workspace_root).resolve()

        self._clear_workspace()
        root = self.workspace_root
        if root is None or not root.exists():
            return self._stats

        gi = _GitIgnoreMatcher.from_root(root, extra_patterns=self.extra_ignore_patterns)
        candidates: list[tuple[float, float, Path, str, int]] = []
        # tuple: (proximity, mtime, abs_path, rel_posix, size_bytes)
        files_scanned = 0
        files_skipped = 0

        for dirpath, dirnames, filenames in os.walk(root):
            cur_dir = Path(dirpath)
            rel_dir = cur_dir.relative_to(root).as_posix()
            # Prune skipped / gitignored directories in place
            kept_dirs: list[str] = []
            for d in dirnames:
                if d in self.skip_dirs:
                    continue
                d_rel = d if rel_dir == "." else f"{rel_dir}/{d}"
                if gi.is_ignored(d_rel, is_dir=True):
                    continue
                kept_dirs.append(d)
            dirnames[:] = kept_dirs

            for fname in filenames:
                files_scanned += 1
                ext = Path(fname).suffix.lower()
                if ext not in self.extensions:
                    files_skipped += 1
                    continue
                rel_posix = fname if rel_dir == "." else f"{rel_dir}/{fname}"
                if gi.is_ignored(rel_posix, is_dir=False):
                    files_skipped += 1
                    continue
                abs_path = cur_dir / fname
                try:
                    st = abs_path.stat()
                except OSError:
                    files_skipped += 1
                    continue
                if st.st_size == 0 or st.st_size > self.max_file_bytes:
                    files_skipped += 1
                    continue
                prox = self._compute_path_proximity(abs_path, tuple(rel_posix.split("/")[:-1]))
                candidates.append((prox, float(st.st_mtime), abs_path, rel_posix, int(st.st_size)))

        # Pick highest-priority files up to (max_files, max_total_bytes)
        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        selected: list[tuple[float, float, Path, str, str, int]] = []
        total_bytes = 0

        for prox, mtime, abs_path, rel_posix, size_bytes in candidates:
            if len(selected) >= self.max_files:
                files_skipped += 1
                continue
            if total_bytes + size_bytes > self.max_total_bytes and selected:
                files_skipped += 1
                continue
            try:
                raw_bytes = abs_path.read_bytes()
            except OSError:
                files_skipped += 1
                continue
            # Skip binary files
            if b"\x00" in raw_bytes[:512]:
                files_skipped += 1
                continue
            text = raw_bytes.decode("utf-8", errors="ignore")
            if not text.strip():
                files_skipped += 1
                continue
            selected.append((prox, mtime, abs_path, rel_posix, text, len(raw_bytes)))
            total_bytes += len(raw_bytes)

        if not selected:
            self._stats = WorkspaceIndexStats(
                workspace_root=str(root),
                files_scanned=files_scanned,
                files_indexed=0,
                files_skipped=files_skipped,
                index_time_ms=(time.perf_counter() - t_start) * 1000.0,
                active_file=str(self._active_file) if self._active_file else None,
            )
            return self._stats

        # Order selected files in ASCENDING (proximity, mtime) so the highest-proximity & newest files
        # get the largest corpus offsets (making O(1) tail slices of packed hash buckets prioritize them!)
        selected.sort(key=lambda item: (item[0], item[1]))

        mtimes = [item[1] for item in selected]
        min_mt = min(mtimes)
        span_mt = max(max(mtimes) - min_mt, 1.0)

        # 1. Batch tokenize all selected workspace files in one fast pass
        t_tok0 = time.perf_counter()
        texts = [item[4] for item in selected]
        tokenized_files = _batch_encode_texts(self.tokenizer, texts)
        tok_ms = (time.perf_counter() - t_tok0) * 1000.0

        # 2. Extract Python AST symbols & import dependency graph
        t_ast0 = time.perf_counter()
        raw_ast_entries: list[ASTSymbolEntry] = []
        corpus_chunks: list[np.ndarray] = []
        file_id_chunks: list[np.ndarray] = []
        running_tokens = 0

        for fid, (item, tok_ids) in enumerate(zip(selected, tokenized_files)):
            _, mtime, abs_path, rel_posix, text, _ = item
            if not tok_ids:
                continue
            if running_tokens + len(tok_ids) + 1 > _MAX_CORPUS_TOKENS:
                tok_ids = tok_ids[: max(0, _MAX_CORPUS_TOKENS - running_tokens - 1)]
                if not tok_ids:
                    break

            recency = 0.5 + 0.5 * ((mtime - min_mt) / span_mt)
            mod_name = _path_to_module_name(rel_posix) if rel_posix.endswith((".py", ".pyi")) else ""
            imported_mods: set[str] = set()

            if self.enable_ast and rel_posix.endswith((".py", ".pyi")):
                file_entries, imported_mods = _extract_python_ast_snippets(text, rel_posix, fid)
                raw_ast_entries.extend(file_entries)

            rec = _IndexedFile(
                file_id=len(self._files),
                rel_path=rel_posix,
                abs_path=abs_path,
                dir_parts=tuple(rel_posix.split("/")[:-1]),
                module_name=mod_name,
                mtime=mtime,
                recency_score=recency,
                num_tokens=len(tok_ids),
                imported_modules=imported_mods,
            )
            actual_fid = rec.file_id
            # Fix file_id on AST entries if earlier empty files were skipped
            if actual_fid != fid and raw_ast_entries:
                for e in reversed(raw_ast_entries):
                    if e.file_id == fid:
                        e.file_id = actual_fid
                    else:
                        break

            self._files.append(rec)
            self._relpath_to_file_id[rel_posix] = actual_fid
            if mod_name:
                self._module_to_file_ids.setdefault(mod_name, []).append(actual_fid)
                short_mod = mod_name.rsplit(".", 1)[-1]
                self._module_to_file_ids.setdefault(short_mod, []).append(actual_fid)

            arr = np.asarray(tok_ids, dtype=np.int32)
            corpus_chunks.append(arr)
            corpus_chunks.append(np.array([_BOUNDARY_SENTINEL], dtype=np.int32))
            file_id_chunks.append(np.full(len(tok_ids) + 1, actual_fid, dtype=np.int32))
            running_tokens += len(tok_ids) + 1

        # Batch-tokenize AST snippets (both bare & BPE space-prefixed variants for `def`/`class`)
        if raw_ast_entries:
            ast_texts: list[str] = []
            variant_map: list[tuple[int, bool]] = []  # (entry_idx, is_space_variant)
            for idx_e, e in enumerate(raw_ast_entries):
                ast_texts.append(e.snippet)
                variant_map.append((idx_e, False))
                if e.kind in ("def", "class", "attr") and not e.snippet.startswith((" ", "\t")):
                    ast_texts.append(" " + e.snippet)
                    variant_map.append((idx_e, True))

            ast_tok_lists = _batch_encode_texts(self.tokenizer, ast_texts)
            kind_scores = {"import": 1.35, "def": 1.25, "class": 1.25, "attr": 1.10, "const": 1.05}
            added_entries: set[int] = set()
            for (idx_e, is_sp), toks in zip(variant_map, ast_tok_lists):
                if len(toks) < 2:
                    continue
                entry = raw_ast_entries[idx_e]
                if not is_sp:
                    entry.tokens = toks
                    if idx_e not in added_entries:
                        self._ast_symbols.append(entry)
                        added_entries.add(idx_e)
                allow_uni = (not is_sp) and len(entry.name) >= 8 and entry.kind in ("class", "def")
                self._symbol_trie.insert(
                    toks,
                    file_id=entry.file_id,
                    base_score=kind_scores.get(entry.kind, 1.0),
                    kind=entry.kind,
                    allow_unigram=allow_uni,
                )
        ast_ms = (time.perf_counter() - t_ast0) * 1000.0

        # 3. Build vectorized packed 64-bit NumPy rolling-hash n-gram index (n = min_n..max_n)
        t_ng0 = time.perf_counter()
        if corpus_chunks:
            self._corpus = np.concatenate(corpus_chunks)
            self._corpus_file_ids = np.concatenate(file_id_chunks)
            self._build_packed_ngram_tables()
        ng_ms = (time.perf_counter() - t_ng0) * 1000.0

        self._recompute_file_weights()

        total_tokens = sum(f.num_tokens for f in self._files)
        self._stats = WorkspaceIndexStats(
            workspace_root=str(root),
            files_scanned=files_scanned,
            files_indexed=len(self._files),
            files_skipped=files_skipped,
            total_bytes=total_bytes,
            total_tokens=total_tokens,
            ast_symbols_extracted=len(self._ast_symbols),
            index_time_ms=(time.perf_counter() - t_start) * 1000.0,
            tokenize_time_ms=tok_ms,
            ngram_build_time_ms=ng_ms,
            ast_time_ms=ast_ms,
            active_file=str(self._active_file) if self._active_file else None,
        )
        return self._stats

    def _build_packed_ngram_tables(self) -> None:
        """Build sorted uint64 `(hash40 << 24) | end_pos` arrays for every `n in [min_n, max_n]`."""
        self._ngram_tables.clear()
        corpus = self._corpus
        total_len = int(corpus.shape[0])
        if total_len < self.min_n + 1:
            return

        with np.errstate(over="ignore"):
            u = (corpus.astype(np.uint64) + np.uint64(1)) * _HASH_MIX
            valid_tok = corpus >= 0

            h = u.copy()
            v = valid_tok.copy()

            # Build rolling hashes incrementally from length 1 up to max_n
            for n in range(1, self.max_n + 1):
                if total_len <= n:
                    break
                if n > 1:
                    h = (h[:-1] * _HASH_MULT) ^ u[n - 1 :]
                    v = v[:-1] & valid_tok[n - 1 :]

                if n < self.min_n:
                    continue

                # Only store occurrences that have at least one valid continuation token at `end_pos`
                has_cont = np.empty_like(v)
                has_cont[:-1] = valid_tok[n:]
                has_cont[-1] = False
                mask = v & has_cont

                starts = np.flatnonzero(mask)
                if starts.size == 0:
                    continue
                end_pos = (starts + n).astype(np.uint64)
                hm = h[starts]
                h40 = ((hm ^ (hm >> _POS_BITS)) & _HASH_MASK) << _POS_BITS
                packed = h40 | end_pos
                packed.sort()
                self._ngram_tables[n] = packed

    # ------------------------------------------------------------------
    # SuffixPromptDrafter-Compatible Conversation API
    # ------------------------------------------------------------------

    def reset(self, *, clear_workspace: bool = False) -> None:
        """Reset Tier-0A conversation suffix state (preserving Tier-0B workspace index by default)."""
        self._conv.reset()
        self._prompt_boosts.clear()
        if clear_workspace:
            self._clear_workspace()
        elif self._base_weights:
            self._effective_weights = list(self._base_weights)

    def seed(self, prompt_tokens: Sequence[int]) -> None:
        """Seed Tier-0A conversation suffix index and auto-boost workspace files referenced in prompt."""
        self._conv.seed(prompt_tokens)
        self._prompt_boosts.clear()
        if self._base_weights:
            self._effective_weights = list(self._base_weights)

        if self.detect_prompt_context and self._files and prompt_tokens:
            prompt_text = _safe_decode_tokens(self.tokenizer, prompt_tokens[-1024:])
            if prompt_text:
                refs: set[str] = set()
                for m in _MODULE_REF_RE.findall(prompt_text):
                    refs.add(m)
                for fref in _FILE_REF_RE.findall(prompt_text):
                    refs.add(fref)
                    refs.add(Path(fref).name)
                if refs:
                    self.boost_modules(refs, multiplier=2.5)

    def index_reference(self, reference_tokens: Sequence[int]) -> None:
        """Index auxiliary reference tokens into Tier-0A without resetting."""
        self._conv.index_reference(reference_tokens)

    def update(self, new_tokens: Sequence[int]) -> None:
        """Incrementally append newly generated/accepted tokens to Tier-0A live suffix index."""
        self._conv.update(new_tokens)

    # ------------------------------------------------------------------
    # Fast Tier-0B Workspace Corpus Lookup (< 0.05 ms)
    # ------------------------------------------------------------------

    def _compute_suffix_hashes(self, tail: Sequence[int]) -> dict[int, int]:
        """Compute 40-bit hashes matching `_build_packed_ngram_tables` for every suffix length in `tail`."""
        m = len(tail)
        hashes: dict[int, int] = {}
        # Suffix of length n starts at index (m - n) and runs forward to m - 1
        for n in range(self.min_n, min(self.max_n, m) + 1):
            start = m - n
            h = 0
            for j in range(start, m):
                tv = ((int(tail[j]) + 1) * _PY_HASH_MIX) & _PY_MASK64
                if j == start:
                    h = tv
                else:
                    h = (((h * _PY_HASH_MULT) & _PY_MASK64) ^ tv) & _PY_MASK64
            hashes[n] = (h ^ (h >> 24)) & _PY_HASH_MASK
        return hashes

    def _ws_extended_match_len(self, context: Sequence[int], end_pos: int, base_n: int, cap: int = 64) -> int:
        corpus = self._corpus
        ctx_len = len(context)
        matched = base_n
        max_m = min(ctx_len, end_pos, cap)
        while matched < max_m:
            tok = int(corpus[end_pos - matched - 1])
            if tok == _BOUNDARY_SENTINEL or tok != int(context[ctx_len - matched - 1]):
                break
            matched += 1
        return matched

    def _lookup_workspace_ngrams(
        self,
        context_tokens: Sequence[int],
        max_draft: int,
    ) -> tuple[list[int], int, float]:
        """Query Tier-0B packed rolling-hash tables for the best workspace continuation."""
        if not self._ngram_tables or max_draft <= 0 or len(context_tokens) < self.min_n:
            return [], 0, 0.0

        corpus = self._corpus
        corpus_len = int(corpus.shape[0])
        file_ids = self._corpus_file_ids
        weights = self._effective_weights
        ctx_len = len(context_tokens)
        hi_n = min(self.max_n, ctx_len)
        tail = [int(t) for t in context_tokens[ctx_len - hi_n :]]
        hashes = self._compute_suffix_hashes(tail)

        for n in range(hi_n, self.min_n - 1, -1):
            packed = self._ngram_tables.get(n)
            if packed is None or packed.size == 0:
                continue
            h40 = hashes.get(n)
            if h40 is None:
                continue

            lo_key = np.uint64(h40) << _POS_BITS
            hi_key = lo_key | _POS_MASK
            lo = int(np.searchsorted(packed, lo_key, side="left"))
            if lo >= packed.size:
                continue
            hi = int(np.searchsorted(packed, hi_key, side="right"))
            if hi <= lo:
                continue

            # Sample up to max_candidates_scan positions, prioritizing highest-proximity tail slice
            count = hi - lo
            if count <= self.max_candidates_scan:
                cand_slice = packed[lo:hi]
            else:
                # Take top 3/4 from tail (highest proximity/recency files) + 1/4 strided across rest
                tail_k = (3 * self.max_candidates_scan) // 4
                head_k = self.max_candidates_scan - tail_k
                head_end = hi - tail_k
                step = max(1, (head_end - lo) // max(1, head_k))
                cand_slice = np.concatenate([packed[lo:head_end:step][:head_k], packed[head_end:hi]])

            positions = (cand_slice & _POS_MASK).tolist()
            expected_suffix = tail[hi_n - n :]

            # Verify exact token equality (eliminates any 40-bit hash collision)
            valid_ends: list[int] = []
            for pos in positions:
                if pos < n or pos >= corpus_len:
                    continue
                if int(corpus[pos]) == _BOUNDARY_SENTINEL:
                    continue
                if corpus[pos - n : pos].tolist() == expected_suffix:
                    valid_ends.append(pos)

            if not valid_ends:
                continue

            # Left-extend past max_n when possible
            if n == self.max_n and ctx_len > self.max_n:
                ext_map = {pos: self._ws_extended_match_len(context_tokens, pos, n) for pos in valid_ends}
                best_match_len = max(ext_map.values())
                candidates = [pos for pos in valid_ends if ext_map[pos] == best_match_len]
            else:
                best_match_len = n
                candidates = valid_ends

            # Weighted frequency + file proximity + recency voting on the immediate next token
            next_votes: dict[int, float] = {}
            for pos in candidates:
                nt = int(corpus[pos])
                fid = int(file_ids[pos])
                w = weights[fid] if 0 <= fid < len(weights) else 1.0
                next_votes[nt] = next_votes.get(nt, 0.0) + w

            best_end = max(
                candidates,
                key=lambda pos: (
                    next_votes[int(corpus[pos])],
                    weights[int(file_ids[pos])] if 0 <= int(file_ids[pos]) < len(weights) else 1.0,
                    pos,
                ),
            )
            best_score = next_votes[int(corpus[best_end])]

            draft: list[int] = []
            limit = min(corpus_len, best_end + int(max_draft))
            for idx in range(best_end, limit):
                tok = int(corpus[idx])
                if tok == _BOUNDARY_SENTINEL:
                    break
                draft.append(tok)
            if draft:
                return draft, best_match_len, best_score

        return [], 0, 0.0

    # ------------------------------------------------------------------
    # Unified Cascade Propose (Tier-0A Conversation + Tier-0B Workspace/AST)
    # ------------------------------------------------------------------

    def propose(self, sequence: Sequence[int], max_draft: int = 16) -> DraftProposal:
        """Propose up to `max_draft` tokens by cascading Tier-0A conversation & Tier-0B workspace/AST."""
        t0 = time.perf_counter()
        self._propose_stats["calls"] += 1

        if max_draft <= 0 or not sequence:
            self._propose_stats["misses"] += 1
            return DraftProposal(
                tokens=[],
                draft_probs=None,
                tier="workspace",
                draft_time_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # 1. Tier-0A: Current conversation prompt + generation suffix index
        conv_tokens, conv_len = self._conv.lookup(sequence, max_draft=max_draft)

        # 2. Tier-0B: Workspace corpus token n-gram index + Python AST symbol trie
        ws_tokens, ws_len, ws_score = self._lookup_workspace_ngrams(sequence, max_draft=max_draft)
        ast_tokens, ast_len, ast_score = (
            self._symbol_trie.lookup(
                sequence,
                max_draft=max_draft,
                file_weights=self._effective_weights,
                allow_unigram=(conv_len == 0 and ws_len == 0),
            )
            if self._symbol_trie.num_entries > 0
            else ([], 0, 0.0)
        )

        # Pick strongest Tier-0B candidate (Workspace N-gram vs AST Symbol Trie)
        b_tokens: list[int] = []
        b_len = 0
        b_tier = "workspace"
        if ast_tokens and (
            ast_len > ws_len or (ast_len == ws_len and ast_score * self.ast_boost >= ws_score)
        ):
            b_tokens = ast_tokens
            b_len = ast_len
            b_tier = "workspace_ast"
        elif ws_tokens:
            b_tokens = ws_tokens
            b_len = ws_len
            b_tier = "workspace"

        # Arbitrate Tier-0A (conversation) vs Tier-0B (workspace/AST):
        # Conversation wins unless workspace finds a strictly longer match by `ws_override_margin`
        if conv_tokens and (b_len < conv_len + self.ws_override_margin):
            self._propose_stats["conv_hits"] += 1
            self._propose_stats["total_tokens_proposed"] += len(conv_tokens)
            return DraftProposal(
                tokens=conv_tokens,
                draft_probs=None,
                tier="suffix",
                draft_time_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if b_tokens:
            if b_tier == "workspace_ast":
                self._propose_stats["ast_hits"] += 1
            else:
                self._propose_stats["ws_ngram_hits"] += 1
            self._propose_stats["total_tokens_proposed"] += len(b_tokens)
            return DraftProposal(
                tokens=b_tokens,
                draft_probs=None,
                tier=b_tier,
                draft_time_ms=(time.perf_counter() - t0) * 1000.0,
            )

        self._propose_stats["misses"] += 1
        return DraftProposal(
            tokens=[],
            draft_probs=None,
            tier="workspace",
            draft_time_ms=(time.perf_counter() - t0) * 1000.0,
        )


__all__ = [
    "ASTSymbolEntry",
    "DEFAULT_SKIP_DIRS",
    "DEFAULT_SOURCE_EXTENSIONS",
    "SymbolTokenTrie",
    "WorkspaceIndexStats",
    "WorkspaceSymbolDrafter",
]
