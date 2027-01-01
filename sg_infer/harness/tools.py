"""Sandboxed developer tool execution layer, policy enforcement, and speculative prefetch integration.

Implements ``ToolPolicy``, ``ToolSpec``, ``ToolExecutionResult``, and ``ToolRegistry`` for
``sg-harness`` on Apple Silicon:
  * Strict workspace root confinement (rejects ``..`` escapes, out-of-workspace absolute paths,
    and escaping symlinks across read, write, edit, glob, grep, list, and stat tools).
  * Deterministic OpenAI function-calling schema export sorted by tool name and property keys
    for ``RadixPrefixCache`` prefix stability and 100% ``llguidance`` ``ToolGrammarCompiler``
    compatibility (both ``xml_atem`` and ``json`` dialects).
  * Built-in read-only tools (speculative-prefetch-safe) and mutating tools (never prefetched;
    blocked when ``allow_mutations=False`` or denied by ``approval_callback``).
  * Prefetch-aware parallel batch execution: reuses completed/in-flight ``SpeculativeToolPrefetcher``
    results with exact ``prefetch_hit`` and ``saved_ms`` tracking, runs remaining independent
    read-only calls concurrently via ``ThreadPoolExecutor``, and executes mutating calls
    sequentially at causal barriers for safety.
"""

from __future__ import annotations

import ast
import copy
import difflib
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from sg_infer.harness.code_tools import TraceLogStore

from sg_infer.harness.tool_protocol import (
    _JSON_TO_PY_LITERALS,
    CoercionResult,
    _replace_literals_outside_strings,
    coerce_and_validate_arguments,
    repair_tool_call_json,
)
from sg_infer.server.spec_tool_prefetch import (
    MUTATING_TOOL_DENYLIST,
    PrefetchResult,
    SpeculativeToolPrefetcher,
    _canonical_args_key,
)
from sg_infer.types import ToolCallResult

DEFAULT_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "__pycache__",
        "node_modules",
    }
)

DEFAULT_SANDBOX_READ_DENY_HOME_SUBPATHS: tuple[str, ...] = (
    ".ssh",
    ".aws",
    ".gnupg",
    ".kube",
    "Library/Keychains",
)

_MACOS_SANDBOX_EXEC_BIN: str = "/usr/bin/sandbox-exec"

SEARCH_DOCS_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".md",
        ".txt",
        ".json",
        ".csv",
        ".py",
        ".yaml",
        ".yml",
        ".rst",
        ".log",
    }
)

_SEARCH_DOCS_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "what",
        "where",
        "which",
        "with",
    }
)

_SEARCH_DOCS_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_./:-]*[a-z0-9]|[a-z0-9]+")
_SEARCH_DOCS_SUBTOKEN_RE = re.compile(r"[a-z0-9]+")
_MD_HEADING_RE = re.compile(r"^\s*#{1,6}\s+(.+?)\s*#*\s*$")
_PY_DEF_RE = re.compile(r"^\s*(?:async\s+def|def|class)\s+([A-Za-z_][A-Za-z0-9_]*)")
_YAML_TOP_KEY_RE = re.compile(r"^([A-Za-z0-9_.-]+)\s*:")

_SCHEMA_STRIP_KEYS: frozenset[str] = frozenset(
    {
        "$schema",
        "$id",
        "examples",
    }
)

_PATH_LIKE_ARG_KEYS: tuple[str, ...] = (
    "path",
    "file_path",
    "filepath",
    "root",
    "directory",
)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ToolError(Exception):
    """Base error raised during tool validation or execution."""


class WorkspaceBoundaryError(ToolError, PermissionError):
    """Raised when a path or glob pattern attempts to escape ``workspace_root``."""


class ToolPermissionError(ToolError, PermissionError):
    """Raised when a mutating tool is blocked by ``ToolPolicy``."""


class ToolArgumentError(ToolError, ValueError):
    """Raised when tool arguments fail schema or semantic validation."""


# ---------------------------------------------------------------------------
# Deterministic JSON Schema Canonicalization (RadixPrefixCache + llguidance)
# ---------------------------------------------------------------------------


def _canonicalize_schema_node(node: Any) -> Any:
    """Recursively sort JSON Schema keys and strip non-grammar metadata for determinism."""
    if isinstance(node, list):
        return [_canonicalize_schema_node(item) for item in node]
    if not isinstance(node, dict):
        return copy.deepcopy(node)

    out: dict[str, Any] = {}
    for key in sorted(node.keys()):
        if key in _SCHEMA_STRIP_KEYS:
            continue
        val = node[key]
        if key == "properties" and isinstance(val, dict):
            out["properties"] = {
                str(prop_name): _canonicalize_schema_node(prop_schema)
                for prop_name, prop_schema in sorted(val.items(), key=lambda kv: str(kv[0]))
            }
        elif key == "required" and isinstance(val, list):
            out["required"] = sorted({str(r) for r in val})
        elif key in ("$defs", "definitions") and isinstance(val, dict):
            out[key] = {
                str(def_name): _canonicalize_schema_node(def_schema)
                for def_name, def_schema in sorted(val.items(), key=lambda kv: str(kv[0]))
            }
        else:
            out[key] = _canonicalize_schema_node(val)
    return out


def canonicalize_json_schema(schema: dict[str, Any] | None) -> dict[str, Any]:
    """Return a deterministic, ``llguidance``-compatible root object JSON Schema.

    Guarantees:
      * ``type == "object"``
      * ``properties`` dict with keys sorted alphabetically
      * ``required`` list sorted alphabetically and restricted to declared properties
      * ``additionalProperties`` set to ``False`` when unspecified
      * All nested dictionaries sorted recursively so serialized prompts stay byte-identical
        across turns for maximal ``RadixPrefixCache`` prefix hits.
    """
    raw = copy.deepcopy(schema) if isinstance(schema, dict) else {}
    cleaned = _canonicalize_schema_node(raw)
    if not isinstance(cleaned, dict):
        cleaned = {}

    cleaned["type"] = "object"
    props = cleaned.get("properties")
    if not isinstance(props, dict):
        props = {}
    sorted_props = {
        str(k): _canonicalize_schema_node(v)
        for k, v in sorted(props.items(), key=lambda kv: str(kv[0]))
    }
    cleaned["properties"] = sorted_props

    req_raw = cleaned.get("required")
    if isinstance(req_raw, list):
        cleaned["required"] = sorted({str(r) for r in req_raw if str(r) in sorted_props})
    else:
        cleaned["required"] = []

    if "additionalProperties" not in cleaned:
        cleaned["additionalProperties"] = False

    return {k: cleaned[k] for k in sorted(cleaned.keys())}


# ---------------------------------------------------------------------------
# Policy, Spec & Results
# ---------------------------------------------------------------------------


def _escape_seatbelt_literal(value: str) -> str:
    """Escape a filesystem path for safe embedding inside a macOS Seatbelt quoted string."""
    if "\x00" in value or "\n" in value or "\r" in value:
        raise ValueError(f"Unsupported control character in Seatbelt sandbox path: {value!r}")
    return value.replace("\\", "\\\\").replace('"', '\\"')


def build_macos_seatbelt_profile(
    workspace_root: Path,
    *,
    allow_network: bool = False,
    deny_home_subpaths: Sequence[str] = DEFAULT_SANDBOX_READ_DENY_HOME_SUBPATHS,
) -> str:
    """Build a macOS Seatbelt ``(version 1)`` kernel-sandbox profile for ``run_shell``.

    Enforces OS kernel confinement without Docker:
      * ``(allow default)`` keeps read-only system libs/interpreters (``/usr``, ``/bin``,
        ``/opt/homebrew``, ``/System``, ``/Library``, project ``.venv``) usable for ``python3``,
        ``pytest``, and ``git``.
      * ``(deny file-write*)`` blocks all writes globally, then selectively allows writes strictly
        under resolved ``workspace_root``, ``/tmp``, ``/private/tmp``, ``/private/var/folders``,
        and ``/dev/null``.
      * ``(deny file-read* ...)`` and ``(deny file-write* ...)`` block access to sensitive
        ``$HOME`` credential directories (e.g. ``~/.ssh``, ``~/.aws``, ``~/.gnupg``, ``~/.kube``,
        ``~/Library/Keychains``) even if ``workspace_root`` overlaps ``$HOME``.
      * ``(deny network-outbound)`` blocks outbound network connections when ``allow_network=False``.
    """
    ws_resolved = Path(workspace_root).expanduser().resolve()
    home_dir = Path.home().resolve()

    write_subpaths: list[str] = []
    for candidate in (
        str(ws_resolved),
        "/tmp",
        "/private/tmp",
        "/private/var/folders",
    ):
        if candidate not in write_subpaths:
            write_subpaths.append(candidate)

    deny_subpaths: list[str] = []
    for raw_sub in deny_home_subpaths:
        sub = str(raw_sub).strip()
        if not sub:
            continue
        sub_path = Path(sub).expanduser()
        if sub_path.is_absolute():
            raw_target = sub_path
        else:
            raw_target = home_dir / sub_path
        resolved_target = raw_target.resolve()
        for target_str in (str(raw_target), str(resolved_target)):
            if target_str not in deny_subpaths:
                deny_subpaths.append(target_str)

    lines: list[str] = [
        "(version 1)",
        "(allow default)",
        "(deny file-write*)",
        "(allow file-write*",
    ]
    for sp in write_subpaths:
        lines.append(f'  (subpath "{_escape_seatbelt_literal(sp)}")')
    lines.append('  (literal "/dev/null"))')

    if deny_subpaths:
        lines.append("(deny file-read*")
        for idx, dp in enumerate(deny_subpaths):
            closing = ")" if idx == len(deny_subpaths) - 1 else ""
            lines.append(f'  (subpath "{_escape_seatbelt_literal(dp)}")' + closing)
        lines.append("(deny file-write*")
        for idx, dp in enumerate(deny_subpaths):
            closing = ")" if idx == len(deny_subpaths) - 1 else ""
            lines.append(f'  (subpath "{_escape_seatbelt_literal(dp)}")' + closing)

    if not allow_network:
        lines.append("(deny network-outbound)")

    return "\n".join(lines) + "\n"


@dataclass
class ToolPolicy:
    """Sandbox, output-budget, timeout, and mutation policy for ``ToolRegistry``."""

    workspace_root: Path
    max_output_chars: int = 12000
    shell_timeout_s: float = 30.0
    allow_mutations: bool = True
    approval_callback: Callable[[str, dict[str, Any]], bool] | None = None
    read_approval_callback: Callable[[str, dict[str, Any]], bool] | None = None
    max_read_bytes: int = 512 * 1024
    skip_dirs: frozenset[str] = DEFAULT_SKIP_DIRS
    sandbox_shell: bool = False
    sandbox_allow_network: bool = False
    sandbox_extra_read_deny: tuple[str, ...] = DEFAULT_SANDBOX_READ_DENY_HOME_SUBPATHS
    sandbox_strict: bool = True
    enable_web_tools: bool = False

    def __post_init__(self) -> None:
        self.workspace_root = Path(self.workspace_root).expanduser().resolve()
        self.sandbox_extra_read_deny = tuple(str(p) for p in self.sandbox_extra_read_deny)
        if self.max_output_chars < 1:
            raise ValueError("max_output_chars must be >= 1")
        if self.shell_timeout_s <= 0:
            raise ValueError("shell_timeout_s must be > 0")
        if self.max_read_bytes < 1:
            raise ValueError("max_read_bytes must be >= 1")

    def resolve_path(self, raw_path: str | Path) -> Path:
        """Resolve ``raw_path`` and verify it stays strictly within ``workspace_root``.

        Rejects relative ``..`` escapes, out-of-workspace absolute paths, and symlinks
        resolving outside ``workspace_root``.
        """
        if isinstance(raw_path, Path):
            text = str(raw_path)
        elif isinstance(raw_path, str):
            text = raw_path
        else:
            raise ToolArgumentError(f"Expected path string, got {type(raw_path).__name__}")

        stripped = text.strip()
        if not stripped:
            raise ToolArgumentError("Path must be a non-empty string.")

        candidate = Path(stripped).expanduser()
        if not candidate.is_absolute():
            candidate = self.workspace_root / candidate
        resolved = candidate.resolve()

        if not resolved.is_relative_to(self.workspace_root):
            raise WorkspaceBoundaryError(
                f"Access denied: path {raw_path!r} resolves outside workspace root "
                f"{str(self.workspace_root)!r}. Use a path inside the workspace."
            )
        return resolved

    def relative_path(self, resolved_path: Path) -> str:
        """Format a confined path relative to ``workspace_root`` using POSIX separators."""
        rel = resolved_path.relative_to(self.workspace_root).as_posix()
        return rel if rel else "."

    def check_read_allowed(self, tool_name: str, arguments: dict[str, Any]) -> None:
        """Verify optional ``read_approval_callback`` permits executing a read-only tool."""
        if self.read_approval_callback is not None:
            approved = bool(self.read_approval_callback(tool_name, copy.deepcopy(arguments)))
            if not approved:
                owner = getattr(self.read_approval_callback, "__self__", None)
                reason = getattr(owner, "last_denial_reason", None)
                if isinstance(reason, str) and reason.strip():
                    raise ToolPermissionError(reason)
                raise ToolPermissionError(
                    f"Tool {tool_name!r} was denied by the read approval callback."
                )

    def check_mutation_allowed(self, tool_name: str, arguments: dict[str, Any]) -> None:
        """Verify policy & optional approval callback permit executing a mutating tool."""
        if not self.allow_mutations:
            raise ToolPermissionError(
                f"Tool {tool_name!r} is mutating and blocked by read-only policy "
                "(allow_mutations=False)."
            )
        if self.approval_callback is not None:
            approved = bool(self.approval_callback(tool_name, copy.deepcopy(arguments)))
            if not approved:
                owner = getattr(self.approval_callback, "__self__", None)
                reason = getattr(owner, "last_denial_reason", None)
                if isinstance(reason, str) and reason.strip():
                    raise ToolPermissionError(reason)
                raise ToolPermissionError(
                    f"Tool {tool_name!r} was denied by the mutation approval callback."
                )

    def truncate_output(self, text: str, *, max_chars: int | None = None) -> tuple[str, bool]:
        """Truncate tool output strictly within ``max_output_chars`` to protect local KV cache."""
        limit = self.max_output_chars if max_chars is None else min(int(max_chars), self.max_output_chars)
        limit = max(1, limit)
        if len(text) <= limit:
            return text, False

        # Compute exact notice budget so len(result) <= limit is strictly guaranteed.
        omitted = len(text) - limit
        notice = f"\n... [truncated {omitted} chars; limit={limit} chars]"
        if len(notice) >= limit:
            return text[:limit], True
        head_len = limit - len(notice)
        omitted = len(text) - head_len
        notice = f"\n... [truncated {omitted} chars; limit={limit} chars]"
        head_len = max(0, limit - len(notice))
        return text[:head_len] + notice, True

    def as_read_only(self) -> ToolPolicy:
        """Return a read-only clone of this policy (useful for read-only subagents)."""
        return ToolPolicy(
            workspace_root=self.workspace_root,
            max_output_chars=self.max_output_chars,
            shell_timeout_s=self.shell_timeout_s,
            allow_mutations=False,
            approval_callback=None,
            read_approval_callback=self.read_approval_callback,
            max_read_bytes=self.max_read_bytes,
            skip_dirs=self.skip_dirs,
            sandbox_shell=self.sandbox_shell,
            sandbox_allow_network=self.sandbox_allow_network,
            sandbox_extra_read_deny=self.sandbox_extra_read_deny,
            sandbox_strict=self.sandbox_strict,
            enable_web_tools=self.enable_web_tools,
        )


@dataclass(frozen=True)
class ToolHandlerOutput:
    """Rich return value for tool handlers that need both output text and error status."""

    output: str
    ok: bool = True
    error: str | None = None
    truncated: bool = False


ToolHandler = Callable[[dict[str, Any]], str | dict[str, Any] | ToolHandlerOutput]


@dataclass(frozen=True)
class ToolSpec:
    """Definition and handler binding for a single registered tool."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler
    read_only: bool = True
    source: str = "builtin"  # "builtin" | "mcp:<server>" | "custom"

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("ToolSpec.name must be a non-empty string")
        object.__setattr__(self, "parameters", canonicalize_json_schema(self.parameters))

    def to_openai_tool(self) -> dict[str, Any]:
        """Export deterministic OpenAI Chat Completions function-calling tool schema."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": copy.deepcopy(self.parameters),
            },
        }


@dataclass
class ToolExecutionResult:
    """Structured outcome of executing one tool call."""

    tool_call_id: str
    name: str
    ok: bool
    output: str
    error: str | None = None
    duration_ms: float = 0.0
    from_prefetch: bool = False
    saved_ms: float = 0.0
    truncated: bool = False
    coerced_keys: dict[str, str] = field(default_factory=dict)
    stripped_keys: list[str] = field(default_factory=list)

    @property
    def prefetch_hit(self) -> bool:
        """Alias for ``from_prefetch`` for telemetry/reporting clarity."""
        return self.from_prefetch

    def to_openai_tool_message(self) -> dict[str, Any]:
        """Format result as an OpenAI Chat Completions ``role='tool'`` message."""
        if self.ok:
            content = self.output
        elif self.error and self.output:
            content = f"Error: {self.error}\n{self.output}"
        elif self.error:
            content = f"Error: {self.error}"
        else:
            content = self.output or "Error: tool execution failed."
        return {
            "role": "tool",
            "tool_call_id": self.tool_call_id,
            "name": self.name,
            "content": content,
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize execution result including prefetch and coercion telemetry."""
        return {
            "tool_call_id": self.tool_call_id,
            "name": self.name,
            "ok": self.ok,
            "output": self.output,
            "error": self.error,
            "duration_ms": round(self.duration_ms, 3),
            "from_prefetch": self.from_prefetch,
            "prefetch_hit": self.prefetch_hit,
            "saved_ms": round(self.saved_ms, 3),
            "truncated": self.truncated,
            "coerced_keys": dict(self.coerced_keys),
            "stripped_keys": list(self.stripped_keys),
        }


# ---------------------------------------------------------------------------
# Argument Validation Helpers
# ---------------------------------------------------------------------------


def _expect_str(args: dict[str, Any], key: str, *, required: bool = False, default: str = "") -> str:
    if key not in args or args[key] is None:
        if required:
            raise ToolArgumentError(f"Missing required string argument {key!r}.")
        return default
    val = args[key]
    if not isinstance(val, str):
        raise ToolArgumentError(f"Argument {key!r} must be a string, got {type(val).__name__}.")
    return val


def _expect_int(
    args: dict[str, Any],
    key: str,
    *,
    default: int,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    if key not in args or args[key] is None:
        val = default
    else:
        raw = args[key]
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise ToolArgumentError(f"Argument {key!r} must be an integer, got {type(raw).__name__}.")
        val = raw
    if minimum is not None and val < minimum:
        raise ToolArgumentError(f"Argument {key!r} must be >= {minimum}, got {val}.")
    if maximum is not None and val > maximum:
        raise ToolArgumentError(f"Argument {key!r} must be <= {maximum}, got {val}.")
    return val


def _expect_number(
    args: dict[str, Any],
    key: str,
    *,
    default: float,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if key not in args or args[key] is None:
        val = float(default)
    else:
        raw = args[key]
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ToolArgumentError(f"Argument {key!r} must be a number, got {type(raw).__name__}.")
        val = float(raw)
    if minimum is not None and val < minimum:
        raise ToolArgumentError(f"Argument {key!r} must be >= {minimum}, got {val}.")
    if maximum is not None and val > maximum:
        raise ToolArgumentError(f"Argument {key!r} must be <= {maximum}, got {val}.")
    return val


def _expect_bool(args: dict[str, Any], key: str, *, default: bool) -> bool:
    if key not in args or args[key] is None:
        return default
    raw = args[key]
    if not isinstance(raw, bool):
        raise ToolArgumentError(f"Argument {key!r} must be a boolean, got {type(raw).__name__}.")
    return raw


# ---------------------------------------------------------------------------
# Schema-Aware Argument Coercion, Atomic Syntax Guards & File Helpers
# ---------------------------------------------------------------------------


def _coerce_and_validate_spec(spec: ToolSpec, arguments: Any) -> CoercionResult:
    """Coerce aliases/types and validate ``arguments`` against ``spec.parameters``."""
    coercion = coerce_and_validate_arguments(spec.name, arguments, spec.parameters)
    if not coercion.ok:
        raise ToolArgumentError(coercion.error or f"Invalid arguments for {spec.name!r}.")
    return coercion


def _validate_arguments_against_spec(spec: ToolSpec, arguments: Any) -> dict[str, Any]:
    """Validate and coerce tool arguments against ``spec.parameters``."""
    return _coerce_and_validate_spec(spec, arguments).arguments


_JSON_MARKDOWN_FENCE_RE = re.compile(
    r"^\s*```(?:json|JSON)?[ \t]*\r?\n?(.*?)\r?\n?[ \t]*```\s*$",
    re.DOTALL,
)


def _unescape_structural_ws_outside_json_strings(text: str) -> str:
    """Convert literal ``\\n``/``\\r``/``\\t`` outside quoted strings to real whitespace.

    Small local models frequently double-escape pretty-printing newlines inside a tool call's
    JSON ``content`` string (e.g., ``{\\n  "urgent": [...]\\n}``), causing ``json.loads`` to
    fail at line 1 column 2. Characters inside single- or double-quoted strings are never modified.
    """
    if "\\" not in text:
        return text
    out: list[str] = []
    in_quote: str | None = None
    escape = False
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if in_quote is not None:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == in_quote:
                in_quote = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_quote = ch
            out.append(ch)
            i += 1
            continue
        if ch == "\\" and i + 1 < n and text[i + 1] in ("n", "r", "t"):
            nxt = text[i + 1]
            out.append("\n" if nxt == "n" else ("\r" if nxt == "r" else "\t"))
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _has_single_quote_outside_double_quotes(text: str) -> bool:
    """Return True if a single quote ``'`` appears outside double-quoted JSON strings."""
    in_dq = False
    escape = False
    for ch in text:
        if in_dq:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_dq = False
            continue
        if ch == '"':
            in_dq = True
        elif ch == "'":
            return True
    return False


def _is_safe_json_literal_ast(node: ast.AST, *, depth: int = 0) -> bool:
    """Allow strictly JSON-compatible Python literal AST nodes (zero ``eval()``)."""
    if depth > 64:
        return False
    if isinstance(node, ast.Constant):
        return type(node.value) in (str, int, float, bool, type(None))
    if isinstance(node, ast.UnaryOp):
        return (
            isinstance(node.op, (ast.UAdd, ast.USub))
            and isinstance(node.operand, ast.Constant)
            and type(node.operand.value) in (int, float)
        )
    if isinstance(node, (ast.List, ast.Tuple)):
        return all(_is_safe_json_literal_ast(elt, depth=depth + 1) for elt in node.elts)
    if isinstance(node, ast.Dict):
        return all(
            k is not None
            and isinstance(k, ast.Constant)
            and type(k.value) is str
            and _is_safe_json_literal_ast(v, depth=depth + 1)
            for k, v in zip(node.keys, node.values, strict=True)
        )
    return False


def _try_python_literal_to_json(text: str) -> str | None:
    """Safely convert a single-quoted Python ``dict``/``list`` literal into valid double-quoted JSON.

    Only activates when single quotes appear outside double-quoted strings (so double-quoted
    malformed JSON like trailing-comma ``{"a": 1,}`` is still strictly rejected) and validates
    the AST before calling ``ast.literal_eval``.
    """
    stripped = text.strip()
    if not stripped or not _has_single_quote_outside_double_quotes(stripped):
        return None
    if not (
        (stripped.startswith("{") and stripped.endswith("}"))
        or (stripped.startswith("[") and stripped.endswith("]"))
    ):
        return None
    py_text = _replace_literals_outside_strings(stripped, _JSON_TO_PY_LITERALS)
    try:
        tree = ast.parse(py_text, mode="eval")
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return None
    if not isinstance(tree.body, (ast.Dict, ast.List)) or not _is_safe_json_literal_ast(tree.body):
        return None
    try:
        val = ast.literal_eval(tree)
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return None
    if not isinstance(val, (dict, list)):
        return None
    if isinstance(val, dict) and not all(type(k) is str for k in val):
        return None
    return json.dumps(val, indent=2, ensure_ascii=False) + "\n"


def _try_close_eof_json_delimiters(text: str, *, max_missing: int = 2) -> str | None:
    """Safely close 1–2 missing outer ``}`` / ``]`` delimiters at EOF of otherwise-valid JSON.

    Small local models frequently omit the final closing ``}`` of a JSON file payload embedded
    inside a ``write_file`` JSON tool call because the outer tool-call ``}}`` visually mimics
    it. This helper ONLY repairs strictly EOF-missing outer delimiters:
      * Rejects inputs not starting with ``{`` or ``[``
      * Rejects inputs ending inside an unclosed double-quoted string literal
      * Rejects mismatched internal closing delimiters or trailing commas (``json.loads`` fails)
      * Rejects inputs missing more than ``max_missing`` (default 2) delimiters
      * Verifies ``json.loads(repaired)`` succeeds and yields a ``dict`` or ``list``
    """
    stripped = text.strip()
    if not stripped or stripped[0] not in "{[":
        return None

    stack: list[str] = []
    in_str = False
    escape = False
    for ch in stripped:
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            stack.append("}")
        elif ch == "[":
            stack.append("]")
        elif ch in "}]":
            if not stack or stack[-1] != ch:
                return None
            stack.pop()

    if in_str or not stack or len(stack) > max_missing:
        return None

    closing = "".join(reversed(stack))
    sep = "\n" if ("\n" in stripped and not stripped.endswith("\n")) else ""
    repaired = stripped + sep + closing
    try:
        parsed = json.loads(repaired)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, (dict, list)):
        return None
    return repaired + "\n"


def normalize_file_content_for_write(path: str, content: str) -> tuple[str, str | None]:
    """Normalize common small-model formatting wrappers before ``.json`` validation/writing.

    Applies ONLY to ``.json`` paths when ``json.loads(content)`` fails:
      1. Strips accidental outer markdown code fences (```` ```json ... ``` ````).
      2. Unescapes accidental double-escaped structural whitespace (``\\n``/``\\r``/``\\t``)
         outside double-quoted JSON strings.
      3. Safely closes 1–2 missing trailing outer ``}``/``]`` delimiters at EOF when the
         rest of the JSON body is strictly valid.
      4. Safely converts single-quoted Python ``dict``/``list`` literals via AST-validated
         ``ast.literal_eval`` -> ``json.dumps``.

    Never alters already-valid JSON and never masks real internal JSON syntax errors
    (e.g., missing commas, trailing commas in double-quoted JSON, truncated strings).
    Returns ``(normalized_content, normalization_tag_or_None)``.
    """
    if Path(path.strip()).suffix.lower() != ".json":
        return content, None

    try:
        json.loads(content)
    except json.JSONDecodeError:
        pass
    else:
        return content, None

    trailing_nl = "\n" if content.endswith("\n") else ""
    candidate = content
    stages: list[str] = []

    fence_m = _JSON_MARKDOWN_FENCE_RE.match(content)
    if fence_m is not None:
        stages.append("unwrapped_fence")
        candidate = fence_m.group(1).strip()
        try:
            json.loads(candidate)
        except json.JSONDecodeError:
            pass
        else:
            return candidate + trailing_nl, "unwrapped_markdown_fence"

    unescaped = _unescape_structural_ws_outside_json_strings(candidate)
    if unescaped != candidate:
        stages.append("unescaped_ws")
        try:
            json.loads(unescaped)
        except json.JSONDecodeError:
            pass
        else:
            tag = "+".join(stages) if len(stages) > 1 else "unescaped_structural_ws"
            suffix_nl = trailing_nl if ("unwrapped_fence" in stages and not unescaped.endswith("\n")) else ""
            return unescaped + suffix_nl, tag
        candidate = unescaped

    closed = _try_close_eof_json_delimiters(candidate)
    if closed is not None:
        stages.append("closed_eof_delimiters")
        return closed, "+".join(stages)

    converted = _try_python_literal_to_json(candidate)
    if converted is not None:
        stages.append("py_literal_to_json")
        return converted, "+".join(stages)

    return content, None


def _validate_file_syntax(
    rel_path: str,
    suffix: str,
    content: str,
    *,
    action: str = "Write",
) -> tuple[str, str] | None:
    """Atomically validate ``.json`` and ``.py`` syntax BEFORE writing bytes to disk.

    Returns ``(detailed_output_message, concise_error_code)`` on syntax error, or ``None`` if valid.
    """
    ext = suffix.lower()
    if ext == ".json":
        try:
            json.loads(content)
        except json.JSONDecodeError as exc:
            lines = content.splitlines()
            snippet = ""
            if 1 <= exc.lineno <= len(lines):
                offending = lines[exc.lineno - 1]
                if len(offending) > 200:
                    offending = offending[:200] + "..."
                prefix = f"Offending line {exc.lineno}: "
                caret_pos = max(0, min(exc.colno - 1, len(offending)))
                snippet = f"\n{prefix}{offending}\n{' ' * (len(prefix) + caret_pos)}^"
            msg = (
                f"{action} rejected: {rel_path} is not valid JSON "
                f"(line {exc.lineno}, column {exc.colno}: {exc.msg})."
                f"{snippet}\n"
                "Original file was not modified. Fix the JSON syntax and retry."
            )
            err = f"json_syntax_error: line {exc.lineno}, column {exc.colno}: {exc.msg}"
            return msg, err
        return None

    if ext == ".py":
        try:
            ast.parse(content, filename=rel_path)
        except SyntaxError as exc:
            lineno = exc.lineno or 1
            colno = exc.offset or 1
            lines = content.splitlines()
            snippet = ""
            if 1 <= lineno <= len(lines):
                offending = lines[lineno - 1]
                if len(offending) > 200:
                    offending = offending[:200] + "..."
                snippet = f"\nOffending line {lineno}: {offending}"
            msg = (
                f"{action} rejected: {rel_path} has Python SyntaxError "
                f"(line {lineno}, column {colno}: {exc.msg})."
                f"{snippet}\n"
                "Original file was not modified. Fix the Python syntax and retry."
            )
            err = f"syntax_error: line {lineno}, column {colno}: {exc.msg}"
            return msg, err
        return None

    return None


def validate_file_content_syntax(
    path: str,
    content: str,
    *,
    action: str = "Write",
) -> str | None:
    """Validate ``.json`` (``json.loads``) and ``.py`` (``ast.parse``) syntax prior to writing.

    Pure helper shared by both ``ToolRegistry`` and ``SGAgent``'s ``_ToolDispatcher`` so
    built-in and external/sandbox/MCP ``write_file`` executors enforce identical syntax safety.
    Returns a detailed diagnostic string with exact ``line``/``column``/``msg`` on syntax error,
    or ``None`` when valid (or for non-``.json``/``.py`` paths).
    """
    clean_path = path.strip()
    detailed = _validate_file_syntax(
        clean_path,
        Path(clean_path).suffix,
        content,
        action=action,
    )
    return detailed[0] if detailed is not None else None


def _atomic_write_text(target: Path, content: str) -> None:
    """Atomically write UTF-8 ``content`` to ``target`` via sibling temp file + ``os.replace``."""
    target.parent.mkdir(parents=True, exist_ok=True)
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
        os.replace(tmp_name, target)
    except Exception:
        if tmp_name is not None:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
        raise


def _find_trailing_ws_normalized_span(
    original: str,
    target_str: str,
) -> tuple[int, int] | int | None:
    """Locate ``target_str`` in ``original`` ignoring trailing horizontal spaces/tabs per line.

    Leading indentation must still match byte-for-byte. Returns:
      * ``(start, end)`` character span in ``original`` when there is a unique match,
      * ``count`` (``int > 1``) when multiple ambiguous locations match,
      * ``None`` when no location matches.
    """
    orig_lines = original.splitlines(keepends=True)
    tgt_lines = target_str.splitlines()
    if not orig_lines or not tgt_lines:
        return None

    norm_tgt = [ln.rstrip(" \t\r\n") for ln in tgt_lines]
    norm_orig = [ln.rstrip(" \t\r\n") for ln in orig_lines]

    line_starts: list[int] = []
    line_ends: list[int] = []
    offset = 0
    for ln in orig_lines:
        line_starts.append(offset)
        offset += len(ln)
        line_ends.append(offset)

    k = len(norm_tgt)
    tgt_has_trailing_nl = target_str.endswith(("\n", "\r"))
    spans: list[tuple[int, int]] = []

    if k <= len(norm_orig):
        for i in range(len(norm_orig) - k + 1):
            if norm_orig[i : i + k] == norm_tgt:
                span_start = line_starts[i]
                last_line = orig_lines[i + k - 1]
                if tgt_has_trailing_nl:
                    span_end = line_ends[i + k - 1]
                else:
                    nl_len = len(last_line) - len(last_line.rstrip("\r\n"))
                    span_end = line_ends[i + k - 1] - nl_len
                spans.append((span_start, span_end))

    if len(spans) == 1:
        return spans[0]
    if len(spans) > 1:
        return len(spans)

    # Single-line partial substring fallback when target differs only by trailing horizontal spaces
    if k == 1 and not tgt_has_trailing_nl:
        trimmed = target_str.rstrip(" \t")
        if trimmed and trimmed != target_str:
            pat = re.compile(re.escape(trimmed) + r"[ \t]*(?=\r?\n|$)")
            partial_matches = list(pat.finditer(original))
            if len(partial_matches) == 1:
                m = partial_matches[0]
                return m.start(), m.end()
            if len(partial_matches) > 1:
                return len(partial_matches)

    return None


# ---------------------------------------------------------------------------
# Pure-CPU Workspace BM25 Document Search (`search_docs`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DocSearchHit:
    """Ranked workspace document chunk returned by ``search_workspace_docs``."""

    path: str
    line_start: int
    line_end: int
    score: float
    snippet: str
    heading: str = ""


@dataclass
class _DocChunk:
    path: str
    line_start: int
    line_end: int
    heading: str
    raw_text: str
    lower_text: str
    tf: Counter[str]
    dl: int
    filename_terms: frozenset[str]
    heading_terms: frozenset[str]


def _tokenize_search_docs(text: str, *, drop_stopwords: bool = False) -> list[str]:
    """Pure-stdlib identifier- and symbol-aware tokenizer for workspace BM25 search."""
    if not text:
        return []
    low = text.lower()
    raw_tokens = _SEARCH_DOCS_TOKEN_RE.findall(low)
    out: list[str] = []
    for tok in raw_tokens:
        out.append(tok)
        # Emit sub-parts for snake_case / kebab-case / dotted / path tokens so
        # queries like "budget cap" match `budget_cap_usd` seamlessly.
        if any(sep in tok for sep in ("_", "-", ".", "/", ":")):
            parts = _SEARCH_DOCS_SUBTOKEN_RE.findall(tok)
            if len(parts) > 1:
                for p in parts:
                    if p != tok:
                        out.append(p)
    if drop_stopwords and out:
        filtered = [t for t in out if t not in _SEARCH_DOCS_STOPWORDS]
        if filtered:
            return filtered
    return out


def _chunk_document_lines(
    rel_path: str,
    suffix: str,
    lines: list[str],
    filename_terms: frozenset[str],
    *,
    max_chunk_lines: int = 24,
) -> list[_DocChunk]:
    """Split a text file into section-aware chunks with exact 1-indexed line ranges."""
    if not lines:
        return []

    chunks: list[_DocChunk] = []
    cur_lines: list[str] = []
    cur_start = 1
    cur_heading = ""

    def _flush(end_lineno: int) -> None:
        nonlocal cur_lines
        if not cur_lines:
            return
        raw_text = "\n".join(cur_lines)
        if not raw_text.strip():
            cur_lines = []
            return
        toks = _tokenize_search_docs(raw_text)
        if not toks:
            cur_lines = []
            return
        h_terms = frozenset(_tokenize_search_docs(cur_heading)) if cur_heading else frozenset()
        chunks.append(
            _DocChunk(
                path=rel_path,
                line_start=cur_start,
                line_end=end_lineno,
                heading=cur_heading,
                raw_text=raw_text,
                lower_text=raw_text.lower(),
                tf=Counter(toks),
                dl=len(toks),
                filename_terms=filename_terms,
                heading_terms=h_terms,
            )
        )
        cur_lines = []

    is_md_rst = suffix in (".md", ".rst")
    is_py = suffix == ".py"
    is_yaml = suffix in (".yaml", ".yml")

    for idx, line in enumerate(lines, start=1):
        new_heading: str | None = None
        is_boundary = False

        if is_md_rst:
            m_hd = _MD_HEADING_RE.match(line)
            if m_hd is not None:
                new_heading = m_hd.group(1).strip()
                is_boundary = True
        elif is_py:
            m_py = _PY_DEF_RE.match(line)
            if m_py is not None and not line.startswith("    "):
                new_heading = m_py.group(1).strip()
                is_boundary = True
        elif is_yaml:
            m_ym = _YAML_TOP_KEY_RE.match(line)
            if m_ym is not None:
                new_heading = m_ym.group(1).strip()
                is_boundary = True

        if is_boundary and cur_lines:
            _flush(idx - 1)
            cur_start = idx
        elif not cur_lines:
            cur_start = idx

        if new_heading is not None:
            cur_heading = new_heading

        cur_lines.append(line)

        # Split long sections cleanly on blank lines or at max_chunk_lines
        if len(cur_lines) >= max_chunk_lines or (
            len(cur_lines) >= max(8, max_chunk_lines // 2) and not line.strip()
        ):
            _flush(idx)
            cur_start = idx + 1

    if cur_lines:
        _flush(len(lines))

    return chunks


def _trim_snippet(text: str, query_terms: Sequence[str], max_chars: int) -> str:
    """Extract a clean snippet <= `max_chars` centered around the first matching query term."""
    clean = text.strip()
    if len(clean) <= max_chars:
        return clean

    low = clean.lower()
    first_pos = -1
    for term in query_terms:
        pos = low.find(term)
        if pos != -1 and (first_pos == -1 or pos < first_pos):
            first_pos = pos

    if first_pos <= 0 or first_pos < max_chars // 3:
        return clean[: max(1, max_chars - 3)].rstrip() + "..."

    half = max(20, (max_chars - 6) // 2)
    start = max(0, first_pos - half // 2)
    end = min(len(clean), start + max_chars - 6)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(clean) else ""
    body = clean[start:end].strip()
    budget = max(1, max_chars - len(prefix) - len(suffix))
    return f"{prefix}{body[:budget]}{suffix}"


def search_workspace_docs(
    policy: ToolPolicy,
    query: str,
    *,
    path: str = ".",
    top_k: int = 6,
    max_snippet_chars: int = 400,
    extensions: frozenset[str] = SEARCH_DOCS_EXTENSIONS,
) -> tuple[list[DocSearchHit], int, float]:
    """Pure-CPU Okapi BM25 + heading/filename-boosted workspace document search.

    Strictly respects `policy.workspace_root` confinement and `policy.skip_dirs`,
    uses ZERO GPU / MLX calls, and returns `(hits, files_scanned, elapsed_ms)`.
    """
    t0 = time.perf_counter()
    clean_query = query.strip()
    if not clean_query:
        raise ToolArgumentError("Argument 'query' must be a non-empty search string.")

    target = policy.resolve_path(path)
    rel_target = policy.relative_path(target)
    if not target.exists():
        raise ToolArgumentError(f"Search path not found: {rel_target!r}.")

    q_tokens = _tokenize_search_docs(clean_query, drop_stopwords=True)
    if not q_tokens:
        q_tokens = _tokenize_search_docs(clean_query, drop_stopwords=False)
    if not q_tokens:
        return [], 0, round((time.perf_counter() - t0) * 1000.0, 3)

    q_unique = list(dict.fromkeys(q_tokens))
    q_set = frozenset(q_unique)
    q_lower_phrase = clean_query.lower()

    # Collect candidate files inside workspace sandbox
    candidate_files: list[Path] = []
    if target.is_file():
        if target.suffix.lower() in extensions:
            candidate_files.append(target)
    else:
        for dirpath, dirnames, filenames in os.walk(target, followlinks=False):
            dirnames[:] = sorted(d for d in dirnames if d not in policy.skip_dirs)
            for fn in sorted(filenames):
                fp = Path(dirpath) / fn
                if fp.suffix.lower() in extensions:
                    candidate_files.append(fp)

    chunks: list[_DocChunk] = []
    files_scanned = 0
    for fp in candidate_files:
        try:
            resolved = fp.resolve()
        except OSError:
            continue
        if not resolved.is_relative_to(policy.workspace_root):
            continue
        try:
            raw = resolved.read_bytes()[: policy.max_read_bytes]
        except OSError:
            continue
        if _is_binary_sample(raw):
            continue
        files_scanned += 1
        rel_fp = policy.relative_path(resolved)
        text = raw.decode("utf-8", errors="ignore")
        lines = text.splitlines()
        fn_terms = frozenset(_tokenize_search_docs(rel_fp))
        chunks.extend(_chunk_document_lines(rel_fp, resolved.suffix.lower(), lines, fn_terms))

    if not chunks:
        return [], files_scanned, round((time.perf_counter() - t0) * 1000.0, 3)

    n_chunks = len(chunks)
    total_dl = sum(c.dl for c in chunks)
    avgdl = max(1.0, float(total_dl) / float(n_chunks))

    # Document frequency ONLY over unique query terms (O(N * |Q|), ultra fast)
    df: dict[str, int] = {t: 0 for t in q_unique}
    for ch in chunks:
        tf_map = ch.tf
        fn_t = ch.filename_terms
        hd_t = ch.heading_terms
        for term in q_unique:
            if term in tf_map or term in fn_t or term in hd_t:
                df[term] += 1

    idf: dict[str, float] = {
        term: math.log(1.0 + (n_chunks - df[term] + 0.5) / (df[term] + 0.5))
        for term in q_unique
    }

    k1 = 1.5
    b = 0.75
    scored: list[tuple[float, _DocChunk]] = []

    for ch in chunks:
        tf_map = ch.tf
        fn_t = ch.filename_terms
        hd_t = ch.heading_terms
        score = 0.0
        matched_terms = 0
        denom_base = k1 * (1.0 - b + b * (float(ch.dl) / avgdl))

        for term in q_unique:
            tf = tf_map.get(term, 0)
            in_fn = term in fn_t
            in_hd = term in hd_t
            if tf == 0 and not in_fn and not in_hd:
                continue
            matched_terms += 1
            term_idf = idf[term]
            if tf > 0:
                score += term_idf * (tf * (k1 + 1.0)) / (tf + denom_base)
            if in_fn:
                score += 0.65 * term_idf
            if in_hd:
                score += 0.85 * term_idf

        if score <= 0.0:
            continue

        # Multi-term query coverage bonus + exact multi-word phrase boost
        if len(q_set) > 1:
            score *= 1.0 + 0.18 * (matched_terms / float(len(q_set)))
            if q_lower_phrase in ch.lower_text:
                score += 1.0

        scored.append((score, ch))

    if not scored:
        return [], files_scanned, round((time.perf_counter() - t0) * 1000.0, 3)

    scored.sort(key=lambda item: (-item[0], item[1].path, item[1].line_start))

    # Multi-file diversity: cap at 2 chunks per file when >= 2 distinct files match so one
    # verbose file cannot crowd out cross-document synthesis evidence.
    distinct_files = {ch.path for _, ch in scored}
    per_file_cap = 2 if (len(distinct_files) >= 2 and not target.is_file()) else top_k

    chosen: list[tuple[float, _DocChunk]] = []
    chosen_keys: set[tuple[str, int]] = set()
    per_file_counts: Counter[str] = Counter()

    for sc, ch in scored:
        if len(chosen) >= top_k:
            break
        if per_file_counts[ch.path] < per_file_cap:
            chosen.append((sc, ch))
            chosen_keys.add((ch.path, ch.line_start))
            per_file_counts[ch.path] += 1

    # Fallback fill if per-file cap left unused top_k slots
    if len(chosen) < top_k:
        for sc, ch in scored:
            if len(chosen) >= top_k:
                break
            if (ch.path, ch.line_start) not in chosen_keys:
                chosen.append((sc, ch))
                chosen_keys.add((ch.path, ch.line_start))

    hits = [
        DocSearchHit(
            path=ch.path,
            line_start=ch.line_start,
            line_end=ch.line_end,
            score=round(sc, 4),
            snippet=_trim_snippet(ch.raw_text, q_unique, max_snippet_chars),
            heading=ch.heading,
        )
        for sc, ch in chosen
    ]
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return hits, files_scanned, elapsed_ms


# ---------------------------------------------------------------------------
# Built-in Developer Tool Implementations
# ---------------------------------------------------------------------------


def _is_binary_sample(sample: bytes) -> bool:
    return b"\x00" in sample[:8192]


def _build_builtin_specs(policy: ToolPolicy) -> list[ToolSpec]:
    """Construct the 7 read-only and 3 mutating sandboxed developer tools."""

    # --- Read-Only Tools (speculative-prefetch-safe) ---

    def _read_file(args: dict[str, Any]) -> ToolHandlerOutput:
        raw_path = _expect_str(args, "path", required=True)
        start_line = _expect_int(args, "start_line", default=1, minimum=1)
        if "end_line" in args and args["end_line"] is not None:
            end_line = _expect_int(args, "end_line", default=start_line + 199, minimum=1)
        else:
            end_line = start_line + 199
        if end_line < start_line:
            raise ToolArgumentError(
                f"end_line ({end_line}) must be >= start_line ({start_line})."
            )

        target = policy.resolve_path(raw_path)
        rel = policy.relative_path(target)
        if not target.exists():
            raise ToolArgumentError(
                f"File not found: {rel!r}. Use glob_files or list_dir to inspect valid paths."
            )
        if target.is_dir():
            raise ToolArgumentError(
                f"Path {rel!r} is a directory, not a file. Use list_dir to list its contents."
            )

        raw = target.read_bytes()
        byte_truncated = len(raw) > policy.max_read_bytes
        if byte_truncated:
            raw = raw[: policy.max_read_bytes]

        if _is_binary_sample(raw):
            raise ToolArgumentError(
                f"File {rel!r} appears to be binary (contains NUL bytes). Use stat_path for metadata."
            )

        text = raw.decode("utf-8", errors="replace")
        lines = text.splitlines()
        total_lines = len(lines)

        if total_lines == 0:
            return ToolHandlerOutput(output=f"File: {rel} (0 lines, empty file)")

        if start_line > total_lines:
            raise ToolArgumentError(
                f"start_line={start_line} exceeds total line count ({total_lines}) of {rel!r}."
            )

        actual_end = min(end_line, total_lines)
        line_truncated = actual_end < total_lines or byte_truncated
        meta_parts = [f"lines {start_line}-{actual_end} of {total_lines}"]
        if byte_truncated:
            meta_parts.append(f"byte_cap={policy.max_read_bytes}")
        meta_parts.append(f"truncated={line_truncated}")
        if actual_end < total_lines:
            meta_parts.append(f"next_start_line={actual_end + 1}")

        header = f"File: {rel} ({', '.join(meta_parts)})"
        width = len(str(actual_end))
        body = [
            f"{lineno:>{width}}: {lines[lineno - 1]}"
            for lineno in range(start_line, actual_end + 1)
        ]
        rendered = header + "\n" + "\n".join(body)
        truncated_text, char_truncated = policy.truncate_output(rendered)
        return ToolHandlerOutput(
            output=truncated_text,
            ok=True,
            truncated=line_truncated or char_truncated,
        )

    def _list_dir(args: dict[str, Any]) -> ToolHandlerOutput:
        raw_path = _expect_str(args, "path", default=".")
        max_entries = _expect_int(args, "max_entries", default=100, minimum=1, maximum=1000)

        target = policy.resolve_path(raw_path)
        rel = policy.relative_path(target)
        if not target.exists():
            raise ToolArgumentError(
                f"Directory not found: {rel!r}. Use list_dir(path='.') to inspect workspace root."
            )
        if not target.is_dir():
            raise ToolArgumentError(
                f"Path {rel!r} is a file, not a directory. Use read_file or stat_path instead."
            )

        entries = sorted(target.iterdir(), key=lambda p: p.name)
        total = len(entries)
        shown = entries[:max_entries]
        list_truncated = total > max_entries

        lines = [
            f"Directory: {rel} (showing {len(shown)} of {total} entries, truncated={list_truncated})"
        ]
        for entry in shown:
            if entry.is_symlink():
                lines.append(f"[symlink] {entry.name}")
            elif entry.is_dir():
                lines.append(f"[dir]     {entry.name}/")
            else:
                try:
                    size = entry.stat().st_size
                except OSError:
                    size = 0
                lines.append(f"[file]    {entry.name} ({size} B)")

        rendered = "\n".join(lines)
        truncated_text, char_truncated = policy.truncate_output(rendered)
        return ToolHandlerOutput(
            output=truncated_text,
            ok=True,
            truncated=list_truncated or char_truncated,
        )

    def _glob_files(args: dict[str, Any]) -> ToolHandlerOutput:
        pattern = _expect_str(args, "pattern", required=True).strip()
        raw_path = _expect_str(args, "path", default=".")
        if not pattern:
            raise ToolArgumentError("pattern must be a non-empty glob string.")
        if pattern.startswith("/") or pattern.startswith("~") or ".." in Path(pattern).parts:
            raise WorkspaceBoundaryError(
                f"Access denied: glob pattern {pattern!r} may not use absolute paths or '..' traversal."
            )

        base = policy.resolve_path(raw_path)
        rel_base = policy.relative_path(base)
        if not base.exists():
            raise ToolArgumentError(f"Base directory not found: {rel_base!r}.")
        if not base.is_dir():
            raise ToolArgumentError(f"Base path {rel_base!r} is not a directory.")

        # Allow explicit targeting of a normally-skipped dir only if named in pattern.
        explicit_skip = {d for d in policy.skip_dirs if d in Path(pattern).parts}
        effective_skip = policy.skip_dirs - explicit_skip

        max_results = 500
        seen: set[str] = set()
        matches: list[str] = []
        glob_truncated = False

        for cand in base.glob(pattern):
            try:
                resolved = cand.resolve()
            except OSError:
                continue
            if not resolved.is_relative_to(policy.workspace_root):
                continue
            rel_parts = resolved.relative_to(policy.workspace_root).parts
            if any(part in effective_skip for part in rel_parts):
                continue
            rel_str = resolved.relative_to(policy.workspace_root).as_posix() or "."
            if rel_str in seen:
                continue
            seen.add(rel_str)
            matches.append(rel_str)
            if len(matches) > max_results:
                glob_truncated = True
                break

        matches.sort()
        if glob_truncated:
            matches = matches[:max_results]

        header = (
            f"Glob: pattern={pattern!r} base={rel_base!r} "
            f"({len(matches)} matches, truncated={glob_truncated})"
        )
        rendered = header + ("\n" + "\n".join(matches) if matches else "\n(no matches)")
        truncated_text, char_truncated = policy.truncate_output(rendered)
        return ToolHandlerOutput(
            output=truncated_text,
            ok=True,
            truncated=glob_truncated or char_truncated,
        )

    def _grep_search(args: dict[str, Any]) -> ToolHandlerOutput:
        pattern = _expect_str(args, "pattern", required=True)
        raw_path = _expect_str(args, "path", default=".")
        max_matches = _expect_int(args, "max_matches", default=50, minimum=1, maximum=500)

        if not pattern:
            raise ToolArgumentError("pattern must be a non-empty regular expression.")
        try:
            regex = re.compile(pattern)
        except re.error as exc:
            raise ToolArgumentError(
                f"Invalid regex pattern {pattern!r}: {exc}. Escape special characters or fix regex syntax."
            ) from exc

        target = policy.resolve_path(raw_path)
        rel_target = policy.relative_path(target)
        if not target.exists():
            raise ToolArgumentError(f"Search path not found: {rel_target!r}.")

        hits: list[str] = []
        hit_truncated = False

        def _scan_file(fp: Path) -> None:
            nonlocal hit_truncated
            if hit_truncated:
                return
            try:
                resolved = fp.resolve()
            except OSError:
                return
            if not resolved.is_relative_to(policy.workspace_root):
                return
            try:
                raw = resolved.read_bytes()[: policy.max_read_bytes]
            except OSError:
                return
            if _is_binary_sample(raw):
                return
            rel_fp = policy.relative_path(resolved)
            text = raw.decode("utf-8", errors="ignore")
            for lineno, line in enumerate(text.splitlines(), start=1):
                if regex.search(line):
                    if len(hits) >= max_matches:
                        hit_truncated = True
                        return
                    snippet = line[:400]
                    hits.append(f"{rel_fp}:{lineno}: {snippet}")

        if target.is_file():
            _scan_file(target)
        else:
            for dirpath, dirnames, filenames in os.walk(target, followlinks=False):
                dirnames[:] = sorted(d for d in dirnames if d not in policy.skip_dirs)
                for fn in sorted(filenames):
                    _scan_file(Path(dirpath) / fn)
                    if hit_truncated:
                        break
                if hit_truncated:
                    break

        header = (
            f"Grep: pattern={pattern!r} path={rel_target!r} "
            f"({len(hits)} matches, truncated={hit_truncated})"
        )
        rendered = header + ("\n" + "\n".join(hits) if hits else "\n(no matches)")
        truncated_text, char_truncated = policy.truncate_output(rendered)
        return ToolHandlerOutput(
            output=truncated_text,
            ok=True,
            truncated=hit_truncated or char_truncated,
        )

    def _search_docs(args: dict[str, Any]) -> ToolHandlerOutput:
        query = _expect_str(args, "query", required=True)
        raw_path = _expect_str(args, "path", default=".")
        top_k = _expect_int(args, "top_k", default=6, minimum=1, maximum=50)
        max_snippet_chars = _expect_int(
            args, "max_snippet_chars", default=400, minimum=80, maximum=4000
        )

        hits, files_scanned, elapsed_ms = search_workspace_docs(
            policy,
            query,
            path=raw_path,
            top_k=top_k,
            max_snippet_chars=max_snippet_chars,
        )
        rel_target = policy.relative_path(policy.resolve_path(raw_path))
        header = (
            f"SearchDocs: query={query!r} path={rel_target!r} "
            f"({len(hits)} hits across {files_scanned} files, {elapsed_ms:.1f} ms)"
        )
        if not hits:
            rendered = f"{header}\n(no matching documents found)"
        else:
            blocks = [header]
            for rank, hit in enumerate(hits, start=1):
                blocks.append(
                    f"[{rank}] [{hit.path}:{hit.line_start}-{hit.line_end}] "
                    f"(score={hit.score:.3f})\n{hit.snippet}"
                )
            rendered = "\n\n".join(blocks)
        truncated_text, char_truncated = policy.truncate_output(rendered)
        return ToolHandlerOutput(
            output=truncated_text,
            ok=True,
            truncated=char_truncated,
        )

    def _stat_path(args: dict[str, Any]) -> ToolHandlerOutput:
        raw_path = _expect_str(args, "path", required=True)
        target = policy.resolve_path(raw_path)
        rel = policy.relative_path(target)
        if not target.exists():
            payload = {"exists": False, "path": rel, "type": "missing"}
            return ToolHandlerOutput(output=json.dumps(payload, sort_keys=True))

        st = target.stat()
        kind = "dir" if target.is_dir() else ("file" if target.is_file() else "other")
        payload = {
            "exists": True,
            "is_dir": target.is_dir(),
            "is_file": target.is_file(),
            "mtime": round(st.st_mtime, 3),
            "path": rel,
            "size_bytes": st.st_size,
            "type": kind,
        }
        return ToolHandlerOutput(output=json.dumps(payload, sort_keys=True))

    def _git_status_diff(args: dict[str, Any]) -> ToolHandlerOutput:
        include_diff = _expect_bool(args, "include_diff", default=False)
        max_chars = _expect_int(args, "max_chars", default=6000, minimum=100, maximum=50000)
        effective_limit = min(max_chars, policy.max_output_chars)
        git_timeout = min(10.0, policy.shell_timeout_s)

        def _run_git(sub_args: list[str]) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                ["git", *sub_args],
                cwd=str(policy.workspace_root),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=git_timeout,
                check=False,
            )

        try:
            st_proc = _run_git(["status", "--short", "--branch"])
        except subprocess.TimeoutExpired:
            return ToolHandlerOutput(
                output="",
                ok=False,
                error=f"git status timed out after {git_timeout:.1f}s.",
            )
        except FileNotFoundError:
            return ToolHandlerOutput(
                output="",
                ok=False,
                error="git executable not found in PATH.",
            )

        if st_proc.returncode != 0:
            err_msg = (st_proc.stderr or st_proc.stdout).strip() or f"exit status {st_proc.returncode}"
            return ToolHandlerOutput(
                output="",
                ok=False,
                error=f"git status failed in workspace: {err_msg}",
            )

        sections = ["=== git status ===", st_proc.stdout.rstrip() or "(clean)"]
        if include_diff:
            try:
                unstaged = _run_git(["diff"])
                staged = _run_git(["diff", "--cached"])
            except subprocess.TimeoutExpired:
                return ToolHandlerOutput(
                    output="\n".join(sections),
                    ok=False,
                    error=f"git diff timed out after {git_timeout:.1f}s.",
                )
            if unstaged.stdout.strip():
                sections.append("=== git diff (unstaged) ===")
                sections.append(unstaged.stdout.rstrip())
            if staged.stdout.strip():
                sections.append("=== git diff (staged) ===")
                sections.append(staged.stdout.rstrip())
            if not unstaged.stdout.strip() and not staged.stdout.strip():
                sections.append("=== git diff ===")
                sections.append("(no diff)")

        rendered = "\n".join(sections)
        truncated_text, truncated = policy.truncate_output(rendered, max_chars=effective_limit)
        return ToolHandlerOutput(output=truncated_text, ok=True, truncated=truncated)

    # --- Mutating Tools (NEVER prefetched; blocked when allow_mutations=False) ---

    def _write_file(args: dict[str, Any]) -> ToolHandlerOutput:
        raw_path = _expect_str(args, "path", required=True)
        content = _expect_str(args, "content", required=True)
        overwrite = _expect_bool(args, "overwrite", default=True)
        validate_syntax = _expect_bool(args, "validate_syntax", default=True)

        target = policy.resolve_path(raw_path)
        rel = policy.relative_path(target)
        if target.exists() and target.is_dir():
            raise ToolArgumentError(
                f"Cannot write file {rel!r}: path already exists as a directory."
            )
        existed = target.exists()
        if existed and not overwrite:
            raise ToolArgumentError(
                f"File {rel!r} already exists and overwrite=False. "
                "Pass overwrite=True or use edit_file for surgical updates."
            )

        if validate_syntax:
            content, _ = normalize_file_content_for_write(rel, content)
            syn_err = _validate_file_syntax(rel, target.suffix, content, action="Write")
            if syn_err is not None:
                return ToolHandlerOutput(output=syn_err[0], ok=False, error=syn_err[1])

        _atomic_write_text(target, content)
        n_bytes = len(content.encode("utf-8"))
        n_lines = len(content.splitlines())
        action = "Overwrote" if existed else "Created"
        return ToolHandlerOutput(
            output=f"{action} {rel} ({n_bytes} bytes, {n_lines} lines).",
            ok=True,
        )

    def _edit_file(args: dict[str, Any]) -> ToolHandlerOutput:
        raw_path = _expect_str(args, "path", required=True)
        target_str = _expect_str(args, "target", required=True)
        replacement = _expect_str(args, "replacement", required=True)
        validate_syntax = _expect_bool(args, "validate_syntax", default=True)

        if not target_str:
            raise ToolArgumentError("Argument 'target' must be a non-empty string.")

        file_path = policy.resolve_path(raw_path)
        rel = policy.relative_path(file_path)
        if not file_path.exists():
            raise ToolArgumentError(
                f"Cannot edit {rel!r}: file does not exist. Use write_file to create a new file."
            )
        if not file_path.is_file():
            raise ToolArgumentError(f"Cannot edit {rel!r}: path is not a regular file.")

        original = file_path.read_text(encoding="utf-8")
        occurrences = original.count(target_str)
        if occurrences > 1:
            raise ToolArgumentError(
                f"Target text matched {occurrences} locations in {rel!r}. "
                "Include more surrounding context in 'target' so it matches uniquely."
            )

        if occurrences == 1:
            if target_str == replacement:
                return ToolHandlerOutput(
                    output=(
                        f"No changes made to {rel}: 'replacement' is identical to 'target'. "
                        "Provide a distinct replacement."
                    ),
                    ok=False,
                    error="noop_edit",
                )
            updated = original.replace(target_str, replacement, 1)
        else:
            # Whitespace-normalized fallback when exact target misses solely due to trailing spaces
            fallback = _find_trailing_ws_normalized_span(original, target_str)
            if isinstance(fallback, int):
                raise ToolArgumentError(
                    f"Target text matched {fallback} locations in {rel!r} "
                    "(after trailing-whitespace normalization). "
                    "Include more surrounding context in 'target' so it matches uniquely."
                )
            if fallback is None:
                raise ToolArgumentError(
                    f"Target text not found in {rel!r}. Call read_file to inspect exact text "
                    "and indentation before retrying edit_file."
                )
            span_start, span_end = fallback
            matched_slice = original[span_start:span_end]
            if matched_slice == replacement:
                return ToolHandlerOutput(
                    output=(
                        f"No changes made to {rel}: 'replacement' is identical to matched text. "
                        "Provide a distinct replacement."
                    ),
                    ok=False,
                    error="noop_edit",
                )
            updated = original[:span_start] + replacement + original[span_end:]

        if validate_syntax:
            syn_err = _validate_file_syntax(rel, file_path.suffix, updated, action="Edit")
            if syn_err is not None:
                return ToolHandlerOutput(output=syn_err[0], ok=False, error=syn_err[1])

        _atomic_write_text(file_path, updated)

        diff_lines = list(
            difflib.unified_diff(
                original.splitlines(keepends=True),
                updated.splitlines(keepends=True),
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
                n=3,
            )
        )
        diff_text = "".join(diff_lines).rstrip()
        if not diff_text:
            diff_text = f"No textual changes in {rel} (target and replacement were identical)."
        truncated_text, truncated = policy.truncate_output(diff_text)
        return ToolHandlerOutput(output=truncated_text, ok=True, truncated=truncated)

    def _run_shell(args: dict[str, Any]) -> ToolHandlerOutput:
        command = _expect_str(args, "command", required=True).strip()
        if not command:
            raise ToolArgumentError("Argument 'command' must be a non-empty shell command.")
        requested_timeout = _expect_number(args, "timeout_s", default=30.0, minimum=0.1, maximum=300.0)
        effective_timeout = max(0.1, min(requested_timeout, float(policy.shell_timeout_s)))

        popen_cmd: str | list[str] = command
        use_shell = True

        if policy.sandbox_shell:
            if (
                sys.platform == "darwin"
                and os.path.isfile(_MACOS_SANDBOX_EXEC_BIN)
                and os.access(_MACOS_SANDBOX_EXEC_BIN, os.X_OK)
            ):
                profile = build_macos_seatbelt_profile(
                    policy.workspace_root,
                    allow_network=policy.sandbox_allow_network,
                    deny_home_subpaths=policy.sandbox_extra_read_deny,
                )
                popen_cmd = [
                    _MACOS_SANDBOX_EXEC_BIN,
                    "-p",
                    profile,
                    "/bin/sh",
                    "-c",
                    command,
                ]
                use_shell = False
            elif policy.sandbox_strict:
                raise ToolPermissionError(
                    "sandbox_shell=True requires macOS '/usr/bin/sandbox-exec' (Seatbelt), "
                    f"which is unavailable on platform {sys.platform!r}. "
                    "Refusing to run unsandboxed shell command (sandbox_strict=True)."
                )

        proc = subprocess.Popen(
            popen_cmd,
            shell=use_shell,
            cwd=str(policy.workspace_root),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            start_new_session=True,
        )

        timed_out = False
        try:
            stdout, stderr = proc.communicate(timeout=effective_timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except PermissionError:
                proc.kill()
            try:
                stdout, stderr = proc.communicate(timeout=2.0)
            except subprocess.TimeoutExpired:
                stdout, stderr = "", ""

        parts: list[str] = []
        if not timed_out:
            parts.append(f"exit_code: {proc.returncode}")
        if stdout:
            parts.append(f"stdout:\n{stdout.rstrip()}")
        if stderr:
            parts.append(f"stderr:\n{stderr.rstrip()}")
        if not stdout and not stderr and not timed_out:
            parts.append("(no output)")

        rendered = "\n".join(parts)
        truncated_text, truncated = policy.truncate_output(rendered)

        if timed_out:
            return ToolHandlerOutput(
                output=truncated_text,
                ok=False,
                error=f"Shell command timed out after {effective_timeout:.1f}s.",
                truncated=truncated,
            )
        if proc.returncode != 0:
            return ToolHandlerOutput(
                output=truncated_text,
                ok=False,
                error=f"Shell command exited with status {proc.returncode}.",
                truncated=truncated,
            )
        return ToolHandlerOutput(output=truncated_text, ok=True, truncated=truncated)

    return [
        ToolSpec(
            name="read_file",
            description=(
                "Read a UTF-8 text file inside the workspace with line numbers and truncation metadata."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Workspace-relative or workspace-confined path to the file.",
                    },
                    "start_line": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "1-indexed start line (default 1).",
                    },
                    "end_line": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "1-indexed inclusive end line (default start_line + 199).",
                    },
                },
                "required": ["path"],
            },
            handler=_read_file,
            read_only=True,
        ),
        ToolSpec(
            name="list_dir",
            description="List entries in a workspace directory sorted deterministically.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Workspace directory path (default '.').",
                    },
                    "max_entries": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 1000,
                        "description": "Maximum number of entries to list (default 100).",
                    },
                },
                "required": [],
            },
            handler=_list_dir,
            read_only=True,
        ),
        ToolSpec(
            name="glob_files",
            description="Find workspace files matching a glob pattern (skips .git, .venv, __pycache__, node_modules).",
            parameters={
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Glob pattern such as '**/*.py' or 'src/*.ts'.",
                    },
                    "path": {
                        "type": "string",
                        "description": "Base directory inside the workspace (default '.').",
                    },
                },
                "required": ["pattern"],
            },
            handler=_glob_files,
            read_only=True,
        ),
        ToolSpec(
            name="grep_search",
            description=(
                "Search workspace files for a regular expression, skipping .git, .venv, "
                "__pycache__, and node_modules."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Regular expression to search for.",
                    },
                    "path": {
                        "type": "string",
                        "description": "Workspace file or directory to search (default '.').",
                    },
                    "max_matches": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 500,
                        "description": "Maximum matching lines to return (default 50).",
                    },
                },
                "required": ["pattern"],
            },
            handler=_grep_search,
            read_only=True,
        ),
        ToolSpec(
            name="search_docs",
            description=(
                "Rank and retrieve grounded workspace document snippets via pure-CPU Okapi BM25 "
                "with heading and filename boosting across .md, .txt, .json, .csv, .py, .yaml, "
                ".yml, .rst, and .log files (skips .git, .venv, __pycache__, node_modules)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Natural-language or keyword search query across workspace documents.",
                    },
                    "path": {
                        "type": "string",
                        "description": "Workspace file or directory to search (default '.').",
                    },
                    "top_k": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 50,
                        "description": "Maximum ranked document chunks to return (default 6).",
                    },
                    "max_snippet_chars": {
                        "type": "integer",
                        "minimum": 80,
                        "maximum": 4000,
                        "description": "Maximum characters per returned snippet (default 400).",
                    },
                },
                "required": ["query"],
            },
            handler=_search_docs,
            read_only=True,
        ),
        ToolSpec(
            name="stat_path",
            description="Inspect existence, type, byte size, and modification time of a workspace path.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Workspace path to inspect.",
                    },
                },
                "required": ["path"],
            },
            handler=_stat_path,
            read_only=True,
        ),
        ToolSpec(
            name="git_status_diff",
            description="Inspect git branch/status and optional unstaged/staged diff for the workspace.",
            parameters={
                "type": "object",
                "properties": {
                    "include_diff": {
                        "type": "boolean",
                        "description": "Whether to include unstaged and staged git diff (default false).",
                    },
                    "max_chars": {
                        "type": "integer",
                        "minimum": 100,
                        "maximum": 50000,
                        "description": "Maximum output characters (default 6000, capped by policy).",
                    },
                },
                "required": [],
            },
            handler=_git_status_diff,
            read_only=True,
        ),
        ToolSpec(
            name="write_file",
            description=(
                "Create or overwrite a UTF-8 text file inside the workspace with atomic "
                ".json and .py syntax validation."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Workspace-confined target file path.",
                    },
                    "content": {
                        "type": "string",
                        "description": "Full UTF-8 file contents to write.",
                    },
                    "overwrite": {
                        "type": "boolean",
                        "description": "Whether to overwrite an existing file (default true).",
                    },
                    "validate_syntax": {
                        "type": "boolean",
                        "description": "Atomically validate .json and .py syntax before writing (default true).",
                    },
                },
                "required": ["path", "content"],
            },
            handler=_write_file,
            read_only=False,
        ),
        ToolSpec(
            name="edit_file",
            description=(
                "Perform a surgical replacement in a workspace file (with trailing-whitespace "
                "fallback and atomic .json/.py syntax guard) and return a unified diff."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Workspace-confined path to the file to edit.",
                    },
                    "target": {
                        "type": "string",
                        "description": "Exact existing substring to replace (must match uniquely).",
                    },
                    "replacement": {
                        "type": "string",
                        "description": "Replacement text.",
                    },
                    "validate_syntax": {
                        "type": "boolean",
                        "description": "Atomically validate .json and .py syntax before saving (default true).",
                    },
                },
                "required": ["path", "target", "replacement"],
            },
            handler=_edit_file,
            read_only=False,
        ),
        ToolSpec(
            name="run_shell",
            description="Execute a shell command inside the workspace root with timeout and bounded output.",
            parameters={
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Shell command line to run in the workspace root.",
                    },
                    "timeout_s": {
                        "type": "number",
                        "minimum": 0.1,
                        "maximum": 300,
                        "description": "Command timeout in seconds (default 30, capped by policy).",
                    },
                },
                "required": ["command"],
            },
            handler=_run_shell,
            read_only=False,
        ),
    ]


# ---------------------------------------------------------------------------
# Tool Registry + Prefetch-Aware Parallel Batch Execution
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _PrefetchedExecution:
    """Internal wrapper pairing a prefetched ``ToolExecutionResult`` with the exact args executed."""

    result: ToolExecutionResult
    executed_args: dict[str, Any]


def _unquote_json_string_args(args: dict[str, Any]) -> dict[str, Any]:
    """Unquote JSON-encoded string parameter values produced by ``xml_string_mode='json'`` XML_ATEM."""
    out: dict[str, Any] = {}
    for key, val in args.items():
        if isinstance(val, str) and len(val) >= 2 and val[0] == '"' and val[-1] == '"':
            try:
                decoded = json.loads(val)
                if isinstance(decoded, str):
                    out[key] = decoded
                    continue
            except json.JSONDecodeError:
                pass
        out[key] = val
    return out


def _quote_string_args_for_xml_atem(args: dict[str, Any]) -> dict[str, Any]:
    """Encode string arguments as JSON string literals to match ``xml_string_mode='json'`` prefetch keys."""
    return {k: (json.dumps(v) if isinstance(v, str) else v) for k, v in args.items()}


def _try_consume_prefetch(
    prefetcher: SpeculativeToolPrefetcher,
    call: ToolCallResult,
    request_id: str | None,
    timeout_s: float,
    *,
    canonical_args: dict[str, Any] | None = None,
) -> PrefetchResult | None:
    """Retrieve a prefetched read-only result, handling unquoted, coerced, and XML_ATEM quoted args."""
    effective_args = canonical_args if canonical_args is not None else call.arguments
    exact_key = _canonical_args_key(call.name, effective_args)
    raw_key = (
        _canonical_args_key(call.name, call.arguments)
        if isinstance(call.arguments, dict)
        else exact_key
    )
    quoted_args = _quote_string_args_for_xml_atem(effective_args)
    quoted_key = _canonical_args_key(call.name, quoted_args)

    matched_rid: str | None = None
    matched_args: dict[str, Any] = effective_args

    lock = getattr(prefetcher, "_lock", None)
    streams = getattr(prefetcher, "_streams", None)

    def _scan_stream(rid: str, st: Any) -> bool:
        nonlocal matched_rid, matched_args
        entries = getattr(st, "entries", None)
        if not isinstance(entries, dict):
            return False
        if exact_key in entries:
            matched_rid = rid
            matched_args = effective_args
            return True
        if raw_key != exact_key and raw_key in entries and isinstance(call.arguments, dict):
            matched_rid = rid
            matched_args = call.arguments
            return True
        if quoted_key != exact_key and quoted_key in entries:
            entry = entries[quoted_key]
            tc = getattr(entry, "tool_call", None)
            if getattr(tc, "dialect", None) == "xml_atem":
                matched_rid = rid
                matched_args = quoted_args
                return True
        return False

    if isinstance(streams, dict):
        if lock is not None:
            with lock:
                if request_id is not None:
                    st = streams.get(request_id)
                    if st is not None:
                        _scan_stream(request_id, st)
                else:
                    for rid, st in streams.items():
                        if _scan_stream(rid, st):
                            break
        else:
            if request_id is not None:
                st = streams.get(request_id)
                if st is not None:
                    _scan_stream(request_id, st)
            else:
                for rid, st in streams.items():
                    if _scan_stream(rid, st):
                        break
    elif request_id is not None:
        return prefetcher.consume_result(
            request_id,
            call.name,
            effective_args,
            timeout_s=timeout_s,
        )

    if matched_rid is None:
        if request_id is not None:
            # Record miss on prefetcher telemetry when an explicit request_id was provided.
            return prefetcher.consume_result(
                request_id,
                call.name,
                effective_args,
                timeout_s=timeout_s,
            )
        return None

    pf_res = prefetcher.consume_result(
        matched_rid,
        call.name,
        matched_args,
        timeout_s=timeout_s,
    )
    if pf_res is not None and isinstance(pf_res.value, _PrefetchedExecution):
        if pf_res.value.executed_args != effective_args:
            return None
    return pf_res


class ToolRegistry:
    """Registry of sandboxed built-in, custom, and local MCP tools with prefetch-aware execution."""

    def __init__(
        self,
        policy: ToolPolicy,
        *,
        include_builtin: bool = True,
        enable_web_tools: bool | None = None,
        offline_wiki_fn: Callable[[str], Any] | None = None,
    ) -> None:
        self.policy = policy
        self._lock = threading.RLock()
        self._specs: dict[str, ToolSpec] = {}

        # Execution telemetry
        self._total_calls = 0
        self._error_count = 0
        self._prefetch_hits = 0
        self._prefetch_misses = 0
        self._total_saved_ms = 0.0

        if include_builtin:
            for spec in _build_builtin_specs(self.policy):
                self.register(spec)

        web_enabled = (
            bool(self.policy.enable_web_tools)
            if enable_web_tools is None
            else bool(enable_web_tools)
        )
        if web_enabled:
            self.register_web_tools(offline_wiki_fn=offline_wiki_fn)

    def register_web_tools(
        self,
        *,
        offline_wiki_fn: Callable[[str], Any] | None = None,
        overwrite: bool = True,
    ) -> list[str]:
        """Register opt-in read-only ``web_search`` and ``web_fetch`` tools."""
        from sg_infer.harness.web_search import build_web_tool_specs

        names: list[str] = []
        for spec in build_web_tool_specs(
            offline_wiki_fn=offline_wiki_fn,
            max_output_chars=self.policy.max_output_chars,
        ):
            self.register(spec, overwrite=overwrite)
            names.append(spec.name)
        return names

    def register(self, spec: ToolSpec, *, overwrite: bool = False) -> None:
        """Register a ``ToolSpec``."""
        with self._lock:
            if not overwrite and spec.name in self._specs:
                raise ValueError(f"Tool {spec.name!r} is already registered.")
            self._specs[spec.name] = spec

    def unregister(self, name: str) -> ToolSpec | None:
        """Remove and return a registered tool spec if present."""
        with self._lock:
            return self._specs.pop(name, None)

    def get(self, name: str) -> ToolSpec | None:
        """Look up a registered tool spec by name."""
        with self._lock:
            return self._specs.get(name)

    def tool_names(self, *, read_only_only: bool = False) -> list[str]:
        """Return deterministically sorted registered tool names."""
        with self._lock:
            return sorted(
                spec.name
                for spec in self._specs.values()
                if not read_only_only or spec.read_only
            )

    def to_openai_tools(self, read_only_only: bool = False) -> list[dict[str, Any]]:
        """Export deterministic OpenAI tool schemas sorted by tool name & property keys."""
        with self._lock:
            specs = [
                self._specs[name]
                for name in sorted(self._specs.keys())
                if not read_only_only or self._specs[name].read_only
            ]
        return [spec.to_openai_tool() for spec in specs]

    def register_read_only_with_prefetcher(
        self,
        prefetcher: SpeculativeToolPrefetcher,
    ) -> list[str]:
        """Register all read-only tools with ``prefetcher`` so SSE chunks trigger safe overlap.

        Never registers mutating tools or tools in ``MUTATING_TOOL_DENYLIST``.
        """
        with self._lock:
            ro_specs = [
                self._specs[name]
                for name in sorted(self._specs.keys())
                if self._specs[name].read_only
            ]

        registered: list[str] = []
        for spec in ro_specs:
            if spec.name in MUTATING_TOOL_DENYLIST:
                continue
            if spec.source == "tier0_export":
                continue
            if self._read_tool_requires_approval(spec):
                continue

            pf_lock = getattr(prefetcher, "_lock", None)
            if pf_lock is not None:
                with pf_lock:
                    if spec.name not in prefetcher.allowlist:
                        prefetcher.allowlist = prefetcher.allowlist | {spec.name}
            elif spec.name not in prefetcher.allowlist:
                prefetcher.allowlist = prefetcher.allowlist | {spec.name}

            def _make_handler(bound_spec: ToolSpec) -> Callable[[dict[str, Any]], _PrefetchedExecution]:
                def _handler(args: dict[str, Any]) -> _PrefetchedExecution:
                    unquoted_args = _unquote_json_string_args(args)
                    coercion = coerce_and_validate_arguments(
                        bound_spec.name, unquoted_args, bound_spec.parameters
                    )
                    effective_args = coercion.arguments if coercion.ok else unquoted_args
                    res = self._execute_spec(
                        tool_call_id="prefetch",
                        spec=bound_spec,
                        arguments=effective_args,
                    )
                    return _PrefetchedExecution(result=res, executed_args=effective_args)

                return _handler

            prefetcher.register_handler(spec.name, _make_handler(spec))
            registered.append(spec.name)

        return registered

    def _read_tool_requires_approval(self, spec: ToolSpec) -> bool:
        """Return True if ``spec`` is a read-only tool gated by ``read_approval_callback``."""
        cb = self.policy.read_approval_callback
        if cb is None:
            return False
        owner = getattr(cb, "__self__", None)
        req_fn = getattr(owner, "requires_approval", None)
        if callable(req_fn):
            return bool(req_fn(spec.name, source=spec.source))
        return not spec.source.startswith("tier0_")

    def _record_stats(self, result: ToolExecutionResult, *, checked_prefetch: bool) -> None:
        with self._lock:
            self._total_calls += 1
            if not result.ok:
                self._error_count += 1
            if result.from_prefetch:
                self._prefetch_hits += 1
                self._total_saved_ms += result.saved_ms
            elif checked_prefetch:
                self._prefetch_misses += 1

    def _execute_spec(
        self,
        *,
        tool_call_id: str,
        spec: ToolSpec,
        arguments: Any,
    ) -> ToolExecutionResult:
        t0 = time.perf_counter()
        coerced_keys: dict[str, str] = {}
        stripped_keys: list[str] = []
        try:
            coercion = _coerce_and_validate_spec(spec, arguments)
            validated_args = coercion.arguments
            coerced_keys = dict(coercion.coerced_keys)
            stripped_keys = list(coercion.stripped_keys)
            if spec.read_only:
                self.policy.check_read_allowed(spec.name, validated_args)
            else:
                self.policy.check_mutation_allowed(spec.name, validated_args)

            raw_result = spec.handler(validated_args)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            if isinstance(raw_result, ToolHandlerOutput):
                out_text, extra_trunc = self.policy.truncate_output(raw_result.output)
                return ToolExecutionResult(
                    tool_call_id=tool_call_id,
                    name=spec.name,
                    ok=raw_result.ok,
                    output=out_text,
                    error=raw_result.error,
                    duration_ms=round(elapsed_ms, 3),
                    from_prefetch=False,
                    saved_ms=0.0,
                    truncated=raw_result.truncated or extra_trunc,
                    coerced_keys=coerced_keys,
                    stripped_keys=stripped_keys,
                )

            if isinstance(raw_result, str):
                out_text, truncated = self.policy.truncate_output(raw_result)
            else:
                out_text, truncated = self.policy.truncate_output(
                    json.dumps(raw_result, sort_keys=True, default=str)
                )

            return ToolExecutionResult(
                tool_call_id=tool_call_id,
                name=spec.name,
                ok=True,
                output=out_text,
                error=None,
                duration_ms=round(elapsed_ms, 3),
                from_prefetch=False,
                saved_ms=0.0,
                truncated=truncated,
                coerced_keys=coerced_keys,
                stripped_keys=stripped_keys,
            )
        except (WorkspaceBoundaryError, ToolPermissionError, ToolArgumentError) as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return ToolExecutionResult(
                tool_call_id=tool_call_id,
                name=spec.name,
                ok=False,
                output="",
                error=str(exc),
                duration_ms=round(elapsed_ms, 3),
                from_prefetch=False,
                coerced_keys=coerced_keys,
                stripped_keys=stripped_keys,
            )
        except Exception as exc:  # noqa: BLE001 - tools must surface clean errors to the agent
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return ToolExecutionResult(
                tool_call_id=tool_call_id,
                name=spec.name,
                ok=False,
                output="",
                error=f"{type(exc).__name__}: {exc}",
                duration_ms=round(elapsed_ms, 3),
                from_prefetch=False,
                coerced_keys=coerced_keys,
                stripped_keys=stripped_keys,
            )

    def _convert_prefetch_result(
        self,
        call: ToolCallResult,
        spec: ToolSpec,
        prefetch_res: PrefetchResult,
    ) -> ToolExecutionResult:
        """Convert a ``PrefetchResult`` into a policy-compliant ``ToolExecutionResult``."""
        if isinstance(prefetch_res.value, _PrefetchedExecution):
            inner = prefetch_res.value.result
            return ToolExecutionResult(
                tool_call_id=call.id,
                name=call.name,
                ok=inner.ok,
                output=inner.output,
                error=inner.error,
                duration_ms=round(prefetch_res.wait_ms, 3),
                from_prefetch=True,
                saved_ms=round(prefetch_res.latency_saved_ms, 3),
                truncated=inner.truncated,
            )

        if isinstance(prefetch_res.value, ToolExecutionResult):
            inner = prefetch_res.value
            return ToolExecutionResult(
                tool_call_id=call.id,
                name=call.name,
                ok=inner.ok,
                output=inner.output,
                error=inner.error,
                duration_ms=round(prefetch_res.wait_ms, 3),
                from_prefetch=True,
                saved_ms=round(prefetch_res.latency_saved_ms, 3),
                truncated=inner.truncated,
            )

        # Defense-in-depth if prefetcher used external/default handlers without register_read_only_with_prefetcher:
        # enforce workspace boundary checks on path arguments before accepting external output.
        try:
            validated_args = _validate_arguments_against_spec(spec, call.arguments)
            for key in _PATH_LIKE_ARG_KEYS:
                if key in validated_args and validated_args[key]:
                    self.policy.resolve_path(validated_args[key])
        except (WorkspaceBoundaryError, ToolArgumentError) as exc:
            return ToolExecutionResult(
                tool_call_id=call.id,
                name=call.name,
                ok=False,
                output="",
                error=str(exc),
                duration_ms=round(prefetch_res.wait_ms, 3),
                from_prefetch=True,
                saved_ms=round(prefetch_res.latency_saved_ms, 3),
            )

        if prefetch_res.error:
            return ToolExecutionResult(
                tool_call_id=call.id,
                name=call.name,
                ok=False,
                output="",
                error=prefetch_res.error,
                duration_ms=round(prefetch_res.wait_ms, 3),
                from_prefetch=True,
                saved_ms=round(prefetch_res.latency_saved_ms, 3),
            )

        val = prefetch_res.value
        if isinstance(val, dict) and val.get("error"):
            err = str(val["error"])
            out_text, truncated = self.policy.truncate_output(json.dumps(val, sort_keys=True, default=str))
            return ToolExecutionResult(
                tool_call_id=call.id,
                name=call.name,
                ok=False,
                output=out_text,
                error=err,
                duration_ms=round(prefetch_res.wait_ms, 3),
                from_prefetch=True,
                saved_ms=round(prefetch_res.latency_saved_ms, 3),
                truncated=truncated,
            )

        if isinstance(val, str):
            out_text, truncated = self.policy.truncate_output(val)
        else:
            out_text, truncated = self.policy.truncate_output(json.dumps(val, sort_keys=True, default=str))

        return ToolExecutionResult(
            tool_call_id=call.id,
            name=call.name,
            ok=True,
            output=out_text,
            error=None,
            duration_ms=round(prefetch_res.wait_ms, 3),
            from_prefetch=True,
            saved_ms=round(prefetch_res.latency_saved_ms, 3),
            truncated=truncated,
        )

    def execute(
        self,
        tool_call: ToolCallResult,
        prefetcher: SpeculativeToolPrefetcher | None = None,
        *,
        request_id: str | None = None,
        prefetch_timeout_s: float = 5.0,
    ) -> ToolExecutionResult:
        """Execute a single ``ToolCallResult`` (reusing prefetched read-only result when available)."""
        return self.execute_batch(
            [tool_call],
            prefetcher=prefetcher,
            request_id=request_id,
            prefetch_timeout_s=prefetch_timeout_s,
            max_workers=1,
        )[0]

    def execute_batch(
        self,
        tool_calls: Sequence[ToolCallResult],
        prefetcher: SpeculativeToolPrefetcher | None = None,
        *,
        request_id: str | None = None,
        prefetch_timeout_s: float = 5.0,
        max_workers: int = 8,
    ) -> list[ToolExecutionResult]:
        """Execute a batch of tool calls with prefetch reuse, read-only parallelism, and mutation safety.

        Execution plan preserves exact causal ordering around mutations:
          1. Contiguous read-only segments reuse completed/in-flight ``prefetcher`` results
             immediately (when no prior mutation in the batch could have invalidated them) and
             run remaining read-only calls concurrently via ``ThreadPoolExecutor``.
          2. Mutating tool calls act as causal barriers and execute strictly sequentially in order.
          3. Results are always returned in the exact 1-to-1 order of ``tool_calls``.
        """
        calls = list(tool_calls)
        if not calls:
            return []

        results: list[ToolExecutionResult | None] = [None] * len(calls)
        mutation_occurred = False
        idx = 0

        while idx < len(calls):
            call = calls[idx]
            spec = self.get(call.name)

            if spec is None:
                available = ", ".join(self.tool_names())
                res = ToolExecutionResult(
                    tool_call_id=call.id,
                    name=call.name,
                    ok=False,
                    output="",
                    error=f"Unknown tool {call.name!r}. Available tools: {available}.",
                    duration_ms=0.0,
                    from_prefetch=False,
                )
                results[idx] = res
                self._record_stats(res, checked_prefetch=False)
                idx += 1
                continue

            if not spec.read_only:
                res = self._execute_spec(
                    tool_call_id=call.id,
                    spec=spec,
                    arguments=call.arguments,
                )
                results[idx] = res
                self._record_stats(res, checked_prefetch=False)
                if res.ok:
                    mutation_occurred = True
                idx += 1
                continue

            # Collect contiguous segment of independent read-only tool calls.
            segment: list[tuple[int, ToolCallResult, ToolSpec]] = []
            while idx < len(calls):
                seg_call = calls[idx]
                seg_spec = self.get(seg_call.name)
                if seg_spec is None or not seg_spec.read_only:
                    break
                segment.append((idx, seg_call, seg_spec))
                idx += 1

            pending_exec: list[tuple[int, ToolCallResult, ToolSpec, bool]] = []
            can_use_prefetch = prefetcher is not None and not mutation_occurred

            for pos, seg_call, seg_spec in segment:
                tool_can_prefetch = can_use_prefetch and not self._read_tool_requires_approval(
                    seg_spec
                )
                if tool_can_prefetch and prefetcher is not None:
                    pf_coercion = coerce_and_validate_arguments(
                        seg_spec.name, seg_call.arguments, seg_spec.parameters
                    )
                    pf_canon = pf_coercion.arguments if pf_coercion.ok else None
                    pf_res = _try_consume_prefetch(
                        prefetcher,
                        seg_call,
                        request_id,
                        timeout_s=prefetch_timeout_s,
                        canonical_args=pf_canon,
                    )
                    if pf_res is not None:
                        converted = self._convert_prefetch_result(seg_call, seg_spec, pf_res)
                        if pf_coercion.ok:
                            converted.coerced_keys = dict(pf_coercion.coerced_keys)
                            converted.stripped_keys = list(pf_coercion.stripped_keys)
                        results[pos] = converted
                        self._record_stats(converted, checked_prefetch=True)
                        continue
                pending_exec.append((pos, seg_call, seg_spec, tool_can_prefetch))

            if len(pending_exec) == 1 or self.policy.read_approval_callback is not None:
                for pos, seg_call, seg_spec, checked_pf in pending_exec:
                    res = self._execute_spec(
                        tool_call_id=seg_call.id,
                        spec=seg_spec,
                        arguments=seg_call.arguments,
                    )
                    results[pos] = res
                    self._record_stats(res, checked_prefetch=checked_pf)
            elif len(pending_exec) > 1:
                workers = max(1, min(int(max_workers), len(pending_exec)))
                with ThreadPoolExecutor(
                    max_workers=workers,
                    thread_name_prefix="sg-tool-exec",
                ) as pool:
                    futures = [
                        (
                            pos,
                            checked_pf,
                            pool.submit(
                                self._execute_spec,
                                tool_call_id=seg_call.id,
                                spec=seg_spec,
                                arguments=seg_call.arguments,
                            ),
                        )
                        for pos, seg_call, seg_spec, checked_pf in pending_exec
                    ]
                    for pos, checked_pf, fut in futures:
                        res = fut.result()
                        results[pos] = res
                        self._record_stats(res, checked_prefetch=checked_pf)

        return [r for r in results if r is not None]

    def stats(self) -> dict[str, Any]:
        """Return cumulative tool execution & prefetch reuse metrics."""
        with self._lock:
            return {
                "registered_tools": len(self._specs),
                "read_only_tools": sum(1 for s in self._specs.values() if s.read_only),
                "mutating_tools": sum(1 for s in self._specs.values() if not s.read_only),
                "allow_mutations": self.policy.allow_mutations,
                "total_calls": self._total_calls,
                "error_count": self._error_count,
                "prefetch_hits": self._prefetch_hits,
                "prefetch_misses": self._prefetch_misses,
                "total_saved_ms": round(self._total_saved_ms, 3),
            }


def register_code_tools(
    registry: ToolRegistry,
    workspace_root: Path | None = None,
    *,
    trace_store: TraceLogStore | None = None,
) -> list[str]:
    """Register surgical SWE code intelligence & verification tools into ``registry``.

    Registers:
      * ``build_repo_map`` (``read_only=True``)
      * ``find_symbol`` (``read_only=True``)
      * ``read_symbol`` (``read_only=True``)
      * ``edit_hunk`` (``read_only=False``)
      * ``run_scoped_tests`` (``read_only=False``, capped at 45s timeout)

    Delegates cleanly to ``sg_infer.harness.code_tools`` while enforcing ``ToolPolicy``
    workspace path confinement and the 45-second scoped test timeout cap.
    """
    from sg_infer.harness import code_tools as _ct

    policy = registry.policy
    root = (
        Path(workspace_root).expanduser().resolve()
        if workspace_root is not None
        else policy.workspace_root
    )
    if not root.is_relative_to(policy.workspace_root):
        raise WorkspaceBoundaryError(
            f"Access denied: workspace_root {str(root)!r} escapes policy root "
            f"{str(policy.workspace_root)!r}."
        )
    store = trace_store if trace_store is not None else _ct.TraceLogStore()
    max_scoped_test_timeout_s = 45.0

    def _handle_build_repo_map(args: dict[str, Any]) -> ToolHandlerOutput:
        max_files = _expect_int(args, "max_files", default=200, minimum=1, maximum=1000)
        max_tokens = _expect_int(args, "max_tokens", default=1500, minimum=100, maximum=8000)
        raw_focus_paths = args.get("focus_paths")
        focus_paths: list[str] | None = None
        if raw_focus_paths is not None:
            focus_paths = []
            for fp in raw_focus_paths:
                resolved_fp = policy.resolve_path(fp)
                focus_paths.append(resolved_fp.relative_to(root).as_posix())
        raw_focus_symbols = args.get("focus_symbols")
        focus_symbols = [str(s) for s in raw_focus_symbols] if raw_focus_symbols is not None else None
        res = _ct.build_repo_map(
            root,
            max_files=max_files,
            max_tokens=max_tokens,
            focus_paths=focus_paths,
            focus_symbols=focus_symbols,
            skip_dirs=policy.skip_dirs,
        )
        return ToolHandlerOutput(output=res.rendered, ok=True, truncated=res.truncated)

    def _handle_find_symbol(args: dict[str, Any]) -> ToolHandlerOutput:
        name = _expect_str(args, "name", required=True)
        include_refs = _expect_bool(args, "include_references", default=True)
        max_results = _expect_int(args, "max_results", default=30, minimum=1, maximum=200)
        res = _ct.find_symbol(
            root,
            name=name,
            max_results=max_results,
            include_references=include_refs,
        )
        return ToolHandlerOutput(output=res.rendered, ok=True, truncated=res.truncated)

    def _handle_read_symbol(args: dict[str, Any]) -> ToolHandlerOutput:
        raw_path = _expect_str(args, "path", required=True)
        resolved = policy.resolve_path(raw_path)
        if not resolved.is_relative_to(root):
            raise WorkspaceBoundaryError(
                f"Access denied: path {raw_path!r} resolves outside code tools root {str(root)!r}."
            )
        rel_path = resolved.relative_to(root).as_posix()
        sym_or_lines = _expect_str(args, "symbol_or_lines", required=True)
        ctx = _expect_int(args, "context", default=5, minimum=0, maximum=50)
        res = _ct.read_symbol(root, rel_path, sym_or_lines, context=ctx)
        if not res.ok:
            return ToolHandlerOutput(output="", ok=False, error=res.error or "read_symbol failed.")
        return ToolHandlerOutput(output=str(res), ok=True, truncated=res.truncated)

    def _handle_edit_hunk(args: dict[str, Any]) -> ToolHandlerOutput:
        raw_path = _expect_str(args, "path", required=True)
        resolved = policy.resolve_path(raw_path)
        if not resolved.is_relative_to(root):
            raise WorkspaceBoundaryError(
                f"Access denied: path {raw_path!r} resolves outside code tools root {str(root)!r}."
            )
        rel_path = resolved.relative_to(root).as_posix()
        old_str = _expect_str(args, "old_str", required=True)
        new_str = _expect_str(args, "new_str", required=True)
        check_syntax = _expect_bool(args, "check_syntax", default=True)
        symbol = args.get("symbol")
        if symbol is not None and not isinstance(symbol, str):
            raise ToolArgumentError(
                f"Argument 'symbol' must be a string, got {type(symbol).__name__}."
            )
        res = _ct.edit_hunk(
            root,
            rel_path,
            old_str,
            new_str,
            check_syntax=check_syntax,
            symbol=symbol,
        )
        if not res.ok:
            return ToolHandlerOutput(
                output=res.diff_preview,
                ok=False,
                error=res.error or "edit_hunk failed.",
            )
        return ToolHandlerOutput(
            output=res.diff_preview or f"Applied edit to {res.path}.",
            ok=True,
        )

    def _handle_run_scoped_tests(args: dict[str, Any]) -> ToolHandlerOutput:
        test_cmd = _expect_str(args, "test_cmd", required=True).strip()
        if not test_cmd:
            raise ToolArgumentError("Argument 'test_cmd' must be a non-empty string.")
        req_timeout = _expect_number(
            args,
            "timeout_s",
            default=max_scoped_test_timeout_s,
            minimum=0.1,
            maximum=300.0,
        )
        eff_timeout = min(req_timeout, max_scoped_test_timeout_s)
        res = _ct.run_scoped_tests(
            root,
            test_cmd,
            timeout_s=eff_timeout,
            trace_store=store,
        )
        payload = json.dumps(res.to_dict(), sort_keys=True)
        err: str | None = None
        if not res.passed:
            err = (
                f"Scoped tests timed out after {eff_timeout:.1f}s."
                if res.timed_out
                else f"Scoped tests failed with exit code {res.exit_code}."
            )
        return ToolHandlerOutput(output=payload, ok=res.passed, error=err)

    specs = [
        ToolSpec(
            name="build_repo_map",
            description=(
                "Build a centrality-ranked AST/regex map of repository symbols bounded to max_tokens."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "focus_paths": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional workspace-relative paths to prioritize.",
                    },
                    "focus_symbols": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional symbol names to prioritize.",
                    },
                    "max_files": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 1000,
                        "description": "Maximum source files to scan (default 200).",
                    },
                    "max_tokens": {
                        "type": "integer",
                        "minimum": 100,
                        "maximum": 8000,
                        "description": "Maximum output token budget (default 1500).",
                    },
                },
                "required": [],
            },
            handler=_handle_build_repo_map,
            read_only=True,
            source="code_tools",
        ),
        ToolSpec(
            name="find_symbol",
            description="Find AST definitions and cross-file references for a symbol name.",
            parameters={
                "type": "object",
                "properties": {
                    "include_references": {
                        "type": "boolean",
                        "description": "Whether to include cross-file references (default true).",
                    },
                    "max_results": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 200,
                        "description": "Maximum definitions/references to return (default 30).",
                    },
                    "name": {
                        "type": "string",
                        "description": "Symbol or Class.method name to search.",
                    },
                },
                "required": ["name"],
            },
            handler=_handle_find_symbol,
            read_only=True,
            source="code_tools",
        ),
        ToolSpec(
            name="read_symbol",
            description=(
                "Read a bounded line-numbered symbol definition or line range "
                "(e.g. 'MyClass.run' or '10-40')."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "context": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 50,
                        "description": "Extra context lines before and after target span (default 5).",
                    },
                    "path": {
                        "type": "string",
                        "description": "Workspace-confined relative file path.",
                    },
                    "symbol_or_lines": {
                        "type": "string",
                        "description": "Symbol name (e.g. 'MyClass.run') or line range (e.g. '10-40').",
                    },
                },
                "required": ["path", "symbol_or_lines"],
            },
            handler=_handle_read_symbol,
            read_only=True,
            source="code_tools",
        ),
        ToolSpec(
            name="edit_hunk",
            description=(
                "Atomically replace a unique old_str hunk with new_str, validating "
                "Python/JSON/YAML/TOML syntax and rolling back immediately on syntax errors."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "check_syntax": {
                        "type": "boolean",
                        "description": "Validate syntax and roll back on syntax errors (default true).",
                    },
                    "new_str": {
                        "type": "string",
                        "description": "Replacement text.",
                    },
                    "old_str": {
                        "type": "string",
                        "description": "Exact existing substring to replace uniquely.",
                    },
                    "path": {
                        "type": "string",
                        "description": "Workspace-confined path to edit.",
                    },
                    "symbol": {
                        "type": "string",
                        "description": "Optional symbol name to scope the search-and-replace region.",
                    },
                },
                "required": ["new_str", "old_str", "path"],
            },
            handler=_handle_edit_hunk,
            read_only=False,
            source="code_tools",
        ),
        ToolSpec(
            name="run_scoped_tests",
            description=(
                "Run a bounded pytest/python test command (max 45s timeout) and return structured "
                "pass/fail counts, compact traceback, and an addressable trace_ref_id."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "test_cmd": {
                        "type": "string",
                        "description": "Scoped test command (e.g. 'pytest -q tests/test_mod.py').",
                    },
                    "timeout_s": {
                        "type": "number",
                        "minimum": 0.1,
                        "maximum": 300,
                        "description": "Test timeout in seconds (default 45, strictly capped at 45s).",
                    },
                },
                "required": ["test_cmd"],
            },
            handler=_handle_run_scoped_tests,
            read_only=False,
            source="code_tools",
        ),
    ]

    registered: list[str] = []
    for spec in specs:
        registry.register(spec, overwrite=True)
        registered.append(spec.name)
    return registered


__all__ = [
    "DEFAULT_SANDBOX_READ_DENY_HOME_SUBPATHS",
    "DEFAULT_SKIP_DIRS",
    "SEARCH_DOCS_EXTENSIONS",
    "DocSearchHit",
    "ToolArgumentError",
    "ToolError",
    "ToolExecutionResult",
    "ToolHandler",
    "ToolHandlerOutput",
    "ToolPermissionError",
    "ToolPolicy",
    "ToolRegistry",
    "ToolSpec",
    "WorkspaceBoundaryError",
    "build_macos_seatbelt_profile",
    "canonicalize_json_schema",
    "normalize_file_content_for_write",
    "register_code_tools",
    "repair_tool_call_json",
    "search_workspace_docs",
    "validate_file_content_syntax",
]
