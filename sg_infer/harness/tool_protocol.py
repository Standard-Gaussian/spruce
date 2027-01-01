"""Universal Local-Model Tool-Calling Protocol Engine for ``sg-harness``.

One unified, pure-CPU, zero-``eval()`` source of truth for local Apple Silicon tool calling
across ``Qwen3``, ``Qwen3.5``, ``Gemma-4``, ``Muse-Glimmer``, ``Llama/Mistral``, ``Anthropic``,
``OpenAI``, and large ``MCP`` tool menus:

  A. ``extract_universal_tool_calls(text)``:
     6-dialect parser returning ``(visible_text, list[ParsedToolCall])``:
       1. Qwen / Hermes XML-JSON: ``<tool_call>{"name": ..., "arguments": ...}</tool_call>``
          (including stop-truncated blocks missing ``</tool_call>``).
       2. Gemma-4 Native: ``<|tool_call>call:fn{key:<|"|>val<|"|>, n:3}<tool_call|>``
          (bare keys, ``<|"|>`` string quotes, nested dicts/lists, booleans/numbers, stop-truncated).
       3. Muse-Glimmer ``XML_ATEM``: ``<atem:invoke name="fn"><atem:parameter name="k">v</atem:parameter></atem:invoke>``
          (and unprefixed ``<invoke>`` / ``<parameter>`` variants).
       4. Llama 3 / Mistral ``[TOOL_CALLS]`` JSON array / object.
       5. Anthropic XML ``<tool_use>`` and JSON ``{"type": "tool_use", "id": ..., "name": ..., "input": {...}}``.
       6. Standard OpenAI JSON object / fenced ```` ```json ```` fallback strictly when top-level keys
          match ``{"name", "arguments"}`` (or ``{"id", "name", "arguments"}``).

  B. ``StreamingToolCallExtractor``:
     Stateful incremental ``.feed(delta_chunk) -> list[ParsedToolCall]`` that emits each
     completed tool call the millisecond its closing delimiter arrives mid-stream across
     Qwen, Gemma-4, XML_ATEM, and ``[TOOL_CALLS]`` dialects for mid-stream speculative prefetching.

  C. ``coerce_and_validate_arguments(tool_name, raw_args, json_schema)``:
     Deterministic schema-aware alias mapping, strict type coercion (``"42" -> 42``,
     ``"3.14" -> 3.14``, ``"true" -> True``, JSON-encoded arrays/objects, and ``dict``/``list``
     serialized as valid double-quoted ``json.dumps`` strings), harmless null/empty
     extra-key stripping when ``additionalProperties: false``, and crisp 1-line schema errors.

  D. ``DynamicToolRouter``:
     Sub-millisecond pure-CPU lexical BM25 + pinned-core-tool router for large (30-100+) MCP +
     workspace tool menus while preserving deterministic sorted order for ``RadixPrefixCache``.
"""

from __future__ import annotations

import ast
import copy
import json
import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# Public Data Models
# ---------------------------------------------------------------------------

_TOOL_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.\-:]{0,127}$")


@dataclass(frozen=True)
class ParsedToolCall:
    """Normalized tool call extracted from any supported local/cloud model dialect."""

    id: str
    name: str
    arguments: dict[str, Any]
    dialect: str  # "qwen" | "gemma4" | "xml_atem" | "llama_mistral" | "anthropic" | "openai_json"
    raw_text: str = ""
    repaired: bool = False

    def to_openai_tool_call(self) -> dict[str, Any]:
        """Serialize into standard OpenAI Chat Completions ``tool_calls`` entry."""
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": json.dumps(
                    self.arguments, sort_keys=True, separators=(",", ":"), default=str
                ),
            },
        }


@dataclass
class CoercionResult:
    """Outcome of schema-aware argument alias resolution, coercion, and validation."""

    arguments: dict[str, Any]
    coerced_keys: dict[str, str] = field(default_factory=dict)
    stripped_keys: list[str] = field(default_factory=list)
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None

    @property
    def was_modified(self) -> bool:
        return bool(self.coerced_keys or self.stripped_keys)


# ---------------------------------------------------------------------------
# Deterministic, Safe Local-Model Tool-Call JSON Repair (Zero eval())
# ---------------------------------------------------------------------------

_MARKDOWN_FENCE_RE = re.compile(
    r"^\s*```[a-zA-Z0-9_-]*\s*\n?(.*?)\n?\s*```\s*$",
    re.DOTALL,
)
_UNCLOSED_FENCE_PREFIX_RE = re.compile(r"^\s*```[a-zA-Z0-9_-]*\s*\n", re.DOTALL)
_QWEN_TOOL_CALL_WRAPPER_RE = re.compile(
    r"^\s*<tool_call>\s*(.*?)\s*</tool_call>\s*$",
    re.DOTALL,
)
_GEMMA4_TOOL_CALL_WRAPPER_RE = re.compile(
    r"^\s*<\|tool_call>\s*call:([A-Za-z0-9_.\-:]+)\s*(\{.*\})\s*<(?:tool_call\||\|tool_call\|)>\s*$",
    re.DOTALL,
)
_GEMMA4_STR_DELIM_RE = re.compile(r'<\|"\|>(.*?)<\|"\|>', re.DOTALL)

_PY_TO_JSON_LITERALS: dict[str, str] = {"True": "true", "False": "false", "None": "null"}
_JSON_TO_PY_LITERALS: dict[str, str] = {"true": "True", "false": "False", "null": "None"}


def _strip_markdown_fences(text: str) -> str:
    m = _MARKDOWN_FENCE_RE.match(text)
    if m is not None:
        return m.group(1).strip()
    if text.lstrip().startswith("```"):
        return _UNCLOSED_FENCE_PREFIX_RE.sub("", text, count=1).rstrip("` \t\r\n").strip()
    return text


def _convert_gemma4_string_delimiters(text: str) -> str:
    if '<|"|>' not in text:
        return text
    return _GEMMA4_STR_DELIM_RE.sub(lambda m: json.dumps(m.group(1)), text)


def _strip_trailing_commas_outside_strings(text: str) -> str:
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

        if ch == ",":
            j = i + 1
            while j < n and text[j] in " \t\r\n":
                j += 1
            if j < n and text[j] in ("}", "]"):
                i += 1
                continue

        out.append(ch)
        i += 1
    return "".join(out)


def _replace_literals_outside_strings(text: str, mapping: dict[str, str]) -> str:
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

        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (text[j].isalnum() or text[j] == "_"):
                j += 1
            ident = text[i:j]
            prev_ch = text[i - 1] if i > 0 else ""
            if ident in mapping and prev_ch != ".":
                k = j
                while k < n and text[k] in " \t\r\n":
                    k += 1
                if k < n and text[k] == ":":
                    out.append(ident)
                else:
                    out.append(mapping[ident])
            else:
                out.append(ident)
            i = j
            continue

        out.append(ch)
        i += 1
    return "".join(out)


def _quote_bare_keys_outside_strings(text: str) -> str:
    """Quote bare object keys like ``{path: "a.py", n: 1}`` (Gemma-4 style) without touching values."""
    out: list[str] = []
    in_quote: str | None = None
    escape = False
    prev_sig = ""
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
                prev_sig = '"'
            i += 1
            continue

        if ch in ('"', "'"):
            in_quote = ch
            out.append(ch)
            i += 1
            continue

        if prev_sig in ("{", ",") and (ch.isalpha() or ch == "_"):
            j = i + 1
            while j < n and (text[j].isalnum() or text[j] in ("_", "-")):
                j += 1
            ident = text[i:j]
            k = j
            while k < n and text[k] in " \t\r\n":
                k += 1
            if k < n and text[k] == ":":
                out.append(json.dumps(ident))
                prev_sig = '"'
            else:
                out.append(ident)
                prev_sig = ident[-1]
            i = j
            continue

        out.append(ch)
        if ch not in " \t\r\n":
            prev_sig = ch
        i += 1
    return "".join(out)


def _escape_raw_control_chars_in_double_quotes(text: str) -> str:
    out: list[str] = []
    in_dq = False
    escape = False
    for ch in text:
        if in_dq:
            if escape:
                out.append(ch)
                escape = False
            elif ch == "\\":
                out.append(ch)
                escape = True
            elif ch == '"':
                out.append(ch)
                in_dq = False
            elif ch == "\n":
                out.append("\\n")
            elif ch == "\r":
                out.append("\\r")
            elif ch == "\t":
                out.append("\\t")
            else:
                out.append(ch)
        else:
            if ch == '"':
                in_dq = True
            out.append(ch)
    return "".join(out)


def _is_safe_json_ast(node: ast.AST, *, depth: int = 0) -> bool:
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
        return all(_is_safe_json_ast(elt, depth=depth + 1) for elt in node.elts)
    if isinstance(node, ast.Dict):
        return all(
            k is not None
            and isinstance(k, ast.Constant)
            and type(k.value) is str
            and _is_safe_json_ast(v, depth=depth + 1)
            for k, v in zip(node.keys, node.values, strict=True)
        )
    return False


def _normalize_ast_value(val: Any) -> Any:
    if isinstance(val, tuple):
        return [_normalize_ast_value(item) for item in val]
    if isinstance(val, list):
        return [_normalize_ast_value(item) for item in val]
    if isinstance(val, dict):
        return {str(k): _normalize_ast_value(v) for k, v in val.items()}
    return val


def _safe_ast_literal_value(text: str, *, expect: type) -> Any | None:
    stripped = text.strip()
    if expect is dict and not (stripped.startswith("{") and stripped.endswith("}")):
        return None
    if expect is list and not (stripped.startswith("[") and stripped.endswith("]")):
        return None
    try:
        tree = ast.parse(stripped, mode="eval")
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return None
    expected_ast = ast.Dict if expect is dict else ast.List
    if not isinstance(tree.body, expected_ast) or not _is_safe_json_ast(tree.body):
        return None
    try:
        val = ast.literal_eval(tree)
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return None
    if not isinstance(val, expect):
        return None
    if expect is dict and not all(type(k) is str for k in val):
        return None
    normalized = _normalize_ast_value(val)
    return normalized if isinstance(normalized, expect) else None


def _try_json_dict(text: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _try_json_list_with_repair(raw: str) -> tuple[list[Any] | None, bool]:
    text = raw.strip()
    if not text:
        return None, False
    try:
        direct = json.loads(text)
    except json.JSONDecodeError:
        direct = None
    else:
        if isinstance(direct, list):
            return direct, False
        return None, False

    cleaned = _strip_markdown_fences(text)
    cleaned = _convert_gemma4_string_delimiters(cleaned)
    cleaned = _strip_trailing_commas_outside_strings(cleaned)
    cleaned_json = _replace_literals_outside_strings(cleaned, _PY_TO_JSON_LITERALS)
    cleaned_json = _quote_bare_keys_outside_strings(cleaned_json)
    for candidate in (cleaned_json, _escape_raw_control_chars_in_double_quotes(cleaned_json)):
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, list):
            return parsed, True

    py_candidate = _replace_literals_outside_strings(
        _quote_bare_keys_outside_strings(cleaned),
        _JSON_TO_PY_LITERALS,
    )
    ast_list = _safe_ast_literal_value(py_candidate, expect=list)
    if ast_list is not None:
        return ast_list, True
    return None, False


def repair_tool_call_json(raw: str) -> tuple[dict[str, Any] | None, bool]:
    """Deterministically parse and safely repair slightly malformed tool-call JSON objects.

    Strictly zero ``eval()`` usage: relies only on ``json.loads``, string-aware structural
    cleanup (markdown fences, trailing commas, Python ``True``/``False``/``None`` literals,
    raw control characters inside strings, Gemma-4 ``<|"|>`` string quotes and bare object keys,
    Qwen ``<tool_call>`` / Gemma-4 ``<|tool_call>call:fn{...}<tool_call|>`` wrappers), and
    AST-validated ``ast.literal_eval`` restricted exclusively to JSON-compatible dict literals.

    Returns ``(parsed_dict, was_repaired)``. Returns ``(None, False)`` for non-dict, unsafe,
    or genuinely unparseable payloads.
    """
    if not isinstance(raw, str):
        return None, False

    text = raw.strip()
    if not text:
        return None, False

    # 1. Fast path: exact valid JSON object (no repair needed)
    try:
        direct = json.loads(text)
    except json.JSONDecodeError:
        direct = None
    else:
        if isinstance(direct, dict):
            return direct, False
        if isinstance(direct, str):
            inner_str = direct.strip()
            if inner_str.startswith("{") and inner_str.endswith("}"):
                inner_obj, _ = repair_tool_call_json(inner_str)
                if inner_obj is not None:
                    return inner_obj, True
        return None, False

    # 2. Strip outer markdown code fences first so fenced JSON and fenced <tool_call> blocks both work
    cleaned = _strip_markdown_fences(text)
    if cleaned != text:
        parsed = _try_json_dict(cleaned)
        if parsed is not None:
            return parsed, True

    # 3. Unwrap Qwen <tool_call>...</tool_call> or Gemma-4 <|tool_call>call:fn{...}<tool_call|>
    qwen_match = _QWEN_TOOL_CALL_WRAPPER_RE.match(cleaned)
    if qwen_match is not None:
        inner_dict, _ = repair_tool_call_json(qwen_match.group(1))
        if inner_dict is not None:
            return inner_dict, True
        return None, False

    gemma_match = _GEMMA4_TOOL_CALL_WRAPPER_RE.match(cleaned)
    if gemma_match is not None:
        fn_name = gemma_match.group(1).strip()
        args_dict, _ = repair_tool_call_json(gemma_match.group(2))
        if fn_name and args_dict is not None:
            return {"name": fn_name, "arguments": args_dict}, True
        return None, False

    # 4. Normalize Gemma-4 <|"|> string quotes & bare object keys, trailing commas, and Python literals
    cleaned = _convert_gemma4_string_delimiters(cleaned)
    cleaned = _strip_trailing_commas_outside_strings(cleaned)
    cleaned_json = _replace_literals_outside_strings(cleaned, _PY_TO_JSON_LITERALS)
    cleaned_json = _quote_bare_keys_outside_strings(cleaned_json)

    parsed = _try_json_dict(cleaned_json)
    if parsed is not None:
        return parsed, True

    # 5. Escape raw unescaped newlines/tabs inside double-quoted JSON strings
    escaped_json = _escape_raw_control_chars_in_double_quotes(cleaned_json)
    if escaped_json != cleaned_json:
        parsed = _try_json_dict(escaped_json)
        if parsed is not None:
            return parsed, True

    # 6. Safe AST-validated literal_eval for single-quoted / mixed-quote Python dict literals
    py_candidate = _replace_literals_outside_strings(
        _quote_bare_keys_outside_strings(cleaned),
        _JSON_TO_PY_LITERALS,
    )
    ast_dict = _safe_ast_literal_value(py_candidate, expect=dict)
    if ast_dict is not None:
        return ast_dict, True

    return None, False


# ---------------------------------------------------------------------------
# String-Aware Balanced JSON / Gemma-4 Delimiter Scanner
# ---------------------------------------------------------------------------


def _scan_balanced_json(
    text: str,
    start: int,
    *,
    allow_gemma_quotes: bool = False,
) -> int | None:
    """Return exclusive end index of balanced ``{...}`` or ``[...]`` starting at ``start``."""
    n = len(text)
    if start >= n or text[start] not in ("{", "["):
        return None

    stack: list[str] = [text[start]]
    in_quote: str | None = None
    in_gemma_quote = False
    escape = False
    i = start + 1

    while i < n:
        ch = text[i]
        if in_gemma_quote:
            if ch == "<" and text.startswith('<|"|>', i):
                in_gemma_quote = False
                i += 5
            else:
                i += 1
            continue

        if in_quote is not None:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == in_quote:
                in_quote = None
            i += 1
            continue

        if allow_gemma_quotes and ch == "<" and text.startswith('<|"|>', i):
            in_gemma_quote = True
            i += 5
            continue

        if ch in ('"', "'"):
            in_quote = ch
            i += 1
            continue

        if ch in ("{", "["):
            stack.append(ch)
        elif ch == "}":
            if stack and stack[-1] == "{":
                stack.pop()
                if not stack:
                    return i + 1
            else:
                return None
        elif ch == "]":
            if stack and stack[-1] == "[":
                stack.pop()
                if not stack:
                    return i + 1
            else:
                return None
        i += 1

    return None


# ---------------------------------------------------------------------------
# Section A: Universal 6-Dialect Tool-Call Parser
# ---------------------------------------------------------------------------

_ATEM_INVOKE_OPEN_RE = re.compile(
    r"<(?P<pfx>atem:)?invoke\s+name=[\"'](?P<name>[^\"']+)[\"'][^>]*?(?P<selfclose>/)?>",
    re.DOTALL,
)
_ATEM_PARAM_RE = re.compile(
    r"<(?:atem:)?parameter\s+name=[\"']([^\"']+)[\"'][^>]*>(.*?)</(?:atem:)?parameter>",
    re.DOTALL,
)
_ATEM_EMPTY_WRAPPER_RE = re.compile(
    r"<(?:atem:)?function_calls>\s*</(?:atem:)?function_calls>",
    re.DOTALL,
)
_GEMMA4_HEADER_RE = re.compile(r"<\|tool_call>\s*call:([A-Za-z0-9_.\-:]+)\s*(?=\{)")
_GEMMA4_CLOSE_RE = re.compile(r"\s*<(?:tool_call\||\|tool_call\|)>")
_LLAMA_TOOL_CALLS_RE = re.compile(r"\[TOOL_CALLS\]\s*(?=[\[{])")
_ANTHROPIC_XML_TOOL_USE_RE = re.compile(r"<tool_use>(.*?)</tool_use>", re.DOTALL)
_ANTHROPIC_XML_NAME_RE = re.compile(r"<name>\s*(.*?)\s*</name>", re.DOTALL)
_ANTHROPIC_XML_ID_RE = re.compile(r"<id>\s*(.*?)\s*</id>", re.DOTALL)
_ANTHROPIC_XML_INPUT_RE = re.compile(r"<input>(.*?)</input>", re.DOTALL)
_FENCED_JSON_BLOCK_RE = re.compile(r"```(?:json|JSON)?[ \t]*\n(.*?)\n?[ \t]*```", re.DOTALL)


def _parse_atem_value(raw: str) -> Any:
    stripped = raw.strip()
    if not stripped:
        return ""
    if stripped in ("true", "false", "null") or stripped[0] in ("{", "["):
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            if stripped.startswith("{"):
                repaired, _ = repair_tool_call_json(stripped)
                if repaired is not None:
                    return repaired
            elif stripped.startswith("["):
                repaired_list, _ = _try_json_list_with_repair(stripped)
                if repaired_list is not None:
                    return repaired_list
            return stripped
    if len(stripped) >= 2 and stripped[0] == '"' and stripped[-1] == '"':
        try:
            decoded = json.loads(stripped)
            if isinstance(decoded, str):
                return decoded
        except json.JSONDecodeError:
            pass
    if re.fullmatch(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?", stripped):
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return stripped
    return stripped


def _extract_dict_arguments(raw_args: Any) -> tuple[dict[str, Any] | None, bool]:
    """Normalize a tool call's ``arguments``/``input`` field into a dict."""
    if isinstance(raw_args, dict):
        return raw_args, False
    if isinstance(raw_args, str):
        if not raw_args.strip():
            return {}, False
        parsed, repaired = repair_tool_call_json(raw_args)
        if parsed is not None:
            return parsed, repaired
    return None, False


def _parse_standard_call_dict(
    payload: dict[str, Any],
    *,
    dialect: str,
    raw_text: str,
    was_repaired: bool,
) -> tuple[str | None, str, dict[str, Any], bool] | None:
    """Extract ``(explicit_id, name, args_dict, repaired)`` from a Qwen/Llama/OpenAI dict."""
    fn_block = payload.get("function") if isinstance(payload.get("function"), dict) else None
    raw_name = payload.get("name") or (fn_block.get("name") if fn_block else None)
    if not isinstance(raw_name, str) or not raw_name.strip():
        return None
    tool_name = raw_name.strip()

    if "arguments" in payload:
        raw_args = payload["arguments"]
    elif "parameters" in payload:
        raw_args = payload["parameters"]
    elif fn_block is not None:
        raw_args = fn_block.get("arguments", fn_block.get("parameters", {}))
    else:
        raw_args = {}

    args_dict, args_repaired = _extract_dict_arguments(raw_args)
    if args_dict is None:
        return None

    explicit_id = str(payload["id"]).strip() if payload.get("id") else None
    return explicit_id, tool_name, args_dict, (was_repaired or args_repaired)


def _parse_anthropic_tool_use_dict(
    payload: dict[str, Any],
    *,
    was_repaired: bool,
) -> tuple[str | None, str, dict[str, Any], bool] | None:
    if payload.get("type") != "tool_use":
        return None
    raw_name = payload.get("name")
    if not isinstance(raw_name, str) or not _TOOL_NAME_RE.match(raw_name.strip()):
        return None
    if "input" not in payload:
        return None
    args_dict, args_repaired = _extract_dict_arguments(payload["input"])
    if args_dict is None:
        return None
    explicit_id = str(payload["id"]).strip() if payload.get("id") else None
    return explicit_id, raw_name.strip(), args_dict, (was_repaired or args_repaired)


def _parse_strict_openai_fallback_dict(
    payload: dict[str, Any],
    *,
    was_repaired: bool,
) -> tuple[str | None, str, dict[str, Any], bool] | None:
    """Match strictly when top-level keys are ``{"name", "arguments"}`` (or ``{"id", "name", "arguments"}``)."""
    keys = set(payload.keys())
    if keys != {"name", "arguments"} and keys != {"id", "name", "arguments"}:
        return None
    raw_name = payload.get("name")
    if not isinstance(raw_name, str) or not _TOOL_NAME_RE.match(raw_name.strip()):
        return None
    if "id" in payload and not isinstance(payload["id"], str):
        return None
    args_dict, args_repaired = _extract_dict_arguments(payload["arguments"])
    if args_dict is None:
        return None
    explicit_id = payload["id"].strip() if isinstance(payload.get("id"), str) and payload["id"].strip() else None
    return explicit_id, raw_name.strip(), args_dict, (was_repaired or args_repaired)


def _parse_qwen_inner(
    inner: str,
    raw_text: str,
) -> list[tuple[str | None, str, dict[str, Any], bool]]:
    stripped = inner.strip()
    if not stripped:
        return []
    if stripped.startswith("["):
        arr, arr_rep = _try_json_list_with_repair(stripped)
        if arr is not None:
            items: list[tuple[str | None, str, dict[str, Any], bool]] = []
            for elem in arr:
                if isinstance(elem, dict):
                    parsed = _parse_standard_call_dict(
                        elem, dialect="qwen", raw_text=raw_text, was_repaired=arr_rep
                    )
                    if parsed is not None:
                        items.append(parsed)
            return items
    payload, was_rep = repair_tool_call_json(stripped)
    if payload is None:
        return []
    parsed = _parse_standard_call_dict(
        payload, dialect="qwen", raw_text=raw_text, was_repaired=was_rep
    )
    return [parsed] if parsed is not None else []


def _parse_atem_body(body: str) -> tuple[dict[str, Any] | None, bool]:
    params = list(_ATEM_PARAM_RE.finditer(body))
    if params:
        return {pm.group(1).strip(): _parse_atem_value(pm.group(2)) for pm in params}, False
    stripped = body.strip()
    if not stripped:
        return {}, False
    if stripped.startswith("{"):
        return repair_tool_call_json(stripped)
    return None, False


def _overlaps_any(start: int, end: int, claimed: Sequence[tuple[int, int]]) -> bool:
    for c_start, c_end in claimed:
        if start < c_end and end > c_start:
            return True
    return False


def _clean_visible_text(
    text: str,
    removed_spans: Sequence[tuple[int, int]],
    *,
    had_xml_atem: bool = False,
) -> str:
    if not removed_spans:
        return text.strip()
    parts: list[str] = []
    cursor = 0
    for start, end in sorted(removed_spans):
        if start > cursor:
            parts.append(text[cursor:start])
        cursor = max(cursor, end)
    if cursor < len(text):
        parts.append(text[cursor:])
    visible = "".join(parts)
    if had_xml_atem:
        visible = _ATEM_EMPTY_WRAPPER_RE.sub("", visible)
    visible = re.sub(r"\n{3,}", "\n\n", visible)
    return visible.strip()


def extract_universal_tool_calls(
    text: str,
    *,
    turn_index: int = 1,
    call_counter_start: int = 0,
) -> tuple[str, list[ParsedToolCall]]:
    """Extract ``(visible_text, list[ParsedToolCall])`` cleanly across all 6 tool-calling dialects.

    Dialects supported in deterministic left-to-right appearance order:
      1. Qwen / Hermes XML-JSON: ``<tool_call>...</tool_call>`` (including stop-truncated blocks)
      2. Gemma-4 Native: ``<|tool_call>call:fn{...}<tool_call|>`` (including stop-truncated blocks)
      3. Muse-Glimmer ``XML_ATEM``: ``<atem:invoke>`` / ``<invoke>``
      4. Llama 3 / Mistral ``[TOOL_CALLS]`` JSON array / object
      5. Anthropic XML ``<tool_use>`` and JSON ``{"type": "tool_use", "name": ..., "input": ...}``
      6. OpenAI JSON object / fenced ```` ```json ```` fallback strictly matching ``{"name", "arguments"}``
    """
    if not text:
        return "", []

    # Candidate entries: (start, end, dialect, [(explicit_id, name, args, repaired), ...])
    candidates: list[tuple[int, int, str, list[tuple[str | None, str, dict[str, Any], bool]]]] = []

    # --- Dialect 1: Qwen / Hermes <tool_call>...</tool_call> (+ stop-truncated) ---
    pos = 0
    open_qwen = "<tool_call>"
    close_qwen = "</tool_call>"
    n = len(text)
    while pos < n:
        o_idx = text.find(open_qwen, pos)
        if o_idx == -1:
            break
        inner_start = o_idx + len(open_qwen)
        c_idx = text.find(close_qwen, inner_start)
        if c_idx != -1:
            end_idx = c_idx + len(close_qwen)
            raw_block = text[o_idx:end_idx]
            items = _parse_qwen_inner(text[inner_start:c_idx], raw_block)
            if items:
                candidates.append((o_idx, end_idx, "qwen", items))
            pos = end_idx
        else:
            # Stop-truncated trailing <tool_call> missing </tool_call>
            rem = text[inner_start:]
            raw_block = text[o_idx:]
            items = _parse_qwen_inner(rem, raw_block)
            if items:
                candidates.append((o_idx, n, "qwen", items))
            break

    # --- Dialect 2: Gemma-4 Native <|tool_call>call:fn{...}<tool_call|> (+ stop-truncated) ---
    for gm in _GEMMA4_HEADER_RE.finditer(text):
        fn_name = gm.group(1).strip()
        brace_start = gm.end()
        brace_end = _scan_balanced_json(text, brace_start, allow_gemma_quotes=True)
        if brace_end is None:
            continue
        close_m = _GEMMA4_CLOSE_RE.match(text, brace_end)
        if close_m is not None:
            end_idx = close_m.end()
        elif not text[brace_end:].strip():
            # Stop-truncated trailing Gemma-4 call missing <tool_call|>
            end_idx = n
        else:
            continue
        args_dict, was_rep = repair_tool_call_json(text[brace_start:brace_end])
        if fn_name and args_dict is not None:
            candidates.append((gm.start(), end_idx, "gemma4", [(None, fn_name, args_dict, was_rep)]))

    # --- Dialect 3: Muse-Glimmer XML_ATEM (<atem:invoke> / <invoke>) ---
    pos = 0
    while pos < n:
        om = _ATEM_INVOKE_OPEN_RE.search(text, pos)
        if om is None:
            break
        fn_name = om.group("name").strip()
        pfx = om.group("pfx") or ""
        if om.group("selfclose"):
            if fn_name:
                candidates.append((om.start(), om.end(), "xml_atem", [(None, fn_name, {}, False)]))
            pos = om.end()
            continue
        close_tag = f"</{pfx}invoke>"
        c_idx = text.find(close_tag, om.end())
        if c_idx == -1:
            pos = om.end()
            continue
        end_idx = c_idx + len(close_tag)
        body = text[om.end() : c_idx]
        args_dict, was_rep = _parse_atem_body(body)
        if fn_name and args_dict is not None:
            candidates.append((om.start(), end_idx, "xml_atem", [(None, fn_name, args_dict, was_rep)]))
        pos = end_idx

    # --- Dialect 4: Llama 3 / Mistral [TOOL_CALLS] JSON array or object ---
    for lm in _LLAMA_TOOL_CALLS_RE.finditer(text):
        json_start = lm.end()
        json_end = _scan_balanced_json(text, json_start)
        if json_end is None:
            continue
        raw_json = text[json_start:json_end]
        raw_block = text[lm.start() : json_end]
        parsed_items: list[tuple[str | None, str, dict[str, Any], bool]] = []
        if raw_json.startswith("["):
            arr, arr_rep = _try_json_list_with_repair(raw_json)
            if arr is not None:
                for elem in arr:
                    if isinstance(elem, dict):
                        item = _parse_standard_call_dict(
                            elem,
                            dialect="llama_mistral",
                            raw_text=raw_block,
                            was_repaired=arr_rep,
                        )
                        if item is not None:
                            parsed_items.append(item)
        else:
            obj, obj_rep = repair_tool_call_json(raw_json)
            if obj is not None:
                item = _parse_standard_call_dict(
                    obj,
                    dialect="llama_mistral",
                    raw_text=raw_block,
                    was_repaired=obj_rep,
                )
                if item is not None:
                    parsed_items.append(item)
        if parsed_items:
            candidates.append((lm.start(), json_end, "llama_mistral", parsed_items))

    # --- Dialect 5a: Anthropic XML <tool_use>...</tool_use> ---
    for am in _ANTHROPIC_XML_TOOL_USE_RE.finditer(text):
        inner = am.group(1).strip()
        if not inner:
            continue
        if inner.startswith("{"):
            obj, obj_rep = repair_tool_call_json(inner)
            if obj is not None:
                parsed = _parse_anthropic_tool_use_dict(obj, was_repaired=obj_rep)
                if parsed is None and isinstance(obj.get("name"), str) and "input" in obj:
                    raw_name = obj["name"].strip()
                    args_dict, a_rep = _extract_dict_arguments(obj["input"])
                    if _TOOL_NAME_RE.match(raw_name) and args_dict is not None:
                        eid = str(obj["id"]).strip() if obj.get("id") else None
                        parsed = (eid, raw_name, args_dict, obj_rep or a_rep)
                if parsed is not None:
                    candidates.append((am.start(), am.end(), "anthropic", [parsed]))
                    continue
        nm = _ANTHROPIC_XML_NAME_RE.search(inner)
        if nm is not None:
            fn_name = nm.group(1).strip()
            if _TOOL_NAME_RE.match(fn_name):
                im = _ANTHROPIC_XML_INPUT_RE.search(inner)
                id_m = _ANTHROPIC_XML_ID_RE.search(inner)
                eid = id_m.group(1).strip() if id_m and id_m.group(1).strip() else None
                if im is None or not im.group(1).strip():
                    candidates.append((am.start(), am.end(), "anthropic", [(eid, fn_name, {}, False)]))
                else:
                    args_dict, a_rep = repair_tool_call_json(im.group(1))
                    if args_dict is not None:
                        candidates.append(
                            (am.start(), am.end(), "anthropic", [(eid, fn_name, args_dict, a_rep)])
                        )

    # Resolve Pass 1 non-overlapping spans (left-to-right, earliest wins)
    candidates.sort(key=lambda c: (c[0], -(c[1] - c[0])))
    accepted: list[tuple[int, int, str, list[tuple[str | None, str, dict[str, Any], bool]]]] = []
    claimed_spans: list[tuple[int, int]] = []
    for cand in candidates:
        if not _overlaps_any(cand[0], cand[1], claimed_spans):
            accepted.append(cand)
            claimed_spans.append((cand[0], cand[1]))

    # --- Pass 2: Fenced JSON blocks & standalone JSON objects (Dialect 5b Anthropic JSON + Dialect 6 OpenAI fallback) ---
    # 2a. Fenced ```json ... ``` blocks outside already-claimed spans
    for fm in _FENCED_JSON_BLOCK_RE.finditer(text):
        if _overlaps_any(fm.start(), fm.end(), claimed_spans):
            continue
        inner = fm.group(1).strip()
        if not inner:
            continue
        if inner.startswith("{"):
            obj, obj_rep = repair_tool_call_json(inner)
            if obj is None:
                continue
            anth = _parse_anthropic_tool_use_dict(obj, was_repaired=obj_rep)
            if anth is not None:
                accepted.append((fm.start(), fm.end(), "anthropic", [anth]))
                claimed_spans.append((fm.start(), fm.end()))
                continue
            oai = _parse_strict_openai_fallback_dict(obj, was_repaired=obj_rep)
            if oai is not None:
                accepted.append((fm.start(), fm.end(), "openai_json", [oai]))
                claimed_spans.append((fm.start(), fm.end()))
        elif inner.startswith("["):
            arr, arr_rep = _try_json_list_with_repair(inner)
            if not arr:
                continue
            anth_items = [
                p
                for elem in arr
                if isinstance(elem, dict)
                and (p := _parse_anthropic_tool_use_dict(elem, was_repaired=arr_rep)) is not None
            ]
            if anth_items and all(
                isinstance(elem, dict) and elem.get("type") in ("tool_use", "text") for elem in arr
            ):
                accepted.append((fm.start(), fm.end(), "anthropic", anth_items))
                claimed_spans.append((fm.start(), fm.end()))
                continue
            oai_items = [
                p
                for elem in arr
                if isinstance(elem, dict)
                and (p := _parse_strict_openai_fallback_dict(elem, was_repaired=arr_rep)) is not None
            ]
            if oai_items and len(oai_items) == len(arr):
                accepted.append((fm.start(), fm.end(), "openai_json", oai_items))
                claimed_spans.append((fm.start(), fm.end()))

    # 2b. Standalone top-level JSON objects {...} outside claimed spans
    # (Skip anything wrapped in an unparseable <tool_call>...</tool_call> block so malformed-tag recovery still triggers!)
    malformed_wrapper_spans: list[tuple[int, int]] = []
    for mw in re.finditer(r"<tool_call>.*?</tool_call>", text, re.DOTALL):
        if not _overlaps_any(mw.start(), mw.end(), claimed_spans):
            malformed_wrapper_spans.append((mw.start(), mw.end()))

    scan_pos = 0
    while scan_pos < n:
        brace_idx = text.find("{", scan_pos)
        if brace_idx == -1:
            break
        if _overlaps_any(brace_idx, brace_idx + 1, claimed_spans) or _overlaps_any(
            brace_idx, brace_idx + 1, malformed_wrapper_spans
        ):
            scan_pos = brace_idx + 1
            continue
        brace_end = _scan_balanced_json(text, brace_idx)
        if brace_end is None:
            scan_pos = brace_idx + 1
            continue
        if _overlaps_any(brace_idx, brace_end, claimed_spans) or _overlaps_any(
            brace_idx, brace_end, malformed_wrapper_spans
        ):
            scan_pos = brace_idx + 1
            continue
        snippet = text[brace_idx:brace_end]
        obj, obj_rep = repair_tool_call_json(snippet)
        if obj is not None:
            anth = _parse_anthropic_tool_use_dict(obj, was_repaired=obj_rep)
            if anth is not None:
                accepted.append((brace_idx, brace_end, "anthropic", [anth]))
                claimed_spans.append((brace_idx, brace_end))
                scan_pos = brace_end
                continue
            oai = _parse_strict_openai_fallback_dict(obj, was_repaired=obj_rep)
            if oai is not None:
                accepted.append((brace_idx, brace_end, "openai_json", [oai]))
                claimed_spans.append((brace_idx, brace_end))
                scan_pos = brace_end
                continue
        scan_pos = brace_idx + 1

    if not accepted:
        return text.strip(), []

    accepted.sort(key=lambda item: item[0])
    results: list[ParsedToolCall] = []
    removed_spans: list[tuple[int, int]] = []
    had_xml_atem = False
    counter = call_counter_start

    for start, end, dialect, items in accepted:
        removed_spans.append((start, end))
        if dialect == "xml_atem":
            had_xml_atem = True
        raw_block = text[start:end]
        for explicit_id, fn_name, args_dict, was_rep in items:
            call_id = explicit_id or f"call_{dialect}_{turn_index}_{counter}"
            counter += 1
            results.append(
                ParsedToolCall(
                    id=call_id,
                    name=fn_name,
                    arguments=args_dict,
                    dialect=dialect,
                    raw_text=raw_block,
                    repaired=was_rep,
                )
            )

    visible_text = _clean_visible_text(text, removed_spans, had_xml_atem=had_xml_atem)
    return visible_text, results


# ---------------------------------------------------------------------------
# Section B: Streaming Incremental Multi-Dialect Tool-Call Extractor
# ---------------------------------------------------------------------------

_STREAM_OPEN_MARKERS: tuple[tuple[str, str], ...] = (
    ("<tool_call>", "qwen"),
    ("<|tool_call>", "gemma4"),
    ("<atem:invoke", "xml_atem_prefixed"),
    ("<invoke", "xml_atem_bare"),
    ("[TOOL_CALLS]", "llama_mistral"),
)
_MAX_STREAM_MARKER_LEN: int = max(len(m) for m, _ in _STREAM_OPEN_MARKERS) + 4


class StreamingToolCallExtractor:
    """Stateful incremental multi-dialect extractor for live SSE mid-stream prefetching.

    Call ``.feed(delta_chunk)`` on every streamed token delta; each completed tool call is emitted
    the millisecond its closing delimiter arrives across Qwen (``</tool_call>``), Gemma-4
    (``<tool_call|>`` / ``<|tool_call|>``), Muse ``XML_ATEM`` (``</atem:invoke>`` / ``</invoke>``),
    and Llama/Mistral (balanced ``[TOOL_CALLS] [...]``).
    """

    def __init__(self, *, turn_index: int = 1) -> None:
        self._turn_index = int(turn_index)
        self._buffer: str = ""
        self._scan_offset: int = 0
        self._call_counter: int = 0
        self._emitted_count: int = 0

    @property
    def emitted_count(self) -> int:
        return self._emitted_count

    def reset(self, *, turn_index: int | None = None) -> None:
        if turn_index is not None:
            self._turn_index = int(turn_index)
        self._buffer = ""
        self._scan_offset = 0
        self._call_counter = 0
        self._emitted_count = 0

    def _emit_calls(
        self,
        dialect: str,
        raw_text: str,
        items: Sequence[tuple[str | None, str, dict[str, Any], bool]],
    ) -> list[ParsedToolCall]:
        out: list[ParsedToolCall] = []
        for explicit_id, fn_name, args_dict, was_rep in items:
            call_id = explicit_id or f"call_{dialect}_{self._turn_index}_{self._call_counter}"
            self._call_counter += 1
            self._emitted_count += 1
            out.append(
                ParsedToolCall(
                    id=call_id,
                    name=fn_name,
                    arguments=args_dict,
                    dialect=dialect,
                    raw_text=raw_text,
                    repaired=was_rep,
                )
            )
        return out

    def _find_earliest_marker(self) -> tuple[int, str] | None:
        buf = self._buffer
        offset = self._scan_offset
        best_pos = -1
        best_kind = ""
        for marker, kind in _STREAM_OPEN_MARKERS:
            idx = buf.find(marker, offset)
            if idx != -1 and (best_pos == -1 or idx < best_pos):
                best_pos = idx
                best_kind = kind
        if best_pos == -1:
            return None
        return best_pos, best_kind

    def feed(self, delta_chunk: str) -> list[ParsedToolCall]:
        """Ingest a streamed text chunk and immediately return any newly completed tool calls."""
        if not delta_chunk:
            return []

        self._buffer += delta_chunk
        emitted: list[ParsedToolCall] = []
        buf = self._buffer
        n = len(buf)

        while self._scan_offset < n:
            found = self._find_earliest_marker()
            if found is None:
                # Retain enough tail characters so split opening tags across 1-char chunks never miss
                self._scan_offset = max(self._scan_offset, n - _MAX_STREAM_MARKER_LEN)
                break

            open_pos, kind = found

            if kind == "qwen":
                inner_start = open_pos + len("<tool_call>")
                close_pos = buf.find("</tool_call>", inner_start)
                if close_pos == -1:
                    self._scan_offset = open_pos
                    break
                end_pos = close_pos + len("</tool_call>")
                raw_block = buf[open_pos:end_pos]
                items = _parse_qwen_inner(buf[inner_start:close_pos], raw_block)
                if items:
                    emitted.extend(self._emit_calls("qwen", raw_block, items))
                self._scan_offset = end_pos
                continue

            if kind == "gemma4":
                after_open = open_pos + len("<|tool_call>")
                # Wait until we have either the opening '{' of call:fn{ or a closing tag
                brace_pos = buf.find("{", after_open)
                if brace_pos == -1:
                    close_early = _GEMMA4_CLOSE_RE.search(buf, after_open)
                    if close_early is not None:
                        self._scan_offset = close_early.end()
                        continue
                    self._scan_offset = open_pos
                    break

                header_m = _GEMMA4_HEADER_RE.match(buf, open_pos)
                if header_m is None or header_m.end() != brace_pos:
                    # Malformed Gemma-4 header before '{' -> skip past marker
                    self._scan_offset = after_open
                    continue

                fn_name = header_m.group(1).strip()
                brace_end = _scan_balanced_json(buf, brace_pos, allow_gemma_quotes=True)
                if brace_end is None:
                    # If a closing tag already arrived outside <|"|> strings, the braces are malformed -> skip
                    close_malformed = _GEMMA4_CLOSE_RE.search(buf, brace_pos)
                    if (
                        close_malformed is not None
                        and buf[brace_pos : close_malformed.start()].count('<|"|>') % 2 == 0
                    ):
                        self._scan_offset = close_malformed.end()
                        continue
                    self._scan_offset = open_pos
                    break

                # Arguments balanced — wait for closing delimiter <tool_call|> or <|tool_call|>
                tail = buf[brace_end:].lstrip()
                close_m = _GEMMA4_CLOSE_RE.match(buf, brace_end)
                if close_m is None:
                    # Check whether tail could still be a prefix of <tool_call|> or <|tool_call|>
                    if not tail or "<tool_call|>".startswith(tail) or "<|tool_call|>".startswith(tail):
                        self._scan_offset = open_pos
                        break
                    # Unexpected non-closing text after balanced brace -> skip past marker
                    self._scan_offset = after_open
                    continue

                end_pos = close_m.end()
                raw_block = buf[open_pos:end_pos]
                args_dict, was_rep = repair_tool_call_json(buf[brace_pos:brace_end])
                if fn_name and args_dict is not None:
                    emitted.extend(
                        self._emit_calls("gemma4", raw_block, [(None, fn_name, args_dict, was_rep)])
                    )
                self._scan_offset = end_pos
                continue

            if kind in ("xml_atem_prefixed", "xml_atem_bare"):
                prefix = "atem:" if kind == "xml_atem_prefixed" else ""
                marker_len = len("<atem:invoke") if prefix else len("<invoke")
                after_name = open_pos + marker_len
                if after_name >= n:
                    self._scan_offset = open_pos
                    break
                # Guard against prose tokens like "<invoked>"
                if buf[after_name] not in " \t\r\n/>":
                    self._scan_offset = after_name
                    continue

                gt_pos = buf.find(">", after_name)
                if gt_pos == -1:
                    self._scan_offset = open_pos
                    break

                open_m = _ATEM_INVOKE_OPEN_RE.match(buf, open_pos)
                if open_m is None:
                    self._scan_offset = gt_pos + 1
                    continue

                fn_name = open_m.group("name").strip()
                if open_m.group("selfclose"):
                    end_pos = open_m.end()
                    if fn_name:
                        emitted.extend(
                            self._emit_calls("xml_atem", buf[open_pos:end_pos], [(None, fn_name, {}, False)])
                        )
                    self._scan_offset = end_pos
                    continue

                close_tag = f"</{prefix}invoke>"
                close_pos = buf.find(close_tag, open_m.end())
                if close_pos == -1:
                    self._scan_offset = open_pos
                    break

                end_pos = close_pos + len(close_tag)
                body = buf[open_m.end() : close_pos]
                raw_block = buf[open_pos:end_pos]
                args_dict, was_rep = _parse_atem_body(body)
                if fn_name and args_dict is not None:
                    emitted.extend(
                        self._emit_calls("xml_atem", raw_block, [(None, fn_name, args_dict, was_rep)])
                    )
                self._scan_offset = end_pos
                continue

            if kind == "llama_mistral":
                after_tag = open_pos + len("[TOOL_CALLS]")
                j = after_tag
                while j < n and buf[j] in " \t\r\n":
                    j += 1
                if j >= n:
                    self._scan_offset = open_pos
                    break
                if buf[j] not in ("[", "{"):
                    self._scan_offset = after_tag
                    continue
                json_end = _scan_balanced_json(buf, j)
                if json_end is None:
                    self._scan_offset = open_pos
                    break
                raw_json = buf[j:json_end]
                raw_block = buf[open_pos:json_end]
                parsed_items: list[tuple[str | None, str, dict[str, Any], bool]] = []
                if raw_json.startswith("["):
                    arr, arr_rep = _try_json_list_with_repair(raw_json)
                    if arr is not None:
                        for elem in arr:
                            if isinstance(elem, dict):
                                item = _parse_standard_call_dict(
                                    elem,
                                    dialect="llama_mistral",
                                    raw_text=raw_block,
                                    was_repaired=arr_rep,
                                )
                                if item is not None:
                                    parsed_items.append(item)
                else:
                    obj, obj_rep = repair_tool_call_json(raw_json)
                    if obj is not None:
                        item = _parse_standard_call_dict(
                            obj,
                            dialect="llama_mistral",
                            raw_text=raw_block,
                            was_repaired=obj_rep,
                        )
                        if item is not None:
                            parsed_items.append(item)
                if parsed_items:
                    emitted.extend(self._emit_calls("llama_mistral", raw_block, parsed_items))
                self._scan_offset = json_end
                continue

        return emitted

    def flush(self) -> list[ParsedToolCall]:
        """Salvage any stop-truncated trailing Qwen or Gemma-4 block at end-of-stream."""
        rem = self._buffer[self._scan_offset :]
        if not rem.strip():
            return []
        _, trailing = extract_universal_tool_calls(
            rem,
            turn_index=self._turn_index,
            call_counter_start=self._call_counter,
        )
        if trailing:
            self._call_counter += len(trailing)
            self._emitted_count += len(trailing)
            self._scan_offset = len(self._buffer)
        return trailing


# ---------------------------------------------------------------------------
# Section C: Schema-Aware Argument Coercion & Alias Resolution
# ---------------------------------------------------------------------------

# Canonical schema parameter -> ordered well-known small-model synonym keys.
# Applied ONLY when the canonical key exists in schema properties, is missing from raw_args,
# the alias is NOT itself a declared schema property, and the mapping is strictly unambiguous.
ARGUMENT_ALIAS_GROUPS: dict[str, tuple[str, ...]] = {
    "path": (
        "file_path",
        "filepath",
        "filename",
        "file_name",
        "file",
        "directory",
        "dir",
        "dir_path",
        "folder",
        "root",
        "target_path",
    ),
    "file_path": ("path", "filepath", "filename", "file_name", "file"),
    "command": ("cmd", "shell_command", "shell_cmd", "bash_command", "script"),
    "pattern": ("regex", "query", "search_pattern", "glob", "glob_pattern"),
    "old_text": ("old_string", "old_str", "search", "target", "find", "before"),
    "new_text": ("new_string", "new_str", "replace", "replacement", "after"),
    "target": ("old_text", "old_string", "old_str", "search", "find"),
    "replacement": ("new_text", "new_string", "new_str", "replace"),
    "content": ("contents", "text", "body", "file_content", "data"),
    "start_line": ("start", "from_line", "line_start"),
    "end_line": ("end", "to_line", "line_end"),
    "max_matches": ("limit", "max_results"),
    "max_entries": ("limit", "max_results"),
    "timeout_s": ("timeout", "timeout_seconds", "timeout_sec"),
}

_INT_STR_RE = re.compile(r"^[+-]?\d+$")
_INT_ZERO_FLOAT_STR_RE = re.compile(r"^[+-]?\d+\.0+$")


def _extract_allowed_types(prop_schema: dict[str, Any]) -> list[str]:
    """Return list of allowed JSON Schema primitive types for a property."""
    raw_type = prop_schema.get("type")
    if isinstance(raw_type, str):
        return [raw_type]
    if isinstance(raw_type, list):
        return [str(t) for t in raw_type if isinstance(t, str)]
    for union_key in ("anyOf", "oneOf"):
        variants = prop_schema.get(union_key)
        if isinstance(variants, list):
            collected: list[str] = []
            for v in variants:
                if isinstance(v, dict):
                    collected.extend(_extract_allowed_types(v))
            if collected:
                return list(dict.fromkeys(collected))
    return []


def _coerce_value_for_type(
    key: str,
    val: Any,
    expected_type: str,
) -> tuple[bool, Any, str | None, str | None]:
    """Attempt strict validation/coercion for a single JSON Schema type.

    Returns ``(ok, coerced_value, coercion_tag, error_message)``.
    """
    if expected_type == "null":
        if val is None:
            return True, None, None, None
        return False, val, None, f"Argument {key!r} must be null, got {type(val).__name__}."

    if expected_type == "string":
        if isinstance(val, str):
            return True, val, None, None
        if isinstance(val, (dict, list)):
            try:
                serialized = json.dumps(val, indent=2, ensure_ascii=False)
            except (TypeError, ValueError):
                return (
                    False,
                    val,
                    None,
                    f"Argument {key!r} must be a string, got non-JSON-serializable {type(val).__name__}.",
                )
            return True, serialized, f"type:{type(val).__name__}->json_str", None
        return False, val, None, f"Argument {key!r} must be a string, got {type(val).__name__}."

    if expected_type == "integer":
        if isinstance(val, bool):
            return False, val, None, f"Argument {key!r} must be an integer, got bool."
        if isinstance(val, int):
            return True, val, None, None
        if isinstance(val, float) and math.isfinite(val) and val.is_integer():
            return True, int(val), "type:float->int", None
        if isinstance(val, str):
            s = val.strip()
            if _INT_STR_RE.match(s):
                return True, int(s), "type:str->int", None
            if _INT_ZERO_FLOAT_STR_RE.match(s):
                return True, int(float(s)), "type:str->int", None
        return False, val, None, f"Argument {key!r} must be an integer, got {type(val).__name__}."

    if expected_type == "number":
        if isinstance(val, bool):
            return False, val, None, f"Argument {key!r} must be a number, got bool."
        if isinstance(val, (int, float)) and math.isfinite(float(val)):
            return True, val, None, None
        if isinstance(val, str):
            s = val.strip()
            if s:
                try:
                    num = float(s)
                except ValueError:
                    num = math.nan
                if math.isfinite(num):
                    return True, num, "type:str->float", None
        return False, val, None, f"Argument {key!r} must be a number, got {type(val).__name__}."

    if expected_type == "boolean":
        if isinstance(val, bool):
            return True, val, None, None
        if isinstance(val, str):
            low = val.strip().lower()
            if low == "true":
                return True, True, "type:str->bool", None
            if low == "false":
                return True, False, "type:str->bool", None
        return False, val, None, f"Argument {key!r} must be a boolean, got {type(val).__name__}."

    if expected_type == "array":
        if isinstance(val, list):
            return True, val, None, None
        if isinstance(val, str):
            s = val.strip()
            if s.startswith("[") and s.endswith("]"):
                parsed_list, _ = _try_json_list_with_repair(s)
                if parsed_list is not None:
                    return True, parsed_list, "type:str->array", None
        return False, val, None, f"Argument {key!r} must be an array, got {type(val).__name__}."

    if expected_type == "object":
        if isinstance(val, dict):
            return True, val, None, None
        if isinstance(val, str):
            s = val.strip()
            if s.startswith("{") and s.endswith("}"):
                parsed_obj, _ = repair_tool_call_json(s)
                if parsed_obj is not None:
                    return True, parsed_obj, "type:str->object", None
        return False, val, None, f"Argument {key!r} must be an object, got {type(val).__name__}."

    # Unknown/unconstrained schema type
    return True, val, None, None


def coerce_and_validate_arguments(
    tool_name: str,
    raw_args: Any,
    json_schema: dict[str, Any] | None,
) -> CoercionResult:
    """Resolve safe parameter aliases, strictly coerce primitive/JSON types, and validate against schema.

    1. Parses string ``raw_args`` via ``repair_tool_call_json`` (rejecting non-dict payloads).
    2. Maps well-known aliases ONLY when the canonical key is absent (or None), the alias is not
       itself a declared schema property, and the mapping is unambiguous. Never clobbers existing
       canonical keys.
    3. When ``additionalProperties: false``, strips harmless null/empty extra keys (reporting them
       in ``stripped_keys``) and rejects non-empty unknown keys with a crisp 1-line schema error.
    4. Checks missing required keys with a crisp 1-line schema error.
    5. Strictly coerces ``"42" -> 42``, ``"3.14" -> 3.14``, ``"true"/"false" -> True/False``,
       JSON-encoded arrays/objects, ``dict``/``list`` -> valid double-quoted JSON strings when
       ``type == "string"``, and checks ``enum`` / numeric ``minimum`` / ``maximum`` bounds
       while rejecting genuinely invalid types (including ``bool`` for ``integer``/``number``).
    """
    # 1. Normalize raw_args to dict
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped:
            args: dict[str, Any] = {}
        else:
            repaired_dict, _ = repair_tool_call_json(stripped)
            if repaired_dict is not None:
                args = dict(repaired_dict)
            else:
                try:
                    loaded = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    return CoercionResult(
                        arguments={},
                        error=f"Tool {tool_name!r} arguments string is not valid JSON: {exc}",
                    )
                if not isinstance(loaded, dict):
                    return CoercionResult(
                        arguments={},
                        error=(
                            f"Tool {tool_name!r} expects an object of arguments, "
                            f"got {type(loaded).__name__}."
                        ),
                    )
                args = dict(loaded)
    elif isinstance(raw_args, dict):
        args = dict(raw_args)
    else:
        return CoercionResult(
            arguments={},
            error=(
                f"Tool {tool_name!r} expects an object of arguments, "
                f"got {type(raw_args).__name__}."
            ),
        )

    if not isinstance(json_schema, dict):
        return CoercionResult(arguments=args)

    # Support passing either an OpenAI tool wrapper or a raw JSON Schema object
    schema = json_schema
    if "function" in schema and isinstance(schema["function"], dict):
        schema = schema["function"].get("parameters", {})
    if not isinstance(schema, dict):
        return CoercionResult(arguments=args)

    props = schema.get("properties")
    if not isinstance(props, dict):
        props = {}
    required_raw = schema.get("required")
    required = [str(r) for r in required_raw] if isinstance(required_raw, list) else []
    additional = schema.get("additionalProperties", True)

    coerced_keys: dict[str, str] = {}
    stripped_keys: list[str] = []

    # 2. Safe, unambiguous alias resolution (required keys first, then optional keys)
    missing_canon_keys = [
        k for k in required if k in props and (k not in args or args[k] is None)
    ] + [
        k
        for k in sorted(props.keys())
        if k not in required and (k not in args or args[k] is None)
    ]

    # Map each present unknown non-None key to all missing canonical keys that accept it as an alias
    unknown_non_null = {
        k for k, v in args.items() if k not in props and v is not None
    }
    alias_targets: dict[str, list[str]] = {}
    for canon in missing_canon_keys:
        for alias in ARGUMENT_ALIAS_GROUPS.get(canon, ()):
            if alias in unknown_non_null:
                alias_targets.setdefault(alias, []).append(canon)

    for canon in missing_canon_keys:
        aliases = ARGUMENT_ALIAS_GROUPS.get(canon)
        if not aliases:
            continue
        present_aliases = [a for a in aliases if a in unknown_non_null and a in args]
        if len(present_aliases) != 1:
            # Ambiguous (0 or >=2 competing aliases present) -> never guess!
            continue
        chosen_alias = present_aliases[0]
        # Ensure chosen_alias does not ambiguously match multiple missing canonical keys
        targets = alias_targets.get(chosen_alias, [])
        # If multiple targets exist, only allow if uniquely targeting a required key over optional ones
        if len(targets) > 1:
            req_targets = [t for t in targets if t in required]
            if len(req_targets) != 1 or req_targets[0] != canon:
                continue
        args[canon] = args.pop(chosen_alias)
        unknown_non_null.discard(chosen_alias)
        coerced_keys[canon] = f"alias:{chosen_alias}->{canon}"

    valid_keys_str = ", ".join(sorted(props.keys())) or "(none)"

    # 3. Unknown extra-key handling when additionalProperties is explicitly False
    if additional is False:
        unknown_keys = sorted(k for k in args if k not in props)
        hard_unknown: list[str] = []
        for uk in unknown_keys:
            val = args[uk]
            if val is None or val == "":
                args.pop(uk, None)
                stripped_keys.append(uk)
            else:
                hard_unknown.append(uk)
        if hard_unknown:
            return CoercionResult(
                arguments=args,
                coerced_keys=coerced_keys,
                stripped_keys=stripped_keys,
                error=(
                    f"Unknown argument(s) for {tool_name!r}: {', '.join(hard_unknown)}. "
                    f"Valid parameters: {valid_keys_str}."
                ),
            )

    # 4. Required parameter check
    missing_req = [r for r in required if r not in args or args[r] is None]
    if missing_req:
        return CoercionResult(
            arguments=args,
            coerced_keys=coerced_keys,
            stripped_keys=stripped_keys,
            error=(
                f"Missing required argument(s) for {tool_name!r}: {', '.join(missing_req)}. "
                f"Valid parameters: {valid_keys_str}."
            ),
        )

    # 5. Strict type coercion + enum / range validation per declared property
    for key in sorted(args.keys()):
        if key not in props:
            continue
        prop_schema = props[key]
        if not isinstance(prop_schema, dict):
            continue
        val = args[key]
        if val is None:
            # Optional None passes through cleanly (handler applies default)
            if key not in required:
                continue
            allowed = _extract_allowed_types(prop_schema)
            if "null" in allowed:
                continue

        allowed_types = _extract_allowed_types(prop_schema)
        if allowed_types:
            matched = False
            last_err: str | None = None
            # Prefer exact (non-coercing) type match before coercing
            for t in allowed_types:
                ok, new_val, tag, err = _coerce_value_for_type(key, val, t)
                if ok and tag is None:
                    args[key] = new_val
                    matched = True
                    break
            if not matched:
                for t in allowed_types:
                    ok, new_val, tag, err = _coerce_value_for_type(key, val, t)
                    if ok:
                        args[key] = new_val
                        if tag is not None:
                            prev = coerced_keys.get(key)
                            coerced_keys[key] = f"{prev}+{tag}" if prev else tag
                        matched = True
                        break
                    last_err = err
            if not matched:
                return CoercionResult(
                    arguments=args,
                    coerced_keys=coerced_keys,
                    stripped_keys=stripped_keys,
                    error=last_err
                    or f"Argument {key!r} for {tool_name!r} failed schema type validation ({allowed_types}).",
                )

        # Validate enum constraint if declared
        cur_val = args[key]
        enum_vals = prop_schema.get("enum")
        if isinstance(enum_vals, list) and enum_vals and cur_val is not None:
            if cur_val not in enum_vals:
                return CoercionResult(
                    arguments=args,
                    coerced_keys=coerced_keys,
                    stripped_keys=stripped_keys,
                    error=(
                        f"Argument {key!r} for {tool_name!r} must be one of {enum_vals}, "
                        f"got {cur_val!r}."
                    ),
                )

        # Validate numeric minimum / maximum if declared
        if isinstance(cur_val, (int, float)) and not isinstance(cur_val, bool):
            minimum = prop_schema.get("minimum")
            maximum = prop_schema.get("maximum")
            if isinstance(minimum, (int, float)) and cur_val < minimum:
                return CoercionResult(
                    arguments=args,
                    coerced_keys=coerced_keys,
                    stripped_keys=stripped_keys,
                    error=f"Argument {key!r} must be >= {minimum}, got {cur_val}.",
                )
            if isinstance(maximum, (int, float)) and cur_val > maximum:
                return CoercionResult(
                    arguments=args,
                    coerced_keys=coerced_keys,
                    stripped_keys=stripped_keys,
                    error=f"Argument {key!r} must be <= {maximum}, got {cur_val}.",
                )

    return CoercionResult(
        arguments=args,
        coerced_keys=coerced_keys,
        stripped_keys=stripped_keys,
        error=None,
    )


# ---------------------------------------------------------------------------
# Section D: Dynamic Tool-Menu Retriever (Sub-ms Pure-CPU BM25 Router)
# ---------------------------------------------------------------------------

DEFAULT_PINNED_CORE_TOOLS: frozenset[str] = frozenset(
    {
        "read_file",
        "write_file",
        "edit_file",
        "glob_files",
        "grep_search",
        "run_shell",
    }
)

_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")
_TOKEN_SPLIT_RE = re.compile(r"[A-Za-z0-9]+")
_STOP_WORDS: frozenset[str] = frozenset(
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
        "in",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "use",
        "with",
    }
)


def _normalize_token(tok: str) -> str:
    low = tok.lower()
    if len(low) > 4 and low.endswith("ies"):
        return low[:-3] + "y"
    if len(low) > 4 and low.endswith("es") and low[-3] in ("s", "x", "z", "h"):
        return low[:-2]
    if len(low) > 3 and low.endswith("s") and not low.endswith("ss"):
        return low[:-1]
    return low


def _tokenize_for_bm25(text: str) -> list[str]:
    if not text:
        return []
    expanded = _CAMEL_BOUNDARY_RE.sub(r"\1 \2", text)
    tokens: list[str] = []
    for raw in _TOKEN_SPLIT_RE.findall(expanded):
        low = raw.lower()
        if len(low) <= 1 or low in _STOP_WORDS:
            continue
        norm = _normalize_token(low)
        tokens.append(norm)
    return tokens


def _tool_schema_name(schema: dict[str, Any]) -> str:
    fn = schema.get("function")
    if isinstance(fn, dict):
        return str(fn.get("name", "")).strip()
    return str(schema.get("name", "")).strip()


def _tool_schema_fields(schema: dict[str, Any]) -> tuple[str, str, str]:
    fn = schema.get("function") if isinstance(schema.get("function"), dict) else schema
    name = str(fn.get("name", "")).strip()
    desc = str(fn.get("description", "") or "")
    params = fn.get("parameters")
    param_parts: list[str] = []
    if isinstance(params, dict) and isinstance(params.get("properties"), dict):
        for pname, pschema in params["properties"].items():
            param_parts.append(str(pname))
            if isinstance(pschema, dict) and pschema.get("description"):
                param_parts.append(str(pschema["description"]))
    return name, desc, " ".join(param_parts)


@dataclass
class _IndexedToolDoc:
    name: str
    schema: dict[str, Any]
    tf: dict[str, float]
    doc_len: float


class _ToolBM25Index:
    """Precomputed lightweight Okapi BM25 index over OpenAI tool schemas."""

    def __init__(self, tools: Sequence[dict[str, Any]], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self.docs: list[_IndexedToolDoc] = []
        df: Counter[str] = Counter()

        sorted_tools = sorted(tools, key=_tool_schema_name)
        for schema in sorted_tools:
            name, desc, param_text = _tool_schema_fields(schema)
            tf: dict[str, float] = {}
            for tok in _tokenize_for_bm25(name):
                tf[tok] = tf.get(tok, 0.0) + 3.0
            for tok in _tokenize_for_bm25(desc):
                tf[tok] = tf.get(tok, 0.0) + 1.5
            for tok in _tokenize_for_bm25(param_text):
                tf[tok] = tf.get(tok, 0.0) + 1.0
            doc_len = sum(tf.values()) or 1.0
            self.docs.append(_IndexedToolDoc(name=name, schema=schema, tf=tf, doc_len=doc_len))
            for tok in tf:
                df[tok] += 1

        n_docs = len(self.docs)
        self.avg_dl = (sum(d.doc_len for d in self.docs) / n_docs) if n_docs > 0 else 1.0
        self.idf: dict[str, float] = {
            tok: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for tok, freq in df.items()
        }

    def score_all(
        self,
        query: str,
        *,
        recent_tools: Sequence[str] = (),
    ) -> list[tuple[_IndexedToolDoc, float]]:
        q_tokens = _tokenize_for_bm25(query)
        q_low = query.lower()
        recent_set = set(recent_tools)
        k1 = self.k1
        b = self.b
        avg_dl = self.avg_dl
        idf = self.idf

        scored: list[tuple[_IndexedToolDoc, float]] = []
        for doc in self.docs:
            score = 0.0
            tf = doc.tf
            denom_base = k1 * (1.0 - b + b * (doc.doc_len / avg_dl))
            for qt in q_tokens:
                freq = tf.get(qt)
                if freq is not None:
                    score += idf.get(qt, 0.0) * (freq * (k1 + 1.0)) / (freq + denom_base)

            # Exact tool-name mention boost (e.g., user explicitly mentions "stripe_refund")
            name_low = doc.name.lower()
            if name_low and name_low in q_low:
                score += 12.0

            # Multi-turn continuity boost for recently invoked tools
            if doc.name in recent_set:
                score += 2.5

            scored.append((doc, score))

        scored.sort(key=lambda pair: (-pair[1], pair[0].name))
        return scored


class DynamicToolRouter:
    """Sub-millisecond pure-CPU lexical BM25 + pinned-core-tool router for large MCP tool menus.

    Prefix-cache-optimal design (``RadixPrefixCache`` Block 0 immutability):
      * Only activates when total tools ``>= min_tools_for_routing`` (default ``13``, i.e. ``> 12``
        tools). For ``<= 12`` tools, all schemas remain static in Block 0 with zero filtering.
      * For large menus (``> 12`` tools), supports TWO modes:
          1. **Tail-only dynamic injection (recommended for ``SGAgent``):** Keep ``pinned_core_tools``
             100% immutable in Block 0 across all turns and inject dynamically retrieved extra tools
             strictly at the **tail** via ``select_tail_tools(...)`` +
             ``format_retrieved_tools_tail(...)`` so Block ``0..P-1`` stays byte-identical (95%+
             ``RadixPrefixCache`` hit rate!).
          2. **Combined top-K selection:** ``select(query, ...)`` returns pinned core tools + top
             BM25-ranked schemas up to ``max_active_tools`` sorted deterministically by tool name.
    """

    def __init__(
        self,
        all_tools: Sequence[dict[str, Any]] | None = None,
        *,
        max_active_tools: int = 12,
        min_tools_for_routing: int = 13,
        pinned_tools: Iterable[str] = DEFAULT_PINNED_CORE_TOOLS,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if max_active_tools < 1:
            raise ValueError("max_active_tools must be >= 1")
        if min_tools_for_routing < 1:
            raise ValueError("min_tools_for_routing must be >= 1")
        self.max_active_tools = int(max_active_tools)
        self.min_tools_for_routing = int(min_tools_for_routing)
        self.pinned_tools: frozenset[str] = frozenset(str(t).strip() for t in pinned_tools)
        self.k1 = float(k1)
        self.b = float(b)

        self._default_tools: list[dict[str, Any]] = (
            sorted((copy.deepcopy(t) for t in all_tools), key=_tool_schema_name)
            if all_tools is not None
            else []
        )
        self._cached_sig: tuple[str, ...] | None = None
        self._cached_index: _ToolBM25Index | None = None
        if self._default_tools:
            self._cached_sig = tuple(_tool_schema_name(t) for t in self._default_tools)
            self._cached_index = _ToolBM25Index(self._default_tools, k1=self.k1, b=self.b)

    def _get_index(
        self,
        tools: Sequence[dict[str, Any]] | None,
    ) -> tuple[_ToolBM25Index, list[dict[str, Any]]]:
        active_list = list(tools) if tools is not None else self._default_tools
        sig = tuple(sorted(_tool_schema_name(t) for t in active_list))
        if self._cached_index is not None and self._cached_sig == sig:
            return self._cached_index, [d.schema for d in self._cached_index.docs]
        idx = _ToolBM25Index(active_list, k1=self.k1, b=self.b)
        self._cached_sig = sig
        self._cached_index = idx
        return idx, [d.schema for d in idx.docs]

    def should_route(self, tools: Sequence[dict[str, Any]] | None = None) -> bool:
        """Return True iff the catalog exceeds the static threshold (``len >= min_tools_for_routing``)."""
        active_list = list(tools) if tools is not None else self._default_tools
        return len(active_list) >= self.min_tools_for_routing

    def pinned_core_tools(self, tools: Sequence[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
        """Return the immutable Block 0 static tool schemas.

        When ``not should_route(tools)``, returns ALL tools sorted deterministically.
        When routing is active (``> 12`` tools), returns ONLY the pinned core workspace tools
        present in the catalog so Block 0 stays 100% immutable across every turn!
        """
        idx, sorted_all = self._get_index(tools)
        if len(sorted_all) < self.min_tools_for_routing:
            return list(sorted_all)
        return [doc.schema for doc in idx.docs if doc.name in self.pinned_tools]

    def rank(
        self,
        query: str,
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        recent_tools: Sequence[str] = (),
    ) -> list[tuple[str, float]]:
        """Return all tools ranked by ``(tool_name, bm25_score)`` descending."""
        idx, _ = self._get_index(tools)
        return [
            (doc.name, round(score, 4))
            for doc, score in idx.score_all(query, recent_tools=recent_tools)
        ]

    def select_tail_tools(
        self,
        query: str,
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        max_retrieved_tools: int | None = None,
        recent_tools: Sequence[str] = (),
    ) -> list[dict[str, Any]]:
        """Return ONLY the dynamically retrieved non-pinned tools for tail-only injection.

        Returns ``[]`` when ``len(tools) < min_tools_for_routing`` (all tools already live in
        static Block 0). Otherwise returns up to ``max_retrieved_tools`` (defaulting to
        ``max(1, max_active_tools - len(pinned_present))``) top BM25-ranked non-pinned tool
        schemas sorted deterministically by name.
        """
        idx, sorted_all = self._get_index(tools)
        if len(sorted_all) < self.min_tools_for_routing:
            return []

        pinned_names = {doc.name for doc in idx.docs if doc.name in self.pinned_tools}
        if max_retrieved_tools is not None:
            k = max(0, int(max_retrieved_tools))
        else:
            k = max(1, self.max_active_tools - len(pinned_names))
        if k == 0:
            return []

        chosen: list[_IndexedToolDoc] = []
        for doc, _score in idx.score_all(query, recent_tools=recent_tools):
            if doc.name in pinned_names:
                continue
            chosen.append(doc)
            if len(chosen) >= k:
                break

        chosen.sort(key=lambda d: d.name)
        return [d.schema for d in chosen]

    @staticmethod
    def format_retrieved_tools_tail(retrieved_tools: Sequence[dict[str, Any]]) -> str:
        """Render dynamically retrieved tools as a compact, deterministic ``<retrieved_tools>`` tail block."""
        if not retrieved_tools:
            return ""
        sorted_schemas = sorted(retrieved_tools, key=_tool_schema_name)
        lines: list[str] = [
            "<retrieved_tools>",
            "Additional relevant tools available for this turn (call them using standard tool-call syntax):",
        ]
        for schema in sorted_schemas:
            fn = schema.get("function") if isinstance(schema.get("function"), dict) else schema
            name = str(fn.get("name", "")).strip()
            desc = str(fn.get("description", "") or "").strip()
            params = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {}
            compact_params = json.dumps(params, sort_keys=True, separators=(",", ":"))
            lines.append(f"- {name}: {desc} | parameters={compact_params}")
        lines.append("</retrieved_tools>")
        return "\n".join(lines)

    def select(
        self,
        query: str,
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        max_active_tools: int | None = None,
        recent_tools: Sequence[str] = (),
    ) -> list[dict[str, Any]]:
        """Return up to ``max_active_tools`` relevant tool schemas sorted deterministically by name.

        When total tools ``< min_tools_for_routing`` or ``<= limit``, returns all tools untouched.
        """
        limit = self.max_active_tools if max_active_tools is None else max(1, int(max_active_tools))
        idx, sorted_all = self._get_index(tools)
        if len(sorted_all) < self.min_tools_for_routing or len(sorted_all) <= limit:
            return list(sorted_all)

        # 1. Always pin core workspace tools that exist in the catalog
        pinned_docs: list[_IndexedToolDoc] = [
            doc for doc in idx.docs if doc.name in self.pinned_tools
        ]
        selected_map: dict[str, dict[str, Any]] = {}
        for doc in pinned_docs[:limit]:
            selected_map[doc.name] = doc.schema

        # 2. Fill remaining slots with top BM25-ranked non-pinned tools
        remaining = limit - len(selected_map)
        if remaining > 0:
            for doc, _score in idx.score_all(query, recent_tools=recent_tools):
                if doc.name in selected_map:
                    continue
                selected_map[doc.name] = doc.schema
                remaining -= 1
                if remaining == 0:
                    break

        return [selected_map[name] for name in sorted(selected_map.keys())]


__all__ = [
    "ARGUMENT_ALIAS_GROUPS",
    "CoercionResult",
    "DEFAULT_PINNED_CORE_TOOLS",
    "DynamicToolRouter",
    "ParsedToolCall",
    "StreamingToolCallExtractor",
    "coerce_and_validate_arguments",
    "extract_universal_tool_calls",
    "repair_tool_call_json",
]
