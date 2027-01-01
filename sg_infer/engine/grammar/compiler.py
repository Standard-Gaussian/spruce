"""Tool-call grammar compiler (XML_ATEM + Hermes/Qwen JSON), lazy trigger mode, and parser.

Compiles OpenAI-format ``tools: list[dict]`` JSON schemas into native ``llguidance``
Lark / ``%json`` grammars for:
  1. ``xml_atem`` (Meta Muse Glimmer 1.5 / Spark):
     ``<atem:function_calls>`` / ``<atem:invoke name="...">`` / ``<atem:parameter name="...">``
  2. ``json`` (Hermes / Qwen):
     ``<tool_call>{"name": "...", "arguments": {...}}</tool_call>`` (or raw JSON when
     ``wrap_tags=False``).
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

import mlx.core as mx
from llguidance import LLMatcher, LLParserLimits, LLTokenizer

from sg_infer.config import resolve_local_model
from sg_infer.engine.grammar.jump_forward import JumpForwardController
from sg_infer.types import ToolCallResult

Dialect = Literal["xml_atem", "json"]

XML_ATEM_OPEN = "<atem:function_calls>"
XML_ATEM_CLOSE = "</atem:function_calls>"
JSON_TOOL_OPEN = "<tool_call>"
JSON_TOOL_CLOSE = "</tool_call>"

_REASONING_PAIRS: tuple[tuple[str, str], ...] = (
    ("<think>", "</think>"),
    ("<thought>", "</thought>"),
)

# Regexes matching Apple's mlx_lm/tool_parsers/muse_spark.py exactly (plus strict block matching).
_XML_BLOCK_RE = re.compile(
    r"<atem:function_calls>\s*(?P<body>.*?)\s*</atem:function_calls>",
    re.DOTALL,
)
_XML_INVOKE_RE = re.compile(
    r'<atem:invoke\b[^>]*?\bname="(?P<name>[^"]+)">'
    r"(?P<body>(?:<atem:parameter\b.*?</atem:parameter>|.)*?)"
    r"</atem:invoke>",
    re.DOTALL,
)
_XML_PARAM_RE = re.compile(
    r'<atem:parameter\b[^>]*?\bname="(?P<name>[^"]+)"[^>]*?>'
    r"(?P<value>.*?)</atem:parameter>",
    re.DOTALL,
)
_JSON_TAG_RE = re.compile(
    r"<tool_call>\s*(?P<body>.*?)\s*</tool_call>",
    re.DOTALL,
)
_REASONING_STRIP_RE = re.compile(
    r"<(?:think|thought)>.*?</(?:think|thought)>",
    re.DOTALL,
)

# Pattern preventing closing XML tags ("</") inside JSON-encoded XML_ATEM strings while
# still permitting '<' in normal text/code (e.g., "a < b", "x <= 5").
_NO_XML_CLOSE_PATTERN = r"^(?:[^<]|<[^/])*<?$"

# Cache LLTokenizer instances cleanly by (tokenizer_id, n_vocab, eos_tuple).
_TOKENIZER_CACHE: dict[tuple[str, int | None, tuple[int, ...] | None], LLTokenizer] = {}


@dataclass(frozen=True)
class NormalizedTool:
    """Canonical representation of an OpenAI tool definition."""

    name: str
    description: str
    parameters: dict[str, Any]
    required: tuple[str, ...]
    properties: dict[str, dict[str, Any]]
    defs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CompiledToolGrammar:
    """Compiled llguidance grammar artifact for a tool menu and dialect."""

    dialect: Dialect
    grammar_str: str
    lark_source: str
    tools: tuple[NormalizedTool, ...]
    open_tag: str
    close_tag: str
    wrap_tags: bool
    allow_parallel: bool
    include_open_tag: bool = True


def normalize_tools(tools: Sequence[dict[str, Any]]) -> list[NormalizedTool]:
    """Normalize OpenAI Chat Completions or flat tool dicts into ``NormalizedTool`` objects."""
    if not tools:
        raise ValueError("tools must be a non-empty sequence of tool definitions")

    normalized: list[NormalizedTool] = []
    seen_names: set[str] = set()

    for idx, raw in enumerate(tools):
        if not isinstance(raw, dict):
            raise ValueError(f"Tool at index {idx} must be a dict, got {type(raw).__name__}")

        fn = raw.get("function") if raw.get("type") == "function" or "function" in raw else raw
        if not isinstance(fn, dict):
            raise ValueError(f"Tool at index {idx} has invalid 'function' entry")

        name = fn.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Tool at index {idx} is missing a valid string 'name'")
        if name in seen_names:
            raise ValueError(f"Duplicate tool name {name!r}")
        seen_names.add(name)

        description = str(fn.get("description", ""))
        params_raw = fn.get("parameters") or fn.get("input_schema") or {
            "type": "object",
            "properties": {},
            "required": [],
        }
        if not isinstance(params_raw, dict):
            raise ValueError(f"Tool {name!r} parameters must be a JSON Schema dict")

        params = copy.deepcopy(params_raw)
        params.setdefault("type", "object")
        props = params.get("properties")
        if props is None:
            props = {}
            params["properties"] = props
        if not isinstance(props, dict):
            raise ValueError(f"Tool {name!r} parameters.properties must be a dict")

        req_raw = params.get("required", [])
        if not isinstance(req_raw, list):
            raise ValueError(f"Tool {name!r} parameters.required must be a list")
        required = tuple(str(r) for r in req_raw if str(r) in props)
        params["required"] = list(required)
        if "additionalProperties" not in params:
            params["additionalProperties"] = False

        defs: dict[str, Any] = {}
        for def_key in ("$defs", "definitions"):
            if isinstance(params.get(def_key), dict):
                defs[def_key] = copy.deepcopy(params[def_key])

        normalized.append(
            NormalizedTool(
                name=name,
                description=description,
                parameters=params,
                required=required,
                properties={str(k): copy.deepcopy(v) for k, v in props.items()},
                defs=defs,
            )
        )
    return normalized


def _patch_schema_for_xml_safety(node: Any) -> None:
    """Recursively prevent '</' inside unconstrained strings so XML tags never collide."""
    if not isinstance(node, dict):
        return
    t = node.get("type")
    is_string = t == "string" or (isinstance(t, list) and "string" in t)
    if (
        is_string
        and not any(k in node for k in ("pattern", "enum", "const", "format"))
        and int(node.get("maxLength", 0) or 0) <= 256
    ):
        node["pattern"] = _NO_XML_CLOSE_PATTERN

    props = node.get("properties")
    if isinstance(props, dict):
        for prop_schema in props.values():
            _patch_schema_for_xml_safety(prop_schema)

    items = node.get("items")
    if isinstance(items, dict):
        _patch_schema_for_xml_safety(items)
    elif isinstance(items, list):
        for item in items:
            _patch_schema_for_xml_safety(item)

    for comb in ("anyOf", "oneOf", "allOf"):
        subs = node.get(comb)
        if isinstance(subs, list):
            for sub in subs:
                _patch_schema_for_xml_safety(sub)

    add_props = node.get("additionalProperties")
    if isinstance(add_props, dict):
        _patch_schema_for_xml_safety(add_props)

    for def_key in ("$defs", "definitions"):
        defs = node.get(def_key)
        if isinstance(defs, dict):
            for sub in defs.values():
                _patch_schema_for_xml_safety(sub)


def _tag_lark_expr(tokenizer: LLTokenizer, tag: str) -> str:
    """Return bare special token syntax ``<tag>`` when single special token, else string literal."""
    toks = tokenizer.tokenize_str(tag, parse_special=True)
    if (
        len(toks) == 1
        and tokenizer.is_special_token(toks[0])
        and tag.startswith("<")
        and tag.endswith(">")
    ):
        return tag
    return json.dumps(tag)


def _resolve_eos_from_dir(model_dir: Path, tok_json_str: str) -> int | list[int] | None:
    cfg_path = model_dir / "tokenizer_config.json"
    if not cfg_path.exists():
        return None
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    eos = cfg.get("eos_token")
    if isinstance(eos, dict):
        eos = eos.get("content")
    if not isinstance(eos, str) or not eos:
        return None
    try:
        raw = json.loads(tok_json_str)
    except Exception:
        return None
    # Look up eos in added_tokens or model.vocab
    for added in raw.get("added_tokens", []):
        if isinstance(added, dict) and added.get("content") == eos and isinstance(added.get("id"), int):
            return int(added["id"])
    vocab = raw.get("model", {}).get("vocab", {})
    if isinstance(vocab, dict) and isinstance(vocab.get(eos), int):
        return int(vocab[eos])
    return None


def _normalize_eos_key(eos_token: int | Sequence[int] | None) -> tuple[int, ...] | None:
    if eos_token is None:
        return None
    if isinstance(eos_token, int):
        return (eos_token,)
    return tuple(int(x) for x in eos_token)


class ToolGrammarCompiler:
    """Compiles OpenAI tool schemas into LLGuidance grammars for XML_ATEM and Hermes JSON.

    Caches ``LLTokenizer`` construction by tokenizer ID so repeated grammar compilations
    run in milliseconds.
    """

    def __init__(
        self,
        tokenizer: Any,
        *,
        tokenizer_id: str | None = None,
        n_vocab: int | None = None,
        eos_token: int | list[int] | None = None,
        limits: LLParserLimits | None = None,
    ) -> None:
        self.ll_tokenizer = self.get_ll_tokenizer(
            tokenizer,
            tokenizer_id=tokenizer_id,
            n_vocab=n_vocab,
            eos_token=eos_token,
        )
        self.limits = limits

    @staticmethod
    def clear_tokenizer_cache() -> None:
        """Clear the global LLTokenizer cache."""
        _TOKENIZER_CACHE.clear()

    @classmethod
    def get_ll_tokenizer(
        cls,
        tokenizer: Any,
        *,
        tokenizer_id: str | None = None,
        n_vocab: int | None = None,
        eos_token: int | list[int] | None = None,
    ) -> LLTokenizer:
        """Build or retrieve a cached ``llguidance.LLTokenizer``.

        Supports:
          * An existing ``LLTokenizer`` instance.
          * ``transformers.PreTrainedTokenizerFast`` (or wrappers exposing ``.backend_tokenizer``
            or ``._tokenizer`` such as ``mlx_lm.tokenizer_utils.TokenizerWrapper``).
          * ``tokenizers.Tokenizer`` (Rust fast tokenizer).
          * ``str | Path`` pointing to a ``tokenizer.json`` file, a local model directory,
            or a cached model reference resolvable by ``resolve_local_model``.
        """
        if isinstance(tokenizer, LLTokenizer):
            return tokenizer

        eos_key = _normalize_eos_key(eos_token)

        # Unwrap mlx_lm TokenizerWrapper or similar containers if present.
        inner = tokenizer
        if not isinstance(inner, (str, Path)) and not hasattr(inner, "backend_tokenizer"):
            wrapped = getattr(inner, "_tokenizer", None)
            if wrapped is not None and hasattr(wrapped, "backend_tokenizer"):
                inner = wrapped

        # Determine cache key
        cache_id = tokenizer_id
        if cache_id is None:
            if isinstance(inner, (str, Path)):
                p = Path(inner).expanduser()
                resolved = resolve_local_model(str(inner)) if not p.exists() else p
                cache_id = str((resolved or p).resolve())
            elif hasattr(inner, "name_or_path") and getattr(inner, "name_or_path"):
                cache_id = f"hf:{inner.name_or_path}"
            else:
                cache_id = f"obj:{type(inner).__qualname__}:{id(inner)}"

        cache_key = (cache_id, n_vocab, eos_key)
        cached = _TOKENIZER_CACHE.get(cache_key)
        if cached is not None:
            return cached

        ll_tok = cls._build_ll_tokenizer_uncached(inner, n_vocab=n_vocab, eos_token=eos_token)
        _TOKENIZER_CACHE[cache_key] = ll_tok
        return ll_tok

    @staticmethod
    def _build_ll_tokenizer_uncached(
        tokenizer: Any,
        *,
        n_vocab: int | None = None,
        eos_token: int | list[int] | None = None,
    ) -> LLTokenizer:
        # Case 1: Path or string to tokenizer.json or model directory
        if isinstance(tokenizer, (str, Path)):
            p = Path(tokenizer).expanduser()
            if not p.exists():
                resolved = resolve_local_model(str(tokenizer))
                if resolved is not None:
                    p = resolved
            if p.is_dir():
                tok_file = p / "tokenizer.json"
                if not tok_file.exists():
                    matches = list(p.rglob("tokenizer.json"))
                    if not matches:
                        raise FileNotFoundError(f"No tokenizer.json found under {p}")
                    tok_file = matches[0]
                tok_str = tok_file.read_text(encoding="utf-8")
                resolved_eos = eos_token
                if resolved_eos is None:
                    resolved_eos = _resolve_eos_from_dir(tok_file.parent, tok_str)
                return LLTokenizer(tok_str, n_vocab=n_vocab, eos_token=resolved_eos)
            if p.is_file():
                tok_str = p.read_text(encoding="utf-8")
                resolved_eos = eos_token
                if resolved_eos is None:
                    resolved_eos = _resolve_eos_from_dir(p.parent, tok_str)
                return LLTokenizer(tok_str, n_vocab=n_vocab, eos_token=resolved_eos)
            # Fall back to letting llguidance resolve HF hub / built-in name
            return LLTokenizer(str(tokenizer), n_vocab=n_vocab, eos_token=eos_token)

        # Case 2: transformers.PreTrainedTokenizerFast (or duck-typed backend_tokenizer)
        if hasattr(tokenizer, "backend_tokenizer"):
            from llguidance import hf as llg_hf

            try:
                return llg_hf.from_tokenizer(tokenizer, n_vocab=n_vocab, eos_token=eos_token)
            except ValueError:
                backend = copy.copy(tokenizer.backend_tokenizer)
                backend.no_padding()
                backend.no_truncation()
                resolved_eos = eos_token if eos_token is not None else getattr(tokenizer, "eos_token_id", None)
                return LLTokenizer(backend.to_str(), n_vocab=n_vocab, eos_token=resolved_eos)

        # Case 3: Rust tokenizers.Tokenizer
        if hasattr(tokenizer, "to_str") and callable(tokenizer.to_str):
            tok_str = tokenizer.to_str()
            return LLTokenizer(tok_str, n_vocab=n_vocab, eos_token=eos_token)

        raise TypeError(
            f"Unsupported tokenizer type {type(tokenizer).__name__}. Expected LLTokenizer, "
            "PreTrainedTokenizerFast, tokenizers.Tokenizer, or path to tokenizer.json."
        )

    def compile(
        self,
        tools: Sequence[dict[str, Any]],
        *,
        dialect: Dialect = "json",
        allow_parallel: bool = True,
        wrap_tags: bool = True,
        compact_json: bool = True,
        include_open_tag: bool = True,
        xml_string_mode: Literal["json", "unquoted"] = "json",
        open_tag: str | None = None,
        close_tag: str | None = None,
    ) -> CompiledToolGrammar:
        """Compile OpenAI tool definitions for either ``xml_atem`` or ``json`` dialect."""
        if dialect == "xml_atem":
            return self.compile_xml_atem(
                tools,
                allow_parallel=allow_parallel,
                compact_json=compact_json,
                include_open_tag=include_open_tag,
                xml_string_mode=xml_string_mode,
                open_tag=open_tag or XML_ATEM_OPEN,
                close_tag=close_tag or XML_ATEM_CLOSE,
            )
        if dialect == "json":
            return self.compile_json(
                tools,
                allow_parallel=allow_parallel,
                wrap_tags=wrap_tags,
                compact_json=compact_json,
                include_open_tag=include_open_tag,
                open_tag=open_tag or JSON_TOOL_OPEN,
                close_tag=close_tag or JSON_TOOL_CLOSE,
            )
        raise ValueError(f"Unsupported tool dialect {dialect!r}; expected 'xml_atem' or 'json'")

    def compile_xml_atem(
        self,
        tools: Sequence[dict[str, Any]],
        *,
        allow_parallel: bool = True,
        compact_json: bool = True,
        include_open_tag: bool = True,
        xml_string_mode: Literal["json", "unquoted"] = "json",
        open_tag: str = XML_ATEM_OPEN,
        close_tag: str = XML_ATEM_CLOSE,
    ) -> CompiledToolGrammar:
        """Compile Meta Muse Glimmer 1.5 / Spark ``XML_ATEM`` grammar.

        Enforces:
        ```xml
        <atem:function_calls>
        <atem:invoke name="tool_name">
        <atem:parameter name="param_name">typed_value</atem:parameter>
        </atem:invoke>
        </atem:function_calls>
        ```
        with exact tool names, exact required/optional parameter names, JSON-schema
        parameter value typing, and single or parallel ``<atem:invoke>`` blocks.
        """
        norm_tools = normalize_tools(tools)
        open_expr = _tag_lark_expr(self.ll_tokenizer, open_tag)
        close_expr = _tag_lark_expr(self.ll_tokenizer, close_tag)

        invoke_quant = "invoke+" if allow_parallel else "invoke"
        lines: list[str] = []
        if include_open_tag:
            lines.append(f'start: {open_expr} "\\n" {invoke_quant} {close_expr}')
        else:
            lines.append(f'start: "\\n" {invoke_quant} {close_expr}')

        invoke_alts = [f"invoke_{i}" for i in range(len(norm_tools))]
        lines.append("invoke: " + " | ".join(invoke_alts))

        param_rules: list[str] = []
        for t_idx, tool in enumerate(norm_tools):
            escaped_tool = tool.name.replace('"', "&quot;")
            invoke_parts: list[str] = [json.dumps(f'<atem:invoke name="{escaped_tool}">\n')]

            req_set = set(tool.required)
            # Emit required parameters first in declared order, then optional parameters.
            ordered_params: list[tuple[str, bool]] = []
            for p_name in tool.properties:
                if p_name in req_set:
                    ordered_params.append((p_name, True))
            for p_name in tool.properties:
                if p_name not in req_set:
                    ordered_params.append((p_name, False))

            for p_idx, (p_name, is_required) in enumerate(ordered_params):
                rule_name = f"p_{t_idx}_{p_idx}"
                p_schema = copy.deepcopy(tool.properties[p_name])
                if tool.defs:
                    for dk, dv in tool.defs.items():
                        p_schema.setdefault(dk, copy.deepcopy(dv))

                escaped_param = p_name.replace('"', "&quot;")
                p_open = json.dumps(f'<atem:parameter name="{escaped_param}">')
                p_close = json.dumps("</atem:parameter>\n")

                if (
                    xml_string_mode == "unquoted"
                    and p_schema.get("type") == "string"
                    and "enum" in p_schema
                    and all(isinstance(v, str) for v in p_schema["enum"])
                ):
                    enum_alts = " | ".join(json.dumps(v) for v in p_schema["enum"])
                    param_rules.append(f"{rule_name}: {enum_alts}")
                elif (
                    xml_string_mode == "unquoted"
                    and p_schema.get("type") == "string"
                    and not any(k in p_schema for k in ("pattern", "const", "format"))
                ):
                    # Unquoted plain text string forbidding '</' so closing XML tag is safe.
                    param_rules.append(f"{rule_name}: /(?:[^<]|<[^\\/])+<?/")
                else:
                    _patch_schema_for_xml_safety(p_schema)
                    if compact_json:
                        p_schema["x-guidance"] = {"whitespace_flexible": False}
                    param_rules.append(f"{rule_name}: %json {json.dumps(p_schema)}")

                param_expr = f"{p_open} {rule_name} {p_close}"
                if is_required:
                    invoke_parts.append(param_expr)
                else:
                    invoke_parts.append(f"({param_expr})?")

            invoke_parts.append(json.dumps("</atem:invoke>\n"))
            lines.append(f"invoke_{t_idx}: " + " ".join(invoke_parts))

        lines.extend(param_rules)
        lark_src = "\n".join(lines) + "\n"
        grammar_str = LLMatcher.grammar_from_lark(lark_src)
        self._validate_or_raise(grammar_str, lark_src)

        return CompiledToolGrammar(
            dialect="xml_atem",
            grammar_str=grammar_str,
            lark_source=lark_src,
            tools=tuple(norm_tools),
            open_tag=open_tag,
            close_tag=close_tag,
            wrap_tags=True,
            allow_parallel=allow_parallel,
            include_open_tag=include_open_tag,
        )

    def compile_json(
        self,
        tools: Sequence[dict[str, Any]],
        *,
        allow_parallel: bool = True,
        wrap_tags: bool = True,
        compact_json: bool = True,
        include_open_tag: bool = True,
        open_tag: str = JSON_TOOL_OPEN,
        close_tag: str = JSON_TOOL_CLOSE,
    ) -> CompiledToolGrammar:
        """Compile Hermes / Qwen ``<tool_call>`` (or raw JSON) grammar via ``%json``.

        Enforces:
          * ``wrap_tags=True``: ``<tool_call>\\n{"name": ..., "arguments": {...}}\\n</tool_call>``
            (repeated when ``allow_parallel=True`` and ``include_open_tag=True``).
          * ``wrap_tags=False``: raw JSON call object (or object / non-empty array when
            ``allow_parallel=True``).
        """
        norm_tools = normalize_tools(tools)

        call_variants: list[dict[str, Any]] = []
        merged_defs: dict[str, dict[str, Any]] = {}
        for tool in norm_tools:
            args_schema = copy.deepcopy(tool.parameters)
            for dk in ("$defs", "definitions"):
                if dk in args_schema and isinstance(args_schema[dk], dict):
                    merged_defs.setdefault(dk, {}).update(args_schema.pop(dk))
            call_variants.append(
                {
                    "type": "object",
                    "properties": {
                        "name": {"const": tool.name},
                        "arguments": args_schema,
                    },
                    "required": ["name", "arguments"],
                    "additionalProperties": False,
                }
            )

        if len(call_variants) == 1:
            single_call_schema: dict[str, Any] = call_variants[0]
        else:
            single_call_schema = {"anyOf": call_variants}

        if merged_defs:
            for dk, dv in merged_defs.items():
                single_call_schema[dk] = dv

        if compact_json:
            single_call_schema["x-guidance"] = {"whitespace_flexible": False}

        if not wrap_tags:
            if allow_parallel:
                # Allow either a single call object or a non-empty JSON array of calls.
                inner_single = copy.deepcopy(single_call_schema)
                inner_single.pop("x-guidance", None)
                root_defs = {}
                for dk in ("$defs", "definitions"):
                    if dk in inner_single:
                        root_defs[dk] = inner_single.pop(dk)
                root_schema: dict[str, Any] = {
                    "anyOf": [
                        inner_single,
                        {"type": "array", "items": copy.deepcopy(inner_single), "minItems": 1},
                    ]
                }
                for dk, dv in root_defs.items():
                    root_schema[dk] = dv
                if compact_json:
                    root_schema["x-guidance"] = {"whitespace_flexible": False}
            else:
                root_schema = single_call_schema

            lark_src = f"start: %json {json.dumps(root_schema)}\n"
            grammar_str = LLMatcher.grammar_from_lark(lark_src)
            self._validate_or_raise(grammar_str, lark_src)
            return CompiledToolGrammar(
                dialect="json",
                grammar_str=grammar_str,
                lark_source=lark_src,
                tools=tuple(norm_tools),
                open_tag="",
                close_tag="",
                wrap_tags=False,
                allow_parallel=allow_parallel,
                include_open_tag=False,
            )

        open_expr = _tag_lark_expr(self.ll_tokenizer, open_tag)
        close_expr = _tag_lark_expr(self.ll_tokenizer, close_tag)

        if include_open_tag:
            if allow_parallel:
                start_line = 'start: tool_call ("\\n" tool_call)*'
            else:
                start_line = "start: tool_call"
            lark_src = (
                f"{start_line}\n"
                f'tool_call: {open_expr} "\\n" call_body "\\n" {close_expr}\n'
                f"call_body: %json {json.dumps(single_call_schema)}\n"
            )
        else:
            # Body-only grammar used by LazyToolGrammarController right after <tool_call>.
            lark_src = (
                f'start: "\\n" call_body "\\n" {close_expr}\n'
                f"call_body: %json {json.dumps(single_call_schema)}\n"
            )

        grammar_str = LLMatcher.grammar_from_lark(lark_src)
        self._validate_or_raise(grammar_str, lark_src)

        return CompiledToolGrammar(
            dialect="json",
            grammar_str=grammar_str,
            lark_source=lark_src,
            tools=tuple(norm_tools),
            open_tag=open_tag,
            close_tag=close_tag,
            wrap_tags=True,
            allow_parallel=allow_parallel,
            include_open_tag=include_open_tag,
        )

    def _validate_or_raise(self, grammar_str: str, lark_src: str) -> None:
        is_err, msgs = LLMatcher.validate_grammar_with_warnings(
            grammar_str,
            self.ll_tokenizer,
            limits=self.limits,
        )
        if is_err:
            detail = "; ".join(msgs)
            raise ValueError(f"Invalid compiled LLGuidance grammar: {detail}\n--- Lark ---\n{lark_src}")

    def create_matcher(self, compiled: CompiledToolGrammar, *, log_level: int = 0) -> LLMatcher:
        """Instantiate an ``LLMatcher`` for a compiled grammar."""
        matcher = LLMatcher(
            self.ll_tokenizer,
            compiled.grammar_str,
            log_level=log_level,
            limits=self.limits,
        )
        if matcher.is_error():
            raise ValueError(f"Failed to initialize LLMatcher: {matcher.get_error()}")
        return matcher

    def create_controller(
        self,
        tools: Sequence[dict[str, Any]],
        *,
        dialect: Dialect = "json",
        allow_parallel: bool = True,
        wrap_tags: bool = True,
        compact_json: bool = True,
        xml_string_mode: Literal["json", "unquoted"] = "json",
        log_level: int = 0,
    ) -> JumpForwardController:
        """Compile tools and return a ready-to-use ``JumpForwardController``."""
        compiled = self.compile(
            tools,
            dialect=dialect,
            allow_parallel=allow_parallel,
            wrap_tags=wrap_tags,
            compact_json=compact_json,
            include_open_tag=True,
            xml_string_mode=xml_string_mode,
        )
        matcher = self.create_matcher(compiled, log_level=log_level)
        return JumpForwardController(matcher, self.ll_tokenizer)

    def create_lazy_controller(
        self,
        tools: Sequence[dict[str, Any]],
        *,
        dialect: Dialect = "json",
        allow_parallel: bool = True,
        compact_json: bool = True,
        xml_string_mode: Literal["json", "unquoted"] = "json",
        ignore_triggers_in_reasoning: bool = True,
        log_level: int = 0,
    ) -> LazyToolGrammarController:
        """Compile tools into a zero-overhead-until-triggered ``LazyToolGrammarController``."""
        body_grammar = self.compile(
            tools,
            dialect=dialect,
            allow_parallel=allow_parallel,
            wrap_tags=True,
            compact_json=compact_json,
            include_open_tag=False,
            xml_string_mode=xml_string_mode,
        )
        matcher = self.create_matcher(body_grammar, log_level=log_level)
        inner = JumpForwardController(matcher, self.ll_tokenizer)
        return LazyToolGrammarController(
            controller=inner,
            compiled=body_grammar,
            ignore_triggers_in_reasoning=ignore_triggers_in_reasoning,
        )


@dataclass
class _LazyStepSnapshot:
    was_active: bool
    prev_in_reasoning: bool
    prev_reasoning_close: str | None
    prev_buffer: str
    matcher_tokens_consumed: int
    activated_on_step: bool
    deactivated_on_step: bool
    prev_matcher_snapshot: LLMatcher | None = None


class LazyToolGrammarController:
    """Zero-mask-cost lazy trigger controller for reasoning + tool-calling generations.

    Leaves free-form prose and ``<think>...</think>`` / ``<thought>...</thought>``
    reasoning 100% unconstrained (0 mask calls, 0 ms overhead). The instant the opening
    tool delimiter (``<atem:function_calls>`` or ``<tool_call>``) is emitted outside
    reasoning, immediately activates the compiled ``LLMatcher`` + ``JumpForwardController``
    until the closing delimiter (``</atem:function_calls>`` or ``</tool_call>``) finishes,
    then deactivates and returns to unconstrained mode (supporting multiple tool blocks
    and full speculative ``rollback(n)`` across trigger boundaries!).
    """

    def __init__(
        self,
        controller: JumpForwardController,
        compiled: CompiledToolGrammar,
        *,
        ignore_triggers_in_reasoning: bool = True,
    ) -> None:
        if not compiled.open_tag or not compiled.close_tag:
            raise ValueError("LazyToolGrammarController requires tagged dialect (open_tag/close_tag)")
        self._controller = controller
        self.compiled = compiled
        self.tokenizer = controller.tokenizer
        self.open_tag = compiled.open_tag
        self.close_tag = compiled.close_tag
        self.ignore_triggers_in_reasoning = ignore_triggers_in_reasoning

        self._max_buf_len = max(len(self.open_tag), 32) + 64
        self._active: bool = False
        self._in_reasoning: bool = False
        self._reasoning_close: str | None = None
        self._buffer: str = ""
        self._history: list[_LazyStepSnapshot] = []

        # Telemetry
        self.unconstrained_tokens: int = 0
        self.reasoning_tokens: int = 0
        self.constrained_tokens: int = 0
        self.activations: int = 0
        self.deactivations: int = 0

    @property
    def is_active(self) -> bool:
        return self._active

    @property
    def in_reasoning(self) -> bool:
        return self._in_reasoning

    @property
    def inner_controller(self) -> JumpForwardController:
        return self._controller

    @property
    def mask_calls(self) -> int:
        return self._controller.mask_calls

    @property
    def total_mask_ms(self) -> float:
        return self._controller.total_mask_ms

    @property
    def jump_forward_tokens_saved(self) -> int:
        return self._controller.jump_forward_tokens_saved

    @property
    def jump_events(self) -> int:
        return self._controller.jump_events

    def compute_mask_mlx(
        self,
        vocab_size: int | None = None,
        *,
        dtype: mx.Dtype = mx.float32,
    ) -> mx.array | None:
        """Return MLX logit mask when active, or ``None`` (zero cost!) when unconstrained."""
        if not self._active:
            return None
        return self._controller.compute_mask_mlx(vocab_size=vocab_size, dtype=dtype)

    def apply_mask(self, logits: mx.array) -> mx.array:
        """Apply grammar mask only when active; pass through untouched with 0 cost otherwise."""
        if not self._active:
            return logits
        return self._controller.apply_mask(logits)

    def get_forced_jump_tokens(self, *, consume: bool = True) -> list[int]:
        """Emit deterministic fast-forward tokens when active; returns ``[]`` when inactive."""
        if not self._active:
            return []
        if not consume:
            return self._controller.get_forced_jump_tokens(consume=False)

        prev_buf = self._buffer
        prev_in_r = self._in_reasoning
        prev_r_close = self._reasoning_close

        ff = self._controller.get_forced_jump_tokens(consume=True)
        if not ff:
            return []

        self.constrained_tokens += len(ff)
        deactivated = False
        prev_snapshot: LLMatcher | None = None
        if self._controller.is_accepting and self._controller.is_stopped and not self._controller.is_error:
            prev_snapshot = self._controller.matcher.deep_copy()
            self._controller.reset()
            self._active = False
            self._buffer = ""
            self.deactivations += 1
            deactivated = True

        # Record one history entry per emitted FF token so rollback(n) is exact at token granularity.
        for idx in range(len(ff)):
            is_last = idx == len(ff) - 1
            self._history.append(
                _LazyStepSnapshot(
                    was_active=True,
                    prev_in_reasoning=prev_in_r,
                    prev_reasoning_close=prev_r_close,
                    prev_buffer=prev_buf if idx == 0 else "",
                    matcher_tokens_consumed=1,
                    activated_on_step=False,
                    deactivated_on_step=deactivated and is_last,
                    prev_matcher_snapshot=prev_snapshot if (deactivated and is_last) else None,
                )
            )
        return ff

    def consume_token(self, token_id: int) -> bool:
        """Advance lazy state machine by one token, activating/deactivating on tag boundaries."""
        prev_active = self._active
        prev_in_r = self._in_reasoning
        prev_r_close = self._reasoning_close
        prev_buf = self._buffer

        if self._active:
            ok = self._controller.consume_token(token_id)
            if not ok:
                return False
            self.constrained_tokens += 1
            deactivated = False
            prev_snapshot: LLMatcher | None = None
            if (
                self._controller.is_accepting
                and self._controller.is_stopped
                and not self._controller.is_error
            ):
                prev_snapshot = self._controller.matcher.deep_copy()
                self._controller.reset()
                self._active = False
                self._buffer = ""
                self.deactivations += 1
                deactivated = True

            self._history.append(
                _LazyStepSnapshot(
                    was_active=True,
                    prev_in_reasoning=prev_in_r,
                    prev_reasoning_close=prev_r_close,
                    prev_buffer=prev_buf,
                    matcher_tokens_consumed=1,
                    activated_on_step=False,
                    deactivated_on_step=deactivated,
                    prev_matcher_snapshot=prev_snapshot,
                )
            )
            return True

        # Unconstrained mode (zero mask calls)
        self.unconstrained_tokens += 1
        piece = self.tokenizer.decode_str([int(token_id)])
        self._buffer = (self._buffer + piece)[-self._max_buf_len :]

        # Track <think>...</think> / <thought>...</thought> reasoning blocks.
        if self._in_reasoning:
            self.reasoning_tokens += 1
            if self._reasoning_close and self._reasoning_close in self._buffer:
                close_pos = self._buffer.rfind(self._reasoning_close)
                self._buffer = self._buffer[close_pos + len(self._reasoning_close) :]
                self._in_reasoning = False
                self._reasoning_close = None
        else:
            for open_r, close_r in _REASONING_PAIRS:
                if open_r in self._buffer:
                    open_pos = self._buffer.rfind(open_r)
                    after_open = self._buffer[open_pos + len(open_r) :]
                    if close_r in after_open:
                        close_pos = after_open.rfind(close_r)
                        self._buffer = after_open[close_pos + len(close_r) :]
                    else:
                        self._in_reasoning = True
                        self._reasoning_close = close_r
                        self._buffer = after_open
                        self.reasoning_tokens += 1
                    break

        activated = False
        extra_consumed = 0
        if not (self.ignore_triggers_in_reasoning and self._in_reasoning):
            trig_pos = self._buffer.find(self.open_tag)
            if trig_pos != -1:
                trailing = self._buffer[trig_pos + len(self.open_tag) :]
                self._controller.reset()
                self._active = True
                self.activations += 1
                activated = True
                self._buffer = ""
                if trailing:
                    trailing_toks = self.tokenizer.tokenize_str(trailing, parse_special=True)
                    if trailing_toks:
                        n_ok = self._controller.matcher.try_consume_tokens(trailing_toks)
                        extra_consumed = int(n_ok)
                        self._controller._consumed_tokens += extra_consumed

        self._history.append(
            _LazyStepSnapshot(
                was_active=prev_active,
                prev_in_reasoning=prev_in_r,
                prev_reasoning_close=prev_r_close,
                prev_buffer=prev_buf,
                matcher_tokens_consumed=extra_consumed,
                activated_on_step=activated,
                deactivated_on_step=False,
                prev_matcher_snapshot=None,
            )
        )
        return True

    def consume_tokens(self, token_ids: Sequence[int]) -> bool:
        """Advance lazy state machine by a sequence of tokens."""
        for tok in token_ids:
            if not self.consume_token(int(tok)):
                return False
        return True

    def rollback(self, n_tokens: int) -> bool:
        """Roll back ``n_tokens`` steps, including across activation/deactivation boundaries."""
        if n_tokens < 0:
            raise ValueError(f"n_tokens must be >= 0, got {n_tokens}")
        if n_tokens == 0:
            return True
        if n_tokens > len(self._history):
            return False

        for _ in range(n_tokens):
            snap = self._history.pop()
            if snap.deactivated_on_step and snap.prev_matcher_snapshot is not None:
                self._controller.matcher = snap.prev_matcher_snapshot
                self._active = True
                self.deactivations = max(0, self.deactivations - 1)
            if snap.matcher_tokens_consumed > 0:
                if not self._controller.rollback(snap.matcher_tokens_consumed):
                    return False
            if snap.activated_on_step:
                self._controller.reset()
                self._active = False
                self.activations = max(0, self.activations - 1)
            self._active = snap.was_active
            self._in_reasoning = snap.prev_in_reasoning
            self._reasoning_close = snap.prev_reasoning_close
            self._buffer = snap.prev_buffer
        return True

    def reset(self) -> None:
        """Reset both lazy trigger state and inner matcher."""
        self._controller.reset()
        self._active = False
        self._in_reasoning = False
        self._reasoning_close = None
        self._buffer = ""
        self._history.clear()


# ---------------------------------------------------------------------------
# Strict + Dual-Dialect Tool Call Parser (XML_ATEM & Hermes/Qwen JSON)
# ---------------------------------------------------------------------------


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError(f"Duplicate JSON key: {k!r}")
        obj[k] = v
    return obj


def _strict_json_loads(raw: str) -> Any:
    return json.loads(raw, object_pairs_hook=_reject_duplicate_keys)


def _strip_single_code_fence(text: str) -> str:
    """Remove at most one outer Markdown code fence (01-calls one-fence rule)."""
    stripped = text.strip()
    lines = stripped.splitlines()
    if len(lines) < 3:
        return stripped
    first = lines[0].strip()
    last = lines[-1].strip()
    if not (first.startswith("```") and last == "```"):
        return stripped
    lang = first[3:].strip().lower()
    if lang not in ("", "json", "xml"):
        return stripped
    body = "\n".join(lines[1:-1])
    if "```" in body:
        return stripped
    return body.strip()


def _parse_xml_param_value(raw: str) -> Any:
    """Parse XML_ATEM parameter body matching Apple's muse_spark.py semantics."""
    try:
        return _strict_json_loads(raw)
    except ValueError:
        return raw.strip()


def _parse_xml_atem(text: str, *, strict: bool = True) -> list[ToolCallResult]:
    blocks = list(_XML_BLOCK_RE.finditer(text))
    if not blocks:
        if strict:
            return []
        # Fallback: bare <atem:invoke> without outer wrapper
        blocks_text = [text]
    else:
        if strict:
            # Verify no unclosed/stray <atem:function_calls> tags outside matched blocks
            remainder = _XML_BLOCK_RE.sub("", text)
            if "<atem:function_calls>" in remainder or "</atem:function_calls>" in remainder:
                return []
        blocks_text = [m.group("body") for m in blocks]

    results: list[ToolCallResult] = []
    call_idx = 0
    for block_body in blocks_text:
        invokes = list(_XML_INVOKE_RE.finditer(block_body))
        if not invokes:
            return []
        if strict:
            leftover = _XML_INVOKE_RE.sub("", block_body).strip()
            if leftover:
                return []

        for inv in invokes:
            tool_name = inv.group("name").strip()
            if not tool_name:
                return []
            body = inv.group("body")
            params = list(_XML_PARAM_RE.finditer(body))
            if strict:
                param_leftover = _XML_PARAM_RE.sub("", body).strip()
                if param_leftover:
                    return []

            args: dict[str, Any] = {}
            for pm in params:
                pname = pm.group("name")
                if strict and pname in args:
                    return []
                args[pname] = _parse_xml_param_value(pm.group("value"))

            results.append(
                ToolCallResult(
                    id=f"call_{call_idx}",
                    name=tool_name,
                    arguments=args,
                    raw_text=inv.group(0),
                    dialect="xml_atem",
                )
            )
            call_idx += 1

    return results


def _extract_json_call_object(obj: Any, raw_text: str, call_idx: int, *, strict: bool) -> ToolCallResult | None:
    if not isinstance(obj, dict):
        return None
    if strict and set(obj.keys()) != {"name", "arguments"}:
        return None
    name = obj.get("name")
    arguments = obj.get("arguments")
    if not isinstance(name, str) or not name.strip():
        return None
    if isinstance(arguments, str) and not strict:
        try:
            arguments = _strict_json_loads(arguments)
        except ValueError:
            return None
    if not isinstance(arguments, dict):
        return None
    return ToolCallResult(
        id=f"call_{call_idx}",
        name=name,
        arguments=arguments,
        raw_text=raw_text,
        dialect="json",
    )


def _parse_json_dialect(
    text: str,
    *,
    strict: bool = True,
    allow_code_fence: bool = False,
) -> list[ToolCallResult]:
    working = text.strip()
    if not working:
        return []

    tag_matches = list(_JSON_TAG_RE.finditer(working))
    if tag_matches:
        if strict:
            remainder = _JSON_TAG_RE.sub("", working)
            if "<tool_call>" in remainder or "</tool_call>" in remainder:
                return []
        results: list[ToolCallResult] = []
        call_idx = 0
        for m in tag_matches:
            payload = m.group("body").strip()
            if allow_code_fence:
                payload = _strip_single_code_fence(payload)
            try:
                parsed = _strict_json_loads(payload)
            except ValueError:
                return []
            if isinstance(parsed, list):
                for item in parsed:
                    res = _extract_json_call_object(item, m.group(0), call_idx, strict=strict)
                    if res is None:
                        return []
                    results.append(res)
                    call_idx += 1
            else:
                res = _extract_json_call_object(parsed, m.group(0), call_idx, strict=strict)
                if res is None:
                    return []
                results.append(res)
                call_idx += 1
        return results

    # No <tool_call> tags: parse raw JSON object or array
    if "<tool_call>" in working or "</tool_call>" in working:
        return []
    if allow_code_fence:
        working = _strip_single_code_fence(working)
    try:
        parsed = _strict_json_loads(working)
    except ValueError:
        return []

    if isinstance(parsed, list):
        if not parsed:
            return []
        results = []
        for idx, item in enumerate(parsed):
            res = _extract_json_call_object(item, working, idx, strict=strict)
            if res is None:
                return []
            results.append(res)
        return results

    res = _extract_json_call_object(parsed, working, 0, strict=strict)
    return [res] if res is not None else []


def parse_tool_calls(
    text: str,
    dialect: Literal["auto", "xml_atem", "json"] = "auto",
    *,
    allow_code_fence: bool = False,
    strip_reasoning: bool = True,
    strict: bool = True,
) -> list[ToolCallResult]:
    """Parse tool calls from either ``xml_atem`` or Hermes/Qwen ``json`` outputs.

    Args:
        text: Model output string (may contain ``<think>...</think>`` prefix).
        dialect: ``"xml_atem"``, ``"json"``, or ``"auto"`` (detects XML_ATEM tags first).
        allow_code_fence: If True, strips one complete outer Markdown code fence (matching
            the one-fence consumer from ``research-results/papers-v1/01-calls``).
        strip_reasoning: If True, removes ``<think>...</think>`` and ``<thought>...</thought>``
            segments before parsing so mentions inside reasoning are ignored.
        strict: If True, rejects duplicate keys, stray XML/tag fragments, and extra outer keys.
    """
    if not isinstance(text, str) or not text.strip():
        return []

    cleaned = _REASONING_STRIP_RE.sub("", text).strip() if strip_reasoning else text.strip()
    if not cleaned:
        return []

    resolved_dialect = dialect
    if resolved_dialect == "auto":
        if "<atem:function_calls>" in cleaned or "<atem:invoke" in cleaned:
            resolved_dialect = "xml_atem"
        else:
            resolved_dialect = "json"

    if resolved_dialect == "xml_atem":
        return _parse_xml_atem(cleaned, strict=strict)
    if resolved_dialect == "json":
        return _parse_json_dialect(cleaned, strict=strict, allow_code_fence=allow_code_fence)
    raise ValueError(f"Unsupported dialect {dialect!r}; expected 'auto', 'xml_atem', or 'json'")
