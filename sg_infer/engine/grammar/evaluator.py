"""Dual-metric tool-call evaluator and 50-case multi-tool benchmark suite.

Explicitly implements the evaluation discipline from ``research-results/papers-v1/01-calls``:
strictly separates structural parser validity, schema conformance, and semantic exact match
so grammar enforcement can never disguise silent semantic degradation (e.g., wrong values
under conforming tools, fields, and types).
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from sg_infer.engine.grammar.compiler import (
    Dialect,
    NormalizedTool,
    ToolGrammarCompiler,
    normalize_tools,
    parse_tool_calls,
)
from sg_infer.types import ToolCallResult

# ---------------------------------------------------------------------------
# Strict JSON Schema Validator (zero external dependencies; bool != int)
# ---------------------------------------------------------------------------


def _resolve_ref(ref: str, root_schema: dict[str, Any]) -> dict[str, Any] | None:
    if not ref.startswith("#/"):
        return None
    parts = ref[2:].split("/")
    cur: Any = root_schema
    for part in parts:
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur if isinstance(cur, dict) else None


def _strict_equals(a: Any, b: Any) -> bool:
    """Typed value equality per 01-calls Section 3.3 (booleans distinct from integers)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if not (math.isfinite(a) and math.isfinite(b)):
            return False
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-9)
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(_strict_equals(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        if a.keys() != b.keys():
            return False
        return all(_strict_equals(a[k], b[k]) for k in a)
    return bool(a == b)


def _matches_type(value: Any, expected_type: str) -> bool:
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        )
    if expected_type == "null":
        return value is None
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "object":
        return isinstance(value, dict)
    return True


def validate_json_schema_value(
    value: Any,
    schema: dict[str, Any],
    *,
    root_schema: dict[str, Any] | None = None,
    path: str = "$",
) -> list[str]:
    """Validate ``value`` against a JSON Schema subset, returning a list of error strings."""
    root = schema if root_schema is None else root_schema
    errors: list[str] = []

    if "$ref" in schema:
        target = _resolve_ref(str(schema["$ref"]), root)
        if target is None:
            return [f"{path}: unresolved $ref {schema['$ref']!r}"]
        return validate_json_schema_value(value, target, root_schema=root, path=path)

    if "const" in schema and not _strict_equals(value, schema["const"]):
        errors.append(f"{path}: expected const {schema['const']!r}, got {value!r}")

    if "enum" in schema:
        if not any(_strict_equals(value, opt) for opt in schema["enum"]):
            errors.append(f"{path}: value {value!r} not in enum {schema['enum']!r}")

    if "anyOf" in schema:
        if not any(
            not validate_json_schema_value(value, sub, root_schema=root, path=path)
            for sub in schema["anyOf"]
        ):
            errors.append(f"{path}: value {value!r} failed all anyOf branches")

    if "oneOf" in schema:
        matches = sum(
            1
            for sub in schema["oneOf"]
            if not validate_json_schema_value(value, sub, root_schema=root, path=path)
        )
        if matches != 1:
            errors.append(f"{path}: value matched {matches} oneOf branches (expected 1)")

    if "allOf" in schema:
        for sub in schema["allOf"]:
            errors.extend(validate_json_schema_value(value, sub, root_schema=root, path=path))

    schema_type = schema.get("type")
    if schema_type is not None:
        if isinstance(schema_type, list):
            if not any(_matches_type(value, t) for t in schema_type):
                errors.append(f"{path}: expected one of types {schema_type}, got {type(value).__name__}")
                return errors
        elif isinstance(schema_type, str):
            if not _matches_type(value, schema_type):
                errors.append(f"{path}: expected type {schema_type}, got {type(value).__name__}")
                return errors

    # String constraints
    if isinstance(value, str):
        if "minLength" in schema and len(value) < int(schema["minLength"]):
            errors.append(f"{path}: string length {len(value)} < minLength {schema['minLength']}")
        if "maxLength" in schema and len(value) > int(schema["maxLength"]):
            errors.append(f"{path}: string length {len(value)} > maxLength {schema['maxLength']}")
        if "pattern" in schema and re.search(str(schema["pattern"]), value) is None:
            errors.append(f"{path}: string {value!r} does not match pattern {schema['pattern']!r}")

    # Numeric constraints (strictly excluding booleans)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        fval = float(value)
        if "minimum" in schema and fval < float(schema["minimum"]):
            errors.append(f"{path}: {value} < minimum {schema['minimum']}")
        if "maximum" in schema and fval > float(schema["maximum"]):
            errors.append(f"{path}: {value} > maximum {schema['maximum']}")
        if "exclusiveMinimum" in schema and fval <= float(schema["exclusiveMinimum"]):
            errors.append(f"{path}: {value} <= exclusiveMinimum {schema['exclusiveMinimum']}")
        if "exclusiveMaximum" in schema and fval >= float(schema["exclusiveMaximum"]):
            errors.append(f"{path}: {value} >= exclusiveMaximum {schema['exclusiveMaximum']}")
        if "multipleOf" in schema:
            step = float(schema["multipleOf"])
            if step > 0:
                rem = abs(fval / step - round(fval / step))
                if rem > 1e-6:
                    errors.append(f"{path}: {value} is not a multiple of {step}")

    # Array constraints
    if isinstance(value, list):
        if "minItems" in schema and len(value) < int(schema["minItems"]):
            errors.append(f"{path}: array length {len(value)} < minItems {schema['minItems']}")
        if "maxItems" in schema and len(value) > int(schema["maxItems"]):
            errors.append(f"{path}: array length {len(value)} > maxItems {schema['maxItems']}")
        if schema.get("uniqueItems"):
            for i in range(len(value)):
                for j in range(i + 1, len(value)):
                    if _strict_equals(value[i], value[j]):
                        errors.append(f"{path}: duplicate array items at indices {i} and {j}")
                        break
        items_schema = schema.get("items")
        if isinstance(items_schema, dict):
            for idx, item in enumerate(value):
                errors.extend(
                    validate_json_schema_value(
                        item, items_schema, root_schema=root, path=f"{path}[{idx}]"
                    )
                )

    # Object constraints
    if isinstance(value, dict):
        props = schema.get("properties", {})
        for req_key in schema.get("required", []):
            if req_key not in value:
                errors.append(f"{path}: missing required parameter {req_key!r}")
        if "minProperties" in schema and len(value) < int(schema["minProperties"]):
            errors.append(f"{path}: property count {len(value)} < minProperties {schema['minProperties']}")
        if "maxProperties" in schema and len(value) > int(schema["maxProperties"]):
            errors.append(f"{path}: property count {len(value)} > maxProperties {schema['maxProperties']}")

        add_props = schema.get("additionalProperties", True)
        for k, v in value.items():
            if k in props:
                errors.extend(
                    validate_json_schema_value(
                        v, props[k], root_schema=root, path=f"{path}.{k}"
                    )
                )
            elif add_props is False:
                errors.append(f"{path}: unexpected extra parameter {k!r}")
            elif isinstance(add_props, dict):
                errors.extend(
                    validate_json_schema_value(
                        v, add_props, root_schema=root, path=f"{path}.{k}"
                    )
                )

    return errors


def validate_tool_call_schema(
    call: ToolCallResult,
    tools: Sequence[dict[str, Any]] | Sequence[NormalizedTool],
) -> tuple[bool, list[str]]:
    """Validate a parsed ``ToolCallResult`` against the menu of tool JSON schemas."""
    if not tools:
        return False, ["No tools defined in menu"]
    norm = (
        list(tools)
        if isinstance(tools[0], NormalizedTool)
        else normalize_tools(tools)  # type: ignore[arg-type]
    )
    by_name = {t.name: t for t in norm}
    tool = by_name.get(call.name)
    if tool is None:
        return False, [f"Unknown tool name {call.name!r}; allowed={sorted(by_name)}"]
    errs = validate_json_schema_value(
        call.arguments,
        tool.parameters,
        root_schema=tool.parameters,
        path=f"{call.name}.arguments",
    )
    return (len(errs) == 0), errs


# ---------------------------------------------------------------------------
# Dual-Metric Evaluation Dataclasses & Evaluator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BenchmarkCase:
    """Single multi-tool evaluation case with ground-truth expected call(s)."""

    case_id: str
    category: str
    dialect: Dialect
    prompt: str
    tools: list[dict[str, Any]]
    expected_calls: list[dict[str, Any]]
    allow_parallel: bool = False
    wrap_tags: bool = True


@dataclass
class CaseEvalResult:
    """Per-case dual-metric result separating syntax, schema, semantics, and jump-forward."""

    case_id: str
    dialect: str
    category: str
    parse_valid: bool
    schema_valid: bool
    semantic_exact_match: bool
    failure_category: str
    total_tokens: int = 0
    jump_forward_tokens: int = 0
    parsed_calls: list[ToolCallResult] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def jump_forward_fraction(self) -> float:
        if self.total_tokens <= 0:
            return 0.0
        return self.jump_forward_tokens / self.total_tokens


@dataclass
class EvalSummary:
    """Aggregate dual-metric summary (strictly separating parse, schema, and semantics)."""

    total_cases: int
    parse_valid_rate: float
    schema_valid_rate: float
    semantic_exact_match_rate: float
    jump_forward_fraction: float
    mean_case_jump_forward_fraction: float
    total_tokens: int
    total_jump_forward_tokens: int
    failure_breakdown: dict[str, int]
    by_dialect: dict[str, dict[str, float]]
    by_category: dict[str, dict[str, float]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_cases": self.total_cases,
            "parse_valid_rate": round(self.parse_valid_rate, 4),
            "schema_valid_rate": round(self.schema_valid_rate, 4),
            "semantic_exact_match_rate": round(self.semantic_exact_match_rate, 4),
            "jump_forward_fraction": round(self.jump_forward_fraction, 4),
            "mean_case_jump_forward_fraction": round(self.mean_case_jump_forward_fraction, 4),
            "total_tokens": self.total_tokens,
            "total_jump_forward_tokens": self.total_jump_forward_tokens,
            "failure_breakdown": dict(self.failure_breakdown),
            "by_dialect": self.by_dialect,
            "by_category": self.by_category,
        }


class DualMetricToolEvaluator:
    """Evaluates tool calls across 4 orthogonal axes: parse, schema, semantic EM, jump-forward."""

    @staticmethod
    def format_ground_truth(case: BenchmarkCase) -> str:
        """Render canonical tool-call text for a benchmark case's ground-truth calls."""
        if case.dialect == "xml_atem":
            lines = ["<atem:function_calls>"]
            norm = {t.name: t for t in normalize_tools(case.tools)}
            for call in case.expected_calls:
                name = call["name"]
                args = call["arguments"]
                tool = norm.get(name)
                lines.append(f'<atem:invoke name="{name}">')
                if tool is not None:
                    req_set = set(tool.required)
                    ordered = [k for k in tool.properties if k in req_set] + [
                        k for k in tool.properties if k not in req_set
                    ]
                    keys = [k for k in ordered if k in args] + [k for k in args if k not in ordered]
                else:
                    keys = list(args.keys())
                for k in keys:
                    val_str = json.dumps(args[k], separators=(",", ":"))
                    lines.append(f'<atem:parameter name="{k}">{val_str}</atem:parameter>')
                lines.append("</atem:invoke>")
            lines.append("</atem:function_calls>")
            return "\n".join(lines)

        # Hermes / Qwen JSON dialect
        if not case.wrap_tags:
            if len(case.expected_calls) == 1:
                return json.dumps(case.expected_calls[0], separators=(",", ":"))
            return json.dumps(case.expected_calls, separators=(",", ":"))

        blocks = []
        for call in case.expected_calls:
            body = json.dumps(call, separators=(",", ":"))
            blocks.append(f"<tool_call>\n{body}\n</tool_call>")
        return "\n".join(blocks)

    @staticmethod
    def _classify_failure(
        parsed_calls: list[ToolCallResult],
        schema_valid: bool,
        expected_calls: list[dict[str, Any]],
    ) -> tuple[bool, str]:
        if not parsed_calls:
            return False, "parse_error"

        if len(parsed_calls) != len(expected_calls):
            return False, "wrong_tool"

        for pred, gold in zip(parsed_calls, expected_calls):
            if pred.name != gold["name"]:
                return False, "wrong_tool"

        if not schema_valid:
            return False, "schema_error"

        # Same tools and schema-valid: check field sets vs values (01-calls Figure 2 taxonomy!).
        fields_match = True
        values_match = True
        for pred, gold in zip(parsed_calls, expected_calls):
            gold_args = gold["arguments"]
            if set(pred.arguments.keys()) != set(gold_args.keys()):
                fields_match = False
                values_match = False
                break
            if not _strict_equals(pred.arguments, gold_args):
                values_match = False

        if values_match:
            return True, "exact_match"
        if not fields_match:
            return False, "wrong_fields"
        return False, "wrong_values"

    def evaluate_case(
        self,
        case: BenchmarkCase,
        predicted_text: str,
        *,
        total_tokens: int = 0,
        jump_forward_tokens: int = 0,
        allow_code_fence: bool = False,
    ) -> CaseEvalResult:
        """Evaluate a single model output across parse, schema, semantic EM, and jump-forward."""
        parsed = parse_tool_calls(
            predicted_text,
            dialect=case.dialect,
            allow_code_fence=allow_code_fence,
            strip_reasoning=True,
            strict=True,
        )
        parse_valid = len(parsed) > 0

        errors: list[str] = []
        if not parse_valid:
            errors.append("Failed to parse valid tool call(s)")
            schema_valid = False
        else:
            schema_valid = True
            norm_tools = normalize_tools(case.tools)
            for call in parsed:
                ok, call_errs = validate_tool_call_schema(call, norm_tools)
                if not ok:
                    schema_valid = False
                    errors.extend(call_errs)

        exact_match, failure_cat = self._classify_failure(parsed, schema_valid, case.expected_calls)
        if not exact_match and not errors:
            errors.append(f"Semantic mismatch ({failure_cat})")

        return CaseEvalResult(
            case_id=case.case_id,
            dialect=case.dialect,
            category=case.category,
            parse_valid=parse_valid,
            schema_valid=schema_valid,
            semantic_exact_match=exact_match,
            failure_category=failure_cat,
            total_tokens=total_tokens,
            jump_forward_tokens=jump_forward_tokens,
            parsed_calls=parsed,
            errors=errors,
        )

    def evaluate_batch(
        self,
        cases: Sequence[BenchmarkCase],
        predictions: Sequence[str],
        token_stats: Sequence[tuple[int, int]] | None = None,
        *,
        allow_code_fence: bool = False,
    ) -> tuple[EvalSummary, list[CaseEvalResult]]:
        """Evaluate a batch of cases and aggregate dual-metric rates by dialect and category."""
        if len(cases) != len(predictions):
            raise ValueError(f"cases ({len(cases)}) and predictions ({len(predictions)}) length mismatch")
        if token_stats is not None and len(token_stats) != len(cases):
            raise ValueError("token_stats length must match cases length")

        results: list[CaseEvalResult] = []
        for idx, (case, pred) in enumerate(zip(cases, predictions)):
            tot_toks, jf_toks = token_stats[idx] if token_stats is not None else (0, 0)
            results.append(
                self.evaluate_case(
                    case,
                    pred,
                    total_tokens=tot_toks,
                    jump_forward_tokens=jf_toks,
                    allow_code_fence=allow_code_fence,
                )
            )

        n = len(results)
        if n == 0:
            summary = EvalSummary(
                total_cases=0,
                parse_valid_rate=0.0,
                schema_valid_rate=0.0,
                semantic_exact_match_rate=0.0,
                jump_forward_fraction=0.0,
                mean_case_jump_forward_fraction=0.0,
                total_tokens=0,
                total_jump_forward_tokens=0,
                failure_breakdown={},
                by_dialect={},
                by_category={},
            )
            return summary, results

        parse_rate = sum(r.parse_valid for r in results) / n
        schema_rate = sum(r.schema_valid for r in results) / n
        em_rate = sum(r.semantic_exact_match for r in results) / n
        tot_tokens = sum(r.total_tokens for r in results)
        tot_jf = sum(r.jump_forward_tokens for r in results)
        jf_frac = (tot_jf / tot_tokens) if tot_tokens > 0 else 0.0
        mean_case_jf = sum(r.jump_forward_fraction for r in results) / n

        breakdown: dict[str, int] = {}
        for r in results:
            breakdown[r.failure_category] = breakdown.get(r.failure_category, 0) + 1

        def _group_rates(key_fn: Any) -> dict[str, dict[str, float]]:
            buckets: dict[str, list[CaseEvalResult]] = {}
            for r in results:
                buckets.setdefault(key_fn(r), []).append(r)
            out: dict[str, dict[str, float]] = {}
            for k, grp in sorted(buckets.items()):
                gn = len(grp)
                gt = sum(x.total_tokens for x in grp)
                gj = sum(x.jump_forward_tokens for x in grp)
                out[k] = {
                    "count": float(gn),
                    "parse_valid_rate": round(sum(x.parse_valid for x in grp) / gn, 4),
                    "schema_valid_rate": round(sum(x.schema_valid for x in grp) / gn, 4),
                    "semantic_exact_match_rate": round(sum(x.semantic_exact_match for x in grp) / gn, 4),
                    "jump_forward_fraction": round((gj / gt) if gt > 0 else 0.0, 4),
                }
            return out

        summary = EvalSummary(
            total_cases=n,
            parse_valid_rate=parse_rate,
            schema_valid_rate=schema_rate,
            semantic_exact_match_rate=em_rate,
            jump_forward_fraction=jf_frac,
            mean_case_jump_forward_fraction=mean_case_jf,
            total_tokens=tot_tokens,
            total_jump_forward_tokens=tot_jf,
            failure_breakdown=breakdown,
            by_dialect=_group_rates(lambda r: r.dialect),
            by_category=_group_rates(lambda r: r.category),
        )
        return summary, results

    def measure_jump_forward_replay(
        self,
        case: BenchmarkCase,
        compiler: ToolGrammarCompiler,
        target_text: str | None = None,
    ) -> tuple[int, int, str]:
        """Replay a valid tool call through ``JumpForwardController`` to measure exact FF savings.

        Uses exact byte-prefix alignment: whenever ``get_forced_jump_tokens()`` emits
        deterministic syntax tokens matching the remaining target bytes, those tokens are
        counted as 0-forward-pass jump-forward tokens; otherwise the next target token
        covering the remaining suffix is consumed as a model-sampled step.

        Returns ``(total_tokens, jump_forward_tokens, reconstructed_text)``.
        """
        text = self.format_ground_truth(case) if target_text is None else target_text
        ctrl = compiler.create_controller(
            case.tools,
            dialect=case.dialect,
            allow_parallel=case.allow_parallel,
            wrap_tags=case.wrap_tags,
            compact_json=True,
        )
        ll_tok = compiler.ll_tokenizer
        remaining = text
        emitted: list[int] = []
        ff_count = 0

        max_steps = len(text) + 64
        for _ in range(max_steps):
            if not remaining:
                break
            ff = ctrl.get_forced_jump_tokens(consume=False)
            if ff:
                ff_str = ll_tok.decode_str(ff)
                if remaining.startswith(ff_str):
                    consumed_ff = ctrl.get_forced_jump_tokens(consume=True)
                    consumed_str = ll_tok.decode_str(consumed_ff)
                    if remaining.startswith(consumed_str):
                        emitted.extend(consumed_ff)
                        ff_count += len(consumed_ff)
                        remaining = remaining[len(consumed_str) :]
                        continue
                    # Roll back partial overshoot if multi-round FF crossed a boundary
                    ctrl.rollback(len(consumed_ff))
                    assert ctrl.consume_tokens(ff)
                    emitted.extend(ff)
                    ff_count += len(ff)
                    remaining = remaining[len(ff_str) :]
                    continue

            # Consume a single valid model-sampled token matching prefix of `remaining`.
            rem_toks = ll_tok.tokenize_str(remaining, parse_special=True)
            chosen: int | None = None
            if rem_toks and ctrl.validate_tokens([rem_toks[0]]) == 1:
                chosen = rem_toks[0]
            else:
                # Fallback: find longest prefix token accepted by matcher (handles BPE merges).
                for cut in range(min(len(remaining), 16), 0, -1):
                    cand_toks = ll_tok.tokenize_str(remaining[:cut], parse_special=True)
                    if cand_toks and ctrl.validate_tokens([cand_toks[0]]) == 1:
                        piece = ll_tok.decode_str([cand_toks[0]])
                        if remaining.startswith(piece) and piece:
                            chosen = cand_toks[0]
                            break
            if chosen is None:
                raise RuntimeError(
                    f"Replay could not advance case {case.case_id} with remaining={remaining[:60]!r}"
                )
            assert ctrl.consume_token(chosen), ctrl.get_error()
            emitted.append(chosen)
            piece = ll_tok.decode_str([chosen])
            assert remaining.startswith(piece), f"Piece {piece!r} mismatch on {remaining[:40]!r}"
            remaining = remaining[len(piece) :]

        return len(emitted), ff_count, ll_tok.decode_str(emitted)


# ---------------------------------------------------------------------------
# Built-in 50-Case Multi-Tool Benchmark Suite (25 XML_ATEM + 25 Hermes JSON)
# ---------------------------------------------------------------------------


def _fn(name: str, desc: str, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


def _menu_filesystem() -> list[dict[str, Any]]:
    return [
        _fn(
            "read_file",
            "Read lines from a source file",
            {
                "path": {"type": "string", "minLength": 1},
                "start_line": {"type": "integer", "minimum": 1},
                "end_line": {"type": "integer", "minimum": 1},
                "encoding": {"type": "string", "enum": ["utf-8", "ascii", "latin-1"]},
            },
            ["path"],
        ),
        _fn(
            "write_file",
            "Write file contents atomically",
            {
                "path": {"type": "string", "minLength": 1},
                "content": {"type": "string"},
                "overwrite": {"type": "boolean"},
                "mode": {"type": "string", "enum": ["create", "replace", "append"]},
            },
            ["path", "content", "overwrite"],
        ),
        _fn(
            "search_files",
            "Search repository files by glob and regex",
            {
                "root": {"type": "string", "minLength": 1},
                "pattern": {"type": "string", "minLength": 1},
                "extensions": {"type": "array", "items": {"type": "string"}},
                "case_sensitive": {"type": "boolean"},
                "max_results": {"type": "integer", "minimum": 1, "maximum": 500},
            },
            ["root", "pattern"],
        ),
    ]


def _menu_cloud_deploy() -> list[dict[str, Any]]:
    return [
        _fn(
            "deploy_service",
            "Deploy a containerized service with resource & rollout config",
            {
                "service": {"type": "string", "minLength": 1},
                "region": {"type": "string", "enum": ["us-central1", "us-east1", "europe-west4", "asia-northeast1"]},
                "config": {
                    "type": "object",
                    "properties": {
                        "replicas": {"type": "integer", "minimum": 1, "maximum": 64},
                        "cpu_cores": {"type": "number", "minimum": 0.25, "maximum": 64.0},
                        "memory_gb": {"type": "number", "minimum": 0.5, "maximum": 256.0},
                        "autoscaling": {"type": "boolean"},
                        "env": {
                            "type": "object",
                            "properties": {
                                "LOG_LEVEL": {"type": "string", "enum": ["debug", "info", "warn", "error"]},
                                "WORKERS": {"type": "integer", "minimum": 1},
                            },
                            "required": ["LOG_LEVEL"],
                            "additionalProperties": False,
                        },
                    },
                    "required": ["replicas", "cpu_cores", "autoscaling"],
                    "additionalProperties": False,
                },
                "tags": {"type": "array", "items": {"type": "string"}},
            },
            ["service", "region", "config"],
        ),
        _fn(
            "rollback_release",
            "Roll back a service to an earlier revision",
            {
                "service": {"type": "string", "minLength": 1},
                "revision": {"type": "integer", "minimum": 1},
                "dry_run": {"type": "boolean"},
                "reason": {"type": "string"},
            },
            ["service", "revision", "dry_run"],
        ),
        _fn(
            "fetch_metrics",
            "Query latency and throughput telemetry",
            {
                "service": {"type": "string", "minLength": 1},
                "metrics": {"type": "array", "items": {"type": "string", "enum": ["p50_ms", "p95_ms", "p99_ms", "qps", "error_rate"]}},
                "window_minutes": {"type": "integer", "minimum": 1, "maximum": 1440},
                "aggregation": {"type": "string", "enum": ["mean", "max", "min", "sum"]},
            },
            ["service", "metrics", "window_minutes"],
        ),
    ]


def _menu_database() -> list[dict[str, Any]]:
    return [
        _fn(
            "query_table",
            "Execute a structured analytical query",
            {
                "table": {"type": "string", "minLength": 1},
                "columns": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                "filters": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "field": {"type": "string"},
                            "op": {"type": "string", "enum": ["eq", "ne", "gt", "gte", "lt", "lte", "in"]},
                            "value": {"type": ["string", "number", "boolean", "null"]},
                        },
                        "required": ["field", "op", "value"],
                        "additionalProperties": False,
                    },
                },
                "order_by": {
                    "type": "object",
                    "properties": {
                        "field": {"type": "string"},
                        "direction": {"type": "string", "enum": ["asc", "desc"]},
                    },
                    "required": ["field", "direction"],
                    "additionalProperties": False,
                },
                "limit": {"type": "integer", "minimum": 1, "maximum": 10000},
            },
            ["table", "columns", "limit"],
        ),
        _fn(
            "create_index",
            "Create a database index",
            {
                "table": {"type": "string"},
                "index_name": {"type": "string"},
                "columns": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                "unique": {"type": "boolean"},
                "method": {"type": "string", "enum": ["btree", "hash", "gin", "ivfflat"]},
            },
            ["table", "index_name", "columns", "unique"],
        ),
        _fn(
            "vacuum_table",
            "Run maintenance vacuum on a table",
            {
                "table": {"type": "string"},
                "full": {"type": "boolean"},
                "analyze": {"type": "boolean"},
            },
            ["table", "full", "analyze"],
        ),
    ]


def _menu_ml_benchmark() -> list[dict[str, Any]]:
    return [
        _fn(
            "run_quant_eval",
            "Benchmark a quantized Apple Silicon MLX model",
            {
                "model_id": {"type": "string", "minLength": 1},
                "quantization": {
                    "type": "object",
                    "properties": {
                        "bits": {"type": "integer", "enum": [2, 3, 4, 6, 8]},
                        "group_size": {"type": "integer", "enum": [32, 64, 128]},
                        "kv_cache_mode": {"type": "string", "enum": ["rollback", "quantized", "turboquant"]},
                    },
                    "required": ["bits", "group_size", "kv_cache_mode"],
                    "additionalProperties": False,
                },
                "batch_sizes": {"type": "array", "items": {"type": "integer", "minimum": 1}},
                "temperature": {"type": "number", "minimum": 0.0, "maximum": 2.0},
                "use_nax": {"type": "boolean"},
                "speculative_k": {"type": "integer", "minimum": 0, "maximum": 32},
            },
            ["model_id", "quantization", "use_nax"],
        ),
        _fn(
            "compare_runs",
            "Compare two benchmark runs",
            {
                "baseline_path": {"type": "string"},
                "candidate_path": {"type": "string"},
                "metrics": {"type": "array", "items": {"type": "string"}},
                "alpha": {"type": "number", "minimum": 0.001, "maximum": 0.2},
            },
            ["baseline_path", "candidate_path", "metrics"],
        ),
        _fn(
            "check_hardware",
            "Query local Apple Silicon device profile",
            {},
            [],
        ),
    ]


def _menu_git_ci() -> list[dict[str, Any]]:
    return [
        _fn(
            "git_diff",
            "Inspect diff between two revisions",
            {
                "repo_path": {"type": "string"},
                "base_ref": {"type": "string"},
                "head_ref": {"type": "string"},
                "paths": {"type": "array", "items": {"type": "string"}},
                "stat_only": {"type": "boolean"},
            },
            ["repo_path", "base_ref", "head_ref"],
        ),
        _fn(
            "run_pytest",
            "Execute pytest targets",
            {
                "targets": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                "keyword": {"type": ["string", "null"]},
                "fail_fast": {"type": "boolean"},
                "verbosity": {"type": "integer", "minimum": 0, "maximum": 3},
            },
            ["targets", "fail_fast"],
        ),
        _fn(
            "apply_patch",
            "Apply structured line edits to a file",
            {
                "file_path": {"type": "string"},
                "hunks": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "line": {"type": "integer", "minimum": 1},
                            "old_text": {"type": "string"},
                            "new_text": {"type": "string"},
                        },
                        "required": ["line", "old_text", "new_text"],
                        "additionalProperties": False,
                    },
                    "minItems": 1,
                },
                "create_backup": {"type": "boolean"},
            },
            ["file_path", "hunks", "create_backup"],
        ),
    ]


def build_default_benchmark_suite() -> list[BenchmarkCase]:
    """Return the built-in 50-case multi-tool benchmark suite (25 XML_ATEM + 25 JSON).

    Covers nested objects, arrays, enums, numbers, booleans, file paths, optional
    parameters, nullable fields, zero-arg tools, and parallel multi-tool calls.
    """
    fs = _menu_filesystem()
    cloud = _menu_cloud_deploy()
    db = _menu_database()
    ml = _menu_ml_benchmark()
    git = _menu_git_ci()

    # 25 base specifications mirrored cleanly across both xml_atem (cases 1..25)
    # and json (cases 26..50), giving 50 distinct multi-tool benchmark cases!
    base_specs: list[tuple[str, str, list[dict[str, Any]], list[dict[str, Any]], bool, bool]] = [
        # --- File paths (4) ---
        (
            "file_path",
            "Read lines 1 to 120 of /workspace/sg-infer/sg_infer/config.py in UTF-8.",
            fs,
            [{"name": "read_file", "arguments": {"path": "/workspace/sg-infer/sg_infer/config.py", "start_line": 1, "end_line": 120, "encoding": "utf-8"}}],
            False,
            True,
        ),
        (
            "file_path",
            "Read /etc/hosts with default options.",
            fs,
            [{"name": "read_file", "arguments": {"path": "/etc/hosts"}}],
            False,
            True,
        ),
        (
            "file_path",
            "Write a JSON config file to ./configs/m5_pro.json with overwrite enabled.",
            fs,
            [{"name": "write_file", "arguments": {"path": "./configs/m5_pro.json", "content": "ok", "overwrite": True, "mode": "replace"}}],
            False,
            True,
        ),
        (
            "file_path",
            "Search /workspace/sg-infer for LLMatcher across .py and .pyi files.",
            fs,
            [{"name": "search_files", "arguments": {"root": "/workspace/sg-infer", "pattern": "LLMatcher", "extensions": [".py", ".pyi"], "case_sensitive": True, "max_results": 50}}],
            False,
            True,
        ),
        # --- Nested objects (5) ---
        (
            "nested_object",
            "Deploy sg-infer to us-central1 with 4 replicas, 8.0 CPU cores, 32.0 GB RAM, autoscaling on, and info logging.",
            cloud,
            [{
                "name": "deploy_service",
                "arguments": {
                    "service": "sg-infer",
                    "region": "us-central1",
                    "config": {
                        "replicas": 4,
                        "cpu_cores": 8.0,
                        "memory_gb": 32.0,
                        "autoscaling": True,
                        "env": {"LOG_LEVEL": "info", "WORKERS": 4},
                    },
                    "tags": ["prod", "m5-pro"],
                },
            }],
            False,
            True,
        ),
        (
            "nested_object",
            "Deploy router-v2 to europe-west4 with 2 replicas, 2.5 CPU cores, autoscaling off.",
            cloud,
            [{
                "name": "deploy_service",
                "arguments": {
                    "service": "router-v2",
                    "region": "europe-west4",
                    "config": {"replicas": 2, "cpu_cores": 2.5, "autoscaling": False},
                },
            }],
            False,
            True,
        ),
        (
            "nested_object",
            "Benchmark Qwen3-0.6B with 4-bit group 64 turboquant KV cache, NAX enabled, temp 0.0, spec K=16.",
            ml,
            [{
                "name": "run_quant_eval",
                "arguments": {
                    "model_id": "Qwen/Qwen3-0.6B",
                    "quantization": {"bits": 4, "group_size": 64, "kv_cache_mode": "turboquant"},
                    "batch_sizes": [1, 4, 8, 16],
                    "temperature": 0.0,
                    "use_nax": True,
                    "speculative_k": 16,
                },
            }],
            False,
            True,
        ),
        (
            "nested_object",
            "Query orders table for id and total where status=paid and total>=100, ordered by total desc, limit 25.",
            db,
            [{
                "name": "query_table",
                "arguments": {
                    "table": "orders",
                    "columns": ["id", "total"],
                    "filters": [
                        {"field": "status", "op": "eq", "value": "paid"},
                        {"field": "total", "op": "gte", "value": 100},
                    ],
                    "order_by": {"field": "total", "direction": "desc"},
                    "limit": 25,
                },
            }],
            False,
            True,
        ),
        (
            "nested_object",
            "Apply a two-hunk patch to sg_infer/config.py without backup.",
            git,
            [{
                "name": "apply_patch",
                "arguments": {
                    "file_path": "sg_infer/config.py",
                    "hunks": [
                        {"line": 22, "old_text": "nax_k = 8", "new_text": "nax_k = 12"},
                        {"line": 23, "old_text": "ridge_k = 16", "new_text": "ridge_k = 16"},
                    ],
                    "create_backup": False,
                },
            }],
            False,
            True,
        ),
        # --- Arrays (4) ---
        (
            "array",
            "Fetch p50_ms, p95_ms, p99_ms, and qps for sg-infer over the last 60 minutes using max.",
            cloud,
            [{"name": "fetch_metrics", "arguments": {"service": "sg-infer", "metrics": ["p50_ms", "p95_ms", "p99_ms", "qps"], "window_minutes": 60, "aggregation": "max"}}],
            False,
            True,
        ),
        (
            "array",
            "Create a unique btree index idx_users_email_org on users(org_id, email).",
            db,
            [{"name": "create_index", "arguments": {"table": "users", "index_name": "idx_users_email_org", "columns": ["org_id", "email"], "unique": True, "method": "btree"}}],
            False,
            True,
        ),
        (
            "array",
            "Compare baseline.json and candidate.json on decode_tok_s, ttft_ms, and mbu_percent with alpha=0.05.",
            ml,
            [{"name": "compare_runs", "arguments": {"baseline_path": "results/baseline.json", "candidate_path": "results/candidate.json", "metrics": ["decode_tok_s", "ttft_ms", "mbu_percent"], "alpha": 0.05}}],
            False,
            True,
        ),
        (
            "array",
            "Inspect git diff between main and feat/grammar on two grammar files, stat only.",
            git,
            [{"name": "git_diff", "arguments": {"repo_path": "/workspace/sg-infer", "base_ref": "main", "head_ref": "feat/grammar", "paths": ["sg_infer/engine/grammar/compiler.py", "sg_infer/engine/grammar/jump_forward.py"], "stat_only": True}}],
            False,
            True,
        ),
        # --- Enums (3) ---
        (
            "enum",
            "Deploy edge-cache to asia-northeast1 with 1 replica, 0.5 CPU, debug logs, autoscaling false.",
            cloud,
            [{"name": "deploy_service", "arguments": {"service": "edge-cache", "region": "asia-northeast1", "config": {"replicas": 1, "cpu_cores": 0.5, "autoscaling": False, "env": {"LOG_LEVEL": "debug"}}}}],
            False,
            True,
        ),
        (
            "enum",
            "Create non-unique ivfflat index idx_docs_vec on docs(embedding).",
            db,
            [{"name": "create_index", "arguments": {"table": "docs", "index_name": "idx_docs_vec", "columns": ["embedding"], "unique": False, "method": "ivfflat"}}],
            False,
            True,
        ),
        (
            "enum",
            "Run 8-bit group 128 rollback KV eval for Qwen3-4B without NAX.",
            ml,
            [{"name": "run_quant_eval", "arguments": {"model_id": "Qwen/Qwen3-4B-Instruct-2507", "quantization": {"bits": 8, "group_size": 128, "kv_cache_mode": "rollback"}, "use_nax": False}}],
            False,
            True,
        ),
        # --- Numbers & Booleans (4) ---
        (
            "number_boolean",
            "Dry-run rollback of api-gw to revision 17 due to p99 spike.",
            cloud,
            [{"name": "rollback_release", "arguments": {"service": "api-gw", "revision": 17, "dry_run": True, "reason": "p99 spike"}}],
            False,
            True,
        ),
        (
            "number_boolean",
            "Vacuum events table with full=false and analyze=true.",
            db,
            [{"name": "vacuum_table", "arguments": {"table": "events", "full": False, "analyze": True}}],
            False,
            True,
        ),
        (
            "number_boolean",
            "Run pytest on tests/test_grammar_tools.py with fail_fast=true, verbosity=2, keyword=null.",
            git,
            [{"name": "run_pytest", "arguments": {"targets": ["tests/test_grammar_tools.py"], "keyword": None, "fail_fast": True, "verbosity": 2}}],
            False,
            True,
        ),
        (
            "number_boolean",
            "Run 3-bit group 32 quantized KV eval for Ministral-3B with temperature 0.75, NAX on, spec_k=8.",
            ml,
            [{"name": "run_quant_eval", "arguments": {"model_id": "mistralai/Ministral-3-3B-Instruct-2512", "quantization": {"bits": 3, "group_size": 32, "kv_cache_mode": "quantized"}, "temperature": 0.75, "use_nax": True, "speculative_k": 8}}],
            False,
            True,
        ),
        # --- Zero-arg & optional / nullable edge cases (2) ---
        (
            "optional_params",
            "Check local Apple Silicon hardware profile.",
            ml,
            [{"name": "check_hardware", "arguments": {}}],
            False,
            True,
        ),
        (
            "optional_params",
            "Query sessions table where deleted_at is null and active is true, limit 100.",
            db,
            [{"name": "query_table", "arguments": {"table": "sessions", "columns": ["id", "user_id"], "filters": [{"field": "deleted_at", "op": "eq", "value": None}, {"field": "active", "op": "eq", "value": True}], "limit": 100}}],
            False,
            True,
        ),
        # --- Parallel multi-tool calls (3) ---
        (
            "parallel",
            "Read both sg_infer/config.py and sg_infer/types.py in parallel.",
            fs,
            [
                {"name": "read_file", "arguments": {"path": "sg_infer/config.py", "start_line": 1, "end_line": 50}},
                {"name": "read_file", "arguments": {"path": "sg_infer/types.py", "start_line": 1, "end_line": 50}},
            ],
            True,
            True,
        ),
        (
            "parallel",
            "Check error_rate metrics for api-gw over 15 minutes AND dry-run rollback to revision 12.",
            cloud,
            [
                {"name": "fetch_metrics", "arguments": {"service": "api-gw", "metrics": ["error_rate", "p99_ms"], "window_minutes": 15, "aggregation": "mean"}},
                {"name": "rollback_release", "arguments": {"service": "api-gw", "revision": 12, "dry_run": True}},
            ],
            True,
            True,
        ),
        (
            "parallel",
            "Check hardware, then run 4-bit turboquant eval on Qwen3-0.6B and compare against baseline.",
            ml,
            [
                {"name": "check_hardware", "arguments": {}},
                {"name": "run_quant_eval", "arguments": {"model_id": "Qwen/Qwen3-0.6B", "quantization": {"bits": 4, "group_size": 64, "kv_cache_mode": "turboquant"}, "use_nax": True}},
                {"name": "compare_runs", "arguments": {"baseline_path": "results/b.json", "candidate_path": "results/c.json", "metrics": ["decode_tok_s"]}},
            ],
            True,
            True,
        ),
    ]

    assert len(base_specs) == 25
    cases: list[BenchmarkCase] = []

    # Cases 01..25: xml_atem dialect
    for idx, (cat, prompt, tools, expected, parallel, _) in enumerate(base_specs, start=1):
        cases.append(
            BenchmarkCase(
                case_id=f"xml_atem_{idx:02d}_{cat}",
                category=cat,
                dialect="xml_atem",
                prompt=prompt,
                tools=tools,
                expected_calls=expected,
                allow_parallel=parallel,
                wrap_tags=True,
            )
        )

    # Cases 26..50: json dialect (mix of <tool_call> wrapped + 3 raw JSON wrap_tags=False)
    raw_indices = {2, 16, 23}
    for idx, (cat, prompt, tools, expected, parallel, _) in enumerate(base_specs, start=1):
        wrap = idx not in raw_indices
        cases.append(
            BenchmarkCase(
                case_id=f"json_{idx:02d}_{cat}",
                category=cat,
                dialect="json",
                prompt=prompt,
                tools=tools,
                expected_calls=expected,
                allow_parallel=parallel,
                wrap_tags=wrap,
            )
        )

    assert len(cases) == 50
    return cases
