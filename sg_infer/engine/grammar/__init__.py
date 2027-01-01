"""Apple Silicon MLX-native grammar compilation, jump-forward decoding, and tool evaluation."""

from __future__ import annotations

from sg_infer.engine.grammar.compiler import (
    JSON_TOOL_CLOSE,
    JSON_TOOL_OPEN,
    XML_ATEM_CLOSE,
    XML_ATEM_OPEN,
    CompiledToolGrammar,
    Dialect,
    LazyToolGrammarController,
    NormalizedTool,
    ToolGrammarCompiler,
    normalize_tools,
    parse_tool_calls,
)
from sg_infer.engine.grammar.evaluator import (
    BenchmarkCase,
    CaseEvalResult,
    DualMetricToolEvaluator,
    EvalSummary,
    build_default_benchmark_suite,
    validate_json_schema_value,
    validate_tool_call_schema,
)
from sg_infer.engine.grammar.jump_forward import (
    JumpForwardController,
    JumpForwardTelemetry,
)

__all__ = [
    "BenchmarkCase",
    "CaseEvalResult",
    "CompiledToolGrammar",
    "Dialect",
    "DualMetricToolEvaluator",
    "EvalSummary",
    "JSON_TOOL_CLOSE",
    "JSON_TOOL_OPEN",
    "JumpForwardController",
    "JumpForwardTelemetry",
    "LazyToolGrammarController",
    "NormalizedTool",
    "ToolGrammarCompiler",
    "XML_ATEM_CLOSE",
    "XML_ATEM_OPEN",
    "build_default_benchmark_suite",
    "normalize_tools",
    "parse_tool_calls",
    "validate_json_schema_value",
    "validate_tool_call_schema",
]
