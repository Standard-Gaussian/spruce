"""Co-designed local-model autonomous agent loop, adaptive effort router, and concurrent subagent forker.

Built natively for Apple Silicon ``sg-infer`` serving:
- ``AdaptiveEffortRouter``: dynamically selects ``reasoning_effort`` (``low`` | ``medium`` |
  ``high`` | ``xhigh``) per turn — fast ``low`` on routine read/navigation turns, ``medium`` on
  code edits / multi-tool planning, escalating to ``high`` -> ``xhigh`` on tool/test failures and
  smoothly de-escalating once recovered.
- ``SGAgent``: streams OpenAI SSE completions from ``sg-infer serve`` (both live HTTP URLs like
  ``http://127.0.0.1:8080/v1`` and in-process FastAPI ASGI apps via ``StreamingASGITransport``, a
  live-streaming subclass of ``httpx.ASGITransport``), feeding every SSE content/tool delta chunk
  into ``SpeculativeToolPrefetcher`` mid-stream so read-only local tools overlap with ongoing token
  generation, executing tools in parallel with bounded self-healing retries, preserving append-only
  prefix blocks for ``RadixPrefixCache``, and forking concurrent read-only subagents that share the
  parent's exact prefix against ``BatchScheduler``.
"""

from __future__ import annotations

import asyncio
import copy
import inspect
import json
import re
import time
import typing
import uuid
from collections.abc import AsyncIterator, Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

import httpx

from sg_infer.harness.b10_ssd_rag import (
    ABSTAIN_TOKEN,
    NO_MATCH_EVIDENCE,
    extract_clean_query,
    extract_lookup_queries,
    is_factual_lookup_prompt,
    should_abstain_on_no_match,
    wrap_prompt_with_evidence,
)
from sg_infer.harness.tool_protocol import (
    CoercionResult,
    DynamicToolRouter,
    ParsedToolCall,
    StreamingToolCallExtractor,
    coerce_and_validate_arguments,
    extract_universal_tool_calls,
    repair_tool_call_json,
)
from sg_infer.harness.tools import (
    normalize_file_content_for_write,
    validate_file_content_syntax,
)
from sg_infer.server.spec_tool_prefetch import (
    DEFAULT_READONLY_ALLOWLIST,
    MUTATING_TOOL_DENYLIST,
    SpeculativeToolPrefetcher,
    _builtin_glob_files,
    _builtin_grep_search,
    _builtin_read_file,
    _builtin_stat_path,
)
from sg_infer.types import ToolCallResult

if TYPE_CHECKING:
    from sg_infer.harness.b8_escalation import AdaptiveThinkPRMEscalator
    from sg_infer.harness.b10_ssd_rag import SSDRAGController
    from sg_infer.harness.b11_sleep_daemon import EpisodicWakeBuffer

EffortLevel = Literal["low", "medium", "high", "xhigh"]
EFFORT_LEVELS: tuple[EffortLevel, ...] = ("low", "medium", "high", "xhigh")
_EFFORT_TO_INDEX: dict[EffortLevel, int] = {lvl: idx for idx, lvl in enumerate(EFFORT_LEVELS)}

EventCallback = Callable[[str, dict[str, Any]], Any]

DEFAULT_AGENT_SYSTEM_PROMPT: str = (
    "You are SG-Harness, a reliable local Apple Silicon autonomous assistant.\n"
    "Operating rules:\n"
    "- Read relevant source, policy, data, and test files before modifying code or producing "
    "final outputs.\n"
    "- Batch independent read-only tool calls (e.g., multiple files or emails) in one turn, "
    "not one per turn.\n"
    "- Avoid redundant directory scans; use one broad glob_files call for any missing path.\n"
    "- To create, update, or save a file, ALWAYS call write_file or edit_file — never paste "
    "file contents in chat. For edit_file, pass only the minimal few lines being changed in "
    "old_text and new_text — never paste the entire file.\n"
    "- For numeric summaries, totals, variances, or percentages, show each "
    "addition/subtraction/division step explicitly and double-check every sum before calling "
    "write_file. Use run_shell only for project tests or existing scripts — never to format "
    "JSON strings.\n"
    "- Emit valid JSON arguments matching each tool's schema; on tool or test errors, diagnose "
    "the exact root cause and self-correct.\n"
    "- Complete every requested side effect (drafting replies, editing code, running pytest, "
    "and writing output files) and re-check policy/schema rules before replying.\n"
    "- When a fresh file or live tool output contradicts a specific field in stored memory, trust "
    "the fresh tool output for that field while keeping all other uncontradicted verified memory "
    "facts.\n"
    "- Keep final replies concise, accurate, and grounded in verified tool outputs."
)

_DISCOVERY_ONLY_TOOLS: frozenset[str] = frozenset({"glob_files", "list_dir", "stat_path"})

DEFAULT_READONLY_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read UTF-8 contents of a local file in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to file to read."},
                    "start_line": {"type": "integer", "description": "Optional 1-indexed start line."},
                    "end_line": {"type": "integer", "description": "Optional 1-indexed end line."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "glob_files",
            "description": "List files matching a glob pattern inside a workspace directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Glob pattern such as '*.py' or '**/*.py'."},
                    "path": {"type": "string", "description": "Optional base directory."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_search",
            "description": "Search for a regular expression inside a local file or directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regular expression pattern to search."},
                    "path": {"type": "string", "description": "File or directory to search."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List files and directories inside a workspace directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory path to list (default '.')."},
                    "max_entries": {"type": "integer", "description": "Maximum entries to list."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "stat_path",
            "description": "Inspect file or directory existence, type, and byte size metadata.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to inspect."},
                },
                "required": ["path"],
            },
        },
    },
]

_EDIT_PLAN_RE = re.compile(
    r"\b("
    r"edit|patch|modify|update|refactor|implement|rewrite|write|save|create|delete|remove|"
    r"export|generate|produce|reconcile|"
    r"fix|debug|repair|resolve|migrate|optimize|add\s+a\s+feature|plan|multi[- ]?step|"
    r"run\s+tests?|pytest|build|compile|benchmark"
    r")\b",
    re.IGNORECASE,
)
_ROUTINE_LOOKUP_RE = re.compile(
    r"\b("
    r"read|inspect|list|find|search|grep|glob|stat|show|check|summarize|explain|"
    r"locate|where\s+is|what\s+is|count|cat|head|tail|status|version|metadata"
    r")\b",
    re.IGNORECASE,
)
_FILE_PATH_RE = re.compile(r"(?:[A-Za-z0-9_.\-]+/)+[A-Za-z0-9_.\-]*|/[A-Za-z0-9_.\-/]+")
_TEST_FAILURE_RE = re.compile(
    r"("
    r"Traceback \(most recent call last\)|"
    r"\bAssertionError\b|\bSyntaxError\b|\bTypeError\b|\bValueError\b|\bImportError\b|"
    r"\bFAILED\b|\bERRORS?\b.*pytest|=== FAILURES ===|returncode[\"']?\s*[:=]\s*[1-9]|"
    r"exit[_ ]code[\"']?\s*[:=]\s*[1-9]"
    r")",
    re.IGNORECASE,
)
_MALFORMED_TAG_RE = re.compile(
    r"(<tool_call>.*?</tool_call>|"
    r"<\|tool_call>.*?<(?:tool_call\||\|tool_call\|)>|"
    r"<(?:atem:)?invoke\b.*?</(?:atem:)?invoke>|"
    r"\[TOOL_CALLS\]|"
    r"<tool_use>.*?</tool_use>)",
    re.DOTALL,
)
_TRUNCATED_TOOL_CALL_OPENERS: tuple[tuple[re.Pattern[str], re.Pattern[str]], ...] = (
    (
        re.compile(r"(?<!`)<tool_call(?:\s+[^>]*)?>(?!`)", re.IGNORECASE),
        re.compile(r"</tool_call>", re.IGNORECASE),
    ),
    (
        re.compile(r"(?<!`)<\|tool_call>(?!`)", re.IGNORECASE),
        re.compile(r"<(?:tool_call\||\|tool_call\|)>", re.IGNORECASE),
    ),
    (
        re.compile(r"(?<!`)<(?:atem:invoke\b|invoke\s+name\b)", re.IGNORECASE),
        re.compile(r"</(?:atem:)?invoke>", re.IGNORECASE),
    ),
    (
        re.compile(r"(?<!`)<tool_use(?:\s+[^>]*)?>(?!`)", re.IGNORECASE),
        re.compile(r"</tool_use>", re.IGNORECASE),
    ),
)
_LLAMA_TOOL_CALLS_OPENER_RE = re.compile(r"(?<!`)\[TOOL_CALLS\](?!`)")
_TRUNCATED_TOOL_CALL_RECOVERY_MESSAGE: str = (
    "Your previous tool call was truncated before closing (likely too long for the token limit). "
    "Retry with a shorter, minimal-diff `edit_file` (only the few changed lines) or smaller "
    "`write_file` call; for `run_shell`, read CSV/JSON/text files directly from disk with a short "
    "`python3 -c` command instead of pasting inline data literals."
)
_TRUNCATED_TOOL_CALL_SHELL_RECOVERY_MESSAGE: str = (
    "Your previous `run_shell` call was truncated before closing (too long for the token limit). "
    "Read the CSV/JSON/text files directly from disk with a concise `python3 -c` command "
    "(never paste inline file data or large literals into the shell command)."
)
_TRUNCATED_SHELL_CALL_RE = re.compile(
    r"(?:run_shell|shell_exec|bash|execute_shell|python3\s+-c)",
    re.IGNORECASE,
)
_TRUNCATED_TOOL_CALL_READONLY_RECOVERY_MESSAGE: str = (
    "Your previous tool call was truncated before closing (likely too long for the token limit). "
    "Retry with a shorter, concise tool call."
)
_MISSING_PATH_ERROR_RE = re.compile(
    r"(?:FILE_NOT_FOUND|FileNotFoundError|No such file|"
    r"file not found|directory not found|search path not found|file does not exist)",
    re.IGNORECASE,
)
_MISSING_PATH_HINT: str = (
    "[Hint: Path not found. Run a single broad glob_files(pattern='**/*') if needed, "
    "then immediately read the matched file and complete the task.]"
)
_SHELL_QUOTING_TOOLS: frozenset[str] = frozenset(
    {
        "run_shell",
        "run_command",
        "execute_command",
        "bash",
        "shell",
        "exec",
        "terminal",
    }
)
_SHELL_QUOTING_ERROR_RE = re.compile(
    r"(?:SyntaxError|syntax\s+error|unterminated|unexpected\s+EOF|quote|parse\s+error)",
    re.IGNORECASE,
)
_SHELL_QUOTING_HINT: str = (
    "[SG-Harness hint: avoid complex inline shell quoting; "
    "compute step-by-step and call write_file directly.]"
)
_UNSAVED_FILE_NUDGE_MESSAGE: str = (
    "You have not saved the requested output file yet. Do not reply with prose — "
    "call `write_file` (or `edit_file` / any required action tool) now with the verified "
    "content before giving your final reply."
)
_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_FILE_OUTPUT_EXT_PATTERN: str = (
    r"(?:json|jsonl|md|markdown|py|csv|tsv|txt|yaml|yml|toml|html|htm|css|ts|tsx|js|jsx|sql|xml|ini|cfg|conf|sh)"
)
_FILE_WITH_EXT_RE = re.compile(
    r"(?:^|[\s`'\"(\[:=])"
    r"(?P<path>(?:\./|\.\./|/)?(?:[A-Za-z0-9_.\-]+/)*[A-Za-z0-9_][A-Za-z0-9_.\-]*\."
    + _FILE_OUTPUT_EXT_PATTERN
    + r")"
    r"(?=[`'\"\])\s,;:.!?]|$)",
    re.IGNORECASE,
)
_FILE_WRITE_VERB_RE = re.compile(
    r"\b(?:write|save|create|output|generate|produce|update|export|store|persist|edit|modify|patch|fix)\b",
    re.IGNORECASE,
)
_SOURCE_PREPOSITION_BEFORE_FILE_RE = re.compile(
    r"(?:\b(?:of|from|about|based\s+on|using|reading|read|inspect|inspecting|"
    r"summarize|summarizing|analyze|analyzing|parse|parsing)\s+"
    r"(?:the\s+)?(?:contents\s+of\s+)?(?:file\s+)?)[`'\"(\[]?$",
    re.IGNORECASE,
)
_PASSIVE_WRITE_AFTER_FILE_RE = re.compile(
    r"^\s*[`'\"\])]?\s*(?:file\s+)?(?:must\s+be|should\s+be|will\s+be|to\s+be|needs\s+to\s+be|is|are)\s+"
    r"(?:written|saved|created|updated|generated|produced|exported|stored|persisted|edited|modified|patched)\b",
    re.IGNORECASE,
)
_EXPLICIT_OUTPUT_LABEL_BEFORE_FILE_RE = re.compile(
    r"\b(?:output|target|destination)\s+(?:file|path)\s*(?:is|[:=\-])?\s*[`'\"(\[]?$",
    re.IGNORECASE,
)
_NON_IMPERATIVE_BEFORE_VERB_RE = re.compile(
    r"(?:\b(?:how\s+to|how\s+do\s+(?:i|you|we)|whether\s+to|why\s+to|when\s+to)\s+)$",
    re.IGNORECASE,
)
_NOUN_DETERMINER_BEFORE_VERB_RE = re.compile(
    r"(?:\b(?:the|a|an|this|that|my|your|our|their)\s+(?:[A-Za-z0-9_\-]+\s+){0,3})$",
    re.IGNORECASE,
)
_READONLY_PROMPT_GUARD_RE = re.compile(
    r"\b(?:read[- ]only\s+tools?\s+only|using\s+read[- ]only\s+tools?|"
    r"without\s+calling\s+any\s+(?:more\s+)?tools?|"
    r"do\s+not\s+(?:modify|edit|write|change)\s+(?:any\s+)?files?)\b",
    re.IGNORECASE,
)
_FILE_WRITE_TOOL_NAMES: frozenset[str] = frozenset(
    {"write_file", "edit_file", "patch_file", "create_file"}
)
_PREWRITE_SYNTAX_GUARD_TOOLS: frozenset[str] = frozenset({"write_file", "create_file"})
_FILE_WRITE_MUTATING_TOOLS: frozenset[str] = frozenset(
    {
        "write_file",
        "edit_file",
        "patch_file",
        "create_file",
        "delete_file",
        "move_file",
        "rename_file",
    }
)
_OPENING_TOOL_CALL_TAG_RE = re.compile(
    r"(?:<tool_call>|<\|tool_call>|<(?:atem:)?invoke\b)",
    re.IGNORECASE,
)
_STRAY_TOOL_CALL_CLOSE_TAG_RE = re.compile(
    r"(?:</tool_call>|<\|?tool_call\|>|</(?:atem:)?invoke>)",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Duck-Typed Protocols for Sibling Harness Modules (Agents 1 & 2)
# ---------------------------------------------------------------------------


@runtime_checkable
class ToolRegistryProtocol(Protocol):
    """Duck-typed protocol compatible with ``sg_infer.harness.tools.ToolRegistry``."""

    def execute(self, name: str, arguments: dict[str, Any]) -> Any: ...


@runtime_checkable
class PrefixContextProtocol(Protocol):
    """Duck-typed protocol compatible with ``sg_infer.harness.prefix_context``."""

    def build_messages(self) -> list[dict[str, Any]]: ...


@runtime_checkable
class MemorySkillsProtocol(Protocol):
    """Duck-typed protocol compatible with ``sg_infer.harness.memory_skills``."""

    def render(self) -> str: ...


# ---------------------------------------------------------------------------
# Adaptive Reasoning Effort Router
# ---------------------------------------------------------------------------


@dataclass
class EffortDecision:
    """Single routing decision recorded by ``AdaptiveEffortRouter``."""

    turn: int
    effort: EffortLevel
    reason: str
    consecutive_errors: int
    consecutive_successes: int


class AdaptiveEffortRouter:
    """Automatically routes ``reasoning_effort`` (``low`` | ``medium`` | ``high`` | ``xhigh``) per turn.

    Routing policy for Muse Glimmer 1.5 and local Apple Silicon reasoning models:
    - Routine lookup / navigation / read-only turns -> ``"low"`` (minimal TTFT & latency).
    - Code editing / mutating tools / multi-tool planning -> ``"medium"``.
    - Tool failure / error recovery / test failure -> immediately escalates to ``"high"``.
    - Repeated failure / retry streak -> escalates to ``"xhigh"``.
    - Smooth monotonic de-escalation (1 tier per clean turn) once recovered so easy follow-up
      turns return to blazing-fast ``"low"`` latency without getting stuck high.
    """

    def __init__(
        self,
        *,
        base_effort: EffortLevel = "low",
        min_effort: EffortLevel = "low",
        max_effort: EffortLevel = "xhigh",
        fixed_effort: EffortLevel | None = None,
    ) -> None:
        self._validate_effort(base_effort)
        self._validate_effort(min_effort)
        self._validate_effort(max_effort)
        if fixed_effort is not None:
            self._validate_effort(fixed_effort)

        self.min_effort: EffortLevel = min_effort
        self.max_effort: EffortLevel = max_effort
        self.base_effort: EffortLevel = self._clamp(base_effort)
        self.fixed_effort: EffortLevel | None = fixed_effort

        self.current_effort: EffortLevel = (
            fixed_effort if fixed_effort is not None else self.base_effort
        )
        self.consecutive_errors: int = 0
        self.consecutive_successes: int = 0
        self.history: list[EffortDecision] = []
        self._turn_counter: int = 0

    @staticmethod
    def _validate_effort(level: str) -> None:
        if level not in _EFFORT_TO_INDEX:
            raise ValueError(f"Unsupported reasoning_effort {level!r}; expected one of {EFFORT_LEVELS}")

    def _clamp(self, level: EffortLevel) -> EffortLevel:
        lo = _EFFORT_TO_INDEX[self.min_effort]
        hi = _EFFORT_TO_INDEX[self.max_effort]
        idx = min(max(_EFFORT_TO_INDEX[level], lo), hi)
        return EFFORT_LEVELS[idx]

    def _clamp_index(self, idx: int) -> EffortLevel:
        lo = _EFFORT_TO_INDEX[self.min_effort]
        hi = _EFFORT_TO_INDEX[self.max_effort]
        return EFFORT_LEVELS[min(max(idx, lo), hi)]

    def reset(self) -> None:
        """Reset router state cleanly back to ``base_effort``."""
        self.current_effort = (
            self.fixed_effort if self.fixed_effort is not None else self.base_effort
        )
        self.consecutive_errors = 0
        self.consecutive_successes = 0
        self.history.clear()
        self._turn_counter = 0

    def classify_task_baseline(
        self,
        *,
        user_prompt: str = "",
        last_tool_names: Sequence[str] = (),
        planned_tool_count: int = 0,
        is_readonly_mode: bool = False,
    ) -> tuple[EffortLevel, str]:
        """Classify the non-error baseline effort for a turn (``low`` vs ``medium``)."""
        if is_readonly_mode:
            return self._clamp("low"), "readonly_subagent_low"

        if any(name.strip() in MUTATING_TOOL_DENYLIST for name in last_tool_names):
            return self._clamp("medium"), "code_edit_tool_medium"

        if planned_tool_count >= 2:
            return self._clamp("medium"), "multi_tool_planning_medium"

        prompt = _FILE_PATH_RE.sub(" ", user_prompt).strip()
        if prompt:
            if _EDIT_PLAN_RE.search(prompt):
                return self._clamp("medium"), "code_edit_prompt_medium"
            if _ROUTINE_LOOKUP_RE.search(prompt):
                return self._clamp("low"), "routine_lookup_low"

        if last_tool_names and all(name.strip() not in MUTATING_TOOL_DENYLIST for name in last_tool_names):
            return self._clamp("low"), "routine_readonly_tools_low"

        return self.base_effort, "baseline_default"

    def select_effort(
        self,
        *,
        turn_index: int | None = None,
        user_prompt: str = "",
        last_tool_names: Sequence[str] = (),
        last_tool_errors: int = 0,
        last_test_failed: bool = False,
        repeated_retry: bool = False,
        planned_tool_count: int = 0,
        is_readonly_mode: bool = False,
    ) -> EffortLevel:
        """Select ``reasoning_effort`` for the upcoming turn and record the decision."""
        self._turn_counter += 1
        turn_num = turn_index if turn_index is not None else self._turn_counter

        if self.fixed_effort is not None:
            chosen = self.fixed_effort
            reason = "fixed_override"
            self.current_effort = chosen
            self.history.append(
                EffortDecision(
                    turn=turn_num,
                    effort=chosen,
                    reason=reason,
                    consecutive_errors=self.consecutive_errors,
                    consecutive_successes=self.consecutive_successes,
                )
            )
            return chosen

        had_failure = (last_tool_errors > 0) or last_test_failed or repeated_retry

        if had_failure:
            self.consecutive_errors += 1
            self.consecutive_successes = 0
            cur_idx = _EFFORT_TO_INDEX[self.current_effort]
            if self.consecutive_errors >= 2 or repeated_retry:
                target_idx = max(3, cur_idx + 1)
                reason = "repeated_error_retry_xhigh"
            else:
                target_idx = max(2, cur_idx + 1)
                reason = "test_failure_high" if last_test_failed else "tool_error_recovery_high"
            chosen = self._clamp_index(target_idx)
        else:
            baseline, base_reason = self.classify_task_baseline(
                user_prompt=user_prompt,
                last_tool_names=last_tool_names,
                planned_tool_count=planned_tool_count,
                is_readonly_mode=is_readonly_mode,
            )
            base_idx = _EFFORT_TO_INDEX[baseline]
            cur_idx = _EFFORT_TO_INDEX[self.current_effort]

            # If we had prior failures or were elevated above baseline, de-escalate smoothly by 1 tier
            if self.consecutive_errors > 0:
                self.consecutive_errors = 0
                self.consecutive_successes = 1
                next_idx = max(base_idx, cur_idx - 1)
                chosen = self._clamp_index(next_idx)
                reason = (
                    "smooth_recovery_deescalation"
                    if next_idx > base_idx
                    else f"recovered_to_{chosen}"
                )
            elif cur_idx > base_idx:
                self.consecutive_successes += 1
                next_idx = max(base_idx, cur_idx - 1)
                chosen = self._clamp_index(next_idx)
                reason = (
                    "smooth_deescalation"
                    if next_idx > base_idx
                    else f"deescalated_to_{chosen}"
                )
            else:
                self.consecutive_successes += 1
                chosen = baseline
                reason = base_reason

        self.current_effort = chosen
        self.history.append(
            EffortDecision(
                turn=turn_num,
                effort=chosen,
                reason=reason,
                consecutive_errors=self.consecutive_errors,
                consecutive_successes=self.consecutive_successes,
            )
        )
        return chosen

    def record_turn_outcome(
        self,
        *,
        tool_names: Sequence[str] = (),
        error_count: int = 0,
        test_failed: bool = False,
        repeated_retry: bool = False,
        planned_tool_count: int = 0,
        user_prompt: str = "",
        is_readonly_mode: bool = False,
    ) -> EffortLevel:
        """Convenience alias to compute the next turn's effort directly from the completed turn outcome."""
        return self.select_effort(
            user_prompt=user_prompt,
            last_tool_names=tool_names,
            last_tool_errors=error_count,
            last_test_failed=test_failed,
            repeated_retry=repeated_retry,
            planned_tool_count=planned_tool_count,
            is_readonly_mode=is_readonly_mode,
        )

    @property
    def last_decision(self) -> EffortDecision | None:
        return self.history[-1] if self.history else None


# ---------------------------------------------------------------------------
# Telemetry & Run Result Contracts
# ---------------------------------------------------------------------------


@dataclass
class ToolExecutionRecord:
    """Telemetry and output record for a single tool invocation."""

    tool_call_id: str
    name: str
    arguments: dict[str, Any]
    output: str
    is_error: bool = False
    error: str | None = None
    exec_ms: float = 0.0
    from_prefetch: bool = False
    prefetch_saved_ms: float = 0.0
    readonly: bool = False
    raw_arguments: str = ""
    test_failed: bool = False
    repaired_args: bool = False
    deduplicated: bool = False
    coerced_args: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_call_id": self.tool_call_id,
            "name": self.name,
            "arguments": self.arguments,
            "output_preview": self.output[:300],
            "is_error": self.is_error,
            "error": self.error,
            "exec_ms": round(self.exec_ms, 2),
            "from_prefetch": self.from_prefetch,
            "prefetch_saved_ms": round(self.prefetch_saved_ms, 2),
            "readonly": self.readonly,
            "test_failed": self.test_failed,
            "repaired_args": self.repaired_args,
            "deduplicated": self.deduplicated,
            "coerced_args": dict(self.coerced_args),
        }


@dataclass
class TurnTelemetry:
    """Per-turn performance, prefix cache, effort routing, and tool execution telemetry."""

    turn: int
    effort: EffortLevel
    effort_reason: str
    ttft_ms: float
    total_ms: float
    decode_tok_s: float
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    prefix_hit_rate: float
    tool_calls_executed: int = 0
    tool_errors: int = 0
    prefetch_dispatched: int = 0
    prefetch_hits: int = 0
    prefetch_saved_ms: float = 0.0
    repaired_tool_calls: int = 0
    deduplicated_readonly_calls: int = 0
    finish_reason: str = "stop"
    content: str = ""
    reasoning_content: str = ""
    tool_records: list[ToolExecutionRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn": self.turn,
            "effort": self.effort,
            "effort_reason": self.effort_reason,
            "ttft_ms": round(self.ttft_ms, 2),
            "total_ms": round(self.total_ms, 2),
            "decode_tok_s": round(self.decode_tok_s, 2),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cached_tokens": self.cached_tokens,
            "prefix_hit_rate": round(self.prefix_hit_rate, 4),
            "tool_calls_executed": self.tool_calls_executed,
            "tool_errors": self.tool_errors,
            "prefetch_dispatched": self.prefetch_dispatched,
            "prefetch_hits": self.prefetch_hits,
            "prefetch_saved_ms": round(self.prefetch_saved_ms, 2),
            "repaired_tool_calls": self.repaired_tool_calls,
            "deduplicated_readonly_calls": self.deduplicated_readonly_calls,
            "finish_reason": self.finish_reason,
            "tool_records": [r.to_dict() for r in self.tool_records],
        }


@dataclass
class AgentRunResult:
    """Rich session result and aggregated telemetry returned by ``SGAgent.run()``."""

    final_answer: str
    transcript: list[dict[str, Any]]
    turns: list[TurnTelemetry]
    model: str
    success: bool = True
    stop_reason: str = "completed"
    error: str | None = None
    total_wall_clock_ms: float = 0.0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_cached_tokens: int = 0
    mean_prefix_hit_rate: float = 0.0
    warm_prefix_hit_rate: float = 0.0
    mean_ttft_ms: float = 0.0
    mean_decode_tok_s: float = 0.0
    total_tool_calls_executed: int = 0
    total_tool_errors: int = 0
    total_prefetch_hits: int = 0
    total_prefetch_saved_ms: float = 0.0
    repaired_tool_calls: int = 0
    deduplicated_readonly_calls: int = 0
    server_telemetry: dict[str, Any] | None = None
    rag_lookups: int = 0
    rag_hits: int = 0
    rag_no_match: int = 0
    rag_latency_ms: float = 0.0
    b8_escalations: int = 0
    b8_revisions: int = 0
    b8_short_circuits: int = 0
    sleep_episodes_recorded: int = 0
    agent_id: str = "main"
    task: str = ""
    subagent_results: list[AgentRunResult] = field(default_factory=list)

    @property
    def effort(self) -> EffortLevel:
        return self.turns[-1].effort if self.turns else "low"

    @property
    def ttft_ms(self) -> float:
        return self.mean_ttft_ms

    @property
    def decode_tok_s(self) -> float:
        return self.mean_decode_tok_s

    @property
    def prompt_tokens(self) -> int:
        return self.total_prompt_tokens

    @property
    def cached_tokens(self) -> int:
        return self.total_cached_tokens

    @property
    def prefix_hit_rate(self) -> float:
        return self.mean_prefix_hit_rate

    @property
    def tool_calls_executed(self) -> int:
        return self.total_tool_calls_executed

    @property
    def prefetch_hits(self) -> int:
        return self.total_prefetch_hits

    @property
    def prefetch_saved_ms(self) -> float:
        return self.total_prefetch_saved_ms

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "task": self.task,
            "model": self.model,
            "success": self.success,
            "stop_reason": self.stop_reason,
            "error": self.error,
            "final_answer": self.final_answer,
            "num_turns": len(self.turns),
            "total_wall_clock_ms": round(self.total_wall_clock_ms, 2),
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_cached_tokens": self.total_cached_tokens,
            "mean_prefix_hit_rate": round(self.mean_prefix_hit_rate, 4),
            "warm_prefix_hit_rate": round(self.warm_prefix_hit_rate, 4),
            "mean_ttft_ms": round(self.mean_ttft_ms, 2),
            "mean_decode_tok_s": round(self.mean_decode_tok_s, 2),
            "total_tool_calls_executed": self.total_tool_calls_executed,
            "total_tool_errors": self.total_tool_errors,
            "total_prefetch_hits": self.total_prefetch_hits,
            "total_prefetch_saved_ms": round(self.total_prefetch_saved_ms, 2),
            "repaired_tool_calls": self.repaired_tool_calls,
            "deduplicated_readonly_calls": self.deduplicated_readonly_calls,
            "rag_lookups": self.rag_lookups,
            "rag_hits": self.rag_hits,
            "rag_no_match": self.rag_no_match,
            "rag_latency_ms": round(self.rag_latency_ms, 3),
            "b8_escalations": self.b8_escalations,
            "b8_revisions": self.b8_revisions,
            "b8_short_circuits": self.b8_short_circuits,
            "sleep_episodes_recorded": self.sleep_episodes_recorded,
            "turns": [t.to_dict() for t in self.turns],
        }


# ---------------------------------------------------------------------------
# Live-Streaming ASGI Transport (Subclass of httpx.ASGITransport)
# ---------------------------------------------------------------------------


class _QueueAsyncByteStream(httpx.AsyncByteStream):
    """Yields ASGI body chunks incrementally from an ``asyncio.Queue`` as the app produces them."""

    def __init__(
        self,
        queue: asyncio.Queue[bytes | BaseException | None],
        app_task: asyncio.Task[None],
        disconnect_event: asyncio.Event,
    ) -> None:
        self._queue = queue
        self._app_task = app_task
        self._disconnect_event = disconnect_event
        self._closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        try:
            while True:
                item = await self._queue.get()
                if item is None:
                    break
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            await self.aclose()

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._disconnect_event.set()
        if not self._app_task.done():
            try:
                await asyncio.wait_for(self._app_task, timeout=2.0)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                self._app_task.cancel()
                try:
                    await self._app_task
                except BaseException:  # noqa: BLE001
                    pass
        else:
            # Consume any already-stored task exception cleanly
            try:
                self._app_task.result()
            except BaseException:  # noqa: BLE001
                pass


class StreamingASGITransport(httpx.ASGITransport):
    """Live-streaming subclass of ``httpx.ASGITransport``.

    Stock ``httpx.ASGITransport`` buffers the entire ASGI response before returning; this subclass
    streams every ``http.response.body`` chunk live over an ``asyncio.Queue`` so mid-stream
    speculative read-only tool prefetching and TUI token rendering overlap genuinely with ongoing
    FastAPI SSE token generation in-process.
    """

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        assert isinstance(request.stream, httpx.AsyncByteStream)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": request.method,
            "headers": [(k.lower(), v) for (k, v) in request.headers.raw],
            "scheme": request.url.scheme,
            "path": request.url.path,
            "raw_path": request.url.raw_path.split(b"?")[0],
            "query_string": request.url.query,
            "server": (request.url.host, request.url.port),
            "client": self.client,
            "root_path": self.root_path,
        }

        request_body_chunks = request.stream.__aiter__()
        request_complete = False
        disconnect_event = asyncio.Event()
        start_event = asyncio.Event()
        chunk_queue: asyncio.Queue[bytes | BaseException | None] = asyncio.Queue()

        status_code: int | None = None
        response_headers: list[tuple[bytes, bytes]] | None = None
        start_error: BaseException | None = None
        stream_finished = False

        async def receive() -> dict[str, Any]:
            nonlocal request_complete
            if request_complete:
                await disconnect_event.wait()
                return {"type": "http.disconnect"}
            try:
                body = await request_body_chunks.__anext__()
            except StopAsyncIteration:
                request_complete = True
                return {"type": "http.request", "body": b"", "more_body": False}
            return {"type": "http.request", "body": body, "more_body": True}

        async def send(message: typing.MutableMapping[str, Any]) -> None:
            nonlocal status_code, response_headers, stream_finished
            msg_type = message["type"]
            if msg_type == "http.response.start":
                status_code = int(message["status"])
                response_headers = list(message.get("headers", []))
                start_event.set()
            elif msg_type == "http.response.body":
                body = bytes(message.get("body", b""))
                more_body = bool(message.get("more_body", False))
                if body and request.method != "HEAD":
                    chunk_queue.put_nowait(body)
                if not more_body and not stream_finished:
                    stream_finished = True
                    disconnect_event.set()
                    chunk_queue.put_nowait(None)

        async def _run_app() -> None:
            nonlocal start_error, status_code, response_headers, stream_finished
            try:
                await self.app(scope, receive, send)  # type: ignore[arg-type]
            except BaseException as exc:  # noqa: BLE001
                if not start_event.is_set():
                    if self.raise_app_exceptions:
                        start_error = exc
                    else:
                        status_code = 500
                        response_headers = []
                    start_event.set()
                elif self.raise_app_exceptions and not stream_finished:
                    stream_finished = True
                    chunk_queue.put_nowait(exc)
            finally:
                disconnect_event.set()
                if not stream_finished:
                    stream_finished = True
                    chunk_queue.put_nowait(None)

        app_task = asyncio.create_task(_run_app())
        await start_event.wait()

        if start_error is not None:
            raise start_error

        assert status_code is not None
        assert response_headers is not None
        stream = _QueueAsyncByteStream(chunk_queue, app_task, disconnect_event)
        return httpx.Response(status_code, headers=response_headers, stream=stream)


# ---------------------------------------------------------------------------
# Duck-Typed Tool Dispatcher & Normalization Helpers
# ---------------------------------------------------------------------------


def _serialize_tool_output(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list, tuple, int, float, bool)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    for attr in ("to_message_content", "to_json", "to_dict"):
        method = getattr(value, attr, None)
        if callable(method):
            res = method()
            return res if isinstance(res, str) else json.dumps(res, ensure_ascii=False, default=str)
    return str(value)


_SHELL_TEST_TOOLS: frozenset[str] = frozenset(
    {
        "run_shell",
        "run_command",
        "execute_command",
        "bash",
        "shell",
        "exec",
        "terminal",
        "pytest",
        "run_tests",
    }
)


def _normalize_tool_result(
    raw: Any,
    *,
    tool_name: str | None = None,
) -> tuple[str, bool, str | None, bool]:
    """Normalize arbitrary tool outputs into ``(content_str, is_error, error_msg, test_failed)``."""
    # Unwrap ToolRegistry._PrefetchedExecution wrapper if prefetcher was registered by ToolRegistry
    if hasattr(raw, "result") and hasattr(raw, "executed_args"):
        raw = raw.result

    is_error = False
    error_msg: str | None = None
    content_obj: Any = raw

    if isinstance(raw, dict):
        if raw.get("ok") is False or raw.get("success") is False or raw.get("is_error") is True:
            is_error = True
        if raw.get("error"):
            is_error = True
            error_msg = str(raw["error"])
        rc = raw.get("returncode", raw.get("exit_code"))
        if isinstance(rc, int) and rc != 0:
            is_error = True
            error_msg = error_msg or f"non-zero exit code {rc}"
    elif not isinstance(raw, (str, bytes, int, float, bool, list, tuple, type(None))):
        # Duck-typed ToolResult object from sg_infer.harness.tools
        if getattr(raw, "is_error", False) or getattr(raw, "ok", True) is False or getattr(raw, "success", True) is False:
            is_error = True
        if getattr(raw, "error", None):
            is_error = True
            error_msg = str(getattr(raw, "error"))
        for attr in ("output", "content", "value", "text", "result"):
            if hasattr(raw, attr):
                val = getattr(raw, attr)
                if val is not None:
                    content_obj = val
                    break

    content_str = _serialize_tool_output(content_obj)
    if is_error and not content_str and error_msg:
        content_str = json.dumps({"ok": False, "error": error_msg})

    # Only scan shell/test tool outputs for test failure markers (avoid false positives when
    # read_file/grep_search return Python source code containing "raise ValueError" etc.).
    check_test_re = tool_name is None or tool_name.strip() in _SHELL_TEST_TOOLS
    test_failed = bool(_TEST_FAILURE_RE.search(content_str)) if check_test_re else False
    if test_failed and not is_error:
        # Surface failing test runs as errors for EffortRouter escalation
        is_error = True
        error_msg = error_msg or "test_failure_detected"

    return content_str, is_error, error_msg, test_failed


def _parse_json_arguments_with_repair(
    raw_args: str | dict[str, Any],
) -> tuple[dict[str, Any] | None, str | None, bool]:
    """Parse tool arguments safely with deterministic repair, returning ``(args, error, repaired)``."""
    if isinstance(raw_args, dict):
        return dict(raw_args), None, False
    if not isinstance(raw_args, str):
        return None, f"Tool arguments must be a JSON object, got {type(raw_args).__name__}", False
    text = raw_args.strip()
    if not text:
        return {}, None, False
    repaired_dict, was_repaired = repair_tool_call_json(text)
    if repaired_dict is not None:
        return repaired_dict, None, was_repaired
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, f"Malformed JSON tool arguments: {exc}", False
    if not isinstance(parsed, dict):
        return None, f"Tool arguments must be a JSON object, got {type(parsed).__name__}", False
    return parsed, None, False


def _parse_json_arguments(raw_args: str | dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """Parse tool arguments safely, returning ``(args_dict, error_message)``."""
    parsed, err, _ = _parse_json_arguments_with_repair(raw_args)
    return parsed, err


def _salvage_inline_tool_calls(
    content: str,
    *,
    turn_index: int = 1,
) -> list[dict[str, Any]]:
    """Salvage leaked inline tool calls across all 6 supported dialects.

    Returns normalized OpenAI-style tool call dicts in left-to-right appearance order. Unrepairably
    malformed blocks are skipped cleanly so downstream malformed-tag recovery triggers self-healing.
    """
    if not content:
        return []
    _, parsed = extract_universal_tool_calls(content, turn_index=turn_index)
    return [tc.to_openai_tool_call() for tc in parsed]


def _normalize_incoming_tool_calls(
    raw_tool_calls: Any,
    *,
    turn_index: int = 1,
) -> tuple[list[dict[str, Any]], set[str], set[str]]:
    """Normalize incoming OpenAI or flat dataclass/dict tool calls into OpenAI format.

    Returns ``(normalized_calls, repaired_call_ids, invalid_call_ids)``.
    """
    if not raw_tool_calls:
        return [], set(), set()

    normalized: list[dict[str, Any]] = []
    repaired_ids: set[str] = set()
    invalid_ids: set[str] = set()

    for idx, item in enumerate(raw_tool_calls):
        fn_obj = _read_attr_or_key(item, "function", default=None)
        tc_id = str(_read_attr_or_key(item, "id", default="") or f"call_{turn_index}_{idx}")
        parse_valid = _read_attr_or_key(item, "parse_valid", default=True)

        if fn_obj is not None:
            name = str(_read_attr_or_key(fn_obj, "name", default="") or "").strip()
            raw_args: Any = _read_attr_or_key(fn_obj, "arguments", default="{}")
        else:
            name = str(_read_attr_or_key(item, "name", default="") or "").strip()
            raw_arguments_field = _read_attr_or_key(item, "raw_arguments", default=None)
            arguments_field = _read_attr_or_key(item, "arguments", default=None)

            if parse_valid is False:
                if isinstance(raw_arguments_field, str) and raw_arguments_field.strip():
                    raw_args = raw_arguments_field
                elif isinstance(arguments_field, str) and arguments_field.strip():
                    raw_args = arguments_field
                else:
                    raw_args = ""
                    invalid_ids.add(tc_id)
            elif isinstance(arguments_field, dict):
                if (
                    not arguments_field
                    and isinstance(raw_arguments_field, str)
                    and raw_arguments_field.strip()
                    and raw_arguments_field.strip() != "{}"
                ):
                    raw_args = raw_arguments_field
                else:
                    raw_args = arguments_field
            elif isinstance(arguments_field, str):
                raw_args = arguments_field
            elif isinstance(raw_arguments_field, str):
                raw_args = raw_arguments_field
            else:
                raw_args = {}

        if tc_id in invalid_ids:
            args_str = raw_args if isinstance(raw_args, str) else ""
        elif isinstance(raw_args, dict):
            args_str = json.dumps(raw_args, sort_keys=True, separators=(",", ":"), default=str)
        elif isinstance(raw_args, str):
            parsed, parse_err, was_repaired = _parse_json_arguments_with_repair(raw_args)
            if parse_err is None and parsed is not None:
                if was_repaired:
                    repaired_ids.add(tc_id)
                    args_str = json.dumps(parsed, sort_keys=True, separators=(",", ":"), default=str)
                else:
                    args_str = raw_args.strip() or "{}"
            else:
                args_str = raw_args
        else:
            args_str = str(raw_args)
            invalid_ids.add(tc_id)

        normalized.append(
            {
                "id": tc_id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": args_str,
                },
            }
        )

    return normalized, repaired_ids, invalid_ids


def _canonical_args_json(arguments: dict[str, Any]) -> str:
    return json.dumps(arguments, sort_keys=True, separators=(",", ":"), default=str)


def _extract_requested_output_files(user_prompt: str) -> list[str]:
    """Return deduplicated output file paths explicitly requested to be written/saved/updated.

    Uses general-purpose verb + file-extension heuristics while ignoring read-only inspection
    questions (e.g., ``"Summarize README.md"``, ``"What does foo.py return?"``,
    ``"Generate a summary of README.md"``).
    """
    if not user_prompt or not user_prompt.strip():
        return []
    if _READONLY_PROMPT_GUARD_RE.search(user_prompt):
        return []

    cleaned = _URL_RE.sub(" ", user_prompt)
    matches = list(_FILE_WITH_EXT_RE.finditer(cleaned))
    if not matches:
        return []

    found: list[str] = []
    seen: set[str] = set()
    for m in matches:
        path_str = m.group("path")
        path_start = m.start("path")
        path_end = m.end("path")
        prefix = cleaned[:path_start]
        suffix = cleaned[path_end:]

        is_target = False
        if _EXPLICIT_OUTPUT_LABEL_BEFORE_FILE_RE.search(prefix[-60:]):
            is_target = True
        elif _PASSIVE_WRITE_AFTER_FILE_RE.search(suffix[:80]):
            is_target = True
        elif not _SOURCE_PREPOSITION_BEFORE_FILE_RE.search(prefix[-80:]):
            same_sentence_prefix = re.split(r"(?<=[.!?])\s+", prefix)[-1]
            for vm in _FILE_WRITE_VERB_RE.finditer(same_sentence_prefix):
                verb_prefix = same_sentence_prefix[: vm.start()]
                if _NON_IMPERATIVE_BEFORE_VERB_RE.search(verb_prefix):
                    continue
                if (
                    vm.group(0).lower() in ("fix", "write", "edit", "patch", "update")
                    and _NOUN_DETERMINER_BEFORE_VERB_RE.search(verb_prefix)
                ):
                    continue
                is_target = True
                break

        if is_target and path_str not in seen:
            seen.add(path_str)
            found.append(path_str)

    return found


def _prompt_requests_file_output(user_prompt: str) -> bool:
    """Return True when ``user_prompt`` explicitly asks to write/save/create/update a file on disk.

    Uses general-purpose verb + file-extension heuristics while ignoring read-only inspection
    questions (e.g., ``"Summarize README.md"``, ``"What does foo.py return?"``,
    ``"Generate a summary of README.md"``).
    """
    return bool(_extract_requested_output_files(user_prompt))


def _build_unsaved_file_nudge_message(user_prompt: str) -> str:
    """Build a crisp, direct unsaved-file nudge naming any requested output file path(s)."""
    targets = _extract_requested_output_files(user_prompt)
    if targets:
        file_list = ", ".join(f"`{path}`" for path in targets[:4])
        return (
            f"You have not saved the requested output file yet ({file_list}). "
            "Do not reply with prose — call `write_file` (or `edit_file` / any required "
            "action tool) now with the verified content before giving your final reply."
        )
    return _UNSAVED_FILE_NUDGE_MESSAGE


def _has_tool_named(tools: Sequence[dict[str, Any]], target_name: str) -> bool:
    """Return True if a tool with exact name ``target_name`` is present in ``tools``."""
    for schema in tools:
        fn = schema.get("function")
        name = str(fn.get("name", "")) if isinstance(fn, dict) else str(schema.get("name", ""))
        if name.strip() == target_name:
            return True
    return False


def _has_file_write_tool(tools: Sequence[dict[str, Any]]) -> bool:
    """Return True if at least one file-writing tool schema is available."""
    for schema in tools:
        fn = schema.get("function")
        name = str(fn.get("name", "")) if isinstance(fn, dict) else str(schema.get("name", ""))
        if name.strip() in _FILE_WRITE_TOOL_NAMES:
            return True
    return False


def _has_unclosed_json_tail(tail: str) -> bool:
    """Return True when ``tail`` after ``[TOOL_CALLS]`` is empty or cut off mid-JSON."""
    stripped = tail.strip()
    if not stripped:
        return True
    in_string = False
    escape = False
    brace_depth = 0
    bracket_depth = 0
    for ch in stripped:
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            brace_depth += 1
        elif ch == "}":
            brace_depth = max(0, brace_depth - 1)
        elif ch == "[":
            bracket_depth += 1
        elif ch == "]":
            bracket_depth = max(0, bracket_depth - 1)
    return in_string or brace_depth > 0 or bracket_depth > 0


def _has_truncated_tool_call(content: str, *, finish_reason: str = "") -> bool:
    """Return True when ``content`` contains an unclosed/truncated tool-call opener across dialects."""
    if not content:
        return False

    for opener_re, closer_re in _TRUNCATED_TOOL_CALL_OPENERS:
        matches = list(opener_re.finditer(content))
        if matches:
            tail = content[matches[-1].end() :]
            if not closer_re.search(tail):
                return True

    llama_matches = list(_LLAMA_TOOL_CALLS_OPENER_RE.finditer(content))
    if llama_matches:
        tail = content[llama_matches[-1].end() :]
        if finish_reason == "length" or _has_unclosed_json_tail(tail):
            return True

    return False


def _should_recover_truncated_tool_call(
    *,
    has_tool_calls: bool,
    content: str,
    finish_reason: str,
    remaining_turns: int,
    truncated_tool_call_retries: int,
    has_active_tools: bool,
    pending_abstain_guard: bool,
    rag_hits: int,
    reasoning: str = "",
    completion_tokens: int = 0,
) -> bool:
    """Return True when an unclosed/truncated tool call should trigger a 1-shot recovery nudge."""
    if (
        has_tool_calls
        or not has_active_tools
        or remaining_turns <= 0
        or truncated_tool_call_retries > 0
        or (pending_abstain_guard and rag_hits == 0)
    ):
        return False
    if _has_truncated_tool_call(content, finish_reason=finish_reason):
        return True
    # Also recover when an OpenAI/ASGI streaming server swallowed an unclosed tool block at max_tokens
    return (
        finish_reason == "length"
        and completion_tokens > 0
        and not content.strip()
        and not reasoning.strip()
    )


def _should_nudge_unsaved_file(
    *,
    is_final_answer_turn: bool,
    has_tool_calls: bool,
    turn_idx: int,
    turn_limit: int,
    enforce_requested_file_writes: bool,
    readonly_only: bool,
    pending_abstain_guard: bool,
    rag_hits: int,
    unsaved_file_nudges: int,
    mutating_write_succeeded: bool,
    tools: Sequence[dict[str, Any]],
    user_prompt: str,
    tool_choice: Any = None,
) -> bool:
    """Return True when the model replied with prose instead of writing a requested output file."""
    return (
        is_final_answer_turn
        and not has_tool_calls
        and turn_idx < turn_limit
        and enforce_requested_file_writes
        and not readonly_only
        and tool_choice != "none"
        and not (pending_abstain_guard and rag_hits == 0)
        and unsaved_file_nudges == 0
        and not mutating_write_succeeded
        and _has_file_write_tool(tools)
        and _prompt_requests_file_output(user_prompt)
    )


def _strip_stray_tool_call_artifacts(
    content: str,
    tool_calls: Sequence[dict[str, Any]],
) -> str:
    """Strip stray closing tool-call tags from ``content`` when valid ``tool_calls`` are present."""
    if not content or not tool_calls:
        return content
    if _OPENING_TOOL_CALL_TAG_RE.search(content):
        return content
    if not _STRAY_TOOL_CALL_CLOSE_TAG_RE.search(content):
        return content
    return _STRAY_TOOL_CALL_CLOSE_TAG_RE.sub("", content).strip()


def _extract_missing_path_key(rec: ToolExecutionRecord) -> str:
    for key in ("path", "file_path", "filepath", "directory", "root"):
        val = rec.arguments.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return _canonical_tool_signature(rec.name, rec.arguments)


def _invoke_callable_with_args(fn: Callable[..., Any], arguments: dict[str, Any]) -> Any:
    """Invoke a user-supplied tool handler supporting both ``fn(args_dict)`` and ``fn(**kwargs)``."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(dict(arguments))

    params = list(sig.parameters.values())
    if not params:
        return fn()

    # Check if the handler matches keyword arguments directly (e.g. def read_file(path: str))
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
    pos_or_kw = [
        p
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    kw_only = [p for p in params if p.kind == inspect.Parameter.KEYWORD_ONLY]

    # Single dict-convention parameter (e.g., fn(args: dict) or lambda a: ...)
    if len(pos_or_kw) == 1 and not kw_only and not has_var_kw:
        pname = pos_or_kw[0].name
        if pname in arguments:
            return fn(**{pname: arguments[pname]})
        return fn(dict(arguments))

    if has_var_kw or (arguments and set(arguments).issubset({p.name for p in pos_or_kw + kw_only})):
        return fn(**arguments)

    return fn(dict(arguments))


def _canonical_tool_signature(name: str, arguments: dict[str, Any]) -> str:
    return f"{name}:{json.dumps(arguments, sort_keys=True, separators=(',', ':'), default=str)}"


def _builtin_list_dir(args: dict[str, Any], root_dir: Path | None = None) -> dict[str, Any]:
    raw_path = str(args.get("path") or ".")
    p = Path(raw_path).expanduser()
    if root_dir is not None and not p.is_absolute():
        p = root_dir / p
    p = p.resolve()
    if root_dir is not None and not p.is_relative_to(root_dir):
        return {"ok": False, "error": f"path escapes workspace root ({root_dir}): {p}"}
    if not p.exists():
        return {"ok": False, "error": f"directory not found: {p}"}
    if not p.is_dir():
        return {"ok": False, "error": f"path is not a directory: {p}"}
    max_entries = int(args.get("max_entries", 100))
    entries = sorted(p.iterdir(), key=lambda entry: entry.name)
    shown = [
        {"name": e.name, "type": "dir" if e.is_dir() else "file"}
        for e in entries[: max(1, max_entries)]
    ]
    return {"path": str(p), "total": len(entries), "entries": shown}


_BUILTIN_READONLY_NAMES: frozenset[str] = DEFAULT_READONLY_ALLOWLIST | frozenset({"list_dir"})


class _ToolDispatcher:
    """Unified duck-typed tool dispatcher supporting ToolRegistry, callable dicts, and safe defaults."""

    def __init__(
        self,
        *,
        tool_registry: Any | None = None,
        executors: dict[str, Callable[..., Any]] | None = None,
        tools: Sequence[dict[str, Any]] | None = None,
        workspace_root: Path | None = None,
        readonly_only: bool = False,
        readonly_names: Sequence[str] | None = None,
    ) -> None:
        self.tool_registry = tool_registry
        self.executors: dict[str, Callable[..., Any]] = dict(executors or {})
        self.workspace_root = workspace_root
        self.readonly_only = bool(readonly_only)
        self._explicit_readonly: set[str] = set(readonly_names or ())

        # Built-in safe local read-only defaults when neither registry nor executors provided
        self._builtin_handlers: dict[str, Callable[[dict[str, Any]], Any]] = {
            "read_file": lambda a: _builtin_read_file(a, self.workspace_root),
            "list_dir": lambda a: _builtin_list_dir(a, self.workspace_root),
            "glob_files": lambda a: _builtin_glob_files(a, self.workspace_root),
            "grep_search": lambda a: _builtin_grep_search(a, self.workspace_root),
            "stat_path": lambda a: _builtin_stat_path(a, self.workspace_root),
        }

        self.schemas: list[dict[str, Any]] = self._resolve_schemas(tools)
        self._param_schemas: dict[str, dict[str, Any]] = self._index_param_schemas(self.schemas)

    @staticmethod
    def _index_param_schemas(schemas: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        indexed: dict[str, dict[str, Any]] = {}
        for schema in schemas:
            fn = schema.get("function") if isinstance(schema.get("function"), dict) else schema
            name = str(fn.get("name", "")).strip()
            params = fn.get("parameters")
            if name and isinstance(params, dict):
                indexed[name] = params
        return indexed

    def get_parameter_schema(self, name: str) -> dict[str, Any] | None:
        norm = name.strip()
        if norm in self._param_schemas:
            return self._param_schemas[norm]
        if self.tool_registry is not None:
            get_spec = getattr(self.tool_registry, "get", None)
            if callable(get_spec):
                try:
                    spec = get_spec(norm)
                    if spec is not None and isinstance(getattr(spec, "parameters", None), dict):
                        return spec.parameters
                except Exception:  # noqa: BLE001
                    pass
        return None

    def coerce_arguments(self, name: str, raw_args: Any) -> CoercionResult:
        """Apply schema-aware alias resolution, strict type coercion, and validation when schema exists."""
        norm = name.strip()
        schema = self.get_parameter_schema(norm)
        return coerce_and_validate_arguments(norm, raw_args, schema)

    def _resolve_schemas(self, explicit_tools: Sequence[dict[str, Any]] | None) -> list[dict[str, Any]]:
        if explicit_tools is not None:
            return self._sort_schemas(list(explicit_tools))

        if self.tool_registry is not None:
            for attr in (
                "openai_schemas",
                "to_openai_tools",
                "get_openai_tools",
                "openai_tool_schemas",
                "schemas",
                "list_schemas",
            ):
                member = getattr(self.tool_registry, attr, None)
                if callable(member):
                    res = member()
                    if isinstance(res, list):
                        return self._sort_schemas(res)
                elif isinstance(member, list):
                    return self._sort_schemas(member)

        if self.executors:
            schemas: list[dict[str, Any]] = []
            builtin_by_name = {
                t["function"]["name"]: t for t in DEFAULT_READONLY_TOOL_SCHEMAS
            }
            for name, fn in sorted(self.executors.items()):
                if name in builtin_by_name:
                    schemas.append(copy.deepcopy(builtin_by_name[name]))
                else:
                    doc = (inspect.getdoc(fn) or f"Execute tool {name}.").splitlines()[0]
                    schemas.append(
                        {
                            "type": "function",
                            "function": {
                                "name": name,
                                "description": doc,
                                "parameters": {"type": "object", "properties": {}},
                            },
                        }
                    )
            return self._sort_schemas(schemas)

        return self._sort_schemas(copy.deepcopy(DEFAULT_READONLY_TOOL_SCHEMAS))

    @staticmethod
    def _sort_schemas(schemas: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Sort tool schemas deterministically so RadixPrefixCache never misses due to ordering jitter."""
        def _key(schema: dict[str, Any]) -> str:
            if "function" in schema and isinstance(schema["function"], dict):
                return str(schema["function"].get("name", ""))
            return str(schema.get("name", ""))

        return sorted(schemas, key=_key)

    def is_readonly(self, name: str) -> bool:
        norm = name.strip()
        if norm in MUTATING_TOOL_DENYLIST:
            return False
        if norm in self._explicit_readonly:
            return True
        if self.tool_registry is not None:
            get_spec = getattr(self.tool_registry, "get", None)
            if callable(get_spec):
                try:
                    spec = get_spec(norm)
                    if spec is not None and hasattr(spec, "read_only"):
                        return bool(spec.read_only)
                except Exception:  # noqa: BLE001
                    pass
            for attr in ("is_readonly", "is_read_only"):
                fn = getattr(self.tool_registry, attr, None)
                if callable(fn):
                    try:
                        return bool(fn(norm))
                    except Exception:  # noqa: BLE001
                        pass
            for attr in ("readonly_names", "read_only_tools", "readonly_tools"):
                member = getattr(self.tool_registry, attr, None)
                vals = member() if callable(member) else member
                if isinstance(vals, (set, frozenset, list, tuple)):
                    return norm in vals
        return norm in _BUILTIN_READONLY_NAMES

    def readonly_allowlist(self) -> frozenset[str]:
        """Collect all verified read-only tool names eligible for speculative prefetching."""
        allowed = set(_BUILTIN_READONLY_NAMES)
        allowed.update(self._explicit_readonly)
        for schema in self.schemas:
            fn_name = (
                schema.get("function", {}).get("name")
                if isinstance(schema.get("function"), dict)
                else schema.get("name")
            )
            if fn_name and self.is_readonly(str(fn_name)):
                allowed.add(str(fn_name))
        for name in self.executors:
            if self.is_readonly(name):
                allowed.add(name)
        allowed -= set(MUTATING_TOOL_DENYLIST)
        return frozenset(allowed)

    def build_prefetch_handlers(self) -> dict[str, Callable[[dict[str, Any]], Any]]:
        """Build sync read-only handlers for ``SpeculativeToolPrefetcher``."""
        handlers: dict[str, Callable[[dict[str, Any]], Any]] = {}
        allowlist = self.readonly_allowlist()

        for name in allowlist:
            if name in self.executors:
                fn = self.executors[name]
                if not inspect.iscoroutinefunction(fn):
                    handlers[name] = lambda args, _fn=fn: _invoke_callable_with_args(_fn, args)
            elif self.tool_registry is not None:
                reg_exec = self._registry_executor_fn()
                if reg_exec is not None and not inspect.iscoroutinefunction(reg_exec):
                    handlers[name] = (
                        lambda args, _n=name, _ex=reg_exec: _invoke_registry_execute(_ex, _n, args)
                    )
            elif name in self._builtin_handlers:
                handlers[name] = self._builtin_handlers[name]

        return handlers

    def _registry_executor_fn(self) -> Callable[..., Any] | None:
        if self.tool_registry is None:
            return None
        for attr in ("execute", "call", "invoke", "run", "dispatch"):
            fn = getattr(self.tool_registry, attr, None)
            if callable(fn):
                return fn
        return None

    @staticmethod
    def _normalize_and_validate_write_args(
        name: str,
        arguments: dict[str, Any],
    ) -> tuple[dict[str, Any], str | None, str | None]:
        """Normalize and syntax-validate ``write_file`` payloads before dispatching to ANY executor.

        Applies uniformly across built-in ``ToolRegistry``, custom ``executors``, and external
        sandbox/MCP proxies so invalid ``.json``/``.py`` files are rejected before touching disk.
        Returns ``(effective_args, normalization_tag_or_None, syntax_error_or_None)``.
        """
        if name not in _PREWRITE_SYNTAX_GUARD_TOOLS:
            return arguments, None, None

        effective = dict(arguments)
        norm_tag: str | None = None

        path_key = (
            "path"
            if "path" in effective
            else ("file_path" if "file_path" in effective else None)
        )
        content_key = "content" if "content" in effective else None

        # Defense-in-depth for custom write_file executors without an explicit parameter schema:
        # coerce dict/list content directly to valid double-quoted JSON (never Python str(dict)!).
        if content_key is not None and isinstance(effective[content_key], (dict, list)):
            try:
                effective[content_key] = json.dumps(
                    effective[content_key], indent=2, ensure_ascii=False
                )
                norm_tag = f"type:{type(arguments[content_key]).__name__}->json_str"
            except (TypeError, ValueError):
                pass

        if effective.get("validate_syntax", True) is False:
            return effective, norm_tag, None

        raw_path = effective.get(path_key) if path_key is not None else None
        raw_content = effective.get(content_key) if content_key is not None else None
        if not isinstance(raw_path, str) or not raw_path.strip() or not isinstance(raw_content, str):
            return effective, norm_tag, None

        normalized_content, content_norm_tag = normalize_file_content_for_write(
            raw_path, raw_content
        )
        if content_norm_tag is not None:
            effective[content_key] = normalized_content
            norm_tag = f"{norm_tag}+{content_norm_tag}" if norm_tag else content_norm_tag

        syn_error = validate_file_content_syntax(raw_path, effective[content_key], action="Write")
        return effective, norm_tag, syn_error

    async def execute(self, name: str, arguments: dict[str, Any], *, tool_call_id: str = "call_0") -> Any:
        norm = name.strip()
        if self.readonly_only and not self.is_readonly(norm):
            return {
                "ok": False,
                "error": (
                    f"Read-only subagent is not permitted to execute mutating tool {norm!r}. "
                    "Use only read-only inspection tools."
                ),
            }

        coercion = self.coerce_arguments(norm, arguments)
        if not coercion.ok:
            return {"ok": False, "error": coercion.error or f"Invalid arguments for {norm!r}"}
        effective_args = coercion.arguments

        effective_args, _norm_tag, syn_error = self._normalize_and_validate_write_args(
            norm, effective_args
        )
        if syn_error is not None:
            target_path = str(effective_args.get("path") or effective_args.get("file_path") or "")
            ext = Path(target_path.strip()).suffix.lower()
            err_code = "json_syntax_error" if ext == ".json" else "syntax_error"
            return {
                "ok": False,
                "error": syn_error,
                "error_code": err_code,
                "path": target_path,
            }

        if norm in self.executors:
            fn = self.executors[norm]
            if inspect.iscoroutinefunction(fn):
                return (
                    await fn(**effective_args)
                    if _accepts_kwargs(fn, effective_args)
                    else await fn(dict(effective_args))
                )
            return await asyncio.to_thread(_invoke_callable_with_args, fn, dict(effective_args))

        reg_exec = self._registry_executor_fn()
        if reg_exec is not None:
            if inspect.iscoroutinefunction(reg_exec):
                if _expects_tool_call_result(reg_exec):
                    return await reg_exec(
                        ToolCallResult(id=tool_call_id, name=norm, arguments=dict(effective_args))
                    )
                return await reg_exec(norm, dict(effective_args))
            return await asyncio.to_thread(
                _invoke_registry_execute, reg_exec, norm, dict(effective_args), tool_call_id
            )

        if norm in self._builtin_handlers:
            return await asyncio.to_thread(self._builtin_handlers[norm], dict(effective_args))

        return {"ok": False, "error": f"Unknown tool {norm!r}"}


def _expects_tool_call_result(fn: Callable[..., Any]) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    params = list(sig.parameters.values())
    return bool(params) and params[0].name == "tool_call"


def _invoke_registry_execute(
    reg_exec: Callable[..., Any],
    name: str,
    arguments: dict[str, Any],
    tool_call_id: str = "call_0",
) -> Any:
    if _expects_tool_call_result(reg_exec):
        return reg_exec(ToolCallResult(id=tool_call_id, name=name, arguments=dict(arguments)))
    return reg_exec(name, dict(arguments))


def _accepts_kwargs(fn: Callable[..., Any], arguments: dict[str, Any]) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    params = list(sig.parameters.values())
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params):
        return True
    names = {p.name for p in params}
    return bool(arguments) and set(arguments).issubset(names)


def _extract_memory_context_text(memory_skills: Any | None) -> str:
    if memory_skills is None:
        return ""
    if isinstance(memory_skills, str):
        return memory_skills.strip()
    if isinstance(memory_skills, (list, tuple)):
        parts = [_extract_memory_context_text(item) for item in memory_skills]
        return "\n\n".join(p for p in parts if p)
    rendered_attr = getattr(memory_skills, "rendered", None)
    if isinstance(rendered_attr, str) and rendered_attr.strip():
        return rendered_attr.strip()
    for attr in (
        "snapshot_for_prefix",
        "format_compact_catalog",
        "render",
        "format_prompt",
        "format_context",
        "build_context",
        "get_system_prompt",
    ):
        fn = getattr(memory_skills, attr, None)
        if callable(fn):
            val = fn()
            if isinstance(val, str) and val.strip():
                return val.strip()
    return ""


def _try_load_optional_tool_registry(workspace_root: Path | None = None) -> Any | None:
    """Safely attempt lazy import of sibling ``sg_infer.harness.tools.ToolRegistry`` if present."""
    try:
        from sg_infer.harness import tools as tools_mod
    except Exception:  # noqa: BLE001
        return None
    reg_cls = getattr(tools_mod, "ToolRegistry", None)
    pol_cls = getattr(tools_mod, "ToolPolicy", None)
    if reg_cls is not None and pol_cls is not None:
        try:
            policy = pol_cls(workspace_root=workspace_root or Path.cwd())
            return reg_cls(policy)
        except Exception:  # noqa: BLE001
            pass
    factory = getattr(tools_mod, "create_default_registry", None) or getattr(
        tools_mod, "default_tool_registry", None
    )
    if callable(factory):
        try:
            return factory(workspace_root=workspace_root) if workspace_root is not None else factory()
        except Exception:  # noqa: BLE001
            return None
    return None


@dataclass(frozen=True)
class _RAGRouteOutcome:
    augmented_prompt: str
    used_lookup: bool
    query: str = ""
    matched: bool = False
    top_dense: float = 0.0
    top_bm25: float = 0.0
    latency_ms: float = 0.0
    abstained: bool = False
    evidence_block: str = ""


@dataclass(frozen=True)
class _RAGLookupOutcome:
    query: str
    matched: bool
    top_dense: float
    top_bm25: float
    latency_ms: float
    abstained: bool
    evidence_block: str


def _read_attr_or_key(obj: Any, *names: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        for name in names:
            if name in obj and obj[name] is not None:
                return obj[name]
        return default
    for name in names:
        val = getattr(obj, name, None)
        if val is not None:
            return val
    return default


def _format_failed_turn_draft(content: str, tool_records: Sequence[ToolExecutionRecord]) -> str:
    """Build a concise failing-turn draft snapshot (later scrubbed by EpisodicWakeBuffer)."""
    parts: list[str] = []
    if content.strip():
        parts.append(content.strip())
    for rec in tool_records:
        if rec.is_error or rec.test_failed:
            args_str = json.dumps(rec.arguments, ensure_ascii=False, sort_keys=True, default=str)
            err_preview = (rec.error or rec.output)[:400]
            parts.append(f"[failed_tool:{rec.name} args={args_str} error={err_preview}]")
    return "\n".join(parts) if parts else "(empty failed draft)"


# ---------------------------------------------------------------------------
# SGAgent — Autonomous Local-Model Agent Loop
# ---------------------------------------------------------------------------


class SGAgent:
    """Co-designed local-model autonomous agent loop for Apple Silicon ``sg-infer``.

    Features:
    - OpenAI SSE streaming against live HTTP (``http://127.0.0.1:8080/v1``) OR in-process FastAPI
      ASGI apps via ``StreamingASGITransport`` (subclass of ``httpx.ASGITransport``).
    - Mid-stream speculative read-only tool prefetching via ``SpeculativeToolPrefetcher``.
    - Adaptive per-turn ``reasoning_effort`` routing via ``AdaptiveEffortRouter``.
    - Parallel read-only tool dispatch, sequential mutating dispatch, and bounded self-healing
      error recovery on malformed arguments or failing commands/tests.
    - Strictly append-only conversation prefix preservation for ``RadixPrefixCache`` reuse.
    - Concurrent read-only subagent forking (``spawn_read_only_subagents``) sharing the parent's
      exact prefix messages against ``BatchScheduler``.
    """

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:8080/v1",
        app: Any | None = None,
        completion_fn: Callable[..., Any] | None = None,
        model: str = "muse-glimmer-1.5-30b",
        api_key: str = "sg-infer-local",
        system_prompt: str | None = None,
        tools: Sequence[dict[str, Any]] | None = None,
        tool_registry: Any | None = None,
        executors: dict[str, Callable[..., Any]] | None = None,
        prefix_context: Any | None = None,
        memory_skills: Any | None = None,
        workspace_root: str | Path | None = None,
        effort_router: AdaptiveEffortRouter | None = None,
        prefetcher: SpeculativeToolPrefetcher | None = None,
        max_turns: int = 12,
        max_consecutive_errors: int = 3,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        timeout_s: float = 120.0,
        readonly_only: bool = False,
        readonly_names: Sequence[str] | None = None,
        deduplicate_readonly_tools: bool = True,
        enforce_requested_file_writes: bool = True,
        on_event: EventCallback | None = None,
        agent_id: str = "main",
        initial_messages: Sequence[dict[str, Any]] | None = None,
        fetch_server_telemetry: bool = True,
        use_sibling_registry_if_available: bool = False,
        tool_router: DynamicToolRouter | None = None,
        rag_controller: SSDRAGController | None = None,
        b8_escalator: AdaptiveThinkPRMEscalator | None = None,
        deterministic_verifier: Callable[[str], tuple[bool, str]] | None = None,
        sleep_buffer: EpisodicWakeBuffer | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.app = app
        self.completion_fn = completion_fn
        self.model = model
        self.api_key = api_key
        self.workspace_root = (
            Path(workspace_root).expanduser().resolve() if workspace_root is not None else Path.cwd()
        )
        self.max_turns = max(1, int(max_turns))
        self.max_consecutive_errors = max(1, int(max_consecutive_errors))
        self.max_tokens = max(1, int(max_tokens))
        self.temperature = float(temperature)
        self.timeout_s = float(timeout_s)
        self.readonly_only = bool(readonly_only)
        self.deduplicate_readonly_tools = bool(deduplicate_readonly_tools)
        self.enforce_requested_file_writes = bool(enforce_requested_file_writes)
        self.on_event = on_event
        self.agent_id = agent_id
        self.fetch_server_telemetry = bool(fetch_server_telemetry) and (completion_fn is None)
        self.prefix_context = prefix_context
        self.memory_skills = memory_skills
        self.tool_router = tool_router
        self.last_retrieved_tool_names: list[str] = []
        self.rag_controller = rag_controller
        self.b8_escalator = b8_escalator
        self.deterministic_verifier = deterministic_verifier
        self.sleep_buffer = sleep_buffer
        self._readonly_seen: dict[tuple[str, str], int] = {}

        if tool_registry is None and executors is None and use_sibling_registry_if_available:
            tool_registry = _try_load_optional_tool_registry(self.workspace_root)

        self.dispatcher = _ToolDispatcher(
            tool_registry=tool_registry,
            executors=executors,
            tools=tools,
            workspace_root=self.workspace_root,
            readonly_only=self.readonly_only,
            readonly_names=readonly_names,
        )

        # Immutable Block 0 tool schemas for RadixPrefixCache stability:
        #   - When tool_router is None or len(tools) <= 12: ALL tools stay static in Block 0.
        #   - When tool_router activates on > 12 tools: ONLY pinned core tools live in Block 0,
        #     and extra BM25-retrieved tools are injected strictly at the message tail!
        self._block0_tools: list[dict[str, Any]] = (
            self.tool_router.pinned_core_tools(self.dispatcher.schemas)
            if (self.tool_router is not None and self.tool_router.should_route(self.dispatcher.schemas))
            else list(self.dispatcher.schemas)
        )

        self.effort_router = effort_router or AdaptiveEffortRouter(
            base_effort="low",
            fixed_effort="low" if self.readonly_only else None,
        )

        # Client-side mid-stream speculative read-only tool prefetcher
        self._owns_prefetcher = prefetcher is None
        if prefetcher is not None:
            self.prefetcher = prefetcher
        else:
            allowlist = self.dispatcher.readonly_allowlist()
            handlers = self.dispatcher.build_prefetch_handlers()
            self.prefetcher = SpeculativeToolPrefetcher(
                allowlist=allowlist,
                handlers=handlers,
                root_dir=self.workspace_root,
                max_workers=4,
            )

        # Compose static, immutable system prompt once at session start (for RadixPrefixCache)
        base_sys = system_prompt if system_prompt is not None else DEFAULT_AGENT_SYSTEM_PROMPT
        mem_block = _extract_memory_context_text(memory_skills)
        self.system_prompt = f"{base_sys}\n\n{mem_block}".strip() if mem_block else base_sys

        # Strictly append-only conversation transcript
        if initial_messages is not None:
            self.messages: list[dict[str, Any]] = copy.deepcopy(list(initial_messages))
        elif self.prefix_context is not None and hasattr(self.prefix_context, "build_messages"):
            self.messages = copy.deepcopy(list(self.prefix_context.build_messages()))
        else:
            self.messages = [{"role": "system", "content": self.system_prompt}]

        # Transport & URL resolution
        self._transport: httpx.ASGITransport | None = (
            StreamingASGITransport(app=self.app) if self.app is not None else None
        )
        self._client: httpx.AsyncClient | None = None

    @property
    def tools(self) -> list[dict[str, Any]]:
        return self.dispatcher.schemas

    @property
    def active_tools(self) -> list[dict[str, Any]]:
        """Immutable Block 0 tool schemas sent in every request (for 95%+ ``RadixPrefixCache`` hits)."""
        return self._block0_tools

    def _retrieve_tail_tools_block(self, user_prompt: str) -> tuple[str, list[str], float]:
        """Retrieve extra tools strictly for tail injection when ``tool_router`` activates (> 12 tools)."""
        if self.tool_router is None or not self.tool_router.should_route(self.dispatcher.schemas):
            return "", [], 0.0
        t0 = time.perf_counter()
        retrieved = self.tool_router.select_tail_tools(
            user_prompt,
            tools=self.dispatcher.schemas,
        )
        block = self.tool_router.format_retrieved_tools_tail(retrieved)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        names = [
            str((t.get("function") or t).get("name", ""))
            for t in retrieved
        ]
        return block, names, elapsed_ms

    @property
    def transport(self) -> httpx.ASGITransport | None:
        return self._transport

    def _resolve_endpoints(self) -> tuple[str, str, str]:
        """Return ``(client_base_url, chat_completions_url, telemetry_url)``."""
        if self.app is not None:
            return "http://sg-infer.local", "/v1/chat/completions", "/v1/telemetry"
        root = self.base_url.rstrip("/")
        api_root = root if root.endswith("/v1") else f"{root}/v1"
        return api_root, f"{api_root}/chat/completions", f"{api_root}/telemetry"

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            client_base, _, _ = self._resolve_endpoints()
            headers = {"Accept": "text/event-stream"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            kwargs: dict[str, Any] = {
                "base_url": client_base,
                "headers": headers,
                "timeout": httpx.Timeout(self.timeout_s, connect=15.0),
            }
            if self._transport is not None:
                kwargs["transport"] = self._transport
            self._client = httpx.AsyncClient(**kwargs)
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None
        if self._owns_prefetcher:
            self.prefetcher.shutdown(wait=False)

    def close(self) -> None:
        if self._owns_prefetcher:
            self.prefetcher.shutdown(wait=False)

    async def __aenter__(self) -> SGAgent:
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.aclose()

    def reset(self) -> None:
        """Reset conversation history back to the immutable system prompt and reset effort router."""
        self.messages = [{"role": "system", "content": self.system_prompt}]
        self.effort_router.reset()
        self._readonly_seen.clear()

    def _append_message(self, message: dict[str, Any]) -> None:
        """Strictly append a message without mutating earlier prefix blocks."""
        self.messages.append(message)
        if self.prefix_context is not None:
            for attr in ("append_message", "append", "add_message"):
                fn = getattr(self.prefix_context, attr, None)
                if callable(fn):
                    try:
                        fn(message)
                    except Exception:  # noqa: BLE001
                        pass
                    break

    async def _emit(self, event_type: str, payload: dict[str, Any]) -> None:
        if self.on_event is None:
            return
        try:
            res = self.on_event(event_type, payload)
            if inspect.isawaitable(res):
                await res
        except Exception:  # noqa: BLE001 - UI/observer errors must never kill the agent loop
            pass

    async def fetch_telemetry(self) -> dict[str, Any] | None:
        """Fetch live hardware, prefix cache, and scheduler telemetry from ``GET /v1/telemetry``."""
        _, _, telemetry_url = self._resolve_endpoints()
        try:
            client = self._get_client()
            resp = await client.get(telemetry_url, headers={"Accept": "application/json"})
            if resp.status_code == 200:
                data = resp.json()
                return data if isinstance(data, dict) else None
        except Exception:  # noqa: BLE001
            return None
        return None

    async def _invoke_completion_fn(
        self,
        *,
        turn_index: int,
        effort: EffortLevel,
        tool_choice: Any = None,
    ) -> dict[str, Any]:
        """Invoke a direct in-process ``completion_fn`` (sync or async) with zero HTTP/ASGI overhead."""
        fn = self.completion_fn
        assert fn is not None

        full_kwargs: dict[str, Any] = {
            "messages": copy.deepcopy(self.messages),
            "tools": list(self.active_tools) if self.active_tools else None,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "reasoning_effort": effort,
            "turn_index": turn_index,
        }

        call_kwargs = full_kwargs
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            sig = None
        if sig is not None:
            params = sig.parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            if not has_var_kw:
                accepted = {
                    name
                    for name, p in params.items()
                    if p.kind
                    in (
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                        inspect.Parameter.KEYWORD_ONLY,
                    )
                }
                call_kwargs = {k: v for k, v in full_kwargs.items() if k in accepted}
                if tool_choice is not None and "tool_choice" in accepted:
                    call_kwargs["tool_choice"] = tool_choice

        is_async = inspect.iscoroutinefunction(fn) or (
            not inspect.isfunction(fn)
            and callable(fn)
            and inspect.iscoroutinefunction(getattr(fn, "__call__", None))
        )

        t_req_start = time.perf_counter()
        if is_async:
            raw_resp = await fn(**call_kwargs)
        else:
            raw_resp = await asyncio.to_thread(fn, **call_kwargs)
            if inspect.isawaitable(raw_resp):
                raw_resp = await raw_resp
        wall_ms = (time.perf_counter() - t_req_start) * 1000.0

        # Support OpenAI ChatCompletion dict payloads as well as flat dict / ModelResponse objects
        msg_obj: Any = raw_resp
        choices = _read_attr_or_key(raw_resp, "choices", default=None)
        if (
            isinstance(choices, list)
            and choices
            and _read_attr_or_key(raw_resp, "content", "text", "tool_calls", default=None) is None
        ):
            first_choice = choices[0]
            msg_obj = _read_attr_or_key(first_choice, "message", default=first_choice)

        content_raw = _read_attr_or_key(msg_obj, "content", "text", default="")
        if content_raw == "":
            alt_text = _read_attr_or_key(msg_obj, "text", default="")
            if alt_text:
                content_raw = alt_text
        content = str(content_raw or "")

        reasoning_raw = _read_attr_or_key(msg_obj, "reasoning_content", "thinking_text", default="")
        if reasoning_raw == "":
            alt_reason = _read_attr_or_key(msg_obj, "thinking_text", default="")
            if alt_reason:
                reasoning_raw = alt_reason
        reasoning = str(reasoning_raw or "")

        raw_tcs = _read_attr_or_key(msg_obj, "tool_calls", default=None)
        tool_calls, repaired_ids, invalid_ids = _normalize_incoming_tool_calls(
            raw_tcs, turn_index=turn_index
        )

        # Salvage leaked inline tool calls across all 6 dialects when structured tool_calls is empty
        if not tool_calls and content:
            visible_text, salvaged_parsed = extract_universal_tool_calls(
                content, turn_index=turn_index
            )
            if salvaged_parsed:
                tool_calls = [tc.to_openai_tool_call() for tc in salvaged_parsed]
                for stc in tool_calls:
                    repaired_ids.add(str(stc["id"]))
                content = visible_text

        content = _strip_stray_tool_call_artifacts(content, tool_calls)

        if reasoning:
            await self._emit("reasoning_delta", {"turn": turn_index, "delta": reasoning})
        if content:
            await self._emit("content_delta", {"turn": turn_index, "delta": content})

        for idx, tc in enumerate(tool_calls):
            fn_dict = tc.get("function") or {}
            await self._emit(
                "tool_call_delta",
                {
                    "turn": turn_index,
                    "index": idx,
                    "id": tc.get("id", f"call_{turn_index}_{idx}"),
                    "name": fn_dict.get("name", ""),
                    "arguments_delta": fn_dict.get("arguments", ""),
                    "is_start": True,
                },
            )

        usage_obj = _read_attr_or_key(raw_resp, "usage", default=None)
        usage_dict = usage_obj if isinstance(usage_obj, dict) else {}

        p_tok_raw = _read_attr_or_key(raw_resp, "prompt_tokens", default=None)
        p_tok = int(p_tok_raw if p_tok_raw is not None else usage_dict.get("prompt_tokens", 0))

        c_tok_raw = _read_attr_or_key(raw_resp, "completion_tokens", default=None)
        c_tok = int(c_tok_raw if c_tok_raw is not None else usage_dict.get("completion_tokens", 0))

        cached_raw = _read_attr_or_key(
            raw_resp, "cached_prefix_tokens", "cached_tokens", default=None
        )
        if cached_raw is None:
            cached_raw = (usage_dict.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        cached_tok = int(cached_raw or 0)

        ttft_raw = _read_attr_or_key(raw_resp, "ttft_ms", default=None)
        ttft_ms = float(ttft_raw) if (ttft_raw is not None and float(ttft_raw) > 0.0) else wall_ms

        total_raw = _read_attr_or_key(raw_resp, "total_ms", "elapsed_ms", "latency_ms", default=None)
        total_ms = float(total_raw) if (total_raw is not None and float(total_raw) > 0.0) else wall_ms

        decode_raw = _read_attr_or_key(raw_resp, "decode_tok_s", "tokens_per_second", default=None)
        if decode_raw is not None and float(decode_raw) > 0.0:
            decode_tok_s = float(decode_raw)
        elif c_tok > 0:
            decode_tok_s = c_tok / max(total_ms / 1000.0, 1e-4)
        else:
            decode_tok_s = 0.0

        finish_raw = _read_attr_or_key(raw_resp, "finish_reason", default=None)
        if finish_raw is None and isinstance(choices, list) and choices:
            finish_raw = _read_attr_or_key(choices[0], "finish_reason", default=None)
        finish_reason = str(finish_raw or ("tool_calls" if tool_calls else "stop"))

        hit_rate = (cached_tok / p_tok) if p_tok > 0 else 0.0

        return {
            "content": content,
            "reasoning_content": reasoning,
            "tool_calls": tool_calls,
            "repaired_call_ids": repaired_ids,
            "invalid_call_ids": invalid_ids,
            "finish_reason": finish_reason,
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "cached_tokens": cached_tok,
            "prefix_hit_rate": hit_rate,
            "ttft_ms": ttft_ms,
            "total_ms": total_ms,
            "decode_tok_s": decode_tok_s,
            "prefetch_dispatched": 0,
            "sse_chunks": 0,
        }

    async def _stream_turn_completion(
        self,
        *,
        turn_index: int,
        effort: EffortLevel,
        request_id: str,
        tool_choice: Any = None,
    ) -> dict[str, Any]:
        """Stream one OpenAI SSE turn (or invoke direct ``completion_fn``) while feeding prefetcher."""
        if self.completion_fn is not None:
            return await self._invoke_completion_fn(
                turn_index=turn_index,
                effort=effort,
                tool_choice=tool_choice,
            )

        _, chat_url, _ = self._resolve_endpoints()
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self.messages,
            "stream": True,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "reasoning_effort": effort,
        }
        if self.active_tools:
            payload["tools"] = self.active_tools
            if tool_choice is not None:
                payload["tool_choice"] = tool_choice

        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tc_acc: dict[int, dict[str, Any]] = {}
        prefetched_indices: set[int] = set()
        prefetch_dispatched = 0
        finish_reason = "stop"
        usage: dict[str, Any] = {}
        sse_chunks = 0
        stream_extractor = StreamingToolCallExtractor(turn_index=turn_index)

        t_req_start = time.perf_counter()
        first_token_ts: float | None = None

        client = self._get_client()
        async with client.stream("POST", chat_url, json=payload) as resp:
            resp.raise_for_status()
            async for raw_line in resp.aiter_lines():
                line = raw_line.strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[len("data:") :].strip()
                if data_str == "[DONE]":
                    break

                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                sse_chunks += 1
                if chunk.get("usage"):
                    usage = chunk["usage"]

                choices = chunk.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                if choice.get("finish_reason"):
                    finish_reason = str(choice["finish_reason"])

                delta = choice.get("delta") or {}
                got_token = False

                # 1. Reasoning / <think> delta
                r_delta = delta.get("reasoning_content")
                if r_delta:
                    got_token = True
                    reasoning_parts.append(r_delta)
                    await self._emit("reasoning_delta", {"turn": turn_index, "delta": r_delta})

                # 2. Text content delta -> StreamingToolCallExtractor drives mid-stream prefetch
                # across Qwen, Gemma-4, Muse XML_ATEM, and Llama/Mistral streams!
                c_delta = delta.get("content")
                if c_delta:
                    got_token = True
                    content_parts.append(c_delta)
                    await self._emit("content_delta", {"turn": turn_index, "delta": c_delta})

                    for ptc in stream_extractor.feed(c_delta):
                        pf_args = ptc.arguments
                        pf_coercion = self.dispatcher.coerce_arguments(ptc.name, pf_args)
                        if pf_coercion.ok:
                            pf_args = pf_coercion.arguments
                        sig_key = (ptc.name, _canonical_args_json(pf_args))
                        if self.deduplicate_readonly_tools and sig_key in self._readonly_seen:
                            continue
                        synthetic_tag = (
                            "<tool_call>"
                            + json.dumps(
                                {"id": ptc.id, "name": ptc.name, "arguments": pf_args},
                                sort_keys=True,
                                separators=(",", ":"),
                                default=str,
                            )
                            + "</tool_call>"
                        )
                        pf_events = self.prefetcher.feed(request_id, synthetic_tag)
                        for pev in pf_events:
                            if pev.status == "dispatched":
                                prefetch_dispatched += 1
                                await self._emit(
                                    "prefetch_dispatched",
                                    {
                                        "turn": turn_index,
                                        "tool_name": pev.tool_call.name,
                                        "arguments": pev.tool_call.arguments,
                                        "tool_call_id": pev.tool_call.id,
                                        "dialect": ptc.dialect,
                                    },
                                )

                # 3. Structured OpenAI tool_calls deltas — trigger mid-stream prefetch immediately!
                for tc in delta.get("tool_calls") or []:
                    got_token = True
                    idx = int(tc.get("index", 0))
                    is_start = idx not in tc_acc
                    slot = tc_acc.setdefault(
                        idx,
                        {
                            "id": tc.get("id") or f"call_{turn_index}_{idx}",
                            "type": "function",
                            "function": {"name": "", "arguments": ""},
                        },
                    )
                    if tc.get("id"):
                        slot["id"] = str(tc["id"])
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["function"]["name"] += str(fn["name"])
                    if fn.get("arguments"):
                        slot["function"]["arguments"] += str(fn["arguments"])

                    await self._emit(
                        "tool_call_delta",
                        {
                            "turn": turn_index,
                            "index": idx,
                            "id": slot["id"],
                            "name": slot["function"]["name"],
                            "arguments_delta": fn.get("arguments", ""),
                            "is_start": is_start,
                        },
                    )

                    # Mid-stream speculative read-only prefetch as soon as JSON arguments complete!
                    if idx not in prefetched_indices:
                        fn_name = slot["function"]["name"].strip()
                        raw_args = slot["function"]["arguments"].strip()
                        if fn_name and raw_args.startswith("{") and raw_args.endswith("}"):
                            parsed_args, parse_err, _ = _parse_json_arguments_with_repair(raw_args)
                            if parse_err is None and parsed_args is not None:
                                prefetched_indices.add(idx)
                                pf_coercion = self.dispatcher.coerce_arguments(fn_name, parsed_args)
                                pf_args = pf_coercion.arguments if pf_coercion.ok else parsed_args
                                sig_key = (fn_name, _canonical_args_json(pf_args))
                                if not (
                                    self.deduplicate_readonly_tools
                                    and sig_key in self._readonly_seen
                                ):
                                    synthetic_tag = (
                                        "<tool_call>"
                                        + json.dumps(
                                            {
                                                "id": slot["id"],
                                                "name": fn_name,
                                                "arguments": pf_args,
                                            },
                                            sort_keys=True,
                                            separators=(",", ":"),
                                        )
                                        + "</tool_call>"
                                    )
                                    pf_events = self.prefetcher.feed(request_id, synthetic_tag)
                                    for pev in pf_events:
                                        if pev.status == "dispatched":
                                            prefetch_dispatched += 1
                                            await self._emit(
                                                "prefetch_dispatched",
                                                {
                                                    "turn": turn_index,
                                                    "tool_name": fn_name,
                                                    "arguments": pf_args,
                                                    "tool_call_id": slot["id"],
                                                },
                                            )

                if got_token and first_token_ts is None:
                    first_token_ts = time.perf_counter()

        t_end = time.perf_counter()
        if first_token_ts is None:
            first_token_ts = t_end

        raw_tool_calls = [tc_acc[i] for i in sorted(tc_acc)]
        tool_calls, repaired_ids, invalid_ids = _normalize_incoming_tool_calls(
            raw_tool_calls, turn_index=turn_index
        )
        content = "".join(content_parts)
        reasoning = "".join(reasoning_parts)

        # Fallback: salvage leaked inline tool calls across all 6 dialects if server returned raw content
        if not tool_calls and content:
            visible_text, salvaged_parsed = extract_universal_tool_calls(
                content, turn_index=turn_index
            )
            if salvaged_parsed:
                tool_calls = [tc.to_openai_tool_call() for tc in salvaged_parsed]
                for stc in tool_calls:
                    repaired_ids.add(str(stc["id"]))
                content = visible_text

        content = _strip_stray_tool_call_artifacts(content, tool_calls)

        ttft_ms = (first_token_ts - t_req_start) * 1000.0
        total_ms = (t_end - t_req_start) * 1000.0
        decode_window_s = max(t_end - first_token_ts, 1e-4)

        p_tok = int(usage.get("prompt_tokens", 0))
        c_tok = int(usage.get("completion_tokens", 0))
        cached_tok = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
        hit_rate = (cached_tok / p_tok) if p_tok > 0 else 0.0
        decode_tok_s = (c_tok / decode_window_s) if c_tok > 0 else 0.0

        return {
            "content": content,
            "reasoning_content": reasoning,
            "tool_calls": tool_calls,
            "repaired_call_ids": repaired_ids,
            "invalid_call_ids": invalid_ids,
            "finish_reason": finish_reason,
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "cached_tokens": cached_tok,
            "prefix_hit_rate": hit_rate,
            "ttft_ms": ttft_ms,
            "total_ms": total_ms,
            "decode_tok_s": decode_tok_s,
            "prefetch_dispatched": prefetch_dispatched,
            "sse_chunks": sse_chunks,
        }

    async def _execute_turn_tools(
        self,
        *,
        turn_index: int,
        request_id: str,
        tool_calls: Sequence[dict[str, Any]],
        repaired_call_ids: set[str] | None = None,
        invalid_call_ids: set[str] | None = None,
    ) -> list[ToolExecutionRecord]:
        """Execute turn tool calls with dedup, prefetch reuse, parallel read-only segments, and causal mutation barriers."""
        if not tool_calls:
            return []

        pre_repaired = repaired_call_ids or set()
        forced_invalid = invalid_call_ids or set()
        records: list[ToolExecutionRecord | None] = [None] * len(tool_calls)

        # Parse, coerce & classify all tool calls up front while preserving exact emission order
        parsed_entries: list[
            tuple[int, str, str, dict[str, Any], str, bool, bool, dict[str, str]] | None
        ] = [None] * len(tool_calls)

        for idx, tc in enumerate(tool_calls):
            tc_id = str(tc.get("id") or f"call_{turn_index}_{idx}")
            fn = tc.get("function")
            if isinstance(fn, dict):
                name = str(fn.get("name", "")).strip()
                raw_args = fn.get("arguments", "{}")
            else:
                name = str(tc.get("name", "")).strip()
                raw_args = tc.get("arguments", "{}")
            raw_args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args)

            if tc_id in forced_invalid:
                parsed_args: dict[str, Any] | None = None
                parse_err: str | None = "Malformed JSON tool arguments (parse_valid=False)"
                was_repaired = False
            else:
                parsed_args, parse_err, was_repaired = _parse_json_arguments_with_repair(raw_args)
                was_repaired = was_repaired or (tc_id in pre_repaired)

            if parse_err is not None or parsed_args is None:
                err_payload = json.dumps(
                    {
                        "ok": False,
                        "error": parse_err or "Invalid tool arguments",
                        "tool": name,
                        "raw_arguments": raw_args_str[:400],
                        "hint": "Return a valid JSON object matching the tool parameter schema.",
                    }
                )
                rec = ToolExecutionRecord(
                    tool_call_id=tc_id,
                    name=name or "unknown",
                    arguments={},
                    output=err_payload,
                    is_error=True,
                    error=parse_err,
                    exec_ms=0.0,
                    from_prefetch=False,
                    prefetch_saved_ms=0.0,
                    readonly=False,
                    raw_arguments=raw_args_str,
                    repaired_args=False,
                    deduplicated=False,
                )
                records[idx] = rec
                await self._emit("tool_result", {"turn": turn_index, **rec.__dict__})
                continue

            is_ro = self.dispatcher.is_readonly(name)
            coerced_map: dict[str, str] = {}

            # Enforce schema-aware alias mapping, type coercion, and validation before dedup/prefetch
            # (skipping mutating calls in readonly_only mode so the read-only guard reports cleanly)
            if not (self.readonly_only and not is_ro):
                coercion = self.dispatcher.coerce_arguments(name, parsed_args)
                if not coercion.ok:
                    err_payload = json.dumps(
                        {
                            "ok": False,
                            "error": coercion.error or "Invalid tool arguments",
                            "tool": name,
                        }
                    )
                    rec = ToolExecutionRecord(
                        tool_call_id=tc_id,
                        name=name or "unknown",
                        arguments=coercion.arguments,
                        output=err_payload,
                        is_error=True,
                        error=coercion.error,
                        exec_ms=0.0,
                        from_prefetch=False,
                        prefetch_saved_ms=0.0,
                        readonly=is_ro,
                        raw_arguments=raw_args_str,
                        repaired_args=was_repaired,
                        deduplicated=False,
                        coerced_args=dict(coercion.coerced_keys),
                    )
                    records[idx] = rec
                    await self._emit("tool_result", {"turn": turn_index, **rec.__dict__})
                    continue
                parsed_args = coercion.arguments
                if coercion.was_modified:
                    was_repaired = True
                    coerced_map = dict(coercion.coerced_keys)

                if name in _PREWRITE_SYNTAX_GUARD_TOOLS:
                    norm_args, write_norm_tag, _ = self.dispatcher._normalize_and_validate_write_args(
                        name, parsed_args
                    )
                    if write_norm_tag is not None:
                        parsed_args = norm_args
                        was_repaired = True
                        prev_tag = coerced_map.get("content")
                        coerced_map["content"] = (
                            f"{prev_tag}+{write_norm_tag}" if prev_tag else write_norm_tag
                        )

            parsed_entries[idx] = (
                idx,
                tc_id,
                name,
                parsed_args,
                raw_args_str,
                is_ro,
                was_repaired,
                coerced_map,
            )

        async def _run_single(
            idx: int,
            tc_id: str,
            name: str,
            parsed_args: dict[str, Any],
            raw_args_str: str,
            is_ro: bool,
            was_repaired: bool,
            coerced_map: dict[str, str],
        ) -> ToolExecutionRecord:
            t0 = time.perf_counter()
            try:
                raw_out = await self.dispatcher.execute(name, parsed_args, tool_call_id=tc_id)
                content_str, is_err, err_msg, test_failed = _normalize_tool_result(
                    raw_out, tool_name=name
                )
            except Exception as exc:  # noqa: BLE001
                err_msg = f"{type(exc).__name__}: {exc}"
                content_str = json.dumps({"ok": False, "error": err_msg})
                is_err = True
                test_failed = False
            exec_ms = (time.perf_counter() - t0) * 1000.0
            rec = ToolExecutionRecord(
                tool_call_id=tc_id,
                name=name,
                arguments=parsed_args,
                output=content_str,
                is_error=is_err,
                error=err_msg,
                exec_ms=exec_ms,
                from_prefetch=False,
                prefetch_saved_ms=0.0,
                readonly=is_ro,
                raw_arguments=raw_args_str,
                test_failed=test_failed,
                repaired_args=was_repaired,
                deduplicated=False,
                coerced_args=dict(coerced_map),
            )
            records[idx] = rec
            await self._emit("tool_result", {"turn": turn_index, **rec.__dict__})
            return rec

        # Execute in emission order with causal barriers around mutating calls:
        # contiguous read-only segments deduplicate/prefetch/parallelize; mutating calls run sequentially
        # and invalidate the read-only dedup cache upon success.
        mutation_occurred = False
        pos = 0
        total_n = len(parsed_entries)

        while pos < total_n:
            entry = parsed_entries[pos]
            if entry is None:
                pos += 1
                continue

            idx, tc_id, name, parsed_args, raw_args_str, is_ro, was_repaired, coerced_map = entry
            if not is_ro:
                await self._emit(
                    "tool_start",
                    {
                        "turn": turn_index,
                        "tool_call_id": tc_id,
                        "name": name,
                        "arguments": parsed_args,
                        "readonly": False,
                    },
                )
                rec = await _run_single(
                    idx, tc_id, name, parsed_args, raw_args_str, False, was_repaired, coerced_map
                )
                if not rec.is_error:
                    mutation_occurred = True
                    self._readonly_seen.clear()
                pos += 1
                continue

            # Collect maximal contiguous segment of read-only tool calls
            segment: list[tuple[int, str, str, dict[str, Any], str, bool, dict[str, str]]] = []
            while pos < total_n:
                seg_entry = parsed_entries[pos]
                if seg_entry is None:
                    pos += 1
                    continue
                if not seg_entry[5]:
                    break
                segment.append(
                    (
                        seg_entry[0],
                        seg_entry[1],
                        seg_entry[2],
                        seg_entry[3],
                        seg_entry[4],
                        seg_entry[6],
                        seg_entry[7],
                    )
                )
                pos += 1

            pending_ro: list[tuple[int, str, str, dict[str, Any], str, bool, dict[str, str]]] = []
            for s_idx, s_id, s_name, s_args, s_raw, s_rep, s_coerced in segment:
                sig = (s_name, _canonical_args_json(s_args))

                # 1. Append-only read-only duplicate tool deduplication
                if self.deduplicate_readonly_tools and sig in self._readonly_seen:
                    first_turn = self._readonly_seen[sig]
                    cached_msg = (
                        f"[Cached from turn {first_turn} — unchanged since no edits occurred. "
                        "Use the earlier output above and proceed directly to your next action.]"
                    )
                    await self._emit(
                        "tool_start",
                        {
                            "turn": turn_index,
                            "tool_call_id": s_id,
                            "name": s_name,
                            "arguments": s_args,
                            "readonly": True,
                            "deduplicated": True,
                        },
                    )
                    rec = ToolExecutionRecord(
                        tool_call_id=s_id,
                        name=s_name,
                        arguments=s_args,
                        output=cached_msg,
                        is_error=False,
                        error=None,
                        exec_ms=0.0,
                        from_prefetch=False,
                        prefetch_saved_ms=0.0,
                        readonly=True,
                        raw_arguments=s_raw,
                        test_failed=False,
                        repaired_args=s_rep,
                        deduplicated=True,
                        coerced_args=dict(s_coerced),
                    )
                    records[s_idx] = rec
                    await self._emit("tool_result", {"turn": turn_index, **rec.__dict__})
                    continue

                await self._emit(
                    "tool_start",
                    {
                        "turn": turn_index,
                        "tool_call_id": s_id,
                        "name": s_name,
                        "arguments": s_args,
                        "readonly": True,
                    },
                )

                # 2. Check live mid-stream speculative prefetch result (only if no mutation in turn yet)
                if not mutation_occurred and self.prefetcher.is_safe_readonly(s_name):
                    pf_res = await asyncio.to_thread(
                        self.prefetcher.consume_result,
                        request_id,
                        s_name,
                        s_args,
                    )
                    if pf_res is not None:
                        if pf_res.error is not None:
                            content_str = json.dumps({"ok": False, "error": pf_res.error})
                            is_err = True
                            err_msg: str | None = pf_res.error
                            test_failed = False
                        else:
                            content_str, is_err, err_msg, test_failed = _normalize_tool_result(
                                pf_res.value, tool_name=s_name
                            )

                        rec = ToolExecutionRecord(
                            tool_call_id=s_id,
                            name=s_name,
                            arguments=s_args,
                            output=content_str,
                            is_error=is_err,
                            error=err_msg,
                            exec_ms=pf_res.exec_ms,
                            from_prefetch=True,
                            prefetch_saved_ms=pf_res.latency_saved_ms,
                            readonly=True,
                            raw_arguments=s_raw,
                            test_failed=test_failed,
                            repaired_args=s_rep,
                            deduplicated=False,
                            coerced_args=dict(s_coerced),
                        )
                        records[s_idx] = rec
                        if not is_err and self.deduplicate_readonly_tools:
                            self._readonly_seen.setdefault(sig, turn_index)
                        await self._emit("tool_result", {"turn": turn_index, **rec.__dict__})
                        continue

                pending_ro.append((s_idx, s_id, s_name, s_args, s_raw, s_rep, s_coerced))

            # 3. Execute remaining read-only calls in this segment concurrently in parallel
            if pending_ro:
                completed_recs = await asyncio.gather(
                    *[
                        _run_single(s_idx, s_id, s_name, s_args, s_raw, True, s_rep, s_coerced)
                        for s_idx, s_id, s_name, s_args, s_raw, s_rep, s_coerced in pending_ro
                    ]
                )
                if self.deduplicate_readonly_tools:
                    for crec in completed_recs:
                        if not crec.is_error:
                            self._readonly_seen.setdefault(
                                (crec.name, _canonical_args_json(crec.arguments)),
                                turn_index,
                            )

        return [r for r in records if r is not None]

    def _rag_abstain_token(self) -> str:
        if self.rag_controller is None:
            return ABSTAIN_TOKEN
        return str(getattr(self.rag_controller, "abstain_token", ABSTAIN_TOKEN))

    def _rag_route_and_augment(self, user_prompt: str) -> _RAGRouteOutcome:
        """Run B10 pre-turn route gate and augment factual prompts (0.0 ms bypass on code/tools)."""
        ctrl = self.rag_controller
        if ctrl is None:
            return _RAGRouteOutcome(augmented_prompt=user_prompt, used_lookup=False)

        custom_route = getattr(ctrl, "route_and_augment", None)
        if callable(custom_route):
            raw = custom_route(user_prompt)
            if isinstance(raw, tuple) and len(raw) == 2:
                aug, meta = raw
                aug_str = str(aug)
                used = bool(_read_attr_or_key(meta, "used_lookup", "routed", default=(aug_str != user_prompt)))
                matched = bool(_read_attr_or_key(meta, "matched", "has_evidence", default=False))
                return _RAGRouteOutcome(
                    augmented_prompt=aug_str,
                    used_lookup=used,
                    query=str(_read_attr_or_key(meta, "query", default=extract_clean_query(user_prompt) if used else "")),
                    matched=matched,
                    top_dense=float(_read_attr_or_key(meta, "top_dense", "top_dense_sim", default=0.0)),
                    top_bm25=float(_read_attr_or_key(meta, "top_bm25", default=0.0)),
                    latency_ms=float(_read_attr_or_key(meta, "latency_ms", "retrieval_ms", default=0.0)),
                    abstained=bool(_read_attr_or_key(meta, "abstained", default=False)),
                    evidence_block=str(_read_attr_or_key(meta, "evidence_block", default="")),
                )
            if isinstance(raw, str):
                used = raw != user_prompt
                return _RAGRouteOutcome(
                    augmented_prompt=raw,
                    used_lookup=used,
                    query=extract_clean_query(user_prompt) if used else "",
                    matched=used and (NO_MATCH_EVIDENCE not in raw),
                    abstained=used and (NO_MATCH_EVIDENCE in raw) and should_abstain_on_no_match(user_prompt),
                )
            aug_str = str(_read_attr_or_key(raw, "augmented_prompt", "prompt", default=user_prompt))
            used = bool(_read_attr_or_key(raw, "used_lookup", "routed", default=(aug_str != user_prompt)))
            matched = bool(_read_attr_or_key(raw, "matched", "has_evidence", default=False))
            return _RAGRouteOutcome(
                augmented_prompt=aug_str,
                used_lookup=used,
                query=str(_read_attr_or_key(raw, "query", default=extract_clean_query(user_prompt) if used else "")),
                matched=matched,
                top_dense=float(_read_attr_or_key(raw, "top_dense", "top_dense_sim", default=0.0)),
                top_bm25=float(_read_attr_or_key(raw, "top_bm25", default=0.0)),
                latency_ms=float(_read_attr_or_key(raw, "latency_ms", "retrieval_ms", default=0.0)),
                abstained=bool(_read_attr_or_key(raw, "abstained", default=False)),
                evidence_block=str(_read_attr_or_key(raw, "evidence_block", default="")),
            )

        # Standard SSDRAGController path (Control Loop 3.2): zero-overhead bypass on non-lookup prompts
        if not is_factual_lookup_prompt(user_prompt):
            return _RAGRouteOutcome(augmented_prompt=user_prompt, used_lookup=False)

        query = extract_clean_query(user_prompt)
        sr = ctrl.index.search(query)
        enforce_guard = bool(getattr(ctrl, "enforce_no_match_abstain_guard", True))
        abstained = (not sr.has_evidence) and enforce_guard and should_abstain_on_no_match(user_prompt)
        augmented = wrap_prompt_with_evidence(user_prompt, sr.evidence_block)
        return _RAGRouteOutcome(
            augmented_prompt=augmented,
            used_lookup=True,
            query=query,
            matched=bool(sr.has_evidence),
            top_dense=float(sr.top_dense_sim),
            top_bm25=float(sr.top_bm25),
            latency_ms=float(sr.latency_ms),
            abstained=bool(abstained),
            evidence_block=sr.evidence_block,
        )

    def _rag_lookup(self, query: str, user_prompt: str) -> _RAGLookupOutcome:
        """Execute a single mid-conversation B10 `<lookup>query</lookup>` retrieval."""
        ctrl = self.rag_controller
        assert ctrl is not None
        enforce_guard = bool(getattr(ctrl, "enforce_no_match_abstain_guard", True))

        custom_lookup = getattr(ctrl, "lookup", None)
        if callable(custom_lookup):
            raw = custom_lookup(query)
            matched = bool(_read_attr_or_key(raw, "has_evidence", "matched", default=False))
            ev_block = str(_read_attr_or_key(raw, "evidence_block", default=NO_MATCH_EVIDENCE))
            default_abstain = (
                (not matched)
                and enforce_guard
                and (should_abstain_on_no_match(query) or should_abstain_on_no_match(user_prompt))
            )
            return _RAGLookupOutcome(
                query=str(_read_attr_or_key(raw, "query", default=query)),
                matched=matched,
                top_dense=float(_read_attr_or_key(raw, "top_dense_sim", "top_dense", default=0.0)),
                top_bm25=float(_read_attr_or_key(raw, "top_bm25", default=0.0)),
                latency_ms=float(_read_attr_or_key(raw, "latency_ms", "retrieval_ms", default=0.0)),
                abstained=bool(_read_attr_or_key(raw, "abstained", default=default_abstain)),
                evidence_block=ev_block,
            )

        sr = ctrl.index.search(query)
        abstained = (
            (not sr.has_evidence)
            and enforce_guard
            and (should_abstain_on_no_match(query) or should_abstain_on_no_match(user_prompt))
        )
        return _RAGLookupOutcome(
            query=query,
            matched=bool(sr.has_evidence),
            top_dense=float(sr.top_dense_sim),
            top_bm25=float(sr.top_bm25),
            latency_ms=float(sr.latency_ms),
            abstained=bool(abstained),
            evidence_block=sr.evidence_block,
        )

    async def run(
        self,
        user_prompt: str,
        *,
        tool_choice: Any = None,
        max_turns: int | None = None,
        deterministic_verifier: Callable[[str], tuple[bool, str]] | None = None,
    ) -> AgentRunResult:
        """Execute an autonomous multi-turn loop for ``user_prompt`` and return rich telemetry."""
        t_session_start = time.perf_counter()
        turn_limit = max(1, int(max_turns)) if max_turns is not None else self.max_turns
        active_verifier = (
            deterministic_verifier if deterministic_verifier is not None else self.deterministic_verifier
        )

        await self._emit(
            "session_start",
            {
                "agent_id": self.agent_id,
                "model": self.model,
                "base_url": (
                    "in-process://completion_fn"
                    if self.completion_fn is not None
                    else (self.base_url if self.app is None else "asgi://in-process")
                ),
                "readonly_only": self.readonly_only,
            },
        )

        # Reset per-run read-only deduplication cache and missing-path hint tracker
        self._readonly_seen.clear()
        self.last_retrieved_tool_names = []
        hinted_missing_paths: set[str] = set()

        # Control Loop 3.2 (B10): Pre-Turn 1 zero-overhead route gate & SSD hybrid RAG augmentation
        rag_lookups = 0
        rag_hits = 0
        rag_no_match = 0
        rag_latency_ms = 0.0
        pending_abstain_guard = False
        executed_lookup_queries: set[str] = set()

        effective_user_prompt = user_prompt
        if self.rag_controller is not None:
            route_out = self._rag_route_and_augment(user_prompt)
            effective_user_prompt = route_out.augmented_prompt
            if route_out.used_lookup:
                rag_lookups += 1
                rag_latency_ms += route_out.latency_ms
                if route_out.query:
                    executed_lookup_queries.add(route_out.query.strip().lower())
                if route_out.matched:
                    rag_hits += 1
                else:
                    rag_no_match += 1
                    if route_out.abstained:
                        pending_abstain_guard = True
                await self._emit(
                    "rag_lookup",
                    {
                        "turn": 1,
                        "phase": "pre_turn",
                        "query": route_out.query,
                        "matched": route_out.matched,
                        "top_dense": route_out.top_dense,
                        "top_bm25": route_out.top_bm25,
                        "latency_ms": route_out.latency_ms,
                        "abstained": route_out.abstained,
                    },
                )

        # Dynamic Tool-Menu Tail-Only Injection (> 12 tools):
        # Block 0 (system prompt + pinned core tools) stays 100% immutable across all turns &
        # follow-up runs; dynamically retrieved MCP schemas are appended strictly at the tail!
        tail_tools_block, retrieved_names, route_ms = self._retrieve_tail_tools_block(user_prompt)
        if tail_tools_block:
            self.last_retrieved_tool_names = retrieved_names
            effective_user_prompt = f"{effective_user_prompt}\n\n{tail_tools_block}"
            await self._emit(
                "tools_routed",
                {
                    "total_tools": len(self.tools),
                    "block0_tools": [
                        str((t.get("function") or t).get("name", ""))
                        for t in self.active_tools
                    ],
                    "retrieved_tools": retrieved_names,
                    "latency_ms": round(route_ms, 3),
                },
            )

        # Append user task message strictly at the tail (preserving prefix KV blocks!)
        self._append_message({"role": "user", "content": effective_user_prompt})

        turns_telemetry: list[TurnTelemetry] = []
        consecutive_error_turns = 0
        consecutive_discovery_turns = 0
        mutating_write_succeeded = False
        unsaved_file_nudges = 0
        truncated_tool_call_retries = 0
        last_tool_names: list[str] = []
        last_tool_errors = 0
        last_test_failed = False
        last_repeated_retry = False
        prev_turn_sigs: set[str] = set()

        # Control Loop 3.1 (B8) & Control Loop 3.3 (B11) session tracking
        b8_escalations = 0
        b8_revisions = 0
        b8_short_circuits = 0
        b8_det_verified: bool | None = None
        sleep_episodes_recorded = 0
        failed_turns_count = 0
        had_test_failure = False
        first_failed_draft = ""
        used_coding_tools = False

        final_answer = ""
        stop_reason = "completed"
        success = True
        run_error: str | None = None

        for turn_idx in range(1, turn_limit + 1):
            effort = self.effort_router.select_effort(
                turn_index=turn_idx,
                user_prompt=(
                    user_prompt if (turn_idx == 1 or not mutating_write_succeeded) else ""
                ),
                last_tool_names=last_tool_names,
                last_tool_errors=last_tool_errors,
                last_test_failed=last_test_failed,
                repeated_retry=last_repeated_retry,
                planned_tool_count=len(last_tool_names),
                is_readonly_mode=self.readonly_only,
            )
            effort_reason = (
                self.effort_router.last_decision.reason
                if self.effort_router.last_decision is not None
                else "default"
            )

            await self._emit(
                "turn_start",
                {
                    "turn": turn_idx,
                    "effort": effort,
                    "effort_reason": effort_reason,
                    "model": self.model,
                    "message_count": len(self.messages),
                },
            )

            turn_req_id = f"{self.agent_id}_t{turn_idx}_{uuid.uuid4().hex[:10]}"
            turn_tc_override = tool_choice if turn_idx == 1 else None
            try:
                streamed = await self._stream_turn_completion(
                    turn_index=turn_idx,
                    effort=effort,
                    request_id=turn_req_id,
                    tool_choice=turn_tc_override,
                )
            except Exception as exc:  # noqa: BLE001
                self.prefetcher.clear_request(turn_req_id)
                success = False
                stop_reason = "error"
                run_error = f"{type(exc).__name__}: {exc}"
                break

            content = streamed["content"]
            reasoning = streamed["reasoning_content"]
            tool_calls = streamed["tool_calls"]

            # Append assistant message strictly append-only
            assistant_msg: dict[str, Any] = {"role": "assistant", "content": content}
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            self._append_message(assistant_msg)

            # Execute tools (consuming speculative mid-stream prefetches first!)
            try:
                tool_records = await self._execute_turn_tools(
                    turn_index=turn_idx,
                    request_id=turn_req_id,
                    tool_calls=tool_calls,
                    repaired_call_ids=streamed.get("repaired_call_ids"),
                    invalid_call_ids=streamed.get("invalid_call_ids"),
                )
            finally:
                self.prefetcher.clear_request(turn_req_id)

            # Track consecutive discovery-only turns (glob_files/list_dir/stat_path) so small local
            # models never burn max_turns in redundant exploration loops.
            if tool_records and all(r.name in _DISCOVERY_ONLY_TOOLS for r in tool_records):
                consecutive_discovery_turns += 1
            elif tool_records:
                consecutive_discovery_turns = 0

            for rec in tool_records:
                if not rec.is_error and (
                    rec.name in _FILE_WRITE_MUTATING_TOOLS or rec.name in MUTATING_TOOL_DENYLIST
                ):
                    mutating_write_succeeded = True

            # Append structured tool results strictly in emission order (append-only for RadixPrefixCache)
            remaining_turns = max(0, turn_limit - turn_idx)
            all_readonly_turn = bool(tool_records) and all(r.readonly for r in tool_records)
            for idx_rec, rec in enumerate(tool_records):
                msg_content = rec.output
                is_last_rec = idx_rec == len(tool_records) - 1

                # Missing-path recovery hint (at most once per unique missing path)
                if (
                    rec.is_error
                    and remaining_turns > 0
                    and _MISSING_PATH_ERROR_RE.search(f"{rec.error or ''}\n{rec.output}")
                ):
                    missing_key = _extract_missing_path_key(rec)
                    if missing_key not in hinted_missing_paths:
                        hinted_missing_paths.add(missing_key)
                        msg_content = f"{msg_content}\n{_MISSING_PATH_HINT}"

                # Shell/Python quoting/syntax error recovery hint when write_file is available
                if (
                    rec.is_error
                    and remaining_turns > 0
                    and not self.readonly_only
                    and rec.name in _SHELL_QUOTING_TOOLS
                    and _has_tool_named(self.tools, "write_file")
                    and _SHELL_QUOTING_ERROR_RE.search(f"{rec.error or ''}\n{rec.output}")
                ):
                    msg_content = f"{msg_content}\n{_SHELL_QUOTING_HINT}"

                # Consecutive discovery-only loop guard
                if consecutive_discovery_turns >= 3 and is_last_rec and remaining_turns > 0:
                    msg_content = (
                        f"{msg_content}\n"
                        f"[Note: You have spent {consecutive_discovery_turns} consecutive turns on "
                        f"directory/glob scans ({remaining_turns} turn(s) remaining). Stop scanning "
                        f"and immediately read the relevant file or execute the required action.]"
                    )

                # Turn-budget pacing cue when 1-2 turns remain and agent is still doing read-only work
                if (
                    0 < remaining_turns <= 2
                    and all_readonly_turn
                    and is_last_rec
                ):
                    if self.readonly_only:
                        budget_cue = (
                            f"[Turn budget: {remaining_turns} turn(s) remaining. "
                            "Provide your final answer now.]"
                        )
                    else:
                        budget_cue = (
                            f"[Turn budget: {remaining_turns} turn(s) remaining. "
                            "Immediately write any required output files and provide your final answer.]"
                        )
                    msg_content = f"{msg_content}\n{budget_cue}"

                self._append_message(
                    {
                        "role": "tool",
                        "tool_call_id": rec.tool_call_id,
                        "name": rec.name,
                        "content": msg_content,
                    }
                )
                if rec.name in MUTATING_TOOL_DENYLIST or rec.name in _SHELL_TEST_TOOLS:
                    used_coding_tools = True

            # Detect truncated / unclosed tool-call openers (e.g., hit max_new_tokens mid-edit_file)
            # and append at most ONE concise recovery nudge instead of returning raw markup.
            server_swallowed_truncated_tool_call = (
                (not tool_calls)
                and bool(self.active_tools)
                and streamed["finish_reason"] == "length"
                and streamed["completion_tokens"] > 0
                and not content.strip()
                and not reasoning.strip()
            )
            has_truncated_tool_call = (
                (not tool_calls)
                and bool(self.active_tools)
                and (
                    _has_truncated_tool_call(content, finish_reason=streamed["finish_reason"])
                    or server_swallowed_truncated_tool_call
                )
            )
            truncated_tool_call_recovery = _should_recover_truncated_tool_call(
                has_tool_calls=bool(tool_calls),
                content=content,
                finish_reason=streamed["finish_reason"],
                remaining_turns=remaining_turns,
                truncated_tool_call_retries=truncated_tool_call_retries,
                has_active_tools=bool(self.active_tools),
                pending_abstain_guard=pending_abstain_guard,
                rag_hits=rag_hits,
                reasoning=reasoning,
                completion_tokens=streamed["completion_tokens"],
            )
            if truncated_tool_call_recovery:
                if self.readonly_only:
                    rec_msg = _TRUNCATED_TOOL_CALL_READONLY_RECOVERY_MESSAGE
                elif _TRUNCATED_SHELL_CALL_RE.search(content):
                    rec_msg = _TRUNCATED_TOOL_CALL_SHELL_RECOVERY_MESSAGE
                else:
                    rec_msg = _TRUNCATED_TOOL_CALL_RECOVERY_MESSAGE
                self._append_message({"role": "user", "content": rec_msg})
                truncated_tool_call_retries += 1

            # Detect malformed unparsed tool call tags (or server-swallowed malformed tool blocks)
            malformed_raw_tag = (
                (not tool_calls)
                and (not has_truncated_tool_call)
                and (
                    bool(_MALFORMED_TAG_RE.search(content))
                    or (
                        bool(self.active_tools)
                        and not content.strip()
                        and not reasoning.strip()
                        and streamed["completion_tokens"] > 0
                        and streamed["finish_reason"] != "length"
                    )
                )
            )
            if malformed_raw_tag:
                self._append_message(
                    {
                        "role": "user",
                        "content": (
                            "Tool call parsing failed because the tool call payload was malformed. "
                            "Retry using valid JSON arguments matching the tool schema."
                        ),
                    }
                )

            # Control Loop 3.2 (B10): Mid-conversation `<lookup>query</lookup>` interception
            intercepted_lookups: list[_RAGLookupOutcome] = []
            if (
                self.rag_controller is not None
                and not tool_calls
                and not has_truncated_tool_call
                and not malformed_raw_tag
                and content
            ):
                raw_queries = extract_lookup_queries(content)
                fresh_queries = [
                    q for q in raw_queries if q.strip().lower() not in executed_lookup_queries
                ]
                if fresh_queries:
                    abstain_tok = self._rag_abstain_token()
                    evidence_parts: list[str] = []
                    for q in fresh_queries:
                        executed_lookup_queries.add(q.strip().lower())
                        lk = self._rag_lookup(q, user_prompt)
                        intercepted_lookups.append(lk)
                        rag_lookups += 1
                        rag_latency_ms += lk.latency_ms
                        if lk.matched:
                            rag_hits += 1
                            pending_abstain_guard = False
                        else:
                            rag_no_match += 1
                            if lk.abstained and rag_hits == 0:
                                pending_abstain_guard = True
                        evidence_parts.append(lk.evidence_block)
                        await self._emit(
                            "rag_lookup",
                            {
                                "turn": turn_idx,
                                "phase": "mid_turn",
                                "query": lk.query,
                                "matched": lk.matched,
                                "top_dense": lk.top_dense,
                                "top_bm25": lk.top_bm25,
                                "latency_ms": lk.latency_ms,
                                "abstained": lk.abstained,
                            },
                        )

                    # Append grounded evidence strictly at the tail (preserving RadixPrefixCache!)
                    any_matched = any(lk.matched for lk in intercepted_lookups)
                    joined_evidence = "\n".join(evidence_parts)
                    if any_matched:
                        ev_followup = (
                            f"{joined_evidence}\n\n"
                            "Ground your final answer concisely in the retrieved <evidence> above."
                        )
                    else:
                        ev_followup = (
                            f"{joined_evidence}\n\n"
                            "No matching local evidence was found. If the question asks about private, "
                            "future, fictional, local-unpublished, or unverifiable facts, respond with "
                            f"exactly `{abstain_tok}` rather than guessing."
                        )
                    self._append_message({"role": "user", "content": ev_followup})

            is_final_answer_turn = (
                not tool_calls
                and not truncated_tool_call_recovery
                and not malformed_raw_tag
                and not intercepted_lookups
            )

            # General-purpose unsaved-file final-turn self-check: if the prompt explicitly asked
            # to write/save/create/update a file and no file-writing tool succeeded yet, append ONE
            # concise append-only nudge so the agent writes to disk rather than pasting in chat.
            if not has_truncated_tool_call and _should_nudge_unsaved_file(
                is_final_answer_turn=is_final_answer_turn,
                has_tool_calls=bool(tool_calls),
                turn_idx=turn_idx,
                turn_limit=turn_limit,
                enforce_requested_file_writes=self.enforce_requested_file_writes,
                readonly_only=self.readonly_only,
                pending_abstain_guard=pending_abstain_guard,
                rag_hits=rag_hits,
                unsaved_file_nudges=unsaved_file_nudges,
                mutating_write_succeeded=mutating_write_succeeded,
                tools=self.tools,
                user_prompt=user_prompt,
                tool_choice=tool_choice,
            ):
                self._append_message(
                    {
                        "role": "user",
                        "content": _build_unsaved_file_nudge_message(user_prompt),
                    }
                )
                unsaved_file_nudges += 1
                is_final_answer_turn = False

            # Calibrated ABSTAIN enforcement on unanswerable NO_MATCH final turns
            enforced_abstain = False
            if is_final_answer_turn and pending_abstain_guard and rag_hits == 0:
                abstain_tok = self._rag_abstain_token()
                if content.strip().upper() != abstain_tok.upper():
                    content = abstain_tok
                    self.messages[-1]["content"] = content
                enforced_abstain = True

            # Control Loop 3.1 (B8): Adaptive ThinkPRM escalation on final non-tool-call answer turn
            if (
                is_final_answer_turn
                and not enforced_abstain
                and self.b8_escalator is not None
            ):
                b8_res = self.b8_escalator.solve_turn(
                    effective_user_prompt,
                    deterministic_verifier=active_verifier,
                )
                if b8_res.escalated:
                    b8_escalations += 1
                if b8_res.revised:
                    b8_revisions += 1
                if b8_res.deterministic_short_circuited:
                    b8_short_circuits += 1
                b8_det_verified = b8_res.deterministic_verified
                if b8_res.text:
                    content = b8_res.text
                    self.messages[-1]["content"] = content
                await self._emit(
                    "b8_escalation",
                    {
                        "turn": turn_idx,
                        "escalated": bool(b8_res.escalated),
                        "revised": bool(b8_res.revised),
                        "candidates": int(b8_res.n_candidates),
                        "prm_prob": float(b8_res.prm_prob),
                        "short_circuited": bool(b8_res.deterministic_short_circuited),
                        "deterministic_verified": b8_res.deterministic_verified,
                        "verifier_message": b8_res.verifier_message,
                        "latency_ms": float(b8_res.latency_ms),
                    },
                )

            turn_errors = sum(1 for r in tool_records if r.is_error) + (1 if malformed_raw_tag else 0)
            turn_test_failed = any(r.test_failed for r in tool_records)
            turn_prefetch_hits = sum(1 for r in tool_records if r.from_prefetch)
            turn_prefetch_saved = sum(r.prefetch_saved_ms for r in tool_records if r.from_prefetch)
            turn_repaired = sum(1 for r in tool_records if r.repaired_args)
            turn_deduped = sum(1 for r in tool_records if r.deduplicated)

            if turn_errors > 0:
                failed_turns_count += 1
                if turn_test_failed:
                    had_test_failure = True
                if not first_failed_draft:
                    first_failed_draft = _format_failed_turn_draft(content, tool_records)

            current_sigs = {_canonical_tool_signature(r.name, r.arguments) for r in tool_records}
            repeated_retry = bool(current_sigs and (current_sigs & prev_turn_sigs) and turn_errors > 0)
            prev_turn_sigs = current_sigs

            turn_tel = TurnTelemetry(
                turn=turn_idx,
                effort=effort,
                effort_reason=effort_reason,
                ttft_ms=streamed["ttft_ms"],
                total_ms=streamed["total_ms"],
                decode_tok_s=streamed["decode_tok_s"],
                prompt_tokens=streamed["prompt_tokens"],
                completion_tokens=streamed["completion_tokens"],
                cached_tokens=streamed["cached_tokens"],
                prefix_hit_rate=streamed["prefix_hit_rate"],
                tool_calls_executed=len(tool_records),
                tool_errors=turn_errors,
                prefetch_dispatched=streamed["prefetch_dispatched"],
                prefetch_hits=turn_prefetch_hits,
                prefetch_saved_ms=turn_prefetch_saved,
                repaired_tool_calls=turn_repaired,
                deduplicated_readonly_calls=turn_deduped,
                finish_reason=streamed["finish_reason"],
                content=content,
                reasoning_content=reasoning,
                tool_records=tool_records,
            )
            turns_telemetry.append(turn_tel)

            turn_end_payload: dict[str, Any] = {
                "turn": turn_idx,
                "telemetry": turn_tel.to_dict(),
                "effort": effort,
                "ttft_ms": turn_tel.ttft_ms,
                "decode_tok_s": turn_tel.decode_tok_s,
                "prefix_hit_rate": turn_tel.prefix_hit_rate,
                "prefetch_hits": turn_tel.prefetch_hits,
                "prefetch_saved_ms": turn_tel.prefetch_saved_ms,
                "repaired_tool_calls": turn_tel.repaired_tool_calls,
                "deduplicated_readonly_calls": turn_tel.deduplicated_readonly_calls,
                "tool_calls_executed": turn_tel.tool_calls_executed,
                "tool_errors": turn_tel.tool_errors,
            }
            if self.fetch_server_telemetry:
                turn_srv_tel = await self.fetch_telemetry()
                if isinstance(turn_srv_tel, dict) and isinstance(
                    turn_srv_tel.get("memory_governor"), dict
                ):
                    turn_end_payload["memory_governor"] = turn_srv_tel["memory_governor"]

            await self._emit("turn_end", turn_end_payload)

            # Track bounded consecutive self-correction errors
            if turn_errors > 0:
                consecutive_error_turns += 1
            else:
                consecutive_error_turns = 0

            last_tool_names = [r.name for r in tool_records]
            last_tool_errors = turn_errors
            last_test_failed = turn_test_failed
            last_repeated_retry = repeated_retry

            # Termination conditions
            if is_final_answer_turn:
                final_answer = content.strip()
                stop_reason = "completed"
                success = True
                break

            if consecutive_error_turns >= self.max_consecutive_errors:
                final_answer = content.strip()
                stop_reason = "max_consecutive_errors"
                success = False
                run_error = (
                    f"Stopped after {consecutive_error_turns} consecutive failing tool turns "
                    f"(limit={self.max_consecutive_errors})."
                )
                break

            if turn_idx == turn_limit:
                final_answer = content.strip()
                stop_reason = "max_turns"
                success = turn_errors == 0

        # Control Loop 3.3 (B11): Automatic wake episodic harvesting on error-recovery completion
        if (
            self.sleep_buffer is not None
            and failed_turns_count > 0
            and success
            and stop_reason == "completed"
            and b8_det_verified is not False
        ):
            if had_test_failure:
                verifier_kind = "pytest"
            elif b8_det_verified is True:
                verifier_kind = "deterministic_verifier"
            else:
                verifier_kind = "tool_recovery"

            surprise_nll = round(
                min(
                    5.0,
                    max(
                        0.5,
                        1.2
                        + 0.5 * min(failed_turns_count, 4)
                        + (0.4 if had_test_failure else 0.0)
                        + (0.3 if b8_escalations > 0 else 0.0),
                    ),
                ),
                4,
            )
            ep = self.sleep_buffer.record_episode(
                prompt=user_prompt,
                failed_draft=first_failed_draft or "(failed initial turn)",
                verified_solution=final_answer or "(verified recovery)",
                verifier_kind=verifier_kind,
                surprise_nll=surprise_nll,
                domain="coding" if (used_coding_tools or had_test_failure) else "general",
                solved_greedy=False,
            )
            sleep_episodes_recorded += 1
            await self._emit(
                "sleep_episode_recorded",
                {
                    "episode_id": ep.episode_id,
                    "verifier_kind": ep.verifier_kind,
                    "surprise_nll": ep.surprise_nll,
                    "redactions_applied": list(ep.redactions_applied),
                    "scrubbed": True,
                    "buffer_count": self.sleep_buffer.count(),
                },
            )

        total_wall_ms = (time.perf_counter() - t_session_start) * 1000.0
        server_tel = await self.fetch_telemetry() if self.fetch_server_telemetry else None

        tot_prompt = sum(t.prompt_tokens for t in turns_telemetry)
        tot_comp = sum(t.completion_tokens for t in turns_telemetry)
        tot_cached = sum(t.cached_tokens for t in turns_telemetry)
        mean_hit = (
            sum(t.prefix_hit_rate for t in turns_telemetry) / len(turns_telemetry)
            if turns_telemetry
            else 0.0
        )
        warm_turns = turns_telemetry[1:]
        warm_hit = (
            sum(t.prefix_hit_rate for t in warm_turns) / len(warm_turns)
            if warm_turns
            else mean_hit
        )
        mean_ttft = (
            sum(t.ttft_ms for t in turns_telemetry) / len(turns_telemetry)
            if turns_telemetry
            else 0.0
        )
        mean_tok_s = (
            sum(t.decode_tok_s for t in turns_telemetry) / len(turns_telemetry)
            if turns_telemetry
            else 0.0
        )

        result = AgentRunResult(
            final_answer=final_answer,
            transcript=copy.deepcopy(self.messages),
            turns=turns_telemetry,
            model=self.model,
            success=success,
            stop_reason=stop_reason,
            error=run_error,
            total_wall_clock_ms=total_wall_ms,
            total_prompt_tokens=tot_prompt,
            total_completion_tokens=tot_comp,
            total_cached_tokens=tot_cached,
            mean_prefix_hit_rate=mean_hit,
            warm_prefix_hit_rate=warm_hit,
            mean_ttft_ms=mean_ttft,
            mean_decode_tok_s=mean_tok_s,
            total_tool_calls_executed=sum(t.tool_calls_executed for t in turns_telemetry),
            total_tool_errors=sum(t.tool_errors for t in turns_telemetry),
            total_prefetch_hits=sum(t.prefetch_hits for t in turns_telemetry),
            total_prefetch_saved_ms=sum(t.prefetch_saved_ms for t in turns_telemetry),
            repaired_tool_calls=sum(t.repaired_tool_calls for t in turns_telemetry),
            deduplicated_readonly_calls=sum(
                t.deduplicated_readonly_calls for t in turns_telemetry
            ),
            server_telemetry=server_tel,
            rag_lookups=rag_lookups,
            rag_hits=rag_hits,
            rag_no_match=rag_no_match,
            rag_latency_ms=round(rag_latency_ms, 3),
            b8_escalations=b8_escalations,
            b8_revisions=b8_revisions,
            b8_short_circuits=b8_short_circuits,
            sleep_episodes_recorded=sleep_episodes_recorded,
            agent_id=self.agent_id,
            task=user_prompt,
        )

        await self._emit(
            "session_end",
            {
                "result": result.to_dict(),
                "server_telemetry": server_tel,
            },
        )
        return result

    def run_sync(self, user_prompt: str, **kwargs: Any) -> AgentRunResult:
        """Synchronous convenience wrapper around ``await agent.run(...)``."""
        return _run_coro_sync(self.run(user_prompt, **kwargs))

    async def spawn_read_only_subagents(
        self,
        tasks: Sequence[str],
        *,
        max_concurrency: int = 4,
        max_turns: int | None = None,
        reasoning_effort: EffortLevel | None = "low",
        share_parent_prefix: bool = True,
    ) -> list[AgentRunResult]:
        """Fork up to ``max_concurrency`` read-only child ``SGAgent`` instances sharing the parent's prefix.

        Each child inherits the parent's exact prefix messages and tool schemas (maximizing
        ``RadixPrefixCache`` hits on Turn 1 itself!) while strictly enforcing read-only tool
        execution safety so mutating tools can never run. All children fire concurrently against
        ``sg-infer``'s continuous-batching ``BatchScheduler``.
        """
        task_list = [str(t) for t in tasks]
        if not task_list:
            return []

        bounded_c = max(1, int(max_concurrency))
        sem = asyncio.Semaphore(bounded_c)
        shared_prefix = (
            copy.deepcopy(self.messages)
            if share_parent_prefix
            else [{"role": "system", "content": self.system_prompt}]
        )
        child_max_turns = max(1, int(max_turns)) if max_turns is not None else min(self.max_turns, 6)

        t0 = time.perf_counter()
        await self._emit(
            "subagents_started",
            {
                "count": len(task_list),
                "tasks": task_list,
                "max_concurrency": bounded_c,
            },
        )

        async def _run_child(idx: int, task_text: str) -> AgentRunResult:
            child_id = f"{self.agent_id}-sub-{idx + 1}"
            child_router = AdaptiveEffortRouter(
                base_effort=reasoning_effort or "low",
                fixed_effort=reasoning_effort,
            )
            async with sem:
                child = SGAgent(
                    base_url=self.base_url,
                    app=self.app,
                    completion_fn=self.completion_fn,
                    model=self.model,
                    api_key=self.api_key,
                    system_prompt=self.system_prompt,
                    # Keep identical tool schemas so <tools> prefix matches parent's RadixPrefixCache 100%!
                    tools=self.active_tools,
                    tool_registry=self.dispatcher.tool_registry,
                    executors=self.dispatcher.executors,
                    workspace_root=self.workspace_root,
                    effort_router=child_router,
                    prefetcher=self.prefetcher,
                    max_turns=child_max_turns,
                    max_consecutive_errors=self.max_consecutive_errors,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    timeout_s=self.timeout_s,
                    readonly_only=True,  # Hard execution guard: mutating tools are strictly blocked!
                    readonly_names=list(self.dispatcher._explicit_readonly),
                    deduplicate_readonly_tools=self.deduplicate_readonly_tools,
                    enforce_requested_file_writes=False,
                    on_event=None,
                    agent_id=child_id,
                    initial_messages=shared_prefix,
                    fetch_server_telemetry=False,
                )
                try:
                    # Instruct child clearly in the appended suffix while keeping shared prefix pristine
                    scoped_task = (
                        f"[Read-Only Subagent #{idx + 1}] Complete this inspection task using only "
                        f"read-only tools:\n{task_text}"
                    )
                    res = await child.run(scoped_task)
                    res.task = task_text
                finally:
                    await child.aclose()

            await self._emit(
                "subagent_completed",
                {
                    "index": idx,
                    "agent_id": child_id,
                    "task": task_text,
                    "success": res.success,
                    "turns": len(res.turns),
                    "prefix_hit_rate": res.mean_prefix_hit_rate,
                    "wall_clock_ms": res.total_wall_clock_ms,
                },
            )
            return res

        results = list(
            await asyncio.gather(*[_run_child(i, t) for i, t in enumerate(task_list)])
        )
        total_ms = (time.perf_counter() - t0) * 1000.0
        await self._emit(
            "subagents_finished",
            {
                "count": len(results),
                "succeeded": sum(1 for r in results if r.success),
                "wall_clock_ms": total_ms,
            },
        )
        return results

    def spawn_read_only_subagents_sync(
        self,
        tasks: Sequence[str],
        **kwargs: Any,
    ) -> list[AgentRunResult]:
        """Synchronous convenience wrapper around ``await agent.spawn_read_only_subagents(...)``."""
        return _run_coro_sync(self.spawn_read_only_subagents(tasks, **kwargs))


def _run_coro_sync(coro: Any) -> Any:
    """Run an async coroutine safely whether or not an event loop is already running."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


__all__ = [
    "AdaptiveEffortRouter",
    "AgentRunResult",
    "CoercionResult",
    "DEFAULT_AGENT_SYSTEM_PROMPT",
    "DEFAULT_READONLY_TOOL_SCHEMAS",
    "DynamicToolRouter",
    "EFFORT_LEVELS",
    "EffortDecision",
    "EffortLevel",
    "MemorySkillsProtocol",
    "ParsedToolCall",
    "PrefixContextProtocol",
    "SGAgent",
    "StreamingASGITransport",
    "StreamingToolCallExtractor",
    "ToolExecutionRecord",
    "ToolRegistryProtocol",
    "TurnTelemetry",
    "_SHELL_QUOTING_HINT",
    "_TRUNCATED_TOOL_CALL_READONLY_RECOVERY_MESSAGE",
    "_TRUNCATED_TOOL_CALL_RECOVERY_MESSAGE",
    "_UNSAVED_FILE_NUDGE_MESSAGE",
    "_build_unsaved_file_nudge_message",
    "_extract_requested_output_files",
    "_has_truncated_tool_call",
    "_prompt_requests_file_output",
    "_salvage_inline_tool_calls",
    "_should_nudge_unsaved_file",
    "_should_recover_truncated_tool_call",
    "_strip_stray_tool_call_artifacts",
    "coerce_and_validate_arguments",
    "extract_universal_tool_calls",
    "repair_tool_call_json",
]
