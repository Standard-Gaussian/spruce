"""Layer-1 Spruce Long-Horizon SWE Harness: Active Context Folding + Worktree Tree Search.

Engineered from SWE-bench Lite 300-task forensics (94/300 = 31.33%):
1. Timeout & Monologue Guard: ``max_tokens_per_turn=1536`` (capped ``<= 2048``) + ``30-45s`` ``os.killpg`` timeouts.
2. Zero ``RepeatedFormatError`` Crashes (55.7%): plain-text turns auto-capture passing diffs or gently nudge once;
   explicit ``submit_patch`` guarantees clean ``git diff HEAD`` (``git diff --check``) capture.
3. ``ActiveContextFolder``: immutable Block 0, ``<4K`` active context via ``sg_context.ReFold`` (or built-in fallback),
   and lossless ``unfold_trace(ref_id)`` backed by ``TraceLogStore``.
4. ``WorktreeBranchPool`` + ``TreeSearchSWEAgent``: repro-first loop, ``K`` temperature-diverse git worktrees
   (guaranteed ``git worktree remove --force`` in ``finally``), AST-checked ``edit_hunk``, and 5-tuple consensus scoring.
"""

from __future__ import annotations

import copy
import gc
import hashlib
import inspect
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from sg_infer.harness.code_tools import (
    GitDiffCheckResult,
    ScopedTestResult,
    TraceLogStore,
    build_code_tool_schemas,
    build_repo_map,
    capture_clean_git_diff,
    edit_hunk,
    estimate_tokens,
    find_symbol,
    read_symbol,
    run_scoped_tests,
)
from sg_infer.harness.tool_protocol import ParsedToolCall, extract_universal_tool_calls

logger = logging.getLogger(__name__)

DEFAULT_MAX_TOKENS_PER_TURN = 1536
MAX_TOKENS_PER_TURN_CAP = 2048
DEFAULT_COMMAND_TIMEOUT_S = 45.0
DEFAULT_ACTIVE_CONTEXT_BUDGET = 3800
DEFAULT_TAIL_PIN_MAX_TOKENS = 700
TAIL_PIN_HARD_CAP_TOKENS = 768
DEFAULT_BRANCH_TEMPERATURES: tuple[float, ...] = (0.0, 0.25, 0.45, 0.65)

_EXCEPTION_LINE_RE = re.compile(
    r"([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception|Failure)\s*:[^\n]{0,120})"
)
_TOOL_FAIL_LINE_RE = re.compile(
    r"((?:EDIT_FAILED|TOOL_ERROR|UNKNOWN_TOOL|FAILED|ERROR)\b[^\n]{0,120})"
)
_JUDGE_JSON_RE = re.compile(r"\{[^{}]*\"winner\"[^{}]*\}", re.IGNORECASE | re.DOTALL)
_JUDGE_VERDICT_RE = re.compile(
    r"(?:VERDICT|WINNER|CHOICE|BETTER(?:\s+PATCH)?)\s*[:=]\s*(?:PATCH\s*)?(A|B|1|2|TIE)\b",
    re.IGNORECASE,
)

_REFOLD_CLS: Any = None
_REFOLD_CHECKED = False


def _load_refold_manager_cls() -> Any:
    """Import ``sg_context.frontier.refold.ReFoldManager`` if available (workspace-aware)."""
    global _REFOLD_CLS, _REFOLD_CHECKED
    if _REFOLD_CHECKED:
        return _REFOLD_CLS
    _REFOLD_CHECKED = True
    for add_path in (None, Path(__file__).resolve().parents[3] / "research" / "context_memory"):
        if add_path is not None and add_path.is_dir() and str(add_path) not in sys.path:
            sys.path.insert(0, str(add_path))
        try:
            from sg_context.frontier.refold import ReFoldManager

            _REFOLD_CLS = ReFoldManager
            return _REFOLD_CLS
        except ImportError:
            continue
    return None


@dataclass(frozen=True)
class SWESearchConfig:
    """Configuration for ``TreeSearchSWEAgent`` with SWE-bench Lite forensic guardrails."""

    num_branches: int = 4
    temperatures: tuple[float, ...] = DEFAULT_BRANCH_TEMPERATURES
    max_turns_per_branch: int = 8
    max_tokens_per_turn: int = DEFAULT_MAX_TOKENS_PER_TURN
    command_timeout_s: float = DEFAULT_COMMAND_TIMEOUT_S
    task_timeout_s: float = 180.0
    max_active_context_tokens: int = DEFAULT_ACTIVE_CONTEXT_BUDGET
    repo_map_tokens: int = 900
    max_format_nudges: int = 2
    prefer_refold: bool = True
    early_stop_on_verified: bool = False
    loop_repeat_threshold: int = 2
    use_pairwise_judge: bool = False
    enable_step_prm: bool = False
    prm_prune_turn: int = 5
    prm_tau_prune: float = 0.35
    prm_delta_margin: float = 0.15
    prm_model_path: str | None = "auto"
    prm_backend: str = "auto"
    enable_prm_tiebreaker: bool = True
    prm_tiebreaker_model_path: str | None = "auto"
    use_batched_turn1: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "max_tokens_per_turn", min(max(64, int(self.max_tokens_per_turn)), MAX_TOKENS_PER_TURN_CAP))
        object.__setattr__(self, "num_branches", max(1, int(self.num_branches)))
        object.__setattr__(self, "max_turns_per_branch", max(1, int(self.max_turns_per_branch)))
        object.__setattr__(self, "command_timeout_s", max(1.0, float(self.command_timeout_s)))
        object.__setattr__(self, "max_active_context_tokens", max(512, int(self.max_active_context_tokens)))
        object.__setattr__(self, "loop_repeat_threshold", max(2, int(self.loop_repeat_threshold)))
        object.__setattr__(self, "prm_prune_turn", max(1, int(self.prm_prune_turn)))
        norm_prm_backend = str(self.prm_backend or "auto").strip().lower()
        if norm_prm_backend not in ("auto", "sg_metal", "mlx", "heuristic"):
            raise ValueError(
                f"Unsupported prm_backend {self.prm_backend!r}; expected one of 'auto', 'sg_metal', 'mlx', 'heuristic'."
            )
        object.__setattr__(self, "prm_backend", norm_prm_backend)

    def branch_temperatures(self) -> list[float]:
        temps = list(self.temperatures) if self.temperatures else [0.0]
        while len(temps) < self.num_branches:
            temps.append(min(0.85, temps[-1] + 0.15))
        return temps[: self.num_branches]


@dataclass(frozen=True)
class LLMResponse:
    content: str = ""
    tool_calls: tuple[dict[str, Any], ...] = ()
    prompt_tokens: int = 0
    completion_tokens: int = 0


class LLMBackend(Protocol):
    def generate(
        self, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]], temperature: float,
        max_tokens: int, branch_id: str, turn: int,
    ) -> LLMResponse: ...


class CallableLLMBackend:
    """Adapter wrapping a Python callable (direct MLX callback or deterministic mock)."""

    def __init__(self, fn: Callable[..., Any]) -> None:
        self._fn = fn
        sig = inspect.signature(fn)
        self._params = set(sig.parameters.keys())
        self._has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())

    def generate(
        self, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]], temperature: float,
        max_tokens: int, branch_id: str, turn: int,
    ) -> LLMResponse:
        kw = {"tools": tools, "temperature": float(temperature), "max_tokens": min(int(max_tokens), MAX_TOKENS_PER_TURN_CAP), "branch_id": branch_id, "turn": turn}
        raw = self._fn(messages, **(kw if self._has_varkw else {k: v for k, v in kw.items() if k in self._params}))
        if isinstance(raw, LLMResponse):
            return raw
        if isinstance(raw, dict):
            return LLMResponse(content=str(raw.get("content", "") or ""), tool_calls=tuple(raw.get("tool_calls") or ()), prompt_tokens=int(raw.get("prompt_tokens", 0) or 0), completion_tokens=int(raw.get("completion_tokens", 0) or 0))
        return LLMResponse(content=str(raw))


class OpenAICompatibleBackend:
    """Stdlib HTTP client for OpenAI-compatible servers (``spruce serve`` / vLLM / llama.cpp)."""

    def __init__(self, base_url: str, model: str, *, api_key: str = "EMPTY", request_timeout_s: float = 90.0) -> None:
        self.base_url, self.model, self.api_key = base_url.rstrip("/"), model, api_key
        self.request_timeout_s = float(request_timeout_s)

    def generate(
        self, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]], temperature: float,
        max_tokens: int, branch_id: str, turn: int,
    ) -> LLMResponse:
        url = self.base_url if self.base_url.endswith("/chat/completions") else f"{self.base_url}/v1/chat/completions"
        payload = {"model": self.model, "messages": messages, "tools": tools, "temperature": float(temperature), "max_tokens": min(int(max_tokens), MAX_TOKENS_PER_TURN_CAP)}
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}, method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.request_timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        msg = ((data.get("choices") or [{}])[0]).get("message") or {}
        usage = data.get("usage") or {}
        return LLMResponse(content=str(msg.get("content") or ""), tool_calls=tuple(msg.get("tool_calls") or ()), prompt_tokens=int(usage.get("prompt_tokens", 0) or 0), completion_tokens=int(usage.get("completion_tokens", 0) or 0))


class NativeBatchLLMBackend:
    """Zero-copy shared-prefix `B = 1..8` backend over bare-metal `NativeMetalQwen3Engine`.

    Uses `NativeMetalQwen3Engine.generate_batch_shared_prefix(...)` (with `SG_KV_Q8` + screened Q8 head)
    so all `K` branches on Turn 1 share ONE frozen Block-0 `<issue + repo_map>` KV prefix
    with `0 B` copied, while subsequent branch turns hit `reuse_prefix=True`.
    """

    def __init__(
        self,
        engine: Any,
        *,
        top_p: float = 0.95,
        seed: int | None = None,
        prompt_formatter: Callable[[list[dict[str, Any]], list[dict[str, Any]]], str] | None = None,
    ) -> None:
        self.engine = engine
        self.top_p = float(top_p)
        self.seed = seed
        self._prompt_formatter = prompt_formatter
        self.batch_calls: int = 0
        self.single_calls: int = 0

    def format_prompt(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> str:
        if self._prompt_formatter is not None:
            return self._prompt_formatter(messages, tools)
        tok = getattr(self.engine, "tokenizer", None)
        if tok is not None and hasattr(tok, "apply_chat_template"):
            try:
                return str(
                    tok.apply_chat_template(
                        messages,
                        tools=tools if tools else None,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
            except TypeError:
                return str(
                    tok.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
        parts: list[str] = []
        if tools:
            parts.append(f"[TOOLS]\n{json.dumps(tools, sort_keys=True)}")
        for msg in messages:
            role = str(msg.get("role", "user")).upper()
            content = str(msg.get("content") or "")
            parts.append(f"{role}:\n{content}")
        parts.append("ASSISTANT:\n")
        return "\n\n".join(parts)

    def generate(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]],
        temperature: float,
        max_tokens: int,
        branch_id: str,
        turn: int,
    ) -> LLMResponse:
        self.single_calls += 1
        prompt_text = self.format_prompt(messages, tools)
        cap = min(int(max_tokens), MAX_TOKENS_PER_TURN_CAP)
        if float(temperature) <= 0.0:
            res = self.engine.generate(
                prompt_text,
                max_new_tokens=cap,
                reuse_prefix=True,
            )
            return LLMResponse(
                content=res.text,
                prompt_tokens=int(res.prompt_tokens),
                completion_tokens=int(res.generated_tokens),
            )
        bres = self.engine.generate_batch_shared_prefix(
            prompt_text,
            batch_size=1,
            max_new_tokens=cap,
            temperatures=[float(temperature)],
            top_p=self.top_p,
            seed=self.seed,
            reuse_prefix=True,
        )
        return LLMResponse(
            content=bres.texts[0] if bres.texts else "",
            prompt_tokens=int(bres.prompt_tokens),
            completion_tokens=len(bres.token_ids[0]) if bres.token_ids else 0,
        )

    def generate_batch(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]],
        temperatures: Sequence[float],
        max_tokens: int,
        branch_ids: Sequence[str],
        turn: int,
    ) -> list[LLMResponse]:
        """Run up to 8 parallel shared-prefix branches in lockstep (`0 ms` prefix fork!)."""
        temps = [float(t) for t in temperatures]
        if not temps:
            return []
        self.batch_calls += 1
        prompt_text = self.format_prompt(messages, tools)
        cap = min(int(max_tokens), MAX_TOKENS_PER_TURN_CAP)
        out: list[LLMResponse] = []
        # Chunk into <=8-branch native batches (standard K=4 executes in ONE call!)
        for start in range(0, len(temps), 8):
            chunk = temps[start : start + 8]
            chunk_seed = (None if self.seed is None else int(self.seed) + start)
            bres = self.engine.generate_batch_shared_prefix(
                prompt_text,
                batch_size=len(chunk),
                max_new_tokens=cap,
                temperatures=chunk,
                top_p=self.top_p,
                seed=chunk_seed,
                reuse_prefix=True,
                compact_finished=True,
            )
            for idx in range(len(chunk)):
                out.append(
                    LLMResponse(
                        content=bres.texts[idx] if idx < len(bres.texts) else "",
                        prompt_tokens=int(bres.prompt_tokens),
                        completion_tokens=len(bres.token_ids[idx]) if idx < len(bres.token_ids) else 0,
                    )
                )
        return out


def _messages_token_count(messages: Sequence[dict[str, Any]]) -> int:
    return sum(
        6 + estimate_tokens(str(m.get("content") or ""))
        + (estimate_tokens(json.dumps(m["tool_calls"], sort_keys=True, default=str)) if m.get("tool_calls") else 0)
        for m in messages
    )


def _distill_fact_lines(messages: Sequence[dict[str, Any]], max_chars: int = 320) -> str:
    facts: list[str] = []
    for msg in messages:
        body = " ".join(str(msg.get("content") or "").split())
        if body and msg.get("role") == "tool":
            facts.append(f"{msg.get('name') or 'tool'}: {body[:110]}")
        elif body and msg.get("role") == "assistant":
            facts.append(f"note: {body[:90]}")
    return (" | ".join(facts[-4:]) if facts else "exploration step archived")[:max_chars]


def _canonicalize_value(val: Any) -> Any:
    if isinstance(val, Mapping):
        return {str(k): _canonicalize_value(v) for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))}
    if isinstance(val, (list, tuple)):
        return [_canonicalize_value(x) for x in val]
    if isinstance(val, str):
        return " ".join(val.strip().split())
    return val


def extract_error_signature(output: str) -> str:
    """Normalize an exception / traceback / tool-failure signature (matching ``coding_step_prm``)."""
    raw = str(output or "").strip()
    if not raw:
        return ""
    search_text = raw
    if raw.startswith("{") and ("compact_traceback" in raw or "error" in raw):
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                if obj.get("passed") is True and not obj.get("error"):
                    return ""
                parts = [
                    str(obj.get("compact_traceback") or ""),
                    str(obj.get("syntax_error") or ""),
                    str(obj.get("error") or ""),
                ]
                joined = "\n".join(p for p in parts if p.strip())
                if joined:
                    search_text = joined
        except Exception:
            pass

    matches = _EXCEPTION_LINE_RE.findall(search_text)
    if matches:
        sig = " ".join(matches[-1].split())
    else:
        fail_matches = _TOOL_FAIL_LINE_RE.findall(search_text)
        if not fail_matches:
            return ""
        sig = " ".join(fail_matches[-1].split())

    sig = re.sub(r"0x[0-9a-fA-F]+", "0xADDR", sig)
    sig = re.sub(r"/tmp/[^\s:]+", "/tmp/PATH", sig)
    return sig[:120]


@dataclass(frozen=True)
class LoopBreakEvent:
    """Structured loop-break event emitted when a command or error repeats ``>= threshold`` times."""

    reason: str
    command_label: str
    command_count: int
    error_signature: str
    error_count: int
    directive: str


class LoopDetector:
    """Detects repeat-command and repeat-error entropy collapse and emits a Strategy Pivot Directive."""

    def __init__(self, *, repeat_threshold: int = 2) -> None:
        self.repeat_threshold = max(2, int(repeat_threshold))
        self._call_counts: Counter[str] = Counter()
        self._error_counts: Counter[str] = Counter()
        self.breaks_triggered: int = 0

    @staticmethod
    def normalize_tool_call(name: str, args: Mapping[str, Any] | None) -> tuple[str, str]:
        norm_name = str(name or "").strip().lower()
        canon_args = _canonicalize_value(args or {})
        args_json = json.dumps(canon_args, sort_keys=True, separators=(",", ":"), default=str)
        key = f"{norm_name}:{args_json}"
        short_args = args_json if len(args_json) <= 100 else args_json[:97] + "..."
        return key, f"{norm_name}({short_args})"

    def observe(
        self, name: str, args: Mapping[str, Any] | None, output: str = ""
    ) -> LoopBreakEvent | None:
        norm_name = str(name or "").strip().lower()
        if norm_name == "submit_patch":
            return None
        call_key, cmd_label = self.normalize_tool_call(norm_name, args)
        self._call_counts[call_key] += 1
        cmd_count = self._call_counts[call_key]

        err_sig = extract_error_signature(output)
        err_count = 0
        if err_sig:
            self._error_counts[err_sig] += 1
            err_count = self._error_counts[err_sig]

        cmd_loop = cmd_count >= self.repeat_threshold
        err_loop = bool(err_sig) and err_count >= self.repeat_threshold
        if not cmd_loop and not err_loop:
            return None

        self.breaks_triggered += 1
        if cmd_loop and err_loop:
            reason = "repeat_command_and_error"
            detail = (
                f"Repeated command {cmd_label} ({cmd_count}x) AND repeated error `{err_sig}` ({err_count}x)."
            )
        elif cmd_loop:
            reason = "repeat_command"
            detail = f"Repeated identical command {cmd_label} ({cmd_count}x)."
        else:
            reason = "repeat_error"
            detail = f"Repeated identical error `{err_sig}` ({err_count}x)."

        directive = (
            f"STRATEGY PIVOT DIRECTIVE: {detail} "
            "Prior noisy context has been folded. Do NOT repeat the same command or approach. "
            "Inspect a different symbol/file (e.g. callers, callees, or related module) or test a "
            "fundamentally new root-cause hypothesis before editing."
        )
        return LoopBreakEvent(
            reason=reason,
            command_label=cmd_label,
            command_count=cmd_count,
            error_signature=err_sig,
            error_count=err_count,
            directive=directive,
        )


def _parse_pairwise_choice(text: str) -> str:
    raw = str(text or "").strip()
    if not raw:
        return "TIE"
    m_json = _JUDGE_JSON_RE.search(raw)
    if m_json:
        try:
            val = str(json.loads(m_json.group(0)).get("winner", "")).strip().upper()
            if val in ("A", "1", "PATCH A", "PATCH 1"):
                return "A"
            if val in ("B", "2", "PATCH B", "PATCH 2"):
                return "B"
            if val == "TIE":
                return "TIE"
        except Exception:
            pass
    matches = list(_JUDGE_VERDICT_RE.finditer(raw))
    if matches:
        tok = matches[-1].group(1).upper()
        if tok in ("A", "1"):
            return "A"
        if tok in ("B", "2"):
            return "B"
        return "TIE"
    last_lines = [ln.strip().upper() for ln in raw.splitlines() if ln.strip()]
    for ln in reversed(last_lines[-3:]):
        cleaned = re.sub(r"[^A-Z0-9 ]", "", ln).strip()
        if cleaned in ("A", "PATCH A", "1", "PATCH 1"):
            return "A"
        if cleaned in ("B", "PATCH B", "2", "PATCH 2"):
            return "B"
        if cleaned == "TIE":
            return "TIE"
    return "TIE"


def pairwise_judge_diffs(
    backend: LLMBackend,
    issue: str,
    diff_a: str,
    diff_b: str,
    meta_a: Mapping[str, Any] | None = None,
    meta_b: Mapping[str, Any] | None = None,
    *,
    max_tokens: int = 512,
    max_diff_chars: int = 3500,
) -> str:
    """Symmetric order-swapped pairwise diff judge (`temp=0.0`, `max_tokens<=512`).

    Runs both ``(A, B)`` and ``(B, A)`` orderings and returns ``"A"`` or ``"B"`` ONLY when
    both orderings strictly agree; otherwise returns ``"TIE"``.
    """
    norm_a, norm_b = (diff_a or "").strip(), (diff_b or "").strip()
    if norm_a == norm_b:
        return "TIE"
    if not norm_a:
        return "B" if norm_b else "TIE"
    if not norm_b:
        return "A"

    cap_tokens = min(max(64, int(max_tokens)), 512)
    issue_snip = (issue or "").strip()[:1800]

    def _fmt_meta(meta: Mapping[str, Any] | None) -> str:
        if not meta:
            return "{}"
        return json.dumps(dict(meta), sort_keys=True, default=str)[:400]

    def _run_once(first_diff: str, second_diff: str, first_meta: Mapping[str, Any] | None, second_meta: Mapping[str, Any] | None, tag: str) -> str:
        prompt = (
            "You are a strict principal software engineer comparing two candidate git patches for a bug report.\n"
            "Evaluate which patch cleanly fixes the true root cause without overfitting, breaking edge cases, "
            "or introducing unintended side effects.\n\n"
            f"## Issue\n{issue_snip}\n\n"
            f"## Patch A\nMetadata: {_fmt_meta(first_meta)}\n```diff\n{first_diff[:max_diff_chars]}\n```\n\n"
            f"## Patch B\nMetadata: {_fmt_meta(second_meta)}\n```diff\n{second_diff[:max_diff_chars]}\n```\n\n"
            'Respond concisely (1-2 sentences) and finish with exact line: VERDICT: A or VERDICT: B or VERDICT: TIE'
        )
        messages = [
            {"role": "system", "content": "You are an impartial code patch reviewer. Output VERDICT: A, VERDICT: B, or VERDICT: TIE."},
            {"role": "user", "content": prompt},
        ]
        try:
            resp = backend.generate(
                messages,
                tools=[],
                temperature=0.0,
                max_tokens=cap_tokens,
                branch_id=f"judge_{tag}",
                turn=1,
            )
            return _parse_pairwise_choice(resp.content)
        except Exception:
            return "TIE"

    v_ab = _run_once(norm_a, norm_b, meta_a, meta_b, "ab")
    v_ba_raw = _run_once(norm_b, norm_a, meta_b, meta_a, "ba")
    v_ba = "B" if v_ba_raw == "A" else ("A" if v_ba_raw == "B" else "TIE")
    if v_ab == v_ba and v_ab in ("A", "B"):
        return v_ab
    return "TIE"


class ActiveContextFolder:
    """Reversible context folder: immutable Block 0, ``<4K`` active budget, ``ReFold``, ``W=1024`` tail pin."""

    def __init__(
        self, *, max_active_tokens: int = DEFAULT_ACTIVE_CONTEXT_BUDGET, trace_store: TraceLogStore | None = None,
        prefer_refold: bool = True, keep_recent_messages: int = 2,
    ) -> None:
        self.max_active_tokens = max(512, int(max_active_tokens))
        self.trace_store = trace_store if trace_store is not None else TraceLogStore()
        self.keep_recent_messages = max(1, int(keep_recent_messages))
        refold_cls = _load_refold_manager_cls() if prefer_refold else None
        self._refold = refold_cls(block_size=256) if refold_cls is not None else None
        self.backend_name = "sg_context.ReFold" if self._refold is not None else "builtin_fallback"
        self._block0: list[dict[str, Any]] = []
        self._block0_sha256 = ""
        self._folded_notes: list[dict[str, Any]] = []
        self._working: list[dict[str, Any]] = []
        self._pinned_tail: list[tuple[str, str]] = []
        self._pinned_tail_cap: int = DEFAULT_TAIL_PIN_MAX_TOKENS
        self._fold_archive: dict[str, list[dict[str, Any]]] = {}
        self._fold_seq = self._folds_performed = self._unfolds_requested = self._raw_tokens_folded = 0

    @property
    def block0_sha256(self) -> str:
        return self._block0_sha256

    def lock_block0(
        self, *, system_prompt: str, issue_text: str, repo_map: str, tools: Sequence[dict[str, Any]], baseline_summary: str = "",
    ) -> str:
        tool_names = [str(t.get("function", {}).get("name", "")) for t in tools if isinstance(t, dict)]
        sections = [f"## Issue\n{issue_text.strip()}", f"## Repository Map\n{repo_map.strip()}"]
        if baseline_summary.strip():
            sections.append(f"## Baseline Repro Check\n{baseline_summary.strip()}")
        self._block0 = [{"role": "system", "content": system_prompt.strip()}, {"role": "user", "content": "\n\n".join(sections)}]
        canonical = json.dumps({"block0": self._block0, "tools": sorted(tool_names)}, sort_keys=True, separators=(",", ":"))
        self._block0_sha256 = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        if self._refold is not None:
            self._refold.lock_prefix(self._block0)
        return self._block0_sha256

    def clone_for_branch(self, *, trace_store: TraceLogStore | None = None) -> ActiveContextFolder:
        store = trace_store if trace_store is not None else TraceLogStore()
        for rid in self.trace_store.list_refs():
            if not store.has(rid):
                store.save(self.trace_store.get(rid), label=self.trace_store.get_record(rid).label, ref_id=rid)
        cloned = ActiveContextFolder(
            max_active_tokens=self.max_active_tokens, trace_store=store,
            prefer_refold=self._refold is not None, keep_recent_messages=self.keep_recent_messages,
        )
        cloned._block0 = copy.deepcopy(self._block0)
        cloned._block0_sha256 = self._block0_sha256
        cloned._pinned_tail = list(self._pinned_tail)
        cloned._pinned_tail_cap = self._pinned_tail_cap
        if cloned._refold is not None and cloned._block0:
            cloned._refold.lock_prefix(cloned._block0)
        return cloned

    def _render_tail_content(self, items: Sequence[tuple[str, str]]) -> str:
        parts = ["## Pinned Active Code (W=1024 Tail)"]
        for lbl, snippet in items:
            parts.append(f"### {lbl}\n{snippet}")
        return "\n\n".join(parts)

    def _tail_messages(self) -> list[dict[str, Any]]:
        if not self._pinned_tail:
            return []
        return [{"role": "user", "content": self._render_tail_content(self._pinned_tail)}]

    def _trim_pinned_tail_to_tokens(self, token_cap: int) -> None:
        cap = min(max(32, int(token_cap)), TAIL_PIN_HARD_CAP_TOKENS)
        while len(self._pinned_tail) > 1 and _messages_token_count(self._tail_messages()) > cap:
            self._pinned_tail.pop(0)
        if self._pinned_tail and _messages_token_count(self._tail_messages()) > cap:
            lbl, body = self._pinned_tail[-1]
            header_tok = 6 + estimate_tokens(f"## Pinned Active Code (W=1024 Tail)\n\n### {lbl}\n")
            avail_tok = max(8, cap - header_tok - 4)
            max_chars = max(32, avail_tok * 4)
            trimmed = body if len(body) <= max_chars else body[: max(16, max_chars - 16)].rstrip() + "\n... [tail-trimmed]"
            self._pinned_tail[-1] = (lbl, trimmed)
            while self._pinned_tail and _messages_token_count(self._tail_messages()) > cap and len(self._pinned_tail[-1][1]) > 24:
                lbl_c, body_c = self._pinned_tail[-1]
                self._pinned_tail[-1] = (lbl_c, body_c[: max(16, (len(body_c) * 3) // 4)].rstrip())

    def pin_tail_snippet(self, label: str, content: str, *, max_tokens: int = DEFAULT_TAIL_PIN_MAX_TOKENS) -> None:
        """Pin recent read/edited code hunk(s) at the tail of ``build_messages()`` inside Gemma-4's ``W=1024`` window."""
        body = str(content or "").strip()
        if not body:
            return
        lbl = " ".join(str(label or "code").split())[:80]
        cap = min(max(64, int(max_tokens)), TAIL_PIN_HARD_CAP_TOKENS)
        self._pinned_tail_cap = cap
        self._pinned_tail = [(k, v) for k, v in self._pinned_tail if k != lbl]
        self._pinned_tail.append((lbl, body))
        self._trim_pinned_tail_to_tokens(cap)
        if self.active_tokens() > self.max_active_tokens:
            self.fold_if_needed(force=False)
        if self.active_tokens() > self.max_active_tokens and self._pinned_tail:
            non_tail_tok = _messages_token_count(self._block0 + self._folded_notes + self._working)
            remaining = self.max_active_tokens - non_tail_tok
            if remaining < 32:
                self._pinned_tail.clear()
            else:
                self._trim_pinned_tail_to_tokens(min(cap, remaining))

    def clear_pinned_tail(self) -> None:
        self._pinned_tail.clear()

    def append_message(self, message: dict[str, Any], *, auto_fold: bool = True) -> None:
        self._working.append(copy.deepcopy(message))
        if auto_fold:
            self.fold_if_needed()

    def build_messages(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._block0 + self._folded_notes + self._working + self._tail_messages())

    def active_tokens(self) -> int:
        return _messages_token_count(self._block0 + self._folded_notes + self._working + self._tail_messages())

    def block0_preserved(self) -> bool:
        built = self.build_messages()
        return (not self._block0) or (len(built) >= len(self._block0) and built[: len(self._block0)] == self._block0)

    def fold_if_needed(self, *, force: bool = False) -> bool:
        """Fold older verbose exploration turns into compact verified facts strictly under budget."""
        if not self._working or (not force and self.active_tokens() <= self.max_active_tokens):
            return False
        keep = self.keep_recent_messages if len(self._working) > self.keep_recent_messages else 0
        split_idx = len(self._working) - keep
        while 0 < split_idx < len(self._working) and self._working[split_idx].get("role") == "tool":
            split_idx += 1
        split_idx = len(self._working) if split_idx <= 0 else split_idx

        chunk, remaining = self._working[:split_idx], self._working[split_idx:]
        raw_tokens = _messages_token_count(chunk)
        self._fold_seq += 1
        branch_id, summary_fact = f"fold_{self._fold_seq:04d}", _distill_fact_lines(chunk)
        if self._refold is not None:
            br = self._refold.branch(copy.deepcopy(self._block0 + self._folded_notes), f"swe_explore_{self._fold_seq}", readonly_tools_only=False, branch_id=branch_id)
            for msg in chunk:
                br.append_message(msg)
            fb = self._refold.fold(br, verified_outcome=summary_fact, append_to_parent=False)
            handle, note_content = fb.handle, fb.rendered
        else:
            handle = f"fold://{branch_id}"
            note_content = f"[{handle} | {len(chunk)} msgs folded ({raw_tokens} tok) | verified_facts: {summary_fact} | call unfold_trace({handle!r})]"

        self._fold_archive[handle] = copy.deepcopy(chunk)
        self._folded_notes.append({"role": "user", "content": note_content})
        self._working = remaining
        self._folds_performed += 1
        self._raw_tokens_folded += raw_tokens

        while len(self._folded_notes) > 2 and self.active_tokens() > self.max_active_tokens:
            self.trace_store.save(str(self._folded_notes.pop(0).get("content", "")), label="coalesced_fold")

        if self._working and self.active_tokens() > self.max_active_tokens:
            last = self._working[-1]
            raw_body = str(last.get("content") or "")
            if len(raw_body) > 400:
                rec = self.trace_store.save(raw_body, label="oversized_turn")
                other_tok = _messages_token_count(self._block0 + self._folded_notes + self._working[:-1] + self._tail_messages())
                avail_chars = max(160, (self.max_active_tokens - other_tok - 40) * 4)
                last["content"] = f"{raw_body[:avail_chars].rstrip()}\n... [folded to fit <4K context; call unfold_trace({rec.ref_id!r})]"

        if self.active_tokens() > self.max_active_tokens and self._pinned_tail:
            non_tail_tok = _messages_token_count(self._block0 + self._folded_notes + self._working)
            remaining_tok = self.max_active_tokens - non_tail_tok
            if remaining_tok < 32:
                self._pinned_tail.clear()
            else:
                self._trim_pinned_tail_to_tokens(min(self._pinned_tail_cap, remaining_tok))
        return True

    def unfold_trace(self, ref_id: str, *, max_chars: int = 3000) -> str:
        rid = ref_id.strip()
        self._unfolds_requested += 1
        if self.trace_store.has(rid):
            raw = self.trace_store.get(rid)
            return raw if len(raw) <= max_chars else raw[:max_chars] + "\n... [slice truncated]"
        if rid in self._fold_archive:
            raw_msgs = self._refold.unfold(rid) if self._refold is not None else self._fold_archive[rid]
            rendered = json.dumps(raw_msgs, indent=2, ensure_ascii=False)
            return rendered if len(rendered) <= max_chars else rendered[:max_chars] + "\n..."
        return f"ERROR: unknown trace or fold ref_id {rid!r}."

    def telemetry(self) -> dict[str, Any]:
        tail_msgs = self._tail_messages()
        return {
            "backend": self.backend_name, "block0_sha256": self._block0_sha256, "block0_preserved": self.block0_preserved(),
            "active_tokens": self.active_tokens(), "max_active_tokens": self.max_active_tokens, "folds_performed": self._folds_performed,
            "unfolds_requested": self._unfolds_requested, "raw_tokens_folded": self._raw_tokens_folded, "archived_traces": len(self.trace_store.list_refs()),
            "pinned_tail_count": len(self._pinned_tail), "pinned_tail_tokens": _messages_token_count(tail_msgs) if tail_msgs else 0,
        }


def _run_git(repo_root: Path, args: Sequence[str], timeout_s: float = 30.0) -> tuple[int, str]:
    proc = subprocess.Popen(
        ["git", *args], cwd=str(repo_root), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", start_new_session=True,
    )
    try:
        out, _ = proc.communicate(timeout=timeout_s)
        return int(proc.returncode or 0), out or ""
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except OSError:
            proc.kill()
        proc.communicate()
        return 124, f"git {' '.join(args)} timed out after {timeout_s}s"


class WorktreeBranchPool:
    """Manages isolated ``git worktree`` checkouts with guaranteed ``git worktree remove --force``."""

    def __init__(self, repo_root: str | Path, *, base_ref: str = "HEAD") -> None:
        self.repo_root = Path(repo_root).resolve()
        self.base_ref = base_ref
        self._tmp_dir: Path | None = None
        self._active_worktrees: list[Path] = []

    def __enter__(self) -> WorktreeBranchPool:
        self._tmp_dir = Path(tempfile.mkdtemp(prefix="sg_swe_wt_")).resolve()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.cleanup()

    def create_branch(self, branch_name: str) -> Path:
        if self._tmp_dir is None:
            self._tmp_dir = Path(tempfile.mkdtemp(prefix="sg_swe_wt_")).resolve()
        safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in branch_name)
        wt_path = self._tmp_dir / safe
        rc, out = _run_git(self.repo_root, ["worktree", "add", "--detach", str(wt_path), self.base_ref])
        if rc != 0:
            raise RuntimeError(f"git worktree add failed (rc={rc}): {out.strip()}")
        self._active_worktrees.append(wt_path)
        return wt_path

    def remove_branch(self, wt_path: Path) -> None:
        _run_git(self.repo_root, ["worktree", "remove", "--force", str(wt_path)])
        shutil.rmtree(wt_path, ignore_errors=True)
        if wt_path in self._active_worktrees:
            self._active_worktrees.remove(wt_path)

    def cleanup(self) -> None:
        for wt_path in list(self._active_worktrees):
            try:
                self.remove_branch(wt_path)
            except Exception:
                shutil.rmtree(wt_path, ignore_errors=True)
        self._active_worktrees.clear()
        _run_git(self.repo_root, ["worktree", "prune"])
        if self._tmp_dir is not None:
            shutil.rmtree(self._tmp_dir, ignore_errors=True)
            self._tmp_dir = None


def build_swe_tool_schemas() -> list[dict[str, Any]]:
    """Deterministic sorted OpenAI tool schemas (``code_tools`` + ``unfold_trace`` + ``submit_patch``)."""
    schemas = list(build_code_tool_schemas())
    schemas.append({"type": "function", "function": {"name": "submit_patch", "description": "Verify tests and submit the current clean git diff HEAD as final patch.", "parameters": {"additionalProperties": False, "properties": {"summary": {"type": "string"}}, "required": [], "type": "object"}}})
    schemas.append({"type": "function", "function": {"name": "unfold_trace", "description": "Losslessly retrieve an archived raw test log or folded trace by ref_id.", "parameters": {"additionalProperties": False, "properties": {"max_chars": {"type": "integer"}, "ref_id": {"type": "string"}}, "required": ["ref_id"], "type": "object"}}})
    schemas.sort(key=lambda s: s["function"]["name"])
    return schemas


def _extract_calls_from_response(response: LLMResponse) -> tuple[str, list[ParsedToolCall]]:
    calls: list[ParsedToolCall] = []
    for idx, tc in enumerate(response.tool_calls):
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        name = str(fn.get("name") or tc.get("name") or "").strip()
        if not name:
            continue
        raw_args = fn.get("arguments", tc.get("arguments", {}))
        if isinstance(raw_args, str):
            try:
                parsed_args = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError:
                parsed_args = {}
        else:
            parsed_args = raw_args if isinstance(raw_args, dict) else {}
        calls.append(ParsedToolCall(id=str(tc.get("id") or f"tc_{idx + 1}"), name=name, arguments=parsed_args if isinstance(parsed_args, dict) else {}, dialect="openai_structured"))
    if calls:
        return (response.content or ""), calls
    vis, parsed = extract_universal_tool_calls(response.content or "")
    if parsed:
        return vis, parsed
    text = (response.content or "").strip()
    if "{" in text and "}" in text:
        try:
            obj = json.loads(text[text.find("{") : text.rfind("}") + 1])
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict) and isinstance(obj.get("tool"), str):
            args = obj.get("args", obj.get("arguments", {}))
            calls.append(ParsedToolCall(id="tc_json_1", name=obj["tool"].strip(), arguments=args if isinstance(args, dict) else {}, dialect="json_alias"))
            return "", calls
    return (response.content or ""), calls


@dataclass
class BranchOutcome:
    branch_id: str
    temperature: float
    turns_used: int
    format_nudges: int
    auto_captured: bool
    submitted: bool
    repro_passed: bool
    regression_passed: bool
    git_diff_clean: bool
    diff_lines: int
    diff: str
    changed_files: tuple[str, ...]
    diff_sha256: str
    consensus_votes: int = 1
    syntax_rollbacks: int = 0
    tool_timeouts: int = 0
    loop_breaks: int = 0
    prm_pruned: bool = False
    prm_p_resolve: float | None = None
    elapsed_s: float = 0.0
    context_telemetry: dict[str, Any] = field(default_factory=dict)

    @property
    def score_tuple(self) -> tuple[int, int, int, int, int]:
        """Exact ranking: ``(repro_passed, regression_passed, git_diff_clean, -diff_lines, consensus_votes)``."""
        return (int(self.repro_passed), int(self.regression_passed), int(self.git_diff_clean), -int(self.diff_lines), int(self.consensus_votes))

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "score_tuple": list(self.score_tuple)}


@dataclass
class SWESearchResult:
    solved: bool
    winning_diff: str
    winning_branch: BranchOutcome | None
    branches: list[BranchOutcome]
    baseline_repro: ScopedTestResult
    elapsed_s: float
    total_format_nudges: int
    worktrees_leaked: int
    prm_backend_used: str = ""
    prm_model_used: str = ""
    prm_tiebreaker_used: bool = False
    prm_tiebreaker_scores: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "solved": self.solved, "winning_branch_id": self.winning_branch.branch_id if self.winning_branch else None,
            "winning_score": list(self.winning_branch.score_tuple) if self.winning_branch else None,
            "winning_diff_lines": self.winning_branch.diff_lines if self.winning_branch else 0,
            "branches": [b.to_dict() for b in self.branches], "elapsed_s": round(self.elapsed_s, 3),
            "total_format_nudges": self.total_format_nudges, "worktrees_leaked": self.worktrees_leaked,
            "prm_backend_used": self.prm_backend_used, "prm_model_used": self.prm_model_used,
            "prm_tiebreaker_used": self.prm_tiebreaker_used,
            "prm_tiebreaker_scores": dict(self.prm_tiebreaker_scores),
        }


def _resolve_prm_model_path(
    model_path_spec: str | Path | None,
    *,
    kind: str = "fast",
) -> Path | None:
    from sg_infer.harness.coding_step_prm import (
        discover_local_prm_model,
        is_valid_prm_checkpoint_dir,
    )

    if model_path_spec is None:
        return None
    raw = str(model_path_spec).strip()
    if not raw:
        return None
    if raw.lower() == "auto":
        return discover_local_prm_model("tiebreaker" if kind == "tiebreaker" else "fast")
    cand = Path(raw).expanduser()
    if is_valid_prm_checkpoint_dir(cand):
        return cand.resolve()
    return None


def _build_coding_step_prm(
    *,
    model_path_spec: str | Path | None,
    requested_backend: str,
    kind: str,
    tau_prune: float,
    delta_margin: float,
) -> Any:
    from sg_infer.harness.coding_step_prm import CodingStepPRM

    backend_norm = str(requested_backend or "auto").strip().lower()
    if backend_norm == "heuristic" or model_path_spec is None or not str(model_path_spec).strip():
        return CodingStepPRM(
            backend="heuristic",
            tau_prune=tau_prune,
            delta_margin=delta_margin,
        )

    resolved_path = _resolve_prm_model_path(model_path_spec, kind=kind)
    if resolved_path is None:
        logger.info(
            "ExecStepPRM (%s) checkpoint not found for %r; falling back to heuristic.",
            kind,
            model_path_spec,
        )
        return CodingStepPRM(
            backend="heuristic",
            tau_prune=tau_prune,
            delta_margin=delta_margin,
        )

    target_backend: Any = "sg_metal" if backend_norm == "auto" else backend_norm
    try:
        return CodingStepPRM(
            model_path=resolved_path,
            backend=target_backend,
            tau_prune=tau_prune,
            delta_margin=delta_margin,
        )
    except Exception as exc:
        logger.warning(
            "ExecStepPRM (%s, backend=%s, path=%s) failed to load (%s); falling back to heuristic.",
            kind,
            target_backend,
            resolved_path,
            exc,
        )
        return CodingStepPRM(
            backend="heuristic",
            tau_prune=tau_prune,
            delta_margin=delta_margin,
        )


def _branch_outcome_to_trace(outcome: BranchOutcome, *, max_turns: int = 8) -> Any:
    from sg_infer.harness.coding_step_prm import BranchTrace, TurnSnapshot

    turns: list[TurnSnapshot] = []
    if outcome.changed_files or outcome.diff.strip():
        turns.append(
            TurnSnapshot(
                turn_idx=max(1, outcome.turns_used - 1),
                tool_name="edit_hunk",
                command_or_action=",".join(outcome.changed_files) or "patch",
                output_tail=f"APPLIED ({outcome.diff_lines} lines)",
                exit_code=0,
                files_edited=outcome.changed_files,
            )
        )
    passed = bool(outcome.repro_passed and outcome.regression_passed)
    turns.append(
        TurnSnapshot(
            turn_idx=max(1, outcome.turns_used),
            tool_name="run_scoped_tests",
            command_or_action="verify_worktree",
            output_tail=json.dumps(
                {
                    "passed": passed,
                    "exit_code": 0 if passed else 1,
                    "passed_count": 1 if passed else 0,
                    "failed_count": 0 if passed else 1,
                    "error_count": 0,
                }
            ),
            exit_code=0 if passed else 1,
            passed_count=1 if passed else 0,
            failed_count=0 if passed else 1,
            error_count=0,
        )
    )
    return BranchTrace(
        branch_id=outcome.branch_id,
        turns=tuple(turns),
        current_diff=outcome.diff,
        modified_files=outcome.changed_files,
        max_turns=max_turns,
        ast_valid_override=True,
        format_nudges=outcome.format_nudges,
    )


_SYSTEM_PROMPT = (
    "You are a surgical software engineer fixing a verified bug in a git repository.\n"
    "1. Inspect symbols with find_symbol / read_symbol before editing.\n"
    "2. Apply minimal, exact patches using edit_hunk (AST-checked).\n"
    "3. Run run_scoped_tests after editing to confirm repro + regressions pass.\n"
    "4. Call submit_patch once tests pass. Keep reasoning concise and emit one tool call per turn."
)
_FORMAT_NUDGE_MSG = (
    "Reminder: emit one tool call from [find_symbol, read_symbol, edit_hunk, run_scoped_tests, unfold_trace, submit_patch]. "
    'JSON example: {"name": "read_symbol", "arguments": {"path": "pkg/mod.py", "symbol_or_lines": "fn"}} '
    'or {"name": "submit_patch", "arguments": {"summary": "done"}}.'
)


class TreeSearchSWEAgent:
    """Repro-first K-branch worktree tree-search SWE agent with active ReFold context control."""

    def __init__(
        self,
        backend: LLMBackend,
        config: SWESearchConfig | None = None,
        *,
        step_prm: Any | None = None,
        tiebreaker_prm: Any | None = None,
    ) -> None:
        self.backend = backend
        self.config = config or SWESearchConfig()
        self.tools = build_swe_tool_schemas()
        self.tiebreaker_prm = tiebreaker_prm
        self._owns_step_prm = False
        if step_prm is not None:
            self.step_prm = step_prm
        elif self.config.enable_step_prm:
            self.step_prm = _build_coding_step_prm(
                model_path_spec=self.config.prm_model_path,
                requested_backend=self.config.prm_backend,
                kind="fast",
                tau_prune=self.config.prm_tau_prune,
                delta_margin=self.config.prm_delta_margin,
            )
            self._owns_step_prm = True
        else:
            self.step_prm = None

    def close(self) -> None:
        """Release any owned step PRM engine resources."""
        if self._owns_step_prm and self.step_prm is not None:
            if hasattr(self.step_prm, "close"):
                try:
                    self.step_prm.close()
                except Exception:
                    pass
            self.step_prm = None
            self._owns_step_prm = False
            gc.collect()

    def _execute_tool(
        self, wt_root: Path, call: ParsedToolCall, folder: ActiveContextFolder, *, repro_cmd: str, counters: dict[str, int]
    ) -> tuple[str, bool]:
        name, args = call.name, call.arguments
        try:
            if name == "build_repo_map":
                return build_repo_map(wt_root, max_files=int(args.get("max_files", 120)), max_tokens=min(int(args.get("max_tokens", self.config.repo_map_tokens)), 1200), focus_paths=args.get("focus_paths"), focus_symbols=args.get("focus_symbols")).rendered, False
            if name == "find_symbol":
                return find_symbol(wt_root, str(args.get("name", "")), max_results=int(args.get("max_results", 20)), include_references=bool(args.get("include_references", True))).rendered, False
            if name == "read_symbol":
                rendered = str(read_symbol(wt_root, str(args.get("path", "")), args.get("symbol_or_lines", "1-80"), context=int(args.get("context", 5))))
                if rendered and not rendered.startswith("ERROR"):
                    folder.pin_tail_snippet(f"read:{args.get('path', '')}:{args.get('symbol_or_lines', '')}", rendered, max_tokens=DEFAULT_TAIL_PIN_MAX_TOKENS)
                return rendered, False
            if name == "edit_hunk":
                res = edit_hunk(wt_root, str(args.get("path", "")), str(args.get("old_str", "")), str(args.get("new_str", "")), check_syntax=bool(args.get("check_syntax", True)), symbol=args.get("symbol"))
                if res.rolled_back:
                    counters["syntax_rollbacks"] += 1
                if res.ok:
                    preview = res.diff_preview[:1200]
                    folder.pin_tail_snippet(f"edit:{res.path}", preview, max_tokens=DEFAULT_TAIL_PIN_MAX_TOKENS)
                    return f"APPLIED {res.path} (+{res.lines_added}/-{res.lines_removed})\n{preview}", False
                return f"EDIT_FAILED ({res.path}): {res.error}", False
            if name == "run_scoped_tests":
                req_timeout = float(args.get("timeout_s", self.config.command_timeout_s))
                res = run_scoped_tests(wt_root, str(args.get("test_cmd") or repro_cmd), timeout_s=min(max(1.0, req_timeout), self.config.command_timeout_s), trace_store=folder.trace_store)
                if res.timed_out:
                    counters["tool_timeouts"] += 1
                return json.dumps(res.to_dict(), indent=2), False
            if name == "unfold_trace":
                return folder.unfold_trace(str(args.get("ref_id", "")), max_chars=int(args.get("max_chars", 3000))), False
            if name == "submit_patch":
                diff_res = capture_clean_git_diff(wt_root, timeout_s=self.config.command_timeout_s)
                return f"SUBMIT_CAPTURED: files={list(diff_res.changed_files)}, diff_lines={diff_res.diff_lines}, clean={diff_res.clean}", True
            return f"UNKNOWN_TOOL {name!r}. Valid: {', '.join(t['function']['name'] for t in self.tools)}", False
        except Exception as exc:
            return f"TOOL_ERROR ({name}): {type(exc).__name__}: {exc}", False

    def _verify_worktree(
        self, wt_root: Path, *, repro_cmd: str, regression_cmd: str | None, trace_store: TraceLogStore
    ) -> tuple[bool, bool, GitDiffCheckResult]:
        diff_res = capture_clean_git_diff(wt_root, timeout_s=self.config.command_timeout_s)
        repro = run_scoped_tests(wt_root, repro_cmd, timeout_s=self.config.command_timeout_s, trace_store=trace_store)
        reg_passed = (
            run_scoped_tests(wt_root, regression_cmd, timeout_s=self.config.command_timeout_s, trace_store=trace_store).passed
            if regression_cmd and regression_cmd.strip() != repro_cmd.strip()
            else repro.passed
        )
        return repro.passed, reg_passed, diff_res

    def _run_branch(
        self, *, branch_id: str, wt_root: Path, temperature: float, base_folder: ActiveContextFolder,
        repro_cmd: str, regression_cmd: str | None, deadline: float,
        issue: str = "", repo_map_rendered: str = "",
        turn1_response: LLMResponse | None = None,
        best_seen_p: float | None = None,
        has_verified_survivor: bool = False,
        can_prune_this_branch: bool = False,
        trace_sink: dict[str, Any] | None = None,
    ) -> BranchOutcome:
        t0, folder = time.monotonic(), base_folder.clone_for_branch()
        counters, format_nudges, turns_used = {"syntax_rollbacks": 0, "tool_timeouts": 0, "loop_breaks": 0}, 0, 0
        detector = LoopDetector(repeat_threshold=self.config.loop_repeat_threshold)
        auto_captured = submitted = prm_pruned = False
        prm_p_resolve: float | None = None

        for turn in range(1, self.config.max_turns_per_branch + 1):
            if time.monotonic() >= deadline:
                break
            turns_used = turn
            if turn == 1 and turn1_response is not None:
                response = turn1_response
            else:
                response = self.backend.generate(
                    folder.build_messages(), tools=self.tools, temperature=temperature,
                    max_tokens=self.config.max_tokens_per_turn, branch_id=branch_id, turn=turn,
                )
            vis_content, calls = _extract_calls_from_response(response)
            if not calls:
                repro_ok, reg_ok, diff_chk = self._verify_worktree(wt_root, repro_cmd=repro_cmd, regression_cmd=regression_cmd, trace_store=folder.trace_store)
                if diff_chk.diff.strip() and repro_ok and reg_ok and diff_chk.clean:
                    auto_captured = True
                    break
                folder.append_message({"role": "assistant", "content": response.content or ""})
                if format_nudges < self.config.max_format_nudges:
                    format_nudges += 1
                    folder.append_message({"role": "user", "content": _FORMAT_NUDGE_MSG})
            else:
                folder.append_message({"role": "assistant", "content": vis_content, "tool_calls": [c.to_openai_tool_call() for c in calls]}, auto_fold=False)
                for call in calls:
                    output, is_submit = self._execute_tool(wt_root, call, folder, repro_cmd=repro_cmd, counters=counters)
                    folder.append_message({"role": "tool", "name": call.name, "tool_call_id": call.id, "content": output}, auto_fold=True)
                    if is_submit:
                        submitted = True
                        break
                    loop_ev = detector.observe(call.name, call.arguments, output)
                    if loop_ev is not None:
                        counters["loop_breaks"] += 1
                        folder.fold_if_needed(force=True)
                        folder.append_message({"role": "user", "content": loop_ev.directive}, auto_fold=True)
                if submitted:
                    break

            # Execution-Aware Coding Step-PRM Turn-5 Pruning Gate (safety-first: never prunes sole branch!)
            if (
                self.step_prm is not None
                and turn == self.config.prm_prune_turn
                and turn < self.config.max_turns_per_branch
            ):
                from sg_infer.harness.coding_step_prm import BranchTrace

                cur_diff = capture_clean_git_diff(wt_root, timeout_s=self.config.command_timeout_s)
                btrace = BranchTrace.from_swe_messages(
                    branch_id,
                    folder.build_messages(),
                    current_diff=cur_diff.diff,
                    modified_files=cur_diff.changed_files,
                    worktree_path=wt_root,
                    max_turns=self.config.max_turns_per_branch,
                    format_nudges=format_nudges,
                )
                chk = self.step_prm.should_prune_single_branch(
                    issue,
                    repo_map_rendered,
                    btrace,
                    best_seen_p=best_seen_p,
                    has_verified_survivor=has_verified_survivor,
                    turn=turn,
                )
                prm_p_resolve = float(chk.score.p_resolve)
                if chk.should_prune and can_prune_this_branch:
                    prm_pruned = True
                    break

        repro_passed, reg_passed, diff_res = self._verify_worktree(wt_root, repro_cmd=repro_cmd, regression_cmd=regression_cmd, trace_store=folder.trace_store)
        norm_diff = diff_res.diff.strip()
        diff_sha = hashlib.sha256(norm_diff.encode("utf-8")).hexdigest() if norm_diff else ""
        if not submitted and not auto_captured and norm_diff and repro_passed and reg_passed:
            auto_captured = True
        if trace_sink is not None:
            from sg_infer.harness.coding_step_prm import BranchTrace, _check_worktree_python_ast

            ast_ok = _check_worktree_python_ast(str(wt_root), diff_res.changed_files)
            trace_sink[branch_id] = BranchTrace.from_swe_messages(
                branch_id,
                folder.build_messages(),
                current_diff=diff_res.diff,
                modified_files=diff_res.changed_files,
                worktree_path=None,
                max_turns=self.config.max_turns_per_branch,
                format_nudges=format_nudges,
                ast_valid_override=ast_ok,
            )
        return BranchOutcome(
            branch_id=branch_id, temperature=temperature, turns_used=turns_used, format_nudges=format_nudges,
            auto_captured=auto_captured, submitted=submitted, repro_passed=repro_passed, regression_passed=reg_passed,
            git_diff_clean=diff_res.clean, diff_lines=diff_res.diff_lines, diff=diff_res.diff,
            changed_files=diff_res.changed_files, diff_sha256=diff_sha,
            syntax_rollbacks=counters["syntax_rollbacks"], tool_timeouts=counters["tool_timeouts"],
            loop_breaks=counters["loop_breaks"],
            prm_pruned=prm_pruned, prm_p_resolve=prm_p_resolve,
            elapsed_s=time.monotonic() - t0, context_telemetry=folder.telemetry(),
        )

    def _run_prm_tiebreaker(
        self,
        candidates: Sequence[BranchOutcome],
        *,
        issue: str,
        repo_map_rendered: str,
        branch_traces: Mapping[str, Any],
        fallback_winner: BranchOutcome,
    ) -> tuple[BranchOutcome, bool, dict[str, float]]:
        tb_prm: Any | None = None
        owns_tb = False
        try:
            if self.tiebreaker_prm is not None:
                tb_prm = self.tiebreaker_prm
            else:
                backend_norm = str(self.config.prm_backend or "auto").strip().lower()
                tb_spec = self.config.prm_tiebreaker_model_path
                if backend_norm == "heuristic" or tb_spec is None or not str(tb_spec).strip():
                    tb_prm = _build_coding_step_prm(
                        model_path_spec=None,
                        requested_backend="heuristic",
                        kind="tiebreaker",
                        tau_prune=self.config.prm_tau_prune,
                        delta_margin=self.config.prm_delta_margin,
                    )
                    owns_tb = True
                else:
                    resolved_tb = _resolve_prm_model_path(tb_spec, kind="tiebreaker")
                    if resolved_tb is not None:
                        tb_prm = _build_coding_step_prm(
                            model_path_spec=resolved_tb,
                            requested_backend=backend_norm,
                            kind="tiebreaker",
                            tau_prune=self.config.prm_tau_prune,
                            delta_margin=self.config.prm_delta_margin,
                        )
                        owns_tb = True
                    elif self.step_prm is not None:
                        tb_prm = self.step_prm
                        owns_tb = False
                    else:
                        tb_prm = _build_coding_step_prm(
                            model_path_spec=None,
                            requested_backend="heuristic",
                            kind="tiebreaker",
                            tau_prune=self.config.prm_tau_prune,
                            delta_margin=self.config.prm_delta_margin,
                        )
                        owns_tb = True

            traces = [
                branch_traces[c.branch_id]
                if c.branch_id in branch_traces
                else _branch_outcome_to_trace(c, max_turns=self.config.max_turns_per_branch)
                for c in candidates
            ]
            turn_hint = max((c.turns_used for c in candidates), default=self.config.prm_prune_turn)

            if hasattr(tb_prm, "rank_candidates") and callable(getattr(tb_prm, "rank_candidates")):
                rank_fn = tb_prm.rank_candidates
                rank_sig = inspect.signature(rank_fn)
                rank_kw = {"turn": turn_hint} if ("turn" in rank_sig.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in rank_sig.parameters.values())) else {}
                scored_list = list(rank_fn(issue, repo_map_rendered, traces, **rank_kw))
            else:
                if hasattr(tb_prm, "warm_issue_prefix") and callable(getattr(tb_prm, "warm_issue_prefix")):
                    tb_prm.warm_issue_prefix(issue, repo_map_rendered)
                score_fn = tb_prm.score_branch
                score_sig = inspect.signature(score_fn)
                score_kw = {"turn": turn_hint} if ("turn" in score_sig.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in score_sig.parameters.values())) else {}
                scored_list = [score_fn(issue, repo_map_rendered, tr, **score_kw) for tr in traces]

            by_bid = {str(getattr(sc, "branch_id", "")): sc for sc in scored_list}
            scores_map: dict[str, float] = {}
            for cand in candidates:
                sc = by_bid.get(cand.branch_id)
                if sc is not None:
                    scores_map[cand.branch_id] = round(float(getattr(sc, "p_resolve", 0.0)), 6)

            if not scores_map:
                return fallback_winner, False, {}

            def _rank_key(cand: BranchOutcome) -> tuple[float, float, tuple[int, int, int, int, int]]:
                sc = by_bid.get(cand.branch_id)
                p_res = float(getattr(sc, "p_resolve", -1.0)) if sc is not None else -1.0
                margin = float(getattr(sc, "llm_margin", -1e9)) if sc is not None else -1e9
                return (p_res, margin, cand.score_tuple)

            best = max(candidates, key=_rank_key)
            return best, True, scores_map
        except Exception as exc:
            logger.warning("ExecStepPRM tie-breaker failed (%s); retaining consensus winner.", exc)
            return fallback_winner, False, {}
        finally:
            if owns_tb and tb_prm is not None:
                if hasattr(tb_prm, "close"):
                    try:
                        tb_prm.close()
                    except Exception:
                        pass
                del tb_prm
                gc.collect()

    def select_winning_branch(
        self,
        outcomes: Sequence[BranchOutcome],
        *,
        issue: str = "",
        repo_map_rendered: str = "",
        branch_traces: Mapping[str, Any] | None = None,
    ) -> tuple[BranchOutcome | None, bool, dict[str, float]]:
        """Select winning branch via 5-tuple consensus, lazy 4B PRM tie-breaker, and optional pairwise judge."""
        if not outcomes:
            return None, False, {}

        vote_counts = Counter(b.diff_sha256 for b in outcomes if b.diff_sha256)
        for b in outcomes:
            b.consensus_votes = vote_counts[b.diff_sha256] if b.diff_sha256 else 0

        non_empty = [b for b in outcomes if b.diff.strip()]
        winner = max(non_empty or outcomes, key=lambda b: b.score_tuple)
        prm_tiebreaker_used = False
        prm_tiebreaker_scores: dict[str, float] = {}

        passing_by_sha: dict[str, BranchOutcome] = {}
        for cand in sorted(non_empty, key=lambda b: b.score_tuple, reverse=True):
            if cand.diff_sha256 and cand.repro_passed and cand.regression_passed and cand.git_diff_clean:
                if cand.diff_sha256 not in passing_by_sha:
                    passing_by_sha[cand.diff_sha256] = cand
        distinct_passing = list(passing_by_sha.values())

        if (
            self.config.enable_step_prm
            and self.config.enable_prm_tiebreaker
            and len(distinct_passing) >= 2
        ):
            winner, prm_tiebreaker_used, prm_tiebreaker_scores = self._run_prm_tiebreaker(
                distinct_passing,
                issue=issue,
                repo_map_rendered=repo_map_rendered,
                branch_traces=branch_traces or {},
                fallback_winner=winner,
            )

        if not prm_tiebreaker_used and self.config.use_pairwise_judge and len(non_empty) >= 2 and winner is not None:
            top_tier_key = (int(winner.repro_passed), int(winner.regression_passed), int(winner.git_diff_clean))
            by_sha: dict[str, BranchOutcome] = {}
            for cand in sorted(non_empty, key=lambda b: b.score_tuple, reverse=True):
                if (int(cand.repro_passed), int(cand.regression_passed), int(cand.git_diff_clean)) == top_tier_key:
                    if cand.diff_sha256 and cand.diff_sha256 not in by_sha:
                        by_sha[cand.diff_sha256] = cand
            tied = list(by_sha.values())
            if len(tied) >= 2:
                champion = tied[0]
                for challenger in tied[1:4]:
                    verdict = pairwise_judge_diffs(
                        self.backend,
                        issue,
                        champion.diff,
                        challenger.diff,
                        meta_a={"branch_id": champion.branch_id, "diff_lines": champion.diff_lines, "consensus_votes": champion.consensus_votes, "changed_files": list(champion.changed_files)},
                        meta_b={"branch_id": challenger.branch_id, "diff_lines": challenger.diff_lines, "consensus_votes": challenger.consensus_votes, "changed_files": list(challenger.changed_files)},
                    )
                    if verdict == "B":
                        champion = challenger
                winner = champion

        return winner, prm_tiebreaker_used, prm_tiebreaker_scores

    def solve(
        self, repo_root: str | Path, issue: str, *, repro_cmd: str, regression_cmd: str | None = None, base_ref: str = "HEAD"
    ) -> SWESearchResult:
        """Execute repro-first K-branch worktree tree search and return the winning clean diff."""
        t0, root = time.monotonic(), Path(repo_root).resolve()
        deadline = t0 + float(self.config.task_timeout_s)
        repo_map = build_repo_map(root, max_tokens=self.config.repo_map_tokens)
        base_store = TraceLogStore()
        baseline_repro = run_scoped_tests(root, repro_cmd, timeout_s=self.config.command_timeout_s, trace_store=base_store)
        baseline_summary = (
            f"repro_cmd={repro_cmd!r} -> passed={baseline_repro.passed}, exit_code={baseline_repro.exit_code}, "
            f"failing={list(baseline_repro.failing_tests)}\n{baseline_repro.compact_traceback[:900]}"
        )
        base_folder = ActiveContextFolder(max_active_tokens=self.config.max_active_context_tokens, trace_store=base_store, prefer_refold=self.config.prefer_refold)
        base_folder.lock_block0(system_prompt=_SYSTEM_PROMPT, issue_text=issue, repo_map=repo_map.rendered, tools=self.tools, baseline_summary=baseline_summary)

        if self.step_prm is not None and hasattr(self.step_prm, "warm_issue_prefix"):
            self.step_prm.warm_issue_prefix(issue, repo_map.rendered)

        temps = self.config.branch_temperatures()
        branch_ids = [f"b{idx}_t{int(round(temp * 100)):02d}" for idx, temp in enumerate(temps, start=1)]

        # Zero-copy shared-prefix B=K Turn-1 rollout whenever backend exposes `generate_batch`!
        turn1_responses: list[LLMResponse | None] = [None] * len(temps)
        if (
            self.config.use_batched_turn1
            and len(temps) > 1
            and hasattr(self.backend, "generate_batch")
            and callable(getattr(self.backend, "generate_batch"))
        ):
            batched = self.backend.generate_batch(
                base_folder.build_messages(),
                tools=self.tools,
                temperatures=temps,
                max_tokens=self.config.max_tokens_per_turn,
                branch_ids=branch_ids,
                turn=1,
            )
            if len(batched) == len(temps):
                turn1_responses = list(batched)

        _, wt_before = _run_git(root, ["worktree", "list", "--porcelain"])
        before_count = wt_before.count("worktree ")
        outcomes: list[BranchOutcome] = []
        branch_traces: dict[str, Any] = {}
        best_seen_p: float | None = None
        has_verified_survivor = False
        with WorktreeBranchPool(root, base_ref=base_ref) as pool:
            for idx, (branch_id, temp) in enumerate(zip(branch_ids, temps), start=1):
                if time.monotonic() >= deadline and outcomes:
                    break
                wt_path = pool.create_branch(branch_id)
                try:
                    outcome = self._run_branch(
                        branch_id=branch_id,
                        wt_root=wt_path,
                        temperature=temp,
                        base_folder=base_folder,
                        repro_cmd=repro_cmd,
                        regression_cmd=regression_cmd,
                        deadline=deadline,
                        issue=issue,
                        repo_map_rendered=repo_map.rendered,
                        turn1_response=turn1_responses[idx - 1],
                        best_seen_p=best_seen_p,
                        has_verified_survivor=has_verified_survivor,
                        can_prune_this_branch=(len(temps) > 1 and (len(outcomes) > 0 or idx < len(temps))),
                        trace_sink=branch_traces if (self.config.enable_step_prm and self.config.enable_prm_tiebreaker) else None,
                    )
                    outcomes.append(outcome)
                    if outcome.repro_passed and outcome.regression_passed and outcome.git_diff_clean and outcome.diff.strip():
                        has_verified_survivor = True
                        best_seen_p = max(best_seen_p or 0.0, 0.95)
                    elif outcome.prm_p_resolve is not None:
                        best_seen_p = max(best_seen_p, outcome.prm_p_resolve) if best_seen_p is not None else outcome.prm_p_resolve
                finally:
                    pool.remove_branch(wt_path)
                if self.config.early_stop_on_verified and outcome.repro_passed and outcome.regression_passed and outcome.git_diff_clean and outcome.diff.strip():
                    break

        _, wt_after = _run_git(root, ["worktree", "list", "--porcelain"])
        leaked = max(0, wt_after.count("worktree ") - before_count)
        winner, prm_tiebreaker_used, prm_tiebreaker_scores = self.select_winning_branch(
            outcomes,
            issue=issue,
            repo_map_rendered=repo_map.rendered,
            branch_traces=branch_traces,
        )
        solved = bool(winner and winner.diff.strip() and winner.repro_passed and winner.regression_passed and winner.git_diff_clean)
        prm_backend_used = str(getattr(self.step_prm, "backend", "") or "") if self.step_prm is not None else ""
        step_mp = getattr(self.step_prm, "model_path", None) if self.step_prm is not None else None
        prm_model_used = str(step_mp) if step_mp is not None else ""
        return SWESearchResult(
            solved=solved, winning_diff=winner.diff if winner else "", winning_branch=winner, branches=outcomes,
            baseline_repro=baseline_repro, elapsed_s=time.monotonic() - t0,
            total_format_nudges=sum(b.format_nudges for b in outcomes), worktrees_leaked=leaked,
            prm_backend_used=prm_backend_used, prm_model_used=prm_model_used,
            prm_tiebreaker_used=prm_tiebreaker_used, prm_tiebreaker_scores=prm_tiebreaker_scores,
        )


__all__ = [
    "ActiveContextFolder", "BranchOutcome", "CallableLLMBackend", "DEFAULT_ACTIVE_CONTEXT_BUDGET",
    "DEFAULT_BRANCH_TEMPERATURES", "DEFAULT_COMMAND_TIMEOUT_S", "DEFAULT_MAX_TOKENS_PER_TURN",
    "DEFAULT_TAIL_PIN_MAX_TOKENS", "LLMBackend", "LLMResponse", "LoopBreakEvent", "LoopDetector",
    "MAX_TOKENS_PER_TURN_CAP", "NativeBatchLLMBackend", "OpenAICompatibleBackend", "SWESearchConfig", "SWESearchResult",
    "TAIL_PIN_HARD_CAP_TOKENS", "TreeSearchSWEAgent", "WorktreeBranchPool", "build_swe_tool_schemas",
    "extract_error_signature", "pairwise_judge_diffs",
]
