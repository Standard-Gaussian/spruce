"""Prefix-locked conversation session and prefix-preserving context compactor for ``sg-harness``.

Designed specifically for Apple Silicon local inference with ``RadixPrefixCache`` (256-token
cumulative SHA-256 block hashing) so multi-turn agent loops and forked read-only subagents
sustain >85–95% KV prefix cache reuse across 20+ turns:

- ``PrefixLockedSession`` freezes the system prompt, deterministically sorted OpenAI tool schemas,
  and pinned static memory snapshot at session creation (fingerprinted by ``prefix_sha256``).
  Dynamic per-turn hints (status, step counts, timestamps, ``reasoning_effort``) are injected
  strictly at the tail of the latest user/tool turn so Block ``0..K`` hashes never drift.
- ``PrefixLockedSession.fork_subagent(...)`` produces a Copy-on-Write branched session sharing
  100% of the parent's frozen prefix (and optionally conversation history), placing the subagent
  task and read-only note strictly at the tail so Turn 1 hits ``RadixPrefixCache`` at >90%.
- ``PrefixPreservingCompactor`` prunes bulky middle tool outputs and summarizes old middle turns
  along clean turn boundaries while leaving frozen prefix Blocks ``0..P-1`` and recent turns
  100% untouched.
"""

from __future__ import annotations

import copy
import hashlib
import json
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from sg_infer.server.app import _deterministic_tokenize, render_prompt_canonical
from sg_infer.server.prefix_cache import compute_block_hashes

TokenizerFn = Callable[[str], Sequence[int]]


def canonicalize_json(obj: Any) -> Any:
    """Return a deep-copied JSON structure with deterministically sorted object keys."""
    return json.loads(json.dumps(obj, sort_keys=True))


def _tool_sort_key(tool: dict[str, Any]) -> tuple[str, str]:
    fn = tool.get("function")
    if isinstance(fn, dict) and fn.get("name"):
        name = str(fn["name"])
    else:
        name = str(tool.get("name", ""))
    canonical_str = json.dumps(tool, sort_keys=True, separators=(",", ":"))
    return (name, canonical_str)


def canonicalize_tools(tools: Sequence[dict[str, Any]] | None) -> tuple[dict[str, Any], ...]:
    """Deterministically normalize and sort OpenAI tool schemas for KV-prefix stability."""
    if not tools:
        return ()
    normalized = [canonicalize_json(t) for t in tools]
    normalized.sort(key=_tool_sort_key)
    return tuple(normalized)


def count_shared_prefix_blocks(
    prev_tokens: Sequence[int],
    next_tokens: Sequence[int],
    block_size: int = 256,
) -> int:
    """Count exact contiguous matching cumulative SHA-256 prefix blocks between two token sequences."""
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    if not prev_tokens or not next_tokens:
        return 0
    prev_hashes = compute_block_hashes(prev_tokens, block_size=block_size)
    next_hashes = compute_block_hashes(next_tokens, block_size=block_size)
    matched = 0
    for h_prev, h_next in zip(prev_hashes, next_hashes):
        if h_prev == h_next:
            matched += 1
        else:
            break
    return matched


def estimate_prefix_reuse_rate(
    prev_tokens: Sequence[int],
    next_tokens: Sequence[int],
    block_size: int = 256,
) -> float:
    """Measure exact ``block_size``-token cumulative SHA-256 prefix reuse rate in ``[0.0, 1.0]``.

    Matches ``RadixPrefixCache.match_prefix`` token hit accounting:
    ``(matched_complete_blocks * block_size) / len(next_tokens)``.
    """
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    if not prev_tokens or not next_tokens:
        return 0.0
    matched_blocks = count_shared_prefix_blocks(prev_tokens, next_tokens, block_size=block_size)
    return (matched_blocks * block_size) / len(next_tokens)


def _extract_pinned_memory_text(pinned_memory: Any) -> str:
    if pinned_memory is None:
        return ""
    if hasattr(pinned_memory, "rendered") and isinstance(pinned_memory.rendered, str):
        return pinned_memory.rendered
    return str(pinned_memory)


def _compose_system_content(system_prompt: str, pinned_memory: str) -> str:
    base = system_prompt.strip()
    mem = pinned_memory.strip()
    if base and mem:
        return f"{base}\n\n<pinned_memory>\n{mem}\n</pinned_memory>"
    if mem:
        return f"<pinned_memory>\n{mem}\n</pinned_memory>"
    return base


def _render_frozen_system_prefix(
    rendered_system_content: str,
    tools: tuple[dict[str, Any], ...],
) -> str:
    """Render the exact immutable system+tools prefix string matching ``render_prompt_canonical``."""
    system_body = rendered_system_content
    if tools:
        tools_json = json.dumps(list(tools), sort_keys=True, separators=(",", ":"))
        tools_block = f"\n\n<tools>\n{tools_json}\n</tools>"
        system_body = (system_body + tools_block) if system_body else tools_block.lstrip()
    if not system_body:
        return ""
    return f"<|im_start|>system\n{system_body}<|im_end|>\n"


def _normalize_message(message: dict[str, Any]) -> dict[str, Any]:
    msg = copy.deepcopy(message)
    role = str(msg.get("role", "user"))
    if role == "system":
        raise ValueError(
            "Cannot append system messages after session creation; "
            "system prefix is strictly immutable."
        )
    msg["role"] = role
    if role == "assistant" and msg.get("tool_calls"):
        normalized_calls: list[dict[str, Any]] = []
        for tc in msg["tool_calls"]:
            tc_copy = copy.deepcopy(tc)
            fn = tc_copy.get("function")
            if isinstance(fn, dict) and isinstance(fn.get("arguments"), dict):
                fn["arguments"] = json.dumps(
                    fn["arguments"], sort_keys=True, separators=(",", ":")
                )
            normalized_calls.append(tc_copy)
        msg["tool_calls"] = normalized_calls
    return msg


def _append_tail_hint_to_messages(
    messages: list[dict[str, Any]],
    tail_hint: str | None,
) -> list[dict[str, Any]]:
    """Inject a dynamic per-turn hint strictly at the tail of the latest user or tool turn."""
    hint = (tail_hint or "").strip()
    if not hint:
        return messages

    for idx in range(len(messages) - 1, -1, -1):
        role = messages[idx].get("role")
        if role in ("user", "tool"):
            existing = str(messages[idx].get("content", ""))
            suffix = f"<turn_hint>\n{hint}\n</turn_hint>"
            messages[idx]["content"] = f"{existing}\n\n{suffix}" if existing else suffix
            return messages

    # No user/tool turn yet: append a tail user turn rather than polluting system Block 0..P.
    messages.append({"role": "user", "content": f"<turn_hint>\n{hint}\n</turn_hint>"})
    return messages


@dataclass(frozen=True)
class FrozenPrefix:
    """Immutable snapshot of a session's system prompt, sorted tools, and pinned static memory."""

    system_prompt: str
    tools: tuple[dict[str, Any], ...]
    pinned_memory: str
    rendered_system_content: str
    rendered_prefix_text: str
    prefix_sha256: str
    prefix_token_count: int
    prefix_block_hashes: tuple[str, ...]
    block_size: int = 256


@dataclass(frozen=True)
class TurnPrefixMetrics:
    """Per-turn prefix cache reuse telemetry."""

    turn_number: int
    prompt_tokens: int
    total_blocks: int
    shared_blocks: int
    reuse_rate: float
    prefix_sha256: str
    immutable_prefix_intact: bool


@dataclass(frozen=True)
class CompactionResult:
    """Structured telemetry returned by ``PrefixPreservingCompactor.compact``."""

    compacted: bool
    stage: str
    tokens_before: int
    tokens_after: int
    messages_before: int
    messages_after: int
    turns_compacted: int
    turns_kept_verbatim: int
    immutable_prefix_blocks: int
    immutable_prefix_blocks_preserved: int
    immutable_prefix_preserved: bool
    overall_prefix_reuse_rate: float
    prefix_sha256: str


class PrefixLockedSession:
    """Conversation session enforcing an immutable prefix for >85–95% ``RadixPrefixCache`` reuse.

    Invariants:
    1. ``system_prompt``, deterministically sorted ``tools``, and ``pinned_memory`` are frozen
       at construction time and fingerprinted with ``prefix_sha256``.
    2. No post-creation mutation can alter Block ``0..P-1`` (system + tool + pinned memory).
    3. Dynamic per-turn hints and ``reasoning_effort`` are injected strictly at the tail of the
       latest user/tool turn (or trailing assistant header), never invalidating historical blocks.
    4. ``fork_subagent(...)`` creates a Copy-on-Write branched session sharing 100% of the
       parent's frozen prefix and historical prefix blocks ``0..K``.
    """

    def __init__(
        self,
        system_prompt: str,
        tools: Sequence[dict[str, Any]] | None = None,
        pinned_memory: Any = "",
        *,
        session_id: str | None = None,
        block_size: int = 256,
        tokenizer: TokenizerFn | None = None,
        parent_session_id: str | None = None,
        initial_messages: Sequence[dict[str, Any]] | None = None,
        _frozen_prefix: FrozenPrefix | None = None,
    ) -> None:
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")

        self._session_id = session_id or f"sess_{uuid.uuid4().hex[:16]}"
        self._parent_session_id = parent_session_id
        self._block_size = int(block_size)
        self._tokenizer: TokenizerFn = tokenizer or _deterministic_tokenize

        if _frozen_prefix is not None:
            self._frozen_prefix = _frozen_prefix
        else:
            self._frozen_prefix = self._build_frozen_prefix(
                system_prompt=system_prompt,
                tools=tools,
                pinned_memory=_extract_pinned_memory_text(pinned_memory),
                block_size=self._block_size,
                tokenizer=self._tokenizer,
            )

        self._messages: list[dict[str, Any]] = []
        if initial_messages:
            for msg in initial_messages:
                self._messages.append(_normalize_message(msg))

        self._last_prompt_tokens: list[int] | None = None
        self._turn_metrics: list[TurnPrefixMetrics] = []

    @staticmethod
    def _build_frozen_prefix(
        *,
        system_prompt: str,
        tools: Sequence[dict[str, Any]] | None,
        pinned_memory: str,
        block_size: int,
        tokenizer: TokenizerFn,
    ) -> FrozenPrefix:
        canonical_tools = canonicalize_tools(tools)
        rendered_system_content = _compose_system_content(system_prompt, pinned_memory)
        rendered_prefix_text = _render_frozen_system_prefix(
            rendered_system_content, canonical_tools
        )
        prefix_tokens = list(tokenizer(rendered_prefix_text))
        prefix_block_hashes = tuple(compute_block_hashes(prefix_tokens, block_size=block_size))

        fingerprint_payload = json.dumps(
            {
                "system_prompt": system_prompt,
                "tools": list(canonical_tools),
                "pinned_memory": pinned_memory,
                "rendered_prefix_text": rendered_prefix_text,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        prefix_sha256 = hashlib.sha256(fingerprint_payload).hexdigest()

        return FrozenPrefix(
            system_prompt=system_prompt,
            tools=canonical_tools,
            pinned_memory=pinned_memory,
            rendered_system_content=rendered_system_content,
            rendered_prefix_text=rendered_prefix_text,
            prefix_sha256=prefix_sha256,
            prefix_token_count=len(prefix_tokens),
            prefix_block_hashes=prefix_block_hashes,
            block_size=block_size,
        )

    # --- Immutable Prefix Properties ---

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def parent_session_id(self) -> str | None:
        return self._parent_session_id

    @property
    def block_size(self) -> int:
        return self._block_size

    @property
    def frozen_prefix(self) -> FrozenPrefix:
        return self._frozen_prefix

    @property
    def system_prompt(self) -> str:
        return self._frozen_prefix.system_prompt

    @property
    def pinned_memory(self) -> str:
        return self._frozen_prefix.pinned_memory

    @property
    def tools(self) -> list[dict[str, Any]]:
        """Return a defensive deep copy of the canonically sorted frozen tool schemas."""
        return copy.deepcopy(list(self._frozen_prefix.tools))

    @property
    def prefix_sha256(self) -> str:
        return self._frozen_prefix.prefix_sha256

    @property
    def prefix_token_count(self) -> int:
        return self._frozen_prefix.prefix_token_count

    @property
    def prefix_block_hashes(self) -> tuple[str, ...]:
        return self._frozen_prefix.prefix_block_hashes

    @property
    def history(self) -> list[dict[str, Any]]:
        """Return a defensive deep copy of non-system conversation turns."""
        return copy.deepcopy(self._messages)

    @property
    def turn_metrics(self) -> tuple[TurnPrefixMetrics, ...]:
        return tuple(self._turn_metrics)

    # --- Append-Only Turn Operations ---

    def append_message(self, message: dict[str, Any]) -> dict[str, Any]:
        """Append a non-system message to turn history (rejects ``role='system'``)."""
        normalized = _normalize_message(message)
        self._messages.append(normalized)
        return copy.deepcopy(normalized)

    def append_user(
        self,
        content: str,
        *,
        turn_hint: str | None = None,
    ) -> dict[str, Any]:
        """Append a user message, injecting any dynamic ``turn_hint`` strictly at its tail."""
        body = content
        hint = (turn_hint or "").strip()
        if hint:
            suffix = f"<turn_hint>\n{hint}\n</turn_hint>"
            body = f"{body}\n\n{suffix}" if body else suffix
        return self.append_message({"role": "user", "content": body})

    def append_assistant(
        self,
        content: str = "",
        *,
        tool_calls: Sequence[dict[str, Any]] | None = None,
        reasoning_content: str | None = None,
    ) -> dict[str, Any]:
        """Append an assistant reply with optional deterministic tool calls."""
        msg: dict[str, Any] = {"role": "assistant", "content": content}
        if tool_calls:
            msg["tool_calls"] = list(tool_calls)
        if reasoning_content:
            msg["reasoning_content"] = reasoning_content
        return self.append_message(msg)

    def append_tool_result(
        self,
        tool_call_id: str,
        name: str,
        content: str,
        *,
        turn_hint: str | None = None,
    ) -> dict[str, Any]:
        """Append a tool execution result, injecting any ``turn_hint`` strictly at its tail."""
        body = content
        hint = (turn_hint or "").strip()
        if hint:
            suffix = f"<turn_hint>\n{hint}\n</turn_hint>"
            body = f"{body}\n\n{suffix}" if body else suffix
        return self.append_message(
            {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "name": name,
                "content": body,
            }
        )

    def replace_history(self, new_messages: Sequence[dict[str, Any]]) -> None:
        """Replace non-system turn history (used by compactor) without altering frozen prefix."""
        validated = [_normalize_message(m) for m in new_messages]
        self._messages = validated

    # --- Canonical Prompt Rendering & Block-Hash Inspection ---

    def build_messages(self, *, tail_hint: str | None = None) -> list[dict[str, Any]]:
        """Build full OpenAI messages list with immutable system header + optional tail hint."""
        messages: list[dict[str, Any]] = []
        if self._frozen_prefix.rendered_system_content:
            messages.append(
                {
                    "role": "system",
                    "content": self._frozen_prefix.rendered_system_content,
                }
            )
        history_copy = copy.deepcopy(self._messages)
        if tail_hint:
            history_copy = _append_tail_hint_to_messages(history_copy, tail_hint)
        messages.extend(history_copy)
        return messages

    def build_request_payload(
        self,
        *,
        model: str,
        tail_hint: str | None = None,
        reasoning_effort: str | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        """Build a deterministic OpenAI ``/v1/chat/completions`` payload."""
        payload: dict[str, Any] = {
            "model": model,
            "messages": self.build_messages(tail_hint=tail_hint),
        }
        if self._frozen_prefix.tools:
            payload["tools"] = self.tools
        if reasoning_effort is not None:
            payload["reasoning_effort"] = reasoning_effort
        payload.update(extra)
        return payload

    def render_prompt(
        self,
        *,
        tail_hint: str | None = None,
        reasoning_effort: str | None = None,
    ) -> str:
        """Render the exact canonical prompt string matching ``sg_infer.server.app``."""
        return render_prompt_canonical(
            self.build_messages(tail_hint=tail_hint),
            tools=self._frozen_prefix.tools or None,
            reasoning_effort=reasoning_effort,
        )

    def tokenize_prompt(
        self,
        *,
        tail_hint: str | None = None,
        reasoning_effort: str | None = None,
    ) -> list[int]:
        """Tokenize the rendered canonical prompt using the session tokenizer."""
        prompt = self.render_prompt(tail_hint=tail_hint, reasoning_effort=reasoning_effort)
        return list(self._tokenizer(prompt))

    def compute_prompt_block_hashes(
        self,
        *,
        tail_hint: str | None = None,
        reasoning_effort: str | None = None,
    ) -> list[str]:
        """Return exact cumulative SHA-256 hashes for all complete ``block_size`` prompt blocks."""
        tokens = self.tokenize_prompt(tail_hint=tail_hint, reasoning_effort=reasoning_effort)
        return compute_block_hashes(tokens, block_size=self._block_size)

    def verify_prefix_invariant(
        self,
        *,
        tail_hint: str | None = None,
        reasoning_effort: str | None = None,
    ) -> bool:
        """Verify that Block ``0..P-1`` and ``prefix_sha256`` remain 100% invariant."""
        recomputed = self._build_frozen_prefix(
            system_prompt=self._frozen_prefix.system_prompt,
            tools=self._frozen_prefix.tools,
            pinned_memory=self._frozen_prefix.pinned_memory,
            block_size=self._block_size,
            tokenizer=self._tokenizer,
        )
        if recomputed.prefix_sha256 != self._frozen_prefix.prefix_sha256:
            return False

        prompt = self.render_prompt(tail_hint=tail_hint, reasoning_effort=reasoning_effort)
        if self._frozen_prefix.rendered_prefix_text and not prompt.startswith(
            self._frozen_prefix.rendered_prefix_text
        ):
            return False

        prompt_hashes = compute_block_hashes(
            list(self._tokenizer(prompt)), block_size=self._block_size
        )
        expected = self._frozen_prefix.prefix_block_hashes
        return tuple(prompt_hashes[: len(expected)]) == expected

    def record_turn_snapshot(
        self,
        *,
        tail_hint: str | None = None,
        reasoning_effort: str | None = None,
    ) -> TurnPrefixMetrics:
        """Tokenize the current prompt, measure reuse vs the prior turn, and record metrics."""
        tokens = self.tokenize_prompt(tail_hint=tail_hint, reasoning_effort=reasoning_effort)
        hashes = compute_block_hashes(tokens, block_size=self._block_size)
        expected = self._frozen_prefix.prefix_block_hashes
        immutable_intact = tuple(hashes[: len(expected)]) == expected

        if self._last_prompt_tokens is None:
            shared = 0
            reuse_rate = 0.0
        else:
            shared = count_shared_prefix_blocks(
                self._last_prompt_tokens, tokens, block_size=self._block_size
            )
            reuse_rate = estimate_prefix_reuse_rate(
                self._last_prompt_tokens, tokens, block_size=self._block_size
            )

        metrics = TurnPrefixMetrics(
            turn_number=len(self._turn_metrics) + 1,
            prompt_tokens=len(tokens),
            total_blocks=len(hashes),
            shared_blocks=shared,
            reuse_rate=reuse_rate,
            prefix_sha256=self.prefix_sha256,
            immutable_prefix_intact=immutable_intact,
        )
        self._last_prompt_tokens = tokens
        self._turn_metrics.append(metrics)
        return metrics

    # --- Copy-on-Write Subagent Forking ---

    def fork_subagent(
        self,
        task_prompt: str,
        read_only_note: str | None = (
            "Read-only research subagent: inspect files and report verified findings "
            "without mutating workspace state."
        ),
        *,
        include_history: bool = True,
        subagent_id: str | None = None,
    ) -> PrefixLockedSession:
        """Create a Copy-on-Write branched session sharing 100% of cached prefix blocks ``0..K``.

        The frozen system prompt, sorted tool schemas, and pinned static memory are shared
        verbatim (identical ``prefix_sha256``). When ``include_history=True`` (default), a
        Copy-on-Write deep copy of the parent's historical turns is inherited so all parent
        prefix blocks ``0..K`` hit ``RadixPrefixCache`` on Turn 1 at >90% reuse rate. Both
        ``task_prompt`` and ``read_only_note`` are injected strictly at the tail user turn so
        Block ``0..K`` hashes are never invalidated.
        """
        branched_history = copy.deepcopy(self._messages) if include_history else []
        child = PrefixLockedSession(
            system_prompt=self._frozen_prefix.system_prompt,
            tools=None,
            pinned_memory=self._frozen_prefix.pinned_memory,
            session_id=subagent_id or f"{self._session_id}_sub_{uuid.uuid4().hex[:8]}",
            block_size=self._block_size,
            tokenizer=self._tokenizer,
            parent_session_id=self._session_id,
            initial_messages=branched_history,
            _frozen_prefix=self._frozen_prefix,
        )
        if include_history and self._last_prompt_tokens is not None:
            child._last_prompt_tokens = list(self._last_prompt_tokens)

        note = (read_only_note or "").strip()
        if note:
            user_content = f"{task_prompt.strip()}\n\n<subagent_constraint>\n{note}\n</subagent_constraint>"
        else:
            user_content = task_prompt.strip()
        child.append_user(user_content)
        return child

    def append_folded_subtask(
        self,
        folded_outcome: str | SubtaskFoldOutcome,
        *,
        role: Literal["user", "assistant"] = "user",
        verify_block0_invariant: bool = True,
    ) -> dict[str, Any]:
        """Append a ReFold subtask summary strictly to the tail while verifying Block 0 invariance."""
        return append_folded_subtask_to_tail(
            self,
            folded_outcome,
            role=role,
            verify_block0_invariant=verify_block0_invariant,
        )


# ---------------------------------------------------------------------------
# ReFold Subtask Folding Helpers (Bounded <=200-Token Tail Injection)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SubtaskFoldOutcome:
    """Structured ReFold summary payload for a completed and dropped subtask branch."""

    branch_id: str
    goal: str
    verified_findings: tuple[str, ...]
    cited_sources: tuple[str, ...]
    folded_text: str
    token_count: int
    max_tokens: int
    truncated: bool = False
    trust_tier: str = "LIVE_TOOL_OUTPUT"


def _normalize_clean_items(items: Sequence[str] | str) -> list[str]:
    if isinstance(items, str):
        raw_list = items.splitlines()
    else:
        raw_list = list(items)
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in raw_list:
        line = " ".join(str(item).strip().split()).strip()
        if line.startswith("- "):
            line = line[2:].strip()
        if line and line not in seen:
            seen.add(line)
            cleaned.append(line)
    return cleaned


def _trim_text_to_token_budget(
    text: str,
    budget: int,
    tokenizer: TokenizerFn,
    *,
    ellipsis: str = "...",
) -> str:
    """Deterministically binary-search the longest word-aligned prefix fitting ``<= budget`` tokens."""
    if budget <= 0 or not text:
        return ""
    if len(tokenizer(text)) <= budget:
        return text
    words = text.split()
    lo, hi = 0, len(words)
    best = ""
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = (" ".join(words[:mid]) + ellipsis).strip() if mid > 0 else ""
        if cand and len(tokenizer(cand)) <= budget:
            best = cand
            lo = mid + 1
        elif mid == 0:
            lo = 1
        else:
            hi = mid - 1
    if best:
        return best
    # Character fallback for single ultra-long token
    lo_c, hi_c = 1, len(text)
    while lo_c <= hi_c:
        mid_c = (lo_c + hi_c) // 2
        cand = text[:mid_c] + ellipsis
        if len(tokenizer(cand)) <= budget:
            best = cand
            lo_c = mid_c + 1
        else:
            hi_c = mid_c - 1
    return best


def _render_folded_block(
    *,
    branch_id: str,
    trust_tier: str,
    goal: str,
    findings: Sequence[str],
    sources: Sequence[str],
) -> str:
    lines: list[str] = [f"[FOLDED_SUBTASK trust={trust_tier} branch={branch_id}]"]
    if goal:
        lines.append(f"Goal: {goal}")
    if findings:
        lines.append("Findings:")
        for finding in findings:
            lines.append(f"- {finding}")
    if sources:
        lines.append(f"Sources: {', '.join(sources)}")
    lines.append("[/FOLDED_SUBTASK]")
    return "\n".join(lines)


def build_subtask_fold_outcome(
    branch_id: str,
    goal: str,
    verified_findings: Sequence[str] | str,
    cited_sources: Sequence[str] | str = (),
    max_tokens: int = 200,
    *,
    tokenizer: TokenizerFn | None = None,
    trust_tier: str = "LIVE_TOOL_OUTPUT",
) -> SubtaskFoldOutcome:
    """Deterministically compact subtask output into a bounded ``SubtaskFoldOutcome`` (``<= max_tokens``)."""
    if max_tokens <= 0:
        raise ValueError(f"max_tokens must be positive, got {max_tokens}")
    bid = str(branch_id).strip()
    if not bid:
        raise ValueError("branch_id must be a non-empty string")

    tok = tokenizer or _deterministic_tokenize
    goal_clean = " ".join(str(goal).strip().split())
    findings_list = _normalize_clean_items(verified_findings)
    sources_list = _normalize_clean_items(cited_sources)

    full = _render_folded_block(
        branch_id=bid,
        trust_tier=trust_tier,
        goal=goal_clean,
        findings=findings_list,
        sources=sources_list,
    )
    full_tokens = len(tok(full))
    if full_tokens <= max_tokens:
        return SubtaskFoldOutcome(
            branch_id=bid,
            goal=goal_clean,
            verified_findings=tuple(findings_list),
            cited_sources=tuple(sources_list),
            folded_text=full,
            token_count=full_tokens,
            max_tokens=max_tokens,
            truncated=False,
            trust_tier=trust_tier,
        )

    # Progressive deterministic compaction strictly respecting <= max_tokens
    kept_sources: list[str] = []
    if sources_list:
        source_cap = max(8, max_tokens // 5)
        for src in sources_list:
            trial = kept_sources + [src]
            if len(tok("Sources: " + ", ".join(trial))) <= source_cap:
                kept_sources = trial
            else:
                break
        if not kept_sources:
            trimmed_src = _trim_text_to_token_budget(sources_list[0], max(4, source_cap - 2), tok)
            if trimmed_src:
                kept_sources = [trimmed_src]

    kept_goal = goal_clean
    goal_cap = max(8, max_tokens // 4)
    if kept_goal and len(tok(f"Goal: {kept_goal}")) > goal_cap:
        kept_goal = _trim_text_to_token_budget(kept_goal, max(4, goal_cap - 2), tok)

    kept_findings: list[str] = []
    for finding in findings_list:
        trial_findings = kept_findings + [finding]
        trial_text = _render_folded_block(
            branch_id=bid,
            trust_tier=trust_tier,
            goal=kept_goal,
            findings=trial_findings,
            sources=kept_sources,
        )
        if len(tok(trial_text)) <= max_tokens:
            kept_findings = trial_findings
            continue

        # Binary-search partial fit for this finding within remaining token headroom
        base_text = _render_folded_block(
            branch_id=bid,
            trust_tier=trust_tier,
            goal=kept_goal,
            findings=kept_findings,
            sources=kept_sources,
        )
        remaining = max_tokens - len(tok(base_text)) - 4
        if remaining > 3:
            partial = _trim_text_to_token_budget(finding, remaining, tok)
            if partial:
                cand_text = _render_folded_block(
                    branch_id=bid,
                    trust_tier=trust_tier,
                    goal=kept_goal,
                    findings=kept_findings + [partial],
                    sources=kept_sources,
                )
                if len(tok(cand_text)) <= max_tokens:
                    kept_findings.append(partial)
        break

    rendered = _render_folded_block(
        branch_id=bid,
        trust_tier=trust_tier,
        goal=kept_goal,
        findings=kept_findings,
        sources=kept_sources,
    )

    # Hard final guard if even minimal metadata exceeded a tiny max_tokens
    if len(tok(rendered)) > max_tokens:
        rendered = _render_folded_block(
            branch_id=bid,
            trust_tier=trust_tier,
            goal=kept_goal,
            findings=kept_findings[:1],
            sources=[],
        )
    if len(tok(rendered)) > max_tokens:
        rendered = _render_folded_block(
            branch_id=bid,
            trust_tier=trust_tier,
            goal="",
            findings=[],
            sources=[],
        )
    if len(tok(rendered)) > max_tokens:
        rendered = _trim_text_to_token_budget(rendered, max_tokens, tok, ellipsis="")

    tok_count = len(tok(rendered))
    return SubtaskFoldOutcome(
        branch_id=bid,
        goal=kept_goal,
        verified_findings=tuple(kept_findings),
        cited_sources=tuple(kept_sources),
        folded_text=rendered,
        token_count=tok_count,
        max_tokens=max_tokens,
        truncated=True,
        trust_tier=trust_tier,
    )


def fold_subtask_outcome(
    branch_id: str,
    goal: str,
    verified_findings: Sequence[str] | str,
    cited_sources: Sequence[str] | str = (),
    max_tokens: int = 200,
    *,
    tokenizer: TokenizerFn | None = None,
    trust_tier: str = "LIVE_TOOL_OUTPUT",
) -> str:
    """Deterministically compact noisy branch output into a bounded ``<= max_tokens`` summary block.

    Tagged ``[FOLDED_SUBTASK trust=LIVE_TOOL_OUTPUT branch=...]`` for tail injection after dropping
    ephemeral branch KV allocations.
    """
    return build_subtask_fold_outcome(
        branch_id=branch_id,
        goal=goal,
        verified_findings=verified_findings,
        cited_sources=cited_sources,
        max_tokens=max_tokens,
        tokenizer=tokenizer,
        trust_tier=trust_tier,
    ).folded_text


def append_folded_subtask_to_tail(
    session: PrefixLockedSession,
    folded_outcome: str | SubtaskFoldOutcome,
    *,
    role: Literal["user", "assistant"] = "user",
    verify_block0_invariant: bool = True,
) -> dict[str, Any]:
    """Append a folded subtask summary strictly after immutable Block 0 prefix.

    Verifies that Block 0 remains 100% byte-identical and ``prefix_sha256`` /
    ``prefix_block_hashes`` are unchanged so ``RadixPrefixCache`` sustains 95%–100% hit rate.
    """
    folded_text = (
        folded_outcome.folded_text
        if isinstance(folded_outcome, SubtaskFoldOutcome)
        else str(folded_outcome).strip()
    )
    if not folded_text:
        raise ValueError("folded_outcome cannot be empty")
    if role not in ("user", "assistant"):
        raise ValueError(f"Unsupported role {role!r}; expected 'user' or 'assistant'")

    block0_bytes = session.frozen_prefix.rendered_prefix_text.encode("utf-8")
    prefix_sha_before = session.prefix_sha256
    prefix_hashes_before = session.prefix_block_hashes
    tokens_before = session.tokenize_prompt()
    hashes_before = compute_block_hashes(tokens_before, block_size=session.block_size)

    msg = (
        session.append_user(folded_text)
        if role == "user"
        else session.append_assistant(folded_text)
    )

    if verify_block0_invariant:
        prompt_after = session.render_prompt()
        prompt_after_bytes = prompt_after.encode("utf-8")
        tokens_after = session.tokenize_prompt()
        hashes_after = compute_block_hashes(tokens_after, block_size=session.block_size)

        block0_byte_identical = prompt_after_bytes.startswith(block0_bytes)
        prefix_hashes_intact = (
            session.prefix_sha256 == prefix_sha_before
            and session.prefix_block_hashes == prefix_hashes_before
            and session.verify_prefix_invariant()
        )
        prior_blocks_intact = (
            hashes_after[: len(hashes_before)] == hashes_before if hashes_before else True
        )
        if not (block0_byte_identical and prefix_hashes_intact and prior_blocks_intact):
            raise RuntimeError(
                "Immutable Block 0 prefix invariant violated after appending folded subtask to tail."
            )

    return msg


def group_into_turns(
    messages: Sequence[dict[str, Any]],
    *,
    keep_recent_turns: int = 4,
) -> list[list[dict[str, Any]]]:
    """Partition non-system messages into atomic turn units without splitting tool-call pairs.

    Guarantees that an ``assistant`` message with ``tool_calls`` is NEVER separated from its
    immediately following ``tool`` result messages.
    """
    if not messages:
        return []

    # Step 1: build inseparable atomic units (user, assistant+tools, standalone assistant/tool).
    atomic_units: list[list[dict[str, Any]]] = []
    idx = 0
    n = len(messages)
    while idx < n:
        msg = messages[idx]
        role = msg.get("role", "user")
        if role == "assistant" and msg.get("tool_calls"):
            unit = [copy.deepcopy(msg)]
            idx += 1
            while idx < n and messages[idx].get("role") == "tool":
                unit.append(copy.deepcopy(messages[idx]))
                idx += 1
            atomic_units.append(unit)
        else:
            atomic_units.append([copy.deepcopy(msg)])
            idx += 1

    user_unit_count = sum(1 for u in atomic_units if u[0].get("role") == "user")
    if user_unit_count < max(2, keep_recent_turns + 1):
        # Single-user multi-tool loop (or very few user messages): treat each atomic exchange
        # as a clean turn boundary so older tool cycles can still be compacted cleanly.
        return atomic_units

    # Step 2: group multi-turn conversations along user message boundaries.
    turns: list[list[dict[str, Any]]] = []
    current_turn: list[dict[str, Any]] = []
    for unit in atomic_units:
        if unit[0].get("role") == "user" and current_turn:
            turns.append(current_turn)
            current_turn = []
        current_turn.extend(unit)
    if current_turn:
        turns.append(current_turn)
    return turns


def _truncate_tool_content(
    content: str,
    *,
    name: str,
    tool_call_id: str,
    max_preview_chars: int,
) -> str:
    if len(content) <= max_preview_chars:
        return content
    head_len = max(max_preview_chars * 2 // 3, 64)
    tail_len = max(max_preview_chars - head_len, 32)
    head = content[:head_len].rstrip()
    tail = content[-tail_len:].lstrip()
    return (
        f"[compacted tool_output name={name or 'tool'} id={tool_call_id or 'none'} "
        f"original_chars={len(content)}]\n"
        f"{head}\n... [truncated {len(content) - head_len - tail_len} chars] ...\n{tail}"
    )


def _default_summarize_turns(turns: Sequence[Sequence[dict[str, Any]]]) -> str:
    """Deterministic, concise structured summary of compacted middle turns."""
    lines: list[str] = [
        f"<compacted_history compacted_turns=\"{len(turns)}\">",
        "Earlier conversation turns compacted to preserve KV prefix budget:",
    ]
    for turn_idx, turn in enumerate(turns, start=1):
        user_snippet = ""
        assistant_snippet = ""
        tool_names: list[str] = []
        for msg in turn:
            role = msg.get("role", "")
            text = " ".join(str(msg.get("content", "")).split())
            if role == "user" and not user_snippet:
                user_snippet = text[:140] + ("..." if len(text) > 140 else "")
            elif role == "assistant":
                for tc in msg.get("tool_calls", []) or []:
                    fn = tc.get("function", {})
                    tname = fn.get("name") or tc.get("name")
                    if tname:
                        tool_names.append(str(tname))
                if text:
                    assistant_snippet = text[:140] + ("..." if len(text) > 140 else "")
            elif role == "tool":
                tname = msg.get("name")
                if tname and str(tname) not in tool_names:
                    tool_names.append(str(tname))

        parts: list[str] = [f"- Turn {turn_idx}:"]
        if user_snippet:
            parts.append(f"user={user_snippet!r}")
        if tool_names:
            parts.append(f"tools=[{', '.join(dict.fromkeys(tool_names))}]")
        if assistant_snippet:
            parts.append(f"outcome={assistant_snippet!r}")
        lines.append(" ".join(parts))

    lines.append("</compacted_history>")
    return "\n".join(lines)


class PrefixPreservingCompactor:
    """Compacts bloated middle turns without invalidating immutable prefix Blocks ``0..P-1``.

    Strategy:
    1. Frozen prefix (system prompt + sorted tools + pinned memory = Blocks ``0..P-1``) is
       NEVER modified.
    2. Stage 1 prunes only bulky ``role='tool'`` outputs inside older middle turns while keeping
       the most recent ``keep_recent_turns`` turns verbatim.
    3. Stage 2 (if still above ``target_tokens``) summarizes older turns along clean turn
       boundaries into a single canonical summary message, keeping ``keep_recent_turns`` verbatim
       so subsequent turns immediately re-stabilize on a fresh cached prefix.
    """

    def __init__(
        self,
        *,
        max_context_tokens: int = 16384,
        compaction_trigger_tokens: int | None = None,
        compaction_trigger_ratio: float = 0.75,
        target_tokens: int | None = None,
        keep_recent_turns: int = 4,
        block_size: int = 256,
        max_tool_preview_chars: int = 280,
        summarizer: Callable[[Sequence[Sequence[dict[str, Any]]]], str] | None = None,
    ) -> None:
        if max_context_tokens <= 0:
            raise ValueError(f"max_context_tokens must be positive, got {max_context_tokens}")
        if not (0.0 < compaction_trigger_ratio <= 1.0):
            raise ValueError(
                f"compaction_trigger_ratio must be in (0, 1], got {compaction_trigger_ratio}"
            )
        if keep_recent_turns < 1:
            raise ValueError(f"keep_recent_turns must be >= 1, got {keep_recent_turns}")
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")

        self.max_context_tokens = int(max_context_tokens)
        self.compaction_trigger_tokens = (
            int(compaction_trigger_tokens)
            if compaction_trigger_tokens is not None
            else int(self.max_context_tokens * compaction_trigger_ratio)
        )
        self.target_tokens = (
            int(target_tokens)
            if target_tokens is not None
            else min(self.compaction_trigger_tokens, int(self.max_context_tokens * 0.60))
        )
        self.keep_recent_turns = int(keep_recent_turns)
        self.block_size = int(block_size)
        self.max_tool_preview_chars = int(max_tool_preview_chars)
        self._summarizer = summarizer or _default_summarize_turns

    @staticmethod
    def estimate_prefix_reuse_rate(
        prev_tokens: Sequence[int],
        next_tokens: Sequence[int],
        block_size: int = 256,
    ) -> float:
        """Measure exact ``block_size``-token cumulative SHA-256 prefix reuse rate."""
        return estimate_prefix_reuse_rate(prev_tokens, next_tokens, block_size=block_size)

    def needs_compaction(self, session: PrefixLockedSession) -> bool:
        """Return True if the session's current prompt tokens exceed ``compaction_trigger_tokens``."""
        return len(session.tokenize_prompt()) > self.compaction_trigger_tokens

    def _estimate_candidate_tokens(
        self,
        session: PrefixLockedSession,
        candidate_messages: Sequence[dict[str, Any]],
    ) -> list[int]:
        msgs: list[dict[str, Any]] = []
        if session.frozen_prefix.rendered_system_content:
            msgs.append(
                {
                    "role": "system",
                    "content": session.frozen_prefix.rendered_system_content,
                }
            )
        msgs.extend(candidate_messages)
        rendered = render_prompt_canonical(
            msgs, tools=session.frozen_prefix.tools or None
        )
        return list(session._tokenizer(rendered))

    def compact(
        self,
        session: PrefixLockedSession,
        *,
        force: bool = False,
    ) -> CompactionResult:
        """Compact middle turns in ``session`` while keeping Blocks ``0..P-1`` 100% intact."""
        prev_tokens = session.tokenize_prompt()
        tokens_before = len(prev_tokens)
        messages_before = len(session.history)
        prefix_hashes = session.prefix_block_hashes
        n_prefix_blocks = len(prefix_hashes)

        if not force and tokens_before <= self.compaction_trigger_tokens:
            return CompactionResult(
                compacted=False,
                stage="none",
                tokens_before=tokens_before,
                tokens_after=tokens_before,
                messages_before=messages_before,
                messages_after=messages_before,
                turns_compacted=0,
                turns_kept_verbatim=len(
                    group_into_turns(session.history, keep_recent_turns=self.keep_recent_turns)
                ),
                immutable_prefix_blocks=n_prefix_blocks,
                immutable_prefix_blocks_preserved=n_prefix_blocks,
                immutable_prefix_preserved=True,
                overall_prefix_reuse_rate=self.estimate_prefix_reuse_rate(
                    prev_tokens, prev_tokens, block_size=session.block_size
                ),
                prefix_sha256=session.prefix_sha256,
            )

        turns = group_into_turns(session.history, keep_recent_turns=self.keep_recent_turns)
        if len(turns) <= self.keep_recent_turns:
            # Keep the latest turn verbatim; prune oversized tool outputs in earlier kept turns if needed.
            split_idx = max(len(turns) - 1, 0)
        else:
            split_idx = len(turns) - self.keep_recent_turns

        older_turns = turns[:split_idx]
        recent_turns = turns[split_idx:]
        recent_flat = [m for t in recent_turns for m in t]

        # Stage 1: prune only bulky tool outputs in older middle turns.
        pruned_older_flat: list[dict[str, Any]] = []
        pruned_any = False
        for turn in older_turns:
            for msg in turn:
                msg_copy = copy.deepcopy(msg)
                if msg_copy.get("role") == "tool":
                    raw = str(msg_copy.get("content", ""))
                    if len(raw) > self.max_tool_preview_chars:
                        msg_copy["content"] = _truncate_tool_content(
                            raw,
                            name=str(msg_copy.get("name", "")),
                            tool_call_id=str(msg_copy.get("tool_call_id", "")),
                            max_preview_chars=self.max_tool_preview_chars,
                        )
                        pruned_any = True
                pruned_older_flat.append(msg_copy)

        stage1_messages = pruned_older_flat + copy.deepcopy(recent_flat)
        stage1_tokens = self._estimate_candidate_tokens(session, stage1_messages)

        if pruned_any and len(stage1_tokens) <= self.target_tokens:
            session.replace_history(stage1_messages)
            return self._finalize_result(
                session=session,
                stage="prune_tool_outputs",
                prev_tokens=prev_tokens,
                next_tokens=stage1_tokens,
                messages_before=messages_before,
                turns_compacted=len(older_turns),
                turns_kept_verbatim=len(recent_turns),
            )

        # Stage 2: summarize older turns along clean turn boundaries into a single summary message.
        if older_turns:
            # Find the smallest prefix of older_turns whose summarization meets target_tokens,
            # preserving any newer middle turns if budget permits.
            chosen_messages: list[dict[str, Any]] | None = None
            chosen_tokens: list[int] | None = None
            chosen_compacted_turns = len(older_turns)

            pruned_older_turns: list[list[dict[str, Any]]] = []
            for turn in older_turns:
                t_copy: list[dict[str, Any]] = []
                for msg in turn:
                    m_copy = copy.deepcopy(msg)
                    if m_copy.get("role") == "tool":
                        raw = str(m_copy.get("content", ""))
                        if len(raw) > self.max_tool_preview_chars:
                            m_copy["content"] = _truncate_tool_content(
                                raw,
                                name=str(m_copy.get("name", "")),
                                tool_call_id=str(m_copy.get("tool_call_id", "")),
                                max_preview_chars=self.max_tool_preview_chars,
                            )
                    t_copy.append(m_copy)
                pruned_older_turns.append(t_copy)

            # Try summarizing progressively more older turns up to all older_turns.
            for fold_count in range(1, len(older_turns) + 1):
                summary_text = self._summarizer(older_turns[:fold_count])
                summary_msg = {"role": "user", "content": summary_text}
                remaining_middle = [
                    m for t in pruned_older_turns[fold_count:] for m in t
                ]
                candidate = [summary_msg] + remaining_middle + copy.deepcopy(recent_flat)
                cand_tokens = self._estimate_candidate_tokens(session, candidate)
                chosen_messages = candidate
                chosen_tokens = cand_tokens
                chosen_compacted_turns = fold_count
                if len(cand_tokens) <= self.target_tokens:
                    break

            assert chosen_messages is not None and chosen_tokens is not None

            # If even summarizing all older turns exceeds max_context_tokens (e.g. very long
            # summary), cap the summary body cleanly while keeping recent turns verbatim.
            if len(chosen_tokens) > self.max_context_tokens:
                compact_summary = (
                    f"<compacted_history compacted_turns=\"{len(older_turns)}\">\n"
                    f"Compacted {len(older_turns)} earlier turns to enforce "
                    f"{self.max_context_tokens}-token budget.\n"
                    "</compacted_history>"
                )
                chosen_messages = [{"role": "user", "content": compact_summary}] + copy.deepcopy(
                    recent_flat
                )
                chosen_tokens = self._estimate_candidate_tokens(session, chosen_messages)
                chosen_compacted_turns = len(older_turns)

            session.replace_history(chosen_messages)
            return self._finalize_result(
                session=session,
                stage="summarize_turns",
                prev_tokens=prev_tokens,
                next_tokens=chosen_tokens,
                messages_before=messages_before,
                turns_compacted=chosen_compacted_turns,
                turns_kept_verbatim=len(recent_turns),
            )

        # Fallback when only Stage 1 pruning was possible.
        session.replace_history(stage1_messages)
        return self._finalize_result(
            session=session,
            stage="prune_tool_outputs" if pruned_any else "none",
            prev_tokens=prev_tokens,
            next_tokens=stage1_tokens,
            messages_before=messages_before,
            turns_compacted=len(older_turns) if pruned_any else 0,
            turns_kept_verbatim=len(recent_turns),
        )

    def _finalize_result(
        self,
        *,
        session: PrefixLockedSession,
        stage: str,
        prev_tokens: Sequence[int],
        next_tokens: Sequence[int],
        messages_before: int,
        turns_compacted: int,
        turns_kept_verbatim: int,
    ) -> CompactionResult:
        prefix_hashes = session.prefix_block_hashes
        n_prefix_blocks = len(prefix_hashes)
        next_hashes = compute_block_hashes(next_tokens, block_size=session.block_size)

        preserved_prefix_blocks = 0
        for expected_h, actual_h in zip(prefix_hashes, next_hashes):
            if expected_h == actual_h:
                preserved_prefix_blocks += 1
            else:
                break

        # Also update session's baseline tokens to the newly compacted prompt so subsequent
        # turns measure reuse against the post-compaction cached prefix.
        session._last_prompt_tokens = list(next_tokens)

        return CompactionResult(
            compacted=(stage != "none"),
            stage=stage,
            tokens_before=len(prev_tokens),
            tokens_after=len(next_tokens),
            messages_before=messages_before,
            messages_after=len(session.history),
            turns_compacted=turns_compacted,
            turns_kept_verbatim=turns_kept_verbatim,
            immutable_prefix_blocks=n_prefix_blocks,
            immutable_prefix_blocks_preserved=preserved_prefix_blocks,
            immutable_prefix_preserved=(preserved_prefix_blocks == n_prefix_blocks),
            overall_prefix_reuse_rate=self.estimate_prefix_reuse_rate(
                prev_tokens, next_tokens, block_size=session.block_size
            ),
            prefix_sha256=session.prefix_sha256,
        )
