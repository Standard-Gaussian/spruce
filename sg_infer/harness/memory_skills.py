"""Bounded persistent memory, SQLite FTS5 session search, and reusable SKILL.md library.

Inspired by Nous Research Hermes Agent's bounded memory & self-improving skills architecture,
tailored specifically for Apple Silicon local-model KV-cache stability:

1. ``BoundedMemoryStore`` manages strictly bounded ``MEMORY.md`` and ``USER.md`` with atomic
   writes, explicit character/token budget enforcement, and a frozen ``snapshot_for_prefix()``
   taken ONCE at session startup so mid-session ``memory_append`` calls persist for *future*
   sessions without busting the active session's ``RadixPrefixCache`` prefix!
2. ``SessionSearchIndex`` provides SQLite **FTS5 (BM25)** full-text search over past agent
   turns, tool calls, and solutions on demand via tool calling instead of bloating prompts.
3. ``SkillLibrary`` stores reusable ``SKILL.md`` procedures (YAML frontmatter + markdown body)
   with tiny compact catalog listing, lazy full-body loading, and lightweight BM25 ranking.
4. ``build_memory_skill_tools(...)`` exposes deterministic OpenAI function schemas and clean
   handlers (``memory_append``, ``search_past_sessions``, ``skill_list``, ``skill_load``,
   ``skill_save``) ready to register into ``ToolRegistry``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import threading
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from enum import Enum, IntEnum
from pathlib import Path
from typing import Any, Literal

import yaml

from sg_infer.server.app import _deterministic_tokenize

OverflowPolicy = Literal["prune_oldest", "reject"]
MemoryTarget = Literal["memory", "user"]

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n?(.*)\Z", re.DOTALL)


def _atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text via sibling temporary file + fsync + ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _canonical_schema(schema: dict[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(schema, sort_keys=True))


# ---------------------------------------------------------------------------
# 0. Provenance Trust Hierarchy & EviMem Write Gate
# ---------------------------------------------------------------------------


class TrustTier(IntEnum):
    """Strictly ordered provenance trust priority (higher integer = higher authority)."""

    MODEL_INFERENCE = 0
    L1_EPISODIC_NOTE = 1
    VERIFIED_L2_FACT = 2
    ACTIVE_USER_TURN = 3
    LIVE_TOOL_OUTPUT = 4


PROVENANCE_TRUST_POLICY_PROMPT = (
    "Provenance Trust Hierarchy: Live Tool Output / Current File > Active User Turn > Verified L2 Fact > L1 Episodic Note > Model Inference.\n"
    "When retrieved memory conflicts with live tool output or current workspace files, always trust the higher-priority source and treat the lower-tier entry as stale.\n"
    "Ground all factual claims in explicit tool outputs, files, or active user turns rather than unverified model guesses."
)


@dataclass(frozen=True)
class ProvenanceBlock:
    """Context or memory statement tagged with explicit provenance trust metadata."""

    content: str
    trust_tier: TrustTier
    source: str
    fact_key: str | None = None
    entity_key: str | None = None
    value: str | None = None
    timestamp: float = 0.0
    evidence_ref: str = ""
    stale_superseded: bool = False

    @property
    def canonical_key(self) -> str | None:
        """Normalized conflict-resolution key combining ``entity_key`` and ``fact_key``."""
        ek = (self.entity_key or "").strip().lower()
        fk = (self.fact_key or "").strip().lower()
        if ek and fk:
            return f"{ek}::{fk}"
        return fk or ek or None

    @property
    def effective_value(self) -> str:
        raw = self.value if self.value is not None else self.content
        return " ".join(str(raw).split()).strip()


@dataclass(frozen=True)
class ConflictResolution:
    """Structured audit record emitted when provenance claims conflict on the same key."""

    key: str
    winner: ProvenanceBlock
    superseded: ProvenanceBlock
    winning_value: str
    superseded_value: str
    reason: str
    stale_superseded: bool = True


def format_provenance_block(block: ProvenanceBlock) -> str:
    """Render a ``ProvenanceBlock`` with explicit structured trust-hierarchy tags."""
    attrs: list[str] = [
        f"priority={int(block.trust_tier)}",
        f"source={block.source}",
    ]
    if block.fact_key:
        attrs.append(f"fact_key={block.fact_key}")
    if block.entity_key:
        attrs.append(f"entity_key={block.entity_key}")
    if block.evidence_ref:
        attrs.append(f"evidence_ref={block.evidence_ref}")
    if block.stale_superseded:
        attrs.append("stale_superseded=true")
    header = f"[TRUST:{block.trust_tier.name} {' '.join(attrs)}]"
    body = block.content.strip()
    return f"{header}\n{body}\n[/TRUST:{block.trust_tier.name}]"


def resolve_provenance_conflicts(
    blocks: Sequence[ProvenanceBlock],
) -> tuple[list[ProvenanceBlock], list[ConflictResolution]]:
    """Resolve conflicting provenance blocks strictly by ``TrustTier`` (then newer timestamp).

    Returns ``(resolved_blocks, conflict_resolutions)`` where every conflicting lower-tier
    (or older same-tier) entry is flagged ``stale_superseded=True`` in the emitted
    ``ConflictResolution`` audit list and excluded from the active ``resolved_blocks``.
    """
    grouped: dict[str, list[tuple[int, ProvenanceBlock]]] = {}
    unkeyed: list[tuple[int, ProvenanceBlock]] = []

    for idx, blk in enumerate(blocks):
        key = blk.canonical_key
        if key is None:
            unkeyed.append((idx, blk))
        else:
            grouped.setdefault(key, []).append((idx, blk))

    winners_by_pos: list[tuple[int, ProvenanceBlock]] = list(unkeyed)
    resolutions: list[ConflictResolution] = []

    for key, entries in grouped.items():
        # Highest TrustTier always wins; break ties by newest timestamp, then latest index.
        best_idx, winner = max(
            entries,
            key=lambda item: (int(item[1].trust_tier), float(item[1].timestamp), item[0]),
        )
        winner_clean = (
            replace(winner, stale_superseded=False) if winner.stale_superseded else winner
        )
        winners_by_pos.append((best_idx, winner_clean))

        win_val = winner_clean.effective_value
        for idx, other in entries:
            if idx == best_idx:
                continue
            other_val = other.effective_value
            if other_val == win_val:
                continue
            superseded_marked = replace(other, stale_superseded=True)
            if winner_clean.trust_tier > other.trust_tier:
                reason = (
                    f"{winner_clean.trust_tier.name} (priority={int(winner_clean.trust_tier)}) "
                    f"supersedes {other.trust_tier.name} (priority={int(other.trust_tier)})"
                )
            else:
                reason = (
                    f"newer timestamp ({winner_clean.timestamp} >= {other.timestamp}) "
                    f"at tier {winner_clean.trust_tier.name}"
                )
            resolutions.append(
                ConflictResolution(
                    key=key,
                    winner=winner_clean,
                    superseded=superseded_marked,
                    winning_value=win_val,
                    superseded_value=other_val,
                    reason=reason,
                    stale_superseded=True,
                )
            )

    winners_by_pos.sort(key=lambda item: item[0])
    resolved_blocks = [blk for _, blk in winners_by_pos]
    return resolved_blocks, resolutions


class EvidenceSource(str, Enum):
    """Origin classification governing persistent L2 memory promotion (EviMem)."""

    EXPLICIT_USER_STATEMENT = "explicit_user_statement"
    VERIFIED_TOOL_OUTPUT = "verified_tool_output"
    VERIFIED_TEST_PASS = "verified_test_pass"

    MODEL_INFERENCE = "model_inference"
    UNVERIFIED_SUMMARY = "unverified_summary"
    SPECULATIVE_GUESS = "speculative_guess"


ALLOWED_EVIDENCE_SOURCES: frozenset[EvidenceSource] = frozenset(
    {
        EvidenceSource.EXPLICIT_USER_STATEMENT,
        EvidenceSource.VERIFIED_TOOL_OUTPUT,
        EvidenceSource.VERIFIED_TEST_PASS,
    }
)
REJECTED_EVIDENCE_SOURCES: frozenset[EvidenceSource] = frozenset(
    {
        EvidenceSource.MODEL_INFERENCE,
        EvidenceSource.UNVERIFIED_SUMMARY,
        EvidenceSource.SPECULATIVE_GUESS,
    }
)


class EviMemWriteError(PermissionError):
    """Raised when an unverified or citation-less write is blocked by ``EviMemWriteGate``."""

    def __init__(self, decision: WriteGateDecision) -> None:
        super().__init__(decision.reason)
        self.decision = decision


@dataclass(frozen=True)
class WriteGateDecision:
    """Decision returned by ``EviMemWriteGate.evaluate``."""

    allowed: bool
    reason: str
    evidence_source: EvidenceSource | None = None
    evidence_ref: str = ""
    fact_key: str | None = None


class EviMemWriteGate:
    """Evidence-gated L2 semantic memory write controller (EviMem).

    Permits persistent L2 writes ONLY for ``EXPLICIT_USER_STATEMENT``,
    ``VERIFIED_TOOL_OUTPUT``, and ``VERIFIED_TEST_PASS`` with a non-empty
    ``evidence_ref`` (e.g., ``tool_call_id``, ``file:line``, or ``user_turn_id``).
    Blocks ``MODEL_INFERENCE``, ``UNVERIFIED_SUMMARY``, ``SPECULATIVE_GUESS``,
    and missing citations while recording exact rejection telemetry.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._allowed = 0
        self._rejected = 0
        self._rejections_by_reason: Counter[str] = Counter()

    @staticmethod
    def _coerce_source(raw: EvidenceSource | str | None) -> EvidenceSource | None:
        if raw is None:
            return None
        if isinstance(raw, EvidenceSource):
            return raw
        cleaned = str(raw).strip()
        if not cleaned:
            return None
        try:
            return EvidenceSource(cleaned.lower())
        except ValueError:
            pass
        try:
            return EvidenceSource[cleaned.upper()]
        except KeyError:
            return None

    def evaluate(
        self,
        evidence_source: EvidenceSource | str | None,
        evidence_ref: str | None = "",
        *,
        content: str | None = None,
        fact_key: str | None = None,
    ) -> WriteGateDecision:
        """Evaluate whether a candidate L2 persistent memory write passes EviMem rules."""
        src = self._coerce_source(evidence_source)
        ref = (evidence_ref or "").strip()

        with self._lock:
            if src is None:
                self._rejected += 1
                self._rejections_by_reason["unknown_evidence_source"] += 1
                return WriteGateDecision(
                    allowed=False,
                    reason=f"Missing or unknown evidence_source: {evidence_source!r}.",
                    evidence_source=None,
                    evidence_ref=ref,
                    fact_key=fact_key,
                )

            if src in REJECTED_EVIDENCE_SOURCES or src not in ALLOWED_EVIDENCE_SOURCES:
                self._rejected += 1
                self._rejections_by_reason[f"disallowed_source:{src.value}"] += 1
                return WriteGateDecision(
                    allowed=False,
                    reason=(
                        f"Evidence source {src.name} is blocked by EviMem write gate; "
                        "only EXPLICIT_USER_STATEMENT, VERIFIED_TOOL_OUTPUT, or "
                        "VERIFIED_TEST_PASS may write to persistent L2 memory."
                    ),
                    evidence_source=src,
                    evidence_ref=ref,
                    fact_key=fact_key,
                )

            if not ref:
                self._rejected += 1
                self._rejections_by_reason["missing_evidence_ref"] += 1
                return WriteGateDecision(
                    allowed=False,
                    reason=(
                        f"Evidence source {src.name} requires a non-empty evidence_ref "
                        "(e.g. tool_call_id, file:line, or user_turn_id)."
                    ),
                    evidence_source=src,
                    evidence_ref="",
                    fact_key=fact_key,
                )

            if content is not None and not str(content).strip():
                self._rejected += 1
                self._rejections_by_reason["empty_content"] += 1
                return WriteGateDecision(
                    allowed=False,
                    reason="Cannot write empty content to persistent L2 memory.",
                    evidence_source=src,
                    evidence_ref=ref,
                    fact_key=fact_key,
                )

            self._allowed += 1
            return WriteGateDecision(
                allowed=True,
                reason=f"Allowed by EviMem gate ({src.name} ref={ref}).",
                evidence_source=src,
                evidence_ref=ref,
                fact_key=fact_key,
            )

    @property
    def allowed_count(self) -> int:
        with self._lock:
            return self._allowed

    @property
    def rejected_count(self) -> int:
        with self._lock:
            return self._rejected

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "allowed": self._allowed,
                "rejected": self._rejected,
                "total": self._allowed + self._rejected,
                "rejections_by_reason": dict(self._rejections_by_reason),
            }


@dataclass(frozen=True)
class VerifiedFactWriteResult:
    """Result returned by ``write_verified_fact`` combining EviMem gate + storage outcome."""

    decision: WriteGateDecision
    write_result: MemoryWriteResult | None = None
    provenance: ProvenanceBlock | None = None

    @property
    def allowed(self) -> bool:
        return self.decision.allowed

    @property
    def reason(self) -> str:
        return self.decision.reason


# ---------------------------------------------------------------------------
# 1. Bounded Memory Store (MEMORY.md + USER.md with KV-safe prefix snapshots)
# ---------------------------------------------------------------------------


class MemoryBudgetError(ValueError):
    """Raised when a memory write exceeds strict character or token limits."""

    def __init__(
        self,
        message: str,
        *,
        target: str,
        attempted_chars: int,
        max_chars: int,
        attempted_tokens: int | None = None,
        max_tokens: int | None = None,
    ) -> None:
        super().__init__(message)
        self.target = target
        self.attempted_chars = attempted_chars
        self.max_chars = max_chars
        self.attempted_tokens = attempted_tokens
        self.max_tokens = max_tokens


@dataclass(frozen=True)
class MemoryWriteResult:
    """Structured result returned after persisting to ``MEMORY.md`` or ``USER.md``."""

    target: MemoryTarget
    path: Path
    chars_used: int
    max_chars: int
    chars_remaining: int
    tokens_used: int
    max_tokens: int | None
    pruned_count: int
    deduplicated: bool
    applies_to: str = "next_session"

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "path": str(self.path),
            "chars_used": self.chars_used,
            "max_chars": self.max_chars,
            "chars_remaining": self.chars_remaining,
            "tokens_used": self.tokens_used,
            "max_tokens": self.max_tokens,
            "pruned_count": self.pruned_count,
            "deduplicated": self.deduplicated,
            "applies_to": self.applies_to,
        }


@dataclass(frozen=True)
class FrozenMemorySnapshot:
    """Immutable session-start memory snapshot loaded ONCE for KV-prefix stability."""

    memory_text: str
    user_text: str
    rendered: str
    sha256: str
    total_chars: int


class BoundedMemoryStore:
    """Strictly bounded ``MEMORY.md`` + ``USER.md`` store with atomic persistence.

    Call ``snapshot_for_prefix()`` ONCE at session start and pass the frozen string into
    ``PrefixLockedSession(..., pinned_memory=...)``. Any subsequent mid-session calls to
    ``append_memory(...)`` atomically update disk for *future* sessions without ever mutating
    the active session's KV prefix!
    """

    def __init__(
        self,
        root_dir: str | Path,
        *,
        max_memory_chars: int = 4000,
        max_user_chars: int = 2000,
        max_memory_tokens: int | None = None,
        max_user_tokens: int | None = None,
        overflow_policy: OverflowPolicy = "prune_oldest",
        tokenizer: Callable[[str], Sequence[int]] | None = None,
        enforce_evimem_gate: bool = True,
        write_gate: EviMemWriteGate | None = None,
    ) -> None:
        if max_memory_chars <= 0:
            raise ValueError(f"max_memory_chars must be positive, got {max_memory_chars}")
        if max_user_chars <= 0:
            raise ValueError(f"max_user_chars must be positive, got {max_user_chars}")
        if overflow_policy not in ("prune_oldest", "reject"):
            raise ValueError(f"Invalid overflow_policy: {overflow_policy!r}")

        self.root_dir = Path(root_dir).expanduser()
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.memory_path = self.root_dir / "MEMORY.md"
        self.user_path = self.root_dir / "USER.md"
        self.max_memory_chars = int(max_memory_chars)
        self.max_user_chars = int(max_user_chars)
        self.max_memory_tokens = int(max_memory_tokens) if max_memory_tokens is not None else None
        self.max_user_tokens = int(max_user_tokens) if max_user_tokens is not None else None
        self.overflow_policy: OverflowPolicy = overflow_policy
        self._tokenizer = tokenizer or _deterministic_tokenize
        self.enforce_evimem_gate = bool(enforce_evimem_gate)
        self.write_gate = write_gate or EviMemWriteGate()
        self._lock = threading.RLock()

    def _target_spec(self, target: MemoryTarget) -> tuple[Path, int, int | None]:
        if target == "memory":
            return self.memory_path, self.max_memory_chars, self.max_memory_tokens
        if target == "user":
            return self.user_path, self.max_user_chars, self.max_user_tokens
        raise ValueError(f"Unknown memory target {target!r}; expected 'memory' or 'user'")

    def _count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(self._tokenizer(text))

    def _within_budget(self, text: str, max_chars: int, max_tokens: int | None) -> bool:
        if len(text) > max_chars:
            return False
        if max_tokens is not None and self._count_tokens(text) > max_tokens:
            return False
        return True

    @staticmethod
    def _parse_entries(raw: str) -> list[str]:
        return [line.strip() for line in raw.splitlines() if line.strip()]

    @staticmethod
    def _render_entries(entries: Sequence[str]) -> str:
        if not entries:
            return ""
        return "\n".join(entries) + "\n"

    def read_memory(self) -> str:
        with self._lock:
            if not self.memory_path.exists():
                return ""
            return self.memory_path.read_text(encoding="utf-8")

    def read_user(self) -> str:
        with self._lock:
            if not self.user_path.exists():
                return ""
            return self.user_path.read_text(encoding="utf-8")

    def _write_entries_locked(
        self,
        *,
        target: MemoryTarget,
        entries: list[str],
        policy: OverflowPolicy,
        deduplicated: bool = False,
    ) -> MemoryWriteResult:
        path, max_chars, max_tokens = self._target_spec(target)
        pruned = 0
        rendered = self._render_entries(entries)

        if not self._within_budget(rendered, max_chars, max_tokens):
            if policy == "reject":
                tok_count = self._count_tokens(rendered)
                raise MemoryBudgetError(
                    f"{path.name} budget exceeded ({len(rendered)}/{max_chars} chars"
                    + (
                        f", {tok_count}/{max_tokens} tokens"
                        if max_tokens is not None
                        else ""
                    )
                    + "); consolidate or prune entries before writing.",
                    target=target,
                    attempted_chars=len(rendered),
                    max_chars=max_chars,
                    attempted_tokens=tok_count,
                    max_tokens=max_tokens,
                )

            # Policy == "prune_oldest": drop oldest entries from top until strictly within budget.
            while len(entries) > 1 and not self._within_budget(rendered, max_chars, max_tokens):
                entries.pop(0)
                pruned += 1
                rendered = self._render_entries(entries)

            if not self._within_budget(rendered, max_chars, max_tokens):
                tok_count = self._count_tokens(rendered)
                raise MemoryBudgetError(
                    f"Single entry exceeds entire {path.name} budget "
                    f"({len(rendered)}/{max_chars} chars"
                    + (
                        f", {tok_count}/{max_tokens} tokens"
                        if max_tokens is not None
                        else ""
                    )
                    + "); shorten the entry.",
                    target=target,
                    attempted_chars=len(rendered),
                    max_chars=max_chars,
                    attempted_tokens=tok_count,
                    max_tokens=max_tokens,
                )

        _atomic_write_text(path, rendered)
        tok_used = self._count_tokens(rendered)
        return MemoryWriteResult(
            target=target,
            path=path,
            chars_used=len(rendered),
            max_chars=max_chars,
            chars_remaining=max(max_chars - len(rendered), 0),
            tokens_used=tok_used,
            max_tokens=max_tokens,
            pruned_count=pruned,
            deduplicated=deduplicated,
        )

    def write_memory(
        self,
        content: str,
        *,
        overflow_policy: OverflowPolicy | None = None,
    ) -> MemoryWriteResult:
        """Atomically overwrite ``MEMORY.md`` under strict budget enforcement."""
        policy = overflow_policy or self.overflow_policy
        with self._lock:
            entries = self._parse_entries(content)
            return self._write_entries_locked(target="memory", entries=entries, policy=policy)

    def write_user(
        self,
        content: str,
        *,
        overflow_policy: OverflowPolicy | None = None,
    ) -> MemoryWriteResult:
        """Atomically overwrite ``USER.md`` under strict budget enforcement."""
        policy = overflow_policy or self.overflow_policy
        with self._lock:
            entries = self._parse_entries(content)
            return self._write_entries_locked(target="user", entries=entries, policy=policy)

    def append_memory(
        self,
        entry: str,
        *,
        target: MemoryTarget = "memory",
        category: str | None = None,
        overflow_policy: OverflowPolicy | None = None,
        evidence_source: EvidenceSource | str | None = None,
        evidence_ref: str | None = None,
    ) -> MemoryWriteResult:
        """Append a concise durable entry to ``MEMORY.md`` or ``USER.md`` atomically.

        Deduplicates identical entries and enforces strict character/token caps via
        ``overflow_policy`` (either pruning oldest entries or raising ``MemoryBudgetError``).
        When ``evidence_source`` is supplied and ``self.enforce_evimem_gate`` is enabled,
        validates the write via ``EviMemWriteGate`` before touching persistent storage.
        """
        if evidence_source is not None and self.enforce_evimem_gate:
            decision = self.write_gate.evaluate(
                evidence_source=evidence_source,
                evidence_ref=evidence_ref,
                content=entry,
            )
            if not decision.allowed:
                raise EviMemWriteError(decision)

        cleaned = " ".join(entry.strip().splitlines()).strip()
        if not cleaned:
            raise ValueError("Memory entry cannot be empty.")

        cat = (category or "").strip()
        if cleaned.startswith("- "):
            formatted = cleaned
        elif cat:
            formatted = f"- [{cat}] {cleaned}"
        else:
            formatted = f"- {cleaned}"

        policy = overflow_policy or self.overflow_policy
        with self._lock:
            raw = self.read_memory() if target == "memory" else self.read_user()
            entries = self._parse_entries(raw)
            if formatted in entries:
                return self._write_entries_locked(
                    target=target,
                    entries=entries,
                    policy=policy,
                    deduplicated=True,
                )
            entries.append(formatted)
            return self._write_entries_locked(
                target=target,
                entries=entries,
                policy=policy,
                deduplicated=False,
            )

    def write_verified_fact(
        self,
        entry: str,
        *,
        evidence_source: EvidenceSource | str | None,
        evidence_ref: str | None,
        target: MemoryTarget = "memory",
        category: str | None = None,
        fact_key: str | None = None,
        entity_key: str | None = None,
        overflow_policy: OverflowPolicy | None = None,
    ) -> VerifiedFactWriteResult:
        """Promote a verified L2 fact to persistent storage strictly guarded by ``EviMemWriteGate``.

        Disallowed sources (``MODEL_INFERENCE``, ``UNVERIFIED_SUMMARY``, ``SPECULATIVE_GUESS``)
        or missing ``evidence_ref`` are rejected without touching disk and recorded in gate telemetry.
        """
        if self.enforce_evimem_gate:
            decision = self.write_gate.evaluate(
                evidence_source=evidence_source,
                evidence_ref=evidence_ref,
                content=entry,
                fact_key=fact_key,
            )
            if not decision.allowed:
                return VerifiedFactWriteResult(decision=decision, write_result=None, provenance=None)
        else:
            coerced = EviMemWriteGate._coerce_source(evidence_source)
            decision = WriteGateDecision(
                allowed=True,
                reason="EviMem write gate bypassed (enforce_evimem_gate=False).",
                evidence_source=coerced,
                evidence_ref=(evidence_ref or "").strip(),
                fact_key=fact_key,
            )

        body = " ".join(entry.strip().splitlines()).strip()
        ref = (evidence_ref or "").strip()
        src_name = decision.evidence_source.name if decision.evidence_source is not None else "UNCHECKED"
        tagged = f"{body} [ev:{src_name} ref={ref}]" if ref else body
        write_res = self.append_memory(
            tagged,
            target=target,
            category=category,
            overflow_policy=overflow_policy,
        )
        source_file = self.memory_path.name if target == "memory" else self.user_path.name
        provenance = ProvenanceBlock(
            content=body,
            trust_tier=TrustTier.VERIFIED_L2_FACT,
            source=source_file,
            fact_key=fact_key,
            entity_key=entity_key,
            value=body,
            timestamp=time.time(),
            evidence_ref=ref,
        )
        return VerifiedFactWriteResult(
            decision=decision,
            write_result=write_res,
            provenance=provenance,
        )

    def evimem_stats(self) -> dict[str, Any]:
        """Return EviMem write-gate allow/reject telemetry."""
        return self.write_gate.stats()

    def budget_status(self) -> dict[str, Any]:
        """Return exact character/token utilization for both ``MEMORY.md`` and ``USER.md``."""
        with self._lock:
            mem = self.read_memory()
            usr = self.read_user()
            return {
                "memory": {
                    "path": str(self.memory_path),
                    "chars_used": len(mem),
                    "max_chars": self.max_memory_chars,
                    "chars_remaining": max(self.max_memory_chars - len(mem), 0),
                    "utilization": round(len(mem) / self.max_memory_chars, 4),
                    "tokens_used": self._count_tokens(mem),
                    "max_tokens": self.max_memory_tokens,
                },
                "user": {
                    "path": str(self.user_path),
                    "chars_used": len(usr),
                    "max_chars": self.max_user_chars,
                    "chars_remaining": max(self.max_user_chars - len(usr), 0),
                    "utilization": round(len(usr) / self.max_user_chars, 4),
                    "tokens_used": self._count_tokens(usr),
                    "max_tokens": self.max_user_tokens,
                },
            }

    def capture_snapshot(self) -> FrozenMemorySnapshot:
        """Load ``USER.md`` and ``MEMORY.md`` ONCE into a deterministic immutable snapshot."""
        with self._lock:
            user_text = self.read_user().strip()
            memory_text = self.read_memory().strip()

        sections: list[str] = []
        if user_text:
            sections.append(f"## USER.md\n{user_text}")
        if memory_text:
            sections.append(f"## MEMORY.md\n{memory_text}")
        rendered = "\n\n".join(sections)
        digest = hashlib.sha256(rendered.encode("utf-8")).hexdigest()
        return FrozenMemorySnapshot(
            memory_text=memory_text,
            user_text=user_text,
            rendered=rendered,
            sha256=digest,
            total_chars=len(rendered),
        )

    def snapshot_for_prefix(self) -> str:
        """Return a frozen deterministic string snapshot loaded ONCE at session start.

        Because Python strings are immutable, mid-session edits to ``MEMORY.md``/``USER.md``
        persist to disk for future sessions without invalidating the active session's KV prefix.
        """
        return self.capture_snapshot().rendered


class MemorySkillStore(BoundedMemoryStore):
    """EviMem-guarded persistent L2 memory store with optional attached session search & skills."""

    def __init__(
        self,
        root_dir: str | Path,
        *,
        max_memory_chars: int = 4000,
        max_user_chars: int = 2000,
        max_memory_tokens: int | None = None,
        max_user_tokens: int | None = None,
        overflow_policy: OverflowPolicy = "prune_oldest",
        tokenizer: Callable[[str], Sequence[int]] | None = None,
        enforce_evimem_gate: bool = True,
        write_gate: EviMemWriteGate | None = None,
        skills_dir: str | Path | None = None,
        search_db_path: str | Path | None = None,
    ) -> None:
        super().__init__(
            root_dir=root_dir,
            max_memory_chars=max_memory_chars,
            max_user_chars=max_user_chars,
            max_memory_tokens=max_memory_tokens,
            max_user_tokens=max_user_tokens,
            overflow_policy=overflow_policy,
            tokenizer=tokenizer,
            enforce_evimem_gate=enforce_evimem_gate,
            write_gate=write_gate,
        )
        self.skill_library: SkillLibrary | None = (
            SkillLibrary(skills_dir) if skills_dir is not None else None
        )
        self.search_index: SessionSearchIndex | None = (
            SessionSearchIndex(search_db_path) if search_db_path is not None else None
        )

    def close(self) -> None:
        if self.search_index is not None:
            self.search_index.close()


# ---------------------------------------------------------------------------
# 2. SQLite FTS5 (BM25) Past-Session Search Index
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SessionSearchHit:
    """Single BM25-ranked result from ``SessionSearchIndex``."""

    id: int
    session_id: str
    turn_index: int
    role: str
    content: str
    tool_calls_text: str
    solution_summary: str
    tags: str
    snippet: str
    score: float
    created_at: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "session_id": self.session_id,
            "turn_index": self.turn_index,
            "role": self.role,
            "content": self.content,
            "tool_calls_text": self.tool_calls_text,
            "solution_summary": self.solution_summary,
            "tags": self.tags,
            "snippet": self.snippet,
            "score": self.score,
            "created_at": self.created_at,
        }


def _stringify_tool_calls(tool_calls: Sequence[dict[str, Any]] | str | None) -> str:
    if not tool_calls:
        return ""
    if isinstance(tool_calls, str):
        return tool_calls.strip()
    parts: list[str] = []
    for tc in tool_calls:
        fn = tc.get("function") if isinstance(tc, dict) else None
        if isinstance(fn, dict):
            name = str(fn.get("name", ""))
            args = fn.get("arguments", "")
            if isinstance(args, dict):
                args = json.dumps(args, sort_keys=True, separators=(",", ":"))
            parts.append(f"{name}({args})")
        elif isinstance(tc, dict):
            name = str(tc.get("name", ""))
            args = tc.get("arguments", "")
            if isinstance(args, dict):
                args = json.dumps(args, sort_keys=True, separators=(",", ":"))
            parts.append(f"{name}({args})")
        else:
            parts.append(str(tc))
    return "\n".join(p for p in parts if p)


def _build_fts5_query(query: str) -> str:
    """Safely tokenize an arbitrary user query into an FTS5 BM25 match expression."""
    terms = _TOKEN_RE.findall(query)
    if not terms:
        return ""
    # Deduplicate preserving order; quote each token so punctuation/keywords cannot trigger syntax errors.
    unique_terms = list(dict.fromkeys(t.lower() for t in terms))
    return " OR ".join(f'"{t}"' for t in unique_terms)


class SessionSearchIndex:
    """SQLite FTS5 (BM25) full-text search index over past agent turns, tool calls, and solutions."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path_str = str(db_path)
        self._is_memory = self._db_path_str == ":memory:"
        if not self._is_memory:
            path = Path(self._db_path_str).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            self._db_path_str = str(path)

        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._db_path_str, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            if not self._is_memory:
                self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS session_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    turn_index INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tool_calls_text TEXT NOT NULL DEFAULT '',
                    solution_summary TEXT NOT NULL DEFAULT '',
                    tags TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_session_turns_session_turn
                    ON session_turns(session_id, turn_index);

                CREATE VIRTUAL TABLE IF NOT EXISTS session_turns_fts USING fts5(
                    session_id UNINDEXED,
                    role,
                    content,
                    tool_calls_text,
                    solution_summary,
                    tags,
                    content='session_turns',
                    content_rowid='id',
                    tokenize='porter unicode61'
                );

                CREATE TRIGGER IF NOT EXISTS session_turns_ai
                AFTER INSERT ON session_turns BEGIN
                    INSERT INTO session_turns_fts(
                        rowid, session_id, role, content, tool_calls_text, solution_summary, tags
                    )
                    VALUES (
                        new.id, new.session_id, new.role, new.content,
                        new.tool_calls_text, new.solution_summary, new.tags
                    );
                END;

                CREATE TRIGGER IF NOT EXISTS session_turns_ad
                AFTER DELETE ON session_turns BEGIN
                    INSERT INTO session_turns_fts(
                        session_turns_fts, rowid, session_id, role, content,
                        tool_calls_text, solution_summary, tags
                    )
                    VALUES (
                        'delete', old.id, old.session_id, old.role, old.content,
                        old.tool_calls_text, old.solution_summary, old.tags
                    );
                END;

                CREATE TRIGGER IF NOT EXISTS session_turns_au
                AFTER UPDATE ON session_turns BEGIN
                    INSERT INTO session_turns_fts(
                        session_turns_fts, rowid, session_id, role, content,
                        tool_calls_text, solution_summary, tags
                    )
                    VALUES (
                        'delete', old.id, old.session_id, old.role, old.content,
                        old.tool_calls_text, old.solution_summary, old.tags
                    );
                    INSERT INTO session_turns_fts(
                        rowid, session_id, role, content, tool_calls_text, solution_summary, tags
                    )
                    VALUES (
                        new.id, new.session_id, new.role, new.content,
                        new.tool_calls_text, new.solution_summary, new.tags
                    );
                END;
                """
            )
            self._conn.commit()

    def index_turn(
        self,
        session_id: str,
        turn_index: int,
        role: str,
        content: str,
        *,
        tool_calls: Sequence[dict[str, Any]] | str | None = None,
        solution_summary: str = "",
        tags: Sequence[str] | str | None = None,
        created_at: float | None = None,
    ) -> int:
        """Index a single turn (content + tool calls + optional solution summary) for BM25 search."""
        tc_text = _stringify_tool_calls(tool_calls)
        if isinstance(tags, str):
            tags_text = tags.strip()
        elif tags:
            tags_text = " ".join(str(t).strip() for t in tags if str(t).strip())
        else:
            tags_text = ""
        ts = float(created_at) if created_at is not None else time.time()

        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO session_turns (
                    session_id, turn_index, role, content,
                    tool_calls_text, solution_summary, tags, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(session_id),
                    int(turn_index),
                    str(role),
                    str(content),
                    tc_text,
                    str(solution_summary or ""),
                    tags_text,
                    ts,
                ),
            )
            self._conn.commit()
            assert cur.lastrowid is not None
            return int(cur.lastrowid)

    def index_session(
        self,
        session_id: str,
        messages: Sequence[dict[str, Any]],
        *,
        solution_summary: str = "",
        tags: Sequence[str] | str | None = None,
    ) -> int:
        """Bulk-index all non-system messages from a completed session."""
        indexed = 0
        for idx, msg in enumerate(messages):
            role = str(msg.get("role", "user"))
            if role == "system":
                continue
            self.index_turn(
                session_id=session_id,
                turn_index=idx,
                role=role,
                content=str(msg.get("content", "")),
                tool_calls=msg.get("tool_calls"),
                solution_summary=solution_summary if idx == len(messages) - 1 else "",
                tags=tags,
            )
            indexed += 1
        return indexed

    def search(
        self,
        query: str,
        *,
        limit: int = 5,
        session_id: str | None = None,
        role: str | None = None,
    ) -> list[SessionSearchHit]:
        """Run BM25 full-text search across indexed turns, tool calls, and solution summaries.

        Returns hits ordered by descending relevance (higher positive ``score`` = stronger BM25 match).
        """
        if limit <= 0:
            return []
        fts_query = _build_fts5_query(query)
        if not fts_query:
            return []

        where_clauses = ["session_turns_fts MATCH ?"]
        params: list[Any] = [fts_query]
        if session_id is not None:
            where_clauses.append("t.session_id = ?")
            params.append(session_id)
        if role is not None:
            where_clauses.append("t.role = ?")
            params.append(role)
        params.append(int(limit))

        sql = f"""
            SELECT
                t.id,
                t.session_id,
                t.turn_index,
                t.role,
                t.content,
                t.tool_calls_text,
                t.solution_summary,
                t.tags,
                t.created_at,
                snippet(session_turns_fts, 2, '[', ']', '...', 18) AS snippet,
                bm25(session_turns_fts, 0.0, 0.4, 1.0, 1.3, 2.0, 1.5) AS raw_bm25
            FROM session_turns_fts
            JOIN session_turns AS t ON t.id = session_turns_fts.rowid
            WHERE {' AND '.join(where_clauses)}
            ORDER BY raw_bm25 ASC, t.created_at DESC, t.id DESC
            LIMIT ?
        """

        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()

        hits: list[SessionSearchHit] = []
        for row in rows:
            raw_bm25 = float(row["raw_bm25"])
            relevance = round(-raw_bm25, 6)
            hits.append(
                SessionSearchHit(
                    id=int(row["id"]),
                    session_id=str(row["session_id"]),
                    turn_index=int(row["turn_index"]),
                    role=str(row["role"]),
                    content=str(row["content"]),
                    tool_calls_text=str(row["tool_calls_text"]),
                    solution_summary=str(row["solution_summary"]),
                    tags=str(row["tags"]),
                    snippet=str(row["snippet"] or ""),
                    score=relevance,
                    created_at=float(row["created_at"]),
                )
            )
        return hits

    def count(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS c FROM session_turns").fetchone()
            return int(row["c"]) if row else 0

    def delete_session(self, session_id: str) -> int:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM session_turns WHERE session_id = ?", (session_id,)
            )
            self._conn.commit()
            return int(cur.rowcount)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> SessionSearchIndex:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# 3. Reusable SKILL.md Procedure Library (Lazy Loading + BM25 Ranking)
# ---------------------------------------------------------------------------


def _slugify_skill_name(name: str) -> str:
    cleaned = name.strip().lower()
    slug = re.sub(r"[^a-z0-9_-]+", "-", cleaned).strip("-_")
    if not slug or ".." in slug:
        raise ValueError(f"Invalid skill name: {name!r}")
    return slug


def _one_line_description(description: str, max_chars: int = 180) -> str:
    first_line = " ".join(description.strip().splitlines()).strip()
    if len(first_line) > max_chars:
        return first_line[: max_chars - 3].rstrip() + "..."
    return first_line


@dataclass(frozen=True)
class SkillSummary:
    """Compact catalog entry (name + 1-line description only for minimal prompt tokens)."""

    name: str
    description: str
    triggers: tuple[str, ...] = ()
    path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
        }


@dataclass(frozen=True)
class SkillDocument:
    """Full lazily loaded ``SKILL.md`` procedure document."""

    name: str
    description: str
    body: str
    triggers: tuple[str, ...] = ()
    path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "triggers": list(self.triggers),
            "body": self.body,
            "path": str(self.path) if self.path is not None else None,
        }


@dataclass(frozen=True)
class SkillMatch:
    """BM25 + trigger relevance match returned by ``SkillLibrary.match_skills``."""

    name: str
    description: str
    triggers: tuple[str, ...]
    score: float
    matched_terms: tuple[str, ...]
    path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "triggers": list(self.triggers),
            "score": self.score,
            "matched_terms": list(self.matched_terms),
        }


def _tokenize_for_bm25(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


class SkillLibrary:
    """Reusable ``SKILL.md`` procedure store with YAML frontmatter and lazy body loading."""

    def __init__(self, skills_dir: str | Path) -> None:
        self.skills_dir = Path(skills_dir).expanduser()
        self.skills_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def _skill_path(self, name: str) -> Path:
        slug = _slugify_skill_name(name)
        return self.skills_dir / slug / "SKILL.md"

    @staticmethod
    def _serialize_skill_md(
        *,
        name: str,
        description: str,
        body: str,
        triggers: Sequence[str],
    ) -> str:
        frontmatter: dict[str, Any] = {
            "name": name,
            "description": _one_line_description(description),
            "triggers": [t.strip() for t in triggers if t and t.strip()],
        }
        yaml_block = yaml.safe_dump(
            frontmatter,
            sort_keys=False,
            allow_unicode=True,
            default_flow_style=False,
        ).strip()
        clean_body = body.strip()
        return f"---\n{yaml_block}\n---\n\n{clean_body}\n"

    @staticmethod
    def _parse_skill_md(path: Path) -> SkillDocument:
        raw = path.read_text(encoding="utf-8")
        match = _FRONTMATTER_RE.match(raw)
        if not match:
            raise ValueError(f"Malformed SKILL.md (missing YAML frontmatter): {path}")

        meta_raw, body = match.group(1), match.group(2).strip()
        meta = yaml.safe_load(meta_raw) or {}
        if not isinstance(meta, dict):
            raise ValueError(f"SKILL.md frontmatter must be a mapping: {path}")

        name = str(meta.get("name") or path.parent.name).strip()
        description = _one_line_description(str(meta.get("description", "")))
        raw_triggers = meta.get("triggers") or []
        if isinstance(raw_triggers, str):
            triggers = tuple(t.strip() for t in raw_triggers.split(",") if t.strip())
        elif isinstance(raw_triggers, list):
            triggers = tuple(str(t).strip() for t in raw_triggers if str(t).strip())
        else:
            triggers = ()

        return SkillDocument(
            name=name,
            description=description,
            body=body,
            triggers=triggers,
            path=path,
        )

    def _discover_skill_files(self) -> list[Path]:
        if not self.skills_dir.exists():
            return []
        files = list(self.skills_dir.glob("*/SKILL.md"))
        # Also discover flat markdown skills if present at top level.
        files.extend(
            p for p in self.skills_dir.glob("*.md") if p.is_file() and p.name != "README.md"
        )
        return sorted(files, key=lambda p: str(p))

    def save_skill(
        self,
        name: str,
        description: str,
        body: str,
        triggers: Sequence[str] | None = None,
    ) -> SkillDocument:
        """Atomically persist a reusable ``SKILL.md`` with YAML frontmatter."""
        slug = _slugify_skill_name(name)
        desc = _one_line_description(description)
        if not desc:
            raise ValueError("Skill description cannot be empty.")
        clean_body = body.strip()
        if not clean_body:
            raise ValueError("Skill body cannot be empty.")
        clean_triggers = tuple(
            dict.fromkeys(str(t).strip() for t in (triggers or []) if str(t).strip())
        )

        content = self._serialize_skill_md(
            name=slug,
            description=desc,
            body=clean_body,
            triggers=clean_triggers,
        )
        target = self._skill_path(slug)
        with self._lock:
            _atomic_write_text(target, content)

        return SkillDocument(
            name=slug,
            description=desc,
            body=clean_body,
            triggers=clean_triggers,
            path=target,
        )

    def list_skills(self) -> list[SkillSummary]:
        """Return a deterministic, tiny compact catalog (name + 1-line description only)."""
        with self._lock:
            summaries: list[SkillSummary] = []
            for path in self._discover_skill_files():
                try:
                    doc = self._parse_skill_md(path)
                except (OSError, ValueError, yaml.YAMLError):
                    continue
                summaries.append(
                    SkillSummary(
                        name=doc.name,
                        description=_one_line_description(doc.description),
                        triggers=doc.triggers,
                        path=path,
                    )
                )
        summaries.sort(key=lambda s: s.name)
        return summaries

    def format_compact_catalog(self) -> str:
        """Format skills as a minimal-token sorted markdown bullet list."""
        skills = self.list_skills()
        if not skills:
            return "(no skills installed)"
        return "\n".join(f"- {s.name}: {s.description}" for s in skills)

    def load_skill(self, name: str) -> SkillDocument:
        """Lazily load the full ``SKILL.md`` body for ``name``."""
        slug = _slugify_skill_name(name)
        with self._lock:
            direct = self._skill_path(slug)
            if direct.exists():
                return self._parse_skill_md(direct)
            # Fallback: scan for exact name match (e.g., flat .md skill).
            for path in self._discover_skill_files():
                try:
                    doc = self._parse_skill_md(path)
                except (OSError, ValueError, yaml.YAMLError):
                    continue
                if doc.name == name or _slugify_skill_name(doc.name) == slug:
                    return doc
        raise KeyError(f"Skill not found: {name!r}")

    def delete_skill(self, name: str) -> bool:
        """Remove a stored skill if present."""
        slug = _slugify_skill_name(name)
        with self._lock:
            target = self._skill_path(slug)
            if not target.exists():
                return False
            target.unlink(missing_ok=True)
            try:
                target.parent.rmdir()
            except OSError:
                pass
            return True

    def match_skills(self, query: str, *, limit: int = 5) -> list[SkillMatch]:
        """Rank stored skills against ``query`` using Okapi BM25 + trigger/name boosts."""
        if limit <= 0:
            return []
        query_lower = query.strip().lower()
        query_terms = list(dict.fromkeys(_tokenize_for_bm25(query_lower)))
        if not query_terms:
            return []

        with self._lock:
            docs: list[SkillDocument] = []
            for path in self._discover_skill_files():
                try:
                    docs.append(self._parse_skill_md(path))
                except (OSError, ValueError, yaml.YAMLError):
                    continue

        if not docs:
            return []

        # Build field-weighted BM25 corpus.
        tokenized_docs: list[list[str]] = []
        name_token_sets: list[set[str]] = []
        trigger_token_sets: list[set[str]] = []
        for doc in docs:
            name_toks = _tokenize_for_bm25(doc.name.replace("-", " "))
            desc_toks = _tokenize_for_bm25(doc.description)
            trig_toks = _tokenize_for_bm25(" ".join(doc.triggers))
            body_toks = _tokenize_for_bm25(doc.body)
            # Repeat high-signal fields lightly to encode field weights within BM25.
            combined = (name_toks * 3) + (trig_toks * 3) + (desc_toks * 2) + body_toks
            tokenized_docs.append(combined)
            name_token_sets.append(set(name_toks))
            trigger_token_sets.append(set(trig_toks))

        n_docs = len(tokenized_docs)
        avgdl = sum(len(d) for d in tokenized_docs) / max(n_docs, 1)
        doc_freqs: Counter[str] = Counter()
        for toks in tokenized_docs:
            for term in set(toks):
                doc_freqs[term] += 1

        k1 = 1.5
        b = 0.75
        matches: list[SkillMatch] = []

        for doc, toks, name_set, trig_set in zip(
            docs, tokenized_docs, name_token_sets, trigger_token_sets
        ):
            tf = Counter(toks)
            dl = len(toks) or 1
            bm25_score = 0.0
            matched_terms: list[str] = []

            for term in query_terms:
                freq = tf.get(term, 0)
                if freq <= 0:
                    continue
                matched_terms.append(term)
                df = doc_freqs.get(term, 0)
                # Standard Lucene/Robertson non-negative IDF variant.
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = freq + k1 * (1.0 - b + b * (dl / max(avgdl, 1.0)))
                bm25_score += idf * ((freq * (k1 + 1.0)) / denom)

                if term in name_set:
                    bm25_score += 0.75
                if term in trig_set:
                    bm25_score += 0.5

            # Strong phrase boost if a declared trigger phrase appears verbatim in the query.
            for trigger in doc.triggers:
                t_low = trigger.strip().lower()
                if t_low and t_low in query_lower:
                    bm25_score += 2.5
                    if t_low not in matched_terms:
                        matched_terms.append(t_low)

            if bm25_score > 0.0:
                matches.append(
                    SkillMatch(
                        name=doc.name,
                        description=doc.description,
                        triggers=doc.triggers,
                        score=round(bm25_score, 6),
                        matched_terms=tuple(matched_terms),
                        path=doc.path,
                    )
                )

        matches.sort(key=lambda m: (-m.score, m.name))
        return matches[:limit]


# ---------------------------------------------------------------------------
# 4. Deterministic OpenAI Tool Specs & Handlers for ToolRegistry
# ---------------------------------------------------------------------------


def _merge_call_args(args: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    if isinstance(args, dict):
        merged.update(args)
    merged.update(kwargs)
    return merged


def _make_tool_entry(
    *,
    name: str,
    description: str,
    parameters: dict[str, Any],
    handler: Callable[..., dict[str, Any]],
    read_only: bool,
) -> dict[str, Any]:
    canonical_params = _canonical_schema(parameters)
    openai_schema = _canonical_schema(
        {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": canonical_params,
            },
        }
    )
    return {
        "name": name,
        "description": description,
        "read_only": read_only,
        "parameters": canonical_params,
        "schema": openai_schema,
        "handler": handler,
    }


def build_memory_skill_tools(
    memory_store: BoundedMemoryStore | None,
    search_index: SessionSearchIndex | None,
    skill_library: SkillLibrary | None,
) -> list[dict[str, Any]]:
    """Build deterministic OpenAI tool specs & handlers ready to register into ``ToolRegistry``.

    Returns tools sorted alphabetically by name:
    - ``memory_append``
    - ``search_past_sessions``
    - ``skill_list``
    - ``skill_load``
    - ``skill_save``
    """
    tools: list[dict[str, Any]] = []

    if memory_store is not None:

        def _handle_memory_append(
            args: dict[str, Any] | None = None, **kwargs: Any
        ) -> dict[str, Any]:
            payload = _merge_call_args(args, **kwargs)
            entry = str(payload.get("entry", "")).strip()
            target = str(payload.get("target", "memory")).strip().lower()
            category = payload.get("category")
            if target not in ("memory", "user"):
                return {
                    "ok": False,
                    "error": f"Invalid target {target!r}; expected 'memory' or 'user'.",
                }
            try:
                res = memory_store.append_memory(
                    entry=entry,
                    target=target,  # type: ignore[arg-type]
                    category=str(category) if category else None,
                )
            except (MemoryBudgetError, ValueError) as exc:
                return {
                    "ok": False,
                    "error": str(exc),
                    "budget": memory_store.budget_status(),
                }
            out = res.to_dict()
            out["ok"] = True
            out["note"] = "Persisted atomically for future sessions; active KV prefix unchanged."
            return out

        tools.append(
            _make_tool_entry(
                name="memory_append",
                description=(
                    "Persist a concise durable fact or user preference to bounded MEMORY.md or "
                    "USER.md for future sessions without invalidating the active KV prefix."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "category": {
                            "type": "string",
                            "description": "Optional short label such as architecture, tooling, or preference.",
                        },
                        "entry": {
                            "type": "string",
                            "description": "Concise durable fact or preference to persist.",
                        },
                        "target": {
                            "type": "string",
                            "enum": ["memory", "user"],
                            "description": "Target file: 'memory' (MEMORY.md) or 'user' (USER.md).",
                        },
                    },
                    "required": ["entry"],
                    "additionalProperties": False,
                },
                handler=_handle_memory_append,
                read_only=False,
            )
        )

    if search_index is not None:

        def _handle_search_past_sessions(
            args: dict[str, Any] | None = None, **kwargs: Any
        ) -> dict[str, Any]:
            payload = _merge_call_args(args, **kwargs)
            query = str(payload.get("query", "")).strip()
            if not query:
                return {"ok": False, "error": "query must be a non-empty string."}
            raw_limit = payload.get("limit", 5)
            try:
                limit = max(1, min(int(raw_limit), 20))
            except (TypeError, ValueError):
                limit = 5
            session_id = payload.get("session_id")
            hits = search_index.search(
                query=query,
                limit=limit,
                session_id=str(session_id) if session_id else None,
            )
            return {
                "ok": True,
                "query": query,
                "count": len(hits),
                "results": [h.to_dict() for h in hits],
            }

        tools.append(
            _make_tool_entry(
                name="search_past_sessions",
                description=(
                    "Search past agent session turns, tool calls, and solutions on demand using "
                    "SQLite FTS5 BM25 ranking."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "limit": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 20,
                            "description": "Maximum number of BM25-ranked matches to return (default 5).",
                        },
                        "query": {
                            "type": "string",
                            "description": "Keywords or technical terms to search across past sessions.",
                        },
                        "session_id": {
                            "type": "string",
                            "description": "Optional session ID filter.",
                        },
                    },
                    "required": ["query"],
                    "additionalProperties": False,
                },
                handler=_handle_search_past_sessions,
                read_only=True,
            )
        )

    if skill_library is not None:

        def _handle_skill_list(
            args: dict[str, Any] | None = None, **kwargs: Any
        ) -> dict[str, Any]:
            payload = _merge_call_args(args, **kwargs)
            query = str(payload.get("query", "")).strip()
            raw_limit = payload.get("limit", 20)
            try:
                limit = max(1, min(int(raw_limit), 50))
            except (TypeError, ValueError):
                limit = 20

            if query:
                matched = skill_library.match_skills(query, limit=limit)
                return {
                    "ok": True,
                    "mode": "matched",
                    "query": query,
                    "count": len(matched),
                    "skills": [m.to_dict() for m in matched],
                }
            listed = skill_library.list_skills()[:limit]
            return {
                "ok": True,
                "mode": "catalog",
                "count": len(listed),
                "skills": [s.to_dict() for s in listed],
            }

        def _handle_skill_load(
            args: dict[str, Any] | None = None, **kwargs: Any
        ) -> dict[str, Any]:
            payload = _merge_call_args(args, **kwargs)
            name = str(payload.get("name", "")).strip()
            if not name:
                return {"ok": False, "error": "name must be a non-empty string."}
            try:
                doc = skill_library.load_skill(name)
            except (KeyError, ValueError) as exc:
                return {
                    "ok": False,
                    "error": str(exc),
                    "available": [s.name for s in skill_library.list_skills()],
                }
            return {"ok": True, "skill": doc.to_dict()}

        def _handle_skill_save(
            args: dict[str, Any] | None = None, **kwargs: Any
        ) -> dict[str, Any]:
            payload = _merge_call_args(args, **kwargs)
            name = str(payload.get("name", "")).strip()
            description = str(payload.get("description", "")).strip()
            body = str(payload.get("body", "")).strip()
            raw_triggers = payload.get("triggers")
            triggers = list(raw_triggers) if isinstance(raw_triggers, list) else []
            try:
                doc = skill_library.save_skill(
                    name=name,
                    description=description,
                    body=body,
                    triggers=triggers,
                )
            except ValueError as exc:
                return {"ok": False, "error": str(exc)}
            return {
                "ok": True,
                "skill": {
                    "name": doc.name,
                    "description": doc.description,
                    "triggers": list(doc.triggers),
                    "path": str(doc.path),
                },
            }

        tools.append(
            _make_tool_entry(
                name="skill_list",
                description=(
                    "List the compact catalog of reusable SKILL.md procedures (name + 1-line "
                    "description), or rank relevant skills by BM25 query."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "limit": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 50,
                            "description": "Maximum number of skills to return (default 20).",
                        },
                        "query": {
                            "type": "string",
                            "description": "Optional relevance query for BM25 skill matching.",
                        },
                    },
                    "required": [],
                    "additionalProperties": False,
                },
                handler=_handle_skill_list,
                read_only=True,
            )
        )

        tools.append(
            _make_tool_entry(
                name="skill_load",
                description="Lazily load the full markdown procedure body of a named SKILL.md.",
                parameters={
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "description": "Exact skill name from skill_list.",
                        },
                    },
                    "required": ["name"],
                    "additionalProperties": False,
                },
                handler=_handle_skill_load,
                read_only=True,
            )
        )

        tools.append(
            _make_tool_entry(
                name="skill_save",
                description=(
                    "Save or update a reusable SKILL.md procedure with YAML frontmatter "
                    "(name, description, triggers) and markdown body."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "body": {
                            "type": "string",
                            "description": "Markdown procedure instructions and verification steps.",
                        },
                        "description": {
                            "type": "string",
                            "description": "Concise 1-line summary of when to apply this skill.",
                        },
                        "name": {
                            "type": "string",
                            "description": "Short kebab-case skill identifier.",
                        },
                        "triggers": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional trigger phrases used for BM25 skill matching.",
                        },
                    },
                    "required": ["body", "description", "name"],
                    "additionalProperties": False,
                },
                handler=_handle_skill_save,
                read_only=False,
            )
        )

    tools.sort(key=lambda t: t["name"])
    return tools
