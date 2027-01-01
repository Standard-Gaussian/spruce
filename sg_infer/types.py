"""Shared protocols and dataclasses across kernels, caches, speculation, grammar, and server."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import mlx.core as mx


@runtime_checkable
class RollbackCacheProtocol(Protocol):
    """Unified KV cache contract guaranteeing O(1) speculative rollback at any context length."""

    offset: int

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> tuple[Any, Any]: ...
    def is_trimmable(self) -> bool: ...
    def trim(self, n: int) -> int: ...
    def size(self) -> int: ...
    def make_mask(self, N: int, window_size: int | None = None, return_array: bool = False) -> Any: ...
    def clone_shallow(self) -> RollbackCacheProtocol: ...

    @property
    def nbytes(self) -> int: ...


@dataclass
class DraftProposal:
    """Candidate token block proposed by any speculative drafter tier."""

    tokens: list[int]
    draft_probs: mx.array | None = None  # [K, V] or [K] scalar prob of each drafted token
    tier: str = "unknown"  # "suffix" | "mtp" | "dflash" | "ane" | "jump"
    draft_time_ms: float = 0.0


@dataclass
class StepTelemetry:
    """Per-request hardware and algorithmic telemetry."""

    prompt_tokens: int = 0
    cached_prefix_tokens: int = 0
    generated_tokens: int = 0
    prefill_time_ms: float = 0.0
    ttft_ms: float = 0.0
    decode_time_ms: float = 0.0
    decode_steps: int = 0
    spec_draft_tokens: int = 0
    spec_accepted_tokens: int = 0
    jump_forward_tokens: int = 0
    model_bytes_per_pass: int = 0
    kv_bytes_read: int = 0
    peak_memory_bytes: int = 0
    itl_ms: list[float] = field(default_factory=list)

    @property
    def prefill_tok_s(self) -> float:
        active_prompt = max(self.prompt_tokens - self.cached_prefix_tokens, 0)
        if self.prefill_time_ms <= 0 or active_prompt == 0:
            return 0.0
        return active_prompt / (self.prefill_time_ms / 1000.0)

    @property
    def decode_tok_s(self) -> float:
        if self.decode_time_ms <= 0 or self.generated_tokens == 0:
            return 0.0
        return self.generated_tokens / (self.decode_time_ms / 1000.0)

    @property
    def mean_accepted_length(self) -> float:
        if self.decode_steps == 0:
            return 1.0
        return self.generated_tokens / self.decode_steps

    @property
    def mean_accepted_length_tau(self) -> float:
        return self.mean_accepted_length

    @property
    def prefix_hit_rate(self) -> float:
        if self.prompt_tokens == 0:
            return 0.0
        return self.cached_prefix_tokens / self.prompt_tokens

    def mbu_percent(self, peak_bandwidth_gbs: float = 307.0) -> float:
        """Achieved Memory Bandwidth Utilization (% of hardware peak) during decode."""
        if self.decode_time_ms <= 0 or self.decode_steps == 0 or self.model_bytes_per_pass <= 0:
            return 0.0
        total_bytes = self.decode_steps * self.model_bytes_per_pass + self.kv_bytes_read
        achieved_gbs = (total_bytes / 1e9) / (self.decode_time_ms / 1000.0)
        return min(100.0 * achieved_gbs / peak_bandwidth_gbs, 200.0)

    def to_dict(self, peak_bandwidth_gbs: float = 307.0) -> dict[str, Any]:
        sorted_itl = sorted(self.itl_ms)
        n = len(sorted_itl)
        p50 = sorted_itl[n // 2] if n else 0.0
        p95 = sorted_itl[min(int(0.95 * n), n - 1)] if n else 0.0
        p99 = sorted_itl[min(int(0.99 * n), n - 1)] if n else 0.0
        return {
            "prompt_tokens": self.prompt_tokens,
            "cached_prefix_tokens": self.cached_prefix_tokens,
            "prefix_hit_rate": round(self.prefix_hit_rate, 4),
            "generated_tokens": self.generated_tokens,
            "ttft_ms": round(self.ttft_ms, 2),
            "prefill_tok_s": round(self.prefill_tok_s, 2),
            "decode_tok_s": round(self.decode_tok_s, 2),
            "decode_steps": self.decode_steps,
            "mean_accepted_length_tau": round(self.mean_accepted_length, 3),
            "spec_draft_tokens": self.spec_draft_tokens,
            "spec_accepted_tokens": self.spec_accepted_tokens,
            "jump_forward_tokens": self.jump_forward_tokens,
            "mbu_percent": round(self.mbu_percent(peak_bandwidth_gbs), 2),
            "peak_memory_gb": round(self.peak_memory_bytes / (1024**3), 3),
            "itl_p50_ms": round(p50, 2),
            "itl_p95_ms": round(p95, 2),
            "itl_p99_ms": round(p99, 2),
        }


@dataclass
class ToolCallResult:
    """Normalized tool call extracted from XML_ATEM or Hermes/Qwen JSON."""

    id: str
    name: str
    arguments: dict[str, Any]
    raw_text: str = ""
    dialect: str = "json"  # "xml_atem" | "json"
