"""MLX-native LLGuidance bitmask application and SGLang-style Jump-Forward Decoding.

Zero CUDA, zero PyTorch: computes exact grammar bitmasks via Rust `llguidance` in
microseconds and applies/unpacks them via hoisted Apple Silicon Metal kernels in MLX.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import numpy as np
from llguidance import LLExecutor, LLMatcher, LLTokenizer
from llguidance.numpy import (
    allocate_token_bitmask,
    fill_next_token_bitmask,
    fill_next_token_bitmask_par_with_draft_tokens,
)
from numpy.typing import NDArray

# Hoisted Apple Silicon Metal kernels (compiled once, cached by MLX across calls).
_UNPACK_BITMASK_1D_KERNEL = mx.fast.metal_kernel(
    name="sg_unpack_llg_bitmask_1d",
    input_names=["mask", "tok_vocab", "zero", "neg_inf"],
    output_names=["out"],
    source="""
        uint elem = thread_position_in_grid.x;
        uint tv = tok_vocab[0];
        uint word_idx = elem >> 5;
        uint bit_idx = elem & 31u;
        bool allowed = (elem < tv)
            && (word_idx < uint(mask_shape[0]))
            && (((uint(mask[word_idx]) >> bit_idx) & 1u) != 0u);
        out[elem] = allowed ? zero[0] : neg_inf[0];
    """,
)

_UNPACK_BITMASK_2D_KERNEL = mx.fast.metal_kernel(
    name="sg_unpack_llg_bitmask_2d",
    input_names=["mask", "tok_vocab", "zero", "neg_inf"],
    output_names=["out"],
    source="""
        uint batch = thread_position_in_grid.y;
        uint elem = thread_position_in_grid.x;
        uint out_cols = threads_per_grid.x;
        uint tv = tok_vocab[0];
        uint word_idx = elem >> 5;
        uint bit_idx = elem & 31u;
        uint m_cols = uint(mask_shape[1]);
        bool allowed = (elem < tv)
            && (word_idx < m_cols)
            && (((uint(mask[batch * m_cols + word_idx]) >> bit_idx) & 1u) != 0u);
        out[batch * out_cols + elem] = allowed ? zero[0] : neg_inf[0];
    """,
)

_APPLY_BITMASK_2D_KERNEL = mx.fast.metal_kernel(
    name="sg_apply_llg_bitmask_2d",
    input_names=["inp", "mask", "tok_vocab", "neg_inf"],
    output_names=["out"],
    source="""
        uint batch = thread_position_in_grid.y;
        uint elem = thread_position_in_grid.x;
        uint tv = tok_vocab[0];
        uint word_idx = elem >> 5;
        uint bit_idx = elem & 31u;
        uint m_cols = uint(mask_shape[1]);
        uint mask_row = (mask_shape[0] == 1) ? 0u : batch;
        bool allowed = (elem < tv)
            && (word_idx < m_cols)
            && (((uint(mask[mask_row * m_cols + word_idx]) >> bit_idx) & 1u) != 0u);
        uint idx = batch * uint(inp_shape[1]) + elem;
        out[idx] = allowed ? inp[idx] : neg_inf[0];
    """,
)

_SCALAR_CACHE: dict[mx.Dtype, tuple[mx.array, mx.array]] = {}


def _get_zero_and_neg_inf(dtype: mx.Dtype) -> tuple[mx.array, mx.array]:
    pair = _SCALAR_CACHE.get(dtype)
    if pair is None:
        pair = (
            mx.array([0.0], dtype=dtype),
            mx.array([-float("inf")], dtype=dtype),
        )
        mx.eval(pair[0], pair[1])
        _SCALAR_CACHE[dtype] = pair
    return pair


@dataclass
class JumpForwardTelemetry:
    """Snapshot of grammar masking and jump-forward decoding telemetry."""

    mask_calls: int = 0
    total_mask_ms: float = 0.0
    total_bitmask_ms: float = 0.0
    jump_forward_tokens_saved: int = 0
    jump_events: int = 0
    consumed_tokens: int = 0

    @property
    def mean_mask_us(self) -> float:
        if self.mask_calls == 0:
            return 0.0
        return (self.total_mask_ms * 1000.0) / self.mask_calls

    @property
    def mean_bitmask_us(self) -> float:
        if self.mask_calls == 0:
            return 0.0
        return (self.total_bitmask_ms * 1000.0) / self.mask_calls

    @property
    def jump_forward_fraction(self) -> float:
        if self.consumed_tokens == 0:
            return 0.0
        return self.jump_forward_tokens_saved / self.consumed_tokens

    def to_dict(self) -> dict[str, Any]:
        return {
            "mask_calls": self.mask_calls,
            "total_mask_ms": round(self.total_mask_ms, 4),
            "total_bitmask_ms": round(self.total_bitmask_ms, 4),
            "mean_mask_us": round(self.mean_mask_us, 2),
            "mean_bitmask_us": round(self.mean_bitmask_us, 2),
            "jump_forward_tokens_saved": self.jump_forward_tokens_saved,
            "jump_events": self.jump_events,
            "consumed_tokens": self.consumed_tokens,
            "jump_forward_fraction": round(self.jump_forward_fraction, 4),
        }


class JumpForwardController:
    """Constrained decoding controller with MLX bitmasking, jump-forward, and O(1) rollback.

    Wraps an ``llguidance.LLMatcher`` and ``LLTokenizer`` to provide:
      * Microsecond-level token bitmask computation via ``fill_next_token_bitmask``.
      * Fused Apple Silicon Metal mask unpacking (`compute_mask_mlx`) and direct
        logit masking (`apply_mask`) for both target and speculative draft logits.
      * SGLang-style Jump-Forward Decoding (`get_forced_jump_tokens`) that skips
        deterministic grammar syntax tokens in zero model forward passes.
      * O(1) speculative decoding rejection rollback (`rollback(n_tokens)`).
    """

    def __init__(
        self,
        matcher: LLMatcher,
        tokenizer: LLTokenizer,
        *,
        executor: LLExecutor | None = None,
    ) -> None:
        if matcher.is_error():
            raise ValueError(f"LLMatcher entered error state: {matcher.get_error()}")
        self.matcher = matcher
        self.tokenizer = tokenizer
        self._executor = executor
        self._tok_vocab = int(tokenizer.vocab_size)
        self._tok_vocab_arr = mx.array([self._tok_vocab], dtype=mx.uint32)
        mx.eval(self._tok_vocab_arr)

        # Preallocated contiguous int32 bitmask buffer (reused across steps -> 0 allocs).
        self._bitmask: NDArray[np.int32] = allocate_token_bitmask(1, self._tok_vocab)

        # Telemetry counters
        self.mask_calls: int = 0
        self.total_mask_ms: float = 0.0
        self.total_bitmask_ms: float = 0.0
        self.jump_forward_tokens_saved: int = 0
        self.jump_events: int = 0
        self._consumed_tokens: int = 0

    @property
    def vocab_size(self) -> int:
        return self._tok_vocab

    @property
    def is_accepting(self) -> bool:
        return self.matcher.is_accepting()

    @property
    def is_stopped(self) -> bool:
        return self.matcher.is_stopped()

    @property
    def is_error(self) -> bool:
        return self.matcher.is_error()

    def get_error(self) -> str:
        return self.matcher.get_error()

    def stop_reason(self) -> str:
        return str(self.matcher.stop_reason())

    def compute_bitmask_np(self) -> NDArray[np.int32]:
        """Fill and return the reusable (1, ceil(vocab/32)) int32 bitmask array."""
        t0 = time.perf_counter()
        fill_next_token_bitmask(self.matcher, self._bitmask, 0)
        self.total_bitmask_ms += (time.perf_counter() - t0) * 1000.0
        return self._bitmask

    def compute_mask_mlx(
        self,
        vocab_size: int | None = None,
        *,
        dtype: mx.Dtype = mx.float32,
    ) -> mx.array:
        """Compute exact additive MLX logit mask (0.0 allowed, -inf disallowed).

        Supports padded model ``vocab_size >= tokenizer.vocab_size`` by masking
        all token indices ``>= tokenizer.vocab_size`` to ``-inf``.
        """
        v = self._tok_vocab if vocab_size is None else int(vocab_size)
        if v <= 0:
            raise ValueError(f"vocab_size must be positive, got {v}")

        t0 = time.perf_counter()
        t_bm0 = t0
        fill_next_token_bitmask(self.matcher, self._bitmask, 0)
        t_bm1 = time.perf_counter()

        zero, neg_inf = _get_zero_and_neg_inf(dtype)
        mask_mx = mx.array(self._bitmask[0])
        out = _UNPACK_BITMASK_1D_KERNEL(
            inputs=[mask_mx, self._tok_vocab_arr, zero, neg_inf],
            template=[("T", dtype)],
            grid=(v, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(v,)],
            output_dtypes=[dtype],
        )[0]

        t1 = time.perf_counter()
        self.mask_calls += 1
        self.total_bitmask_ms += (t_bm1 - t_bm0) * 1000.0
        self.total_mask_ms += (t1 - t0) * 1000.0
        return out

    def apply_mask(self, logits: mx.array) -> mx.array:
        """Apply current grammar constraint directly to target or draft logits.

        Preserves input shape for 1D ``(V,)``, 2D ``(B, V)``, and 3D ``(B, T, V)``
        (applying the current mask to the last sequence position for 3D logits).
        """
        orig_ndim = logits.ndim
        if orig_ndim not in (1, 2, 3):
            raise ValueError(f"Expected 1D, 2D, or 3D logits, got shape {logits.shape}")

        t0 = time.perf_counter()
        t_bm0 = t0
        fill_next_token_bitmask(self.matcher, self._bitmask, 0)
        t_bm1 = time.perf_counter()

        dtype = logits.dtype
        _, neg_inf = _get_zero_and_neg_inf(dtype)
        mask_mx = mx.array(self._bitmask)

        if orig_ndim == 1:
            logits_2d = mx.expand_dims(logits, axis=0)
            batch, vocab = logits_2d.shape
            masked_2d = _APPLY_BITMASK_2D_KERNEL(
                inputs=[logits_2d, mask_mx, self._tok_vocab_arr, neg_inf],
                template=[("T", dtype)],
                grid=(vocab, batch, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(batch, vocab)],
                output_dtypes=[dtype],
            )[0]
            result = masked_2d[0]
        elif orig_ndim == 2:
            batch, vocab = logits.shape
            result = _APPLY_BITMASK_2D_KERNEL(
                inputs=[logits, mask_mx, self._tok_vocab_arr, neg_inf],
                template=[("T", dtype)],
                grid=(vocab, batch, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(batch, vocab)],
                output_dtypes=[dtype],
            )[0]
        else:
            # 3D (B, T, V): apply mask to the final step logits cleanly.
            batch, seq_len, vocab = logits.shape
            last_2d = logits[:, -1, :]
            masked_last = _APPLY_BITMASK_2D_KERNEL(
                inputs=[last_2d, mask_mx, self._tok_vocab_arr, neg_inf],
                template=[("T", dtype)],
                grid=(vocab, batch, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(batch, vocab)],
                output_dtypes=[dtype],
            )[0]
            if seq_len == 1:
                result = mx.expand_dims(masked_last, axis=1)
            else:
                result = mx.concatenate([logits[:, :-1, :], mx.expand_dims(masked_last, axis=1)], axis=1)

        t1 = time.perf_counter()
        self.mask_calls += 1
        self.total_bitmask_ms += (t_bm1 - t_bm0) * 1000.0
        self.total_mask_ms += (t1 - t0) * 1000.0
        return result

    def compute_speculative_masks_mlx(
        self,
        draft_tokens: list[int],
        vocab_size: int | None = None,
        *,
        dtype: mx.Dtype = mx.float32,
    ) -> mx.array:
        """Compute additive MLX masks for current position + all K speculative draft positions.

        Returns an MLX array of shape ``(len(draft_tokens) + 1, vocab_size)`` without
        mutating the matcher state (llguidance internally rolls back after computing masks).
        """
        v = self._tok_vocab if vocab_size is None else int(vocab_size)
        if not draft_tokens:
            return mx.expand_dims(self.compute_mask_mlx(vocab_size=v, dtype=dtype), axis=0)
        n_positions = len(draft_tokens) + 1
        if self._executor is None:
            self._executor = LLExecutor(num_threads=1)

        t0 = time.perf_counter()
        t_bm0 = t0
        spec_bitmask = allocate_token_bitmask(n_positions, self._tok_vocab)
        fill_next_token_bitmask_par_with_draft_tokens(
            self._executor,
            [(self.matcher, 0, list(draft_tokens))],
            spec_bitmask,
        )
        t_bm1 = time.perf_counter()

        zero, neg_inf = _get_zero_and_neg_inf(dtype)
        mask_mx = mx.array(spec_bitmask)
        out = _UNPACK_BITMASK_2D_KERNEL(
            inputs=[mask_mx, self._tok_vocab_arr, zero, neg_inf],
            template=[("T", dtype)],
            grid=(v, n_positions, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n_positions, v)],
            output_dtypes=[dtype],
        )[0]

        t1 = time.perf_counter()
        self.mask_calls += n_positions
        self.total_bitmask_ms += (t_bm1 - t_bm0) * 1000.0
        self.total_mask_ms += (t1 - t0) * 1000.0
        return out

    def get_forced_jump_tokens(
        self,
        *,
        consume: bool = True,
        max_rounds: int = 8,
    ) -> list[int]:
        """Extract all deterministic fast-forward tokens in 0 model forward passes.

        Uses ``llguidance.LLMatcher.compute_ff_tokens()`` to immediately jump over
        fixed syntax (e.g., XML tags, JSON keys, closing delimiters) and advances
        the matcher cleanly when ``consume=True``.
        """
        if self.matcher.is_stopped() or self.matcher.is_error():
            return []

        if not consume:
            return list(self.matcher.compute_ff_tokens())

        jumped: list[int] = []
        for _ in range(max_rounds):
            if self.matcher.is_stopped() or self.matcher.is_error():
                break
            ff = self.matcher.compute_ff_tokens()
            if not ff:
                break
            ok = self.matcher.consume_tokens(ff)
            if not ok:
                # Defensive guard: should never happen for matcher-provided FF tokens.
                break
            jumped.extend(ff)

        if jumped:
            self.jump_forward_tokens_saved += len(jumped)
            self.jump_events += 1
            self._consumed_tokens += len(jumped)
        return jumped

    def consume_token(self, token_id: int) -> bool:
        """Advance the matcher by a single sampled token."""
        ok = self.matcher.consume_token(int(token_id))
        if ok:
            self._consumed_tokens += 1
        return ok

    def consume_tokens(self, token_ids: list[int]) -> bool:
        """Advance the matcher by a sequence of tokens."""
        if not token_ids:
            return True
        ok = self.matcher.consume_tokens([int(t) for t in token_ids])
        if ok:
            self._consumed_tokens += len(token_ids)
        return ok

    def validate_tokens(self, token_ids: list[int]) -> int:
        """Return how many prefix tokens in ``token_ids`` are valid without consuming them."""
        if not token_ids:
            return 0
        return int(self.matcher.validate_tokens([int(t) for t in token_ids]))

    def rollback(self, n_tokens: int) -> bool:
        """Roll back the last ``n_tokens`` consumed tokens in O(1) for speculative rejection."""
        if n_tokens < 0:
            raise ValueError(f"n_tokens must be >= 0, got {n_tokens}")
        if n_tokens == 0:
            return True
        ok = self.matcher.rollback(int(n_tokens))
        if ok:
            self._consumed_tokens = max(0, self._consumed_tokens - n_tokens)
        return ok

    def reset(self) -> bool:
        """Reset matcher automaton to its initial state."""
        ok = self.matcher.reset()
        if ok:
            self._consumed_tokens = 0
        return ok

    def deep_copy(self) -> JumpForwardController:
        """Create an independent snapshot of this controller and its matcher state."""
        cloned = JumpForwardController(
            self.matcher.deep_copy(),
            self.tokenizer,
            executor=self._executor,
        )
        cloned.mask_calls = self.mask_calls
        cloned.total_mask_ms = self.total_mask_ms
        cloned.total_bitmask_ms = self.total_bitmask_ms
        cloned.jump_forward_tokens_saved = self.jump_forward_tokens_saved
        cloned.jump_events = self.jump_events
        cloned._consumed_tokens = self._consumed_tokens
        return cloned

    def telemetry(self) -> JumpForwardTelemetry:
        """Return a structured telemetry snapshot."""
        return JumpForwardTelemetry(
            mask_calls=self.mask_calls,
            total_mask_ms=self.total_mask_ms,
            total_bitmask_ms=self.total_bitmask_ms,
            jump_forward_tokens_saved=self.jump_forward_tokens_saved,
            jump_events=self.jump_events,
            consumed_tokens=self._consumed_tokens,
        )
