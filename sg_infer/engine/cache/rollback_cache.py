"""Rollback-safe KV caches for speculative decoding on Apple Silicon MLX.

Fixes two critical limitations in upstream `mlx_lm.models.cache`:
1. `RotatingKVCache.is_trimmable()` returns `False` once `offset >= max_size`,
   breaking speculative decoding on sliding-window models (e.g. Muse Glimmer's
   39 sliding-window layers past 2,048 tokens, Gemma 3/4, Mistral).
   `RollbackRotatingKVCache` allocates a circular ring buffer of capacity
   `max_size + max_spec_tokens` with canonical slot addressing so writing up to
   `max_spec_tokens` speculative tokens NEVER overwrites any live window token,
   keeping `is_trimmable() == True` and `trim(n)` O(1) across unlimited wraps.
2. `RotatingKVCache.to_quantized()` raises `NotImplementedError`.
   `QuantizedRollbackKVCache` supports BOTH full-attention (`max_size=None`) and
   sliding-window (`max_size=2048`) quantized KV storage with O(1) rollback and
   100% compatibility with `mlx_lm.models.base.scaled_dot_product_attention`.
"""

from __future__ import annotations

from typing import Any, Sequence

import mlx.core as mx
from mlx.utils import tree_map, tree_reduce
from mlx_lm.models.base import create_causal_mask
from mlx_lm.models.cache import (
    KVCache,
    QuantizedKVCache,
    RotatingKVCache,
    create_attention_mask,
)

from ..kernels.kivi_metal import (
    can_use_metal_kivi_flash_decode,
    metal_kivi_flash_decode,
)
from .turboquant import (
    TurboQuantFixedKVCache,
    TurboQuantKVCache,
    parse_left_pad_lengths,
)


def _write_ring_4d(
    buf: mx.array,
    src: mx.array,
    start_pos: int,
    keep: int,
    ring_cap: int,
    capacity: int,
) -> mx.array:
    """Write 4D tensor `src` `(B, H, S, D)` at logical `[start_pos, start_pos + S)` into ring `buf`."""
    S = src.shape[2]
    if S == 0:
        return buf

    # 1. Pinned sink prefix [0, keep)
    if start_pos < keep:
        k_end = min(keep, start_pos + S)
        k_len = k_end - start_pos
        buf[:, :, start_pos:k_end, :] = src[:, :, :k_len, :]
        src = src[:, :, k_len:, :]
        start_pos = k_end
        S -= k_len
        if S == 0:
            return buf

    # 2. Circular ring region [keep, capacity)
    if S >= ring_cap:
        tail = src[:, :, S - ring_cap :, :]
        tail_start_pos = start_pos + S - ring_cap
        write_slot = keep + ((tail_start_pos - keep) % ring_cap)
        if write_slot == keep:
            buf[:, :, keep:capacity, :] = tail
        else:
            first_len = capacity - write_slot
            buf[:, :, write_slot:capacity, :] = tail[:, :, :first_len, :]
            buf[:, :, keep : keep + (ring_cap - first_len), :] = tail[:, :, first_len:, :]
    else:
        write_slot = keep + ((start_pos - keep) % ring_cap)
        space = capacity - write_slot
        if S <= space:
            buf[:, :, write_slot : write_slot + S, :] = src
        else:
            buf[:, :, write_slot:capacity, :] = src[:, :, :space, :]
            buf[:, :, keep : keep + (S - space), :] = src[:, :, space:, :]
    return buf


def _read_ring_4d(
    buf: mx.array,
    end_offset: int,
    max_len: int,
    keep: int,
    ring_cap: int,
    capacity: int,
) -> mx.array:
    """Return chronological 4D slice of up to `max_len` tokens ending at `end_offset`."""
    total_len = min(end_offset, max_len)
    if total_len == 0:
        return buf[:, :, :0, :]
    if end_offset <= keep or total_len <= keep:
        return buf[:, :, :total_len, :]

    ring_len = total_len - keep
    start_pos = end_offset - ring_len
    start_slot = keep + ((start_pos - keep) % ring_cap)
    space = capacity - start_slot

    if ring_len <= space:
        ring_view = buf[:, :, start_slot : start_slot + ring_len, :]
    else:
        ring_view = mx.concatenate(
            [
                buf[:, :, start_slot:capacity, :],
                buf[:, :, keep : keep + (ring_len - space), :],
            ],
            axis=2,
        )

    if keep == 0:
        return ring_view
    return mx.concatenate([buf[:, :, :keep, :], ring_view], axis=2)


class RollbackKVCache:
    """Full-attention KV cache with O(1) speculative rollback and shallow COW cloning."""

    step = 256

    def __init__(self, step: int = 256):
        self.keys: mx.array | None = None
        self.values: mx.array | None = None
        self.offset: int = 0
        self.step: int = step

    def update_and_fetch(
        self, keys: mx.array, values: mx.array
    ) -> tuple[mx.array | None, mx.array | None]:
        prev = self.offset
        S = keys.shape[2]
        if self.keys is None or (prev + S) > self.keys.shape[2]:
            B, n_kv_heads, _, k_head_dim = keys.shape
            v_head_dim = values.shape[3]
            n_steps = (self.step + S - 1) // self.step
            k_shape = (B, n_kv_heads, n_steps * self.step, k_head_dim)
            v_shape = (B, n_kv_heads, n_steps * self.step, v_head_dim)
            new_k = mx.zeros(k_shape, keys.dtype)
            new_v = mx.zeros(v_shape, values.dtype)
            if self.keys is not None:
                if prev != self.keys.shape[2]:
                    self.keys = self.keys[:, :, :prev, :]
                    self.values = self.values[:, :, :prev, :]
                self.keys = mx.concatenate([self.keys, new_k], axis=2)
                self.values = mx.concatenate([self.values, new_v], axis=2)
            else:
                self.keys, self.values = new_k, new_v

        self.offset = prev + S
        self.keys[:, :, prev : self.offset, :] = keys
        self.values[:, :, prev : self.offset, :] = values
        return self.keys_and_values()

    def keys_and_values(self) -> tuple[mx.array, mx.array]:
        if self.keys is None or self.values is None:
            raise RuntimeError("RollbackKVCache is empty.")
        if self.offset < self.keys.shape[2]:
            return self.keys[:, :, : self.offset, :], self.values[:, :, : self.offset, :]
        return self.keys, self.values

    def size(self) -> int:
        return self.offset

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        n = max(0, min(self.offset, int(n)))
        self.offset -= n
        return n

    def make_mask(
        self,
        N: int,
        window_size: int | None = None,
        return_array: bool = False,
    ) -> Any:
        return create_attention_mask(
            N, offset=self.offset, return_array=return_array, window_size=window_size
        )

    def clone_shallow(self) -> RollbackKVCache:
        clone = RollbackKVCache(step=self.step)
        clone.offset = self.offset
        if self.keys is not None:
            # Slicing creates a distinct zero-copy MLX array wrapper safe from slice mutation
            clone.keys = self.keys[:]
            clone.values = self.values[:]
        return clone

    def to_quantized(self, group_size: int = 64, bits: int = 4) -> QuantizedRollbackKVCache:
        qcache = QuantizedRollbackKVCache(
            bits=bits, group_size=group_size, max_size=None, step=self.step
        )
        qcache.offset = self.offset
        if self.keys is not None and self.values is not None:
            qcache.keys = mx.quantize(self.keys, group_size=group_size, bits=bits)
            qcache.values = mx.quantize(self.values, group_size=group_size, bits=bits)
        return qcache

    def empty(self) -> bool:
        return self.keys is None

    @property
    def nbytes(self) -> int:
        if self.keys is None or self.values is None:
            return 0
        return self.keys.nbytes + self.values.nbytes

    @property
    def state(self) -> tuple[mx.array | None, mx.array | None, int]:
        return self.keys, self.values, self.offset

    @state.setter
    def state(self, v: tuple[mx.array | None, mx.array | None, int]) -> None:
        self.keys, self.values, self.offset = v
        if not hasattr(self, "step"):
            self.step = type(self).step

    @classmethod
    def from_state(cls, state: tuple[mx.array | None, mx.array | None, int]) -> RollbackKVCache:
        obj = cls.__new__(cls)
        obj.step = cls.step
        obj.state = state
        return obj


class RollbackRotatingKVCache:
    """Sliding-window KV cache with circular guard band guaranteeing O(1) rollback past `max_size`.

    Allocates a circular ring buffer of `capacity = max_size + max_spec_tokens`.
    Logical position `p >= keep` is stored at canonical slot
    `keep + (p - keep) % ((max_size - keep) + max_spec_tokens)`.

    Invariant: After writing any speculative block of length `S <= max_spec_tokens`
    and rolling back any `n <= S` tokens, EVERY live token in the `max_size`
    sliding window remains 100% intact across arbitrary wrap-arounds!
    """

    step = 256

    def __init__(
        self,
        max_size: int,
        keep: int = 0,
        max_spec_tokens: int = 32,
        step: int = 256,
    ):
        if max_size <= 0:
            raise ValueError(f"max_size must be positive, got {max_size}.")
        if not (0 <= keep < max_size):
            raise ValueError(f"keep ({keep}) must satisfy 0 <= keep < max_size ({max_size}).")
        if max_spec_tokens < 0:
            raise ValueError(f"max_spec_tokens must be >= 0, got {max_spec_tokens}.")

        self.max_size: int = max_size
        self.keep: int = keep
        self.max_spec_tokens: int = max_spec_tokens
        self.capacity: int = max_size + max_spec_tokens
        self._ring_cap: int = (max_size - keep) + max_spec_tokens
        self.step: int = step

        self.keys: mx.array | None = None
        self.values: mx.array | None = None
        self.offset: int = 0
        self._idx: int = 0
        self._max_written: int = 0

    def _slot_for_pos(self, pos: int) -> int:
        if pos < self.keep:
            return pos
        return self.keep + ((pos - self.keep) % self._ring_cap)

    def _ensure_capacity(
        self,
        B: int,
        n_kv_heads: int,
        target_offset: int,
        k_dim: int,
        v_dim: int,
        k_dtype: mx.Dtype,
        v_dtype: mx.Dtype,
    ) -> None:
        if self.keys is None:
            want = max(self.keep, target_offset)
            alloc_len = min(self.capacity, ((want + self.step - 1) // self.step) * self.step)
            self.keys = mx.zeros((B, n_kv_heads, alloc_len, k_dim), dtype=k_dtype)
            self.values = mx.zeros((B, n_kv_heads, alloc_len, v_dim), dtype=v_dtype)
        elif self.keys.shape[2] < self.capacity and target_offset > self.keys.shape[2]:
            cur_len = self.keys.shape[2]
            alloc_len = min(self.capacity, ((target_offset + self.step - 1) // self.step) * self.step)
            add_len = alloc_len - cur_len
            if add_len > 0:
                self.keys = mx.concatenate(
                    [self.keys, mx.zeros((B, n_kv_heads, add_len, k_dim), dtype=k_dtype)],
                    axis=2,
                )
                self.values = mx.concatenate(
                    [self.values, mx.zeros((B, n_kv_heads, add_len, v_dim), dtype=v_dtype)],
                    axis=2,
                )

    def update_and_fetch(
        self, keys: mx.array, values: mx.array
    ) -> tuple[mx.array | None, mx.array | None]:
        B, n_kv_heads, S, k_dim = keys.shape
        v_dim = values.shape[3]
        prev = self.offset

        if S == 1:
            self._ensure_capacity(B, n_kv_heads, prev + 1, k_dim, v_dim, keys.dtype, values.dtype)
            self.keys = _write_ring_4d(self.keys, keys, prev, self.keep, self._ring_cap, self.capacity)
            self.values = _write_ring_4d(
                self.values, values, prev, self.keep, self._ring_cap, self.capacity
            )
            self.offset = prev + 1
            self._max_written = max(self._max_written, self.offset)
            self._idx = self._slot_for_pos(self.offset)
            return self.keys_and_values()

        # Multi-token (S > 1): prefill or speculative verification
        if prev == 0:
            self._ensure_capacity(B, n_kv_heads, S, k_dim, v_dim, keys.dtype, values.dtype)
            self.keys = _write_ring_4d(self.keys, keys, 0, self.keep, self._ring_cap, self.capacity)
            self.values = _write_ring_4d(
                self.values, values, 0, self.keep, self._ring_cap, self.capacity
            )
            self.offset = S
            self._max_written = max(self._max_written, self.offset)
            self._idx = self._slot_for_pos(self.offset)
            return keys, values

        if prev + S <= self.max_size and self._max_written <= self.capacity:
            self._ensure_capacity(B, n_kv_heads, prev + S, k_dim, v_dim, keys.dtype, values.dtype)
            self.keys = _write_ring_4d(self.keys, keys, prev, self.keep, self._ring_cap, self.capacity)
            self.values = _write_ring_4d(
                self.values, values, prev, self.keep, self._ring_cap, self.capacity
            )
            self.offset = prev + S
            self._max_written = max(self._max_written, self.offset)
            self._idx = self._slot_for_pos(self.offset)
            return self.keys[:, :, : self.offset, :], self.values[:, :, : self.offset, :]

        # Read the min(prev, max_size - 1) historical tokens BEFORE mutating the ring
        # (critical when S > max_spec_tokens during chunked prefill!)
        hist_len = min(prev, self.max_size - 1)
        hist_k = _read_ring_4d(self.keys, prev, hist_len, self.keep, self._ring_cap, self.capacity)
        hist_v = _read_ring_4d(self.values, prev, hist_len, self.keep, self._ring_cap, self.capacity)
        out_k = mx.concatenate([hist_k, keys], axis=2)
        out_v = mx.concatenate([hist_v, values], axis=2)

        self._ensure_capacity(B, n_kv_heads, prev + S, k_dim, v_dim, keys.dtype, values.dtype)
        self.keys = _write_ring_4d(self.keys, keys, prev, self.keep, self._ring_cap, self.capacity)
        self.values = _write_ring_4d(
            self.values, values, prev, self.keep, self._ring_cap, self.capacity
        )
        self.offset = prev + S
        self._max_written = max(self._max_written, self.offset)
        self._idx = self._slot_for_pos(self.offset)
        return out_k, out_v

    def keys_and_values(self) -> tuple[mx.array, mx.array]:
        if self.keys is None or self.values is None:
            raise RuntimeError("RollbackRotatingKVCache is empty.")
        return (
            _read_ring_4d(
                self.keys, self.offset, self.max_size, self.keep, self._ring_cap, self.capacity
            ),
            _read_ring_4d(
                self.values, self.offset, self.max_size, self.keep, self._ring_cap, self.capacity
            ),
        )

    def size(self) -> int:
        return min(self.offset, self.max_size)

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        n = max(0, min(self.offset, int(n)))
        self.offset -= n
        self._idx = self._slot_for_pos(self.offset)
        return n

    def make_mask(
        self,
        N: int,
        window_size: int | None = None,
        return_array: bool = False,
    ) -> Any:
        if N == 1:
            if (
                window_size is None
                or window_size >= self.max_size
                or self.offset + 1 <= window_size
            ):
                return None
            k_len = min(self.offset + 1, self.max_size)
            return mx.arange(k_len) >= (k_len - window_size)

        eff_window = window_size if window_size is not None else self.max_size
        hist_len = min(self.offset, self.max_size - 1)
        if hist_len + N > eff_window or return_array:
            return create_causal_mask(N, offset=hist_len, window_size=eff_window)
        return "causal"

    def clone_shallow(self) -> RollbackRotatingKVCache:
        clone = RollbackRotatingKVCache(
            max_size=self.max_size,
            keep=self.keep,
            max_spec_tokens=self.max_spec_tokens,
            step=self.step,
        )
        clone.offset = self.offset
        clone._idx = self._idx
        clone._max_written = self._max_written
        if self.keys is not None:
            clone.keys = self.keys[:]
            clone.values = self.values[:]
        return clone

    def to_quantized(self, group_size: int = 64, bits: int = 4) -> QuantizedRollbackKVCache:
        qcache = QuantizedRollbackKVCache(
            bits=bits,
            group_size=group_size,
            max_size=self.max_size,
            keep=self.keep,
            max_spec_tokens=self.max_spec_tokens,
            step=self.step,
        )
        qcache.offset = self.offset
        qcache._idx = self._idx
        qcache._max_written = self._max_written
        if self.keys is not None and self.values is not None:
            qcache.keys = mx.quantize(self.keys, group_size=group_size, bits=bits)
            qcache.values = mx.quantize(self.values, group_size=group_size, bits=bits)
        return qcache

    def empty(self) -> bool:
        return self.keys is None

    @property
    def nbytes(self) -> int:
        if self.keys is None or self.values is None:
            return 0
        return self.keys.nbytes + self.values.nbytes

    @property
    def state(self) -> tuple[Any, ...]:
        return (
            self.keys,
            self.values,
            self.offset,
            self.keep,
            self.max_size,
            self.max_spec_tokens,
            self._idx,
            self._max_written,
        )

    @state.setter
    def state(self, v: tuple[Any, ...]) -> None:
        (
            self.keys,
            self.values,
            self.offset,
            self.keep,
            self.max_size,
            self.max_spec_tokens,
            self._idx,
            self._max_written,
        ) = v
        self.capacity = self.max_size + self.max_spec_tokens
        self._ring_cap = (self.max_size - self.keep) + self.max_spec_tokens
        if not hasattr(self, "step"):
            self.step = type(self).step

    @classmethod
    def from_state(cls, state: tuple[Any, ...]) -> RollbackRotatingKVCache:
        obj = cls.__new__(cls)
        obj.step = cls.step
        obj.state = state
        return obj


class QuantizedRollbackKVCache:
    """Quantized KV cache supporting BOTH full-attention and sliding-window with O(1) rollback.

    Directly compatible with `mlx_lm.models.base.scaled_dot_product_attention`
    (exposes `.bits`, `.group_size`, and returns `(q_keys_tuple, q_values_tuple)`).
    """

    step = 256

    def __init__(
        self,
        bits: int = 4,
        group_size: int = 64,
        max_size: int | None = None,
        keep: int = 0,
        max_spec_tokens: int = 32,
        step: int = 256,
    ):
        if max_size is not None:
            if max_size <= 0:
                raise ValueError(f"max_size must be positive, got {max_size}.")
            if not (0 <= keep < max_size):
                raise ValueError(f"keep ({keep}) must satisfy 0 <= keep < max_size ({max_size}).")
            if max_spec_tokens < 0:
                raise ValueError(f"max_spec_tokens must be >= 0, got {max_spec_tokens}.")

        self.bits: int = bits
        self.group_size: int = group_size
        self.max_size: int | None = max_size
        self.keep: int = keep
        self.max_spec_tokens: int = max_spec_tokens
        self.capacity: int | None = (max_size + max_spec_tokens) if max_size is not None else None
        self._ring_cap: int | None = (
            ((max_size - keep) + max_spec_tokens) if max_size is not None else None
        )
        self.step: int = step

        self.keys: tuple[mx.array, mx.array, mx.array] | None = None
        self.values: tuple[mx.array, mx.array, mx.array] | None = None
        self.offset: int = 0
        self._idx: int = 0
        self._max_written: int = 0

    def _slot_for_pos(self, pos: int) -> int:
        if self.max_size is None:
            return pos
        if pos < self.keep:
            return pos
        return self.keep + ((pos - self.keep) % self._ring_cap)

    def _alloc_quant_like(
        self, q_sample: tuple[mx.array, mx.array, mx.array], seq_len: int
    ) -> tuple[mx.array, mx.array, mx.array]:
        return tuple(
            mx.zeros((x.shape[0], x.shape[1], seq_len, x.shape[3]), dtype=x.dtype)
            for x in q_sample
        )

    def _ensure_capacity(
        self,
        q_k: tuple[mx.array, mx.array, mx.array],
        q_v: tuple[mx.array, mx.array, mx.array],
        target_offset: int,
        prev: int,
    ) -> None:
        if self.max_size is None:
            if self.keys is None or target_offset > self.keys[0].shape[2]:
                S = target_offset - prev
                n_steps = (self.step + S - 1) // self.step
                add_len = n_steps * self.step
                if self.keys is None:
                    self.keys = self._alloc_quant_like(q_k, add_len)
                    self.values = self._alloc_quant_like(q_v, add_len)
                else:
                    def _grow(x: mx.array) -> mx.array:
                        base = x[:, :, :prev, :] if prev != x.shape[2] else x
                        pad = mx.zeros((x.shape[0], x.shape[1], add_len, x.shape[3]), dtype=x.dtype)
                        return mx.concatenate([base, pad], axis=2)

                    self.keys = tuple(_grow(x) for x in self.keys)
                    self.values = tuple(_grow(x) for x in self.values)
        else:
            cap = self.capacity
            if self.keys is None:
                want = max(self.keep, target_offset)
                alloc_len = min(cap, ((want + self.step - 1) // self.step) * self.step)
                self.keys = self._alloc_quant_like(q_k, alloc_len)
                self.values = self._alloc_quant_like(q_v, alloc_len)
            elif self.keys[0].shape[2] < cap and target_offset > self.keys[0].shape[2]:
                cur_len = self.keys[0].shape[2]
                alloc_len = min(cap, ((target_offset + self.step - 1) // self.step) * self.step)
                add_len = alloc_len - cur_len
                if add_len > 0:
                    def _pad(x: mx.array) -> mx.array:
                        pad = mx.zeros((x.shape[0], x.shape[1], add_len, x.shape[3]), dtype=x.dtype)
                        return mx.concatenate([x, pad], axis=2)

                    self.keys = tuple(_pad(x) for x in self.keys)
                    self.values = tuple(_pad(x) for x in self.values)

    def _write_qtuple(
        self,
        bufs: tuple[mx.array, mx.array, mx.array],
        srcs: tuple[mx.array, mx.array, mx.array],
        start_pos: int,
    ) -> tuple[mx.array, mx.array, mx.array]:
        if self.max_size is None:
            S = srcs[0].shape[2]
            out = []
            for b, s in zip(bufs, srcs):
                b[:, :, start_pos : start_pos + S, :] = s
                out.append(b)
            return tuple(out)
        return tuple(
            _write_ring_4d(b, s, start_pos, self.keep, self._ring_cap, self.capacity)
            for b, s in zip(bufs, srcs)
        )

    def _read_qtuple(
        self,
        bufs: tuple[mx.array, mx.array, mx.array],
        end_offset: int,
        max_len: int,
    ) -> tuple[mx.array, mx.array, mx.array]:
        if self.max_size is None:
            if end_offset == bufs[0].shape[2]:
                return bufs
            return tuple(x[:, :, :end_offset, :] for x in bufs)
        return tuple(
            _read_ring_4d(x, end_offset, max_len, self.keep, self._ring_cap, self.capacity)
            for x in bufs
        )

    def update_and_fetch(
        self, keys: mx.array, values: mx.array
    ) -> tuple[tuple[mx.array, mx.array, mx.array], tuple[mx.array, mx.array, mx.array]]:
        S = keys.shape[2]
        prev = self.offset
        q_k = mx.quantize(keys, group_size=self.group_size, bits=self.bits)
        q_v = mx.quantize(values, group_size=self.group_size, bits=self.bits)

        if self.max_size is None:
            self._ensure_capacity(q_k, q_v, prev + S, prev)
            self.keys = self._write_qtuple(self.keys, q_k, prev)
            self.values = self._write_qtuple(self.values, q_v, prev)
            self.offset = prev + S
            self._max_written = max(self._max_written, self.offset)
            self._idx = self.offset
            return self.keys_and_values()

        if S == 1:
            self._ensure_capacity(q_k, q_v, prev + 1, prev)
            self.keys = self._write_qtuple(self.keys, q_k, prev)
            self.values = self._write_qtuple(self.values, q_v, prev)
            self.offset = prev + 1
            self._max_written = max(self._max_written, self.offset)
            self._idx = self._slot_for_pos(self.offset)
            return self.keys_and_values()

        if prev == 0:
            self._ensure_capacity(q_k, q_v, S, 0)
            self.keys = self._write_qtuple(self.keys, q_k, 0)
            self.values = self._write_qtuple(self.values, q_v, 0)
            self.offset = S
            self._max_written = max(self._max_written, self.offset)
            self._idx = self._slot_for_pos(self.offset)
            return q_k, q_v

        if prev + S <= self.max_size and self._max_written <= self.capacity:
            self._ensure_capacity(q_k, q_v, prev + S, prev)
            self.keys = self._write_qtuple(self.keys, q_k, prev)
            self.values = self._write_qtuple(self.values, q_v, prev)
            self.offset = prev + S
            self._max_written = max(self._max_written, self.offset)
            self._idx = self._slot_for_pos(self.offset)
            return self.keys_and_values()

        hist_len = min(prev, self.max_size - 1)
        hist_k = self._read_qtuple(self.keys, prev, hist_len)
        hist_v = self._read_qtuple(self.values, prev, hist_len)
        out_k = tuple(mx.concatenate([h, n], axis=2) for h, n in zip(hist_k, q_k))
        out_v = tuple(mx.concatenate([h, n], axis=2) for h, n in zip(hist_v, q_v))

        self._ensure_capacity(q_k, q_v, prev + S, prev)
        self.keys = self._write_qtuple(self.keys, q_k, prev)
        self.values = self._write_qtuple(self.values, q_v, prev)
        self.offset = prev + S
        self._max_written = max(self._max_written, self.offset)
        self._idx = self._slot_for_pos(self.offset)
        return out_k, out_v

    def keys_and_values(
        self,
    ) -> tuple[tuple[mx.array, mx.array, mx.array], tuple[mx.array, mx.array, mx.array]]:
        if self.keys is None or self.values is None:
            raise RuntimeError("QuantizedRollbackKVCache is empty.")
        max_len = self.offset if self.max_size is None else self.max_size
        return (
            self._read_qtuple(self.keys, self.offset, max_len),
            self._read_qtuple(self.values, self.offset, max_len),
        )

    def size(self) -> int:
        if self.max_size is None:
            return self.offset
        return min(self.offset, self.max_size)

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        n = max(0, min(self.offset, int(n)))
        self.offset -= n
        self._idx = self._slot_for_pos(self.offset)
        return n

    def make_mask(
        self,
        N: int,
        window_size: int | None = None,
        return_array: bool = False,
    ) -> Any:
        if self.max_size is None:
            return create_attention_mask(
                N, offset=self.offset, return_array=return_array, window_size=window_size
            )
        if N == 1:
            if (
                window_size is None
                or window_size >= self.max_size
                or self.offset + 1 <= window_size
            ):
                return None
            k_len = min(self.offset + 1, self.max_size)
            return mx.arange(k_len) >= (k_len - window_size)

        eff_window = window_size if window_size is not None else self.max_size
        hist_len = min(self.offset, self.max_size - 1)
        if hist_len + N > eff_window or return_array:
            return create_causal_mask(N, offset=hist_len, window_size=eff_window)
        return "causal"

    def clone_shallow(self) -> QuantizedRollbackKVCache:
        clone = QuantizedRollbackKVCache(
            bits=self.bits,
            group_size=self.group_size,
            max_size=self.max_size,
            keep=self.keep,
            max_spec_tokens=self.max_spec_tokens,
            step=self.step,
        )
        clone.offset = self.offset
        clone._idx = self._idx
        clone._max_written = self._max_written
        if self.keys is not None:
            clone.keys = tree_map(lambda x: x[:], self.keys)
            clone.values = tree_map(lambda x: x[:], self.values)
        return clone

    def empty(self) -> bool:
        return self.keys is None

    @property
    def nbytes(self) -> int:
        if self.keys is None or self.values is None:
            return 0
        return tree_reduce(lambda a, x: a + x.nbytes, (self.keys, self.values), 0)

    @property
    def state(self) -> tuple[Any, ...]:
        return (
            self.keys,
            self.values,
            self.offset,
            self.group_size,
            self.bits,
            self.max_size,
            self.keep,
            self.max_spec_tokens,
            self._idx,
            self._max_written,
        )

    @state.setter
    def state(self, v: tuple[Any, ...]) -> None:
        (
            self.keys,
            self.values,
            self.offset,
            self.group_size,
            self.bits,
            self.max_size,
            self.keep,
            self.max_spec_tokens,
            self._idx,
            self._max_written,
        ) = v
        self.capacity = (self.max_size + self.max_spec_tokens) if self.max_size is not None else None
        self._ring_cap = (
            ((self.max_size - self.keep) + self.max_spec_tokens) if self.max_size is not None else None
        )
        if not hasattr(self, "step"):
            self.step = type(self).step

    @classmethod
    def from_state(cls, state: tuple[Any, ...]) -> QuantizedRollbackKVCache:
        obj = cls.__new__(cls)
        obj.step = cls.step
        obj.state = state
        return obj


class KIVIRollbackKVCache:
    """Lossless KIVI asymmetric KV cache (per-channel K, per-token V) with O(1) rollback.

    Implements KIVI (Liu et al., ICML 2024) natively on Apple Silicon MLX:
    - **Keys (`K`)**: Asymmetric per-channel quantization along the sequence/group axis
      (`group_size=64`, default) — neutralizes RoPE channel outliers (`3.56x` at Q4, `6.40x` at Q2).
    - **Values (`V`)**: Asymmetric per-token quantization along `head_dim`.
    - **FP16 Protection**: Preserves BOS attention sinks (`n_sinks=4`) + recent residual buffer
      (`residual_window=64`) in full FP16/BF16, flushing complete `group_size`-token blocks.
    - **Left-Pad-Aware Batching**: `set_attention_mask(attention_mask)` tracks per-sequence
      leading `<pad>` lengths so BOS sinks protect `[pad_len[b] : pad_len[b] + n_sinks]`,
      per-channel K ranges exclude `<pad>` tokens, and RoPE offsets align per sequence.
    - **O(1) Speculative Rollback**: `is_trimmable() == True`; `trim(n)` trims the FP16
      residual tail in O(1) and rolls back quantized K/V blocks losslessly across block boundaries.

    Note: Exposes `kv_bits` / `kv_group_size` (intentionally NOT `.bits`) so unmodified
    `mlx_lm` models run out-of-the-box with Metal FlashAttention (`mx.fast.scaled_dot_product_attention`)
    while resident KV memory across all layers remains compressed at `3.56x` (Q4) / `6.40x` (Q2)!
    """

    step = 256

    def __init__(
        self,
        bits: int = 4,
        group_size: int = 64,
        residual_window: int = 64,
        n_sinks: int = 4,
        max_size: int | None = None,
        keep: int = 0,
        max_spec_tokens: int = 32,
        step: int = 256,
    ):
        if bits not in (2, 3, 4, 8):
            raise ValueError(f"KIVIRollbackKVCache requires bits in (2, 3, 4, 8), got {bits}.")
        if group_size not in (32, 64, 128):
            raise ValueError(
                f"KIVIRollbackKVCache requires group_size in (32, 64, 128), got {group_size}."
            )
        if residual_window < 0:
            raise ValueError(f"residual_window must be >= 0, got {residual_window}.")
        if n_sinks < 0:
            raise ValueError(f"n_sinks must be >= 0, got {n_sinks}.")
        if max_size is not None:
            if max_size <= 0:
                raise ValueError(f"max_size must be positive, got {max_size}.")
            if not (0 <= keep < max_size):
                raise ValueError(
                    f"keep ({keep}) must satisfy 0 <= keep < max_size ({max_size})."
                )
            if max_spec_tokens < 0:
                raise ValueError(f"max_spec_tokens must be >= 0, got {max_spec_tokens}.")

        self.kv_bits: int = int(bits)
        self.kv_group_size: int = int(group_size)
        self.residual_window: int = int(residual_window)
        self.n_sinks: int = max(int(n_sinks), int(keep)) if max_size is not None else int(n_sinks)
        if max_size is not None:
            self.n_sinks = min(self.n_sinks, max(0, max_size - 1))
        self.max_size: int | None = max_size
        self.keep: int = int(keep)
        self.max_spec_tokens: int = int(max_spec_tokens)
        self.step: int = int(step)

        self._seq_len: int = 0
        self.offset: int | mx.array = 0
        self._prompt_pad_lens: list[int] | None = None
        self._left_padding: mx.array | None = None

        self._dtype: mx.Dtype | None = None
        self._batch_size: int | None = None
        self._n_kv_heads: int | None = None
        self._k_dim: int | None = None
        self._v_dim: int | None = None
        self._v_group_size: int | None = None

        # FP16 BOS sinks
        self._sink_k: mx.array | None = None
        self._sink_v: mx.array | None = None
        self._sink_len: int = 0

        # Left-pad-aware per-sequence FP16 BOS sinks: (B, H_kv, n_sinks, D)
        self._padded_sink_k: mx.array | None = None
        self._padded_sink_v: mx.array | None = None

        # Quantized per-channel K blocks: (k_w, k_scales, k_biases) with axis 2 = block index M
        # Quantized per-token V tokens:   (v_w, v_scales, v_biases) with axis 2 = M * group_size
        self._qk: tuple[mx.array, mx.array, mx.array] | None = None
        self._qv: tuple[mx.array, mx.array, mx.array] | None = None
        self._q_base_pos: int = 0
        self._n_blocks: int = 0

        # FP16 residual + speculative shadow guard covering [_res_start .. _seq_len)
        self._res_buf_k: mx.array | None = None
        self._res_buf_v: mx.array | None = None
        self._res_start: int = 0

        # Fused Metal 4 zero-materialization dispatch protocol (activated by compressed_kv_sdpa_dispatch)
        self._fused_dispatch: bool = False
        self._last_fetch_len: int | None = None
        self._last_fetch_seq: int = -1

    @property
    def _has_left_pad(self) -> bool:
        return bool(self._prompt_pad_lens and any(p > 0 for p in self._prompt_pad_lens))

    def set_attention_mask(self, attention_mask: Any | None) -> None:
        """Configure per-sequence leading `<pad>` lengths for left-padded batched serving."""
        pad_lens = parse_left_pad_lengths(attention_mask)
        if pad_lens is None or not any(p > 0 for p in pad_lens):
            self._prompt_pad_lens = None
            self._left_padding = None
            self.offset = self._seq_len
        else:
            self._prompt_pad_lens = pad_lens
            self._left_padding = mx.array(pad_lens, dtype=mx.int32)
            self.offset = mx.array([-p + self._seq_len for p in pad_lens], dtype=mx.int32)

    def _init_if_needed(self, keys: mx.array, values: mx.array) -> None:
        if self._k_dim is not None:
            return
        B, H, _, D_k = keys.shape
        D_v = values.shape[3]
        self._dtype = keys.dtype
        self._batch_size = B
        self._n_kv_heads = H
        self._k_dim = D_k
        self._v_dim = D_v
        # Choose largest valid MLX group_size <= kv_group_size dividing D_v for per-token V
        v_gs = 32
        for cand in (128, 64, 32):
            if cand <= self.kv_group_size and D_v % cand == 0:
                v_gs = cand
                break
        if D_v % v_gs != 0:
            raise ValueError(
                f"KIVIRollbackKVCache requires v_head_dim ({D_v}) divisible by 32/64/128."
            )
        self._v_group_size = v_gs

    def _quantize_blocks(
        self, fk: mx.array, fv: mx.array, chunk_start: int
    ) -> tuple[tuple[mx.array, mx.array, mx.array], tuple[mx.array, mx.array, mx.array]]:
        """Quantize `M` complete `group_size`-token blocks: per-channel K + per-token V."""
        B, H, L, D_k = fk.shape
        g = self.kv_group_size
        M = L // g
        k_blocks = fk.reshape(B, H, M, g, D_k)

        # Mask out leading `<pad>` & BOS sink tokens before per-channel K min/max computation
        if self._has_left_pad and self._prompt_pad_lens is not None:
            k_blk_list = [k_blocks[bi : bi + 1] for bi in range(B)]
            changed = False
            for bi, plen in enumerate(self._prompt_pad_lens):
                real_start = plen + self.n_sinks
                if chunk_start >= real_start:
                    continue
                row_blocks = [k_blk_list[bi][:, :, m : m + 1, :, :] for m in range(M)]
                for m in range(M):
                    b_start = chunk_start + m * g
                    b_end = b_start + g
                    if b_start < real_start < b_end:
                        local_lo = real_start - b_start
                        real_part = row_blocks[m][:, :, :, local_lo:, :]
                        fill_val = mx.mean(real_part.astype(mx.float32), axis=3, keepdims=True).astype(
                            fk.dtype
                        )
                        pad_fill = mx.broadcast_to(fill_val, (1, H, 1, local_lo, D_k))
                        row_blocks[m] = mx.concatenate([pad_fill, real_part], axis=3)
                        changed = True
                k_blk_list[bi] = mx.concatenate(row_blocks, axis=2)
            if changed:
                k_blocks = mx.concatenate(k_blk_list, axis=0)

        # Per-channel K: transpose to (B, H, M, D_k, g) so mx.quantize quantizes along sequence g!
        k_t = k_blocks.transpose(0, 1, 2, 4, 3)
        q_k = mx.quantize(k_t, group_size=g, bits=self.kv_bits)

        # Per-token V: quantize directly along head_dim (axis -1)
        q_v = mx.quantize(fv, group_size=self._v_group_size, bits=self.kv_bits)
        return q_k, q_v

    def _append_q_blocks(
        self,
        q_k: tuple[mx.array, mx.array, mx.array],
        q_v: tuple[mx.array, mx.array, mx.array],
    ) -> None:
        add_m = q_k[0].shape[2]
        if add_m == 0:
            return
        g = self.kv_group_size
        cur_m = self._n_blocks
        need_m = cur_m + add_m
        cur_t = cur_m * g
        need_t = need_m * g

        if self._qk is None or need_m > self._qk[0].shape[2]:
            blk_step = max(4, self.step // g)
            n_steps = (blk_step + add_m - 1) // blk_step
            alloc_m = n_steps * blk_step
            alloc_t = alloc_m * g
            if self._qk is None:
                self._qk = tuple(
                    mx.zeros((x.shape[0], x.shape[1], alloc_m, x.shape[3], x.shape[4]), dtype=x.dtype)
                    for x in q_k
                )
                self._qv = tuple(
                    mx.zeros((x.shape[0], x.shape[1], alloc_t, x.shape[3]), dtype=x.dtype)
                    for x in q_v
                )
            else:
                def _grow_k(x: mx.array) -> mx.array:
                    base = x[:, :, :cur_m, :, :] if cur_m != x.shape[2] else x
                    pad = mx.zeros(
                        (x.shape[0], x.shape[1], alloc_m, x.shape[3], x.shape[4]), dtype=x.dtype
                    )
                    return mx.concatenate([base, pad], axis=2)

                def _grow_v(x: mx.array) -> mx.array:
                    base = x[:, :, :cur_t, :] if cur_t != x.shape[2] else x
                    pad = mx.zeros((x.shape[0], x.shape[1], alloc_t, x.shape[3]), dtype=x.dtype)
                    return mx.concatenate([base, pad], axis=2)

                self._qk = tuple(_grow_k(x) for x in self._qk)
                self._qv = tuple(_grow_v(x) for x in self._qv)

        for dst, src in zip(self._qk, q_k):
            dst[:, :, cur_m:need_m, :, :] = src
        for dst, src in zip(self._qv, q_v):
            dst[:, :, cur_t:need_t, :] = src
        self._n_blocks = need_m

    def _dequant_blocks(
        self, blk_start: int, blk_end: int
    ) -> tuple[mx.array, mx.array]:
        assert self._qk is not None and self._qv is not None
        g = self.kv_group_size
        M_sub = blk_end - blk_start
        kw = self._qk[0][:, :, blk_start:blk_end, :, :]
        ks = self._qk[1][:, :, blk_start:blk_end, :, :]
        kb = self._qk[2][:, :, blk_start:blk_end, :, :]
        k_t_deq = mx.dequantize(kw, ks, kb, group_size=g, bits=self.kv_bits)
        B, H, _, D_k, _ = k_t_deq.shape
        k_deq = k_t_deq.transpose(0, 1, 2, 4, 3).reshape(B, H, M_sub * g, D_k)

        t_lo = blk_start * g
        t_hi = blk_end * g
        vw = self._qv[0][:, :, t_lo:t_hi, :]
        vs = self._qv[1][:, :, t_lo:t_hi, :]
        vb = self._qv[2][:, :, t_lo:t_hi, :]
        v_deq = mx.dequantize(vw, vs, vb, group_size=self._v_group_size, bits=self.kv_bits)

        if k_deq.dtype != self._dtype:
            k_deq = k_deq.astype(self._dtype)
        if v_deq.dtype != self._dtype:
            v_deq = v_deq.astype(self._dtype)

        # Restore per-sequence FP16 BOS sinks at [pad_len[b] : pad_len[b] + n_sinks] when left-padded
        if (
            self._has_left_pad
            and self.n_sinks > 0
            and self._padded_sink_k is not None
            and self._padded_sink_v is not None
            and self._prompt_pad_lens is not None
        ):
            abs_start = self._q_base_pos + t_lo
            abs_end = self._q_base_pos + t_hi
            for bi, plen in enumerate(self._prompt_pad_lens):
                s_lo = max(abs_start, plen)
                s_hi = min(abs_end, plen + self.n_sinks)
                if s_hi > s_lo:
                    k_deq[bi, :, s_lo - abs_start : s_hi - abs_start, :] = self._padded_sink_k[
                        bi, :, s_lo - plen : s_hi - plen, :
                    ]
                    v_deq[bi, :, s_lo - abs_start : s_hi - abs_start, :] = self._padded_sink_v[
                        bi, :, s_lo - plen : s_hi - plen, :
                    ]

        return k_deq, v_deq

    def update_and_fetch(
        self, keys: mx.array, values: mx.array
    ) -> tuple[mx.array | None, mx.array | None]:
        """Compress flushed blocks via KIVI (per-channel K, per-token V) and return active KV."""
        self._init_if_needed(keys, values)
        B, H, S, _ = keys.shape
        g = self.kv_group_size
        prev = self._seq_len
        new_seq_len = prev + S
        self._seq_len = new_seq_len
        self.offset = self.offset + S

        if not self._has_left_pad:
            rem_k, rem_v = keys, values
            rem_start = prev
            if self.n_sinks > 0 and self._sink_len < self.n_sinks:
                take = min(S, self.n_sinks - self._sink_len)
                sk = keys[:, :, :take, :]
                sv = values[:, :, :take, :]
                if self._sink_k is None:
                    self._sink_k, self._sink_v = sk, sv
                else:
                    self._sink_k = mx.concatenate([self._sink_k, sk], axis=2)
                    self._sink_v = mx.concatenate([self._sink_v, sv], axis=2)
                self._sink_len += take
                rem_k = keys[:, :, take:, :]
                rem_v = values[:, :, take:, :]
                rem_start = prev + take

            if rem_k.shape[2] > 0:
                if self._res_buf_k is None or self._res_buf_k.shape[2] == 0:
                    self._res_buf_k, self._res_buf_v = rem_k, rem_v
                    self._res_start = rem_start
                else:
                    self._res_buf_k = mx.concatenate([self._res_buf_k, rem_k], axis=2)
                    self._res_buf_v = mx.concatenate([self._res_buf_v, rem_v], axis=2)

            if self._n_blocks == 0:
                self._q_base_pos = self._sink_len
            base_min = self._sink_len
        else:
            assert self._prompt_pad_lens is not None
            if len(self._prompt_pad_lens) != B:
                raise ValueError(
                    f"attention_mask batch size ({len(self._prompt_pad_lens)}) != keys batch size ({B})."
                )
            if self.n_sinks > 0:
                if self._padded_sink_k is None:
                    self._padded_sink_k = mx.zeros((B, H, self.n_sinks, self._k_dim), dtype=keys.dtype)
                    self._padded_sink_v = mx.zeros((B, H, self.n_sinks, self._v_dim), dtype=values.dtype)
                for bi, plen in enumerate(self._prompt_pad_lens):
                    s_lo = max(prev, plen)
                    s_hi = min(new_seq_len, plen + self.n_sinks)
                    if s_hi > s_lo:
                        self._padded_sink_k[bi, :, s_lo - plen : s_hi - plen, :] = keys[
                            bi, :, s_lo - prev : s_hi - prev, :
                        ]
                        self._padded_sink_v[bi, :, s_lo - plen : s_hi - plen, :] = values[
                            bi, :, s_lo - prev : s_hi - prev, :
                        ]

            if self._res_buf_k is None or self._res_buf_k.shape[2] == 0:
                self._res_buf_k, self._res_buf_v = keys, values
                self._res_start = prev
            else:
                self._res_buf_k = mx.concatenate([self._res_buf_k, keys], axis=2)
                self._res_buf_v = mx.concatenate([self._res_buf_v, values], axis=2)

            if self._n_blocks == 0:
                self._q_base_pos = 0
            base_min = 0

        # Flush complete `group_size`-token blocks while preserving >= residual_window FP16 tokens
        cur_q_end = self._q_base_pos + self._n_blocks * g
        avail = max(0, (new_seq_len - self.residual_window) - cur_q_end)
        flush_blocks = avail // g
        if flush_blocks > 0 and self._res_buf_k is not None:
            flush_tokens = flush_blocks * g
            lo_idx = cur_q_end - self._res_start
            hi_idx = lo_idx + flush_tokens
            fk = self._res_buf_k[:, :, lo_idx:hi_idx, :]
            fv = self._res_buf_v[:, :, lo_idx:hi_idx, :]
            q_k, q_v = self._quantize_blocks(fk, fv, chunk_start=cur_q_end)
            self._append_q_blocks(q_k, q_v)
            cur_q_end = self._q_base_pos + self._n_blocks * g

        # Zero-overhead speculative shadow guard: retain a flushed FP16 block ONLY while within
        # `max_spec_tokens` of the block boundary during post-prefill decode/speculation!
        if self._res_buf_k is not None:
            if prev == 0 or self.max_spec_tokens == 0:
                keep_from = cur_q_end
            else:
                min_needed = max(base_min, new_seq_len - self.residual_window - self.max_spec_tokens)
                if min_needed >= cur_q_end:
                    keep_from = cur_q_end
                else:
                    snap_blks = max(0, (min_needed - self._q_base_pos) // g)
                    keep_from = max(base_min, self._q_base_pos + snap_blks * g)
            if keep_from > self._res_start:
                shift = keep_from - self._res_start
                if shift >= self._res_buf_k.shape[2]:
                    self._res_buf_k = None
                    self._res_buf_v = None
                    self._res_start = new_seq_len
                else:
                    self._res_buf_k = mx.contiguous(self._res_buf_k[:, :, shift:, :])
                    self._res_buf_v = mx.contiguous(self._res_buf_v[:, :, shift:, :])
                    self._res_start = keep_from

        fetch_len: int | None = None
        if self.max_size is not None:
            if S > 1 and prev == 0 and S > self.max_size:
                fetch_len = S
            elif S > 1 and prev + S > self.max_size:
                fetch_len = min(prev, self.max_size - 1) + S
            else:
                fetch_len = min(new_seq_len, self.max_size)
        self._last_fetch_len = fetch_len
        self._last_fetch_seq = self._seq_len

        if self._fused_dispatch:
            # Defer sliding eviction until after fused Metal attention reads fetch_len
            return None, None

        k_out, v_out = self._fetch_kv(fetch_len)

        # Bound physical memory for sliding-window layers AFTER multi-token fetch
        self._evict_sliding_if_needed()
        return k_out, v_out

    def _evict_sliding_if_needed(self) -> None:
        if self.max_size is None or self._qk is None or self._qv is None:
            return
        g = self.kv_group_size
        max_keep_blocks = (self.max_size + self.max_spec_tokens + g - 1) // g
        blk_step = max(4, self.step // g)
        if self._n_blocks > max_keep_blocks + blk_step:
            drop_m = self._n_blocks - max_keep_blocks
            drop_t = drop_m * g
            cur_t = self._n_blocks * g
            self._qk = tuple(
                mx.contiguous(x[:, :, drop_m : self._n_blocks, :, :]) for x in self._qk
            )
            self._qv = tuple(mx.contiguous(x[:, :, drop_t:cur_t, :]) for x in self._qv)
            self._q_base_pos += drop_t
            self._n_blocks -= drop_m

    def _live_segments(
        self, max_len: int | None = None
    ) -> tuple[
        tuple[mx.array, mx.array] | None,
        tuple[int, int, int, int, int] | None,
        tuple[int, int] | None,
    ]:
        """Partition active window into `(sink_kv, q_info, res_bounds)`.

        - `sink_kv`: unpadded FP16 BOS sinks `(sink_k, sink_v)` or `None`.
        - `q_info`: `(b_lo, b_hi, trim_front, n_bulk, q_lo_abs)` for packed KIVI blocks, or `None`.
        - `res_bounds`: `(r_lo, r_hi)` slice indices into `self._res_buf_k`/`self._res_buf_v`, or `None`.
        """
        if self._seq_len == 0:
            return None, None, None
        g = self.kv_group_size
        cur_q_end = self._q_base_pos + self._n_blocks * g

        if max_len is None or self._seq_len <= max_len:
            sink_kv = None
            if not self._has_left_pad and self._sink_k is not None and self._sink_len > 0:
                if self._sink_len == self._sink_k.shape[2]:
                    sink_kv = (self._sink_k, self._sink_v)
                else:
                    sink_kv = (
                        self._sink_k[:, :, : self._sink_len, :],
                        self._sink_v[:, :, : self._sink_len, :],
                    )
            q_info = (
                (0, self._n_blocks, 0, self._n_blocks * g, self._q_base_pos)
                if self._n_blocks > 0
                else None
            )
            res_bounds = None
            if self._res_buf_k is not None and cur_q_end < self._seq_len:
                res_bounds = (cur_q_end - self._res_start, self._seq_len - self._res_start)
            return sink_kv, q_info, res_bounds

        pin = min(self.keep, self._sink_len) if not self._has_left_pad else 0
        tail_len = max_len - pin
        tail_start = self._seq_len - tail_len

        sink_kv = None
        if not self._has_left_pad and self._sink_k is not None and self._sink_len > 0:
            s_tail_lo = max(pin, tail_start)
            if pin > 0 and s_tail_lo < self._sink_len:
                if s_tail_lo == pin:
                    if self._sink_len == self._sink_k.shape[2]:
                        sink_kv = (self._sink_k, self._sink_v)
                    else:
                        sink_kv = (
                            self._sink_k[:, :, : self._sink_len, :],
                            self._sink_v[:, :, : self._sink_len, :],
                        )
                else:
                    sink_kv = (
                        mx.concatenate(
                            [self._sink_k[:, :, :pin, :], self._sink_k[:, :, s_tail_lo : self._sink_len, :]],
                            axis=2,
                        ),
                        mx.concatenate(
                            [self._sink_v[:, :, :pin, :], self._sink_v[:, :, s_tail_lo : self._sink_len, :]],
                            axis=2,
                        ),
                    )
            elif pin > 0:
                sink_kv = (self._sink_k[:, :, :pin, :], self._sink_v[:, :, :pin, :])
            elif s_tail_lo < self._sink_len:
                sink_kv = (
                    self._sink_k[:, :, s_tail_lo : self._sink_len, :],
                    self._sink_v[:, :, s_tail_lo : self._sink_len, :],
                )

        q_info = None
        q_lo_abs = max(tail_start, self._q_base_pos)
        q_hi_abs = min(self._seq_len, cur_q_end)
        if q_hi_abs > q_lo_abs and self._n_blocks > 0:
            b_lo = (q_lo_abs - self._q_base_pos) // g
            b_hi = (q_hi_abs - self._q_base_pos + g - 1) // g
            trim_front = (q_lo_abs - self._q_base_pos) - b_lo * g
            n_bulk = q_hi_abs - q_lo_abs
            q_info = (b_lo, b_hi, trim_front, n_bulk, q_lo_abs)

        res_bounds = None
        r_lo_abs = max(tail_start, cur_q_end)
        if self._res_buf_k is not None and self._seq_len > r_lo_abs:
            res_bounds = (r_lo_abs - self._res_start, self._seq_len - self._res_start)

        return sink_kv, q_info, res_bounds

    def _fetch_kv(self, max_len: int | None = None) -> tuple[mx.array, mx.array]:
        if self._seq_len == 0:
            raise RuntimeError("KIVIRollbackKVCache is empty.")
        sink_kv, q_info, res_bounds = self._live_segments(max_len=max_len)

        k_parts: list[mx.array] = []
        v_parts: list[mx.array] = []
        if sink_kv is not None:
            k_parts.append(sink_kv[0])
            v_parts.append(sink_kv[1])
        if q_info is not None:
            b_lo, b_hi, trim_front, n_bulk, _ = q_info
            qk, qv = self._dequant_blocks(b_lo, b_hi)
            if trim_front == 0 and n_bulk == qk.shape[2]:
                k_parts.append(qk)
                v_parts.append(qv)
            else:
                trim_end = trim_front + n_bulk
                k_parts.append(qk[:, :, trim_front:trim_end, :])
                v_parts.append(qv[:, :, trim_front:trim_end, :])
        if res_bounds is not None and self._res_buf_k is not None and self._res_buf_v is not None:
            r_lo, r_hi = res_bounds
            k_parts.append(self._res_buf_k[:, :, r_lo:r_hi, :])
            v_parts.append(self._res_buf_v[:, :, r_lo:r_hi, :])

        if len(k_parts) == 1:
            return k_parts[0], v_parts[0]
        return mx.concatenate(k_parts, axis=2), mx.concatenate(v_parts, axis=2)

    def keys_and_values(self) -> tuple[mx.array, mx.array]:
        max_len = None if self.max_size is None else self.max_size
        return self._fetch_kv(max_len=max_len)

    def attention(
        self,
        q: mx.array,
        scale: float,
        mask: mx.array | str | None = None,
        keys: mx.array | None = None,
        values: mx.array | None = None,
        sinks: mx.array | None = None,
    ) -> mx.array:
        """Compute exact KIVI SDPA via fused Metal 4 Flash-Decoding when `keys is None`.

        When `_fused_dispatch` is active (`keys is None`), attends directly to packed
        per-channel K (`self._qk`), packed per-token V (`self._qv`), FP16 BOS sinks, and
        the FP16 residual window with ZERO full-KV FP16 materialization for decode (`L_q=1`)
        and speculative verification (`L_q <= 32`). For large prompt prefills (`L_q > 32`)
        where matrix-matrix FlashAttention dominates, falls back cleanly to dequantized SDPA.
        """
        if keys is not None and values is not None:
            return mx.fast.scaled_dot_product_attention(
                q, keys, values, scale=scale, mask=mask, sinks=sinks
            )

        fetch_len = (
            self._last_fetch_len
            if (self._last_fetch_seq == self._seq_len and self._last_fetch_len is not None)
            else (None if self.max_size is None else self.max_size)
        )
        sink_kv, q_info, res_bounds = self._live_segments(max_len=fetch_len)

        L_q = q.shape[2]
        use_fused = (
            q_info is not None
            and self._qk is not None
            and self._qv is not None
            and self._k_dim is not None
            and self._v_dim is not None
            and self._v_group_size is not None
            and L_q <= 32
            and can_use_metal_kivi_flash_decode(
                self.kv_bits,
                self.kv_group_size,
                self._v_group_size,
                self._k_dim,
                self._v_dim,
            )
        )

        if use_fused:
            assert q_info is not None and self._qk is not None and self._qv is not None
            assert self._v_group_size is not None
            b_lo, b_hi, trim_front, n_bulk, q_lo_abs = q_info

            sink_k_in = sink_kv[0] if sink_kv is not None else None
            sink_v_in = sink_kv[1] if sink_kv is not None else None
            padded_sink_info: mx.array | None = None

            if (
                self._has_left_pad
                and self.n_sinks > 0
                and self._padded_sink_k is not None
                and self._padded_sink_v is not None
                and self._prompt_pad_lens is not None
            ):
                q_hi_abs = q_lo_abs + n_bulk
                ps_rows: list[list[int]] = []
                any_overlap = False
                for plen in self._prompt_pad_lens:
                    s_lo = max(q_lo_abs, plen)
                    s_hi = min(q_hi_abs, plen + self.n_sinks)
                    if s_hi > s_lo:
                        any_overlap = True
                        ps_rows.append([s_lo - q_lo_abs, s_hi - q_lo_abs, s_lo - plen, 0])
                    else:
                        ps_rows.append([n_bulk, n_bulk, 0, 0])
                if any_overlap:
                    padded_sink_info = mx.array(ps_rows, dtype=mx.int32)
                    sink_k_in = self._padded_sink_k
                    sink_v_in = self._padded_sink_v

            r_lo, r_hi = res_bounds if res_bounds is not None else (0, 0)
            out = metal_kivi_flash_decode(
                q=q,
                kw=self._qk[0],
                ks=self._qk[1],
                kb=self._qk[2],
                vw=self._qv[0],
                vs=self._qv[1],
                vb=self._qv[2],
                scale=scale,
                bits=self.kv_bits,
                group_size=self.kv_group_size,
                v_group_size=self._v_group_size,
                b_lo=b_lo,
                b_hi=b_hi,
                trim_front=trim_front,
                n_bulk=n_bulk,
                sink_k=sink_k_in,
                sink_v=sink_v_in,
                res_k=self._res_buf_k,
                res_v=self._res_buf_v,
                r_lo=r_lo,
                r_hi=r_hi,
                mask=mask,
                padded_sink_info=padded_sink_info,
                sinks_logit=sinks,
            )
            self._evict_sliding_if_needed()
            return out

        k_mat, v_mat = self._fetch_kv(max_len=fetch_len)
        self._evict_sliding_if_needed()
        return mx.fast.scaled_dot_product_attention(
            q, k_mat, v_mat, scale=scale, mask=mask, sinks=sinks
        )

    def size(self) -> int:
        if self.max_size is None:
            return self._seq_len
        return min(self._seq_len, self.max_size)

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        """O(1) speculative rollback across FP16 residual and quantized KIVI blocks."""
        n = max(0, min(self._seq_len, int(n)))
        if n == 0:
            return 0
        g = self.kv_group_size
        new_seq_len = self._seq_len - n
        self._seq_len = new_seq_len
        self.offset = self.offset - n
        self._last_fetch_len = None
        self._last_fetch_seq = -1

        if new_seq_len == 0:
            self._sink_k = None
            self._sink_v = None
            self._sink_len = 0
            self._padded_sink_k = None
            self._padded_sink_v = None
            self._n_blocks = 0
            self._q_base_pos = 0
            self._res_buf_k = None
            self._res_buf_v = None
            self._res_start = 0
            return n

        if not self._has_left_pad and new_seq_len < self._sink_len:
            self._sink_len = new_seq_len
            if self._sink_k is not None:
                self._sink_k = self._sink_k[:, :, :new_seq_len, :]
                self._sink_v = self._sink_v[:, :, :new_seq_len, :]
            self._n_blocks = 0
            self._q_base_pos = new_seq_len
            self._res_buf_k = None
            self._res_buf_v = None
            self._res_start = new_seq_len
            return n

        target_blocks = max(0, (new_seq_len - self.residual_window - self._q_base_pos) // g)

        if self._res_buf_k is not None and new_seq_len > self._res_start:
            # Fast O(1) rollback within FP16 residual + shadow guard
            keep_buf = new_seq_len - self._res_start
            self._res_buf_k = self._res_buf_k[:, :, :keep_buf, :]
            self._res_buf_v = self._res_buf_v[:, :, :keep_buf, :]
            min_blocks_from_res = max(0, (self._res_start - self._q_base_pos) // g)
            self._n_blocks = max(min_blocks_from_res, min(self._n_blocks, target_blocks))
        else:
            # Deep rollback past FP16 residual boundary into quantized KIVI blocks
            keep_blocks = max(0, min(self._n_blocks, (new_seq_len - self._q_base_pos) // g))
            partial_len = (new_seq_len - self._q_base_pos) - keep_blocks * g
            if partial_len > 0 and keep_blocks < self._n_blocks and self._qk is not None:
                blk_k, blk_v = self._dequant_blocks(keep_blocks, keep_blocks + 1)
                self._res_buf_k = blk_k[:, :, :partial_len, :]
                self._res_buf_v = blk_v[:, :, :partial_len, :]
                self._res_start = self._q_base_pos + keep_blocks * g
            else:
                self._res_buf_k = None
                self._res_buf_v = None
                self._res_start = new_seq_len
            self._n_blocks = keep_blocks

        return n

    def make_mask(
        self,
        N: int,
        window_size: int | None = None,
        return_array: bool = False,
    ) -> Any:
        if self._left_padding is not None:
            eff_window = window_size if window_size is not None else self.max_size
            hist_len = (
                self._seq_len
                if self.max_size is None
                else min(self._seq_len, self.max_size - 1)
            )
            window_start = max(0, self._seq_len - hist_len)
            eff_left_pad = (
                mx.maximum(self._left_padding - window_start, 0)
                if window_start > 0
                else self._left_padding
            )
            return create_causal_mask(
                N, offset=hist_len, window_size=eff_window, left_padding=eff_left_pad
            )
        if self.max_size is None:
            return create_attention_mask(
                N, offset=self._seq_len, return_array=return_array, window_size=window_size
            )
        if N == 1:
            if (
                window_size is None
                or window_size >= self.max_size
                or self._seq_len + 1 <= window_size
            ):
                return None
            k_len = min(self._seq_len + 1, self.max_size)
            return mx.arange(k_len) >= (k_len - window_size)

        eff_window = window_size if window_size is not None else self.max_size
        hist_len = min(self._seq_len, self.max_size - 1)
        if hist_len + N > eff_window or return_array:
            return create_causal_mask(N, offset=hist_len, window_size=eff_window)
        return "causal"

    def clone_shallow(self) -> KIVIRollbackKVCache:
        clone = KIVIRollbackKVCache(
            bits=self.kv_bits,
            group_size=self.kv_group_size,
            residual_window=self.residual_window,
            n_sinks=self.n_sinks,
            max_size=self.max_size,
            keep=self.keep,
            max_spec_tokens=self.max_spec_tokens,
            step=self.step,
        )
        clone._seq_len = self._seq_len
        clone.offset = self.offset[:] if isinstance(self.offset, mx.array) else self.offset
        clone._prompt_pad_lens = (
            list(self._prompt_pad_lens) if self._prompt_pad_lens is not None else None
        )
        clone._left_padding = (
            self._left_padding[:] if self._left_padding is not None else None
        )
        clone._dtype = self._dtype
        clone._batch_size = self._batch_size
        clone._n_kv_heads = self._n_kv_heads
        clone._k_dim = self._k_dim
        clone._v_dim = self._v_dim
        clone._v_group_size = self._v_group_size
        clone._sink_k = self._sink_k[:] if self._sink_k is not None else None
        clone._sink_v = self._sink_v[:] if self._sink_v is not None else None
        clone._sink_len = self._sink_len
        clone._padded_sink_k = (
            self._padded_sink_k[:] if self._padded_sink_k is not None else None
        )
        clone._padded_sink_v = (
            self._padded_sink_v[:] if self._padded_sink_v is not None else None
        )
        clone._qk = tree_map(lambda x: x[:], self._qk) if self._qk is not None else None
        clone._qv = tree_map(lambda x: x[:], self._qv) if self._qv is not None else None
        clone._q_base_pos = self._q_base_pos
        clone._n_blocks = self._n_blocks
        clone._res_buf_k = self._res_buf_k[:] if self._res_buf_k is not None else None
        clone._res_buf_v = self._res_buf_v[:] if self._res_buf_v is not None else None
        clone._res_start = self._res_start
        return clone

    def empty(self) -> bool:
        return self._seq_len == 0

    @property
    def nbytes(self) -> int:
        total = 0
        for arr in (
            self._sink_k,
            self._sink_v,
            self._padded_sink_k,
            self._padded_sink_v,
            self._res_buf_k,
            self._res_buf_v,
        ):
            if arr is not None:
                total += arr.nbytes
        if self._qk is not None:
            total += sum(x.nbytes for x in self._qk)
        if self._qv is not None:
            total += sum(x.nbytes for x in self._qv)
        return total

    @property
    def active_nbytes(self) -> int:
        """Exact compressed resident footprint in bytes for the live `size()` tokens."""
        if self._seq_len == 0:
            return 0
        g = self.kv_group_size
        total = 0
        if self._has_left_pad:
            if self._padded_sink_k is not None:
                total += self._padded_sink_k.nbytes + self._padded_sink_v.nbytes
        elif self._sink_k is not None and self._sink_len > 0:
            total += (
                self._sink_k[:, :, : self._sink_len, :].nbytes
                + self._sink_v[:, :, : self._sink_len, :].nbytes
            )
        if self._n_blocks > 0 and self._qk is not None and self._qv is not None:
            total += sum(x[:, :, : self._n_blocks, :, :].nbytes for x in self._qk)
            total += sum(x[:, :, : self._n_blocks * g, :].nbytes for x in self._qv)
        cur_q_end = self._q_base_pos + self._n_blocks * g
        if self._res_buf_k is not None and cur_q_end < self._seq_len:
            r_lo = cur_q_end - self._res_start
            r_hi = self._seq_len - self._res_start
            total += (
                self._res_buf_k[:, :, r_lo:r_hi, :].nbytes
                + self._res_buf_v[:, :, r_lo:r_hi, :].nbytes
            )
        return total

    @property
    def bits_per_channel(self) -> float:
        if (
            self._k_dim is None
            or self._v_dim is None
            or self._batch_size is None
            or self._n_kv_heads is None
            or self.size() == 0
        ):
            return 0.0
        total_channels = self._batch_size * self._n_kv_heads * self.size() * (
            self._k_dim + self._v_dim
        )
        return (self.active_nbytes * 8.0) / total_channels

    @property
    def bulk_bits_per_channel(self) -> float:
        """Asymptotic bits per channel for bulk quantized tokens (`4.5 bpc = 3.56x` at Q4, `2.5 bpc = 6.40x` at Q2)."""
        return float(self.kv_bits) + 32.0 / float(self.kv_group_size)

    @property
    def compression_ratio(self) -> float:
        bpc = self.bits_per_channel
        return (16.0 / bpc) if bpc > 0.0 else 1.0

    @property
    def state(self) -> tuple[Any, ...]:
        return (
            self.kv_bits,
            self.kv_group_size,
            self.residual_window,
            self.n_sinks,
            self.max_size,
            self.keep,
            self.max_spec_tokens,
            self._seq_len,
            self.offset,
            self._prompt_pad_lens,
            self._left_padding,
            self._dtype,
            self._batch_size,
            self._n_kv_heads,
            self._k_dim,
            self._v_dim,
            self._v_group_size,
            self._sink_k,
            self._sink_v,
            self._sink_len,
            self._padded_sink_k,
            self._padded_sink_v,
            self._qk,
            self._qv,
            self._q_base_pos,
            self._n_blocks,
            self._res_buf_k,
            self._res_buf_v,
            self._res_start,
        )

    @state.setter
    def state(self, v: tuple[Any, ...]) -> None:
        (
            self.kv_bits,
            self.kv_group_size,
            self.residual_window,
            self.n_sinks,
            self.max_size,
            self.keep,
            self.max_spec_tokens,
            self._seq_len,
            self.offset,
            self._prompt_pad_lens,
            self._left_padding,
            self._dtype,
            self._batch_size,
            self._n_kv_heads,
            self._k_dim,
            self._v_dim,
            self._v_group_size,
            self._sink_k,
            self._sink_v,
            self._sink_len,
            self._padded_sink_k,
            self._padded_sink_v,
            self._qk,
            self._qv,
            self._q_base_pos,
            self._n_blocks,
            self._res_buf_k,
            self._res_buf_v,
            self._res_start,
        ) = v
        self.step = type(self).step
        self._fused_dispatch = False
        self._last_fetch_len = None
        self._last_fetch_seq = -1

    @classmethod
    def from_state(cls, state: tuple[Any, ...]) -> KIVIRollbackKVCache:
        obj = cls.__new__(cls)
        obj.state = state
        return obj


def set_cache_attention_mask(caches: Sequence[Any], attention_mask: Any | None) -> None:
    """Propagate a 2D left-padded `attention_mask` to every cache layer supporting it."""
    for c in caches:
        if hasattr(c, "set_attention_mask"):
            c.set_attention_mask(attention_mask)


def make_rollback_cache(
    model: Any,
    mode: str = "rollback",
    max_spec_tokens: int = 32,
    kv_bits: int | None = None,
    kv_group_size: int | None = None,
    max_kv_size: int | None = None,
    *,
    bits: int | None = None,
    group_size: int | None = None,
    residual_window: int = 64,
    n_sinks: int = 4,
) -> list[Any]:
    """Build rollback-safe KV caches for any `mlx_lm` or `sg_infer` model.

    Inspects `model.make_cache()` (when available) so heterogeneous layer topologies
    (such as Muse Glimmer / Gemma 3 / Gemma 4 mixing `RotatingKVCache` sliding layers
    with `KVCache` global layers, or hybrid SSM/attention models with `ArraysCache`)
    are converted accurately:
    - `mode == "rollback"`: `KVCache` -> `RollbackKVCache`,
      `RotatingKVCache` -> `RollbackRotatingKVCache`.
    - `mode == "compressed"` (recommended default compressed mode) or `"kivi_q4"`:
      `KIVIRollbackKVCache(bits=4, ...)` — lossless per-channel K / per-token V (`3.56x`).
    - `mode == "kivi_q2"`: `KIVIRollbackKVCache(bits=2, ...)` (`6.40x`).
    - `mode == "kivi"`: `KIVIRollbackKVCache(bits=eff_bits, ...)`.
    - `mode == "turboquant"` or `"turboquant_fixed"`: `TurboQuantFixedKVCache(bits=eff_bits, ...)` —
      fixed 3-bit PolarQuant with sinks + channel equalization + LS `s*` (`5.12x`, `100%` needle).
    - `mode == "turboquant_legacy"`: legacy `TurboQuantKVCache(bits=eff_bits, ...)` (PolarQuant + 1-bit QJL,
      retained for failure-mode ablation comparisons).
    - `mode == "quantized"`: `QuantizedRollbackKVCache(bits=eff_bits, group_size=eff_group_size, ...)`.
    - Non-KV caches (e.g. `ArraysCache` for SSM/linear attention layers) are preserved untouched.

    Accepts backward-compatible keyword aliases `bits` (for `kv_bits`) and `group_size`
    (for `kv_group_size`).
    """
    valid_modes = (
        "rollback",
        "fp16",
        "quantized",
        "q8",
        "q4",
        "turboquant",
        "turboquant_fixed",
        "turboquant_legacy",
        "kivi",
        "kivi_q4",
        "kivi_q2",
        "compressed",
    )
    if mode not in valid_modes:
        raise ValueError(f"Unsupported cache mode {mode!r}; expected one of {valid_modes}.")

    user_bits = bits if bits is not None else kv_bits
    eff_group_size = (
        group_size
        if group_size is not None
        else (kv_group_size if kv_group_size is not None else 64)
    )

    if hasattr(model, "make_cache"):
        base_caches = list(model.make_cache())
    else:
        num_layers = len(model.layers)
        if max_kv_size is not None:
            base_caches = [RotatingKVCache(max_size=max_kv_size, keep=0) for _ in range(num_layers)]
        else:
            base_caches = [KVCache() for _ in range(num_layers)]

    kv_types = (
        QuantizedRollbackKVCache,
        TurboQuantKVCache,
        TurboQuantFixedKVCache,
        KIVIRollbackKVCache,
    )

    converted: list[Any] = []
    for c in base_caches:
        is_sliding = isinstance(c, (RotatingKVCache, RollbackRotatingKVCache)) or (
            isinstance(c, kv_types) and c.max_size is not None
        )
        is_full_kv = isinstance(c, (KVCache, RollbackKVCache, QuantizedKVCache)) or (
            isinstance(c, kv_types) and c.max_size is None
        )

        if not (is_sliding or is_full_kv):
            # Pass through non-KV caches (e.g. ArraysCache for SSM/Mamba/GDN layers)
            converted.append(c)
            continue

        max_size = c.max_size if is_sliding else None
        keep = getattr(c, "keep", 0) if is_sliding else 0

        if mode in ("rollback", "fp16"):
            if is_sliding:
                converted.append(
                    RollbackRotatingKVCache(
                        max_size=max_size,
                        keep=keep,
                        max_spec_tokens=max_spec_tokens,
                    )
                )
            else:
                converted.append(RollbackKVCache())
        elif mode == "quantized":
            converted.append(
                QuantizedRollbackKVCache(
                    bits=4 if user_bits is None else int(user_bits),
                    group_size=int(eff_group_size),
                    max_size=max_size,
                    keep=keep,
                    max_spec_tokens=max_spec_tokens,
                )
            )
        elif mode == "q8":
            converted.append(
                QuantizedRollbackKVCache(
                    bits=8,
                    group_size=int(eff_group_size),
                    max_size=max_size,
                    keep=keep,
                    max_spec_tokens=max_spec_tokens,
                )
            )
        elif mode == "q4":
            converted.append(
                QuantizedRollbackKVCache(
                    bits=4,
                    group_size=int(eff_group_size),
                    max_size=max_size,
                    keep=keep,
                    max_spec_tokens=max_spec_tokens,
                )
            )
        elif mode in ("compressed", "kivi_q4", "kivi"):
            converted.append(
                KIVIRollbackKVCache(
                    bits=4 if user_bits is None else int(user_bits),
                    group_size=int(eff_group_size),
                    residual_window=residual_window,
                    n_sinks=n_sinks,
                    max_size=max_size,
                    keep=keep,
                    max_spec_tokens=max_spec_tokens,
                )
            )
        elif mode == "kivi_q2":
            converted.append(
                KIVIRollbackKVCache(
                    bits=2 if user_bits is None else int(user_bits),
                    group_size=int(eff_group_size),
                    residual_window=residual_window,
                    n_sinks=n_sinks,
                    max_size=max_size,
                    keep=keep,
                    max_spec_tokens=max_spec_tokens,
                )
            )
        elif mode in ("turboquant", "turboquant_fixed"):
            converted.append(
                TurboQuantFixedKVCache(
                    bits=3 if user_bits is None else int(user_bits),
                    n_sinks=n_sinks,
                    residual_window=residual_window,
                    use_qjl=False,
                    max_size=max_size,
                    keep=keep,
                    max_spec_tokens=max_spec_tokens,
                )
            )
        else:  # "turboquant_legacy" (stock QJL failure-mode reproduction)
            converted.append(
                TurboQuantKVCache(
                    bits=3 if user_bits is None else int(user_bits),
                    max_size=max_size,
                    keep=keep,
                    max_spec_tokens=max_spec_tokens,
                )
            )

    return converted
