"""oMLX + SGLang-inspired Block-Hashed Tiered Prefix KV Cache (RAM + capped zstd NVMe SSD).

Architecture:
- Token sequences are chunked into fixed ``block_size`` blocks (default 256) and addressed by
  cumulative SHA-256 hashes ``H_i = SHA256(H_{i-1} || len(block_i) || block_i)``.
- Any two requests sharing a system prompt, tool definitions, or prior multi-turn history share
  exact KV blocks across Tier 1 (Hot Unified RAM) and Tier 2 (Capped Cold NVMe SSD).
- Tier 1 enforces Copy-on-Write (``clone_kv_state``) via MLX zero-copy array handles so
  concurrent requests and branched subagents can mutate their own KV buffers without ever
  corrupting the cached snapshots or sibling branches.
- Tier 2 serializes evicted blocks with bit-exact dtype preservation (including ``bfloat16``
  via ``uint16`` view), compresses with ``zstandard``, and strictly enforces both
  ``max_ssd_bytes`` (LRU eviction) and ``disk_free_gib()`` safety reserve.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import struct
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import zstandard as zstd
from mlx_lm.models.cache import KVCache, RotatingKVCache

from sg_infer.bench.telemetry import disk_free_gib
from sg_infer.config import DEFAULT_KV_SSD_DIR, MAX_COLD_KV_SSD_GIB, MIN_FREE_DISK_GIB
from sg_infer.engine.cache.rollback_cache import (
    KIVIRollbackKVCache,
    QuantizedRollbackKVCache,
    RollbackKVCache,
    RollbackRotatingKVCache,
    _write_ring_4d,
)

_ROOT_HASH = "0" * 64

_COMPRESSED_KV_KINDS: frozenset[str] = frozenset(
    {
        "kivi_block",
        "kivi_sliding_snapshot",
        "quantized_slice",
        "quantized_sliding_slice",
        "quantized_sliding_snapshot",
    }
)
_SLIDING_VALID_KINDS: frozenset[str] = frozenset(
    {
        "sliding_slice",
        "sliding_snapshot",
        "quantized_sliding_slice",
        "quantized_sliding_snapshot",
        "kivi_sliding_snapshot",
    }
)

_MLX_DTYPE_BY_NAME: dict[str, Any] = {
    "bool": mx.bool_,
    "uint8": mx.uint8,
    "uint16": mx.uint16,
    "uint32": mx.uint32,
    "uint64": mx.uint64,
    "int8": mx.int8,
    "int16": mx.int16,
    "int32": mx.int32,
    "int64": mx.int64,
    "float16": mx.float16,
    "bfloat16": mx.bfloat16,
    "float32": mx.float32,
}


def _dtype_name(dtype: Any) -> str:
    s = str(dtype)
    if "." in s:
        s = s.split(".")[-1]
    return s


def compute_block_hashes(token_ids: Sequence[int], block_size: int = 256) -> list[str]:
    """Compute cumulative SHA-256 hashes for every complete ``block_size`` prefix block."""
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    n_blocks = len(token_ids) // block_size
    hashes: list[str] = []
    parent = _ROOT_HASH
    pack_fmt = f"<{block_size}q"
    for i in range(n_blocks):
        block = token_ids[i * block_size : (i + 1) * block_size]
        h = hashlib.sha256()
        h.update(parent.encode("ascii"))
        h.update(b":")
        h.update(struct.pack("<I", block_size))
        h.update(struct.pack(pack_fmt, *(int(t) for t in block)))
        parent = h.hexdigest()
        hashes.append(parent)
    return hashes


def eval_kv_state(state: Any) -> None:
    """Force MLX evaluation of all array leaves in a KV block pytree."""
    arrays: list[mx.array] = []

    def _collect(node: Any) -> None:
        if isinstance(node, mx.array):
            arrays.append(node)
        elif isinstance(node, (list, tuple)):
            for item in node:
                _collect(item)
        elif isinstance(node, dict):
            for val in node.values():
                _collect(val)
        elif hasattr(node, "state"):
            _collect(node.state)

    _collect(state)
    if arrays:
        mx.eval(*arrays)


def kv_block_nbytes(state: Any) -> int:
    """Return total byte footprint of all MLX arrays contained in ``state``."""
    if isinstance(state, mx.array):
        return int(state.nbytes)
    if isinstance(state, (list, tuple)):
        return sum(kv_block_nbytes(x) for x in state)
    if isinstance(state, dict):
        return sum(kv_block_nbytes(v) for v in state.values())
    if hasattr(state, "nbytes") and isinstance(state.nbytes, int):
        return int(state.nbytes)
    if hasattr(state, "state"):
        return kv_block_nbytes(state.state)
    return 0


def clone_kv_state(state: Any) -> Any:
    """Create a Copy-on-Write isolated clone of a KV state pytree or cache object.

    In MLX, slicing ``state[:]`` creates a true zero-copy handle referencing the same unified
    memory buffer (unlike ``mx.array(state)``, which eagerly allocates a deep copy); any
    subsequent in-place slice mutation (``clone[..., a:b, :] = x``) triggers Copy-on-Write
    allocation without affecting the original snapshot or sibling clones.
    """
    if isinstance(state, mx.array):
        return state[:] if state.ndim > 0 else state
    if hasattr(state, "clone_shallow") and callable(state.clone_shallow):
        return state.clone_shallow()
    if hasattr(state, "state") and not isinstance(state, (dict, list, tuple)):
        cls = type(state)
        try:
            cloned = cls()
            cloned.state = clone_kv_state(state.state)
            return cloned
        except (TypeError, AttributeError, ValueError):
            if hasattr(state, "from_state") and callable(state.from_state):
                return state.from_state(clone_kv_state(state.state))
    if isinstance(state, tuple):
        return tuple(clone_kv_state(x) for x in state)
    if isinstance(state, list):
        return [clone_kv_state(x) for x in state]
    if isinstance(state, dict):
        return {k: clone_kv_state(v) for k, v in state.items()}
    return state


def serialize_kv_block_zstd(kv_block: Any, compression_level: int = 3) -> bytes:
    """Serialize an arbitrary MLX KV block pytree into zstd-compressed ``.npz`` bytes.

    Preserves exact container structure and MLX dtypes including ``bfloat16`` (bit-exact
    roundtrip via ``uint16`` view). Never uses ``pickle``.
    """
    eval_kv_state(kv_block)
    arrays: dict[str, np.ndarray] = {}
    counter = 0

    def _encode(node: Any) -> Any:
        nonlocal counter
        if isinstance(node, mx.array):
            key = f"a{counter}"
            counter += 1
            dname = _dtype_name(node.dtype)
            if node.dtype == mx.bfloat16:
                np_arr = np.array(node.view(mx.uint16), copy=True)
            else:
                np_arr = np.array(node, copy=True)
            arrays[key] = np_arr
            return {"__t__": "mx", "k": key, "d": dname}
        if isinstance(node, tuple):
            return {"__t__": "tuple", "v": [_encode(x) for x in node]}
        if isinstance(node, list):
            return {"__t__": "list", "v": [_encode(x) for x in node]}
        if isinstance(node, dict):
            return {"__t__": "dict", "v": [[str(k), _encode(v)] for k, v in node.items()]}
        if isinstance(node, (int, float, str, bool)) or node is None:
            return {"__t__": "scalar", "v": node}
        raise TypeError(f"Unsupported type in KV block serialization: {type(node)!r}")

    schema = _encode(kv_block)
    schema_bytes = json.dumps(schema, separators=(",", ":")).encode("utf-8")
    arrays["__schema__"] = np.frombuffer(schema_bytes, dtype=np.uint8)

    buf = io.BytesIO()
    np.savez(buf, **arrays)
    compressor = zstd.ZstdCompressor(level=compression_level)
    return compressor.compress(buf.getvalue())


def deserialize_kv_block_zstd(payload: bytes) -> Any:
    """Restore an MLX KV block pytree bit-exactly from zstd-compressed ``.npz`` bytes."""
    decompressor = zstd.ZstdDecompressor()
    raw_npz = decompressor.decompress(payload)
    with np.load(io.BytesIO(raw_npz), allow_pickle=False) as data:
        schema_bytes = data["__schema__"].tobytes()
        schema = json.loads(schema_bytes.decode("utf-8"))

        def _decode(node: Any) -> Any:
            tag = node["__t__"]
            if tag == "mx":
                np_arr = data[node["k"]]
                dname = node["d"]
                target_dtype = _MLX_DTYPE_BY_NAME.get(dname)
                if dname == "bfloat16":
                    arr = mx.array(np_arr).view(mx.bfloat16)
                elif target_dtype is not None:
                    arr = mx.array(np_arr, dtype=target_dtype)
                else:
                    arr = mx.array(np_arr)
                return arr
            if tag == "tuple":
                return tuple(_decode(x) for x in node["v"])
            if tag == "list":
                return [_decode(x) for x in node["v"]]
            if tag == "dict":
                return {k: _decode(v) for k, v in node["v"]}
            if tag == "scalar":
                return node["v"]
            raise ValueError(f"Unknown serialized KV node tag: {tag!r}")

        restored = _decode(schema)
    eval_kv_state(restored)
    return restored


def _compact_kv_state(state: Any) -> Any:
    """Materialize contiguous owned buffers for a KV block pytree (releases shared parent views)."""
    if isinstance(state, mx.array):
        return mx.contiguous(state) if state.ndim > 0 else state
    if isinstance(state, tuple):
        return tuple(_compact_kv_state(x) for x in state)
    if isinstance(state, list):
        return [_compact_kv_state(x) for x in state]
    if isinstance(state, dict):
        return {k: _compact_kv_state(v) for k, v in state.items()}
    return state


def _is_compressed_layer_entry(entry: Any) -> bool:
    if isinstance(entry, dict):
        return entry.get("__kv_kind__") in _COMPRESSED_KV_KINDS
    if isinstance(entry, tuple) and len(entry) >= 2 and isinstance(entry[0], tuple):
        return True
    return False


def _is_compressed_kv_block(kv_block: Any) -> bool:
    if isinstance(kv_block, (list, tuple)):
        return any(_is_compressed_layer_entry(layer) for layer in kv_block)
    return _is_compressed_layer_entry(kv_block)


def _has_sliding_layer_entry(kv_block: Any) -> bool:
    if not isinstance(kv_block, (list, tuple)):
        return False
    for entry in kv_block:
        if isinstance(entry, dict) and entry.get("__kv_kind__") in (
            _SLIDING_VALID_KINDS | {"sliding_unavailable"}
        ):
            return True
    return False


def _block_compression_family(kv_block: Any) -> str:
    if not isinstance(kv_block, (list, tuple)):
        return "other"
    for entry in kv_block:
        if isinstance(entry, dict):
            kind = entry.get("__kv_kind__", "")
            if kind in ("kivi_block", "kivi_sliding_snapshot"):
                return f"kivi:{entry.get('bits')}:{entry.get('group_size')}"
            if kind in ("quantized_slice", "quantized_sliding_slice", "quantized_sliding_snapshot"):
                return f"quantized:{entry.get('bits')}:{entry.get('group_size')}"
        elif isinstance(entry, tuple) and len(entry) >= 2 and isinstance(entry[0], tuple):
            return "quantized_tuple"
    return "fp16"


def _sliding_valid_count(kv_block: Any) -> int:
    if not isinstance(kv_block, (list, tuple)):
        return 0
    return sum(
        1
        for entry in kv_block
        if isinstance(entry, dict) and entry.get("__kv_kind__") in _SLIDING_VALID_KINDS
    )


def _read_ring_range_4d(
    buf: mx.array,
    lo: int,
    hi: int,
    keep: int,
    ring_cap: int,
    capacity: int,
    max_written: int,
) -> mx.array:
    """Read chronological 4D slice covering logical ``[lo, hi)`` from a circular ring buffer."""
    if hi <= lo:
        return buf[:, :, :0, :]
    if max_written <= capacity:
        return buf[:, :, lo:hi, :]
    if lo < keep:
        k_end = min(keep, hi)
        parts = [buf[:, :, lo:k_end, :]]
        if hi > keep:
            parts.append(_read_ring_range_4d(buf, keep, hi, keep, ring_cap, capacity, max_written))
        return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=2)
    length = hi - lo
    start_slot = keep + ((lo - keep) % ring_cap)
    space = capacity - start_slot
    if length <= space:
        return buf[:, :, start_slot : start_slot + length, :]
    return mx.concatenate(
        [
            buf[:, :, start_slot:capacity, :],
            buf[:, :, keep : keep + (length - space), :],
        ],
        axis=2,
    )


def _read_ring_range_qtuple(
    bufs: tuple[mx.array, mx.array, mx.array],
    lo: int,
    hi: int,
    keep: int,
    ring_cap: int,
    capacity: int,
    max_written: int,
) -> tuple[mx.array, mx.array, mx.array]:
    return tuple(
        _read_ring_range_4d(b, lo, hi, keep, ring_cap, capacity, max_written) for b in bufs
    )


def _concat_kv_items(items: list[Any]) -> Any:
    first = items[0]
    if isinstance(first, mx.array):
        return mx.concatenate(items, axis=-2) if len(items) > 1 else first[:]
    if isinstance(first, tuple):
        return tuple(_concat_kv_items([it[j] for it in items]) for j in range(len(first)))
    return first


def _slice_axis2(obj: Any, start: int | None, end: int | None) -> Any:
    if isinstance(obj, mx.array):
        return obj[..., start:end, :]
    if isinstance(obj, tuple):
        return tuple(_slice_axis2(x, start, end) for x in obj)
    return obj


def _len_axis2(obj: Any) -> int:
    if isinstance(obj, mx.array):
        return int(obj.shape[-2])
    if isinstance(obj, tuple) and obj:
        return _len_axis2(obj[0])
    return 0


def _extract_sliding_layer_entries(
    layer_cache: Any,
    n_blocks: int,
    block_size: int,
) -> list[dict[str, Any]] | None:
    """Extract per-block sliding-window entries for ``RollbackRotatingKVCache``, ``RotatingKVCache``,
    or sliding ``QuantizedRollbackKVCache``.
    """
    is_quant = isinstance(layer_cache, QuantizedRollbackKVCache)
    keys = getattr(layer_cache, "keys", None)
    values = getattr(layer_cache, "values", None)
    if keys is None or values is None:
        return None
    cur_offset = int(getattr(layer_cache, "offset", 0))
    total_target = n_blocks * block_size
    if cur_offset < total_target:
        return None

    W = int(layer_cache.max_size)
    K = int(getattr(layer_cache, "keep", 0))
    slice_kind = "quantized_sliding_slice" if is_quant else "sliding_slice"
    snap_kind = "quantized_sliding_snapshot" if is_quant else "sliding_snapshot"
    extra_meta: dict[str, Any] = (
        {"bits": int(layer_cache.bits), "group_size": int(layer_cache.group_size)} if is_quant else {}
    )

    if isinstance(layer_cache, (RollbackRotatingKVCache, QuantizedRollbackKVCache)):
        capacity = int(layer_cache.capacity)
        ring_cap = int(layer_cache._ring_cap)
        max_written = int(layer_cache._max_written)
        avail_lo = 0 if max_written <= capacity else max(K, cur_offset - ring_cap)
        read_fn = _read_ring_range_qtuple if is_quant else _read_ring_range_4d

        def _read(lo: int, hi: int) -> tuple[Any, Any]:
            return (
                read_fn(keys, lo, hi, K, ring_cap, capacity, max_written),
                read_fn(values, lo, hi, K, ring_cap, capacity, max_written),
            )

        def _slot_end(end_pos: int) -> int:
            return int(layer_cache._slot_for_pos(end_pos))

    elif isinstance(layer_cache, RotatingKVCache):
        ordered_k = layer_cache._temporal_order(keys)
        ordered_v = layer_cache._temporal_order(values)
        ord_len = int(ordered_k.shape[2])
        avail_lo = 0 if ord_len >= cur_offset else max(K, cur_offset - (ord_len - K))

        def _read(lo: int, hi: int) -> tuple[Any, Any]:
            if ord_len >= cur_offset:
                return ordered_k[:, :, lo:hi, :], ordered_v[:, :, lo:hi, :]
            if lo < K:
                k_end = min(K, hi)
                kp = [ordered_k[:, :, lo:k_end, :]]
                vp = [ordered_v[:, :, lo:k_end, :]]
                if hi > K:
                    sub_lo = K + (K - avail_lo)
                    sub_hi = K + (hi - avail_lo)
                    kp.append(ordered_k[:, :, sub_lo:sub_hi, :])
                    vp.append(ordered_v[:, :, sub_lo:sub_hi, :])
                return (
                    kp[0] if len(kp) == 1 else mx.concatenate(kp, axis=2),
                    vp[0] if len(vp) == 1 else mx.concatenate(vp, axis=2),
                )
            sub_lo = K + (lo - avail_lo)
            sub_hi = K + (hi - avail_lo)
            return ordered_k[:, :, sub_lo:sub_hi, :], ordered_v[:, :, sub_lo:sub_hi, :]

        def _slot_end(end_pos: int) -> int:
            return min(end_pos, W)

    else:
        return None

    sinks_kv: tuple[Any, Any] | None = None
    if K > 0 and cur_offset >= K:
        sinks_kv = (_slice_axis2(keys, 0, K), _slice_axis2(values, 0, K))

    entries: list[dict[str, Any]] = []
    for b_idx in range(n_blocks):
        start = b_idx * block_size
        end = start + block_size
        if start >= avail_lo:
            kb, vb = _read(start, end)
            entries.append(
                {
                    "__kv_kind__": slice_kind,
                    "keys": kb,
                    "values": vb,
                    "start": start,
                    "end": end,
                    "max_size": W,
                    "keep": K,
                    "sinks": sinks_kv if (K > 0 and start >= K) else None,
                    **extra_meta,
                }
            )
        else:
            entries.append(
                {
                    "__kv_kind__": "sliding_unavailable",
                    "offset": end,
                    "max_size": W,
                    "keep": K,
                    **extra_meta,
                }
            )

    # Ensure the final block boundary has a complete exact trailing window (handles non-multiple W)
    last_idx = n_blocks - 1
    last_end = total_target
    need_start = max(K, last_end - (W - K)) if last_end > W else 0
    covered_from = last_end
    for j in range(last_idx, -1, -1):
        ej = entries[j]
        if ej["__kv_kind__"] == slice_kind and ej["end"] == covered_from:
            covered_from = ej["start"]
            if covered_from <= need_start:
                break
        else:
            break

    if covered_from > need_start and need_start >= avail_lo:
        if last_end <= W:
            win_k, win_v = _read(0, last_end)
        elif K > 0 and sinks_kv is not None:
            tk, tv = _read(need_start, last_end)
            win_k = _concat_kv_items([sinks_kv[0], tk])
            win_v = _concat_kv_items([sinks_kv[1], tv])
        else:
            win_k, win_v = _read(need_start, last_end)
        entries[last_idx] = {
            "__kv_kind__": snap_kind,
            "keys": win_k,
            "values": win_v,
            "offset": last_end,
            "max_size": W,
            "keep": K,
            "idx": _slot_end(last_end),
            **extra_meta,
        }

    return entries


def _extract_kivi_tail(
    layer_cache: KIVIRollbackKVCache,
    q_end_pos: int,
    end_pos: int,
    m_hi: int,
) -> tuple[Any, Any, int, Any]:
    """Extract the residual tail ``[q_end_pos .. end_pos)`` for a KIVI block boundary."""
    if end_pos <= q_end_pos:
        return None, None, 0, None

    g = layer_cache.kv_group_size
    cur_q_end = layer_cache._q_base_pos + layer_cache._n_blocks * g

    # Fast path: FP16 residual + shadow guard still covers [q_end_pos .. end_pos)
    if (
        layer_cache._res_buf_k is not None
        and layer_cache._res_buf_v is not None
        and q_end_pos >= layer_cache._res_start
    ):
        r_lo = q_end_pos - layer_cache._res_start
        r_hi = end_pos - layer_cache._res_start
        return (
            None,
            None,
            0,
            (
                layer_cache._res_buf_k[:, :, r_lo:r_hi, :],
                layer_cache._res_buf_v[:, :, r_lo:r_hi, :],
            ),
        )

    tail_qk = None
    tail_qv = None
    tail_q_len = 0
    tail_res = None

    if q_end_pos < cur_q_end and layer_cache._qk is not None and layer_cache._qv is not None:
        q_hi = min(end_pos, cur_q_end)
        tail_q_len = q_hi - q_end_pos
        m_cover = min(layer_cache._n_blocks, m_hi + (tail_q_len + g - 1) // g)
        if m_cover > m_hi:
            tail_qk = tuple(x[:, :, m_hi:m_cover, :, :] for x in layer_cache._qk)
            tail_qv = tuple(x[:, :, m_hi * g : m_cover * g, :] for x in layer_cache._qv)

    r_abs_lo = max(q_end_pos, cur_q_end)
    if (
        end_pos > r_abs_lo
        and layer_cache._res_buf_k is not None
        and layer_cache._res_buf_v is not None
    ):
        r_lo = r_abs_lo - layer_cache._res_start
        r_hi = end_pos - layer_cache._res_start
        tail_res = (
            layer_cache._res_buf_k[:, :, r_lo:r_hi, :],
            layer_cache._res_buf_v[:, :, r_lo:r_hi, :],
        )

    return tail_qk, tail_qv, tail_q_len, tail_res


def _extract_kivi_layer_entries(
    layer_cache: KIVIRollbackKVCache,
    n_blocks: int,
    block_size: int,
) -> list[dict[str, Any]] | None:
    """Extract compressed per-block KIVI entries (full-attention deltas + sliding snapshots)."""
    if layer_cache._has_left_pad or layer_cache._dtype is None:
        return None
    total_target = n_blocks * block_size
    if layer_cache._seq_len < total_target:
        return None

    g = layer_cache.kv_group_size
    R = layer_cache.residual_window
    q_base = layer_cache._q_base_pos
    W = layer_cache.max_size
    K = layer_cache.keep

    meta = {
        "bits": int(layer_cache.kv_bits),
        "group_size": int(g),
        "residual_window": int(R),
        "n_sinks": int(layer_cache.n_sinks),
        "max_size": int(W) if W is not None else None,
        "keep": int(K),
        "dtype": _dtype_name(layer_cache._dtype),
        "batch_size": int(layer_cache._batch_size or 1),
        "n_kv_heads": int(layer_cache._n_kv_heads or 0),
        "k_dim": int(layer_cache._k_dim or 0),
        "v_dim": int(layer_cache._v_dim or 0),
        "v_group_size": int(layer_cache._v_group_size or 32),
    }

    def _build_delta_entry(b_idx: int) -> dict[str, Any]:
        end = (b_idx + 1) * block_size
        prev_end = b_idx * block_size
        m_lo = 0 if b_idx == 0 else max(0, (prev_end - R - q_base) // g)
        m_hi = max(0, min(layer_cache._n_blocks, (end - R - q_base) // g))
        qk_delta = (
            tuple(x[:, :, m_lo:m_hi, :, :] for x in layer_cache._qk)
            if (m_hi > m_lo and layer_cache._qk is not None)
            else None
        )
        qv_delta = (
            tuple(x[:, :, m_lo * g : m_hi * g, :] for x in layer_cache._qv)
            if (m_hi > m_lo and layer_cache._qv is not None)
            else None
        )
        sink_take = min(end, layer_cache._sink_len)
        sinks = (
            (
                layer_cache._sink_k[:, :, :sink_take, :],
                layer_cache._sink_v[:, :, :sink_take, :],
            )
            if (
                b_idx == 0
                and sink_take > 0
                and layer_cache._sink_k is not None
                and layer_cache._sink_v is not None
            )
            else None
        )
        q_end_b = max(sink_take, q_base + m_hi * g)
        tail_qk, tail_qv, tail_q_len, tail_res = _extract_kivi_tail(
            layer_cache, q_end_b, end, m_hi
        )
        return {
            "__kv_kind__": "kivi_block",
            **meta,
            "q_base_pos": int(q_base),
            "m_lo": int(m_lo),
            "m_hi": int(m_hi),
            "end": int(end),
            "sink_len": int(sink_take if b_idx == 0 else layer_cache._sink_len),
            "sinks": sinks,
            "qk_delta": qk_delta,
            "qv_delta": qv_delta,
            "tail_qk": tail_qk,
            "tail_qv": tail_qv,
            "tail_q_len": int(tail_q_len),
            "tail_res": tail_res,
        }

    # Full-attention KIVI: disjoint block-aligned Q4/Q2 deltas across all prefix blocks
    if W is None:
        return [_build_delta_entry(b_idx) for b_idx in range(n_blocks)]

    # Sliding-window KIVI: use deltas while <= W and unevicted, else compact boundary snapshot
    entries: list[dict[str, Any]] = []
    unevicted = q_base <= layer_cache._sink_len
    for b_idx in range(n_blocks):
        end = (b_idx + 1) * block_size
        is_last = b_idx == (n_blocks - 1)
        if unevicted and end <= W and not is_last:
            entries.append(_build_delta_entry(b_idx))
            continue
        if not is_last:
            entries.append(
                {
                    "__kv_kind__": "sliding_unavailable",
                    "offset": int(end),
                    "max_size": int(W),
                    "keep": int(K),
                    "bits": int(layer_cache.kv_bits),
                    "group_size": int(g),
                }
            )
            continue

        # Final boundary snapshot trimmed to minimal compressed blocks covering trailing W tokens
        need_start = max(K, end - (W - K)) if end > W else 0
        if not unevicted and need_start < q_base:
            entries.append(
                {
                    "__kv_kind__": "sliding_unavailable",
                    "offset": int(end),
                    "max_size": int(W),
                    "keep": int(K),
                    "bits": int(layer_cache.kv_bits),
                    "group_size": int(g),
                }
            )
            continue

        b_lo = max(0, (need_start - q_base) // g) if (end > W and layer_cache._n_blocks > 0) else 0
        m_hi = (
            max(b_lo, min(layer_cache._n_blocks, (end - R - q_base) // g))
            if end > q_base
            else b_lo
        )
        snap_q_base = q_base + b_lo * g
        snap_n_blocks = max(0, m_hi - b_lo)
        snap_qk = (
            tuple(x[:, :, b_lo:m_hi, :, :] for x in layer_cache._qk)
            if (snap_n_blocks > 0 and layer_cache._qk is not None)
            else None
        )
        snap_qv = (
            tuple(x[:, :, b_lo * g : m_hi * g, :] for x in layer_cache._qv)
            if (snap_n_blocks > 0 and layer_cache._qv is not None)
            else None
        )
        sink_take = min(end, layer_cache._sink_len)
        sinks = (
            (
                layer_cache._sink_k[:, :, :sink_take, :],
                layer_cache._sink_v[:, :, :sink_take, :],
            )
            if (
                sink_take > 0
                and layer_cache._sink_k is not None
                and layer_cache._sink_v is not None
            )
            else None
        )
        q_end_snap = max(sink_take, snap_q_base + snap_n_blocks * g)
        tail_qk, tail_qv, tail_q_len, tail_res = _extract_kivi_tail(
            layer_cache, q_end_snap, end, m_hi
        )
        entries.append(
            {
                "__kv_kind__": "kivi_sliding_snapshot",
                **meta,
                "offset": int(end),
                "q_base_pos": int(snap_q_base),
                "n_blocks": int(snap_n_blocks),
                "sink_len": int(sink_take),
                "sinks": sinks,
                "qk": snap_qk,
                "qv": snap_qv,
                "tail_qk": tail_qk,
                "tail_qv": tail_qv,
                "tail_q_len": int(tail_q_len),
                "tail_res": tail_res,
            }
        )
    return entries


def _is_prefix_restorable(kv_blocks: Sequence[Sequence[Any]], block_size: int) -> bool:
    """Verify every layer in ``kv_blocks`` can be faithfully restored at ``len(kv_blocks) * block_size``."""
    if not kv_blocks:
        return True
    n_blocks = len(kv_blocks)
    total_tokens = n_blocks * block_size
    last_blk = kv_blocks[-1]
    if not isinstance(last_blk, (list, tuple)):
        return True

    for layer_idx, last_entry in enumerate(last_blk):
        if not isinstance(last_entry, dict):
            continue
        kind = last_entry.get("__kv_kind__")
        if kind == "sliding_unavailable":
            return False
        if kind in ("sliding_snapshot", "quantized_sliding_snapshot", "kivi_sliding_snapshot"):
            if int(last_entry.get("offset", -1)) != total_tokens:
                return False
            continue
        if kind in ("sliding_slice", "quantized_sliding_slice"):
            W = int(last_entry["max_size"])
            K = int(last_entry.get("keep", 0))
            need_start = max(K, total_tokens - (W - K)) if total_tokens > W else 0
            covered_from = total_tokens
            has_sinks = (K == 0) or (total_tokens <= W) or (last_entry.get("sinks") is not None)
            for j in range(n_blocks - 1, -1, -1):
                ej = kv_blocks[j][layer_idx]
                if (
                    isinstance(ej, dict)
                    and ej.get("__kv_kind__") == kind
                    and int(ej["end"]) == covered_from
                ):
                    if ej.get("sinks") is not None:
                        has_sinks = True
                    covered_from = int(ej["start"])
                    if covered_from <= need_start:
                        break
                else:
                    break
            if covered_from > need_start:
                return False
            if K > 0 and total_tokens > W and not has_sinks:
                b0 = kv_blocks[0][layer_idx]
                if not (
                    isinstance(b0, dict)
                    and b0.get("__kv_kind__") == kind
                    and int(b0.get("start", -1)) == 0
                ):
                    return False
        elif kind == "kivi_block":
            # Verify contiguous KIVI block deltas from block 0..n_blocks-1
            expected_m = 0
            for j in range(n_blocks):
                ej = kv_blocks[j][layer_idx]
                if not (isinstance(ej, dict) and ej.get("__kv_kind__") == "kivi_block"):
                    return False
                if int(ej.get("m_lo", -1)) != expected_m:
                    return False
                expected_m = int(ej.get("m_hi", -1))
    return True


def is_kv_blocks_compatible(
    kv_blocks: Sequence[Sequence[Any]],
    caches: Sequence[Any],
    block_size: int = 256,
) -> bool:
    """Return ``True`` iff ``kv_blocks`` can be losslessly restored into ``caches``."""
    if not kv_blocks or not caches:
        return False
    if len(kv_blocks[0]) != len(caches):
        return False
    if not _is_prefix_restorable(kv_blocks, block_size):
        return False

    last_blk = kv_blocks[-1]
    for layer_cache, entry in zip(caches, last_blk):
        if isinstance(layer_cache, KIVIRollbackKVCache):
            if not isinstance(entry, dict) or entry.get("__kv_kind__") not in (
                "kivi_block",
                "kivi_sliding_snapshot",
            ):
                return False
            if int(entry["bits"]) != layer_cache.kv_bits or int(entry["group_size"]) != layer_cache.kv_group_size:
                return False
            if layer_cache.max_size != entry.get("max_size"):
                return False
        elif isinstance(layer_cache, QuantizedRollbackKVCache):
            if layer_cache.max_size is None:
                if isinstance(entry, dict):
                    if entry.get("__kv_kind__") != "quantized_slice":
                        return False
                    if int(entry["bits"]) != layer_cache.bits or int(entry["group_size"]) != layer_cache.group_size:
                        return False
                elif not (isinstance(entry, tuple) and len(entry) >= 2 and isinstance(entry[0], tuple)):
                    return False
            else:
                if not isinstance(entry, dict) or entry.get("__kv_kind__") not in (
                    "quantized_sliding_slice",
                    "quantized_sliding_snapshot",
                ):
                    return False
                if int(entry["bits"]) != layer_cache.bits or int(entry["group_size"]) != layer_cache.group_size:
                    return False
                if int(entry["max_size"]) != layer_cache.max_size:
                    return False
        elif isinstance(layer_cache, (RollbackRotatingKVCache, RotatingKVCache)):
            if isinstance(entry, dict):
                if entry.get("__kv_kind__") not in ("sliding_slice", "sliding_snapshot"):
                    return False
                if int(entry["max_size"]) != layer_cache.max_size:
                    return False
            elif not (isinstance(entry, tuple) and len(entry) >= 2 and isinstance(entry[0], mx.array)):
                return False
        elif isinstance(layer_cache, (RollbackKVCache, KVCache)):
            if not (isinstance(entry, tuple) and len(entry) >= 2 and isinstance(entry[0], mx.array)):
                return False
    return True


def extract_kv_blocks_from_cache(
    prompt_cache: Sequence[Any],
    num_tokens: int,
    block_size: int = 256,
) -> list[list[Any]]:
    """Slice a multi-layer MLX KV cache list into ``num_tokens // block_size`` prefix blocks.

    Uses zero-copy MLX views (Copy-on-Write safe on subsequent cache mutation) to avoid
    duplicating multi-GB KV caches on cold prefill. Supports:
    - Full-attention FP16/BF16 caches (``KVCache``, ``RollbackKVCache``)
    - Hybrid sliding-window caches (``RollbackRotatingKVCache``, ``RotatingKVCache``) with exact
      trailing window slices / boundary snapshots past ``max_size``
    - Quantized caches (``QuantizedRollbackKVCache``, both full and sliding)
    - KIVI asymmetric compressed caches (``KIVIRollbackKVCache``, both full and sliding)
    """
    n_blocks = num_tokens // block_size
    if n_blocks <= 0 or not prompt_cache:
        return []

    def _slice_tensor_or_tuple(obj: Any, start: int, end: int) -> Any:
        if isinstance(obj, mx.array):
            return obj[..., start:end, :]
        if isinstance(obj, tuple):
            return tuple(_slice_tensor_or_tuple(x, start, end) for x in obj)
        return obj

    per_layer_entries: list[list[Any]] = []
    for layer_cache in prompt_cache:
        # 1. KIVI asymmetric compressed KV cache (full or sliding)
        if isinstance(layer_cache, KIVIRollbackKVCache):
            kivi_entries = _extract_kivi_layer_entries(layer_cache, n_blocks, block_size)
            if kivi_entries is None:
                return []
            per_layer_entries.append(kivi_entries)
            continue

        # 2. QuantizedRollbackKVCache (full or sliding)
        if isinstance(layer_cache, QuantizedRollbackKVCache):
            if layer_cache.max_size is not None:
                q_entries = _extract_sliding_layer_entries(layer_cache, n_blocks, block_size)
                if q_entries is None:
                    return []
                per_layer_entries.append(q_entries)
                continue
            if (
                layer_cache.keys is None
                or layer_cache.values is None
                or int(layer_cache.offset) < n_blocks * block_size
            ):
                return []
            q_full: list[dict[str, Any]] = []
            for b_idx in range(n_blocks):
                start = b_idx * block_size
                end = start + block_size
                q_full.append(
                    {
                        "__kv_kind__": "quantized_slice",
                        "keys": _slice_tensor_or_tuple(layer_cache.keys, start, end),
                        "values": _slice_tensor_or_tuple(layer_cache.values, start, end),
                        "bits": int(layer_cache.bits),
                        "group_size": int(layer_cache.group_size),
                    }
                )
            per_layer_entries.append(q_full)
            continue

        # 3. Unquantized sliding-window KV cache (RollbackRotatingKVCache / RotatingKVCache)
        if isinstance(layer_cache, (RollbackRotatingKVCache, RotatingKVCache)):
            s_entries = _extract_sliding_layer_entries(layer_cache, n_blocks, block_size)
            if s_entries is None:
                return []
            per_layer_entries.append(s_entries)
            continue

        # 4. Full-attention unquantized KV cache (KVCache / RollbackKVCache / generic duck-typed)
        keys = getattr(layer_cache, "keys", None)
        values = getattr(layer_cache, "values", None)
        if keys is None or values is None:
            st = getattr(layer_cache, "state", None)
            if (
                st is not None
                and len(st) >= 2
                and isinstance(st[0], (mx.array, tuple))
                and isinstance(st[1], (mx.array, tuple))
            ):
                keys, values = st[0], st[1]
        if keys is None or values is None:
            return []
        if _len_axis2(keys) < n_blocks * block_size:
            return []
        full_entries: list[tuple[Any, Any]] = []
        for b_idx in range(n_blocks):
            start = b_idx * block_size
            end = start + block_size
            full_entries.append(
                (
                    _slice_tensor_or_tuple(keys, start, end),
                    _slice_tensor_or_tuple(values, start, end),
                )
            )
        per_layer_entries.append(full_entries)

    # Transpose [num_layers][n_blocks] -> [n_blocks][num_layers]
    return [
        [per_layer_entries[layer_idx][b_idx] for layer_idx in range(len(prompt_cache))]
        for b_idx in range(n_blocks)
    ]


def _assemble_sliding_window(
    kv_blocks: Sequence[Sequence[Any]],
    layer_idx: int,
    total_tokens: int,
    max_size: int,
    keep: int,
) -> tuple[Any, Any]:
    """Assemble exact chronological trailing ``min(total_tokens, max_size)`` ``(keys, values)``."""
    last_entry = kv_blocks[-1][layer_idx]
    if isinstance(last_entry, dict):
        kind = last_entry.get("__kv_kind__")
        if kind in ("sliding_snapshot", "quantized_sliding_snapshot"):
            return clone_kv_state(last_entry["keys"]), clone_kv_state(last_entry["values"])
        if kind in ("sliding_slice", "quantized_sliding_slice"):
            need_start = max(keep, total_tokens - (max_size - keep)) if total_tokens > max_size else 0
            covered_from = total_tokens
            slice_k: list[Any] = []
            slice_v: list[Any] = []
            sinks_kv: tuple[Any, Any] | None = None
            for j in range(len(kv_blocks) - 1, -1, -1):
                ej = kv_blocks[j][layer_idx]
                if not (isinstance(ej, dict) and ej.get("__kv_kind__") == kind and int(ej["end"]) == covered_from):
                    break
                slice_k.append(ej["keys"])
                slice_v.append(ej["values"])
                if sinks_kv is None and ej.get("sinks") is not None:
                    sinks_kv = ej["sinks"]
                covered_from = int(ej["start"])
                if covered_from <= need_start:
                    break
            if covered_from > need_start:
                raise ValueError(
                    f"Incomplete sliding window for layer {layer_idx}: "
                    f"needed from {need_start}, only covered from {covered_from}."
                )
            slice_k.reverse()
            slice_v.reverse()
            cat_k = _concat_kv_items(slice_k)
            cat_v = _concat_kv_items(slice_v)
            trim_front = need_start - covered_from
            if trim_front > 0:
                cat_k = _slice_axis2(cat_k, trim_front, None)
                cat_v = _slice_axis2(cat_v, trim_front, None)
            if total_tokens > max_size and keep > 0:
                if sinks_kv is None:
                    b0 = kv_blocks[0][layer_idx]
                    if isinstance(b0, dict) and int(b0.get("start", -1)) == 0:
                        sinks_kv = (_slice_axis2(b0["keys"], 0, keep), _slice_axis2(b0["values"], 0, keep))
                    else:
                        raise ValueError(f"Missing keep={keep} sinks for sliding layer {layer_idx}.")
                cat_k = _concat_kv_items([clone_kv_state(sinks_kv[0]), cat_k])
                cat_v = _concat_kv_items([clone_kv_state(sinks_kv[1]), cat_v])
            return cat_k, cat_v
        raise ValueError(f"Unsupported sliding layer entry kind: {kind!r}")

    # Legacy plain (k, v) blocks
    cat_k = _concat_kv_items([blk[layer_idx][0] for blk in kv_blocks])
    cat_v = _concat_kv_items([blk[layer_idx][1] for blk in kv_blocks])
    if total_tokens <= max_size:
        return cat_k, cat_v
    if keep > 0:
        sk = _slice_axis2(cat_k, 0, keep)
        sv = _slice_axis2(cat_v, 0, keep)
        tk = _slice_axis2(cat_k, total_tokens - (max_size - keep), total_tokens)
        tv = _slice_axis2(cat_v, total_tokens - (max_size - keep), total_tokens)
        return _concat_kv_items([sk, tk]), _concat_kv_items([sv, tv])
    return (
        _slice_axis2(cat_k, total_tokens - max_size, total_tokens),
        _slice_axis2(cat_v, total_tokens - max_size, total_tokens),
    )


def _restore_kivi_layer(
    layer_cache: KIVIRollbackKVCache,
    kv_blocks: Sequence[Sequence[Any]],
    layer_idx: int,
    total_tokens: int,
) -> list[Any]:
    """Restore a ``KIVIRollbackKVCache`` (full or sliding) from extracted KIVI blocks."""
    last_entry = kv_blocks[-1][layer_idx]
    if not isinstance(last_entry, dict):
        raise ValueError(f"Expected KIVI dict entry for layer {layer_idx}, got {type(last_entry)!r}")
    kind = last_entry.get("__kv_kind__")
    if kind not in ("kivi_block", "kivi_sliding_snapshot"):
        raise ValueError(f"Incompatible entry kind {kind!r} for KIVIRollbackKVCache")

    target_dtype = _MLX_DTYPE_BY_NAME.get(str(last_entry["dtype"]), mx.float16)
    g = int(last_entry["group_size"])
    bits = int(last_entry["bits"])
    v_gs = int(last_entry["v_group_size"])

    layer_cache.kv_bits = bits
    layer_cache.kv_group_size = g
    layer_cache.residual_window = int(last_entry["residual_window"])
    layer_cache.n_sinks = int(last_entry["n_sinks"])
    layer_cache._dtype = target_dtype
    layer_cache._batch_size = int(last_entry["batch_size"])
    layer_cache._n_kv_heads = int(last_entry["n_kv_heads"])
    layer_cache._k_dim = int(last_entry["k_dim"])
    layer_cache._v_dim = int(last_entry["v_dim"])
    layer_cache._v_group_size = v_gs
    layer_cache._prompt_pad_lens = None
    layer_cache._left_padding = None
    layer_cache._padded_sink_k = None
    layer_cache._padded_sink_v = None

    eval_items: list[Any] = []

    if kind == "kivi_sliding_snapshot":
        sinks = last_entry.get("sinks")
        if sinks is not None:
            layer_cache._sink_k = sinks[0][:]
            layer_cache._sink_v = sinks[1][:]
            layer_cache._sink_len = int(last_entry["sink_len"])
            eval_items.extend([layer_cache._sink_k, layer_cache._sink_v])
        else:
            layer_cache._sink_k = None
            layer_cache._sink_v = None
            layer_cache._sink_len = 0

        layer_cache._q_base_pos = int(last_entry["q_base_pos"])
        layer_cache._n_blocks = int(last_entry["n_blocks"])
        if layer_cache._n_blocks > 0 and last_entry.get("qk") is not None:
            layer_cache._qk = clone_kv_state(last_entry["qk"])
            layer_cache._qv = clone_kv_state(last_entry["qv"])
            eval_items.extend([layer_cache._qk, layer_cache._qv])
        else:
            layer_cache._qk = None
            layer_cache._qv = None
    else:
        b0 = kv_blocks[0][layer_idx]
        sinks = b0.get("sinks")
        if sinks is not None:
            layer_cache._sink_k = sinks[0][:]
            layer_cache._sink_v = sinks[1][:]
            layer_cache._sink_len = int(b0["sink_len"])
            eval_items.extend([layer_cache._sink_k, layer_cache._sink_v])
        else:
            layer_cache._sink_k = None
            layer_cache._sink_v = None
            layer_cache._sink_len = 0

        layer_cache._q_base_pos = int(b0["q_base_pos"])
        qk_parts: list[Any] = []
        qv_parts: list[Any] = []
        total_m = 0
        for blk in kv_blocks:
            eb = blk[layer_idx]
            if eb.get("qk_delta") is not None and eb.get("qv_delta") is not None:
                qk_parts.append(eb["qk_delta"])
                qv_parts.append(eb["qv_delta"])
                total_m += int(eb["m_hi"]) - int(eb["m_lo"])
        layer_cache._n_blocks = total_m
        if total_m > 0:
            # Concatenate K blocks along axis 2 (block index), V tokens along axis 2 (token index)
            if len(qk_parts) == 1:
                layer_cache._qk = clone_kv_state(qk_parts[0])
                layer_cache._qv = clone_kv_state(qv_parts[0])
            else:
                layer_cache._qk = tuple(
                    mx.concatenate([p[j] for p in qk_parts], axis=2) for j in range(3)
                )
                layer_cache._qv = tuple(
                    mx.concatenate([p[j] for p in qv_parts], axis=2) for j in range(3)
                )
            eval_items.extend([layer_cache._qk, layer_cache._qv])
        else:
            layer_cache._qk = None
            layer_cache._qv = None

    # Reconstruct exact FP16 residual tail from final block
    res_k_parts: list[mx.array] = []
    res_v_parts: list[mx.array] = []
    tail_qk = last_entry.get("tail_qk")
    tail_qv = last_entry.get("tail_qv")
    tail_q_len = int(last_entry.get("tail_q_len", 0))
    if tail_qk is not None and tail_qv is not None and tail_q_len > 0:
        k_t_deq = mx.dequantize(tail_qk[0], tail_qk[1], tail_qk[2], group_size=g, bits=bits)
        B, H, M_sub, D_k, _ = k_t_deq.shape
        k_deq = k_t_deq.transpose(0, 1, 2, 4, 3).reshape(B, H, M_sub * g, D_k)[:, :, :tail_q_len, :]
        v_deq = mx.dequantize(
            tail_qv[0], tail_qv[1], tail_qv[2], group_size=v_gs, bits=bits
        )[:, :, :tail_q_len, :]
        if k_deq.dtype != target_dtype:
            k_deq = k_deq.astype(target_dtype)
        if v_deq.dtype != target_dtype:
            v_deq = v_deq.astype(target_dtype)
        res_k_parts.append(k_deq)
        res_v_parts.append(v_deq)

    tail_res = last_entry.get("tail_res")
    if tail_res is not None:
        res_k_parts.append(tail_res[0][:])
        res_v_parts.append(tail_res[1][:])

    q_end_pos = max(layer_cache._sink_len, layer_cache._q_base_pos + layer_cache._n_blocks * g)
    if res_k_parts:
        layer_cache._res_buf_k = (
            res_k_parts[0] if len(res_k_parts) == 1 else mx.concatenate(res_k_parts, axis=2)
        )
        layer_cache._res_buf_v = (
            res_v_parts[0] if len(res_v_parts) == 1 else mx.concatenate(res_v_parts, axis=2)
        )
        layer_cache._res_start = q_end_pos
        eval_items.extend([layer_cache._res_buf_k, layer_cache._res_buf_v])
    else:
        layer_cache._res_buf_k = None
        layer_cache._res_buf_v = None
        layer_cache._res_start = total_tokens

    layer_cache._seq_len = total_tokens
    layer_cache.offset = total_tokens
    return eval_items


def restore_cache_from_kv_blocks(
    kv_blocks: Sequence[Sequence[Any]],
    cache_factory: Callable[[], list[Any]],
    block_size: int = 256,
) -> list[Any]:
    """Reassemble matched KV blocks into a fresh per-layer MLX cache list with exact offsets.

    Faithfully restores:
    - Global full-attention layers (``KVCache``, ``RollbackKVCache``)
    - Sliding-window layers (``RollbackRotatingKVCache``, ``RotatingKVCache``) with exact trailing
      ``min(total_tokens, max_size)`` keys/values, ``offset = total_tokens``, and canonical ring ``_idx``
    - Quantized layers (``QuantizedRollbackKVCache``, both full and sliding)
    - KIVI asymmetric compressed layers (``KIVIRollbackKVCache``, both full and sliding)

    Evaluates restored arrays in <=8-layer batches to cap intermediate Metal peak memory.
    """
    caches = cache_factory()
    if not kv_blocks or not caches:
        return caches

    total_tokens = len(kv_blocks) * block_size
    eval_batch: list[Any] = []

    for layer_idx, layer_cache in enumerate(caches):
        # 1. KIVI asymmetric compressed KV cache
        if isinstance(layer_cache, KIVIRollbackKVCache):
            eval_batch.extend(_restore_kivi_layer(layer_cache, kv_blocks, layer_idx, total_tokens))

        # 2. QuantizedRollbackKVCache (full or sliding)
        elif isinstance(layer_cache, QuantizedRollbackKVCache):
            if layer_cache.max_size is None:
                first_e = kv_blocks[0][layer_idx]
                if isinstance(first_e, dict):
                    layer_keys = _concat_kv_items([blk[layer_idx]["keys"] for blk in kv_blocks])
                    layer_vals = _concat_kv_items([blk[layer_idx]["values"] for blk in kv_blocks])
                else:
                    layer_keys = _concat_kv_items([blk[layer_idx][0] for blk in kv_blocks])
                    layer_vals = _concat_kv_items([blk[layer_idx][1] for blk in kv_blocks])
                layer_cache.keys = layer_keys
                layer_cache.values = layer_vals
                layer_cache.offset = total_tokens
                layer_cache._max_written = total_tokens
                layer_cache._idx = total_tokens
                eval_batch.extend([layer_keys, layer_vals])
            else:
                W = layer_cache.max_size
                K = layer_cache.keep
                win_k, win_v = _assemble_sliding_window(kv_blocks, layer_idx, total_tokens, W, K)
                layer_cache._ensure_capacity(win_k, win_v, total_tokens, 0)
                if total_tokens <= W:
                    layer_cache.keys = layer_cache._write_qtuple(layer_cache.keys, win_k, 0)
                    layer_cache.values = layer_cache._write_qtuple(layer_cache.values, win_v, 0)
                elif K > 0:
                    layer_cache.keys = layer_cache._write_qtuple(
                        layer_cache.keys, _slice_axis2(win_k, 0, K), 0
                    )
                    layer_cache.values = layer_cache._write_qtuple(
                        layer_cache.values, _slice_axis2(win_v, 0, K), 0
                    )
                    tail_start = total_tokens - (W - K)
                    layer_cache.keys = layer_cache._write_qtuple(
                        layer_cache.keys, _slice_axis2(win_k, K, None), tail_start
                    )
                    layer_cache.values = layer_cache._write_qtuple(
                        layer_cache.values, _slice_axis2(win_v, K, None), tail_start
                    )
                else:
                    tail_start = total_tokens - W
                    layer_cache.keys = layer_cache._write_qtuple(layer_cache.keys, win_k, tail_start)
                    layer_cache.values = layer_cache._write_qtuple(layer_cache.values, win_v, tail_start)
                layer_cache.offset = total_tokens
                layer_cache._max_written = total_tokens
                layer_cache._idx = layer_cache._slot_for_pos(total_tokens)
                eval_batch.extend([layer_cache.keys, layer_cache.values])

        # 3. RollbackRotatingKVCache (sliding-window ring buffer with exact canonical slots)
        elif isinstance(layer_cache, RollbackRotatingKVCache):
            W = layer_cache.max_size
            K = layer_cache.keep
            win_k, win_v = _assemble_sliding_window(kv_blocks, layer_idx, total_tokens, W, K)
            B, H, _, k_dim = win_k.shape
            v_dim = win_v.shape[3]
            layer_cache._ensure_capacity(B, H, total_tokens, k_dim, v_dim, win_k.dtype, win_v.dtype)
            cap = layer_cache.capacity
            rcap = layer_cache._ring_cap
            if total_tokens <= W:
                layer_cache.keys = _write_ring_4d(layer_cache.keys, win_k, 0, K, rcap, cap)
                layer_cache.values = _write_ring_4d(layer_cache.values, win_v, 0, K, rcap, cap)
            elif K > 0:
                layer_cache.keys = _write_ring_4d(layer_cache.keys, win_k[:, :, :K, :], 0, K, rcap, cap)
                layer_cache.values = _write_ring_4d(layer_cache.values, win_v[:, :, :K, :], 0, K, rcap, cap)
                tail_start = total_tokens - (W - K)
                layer_cache.keys = _write_ring_4d(
                    layer_cache.keys, win_k[:, :, K:, :], tail_start, K, rcap, cap
                )
                layer_cache.values = _write_ring_4d(
                    layer_cache.values, win_v[:, :, K:, :], tail_start, K, rcap, cap
                )
            else:
                tail_start = total_tokens - W
                layer_cache.keys = _write_ring_4d(layer_cache.keys, win_k, tail_start, K, rcap, cap)
                layer_cache.values = _write_ring_4d(layer_cache.values, win_v, tail_start, K, rcap, cap)
            layer_cache.offset = total_tokens
            layer_cache._max_written = total_tokens
            layer_cache._idx = layer_cache._slot_for_pos(total_tokens)
            eval_batch.extend([layer_cache.keys, layer_cache.values])

        # 4. Upstream mlx_lm RotatingKVCache
        elif isinstance(layer_cache, RotatingKVCache):
            W = layer_cache.max_size
            K = layer_cache.keep
            win_k, win_v = _assemble_sliding_window(kv_blocks, layer_idx, total_tokens, W, K)
            layer_cache.keys = win_k[:]
            layer_cache.values = win_v[:]
            layer_cache.offset = total_tokens
            layer_cache._idx = int(win_k.shape[2])
            eval_batch.extend([layer_cache.keys, layer_cache.values])

        # 5. Full-attention unquantized cache (KVCache / RollbackKVCache / duck-typed)
        else:
            layer_keys = _concat_kv_items([blk[layer_idx][0] for blk in kv_blocks])
            layer_vals = _concat_kv_items([blk[layer_idx][1] for blk in kv_blocks])
            if hasattr(layer_cache, "state"):
                layer_cache.state = (layer_keys, layer_vals, total_tokens)
            else:
                layer_cache.keys = layer_keys
                layer_cache.values = layer_vals
                layer_cache.offset = total_tokens
            eval_batch.extend([layer_keys, layer_vals])

        # Flush in small <=8-layer batches to cap intermediate Metal concatenation peak memory
        if (layer_idx + 1) % 8 == 0 and eval_batch:
            eval_kv_state(eval_batch)
            eval_batch.clear()

    if eval_batch:
        eval_kv_state(eval_batch)
    return caches


@dataclass
class PrefixMatch:
    """Result of matching a prompt token sequence against ``RadixPrefixCache``."""

    matched_tokens: int
    block_hashes: list[str]
    kv_blocks: list[Any]
    tier: str  # "ram" | "ssd" | "mixed" | "miss"
    prompt_tokens: int = 0
    ram_matched_blocks: int = 0
    ssd_matched_blocks: int = 0

    @property
    def hit_rate(self) -> float:
        if self.prompt_tokens <= 0:
            return 0.0
        return self.matched_tokens / self.prompt_tokens


@dataclass
class KVBranchHandle:
    """Handle for an isolated ReFold/FoldGRPO Copy-on-Write KV subtask branch."""

    branch_id: str
    parent_token_ids: list[int]
    parent_matched_tokens: int
    pinned_node_ids: list[int] = field(default_factory=list)
    branch_blocks: list[Any] = field(default_factory=list)
    created_at: float = field(default_factory=time.monotonic)
    dropped: bool = False
    parent_snapshot: Any = None
    pinned_block_hashes: list[str] = field(default_factory=list)
    branch_bytes: int = 0


@dataclass(frozen=True)
class BranchDropStats:
    """Telemetry returned when a Copy-on-Write KV subtask branch is dropped."""

    branch_id: str
    parent_tokens_reused: int
    branch_blocks_dropped: int
    branch_bytes_reclaimed: int
    parent_blocks_intact: bool
    duration_ms: float


@dataclass
class _RamEntry:
    block_hash: str
    kv_block: Any
    nbytes: int
    last_access: float = field(default_factory=time.monotonic)
    view_group: int = 0
    is_compressed: bool = False
    has_sliding: bool = False
    parent_hash: str = _ROOT_HASH
    node_id: int = 0
    pin_count: int = 0


@dataclass
class _SsdEntry:
    block_hash: str
    path: Path
    compressed_bytes: int
    ram_bytes: int
    last_access: float = field(default_factory=time.monotonic)
    is_compressed: bool = False
    has_sliding: bool = False
    node_id: int = 0
    pin_count: int = 0


class RadixPrefixCache:
    """Two-tier block-hashed Prefix KV Cache (Hot Unified RAM + Capped zstd NVMe SSD)."""

    def __init__(
        self,
        block_size: int = 256,
        max_ram_bytes: int = 4 * 1024**3,
        cold_dir: str | Path | None = DEFAULT_KV_SSD_DIR,
        max_ssd_bytes: int = int(MAX_COLD_KV_SSD_GIB * 1024**3),
        min_free_disk_gib: float = MIN_FREE_DISK_GIB,
        zstd_level: int = 3,
    ) -> None:
        if block_size <= 0:
            raise ValueError(f"block_size must be > 0, got {block_size}")
        self.block_size = int(block_size)
        self.max_ram_bytes = max(int(max_ram_bytes), 0)
        self.cold_dir: Path | None = Path(cold_dir).expanduser() if cold_dir is not None else None
        self.max_ssd_bytes = max(int(max_ssd_bytes), 0)
        self.min_free_disk_gib = float(min_free_disk_gib)
        self.zstd_level = int(zstd_level)

        self._lock = threading.RLock()
        self._ram: OrderedDict[str, _RamEntry] = OrderedDict()
        self._ssd: OrderedDict[str, _SsdEntry] = OrderedDict()
        self._ram_bytes = 0
        self._ssd_bytes = 0
        self._next_view_group = 1
        self._view_group_initial: dict[int, int] = {}
        self._view_group_live: dict[int, set[str]] = {}
        self._next_node_id = 1
        self._ram_children: dict[str, set[str]] = {}
        self._active_branches: dict[str, KVBranchHandle] = {}
        self._branch_recorded_counts: dict[str, int] = {}
        self._dropped_branches: OrderedDict[str, int] = OrderedDict()

        # Telemetry counters
        self._block_hits = 0
        self._block_misses = 0
        self._ram_hits = 0
        self._ssd_hits = 0
        self._token_hits = 0
        self._token_total = 0
        self._requests = 0
        self._last_request_hit_rate = 0.0
        self._evictions_to_ssd = 0
        self._ssd_evictions = 0
        self._ssd_skipped_disk_guard = 0
        self._total_branches_opened = 0
        self._total_branches_dropped = 0
        self._total_branch_bytes_reclaimed = 0

        if self.cold_dir is not None and self.max_ssd_bytes > 0:
            self.cold_dir.mkdir(parents=True, exist_ok=True)
            self._index_existing_cold_files()

    def _alloc_node_id(self) -> int:
        nid = self._next_node_id
        self._next_node_id += 1
        return nid

    def _register_ram_edge(self, block_hash: str, parent_hash: str) -> None:
        if parent_hash and parent_hash != _ROOT_HASH:
            self._ram_children.setdefault(parent_hash, set()).add(block_hash)

    def _unregister_ram_edge(self, block_hash: str, parent_hash: str) -> None:
        if parent_hash and parent_hash != _ROOT_HASH:
            children = self._ram_children.get(parent_hash)
            if children is not None:
                children.discard(block_hash)
                if not children:
                    self._ram_children.pop(parent_hash, None)

    def _select_ram_eviction_victim(self) -> str | None:
        """Select LRU unpinned leaf block in Tier-1 RAM (never evicts nodes with ``pin_count > 0``)."""
        fallback_unpinned: str | None = None
        for bhash, entry in self._ram.items():
            if entry.pin_count > 0:
                continue
            if not self._ram_children.get(bhash):
                return bhash
            if fallback_unpinned is None:
                fallback_unpinned = bhash
        return fallback_unpinned

    def _index_existing_cold_files(self) -> None:
        """Index any pre-existing ``*.npz.zst`` files in ``cold_dir`` and enforce cap."""
        if self.cold_dir is None or not self.cold_dir.exists():
            return
        files = sorted(
            self.cold_dir.glob("*.npz.zst"),
            key=lambda p: p.stat().st_mtime if p.exists() else 0.0,
        )
        for fpath in files:
            try:
                sz = fpath.stat().st_size
            except OSError:
                continue
            bhash = fpath.name[: -len(".npz.zst")]
            self._ssd[bhash] = _SsdEntry(
                block_hash=bhash,
                path=fpath,
                compressed_bytes=sz,
                ram_bytes=0,
                node_id=self._alloc_node_id(),
            )
            self._ssd_bytes += sz
        self._enforce_ssd_budget(incoming_bytes=0)

    def _ssd_path(self, block_hash: str) -> Path:
        assert self.cold_dir is not None
        return self.cold_dir / f"{block_hash}.npz.zst"

    def _enforce_ssd_budget(self, incoming_bytes: int) -> bool:
        """Evict unpinned LRU Tier-2 SSD files until ``self._ssd_bytes + incoming_bytes <= max_ssd_bytes``."""
        if self.cold_dir is None or self.max_ssd_bytes <= 0:
            return False
        if incoming_bytes > self.max_ssd_bytes:
            return False
        while self._ssd and (self._ssd_bytes + incoming_bytes > self.max_ssd_bytes):
            victim_hash: str | None = None
            for bhash, entry in self._ssd.items():
                if entry.pin_count == 0:
                    victim_hash = bhash
                    break
            if victim_hash is None:
                return False
            oldest = self._ssd.pop(victim_hash)
            self._ssd_bytes = max(0, self._ssd_bytes - oldest.compressed_bytes)
            try:
                oldest.path.unlink(missing_ok=True)
            except OSError:
                pass
            self._ssd_evictions += 1
        return (self._ssd_bytes + incoming_bytes) <= self.max_ssd_bytes

    def _persist_to_ssd(self, block_hash: str, kv_block: Any, ram_nbytes: int) -> bool:
        """Compress and atomically write a KV block to Tier-2 NVMe SSD under strict disk guards."""
        if self.cold_dir is None or self.max_ssd_bytes <= 0:
            return False
        is_comp = _is_compressed_kv_block(kv_block)
        has_slid = _has_sliding_layer_entry(kv_block)
        if block_hash in self._ssd and self._ssd[block_hash].is_compressed == is_comp:
            self._ssd.move_to_end(block_hash)
            self._ssd[block_hash].last_access = time.monotonic()
            self._ssd[block_hash].has_sliding = has_slid
            return True
        if block_hash in self._ssd:
            old_ssd = self._ssd.pop(block_hash)
            self._ssd_bytes = max(0, self._ssd_bytes - old_ssd.compressed_bytes)
            try:
                old_ssd.path.unlink(missing_ok=True)
            except OSError:
                pass

        self.cold_dir.mkdir(parents=True, exist_ok=True)
        payload = serialize_kv_block_zstd(kv_block, compression_level=self.zstd_level)
        comp_bytes = len(payload)

        if comp_bytes > self.max_ssd_bytes:
            return False

        # Disk safety reserve check (protects Macintosh HD free space)
        free_gib = disk_free_gib(str(self.cold_dir))
        if (free_gib - (comp_bytes / (1024**3))) < self.min_free_disk_gib:
            self._ssd_skipped_disk_guard += 1
            return False

        if not self._enforce_ssd_budget(incoming_bytes=comp_bytes):
            return False

        target = self._ssd_path(block_hash)
        tmp = self.cold_dir / f".{block_hash}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            tmp.write_bytes(payload)
            os.replace(tmp, target)
        except OSError:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            return False

        self._ssd[block_hash] = _SsdEntry(
            block_hash=block_hash,
            path=target,
            compressed_bytes=comp_bytes,
            ram_bytes=ram_nbytes,
            is_compressed=is_comp,
            has_sliding=has_slid,
            node_id=self._alloc_node_id(),
        )
        self._ssd_bytes += comp_bytes
        self._evictions_to_ssd += 1
        return True

    def _load_from_ssd(self, block_hash: str) -> Any | None:
        entry = self._ssd.get(block_hash)
        if entry is None:
            return None
        if not entry.path.exists():
            self._ssd.pop(block_hash, None)
            self._ssd_bytes = max(0, self._ssd_bytes - entry.compressed_bytes)
            return None
        try:
            payload = entry.path.read_bytes()
            restored = deserialize_kv_block_zstd(payload)
        except (OSError, ValueError, KeyError, zstd.ZstdError):
            self._ssd.pop(block_hash, None)
            self._ssd_bytes = max(0, self._ssd_bytes - entry.compressed_bytes)
            try:
                entry.path.unlink(missing_ok=True)
            except OSError:
                pass
            return None
        self._ssd.move_to_end(block_hash)
        entry.last_access = time.monotonic()
        entry.is_compressed = _is_compressed_kv_block(restored)
        entry.has_sliding = _has_sliding_layer_entry(restored)
        return restored

    def _release_view_group_member(self, block_hash: str, group_id: int) -> None:
        """Detach evicted block from its shared view group; compact remaining blocks if >50% evicted."""
        if group_id <= 0:
            return
        members = self._view_group_live.get(group_id)
        if not members:
            return
        members.discard(block_hash)
        if not members:
            self._view_group_live.pop(group_id, None)
            self._view_group_initial.pop(group_id, None)
            return
        orig_n = self._view_group_initial.get(group_id, 0)
        if orig_n >= 2 and len(members) * 2 <= orig_n:
            # Compact remaining hot blocks to release the oversized parent prefill buffer
            for rem_hash in list(members):
                rem = self._ram.get(rem_hash)
                if rem is not None and rem.view_group == group_id:
                    compacted = _compact_kv_state(rem.kv_block)
                    eval_kv_state(compacted)
                    rem.kv_block = compacted
                    rem.view_group = 0
            self._view_group_live.pop(group_id, None)
            self._view_group_initial.pop(group_id, None)

    def _insert_ram_entry(
        self,
        block_hash: str,
        kv_block: Any,
        *,
        view_group: int = 0,
        parent_hash: str = _ROOT_HASH,
    ) -> None:
        """Insert a CoW-isolated snapshot into Tier 1 RAM, evicting unpinned LRU leaf entries to Tier 2 SSD."""
        existing = self._ram.get(block_hash)
        if existing is not None:
            if parent_hash != _ROOT_HASH and existing.parent_hash == _ROOT_HASH:
                existing.parent_hash = parent_hash
                self._register_ram_edge(block_hash, parent_hash)
            # Never downgrade an existing hybrid/compressed block (e.g. overwriting valid sliding
            # slices/snapshots with sliding_unavailable, or overwriting KIVI FP16 tail_res with
            # quantized tail_qk) when both share the same compression family.
            if _block_compression_family(existing.kv_block) == _block_compression_family(kv_block):
                if _sliding_valid_count(kv_block) <= _sliding_valid_count(existing.kv_block) and (
                    existing.has_sliding or _has_sliding_layer_entry(kv_block) or existing.is_compressed
                ):
                    self._ram.move_to_end(block_hash)
                    existing.last_access = time.monotonic()
                    return

        snapshot = clone_kv_state(kv_block)
        eval_kv_state(snapshot)
        nbytes = kv_block_nbytes(snapshot)
        is_comp = _is_compressed_kv_block(snapshot)
        has_slid = _has_sliding_layer_entry(snapshot)

        preserved_pin_count = 0
        preserved_node_id = 0
        effective_parent = parent_hash
        if block_hash in self._ram:
            popped = self._ram.pop(block_hash)
            preserved_pin_count = popped.pin_count
            preserved_node_id = popped.node_id
            if effective_parent == _ROOT_HASH:
                effective_parent = popped.parent_hash
            self._ram_bytes = max(0, self._ram_bytes - popped.nbytes)
            self._unregister_ram_edge(block_hash, popped.parent_hash)
            self._release_view_group_member(block_hash, popped.view_group)

        # If block alone exceeds RAM budget (and is not pinned), persist directly to Tier 2 SSD
        if preserved_pin_count == 0 and (self.max_ram_bytes <= 0 or nbytes > self.max_ram_bytes):
            self._persist_to_ssd(block_hash, snapshot, nbytes)
            return

        # Evict unpinned LRU leaf Tier-1 blocks to Tier-2 SSD until room is available
        while self._ram and (self._ram_bytes + nbytes > self.max_ram_bytes):
            victim_hash = self._select_ram_eviction_victim()
            if victim_hash is None:
                # All resident RAM blocks are pinned by active branches: never evict them!
                if preserved_pin_count == 0:
                    self._persist_to_ssd(block_hash, snapshot, nbytes)
                    return
                break
            ev_entry = self._ram.pop(victim_hash)
            self._ram_bytes = max(0, self._ram_bytes - ev_entry.nbytes)
            self._unregister_ram_edge(victim_hash, ev_entry.parent_hash)
            self._release_view_group_member(victim_hash, ev_entry.view_group)
            self._persist_to_ssd(victim_hash, ev_entry.kv_block, ev_entry.nbytes)

        self._ram[block_hash] = _RamEntry(
            block_hash=block_hash,
            kv_block=snapshot,
            nbytes=nbytes,
            view_group=view_group,
            is_compressed=is_comp,
            has_sliding=has_slid,
            parent_hash=effective_parent,
            node_id=preserved_node_id or self._alloc_node_id(),
            pin_count=preserved_pin_count,
        )
        self._ram_bytes += nbytes
        self._register_ram_edge(block_hash, effective_parent)
        if view_group > 0:
            self._view_group_live.setdefault(view_group, set()).add(block_hash)

    def offload_to_ssd(self, block_hash: str) -> bool:
        """Explicitly offload a hot unpinned Tier-1 RAM block to Tier-2 NVMe SSD."""
        with self._lock:
            entry = self._ram.get(block_hash)
            if entry is None:
                return block_hash in self._ssd
            if entry.pin_count > 0:
                return False
            self._ram.pop(block_hash)
            self._ram_bytes = max(0, self._ram_bytes - entry.nbytes)
            self._unregister_ram_edge(block_hash, entry.parent_hash)
            self._release_view_group_member(block_hash, entry.view_group)
            return self._persist_to_ssd(block_hash, entry.kv_block, entry.nbytes)

    def insert_prefix(self, token_ids: Sequence[int], kv_blocks: Sequence[Any]) -> list[str]:
        """Insert KV blocks for the complete prefix blocks of ``token_ids``.

        ``kv_blocks`` must have length ``<= len(token_ids) // block_size``.
        Each stored block is detached via ``clone_kv_state`` so caller mutations cannot corrupt it.
        """
        hashes = compute_block_hashes(token_ids, self.block_size)
        if len(kv_blocks) > len(hashes):
            raise ValueError(
                f"Got {len(kv_blocks)} kv_blocks for {len(token_ids)} tokens "
                f"(only {len(hashes)} full blocks of size {self.block_size})"
            )
        inserted: list[str] = []
        with self._lock:
            group_id = 0
            if len(kv_blocks) >= 2:
                group_id = self._next_view_group
                self._next_view_group += 1
                self._view_group_initial[group_id] = len(kv_blocks)
            prev_hash = _ROOT_HASH
            for bhash, blk in zip(hashes, kv_blocks):
                self._insert_ram_entry(bhash, blk, view_group=group_id, parent_hash=prev_hash)
                inserted.append(bhash)
                prev_hash = bhash
        return inserted

    def match_prefix(self, token_ids: Sequence[int]) -> PrefixMatch:
        """Find longest contiguous cached prefix match across Tier 1 (RAM) and Tier 2 (SSD).

        Returned ``kv_blocks`` are Copy-on-Write isolated clones safe for immediate in-place
        mutation by concurrent requests or branched subagents, guaranteed to end at a
        restorable boundary for both global and sliding-window layers.
        """
        hashes = compute_block_hashes(token_ids, self.block_size)
        prompt_tokens = len(token_ids)
        matched_hashes: list[str] = []
        matched_blocks: list[Any] = []
        matched_sources: list[str] = []

        with self._lock:
            prev_hash = _ROOT_HASH
            for bhash in hashes:
                ram_entry = self._ram.get(bhash)
                if ram_entry is not None:
                    self._ram.move_to_end(bhash)
                    ram_entry.last_access = time.monotonic()
                    matched_hashes.append(bhash)
                    matched_blocks.append(clone_kv_state(ram_entry.kv_block))
                    matched_sources.append("ram")
                    prev_hash = bhash
                    continue

                ssd_block = self._load_from_ssd(bhash)
                if ssd_block is not None:
                    # Promote reloaded block back into Tier 1 RAM
                    self._insert_ram_entry(bhash, ssd_block, parent_hash=prev_hash)
                    matched_hashes.append(bhash)
                    matched_blocks.append(clone_kv_state(ssd_block))
                    matched_sources.append("ssd")
                    prev_hash = bhash
                    continue

                # Contiguous prefix ended
                break

            # Trim back to highest restorable prefix boundary (guards partial sliding matches)
            while matched_blocks and not _is_prefix_restorable(matched_blocks, self.block_size):
                matched_blocks.pop()
                matched_hashes.pop()
                matched_sources.pop()

            ram_matched = sum(1 for s in matched_sources if s == "ram")
            ssd_matched = sum(1 for s in matched_sources if s == "ssd")
            n_matched_blocks = len(matched_hashes)
            n_missed_blocks = max(len(hashes) - n_matched_blocks, 0)
            matched_tokens = n_matched_blocks * self.block_size

            self._requests += 1
            self._block_hits += n_matched_blocks
            self._block_misses += n_missed_blocks
            self._ram_hits += ram_matched
            self._ssd_hits += ssd_matched
            self._token_hits += matched_tokens
            self._token_total += prompt_tokens
            self._last_request_hit_rate = (
                matched_tokens / prompt_tokens if prompt_tokens > 0 else 0.0
            )

        if ram_matched > 0 and ssd_matched > 0:
            tier = "mixed"
        elif ram_matched > 0:
            tier = "ram"
        elif ssd_matched > 0:
            tier = "ssd"
        else:
            tier = "miss"

        return PrefixMatch(
            matched_tokens=matched_tokens,
            block_hashes=matched_hashes,
            kv_blocks=matched_blocks,
            tier=tier,
            prompt_tokens=prompt_tokens,
            ram_matched_blocks=ram_matched,
            ssd_matched_blocks=ssd_matched,
        )

    def open_branch(
        self,
        prefix_tokens: Sequence[int],
        branch_id: str | None = None,
    ) -> KVBranchHandle:
        """Open a ReFold/FoldGRPO Copy-on-Write KV subtask branch pinning matched parent nodes.

        Looks up the longest contiguous matching prefix ``Block 0..P`` via zero-copy CoW,
        increments per-node ``pin_count`` along every matched ancestor node so LRU eviction
        can NEVER evict pinned parent prefix blocks while the branch is alive, and registers
        the live handle in ``self._active_branches``.
        """
        bid = branch_id if branch_id is not None else f"branch_{uuid.uuid4().hex[:12]}"
        if not bid:
            raise ValueError("branch_id must be a non-empty string")
        token_list = [int(t) for t in prefix_tokens]

        with self._lock:
            if bid in self._active_branches:
                raise ValueError(f"Branch {bid!r} is already active")

            match = self.match_prefix(token_list)
            pinned_node_ids: list[int] = []
            pinned_hashes: list[str] = []

            for bhash in match.block_hashes:
                ram_entry = self._ram.get(bhash)
                if ram_entry is not None:
                    ram_entry.pin_count += 1
                    self._ram.move_to_end(bhash)
                    ram_entry.last_access = time.monotonic()
                    pinned_node_ids.append(ram_entry.node_id)
                    pinned_hashes.append(bhash)
                    continue
                ssd_entry = self._ssd.get(bhash)
                if ssd_entry is not None:
                    ssd_entry.pin_count += 1
                    self._ssd.move_to_end(bhash)
                    ssd_entry.last_access = time.monotonic()
                    pinned_node_ids.append(ssd_entry.node_id)
                    pinned_hashes.append(bhash)

            parent_snapshot = list(match.kv_blocks) if match.matched_tokens > 0 else None
            handle = KVBranchHandle(
                branch_id=bid,
                parent_token_ids=token_list,
                parent_matched_tokens=match.matched_tokens,
                pinned_node_ids=pinned_node_ids,
                branch_blocks=[],
                created_at=time.monotonic(),
                dropped=False,
                parent_snapshot=parent_snapshot,
                pinned_block_hashes=pinned_hashes,
                branch_bytes=0,
            )
            self._active_branches[bid] = handle
            self._branch_recorded_counts[bid] = 0
            self._dropped_branches.pop(bid, None)
            self._total_branches_opened += 1
            return handle

    def record_branch_allocation(
        self,
        branch_id: str,
        kv_state: Any,
        nbytes: int | None = None,
    ) -> None:
        """Register an ephemeral branch-only KV allocation isolated from the parent radix tree."""
        if nbytes is not None and int(nbytes) < 0:
            raise ValueError(f"nbytes must be non-negative, got {nbytes}")
        with self._lock:
            handle = self._active_branches.get(branch_id)
            if handle is None or handle.dropped:
                raise KeyError(f"Active branch not found: {branch_id!r}")
            alloc_bytes = int(nbytes) if nbytes is not None else kv_block_nbytes(kv_state)
            handle.branch_blocks.append(kv_state)
            handle.branch_bytes += alloc_bytes
            self._branch_recorded_counts[branch_id] = (
                self._branch_recorded_counts.get(branch_id, 0) + 1
            )

    def drop_branch(
        self,
        branch_id: str,
        *,
        clear_mlx_cache: bool = False,
    ) -> BranchDropStats:
        """Drop a subtask branch, releasing all branch-only KV references and unpinning parent nodes.

        Idempotent: repeated calls for the same ``branch_id`` return zero reclaimed bytes
        without error and without double-decrementing parent ``pin_count``.
        """
        t0 = time.perf_counter()
        with self._lock:
            handle = self._active_branches.pop(branch_id, None)
            if handle is None:
                prev_reused = self._dropped_branches.get(branch_id, 0)
                if clear_mlx_cache:
                    mx.clear_cache()
                return BranchDropStats(
                    branch_id=branch_id,
                    parent_tokens_reused=prev_reused,
                    branch_blocks_dropped=0,
                    branch_bytes_reclaimed=0,
                    parent_blocks_intact=True,
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 4),
                )

            recorded_count = self._branch_recorded_counts.pop(branch_id, 0)
            blocks_dropped = len(handle.branch_blocks)
            bytes_reclaimed = handle.branch_bytes
            if blocks_dropped > recorded_count:
                for extra_blk in handle.branch_blocks[recorded_count:]:
                    bytes_reclaimed += kv_block_nbytes(extra_blk)

            parent_intact = True
            for bhash in handle.pinned_block_hashes:
                ram_entry = self._ram.get(bhash)
                if ram_entry is not None:
                    ram_entry.pin_count = max(0, ram_entry.pin_count - 1)
                    continue
                ssd_entry = self._ssd.get(bhash)
                if ssd_entry is not None:
                    ssd_entry.pin_count = max(0, ssd_entry.pin_count - 1)
                    continue
                parent_intact = False

            handle.branch_blocks.clear()
            handle.parent_snapshot = None
            handle.branch_bytes = 0
            handle.dropped = True

            self._total_branches_dropped += 1
            self._total_branch_bytes_reclaimed += bytes_reclaimed
            self._dropped_branches[branch_id] = handle.parent_matched_tokens
            if len(self._dropped_branches) > 1024:
                self._dropped_branches.popitem(last=False)

        if clear_mlx_cache:
            mx.clear_cache()

        return BranchDropStats(
            branch_id=branch_id,
            parent_tokens_reused=handle.parent_matched_tokens,
            branch_blocks_dropped=blocks_dropped,
            branch_bytes_reclaimed=bytes_reclaimed,
            parent_blocks_intact=parent_intact,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 4),
        )

    @contextmanager
    def branch_context(
        self,
        prefix_tokens: Sequence[int],
        branch_id: str | None = None,
        *,
        clear_mlx_cache: bool = False,
    ) -> Iterator[KVBranchHandle]:
        """Context manager yielding ``KVBranchHandle`` and guaranteeing ``drop_branch`` on exit/error."""
        handle = self.open_branch(prefix_tokens, branch_id=branch_id)
        try:
            yield handle
        finally:
            self.drop_branch(handle.branch_id, clear_mlx_cache=clear_mlx_cache)

    def clear(self, remove_ssd_files: bool = False) -> None:
        """Clear Tier 1 RAM entries and optionally delete Tier 2 SSD cold files."""
        with self._lock:
            self._ram.clear()
            self._ram_bytes = 0
            self._ram_children.clear()
            self._view_group_live.clear()
            self._view_group_initial.clear()
            for handle in self._active_branches.values():
                handle.branch_blocks.clear()
                handle.parent_snapshot = None
                handle.dropped = True
            self._active_branches.clear()
            self._branch_recorded_counts.clear()
            if remove_ssd_files:
                for entry in self._ssd.values():
                    try:
                        entry.path.unlink(missing_ok=True)
                    except OSError:
                        pass
                self._ssd.clear()
                self._ssd_bytes = 0

    def stats(self) -> dict[str, Any]:
        """Return live Tier-1/Tier-2 cache telemetry for ``/v1/telemetry``."""
        with self._lock:
            total_blocks = self._block_hits + self._block_misses
            block_hit_rate = self._block_hits / total_blocks if total_blocks > 0 else 0.0
            token_hit_rate = self._token_hits / self._token_total if self._token_total > 0 else 0.0
            comp_hashes = {h for h, e in self._ram.items() if e.is_compressed}
            comp_hashes.update(h for h, e in self._ssd.items() if e.is_compressed)
            sliding_hashes = {h for h, e in self._ram.items() if e.has_sliding}
            sliding_hashes.update(h for h, e in self._ssd.items() if e.has_sliding)
            pinned_ram_blocks = sum(1 for e in self._ram.values() if e.pin_count > 0)
            return {
                "block_size": self.block_size,
                "hits": self._block_hits,
                "misses": self._block_misses,
                "ram_hits": self._ram_hits,
                "ssd_hits": self._ssd_hits,
                "hit_rate": round(block_hit_rate, 4),
                "token_hit_rate": round(token_hit_rate, 4),
                "last_request_hit_rate": round(self._last_request_hit_rate, 4),
                "token_hits": self._token_hits,
                "token_total": self._token_total,
                "requests": self._requests,
                "ram_blocks": len(self._ram),
                "ssd_blocks": len(self._ssd),
                "ram_bytes": self._ram_bytes,
                "ssd_bytes": self._ssd_bytes,
                "max_ram_bytes": self.max_ram_bytes,
                "max_ssd_bytes": self.max_ssd_bytes,
                "evictions_to_ssd": self._evictions_to_ssd,
                "ssd_evictions": self._ssd_evictions,
                "ssd_skipped_disk_guard": self._ssd_skipped_disk_guard,
                "kv_compression_blocks_cached": len(comp_hashes),
                "hybrid_sliding_blocks_cached": len(sliding_hashes),
                "pinned_ram_blocks": pinned_ram_blocks,
                "active_branches": len(self._active_branches),
                "total_branches_opened": self._total_branches_opened,
                "total_branches_dropped": self._total_branches_dropped,
                "total_branch_bytes_reclaimed": self._total_branch_bytes_reclaimed,
            }
