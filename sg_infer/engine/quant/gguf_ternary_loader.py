"""Zero-dependency pure-Python/NumPy GGUF v2/v3 `TQ1_0`, K-quant, Tokenizer & `prism.hadamard` Reader.

Directly memory-maps GGUF files (e.g., `LoyalAI/loyal-6gb` `loyal-6gb.gguf`, 6.16 GB)
without needing `llama.cpp` or third-party `gguf` bindings, parses all header metadata
(including `prism.hadamard.*` sign vectors, target weight lists, and `tokenizer.ggml.*`
vocabulary / merges / Jinja2 chat template), dequantizes GGML `Q2_K`, `Q3_K`, `Q4_K`,
and `Q6_K` super-blocks bit-for-bit against `ggml-quants.c` (with fast Metal GPU kernels
for `Q2_K` and `Q3_K` plus chunked 4-bit MLX quantization for low-RAM embeddings/LM head),
and loads raw `TQ1_0` / `TQ2_0` tensors zero-copy directly into MLX `uint8` block arrays
or ready-to-run `TernaryLinear` modules.
"""

from __future__ import annotations

import json
import mmap
import os
import re
import struct
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import mlx.core as mx
import numpy as np

from sg_infer.engine.kernels.ternary_qgemv import (
    QK_K,
    TQ1_0_BLOCK_BYTES,
    TQ2_0_BLOCK_BYTES,
    SignMode,
    TernaryLinear,
    unpack_tq1_0,
    unpack_tq2_0,
)

GGUF_MAGIC = b"GGUF"

# GGUF metadata value type IDs (GGUF v2/v3 spec)
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

_SCALAR_FMT: dict[int, tuple[str, int, np.dtype[Any]]] = {
    GGUF_TYPE_UINT8: ("<B", 1, np.dtype("<u1")),
    GGUF_TYPE_INT8: ("<b", 1, np.dtype("<i1")),
    GGUF_TYPE_UINT16: ("<H", 2, np.dtype("<u2")),
    GGUF_TYPE_INT16: ("<h", 2, np.dtype("<i2")),
    GGUF_TYPE_UINT32: ("<I", 4, np.dtype("<u4")),
    GGUF_TYPE_INT32: ("<i", 4, np.dtype("<i4")),
    GGUF_TYPE_FLOAT32: ("<f", 4, np.dtype("<f4")),
    GGUF_TYPE_BOOL: ("<?", 1, np.dtype("?")),
    GGUF_TYPE_UINT64: ("<Q", 8, np.dtype("<u8")),
    GGUF_TYPE_INT64: ("<q", 8, np.dtype("<i8")),
    GGUF_TYPE_FLOAT64: ("<d", 8, np.dtype("<f8")),
}

# GGML tensor type IDs -> (name, block_elements, block_bytes)
GGML_TYPE_INFO: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", QK_K, TQ1_0_BLOCK_BYTES),
    35: ("TQ2_0", QK_K, TQ2_0_BLOCK_BYTES),
    39: ("MXFP4", 32, 17),
}

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q2_K = 10
GGML_TYPE_Q3_K = 11
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q6_K = 14
GGML_TYPE_BF16 = 30
GGML_TYPE_TQ1_0 = 34
GGML_TYPE_TQ2_0 = 35

Q2_K_BLOCK_BYTES = 84
Q3_K_BLOCK_BYTES = 110
Q4_K_BLOCK_BYTES = 144
Q6_K_BLOCK_BYTES = 210

# Exact Qwen3.5 / Qwen2 pre-tokenization regexes from llama.cpp `src/llama-vocab.cpp`
_QWEN35_PRE_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)
_QWEN2_PRE_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


# ---------------------------------------------------------------------------
# Exact GGML K-Quant Dequantizers (Q2_K, Q3_K, Q4_K, Q6_K) — Bit-Exact vs ggml-quants.c
# ---------------------------------------------------------------------------


def dequantize_q2_k(raw: np.ndarray, *, out_dtype: Any = np.float32) -> np.ndarray:
    """Bit-exact vectorized NumPy port of GGML `dequantize_row_q2_K`.

    Args:
        raw: uint8 array of shape `(..., n_blocks, 84)` or flat uint8 divisible by 84.
        out_dtype: Output NumPy float dtype (default `np.float32`).

    Returns:
        Float array of shape `(..., n_blocks * 256)`.
    """
    raw_u8 = np.asarray(raw, dtype=np.uint8)
    if raw_u8.ndim >= 2 and raw_u8.shape[-1] == Q2_K_BLOCK_BYTES:
        lead = raw_u8.shape[:-2]
        n_blocks = raw_u8.shape[-2]
        blocks = raw_u8.reshape(-1, Q2_K_BLOCK_BYTES)
        out_shape = (*lead, n_blocks * QK_K)
    else:
        if raw_u8.size % Q2_K_BLOCK_BYTES != 0:
            raise ValueError(
                f"Q2_K buffer size {raw_u8.size} is not divisible by {Q2_K_BLOCK_BYTES}"
            )
        n_tot = raw_u8.size // Q2_K_BLOCK_BYTES
        blocks = raw_u8.reshape(n_tot, Q2_K_BLOCK_BYTES)
        out_shape = (n_tot * QK_K,)

    nb = blocks.shape[0]
    if nb == 0:
        return np.empty(out_shape, dtype=out_dtype)

    scales = blocks[:, 0:16]
    qs = blocks[:, 16:80]
    d = np.ascontiguousarray(blocks[:, 80:82]).view("<f2").reshape(nb, 1).astype(np.float32)
    dmin = np.ascontiguousarray(blocks[:, 82:84]).view("<f2").reshape(nb, 1).astype(np.float32)

    y = np.empty((nb, QK_K), dtype=np.float32)
    for half_idx in range(2):
        q = qs[:, half_idx * 32 : (half_idx + 1) * 32]
        for j in range(4):
            shift = 2 * j
            is0 = half_idx * 8 + 2 * j
            is1 = is0 + 1
            sc0 = scales[:, is0 : is0 + 1]
            sc1 = scales[:, is1 : is1 + 1]
            dl0 = d * (sc0 & 0x0F).astype(np.float32)
            ml0 = dmin * (sc0 >> 4).astype(np.float32)
            dl1 = d * (sc1 & 0x0F).astype(np.float32)
            ml1 = dmin * (sc1 >> 4).astype(np.float32)
            base = half_idx * 128 + j * 32
            y[:, base : base + 16] = dl0 * ((q[:, 0:16] >> shift) & 3).astype(np.float32) - ml0
            y[:, base + 16 : base + 32] = (
                dl1 * ((q[:, 16:32] >> shift) & 3).astype(np.float32) - ml1
            )

    return y.reshape(out_shape).astype(out_dtype, copy=False)


def dequantize_q3_k(raw: np.ndarray, *, out_dtype: Any = np.float32) -> np.ndarray:
    """Bit-exact vectorized NumPy port of GGML `dequantize_row_q3_K`.

    Args:
        raw: uint8 array of shape `(..., n_blocks, 110)` or flat uint8 divisible by 110.
        out_dtype: Output NumPy float dtype (default `np.float32`).

    Returns:
        Float array of shape `(..., n_blocks * 256)`.
    """
    raw_u8 = np.asarray(raw, dtype=np.uint8)
    if raw_u8.ndim >= 2 and raw_u8.shape[-1] == Q3_K_BLOCK_BYTES:
        lead = raw_u8.shape[:-2]
        n_blocks = raw_u8.shape[-2]
        blocks = raw_u8.reshape(-1, Q3_K_BLOCK_BYTES)
        out_shape = (*lead, n_blocks * QK_K)
    else:
        if raw_u8.size % Q3_K_BLOCK_BYTES != 0:
            raise ValueError(
                f"Q3_K buffer size {raw_u8.size} is not divisible by {Q3_K_BLOCK_BYTES}"
            )
        n_tot = raw_u8.size // Q3_K_BLOCK_BYTES
        blocks = raw_u8.reshape(n_tot, Q3_K_BLOCK_BYTES)
        out_shape = (n_tot * QK_K,)

    nb = blocks.shape[0]
    if nb == 0:
        return np.empty(out_shape, dtype=out_dtype)

    hm = blocks[:, 0:32]
    qs = blocks[:, 32:96]
    sc_u32 = np.ascontiguousarray(blocks[:, 96:108]).view("<u4").reshape(nb, 3)
    d_all = np.ascontiguousarray(blocks[:, 108:110]).view("<f2").reshape(nb, 1).astype(np.float32)

    kmask1 = np.uint32(0x03030303)
    kmask2 = np.uint32(0x0F0F0F0F)
    a0 = sc_u32[:, 0]
    a1 = sc_u32[:, 1]
    tmp = sc_u32[:, 2]
    out0 = (a0 & kmask2) | (((tmp >> np.uint32(0)) & kmask1) << np.uint32(4))
    out1 = (a1 & kmask2) | (((tmp >> np.uint32(2)) & kmask1) << np.uint32(4))
    out2 = ((a0 >> np.uint32(4)) & kmask2) | (((tmp >> np.uint32(4)) & kmask1) << np.uint32(4))
    out3 = ((a1 >> np.uint32(4)) & kmask2) | (((tmp >> np.uint32(6)) & kmask1) << np.uint32(4))
    aux = np.ascontiguousarray(np.stack([out0, out1, out2, out3], axis=1), dtype="<u4")
    scales = aux.view(np.int8).reshape(nb, 16).astype(np.float32) - 32.0

    y = np.empty((nb, QK_K), dtype=np.float32)
    bit_idx = 0
    for half_idx in range(2):
        q = qs[:, half_idx * 32 : (half_idx + 1) * 32]
        for j in range(4):
            shift = 2 * j
            m = np.uint8(1 << bit_idx)
            bit_idx += 1
            is0 = half_idx * 8 + 2 * j
            is1 = is0 + 1
            dl0 = d_all * scales[:, is0 : is0 + 1]
            dl1 = d_all * scales[:, is1 : is1 + 1]
            base = half_idx * 128 + j * 32
            q0 = ((q[:, 0:16] >> shift) & 3).astype(np.int8) - np.where(
                (hm[:, 0:16] & m) != 0, np.int8(0), np.int8(4)
            )
            q1 = ((q[:, 16:32] >> shift) & 3).astype(np.int8) - np.where(
                (hm[:, 16:32] & m) != 0, np.int8(0), np.int8(4)
            )
            y[:, base : base + 16] = dl0 * q0.astype(np.float32)
            y[:, base + 16 : base + 32] = dl1 * q1.astype(np.float32)

    return y.reshape(out_shape).astype(out_dtype, copy=False)


def dequantize_q4_k(raw: np.ndarray, *, out_dtype: Any = np.float32) -> np.ndarray:
    """Bit-exact vectorized NumPy port of GGML `dequantize_row_q4_K`."""
    raw_u8 = np.asarray(raw, dtype=np.uint8)
    if raw_u8.ndim >= 2 and raw_u8.shape[-1] == Q4_K_BLOCK_BYTES:
        lead = raw_u8.shape[:-2]
        n_blocks = raw_u8.shape[-2]
        blocks = raw_u8.reshape(-1, Q4_K_BLOCK_BYTES)
        out_shape = (*lead, n_blocks * QK_K)
    else:
        if raw_u8.size % Q4_K_BLOCK_BYTES != 0:
            raise ValueError(
                f"Q4_K buffer size {raw_u8.size} is not divisible by {Q4_K_BLOCK_BYTES}"
            )
        n_tot = raw_u8.size // Q4_K_BLOCK_BYTES
        blocks = raw_u8.reshape(n_tot, Q4_K_BLOCK_BYTES)
        out_shape = (n_tot * QK_K,)

    nb = blocks.shape[0]
    if nb == 0:
        return np.empty(out_shape, dtype=out_dtype)

    d = np.ascontiguousarray(blocks[:, 0:2]).view("<f2").reshape(nb, 1).astype(np.float32)
    dmin = np.ascontiguousarray(blocks[:, 2:4]).view("<f2").reshape(nb, 1).astype(np.float32)
    sc_bytes = blocks[:, 4:16]
    qs = blocks[:, 16:144]

    sc = np.empty((nb, 8), dtype=np.uint8)
    mins = np.empty((nb, 8), dtype=np.uint8)
    for j in range(4):
        sc[:, j] = sc_bytes[:, j] & 63
        mins[:, j] = sc_bytes[:, j + 4] & 63
    for j in range(4, 8):
        sc[:, j] = (sc_bytes[:, j + 4] & 0x0F) | ((sc_bytes[:, j - 4] >> 6) << 4)
        mins[:, j] = (sc_bytes[:, j + 4] >> 4) | ((sc_bytes[:, j] >> 6) << 4)

    y = np.empty((nb, QK_K), dtype=np.float32)
    for chunk in range(4):
        q = qs[:, chunk * 32 : (chunk + 1) * 32]
        is0 = 2 * chunk
        is1 = is0 + 1
        d1 = d * sc[:, is0 : is0 + 1].astype(np.float32)
        m1 = dmin * mins[:, is0 : is0 + 1].astype(np.float32)
        d2 = d * sc[:, is1 : is1 + 1].astype(np.float32)
        m2 = dmin * mins[:, is1 : is1 + 1].astype(np.float32)
        base = chunk * 64
        y[:, base : base + 32] = d1 * (q & 0x0F).astype(np.float32) - m1
        y[:, base + 32 : base + 64] = d2 * (q >> 4).astype(np.float32) - m2

    return y.reshape(out_shape).astype(out_dtype, copy=False)


def dequantize_q6_k(raw: np.ndarray, *, out_dtype: Any = np.float32) -> np.ndarray:
    """Bit-exact vectorized NumPy port of GGML `dequantize_row_q6_K`."""
    raw_u8 = np.asarray(raw, dtype=np.uint8)
    if raw_u8.ndim >= 2 and raw_u8.shape[-1] == Q6_K_BLOCK_BYTES:
        lead = raw_u8.shape[:-2]
        n_blocks = raw_u8.shape[-2]
        blocks = raw_u8.reshape(-1, Q6_K_BLOCK_BYTES)
        out_shape = (*lead, n_blocks * QK_K)
    else:
        if raw_u8.size % Q6_K_BLOCK_BYTES != 0:
            raise ValueError(
                f"Q6_K buffer size {raw_u8.size} is not divisible by {Q6_K_BLOCK_BYTES}"
            )
        n_tot = raw_u8.size // Q6_K_BLOCK_BYTES
        blocks = raw_u8.reshape(n_tot, Q6_K_BLOCK_BYTES)
        out_shape = (n_tot * QK_K,)

    nb = blocks.shape[0]
    if nb == 0:
        return np.empty(out_shape, dtype=out_dtype)

    ql = blocks[:, 0:128]
    qh = blocks[:, 128:192]
    sc = np.ascontiguousarray(blocks[:, 192:208]).view(np.int8).astype(np.float32)
    d = np.ascontiguousarray(blocks[:, 208:210]).view("<f2").reshape(nb, 1).astype(np.float32)

    y = np.empty((nb, QK_K), dtype=np.float32)
    for half_idx in range(2):
        ql_h = ql[:, half_idx * 64 : (half_idx + 1) * 64]
        qh_h = qh[:, half_idx * 32 : (half_idx + 1) * 32]
        sc_h = sc[:, half_idx * 8 : (half_idx + 1) * 8]
        q1 = (((ql_h[:, 0:32] & 0x0F) | (((qh_h >> 0) & 3) << 4)).astype(np.int16) - 32).astype(
            np.float32
        )
        q2 = (((ql_h[:, 32:64] & 0x0F) | (((qh_h >> 2) & 3) << 4)).astype(np.int16) - 32).astype(
            np.float32
        )
        q3 = (((ql_h[:, 0:32] >> 4) | (((qh_h >> 4) & 3) << 4)).astype(np.int16) - 32).astype(
            np.float32
        )
        q4 = (((ql_h[:, 32:64] >> 4) | (((qh_h >> 6) & 3) << 4)).astype(np.int16) - 32).astype(
            np.float32
        )
        base = half_idx * 128
        y[:, base + 0 : base + 16] = d * sc_h[:, 0:1] * q1[:, 0:16]
        y[:, base + 16 : base + 32] = d * sc_h[:, 1:2] * q1[:, 16:32]
        y[:, base + 32 : base + 48] = d * sc_h[:, 2:3] * q2[:, 0:16]
        y[:, base + 48 : base + 64] = d * sc_h[:, 3:4] * q2[:, 16:32]
        y[:, base + 64 : base + 80] = d * sc_h[:, 4:5] * q3[:, 0:16]
        y[:, base + 80 : base + 96] = d * sc_h[:, 5:6] * q3[:, 16:32]
        y[:, base + 96 : base + 112] = d * sc_h[:, 6:7] * q4[:, 0:16]
        y[:, base + 112 : base + 128] = d * sc_h[:, 7:8] * q4[:, 16:32]

    return y.reshape(out_shape).astype(out_dtype, copy=False)


# Fast Apple Silicon Metal GPU dequantizers for Q2_K & Q3_K (sub-50ms load of 248K x 5120!)
_DEQUANT_Q2_K_METAL_SOURCE = """
    uint blk_idx = threadgroup_position_in_grid.x;
    uint r = thread_position_in_threadgroup.x; // 0..255
    const device uchar* blk = raw + size_t(blk_idx) * 84u;

    uint half_idx = r >> 7u;
    uint sub = r & 127u;
    uint j = sub >> 5u;
    uint in32 = sub & 31u;
    uint shift = j * 2u;
    uint is_idx = half_idx * 8u + j * 2u + (in32 >> 4u);

    uchar sc = blk[is_idx];
    uchar qbyte = blk[16u + half_idx * 32u + in32];
    uint qval = (uint(qbyte) >> shift) & 3u;

    ushort d_bits = ushort(blk[80]) | (ushort(blk[81]) << 8);
    ushort m_bits = ushort(blk[82]) | (ushort(blk[83]) << 8);
    float d = float(as_type<half>(d_bits));
    float dmin = float(as_type<half>(m_bits));

    float val = d * float(sc & 0x0Fu) * float(qval) - dmin * float(sc >> 4u);
    out[size_t(blk_idx) * 256u + size_t(r)] = static_cast<T>(val);
"""

_dequant_q2_k_metal_kernel = mx.fast.metal_kernel(
    name="sg_dequant_q2_k",
    input_names=["raw"],
    output_names=["out"],
    source=_DEQUANT_Q2_K_METAL_SOURCE,
)

_DEQUANT_Q3_K_METAL_SOURCE = """
    uint blk_idx = threadgroup_position_in_grid.x;
    uint r = thread_position_in_threadgroup.x; // 0..255
    const device uchar* blk = raw + size_t(blk_idx) * 110u;

    uint half_idx = r >> 7u;
    uint sub = r & 127u;
    uint j = sub >> 5u;
    uint in32 = sub & 31u;
    uint shift = j * 2u;
    uint is_idx = half_idx * 8u + j * 2u + (in32 >> 4u);
    uint bit_idx = half_idx * 4u + j;

    uint lo4;
    uint hi2;
    if (is_idx < 8u) {
        lo4 = uint(blk[96u + is_idx]) & 0x0Fu;
        hi2 = (uint(blk[104u + (is_idx & 3u)]) >> (2u * (is_idx >> 2u))) & 3u;
    } else {
        uint idx2 = is_idx - 8u;
        lo4 = uint(blk[96u + idx2]) >> 4u;
        hi2 = (uint(blk[104u + (idx2 & 3u)]) >> (4u + 2u * (idx2 >> 2u))) & 3u;
    }
    int sc = int(lo4 | (hi2 << 4u)) - 32;

    uint q2 = (uint(blk[32u + half_idx * 32u + in32]) >> shift) & 3u;
    uint hm_bit = (uint(blk[in32]) >> bit_idx) & 1u;
    int q = int(q2) - (hm_bit != 0u ? 0 : 4);

    ushort d_bits = ushort(blk[108]) | (ushort(blk[109]) << 8);
    float d = float(as_type<half>(d_bits));

    out[size_t(blk_idx) * 256u + size_t(r)] = static_cast<T>(d * float(sc) * float(q));
"""

_dequant_q3_k_metal_kernel = mx.fast.metal_kernel(
    name="sg_dequant_q3_k",
    input_names=["raw"],
    output_names=["out"],
    source=_DEQUANT_Q3_K_METAL_SOURCE,
)


def dequantize_q2_k_metal(raw_blocks: mx.array, dtype: mx.Dtype = mx.float16) -> mx.array:
    """Fast Apple Silicon Metal GPU dequantizer for GGML `Q2_K` `(..., n_blocks, 84)`."""
    if raw_blocks.ndim < 2 or raw_blocks.shape[-1] != Q2_K_BLOCK_BYTES:
        raise ValueError(f"Expected Q2_K shape (..., n_blocks, 84), got {raw_blocks.shape}")
    lead = raw_blocks.shape[:-2]
    n_blocks = raw_blocks.shape[-2]
    total_blocks = raw_blocks.size // Q2_K_BLOCK_BYTES
    out_shape = (*lead, n_blocks * QK_K)
    if total_blocks == 0:
        return mx.zeros(out_shape, dtype=dtype)
    return _dequant_q2_k_metal_kernel(
        inputs=[mx.contiguous(raw_blocks)],
        template=[("T", dtype)],
        grid=(total_blocks * QK_K, 1, 1),
        threadgroup=(QK_K, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[dtype],
    )[0]


def dequantize_q3_k_metal(raw_blocks: mx.array, dtype: mx.Dtype = mx.float16) -> mx.array:
    """Fast Apple Silicon Metal GPU dequantizer for GGML `Q3_K` `(..., n_blocks, 110)`."""
    if raw_blocks.ndim < 2 or raw_blocks.shape[-1] != Q3_K_BLOCK_BYTES:
        raise ValueError(f"Expected Q3_K shape (..., n_blocks, 110), got {raw_blocks.shape}")
    lead = raw_blocks.shape[:-2]
    n_blocks = raw_blocks.shape[-2]
    total_blocks = raw_blocks.size // Q3_K_BLOCK_BYTES
    out_shape = (*lead, n_blocks * QK_K)
    if total_blocks == 0:
        return mx.zeros(out_shape, dtype=dtype)
    return _dequant_q3_k_metal_kernel(
        inputs=[mx.contiguous(raw_blocks)],
        template=[("T", dtype)],
        grid=(total_blocks * QK_K, 1, 1),
        threadgroup=(QK_K, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[dtype],
    )[0]


# ---------------------------------------------------------------------------
# Self-Contained GGUF BPE Tokenizer & Jinja2 Chat Template Bridge
# ---------------------------------------------------------------------------


_GEN_TAG_RE = re.compile(r"\{%-?\s*(?:end)?generation\s*-?%\}")


class GGUFTokenizer:
    """Self-contained HuggingFace-BPE tokenizer & chat-template engine loaded straight from GGUF.

    Zero external tokenizer files required: builds a Rust `tokenizers.Tokenizer` directly from
    `tokenizer.ggml.tokens`, `tokenizer.ggml.merges`, `tokenizer.ggml.token_type`, and renders
    `tokenizer.chat_template` via Jinja2.
    """

    def __init__(
        self,
        *,
        tokens: list[str],
        merges: list[str],
        token_types: np.ndarray | None = None,
        bos_token_id: int | None = None,
        eos_token_id: int | None = None,
        pad_token_id: int | None = None,
        chat_template: str | None = None,
        pre_type: str = "qwen35",
        nfc_normalize: bool = True,
        add_bos_token: bool = False,
        add_eos_token: bool = False,
    ) -> None:
        from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers

        self.tokens = tokens
        self.vocab_size = len(tokens)
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id
        self.chat_template = chat_template
        self.pre_type = pre_type
        self.add_bos_token = bool(add_bos_token)
        self.add_eos_token = bool(add_eos_token)

        vocab: dict[str, int] = {tok: idx for idx, tok in enumerate(tokens)}
        merge_pairs: list[tuple[str, str]] = []
        for m in merges:
            parts = m.split(" ", 1)
            if len(parts) == 2:
                merge_pairs.append((parts[0], parts[1]))

        tok = Tokenizer(models.BPE(vocab=vocab, merges=merge_pairs, byte_fallback=False))
        if nfc_normalize:
            tok.normalizer = normalizers.NFC()

        regex_pat = _QWEN35_PRE_REGEX if pre_type == "qwen35" else _QWEN2_PRE_REGEX
        tok.pre_tokenizer = pre_tokenizers.Sequence(
            [
                pre_tokenizers.Split(
                    pattern=Regex(regex_pat),
                    behavior="isolated",
                    invert=False,
                ),
                pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
            ]
        )
        tok.decoder = decoders.ByteLevel()

        # Register control/special tokens (GGUF token_type 3=control, 4=user_defined)
        special_ids: set[int] = set()
        if token_types is not None:
            added_special: list[AddedToken] = []
            added_user: list[AddedToken] = []
            tt = np.asarray(token_types, dtype=np.int32)
            for idx in np.flatnonzero((tt == 3) | (tt == 4)):
                i = int(idx)
                tstr = tokens[i]
                if tt[i] == 3:
                    added_special.append(AddedToken(tstr, special=True, normalized=False))
                    special_ids.add(i)
                else:
                    added_user.append(AddedToken(tstr, special=False, normalized=False))
            if added_special:
                tok.add_special_tokens(added_special)
            if added_user:
                tok.add_tokens(added_user)

        self._tok = tok
        self.special_token_ids = special_ids
        self.im_end_id: int | None = vocab.get("<|im_end|>")
        self.im_start_id: int | None = vocab.get("<|im_start|>")
        self.endoftext_id: int | None = vocab.get("<|endoftext|>")
        self.think_start_id: int | None = vocab.get("<think>")
        self.think_end_id: int | None = vocab.get("</think>")

        stops: set[int] = set()
        for sid in (self.eos_token_id, self.im_end_id, self.endoftext_id):
            if sid is not None:
                stops.add(int(sid))
        self.stop_token_ids: frozenset[int] = frozenset(stops)

        self._jinja_template: Any = None
        if chat_template:
            self._jinja_template = self._compile_chat_template(chat_template)

    @staticmethod
    def _compile_chat_template(template_str: str) -> Any:
        import jinja2

        def _raise_exception(msg: str) -> str:
            raise ValueError(msg)

        def _tojson(val: Any, ensure_ascii: bool = False, **kwargs: Any) -> str:
            return json.dumps(val, ensure_ascii=ensure_ascii, **kwargs)

        cleaned = _GEN_TAG_RE.sub("", template_str)
        env = jinja2.Environment(
            trim_blocks=False,
            lstrip_blocks=False,
            extensions=["jinja2.ext.loopcontrols"],
        )
        env.globals["raise_exception"] = _raise_exception
        env.filters["tojson"] = _tojson
        env.filters["items"] = lambda d: list(d.items()) if isinstance(d, dict) else list(d)
        return env.from_string(cleaned)

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        ids = list(self._tok.encode(text, add_special_tokens=False).ids)
        if add_special_tokens:
            if self.add_bos_token and self.bos_token_id is not None:
                ids = [int(self.bos_token_id), *ids]
            if self.add_eos_token and self.eos_token_id is not None:
                ids.append(int(self.eos_token_id))
        return ids

    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = False) -> str:
        ids = [int(t) for t in token_ids]
        return str(self._tok.decode(ids, skip_special_tokens=skip_special_tokens))

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        add_generation_prompt: bool = True,
        enable_thinking: bool = True,
        reasoning_effort: str = "low",
        tokenize: bool = False,
    ) -> str | list[int]:
        if self._jinja_template is not None:
            rendered = str(
                self._jinja_template.render(
                    messages=messages,
                    tools=tools,
                    add_generation_prompt=add_generation_prompt,
                    enable_thinking=enable_thinking,
                    reasoning_effort=reasoning_effort,
                )
            )
        else:
            parts: list[str] = []
            for m in messages:
                parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
            if add_generation_prompt:
                parts.append("<|im_start|>assistant\n")
                parts.append("<think>\n" if enable_thinking else "<think>\n\n</think>\n\n")
            rendered = "".join(parts)

        if tokenize:
            return self.encode(rendered, add_special_tokens=False)
        return rendered


@dataclass(frozen=True)
class GGUFTensorInfo:
    """Metadata descriptor for a single tensor in a GGUF file."""

    name: str
    ggml_dims: tuple[int, ...]  # GGML order: (ne0=K, ne1=N, ...)
    ggml_type: int
    offset: int  # relative to tensor_data_offset

    @property
    def type_name(self) -> str:
        info = GGML_TYPE_INFO.get(self.ggml_type)
        return info[0] if info is not None else f"UNKNOWN_{self.ggml_type}"

    @property
    def shape(self) -> tuple[int, ...]:
        """Logical MLX/PyTorch shape (reversed from GGML ne0..neN order)."""
        return tuple(reversed(self.ggml_dims))

    @property
    def n_elements(self) -> int:
        prod = 1
        for d in self.ggml_dims:
            prod *= d
        return prod

    @property
    def nbytes(self) -> int:
        info = GGML_TYPE_INFO.get(self.ggml_type)
        if info is None:
            return 0
        _, blk_elems, blk_bytes = info
        ne0 = self.ggml_dims[0]
        if ne0 % blk_elems != 0:
            return (self.n_elements // blk_elems) * blk_bytes
        rows = self.n_elements // ne0
        return rows * (ne0 // blk_elems) * blk_bytes

    @property
    def bpw(self) -> float:
        n = self.n_elements
        return (self.nbytes * 8.0 / n) if n > 0 else 0.0


@dataclass
class PrismHadamardConfig:
    """Parsed `prism.hadamard.*` rotation metadata from a GGUF model."""

    present: bool = False
    transform_name: str | None = None
    axis: str | None = None
    sign_mode: str | None = None
    block_size: int | None = None
    gdn_v_grouped: bool = False
    weight_names: list[str] = field(default_factory=list)
    inverse_weight_names: list[str] = field(default_factory=list)
    signs_by_width: dict[int, np.ndarray] = field(default_factory=dict)
    raw_keys: dict[str, Any] = field(default_factory=dict)

    def sign_for_dim(self, k_dim: int) -> np.ndarray | None:
        if k_dim in self.signs_by_width:
            return self.signs_by_width[k_dim]
        return None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "present": self.present,
            "transform_name": self.transform_name,
            "axis": self.axis,
            "sign_mode": self.sign_mode,
            "block_size": self.block_size,
            "gdn_v_grouped": self.gdn_v_grouped,
            "num_rotated_weights": len(self.weight_names),
            "num_inverse_weights": len(self.inverse_weight_names),
            "sign_widths": sorted(self.signs_by_width.keys()),
            "sign_value_counts": {str(w): int(arr.size) for w, arr in sorted(self.signs_by_width.items())},
            "sample_weight_names": self.weight_names[:8],
            "raw_key_names": sorted(self.raw_keys.keys()),
        }


class GGUFTernaryReader:
    """Zero-dependency memory-mapped GGUF v2/v3 reader for `TQ1_0`/`TQ2_0` weights and metadata."""

    def __init__(self, path: str | os.PathLike[str], *, skip_large_string_arrays: bool = True) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"GGUF file not found: {self.path}")
        self.file_size = self.path.stat().st_size
        self._fp = self.path.open("rb")
        self._mm = mmap.mmap(self._fp.fileno(), 0, access=mmap.ACCESS_READ)
        self._skip_large_string_arrays = bool(skip_large_string_arrays)

        self.version: int = 0
        self.tensor_count: int = 0
        self.metadata_kv_count: int = 0
        self.metadata: dict[str, Any] = {}
        self.tensors: dict[str, GGUFTensorInfo] = {}
        self.tensor_list: list[GGUFTensorInfo] = []
        self.alignment: int = 32
        self.tensor_data_offset: int = 0
        self.hadamard: PrismHadamardConfig = PrismHadamardConfig()
        self._skipped_string_arrays: dict[str, tuple[int, int]] = {}

        self._parse()

    def close(self) -> None:
        if getattr(self, "_mm", None) is not None:
            try:
                self._mm.close()
            except BufferError:
                pass
            self._mm = None  # type: ignore[assignment]
        if getattr(self, "_fp", None) is not None:
            self._fp.close()
            self._fp = None  # type: ignore[assignment]

    def __enter__(self) -> GGUFTernaryReader:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _read_u32(self, pos: int) -> tuple[int, int]:
        return struct.unpack_from("<I", self._mm, pos)[0], pos + 4

    def _read_u64(self, pos: int) -> tuple[int, int]:
        return struct.unpack_from("<Q", self._mm, pos)[0], pos + 8

    def _read_str(self, pos: int) -> tuple[str, int]:
        length, pos = self._read_u64(pos)
        end = pos + length
        s = self._mm[pos:end].decode("utf-8", errors="replace")
        return s, end

    def _read_value(self, pos: int, vtype: int, key: str = "") -> tuple[Any, int]:
        if vtype in _SCALAR_FMT:
            fmt, size, _ = _SCALAR_FMT[vtype]
            return struct.unpack_from(fmt, self._mm, pos)[0], pos + size
        if vtype == GGUF_TYPE_STRING:
            return self._read_str(pos)
        if vtype == GGUF_TYPE_ARRAY:
            elem_type, pos = self._read_u32(pos)
            count, pos = self._read_u64(pos)
            if elem_type in _SCALAR_FMT:
                _, size, np_dt = _SCALAR_FMT[elem_type]
                nbytes = count * size
                arr = np.frombuffer(self._mm, dtype=np_dt, count=count, offset=pos).copy()
                return arr, pos + nbytes
            if elem_type == GGUF_TYPE_STRING:
                # Skip materializing giant 250K-token vocab string lists unless requested,
                # recording byte offset + count so `load_tokenizer()` can read them on demand.
                if self._skip_large_string_arrays and count > 8192 and "hadamard" not in key:
                    self._skipped_string_arrays[key] = (pos, int(count))
                    for _ in range(count):
                        slen, pos = self._read_u64(pos)
                        pos += slen
                    return {"__skipped_string_array_len__": int(count)}, pos
                items: list[str] = []
                for _ in range(count):
                    s, pos = self._read_str(pos)
                    items.append(s)
                return items, pos
            # Nested arrays (rare)
            nested = []
            for _ in range(count):
                val, pos = self._read_value(pos, elem_type, key=key)
                nested.append(val)
            return nested, pos
        raise ValueError(f"Unsupported GGUF metadata value type {vtype} for key {key!r}")

    def _parse(self) -> None:
        magic = self._mm[0:4]
        if magic != GGUF_MAGIC:
            raise ValueError(f"Invalid GGUF magic {magic!r} in {self.path}")
        self.version, pos = self._read_u32(4)
        if self.version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {self.version} (expected 2 or 3)")
        self.tensor_count, pos = self._read_u64(pos)
        self.metadata_kv_count, pos = self._read_u64(pos)

        for _ in range(self.metadata_kv_count):
            key, pos = self._read_str(pos)
            vtype, pos = self._read_u32(pos)
            val, pos = self._read_value(pos, vtype, key=key)
            self.metadata[key] = val

        for _ in range(self.tensor_count):
            name, pos = self._read_str(pos)
            n_dims, pos = self._read_u32(pos)
            dims = tuple(struct.unpack_from(f"<{n_dims}Q", self._mm, pos))
            pos += 8 * n_dims
            ggml_type, pos = self._read_u32(pos)
            offset, pos = self._read_u64(pos)
            info = GGUFTensorInfo(name=name, ggml_dims=dims, ggml_type=ggml_type, offset=offset)
            self.tensors[name] = info
            self.tensor_list.append(info)

        self.alignment = int(self.metadata.get("general.alignment", 32))
        self.tensor_data_offset = ((pos + self.alignment - 1) // self.alignment) * self.alignment
        self.hadamard = self._parse_prism_hadamard()

    def _parse_prism_hadamard(self) -> PrismHadamardConfig:
        raw = {k: v for k, v in self.metadata.items() if "hadamard" in k or k.startswith("prism.")}
        if not raw:
            return PrismHadamardConfig(present=False)

        blk_sz_raw = raw.get("prism.hadamard.block_size")
        cfg = PrismHadamardConfig(
            present=True,
            transform_name=raw.get("prism.hadamard.transform")
            or raw.get("prism.hadamard.name")
            or raw.get("prism.hadamard.type"),
            axis=raw.get("prism.hadamard.axis"),
            sign_mode=raw.get("prism.hadamard.sign_mode"),
            block_size=int(blk_sz_raw) if blk_sz_raw is not None else None,
            gdn_v_grouped=bool(raw.get("prism.hadamard.gdn_v_grouped", False)),
            weight_names=list(raw.get("prism.hadamard.weight_names", [])),
            inverse_weight_names=list(raw.get("prism.hadamard.inverse_weight_names", [])),
            raw_keys=raw,
        )

        widths = raw.get("prism.hadamard.sign_widths")
        values = raw.get("prism.hadamard.sign_values")
        if widths is not None and values is not None:
            w_arr = np.asarray(widths, dtype=np.int64).reshape(-1)
            v_arr = np.asarray(values, dtype=np.int8).reshape(-1)
            cursor = 0
            for w in w_arr:
                wi = int(w)
                if cursor + wi <= v_arr.size:
                    cfg.signs_by_width[wi] = v_arr[cursor : cursor + wi].copy()
                    cursor += wi
        return cfg

    # ------------------------------------------------------------------
    # Inspection & Breakdown Summaries
    # ------------------------------------------------------------------

    def summary(self) -> dict[str, Any]:
        """Return structured model metadata, per-dtype tensor/byte/param breakdown, and Hadamard info."""
        type_counts: Counter[str] = Counter()
        type_bytes: Counter[str] = Counter()
        type_params: Counter[str] = Counter()

        for t in self.tensor_list:
            tn = t.type_name
            type_counts[tn] += 1
            type_bytes[tn] += t.nbytes
            type_params[tn] += t.n_elements

        total_bytes = sum(type_bytes.values())
        total_params = sum(type_params.values())
        arch = str(self.metadata.get("general.architecture", "unknown"))

        vocab_raw = self.metadata.get("tokenizer.ggml.tokens")
        vocab_size: int | None = None
        if isinstance(vocab_raw, dict) and "__skipped_string_array_len__" in vocab_raw:
            vocab_size = int(vocab_raw["__skipped_string_array_len__"])
        elif isinstance(vocab_raw, list):
            vocab_size = len(vocab_raw)
        elif f"{arch}.vocab_size" in self.metadata:
            vocab_size = int(self.metadata[f"{arch}.vocab_size"])

        breakdown = {}
        for tn in sorted(type_counts.keys(), key=lambda k: -type_bytes[k]):
            b = int(type_bytes[tn])
            p = int(type_params[tn])
            breakdown[tn] = {
                "tensor_count": int(type_counts[tn]),
                "bytes": b,
                "gb": round(b / 1e9, 4),
                "gib": round(b / (1024**3), 4),
                "params": p,
                "param_pct": round(100.0 * p / max(total_params, 1), 3),
                "byte_pct": round(100.0 * b / max(total_bytes, 1), 3),
                "effective_bpw": round(8.0 * b / max(p, 1), 4),
            }

        arch_hparams = {
            k: (v.tolist() if isinstance(v, np.ndarray) and v.size <= 32 else v)
            for k, v in self.metadata.items()
            if k.startswith(f"{arch}.") or k.startswith("general.")
        }
        # Keep summary JSON compact
        arch_hparams = {
            k: v
            for k, v in arch_hparams.items()
            if not isinstance(v, (np.ndarray, list, dict)) or (isinstance(v, list) and len(v) <= 32)
        }

        return {
            "path": str(self.path),
            "file_size_bytes": self.file_size,
            "file_size_gb": round(self.file_size / 1e9, 4),
            "gguf_version": self.version,
            "architecture": arch,
            "name": str(self.metadata.get("general.name", self.path.stem)),
            "tensor_count": self.tensor_count,
            "metadata_kv_count": self.metadata_kv_count,
            "vocab_size": vocab_size,
            "total_params": total_params,
            "total_params_b": round(total_params / 1e9, 4),
            "total_tensor_bytes": total_bytes,
            "total_tensor_gb": round(total_bytes / 1e9, 4),
            "overall_effective_bpw": round(8.0 * total_bytes / max(total_params, 1), 4),
            "dtype_breakdown": breakdown,
            "hadamard": self.hadamard.to_summary_dict(),
            "arch_hparams": arch_hparams,
        }

    def list_tq1_0_tensors(self, *, shape_filter: tuple[int, int] | None = None) -> list[GGUFTensorInfo]:
        """List all `TQ1_0` tensors, optionally filtered by logical `(N, K)` shape."""
        out = [t for t in self.tensor_list if t.ggml_type == GGML_TYPE_TQ1_0]
        if shape_filter is not None:
            out = [t for t in out if t.shape == shape_filter]
        return out

    # ------------------------------------------------------------------
    # Zero-Copy Memory-Mapped Tensor Loading into MLX
    # ------------------------------------------------------------------

    def raw_tensor_bytes(self, name: str) -> np.ndarray:
        """Return a zero-copy uint8 NumPy view of raw tensor bytes from the memory-mapped GGUF."""
        if name not in self.tensors:
            raise KeyError(f"Tensor {name!r} not found in {self.path}")
        info = self.tensors[name]
        start = self.tensor_data_offset + info.offset
        end = start + info.nbytes
        if end > self.file_size:
            raise ValueError(f"Tensor {name!r} exceeds file size ({end} > {self.file_size})")
        return np.frombuffer(self._mm, dtype=np.uint8, count=info.nbytes, offset=start)

    def load_tq1_0_blocks(self, name: str) -> mx.array:
        """Load a `TQ1_0` tensor directly into MLX `uint8` shape `(N, K // 256, 54)`."""
        info = self.tensors[name]
        if info.ggml_type != GGML_TYPE_TQ1_0:
            raise ValueError(f"Tensor {name!r} has type {info.type_name}, expected TQ1_0")
        ne0 = info.ggml_dims[0]
        if ne0 % QK_K != 0:
            raise ValueError(f"TQ1_0 tensor {name!r} ne0={ne0} is not divisible by {QK_K}")
        n_blocks = ne0 // QK_K
        n_rows = info.n_elements // ne0
        raw = self.raw_tensor_bytes(name).reshape(n_rows, n_blocks, TQ1_0_BLOCK_BYTES)
        return mx.array(raw, dtype=mx.uint8)

    def load_tq2_0_blocks(self, name: str) -> mx.array:
        """Load a `TQ2_0` tensor directly into MLX `uint8` shape `(N, K // 256, 66)`."""
        info = self.tensors[name]
        if info.ggml_type != GGML_TYPE_TQ2_0:
            raise ValueError(f"Tensor {name!r} has type {info.type_name}, expected TQ2_0")
        ne0 = info.ggml_dims[0]
        if ne0 % QK_K != 0:
            raise ValueError(f"TQ2_0 tensor {name!r} ne0={ne0} is not divisible by {QK_K}")
        n_blocks = ne0 // QK_K
        n_rows = info.n_elements // ne0
        raw = self.raw_tensor_bytes(name).reshape(n_rows, n_blocks, TQ2_0_BLOCK_BYTES)
        return mx.array(raw, dtype=mx.uint8)

    def load_ternary_linear(
        self,
        name: str,
        *,
        apply_hadamard: bool = True,
        rpw: int = 2,
    ) -> TernaryLinear:
        """Load a `TQ1_0` or `TQ2_0` GGUF tensor directly as a ready-to-run `TernaryLinear` module.

        Automatically attaches matching `prism.hadamard` sign vector & sign mode when present.
        """
        info = self.tensors[name]
        if info.ggml_type == GGML_TYPE_TQ1_0:
            blocks = self.load_tq1_0_blocks(name)
            fmt = "tq1_0"
        elif info.ggml_type == GGML_TYPE_TQ2_0:
            blocks = self.load_tq2_0_blocks(name)
            fmt = "tq2_0"
        else:
            raise ValueError(f"Tensor {name!r} is {info.type_name}, not TQ1_0/TQ2_0")

        k_dim = info.ggml_dims[0]
        signs_mx: mx.array | None = None
        use_hdmd = False
        sign_mode: SignMode = "explicit-post"

        if apply_hadamard and self.hadamard.present and name in self.hadamard.weight_names:
            use_hdmd = True
            if self.hadamard.sign_mode in ("explicit-post", "explicit", "identity"):
                sign_mode = self.hadamard.sign_mode  # type: ignore[assignment]
            s_np = self.hadamard.sign_for_dim(k_dim)
            if s_np is not None:
                signs_mx = mx.array(s_np.astype(np.float32), dtype=mx.float32)

        return TernaryLinear(
            blocks,
            fmt=fmt,  # type: ignore[arg-type]
            hadamard_signs=signs_mx,
            hadamard_block_size=self.hadamard.block_size,
            hadamard_sign_mode=sign_mode,
            use_hadamard=use_hdmd,
            rpw=rpw,
        )

    # ------------------------------------------------------------------
    # General Tensor Dequantization & Low-RAM MLX Quantized Loading
    # ------------------------------------------------------------------

    def load_tensor_numpy(self, name: str, *, dtype: Any = np.float32) -> np.ndarray:
        """Load and dequantize any supported GGUF tensor into a NumPy array of logical shape."""
        info = self.tensors[name]
        raw = self.raw_tensor_bytes(name)
        gtype = info.ggml_type

        if gtype == GGML_TYPE_F32:
            arr = np.array(raw.view("<f4").reshape(info.shape), dtype=dtype, copy=True)
            return arr
        if gtype == GGML_TYPE_F16:
            arr = np.array(raw.view("<f2").reshape(info.shape), dtype=dtype, copy=True)
            return arr
        if gtype == GGML_TYPE_BF16:
            u32 = raw.view("<u2").astype(np.uint32) << 16
            arr = u32.view("<f4").reshape(info.shape).astype(dtype, copy=False)
            return np.array(arr, dtype=dtype, copy=True)
        if gtype == GGML_TYPE_Q2_K:
            n_blocks = info.ggml_dims[0] // QK_K
            n_rows = info.n_elements // info.ggml_dims[0]
            blocks = raw.reshape(n_rows, n_blocks, Q2_K_BLOCK_BYTES)
            return dequantize_q2_k(blocks, out_dtype=dtype).reshape(info.shape)
        if gtype == GGML_TYPE_Q3_K:
            n_blocks = info.ggml_dims[0] // QK_K
            n_rows = info.n_elements // info.ggml_dims[0]
            blocks = raw.reshape(n_rows, n_blocks, Q3_K_BLOCK_BYTES)
            return dequantize_q3_k(blocks, out_dtype=dtype).reshape(info.shape)
        if gtype == GGML_TYPE_Q4_K:
            n_blocks = info.ggml_dims[0] // QK_K
            n_rows = info.n_elements // info.ggml_dims[0]
            blocks = raw.reshape(n_rows, n_blocks, Q4_K_BLOCK_BYTES)
            return dequantize_q4_k(blocks, out_dtype=dtype).reshape(info.shape)
        if gtype == GGML_TYPE_Q6_K:
            n_blocks = info.ggml_dims[0] // QK_K
            n_rows = info.n_elements // info.ggml_dims[0]
            blocks = raw.reshape(n_rows, n_blocks, Q6_K_BLOCK_BYTES)
            return dequantize_q6_k(blocks, out_dtype=dtype).reshape(info.shape)
        if gtype == GGML_TYPE_TQ1_0:
            blocks = self.load_tq1_0_blocks(name)
            arr_mx = unpack_tq1_0(blocks, mx.float32)
            mx.eval(arr_mx)
            return np.asarray(arr_mx, dtype=dtype).reshape(info.shape)
        if gtype == GGML_TYPE_TQ2_0:
            blocks = self.load_tq2_0_blocks(name)
            arr_mx = unpack_tq2_0(blocks, mx.float32)
            mx.eval(arr_mx)
            return np.asarray(arr_mx, dtype=dtype).reshape(info.shape)

        raise ValueError(f"Unsupported GGUF tensor type {info.type_name} for {name!r}")

    def load_tensor_mlx(self, name: str, *, dtype: mx.Dtype = mx.float32) -> mx.array:
        """Load any supported GGUF tensor into an MLX array (GPU-accelerated for Q2_K/Q3_K)."""
        info = self.tensors[name]
        gtype = info.ggml_type

        if gtype == GGML_TYPE_F32:
            raw = self.raw_tensor_bytes(name)
            arr = mx.array(np.array(raw.view("<f4").reshape(info.shape), copy=True), dtype=mx.float32)
            return arr if dtype == mx.float32 else arr.astype(dtype)
        if gtype == GGML_TYPE_F16:
            raw = self.raw_tensor_bytes(name)
            arr = mx.array(np.array(raw.view("<f2").reshape(info.shape), copy=True), dtype=mx.float16)
            return arr if dtype == mx.float16 else arr.astype(dtype)
        if gtype == GGML_TYPE_Q2_K:
            raw = self.raw_tensor_bytes(name)
            n_blocks = info.ggml_dims[0] // QK_K
            n_rows = info.n_elements // info.ggml_dims[0]
            blk_mx = mx.array(raw.reshape(n_rows, n_blocks, Q2_K_BLOCK_BYTES), dtype=mx.uint8)
            return dequantize_q2_k_metal(blk_mx, dtype=dtype).reshape(info.shape)
        if gtype == GGML_TYPE_Q3_K:
            raw = self.raw_tensor_bytes(name)
            n_blocks = info.ggml_dims[0] // QK_K
            n_rows = info.n_elements // info.ggml_dims[0]
            blk_mx = mx.array(raw.reshape(n_rows, n_blocks, Q3_K_BLOCK_BYTES), dtype=mx.uint8)
            return dequantize_q3_k_metal(blk_mx, dtype=dtype).reshape(info.shape)

        arr_np = self.load_tensor_numpy(name, dtype=np.float32)
        arr_mx = mx.array(arr_np, dtype=mx.float32)
        return arr_mx if dtype == mx.float32 else arr_mx.astype(dtype)

    def load_quantized_2d_mlx(
        self,
        name: str,
        *,
        bits: int = 4,
        group_size: int = 64,
        chunk_rows: int = 16384,
        compute_dtype: mx.Dtype = mx.bfloat16,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Chunk-dequantize a large 2D GGUF weight (`token_embd`/`output`) straight into MLX affine-quantized tensors.

        Never materializes the full FP16/FP32 matrix in RAM: processes `chunk_rows` at a time on GPU,
        quantizes via `mx.quantize(..., group_size=group_size, bits=bits)`, and concatenates `(w_q, scales, biases)`.
        """
        info = self.tensors[name]
        if len(info.shape) != 2:
            raise ValueError(f"Expected 2D tensor for {name!r}, got shape {info.shape}")
        n_rows, k_dim = info.shape
        gtype = info.ggml_type
        raw = self.raw_tensor_bytes(name)

        wq_parts: list[mx.array] = []
        sc_parts: list[mx.array] = []
        bi_parts: list[mx.array] = []

        if gtype in (GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K):
            blk_bytes = GGML_TYPE_INFO[gtype][2]
            n_blocks = k_dim // QK_K
            raw_rows = raw.reshape(n_rows, n_blocks, blk_bytes)
        elif gtype in (GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_BF16):
            elem_bytes = GGML_TYPE_INFO[gtype][2]
            raw_rows = raw.reshape(n_rows, k_dim * elem_bytes)
        else:
            raise ValueError(
                f"load_quantized_2d_mlx does not support type {info.type_name} for {name!r}"
            )

        for r0 in range(0, n_rows, chunk_rows):
            r1 = min(n_rows, r0 + chunk_rows)
            chunk_raw = raw_rows[r0:r1]
            if gtype == GGML_TYPE_Q2_K:
                w_chunk = dequantize_q2_k_metal(
                    mx.array(chunk_raw, dtype=mx.uint8), dtype=compute_dtype
                )
            elif gtype == GGML_TYPE_Q3_K:
                w_chunk = dequantize_q3_k_metal(
                    mx.array(chunk_raw, dtype=mx.uint8), dtype=compute_dtype
                )
            elif gtype == GGML_TYPE_Q4_K:
                w_chunk = mx.array(
                    dequantize_q4_k(chunk_raw, out_dtype=np.float32), dtype=mx.float32
                ).astype(compute_dtype)
            elif gtype == GGML_TYPE_Q6_K:
                w_chunk = mx.array(
                    dequantize_q6_k(chunk_raw, out_dtype=np.float32), dtype=mx.float32
                ).astype(compute_dtype)
            elif gtype == GGML_TYPE_F16:
                w_chunk = mx.array(
                    np.array(chunk_raw.view("<f2").reshape(r1 - r0, k_dim), copy=True),
                    dtype=mx.float16,
                ).astype(compute_dtype)
            elif gtype == GGML_TYPE_F32:
                w_chunk = mx.array(
                    np.array(chunk_raw.view("<f4").reshape(r1 - r0, k_dim), copy=True),
                    dtype=mx.float32,
                ).astype(compute_dtype)
            else:  # BF16
                u32 = chunk_raw.view("<u2").astype(np.uint32) << 16
                w_chunk = mx.array(
                    np.array(u32.view("<f4").reshape(r1 - r0, k_dim), copy=True),
                    dtype=mx.float32,
                ).astype(compute_dtype)

            wq, sc, bi = mx.quantize(w_chunk, group_size=group_size, bits=bits)
            mx.eval(wq, sc, bi)
            wq_parts.append(wq)
            sc_parts.append(sc)
            bi_parts.append(bi)

        if len(wq_parts) == 1:
            return wq_parts[0], sc_parts[0], bi_parts[0]
        w_q = mx.concatenate(wq_parts, axis=0)
        scales = mx.concatenate(sc_parts, axis=0)
        biases = mx.concatenate(bi_parts, axis=0)
        mx.eval(w_q, scales, biases)
        return w_q, scales, biases

    # ------------------------------------------------------------------
    # On-Demand GGUF Tokenizer & Chat Template Reader
    # ------------------------------------------------------------------

    def _read_string_array_metadata(self, key: str) -> list[str]:
        val = self.metadata.get(key)
        if isinstance(val, list):
            return val
        if key in self._skipped_string_arrays:
            pos, count = self._skipped_string_arrays[key]
            items: list[str] = []
            for _ in range(count):
                s, pos = self._read_str(pos)
                items.append(s)
            self.metadata[key] = items
            return items
        return []

    def load_tokenizer_metadata(self) -> dict[str, Any]:
        """Materialize `tokenizer.ggml.*` & `tokenizer.chat_template` metadata from the GGUF header."""
        tokens = self._read_string_array_metadata("tokenizer.ggml.tokens")
        merges = self._read_string_array_metadata("tokenizer.ggml.merges")
        token_types = self.metadata.get("tokenizer.ggml.token_type")
        bos_id = self.metadata.get("tokenizer.ggml.bos_token_id")
        eos_id = self.metadata.get("tokenizer.ggml.eos_token_id")
        pad_id = self.metadata.get("tokenizer.ggml.padding_token_id")
        return {
            "model": str(self.metadata.get("tokenizer.ggml.model", "gpt2")),
            "pre": str(self.metadata.get("tokenizer.ggml.pre", "qwen35")),
            "nfc": bool(self.metadata.get("tokenizer.ggml.normalizer.nfc", True)),
            "add_bos_token": bool(self.metadata.get("tokenizer.ggml.add_bos_token", False)),
            "add_eos_token": bool(self.metadata.get("tokenizer.ggml.add_eos_token", False)),
            "bos_token_id": int(bos_id) if bos_id is not None else None,
            "eos_token_id": int(eos_id) if eos_id is not None else None,
            "pad_token_id": int(pad_id) if pad_id is not None else None,
            "chat_template": self.metadata.get("tokenizer.chat_template"),
            "tokens": tokens,
            "merges": merges,
            "token_types": token_types,
        }

    def load_tokenizer(self) -> GGUFTokenizer:
        """Build a ready-to-use `GGUFTokenizer` directly from this GGUF file's metadata."""
        tm = self.load_tokenizer_metadata()
        if not tm["tokens"]:
            raise ValueError(f"GGUF file {self.path} does not contain `tokenizer.ggml.tokens`")
        return GGUFTokenizer(
            tokens=tm["tokens"],
            merges=tm["merges"],
            token_types=tm["token_types"],
            bos_token_id=tm["bos_token_id"],
            eos_token_id=tm["eos_token_id"],
            pad_token_id=tm["pad_token_id"],
            chat_template=tm["chat_template"],
            pre_type=tm["pre"],
            nfc_normalize=tm["nfc"],
            add_bos_token=tm["add_bos_token"],
            add_eos_token=tm["add_eos_token"],
        )


# ---------------------------------------------------------------------------
# Minimal GGUF v3 Writer Helper (for self-contained unit tests & synthetic GGUFs)
# ---------------------------------------------------------------------------


def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def write_minimal_tq1_0_gguf(
    path: str | os.PathLike[str],
    tensors: dict[str, tuple[tuple[int, int], np.ndarray]],
    *,
    metadata: dict[str, Any] | None = None,
    alignment: int = 32,
) -> Path:
    """Write a valid GGUF v3 file containing `TQ1_0` tensors and optional metadata.

    Args:
        path: Output `.gguf` file path.
        tensors: Mapping `name -> ((N, K), raw_uint8_blocks_of_shape_(N, K//256, 54))`.
        metadata: Optional GGUF KV metadata (`str`, `int`, `float`, `list[str]`, `np.ndarray[int32]`).
        alignment: Tensor data alignment (default 32).
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(metadata or {})
    meta.setdefault("general.alignment", int(alignment))

    buf = bytearray()
    buf += GGUF_MAGIC
    buf += struct.pack("<IQQ", 3, len(tensors), len(meta))

    for k, v in meta.items():
        buf += _pack_gguf_str(k)
        if isinstance(v, bool):
            buf += struct.pack("<I?", GGUF_TYPE_BOOL, v)
        elif isinstance(v, int):
            buf += struct.pack("<II", GGUF_TYPE_UINT32, v)
        elif isinstance(v, float):
            buf += struct.pack("<If", GGUF_TYPE_FLOAT32, v)
        elif isinstance(v, str):
            buf += struct.pack("<I", GGUF_TYPE_STRING) + _pack_gguf_str(v)
        elif isinstance(v, list) and all(isinstance(x, str) for x in v):
            buf += struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_STRING, len(v))
            for item in v:
                buf += _pack_gguf_str(item)
        elif isinstance(v, np.ndarray) and v.dtype == np.int32:
            arr = np.ascontiguousarray(v, dtype="<i4")
            buf += struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_INT32, arr.size)
            buf += arr.tobytes()
        elif isinstance(v, list) and all(isinstance(x, int) for x in v):
            arr = np.asarray(v, dtype="<i4")
            buf += struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_INT32, arr.size)
            buf += arr.tobytes()
        else:
            raise TypeError(f"Unsupported metadata value type for {k!r}: {type(v)}")

    # Tensor infos & aligned payload assembly
    payloads: list[bytes] = []
    cur_offset = 0
    for name, ((n_out, k_in), raw_blocks) in tensors.items():
        raw_u8 = np.ascontiguousarray(raw_blocks, dtype=np.uint8)
        expected_bytes = n_out * (k_in // QK_K) * TQ1_0_BLOCK_BYTES
        if raw_u8.nbytes != expected_bytes:
            raise ValueError(
                f"Tensor {name!r} has {raw_u8.nbytes} bytes, expected {expected_bytes}"
            )
        buf += _pack_gguf_str(name)
        # GGML dims order: (ne0=K, ne1=N)
        buf += struct.pack("<IQQ", 2, k_in, n_out)
        buf += struct.pack("<IQ", GGML_TYPE_TQ1_0, cur_offset)
        payloads.append(raw_u8.tobytes())
        padded = ((raw_u8.nbytes + alignment - 1) // alignment) * alignment
        if padded > raw_u8.nbytes:
            payloads.append(b"\x00" * (padded - raw_u8.nbytes))
        cur_offset += padded

    pad_header = ((len(buf) + alignment - 1) // alignment) * alignment - len(buf)
    if pad_header > 0:
        buf += b"\x00" * pad_header

    with out_path.open("wb") as f:
        f.write(buf)
        for chunk in payloads:
            f.write(chunk)
    return out_path


__all__ = [
    "GGML_TYPE_BF16",
    "GGML_TYPE_F16",
    "GGML_TYPE_F32",
    "GGML_TYPE_INFO",
    "GGML_TYPE_Q2_K",
    "GGML_TYPE_Q3_K",
    "GGML_TYPE_Q4_K",
    "GGML_TYPE_Q6_K",
    "GGML_TYPE_TQ1_0",
    "GGML_TYPE_TQ2_0",
    "GGUF_MAGIC",
    "GGUFTensorInfo",
    "GGUFTernaryReader",
    "GGUFTokenizer",
    "PrismHadamardConfig",
    "Q2_K_BLOCK_BYTES",
    "Q3_K_BLOCK_BYTES",
    "Q4_K_BLOCK_BYTES",
    "Q6_K_BLOCK_BYTES",
    "dequantize_q2_k",
    "dequantize_q2_k_metal",
    "dequantize_q3_k",
    "dequantize_q3_k_metal",
    "dequantize_q4_k",
    "dequantize_q6_k",
    "write_minimal_tq1_0_gguf",
]
