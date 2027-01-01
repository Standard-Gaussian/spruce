"""Apple Silicon Metal 4 Ternary (TQ1_0 & TQ2_0) Quantized GEMV/GEMM & Hadamard Engine.

Implements bit-exact GGML ternary block formats and custom JIT-compiled Metal 4 kernels
tuned for Apple Silicon unified memory (M5 Pro / applegpu_g17s with NAX tensor ops):

1. `TQ1_0` (GGML_TYPE_TQ1_0 = 34, QK_K = 256 weights / 54 bytes = 1.6875 bpw):
   - `qs[0..31]`:  32 bytes holding elements 0..159 (5 trits/byte, base-3 fixed-point)
   - `qs[32..47]`: 16 bytes holding elements 160..239 (5 trits/byte, base-3 fixed-point)
   - `qh[0..3]`:    4 bytes holding elements 240..255 (4 trits/byte, base-3 fixed-point)
   - `d`:           2 bytes (little-endian FP16 block scale)
   Matches `LoyalAI/loyal-6gb` (`runtime/llama-cpp-explicit-post.patch`) bit-for-bit.

2. `TQ2_0` (GGML_TYPE_TQ2_0 = 35, QK_K = 256 weights / 66 bytes = 2.0625 bpw):
   - `qs[0..63]`:  64 bytes holding 256 2-bit trits (4 trits/byte, pure shift+mask ALU)
   - `d`:           2 bytes (little-endian FP16 block scale)

3. Custom Apple Silicon Metal 4 kernels:
   - `metal_tq1_0_gemv`:     4-lane/row coalesced `ushort4` + `float4`-acc decode GEMV (`M = 1..4`)
   - `metal_tq1_0_gemm_m16`: Native Metal 4 NAX (`mpp::tensor_ops::matmul2d`) tile-amortized
                             speculative verification GEMM (`M = 5..32+`) loading each 54-byte
                             `TQ1_0` weight block ONCE from DRAM across `M_TILE = 16` tokens
                             (with portable `simdgroup_matrix` fallback for pre-M5 Macs)
   - `metal_tq2_0_gemv`:     4-lane/row 2-bit shift+mask Metal GEMV (`M = 1..4`)
   - `metal_tq2_0_gemm_m16`: Native Metal 4 NAX (`mpp::tensor_ops::matmul2d`) 2-bit ternary GEMM
   - `dequantize_tq1_0_metal` / `dequantize_tq2_0_metal`: GPU block dequantizers

4. Rotated Walsh-Hadamard Fusion (`normalized-signed-sylvester-walsh-hadamard`):
   - Supports `sign_mode` in `{"explicit-post", "explicit", "identity"}`
   - Register-only zero-barrier Metal FWHT for blocks 64/128/256/512 (reusing `metal_ops.fwht_128`
     when signs are omitted on 128-wide blocks) and threadgroup Metal FWHT for 1024/2048/4096
     with fused pre/post sign multiplication.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Literal

import mlx.core as mx
import numpy as np
from mlx import nn

from sg_infer.engine.kernels.metal_ops import fwht_128

QK_K = 256
TQ1_0_BLOCK_BYTES = 54  # qs[48] + qh[4] + fp16 d (1.6875 bpw)
TQ2_0_BLOCK_BYTES = 66  # qs[64] + fp16 d         (2.0625 bpw)
TQ1_0_BPW = TQ1_0_BLOCK_BYTES * 8.0 / QK_K  # 1.6875
TQ2_0_BPW = TQ2_0_BLOCK_BYTES * 8.0 / QK_K  # 2.0625

TernaryFormat = Literal["tq1_0", "tq2_0"]
ScaleMode = Literal["absmax", "absmean"]
SignMode = Literal["explicit-post", "explicit", "identity"]

_POW3_5 = np.array([1, 3, 9, 27, 81], dtype=np.uint16)
_POW3_4 = np.array([1, 3, 9, 27], dtype=np.uint16)

_NAX_AVAILABLE: bool = (
    bool(mx.metal.is_nax_available()) if hasattr(mx.metal, "is_nax_available") else False
)


@lru_cache(maxsize=512)
def _scalar(value: int | float, dtype: mx.Dtype) -> mx.array:
    arr = mx.array(value, dtype=dtype)
    mx.eval(arr)
    return arr


# ---------------------------------------------------------------------------
# 1. Exact GGML TQ1_0 & TQ2_0 Packing / Unpacking (Bit-Exact Reference)
# ---------------------------------------------------------------------------


def _validate_k_dim(k_dim: int, label: str = "K") -> int:
    if k_dim <= 0 or k_dim % QK_K != 0:
        raise ValueError(f"{label} ({k_dim}) must be a positive multiple of QK_K={QK_K}")
    return k_dim // QK_K


def _quantize_to_trits_and_scales(
    w: mx.array | np.ndarray,
    scale_mode: ScaleMode = "absmax",
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize float weights `(..., K)` into int8 trits `{-1, 0, +1}` and FP16 block scales."""
    if isinstance(w, mx.array):
        mx.eval(w)
        w_np = np.asarray(w.astype(mx.float32), dtype=np.float32)
    else:
        w_np = np.asarray(w, dtype=np.float32)

    if w_np.ndim == 0:
        raise ValueError("Weight tensor must have at least 1 dimension")
    k_dim = w_np.shape[-1]
    n_blocks = _validate_k_dim(k_dim)
    lead = w_np.shape[:-1]
    blocks = w_np.reshape(*lead, n_blocks, QK_K)

    if scale_mode == "absmax":
        scales_f32 = np.max(np.abs(blocks), axis=-1)
    elif scale_mode == "absmean":
        scales_f32 = np.mean(np.abs(blocks), axis=-1)
    else:
        raise ValueError(f"scale_mode must be 'absmax' or 'absmean', got {scale_mode!r}")

    scales_fp16 = scales_f32.astype(np.float16)
    scales_eff = scales_fp16.astype(np.float32)
    inv_d = np.where(scales_eff > 0.0, 1.0 / np.maximum(scales_eff, 1e-12), 0.0)[..., None]
    trits = np.clip(np.rint(blocks * inv_d), -1, 1).astype(np.int8)
    return trits.reshape(*lead, k_dim), scales_fp16


def pack_tq1_0_trits(
    trits: mx.array | np.ndarray,
    scales: mx.array | np.ndarray,
) -> mx.array:
    """Pack int8 trits `{-1, 0, +1}` `(..., K)` and FP16 scales `(..., K//256)` into GGML `block_tq1_0`.

    Output shape: `(..., K // 256, 54)` with dtype `mx.uint8`.
    Matches GGML `quantize_row_tq1_0_ref` / `LoyalAI/loyal-6gb` layout bit-for-bit.
    """
    if isinstance(trits, mx.array):
        mx.eval(trits)
        t_np = np.asarray(trits, dtype=np.int8)
    else:
        t_np = np.asarray(trits, dtype=np.int8)

    if isinstance(scales, mx.array):
        mx.eval(scales)
        s_np = np.asarray(scales.astype(mx.float16), dtype=np.float16)
    else:
        s_np = np.asarray(scales, dtype=np.float16)

    if t_np.ndim == 0:
        raise ValueError("trits must have at least 1 dimension")
    k_dim = t_np.shape[-1]
    n_blocks = _validate_k_dim(k_dim)
    lead = t_np.shape[:-1]
    if s_np.shape != (*lead, n_blocks):
        raise ValueError(f"Expected scales shape {(*lead, n_blocks)}, got {s_np.shape}")
    if np.any((t_np < -1) | (t_np > 1)):
        raise ValueError("trits must contain values strictly in {-1, 0, +1}")

    v = t_np.reshape(*lead, n_blocks, QK_K).astype(np.uint16) + 1  # in {0, 1, 2}
    out = np.empty((*lead, n_blocks, TQ1_0_BLOCK_BYTES), dtype=np.uint8)

    # qs[0..31]: elements r < 160 -> qs[r % 32], trit r // 32 (5 trits/byte)
    q_lo = (
        v[..., 0:32] * 81
        + v[..., 32:64] * 27
        + v[..., 64:96] * 9
        + v[..., 96:128] * 3
        + v[..., 128:160]
    )
    out[..., 0:32] = ((q_lo * 256 + 242) // 243).astype(np.uint8)

    # qs[32..47]: elements 160 <= r < 240 -> qs[32 + (r-160)%16], trit (r-160)//16
    q_mid = (
        v[..., 160:176] * 81
        + v[..., 176:192] * 27
        + v[..., 192:208] * 9
        + v[..., 208:224] * 3
        + v[..., 224:240]
    )
    out[..., 32:48] = ((q_mid * 256 + 242) // 243).astype(np.uint8)

    # qh[0..3]: elements 240 <= r < 256 -> qh[(r-240)%4], trit (r-240)//4 (4 trits/byte)
    q_hi = (
        v[..., 240:244] * 27
        + v[..., 244:248] * 9
        + v[..., 248:252] * 3
        + v[..., 252:256]
    )
    out[..., 48:52] = ((q_hi * 256 + 80) // 81).astype(np.uint8)

    # d: little-endian fp16 scale at bytes 52..53
    d_le = np.ascontiguousarray(s_np, dtype="<f2")
    out[..., 52:54] = d_le.view(np.uint8).reshape(*lead, n_blocks, 2)

    return mx.array(out, dtype=mx.uint8)


def quantize_tq1_0(
    w: mx.array | np.ndarray,
    *,
    scale_mode: ScaleMode = "absmax",
) -> mx.array:
    """Quantize float weight tensor `(..., K)` into exact GGML `block_tq1_0` bytes `(..., K//256, 54)`."""
    trits, scales = _quantize_to_trits_and_scales(w, scale_mode=scale_mode)
    return pack_tq1_0_trits(trits, scales)


def unpack_tq1_0_trits_and_scales(blocks: mx.array | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decode GGML `block_tq1_0` bytes `(..., n_blocks, 54)` into `(trits_int8, scales_fp16)`.

    Uses the exact branchless GGML base-3 decode formula:
        q = uint8(b * 3^n); trit = int((uint16(q) * 3) >> 8) - 1
    """
    if isinstance(blocks, mx.array):
        mx.eval(blocks)
        raw = np.asarray(blocks, dtype=np.uint8)
    else:
        raw = np.asarray(blocks, dtype=np.uint8)

    if raw.ndim < 2 or raw.shape[-1] != TQ1_0_BLOCK_BYTES:
        raise ValueError(
            f"Expected TQ1_0 blocks shape (..., n_blocks, {TQ1_0_BLOCK_BYTES}), got {raw.shape}"
        )

    lead = raw.shape[:-2]
    n_blocks = raw.shape[-2]
    trits = np.empty((*lead, n_blocks, QK_K), dtype=np.int8)

    # qs[0..31] -> elements n*32 .. (n+1)*32 - 1 for n in 0..4
    qs_lo = raw[..., 0:32].astype(np.uint16)
    for n in range(5):
        q = (qs_lo * _POW3_5[n]) & 0xFF
        trits[..., n * 32 : (n + 1) * 32] = ((q * 3) >> 8).astype(np.int8) - 1

    # qs[32..47] -> elements 160 + n*16 .. 160 + (n+1)*16 - 1 for n in 0..4
    qs_mid = raw[..., 32:48].astype(np.uint16)
    for n in range(5):
        q = (qs_mid * _POW3_5[n]) & 0xFF
        trits[..., 160 + n * 16 : 160 + (n + 1) * 16] = ((q * 3) >> 8).astype(np.int8) - 1

    # qh[0..3] -> elements 240 + n*4 .. 240 + (n+1)*4 - 1 for n in 0..3
    qh = raw[..., 48:52].astype(np.uint16)
    for n in range(4):
        q = (qh * _POW3_4[n]) & 0xFF
        trits[..., 240 + n * 4 : 240 + (n + 1) * 4] = ((q * 3) >> 8).astype(np.int8) - 1

    # d: little-endian fp16 at bytes 52..53
    d_bytes = np.ascontiguousarray(raw[..., 52:54])
    scales = d_bytes.view("<f2").reshape(*lead, n_blocks).astype(np.float16)

    return trits.reshape(*lead, n_blocks * QK_K), scales


def unpack_tq1_0(blocks: mx.array | np.ndarray, dtype: mx.Dtype = mx.float32) -> mx.array:
    """Reference CPU unpack of GGML `block_tq1_0` `(..., n_blocks, 54)` into float tensor `(..., K)`."""
    trits, scales = unpack_tq1_0_trits_and_scales(blocks)
    lead = scales.shape[:-1]
    n_blocks = scales.shape[-1]
    out = (
        trits.reshape(*lead, n_blocks, QK_K).astype(np.float32)
        * scales.astype(np.float32)[..., None]
    ).reshape(*lead, n_blocks * QK_K)
    return mx.array(out, dtype=mx.float32).astype(dtype)


def pack_tq2_0_trits(
    trits: mx.array | np.ndarray,
    scales: mx.array | np.ndarray,
) -> mx.array:
    """Pack int8 trits `{-1, 0, +1}` `(..., K)` and FP16 scales `(..., K//256)` into GGML `block_tq2_0`.

    Output shape: `(..., K // 256, 66)` with dtype `mx.uint8`.
    Each 128-weight half uses 32 bytes; byte `l` packs elements `(l, l+32, l+64, l+96)` at
    2-bit shifts `(0, 2, 4, 6)` with encoding `trit + 1 in {0, 1, 2}`.
    """
    if isinstance(trits, mx.array):
        mx.eval(trits)
        t_np = np.asarray(trits, dtype=np.int8)
    else:
        t_np = np.asarray(trits, dtype=np.int8)

    if isinstance(scales, mx.array):
        mx.eval(scales)
        s_np = np.asarray(scales.astype(mx.float16), dtype=np.float16)
    else:
        s_np = np.asarray(scales, dtype=np.float16)

    if t_np.ndim == 0:
        raise ValueError("trits must have at least 1 dimension")
    k_dim = t_np.shape[-1]
    n_blocks = _validate_k_dim(k_dim)
    lead = t_np.shape[:-1]
    if s_np.shape != (*lead, n_blocks):
        raise ValueError(f"Expected scales shape {(*lead, n_blocks)}, got {s_np.shape}")
    if np.any((t_np < -1) | (t_np > 1)):
        raise ValueError("trits must contain values strictly in {-1, 0, +1}")

    v = (t_np.reshape(*lead, n_blocks, QK_K) + 1).astype(np.uint8)
    out = np.empty((*lead, n_blocks, TQ2_0_BLOCK_BYTES), dtype=np.uint8)

    out[..., 0:32] = (
        v[..., 0:32]
        | (v[..., 32:64] << 2)
        | (v[..., 64:96] << 4)
        | (v[..., 96:128] << 6)
    )
    out[..., 32:64] = (
        v[..., 128:160]
        | (v[..., 160:192] << 2)
        | (v[..., 192:224] << 4)
        | (v[..., 224:256] << 6)
    )
    d_le = np.ascontiguousarray(s_np, dtype="<f2")
    out[..., 64:66] = d_le.view(np.uint8).reshape(*lead, n_blocks, 2)

    return mx.array(out, dtype=mx.uint8)


def quantize_tq2_0(
    w: mx.array | np.ndarray,
    *,
    scale_mode: ScaleMode = "absmax",
) -> mx.array:
    """Quantize float weight tensor `(..., K)` into exact GGML `block_tq2_0` bytes `(..., K//256, 66)`."""
    trits, scales = _quantize_to_trits_and_scales(w, scale_mode=scale_mode)
    return pack_tq2_0_trits(trits, scales)


def unpack_tq2_0_trits_and_scales(blocks: mx.array | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decode GGML `block_tq2_0` bytes `(..., n_blocks, 66)` into `(trits_int8, scales_fp16)`."""
    if isinstance(blocks, mx.array):
        mx.eval(blocks)
        raw = np.asarray(blocks, dtype=np.uint8)
    else:
        raw = np.asarray(blocks, dtype=np.uint8)

    if raw.ndim < 2 or raw.shape[-1] != TQ2_0_BLOCK_BYTES:
        raise ValueError(
            f"Expected TQ2_0 blocks shape (..., n_blocks, {TQ2_0_BLOCK_BYTES}), got {raw.shape}"
        )

    lead = raw.shape[:-2]
    n_blocks = raw.shape[-2]
    trits = np.empty((*lead, n_blocks, QK_K), dtype=np.int8)

    q0 = raw[..., 0:32]
    q1 = raw[..., 32:64]
    for k in range(4):
        shift = 2 * k
        trits[..., k * 32 : (k + 1) * 32] = ((q0 >> shift) & 3).astype(np.int8) - 1
        trits[..., 128 + k * 32 : 128 + (k + 1) * 32] = ((q1 >> shift) & 3).astype(np.int8) - 1

    d_bytes = np.ascontiguousarray(raw[..., 64:66])
    scales = d_bytes.view("<f2").reshape(*lead, n_blocks).astype(np.float16)
    return trits.reshape(*lead, n_blocks * QK_K), scales


def unpack_tq2_0(blocks: mx.array | np.ndarray, dtype: mx.Dtype = mx.float32) -> mx.array:
    """Reference CPU unpack of GGML `block_tq2_0` `(..., n_blocks, 66)` into float tensor `(..., K)`."""
    trits, scales = unpack_tq2_0_trits_and_scales(blocks)
    lead = scales.shape[:-1]
    n_blocks = scales.shape[-1]
    out = (
        trits.reshape(*lead, n_blocks, QK_K).astype(np.float32)
        * scales.astype(np.float32)[..., None]
    ).reshape(*lead, n_blocks * QK_K)
    return mx.array(out, dtype=mx.float32).astype(dtype)


def convert_tq1_0_to_tq2_0(blocks_tq1: mx.array | np.ndarray) -> mx.array:
    """Losslessly convert GGML `TQ1_0` blocks into exact bit-equivalent `TQ2_0` blocks."""
    trits, scales = unpack_tq1_0_trits_and_scales(blocks_tq1)
    return pack_tq2_0_trits(trits, scales)


# ---------------------------------------------------------------------------
# 2. Metal GPU Dequantization Kernels (TQ1_0 & TQ2_0)
# ---------------------------------------------------------------------------

_DEQUANT_TQ1_0_HEADER = """
inline int tq1_0_trit(uchar b, uint n) {
    constexpr uchar pow3[5] = {1, 3, 9, 27, 81};
    uchar q = uchar(b * pow3[n]);
    return int((ushort(q) * 3u) >> 8) - 1;
}
"""

_DEQUANT_TQ1_0_SOURCE = """
    uint blk_idx = threadgroup_position_in_grid.x;
    uint r = thread_position_in_threadgroup.x; // 0..255
    const device uchar* blk = w_tq1 + size_t(blk_idx) * 54u;

    int trit;
    if (r < 160u) {
        trit = tq1_0_trit(blk[r & 31u], r >> 5u);
    } else if (r < 240u) {
        uint s = r - 160u;
        trit = tq1_0_trit(blk[32u + (s & 15u)], s >> 4u);
    } else {
        uint s = r - 240u;
        trit = tq1_0_trit(blk[48u + (s & 3u)], s >> 2u);
    }
    ushort d_bits = ushort(blk[52]) | (ushort(blk[53]) << 8);
    float d = float(as_type<half>(d_bits));
    out[size_t(blk_idx) * 256u + size_t(r)] = static_cast<T>(d * float(trit));
"""

_dequant_tq1_0_kernel = mx.fast.metal_kernel(
    name="sg_dequant_tq1_0",
    input_names=["w_tq1"],
    output_names=["out"],
    source=_DEQUANT_TQ1_0_SOURCE,
    header=_DEQUANT_TQ1_0_HEADER,
)


def dequantize_tq1_0_metal(w_tq1: mx.array, dtype: mx.Dtype = mx.float16) -> mx.array:
    """Dequantize GGML `block_tq1_0` `(..., n_blocks, 54)` directly on Apple Silicon GPU."""
    if w_tq1.ndim < 2 or w_tq1.shape[-1] != TQ1_0_BLOCK_BYTES:
        raise ValueError(f"Expected (..., n_blocks, 54), got {w_tq1.shape}")
    lead = w_tq1.shape[:-2]
    n_blocks = w_tq1.shape[-2]
    total_blocks = w_tq1.size // TQ1_0_BLOCK_BYTES
    out_shape = (*lead, n_blocks * QK_K)
    if total_blocks == 0:
        return mx.zeros(out_shape, dtype=dtype)
    w_contig = mx.contiguous(w_tq1)
    return _dequant_tq1_0_kernel(
        inputs=[w_contig],
        template=[("T", dtype)],
        grid=(total_blocks * QK_K, 1, 1),
        threadgroup=(QK_K, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[dtype],
    )[0]


_DEQUANT_TQ2_0_SOURCE = """
    uint blk_idx = threadgroup_position_in_grid.x;
    uint r = thread_position_in_threadgroup.x; // 0..255
    const device uchar* blk = w_tq2 + size_t(blk_idx) * 66u;

    uint half_idx = r >> 7u;        // 0 or 1
    uint sub = r & 127u;            // 0..127
    uint l = sub & 31u;             // byte within half (0..31)
    uint shift = (sub >> 5u) * 2u;  // 0, 2, 4, 6
    uchar q = blk[half_idx * 32u + l];
    int trit = int((q >> shift) & 3u) - 1;

    ushort d_bits = ushort(blk[64]) | (ushort(blk[65]) << 8);
    float d = float(as_type<half>(d_bits));
    out[size_t(blk_idx) * 256u + size_t(r)] = static_cast<T>(d * float(trit));
"""

_dequant_tq2_0_kernel = mx.fast.metal_kernel(
    name="sg_dequant_tq2_0",
    input_names=["w_tq2"],
    output_names=["out"],
    source=_DEQUANT_TQ2_0_SOURCE,
)


def dequantize_tq2_0_metal(w_tq2: mx.array, dtype: mx.Dtype = mx.float16) -> mx.array:
    """Dequantize GGML `block_tq2_0` `(..., n_blocks, 66)` directly on Apple Silicon GPU."""
    if w_tq2.ndim < 2 or w_tq2.shape[-1] != TQ2_0_BLOCK_BYTES:
        raise ValueError(f"Expected (..., n_blocks, 66), got {w_tq2.shape}")
    lead = w_tq2.shape[:-2]
    n_blocks = w_tq2.shape[-2]
    total_blocks = w_tq2.size // TQ2_0_BLOCK_BYTES
    out_shape = (*lead, n_blocks * QK_K)
    if total_blocks == 0:
        return mx.zeros(out_shape, dtype=dtype)
    w_contig = mx.contiguous(w_tq2)
    return _dequant_tq2_0_kernel(
        inputs=[w_contig],
        template=[("T", dtype)],
        grid=(total_blocks * QK_K, 1, 1),
        threadgroup=(QK_K, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[dtype],
    )[0]


# ---------------------------------------------------------------------------
# 3. Custom Metal Kernel: `metal_tq1_0_gemv` (M = 1..4, 4 lanes/row coalesced)
# ---------------------------------------------------------------------------
# Empirically tuned on Apple M5 Pro (`applegpu_g17s`):
# - 4 lanes cooperate per 54-byte TQ1_0 block -> 8 rows per SIMDgroup * RPW
# - Coalesced 2-byte-aligned `ushort4` (qs[0..31]) + `ushort2` (qs[32..47]) + `uchar` (qh)
# - Branchless base-3 recurrence `p = (p & 0xFF) * 3; v = float4(p >> 8)` in {0, 1, 2}
#   with pre-accumulated `xsum` subtraction once per block -> zero `- 1` ops
# - Pure float32 internal accumulation -> < 1e-6 FP32 error and < 8e-4 FP16 error!

_TQ1_0_GEMV_4L_SOURCE = """
    constexpr uint NSG = TG / 32u;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint row_in_sg = lane >> 2u;     // 0..7 (8 rows/SG)
    uint lk = lane & 3u;             // 0..3 (4 lanes/row)
    uint row0 = (threadgroup_position_in_grid.x * NSG + sg) * (8u * RPW) + row_in_sg;
    uint nrows = uint(n_out);
    uint nb = uint(n_blocks);
    size_t row_bytes = size_t(nb) * 54u;
    size_t k_dim = size_t(nb) * 256u;

    float acc[RPW][M_COLS];
    #pragma unroll
    for (uint r = 0u; r < RPW; r++) {
        #pragma unroll
        for (uint m = 0u; m < M_COLS; m++) {
            acc[r][m] = 0.0f;
        }
    }

    uint b4 = lk * 2u;
    uint off_lo = b4 * 4u;
    uint off_mid = lk * 4u;

    for (uint ib = 0u; ib < nb; ib++) {
        size_t x_blk = size_t(ib) * 256u;

        if (M_COLS == 1) {
            const device T* xb = x + x_blk;
            float4 x0a = float4(float(xb[off_lo+0u]), float(xb[off_lo+1u]), float(xb[off_lo+2u]), float(xb[off_lo+3u]));
            float4 x0b = float4(float(xb[off_lo+4u]), float(xb[off_lo+5u]), float(xb[off_lo+6u]), float(xb[off_lo+7u]));
            float4 x1a = float4(float(xb[32u+off_lo+0u]), float(xb[32u+off_lo+1u]), float(xb[32u+off_lo+2u]), float(xb[32u+off_lo+3u]));
            float4 x1b = float4(float(xb[32u+off_lo+4u]), float(xb[32u+off_lo+5u]), float(xb[32u+off_lo+6u]), float(xb[32u+off_lo+7u]));
            float4 x2a = float4(float(xb[64u+off_lo+0u]), float(xb[64u+off_lo+1u]), float(xb[64u+off_lo+2u]), float(xb[64u+off_lo+3u]));
            float4 x2b = float4(float(xb[64u+off_lo+4u]), float(xb[64u+off_lo+5u]), float(xb[64u+off_lo+6u]), float(xb[64u+off_lo+7u]));
            float4 x3a = float4(float(xb[96u+off_lo+0u]), float(xb[96u+off_lo+1u]), float(xb[96u+off_lo+2u]), float(xb[96u+off_lo+3u]));
            float4 x3b = float4(float(xb[96u+off_lo+4u]), float(xb[96u+off_lo+5u]), float(xb[96u+off_lo+6u]), float(xb[96u+off_lo+7u]));
            float4 x4a = float4(float(xb[128u+off_lo+0u]), float(xb[128u+off_lo+1u]), float(xb[128u+off_lo+2u]), float(xb[128u+off_lo+3u]));
            float4 x4b = float4(float(xb[128u+off_lo+4u]), float(xb[128u+off_lo+5u]), float(xb[128u+off_lo+6u]), float(xb[128u+off_lo+7u]));

            float4 y0 = float4(float(xb[160u+off_mid+0u]), float(xb[160u+off_mid+1u]), float(xb[160u+off_mid+2u]), float(xb[160u+off_mid+3u]));
            float4 y1 = float4(float(xb[176u+off_mid+0u]), float(xb[176u+off_mid+1u]), float(xb[176u+off_mid+2u]), float(xb[176u+off_mid+3u]));
            float4 y2 = float4(float(xb[192u+off_mid+0u]), float(xb[192u+off_mid+1u]), float(xb[192u+off_mid+2u]), float(xb[192u+off_mid+3u]));
            float4 y3 = float4(float(xb[208u+off_mid+0u]), float(xb[208u+off_mid+1u]), float(xb[208u+off_mid+2u]), float(xb[208u+off_mid+3u]));
            float4 y4 = float4(float(xb[224u+off_mid+0u]), float(xb[224u+off_mid+1u]), float(xb[224u+off_mid+2u]), float(xb[224u+off_mid+3u]));
            float4 z  = float4(float(xb[240u+lk]), float(xb[244u+lk]), float(xb[248u+lk]), float(xb[252u+lk]));

            float4 xs = (x0a + x0b) + (x1a + x1b) + (x2a + x2b) + (x3a + x3b) + (x4a + x4b)
                      + (y0 + y1) + (y2 + y3) + (y4 + z);
            float xsum = (xs.x + xs.y) + (xs.z + xs.w);

            size_t blk_off = size_t(ib) * 54u;
            #pragma unroll
            for (uint r = 0u; r < RPW; r++) {
                uint row = row0 + r * 8u;
                if (row < nrows) {
                    const device uchar* blk = w_tq1 + size_t(row) * row_bytes + blk_off;
                    const device ushort* blk16 = (const device ushort*)blk;
                    ushort4 wa = ((const device ushort4*)blk16)[lk];
                    ushort2 wb = ((const device ushort2*)(blk16 + 16u))[lk];
                    uchar qh = blk[48u + lk];
                    float d = float(as_type<half>(blk16[26]));

                    ushort4 pa = ushort4(wa.x & 0xFFu, wa.x >> 8u, wa.y & 0xFFu, wa.y >> 8u) * 3u;
                    ushort4 pb = ushort4(wa.z & 0xFFu, wa.z >> 8u, wa.w & 0xFFu, wa.w >> 8u) * 3u;
                    float4 sa = float4(pa >> 8u) * x0a; float4 sb = float4(pb >> 8u) * x0b;
                    pa = (pa & 0xFFu) * 3u; pb = (pb & 0xFFu) * 3u;
                    sa = metal::fma(float4(pa >> 8u), x1a, sa); sb = metal::fma(float4(pb >> 8u), x1b, sb);
                    pa = (pa & 0xFFu) * 3u; pb = (pb & 0xFFu) * 3u;
                    sa = metal::fma(float4(pa >> 8u), x2a, sa); sb = metal::fma(float4(pb >> 8u), x2b, sb);
                    pa = (pa & 0xFFu) * 3u; pb = (pb & 0xFFu) * 3u;
                    sa = metal::fma(float4(pa >> 8u), x3a, sa); sb = metal::fma(float4(pb >> 8u), x3b, sb);
                    pa = (pa & 0xFFu) * 3u; pb = (pb & 0xFFu) * 3u;
                    sa = metal::fma(float4(pa >> 8u), x4a, sa); sb = metal::fma(float4(pb >> 8u), x4b, sb);

                    ushort4 pc = ushort4(wb.x & 0xFFu, wb.x >> 8u, wb.y & 0xFFu, wb.y >> 8u) * 3u;
                    sa = metal::fma(float4(pc >> 8u), y0, sa);
                    pc = (pc & 0xFFu) * 3u; sb = metal::fma(float4(pc >> 8u), y1, sb);
                    pc = (pc & 0xFFu) * 3u; sa = metal::fma(float4(pc >> 8u), y2, sa);
                    pc = (pc & 0xFFu) * 3u; sb = metal::fma(float4(pc >> 8u), y3, sb);
                    pc = (pc & 0xFFu) * 3u; sa = metal::fma(float4(pc >> 8u), y4, sa);

                    ushort ph = ushort(qh) * 3u;
                    float hz0 = float(ph >> 8u); ph = (ph & 0xFFu) * 3u;
                    float hz1 = float(ph >> 8u); ph = (ph & 0xFFu) * 3u;
                    float hz2 = float(ph >> 8u); ph = (ph & 0xFFu) * 3u;
                    float hz3 = float(ph >> 8u);
                    sb = metal::fma(float4(hz0, hz1, hz2, hz3), z, sb);

                    float4 st = sa + sb;
                    acc[r][0] = metal::fma(d, (st.x + st.y) + (st.z + st.w) - xsum, acc[r][0]);
                }
            }
        } else {
            // Zero-spill M_COLS in {2, 3, 4}: decode weights ONCE per row and stream x[m] from L1!
            size_t blk_off = size_t(ib) * 54u;
            #pragma unroll
            for (uint r = 0u; r < RPW; r++) {
                uint row = row0 + r * 8u;
                if (row < nrows) {
                    const device uchar* blk = w_tq1 + size_t(row) * row_bytes + blk_off;
                    const device ushort* blk16 = (const device ushort*)blk;
                    ushort4 wa = ((const device ushort4*)blk16)[lk];
                    ushort2 wb = ((const device ushort2*)(blk16 + 16u))[lk];
                    uchar qh = blk[48u + lk];
                    float d = float(as_type<half>(blk16[26]));
                    float nd = -d;

                    ushort4 pa = ushort4(wa.x & 0xFFu, wa.x >> 8u, wa.y & 0xFFu, wa.y >> 8u) * 3u;
                    ushort4 pb = ushort4(wa.z & 0xFFu, wa.z >> 8u, wa.w & 0xFFu, wa.w >> 8u) * 3u;
                    float4 t0a = metal::fma(float4(pa >> 8u), d, nd), t0b = metal::fma(float4(pb >> 8u), d, nd);
                    pa = (pa & 0xFFu) * 3u; pb = (pb & 0xFFu) * 3u;
                    float4 t1a = metal::fma(float4(pa >> 8u), d, nd), t1b = metal::fma(float4(pb >> 8u), d, nd);
                    pa = (pa & 0xFFu) * 3u; pb = (pb & 0xFFu) * 3u;
                    float4 t2a = metal::fma(float4(pa >> 8u), d, nd), t2b = metal::fma(float4(pb >> 8u), d, nd);
                    pa = (pa & 0xFFu) * 3u; pb = (pb & 0xFFu) * 3u;
                    float4 t3a = metal::fma(float4(pa >> 8u), d, nd), t3b = metal::fma(float4(pb >> 8u), d, nd);
                    pa = (pa & 0xFFu) * 3u; pb = (pb & 0xFFu) * 3u;
                    float4 t4a = metal::fma(float4(pa >> 8u), d, nd), t4b = metal::fma(float4(pb >> 8u), d, nd);

                    ushort4 pc = ushort4(wb.x & 0xFFu, wb.x >> 8u, wb.y & 0xFFu, wb.y >> 8u) * 3u;
                    float4 u0 = metal::fma(float4(pc >> 8u), d, nd); pc = (pc & 0xFFu) * 3u;
                    float4 u1 = metal::fma(float4(pc >> 8u), d, nd); pc = (pc & 0xFFu) * 3u;
                    float4 u2 = metal::fma(float4(pc >> 8u), d, nd); pc = (pc & 0xFFu) * 3u;
                    float4 u3 = metal::fma(float4(pc >> 8u), d, nd); pc = (pc & 0xFFu) * 3u;
                    float4 u4 = metal::fma(float4(pc >> 8u), d, nd);

                    ushort ph = ushort(qh) * 3u;
                    float hz0 = metal::fma(float(ph >> 8u), d, nd); ph = (ph & 0xFFu) * 3u;
                    float hz1 = metal::fma(float(ph >> 8u), d, nd); ph = (ph & 0xFFu) * 3u;
                    float hz2 = metal::fma(float(ph >> 8u), d, nd); ph = (ph & 0xFFu) * 3u;
                    float hz3 = metal::fma(float(ph >> 8u), d, nd);
                    float4 tz = float4(hz0, hz1, hz2, hz3);

                    #pragma unroll
                    for (uint m = 0u; m < M_COLS; m++) {
                        const device T* xb = x + size_t(m) * k_dim + x_blk;
                        float4 sa = t0a * float4(float(xb[off_lo+0u]), float(xb[off_lo+1u]), float(xb[off_lo+2u]), float(xb[off_lo+3u]));
                        float4 sb = t0b * float4(float(xb[off_lo+4u]), float(xb[off_lo+5u]), float(xb[off_lo+6u]), float(xb[off_lo+7u]));
                        sa = metal::fma(t1a, float4(float(xb[32u+off_lo+0u]), float(xb[32u+off_lo+1u]), float(xb[32u+off_lo+2u]), float(xb[32u+off_lo+3u])), sa);
                        sb = metal::fma(t1b, float4(float(xb[32u+off_lo+4u]), float(xb[32u+off_lo+5u]), float(xb[32u+off_lo+6u]), float(xb[32u+off_lo+7u])), sb);
                        sa = metal::fma(t2a, float4(float(xb[64u+off_lo+0u]), float(xb[64u+off_lo+1u]), float(xb[64u+off_lo+2u]), float(xb[64u+off_lo+3u])), sa);
                        sb = metal::fma(t2b, float4(float(xb[64u+off_lo+4u]), float(xb[64u+off_lo+5u]), float(xb[64u+off_lo+6u]), float(xb[64u+off_lo+7u])), sb);
                        sa = metal::fma(t3a, float4(float(xb[96u+off_lo+0u]), float(xb[96u+off_lo+1u]), float(xb[96u+off_lo+2u]), float(xb[96u+off_lo+3u])), sa);
                        sb = metal::fma(t3b, float4(float(xb[96u+off_lo+4u]), float(xb[96u+off_lo+5u]), float(xb[96u+off_lo+6u]), float(xb[96u+off_lo+7u])), sb);
                        sa = metal::fma(t4a, float4(float(xb[128u+off_lo+0u]), float(xb[128u+off_lo+1u]), float(xb[128u+off_lo+2u]), float(xb[128u+off_lo+3u])), sa);
                        sb = metal::fma(t4b, float4(float(xb[128u+off_lo+4u]), float(xb[128u+off_lo+5u]), float(xb[128u+off_lo+6u]), float(xb[128u+off_lo+7u])), sb);
                        sa = metal::fma(u0, float4(float(xb[160u+off_mid+0u]), float(xb[160u+off_mid+1u]), float(xb[160u+off_mid+2u]), float(xb[160u+off_mid+3u])), sa);
                        sb = metal::fma(u1, float4(float(xb[176u+off_mid+0u]), float(xb[176u+off_mid+1u]), float(xb[176u+off_mid+2u]), float(xb[176u+off_mid+3u])), sb);
                        sa = metal::fma(u2, float4(float(xb[192u+off_mid+0u]), float(xb[192u+off_mid+1u]), float(xb[192u+off_mid+2u]), float(xb[192u+off_mid+3u])), sa);
                        sb = metal::fma(u3, float4(float(xb[208u+off_mid+0u]), float(xb[208u+off_mid+1u]), float(xb[208u+off_mid+2u]), float(xb[208u+off_mid+3u])), sb);
                        sa = metal::fma(u4, float4(float(xb[224u+off_mid+0u]), float(xb[224u+off_mid+1u]), float(xb[224u+off_mid+2u]), float(xb[224u+off_mid+3u])), sa);
                        sb = metal::fma(tz, float4(float(xb[240u+lk]), float(xb[244u+lk]), float(xb[248u+lk]), float(xb[252u+lk])), sb);
                        float4 st = sa + sb;
                        acc[r][m] += (st.x + st.y) + (st.z + st.w);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (uint r = 0u; r < RPW; r++) {
        uint row = row0 + r * 8u;
        #pragma unroll
        for (uint m = 0u; m < M_COLS; m++) {
            float v = acc[r][m];
            v += simd_shuffle_xor(v, ushort(1));
            v += simd_shuffle_xor(v, ushort(2));
            if (lk == 0u && row < nrows) {
                out[size_t(m) * size_t(nrows) + size_t(row)] = static_cast<T>(v);
            }
        }
    }
"""

_tq1_0_gemv_kernel = mx.fast.metal_kernel(
    name="sg_tq1_0_gemv_4l",
    input_names=["x", "w_tq1", "n_out", "n_blocks"],
    output_names=["out"],
    source=_TQ1_0_GEMV_4L_SOURCE,
)


def metal_tq1_0_gemv(
    x: mx.array,
    w_tq1: mx.array,
    *,
    rpw: int = 2,
    tg: int = 64,
) -> mx.array:
    """SIMDgroup-parallel 4-lane/row Metal GEMV for raw GGML `TQ1_0` weights (`M = 1..4`).

    Args:
        x: Input activations `(..., K)` with `M = x.size // K` (fp16/bf16/fp32).
        w_tq1: Packed `TQ1_0` weights `(N, K // 256, 54)` (`mx.uint8`).
        rpw: Row-unroll passes per 4-lane group (`1`, `2`, or `4`, default `2`).
        tg: Threads per threadgroup (multiple of 32, default `64` — empirically optimal on M5 Pro).

    Returns:
        Output tensor of shape `(*x.shape[:-1], N)` matching `x.dtype`.
    """
    if w_tq1.ndim != 3 or w_tq1.shape[2] != TQ1_0_BLOCK_BYTES:
        raise ValueError(f"Expected w_tq1 shape (N, n_blocks, 54), got {w_tq1.shape}")
    if rpw not in (1, 2, 4):
        raise ValueError(f"rpw must be 1, 2, or 4, got {rpw}")
    if tg % 32 != 0 or tg < 32 or tg > 512:
        raise ValueError(f"tg must be a multiple of 32 in [32, 512], got {tg}")

    orig_lead = x.shape[:-1]
    k_dim = x.shape[-1]
    n_out, n_blocks, _ = w_tq1.shape
    if n_blocks * QK_K != k_dim:
        raise ValueError(f"Weight K={n_blocks * QK_K} does not match x last dim {k_dim}")

    m_cols = x.size // k_dim
    out_shape = (*orig_lead, n_out)
    if m_cols == 0 or n_out == 0:
        return mx.zeros(out_shape, dtype=x.dtype)
    if m_cols > 4 or (_NAX_AVAILABLE and m_cols >= 3):
        return metal_tq1_0_gemm_m16(x, w_tq1)

    eff_rpw = 1 if (m_cols >= 2 or n_out <= 2048) else rpw
    x_2d = mx.contiguous(x.reshape(m_cols, k_dim))
    w_contig = mx.contiguous(w_tq1)
    nsg = tg // 32
    rows_per_tg = nsg * 8 * eff_rpw
    n_tg = (n_out + rows_per_tg - 1) // rows_per_tg

    out_2d = _tq1_0_gemv_kernel(
        inputs=[
            x_2d,
            w_contig,
            _scalar(n_out, mx.uint32),
            _scalar(n_blocks, mx.uint32),
        ],
        template=[
            ("T", x.dtype),
            ("M_COLS", m_cols),
            ("RPW", eff_rpw),
            ("TG", tg),
        ],
        grid=(n_tg * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(m_cols, n_out)],
        output_dtypes=[x.dtype],
    )[0]
    return out_2d.reshape(out_shape)


# ---------------------------------------------------------------------------
# 4. Custom Metal 4 NAX Kernel: `metal_tq1_0_gemm_m16` (Speculative Verify M = 5..32+)
# ---------------------------------------------------------------------------
# Native Apple M5 Pro Metal 4 Neural Accelerator (`mpp::tensor_ops::matmul2d`)!
# - Loads each 54-byte TQ1_0 block ONCE from DRAM across all BM=16 tokens
# - Zero `x_sh` copy: slices `device T* x` directly via `metal::tensor::slice`
# - Decodes BK=64 weight strips into threadgroup `w_sh[BN * 64]` (8 KB) and
#   executes hardware NAX `matmul2d` directly on M5 Pro tensor cores!
# - Supports float16, bfloat16, and float32 natively with float32 accumulation!
# - Also includes a portable `simdgroup_half8x8` fallback for pre-M5 Macs.

_NAX_HEADER = """
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
"""

_TQ1_0_GEMM_M16_NAX_SOURCE = """
    constexpr uint BM = 16u;
    constexpr uint BK = 64u;
    constexpr uint TG = NSG * 32u;
    constexpr uint ROWS_PER_PASS = TG / 4u;
    constexpr uint RP = BN / ROWS_PER_PASS;

    uint tid = thread_position_in_threadgroup.x;
    uint n_base = threadgroup_position_in_grid.x * BN;
    uint m_base = threadgroup_position_in_grid.y * BM;
    uint nrows = uint(n_out);
    uint m_tot = uint(m_rows);
    uint nb = uint(n_blocks);
    size_t k_dim = size_t(nb) * 256u;
    size_t row_bytes = size_t(nb) * 54u;

    threadgroup T w_sh[BN * BK];

    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA_all = tensor<device T, dextents<int, 2>, tensor_inline>(
        const_cast<device T*>((const device T*)x), dextents<int, 2>(int(k_dim), int(m_tot))
    );
    auto tB = tensor<threadgroup T, dextents<int, 2>, tensor_inline>(w_sh, dextents<int, 2>(int(BK), int(BN)));
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA_all), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    uint r_t = tid >> 2u;
    uint lk  = tid & 3u;

    for (uint ib = 0u; ib < nb; ib++) {
        int k_blk = int(ib) * 256;
        size_t blk_off = size_t(ib) * 54u;

        ushort4 pa[RP], pb[RP], pc[RP];
        uchar qh[RP];
        float d[RP];

        #pragma unroll
        for (uint p = 0u; p < RP; p++) {
            uint row = n_base + p * ROWS_PER_PASS + r_t;
            if (row < nrows) {
                const device uchar* blk = w_tq1 + size_t(row) * row_bytes + blk_off;
                const device ushort* blk16 = (const device ushort*)blk;
                ushort4 wa = ((const device ushort4*)blk16)[lk];
                ushort2 wb = ((const device ushort2*)(blk16 + 16u))[lk];
                qh[p] = blk[48u + lk];
                d[p]  = float(as_type<half>(blk16[26]));
                pa[p] = ushort4(wa.x & 0xFFu, wa.x >> 8u, wa.y & 0xFFu, wa.y >> 8u);
                pb[p] = ushort4(wa.z & 0xFFu, wa.z >> 8u, wa.w & 0xFFu, wa.w >> 8u);
                pc[p] = ushort4(wb.x & 0xFFu, wb.x >> 8u, wb.y & 0xFFu, wb.y >> 8u);
            } else {
                pa[p] = ushort4(0u); pb[p] = ushort4(0u); pc[p] = ushort4(0u);
                qh[p] = 0u; d[p] = 0.0f;
            }
        }

        // Chunk 0: cols 0..63 (trits 0 & 1 of qs[0..31])
        {
            #pragma unroll
            for (uint p = 0u; p < RP; p++) {
                uint nr = p * ROWS_PER_PASS + r_t;
                threadgroup T* wr = w_sh + nr * BK;
                float dp = d[p], nd = -dp;
                pa[p] *= 3u; pb[p] *= 3u;
                float4 va = metal::fma(float4(pa[p] >> 8u), dp, nd);
                float4 vb = metal::fma(float4(pb[p] >> 8u), dp, nd);
                wr[lk*8u+0u] = T(va.x); wr[lk*8u+1u] = T(va.y); wr[lk*8u+2u] = T(va.z); wr[lk*8u+3u] = T(va.w);
                wr[lk*8u+4u] = T(vb.x); wr[lk*8u+5u] = T(vb.y); wr[lk*8u+6u] = T(vb.z); wr[lk*8u+7u] = T(vb.w);

                pa[p] = (pa[p] & 0xFFu) * 3u; pb[p] = (pb[p] & 0xFFu) * 3u;
                va = metal::fma(float4(pa[p] >> 8u), dp, nd);
                vb = metal::fma(float4(pb[p] >> 8u), dp, nd);
                wr[32u+lk*8u+0u] = T(va.x); wr[32u+lk*8u+1u] = T(va.y); wr[32u+lk*8u+2u] = T(va.z); wr[32u+lk*8u+3u] = T(va.w);
                wr[32u+lk*8u+4u] = T(vb.x); wr[32u+lk*8u+5u] = T(vb.y); wr[32u+lk*8u+6u] = T(vb.z); wr[32u+lk*8u+7u] = T(vb.w);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tA = tA_all.template slice<int(BK), int(BM)>(k_blk, int(m_base));
            op.run(tA, tB, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Chunk 1: cols 64..127 (trits 2 & 3 of qs[0..31])
        {
            #pragma unroll
            for (uint p = 0u; p < RP; p++) {
                uint nr = p * ROWS_PER_PASS + r_t;
                threadgroup T* wr = w_sh + nr * BK;
                float dp = d[p], nd = -dp;
                pa[p] = (pa[p] & 0xFFu) * 3u; pb[p] = (pb[p] & 0xFFu) * 3u;
                float4 va = metal::fma(float4(pa[p] >> 8u), dp, nd);
                float4 vb = metal::fma(float4(pb[p] >> 8u), dp, nd);
                wr[lk*8u+0u] = T(va.x); wr[lk*8u+1u] = T(va.y); wr[lk*8u+2u] = T(va.z); wr[lk*8u+3u] = T(va.w);
                wr[lk*8u+4u] = T(vb.x); wr[lk*8u+5u] = T(vb.y); wr[lk*8u+6u] = T(vb.z); wr[lk*8u+7u] = T(vb.w);

                pa[p] = (pa[p] & 0xFFu) * 3u; pb[p] = (pb[p] & 0xFFu) * 3u;
                va = metal::fma(float4(pa[p] >> 8u), dp, nd);
                vb = metal::fma(float4(pb[p] >> 8u), dp, nd);
                wr[32u+lk*8u+0u] = T(va.x); wr[32u+lk*8u+1u] = T(va.y); wr[32u+lk*8u+2u] = T(va.z); wr[32u+lk*8u+3u] = T(va.w);
                wr[32u+lk*8u+4u] = T(vb.x); wr[32u+lk*8u+5u] = T(vb.y); wr[32u+lk*8u+6u] = T(vb.z); wr[32u+lk*8u+7u] = T(vb.w);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tA = tA_all.template slice<int(BK), int(BM)>(k_blk + 64, int(m_base));
            op.run(tA, tB, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Chunk 2: cols 128..191 (trit 4 of qs[0..31] + trits 0 & 1 of qs[32..47])
        {
            #pragma unroll
            for (uint p = 0u; p < RP; p++) {
                uint nr = p * ROWS_PER_PASS + r_t;
                threadgroup T* wr = w_sh + nr * BK;
                float dp = d[p], nd = -dp;
                pa[p] = (pa[p] & 0xFFu) * 3u; pb[p] = (pb[p] & 0xFFu) * 3u;
                float4 va = metal::fma(float4(pa[p] >> 8u), dp, nd);
                float4 vb = metal::fma(float4(pb[p] >> 8u), dp, nd);
                wr[lk*8u+0u] = T(va.x); wr[lk*8u+1u] = T(va.y); wr[lk*8u+2u] = T(va.z); wr[lk*8u+3u] = T(va.w);
                wr[lk*8u+4u] = T(vb.x); wr[lk*8u+5u] = T(vb.y); wr[lk*8u+6u] = T(vb.z); wr[lk*8u+7u] = T(vb.w);

                pc[p] *= 3u;
                float4 vc = metal::fma(float4(pc[p] >> 8u), dp, nd);
                wr[32u+lk*4u+0u] = T(vc.x); wr[32u+lk*4u+1u] = T(vc.y); wr[32u+lk*4u+2u] = T(vc.z); wr[32u+lk*4u+3u] = T(vc.w);

                pc[p] = (pc[p] & 0xFFu) * 3u;
                vc = metal::fma(float4(pc[p] >> 8u), dp, nd);
                wr[48u+lk*4u+0u] = T(vc.x); wr[48u+lk*4u+1u] = T(vc.y); wr[48u+lk*4u+2u] = T(vc.z); wr[48u+lk*4u+3u] = T(vc.w);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tA = tA_all.template slice<int(BK), int(BM)>(k_blk + 128, int(m_base));
            op.run(tA, tB, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Chunk 3: cols 192..255 (trits 2, 3, 4 of qs[32..47] + qh[0..3])
        {
            #pragma unroll
            for (uint p = 0u; p < RP; p++) {
                uint nr = p * ROWS_PER_PASS + r_t;
                threadgroup T* wr = w_sh + nr * BK;
                float dp = d[p], nd = -dp;

                pc[p] = (pc[p] & 0xFFu) * 3u;
                float4 vc = metal::fma(float4(pc[p] >> 8u), dp, nd);
                wr[lk*4u+0u] = T(vc.x); wr[lk*4u+1u] = T(vc.y); wr[lk*4u+2u] = T(vc.z); wr[lk*4u+3u] = T(vc.w);

                pc[p] = (pc[p] & 0xFFu) * 3u;
                vc = metal::fma(float4(pc[p] >> 8u), dp, nd);
                wr[16u+lk*4u+0u] = T(vc.x); wr[16u+lk*4u+1u] = T(vc.y); wr[16u+lk*4u+2u] = T(vc.z); wr[16u+lk*4u+3u] = T(vc.w);

                pc[p] = (pc[p] & 0xFFu) * 3u;
                vc = metal::fma(float4(pc[p] >> 8u), dp, nd);
                wr[32u+lk*4u+0u] = T(vc.x); wr[32u+lk*4u+1u] = T(vc.y); wr[32u+lk*4u+2u] = T(vc.z); wr[32u+lk*4u+3u] = T(vc.w);

                ushort ph = ushort(qh[p]) * 3u;
                wr[48u + lk] = T(metal::fma(float(ph >> 8u), dp, nd)); ph = (ph & 0xFFu) * 3u;
                wr[52u + lk] = T(metal::fma(float(ph >> 8u), dp, nd)); ph = (ph & 0xFFu) * 3u;
                wr[56u + lk] = T(metal::fma(float(ph >> 8u), dp, nd)); ph = (ph & 0xFFu) * 3u;
                wr[60u + lk] = T(metal::fma(float(ph >> 8u), dp, nd));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tA = tA_all.template slice<int(BK), int(BM)>(k_blk + 192, int(m_base));
            op.run(tA, tB, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Reuse w_sh as float[BM * BN] (BM * BN * 4 <= BN * 64 * sizeof(T))
    threadgroup float* out_sh = (threadgroup float*)w_sh;
    auto tC = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(out_sh, dextents<int, 2>(int(BN), int(BM)));
    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < (BM * BN); idx += TG) {
        uint mr = idx / BN;
        uint nr = idx % BN;
        uint gm = m_base + mr;
        uint gn = n_base + nr;
        if (gm < m_tot && gn < nrows) {
            out[size_t(gm) * size_t(nrows) + size_t(gn)] = static_cast<T>(out_sh[idx]);
        }
    }
"""

_tq1_0_gemm_m16_nax_kernel = (
    mx.fast.metal_kernel(
        name="sg_tq1_0_gemm_m16_nax",
        input_names=["x", "w_tq1", "m_rows", "n_out", "n_blocks"],
        output_names=["out"],
        source=_TQ1_0_GEMM_M16_NAX_SOURCE,
        header=_NAX_HEADER,
    )
    if _NAX_AVAILABLE
    else None
)

# Portable simdgroup_half8x8 fallback for pre-M5 Apple Silicon Macs
_SG_MMA_HEADER = """
#include <metal_simdgroup_matrix>
"""

_TQ1_0_GEMM_M16_FALLBACK_SOURCE = """
    constexpr uint BM = 16u;
    constexpr uint BN = 32u;
    constexpr uint STRIDE = 72u;
    constexpr uint TG = 128u;

    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;

    uint n_base = threadgroup_position_in_grid.x * BN;
    uint m_base = threadgroup_position_in_grid.y * BM;
    uint nrows = uint(n_out);
    uint m_tot = uint(m_rows);
    uint nb = uint(n_blocks);
    size_t k_dim = size_t(nb) * 256u;
    size_t row_bytes = size_t(nb) * 54u;

    threadgroup half x_sh[BM][STRIDE];
    threadgroup half w_sh[BN][STRIDE];

    simdgroup_float8x8 acc0 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 acc1 = simdgroup_float8x8(0.0f);

    uint r_t = tid >> 2u;
    uint lk  = tid & 3u;
    uint row = n_base + r_t;
    bool valid_row = (row < nrows);
    uint sg_n = sg * 8u;

    for (uint ib = 0u; ib < nb; ib++) {
        size_t k_blk = size_t(ib) * 256u;
        ushort4 wa = ushort4(0u);
        ushort2 wb = ushort2(0u);
        uchar qh = 0u;
        half d = half(0.0h);
        if (valid_row) {
            const device uchar* blk = w_tq1 + size_t(row) * row_bytes + size_t(ib) * 54u;
            const device ushort* blk16 = (const device ushort*)blk;
            wa = ((const device ushort4*)blk16)[lk];
            wb = ((const device ushort2*)(blk16 + 16u))[lk];
            qh = blk[48u + lk];
            d = as_type<half>(blk16[26]);
        }
        half neg_d = -d;
        ushort4 pa = ushort4(wa.x & 0xFFu, wa.x >> 8u, wa.y & 0xFFu, wa.y >> 8u);
        ushort4 pb = ushort4(wa.z & 0xFFu, wa.z >> 8u, wa.w & 0xFFu, wa.w >> 8u);
        ushort4 pc = ushort4(wb.x & 0xFFu, wb.x >> 8u, wb.y & 0xFFu, wb.y >> 8u);
        threadgroup half4* wr4 = (threadgroup half4*)&w_sh[r_t][0];

        for (uint ch = 0u; ch < 4u; ch++) {
            size_t k_off = k_blk + ch * 64u;
            for (uint idx = tid; idx < (BM * 64u); idx += TG) {
                uint mr = idx >> 6u;
                uint kc = idx & 63u;
                uint gm = m_base + mr;
                x_sh[mr][kc] = (gm < m_tot) ? half(x[size_t(gm) * k_dim + k_off + kc]) : half(0.0h);
            }
            if (ch == 0u) {
                pa *= 3u; pb *= 3u;
                wr4[lk * 2u] = metal::fma(half4(pa >> 8u), d, neg_d);
                wr4[lk * 2u + 1u] = metal::fma(half4(pb >> 8u), d, neg_d);
                pa = (pa & 0xFFu) * 3u; pb = (pb & 0xFFu) * 3u;
                wr4[8u + lk * 2u] = metal::fma(half4(pa >> 8u), d, neg_d);
                wr4[8u + lk * 2u + 1u] = metal::fma(half4(pb >> 8u), d, neg_d);
            } else if (ch == 1u) {
                pa = (pa & 0xFFu) * 3u; pb = (pb & 0xFFu) * 3u;
                wr4[lk * 2u] = metal::fma(half4(pa >> 8u), d, neg_d);
                wr4[lk * 2u + 1u] = metal::fma(half4(pb >> 8u), d, neg_d);
                pa = (pa & 0xFFu) * 3u; pb = (pb & 0xFFu) * 3u;
                wr4[8u + lk * 2u] = metal::fma(half4(pa >> 8u), d, neg_d);
                wr4[8u + lk * 2u + 1u] = metal::fma(half4(pb >> 8u), d, neg_d);
            } else if (ch == 2u) {
                pa = (pa & 0xFFu) * 3u; pb = (pb & 0xFFu) * 3u;
                wr4[lk * 2u] = metal::fma(half4(pa >> 8u), d, neg_d);
                wr4[lk * 2u + 1u] = metal::fma(half4(pb >> 8u), d, neg_d);
                pc *= 3u;
                wr4[8u + lk] = metal::fma(half4(pc >> 8u), d, neg_d);
                pc = (pc & 0xFFu) * 3u;
                wr4[12u + lk] = metal::fma(half4(pc >> 8u), d, neg_d);
            } else {
                pc = (pc & 0xFFu) * 3u;
                wr4[lk] = metal::fma(half4(pc >> 8u), d, neg_d);
                pc = (pc & 0xFFu) * 3u;
                wr4[4u + lk] = metal::fma(half4(pc >> 8u), d, neg_d);
                pc = (pc & 0xFFu) * 3u;
                wr4[8u + lk] = metal::fma(half4(pc >> 8u), d, neg_d);
                ushort ph = ushort(qh) * 3u;
                w_sh[r_t][48u + lk] = metal::fma(half(ph >> 8u), d, neg_d); ph = (ph & 0xFFu) * 3u;
                w_sh[r_t][52u + lk] = metal::fma(half(ph >> 8u), d, neg_d); ph = (ph & 0xFFu) * 3u;
                w_sh[r_t][56u + lk] = metal::fma(half(ph >> 8u), d, neg_d); ph = (ph & 0xFFu) * 3u;
                w_sh[r_t][60u + lk] = metal::fma(half(ph >> 8u), d, neg_d);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_half8x8 a0, a1, b;
                simdgroup_load(a0, &x_sh[0][ks], STRIDE);
                simdgroup_load(a1, &x_sh[8][ks], STRIDE);
                simdgroup_load(b, &w_sh[sg_n][ks], STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, a0, b, acc0);
                simdgroup_multiply_accumulate(acc1, a1, b, acc1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float* out_sh = (threadgroup float*)&w_sh[0][0] + sg * 128u;
    simdgroup_store(acc0, out_sh, 8u);
    simdgroup_store(acc1, out_sh + 64u, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = lane; idx < 128u; idx += 32u) {
        uint mr = idx >> 3u;
        uint nr = idx & 7u;
        uint gm = m_base + mr;
        uint gn = n_base + sg_n + nr;
        if (gm < m_tot && gn < nrows) {
            out[size_t(gm) * size_t(nrows) + size_t(gn)] = static_cast<T>(out_sh[idx]);
        }
    }
"""

_tq1_0_gemm_m16_fallback_kernel = mx.fast.metal_kernel(
    name="sg_tq1_0_gemm_m16_sgmma",
    input_names=["x", "w_tq1", "m_rows", "n_out", "n_blocks"],
    output_names=["out"],
    source=_TQ1_0_GEMM_M16_FALLBACK_SOURCE,
    header=_SG_MMA_HEADER,
)


def metal_tq1_0_gemm_m16(
    x: mx.array,
    w_tq1: mx.array,
    *,
    bn: int | None = None,
    nsg: int | None = None,
) -> mx.array:
    """Tile-amortized Metal 4 NAX GEMM for `TQ1_0` (`M = 5..32+`, tuned for `M = 8..16` spec verify).

    Loads each 54-byte `TQ1_0` weight block ONCE from DRAM across `M_TILE = 16` tokens and
    executes Apple M5 Pro Metal 4 NAX `mpp::tensor_ops::matmul2d` (falling back cleanly to
    `simdgroup_matrix` on pre-M5 Apple Silicon).
    """
    if w_tq1.ndim != 3 or w_tq1.shape[2] != TQ1_0_BLOCK_BYTES:
        raise ValueError(f"Expected w_tq1 shape (N, n_blocks, 54), got {w_tq1.shape}")

    orig_lead = x.shape[:-1]
    k_dim = x.shape[-1]
    n_out, n_blocks, _ = w_tq1.shape
    if n_blocks * QK_K != k_dim:
        raise ValueError(f"Weight K={n_blocks * QK_K} does not match x last dim {k_dim}")

    m_rows = x.size // k_dim
    out_shape = (*orig_lead, n_out)
    if m_rows == 0 or n_out == 0:
        return mx.zeros(out_shape, dtype=x.dtype)

    x_2d = mx.contiguous(x.reshape(m_rows, k_dim))
    w_contig = mx.contiguous(w_tq1)
    bm = 16
    n_tiles_y = (m_rows + bm - 1) // bm

    if _NAX_AVAILABLE and _tq1_0_gemm_m16_nax_kernel is not None:
        # Empirically optimal on M5 Pro: BN=64, NSG=8 for fp16/bf16 (8 KB w_sh), BN=64, NSG=8 for fp32 (16 KB)
        eff_bn = bn if bn is not None else 64
        eff_nsg = nsg if nsg is not None else 8
        tg = eff_nsg * 32
        n_tiles_x = (n_out + eff_bn - 1) // eff_bn
        out_2d = _tq1_0_gemm_m16_nax_kernel(
            inputs=[
                x_2d,
                w_contig,
                _scalar(m_rows, mx.uint32),
                _scalar(n_out, mx.uint32),
                _scalar(n_blocks, mx.uint32),
            ],
            template=[
                ("T", x.dtype),
                ("BN", eff_bn),
                ("NSG", eff_nsg),
            ],
            grid=(n_tiles_x * tg, n_tiles_y, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[(m_rows, n_out)],
            output_dtypes=[x.dtype],
        )[0]
        return out_2d.reshape(out_shape)

    # Portable pre-M5 fallback
    n_tiles_x = (n_out + 31) // 32
    out_2d = _tq1_0_gemm_m16_fallback_kernel(
        inputs=[
            x_2d,
            w_contig,
            _scalar(m_rows, mx.uint32),
            _scalar(n_out, mx.uint32),
            _scalar(n_blocks, mx.uint32),
        ],
        template=[("T", x.dtype)],
        grid=(n_tiles_x * 128, n_tiles_y, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(m_rows, n_out)],
        output_dtypes=[x.dtype],
    )[0]
    return out_2d.reshape(out_shape)


# ---------------------------------------------------------------------------
# 5. Custom Metal 4 Kernels: `metal_tq2_0_gemv` & `metal_tq2_0_gemm_m16`
# ---------------------------------------------------------------------------
# Pure 2-bit shift+mask ternary ALU (`66 bytes / 256` weights = 2.0625 bpw) for
# direct apples-to-apples bandwidth vs ALU comparison against `TQ1_0` on M5 Pro.

_TQ2_0_GEMV_4L_SOURCE = """
    constexpr uint NSG = TG / 32u;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint row_in_sg = lane >> 2u;     // 0..7 (8 rows/SG)
    uint lk = lane & 3u;             // 0..3 (4 lanes/row)
    uint row0 = (threadgroup_position_in_grid.x * NSG + sg) * (8u * RPW) + row_in_sg;
    uint nrows = uint(n_out);
    uint nb = uint(n_blocks);
    size_t row_bytes = size_t(nb) * 66u;
    size_t k_dim = size_t(nb) * 256u;

    float acc[RPW][M_COLS];
    #pragma unroll
    for (uint r = 0u; r < RPW; r++) {
        #pragma unroll
        for (uint m = 0u; m < M_COLS; m++) {
            acc[r][m] = 0.0f;
        }
    }

    uint off = lk * 8u;

    for (uint ib = 0u; ib < nb; ib++) {
        size_t x_blk = size_t(ib) * 256u;

        if (M_COLS == 1) {
            const device T* xb = x + x_blk;
            float4 x0a = float4(float(xb[off+0u]), float(xb[off+1u]), float(xb[off+2u]), float(xb[off+3u]));
            float4 x0b = float4(float(xb[off+4u]), float(xb[off+5u]), float(xb[off+6u]), float(xb[off+7u]));
            float4 x1a = float4(float(xb[32u+off+0u]), float(xb[32u+off+1u]), float(xb[32u+off+2u]), float(xb[32u+off+3u]));
            float4 x1b = float4(float(xb[32u+off+4u]), float(xb[32u+off+5u]), float(xb[32u+off+6u]), float(xb[32u+off+7u]));
            float4 x2a = float4(float(xb[64u+off+0u]), float(xb[64u+off+1u]), float(xb[64u+off+2u]), float(xb[64u+off+3u]));
            float4 x2b = float4(float(xb[64u+off+4u]), float(xb[64u+off+5u]), float(xb[64u+off+6u]), float(xb[64u+off+7u]));
            float4 x3a = float4(float(xb[96u+off+0u]), float(xb[96u+off+1u]), float(xb[96u+off+2u]), float(xb[96u+off+3u]));
            float4 x3b = float4(float(xb[96u+off+4u]), float(xb[96u+off+5u]), float(xb[96u+off+6u]), float(xb[96u+off+7u]));
            float4 x4a = float4(float(xb[128u+off+0u]), float(xb[128u+off+1u]), float(xb[128u+off+2u]), float(xb[128u+off+3u]));
            float4 x4b = float4(float(xb[128u+off+4u]), float(xb[128u+off+5u]), float(xb[128u+off+6u]), float(xb[128u+off+7u]));
            float4 x5a = float4(float(xb[160u+off+0u]), float(xb[160u+off+1u]), float(xb[160u+off+2u]), float(xb[160u+off+3u]));
            float4 x5b = float4(float(xb[160u+off+4u]), float(xb[160u+off+5u]), float(xb[160u+off+6u]), float(xb[160u+off+7u]));
            float4 x6a = float4(float(xb[192u+off+0u]), float(xb[192u+off+1u]), float(xb[192u+off+2u]), float(xb[192u+off+3u]));
            float4 x6b = float4(float(xb[192u+off+4u]), float(xb[192u+off+5u]), float(xb[192u+off+6u]), float(xb[192u+off+7u]));
            float4 x7a = float4(float(xb[224u+off+0u]), float(xb[224u+off+1u]), float(xb[224u+off+2u]), float(xb[224u+off+3u]));
            float4 x7b = float4(float(xb[224u+off+4u]), float(xb[224u+off+5u]), float(xb[224u+off+6u]), float(xb[224u+off+7u]));

            float4 xs = (x0a+x0b) + (x1a+x1b) + (x2a+x2b) + (x3a+x3b)
                      + (x4a+x4b) + (x5a+x5b) + (x6a+x6b) + (x7a+x7b);
            float xsum = (xs.x + xs.y) + (xs.z + xs.w);

            size_t blk_off = size_t(ib) * 66u;
            #pragma unroll
            for (uint r = 0u; r < RPW; r++) {
                uint row = row0 + r * 8u;
                if (row < nrows) {
                    const device ushort* blk16 = (const device ushort*)(w_tq2 + size_t(row) * row_bytes + blk_off);
                    ushort4 a = ((const device ushort4*)blk16)[lk];
                    ushort4 b = ((const device ushort4*)(blk16 + 16u))[lk];
                    float d = float(as_type<half>(blk16[32]));

                    uchar4 qa0 = uchar4(a.x & 0xFFu, a.x >> 8u, a.y & 0xFFu, a.y >> 8u);
                    uchar4 qa1 = uchar4(a.z & 0xFFu, a.z >> 8u, a.w & 0xFFu, a.w >> 8u);
                    uchar4 qb0 = uchar4(b.x & 0xFFu, b.x >> 8u, b.y & 0xFFu, b.y >> 8u);
                    uchar4 qb1 = uchar4(b.z & 0xFFu, b.z >> 8u, b.w & 0xFFu, b.w >> 8u);

                    float4 sa = float4(qa0 & 3u) * x0a; float4 sb = float4(qa1 & 3u) * x0b;
                    sa = metal::fma(float4((qa0 >> 2u) & 3u), x1a, sa); sb = metal::fma(float4((qa1 >> 2u) & 3u), x1b, sb);
                    sa = metal::fma(float4((qa0 >> 4u) & 3u), x2a, sa); sb = metal::fma(float4((qa1 >> 4u) & 3u), x2b, sb);
                    sa = metal::fma(float4((qa0 >> 6u) & 3u), x3a, sa); sb = metal::fma(float4((qa1 >> 6u) & 3u), x3b, sb);
                    sa = metal::fma(float4(qb0 & 3u), x4a, sa);         sb = metal::fma(float4(qb1 & 3u), x4b, sb);
                    sa = metal::fma(float4((qb0 >> 2u) & 3u), x5a, sa); sb = metal::fma(float4((qb1 >> 2u) & 3u), x5b, sb);
                    sa = metal::fma(float4((qb0 >> 4u) & 3u), x6a, sa); sb = metal::fma(float4((qb1 >> 4u) & 3u), x6b, sb);
                    sa = metal::fma(float4((qb0 >> 6u) & 3u), x7a, sa); sb = metal::fma(float4((qb1 >> 6u) & 3u), x7b, sb);
                    float4 st = sa + sb;
                    acc[r][0] = metal::fma(d, (st.x + st.y) + (st.z + st.w) - xsum, acc[r][0]);
                }
            }
        } else {
            size_t blk_off = size_t(ib) * 66u;
            #pragma unroll
            for (uint r = 0u; r < RPW; r++) {
                uint row = row0 + r * 8u;
                if (row < nrows) {
                    const device ushort* blk16 = (const device ushort*)(w_tq2 + size_t(row) * row_bytes + blk_off);
                    ushort4 a = ((const device ushort4*)blk16)[lk];
                    ushort4 b = ((const device ushort4*)(blk16 + 16u))[lk];
                    float d = float(as_type<half>(blk16[32]));
                    float nd = -d;

                    uchar4 qa0 = uchar4(a.x & 0xFFu, a.x >> 8u, a.y & 0xFFu, a.y >> 8u);
                    uchar4 qa1 = uchar4(a.z & 0xFFu, a.z >> 8u, a.w & 0xFFu, a.w >> 8u);
                    uchar4 qb0 = uchar4(b.x & 0xFFu, b.x >> 8u, b.y & 0xFFu, b.y >> 8u);
                    uchar4 qb1 = uchar4(b.z & 0xFFu, b.z >> 8u, b.w & 0xFFu, b.w >> 8u);

                    float4 t0a = metal::fma(float4(qa0 & 3u), d, nd),         t0b = metal::fma(float4(qa1 & 3u), d, nd);
                    float4 t1a = metal::fma(float4((qa0 >> 2u) & 3u), d, nd), t1b = metal::fma(float4((qa1 >> 2u) & 3u), d, nd);
                    float4 t2a = metal::fma(float4((qa0 >> 4u) & 3u), d, nd), t2b = metal::fma(float4((qa1 >> 4u) & 3u), d, nd);
                    float4 t3a = metal::fma(float4((qa0 >> 6u) & 3u), d, nd), t3b = metal::fma(float4((qa1 >> 6u) & 3u), d, nd);
                    float4 t4a = metal::fma(float4(qb0 & 3u), d, nd),         t4b = metal::fma(float4(qb1 & 3u), d, nd);
                    float4 t5a = metal::fma(float4((qb0 >> 2u) & 3u), d, nd), t5b = metal::fma(float4((qb1 >> 2u) & 3u), d, nd);
                    float4 t6a = metal::fma(float4((qb0 >> 4u) & 3u), d, nd), t6b = metal::fma(float4((qb1 >> 4u) & 3u), d, nd);
                    float4 t7a = metal::fma(float4((qb0 >> 6u) & 3u), d, nd), t7b = metal::fma(float4((qb1 >> 6u) & 3u), d, nd);

                    #pragma unroll
                    for (uint m = 0u; m < M_COLS; m++) {
                        const device T* xb = x + size_t(m) * k_dim + x_blk;
                        float4 sa = t0a * float4(float(xb[off+0u]), float(xb[off+1u]), float(xb[off+2u]), float(xb[off+3u]));
                        float4 sb = t0b * float4(float(xb[off+4u]), float(xb[off+5u]), float(xb[off+6u]), float(xb[off+7u]));
                        sa = metal::fma(t1a, float4(float(xb[32u+off+0u]), float(xb[32u+off+1u]), float(xb[32u+off+2u]), float(xb[32u+off+3u])), sa);
                        sb = metal::fma(t1b, float4(float(xb[32u+off+4u]), float(xb[32u+off+5u]), float(xb[32u+off+6u]), float(xb[32u+off+7u])), sb);
                        sa = metal::fma(t2a, float4(float(xb[64u+off+0u]), float(xb[64u+off+1u]), float(xb[64u+off+2u]), float(xb[64u+off+3u])), sa);
                        sb = metal::fma(t2b, float4(float(xb[64u+off+4u]), float(xb[64u+off+5u]), float(xb[64u+off+6u]), float(xb[64u+off+7u])), sb);
                        sa = metal::fma(t3a, float4(float(xb[96u+off+0u]), float(xb[96u+off+1u]), float(xb[96u+off+2u]), float(xb[96u+off+3u])), sa);
                        sb = metal::fma(t3b, float4(float(xb[96u+off+4u]), float(xb[96u+off+5u]), float(xb[96u+off+6u]), float(xb[96u+off+7u])), sb);
                        sa = metal::fma(t4a, float4(float(xb[128u+off+0u]), float(xb[128u+off+1u]), float(xb[128u+off+2u]), float(xb[128u+off+3u])), sa);
                        sb = metal::fma(t4b, float4(float(xb[128u+off+4u]), float(xb[128u+off+5u]), float(xb[128u+off+6u]), float(xb[128u+off+7u])), sb);
                        sa = metal::fma(t5a, float4(float(xb[160u+off+0u]), float(xb[160u+off+1u]), float(xb[160u+off+2u]), float(xb[160u+off+3u])), sa);
                        sb = metal::fma(t5b, float4(float(xb[160u+off+4u]), float(xb[160u+off+5u]), float(xb[160u+off+6u]), float(xb[160u+off+7u])), sb);
                        sa = metal::fma(t6a, float4(float(xb[192u+off+0u]), float(xb[192u+off+1u]), float(xb[192u+off+2u]), float(xb[192u+off+3u])), sa);
                        sb = metal::fma(t6b, float4(float(xb[192u+off+4u]), float(xb[192u+off+5u]), float(xb[192u+off+6u]), float(xb[192u+off+7u])), sb);
                        sa = metal::fma(t7a, float4(float(xb[224u+off+0u]), float(xb[224u+off+1u]), float(xb[224u+off+2u]), float(xb[224u+off+3u])), sa);
                        sb = metal::fma(t7b, float4(float(xb[224u+off+4u]), float(xb[224u+off+5u]), float(xb[224u+off+6u]), float(xb[224u+off+7u])), sb);
                        float4 st = sa + sb;
                        acc[r][m] += (st.x + st.y) + (st.z + st.w);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (uint r = 0u; r < RPW; r++) {
        uint row = row0 + r * 8u;
        #pragma unroll
        for (uint m = 0u; m < M_COLS; m++) {
            float v = acc[r][m];
            v += simd_shuffle_xor(v, ushort(1));
            v += simd_shuffle_xor(v, ushort(2));
            if (lk == 0u && row < nrows) {
                out[size_t(m) * size_t(nrows) + size_t(row)] = static_cast<T>(v);
            }
        }
    }
"""

_tq2_0_gemv_kernel = mx.fast.metal_kernel(
    name="sg_tq2_0_gemv_4l",
    input_names=["x", "w_tq2", "n_out", "n_blocks"],
    output_names=["out"],
    source=_TQ2_0_GEMV_4L_SOURCE,
)


def metal_tq2_0_gemv(
    x: mx.array,
    w_tq2: mx.array,
    *,
    rpw: int = 1,
    tg: int = 128,
) -> mx.array:
    """SIMDgroup-parallel 4-lane/row Metal GEMV for 2-bit packed GGML `TQ2_0` weights (`M = 1..4`)."""
    if w_tq2.ndim != 3 or w_tq2.shape[2] != TQ2_0_BLOCK_BYTES:
        raise ValueError(f"Expected w_tq2 shape (N, n_blocks, 66), got {w_tq2.shape}")
    if rpw not in (1, 2, 4):
        raise ValueError(f"rpw must be 1, 2, or 4, got {rpw}")
    if tg % 32 != 0 or tg < 32 or tg > 512:
        raise ValueError(f"tg must be a multiple of 32 in [32, 512], got {tg}")

    orig_lead = x.shape[:-1]
    k_dim = x.shape[-1]
    n_out, n_blocks, _ = w_tq2.shape
    if n_blocks * QK_K != k_dim:
        raise ValueError(f"Weight K={n_blocks * QK_K} does not match x last dim {k_dim}")

    m_cols = x.size // k_dim
    out_shape = (*orig_lead, n_out)
    if m_cols == 0 or n_out == 0:
        return mx.zeros(out_shape, dtype=x.dtype)
    if m_cols > 4 or (_NAX_AVAILABLE and m_cols >= 3):
        return metal_tq2_0_gemm_m16(x, w_tq2)

    eff_rpw = 1 if (m_cols >= 2 or n_out <= 2048) else rpw
    x_2d = mx.contiguous(x.reshape(m_cols, k_dim))
    w_contig = mx.contiguous(w_tq2)
    nsg = tg // 32
    rows_per_tg = nsg * 8 * eff_rpw
    n_tg = (n_out + rows_per_tg - 1) // rows_per_tg

    out_2d = _tq2_0_gemv_kernel(
        inputs=[
            x_2d,
            w_contig,
            _scalar(n_out, mx.uint32),
            _scalar(n_blocks, mx.uint32),
        ],
        template=[
            ("T", x.dtype),
            ("M_COLS", m_cols),
            ("RPW", eff_rpw),
            ("TG", tg),
        ],
        grid=(n_tg * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(m_cols, n_out)],
        output_dtypes=[x.dtype],
    )[0]
    return out_2d.reshape(out_shape)


_TQ2_0_GEMM_M16_NAX_SOURCE = """
    constexpr uint BM = 16u;
    constexpr uint BK = 64u;
    constexpr uint TG = NSG * 32u;
    constexpr uint ROWS_PER_PASS = TG / 4u;
    constexpr uint RP = BN / ROWS_PER_PASS;

    uint tid = thread_position_in_threadgroup.x;
    uint n_base = threadgroup_position_in_grid.x * BN;
    uint m_base = threadgroup_position_in_grid.y * BM;
    uint nrows = uint(n_out);
    uint m_tot = uint(m_rows);
    uint nb = uint(n_blocks);
    size_t k_dim = size_t(nb) * 256u;
    size_t row_bytes = size_t(nb) * 66u;

    threadgroup T w_sh[BN * BK];

    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA_all = tensor<device T, dextents<int, 2>, tensor_inline>(
        const_cast<device T*>((const device T*)x), dextents<int, 2>(int(k_dim), int(m_tot))
    );
    auto tB = tensor<threadgroup T, dextents<int, 2>, tensor_inline>(w_sh, dextents<int, 2>(int(BK), int(BN)));
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA_all), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    uint r_t = tid >> 2u;
    uint lk  = tid & 3u;

    for (uint ib = 0u; ib < nb; ib++) {
        int k_blk = int(ib) * 256;
        size_t blk_off = size_t(ib) * 66u;

        uchar4 qa0[RP], qa1[RP], qb0[RP], qb1[RP];
        float d[RP];

        #pragma unroll
        for (uint p = 0u; p < RP; p++) {
            uint row = n_base + p * ROWS_PER_PASS + r_t;
            if (row < nrows) {
                const device ushort* blk16 = (const device ushort*)(w_tq2 + size_t(row) * row_bytes + blk_off);
                ushort4 a = ((const device ushort4*)blk16)[lk];
                ushort4 b = ((const device ushort4*)(blk16 + 16u))[lk];
                d[p] = float(as_type<half>(blk16[32]));
                qa0[p] = uchar4(a.x & 0xFFu, a.x >> 8u, a.y & 0xFFu, a.y >> 8u);
                qa1[p] = uchar4(a.z & 0xFFu, a.z >> 8u, a.w & 0xFFu, a.w >> 8u);
                qb0[p] = uchar4(b.x & 0xFFu, b.x >> 8u, b.y & 0xFFu, b.y >> 8u);
                qb1[p] = uchar4(b.z & 0xFFu, b.z >> 8u, b.w & 0xFFu, b.w >> 8u);
            } else {
                qa0[p] = uchar4(0u); qa1[p] = uchar4(0u); qb0[p] = uchar4(0u); qb1[p] = uchar4(0u);
                d[p] = 0.0f;
            }
        }

        #pragma unroll
        for (uint ch = 0u; ch < 4u; ch++) {
            uint sh0 = (ch & 1u) * 4u;
            uint sh1 = sh0 + 2u;
            #pragma unroll
            for (uint p = 0u; p < RP; p++) {
                uint nr = p * ROWS_PER_PASS + r_t;
                threadgroup T* wr = w_sh + nr * BK;
                float dp = d[p], nd = -dp;
                uchar4 q0 = (ch < 2u) ? qa0[p] : qb0[p];
                uchar4 q1 = (ch < 2u) ? qa1[p] : qb1[p];

                float4 va = metal::fma(float4((q0 >> sh0) & 3u), dp, nd);
                float4 vb = metal::fma(float4((q1 >> sh0) & 3u), dp, nd);
                wr[lk*8u+0u] = T(va.x); wr[lk*8u+1u] = T(va.y); wr[lk*8u+2u] = T(va.z); wr[lk*8u+3u] = T(va.w);
                wr[lk*8u+4u] = T(vb.x); wr[lk*8u+5u] = T(vb.y); wr[lk*8u+6u] = T(vb.z); wr[lk*8u+7u] = T(vb.w);

                va = metal::fma(float4((q0 >> sh1) & 3u), dp, nd);
                vb = metal::fma(float4((q1 >> sh1) & 3u), dp, nd);
                wr[32u+lk*8u+0u] = T(va.x); wr[32u+lk*8u+1u] = T(va.y); wr[32u+lk*8u+2u] = T(va.z); wr[32u+lk*8u+3u] = T(va.w);
                wr[32u+lk*8u+4u] = T(vb.x); wr[32u+lk*8u+5u] = T(vb.y); wr[32u+lk*8u+6u] = T(vb.z); wr[32u+lk*8u+7u] = T(vb.w);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tA = tA_all.template slice<int(BK), int(BM)>(k_blk + int(ch * 64u), int(m_base));
            op.run(tA, tB, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float* out_sh = (threadgroup float*)w_sh;
    auto tC = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(out_sh, dextents<int, 2>(int(BN), int(BM)));
    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < (BM * BN); idx += TG) {
        uint mr = idx / BN;
        uint nr = idx % BN;
        uint gm = m_base + mr;
        uint gn = n_base + nr;
        if (gm < m_tot && gn < nrows) {
            out[size_t(gm) * size_t(nrows) + size_t(gn)] = static_cast<T>(out_sh[idx]);
        }
    }
"""

_tq2_0_gemm_m16_nax_kernel = (
    mx.fast.metal_kernel(
        name="sg_tq2_0_gemm_m16_nax",
        input_names=["x", "w_tq2", "m_rows", "n_out", "n_blocks"],
        output_names=["out"],
        source=_TQ2_0_GEMM_M16_NAX_SOURCE,
        header=_NAX_HEADER,
    )
    if _NAX_AVAILABLE
    else None
)

_TQ2_0_GEMM_M16_FALLBACK_SOURCE = """
    constexpr uint BM = 16u;
    constexpr uint BN = 32u;
    constexpr uint STRIDE = 72u;
    constexpr uint TG = 128u;

    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;

    uint n_base = threadgroup_position_in_grid.x * BN;
    uint m_base = threadgroup_position_in_grid.y * BM;
    uint nrows = uint(n_out);
    uint m_tot = uint(m_rows);
    uint nb = uint(n_blocks);
    size_t k_dim = size_t(nb) * 256u;
    size_t row_bytes = size_t(nb) * 66u;

    threadgroup half x_sh[BM][STRIDE];
    threadgroup half w_sh[BN][STRIDE];

    simdgroup_float8x8 acc0 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 acc1 = simdgroup_float8x8(0.0f);

    uint r_t = tid >> 2u;
    uint lk  = tid & 3u;
    uint row = n_base + r_t;
    bool valid_row = (row < nrows);
    uint sg_n = sg * 8u;

    for (uint ib = 0u; ib < nb; ib++) {
        size_t k_blk = size_t(ib) * 256u;
        ushort4 a = ushort4(0u), b = ushort4(0u);
        half d = half(0.0h);
        if (valid_row) {
            const device ushort* blk16 = (const device ushort*)(w_tq2 + size_t(row) * row_bytes + size_t(ib) * 66u);
            a = ((const device ushort4*)blk16)[lk];
            b = ((const device ushort4*)(blk16 + 16u))[lk];
            d = as_type<half>(blk16[32]);
        }
        half neg_d = -d;
        uchar4 qa0 = uchar4(a.x & 0xFFu, a.x >> 8u, a.y & 0xFFu, a.y >> 8u);
        uchar4 qa1 = uchar4(a.z & 0xFFu, a.z >> 8u, a.w & 0xFFu, a.w >> 8u);
        uchar4 qb0 = uchar4(b.x & 0xFFu, b.x >> 8u, b.y & 0xFFu, b.y >> 8u);
        uchar4 qb1 = uchar4(b.z & 0xFFu, b.z >> 8u, b.w & 0xFFu, b.w >> 8u);
        threadgroup half4* wr4 = (threadgroup half4*)&w_sh[r_t][0];

        #pragma unroll
        for (uint ch = 0u; ch < 4u; ch++) {
            size_t k_off = k_blk + ch * 64u;
            for (uint idx = tid; idx < (BM * 64u); idx += TG) {
                uint mr = idx >> 6u;
                uint kc = idx & 63u;
                uint gm = m_base + mr;
                x_sh[mr][kc] = (gm < m_tot) ? half(x[size_t(gm) * k_dim + k_off + kc]) : half(0.0h);
            }
            uchar4 q0 = (ch < 2u) ? qa0 : qb0;
            uchar4 q1 = (ch < 2u) ? qa1 : qb1;
            uint sh0 = (ch & 1u) * 4u;
            uint sh1 = sh0 + 2u;
            wr4[lk * 2u]           = metal::fma(half4((q0 >> sh0) & 3u), d, neg_d);
            wr4[lk * 2u + 1u]      = metal::fma(half4((q1 >> sh0) & 3u), d, neg_d);
            wr4[8u + lk * 2u]      = metal::fma(half4((q0 >> sh1) & 3u), d, neg_d);
            wr4[8u + lk * 2u + 1u] = metal::fma(half4((q1 >> sh1) & 3u), d, neg_d);

            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_half8x8 a0, a1, bm;
                simdgroup_load(a0, &x_sh[0][ks], STRIDE);
                simdgroup_load(a1, &x_sh[8][ks], STRIDE);
                simdgroup_load(bm, &w_sh[sg_n][ks], STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, a0, bm, acc0);
                simdgroup_multiply_accumulate(acc1, a1, bm, acc1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float* out_sh = (threadgroup float*)&w_sh[0][0] + sg * 128u;
    simdgroup_store(acc0, out_sh, 8u);
    simdgroup_store(acc1, out_sh + 64u, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = lane; idx < 128u; idx += 32u) {
        uint mr = idx >> 3u;
        uint nr = idx & 7u;
        uint gm = m_base + mr;
        uint gn = n_base + sg_n + nr;
        if (gm < m_tot && gn < nrows) {
            out[size_t(gm) * size_t(nrows) + size_t(gn)] = static_cast<T>(out_sh[idx]);
        }
    }
"""

_tq2_0_gemm_m16_fallback_kernel = mx.fast.metal_kernel(
    name="sg_tq2_0_gemm_m16_sgmma",
    input_names=["x", "w_tq2", "m_rows", "n_out", "n_blocks"],
    output_names=["out"],
    source=_TQ2_0_GEMM_M16_FALLBACK_SOURCE,
    header=_SG_MMA_HEADER,
)


def metal_tq2_0_gemm_m16(
    x: mx.array,
    w_tq2: mx.array,
    *,
    bn: int | None = None,
    nsg: int | None = None,
) -> mx.array:
    """Tile-amortized Metal 4 NAX GEMM for `TQ2_0` (`M = 5..32+`, tuned for `M = 8..16` spec verify)."""
    if w_tq2.ndim != 3 or w_tq2.shape[2] != TQ2_0_BLOCK_BYTES:
        raise ValueError(f"Expected w_tq2 shape (N, n_blocks, 66), got {w_tq2.shape}")

    orig_lead = x.shape[:-1]
    k_dim = x.shape[-1]
    n_out, n_blocks, _ = w_tq2.shape
    if n_blocks * QK_K != k_dim:
        raise ValueError(f"Weight K={n_blocks * QK_K} does not match x last dim {k_dim}")

    m_rows = x.size // k_dim
    out_shape = (*orig_lead, n_out)
    if m_rows == 0 or n_out == 0:
        return mx.zeros(out_shape, dtype=x.dtype)

    x_2d = mx.contiguous(x.reshape(m_rows, k_dim))
    w_contig = mx.contiguous(w_tq2)
    bm = 16
    n_tiles_y = (m_rows + bm - 1) // bm

    if _NAX_AVAILABLE and _tq2_0_gemm_m16_nax_kernel is not None:
        # Empirically optimal on M5 Pro: BN=128, NSG=4 for fp16/bf16 (16 KB w_sh), BN=64, NSG=4 for fp32
        default_bn = 64 if x.dtype == mx.float32 else 128
        eff_bn = bn if bn is not None else default_bn
        eff_nsg = nsg if nsg is not None else 4
        tg = eff_nsg * 32
        n_tiles_x = (n_out + eff_bn - 1) // eff_bn
        out_2d = _tq2_0_gemm_m16_nax_kernel(
            inputs=[
                x_2d,
                w_contig,
                _scalar(m_rows, mx.uint32),
                _scalar(n_out, mx.uint32),
                _scalar(n_blocks, mx.uint32),
            ],
            template=[
                ("T", x.dtype),
                ("BN", eff_bn),
                ("NSG", eff_nsg),
            ],
            grid=(n_tiles_x * tg, n_tiles_y, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[(m_rows, n_out)],
            output_dtypes=[x.dtype],
        )[0]
        return out_2d.reshape(out_shape)

    n_tiles_x = (n_out + 31) // 32
    out_2d = _tq2_0_gemm_m16_fallback_kernel(
        inputs=[
            x_2d,
            w_contig,
            _scalar(m_rows, mx.uint32),
            _scalar(n_out, mx.uint32),
            _scalar(n_blocks, mx.uint32),
        ],
        template=[("T", x.dtype)],
        grid=(n_tiles_x * 128, n_tiles_y, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(m_rows, n_out)],
        output_dtypes=[x.dtype],
    )[0]
    return out_2d.reshape(out_shape)


# ---------------------------------------------------------------------------
# 6. Rotated Walsh-Hadamard Fusion (`normalized-signed-sylvester-walsh-hadamard`)
# ---------------------------------------------------------------------------

_FWHT_REG_HEADER = """
template <int E>
inline void fwht_local_butterflies(thread float* v) {
    for (int stride = 1; stride < E; stride <<= 1) {
        for (int i = 0; i < E; i += (stride << 1)) {
            for (int j = 0; j < stride; j++) {
                float a = v[i + j];
                float b = v[i + j + stride];
                v[i + j] = a + b;
                v[i + j + stride] = a - b;
            }
        }
    }
}

template <int E>
inline void fwht_simd_shuffle_stages(thread float* v, uint lane) {
    #pragma unroll
    for (uint s = 0u; s < 5u; s++) {
        ushort mask = ushort(1u << s);
        bool hi = (lane & uint(mask)) != 0u;
        #pragma unroll
        for (int i = 0; i < E; i++) {
            float p = simd_shuffle_xor(v[i], mask);
            v[i] = hi ? (p - v[i]) : (v[i] + p);
        }
    }
}
"""

_FWHT_REG_SIGNED_SOURCE = """
    constexpr int E = B / 32;
    uint blk_id = thread_position_in_grid.x >> 5u;
    if (thread_position_in_grid.x >= threads_per_grid.x) return;
    uint lane = thread_index_in_simdgroup;

    size_t base = size_t(blk_id) * size_t(B) + size_t(lane) * size_t(E);
    uint sign_off = (blk_id % uint(n_sign_blocks)) * uint(B) + lane * uint(E);

    float v[E];
    #pragma unroll
    for (int i = 0; i < E; i++) {
        float val = static_cast<float>(x[base + size_t(i)]);
        if (SIGN_MODE == 1) {
            val *= static_cast<float>(signs[sign_off + uint(i)]);
        }
        v[i] = val;
    }

    fwht_local_butterflies<E>(v);
    fwht_simd_shuffle_stages<E>(v, lane);

    float scale = inv_sqrt_b;
    #pragma unroll
    for (int i = 0; i < E; i++) {
        float res = v[i] * scale;
        if (SIGN_MODE == 2) {
            res *= static_cast<float>(signs[sign_off + uint(i)]);
        }
        out[base + size_t(i)] = static_cast<T>(res);
    }
"""

_fwht_reg_signed_kernel = mx.fast.metal_kernel(
    name="sg_fwht_reg_signed",
    input_names=["x", "signs", "inv_sqrt_b", "n_sign_blocks"],
    output_names=["out"],
    source=_FWHT_REG_SIGNED_SOURCE,
    header=_FWHT_REG_HEADER,
)

_FWHT_TG_SIGNED_SOURCE = """
    constexpr uint NSG = B / 256u;     // 4 (B=1024), 8 (B=2048), 16 (B=4096)
    constexpr uint TG = NSG * 32u;     // 128, 256, 512

    uint blk_id = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;

    threadgroup float buf[B];

    size_t blk_base = size_t(blk_id) * size_t(B);
    uint sign_blk_base = (blk_id % uint(n_sign_blocks)) * uint(B);
    uint local_off = sg * 256u + lane * 8u;

    float v[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        float val = static_cast<float>(x[blk_base + size_t(local_off + uint(i))]);
        if (SIGN_MODE == 1) {
            val *= static_cast<float>(signs[sign_blk_base + local_off + uint(i)]);
        }
        v[i] = val;
    }

    fwht_local_butterflies<8>(v);
    fwht_simd_shuffle_stages<8>(v, lane);

    #pragma unroll
    for (int i = 0; i < 8; i++) {
        buf[local_off + uint(i)] = v[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 256u; stride < uint(B); stride <<= 1u) {
        for (uint pair = tid; pair < (uint(B) >> 1u); pair += TG) {
            uint block = pair / stride;
            uint j = pair % stride;
            uint idx0 = block * (stride << 1u) + j;
            uint idx1 = idx0 + stride;
            float a = buf[idx0];
            float b = buf[idx1];
            buf[idx0] = a + b;
            buf[idx1] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float scale = inv_sqrt_b;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint idx = local_off + uint(i);
        float res = buf[idx] * scale;
        if (SIGN_MODE == 2) {
            res *= static_cast<float>(signs[sign_blk_base + idx]);
        }
        out[blk_base + size_t(idx)] = static_cast<T>(res);
    }
"""

_fwht_tg_signed_kernel = mx.fast.metal_kernel(
    name="sg_fwht_tg_signed",
    input_names=["x", "signs", "inv_sqrt_b", "n_sign_blocks"],
    output_names=["out"],
    source=_FWHT_TG_SIGNED_SOURCE,
    header=_FWHT_REG_HEADER,
)


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def largest_power_of_two_divisor(n: int) -> int:
    """Return the largest power of 2 dividing `n` (e.g., 5120 -> 1024, 17408 -> 1024)."""
    if n <= 0:
        raise ValueError(f"Expected positive integer, got {n}")
    return n & -n


def dense_sylvester_hadamard(n: int, normalized: bool = True) -> np.ndarray:
    """Construct exact dense Sylvester Walsh-Hadamard matrix `H_n` (optionally `/ sqrt(n)`)."""
    if not _is_power_of_two(n):
        raise ValueError(f"Sylvester Hadamard order must be a power of 2, got {n}")
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    if normalized:
        h = h / math.sqrt(float(n))
    return h


def _fwht_mlx_fallback(x: mx.array, block_size: int) -> mx.array:
    """Exact power-of-2 Sylvester FWHT in MLX for arbitrary power-of-2 sizes."""
    orig_shape = x.shape
    orig_dtype = x.dtype
    y = x.astype(mx.float32).reshape(-1, block_size)
    stride = 1
    while stride < block_size:
        y = y.reshape(-1, block_size // (2 * stride), 2, stride)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = mx.concatenate([a + b, a - b], axis=-1).reshape(-1, block_size)
        stride *= 2
    y = y * (1.0 / math.sqrt(float(block_size)))
    return y.reshape(orig_shape).astype(orig_dtype)


def apply_hadamard_rotation(
    x: mx.array,
    signs: mx.array | None = None,
    *,
    block_size: int | None = None,
    sign_mode: SignMode = "explicit-post",
) -> mx.array:
    """Apply `normalized-signed-sylvester-walsh-hadamard` along the last dimension of `x`.

    Supports all three GGML/Prism sign modes:
      - `"explicit-post"` (`LoyalAI/loyal-6gb`): `D @ (H @ x)` where `W_f = W @ H @ D`
      - `"explicit"`:                            `H @ (D @ x)` where `W_f = W @ D @ H`
      - `"identity"`:                            `H @ x`
    """
    if x.ndim == 0:
        raise ValueError("Input x must have at least 1 dimension")
    if sign_mode not in ("explicit-post", "explicit", "identity"):
        raise ValueError(f"Unsupported sign_mode {sign_mode!r}")

    k_dim = x.shape[-1]
    if x.size == 0:
        return mx.zeros_like(x)

    if block_size is None:
        if signs is not None and _is_power_of_two(int(signs.size)) and k_dim % int(signs.size) == 0:
            block_size = int(signs.size)
        else:
            block_size = largest_power_of_two_divisor(k_dim)
    if not _is_power_of_two(block_size) or k_dim % block_size != 0:
        raise ValueError(f"block_size ({block_size}) must be a power of 2 dividing K={k_dim}")

    use_signs = signs is not None and sign_mode != "identity"
    if use_signs:
        assert signs is not None
        s_1d = mx.contiguous(signs.reshape(-1).astype(mx.float32))
        if s_1d.size not in (block_size, k_dim):
            raise ValueError(
                f"signs length ({s_1d.size}) must equal block_size ({block_size}) or K ({k_dim})"
            )
        n_sign_blocks = s_1d.size // block_size
        mode_id = 2 if sign_mode == "explicit-post" else 1
    else:
        s_1d = _scalar(1.0, mx.float32).reshape(1)
        n_sign_blocks = 1
        mode_id = 0

    # Fast path 0: identity 128-point -> reuse existing zero-barrier `metal_ops.fwht_128`
    if block_size == 128 and mode_id == 0:
        x_blk = x.reshape(-1, 128)
        return fwht_128(x_blk).reshape(x.shape)

    inv_sqrt_b = 1.0 / math.sqrt(float(block_size))
    n_total_blocks = x.size // block_size
    x_contig = mx.contiguous(x)

    # Fast path 1: Register-only zero-barrier Metal FWHT (B in 64, 128, 256, 512)
    if block_size in (64, 128, 256, 512):
        total_threads = n_total_blocks * 32
        tg = min(256, max(32, total_threads))
        return _fwht_reg_signed_kernel(
            inputs=[
                x_contig,
                s_1d,
                _scalar(inv_sqrt_b, mx.float32),
                _scalar(n_sign_blocks, mx.uint32),
            ],
            template=[
                ("T", x.dtype),
                ("B", block_size),
                ("SIGN_MODE", mode_id),
            ],
            grid=(total_threads, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[x.shape],
            output_dtypes=[x.dtype],
        )[0]

    # Fast path 2: Threadgroup Metal FWHT (B in 1024, 2048, 4096)
    if block_size in (1024, 2048, 4096):
        tg = (block_size // 256) * 32
        return _fwht_tg_signed_kernel(
            inputs=[
                x_contig,
                s_1d,
                _scalar(inv_sqrt_b, mx.float32),
                _scalar(n_sign_blocks, mx.uint32),
            ],
            template=[
                ("T", x.dtype),
                ("B", block_size),
                ("SIGN_MODE", mode_id),
            ],
            grid=(n_total_blocks * tg, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[x.shape],
            output_dtypes=[x.dtype],
        )[0]

    # General fallback for tiny (<=32) or huge (>=8192) power-of-2 blocks
    y = x
    if use_signs and sign_mode == "explicit":
        s_full = mx.tile(s_1d, (k_dim // s_1d.size,)) if s_1d.size < k_dim else s_1d
        y = (y.astype(mx.float32) * s_full).astype(x.dtype)
    y = _fwht_mlx_fallback(y, block_size)
    if use_signs and sign_mode == "explicit-post":
        s_full = mx.tile(s_1d, (k_dim // s_1d.size,)) if s_1d.size < k_dim else s_1d
        y = (y.astype(mx.float32) * s_full).astype(x.dtype)
    return y


def apply_hadamard_explicit_post(
    x: mx.array,
    signs: mx.array,
    *,
    block_size: int | None = None,
) -> mx.array:
    """Apply `LoyalAI/loyal-6gb` `explicit-post` Hadamard rotation: `D * (H @ x)`."""
    return apply_hadamard_rotation(
        x,
        signs=signs,
        block_size=block_size,
        sign_mode="explicit-post",
    )


# ---------------------------------------------------------------------------
# 7. Drop-In `TernaryLinear` Module (TQ1_0 & TQ2_0 + Optional Hadamard)
# ---------------------------------------------------------------------------


class TernaryLinear(nn.Module):
    """Drop-in Apple Silicon Metal 4 Ternary Linear layer (`TQ1_0` or `TQ2_0`) + Hadamard rotation.

    Automatically dispatches:
      - `M <= 4`: 4-lane/row coalesced `metal_tq1_0_gemv` / `metal_tq2_0_gemv`
      - `M > 4`:  Metal 4 NAX `metal_tq1_0_gemm_m16` / `metal_tq2_0_gemm_m16`
    """

    def __init__(
        self,
        weight_blocks: mx.array,
        *,
        fmt: TernaryFormat = "tq1_0",
        bias: mx.array | None = None,
        hadamard_signs: mx.array | None = None,
        hadamard_block_size: int | None = None,
        hadamard_sign_mode: SignMode = "explicit-post",
        use_hadamard: bool = False,
        rpw: int | None = None,
    ) -> None:
        super().__init__()
        if fmt not in ("tq1_0", "tq2_0"):
            raise ValueError(f"Unsupported ternary format {fmt!r}; expected 'tq1_0' or 'tq2_0'")
        expected_blk = TQ1_0_BLOCK_BYTES if fmt == "tq1_0" else TQ2_0_BLOCK_BYTES
        if weight_blocks.ndim != 3 or weight_blocks.shape[2] != expected_blk:
            raise ValueError(
                f"Expected {fmt} weight_blocks shape (N, n_blocks, {expected_blk}), "
                f"got {weight_blocks.shape}"
            )

        self.fmt: TernaryFormat = fmt
        self.out_features = int(weight_blocks.shape[0])
        self.n_blocks = int(weight_blocks.shape[1])
        self.in_features = self.n_blocks * QK_K
        self.rpw = int(rpw) if rpw is not None else (2 if fmt == "tq1_0" else 1)
        self.use_hadamard = bool(use_hadamard or hadamard_signs is not None)
        self.hadamard_sign_mode: SignMode = hadamard_sign_mode
        self.hadamard_block_size = hadamard_block_size

        self.weight_blocks = mx.contiguous(weight_blocks)
        if bias is not None:
            self.bias = bias
        if hadamard_signs is not None:
            self.hadamard_signs = mx.contiguous(hadamard_signs.reshape(-1).astype(mx.float32))
        self.freeze()

    @property
    def nbytes(self) -> int:
        total = int(self["weight_blocks"].nbytes)
        if "bias" in self:
            total += int(self["bias"].nbytes)
        if "hadamard_signs" in self:
            total += int(self["hadamard_signs"].nbytes)
        return total

    @property
    def bpw(self) -> float:
        return TQ1_0_BPW if self.fmt == "tq1_0" else TQ2_0_BPW

    @classmethod
    def from_float(
        cls,
        weight: mx.array,
        *,
        bias: mx.array | None = None,
        fmt: TernaryFormat = "tq1_0",
        scale_mode: ScaleMode = "absmax",
        hadamard_signs: mx.array | None = None,
        hadamard_block_size: int | None = None,
        hadamard_sign_mode: SignMode = "explicit-post",
        use_hadamard: bool = False,
        fold_hadamard_into_weight: bool = False,
        rpw: int | None = None,
    ) -> TernaryLinear:
        """Create a `TernaryLinear` by quantizing a 2D float weight matrix `(N, K)`.

        If `fold_hadamard_into_weight=True`, folds the orthogonal rotation into `weight`
        prior to ternary quantization (`W_f = W @ H @ D` for `explicit-post`, or
        `W_f = W @ D @ H` for `explicit`) so that `TernaryLinear(x)` approximates `x @ W.T`.
        """
        if weight.ndim != 2:
            raise ValueError(f"Expected 2D weight (N, K), got shape {weight.shape}")
        w_eff = weight
        if fold_hadamard_into_weight and (use_hadamard or hadamard_signs is not None):
            w_eff = apply_hadamard_rotation(
                weight.astype(mx.float32),
                signs=hadamard_signs,
                block_size=hadamard_block_size,
                sign_mode=hadamard_sign_mode,
            )

        blocks = (
            quantize_tq1_0(w_eff, scale_mode=scale_mode)
            if fmt == "tq1_0"
            else quantize_tq2_0(w_eff, scale_mode=scale_mode)
        )
        return cls(
            blocks,
            fmt=fmt,
            bias=bias,
            hadamard_signs=hadamard_signs,
            hadamard_block_size=hadamard_block_size,
            hadamard_sign_mode=hadamard_sign_mode,
            use_hadamard=use_hadamard,
            rpw=rpw,
        )

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        fmt: TernaryFormat = "tq1_0",
        scale_mode: ScaleMode = "absmax",
        hadamard_signs: mx.array | None = None,
        hadamard_block_size: int | None = None,
        hadamard_sign_mode: SignMode = "explicit-post",
        use_hadamard: bool = False,
        fold_hadamard_into_weight: bool = False,
        rpw: int | None = None,
    ) -> TernaryLinear:
        return cls.from_float(
            linear["weight"],
            bias=linear.get("bias"),
            fmt=fmt,
            scale_mode=scale_mode,
            hadamard_signs=hadamard_signs,
            hadamard_block_size=hadamard_block_size,
            hadamard_sign_mode=hadamard_sign_mode,
            use_hadamard=use_hadamard,
            fold_hadamard_into_weight=fold_hadamard_into_weight,
            rpw=rpw,
        )

    def dequantize(self, dtype: mx.Dtype = mx.float32) -> mx.array:
        if self.fmt == "tq1_0":
            return dequantize_tq1_0_metal(self["weight_blocks"], dtype=dtype)
        return dequantize_tq2_0_metal(self["weight_blocks"], dtype=dtype)

    def __call__(self, x: mx.array) -> mx.array:
        if self.use_hadamard:
            signs = self["hadamard_signs"] if "hadamard_signs" in self else None
            x = apply_hadamard_rotation(
                x,
                signs=signs,
                block_size=self.hadamard_block_size,
                sign_mode=self.hadamard_sign_mode,
            )

        m_tokens = x.size // x.shape[-1]
        wb = self["weight_blocks"]
        if self.fmt == "tq1_0":
            y = (
                metal_tq1_0_gemv(x, wb, rpw=self.rpw)
                if m_tokens <= 4
                else metal_tq1_0_gemm_m16(x, wb)
            )
        else:
            y = (
                metal_tq2_0_gemv(x, wb, rpw=self.rpw)
                if m_tokens <= 4
                else metal_tq2_0_gemm_m16(x, wb)
            )

        if "bias" in self:
            b = self["bias"]
            y = y + (b if b.dtype == y.dtype else b.astype(y.dtype))
        return y


__all__ = [
    "QK_K",
    "TQ1_0_BLOCK_BYTES",
    "TQ1_0_BPW",
    "TQ2_0_BLOCK_BYTES",
    "TQ2_0_BPW",
    "ScaleMode",
    "SignMode",
    "TernaryFormat",
    "TernaryLinear",
    "apply_hadamard_explicit_post",
    "apply_hadamard_rotation",
    "convert_tq1_0_to_tq2_0",
    "dense_sylvester_hadamard",
    "dequantize_tq1_0_metal",
    "dequantize_tq2_0_metal",
    "largest_power_of_two_divisor",
    "metal_tq1_0_gemm_m16",
    "metal_tq1_0_gemv",
    "metal_tq2_0_gemm_m16",
    "metal_tq2_0_gemv",
    "pack_tq1_0_trits",
    "pack_tq2_0_trits",
    "quantize_tq1_0",
    "quantize_tq2_0",
    "unpack_tq1_0",
    "unpack_tq1_0_trits_and_scales",
    "unpack_tq2_0",
    "unpack_tq2_0_trits_and_scales",
]
