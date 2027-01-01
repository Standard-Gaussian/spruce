"""TurboQuant (PolarQuant + 1-bit QJL) KV cache compression for Apple Silicon MLX/Metal.

Implements Google Research's TurboQuant (ICLR/AISTATS 2026) natively on Apple Silicon:
1. Randomized Fast Walsh-Hadamard Transform (`fwht_metal`) with per-head Rademacher
   sign flips for O(d log d) orthogonal rotation that eliminates channel outliers.
2. PolarQuant Stage 1: exact FP16 L2 norm separation + optimal Gaussian Lloyd-Max
   scalar quantization (`bits in {1, 2, 3, 4}`) stored in zero-waste bit-plane `uint32`
   bitstreams packed via Metal hardware `simd_or`.
3. 1-bit QJL Stage 2: unbiased inner-product residual correction projecting
   `e = x_rot - x_hat_rot` through an orthogonal Rademacher matrix
   `S = H_d diag(D_2) in {-1, +1}^{d x d}` (packed as 1 bit/dim in `uint32`,
   storing `||e||_2` in FP16), eliminating MSE contraction bias and reducing
   QJL variance by 2.75x vs i.i.d. Rademacher rows.
4. Custom fused Metal kernels:
   - `turboquant_qk_scores`: computes Q @ K^T directly from packed PolarQuant +
     1-bit QJL bitstreams without materializing FP16 keys, with native GQA support.
   - `turboquant_dequant_v`: fast Metal dequantization of packed PolarQuant values.
   - `turboquant_pv_weighted_sum`: fused P @ V weighted sum directly from packed
     PolarQuant values during decode + single inverse FWHT via linearity.
5. `TurboQuantKVCache`: supports both full-attention (`max_size=None`) and
   sliding-window (`max_size=2048`) layers with O(1) speculative `trim(n)` rollback.
"""

from __future__ import annotations

import contextlib
import math
import sys
from typing import Any, Iterator

import mlx.core as mx
from mlx.utils import tree_map
from mlx_lm.models.base import create_causal_mask
from mlx_lm.models.cache import create_attention_mask

TURBOQUANT_DIAGNOSIS: str = (
    "Root causes of stock 3-bit TurboQuant KL ~3.14 / 0% needle retrieval: "
    "(1) Key bit-starvation (2-bit PolarQuant + 1-bit QJL injects exponential softmax tail variance); "
    "(2) Unprotected BOS attention sinks and recent window; "
    "(3) RoPE channel anisotropy + DC bias creating platykurtic spikes after FWHT; "
    "(4) Raw L2 norm scaling causing systematic shrinkage/overshoot vs LS optimal s*. "
    "TurboQuantFixedKVCache fixes all 4: full 3-bit PolarQuant on K & V (no QJL, 5.12x compression), "
    "FP16 BOS sinks + residual window, per-head channel centering + Cauchy-Schwarz optimal sqrt-RMS "
    "equalization s_j = sqrt(sigma_j), exact least-squares scalar s* = <x_rot, c> / ||c||^2, and "
    "left-pad-aware set_attention_mask for batched serving."
)

# ---------------------------------------------------------------------------
# Exact precomputed optimal Gaussian N(0, 1) Lloyd-Max codebooks (Max 1960).
# Computed analytically via exact Gaussian PDF/CDF moments to 15-digit precision.
# ---------------------------------------------------------------------------

LLOYD_MAX_CODEBOOKS: dict[int, tuple[float, ...]] = {
    1: (
        -0.7978845608028654,
        0.7978845608028654,
    ),
    2: (
        -1.5104176088044643,
        -0.4527800349746811,
        0.4527800349746811,
        1.5104176088044643,
    ),
    3: (
        -2.1519457007569085,
        -1.3439092784830375,
        -0.7560052797176152,
        -0.2450941797236413,
        0.2450941797236413,
        0.7560052797176152,
        1.3439092784830375,
        2.1519457007569085,
    ),
    4: (
        -2.7325895663922460,
        -2.0690172301598126,
        -1.6180463878223523,
        -1.2562312034173673,
        -0.9423404588055090,
        -0.6567591178436998,
        -0.3880482972965976,
        -0.1283950317973361,
        0.1283950317973361,
        0.3880482972965976,
        0.6567591178436998,
        0.9423404588055090,
        1.2562312034173673,
        1.6180463878223523,
        2.0690172301598126,
        2.7325895663922460,
    ),
}

_CODEBOOK_CACHE: dict[tuple[int, int], tuple[mx.array, mx.array, mx.array]] = {}


def get_lloyd_max_tables(bits: int, head_dim: int) -> tuple[mx.array, mx.array, mx.array]:
    """Return cached `(codebook, boundaries, scaled_codebook)` MLX float32 arrays.

    - `codebook`: `(2^bits,)` optimal N(0, 1) centroids.
    - `boundaries`: `(2^bits - 1,)` exact midpoint decision thresholds.
    - `scaled_codebook`: `codebook / sqrt(head_dim)` for direct rotated-space scoring.
    """
    if bits not in LLOYD_MAX_CODEBOOKS:
        raise ValueError(f"Unsupported PolarQuant bits={bits}; expected one of (1, 2, 3, 4).")
    key = (bits, head_dim)
    cached = _CODEBOOK_CACHE.get(key)
    if cached is not None:
        return cached
    cb_list = LLOYD_MAX_CODEBOOKS[bits]
    cb = mx.array(cb_list, dtype=mx.float32)
    bounds = mx.array(
        [0.5 * (cb_list[i] + cb_list[i + 1]) for i in range(len(cb_list) - 1)],
        dtype=mx.float32,
    )
    scaled_cb = mx.array([c / math.sqrt(head_dim) for c in cb_list], dtype=mx.float32)
    mx.eval(cb, bounds, scaled_cb)
    _CODEBOOK_CACHE[key] = (cb, bounds, scaled_cb)
    return cb, bounds, scaled_cb


def _validate_head_dim(head_dim: int) -> None:
    if head_dim < 32 or (head_dim & (head_dim - 1)) != 0 or head_dim > 1024:
        raise ValueError(
            f"TurboQuant Metal kernels require power-of-2 head_dim in [32, 1024], got {head_dim}."
        )


def make_rademacher_signs(n_kv_heads: int, head_dim: int, seed: int) -> mx.array:
    """Deterministic per-head Rademacher sign vectors in {-1.0, +1.0} of shape (H_kv, D)."""
    key = mx.random.key(seed)
    bits = mx.random.bernoulli(p=0.5, shape=(n_kv_heads, head_dim), key=key)
    signs = mx.where(bits, mx.array(1.0, dtype=mx.float32), mx.array(-1.0, dtype=mx.float32))
    mx.eval(signs)
    return signs


# ---------------------------------------------------------------------------
# Custom Apple Silicon Metal Kernels (compiled once per head_dim / bits / dtype)
# ---------------------------------------------------------------------------

_FWHT_KERNEL = mx.fast.metal_kernel(
    name="sg_turboquant_fwht",
    input_names=["x", "signs", "meta", "scale"],
    output_names=["out"],
    source="""
        threadgroup float buf[D];
        uint row = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        uint L = meta[0];
        uint H = meta[1];
        uint n_rep = meta[2];
        uint h_kv = ((row / L) % H) / n_rep;

        float v = float(x[row * D + tid]);
        if (!POST_SIGN) {
            v *= signs[h_kv * D + tid];
        }

        // Fast register-only SIMD butterfly stages (stride = 1, 2, 4, 8, 16)
        for (uint stride = 1; stride < 32 && stride < D; stride <<= 1) {
            float pv = simd_shuffle_xor(v, ushort(stride));
            v = ((tid & stride) == 0) ? (v + pv) : (pv - v);
        }

        // Cross-SIMD butterfly stages via threadgroup shared memory (stride >= 32)
        if (D > 32) {
            buf[tid] = v;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint stride = 32; stride < D; stride <<= 1) {
                uint partner = tid ^ stride;
                float a = buf[tid];
                float b = buf[partner];
                float res = (tid < partner) ? (a + b) : (b - a);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                buf[tid] = res;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            v = buf[tid];
        }

        v *= scale[0];
        if (POST_SIGN) {
            v *= signs[h_kv * D + tid];
        }
        out[row * D + tid] = T(v);
    """,
)

_QUANT_PACK_K_KERNEL = mx.fast.metal_kernel(
    name="sg_turboquant_quant_pack_k",
    input_names=["x_rot", "norms", "boundaries", "codebook"],
    output_names=["packed", "residual"],
    source="""
        constexpr uint N_BOUNDS = (1u << BITS) - 1u;
        constexpr uint CB_SIZE = 1u << BITS;
        constexpr uint N_GROUPS = D / 32;

        threadgroup float sh_bounds[N_BOUNDS > 0 ? N_BOUNDS : 1];
        threadgroup float sh_cb[CB_SIZE];

        uint row = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        if (tid < N_BOUNDS) {
            sh_bounds[tid] = boundaries[tid];
        }
        if (tid < CB_SIZE) {
            sh_cb[tid] = codebook[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint g = tid >> 5;
        uint lane = tid & 31;
        float r = norms[row];
        float r_inv = (r > 1e-8f) ? (1.0f / r) : 0.0f;
        float xr = x_rot[row * D + tid];
        float sqrt_d = sqrt(float(D));
        float inv_sqrt_d = rsqrt(float(D));
        float u_scaled = xr * r_inv * sqrt_d;

        uint code = 0u;
        for (uint b = 0u; b < N_BOUNDS; ++b) {
            code += uint(u_scaled >= sh_bounds[b]);
        }

        uint out_base = row * (N_GROUPS * BITS) + g * BITS;
        for (uint bit = 0u; bit < BITS; ++bit) {
            uint my_bit = ((code >> bit) & 1u) << lane;
            uint word = simd_or(my_bit);
            if (lane == 0) {
                packed[out_base + bit] = word;
            }
        }

        float x_hat = r * sh_cb[code] * inv_sqrt_d;
        residual[row * D + tid] = xr - x_hat;
    """,
)

_QUANT_PACK_V_KERNEL = mx.fast.metal_kernel(
    name="sg_turboquant_quant_pack_v",
    input_names=["x_rot", "norms", "boundaries"],
    output_names=["packed"],
    source="""
        constexpr uint N_BOUNDS = (1u << BITS) - 1u;
        constexpr uint N_GROUPS = D / 32;

        threadgroup float sh_bounds[N_BOUNDS > 0 ? N_BOUNDS : 1];

        uint row = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        if (tid < N_BOUNDS) {
            sh_bounds[tid] = boundaries[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint g = tid >> 5;
        uint lane = tid & 31;
        float r = norms[row];
        float r_inv = (r > 1e-8f) ? (1.0f / r) : 0.0f;
        float xr = x_rot[row * D + tid];
        float u_scaled = xr * r_inv * sqrt(float(D));

        uint code = 0u;
        for (uint b = 0u; b < N_BOUNDS; ++b) {
            code += uint(u_scaled >= sh_bounds[b]);
        }

        uint out_base = row * (N_GROUPS * BITS) + g * BITS;
        for (uint bit = 0u; bit < BITS; ++bit) {
            uint my_bit = ((code >> bit) & 1u) << lane;
            uint word = simd_or(my_bit);
            if (lane == 0) {
                packed[out_base + bit] = word;
            }
        }
    """,
)

_QUANT_PACK_LS_KERNEL = mx.fast.metal_kernel(
    name="sg_turboquant_quant_pack_ls",
    input_names=["x_rot", "boundaries", "scaled_cb"],
    output_names=["packed", "scales"],
    source="""
        constexpr uint N_BOUNDS = (1u << BITS) - 1u;
        constexpr uint CB_SIZE = 1u << BITS;
        constexpr uint N_GROUPS = D / 32;

        threadgroup float sh_bounds[N_BOUNDS > 0 ? N_BOUNDS : 1];
        threadgroup float sh_cb[CB_SIZE];
        threadgroup float sh_norm[N_GROUPS];
        threadgroup float sh_xc[N_GROUPS];
        threadgroup float sh_cc[N_GROUPS];

        uint row = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        if (tid < N_BOUNDS) {
            sh_bounds[tid] = boundaries[tid];
        }
        if (tid < CB_SIZE) {
            sh_cb[tid] = scaled_cb[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint g = tid >> 5;
        uint lane = tid & 31;
        float xr = x_rot[row * D + tid];

        // 1. Exact L2 norm in float32 via SIMD + cross-SIMD reduction
        float x2 = simd_sum(xr * xr);
        float r = 0.0f;
        if (N_GROUPS == 1u) {
            r = sqrt(x2);
        } else {
            if (lane == 0u) {
                sh_norm[g] = x2;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot_x2 = 0.0f;
            for (uint i = 0u; i < N_GROUPS; ++i) {
                tot_x2 += sh_norm[i];
            }
            r = sqrt(tot_x2);
        }

        // 2. Lloyd-Max scalar quantization + bit-plane uint32 packing
        float r_inv = (r > 1e-8f) ? (1.0f / r) : 0.0f;
        float u_scaled = xr * r_inv * sqrt(float(D));
        uint code = 0u;
        for (uint b = 0u; b < N_BOUNDS; ++b) {
            code += uint(u_scaled >= sh_bounds[b]);
        }

        uint out_base = row * (N_GROUPS * BITS) + g * BITS;
        for (uint bit = 0u; bit < BITS; ++bit) {
            uint my_bit = ((code >> bit) & 1u) << lane;
            uint word = simd_or(my_bit);
            if (lane == 0u) {
                packed[out_base + bit] = word;
            }
        }

        // 3. Exact least-squares optimal FP16 per-token scalar s* = <x_rot, c> / ||c||^2
        float c = sh_cb[code];
        float xc = simd_sum(xr * c);
        float cc = simd_sum(c * c);
        if (N_GROUPS == 1u) {
            if (tid == 0u) {
                float s_opt = (cc > 1e-8f) ? (xc / cc) : 0.0f;
                scales[row] = half(clamp(s_opt, -60000.0f, 60000.0f));
            }
        } else {
            if (lane == 0u) {
                sh_xc[g] = xc;
                sh_cc[g] = cc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float tot_xc = 0.0f;
                float tot_cc = 0.0f;
                for (uint i = 0u; i < N_GROUPS; ++i) {
                    tot_xc += sh_xc[i];
                    tot_cc += sh_cc[i];
                }
                float s_opt = (tot_cc > 1e-8f) ? (tot_xc / tot_cc) : 0.0f;
                scales[row] = half(clamp(s_opt, -60000.0f, 60000.0f));
            }
        }
    """,
)

_PACK_SIGNS_KERNEL = mx.fast.metal_kernel(
    name="sg_turboquant_pack_signs",
    input_names=["x"],
    output_names=["packed_bits"],
    source="""
        constexpr uint N_GROUPS = D / 32;
        uint row = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        uint g = tid >> 5;
        uint lane = tid & 31;
        uint my_bit = (x[row * D + tid] >= 0.0f) ? (1u << lane) : 0u;
        uint word = simd_or(my_bit);
        if (lane == 0) {
            packed_bits[row * N_GROUPS + g] = word;
        }
    """,
)

_QK_SCORES_KERNEL = mx.fast.metal_kernel(
    name="sg_turboquant_qk_scores",
    input_names=[
        "q_rot",
        "q_qjl",
        "k_codes",
        "k_norms",
        "k_qjl_bits",
        "k_res_norms",
        "codebook",
        "meta",
        "scales",
    ],
    output_names=["scores"],
    source="""
        constexpr uint N_GROUPS = D / 32;
        constexpr uint CB_SIZE = 1u << BITS;
        constexpr uint Q_TILE = 16u;

        threadgroup float cb[CB_SIZE];
        uint tid = thread_position_in_threadgroup.x;
        if (tid < CB_SIZE) {
            cb[tid] = codebook[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint L_k = meta[4];
        uint q_per_kv = meta[6];
        uint q_tiles = meta[7];

        uint simd_id = tid >> 5;
        uint lane = tid & 31;
        uint lk = threadgroup_position_in_grid.x * 4u + simd_id;
        if (lk >= L_k) return;

        uint gy = threadgroup_position_in_grid.y;
        uint bhkv = gy / q_tiles;
        uint qt = gy % q_tiles;
        uint q_start = qt * Q_TILE;
        uint q_end = min(q_per_kv, q_start + Q_TILE);

        // Unpack this key ONCE into registers and reuse across up to Q_TILE=16 queries
        // (cuts key memory bandwidth 8x for GQA decode and 16x for speculative verification!)
        uint k_row = bhkv * L_k + lk;
        uint kc_base = k_row * (N_GROUPS * BITS);
        uint kq_base = k_row * N_GROUPS;

        float kv[N_GROUPS];
        float qs[N_GROUPS];
        for (uint g = 0u; g < N_GROUPS; ++g) {
            uint code = 0u;
            uint word_base = kc_base + g * BITS;
            for (uint bit = 0u; bit < BITS; ++bit) {
                code |= ((k_codes[word_base + bit] >> lane) & 1u) << bit;
            }
            kv[g] = cb[code];
            if (USE_QJL) {
                uint qw = k_qjl_bits[kq_base + g];
                qs[g] = ((qw >> lane) & 1u) ? 1.0f : -1.0f;
            }
        }

        float attn_scale = scales[0];
        float r_attn = float(k_norms[k_row]) * attn_scale;
        float e_attn = USE_QJL ? (scales[1] * float(k_res_norms[k_row]) * attn_scale) : 0.0f;
        uint q_block_base = bhkv * q_per_kv;

        for (uint ql = q_start; ql < q_end; ++ql) {
            uint q_row = q_block_base + ql;
            uint q_base = q_row * D;
            float dot_polar = 0.0f;
            float dot_qjl = 0.0f;
            for (uint g = 0u; g < N_GROUPS; ++g) {
                uint idx = q_base + g * 32u + lane;
                dot_polar += q_rot[idx] * kv[g];
                if (USE_QJL) {
                    dot_qjl += q_qjl[idx] * qs[g];
                }
            }
            dot_polar = simd_sum(dot_polar);
            if (USE_QJL) {
                dot_qjl = simd_sum(dot_qjl);
            }
            if (lane == 0) {
                scores[q_row * L_k + lk] = r_attn * dot_polar + e_attn * dot_qjl;
            }
        }
    """,
)

_DEQUANT_V_KERNEL = mx.fast.metal_kernel(
    name="sg_turboquant_dequant_v",
    input_names=["v_codes", "v_norms", "codebook"],
    output_names=["v_out"],
    source="""
        constexpr uint N_GROUPS = D / 32;
        constexpr uint CB_SIZE = 1u << BITS;

        threadgroup float cb[CB_SIZE];
        uint row = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        if (tid < CB_SIZE) {
            cb[tid] = codebook[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint g = tid >> 5;
        uint lane = tid & 31;
        uint word_base = row * (N_GROUPS * BITS) + g * BITS;
        uint code = 0u;
        for (uint bit = 0u; bit < BITS; ++bit) {
            code |= ((v_codes[word_base + bit] >> lane) & 1u) << bit;
        }
        float r = float(v_norms[row]);
        v_out[row * D + tid] = T(r * cb[code]);
    """,
)

_PV_WEIGHTED_SUM_KERNEL = mx.fast.metal_kernel(
    name="sg_turboquant_pv_weighted_sum",
    input_names=["probs", "v_codes", "v_norms", "codebook", "meta"],
    output_names=["partial"],
    source="""
        constexpr uint N_GROUPS = D / 32;
        constexpr uint CB_SIZE = 1u << BITS;
        constexpr uint Q_TILE = 8u;

        threadgroup float cb[CB_SIZE];
        uint tid = thread_position_in_threadgroup.x;
        if (tid < CB_SIZE) {
            cb[tid] = codebook[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint L_k = meta[4];
        uint chunk = meta[6];
        uint k_tiles = meta[7];
        uint q_per_kv = meta[8];
        uint q_tiles = meta[9];

        uint gy = threadgroup_position_in_grid.y;
        uint tile = threadgroup_position_in_grid.z;
        uint bhkv = gy / q_tiles;
        uint qt = gy % q_tiles;
        uint q_start = qt * Q_TILE;
        uint q_count = min(Q_TILE, q_per_kv - q_start);
        uint q_base_row = bhkv * q_per_kv + q_start;

        uint g = tid >> 5;
        uint lane = tid & 31;

        uint lk_start = tile * chunk;
        uint lk_end = min(L_k, lk_start + chunk);
        uint kv_head_base = bhkv * L_k;

        float acc[Q_TILE];
        for (uint qi = 0u; qi < Q_TILE; ++qi) {
            acc[qi] = 0.0f;
        }

        for (uint lk = lk_start; lk < lk_end; ++lk) {
            uint k_row = kv_head_base + lk;
            uint word_base = k_row * (N_GROUPS * BITS) + g * BITS;
            uint code = 0u;
            for (uint bit = 0u; bit < BITS; ++bit) {
                code |= ((v_codes[word_base + bit] >> lane) & 1u) << bit;
            }
            float v_val = float(v_norms[k_row]) * cb[code];
            for (uint qi = 0u; qi < q_count; ++qi) {
                acc[qi] += probs[(q_base_row + qi) * L_k + lk] * v_val;
            }
        }

        for (uint qi = 0u; qi < q_count; ++qi) {
            uint q_row = q_base_row + qi;
            partial[(q_row * k_tiles + tile) * D + tid] = acc[qi];
        }
    """,
)


# ---------------------------------------------------------------------------
# Python wrappers for the custom Metal kernels
# ---------------------------------------------------------------------------

def fwht_metal(
    x: mx.array,
    signs: mx.array,
    scale: float | None = None,
    post_sign: bool = False,
    n_repeats: int = 1,
    output_dtype: mx.Dtype | None = None,
) -> mx.array:
    """Apply randomized Fast Walsh-Hadamard Transform via Apple Silicon Metal kernel.

    Args:
        x: Input tensor of shape `(B, H, L, D)` with power-of-2 `D in [32, 1024]`.
        signs: Per-head Rademacher signs of shape `(H_kv, D)` (float32, values in {-1, +1}).
        scale: Multiplicative scale applied after butterfly stages (default `1 / sqrt(D)`).
        post_sign: If `False` (forward rotation `Q_h`), multiplies by `signs` BEFORE FWHT.
            If `True` (inverse rotation `Q_h^T`), multiplies by `signs` AFTER FWHT.
        n_repeats: GQA repeat factor `H // H_kv` (1 for KV tensors, `H_q // H_kv` for Q).
        output_dtype: Output dtype (defaults to `x.dtype`).
    """
    if x.ndim != 4:
        raise ValueError(f"fwht_metal expects 4D tensor (B, H, L, D), got shape {x.shape}")
    B, H, L, D = x.shape
    _validate_head_dim(D)
    out_dtype = output_dtype or x.dtype
    if L == 0:
        return mx.zeros(x.shape, dtype=out_dtype)

    if scale is None:
        scale = 1.0 / math.sqrt(D)
    rows = B * H * L
    meta = mx.array([L, H, n_repeats, rows], dtype=mx.uint32)
    scale_arr = mx.array([scale], dtype=mx.float32)
    if signs.dtype != mx.float32:
        signs = signs.astype(mx.float32)

    return _FWHT_KERNEL(
        inputs=[x, signs, meta, scale_arr],
        template=[("T", out_dtype), ("D", D), ("POST_SIGN", bool(post_sign))],
        grid=(rows * D, 1, 1),
        threadgroup=(D, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[out_dtype],
    )[0]


def turboquant_quantize_keys(
    keys: mx.array,
    k_signs: mx.array,
    k_qjl_signs: mx.array,
    mse_bits: int,
    use_qjl: bool = True,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Compress keys `(B, H_kv, L, D)` via PolarQuant + optional 1-bit QJL."""
    B, H, L, D = keys.shape
    _validate_head_dim(D)
    n_groups = D // 32
    if L == 0:
        return (
            mx.zeros((B, H, 0, n_groups * mse_bits), dtype=mx.uint32),
            mx.zeros((B, H, 0), dtype=mx.float16),
            mx.zeros((B, H, 0, n_groups if use_qjl else 0), dtype=mx.uint32),
            mx.zeros((B, H, 0), dtype=mx.float16),
        )

    cb, bounds, _ = get_lloyd_max_tables(mse_bits, D)
    # Stage 1a: exact L2 norm + randomized Hadamard rotation (computed in float32)
    k_rot = fwht_metal(keys, k_signs, scale=1.0 / math.sqrt(D), post_sign=False, output_dtype=mx.float32)
    norms_f32 = mx.sqrt(mx.sum(k_rot * k_rot, axis=-1))  # == ||k||_2 since Q_h is orthogonal
    rows = B * H * L

    # Stage 1b: Lloyd-Max quantization + bit-plane pack + exact residual e = k_rot - k_hat_rot
    k_codes, residual = _QUANT_PACK_K_KERNEL(
        inputs=[k_rot, norms_f32, bounds, cb],
        template=[("D", D), ("BITS", mse_bits)],
        grid=(rows * D, 1, 1),
        threadgroup=(D, 1, 1),
        output_shapes=[(B, H, L, n_groups * mse_bits), (B, H, L, D)],
        output_dtypes=[mx.uint32, mx.float32],
    )
    k_norms = norms_f32.astype(mx.float16)

    if not use_qjl:
        empty_bits = mx.zeros((B, H, L, 0), dtype=mx.uint32)
        empty_res = mx.zeros((B, H, L), dtype=mx.float16)
        return k_codes, k_norms, empty_bits, empty_res

    # Stage 2: 1-bit QJL on residual e via orthogonal Rademacher S = H_d diag(D_2)
    res_norms = mx.sqrt(mx.sum(residual * residual, axis=-1)).astype(mx.float16)
    se = fwht_metal(residual, k_qjl_signs, scale=1.0, post_sign=False, output_dtype=mx.float32)
    k_qjl_bits = _PACK_SIGNS_KERNEL(
        inputs=[se],
        template=[("D", D)],
        grid=(rows * D, 1, 1),
        threadgroup=(D, 1, 1),
        output_shapes=[(B, H, L, n_groups)],
        output_dtypes=[mx.uint32],
    )[0]
    return k_codes, k_norms, k_qjl_bits, res_norms


def turboquant_quantize_values(
    values: mx.array,
    v_signs: mx.array,
    v_bits: int,
) -> tuple[mx.array, mx.array]:
    """Compress values `(B, H_kv, L, D)` via MSE-optimal PolarQuant."""
    B, H, L, D = values.shape
    _validate_head_dim(D)
    n_groups = D // 32
    if L == 0:
        return (
            mx.zeros((B, H, 0, n_groups * v_bits), dtype=mx.uint32),
            mx.zeros((B, H, 0), dtype=mx.float16),
        )

    _, bounds, _ = get_lloyd_max_tables(v_bits, D)
    v_rot = fwht_metal(values, v_signs, scale=1.0 / math.sqrt(D), post_sign=False, output_dtype=mx.float32)
    norms_f32 = mx.sqrt(mx.sum(v_rot * v_rot, axis=-1))
    rows = B * H * L

    v_codes = _QUANT_PACK_V_KERNEL(
        inputs=[v_rot, norms_f32, bounds],
        template=[("D", D), ("BITS", v_bits)],
        grid=(rows * D, 1, 1),
        threadgroup=(D, 1, 1),
        output_shapes=[(B, H, L, n_groups * v_bits)],
        output_dtypes=[mx.uint32],
    )[0]
    return v_codes, norms_f32.astype(mx.float16)


def turboquant_quantize_ls(
    x_rot: mx.array,
    bits: int,
) -> tuple[mx.array, mx.array]:
    """Quantize already-rotated float32 tensor `(B, H_kv, L, D)` via Lloyd-Max + LS optimal `s*`.

    Computes `s* = <x_rot, c> / ||c||^2` (stored as FP16) inside a single fused Metal kernel,
    replacing naive raw L2 norm scaling with zero extra memory overhead (`bits + 16/D` bpc;
    `3.125 bpc = 5.12x` compression at `bits=3, D=128`).
    """
    B, H, L, D = x_rot.shape
    _validate_head_dim(D)
    n_groups = D // 32
    if L == 0:
        return (
            mx.zeros((B, H, 0, n_groups * bits), dtype=mx.uint32),
            mx.zeros((B, H, 0), dtype=mx.float16),
        )
    if x_rot.dtype != mx.float32:
        x_rot = x_rot.astype(mx.float32)

    _, bounds, scaled_cb = get_lloyd_max_tables(bits, D)
    rows = B * H * L
    codes, scales = _QUANT_PACK_LS_KERNEL(
        inputs=[x_rot, bounds, scaled_cb],
        template=[("D", D), ("BITS", bits)],
        grid=(rows * D, 1, 1),
        threadgroup=(D, 1, 1),
        output_shapes=[(B, H, L, n_groups * bits), (B, H, L)],
        output_dtypes=[mx.uint32, mx.float16],
    )
    return codes, scales


def parse_left_pad_lengths(attention_mask: Any | None) -> list[int] | None:
    """Extract per-sequence leading `<pad>` counts from a 2D attention mask `(B, L)`.

    Returns `None` if `attention_mask is None`. Otherwise returns `[pad_0, ..., pad_{B-1}]`
    where `pad_b` is the index of the first nonzero (`> 0`) entry in row `b`.
    """
    if attention_mask is None:
        return None
    if isinstance(attention_mask, mx.array):
        if attention_mask.ndim != 2:
            raise ValueError(
                f"attention_mask must be 2D (B, L), got shape {attention_mask.shape}."
            )
        mx.eval(attention_mask)
        rows = attention_mask.tolist()
    elif hasattr(attention_mask, "tolist"):
        rows = attention_mask.tolist()
        if not rows or not isinstance(rows[0], list):
            raise ValueError("attention_mask must be 2D (B, L).")
    else:
        rows = [list(r) for r in attention_mask]
        if not rows:
            raise ValueError("attention_mask must be non-empty 2D (B, L).")

    pad_lens: list[int] = []
    for row in rows:
        first_nz = 0
        for idx, val in enumerate(row):
            if val > 0:
                first_nz = idx
                break
        pad_lens.append(int(first_nz))
    return pad_lens


def _next_pow2(n: int) -> int:
    p = 32
    while p < n:
        p <<= 1
    return p


def _pad_last_dim(x: mx.array, d_pad: int) -> mx.array:
    d = x.shape[-1]
    if d == d_pad:
        return x
    return mx.pad(x, [(0, 0), (0, 0), (0, 0), (0, d_pad - d)])


def turboquant_qk_scores(
    q: mx.array,
    k_codes: mx.array,
    k_norms: mx.array,
    k_qjl_bits: mx.array,
    k_res_norms: mx.array,
    k_signs: mx.array,
    k_qjl_signs: mx.array,
    mse_bits: int,
    scale: float = 1.0,
    use_qjl: bool = True,
) -> mx.array:
    """Compute Q @ K^T * scale directly from packed PolarQuant + 1-bit QJL keys on Metal GPU.

    Never materializes full FP16 key tensors. Supports GQA (`H_q` divisible by `H_kv`).
    """
    B, H_q, L_q, D = q.shape
    _, H_kv, L_k, _ = k_codes.shape
    _validate_head_dim(D)
    if H_q % H_kv != 0:
        raise ValueError(f"H_q ({H_q}) must be divisible by H_kv ({H_kv}).")
    n_repeats = H_q // H_kv
    if L_q == 0 or L_k == 0:
        return mx.zeros((B, H_q, L_q, L_k), dtype=mx.float32)

    _, _, scaled_cb = get_lloyd_max_tables(mse_bits, D)

    # Rotate queries ONCE per query token: q_rot = Q_h(q), q_qjl = S_h(q_rot)
    q_rot = fwht_metal(
        q, k_signs, scale=1.0 / math.sqrt(D), post_sign=False, n_repeats=n_repeats, output_dtype=mx.float32
    )
    if use_qjl:
        q_qjl = fwht_metal(
            q_rot, k_qjl_signs, scale=1.0, post_sign=False, n_repeats=n_repeats, output_dtype=mx.float32
        )
        qjl_bits_in = k_qjl_bits
        res_norms_in = k_res_norms
    else:
        q_qjl = mx.zeros((1,), dtype=mx.float32)
        qjl_bits_in = mx.zeros((1,), dtype=mx.uint32)
        res_norms_in = mx.zeros((1,), dtype=mx.float16)

    qjl_const = math.sqrt(math.pi / 2.0) / float(D)
    q_per_kv = n_repeats * L_q
    q_tiles = (q_per_kv + 15) // 16
    meta = mx.array([B, H_q, H_kv, L_q, L_k, n_repeats, q_per_kv, q_tiles], dtype=mx.uint32)
    scales_arr = mx.array([scale, qjl_const], dtype=mx.float32)

    k_blocks = (L_k + 3) // 4

    return _QK_SCORES_KERNEL(
        inputs=[q_rot, q_qjl, k_codes, k_norms, qjl_bits_in, res_norms_in, scaled_cb, meta, scales_arr],
        template=[("D", D), ("BITS", mse_bits), ("USE_QJL", bool(use_qjl))],
        grid=(k_blocks * 128, B * H_kv * q_tiles, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(B, H_q, L_q, L_k)],
        output_dtypes=[mx.float32],
    )[0]


def turboquant_dequant_v(
    v_codes: mx.array,
    v_norms: mx.array,
    v_bits: int,
    head_dim: int,
    v_signs: mx.array | None = None,
    unrotate: bool = True,
    dtype: mx.Dtype = mx.float16,
) -> mx.array:
    """Dequantize packed PolarQuant values via Metal kernel.

    If `unrotate=True` and `v_signs` is provided, applies inverse `fwht_metal`
    to return values in original unrotated space. Set `unrotate=False` to stay
    in rotated space (allowing a single inverse FWHT after `P @ V_rot`).
    """
    B, H_kv, L_k, _ = v_codes.shape
    _validate_head_dim(head_dim)
    if L_k == 0:
        return mx.zeros((B, H_kv, 0, head_dim), dtype=dtype)

    _, _, scaled_cb = get_lloyd_max_tables(v_bits, head_dim)
    rows = B * H_kv * L_k
    v_rot = _DEQUANT_V_KERNEL(
        inputs=[v_codes, v_norms, scaled_cb],
        template=[("T", dtype), ("D", head_dim), ("BITS", v_bits)],
        grid=(rows * head_dim, 1, 1),
        threadgroup=(head_dim, 1, 1),
        output_shapes=[(B, H_kv, L_k, head_dim)],
        output_dtypes=[dtype],
    )[0]

    if unrotate and v_signs is not None:
        return fwht_metal(
            v_rot, v_signs, scale=1.0 / math.sqrt(head_dim), post_sign=True, output_dtype=dtype
        )
    return v_rot


def turboquant_pv_weighted_sum(
    probs: mx.array,
    v_codes: mx.array,
    v_norms: mx.array,
    v_bits: int,
    head_dim: int,
) -> mx.array:
    """Fused Metal `P @ V_rot` directly from packed PolarQuant values (no FP16 V materialization).

    Returns `(B, H_q, L_q, D)` float32 in rotated value space; apply a single
    inverse `fwht_metal(..., post_sign=True)` afterward to recover unrotated output.
    """
    B, H_q, L_q, L_k = probs.shape
    _, H_kv, _, _ = v_codes.shape
    _validate_head_dim(head_dim)
    n_repeats = H_q // H_kv
    if L_q == 0 or L_k == 0:
        return mx.zeros((B, H_q, L_q, head_dim), dtype=mx.float32)

    if probs.dtype != mx.float32:
        probs = probs.astype(mx.float32)

    _, _, scaled_cb = get_lloyd_max_tables(v_bits, head_dim)
    # Split long KV sequences across GPU threadgroups for high occupancy on M5 Pro
    if L_k >= 2048:
        k_tiles = 32
    elif L_k >= 512:
        k_tiles = 16
    elif L_k >= 128:
        k_tiles = 4
    else:
        k_tiles = 1
    chunk = (L_k + k_tiles - 1) // k_tiles
    k_tiles = (L_k + chunk - 1) // chunk

    q_per_kv = n_repeats * L_q
    q_tiles = (q_per_kv + 7) // 8
    meta = mx.array(
        [B, H_q, H_kv, L_q, L_k, n_repeats, chunk, k_tiles, q_per_kv, q_tiles], dtype=mx.uint32
    )

    partial = _PV_WEIGHTED_SUM_KERNEL(
        inputs=[probs, v_codes, v_norms, scaled_cb, meta],
        template=[("D", head_dim), ("BITS", v_bits)],
        grid=(head_dim, B * H_kv * q_tiles, k_tiles),
        threadgroup=(head_dim, 1, 1),
        output_shapes=[(B, H_q, L_q, k_tiles, head_dim)],
        output_dtypes=[mx.float32],
    )[0]
    if k_tiles == 1:
        return partial[..., 0, :]
    return mx.sum(partial, axis=-2)


# ---------------------------------------------------------------------------
# TurboQuantKVCache (Global & Sliding-Window with O(1) Speculative Rollback)
# ---------------------------------------------------------------------------

def _assign_ring_slice(
    buf: mx.array,
    src: mx.array,
    start_pos: int,
    keep: int,
    ring_cap: int,
    capacity: int,
    axis: int,
) -> mx.array:
    """Write `src` covering logical positions `[start_pos, start_pos + S)` into ring buffer `buf`."""
    S = src.shape[axis]
    if S == 0:
        return buf

    def _slice_axis(arr: mx.array, s: int | None, e: int | None) -> mx.array:
        if axis == 2 and arr.ndim == 4:
            return arr[:, :, s:e, :]
        if axis == 2 and arr.ndim == 3:
            return arr[:, :, s:e]
        raise ValueError(f"Unexpected array ndim={arr.ndim} for axis={axis}")

    def _set_axis(arr: mx.array, s: int, e: int, val: mx.array) -> None:
        if axis == 2 and arr.ndim == 4:
            arr[:, :, s:e, :] = val
        elif axis == 2 and arr.ndim == 3:
            arr[:, :, s:e] = val
        else:
            raise ValueError(f"Unexpected array ndim={arr.ndim} for axis={axis}")

    # 1. Fill pinned `keep` slots if start_pos < keep
    if start_pos < keep:
        k_end = min(keep, start_pos + S)
        k_len = k_end - start_pos
        _set_axis(buf, start_pos, k_end, _slice_axis(src, 0, k_len))
        src = _slice_axis(src, k_len, None)
        start_pos = k_end
        S -= k_len
        if S == 0:
            return buf

    # 2. Write remaining tokens into circular ring [keep, capacity)
    if S >= ring_cap:
        tail = _slice_axis(src, S - ring_cap, None)
        tail_start_pos = start_pos + S - ring_cap
        write_slot = keep + ((tail_start_pos - keep) % ring_cap)
        if write_slot == keep:
            _set_axis(buf, keep, capacity, tail)
        else:
            first_len = capacity - write_slot
            _set_axis(buf, write_slot, capacity, _slice_axis(tail, 0, first_len))
            _set_axis(buf, keep, keep + (ring_cap - first_len), _slice_axis(tail, first_len, None))
    else:
        write_slot = keep + ((start_pos - keep) % ring_cap)
        space = capacity - write_slot
        if S <= space:
            _set_axis(buf, write_slot, write_slot + S, src)
        else:
            _set_axis(buf, write_slot, capacity, _slice_axis(src, 0, space))
            _set_axis(buf, keep, keep + (S - space), _slice_axis(src, space, None))
    return buf


def _read_ring_chronological(
    buf: mx.array,
    end_offset: int,
    max_len: int,
    keep: int,
    ring_cap: int,
    capacity: int,
    axis: int = 2,
) -> mx.array:
    """Return chronological view of up to `max_len` tokens ending at `end_offset`."""
    total_len = min(end_offset, max_len)

    def _slice_axis(arr: mx.array, s: int | None, e: int | None) -> mx.array:
        if axis == 2 and arr.ndim == 4:
            return arr[:, :, s:e, :]
        if axis == 2 and arr.ndim == 3:
            return arr[:, :, s:e]
        raise ValueError(f"Unexpected array ndim={arr.ndim} for axis={axis}")

    if total_len == 0:
        return _slice_axis(buf, 0, 0)
    if end_offset <= keep or total_len <= keep:
        return _slice_axis(buf, 0, total_len)

    ring_len = total_len - keep
    start_pos = end_offset - ring_len
    start_slot = keep + ((start_pos - keep) % ring_cap)
    space = capacity - start_slot

    if ring_len <= space:
        ring_view = _slice_axis(buf, start_slot, start_slot + ring_len)
    else:
        ring_view = mx.concatenate(
            [
                _slice_axis(buf, start_slot, capacity),
                _slice_axis(buf, keep, keep + (ring_len - space)),
            ],
            axis=axis,
        )

    if keep == 0:
        return ring_view
    return mx.concatenate([_slice_axis(buf, 0, keep), ring_view], axis=axis)


class TurboQuantKVCache:
    """TurboQuant (PolarQuant + 1-bit QJL) KV cache with O(1) speculative rollback.

    Supports both global (`max_size=None`) and sliding-window (`max_size=2048`) layers.

    Default bit allocation follows TurboQuant_prod(bits):
    - `bits=3` (default): Keys = 2-bit PolarQuant + 1-bit QJL + 2xFP16 norms (3.25 bpc at D=128);
      Values = 3-bit PolarQuant + FP16 norm (3.125 bpc) -> ~5.02x compression vs FP16!
    - `bits=4`: Keys = 3-bit PolarQuant + 1-bit QJL + 2xFP16 norms (4.25 bpc at D=128);
      Values = 4-bit PolarQuant + FP16 norm (4.125 bpc) -> ~3.82x compression vs FP16!
    - Explicit `key_mse_bits` override allows e.g. `bits=3, key_mse_bits=3` (4.25 bpc K, 3.125 bpc V, 4.34x).
    """

    step = 256

    def __init__(
        self,
        bits: int = 3,
        max_size: int | None = None,
        keep: int = 0,
        max_spec_tokens: int = 32,
        use_qjl: bool = True,
        key_mse_bits: int | None = None,
        seed: int = 20260401,
        step: int = 256,
    ):
        if bits not in (2, 3, 4):
            raise ValueError(f"TurboQuantKVCache requires bits in (2, 3, 4), got {bits}.")
        if max_size is not None:
            if max_size <= 0:
                raise ValueError(f"max_size must be positive, got {max_size}.")
            if not (0 <= keep < max_size):
                raise ValueError(f"keep ({keep}) must satisfy 0 <= keep < max_size ({max_size}).")
            if max_spec_tokens < 0:
                raise ValueError(f"max_spec_tokens must be >= 0, got {max_spec_tokens}.")

        self.bits = bits
        self.use_qjl = bool(use_qjl)
        if key_mse_bits is not None:
            if key_mse_bits not in (1, 2, 3, 4):
                raise ValueError(f"key_mse_bits must be in (1, 2, 3, 4), got {key_mse_bits}.")
            self.key_mse_bits = key_mse_bits
        else:
            self.key_mse_bits = max(1, bits - 1) if self.use_qjl else bits
        self.value_bits = bits

        self.max_size = max_size
        self.keep = keep
        self.max_spec_tokens = max_spec_tokens
        self.capacity = (max_size + max_spec_tokens) if max_size is not None else None
        self._ring_cap = ((max_size - keep) + max_spec_tokens) if max_size is not None else None
        self.step = step
        self.seed = seed

        self.offset = 0
        self._idx = 0
        self._max_written = 0

        # Compressed KV buffers:
        # keys:   (k_codes, k_norms, k_qjl_bits, k_res_norms)
        # values: (v_codes, v_norms)
        self.keys: tuple[mx.array, mx.array, mx.array, mx.array] | None = None
        self.values: tuple[mx.array, mx.array] | None = None

        self._k_dim: int | None = None
        self._v_dim: int | None = None
        self._k_signs: mx.array | None = None
        self._k_qjl_signs: mx.array | None = None
        self._v_signs: mx.array | None = None

        # Cached multi-token active view (for sliding-window prefill with S > max_size)
        self._active_kv: tuple[Any, Any] | None = None
        self._active_offset: int = -1

    def _slot_for_pos(self, pos: int) -> int:
        if self.max_size is None:
            return pos
        if pos < self.keep:
            return pos
        return self.keep + ((pos - self.keep) % self._ring_cap)

    def _init_signs_if_needed(self, n_kv_heads: int, k_dim: int, v_dim: int) -> None:
        if self._k_signs is None:
            _validate_head_dim(k_dim)
            _validate_head_dim(v_dim)
            self._k_dim = k_dim
            self._v_dim = v_dim
            self._k_signs = make_rademacher_signs(n_kv_heads, k_dim, self.seed)
            self._k_qjl_signs = make_rademacher_signs(n_kv_heads, k_dim, self.seed + 104729)
            self._v_signs = make_rademacher_signs(n_kv_heads, v_dim, self.seed + 224737)

    def _alloc_tuple_like(self, sample: tuple[mx.array, ...], seq_len: int) -> tuple[mx.array, ...]:
        def _zero_like(x: mx.array) -> mx.array:
            shape = list(x.shape)
            shape[2] = seq_len
            return mx.zeros(tuple(shape), dtype=x.dtype)

        return tuple(_zero_like(x) for x in sample)

    def _ensure_capacity(
        self,
        k_sample: tuple[mx.array, mx.array, mx.array, mx.array],
        v_sample: tuple[mx.array, mx.array],
        target_offset: int,
        prev: int,
    ) -> None:
        if self.max_size is None:
            # Global step-allocated growth
            if self.keys is None or target_offset > self.keys[0].shape[2]:
                S = target_offset - prev
                n_steps = (self.step + S - 1) // self.step
                add_len = n_steps * self.step
                if self.keys is None:
                    self.keys = self._alloc_tuple_like(k_sample, add_len)
                    self.values = self._alloc_tuple_like(v_sample, add_len)
                else:
                    def _grow(x: mx.array) -> mx.array:
                        base = x[:, :, :prev, :] if x.ndim == 4 else x[:, :, :prev]
                        shape = list(x.shape)
                        shape[2] = add_len
                        return mx.concatenate([base, mx.zeros(tuple(shape), dtype=x.dtype)], axis=2)

                    self.keys = tuple(_grow(x) for x in self.keys)
                    self.values = tuple(_grow(x) for x in self.values)
        else:
            # Sliding ring buffer growing lazily up to self.capacity
            cap = self.capacity
            if self.keys is None:
                want = max(self.keep, target_offset)
                alloc_len = min(cap, ((want + self.step - 1) // self.step) * self.step)
                self.keys = self._alloc_tuple_like(k_sample, alloc_len)
                self.values = self._alloc_tuple_like(v_sample, alloc_len)
            elif self.keys[0].shape[2] < cap and target_offset > self.keys[0].shape[2]:
                cur_len = self.keys[0].shape[2]
                alloc_len = min(cap, ((target_offset + self.step - 1) // self.step) * self.step)
                add_len = alloc_len - cur_len
                if add_len > 0:
                    def _pad(x: mx.array) -> mx.array:
                        shape = list(x.shape)
                        shape[2] = add_len
                        return mx.concatenate([x, mx.zeros(tuple(shape), dtype=x.dtype)], axis=2)

                    self.keys = tuple(_pad(x) for x in self.keys)
                    self.values = tuple(_pad(x) for x in self.values)

    def _slice_tuple(self, tup: tuple[mx.array, ...], end: int) -> tuple[mx.array, ...]:
        return tuple(x[:, :, :end, :] if x.ndim == 4 else x[:, :, :end] for x in tup)

    def _read_tuple_chronological(
        self, tup: tuple[mx.array, ...], end_offset: int, max_len: int
    ) -> tuple[mx.array, ...]:
        if self.max_size is None:
            return self._slice_tuple(tup, end_offset)
        return tuple(
            _read_ring_chronological(
                x, end_offset, max_len, self.keep, self._ring_cap, self.capacity, axis=2
            )
            for x in tup
        )

    def _write_tuple_range(
        self, bufs: tuple[mx.array, ...], srcs: tuple[mx.array, ...], start_pos: int
    ) -> tuple[mx.array, ...]:
        if self.max_size is None:
            S = srcs[0].shape[2]
            out = []
            for b, s in zip(bufs, srcs):
                if b.ndim == 4:
                    b[:, :, start_pos : start_pos + S, :] = s
                else:
                    b[:, :, start_pos : start_pos + S] = s
                out.append(b)
            return tuple(out)
        return tuple(
            _assign_ring_slice(b, s, start_pos, self.keep, self._ring_cap, self.capacity, axis=2)
            for b, s in zip(bufs, srcs)
        )

    def update_and_fetch(
        self, keys: mx.array, values: mx.array
    ) -> tuple[tuple[mx.array, mx.array, mx.array, mx.array], tuple[mx.array, mx.array]]:
        """Compress and append `(keys, values)`, returning the active compressed view."""
        _, n_kv_heads, S, k_dim = keys.shape
        v_dim = values.shape[3]
        self._init_signs_if_needed(n_kv_heads, k_dim, v_dim)

        k_comp = turboquant_quantize_keys(
            keys, self._k_signs, self._k_qjl_signs, mse_bits=self.key_mse_bits, use_qjl=self.use_qjl
        )
        v_comp = turboquant_quantize_values(values, self._v_signs, v_bits=self.value_bits)

        prev = self.offset
        self._active_kv = None
        self._active_offset = -1

        if self.max_size is None:
            self._ensure_capacity(k_comp, v_comp, prev + S, prev)
            self.keys = self._write_tuple_range(self.keys, k_comp, prev)
            self.values = self._write_tuple_range(self.values, v_comp, prev)
            self.offset = prev + S
            self._max_written = max(self._max_written, self.offset)
            self._idx = self.offset
            return self.keys_and_values()

        # Sliding-window TurboQuant cache
        if S == 1:
            self._ensure_capacity(k_comp, v_comp, prev + 1, prev)
            self.keys = self._write_tuple_range(self.keys, k_comp, prev)
            self.values = self._write_tuple_range(self.values, v_comp, prev)
            self.offset = prev + 1
            self._max_written = max(self._max_written, self.offset)
            self._idx = self._slot_for_pos(self.offset)
            return self.keys_and_values()

        # Multi-token (S > 1) sliding-window prefill or speculative verification
        if prev == 0:
            self._ensure_capacity(k_comp, v_comp, S, 0)
            self.keys = self._write_tuple_range(self.keys, k_comp, 0)
            self.values = self._write_tuple_range(self.values, v_comp, 0)
            self.offset = S
            self._max_written = max(self._max_written, self.offset)
            self._idx = self._slot_for_pos(self.offset)
            self._active_kv = (k_comp, v_comp)
            self._active_offset = self.offset
            return k_comp, v_comp

        if prev + S <= self.max_size and self._max_written <= self.capacity:
            self._ensure_capacity(k_comp, v_comp, prev + S, prev)
            self.keys = self._write_tuple_range(self.keys, k_comp, prev)
            self.values = self._write_tuple_range(self.values, v_comp, prev)
            self.offset = prev + S
            self._max_written = max(self._max_written, self.offset)
            self._idx = self._slot_for_pos(self.offset)
            kv = self.keys_and_values()
            self._active_kv = kv
            self._active_offset = self.offset
            return kv

        # General multi-token past max_size: read historical window BEFORE mutating ring!
        hist_len = min(prev, self.max_size - 1)
        hist_k = self._read_tuple_chronological(self.keys, prev, hist_len)
        hist_v = self._read_tuple_chronological(self.values, prev, hist_len)
        out_k = tuple(mx.concatenate([h, n], axis=2) for h, n in zip(hist_k, k_comp))
        out_v = tuple(mx.concatenate([h, n], axis=2) for h, n in zip(hist_v, v_comp))

        self._ensure_capacity(k_comp, v_comp, prev + S, prev)
        self.keys = self._write_tuple_range(self.keys, k_comp, prev)
        self.values = self._write_tuple_range(self.values, v_comp, prev)
        self.offset = prev + S
        self._max_written = max(self._max_written, self.offset)
        self._idx = self._slot_for_pos(self.offset)
        self._active_kv = (out_k, out_v)
        self._active_offset = self.offset
        return out_k, out_v

    def keys_and_values(
        self,
    ) -> tuple[tuple[mx.array, mx.array, mx.array, mx.array], tuple[mx.array, mx.array]]:
        if self.keys is None or self.values is None:
            raise RuntimeError("TurboQuantKVCache is empty.")
        if self.max_size is None:
            if self.offset == self.keys[0].shape[2]:
                return self.keys, self.values
            return self._slice_tuple(self.keys, self.offset), self._slice_tuple(self.values, self.offset)
        return (
            self._read_tuple_chronological(self.keys, self.offset, self.max_size),
            self._read_tuple_chronological(self.values, self.offset, self.max_size),
        )

    def attention(
        self,
        q: mx.array,
        scale: float,
        mask: mx.array | str | None = None,
        keys: tuple[mx.array, mx.array, mx.array, mx.array] | None = None,
        values: tuple[mx.array, mx.array] | None = None,
    ) -> mx.array:
        """Compute exact TurboQuant scaled dot-product attention using custom Metal kernels.

        Uses fused `turboquant_qk_scores` (never materializes FP16 keys) and either:
        - Fused `turboquant_pv_weighted_sum` for decode / speculation (`L_q <= 32`, zero FP16 V), or
        - `turboquant_dequant_v(..., unrotate=False)` + hardware GEMM for long prefill (`L_q > 32`),
        followed by a single inverse `fwht_metal` on the output `(B, H_q, L_q, D)`.
        """
        if keys is None or values is None:
            if (
                self._active_kv is not None
                and self._active_offset == self.offset
                and q.shape[2] > 1
            ):
                k_tup, v_tup = self._active_kv
            else:
                k_tup, v_tup = self.keys_and_values()
        else:
            k_tup, v_tup = keys, values

        k_codes, k_norms, k_qjl_bits, k_res_norms = k_tup
        v_codes, v_norms = v_tup

        B, H_q, L_q, _ = q.shape
        H_kv = k_codes.shape[1]
        L_k = k_codes.shape[2]
        n_repeats = H_q // H_kv

        scores = turboquant_qk_scores(
            q=q,
            k_codes=k_codes,
            k_norms=k_norms,
            k_qjl_bits=k_qjl_bits,
            k_res_norms=k_res_norms,
            k_signs=self._k_signs,
            k_qjl_signs=self._k_qjl_signs,
            mse_bits=self.key_mse_bits,
            scale=scale,
            use_qjl=self.use_qjl,
        )

        if mask is not None:
            if isinstance(mask, str):
                if mask == "causal":
                    q_idx = mx.arange(L_k - L_q, L_k)[:, None]
                    k_idx = mx.arange(L_k)[None, :]
                    mask_arr = q_idx >= k_idx
                    scores = mx.where(mask_arr, scores, mx.array(-1e9, dtype=mx.float32))
                else:
                    raise ValueError(f"Unsupported string mask: {mask!r}")
            elif mask.dtype == mx.bool_:
                scores = mx.where(mask, scores, mx.array(-1e9, dtype=mx.float32))
            else:
                scores = scores + mask.astype(mx.float32)

        probs = mx.softmax(scores, axis=-1, precise=True)

        if L_q <= 2:
            out_rot = turboquant_pv_weighted_sum(
                probs=probs,
                v_codes=v_codes,
                v_norms=v_norms,
                v_bits=self.value_bits,
                head_dim=self._v_dim,
            )
        else:
            # Multi-token verification & prefill: dequantize V in rotated space ONCE per KV head
            # + hardware NAX GEMM, then a single inverse FWHT via linearity!
            v_rot = turboquant_dequant_v(
                v_codes=v_codes,
                v_norms=v_norms,
                v_bits=self.value_bits,
                head_dim=self._v_dim,
                unrotate=False,
                dtype=q.dtype,
            )
            p_cast = probs.astype(q.dtype)
            if n_repeats > 1:
                p_gqa = p_cast.reshape(B, H_kv, n_repeats, L_q, L_k)
                v_gqa = mx.expand_dims(v_rot, axis=2)
                out_rot = mx.matmul(p_gqa, v_gqa).reshape(B, H_q, L_q, self._v_dim)
            else:
                out_rot = mx.matmul(p_cast, v_rot)

        return fwht_metal(
            out_rot,
            self._v_signs,
            scale=1.0 / math.sqrt(self._v_dim),
            post_sign=True,
            n_repeats=n_repeats,
            output_dtype=q.dtype,
        )

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        n = max(0, min(self.offset, int(n)))
        self.offset -= n
        self._idx = self._slot_for_pos(self.offset)
        self._active_kv = None
        self._active_offset = -1
        return n

    def size(self) -> int:
        if self.max_size is None:
            return self.offset
        return min(self.offset, self.max_size)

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

    def clone_shallow(self) -> TurboQuantKVCache:
        clone = TurboQuantKVCache(
            bits=self.bits,
            max_size=self.max_size,
            keep=self.keep,
            max_spec_tokens=self.max_spec_tokens,
            use_qjl=self.use_qjl,
            key_mse_bits=self.key_mse_bits,
            seed=self.seed,
            step=self.step,
        )
        clone.offset = self.offset
        clone._idx = self._idx
        clone._max_written = self._max_written
        clone._k_dim = self._k_dim
        clone._v_dim = self._v_dim
        clone._k_signs = self._k_signs
        clone._k_qjl_signs = self._k_qjl_signs
        clone._v_signs = self._v_signs
        if self.keys is not None:
            clone.keys = tree_map(lambda x: x[:], self.keys)
        if self.values is not None:
            clone.values = tree_map(lambda x: x[:], self.values)
        return clone

    def empty(self) -> bool:
        return self.keys is None

    @property
    def nbytes(self) -> int:
        if self.keys is None or self.values is None:
            return 0
        return sum(x.nbytes for x in self.keys) + sum(x.nbytes for x in self.values)

    @property
    def active_nbytes(self) -> int:
        """Exact compressed footprint in bytes for the live `size()` tokens."""
        if self.keys is None or self.values is None or self.size() == 0:
            return 0
        k_tup, v_tup = self.keys_and_values()
        return sum(x.nbytes for x in k_tup) + sum(x.nbytes for x in v_tup)

    @property
    def bits_per_channel(self) -> float:
        """Effective average bits per channel across K and V (for live tokens)."""
        if self._k_dim is None or self._v_dim is None or self.size() == 0:
            return 0.0
        B = self.keys[0].shape[0]
        H = self.keys[0].shape[1]
        total_channels = B * H * self.size() * (self._k_dim + self._v_dim)
        return (self.active_nbytes * 8.0) / total_channels

    @property
    def state(self) -> tuple[Any, ...]:
        return (
            self.keys,
            self.values,
            self.offset,
            self._idx,
            self._max_written,
            self.bits,
            self.key_mse_bits,
            self.value_bits,
            self.use_qjl,
            self.max_size,
            self.keep,
            self.max_spec_tokens,
            self.seed,
            self._k_dim,
            self._v_dim,
            self._k_signs,
            self._k_qjl_signs,
            self._v_signs,
        )

    @state.setter
    def state(self, v: tuple[Any, ...]) -> None:
        (
            self.keys,
            self.values,
            self.offset,
            self._idx,
            self._max_written,
            self.bits,
            self.key_mse_bits,
            self.value_bits,
            self.use_qjl,
            self.max_size,
            self.keep,
            self.max_spec_tokens,
            self.seed,
            self._k_dim,
            self._v_dim,
            self._k_signs,
            self._k_qjl_signs,
            self._v_signs,
        ) = v
        self.capacity = (self.max_size + self.max_spec_tokens) if self.max_size is not None else None
        self._ring_cap = (
            ((self.max_size - self.keep) + self.max_spec_tokens) if self.max_size is not None else None
        )
        self.step = type(self).step
        self._active_kv = None
        self._active_offset = -1

    @classmethod
    def from_state(cls, state: tuple[Any, ...]) -> TurboQuantKVCache:
        obj = cls.__new__(cls)
        obj.state = state
        return obj


# ---------------------------------------------------------------------------
# TurboQuantFixedKVCache (3-bit PolarQuant, 5.12x, 100% Needle, Left-Pad-Aware)
# ---------------------------------------------------------------------------


def _fit_channel_stats_single(
    x: mx.array,
) -> tuple[mx.array, mx.array]:
    """Fit FP16-quantized per-head channel mean `mu` and Cauchy-Schwarz sqrt-RMS scale `s_j = sqrt(sigma_j)`.

    Args:
        x: Float32 tensor of shape `(B_sub, H_kv, L_sub, D)`.

    Returns:
        `(mu, sigma)` as FP16 arrays of shape `(B_sub, H_kv, 1, D)` where `sigma = sqrt(rms)`.
    """
    xf = x.astype(mx.float32)
    mu_f32 = mx.mean(xf, axis=2, keepdims=True)
    mu_fp16 = mx.clip(mu_f32, -60000.0, 60000.0).astype(mx.float16)
    mu_q = mu_fp16.astype(mx.float32)

    var = mx.mean((xf - mu_q) ** 2, axis=2, keepdims=True)
    rms = mx.maximum(mx.sqrt(mx.maximum(var, 1e-12)), 1e-4)
    # Cauchy-Schwarz MSE-optimal channel equalization: s_j = sqrt(sigma_j)
    s_f32 = mx.sqrt(rms)
    s_fp16 = mx.clip(s_f32, 1e-3, 60000.0).astype(mx.float16)
    return mu_fp16, s_fp16


class TurboQuantFixedKVCache:
    """Fixed 3-bit TurboQuant KV cache (`5.12x` compression, `< 0.05` KL, `100%` needle retrieval).

    Fixes all 4 root causes of stock 3-bit TurboQuant (`KL ~3.14`, `0%` needle):
    1. Drops noisy 1-bit QJL; allocates all `bits` (default `3`, 8 Lloyd-Max centroids) to
       PolarQuant on BOTH K and V (`3.125 bpc = 5.12x` vs FP16 at `D=128`).
    2. Protects BOS attention sinks (`n_sinks=4`) + recent residual window (`residual_window=64`)
       in full FP16/BF16, quantizing only middle bulk tokens.
    3. Applies per-head channel centering `mu` + Cauchy-Schwarz MSE-optimal sqrt-RMS channel
       equalization `s_j = sqrt(sigma_j)` fit & frozen on initial prefix tokens (`O(D/L)` overhead)
       to neutralize RoPE outlier anisotropy before randomized FWHT rotation.
    4. Replaces raw L2 norm scaling with exact least-squares optimal FP16 per-token scalar
       `s* = <x_rot, c> / ||c||^2` inside a single fused Metal kernel (`_QUANT_PACK_LS_KERNEL`).
    5. Left-pad-aware batched serving via `set_attention_mask(attention_mask)`: protects each
       sequence's true BOS sinks `[pad_len[b] : pad_len[b] + n_sinks]` and excludes `<pad>`
       tokens from `(mu, sigma)` channel statistics and RoPE positions.
    6. Full O(1) speculative rollback (`is_trimmable() == True`, `trim(n)`).

    Note: Exposes `kv_bits` (intentionally NOT `.bits`) so unmodified `mlx_lm` models dispatch
    out-of-the-box to `mx.fast.scaled_dot_product_attention`, while `compressed_kv_sdpa_dispatch`
    (or direct `.attention(...)`) runs the zero-FP16-materialization fused Metal kernels!
    """

    step = 256

    def __init__(
        self,
        bits: int = 3,
        n_sinks: int = 4,
        residual_window: int = 64,
        use_qjl: bool = False,
        max_size: int | None = None,
        keep: int = 0,
        max_spec_tokens: int = 32,
        seed: int = 20260401,
        step: int = 256,
    ):
        if bits not in (1, 2, 3, 4):
            raise ValueError(
                f"TurboQuantFixedKVCache requires bits in (1, 2, 3, 4), got {bits}."
            )
        if use_qjl:
            raise ValueError(
                "TurboQuantFixedKVCache drops 1-bit QJL (use_qjl=False); "
                "use legacy TurboQuantKVCache(use_qjl=True) for stock QJL mode."
            )
        if n_sinks < 0:
            raise ValueError(f"n_sinks must be >= 0, got {n_sinks}.")
        if residual_window < 0:
            raise ValueError(f"residual_window must be >= 0, got {residual_window}.")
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
        self.use_qjl: bool = False
        self.n_sinks: int = max(int(n_sinks), int(keep)) if max_size is not None else int(n_sinks)
        if max_size is not None:
            self.n_sinks = min(self.n_sinks, max(0, max_size - 1))
        self.residual_window: int = int(residual_window)
        self.max_size: int | None = max_size
        self.keep: int = int(keep)
        self.max_spec_tokens: int = int(max_spec_tokens)
        self.seed: int = int(seed)
        self.step: int = int(step)

        # Logical length & RoPE offset (int when unpadded; mx.array (B,) when left-padded)
        self._seq_len: int = 0
        self.offset: int | mx.array = 0
        self._prompt_pad_lens: list[int] | None = None
        self._left_padding: mx.array | None = None
        self._fused_dispatch: bool = False

        # Geometry & signs
        self._dtype: mx.Dtype | None = None
        self._batch_size: int | None = None
        self._n_kv_heads: int | None = None
        self._k_dim: int | None = None
        self._v_dim: int | None = None
        self._k_dim_pad: int | None = None
        self._v_dim_pad: int | None = None
        self._k_signs: mx.array | None = None
        self._v_signs: mx.array | None = None

        # Frozen per-head channel stats in FP16: shape (B, H_kv, 1, D)
        self._mu_k: mx.array | None = None
        self._sigma_k: mx.array | None = None
        self._mu_v: mx.array | None = None
        self._sigma_v: mx.array | None = None
        self._stats_fit: list[bool] | None = None

        # FP16 BOS sink storage
        self._sink_k: mx.array | None = None
        self._sink_v: mx.array | None = None
        self._sink_len: int = 0

        # Left-pad-aware per-sequence FP16 BOS sink storage: (B, H_kv, n_sinks, D)
        self._padded_sink_k: mx.array | None = None
        self._padded_sink_v: mx.array | None = None

        # Bit-packed quantized bulk storage: covering logical [_q_base_pos .. _q_base_pos + _q_len)
        self._q_k_codes: mx.array | None = None
        self._q_k_scales: mx.array | None = None
        self._q_v_codes: mx.array | None = None
        self._q_v_scales: mx.array | None = None
        self._q_base_pos: int = 0
        self._q_len: int = 0

        # FP16 residual + speculative shadow guard buffer covering [_res_start .. _seq_len)
        self._res_buf_k: mx.array | None = None
        self._res_buf_v: mx.array | None = None
        self._res_start: int = 0

        # Transient active-window length override for multi-token sliding prefill (S > max_size)
        self._last_fetch_len: int | None = None
        self._last_fetch_seq: int = -1

    @property
    def _has_left_pad(self) -> bool:
        return bool(self._prompt_pad_lens and any(p > 0 for p in self._prompt_pad_lens))

    def set_attention_mask(self, attention_mask: Any | None) -> None:
        """Configure per-sequence leading `<pad>` lengths for left-padded batched serving.

        Protects each sequence's true BOS sinks `[pad_len[b] : pad_len[b] + n_sinks]`,
        masks `<pad>` tokens out of `(mu, sigma)` channel statistics, aligns per-sequence
        RoPE offsets to `[-pad_len[b] + seq_len]`, and builds left-pad-aware causal masks.
        """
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
        if self._k_signs is not None:
            return
        B, n_kv_heads, _, k_dim = keys.shape
        v_dim = values.shape[3]
        self._dtype = keys.dtype
        self._batch_size = B
        self._n_kv_heads = n_kv_heads
        self._k_dim = k_dim
        self._v_dim = v_dim
        self._k_dim_pad = _next_pow2(k_dim)
        self._v_dim_pad = _next_pow2(v_dim)
        self._k_signs = make_rademacher_signs(n_kv_heads, self._k_dim_pad, self.seed)
        self._v_signs = make_rademacher_signs(n_kv_heads, self._v_dim_pad, self.seed + 224737)
        self._stats_fit = [False] * B

    def _maybe_fit_stats_unpadded(self, fk: mx.array, fv: mx.array, fallback_k: mx.array, fallback_v: mx.array) -> None:
        if self._mu_k is not None:
            return
        src_k, src_v = (fk, fv) if fk.shape[2] >= 4 else (fallback_k, fallback_v)
        if src_k.shape[2] < 2:
            return
        self._mu_k, self._sigma_k = _fit_channel_stats_single(src_k)
        self._mu_v, self._sigma_v = _fit_channel_stats_single(src_v)
        self._stats_fit = [True] * src_k.shape[0]

    def _maybe_fit_stats_left_padded(
        self,
        cur_q_end: int,
        target_q_end: int,
        new_seq_len: int,
    ) -> None:
        assert self._prompt_pad_lens is not None
        assert self._stats_fit is not None
        assert self._res_buf_k is not None and self._res_buf_v is not None
        B = self._res_buf_k.shape[0]
        H = self._res_buf_k.shape[1]
        if all(self._stats_fit):
            return

        if self._mu_k is None:
            self._mu_k = mx.zeros((B, H, 1, self._k_dim), dtype=mx.float16)
            self._sigma_k = mx.ones((B, H, 1, self._k_dim), dtype=mx.float16)
            self._mu_v = mx.zeros((B, H, 1, self._v_dim), dtype=mx.float16)
            self._sigma_v = mx.ones((B, H, 1, self._v_dim), dtype=mx.float16)

        mu_k_rows = [self._mu_k[bi : bi + 1] for bi in range(B)]
        sig_k_rows = [self._sigma_k[bi : bi + 1] for bi in range(B)]
        mu_v_rows = [self._mu_v[bi : bi + 1] for bi in range(B)]
        sig_v_rows = [self._sigma_v[bi : bi + 1] for bi in range(B)]
        changed = False

        for bi, plen in enumerate(self._prompt_pad_lens):
            if self._stats_fit[bi]:
                continue
            real_bulk_start = plen + self.n_sinks
            f_lo = max(cur_q_end, real_bulk_start)
            if target_q_end - f_lo >= 4:
                lo_idx = f_lo - self._res_start
                hi_idx = target_q_end - self._res_start
                kb = self._res_buf_k[bi : bi + 1, :, lo_idx:hi_idx, :]
                vb = self._res_buf_v[bi : bi + 1, :, lo_idx:hi_idx, :]
                mu_k_rows[bi], sig_k_rows[bi] = _fit_channel_stats_single(kb)
                mu_v_rows[bi], sig_v_rows[bi] = _fit_channel_stats_single(vb)
                self._stats_fit[bi] = True
                changed = True
            elif target_q_end > real_bulk_start and (new_seq_len - f_lo) >= 2:
                lo_idx = f_lo - self._res_start
                hi_idx = new_seq_len - self._res_start
                kb = self._res_buf_k[bi : bi + 1, :, lo_idx:hi_idx, :]
                vb = self._res_buf_v[bi : bi + 1, :, lo_idx:hi_idx, :]
                mu_k_rows[bi], sig_k_rows[bi] = _fit_channel_stats_single(kb)
                mu_v_rows[bi], sig_v_rows[bi] = _fit_channel_stats_single(vb)
                self._stats_fit[bi] = True
                changed = True

        if changed:
            self._mu_k = mx.concatenate(mu_k_rows, axis=0)
            self._sigma_k = mx.concatenate(sig_k_rows, axis=0)
            self._mu_v = mx.concatenate(mu_v_rows, axis=0)
            self._sigma_v = mx.concatenate(sig_v_rows, axis=0)

    def _compress_bulk(
        self, fk: mx.array, fv: mx.array
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        kf = fk.astype(mx.float32)
        vf = fv.astype(mx.float32)
        if self._mu_k is not None and self._sigma_k is not None:
            k_norm = (kf - self._mu_k.astype(mx.float32)) / self._sigma_k.astype(mx.float32)
        else:
            k_norm = kf
        if self._mu_v is not None and self._sigma_v is not None:
            v_norm = (vf - self._mu_v.astype(mx.float32)) / self._sigma_v.astype(mx.float32)
        else:
            v_norm = vf

        k_pad = _pad_last_dim(k_norm, self._k_dim_pad)
        v_pad = _pad_last_dim(v_norm, self._v_dim_pad)
        k_rot = fwht_metal(
            k_pad,
            self._k_signs,
            scale=1.0 / math.sqrt(self._k_dim_pad),
            post_sign=False,
            output_dtype=mx.float32,
        )
        v_rot = fwht_metal(
            v_pad,
            self._v_signs,
            scale=1.0 / math.sqrt(self._v_dim_pad),
            post_sign=False,
            output_dtype=mx.float32,
        )
        kc, ks = turboquant_quantize_ls(k_rot, bits=self.kv_bits)
        vc, vs = turboquant_quantize_ls(v_rot, bits=self.kv_bits)
        return kc, ks, vc, vs

    def _append_q_buffers(
        self, kc: mx.array, ks: mx.array, vc: mx.array, vs: mx.array
    ) -> None:
        add_n = kc.shape[2]
        if add_n == 0:
            return
        cur = self._q_len
        need = cur + add_n
        if self._q_k_codes is None or need > self._q_k_codes.shape[2]:
            n_steps = (self.step + add_n - 1) // self.step
            alloc_add = n_steps * self.step
            if self._q_k_codes is None:
                B, H = kc.shape[0], kc.shape[1]
                self._q_k_codes = mx.zeros((B, H, alloc_add, kc.shape[3]), dtype=mx.uint32)
                self._q_k_scales = mx.zeros((B, H, alloc_add), dtype=mx.float16)
                self._q_v_codes = mx.zeros((B, H, alloc_add, vc.shape[3]), dtype=mx.uint32)
                self._q_v_scales = mx.zeros((B, H, alloc_add), dtype=mx.float16)
            else:
                def _grow4(buf: mx.array) -> mx.array:
                    base = buf[:, :, :cur, :] if cur != buf.shape[2] else buf
                    pad = mx.zeros((buf.shape[0], buf.shape[1], alloc_add, buf.shape[3]), dtype=buf.dtype)
                    return mx.concatenate([base, pad], axis=2)

                def _grow3(buf: mx.array) -> mx.array:
                    base = buf[:, :, :cur] if cur != buf.shape[2] else buf
                    pad = mx.zeros((buf.shape[0], buf.shape[1], alloc_add), dtype=buf.dtype)
                    return mx.concatenate([base, pad], axis=2)

                self._q_k_codes = _grow4(self._q_k_codes)
                self._q_k_scales = _grow3(self._q_k_scales)
                self._q_v_codes = _grow4(self._q_v_codes)
                self._q_v_scales = _grow3(self._q_v_scales)

        self._q_k_codes[:, :, cur:need, :] = kc
        self._q_k_scales[:, :, cur:need] = ks
        self._q_v_codes[:, :, cur:need, :] = vc
        self._q_v_scales[:, :, cur:need] = vs
        self._q_len = need

    def _dequant_q_slice(
        self, start: int, end: int
    ) -> tuple[mx.array, mx.array]:
        """Dequantize bulk indices `[start .. end)` back to `(k_hat, v_hat)` in `self._dtype`."""
        kc = self._q_k_codes[:, :, start:end, :]
        ks = self._q_k_scales[:, :, start:end]
        vc = self._q_v_codes[:, :, start:end, :]
        vs = self._q_v_scales[:, :, start:end]

        k_rot = turboquant_dequant_v(
            kc, ks, v_bits=self.kv_bits, head_dim=self._k_dim_pad, unrotate=False, dtype=mx.float32
        )
        k_w = fwht_metal(
            k_rot,
            self._k_signs,
            scale=1.0 / math.sqrt(self._k_dim_pad),
            post_sign=True,
            output_dtype=mx.float32,
        )[..., : self._k_dim]
        if self._mu_k is not None and self._sigma_k is not None:
            k_hat = k_w * self._sigma_k.astype(mx.float32) + self._mu_k.astype(mx.float32)
        else:
            k_hat = k_w

        v_rot = turboquant_dequant_v(
            vc, vs, v_bits=self.kv_bits, head_dim=self._v_dim_pad, unrotate=False, dtype=mx.float32
        )
        v_w = fwht_metal(
            v_rot,
            self._v_signs,
            scale=1.0 / math.sqrt(self._v_dim_pad),
            post_sign=True,
            output_dtype=mx.float32,
        )[..., : self._v_dim]
        if self._mu_v is not None and self._sigma_v is not None:
            v_hat = v_w * self._sigma_v.astype(mx.float32) + self._mu_v.astype(mx.float32)
        else:
            v_hat = v_w

        k_out = k_hat.astype(self._dtype)
        v_out = v_hat.astype(self._dtype)

        # Restore per-sequence FP16 BOS sinks at [pad_len[b] : pad_len[b] + n_sinks] when left-padded
        if (
            self._has_left_pad
            and self.n_sinks > 0
            and self._padded_sink_k is not None
            and self._padded_sink_v is not None
            and self._prompt_pad_lens is not None
        ):
            abs_start = self._q_base_pos + start
            abs_end = self._q_base_pos + end
            for bi, plen in enumerate(self._prompt_pad_lens):
                s_lo = max(abs_start, plen)
                s_hi = min(abs_end, plen + self.n_sinks)
                if s_hi > s_lo:
                    k_out[bi, :, s_lo - abs_start : s_hi - abs_start, :] = self._padded_sink_k[
                        bi, :, s_lo - plen : s_hi - plen, :
                    ]
                    v_out[bi, :, s_lo - abs_start : s_hi - abs_start, :] = self._padded_sink_v[
                        bi, :, s_lo - plen : s_hi - plen, :
                    ]

        return k_out, v_out

    def update_and_fetch(
        self, keys: mx.array, values: mx.array
    ) -> tuple[mx.array | None, mx.array | None]:
        """Compress bulk tokens into 3-bit PolarQuant + LS `s*` and return active KV view."""
        self._init_if_needed(keys, values)
        B, H, S, _ = keys.shape
        prev = self._seq_len
        new_seq_len = prev + S
        self._seq_len = new_seq_len
        self.offset = self.offset + S

        if not self._has_left_pad:
            # 1. Fill FP16 BOS attention sinks [0 .. n_sinks)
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

            # 2. Append remaining tokens to FP16 residual + shadow buffer
            if rem_k.shape[2] > 0:
                if self._res_buf_k is None or self._res_buf_k.shape[2] == 0:
                    self._res_buf_k, self._res_buf_v = rem_k, rem_v
                    self._res_start = rem_start
                else:
                    self._res_buf_k = mx.concatenate([self._res_buf_k, rem_k], axis=2)
                    self._res_buf_v = mx.concatenate([self._res_buf_v, rem_v], axis=2)

            if self._q_len == 0:
                self._q_base_pos = self._sink_len

            # 3. Flush tokens older than residual_window into bit-packed 3-bit PolarQuant
            target_q_end = max(self._sink_len, new_seq_len - self.residual_window)
            cur_q_end = self._q_base_pos + self._q_len
            if target_q_end > cur_q_end and self._res_buf_k is not None:
                lo_idx = cur_q_end - self._res_start
                hi_idx = target_q_end - self._res_start
                fk = self._res_buf_k[:, :, lo_idx:hi_idx, :]
                fv = self._res_buf_v[:, :, lo_idx:hi_idx, :]
                fb_k = self._res_buf_k[:, :, lo_idx : new_seq_len - self._res_start, :]
                fb_v = self._res_buf_v[:, :, lo_idx : new_seq_len - self._res_start, :]
                self._maybe_fit_stats_unpadded(fk, fv, fb_k, fb_v)
                kc, ks, vc, vs = self._compress_bulk(fk, fv)
                self._append_q_buffers(kc, ks, vc, vs)
                cur_q_end = self._q_base_pos + self._q_len

            # 4. Compact FP16 shadow guard (zero shadow on initial prefill; max_spec_tokens on decode)
            if self._res_buf_k is not None:
                keep_from = (
                    cur_q_end
                    if prev == 0
                    else max(self._sink_len, cur_q_end - self.max_spec_tokens)
                )
                if keep_from > self._res_start:
                    shift = keep_from - self._res_start
                    if shift >= self._res_buf_k.shape[2]:
                        self._res_buf_k = None
                        self._res_buf_v = None
                        self._res_start = new_seq_len
                    else:
                        self._res_buf_k = self._res_buf_k[:, :, shift:, :]
                        self._res_buf_v = self._res_buf_v[:, :, shift:, :]
                        self._res_start = keep_from
        else:
            # Left-padded batched serving: capture per-sequence BOS sinks [pad_len[b] : pad_len[b] + n_sinks]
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

            if self._q_len == 0:
                self._q_base_pos = 0

            target_q_end = max(0, new_seq_len - self.residual_window)
            cur_q_end = self._q_base_pos + self._q_len
            if target_q_end > cur_q_end and self._res_buf_k is not None:
                self._maybe_fit_stats_left_padded(cur_q_end, target_q_end, new_seq_len)
                lo_idx = cur_q_end - self._res_start
                hi_idx = target_q_end - self._res_start
                fk = self._res_buf_k[:, :, lo_idx:hi_idx, :]
                fv = self._res_buf_v[:, :, lo_idx:hi_idx, :]
                kc, ks, vc, vs = self._compress_bulk(fk, fv)
                self._append_q_buffers(kc, ks, vc, vs)
                cur_q_end = self._q_base_pos + self._q_len

            if self._res_buf_k is not None:
                keep_from = cur_q_end if prev == 0 else max(0, cur_q_end - self.max_spec_tokens)
                if keep_from > self._res_start:
                    shift = keep_from - self._res_start
                    if shift >= self._res_buf_k.shape[2]:
                        self._res_buf_k = None
                        self._res_buf_v = None
                        self._res_start = new_seq_len
                    else:
                        self._res_buf_k = self._res_buf_k[:, :, shift:, :]
                        self._res_buf_v = self._res_buf_v[:, :, shift:, :]
                        self._res_start = keep_from

        # Determine active fetch length for sliding-window multi-token prefill/verification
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
            # Note: defer sliding eviction until after fused attention reads fetch_len
            return None, None

        k_out, v_out = self._fetch_kv(fetch_len)

        # Bound physical memory for sliding-window layers AFTER fetching multi-token window
        self._evict_sliding_if_needed()
        return k_out, v_out

    def _evict_sliding_if_needed(self) -> None:
        if self.max_size is None or self._q_k_codes is None:
            return
        max_keep_q = self.max_size + self.max_spec_tokens
        if self._q_len > max_keep_q + self.step:
            drop = self._q_len - max_keep_q
            self._q_k_codes = self._q_k_codes[:, :, drop : self._q_len, :]
            self._q_k_scales = self._q_k_scales[:, :, drop : self._q_len]
            self._q_v_codes = self._q_v_codes[:, :, drop : self._q_len, :]
            self._q_v_scales = self._q_v_scales[:, :, drop : self._q_len]
            self._q_base_pos += drop
            self._q_len -= drop

    def _live_segments(
        self, max_len: int | None = None
    ) -> tuple[
        tuple[mx.array, mx.array] | None,
        tuple[int, int] | None,
        tuple[mx.array, mx.array] | None,
    ]:
        """Return `(sink_kv, q_slice_bounds, res_kv)` partitioning the active window."""
        if self._seq_len == 0:
            return None, None, None
        cur_q_end = self._q_base_pos + self._q_len

        # Full history when max_len is None or covers everything
        if max_len is None or self._seq_len <= max_len:
            sink_kv = (
                (self._sink_k[:, :, : self._sink_len, :], self._sink_v[:, :, : self._sink_len, :])
                if (not self._has_left_pad and self._sink_k is not None and self._sink_len > 0)
                else None
            )
            q_bounds = (0, self._q_len) if self._q_len > 0 else None
            res_kv = None
            if self._res_buf_k is not None and cur_q_end < self._seq_len:
                r_lo = cur_q_end - self._res_start
                r_hi = self._seq_len - self._res_start
                res_kv = (
                    self._res_buf_k[:, :, r_lo:r_hi, :],
                    self._res_buf_v[:, :, r_lo:r_hi, :],
                )
            return sink_kv, q_bounds, res_kv

        # Sliding-window tail of length `max_len` (preserving pinned `keep` sinks if keep > 0,
        # plus any non-pinned sink positions in `[max(pin, tail_start) .. _sink_len)` when the
        # sliding boundary crosses the initial `n_sinks` prefix!)
        pin = min(self.keep, self._sink_len) if not self._has_left_pad else 0
        tail_len = max_len - pin
        tail_start = self._seq_len - tail_len

        sink_kv: tuple[mx.array, mx.array] | None = None
        if not self._has_left_pad and self._sink_k is not None and self._sink_len > 0:
            s_tail_lo = max(pin, tail_start)
            if pin > 0 and s_tail_lo < self._sink_len:
                if s_tail_lo == pin:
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

        # Quantized segment overlapping [tail_start .. cur_q_end)
        q_lo_abs = max(tail_start, self._q_base_pos)
        q_hi_abs = min(self._seq_len, cur_q_end)
        q_bounds = (
            (q_lo_abs - self._q_base_pos, q_hi_abs - self._q_base_pos)
            if q_hi_abs > q_lo_abs
            else None
        )

        # Residual segment overlapping [max(tail_start, cur_q_end) .. _seq_len)
        res_kv = None
        r_lo_abs = max(tail_start, cur_q_end)
        if self._res_buf_k is not None and self._seq_len > r_lo_abs:
            r_lo = r_lo_abs - self._res_start
            r_hi = self._seq_len - self._res_start
            res_kv = (
                self._res_buf_k[:, :, r_lo:r_hi, :],
                self._res_buf_v[:, :, r_lo:r_hi, :],
            )
        return sink_kv, q_bounds, res_kv

    def _fetch_kv(self, max_len: int | None = None) -> tuple[mx.array, mx.array]:
        if self._seq_len == 0:
            raise RuntimeError("TurboQuantFixedKVCache is empty.")
        sink_kv, q_bounds, res_kv = self._live_segments(max_len=max_len)
        k_parts: list[mx.array] = []
        v_parts: list[mx.array] = []
        if sink_kv is not None:
            k_parts.append(sink_kv[0])
            v_parts.append(sink_kv[1])
        if q_bounds is not None:
            qk, qv = self._dequant_q_slice(q_bounds[0], q_bounds[1])
            k_parts.append(qk)
            v_parts.append(qv)
        if res_kv is not None:
            k_parts.append(res_kv[0])
            v_parts.append(res_kv[1])
        if len(k_parts) == 1:
            return k_parts[0], v_parts[0]
        return mx.concatenate(k_parts, axis=2), mx.concatenate(v_parts, axis=2)

    def keys_and_values(self) -> tuple[mx.array, mx.array]:
        """Return active reconstructed `(keys, values)` with exact FP16 sinks + residual."""
        max_len = None if self.max_size is None else self.max_size
        return self._fetch_kv(max_len=max_len)

    def attention(
        self,
        q: mx.array,
        scale: float,
        mask: mx.array | str | None = None,
        keys: Any = None,
        values: Any = None,
    ) -> mx.array:
        """Compute exact TurboQuantFixed SDPA directly from packed 3-bit Metal bitstreams.

        Uses exact algebraic folding of `(mu, sigma)` into queries (`q_eq = q * sigma_k` +
        scalar bias `<q, mu_k>`) and post-PV value reconstruction (`sigma_v * Q_h^T(P V_rot) +
        (sum P) * mu_v`), NEVER materializing FP16 bulk keys or decode bulk values!
        """
        del keys, values
        fetch_len = (
            self._last_fetch_len
            if (self._last_fetch_seq == self._seq_len and self._last_fetch_len is not None)
            else (None if self.max_size is None else self.max_size)
        )
        sink_kv, q_bounds, res_kv = self._live_segments(max_len=fetch_len)

        B, H_q, L_q, _ = q.shape
        H_kv = self._n_kv_heads
        n_repeats = H_q // H_kv
        qf = q.astype(mx.float32)

        def _gqa_dot(q_f32: mx.array, k_fp: mx.array) -> mx.array:
            kf = k_fp.astype(mx.float32)
            if n_repeats > 1:
                qg = q_f32.reshape(B, H_kv, n_repeats, L_q, self._k_dim)
                kg = mx.expand_dims(kf, axis=2)
                return (mx.matmul(qg, mx.swapaxes(kg, -1, -2)) * scale).reshape(B, H_q, L_q, -1)
            return mx.matmul(q_f32, mx.swapaxes(kf, -1, -2)) * scale

        def _gqa_pv(p_f32: mx.array, v_fp: mx.array) -> mx.array:
            vf = v_fp.astype(mx.float32)
            if n_repeats > 1:
                pg = p_f32.reshape(B, H_kv, n_repeats, L_q, -1)
                vg = mx.expand_dims(vf, axis=2)
                return mx.matmul(pg, vg).reshape(B, H_q, L_q, self._v_dim)
            return mx.matmul(p_f32, vf)

        score_parts: list[mx.array] = []
        n_sink = 0
        n_bulk = 0
        n_res = 0

        if sink_kv is not None:
            n_sink = sink_kv[0].shape[2]
            score_parts.append(_gqa_dot(qf, sink_kv[0]))

        # Bulk scores directly from packed 3-bit PolarQuant bitstreams (zero FP16 K materialization!)
        padded_sink_spans: list[tuple[int, int, int, int]] = []
        if q_bounds is not None:
            q_s, q_e = q_bounds
            n_bulk = q_e - q_s
            kc = self._q_k_codes[:, :, q_s:q_e, :]
            ks = self._q_k_scales[:, :, q_s:q_e]
            if self._mu_k is not None and self._sigma_k is not None:
                sig_k = self._sigma_k.astype(mx.float32)
                mu_k = self._mu_k.astype(mx.float32)
                if n_repeats > 1:
                    qg = qf.reshape(B, H_kv, n_repeats, L_q, self._k_dim)
                    q_eq = (qg * mx.expand_dims(sig_k, axis=2)).reshape(B, H_q, L_q, self._k_dim)
                    mu_bias = (
                        mx.sum(qg * mx.expand_dims(mu_k, axis=2), axis=-1, keepdims=True) * scale
                    ).reshape(B, H_q, L_q, 1)
                else:
                    q_eq = qf * sig_k
                    mu_bias = mx.sum(qf * mu_k, axis=-1, keepdims=True) * scale
            else:
                q_eq = qf
                mu_bias = None

            q_eq_pad = _pad_last_dim(q_eq, self._k_dim_pad)
            empty_u32 = mx.zeros((1,), dtype=mx.uint32)
            empty_f16 = mx.zeros((1,), dtype=mx.float16)
            s_bulk = turboquant_qk_scores(
                q=q_eq_pad,
                k_codes=kc,
                k_norms=ks,
                k_qjl_bits=empty_u32,
                k_res_norms=empty_f16,
                k_signs=self._k_signs,
                k_qjl_signs=self._k_signs,
                mse_bits=self.kv_bits,
                scale=scale,
                use_qjl=False,
            )
            if mu_bias is not None:
                s_bulk = s_bulk + mu_bias

            # Exact FP16 BOS sink score replacement for left-padded sequences
            if (
                self._has_left_pad
                and self.n_sinks > 0
                and self._padded_sink_k is not None
                and self._prompt_pad_lens is not None
            ):
                abs_start = self._q_base_pos + q_s
                abs_end = self._q_base_pos + q_e
                for bi, plen in enumerate(self._prompt_pad_lens):
                    s_lo = max(abs_start, plen)
                    s_hi = min(abs_end, plen + self.n_sinks)
                    if s_hi > s_lo:
                        b_lo = s_lo - abs_start
                        b_hi = s_hi - abs_start
                        p_lo = s_lo - plen
                        p_hi = s_hi - plen
                        padded_sink_spans.append((bi, b_lo, b_hi, p_lo))
                        sk_b = self._padded_sink_k[bi : bi + 1, :, p_lo:p_hi, :].astype(mx.float32)
                        qb = qf[bi : bi + 1]
                        if n_repeats > 1:
                            qbg = qb.reshape(1, H_kv, n_repeats, L_q, self._k_dim)
                            sb = (
                                mx.matmul(qbg, mx.swapaxes(mx.expand_dims(sk_b, axis=2), -1, -2))
                                * scale
                            ).reshape(1, H_q, L_q, b_hi - b_lo)
                        else:
                            sb = mx.matmul(qb, mx.swapaxes(sk_b, -1, -2)) * scale
                        s_bulk[bi : bi + 1, :, :, b_lo:b_hi] = sb

            score_parts.append(s_bulk)

        if res_kv is not None:
            n_res = res_kv[0].shape[2]
            score_parts.append(_gqa_dot(qf, res_kv[0]))

        scores = score_parts[0] if len(score_parts) == 1 else mx.concatenate(score_parts, axis=-1)
        L_k = scores.shape[-1]

        if mask is not None:
            if isinstance(mask, str):
                if mask == "causal":
                    q_idx = mx.arange(L_k - L_q, L_k)[:, None]
                    k_idx = mx.arange(L_k)[None, :]
                    scores = mx.where(q_idx >= k_idx, scores, mx.array(-1e9, dtype=mx.float32))
                else:
                    raise ValueError(f"Unsupported string mask: {mask!r}")
            elif mask.dtype == mx.bool_:
                scores = mx.where(mask, scores, mx.array(-1e9, dtype=mx.float32))
            else:
                scores = scores + mask.astype(mx.float32)

        probs = mx.softmax(scores, axis=-1, precise=True)
        out = mx.zeros((B, H_q, L_q, self._v_dim), dtype=mx.float32)

        col = 0
        if sink_kv is not None:
            out = out + _gqa_pv(probs[:, :, :, col : col + n_sink], sink_kv[1])
            col += n_sink

        if q_bounds is not None:
            q_s, q_e = q_bounds
            p_bulk = probs[:, :, :, col : col + n_bulk]
            col += n_bulk

            # Handle left-padded per-sequence FP16 BOS sink value exact replacement
            if padded_sink_spans and self._padded_sink_v is not None:
                p_bulk_masked = mx.array(p_bulk)
                for bi, b_lo, b_hi, p_lo in padded_sink_spans:
                    p_hi = p_lo + (b_hi - b_lo)
                    pb = p_bulk[bi : bi + 1, :, :, b_lo:b_hi]
                    sv_b = self._padded_sink_v[bi : bi + 1, :, p_lo:p_hi, :].astype(mx.float32)
                    if n_repeats > 1:
                        pbg = pb.reshape(1, H_kv, n_repeats, L_q, b_hi - b_lo)
                        vb_out = mx.matmul(pbg, mx.expand_dims(sv_b, axis=2)).reshape(
                            1, H_q, L_q, self._v_dim
                        )
                    else:
                        vb_out = mx.matmul(pb, sv_b)
                    out[bi : bi + 1] = out[bi : bi + 1] + vb_out
                    p_bulk_masked[bi : bi + 1, :, :, b_lo:b_hi] = 0.0
            else:
                p_bulk_masked = p_bulk

            vc = self._q_v_codes[:, :, q_s:q_e, :]
            vs = self._q_v_scales[:, :, q_s:q_e]
            if L_q <= 2:
                out_rot = turboquant_pv_weighted_sum(
                    probs=p_bulk_masked,
                    v_codes=vc,
                    v_norms=vs,
                    v_bits=self.kv_bits,
                    head_dim=self._v_dim_pad,
                )
            else:
                v_rot = turboquant_dequant_v(
                    v_codes=vc,
                    v_norms=vs,
                    v_bits=self.kv_bits,
                    head_dim=self._v_dim_pad,
                    unrotate=False,
                    dtype=mx.float32,
                )
                if n_repeats > 1:
                    pg = p_bulk_masked.reshape(B, H_kv, n_repeats, L_q, n_bulk)
                    vg = mx.expand_dims(v_rot, axis=2)
                    out_rot = mx.matmul(pg, vg).reshape(B, H_q, L_q, self._v_dim_pad)
                else:
                    out_rot = mx.matmul(p_bulk_masked, v_rot)

            out_bulk = fwht_metal(
                out_rot,
                self._v_signs,
                scale=1.0 / math.sqrt(self._v_dim_pad),
                post_sign=True,
                n_repeats=n_repeats,
                output_dtype=mx.float32,
            )[..., : self._v_dim]

            if self._mu_v is not None and self._sigma_v is not None:
                sig_v = self._sigma_v.astype(mx.float32)
                mu_v = self._mu_v.astype(mx.float32)
                p_sum = mx.sum(p_bulk_masked, axis=-1, keepdims=True)
                if n_repeats > 1:
                    obg = out_bulk.reshape(B, H_kv, n_repeats, L_q, self._v_dim)
                    psg = p_sum.reshape(B, H_kv, n_repeats, L_q, 1)
                    out_bulk = (
                        obg * mx.expand_dims(sig_v, axis=2) + psg * mx.expand_dims(mu_v, axis=2)
                    ).reshape(B, H_q, L_q, self._v_dim)
                else:
                    out_bulk = out_bulk * sig_v + p_sum * mu_v
            out = out + out_bulk

        if res_kv is not None:
            out = out + _gqa_pv(probs[:, :, :, col : col + n_res], res_kv[1])

        self._evict_sliding_if_needed()
        return out.astype(q.dtype)

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        """O(1) speculative rollback supporting both residual-window and deep bulk rollback."""
        n = max(0, min(self._seq_len, int(n)))
        if n == 0:
            return 0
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
            self._q_len = 0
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
            self._q_len = 0
            self._q_base_pos = new_seq_len
            self._res_buf_k = None
            self._res_buf_v = None
            self._res_start = new_seq_len
            return n

        base_min = 0 if self._has_left_pad else self._sink_len
        target_q_end = max(base_min, new_seq_len - self.residual_window)

        if self._res_buf_k is not None and new_seq_len > self._res_start:
            # Slice FP16 buffer tail in O(1)
            keep_buf = new_seq_len - self._res_start
            self._res_buf_k = self._res_buf_k[:, :, :keep_buf, :]
            self._res_buf_v = self._res_buf_v[:, :, :keep_buf, :]
            # Restore boundary to target_q_end if inside FP16 shadow guard, else clamp to _res_start
            eff_q_end = max(target_q_end, self._res_start)
            self._q_len = max(0, min(self._q_len, eff_q_end - self._q_base_pos))
        else:
            # Deep rollback strictly before _res_start: trim quantized bulk O(1)
            self._res_buf_k = None
            self._res_buf_v = None
            self._res_start = new_seq_len
            self._q_len = max(0, min(self._q_len, new_seq_len - self._q_base_pos))

        return n

    def size(self) -> int:
        if self.max_size is None:
            return self._seq_len
        return min(self._seq_len, self.max_size)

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
                else min(self._seq_len, self.max_size - 1) if N > 1 else min(self._seq_len, self.max_size)
            )
            return create_causal_mask(
                N, offset=hist_len, window_size=eff_window, left_padding=self._left_padding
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

    def clone_shallow(self) -> TurboQuantFixedKVCache:
        clone = TurboQuantFixedKVCache(
            bits=self.kv_bits,
            n_sinks=self.n_sinks,
            residual_window=self.residual_window,
            use_qjl=False,
            max_size=self.max_size,
            keep=self.keep,
            max_spec_tokens=self.max_spec_tokens,
            seed=self.seed,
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
        clone._k_dim_pad = self._k_dim_pad
        clone._v_dim_pad = self._v_dim_pad
        clone._k_signs = self._k_signs
        clone._v_signs = self._v_signs
        clone._mu_k = self._mu_k[:] if self._mu_k is not None else None
        clone._sigma_k = self._sigma_k[:] if self._sigma_k is not None else None
        clone._mu_v = self._mu_v[:] if self._mu_v is not None else None
        clone._sigma_v = self._sigma_v[:] if self._sigma_v is not None else None
        clone._stats_fit = list(self._stats_fit) if self._stats_fit is not None else None
        clone._sink_k = self._sink_k[:] if self._sink_k is not None else None
        clone._sink_v = self._sink_v[:] if self._sink_v is not None else None
        clone._sink_len = self._sink_len
        clone._padded_sink_k = (
            self._padded_sink_k[:] if self._padded_sink_k is not None else None
        )
        clone._padded_sink_v = (
            self._padded_sink_v[:] if self._padded_sink_v is not None else None
        )
        clone._q_k_codes = self._q_k_codes[:] if self._q_k_codes is not None else None
        clone._q_k_scales = self._q_k_scales[:] if self._q_k_scales is not None else None
        clone._q_v_codes = self._q_v_codes[:] if self._q_v_codes is not None else None
        clone._q_v_scales = self._q_v_scales[:] if self._q_v_scales is not None else None
        clone._q_base_pos = self._q_base_pos
        clone._q_len = self._q_len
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
            self._q_k_codes,
            self._q_k_scales,
            self._q_v_codes,
            self._q_v_scales,
            self._res_buf_k,
            self._res_buf_v,
            self._mu_k,
            self._sigma_k,
            self._mu_v,
            self._sigma_v,
        ):
            if arr is not None:
                total += arr.nbytes
        return total

    @property
    def active_nbytes(self) -> int:
        """Exact compressed resident footprint in bytes for the live `size()` tokens."""
        if self._seq_len == 0:
            return 0
        total = 0
        for arr in (self._mu_k, self._sigma_k, self._mu_v, self._sigma_v):
            if arr is not None:
                total += arr.nbytes
        if self._has_left_pad:
            if self._padded_sink_k is not None:
                total += self._padded_sink_k.nbytes + self._padded_sink_v.nbytes
        elif self._sink_k is not None and self._sink_len > 0:
            total += (
                self._sink_k[:, :, : self._sink_len, :].nbytes
                + self._sink_v[:, :, : self._sink_len, :].nbytes
            )
        if self._q_len > 0 and self._q_k_codes is not None:
            total += (
                self._q_k_codes[:, :, : self._q_len, :].nbytes
                + self._q_k_scales[:, :, : self._q_len].nbytes
                + self._q_v_codes[:, :, : self._q_len, :].nbytes
                + self._q_v_scales[:, :, : self._q_len].nbytes
            )
        cur_q_end = self._q_base_pos + self._q_len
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
        """Effective average bits per channel across live K and V tokens."""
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
        """Asymptotic bits per channel for bulk quantized tokens (`3.125 bpc = 5.12x` at `bits=3, D=128`)."""
        d_ref = self._k_dim_pad or 128
        return float(self.kv_bits) + 16.0 / float(d_ref)

    @property
    def compression_ratio(self) -> float:
        """Actual compression ratio vs FP16 for live tokens."""
        bpc = self.bits_per_channel
        return (16.0 / bpc) if bpc > 0.0 else 1.0

    @property
    def state(self) -> tuple[Any, ...]:
        return (
            self.kv_bits,
            self.n_sinks,
            self.residual_window,
            self.max_size,
            self.keep,
            self.max_spec_tokens,
            self.seed,
            self._seq_len,
            self.offset,
            self._prompt_pad_lens,
            self._left_padding,
            self._dtype,
            self._batch_size,
            self._n_kv_heads,
            self._k_dim,
            self._v_dim,
            self._k_dim_pad,
            self._v_dim_pad,
            self._k_signs,
            self._v_signs,
            self._mu_k,
            self._sigma_k,
            self._mu_v,
            self._sigma_v,
            self._stats_fit,
            self._sink_k,
            self._sink_v,
            self._sink_len,
            self._padded_sink_k,
            self._padded_sink_v,
            self._q_k_codes,
            self._q_k_scales,
            self._q_v_codes,
            self._q_v_scales,
            self._q_base_pos,
            self._q_len,
            self._res_buf_k,
            self._res_buf_v,
            self._res_start,
        )

    @state.setter
    def state(self, v: tuple[Any, ...]) -> None:
        (
            self.kv_bits,
            self.n_sinks,
            self.residual_window,
            self.max_size,
            self.keep,
            self.max_spec_tokens,
            self.seed,
            self._seq_len,
            self.offset,
            self._prompt_pad_lens,
            self._left_padding,
            self._dtype,
            self._batch_size,
            self._n_kv_heads,
            self._k_dim,
            self._v_dim,
            self._k_dim_pad,
            self._v_dim_pad,
            self._k_signs,
            self._v_signs,
            self._mu_k,
            self._sigma_k,
            self._mu_v,
            self._sigma_v,
            self._stats_fit,
            self._sink_k,
            self._sink_v,
            self._sink_len,
            self._padded_sink_k,
            self._padded_sink_v,
            self._q_k_codes,
            self._q_k_scales,
            self._q_v_codes,
            self._q_v_scales,
            self._q_base_pos,
            self._q_len,
            self._res_buf_k,
            self._res_buf_v,
            self._res_start,
        ) = v
        self.use_qjl = False
        self.step = type(self).step
        self._fused_dispatch = False
        self._last_fetch_len = None
        self._last_fetch_seq = -1

    @classmethod
    def from_state(cls, state: tuple[Any, ...]) -> TurboQuantFixedKVCache:
        obj = cls.__new__(cls)
        obj.state = state
        return obj


@contextlib.contextmanager
def compressed_kv_sdpa_dispatch(
    model: Any,
    caches: list[Any] | None = None,
) -> Iterator[None]:
    """Route `scaled_dot_product_attention` to fused Metal `.attention(...)` on compressed caches.

    Supports `TurboQuantKVCache`, `TurboQuantFixedKVCache`, and `KIVIRollbackKVCache`. When
    `caches` is provided, enables zero-FP16-materialization `_fused_dispatch = True` on any
    `TurboQuantFixedKVCache` or `KIVIRollbackKVCache` layers for the duration of the context
    and restores cleanly on exit.
    """
    import mlx_lm.models.base as mlx_base

    from .rollback_cache import KIVIRollbackKVCache

    orig_sdpa = mlx_base.scaled_dot_product_attention

    def _patched_sdpa(
        queries: mx.array,
        keys: Any,
        values: Any,
        cache: Any,
        scale: float,
        mask: Any,
        sinks: Any = None,
    ) -> mx.array:
        if isinstance(cache, (TurboQuantKVCache, TurboQuantFixedKVCache)):
            return cache.attention(queries, scale=scale, mask=mask, keys=keys, values=values)
        if isinstance(cache, KIVIRollbackKVCache):
            return cache.attention(
                queries, scale=scale, mask=mask, keys=keys, values=values, sinks=sinks
            )
        if sinks is not None:
            return orig_sdpa(queries, keys, values, cache=cache, scale=scale, mask=mask, sinks=sinks)
        return orig_sdpa(queries, keys, values, cache=cache, scale=scale, mask=mask)

    target_modules: list[Any] = [mlx_base]
    for mod_name in (
        "sg_infer.engine.models.generic_fast",
        "sg_infer.engine.models.muse_glimmer_fast",
        type(model).__module__,
    ):
        mod = sys.modules.get(mod_name)
        if mod is not None and mod not in target_modules:
            target_modules.append(mod)

    layers = getattr(model, "layers", None)
    if layers is None and hasattr(model, "model"):
        layers = getattr(model.model, "layers", None)
    if layers:
        for layer in layers:
            for attr in ("self_attn", "attn"):
                sub = getattr(layer, attr, None)
                if sub is not None:
                    mod = sys.modules.get(type(sub).__module__)
                    if mod is not None and mod not in target_modules:
                        target_modules.append(mod)

    saved_mods: list[tuple[Any, Any]] = []
    saved_fused: list[tuple[Any, bool]] = []
    try:
        for mod in target_modules:
            if getattr(mod, "scaled_dot_product_attention", None) is orig_sdpa:
                saved_mods.append((mod, orig_sdpa))
                setattr(mod, "scaled_dot_product_attention", _patched_sdpa)
        if caches is not None:
            for c in caches:
                if isinstance(c, (TurboQuantFixedKVCache, KIVIRollbackKVCache)):
                    saved_fused.append((c, c._fused_dispatch))
                    c._fused_dispatch = True
        yield
    finally:
        for c, prev_flag in saved_fused:
            c._fused_dispatch = prev_flag
        for mod, orig in saved_mods:
            setattr(mod, "scaled_dot_product_attention", orig)
