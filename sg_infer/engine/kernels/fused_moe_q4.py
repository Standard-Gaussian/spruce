"""Fused 4-Bit MoE Metal 4 Kernels for Apple Silicon (Primitive 2.5).

Implements `ENGINE_HARNESS_SPEC.md` Section 3.5 (Primitive 2.5) with 100% bit-compatibility
for native MLX affine 4-bit weights (`mx.quantize(..., bits=4, group_size=64|128, mode="affine")`,
zero requantization and zero weight duplication):

1. **`metal_fused_topk_router`**:
   - Single-launch Metal kernel computing `logits = x @ W_router^T` (with optional fused
     Pre-RMSNorm & Gemma-4 per-expert scaling), exact register/SIMD Top-K selection
     (`K = 1..32`, optimized for `K = 8, E = 32..256`), and exact FP32 softmax normalization
     supporting both `"post_topk"` (Gemma-4) and `"pre_topk"` (Qwen3/Qwen4/Mixtral, with
     `norm_topk_prob=True|False`). Zero CPU synchronization, zero host `bincount`.

2. **`metal_moe_gather_qmm_glu`**:
   - Fused interleaved Gate + Up 4-bit Gather-QMM + GLU (`activation="swiglu"` or `"geglu"`).
   - Loads `x[m]` ONCE into threadgroup SRAM, streams selected expert `W_gate[e]` and
     `W_up[e]` tiles in lockstep using the 100%-normal IEEE-754 FP16 nibble bit-trick
     (`(p & 0x000F000Fu) | 0x64006400u - 1024.0h`, zero subnormals, `-ffast-math` safe),
     computes `silu(gate) * up` or `gelu_approx(gate) * up` in FP32 registers, and writes
     ONLY `h_mid [..., K, d_ff]` — completely eliminating both `gate` and `up` DRAM buffers.

3. **`metal_moe_gather_qmm_down_reduce`**:
   - Fused weighted Down-Projection + K-expert reduction directly into `[..., D]` in FP32
     register accumulators with optional fused `+ shared_residual` epilogue — eliminating
     the `[..., K, D]` intermediate tensor and separate reduction/residual kernels.

4. **Expert-Shared `M = 2..8+` Speculative Verify Grouping**
   (`metal_moe_build_expert_buckets`, `metal_moe_grouped_qmm_glu`,
   `metal_moe_grouped_down_reduce`):
   - Single-threadgroup GPU CSR expert-token bucketing (zero CPU sync!) grouping all tokens
     sharing the same `expert_id` so each active expert's 4-bit `W_gate`, `W_up`, and `W_down`
     weights are streamed ONCE from DRAM across all tokens routed to that expert using
     zero-spill compile-time specialized `MB in {1, 2, 3, 4, 8}` register chunks.

5. **`FusedMoEBlock(nn.Module)` & `convert_switch_glu_to_fused_moe(switch_mlp)`**:
   - Zero-copy drop-in replacement compatible with `mlx_lm.models.switch_layers.SwitchGLU`,
     supporting both Gemma-4 (`GeGLU` + optional shared dense MLP) and Qwen4 (`SwiGLU`).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal

import mlx.core as mx
import mlx.nn as nn

_SUPPORTED_GROUP_SIZES = (64, 128)
_NAX_AVAILABLE: bool = (
    bool(mx.metal.is_nax_available()) if hasattr(mx.metal, "is_nax_available") else False
)

ActivationType = Literal["swiglu", "geglu"]
SoftmaxMode = Literal["post_topk", "pre_topk"]
DispatchMode = Literal["auto", "ungrouped", "grouped"]


@lru_cache(maxsize=512)
def _cached_u32_params(vals: tuple[int, ...]) -> mx.array:
    arr = mx.array(list(vals), dtype=mx.uint32)
    mx.eval(arr)
    return arr


@lru_cache(maxsize=64)
def _cached_dummy_vec(dtype: mx.Dtype) -> mx.array:
    arr = mx.zeros((1,), dtype=dtype)
    mx.eval(arr)
    return arr


def _validate_expert_q4_weights(
    w_q: mx.array,
    scales: mx.array,
    biases: mx.array,
    k_dim: int,
    group_size: int,
    label: str = "w_q",
) -> tuple[int, int, int]:
    if group_size not in _SUPPORTED_GROUP_SIZES:
        raise ValueError(
            f"group_size must be one of {_SUPPORTED_GROUP_SIZES}, got {group_size}"
        )
    if w_q.ndim != 3 or w_q.dtype != mx.uint32:
        raise ValueError(
            f"{label}: expected 3D uint32 (E, N, K//8), got shape={w_q.shape}, dtype={w_q.dtype}"
        )
    num_experts, n_out, k_words = int(w_q.shape[0]), int(w_q.shape[1]), int(w_q.shape[2])
    if k_dim % group_size != 0 or k_words * 8 != k_dim:
        raise ValueError(
            f"{label}: incompatible K={k_dim}, shape={w_q.shape}, group_size={group_size}"
        )
    k_groups = k_dim // group_size
    if scales.shape != (num_experts, n_out, k_groups) or biases.shape != (
        num_experts,
        n_out,
        k_groups,
    ):
        raise ValueError(
            f"{label}: expected scales/biases shape {(num_experts, n_out, k_groups)}, "
            f"got scales={scales.shape}, biases={biases.shape}"
        )
    return num_experts, n_out, k_groups


def _choose_lpr_u4(k_u4: int, max_lpr: int = 8) -> int:
    """Pick SIMD lanes-per-row in {1,2,4,8,16,32} optimizing 128B Apple Silicon coalescing."""
    # 8 lanes * uint4 (16B) = exact 128B Apple Silicon cacheline per SIMD load!
    for cand in (32, 16, 8, 4, 2, 1):
        if cand <= max_lpr and k_u4 >= cand and (k_u4 % cand == 0):
            return cand
    for cand in (16, 8, 4, 2, 1):
        if cand <= max_lpr and k_u4 >= cand:
            return cand
    return 1


def _activation_to_id(activation: ActivationType) -> int:
    if activation == "swiglu":
        return 0
    if activation == "geglu":
        return 1
    raise ValueError(f"activation must be 'swiglu' or 'geglu', got {activation!r}")


# ---------------------------------------------------------------------------
# Shared Metal Header Helpers (100%-Normal IEEE FP16 Nibble Bit-Trick + GLU
# + Compile-Time Zero-Spill Grouped Chunk Templates)
# ---------------------------------------------------------------------------

_MOE_COMMON_HEADER = """
inline float sg_moe_apply_glu(float gv, float uv, int act_id) {
    if (act_id == 0) {
        // Exact SwiGLU: silu(gate) * up
        float e = metal::exp(-metal::abs(gv));
        float sig = (gv >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
        return gv * sig * uv;
    } else {
        // Exact MLX GeGLU: nn.gelu_approx(gate) * up
        float t = metal::clamp(gv, -10.0f, 10.0f);
        float t3 = t * t * t;
        float inner = 0.7978845608028654f * metal::fma(0.044715f, t3, t);
        float gelu_g = 0.5f * gv * (1.0f + metal::tanh(inner));
        return gelu_g * uv;
    }
}

// Fast IEEE-754 normal-FP16 nibble unpack for 8x 4-bit weights packed in uint32 `p`.
// Uses 0x6400 (1024.0h) and 0x5400 (64.0h): ZERO subnormals, ONLY 1 shift per 8 weights,
// 100% immune to -ffast-math FTZ, exact integer values 0..15.
inline float2 sg_q4_dot8_f32(
    uint p,
    float2 x04,
    float2 x15,
    float2 x26,
    float2 x37,
    float2 acc
) {
    uint p8 = p >> 8u;
    float2 q04 = float2(as_type<half2>((p  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h));
    float2 q15 = float2(as_type<half2>((p  & 0x00F000F0u) | 0x54005400u) - half2(64.0h));
    float2 q26 = float2(as_type<half2>((p8 & 0x000F000Fu) | 0x64006400u) - half2(1024.0h));
    float2 q37 = float2(as_type<half2>((p8 & 0x00F000F0u) | 0x54005400u) - half2(64.0h));
    acc = metal::fma(q04, x04, acc);
    acc = metal::fma(q15, x15, acc);
    acc = metal::fma(q26, x26, acc);
    acc = metal::fma(q37, x37, acc);
    return acc;
}

// Compile-time constant MB grouped Gate+Up+GLU runner -> 0% register stack spills!
template <
    uint MB,
    uint TG,
    uint LPR,
    uint G,
    uint TILE_U4,
    int ACT_ID,
    bool HAS_BIAS,
    typename TX,
    typename TSB
>
inline void sg_grouped_glu_chunk(
    uint m_c,
    uint row,
    uint d_ff,
    uint k_dim,
    uint k_u4,
    uint k_groups,
    uint tid,
    uint lk,
    float gb_val,
    float ub_val,
    const threadgroup uint* tok_sh,
    const threadgroup uint* slot_sh,
    threadgroup TX* x_sh,
    const device TX* x,
    const device uint4* wg4,
    const device uint4* wu4,
    const device TSB* sg_e,
    const device TSB* bg_e,
    const device TSB* su_e,
    const device TSB* bu_e,
    device TX* h_mid
) {
    constexpr uint U4_PER_G = G / 32u;
    float acc_g[MB];
    float acc_u[MB];
    #pragma unroll
    for (uint m = 0u; m < MB; m++) {
        acc_g[m] = 0.0f;
        acc_u[m] = 0.0f;
    }

    for (uint u0 = 0u; u0 < k_u4; u0 += TILE_U4) {
        uint u_len = metal::min(TILE_U4, k_u4 - u0);
        uint k_len = u_len * 32u;
        uint k_off = u0 * 32u;
        uint total_el = m_c * k_len;

        for (uint idx = tid; idx < total_el; idx += TG) {
            uint lm = idx / k_len;
            uint lk_i = idx - lm * k_len;
            x_sh[idx] = x[size_t(tok_sh[lm]) * size_t(k_dim) + size_t(k_off + lk_i)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint lu = lk; lu < u_len; lu += LPR) {
            uint ku = u0 + lu;
            uint g = ku / U4_PER_G;
            uint x_sub_off = lu * 32u;

            if (row < d_ff) {
                size_t w_off = size_t(row) * size_t(k_u4) + size_t(ku);
                uint4 wvg = wg4[w_off];
                uint4 wvu = wu4[w_off];
                size_t sb = size_t(row) * size_t(k_groups) + size_t(g);
                float sc_g = float(sg_e[sb]), bi_g = float(bg_e[sb]);
                float sc_u = float(su_e[sb]), bi_u = float(bu_e[sb]);

                uint wgs[4] = {wvg.x, wvg.y, wvg.z, wvg.w};
                uint wus[4] = {wvu.x, wvu.y, wvu.z, wvu.w};

                float2 tg_m[MB];
                float2 tu_m[MB];
                float2 xs_m[MB];
                #pragma unroll
                for (uint m = 0u; m < MB; m++) {
                    tg_m[m] = float2(0.0f);
                    tu_m[m] = float2(0.0f);
                    xs_m[m] = float2(0.0f);
                }

                #pragma unroll
                for (uint j = 0u; j < 4u; j++) {
                    uint pg = wgs[j]; uint pg8 = pg >> 8u;
                    float2 qg04 = float2(as_type<half2>((pg  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h));
                    float2 qg15 = float2(as_type<half2>((pg  & 0x00F000F0u) | 0x54005400u) - half2(64.0h));
                    float2 qg26 = float2(as_type<half2>((pg8 & 0x000F000Fu) | 0x64006400u) - half2(1024.0h));
                    float2 qg37 = float2(as_type<half2>((pg8 & 0x00F000F0u) | 0x54005400u) - half2(64.0h));

                    uint pu = wus[j]; uint pu8 = pu >> 8u;
                    float2 qu04 = float2(as_type<half2>((pu  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h));
                    float2 qu15 = float2(as_type<half2>((pu  & 0x00F000F0u) | 0x54005400u) - half2(64.0h));
                    float2 qu26 = float2(as_type<half2>((pu8 & 0x000F000Fu) | 0x64006400u) - half2(1024.0h));
                    float2 qu37 = float2(as_type<half2>((pu8 & 0x00F000F0u) | 0x54005400u) - half2(64.0h));

                    uint b = x_sub_off + j * 8u;
                    #pragma unroll
                    for (uint m = 0u; m < MB; m++) {
                        uint eff_m = (m < m_c) ? m : 0u;
                        const threadgroup TX* xp = x_sh + eff_m * k_len + b;
                        float2 a = float2(float(xp[0]), float(xp[4]));
                        float2 c = float2(float(xp[1]), float(xp[5]));
                        float2 d = float2(float(xp[2]), float(xp[6]));
                        float2 f = float2(float(xp[3]), float(xp[7]));
                        xs_m[m] += (a + c) + (d + f);
                        tg_m[m] = metal::fma(qg04, a, metal::fma(qg15, c, metal::fma(qg26, d, metal::fma(qg37, f, tg_m[m]))));
                        tu_m[m] = metal::fma(qu04, a, metal::fma(qu15, c, metal::fma(qu26, d, metal::fma(qu37, f, tu_m[m]))));
                    }
                }

                #pragma unroll
                for (uint m = 0u; m < MB; m++) {
                    float xs = xs_m[m].x + xs_m[m].y;
                    acc_g[m] = metal::fma(sc_g, tg_m[m].x + tg_m[m].y, metal::fma(bi_g, xs, acc_g[m]));
                    acc_u[m] = metal::fma(sc_u, tu_m[m].x + tu_m[m].y, metal::fma(bi_u, xs, acc_u[m]));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint m = 0u; m < MB; m++) {
        float gv = acc_g[m];
        float uv = acc_u[m];
        if (LPR >= 2u)  { gv += simd_shuffle_xor(gv, ushort(1));  uv += simd_shuffle_xor(uv, ushort(1)); }
        if (LPR >= 4u)  { gv += simd_shuffle_xor(gv, ushort(2));  uv += simd_shuffle_xor(uv, ushort(2)); }
        if (LPR >= 8u)  { gv += simd_shuffle_xor(gv, ushort(4));  uv += simd_shuffle_xor(uv, ushort(4)); }
        if (LPR >= 16u) { gv += simd_shuffle_xor(gv, ushort(8));  uv += simd_shuffle_xor(uv, ushort(8)); }
        if (LPR >= 32u) { gv += simd_shuffle_xor(gv, ushort(16)); uv += simd_shuffle_xor(uv, ushort(16)); }
        if (lk == 0u && row < d_ff && m < m_c) {
            if (HAS_BIAS) { gv += gb_val; uv += ub_val; }
            h_mid[size_t(slot_sh[m]) * size_t(d_ff) + size_t(row)] = static_cast<TX>(
                sg_moe_apply_glu(gv, uv, ACT_ID)
            );
        }
    }
}

// Compile-time constant MB grouped Down+Reduce runner -> 0% register stack spills!
template <
    uint MB,
    uint TG,
    uint LPR,
    uint G,
    uint TILE_U4,
    bool HAS_BIAS,
    bool HAS_RES,
    typename TH,
    typename TSB,
    typename RES_PTR
>
inline void sg_grouped_down_chunk(
    uint m_c,
    uint row,
    uint d_out,
    uint d_ff,
    uint top_k,
    uint k_u4,
    uint k_groups,
    uint tid,
    uint lk,
    float db_val,
    const threadgroup uint* tok_sh,
    const threadgroup uint* slot_sh,
    const threadgroup float* wt_sh,
    threadgroup TH* h_sh,
    const device TH* h_mid,
    const device uint4* wd4,
    const device TSB* sd_e,
    const device TSB* bd_e,
    RES_PTR shared_residual,
    device atomic_float* ao
) {
    constexpr uint U4_PER_G = G / 32u;
    float acc[MB];
    #pragma unroll
    for (uint m = 0u; m < MB; m++) acc[m] = 0.0f;

    for (uint u0 = 0u; u0 < k_u4; u0 += TILE_U4) {
        uint u_len = metal::min(TILE_U4, k_u4 - u0);
        uint k_len = u_len * 32u;
        uint k_off = u0 * 32u;
        uint total_el = m_c * k_len;

        for (uint idx = tid; idx < total_el; idx += TG) {
            uint lm = idx / k_len;
            uint lk_i = idx - lm * k_len;
            h_sh[idx] = h_mid[size_t(slot_sh[lm]) * size_t(d_ff) + size_t(k_off + lk_i)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint lu = lk; lu < u_len; lu += LPR) {
            uint ku = u0 + lu;
            uint g = ku / U4_PER_G;
            uint h_sub_off = lu * 32u;

            if (row < d_out) {
                uint4 wv = wd4[size_t(row) * size_t(k_u4) + size_t(ku)];
                size_t sb = size_t(row) * size_t(k_groups) + size_t(g);
                float sc = float(sd_e[sb]);
                float bi = float(bd_e[sb]);
                uint ws[4] = {wv.x, wv.y, wv.z, wv.w};

                float2 dq_m[MB];
                float2 xs_m[MB];
                #pragma unroll
                for (uint m = 0u; m < MB; m++) {
                    dq_m[m] = float2(0.0f);
                    xs_m[m] = float2(0.0f);
                }

                #pragma unroll
                for (uint j = 0u; j < 4u; j++) {
                    uint p = ws[j]; uint p8 = p >> 8u;
                    float2 q04 = float2(as_type<half2>((p  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h));
                    float2 q15 = float2(as_type<half2>((p  & 0x00F000F0u) | 0x54005400u) - half2(64.0h));
                    float2 q26 = float2(as_type<half2>((p8 & 0x000F000Fu) | 0x64006400u) - half2(1024.0h));
                    float2 q37 = float2(as_type<half2>((p8 & 0x00F000F0u) | 0x54005400u) - half2(64.0h));
                    uint b = h_sub_off + j * 8u;
                    #pragma unroll
                    for (uint m = 0u; m < MB; m++) {
                        uint eff_m = (m < m_c) ? m : 0u;
                        const threadgroup TH* hp = h_sh + eff_m * k_len + b;
                        float2 a = float2(float(hp[0]), float(hp[4]));
                        float2 c = float2(float(hp[1]), float(hp[5]));
                        float2 d = float2(float(hp[2]), float(hp[6]));
                        float2 f = float2(float(hp[3]), float(hp[7]));
                        xs_m[m] += (a + c) + (d + f);
                        dq_m[m] = metal::fma(q04, a, metal::fma(q15, c, metal::fma(q26, d, metal::fma(q37, f, dq_m[m]))));
                    }
                }

                #pragma unroll
                for (uint m = 0u; m < MB; m++) {
                    acc[m] = metal::fma(sc, dq_m[m].x + dq_m[m].y, metal::fma(bi, xs_m[m].x + xs_m[m].y, acc[m]));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint m = 0u; m < MB; m++) {
        float v = acc[m];
        if (LPR >= 2u)  v += simd_shuffle_xor(v, ushort(1));
        if (LPR >= 4u)  v += simd_shuffle_xor(v, ushort(2));
        if (LPR >= 8u)  v += simd_shuffle_xor(v, ushort(4));
        if (LPR >= 16u) v += simd_shuffle_xor(v, ushort(8));
        if (LPR >= 32u) v += simd_shuffle_xor(v, ushort(16));
        if (lk == 0u && row < d_out && m < m_c) {
            if (HAS_BIAS) v += db_val;
            float contrib = wt_sh[m] * v;
            size_t out_off = size_t(tok_sh[m]) * size_t(d_out) + size_t(row);
            if (HAS_RES && (slot_sh[m] % top_k) == 0u) {
                contrib += float(shared_residual[out_off]);
            }
            atomic_fetch_add_explicit(&ao[out_off], contrib, memory_order_relaxed);
        }
    }
}
"""


# ---------------------------------------------------------------------------
# 1. Single-Launch Fused Top-K Router (`metal_fused_topk_router`)
# ---------------------------------------------------------------------------

# Vectorized half4 / float4 fast path + general fallback
_FUSED_TOPK_ROUTER_SOURCE = """
    constexpr uint NSG = TG / 32u;
    constexpr uint TILE_D = 3072u; // Covers D=2048 and D=2816 in 1 single pass!

    threadgroup TX x_sh[TILE_D];
    threadgroup float logits_sh[MAX_E];
    threadgroup float norm_buf[NSG];

    uint m    = threadgroup_position_in_grid.x;
    uint tid  = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg   = simdgroup_index_in_threadgroup;

    uint d_dim       = params[0];
    uint num_experts = params[1];
    uint top_k       = params[2];
    float norm_eps   = as_type<float>(params[3]);

    const device TX* x_row = x + size_t(m) * size_t(d_dim);

    float rstd = 1.0f;
    if (HAS_NORM) {
        float sum_sq = 0.0f;
        for (uint i = tid; i < d_dim; i += TG) {
            float v = float(x_row[i]);
            sum_sq = metal::fma(v, v, sum_sq);
        }
        sum_sq = simd_sum(sum_sq);
        if (lane == 0u) norm_buf[sg] = sum_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_sq = simd_sum(lane < NSG ? norm_buf[lane] : 0.0f);
        rstd = metal::precise::rsqrt(tot_sq / float(d_dim) + norm_eps);
    }

    for (uint e = tid; e < num_experts; e += TG) {
        logits_sh[e] = 0.0f;
    }

    for (uint d0 = 0u; d0 < d_dim; d0 += TILE_D) {
        uint d_len = metal::min(TILE_D, d_dim - d0);
        for (uint i = tid; i < d_len; i += TG) {
            if (HAS_NORM) {
                float xv = float(x_row[d0 + i]);
                x_sh[i] = static_cast<TX>(xv * rstd * float(norm_w[d0 + i]));
            } else {
                x_sh[i] = x_row[d0 + i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (VEC8_HALF) {
            // Fast 16-byte coalesced uint4 (= 8 halves) streaming with 2-row unrolling!
            uint d_u4 = d_len >> 3u;
            const threadgroup uint4* x_u4 = (const threadgroup uint4*)x_sh;
            const device uint4* w_u4_all = (const device uint4*)w_router;
            uint w_row_u4 = d_dim >> 3u;
            uint d0_u4 = d0 >> 3u;

            for (uint e = sg * 2u; e < num_experts; e += NSG * 2u) {
                uint e0 = e;
                uint e1 = e + 1u;
                const device uint4* w0 = w_u4_all + size_t(e0) * size_t(w_row_u4) + size_t(d0_u4);
                const device uint4* w1 = (e1 < num_experts)
                    ? (w_u4_all + size_t(e1) * size_t(w_row_u4) + size_t(d0_u4))
                    : w0;

                float4 a0 = float4(0.0f);
                float4 a1 = float4(0.0f);
                for (uint vi = lane; vi < d_u4; vi += 32u) {
                    uint4 xv = x_u4[vi];
                    uint4 wv0 = w0[vi];
                    uint4 wv1 = w1[vi];
                    half4 xl = as_type<half4>(uint2(xv.x, xv.y));
                    half4 xh = as_type<half4>(uint2(xv.z, xv.w));
                    float4 fxl = float4(xl);
                    float4 fxh = float4(xh);
                    a0 = metal::fma(fxl, float4(as_type<half4>(uint2(wv0.x, wv0.y))), a0);
                    a0 = metal::fma(fxh, float4(as_type<half4>(uint2(wv0.z, wv0.w))), a0);
                    a1 = metal::fma(fxl, float4(as_type<half4>(uint2(wv1.x, wv1.y))), a1);
                    a1 = metal::fma(fxh, float4(as_type<half4>(uint2(wv1.z, wv1.w))), a1);
                }
                float s0 = simd_sum((a0.x + a0.y) + (a0.z + a0.w));
                float s1 = simd_sum((a1.x + a1.y) + (a1.z + a1.w));
                if (lane == 0u) {
                    logits_sh[e0] += s0;
                    if (e1 < num_experts) logits_sh[e1] += s1;
                }
            }
        } else {
            uint d_vec4 = d_len >> 2u;
            uint d_rem_start = d_vec4 << 2u;
            for (uint e = sg; e < num_experts; e += NSG) {
                const device TW* w_row = w_router + size_t(e) * size_t(d_dim) + size_t(d0);
                float4 acc4 = float4(0.0f);
                for (uint vi = lane; vi < d_vec4; vi += 32u) {
                    uint off = vi << 2u;
                    float4 xv4 = float4(
                        float(x_sh[off + 0u]), float(x_sh[off + 1u]),
                        float(x_sh[off + 2u]), float(x_sh[off + 3u])
                    );
                    float4 wv4 = float4(
                        float(w_row[off + 0u]), float(w_row[off + 1u]),
                        float(w_row[off + 2u]), float(w_row[off + 3u])
                    );
                    acc4 = metal::fma(xv4, wv4, acc4);
                }
                float acc = (acc4.x + acc4.y) + (acc4.z + acc4.w);
                for (uint i = d_rem_start + lane; i < d_len; i += 32u) {
                    acc = metal::fma(float(x_sh[i]), float(w_row[i]), acc);
                }
                acc = simd_sum(acc);
                if (lane == 0u) {
                    logits_sh[e] += acc;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Exact register/SIMD Top-K + FP32 Softmax in simdgroup 0 (zero stack spills!)
    if (sg == 0u) {
        float vals[PER_LANE];
        float orig_vals[PER_LANE];
        #pragma unroll
        for (uint j = 0u; j < PER_LANE; j++) {
            uint idx = lane + j * 32u;
            float v = (idx < num_experts) ? logits_sh[idx] : -INFINITY;
            vals[j] = v;
            orig_vals[j] = v;
        }

        float my_topk_val = -INFINITY;
        uint  my_topk_id  = 0u;

        for (uint k = 0u; k < top_k; k++) {
            float bv = -INFINITY;
            uint  bi = 0xFFFFFFFFu;
            #pragma unroll
            for (uint j = 0u; j < PER_LANE; j++) {
                uint idx = lane + j * 32u;
                float v = vals[j];
                if (idx < num_experts && (v > bv || (v == bv && idx < bi))) {
                    bv = v;
                    bi = idx;
                }
            }
            #pragma unroll
            for (ushort off = 16u; off >= 1u; off >>= 1u) {
                float ov = simd_shuffle_xor(bv, off);
                uint  oi = simd_shuffle_xor(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == k) {
                my_topk_val = bv;
                my_topk_id  = bi;
            }
            #pragma unroll
            for (uint j = 0u; j < PER_LANE; j++) {
                if ((lane + j * 32u) == bi) {
                    vals[j] = -INFINITY;
                }
            }
        }

        float max_v = simd_broadcast(my_topk_val, ushort(0));
        float my_exp = (lane < top_k) ? metal::exp(my_topk_val - max_v) : 0.0f;
        float denom = 0.0f;
        if (PRE_SOFTMAX && !NORM_TOPK) {
            float local_sum = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < PER_LANE; j++) {
                uint idx = lane + j * 32u;
                if (idx < num_experts) {
                    local_sum += metal::exp(orig_vals[j] - max_v);
                }
            }
            denom = simd_sum(local_sum);
        } else {
            denom = simd_sum(my_exp);
        }

        if (lane < top_k) {
            float wt = my_exp / denom;
            if (HAS_EXPERT_SCALE) {
                wt *= float(per_expert_scale[my_topk_id]);
            }
            size_t out_off = size_t(m) * size_t(top_k) + size_t(lane);
            out_ids[out_off] = my_topk_id;
            out_weights[out_off] = static_cast<TW_OUT>(wt);
        }
    }
"""

_fused_topk_router_kernel = mx.fast.metal_kernel(
    name="sg_fused_topk_router_v2",
    input_names=["x", "w_router", "norm_w", "per_expert_scale", "params"],
    output_names=["out_ids", "out_weights"],
    source=_FUSED_TOPK_ROUTER_SOURCE,
    ensure_row_contiguous=True,
)


def metal_fused_topk_router(
    x: mx.array,
    w_router: mx.array,
    top_k: int = 8,
    *,
    softmax_mode: SoftmaxMode = "post_topk",
    norm_topk_prob: bool = True,
    norm_w: mx.array | None = None,
    norm_eps: float = 1e-6,
    per_expert_scale: mx.array | None = None,
    weights_dtype: mx.Dtype | None = None,
) -> tuple[mx.array, mx.array]:
    """Single-launch fused MoE Top-K router + softmax normalization on Metal GPU.

    Computes `logits = x @ w_router^T` (with optional Pre-RMSNorm `norm_w`), selects exact
    Top-K experts in descending score order completely inside SIMD registers, and computes
    exact FP32 softmax weights in ONE GPU dispatch (zero CPU sync, zero host `bincount`).
    """
    if x.ndim == 0:
        raise ValueError("x must have at least 1 dimension")
    if w_router.ndim != 2:
        raise ValueError(f"w_router must be 2D (E, D), got shape={w_router.shape}")
    orig_lead = x.shape[:-1]
    d_dim = int(x.shape[-1])
    num_experts, w_d = int(w_router.shape[0]), int(w_router.shape[1])
    if w_d != d_dim:
        raise ValueError(f"Dimension mismatch: x.shape[-1]={d_dim} vs w_router.shape[1]={w_d}")
    if top_k < 1 or top_k > min(32, num_experts):
        raise ValueError(f"top_k must be in [1, min(32, E={num_experts})], got {top_k}")
    if num_experts > 512:
        raise ValueError(f"num_experts <= 512 supported by fused router, got {num_experts}")
    if softmax_mode not in ("post_topk", "pre_topk"):
        raise ValueError(f"softmax_mode must be 'post_topk' or 'pre_topk', got {softmax_mode!r}")

    out_w_dtype = weights_dtype if weights_dtype is not None else x.dtype
    m_tot = x.size // d_dim
    out_shape = (*orig_lead, top_k)
    if m_tot == 0:
        return mx.zeros(out_shape, dtype=mx.uint32), mx.zeros(out_shape, dtype=out_w_dtype)

    x_2d = mx.contiguous(x.reshape(m_tot, d_dim))
    has_norm = norm_w is not None
    has_escale = per_expert_scale is not None
    nw_in = mx.contiguous(norm_w) if has_norm else _cached_dummy_vec(x.dtype)
    es_in = mx.contiguous(per_expert_scale) if has_escale else _cached_dummy_vec(x.dtype)

    max_e = 64 if num_experts <= 64 else (128 if num_experts <= 128 else (256 if num_experts <= 256 else 512))
    per_lane = (max_e + 31) // 32
    vec8_half = (x.dtype == mx.float16) and (w_router.dtype == mx.float16) and (d_dim % 8 == 0)
    # Maximize intra-TG SIMD parallelism at small M; balanced 256-512 at larger M
    tg = 512 if num_experts >= 64 else 256

    eps_u32 = struct.unpack("<I", struct.pack("<f", float(norm_eps)))[0]
    params = _cached_u32_params((d_dim, num_experts, top_k, eps_u32))

    ids_2d, wts_2d = _fused_topk_router_kernel(
        inputs=[x_2d, w_router, nw_in, es_in, params],
        template=[
            ("TX", x.dtype),
            ("TW", w_router.dtype),
            ("TNW", nw_in.dtype),
            ("TES", es_in.dtype),
            ("TW_OUT", out_w_dtype),
            ("TG", tg),
            ("MAX_E", max_e),
            ("PER_LANE", per_lane),
            ("VEC8_HALF", vec8_half),
            ("PRE_SOFTMAX", softmax_mode == "pre_topk"),
            ("NORM_TOPK", bool(norm_topk_prob)),
            ("HAS_NORM", has_norm),
            ("HAS_EXPERT_SCALE", has_escale),
        ],
        grid=(m_tot * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(m_tot, top_k), (m_tot, top_k)],
        output_dtypes=[mx.uint32, out_w_dtype],
    )
    return ids_2d.reshape(out_shape), wts_2d.reshape(out_shape)


# ---------------------------------------------------------------------------
# 2. Fused Interleaved Gate+Up 4-Bit Gather-QMM-GLU (`metal_moe_gather_qmm_glu`)
# ---------------------------------------------------------------------------
# Uses LPR=8 coalesced 128B Apple Silicon uint4 cacheline streaming + single-barrier
# full-D x_sh preload when D <= 3072 (5.6 KB for FP16 Gemma-4, 4 KB for FP16 Qwen4!)
# and tiled 4 KB x_sh fallback for arbitrary D > 3072.

_MOE_GATHER_QMM_GLU_SOURCE = """
    constexpr uint NSG = TG / 32u;
    constexpr uint LPR = LANES_PER_ROW;
    constexpr uint RPSG = 32u / LPR;
    constexpr uint U4_PER_G = G / 32u;

    threadgroup TX x_sh[TILE_D];

    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint r_in_sg = lane / LPR;
    uint lk = lane & (LPR - 1u);

    uint row0 = (threadgroup_position_in_grid.x * NSG + sg) * (RPSG * UNROLL_N) + r_in_sg;
    uint pair_idx = threadgroup_position_in_grid.y;

    uint d_ff  = params[0];
    uint k_dim = params[1];
    uint top_k = params[2];
    uint k_groups = k_dim / G;
    uint k_u4 = k_groups * U4_PER_G;

    uint m = pair_idx / top_k;
    uint e = expert_ids[pair_idx];

    const device TX* x_row = x + size_t(m) * size_t(k_dim);
    const device uint4* wg4 = (const device uint4*)w_gate + size_t(e) * size_t(d_ff) * size_t(k_u4);
    const device uint4* wu4 = (const device uint4*)w_up   + size_t(e) * size_t(d_ff) * size_t(k_u4);
    const device TSB* sg_e  = s_gate + size_t(e) * size_t(d_ff) * size_t(k_groups);
    const device TSB* bg_e  = b_gate + size_t(e) * size_t(d_ff) * size_t(k_groups);
    const device TSB* su_e  = s_up   + size_t(e) * size_t(d_ff) * size_t(k_groups);
    const device TSB* bu_e  = b_up   + size_t(e) * size_t(d_ff) * size_t(k_groups);

    float acc_g[UNROLL_N];
    float acc_u[UNROLL_N];
    #pragma unroll
    for (uint u = 0u; u < UNROLL_N; u++) {
        acc_g[u] = 0.0f;
        acc_u[u] = 0.0f;
    }

    constexpr uint TILE_U4 = TILE_D / 32u;
    for (uint u0 = 0u; u0 < k_u4; u0 += TILE_U4) {
        uint u_len = metal::min(TILE_U4, k_u4 - u0);
        uint k_len = u_len * 32u;
        uint k_off = u0 * 32u;

        // Load x[m] ONCE into threadgroup SRAM (1 single barrier total when D <= TILE_D!)
        for (uint i = tid; i < k_len; i += TG) {
            x_sh[i] = x_row[k_off + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint lu = lk; lu < u_len; lu += LPR) {
            uint ku = u0 + lu;
            uint g = ku / U4_PER_G;
            const threadgroup TX* xp = x_sh + lu * 32u;

            float2 x04[4], x15[4], x26[4], x37[4];
            float2 xs = float2(0.0f);
            #pragma unroll
            for (uint j = 0u; j < 4u; j++) {
                uint b = j * 8u;
                float2 a = float2(float(xp[b + 0u]), float(xp[b + 4u]));
                float2 c = float2(float(xp[b + 1u]), float(xp[b + 5u]));
                float2 d = float2(float(xp[b + 2u]), float(xp[b + 6u]));
                float2 f = float2(float(xp[b + 3u]), float(xp[b + 7u]));
                x04[j] = a; x15[j] = c; x26[j] = d; x37[j] = f;
                xs += (a + c) + (d + f);
            }
            float xsum = xs.x + xs.y;

            #pragma unroll
            for (uint u = 0u; u < UNROLL_N; u++) {
                uint row = row0 + u * RPSG;
                if (row < d_ff) {
                    size_t w_off = size_t(row) * size_t(k_u4) + size_t(ku);
                    uint4 wvg = wg4[w_off];
                    uint4 wvu = wu4[w_off];
                    size_t sb = size_t(row) * size_t(k_groups) + size_t(g);
                    float sc_g = float(sg_e[sb]), bi_g = float(bg_e[sb]);
                    float sc_u = float(su_e[sb]), bi_u = float(bu_e[sb]);

                    float2 tg = float2(0.0f);
                    float2 tu = float2(0.0f);
                    uint wgs[4] = {wvg.x, wvg.y, wvg.z, wvg.w};
                    uint wus[4] = {wvu.x, wvu.y, wvu.z, wvu.w};
                    #pragma unroll
                    for (uint j = 0u; j < 4u; j++) {
                        tg = sg_q4_dot8_f32(wgs[j], x04[j], x15[j], x26[j], x37[j], tg);
                        tu = sg_q4_dot8_f32(wus[j], x04[j], x15[j], x26[j], x37[j], tu);
                    }
                    acc_g[u] = metal::fma(sc_g, tg.x + tg.y, metal::fma(bi_g, xsum, acc_g[u]));
                    acc_u[u] = metal::fma(sc_u, tu.x + tu.y, metal::fma(bi_u, xsum, acc_u[u]));
                }
            }
        }
        if (u0 + TILE_U4 < k_u4) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma unroll
    for (uint u = 0u; u < UNROLL_N; u++) {
        float gv = acc_g[u];
        float uv = acc_u[u];
        if (LPR >= 2u)  { gv += simd_shuffle_xor(gv, ushort(1));  uv += simd_shuffle_xor(uv, ushort(1)); }
        if (LPR >= 4u)  { gv += simd_shuffle_xor(gv, ushort(2));  uv += simd_shuffle_xor(uv, ushort(2)); }
        if (LPR >= 8u)  { gv += simd_shuffle_xor(gv, ushort(4));  uv += simd_shuffle_xor(uv, ushort(4)); }
        if (LPR >= 16u) { gv += simd_shuffle_xor(gv, ushort(8));  uv += simd_shuffle_xor(uv, ushort(8)); }
        if (LPR >= 32u) { gv += simd_shuffle_xor(gv, ushort(16)); uv += simd_shuffle_xor(uv, ushort(16)); }
        uint row = row0 + u * RPSG;
        if (lk == 0u && row < d_ff) {
            if (HAS_BIAS) {
                gv += float(gate_bias[size_t(e) * size_t(d_ff) + size_t(row)]);
                uv += float(up_bias[size_t(e) * size_t(d_ff) + size_t(row)]);
            }
            float h_val = sg_moe_apply_glu(gv, uv, ACT_ID);
            h_mid[size_t(pair_idx) * size_t(d_ff) + size_t(row)] = static_cast<TX>(h_val);
        }
    }
"""

_moe_gather_qmm_glu_kernel = mx.fast.metal_kernel(
    name="sg_moe_gather_qmm_glu_v2",
    input_names=[
        "x",
        "expert_ids",
        "w_gate",
        "s_gate",
        "b_gate",
        "w_up",
        "s_up",
        "b_up",
        "gate_bias",
        "up_bias",
        "params",
    ],
    output_names=["h_mid"],
    source=_MOE_GATHER_QMM_GLU_SOURCE,
    header=_MOE_COMMON_HEADER,
    ensure_row_contiguous=True,
)


def metal_moe_gather_qmm_glu(
    x: mx.array,
    expert_ids: mx.array,
    w_gate: mx.array,
    s_gate: mx.array,
    b_gate: mx.array,
    w_up: mx.array,
    s_up: mx.array,
    b_up: mx.array,
    *,
    group_size: int = 64,
    activation: ActivationType = "swiglu",
    gate_bias: mx.array | None = None,
    up_bias: mx.array | None = None,
    tg: int | None = None,
    unroll_n: int | None = None,
    lpr_override: int | None = None,
) -> mx.array:
    """Fused interleaved Gate+Up 4-bit Gather-QMM + SwiGLU/GeGLU (`h_mid [..., K, d_ff]`).

    Eliminates both intermediate `gate` and `up` DRAM buffers by streaming `W_gate[e]` and
    `W_up[e]` in lockstep with coalesced 128B `uint4` loads while reusing `x[m]` from
    threadgroup SRAM and computing `act(gate) * up` in FP32 registers.
    """
    if x.ndim == 0:
        raise ValueError("x must have at least 1 dimension")
    orig_lead = x.shape[:-1]
    k_dim = int(x.shape[-1])
    if expert_ids.shape[:-1] != orig_lead:
        raise ValueError(
            f"expert_ids leading shape {expert_ids.shape[:-1]} != x leading shape {orig_lead}"
        )
    top_k = int(expert_ids.shape[-1])
    num_e, d_ff, _ = _validate_expert_q4_weights(
        w_gate, s_gate, b_gate, k_dim, group_size, label="w_gate"
    )
    num_e_u, d_ff_u, _ = _validate_expert_q4_weights(
        w_up, s_up, b_up, k_dim, group_size, label="w_up"
    )
    if num_e != num_e_u or d_ff != d_ff_u:
        raise ValueError(
            f"w_gate {(num_e, d_ff)} and w_up {(num_e_u, d_ff_u)} shape mismatch"
        )
    act_id = _activation_to_id(activation)

    m_tot = x.size // k_dim
    out_shape = (*orig_lead, top_k, d_ff)
    if m_tot == 0 or top_k == 0 or d_ff == 0:
        return mx.zeros(out_shape, dtype=x.dtype)

    x_2d = mx.contiguous(x.reshape(m_tot, k_dim))
    eids_1d = mx.contiguous(
        expert_ids.reshape(m_tot * top_k).astype(mx.uint32)
        if expert_ids.dtype != mx.uint32
        else expert_ids.reshape(m_tot * top_k)
    )

    has_bias = gate_bias is not None or up_bias is not None
    if has_bias:
        gb_in = (
            mx.contiguous(gate_bias)
            if gate_bias is not None
            else mx.zeros((num_e, d_ff), dtype=x.dtype)
        )
        ub_in = (
            mx.contiguous(up_bias)
            if up_bias is not None
            else mx.zeros((num_e, d_ff), dtype=x.dtype)
        )
    else:
        gb_in = _cached_dummy_vec(x.dtype)
        ub_in = _cached_dummy_vec(x.dtype)

    k_u4 = k_dim // 32
    lpr = int(lpr_override) if lpr_override is not None else _choose_lpr_u4(k_u4, max_lpr=8)
    rpsg = 32 // lpr
    eff_tg = int(tg) if tg is not None else 128
    nsg = eff_tg // 32
    eff_u = int(unroll_n) if unroll_n is not None else (2 if d_ff >= 256 else 1)
    rows_per_tg = nsg * rpsg * eff_u
    n_tg_x = (d_ff + rows_per_tg - 1) // rows_per_tg

    # Single-barrier SRAM preload for D <= 3072 (5.6 KB FP16 / 12 KB FP32); tiled 1024 beyond
    if x.dtype != mx.float32 and k_dim <= 3072:
        tile_d = 1024 if k_dim <= 1024 else (2048 if k_dim <= 2048 else 3072)
    else:
        tile_d = 1024

    params = _cached_u32_params((d_ff, k_dim, top_k))
    h_2d = _moe_gather_qmm_glu_kernel(
        inputs=[x_2d, eids_1d, w_gate, s_gate, b_gate, w_up, s_up, b_up, gb_in, ub_in, params],
        template=[
            ("TX", x.dtype),
            ("TSB", s_gate.dtype),
            ("TB", gb_in.dtype),
            ("G", group_size),
            ("TG", eff_tg),
            ("UNROLL_N", eff_u),
            ("LANES_PER_ROW", lpr),
            ("TILE_D", tile_d),
            ("ACT_ID", act_id),
            ("HAS_BIAS", has_bias),
        ],
        grid=(n_tg_x * eff_tg, m_tot * top_k, 1),
        threadgroup=(eff_tg, 1, 1),
        output_shapes=[(m_tot * top_k, d_ff)],
        output_dtypes=[x.dtype],
    )[0]
    return h_2d.reshape(out_shape)


# ---------------------------------------------------------------------------
# 3. Fused Weighted Down-Projection & K-Expert Reduction
#    (`metal_moe_gather_qmm_down_reduce`)
# ---------------------------------------------------------------------------

_MOE_GATHER_QMM_DOWN_REDUCE_PRELOAD_SOURCE = """
    constexpr uint NSG = TG / 32u;
    constexpr uint LPR = LANES_PER_ROW;
    constexpr uint RPSG = 32u / LPR;
    constexpr uint U4_PER_G = G / 32u;

    threadgroup TH h_sh[MAX_KH];

    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint r_in_sg = lane / LPR;
    uint lk = lane & (LPR - 1u);

    uint row0 = (threadgroup_position_in_grid.x * NSG + sg) * (RPSG * UNROLL_N) + r_in_sg;
    uint m = threadgroup_position_in_grid.y;

    uint d_out = params[0];
    uint d_ff  = params[1];
    uint top_k = params[2];
    uint k_groups = d_ff / G;
    uint k_u4 = k_groups * U4_PER_G;

    uint total_h = top_k * d_ff;
    const device TH* hm_base = h_mid + size_t(m) * size_t(total_h);
    for (uint i = tid; i < total_h; i += TG) {
        h_sh[i] = hm_base[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_acc[UNROLL_N];
    #pragma unroll
    for (uint u = 0u; u < UNROLL_N; u++) total_acc[u] = 0.0f;

    const device uint4* wd4_all = (const device uint4*)w_down;
    size_t expert_w_stride = size_t(d_out) * size_t(k_u4);
    size_t expert_sb_stride = size_t(d_out) * size_t(k_groups);

    for (uint k = 0u; k < top_k; k++) {
        uint e = expert_ids[size_t(m) * size_t(top_k) + size_t(k)];
        float wt = float(expert_weights[size_t(m) * size_t(top_k) + size_t(k)]);
        const device uint4* wd4 = wd4_all + size_t(e) * expert_w_stride;
        const device TSB* sd_e  = s_down  + size_t(e) * expert_sb_stride;
        const device TSB* bd_e  = b_down  + size_t(e) * expert_sb_stride;
        const threadgroup TH* hk_sh = h_sh + size_t(k) * size_t(d_ff);

        float acc_k[UNROLL_N];
        #pragma unroll
        for (uint u = 0u; u < UNROLL_N; u++) acc_k[u] = 0.0f;

        for (uint ku = lk; ku < k_u4; ku += LPR) {
            uint g = ku / U4_PER_G;
            const threadgroup TH* hp = hk_sh + ku * 32u;

            float2 x04[4], x15[4], x26[4], x37[4];
            float2 xs = float2(0.0f);
            #pragma unroll
            for (uint j = 0u; j < 4u; j++) {
                uint b = j * 8u;
                float2 a = float2(float(hp[b + 0u]), float(hp[b + 4u]));
                float2 c = float2(float(hp[b + 1u]), float(hp[b + 5u]));
                float2 d = float2(float(hp[b + 2u]), float(hp[b + 6u]));
                float2 f = float2(float(hp[b + 3u]), float(hp[b + 7u]));
                x04[j] = a; x15[j] = c; x26[j] = d; x37[j] = f;
                xs += (a + c) + (d + f);
            }
            float xsum = xs.x + xs.y;

            #pragma unroll
            for (uint u = 0u; u < UNROLL_N; u++) {
                uint row = row0 + u * RPSG;
                if (row < d_out) {
                    uint4 wv = wd4[size_t(row) * size_t(k_u4) + size_t(ku)];
                    float2 dq = float2(0.0f);
                    uint ws[4] = {wv.x, wv.y, wv.z, wv.w};
                    #pragma unroll
                    for (uint j = 0u; j < 4u; j++) {
                        dq = sg_q4_dot8_f32(ws[j], x04[j], x15[j], x26[j], x37[j], dq);
                    }
                    size_t sb = size_t(row) * size_t(k_groups) + size_t(g);
                    float sc = float(sd_e[sb]);
                    float bi = float(bd_e[sb]);
                    acc_k[u] = metal::fma(sc, dq.x + dq.y, metal::fma(bi, xsum, acc_k[u]));
                }
            }
        }

        #pragma unroll
        for (uint u = 0u; u < UNROLL_N; u++) {
            total_acc[u] = metal::fma(wt, acc_k[u], total_acc[u]);
            if (HAS_BIAS && lk == 0u) {
                uint row = row0 + u * RPSG;
                if (row < d_out) {
                    total_acc[u] = metal::fma(
                        wt, float(down_bias[size_t(e) * size_t(d_out) + size_t(row)]), total_acc[u]
                    );
                }
            }
        }
    }

    #pragma unroll
    for (uint u = 0u; u < UNROLL_N; u++) {
        float v = total_acc[u];
        if (LPR >= 2u)  v += simd_shuffle_xor(v, ushort(1));
        if (LPR >= 4u)  v += simd_shuffle_xor(v, ushort(2));
        if (LPR >= 8u)  v += simd_shuffle_xor(v, ushort(4));
        if (LPR >= 16u) v += simd_shuffle_xor(v, ushort(8));
        if (LPR >= 32u) v += simd_shuffle_xor(v, ushort(16));
        uint row = row0 + u * RPSG;
        if (lk == 0u && row < d_out) {
            size_t out_off = size_t(m) * size_t(d_out) + size_t(row);
            if (HAS_RES) {
                v += float(shared_residual[out_off]);
            }
            out[out_off] = static_cast<TH>(v);
        }
    }
"""

_moe_gather_qmm_down_reduce_preload_kernel = mx.fast.metal_kernel(
    name="sg_moe_gather_qmm_down_reduce_preload",
    input_names=[
        "h_mid",
        "expert_ids",
        "expert_weights",
        "w_down",
        "s_down",
        "b_down",
        "down_bias",
        "shared_residual",
        "params",
    ],
    output_names=["out"],
    source=_MOE_GATHER_QMM_DOWN_REDUCE_PRELOAD_SOURCE,
    header=_MOE_COMMON_HEADER,
    ensure_row_contiguous=True,
)

_MOE_GATHER_QMM_DOWN_REDUCE_TILED_SOURCE = """
    constexpr uint NSG = TG / 32u;
    constexpr uint LPR = LANES_PER_ROW;
    constexpr uint RPSG = 32u / LPR;
    constexpr uint U4_PER_G = G / 32u;
    constexpr uint TILE_G = (G == 64) ? 16u : 8u;

    threadgroup float h_sh[TILE_G * G];

    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint r_in_sg = lane / LPR;
    uint lk = lane & (LPR - 1u);

    uint row0 = (threadgroup_position_in_grid.x * NSG + sg) * (RPSG * UNROLL_N) + r_in_sg;
    uint m = threadgroup_position_in_grid.y;

    uint d_out = params[0];
    uint d_ff  = params[1];
    uint top_k = params[2];
    uint k_groups = d_ff / G;
    uint k_u4 = k_groups * U4_PER_G;

    float total_acc[UNROLL_N];
    #pragma unroll
    for (uint u = 0u; u < UNROLL_N; u++) total_acc[u] = 0.0f;

    const device uint4* wd4_all = (const device uint4*)w_down;
    size_t expert_w_stride = size_t(d_out) * size_t(k_u4);
    size_t expert_sb_stride = size_t(d_out) * size_t(k_groups);

    for (uint k = 0u; k < top_k; k++) {
        uint e = expert_ids[size_t(m) * size_t(top_k) + size_t(k)];
        float wt = float(expert_weights[size_t(m) * size_t(top_k) + size_t(k)]);
        const device uint4* wd4 = wd4_all + size_t(e) * expert_w_stride;
        const device TSB* sd_e  = s_down  + size_t(e) * expert_sb_stride;
        const device TSB* bd_e  = b_down  + size_t(e) * expert_sb_stride;
        const device TH* hk_dev = h_mid   + (size_t(m) * size_t(top_k) + size_t(k)) * size_t(d_ff);

        float acc_k[UNROLL_N];
        #pragma unroll
        for (uint u = 0u; u < UNROLL_N; u++) acc_k[u] = 0.0f;

        for (uint g0 = 0u; g0 < k_groups; g0 += TILE_G) {
            uint g_len = metal::min(TILE_G, k_groups - g0);
            uint k_len = g_len * G;
            uint k_off = g0 * G;
            for (uint i = tid; i < k_len; i += TG) {
                h_sh[i] = float(hk_dev[k_off + i]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint u4_len = g_len * U4_PER_G;
            uint u4_off = g0 * U4_PER_G;
            for (uint lu = lk; lu < u4_len; lu += LPR) {
                uint ku = u4_off + lu;
                uint g  = ku / U4_PER_G;
                const threadgroup float* hp = h_sh + lu * 32u;

                float2 x04[4], x15[4], x26[4], x37[4];
                float2 xs = float2(0.0f);
                #pragma unroll
                for (uint j = 0u; j < 4u; j++) {
                    uint b = j * 8u;
                    float2 a = float2(hp[b + 0u], hp[b + 4u]);
                    float2 c = float2(hp[b + 1u], hp[b + 5u]);
                    float2 d = float2(hp[b + 2u], hp[b + 6u]);
                    float2 f = float2(hp[b + 3u], hp[b + 7u]);
                    x04[j] = a; x15[j] = c; x26[j] = d; x37[j] = f;
                    xs += (a + c) + (d + f);
                }
                float xsum = xs.x + xs.y;

                #pragma unroll
                for (uint u = 0u; u < UNROLL_N; u++) {
                    uint row = row0 + u * RPSG;
                    if (row < d_out) {
                        uint4 wv = wd4[size_t(row) * size_t(k_u4) + size_t(ku)];
                        float2 dq = float2(0.0f);
                        uint ws[4] = {wv.x, wv.y, wv.z, wv.w};
                        #pragma unroll
                        for (uint j = 0u; j < 4u; j++) {
                            dq = sg_q4_dot8_f32(ws[j], x04[j], x15[j], x26[j], x37[j], dq);
                        }
                        size_t sb = size_t(row) * size_t(k_groups) + size_t(g);
                        float sc = float(sd_e[sb]);
                        float bi = float(bd_e[sb]);
                        acc_k[u] = metal::fma(sc, dq.x + dq.y, metal::fma(bi, xsum, acc_k[u]));
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma unroll
        for (uint u = 0u; u < UNROLL_N; u++) {
            total_acc[u] = metal::fma(wt, acc_k[u], total_acc[u]);
            if (HAS_BIAS && lk == 0u) {
                uint row = row0 + u * RPSG;
                if (row < d_out) {
                    total_acc[u] = metal::fma(
                        wt, float(down_bias[size_t(e) * size_t(d_out) + size_t(row)]), total_acc[u]
                    );
                }
            }
        }
    }

    #pragma unroll
    for (uint u = 0u; u < UNROLL_N; u++) {
        float v = total_acc[u];
        if (LPR >= 2u)  v += simd_shuffle_xor(v, ushort(1));
        if (LPR >= 4u)  v += simd_shuffle_xor(v, ushort(2));
        if (LPR >= 8u)  v += simd_shuffle_xor(v, ushort(4));
        if (LPR >= 16u) v += simd_shuffle_xor(v, ushort(8));
        if (LPR >= 32u) v += simd_shuffle_xor(v, ushort(16));
        uint row = row0 + u * RPSG;
        if (lk == 0u && row < d_out) {
            size_t out_off = size_t(m) * size_t(d_out) + size_t(row);
            if (HAS_RES) {
                v += float(shared_residual[out_off]);
            }
            out[out_off] = static_cast<TH>(v);
        }
    }
"""

_moe_gather_qmm_down_reduce_tiled_kernel = mx.fast.metal_kernel(
    name="sg_moe_gather_qmm_down_reduce_tiled",
    input_names=[
        "h_mid",
        "expert_ids",
        "expert_weights",
        "w_down",
        "s_down",
        "b_down",
        "down_bias",
        "shared_residual",
        "params",
    ],
    output_names=["out"],
    source=_MOE_GATHER_QMM_DOWN_REDUCE_TILED_SOURCE,
    header=_MOE_COMMON_HEADER,
    ensure_row_contiguous=True,
)


def metal_moe_gather_qmm_down_reduce(
    h_mid: mx.array,
    expert_ids: mx.array,
    expert_weights: mx.array,
    w_down: mx.array,
    s_down: mx.array,
    b_down: mx.array,
    *,
    group_size: int = 64,
    down_bias: mx.array | None = None,
    shared_residual: mx.array | None = None,
    tg: int | None = None,
    unroll_n: int | None = None,
    lpr_override: int | None = None,
) -> mx.array:
    """Fused weighted Down-Projection + K-expert reduction directly into `[..., D]`.

    Eliminates the `[..., K, D]` intermediate buffer, separate weighted-sum kernel, and
    separate residual-add kernel. Accumulates across all `K` experts in FP32 registers with
    a single SIMD reduction per output row.
    """
    if h_mid.ndim < 2:
        raise ValueError(f"h_mid must have shape (..., K, d_ff), got {h_mid.shape}")
    orig_lead = h_mid.shape[:-2]
    top_k = int(h_mid.shape[-2])
    d_ff = int(h_mid.shape[-1])
    if expert_ids.shape != (*orig_lead, top_k) or expert_weights.shape != (*orig_lead, top_k):
        raise ValueError(
            f"expert_ids {expert_ids.shape} and expert_weights {expert_weights.shape} "
            f"must match {(*orig_lead, top_k)}"
        )
    _, d_out, _ = _validate_expert_q4_weights(
        w_down, s_down, b_down, d_ff, group_size, label="w_down"
    )
    m_tot = h_mid.size // (top_k * d_ff)
    out_shape = (*orig_lead, d_out)
    if m_tot == 0 or top_k == 0 or d_out == 0:
        return mx.zeros(out_shape, dtype=h_mid.dtype)

    h_3d = mx.contiguous(h_mid.reshape(m_tot, top_k, d_ff))
    eids_2d = mx.contiguous(
        expert_ids.reshape(m_tot, top_k).astype(mx.uint32)
        if expert_ids.dtype != mx.uint32
        else expert_ids.reshape(m_tot, top_k)
    )
    ewts_2d = mx.contiguous(expert_weights.reshape(m_tot, top_k))

    has_bias = down_bias is not None
    db_in = mx.contiguous(down_bias) if has_bias else _cached_dummy_vec(h_mid.dtype)
    has_res = shared_residual is not None
    if has_res:
        assert shared_residual is not None
        if shared_residual.shape != out_shape:
            raise ValueError(
                f"shared_residual shape {shared_residual.shape} != expected {out_shape}"
            )
        res_in = mx.contiguous(shared_residual.reshape(m_tot, d_out))
    else:
        res_in = _cached_dummy_vec(h_mid.dtype)

    k_u4 = d_ff // 32
    if lpr_override is not None:
        lpr = int(lpr_override)
    else:
        lpr = 8 if k_u4 >= 16 else _choose_lpr_u4(k_u4, max_lpr=8)
    rpsg = 32 // lpr
    eff_tg = int(tg) if tg is not None else 128
    nsg = eff_tg // 32
    eff_u = int(unroll_n) if unroll_n is not None else (2 if d_out >= 1024 else 1)
    rows_per_tg = nsg * rpsg * eff_u
    n_tg_x = (d_out + rows_per_tg - 1) // rows_per_tg

    params = _cached_u32_params((d_out, d_ff, top_k))
    total_kh = top_k * d_ff
    use_preload = h_mid.dtype != mx.float32 and total_kh <= 8192

    if use_preload:
        max_kh = 2048 if total_kh <= 2048 else (4096 if total_kh <= 4096 else (6144 if total_kh <= 6144 else 8192))
        y_2d = _moe_gather_qmm_down_reduce_preload_kernel(
            inputs=[h_3d, eids_2d, ewts_2d, w_down, s_down, b_down, db_in, res_in, params],
            template=[
                ("TH", h_mid.dtype),
                ("TW", ewts_2d.dtype),
                ("TSB", s_down.dtype),
                ("TB", db_in.dtype),
                ("TR", res_in.dtype),
                ("G", group_size),
                ("TG", eff_tg),
                ("UNROLL_N", eff_u),
                ("LANES_PER_ROW", lpr),
                ("MAX_KH", max_kh),
                ("HAS_BIAS", has_bias),
                ("HAS_RES", has_res),
            ],
            grid=(n_tg_x * eff_tg, m_tot, 1),
            threadgroup=(eff_tg, 1, 1),
            output_shapes=[(m_tot, d_out)],
            output_dtypes=[h_mid.dtype],
        )[0]
    else:
        y_2d = _moe_gather_qmm_down_reduce_tiled_kernel(
            inputs=[h_3d, eids_2d, ewts_2d, w_down, s_down, b_down, db_in, res_in, params],
            template=[
                ("TH", h_mid.dtype),
                ("TW", ewts_2d.dtype),
                ("TSB", s_down.dtype),
                ("TB", db_in.dtype),
                ("TR", res_in.dtype),
                ("G", group_size),
                ("TG", eff_tg),
                ("UNROLL_N", eff_u),
                ("LANES_PER_ROW", lpr),
                ("HAS_BIAS", has_bias),
                ("HAS_RES", has_res),
            ],
            grid=(n_tg_x * eff_tg, m_tot, 1),
            threadgroup=(eff_tg, 1, 1),
            output_shapes=[(m_tot, d_out)],
            output_dtypes=[h_mid.dtype],
        )[0]
    return y_2d.reshape(out_shape)


# ---------------------------------------------------------------------------
# 4. Expert-Shared M = 2..8+ Speculative Verify Grouping
#    (GPU CSR Bucketing + Zero-Spill Grouped Gate+Up+GLU + Grouped Down-Reduce)
# ---------------------------------------------------------------------------

_MOE_BUILD_BUCKETS_SOURCE = """
    constexpr uint TG = 256u;
    constexpr uint NSG = 8u;

    uint tid  = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg   = simdgroup_index_in_threadgroup;

    uint num_pairs   = params[0];
    uint top_k       = params[1];
    uint num_experts = params[2];
    uint max_buckets = params[3];

    threadgroup atomic_uint counts[MAX_E];
    threadgroup uint local_pos[MAX_P];
    threadgroup uint b_id[MAX_E];
    threadgroup uint e_start[MAX_E];
    threadgroup uint sg_cnt[NSG];
    threadgroup uint sg_has[NSG];

    for (uint e = tid; e < num_experts; e += TG) {
        atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint p = tid; p < num_pairs; p += TG) {
        uint e = expert_ids[p];
        local_pos[p] = atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint running_c = 0u;
    uint running_h = 0u;
    for (uint e0 = 0u; e0 < num_experts; e0 += TG) {
        uint e = e0 + tid;
        uint c = (e < num_experts) ? atomic_load_explicit(&counts[e], memory_order_relaxed) : 0u;
        uint h = (c > 0u) ? 1u : 0u;

        uint c_pre = simd_prefix_exclusive_sum(c);
        uint h_pre = simd_prefix_exclusive_sum(h);
        if (lane == 31u) {
            sg_cnt[sg] = c_pre + c;
            sg_has[sg] = h_pre + h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            uint sc = (lane < NSG) ? sg_cnt[lane] : 0u;
            uint sh = (lane < NSG) ? sg_has[lane] : 0u;
            uint sc_pre = simd_prefix_exclusive_sum(sc);
            uint sh_pre = simd_prefix_exclusive_sum(sh);
            if (lane < NSG) {
                sg_cnt[lane] = sc_pre;
                sg_has[lane] = sh_pre;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (e < num_experts) {
            e_start[e] = running_c + sg_cnt[sg] + c_pre;
            b_id[e]    = running_h + sg_has[sg] + h_pre;
        }
        if (e0 + TG < num_experts) {
            uint chunk_c = sg_cnt[NSG - 1u] + simd_broadcast(c_pre + c, ushort(31));
            uint chunk_h = sg_has[NSG - 1u] + simd_broadcast(h_pre + h, ushort(31));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == NSG - 1u && lane == 0u) {
                sg_cnt[0] = chunk_c;
                sg_has[0] = chunk_h;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            running_c += sg_cnt[0];
            running_h += sg_has[0];
        }
    }

    for (uint b = tid; b < max_buckets; b += TG) {
        bucket_expert[b] = 0xFFFFFFFFu;
        bucket_start[b]  = 0u;
        bucket_count[b]  = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = tid; e < num_experts; e += TG) {
        uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
        if (c > 0u) {
            uint b = b_id[e];
            bucket_expert[b] = e;
            bucket_start[b]  = e_start[e];
            bucket_count[b]  = c;
        }
    }

    for (uint p = tid; p < num_pairs; p += TG) {
        uint e = expert_ids[p];
        uint dst = e_start[e] + local_pos[p];
        sorted_tokens[dst]  = p / top_k;
        sorted_slots[dst]   = p;
        sorted_weights[dst] = float(expert_weights[p]);
    }
"""

_moe_build_buckets_kernel = mx.fast.metal_kernel(
    name="sg_moe_build_expert_buckets_v2",
    input_names=["expert_ids", "expert_weights", "params"],
    output_names=[
        "bucket_expert",
        "bucket_start",
        "bucket_count",
        "sorted_tokens",
        "sorted_slots",
        "sorted_weights",
    ],
    source=_MOE_BUILD_BUCKETS_SOURCE,
    ensure_row_contiguous=True,
)


@dataclass(frozen=True)
class ExpertBucketIndex:
    """Compact GPU CSR expert-token bucket table (zero CPU sync)."""

    bucket_expert: mx.array   # [max_buckets] uint32 (0xFFFFFFFF if unused)
    bucket_start: mx.array    # [max_buckets] uint32
    bucket_count: mx.array    # [max_buckets] uint32 (0 if unused)
    sorted_tokens: mx.array   # [M * K] uint32
    sorted_slots: mx.array    # [M * K] uint32 (flat m * K + k)
    sorted_weights: mx.array  # [M * K] float32
    num_tokens: int
    top_k: int
    max_buckets: int


def metal_moe_build_expert_buckets(
    expert_ids: mx.array,
    expert_weights: mx.array,
    num_experts: int,
) -> ExpertBucketIndex:
    """Group `(token, slot)` assignments by `expert_id` into compact GPU CSR buckets.

    Runs in a single Metal threadgroup with ZERO CPU synchronization and deterministic
    ascending `expert_id` bucket ordering for DRAM row-buffer locality.
    """
    if expert_ids.ndim < 1:
        raise ValueError("expert_ids must have at least 1 dimension (..., K)")
    top_k = int(expert_ids.shape[-1])
    num_pairs = int(expert_ids.size)
    num_tokens = num_pairs // top_k if top_k > 0 else 0
    max_buckets = min(int(num_experts), num_pairs)

    if num_pairs == 0:
        z_u32 = mx.zeros((0,), dtype=mx.uint32)
        z_f32 = mx.zeros((0,), dtype=mx.float32)
        return ExpertBucketIndex(z_u32, z_u32, z_u32, z_u32, z_u32, z_f32, 0, top_k, 0)

    eids_1d = mx.contiguous(
        expert_ids.reshape(num_pairs).astype(mx.uint32)
        if expert_ids.dtype != mx.uint32
        else expert_ids.reshape(num_pairs)
    )
    ewts_1d = mx.contiguous(expert_weights.reshape(num_pairs))

    if num_experts > 512 or num_pairs > 512:
        raise ValueError(
            f"GPU 1-TG bucketing supports num_experts <= 512 and M*K <= 512 "
            f"(got E={num_experts}, M*K={num_pairs})"
        )

    max_e = 64 if num_experts <= 64 else (128 if num_experts <= 128 else (256 if num_experts <= 256 else 512))
    max_p = 64 if num_pairs <= 64 else (128 if num_pairs <= 128 else (256 if num_pairs <= 256 else 512))
    params = _cached_u32_params((num_pairs, top_k, int(num_experts), max_buckets))

    b_exp, b_start, b_cnt, s_tok, s_slot, s_wt = _moe_build_buckets_kernel(
        inputs=[eids_1d, ewts_1d, params],
        template=[
            ("TW", ewts_1d.dtype),
            ("MAX_E", max_e),
            ("MAX_P", max_p),
        ],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[
            (max_buckets,),
            (max_buckets,),
            (max_buckets,),
            (num_pairs,),
            (num_pairs,),
            (num_pairs,),
        ],
        output_dtypes=[
            mx.uint32,
            mx.uint32,
            mx.uint32,
            mx.uint32,
            mx.uint32,
            mx.float32,
        ],
    )
    return ExpertBucketIndex(
        bucket_expert=b_exp,
        bucket_start=b_start,
        bucket_count=b_cnt,
        sorted_tokens=s_tok,
        sorted_slots=s_slot,
        sorted_weights=s_wt,
        num_tokens=num_tokens,
        top_k=top_k,
        max_buckets=max_buckets,
    )


# Zero-Spill Expert-Shared Grouped Gate+Up 4-Bit QMM + GLU (`M = 2..8+`)
# Dispatches compile-time specialized `sg_grouped_glu_chunk<MB>` (`MB in {1,2,3,4,8}`),
# eliminating 100% of dynamic-index register stack spills while keeping SRAM <= 4-8 KB!
_MOE_GROUPED_QMM_GLU_SOURCE = """
    constexpr uint NSG = TG / 32u;
    constexpr uint LPR = LANES_PER_ROW;
    constexpr uint RPSG = 32u / LPR;
    constexpr uint U4_PER_G = G / 32u;
    constexpr uint M_CHUNK = 8u;
    constexpr uint TILE_U4 = 8u; // 256 elements/token: 4 KB FP16 / 8 KB FP32 for 8 tokens!

    uint b_idx = threadgroup_position_in_grid.y;
    uint cnt = bucket_count[b_idx];
    if (cnt == 0u) return;

    uint e = bucket_expert[b_idx];
    uint b_start = bucket_start[b_idx];

    threadgroup TX   x_sh[M_CHUNK * TILE_U4 * 32u];
    threadgroup uint tok_sh[M_CHUNK];
    threadgroup uint slot_sh[M_CHUNK];

    uint tid  = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg   = simdgroup_index_in_threadgroup;
    uint r_in_sg = lane / LPR;
    uint lk = lane & (LPR - 1u);

    uint row = (threadgroup_position_in_grid.x * NSG + sg) * RPSG + r_in_sg;

    uint d_ff  = params[0];
    uint k_dim = params[1];
    uint k_groups = k_dim / G;
    uint k_u4 = k_groups * U4_PER_G;

    const device uint4* wg4 = (const device uint4*)w_gate + size_t(e) * size_t(d_ff) * size_t(k_u4);
    const device uint4* wu4 = (const device uint4*)w_up   + size_t(e) * size_t(d_ff) * size_t(k_u4);
    const device TSB* sg_e  = s_gate + size_t(e) * size_t(d_ff) * size_t(k_groups);
    const device TSB* bg_e  = b_gate + size_t(e) * size_t(d_ff) * size_t(k_groups);
    const device TSB* su_e  = s_up   + size_t(e) * size_t(d_ff) * size_t(k_groups);
    const device TSB* bu_e  = b_up   + size_t(e) * size_t(d_ff) * size_t(k_groups);

    float gb_val = (HAS_BIAS && row < d_ff) ? float(gate_bias[size_t(e) * size_t(d_ff) + size_t(row)]) : 0.0f;
    float ub_val = (HAS_BIAS && row < d_ff) ? float(up_bias[size_t(e) * size_t(d_ff) + size_t(row)]) : 0.0f;

    for (uint j0 = 0u; j0 < cnt; j0 += M_CHUNK) {
        uint m_c = metal::min(M_CHUNK, cnt - j0);
        if (tid < m_c) {
            tok_sh[tid]  = sorted_tokens[b_start + j0 + tid];
            slot_sh[tid] = sorted_slots[b_start + j0 + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (m_c == 1u) {
            sg_grouped_glu_chunk<1u, TG, LPR, G, TILE_U4, ACT_ID, HAS_BIAS>(
                m_c, row, d_ff, k_dim, k_u4, k_groups, tid, lk, gb_val, ub_val,
                tok_sh, slot_sh, x_sh, x, wg4, wu4, sg_e, bg_e, su_e, bu_e, h_mid
            );
        } else if (m_c == 2u) {
            sg_grouped_glu_chunk<2u, TG, LPR, G, TILE_U4, ACT_ID, HAS_BIAS>(
                m_c, row, d_ff, k_dim, k_u4, k_groups, tid, lk, gb_val, ub_val,
                tok_sh, slot_sh, x_sh, x, wg4, wu4, sg_e, bg_e, su_e, bu_e, h_mid
            );
        } else if (m_c == 3u) {
            sg_grouped_glu_chunk<3u, TG, LPR, G, TILE_U4, ACT_ID, HAS_BIAS>(
                m_c, row, d_ff, k_dim, k_u4, k_groups, tid, lk, gb_val, ub_val,
                tok_sh, slot_sh, x_sh, x, wg4, wu4, sg_e, bg_e, su_e, bu_e, h_mid
            );
        } else if (m_c == 4u) {
            sg_grouped_glu_chunk<4u, TG, LPR, G, TILE_U4, ACT_ID, HAS_BIAS>(
                m_c, row, d_ff, k_dim, k_u4, k_groups, tid, lk, gb_val, ub_val,
                tok_sh, slot_sh, x_sh, x, wg4, wu4, sg_e, bg_e, su_e, bu_e, h_mid
            );
        } else {
            sg_grouped_glu_chunk<8u, TG, LPR, G, TILE_U4, ACT_ID, HAS_BIAS>(
                m_c, row, d_ff, k_dim, k_u4, k_groups, tid, lk, gb_val, ub_val,
                tok_sh, slot_sh, x_sh, x, wg4, wu4, sg_e, bg_e, su_e, bu_e, h_mid
            );
        }
        if (j0 + M_CHUNK < cnt) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
"""

_moe_grouped_qmm_glu_kernel = mx.fast.metal_kernel(
    name="sg_moe_grouped_qmm_glu_v2",
    input_names=[
        "x",
        "bucket_expert",
        "bucket_start",
        "bucket_count",
        "sorted_tokens",
        "sorted_slots",
        "w_gate",
        "s_gate",
        "b_gate",
        "w_up",
        "s_up",
        "b_up",
        "gate_bias",
        "up_bias",
        "params",
    ],
    output_names=["h_mid"],
    source=_MOE_GROUPED_QMM_GLU_SOURCE,
    header=_MOE_COMMON_HEADER,
    ensure_row_contiguous=True,
)


def metal_moe_grouped_qmm_glu(
    x: mx.array,
    buckets: ExpertBucketIndex,
    w_gate: mx.array,
    s_gate: mx.array,
    b_gate: mx.array,
    w_up: mx.array,
    s_up: mx.array,
    b_up: mx.array,
    *,
    group_size: int = 64,
    activation: ActivationType = "swiglu",
    gate_bias: mx.array | None = None,
    up_bias: mx.array | None = None,
    tg: int | None = None,
    lpr_override: int | None = None,
) -> mx.array:
    """Expert-shared grouped Gate+Up 4-bit QMM + SwiGLU/GeGLU (`M = 2..8+`).

    Streams each unique active expert's `W_gate[e]` and `W_up[e]` weights ONCE from DRAM
    across all tokens sharing expert `e` using zero-spill register-unrolled chunks.
    """
    orig_lead = x.shape[:-1]
    k_dim = int(x.shape[-1])
    num_e, d_ff, _ = _validate_expert_q4_weights(
        w_gate, s_gate, b_gate, k_dim, group_size, label="w_gate"
    )
    num_e_u, d_ff_u, _ = _validate_expert_q4_weights(
        w_up, s_up, b_up, k_dim, group_size, label="w_up"
    )
    if num_e != num_e_u or d_ff != d_ff_u:
        raise ValueError(f"w_gate {(num_e, d_ff)} and w_up {(num_e_u, d_ff_u)} shape mismatch")
    act_id = _activation_to_id(activation)

    m_tot = buckets.num_tokens
    top_k = buckets.top_k
    out_shape = (*orig_lead, top_k, d_ff)
    if m_tot == 0 or top_k == 0 or d_ff == 0 or buckets.max_buckets == 0:
        return mx.zeros(out_shape, dtype=x.dtype)

    x_2d = mx.contiguous(x.reshape(m_tot, k_dim))
    has_bias = gate_bias is not None or up_bias is not None
    if has_bias:
        gb_in = (
            mx.contiguous(gate_bias)
            if gate_bias is not None
            else mx.zeros((num_e, d_ff), dtype=x.dtype)
        )
        ub_in = (
            mx.contiguous(up_bias)
            if up_bias is not None
            else mx.zeros((num_e, d_ff), dtype=x.dtype)
        )
    else:
        gb_in = _cached_dummy_vec(x.dtype)
        ub_in = _cached_dummy_vec(x.dtype)

    k_u4 = k_dim // 32
    lpr = int(lpr_override) if lpr_override is not None else _choose_lpr_u4(k_u4, max_lpr=8)
    rpsg = 32 // lpr
    eff_tg = int(tg) if tg is not None else 128
    nsg = eff_tg // 32
    rows_per_tg = nsg * rpsg
    n_tg_x = (d_ff + rows_per_tg - 1) // rows_per_tg

    params = _cached_u32_params((d_ff, k_dim))
    h_2d = _moe_grouped_qmm_glu_kernel(
        inputs=[
            x_2d,
            buckets.bucket_expert,
            buckets.bucket_start,
            buckets.bucket_count,
            buckets.sorted_tokens,
            buckets.sorted_slots,
            w_gate,
            s_gate,
            b_gate,
            w_up,
            s_up,
            b_up,
            gb_in,
            ub_in,
            params,
        ],
        template=[
            ("TX", x.dtype),
            ("TSB", s_gate.dtype),
            ("TB", gb_in.dtype),
            ("G", group_size),
            ("TG", eff_tg),
            ("LANES_PER_ROW", lpr),
            ("ACT_ID", act_id),
            ("HAS_BIAS", has_bias),
        ],
        grid=(n_tg_x * eff_tg, buckets.max_buckets, 1),
        threadgroup=(eff_tg, 1, 1),
        output_shapes=[(m_tot * top_k, d_ff)],
        output_dtypes=[x.dtype],
    )[0]
    return h_2d.reshape(out_shape)


# Zero-Spill Expert-Shared Grouped Weighted Down-Projection + Reduction (`M = 2..8+`)
_MOE_GROUPED_DOWN_REDUCE_SOURCE = """
    constexpr uint NSG = TG / 32u;
    constexpr uint LPR = LANES_PER_ROW;
    constexpr uint RPSG = 32u / LPR;
    constexpr uint U4_PER_G = G / 32u;
    constexpr uint M_CHUNK = 8u;
    constexpr uint TILE_U4 = 8u; // 256 elements/token: 4 KB FP16 / 8 KB FP32 for 8 tokens!

    uint b_idx = threadgroup_position_in_grid.y;
    uint cnt = bucket_count[b_idx];
    if (cnt == 0u) return;

    uint e = bucket_expert[b_idx];
    uint b_start = bucket_start[b_idx];

    threadgroup TH    h_sh[M_CHUNK * TILE_U4 * 32u];
    threadgroup uint  tok_sh[M_CHUNK];
    threadgroup uint  slot_sh[M_CHUNK];
    threadgroup float wt_sh[M_CHUNK];

    uint tid  = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg   = simdgroup_index_in_threadgroup;
    uint r_in_sg = lane / LPR;
    uint lk = lane & (LPR - 1u);

    uint row = (threadgroup_position_in_grid.x * NSG + sg) * RPSG + r_in_sg;

    uint d_out = params[0];
    uint d_ff  = params[1];
    uint top_k = params[2];
    uint k_groups = d_ff / G;
    uint k_u4 = k_groups * U4_PER_G;

    const device uint4* wd4 = (const device uint4*)w_down + size_t(e) * size_t(d_out) * size_t(k_u4);
    const device TSB* sd_e  = s_down + size_t(e) * size_t(d_out) * size_t(k_groups);
    const device TSB* bd_e  = b_down + size_t(e) * size_t(d_out) * size_t(k_groups);
    device atomic_float* ao = (device atomic_float*)out_f32;

    float db_val = (HAS_BIAS && row < d_out) ? float(down_bias[size_t(e) * size_t(d_out) + size_t(row)]) : 0.0f;

    for (uint j0 = 0u; j0 < cnt; j0 += M_CHUNK) {
        uint m_c = metal::min(M_CHUNK, cnt - j0);
        if (tid < m_c) {
            tok_sh[tid]  = sorted_tokens[b_start + j0 + tid];
            slot_sh[tid] = sorted_slots[b_start + j0 + tid];
            wt_sh[tid]   = sorted_weights[b_start + j0 + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (m_c == 1u) {
            sg_grouped_down_chunk<1u, TG, LPR, G, TILE_U4, HAS_BIAS, HAS_RES>(
                m_c, row, d_out, d_ff, top_k, k_u4, k_groups, tid, lk, db_val,
                tok_sh, slot_sh, wt_sh, h_sh, h_mid, wd4, sd_e, bd_e, shared_residual, ao
            );
        } else if (m_c == 2u) {
            sg_grouped_down_chunk<2u, TG, LPR, G, TILE_U4, HAS_BIAS, HAS_RES>(
                m_c, row, d_out, d_ff, top_k, k_u4, k_groups, tid, lk, db_val,
                tok_sh, slot_sh, wt_sh, h_sh, h_mid, wd4, sd_e, bd_e, shared_residual, ao
            );
        } else if (m_c == 3u) {
            sg_grouped_down_chunk<3u, TG, LPR, G, TILE_U4, HAS_BIAS, HAS_RES>(
                m_c, row, d_out, d_ff, top_k, k_u4, k_groups, tid, lk, db_val,
                tok_sh, slot_sh, wt_sh, h_sh, h_mid, wd4, sd_e, bd_e, shared_residual, ao
            );
        } else if (m_c == 4u) {
            sg_grouped_down_chunk<4u, TG, LPR, G, TILE_U4, HAS_BIAS, HAS_RES>(
                m_c, row, d_out, d_ff, top_k, k_u4, k_groups, tid, lk, db_val,
                tok_sh, slot_sh, wt_sh, h_sh, h_mid, wd4, sd_e, bd_e, shared_residual, ao
            );
        } else {
            sg_grouped_down_chunk<8u, TG, LPR, G, TILE_U4, HAS_BIAS, HAS_RES>(
                m_c, row, d_out, d_ff, top_k, k_u4, k_groups, tid, lk, db_val,
                tok_sh, slot_sh, wt_sh, h_sh, h_mid, wd4, sd_e, bd_e, shared_residual, ao
            );
        }
        if (j0 + M_CHUNK < cnt) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
"""

_moe_grouped_down_reduce_kernel = mx.fast.metal_kernel(
    name="sg_moe_grouped_down_reduce_v2",
    input_names=[
        "h_mid",
        "bucket_expert",
        "bucket_start",
        "bucket_count",
        "sorted_tokens",
        "sorted_slots",
        "sorted_weights",
        "w_down",
        "s_down",
        "b_down",
        "down_bias",
        "shared_residual",
        "params",
    ],
    output_names=["out_f32"],
    source=_MOE_GROUPED_DOWN_REDUCE_SOURCE,
    header=_MOE_COMMON_HEADER,
    atomic_outputs=True,
    ensure_row_contiguous=True,
)


def metal_moe_grouped_down_reduce(
    h_mid: mx.array,
    buckets: ExpertBucketIndex,
    w_down: mx.array,
    s_down: mx.array,
    b_down: mx.array,
    *,
    group_size: int = 64,
    down_bias: mx.array | None = None,
    shared_residual: mx.array | None = None,
    tg: int | None = None,
    lpr_override: int | None = None,
) -> mx.array:
    """Expert-shared grouped weighted Down-Projection + K-expert reduction (`M = 2..8+`).

    Streams each unique active expert's `W_down[e]` ONCE from DRAM across all tokens routed
    to `e` using zero-spill register-unrolled chunks, scales by router weights, fuses
    optional `+ shared_residual` once per token, and accumulates into `[..., D]`.
    """
    if h_mid.ndim < 2:
        raise ValueError(f"h_mid must have shape (..., K, d_ff), got {h_mid.shape}")
    orig_lead = h_mid.shape[:-2]
    top_k = int(h_mid.shape[-2])
    d_ff = int(h_mid.shape[-1])
    _, d_out, _ = _validate_expert_q4_weights(
        w_down, s_down, b_down, d_ff, group_size, label="w_down"
    )
    m_tot = buckets.num_tokens
    out_shape = (*orig_lead, d_out)
    if m_tot == 0 or top_k == 0 or d_out == 0 or buckets.max_buckets == 0:
        return mx.zeros(out_shape, dtype=h_mid.dtype)

    h_2d = mx.contiguous(h_mid.reshape(m_tot * top_k, d_ff))
    has_bias = down_bias is not None
    db_in = mx.contiguous(down_bias) if has_bias else _cached_dummy_vec(h_mid.dtype)
    has_res = shared_residual is not None
    if has_res:
        assert shared_residual is not None
        if shared_residual.shape != out_shape:
            raise ValueError(
                f"shared_residual shape {shared_residual.shape} != expected {out_shape}"
            )
        res_in = mx.contiguous(shared_residual.reshape(m_tot, d_out))
    else:
        res_in = _cached_dummy_vec(h_mid.dtype)

    k_u4 = d_ff // 32
    lpr = int(lpr_override) if lpr_override is not None else (8 if k_u4 >= 16 else _choose_lpr_u4(k_u4, max_lpr=8))
    rpsg = 32 // lpr
    eff_tg = int(tg) if tg is not None else 128
    nsg = eff_tg // 32
    rows_per_tg = nsg * rpsg
    n_tg_x = (d_out + rows_per_tg - 1) // rows_per_tg

    params = _cached_u32_params((d_out, d_ff, top_k))
    y_f32 = _moe_grouped_down_reduce_kernel(
        inputs=[
            h_2d,
            buckets.bucket_expert,
            buckets.bucket_start,
            buckets.bucket_count,
            buckets.sorted_tokens,
            buckets.sorted_slots,
            buckets.sorted_weights,
            w_down,
            s_down,
            b_down,
            db_in,
            res_in,
            params,
        ],
        template=[
            ("TH", h_mid.dtype),
            ("TSB", s_down.dtype),
            ("TB", db_in.dtype),
            ("TR", res_in.dtype),
            ("G", group_size),
            ("TG", eff_tg),
            ("LANES_PER_ROW", lpr),
            ("HAS_BIAS", has_bias),
            ("HAS_RES", has_res),
        ],
        grid=(n_tg_x * eff_tg, buckets.max_buckets, 1),
        threadgroup=(eff_tg, 1, 1),
        output_shapes=[(m_tot, d_out)],
        output_dtypes=[mx.float32],
        init_value=0,
    )[0]
    y_out = y_f32 if h_mid.dtype == mx.float32 else y_f32.astype(h_mid.dtype)
    return y_out.reshape(out_shape)


# ---------------------------------------------------------------------------
# 5. Drop-In `FusedMoEBlock(nn.Module)` & `convert_switch_glu_to_fused_moe`
# ---------------------------------------------------------------------------


class FusedMoEBlock(nn.Module):
    """Drop-in Fused 4-Bit MoE Block (Gemma-4 GeGLU & Qwen4 SwiGLU).

    Zero-copy compatible with native MLX affine 4-bit `QuantizedSwitchLinear` weights.
    Automatically dispatches:
      - `M == 1`: 3-kernel zero-atomic fused path (`router` -> `gather_qmm_glu` -> `down_reduce`)
      - `M >= 2`: expert-shared GPU CSR bucketed path (`router` -> `buckets` -> `grouped_glu`
        -> `grouped_down_reduce`) streaming each active expert's weights ONCE from DRAM!
    """

    def __init__(
        self,
        *,
        w_gate: mx.array,
        s_gate: mx.array,
        b_gate: mx.array,
        w_up: mx.array,
        s_up: mx.array,
        b_up: mx.array,
        w_down: mx.array,
        s_down: mx.array,
        b_down: mx.array,
        group_size: int = 64,
        activation: ActivationType = "swiglu",
        top_k: int = 8,
        router_weight: mx.array | None = None,
        softmax_mode: SoftmaxMode = "post_topk",
        norm_topk_prob: bool = True,
        router_norm_w: mx.array | None = None,
        router_norm_eps: float = 1e-6,
        router_per_expert_scale: mx.array | None = None,
        gate_bias: mx.array | None = None,
        up_bias: mx.array | None = None,
        down_bias: mx.array | None = None,
        shared_mlp: nn.Module | None = None,
        dispatch_mode: DispatchMode = "auto",
    ) -> None:
        super().__init__()
        self.num_experts = int(w_gate.shape[0])
        self.hidden_dims = int(w_gate.shape[1])
        self.input_dims = int(w_gate.shape[2]) * 8
        self.group_size = int(group_size)
        self.activation: ActivationType = activation
        self.top_k = int(top_k)
        self.softmax_mode: SoftmaxMode = softmax_mode
        self.norm_topk_prob = bool(norm_topk_prob)
        self.router_norm_eps = float(router_norm_eps)
        self.dispatch_mode: DispatchMode = dispatch_mode

        _validate_expert_q4_weights(w_gate, s_gate, b_gate, self.input_dims, self.group_size, "w_gate")
        _validate_expert_q4_weights(w_up, s_up, b_up, self.input_dims, self.group_size, "w_up")
        _, d_out, _ = _validate_expert_q4_weights(
            w_down, s_down, b_down, self.hidden_dims, self.group_size, "w_down"
        )
        if d_out != self.input_dims:
            raise ValueError(f"w_down out_dim {d_out} != input_dims {self.input_dims}")

        self.w_gate = w_gate
        self.s_gate = s_gate
        self.b_gate = b_gate
        self.w_up = w_up
        self.s_up = s_up
        self.b_up = b_up
        self.w_down = w_down
        self.s_down = s_down
        self.b_down = b_down

        if gate_bias is not None:
            self.gate_bias = gate_bias
        if up_bias is not None:
            self.up_bias = up_bias
        if down_bias is not None:
            self.down_bias = down_bias
        if router_weight is not None:
            self.router_weight = router_weight
        if router_norm_w is not None:
            self.router_norm_w = router_norm_w
        if router_per_expert_scale is not None:
            self.router_per_expert_scale = router_per_expert_scale
        if shared_mlp is not None:
            self.shared_mlp = shared_mlp

    def route(self, x: mx.array) -> tuple[mx.array, mx.array]:
        """Run the single-launch fused Top-K router."""
        rw = self.get("router_weight")
        if rw is None:
            raise ValueError("FusedMoEBlock has no router_weight configured")
        return metal_fused_topk_router(
            x,
            rw,
            top_k=self.top_k,
            softmax_mode=self.softmax_mode,
            norm_topk_prob=self.norm_topk_prob,
            norm_w=self.get("router_norm_w"),
            norm_eps=self.router_norm_eps,
            per_expert_scale=self.get("router_per_expert_scale"),
            weights_dtype=x.dtype,
        )

    def forward_unreduced(self, x: mx.array, expert_ids: mx.array) -> mx.array:
        """Drop-in `SwitchGLU(x, indices)` equivalent returning unreduced `[..., K, D]`."""
        h_mid = metal_moe_gather_qmm_glu(
            x,
            expert_ids,
            self.w_gate,
            self.s_gate,
            self.b_gate,
            self.w_up,
            self.s_up,
            self.b_up,
            group_size=self.group_size,
            activation=self.activation,
            gate_bias=self.get("gate_bias"),
            up_bias=self.get("up_bias"),
        )
        y = mx.gather_qmm(
            mx.expand_dims(h_mid, -2),
            self.w_down,
            self.s_down,
            self.b_down,
            rhs_indices=expert_ids,
            transpose=True,
            group_size=self.group_size,
            bits=4,
            mode="affine",
        ).squeeze(-2)
        db = self.get("down_bias")
        if db is not None:
            y = y + db[expert_ids]
        return y

    def __call__(
        self,
        x: mx.array,
        expert_ids: mx.array | None = None,
        expert_weights: mx.array | None = None,
        *,
        shared_residual: mx.array | None = None,
        dispatch_mode: DispatchMode | None = None,
    ) -> mx.array:
        """Execute fused MoE layer.

        Modes:
          1. `expert_ids is None`: runs fused Top-K router + fused GLU + fused down-reduce.
          2. `expert_ids` and `expert_weights` provided: runs fused GLU + fused down-reduce.
          3. `expert_ids` provided, `expert_weights is None`: `SwitchGLU`-compatible unreduced
             `[..., K, D]` output.
        """
        if expert_ids is not None and expert_weights is None:
            return self.forward_unreduced(x, expert_ids)

        if expert_ids is None:
            expert_ids, expert_weights = self.route(x)
        assert expert_weights is not None

        res = shared_residual
        s_mlp = self.get("shared_mlp")
        if res is None and s_mlp is not None:
            res = s_mlp(x)

        m_tot = x.size // self.input_dims
        top_k = int(expert_ids.shape[-1])
        mode = dispatch_mode if dispatch_mode is not None else self.dispatch_mode

        can_group = self.num_experts <= 512 and (m_tot * top_k) <= 512
        if mode == "grouped":
            if not can_group:
                raise ValueError(
                    f"Grouped mode requires E <= 512 and M*K <= 512 (got E={self.num_experts}, M*K={m_tot * top_k})"
                )
            use_grouped = True
        elif mode == "ungrouped":
            use_grouped = False
        elif mode == "auto":
            use_grouped = m_tot >= 2 and can_group
        else:
            raise ValueError(f"dispatch_mode must be 'auto', 'ungrouped', or 'grouped', got {mode!r}")

        gb = self.get("gate_bias")
        ub = self.get("up_bias")
        db = self.get("down_bias")

        if use_grouped:
            buckets = metal_moe_build_expert_buckets(
                expert_ids, expert_weights, num_experts=self.num_experts
            )
            h_mid = metal_moe_grouped_qmm_glu(
                x,
                buckets,
                self.w_gate,
                self.s_gate,
                self.b_gate,
                self.w_up,
                self.s_up,
                self.b_up,
                group_size=self.group_size,
                activation=self.activation,
                gate_bias=gb,
                up_bias=ub,
            )
            return metal_moe_grouped_down_reduce(
                h_mid,
                buckets,
                self.w_down,
                self.s_down,
                self.b_down,
                group_size=self.group_size,
                down_bias=db,
                shared_residual=res,
            )

        h_mid = metal_moe_gather_qmm_glu(
            x,
            expert_ids,
            self.w_gate,
            self.s_gate,
            self.b_gate,
            self.w_up,
            self.s_up,
            self.b_up,
            group_size=self.group_size,
            activation=self.activation,
            gate_bias=gb,
            up_bias=ub,
        )
        return metal_moe_gather_qmm_down_reduce(
            h_mid,
            expert_ids,
            expert_weights,
            self.w_down,
            self.s_down,
            self.b_down,
            group_size=self.group_size,
            down_bias=db,
            shared_residual=res,
        )


def _infer_activation_from_switch_glu(switch_mlp: Any) -> ActivationType:
    act = getattr(switch_mlp, "activation", None)
    if act is None:
        return "swiglu"
    name = type(act).__name__.lower()
    if "geglu" in name or "gelu" in name:
        return "geglu"
    if "swiglu" in name or "silu" in name:
        return "swiglu"
    fn_name = getattr(act, "__name__", "").lower()
    if "geglu" in fn_name or "gelu" in fn_name:
        return "geglu"
    return "swiglu"


def convert_switch_glu_to_fused_moe(
    switch_mlp: Any,
    *,
    activation: ActivationType | None = None,
    top_k: int = 8,
    router_weight: mx.array | None = None,
    softmax_mode: SoftmaxMode = "post_topk",
    norm_topk_prob: bool = True,
    router_norm_w: mx.array | None = None,
    router_norm_eps: float = 1e-6,
    router_per_expert_scale: mx.array | None = None,
    shared_mlp: nn.Module | None = None,
    dispatch_mode: DispatchMode = "auto",
) -> FusedMoEBlock:
    """Zero-copy convert an `mlx_lm.models.switch_layers.SwitchGLU` into a `FusedMoEBlock`.

    Requires 4-bit affine `QuantizedSwitchLinear` projections (`bits=4`, `group_size in {64, 128}`,
    `mode="affine"`). Directly aliases `weight`, `scales`, `biases`, and optional `bias` with
    ZERO extra GPU weight memory allocation.
    """
    for proj_name in ("gate_proj", "up_proj", "down_proj"):
        proj = getattr(switch_mlp, proj_name, None)
        if proj is None:
            raise TypeError(f"switch_mlp is missing required projection '{proj_name}'")
        bits = getattr(proj, "bits", None)
        mode = getattr(proj, "mode", None)
        gs = getattr(proj, "group_size", None)
        if bits != 4 or mode != "affine" or gs not in _SUPPORTED_GROUP_SIZES:
            raise ValueError(
                f"convert_switch_glu_to_fused_moe requires 4-bit affine QuantizedSwitchLinear "
                f"with group_size in {_SUPPORTED_GROUP_SIZES}; '{proj_name}' has "
                f"bits={bits}, mode={mode!r}, group_size={gs}"
            )

    gp = switch_mlp.gate_proj
    up = switch_mlp.up_proj
    dp = switch_mlp.down_proj
    if not (gp.group_size == up.group_size == dp.group_size):
        raise ValueError(
            f"Mismatched group sizes across projections: "
            f"gate={gp.group_size}, up={up.group_size}, down={dp.group_size}"
        )

    eff_act = activation if activation is not None else _infer_activation_from_switch_glu(switch_mlp)
    return FusedMoEBlock(
        w_gate=gp.weight,
        s_gate=gp.scales,
        b_gate=gp.biases,
        w_up=up.weight,
        s_up=up.scales,
        b_up=up.biases,
        w_down=dp.weight,
        s_down=dp.scales,
        b_down=dp.biases,
        group_size=int(gp.group_size),
        activation=eff_act,
        top_k=top_k,
        router_weight=router_weight,
        softmax_mode=softmax_mode,
        norm_topk_prob=norm_topk_prob,
        router_norm_w=router_norm_w,
        router_norm_eps=router_norm_eps,
        router_per_expert_scale=router_per_expert_scale,
        gate_bias=gp.get("bias") if hasattr(gp, "get") else getattr(gp, "bias", None),
        up_bias=up.get("bias") if hasattr(up, "get") else getattr(up, "bias", None),
        down_bias=dp.get("bias") if hasattr(dp, "get") else getattr(dp, "bias", None),
        shared_mlp=shared_mlp,
        dispatch_mode=dispatch_mode,
    )
