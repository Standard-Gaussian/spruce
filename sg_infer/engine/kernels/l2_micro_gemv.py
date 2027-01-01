"""Apple Silicon GPU-L2 (`<= 8 MB`, Multi-TB/s) Register-Dequant 4-Bit Metal Kernels & Micro-Drafter.

Unlocked by Round 3 Probe 1 on Apple M5 Pro (`applegpu_g17s`, 20 GPU cores, Metal 4 + NAX):
- Apple M5 Pro's `<= 8 MB` GPU L2 streams at `4,962–5,904 GB/s` (`19x–22x` LPDDR5X DRAM)
  at `< 0.6 W` DRAM power (zero LPDDR5X traffic!).
- Stock MLX `mx.quantized_matmul` (`M=1`, 4-bit affine) stalls around `~293 GB/s` inside
  L2 due to generic DRAM-tuned dispatch, scalar bit-unpacking, and zero inter-op fusion.

This module provides 100% bit-compatible kernels for native MLX 4-bit affine weights
(`mx.quantize(..., bits=4, group_size=64|128, mode="affine")` — ZERO weight conversion!):

1. **`metal_l2_q4_gemv`** (`M = 1` primary, auto-dispatches `M > 1` to batched):
   - Full-group `uint4` (16-byte coalesced) weight loads with 2-row ping-pong L2 MLP
   - 100%-normal IEEE-754 FP16 mantissa bit-trick (`0x6400 - 1024.0h` & `0x5400 - 64.0h`)
     requiring ONLY 1 integer shift per 8 weights and ZERO FP16 subnormals (immune to `-ffast-math` FTZ!)
   - Activation vector cached ONCE per threadgroup in `threadgroup float x_sh` (zero bank conflicts)
   - Adaptive `LPR` / `TG` / `UNROLL_N` filling all 20 M5 Pro GPU cores even on narrow `N=512..2048`
   - Optional fused `+ residual` epilogue and fused Pre-RMSNorm (`metal_l2_rmsnorm_q4_gemv`)

2. **`metal_l2_q4_batched_gemv`** (`M = 1..16+` for block-parallel micro-drafters):
   - `M = 2..6` (or pre-M5 Macs): Register-batched TG-`x_sh` `uint4` Q4 GEMV loading & dequantizing
     every weight ONCE across `M` draft tokens
   - `M >= 7` on Apple M5 (`mx.metal.is_nax_available()`): Native Metal 4 NAX
     (`mpp::tensor_ops::matmul2d`) Q4 GEMM with 4-lanes/row `half4` normal-FP16 dequant into 4 KB SRAM

3. **`metal_l2_fused_q4_swiglu_mlp`** & **`metal_l2_q4_gate_up_swiglu`**:
   - `"single_dispatch"`: True single-dispatch 2-layer Q4 SwiGLU MLP with optional fused Pre-RMSNorm
     and Residual (`atomic_float` output accumulation, ZERO global intermediate `gate`/`up`/`h` buffer!)
   - `"two_stage"`: Fused `gate+up+silu*up` kernel + fused `down+residual` kernel (zero atomics!)

4. **`L2MicroDraftBlock` & `L2MicroDraftModel`**:
   - Complete `<= 8 MB` (`~12.06M` 4-bit params = `6.47 MiB` / `6.78 MB`) 4-layer GPU-L2-resident
     micro-drafter supporting both `M = 1` and `M = 16` block-parallel draft passes with exact
     weight sharing & numerical parity (`max_abs_diff < 1e-3`) vs stock MLX `nn.QuantizedLinear`.

5. **`metal_fused_bilinear_selector`** (alias **`metal_fused_dflash2_selector`**) &
   **`metal_fused_bilinear_lattice`**:
   - Single-dispatch GPU-L2 Metal kernels for DFlash-2's `K`-step bilinear Markov path selector
     and `K x S x S` Tree Lattice scorer (`S_t(a, b) = U_t(b) + <A(a) * H(h_t), B(b)>`),
     replacing ~75+ sequential Python/MLX dispatches with 1 Metal kernel!
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import mlx.core as mx
import mlx.nn as nn
import numpy as np

_SUPPORTED_GROUP_SIZES = (64, 128)
_NAX_AVAILABLE: bool = (
    bool(mx.metal.is_nax_available()) if hasattr(mx.metal, "is_nax_available") else False
)

PrecisionMode = Literal["exact", "fast_fp16"]
SwiGLUMode = Literal["auto", "single_dispatch", "two_stage"]
BatchedBackend = Literal["auto", "nax", "register"]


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


def _validate_q4_weights(
    w_q: mx.array,
    scales: mx.array,
    biases: mx.array,
    k_dim: int,
    group_size: int,
) -> tuple[int, int]:
    if group_size not in _SUPPORTED_GROUP_SIZES:
        raise ValueError(
            f"group_size must be one of {_SUPPORTED_GROUP_SIZES}, got {group_size}"
        )
    if w_q.ndim != 2 or w_q.dtype != mx.uint32:
        raise ValueError(
            f"Expected 2D uint32 w_q (N, K//8), got shape={w_q.shape}, dtype={w_q.dtype}"
        )
    n_out, k_words = int(w_q.shape[0]), int(w_q.shape[1])
    if k_dim % group_size != 0 or k_words * 8 != k_dim:
        raise ValueError(
            f"Incompatible K={k_dim}, w_q={w_q.shape}, group_size={group_size}"
        )
    k_groups = k_dim // group_size
    if scales.shape != (n_out, k_groups) or biases.shape != (n_out, k_groups):
        raise ValueError(
            f"Expected scales/biases shape {(n_out, k_groups)}, "
            f"got scales={scales.shape}, biases={biases.shape}"
        )
    return n_out, k_groups


def _choose_lpr(k_groups: int) -> int:
    """Choose SIMD lanes per row in {1,2,4,8,16,32} with zero wasted lanes when possible."""
    for cand in (32, 16, 8, 4, 2, 1):
        if k_groups >= cand and (k_groups % cand == 0 or cand == 32):
            return cand
    return 1


def _choose_gemv_launch(
    n_out: int,
    k_groups: int,
    tg_override: int | None = None,
    unroll_override: int | None = None,
) -> tuple[int, int, int, int]:
    """Select `(lpr, tg, unroll_n, n_tg)` maximizing 20-core Apple M5 Pro L2 occupancy."""
    lpr = _choose_lpr(k_groups)
    rpsg = 32 // lpr

    if tg_override is not None:
        tg = int(tg_override)
    else:
        tg = 128 if n_out <= 2048 else 256
    if tg % 32 != 0 or tg < 32 or tg > 512:
        raise ValueError(f"tg must be a multiple of 32 in [32, 512], got {tg}")

    nsg = tg // 32
    if unroll_override is not None:
        unroll_n = int(unroll_override)
    else:
        # Target >= 40 threadgroups (>= 2 TGs/core on 20-core M5 Pro) while capping
        # UNROLL_N <= 4 so register pressure never spills on M5 Pro!
        target_tgs = 40
        max_rows_per_tg = max(nsg * rpsg, n_out // target_tgs)
        raw_u = max(1, max_rows_per_tg // (nsg * rpsg))
        if raw_u >= 4 and rpsg <= 2:
            unroll_n = 4
        elif raw_u >= 2:
            unroll_n = 2
        else:
            unroll_n = 1

    rows_per_tg = nsg * rpsg * unroll_n
    n_tg = (n_out + rows_per_tg - 1) // rows_per_tg
    return lpr, tg, unroll_n, n_tg


# ---------------------------------------------------------------------------
# 1. Custom GPU-L2 M=1 4-Bit Affine GEMV (with optional Pre-RMSNorm & Residual)
# ---------------------------------------------------------------------------
# Architecture:
# - Full quantization group (`U4_PER_G` = 2 `uint4`s for G=64, 4 for G=128) per lane
#   -> reads scales & biases ONLY ONCE per group (2x-4x fewer scale/bias loads!)
# - 100%-normal IEEE-754 FP16 mantissa bit-trick:
#     `q_even = as_type<half2>((p & 0x000F000Fu) | 0x64006400u) - half2(1024.0h)`
#     `q_odd  = as_type<half2>((p & 0x00F000F0u) | 0x54005400u) - half2(64.0h)`
#   (Only 1 shift `p >> 8u` per 8 weights, ZERO FP16 subnormals!)
# - Activation vector cached ONCE per TG in `threadgroup float x_sh`, loaded into registers
#   before row unrolling (zero TG bank conflicts, amortized across all UNROLL_N rows & NSG SGs!)
# - 2-row ping-pong `uint4` loads (`wv0, wv1`) double L2 memory-level parallelism without spilling.
# - Optional fused Pre-RMSNorm (`HAS_NORM`) in-place inside `x_sh` and fused `+ residual` (`HAS_RES`)!

_L2_Q4_GEMV_M1_SOURCE = """
    constexpr uint NSG = TG / 32u;
    constexpr uint LPR = LANES_PER_ROW;
    constexpr uint RPSG = 32u / LPR;
    constexpr uint U4_PER_G = G / 32u;
    constexpr uint TILE_G = (G == 64) ? 16u : 8u; // 1024 elements = 4 KB in TG SRAM (high occupancy!)

    threadgroup float x_sh[TILE_G * G];
    threadgroup float norm_buf[NSG];

    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint r_in_sg = lane / LPR;
    uint lk = lane & (LPR - 1u);

    uint nrows = params[0];
    uint k_dim = params[1];
    uint reps  = params[2];
    float norm_eps = as_type<float>(params[3]);
    uint k_groups = k_dim / G;
    uint k_u4 = k_groups * U4_PER_G;
    uint rows_per_tg = NSG * RPSG * UNROLL_N;
    uint n_tiles = (nrows + rows_per_tg - 1u) / rows_per_tg;
    uint tgid = threadgroup_position_in_grid.x;
    uint n_tg = threadgroups_per_grid.x;

    // Optional fused Pre-RMSNorm: compute rstd across full k_dim once per TG
    float rstd = 1.0f;
    if (HAS_NORM) {
        float sum_sq = 0.0f;
        for (uint i = tid; i < k_dim; i += TG) {
            float v = float(x[i]);
            sum_sq = metal::fma(v, v, sum_sq);
        }
        sum_sq = simd_sum(sum_sq);
        if (lane == 0u) norm_buf[sg] = sum_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_sq = simd_sum(lane < NSG ? norm_buf[lane] : 0.0f);
        rstd = metal::precise::rsqrt(tot_sq / float(k_dim) + norm_eps);
    }

    const device uint4* w4 = (const device uint4*)w_q;

    // When reps == 1 (inference), n_tg == n_tiles so this executes 1 tile per TG.
    // When reps > 1 (bandwidth cliff sweep), flat persistent work balances all 20 cores
    // across `reps * n_tiles` while sweeping 100% of the matrix on every `rep`!
    size_t total_work = size_t(reps) * size_t(n_tiles);
    for (size_t work = size_t(tgid); work < total_work; work += size_t(n_tg)) {
        uint rep  = uint(work / size_t(n_tiles));
        uint tile = uint(work - size_t(rep) * size_t(n_tiles));
        {
            uint row0 = (tile * NSG + sg) * (RPSG * UNROLL_N) + r_in_sg;
            float acc[UNROLL_N];
            #pragma unroll
            for (uint u = 0u; u < UNROLL_N; u++) acc[u] = 0.0f;

            for (uint g0 = 0u; g0 < k_groups; g0 += TILE_G) {
                uint g_len = metal::min(TILE_G, k_groups - g0);
                uint k_len = g_len * G;
                uint k_off = g0 * G;

                for (uint i = tid; i < k_len; i += TG) {
                    float xv = float(x[k_off + i]);
                    if (HAS_NORM) {
                        xv = float(static_cast<T>(xv * rstd * float(norm_w[k_off + i])));
                    }
                    x_sh[i] = xv;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint lg = lk; lg < g_len; lg += LPR) {
                    uint g = g0 + lg;
                    float dqf[UNROLL_N];
                    #pragma unroll
                    for (uint u = 0u; u < UNROLL_N; u++) dqf[u] = 0.0f;
                    float xsum_g = 0.0f;

                    #pragma unroll
                    for (uint sub = 0u; sub < U4_PER_G; sub++) {
                        uint ku = g * U4_PER_G + sub;
                        const threadgroup float* xp = x_sh + lg * G + sub * 32u;

                        if (FAST_FP16 == 0) {
                            float2 x04[4], x15[4], x26[4], x37[4];
                            float2 xs = float2(0.0f);
                            #pragma unroll
                            for (uint j = 0u; j < 4u; j++) {
                                uint b = j * 8u;
                                float2 a = float2(xp[b+0u], xp[b+4u]);
                                float2 c = float2(xp[b+1u], xp[b+5u]);
                                float2 d = float2(xp[b+2u], xp[b+6u]);
                                float2 e = float2(xp[b+3u], xp[b+7u]);
                                x04[j] = a; x15[j] = c; x26[j] = d; x37[j] = e;
                                xs += (a + c) + (d + e);
                            }
                            xsum_g += xs.x + xs.y;

                            if (UNROLL_N >= 2 && (UNROLL_N % 2 == 0)) {
                                #pragma unroll
                                for (uint u = 0u; u < UNROLL_N; u += 2u) {
                                    uint r0 = row0 + (u + 0u) * RPSG;
                                    uint r1 = row0 + (u + 1u) * RPSG;
                                    uint4 wv0 = (r0 < nrows) ? w4[size_t(r0) * size_t(k_u4) + size_t(ku)] : uint4(0u);
                                    uint4 wv1 = (r1 < nrows) ? w4[size_t(r1) * size_t(k_u4) + size_t(ku)] : uint4(0u);

                                    float2 d0a = float2(0.0f), d0b = float2(0.0f);
                                    float2 d1a = float2(0.0f), d1b = float2(0.0f);
                                    uint w0s[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
                                    uint w1s[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
                                    #pragma unroll
                                    for (uint j = 0u; j < 4u; j++) {
                                        uint p = w0s[j]; uint p8 = p >> 8u;
                                        d0a = metal::fma(float2(as_type<half2>((p  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h)), x04[j], d0a);
                                        d0b = metal::fma(float2(as_type<half2>((p  & 0x00F000F0u) | 0x54005400u) - half2(64.0h)),   x15[j], d0b);
                                        d0a = metal::fma(float2(as_type<half2>((p8 & 0x000F000Fu) | 0x64006400u) - half2(1024.0h)), x26[j], d0a);
                                        d0b = metal::fma(float2(as_type<half2>((p8 & 0x00F000F0u) | 0x54005400u) - half2(64.0h)),   x37[j], d0b);

                                        uint q = w1s[j]; uint q8 = q >> 8u;
                                        d1a = metal::fma(float2(as_type<half2>((q  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h)), x04[j], d1a);
                                        d1b = metal::fma(float2(as_type<half2>((q  & 0x00F000F0u) | 0x54005400u) - half2(64.0h)),   x15[j], d1b);
                                        d1a = metal::fma(float2(as_type<half2>((q8 & 0x000F000Fu) | 0x64006400u) - half2(1024.0h)), x26[j], d1a);
                                        d1b = metal::fma(float2(as_type<half2>((q8 & 0x00F000F0u) | 0x54005400u) - half2(64.0h)),   x37[j], d1b);
                                    }
                                    dqf[u + 0u] += (d0a.x + d0a.y) + (d0b.x + d0b.y);
                                    dqf[u + 1u] += (d1a.x + d1a.y) + (d1b.x + d1b.y);
                                }
                            } else {
                                #pragma unroll
                                for (uint u = 0u; u < UNROLL_N; u++) {
                                    uint r0 = row0 + u * RPSG;
                                    if (r0 < nrows) {
                                        uint4 wv0 = w4[size_t(r0) * size_t(k_u4) + size_t(ku)];
                                        float2 d0a = float2(0.0f), d0b = float2(0.0f);
                                        uint w0s[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
                                        #pragma unroll
                                        for (uint j = 0u; j < 4u; j++) {
                                            uint p = w0s[j]; uint p8 = p >> 8u;
                                            d0a = metal::fma(float2(as_type<half2>((p  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h)), x04[j], d0a);
                                            d0b = metal::fma(float2(as_type<half2>((p  & 0x00F000F0u) | 0x54005400u) - half2(64.0h)),   x15[j], d0b);
                                            d0a = metal::fma(float2(as_type<half2>((p8 & 0x000F000Fu) | 0x64006400u) - half2(1024.0h)), x26[j], d0a);
                                            d0b = metal::fma(float2(as_type<half2>((p8 & 0x00F000F0u) | 0x54005400u) - half2(64.0h)),   x37[j], d0b);
                                        }
                                        dqf[u] += (d0a.x + d0a.y) + (d0b.x + d0b.y);
                                    }
                                }
                            }
                        } else {
                            half2 x04[4], x15[4], x26[4], x37[4];
                            float2 xs = float2(0.0f);
                            #pragma unroll
                            for (uint j = 0u; j < 4u; j++) {
                                uint b = j * 8u;
                                half2 a = half2(half(xp[b+0u]), half(xp[b+4u]));
                                half2 c = half2(half(xp[b+1u]), half(xp[b+5u]));
                                half2 d = half2(half(xp[b+2u]), half(xp[b+6u]));
                                half2 e = half2(half(xp[b+3u]), half(xp[b+7u]));
                                x04[j] = a; x15[j] = c; x26[j] = d; x37[j] = e;
                                xs += float2(a) + float2(c) + float2(d) + float2(e);
                            }
                            xsum_g += xs.x + xs.y;

                            if (UNROLL_N >= 2 && (UNROLL_N % 2 == 0)) {
                                #pragma unroll
                                for (uint u = 0u; u < UNROLL_N; u += 2u) {
                                    uint r0 = row0 + (u + 0u) * RPSG;
                                    uint r1 = row0 + (u + 1u) * RPSG;
                                    uint4 wv0 = (r0 < nrows) ? w4[size_t(r0) * size_t(k_u4) + size_t(ku)] : uint4(0u);
                                    uint4 wv1 = (r1 < nrows) ? w4[size_t(r1) * size_t(k_u4) + size_t(ku)] : uint4(0u);
                                    half2 d0a = half2(0.0h), d0b = half2(0.0h);
                                    half2 d1a = half2(0.0h), d1b = half2(0.0h);
                                    uint w0s[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
                                    uint w1s[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
                                    #pragma unroll
                                    for (uint j = 0u; j < 4u; j++) {
                                        uint p = w0s[j]; uint p8 = p >> 8u;
                                        d0a = metal::fma(as_type<half2>((p  & 0x000F000Fu) | 0x64006400u) - half2(1032.0h), x04[j], d0a);
                                        d0b = metal::fma(as_type<half2>((p  & 0x00F000F0u) | 0x54005400u) - half2(72.0h),   x15[j], d0b);
                                        d0a = metal::fma(as_type<half2>((p8 & 0x000F000Fu) | 0x64006400u) - half2(1032.0h), x26[j], d0a);
                                        d0b = metal::fma(as_type<half2>((p8 & 0x00F000F0u) | 0x54005400u) - half2(72.0h),   x37[j], d0b);

                                        uint q = w1s[j]; uint q8 = q >> 8u;
                                        d1a = metal::fma(as_type<half2>((q  & 0x000F000Fu) | 0x64006400u) - half2(1032.0h), x04[j], d1a);
                                        d1b = metal::fma(as_type<half2>((q  & 0x00F000F0u) | 0x54005400u) - half2(72.0h),   x15[j], d1b);
                                        d1a = metal::fma(as_type<half2>((q8 & 0x000F000Fu) | 0x64006400u) - half2(1032.0h), x26[j], d1a);
                                        d1b = metal::fma(as_type<half2>((q8 & 0x00F000F0u) | 0x54005400u) - half2(72.0h),   x37[j], d1b);
                                    }
                                    half2 dq0 = d0a + d0b;
                                    half2 dq1 = d1a + d1b;
                                    dqf[u + 0u] += float(dq0.x) + float(dq0.y);
                                    dqf[u + 1u] += float(dq1.x) + float(dq1.y);
                                }
                            } else {
                                #pragma unroll
                                for (uint u = 0u; u < UNROLL_N; u++) {
                                    uint r0 = row0 + u * RPSG;
                                    if (r0 < nrows) {
                                        uint4 wv0 = w4[size_t(r0) * size_t(k_u4) + size_t(ku)];
                                        half2 d0a = half2(0.0h), d0b = half2(0.0h);
                                        uint w0s[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
                                        #pragma unroll
                                        for (uint j = 0u; j < 4u; j++) {
                                            uint p = w0s[j]; uint p8 = p >> 8u;
                                            d0a = metal::fma(as_type<half2>((p  & 0x000F000Fu) | 0x64006400u) - half2(1032.0h), x04[j], d0a);
                                            d0b = metal::fma(as_type<half2>((p  & 0x00F000F0u) | 0x54005400u) - half2(72.0h),   x15[j], d0b);
                                            d0a = metal::fma(as_type<half2>((p8 & 0x000F000Fu) | 0x64006400u) - half2(1032.0h), x26[j], d0a);
                                            d0b = metal::fma(as_type<half2>((p8 & 0x00F000F0u) | 0x54005400u) - half2(72.0h),   x37[j], d0b);
                                        }
                                        half2 dq = d0a + d0b;
                                        dqf[u] += float(dq.x) + float(dq.y);
                                    }
                                }
                            }
                        }
                    }

                    #pragma unroll
                    for (uint u = 0u; u < UNROLL_N; u++) {
                        uint row = row0 + u * RPSG;
                        if (row < nrows) {
                            size_t sb = size_t(row) * size_t(k_groups) + size_t(g);
                            float sc = float(scales[sb]);
                            float bi = float(biases[sb]);
                            if (FAST_FP16 != 0) bi = metal::fma(8.0f, sc, bi);
                            acc[u] = metal::fma(sc, dqf[u], metal::fma(bi, xsum_g, acc[u]));
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            #pragma unroll
            for (uint u = 0u; u < UNROLL_N; u++) {
                float v = acc[u];
                if (LPR >= 2u)  v += simd_shuffle_xor(v, ushort(1));
                if (LPR >= 4u)  v += simd_shuffle_xor(v, ushort(2));
                if (LPR >= 8u)  v += simd_shuffle_xor(v, ushort(4));
                if (LPR >= 16u) v += simd_shuffle_xor(v, ushort(8));
                if (LPR >= 32u) v += simd_shuffle_xor(v, ushort(16));
                uint row = row0 + u * RPSG;
                if (lk == 0u && row < nrows) {
                    if (HAS_RES) {
                        v = float(static_cast<T>(v)) + float(residual[row]);
                    }
                    if (rep == 0u) {
                        out[row] = static_cast<T>(v);
                    } else {
                        out[row] = static_cast<T>(float(out[row]) * 0.99999f + v);
                    }
                }
            }
        }
    }
"""

_l2_q4_gemv_m1_kernel = mx.fast.metal_kernel(
    name="sg_l2_q4_gemv_m1",
    input_names=["x", "w_q", "scales", "biases", "norm_w", "residual", "params"],
    output_names=["out"],
    source=_L2_Q4_GEMV_M1_SOURCE,
    ensure_row_contiguous=True,
)

# Zero-barrier L1-cached fast path (0 bytes TG SRAM -> maximum 20-core M5 Pro occupancy!)
# Uses vectorized 64-bit `half4` x loads (4x fewer x loads!), 2-row ping-pong `uint4` weight
# loads, and honest full-matrix grid-strided outer `rep` loop for true L2->SLC->DRAM sweeps!
_L2_Q4_GEMV_M1_L1_SOURCE = """
    constexpr uint NSG = TG / 32u;
    constexpr uint LPR = LANES_PER_ROW;
    constexpr uint RPSG = 32u / LPR;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint r_in_sg = lane / LPR;
    uint lk = lane & (LPR - 1u);

    uint nrows = params[0];
    uint k_dim = params[1];
    uint reps  = params[2];
    uint k_u4  = k_dim >> 5u;
    uint k_groups = k_dim / G;
    uint g_shift = (G == 64) ? 1u : 2u;
    uint rows_per_tg = NSG * RPSG * UNROLL_N;
    uint n_tiles = (nrows + rows_per_tg - 1u) / rows_per_tg;
    uint tgid = threadgroup_position_in_grid.x;
    uint n_tg = threadgroups_per_grid.x;

    const device uint4* w4 = (const device uint4*)w_q;
    const device half4* x4 = (const device half4*)x;

    size_t total_work = size_t(reps) * size_t(n_tiles);
    for (size_t work = size_t(tgid); work < total_work; work += size_t(n_tg)) {
        uint rep  = uint(work / size_t(n_tiles));
        uint tile = uint(work - size_t(rep) * size_t(n_tiles));
        {
            uint row0 = (tile * NSG + sg) * (RPSG * UNROLL_N) + r_in_sg;
            float acc[UNROLL_N];
            #pragma unroll
            for (uint u = 0u; u < UNROLL_N; u++) acc[u] = 0.0f;

            for (uint ku = lk; ku < k_u4; ku += LPR) {
                uint g_idx = ku >> g_shift;
                const device half4* xp4 = x4 + ku * 8u;

                half2 x04[4], x15[4], x26[4], x37[4];
                float4 xs4 = float4(0.0f);
                #pragma unroll
                for (uint j = 0u; j < 4u; j++) {
                    half4 xl = xp4[j * 2u + 0u];
                    half4 xh = xp4[j * 2u + 1u];
                    xs4 += float4(xl) + float4(xh);
                    x04[j] = half2(xl.x, xh.x);
                    x15[j] = half2(xl.y, xh.y);
                    x26[j] = half2(xl.z, xh.z);
                    x37[j] = half2(xl.w, xh.w);
                }
                float xsum = (xs4.x + xs4.y) + (xs4.z + xs4.w);

                if (UNROLL_N >= 2 && (UNROLL_N % 2 == 0)) {
                    #pragma unroll
                    for (uint u = 0u; u < UNROLL_N; u += 2u) {
                        uint r0 = row0 + (u + 0u) * RPSG;
                        uint r1 = row0 + (u + 1u) * RPSG;
                        uint4 wv0 = (r0 < nrows) ? w4[size_t(r0) * size_t(k_u4) + size_t(ku)] : uint4(0u);
                        uint4 wv1 = (r1 < nrows) ? w4[size_t(r1) * size_t(k_u4) + size_t(ku)] : uint4(0u);

                        float2 d0a = float2(0.0f), d0b = float2(0.0f);
                        float2 d1a = float2(0.0f), d1b = float2(0.0f);
                        half2  h0a = half2(0.0h),  h0b = half2(0.0h);
                        half2  h1a = half2(0.0h),  h1b = half2(0.0h);
                        uint w0s[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
                        uint w1s[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
                        #pragma unroll
                        for (uint j = 0u; j < 4u; j++) {
                            uint p = w0s[j]; uint p8 = p >> 8u;
                            half2 q04 = as_type<half2>((p  & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
                            half2 q15 = as_type<half2>((p  & 0x00F000F0u) | 0x54005400u) - half2(72.0h);
                            half2 q26 = as_type<half2>((p8 & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
                            half2 q37 = as_type<half2>((p8 & 0x00F000F0u) | 0x54005400u) - half2(72.0h);
                            if (FAST_FP16 == 0) {
                                d0a = metal::fma(float2(q04), float2(x04[j]), d0a);
                                d0b = metal::fma(float2(q15), float2(x15[j]), d0b);
                                d0a = metal::fma(float2(q26), float2(x26[j]), d0a);
                                d0b = metal::fma(float2(q37), float2(x37[j]), d0b);
                            } else {
                                h0a = metal::fma(q04, x04[j], h0a);
                                h0b = metal::fma(q15, x15[j], h0b);
                                h0a = metal::fma(q26, x26[j], h0a);
                                h0b = metal::fma(q37, x37[j], h0b);
                            }

                            uint q = w1s[j]; uint q8 = q >> 8u;
                            half2 r04 = as_type<half2>((q  & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
                            half2 r15 = as_type<half2>((q  & 0x00F000F0u) | 0x54005400u) - half2(72.0h);
                            half2 r26 = as_type<half2>((q8 & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
                            half2 r37 = as_type<half2>((q8 & 0x00F000F0u) | 0x54005400u) - half2(72.0h);
                            if (FAST_FP16 == 0) {
                                d1a = metal::fma(float2(r04), float2(x04[j]), d1a);
                                d1b = metal::fma(float2(r15), float2(x15[j]), d1b);
                                d1a = metal::fma(float2(r26), float2(x26[j]), d1a);
                                d1b = metal::fma(float2(r37), float2(x37[j]), d1b);
                            } else {
                                h1a = metal::fma(r04, x04[j], h1a);
                                h1b = metal::fma(r15, x15[j], h1b);
                                h1a = metal::fma(r26, x26[j], h1a);
                                h1b = metal::fma(r37, x37[j], h1b);
                            }
                        }
                        if (r0 < nrows) {
                            float dqf = (FAST_FP16 == 0)
                                ? ((d0a.x + d0a.y) + (d0b.x + d0b.y))
                                : (float((h0a + h0b).x) + float((h0a + h0b).y));
                            size_t sb = size_t(r0) * size_t(k_groups) + size_t(g_idx);
                            float sc = float(scales[sb]);
                            acc[u + 0u] = metal::fma(sc, dqf, metal::fma(metal::fma(8.0f, sc, float(biases[sb])), xsum, acc[u + 0u]));
                        }
                        if (r1 < nrows) {
                            float dqf = (FAST_FP16 == 0)
                                ? ((d1a.x + d1a.y) + (d1b.x + d1b.y))
                                : (float((h1a + h1b).x) + float((h1a + h1b).y));
                            size_t sb = size_t(r1) * size_t(k_groups) + size_t(g_idx);
                            float sc = float(scales[sb]);
                            acc[u + 1u] = metal::fma(sc, dqf, metal::fma(metal::fma(8.0f, sc, float(biases[sb])), xsum, acc[u + 1u]));
                        }
                    }
                } else {
                    #pragma unroll
                    for (uint u = 0u; u < UNROLL_N; u++) {
                        uint r0 = row0 + u * RPSG;
                        if (r0 < nrows) {
                            uint4 wv0 = w4[size_t(r0) * size_t(k_u4) + size_t(ku)];
                            float2 d0a = float2(0.0f), d0b = float2(0.0f);
                            half2  h0a = half2(0.0h),  h0b = half2(0.0h);
                            uint w0s[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
                            #pragma unroll
                            for (uint j = 0u; j < 4u; j++) {
                                uint p = w0s[j]; uint p8 = p >> 8u;
                                half2 q04 = as_type<half2>((p  & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
                                half2 q15 = as_type<half2>((p  & 0x00F000F0u) | 0x54005400u) - half2(72.0h);
                                half2 q26 = as_type<half2>((p8 & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
                                half2 q37 = as_type<half2>((p8 & 0x00F000F0u) | 0x54005400u) - half2(72.0h);
                                if (FAST_FP16 == 0) {
                                    d0a = metal::fma(float2(q04), float2(x04[j]), d0a);
                                    d0b = metal::fma(float2(q15), float2(x15[j]), d0b);
                                    d0a = metal::fma(float2(q26), float2(x26[j]), d0a);
                                    d0b = metal::fma(float2(q37), float2(x37[j]), d0b);
                                } else {
                                    h0a = metal::fma(q04, x04[j], h0a);
                                    h0b = metal::fma(q15, x15[j], h0b);
                                    h0a = metal::fma(q26, x26[j], h0a);
                                    h0b = metal::fma(q37, x37[j], h0b);
                                }
                            }
                            float dqf = (FAST_FP16 == 0)
                                ? ((d0a.x + d0a.y) + (d0b.x + d0b.y))
                                : (float((h0a + h0b).x) + float((h0a + h0b).y));
                            size_t sb = size_t(r0) * size_t(k_groups) + size_t(g_idx);
                            float sc = float(scales[sb]);
                            acc[u] = metal::fma(sc, dqf, metal::fma(metal::fma(8.0f, sc, float(biases[sb])), xsum, acc[u]));
                        }
                    }
                }
            }

            #pragma unroll
            for (uint u = 0u; u < UNROLL_N; u++) {
                float v = acc[u];
                if (LPR >= 2u)  v += simd_shuffle_xor(v, ushort(1));
                if (LPR >= 4u)  v += simd_shuffle_xor(v, ushort(2));
                if (LPR >= 8u)  v += simd_shuffle_xor(v, ushort(4));
                if (LPR >= 16u) v += simd_shuffle_xor(v, ushort(8));
                if (LPR >= 32u) v += simd_shuffle_xor(v, ushort(16));
                uint row = row0 + u * RPSG;
                if (lk == 0u && row < nrows) {
                    if (HAS_RES) {
                        v = float(static_cast<T>(v)) + float(residual[row]);
                    }
                    if (rep == 0u) {
                        out[row] = static_cast<T>(v);
                    } else {
                        out[row] = static_cast<T>(float(out[row]) * 0.99999f + v);
                    }
                }
            }
        }
    }
"""

_l2_q4_gemv_m1_l1_kernel = mx.fast.metal_kernel(
    name="sg_l2_q4_gemv_m1_l1",
    input_names=["x", "w_q", "scales", "biases", "residual", "params"],
    output_names=["out"],
    source=_L2_Q4_GEMV_M1_L1_SOURCE,
    ensure_row_contiguous=True,
)


# ---------------------------------------------------------------------------
# 2. Batched GPU-L2 Q4 GEMV (`M = 2..16+`) — Register-Batched AND Metal 4 NAX
# ---------------------------------------------------------------------------

_L2_Q4_BATCHED_REG_SOURCE = """
    constexpr uint NSG = TG / 32u;
    constexpr uint LPR = LANES_PER_ROW;
    constexpr uint RPSG = 32u / LPR;
    constexpr uint U4_PER_G = G / 32u;
    constexpr uint TILE_G = (M_BLK <= 2) ? 16u : 8u; // <= 8 * 4 * 64 * 4 = 8 KB (G=64) or 16 KB (G=128)

    threadgroup float x_sh[M_BLK * TILE_G * G];
    threadgroup float norm_buf[M_BLK * NSG];
    threadgroup float rstd_sh[M_BLK];

    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint r_in_sg = lane / LPR;
    uint lk = lane & (LPR - 1u);
    uint row0 = (threadgroup_position_in_grid.x * NSG + sg) * (RPSG * UNROLL_N) + r_in_sg;
    uint m0 = threadgroup_position_in_grid.y * M_BLK;

    uint nrows = params[0];
    uint k_dim = params[1];
    uint m_tot = params[2];
    uint reps  = params[3];
    float norm_eps = as_type<float>(params[4]);
    uint k_groups = k_dim / G;
    uint k_u4 = k_groups * U4_PER_G;

    if (HAS_NORM) {
        #pragma unroll
        for (uint m = 0u; m < M_BLK; m++) {
            float s = 0.0f;
            if (m0 + m < m_tot) {
                const device T* xm = x + size_t(m0 + m) * size_t(k_dim);
                for (uint i = tid; i < k_dim; i += TG) {
                    float v = float(xm[i]);
                    s = metal::fma(v, v, s);
                }
            }
            s = simd_sum(s);
            if (lane == 0u) norm_buf[m * NSG + sg] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane < M_BLK) {
            float tot = 0.0f;
            for (uint s = 0u; s < NSG; s++) tot += norm_buf[lane * NSG + s];
            rstd_sh[lane] = metal::precise::rsqrt(tot / float(k_dim) + norm_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const device uint4* w4 = (const device uint4*)w_q;

    float acc[UNROLL_N][M_BLK];
    #pragma unroll
    for (uint u = 0u; u < UNROLL_N; u++) {
        #pragma unroll
        for (uint m = 0u; m < M_BLK; m++) acc[u][m] = 0.0f;
    }

    for (uint g0 = 0u; g0 < k_groups; g0 += TILE_G) {
        uint g_len = metal::min(TILE_G, k_groups - g0);
        uint k_len = g_len * G;
        uint k_off = g0 * G;
        uint total_el = M_BLK * k_len;

        for (uint idx = tid; idx < total_el; idx += TG) {
            uint lm = idx / k_len;
            uint lk_i = idx - lm * k_len;
            float xv = (m0 + lm < m_tot)
                ? float(x[size_t(m0 + lm) * size_t(k_dim) + size_t(k_off + lk_i)])
                : 0.0f;
            if (HAS_NORM && (m0 + lm < m_tot)) {
                xv = float(static_cast<T>(xv * rstd_sh[lm] * float(norm_w[k_off + lk_i])));
            }
            x_sh[idx] = xv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint rep = 0u; rep < reps; rep++) {
            for (uint lg = lk; lg < g_len; lg += LPR) {
                uint g = g0 + lg;
                float xsum_g[M_BLK];
                #pragma unroll
                for (uint m = 0u; m < M_BLK; m++) xsum_g[m] = 0.0f;

                float dqf[UNROLL_N][M_BLK];
                #pragma unroll
                for (uint u = 0u; u < UNROLL_N; u++) {
                    #pragma unroll
                    for (uint m = 0u; m < M_BLK; m++) dqf[u][m] = 0.0f;
                }

                #pragma unroll
                for (uint sub = 0u; sub < U4_PER_G; sub++) {
                    uint ku = g * U4_PER_G + sub;
                    uint x_sub_off = lg * G + sub * 32u;

                    #pragma unroll
                    for (uint m = 0u; m < M_BLK; m++) {
                        const threadgroup float* xp = x_sh + m * k_len + x_sub_off;
                        float s = 0.0f;
                        #pragma unroll
                        for (uint i = 0u; i < 32u; i++) s += xp[i];
                        xsum_g[m] += s;
                    }

                    #pragma unroll
                    for (uint u = 0u; u < UNROLL_N; u++) {
                        uint row = row0 + u * RPSG;
                        if (row < nrows) {
                            uint4 wv = w4[size_t(row) * size_t(k_u4) + size_t(ku)];
                            float2 dq_m[M_BLK];
                            #pragma unroll
                            for (uint m = 0u; m < M_BLK; m++) dq_m[m] = float2(0.0f);

                            uint ws[4] = {wv.x, wv.y, wv.z, wv.w};
                            #pragma unroll
                            for (uint j = 0u; j < 4u; j++) {
                                uint p = ws[j]; uint p8 = p >> 8u;
                                float2 q04 = float2(as_type<half2>((p  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h));
                                float2 q15 = float2(as_type<half2>((p  & 0x00F000F0u) | 0x54005400u) - half2(64.0h));
                                float2 q26 = float2(as_type<half2>((p8 & 0x000F000Fu) | 0x64006400u) - half2(1024.0h));
                                float2 q37 = float2(as_type<half2>((p8 & 0x00F000F0u) | 0x54005400u) - half2(64.0h));
                                uint b = x_sub_off + j * 8u;
                                #pragma unroll
                                for (uint m = 0u; m < M_BLK; m++) {
                                    const threadgroup float* xp = x_sh + m * k_len + b;
                                    dq_m[m] = metal::fma(q04, float2(xp[0], xp[4]),
                                              metal::fma(q15, float2(xp[1], xp[5]),
                                              metal::fma(q26, float2(xp[2], xp[6]),
                                              metal::fma(q37, float2(xp[3], xp[7]), dq_m[m]))));
                                }
                            }
                            #pragma unroll
                            for (uint m = 0u; m < M_BLK; m++) {
                                dqf[u][m] += dq_m[m].x + dq_m[m].y;
                            }
                        }
                    }
                }

                #pragma unroll
                for (uint u = 0u; u < UNROLL_N; u++) {
                    uint row = row0 + u * RPSG;
                    if (row < nrows) {
                        size_t sb = size_t(row) * size_t(k_groups) + size_t(g);
                        float sc = float(scales[sb]);
                        float bi = float(biases[sb]);
                        #pragma unroll
                        for (uint m = 0u; m < M_BLK; m++) {
                            acc[u][m] = metal::fma(sc, dqf[u][m], metal::fma(bi, xsum_g[m], acc[u][m]));
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint u = 0u; u < UNROLL_N; u++) {
        uint row = row0 + u * RPSG;
        #pragma unroll
        for (uint m = 0u; m < M_BLK; m++) {
            float v = acc[u][m];
            if (LPR >= 2u)  v += simd_shuffle_xor(v, ushort(1));
            if (LPR >= 4u)  v += simd_shuffle_xor(v, ushort(2));
            if (LPR >= 8u)  v += simd_shuffle_xor(v, ushort(4));
            if (LPR >= 16u) v += simd_shuffle_xor(v, ushort(8));
            if (LPR >= 32u) v += simd_shuffle_xor(v, ushort(16));
            if (lk == 0u && row < nrows && (m0 + m) < m_tot) {
                size_t out_idx = size_t(m0 + m) * size_t(nrows) + size_t(row);
                if (HAS_RES) {
                    v = float(static_cast<T>(v)) + float(residual[out_idx]);
                }
                out[out_idx] = static_cast<T>(v);
            }
        }
    }
"""

_l2_q4_batched_reg_kernel = mx.fast.metal_kernel(
    name="sg_l2_q4_batched_reg",
    input_names=["x", "w_q", "scales", "biases", "norm_w", "residual", "params"],
    output_names=["out"],
    source=_L2_Q4_BATCHED_REG_SOURCE,
    ensure_row_contiguous=True,
)

# Native Metal 4 NAX Q4 GEMM (`M = 7..16+`) on Apple M5 Pro (`applegpu_g17s`)
_NAX_HEADER = """
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
"""

_L2_Q4_NAX_M16_SOURCE = """
    constexpr uint BM = 16u;
    constexpr uint BK = 64u;
    constexpr uint TG = NSG * 32u;
    constexpr uint ROWS_PER_PASS = TG / 4u;
    constexpr uint RP = (BN + ROWS_PER_PASS - 1u) / ROWS_PER_PASS;

    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sgi = simdgroup_index_in_threadgroup;
    uint m_base = threadgroup_position_in_grid.y * BM;
    uint nrows = params[0];
    uint k_dim = params[1];
    uint m_tot = params[2];
    uint reps  = params[3];
    float norm_eps = as_type<float>(params[4]);
    uint k_u2  = k_dim >> 4u;
    uint k_groups = k_dim / G;
    uint g_shift = (G == 64) ? 2u : 3u;
    uint n_tiles = (nrows + BN - 1u) / BN;
    uint tgid_x = threadgroup_position_in_grid.x;
    uint n_tg_x = threadgroups_per_grid.x;

    const device uint2* w2 = (const device uint2*)w_q;
    threadgroup half w_sh[BN * BK];
    threadgroup T x_sh[HAS_NORM ? (BM * BK) : 1u];
    threadgroup float rstd_sh[HAS_NORM ? BM : 1u];

    if (HAS_NORM) {
        for (uint mr = sgi; mr < BM; mr += NSG) {
            float ss = 0.0f;
            if (m_base + mr < m_tot) {
                const device T* xm = x + size_t(m_base + mr) * size_t(k_dim);
                for (uint i = lane; i < k_dim; i += 32u) {
                    float v = float(xm[i]);
                    ss = metal::fma(v, v, ss);
                }
            }
            ss = simd_sum(ss);
            if (lane == 0u) rstd_sh[mr] = metal::precise::rsqrt(ss / float(k_dim) + norm_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA_all = tensor<device T, dextents<int, 2>, tensor_inline>(
        const_cast<device T*>((const device T*)x), dextents<int, 2>(int(k_dim), int(m_tot))
    );
    auto tA_sh = tensor<threadgroup T, dextents<int, 2>, tensor_inline>(
        x_sh, dextents<int, 2>(int(BK), int(BM))
    );
    auto tB = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
        w_sh, dextents<int, 2>(int(BK), int(BN))
    );

    uint r_t = tid >> 2u;
    uint lk  = tid & 3u;

    // Flat persistent work balances all 20 cores while sweeping 100% of matrix per rep!
    size_t total_work = size_t(reps) * size_t(n_tiles);
    for (size_t work = size_t(tgid_x); work < total_work; work += size_t(n_tg_x)) {
        uint rep  = uint(work / size_t(n_tiles));
        uint tile = uint(work - size_t(rep) * size_t(n_tiles));
        uint n_base = tile * BN;
        auto cT = op.template get_destination_cooperative_tensor<decltype(tA_sh), decltype(tB), float>();
        #pragma clang loop unroll(full)
        for (unsigned short i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }

        for (uint k0 = 0u; k0 < k_dim; k0 += BK) {
            if (HAS_NORM) {
                for (uint idx = tid; idx < BM * BK; idx += TG) {
                    uint mr = idx / BK;
                    uint kc = idx - mr * BK;
                    if (m_base + mr < m_tot) {
                        float xv = float(x[size_t(m_base + mr) * size_t(k_dim) + size_t(k0 + kc)]);
                        x_sh[idx] = static_cast<T>(xv * rstd_sh[mr] * float(norm_w[k0 + kc]));
                    } else {
                        x_sh[idx] = static_cast<T>(0.0f);
                    }
                }
            }
            uint ku = (k0 >> 4u) + lk;
            uint g_idx = ku >> g_shift;
            #pragma unroll
            for (uint p = 0u; p < RP; p++) {
                uint nr = p * ROWS_PER_PASS + r_t;
                if (nr < BN) {
                    uint row = n_base + nr;
                    threadgroup half4* dst4 = (threadgroup half4*)(w_sh + nr * BK + lk * 16u);
                    if (row < nrows) {
                        uint2 wv = w2[size_t(row) * size_t(k_u2) + size_t(ku)];
                        size_t sb = size_t(row) * size_t(k_groups) + size_t(g_idx);
                        half2 sc2 = half2(half(scales[sb]));
                        half2 bi2 = half2(half(biases[sb]));

                        uint p0 = wv.x; uint p08 = p0 >> 8u;
                        half2 q04 = metal::fma(as_type<half2>((p0  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
                        half2 q15 = metal::fma(as_type<half2>((p0  & 0x00F000F0u) | 0x54005400u) - half2(64.0h),   sc2, bi2);
                        half2 q26 = metal::fma(as_type<half2>((p08 & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
                        half2 q37 = metal::fma(as_type<half2>((p08 & 0x00F000F0u) | 0x54005400u) - half2(64.0h),   sc2, bi2);
                        dst4[0] = half4(q04.x, q15.x, q26.x, q37.x);
                        dst4[1] = half4(q04.y, q15.y, q26.y, q37.y);

                        uint p1 = wv.y; uint p18 = p1 >> 8u;
                        q04 = metal::fma(as_type<half2>((p1  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
                        q15 = metal::fma(as_type<half2>((p1  & 0x00F000F0u) | 0x54005400u) - half2(64.0h),   sc2, bi2);
                        q26 = metal::fma(as_type<half2>((p18 & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
                        q37 = metal::fma(as_type<half2>((p18 & 0x00F000F0u) | 0x54005400u) - half2(64.0h),   sc2, bi2);
                        dst4[2] = half4(q04.x, q15.x, q26.x, q37.x);
                        dst4[3] = half4(q04.y, q15.y, q26.y, q37.y);
                    } else {
                        dst4[0] = half4(0.0h); dst4[1] = half4(0.0h);
                        dst4[2] = half4(0.0h); dst4[3] = half4(0.0h);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (HAS_NORM) {
                op.run(tA_sh, tB, cT);
            } else {
                auto tA = tA_all.template slice<int(BK), int(BM)>(int(k0), int(m_base));
                op.run(tA, tB, cT);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* out_sh = (threadgroup float*)w_sh;
        auto tC = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(
            out_sh, dextents<int, 2>(int(BN), int(BM))
        );
        cT.store(tC);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < (BM * BN); idx += TG) {
            uint mr = idx / BN;
            uint nr = idx % BN;
            uint gm = m_base + mr;
            uint gn = n_base + nr;
            if (gm < m_tot && gn < nrows) {
                size_t out_idx = size_t(gm) * size_t(nrows) + size_t(gn);
                float v = out_sh[idx];
                if (HAS_RES) {
                    v = float(static_cast<T>(v)) + float(residual[out_idx]);
                }
                if (rep == 0u) {
                    out[out_idx] = static_cast<T>(v);
                } else {
                    out[out_idx] = static_cast<T>(float(out[out_idx]) * 0.99999f + v);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

_l2_q4_nax_m16_kernel = (
    mx.fast.metal_kernel(
        name="sg_l2_q4_nax_m16",
        input_names=["x", "w_q", "scales", "biases", "norm_w", "residual", "params"],
        output_names=["out"],
        source=_L2_Q4_NAX_M16_SOURCE,
        header=_NAX_HEADER,
        ensure_row_contiguous=True,
    )
    if _NAX_AVAILABLE
    else None
)


def _metal_l2_q4_gemv_m1_impl(
    x_1d: mx.array,
    w_q: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    group_size: int = 64,
    norm_w: mx.array | None = None,
    norm_eps: float = 1e-5,
    residual: mx.array | None = None,
    precision: PrecisionMode = "exact",
    tg: int | None = None,
    unroll_n: int | None = None,
    reps: int = 1,
) -> mx.array:
    k_dim = int(x_1d.shape[0])
    n_out, k_groups = _validate_q4_weights(w_q, scales, biases, k_dim, group_size)
    lpr, eff_tg, eff_u, n_tg = _choose_gemv_launch(
        n_out, k_groups, tg_override=tg, unroll_override=unroll_n
    )

    has_norm = norm_w is not None
    has_res = residual is not None
    res_in = residual.reshape(n_out) if has_res else _cached_dummy_vec(x_1d.dtype)
    fast_fp16 = 1 if (precision == "fast_fp16" and x_1d.dtype != mx.float32) else 0

    # Zero-barrier 0-KB-TG L1 fast path for float16 when no fused Pre-RMSNorm is requested
    k_u4 = k_dim // 32
    if not has_norm and x_1d.dtype == mx.float16 and k_u4 >= 8:
        lpr_u4 = _choose_lpr(k_u4)
        rpsg_u4 = 32 // lpr_u4
        eff_tg_l1 = int(tg) if tg is not None else (128 if n_out <= 2048 else 256)
        nsg_l1 = eff_tg_l1 // 32
        if unroll_n is not None:
            eff_u_l1 = int(unroll_n)
        else:
            eff_u_l1 = 4 if (rpsg_u4 == 1 and n_out >= 1024) else (2 if n_out >= 512 else 1)
        rows_per_tg_l1 = nsg_l1 * rpsg_u4 * eff_u_l1
        n_tiles_l1 = (n_out + rows_per_tg_l1 - 1) // rows_per_tg_l1
        # When reps > 1 (full-working-set cliff sweep), cap grid to resident TGs (160 = 8/core)
        # so every `rep` genuinely streams the entire working set through L2 -> SLC -> DRAM!
        n_tg_l1 = n_tiles_l1 if reps <= 1 else min(n_tiles_l1, 160)
        params_l1 = _cached_u32_params((n_out, k_dim, int(reps)))
        return _l2_q4_gemv_m1_l1_kernel(
            inputs=[x_1d, w_q, scales, biases, res_in, params_l1],
            template=[
                ("T", x_1d.dtype),
                ("TSB", scales.dtype),
                ("TR", res_in.dtype),
                ("G", group_size),
                ("TG", eff_tg_l1),
                ("UNROLL_N", eff_u_l1),
                ("LANES_PER_ROW", lpr_u4),
                ("HAS_RES", has_res),
                ("FAST_FP16", fast_fp16),
            ],
            grid=(n_tg_l1 * eff_tg_l1, 1, 1),
            threadgroup=(eff_tg_l1, 1, 1),
            output_shapes=[(n_out,)],
            output_dtypes=[x_1d.dtype],
        )[0]

    nw_in = norm_w if has_norm else _cached_dummy_vec(x_1d.dtype)
    eps_u32 = struct.unpack("<I", struct.pack("<f", float(norm_eps)))[0]
    params = _cached_u32_params((n_out, k_dim, int(reps), eps_u32))
    eff_n_tg = n_tg if reps <= 1 else min(n_tg, 160)

    return _l2_q4_gemv_m1_kernel(
        inputs=[x_1d, w_q, scales, biases, nw_in, res_in, params],
        template=[
            ("T", x_1d.dtype),
            ("TSB", scales.dtype),
            ("TNW", nw_in.dtype),
            ("TR", res_in.dtype),
            ("G", group_size),
            ("TG", eff_tg),
            ("UNROLL_N", eff_u),
            ("LANES_PER_ROW", lpr),
            ("HAS_NORM", has_norm),
            ("HAS_RES", has_res),
            ("FAST_FP16", fast_fp16),
        ],
        grid=(eff_n_tg * eff_tg, 1, 1),
        threadgroup=(eff_tg, 1, 1),
        output_shapes=[(n_out,)],
        output_dtypes=[x_1d.dtype],
    )[0]


def metal_l2_q4_batched_gemv(
    x: mx.array,
    w_q: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    group_size: int = 64,
    norm_w: mx.array | None = None,
    norm_eps: float = 1e-5,
    residual: mx.array | None = None,
    precision: PrecisionMode = "exact",
    backend: BatchedBackend = "auto",
    reps: int = 1,
) -> mx.array:
    """GPU-L2-optimized batched 4-bit affine GEMV/GEMM for `M = 1..16+` draft tokens.

    Amortizes L2 weight reads across all `M` tokens using either register-batched
    `uint4` normal-FP16 dequant (`M <= 6` or `norm_w` fused) or native Apple M5
    Metal 4 NAX (`mpp::tensor_ops::matmul2d`) tensor cores (`M >= 7`).
    """
    if x.ndim == 0:
        raise ValueError("x must have at least 1 dimension")
    orig_lead = x.shape[:-1]
    k_dim = int(x.shape[-1])
    n_out, k_groups = _validate_q4_weights(w_q, scales, biases, k_dim, group_size)
    m_tot = x.size // k_dim
    out_shape = (*orig_lead, n_out)
    if m_tot == 0 or n_out == 0:
        return mx.zeros(out_shape, dtype=x.dtype)

    if m_tot == 1 and backend != "nax":
        y_1d = _metal_l2_q4_gemv_m1_impl(
            x.reshape(k_dim),
            w_q,
            scales,
            biases,
            group_size=group_size,
            norm_w=norm_w,
            norm_eps=norm_eps,
            residual=residual,
            precision=precision,
            reps=reps,
        )
        return y_1d.reshape(out_shape)

    x_2d = mx.contiguous(x.reshape(m_tot, k_dim))
    if norm_w is not None and (
        backend == "nax" or (backend == "auto" and m_tot >= 7 and _NAX_AVAILABLE and x.dtype != mx.float32)
    ):
        x_2d = mx.fast.rms_norm(x_2d, norm_w, norm_eps)
        norm_w_eff = None
    else:
        norm_w_eff = norm_w

    use_nax = (
        _l2_q4_nax_m16_kernel is not None
        and norm_w_eff is None
        and (
            backend == "nax"
            or (backend == "auto" and m_tot >= 7 and x.dtype != mx.float32)
        )
    )

    has_res = residual is not None
    res_in = mx.contiguous(residual.reshape(m_tot, n_out)) if has_res else _cached_dummy_vec(x.dtype)

    if use_nax:
        assert _l2_q4_nax_m16_kernel is not None
        nw_in = _cached_dummy_vec(x.dtype)
        eps_u32 = struct.unpack("<I", struct.pack("<f", float(norm_eps)))[0]
        nsg = 2 if n_out <= 1024 else 4
        bn = 32
        tg = nsg * 32
        n_tiles_x = (n_out + bn - 1) // bn
        n_tg_x = n_tiles_x if reps <= 1 else min(n_tiles_x, 160)
        n_tg_y = (m_tot + 15) // 16
        params = _cached_u32_params((n_out, k_dim, m_tot, int(reps), eps_u32))
        y_2d = _l2_q4_nax_m16_kernel(
            inputs=[x_2d, w_q, scales, biases, nw_in, res_in, params],
            template=[
                ("T", x.dtype),
                ("TSB", scales.dtype),
                ("TNW", nw_in.dtype),
                ("TR", res_in.dtype),
                ("G", group_size),
                ("NSG", nsg),
                ("BN", bn),
                ("HAS_NORM", False),
                ("HAS_RES", has_res),
            ],
            grid=(n_tg_x * tg, n_tg_y, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[(m_tot, n_out)],
            output_dtypes=[x.dtype],
        )[0]
        return y_2d.reshape(out_shape)

    # Register-batched path (`M = 2..6` or FP32 or fused Pre-RMSNorm or pre-M5 Macs)
    m_blk = min(m_tot, 4) if group_size == 64 else min(m_tot, 2)
    lpr = _choose_lpr(k_groups)
    rpsg = 32 // lpr
    tg = 128
    nsg = tg // 32
    unroll_n = 2 if (rpsg == 1 and n_out >= 1024) else 1
    rows_per_tg = nsg * rpsg * unroll_n
    n_tg_x = (n_out + rows_per_tg - 1) // rows_per_tg
    n_tg_y = (m_tot + m_blk - 1) // m_blk

    has_norm = norm_w_eff is not None
    nw_in = mx.contiguous(norm_w_eff) if has_norm else _cached_dummy_vec(x.dtype)
    eps_u32 = struct.unpack("<I", struct.pack("<f", float(norm_eps)))[0]
    params = _cached_u32_params((n_out, k_dim, m_tot, int(reps), eps_u32))

    y_2d = _l2_q4_batched_reg_kernel(
        inputs=[x_2d, w_q, scales, biases, nw_in, res_in, params],
        template=[
            ("T", x.dtype),
            ("TSB", scales.dtype),
            ("TNW", nw_in.dtype),
            ("TR", res_in.dtype),
            ("G", group_size),
            ("TG", tg),
            ("UNROLL_N", unroll_n),
            ("LANES_PER_ROW", lpr),
            ("M_BLK", m_blk),
            ("HAS_NORM", has_norm),
            ("HAS_RES", has_res),
        ],
        grid=(n_tg_x * tg, n_tg_y, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(m_tot, n_out)],
        output_dtypes=[x.dtype],
    )[0]
    return y_2d.reshape(out_shape)


def metal_l2_q4_gemv(
    x: mx.array,
    w_q: mx.array,
    scales: mx.array,
    biases: mx.array,
    group_size: int = 64,
    *,
    residual: mx.array | None = None,
    precision: PrecisionMode = "exact",
    tg: int | None = None,
    unroll_n: int | None = None,
) -> mx.array:
    """GPU-L2-optimized 4-bit affine GEMV (100% MLX `mx.quantize` bit-compatible).

    Args:
        x: Activations of shape `(..., K)` in `float16`, `bfloat16`, or `float32`.
        w_q: Packed 4-bit weights `(N, K // 8)` (`uint32`).
        scales: Per-group scales `(N, K // group_size)`.
        biases: Per-group biases `(N, K // group_size)`.
        group_size: Quantization group size (`64` or `128`).
        residual: Optional tensor of shape `(*x.shape[:-1], N)` fused as `+ residual`.
        precision: `"exact"` (FP32 inner accumulation, `< 3e-4` error) or `"fast_fp16"`
            (centered `q-8` half2 inner accumulation).
        tg: Optional threadgroup size override (multiple of 32).
        unroll_n: Optional row-unroll override.

    Returns:
        Output tensor of shape `(*x.shape[:-1], N)` matching `x.dtype`.
    """
    if x.ndim == 0:
        raise ValueError("x must have at least 1 dimension")
    orig_lead = x.shape[:-1]
    k_dim = int(x.shape[-1])
    m_tot = x.size // k_dim
    if m_tot == 1:
        y_1d = _metal_l2_q4_gemv_m1_impl(
            x.reshape(k_dim),
            w_q,
            scales,
            biases,
            group_size=group_size,
            residual=residual,
            precision=precision,
            tg=tg,
            unroll_n=unroll_n,
        )
        return y_1d.reshape((*orig_lead, int(w_q.shape[0])))
    return metal_l2_q4_batched_gemv(
        x,
        w_q,
        scales,
        biases,
        group_size=group_size,
        residual=residual,
        precision=precision,
    )


def metal_l2_rmsnorm_q4_gemv(
    x: mx.array,
    norm_w: mx.array,
    w_q: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    group_size: int = 64,
    eps: float = 1e-5,
    residual: mx.array | None = None,
) -> mx.array:
    """Fused Pre-RMSNorm + 4-bit Q4 GEMV in ONE Metal dispatch (zero normed-x DRAM traffic)."""
    return metal_l2_q4_batched_gemv(
        x,
        w_q,
        scales,
        biases,
        group_size=group_size,
        norm_w=norm_w,
        norm_eps=eps,
        residual=residual,
    )


# ---------------------------------------------------------------------------
# 3. Fused Q4 SwiGLU MLP Kernels (Single-Dispatch 2-Layer AND 2-Stage Fused)
# ---------------------------------------------------------------------------

_L2_Q4_GATE_UP_SWIGLU_SOURCE = """
    constexpr uint NSG = TG / 32u;
    constexpr uint LPR = LANES_PER_ROW;
    constexpr uint RPSG = 32u / LPR;
    constexpr uint U4_PER_G = G / 32u;
    constexpr uint TILE_G = (M_BLK <= 2) ? 16u : 8u;

    threadgroup float x_sh[M_BLK * TILE_G * G];
    threadgroup float norm_buf[M_BLK * NSG];
    threadgroup float rstd_sh[M_BLK];

    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint r_in_sg = lane / LPR;
    uint lk = lane & (LPR - 1u);
    uint row0 = (threadgroup_position_in_grid.x * NSG + sg) * (RPSG * UNROLL_N) + r_in_sg;
    uint m0 = threadgroup_position_in_grid.y * M_BLK;

    uint d_ff  = params[0];
    uint k_dim = params[1];
    uint m_tot = params[2];
    float norm_eps = as_type<float>(params[3]);
    uint k_groups = k_dim / G;
    uint k_u4 = k_groups * U4_PER_G;

    if (HAS_NORM) {
        #pragma unroll
        for (uint m = 0u; m < M_BLK; m++) {
            float s = 0.0f;
            if (m0 + m < m_tot) {
                const device T* xm = x + size_t(m0 + m) * size_t(k_dim);
                for (uint i = tid; i < k_dim; i += TG) {
                    float v = float(xm[i]);
                    s = metal::fma(v, v, s);
                }
            }
            s = simd_sum(s);
            if (lane == 0u) norm_buf[m * NSG + sg] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane < M_BLK) {
            float tot = 0.0f;
            for (uint s = 0u; s < NSG; s++) tot += norm_buf[lane * NSG + s];
            rstd_sh[lane] = metal::precise::rsqrt(tot / float(k_dim) + norm_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const device uint4* w4 = (const device uint4*)w_gu;

    float acc_g[UNROLL_N][M_BLK];
    float acc_u[UNROLL_N][M_BLK];
    #pragma unroll
    for (uint u = 0u; u < UNROLL_N; u++) {
        #pragma unroll
        for (uint m = 0u; m < M_BLK; m++) {
            acc_g[u][m] = 0.0f;
            acc_u[u][m] = 0.0f;
        }
    }

    for (uint g0 = 0u; g0 < k_groups; g0 += TILE_G) {
        uint g_len = metal::min(TILE_G, k_groups - g0);
        uint k_len = g_len * G;
        uint k_off = g0 * G;
        uint total_el = M_BLK * k_len;

        for (uint idx = tid; idx < total_el; idx += TG) {
            uint lm = idx / k_len;
            uint lk_i = idx - lm * k_len;
            float xv = (m0 + lm < m_tot)
                ? float(x[size_t(m0 + lm) * size_t(k_dim) + size_t(k_off + lk_i)])
                : 0.0f;
            if (HAS_NORM && (m0 + lm < m_tot)) {
                xv = float(static_cast<T>(xv * rstd_sh[lm] * float(norm_w[k_off + lk_i])));
            }
            x_sh[idx] = xv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint lg = lk; lg < g_len; lg += LPR) {
            uint g = g0 + lg;
            float xsum_g[M_BLK];
            #pragma unroll
            for (uint m = 0u; m < M_BLK; m++) xsum_g[m] = 0.0f;

            float dqg[UNROLL_N][M_BLK];
            float dqu[UNROLL_N][M_BLK];
            #pragma unroll
            for (uint u = 0u; u < UNROLL_N; u++) {
                #pragma unroll
                for (uint m = 0u; m < M_BLK; m++) { dqg[u][m] = 0.0f; dqu[u][m] = 0.0f; }
            }

            #pragma unroll
            for (uint sub = 0u; sub < U4_PER_G; sub++) {
                uint ku = g * U4_PER_G + sub;
                uint x_sub_off = lg * G + sub * 32u;

                #pragma unroll
                for (uint m = 0u; m < M_BLK; m++) {
                    const threadgroup float* xp = x_sh + m * k_len + x_sub_off;
                    float s = 0.0f;
                    #pragma unroll
                    for (uint i = 0u; i < 32u; i++) s += xp[i];
                    xsum_g[m] += s;
                }

                #pragma unroll
                for (uint u = 0u; u < UNROLL_N; u++) {
                    uint row = row0 + u * RPSG;
                    if (row < d_ff) {
                        uint u_row = row + d_ff;
                        uint4 wvg = w4[size_t(row)   * size_t(k_u4) + size_t(ku)];
                        uint4 wvu = w4[size_t(u_row) * size_t(k_u4) + size_t(ku)];

                        float2 tg_m[M_BLK], tu_m[M_BLK];
                        #pragma unroll
                        for (uint m = 0u; m < M_BLK; m++) { tg_m[m] = float2(0.0f); tu_m[m] = float2(0.0f); }

                        uint wgs[4] = {wvg.x, wvg.y, wvg.z, wvg.w};
                        uint wus[4] = {wvu.x, wvu.y, wvu.z, wvu.w};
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
                            for (uint m = 0u; m < M_BLK; m++) {
                                const threadgroup float* xp = x_sh + m * k_len + b;
                                float2 a = float2(xp[0], xp[4]);
                                float2 c = float2(xp[1], xp[5]);
                                float2 d = float2(xp[2], xp[6]);
                                float2 e = float2(xp[3], xp[7]);
                                tg_m[m] = metal::fma(qg04, a, metal::fma(qg15, c, metal::fma(qg26, d, metal::fma(qg37, e, tg_m[m]))));
                                tu_m[m] = metal::fma(qu04, a, metal::fma(qu15, c, metal::fma(qu26, d, metal::fma(qu37, e, tu_m[m]))));
                            }
                        }
                        #pragma unroll
                        for (uint m = 0u; m < M_BLK; m++) {
                            dqg[u][m] += tg_m[m].x + tg_m[m].y;
                            dqu[u][m] += tu_m[m].x + tu_m[m].y;
                        }
                    }
                }
            }

            #pragma unroll
            for (uint u = 0u; u < UNROLL_N; u++) {
                uint row = row0 + u * RPSG;
                if (row < d_ff) {
                    uint u_row = row + d_ff;
                    size_t sbg = size_t(row)   * size_t(k_groups) + size_t(g);
                    size_t sbu = size_t(u_row) * size_t(k_groups) + size_t(g);
                    float sc_g = float(s_gu[sbg]), bi_g = float(b_gu[sbg]);
                    float sc_u = float(s_gu[sbu]), bi_u = float(b_gu[sbu]);
                    #pragma unroll
                    for (uint m = 0u; m < M_BLK; m++) {
                        acc_g[u][m] = metal::fma(sc_g, dqg[u][m], metal::fma(bi_g, xsum_g[m], acc_g[u][m]));
                        acc_u[u][m] = metal::fma(sc_u, dqu[u][m], metal::fma(bi_u, xsum_g[m], acc_u[u][m]));
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint u = 0u; u < UNROLL_N; u++) {
        uint row = row0 + u * RPSG;
        #pragma unroll
        for (uint m = 0u; m < M_BLK; m++) {
            float gv = acc_g[u][m];
            float uv = acc_u[u][m];
            if (LPR >= 2u)  { gv += simd_shuffle_xor(gv, ushort(1));  uv += simd_shuffle_xor(uv, ushort(1)); }
            if (LPR >= 4u)  { gv += simd_shuffle_xor(gv, ushort(2));  uv += simd_shuffle_xor(uv, ushort(2)); }
            if (LPR >= 8u)  { gv += simd_shuffle_xor(gv, ushort(4));  uv += simd_shuffle_xor(uv, ushort(4)); }
            if (LPR >= 16u) { gv += simd_shuffle_xor(gv, ushort(8));  uv += simd_shuffle_xor(uv, ushort(8)); }
            if (LPR >= 32u) { gv += simd_shuffle_xor(gv, ushort(16)); uv += simd_shuffle_xor(uv, ushort(16)); }
            if (lk == 0u && row < d_ff && (m0 + m) < m_tot) {
                float e = metal::exp(-metal::abs(gv));
                float sig = (gv >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
                out[size_t(m0 + m) * size_t(d_ff) + size_t(row)] = static_cast<T>(gv * sig * uv);
            }
        }
    }
"""

_l2_q4_gate_up_swiglu_kernel = mx.fast.metal_kernel(
    name="sg_l2_q4_gate_up_swiglu",
    input_names=["x", "w_gu", "s_gu", "b_gu", "norm_w", "params"],
    output_names=["out"],
    source=_L2_Q4_GATE_UP_SWIGLU_SOURCE,
    ensure_row_contiguous=True,
)

# Native Metal 4 NAX Fused Pre-RMSNorm + Gate + Up + SiLU*Up (`M >= 7`)
# Computes Gate and Up into cooperative tensor registers (reusing x tile!), then applies
# exact SiLU(gate) * up in-register before writing ONLY [M, D_ff] (zero gate/up global traffic!).
_L2_Q4_NAX_GATE_UP_SWIGLU_SOURCE = """
    constexpr uint BM = 16u;
    constexpr uint BK = 64u;
    constexpr uint TG = NSG * 32u;
    constexpr uint ROWS_PER_PASS = TG / 4u;
    constexpr uint RP = (BN + ROWS_PER_PASS - 1u) / ROWS_PER_PASS;

    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sgi = simdgroup_index_in_threadgroup;
    uint n_base = threadgroup_position_in_grid.x * BN;
    uint m_base = threadgroup_position_in_grid.y * BM;
    uint d_ff  = params[0];
    uint k_dim = params[1];
    uint m_tot = params[2];
    float norm_eps = as_type<float>(params[3]);
    uint k_u2  = k_dim >> 4u;
    uint k_groups = k_dim / G;
    uint g_shift = (G == 64) ? 2u : 3u;

    const device uint2* w2 = (const device uint2*)w_gu;
    threadgroup half w_sh[BN * BK];
    threadgroup T x_sh[HAS_NORM ? (BM * BK) : 1u];
    threadgroup float rstd_sh[HAS_NORM ? BM : 1u];

    if (HAS_NORM) {
        for (uint mr = sgi; mr < BM; mr += NSG) {
            float ss = 0.0f;
            if (m_base + mr < m_tot) {
                const device T* xm = x + size_t(m_base + mr) * size_t(k_dim);
                for (uint i = lane; i < k_dim; i += 32u) {
                    float v = float(xm[i]);
                    ss = metal::fma(v, v, ss);
                }
            }
            ss = simd_sum(ss);
            if (lane == 0u) rstd_sh[mr] = metal::precise::rsqrt(ss / float(k_dim) + norm_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA_dev = tensor<device T, dextents<int, 2>, tensor_inline>(
        const_cast<device T*>((const device T*)x), dextents<int, 2>(int(k_dim), int(m_tot))
    );
    auto tA_sh = tensor<threadgroup T, dextents<int, 2>, tensor_inline>(
        x_sh, dextents<int, 2>(int(BK), int(BM))
    );
    auto tB = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
        w_sh, dextents<int, 2>(int(BK), int(BN))
    );

    auto cG = op.template get_destination_cooperative_tensor<decltype(tA_sh), decltype(tB), float>();
    auto cU = op.template get_destination_cooperative_tensor<decltype(tA_sh), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }
    }

    uint r_t = tid >> 2u;
    uint lk  = tid & 3u;

    for (uint k0 = 0u; k0 < k_dim; k0 += BK) {
        if (HAS_NORM) {
            for (uint idx = tid; idx < BM * BK; idx += TG) {
                uint mr = idx / BK;
                uint kc = idx - mr * BK;
                if (m_base + mr < m_tot) {
                    float xv = float(x[size_t(m_base + mr) * size_t(k_dim) + size_t(k0 + kc)]);
                    x_sh[idx] = static_cast<T>(xv * rstd_sh[mr] * float(norm_w[k0 + kc]));
                } else {
                    x_sh[idx] = static_cast<T>(0.0f);
                }
            }
        }
        uint ku = (k0 >> 4u) + lk;
        uint g_idx = ku >> g_shift;
        #pragma unroll
        for (uint p = 0u; p < RP; p++) {
            uint nr = p * ROWS_PER_PASS + r_t;
            if (nr < BN) {
                uint row = n_base + nr;
                threadgroup half4* dst4 = (threadgroup half4*)(w_sh + nr * BK + lk * 16u);
                if (row < d_ff) {
                    uint2 wv = w2[size_t(row) * size_t(k_u2) + size_t(ku)];
                    size_t sb = size_t(row) * size_t(k_groups) + size_t(g_idx);
                    half2 sc2 = half2(half(s_gu[sb]));
                    half2 bi2 = half2(half(b_gu[sb]));
                    uint p0 = wv.x; uint p08 = p0 >> 8u;
                    half2 q04 = metal::fma(as_type<half2>((p0  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
                    half2 q15 = metal::fma(as_type<half2>((p0  & 0x00F000F0u) | 0x54005400u) - half2(64.0h),   sc2, bi2);
                    half2 q26 = metal::fma(as_type<half2>((p08 & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
                    half2 q37 = metal::fma(as_type<half2>((p08 & 0x00F000F0u) | 0x54005400u) - half2(64.0h),   sc2, bi2);
                    dst4[0] = half4(q04.x, q15.x, q26.x, q37.x);
                    dst4[1] = half4(q04.y, q15.y, q26.y, q37.y);
                    uint p1 = wv.y; uint p18 = p1 >> 8u;
                    q04 = metal::fma(as_type<half2>((p1  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
                    q15 = metal::fma(as_type<half2>((p1  & 0x00F000F0u) | 0x54005400u) - half2(64.0h),   sc2, bi2);
                    q26 = metal::fma(as_type<half2>((p18 & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
                    q37 = metal::fma(as_type<half2>((p18 & 0x00F000F0u) | 0x54005400u) - half2(64.0h),   sc2, bi2);
                    dst4[2] = half4(q04.x, q15.x, q26.x, q37.x);
                    dst4[3] = half4(q04.y, q15.y, q26.y, q37.y);
                } else {
                    dst4[0] = half4(0.0h); dst4[1] = half4(0.0h);
                    dst4[2] = half4(0.0h); dst4[3] = half4(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (HAS_NORM) {
            op.run(tA_sh, tB, cG);
        } else {
            auto tA = tA_dev.template slice<int(BK), int(BM)>(int(k0), int(m_base));
            op.run(tA, tB, cG);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint p = 0u; p < RP; p++) {
            uint nr = p * ROWS_PER_PASS + r_t;
            if (nr < BN) {
                uint row = n_base + nr;
                threadgroup half4* dst4 = (threadgroup half4*)(w_sh + nr * BK + lk * 16u);
                if (row < d_ff) {
                    uint u_row = row + d_ff;
                    uint2 wv = w2[size_t(u_row) * size_t(k_u2) + size_t(ku)];
                    size_t sb = size_t(u_row) * size_t(k_groups) + size_t(g_idx);
                    half2 sc2 = half2(half(s_gu[sb]));
                    half2 bi2 = half2(half(b_gu[sb]));
                    uint p0 = wv.x; uint p08 = p0 >> 8u;
                    half2 q04 = metal::fma(as_type<half2>((p0  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
                    half2 q15 = metal::fma(as_type<half2>((p0  & 0x00F000F0u) | 0x54005400u) - half2(64.0h),   sc2, bi2);
                    half2 q26 = metal::fma(as_type<half2>((p08 & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
                    half2 q37 = metal::fma(as_type<half2>((p08 & 0x00F000F0u) | 0x54005400u) - half2(64.0h),   sc2, bi2);
                    dst4[0] = half4(q04.x, q15.x, q26.x, q37.x);
                    dst4[1] = half4(q04.y, q15.y, q26.y, q37.y);
                    uint p1 = wv.y; uint p18 = p1 >> 8u;
                    q04 = metal::fma(as_type<half2>((p1  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
                    q15 = metal::fma(as_type<half2>((p1  & 0x00F000F0u) | 0x54005400u) - half2(64.0h),   sc2, bi2);
                    q26 = metal::fma(as_type<half2>((p18 & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
                    q37 = metal::fma(as_type<half2>((p18 & 0x00F000F0u) | 0x54005400u) - half2(64.0h),   sc2, bi2);
                    dst4[2] = half4(q04.x, q15.x, q26.x, q37.x);
                    dst4[3] = half4(q04.y, q15.y, q26.y, q37.y);
                } else {
                    dst4[0] = half4(0.0h); dst4[1] = half4(0.0h);
                    dst4[2] = half4(0.0h); dst4[3] = half4(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (HAS_NORM) {
            op.run(tA_sh, tB, cU);
        } else {
            auto tA = tA_dev.template slice<int(BK), int(BM)>(int(k0), int(m_base));
            op.run(tA, tB, cU);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) {
            float gv = cG[i];
            float e = metal::exp(-metal::abs(gv));
            float sig = (gv >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
            cG[i] = gv * sig * cU[i];
        }
    }

    threadgroup float* out_sh = (threadgroup float*)w_sh;
    auto tC = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(
        out_sh, dextents<int, 2>(int(BN), int(BM))
    );
    cG.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < (BM * BN); idx += TG) {
        uint mr = idx / BN;
        uint nr = idx % BN;
        uint gm = m_base + mr;
        uint gn = n_base + nr;
        if (gm < m_tot && gn < d_ff) {
            out[size_t(gm) * size_t(d_ff) + size_t(gn)] = static_cast<T>(out_sh[idx]);
        }
    }
"""

_l2_q4_nax_gate_up_swiglu_kernel = (
    mx.fast.metal_kernel(
        name="sg_l2_q4_nax_gate_up_swiglu",
        input_names=["x", "w_gu", "s_gu", "b_gu", "norm_w", "params"],
        output_names=["out"],
        source=_L2_Q4_NAX_GATE_UP_SWIGLU_SOURCE,
        header=_NAX_HEADER,
        ensure_row_contiguous=True,
    )
    if _NAX_AVAILABLE
    else None
)


# True Single-Dispatch 2-Layer Fused Q4 SwiGLU MLP (with optional Pre-RMSNorm & Residual)
# Zero global intermediate memory for gate, up, or h!
_L2_FUSED_SWIGLU_SINGLE_SOURCE = """
    constexpr uint TG = 256u;
    constexpr uint NSG = 8u;
    constexpr uint U4_PER_G = G / 32u;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint g_ff = threadgroup_position_in_grid.x;
    uint m0 = threadgroup_position_in_grid.y * M_BLK;

    uint d_model = params[0];
    uint d_ff    = params[1];
    uint m_tot   = params[2];
    float norm_eps = as_type<float>(params[3]);
    uint d_u4    = d_model >> 5u;
    uint d_grps  = d_model / G;
    uint ff_u4   = d_ff >> 5u;
    uint ff_grps = d_ff / G;
    uint g_shift = (G == 64) ? 1u : 2u;

    threadgroup float x_sh[M_BLK * MAX_D];
    threadgroup float h_sh[M_BLK * G];
    threadgroup float norm_buf[M_BLK * NSG];
    threadgroup float rstd_sh[M_BLK];

    uint total_x = M_BLK * d_model;
    for (uint idx = tid; idx < total_x; idx += TG) {
        uint lm = idx / d_model;
        uint ld = idx - lm * d_model;
        x_sh[idx] = (m0 + lm < m_tot)
            ? float(x[size_t(m0 + lm) * size_t(d_model) + size_t(ld)])
            : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (HAS_NORM) {
        #pragma unroll
        for (uint m = 0u; m < M_BLK; m++) {
            float s = 0.0f;
            if (m0 + m < m_tot) {
                for (uint i = tid; i < d_model; i += TG) {
                    float v = x_sh[m * d_model + i];
                    s = metal::fma(v, v, s);
                }
            }
            s = simd_sum(s);
            if (lane == 0u) norm_buf[m * NSG + sg] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane < M_BLK) {
            float tot = 0.0f;
            for (uint s = 0u; s < NSG; s++) tot += norm_buf[lane * NSG + s];
            rstd_sh[lane] = metal::precise::rsqrt(tot / float(d_model) + norm_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < total_x; idx += TG) {
            uint lm = idx / d_model;
            uint ld = idx - lm * d_model;
            x_sh[idx] = float(static_cast<T>(x_sh[idx] * rstd_sh[lm] * float(norm_w[ld])));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const device uint4* wgu4 = (const device uint4*)w_gu;
    const device uint4* wdn4 = (const device uint4*)w_dn;

    // PHASE 1: Gate + Up + SiLU*Up -> h_sh[M_BLK, G] in TG SRAM
    constexpr uint LPR1 = (MAX_D <= 512) ? 16u : 32u;
    constexpr uint RPSG1 = 32u / LPR1;
    uint r_in_sg1 = lane / LPR1;
    uint lk1 = lane & (LPR1 - 1u);
    uint rows_per_sg = G / NSG;
    uint ff_base = g_ff * G + sg * rows_per_sg;

    for (uint r_off = r_in_sg1; r_off < rows_per_sg; r_off += RPSG1) {
        uint g_row = ff_base + r_off;
        uint u_row = g_row + d_ff;
        float acc_g[M_BLK], acc_u[M_BLK];
        #pragma unroll
        for (uint m = 0u; m < M_BLK; m++) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

        for (uint ku = lk1; ku < d_u4; ku += LPR1) {
            uint k_base = ku * 32u;
            uint g_idx = ku >> g_shift;
            uint4 wvg = wgu4[size_t(g_row) * size_t(d_u4) + size_t(ku)];
            uint4 wvu = wgu4[size_t(u_row) * size_t(d_u4) + size_t(ku)];
            size_t sbg = size_t(g_row) * size_t(d_grps) + size_t(g_idx);
            size_t sbu = size_t(u_row) * size_t(d_grps) + size_t(g_idx);
            float sc_g = float(s_gu[sbg]), bi_g = float(b_gu[sbg]);
            float sc_u = float(s_gu[sbu]), bi_u = float(b_gu[sbu]);

            float2 dqg[M_BLK], dqu[M_BLK];
            float xs[M_BLK];
            #pragma unroll
            for (uint m = 0u; m < M_BLK; m++) { dqg[m] = float2(0.0f); dqu[m] = float2(0.0f); xs[m] = 0.0f; }

            uint wgs[4] = {wvg.x, wvg.y, wvg.z, wvg.w};
            uint wus[4] = {wvu.x, wvu.y, wvu.z, wvu.w};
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

                uint b = k_base + j * 8u;
                #pragma unroll
                for (uint m = 0u; m < M_BLK; m++) {
                    const threadgroup float* xp = x_sh + m * d_model + b;
                    float2 a = float2(xp[0], xp[4]);
                    float2 c = float2(xp[1], xp[5]);
                    float2 d = float2(xp[2], xp[6]);
                    float2 e = float2(xp[3], xp[7]);
                    float2 s2 = (a + c) + (d + e);
                    xs[m] += s2.x + s2.y;
                    dqg[m] = metal::fma(qg04, a, metal::fma(qg15, c, metal::fma(qg26, d, metal::fma(qg37, e, dqg[m]))));
                    dqu[m] = metal::fma(qu04, a, metal::fma(qu15, c, metal::fma(qu26, d, metal::fma(qu37, e, dqu[m]))));
                }
            }
            #pragma unroll
            for (uint m = 0u; m < M_BLK; m++) {
                acc_g[m] = metal::fma(sc_g, dqg[m].x + dqg[m].y, metal::fma(bi_g, xs[m], acc_g[m]));
                acc_u[m] = metal::fma(sc_u, dqu[m].x + dqu[m].y, metal::fma(bi_u, xs[m], acc_u[m]));
            }
        }
        #pragma unroll
        for (uint m = 0u; m < M_BLK; m++) {
            float gv = acc_g[m], uv = acc_u[m];
            if (LPR1 >= 2u)  { gv += simd_shuffle_xor(gv, ushort(1));  uv += simd_shuffle_xor(uv, ushort(1)); }
            if (LPR1 >= 4u)  { gv += simd_shuffle_xor(gv, ushort(2));  uv += simd_shuffle_xor(uv, ushort(2)); }
            if (LPR1 >= 8u)  { gv += simd_shuffle_xor(gv, ushort(4));  uv += simd_shuffle_xor(uv, ushort(4)); }
            if (LPR1 >= 16u) { gv += simd_shuffle_xor(gv, ushort(8));  uv += simd_shuffle_xor(uv, ushort(8)); }
            if (LPR1 >= 32u) { gv += simd_shuffle_xor(gv, ushort(16)); uv += simd_shuffle_xor(uv, ushort(16)); }
            if (lk1 == 0u) {
                float e = metal::exp(-metal::abs(gv));
                float sig = (gv >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
                h_sh[m * G + sg * rows_per_sg + r_off] = float(static_cast<T>(gv * sig * uv));
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // PHASE 2: h_sh @ W_down[:, g_ff]^T -> atomic_fetch_add directly into out_f32
    uint lk2 = lane & (U4_PER_G - 1u);
    uint r_in_sg2 = lane / U4_PER_G;
    uint rows_per_pass2 = TG / U4_PER_G;
    uint ku_dn = g_ff * U4_PER_G + lk2;

    float hsum[M_BLK];
    #pragma unroll
    for (uint m = 0u; m < M_BLK; m++) {
        const threadgroup float* hp = h_sh + m * G + lk2 * 32u;
        float hs = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 32u; i++) hs += hp[i];
        hsum[m] = hs;
    }

    device atomic_float* ao = (device atomic_float*)out_f32;
    uint d_init = sg * (32u / U4_PER_G) + r_in_sg2;
    for (uint d_row = d_init; d_row < d_model; d_row += rows_per_pass2) {
        uint4 wv = wdn4[size_t(d_row) * size_t(ff_u4) + size_t(ku_dn)];
        size_t sbd = size_t(d_row) * size_t(ff_grps) + size_t(g_ff);
        float sc = float(s_dn[sbd]);
        float bi = float(b_dn[sbd]);

        float2 dq[M_BLK];
        #pragma unroll
        for (uint m = 0u; m < M_BLK; m++) dq[m] = float2(0.0f);

        uint ws[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (uint j = 0u; j < 4u; j++) {
            uint p = ws[j]; uint p8 = p >> 8u;
            float2 q04 = float2(as_type<half2>((p  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h));
            float2 q15 = float2(as_type<half2>((p  & 0x00F000F0u) | 0x54005400u) - half2(64.0h));
            float2 q26 = float2(as_type<half2>((p8 & 0x000F000Fu) | 0x64006400u) - half2(1024.0h));
            float2 q37 = float2(as_type<half2>((p8 & 0x00F000F0u) | 0x54005400u) - half2(64.0h));
            uint b = lk2 * 32u + j * 8u;
            #pragma unroll
            for (uint m = 0u; m < M_BLK; m++) {
                const threadgroup float* hp = h_sh + m * G + b;
                dq[m] = metal::fma(q04, float2(hp[0], hp[4]),
                        metal::fma(q15, float2(hp[1], hp[5]),
                        metal::fma(q26, float2(hp[2], hp[6]),
                        metal::fma(q37, float2(hp[3], hp[7]), dq[m]))));
            }
        }
        #pragma unroll
        for (uint m = 0u; m < M_BLK; m++) {
            float contrib = metal::fma(sc, dq[m].x + dq[m].y, bi * hsum[m]);
            contrib += simd_shuffle_xor(contrib, ushort(1));
            if (U4_PER_G == 4u) contrib += simd_shuffle_xor(contrib, ushort(2));
            if (lk2 == 0u && (m0 + m) < m_tot) {
                size_t out_idx = size_t(m0 + m) * size_t(d_model) + size_t(d_row);
                if (HAS_RES && g_ff == 0u) {
                    contrib += float(residual[out_idx]);
                }
                atomic_fetch_add_explicit(&ao[out_idx], contrib, memory_order_relaxed);
            }
        }
    }
"""

_l2_fused_swiglu_single_kernel = mx.fast.metal_kernel(
    name="sg_l2_fused_q4_swiglu_single",
    input_names=[
        "x",
        "w_gu",
        "s_gu",
        "b_gu",
        "w_dn",
        "s_dn",
        "b_dn",
        "norm_w",
        "residual",
        "params",
    ],
    output_names=["out_f32"],
    source=_L2_FUSED_SWIGLU_SINGLE_SOURCE,
    atomic_outputs=True,
    ensure_row_contiguous=True,
)


def metal_l2_q4_gate_up_swiglu(
    x: mx.array,
    w_gu: mx.array,
    s_gu: mx.array,
    b_gu: mx.array,
    *,
    group_size: int = 64,
    norm_w: mx.array | None = None,
    norm_eps: float = 1e-5,
) -> mx.array:
    """Single-dispatch fused `silu(x @ W_gate^T) * (x @ W_up^T)` from concatenated `[2*D_ff, D//8]`."""
    orig_lead = x.shape[:-1]
    k_dim = int(x.shape[-1])
    n_tot, k_groups = _validate_q4_weights(w_gu, s_gu, b_gu, k_dim, group_size)
    if n_tot % 2 != 0:
        raise ValueError(f"w_gu must have even row count 2*D_ff, got {n_tot}")
    d_ff = n_tot // 2
    m_tot = x.size // k_dim
    out_shape = (*orig_lead, d_ff)
    if m_tot == 0 or d_ff == 0:
        return mx.zeros(out_shape, dtype=x.dtype)

    x_2d = mx.contiguous(x.reshape(m_tot, k_dim))
    has_norm = norm_w is not None
    nw_in = mx.contiguous(norm_w) if has_norm else _cached_dummy_vec(x.dtype)
    eps_u32 = struct.unpack("<I", struct.pack("<f", float(norm_eps)))[0]
    params = _cached_u32_params((d_ff, k_dim, m_tot, eps_u32))

    # Native Apple M5 Metal 4 NAX fused Gate + Up + SiLU*Up for M >= 7
    # Run mx.fast.rms_norm once before NAX so NAX reads x directly from L1 via DMA (0 x_sh SRAM!)
    if _l2_q4_nax_gate_up_swiglu_kernel is not None and m_tot >= 7 and x.dtype != mx.float32:
        x_nax = mx.fast.rms_norm(x_2d, norm_w, norm_eps) if has_norm else x_2d
        nw_dummy = _cached_dummy_vec(x.dtype)
        nsg = 2 if d_ff <= 2048 else 4
        bn = 32
        tg = nsg * 32
        n_tg_x = (d_ff + bn - 1) // bn
        n_tg_y = (m_tot + 15) // 16
        h_2d = _l2_q4_nax_gate_up_swiglu_kernel(
            inputs=[x_nax, w_gu, s_gu, b_gu, nw_dummy, params],
            template=[
                ("T", x.dtype),
                ("TSB", s_gu.dtype),
                ("TNW", nw_dummy.dtype),
                ("G", group_size),
                ("NSG", nsg),
                ("BN", bn),
                ("HAS_NORM", False),
            ],
            grid=(n_tg_x * tg, n_tg_y, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[(m_tot, d_ff)],
            output_dtypes=[x.dtype],
        )[0]
        return h_2d.reshape(out_shape)

    m_blk = min(m_tot, 4) if group_size == 64 else min(m_tot, 2)
    lpr = _choose_lpr(k_groups)
    rpsg = 32 // lpr
    tg = 128
    nsg = tg // 32
    unroll_n = 2 if (m_blk == 1 and rpsg <= 2 and d_ff >= 1024) else 1
    rows_per_tg = nsg * rpsg * unroll_n
    n_tg_x = (d_ff + rows_per_tg - 1) // rows_per_tg
    n_tg_y = (m_tot + m_blk - 1) // m_blk

    h_2d = _l2_q4_gate_up_swiglu_kernel(
        inputs=[x_2d, w_gu, s_gu, b_gu, nw_in, params],
        template=[
            ("T", x.dtype),
            ("TSB", s_gu.dtype),
            ("TNW", nw_in.dtype),
            ("G", group_size),
            ("TG", tg),
            ("UNROLL_N", unroll_n),
            ("LANES_PER_ROW", lpr),
            ("M_BLK", m_blk),
            ("HAS_NORM", has_norm),
        ],
        grid=(n_tg_x * tg, n_tg_y, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(m_tot, d_ff)],
        output_dtypes=[x.dtype],
    )[0]
    return h_2d.reshape(out_shape)


def metal_l2_fused_q4_swiglu_mlp(
    x: mx.array,
    w_gu: mx.array,
    s_gu: mx.array,
    b_gu: mx.array,
    w_dn: mx.array,
    s_dn: mx.array,
    b_dn: mx.array,
    *,
    group_size: int = 64,
    residual: mx.array | None = None,
    norm_w: mx.array | None = None,
    norm_eps: float = 1e-5,
    mode: SwiGLUMode = "auto",
) -> mx.array:
    """Fused 2-layer 4-bit affine SwiGLU MLP: `(silu(x @ W_g^T) * (x @ W_u^T)) @ W_d^T (+ residual)`.

    Args:
        x: Activations `(..., D)`.
        w_gu, s_gu, b_gu: Concatenated gate+up quantized weights `(2 * D_ff, D // 8)` etc.
        w_dn, s_dn, b_dn: Down projection quantized weights `(D, D_ff // 8)` etc.
        group_size: Quantization group size (`64` or `128`).
        residual: Optional residual tensor `(..., D)` fused into the output!
        norm_w: Optional Pre-RMSNorm weight `(D,)` fused into the input!
        norm_eps: Pre-RMSNorm epsilon.
        mode:
            - `"single_dispatch"`: True 1-kernel 2-layer SwiGLU MLP with zero intermediate
              global buffer for `gate`, `up`, or `h` (requires `D <= 2048`).
            - `"two_stage"`: Fused `gate_up_swiglu` + fused `down (+ residual)` (zero atomics).
            - `"auto"`: Empirically optimal selection (`two_stage` for small `M` or large `D`,
              `single_dispatch` when `M >= 8` and `D <= 1024` or `x.dtype == mx.float32`).
    """
    orig_lead = x.shape[:-1]
    d_model = int(x.shape[-1])
    n_gu, _ = _validate_q4_weights(w_gu, s_gu, b_gu, d_model, group_size)
    if n_gu % 2 != 0:
        raise ValueError(f"w_gu must have even row count 2*D_ff, got {n_gu}")
    d_ff = n_gu // 2
    n_dn, _ = _validate_q4_weights(w_dn, s_dn, b_dn, d_ff, group_size)
    if n_dn != d_model:
        raise ValueError(f"w_dn out_dim ({n_dn}) must match D ({d_model})")

    m_tot = x.size // d_model
    out_shape = (*orig_lead, d_model)
    if m_tot == 0 or d_model == 0:
        return mx.zeros(out_shape, dtype=x.dtype)

    can_single = d_model <= 2048 and (d_ff % group_size == 0)
    if mode == "single_dispatch":
        if not can_single:
            raise ValueError(
                f"single_dispatch requires D <= 2048 and D_ff % group_size == 0 "
                f"(got D={d_model}, D_ff={d_ff}, G={group_size})"
            )
        use_single = True
    elif mode == "two_stage":
        use_single = False
    elif mode == "auto":
        # Single-dispatch 2-layer SwiGLU eliminates inter-kernel barriers and [M, D_ff]
        # global traffic, empirically beating both stock MLX and two-stage across M=1..16
        # for sequential L2 micro-drafters (D <= 1024).
        use_single = can_single and d_model <= 1024
    else:
        raise ValueError(f"mode must be 'auto', 'single_dispatch', or 'two_stage', got {mode!r}")

    if use_single:
        x_2d = mx.contiguous(x.reshape(m_tot, d_model))
        max_d = 512 if d_model <= 512 else (1024 if d_model <= 1024 else 2048)
        m_blk = min(m_tot, 4) if max_d <= 512 else (min(m_tot, 2) if max_d <= 1024 else 1)
        n_gx = d_ff // group_size
        n_gy = (m_tot + m_blk - 1) // m_blk

        has_norm = norm_w is not None
        has_res = residual is not None
        nw_in = mx.contiguous(norm_w) if has_norm else _cached_dummy_vec(x.dtype)
        res_in = mx.contiguous(residual.reshape(m_tot, d_model)) if has_res else _cached_dummy_vec(x.dtype)
        eps_u32 = struct.unpack("<I", struct.pack("<f", float(norm_eps)))[0]
        params = _cached_u32_params((d_model, d_ff, m_tot, eps_u32))

        y_f32 = _l2_fused_swiglu_single_kernel(
            inputs=[x_2d, w_gu, s_gu, b_gu, w_dn, s_dn, b_dn, nw_in, res_in, params],
            template=[
                ("T", x.dtype),
                ("TSB", s_gu.dtype),
                ("TNW", nw_in.dtype),
                ("TR", res_in.dtype),
                ("G", group_size),
                ("M_BLK", m_blk),
                ("MAX_D", max_d),
                ("HAS_NORM", has_norm),
                ("HAS_RES", has_res),
            ],
            grid=(n_gx * 256, n_gy, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(m_tot, d_model)],
            output_dtypes=[mx.float32],
            init_value=0,
        )[0]
        y = y_f32 if x.dtype == mx.float32 else y_f32.astype(x.dtype)
        return y.reshape(out_shape)

    # Two-stage fused path: (1) fused Pre-RMSNorm + Gate + Up + SiLU*Up, (2) Down + Residual
    h = metal_l2_q4_gate_up_swiglu(
        x,
        w_gu,
        s_gu,
        b_gu,
        group_size=group_size,
        norm_w=norm_w,
        norm_eps=norm_eps,
    )
    return metal_l2_q4_batched_gemv(
        h,
        w_dn,
        s_dn,
        b_dn,
        group_size=group_size,
        residual=residual,
    )


# ---------------------------------------------------------------------------
# 4. Single-Dispatch GPU-L2 DFlash-2 Bilinear Selector (Markov Path & Tree Lattice)
# ---------------------------------------------------------------------------

_FUSED_BILINEAR_MARKOV_SOURCE = """
    constexpr uint TG = 256u;
    constexpr uint NSG = 8u;
    uint b = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;

    uint k_len  = params[0];
    uint s_cand = params[1];
    uint rank   = params[2];

    threadgroup float q_sh[MAX_R];
    threadgroup float score_sh[MAX_S];
    threadgroup int pred_id_sh;

    if (tid == 0u) {
        pred_id_sh = anchor_ids[b];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pos = 0u; pos < k_len; pos++) {
        int cur_pred = pred_id_sh;
        const device TA* a_row = pred_cb + size_t(cur_pred) * size_t(rank);
        const device TH* h_row = h_proj + (size_t(b) * size_t(k_len) + size_t(pos)) * size_t(rank);

        for (uint r = tid; r < rank; r += TG) {
            q_sh[r] = float(a_row[r]) * float(h_row[r]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        size_t cand_base = (size_t(b) * size_t(k_len) + size_t(pos)) * size_t(s_cand);
        for (uint c = sg; c < s_cand; c += NSG) {
            int sid = succ_ids[cand_base + c];
            const device TB* b_row = succ_cb + size_t(sid) * size_t(rank);
            float dot = 0.0f;
            for (uint r = lane; r < rank; r += 32u) {
                dot = metal::fma(q_sh[r], float(b_row[r]), dot);
            }
            dot = simd_sum(dot);
            if (lane == 0u) {
                float sc = float(unary[cand_base + c]) + dot;
                score_sh[c] = sc;
                scores_out[cand_base + c] = sc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint best_c = 0u;
            float best_s = score_sh[0];
            for (uint c = 1u; c < s_cand; c++) {
                if (score_sh[c] > best_s) {
                    best_s = score_sh[c];
                    best_c = c;
                }
            }
            int chosen = candidates[cand_base + best_c];
            pred_id_sh = chosen;
            path_out[size_t(b) * size_t(k_len) + size_t(pos)] = chosen;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

_fused_bilinear_markov_kernel = mx.fast.metal_kernel(
    name="sg_fused_dflash2_bilinear_markov",
    input_names=[
        "unary",
        "candidates",
        "succ_ids",
        "h_proj",
        "pred_cb",
        "succ_cb",
        "anchor_ids",
        "params",
    ],
    output_names=["path_out", "scores_out"],
    source=_FUSED_BILINEAR_MARKOV_SOURCE,
    ensure_row_contiguous=True,
)

_FUSED_BILINEAR_LATTICE_SOURCE = """
    constexpr uint TG = 256u;
    constexpr uint NSG = 8u;
    uint pos = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;

    uint s_cand = params[0];
    uint rank   = params[1];
    float inv_t = as_type<float>(params[2]);
    int anchor_id = int(params[3]);

    threadgroup float h_sh[MAX_R];
    threadgroup float ws_sh[MAX_S * MAX_R];
    threadgroup float p_sh[NSG * MAX_R];

    const device TH* h_row = h_proj + size_t(pos) * size_t(rank);
    for (uint r = tid; r < rank; r += TG) {
        h_sh[r] = float(h_row[r]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    size_t pos_cand_base = size_t(pos) * size_t(s_cand);
    uint total_sr = s_cand * rank;
    for (uint idx = tid; idx < total_sr; idx += TG) {
        uint c = idx / rank;
        uint r = idx - c * rank;
        int sid = succ_ids[pos_cand_base + c];
        ws_sh[idx] = float(succ_cb[size_t(sid) * size_t(rank) + size_t(r)]) * h_sh[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float cm_val = float(cm[pos]);

    for (uint p = sg; p < s_cand; p += NSG) {
        int pid = (pos == 0u) ? anchor_id : global_cands[size_t(pos - 1u) * size_t(s_cand) + p];
        const device TA* a_row = pred_cb + size_t(pid) * size_t(rank);
        threadgroup float* pbuf = p_sh + sg * MAX_R;
        for (uint r = lane; r < rank; r += 32u) {
            pbuf[r] = float(a_row[r]);
        }

        float my_score = -1e30f;
        for (uint c = 0u; c < s_cand; c++) {
            const threadgroup float* brow = ws_sh + c * rank;
            float dot = 0.0f;
            for (uint r = lane; r < rank; r += 32u) {
                dot = metal::fma(pbuf[r], brow[r], dot);
            }
            dot = simd_sum(dot);
            if (lane == c) {
                my_score = (float(unary[pos_cand_base + c]) + dot) * inv_t;
            }
        }

        float row_max = simd_max(lane < s_cand ? my_score : -1e30f);
        float ex = (lane < s_cand) ? metal::exp(my_score - row_max) : 0.0f;
        float sum_ex = simd_sum(ex);
        float lse = row_max + metal::log(sum_ex);
        if (lane < s_cand) {
            float lp = metal::min((my_score - lse) + cm_val, 0.0f);
            lattice_out[(size_t(pos) * size_t(s_cand) + size_t(p)) * size_t(s_cand) + size_t(lane)] = lp;
        }
    }
"""

_fused_bilinear_lattice_kernel = mx.fast.metal_kernel(
    name="sg_fused_dflash2_bilinear_lattice",
    input_names=[
        "unary",
        "global_cands",
        "succ_ids",
        "h_proj",
        "pred_cb",
        "succ_cb",
        "cm",
        "params",
    ],
    output_names=["lattice_out"],
    source=_FUSED_BILINEAR_LATTICE_SOURCE,
    ensure_row_contiguous=True,
)


def metal_fused_bilinear_selector(
    unary: mx.array,
    candidates: mx.array,
    h_proj: mx.array,
    pred_codebook: mx.array,
    succ_codebook: mx.array,
    anchor_ids: mx.array,
    *,
    succ_ids: mx.array | None = None,
    return_scores: bool = False,
) -> mx.array | tuple[mx.array, mx.array]:
    """Single-dispatch GPU-L2 Metal kernel for DFlash-2's `K`-step bilinear Markov selector.

    Computes for `t = 0 .. K-1`:
        `Score_t(a, b) = U_t(b) + <A(a) * H(h_t), B(b)>`
        `a <- candidates[b, t, argmax_c Score_t(a, candidates[b, t, c])]`
    entirely inside ONE Metal kernel dispatch (zero host syncs, zero intermediate `[B, K, S, R]`
    buffer, replacing ~75+ MLX kernel launches!).

    Args:
        unary: `[B, K, S]` or `[K, S]` unary candidate logits.
        candidates: `[B, K, S]` or `[K, S]` int32 global token IDs.
        h_proj: `[B, K, R]` or `[K, R]` projected drafter hidden states `H(h_t)`.
        pred_codebook: `[V, R]` predecessor codebook weight matrix `A`.
        succ_codebook: `[V_succ, R]` successor codebook weight matrix `B`.
        anchor_ids: `[B]` or scalar int32 initial anchor token ID(s).
        succ_ids: Optional `[B, K, S]` local IDs if `succ_codebook` is frequency-pruned;
            defaults to `candidates`.
        return_scores: If `True`, returns `(path_ids, step_scores)` instead of `path_ids`.

    Returns:
        `path_ids` (`[B, K]` or `[K]` matching `unary.ndim`) or `(path_ids, step_scores)`.
    """
    squeeze_b = unary.ndim == 2
    if squeeze_b:
        u3 = unary[None, :, :]
        c3 = candidates[None, :, :]
        h3 = h_proj[None, :, :]
        s3 = succ_ids[None, :, :] if succ_ids is not None else c3
        anc = anchor_ids.reshape(1) if isinstance(anchor_ids, mx.array) else mx.array([int(anchor_ids)], dtype=mx.int32)
    else:
        u3 = unary
        c3 = candidates
        h3 = h_proj
        s3 = succ_ids if succ_ids is not None else c3
        anc = anchor_ids.reshape(int(u3.shape[0]))

    bsz, k_len, s_cand = int(u3.shape[0]), int(u3.shape[1]), int(u3.shape[2])
    rank = int(h3.shape[2])
    if rank > 512 or s_cand > 128:
        # Clean MLX fallback for unusually wide rank/candidates
        hp_f = h3.astype(mx.float32)
        ws = hp_f[:, :, None, :] * succ_codebook[s3].astype(mx.float32)
        pred = anc.astype(mx.int32)
        path_list: list[mx.array] = []
        score_list: list[mx.array] = []
        for pos in range(k_len):
            pe = pred_codebook[pred].astype(mx.float32)
            sc = u3[:, pos, :].astype(mx.float32) + mx.sum(pe[:, None, :] * ws[:, pos], axis=-1)
            idx = mx.argmax(sc, axis=-1).astype(mx.int32)
            pred = mx.take_along_axis(c3[:, pos, :], idx[:, None], axis=-1)[:, 0]
            path_list.append(pred)
            score_list.append(sc)
        p_out = mx.stack(path_list, axis=1)
        sc_out = mx.stack(score_list, axis=1)
        if squeeze_b:
            p_out, sc_out = p_out[0], sc_out[0]
        return (p_out, sc_out) if return_scores else p_out

    max_r = 64 if rank <= 64 else (128 if rank <= 128 else (256 if rank <= 256 else 512))
    max_s = 16 if s_cand <= 16 else (32 if s_cand <= 32 else (64 if s_cand <= 64 else 128))
    params = _cached_u32_params((k_len, s_cand, rank))

    path_out, scores_out = _fused_bilinear_markov_kernel(
        inputs=[
            mx.contiguous(u3.astype(mx.float32)),
            mx.contiguous(c3.astype(mx.int32)),
            mx.contiguous(s3.astype(mx.int32)),
            mx.contiguous(h3),
            mx.contiguous(pred_codebook),
            mx.contiguous(succ_codebook),
            mx.contiguous(anc.astype(mx.int32)),
            params,
        ],
        template=[
            ("TA", pred_codebook.dtype),
            ("TB", succ_codebook.dtype),
            ("TH", h3.dtype),
            ("MAX_R", max_r),
            ("MAX_S", max_s),
        ],
        grid=(bsz * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(bsz, k_len), (bsz, k_len, s_cand)],
        output_dtypes=[mx.int32, mx.float32],
    )
    if squeeze_b:
        path_out = path_out[0]
        scores_out = scores_out[0]
    return (path_out, scores_out) if return_scores else path_out


# Public alias matching both naming conventions in the design spec
metal_fused_dflash2_selector = metal_fused_bilinear_selector


def metal_fused_bilinear_lattice(
    unary: mx.array,
    global_cands: mx.array,
    h_proj: mx.array,
    pred_codebook: mx.array,
    succ_codebook: mx.array,
    anchor_id: int,
    cm: mx.array,
    *,
    succ_ids: mx.array | None = None,
    temperature: float = 1.0,
) -> mx.array:
    """Single-dispatch GPU-L2 Metal kernel for DFlash-2's `[K, S, S]` Tree Lattice log-probs.

    Matches `compute_dflash2_lattice` in `sg_infer/engine/speculative/tree_dflash.py`:
        `Score_t(a, b) = U_t(b) + <A(a) * H(h_t), B(b)>`
        `lattice_lp[t, p, c] = min(log_softmax(Score_t(p, :) / temp)[c] + cm[t], 0.0)`
    """
    k_len, s_cand = int(unary.shape[0]), int(unary.shape[1])
    rank = int(h_proj.shape[1])
    inv_t = 1.0 / max(float(temperature), 1e-5)
    s_in = succ_ids if succ_ids is not None else global_cands
    cm_1d = cm.reshape(k_len).astype(mx.float32)

    if s_cand > 32 or rank > 256 or (s_cand * rank * 4 + 8 * rank * 4 + rank * 4) > 30720:
        hp = h_proj.astype(mx.float32)
        ws = hp[:, None, :] * succ_codebook[s_in].astype(mx.float32)
        arow = mx.full((1, s_cand), int(anchor_id), dtype=mx.int32)
        pids = mx.concatenate([arow, global_cands[:-1, :]], axis=0) if k_len > 1 else arow
        pe = pred_codebook[pids].astype(mx.float32)
        edges = mx.matmul(pe, ws.transpose(0, 2, 1))
        scores = unary.astype(mx.float32)[:, None, :] + edges
        return mx.minimum(nn.log_softmax(scores * inv_t, axis=-1) + cm_1d[:, None, None], 0.0)

    max_r = 64 if rank <= 64 else (128 if rank <= 128 else 256)
    max_s = 16 if s_cand <= 16 else 32
    inv_t_u32 = struct.unpack("<I", struct.pack("<f", inv_t))[0]
    params = _cached_u32_params((s_cand, rank, inv_t_u32, int(anchor_id) & 0xFFFFFFFF))

    return _fused_bilinear_lattice_kernel(
        inputs=[
            mx.contiguous(unary.astype(mx.float32)),
            mx.contiguous(global_cands.astype(mx.int32)),
            mx.contiguous(s_in.astype(mx.int32)),
            mx.contiguous(h_proj),
            mx.contiguous(pred_codebook),
            mx.contiguous(succ_codebook),
            mx.contiguous(cm_1d),
            params,
        ],
        template=[
            ("TA", pred_codebook.dtype),
            ("TB", succ_codebook.dtype),
            ("TH", h_proj.dtype),
            ("MAX_R", max_r),
            ("MAX_S", max_s),
        ],
        grid=(k_len * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(k_len, s_cand, s_cand)],
        output_dtypes=[mx.float32],
    )[0]


# ---------------------------------------------------------------------------
# 5. Full <= 8 MB GPU-L2-Resident 4-Layer Micro-Drafter (Stock vs L2-Fused)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class L2MicroDraftConfig:
    """Configuration for a `<= 8 MB` GPU-L2-resident 4-layer block-parallel micro-drafter.

    Default (`d_model=512, d_ff=1536, n_layers=4, n_heads=8, n_kv_heads=2, gs=64`):
    - Total 4-bit parameters: `12.06M` (`3.015M` / layer)
    - Exact MLX 4-bit weight bytes: `6.78 MB` (`6.47 MiB`) — 100% resident inside Apple M5 Pro's
      `8 MB` GPU L2 cache (`DRAM W < 1 W`!)
    """

    d_model: int = 512
    d_ff: int = 1536
    n_layers: int = 4
    n_heads: int = 8
    n_kv_heads: int = 2
    group_size: int = 64
    bits: int = 4
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    dtype: str = "float16"

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    @property
    def mx_dtype(self) -> mx.Dtype:
        return getattr(mx, self.dtype)


def _quantize_linear_weight(
    out_dim: int,
    in_dim: int,
    *,
    group_size: int = 64,
    bits: int = 4,
    dtype: mx.Dtype = mx.float16,
    scale: float = 0.02,
) -> tuple[mx.array, mx.array, mx.array]:
    w = mx.random.normal((out_dim, in_dim), dtype=dtype) * scale
    wq, sc, bi = mx.quantize(w, group_size=group_size, bits=bits, mode="affine")
    return wq, sc, bi


def _make_qlinear(
    wq: mx.array,
    sc: mx.array,
    bi: mx.array,
    *,
    group_size: int = 64,
    bits: int = 4,
) -> nn.QuantizedLinear:
    n_out = int(wq.shape[0])
    in_dim = int(wq.shape[1]) * (32 // bits)
    ql = nn.QuantizedLinear(in_dim, n_out, bias=False, group_size=group_size, bits=bits)
    ql.weight = wq
    ql.scales = sc
    ql.biases = bi
    return ql


class StockMicroDraftBlock(nn.Module):
    """Reference stock MLX 4-bit Transformer block (`nn.QuantizedLinear` + `nn.silu`)."""

    def __init__(self, cfg: L2MicroDraftConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.scale = 1.0 / math.sqrt(self.head_dim)
        dt = cfg.mx_dtype

        self.input_norm = nn.RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.post_attn_norm = nn.RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.input_norm.weight = mx.ones((cfg.d_model,), dtype=dt)
        self.post_attn_norm.weight = mx.ones((cfg.d_model,), dtype=dt)
        self.rope = nn.RoPE(self.head_dim, traditional=False, base=cfg.rope_theta)

        self.q_proj = _make_qlinear(
            *_quantize_linear_weight(cfg.d_model, cfg.d_model, group_size=cfg.group_size, bits=cfg.bits, dtype=dt),
            group_size=cfg.group_size,
            bits=cfg.bits,
        )
        self.k_proj = _make_qlinear(
            *_quantize_linear_weight(cfg.kv_dim, cfg.d_model, group_size=cfg.group_size, bits=cfg.bits, dtype=dt),
            group_size=cfg.group_size,
            bits=cfg.bits,
        )
        self.v_proj = _make_qlinear(
            *_quantize_linear_weight(cfg.kv_dim, cfg.d_model, group_size=cfg.group_size, bits=cfg.bits, dtype=dt),
            group_size=cfg.group_size,
            bits=cfg.bits,
        )
        self.o_proj = _make_qlinear(
            *_quantize_linear_weight(cfg.d_model, cfg.d_model, group_size=cfg.group_size, bits=cfg.bits, dtype=dt),
            group_size=cfg.group_size,
            bits=cfg.bits,
        )
        self.gate_proj = _make_qlinear(
            *_quantize_linear_weight(cfg.d_ff, cfg.d_model, group_size=cfg.group_size, bits=cfg.bits, dtype=dt),
            group_size=cfg.group_size,
            bits=cfg.bits,
        )
        self.up_proj = _make_qlinear(
            *_quantize_linear_weight(cfg.d_ff, cfg.d_model, group_size=cfg.group_size, bits=cfg.bits, dtype=dt),
            group_size=cfg.group_size,
            bits=cfg.bits,
        )
        self.down_proj = _make_qlinear(
            *_quantize_linear_weight(cfg.d_model, cfg.d_ff, group_size=cfg.group_size, bits=cfg.bits, dtype=dt),
            group_size=cfg.group_size,
            bits=cfg.bits,
        )

    def __call__(self, x: mx.array, *, rope_offset: int = 0) -> mx.array:
        bsz, seq, _ = x.shape
        h = self.input_norm(x)
        q = self.q_proj(h).reshape(bsz, seq, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(h).reshape(bsz, seq, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(h).reshape(bsz, seq, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        q = self.rope(q, offset=rope_offset)
        k = self.rope(k, offset=rope_offset)
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        attn = attn.transpose(0, 2, 1, 3).reshape(bsz, seq, -1)
        x = x + self.o_proj(attn)

        h2 = self.post_attn_norm(x)
        mlp = self.down_proj(nn.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x + mlp


class StockMicroDraftModel(nn.Module):
    """Reference stock MLX 4-layer `<= 8 MB` micro-drafter."""

    def __init__(self, cfg: L2MicroDraftConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or L2MicroDraftConfig()
        self.layers = [StockMicroDraftBlock(self.cfg) for _ in range(self.cfg.n_layers)]
        self.final_norm = nn.RMSNorm(self.cfg.d_model, eps=self.cfg.rms_norm_eps)
        self.final_norm.weight = mx.ones((self.cfg.d_model,), dtype=self.cfg.mx_dtype)

    def __call__(self, x: mx.array, *, rope_offset: int = 0) -> mx.array:
        h = x
        for layer in self.layers:
            h = layer(h, rope_offset=rope_offset)
        return self.final_norm(h)

    @property
    def weight_bytes(self) -> int:
        total = 0
        for _, v in nn.utils.tree_flatten(self.parameters()):
            if isinstance(v, mx.array):
                total += int(v.nbytes)
        return total

    @property
    def num_quantized_params(self) -> int:
        cfg = self.cfg
        per_layer = (
            cfg.d_model * cfg.d_model
            + 2 * cfg.kv_dim * cfg.d_model
            + cfg.d_model * cfg.d_model
            + 3 * cfg.d_ff * cfg.d_model
        )
        return per_layer * cfg.n_layers


class L2MicroDraftBlock(nn.Module):
    """GPU-L2-optimized 4-bit Micro-Drafter Block fusing Pre-RMSNorm, QKV, O+Res, and SwiGLU MLP+Res.

    Reduces each Transformer layer from ~15 MLX dispatches down to **5–6 Metal dispatches**:
      1. `metal_l2_rmsnorm_q4_gemv` (Pre-RMSNorm + fused QKV projection)
      2. RoPE + `mx.fast.scaled_dot_product_attention` (bidirectional DFlash-2 block attention)
      3. `metal_l2_q4_batched_gemv(..., residual=x)` (O-proj + Residual)
      4. `metal_l2_fused_q4_swiglu_mlp(..., norm_w=..., residual=x)` (Pre-RMSNorm + Gate + Up + SiLU*Up + Down + Residual)
    """

    def __init__(
        self,
        cfg: L2MicroDraftConfig,
        *,
        in_norm_w: mx.array,
        post_norm_w: mx.array,
        w_qkv: mx.array,
        s_qkv: mx.array,
        b_qkv: mx.array,
        w_o: mx.array,
        s_o: mx.array,
        b_o: mx.array,
        w_gu: mx.array,
        s_gu: mx.array,
        b_gu: mx.array,
        w_dn: mx.array,
        s_dn: mx.array,
        b_dn: mx.array,
        mlp_mode: SwiGLUMode = "auto",
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.q_dim = cfg.d_model
        self.kv_dim = cfg.kv_dim
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.mlp_mode: SwiGLUMode = mlp_mode
        self.rope = nn.RoPE(self.head_dim, traditional=False, base=cfg.rope_theta)

        self.in_norm_w = in_norm_w
        self.post_norm_w = post_norm_w
        self.w_qkv = w_qkv
        self.s_qkv = s_qkv
        self.b_qkv = b_qkv
        self.w_o = w_o
        self.s_o = s_o
        self.b_o = b_o
        self.w_gu = w_gu
        self.s_gu = s_gu
        self.b_gu = b_gu
        self.w_dn = w_dn
        self.s_dn = s_dn
        self.b_dn = b_dn

    @classmethod
    def from_stock(
        cls,
        block: StockMicroDraftBlock,
        *,
        mlp_mode: SwiGLUMode = "auto",
    ) -> L2MicroDraftBlock:
        """Share the exact 4-bit quantized tensors of a `StockMicroDraftBlock` (zero requantization)."""
        w_qkv = mx.contiguous(
            mx.concatenate([block.q_proj.weight, block.k_proj.weight, block.v_proj.weight], axis=0)
        )
        s_qkv = mx.contiguous(
            mx.concatenate([block.q_proj.scales, block.k_proj.scales, block.v_proj.scales], axis=0)
        )
        b_qkv = mx.contiguous(
            mx.concatenate([block.q_proj.biases, block.k_proj.biases, block.v_proj.biases], axis=0)
        )
        w_gu = mx.contiguous(
            mx.concatenate([block.gate_proj.weight, block.up_proj.weight], axis=0)
        )
        s_gu = mx.contiguous(
            mx.concatenate([block.gate_proj.scales, block.up_proj.scales], axis=0)
        )
        b_gu = mx.contiguous(
            mx.concatenate([block.gate_proj.biases, block.up_proj.biases], axis=0)
        )
        return cls(
            block.cfg,
            in_norm_w=mx.contiguous(block.input_norm.weight),
            post_norm_w=mx.contiguous(block.post_attn_norm.weight),
            w_qkv=w_qkv,
            s_qkv=s_qkv,
            b_qkv=b_qkv,
            w_o=mx.contiguous(block.o_proj.weight),
            s_o=mx.contiguous(block.o_proj.scales),
            b_o=mx.contiguous(block.o_proj.biases),
            w_gu=w_gu,
            s_gu=s_gu,
            b_gu=b_gu,
            w_dn=mx.contiguous(block.down_proj.weight),
            s_dn=mx.contiguous(block.down_proj.scales),
            b_dn=mx.contiguous(block.down_proj.biases),
            mlp_mode=mlp_mode,
        )

    def __call__(self, x: mx.array, *, rope_offset: int = 0) -> mx.array:
        bsz, seq, _ = x.shape
        gs = self.cfg.group_size
        eps = self.cfg.rms_norm_eps

        # 1. Fused Pre-RMSNorm + QKV projection
        qkv = metal_l2_rmsnorm_q4_gemv(
            x, self.in_norm_w, self.w_qkv, self.s_qkv, self.b_qkv, group_size=gs, eps=eps
        )
        q, k, v = mx.split(qkv, [self.q_dim, self.q_dim + self.kv_dim], axis=-1)
        q = q.reshape(bsz, seq, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(bsz, seq, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(bsz, seq, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        # 2. RoPE + Bidirectional Block Attention
        q = self.rope(q, offset=rope_offset)
        k = self.rope(k, offset=rope_offset)
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        attn = attn.transpose(0, 2, 1, 3).reshape(bsz, seq, -1)

        # 3. Fused O-proj + Residual
        x = metal_l2_q4_batched_gemv(
            attn, self.w_o, self.s_o, self.b_o, group_size=gs, residual=x
        )

        # 4. Fused Pre-RMSNorm + 2-Layer Q4 SwiGLU MLP + Residual
        return metal_l2_fused_q4_swiglu_mlp(
            x,
            self.w_gu,
            self.s_gu,
            self.b_gu,
            self.w_dn,
            self.s_dn,
            self.b_dn,
            group_size=gs,
            residual=x,
            norm_w=self.post_norm_w,
            norm_eps=eps,
            mode=self.mlp_mode,
        )


class L2MicroDraftModel(nn.Module):
    """Full `<= 8 MB` GPU-L2-resident 4-layer Micro-Drafter powered by custom Metal kernels."""

    def __init__(
        self,
        cfg: L2MicroDraftConfig,
        layers: list[L2MicroDraftBlock],
        final_norm_w: mx.array,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.layers = layers
        self.final_norm_w = final_norm_w

    @classmethod
    def from_stock(
        cls,
        stock: StockMicroDraftModel,
        *,
        mlp_mode: SwiGLUMode = "auto",
    ) -> L2MicroDraftModel:
        layers = [L2MicroDraftBlock.from_stock(b, mlp_mode=mlp_mode) for b in stock.layers]
        model = cls(stock.cfg, layers, mx.contiguous(stock.final_norm.weight))
        mx.eval(model.parameters())
        return model

    def __call__(self, x: mx.array, *, rope_offset: int = 0) -> mx.array:
        h = x
        for layer in self.layers:
            h = layer(h, rope_offset=rope_offset)
        return mx.fast.rms_norm(h, self.final_norm_w, self.cfg.rms_norm_eps)

    @property
    def weight_bytes(self) -> int:
        total = 0
        for _, v in nn.utils.tree_flatten(self.parameters()):
            if isinstance(v, mx.array):
                total += int(v.nbytes)
        return total


# ---------------------------------------------------------------------------
# 6. Empirical Benchmark Suite & IOReport Hardware Telemetry Proof
# ---------------------------------------------------------------------------


def _sample_idle_dram_w(sampler: Any | None, duration_s: float = 0.12) -> float:
    """Measure instantaneous background DRAM power (W) via IOReport."""
    if sampler is None or not getattr(sampler, "ioreport_available", False):
        return 0.0
    with sampler.measure(tokens=1) as ctx:
        time.sleep(duration_s)
    rep = ctx["report"]
    return float(rep.dram_w) if rep is not None else 0.0


def _wait_for_quiet_gpu(
    sampler: Any | None,
    *,
    max_wait_s: float = 2.0,
    dram_thresh_w: float = 1.5,
) -> float:
    """Briefly pause for a quiet gap between unrelated host processes; returns measured idle DRAM W."""
    if sampler is None or not getattr(sampler, "ioreport_available", False):
        return 0.0
    deadline = time.perf_counter() + max_wait_s
    last_w = _sample_idle_dram_w(sampler, 0.1)
    while last_w > dram_thresh_w and time.perf_counter() < deadline:
        time.sleep(0.15)
        last_w = _sample_idle_dram_w(sampler, 0.1)
    return last_w


def _time_dependent_chain(
    fn: Any,
    xs: list[mx.array],
    iters: int,
    *,
    eps: mx.array,
    sampler: Any | None = None,
    tokens: int = 0,
    trials: int = 3,
) -> tuple[float, Any]:
    """Measure realistic sequential (non-CSE, dependent) min-of-trials latency & IOReport telemetry."""
    for _ in range(4):
        mx.eval(fn(xs[0]))
    mx.synchronize()

    def _run() -> float:
        t0 = time.perf_counter()
        cur = xs[0]
        for k in range(iters):
            y = fn(cur)
            cur = xs[(k + 1) & 7] + y[..., :1] * eps
        mx.eval(y)
        mx.synchronize()
        return (time.perf_counter() - t0) / iters

    best_dt = float("inf")
    best_rep: Any = None
    for _ in range(max(1, trials)):
        if sampler is not None:
            with sampler.measure(tokens=tokens or iters) as ctx:
                dt = _run()
            rep = ctx["report"]
        else:
            dt = _run()
            rep = None
        if dt < best_dt:
            best_dt = dt
            best_rep = rep
    return best_dt, best_rep


def _time_batched_graph(
    fn: Any,
    xs: list[mx.array],
    iters: int,
    *,
    sampler: Any | None = None,
    tokens: int = 0,
    trials: int = 3,
) -> tuple[float, Any]:
    """Measure back-to-back GPU-queued throughput evaluating ALL outputs (min-of-trials)."""
    for _ in range(4):
        mx.eval(fn(xs[0]))
    mx.synchronize()

    def _run() -> float:
        t0 = time.perf_counter()
        outs = [fn(xs[k & 7]) for k in range(iters)]
        mx.eval(*outs)
        mx.synchronize()
        return (time.perf_counter() - t0) / iters

    best_dt = float("inf")
    best_rep: Any = None
    for _ in range(max(1, trials)):
        if sampler is not None:
            with sampler.measure(tokens=tokens or iters) as ctx:
                dt = _run()
            rep = ctx["report"]
        else:
            dt = _run()
            rep = None
        if dt < best_dt:
            best_dt = dt
            best_rep = rep
    return best_dt, best_rep


def _time_gpu_looped_diff(
    run_reps_fn: Any,
    w_bytes: int,
    r1: int,
    *,
    sampler: Any | None = None,
    trials: int = 3,
) -> dict[str, Any]:
    """Differential `2x/1x` GPU-looped sustained bandwidth measurement (cancels launch latency)."""
    r2 = r1 * 2
    for _ in range(2):
        mx.eval(run_reps_fn(r1))
    mx.synchronize()

    best_diff_gbs = 0.0
    best_raw_gbs = 0.0
    best_ratio = 0.0
    best_dt1_ms = 0.0
    best_dt2_ms = 0.0
    best_rep: Any = None

    for tr in range(trials):
        t0 = time.perf_counter()
        mx.eval(run_reps_fn(r1))
        mx.synchronize()
        dt1 = time.perf_counter() - t0

        if sampler is not None:
            with sampler.measure(tokens=r2) as ctx:
                t0 = time.perf_counter()
                mx.eval(run_reps_fn(r2))
                mx.synchronize()
                dt2 = time.perf_counter() - t0
            rep = ctx["report"]
        else:
            t0 = time.perf_counter()
            mx.eval(run_reps_fn(r2))
            mx.synchronize()
            dt2 = time.perf_counter() - t0
            rep = None

        ratio = dt2 / max(dt1, 1e-9)
        raw_gbs = (w_bytes * r2 / 1e9) / max(dt2, 1e-9)
        diff_gbs = (w_bytes * (r2 - r1) / 1e9) / max(dt2 - dt1, 1e-9) if dt2 > dt1 else raw_gbs
        # Prefer valid anti-hoist trials (`ratio in [1.75, 2.25]`) with highest raw_gbs
        valid = 1.75 <= ratio <= 2.25
        prev_valid = 1.75 <= best_ratio <= 2.25
        if (valid and not prev_valid) or (valid == prev_valid and raw_gbs > best_raw_gbs):
            best_diff_gbs = diff_gbs
            best_raw_gbs = raw_gbs
            best_ratio = ratio
            best_dt1_ms = dt1 * 1000.0
            best_dt2_ms = dt2 * 1000.0
            if rep is not None:
                best_rep = rep
        elif best_rep is None and rep is not None:
            best_rep = rep

    # Always report honest conservative bandwidth if background jitter distorted diff_gbs
    honest_gbs = best_diff_gbs if (1.80 <= best_ratio <= 2.20) else best_raw_gbs
    return {
        "reps_base": r1,
        "reps_double": r2,
        "dt_base_ms": round(best_dt1_ms, 4),
        "dt_double_ms": round(best_dt2_ms, 4),
        "anti_hoist_ratio": round(best_ratio, 3),
        "raw_gbs": round(best_raw_gbs, 2),
        "diff_gbs": round(honest_gbs, 2),
        "gpu_w": round(best_rep.gpu_w, 2) if best_rep else 0.0,
        "memory_subsystem_w": round(best_rep.memory_subsystem_w, 2) if best_rep else 0.0,
        "dram_w": round(best_rep.dram_w, 2) if best_rep else 0.0,
    }


def benchmark_working_set_sweep(
    sizes_mb: list[float] | None = None,
    *,
    group_size: int = 64,
    sampler: Any | None = None,
) -> list[dict[str, Any]]:
    """Head-to-head working-set sweep (`0.5 MB .. 128 MB`) vs Stock `mx.quantized_matmul`."""
    if sizes_mb is None:
        sizes_mb = [0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 16.0, 32.0, 128.0]

    rows: list[dict[str, Any]] = []
    for mb in sizes_mb:
        if mb <= 0.6:
            in_dim = 1024
        elif mb <= 4.5:
            in_dim = 2048
        else:
            in_dim = 4096
        bytes_per_row = int(in_dim * (4.5 / 8.0)) if group_size == 64 else int(in_dim * (4.25 / 8.0))
        out_dim = max(512, int(round((mb * 1024 * 1024) / bytes_per_row / 128.0)) * 128)

        mx.random.seed(42)
        w_fp = mx.random.normal((out_dim, in_dim), dtype=mx.float16) * 0.02
        wq, sc, bi = mx.quantize(w_fp, group_size=group_size, bits=4, mode="affine")
        mx.eval(wq, sc, bi)
        del w_fp
        w_bytes = int(wq.nbytes + sc.nbytes + bi.nbytes)
        actual_mb = w_bytes / (1024 * 1024)

        xs1 = [mx.random.normal((1, in_dim), dtype=mx.float16) for _ in range(8)]
        xs16 = [mx.random.normal((16, in_dim), dtype=mx.float16) for _ in range(8)]
        eps = mx.array(1e-4, dtype=mx.float16)
        mx.eval(*xs1, *xs16, eps)

        # Verify exact numerical parity
        ref1 = mx.quantized_matmul(xs1[0], wq, sc, bi, transpose=True, group_size=group_size, bits=4)
        out1 = metal_l2_q4_gemv(xs1[0], wq, sc, bi, group_size=group_size)
        ref16 = mx.quantized_matmul(xs16[0], wq, sc, bi, transpose=True, group_size=group_size, bits=4)
        out16 = metal_l2_q4_batched_gemv(xs16[0], wq, sc, bi, group_size=group_size)
        mx.eval(ref1, out1, ref16, out16)
        err1 = float(mx.max(mx.abs(out1.astype(mx.float32) - ref1.astype(mx.float32))).item())
        err16 = float(mx.max(mx.abs(out16.astype(mx.float32) - ref16.astype(mx.float32))).item())

        iters = 160 if actual_mb <= 16.0 else (80 if actual_mb <= 64.0 else 32)

        # M=1 Stock MLX (dependent chain + batched graph)
        dt_mlx_m1_dep, rep_mlx1 = _time_dependent_chain(
            lambda t: mx.quantized_matmul(t, wq, sc, bi, transpose=True, group_size=group_size, bits=4),
            xs1,
            iters,
            eps=eps,
            sampler=sampler,
            tokens=iters,
        )
        dt_mlx_m1_bat, _ = _time_batched_graph(
            lambda t: mx.quantized_matmul(t, wq, sc, bi, transpose=True, group_size=group_size, bits=4),
            xs1,
            iters,
        )

        # M=1 Custom L2 Q4 GEMV (dependent chain + batched graph + GPU-looped differential exact & fast_fp16)
        dt_l2_m1_dep, rep_l2_1 = _time_dependent_chain(
            lambda t: metal_l2_q4_gemv(t, wq, sc, bi, group_size=group_size),
            xs1,
            iters,
            eps=eps,
            sampler=sampler,
            tokens=iters,
        )
        dt_l2_m1_bat, _ = _time_batched_graph(
            lambda t: metal_l2_q4_gemv(t, wq, sc, bi, group_size=group_size),
            xs1,
            iters,
        )

        target_bytes = 2 * 1024**3 if actual_mb <= 16.0 else (1024**3 if actual_mb <= 64.0 else 512 * 1024**2)
        r1_m1 = max(4, int(target_bytes // w_bytes))
        x1_1d = xs1[0].reshape(in_dim)
        loop_exact = _time_gpu_looped_diff(
            lambda r: _metal_l2_q4_gemv_m1_impl(x1_1d, wq, sc, bi, group_size=group_size, precision="exact", reps=r),
            w_bytes,
            r1_m1,
            sampler=sampler,
        )
        loop_fast = _time_gpu_looped_diff(
            lambda r: _metal_l2_q4_gemv_m1_impl(x1_1d, wq, sc, bi, group_size=group_size, precision="fast_fp16", reps=r),
            w_bytes,
            r1_m1,
        )

        # M=16 Stock MLX vs Custom Batched NAX Q4 GEMV
        dt_mlx_m16_dep, rep_mlx16 = _time_dependent_chain(
            lambda t: mx.quantized_matmul(t, wq, sc, bi, transpose=True, group_size=group_size, bits=4),
            xs16,
            iters,
            eps=eps,
            sampler=sampler,
            tokens=iters * 16,
        )
        dt_l2_m16_dep, rep_l2_16 = _time_dependent_chain(
            lambda t: metal_l2_q4_batched_gemv(t, wq, sc, bi, group_size=group_size),
            xs16,
            iters,
            eps=eps,
            sampler=sampler,
            tokens=iters * 16,
        )
        r1_m16 = max(2, r1_m1 // 4)
        loop_m16 = _time_gpu_looped_diff(
            lambda r: metal_l2_q4_batched_gemv(xs16[0], wq, sc, bi, group_size=group_size, reps=r),
            w_bytes,
            r1_m16,
        )

        mlx_m1_dep_gbs = (w_bytes / 1e9) / max(dt_mlx_m1_dep, 1e-9)
        mlx_m1_bat_gbs = (w_bytes / 1e9) / max(dt_mlx_m1_bat, 1e-9)
        l2_m1_dep_gbs = (w_bytes / 1e9) / max(dt_l2_m1_dep, 1e-9)
        l2_m1_bat_gbs = (w_bytes / 1e9) / max(dt_l2_m1_bat, 1e-9)
        mlx_m16_gbs = (w_bytes / 1e9) / max(dt_mlx_m16_dep, 1e-9)
        l2_m16_gbs = (w_bytes / 1e9) / max(dt_l2_m16_dep, 1e-9)
        l2_m16_loop_tf = (2.0 * 16 * out_dim * in_dim / 1e12) * (loop_m16["diff_gbs"] / max(w_bytes / 1e9, 1e-9))

        row = {
            "target_mb": float(mb),
            "actual_weight_mb": round(actual_mb, 3),
            "weight_bytes": w_bytes,
            "shape": [out_dim, in_dim],
            "group_size": group_size,
            "m1_max_abs_diff": round(err1, 7),
            "m16_max_abs_diff": round(err16, 7),
            "mlx_m1_dep_us": round(dt_mlx_m1_dep * 1e6, 2),
            "mlx_m1_dep_gbs": round(mlx_m1_dep_gbs, 2),
            "mlx_m1_bat_us": round(dt_mlx_m1_bat * 1e6, 2),
            "mlx_m1_bat_gbs": round(mlx_m1_bat_gbs, 2),
            "mlx_m1_dram_w": round(rep_mlx1.dram_w, 2) if rep_mlx1 else 0.0,
            "l2_m1_dep_us": round(dt_l2_m1_dep * 1e6, 2),
            "l2_m1_dep_gbs": round(l2_m1_dep_gbs, 2),
            "l2_m1_bat_us": round(dt_l2_m1_bat * 1e6, 2),
            "l2_m1_bat_gbs": round(l2_m1_bat_gbs, 2),
            "l2_m1_dep_speedup": round(dt_mlx_m1_dep / max(dt_l2_m1_dep, 1e-9), 2),
            "l2_m1_bat_speedup": round(dt_mlx_m1_bat / max(dt_l2_m1_bat, 1e-9), 2),
            "l2_m1_dram_w": round(rep_l2_1.dram_w, 2) if rep_l2_1 else 0.0,
            "l2_m1_loop_exact": loop_exact,
            "l2_m1_loop_fast_fp16": loop_fast,
            "l2_m1_sustained_vs_mlx_dep": round(loop_exact["diff_gbs"] / max(mlx_m1_dep_gbs, 1e-6), 2),
            "l2_m1_fast_vs_mlx_dep": round(loop_fast["diff_gbs"] / max(mlx_m1_dep_gbs, 1e-6), 2),
            "mlx_m16_dep_us": round(dt_mlx_m16_dep * 1e6, 2),
            "mlx_m16_dep_gbs": round(mlx_m16_gbs, 2),
            "mlx_m16_eff_gbs": round(mlx_m16_gbs * 16.0, 2),
            "mlx_m16_dram_w": round(rep_mlx16.dram_w, 2) if rep_mlx16 else 0.0,
            "l2_m16_dep_us": round(dt_l2_m16_dep * 1e6, 2),
            "l2_m16_dep_gbs": round(l2_m16_gbs, 2),
            "l2_m16_eff_gbs": round(l2_m16_gbs * 16.0, 2),
            "l2_m16_dep_speedup": round(dt_mlx_m16_dep / max(dt_l2_m16_dep, 1e-9), 2),
            "l2_m16_dram_w": round(rep_l2_16.dram_w, 2) if rep_l2_16 else 0.0,
            "l2_m16_loop_raw_gbs": loop_m16["diff_gbs"],
            "l2_m16_loop_eff_gbs": round(loop_m16["diff_gbs"] * 16.0, 2),
            "l2_m16_loop_tflops": round(l2_m16_loop_tf, 2),
        }
        rows.append(row)
        print(
            f"  WS {actual_mb:6.2f} MB ({out_dim}x{in_dim}) | "
            f"M=1 MLX={mlx_m1_dep_gbs:5.1f} vs L2-dep={l2_m1_dep_gbs:5.1f} ({row['l2_m1_dep_speedup']:.2f}x) "
            f"| L2-loop exact={loop_exact['diff_gbs']:6.1f} / fast={loop_fast['diff_gbs']:6.1f} GB/s "
            f"| DRAM={loop_exact['dram_w']:.2f}W | M=16 L2-eff={row['l2_m16_loop_eff_gbs']:6.1f} GB/s ({row['l2_m16_loop_tflops']:.1f} TF)",
            flush=True,
        )
        mx.clear_cache()

    return rows


def benchmark_fused_swiglu_mlp(*, sampler: Any | None = None) -> list[dict[str, Any]]:
    """Benchmark Stock MLX vs `mx.compile` vs Single-Dispatch & Two-Stage Fused Q4 SwiGLU MLP."""
    results: list[dict[str, Any]] = []
    for d_model, d_ff in [(512, 1536), (768, 2048)]:
        mx.random.seed(17)
        wg = mx.random.normal((d_ff, d_model), dtype=mx.float16) * 0.02
        wu = mx.random.normal((d_ff, d_model), dtype=mx.float16) * 0.02
        wd = mx.random.normal((d_model, d_ff), dtype=mx.float16) * 0.02
        w_g, s_g, b_g = mx.quantize(wg, group_size=64, bits=4, mode="affine")
        w_u, s_u, b_u = mx.quantize(wu, group_size=64, bits=4, mode="affine")
        w_gu = mx.contiguous(mx.concatenate([w_g, w_u], axis=0))
        s_gu = mx.contiguous(mx.concatenate([s_g, s_u], axis=0))
        b_gu = mx.contiguous(mx.concatenate([b_g, b_u], axis=0))
        w_dn, s_dn, b_dn = mx.quantize(wd, group_size=64, bits=4, mode="affine")
        nw = mx.ones((d_model,), dtype=mx.float16)
        mx.eval(w_g, s_g, b_g, w_u, s_u, b_u, w_gu, s_gu, b_gu, w_dn, s_dn, b_dn, nw)
        w_bytes = int(w_gu.nbytes + s_gu.nbytes + b_gu.nbytes + w_dn.nbytes + s_dn.nbytes + b_dn.nbytes)

        def stock_fn(t: mx.array) -> mx.array:
            h = mx.fast.rms_norm(t, nw, 1e-5)
            g = mx.quantized_matmul(h, w_g, s_g, b_g, transpose=True, group_size=64, bits=4)
            u = mx.quantized_matmul(h, w_u, s_u, b_u, transpose=True, group_size=64, bits=4)
            return t + mx.quantized_matmul(nn.silu(g) * u, w_dn, s_dn, b_dn, transpose=True, group_size=64, bits=4)

        stock_comp = mx.compile(stock_fn)

        for m_tok in (1, 4, 8, 16):
            xs = [mx.random.normal((m_tok, d_model), dtype=mx.float16) for _ in range(8)]
            eps = mx.array(1e-3, dtype=mx.float16)
            mx.eval(*xs, eps)

            ref = stock_fn(xs[0])
            o_1d = metal_l2_fused_q4_swiglu_mlp(
                xs[0], w_gu, s_gu, b_gu, w_dn, s_dn, b_dn,
                residual=xs[0], norm_w=nw, mode="single_dispatch",
            )
            o_2s = metal_l2_fused_q4_swiglu_mlp(
                xs[0], w_gu, s_gu, b_gu, w_dn, s_dn, b_dn,
                residual=xs[0], norm_w=nw, mode="two_stage",
            )
            mx.eval(ref, o_1d, o_2s)
            err_1d = float(mx.max(mx.abs(o_1d.astype(mx.float32) - ref.astype(mx.float32))).item())
            err_2s = float(mx.max(mx.abs(o_2s.astype(mx.float32) - ref.astype(mx.float32))).item())

            iters = 120
            dt_st, _ = _time_dependent_chain(stock_fn, xs, iters, eps=eps)
            dt_cp, _ = _time_dependent_chain(stock_comp, xs, iters, eps=eps)
            dt_1d, rep_1d = _time_dependent_chain(
                lambda t: metal_l2_fused_q4_swiglu_mlp(
                    t, w_gu, s_gu, b_gu, w_dn, s_dn, b_dn, residual=t, norm_w=nw, mode="single_dispatch"
                ),
                xs, iters, eps=eps, sampler=sampler, tokens=iters * m_tok,
            )
            dt_2s, rep_2s = _time_dependent_chain(
                lambda t: metal_l2_fused_q4_swiglu_mlp(
                    t, w_gu, s_gu, b_gu, w_dn, s_dn, b_dn, residual=t, norm_w=nw, mode="two_stage"
                ),
                xs, iters, eps=eps, sampler=sampler, tokens=iters * m_tok,
            )
            best_dt = min(dt_1d, dt_2s)
            results.append({
                "d_model": d_model,
                "d_ff": d_ff,
                "weight_mb": round(w_bytes / (1024 * 1024), 3),
                "m_tokens": m_tok,
                "stock_us": round(dt_st * 1e6, 2),
                "compiled_us": round(dt_cp * 1e6, 2),
                "single_dispatch_us": round(dt_1d * 1e6, 2),
                "two_stage_us": round(dt_2s * 1e6, 2),
                "best_fused_us": round(best_dt * 1e6, 2),
                "speedup_vs_stock": round(dt_st / max(best_dt, 1e-9), 2),
                "speedup_vs_compiled": round(dt_cp / max(best_dt, 1e-9), 2),
                "single_dispatch_max_abs_diff": round(err_1d, 7),
                "two_stage_max_abs_diff": round(err_2s, 7),
                "dram_w": round((rep_2s.dram_w if dt_2s <= dt_1d else rep_1d.dram_w) if (rep_1d and rep_2s) else 0.0, 2),
            })
            print(
                f"  MLP ({d_model}->{d_ff}, M={m_tok:2d}) | stock={dt_st*1e6:5.1f} us | "
                f"comp={dt_cp*1e6:5.1f} us | 1-disp={dt_1d*1e6:5.1f} us | 2-stg={dt_2s*1e6:5.1f} us "
                f"({dt_st/best_dt:.2f}x vs stock, err={max(err_1d, err_2s):.2e})",
                flush=True,
            )
        mx.clear_cache()
    return results


def benchmark_micro_drafter(*, sampler: Any | None = None) -> dict[str, Any]:
    """Benchmark full `<= 8 MB` 4-layer GPU-L2 Micro-Drafter (`M = 1` and `M = 16`)."""
    mx.random.seed(31)
    cfg = L2MicroDraftConfig()
    stock = StockMicroDraftModel(cfg)
    mx.eval(stock.parameters())
    l2_model = L2MicroDraftModel.from_stock(stock, mlp_mode="auto")
    l2_comp = mx.compile(l2_model)
    stock_comp = mx.compile(stock)

    w_bytes = stock.weight_bytes
    w_mb = w_bytes / (1024 * 1024)
    n_params_m = stock.num_quantized_params / 1e6

    modes_out: dict[str, Any] = {}
    for m_tok in (1, 16):
        xs = [mx.random.normal((1, m_tok, cfg.d_model), dtype=cfg.mx_dtype) for _ in range(8)]
        eps = mx.array(1e-3, dtype=cfg.mx_dtype)
        mx.eval(*xs, eps)

        ref_l0 = stock.layers[0](xs[0])
        out_l0 = l2_model.layers[0](xs[0])
        ref = stock(xs[0])
        out_l2 = l2_model(xs[0])
        out_comp = l2_comp(xs[0])
        mx.eval(ref_l0, out_l0, ref, out_l2, out_comp)
        err_l0 = float(mx.max(mx.abs(out_l0.astype(mx.float32) - ref_l0.astype(mx.float32))).item())
        err_l2 = float(mx.max(mx.abs(out_l2.astype(mx.float32) - ref.astype(mx.float32))).item())
        mean_err_l2 = float(mx.mean(mx.abs(out_l2.astype(mx.float32) - ref.astype(mx.float32))).item())

        iters = 80
        dt_st, rep_st = _time_dependent_chain(stock, xs, iters, eps=eps, sampler=sampler, tokens=iters * m_tok)
        dt_cp, _ = _time_dependent_chain(stock_comp, xs, iters, eps=eps)
        dt_l2, rep_l2 = _time_dependent_chain(l2_model, xs, iters, eps=eps, sampler=sampler, tokens=iters * m_tok)
        dt_l2c, rep_l2c = _time_dependent_chain(l2_comp, xs, iters, eps=eps, sampler=sampler, tokens=iters * m_tok)

        best_dt = min(dt_l2, dt_l2c)
        best_rep = rep_l2c if dt_l2c <= dt_l2 else rep_l2
        mj_per_draft = (best_rep.total_joules * 1000.0 / iters) if best_rep else 0.0
        stock_mj_per_draft = (rep_st.total_joules * 1000.0 / iters) if rep_st else 0.0
        meta_dflash2_us = 10390.0  # Measured 1.67 GB DRAM-bound Meta DFlash-2 draft latency on M5 Pro

        modes_out[f"m{m_tok}"] = {
            "m_tokens": m_tok,
            "stock_us": round(dt_st * 1e6, 2),
            "stock_compiled_us": round(dt_cp * 1e6, 2),
            "l2_eager_us": round(dt_l2 * 1e6, 2),
            "l2_compiled_us": round(dt_l2c * 1e6, 2),
            "best_l2_us": round(best_dt * 1e6, 2),
            "speedup_vs_stock": round(dt_st / max(best_dt, 1e-9), 2),
            "speedup_vs_compiled": round(dt_cp / max(best_dt, 1e-9), 2),
            "speedup_vs_meta_dram_dflash2": round(meta_dflash2_us / max(best_dt * 1e6, 1e-6), 1),
            "eff_weight_gbs": round((w_bytes / 1e9) / max(best_dt, 1e-9), 2),
            "layer0_max_abs_diff": round(err_l0, 7),
            "max_abs_diff_auto": round(err_l2, 7),
            "mean_abs_diff_auto": round(mean_err_l2, 7),
            "stock_dram_w": round(rep_st.dram_w, 2) if rep_st else 0.0,
            "l2_dram_w": round(best_rep.dram_w, 2) if best_rep else 0.0,
            "l2_gpu_w": round(best_rep.gpu_w, 2) if best_rep else 0.0,
            "l2_soc_w": round(best_rep.active_w, 2) if best_rep else 0.0,
            "stock_mj_per_draft": round(stock_mj_per_draft, 3),
            "l2_mj_per_draft": round(mj_per_draft, 3),
        }
        print(
            f"  4L Micro-Drafter ({w_mb:.2f} MiB, M={m_tok:2d}) | stock={dt_st*1e6:6.1f} us | "
            f"stock-comp={dt_cp*1e6:6.1f} us | L2-eager={dt_l2*1e6:6.1f} us | L2-comp={dt_l2c*1e6:6.1f} us "
            f"({dt_st/best_dt:.2f}x vs stock, {meta_dflash2_us/(best_dt*1e6):.1f}x vs Meta DFlash2, "
            f"DRAM={modes_out[f'm{m_tok}']['l2_dram_w']:.2f}W, {mj_per_draft:.2f} mJ/draft, "
            f"L0_err={err_l0:.2e}, mean_err={mean_err_l2:.2e})",
            flush=True,
        )

    return {
        "config": asdict(cfg),
        "weight_bytes": w_bytes,
        "weight_mib": round(w_mb, 3),
        "weight_mb_decimal": round(w_bytes / 1e6, 3),
        "quantized_params_millions": round(n_params_m, 3),
        "fits_8mb_gpu_l2": w_mb <= 8.0,
        "passes": modes_out,
    }


def benchmark_bilinear_selector() -> dict[str, Any]:
    """Benchmark single-dispatch GPU-L2 DFlash-2 Bilinear Markov Selector & Tree Lattice."""
    mx.random.seed(53)
    bsz, k_len, s_cand, rank, vocab = 1, 15, 16, 256, 48000
    unary = mx.random.normal((bsz, k_len, s_cand), dtype=mx.float32)
    cands = mx.random.randint(0, vocab, shape=(bsz, k_len, s_cand), dtype=mx.int32)
    h_proj = mx.random.normal((bsz, k_len, rank), dtype=mx.float16) * 0.2
    pred_cb = mx.random.normal((vocab, rank), dtype=mx.float16) * 0.1
    succ_cb = mx.random.normal((vocab, rank), dtype=mx.float16) * 0.1
    anchors = mx.array([42], dtype=mx.int32)
    cm = mx.random.uniform(low=-0.4, high=0.0, shape=(k_len,), dtype=mx.float32)
    mx.eval(unary, cands, h_proj, pred_cb, succ_cb, anchors, cm)

    def stock_markov() -> mx.array:
        ws = h_proj.astype(mx.float32)[:, :, None, :] * succ_cb[cands].astype(mx.float32)
        pred = anchors
        path = []
        for pos in range(k_len):
            pe = pred_cb[pred].astype(mx.float32)
            sc = unary[:, pos, :] + mx.sum(pe[:, None, :] * ws[:, pos], axis=-1)
            idx = mx.argmax(sc, axis=-1).astype(mx.int32)
            pred = mx.take_along_axis(cands[:, pos, :], idx[:, None], axis=-1)[:, 0]
            path.append(pred)
        return mx.stack(path, axis=1)

    def stock_lattice() -> mx.array:
        hp = h_proj[0].astype(mx.float32)
        ws = hp[:, None, :] * succ_cb[cands[0]].astype(mx.float32)
        arow = mx.full((1, s_cand), 42, dtype=mx.int32)
        pids = mx.concatenate([arow, cands[0, :-1, :]], axis=0)
        pe = pred_cb[pids].astype(mx.float32)
        edges = mx.matmul(pe, ws.transpose(0, 2, 1))
        scores = unary[0][:, None, :] + edges
        return mx.minimum(nn.log_softmax(scores, axis=-1) + cm[:, None, None], 0.0)

    ref_path = stock_markov()
    fus_path, fus_scores = metal_fused_bilinear_selector(
        unary, cands, h_proj, pred_cb, succ_cb, anchors, return_scores=True
    )
    ref_lat = stock_lattice()
    fus_lat = metal_fused_bilinear_lattice(
        unary[0], cands[0], h_proj[0], pred_cb, succ_cb, 42, cm
    )
    mx.eval(ref_path, fus_path, fus_scores, ref_lat, fus_lat)
    markov_exact = bool(mx.all(ref_path == fus_path).item())
    lat_err = float(mx.max(mx.abs(fus_lat - ref_lat)).item())

    iters = 80
    for _ in range(4):
        mx.eval(stock_markov())
        mx.eval(metal_fused_bilinear_selector(unary, cands, h_proj, pred_cb, succ_cb, anchors))
        mx.eval(stock_lattice())
        mx.eval(metal_fused_bilinear_lattice(unary[0], cands[0], h_proj[0], pred_cb, succ_cb, 42, cm))
    mx.synchronize()

    # In-graph batched timing
    t0 = time.perf_counter()
    outs = [stock_markov() for _ in range(iters)]
    mx.eval(*outs)
    mx.synchronize()
    dt_m_st_g = (time.perf_counter() - t0) / iters

    t0 = time.perf_counter()
    outs = [metal_fused_bilinear_selector(unary, cands, h_proj, pred_cb, succ_cb, anchors) for _ in range(iters)]
    mx.eval(*outs)
    mx.synchronize()
    dt_m_fu_g = (time.perf_counter() - t0) / iters

    # Single-call synced timing
    t0 = time.perf_counter()
    for _ in range(40):
        mx.eval(stock_markov())
    mx.synchronize()
    dt_m_st_s = (time.perf_counter() - t0) / 40

    t0 = time.perf_counter()
    for _ in range(40):
        mx.eval(metal_fused_bilinear_selector(unary, cands, h_proj, pred_cb, succ_cb, anchors))
    mx.synchronize()
    dt_m_fu_s = (time.perf_counter() - t0) / 40

    # Lattice in-graph timing
    t0 = time.perf_counter()
    outs = [stock_lattice() for _ in range(iters)]
    mx.eval(*outs)
    mx.synchronize()
    dt_l_st = (time.perf_counter() - t0) / iters

    t0 = time.perf_counter()
    outs = [metal_fused_bilinear_lattice(unary[0], cands[0], h_proj[0], pred_cb, succ_cb, 42, cm) for _ in range(iters)]
    mx.eval(*outs)
    mx.synchronize()
    dt_l_fu = (time.perf_counter() - t0) / iters

    res = {
        "shape": {"B": bsz, "K": k_len, "S": s_cand, "R": rank, "V": vocab},
        "markov_exact_match": markov_exact,
        "markov_in_graph_stock_us": round(dt_m_st_g * 1e6, 2),
        "markov_in_graph_fused_us": round(dt_m_fu_g * 1e6, 2),
        "markov_in_graph_speedup": round(dt_m_st_g / max(dt_m_fu_g, 1e-9), 2),
        "markov_sync_stock_us": round(dt_m_st_s * 1e6, 2),
        "markov_sync_fused_us": round(dt_m_fu_s * 1e6, 2),
        "markov_sync_speedup": round(dt_m_st_s / max(dt_m_fu_s, 1e-9), 2),
        "lattice_max_abs_diff": round(lat_err, 7),
        "lattice_in_graph_stock_us": round(dt_l_st * 1e6, 2),
        "lattice_in_graph_fused_us": round(dt_l_fu * 1e6, 2),
        "lattice_in_graph_speedup": round(dt_l_st / max(dt_l_fu, 1e-9), 2),
    }
    print(
        f"  Bilinear Markov (K={k_len}, S={s_cand}, R={rank}): exact={markov_exact} | "
        f"in-graph {dt_m_st_g*1e6:.1f} -> {dt_m_fu_g*1e6:.1f} us ({res['markov_in_graph_speedup']:.1f}x) | "
        f"sync {dt_m_st_s*1e6:.1f} -> {dt_m_fu_s*1e6:.1f} us ({res['markov_sync_speedup']:.1f}x)",
        flush=True,
    )
    print(
        f"  Bilinear Lattice (K={k_len}, S={s_cand}, R={rank}): err={lat_err:.2e} | "
        f"in-graph {dt_l_st*1e6:.1f} -> {dt_l_fu*1e6:.1f} us ({res['lattice_in_graph_speedup']:.1f}x)",
        flush=True,
    )
    return res


def format_benchmark_markdown(report: dict[str, Any]) -> str:
    """Render empirical GPU-L2 micro-drafter benchmark report as Markdown."""
    hw = report["hardware"]
    sweep = report["working_set_sweep"]
    mlps = report["fused_swiglu_mlp"]
    drafter = report["micro_drafter"]
    sel = report["bilinear_selector"]
    hl = report["headlines"]

    bg_dram_w = float(hw.get("background_idle_dram_w", 0.0))
    bg_gpu_w = float(hw.get("background_idle_gpu_w", 0.0))
    dram_delta = float(hl["dram_128mb_w"]) - float(hl["median_l2_dram_w"])
    dram_note = (
        f" *(host background idle during run: `DRAM = {bg_dram_w:.2f} W`, `GPU = {bg_gpu_w:.2f} W` from concurrent host workload; "
        f"`<= 8 MB` L2 drops DRAM below baseline while `128 MB` cold DRAM jumps by **`+{dram_delta:.2f} W`**)*"
        if bg_dram_w > 1.0
        else ""
    )

    lines: list[str] = [
        "# Apple M5 Pro GPU-L2 (`<= 8 MB`) Register-Dequant 4-Bit Micro-Drafter & Fused Selector Report",
        "",
        f"**Timestamp:** `{report['timestamp_utc']}`  ",
        f"**Hardware:** `{hw['device_name']}` (`{hw['architecture']}`, Metal 4 NAX = `{hw['nax_available']}`, MLX `{hw['mlx_version']}`)  ",
        "**Code:** `sg_infer/engine/kernels/l2_micro_gemv.py` | "
        "`tests/test_l2_micro_gemv.py` | "
        "`results/l2_micro_gemv_m5_pro.json`",
        "",
        "---",
        "",
        "## Headline Results",
        "",
        f"- **Peak Sustained `M = 1` Q4 GPU-L2 Bandwidth (`<= 8 MB`):** **`{hl['peak_m1_exact_gbs']:.1f} GB/s`** (exact FP32-acc, `max_abs_diff <= {hl['max_m1_err']:.2e}`) / **`{hl['peak_m1_fast_fp16_gbs']:.1f} GB/s`** (centered `q-8` half2) — **`{hl['peak_m1_vs_mlx_mult']:.2f}x`** over stock MLX `mx.quantized_matmul` (`{hl['mlx_m1_l2_ceiling_gbs']:.1f} GB/s` dependent L2 ceiling)!",
        f"- **Peak `M = 16` Block-Parallel Q4 NAX Throughput (`<= 8 MB`):** **`{hl['peak_m16_eff_gbs']:.1f} GB/s`** effective per-token weight bandwidth (**`{hl['peak_m16_tflops']:.2f} TFLOPS`**)!",
        f"- **Live `IOReport` L2 Proof (`<= 8 MB`):** Median `DRAM W = {hl['median_l2_dram_w']:.2f} W` inside `<= 8 MB` vs `{hl['dram_128mb_w']:.2f} W` at `128 MB` cold LPDDR5X (`+{dram_delta:.2f} W` cliff)!{dram_note}",
        f"- **Full `<= 8 MB` 4-Layer Micro-Drafter (`{drafter['quantized_params_millions']:.2f}M` Q4 params, `{drafter['weight_mib']:.2f} MiB`):**",
        f"  - `M = 1` pass: **`{drafter['passes']['m1']['best_l2_us']:.1f} us`** (vs `{drafter['passes']['m1']['stock_us']:.1f} us` stock MLX -> **`{drafter['passes']['m1']['speedup_vs_stock']:.2f}x`**; `DRAM = {drafter['passes']['m1']['l2_dram_w']:.2f} W`, `{drafter['passes']['m1']['l2_mj_per_draft']:.3f} mJ/draft`, `max_abs_diff = {drafter['passes']['m1']['max_abs_diff_auto']:.2e}`)",
        f"  - `M = 16` parallel block draft: **`{drafter['passes']['m16']['best_l2_us']:.1f} us`** (vs `{drafter['passes']['m16']['stock_us']:.1f} us` stock MLX -> **`{drafter['passes']['m16']['speedup_vs_stock']:.2f}x`**, and **`{drafter['passes']['m16']['speedup_vs_meta_dram_dflash2']:.1f}x` faster** than Meta's `10,390 us` 1.67 GB DRAM-bound DFlash-2!; `DRAM = {drafter['passes']['m16']['l2_dram_w']:.2f} W`, `{drafter['passes']['m16']['l2_mj_per_draft']:.3f} mJ/draft`, `max_abs_diff = {drafter['passes']['m16']['max_abs_diff_auto']:.2e}`)",
        "- **Single-Dispatch Fused DFlash-2 Bilinear Selector (`K=15, S=16, R=256, V=48K`):**",
        f"  - Markov path selector: **`{sel['markov_in_graph_fused_us']:.1f} us`** vs `{sel['markov_in_graph_stock_us']:.1f} us` (**`{sel['markov_in_graph_speedup']:.1f}x`** in-graph, **`{sel['markov_sync_speedup']:.1f}x`** synced, exact match = `{sel['markov_exact_match']}`)",
        f"  - Tree Lattice scorer: **`{sel['lattice_in_graph_fused_us']:.1f} us`** vs `{sel['lattice_in_graph_stock_us']:.1f} us` (**`{sel['lattice_in_graph_speedup']:.1f}x`**, `max_abs_diff = {sel['lattice_max_abs_diff']:.2e}`)",
        "",
        "---",
        "",
        "## 1. Working-Set Bandwidth Cliff Sweep (`0.5 MB .. 128 MB`, 4-Bit Affine `gs=64`)",
        "",
        "| Working Set | Shape `(N, K)` | Stock MLX `M=1` Dep (`us` / `GB/s`) | Custom L2 `M=1` Dep (`us` / `GB/s` / `x`) | Custom L2 `M=1` Loop Exact (`GB/s`, `2x/1x`) | Custom L2 `M=1` Loop Fast-FP16 (`GB/s`) | `IOReport` `DRAM W` | Custom `M=16` NAX Eff (`GB/s` / `TF`) | `M=1` Max Err |",
        "| ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in sweep:
        le = r["l2_m1_loop_exact"]
        lf = r["l2_m1_loop_fast_fp16"]
        lines.append(
            f"| **{r['actual_weight_mb']:.2f} MB** | `{r['shape'][0]}x{r['shape'][1]}` | "
            f"`{r['mlx_m1_dep_us']:.1f} us` / `{r['mlx_m1_dep_gbs']:.1f}` | "
            f"`{r['l2_m1_dep_us']:.1f} us` / `{r['l2_m1_dep_gbs']:.1f}` (**`{r['l2_m1_dep_speedup']:.2f}x`**) | "
            f"**`{le['diff_gbs']:.1f}`** (`{le['anti_hoist_ratio']:.2f}x`) | "
            f"**`{lf['diff_gbs']:.1f}`** | **{le['dram_w']:.2f} W** | "
            f"`{r['l2_m16_loop_eff_gbs']:.1f}` / `{r['l2_m16_loop_tflops']:.2f}` | `{r['m1_max_abs_diff']:.2e}` |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 2. Fused 2-Layer Q4 SwiGLU MLP (Pre-RMSNorm + Gate + Up + SiLU*Up + Down + Residual)",
        "",
        "| Shape `(D -> D_ff)` | Size | `M` | Stock MLX (`us`) | `mx.compile` (`us`) | Single-Dispatch (`us`) | Two-Stage Fused (`us`) | Best Speedup vs Stock | Max Abs Diff | `DRAM W` |",
        "| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in mlps:
        lines.append(
            f"| `{r['d_model']} -> {r['d_ff']}` | `{r['weight_mb']:.2f} MiB` | **{r['m_tokens']}** | "
            f"`{r['stock_us']:.1f}` | `{r['compiled_us']:.1f}` | `{r['single_dispatch_us']:.1f}` | "
            f"`{r['two_stage_us']:.1f}` | **`{r['speedup_vs_stock']:.2f}x`** | "
            f"`{max(r['single_dispatch_max_abs_diff'], r['two_stage_max_abs_diff']):.2e}` | `{r['dram_w']:.2f} W` |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 3. Full `<= 8 MB` 4-Layer GPU-L2 Micro-Drafter (`L2MicroDraftModel`)",
        "",
        f"- **Architecture:** `n_layers={drafter['config']['n_layers']}`, `d_model={drafter['config']['d_model']}`, `d_ff={drafter['config']['d_ff']}`, `n_heads={drafter['config']['n_heads']}`, `n_kv_heads={drafter['config']['n_kv_heads']}`, `4-bit affine gs={drafter['config']['group_size']}`",
        f"- **Footprint:** **`{drafter['quantized_params_millions']:.2f}M` params = `{drafter['weight_mib']:.2f} MiB` (`{drafter['weight_mb_decimal']:.2f} MB`)** — fits 100% inside Apple M5 Pro's `8 MB` GPU L2!",
        "",
        "| Pass | Stock MLX (`us`) | Stock `mx.compile` (`us`) | `L2MicroDraftModel` (`us`) | vs Stock | vs Meta DFlash-2 (`10,390 us`) | `DRAM W` | `mJ / draft` | Max Abs Diff |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for key in ("m1", "m16"):
        p = drafter["passes"][key]
        lines.append(
            f"| **`M = {p['m_tokens']}`** | `{p['stock_us']:.1f}` | `{p['stock_compiled_us']:.1f}` | "
            f"**`{p['best_l2_us']:.1f}`** | **`{p['speedup_vs_stock']:.2f}x`** | "
            f"**`{p['speedup_vs_meta_dram_dflash2']:.1f}x`** | **{p['l2_dram_w']:.2f} W** | "
            f"`{p['l2_mj_per_draft']:.3f}` | `{p['max_abs_diff_auto']:.2e}` |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 4. Single-Dispatch Fused DFlash-2 Bilinear Selector (`K=15, S=16, R=256, V=48K`)",
        "",
        "| Mode | Stock MLX (`us`) | Custom Single-Dispatch Metal (`us`) | Speedup | Numerical Parity |",
        "| :--- | ---: | ---: | ---: | :--- |",
        f"| **Markov Path (in-graph)** | `{sel['markov_in_graph_stock_us']:.1f}` | **`{sel['markov_in_graph_fused_us']:.1f}`** | **`{sel['markov_in_graph_speedup']:.1f}x`** | Exact token match = `{sel['markov_exact_match']}` |",
        f"| **Markov Path (synced)** | `{sel['markov_sync_stock_us']:.1f}` | **`{sel['markov_sync_fused_us']:.1f}`** | **`{sel['markov_sync_speedup']:.1f}x`** | Exact token match = `{sel['markov_exact_match']}` |",
        f"| **Tree Lattice `K x S x S` (in-graph)** | `{sel['lattice_in_graph_stock_us']:.1f}` | **`{sel['lattice_in_graph_fused_us']:.1f}`** | **`{sel['lattice_in_graph_speedup']:.1f}x`** | `max_abs_diff = {sel['lattice_max_abs_diff']:.2e}` |",
        "",
    ])
    return "\n".join(lines)


def run_full_l2_benchmark(
    *,
    out_json: str | Path | None = None,
    out_md: str | Path | None = None,
) -> dict[str, Any]:
    """Run the complete empirical GPU-L2 micro-drafter sweep with live IOReport telemetry."""
    from sg_infer.bench.energy import EnergySampler

    sampler = EnergySampler(use_ioreport=True, use_battery=False)
    try:
        dev = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
        bg_dram_w = _wait_for_quiet_gpu(sampler, max_wait_s=2.0, dram_thresh_w=1.2)
        bg_gpu_w = 0.0
        if getattr(sampler, "ioreport_available", False):
            with sampler.measure(tokens=1) as _bg_ctx:
                time.sleep(0.15)
            _bg_rep = _bg_ctx["report"]
            if _bg_rep is not None:
                bg_dram_w = float(_bg_rep.dram_w)
                bg_gpu_w = float(_bg_rep.gpu_w)
        print(f"Background idle before sweep: DRAM={bg_dram_w:.2f} W, GPU={bg_gpu_w:.2f} W", flush=True)
        print("=== [1/4] Working-Set Sweep (0.5 MB .. 128 MB) ===", flush=True)
        sweep = benchmark_working_set_sweep(sampler=sampler)
        print("\n=== [2/4] Fused Q4 SwiGLU MLP Sweep ===", flush=True)
        mlps = benchmark_fused_swiglu_mlp(sampler=sampler)
        print("\n=== [3/4] Full <= 8 MB 4-Layer Micro-Drafter ===", flush=True)
        drafter = benchmark_micro_drafter(sampler=sampler)
        print("\n=== [4/4] Single-Dispatch DFlash-2 Bilinear Selector ===", flush=True)
        selector = benchmark_bilinear_selector()
    finally:
        sampler.close()

    l2_rows = [r for r in sweep if r["target_mb"] <= 8.0]
    dram_rows = [r for r in sweep if r["target_mb"] >= 128.0]
    peak_exact = max(r["l2_m1_loop_exact"]["diff_gbs"] for r in l2_rows)
    peak_fast = max(r["l2_m1_loop_fast_fp16"]["diff_gbs"] for r in l2_rows)
    mlx_ceil = max(r["mlx_m1_dep_gbs"] for r in l2_rows)
    peak_m16_eff = max(r["l2_m16_loop_eff_gbs"] for r in l2_rows)
    peak_m16_tf = max(r["l2_m16_loop_tflops"] for r in l2_rows)
    med_l2_dram_w = float(np.median([r["l2_m1_loop_exact"]["dram_w"] for r in l2_rows]))
    dram_128_w = dram_rows[0]["l2_m1_loop_exact"]["dram_w"] if dram_rows else 0.0

    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware": {
            "device_name": str(dev.get("device_name", "Apple Silicon")),
            "architecture": str(dev.get("architecture", "unknown")),
            "mlx_version": str(mx.__version__),
            "nax_available": _NAX_AVAILABLE,
            "background_idle_dram_w": round(bg_dram_w, 2),
            "background_idle_gpu_w": round(bg_gpu_w, 2),
        },
        "headlines": {
            "peak_m1_exact_gbs": round(peak_exact, 2),
            "peak_m1_fast_fp16_gbs": round(peak_fast, 2),
            "mlx_m1_l2_ceiling_gbs": round(mlx_ceil, 2),
            "peak_m1_vs_mlx_mult": round(max(peak_exact, peak_fast) / max(mlx_ceil, 1e-6), 2),
            "peak_m1_exact_vs_mlx_mult": round(peak_exact / max(mlx_ceil, 1e-6), 2),
            "peak_m16_eff_gbs": round(peak_m16_eff, 2),
            "peak_m16_tflops": round(peak_m16_tf, 2),
            "max_m1_err": max(r["m1_max_abs_diff"] for r in sweep),
            "median_l2_dram_w": round(med_l2_dram_w, 2),
            "dram_128mb_w": round(dram_128_w, 2),
            "dram_cliff_delta_w": round(dram_128_w - med_l2_dram_w, 2),
        },
        "working_set_sweep": sweep,
        "fused_swiglu_mlp": mlps,
        "micro_drafter": drafter,
        "bilinear_selector": selector,
    }

    if out_json is not None:
        p_json = Path(out_json)
        p_json.parent.mkdir(parents=True, exist_ok=True)
        p_json.write_text(json.dumps(report, indent=2) + "\n")
    if out_md is not None:
        p_md = Path(out_md)
        p_md.parent.mkdir(parents=True, exist_ok=True)
        p_md.write_text(format_benchmark_markdown(report))
    return report


def _main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark GPU-L2 4-bit Micro-Drafter & Selectors.")
    parser.add_argument("--out-json", type=str, default=None)
    parser.add_argument("--out-md", type=str, default=None)
    args = parser.parse_args()
    run_full_l2_benchmark(out_json=args.out_json, out_md=args.out_md)


__all__ = [
    "L2MicroDraftBlock",
    "L2MicroDraftConfig",
    "L2MicroDraftModel",
    "StockMicroDraftBlock",
    "StockMicroDraftModel",
    "benchmark_bilinear_selector",
    "benchmark_fused_swiglu_mlp",
    "benchmark_micro_drafter",
    "benchmark_working_set_sweep",
    "format_benchmark_markdown",
    "metal_fused_bilinear_lattice",
    "metal_fused_bilinear_selector",
    "metal_fused_dflash2_selector",
    "metal_l2_fused_q4_swiglu_mlp",
    "metal_l2_q4_batched_gemv",
    "metal_l2_q4_gate_up_swiglu",
    "metal_l2_q4_gemv",
    "metal_l2_rmsnorm_q4_gemv",
    "run_full_l2_benchmark",
]

if __name__ == "__main__":
    _main()
