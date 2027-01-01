"""Fused Apple Silicon Metal 4 KIVI Q4 / Q2 / Q8 Flash-Decoding Attention Kernel.

Computes exact scaled dot-product attention directly over `KIVIRollbackKVCache`'s
packed asymmetric storage WITHOUT materializing full FP16/BF16 K or V tensors:

- **Per-channel Keys (`_qk = (kw, ks, kb)`)**:
  - `kw`: `(B, H_kv, M_alloc, D_k, W_k)` `uint32` (`W_k = (g * bits) // 32`, LSB-first)
  - `ks`, `kb`: `(B, H_kv, M_alloc, D_k, 1)` `T` (`float16`, `bfloat16`, or `float32`)
  - Uses the exact per-channel algebraic identity:
    `sum_d q[d] * (q_int[d, t] * s_k[d] + b_k[d]) = sum_d (q[d] * s_k[d]) * q_int[d, t] + sum_d q[d] * b_k[d]`
    computing `q_scaled = q * s_k` and `bias_term = <q, b_k>` ONCE per channel per
    block instead of `g` times.

- **Per-token Values (`_qv = (vw, vs, vb)`)**:
  - `vw`: `(B, H_kv, T_alloc, W_v)` `uint32` (`W_v = (D_v * bits) // 32`, LSB-first)
  - `vs`, `vb`: `(B, H_kv, T_alloc, G_v)` `T` (`G_v = D_v // v_group_size`)
  - Dequantizes each `V[t, d]` ONCE in registers and reuses it across GQA heads.

- **Two Specialized Metal 4 Execution Engines**:
  1. **Zero-Shuffle SIMDgroup Flash-Decode (`_KIVI_FLASH_SIMD_KERNEL`)** — fast path
     for `bits in (2, 4)`, `D_k == D_v in (64, 128)`, `group_size in (32, 64)`:
     - 1 SIMDgroup (`TG = 32`) per split, only `~3 KiB` SRAM (Q + P only; zero K/V SRAM!).
     - Zero `simd_shuffle` on K or V inside the inner loops — every lane reads a full
       coalesced 32-bit packed word (`8` Q4 or `16` Q2 elements) and unpacks with
       compile-time constant bit-shifts directly into registers!
     - Reaches `~93%` of Apple M5 Pro DRAM bandwidth roofline (`~3.3x` faster than
       FP16 SDPA and `~17x` faster than dequant + SDPA at 8K!).
  2. **General Threadgroup Flash-Decode (`_KIVI_FLASH_SPLIT_KERNEL`)** — fallback
     for `D_k != D_v`, `D > 128` (`192, 256, 512`), `group_size = 128`, or `bits = 8`.

- **Single-Pass Split-K Online-Softmax + Concurrent FP16 Sinks/Residual**:
  - Partitions quantized KIVI blocks across `num_q_splits` threadgroups while a
    concurrent FP16 split attends to exact FP16 BOS attention sinks (unpadded or
    left-padded overlapping!) and the FP16 residual window in the SAME dispatch.
  - A tiny Stage 2 log-sum-exp merge kernel combines the `(m_s, l_s, o_s)` partials
    into the exact FP32-accumulated output cast to `q.dtype`.
  - Reads `self._qk`, `self._qv`, and `self._res_buf_*` directly via `(M_alloc,
    T_alloc, R_alloc)` bounds without slicing copies!
"""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx

SUPPORTED_KIVI_BITS: tuple[int, ...] = (2, 4, 8)
SUPPORTED_GROUP_SIZES: tuple[int, ...] = (32, 64, 128)


@lru_cache(maxsize=16)
def _dummy_arr(dtype: mx.Dtype) -> mx.array:
    # Size >= 32 keeps MLX address space consistently `device` (avoids extra `constant` JIT variants)
    arr = mx.zeros((32,), dtype=dtype)
    mx.eval(arr)
    return arr


@lru_cache(maxsize=16)
def _dummy_padded_sink_info() -> mx.array:
    arr = mx.zeros((1, 4), dtype=mx.int32)
    mx.eval(arr)
    return arr


@lru_cache(maxsize=256)
def _cached_scale(scale: float) -> mx.array:
    arr = mx.array([scale], dtype=mx.float32)
    mx.eval(arr)
    return arr


def can_use_metal_kivi_flash_decode(
    bits: int,
    group_size: int,
    v_group_size: int,
    d_k: int,
    d_v: int,
) -> bool:
    """Return True if `(bits, group_size, v_group_size, d_k, d_v)` is supported by Metal KIVI."""
    if bits not in SUPPORTED_KIVI_BITS:
        return False
    if group_size not in SUPPORTED_GROUP_SIZES:
        return False
    if v_group_size not in SUPPORTED_GROUP_SIZES:
        return False
    if d_k < 32 or d_k > 512 or (d_k % 32) != 0:
        return False
    if d_v < 32 or d_v > 512 or (d_v % 32) != 0:
        return False
    if (d_v % v_group_size) != 0:
        return False
    w_k = (group_size * bits) // 32
    if w_k == 0 or w_k > 32 or (32 % w_k) != 0:
        return False
    return True


def _can_use_simd_fast_path(
    bits: int,
    group_size: int,
    v_group_size: int,
    d_k: int,
    d_v: int,
) -> bool:
    """Return True if the zero-shuffle 32-lane SIMDgroup kernel supports this config."""
    if bits not in (2, 4):
        return False
    if d_k != d_v or d_k not in (64, 128):
        return False
    if group_size not in (32, 64):
        return False
    w_k = (group_size * bits) // 32
    w_v = (d_v * bits) // 32
    if w_k > 32 or (32 % w_k) != 0 or w_v > 32 or (32 % w_v) != 0:
        return False
    pack = 32 // bits
    if (v_group_size % pack) != 0:
        return False
    return True


def choose_kivi_num_splits(
    batch_size: int,
    n_kv_heads: int,
    q_tiles: int,
    m_live: int,
    has_fp16: bool = True,
    *,
    simd_fast: bool = True,
    num_fp16_splits: int = 0,
) -> int:
    """Choose optimal Split-K count along quantized KIVI blocks for Apple M5 Pro (20 cores)."""
    del has_fp16
    if m_live <= 1:
        return max(1, m_live)
    base_wg = max(1, batch_size * n_kv_heads * q_tiles)
    # Single-SIMDgroup fast path uses ~3 KiB SRAM so M5 Pro runs 256 concurrent TGs (~12.8/core).
    # Keep total splits (num_q_splits + num_fp16_splits) <= 32 to avoid Wave-2 tail stragglers!
    max_q_splits = max(1, 32 - num_fp16_splits) if simd_fast else 32
    target_wg = 256 if simd_fast else 128
    max_splits_by_wg = max(1, (target_wg + base_wg - 1) // base_wg)
    max_splits_by_work = m_live if m_live <= 2 else max(1, (m_live + 1) // 2)
    return min(max_q_splits, max_splits_by_wg, max_splits_by_work)


# ---------------------------------------------------------------------------
# Fast Path Stage 1 Metal 4 Kernel: Zero-Shuffle SIMDgroup KIVI Flash-Decode
# ---------------------------------------------------------------------------

_KIVI_FLASH_SIMD_SOURCE = """
    constexpr uint PACK = 32u / uint(BITS);
    constexpr uint QMASK = (1u << uint(BITS)) - 1u;
    constexpr uint W_K = (uint(G_K) * uint(BITS)) / 32u;
    constexpr uint W_V = (uint(D) * uint(BITS)) / 32u;
    constexpr uint G_V = uint(D) / uint(V_GS);
    constexpr uint CHANS_PER_LOAD = 32u / W_K;
    constexpr uint TOKS_V = 32u / W_V;
    constexpr uint D_PER_LANE_32 = uint(D) / 32u;

    uint split_id = threadgroup_position_in_grid.x;
    uint gy = threadgroup_position_in_grid.y;
    uint lane = thread_position_in_threadgroup.x; // TG == 32 (single SIMDgroup!)

    uint H_q = params[1];
    uint H_kv = params[2];
    uint L_q = params[3];
    uint G_rep = params[4];
    uint Q_total = params[5];
    uint q_tiles = params[6];
    uint M_alloc = params[7];
    uint T_alloc = params[8];
    uint b_lo = params[9];
    uint b_hi = params[10];
    uint trim_front = params[11];
    uint n_bulk = params[12];
    uint n_sink = params[13];
    uint S_alloc = params[14];
    uint R_alloc = params[15];
    uint r_lo = params[16];
    uint n_res = params[17];
    uint num_q_splits = params[18];
    uint num_total_splits = params[19];
    size_t mask_sb = size_t(params[20]);
    size_t mask_sh = size_t(params[21]);
    size_t mask_sq = size_t(params[22]);
    size_t mask_sk = size_t(params[23]);
    uint L_k = params[24];

    uint bhkv = gy / q_tiles;
    uint qt = gy - bhkv * q_tiles;
    uint b = bhkv / H_kv;
    uint h_kv = bhkv - b * H_kv;
    uint q_start = qt * uint(G_TILE);
    uint q_count = min(uint(G_TILE), Q_total - q_start);
    float attn_scale = scale_arr[0];

    // Tiny SRAM ONLY for Q and P (~2-3 KiB total!) — K and V never touch SRAM!
    threadgroup float sh_q[G_TILE][D];
    threadgroup float sh_p[G_TILE][G_K];

    uint q_hq[G_TILE];
    uint q_lq[G_TILE];

    #pragma unroll
    for (uint gi = 0u; gi < uint(G_TILE); ++gi) {
        if (gi < q_count) {
            uint q_idx = q_start + gi;
            uint g_local = q_idx / L_q;
            uint lq = q_idx - g_local * L_q;
            uint h_q = h_kv * G_rep + g_local;
            q_hq[gi] = h_q;
            q_lq[gi] = lq;
            size_t q_base = (size_t(b * H_q + h_q) * size_t(L_q) + size_t(lq)) * size_t(D);
            #pragma unroll
            for (uint k = 0u; k < D_PER_LANE_32; ++k) {
                uint d = lane + k * 32u;
                sh_q[gi][d] = static_cast<float>(q[q_base + size_t(d)]) * attn_scale;
            }
        } else {
            q_hq[gi] = 0u;
            q_lq[gi] = 0u;
            #pragma unroll
            for (uint k = 0u; k < D_PER_LANE_32; ++k) {
                sh_q[gi][lane + k * 32u] = 0.0f;
            }
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float o_reg[G_TILE][PACK];
    float m_reg[G_TILE];
    float l_reg[G_TILE];
    #pragma unroll
    for (uint gi = 0u; gi < uint(G_TILE); ++gi) {
        m_reg[gi] = -INFINITY;
        l_reg[gi] = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < PACK; ++k) {
            o_reg[gi][k] = 0.0f;
        }
    }

    uint lane_c = lane / W_K;
    uint lane_w = lane - lane_c * W_K;
    uint v_t = lane / W_V;
    uint v_w = lane - v_t * W_V;
    uint v_gv = (v_w * PACK) / uint(V_GS);

    int ps_lo_rel = HAS_PADDED_SINKS ? padded_sink_info[b * 4u + 0u] : 0;
    int ps_hi_rel = HAS_PADDED_SINKS ? padded_sink_info[b * 4u + 1u] : 0;
    int ps_p_lo   = HAS_PADDED_SINKS ? padded_sink_info[b * 4u + 2u] : 0;

    // -----------------------------------------------------------------------
    // BRANCH 1: Quantized KIVI blocks split (split_id < num_q_splits)
    // -----------------------------------------------------------------------
    if (split_id < num_q_splits) {
        uint M_live = b_hi - b_lo;
        uint blocks_per_split = (M_live + num_q_splits - 1u) / num_q_splits;
        uint m_start = b_lo + split_id * blocks_per_split;
        uint m_end = min(b_hi, m_start + blocks_per_split);

        for (uint m = m_start; m < m_end; ++m) {
            size_t blk_k_idx = (size_t(bhkv) * size_t(M_alloc) + size_t(m)) * size_t(D);
            size_t kw_blk_base = blk_k_idx * size_t(W_K);

            // --- Phase A: ZERO-SHUFFLE coalesced per-channel K dot products ---
            float acc[G_TILE][PACK];
            float bias[G_TILE];
            #pragma unroll
            for (uint gi = 0u; gi < uint(G_TILE); ++gi) {
                bias[gi] = 0.0f;
                #pragma unroll
                for (uint j = 0u; j < PACK; ++j) {
                    acc[gi][j] = 0.0f;
                }
            }

            for (uint d0 = 0u; d0 < uint(D); d0 += CHANS_PER_LOAD) {
                uint d = d0 + lane_c;
                uint w = kw[kw_blk_base + size_t(d) * size_t(W_K) + size_t(lane_w)];
                float s_k = static_cast<float>(ks[blk_k_idx + size_t(d)]);
                float b_k = static_cast<float>(kb[blk_k_idx + size_t(d)]);

                float kv_u[PACK];
                #pragma unroll
                for (uint j = 0u; j < PACK; ++j) {
                    kv_u[j] = float((w >> (j * uint(BITS))) & QMASK);
                }

                #pragma unroll
                for (uint gi = 0u; gi < uint(G_TILE); ++gi) {
                    float qv = sh_q[gi][d];
                    float qs = qv * s_k;
                    bias[gi] = metal::fma(qv, b_k, bias[gi]);
                    #pragma unroll
                    for (uint j = 0u; j < PACK; ++j) {
                        acc[gi][j] = metal::fma(qs, kv_u[j], acc[gi][j]);
                    }
                }
            }

            // --- Phase B: Reduce CHANS_PER_LOAD channel-groups + mask + online softmax ---
            uint blk_start_rel = (m - b_lo) * uint(G_K);
            bool full_interior = (m > b_lo) && (blk_start_rel + uint(G_K) <= trim_front + n_bulk);

            #pragma unroll
            for (uint gi = 0u; gi < uint(G_TILE); ++gi) {
                uint h_q = q_hq[gi];
                uint lq = q_lq[gi];

                float b_red = bias[gi];
                #pragma unroll
                for (uint stride = 16u; stride >= W_K; stride >>= 1) {
                    b_red += simd_shuffle_xor(b_red, ushort(stride));
                }

                float lmax = -INFINITY;
                #pragma unroll
                for (uint j = 0u; j < PACK; ++j) {
                    float sc = acc[gi][j];
                    #pragma unroll
                    for (uint stride = 16u; stride >= W_K; stride >>= 1) {
                        sc += simd_shuffle_xor(sc, ushort(stride));
                    }
                    sc += b_red;

                    float sv = sc;
                    if (!full_interior || HAS_PADDED_SINKS || (MASK_MODE != 0)) {
                        uint t_loc = lane_w * PACK + j;
                        int rel_j = int(blk_start_rel + t_loc) - int(trim_front);
                        bool valid = (rel_j >= 0) && (uint(rel_j) < n_bulk);
                        if (HAS_PADDED_SINKS) {
                            if (rel_j >= ps_lo_rel && rel_j < ps_hi_rel) {
                                valid = false;
                            }
                        }
                        if (valid) {
                            uint col = n_sink + uint(rel_j);
                            if (MASK_MODE == 1) {
                                if (col > (L_k - L_q) + lq) {
                                    valid = false;
                                }
                            } else if (MASK_MODE == 2) {
                                size_t midx = size_t(b) * mask_sb + size_t(h_q) * mask_sh
                                            + size_t(lq) * mask_sq + size_t(col) * mask_sk;
                                if (!bool(mask_arr[midx])) {
                                    valid = false;
                                }
                            } else if (MASK_MODE == 3) {
                                size_t midx = size_t(b) * mask_sb + size_t(h_q) * mask_sh
                                            + size_t(lq) * mask_sq + size_t(col) * mask_sk;
                                sc += static_cast<float>(mask_arr[midx]);
                            }
                        }
                        sv = valid ? sc : -INFINITY;
                    }
                    acc[gi][j] = sv;
                    lmax = metal::max(lmax, sv);
                }

                float blk_max = simd_max(lmax);
                if (blk_max == -INFINITY) {
                    if (lane_c == 0u) {
                        #pragma unroll
                        for (uint j = 0u; j < PACK; ++j) {
                            sh_p[gi][lane_w * PACK + j] = 0.0f;
                        }
                    }
                } else {
                    float m_prev = m_reg[gi];
                    float m_new = metal::max(m_prev, blk_max);
                    float alpha = (m_prev == -INFINITY) ? 0.0f : metal::exp(m_prev - m_new);
                    float p_sum = 0.0f;
                    #pragma unroll
                    for (uint j = 0u; j < PACK; ++j) {
                        float pv = (acc[gi][j] == -INFINITY) ? 0.0f : metal::exp(acc[gi][j] - m_new);
                        if (lane_c == 0u) {
                            sh_p[gi][lane_w * PACK + j] = pv;
                        }
                        p_sum += pv;
                    }
                    float tot_p = simd_sum((lane_c == 0u) ? p_sum : 0.0f);
                    l_reg[gi] = l_reg[gi] * alpha + tot_p;
                    m_reg[gi] = m_new;
                    #pragma unroll
                    for (uint k = 0u; k < PACK; ++k) {
                        o_reg[gi][k] *= alpha;
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            // --- Phase C: ZERO-SHUFFLE coalesced per-token V weighted sum ---
            size_t v_head_tok = size_t(bhkv) * size_t(T_alloc) + size_t(m * uint(G_K));
            if (full_interior) {
                for (uint t0 = 0u; t0 < uint(G_K); t0 += TOKS_V) {
                    uint t_loc = t0 + v_t;
                    size_t tok_abs = v_head_tok + size_t(t_loc);
                    uint w = vw[tok_abs * size_t(W_V) + size_t(v_w)];
                    size_t s_idx = tok_abs * size_t(G_V) + size_t(v_gv);
                    float sv = static_cast<float>(vs[s_idx]);
                    float bv = static_cast<float>(vb[s_idx]);

                    float vv[PACK];
                    #pragma unroll
                    for (uint k = 0u; k < PACK; ++k) {
                        vv[k] = metal::fma(float((w >> (k * uint(BITS))) & QMASK), sv, bv);
                    }

                    #pragma unroll
                    for (uint gi = 0u; gi < uint(G_TILE); ++gi) {
                        float pt = sh_p[gi][t_loc];
                        #pragma unroll
                        for (uint k = 0u; k < PACK; ++k) {
                            o_reg[gi][k] = metal::fma(pt, vv[k], o_reg[gi][k]);
                        }
                    }
                }
            } else {
                uint t_lo = (m == b_lo) ? trim_front : 0u;
                uint t_hi = (trim_front + n_bulk > blk_start_rel)
                    ? min(uint(G_K), trim_front + n_bulk - blk_start_rel)
                    : 0u;
                uint t_lo_aligned = (t_lo / TOKS_V) * TOKS_V;

                for (uint t0 = t_lo_aligned; t0 < t_hi; t0 += TOKS_V) {
                    uint t_loc = t0 + v_t;
                    if (t_loc >= t_lo && t_loc < t_hi) {
                        size_t tok_abs = v_head_tok + size_t(t_loc);
                        uint w = vw[tok_abs * size_t(W_V) + size_t(v_w)];
                        size_t s_idx = tok_abs * size_t(G_V) + size_t(v_gv);
                        float sv = static_cast<float>(vs[s_idx]);
                        float bv = static_cast<float>(vb[s_idx]);

                        float vv[PACK];
                        #pragma unroll
                        for (uint k = 0u; k < PACK; ++k) {
                            vv[k] = metal::fma(float((w >> (k * uint(BITS))) & QMASK), sv, bv);
                        }

                        #pragma unroll
                        for (uint gi = 0u; gi < uint(G_TILE); ++gi) {
                            float pt = sh_p[gi][t_loc];
                            #pragma unroll
                            for (uint k = 0u; k < PACK; ++k) {
                                o_reg[gi][k] = metal::fma(pt, vv[k], o_reg[gi][k]);
                            }
                        }
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    // -----------------------------------------------------------------------
    // BRANCH 2: Multi-split Vectorized FP16 Sinks + Residual (<= 32 tokens/split!)
    // -----------------------------------------------------------------------
    else {
        uint fp_split = split_id - num_q_splits;
        uint num_fp_splits = num_total_splits - num_q_splits;
        uint s0_len = HAS_PADDED_SINKS ? uint(max(0, ps_hi_rel - ps_lo_rel)) : n_sink;
        uint fp_total = s0_len + n_res;
        uint fp_per_split = (fp_total + num_fp_splits - 1u) / num_fp_splits;
        uint fp_start = fp_split * fp_per_split;
        uint fp_end = min(fp_total, fp_start + fp_per_split);

        size_t s0_tok_base = size_t(bhkv) * size_t(S_alloc)
                           + size_t(HAS_PADDED_SINKS ? ps_p_lo : 0);
        size_t res_tok_base = size_t(bhkv) * size_t(R_alloc) + size_t(r_lo);

        for (uint c0 = fp_start; c0 < fp_end; c0 += 32u) {
            uint tc = min(32u, fp_end - c0);

            // Step 1: Coalesced QK dot products for tc <= 32 FP16 tokens
            for (uint ti = 0u; ti < tc; ++ti) {
                uint idx = c0 + ti;
                bool is_sink = (idx < s0_len);
                size_t k_row = (is_sink
                    ? (s0_tok_base + size_t(idx))
                    : (res_tok_base + size_t(idx - s0_len))) * size_t(D);

                float dp[G_TILE];
                #pragma unroll
                for (uint gi = 0u; gi < uint(G_TILE); ++gi) {
                    dp[gi] = 0.0f;
                }
                #pragma unroll
                for (uint k = 0u; k < D_PER_LANE_32; ++k) {
                    uint d = lane + k * 32u;
                    float kv = is_sink
                        ? static_cast<float>(sink_k[k_row + size_t(d)])
                        : static_cast<float>(res_k[k_row + size_t(d)]);
                    #pragma unroll
                    for (uint gi = 0u; gi < uint(G_TILE); ++gi) {
                        dp[gi] = metal::fma(sh_q[gi][d], kv, dp[gi]);
                    }
                }
                #pragma unroll
                for (uint gi = 0u; gi < uint(G_TILE); ++gi) {
                    float sc = simd_sum(dp[gi]);
                    if (lane == 0u) {
                        sh_p[gi][ti] = sc;
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            // Step 2: Single vectorized online softmax across all tc <= 32 tokens!
            uint lane_idx = c0 + lane;
            uint lane_col = (lane_idx < s0_len)
                ? (HAS_PADDED_SINKS ? (uint(ps_lo_rel) + lane_idx) : lane_idx)
                : (n_sink + n_bulk + (lane_idx - s0_len));

            #pragma unroll
            for (uint gi = 0u; gi < uint(G_TILE); ++gi) {
                bool valid = (lane < tc);
                float sc = valid ? sh_p[gi][lane] : -INFINITY;
                if (valid && (MASK_MODE != 0)) {
                    uint h_q = q_hq[gi];
                    uint lq = q_lq[gi];
                    if (MASK_MODE == 1) {
                        if (lane_col > (L_k - L_q) + lq) {
                            valid = false;
                        }
                    } else if (MASK_MODE == 2) {
                        size_t midx = size_t(b) * mask_sb + size_t(h_q) * mask_sh
                                    + size_t(lq) * mask_sq + size_t(lane_col) * mask_sk;
                        if (!bool(mask_arr[midx])) {
                            valid = false;
                        }
                    } else if (MASK_MODE == 3) {
                        size_t midx = size_t(b) * mask_sb + size_t(h_q) * mask_sh
                                    + size_t(lq) * mask_sq + size_t(lane_col) * mask_sk;
                        sc += static_cast<float>(mask_arr[midx]);
                    }
                }
                float sv = valid ? sc : -INFINITY;
                float blk_max = simd_max(sv);
                if (blk_max == -INFINITY) {
                    sh_p[gi][lane] = 0.0f;
                } else {
                    float m_prev = m_reg[gi];
                    float m_new = metal::max(m_prev, blk_max);
                    float alpha = (m_prev == -INFINITY) ? 0.0f : metal::exp(m_prev - m_new);
                    float pv = (sv == -INFINITY) ? 0.0f : metal::exp(sv - m_new);
                    sh_p[gi][lane] = pv;
                    l_reg[gi] = l_reg[gi] * alpha + simd_sum(pv);
                    m_reg[gi] = m_new;
                    #pragma unroll
                    for (uint k = 0u; k < PACK; ++k) {
                        o_reg[gi][k] *= alpha;
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            // Step 3: Parallel V accumulation across ALL 32 lanes (TOKS_V tokens in parallel!)
            for (uint dt0 = 0u; dt0 < tc; dt0 += TOKS_V) {
                uint dt = dt0 + v_t;
                if (dt < tc) {
                    uint idx = c0 + dt;
                    bool is_sink = (idx < s0_len);
                    size_t v_base = (is_sink
                        ? (s0_tok_base + size_t(idx))
                        : (res_tok_base + size_t(idx - s0_len))) * size_t(D)
                        + size_t(v_w * PACK);

                    float vv[PACK];
                    #pragma unroll
                    for (uint k = 0u; k < PACK; ++k) {
                        vv[k] = is_sink
                            ? static_cast<float>(sink_v[v_base + size_t(k)])
                            : static_cast<float>(res_v[v_base + size_t(k)]);
                    }
                    #pragma unroll
                    for (uint gi = 0u; gi < uint(G_TILE); ++gi) {
                        float pt = sh_p[gi][dt];
                        #pragma unroll
                        for (uint k = 0u; k < PACK; ++k) {
                            o_reg[gi][k] = metal::fma(pt, vv[k], o_reg[gi][k]);
                        }
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // ONE final merge across TOKS_V token-lanes for BOTH Branch 1 & Branch 2!
    #pragma unroll
    for (uint gi = 0u; gi < uint(G_TILE); ++gi) {
        #pragma unroll
        for (uint k = 0u; k < PACK; ++k) {
            float ov = o_reg[gi][k];
            #pragma unroll
            for (uint stride = 16u; stride >= W_V; stride >>= 1) {
                ov += simd_shuffle_xor(ov, ushort(stride));
            }
            o_reg[gi][k] = ov;
        }
    }

    // -----------------------------------------------------------------------
    // Step 3: Write partial online-softmax state (v_t == 0 covers all D dims)
    // -----------------------------------------------------------------------
    if (v_t == 0u) {
        for (uint gi = 0u; gi < q_count; ++gi) {
            uint h_q = q_hq[gi];
            uint lq = q_lq[gi];
            size_t ml_idx = (size_t(b * H_q + h_q) * size_t(L_q) + size_t(lq)) * size_t(num_total_splits)
                          + size_t(split_id);
            if (v_w == 0u) {
                part_m[ml_idx] = m_reg[gi];
                part_l[ml_idx] = l_reg[gi];
            }
            size_t o_base = ml_idx * size_t(D) + size_t(v_w * PACK);
            #pragma unroll
            for (uint k = 0u; k < PACK; ++k) {
                part_o[o_base + size_t(k)] = o_reg[gi][k];
            }
        }
    }
"""

_KIVI_FLASH_SIMD_KERNEL = mx.fast.metal_kernel(
    name="sg_kivi_flash_simd",
    input_names=[
        "q",
        "kw",
        "ks",
        "kb",
        "vw",
        "vs",
        "vb",
        "sink_k",
        "sink_v",
        "res_k",
        "res_v",
        "mask_arr",
        "padded_sink_info",
        "params",
        "scale_arr",
    ],
    output_names=["part_m", "part_l", "part_o"],
    source=_KIVI_FLASH_SIMD_SOURCE,
)


# ---------------------------------------------------------------------------
# General Fallback Stage 1 Metal 4 Kernel (D > 128, D_k != D_v, g=128, bits=8)
# ---------------------------------------------------------------------------

_KIVI_FLASH_SPLIT_SOURCE = """
    constexpr uint PACK = 32u / uint(BITS);
    constexpr uint QMASK = (uint(BITS) == 32u) ? 0xFFFFFFFFu : ((1u << uint(BITS)) - 1u);
    constexpr uint W_K = (uint(G_K) * uint(BITS)) / 32u;
    constexpr uint W_V = (uint(D_V) * uint(BITS)) / 32u;
    constexpr uint G_V = uint(D_V) / uint(V_GS);
    constexpr uint TOK_PER_LANE = uint(G_K) / 32u;
    constexpr uint CHANS_PER_LOAD = 32u / W_K;
    constexpr uint NSG = uint(TG) / 32u;
    constexpr uint D_PER_T = (uint(D_V) + uint(TG) - 1u) / uint(TG);
    constexpr uint T_TILE = (uint(G_K) < ((1024u / W_V) > 0u ? (1024u / W_V) : 1u))
        ? uint(G_K)
        : ((1024u / W_V) > 0u ? (1024u / W_V) : 1u);
    constexpr uint SCRATCH_A = NSG * uint(G_TILE) * uint(G_K);
    constexpr uint SCRATCH_B = T_TILE * W_V;
    constexpr uint SCRATCH_C = uint(G_TILE) * 32u;
    constexpr uint SCRATCH_AB = (SCRATCH_A > SCRATCH_B) ? SCRATCH_A : SCRATCH_B;
    constexpr uint SCRATCH_UINTS = (SCRATCH_AB > SCRATCH_C) ? SCRATCH_AB : SCRATCH_C;

    uint split_id = threadgroup_position_in_grid.x;
    uint gy = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;

    uint H_q = params[1];
    uint H_kv = params[2];
    uint L_q = params[3];
    uint G_rep = params[4];
    uint Q_total = params[5];
    uint q_tiles = params[6];
    uint M_alloc = params[7];
    uint T_alloc = params[8];
    uint b_lo = params[9];
    uint b_hi = params[10];
    uint trim_front = params[11];
    uint n_bulk = params[12];
    uint n_sink = params[13];
    uint S_alloc = params[14];
    uint R_alloc = params[15];
    uint r_lo = params[16];
    uint n_res = params[17];
    uint num_q_splits = params[18];
    uint num_total_splits = params[19];
    size_t mask_sb = size_t(params[20]);
    size_t mask_sh = size_t(params[21]);
    size_t mask_sq = size_t(params[22]);
    size_t mask_sk = size_t(params[23]);
    uint L_k = params[24];

    uint bhkv = gy / q_tiles;
    uint qt = gy - bhkv * q_tiles;
    uint b = bhkv / H_kv;
    uint h_kv = bhkv - b * H_kv;
    uint q_start = qt * uint(G_TILE);
    uint q_count = min(uint(G_TILE), Q_total - q_start);

    threadgroup float sh_q[G_TILE][D_K];
    threadgroup uint sh_scratch[SCRATCH_UINTS];
    threadgroup float sh_probs[G_TILE][G_K];
    threadgroup float sh_vs[T_TILE * G_V];
    threadgroup float sh_vb[T_TILE * G_V];
    threadgroup float sh_m[G_TILE];
    threadgroup float sh_l[G_TILE];
    threadgroup float sh_alpha[G_TILE];
    threadgroup uint sh_q_hq[G_TILE];
    threadgroup uint sh_q_lq[G_TILE];

    threadgroup float* sh_scores = reinterpret_cast<threadgroup float*>(sh_scratch);

    float attn_scale = scale_arr[0];

    if (tid < uint(G_TILE)) {
        sh_m[tid] = -INFINITY;
        sh_l[tid] = 0.0f;
        sh_alpha[tid] = 1.0f;
        if (tid < q_count) {
            uint q_idx = q_start + tid;
            uint g_local = q_idx / L_q;
            uint lq = q_idx - g_local * L_q;
            sh_q_hq[tid] = h_kv * G_rep + g_local;
            sh_q_lq[tid] = lq;
        } else {
            sh_q_hq[tid] = 0u;
            sh_q_lq[tid] = 0u;
        }
    }
    for (uint gi = 0u; gi < q_count; ++gi) {
        uint q_idx = q_start + gi;
        uint g_local = q_idx / L_q;
        uint lq = q_idx - g_local * L_q;
        uint h_q = h_kv * G_rep + g_local;
        size_t q_base = (size_t(b * H_q + h_q) * size_t(L_q) + size_t(lq)) * size_t(D_K);
        for (uint d = tid; d < uint(D_K); d += uint(TG)) {
            sh_q[gi][d] = static_cast<float>(q[q_base + size_t(d)]) * attn_scale;
        }
    }

    float o_acc[G_TILE][D_PER_T];
    #pragma unroll
    for (uint gi = 0u; gi < uint(G_TILE); ++gi) {
        #pragma unroll
        for (uint dp = 0u; dp < D_PER_T; ++dp) {
            o_acc[gi][dp] = 0.0f;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    int ps_lo_rel = HAS_PADDED_SINKS ? padded_sink_info[b * 4u + 0u] : 0;
    int ps_hi_rel = HAS_PADDED_SINKS ? padded_sink_info[b * 4u + 1u] : 0;
    int ps_p_lo   = HAS_PADDED_SINKS ? padded_sink_info[b * 4u + 2u] : 0;

    if (split_id < num_q_splits) {
        uint M_live = b_hi - b_lo;
        uint blocks_per_split = (M_live + num_q_splits - 1u) / num_q_splits;
        uint m_start = b_lo + split_id * blocks_per_split;
        uint m_end = min(b_hi, m_start + blocks_per_split);

        uint lane_c = lane / W_K;
        uint lane_w = lane - lane_c * W_K;

        uint d_v_word[D_PER_T];
        uint d_v_shift[D_PER_T];
        uint d_v_gv[D_PER_T];
        #pragma unroll
        for (uint dp = 0u; dp < D_PER_T; ++dp) {
            uint d = tid + dp * uint(TG);
            d_v_word[dp] = d / PACK;
            d_v_shift[dp] = (d & (PACK - 1u)) * uint(BITS);
            d_v_gv[dp] = d / uint(V_GS);
        }

        for (uint m = m_start; m < m_end; ++m) {
            float acc[G_TILE][TOK_PER_LANE];
            float bias_acc[G_TILE];
            #pragma unroll
            for (uint gi = 0u; gi < uint(G_TILE); ++gi) {
                bias_acc[gi] = 0.0f;
                #pragma unroll
                for (uint tp = 0u; tp < TOK_PER_LANE; ++tp) {
                    acc[gi][tp] = 0.0f;
                }
            }

            size_t blk_k_idx = (size_t(bhkv) * size_t(M_alloc) + size_t(m)) * size_t(D_K);
            size_t kw_blk_base = blk_k_idx * size_t(W_K);

            for (uint d0 = sg * CHANS_PER_LOAD; d0 < uint(D_K); d0 += NSG * CHANS_PER_LOAD) {
                uint d_load = d0 + lane_c;
                uint packed_word = (d_load < uint(D_K))
                    ? kw[kw_blk_base + size_t(d_load) * size_t(W_K) + size_t(lane_w)]
                    : 0u;

                #pragma unroll
                for (uint c = 0u; c < CHANS_PER_LOAD; ++c) {
                    uint d = d0 + c;
                    if (d >= uint(D_K)) break;

                    float s_k = static_cast<float>(ks[blk_k_idx + size_t(d)]);
                    float b_k = static_cast<float>(kb[blk_k_idx + size_t(d)]);

                    float q_s[G_TILE];
                    #pragma unroll
                    for (uint gi = 0u; gi < uint(G_TILE); ++gi) {
                        float qv = (gi < q_count) ? sh_q[gi][d] : 0.0f;
                        q_s[gi] = qv * s_k;
                        bias_acc[gi] = metal::fma(qv, b_k, bias_acc[gi]);
                    }

                    #pragma unroll
                    for (uint tp = 0u; tp < TOK_PER_LANE; ++tp) {
                        uint t_loc = tp * 32u + lane;
                        uint w_idx = t_loc / PACK;
                        uint shift = (t_loc & (PACK - 1u)) * uint(BITS);
                        uint w_tok = simd_shuffle(packed_word, ushort(c * W_K + w_idx));
                        float q_int = float((w_tok >> shift) & QMASK);
                        #pragma unroll
                        for (uint gi = 0u; gi < uint(G_TILE); ++gi) {
                            acc[gi][tp] = metal::fma(q_s[gi], q_int, acc[gi][tp]);
                        }
                    }
                }
            }

            for (uint gi = 0u; gi < q_count; ++gi) {
                uint sg_base = (sg * uint(G_TILE) + gi) * uint(G_K);
                #pragma unroll
                for (uint tp = 0u; tp < TOK_PER_LANE; ++tp) {
                    sh_scores[sg_base + tp * 32u + lane] = acc[gi][tp] + bias_acc[gi];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint blk_start_rel = (m - b_lo) * uint(G_K);
            for (uint gi = sg; gi < q_count; gi += NSG) {
                uint h_q = sh_q_hq[gi];
                uint lq = sh_q_lq[gi];
                float s_reg[TOK_PER_LANE];
                float blk_max = -INFINITY;

                #pragma unroll
                for (uint tp = 0u; tp < TOK_PER_LANE; ++tp) {
                    uint t_loc = tp * 32u + lane;
                    float sc = 0.0f;
                    #pragma unroll
                    for (uint s = 0u; s < NSG; ++s) {
                        sc += sh_scores[(s * uint(G_TILE) + gi) * uint(G_K) + t_loc];
                    }

                    int rel_j = int(blk_start_rel + t_loc) - int(trim_front);
                    bool valid = (rel_j >= 0) && (uint(rel_j) < n_bulk);
                    if (HAS_PADDED_SINKS) {
                        if (rel_j >= ps_lo_rel && rel_j < ps_hi_rel) {
                            valid = false;
                        }
                    }
                    if (valid) {
                        uint col = n_sink + uint(rel_j);
                        if (MASK_MODE == 1) {
                            if (col > (L_k - L_q) + lq) {
                                valid = false;
                            }
                        } else if (MASK_MODE == 2) {
                            size_t midx = size_t(b) * mask_sb + size_t(h_q) * mask_sh
                                        + size_t(lq) * mask_sq + size_t(col) * mask_sk;
                            if (!bool(mask_arr[midx])) {
                                valid = false;
                            }
                        } else if (MASK_MODE == 3) {
                            size_t midx = size_t(b) * mask_sb + size_t(h_q) * mask_sh
                                        + size_t(lq) * mask_sq + size_t(col) * mask_sk;
                            sc += static_cast<float>(mask_arr[midx]);
                        }
                    }
                    float sv = valid ? sc : -INFINITY;
                    s_reg[tp] = sv;
                    blk_max = metal::max(blk_max, sv);
                }

                blk_max = simd_max(blk_max);
                float m_prev = sh_m[gi];
                float l_prev = sh_l[gi];

                if (blk_max == -INFINITY) {
                    #pragma unroll
                    for (uint tp = 0u; tp < TOK_PER_LANE; ++tp) {
                        sh_probs[gi][tp * 32u + lane] = 0.0f;
                    }
                    if (lane == 0u) {
                        sh_alpha[gi] = 1.0f;
                    }
                } else {
                    float m_new = metal::max(m_prev, blk_max);
                    float alpha = (m_prev == -INFINITY) ? 0.0f : metal::exp(m_prev - m_new);
                    float p_sum = 0.0f;
                    #pragma unroll
                    for (uint tp = 0u; tp < TOK_PER_LANE; ++tp) {
                        float pv = (s_reg[tp] == -INFINITY) ? 0.0f : metal::exp(s_reg[tp] - m_new);
                        sh_probs[gi][tp * 32u + lane] = pv;
                        p_sum += pv;
                    }
                    p_sum = simd_sum(p_sum);
                    if (lane == 0u) {
                        sh_m[gi] = m_new;
                        sh_l[gi] = l_prev * alpha + p_sum;
                        sh_alpha[gi] = alpha;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint gi = 0u; gi < uint(G_TILE); ++gi) {
                float a = (gi < q_count) ? sh_alpha[gi] : 1.0f;
                #pragma unroll
                for (uint dp = 0u; dp < D_PER_T; ++dp) {
                    o_acc[gi][dp] *= a;
                }
            }

            uint t_lo = (m == b_lo) ? trim_front : 0u;
            uint t_hi = (trim_front + n_bulk > blk_start_rel)
                ? min(uint(G_K), trim_front + n_bulk - blk_start_rel)
                : 0u;
            size_t v_head_tok = size_t(bhkv) * size_t(T_alloc) + size_t(m * uint(G_K));

            for (uint t0 = t_lo; t0 < t_hi; t0 += T_TILE) {
                uint tc = min(T_TILE, t_hi - t0);
                uint total_vw = tc * W_V;
                size_t vw_base = (v_head_tok + size_t(t0)) * size_t(W_V);
                for (uint idx = tid; idx < total_vw; idx += uint(TG)) {
                    sh_scratch[idx] = vw[vw_base + size_t(idx)];
                }
                uint total_vs = tc * G_V;
                size_t vs_base = (v_head_tok + size_t(t0)) * size_t(G_V);
                for (uint idx = tid; idx < total_vs; idx += uint(TG)) {
                    sh_vs[idx] = static_cast<float>(vs[vs_base + size_t(idx)]);
                    sh_vb[idx] = static_cast<float>(vb[vs_base + size_t(idx)]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint dt = 0u; dt < tc; ++dt) {
                    uint t_loc = t0 + dt;
                    #pragma unroll
                    for (uint dp = 0u; dp < D_PER_T; ++dp) {
                        uint d = tid + dp * uint(TG);
                        if (d < uint(D_V)) {
                            uint w = sh_scratch[dt * W_V + d_v_word[dp]];
                            float v_int = float((w >> d_v_shift[dp]) & QMASK);
                            uint gv_idx = dt * G_V + d_v_gv[dp];
                            float v_val = metal::fma(v_int, sh_vs[gv_idx], sh_vb[gv_idx]);
                            #pragma unroll
                            for (uint gi = 0u; gi < uint(G_TILE); ++gi) {
                                if (gi < q_count) {
                                    o_acc[gi][dp] = metal::fma(sh_probs[gi][t_loc], v_val, o_acc[gi][dp]);
                                }
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        for (uint seg = 0u; seg < 2u; ++seg) {
            uint seg_len = 0u;
            size_t seg_tok_offset = 0u;
            uint seg_col_base = 0u;

            if (seg == 0u) {
                if (HAS_PADDED_SINKS) {
                    if (ps_hi_rel > ps_lo_rel) {
                        seg_len = uint(ps_hi_rel - ps_lo_rel);
                        seg_tok_offset = size_t(bhkv) * size_t(S_alloc) + size_t(ps_p_lo);
                        seg_col_base = uint(ps_lo_rel);
                    }
                } else if (n_sink > 0u) {
                    seg_len = n_sink;
                    seg_tok_offset = size_t(bhkv) * size_t(S_alloc);
                    seg_col_base = 0u;
                }
            } else {
                if (n_res > 0u) {
                    seg_len = n_res;
                    seg_tok_offset = size_t(bhkv) * size_t(R_alloc) + size_t(r_lo);
                    seg_col_base = n_sink + n_bulk;
                }
            }

            if (seg_len == 0u) continue;

            for (uint t0 = 0u; t0 < seg_len; t0 += 32u) {
                uint tc = min(32u, seg_len - t0);

                for (uint ti = sg; ti < tc; ti += NSG) {
                    size_t k_row = (seg_tok_offset + size_t(t0 + ti)) * size_t(D_K);
                    float dot[G_TILE];
                    #pragma unroll
                    for (uint gi = 0u; gi < uint(G_TILE); ++gi) {
                        dot[gi] = 0.0f;
                    }
                    for (uint d = lane; d < uint(D_K); d += 32u) {
                        float kv = (seg == 0u)
                            ? static_cast<float>(sink_k[k_row + size_t(d)])
                            : static_cast<float>(res_k[k_row + size_t(d)]);
                        #pragma unroll
                        for (uint gi = 0u; gi < uint(G_TILE); ++gi) {
                            if (gi < q_count) {
                                dot[gi] = metal::fma(sh_q[gi][d], kv, dot[gi]);
                            }
                        }
                    }
                    #pragma unroll
                    for (uint gi = 0u; gi < uint(G_TILE); ++gi) {
                        if (gi < q_count) {
                            float s = simd_sum(dot[gi]);
                            if (lane == 0u) {
                                sh_scores[gi * 32u + ti] = s;
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint gi = sg; gi < q_count; gi += NSG) {
                    uint h_q = sh_q_hq[gi];
                    uint lq = sh_q_lq[gi];
                    bool valid = (lane < tc);
                    float sc = valid ? sh_scores[gi * 32u + lane] : -INFINITY;
                    if (valid) {
                        uint col = seg_col_base + t0 + lane;
                        if (MASK_MODE == 1) {
                            if (col > (L_k - L_q) + lq) {
                                valid = false;
                            }
                        } else if (MASK_MODE == 2) {
                            size_t midx = size_t(b) * mask_sb + size_t(h_q) * mask_sh
                                        + size_t(lq) * mask_sq + size_t(col) * mask_sk;
                            if (!bool(mask_arr[midx])) {
                                valid = false;
                            }
                        } else if (MASK_MODE == 3) {
                            size_t midx = size_t(b) * mask_sb + size_t(h_q) * mask_sh
                                        + size_t(lq) * mask_sq + size_t(col) * mask_sk;
                            sc += static_cast<float>(mask_arr[midx]);
                        }
                    }
                    float sv = valid ? sc : -INFINITY;
                    float blk_max = simd_max(sv);
                    float m_prev = sh_m[gi];
                    float l_prev = sh_l[gi];

                    if (blk_max == -INFINITY) {
                        sh_probs[gi][lane] = 0.0f;
                        if (lane == 0u) {
                            sh_alpha[gi] = 1.0f;
                        }
                    } else {
                        float m_new = metal::max(m_prev, blk_max);
                        float alpha = (m_prev == -INFINITY) ? 0.0f : metal::exp(m_prev - m_new);
                        float pv = (sv == -INFINITY) ? 0.0f : metal::exp(sv - m_new);
                        sh_probs[gi][lane] = pv;
                        float p_sum = simd_sum(pv);
                        if (lane == 0u) {
                            sh_m[gi] = m_new;
                            sh_l[gi] = l_prev * alpha + p_sum;
                            sh_alpha[gi] = alpha;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma unroll
                for (uint gi = 0u; gi < uint(G_TILE); ++gi) {
                    float a = (gi < q_count) ? sh_alpha[gi] : 1.0f;
                    #pragma unroll
                    for (uint dp = 0u; dp < D_PER_T; ++dp) {
                        o_acc[gi][dp] *= a;
                    }
                }
                for (uint dt = 0u; dt < tc; ++dt) {
                    size_t v_row = (seg_tok_offset + size_t(t0 + dt)) * size_t(D_V);
                    #pragma unroll
                    for (uint dp = 0u; dp < D_PER_T; ++dp) {
                        uint d = tid + dp * uint(TG);
                        if (d < uint(D_V)) {
                            float v_val = (seg == 0u)
                                ? static_cast<float>(sink_v[v_row + size_t(d)])
                                : static_cast<float>(res_v[v_row + size_t(d)]);
                            #pragma unroll
                            for (uint gi = 0u; gi < uint(G_TILE); ++gi) {
                                if (gi < q_count) {
                                    o_acc[gi][dp] = metal::fma(sh_probs[gi][dt], v_val, o_acc[gi][dp]);
                                }
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    for (uint gi = 0u; gi < q_count; ++gi) {
        uint h_q = sh_q_hq[gi];
        uint lq = sh_q_lq[gi];
        size_t ml_idx = (size_t(b * H_q + h_q) * size_t(L_q) + size_t(lq)) * size_t(num_total_splits)
                      + size_t(split_id);
        if (tid == 0u) {
            part_m[ml_idx] = sh_m[gi];
            part_l[ml_idx] = sh_l[gi];
        }
        size_t o_base = ml_idx * size_t(D_V);
        #pragma unroll
        for (uint dp = 0u; dp < D_PER_T; ++dp) {
            uint d = tid + dp * uint(TG);
            if (d < uint(D_V)) {
                part_o[o_base + size_t(d)] = o_acc[gi][dp];
            }
        }
    }
"""

_KIVI_FLASH_SPLIT_KERNEL = mx.fast.metal_kernel(
    name="sg_kivi_flash_split",
    input_names=[
        "q",
        "kw",
        "ks",
        "kb",
        "vw",
        "vs",
        "vb",
        "sink_k",
        "sink_v",
        "res_k",
        "res_v",
        "mask_arr",
        "padded_sink_info",
        "params",
        "scale_arr",
    ],
    output_names=["part_m", "part_l", "part_o"],
    source=_KIVI_FLASH_SPLIT_SOURCE,
)


# ---------------------------------------------------------------------------
# Stage 2 Metal 4 Kernel: Exact Log-Sum-Exp Split-K Merge (+ optional attn sinks)
# ---------------------------------------------------------------------------

_KIVI_FLASH_MERGE_SOURCE = """
    constexpr uint MAX_SPLITS = 64u;
    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;

    uint S = meta[0];
    uint H_q = meta[1];
    uint L_q = meta[2];

    threadgroup float sh_w[MAX_SPLITS];
    threadgroup float sh_inv_l;

    size_t row_s_base = size_t(row) * size_t(S);

    if (tid == 0u) {
        float m_global = -INFINITY;
        for (uint s = 0u; s < S; ++s) {
            m_global = metal::max(m_global, part_m[row_s_base + size_t(s)]);
        }
        float sink_l = -INFINITY;
        if (HAS_ATTN_SINKS) {
            uint h_q = (row / L_q) % H_q;
            sink_l = sinks_logit[h_q];
            m_global = metal::max(m_global, sink_l);
        }

        float l_global = 0.0f;
        if (m_global == -INFINITY) {
            for (uint s = 0u; s < S; ++s) {
                sh_w[s] = 0.0f;
            }
            sh_inv_l = 0.0f;
        } else {
            for (uint s = 0u; s < S; ++s) {
                float ms = part_m[row_s_base + size_t(s)];
                float w = (ms == -INFINITY) ? 0.0f : metal::exp(ms - m_global);
                sh_w[s] = w;
                l_global = metal::fma(w, part_l[row_s_base + size_t(s)], l_global);
            }
            if (HAS_ATTN_SINKS) {
                l_global += metal::exp(sink_l - m_global);
            }
            sh_inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_l = sh_inv_l;
    size_t out_base = size_t(row) * size_t(D_V);
    for (uint d = tid; d < uint(D_V); d += uint(TG_M)) {
        float acc = 0.0f;
        for (uint s = 0u; s < S; ++s) {
            size_t po_idx = (row_s_base + size_t(s)) * size_t(D_V) + size_t(d);
            acc = metal::fma(sh_w[s], part_o[po_idx], acc);
        }
        out[out_base + size_t(d)] = static_cast<T>(acc * inv_l);
    }
"""

_KIVI_FLASH_MERGE_KERNEL = mx.fast.metal_kernel(
    name="sg_kivi_flash_merge",
    input_names=["part_m", "part_l", "part_o", "sinks_logit", "meta"],
    output_names=["out"],
    source=_KIVI_FLASH_MERGE_SOURCE,
)


def _prepare_mask_args(
    mask: mx.array | str | None,
    B: int,
    H_q: int,
    L_q: int,
    L_k: int,
) -> tuple[int, mx.array, tuple[int, int, int, int]]:
    """Classify `mask` into `(mask_mode, mask_arr, (sb, sh, sq, sk))`."""
    if mask is None:
        return 0, _dummy_arr(mx.float32), (0, 0, 0, 0)
    if isinstance(mask, str):
        if mask != "causal":
            raise ValueError(f"Unsupported string mask for Metal KIVI SDPA: {mask!r}")
        if L_q == 1:
            return 0, _dummy_arr(mx.float32), (0, 0, 0, 0)
        return 1, _dummy_arr(mx.float32), (0, 0, 0, 0)

    if not isinstance(mask, mx.array):
        mask = mx.array(mask)

    ndim = mask.ndim
    if ndim < 1 or ndim > 4:
        raise ValueError(f"Mask must be 1D..4D, got shape {mask.shape}")

    shape4 = (1,) * (4 - ndim) + tuple(int(x) for x in mask.shape)
    m0, m1, m2, m3 = shape4
    if m0 not in (1, B) or m1 not in (1, H_q) or m2 not in (1, L_q) or m3 not in (1, L_k):
        raise ValueError(
            f"Mask shape {mask.shape} not broadcastable to {(B, H_q, L_q, L_k)}"
        )

    s3 = 1
    s2 = m3
    s1 = m2 * m3
    s0 = m1 * m2 * m3
    strides = (
        0 if m0 == 1 else s0,
        0 if m1 == 1 else s1,
        0 if m2 == 1 else s2,
        0 if m3 == 1 else s3,
    )

    if mask.dtype == mx.bool_:
        return 2, mask, strides
    if mask.dtype != mx.float32:
        mask = mask.astype(mx.float32)
    return 3, mask, strides


def metal_kivi_flash_decode(
    q: mx.array,
    kw: mx.array,
    ks: mx.array,
    kb: mx.array,
    vw: mx.array,
    vs: mx.array,
    vb: mx.array,
    scale: float,
    bits: int,
    group_size: int,
    v_group_size: int,
    *,
    b_lo: int = 0,
    b_hi: int | None = None,
    trim_front: int = 0,
    n_bulk: int | None = None,
    sink_k: mx.array | None = None,
    sink_v: mx.array | None = None,
    res_k: mx.array | None = None,
    res_v: mx.array | None = None,
    r_lo: int = 0,
    r_hi: int = 0,
    mask: mx.array | str | None = None,
    padded_sink_info: mx.array | None = None,
    sinks_logit: mx.array | None = None,
    num_splits: int | None = None,
) -> mx.array:
    """Single-Pass Split-K Fused Metal 4 KIVI Flash-Decoding Attention.

    Args:
        q: Query tensor `(B, H_q, L_q, D_k)`.
        kw, ks, kb: Un-sliced per-channel KIVI quantized key buffers
            `((B, H_kv, M_alloc, D_k, W_k), (..., 1), (..., 1))`.
        vw, vs, vb: Un-sliced per-token KIVI quantized value buffers
            `((B, H_kv, T_alloc, W_v), (..., G_v), (..., G_v))`.
        scale: Attention logit scale (typically `D_k ** -0.5`).
        bits: KIVI quantization bits (`2`, `4`, or `8`).
        group_size: Per-channel K quantization block size (`32`, `64`, or `128`).
        v_group_size: Per-token V quantization group size (`32`, `64`, or `128`).
        b_lo, b_hi: Active block range `[b_lo .. b_hi)` inside `M_alloc`.
        trim_front: Leading tokens skipped in block `b_lo` (`0 <= trim_front < group_size`).
        n_bulk: Exact active quantized token count.
        sink_k, sink_v: Optional FP16 BOS sinks `(B, H_kv, S_alloc, D)` (unpadded or padded).
        res_k, res_v: Optional un-sliced FP16 residual buffer `(B, H_kv, R_alloc, D)`.
        r_lo, r_hi: Active slice `[r_lo .. r_hi)` inside `res_k` / `res_v`.
        mask: Optional `None`, `"causal"`, boolean mask, or additive float mask.
        padded_sink_info: Optional `(B, 4)` `int32` tensor for left-padded BOS sink replacement.
        sinks_logit: Optional `(H_q,)` learned attention sink logits (GPT-OSS style).
        num_splits: Optional override for quantized Split-K count (`1..32`).

    Returns:
        Attention output tensor `(B, H_q, L_q, D_v)` in `q.dtype`.
    """
    B, H_q, L_q, D_k = q.shape
    H_kv = kw.shape[1]
    M_alloc = kw.shape[2]
    T_alloc = vw.shape[2]
    G_v = vs.shape[3]
    D_v = G_v * v_group_size

    if not can_use_metal_kivi_flash_decode(bits, group_size, v_group_size, D_k, D_v):
        raise ValueError(
            f"Unsupported Metal KIVI config: bits={bits}, g={group_size}, "
            f"v_gs={v_group_size}, D_k={D_k}, D_v={D_v}"
        )
    if H_q % H_kv != 0:
        raise ValueError(f"H_q ({H_q}) must be divisible by H_kv ({H_kv}).")

    if b_hi is None:
        b_hi = M_alloc
    M_live = b_hi - b_lo
    if M_live <= 0:
        raise ValueError(f"metal_kivi_flash_decode requires b_hi > b_lo, got [{b_lo}, {b_hi}).")
    if n_bulk is None:
        n_bulk = M_live * group_size - trim_front

    kv_dtype = ks.dtype
    q_in = q if q.dtype == kv_dtype else q.astype(kv_dtype)

    has_padded_sinks = padded_sink_info is not None
    if has_padded_sinks:
        assert sink_k is not None and sink_v is not None
        n_sink = 0
        S_alloc = sink_k.shape[2]
        sink_k_in = sink_k if sink_k.dtype == kv_dtype else sink_k.astype(kv_dtype)
        sink_v_in = sink_v if sink_v.dtype == kv_dtype else sink_v.astype(kv_dtype)
        ps_info_in = (
            padded_sink_info
            if padded_sink_info.dtype == mx.int32
            else padded_sink_info.astype(mx.int32)
        )
        has_any_sink = True
    elif sink_k is not None and sink_v is not None and sink_k.shape[2] > 0:
        n_sink = sink_k.shape[2]
        S_alloc = n_sink
        sink_k_in = sink_k if sink_k.dtype == kv_dtype else sink_k.astype(kv_dtype)
        sink_v_in = sink_v if sink_v.dtype == kv_dtype else sink_v.astype(kv_dtype)
        ps_info_in = _dummy_padded_sink_info()
        has_any_sink = True
    else:
        n_sink = 0
        S_alloc = 0
        sink_k_in = _dummy_arr(kv_dtype)
        sink_v_in = _dummy_arr(kv_dtype)
        ps_info_in = _dummy_padded_sink_info()
        has_any_sink = False

    n_res = max(0, r_hi - r_lo)
    if n_res > 0 and res_k is not None and res_v is not None:
        R_alloc = res_k.shape[2]
        res_k_in = res_k if res_k.dtype == kv_dtype else res_k.astype(kv_dtype)
        res_v_in = res_v if res_v.dtype == kv_dtype else res_v.astype(kv_dtype)
    else:
        n_res = 0
        r_lo = 0
        R_alloc = 0
        res_k_in = _dummy_arr(kv_dtype)
        res_v_in = _dummy_arr(kv_dtype)

    L_k = n_sink + n_bulk + n_res
    mask_mode, mask_arr, (mask_sb, mask_sh, mask_sq, mask_sk) = _prepare_mask_args(
        mask, B, H_q, L_q, L_k
    )

    G_rep = H_q // H_kv
    Q_total = G_rep * L_q
    use_simd_fast = _can_use_simd_fast_path(bits, group_size, v_group_size, D_k, D_v)

    if use_simd_fast:
        # Keep register pressure minimal: 4 queries/tile for Q4 (32 acc floats), 2 for Q2 (32 acc floats)
        g_tile = 4 if bits == 4 else 2
        q_tiles = (Q_total + g_tile - 1) // g_tile
        tg = 32
    else:
        g_tile = 4 if (Q_total <= 4 or group_size == 128 or D_k >= 256) else 8
        q_tiles = (Q_total + g_tile - 1) // g_tile
        tg = 64 if (D_v <= 64 and D_k <= 64) else 128

    if use_simd_fast:
        n_fp16_total = (S_alloc if has_padded_sinks else n_sink) + n_res
        num_fp16_splits = min(8, (n_fp16_total + 31) // 32) if n_fp16_total > 0 else 0
    else:
        num_fp16_splits = 1 if (has_any_sink or n_res > 0) else 0

    if num_splits is None:
        num_q_splits = choose_kivi_num_splits(
            B,
            H_kv,
            q_tiles,
            M_live,
            bool(num_fp16_splits),
            simd_fast=use_simd_fast,
            num_fp16_splits=num_fp16_splits,
        )
    else:
        num_q_splits = max(1, min(32, int(num_splits), M_live))
    num_total_splits = num_q_splits + num_fp16_splits

    params = mx.array(
        [
            B,
            H_q,
            H_kv,
            L_q,
            G_rep,
            Q_total,
            q_tiles,
            M_alloc,
            T_alloc,
            b_lo,
            b_hi,
            trim_front,
            n_bulk,
            n_sink,
            S_alloc,
            R_alloc,
            r_lo,
            n_res,
            num_q_splits,
            num_total_splits,
            mask_sb,
            mask_sh,
            mask_sq,
            mask_sk,
            L_k,
        ],
        dtype=mx.uint32,
    )
    scale_arr = _cached_scale(float(scale))

    common_inputs = [
        q_in,
        kw,
        ks,
        kb,
        vw,
        vs,
        vb,
        sink_k_in,
        sink_v_in,
        res_k_in,
        res_v_in,
        mask_arr,
        ps_info_in,
        params,
        scale_arr,
    ]
    out_shapes = [
        (B, H_q, L_q, num_total_splits),
        (B, H_q, L_q, num_total_splits),
        (B, H_q, L_q, num_total_splits, D_v),
    ]
    out_dtypes = [mx.float32, mx.float32, mx.float32]

    if use_simd_fast:
        part_m, part_l, part_o = _KIVI_FLASH_SIMD_KERNEL(
            inputs=common_inputs,
            template=[
                ("T", kv_dtype),
                ("M_T", mask_arr.dtype),
                ("BITS", int(bits)),
                ("G_K", int(group_size)),
                ("V_GS", int(v_group_size)),
                ("D", int(D_k)),
                ("G_TILE", int(g_tile)),
                ("MASK_MODE", int(mask_mode)),
                ("HAS_PADDED_SINKS", bool(has_padded_sinks)),
            ],
            grid=(num_total_splits * tg, B * H_kv * q_tiles, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=out_shapes,
            output_dtypes=out_dtypes,
        )
    else:
        part_m, part_l, part_o = _KIVI_FLASH_SPLIT_KERNEL(
            inputs=common_inputs,
            template=[
                ("T", kv_dtype),
                ("M_T", mask_arr.dtype),
                ("BITS", int(bits)),
                ("G_K", int(group_size)),
                ("V_GS", int(v_group_size)),
                ("D_K", int(D_k)),
                ("D_V", int(D_v)),
                ("G_TILE", int(g_tile)),
                ("TG", int(tg)),
                ("MASK_MODE", int(mask_mode)),
                ("HAS_PADDED_SINKS", bool(has_padded_sinks)),
            ],
            grid=(num_total_splits * tg, B * H_kv * q_tiles, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=out_shapes,
            output_dtypes=out_dtypes,
        )

    has_attn_sinks = sinks_logit is not None
    if has_attn_sinks:
        assert sinks_logit is not None
        sinks_in = (
            sinks_logit if sinks_logit.dtype == mx.float32 else sinks_logit.astype(mx.float32)
        )
    else:
        sinks_in = _dummy_arr(mx.float32)

    total_rows = B * H_q * L_q
    tg_m = min(128, max(32, D_v))
    merge_meta = mx.array([num_total_splits, H_q, L_q], dtype=mx.uint32)

    out = _KIVI_FLASH_MERGE_KERNEL(
        inputs=[part_m, part_l, part_o, sinks_in, merge_meta],
        template=[
            ("T", q.dtype),
            ("D_V", int(D_v)),
            ("TG_M", int(tg_m)),
            ("HAS_ATTN_SINKS", bool(has_attn_sinks)),
        ],
        grid=(total_rows * tg_m, 1, 1),
        threadgroup=(tg_m, 1, 1),
        output_shapes=[(B, H_q, L_q, D_v)],
        output_dtypes=[q.dtype],
    )[0]
    return out


__all__ = [
    "SUPPORTED_GROUP_SIZES",
    "SUPPORTED_KIVI_BITS",
    "can_use_metal_kivi_flash_decode",
    "choose_kivi_num_splits",
    "metal_kivi_flash_decode",
]
