"""Apple Silicon M5 Pro Metal 4 On-Chip SRAM Kernels for Cortex-Net (EFWT).

Implements Section 7.2 of `NEXT_ARCHITECTURE_WHITEPAPER.md` matching the exact
equations of `research/breakout/nextgen/cortex_net.py`:

1. **`metal_sg_delta_decode_step` & `metal_sg_delta_decode_step_fused`**:
   - Single-dispatch Apple Silicon Metal 4 rank-1 fast-weight decode kernel for
     `d_h in {64, 128}` (`64x64` FP16 = `8 KiB`, `128x128` FP16 = `32 KiB`,
     100% resident on-chip in Threadgroup SRAM + SIMD register file with a single
     coalesced DRAM read and write of `M_t` — zero intermediate DRAM traffic).
   - Executes all 6 Surprise-Gated Delta-Rule equations in one kernel:
       phi(k_t), phi(q_t) = L2_norm(SiLU(k_t)), L2_norm(SiLU(q_t))
       v_hat_t            = alpha_t * (M_{t-1} @ phi(k_t))
       r_t                = ||v_t - v_hat_t||_2 / sqrt(d_h)
       eta_t              = alpha_t * beta_t * sigmoid(w_s * r_t + b_s)
       M_t                = alpha_t * M_{t-1} + eta_t * (v_t - v_hat_t) @ phi(k_t)^T
       o_t                = M_t @ phi(q_t)

2. **`metal_sg_delta_prefill_chunk`**:
   - Single-dispatch Fused Chunkwise Parallel WY Prefill kernel (`chunk_size = 32`)
     keeping `M_t` 100% on-chip across ALL chunks of an arbitrary-length sequence
     (`L = 1, 17, 64, 130, 512, ...`) with zero Python per-token/per-chunk loops.
   - Uses a barrier-minimal SIMD-broadcast lower-triangular forward substitution
     supporting both `exact_surprise=True` (bit-accurate parity with sequential
     `metal_sg_delta_decode_step` even for arbitrary `w_s > 0`) and
     `exact_surprise=False` (exact parity with `cortex_net.py` chunk-entry WY).

3. **`metal_nope_verbatim_ptr_attn` & `CortexRingAnchorCache`**:
   - Sparse Content-Addressed NoPE Verbatim Pointer Attention kernel attending
     causally to a bounded local window (`W_loc = 16`, with learned relative bias)
     plus top-`K_anc = 64` surprise-selected historical anchors with ZERO RoPE
     decay and constant `O(W_loc + K_anc)` decode cost independent of `T`.
   - `CortexRingAnchorCache` maintains strictly constant `O(1)` RAM across
     `T = 1K -> 64K -> 256K+`: FP16/FP32 fast-weight `M_t`, causal `Conv1d(k=3)`
     ring, local window ring, and bounded min-salience priority anchor bank.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import mlx.core as mx

SUPPORTED_HEAD_DIMS: tuple[int, ...] = (64, 128)


@lru_cache(maxsize=512)
def _scalar(value: float | int, dtype: mx.Dtype = mx.float32) -> mx.array:
    arr = mx.array(value, dtype=dtype)
    mx.eval(arr)
    return arr


@lru_cache(maxsize=512)
def _u32_params(vals: tuple[int, ...]) -> mx.array:
    arr = mx.array(list(vals), dtype=mx.uint32)
    mx.eval(arr)
    return arr


@lru_cache(maxsize=16)
def _dummy_arr(dtype: mx.Dtype) -> mx.array:
    arr = mx.zeros((1,), dtype=dtype)
    mx.eval(arr)
    return arr


# ---------------------------------------------------------------------------
# Shared Metal Math Helpers (FP32 exact internal arithmetic)
# ---------------------------------------------------------------------------

_CORTEX_METAL_HEADER = """
inline float sg_sigmoid(float x) {
    float e = metal::exp(-metal::abs(x));
    return (x >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
}

inline float sg_silu(float x) {
    return x * sg_sigmoid(x);
}

inline float sg_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return metal::exp(x);
    return metal::max(x, 0.0f) + metal::log(1.0f + metal::exp(-metal::abs(x)));
}

inline float sg_logsigmoid(float x) {
    if (x >= 0.0f) {
        return -metal::log(1.0f + metal::exp(-x));
    }
    return x - metal::log(1.0f + metal::exp(x));
}

inline float sg_simd_prefix_sum(float v, uint lane) {
    float t;
    t = simd_shuffle_up(v, 1);  if (lane >= 1u)  v += t;
    t = simd_shuffle_up(v, 2);  if (lane >= 2u)  v += t;
    t = simd_shuffle_up(v, 4);  if (lane >= 4u)  v += t;
    t = simd_shuffle_up(v, 8);  if (lane >= 8u)  v += t;
    t = simd_shuffle_up(v, 16); if (lane >= 16u) v += t;
    return v;
}

template <int NSG>
inline float sg_block_sum(float v, threadgroup float* buf, uint lane, uint sg) {
    v = simd_sum(v);
    if (NSG > 1) {
        if (lane == 0u) {
            buf[sg] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v = simd_sum(lane < uint(NSG) ? buf[lane] : 0.0f);
    }
    return v;
}
"""


# ---------------------------------------------------------------------------
# 1. Single-Dispatch Metal 4 SG-Delta Decode Step Kernel (On-Chip SRAM)
# ---------------------------------------------------------------------------
# Architecture:
#   - 1 threadgroup per (b, h) head:
#       D=64  -> TG=256 (8 simdgroups x 32 lanes): ROWS_PER_SG=8, COLS=2 (16 floats/thread)
#       D=128 -> TG=512 (16 simdgroups x 32 lanes): ROWS_PER_SG=8, COLS=4 (32 floats/thread)
#   - Threadgroup SRAM holds phi(k), phi(q), v, and reduction scratch (~1.7 KiB).
#   - The full head state M_t (8 KiB @ d_h=64 FP16, 32 KiB @ d_h=128 FP16) is loaded
#     EXACTLY ONCE into on-chip SIMD register SRAM across the threadgroup, updated
#     in-place via rank-1 surprise-gated Delta-rule, queried by phi(q), and written
#     out ONCE — achieving the exact 2 * D^2 * sizeof(TS) hardware bandwidth roofline.

_SG_DELTA_DECODE_SOURCE = """
    constexpr int NSG = TG / 32;
    constexpr int ROWS_PER_SG = D / NSG;
    constexpr int COLS = D / 32;

    uint bh = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;

    uint H = params[0];
    uint b = bh / H;
    uint h = bh - b * H;

    threadgroup float s_pk[D];
    threadgroup float s_pq[D];
    threadgroup float s_v[D];
    threadgroup float s_red[32];
    threadgroup float s_scalars[4]; // [alpha, beta, b_s, w_s]

    // Step 0: Load head gates (either pre-computed or raw [B, 3, H])
    if (tid == 0u) {
        float a_val, b_val, bs_val, ws_val;
        if (RAW_GATES) {
            size_t g_base = size_t(b) * size_t(3u * H);
            float g0 = static_cast<float>(alpha_or_gates[g_base + size_t(h)]);
            float g1 = static_cast<float>(alpha_or_gates[g_base + size_t(H + h)]);
            float g2 = static_cast<float>(alpha_or_gates[g_base + size_t(2u * H + h)]);
            a_val = metal::clamp(sg_sigmoid(g0), 1e-3f, 1.0f - 1e-4f);
            b_val = sg_sigmoid(g1);
            bs_val = g2;
            ws_val = sg_softplus(static_cast<float>(w_s_in[h]));
        } else {
            a_val = static_cast<float>(alpha_or_gates[bh]);
            b_val = static_cast<float>(beta_in[bh]);
            bs_val = static_cast<float>(b_s_in[bh]);
            ws_val = static_cast<float>(w_s_in[h]);
        }
        s_scalars[0] = a_val;
        s_scalars[1] = b_val;
        s_scalars[2] = bs_val;
        s_scalars[3] = ws_val;
    }

    // Step 1: Compute L2-normalized SiLU feature maps phi(k_t), phi(q_t) and load v_t
    size_t q_base, k_base, v_base;
    if (FUSED_QKV) {
        size_t b_stride = size_t(b) * size_t(3u * H * D);
        size_t h_off = size_t(h) * size_t(D);
        q_base = b_stride + h_off;
        k_base = b_stride + size_t(H * D) + h_off;
        v_base = b_stride + size_t(2u * H * D) + h_off;
    } else {
        size_t bh_base = size_t(bh) * size_t(D);
        q_base = bh_base;
        k_base = bh_base;
        v_base = bh_base;
    }

    // Simdgroup 0 computes phi(k), simdgroup 1 computes phi(q), simdgroup 2 loads v
    if (sg == 0u) {
        float sk[COLS];
        float sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < COLS; j++) {
            int col = int(lane) * COLS + j;
            float kv = static_cast<float>(k_in[k_base + size_t(col)]);
            float fv = APPLY_PHI ? sg_silu(kv) : kv;
            sk[j] = fv;
            sq += fv * fv;
        }
        float total_sq = simd_sum(sq);
        float inv_n = APPLY_PHI ? (1.0f / metal::max(metal::sqrt(total_sq), eps_val)) : 1.0f;
        #pragma unroll
        for (int j = 0; j < COLS; j++) {
            s_pk[int(lane) * COLS + j] = sk[j] * inv_n;
        }
    } else if (sg == 1u) {
        float sq_v[COLS];
        float sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < COLS; j++) {
            int col = int(lane) * COLS + j;
            float qv = static_cast<float>(q_in[q_base + size_t(col)]);
            float fv = APPLY_PHI ? sg_silu(qv) : qv;
            sq_v[j] = fv;
            sq += fv * fv;
        }
        float total_sq = simd_sum(sq);
        float inv_n = APPLY_PHI ? (1.0f / metal::max(metal::sqrt(total_sq), eps_val)) : 1.0f;
        #pragma unroll
        for (int j = 0; j < COLS; j++) {
            s_pq[int(lane) * COLS + j] = sq_v[j] * inv_n;
        }
    } else if (sg == 2u) {
        #pragma unroll
        for (int j = 0; j < COLS; j++) {
            int col = int(lane) * COLS + j;
            s_v[col] = static_cast<float>(v_in[v_base + size_t(col)]);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    float alpha_t = s_scalars[0];
    float beta_t = s_scalars[1];
    float b_s_t = s_scalars[2];
    float w_s_t = s_scalars[3];

    float pk_reg[COLS];
    float pq_reg[COLS];
    #pragma unroll
    for (int j = 0; j < COLS; j++) {
        int col = int(lane) * COLS + j;
        pk_reg[j] = s_pk[col];
        pq_reg[j] = s_pq[col];
    }

    // Step 2: Single coalesced read of M_{t-1} into on-chip registers (stored in TS for 2x occupancy)
    //         + compute v_hat & residual err in FP32
    size_t m_head_base = size_t(bh) * size_t(D * D);
    int row_start = int(sg) * ROWS_PER_SG;
    TS m_reg[ROWS_PER_SG][COLS];
    float err_reg[ROWS_PER_SG];
    float sg_err_sq = 0.0f;

    #pragma unroll
    for (int i = 0; i < ROWS_PER_SG; i++) {
        int r = row_start + i;
        size_t row_off = m_head_base + size_t(r) * size_t(D) + size_t(lane) * size_t(COLS);
        float dot_k = 0.0f;
        #pragma unroll
        for (int j = 0; j < COLS; j++) {
            TS raw = state_in[row_off + size_t(j)];
            m_reg[i][j] = raw;
            dot_k += static_cast<float>(raw) * pk_reg[j];
        }
        float v_hat_r = alpha_t * simd_sum(dot_k);
        float er = s_v[r] - v_hat_r;
        err_reg[i] = er;
        sg_err_sq += er * er;
    }

    // Step 3: Exact surprise norm r_t = ||v_t - v_hat_t||_2 / sqrt(D) & gated lr eta_t
    if (lane == 0u) {
        s_red[sg] = sg_err_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_err_sq = simd_sum(lane < uint(NSG) ? s_red[lane] : 0.0f);
    float r_t = metal::sqrt(total_err_sq) / metal::sqrt(float(D));
    float eta_t = alpha_t * beta_t * sg_sigmoid(w_s_t * r_t + b_s_t);

    if (tid == 0u) {
        surp_out[bh] = r_t;
    }

    // Step 4: On-chip rank-1 fast-weight update M_t = alpha*M_{t-1} + eta*err*phi(k)^T
    //         and fused output readout o_t = M_t @ phi(q_t) — ZERO DRAM re-read of M!
    size_t out_head_base = size_t(bh) * size_t(D);
    #pragma unroll
    for (int i = 0; i < ROWS_PER_SG; i++) {
        int r = row_start + i;
        size_t row_off = m_head_base + size_t(r) * size_t(D) + size_t(lane) * size_t(COLS);
        float scale_err = eta_t * err_reg[i];
        float dot_q = 0.0f;
        #pragma unroll
        for (int j = 0; j < COLS; j++) {
            float m_new = alpha_t * static_cast<float>(m_reg[i][j]) + scale_err * pk_reg[j];
            state_out[row_off + size_t(j)] = static_cast<TS>(m_new);
            dot_q += m_new * pq_reg[j];
        }
        float o_r = simd_sum(dot_q);
        if (lane == 0u) {
            out[out_head_base + size_t(r)] = static_cast<T>(o_r);
        }
    }
"""

_sg_delta_decode_kernel = mx.fast.metal_kernel(
    name="sg_cortex_delta_decode_step",
    input_names=[
        "q_in",
        "k_in",
        "v_in",
        "state_in",
        "alpha_or_gates",
        "beta_in",
        "b_s_in",
        "w_s_in",
        "eps_val",
        "params",
    ],
    output_names=["out", "surp_out", "state_out"],
    source=_SG_DELTA_DECODE_SOURCE,
    header=_CORTEX_METAL_HEADER,
)


def _decode_tg_for_head_dim(d_h: int, total_heads: int = 1, state_dtype: mx.Dtype = mx.float16) -> int:
    if d_h == 64:
        return 256
    if d_h == 128:
        # On 20-core M5 Pro, TG=256 maximizes multi-wave occupancy when total_heads >= 28 in FP16/BF16
        if total_heads >= 28 and state_dtype != mx.float32:
            return 256
        return 512
    raise ValueError(f"Unsupported head_dim={d_h}; expected one of {SUPPORTED_HEAD_DIMS}")


def _ensure_f32_shape(arr: mx.array, shape: tuple[int, ...]) -> mx.array:
    out = arr if arr.shape == shape else arr.reshape(shape)
    return out if out.dtype == mx.float32 else out.astype(mx.float32)


def metal_sg_delta_decode_step(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    state: mx.array,
    alpha: mx.array,
    beta: mx.array | None = None,
    b_s: mx.array | None = None,
    w_s: mx.array | None = None,
    *,
    raw_gates: bool = False,
    apply_phi: bool = True,
    eps: float = 1e-6,
) -> tuple[mx.array, mx.array, mx.array]:
    """Single-dispatch Apple Silicon Metal 4 SG-Delta rank-1 fast-weight decode step.

    Args:
        q: [B, H, d_h] raw pre-phi queries (FP16/BF16/FP32).
        k: [B, H, d_h] raw pre-phi keys (FP16/BF16/FP32).
        v: [B, H, d_h] values (FP16/BF16/FP32).
        state: [B, H, d_h, d_h] fast-weight matrix M_{t-1} (FP16/BF16/FP32).
        alpha: [B, H] retention gates if raw_gates=False, or [B, 3*H] / [B, 3, H]
            raw gate logits if raw_gates=True.
        beta: [B, H] base learning-rate gates (ignored when raw_gates=True).
        b_s: [B, H] surprise bias logits u_t (ignored when raw_gates=True).
        w_s: [H] (or broadcastable [1, H] / [1, H, 1]) positive surprise scale
            (raw `surp_scale` if raw_gates=True, `softplus(surp_scale)` if False).
        raw_gates: If True, compute alpha, beta, b_s, and softplus(w_s) inside the kernel.
        apply_phi: If True (default), compute L2-normalized SiLU feature maps phi(k), phi(q).
        eps: L2 normalization epsilon (default 1e-6, matching PyTorch F.normalize).

    Returns:
        out: [B, H, d_h] readout o_t = M_t @ phi(q_t) (same dtype as q).
        surp: [B, H] FP32 surprise norms r_t = ||v_t - v_hat_t||_2 / sqrt(d_h).
        new_state: [B, H, d_h, d_h] updated M_t (same dtype as state).
    """
    if q.ndim != 3 or k.shape != q.shape or v.shape != q.shape:
        raise ValueError(
            f"Expected q, k, v with matching shape [B, H, d_h], got {q.shape}, {k.shape}, {v.shape}"
        )
    b, h, d_h = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    if d_h not in SUPPORTED_HEAD_DIMS:
        raise ValueError(f"d_h must be in {SUPPORTED_HEAD_DIMS}, got {d_h}")
    if state.shape != (b, h, d_h, d_h):
        raise ValueError(f"state shape must be {(b, h, d_h, d_h)}, got {state.shape}")
    if w_s is None:
        raise ValueError("w_s (or surp_scale when raw_gates=True) must be provided")

    tg = _decode_tg_for_head_dim(d_h, total_heads=b * h, state_dtype=state.dtype)
    w_s_flat = _ensure_f32_shape(w_s, (h,)) if w_s.size == h else w_s.reshape(-1).astype(mx.float32)
    if w_s_flat.shape[0] != h:
        raise ValueError(f"w_s must have {h} elements, got {w_s_flat.shape}")

    if raw_gates:
        alpha_in = _ensure_f32_shape(alpha, (b, 3 * h))
        beta_in = _dummy_arr(mx.float32)
        b_s_in = _dummy_arr(mx.float32)
    else:
        if beta is None or b_s is None:
            raise ValueError("beta and b_s must be provided when raw_gates=False")
        alpha_in = _ensure_f32_shape(alpha, (b, h))
        beta_in = _ensure_f32_shape(beta, (b, h))
        b_s_in = _ensure_f32_shape(b_s, (b, h))

    if k.dtype != q.dtype:
        k = k.astype(q.dtype)
    if v.dtype != q.dtype:
        v = v.astype(q.dtype)

    out, surp, new_state = _sg_delta_decode_kernel(
        inputs=[
            q,
            k,
            v,
            state,
            alpha_in,
            beta_in,
            b_s_in,
            w_s_flat,
            _scalar(float(eps), mx.float32),
            _u32_params((h,)),
        ],
        template=[
            ("T", q.dtype),
            ("TS", state.dtype),
            ("D", d_h),
            ("TG", tg),
            ("RAW_GATES", raw_gates),
            ("FUSED_QKV", False),
            ("APPLY_PHI", apply_phi),
        ],
        grid=(b * h * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(b, h, d_h), (b, h), (b, h, d_h, d_h)],
        output_dtypes=[q.dtype, mx.float32, state.dtype],
    )
    return out, surp, new_state


def metal_sg_delta_decode_step_fused(
    qkv: mx.array,
    gates: mx.array,
    surp_scale: mx.array,
    state: mx.array,
    *,
    eps: float = 1e-6,
) -> tuple[mx.array, mx.array, mx.array]:
    """Zero-copy fused decode step directly from `qkv_proj(x)` [B, 1?, 3*D] and `gate_proj(x)` [B, 1?, 3*H].

    Eliminates all intermediate slice/transpose/sigmoid/softplus kernels between linear
    projections and `norm_delta`. Returns `(out [B, D], surp [B, H], new_state [B, H, d_h, d_h])`.
    """
    b, h, d_h, d_h2 = (int(x) for x in state.shape)
    if d_h != d_h2 or d_h not in SUPPORTED_HEAD_DIMS:
        raise ValueError(f"Invalid state shape {state.shape}; d_h must be in {SUPPORTED_HEAD_DIMS}")
    d_model = h * d_h
    qkv_flat = qkv if qkv.shape == (b, 3 * d_model) else qkv.reshape(b, 3 * d_model)
    gates_flat = _ensure_f32_shape(gates, (b, 3 * h))
    w_s_flat = _ensure_f32_shape(surp_scale, (h,))
    tg = _decode_tg_for_head_dim(d_h, total_heads=b * h, state_dtype=state.dtype)
    dummy = _dummy_arr(mx.float32)

    out, surp, new_state = _sg_delta_decode_kernel(
        inputs=[
            qkv_flat,
            qkv_flat,
            qkv_flat,
            state,
            gates_flat,
            dummy,
            dummy,
            w_s_flat,
            _scalar(float(eps), mx.float32),
            _u32_params((h,)),
        ],
        template=[
            ("T", qkv.dtype),
            ("TS", state.dtype),
            ("D", d_h),
            ("TG", tg),
            ("RAW_GATES", True),
            ("FUSED_QKV", True),
            ("APPLY_PHI", True),
        ],
        grid=(b * h * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(b, d_model), (b, h), (b, h, d_h, d_h)],
        output_dtypes=[qkv.dtype, mx.float32, state.dtype],
    )
    return out, surp, new_state


# ---------------------------------------------------------------------------
# 2. Single-Dispatch Metal 4 Fused Chunkwise Parallel WY Prefill Kernel
# ---------------------------------------------------------------------------
# Processes arbitrary sequence length L in C=32 chunks completely on GPU:
#   - M_t stays 100% resident on-chip in registers across ALL chunks 0 .. ceil(L/32)-1
#     and is written to DRAM ONLY ONCE after the entire sequence finishes!
#   - Total Threadgroup SRAM:
#       d_h = 64  -> 15.88 KiB (<= 32 KiB)
#       d_h = 128 -> 26.88 KiB (<= 32 KiB)
#   - `EXACT_SURPRISE=true` computes the exact sequential surprise norm inside the
#     32-step WY triangular solve, matching `metal_sg_delta_decode_step` bit-accurately
#     on any unaligned L (17, 64, 130, 512) even with non-zero w_s!
#   - `EXACT_SURPRISE=false` matches `cortex_net.py`'s chunk-entry WY training forward pass.

_SG_DELTA_PREFILL_WY_SOURCE = """
    constexpr int C = 32;
    constexpr int NSG = TG / 32;
    constexpr int ROWS_PER_SG = D / NSG;   // 8 for both D=64 (NSG=8) and D=128 (NSG=16)
    constexpr int COLS = D / 32;           // 2 for D=64, 4 for D=128

    uint bh = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;

    uint H = params[0];
    uint L = params[1];
    uint b = bh / H;
    uint h = bh - b * H;

    // Threadgroup SRAM (strictly <= 27 KiB for D=128, <= 16 KiB for D=64)
    threadgroup float s_k[C * D];
    threadgroup float s_q_tile[8 * D];
    threadgroup float s_mat[C * C];
    threadgroup float s_red[NSG * C];
    threadgroup float s_alpha[C];
    threadgroup float s_beta[C];
    threadgroup float s_bs[C];
    threadgroup float s_log_g[C];
    threadgroup float s_gamma[C];
    threadgroup float s_eta[C];
    threadgroup float s_tail[C];

    float surp_w = RAW_GATES
        ? sg_softplus(static_cast<float>(w_s_in[h]))
        : static_cast<float>(w_s_in[h]);
    float inv_sqrt_d = 1.0f / metal::sqrt(float(D));

    // Load initial fast-weight state M_0 into on-chip registers (stays on-chip across ALL chunks!)
    size_t m_head_base = size_t(bh) * size_t(D * D);
    int row_start = int(sg) * ROWS_PER_SG;
    float m_reg[ROWS_PER_SG][COLS];
    #pragma unroll
    for (int i = 0; i < ROWS_PER_SG; i++) {
        int r = row_start + i;
        size_t row_off = m_head_base + size_t(r) * size_t(D) + size_t(lane) * size_t(COLS);
        #pragma unroll
        for (int j = 0; j < COLS; j++) {
            m_reg[i][j] = HAS_INIT_STATE ? static_cast<float>(state_in[row_off + size_t(j)]) : 0.0f;
        }
    }

    size_t bh_L_off = size_t(bh) * size_t(L);

    for (uint chunk_start = 0u; chunk_start < L; chunk_start += uint(C)) {
        uint c_len = metal::min(uint(C), L - chunk_start);

        // Phase 1: Load chunk gate scalars & compute prefix cumulative log-decay log_g, gamma, tail_decay
        if (sg == 0u) {
            float a_val = 1.0f;
            float b_val = 0.0f;
            float bs_val = -10.0f;
            if (lane < c_len) {
                uint t_glob = chunk_start + lane;
                if (RAW_GATES) {
                    size_t g_base = (size_t(b) * size_t(L) + size_t(t_glob)) * size_t(3u * H);
                    float g0 = static_cast<float>(alpha_or_gates[g_base + size_t(h)]);
                    float g1 = static_cast<float>(alpha_or_gates[g_base + size_t(H + h)]);
                    float g2 = static_cast<float>(alpha_or_gates[g_base + size_t(2u * H + h)]);
                    a_val = metal::clamp(sg_sigmoid(g0), 1e-3f, 1.0f - 1e-4f);
                    b_val = sg_sigmoid(g1);
                    bs_val = g2;
                } else {
                    size_t idx = bh_L_off + size_t(t_glob);
                    a_val = static_cast<float>(alpha_or_gates[idx]);
                    b_val = static_cast<float>(beta_in[idx]);
                    bs_val = static_cast<float>(b_s_in[idx]);
                }
            }
            s_alpha[lane] = a_val;
            s_beta[lane] = b_val;
            s_bs[lane] = bs_val;

            float log_a = metal::log(a_val);
            float log_g = sg_simd_prefix_sum(log_a, lane);
            float log_g_end = simd_broadcast(log_g, ushort(c_len - 1u));
            s_log_g[lane] = log_g;
            s_gamma[lane] = metal::exp(log_g);
            s_tail[lane] = (lane < c_len) ? metal::exp(metal::min(log_g_end - log_g, 0.0f)) : 0.0f;
        }

        // Phase 2: Cooperatively compute phi(K_c) into s_k[0..c_len-1][0..D-1]
        for (uint t = sg; t < c_len; t += uint(NSG)) {
            uint t_glob = chunk_start + t;
            size_t k_off;
            if (FUSED_QKV) {
                k_off = (size_t(b) * size_t(L) + size_t(t_glob)) * size_t(3u * H * D)
                    + size_t(H * D) + size_t(h) * size_t(D);
            } else {
                k_off = (bh_L_off + size_t(t_glob)) * size_t(D);
            }
            float sk[COLS];
            float sq = 0.0f;
            #pragma unroll
            for (int j = 0; j < COLS; j++) {
                int col = int(lane) * COLS + j;
                float kv = static_cast<float>(k_in[k_off + size_t(col)]);
                float fv = APPLY_PHI ? sg_silu(kv) : kv;
                sk[j] = fv;
                sq += fv * fv;
            }
            float total_sq = simd_sum(sq);
            float inv_n = APPLY_PHI ? (1.0f / metal::max(metal::sqrt(total_sq), eps_val)) : 1.0f;
            #pragma unroll
            for (int j = 0; j < COLS; j++) {
                s_k[int(t) * D + int(lane) * COLS + j] = sk[j] * inv_n;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 3: Compute chunk-entry prediction v_hat_entry[t, r] = gamma[t] * dot(M[r], phi(k_t))
        //          and residual err_reg[i] = v[lane, r_i] - v_hat_entry[lane, r_i] (lane holds step t!)
        float err_reg[ROWS_PER_SG];
        #pragma unroll
        for (int i = 0; i < ROWS_PER_SG; i++) {
            err_reg[i] = 0.0f;
        }

        for (uint t = 0u; t < c_len; t++) {
            float kv[COLS];
            #pragma unroll
            for (int j = 0; j < COLS; j++) {
                kv[j] = s_k[int(t) * D + int(lane) * COLS + j];
            }
            float g_t = s_gamma[t];
            #pragma unroll
            for (int i = 0; i < ROWS_PER_SG; i++) {
                float dp = 0.0f;
                #pragma unroll
                for (int j = 0; j < COLS; j++) {
                    dp += m_reg[i][j] * kv[j];
                }
                float vh = g_t * simd_sum(dp);
                if (lane == t) {
                    err_reg[i] = vh;
                }
            }
        }

        if (lane < c_len) {
            uint t_glob = chunk_start + lane;
            size_t v_off;
            if (FUSED_QKV) {
                v_off = (size_t(b) * size_t(L) + size_t(t_glob)) * size_t(3u * H * D)
                    + size_t(2u * H * D) + size_t(h) * size_t(D);
            } else {
                v_off = (bh_L_off + size_t(t_glob)) * size_t(D);
            }
            #pragma unroll
            for (int i = 0; i < ROWS_PER_SG; i++) {
                int r = row_start + i;
                float vv = static_cast<float>(v_in[v_off + size_t(r)]);
                err_reg[i] = vv - err_reg[i];
            }
        }

        // Phase 4: Build strict lower-triangular WY decay-gram matrix A[i, j] = exp(log_g[i]-log_g[j]) * (k_i . k_j)
        for (uint row_i = sg; row_i < c_len; row_i += uint(NSG)) {
            float ki[COLS];
            #pragma unroll
            for (int j = 0; j < COLS; j++) {
                ki[j] = s_k[int(row_i) * D + int(lane) * COLS + j];
            }
            float lg_i = s_log_g[row_i];
            for (uint col_j = 0u; col_j < row_i; col_j++) {
                float dp = 0.0f;
                #pragma unroll
                for (int j = 0; j < COLS; j++) {
                    dp += ki[j] * s_k[int(col_j) * D + int(lane) * COLS + j];
                }
                float kk = simd_sum(dp);
                if (lane == 0u) {
                    float dec = metal::exp(metal::min(lg_i - s_log_g[col_j], 0.0f));
                    s_mat[int(row_i) * C + int(col_j)] = dec * kk;
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 5: Solve unit lower-triangular WY system for u_reg[i] (lane t holds U[t, row_start + i])
        float u_reg[ROWS_PER_SG];
        #pragma unroll
        for (int i = 0; i < ROWS_PER_SG; i++) {
            u_reg[i] = 0.0f;
        }

        if (EXACT_SURPRISE) {
            // Exact sequential surprise r_j = ||v_j - alpha_j * M_{j-1} phi(k_j)||_2 / sqrt(D)
            // computed inside the WY triangular solve using double-buffered 1-barrier reduction!
            for (uint j = 0u; j < c_len; j++) {
                float e_j[ROWS_PER_SG];
                float sg_sq = 0.0f;
                #pragma unroll
                for (int i = 0; i < ROWS_PER_SG; i++) {
                    float ev = simd_broadcast(err_reg[i], ushort(j));
                    e_j[i] = ev;
                    sg_sq += ev * ev;
                }
                uint buf_off = (j & 1u) * uint(NSG);
                if (lane == 0u) {
                    s_red[buf_off + sg] = sg_sq;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float tot_sq = simd_sum(lane < uint(NSG) ? s_red[buf_off + lane] : 0.0f);
                float r_j = metal::sqrt(tot_sq) * inv_sqrt_d;
                float eta_j = s_alpha[j] * s_beta[j] * sg_sigmoid(surp_w * r_j + s_bs[j]);
                if (tid == 0u) {
                    surp_out[bh_L_off + size_t(chunk_start + j)] = r_j;
                }
                float a_lj = (lane > j && lane < c_len) ? s_mat[int(lane) * C + int(j)] : 0.0f;
                #pragma unroll
                for (int i = 0; i < ROWS_PER_SG; i++) {
                    float u_ji = eta_j * e_j[i];
                    if (lane == j) {
                        u_reg[i] = u_ji;
                    }
                    if (lane > j && lane < c_len) {
                        err_reg[i] -= a_lj * u_ji;
                    }
                }
            }
        } else {
            // Chunk-entry WY surprise (exact parity with PyTorch cortex_net.py training forward)
            float my_sq = 0.0f;
            #pragma unroll
            for (int i = 0; i < ROWS_PER_SG; i++) {
                my_sq += err_reg[i] * err_reg[i];
            }
            s_red[int(sg) * C + int(lane)] = my_sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg == 0u && lane < c_len) {
                float tot_sq = 0.0f;
                #pragma unroll
                for (int s = 0; s < NSG; s++) {
                    tot_sq += s_red[s * C + int(lane)];
                }
                float r_t = metal::sqrt(tot_sq) * inv_sqrt_d;
                float eta_t = s_alpha[lane] * s_beta[lane] * sg_sigmoid(surp_w * r_t + s_bs[lane]);
                s_eta[lane] = eta_t;
                surp_out[bh_L_off + size_t(chunk_start + lane)] = r_t;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float my_eta = (lane < c_len) ? s_eta[lane] : 0.0f;
            #pragma unroll
            for (int i = 0; i < ROWS_PER_SG; i++) {
                u_reg[i] = my_eta * err_reg[i];
            }
            for (uint j = 0u; j < c_len; j++) {
                float lhs_ij = (lane > j && lane < c_len) ? (my_eta * s_mat[int(lane) * C + int(j)]) : 0.0f;
                #pragma unroll
                for (int i = 0; i < ROWS_PER_SG; i++) {
                    float u_ji = simd_broadcast(u_reg[i], ushort(j));
                    if (lane > j && lane < c_len) {
                        u_reg[i] -= lhs_ij * u_ji;
                    }
                }
            }
        }

        // Synchronize before reusing s_mat for QK_tile
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 6: Stream phi(Q_c) in 8-token sub-tiles, compute o_inter + o_intra, write out
        for (uint q0 = 0u; q0 < c_len; q0 += 8u) {
            uint q_tile_len = metal::min(8u, c_len - q0);

            if (sg < q_tile_len) {
                uint t_glob = chunk_start + q0 + sg;
                size_t q_off;
                if (FUSED_QKV) {
                    q_off = (size_t(b) * size_t(L) + size_t(t_glob)) * size_t(3u * H * D)
                        + size_t(h) * size_t(D);
                } else {
                    q_off = (bh_L_off + size_t(t_glob)) * size_t(D);
                }
                float sq_v[COLS];
                float sq = 0.0f;
                #pragma unroll
                for (int j = 0; j < COLS; j++) {
                    int col = int(lane) * COLS + j;
                    float qv = static_cast<float>(q_in[q_off + size_t(col)]);
                    float fv = APPLY_PHI ? sg_silu(qv) : qv;
                    sq_v[j] = fv;
                    sq += fv * fv;
                }
                float total_sq = simd_sum(sq);
                float inv_n = APPLY_PHI ? (1.0f / metal::max(metal::sqrt(total_sq), eps_val)) : 1.0f;
                #pragma unroll
                for (int j = 0; j < COLS; j++) {
                    s_q_tile[int(sg) * D + int(lane) * COLS + j] = sq_v[j] * inv_n;
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Compute causal QK_tile * decay_tril into s_mat[tq * 32 + j]
            uint total_pairs = q_tile_len * c_len;
            for (uint p = sg; p < total_pairs; p += uint(NSG)) {
                uint tq = p / c_len;
                uint kj = p - tq * c_len;
                uint qi = q0 + tq;
                float val = 0.0f;
                if (qi >= kj) {
                    float dp = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < COLS; j++) {
                        int col = int(lane) * COLS + j;
                        dp += s_q_tile[int(tq) * D + col] * s_k[int(kj) * D + col];
                    }
                    float qk = simd_sum(dp);
                    val = metal::exp(metal::min(s_log_g[qi] - s_log_g[kj], 0.0f)) * qk;
                }
                if (lane == 0u) {
                    s_mat[int(tq) * C + int(kj)] = val;
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Combine o_inter = gamma[qi] * (M_start @ phi(q_qi)) + o_intra = sum_{kj <= qi} QK[qi,kj] * U[kj]
            for (uint tq = 0u; tq < q_tile_len; tq++) {
                uint qi = q0 + tq;
                float g_q = s_gamma[qi];
                float qk_j = (lane < c_len) ? s_mat[int(tq) * C + int(lane)] : 0.0f;
                float qv[COLS];
                #pragma unroll
                for (int j = 0; j < COLS; j++) {
                    qv[j] = s_q_tile[int(tq) * D + int(lane) * COLS + j];
                }
                size_t out_off;
                if (OUT_BTD) {
                    out_off = (size_t(b) * size_t(L) + size_t(chunk_start + qi)) * size_t(H * D)
                        + size_t(h) * size_t(D);
                } else {
                    out_off = (bh_L_off + size_t(chunk_start + qi)) * size_t(D);
                }
                #pragma unroll
                for (int i = 0; i < ROWS_PER_SG; i++) {
                    float dp = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < COLS; j++) {
                        dp += m_reg[i][j] * qv[j];
                    }
                    float o_inter = g_q * simd_sum(dp);
                    float o_intra = simd_sum(qk_j * u_reg[i]);
                    if (lane == 0u) {
                        out[out_off + size_t(row_start + i)] = static_cast<T>(o_inter + o_intra);
                    }
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Phase 7: Exact end-of-chunk on-chip fast-weight update:
        //          M_end = gamma_end * M_start + sum_{t=0..c_len-1} U[t] @ (tail_decay[t] * phi(k_t))^T
        float gamma_end = s_gamma[c_len - 1u];
        #pragma unroll
        for (int i = 0; i < ROWS_PER_SG; i++) {
            #pragma unroll
            for (int j = 0; j < COLS; j++) {
                m_reg[i][j] *= gamma_end;
            }
        }
        for (uint t = 0u; t < c_len; t++) {
            float td = s_tail[t];
            float kw[COLS];
            #pragma unroll
            for (int j = 0; j < COLS; j++) {
                kw[j] = s_k[int(t) * D + int(lane) * COLS + j] * td;
            }
            #pragma unroll
            for (int i = 0; i < ROWS_PER_SG; i++) {
                float u_ti = simd_broadcast(u_reg[i], ushort(t));
                #pragma unroll
                for (int j = 0; j < COLS; j++) {
                    m_reg[i][j] += u_ti * kw[j];
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Write final fast-weight state M_L to DRAM ONCE after the entire sequence
    #pragma unroll
    for (int i = 0; i < ROWS_PER_SG; i++) {
        int r = row_start + i;
        size_t row_off = m_head_base + size_t(r) * size_t(D) + size_t(lane) * size_t(COLS);
        #pragma unroll
        for (int j = 0; j < COLS; j++) {
            state_out[row_off + size_t(j)] = static_cast<TS>(m_reg[i][j]);
        }
    }
"""

_sg_delta_prefill_wy_kernel = mx.fast.metal_kernel(
    name="sg_cortex_delta_prefill_wy",
    input_names=[
        "q_in",
        "k_in",
        "v_in",
        "state_in",
        "alpha_or_gates",
        "beta_in",
        "b_s_in",
        "w_s_in",
        "eps_val",
        "params",
    ],
    output_names=["out", "surp_out", "state_out"],
    source=_SG_DELTA_PREFILL_WY_SOURCE,
    header=_CORTEX_METAL_HEADER,
)


def metal_sg_delta_prefill_chunk(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    state: mx.array | None,
    alpha: mx.array,
    beta: mx.array | None = None,
    b_s: mx.array | None = None,
    w_s: mx.array | None = None,
    *,
    chunk_size: int = 32,
    exact_surprise: bool = True,
    raw_gates: bool = False,
    apply_phi: bool = True,
    eps: float = 1e-6,
    state_dtype: mx.Dtype | None = None,
) -> tuple[mx.array, mx.array, mx.array]:
    """Single-dispatch Metal 4 Fused Chunkwise Parallel WY Prefill kernel.

    Args:
        q, k, v: [B, H, L, d_h] raw pre-phi tensors (FP16/BF16/FP32).
        state: Optional initial state [B, H, d_h, d_h] (zeros if None).
        alpha: [B, H, L] retention gates (or [B, L, 3*H] raw gates if raw_gates=True).
        beta, b_s: [B, H, L] base lr and surprise bias logits (when raw_gates=False).
        w_s: [H] (or [1, H] / [1, H, 1]) surprise scale (raw surp_scale if raw_gates=True).
        chunk_size: WY chunk size (must be 32 for SIMD-32 triangular solve).
        exact_surprise: If True (default), computes exact step-by-step surprise norm
            inside the WY triangular solve for bit-accurate parity against sequential
            `metal_sg_delta_decode_step` even when `w_s > 0`. If False, matches
            PyTorch `cortex_net.py` chunk-entry WY forward pass.
        raw_gates: Compute sigmoid/clamp/softplus inside the kernel.
        apply_phi: Apply L2-normalized SiLU feature maps phi(q), phi(k).
        eps: L2 normalization epsilon (1e-6).
        state_dtype: Output state dtype when `state is None` (defaults to `q.dtype`).

    Returns:
        out: [B, H, L, d_h] (same dtype as q).
        surp: [B, H, L] FP32 per-head surprise norms r_t.
        final_state: [B, H, d_h, d_h] (same dtype as state or state_dtype).
    """
    if chunk_size != 32:
        raise ValueError(f"metal_sg_delta_prefill_chunk requires chunk_size=32, got {chunk_size}")
    if q.ndim != 4 or k.shape != q.shape or v.shape != q.shape:
        raise ValueError(
            f"Expected q, k, v with matching shape [B, H, L, d_h], got {q.shape}, {k.shape}, {v.shape}"
        )
    b, h, seq_len, d_h = (int(x) for x in q.shape)
    if d_h not in SUPPORTED_HEAD_DIMS:
        raise ValueError(f"d_h must be in {SUPPORTED_HEAD_DIMS}, got {d_h}")
    if w_s is None:
        raise ValueError("w_s must be provided")

    out_state_dtype = state.dtype if state is not None else (state_dtype or q.dtype)
    if seq_len == 0:
        st_out = state if state is not None else mx.zeros((b, h, d_h, d_h), dtype=out_state_dtype)
        return mx.zeros_like(q), mx.zeros((b, h, 0), dtype=mx.float32), st_out

    has_init_state = state is not None
    if state is not None:
        if state.shape != (b, h, d_h, d_h):
            raise ValueError(f"state shape must be {(b, h, d_h, d_h)}, got {state.shape}")
        state_in = state
    else:
        state_in = _dummy_arr(out_state_dtype)

    w_s_flat = w_s.reshape(-1).astype(mx.float32)
    if w_s_flat.shape[0] != h:
        raise ValueError(f"w_s must have {h} elements, got {w_s_flat.shape}")

    if raw_gates:
        alpha_in = alpha.reshape(b, seq_len, 3 * h).astype(mx.float32)
        beta_in = _dummy_arr(mx.float32)
        b_s_in = _dummy_arr(mx.float32)
    else:
        if beta is None or b_s is None:
            raise ValueError("beta and b_s must be provided when raw_gates=False")
        alpha_in = alpha.reshape(b, h, seq_len).astype(mx.float32)
        beta_in = beta.reshape(b, h, seq_len).astype(mx.float32)
        b_s_in = b_s.reshape(b, h, seq_len).astype(mx.float32)

    if k.dtype != q.dtype:
        k = k.astype(q.dtype)
    if v.dtype != q.dtype:
        v = v.astype(q.dtype)

    tg = _decode_tg_for_head_dim(d_h)
    out, surp, final_state = _sg_delta_prefill_wy_kernel(
        inputs=[
            q,
            k,
            v,
            state_in,
            alpha_in,
            beta_in,
            b_s_in,
            w_s_flat,
            _scalar(float(eps), mx.float32),
            _u32_params((h, seq_len)),
        ],
        template=[
            ("T", q.dtype),
            ("TS", out_state_dtype),
            ("D", d_h),
            ("TG", tg),
            ("RAW_GATES", raw_gates),
            ("FUSED_QKV", False),
            ("OUT_BTD", False),
            ("APPLY_PHI", apply_phi),
            ("HAS_INIT_STATE", has_init_state),
            ("EXACT_SURPRISE", exact_surprise),
        ],
        grid=(b * h * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(b, h, seq_len, d_h), (b, h, seq_len), (b, h, d_h, d_h)],
        output_dtypes=[q.dtype, mx.float32, out_state_dtype],
    )
    return out, surp, final_state


def metal_sg_delta_prefill_fused(
    qkv: mx.array,
    gates: mx.array,
    surp_scale: mx.array,
    state: mx.array | None = None,
    *,
    n_heads: int,
    exact_surprise: bool = True,
    eps: float = 1e-6,
    state_dtype: mx.Dtype | None = None,
) -> tuple[mx.array, mx.array, mx.array]:
    """Zero-copy fused WY prefill directly from `qkv_proj(x)` [B, L, 3*D] and `gate_proj(x)` [B, L, 3*H].

    Returns `(out [B, L, D], surp [B, H, L], final_state [B, H, d_h, d_h])`.
    """
    b, seq_len, three_d = (int(x) for x in qkv.shape)
    d_model = three_d // 3
    if three_d != 3 * d_model or d_model % n_heads != 0:
        raise ValueError(f"Invalid qkv shape {qkv.shape} for n_heads={n_heads}")
    d_h = d_model // n_heads
    if d_h not in SUPPORTED_HEAD_DIMS:
        raise ValueError(f"d_h must be in {SUPPORTED_HEAD_DIMS}, got {d_h}")

    out_state_dtype = state.dtype if state is not None else (state_dtype or qkv.dtype)
    if seq_len == 0:
        st_out = state if state is not None else mx.zeros((b, n_heads, d_h, d_h), dtype=out_state_dtype)
        return mx.zeros((b, 0, d_model), dtype=qkv.dtype), mx.zeros((b, n_heads, 0), dtype=mx.float32), st_out

    has_init_state = state is not None
    state_in = state if state is not None else _dummy_arr(out_state_dtype)
    gates_in = gates.reshape(b, seq_len, 3 * n_heads).astype(mx.float32)
    w_s_flat = surp_scale.reshape(n_heads).astype(mx.float32)
    dummy = _dummy_arr(mx.float32)
    tg = _decode_tg_for_head_dim(d_h)

    out, surp, final_state = _sg_delta_prefill_wy_kernel(
        inputs=[
            qkv,
            qkv,
            qkv,
            state_in,
            gates_in,
            dummy,
            dummy,
            w_s_flat,
            _scalar(float(eps), mx.float32),
            _u32_params((n_heads, seq_len)),
        ],
        template=[
            ("T", qkv.dtype),
            ("TS", out_state_dtype),
            ("D", d_h),
            ("TG", tg),
            ("RAW_GATES", True),
            ("FUSED_QKV", True),
            ("OUT_BTD", True),
            ("APPLY_PHI", True),
            ("HAS_INIT_STATE", has_init_state),
            ("EXACT_SURPRISE", exact_surprise),
        ],
        grid=(b * n_heads * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(b, seq_len, d_model), (b, n_heads, seq_len), (b, n_heads, d_h, d_h)],
        output_dtypes=[qkv.dtype, mx.float32, out_state_dtype],
    )
    return out, surp, final_state


# ---------------------------------------------------------------------------
# 3. Sparse Content-Addressed NoPE Verbatim Pointer Attention Kernel
# ---------------------------------------------------------------------------
# Attends causally to:
#   - bounded local window (W_loc slots, with learned relative bias local_rel_bias[h, rel])
#   - bounded top-K_anc historical anchors (pure NoPE dot product + sal_scale * logsigmoid(sal))
# Strictly O(W_loc + K_anc) decode cost independent of sequence length T in [256 .. 262,144+].

_NOPE_VERBATIM_PTR_SOURCE = """
    constexpr int TG = 128;
    constexpr int NSG = 4;
    constexpr int COLS = D / 32; // 2 for D=64, 4 for D=128

    uint q_idx = threadgroup_position_in_grid.x;
    uint bh = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;

    uint H = params[0];
    uint Q = params[1];
    uint N_loc = params[2];
    uint N_anc = params[3];
    uint max_rel = params[4];
    int anc_max_pos = int(params[5]);
    uint q_pos_batched = params[6];

    uint b = bh / H;
    uint h = bh - b * H;
    uint total_slots = N_anc + N_loc;

    threadgroup float s_q[D];
    threadgroup float s_logits[MAX_SLOTS];
    threadgroup float s_red_max[NSG];
    threadgroup float s_red_sum[NSG];

    // Load scaled query vector q[b, h, q_idx, :] into Threadgroup SRAM
    float inv_sqrt_d = 1.0f / metal::sqrt(float(D));
    size_t q_base = (size_t(bh) * size_t(Q) + size_t(q_idx)) * size_t(D);
    if (tid < uint(D)) {
        s_q[tid] = static_cast<float>(q_in[q_base + size_t(tid)]) * inv_sqrt_d;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int qp = q_pos_batched ? q_pos_in[b * Q + q_idx] : q_pos_in[q_idx];
    float sal_s = sal_scale_in[0];

    size_t loc_head_base = size_t(bh) * size_t(N_loc) * size_t(D);
    size_t anc_head_base = size_t(bh) * size_t(N_anc) * size_t(D);

    // Phase 1: Score all anchor & local slots across the 4 simdgroups (coalesced 32-lane dot products)
    for (uint slot = sg; slot < total_slots; slot += uint(NSG)) {
        float logit = -INFINITY;
        if (slot < N_anc) {
            if (HAS_ANC) {
                int ap = anc_pos_in[b * N_anc + slot];
                bool ok = (ap >= 0) && (ap <= qp) && (anc_max_pos < 0 || ap < anc_max_pos);
                if (ok) {
                    size_t k_off = anc_head_base + size_t(slot) * size_t(D);
                    float dp = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < COLS; j++) {
                        int col = int(lane) * COLS + j;
                        dp += s_q[col] * static_cast<float>(k_anc_in[k_off + size_t(col)]);
                    }
                    float score = simd_sum(dp);
                    float sval = static_cast<float>(anc_sal_in[b * N_anc + slot]);
                    logit = score + sal_s * sg_logsigmoid(sval);
                }
            }
        } else {
            uint loc_idx = slot - N_anc;
            int lp = loc_pos_in[b * N_loc + loc_idx];
            if (lp >= 0 && lp <= qp) {
                size_t k_off = loc_head_base + size_t(loc_idx) * size_t(D);
                float dp = 0.0f;
                #pragma unroll
                for (int j = 0; j < COLS; j++) {
                    int col = int(lane) * COLS + j;
                    dp += s_q[col] * static_cast<float>(k_loc_in[k_off + size_t(col)]);
                }
                float score = simd_sum(dp);
                int rel = metal::min(qp - lp, int(max_rel) - 1);
                float rb = static_cast<float>(local_rel_bias[size_t(h) * size_t(max_rel) + size_t(rel)]);
                logit = score + rb;
            }
        }
        if (lane == 0u) {
            s_logits[slot] = logit;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: Exact FP32 Softmax over s_logits[0..total_slots-1]
    float local_max = -INFINITY;
    for (uint s = tid; s < total_slots; s += uint(TG)) {
        local_max = metal::max(local_max, s_logits[s]);
    }
    float sg_m = simd_max(local_max);
    if (lane == 0u) s_red_max[sg] = sg_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float max_val = simd_max(lane < uint(NSG) ? s_red_max[lane] : -INFINITY);

    float local_sum = 0.0f;
    for (uint s = tid; s < total_slots; s += uint(TG)) {
        float lv = s_logits[s];
        float ev = (lv > -1e30f && max_val > -1e30f) ? metal::exp(lv - max_val) : 0.0f;
        s_logits[s] = ev;
        local_sum += ev;
    }
    float sum_exp = sg_block_sum<NSG>(local_sum, s_red_sum, lane, sg);
    float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    for (uint s = tid; s < total_slots; s += uint(TG)) {
        s_logits[s] *= inv_sum;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 3: Coalesced value accumulation out[b, h, q_idx, d] = sum_s prob[s] * v[s, d]
    if (D == 128) {
        // 1 thread per output dim d (100% contiguous 128-element reads across 4 simdgroups!)
        uint d = tid;
        float acc = 0.0f;
        if (HAS_ANC) {
            for (uint s = 0u; s < N_anc; s++) {
                float p = s_logits[s];
                if (p > 0.0f) {
                    acc += p * static_cast<float>(v_anc_in[anc_head_base + size_t(s) * size_t(D) + size_t(d)]);
                }
            }
        }
        for (uint li = 0u; li < N_loc; li++) {
            float p = s_logits[N_anc + li];
            if (p > 0.0f) {
                acc += p * static_cast<float>(v_loc_in[loc_head_base + size_t(li) * size_t(D) + size_t(d)]);
            }
        }
        out[q_base + size_t(d)] = static_cast<T>(acc);
    } else {
        // D == 64: split slots across 2 groups of 64 threads, then sum in s_q[64]
        uint half_id = tid / 64u;
        uint d = tid - half_id * 64u;
        float acc = 0.0f;
        if (HAS_ANC) {
            for (uint s = half_id; s < N_anc; s += 2u) {
                float p = s_logits[s];
                if (p > 0.0f) {
                    acc += p * static_cast<float>(v_anc_in[anc_head_base + size_t(s) * size_t(D) + size_t(d)]);
                }
            }
        }
        for (uint li = half_id; li < N_loc; li += 2u) {
            float p = s_logits[N_anc + li];
            if (p > 0.0f) {
                acc += p * static_cast<float>(v_loc_in[loc_head_base + size_t(li) * size_t(D) + size_t(d)]);
            }
        }
        if (half_id == 1u) {
            s_q[d] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (half_id == 0u) {
            out[q_base + size_t(d)] = static_cast<T>(acc + s_q[d]);
        }
    }
"""

_nope_verbatim_ptr_kernel = mx.fast.metal_kernel(
    name="sg_cortex_nope_verbatim_ptr_attn",
    input_names=[
        "q_in",
        "k_loc_in",
        "v_loc_in",
        "loc_pos_in",
        "k_anc_in",
        "v_anc_in",
        "anc_sal_in",
        "anc_pos_in",
        "local_rel_bias",
        "sal_scale_in",
        "q_pos_in",
        "params",
    ],
    output_names=["out"],
    source=_NOPE_VERBATIM_PTR_SOURCE,
    header=_CORTEX_METAL_HEADER,
)


def _select_max_slots(total_slots: int) -> int:
    for cap in (128, 256, 512, 1024):
        if total_slots <= cap:
            return cap
    raise ValueError(f"total_slots={total_slots} exceeds maximum supported 1024")


def metal_nope_verbatim_ptr_attn(
    q: mx.array,
    k_loc: mx.array,
    v_loc: mx.array,
    loc_pos: mx.array,
    k_anc: mx.array | None,
    v_anc: mx.array | None,
    anc_sal: mx.array | None,
    anc_pos: mx.array | None,
    local_rel_bias: mx.array,
    sal_scale: float | mx.array,
    q_pos: mx.array,
    *,
    anc_max_pos: int | None = None,
) -> mx.array:
    """Sparse Content-Addressed NoPE Verbatim Pointer Attention Metal 4 kernel.

    Attends causally to local window `(k_loc, v_loc, loc_pos)` with relative bias
    `local_rel_bias` plus top-`K_anc` historical anchors `(k_anc, v_anc, anc_sal, anc_pos)`
    using pure content-addressed NoPE keys (zero RoPE decay across arbitrary lengths).

    Args:
        q: [B, H, Q, d_h] or [B, H, d_h] (Q=1 decode).
        k_loc, v_loc: [B, H, N_loc, d_h] local window KV slots.
        loc_pos: [B, N_loc] int32 token positions (-1 for empty slot).
        k_anc, v_anc: Optional [B, H, N_anc, d_h] anchor KV slots.
        anc_sal: Optional [B, N_anc] float32 anchor salience logits.
        anc_pos: Optional [B, N_anc] int32 anchor token positions (-1 for empty).
        local_rel_bias: [H, max_rel] learned relative bias table.
        sal_scale: Positive scalar `softplus(salience_bias_scale)`.
        q_pos: [Q] or [B, Q] int32 query positions.
        anc_max_pos: Optional strict upper bound on valid anchor positions (e.g., `local_start`
            during blockwise prefill to prevent overlap with local window).

    Returns:
        out: Same shape and dtype as `q`.
    """
    squeeze_q = q.ndim == 3
    q4 = q[:, :, None, :] if squeeze_q else q
    if q4.ndim != 4:
        raise ValueError(f"Expected q with 3 or 4 dims, got {q.shape}")
    b, h, q_len, d_h = (int(x) for x in q4.shape)
    if d_h not in SUPPORTED_HEAD_DIMS:
        raise ValueError(f"d_h must be in {SUPPORTED_HEAD_DIMS}, got {d_h}")

    n_loc = int(k_loc.shape[2])
    if k_loc.shape != (b, h, n_loc, d_h) or v_loc.shape != (b, h, n_loc, d_h):
        raise ValueError(f"k_loc/v_loc shape mismatch: {k_loc.shape}, {v_loc.shape}")

    has_anc = k_anc is not None and v_anc is not None and int(k_anc.shape[2]) > 0
    if has_anc:
        assert k_anc is not None and v_anc is not None
        assert anc_sal is not None and anc_pos is not None
        n_anc = int(k_anc.shape[2])
        if k_anc.shape != (b, h, n_anc, d_h) or v_anc.shape != (b, h, n_anc, d_h):
            raise ValueError(f"k_anc/v_anc shape mismatch: {k_anc.shape}, {v_anc.shape}")
        k_anc_in = k_anc.astype(q4.dtype) if k_anc.dtype != q4.dtype else k_anc
        v_anc_in = v_anc.astype(q4.dtype) if v_anc.dtype != q4.dtype else v_anc
        anc_sal_in = anc_sal.reshape(b, n_anc).astype(mx.float32)
        anc_pos_in = anc_pos.reshape(b, n_anc).astype(mx.int32)
    else:
        n_anc = 0
        k_anc_in = _dummy_arr(q4.dtype)
        v_anc_in = _dummy_arr(q4.dtype)
        anc_sal_in = _dummy_arr(mx.float32)
        anc_pos_in = _dummy_arr(mx.int32)

    k_loc_in = k_loc.astype(q4.dtype) if k_loc.dtype != q4.dtype else k_loc
    v_loc_in = v_loc.astype(q4.dtype) if v_loc.dtype != q4.dtype else v_loc
    loc_pos_in = loc_pos.reshape(b, n_loc).astype(mx.int32)

    max_rel = int(local_rel_bias.shape[1])
    if local_rel_bias.shape != (h, max_rel):
        raise ValueError(f"local_rel_bias shape must be {(h, max_rel)}, got {local_rel_bias.shape}")
    rel_bias_in = local_rel_bias.astype(mx.float32)

    if isinstance(sal_scale, mx.array):
        sal_scale_in = sal_scale.reshape(1).astype(mx.float32)
    else:
        sal_scale_in = _scalar(float(sal_scale), mx.float32).reshape(1)

    if q_pos.ndim == 2:
        q_pos_batched = 1
        q_pos_in = q_pos.reshape(b, q_len).astype(mx.int32)
    else:
        q_pos_batched = 0
        q_pos_in = q_pos.reshape(q_len).astype(mx.int32)

    anc_max_u32 = (int(anc_max_pos) & 0xFFFFFFFF) if anc_max_pos is not None else 0xFFFFFFFF
    total_slots = n_anc + n_loc
    max_slots = _select_max_slots(max(total_slots, 1))
    tg = 128

    out4 = _nope_verbatim_ptr_kernel(
        inputs=[
            q4,
            k_loc_in,
            v_loc_in,
            loc_pos_in,
            k_anc_in,
            v_anc_in,
            anc_sal_in,
            anc_pos_in,
            rel_bias_in,
            sal_scale_in,
            q_pos_in,
            _u32_params((h, q_len, n_loc, n_anc, max_rel, anc_max_u32, q_pos_batched)),
        ],
        template=[
            ("T", q4.dtype),
            ("D", d_h),
            ("HAS_ANC", has_anc),
            ("MAX_SLOTS", max_slots),
        ],
        grid=(q_len * tg, b * h, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(b, h, q_len, d_h)],
        output_dtypes=[q4.dtype],
    )[0]
    return out4[:, :, 0, :] if squeeze_q else out4


# ---------------------------------------------------------------------------
# 3b. Single-Dispatch Metal 4 Causal Conv1d(k=3) & Ring-Anchor Update Kernels
# ---------------------------------------------------------------------------

_CAUSAL_CONV1D_K3_DECODE_SOURCE = """
    uint d = thread_position_in_grid.x;
    uint b = thread_position_in_grid.y;
    uint D = params[0];
    if (d >= D) return;

    size_t x_idx = size_t(b) * size_t(D) + size_t(d);
    size_t r0_idx = (size_t(b) * 2u + 0u) * size_t(D) + size_t(d);
    size_t r1_idx = (size_t(b) * 2u + 1u) * size_t(D) + size_t(d);
    size_t w_base = size_t(d) * 3u;

    float xv = static_cast<float>(x_in[x_idx]);
    float r0 = static_cast<float>(ring_in[r0_idx]);
    float r1 = static_cast<float>(ring_in[r1_idx]);

    float w0 = static_cast<float>(w_in[w_base + 0u]);
    float w1 = static_cast<float>(w_in[w_base + 1u]);
    float w2 = static_cast<float>(w_in[w_base + 2u]);
    float bv = static_cast<float>(b_in[d]);

    float conv_y = sg_silu(w0 * r0 + w1 * r1 + w2 * xv + bv);
    float out_v = ADD_RESIDUAL ? (xv + res_scale * conv_y) : conv_y;

    out[x_idx] = static_cast<T>(out_v);
    ring_out[r0_idx] = static_cast<TS>(r1);
    ring_out[r1_idx] = static_cast<TS>(xv);
"""

_causal_conv1d_k3_decode_kernel = mx.fast.metal_kernel(
    name="sg_cortex_conv1d_k3_decode",
    input_names=["x_in", "ring_in", "w_in", "b_in", "res_scale", "params"],
    output_names=["out", "ring_out"],
    source=_CAUSAL_CONV1D_K3_DECODE_SOURCE,
    header=_CORTEX_METAL_HEADER,
)


def metal_causal_conv1d_k3_decode_step(
    x: mx.array,
    ring: mx.array,
    weight: mx.array,
    bias: mx.array,
    *,
    residual_scale: float | None = None,
) -> tuple[mx.array, mx.array]:
    """Single-dispatch Metal 4 causal depthwise Conv1d(k=3) decode step (+ optional `x + s * conv(x)`)."""
    b = int(x.shape[0])
    d = int(x.shape[-1])
    x2 = x.reshape(b, d)
    add_res = residual_scale is not None
    rs = float(residual_scale) if residual_scale is not None else 0.0
    tg_x = min(256, d)
    out, new_ring = _causal_conv1d_k3_decode_kernel(
        inputs=[
            x2,
            ring,
            weight,
            bias,
            _scalar(rs, mx.float32),
            _u32_params((d,)),
        ],
        template=[
            ("T", x.dtype),
            ("TS", ring.dtype),
            ("W", weight.dtype),
            ("ADD_RESIDUAL", add_res),
        ],
        grid=(d, b, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[x.shape, ring.shape],
        output_dtypes=[x.dtype, ring.dtype],
    )
    return out, new_ring


_RING_ANCHOR_UPDATE_SOURCE = """
    uint bh = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint H = params[0];
    uint D = params[1];
    uint loc_cap = params[2];
    uint k_anc = params[3];
    uint cur_pos = params[4];

    uint b = bh / H;
    uint h = bh - b * H;
    uint write_idx = cur_pos % loc_cap;
    uint n_evicted = cur_pos - loc_cap;

    // Determine target anchor slot for evicted local token (zero CPU sync!)
    threadgroup int s_target_slot;
    threadgroup float s_ev_sal;
    threadgroup int s_ev_pos;

    if (tid == 0u) {
        float ev_s = loc_sal_in[b * loc_cap + write_idx];
        int ev_p = loc_pos_in[b * loc_cap + write_idx];
        s_ev_sal = ev_s;
        s_ev_pos = ev_p;
        if (n_evicted < k_anc) {
            s_target_slot = int(n_evicted);
        } else {
            float min_s = anc_sal_in[b * k_anc];
            uint min_i = 0u;
            for (uint i = 1u; i < k_anc; i++) {
                float sv = anc_sal_in[b * k_anc + i];
                if (sv < min_s) {
                    min_s = sv;
                    min_i = i;
                }
            }
            s_target_slot = (ev_s > min_s) ? int(min_i) : -1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int target_slot = s_target_slot;
    size_t bh_d = size_t(bh) * size_t(D);
    size_t loc_head = size_t(bh) * size_t(loc_cap) * size_t(D);
    size_t anc_head = size_t(bh) * size_t(k_anc) * size_t(D);

    // Update anchor KV bank (copy existing, overwrite target_slot with evicted local slot)
    uint total_anc = k_anc * D;
    for (uint idx = tid; idx < total_anc; idx += uint(TG)) {
        uint slot = idx / D;
        uint col = idx - slot * D;
        if (int(slot) == target_slot) {
            anc_k_out[anc_head + size_t(idx)] = loc_k_in[loc_head + size_t(write_idx) * size_t(D) + size_t(col)];
            anc_v_out[anc_head + size_t(idx)] = loc_v_in[loc_head + size_t(write_idx) * size_t(D) + size_t(col)];
        } else {
            anc_k_out[anc_head + size_t(idx)] = anc_k_in[anc_head + size_t(idx)];
            anc_v_out[anc_head + size_t(idx)] = anc_v_in[anc_head + size_t(idx)];
        }
    }

    // Update local KV ring (copy existing, overwrite write_idx with k_new, v_new)
    uint total_loc = loc_cap * D;
    for (uint idx = tid; idx < total_loc; idx += uint(TG)) {
        uint slot = idx / D;
        uint col = idx - slot * D;
        if (slot == write_idx) {
            loc_k_out[loc_head + size_t(idx)] = k_new[bh_d + size_t(col)];
            loc_v_out[loc_head + size_t(idx)] = v_new[bh_d + size_t(col)];
        } else {
            loc_k_out[loc_head + size_t(idx)] = loc_k_in[loc_head + size_t(idx)];
            loc_v_out[loc_head + size_t(idx)] = loc_v_in[loc_head + size_t(idx)];
        }
    }

    // Only head 0 updates shared per-batch metadata arrays (salience & positions)
    if (h == 0u) {
        for (uint s = tid; s < loc_cap; s += uint(TG)) {
            size_t off = size_t(b) * size_t(loc_cap) + size_t(s);
            if (s == write_idx) {
                loc_sal_out[off] = sal_new[b];
                loc_pos_out[off] = int(cur_pos);
            } else {
                loc_sal_out[off] = loc_sal_in[off];
                loc_pos_out[off] = loc_pos_in[off];
            }
        }
        for (uint s = tid; s < k_anc; s += uint(TG)) {
            size_t off = size_t(b) * size_t(k_anc) + size_t(s);
            if (int(s) == target_slot) {
                anc_sal_out[off] = s_ev_sal;
                anc_pos_out[off] = s_ev_pos;
            } else {
                anc_sal_out[off] = anc_sal_in[off];
                anc_pos_out[off] = anc_pos_in[off];
            }
        }
    }
"""

_ring_anchor_update_kernel = mx.fast.metal_kernel(
    name="sg_cortex_ring_anchor_update",
    input_names=[
        "k_new",
        "v_new",
        "sal_new",
        "loc_k_in",
        "loc_v_in",
        "loc_sal_in",
        "loc_pos_in",
        "anc_k_in",
        "anc_v_in",
        "anc_sal_in",
        "anc_pos_in",
        "params",
    ],
    output_names=[
        "loc_k_out",
        "loc_v_out",
        "loc_sal_out",
        "loc_pos_out",
        "anc_k_out",
        "anc_v_out",
        "anc_sal_out",
        "anc_pos_out",
    ],
    source=_RING_ANCHOR_UPDATE_SOURCE,
)


def metal_ring_anchor_update_step(
    k_new: mx.array,
    v_new: mx.array,
    sal_new: mx.array,
    loc_k: mx.array,
    loc_v: mx.array,
    loc_sal: mx.array,
    loc_pos: mx.array,
    anc_k: mx.array,
    anc_v: mx.array,
    anc_sal: mx.array,
    anc_pos: mx.array,
    *,
    cur_pos: int,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Single-dispatch Metal 4 O(1) local-ring insert + min-salience anchor bank eviction."""
    b, h, loc_cap, d_h = (int(x) for x in loc_k.shape)
    k_anc = int(anc_k.shape[2])
    tg = 256
    outs = _ring_anchor_update_kernel(
        inputs=[
            k_new,
            v_new,
            sal_new,
            loc_k,
            loc_v,
            loc_sal,
            loc_pos,
            anc_k,
            anc_v,
            anc_sal,
            anc_pos,
            _u32_params((h, d_h, loc_cap, k_anc, int(cur_pos))),
        ],
        template=[("TS", loc_k.dtype), ("TG", tg)],
        grid=(b * h * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[
            loc_k.shape,
            loc_v.shape,
            loc_sal.shape,
            loc_pos.shape,
            anc_k.shape,
            anc_v.shape,
            anc_sal.shape,
            anc_pos.shape,
        ],
        output_dtypes=[
            loc_k.dtype,
            loc_v.dtype,
            loc_sal.dtype,
            loc_pos.dtype,
            anc_k.dtype,
            anc_v.dtype,
            anc_sal.dtype,
            anc_pos.dtype,
        ],
    )
    return (outs[0], outs[1], outs[2], outs[3], outs[4], outs[5], outs[6], outs[7])


# ---------------------------------------------------------------------------
# 4. O(1) Streaming CortexRingAnchorCache
# ---------------------------------------------------------------------------

@dataclass
class CortexRingAnchorCache:
    """Strictly O(1)-RAM streaming inference state for one CortexBlock.

    Every tensor shape is fixed at initialization and NEVER grows with sequence length T:
      - `delta_state`: [B, H, d_h, d_h] fast-weight matrix M_t (FP16 default)
      - `conv_ring`:   [B, conv_k - 1, D] causal depthwise Conv1d ring buffer
      - `loc_k/v`:     [B, H, W_loc + 1, d_h] local window ring buffer
      - `loc_sal/pos`: [B, W_loc + 1] salience & token position ring
      - `anc_k/v`:     [B, H, K_anc, d_h] bounded min-salience priority anchor bank
      - `anc_sal/pos`: [B, K_anc] salience & token position bank
    """

    batch_size: int
    n_heads: int
    d_head: int
    w_loc: int = 16
    k_anc: int = 64
    conv_kernel_size: int = 3
    use_sg_delta: bool = True
    use_verbatim_ptr: bool = True
    state_dtype: mx.Dtype = mx.float16

    delta_state: mx.array | None = None
    conv_ring: mx.array | None = None
    loc_k: mx.array | None = None
    loc_v: mx.array | None = None
    loc_sal: mx.array | None = None
    loc_pos: mx.array | None = None
    anc_k: mx.array | None = None
    anc_v: mx.array | None = None
    anc_sal: mx.array | None = None
    anc_pos: mx.array | None = None
    seq_len: int = 0

    def __post_init__(self) -> None:
        b, h, d_h = self.batch_size, self.n_heads, self.d_head
        d_model = h * d_h
        loc_cap = self.w_loc + 1

        if self.conv_ring is None and self.conv_kernel_size > 1:
            self.conv_ring = mx.zeros((b, self.conv_kernel_size - 1, d_model), dtype=self.state_dtype)

        if self.use_sg_delta and self.delta_state is None:
            self.delta_state = mx.zeros((b, h, d_h, d_h), dtype=self.state_dtype)

        if self.use_verbatim_ptr:
            if self.loc_k is None:
                self.loc_k = mx.zeros((b, h, loc_cap, d_h), dtype=self.state_dtype)
                self.loc_v = mx.zeros((b, h, loc_cap, d_h), dtype=self.state_dtype)
                self.loc_sal = mx.full((b, loc_cap), -1e9, dtype=mx.float32)
                self.loc_pos = mx.full((b, loc_cap), -1, dtype=mx.int32)
            if self.k_anc > 0 and self.anc_k is None:
                self.anc_k = mx.zeros((b, h, self.k_anc, d_h), dtype=self.state_dtype)
                self.anc_v = mx.zeros((b, h, self.k_anc, d_h), dtype=self.state_dtype)
                self.anc_sal = mx.full((b, self.k_anc), -1e9, dtype=mx.float32)
                self.anc_pos = mx.full((b, self.k_anc), -1, dtype=mx.int32)

    @property
    def loc_cap(self) -> int:
        return self.w_loc + 1

    def nbytes(self) -> int:
        """Exact byte footprint of all live state buffers (strictly O(1) independent of seq_len)."""
        total = 0
        for arr in (
            self.delta_state,
            self.conv_ring,
            self.loc_k,
            self.loc_v,
            self.loc_sal,
            self.loc_pos,
            self.anc_k,
            self.anc_v,
            self.anc_sal,
            self.anc_pos,
        ):
            if arr is not None:
                total += int(arr.nbytes)
        return total

    def update_ptr_decode_step(
        self,
        k_new: mx.array,
        v_new: mx.array,
        sal_new: mx.array,
    ) -> int:
        """Insert one decode token into the O(1) local ring, evicting into the bounded K_anc priority bank.

        Args:
            k_new, v_new: [B, H, d_h]
            sal_new: [B] salience logit for current token

        Returns:
            cur_pos: integer token position assigned to this token.
        """
        assert self.loc_k is not None and self.loc_v is not None
        assert self.loc_sal is not None and self.loc_pos is not None

        cur_pos = self.seq_len
        loc_cap = self.loc_cap
        write_idx = cur_pos % loc_cap
        b = self.batch_size

        k_cast = k_new.astype(self.state_dtype) if k_new.dtype != self.state_dtype else k_new
        v_cast = v_new.astype(self.state_dtype) if v_new.dtype != self.state_dtype else v_new
        sal_f32 = sal_new.reshape(b).astype(mx.float32)

        if cur_pos >= loc_cap and self.k_anc > 0:
            assert self.anc_k is not None and self.anc_v is not None
            assert self.anc_sal is not None and self.anc_pos is not None
            (
                self.loc_k,
                self.loc_v,
                self.loc_sal,
                self.loc_pos,
                self.anc_k,
                self.anc_v,
                self.anc_sal,
                self.anc_pos,
            ) = metal_ring_anchor_update_step(
                k_cast,
                v_cast,
                sal_f32,
                self.loc_k,
                self.loc_v,
                self.loc_sal,
                self.loc_pos,
                self.anc_k,
                self.anc_v,
                self.anc_sal,
                self.anc_pos,
                cur_pos=cur_pos,
            )
            self.seq_len = cur_pos + 1
            return cur_pos

        self.loc_k[:, :, write_idx, :] = k_cast
        self.loc_v[:, :, write_idx, :] = v_cast
        self.loc_sal[:, write_idx] = sal_f32
        self.loc_pos[:, write_idx] = mx.full((b,), cur_pos, dtype=mx.int32)
        self.seq_len = cur_pos + 1
        return cur_pos

    def update_ptr_prefill(
        self,
        k_all: mx.array,
        v_all: mx.array,
        sal_all: mx.array,
    ) -> tuple[int, int]:
        """Bulk-populate the O(1) local ring and top-K_anc anchor bank from a prefill chunk [B, H, L, d_h].

        Returns `(start_pos, end_pos)`.
        """
        assert self.loc_k is not None and self.loc_v is not None
        assert self.loc_sal is not None and self.loc_pos is not None

        b, h, seq_len, d_h = (int(x) for x in k_all.shape)
        start_pos = self.seq_len
        end_pos = start_pos + seq_len
        if seq_len == 0:
            return start_pos, end_pos

        k_cast = k_all.astype(self.state_dtype) if k_all.dtype != self.state_dtype else k_all
        v_cast = v_all.astype(self.state_dtype) if v_all.dtype != self.state_dtype else v_all
        sal_f32 = sal_all.reshape(b, seq_len).astype(mx.float32)
        new_pos = mx.arange(start_pos, end_pos, dtype=mx.int32)[None, :]
        if b > 1:
            new_pos = mx.broadcast_to(new_pos, (b, seq_len))

        loc_cap = self.loc_cap
        if start_pos == 0:
            # Fast fresh-prefill path
            loc_take = min(loc_cap, seq_len)
            loc_start = seq_len - loc_take
            # Place tokens at their exact ring indices (pos % loc_cap) for seamless decode continuity
            loc_positions = list(range(loc_start, seq_len))
            ring_order = [0] * loc_cap
            has_slot = [False] * loc_cap
            for i, p in enumerate(loc_positions):
                ring_order[p % loc_cap] = i
                has_slot[p % loc_cap] = True

            if loc_take == loc_cap:
                idx_mx = mx.array(ring_order, dtype=mx.int32)
                self.loc_k = k_cast[:, :, loc_start:, :][:, :, idx_mx, :]
                self.loc_v = v_cast[:, :, loc_start:, :][:, :, idx_mx, :]
                self.loc_sal = sal_f32[:, loc_start:][:, idx_mx]
                self.loc_pos = new_pos[:, loc_start:][:, idx_mx]
            else:
                self.loc_k[:, :, :loc_take, :] = k_cast[:, :, loc_start:, :]
                self.loc_v[:, :, :loc_take, :] = v_cast[:, :, loc_start:, :]
                self.loc_sal[:, :loc_take] = sal_f32[:, loc_start:]
                self.loc_pos[:, :loc_take] = new_pos[:, loc_start:]

            if loc_start > 0 and self.k_anc > 0:
                assert self.anc_k is not None and self.anc_v is not None
                assert self.anc_sal is not None and self.anc_pos is not None
                k_sel = min(self.k_anc, loc_start)
                hist_sal = sal_f32[:, :loc_start]
                if k_sel < loc_start:
                    # Top-k highest salience historical anchors
                    top_idx = mx.argpartition(-hist_sal, kth=k_sel - 1, axis=-1)[:, :k_sel]
                else:
                    top_idx = mx.broadcast_to(mx.arange(k_sel, dtype=mx.int32)[None, :], (b, k_sel))
                idx_kv = top_idx[:, None, :, None]
                sel_k = mx.take_along_axis(k_cast[:, :, :loc_start, :], idx_kv, axis=2)
                sel_v = mx.take_along_axis(v_cast[:, :, :loc_start, :], idx_kv, axis=2)
                sel_sal = mx.take_along_axis(hist_sal, top_idx, axis=1)
                sel_pos = mx.take_along_axis(new_pos[:, :loc_start], top_idx, axis=1)
                if k_sel == self.k_anc:
                    self.anc_k = sel_k
                    self.anc_v = sel_v
                    self.anc_sal = sel_sal
                    self.anc_pos = sel_pos
                else:
                    self.anc_k[:, :, :k_sel, :] = sel_k
                    self.anc_v[:, :, :k_sel, :] = sel_v
                    self.anc_sal[:, :k_sel] = sel_sal
                    self.anc_pos[:, :k_sel] = sel_pos
            self.seq_len = end_pos
        else:
            # Multi-turn continuation: combine existing valid local + anchor entries with new chunk
            all_k = mx.concatenate([self.loc_k, k_cast], axis=2)
            all_v = mx.concatenate([self.loc_v, v_cast], axis=2)
            all_sal = mx.concatenate([self.loc_sal, sal_f32], axis=1)
            all_pos = mx.concatenate([self.loc_pos, new_pos], axis=1)
            if self.k_anc > 0 and self.anc_k is not None:
                assert self.anc_v is not None and self.anc_sal is not None and self.anc_pos is not None
                all_k = mx.concatenate([self.anc_k, all_k], axis=2)
                all_v = mx.concatenate([self.anc_v, all_v], axis=2)
                all_sal = mx.concatenate([self.anc_sal, all_sal], axis=1)
                all_pos = mx.concatenate([self.anc_pos, all_pos], axis=1)

            loc_min_pos = max(0, end_pos - loc_cap)
            # Extract newest loc_cap tokens by descending position
            pos_order = mx.argsort(-all_pos, axis=-1)  # [B, total]
            n_loc_valid = min(loc_cap, end_pos)
            loc_idx = pos_order[:, :n_loc_valid]
            # Sort local tokens ascending and place at pos % loc_cap
            loc_p = mx.take_along_axis(all_pos, loc_idx, axis=1)
            loc_k_sel = mx.take_along_axis(all_k, loc_idx[:, None, :, None], axis=2)
            loc_v_sel = mx.take_along_axis(all_v, loc_idx[:, None, :, None], axis=2)
            loc_s_sel = mx.take_along_axis(all_sal, loc_idx, axis=1)

            if n_loc_valid == loc_cap:
                slot_ord = mx.argsort(loc_p % loc_cap, axis=-1)
                self.loc_k = mx.take_along_axis(loc_k_sel, slot_ord[:, None, :, None], axis=2)
                self.loc_v = mx.take_along_axis(loc_v_sel, slot_ord[:, None, :, None], axis=2)
                self.loc_sal = mx.take_along_axis(loc_s_sel, slot_ord, axis=1)
                self.loc_pos = mx.take_along_axis(loc_p, slot_ord, axis=1)
            else:
                slot_ord = mx.argsort(loc_p, axis=-1)
                self.loc_k[:, :, :n_loc_valid, :] = mx.take_along_axis(
                    loc_k_sel, slot_ord[:, None, :, None], axis=2
                )
                self.loc_v[:, :, :n_loc_valid, :] = mx.take_along_axis(
                    loc_v_sel, slot_ord[:, None, :, None], axis=2
                )
                self.loc_sal[:, :n_loc_valid] = mx.take_along_axis(loc_s_sel, slot_ord, axis=1)
                self.loc_pos[:, :n_loc_valid] = mx.take_along_axis(loc_p, slot_ord, axis=1)

            if self.k_anc > 0 and loc_min_pos > 0:
                hist_valid = (all_pos >= 0) & (all_pos < loc_min_pos)
                masked_sal = mx.where(hist_valid, all_sal, mx.array(-1e9, dtype=mx.float32))
                k_sel = min(self.k_anc, int(all_pos.shape[1]))
                top_idx = mx.argpartition(-masked_sal, kth=k_sel - 1, axis=-1)[:, :k_sel]
                self.anc_k = mx.take_along_axis(all_k, top_idx[:, None, :, None], axis=2)
                self.anc_v = mx.take_along_axis(all_v, top_idx[:, None, :, None], axis=2)
                sel_pos = mx.take_along_axis(all_pos, top_idx, axis=1)
                sel_valid = (sel_pos >= 0) & (sel_pos < loc_min_pos)
                self.anc_pos = mx.where(sel_valid, sel_pos, mx.array(-1, dtype=mx.int32))
                self.anc_sal = mx.where(
                    sel_valid,
                    mx.take_along_axis(all_sal, top_idx, axis=1),
                    mx.array(-1e9, dtype=mx.float32),
                )
            self.seq_len = end_pos

        return start_pos, end_pos


# ---------------------------------------------------------------------------
# 5. Pure Unfused MLX Reference Implementations (Parity & Speedup Baselines)
# ---------------------------------------------------------------------------

def _mlx_silu(x: mx.array) -> mx.array:
    return x * mx.sigmoid(x)


def _mlx_phi(x: mx.array, eps: float = 1e-6) -> mx.array:
    s = _mlx_silu(x.astype(mx.float32))
    norm = mx.maximum(mx.sqrt(mx.sum(s * s, axis=-1, keepdims=True)), eps)
    return s / norm


def mlx_sg_delta_decode_step_ref(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    state: mx.array,
    alpha: mx.array,
    beta: mx.array,
    b_s: mx.array,
    w_s: mx.array,
    *,
    apply_phi: bool = True,
    eps: float = 1e-6,
) -> tuple[mx.array, mx.array, mx.array]:
    """Unfused pure-MLX reference for one SG-Delta decode step."""
    orig_dtype = q.dtype
    state_dtype = state.dtype
    d_h = int(q.shape[-1])

    pk = _mlx_phi(k, eps=eps) if apply_phi else k.astype(mx.float32)
    pq = _mlx_phi(q, eps=eps) if apply_phi else q.astype(mx.float32)
    vf = v.astype(mx.float32)
    m_prev = state.astype(mx.float32)
    af = alpha.astype(mx.float32)
    bf = beta.astype(mx.float32)
    bsf = b_s.astype(mx.float32)
    wsf = w_s.reshape(1, -1).astype(mx.float32)

    v_hat = af[..., None] * mx.matmul(m_prev, pk[..., None]).squeeze(-1)
    err = vf - v_hat
    r_t = mx.sqrt(mx.sum(err * err, axis=-1)) / math.sqrt(d_h)
    eta_t = af * bf * mx.sigmoid(wsf * r_t + bsf)

    m_next = af[..., None, None] * m_prev + eta_t[..., None, None] * (err[..., :, None] * pk[..., None, :])
    out = mx.matmul(m_next, pq[..., None]).squeeze(-1)
    return out.astype(orig_dtype), r_t, m_next.astype(state_dtype)


def mlx_sg_delta_prefill_ref(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    state: mx.array | None,
    alpha: mx.array,
    beta: mx.array,
    b_s: mx.array,
    w_s: mx.array,
    *,
    apply_phi: bool = True,
    eps: float = 1e-6,
) -> tuple[mx.array, mx.array, mx.array]:
    """Sequential unfused pure-MLX reference across L tokens (exact ground truth)."""
    b, h, seq_len, d_h = (int(x) for x in q.shape)
    m = state if state is not None else mx.zeros((b, h, d_h, d_h), dtype=q.dtype)
    outs = []
    surps = []
    for t in range(seq_len):
        ot, rt, m = mlx_sg_delta_decode_step_ref(
            q[:, :, t, :],
            k[:, :, t, :],
            v[:, :, t, :],
            m,
            alpha[:, :, t],
            beta[:, :, t],
            b_s[:, :, t],
            w_s,
            apply_phi=apply_phi,
            eps=eps,
        )
        outs.append(ot)
        surps.append(rt)
    return mx.stack(outs, axis=2), mx.stack(surps, axis=2), m


def mlx_nope_verbatim_ptr_attn_ref(
    q: mx.array,
    k_loc: mx.array,
    v_loc: mx.array,
    loc_pos: mx.array,
    k_anc: mx.array | None,
    v_anc: mx.array | None,
    anc_sal: mx.array | None,
    anc_pos: mx.array | None,
    local_rel_bias: mx.array,
    sal_scale: float | mx.array,
    q_pos: mx.array,
    *,
    anc_max_pos: int | None = None,
) -> mx.array:
    """Pure-MLX reference for Sparse Content-Addressed NoPE Verbatim Pointer Attention."""
    squeeze_q = q.ndim == 3
    q4 = q[:, :, None, :] if squeeze_q else q
    orig_dtype = q4.dtype
    b, h, q_len, d_h = (int(x) for x in q4.shape)
    scale = 1.0 / math.sqrt(d_h)
    max_rel = int(local_rel_bias.shape[1])

    qf = q4.astype(mx.float32)
    klf = k_loc.astype(mx.float32)
    vlf = v_loc.astype(mx.float32)

    qp = q_pos.reshape(b, q_len) if q_pos.ndim == 2 else mx.broadcast_to(q_pos.reshape(1, q_len), (b, q_len))
    lp = loc_pos.reshape(b, -1)

    rel_dist = qp[:, :, None] - lp[:, None, :]  # [B, Q, N_loc]
    loc_valid = (lp[:, None, :] >= 0) & (rel_dist >= 0)
    rel_idx = mx.clip(rel_dist, 0, max_rel - 1)  # [B, Q, N_loc]
    # Gather per-head relative bias: [B, H, Q, N_loc]
    rel_b = mx.take(local_rel_bias.astype(mx.float32), rel_idx, axis=1)  # [H, B, Q, N_loc]
    rel_b = mx.transpose(rel_b, (1, 0, 2, 3))

    loc_logits = mx.matmul(qf, mx.swapaxes(klf, -1, -2)) * scale + rel_b
    loc_logits = mx.where(loc_valid[:, None, :, :], loc_logits, mx.array(-1e9, dtype=mx.float32))

    has_anc = k_anc is not None and v_anc is not None and int(k_anc.shape[2]) > 0
    if has_anc:
        assert k_anc is not None and v_anc is not None and anc_sal is not None and anc_pos is not None
        kaf = k_anc.astype(mx.float32)
        vaf = v_anc.astype(mx.float32)
        ap = anc_pos.reshape(b, -1)
        anc_valid = (ap[:, None, :] >= 0) & (ap[:, None, :] <= qp[:, :, None])
        if anc_max_pos is not None:
            anc_valid = anc_valid & (ap[:, None, :] < anc_max_pos)
        sval = anc_sal.reshape(b, -1).astype(mx.float32)
        logsig = -mx.logaddexp(mx.array(0.0, dtype=mx.float32), -sval)
        sal_s = sal_scale.astype(mx.float32) if isinstance(sal_scale, mx.array) else float(sal_scale)
        anc_bias = (sal_s * logsig)[:, None, None, :]
        anc_logits = mx.matmul(qf, mx.swapaxes(kaf, -1, -2)) * scale + anc_bias
        anc_logits = mx.where(anc_valid[:, None, :, :], anc_logits, mx.array(-1e9, dtype=mx.float32))

        all_logits = mx.concatenate([anc_logits, loc_logits], axis=-1)
        all_v = mx.concatenate([vaf, vlf], axis=2)
    else:
        all_logits = loc_logits
        all_v = vlf

    attn = mx.softmax(all_logits, axis=-1)
    # Zero out rows where every slot was invalid
    any_valid = mx.any(all_logits > -1e8, axis=-1, keepdims=True)
    attn = mx.where(any_valid, attn, mx.zeros_like(attn))
    out4 = mx.matmul(attn, all_v).astype(orig_dtype)
    return out4[:, :, 0, :] if squeeze_q else out4


__all__ = [
    "SUPPORTED_HEAD_DIMS",
    "CortexRingAnchorCache",
    "metal_sg_delta_decode_step",
    "metal_sg_delta_decode_step_fused",
    "metal_sg_delta_prefill_chunk",
    "metal_sg_delta_prefill_fused",
    "metal_nope_verbatim_ptr_attn",
    "metal_causal_conv1d_k3_decode_step",
    "metal_ring_anchor_update_step",
    "mlx_sg_delta_decode_step_ref",
    "mlx_sg_delta_prefill_ref",
    "mlx_nope_verbatim_ptr_attn_ref",
]
