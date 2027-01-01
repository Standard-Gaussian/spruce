"""JIT-compiled Apple Silicon Metal kernels tuned for M5 Pro (applegpu_g17s).

All kernels support float16, bfloat16, and float32 inputs with float32 internal
accumulation for exact numerical parity against stock MLX ops while eliminating
intermediate DRAM roundtrips and kernel launch overhead.
"""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx


@lru_cache(maxsize=512)
def _scalar(value: float, dtype: mx.Dtype = mx.float32) -> mx.array:
    """Cached, pre-evaluated 0-d scalar array passed as a kernel constant."""
    arr = mx.array(value, dtype=dtype)
    mx.eval(arr)
    return arr


def _row_threads(dim: int) -> int:
    """Choose a SIMDgroup-aligned threadgroup width in [32, 1024] for one row."""
    return min(1024, max(32, (dim // 8 // 32) * 32))


# ---------------------------------------------------------------------------
# 1. Single-pass Post-RMSNorm + Residual Add + Pre-RMSNorm
# ---------------------------------------------------------------------------

_BLOCK_SUM_ONCE_HEADER = """
template <int TG>
inline float block_sum_once(float v, threadgroup float* buf, uint lane, uint sg) {
    v = simd_sum(v);
    if (TG > 32) {
        if (lane == 0) {
            buf[sg] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v = simd_sum(lane < (TG / 32) ? buf[lane] : 0.0f);
    }
    return v;
}
"""

_FUSED_NORM_ADD_NORM_SOURCE = """
    constexpr int R = (D + TG - 1) / TG;
    threadgroup float buf[2][32];
    uint t = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    size_t base = size_t(threadgroup_position_in_grid.x) * size_t(D);

    float v[R];
    float sum_sq_post = 0.0f;
    for (int i = 0; i < R; i++) {
        int d = int(t) + i * TG;
        float val = (d < D) ? static_cast<float>(branch[base + d]) : 0.0f;
        v[i] = val;
        sum_sq_post += val * val;
    }
    float rstd_post = metal::precise::rsqrt(
        block_sum_once<TG>(sum_sq_post, buf[0], lane, sg) / float(D) + post_eps
    );

    float sum_sq_pre = 0.0f;
    for (int i = 0; i < R; i++) {
        int d = int(t) + i * TG;
        if (d < D) {
            float pw = HAS_POST_W ? static_cast<float>(post_w[d]) : 1.0f;
            T post_n = static_cast<T>(v[i] * rstd_post * pw);
            float st = static_cast<float>(stream[base + d]);
            TS ns = static_cast<TS>(st + static_cast<float>(post_n));
            new_stream[base + d] = ns;
            float ns_f = static_cast<float>(ns);
            v[i] = ns_f;
            sum_sq_pre += ns_f * ns_f;
        } else {
            v[i] = 0.0f;
        }
    }
    float rstd_pre = metal::precise::rsqrt(
        block_sum_once<TG>(sum_sq_pre, buf[1], lane, sg) / float(D) + pre_eps
    );

    for (int i = 0; i < R; i++) {
        int d = int(t) + i * TG;
        if (d < D) {
            float nw = HAS_PRE_W ? static_cast<float>(pre_w[d]) : 1.0f;
            normed[base + d] = static_cast<T>(v[i] * rstd_pre * nw);
        }
    }
"""

_fused_norm_add_norm_kernel = mx.fast.metal_kernel(
    name="sg_fused_norm_add_norm",
    input_names=["branch", "stream", "post_w", "pre_w", "post_eps", "pre_eps"],
    output_names=["new_stream", "normed"],
    source=_FUSED_NORM_ADD_NORM_SOURCE,
    header=_BLOCK_SUM_ONCE_HEADER,
)


def fused_norm_add_norm(
    branch: mx.array,
    stream: mx.array,
    post_w: mx.array | None,
    pre_w: mx.array | None,
    post_eps: float = 1e-8,
    pre_eps: float = 1e-5,
) -> tuple[mx.array, mx.array]:
    """Single-pass post-RMSNorm + residual add + pre-RMSNorm.

    Equivalent to:
        new_stream = stream + mx.fast.rms_norm(branch, post_w, post_eps)
        normed = mx.fast.rms_norm(new_stream, pre_w, pre_eps)

    Supports float16, bfloat16, and float32 (including mixed stream/weight dtypes).
    """
    if branch.shape != stream.shape:
        raise ValueError(
            f"branch shape {branch.shape} must match stream shape {stream.shape}"
        )
    if branch.size == 0:
        return mx.zeros_like(stream), mx.zeros_like(branch)

    dim = branch.shape[-1]
    n_rows = branch.size // dim
    tg = _row_threads(dim)

    has_post_w = post_w is not None
    has_pre_w = pre_w is not None
    post_w_in = post_w if has_post_w else _scalar(1.0, branch.dtype).reshape(1)
    pre_w_in = pre_w if has_pre_w else _scalar(1.0, branch.dtype).reshape(1)

    new_stream, normed = _fused_norm_add_norm_kernel(
        inputs=[
            branch,
            stream,
            post_w_in,
            pre_w_in,
            _scalar(float(post_eps), mx.float32),
            _scalar(float(pre_eps), mx.float32),
        ],
        template=[
            ("T", branch.dtype),
            ("TS", stream.dtype),
            ("TWP", post_w_in.dtype),
            ("TWN", pre_w_in.dtype),
            ("D", dim),
            ("TG", tg),
            ("HAS_POST_W", has_post_w),
            ("HAS_PRE_W", has_pre_w),
        ],
        grid=(n_rows * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[stream.shape, branch.shape],
        output_dtypes=[stream.dtype, branch.dtype],
    )
    return new_stream, normed


# ---------------------------------------------------------------------------
# 2. Fused SwiGLU on concatenated [..., 2*D] gate_up tensor
# ---------------------------------------------------------------------------

_FUSED_SWIGLU_SOURCE = """
    uint col_vec = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    uint d_vec = threads_per_grid.x;
    if (col_vec >= d_vec) return;
    uint d_half = d_vec * uint(VEC);
    size_t col = size_t(col_vec) * size_t(VEC);
    size_t g_off = size_t(row) * (size_t(d_half) * 2u) + col;
    size_t u_off = g_off + size_t(d_half);
    size_t o_off = size_t(row) * size_t(d_half) + col;

    #pragma unroll
    for (int j = 0; j < VEC; j++) {
        float g = static_cast<float>(gate_up[g_off + j]);
        float u = static_cast<float>(gate_up[u_off + j]);
        float e = metal::fast::exp(-metal::abs(g));
        float sig = (g >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
        out[o_off + j] = static_cast<T>(g * sig * u);
    }
"""

_fused_swiglu_kernel = mx.fast.metal_kernel(
    name="sg_fused_swiglu",
    input_names=["gate_up"],
    output_names=["out"],
    source=_FUSED_SWIGLU_SOURCE,
)


def fused_swiglu(gate_up: mx.array) -> mx.array:
    """Compute silu(gate) * up on a concatenated [..., 2*D] tensor in one Metal kernel."""
    last_dim = gate_up.shape[-1]
    if last_dim % 2 != 0:
        raise ValueError(
            f"fused_swiglu requires even last dimension (2*D), got {last_dim}"
        )
    d_half = last_dim // 2
    out_shape = gate_up.shape[:-1] + (d_half,)
    if gate_up.size == 0:
        return mx.zeros(out_shape, dtype=gate_up.dtype)

    vec = 4 if (d_half % 4 == 0) else 1
    d_vec = d_half // vec
    n_rows = gate_up.size // last_dim
    tg_x = min(256, d_vec)

    return _fused_swiglu_kernel(
        inputs=[gate_up],
        template=[("T", gate_up.dtype), ("VEC", vec)],
        grid=(d_vec, n_rows, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[gate_up.dtype],
    )[0]


# ---------------------------------------------------------------------------
# 3. Fused Sigmoid Output Gate: x * sigmoid(gate)
# ---------------------------------------------------------------------------

_FUSED_SIGMOID_MUL_SOURCE = """
    uint idx = thread_position_in_grid.x;
    if (idx >= threads_per_grid.x) return;
    size_t base = size_t(idx) * size_t(VEC);

    #pragma unroll
    for (int j = 0; j < VEC; j++) {
        float xv = static_cast<float>(x[base + j]);
        float gv = static_cast<float>(gate[base + j]);
        float e = metal::fast::exp(-metal::abs(gv));
        float sig = (gv >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
        out[base + j] = static_cast<T>(xv * sig);
    }
"""

_fused_sigmoid_mul_kernel = mx.fast.metal_kernel(
    name="sg_fused_sigmoid_mul",
    input_names=["x", "gate"],
    output_names=["out"],
    source=_FUSED_SIGMOID_MUL_SOURCE,
)


def fused_sigmoid_mul(x: mx.array, gate: mx.array) -> mx.array:
    """Compute x * sigmoid(gate) in a single vectorized Metal kernel."""
    if x.shape != gate.shape:
        x, gate = mx.broadcast_arrays(x, gate)
    if x.dtype != gate.dtype:
        gate = gate.astype(x.dtype)
    if x.size == 0:
        return mx.zeros_like(x)

    n = x.size
    vec = 4 if (n % 4 == 0) else 1
    total_vec = n // vec
    tg = min(256, total_vec)

    return _fused_sigmoid_mul_kernel(
        inputs=[x, gate],
        template=[("T", x.dtype), ("VEC", vec)],
        grid=(total_vec, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )[0]


# ---------------------------------------------------------------------------
# 4. Fused Scaleless QK RMSNorm + Q Scale
# ---------------------------------------------------------------------------

_FUSED_QK_NORM_SCALE_SOURCE = """
    constexpr int R = (D + 31) / 32;
    uint row = thread_position_in_grid.x / 32u;
    if (row >= total_rows) return;
    uint lane = thread_index_in_simdgroup;

    bool is_q = (row < n_q);
    size_t local_row = is_q ? size_t(row) : size_t(row - n_q);
    const device T* src = (is_q ? q : k) + local_row * size_t(D);
    device T* dst = (is_q ? q_out : k_out) + local_row * size_t(D);

    float v[R];
    float sum_sq = 0.0f;
    for (int i = 0; i < R; i++) {
        int d = int(lane) + 32 * i;
        float val = (d < D) ? static_cast<float>(src[d]) : 0.0f;
        v[i] = val;
        sum_sq += val * val;
    }
    float rstd = metal::precise::rsqrt(simd_sum(sum_sq) / float(D) + eps);
    float mult = is_q ? (rstd * q_scale) : rstd;

    for (int i = 0; i < R; i++) {
        int d = int(lane) + 32 * i;
        if (d < D) {
            dst[d] = static_cast<T>(v[i] * mult);
        }
    }
"""

_fused_qk_norm_scale_kernel = mx.fast.metal_kernel(
    name="sg_fused_qk_norm_scale",
    input_names=["q", "k", "q_scale", "eps", "n_q", "total_rows"],
    output_names=["q_out", "k_out"],
    source=_FUSED_QK_NORM_SCALE_SOURCE,
)


def fused_qk_norm_scale(
    q: mx.array,
    k: mx.array,
    q_scale: float = 1.0,
    eps: float = 1e-5,
) -> tuple[mx.array, mx.array]:
    """Scaleless RMSNorm over head_dim on Q (multiplied by q_scale) and K in one kernel.

    Works for arbitrary (B, L, H, D) or (B, H, L, D) shapes with shared head_dim D.
    """
    head_dim = q.shape[-1]
    if k.shape[-1] != head_dim:
        raise ValueError(
            f"q head_dim ({head_dim}) must match k head_dim ({k.shape[-1]})"
        )
    if k.dtype != q.dtype:
        k = k.astype(q.dtype)
    if q.size == 0 and k.size == 0:
        return mx.zeros_like(q), mx.zeros_like(k)

    n_q = q.size // head_dim
    n_k = k.size // head_dim
    total_rows = n_q + n_k
    total_threads = total_rows * 32
    tg = min(256, max(32, total_threads))

    q_out, k_out = _fused_qk_norm_scale_kernel(
        inputs=[
            q,
            k,
            _scalar(float(q_scale), mx.float32),
            _scalar(float(eps), mx.float32),
            _scalar(n_q, mx.uint32),
            _scalar(total_rows, mx.uint32),
        ],
        template=[("T", q.dtype), ("D", head_dim)],
        grid=(total_threads, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[q.shape, k.shape],
        output_dtypes=[q.dtype, k.dtype],
    )
    return q_out, k_out


# ---------------------------------------------------------------------------
# 5. Register-resident 128-point Normalized Walsh-Hadamard Transform (FWHT)
# ---------------------------------------------------------------------------

_FWHT_128_HEADER = """
inline void fwht_shuffle_stage(
    thread float& v0,
    thread float& v1,
    thread float& v2,
    thread float& v3,
    uint lane,
    ushort mask
) {
    bool hi = (lane & uint(mask)) != 0u;
    float p0 = simd_shuffle_xor(v0, mask);
    float p1 = simd_shuffle_xor(v1, mask);
    float p2 = simd_shuffle_xor(v2, mask);
    float p3 = simd_shuffle_xor(v3, mask);
    v0 = hi ? (p0 - v0) : (v0 + p0);
    v1 = hi ? (p1 - v1) : (v1 + p1);
    v2 = hi ? (p2 - v2) : (v2 + p2);
    v3 = hi ? (p3 - v3) : (v3 + p3);
}
"""

_FWHT_128_SOURCE = """
    uint row = thread_position_in_grid.x >> 5u;
    if (thread_position_in_grid.x >= threads_per_grid.x) return;
    uint lane = thread_index_in_simdgroup;
    size_t base = size_t(row) * 128u + size_t(lane) * 4u;

    float v0 = static_cast<float>(x[base + 0]);
    float v1 = static_cast<float>(x[base + 1]);
    float v2 = static_cast<float>(x[base + 2]);
    float v3 = static_cast<float>(x[base + 3]);

    // Stage 0: stride 1 (in-register)
    float a0 = v0 + v1;
    float a1 = v0 - v1;
    float a2 = v2 + v3;
    float a3 = v2 - v3;

    // Stage 1: stride 2 (in-register)
    v0 = a0 + a2;
    v2 = a0 - a2;
    v1 = a1 + a3;
    v3 = a1 - a3;

    // Stages 2..6: strides 4, 8, 16, 32, 64 (zero-barrier SIMDgroup shuffles)
    fwht_shuffle_stage(v0, v1, v2, v3, lane, 1);
    fwht_shuffle_stage(v0, v1, v2, v3, lane, 2);
    fwht_shuffle_stage(v0, v1, v2, v3, lane, 4);
    fwht_shuffle_stage(v0, v1, v2, v3, lane, 8);
    fwht_shuffle_stage(v0, v1, v2, v3, lane, 16);

    constexpr float INV_SQRT_128 = 0.08838834764831845f;
    out[base + 0] = static_cast<T>(v0 * INV_SQRT_128);
    out[base + 1] = static_cast<T>(v1 * INV_SQRT_128);
    out[base + 2] = static_cast<T>(v2 * INV_SQRT_128);
    out[base + 3] = static_cast<T>(v3 * INV_SQRT_128);
"""

_fwht_128_kernel = mx.fast.metal_kernel(
    name="sg_fwht_128",
    input_names=["x"],
    output_names=["out"],
    source=_FWHT_128_SOURCE,
    header=_FWHT_128_HEADER,
)


def fwht_128(x: mx.array) -> mx.array:
    """Fast orthogonal Walsh-Hadamard Transform on last_dim == 128 (scaled by 1/sqrt(128)).

    Runs purely in SIMDgroup registers via simd_shuffle_xor with zero threadgroup
    barriers or shared memory. Ideal for TurboQuant and QuaRot rotations.
    """
    if x.ndim == 0 or x.shape[-1] != 128:
        raise ValueError(
            f"fwht_128 requires last dimension == 128, got shape {x.shape}"
        )
    if x.size == 0:
        return mx.zeros_like(x)

    n_rows = x.size // 128
    total_threads = n_rows * 32
    tg = min(256, max(32, total_threads))

    return _fwht_128_kernel(
        inputs=[x],
        template=[("T", x.dtype)],
        grid=(total_threads, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )[0]
