// sg_metal.metal — Bare-Metal Metal 4 / NAX kernels for Qwen3 inference on Apple Silicon (M5 Pro).
//
// Supports BOTH 4.5-bpw quantization modes with identical 1152-byte 32x64 tile-major layout:
//   QMODE == 0 (SG_QUANT_Q4_0)      : symmetric group_size=32, w = (q - 8) * s, scales FP16 [N, K/32]
//   QMODE == 1 (SG_QUANT_Q4_AFFINE) : MLX-exact affine group_size=64, w = q * s + b, half2(s, b) [N, K/64]
//
// All Qwen3 layers (GQA + QK-RMSNorm + NeoX RoPE + SwiGLU + Cauchy-Schwarz FP16 / direct Q4 lm_head +
// zero-copy B8 LoRA hook) execute inside ONE Metal command buffer with ZERO CPU sync between layers.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct Dims {
  uint H;          // hidden_size
  uint N;          // matmul output rows (or vocab size)
  uint K;          // matmul input cols (or chunk count)
  uint M;          // batch / sequence tokens
  uint pos0;       // starting KV position
  uint Lmax;       // KV cache capacity
  uint Hq;         // query heads
  uint Hkv;        // kv heads
  uint D;          // head_dim (128)
  float eps;       // rms_norm_eps
  uint nsplit;     // attention key splits (or head lo chunk size)
  uint verify;     // 1 = verify mode (grouped Q layout, per-row argmax)
  uint tree;       // 1 = tree ancestor mask from tr buffer
  uint xn;         // 1 = write ||x||_2 to xnorm buffer
  uint out_off;    // token write offset or output column offset
  uint extra;      // misc (e.g. LoRA rank or lm_head mode)
  uint pfN;        // prefetch uint4 count from buffer 29 into SLC (0 = disabled)
  uint pfT;        // prefetch extra threadgroups
  uint window_size; // optional sliding-window attention bound (0 = global/full attention)
  uint ring_mask;   // 0 = linear KV addressing, (ring_cap - 1) = power-of-two circular sliding ring
};

inline void do_prefetch(device const uint4* pf, device uint* pf_sink, constant Dims& p,
                        uint idx, uint t, uint nt) {
  const uint per = (p.pfN + p.pfT - 1u) / p.pfT;
  const uint b = idx * per;
  const uint e = min(b + per, p.pfN);
  uint4 acc = 0u;
  for (uint i = b + t; i < e; i += nt) acc ^= pf[i];
  if (acc.x == 0x9E3779B9u && acc.y == 0x7F4A7C15u) pf_sink[0] = acc.z;
}

constant constexpr uint VMAX = 32;
enum : uint { TR_DEPTH = VMAX, TR_ANC = 2 * VMAX };
constant constexpr uint G32 = 32;
constant constexpr uint AD = 128;
constant constexpr uint HC = 256;
constant constexpr float LOG2E = 1.4426950408889634f;

inline float sigmoid_f(float x) { return 1.0f / (1.0f + exp(-x)); }

// Exact tanh-approx GELU matching MLX nn.gelu_approx / PyTorch GELU(approximate="tanh") / Gemma-4.
inline float gelu_tanh_f(float x) {
  const float inner = 0.7978845608028654f * fma(0.044715f * x * x, x, x);
  if (inner >= 12.0f) return x;
  if (inner <= -12.0f) return 0.0f;
  return 0.5f * x * (1.0f + tanh(inner));
}

inline float tg_sum_fast(float v, threadgroup float* red, uint sg, uint lane, uint nsg) {
  v = simd_sum(v);
  if (lane == 0u) red[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return simd_sum(lane < nsg ? red[lane] : 0.0f);
}

inline void best_of(thread float& best, thread int& idx, float ob, int oi) {
  if (ob > best || (ob == best && oi < idx)) {
    best = ob;
    idx = oi;
  }
}

inline void tg_argmax(thread float& best, thread int& idx, threadgroup float* bv,
                      threadgroup int* bi, uint sg, uint lane, uint nsg) {
  for (uint o = 16u; o > 0u; o >>= 1u) {
    best_of(best, idx, simd_shuffle_down(best, o), simd_shuffle_down(idx, o));
  }
  if (lane == 0u) {
    bv[sg] = best;
    bi[sg] = idx;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  best = bv[0];
  idx = bi[0];
  for (uint i = 1u; i < nsg; ++i) {
    best_of(best, idx, bv[i], bi[i]);
  }
}

// ---------------------------------------------------------------------------
// 1. Embeddings (FP16 and Q4 direct lookup into FP32 residual h[M][H])
// ---------------------------------------------------------------------------

kernel void embed_f16(device const int* tokens [[buffer(0)]],
                      device const half* E [[buffer(1)]],
                      device float* h [[buffer(2)]],
                      constant Dims& p [[buffer(3)]],
                      uint2 g [[thread_position_in_grid]]) {
  if (g.x >= p.H || g.y >= p.M) return;
  const int tok = tokens[p.out_off + g.y];
  h[size_t(g.y) * p.H + g.x] = float(E[size_t(tok) * p.H + g.x]);
}

// Direct lookup from unified 1152-byte tile-major Q4 weight table (wt_buf) into FP32 residual h[M][H].
// Eliminates separate head_raw_q4 buffer (-195 MB on Qwen3-4B!) and matches NAX bT lane order 1-to-1.
template <int QMODE>
kernel void embed_q4(device const int* tokens [[buffer(0)]],
                     device const uint* WT [[buffer(1)]],
                     device float* h [[buffer(2)]],
                     constant Dims& p [[buffer(3)]],
                     uint2 g [[thread_position_in_grid]]) {
  if (g.x >= p.H || g.y >= p.M) return;
  constexpr uint TILE_U32 = 288u;
  const size_t tok = size_t(tokens[p.out_off + g.y]);
  const uint col = g.x;
  const size_t tile_n = tok >> 5u;
  const uint r_tile = uint(tok) & 31u;
  const uint j = r_tile >> 3u;
  const uint noff = r_tile & 7u;
  const uint gp = col >> 6u;
  const uint gl = (col >> 5u) & 1u;
  const uint c = col & 31u;
  const uint kw = (c & 15u) >> 2u;
  const uint shift = (c & 16u) + ((c & 3u) << 2u);
  const uint l_idx = ((noff & 4u) << 2u) | ((kw & 2u) << 2u) | ((noff & 3u) << 1u) | (kw & 1u);
  device const uint* tp = WT + (tile_n * (p.H >> 6u) + gp) * TILE_U32;
  const uint word = tp[(j * 2u + gl) * 32u + l_idx];
  const uint nib = (word >> shift) & 0xFu;
  const half2 sb = ((device const half2*)(tp + 256u))[r_tile];
  float val;
  if (QMODE == 0) {
    val = float(int(nib) - 8) * float(gl == 0u ? sb.x : sb.y);
  } else {
    val = float(nib) * float(sb.x) + float(sb.y);
  }
  h[size_t(g.y) * p.H + col] = val;
}
template [[host_name("embed_q4_0")]] kernel void embed_q4<0>(
    device const int*, device const uint*, device float*, constant Dims&, uint2);
template [[host_name("embed_q4_affine")]] kernel void embed_q4<1>(
    device const int*, device const uint*, device float*, constant Dims&, uint2);

// Direct exact Q8 (gs=64) lookup from 2176-byte tile-major Q8 wt_buf (SG_HEAD_Q8_ARGMAX).
kernel void embed_q8_affine(device const int* tokens [[buffer(0)]],
                            device const uint* WT [[buffer(1)]],
                            device float* h [[buffer(2)]],
                            constant Dims& p [[buffer(3)]],
                            uint2 g [[thread_position_in_grid]]) {
  if (g.x >= p.H || g.y >= p.M) return;
  constexpr uint TILE_U32 = 544u;
  const size_t tok = size_t(tokens[p.out_off + g.y]);
  const uint col = g.x;
  const size_t tile_n = tok >> 5u;
  const uint r_tile = uint(tok) & 31u;
  const uint j = r_tile >> 3u;
  const uint noff = r_tile & 7u;
  const uint gp = col >> 6u;
  const uint gl = (col >> 5u) & 1u;
  const uint c = col & 31u;
  const uint which = (c >> 4u) & 1u;
  const uint kw = (c & 15u) >> 2u;
  const uint byte_sh = (c & 3u) << 3u;
  const uint l_idx = ((noff & 4u) << 2u) | ((kw & 2u) << 2u) | ((noff & 3u) << 1u) | (kw & 1u);
  device const uint* tp = WT + (tile_n * (p.H >> 6u) + gp) * TILE_U32;
  const uint2 u = ((device const uint2*)tp)[(j * 2u + gl) * 32u + l_idx];
  const uint word = which ? u.y : u.x;
  const uint q8 = (word >> byte_sh) & 0xFFu;
  const half2 sb = ((device const half2*)(tp + 512u))[r_tile];
  h[size_t(g.y) * p.H + col] = fma(float(q8), float(sb.x), float(sb.y));
}

// Direct exact Q8 (gs=64) lookup from in-place BP-Q4 tile-major head_w + packed q_lo [V, H/2] (SG_HEAD_SCREEN_Q8).
kernel void embed_q8_bp4(device const int* tokens [[buffer(0)]],
                         device const uint* WT [[buffer(1)]],
                         device const uchar* QLO [[buffer(2)]],
                         device float* h [[buffer(3)]],
                         constant Dims& p [[buffer(4)]],
                         uint2 g [[thread_position_in_grid]]) {
  if (g.x >= p.H || g.y >= p.M) return;
  constexpr uint TILE_U32 = 288u;
  const size_t tok = size_t(tokens[p.out_off + g.y]);
  const uint col = g.x;
  const size_t tile_n = tok >> 5u;
  const uint r_tile = uint(tok) & 31u;
  const uint j = r_tile >> 3u;
  const uint noff = r_tile & 7u;
  const uint gp = col >> 6u;
  const uint gl = (col >> 5u) & 1u;
  const uint c = col & 31u;
  const uint kw = (c & 15u) >> 2u;
  const uint shift = (c & 16u) + ((c & 3u) << 2u);
  const uint l_idx = ((noff & 4u) << 2u) | ((kw & 2u) << 2u) | ((noff & 3u) << 1u) | (kw & 1u);
  device const uint* tp = WT + (tile_n * (p.H >> 6u) + gp) * TILE_U32;
  const uint word = tp[(j * 2u + gl) * 32u + l_idx];
  const uint q_hi = (word >> shift) & 0xFu;
  const uchar qlo_byte = QLO[tok * size_t(p.H >> 1u) + size_t(col >> 1u)];
  const uint q_lo = (col & 1u) ? uint(qlo_byte >> 4u) : uint(qlo_byte & 0xFu);
  const uint q8 = (q_hi << 4u) | q_lo;
  const half2 sb = ((device const half2*)(tp + 256u))[r_tile];
  h[size_t(g.y) * p.H + col] = fma(float(q8), float(sb.x), float(sb.y));
}

// ---------------------------------------------------------------------------
// 2. RMSNorm (arbitrary H multiple of 4; 256 threads / 8 simdgroups per row)
// ---------------------------------------------------------------------------

kernel void rmsnorm_f32(device const float* h [[buffer(0)]],
                        device const half* w [[buffer(1)]],
                        device half* x [[buffer(2)]],
                        device float* xnorm [[buffer(3)]],
                        constant Dims& p [[buffer(4)]],
                        device const uint4* pf [[buffer(29)]],
                        device uint* pf_sink [[buffer(28)]],
                        uint m [[threadgroup_position_in_grid]],
                        uint t [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  if (m >= p.M) {
    if (p.pfT > 0u) do_prefetch(pf, pf_sink, p, m - p.M, t, 256u);
    return;
  }
  threadgroup float red[16];
  const uint H4 = p.H >> 2u;
  device const float4* h4 = (device const float4*)(h + size_t(m) * p.H);
  device const half4* w4 = (device const half4*)w;
  device half4* x4 = (device half4*)(x + size_t(m) * p.H);
  float4 hv[4];
  float ss = 0.0f;
  if (H4 <= 1024u) {
    uint k = 0u;
    for (uint i = t; i < H4; i += 256u, ++k) {
      hv[k] = h4[i];
      ss += dot(hv[k], hv[k]);
    }
    const float inv = rsqrt(tg_sum_fast(ss, red, sg, lane, 8u) / float(p.H) + p.eps);
    float sx = 0.0f;
    k = 0u;
    for (uint i = t; i < H4; i += 256u, ++k) {
      const half4 xv = half4(hv[k] * inv * float4(w4[i]));
      x4[i] = xv;
      if (p.xn) {
        const float4 xf = float4(xv);
        sx += dot(xf, xf);
      }
    }
    if (p.xn) {
      sx = tg_sum_fast(sx, red + 8u, sg, lane, 8u);
      if (t == 0u) xnorm[m] = sqrt(sx);
    }
  } else {
    for (uint i = t; i < H4; i += 256u) {
      const float4 v = h4[i];
      ss += dot(v, v);
    }
    const float inv = rsqrt(tg_sum_fast(ss, red, sg, lane, 8u) / float(p.H) + p.eps);
    float sx = 0.0f;
    for (uint i = t; i < H4; i += 256u) {
      const half4 xv = half4(h4[i] * inv * float4(w4[i]));
      x4[i] = xv;
      if (p.xn) {
        const float4 xf = float4(xv);
        sx += dot(xf, xf);
      }
    }
    if (p.xn) {
      sx = tg_sum_fast(sx, red + 8u, sg, lane, 8u);
      if (t == 0u) xnorm[m] = sqrt(sx);
    }
  }
}

// Fused residual-add + RMSNorm: h[m] += o[m]; x[m] = rmsnorm(h[m]) * w_next
kernel void residual_rmsnorm(device const half* o [[buffer(0)]],
                             device float* h [[buffer(1)]],
                             device const half* w_next [[buffer(2)]],
                             device half* x [[buffer(3)]],
                             device float* xnorm [[buffer(4)]],
                             constant Dims& p [[buffer(5)]],
                             uint m [[threadgroup_position_in_grid]],
                             uint t [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  if (m >= p.M) return;
  threadgroup float red[16];
  const uint H4 = p.H >> 2u;
  device const half4* o4 = (device const half4*)(o + size_t(m) * p.H);
  device float4* h4 = (device float4*)(h + size_t(m) * p.H);
  device const half4* w4 = (device const half4*)w_next;
  device half4* x4 = (device half4*)(x + size_t(m) * p.H);
  float sh = 0.0f;
  for (uint i = t; i < H4; i += 256u) {
    const float4 hv = h4[i] + float4(o4[i]);
    h4[i] = hv;
    sh += dot(hv, hv);
  }
  const float inv = rsqrt(tg_sum_fast(sh, red, sg, lane, 8u) / float(p.H) + p.eps);
  float sx = 0.0f;
  for (uint i = t; i < H4; i += 256u) {
    const half4 xv = half4(h4[i] * inv * float4(w4[i]));
    x4[i] = xv;
    if (p.xn) {
      const float4 xf = float4(xv);
      sx += dot(xf, xf);
    }
  }
  if (p.xn) {
    sx = tg_sum_fast(sx, red + 8u, sg, lane, 8u);
    if (t == 0u) xnorm[m] = sqrt(sx);
  }
}

// ---------------------------------------------------------------------------
// 3. Unified 1152-Byte Tile-Major Weight Repacking (ZERO extra VRAM!)
//    Packs raw row-major (src_q4, src_sb) into [N_tiles, K/64] 32x64 tiles:
//      tp[0..255]  (1024 B): repacked Q4 codes in exact M5 Pro NAX bT(32,32,64) lane order
//      tp[256..287]( 128 B): 32 half2 scales/biases (Q4_AFFINE: (s, b), Q4_0: (s_gl0, s_gl1))
//    Serves embed_q4, qgemv_tm_sk, qgemv_tm_1sg, qgemm_vk, and qgemm_r from ONE buffer!
// ---------------------------------------------------------------------------

template <int QMODE>
kernel void repack_q4_tile(device const uint4* src_q4 [[buffer(0)]],
                           device const half* src_sb [[buffer(1)]],
                           device uint* dst_wt [[buffer(2)]],
                           constant Dims& p [[buffer(3)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint TILE_U32 = 288u;
  const uint gp = tg.x;
  const uint tile_n = tg.y;
  const uint ng2 = p.K >> 6u;
  const uint ng = p.K >> 5u;
  const uint n0 = tile_n * 32u;
  if (gp >= ng2 || n0 >= p.N) return;

  const uint kw = ((lane & 8u) >> 2u) | (lane & 1u);
  const uint noff = ((lane & 16u) >> 2u) | ((lane >> 1u) & 3u);
  device uint* tp = dst_wt + (size_t(tile_n) * ng2 + gp) * TILE_U32;
  const uint g0 = gp << 1u;
  const uint w_half = kw >> 1u;
  const uint sh16 = 16u * (kw & 1u);

  #pragma unroll
  for (uint j = 0u; j < 4u; ++j) {
    const size_t row = min(n0 + noff + 8u * j, p.N - 1u);
    #pragma unroll
    for (uint gl = 0u; gl < 2u; ++gl) {
      const uint4 v = src_q4[row * ng + g0 + gl];
      const uint lo = (v[w_half] >> sh16) & 0xFFFFu;
      const uint hi = (v[2u + w_half] >> sh16) & 0xFFFFu;
      tp[(j * 2u + gl) * 32u + lane] = lo | (hi << 16u);
    }
  }

  const size_t srow = min(n0 + lane, p.N - 1u);
  device half2* sbp = (device half2*)(tp + 256u);
  if (QMODE == 1) {
    sbp[lane] = ((device const half2*)src_sb)[srow * ng2 + gp];
  } else {
    sbp[lane] = half2(src_sb[srow * ng + g0], src_sb[srow * ng + g0 + 1u]);
  }
}

template [[host_name("repack_q4_tile_q4_0")]] kernel void repack_q4_tile<0>(
    device const uint4*, device const half*, device uint*, constant Dims&, uint2, uint);
template [[host_name("repack_q4_tile_q4_affine")]] kernel void repack_q4_tile<1>(
    device const uint4*, device const half*, device uint*, constant Dims&, uint2, uint);

// ---------------------------------------------------------------------------
// 4. Unified Tile-Major Decode MatVec (M = 1): qgemv_tm_sk & qgemv_tm_1sg
//    100% coalesced 128-byte cache-line reads + 1-shift 0x5400 unpack!
//    EPI: 0=half, 1=SwiGLU(half), 2=float, 3=residual-add(float h),
//         4=fused lm_head argmax (1 float2 per 32-row tile), 5=GeGLU(half)
// ---------------------------------------------------------------------------

template <int QMODE, int EPI, uint S>
kernel void qgemv_tm_sk(device const uint* WT [[buffer(0)]],
                        device const half* x [[buffer(1)]],
                        device void* y [[buffer(2)]],
                        constant Dims& p [[buffer(3)]],
                        uint tg [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint TILE_U32 = 288u;
  threadgroup float part[S][32];
  const uint ng2 = p.K >> 6u;
  const uint n0 = tg * 32u;
  if (n0 >= p.N) return;

  const uint kw = ((lane & 8u) >> 2u) | (lane & 1u);
  const uint noff = ((lane & 16u) >> 2u) | ((lane >> 1u) & 3u);
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  constexpr half2 z0 = (QMODE == 0) ? half2(1032.0h) : half2(1024.0h);
  constexpr half2 z1 = (QMODE == 0) ? half2(72.0h) : half2(64.0h);

  device const uint* wt_base = WT + size_t(tg) * ng2 * TILE_U32;
  for (uint gp = sg; gp < ng2; gp += S) {
    device const half4* xp0 = (device const half4*)(x + gp * 64u + kw * 4u);
    const half4 x0a = xp0[0], x0b = xp0[4], x1a = xp0[8], x1b = xp0[12];
    const float2 x00 = float2(x0a.x, x0b.x), x01 = float2(x0a.y, x0b.y);
    const float2 x02 = float2(x0a.z, x0b.z), x03 = float2(x0a.w, x0b.w);
    const float2 x10 = float2(x1a.x, x1b.x), x11 = float2(x1a.y, x1b.y);
    const float2 x12 = float2(x1a.z, x1b.z), x13 = float2(x1a.w, x1b.w);
    float xsum = 0.0f;
    if (QMODE >= 1) {
      const float4 xs4 = float4(x0a) + float4(x0b) + float4(x1a) + float4(x1b);
      xsum = (xs4.x + xs4.y) + (xs4.z + xs4.w);
    }

    device const uint* tp = wt_base + size_t(gp) * TILE_U32;
    device const half2* sbp = (device const half2*)(tp + 256u);
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
      const half2 sb = sbp[noff + 8u * j];
      const uint v0 = tp[(j * 2u + 0u) * 32u + lane];
      const uint v1 = tp[(j * 2u + 1u) * 32u + lane];
      const uint v08 = v0 >> 8u, v18 = v1 >> 8u;
      if (QMODE >= 1) {
        float2 s0 = 0.0f, s1 = 0.0f;
        s0 = fma(float2(as_type<half2>((v0  & 0x000F000Fu) | 0x64006400u) - z0), x00, s0);
        s1 = fma(float2(as_type<half2>((v0  & 0x00F000F0u) | 0x54005400u) - z1), x01, s1);
        s0 = fma(float2(as_type<half2>((v08 & 0x000F000Fu) | 0x64006400u) - z0), x02, s0);
        s1 = fma(float2(as_type<half2>((v08 & 0x00F000F0u) | 0x54005400u) - z1), x03, s1);
        s0 = fma(float2(as_type<half2>((v1  & 0x000F000Fu) | 0x64006400u) - z0), x10, s0);
        s1 = fma(float2(as_type<half2>((v1  & 0x00F000F0u) | 0x54005400u) - z1), x11, s1);
        s0 = fma(float2(as_type<half2>((v18 & 0x000F000Fu) | 0x64006400u) - z0), x12, s0);
        s1 = fma(float2(as_type<half2>((v18 & 0x00F000F0u) | 0x54005400u) - z1), x13, s1);
        const float sc_eff = (QMODE == 2) ? (float(sb.x) * 16.0f) : float(sb.x);
        const float bi_eff = (QMODE == 2) ? fma(7.5f, float(sb.x), float(sb.y)) : float(sb.y);
        acc[j] = fma(sc_eff, (s0.x + s0.y) + (s1.x + s1.y), fma(bi_eff, xsum, acc[j]));
      } else {
        float2 d0a = 0.0f, d0b = 0.0f, d1a = 0.0f, d1b = 0.0f;
        d0a = fma(float2(as_type<half2>((v0  & 0x000F000Fu) | 0x64006400u) - z0), x00, d0a);
        d0b = fma(float2(as_type<half2>((v0  & 0x00F000F0u) | 0x54005400u) - z1), x01, d0b);
        d0a = fma(float2(as_type<half2>((v08 & 0x000F000Fu) | 0x64006400u) - z0), x02, d0a);
        d0b = fma(float2(as_type<half2>((v08 & 0x00F000F0u) | 0x54005400u) - z1), x03, d0b);
        d1a = fma(float2(as_type<half2>((v1  & 0x000F000Fu) | 0x64006400u) - z0), x10, d1a);
        d1b = fma(float2(as_type<half2>((v1  & 0x00F000F0u) | 0x54005400u) - z1), x11, d1b);
        d1a = fma(float2(as_type<half2>((v18 & 0x000F000Fu) | 0x64006400u) - z0), x12, d1a);
        d1b = fma(float2(as_type<half2>((v18 & 0x00F000F0u) | 0x54005400u) - z1), x13, d1b);
        acc[j] = fma(float(sb.x), (d0a.x + d0a.y) + (d0b.x + d0b.y),
                     fma(float(sb.y), (d1a.x + d1a.y) + (d1b.x + d1b.y), acc[j]));
      }
    }
  }

  // Reduce across the 4 kw lanes (bits 3 and 0 of lane -> xor 8u, xor 1u)
  #pragma unroll
  for (uint j = 0u; j < 4u; ++j) {
    float v = acc[j];
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 1u);
    if (kw == 0u) part[sg][noff + 8u * j] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0u) return;

  float tot = 0.0f;
  #pragma unroll
  for (uint s = 0u; s < S; ++s) tot += part[s][lane];

  if (EPI == 4) {
    const bool ok = (n0 + lane) < p.N;
    const float val = ok ? tot : -INFINITY;
    const float bv = simd_max(val);
    const int bi = simd_min((ok && tot == bv) ? int(n0 + lane) : INT_MAX);
    const float bv2 = simd_max((ok && int(n0 + lane) != bi) ? tot : -INFINITY);
    if (lane == 0u) ((device float4*)y)[tg] = float4(bv, as_type<float>(bi), bv2, 0.0f);
  } else if (EPI == 1) {
    const float u = simd_shuffle_down(tot, 1u);
    if ((lane & 1u) == 0u && (n0 + lane + 1u) < p.N) {
      ((device half*)y)[(n0 + lane) >> 1u] = half(tot * sigmoid_f(tot) * u);
    }
  } else if (EPI == 5) {
    const float u = simd_shuffle_down(tot, 1u);
    if ((lane & 1u) == 0u && (n0 + lane + 1u) < p.N) {
      ((device half*)y)[(n0 + lane) >> 1u] = half(gelu_tanh_f(tot) * u);
    }
  } else if (EPI == 2) {
    if (n0 + lane < p.N) ((device float*)y)[n0 + lane] = tot;
  } else if (EPI == 3) {
    if (n0 + lane < p.N) ((device float*)y)[n0 + lane] += tot;
  } else {
    if (n0 + lane < p.N) ((device half*)y)[n0 + lane] = half(tot);
  }
}

#define INST_QGEMV_TM_SK(pfx, qm, s) \
  template [[host_name(pfx "_s" #s)]] kernel void qgemv_tm_sk<qm, 0, s>( \
      device const uint*, device const half*, device void*, constant Dims&, uint, uint, uint); \
  template [[host_name(pfx "_swiglu_s" #s)]] kernel void qgemv_tm_sk<qm, 1, s>( \
      device const uint*, device const half*, device void*, constant Dims&, uint, uint, uint); \
  template [[host_name(pfx "_geglu_s" #s)]] kernel void qgemv_tm_sk<qm, 5, s>( \
      device const uint*, device const half*, device void*, constant Dims&, uint, uint, uint); \
  template [[host_name(pfx "_f32_s" #s)]] kernel void qgemv_tm_sk<qm, 2, s>( \
      device const uint*, device const half*, device void*, constant Dims&, uint, uint, uint); \
  template [[host_name(pfx "_res_s" #s)]] kernel void qgemv_tm_sk<qm, 3, s>( \
      device const uint*, device const half*, device void*, constant Dims&, uint, uint, uint); \
  template [[host_name(pfx "_argmax_s" #s)]] kernel void qgemv_tm_sk<qm, 4, s>( \
      device const uint*, device const half*, device void*, constant Dims&, uint, uint, uint);

INST_QGEMV_TM_SK("qgemv_tm_q4_0", 0, 2)
INST_QGEMV_TM_SK("qgemv_tm_q4_affine", 1, 2)
INST_QGEMV_TM_SK("qgemv_tm_q4_0", 0, 4)
INST_QGEMV_TM_SK("qgemv_tm_q4_affine", 1, 4)
INST_QGEMV_TM_SK("qgemv_tm_q4_0", 0, 8)
INST_QGEMV_TM_SK("qgemv_tm_q4_affine", 1, 8)
template [[host_name("qgemv_tm_bp4_affine_f32_s2")]] kernel void qgemv_tm_sk<2, 2, 2>(
    device const uint*, device const half*, device void*, constant Dims&, uint, uint, uint);
template [[host_name("qgemv_tm_bp4_affine_f32_s4")]] kernel void qgemv_tm_sk<2, 2, 4>(
    device const uint*, device const half*, device void*, constant Dims&, uint, uint, uint);
template [[host_name("qgemv_tm_bp4_affine_f32_s8")]] kernel void qgemv_tm_sk<2, 2, 8>(
    device const uint*, device const half*, device void*, constant Dims&, uint, uint, uint);

// Zero-SRAM zero-barrier 1-SG-per-tile decode matvec (NSG=4 tiles/TG) for wide N (lm_head, gate_up)
template <int QMODE, int EPI, uint NSG>
kernel void qgemv_tm_1sg(device const uint* WT [[buffer(0)]],
                         device const half* x [[buffer(1)]],
                         device void* y [[buffer(2)]],
                         constant Dims& p [[buffer(3)]],
                         uint tg [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint TILE_U32 = 288u;
  const uint tile_idx = tg * NSG + sg;
  const uint n0 = tile_idx * 32u;
  if (n0 >= p.N) return;

  const uint ng2 = p.K >> 6u;
  const uint kw = ((lane & 8u) >> 2u) | (lane & 1u);
  const uint noff = ((lane & 16u) >> 2u) | ((lane >> 1u) & 3u);
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  constexpr half2 z0 = (QMODE == 0) ? half2(1032.0h) : half2(1024.0h);
  constexpr half2 z1 = (QMODE == 0) ? half2(72.0h) : half2(64.0h);

  device const uint* wt_base = WT + size_t(tile_idx) * ng2 * TILE_U32;
  for (uint gp = 0u; gp < ng2; ++gp) {
    device const half4* xp0 = (device const half4*)(x + gp * 64u + kw * 4u);
    const half4 x0a = xp0[0], x0b = xp0[4], x1a = xp0[8], x1b = xp0[12];
    const float2 x00 = float2(x0a.x, x0b.x), x01 = float2(x0a.y, x0b.y);
    const float2 x02 = float2(x0a.z, x0b.z), x03 = float2(x0a.w, x0b.w);
    const float2 x10 = float2(x1a.x, x1b.x), x11 = float2(x1a.y, x1b.y);
    const float2 x12 = float2(x1a.z, x1b.z), x13 = float2(x1a.w, x1b.w);
    float xsum = 0.0f;
    if (QMODE >= 1) {
      const float4 xs4 = float4(x0a) + float4(x0b) + float4(x1a) + float4(x1b);
      xsum = (xs4.x + xs4.y) + (xs4.z + xs4.w);
    }

    device const uint* tp = wt_base + size_t(gp) * TILE_U32;
    device const half2* sbp = (device const half2*)(tp + 256u);
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
      const half2 sb = sbp[noff + 8u * j];
      const uint v0 = tp[(j * 2u + 0u) * 32u + lane];
      const uint v1 = tp[(j * 2u + 1u) * 32u + lane];
      const uint v08 = v0 >> 8u, v18 = v1 >> 8u;
      if (QMODE >= 1) {
        float2 s0 = 0.0f, s1 = 0.0f;
        s0 = fma(float2(as_type<half2>((v0  & 0x000F000Fu) | 0x64006400u) - z0), x00, s0);
        s1 = fma(float2(as_type<half2>((v0  & 0x00F000F0u) | 0x54005400u) - z1), x01, s1);
        s0 = fma(float2(as_type<half2>((v08 & 0x000F000Fu) | 0x64006400u) - z0), x02, s0);
        s1 = fma(float2(as_type<half2>((v08 & 0x00F000F0u) | 0x54005400u) - z1), x03, s1);
        s0 = fma(float2(as_type<half2>((v1  & 0x000F000Fu) | 0x64006400u) - z0), x10, s0);
        s1 = fma(float2(as_type<half2>((v1  & 0x00F000F0u) | 0x54005400u) - z1), x11, s1);
        s0 = fma(float2(as_type<half2>((v18 & 0x000F000Fu) | 0x64006400u) - z0), x12, s0);
        s1 = fma(float2(as_type<half2>((v18 & 0x00F000F0u) | 0x54005400u) - z1), x13, s1);
        const float sc_eff = (QMODE == 2) ? (float(sb.x) * 16.0f) : float(sb.x);
        const float bi_eff = (QMODE == 2) ? fma(7.5f, float(sb.x), float(sb.y)) : float(sb.y);
        acc[j] = fma(sc_eff, (s0.x + s0.y) + (s1.x + s1.y), fma(bi_eff, xsum, acc[j]));
      } else {
        float2 d0a = 0.0f, d0b = 0.0f, d1a = 0.0f, d1b = 0.0f;
        d0a = fma(float2(as_type<half2>((v0  & 0x000F000Fu) | 0x64006400u) - z0), x00, d0a);
        d0b = fma(float2(as_type<half2>((v0  & 0x00F000F0u) | 0x54005400u) - z1), x01, d0b);
        d0a = fma(float2(as_type<half2>((v08 & 0x000F000Fu) | 0x64006400u) - z0), x02, d0a);
        d0b = fma(float2(as_type<half2>((v08 & 0x00F000F0u) | 0x54005400u) - z1), x03, d0b);
        d1a = fma(float2(as_type<half2>((v1  & 0x000F000Fu) | 0x64006400u) - z0), x10, d1a);
        d1b = fma(float2(as_type<half2>((v1  & 0x00F000F0u) | 0x54005400u) - z1), x11, d1b);
        d1a = fma(float2(as_type<half2>((v18 & 0x000F000Fu) | 0x64006400u) - z0), x12, d1a);
        d1b = fma(float2(as_type<half2>((v18 & 0x00F000F0u) | 0x54005400u) - z1), x13, d1b);
        acc[j] = fma(float(sb.x), (d0a.x + d0a.y) + (d0b.x + d0b.y),
                     fma(float(sb.y), (d1a.x + d1a.y) + (d1b.x + d1b.y), acc[j]));
      }
    }
  }

  #pragma unroll
  for (uint j = 0u; j < 4u; ++j) {
    acc[j] += simd_shuffle_xor(acc[j], 8u);
    acc[j] += simd_shuffle_xor(acc[j], 1u);
  }

  if (EPI == 4) {
    float bv1 = -INFINITY, bv2 = -INFINITY;
    int bi1 = INT_MAX;
    if (kw == 0u) {
      #pragma unroll
      for (uint j = 0u; j < 4u; ++j) {
        const uint r = n0 + noff + 8u * j;
        if (r < p.N) {
          const float vj = acc[j];
          if (vj > bv1 || (vj == bv1 && int(r) < bi1)) {
            bv2 = bv1;
            bv1 = vj;
            bi1 = int(r);
          } else if (vj > bv2) {
            bv2 = vj;
          }
        }
      }
    }
    const float g1 = simd_max(bv1);
    const int gi1 = simd_min((bv1 == g1) ? bi1 : INT_MAX);
    const float cand2 = (bi1 == gi1) ? bv2 : bv1;
    const float g2 = simd_max(cand2);
    if (lane == 0u) ((device float4*)y)[tile_idx] = float4(g1, as_type<float>(gi1), g2, 0.0f);
  } else if (EPI == 1 || EPI == 5) {
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
      // Bit 0 of noff is bit 1 (2u) of lane -> adjacent odd row lives at lane ^ 2u
      const float u = simd_shuffle_xor(acc[j], 2u);
      const uint r = n0 + noff + 8u * j;
      if (kw == 0u && (noff & 1u) == 0u && r + 1u < p.N) {
        const float act = (EPI == 1) ? (acc[j] * sigmoid_f(acc[j])) : gelu_tanh_f(acc[j]);
        ((device half*)y)[r >> 1u] = half(act * u);
      }
    }
  } else if (EPI == 2) {
    if (kw == 0u) {
      #pragma unroll
      for (uint j = 0u; j < 4u; ++j) {
        const uint r = n0 + noff + 8u * j;
        if (r < p.N) ((device float*)y)[r] = acc[j];
      }
    }
  } else if (EPI == 3) {
    if (kw == 0u) {
      #pragma unroll
      for (uint j = 0u; j < 4u; ++j) {
        const uint r = n0 + noff + 8u * j;
        if (r < p.N) ((device float*)y)[r] += acc[j];
      }
    }
  } else {
    if (kw == 0u) {
      #pragma unroll
      for (uint j = 0u; j < 4u; ++j) {
        const uint r = n0 + noff + 8u * j;
        if (r < p.N) ((device half*)y)[r] = half(acc[j]);
      }
    }
  }
}

#define INST_QGEMV_TM_1SG(pfx, qm, nsg) \
  template [[host_name(pfx "_1sg")]] kernel void qgemv_tm_1sg<qm, 0, nsg>( \
      device const uint*, device const half*, device void*, constant Dims&, uint, uint, uint); \
  template [[host_name(pfx "_swiglu_1sg")]] kernel void qgemv_tm_1sg<qm, 1, nsg>( \
      device const uint*, device const half*, device void*, constant Dims&, uint, uint, uint); \
  template [[host_name(pfx "_geglu_1sg")]] kernel void qgemv_tm_1sg<qm, 5, nsg>( \
      device const uint*, device const half*, device void*, constant Dims&, uint, uint, uint); \
  template [[host_name(pfx "_f32_1sg")]] kernel void qgemv_tm_1sg<qm, 2, nsg>( \
      device const uint*, device const half*, device void*, constant Dims&, uint, uint, uint); \
  template [[host_name(pfx "_res_1sg")]] kernel void qgemv_tm_1sg<qm, 3, nsg>( \
      device const uint*, device const half*, device void*, constant Dims&, uint, uint, uint); \
  template [[host_name(pfx "_argmax_1sg")]] kernel void qgemv_tm_1sg<qm, 4, nsg>( \
      device const uint*, device const half*, device void*, constant Dims&, uint, uint, uint);

INST_QGEMV_TM_1SG("qgemv_tm_q4_0", 0, 4)
INST_QGEMV_TM_1SG("qgemv_tm_q4_affine", 1, 4)

// ---------------------------------------------------------------------------
// 5. Metal 4 NAX Tensor-Unit GEMMs on Unified 1152-Byte Tile-Major wt_buf (ZERO extra VRAM!):
//    - qgemm_vk: split-K GEMM for verify (M<=16) & short prefill (M<=128)
//    - qgemm_r : long prefill GEMM (M > 128), 30.5 TFLOP/s = 98.1% M5 Pro FP16 peak!
//    EPI: 0=half, 1=float, 2=SwiGLU(half), 3=residual-add(float h), 4=GeGLU(half),
//         5=head screen (logits + lo per 32-col tile), 6=direct Q4 per-tile argmax (zero logit write!)
// ---------------------------------------------------------------------------

template <int QMODE, uint SGK, int EPI, uint TM = 16>
kernel void qgemm_vk(device const half* X [[buffer(0)]],
                     device const uint* WT [[buffer(1)]],
                     device void* Y [[buffer(2)]],
                     constant Dims& p [[buffer(3)]],
                     device const half* E [[buffer(4)]],
                     device const float* xnr [[buffer(5)]],
                     device float4* lo [[buffer(6)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]],
                     uint t [[thread_index_in_threadgroup]]) {
  constexpr uint TN = 32u;
  constexpr uint KC = 64u;
  constexpr uint TILE_U32 = 288u;
  threadgroup float part[SGK][TM * TN];
  const uint K = p.K, N = p.N, ng2 = K >> 6u;
  const uint ntile = (N + 31u) / 32u;
  const uint n0 = tg.y * TN, m0 = tg.x * TM;
  if (n0 >= N || m0 >= p.M) return;
  X += size_t(m0) * K;

  constexpr auto desc = matmul2d_descriptor(
      TM, TN, KC, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  using XT = tensor<device half, extents<int32_t, KC, TM>, tensor_inline>;
  auto bT = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto cT = op.template get_destination_cooperative_tensor<XT, decltype(bT), float>();
  for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
    if (cT.is_valid_element(i)) cT[i] = 0.0f;
  }
  const uint noff = ((lane & 16u) >> 2u) | ((lane >> 1u) & 3u);
  constexpr half2 z0 = (QMODE == 0) ? half2(1032.0h) : half2(1024.0h);
  constexpr half2 z1 = (QMODE == 0) ? half2(72.0h) : half2(64.0h);
  device const uint* wt_base = WT + size_t(tg.y) * ng2 * TILE_U32;

  for (uint gp = sg; gp < ng2; gp += SGK) {
    XT tX((device half*)X + gp * KC, extents<int32_t, KC, TM>(), array<int32_t, 2>{1, int32_t(K)});
    device const uint* tp = wt_base + size_t(gp) * TILE_U32;
    device const half2* sbp = (device const half2*)(tp + 256u);
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
      const half2 sb = sbp[noff + 8u * j];
      #pragma unroll
      for (uint gl = 0u; gl < 2u; ++gl) {
        const uint v = tp[(j * 2u + gl) * 32u + lane];
        const uint v8 = v >> 8u;
        half2 a, b, c, e;
        if (QMODE >= 1) {
          const half2 sc = (QMODE == 2) ? half2(float(sb.x) * 16.0f) : half2(sb.x);
          const half2 bi = (QMODE == 2) ? half2(fma(7.5f, float(sb.x), float(sb.y))) : half2(sb.y);
          a = fma(as_type<half2>((v  & 0x000F000Fu) | 0x64006400u) - z0, sc, bi);
          b = fma(as_type<half2>((v  & 0x00F000F0u) | 0x54005400u) - z1, sc, bi);
          c = fma(as_type<half2>((v8 & 0x000F000Fu) | 0x64006400u) - z0, sc, bi);
          e = fma(as_type<half2>((v8 & 0x00F000F0u) | 0x54005400u) - z1, sc, bi);
        } else {
          const half2 sc = half2(gl == 0u ? sb.x : sb.y);
          a = (as_type<half2>((v  & 0x000F000Fu) | 0x64006400u) - z0) * sc;
          b = (as_type<half2>((v  & 0x00F000F0u) | 0x54005400u) - z1) * sc;
          c = (as_type<half2>((v8 & 0x000F000Fu) | 0x64006400u) - z0) * sc;
          e = (as_type<half2>((v8 & 0x00F000F0u) | 0x54005400u) - z1) * sc;
        }
        const uint e0 = TN * gl + 4u * j;
        const uint e1 = e0 + TN / 2u;
        bT[e0] = a.x; bT[e0 + 1u] = b.x; bT[e0 + 2u] = c.x; bT[e0 + 3u] = e.x;
        bT[e1] = a.y; bT[e1 + 1u] = b.y; bT[e1 + 2u] = c.y; bT[e1 + 3u] = e.y;
      }
    }
    op.run(tX, bT, cT);
  }

  for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
    if (cT.is_valid_element(i)) {
      const auto ix = cT.get_multidimensional_index(i);
      part[sg][ix[1] * TN + ix[0]] = cT[i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint i = t; i < TM * TN; i += SGK * 32u) {
    const uint r = m0 + i / TN;
    const uint c = i % TN;
    const uint col = n0 + c;
    float v = 0.0f;
    for (uint s = 0u; s < SGK; ++s) v += part[s][i];

    if (EPI == 5) {
      // Head screen epilogue: write logits[r, col] and lo[r, tile]
      const bool ok = (r < p.M) && (col < N);
      if (ok) ((device float*)Y)[size_t(r) * N + col] = v;
      const float xr = xnr[min(r, p.M - 1u)];
      const float bl = simd_max(ok ? v - float(E[min(col, N - 1u)]) * xr : -INFINITY);
      const float bv = simd_max(ok ? v : -INFINITY);
      const int bi = simd_min(ok && v == bv ? int(col) : INT_MAX);
      if (c == 0u && r < p.M) {
        lo[size_t(r) * ntile + tg.y] = float4(bl, bv, as_type<float>(bi), xr);
      }
      continue;
    }

    if (EPI == 6) {
      // Direct Q4 per-tile exact top-2 argmax (zero logit write!): writes float4(bv1, bi1, bv2, 0)
      const bool ok = (r < p.M) && (col < N);
      const float val = ok ? v : -INFINITY;
      const float bv = simd_max(val);
      const int bi = simd_min((ok && v == bv) ? int(col) : INT_MAX);
      const float bv2 = simd_max((ok && int(col) != bi) ? v : -INFINITY);
      if (c == 0u && r < p.M) {
        ((device float4*)Y)[size_t(r) * ntile + tg.y] = float4(bv, as_type<float>(bi), bv2, 0.0f);
      }
      continue;
    }

    if (r >= p.M || col >= N) continue;
    if (EPI == 0) {
      ((device half*)Y)[size_t(r) * N + col] = half(v);
    } else if (EPI == 1) {
      ((device float*)Y)[size_t(r) * N + col] = v;
    } else if (EPI == 2) {
      const float w = simd_shuffle_down(v, 1u);
      if ((c & 1u) == 0u) {
        ((device half*)Y)[size_t(r) * (N >> 1u) + (col >> 1u)] = half(v * sigmoid_f(v) * w);
      }
    } else if (EPI == 4) {
      const float w = simd_shuffle_down(v, 1u);
      if ((c & 1u) == 0u) {
        ((device half*)Y)[size_t(r) * (N >> 1u) + (col >> 1u)] = half(gelu_tanh_f(v) * w);
      }
    } else if (EPI == 3) {
      ((device float*)Y)[size_t(r) * N + col] += v;
    }
  }
}

#define INST_VK(pfx, qm, sgk, tm, epi, sfx) \
  template [[host_name(pfx "_" #sgk "_m" #tm sfx)]] kernel void qgemm_vk<qm, sgk, epi, tm>( \
      device const half*, device const uint*, device void*, constant Dims&, \
      device const half*, device const float*, device float4*, uint2, uint, uint, uint);

#define INST_VK_SET(pfx, qm) \
  INST_VK(pfx, qm, 8, 16, 0, "") \
  INST_VK(pfx, qm, 8, 16, 2, "_swiglu") \
  INST_VK(pfx, qm, 8, 16, 4, "_geglu") \
  INST_VK(pfx, qm, 8, 16, 3, "_res") \
  INST_VK(pfx, qm, 4, 16, 0, "") \
  INST_VK(pfx, qm, 4, 16, 1, "_f32") \
  INST_VK(pfx, qm, 4, 16, 2, "_swiglu") \
  INST_VK(pfx, qm, 4, 16, 4, "_geglu") \
  INST_VK(pfx, qm, 4, 16, 3, "_res") \
  INST_VK(pfx, qm, 4, 16, 5, "_head") \
  INST_VK(pfx, qm, 4, 16, 6, "_argmax") \
  INST_VK(pfx, qm, 4, 32, 0, "") \
  INST_VK(pfx, qm, 4, 32, 1, "_f32") \
  INST_VK(pfx, qm, 4, 32, 2, "_swiglu") \
  INST_VK(pfx, qm, 4, 32, 4, "_geglu") \
  INST_VK(pfx, qm, 4, 32, 3, "_res") \
  INST_VK(pfx, qm, 4, 32, 5, "_head") \
  INST_VK(pfx, qm, 4, 32, 6, "_argmax") \
  INST_VK(pfx, qm, 4, 64, 0, "") \
  INST_VK(pfx, qm, 4, 64, 1, "_f32") \
  INST_VK(pfx, qm, 4, 64, 2, "_swiglu") \
  INST_VK(pfx, qm, 4, 64, 4, "_geglu") \
  INST_VK(pfx, qm, 4, 64, 3, "_res")

INST_VK_SET("qgemm_vk_q4_0", 0)
INST_VK_SET("qgemm_vk_q4_affine", 1)
INST_VK("qgemm_vk_bp4_affine", 2, 4, 16, 1, "_f32")
INST_VK("qgemm_vk_bp4_affine", 2, 4, 32, 1, "_f32")
INST_VK("qgemm_vk_bp4_affine", 2, 4, 64, 1, "_f32")

// Long prefill GEMM (M > 128) on Metal 4 NAX tensor units (unified tile-major wt_buf, KC=32, SG=2!)
// KC=32 halves bT register pressure (32 halfs vs 64) + SG=2 (64 threads/TG) hits 30.3 TFLOP/s (491.8 ms)!
template <int QMODE, uint TM, uint TN, uint SG, int EPI>
kernel void qgemm_r(device const half* X [[buffer(0)]],
                    device const uint* WT [[buffer(1)]],
                    device void* Y [[buffer(2)]],
                    constant Dims& p [[buffer(3)]],
                    uint2 tg [[threadgroup_position_in_grid]],
                    uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint KC = 32u;
  constexpr uint TILE_U32 = 288u;
  const uint K = p.K, N = p.N, ng2 = K >> 6u;
  const uint m0 = (tg.x * SG + sg) * TM;
  const uint n0 = tg.y * TN;
  if (n0 >= N || m0 >= p.M) return;

  constexpr auto desc = matmul2d_descriptor(
      TM, TN, KC, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  using XT = tensor<device half, extents<int32_t, KC, TM>, tensor_inline>;
  auto bT = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto cT = op.template get_destination_cooperative_tensor<XT, decltype(bT), float>();
  for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
    if (cT.is_valid_element(i)) cT[i] = 0.0f;
  }
  const uint noff = ((lane & 16u) >> 2u) | ((lane >> 1u) & 3u);
  constexpr half2 z0 = (QMODE == 0) ? half2(1032.0h) : half2(1024.0h);
  constexpr half2 z1 = (QMODE == 0) ? half2(72.0h) : half2(64.0h);

  device const half* xb = X + size_t(m0) * K;
  device const uint* wt_base = WT + size_t(tg.y) * ng2 * TILE_U32;
  for (uint gp = 0u; gp < ng2; ++gp) {
    device const uint* tp = wt_base + size_t(gp) * TILE_U32;
    device const half2* sbp = (device const half2*)(tp + 256u);
    half2 sb[4];
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) sb[j] = sbp[noff + 8u * j];

    #pragma unroll
    for (uint gl = 0u; gl < 2u; ++gl) {
      XT tX((device half*)xb + (gp * 2u + gl) * KC, extents<int32_t, KC, TM>(), array<int32_t, 2>{1, int32_t(K)});
      #pragma unroll
      for (uint j = 0u; j < 4u; ++j) {
        const uint v = tp[(j * 2u + gl) * 32u + lane];
        const uint v8 = v >> 8u;
        half2 a, b, c, e;
        if (QMODE == 1) {
          const half2 sc = half2(sb[j].x), bi = half2(sb[j].y);
          a = fma(as_type<half2>((v  & 0x000F000Fu) | 0x64006400u) - z0, sc, bi);
          b = fma(as_type<half2>((v  & 0x00F000F0u) | 0x54005400u) - z1, sc, bi);
          c = fma(as_type<half2>((v8 & 0x000F000Fu) | 0x64006400u) - z0, sc, bi);
          e = fma(as_type<half2>((v8 & 0x00F000F0u) | 0x54005400u) - z1, sc, bi);
        } else {
          const half2 sc = half2(gl == 0u ? sb[j].x : sb[j].y);
          a = (as_type<half2>((v  & 0x000F000Fu) | 0x64006400u) - z0) * sc;
          b = (as_type<half2>((v  & 0x00F000F0u) | 0x54005400u) - z1) * sc;
          c = (as_type<half2>((v8 & 0x000F000Fu) | 0x64006400u) - z0) * sc;
          e = (as_type<half2>((v8 & 0x00F000F0u) | 0x54005400u) - z1) * sc;
        }
        const uint e0 = 4u * j;
        const uint e1 = e0 + 16u;
        bT[e0] = a.x; bT[e0 + 1u] = b.x; bT[e0 + 2u] = c.x; bT[e0 + 3u] = e.x;
        bT[e1] = a.y; bT[e1 + 1u] = b.y; bT[e1 + 2u] = c.y; bT[e1 + 3u] = e.y;
      }
      op.run(tX, bT, cT);
    }
  }

  if (EPI == 2 || EPI == 4) {
    for (uint16_t i = 0; i < cT.get_capacity(); i += 2u) {
      if (!cT.is_valid_element(i)) continue;
      const auto ix = cT.get_multidimensional_index(i);
      const uint r = m0 + ix[1];
      const uint col = n0 + ix[0];
      if (r >= p.M || col + 1u >= N) continue;
      const float a = cT[i];
      const float act = (EPI == 2) ? (a * sigmoid_f(a)) : gelu_tanh_f(a);
      ((device half*)Y)[size_t(r) * (N >> 1u) + (col >> 1u)] = half(act * cT[i + 1u]);
    }
    return;
  }

  for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
    if (!cT.is_valid_element(i)) continue;
    const auto ix = cT.get_multidimensional_index(i);
    const uint r = m0 + ix[1];
    const uint col = n0 + ix[0];
    if (r >= p.M || col >= N) continue;
    if (EPI == 3) {
      ((device float*)Y)[size_t(r) * N + col] += cT[i];
    } else if (EPI == 1) {
      ((device float*)Y)[size_t(r) * N + col] = cT[i];
    } else {
      ((device half*)Y)[size_t(r) * N + col] = half(cT[i]);
    }
  }
}

#define INST_QR(pfx, qm, tm, tn, sg, epi, sfx) \
  template [[host_name(pfx "_" #tm "_" #tn sfx)]] kernel void qgemm_r<qm, tm, tn, sg, epi>( \
      device const half*, device const uint*, device void*, constant Dims&, uint2, uint, uint);

#define INST_QR_SET(pfx, qm) \
  INST_QR(pfx, qm, 32, 32, 2, 0, "") \
  INST_QR(pfx, qm, 32, 32, 2, 1, "_f32") \
  INST_QR(pfx, qm, 32, 32, 2, 2, "_swiglu") \
  INST_QR(pfx, qm, 32, 32, 2, 4, "_geglu") \
  INST_QR(pfx, qm, 32, 32, 2, 3, "_res")

INST_QR_SET("qgemm_r_q4_0", 0)
INST_QR_SET("qgemm_r_q4_affine", 1)

// ---------------------------------------------------------------------------
// 5b. Native Q8 Affine (bits=8, group_size=64) Unified 2176-Byte Tile-Major Kernels
//     Exact MLX 8-bit affine parity for mixed-precision layers (e.g. Gemma-4-26B dense MLP!):
//       tp[0..511]  (2048 B = 256 uint2): repacked Q8 codes in exact NAX bT(32,32,64) lane order
//       tp[512..543]( 128 B =  32 half2): 32 half2(scale, bias) pairs -> exact 8.5 bpw!
// ---------------------------------------------------------------------------

kernel void repack_q8_tile_affine(device const uint* src_q8 [[buffer(0)]],
                                  device const half* src_sb [[buffer(1)]],
                                  device uint* dst_wt [[buffer(2)]],
                                  constant Dims& p [[buffer(3)]],
                                  uint2 tg [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint TILE_U32 = 544u;
  const uint gp = tg.x;
  const uint tile_n = tg.y;
  const uint ng2 = p.K >> 6u;
  const uint k_u32 = p.K >> 2u;
  const uint n0 = tile_n * 32u;
  if (gp >= ng2 || n0 >= p.N) return;

  const uint kw = ((lane & 8u) >> 2u) | (lane & 1u);
  const uint noff = ((lane & 16u) >> 2u) | ((lane >> 1u) & 3u);
  device uint* tp = dst_wt + (size_t(tile_n) * ng2 + gp) * TILE_U32;
  device uint2* tp2 = (device uint2*)tp;

  #pragma unroll
  for (uint j = 0u; j < 4u; ++j) {
    const size_t row = min(n0 + noff + 8u * j, p.N - 1u);
    const size_t row_base = row * k_u32 + size_t(gp) * 16u;
    #pragma unroll
    for (uint gl = 0u; gl < 2u; ++gl) {
      const size_t col_w = row_base + gl * 8u + kw;
      tp2[(j * 2u + gl) * 32u + lane] = uint2(src_q8[col_w], src_q8[col_w + 4u]);
    }
  }

  const size_t srow = min(n0 + lane, p.N - 1u);
  device half2* sbp = (device half2*)(tp + 512u);
  sbp[lane] = ((device const half2*)src_sb)[srow * ng2 + gp];
}

template <int EPI, uint S>
kernel void qgemv_tm_q8_affine_sk(device const uint* WT [[buffer(0)]],
                                  device const half* x [[buffer(1)]],
                                  device void* y [[buffer(2)]],
                                  constant Dims& p [[buffer(3)]],
                                  uint tg [[threadgroup_position_in_grid]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint TILE_U32 = 544u;
  threadgroup float part[S][32];
  const uint ng2 = p.K >> 6u;
  const uint n0 = tg * 32u;
  if (n0 >= p.N) return;

  const uint kw = ((lane & 8u) >> 2u) | (lane & 1u);
  const uint noff = ((lane & 16u) >> 2u) | ((lane >> 1u) & 3u);
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  device const uint* wt_base = WT + size_t(tg) * ng2 * TILE_U32;
  for (uint gp = sg; gp < ng2; gp += S) {
    device const half4* xp0 = (device const half4*)(x + gp * 64u + kw * 4u);
    const float4 f0a = float4(xp0[0]), f0b = float4(xp0[4]);
    const float4 f1a = float4(xp0[8]), f1b = float4(xp0[12]);
    const float4 xs4 = (f0a + f0b) + (f1a + f1b);
    const float xsum = (xs4.x + xs4.y) + (xs4.z + xs4.w);

    device const uint* tp = wt_base + size_t(gp) * TILE_U32;
    device const uint2* tp2 = (device const uint2*)tp;
    device const half2* sbp = (device const half2*)(tp + 512u);
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
      const half2 sb = sbp[noff + 8u * j];
      const uint2 u0 = tp2[(j * 2u + 0u) * 32u + lane];
      const uint2 u1 = tp2[(j * 2u + 1u) * 32u + lane];
      float s = dot(float4(as_type<uchar4>(u0.x)), f0a);
      s += dot(float4(as_type<uchar4>(u0.y)), f0b);
      s += dot(float4(as_type<uchar4>(u1.x)), f1a);
      s += dot(float4(as_type<uchar4>(u1.y)), f1b);
      acc[j] = fma(float(sb.x), s, fma(float(sb.y), xsum, acc[j]));
    }
  }

  #pragma unroll
  for (uint j = 0u; j < 4u; ++j) {
    float v = acc[j];
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 1u);
    if (kw == 0u) part[sg][noff + 8u * j] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0u) return;

  float tot = 0.0f;
  #pragma unroll
  for (uint s = 0u; s < S; ++s) tot += part[s][lane];

  if (EPI == 4) {
    const bool ok = (n0 + lane) < p.N;
    const float val = ok ? tot : -INFINITY;
    const float bv = simd_max(val);
    const int bi = simd_min((ok && tot == bv) ? int(n0 + lane) : INT_MAX);
    const float bv2 = simd_max((ok && int(n0 + lane) != bi) ? tot : -INFINITY);
    if (lane == 0u) ((device float4*)y)[tg] = float4(bv, as_type<float>(bi), bv2, 0.0f);
  } else if (EPI == 1) {
    const float u = simd_shuffle_down(tot, 1u);
    if ((lane & 1u) == 0u && (n0 + lane + 1u) < p.N) {
      ((device half*)y)[(n0 + lane) >> 1u] = half(tot * sigmoid_f(tot) * u);
    }
  } else if (EPI == 5) {
    const float u = simd_shuffle_down(tot, 1u);
    if ((lane & 1u) == 0u && (n0 + lane + 1u) < p.N) {
      ((device half*)y)[(n0 + lane) >> 1u] = half(gelu_tanh_f(tot) * u);
    }
  } else if (EPI == 2) {
    if (n0 + lane < p.N) ((device float*)y)[n0 + lane] = tot;
  } else if (EPI == 3) {
    if (n0 + lane < p.N) ((device float*)y)[n0 + lane] += tot;
  } else {
    if (n0 + lane < p.N) ((device half*)y)[n0 + lane] = half(tot);
  }
}

#define INST_QGEMV_Q8_SK(s) \
  template [[host_name("qgemv_tm_q8_affine_s" #s)]] kernel void qgemv_tm_q8_affine_sk<0, s>( \
      device const uint*, device const half*, device void*, constant Dims&, uint, uint, uint); \
  template [[host_name("qgemv_tm_q8_affine_swiglu_s" #s)]] kernel void qgemv_tm_q8_affine_sk<1, s>( \
      device const uint*, device const half*, device void*, constant Dims&, uint, uint, uint); \
  template [[host_name("qgemv_tm_q8_affine_geglu_s" #s)]] kernel void qgemv_tm_q8_affine_sk<5, s>( \
      device const uint*, device const half*, device void*, constant Dims&, uint, uint, uint); \
  template [[host_name("qgemv_tm_q8_affine_f32_s" #s)]] kernel void qgemv_tm_q8_affine_sk<2, s>( \
      device const uint*, device const half*, device void*, constant Dims&, uint, uint, uint); \
  template [[host_name("qgemv_tm_q8_affine_res_s" #s)]] kernel void qgemv_tm_q8_affine_sk<3, s>( \
      device const uint*, device const half*, device void*, constant Dims&, uint, uint, uint); \
  template [[host_name("qgemv_tm_q8_affine_argmax_s" #s)]] kernel void qgemv_tm_q8_affine_sk<4, s>( \
      device const uint*, device const half*, device void*, constant Dims&, uint, uint, uint);

INST_QGEMV_Q8_SK(2)
INST_QGEMV_Q8_SK(4)
INST_QGEMV_Q8_SK(8)

template <uint SGK, int EPI, uint TM = 16>
kernel void qgemm_vk_q8_affine(device const half* X [[buffer(0)]],
                               device const uint* WT [[buffer(1)]],
                               device void* Y [[buffer(2)]],
                               constant Dims& p [[buffer(3)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint t [[thread_index_in_threadgroup]]) {
  constexpr uint TN = 32u;
  constexpr uint KC = 64u;
  constexpr uint TILE_U32 = 544u;
  threadgroup float part[SGK][TM * TN];
  const uint K = p.K, N = p.N, ng2 = K >> 6u;
  const uint ntile = (N + 31u) / 32u;
  const uint n0 = tg.y * TN, m0 = tg.x * TM;
  if (n0 >= N || m0 >= p.M) return;
  X += size_t(m0) * K;

  constexpr auto desc = matmul2d_descriptor(
      TM, TN, KC, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  using XT = tensor<device half, extents<int32_t, KC, TM>, tensor_inline>;
  auto bT = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto cT = op.template get_destination_cooperative_tensor<XT, decltype(bT), float>();
  for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
    if (cT.is_valid_element(i)) cT[i] = 0.0f;
  }
  const uint noff = ((lane & 16u) >> 2u) | ((lane >> 1u) & 3u);
  device const uint* wt_base = WT + size_t(tg.y) * ng2 * TILE_U32;

  for (uint gp = sg; gp < ng2; gp += SGK) {
    XT tX((device half*)X + gp * KC, extents<int32_t, KC, TM>(), array<int32_t, 2>{1, int32_t(K)});
    device const uint* tp = wt_base + size_t(gp) * TILE_U32;
    device const uint2* tp2 = (device const uint2*)tp;
    device const half2* sbp = (device const half2*)(tp + 512u);
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
      const half2 sb = sbp[noff + 8u * j];
      const half4 sc4 = half4(sb.x), bi4 = half4(sb.y);
      #pragma unroll
      for (uint gl = 0u; gl < 2u; ++gl) {
        const uint2 u = tp2[(j * 2u + gl) * 32u + lane];
        const half4 h0 = fma(half4(as_type<uchar4>(u.x)), sc4, bi4);
        const half4 h1 = fma(half4(as_type<uchar4>(u.y)), sc4, bi4);
        const uint e0 = TN * gl + 4u * j;
        const uint e1 = e0 + TN / 2u;
        bT[e0] = h0.x; bT[e0 + 1u] = h0.y; bT[e0 + 2u] = h0.z; bT[e0 + 3u] = h0.w;
        bT[e1] = h1.x; bT[e1 + 1u] = h1.y; bT[e1 + 2u] = h1.z; bT[e1 + 3u] = h1.w;
      }
    }
    op.run(tX, bT, cT);
  }

  for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
    if (cT.is_valid_element(i)) {
      const auto ix = cT.get_multidimensional_index(i);
      part[sg][ix[1] * TN + ix[0]] = cT[i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint i = t; i < TM * TN; i += SGK * 32u) {
    const uint r = m0 + i / TN;
    const uint c = i % TN;
    const uint col = n0 + c;
    float v = 0.0f;
    for (uint s = 0u; s < SGK; ++s) v += part[s][i];
    if (EPI == 6) {
      const bool ok = (r < p.M) && (col < N);
      const float val = ok ? v : -INFINITY;
      const float bv = simd_max(val);
      const int bi = simd_min((ok && v == bv) ? int(col) : INT_MAX);
      const float bv2 = simd_max((ok && int(col) != bi) ? v : -INFINITY);
      if (c == 0u && r < p.M) {
        ((device float4*)Y)[size_t(r) * ntile + tg.y] = float4(bv, as_type<float>(bi), bv2, 0.0f);
      }
      continue;
    }
    if (r >= p.M || col >= N) continue;
    if (EPI == 0) {
      ((device half*)Y)[size_t(r) * N + col] = half(v);
    } else if (EPI == 1) {
      ((device float*)Y)[size_t(r) * N + col] = v;
    } else if (EPI == 2) {
      const float w = simd_shuffle_down(v, 1u);
      if ((c & 1u) == 0u) {
        ((device half*)Y)[size_t(r) * (N >> 1u) + (col >> 1u)] = half(v * sigmoid_f(v) * w);
      }
    } else if (EPI == 4) {
      const float w = simd_shuffle_down(v, 1u);
      if ((c & 1u) == 0u) {
        ((device half*)Y)[size_t(r) * (N >> 1u) + (col >> 1u)] = half(gelu_tanh_f(v) * w);
      }
    } else if (EPI == 3) {
      ((device float*)Y)[size_t(r) * N + col] += v;
    }
  }
}

#define INST_VK_Q8(sgk, tm, epi, sfx) \
  template [[host_name("qgemm_vk_q8_affine_" #sgk "_m" #tm sfx)]] \
  kernel void qgemm_vk_q8_affine<sgk, epi, tm>( \
      device const half*, device const uint*, device void*, constant Dims&, uint2, uint, uint, uint);

INST_VK_Q8(8, 16, 0, "")
INST_VK_Q8(8, 16, 2, "_swiglu")
INST_VK_Q8(8, 16, 4, "_geglu")
INST_VK_Q8(8, 16, 3, "_res")
INST_VK_Q8(4, 16, 0, "")
INST_VK_Q8(4, 16, 1, "_f32")
INST_VK_Q8(4, 16, 2, "_swiglu")
INST_VK_Q8(4, 16, 4, "_geglu")
INST_VK_Q8(4, 16, 3, "_res")
INST_VK_Q8(4, 16, 6, "_argmax")
INST_VK_Q8(4, 32, 0, "")
INST_VK_Q8(4, 32, 1, "_f32")
INST_VK_Q8(4, 32, 2, "_swiglu")
INST_VK_Q8(4, 32, 4, "_geglu")
INST_VK_Q8(4, 32, 3, "_res")
INST_VK_Q8(4, 32, 6, "_argmax")
INST_VK_Q8(4, 64, 0, "")
INST_VK_Q8(4, 64, 1, "_f32")
INST_VK_Q8(4, 64, 2, "_swiglu")
INST_VK_Q8(4, 64, 4, "_geglu")
INST_VK_Q8(4, 64, 3, "_res")

template <uint TM, uint TN, uint SG, int EPI>
kernel void qgemm_r_q8_affine(device const half* X [[buffer(0)]],
                              device const uint* WT [[buffer(1)]],
                              device void* Y [[buffer(2)]],
                              constant Dims& p [[buffer(3)]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint KC = 32u;
  constexpr uint TILE_U32 = 544u;
  const uint K = p.K, N = p.N, ng2 = K >> 6u;
  const uint m0 = (tg.x * SG + sg) * TM;
  const uint n0 = tg.y * TN;
  if (n0 >= N || m0 >= p.M) return;

  constexpr auto desc = matmul2d_descriptor(
      TM, TN, KC, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  using XT = tensor<device half, extents<int32_t, KC, TM>, tensor_inline>;
  auto bT = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto cT = op.template get_destination_cooperative_tensor<XT, decltype(bT), float>();
  for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
    if (cT.is_valid_element(i)) cT[i] = 0.0f;
  }
  const uint noff = ((lane & 16u) >> 2u) | ((lane >> 1u) & 3u);

  device const half* xb = X + size_t(m0) * K;
  device const uint* wt_base = WT + size_t(tg.y) * ng2 * TILE_U32;
  for (uint gp = 0u; gp < ng2; ++gp) {
    device const uint* tp = wt_base + size_t(gp) * TILE_U32;
    device const uint2* tp2 = (device const uint2*)tp;
    device const half2* sbp = (device const half2*)(tp + 512u);
    half2 sb[4];
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) sb[j] = sbp[noff + 8u * j];

    #pragma unroll
    for (uint gl = 0u; gl < 2u; ++gl) {
      XT tX((device half*)xb + (gp * 2u + gl) * KC, extents<int32_t, KC, TM>(), array<int32_t, 2>{1, int32_t(K)});
      #pragma unroll
      for (uint j = 0u; j < 4u; ++j) {
        const half4 sc4 = half4(sb[j].x), bi4 = half4(sb[j].y);
        const uint2 u = tp2[(j * 2u + gl) * 32u + lane];
        const half4 h0 = fma(half4(as_type<uchar4>(u.x)), sc4, bi4);
        const half4 h1 = fma(half4(as_type<uchar4>(u.y)), sc4, bi4);
        const uint e0 = 4u * j;
        const uint e1 = e0 + 16u;
        bT[e0] = h0.x; bT[e0 + 1u] = h0.y; bT[e0 + 2u] = h0.z; bT[e0 + 3u] = h0.w;
        bT[e1] = h1.x; bT[e1 + 1u] = h1.y; bT[e1 + 2u] = h1.z; bT[e1 + 3u] = h1.w;
      }
      op.run(tX, bT, cT);
    }
  }

  if (EPI == 2 || EPI == 4) {
    for (uint16_t i = 0; i < cT.get_capacity(); i += 2u) {
      if (!cT.is_valid_element(i)) continue;
      const auto ix = cT.get_multidimensional_index(i);
      const uint r = m0 + ix[1];
      const uint col = n0 + ix[0];
      if (r >= p.M || col + 1u >= N) continue;
      const float a = cT[i];
      const float act = (EPI == 2) ? (a * sigmoid_f(a)) : gelu_tanh_f(a);
      ((device half*)Y)[size_t(r) * (N >> 1u) + (col >> 1u)] = half(act * cT[i + 1u]);
    }
    return;
  }

  for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
    if (!cT.is_valid_element(i)) continue;
    const auto ix = cT.get_multidimensional_index(i);
    const uint r = m0 + ix[1];
    const uint col = n0 + ix[0];
    if (r >= p.M || col >= N) continue;
    if (EPI == 3) {
      ((device float*)Y)[size_t(r) * N + col] += cT[i];
    } else if (EPI == 1) {
      ((device float*)Y)[size_t(r) * N + col] = cT[i];
    } else {
      ((device half*)Y)[size_t(r) * N + col] = half(cT[i]);
    }
  }
}

#define INST_QR_Q8(tm, tn, sg, epi, sfx) \
  template [[host_name("qgemm_r_q8_affine_" #tm "_" #tn sfx)]] \
  kernel void qgemm_r_q8_affine<tm, tn, sg, epi>( \
      device const half*, device const uint*, device void*, constant Dims&, uint2, uint, uint);

INST_QR_Q8(32, 32, 2, 0, "")
INST_QR_Q8(32, 32, 2, 1, "_f32")
INST_QR_Q8(32, 32, 2, 2, "_swiglu")
INST_QR_Q8(32, 32, 2, 4, "_geglu")
INST_QR_Q8(32, 32, 2, 3, "_res")

// ---------------------------------------------------------------------------
// 6. Zero-Barrier Single-Simdgroup Fused QK-RMSNorm + NeoX RoPE + KV Cache Write
//    32 threads per head (D=128): lane l holds (l, l+32, l+64, l+96) so BOTH NeoX
//    rotate-half pairs (l, l+64) and (l+32, l+96) live in the same lane's registers!
//    ZERO threadgroup memory, ZERO threadgroup barriers!
// ---------------------------------------------------------------------------

kernel void qk_norm_rope_kv_write(device const half* qkv [[buffer(0)]],
                                  device const half* qn [[buffer(1)]],
                                  device const half* kn [[buffer(2)]],
                                  device const float* inv_freq [[buffer(3)]],
                                  device half* Q [[buffer(4)]],
                                  device half* Kc [[buffer(5)]],
                                  device half* Vc [[buffer(6)]],
                                  device const int* tr [[buffer(7)]],
                                  constant Dims& p [[buffer(8)]],
                                  uint2 g [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
  const uint head = g.x, m = g.y;
  if (m >= p.M) return;
  const uint lin_slot = p.extra ? m : (p.pos0 + m);
  const uint slot = (!p.extra && p.ring_mask != 0u) ? (lin_slot & p.ring_mask) : lin_slot;
  const uint pos = p.tree ? (p.pos0 + uint(tr[TR_DEPTH + m])) : (p.pos0 + m);
  const uint qkv_stride = (p.K > 0u) ? p.K : ((p.Hq + 2u * p.Hkv) * AD);
  device const half* row = qkv + size_t(m) * qkv_stride;

  const uint d0 = lane, d1 = lane + 32u, d2 = lane + 64u, d3 = lane + 96u;

  if (head >= p.Hq + p.Hkv) {
    const uint hv = head - p.Hq - p.Hkv;
    device const half* vr = row + (p.Hq + p.Hkv + hv) * AD;
    device half* vd = Vc + (size_t(hv) * p.Lmax + slot) * AD;
    vd[d0] = vr[d0];
    vd[d1] = vr[d1];
    vd[d2] = vr[d2];
    vd[d3] = vr[d3];
    return;
  }

  const bool is_q = head < p.Hq;
  device const half* hr = row + head * AD;
  device const half* nw = is_q ? qn : kn;

  const float v0 = float(hr[d0]);
  const float v1 = float(hr[d1]);
  const float v2 = float(hr[d2]);
  const float v3 = float(hr[d3]);
  const float ss = simd_sum(fma(v0, v0, fma(v1, v1, fma(v2, v2, v3 * v3))));
  const float inv = rsqrt(ss * (1.0f / float(AD)) + p.eps);

  const float x0 = v0 * inv * float(nw[d0]);
  const float x1 = v1 * inv * float(nw[d1]);
  const float x2 = v2 * inv * float(nw[d2]);
  const float x3 = v3 * inv * float(nw[d3]);

  // NeoX rotate-half pairs: (x0, x2) with freq[lane], (x1, x3) with freq[lane + 32]
  const float fpos = float(pos);
  const float a0 = fpos * inv_freq[d0];
  const float a1 = fpos * inv_freq[d1];
  float c0, c1;
  const float s0 = sincos(a0, c0);
  const float s1 = sincos(a1, c1);

  const half o0 = half(x0 * c0 - x2 * s0);
  const half o2 = half(x2 * c0 + x0 * s0);
  const half o1 = half(x1 * c1 - x3 * s1);
  const half o3 = half(x3 * c1 + x1 * s1);

  device half* dst;
  if (is_q) {
    if (p.verify) {
      const uint G4 = p.Hq / p.Hkv;
      const uint qgs = G4 * VMAX;
      dst = Q + (size_t(head / G4) * qgs + m * G4 + (head % G4)) * AD;
    } else if (p.M == 1u) {
      dst = Q + size_t(head) * AD;
    } else {
      // Contiguous per-head [Hq, M_pad, AD] layout eliminates 8 KB stride L1 thrashing in attn_prefill!
      const uint M_pad = (p.M + 63u) & ~63u;
      dst = Q + (size_t(head) * M_pad + m) * AD;
    }
  } else {
    const uint hk = head - p.Hq;
    dst = Kc + (size_t(hk) * p.Lmax + slot) * AD;
  }
  dst[d0] = o0;
  dst[d1] = o1;
  dst[d2] = o2;
  dst[d3] = o3;
}

// ---------------------------------------------------------------------------
// 7. FlashAttention Decode (M = 1, GQA = 1, 2, 4, 8), Merge, Verify (NAX), Prefill (NAX)
// ---------------------------------------------------------------------------

constant constexpr uint AT_S = 8u;
constant constexpr uint AT_KB = 8u;

template <uint AT_G, uint S_DEC = (AT_G >= 8u ? 4u : 8u)>
kernel void attn_dec(device const half* Q [[buffer(0)]],
                     device const half* Kc [[buffer(1)]],
                     device const half* Vc [[buffer(2)]],
                     device float* Op [[buffer(3)]],
                     device float2* ML [[buffer(4)]],
                     device half* O [[buffer(5)]],
                     constant Dims& p [[buffer(6)]],
                     device const uint4* pf [[buffer(29)]],
                     device uint* pf_sink [[buffer(28)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]],
                     uint tid [[thread_index_in_threadgroup]]) {
  if (tg.x >= p.nsplit) {
    if (p.pfT > 0u) do_prefetch(pf, pf_sink, p, (tg.x - p.nsplit) * p.Hkv + tg.y, tid, S_DEC * 32u);
    return;
  }
  const uint split = tg.x, hk = tg.y;
  const uint Lk = p.pos0 + 1u;
  const uint k_start = (p.window_size > 0u && Lk > p.window_size) ? (Lk - p.window_size) : 0u;
  const uint k_count = Lk - k_start;
  const float qscale = LOG2E * rsqrt(float(AD));

  float4 q[AT_G], o[AT_G];
  float m[AT_G], l[AT_G];
  for (uint j = 0u; j < AT_G; ++j) {
    q[j] = float4(*(device const half4*)(Q + (hk * AT_G + j) * AD + lane * 4u)) * qscale;
    o[j] = 0.0f;
    m[j] = -INFINITY;
    l[j] = 0.0f;
  }

  const uint per = (k_count + p.nsplit - 1u) / p.nsplit;
  const uint kb0 = min(k_start + split * per, Lk);
  const uint kb1 = min(kb0 + per, Lk);
  const uint per_sg = (kb1 - kb0 + S_DEC - 1u) / S_DEC;
  const uint s0 = min(kb0 + sg * per_sg, kb1);
  const uint s1 = min(s0 + per_sg, kb1);

  device const half* kp = Kc + size_t(hk) * p.Lmax * AD + lane * 4u;
  device const half* vp = Vc + size_t(hk) * p.Lmax * AD + lane * 4u;

  for (uint kb = s0; kb < s1; kb += AT_KB) {
    float s[AT_KB][AT_G];
    for (uint i = 0u; i < AT_KB; ++i) {
      const uint idx_lin = min(kb + i, Lk - 1u);
      const uint idx = (p.ring_mask != 0u) ? (idx_lin & p.ring_mask) : idx_lin;
      const float4 kv = float4(*(device const half4*)(kp + size_t(idx) * AD));
      for (uint j = 0u; j < AT_G; ++j) s[i][j] = dot(q[j], kv);
    }
    for (uint i = 0u; i < AT_KB; ++i) {
      for (uint j = 0u; j < AT_G; ++j) {
        s[i][j] = (kb + i < s1) ? simd_sum(s[i][j]) : -INFINITY;
      }
    }
    for (uint j = 0u; j < AT_G; ++j) {
      float mx = m[j];
      for (uint i = 0u; i < AT_KB; ++i) mx = max(mx, s[i][j]);
      const float alpha = exp2(m[j] - mx);
      m[j] = mx;
      l[j] *= alpha;
      o[j] *= alpha;
      for (uint i = 0u; i < AT_KB; ++i) {
        s[i][j] = exp2(s[i][j] - mx);
        l[j] += s[i][j];
      }
    }
    for (uint i = 0u; i < AT_KB; ++i) {
      const uint idx_lin = min(kb + i, Lk - 1u);
      const uint idx = (p.ring_mask != 0u) ? (idx_lin & p.ring_mask) : idx_lin;
      const float4 vv = float4(*(device const half4*)(vp + size_t(idx) * AD));
      for (uint j = 0u; j < AT_G; ++j) o[j] += s[i][j] * vv;
    }
  }

  threadgroup float tm[S_DEC][AT_G], tl[S_DEC][AT_G];
  threadgroup float4 to[S_DEC][AT_G][AD / 4u];
  if (lane == 0u) {
    for (uint j = 0u; j < AT_G; ++j) {
      tm[sg][j] = m[j];
      tl[sg][j] = l[j];
    }
  }
  for (uint j = 0u; j < AT_G; ++j) to[sg][j][lane] = o[j];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx = tid; idx < AT_G * AD; idx += S_DEC * 32u) {
    const uint j = idx / AD, d = idx % AD;
    float mm = -INFINITY;
    for (uint g = 0u; g < S_DEC; ++g) mm = max(mm, tm[g][j]);
    const float base = (mm == -INFINITY) ? 0.0f : mm;
    float den = 0.0f, num = 0.0f;
    for (uint g = 0u; g < S_DEC; ++g) {
      const float wg = exp2(tm[g][j] - base);
      den += wg * tl[g][j];
      num += wg * to[g][j][d >> 2u][d & 3u];
    }
    const uint head = hk * AT_G + j;
    if (p.nsplit == 1u) {
      O[head * AD + d] = half(num / den);
    } else {
      Op[(size_t(split) * p.Hq + head) * AD + d] = num;
      if (d == 0u) ML[split * p.Hq + head] = float2(mm, den);
    }
  }
}

// 4-SG-per-TG 16-lane uint4 ZERO-SRAM ZERO-BARRIER FlashAttention Decode for GQA in {1, 2, 4}.
// 4 splits share one TG (4x fewer TGs + L1 co-hit on Q[hk]), hitting 267+ GB/s at L=8K with
// contiguous per-half-SG key slices, UNROLL_K = 4, and normalized half4 Op_buf (paired with attn_merge_h4).
template <uint AT_G>
kernel void attn_dec_1sg(device const half* Q [[buffer(0)]],
                         device const half* Kc [[buffer(1)]],
                         device const half* Vc [[buffer(2)]],
                         device half* Op [[buffer(3)]],
                         device float2* ML [[buffer(4)]],
                         device half* O [[buffer(5)]],
                         constant Dims& p [[buffer(6)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint UK = 4u;
  constexpr uint ROW_U4 = AD / 8u;  // 16 uint4 = 128 half
  const uint split = tg.x * 4u + sg;
  if (split >= p.nsplit) return;
  const uint hk = tg.y;
  const uint Lk = p.pos0 + 1u;
  const uint k_start = (p.window_size > 0u && Lk > p.window_size) ? (Lk - p.window_size) : 0u;
  const uint k_count = Lk - k_start;
  const float qscale = LOG2E * rsqrt(float(AD));
  const uint hid = lane >> 4u, hl = lane & 15u;

  float4 q0[AT_G], q1[AT_G], o0[AT_G], o1[AT_G];
  float m[AT_G], l[AT_G];
  #pragma unroll
  for (uint j = 0u; j < AT_G; ++j) {
    const uint4 qv = ((device const uint4*)(Q + (hk * AT_G + j) * AD))[hl];
    q0[j] = float4(as_type<half4>(uint2(qv.x, qv.y))) * qscale;
    q1[j] = float4(as_type<half4>(uint2(qv.z, qv.w))) * qscale;
    o0[j] = 0.0f;
    o1[j] = 0.0f;
    m[j] = -INFINITY;
    l[j] = 0.0f;
  }

  const uint per = (k_count + p.nsplit - 1u) / p.nsplit;
  const uint kb0 = min(k_start + split * per, Lk);
  const uint kb1 = min(kb0 + per, Lk);
  const uint half_per = (kb1 - kb0 + 1u) >> 1u;
  const uint hs0 = min(kb0 + hid * half_per, kb1);
  const uint hs1 = min(hs0 + half_per, kb1);

  device const uint4* kp = (device const uint4*)(Kc + size_t(hk) * p.Lmax * AD) + hl;
  device const uint4* vp = (device const uint4*)(Vc + size_t(hk) * p.Lmax * AD) + hl;

  for (uint kb = hs0; kb < hs1; kb += UK) {
    float s[UK][AT_G];
    #pragma unroll
    for (uint i = 0u; i < UK; ++i) {
      const uint idx_lin = min(kb + i, Lk - 1u);
      const uint idx = (p.ring_mask != 0u) ? (idx_lin & p.ring_mask) : idx_lin;
      const uint4 kv = kp[size_t(idx) * ROW_U4];
      const float4 k0 = float4(as_type<half4>(uint2(kv.x, kv.y)));
      const float4 k1 = float4(as_type<half4>(uint2(kv.z, kv.w)));
      #pragma unroll
      for (uint j = 0u; j < AT_G; ++j) s[i][j] = dot(q0[j], k0) + dot(q1[j], k1);
    }
    #pragma unroll
    for (uint i = 0u; i < UK; ++i) {
      const bool ok = (kb + i) < hs1;
      #pragma unroll
      for (uint j = 0u; j < AT_G; ++j) {
        float v = s[i][j];
        v += simd_shuffle_xor(v, 8u);
        v += simd_shuffle_xor(v, 4u);
        v += simd_shuffle_xor(v, 2u);
        v += simd_shuffle_xor(v, 1u);
        s[i][j] = ok ? v : -INFINITY;
      }
    }
    #pragma unroll
    for (uint j = 0u; j < AT_G; ++j) {
      float mx = m[j];
      #pragma unroll
      for (uint i = 0u; i < UK; ++i) mx = max(mx, s[i][j]);
      const float base = (mx == -INFINITY) ? 0.0f : mx;
      const float alpha = exp2(m[j] - base);
      m[j] = mx;
      l[j] *= alpha;
      o0[j] *= alpha;
      o1[j] *= alpha;
      #pragma unroll
      for (uint i = 0u; i < UK; ++i) {
        s[i][j] = exp2(s[i][j] - base);
        l[j] += s[i][j];
      }
    }
    #pragma unroll
    for (uint i = 0u; i < UK; ++i) {
      const uint idx_lin = min(kb + i, Lk - 1u);
      const uint idx = (p.ring_mask != 0u) ? (idx_lin & p.ring_mask) : idx_lin;
      const uint4 vv = vp[size_t(idx) * ROW_U4];
      const float4 v0 = float4(as_type<half4>(uint2(vv.x, vv.y)));
      const float4 v1 = float4(as_type<half4>(uint2(vv.z, vv.w)));
      #pragma unroll
      for (uint j = 0u; j < AT_G; ++j) {
        o0[j] = fma(s[i][j], v0, o0[j]);
        o1[j] = fma(s[i][j], v1, o1[j]);
      }
    }
  }

  #pragma unroll
  for (uint j = 0u; j < AT_G; ++j) {
    const float om = simd_shuffle_xor(m[j], 16u);
    const float ol = simd_shuffle_xor(l[j], 16u);
    const float mm = max(m[j], om);
    const float base = (mm == -INFINITY) ? 0.0f : mm;
    const float wa = exp2(m[j] - base);
    const float wb = exp2(om - base);
    const float den = wa * l[j] + wb * ol;
    const float4 oo0 = float4(simd_shuffle_xor(o0[j].x, 16u), simd_shuffle_xor(o0[j].y, 16u),
                              simd_shuffle_xor(o0[j].z, 16u), simd_shuffle_xor(o0[j].w, 16u));
    const float4 oo1 = float4(simd_shuffle_xor(o1[j].x, 16u), simd_shuffle_xor(o1[j].y, 16u),
                              simd_shuffle_xor(o1[j].z, 16u), simd_shuffle_xor(o1[j].w, 16u));
    if (hid == 0u) {
      const float4 n0 = wa * o0[j] + wb * oo0;
      const float4 n1 = wa * o1[j] + wb * oo1;
      const float inv = (den > 0.0f) ? (1.0f / den) : 0.0f;
      const uint head = hk * AT_G + j;
      if (p.nsplit == 1u) {
        device half4* o4 = (device half4*)(O + head * AD);
        o4[hl * 2u] = half4(n0 * inv);
        o4[hl * 2u + 1u] = half4(n1 * inv);
      } else {
        device half4* op4 = (device half4*)(Op + (size_t(split) * p.Hq + head) * AD);
        op4[hl * 2u] = half4(n0 * inv);
        op4[hl * 2u + 1u] = half4(n1 * inv);
        if (hl == 0u) ML[split * p.Hq + head] = float2(mm, den);
      }
    }
  }
}

#define INST_ATTN_DEC_1SG(g) \
  template [[host_name("attn_dec_g" #g)]] kernel void attn_dec_1sg<g>( \
      device const half*, device const half*, device const half*, \
      device half*, device float2*, device half*, constant Dims&, uint2, uint, uint);
INST_ATTN_DEC_1SG(1)
INST_ATTN_DEC_1SG(2)
INST_ATTN_DEC_1SG(4)

template [[host_name("attn_dec_g8")]] kernel void attn_dec<8>(
    device const half*, device const half*, device const half*,
    device float*, device float2*, device half*, constant Dims&,
    device const uint4*, device uint*, uint2, uint, uint, uint);

// SINGLE-DISPATCH FUSED M=1 Decode Attention: QK-RMSNorm + NeoX RoPE + KV Cache Write + FlashAttention!
// Eliminates BOTH qk_norm_rope_kv_write AND attn_merge dispatches (and Q_buf DRAM write/read) when Lk <= 256!
// Grid = (Hkv, 1, 1), TG = 256 threads (8 simdgroups). Supports AT_G = 1, 2, 4 (all Qwen3 models!).
template <uint AT_G>
kernel void fused_qk_rope_attn_dec(device const half* qkv [[buffer(0)]],
                                   device const half* qn [[buffer(1)]],
                                   device const half* kn [[buffer(2)]],
                                   device const float* inv_freq [[buffer(3)]],
                                   device half* Kc [[buffer(4)]],
                                   device half* Vc [[buffer(5)]],
                                   device half* O [[buffer(6)]],
                                   constant Dims& p [[buffer(7)]],
                                   uint hk [[threadgroup_position_in_grid]],
                                   uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint tid [[thread_index_in_threadgroup]]) {
  threadgroup half sQ[AT_G][AD];
  threadgroup half sKnew[AD];
  threadgroup half sVnew[AD];
  threadgroup float tm[AT_S][AT_G], tl[AT_S][AT_G];
  threadgroup float4 to[AT_S][AT_G][AD / 4u];

  const uint pos = p.pos0;
  const uint Lk = pos + 1u;
  const uint d0 = lane, d1 = lane + 32u, d2 = lane + 64u, d3 = lane + 96u;
  const float fpos = float(pos);
  const float a0 = fpos * inv_freq[d0];
  const float a1 = fpos * inv_freq[d1];
  const float c0 = cos(a0), s0 = sin(a0);
  const float c1 = cos(a1), s1 = sin(a1);

  // Stage 1: SGs 0..AT_G-1 do Q heads, SG AT_G does K head (+KV write), SG AT_G+1 does V head (+KV write)
  if (sg < AT_G) {
    const uint head = hk * AT_G + sg;
    device const half* hr = qkv + head * AD;
    const float v0 = float(hr[d0]), v1 = float(hr[d1]), v2 = float(hr[d2]), v3 = float(hr[d3]);
    const float ss = simd_sum(fma(v0, v0, fma(v1, v1, fma(v2, v2, v3 * v3))));
    const float inv = rsqrt(ss * (1.0f / float(AD)) + p.eps);
    const float x0 = v0 * inv * float(qn[d0]);
    const float x1 = v1 * inv * float(qn[d1]);
    const float x2 = v2 * inv * float(qn[d2]);
    const float x3 = v3 * inv * float(qn[d3]);
    sQ[sg][d0] = half(x0 * c0 - x2 * s0);
    sQ[sg][d2] = half(x2 * c0 + x0 * s0);
    sQ[sg][d1] = half(x1 * c1 - x3 * s1);
    sQ[sg][d3] = half(x3 * c1 + x1 * s1);
  } else if (sg == AT_G) {
    device const half* hr = qkv + (p.Hq + hk) * AD;
    const float v0 = float(hr[d0]), v1 = float(hr[d1]), v2 = float(hr[d2]), v3 = float(hr[d3]);
    const float ss = simd_sum(fma(v0, v0, fma(v1, v1, fma(v2, v2, v3 * v3))));
    const float inv = rsqrt(ss * (1.0f / float(AD)) + p.eps);
    const float x0 = v0 * inv * float(kn[d0]);
    const float x1 = v1 * inv * float(kn[d1]);
    const float x2 = v2 * inv * float(kn[d2]);
    const float x3 = v3 * inv * float(kn[d3]);
    const half k0 = half(x0 * c0 - x2 * s0);
    const half k2 = half(x2 * c0 + x0 * s0);
    const half k1 = half(x1 * c1 - x3 * s1);
    const half k3 = half(x3 * c1 + x1 * s1);
    sKnew[d0] = k0; sKnew[d1] = k1; sKnew[d2] = k2; sKnew[d3] = k3;
    const uint wslot = (p.ring_mask != 0u) ? (pos & p.ring_mask) : pos;
    device half* kd = Kc + (size_t(hk) * p.Lmax + wslot) * AD;
    kd[d0] = k0; kd[d1] = k1; kd[d2] = k2; kd[d3] = k3;
  } else if (sg == AT_G + 1u) {
    device const half* vr = qkv + (p.Hq + p.Hkv + hk) * AD;
    const half v0 = vr[d0], v1 = vr[d1], v2 = vr[d2], v3 = vr[d3];
    sVnew[d0] = v0; sVnew[d1] = v1; sVnew[d2] = v2; sVnew[d3] = v3;
    const uint wslot = (p.ring_mask != 0u) ? (pos & p.ring_mask) : pos;
    device half* vd = Vc + (size_t(hk) * p.Lmax + wslot) * AD;
    vd[d0] = v0; vd[d1] = v1; vd[d2] = v2; vd[d3] = v3;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Stage 2: All 8 simdgroups run FlashAttention over keys [0 .. pos] (pos read from TG sKnew/sVnew!)
  const float qscale = LOG2E * rsqrt(float(AD));
  float4 q[AT_G], o[AT_G];
  float m[AT_G], l[AT_G];
  for (uint j = 0u; j < AT_G; ++j) {
    q[j] = float4(*(threadgroup const half4*)(&sQ[j][lane * 4u])) * qscale;
    o[j] = 0.0f;
    m[j] = -INFINITY;
    l[j] = 0.0f;
  }

  const uint k_start = (p.window_size > 0u && Lk > p.window_size) ? (Lk - p.window_size) : 0u;
  const uint k_count = Lk - k_start;
  const uint per_sg = (k_count + AT_S - 1u) / AT_S;
  const uint s0k = min(k_start + sg * per_sg, Lk);
  const uint s1k = min(s0k + per_sg, Lk);
  device const half* kp = Kc + size_t(hk) * p.Lmax * AD + lane * 4u;
  device const half* vp = Vc + size_t(hk) * p.Lmax * AD + lane * 4u;

  for (uint kb = s0k; kb < s1k; kb += AT_KB) {
    float sc[AT_KB][AT_G];
    for (uint i = 0u; i < AT_KB; ++i) {
      const uint idx = min(kb + i, pos);
      const uint ridx = (p.ring_mask != 0u) ? (idx & p.ring_mask) : idx;
      const float4 kv = (idx == pos)
                            ? float4(*(threadgroup const half4*)(&sKnew[lane * 4u]))
                            : float4(*(device const half4*)(kp + size_t(ridx) * AD));
      for (uint j = 0u; j < AT_G; ++j) sc[i][j] = dot(q[j], kv);
    }
    for (uint i = 0u; i < AT_KB; ++i) {
      for (uint j = 0u; j < AT_G; ++j) {
        sc[i][j] = (kb + i < s1k) ? simd_sum(sc[i][j]) : -INFINITY;
      }
    }
    for (uint j = 0u; j < AT_G; ++j) {
      float mx = m[j];
      for (uint i = 0u; i < AT_KB; ++i) mx = max(mx, sc[i][j]);
      const float alpha = exp2(m[j] - mx);
      m[j] = mx;
      l[j] *= alpha;
      o[j] *= alpha;
      for (uint i = 0u; i < AT_KB; ++i) {
        sc[i][j] = exp2(sc[i][j] - mx);
        l[j] += sc[i][j];
      }
    }
    for (uint i = 0u; i < AT_KB; ++i) {
      const uint idx = min(kb + i, pos);
      const uint ridx = (p.ring_mask != 0u) ? (idx & p.ring_mask) : idx;
      const float4 vv = (idx == pos)
                            ? float4(*(threadgroup const half4*)(&sVnew[lane * 4u]))
                            : float4(*(device const half4*)(vp + size_t(ridx) * AD));
      for (uint j = 0u; j < AT_G; ++j) o[j] += sc[i][j] * vv;
    }
  }

  if (lane == 0u) {
    for (uint j = 0u; j < AT_G; ++j) {
      tm[sg][j] = m[j];
      tl[sg][j] = l[j];
    }
  }
  for (uint j = 0u; j < AT_G; ++j) to[sg][j][lane] = o[j];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx = tid; idx < AT_G * AD; idx += AT_S * 32u) {
    const uint j = idx / AD, d = idx % AD;
    float mm = -INFINITY;
    for (uint g = 0u; g < AT_S; ++g) mm = max(mm, tm[g][j]);
    const float base = (mm == -INFINITY) ? 0.0f : mm;
    float den = 0.0f, num = 0.0f;
    for (uint g = 0u; g < AT_S; ++g) {
      const float wg = exp2(tm[g][j] - base);
      den += wg * tl[g][j];
      num += wg * to[g][j][d >> 2u][d & 3u];
    }
    O[(hk * AT_G + j) * AD + d] = half(num / den);
  }
}

#define INST_FUSED_ATTN_DEC(g) \
  template [[host_name("fused_qk_rope_attn_dec_g" #g)]] kernel void fused_qk_rope_attn_dec<g>( \
      device const half*, device const half*, device const half*, device const float*, \
      device half*, device half*, device half*, constant Dims&, uint, uint, uint, uint);
INST_FUSED_ATTN_DEC(1)
INST_FUSED_ATTN_DEC(2)
INST_FUSED_ATTN_DEC(4)

kernel void attn_merge(device const float* Op [[buffer(0)]],
                       device const float2* ML [[buffer(1)]],
                       device half* O [[buffer(2)]],
                       constant Dims& p [[buffer(3)]],
                       uint head [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
  const float2 ml = (lane < p.nsplit) ? ML[lane * p.Hq + head] : float2(-INFINITY, 0.0f);
  const float mx = simd_max(ml.x);
  const bool ok = ml.x != -INFINITY;
  const float w = ok ? exp2(ml.x - mx) : 0.0f;
  const float den = simd_sum(w * ml.y);
  uint mask = uint(simd_vote::vote_t(simd_ballot(ok)));
  float4 num = 0.0f;
  while (mask) {
    const uint s = ctz(mask);
    mask &= mask - 1u;
    const float ws = simd_shuffle(w, s);
    num += ws * ((device const float4*)(Op + (size_t(s) * p.Hq + head) * AD))[lane];
  }
  ((device half4*)(O + head * AD))[lane] = half4(num / den);
}

// Half4-Op merge paired with attn_dec_1sg (normalized per-split half4 outputs -> 2x less DRAM traffic!)
kernel void attn_merge_h4(device const half* Op [[buffer(0)]],
                          device const float2* ML [[buffer(1)]],
                          device half* O [[buffer(2)]],
                          constant Dims& p [[buffer(3)]],
                          uint head [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
  const float2 ml = (lane < p.nsplit) ? ML[lane * p.Hq + head] : float2(-INFINITY, 0.0f);
  const float mx = simd_max(ml.x);
  const bool ok = ml.x != -INFINITY;
  const float w = ok ? (exp2(ml.x - mx) * ml.y) : 0.0f;
  const float den = simd_sum(w);
  uint mask = uint(simd_vote::vote_t(simd_ballot(ok)));
  float4 num = 0.0f;
  while (mask) {
    const uint s = ctz(mask);
    mask &= mask - 1u;
    const float ws = simd_shuffle(w, s);
    num = fma(ws, float4(((device const half4*)(Op + (size_t(s) * p.Hq + head) * AD))[lane]), num);
  }
  ((device half4*)(O + head * AD))[lane] = half4(num / den);
}

// Barrier-free Metal 4 NAX verify attention (M = 2..32, causal or tree mask)
template <uint NSG>
kernel void attn_verify_sg(device const half* Q [[buffer(0)]],
                           device half* Kc [[buffer(1)]],
                           device half* Vc [[buffer(2)]],
                           device half* Op [[buffer(3)]],
                           device float2* ML [[buffer(4)]],
                           device const int* tr [[buffer(5)]],
                           device half* O [[buffer(6)]],
                           constant Dims& p [[buffer(7)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint SR = 16u;
  threadgroup float sS[NSG][SR * 32u];
  threadgroup half sP[NSG][SR * 32u];
  threadgroup float sA[NSG][SR];

  const uint split = tg.x, hk = tg.y, pos0 = p.pos0;
  const uint G4 = p.Hq / p.Hkv;
  const uint qgs = G4 * VMAX;
  const uint rows = G4 * p.M;
  const uint r0 = sg * SR;
  if (r0 >= rows) return;

  const uint ke = pos0 + p.M;
  const uint k_min_raw = (p.window_size > 0u && pos0 + 1u > p.window_size)
                             ? (pos0 + 1u - p.window_size)
                             : 0u;
  const uint k_min_all = (p.ring_mask != 0u) ? (k_min_raw & ~31u) : k_min_raw;
  const uint k_span = ke - k_min_all;
  const uint KS = ((k_span + p.nsplit - 1u) / p.nsplit + 31u) / 32u * 32u;
  const uint s0 = k_min_all + split * KS;
  const uint s1 = min(s0 + KS, ke);
  const uint rr = lane >> 1u, hf = lane & 1u, r = r0 + rr;

  if (s0 >= s1 && p.nsplit > 1u) {
    const size_t base = (size_t(split) * p.Hkv + hk) * qgs;
    if (hf == 0u && r < rows) ML[base + r] = float2(-INFINITY, 0.0f);
    return;
  }

  const float qscale = LOG2E * rsqrt(float(AD));
  using QT = tensor<device half, extents<int32_t, AD, SR>, tensor_inline>;
  using KT = tensor<device half, extents<int32_t, AD, 32>, tensor_inline>;
  using ST = tensor<threadgroup float, extents<int32_t, 32, SR>, tensor_inline>;
  using PT = tensor<threadgroup half, extents<int32_t, 32, SR>, tensor_inline>;
  using VT = tensor<device half, extents<int32_t, AD / 2, 32>, tensor_inline>;

  constexpr auto dqk = matmul2d_descriptor(
      SR, 32, AD, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto dpv = matmul2d_descriptor(
      SR, AD / 2, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<dqk, execution_simdgroup> qk;
  matmul2d<dpv, execution_simdgroup> pv;

  QT tQd((device half*)Q + (size_t(hk) * qgs + r0) * AD,
         extents<int32_t, AD, SR>(), array<int32_t, 2>{1, int32_t(AD)});
  auto cO = pv.template get_destination_cooperative_tensor<PT, VT, float>();
  auto cO2 = pv.template get_destination_cooperative_tensor<PT, VT, float>();
  for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
    if (cO.is_valid_element(i)) {
      cO[i] = 0.0f;
      cO2[i] = 0.0f;
    }
  }

  const uint tok = min(r / G4, p.M - 1u);
  const uint anc = p.tree ? uint(tr[TR_ANC + tok]) : ((2u << tok) - 1u);
  const uint q_pos = p.tree ? (pos0 + uint(tr[TR_DEPTH + tok])) : (pos0 + tok);
  const uint q_kmin = (p.window_size > 0u && q_pos + 1u > p.window_size)
                          ? (q_pos + 1u - p.window_size)
                          : 0u;
  float m_r = -INFINITY, l_r = 0.0f;
  device const half* kbase = Kc + size_t(hk) * p.Lmax * AD;
  device const half* vbase = Vc + size_t(hk) * p.Lmax * AD;

  for (uint k0 = s0; k0 < s1; k0 += 32u) {
    const uint k_phys = (p.ring_mask != 0u) ? (k0 & p.ring_mask) : k0;
    {
      KT tK((device half*)kbase + size_t(k_phys) * AD,
            extents<int32_t, AD, 32>(), array<int32_t, 2>{1, int32_t(AD)});
      ST tS(sS[sg], extents<int32_t, 32, SR>());
      qk.run(tQd, tK, tS);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const bool full_block = (r < rows) && (k0 >= q_kmin) && (k0 + 32u <= pos0) && (k0 + 32u <= s1);
    threadgroup const float4* sS4 = (threadgroup const float4*)(sS[sg] + rr * 32u + hf * 16u);
    float4 sc[4];
    float mx = -INFINITY;
    if (full_block) {
      for (uint q = 0u; q < 4u; ++q) {
        sc[q] = sS4[q] * qscale;
        mx = max(mx, max(max(sc[q].x, sc[q].y), max(sc[q].z, sc[q].w)));
      }
    } else {
      for (uint q = 0u; q < 4u; ++q) {
        const float4 sv = sS4[q] * qscale;
        float4 v;
        for (uint b = 0u; b < 4u; ++b) {
          const uint kk = hf * 16u + q * 4u + b;
          const uint kp = k0 + kk;
          bool ok = (r < rows) && (kp < s1);
          if (ok) {
            if (kp < pos0) {
              ok = (kp >= q_kmin);
            } else {
              const uint kn = kp - pos0;
              const uint klpos = p.tree ? (pos0 + uint(tr[TR_DEPTH + kn])) : kp;
              ok = bool((anc >> kn) & 1u) && (klpos >= q_kmin);
            }
          }
          v[b] = ok ? sv[b] : -INFINITY;
        }
        sc[q] = v;
        mx = max(mx, max(max(v.x, v.y), max(v.z, v.w)));
      }
    }
    mx = max(mx, simd_shuffle_xor(mx, 1u));
    const float m_new = max(m_r, mx);
    const float base = (m_new == -INFINITY) ? 0.0f : m_new;
    const float alpha = exp2(m_r - base);
    threadgroup half4* sP4 = (threadgroup half4*)(sP[sg] + rr * 32u + hf * 16u);
    float4 sum4 = 0.0f;
    for (uint q = 0u; q < 4u; ++q) {
      const float4 e = exp2(sc[q] - base);
      sum4 += e;
      sP4[q] = half4(e);
    }
    float sum = (sum4.x + sum4.y) + (sum4.z + sum4.w);
    sum += simd_shuffle_xor(sum, 1u);
    l_r = l_r * alpha + sum;
    m_r = m_new;
    if (hf == 0u) sA[sg][rr] = alpha;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (!simd_all(alpha == 1.0f)) {
      for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
          const float a = sA[sg][cO.get_multidimensional_index(i)[1]];
          cO[i] *= a;
          cO2[i] *= a;
        }
      }
    }
    PT tP(sP[sg], extents<int32_t, 32, SR>());
    VT tV((device half*)vbase + size_t(k_phys) * AD,
          extents<int32_t, AD / 2, 32>(), array<int32_t, 2>{1, int32_t(AD)});
    pv.run(tP, tV, cO);
    VT tV2((device half*)vbase + size_t(k_phys) * AD + AD / 2u,
           extents<int32_t, AD / 2, 32>(), array<int32_t, 2>{1, int32_t(AD)});
    pv.run(tP, tV2, cO2);
  }

  if (p.nsplit == 1u) {
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (hf == 0u) sA[sg][rr] = l_r;
    simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
      const auto ix = cO.get_multidimensional_index(i);
      const uint row = r0 + ix[1];
      if (cO.is_valid_element(i) && row < rows) {
        const uint tk = row / G4;
        const uint head = hk * G4 + (row % G4);
        O[(size_t(tk) * p.Hq + head) * AD + ix[0]] = half(cO[i] / sA[sg][ix[1]]);
        O[(size_t(tk) * p.Hq + head) * AD + AD / 2u + ix[0]] = half(cO2[i] / sA[sg][ix[1]]);
      }
    }
    return;
  }

  const size_t base = (size_t(split) * p.Hkv + hk) * qgs;
  if (hf == 0u && r < rows) ML[base + r] = float2(m_r, l_r);
#pragma clang loop unroll(full)
  for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
    const auto ix = cO.get_multidimensional_index(i);
    if (cO.is_valid_element(i) && (r0 + ix[1]) < rows) {
      Op[(base + r0 + ix[1]) * AD + ix[0]] = half(cO[i]);
      Op[(base + r0 + ix[1]) * AD + AD / 2u + ix[0]] = half(cO2[i]);
    }
  }
}

#define INST_ATTN_VSG(nsg) \
  template [[host_name("attn_verify_sg" #nsg)]] kernel void attn_verify_sg<nsg>( \
      device const half*, device half*, device half*, device half*, device float2*, \
      device const int*, device half*, constant Dims&, uint2, uint, uint);
INST_ATTN_VSG(2)
INST_ATTN_VSG(4)
INST_ATTN_VSG(8)

kernel void attn_merge_v(device const half* Op [[buffer(0)]],
                         device const float2* ML [[buffer(1)]],
                         device half* O [[buffer(2)]],
                         constant Dims& p [[buffer(3)]],
                         uint tg [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
  const uint n_rows = p.M * p.Hq;
  const uint i = tg * 4u + sg;
  if (i >= n_rows) return;
  const uint G4 = p.Hq / p.Hkv;
  const uint qgs = G4 * VMAX;
  const uint t = i / p.Hq, head = i % p.Hq;
  const uint hk = head / G4, r = t * G4 + (head % G4);

  const float2 ml = (lane < p.nsplit) ? ML[(lane * p.Hkv + hk) * qgs + r] : float2(-INFINITY, 0.0f);
  const float mx = simd_max(ml.x);
  const bool ok = ml.x != -INFINITY;
  const float w = ok ? exp2(ml.x - mx) : 0.0f;
  const float den = simd_sum(w * ml.y);
  uint mask = uint(simd_vote::vote_t(simd_ballot(ok)));
  float4 num = 0.0f;
  while (mask) {
    const uint s = ctz(mask);
    mask &= mask - 1u;
    const float ws = simd_shuffle(w, s);
    num += ws * float4(((device const half4*)(Op + ((size_t(s) * p.Hkv + hk) * qgs + r) * AD))[lane]);
  }
  ((device half4*)(O + (size_t(t) * p.Hq + head) * AD))[lane] = half4(num / den);
}

// Upgraded Metal 4 NAX FlashAttention-2 Prefill (GQA-Coalesced Lockstep L1, NSG=4, SR=16, BK=64)
// - Packs min(GQA, 4) query heads sharing ONE KV head onto the same GPU core's L1 cache with
//   tg.y ordered by KV head group (keeps 4 MB K+V per KV head 100% SLC-resident at 8K!).
// - Lockstep threadgroup_barrier(mem_flags::mem_none) prevents simdgroups from drifting apart
//   across K/V tiles, guaranteeing 4x L1 co-hits even past L2 capacity (L=4K..8K).
// - Contiguous per-head Q[Hq, M_pad, D] (stride=128), BK=64 NAX inner-K (2x FLOPs/softmax),
//   overlaid padded sS/sP (17.6 KB SRAM, 8x fewer bank conflicts), branch-free full_block path,
//   strict causal upper-bound exit + sliding-window lower-bound skip, reversed q_tile schedule.
kernel void attn_prefill(device const half* Q [[buffer(0)]],
                         device const half* Kc [[buffer(1)]],
                         device const half* Vc [[buffer(2)]],
                         device half* O [[buffer(3)]],
                         constant Dims& p [[buffer(4)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint NSG = 4u;
  constexpr uint SR = 16u;
  constexpr uint BK = 64u;
  constexpr uint S_STRIDE = 68u;
  constexpr uint VEC4_PER_LANE = BK / 8u;  // 2 lanes/row -> 32 floats/lane -> 8 float4s
  threadgroup float sS[NSG][SR * S_STRIDE];
  threadgroup float sA[NSG][SR];

  const uint gqa = p.Hq / p.Hkv;
  const uint g_heads = min(gqa, NSG);
  const uint q_groups = NSG / g_heads;  // 1 (GQA=4/8), 2 (GQA=2), 4 (GQA=1)
  const uint bq_tg = q_groups * SR;
  const uint n_qtiles = (p.M + bq_tg - 1u) / bq_tg;
  const uint q_tile = (n_qtiles - 1u) - tg.x;

  const uint tg_q0 = q_tile * bq_tg;
  const uint q0 = tg_q0 + (sg / g_heads) * SR;
  const uint head = tg.y * g_heads + (sg % g_heads);
  const bool sg_active = (q0 < p.M) && (head < p.Hq);
  const uint safe_q0 = sg_active ? q0 : 0u;
  const uint safe_head = (head < p.Hq) ? head : 0u;

  const uint hk = safe_head / gqa;
  const uint QS = p.Hq * AD;
  const uint M_pad = (p.M + 63u) & ~63u;
  const float qscale = LOG2E * rsqrt(float(AD));

  using QT = tensor<device half, extents<int32_t, AD, SR>, tensor_inline>;
  using KT = tensor<device half, extents<int32_t, AD, BK>, tensor_inline>;
  using ST = tensor<threadgroup float, extents<int32_t, BK, SR>, tensor_inline>;
  using PT = tensor<threadgroup half, extents<int32_t, BK, SR>, tensor_inline>;
  using VT = tensor<device half, extents<int32_t, AD / 2, BK>, tensor_inline>;

  constexpr auto dqk = matmul2d_descriptor(
      SR, BK, AD, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto dpv = matmul2d_descriptor(
      SR, AD / 2, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<dqk, execution_simdgroup> qk;
  matmul2d<dpv, execution_simdgroup> pv;

  QT tQ((device half*)Q + (size_t(safe_head) * M_pad + safe_q0) * AD,
        extents<int32_t, AD, SR>(), array<int32_t, 2>{1, int32_t(AD)});
  auto cO = pv.template get_destination_cooperative_tensor<PT, VT, float>();
  auto cO2 = pv.template get_destination_cooperative_tensor<PT, VT, float>();
  for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
    if (cO.is_valid_element(i)) {
      cO[i] = 0.0f;
      cO2[i] = 0.0f;
    }
  }

  const uint rr = lane >> 1u;
  const uint hf = lane & 1u;
  const uint q_idx = q0 + rr;
  const bool q_valid = sg_active && (q_idx < p.M);
  const uint qpos = p.pos0 + q_idx;
  const uint q_kmin = (p.window_size > 0u && qpos + 1u > p.window_size)
                          ? (qpos + 1u - p.window_size)
                          : 0u;

  const uint tg_qfirst = p.pos0 + tg_q0;
  const uint tg_qlast = p.pos0 + min(tg_q0 + bq_tg, p.M) - 1u;
  const uint sg_qfirst = p.pos0 + safe_q0;
  const uint sg_qlast = sg_active ? (p.pos0 + min(q0 + SR, p.M) - 1u) : 0u;
  const uint sg_kstart = (p.window_size > 0u && sg_qfirst + 1u > p.window_size)
                             ? (sg_qfirst + 1u - p.window_size)
                             : 0u;
  const uint kend = p.pos0 + p.M;
  const uint kstart_raw = (p.window_size > 0u && tg_qfirst + 1u > p.window_size)
                              ? (tg_qfirst + 1u - p.window_size)
                              : 0u;
  const uint kstart = (p.ring_mask != 0u) ? (kstart_raw & ~(BK - 1u)) : kstart_raw;

  float m_r = -INFINITY, l_r = 0.0f;
  device const half* kb = Kc + size_t(hk) * p.Lmax * AD;
  device const half* vb = Vc + size_t(hk) * p.Lmax * AD;
  threadgroup half* myP = (threadgroup half*)(sS[sg]);

  for (uint k0 = kstart; k0 <= tg_qlast; k0 += BK) {
    // Lockstep execution keeps all 4 GQA heads hitting the exact same K/V tile in L1 cache!
    threadgroup_barrier(mem_flags::mem_none);
    if (!sg_active || k0 > sg_qlast || (k0 + BK <= sg_kstart)) continue;

    const uint k_phys = (p.ring_mask != 0u) ? (k0 & p.ring_mask) : k0;
    {
      KT tK((device half*)kb + size_t(k_phys) * AD,
            extents<int32_t, AD, BK>(), array<int32_t, 2>{1, int32_t(AD)});
      ST tS(sS[sg], extents<int32_t, BK, SR>(), array<int32_t, 2>{1, int32_t(S_STRIDE)});
      qk.run(tQ, tK, tS);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const bool full_block = q_valid && (k0 >= q_kmin) && (k0 + BK <= qpos + 1u);
    threadgroup const float4* sS4 =
        (threadgroup const float4*)(sS[sg] + rr * S_STRIDE + hf * (BK / 2u));
    float4 sc[VEC4_PER_LANE];
    float mx = -INFINITY;
    if (full_block) {
      #pragma unroll
      for (uint q = 0u; q < VEC4_PER_LANE; ++q) {
        sc[q] = sS4[q] * qscale;
        mx = max(mx, max(max(sc[q].x, sc[q].y), max(sc[q].z, sc[q].w)));
      }
    } else {
      #pragma unroll
      for (uint q = 0u; q < VEC4_PER_LANE; ++q) {
        const float4 sv = sS4[q] * qscale;
        float4 v;
        for (uint b = 0u; b < 4u; ++b) {
          const uint kp = k0 + hf * (BK / 2u) + q * 4u + b;
          const bool ok = q_valid && (kp >= q_kmin) && (kp <= qpos) && (kp < kend);
          v[b] = ok ? sv[b] : -INFINITY;
        }
        sc[q] = v;
        mx = max(mx, max(max(v.x, v.y), max(v.z, v.w)));
      }
    }
    mx = max(mx, simd_shuffle_xor(mx, 1u));
    const float m_new = max(m_r, mx);
    const float base = (m_new == -INFINITY) ? 0.0f : m_new;
    const float alpha = exp2(m_r - base);

    simdgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup half4* sP4 = (threadgroup half4*)(myP + rr * BK + hf * (BK / 2u));
    float4 sum4 = 0.0f;
    #pragma unroll
    for (uint q = 0u; q < VEC4_PER_LANE; ++q) {
      const float4 e = exp2(sc[q] - base);
      sum4 += e;
      sP4[q] = half4(e);
    }
    float sum = (sum4.x + sum4.y) + (sum4.z + sum4.w);
    sum += simd_shuffle_xor(sum, 1u);
    l_r = l_r * alpha + sum;
    m_r = m_new;
    if (hf == 0u) sA[sg][rr] = alpha;
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (!simd_all(alpha == 1.0f)) {
      for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
          const float a = sA[sg][cO.get_multidimensional_index(i)[1]];
          cO[i] *= a;
          cO2[i] *= a;
        }
      }
    }

    PT tP(myP, extents<int32_t, BK, SR>());
    VT tV((device half*)vb + size_t(k_phys) * AD,
          extents<int32_t, AD / 2, BK>(), array<int32_t, 2>{1, int32_t(AD)});
    pv.run(tP, tV, cO);
    VT tV2((device half*)vb + size_t(k_phys) * AD + AD / 2u,
           extents<int32_t, AD / 2, BK>(), array<int32_t, 2>{1, int32_t(AD)});
    pv.run(tP, tV2, cO2);
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (!sg_active) return;
  if (hf == 0u) sA[sg][rr] = (l_r > 0.0f) ? (1.0f / l_r) : 0.0f;
  simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
  for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
    if (!cO.is_valid_element(i)) continue;
    const auto ix = cO.get_multidimensional_index(i);
    const uint q = q0 + ix[1];
    if (q >= p.M) continue;
    const float inv_l = sA[sg][ix[1]];
    O[size_t(q) * QS + head * AD + ix[0]] = half(cO[i] * inv_l);
    O[size_t(q) * QS + head * AD + AD / 2u + ix[0]] = half(cO2[i] * inv_l);
  }
}

// ---------------------------------------------------------------------------
// 8. Cauchy-Schwarz INT4-Screened Exact FP16 lm_head + Fused GPU Argmax
// ---------------------------------------------------------------------------

inline float fp16_dot(device const half* W, device const half* x, uint K, uint row_id, uint lane) {
  device const half* wp = W + size_t(row_id) * K;
  float acc = 0.0f;
  for (uint k = lane * 8u; k < K; k += 256u) {
    const float4 x0 = float4(*(device const half4*)(x + k));
    const float4 x1 = float4(*(device const half4*)(x + k + 4u));
    acc += dot(float4(*(device const half4*)(wp + k)), x0) +
           dot(float4(*(device const half4*)(wp + k + 4u)), x1);
  }
  return simd_sum(acc);
}

inline float4 fp16_dot4(device const half* W, device const half* x, uint K, uint4 rows, uint lane) {
  device const half* w0 = W + size_t(rows.x) * K;
  device const half* w1 = W + size_t(rows.y) * K;
  device const half* w2 = W + size_t(rows.z) * K;
  device const half* w3 = W + size_t(rows.w) * K;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (uint k = lane * 8u; k < K; k += 256u) {
    const float4 x0 = float4(*(device const half4*)(x + k));
    const float4 x1 = float4(*(device const half4*)(x + k + 4u));
    a0 += dot(float4(*(device const half4*)(w0 + k)), x0) + dot(float4(*(device const half4*)(w0 + k + 4u)), x1);
    a1 += dot(float4(*(device const half4*)(w1 + k)), x0) + dot(float4(*(device const half4*)(w1 + k + 4u)), x1);
    a2 += dot(float4(*(device const half4*)(w2 + k)), x0) + dot(float4(*(device const half4*)(w2 + k + 4u)), x1);
    a3 += dot(float4(*(device const half4*)(w3 + k)), x0) + dot(float4(*(device const half4*)(w3 + k + 4u)), x1);
  }
  return float4(simd_sum(a0), simd_sum(a1), simd_sum(a2), simd_sum(a3));
}

kernel void head_lo(device const float* lq [[buffer(0)]],
                    device const half* E [[buffer(1)]],
                    device const float* xnorm [[buffer(2)]],
                    device float4* lo [[buffer(3)]],
                    constant Dims& p [[buffer(4)]],
                    uint2 gr [[threadgroup_position_in_grid]],
                    uint t [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float lb[8], bv[8];
  threadgroup int bi[8];
  const uint g = gr.x, nch = (p.N + HC - 1u) / HC;
  lq += size_t(gr.y) * p.N;
  lo += size_t(gr.y) * nch;
  const float r = xnorm[gr.y];
  const uint i = g * HC + t;
  const float l = (i < p.N) ? lq[i] : -INFINITY;
  const float b = simd_max((i < p.N) ? (l - float(E[i]) * r) : -INFINITY);
  if (lane == 0u) lb[sg] = b;
  float best = l;
  int idx = int(i);
  tg_argmax(best, idx, bv, bi, sg, lane, HC / 32u);
  if (t == 0u) {
    float bl = lb[0];
    for (uint s = 1u; s < HC / 32u; ++s) bl = max(bl, lb[s]);
    lo[g] = float4(bl, best, as_type<float>(idx), r);
  }
}

kernel void head_bound(device const float4* lo [[buffer(0)]],
                       device const half* x [[buffer(1)]],
                       device const half* W [[buffer(2)]],
                       device float2* hb [[buffer(3)]],
                       constant Dims& p [[buffer(4)]],
                       uint r [[threadgroup_position_in_grid]],
                       uint t [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[8], bv[8], rd[8];
  threadgroup int bi[8];
  const uint C = p.nsplit ? p.nsplit : HC;
  const uint nch = (p.N + C - 1u) / C;
  lo += size_t(r) * nch;
  x += size_t(r) * p.K;
  hb += r;
  float L = -INFINITY, best = -INFINITY;
  int idx = 0;
  for (uint c = t; c < nch; c += 256u) {
    const float4 v = lo[c];
    L = max(L, v.x);
    best_of(best, idx, v.y, as_type<int>(v.z));
  }
  L = simd_max(L);
  for (uint o = 16u; o > 0u; o >>= 1u) {
    best_of(best, idx, simd_shuffle_down(best, o), simd_shuffle_down(idx, o));
  }
  if (lane == 0u) {
    red[sg] = L;
    bv[sg] = best;
    bi[sg] = idx;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  L = simd_max(lane < 8u ? red[lane] : -INFINITY);
  best = bv[0];
  idx = bi[0];
  for (uint s = 1u; s < 8u; ++s) best_of(best, idx, bv[s], bi[s]);

  float d = 0.0f;
  device const half* w = W + size_t(idx) * p.K;
  for (uint k = t * 4u; k < p.K; k += 1024u) {
    d += dot(float4(*(device const half4*)(w + k)), float4(*(device const half4*)(x + k)));
  }
  d = simd_sum(d);
  if (lane == 0u) rd[sg] = d;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    float tot = 0.0f;
    for (uint s = 0u; s < 8u; ++s) tot += rd[s];
    hb[0] = float2(max(L, tot), lo[0].w);
  }
}

kernel void head_rescore(device const float* lq [[buffer(0)]],
                         device const half* E [[buffer(1)]],
                         device const float2* hb [[buffer(2)]],
                         device const half* W [[buffer(3)]],
                         device const half* x [[buffer(4)]],
                         device float4* part [[buffer(5)]],
                         constant Dims& p [[buffer(6)]],
                         uint2 gr [[threadgroup_position_in_grid]],
                         uint t [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float bv[8];
  threadgroup int bi[8];
  threadgroup uint list[HC + 4u];
  threadgroup atomic_uint count;
  const uint g = gr.x, nch = (p.N + HC - 1u) / HC;
  lq += size_t(gr.y) * p.N;
  x += size_t(gr.y) * p.K;
  part += size_t(gr.y) * nch;
  const float L = hb[gr.y].x, r = hb[gr.y].y;
  const uint i = g * HC + t;
  if (t == 0u) atomic_store_explicit(&count, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (i < p.N && lq[i] + float(E[i]) * r >= L) {
    list[atomic_fetch_add_explicit(&count, 1u, memory_order_relaxed)] = i;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint n = atomic_load_explicit(&count, memory_order_relaxed);
  if (n == 0u) {
    if (t == 0u) part[g] = float4(-INFINITY, as_type<float>(0), -INFINITY, 0.0f);
    return;
  }
  float best = -INFINITY;
  int idx = 0;
  if (n < 4u) {
    if (sg < n) {
      const uint row_id = list[sg];
      best = fp16_dot(W, x, p.K, row_id, lane);
      idx = int(row_id);
    }
  } else {
    for (uint c = 4u * sg; c < n; c += 32u) {
      const uint4 rows = uint4(list[c], list[min(c + 1u, n - 1u)],
                               list[min(c + 2u, n - 1u)], list[min(c + 3u, n - 1u)]);
      const float4 vs = fp16_dot4(W, x, p.K, rows, lane);
      best_of(best, idx, vs.x, int(rows.x));
      best_of(best, idx, vs.y, int(rows.y));
      best_of(best, idx, vs.z, int(rows.z));
      best_of(best, idx, vs.w, int(rows.w));
    }
  }
  if (lane == 0u) {
    bv[sg] = best;
    bi[sg] = idx;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    best = bv[0];
    idx = bi[0];
    for (uint s = 1u; s < 8u; ++s) best_of(best, idx, bv[s], bi[s]);
    part[g] = float4(best, as_type<float>(idx), -INFINITY, 0.0f);
  }
}

// Generic argmax over float32 logits[M][N] -> part[M][nch] (when full logits are materialized)
kernel void argmax_logits_chunk(device const float* logits [[buffer(0)]],
                                device float4* part [[buffer(1)]],
                                constant Dims& p [[buffer(2)]],
                                uint2 gr [[threadgroup_position_in_grid]],
                                uint t [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float bv[8];
  threadgroup int bi[8];
  const uint g = gr.x, nch = (p.N + HC - 1u) / HC;
  logits += size_t(gr.y) * p.N;
  const uint i = g * HC + t;
  float best = (i < p.N) ? logits[i] : -INFINITY;
  int idx = int(i);
  tg_argmax(best, idx, bv, bi, sg, lane, HC / 32u);
  if (t == 0u) part[size_t(gr.y) * nch + g] = float4(best, as_type<float>(idx), -INFINITY, 0.0f);
}

// Final reduction of p.K float4(val1, idx1, val2, 0) chunks per row -> out[out_off + r]
kernel void argmax_final(device const float4* part [[buffer(0)]],
                         device int* out [[buffer(1)]],
                         constant Dims& p [[buffer(2)]],
                         uint r [[threadgroup_position_in_grid]],
                         uint t [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float bv[8];
  threadgroup int bi[8];
  float best = -INFINITY;
  int idx = 0;
  part += size_t(r) * p.K;
  for (uint i = t; i < p.K; i += 256u) {
    best_of(best, idx, part[i].x, as_type<int>(part[i].y));
  }
  for (uint o = 16u; o > 0u; o >>= 1u) {
    best_of(best, idx, simd_shuffle_down(best, o), simd_shuffle_down(idx, o));
  }
  if (lane == 0u) {
    bv[sg] = best;
    bi[sg] = idx;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    best = bv[0];
    idx = bi[0];
    for (uint s = 1u; s < 8u; ++s) best_of(best, idx, bv[s], bi[s]);
    out[p.out_off + r] = idx;
  }
}

// Exact global top-2 logit margin `best1 - best2` (including intra-chunk top-2!) into out_margin[r]
kernel void argmax_final_margin(device const float4* part [[buffer(0)]],
                                device int* out [[buffer(1)]],
                                device float* out_margin [[buffer(2)]],
                                constant Dims& p [[buffer(3)]],
                                uint r [[threadgroup_position_in_grid]],
                                uint t [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float bv1[8];
  threadgroup float bv2[8];
  threadgroup int bi1[8];
  float b1 = -INFINITY, b2 = -INFINITY;
  int i1 = 0;
  part += size_t(r) * p.K;
  for (uint i = t; i < p.K; i += 256u) {
    const float4 c = part[i];
    const float v = c.x;
    const int id = as_type<int>(c.y);
    const float v2 = c.z;
    if (v > b1 || (v == b1 && id < i1)) {
      b2 = max(b1, v2);
      b1 = v;
      i1 = id;
    } else {
      b2 = max(b2, max(v, v2));
    }
  }
  // Reduce top-1 within simdgroup, broadcast winner, then compute exact top-2 within simdgroup
  float sb1 = b1;
  int si1 = i1;
  for (uint o = 16u; o > 0u; o >>= 1u) {
    best_of(sb1, si1, simd_shuffle_xor(sb1, ushort(o)), simd_shuffle_xor(si1, ushort(o)));
  }
  const float cand2 = (i1 == si1 && b1 == sb1) ? b2 : b1;
  const float sb2 = simd_max(cand2);
  if (lane == 0u) {
    bv1[sg] = sb1;
    bi1[sg] = si1;
    bv2[sg] = sb2;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    float g1 = bv1[0], g2 = bv2[0];
    int gi1 = bi1[0];
    for (uint s = 1u; s < 8u; ++s) {
      const float v = bv1[s];
      const int id = bi1[s];
      if (v > g1 || (v == g1 && id < gi1)) {
        g2 = max(g1, bv2[s]);
        g1 = v;
        gi1 = id;
      } else {
        g2 = max(g2, max(v, bv2[s]));
      }
    }
    out[p.out_off + r] = gi1;
    out_margin[r] = (g2 == -INFINITY) ? 1e9f : max(0.0f, g1 - g2);
  }
}

// ---------------------------------------------------------------------------
// 9. Zero-Copy B8 LoRA Slot Hooks (0.00% overhead when active_slot == 0)
// ---------------------------------------------------------------------------

// tmp[m][r] = sum_k x[m][k] * A[r][k]; grid=(R, M), tg=(32, 1, 1)
kernel void lora_down_f16(device const half* x [[buffer(0)]],
                          device const half* A [[buffer(1)]],
                          device float* tmp [[buffer(2)]],
                          constant Dims& p [[buffer(3)]],
                          uint2 tg [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
  const uint r = tg.x, m = tg.y;
  if (r >= p.extra || m >= p.M) return;
  device const half4* xp = (device const half4*)(x + size_t(m) * p.K);
  device const half4* ap = (device const half4*)(A + size_t(r) * p.K);
  const uint K4 = p.K >> 2u;
  float acc = 0.0f;
  for (uint k = lane; k < K4; k += 32u) {
    acc += dot(float4(xp[k]), float4(ap[k]));
  }
  acc = simd_sum(acc);
  if (lane == 0u) tmp[size_t(m) * p.extra + r] = acc;
}

// y[m][out_off + n] += scale * sum_r tmp[m][r] * B[n][r] (half output, stride = p.H)
kernel void lora_up_add_f16(device const float* tmp [[buffer(0)]],
                            device const half* B [[buffer(1)]],
                            device half* y [[buffer(2)]],
                            constant Dims& p [[buffer(3)]],
                            uint2 g [[thread_position_in_grid]]) {
  const uint n = g.x, m = g.y;
  if (n >= p.N || m >= p.M) return;
  const uint R = p.extra;
  device const float* tm = tmp + size_t(m) * R;
  device const half* bn = B + size_t(n) * R;
  float acc = 0.0f;
  for (uint r = 0u; r < R; ++r) acc = fma(tm[r], float(bn[r]), acc);
  const size_t idx = size_t(m) * p.H + p.out_off + n;
  y[idx] = half(float(y[idx]) + p.eps * acc);  // p.eps carries LoRA scale
}

// h[m][n] += scale * sum_r tmp[m][r] * B[n][r] (FP32 residual output)
kernel void lora_up_add_f32(device const float* tmp [[buffer(0)]],
                            device const half* B [[buffer(1)]],
                            device float* h [[buffer(2)]],
                            constant Dims& p [[buffer(3)]],
                            uint2 g [[thread_position_in_grid]]) {
  const uint n = g.x, m = g.y;
  if (n >= p.N || m >= p.M) return;
  const uint R = p.extra;
  device const float* tm = tmp + size_t(m) * R;
  device const half* bn = B + size_t(n) * R;
  float acc = 0.0f;
  for (uint r = 0u; r < R; ++r) acc = fma(tm[r], float(bn[r]), acc);
  h[size_t(m) * p.N + n] += p.eps * acc;
}

// ---------------------------------------------------------------------------
// 10. Native Metal 4 Sparse MoE Kernels (Gemma-4-26B-A4B, Qwen4-35B-A3B, Qwen-MoE)
//     100% single-command-buffer, zero CPU sync, native MLX 3D Q4 affine layout
//     (gs = 64 or 128, zero repacking, zero-copy unified memory compatible).
// ---------------------------------------------------------------------------

struct MoeDims {
  uint H;                 // hidden_size (D)
  uint I;                 // moe_intermediate_size
  uint E;                 // num_experts (<= 256)
  uint K;                 // top_k (<= 16)
  uint M;                 // batch tokens in this chunk (1..64)
  uint gs;                // group_size (64 or 128)
  uint softmax_mode;      // 0 = post_topk, 1 = pre_topk
  uint norm_topk_prob;    // 0 or 1
  uint has_router_norm;   // 0 or 1
  uint has_expert_scale;  // 0 or 1
  float router_eps;       // pre-RMSNorm eps
  uint max_buckets;       // min(E, M * K)
};

// Fast IEEE-754 normal-FP16 nibble unpack for 8x raw MLX 4-bit weights packed in uint32 p.
// Uses 0x6400 (1024.0h) and 0x5400 (64.0h): ZERO subnormals, ONLY 1 shift per 8 weights,
// exact integer values 0..15, 100% zero-copy compatible with MLX QuantizedSwitchLinear.
inline float2 sg_q4_dot8_f32(uint p, float2 x04, float2 x15, float2 x26, float2 x37, float2 acc) {
  const uint p8 = p >> 8u;
  const float2 q04 = float2(as_type<half2>((p  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h));
  const float2 q15 = float2(as_type<half2>((p  & 0x00F000F0u) | 0x54005400u) - half2(64.0h));
  const float2 q26 = float2(as_type<half2>((p8 & 0x000F000Fu) | 0x64006400u) - half2(1024.0h));
  const float2 q37 = float2(as_type<half2>((p8 & 0x00F000F0u) | 0x54005400u) - half2(64.0h));
  acc = fma(q04, x04, acc);
  acc = fma(q15, x15, acc);
  acc = fma(q26, x26, acc);
  acc = fma(q37, x37, acc);
  return acc;
}

template <int ACT>
inline float moe_apply_glu(float gv, float uv) {
  if (ACT == 0) {
    return gv * sigmoid_f(gv) * uv;
  } else {
    return gelu_tanh_f(gv) * uv;
  }
}

// 10a. Single-Threadgroup Metal 4 Top-K Router (grid = (M, 1, 1), TG = 256 threads)
//      Supports E <= 256, top_k <= 16, optional pre-RMSNorm (router_norm_w, eps),
//      softmax_mode (0=post_topk, 1=pre_topk), norm_topk_prob, and per_expert_scale[E].
//      Outputs expert_ids[M, top_k] (uint32) and expert_weights[M, top_k] (float32).
kernel void moe_router_topk_dec(device const half* x [[buffer(0)]],
                                device const half* w_router [[buffer(1)]],
                                device const float* router_norm_w [[buffer(2)]],
                                device const float* per_expert_scale [[buffer(3)]],
                                device uint* out_ids [[buffer(4)]],
                                device float* out_weights [[buffer(5)]],
                                constant MoeDims& p [[buffer(6)]],
                                uint m [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
  if (m >= p.M) return;
  constexpr uint TG = 256u;
  constexpr uint NSG = 8u;
  constexpr uint TILE_D = 3072u;  // 12 KB FP32 SRAM: covers D=2048 & D=2816 in 1 pass!

  threadgroup float x_sh[TILE_D];
  threadgroup float logits_sh[256];
  threadgroup float red[16];

  device const half* x_row = x + size_t(m) * p.H;

  float rstd = 1.0f;
  if (p.has_router_norm != 0u) {
    const uint H4 = p.H >> 2u;
    device const half4* x4 = (device const half4*)x_row;
    float ss = 0.0f;
    for (uint i = tid; i < H4; i += TG) {
      const float4 v = float4(x4[i]);
      ss += dot(v, v);
    }
    const float tot_sq = tg_sum_fast(ss, red, sg, lane, NSG);
    rstd = rsqrt(tot_sq / float(p.H) + p.router_eps);
  }

  for (uint e = tid; e < p.E; e += TG) {
    logits_sh[e] = 0.0f;
  }

  const uint w_row_u4 = p.H >> 3u;
  device const uint4* w_u4_all = (device const uint4*)w_router;

  for (uint d0 = 0u; d0 < p.H; d0 += TILE_D) {
    const uint d_len = min(TILE_D, p.H - d0);
    const uint d_len4 = d_len >> 2u;
    device const half4* x4 = (device const half4*)(x_row + d0);
    threadgroup float4* xsh4 = (threadgroup float4*)x_sh;
    if (p.has_router_norm != 0u) {
      device const float4* nw4 = (device const float4*)(router_norm_w + d0);
      for (uint i = tid; i < d_len4; i += TG) {
        xsh4[i] = float4(x4[i]) * rstd * nw4[i];
      }
    } else {
      for (uint i = tid; i < d_len4; i += TG) {
        xsh4[i] = float4(x4[i]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint d_u4 = d_len >> 3u;
    const uint d0_u4 = d0 >> 3u;
    for (uint e0 = sg * 2u; e0 < p.E; e0 += NSG * 2u) {
      const uint e1 = e0 + 1u;
      device const uint4* w0 = w_u4_all + size_t(e0) * w_row_u4 + d0_u4;
      device const uint4* w1 = (e1 < p.E) ? (w_u4_all + size_t(e1) * w_row_u4 + d0_u4) : w0;
      float4 a0 = float4(0.0f);
      float4 a1 = float4(0.0f);
      for (uint vi = lane; vi < d_u4; vi += 32u) {
        const float4 fxl = xsh4[vi * 2u];
        const float4 fxh = xsh4[vi * 2u + 1u];
        const uint4 wv0 = w0[vi];
        const uint4 wv1 = w1[vi];
        a0 = fma(fxl, float4(as_type<half4>(uint2(wv0.x, wv0.y))), a0);
        a0 = fma(fxh, float4(as_type<half4>(uint2(wv0.z, wv0.w))), a0);
        a1 = fma(fxl, float4(as_type<half4>(uint2(wv1.x, wv1.y))), a1);
        a1 = fma(fxh, float4(as_type<half4>(uint2(wv1.z, wv1.w))), a1);
      }
      const float s0 = simd_sum((a0.x + a0.y) + (a0.z + a0.w));
      const float s1 = simd_sum((a1.x + a1.y) + (a1.z + a1.w));
      if (lane == 0u) {
        logits_sh[e0] += s0;
        if (e1 < p.E) logits_sh[e1] += s1;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Exact register/SIMD Top-K (E <= 256, K <= 16) + FP32 Softmax in simdgroup 0
  if (sg == 0u) {
    constexpr uint PER_LANE = 8u;  // 8 * 32 = 256 >= E
    float vals[PER_LANE];
    float orig_vals[PER_LANE];
    #pragma unroll
    for (uint j = 0u; j < PER_LANE; ++j) {
      const uint idx = lane + j * 32u;
      const float v = (idx < p.E) ? logits_sh[idx] : -INFINITY;
      vals[j] = v;
      orig_vals[j] = v;
    }

    float my_topk_val = -INFINITY;
    uint my_topk_id = 0u;

    for (uint k = 0u; k < p.K; ++k) {
      float bv = -INFINITY;
      uint bi = 0xFFFFFFFFu;
      #pragma unroll
      for (uint j = 0u; j < PER_LANE; ++j) {
        const uint idx = lane + j * 32u;
        const float v = vals[j];
        if (idx < p.E && (v > bv || (v == bv && idx < bi))) {
          bv = v;
          bi = idx;
        }
      }
      #pragma unroll
      for (ushort off = 16u; off >= 1u; off >>= 1u) {
        const float ov = simd_shuffle_xor(bv, off);
        const uint oi = simd_shuffle_xor(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
          bv = ov;
          bi = oi;
        }
      }
      if (lane == k) {
        my_topk_val = bv;
        my_topk_id = bi;
      }
      #pragma unroll
      for (uint j = 0u; j < PER_LANE; ++j) {
        if ((lane + j * 32u) == bi) vals[j] = -INFINITY;
      }
    }

    const float max_v = simd_broadcast(my_topk_val, ushort(0));
    const float my_exp = (lane < p.K) ? exp(my_topk_val - max_v) : 0.0f;
    float denom = 0.0f;
    if (p.softmax_mode == 1u && p.norm_topk_prob == 0u) {
      float local_sum = 0.0f;
      #pragma unroll
      for (uint j = 0u; j < PER_LANE; ++j) {
        const uint idx = lane + j * 32u;
        if (idx < p.E) local_sum += exp(orig_vals[j] - max_v);
      }
      denom = simd_sum(local_sum);
    } else {
      denom = simd_sum(my_exp);
    }

    if (lane < p.K) {
      float wt = my_exp / denom;
      if (p.has_expert_scale != 0u) {
        wt *= per_expert_scale[my_topk_id];
      }
      const size_t out_off = size_t(m) * p.K + lane;
      out_ids[out_off] = my_topk_id;
      out_weights[out_off] = wt;
    }
  }
}

// 10a-f32. Exact Full-FP32 Single-TG Top-K Router (grid = (M, 1, 1), TG = 256 threads).
//          Uses FP32 w_router[E, H] and optional direct FP32 h_buf input (X_IS_F32=true),
//          eliminating FP16 top-k router tie flips between M=1 decode and M=2..32 DFlash-2 verify!
template <bool X_IS_F32>
kernel void moe_router_topk_f32(device const void* x_raw [[buffer(0)]],
                                device const float* w_router [[buffer(1)]],
                                device const float* router_norm_w [[buffer(2)]],
                                device const float* per_expert_scale [[buffer(3)]],
                                device uint* out_ids [[buffer(4)]],
                                device float* out_weights [[buffer(5)]],
                                constant MoeDims& p [[buffer(6)]],
                                uint m [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
  if (m >= p.M) return;
  constexpr uint TG = 256u;
  constexpr uint NSG = 8u;
  constexpr uint TILE_D = 3072u;

  threadgroup float x_sh[TILE_D];
  threadgroup float logits_sh[256];
  threadgroup float red[16];

  const uint H4 = p.H >> 2u;
  float rstd = 1.0f;
  if (p.has_router_norm != 0u) {
    float ss = 0.0f;
    if (X_IS_F32) {
      device const float4* x4 = (device const float4*)((device const float*)x_raw + size_t(m) * p.H);
      for (uint i = tid; i < H4; i += TG) {
        const float4 v = x4[i];
        ss += dot(v, v);
      }
    } else {
      device const half4* x4 = (device const half4*)((device const half*)x_raw + size_t(m) * p.H);
      for (uint i = tid; i < H4; i += TG) {
        const float4 v = float4(x4[i]);
        ss += dot(v, v);
      }
    }
    const float tot_sq = tg_sum_fast(ss, red, sg, lane, NSG);
    rstd = rsqrt(tot_sq / float(p.H) + p.router_eps);
  }

  for (uint e = tid; e < p.E; e += TG) {
    logits_sh[e] = 0.0f;
  }

  const uint w_row_f4 = p.H >> 2u;
  device const float4* w_f4_all = (device const float4*)w_router;

  for (uint d0 = 0u; d0 < p.H; d0 += TILE_D) {
    const uint d_len = min(TILE_D, p.H - d0);
    const uint d_len4 = d_len >> 2u;
    threadgroup float4* xsh4 = (threadgroup float4*)x_sh;
    if (X_IS_F32) {
      device const float4* x4 = (device const float4*)((device const float*)x_raw + size_t(m) * p.H + d0);
      if (p.has_router_norm != 0u) {
        device const float4* nw4 = (device const float4*)(router_norm_w + d0);
        for (uint i = tid; i < d_len4; i += TG) xsh4[i] = x4[i] * rstd * nw4[i];
      } else {
        for (uint i = tid; i < d_len4; i += TG) xsh4[i] = x4[i];
      }
    } else {
      device const half4* x4 = (device const half4*)((device const half*)x_raw + size_t(m) * p.H + d0);
      if (p.has_router_norm != 0u) {
        device const float4* nw4 = (device const float4*)(router_norm_w + d0);
        for (uint i = tid; i < d_len4; i += TG) xsh4[i] = float4(x4[i]) * rstd * nw4[i];
      } else {
        for (uint i = tid; i < d_len4; i += TG) xsh4[i] = float4(x4[i]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint d0_f4 = d0 >> 2u;
    for (uint e0 = sg * 2u; e0 < p.E; e0 += NSG * 2u) {
      const uint e1 = e0 + 1u;
      device const float4* w0 = w_f4_all + size_t(e0) * w_row_f4 + d0_f4;
      device const float4* w1 = (e1 < p.E) ? (w_f4_all + size_t(e1) * w_row_f4 + d0_f4) : w0;
      float4 a0 = float4(0.0f);
      float4 a1 = float4(0.0f);
      for (uint vi = lane; vi < d_len4; vi += 32u) {
        const float4 fx = xsh4[vi];
        a0 = fma(fx, w0[vi], a0);
        a1 = fma(fx, w1[vi], a1);
      }
      const float s0 = simd_sum((a0.x + a0.y) + (a0.z + a0.w));
      const float s1 = simd_sum((a1.x + a1.y) + (a1.z + a1.w));
      if (lane == 0u) {
        logits_sh[e0] += s0;
        if (e1 < p.E) logits_sh[e1] += s1;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (sg == 0u) {
    constexpr uint PER_LANE = 8u;
    float vals[PER_LANE];
    float orig_vals[PER_LANE];
    #pragma unroll
    for (uint j = 0u; j < PER_LANE; ++j) {
      const uint idx = lane + j * 32u;
      const float v = (idx < p.E) ? logits_sh[idx] : -INFINITY;
      vals[j] = v;
      orig_vals[j] = v;
    }

    float my_topk_val = -INFINITY;
    uint my_topk_id = 0u;
    for (uint k = 0u; k < p.K; ++k) {
      float bv = -INFINITY;
      uint bi = 0xFFFFFFFFu;
      #pragma unroll
      for (uint j = 0u; j < PER_LANE; ++j) {
        const uint idx = lane + j * 32u;
        const float v = vals[j];
        if (idx < p.E && (v > bv || (v == bv && idx < bi))) {
          bv = v;
          bi = idx;
        }
      }
      #pragma unroll
      for (ushort off = 16u; off >= 1u; off >>= 1u) {
        const float ov = simd_shuffle_xor(bv, off);
        const uint oi = simd_shuffle_xor(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
          bv = ov;
          bi = oi;
        }
      }
      if (lane == k) {
        my_topk_val = bv;
        my_topk_id = bi;
      }
      #pragma unroll
      for (uint j = 0u; j < PER_LANE; ++j) {
        if ((lane + j * 32u) == bi) vals[j] = -INFINITY;
      }
    }

    const float max_v = simd_broadcast(my_topk_val, ushort(0));
    const float my_exp = (lane < p.K) ? exp(my_topk_val - max_v) : 0.0f;
    float denom = 0.0f;
    if (p.softmax_mode == 1u && p.norm_topk_prob == 0u) {
      float local_sum = 0.0f;
      #pragma unroll
      for (uint j = 0u; j < PER_LANE; ++j) {
        const uint idx = lane + j * 32u;
        if (idx < p.E) local_sum += exp(orig_vals[j] - max_v);
      }
      denom = simd_sum(local_sum);
    } else {
      denom = simd_sum(my_exp);
    }

    if (lane < p.K) {
      float wt = my_exp / denom;
      if (p.has_expert_scale != 0u) {
        wt *= per_expert_scale[my_topk_id];
      }
      const size_t out_off = size_t(m) * p.K + lane;
      out_ids[out_off] = my_topk_id;
      out_weights[out_off] = wt;
    }
  }
}

template [[host_name("moe_router_topk_f32_x32")]] kernel void moe_router_topk_f32<true>(
    device const void*, device const float*, device const float*, device const float*,
    device uint*, device float*, constant MoeDims&, uint, uint, uint, uint);
template [[host_name("moe_router_topk_f32_x16")]] kernel void moe_router_topk_f32<false>(
    device const void*, device const float*, device const float*, device const float*,
    device uint*, device float*, constant MoeDims&, uint, uint, uint, uint);

// 10b. Fused Expert Gather + Q4 Gate/Up GEMV + SwiGLU/GeGLU -> moe_mid[M*K, I]
//      Dispatched over grid = (ceil(I / 32), M * K, 1), TG = 128 threads (4 SGs, LPR=8, UNROLL_N=2).
//      Reads expert_ids[pair_idx] directly from GPU device buffer (zero CPU sync!).
template <uint GS, int ACT>
kernel void moe_qgemv_gate_up_act(device const half* x [[buffer(0)]],
                                  device const uint* expert_ids [[buffer(1)]],
                                  device const uint4* w_gate [[buffer(2)]],
                                  device const half* s_gate [[buffer(3)]],
                                  device const half* b_gate [[buffer(4)]],
                                  device const uint4* w_up [[buffer(5)]],
                                  device const half* s_up [[buffer(6)]],
                                  device const half* b_up [[buffer(7)]],
                                  device half* moe_mid [[buffer(8)]],
                                  constant MoeDims& p [[buffer(9)]],
                                  uint2 tg [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint TG = 128u;
  constexpr uint NSG = 4u;
  constexpr uint LPR = 8u;
  constexpr uint RPSG = 4u;
  constexpr uint UNROLL_N = 2u;
  constexpr uint U4_PER_G = GS / 32u;
  constexpr uint TILE_D = 3072u;
  constexpr uint TILE_U4 = TILE_D / 32u;

  threadgroup half x_sh[TILE_D];

  const uint r_in_sg = lane / LPR;
  const uint lk = lane & (LPR - 1u);
  const uint row0 = (tg.x * NSG + sg) * (RPSG * UNROLL_N) + r_in_sg;
  const uint pair_idx = tg.y;
  const uint m = pair_idx / p.K;
  const uint e = expert_ids[pair_idx];

  const uint k_groups = p.H / GS;
  const uint k_u4 = p.H >> 5u;

  device const half* x_row = x + size_t(m) * p.H;
  device const uint4* wg4 = w_gate + size_t(e) * p.I * k_u4;
  device const uint4* wu4 = w_up   + size_t(e) * p.I * k_u4;
  device const half* sg_e = s_gate + size_t(e) * p.I * k_groups;
  device const half* bg_e = b_gate + size_t(e) * p.I * k_groups;
  device const half* su_e = s_up   + size_t(e) * p.I * k_groups;
  device const half* bu_e = b_up   + size_t(e) * p.I * k_groups;

  float acc_g[UNROLL_N];
  float acc_u[UNROLL_N];
  #pragma unroll
  for (uint u = 0u; u < UNROLL_N; ++u) {
    acc_g[u] = 0.0f;
    acc_u[u] = 0.0f;
  }

  for (uint u0 = 0u; u0 < k_u4; u0 += TILE_U4) {
    const uint u_len = min(TILE_U4, k_u4 - u0);
    const uint k_len = u_len * 32u;
    const uint k_off = u0 * 32u;

    const uint k_len4 = k_len >> 2u;
    device const half4* xr4 = (device const half4*)(x_row + k_off);
    threadgroup half4* xs4 = (threadgroup half4*)x_sh;
    for (uint i = tid; i < k_len4; i += TG) {
      xs4[i] = xr4[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint lu = lk; lu < u_len; lu += LPR) {
      const uint ku = u0 + lu;
      const uint g = ku / U4_PER_G;
      const threadgroup half* xp = x_sh + lu * 32u;

      const uint row1 = row0 + RPSG;
      const bool ok0 = row0 < p.I;
      const bool ok1 = row1 < p.I;

      const size_t w_off0 = size_t(ok0 ? row0 : 0u) * k_u4 + ku;
      const size_t w_off1 = size_t(ok1 ? row1 : 0u) * k_u4 + ku;
      const uint4 wvg0 = ok0 ? wg4[w_off0] : uint4(0u);
      const uint4 wvu0 = ok0 ? wu4[w_off0] : uint4(0u);
      const uint4 wvg1 = ok1 ? wg4[w_off1] : uint4(0u);
      const uint4 wvu1 = ok1 ? wu4[w_off1] : uint4(0u);

      float2 dg0 = float2(0.0f), du0 = float2(0.0f);
      float2 dg1 = float2(0.0f), du1 = float2(0.0f);
      float2 xs = float2(0.0f);
      #pragma unroll
      for (uint j = 0u; j < 4u; ++j) {
        const uint b = j * 8u;
        const half4 lo4 = *(const threadgroup half4*)(xp + b);
        const half4 hi4 = *(const threadgroup half4*)(xp + b + 4u);
        const float2 x04 = float2(float(lo4.x), float(hi4.x));
        const float2 x15 = float2(float(lo4.y), float(hi4.y));
        const float2 x26 = float2(float(lo4.z), float(hi4.z));
        const float2 x37 = float2(float(lo4.w), float(hi4.w));
        xs += (x04 + x15) + (x26 + x37);
        if (ok0) {
          dg0 = sg_q4_dot8_f32(wvg0[j], x04, x15, x26, x37, dg0);
          du0 = sg_q4_dot8_f32(wvu0[j], x04, x15, x26, x37, du0);
        }
        if (ok1) {
          dg1 = sg_q4_dot8_f32(wvg1[j], x04, x15, x26, x37, dg1);
          du1 = sg_q4_dot8_f32(wvu1[j], x04, x15, x26, x37, du1);
        }
      }
      const float xsum = xs.x + xs.y;
      if (ok0) {
        const size_t sb0 = size_t(row0) * k_groups + g;
        acc_g[0] = fma(float(sg_e[sb0]), dg0.x + dg0.y, fma(float(bg_e[sb0]), xsum, acc_g[0]));
        acc_u[0] = fma(float(su_e[sb0]), du0.x + du0.y, fma(float(bu_e[sb0]), xsum, acc_u[0]));
      }
      if (ok1) {
        const size_t sb1 = size_t(row1) * k_groups + g;
        acc_g[1] = fma(float(sg_e[sb1]), dg1.x + dg1.y, fma(float(bg_e[sb1]), xsum, acc_g[1]));
        acc_u[1] = fma(float(su_e[sb1]), du1.x + du1.y, fma(float(bu_e[sb1]), xsum, acc_u[1]));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  #pragma unroll
  for (uint u = 0u; u < UNROLL_N; ++u) {
    float gv = acc_g[u];
    float uv = acc_u[u];
    gv += simd_shuffle_xor(gv, ushort(1));
    uv += simd_shuffle_xor(uv, ushort(1));
    gv += simd_shuffle_xor(gv, ushort(2));
    uv += simd_shuffle_xor(uv, ushort(2));
    gv += simd_shuffle_xor(gv, ushort(4));
    uv += simd_shuffle_xor(uv, ushort(4));
    const uint row = row0 + u * RPSG;
    if (lk == 0u && row < p.I) {
      moe_mid[size_t(pair_idx) * p.I + row] = half(moe_apply_glu<ACT>(gv, uv));
    }
  }
}

#define INST_MOE_GATE_UP(gs, act, aname) \
  template [[host_name("moe_qgemv_gate_up_" aname "_g" #gs)]] \
  kernel void moe_qgemv_gate_up_act<gs, act>( \
      device const half*, device const uint*, device const uint4*, device const half*, device const half*, \
      device const uint4*, device const half*, device const half*, device half*, constant MoeDims&, \
      uint2, uint, uint, uint);

INST_MOE_GATE_UP(64, 0, "swiglu")
INST_MOE_GATE_UP(64, 1, "geglu")
INST_MOE_GATE_UP(128, 0, "swiglu")
INST_MOE_GATE_UP(128, 1, "geglu")

// 10c. Zero-Atomic Fused Expert Gather + Q4 Down GEMV + Weighted Top-K Reduction + Residual Add
//      Grid = (ceil(H / 16), M, 1), TG = 128 threads (4 SGs, LPR = 8, 16 rows/TG).
//      Computes sum_{k=0}^{K-1} w_k * (W_down[e_k] @ moe_mid[m, k]) in FP32 registers (ZERO atomics!)
//      and writes (OVERWRITE=1) or adds directly to residual stream h_buf (OVERWRITE=0).
template <uint GS, int OVERWRITE>
kernel void moe_qgemv_down_reduce(device const half* moe_mid [[buffer(0)]],
                                  device const uint* expert_ids [[buffer(1)]],
                                  device const float* expert_weights [[buffer(2)]],
                                  device const uint4* w_down [[buffer(3)]],
                                  device const half* s_down [[buffer(4)]],
                                  device const half* b_down [[buffer(5)]],
                                  device float* out_h [[buffer(6)]],
                                  constant MoeDims& p [[buffer(7)]],
                                  uint2 tg [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint TG = 128u;
  constexpr uint NSG = 4u;
  constexpr uint LPR = 8u;
  constexpr uint RPSG = 4u;
  constexpr uint U4_PER_G = GS / 32u;
  constexpr uint FULL_CAP = 6144u;  // 12 KB SRAM: fits Gemma-4 (8*704=5632) & Qwen-MoE (8*768=6144) in 1 barrier!
  constexpr uint TILE_I = 2048u;
  constexpr uint TILE_U4 = TILE_I / 32u;

  threadgroup half h_sh[FULL_CAP];
  threadgroup uint s_eids[16];
  threadgroup float s_wts[16];

  const uint m = tg.y;
  if (tid < p.K) {
    s_eids[tid] = expert_ids[size_t(m) * p.K + tid];
    s_wts[tid] = expert_weights[size_t(m) * p.K + tid];
  }

  const uint r_in_sg = lane / LPR;
  const uint lk = lane & (LPR - 1u);
  const uint row = (tg.x * NSG + sg) * RPSG + r_in_sg;

  const uint k_groups = p.I / GS;
  const uint k_u4 = p.I >> 5u;
  const uint total_mid = p.K * p.I;

  float total = 0.0f;

  if (total_mid <= FULL_CAP) {
    // Fast single-barrier path: preload ALL K experts' moe_mid[m, 0..K-1, :] into SRAM once!
    const uint total_mid4 = total_mid >> 2u;
    device const half4* hm_all4 = (device const half4*)(moe_mid + size_t(m) * total_mid);
    threadgroup half4* hs4 = (threadgroup half4*)h_sh;
    for (uint i = tid; i < total_mid4; i += TG) {
      hs4[i] = hm_all4[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (row < p.H) {
      for (uint k = 0u; k < p.K; ++k) {
        const uint e = s_eids[k];
        const float wk = s_wts[k];
        device const uint4* wd4 = w_down + size_t(e) * p.H * k_u4;
        device const half* sd_e = s_down + size_t(e) * p.H * k_groups;
        device const half* bd_e = b_down + size_t(e) * p.H * k_groups;
        const threadgroup half* hk_sh = h_sh + k * p.I;

        float acc = 0.0f;
        for (uint ku = lk; ku < k_u4; ku += LPR) {
          const uint g = ku / U4_PER_G;
          const threadgroup half* hp = hk_sh + ku * 32u;
          const uint4 wv = wd4[size_t(row) * k_u4 + ku];
          const size_t sb = size_t(row) * k_groups + g;
          const float sc = float(sd_e[sb]);
          const float bi = float(bd_e[sb]);

          float2 dq = float2(0.0f);
          float2 hs = float2(0.0f);
          #pragma unroll
          for (uint j = 0u; j < 4u; ++j) {
            const uint b = j * 8u;
            const half4 lo4 = *(const threadgroup half4*)(hp + b);
            const half4 hi4 = *(const threadgroup half4*)(hp + b + 4u);
            const float2 h04 = float2(float(lo4.x), float(hi4.x));
            const float2 h15 = float2(float(lo4.y), float(hi4.y));
            const float2 h26 = float2(float(lo4.z), float(hi4.z));
            const float2 h37 = float2(float(lo4.w), float(hi4.w));
            hs += (h04 + h15) + (h26 + h37);
            dq = sg_q4_dot8_f32(wv[j], h04, h15, h26, h37, dq);
          }
          acc = fma(sc, dq.x + dq.y, fma(bi, hs.x + hs.y, acc));
        }
        total = fma(wk, acc, total);
      }
    }
  } else {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0u; k < p.K; ++k) {
      const uint e = s_eids[k];
      const float wk = s_wts[k];
      device const half* hm = moe_mid + (size_t(m) * p.K + k) * p.I;
      device const uint4* wd4 = w_down + size_t(e) * p.H * k_u4;
      device const half* sd_e = s_down + size_t(e) * p.H * k_groups;
      device const half* bd_e = b_down + size_t(e) * p.H * k_groups;

      float acc = 0.0f;
      for (uint u0 = 0u; u0 < k_u4; u0 += TILE_U4) {
        const uint u_len = min(TILE_U4, k_u4 - u0);
        const uint k_len = u_len * 32u;
        const uint k_off = u0 * 32u;

        const uint k_len4 = k_len >> 2u;
        device const half4* hm4 = (device const half4*)(hm + k_off);
        threadgroup half4* hs4 = (threadgroup half4*)h_sh;
        for (uint i = tid; i < k_len4; i += TG) {
          hs4[i] = hm4[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row < p.H) {
          for (uint lu = lk; lu < u_len; lu += LPR) {
            const uint ku = u0 + lu;
            const uint g = ku / U4_PER_G;
            const threadgroup half* hp = h_sh + lu * 32u;

            const uint4 wv = wd4[size_t(row) * k_u4 + ku];
            const size_t sb = size_t(row) * k_groups + g;
            const float sc = float(sd_e[sb]);
            const float bi = float(bd_e[sb]);

            float2 dq = float2(0.0f);
            float2 hs = float2(0.0f);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
              const uint b = j * 8u;
              const half4 lo4 = *(const threadgroup half4*)(hp + b);
              const half4 hi4 = *(const threadgroup half4*)(hp + b + 4u);
              const float2 h04 = float2(float(lo4.x), float(hi4.x));
              const float2 h15 = float2(float(lo4.y), float(hi4.y));
              const float2 h26 = float2(float(lo4.z), float(hi4.z));
              const float2 h37 = float2(float(lo4.w), float(hi4.w));
              hs += (h04 + h15) + (h26 + h37);
              dq = sg_q4_dot8_f32(wv[j], h04, h15, h26, h37, dq);
            }
            acc = fma(sc, dq.x + dq.y, fma(bi, hs.x + hs.y, acc));
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      total = fma(wk, acc, total);
    }
  }

  total += simd_shuffle_xor(total, ushort(1));
  total += simd_shuffle_xor(total, ushort(2));
  total += simd_shuffle_xor(total, ushort(4));
  if (lk == 0u && row < p.H) {
    const size_t idx = size_t(m) * p.H + row;
    if (OVERWRITE != 0) {
      out_h[idx] = total;
    } else {
      out_h[idx] += total;
    }
  }
}

#define INST_MOE_DOWN(gs, ow, owname) \
  template [[host_name("moe_qgemv_down_reduce_" owname "_g" #gs)]] \
  kernel void moe_qgemv_down_reduce<gs, ow>( \
      device const half*, device const uint*, device const float*, \
      device const uint4*, device const half*, device const half*, \
      device float*, constant MoeDims&, uint2, uint, uint, uint);

INST_MOE_DOWN(64, 0, "add")
INST_MOE_DOWN(64, 1, "set")
INST_MOE_DOWN(128, 0, "add")
INST_MOE_DOWN(128, 1, "set")

// 10d. Expert-Coalesced Multi-Token MoE Bucketing + Grouped Gate/Up + Grouped Down-Reduce
//      Streams each unique active expert's 4-bit weights ONCE across all M=2..64 tokens!
//      Single-TG CSR builder (grid = (1, 1, 1), TG = 256, zero CPU sync, M*K <= 512, E <= 256).
kernel void moe_build_buckets(device const uint* expert_ids [[buffer(0)]],
                              device const float* expert_weights [[buffer(1)]],
                              device uint* bucket_expert [[buffer(2)]],
                              device uint* bucket_start [[buffer(3)]],
                              device uint* bucket_count [[buffer(4)]],
                              device uint* bucket_meta [[buffer(5)]],
                              device uint* sorted_tokens [[buffer(6)]],
                              device uint* sorted_slots [[buffer(7)]],
                              device float* sorted_weights [[buffer(8)]],
                              constant MoeDims& p [[buffer(9)]],
                              uint tid [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint counts[256];
  threadgroup atomic_uint offsets[256];

  if (tid < 256u) {
    atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&offsets[tid], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint total_slots = p.M * p.K;
  for (uint s = tid; s < total_slots; s += 256u) {
    const uint e = expert_ids[s];
    if (e < p.E) {
      atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint nb = 0u;
    uint cur = 0u;
    for (uint e = 0u; e < p.E; ++e) {
      const uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
      if (c > 0u) {
        bucket_expert[nb] = e;
        bucket_start[nb] = cur;
        bucket_count[nb] = c;
        atomic_store_explicit(&offsets[e], cur, memory_order_relaxed);
        cur += c;
        ++nb;
      }
    }
    bucket_meta[0] = nb;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint s = tid; s < total_slots; s += 256u) {
    const uint e = expert_ids[s];
    if (e < p.E) {
      const uint pos = atomic_fetch_add_explicit(&offsets[e], 1u, memory_order_relaxed);
      sorted_tokens[pos] = s / p.K;
      sorted_slots[pos] = s;
      sorted_weights[pos] = expert_weights[s];
    }
  }
}

template <uint MB, uint GS, int ACT>
inline void sg_moe_grouped_glu_chunk(uint m_c, uint row, uint d_ff, uint k_dim, uint k_u4,
                                     uint k_groups, uint tid, uint lk,
                                     const threadgroup uint* tok_sh,
                                     const threadgroup uint* slot_sh,
                                     threadgroup half* x_sh,
                                     device const half* x,
                                     device const uint4* wg4, device const uint4* wu4,
                                     device const half* sg_e, device const half* bg_e,
                                     device const half* su_e, device const half* bu_e,
                                     device half* moe_mid) {
  constexpr uint TG = 128u;
  constexpr uint LPR = 8u;
  constexpr uint U4_PER_G = GS / 32u;
  constexpr uint TILE_U4 = 24u;  // 768 halves/tok -> 12 KB SRAM for MB=8

  float acc_g[MB];
  float acc_u[MB];
  #pragma unroll
  for (uint m = 0u; m < MB; ++m) {
    acc_g[m] = 0.0f;
    acc_u[m] = 0.0f;
  }

  for (uint u0 = 0u; u0 < k_u4; u0 += TILE_U4) {
    const uint u_len = min(TILE_U4, k_u4 - u0);
    const uint k_len = u_len * 32u;
    const uint k_off = u0 * 32u;
    const uint k_len4 = k_len >> 2u;
    const uint total_el4 = m_c * k_len4;

    threadgroup half4* xs4 = (threadgroup half4*)x_sh;
    for (uint idx = tid; idx < total_el4; idx += TG) {
      const uint lm = idx / k_len4;
      const uint lk4 = idx - lm * k_len4;
      device const half4* xr4 = (device const half4*)(x + size_t(tok_sh[lm]) * k_dim + k_off);
      xs4[idx] = xr4[lk4];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (row < d_ff) {
      for (uint lu = lk; lu < u_len; lu += LPR) {
        const uint ku = u0 + lu;
        const uint g = ku / U4_PER_G;
        const uint x_sub_off = lu * 32u;

        const size_t w_off = size_t(row) * k_u4 + ku;
        const uint4 wvg = wg4[w_off];
        const uint4 wvu = wu4[w_off];
        const size_t sb = size_t(row) * k_groups + g;
        const float sc_g = float(sg_e[sb]), bi_g = float(bg_e[sb]);
        const float sc_u = float(su_e[sb]), bi_u = float(bu_e[sb]);

        float2 tg_m[MB];
        float2 tu_m[MB];
        float2 xs_m[MB];
        #pragma unroll
        for (uint m = 0u; m < MB; ++m) {
          tg_m[m] = float2(0.0f);
          tu_m[m] = float2(0.0f);
          xs_m[m] = float2(0.0f);
        }

        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
          const uint pg = wvg[j], pg8 = pg >> 8u;
          const float2 qg04 = float2(as_type<half2>((pg  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h));
          const float2 qg15 = float2(as_type<half2>((pg  & 0x00F000F0u) | 0x54005400u) - half2(64.0h));
          const float2 qg26 = float2(as_type<half2>((pg8 & 0x000F000Fu) | 0x64006400u) - half2(1024.0h));
          const float2 qg37 = float2(as_type<half2>((pg8 & 0x00F000F0u) | 0x54005400u) - half2(64.0h));

          const uint pu = wvu[j], pu8 = pu >> 8u;
          const float2 qu04 = float2(as_type<half2>((pu  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h));
          const float2 qu15 = float2(as_type<half2>((pu  & 0x00F000F0u) | 0x54005400u) - half2(64.0h));
          const float2 qu26 = float2(as_type<half2>((pu8 & 0x000F000Fu) | 0x64006400u) - half2(1024.0h));
          const float2 qu37 = float2(as_type<half2>((pu8 & 0x00F000F0u) | 0x54005400u) - half2(64.0h));

          const uint b = x_sub_off + j * 8u;
          #pragma unroll
          for (uint m = 0u; m < MB; ++m) {
            const uint eff_m = (m < m_c) ? m : 0u;
            const threadgroup half* xp = x_sh + eff_m * k_len + b;
            const half4 lo4 = *(const threadgroup half4*)(xp);
            const half4 hi4 = *(const threadgroup half4*)(xp + 4u);
            const float2 a = float2(float(lo4.x), float(hi4.x));
            const float2 c = float2(float(lo4.y), float(hi4.y));
            const float2 d = float2(float(lo4.z), float(hi4.z));
            const float2 f = float2(float(lo4.w), float(hi4.w));
            xs_m[m] += (a + c) + (d + f);
            tg_m[m] = fma(qg04, a, fma(qg15, c, fma(qg26, d, fma(qg37, f, tg_m[m]))));
            tu_m[m] = fma(qu04, a, fma(qu15, c, fma(qu26, d, fma(qu37, f, tu_m[m]))));
          }
        }

        #pragma unroll
        for (uint m = 0u; m < MB; ++m) {
          const float xs = xs_m[m].x + xs_m[m].y;
          acc_g[m] = fma(sc_g, tg_m[m].x + tg_m[m].y, fma(bi_g, xs, acc_g[m]));
          acc_u[m] = fma(sc_u, tu_m[m].x + tu_m[m].y, fma(bi_u, xs, acc_u[m]));
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  #pragma unroll
  for (uint m = 0u; m < MB; ++m) {
    float gv = acc_g[m];
    float uv = acc_u[m];
    gv += simd_shuffle_xor(gv, ushort(1));
    uv += simd_shuffle_xor(uv, ushort(1));
    gv += simd_shuffle_xor(gv, ushort(2));
    uv += simd_shuffle_xor(uv, ushort(2));
    gv += simd_shuffle_xor(gv, ushort(4));
    uv += simd_shuffle_xor(uv, ushort(4));
    if (lk == 0u && row < d_ff && m < m_c) {
      moe_mid[size_t(slot_sh[m]) * d_ff + row] = half(moe_apply_glu<ACT>(gv, uv));
    }
  }
}

template <uint GS, int ACT>
kernel void moe_grouped_gate_up_act(device const half* x [[buffer(0)]],
                                    device const uint* bucket_expert [[buffer(1)]],
                                    device const uint* bucket_start [[buffer(2)]],
                                    device const uint* bucket_count [[buffer(3)]],
                                    device const uint* bucket_meta [[buffer(4)]],
                                    device const uint* sorted_tokens [[buffer(5)]],
                                    device const uint* sorted_slots [[buffer(6)]],
                                    device const uint4* w_gate [[buffer(7)]],
                                    device const half* s_gate [[buffer(8)]],
                                    device const half* b_gate [[buffer(9)]],
                                    device const uint4* w_up [[buffer(10)]],
                                    device const half* s_up [[buffer(11)]],
                                    device const half* b_up [[buffer(12)]],
                                    device half* moe_mid [[buffer(13)]],
                                    constant MoeDims& p [[buffer(14)]],
                                    uint2 tg [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
  const uint b = tg.y;
  if (b >= bucket_meta[0]) return;

  constexpr uint NSG = 4u;
  constexpr uint LPR = 8u;
  constexpr uint RPSG = 4u;
  constexpr uint M_CHUNK = 8u;

  threadgroup uint tok_sh[M_CHUNK];
  threadgroup uint slot_sh[M_CHUNK];
  threadgroup half x_sh[M_CHUNK * 768u];  // 12 KB SRAM

  const uint r_in_sg = lane / LPR;
  const uint lk = lane & (LPR - 1u);
  const uint row = (tg.x * NSG + sg) * RPSG + r_in_sg;

  const uint e = bucket_expert[b];
  const uint start = bucket_start[b];
  const uint cnt = bucket_count[b];
  const uint k_groups = p.H / GS;
  const uint k_u4 = p.H >> 5u;

  device const uint4* wg4 = w_gate + size_t(e) * p.I * k_u4;
  device const uint4* wu4 = w_up   + size_t(e) * p.I * k_u4;
  device const half* sg_e = s_gate + size_t(e) * p.I * k_groups;
  device const half* bg_e = b_gate + size_t(e) * p.I * k_groups;
  device const half* su_e = s_up   + size_t(e) * p.I * k_groups;
  device const half* bu_e = b_up   + size_t(e) * p.I * k_groups;

  for (uint j0 = 0u; j0 < cnt; j0 += M_CHUNK) {
    const uint m_c = min(M_CHUNK, cnt - j0);
    if (tid < m_c) {
      tok_sh[tid] = sorted_tokens[start + j0 + tid];
      slot_sh[tid] = sorted_slots[start + j0 + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (m_c == 1u) {
      sg_moe_grouped_glu_chunk<1u, GS, ACT>(m_c, row, p.I, p.H, k_u4, k_groups, tid, lk,
                                            tok_sh, slot_sh, x_sh, x, wg4, wu4,
                                            sg_e, bg_e, su_e, bu_e, moe_mid);
    } else if (m_c == 2u) {
      sg_moe_grouped_glu_chunk<2u, GS, ACT>(m_c, row, p.I, p.H, k_u4, k_groups, tid, lk,
                                            tok_sh, slot_sh, x_sh, x, wg4, wu4,
                                            sg_e, bg_e, su_e, bu_e, moe_mid);
    } else if (m_c == 3u) {
      sg_moe_grouped_glu_chunk<3u, GS, ACT>(m_c, row, p.I, p.H, k_u4, k_groups, tid, lk,
                                            tok_sh, slot_sh, x_sh, x, wg4, wu4,
                                            sg_e, bg_e, su_e, bu_e, moe_mid);
    } else if (m_c == 4u) {
      sg_moe_grouped_glu_chunk<4u, GS, ACT>(m_c, row, p.I, p.H, k_u4, k_groups, tid, lk,
                                            tok_sh, slot_sh, x_sh, x, wg4, wu4,
                                            sg_e, bg_e, su_e, bu_e, moe_mid);
    } else {
      sg_moe_grouped_glu_chunk<8u, GS, ACT>(m_c, row, p.I, p.H, k_u4, k_groups, tid, lk,
                                            tok_sh, slot_sh, x_sh, x, wg4, wu4,
                                            sg_e, bg_e, su_e, bu_e, moe_mid);
    }
    if (j0 + M_CHUNK < cnt) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

#define INST_MOE_GRP_GATE_UP(gs, act, aname) \
  template [[host_name("moe_grouped_gate_up_" aname "_g" #gs)]] \
  kernel void moe_grouped_gate_up_act<gs, act>( \
      device const half*, device const uint*, device const uint*, device const uint*, \
      device const uint*, device const uint*, device const uint*, device const uint4*, \
      device const half*, device const half*, device const uint4*, device const half*, \
      device const half*, device half*, constant MoeDims&, uint2, uint, uint, uint);

INST_MOE_GRP_GATE_UP(64, 0, "swiglu")
INST_MOE_GRP_GATE_UP(64, 1, "geglu")
INST_MOE_GRP_GATE_UP(128, 0, "swiglu")
INST_MOE_GRP_GATE_UP(128, 1, "geglu")

template <uint MB, uint GS>
inline void sg_moe_grouped_down_chunk(uint m_c, uint row, uint d_out, uint d_ff, uint k_u4,
                                      uint k_groups, uint tid, uint lk,
                                      const threadgroup uint* slot_sh,
                                      const threadgroup float* wt_sh,
                                      threadgroup half* h_sh,
                                      device const half* moe_mid,
                                      device const uint4* wd4,
                                      device const half* sd_e, device const half* bd_e,
                                      device float* slot_out) {
  constexpr uint TG = 128u;
  constexpr uint LPR = 8u;
  constexpr uint U4_PER_G = GS / 32u;
  constexpr uint TILE_U4 = 24u;  // 768 halves/tok -> covers I=704 & I=768 in 1 pass!

  float acc[MB];
  #pragma unroll
  for (uint m = 0u; m < MB; ++m) acc[m] = 0.0f;

  for (uint u0 = 0u; u0 < k_u4; u0 += TILE_U4) {
    const uint u_len = min(TILE_U4, k_u4 - u0);
    const uint k_len = u_len * 32u;
    const uint k_off = u0 * 32u;
    const uint k_len4 = k_len >> 2u;
    const uint total_el4 = m_c * k_len4;

    threadgroup half4* hs4 = (threadgroup half4*)h_sh;
    for (uint idx = tid; idx < total_el4; idx += TG) {
      const uint lm = idx / k_len4;
      const uint lk4 = idx - lm * k_len4;
      device const half4* hr4 = (device const half4*)(moe_mid + size_t(slot_sh[lm]) * d_ff + k_off);
      hs4[idx] = hr4[lk4];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (row < d_out) {
      for (uint lu = lk; lu < u_len; lu += LPR) {
        const uint ku = u0 + lu;
        const uint g = ku / U4_PER_G;
        const uint h_sub_off = lu * 32u;

        const uint4 wv = wd4[size_t(row) * k_u4 + ku];
        const size_t sb = size_t(row) * k_groups + g;
        const float sc = float(sd_e[sb]);
        const float bi = float(bd_e[sb]);

        float2 dq_m[MB];
        float2 xs_m[MB];
        #pragma unroll
        for (uint m = 0u; m < MB; ++m) {
          dq_m[m] = float2(0.0f);
          xs_m[m] = float2(0.0f);
        }

        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
          const uint p = wv[j], p8 = p >> 8u;
          const float2 q04 = float2(as_type<half2>((p  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h));
          const float2 q15 = float2(as_type<half2>((p  & 0x00F000F0u) | 0x54005400u) - half2(64.0h));
          const float2 q26 = float2(as_type<half2>((p8 & 0x000F000Fu) | 0x64006400u) - half2(1024.0h));
          const float2 q37 = float2(as_type<half2>((p8 & 0x00F000F0u) | 0x54005400u) - half2(64.0h));

          const uint b = h_sub_off + j * 8u;
          #pragma unroll
          for (uint m = 0u; m < MB; ++m) {
            const uint eff_m = (m < m_c) ? m : 0u;
            const threadgroup half* hp = h_sh + eff_m * k_len + b;
            const half4 lo4 = *(const threadgroup half4*)(hp);
            const half4 hi4 = *(const threadgroup half4*)(hp + 4u);
            const float2 a = float2(float(lo4.x), float(hi4.x));
            const float2 c = float2(float(lo4.y), float(hi4.y));
            const float2 d = float2(float(lo4.z), float(hi4.z));
            const float2 f = float2(float(lo4.w), float(hi4.w));
            xs_m[m] += (a + c) + (d + f);
            dq_m[m] = fma(q04, a, fma(q15, c, fma(q26, d, fma(q37, f, dq_m[m]))));
          }
        }

        #pragma unroll
        for (uint m = 0u; m < MB; ++m) {
          acc[m] = fma(sc, dq_m[m].x + dq_m[m].y, fma(bi, xs_m[m].x + xs_m[m].y, acc[m]));
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  #pragma unroll
  for (uint m = 0u; m < MB; ++m) {
    float v = acc[m];
    v += simd_shuffle_xor(v, ushort(1));
    v += simd_shuffle_xor(v, ushort(2));
    v += simd_shuffle_xor(v, ushort(4));
    if (lk == 0u && row < d_out && m < m_c) {
      // Deterministic zero-atomic per-slot FP32 output (summed in exact k=0..K-1 order by moe_slot_reduce_f32)
      const size_t out_off = size_t(slot_sh[m]) * d_out + row;
      slot_out[out_off] = wt_sh[m] * v;
    }
  }
}

template <uint GS>
kernel void moe_grouped_down_reduce(device const half* moe_mid [[buffer(0)]],
                                    device const uint* bucket_expert [[buffer(1)]],
                                    device const uint* bucket_start [[buffer(2)]],
                                    device const uint* bucket_count [[buffer(3)]],
                                    device const uint* bucket_meta [[buffer(4)]],
                                    device const uint* sorted_tokens [[buffer(5)]],
                                    device const uint* sorted_slots [[buffer(6)]],
                                    device const float* sorted_weights [[buffer(7)]],
                                    device const uint4* w_down [[buffer(8)]],
                                    device const half* s_down [[buffer(9)]],
                                    device const half* b_down [[buffer(10)]],
                                    device float* slot_out [[buffer(11)]],
                                    constant MoeDims& p [[buffer(12)]],
                                    uint2 tg [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
  (void)sorted_tokens;
  const uint b = tg.y;
  if (b >= bucket_meta[0]) return;

  constexpr uint NSG = 4u;
  constexpr uint LPR = 8u;
  constexpr uint RPSG = 4u;
  constexpr uint M_CHUNK = 8u;

  threadgroup uint slot_sh[M_CHUNK];
  threadgroup float wt_sh[M_CHUNK];
  threadgroup half h_sh[M_CHUNK * 768u];  // 12 KB SRAM

  const uint r_in_sg = lane / LPR;
  const uint lk = lane & (LPR - 1u);
  const uint row = (tg.x * NSG + sg) * RPSG + r_in_sg;

  const uint e = bucket_expert[b];
  const uint start = bucket_start[b];
  const uint cnt = bucket_count[b];
  const uint k_groups = p.I / GS;
  const uint k_u4 = p.I >> 5u;

  device const uint4* wd4 = w_down + size_t(e) * p.H * k_u4;
  device const half* sd_e = s_down + size_t(e) * p.H * k_groups;
  device const half* bd_e = b_down + size_t(e) * p.H * k_groups;

  for (uint j0 = 0u; j0 < cnt; j0 += M_CHUNK) {
    const uint m_c = min(M_CHUNK, cnt - j0);
    if (tid < m_c) {
      slot_sh[tid] = sorted_slots[start + j0 + tid];
      wt_sh[tid] = sorted_weights[start + j0 + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (m_c == 1u) {
      sg_moe_grouped_down_chunk<1u, GS>(m_c, row, p.H, p.I, k_u4, k_groups, tid, lk,
                                        slot_sh, wt_sh, h_sh, moe_mid, wd4, sd_e, bd_e, slot_out);
    } else if (m_c == 2u) {
      sg_moe_grouped_down_chunk<2u, GS>(m_c, row, p.H, p.I, k_u4, k_groups, tid, lk,
                                        slot_sh, wt_sh, h_sh, moe_mid, wd4, sd_e, bd_e, slot_out);
    } else if (m_c == 3u) {
      sg_moe_grouped_down_chunk<3u, GS>(m_c, row, p.H, p.I, k_u4, k_groups, tid, lk,
                                        slot_sh, wt_sh, h_sh, moe_mid, wd4, sd_e, bd_e, slot_out);
    } else if (m_c == 4u) {
      sg_moe_grouped_down_chunk<4u, GS>(m_c, row, p.H, p.I, k_u4, k_groups, tid, lk,
                                        slot_sh, wt_sh, h_sh, moe_mid, wd4, sd_e, bd_e, slot_out);
    } else {
      sg_moe_grouped_down_chunk<8u, GS>(m_c, row, p.H, p.I, k_u4, k_groups, tid, lk,
                                        slot_sh, wt_sh, h_sh, moe_mid, wd4, sd_e, bd_e, slot_out);
    }
    if (j0 + M_CHUNK < cnt) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

template [[host_name("moe_grouped_down_reduce_g64")]] kernel void moe_grouped_down_reduce<64>(
    device const half*, device const uint*, device const uint*, device const uint*,
    device const uint*, device const uint*, device const uint*, device const float*,
    device const uint4*, device const half*, device const half*, device float*,
    constant MoeDims&, uint2, uint, uint, uint);
template [[host_name("moe_grouped_down_reduce_g128")]] kernel void moe_grouped_down_reduce<128>(
    device const half*, device const uint*, device const uint*, device const uint*,
    device const uint*, device const uint*, device const uint*, device const float*,
    device const uint4*, device const half*, device const half*, device float*,
    constant MoeDims&, uint2, uint, uint, uint);

// Deterministic Zero-Atomic FP32 Slot Reduce for M in 2..31:
// out_h[m, h] (+)= sum_{k=0}^{K-1} slot_out[m*K + k, h] (bit-exact k=0..K-1 order matching M=1!).
template <int OVERWRITE>
kernel void moe_slot_reduce_f32(device const float4* slot_out4 [[buffer(0)]],
                                device float4* out_h4 [[buffer(1)]],
                                constant MoeDims& p [[buffer(2)]],
                                uint2 g [[thread_position_in_grid]]) {
  const uint h4 = p.H >> 2u;
  if (g.x >= h4 || g.y >= p.M) return;
  const uint m = g.y;
  const size_t base_s = size_t(m) * p.K;
  float4 acc = float4(0.0f);
  for (uint k = 0u; k < p.K; ++k) {
    acc += slot_out4[(base_s + k) * h4 + g.x];
  }
  const size_t out_idx = size_t(m) * h4 + g.x;
  if (OVERWRITE != 0) {
    out_h4[out_idx] = acc;
  } else {
    out_h4[out_idx] += acc;
  }
}

template [[host_name("moe_slot_reduce_add")]] kernel void moe_slot_reduce_f32<0>(
    device const float4*, device float4*, constant MoeDims&, uint2);
template [[host_name("moe_slot_reduce_set")]] kernel void moe_slot_reduce_f32<1>(
    device const float4*, device float4*, constant MoeDims&, uint2);

// 10d+. Batched Metal 4 NAX Prefill MoE Suite (router NAX + flat TM=32 tile queue +
//       zero-repack NAX gate_up_act + zero-SRAM-K-loop NAX down_reduce)
//       Eliminates 32x redundant expert weight reads at L=2048 and hits ~25-30 TFLOP/s NAX!

// Batched NAX Top-K Router (grid = (ceil(M / 16), 1, 1), TG = 256 = 8 SGs, E multiple of 32 <= 256).
kernel void moe_router_nax_topk(device const half* x [[buffer(0)]],
                                device const half* w_router [[buffer(1)]],
                                device const float* router_norm_w [[buffer(2)]],
                                device const float* per_expert_scale [[buffer(3)]],
                                device uint* out_ids [[buffer(4)]],
                                device float* out_weights [[buffer(5)]],
                                constant MoeDims& p [[buffer(6)]],
                                uint tg [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint TM = 16u;
  constexpr uint TN = 32u;
  constexpr uint KC = 32u;
  const uint m0 = tg * TM;
  if (m0 >= p.M) return;

  threadgroup float rstd_sh[TM];
  threadgroup float x_sh[TM * KC];
  threadgroup float logits_sh[TM * 256u];

  const uint H4 = p.H >> 2u;
  if (p.has_router_norm != 0u) {
    #pragma unroll
    for (uint sub = 0u; sub < 2u; ++sub) {
      const uint r = sg * 2u + sub;
      const uint m = min(m0 + r, p.M - 1u);
      device const half4* x4 = (device const half4*)(x + size_t(m) * p.H);
      float ss = 0.0f;
      for (uint i = lane; i < H4; i += 32u) {
        const float4 v = float4(x4[i]);
        ss += dot(v, v);
      }
      const float tot = simd_sum(ss);
      if (lane == 0u) rstd_sh[r] = rsqrt(tot / float(p.H) + p.router_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Exact FP32 x FP16 -> FP32 NAX matmul (zero half4 truncation of tiny router_norm_w, 0.12 ms @ M=2048!)
  constexpr auto desc = matmul2d_descriptor(
      TM, TN, KC, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  using XTG = tensor<threadgroup float, extents<int32_t, KC, TM>, tensor_inline>;
  using WDEV = tensor<device half, extents<int32_t, KC, TN>, tensor_inline>;
  auto cL = op.template get_destination_cooperative_tensor<XTG, WDEV, float>();
  const uint e0 = sg * TN;
  const bool sg_active = (e0 < p.E);
  if (sg_active) {
    for (uint16_t i = 0; i < cL.get_capacity(); ++i) {
      if (cL.is_valid_element(i)) cL[i] = 0.0f;
    }
  }

  threadgroup float4* x_sh4 = (threadgroup float4*)x_sh;
  const uint xr = tid >> 3u;    // 0..15 (active for tid < 128)
  const uint xc4 = tid & 7u;    // 0..7 (8 float4 = 32 cols)
  const uint xm = min(m0 + (xr & 15u), p.M - 1u);
  const float x_rstd = (p.has_router_norm != 0u) ? rstd_sh[xr & 15u] : 1.0f;
  device const half4* xr_base4 = (device const half4*)(x + size_t(xm) * p.H);
  device const float4* rnw4 = (device const float4*)router_norm_w;

  for (uint d0 = 0u; d0 < p.H; d0 += KC) {
    if (tid < 128u) {
      const uint d4 = (d0 >> 2u) + xc4;
      float4 xv = float4(xr_base4[d4]);
      if (p.has_router_norm != 0u) {
        xv = xv * x_rstd * rnw4[d4];
      }
      x_sh4[tid] = xv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_active) {
      XTG tX(x_sh, extents<int32_t, KC, TM>(), array<int32_t, 2>{1, int32_t(KC)});
      WDEV tW((device half*)w_router + size_t(e0) * p.H + d0,
              extents<int32_t, KC, TN>(), array<int32_t, 2>{1, int32_t(p.H)});
      op.run(tX, tW, cL);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (sg_active) {
    for (uint16_t i = 0; i < cL.get_capacity(); ++i) {
      if (cL.is_valid_element(i)) {
        const auto ix = cL.get_multidimensional_index(i);
        logits_sh[ix[1] * 256u + e0 + ix[0]] = cL[i];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Each SG runs exact SIMD Top-K + FP32 Softmax for 2 rows in parallel!
  constexpr uint PER_LANE = 8u;
  #pragma unroll
  for (uint sub = 0u; sub < 2u; ++sub) {
    const uint r = sg * 2u + sub;
    const uint m = m0 + r;
    if (m >= p.M) continue;
    threadgroup const float* lrow = logits_sh + r * 256u;

    float vals[PER_LANE];
    float orig_vals[PER_LANE];
    #pragma unroll
    for (uint j = 0u; j < PER_LANE; ++j) {
      const uint idx = lane + j * 32u;
      const float v = (idx < p.E) ? lrow[idx] : -INFINITY;
      vals[j] = v;
      orig_vals[j] = v;
    }

    float my_topk_val = -INFINITY;
    uint my_topk_id = 0u;
    for (uint k = 0u; k < p.K; ++k) {
      float bv = -INFINITY;
      uint bi = 0xFFFFFFFFu;
      #pragma unroll
      for (uint j = 0u; j < PER_LANE; ++j) {
        const uint idx = lane + j * 32u;
        const float v = vals[j];
        if (idx < p.E && (v > bv || (v == bv && idx < bi))) {
          bv = v;
          bi = idx;
        }
      }
      #pragma unroll
      for (ushort off = 16u; off >= 1u; off >>= 1u) {
        const float ov = simd_shuffle_xor(bv, off);
        const uint oi = simd_shuffle_xor(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
          bv = ov;
          bi = oi;
        }
      }
      if (lane == k) {
        my_topk_val = bv;
        my_topk_id = bi;
      }
      #pragma unroll
      for (uint j = 0u; j < PER_LANE; ++j) {
        if ((lane + j * 32u) == bi) vals[j] = -INFINITY;
      }
    }

    const float max_v = simd_broadcast(my_topk_val, ushort(0));
    const float my_exp = (lane < p.K) ? exp(my_topk_val - max_v) : 0.0f;
    float denom = 0.0f;
    if (p.softmax_mode == 1u && p.norm_topk_prob == 0u) {
      float local_sum = 0.0f;
      #pragma unroll
      for (uint j = 0u; j < PER_LANE; ++j) {
        const uint idx = lane + j * 32u;
        if (idx < p.E) local_sum += exp(orig_vals[j] - max_v);
      }
      denom = simd_sum(local_sum);
    } else {
      denom = simd_sum(my_exp);
    }

    if (lane < p.K) {
      float wt = my_exp / denom;
      if (p.has_expert_scale != 0u) wt *= per_expert_scale[my_topk_id];
      const size_t out_off = size_t(m) * p.K + lane;
      out_ids[out_off] = my_topk_id;
      out_weights[out_off] = wt;
    }
  }
}

// Single-TG CSR bucket + flat TM_TILE=128 tile-queue + inverse-slot map builder (zero atomics in down!).
kernel void moe_build_buckets_tiled(device const uint* expert_ids [[buffer(0)]],
                                    device const float* expert_weights [[buffer(1)]],
                                    device uint* bucket_meta [[buffer(2)]],
                                    device uint* sorted_tokens [[buffer(3)]],
                                    device uint* slot_to_sorted [[buffer(4)]],
                                    device uint* tile_expert [[buffer(5)]],
                                    device uint* tile_start [[buffer(6)]],
                                    device uint* tile_count [[buffer(7)]],
                                    constant MoeDims& p [[buffer(8)]],
                                    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint counts[256];
  threadgroup atomic_uint offsets[256];

  if (tid < 256u) {
    atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&offsets[tid], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint total_slots = p.M * p.K;
  for (uint s = tid; s < total_slots; s += 256u) {
    const uint e = expert_ids[s];
    if (e < p.E) atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint nb = 0u, cur = 0u, nt = 0u;
    for (uint e = 0u; e < p.E; ++e) {
      const uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
      if (c > 0u) {
        atomic_store_explicit(&offsets[e], cur, memory_order_relaxed);
        for (uint j0 = 0u; j0 < c; j0 += 64u) {
          tile_expert[nt] = e;
          tile_start[nt] = cur + j0;
          tile_count[nt] = min(64u, c - j0);
          ++nt;
        }
        cur += c;
        ++nb;
      }
    }
    bucket_meta[0] = nb;
    bucket_meta[1] = nt;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint s = tid; s < total_slots; s += 256u) {
    const uint e = expert_ids[s];
    if (e < p.E) {
      const uint pos = atomic_fetch_add_explicit(&offsets[e], 1u, memory_order_relaxed);
      sorted_tokens[pos] = s / p.K;
      slot_to_sorted[s] = pos;
    }
  }
}

// Coalesced uint4 gather of x[sorted_tokens[pos], :] -> moe_io[pos, :] (Grid = (H/8, total_slots, 1))
kernel void moe_gather_x_u4(device const uint4* x4 [[buffer(0)]],
                            device const uint* sorted_tokens [[buffer(1)]],
                            device uint4* dst4 [[buffer(2)]],
                            constant MoeDims& p [[buffer(3)]],
                            uint2 g [[thread_position_in_grid]]) {
  const uint h_u4 = p.H >> 3u;
  const uint total_slots = p.M * p.K;
  if (g.x >= h_u4 || g.y >= total_slots) return;
  const uint tok = sorted_tokens[g.y];
  dst4[size_t(g.y) * h_u4 + g.x] = x4[size_t(tok) * h_u4 + g.x];
}

// Unified 2D-Tiled Metal 4 NAX MoE Projection: BM=64, BN=64, BK=64 with execution_simdgroups<4>!
// Grid = (max_tiles, ceil(N_out / 64), 1), TG = (128, 1, 1):
//   tg.x = tile_id (innermost!) -> sibling tiles of the SAME expert & N-strip execute concurrently ->
//   100% L2/SLC weight hit (1.0x DRAM weight stream!) + 23.7 TFLOP/s NAX (beats MLX gather_qmm!).
//   Only 8 KB SRAM (sW), direct XDEV L1D reads, exact native MLX 3D Q4 affine (gs=64 & gs=128).
// EPI: 0 = overwrite Y (gate / down), 1 = in-place SwiGLU(Y, up), 2 = in-place GeGLU(Y, up).
template <uint GS, int EPI>
kernel void moe_nax_proj(device const half* X [[buffer(0)]],
                         device const uint* bucket_meta [[buffer(1)]],
                         device const uint* tile_expert [[buffer(2)]],
                         device const uint* tile_start_buf [[buffer(3)]],
                         device const uint* tile_count_buf [[buffer(4)]],
                         device const uint* W [[buffer(5)]],
                         device const half* S [[buffer(6)]],
                         device const half* B [[buffer(7)]],
                         device half* Y [[buffer(8)]],
                         constant MoeDims& p [[buffer(9)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
  const uint tile_id = tg.x;
  if (tile_id >= bucket_meta[1]) return;

  constexpr uint BM = 64u;
  constexpr uint BN = 64u;
  constexpr uint BK = 64u;
  constexpr half2 z0 = half2(1024.0h);
  constexpr half2 z1 = half2(64.0h);

  const uint K_in = p.H;
  const uint N_out = p.I;
  const uint n0 = tg.y * BN;
  if (n0 >= N_out) return;

  threadgroup half sW[BN * BK];  // 8 KB SRAM -> 3-4 TGs/core!
  threadgroup half4* sW4 = (threadgroup half4*)sW;

  const uint e = tile_expert[tile_id];
  const uint t_start = tile_start_buf[tile_id];
  const uint m_c = tile_count_buf[tile_id];

  const uint k_u4 = K_in >> 5u;
  const uint k_g64 = K_in >> 6u;
  const uint k_groups = K_in / GS;

  constexpr auto desc = matmul2d_descriptor(
      BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  using XDEV = tensor<device half, extents<int32_t, BK, BM>, tensor_inline>;
  using WTG = tensor<threadgroup half, extents<int32_t, BK, BN>, tensor_inline>;
  auto cT = op.template get_destination_cooperative_tensor<XDEV, WTG, float>();
  for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
    if (cT.is_valid_element(i)) cT[i] = 0.0f;
  }

  device const half* xb = X + size_t(t_start) * K_in;
  device const uint4* w4 = (device const uint4*)W + size_t(e) * N_out * k_u4;
  device const half* s_e = S + size_t(e) * N_out * k_groups;
  device const half* b_e = B + size_t(e) * N_out * k_groups;

  // 64 rows x 2 uint4 = 128 uint4 across 128 threads = EXACTLY 1 uint4 (32 weights) per thread!
  const uint wr = tid >> 1u;      // 0..63
  const uint wc = tid & 1u;       // 0..1 (32 cols each = 64 cols = 1 group!)
  const uint w_row = min(n0 + wr, N_out - 1u);
  const uint dst4 = wr * 16u + wc * 8u;

  for (uint gp = 0u; gp < k_g64; ++gp) {
    const uint g_sb = (GS == 64u) ? gp : (gp >> 1u);
    const size_t sb_idx = size_t(w_row) * k_groups + g_sb;
    const half2 sc = half2(s_e[sb_idx]);
    const half2 bi = half2(b_e[sb_idx]);
    const uint4 u = w4[size_t(w_row) * k_u4 + gp * 2u + wc];

    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
      const uint pw = u[j], pw8 = pw >> 8u;
      const half2 a = fma(as_type<half2>((pw  & 0x000F000Fu) | 0x64006400u) - z0, sc, bi);
      const half2 b = fma(as_type<half2>((pw  & 0x00F000F0u) | 0x54005400u) - z1, sc, bi);
      const half2 c = fma(as_type<half2>((pw8 & 0x000F000Fu) | 0x64006400u) - z0, sc, bi);
      const half2 d = fma(as_type<half2>((pw8 & 0x00F000F0u) | 0x54005400u) - z1, sc, bi);
      sW4[dst4 + j * 2u + 0u] = half4(a.x, b.x, c.x, d.x);
      sW4[dst4 + j * 2u + 1u] = half4(a.y, b.y, c.y, d.y);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    XDEV tX((device half*)xb + gp * BK,
            extents<int32_t, BK, BM>(), array<int32_t, 2>{1, int32_t(K_in)});
    WTG tW(sW, extents<int32_t, BK, BN>(), array<int32_t, 2>{1, int32_t(BK)});
    op.run(tX, tW, cT);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
    if (!cT.is_valid_element(i)) continue;
    const auto ix = cT.get_multidimensional_index(i);
    const uint r = ix[1];
    const uint col = n0 + ix[0];
    if (r < m_c && col < N_out) {
      const size_t y_idx = size_t(t_start + r) * N_out + col;
      if (EPI == 0) {
        Y[y_idx] = half(cT[i]);
      } else if (EPI == 1) {
        const float gv = float(Y[y_idx]);
        Y[y_idx] = half(gv * sigmoid_f(gv) * cT[i]);
      } else {
        const float gv = float(Y[y_idx]);
        Y[y_idx] = half(gelu_tanh_f(gv) * cT[i]);
      }
    }
  }
}

#define INST_MOE_NAX_PROJ(gs) \
  template [[host_name("moe_nax_proj_g" #gs)]] kernel void moe_nax_proj<gs, 0>( \
      device const half*, device const uint*, device const uint*, device const uint*, \
      device const uint*, device const uint*, device const half*, device const half*, \
      device half*, constant MoeDims&, uint2, uint); \
  template [[host_name("moe_nax_up_swiglu_g" #gs)]] kernel void moe_nax_proj<gs, 1>( \
      device const half*, device const uint*, device const uint*, device const uint*, \
      device const uint*, device const uint*, device const half*, device const half*, \
      device half*, constant MoeDims&, uint2, uint); \
  template [[host_name("moe_nax_up_geglu_g" #gs)]] kernel void moe_nax_proj<gs, 2>( \
      device const half*, device const uint*, device const uint*, device const uint*, \
      device const uint*, device const uint*, device const half*, device const half*, \
      device half*, constant MoeDims&, uint2, uint);

INST_MOE_NAX_PROJ(64)
INST_MOE_NAX_PROJ(128)

// Deterministic Zero-Atomic Weighted Top-K Reduce: out_h[m, h] (+)= sum_k wt[m, k] * y_sorted[pos(m,k), h]
// Grid = (H / 8, M, 1), TG = (256, 1, 1) (16-byte coalesced uint4 = 8 halves per thread!).
template <int OVERWRITE>
kernel void moe_weighted_reduce_f32(device const uint4* y_sorted8 [[buffer(0)]],
                                    device const uint* slot_to_sorted [[buffer(1)]],
                                    device const float* expert_weights [[buffer(2)]],
                                    device float4* out_h4 [[buffer(3)]],
                                    constant MoeDims& p [[buffer(4)]],
                                    uint2 g [[thread_position_in_grid]]) {
  const uint h8 = p.H >> 3u;
  if (g.x >= h8 || g.y >= p.M) return;
  const uint m = g.y;
  const size_t base_s = size_t(m) * p.K;
  float4 acc0 = float4(0.0f);
  float4 acc1 = float4(0.0f);
  for (uint k = 0u; k < p.K; ++k) {
    const uint pos = slot_to_sorted[base_s + k];
    const float wk = expert_weights[base_s + k];
    const uint4 u = y_sorted8[size_t(pos) * h8 + g.x];
    acc0 = fma(float4(as_type<half4>(u.xy)), wk, acc0);
    acc1 = fma(float4(as_type<half4>(u.zw)), wk, acc1);
  }
  const size_t out_idx = size_t(m) * (h8 << 1u) + (g.x << 1u);
  if (OVERWRITE != 0) {
    out_h4[out_idx] = acc0;
    out_h4[out_idx + 1u] = acc1;
  } else {
    out_h4[out_idx] += acc0;
    out_h4[out_idx + 1u] += acc1;
  }
}

template [[host_name("moe_weighted_reduce_add")]] kernel void moe_weighted_reduce_f32<0>(
    device const uint4*, device const uint*, device const float*, device float4*, constant MoeDims&, uint2);
template [[host_name("moe_weighted_reduce_set")]] kernel void moe_weighted_reduce_f32<1>(
    device const uint4*, device const uint*, device const float*, device float4*, constant MoeDims&, uint2);

// 10e. Tiny helper kernels: zero float buffer in-encoder & optional sigmoid-gated shared expert add
kernel void moe_zero_f32(device float* dst [[buffer(0)]],
                         constant uint& n [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) {
  if (i < n) dst[i] = 0.0f;
}

kernel void moe_gated_shared_add(device const half* x [[buffer(0)]],
                                 device const half* gate_w [[buffer(1)]],
                                 device const half* shared_out [[buffer(2)]],
                                 device float* h [[buffer(3)]],
                                 constant MoeDims& p [[buffer(4)]],
                                 uint m [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
  if (m >= p.M) return;
  threadgroup float red[16];
  const uint H4 = p.H >> 2u;
  device const half4* x4 = (device const half4*)(x + size_t(m) * p.H);
  device const half4* w4 = (device const half4*)gate_w;
  float s = 0.0f;
  for (uint i = tid; i < H4; i += 256u) {
    s += dot(float4(x4[i]), float4(w4[i]));
  }
  const float g = sigmoid_f(tg_sum_fast(s, red, sg, lane, 8u));
  device const half4* so4 = (device const half4*)(shared_out + size_t(m) * p.H);
  device float4* h4 = (device float4*)(h + size_t(m) * p.H);
  for (uint i = tid; i < H4; i += 256u) {
    h4[i] += g * float4(so4[i]);
  }
}

// ---------------------------------------------------------------------------
// 11. Native Metal 4 KIVI Q4 KV Cache (3.3x-3.56x KV VRAM reduction, fused
//     zero-FP16-materialization M=1 decode + Metal 4 NAX prefill/verify)
// ---------------------------------------------------------------------------

struct KiviDims {
  uint Hq;
  uint Hkv;
  uint D;               // 128
  uint M;               // tokens in current chunk
  uint pos0;            // starting logical position of current chunk
  uint n_sinks;         // FP16 BOS anchors (default 4)
  uint S_cap;           // allocated sink capacity
  uint M_cap;           // allocated KIVI block capacity per head
  uint T_cap;           // M_cap * 64
  uint R_cap;           // circular FP16 residual capacity (default 192 = 3 * 64)
  uint n_blocks;        // active quantized KIVI blocks (or first_blk for quantize)
  uint bulk_end;        // n_sinks + n_blocks * 64
  uint res_len;         // active FP16 residual tokens
  uint n_sinks_cur;     // active FP16 sink tokens (<= n_sinks)
  uint num_q_splits;    // Split-K splits over quantized KIVI blocks
  uint num_total_splits;// num_q_splits + num_fp16_splits (<= 32)
  uint M_pad;           // chunkK/V stride along seq (multiple of 64)
  uint window_size;     // sliding window bound (0 = global)
  uint verify;          // 1 = verify mode
  uint tree;            // 1 = tree mask
  uint extra0;          // num_blks / copy_start_pos / q_tiles
  uint extra1;          // copy_count / include_chunk
  float eps;            // rms_norm_eps
  uint qkv_stride;      // QKV row stride in elements
};

// 11a. M=1 QK-RMSNorm + NeoX RoPE + direct write into Q_buf and KIVI sink_k/v or res_k/v.
//      Dispatch grid=(Hq + 2*Hkv, 1, 1) for KV-owning layers, or (Hq, 1, 1) for shared-KV layers!
kernel void qk_norm_rope_kivi_m1(device const half* qkv [[buffer(0)]],
                                 device const half* qn [[buffer(1)]],
                                 device const half* kn [[buffer(2)]],
                                 device const float* inv_freq [[buffer(3)]],
                                 device half* Q [[buffer(4)]],
                                 device half* sink_k [[buffer(5)]],
                                 device half* sink_v [[buffer(6)]],
                                 device half* res_k [[buffer(7)]],
                                 device half* res_v [[buffer(8)]],
                                 constant KiviDims& p [[buffer(9)]],
                                 uint head [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
  const uint pos = p.pos0;
  const uint d0 = lane, d1 = lane + 32u, d2 = lane + 64u, d3 = lane + 96u;

  if (head >= p.Hq + p.Hkv) {
    const uint hv = head - p.Hq - p.Hkv;
    device const half* vr = qkv + (p.Hq + p.Hkv + hv) * AD;
    device half* vd;
    if (pos < p.n_sinks) {
      vd = sink_v + (size_t(hv) * p.S_cap + pos) * AD;
    } else {
      const uint rslot = (pos - p.n_sinks) % p.R_cap;
      vd = res_v + (size_t(hv) * p.R_cap + rslot) * AD;
    }
    vd[d0] = vr[d0];
    vd[d1] = vr[d1];
    vd[d2] = vr[d2];
    vd[d3] = vr[d3];
    return;
  }

  const bool is_q = head < p.Hq;
  device const half* hr = qkv + head * AD;
  device const half* nw = is_q ? qn : kn;

  const float v0 = float(hr[d0]);
  const float v1 = float(hr[d1]);
  const float v2 = float(hr[d2]);
  const float v3 = float(hr[d3]);
  const float ss = simd_sum(fma(v0, v0, fma(v1, v1, fma(v2, v2, v3 * v3))));
  const float inv = rsqrt(ss * (1.0f / float(AD)) + p.eps);

  const float x0 = v0 * inv * float(nw[d0]);
  const float x1 = v1 * inv * float(nw[d1]);
  const float x2 = v2 * inv * float(nw[d2]);
  const float x3 = v3 * inv * float(nw[d3]);

  const float fpos = float(pos);
  const float a0 = fpos * inv_freq[d0];
  const float a1 = fpos * inv_freq[d1];
  const float c0 = cos(a0), s0 = sin(a0);
  const float c1 = cos(a1), s1 = sin(a1);

  const half o0 = half(x0 * c0 - x2 * s0);
  const half o2 = half(x2 * c0 + x0 * s0);
  const half o1 = half(x1 * c1 - x3 * s1);
  const half o3 = half(x3 * c1 + x1 * s1);

  device half* dst;
  if (is_q) {
    dst = Q + size_t(head) * AD;
  } else {
    const uint hk = head - p.Hq;
    if (pos < p.n_sinks) {
      dst = sink_k + (size_t(hk) * p.S_cap + pos) * AD;
    } else {
      const uint rslot = (pos - p.n_sinks) % p.R_cap;
      dst = res_k + (size_t(hk) * p.R_cap + rslot) * AD;
    }
  }
  dst[d0] = o0;
  dst[d1] = o1;
  dst[d2] = o2;
  dst[d3] = o3;
}

// 11b. Per-channel KIVI Q4 block quantizer along 64-token sequence axis.
//      Grid = (num_blks, Hkv, 1), TG = (256, 1, 1).
//      Reads tokens with pos < p.pos0 from circular res_k, and pos >= p.pos0 from chunkK!
kernel void kivi_q4_quantize_block_k(device const half* res_k [[buffer(0)]],
                                     device const half* chunk_k [[buffer(1)]],
                                     device uint* kivi_kw [[buffer(2)]],
                                     device half2* kivi_ksb [[buffer(3)]],
                                     constant KiviDims& p [[buffer(4)]],
                                     uint2 tg [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint STRIDE = 132u;  // padded stride eliminates TG bank conflicts
  threadgroup half sK[64u * STRIDE];

  const uint blk = p.n_blocks + tg.x;
  const uint hk = tg.y;
  const uint blk_pos0 = p.n_sinks + blk * 64u;

  // Phase 1: 100% coalesced load of [64, 128] FP16 tile into sK
  for (uint idx = tid; idx < 64u * 32u; idx += 256u) {
    const uint t_loc = idx >> 5u;
    const uint d4 = idx & 31u;
    const uint pos = blk_pos0 + t_loc;
    half4 v;
    if (pos < p.pos0) {
      const uint rslot = (pos - p.n_sinks) % p.R_cap;
      v = ((device const half4*)(res_k + (size_t(hk) * p.R_cap + rslot) * AD))[d4];
    } else {
      const uint cslot = pos - p.pos0;
      v = ((device const half4*)(chunk_k + (size_t(hk) * p.M_pad + cslot) * AD))[d4];
    }
    const uint sbase = t_loc * STRIDE + d4 * 4u;
    sK[sbase + 0u] = v.x;
    sK[sbase + 1u] = v.y;
    sK[sbase + 2u] = v.z;
    sK[sbase + 3u] = v.w;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase 2: 2 threads per channel (each handles 32 tokens = 4 uint32 words)
  const uint d = tid >> 1u;
  const uint half_id = tid & 1u;
  const uint t0 = half_id * 32u;

  float vals[32];
  float mn = INFINITY;
  float mx = -INFINITY;
  for (uint i = 0u; i < 32u; ++i) {
    const float fv = float(sK[(t0 + i) * STRIDE + d]);
    vals[i] = fv;
    mn = min(mn, fv);
    mx = max(mx, fv);
  }
  mn = min(mn, simd_shuffle_xor(mn, ushort(1)));
  mx = max(mx, simd_shuffle_xor(mx, ushort(1)));

  const half s_h = half((mx - mn) * (1.0f / 15.0f));
  const half b_h = half(mn);
  const float sf = float(s_h);
  const float bf = float(b_h);
  const float inv_s = (sf > 0.0f) ? (1.0f / sf) : 0.0f;

  const size_t chan_idx = (size_t(hk) * p.M_cap + blk) * AD + d;
  device uint* dst_w = kivi_kw + chan_idx * 8u + half_id * 4u;
  for (uint w = 0u; w < 4u; ++w) {
    uint packed = 0u;
    for (uint j = 0u; j < 8u; ++j) {
      const float qf = clamp(rint((vals[w * 8u + j] - bf) * inv_s), 0.0f, 15.0f);
      packed |= (uint(qf) & 0xFu) << (j * 4u);
    }
    dst_w[w] = packed;
  }
  if (half_id == 0u) {
    kivi_ksb[chan_idx] = half2(s_h, b_h);
  }
}

// 11c. Per-token KIVI Q4 block quantizer along head_dim=128 (V_GS=64 -> 2 groups/token).
//      Grid = (num_blks, Hkv, 1), TG = (256, 1, 1). Zero TG memory, zero barriers!
kernel void kivi_q4_quantize_block_v(device const half* res_v [[buffer(0)]],
                                     device const half* chunk_v [[buffer(1)]],
                                     device uint* kivi_vw [[buffer(2)]],
                                     device half2* kivi_vsb [[buffer(3)]],
                                     constant KiviDims& p [[buffer(4)]],
                                     uint2 tg [[threadgroup_position_in_grid]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
  const uint blk = p.n_blocks + tg.x;
  const uint hk = tg.y;
  const uint blk_pos0 = p.n_sinks + blk * 64u;
  const uint grp_in_sg = lane >> 3u;  // 0..3
  const uint lk = lane & 7u;          // 0..7 (8 consecutive dims = 1 uint32 word)

  // 8 SGs * 4 groups/SG = 32 groups per iteration -> 4 iterations cover 64 tokens * 2 groups = 128 groups
  for (uint iter = 0u; iter < 4u; ++iter) {
    const uint g_flat = iter * 32u + sg * 4u + grp_in_sg;
    const uint t_loc = g_flat >> 1u;
    const uint gv = g_flat & 1u;
    const uint pos = blk_pos0 + t_loc;
    const uint d_base = gv * 64u + lk * 8u;

    device const half* src;
    if (pos < p.pos0) {
      const uint rslot = (pos - p.n_sinks) % p.R_cap;
      src = res_v + (size_t(hk) * p.R_cap + rslot) * AD + d_base;
    } else {
      const uint cslot = pos - p.pos0;
      src = chunk_v + (size_t(hk) * p.M_pad + cslot) * AD + d_base;
    }
    const float4 v0 = float4(*(device const half4*)(src));
    const float4 v1 = float4(*(device const half4*)(src + 4u));

    float mn = min(min(min(v0.x, v0.y), min(v0.z, v0.w)), min(min(v1.x, v1.y), min(v1.z, v1.w)));
    float mx = max(max(max(v0.x, v0.y), max(v0.z, v0.w)), max(max(v1.x, v1.y), max(v1.z, v1.w)));
    mn = min(mn, simd_shuffle_xor(mn, ushort(1)));
    mx = max(mx, simd_shuffle_xor(mx, ushort(1)));
    mn = min(mn, simd_shuffle_xor(mn, ushort(2)));
    mx = max(mx, simd_shuffle_xor(mx, ushort(2)));
    mn = min(mn, simd_shuffle_xor(mn, ushort(4)));
    mx = max(mx, simd_shuffle_xor(mx, ushort(4)));

    const half s_h = half((mx - mn) * (1.0f / 15.0f));
    const half b_h = half(mn);
    const float sf = float(s_h);
    const float bf = float(b_h);
    const float inv_s = (sf > 0.0f) ? (1.0f / sf) : 0.0f;

    float vals[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    uint packed = 0u;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
      const float qf = clamp(rint((vals[j] - bf) * inv_s), 0.0f, 15.0f);
      packed |= (uint(qf) & 0xFu) << (j * 4u);
    }

    const size_t tok_abs = size_t(hk) * p.T_cap + size_t(blk) * 64u + t_loc;
    kivi_vw[tok_abs * 16u + gv * 8u + lk] = packed;
    if (lk == 0u) {
      kivi_vsb[tok_abs * 2u + gv] = half2(s_h, b_h);
    }
  }
}

// 11d. Copy tokens [copy_start_pos .. copy_start_pos + copy_count - 1] from chunkK/V
//      into FP16 sink_k/v (for pos < n_sinks) and/or circular res_k/v (for pos >= n_sinks).
//      Grid = (copy_count, Hkv, 1), TG = (32, 1, 1).
kernel void kivi_copy_chunk_to_fp16(device const half* chunk_k [[buffer(0)]],
                                    device const half* chunk_v [[buffer(1)]],
                                    device half* sink_k [[buffer(2)]],
                                    device half* sink_v [[buffer(3)]],
                                    device half* res_k [[buffer(4)]],
                                    device half* res_v [[buffer(5)]],
                                    constant KiviDims& p [[buffer(6)]],
                                    uint2 tg [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]]) {
  const uint pos = p.extra0 + tg.x;
  const uint hk = tg.y;
  const uint cslot = pos - p.pos0;
  const half4 kv = ((device const half4*)(chunk_k + (size_t(hk) * p.M_pad + cslot) * AD))[lane];
  const half4 vv = ((device const half4*)(chunk_v + (size_t(hk) * p.M_pad + cslot) * AD))[lane];
  if (pos < p.n_sinks) {
    ((device half4*)(sink_k + (size_t(hk) * p.S_cap + pos) * AD))[lane] = kv;
    ((device half4*)(sink_v + (size_t(hk) * p.S_cap + pos) * AD))[lane] = vv;
  } else {
    const uint rslot = (pos - p.n_sinks) % p.R_cap;
    ((device half4*)(res_k + (size_t(hk) * p.R_cap + rslot) * AD))[lane] = kv;
    ((device half4*)(res_v + (size_t(hk) * p.R_cap + rslot) * AD))[lane] = vv;
  }
}

// 11e. Multi-SIMDgroup Zero-Shuffle Metal 4 KIVI Q4 Decode Attention (M = 1)
//      Directly attends over FP16 BOS sinks + packed per-channel K / per-token V Q4 blocks
//      + circular FP16 residual window with ZERO FP16 K/V materialization!
//      Uses S_KIVI=4 SIMDgroups (128 threads/TG) + G_TILE<=2 (zero register spills, ~7 KiB SRAM,
//      >1,000 active SIMDgroups at 8K!) with exact balanced block partitioning across all SGs.
//      Grid = (num_total_splits, Hkv * q_tiles, 1), TG = (128, 1, 1).
template <uint G_TILE>
kernel void attn_dec_kivi_q4(device const half* Q [[buffer(0)]],
                             device const uint* kivi_kw [[buffer(1)]],
                             device const half2* kivi_ksb [[buffer(2)]],
                             device const uint* kivi_vw [[buffer(3)]],
                             device const half2* kivi_vsb [[buffer(4)]],
                             device const half* sink_k [[buffer(5)]],
                             device const half* sink_v [[buffer(6)]],
                             device const half* res_k [[buffer(7)]],
                             device const half* res_v [[buffer(8)]],
                             device float* Op [[buffer(9)]],
                             device float2* ML [[buffer(10)]],
                             device half* O [[buffer(11)]],
                             constant KiviDims& p [[buffer(12)]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint S_KIVI = 4u;
  constexpr uint PACK = 8u;
  constexpr uint W_K = 8u;
  constexpr uint W_V = 16u;
  constexpr uint G_K = 64u;
  constexpr uint CHANS_PER_LOAD = 4u;
  constexpr uint TOKS_V = 2u;

  const uint split_id = tg.x;
  const uint q_tiles = p.extra0;
  const uint hk = tg.y / q_tiles;
  const uint qt = tg.y - hk * q_tiles;
  const uint gqa = p.Hq / p.Hkv;
  const uint head0 = hk * gqa + qt * G_TILE;

  const uint Lk = p.pos0 + 1u;
  const uint k_start = (p.window_size > 0u && Lk > p.window_size) ? (Lk - p.window_size) : 0u;
  const float qscale = LOG2E * rsqrt(float(AD));

  threadgroup float sh_q[G_TILE][AD];
  threadgroup float sh_p[S_KIVI][G_TILE][G_K];
  threadgroup float tm[S_KIVI][G_TILE];
  threadgroup float tl[S_KIVI][G_TILE];
  threadgroup float to[S_KIVI][G_TILE][AD];

  // Cooperative load of sh_q across all 128 threads
  for (uint idx = tid; idx < G_TILE * (AD / 4u); idx += S_KIVI * 32u) {
    const uint gi = idx / (AD / 4u);
    const uint d4 = idx % (AD / 4u);
    const float4 qv = float4(((device const half4*)(Q + size_t(head0 + gi) * AD))[d4]) * qscale;
    const uint d0 = d4 * 4u;
    sh_q[gi][d0 + 0u] = qv.x;
    sh_q[gi][d0 + 1u] = qv.y;
    sh_q[gi][d0 + 2u] = qv.z;
    sh_q[gi][d0 + 3u] = qv.w;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float2 o_reg[G_TILE][4];
  float m_reg[G_TILE];
  float l_reg[G_TILE];
  #pragma unroll
  for (uint gi = 0u; gi < G_TILE; ++gi) {
    m_reg[gi] = -INFINITY;
    l_reg[gi] = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) o_reg[gi][k] = float2(0.0f);
  }

  const uint lane_c = lane >> 3u;  // 0..3
  const uint lane_w = lane & 7u;   // 0..7
  const uint v_t = lane >> 4u;     // 0..1
  const uint v_w = lane & 15u;     // 0..15
  const uint v_gv = v_w >> 3u;     // 0..1

  if (split_id < p.num_q_splits) {
    const uint total_q_sgs = p.num_q_splits * S_KIVI;
    const uint my_q_sg = split_id * S_KIVI + sg;
    const uint m_start = (my_q_sg * p.n_blocks) / total_q_sgs;
    const uint m_end = ((my_q_sg + 1u) * p.n_blocks) / total_q_sgs;

    for (uint m = m_start; m < m_end; ++m) {
      const uint blk_pos0 = p.n_sinks + m * G_K;
      if (blk_pos0 + G_K <= k_start) continue;

      const size_t blk_k_idx = (size_t(hk) * p.M_cap + m) * AD;
      const size_t kw_blk_base = blk_k_idx * W_K;

      float2 acc[G_TILE][4];
      float bias[G_TILE];
      #pragma unroll
      for (uint gi = 0u; gi < G_TILE; ++gi) {
        bias[gi] = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) acc[gi][k] = float2(0.0f);
      }

      for (uint d0 = 0u; d0 < AD; d0 += CHANS_PER_LOAD) {
        const uint d = d0 + lane_c;
        const uint w = kivi_kw[kw_blk_base + size_t(d) * W_K + lane_w];
        const uint w8 = w >> 8u;
        const half2 sb = kivi_ksb[blk_k_idx + d];
        const float s_k = float(sb.x);
        const float b_k = float(sb.y);

        const float2 k04 = float2(as_type<half2>((w  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h));
        const float2 k15 = float2(as_type<half2>((w  & 0x00F000F0u) | 0x54005400u) - half2(64.0h));
        const float2 k26 = float2(as_type<half2>((w8 & 0x000F000Fu) | 0x64006400u) - half2(1024.0h));
        const float2 k37 = float2(as_type<half2>((w8 & 0x00F000F0u) | 0x54005400u) - half2(64.0h));

        #pragma unroll
        for (uint gi = 0u; gi < G_TILE; ++gi) {
          const float qv = sh_q[gi][d];
          const float2 qs = float2(qv * s_k);
          bias[gi] = fma(qv, b_k, bias[gi]);
          acc[gi][0] = fma(qs, k04, acc[gi][0]);
          acc[gi][1] = fma(qs, k15, acc[gi][1]);
          acc[gi][2] = fma(qs, k26, acc[gi][2]);
          acc[gi][3] = fma(qs, k37, acc[gi][3]);
        }
      }

      const bool full_interior = (blk_pos0 >= k_start);
      #pragma unroll
      for (uint gi = 0u; gi < G_TILE; ++gi) {
        float b_red = bias[gi];
        b_red += simd_shuffle_xor(b_red, ushort(16));
        b_red += simd_shuffle_xor(b_red, ushort(8));

        float lmax = -INFINITY;
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
          float2 sc = acc[gi][k];
          sc += simd_shuffle_xor(sc, ushort(16));
          sc += simd_shuffle_xor(sc, ushort(8));
          sc += float2(b_red);
          if (!full_interior) {
            const uint kp0 = blk_pos0 + lane_w * PACK + k;
            const uint kp1 = kp0 + 4u;
            if (kp0 < k_start) sc.x = -INFINITY;
            if (kp1 < k_start) sc.y = -INFINITY;
          }
          acc[gi][k] = sc;
          lmax = max(lmax, max(sc.x, sc.y));
        }

        const float blk_max = simd_max(lmax);
        if (blk_max == -INFINITY) {
          if (lane_c == 0u) {
            #pragma unroll
            for (uint j = 0u; j < PACK; ++j) sh_p[sg][gi][lane_w * PACK + j] = 0.0f;
          }
        } else {
          const float m_prev = m_reg[gi];
          const float m_new = max(m_prev, blk_max);
          const float alpha = (m_prev == -INFINITY) ? 0.0f : exp2(m_prev - m_new);
          float2 p_sum2 = float2(0.0f);
          #pragma unroll
          for (uint k = 0u; k < 4u; ++k) {
            const float2 sc = acc[gi][k];
            const float p0 = (sc.x == -INFINITY) ? 0.0f : exp2(sc.x - m_new);
            const float p1 = (sc.y == -INFINITY) ? 0.0f : exp2(sc.y - m_new);
            if (lane_c == 0u) {
              sh_p[sg][gi][lane_w * PACK + k] = p0;
              sh_p[sg][gi][lane_w * PACK + k + 4u] = p1;
            }
            p_sum2 += float2(p0, p1);
          }
          const float tot_p = simd_sum((lane_c == 0u) ? (p_sum2.x + p_sum2.y) : 0.0f);
          l_reg[gi] = l_reg[gi] * alpha + tot_p;
          m_reg[gi] = m_new;
          #pragma unroll
          for (uint k = 0u; k < 4u; ++k) o_reg[gi][k] *= alpha;
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

      const size_t v_head_tok = size_t(hk) * p.T_cap + size_t(m) * G_K;
      for (uint t0 = 0u; t0 < G_K; t0 += TOKS_V) {
        const uint t_loc = t0 + v_t;
        const size_t tok_abs = v_head_tok + t_loc;
        const uint w = kivi_vw[tok_abs * W_V + v_w];
        const uint w8 = w >> 8u;
        const half2 sb = kivi_vsb[tok_abs * 2u + v_gv];
        const float2 sv = float2(sb.x);
        const float2 bv = float2(sb.y);

        const float2 v04 = fma(float2(as_type<half2>((w  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h)), sv, bv);
        const float2 v15 = fma(float2(as_type<half2>((w  & 0x00F000F0u) | 0x54005400u) - half2(64.0h)),   sv, bv);
        const float2 v26 = fma(float2(as_type<half2>((w8 & 0x000F000Fu) | 0x64006400u) - half2(1024.0h)), sv, bv);
        const float2 v37 = fma(float2(as_type<half2>((w8 & 0x00F000F0u) | 0x54005400u) - half2(64.0h)),   sv, bv);

        #pragma unroll
        for (uint gi = 0u; gi < G_TILE; ++gi) {
          const float2 pt = float2(sh_p[sg][gi][t_loc]);
          o_reg[gi][0] = fma(pt, v04, o_reg[gi][0]);
          o_reg[gi][1] = fma(pt, v15, o_reg[gi][1]);
          o_reg[gi][2] = fma(pt, v26, o_reg[gi][2]);
          o_reg[gi][3] = fma(pt, v37, o_reg[gi][3]);
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  } else {
    // FP16 split: attends over BOS sinks [0..n_sinks_cur) + circular FP16 residual [bulk_end..bulk_end+res_len)
    const uint num_fp_sgs = (p.num_total_splits - p.num_q_splits) * S_KIVI;
    const uint my_fp_sg = (split_id - p.num_q_splits) * S_KIVI + sg;
    const uint fp_total = p.n_sinks_cur + p.res_len;
    const uint fp_start = (my_fp_sg * fp_total) / num_fp_sgs;
    const uint fp_end = ((my_fp_sg + 1u) * fp_total) / num_fp_sgs;

    const size_t sink_base = size_t(hk) * p.S_cap;
    const size_t res_base = size_t(hk) * p.R_cap;

    for (uint c0 = fp_start; c0 < fp_end; c0 += 32u) {
      const uint tc = min(32u, fp_end - c0);
      for (uint ti = 0u; ti < tc; ++ti) {
        const uint idx = c0 + ti;
        const bool is_sink = (idx < p.n_sinks_cur);
        device const half4* kr4;
        if (is_sink) {
          kr4 = (device const half4*)(sink_k + (sink_base + idx) * AD);
        } else {
          const uint pos = p.bulk_end + (idx - p.n_sinks_cur);
          const uint rslot = (pos - p.n_sinks) % p.R_cap;
          kr4 = (device const half4*)(res_k + (res_base + rslot) * AD);
        }
        const float4 kv = float4(kr4[lane]);
        const uint d0 = lane * 4u;
        #pragma unroll
        for (uint gi = 0u; gi < G_TILE; ++gi) {
          const float4 qv = float4(sh_q[gi][d0], sh_q[gi][d0 + 1u], sh_q[gi][d0 + 2u], sh_q[gi][d0 + 3u]);
          const float sc = simd_sum(dot(qv, kv));
          if (lane == 0u) sh_p[sg][gi][ti] = sc;
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

      const uint lane_idx = c0 + lane;
      const uint lane_pos = (lane_idx < p.n_sinks_cur)
                                ? lane_idx
                                : (p.bulk_end + (lane_idx - p.n_sinks_cur));
      const bool lane_ok = (lane < tc) && (lane_pos >= k_start);

      #pragma unroll
      for (uint gi = 0u; gi < G_TILE; ++gi) {
        const float sv = lane_ok ? sh_p[sg][gi][lane] : -INFINITY;
        const float blk_max = simd_max(sv);
        if (blk_max == -INFINITY) {
          sh_p[sg][gi][lane] = 0.0f;
        } else {
          const float m_prev = m_reg[gi];
          const float m_new = max(m_prev, blk_max);
          const float alpha = (m_prev == -INFINITY) ? 0.0f : exp2(m_prev - m_new);
          const float pv = (sv == -INFINITY) ? 0.0f : exp2(sv - m_new);
          sh_p[sg][gi][lane] = pv;
          l_reg[gi] = l_reg[gi] * alpha + simd_sum(pv);
          m_reg[gi] = m_new;
          #pragma unroll
          for (uint k = 0u; k < 4u; ++k) o_reg[gi][k] *= alpha;
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

      for (uint dt0 = 0u; dt0 < tc; dt0 += TOKS_V) {
        const uint dt = dt0 + v_t;
        if (dt < tc) {
          const uint idx = c0 + dt;
          const bool is_sink = (idx < p.n_sinks_cur);
          device const half* vr;
          if (is_sink) {
            vr = sink_v + (sink_base + idx) * AD + v_w * PACK;
          } else {
            const uint pos = p.bulk_end + (idx - p.n_sinks_cur);
            const uint rslot = (pos - p.n_sinks) % p.R_cap;
            vr = res_v + (res_base + rslot) * AD + v_w * PACK;
          }
          const float4 v0 = float4(*(device const half4*)(vr));
          const float4 v1 = float4(*(device const half4*)(vr + 4u));
          const float2 v04 = float2(v0.x, v1.x);
          const float2 v15 = float2(v0.y, v1.y);
          const float2 v26 = float2(v0.z, v1.z);
          const float2 v37 = float2(v0.w, v1.w);
          #pragma unroll
          for (uint gi = 0u; gi < G_TILE; ++gi) {
            const float2 pt = float2(sh_p[sg][gi][dt]);
            o_reg[gi][0] = fma(pt, v04, o_reg[gi][0]);
            o_reg[gi][1] = fma(pt, v15, o_reg[gi][1]);
            o_reg[gi][2] = fma(pt, v26, o_reg[gi][2]);
            o_reg[gi][3] = fma(pt, v37, o_reg[gi][3]);
          }
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  // Merge v_t = 0 and v_t = 1 per SG, then merge S_KIVI=4 SGs in Threadgroup SRAM!
  #pragma unroll
  for (uint gi = 0u; gi < G_TILE; ++gi) {
    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
      o_reg[gi][k] += simd_shuffle_xor(o_reg[gi][k], ushort(16));
    }
  }
  if (v_t == 0u) {
    #pragma unroll
    for (uint gi = 0u; gi < G_TILE; ++gi) {
      if (v_w == 0u) {
        tm[sg][gi] = m_reg[gi];
        tl[sg][gi] = l_reg[gi];
      }
      #pragma unroll
      for (uint k = 0u; k < 4u; ++k) {
        to[sg][gi][v_w * PACK + k] = o_reg[gi][k].x;
        to[sg][gi][v_w * PACK + k + 4u] = o_reg[gi][k].y;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx = tid; idx < G_TILE * AD; idx += S_KIVI * 32u) {
    const uint gi = idx / AD;
    const uint d = idx % AD;
    float mm = -INFINITY;
    for (uint g = 0u; g < S_KIVI; ++g) mm = max(mm, tm[g][gi]);
    const float base = (mm == -INFINITY) ? 0.0f : mm;
    float den = 0.0f, num = 0.0f;
    for (uint g = 0u; g < S_KIVI; ++g) {
      const float wg = (tm[g][gi] == -INFINITY) ? 0.0f : exp2(tm[g][gi] - base);
      den += wg * tl[g][gi];
      num += wg * to[g][gi][d];
    }
    const uint head = head0 + gi;
    if (p.num_total_splits == 1u) {
      O[size_t(head) * AD + d] = half((den > 0.0f) ? (num / den) : 0.0f);
    } else {
      Op[(size_t(split_id) * p.Hq + head) * AD + d] = num;
      if (d == 0u) ML[size_t(split_id) * p.Hq + head] = float2(mm, den);
    }
  }
}

#define INST_ATTN_DEC_KIVI(gt) \
  template [[host_name("attn_dec_kivi_q4_g" #gt)]] kernel void attn_dec_kivi_q4<gt>( \
      device const half*, device const uint*, device const half2*, device const uint*, \
      device const half2*, device const half*, device const half*, device const half*, \
      device const half*, device float*, device float2*, device half*, constant KiviDims&, \
      uint2, uint, uint, uint);
INST_ATTN_DEC_KIVI(1)
INST_ATTN_DEC_KIVI(2)
INST_ATTN_DEC_KIVI(4)

// 11f. Metal 4 NAX FlashAttention-2 Prefill & Verify directly over KIVI Q4 blocks + FP16 sinks/res
//      + current chunk (zero full-sequence FP16 KV materialization!).
//      Supports causal prefill, sliding window, shared-KV prefill (extra1==0), and causal/tree verify!
//      Grid = (ceil(M / bq_tg), Hq / g_heads, 1), TG = (128, 1, 1).
kernel void attn_prefill_kivi_q4(device const half* Q [[buffer(0)]],
                                 device const uint* kivi_kw [[buffer(1)]],
                                 device const half2* kivi_ksb [[buffer(2)]],
                                 device const uint* kivi_vw [[buffer(3)]],
                                 device const half2* kivi_vsb [[buffer(4)]],
                                 device const half* sink_k [[buffer(5)]],
                                 device const half* sink_v [[buffer(6)]],
                                 device const half* res_k [[buffer(7)]],
                                 device const half* res_v [[buffer(8)]],
                                 device const half* chunk_k [[buffer(9)]],
                                 device const half* chunk_v [[buffer(10)]],
                                 device const int* tr [[buffer(11)]],
                                 device half* O [[buffer(12)]],
                                 constant KiviDims& p [[buffer(13)]],
                                 uint2 tg [[threadgroup_position_in_grid]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint NSG = 4u;
  constexpr uint SR = 16u;
  constexpr uint BK = 32u;
  constexpr uint S_STRIDE = 36u;
  threadgroup half sKV[BK * AD];          // 8 KiB: shared dequantized K then V tile across all 4 SGs
  threadgroup float sS[NSG][SR * S_STRIDE]; // 9 KiB
  threadgroup float sA[NSG][SR];          // 256 B

  const uint gqa = p.Hq / p.Hkv;
  const uint g_heads = min(gqa, NSG);
  const uint q_groups = NSG / g_heads;
  const uint bq_tg = q_groups * SR;
  const uint n_qtiles = (p.M + bq_tg - 1u) / bq_tg;
  const uint q_tile = (n_qtiles - 1u) - tg.x;

  const uint tg_q0 = q_tile * bq_tg;
  const uint q0 = tg_q0 + (sg / g_heads) * SR;
  const uint head = tg.y * g_heads + (sg % g_heads);
  const bool sg_active = (q0 < p.M) && (head < p.Hq);
  const uint safe_q0 = sg_active ? q0 : 0u;
  const uint safe_head = (head < p.Hq) ? head : 0u;

  const uint hk = safe_head / gqa;
  const uint QS = p.Hq * AD;
  const float qscale = LOG2E * rsqrt(float(AD));

  using QT = tensor<device half, extents<int32_t, AD, SR>, tensor_inline>;
  using KTG = tensor<threadgroup half, extents<int32_t, AD, BK>, tensor_inline>;
  using KDEV = tensor<device half, extents<int32_t, AD, BK>, tensor_inline>;
  using ST = tensor<threadgroup float, extents<int32_t, BK, SR>, tensor_inline>;
  using PT = tensor<threadgroup half, extents<int32_t, BK, SR>, tensor_inline>;
  using VTG = tensor<threadgroup half, extents<int32_t, AD / 2, BK>, tensor_inline>;
  using VDEV = tensor<device half, extents<int32_t, AD / 2, BK>, tensor_inline>;

  constexpr auto dqk = matmul2d_descriptor(
      SR, BK, AD, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto dpv = matmul2d_descriptor(
      SR, AD / 2, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<dqk, execution_simdgroup> qk;
  matmul2d<dpv, execution_simdgroup> pv;

  QT tQ((device half*)Q + (size_t(safe_head) * p.M_pad + safe_q0) * AD,
        extents<int32_t, AD, SR>(), array<int32_t, 2>{1, int32_t(AD)});
  auto cO = pv.template get_destination_cooperative_tensor<PT, VTG, float>();
  auto cO2 = pv.template get_destination_cooperative_tensor<PT, VTG, float>();
  for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
    if (cO.is_valid_element(i)) {
      cO[i] = 0.0f;
      cO2[i] = 0.0f;
    }
  }

  const uint rr = lane >> 1u;
  const uint hf = lane & 1u;
  const uint q_idx = q0 + rr;
  const bool q_valid = sg_active && (q_idx < p.M);
  const uint q_safe = min(q_idx, p.M - 1u);
  const uint qpos = p.tree ? (p.pos0 + uint(tr[TR_DEPTH + q_safe])) : (p.pos0 + q_idx);
  const uint anc = p.tree ? uint(tr[TR_ANC + q_safe]) : ((2u << min(q_safe, 31u)) - 1u);
  const uint q_kmin = (p.window_size > 0u && qpos + 1u > p.window_size)
                          ? (qpos + 1u - p.window_size)
                          : 0u;

  const uint tg_qfirst = p.pos0 + tg_q0;
  const uint tg_qlast = p.tree ? (p.pos0 + p.M - 1u) : (p.pos0 + min(tg_q0 + bq_tg, p.M) - 1u);
  const uint kstart_tg = (p.window_size > 0u && (p.tree ? p.pos0 : tg_qfirst) + 1u > p.window_size)
                             ? ((p.tree ? p.pos0 : tg_qfirst) + 1u - p.window_size)
                             : 0u;
  const uint kend = p.pos0 + p.M;

  float m_r = -INFINITY, l_r = 0.0f;
  threadgroup half* myP = (threadgroup half*)(sS[sg]);

  // --- Phase 1: Quantized KIVI Q4 blocks (each 64-tok block split into two 32-tok NAX tiles) ---
  for (uint b = 0u; b < p.n_blocks; ++b) {
    for (uint h = 0u; h < 2u; ++h) {
      const uint t_base = h * 32u;
      const uint k0 = p.n_sinks + b * 64u + t_base;
      if (k0 > tg_qlast || (k0 + 32u <= kstart_tg)) continue;

      // Cooperatively dequantize 32 K vectors into sKV (1 thread per channel d = tid)
      {
        const size_t chan_idx = (size_t(hk) * p.M_cap + b) * AD + tid;
        const half2 sb = kivi_ksb[chan_idx];
        const float sc = float(sb.x), bi = float(sb.y);
        device const uint* kw_p = kivi_kw + chan_idx * 8u + h * 4u;
        for (uint w = 0u; w < 4u; ++w) {
          const uint pw = kw_p[w];
          #pragma unroll
          for (uint j = 0u; j < 8u; ++j) {
            sKV[(w * 8u + j) * AD + tid] = half(fma(float((pw >> (j * 4u)) & 0xFu), sc, bi));
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (sg_active) {
        {
          KTG tK(sKV, extents<int32_t, AD, BK>(), array<int32_t, 2>{1, int32_t(AD)});
          ST tS(sS[sg], extents<int32_t, BK, SR>(), array<int32_t, 2>{1, int32_t(S_STRIDE)});
          qk.run(tQ, tK, tS);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const bool full_block =
            !p.tree && q_valid && (k0 >= q_kmin) && (k0 + BK <= qpos + 1u) && (k0 + BK <= p.pos0);
        threadgroup const float4* sS4 =
            (threadgroup const float4*)(sS[sg] + rr * S_STRIDE + hf * 16u);
        float4 sc4[4];
        float mx = -INFINITY;
        if (full_block) {
          #pragma unroll
          for (uint q = 0u; q < 4u; ++q) {
            sc4[q] = sS4[q] * qscale;
            mx = max(mx, max(max(sc4[q].x, sc4[q].y), max(sc4[q].z, sc4[q].w)));
          }
        } else {
          #pragma unroll
          for (uint q = 0u; q < 4u; ++q) {
            const float4 sv = sS4[q] * qscale;
            float4 v;
            for (uint bit = 0u; bit < 4u; ++bit) {
              const uint kp = k0 + hf * 16u + q * 4u + bit;
              bool ok = q_valid && (kp < kend);
              if (ok) {
                if (kp < p.pos0) {
                  ok = (kp >= q_kmin);
                } else if (!p.tree) {
                  ok = (kp >= q_kmin) && (kp <= qpos);
                } else {
                  const uint kn = kp - p.pos0;
                  const uint klpos = p.pos0 + uint(tr[TR_DEPTH + min(kn, p.M - 1u)]);
                  ok = (kn < p.M) && bool((anc >> kn) & 1u) && (klpos >= q_kmin);
                }
              }
              v[bit] = ok ? sv[bit] : -INFINITY;
            }
            sc4[q] = v;
            mx = max(mx, max(max(v.x, v.y), max(v.z, v.w)));
          }
        }
        mx = max(mx, simd_shuffle_xor(mx, ushort(1)));
        const float m_new = max(m_r, mx);
        const float base = (m_new == -INFINITY) ? 0.0f : m_new;
        const float alpha = exp2(m_r - base);

        simdgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup half4* sP4 = (threadgroup half4*)(myP + rr * BK + hf * 16u);
        float4 sum4 = 0.0f;
        #pragma unroll
        for (uint q = 0u; q < 4u; ++q) {
          const float4 ev = exp2(sc4[q] - base);
          sum4 += ev;
          sP4[q] = half4(ev);
        }
        float sum = (sum4.x + sum4.y) + (sum4.z + sum4.w);
        sum += simd_shuffle_xor(sum, ushort(1));
        l_r = l_r * alpha + sum;
        m_r = m_new;
        if (hf == 0u) sA[sg][rr] = alpha;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (!simd_all(alpha == 1.0f)) {
          for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
              const float a = sA[sg][cO.get_multidimensional_index(i)[1]];
              cO[i] *= a;
              cO2[i] *= a;
            }
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      // Cooperatively dequantize 32 V vectors into sKV (4 threads per token, 32 dims/thread)
      {
        const uint t_loc = tid >> 2u;   // 0..31
        const uint ch = tid & 3u;       // 0..3 (32 dims)
        const uint gv = ch >> 1u;       // 0..1
        const size_t tok_abs = size_t(hk) * p.T_cap + size_t(b) * 64u + t_base + t_loc;
        const half2 sb = kivi_vsb[tok_abs * 2u + gv];
        const float sc = float(sb.x), bi = float(sb.y);
        device const uint* vw_p = kivi_vw + tok_abs * 16u + ch * 4u;
        threadgroup half* dst = sKV + t_loc * AD + ch * 32u;
        for (uint w = 0u; w < 4u; ++w) {
          const uint pw = vw_p[w];
          #pragma unroll
          for (uint j = 0u; j < 8u; ++j) {
            dst[w * 8u + j] = half(fma(float((pw >> (j * 4u)) & 0xFu), sc, bi));
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (sg_active) {
        PT tP(myP, extents<int32_t, BK, SR>());
        VTG tV(sKV, extents<int32_t, AD / 2, BK>(), array<int32_t, 2>{1, int32_t(AD)});
        pv.run(tP, tV, cO);
        VTG tV2(sKV + AD / 2u, extents<int32_t, AD / 2, BK>(), array<int32_t, 2>{1, int32_t(AD)});
        pv.run(tP, tV2, cO2);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  // --- Phase 2: FP16 Sinks [0..n_sinks_cur) + circular FP16 Residual [bulk_end..bulk_end+res_len) ---
  const uint fp_total = p.n_sinks_cur + p.res_len;
  const size_t sink_base = size_t(hk) * p.S_cap;
  const size_t res_base = size_t(hk) * p.R_cap;
  for (uint f0 = 0u; f0 < fp_total; f0 += BK) {
    const uint tc = min(BK, fp_total - f0);

    // Load tc K vectors into sKV (zero pad tail)
    for (uint idx = tid; idx < BK * 32u; idx += 128u) {
      const uint t_loc = idx >> 5u;
      const uint d4 = idx & 31u;
      half4 v = half4(0.0h);
      if (t_loc < tc) {
        const uint fi = f0 + t_loc;
        if (fi < p.n_sinks_cur) {
          v = ((device const half4*)(sink_k + (sink_base + fi) * AD))[d4];
        } else {
          const uint pos = p.bulk_end + (fi - p.n_sinks_cur);
          const uint rslot = (pos - p.n_sinks) % p.R_cap;
          v = ((device const half4*)(res_k + (res_base + rslot) * AD))[d4];
        }
      }
      ((threadgroup half4*)(sKV + t_loc * AD))[d4] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_active) {
      {
        KTG tK(sKV, extents<int32_t, AD, BK>(), array<int32_t, 2>{1, int32_t(AD)});
        ST tS(sS[sg], extents<int32_t, BK, SR>(), array<int32_t, 2>{1, int32_t(S_STRIDE)});
        qk.run(tQ, tK, tS);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

      threadgroup const float4* sS4 =
          (threadgroup const float4*)(sS[sg] + rr * S_STRIDE + hf * 16u);
      float4 sc4[4];
      float mx = -INFINITY;
      #pragma unroll
      for (uint q = 0u; q < 4u; ++q) {
        const float4 sv = sS4[q] * qscale;
        float4 v;
        for (uint bit = 0u; bit < 4u; ++bit) {
          const uint kk = hf * 16u + q * 4u + bit;
          bool ok = q_valid && (kk < tc);
          if (ok) {
            const uint fi = f0 + kk;
            const uint kp = (fi < p.n_sinks_cur) ? fi : (p.bulk_end + (fi - p.n_sinks_cur));
            if (kp >= kend) {
              ok = false;
            } else if (kp < p.pos0) {
              ok = (kp >= q_kmin);
            } else if (!p.tree) {
              ok = (kp >= q_kmin) && (kp <= qpos);
            } else {
              const uint kn = kp - p.pos0;
              const uint klpos = p.pos0 + uint(tr[TR_DEPTH + min(kn, p.M - 1u)]);
              ok = (kn < p.M) && bool((anc >> kn) & 1u) && (klpos >= q_kmin);
            }
          }
          v[bit] = ok ? sv[bit] : -INFINITY;
        }
        sc4[q] = v;
        mx = max(mx, max(max(v.x, v.y), max(v.z, v.w)));
      }
      mx = max(mx, simd_shuffle_xor(mx, ushort(1)));
      const float m_new = max(m_r, mx);
      const float base = (m_new == -INFINITY) ? 0.0f : m_new;
      const float alpha = exp2(m_r - base);

      simdgroup_barrier(mem_flags::mem_threadgroup);
      threadgroup half4* sP4 = (threadgroup half4*)(myP + rr * BK + hf * 16u);
      float4 sum4 = 0.0f;
      #pragma unroll
      for (uint q = 0u; q < 4u; ++q) {
        const float4 ev = exp2(sc4[q] - base);
        sum4 += ev;
        sP4[q] = half4(ev);
      }
      float sum = (sum4.x + sum4.y) + (sum4.z + sum4.w);
      sum += simd_shuffle_xor(sum, ushort(1));
      l_r = l_r * alpha + sum;
      m_r = m_new;
      if (hf == 0u) sA[sg][rr] = alpha;
      simdgroup_barrier(mem_flags::mem_threadgroup);

      if (!simd_all(alpha == 1.0f)) {
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
          if (cO.is_valid_element(i)) {
            const float a = sA[sg][cO.get_multidimensional_index(i)[1]];
            cO[i] *= a;
            cO2[i] *= a;
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Load tc V vectors into sKV
    for (uint idx = tid; idx < BK * 32u; idx += 128u) {
      const uint t_loc = idx >> 5u;
      const uint d4 = idx & 31u;
      half4 v = half4(0.0h);
      if (t_loc < tc) {
        const uint fi = f0 + t_loc;
        if (fi < p.n_sinks_cur) {
          v = ((device const half4*)(sink_v + (sink_base + fi) * AD))[d4];
        } else {
          const uint pos = p.bulk_end + (fi - p.n_sinks_cur);
          const uint rslot = (pos - p.n_sinks) % p.R_cap;
          v = ((device const half4*)(res_v + (res_base + rslot) * AD))[d4];
        }
      }
      ((threadgroup half4*)(sKV + t_loc * AD))[d4] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_active) {
      PT tP(myP, extents<int32_t, BK, SR>());
      VTG tV(sKV, extents<int32_t, AD / 2, BK>(), array<int32_t, 2>{1, int32_t(AD)});
      pv.run(tP, tV, cO);
      VTG tV2(sKV + AD / 2u, extents<int32_t, AD / 2, BK>(), array<int32_t, 2>{1, int32_t(AD)});
      pv.run(tP, tV2, cO2);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // --- Phase 3: Current chunk FP16 keys in chunk_k / chunk_v (causal or tree mask) ---
  if (p.extra1 != 0u) {
    device const half* ckb = chunk_k + size_t(hk) * p.M_pad * AD;
    device const half* cvb = chunk_v + size_t(hk) * p.M_pad * AD;
    for (uint c0 = 0u; c0 < p.M; c0 += BK) {
      const uint k0 = p.pos0 + c0;
      if (k0 > tg_qlast || (k0 + BK <= kstart_tg)) continue;
      threadgroup_barrier(mem_flags::mem_none);
      if (!sg_active) continue;

      {
        KDEV tK((device half*)ckb + size_t(c0) * AD,
                extents<int32_t, AD, BK>(), array<int32_t, 2>{1, int32_t(AD)});
        ST tS(sS[sg], extents<int32_t, BK, SR>(), array<int32_t, 2>{1, int32_t(S_STRIDE)});
        qk.run(tQ, tK, tS);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

      threadgroup const float4* sS4 =
          (threadgroup const float4*)(sS[sg] + rr * S_STRIDE + hf * 16u);
      float4 sc4[4];
      float mx = -INFINITY;
      #pragma unroll
      for (uint q = 0u; q < 4u; ++q) {
        const float4 sv = sS4[q] * qscale;
        float4 v;
        for (uint bit = 0u; bit < 4u; ++bit) {
          const uint kn = c0 + hf * 16u + q * 4u + bit;
          const uint kp = p.pos0 + kn;
          bool ok = q_valid && (kn < p.M);
          if (ok) {
            if (!p.tree) {
              ok = (kp >= q_kmin) && (kp <= qpos);
            } else {
              const uint klpos = p.pos0 + uint(tr[TR_DEPTH + min(kn, p.M - 1u)]);
              ok = bool((anc >> kn) & 1u) && (klpos >= q_kmin);
            }
          }
          v[bit] = ok ? sv[bit] : -INFINITY;
        }
        sc4[q] = v;
        mx = max(mx, max(max(v.x, v.y), max(v.z, v.w)));
      }
      mx = max(mx, simd_shuffle_xor(mx, ushort(1)));
      const float m_new = max(m_r, mx);
      const float base = (m_new == -INFINITY) ? 0.0f : m_new;
      const float alpha = exp2(m_r - base);

      simdgroup_barrier(mem_flags::mem_threadgroup);
      threadgroup half4* sP4 = (threadgroup half4*)(myP + rr * BK + hf * 16u);
      float4 sum4 = 0.0f;
      #pragma unroll
      for (uint q = 0u; q < 4u; ++q) {
        const float4 ev = exp2(sc4[q] - base);
        sum4 += ev;
        sP4[q] = half4(ev);
      }
      float sum = (sum4.x + sum4.y) + (sum4.z + sum4.w);
      sum += simd_shuffle_xor(sum, ushort(1));
      l_r = l_r * alpha + sum;
      m_r = m_new;
      if (hf == 0u) sA[sg][rr] = alpha;
      simdgroup_barrier(mem_flags::mem_threadgroup);

      if (!simd_all(alpha == 1.0f)) {
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
          if (cO.is_valid_element(i)) {
            const float a = sA[sg][cO.get_multidimensional_index(i)[1]];
            cO[i] *= a;
            cO2[i] *= a;
          }
        }
      }

      PT tP(myP, extents<int32_t, BK, SR>());
      VDEV tV((device half*)cvb + size_t(c0) * AD,
              extents<int32_t, AD / 2, BK>(), array<int32_t, 2>{1, int32_t(AD)});
      pv.run(tP, tV, cO);
      VDEV tV2((device half*)cvb + size_t(c0) * AD + AD / 2u,
               extents<int32_t, AD / 2, BK>(), array<int32_t, 2>{1, int32_t(AD)});
      pv.run(tP, tV2, cO2);
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (!sg_active) return;
  if (hf == 0u) sA[sg][rr] = (l_r > 0.0f) ? (1.0f / l_r) : 0.0f;
  simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
  for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
    if (!cO.is_valid_element(i)) continue;
    const auto ix = cO.get_multidimensional_index(i);
    const uint q = q0 + ix[1];
    if (q >= p.M) continue;
    const float inv_l = sA[sg][ix[1]];
    O[size_t(q) * QS + head * AD + ix[0]] = half(cO[i] * inv_l);
    O[size_t(q) * QS + head * AD + AD / 2u + ix[0]] = half(cO2[i] * inv_l);
  }
}

// ---------------------------------------------------------------------------
// 12. Native Metal 4 Gated DeltaNet Recurrent Layer (Qwen3.5 / Qwen3.8-27B)
//     Single-command-buffer Conv1d(k=4) + SiLU + L2-norm Q/K + decay alpha +
//     learning rate beta + on-chip delta-rule update + Gated RMSNorm!
// ---------------------------------------------------------------------------

struct DeltaNetDims {
  uint H;           // hidden_size
  uint Hk;          // num_k_heads
  uint Hv;          // num_v_heads
  uint Dk;          // head_k_dim (64 or 128)
  uint Dv;          // head_v_dim (64 or 128)
  uint conv_dim;    // 2 * Hk * Dk + Hv * Dv
  uint conv_k;      // conv_kernel_size (2..8, default 4)
  uint M;           // tokens in current chunk
  uint state_fp16;  // 0 = FP32 ssm_state, 1 = FP16 ssm_state
  uint qkv_is_f32;  // 0 = half inputs (Q4 projs), 1 = float inputs (pure FP32 test)
  uint out_is_f32;  // 0 = half output (Q4 out_proj), 1 = float output (pure FP32 test)
  uint ab_precomp;  // 0 = ab holds raw (a, b), 1 = ab holds precomputed (alpha, beta)
  float eps;        // RMSNorm & L2-norm eps
};

struct DeltaNetSnapPlan {
  uint n_periodic;
  int  snap_m1_slot;      // >= 0: capture exact state at M - 1 (when M >= 2)
  int  snap_end_slot;     // >= 0: capture exact state at M
  uint M_cw;              // M - 1 if snap_m1_slot >= 0 else M (0 => p.M)
  uint periodic_m[12];    // strictly ascending relative token positions
  uint periodic_slot[12]; // corresponding pool slot indices
  uint64_t slot_stride_bytes;
  uint64_t layer_conv_off;
  uint64_t layer_ssm_off;
};

inline float softplus_f(float u) {
  return (u > 20.0f) ? u : log(1.0f + exp(u));
}

// 12a. Fused [a_t, b_t] projection -> [alpha_t or g_t, beta_t] in FP32
//      ab_precomp == 1: writes alpha_t = exp(g_t); ab_precomp == 2: writes exact log-decay g_t <= 0.
//      Grid = (2 * Hv, M, 1), TG = (128, 1, 1).
kernel void deltanet_ab_proj(device const half* x [[buffer(0)]],
                             device const half* ab_w [[buffer(1)]],
                             device const float* a_log [[buffer(2)]],
                             device const float* dt_bias [[buffer(3)]],
                             device float* ab_out [[buffer(4)]],
                             constant DeltaNetDims& p [[buffer(5)]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tg.x;
  const uint m = tg.y;
  if (row >= 2u * p.Hv || m >= p.M) return;

  threadgroup float red[8];
  const uint H4 = p.H >> 2u;
  device const half4* x4 = (device const half4*)(x + size_t(m) * p.H);
  device const half4* w4 = (device const half4*)(ab_w + size_t(row) * p.H);
  float acc = 0.0f;
  for (uint i = tid; i < H4; i += 128u) {
    acc += dot(float4(x4[i]), float4(w4[i]));
  }
  const float val = tg_sum_fast(acc, red, sg, lane, 4u);
  if (tid == 0u) {
    float out_v;
    if (row < p.Hv) {
      const float g = -exp(a_log[row]) * softplus_f(val + dt_bias[row]);
      out_v = (p.ab_precomp == 2u) ? g : exp(g);
    } else {
      out_v = sigmoid_f(val);
    }
    ab_out[size_t(m) * (2u * p.Hv) + row] = out_v;
  }
}

// 12a-fast. Metal 4 NAX [a_t, b_t] projection -> exact log-decay g_t <= 0 and beta_t in FP32
//           Grid = (ceil(M / 32), (2 * Hv) / 32, 1), TG = (32, 1, 1).
kernel void deltanet_ab_proj_nax(device const half* x [[buffer(0)]],
                                 device const half* ab_w [[buffer(1)]],
                                 device const float* a_log [[buffer(2)]],
                                 device const float* dt_bias [[buffer(3)]],
                                 device float* ab_out [[buffer(4)]],
                                 constant DeltaNetDims& p [[buffer(5)]],
                                 uint2 tg [[threadgroup_position_in_grid]]) {
  constexpr uint TM = 32u;
  constexpr uint TN = 32u;
  constexpr uint KC = 64u;
  const uint m0 = tg.x * TM;
  const uint row0 = tg.y * TN;
  if (m0 >= p.M || row0 >= 2u * p.Hv) return;

  constexpr auto desc = matmul2d_descriptor(
      TM, TN, KC, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  using XT = tensor<device half, extents<int32_t, KC, TM>, tensor_inline>;
  using WT = tensor<device half, extents<int32_t, KC, TN>, tensor_inline>;
  auto cL = op.template get_destination_cooperative_tensor<XT, WT, float>();
  for (uint16_t i = 0; i < cL.get_capacity(); ++i) {
    if (cL.is_valid_element(i)) cL[i] = 0.0f;
  }

  device const half* xb = x + size_t(m0) * p.H;
  device const half* wb = ab_w + size_t(row0) * p.H;
  for (uint k0 = 0u; k0 < p.H; k0 += KC) {
    XT tX((device half*)xb + k0, extents<int32_t, KC, TM>(), array<int32_t, 2>{1, int32_t(p.H)});
    WT tW((device half*)wb + k0, extents<int32_t, KC, TN>(), array<int32_t, 2>{1, int32_t(p.H)});
    op.run(tX, tW, cL);
  }

  for (uint16_t i = 0; i < cL.get_capacity(); ++i) {
    if (!cL.is_valid_element(i)) continue;
    const auto ix = cL.get_multidimensional_index(i);
    const uint m = m0 + ix[1];
    const uint row = row0 + ix[0];
    if (m >= p.M || row >= 2u * p.Hv) continue;
    float out_v;
    if (row < p.Hv) {
      const float g = -exp(a_log[row]) * softplus_f(cL[i] + dt_bias[row]);
      out_v = (p.ab_precomp == 2u) ? g : exp(g);
    } else {
      out_v = sigmoid_f(cL[i]);
    }
    ab_out[size_t(m) * (2u * p.Hv) + row] = out_v;
  }
}

// 12b. Causal depthwise Conv1d(k=conv_k) + SiLU + in-place FP32 conv_state update (M=1 fast decode path).
//      Grid = (ceil(conv_dim / 256), 1, 1), TG = (256, 1, 1).
kernel void deltanet_conv_step(device const void* qkv_in [[buffer(0)]],
                               device const half* conv_w [[buffer(1)]],
                               device float* conv_state [[buffer(2)]],
                               device float* conv_out [[buffer(3)]],
                               constant DeltaNetDims& p [[buffer(4)]],
                               uint c [[thread_position_in_grid]]) {
  if (c >= p.conv_dim) return;
  const uint K = p.conv_k;
  const uint n_keep = K - 1u;

  float s[8];
  float w[8];
  for (uint j = 0u; j < n_keep; ++j) {
    s[j] = conv_state[size_t(j) * p.conv_dim + c];
  }
  device const half* wc = conv_w + size_t(c) * K;
  for (uint j = 0u; j < K; ++j) {
    w[j] = float(wc[j]);
  }

  device const half* in_h = (device const half*)qkv_in;
  device const float* in_f = (device const float*)qkv_in;

  for (uint m = 0u; m < p.M; ++m) {
    const size_t idx = size_t(m) * p.conv_dim + c;
    const float cur = (p.qkv_is_f32 != 0u) ? in_f[idx] : float(in_h[idx]);
    float y = cur * w[n_keep];
    for (uint j = 0u; j < n_keep; ++j) {
      y = fma(s[j], w[j], y);
    }
    conv_out[idx] = y * sigmoid_f(y);
    for (uint j = 0u; j + 1u < n_keep; ++j) {
      s[j] = s[j + 1u];
    }
    if (n_keep > 0u) s[n_keep - 1u] = cur;
  }

  for (uint j = 0u; j < n_keep; ++j) {
    conv_state[size_t(j) * p.conv_dim + c] = s[j];
  }
}

// 12b-fast. 2D-Tiled Parallel Causal Conv1d + SiLU (reads conv_state READ-ONLY, zero race!).
//           Grid = (ceil(conv_dim / 64), ceil(M / 16), 1), TG = (64, 1, 1).
kernel void deltanet_conv_prefill(device const void* qkv_in [[buffer(0)]],
                                  device const half* conv_w [[buffer(1)]],
                                  device const float* conv_state [[buffer(2)]],
                                  device float* conv_out [[buffer(3)]],
                                  constant DeltaNetDims& p [[buffer(4)]],
                                  uint2 tg [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
  const uint c = tg.x * 64u + tid;
  const uint m0 = tg.y * 16u;
  if (c >= p.conv_dim || m0 >= p.M) return;

  const uint K = p.conv_k;
  const uint n_keep = K - 1u;
  float w[8];
  device const half* wc = conv_w + size_t(c) * K;
  for (uint j = 0u; j < K; ++j) w[j] = float(wc[j]);

  device const half* in_h = (device const half*)qkv_in;
  device const float* in_f = (device const float*)qkv_in;

  float s[8];
  for (uint j = 0u; j < n_keep; ++j) {
    const int sm = int(m0) - int(n_keep) + int(j);
    if (sm < 0) {
      s[j] = conv_state[size_t(int(n_keep) + sm) * p.conv_dim + c];
    } else {
      const size_t idx = size_t(sm) * p.conv_dim + c;
      s[j] = (p.qkv_is_f32 != 0u) ? in_f[idx] : float(in_h[idx]);
    }
  }

  const uint m1 = min(m0 + 16u, p.M);
  for (uint m = m0; m < m1; ++m) {
    const size_t idx = size_t(m) * p.conv_dim + c;
    const float cur = (p.qkv_is_f32 != 0u) ? in_f[idx] : float(in_h[idx]);
    float y = cur * w[n_keep];
    for (uint j = 0u; j < n_keep; ++j) y = fma(s[j], w[j], y);
    conv_out[idx] = y * sigmoid_f(y);
    for (uint j = 0u; j + 1u < n_keep; ++j) s[j] = s[j + 1u];
    if (n_keep > 0u) s[n_keep - 1u] = cur;
  }
}

// 12b-state. Race-free conv_state update + exact snapshot writes (periodic, M-1, M) in one tiny pass.
//            Grid = (ceil(conv_dim / 256), 1, 1), TG = (256, 1, 1).
kernel void deltanet_conv_update_state(device const void* qkv_in [[buffer(0)]],
                                       device float* conv_state [[buffer(1)]],
                                       device uchar* snap_pool [[buffer(2)]],
                                       constant DeltaNetDims& p [[buffer(3)]],
                                       constant DeltaNetSnapPlan& sp [[buffer(4)]],
                                       uint c [[thread_position_in_grid]]) {
  if (c >= p.conv_dim) return;
  const uint n_keep = p.conv_k - 1u;
  float prev_s[8];
  for (uint j = 0u; j < n_keep; ++j) {
    prev_s[j] = conv_state[size_t(j) * p.conv_dim + c];
  }
  device const half* in_h = (device const half*)qkv_in;
  device const float* in_f = (device const float*)qkv_in;

  auto write_state_at = [&](uint rel_m, device float* dst) {
    for (uint j = 0u; j < n_keep; ++j) {
      const int sm = int(rel_m) - int(n_keep) + int(j);
      float v;
      if (sm < 0) {
        v = prev_s[int(n_keep) + sm];
      } else {
        const size_t idx = size_t(sm) * p.conv_dim + c;
        v = (p.qkv_is_f32 != 0u) ? in_f[idx] : float(in_h[idx]);
      }
      dst[size_t(j) * p.conv_dim + c] = v;
    }
  };

  for (uint k = 0u; k < sp.n_periodic; ++k) {
    device float* sd = (device float*)(snap_pool + size_t(sp.periodic_slot[k]) * sp.slot_stride_bytes + sp.layer_conv_off);
    write_state_at(sp.periodic_m[k], sd);
  }
  if (sp.snap_m1_slot >= 0 && p.M >= 2u) {
    device float* sd = (device float*)(snap_pool + size_t(sp.snap_m1_slot) * sp.slot_stride_bytes + sp.layer_conv_off);
    write_state_at(p.M - 1u, sd);
  }
  if (sp.snap_end_slot >= 0) {
    device float* sd = (device float*)(snap_pool + size_t(sp.snap_end_slot) * sp.slot_stride_bytes + sp.layer_conv_off);
    write_state_at(p.M, sd);
  }
  write_state_at(p.M, conv_state);
}

// 12c. On-chip (Register + Threadgroup SRAM) Gated DeltaNet Recurrence + Gated RMSNorm (M < 32 fast path).
//      1 Threadgroup (256 threads = 8 SGs) per V-head `hv`.
//      Supports optional snapshot writes (snap_m1_slot & snap_end_slot) with zero overhead when unused!
//      Grid = (Hv, 1, 1), TG = (256, 1, 1).
kernel void deltanet_sram_recurrence(device const float* conv_out [[buffer(0)]],
                                     device const void* z_in [[buffer(1)]],
                                     device const float* ab_buf [[buffer(2)]],
                                     device const float* a_log [[buffer(3)]],
                                     device const float* dt_bias [[buffer(4)]],
                                     device const half* norm_w [[buffer(5)]],
                                     device void* ssm_state [[buffer(6)]],
                                     device void* out_buf [[buffer(7)]],
                                     constant DeltaNetDims& p [[buffer(8)]],
                                     device uchar* snap_pool [[buffer(9)]],
                                     constant DeltaNetSnapPlan& sp [[buffer(10)]],
                                     uint hv [[threadgroup_position_in_grid]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
  if (hv >= p.Hv) return;

  threadgroup float4 sh_q4[32];
  threadgroup float4 sh_k4[32];
  threadgroup float sh_v[128];
  threadgroup float4 sh_z4[32];
  threadgroup float sh_o[128];
  threadgroup float sh_ab[2];

  const uint hk = hv / (p.Hv / p.Hk);
  const uint key_dim = p.Hk * p.Dk;
  const uint Dk4 = p.Dk >> 2u;
  const uint Dv4 = p.Dv >> 2u;
  const uint rows_per_sg = p.Dv >> 3u;  // 8 (Dv=64) or 16 (Dv=128)
  const uint row_base = sg * rows_per_sg;
  const float inv_sqrt_dk = rsqrt(float(p.Dk));

  // Load recurrent state S[hv, Dv, Dk] ONCE into on-chip registers
  float4 s_row[16];
  device float4* ssm_f32 = (device float4*)ssm_state;
  device half4* ssm_f16 = (device half4*)ssm_state;
  for (uint r = 0u; r < rows_per_sg; ++r) {
    const uint dv = row_base + r;
    if (lane < Dk4) {
      const size_t s_idx = (size_t(hv) * p.Dv + dv) * Dk4 + lane;
      s_row[r] = (p.state_fp16 != 0u) ? float4(ssm_f16[s_idx]) : ssm_f32[s_idx];
    } else {
      s_row[r] = float4(0.0f);
    }
  }

  auto dump_reg_state = [&](int slot) {
    device uchar* dst_base = snap_pool + size_t(slot) * sp.slot_stride_bytes + sp.layer_ssm_off;
    device float4* df = (device float4*)dst_base;
    device half4* dh = (device half4*)dst_base;
    for (uint r = 0u; r < rows_per_sg; ++r) {
      if (lane < Dk4) {
        const uint dv = row_base + r;
        const size_t s_idx = (size_t(hv) * p.Dv + dv) * Dk4 + lane;
        if (p.state_fp16 != 0u) dh[s_idx] = half4(s_row[r]);
        else df[s_idx] = s_row[r];
      }
    }
  };

  device const half4* z_h4 = (device const half4*)z_in;
  device const float4* z_f4 = (device const float4*)z_in;
  device half4* out_h4 = (device half4*)out_buf;
  device float4* out_f4 = (device float4*)out_buf;

  for (uint m = 0u; m < p.M; ++m) {
    // SG 0: Load & L2-normalize Q (with Dk^-0.5 readout scale) and K
    if (sg == 0u) {
      const size_t cbase = size_t(m) * p.conv_dim;
      float4 qv = float4(0.0f);
      float4 kv = float4(0.0f);
      if (lane < Dk4) {
        qv = ((device const float4*)(conv_out + cbase + size_t(hk) * p.Dk))[lane];
        kv = ((device const float4*)(conv_out + cbase + key_dim + size_t(hk) * p.Dk))[lane];
      }
      const float q_ss = simd_sum(dot(qv, qv));
      const float k_ss = simd_sum(dot(kv, kv));
      sh_q4[lane] = qv * (rsqrt(q_ss + p.eps) * inv_sqrt_dk);
      sh_k4[lane] = kv * rsqrt(k_ss + p.eps);
    } else if (sg == 1u) {
      // SG 1: Load V and gate Z into Threadgroup SRAM
      if (lane < Dv4) {
        const size_t cbase = size_t(m) * p.conv_dim + 2u * key_dim + size_t(hv) * p.Dv;
        ((threadgroup float4*)sh_v)[lane] = ((device const float4*)(conv_out + cbase))[lane];
        const size_t z_idx = (size_t(m) * p.Hv + hv) * Dv4 + lane;
        sh_z4[lane] = (p.qkv_is_f32 != 0u) ? z_f4[z_idx] : float4(z_h4[z_idx]);
      }
    } else if (sg == 2u && lane == 0u) {
      const size_t ab_base = size_t(m) * (2u * p.Hv);
      if (p.ab_precomp == 2u) {
        sh_ab[0] = exp(ab_buf[ab_base + hv]);
        sh_ab[1] = ab_buf[ab_base + p.Hv + hv];
      } else if (p.ab_precomp == 1u) {
        sh_ab[0] = ab_buf[ab_base + hv];
        sh_ab[1] = ab_buf[ab_base + p.Hv + hv];
      } else {
        const float sp_v = softplus_f(ab_buf[ab_base + hv] + dt_bias[hv]);
        sh_ab[0] = exp(-exp(a_log[hv]) * sp_v);
        sh_ab[1] = sigmoid_f(ab_buf[ab_base + p.Hv + hv]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // All 8 SGs: Decay + Delta-rule update + Readout completely on-chip!
    const float4 q4 = sh_q4[lane];
    const float4 k4 = sh_k4[lane];
    const float alpha = sh_ab[0];
    const float beta = sh_ab[1];

    for (uint r = 0u; r < rows_per_sg; ++r) {
      const uint dv = row_base + r;
      float4 sr = s_row[r] * alpha;
      const float kv_mem = simd_sum(dot(sr, k4));
      const float delta = (sh_v[dv] - kv_mem) * beta;
      sr = fma(k4, delta, sr);
      s_row[r] = sr;
      const float yv = simd_sum(dot(sr, q4));
      if (lane == 0u) sh_o[dv] = yv;
    }
    if (sp.snap_m1_slot >= 0 && m + 2u == p.M) {
      dump_reg_state(sp.snap_m1_slot);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // SG 0: Fused Gated RMSNorm -> o_t = RMSNorm(S_t q_t) * SiLU(z_t)
    if (sg == 0u) {
      const float4 ov = (lane < Dv4) ? ((threadgroup const float4*)sh_o)[lane] : float4(0.0f);
      const float ss = simd_sum(dot(ov, ov));
      if (lane < Dv4) {
        const float inv = rsqrt(ss / float(p.Dv) + p.eps);
        const float4 nw = float4(((device const half4*)norm_w)[lane]);
        const float4 zv = sh_z4[lane];
        const float4 gz = zv / (1.0f + exp(-zv));
        const float4 res = ov * inv * nw * gz;
        const size_t o_idx = (size_t(m) * p.Hv + hv) * Dv4 + lane;
        if (p.out_is_f32 != 0u) {
          out_f4[o_idx] = res;
        } else {
          out_h4[o_idx] = half4(res);
        }
      }
    }
    if (m + 1u < p.M) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  // Write updated recurrent state S_t ONCE back to device memory (+ optional end snapshot)
  for (uint r = 0u; r < rows_per_sg; ++r) {
    if (lane < Dk4) {
      const uint dv = row_base + r;
      const size_t s_idx = (size_t(hv) * p.Dv + dv) * Dk4 + lane;
      if (p.state_fp16 != 0u) {
        ssm_f16[s_idx] = half4(s_row[r]);
      } else {
        ssm_f32[s_idx] = s_row[r];
      }
    }
  }
  if (sp.snap_end_slot >= 0) {
    dump_reg_state(sp.snap_end_slot);
  }
}

// 12d-1. Chunkwise Parallel WY Gated DeltaNet Prefill (B = 32) — Stage 1:
//        100% parallel across ALL (chunk, Hv) pairs! Computes chunk-local WY matrices
//        W = T @ (beta * exp(G) * K), U = T @ (beta * V), Q_scaled, K_decay, M_causal, G_end
//        via Metal 4 NAX matmul2d(32, 32, 32) and register-resident lower-triangular inversion!
//        Grid = (n_chunks, Hv, 1), TG = (128, 1, 1) (4 SGs, 22.3 KiB SRAM).
kernel void deltanet_cw_stage1(device const float* conv_out [[buffer(0)]],
                               device const float* ab_buf [[buffer(1)]],
                               device const float* a_log [[buffer(2)]],
                               device const float* dt_bias [[buffer(3)]],
                               device half* cw_w [[buffer(4)]],
                               device half* cw_u [[buffer(5)]],
                               device half* cw_q [[buffer(6)]],
                               device half* cw_k [[buffer(7)]],
                               device half* cw_m [[buffer(8)]],
                               device float* cw_gend [[buffer(9)]],
                               constant DeltaNetDims& p [[buffer(10)]],
                               constant DeltaNetSnapPlan& sp [[buffer(11)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint B = 32u;
  const uint M_eff = (sp.M_cw > 0u) ? sp.M_cw : p.M;
  const uint c = tg.x;
  const uint hv = tg.y;
  const uint m0 = c * B;
  if (m0 >= M_eff || hv >= p.Hv) return;

  const uint c_len = min(B, M_eff - m0);
  const uint hk = hv / (p.Hv / p.Hk);
  const uint key_dim = p.Hk * p.Dk;
  const uint Dk = p.Dk;
  const uint Dv = p.Dv;
  const uint Dk4 = Dk >> 2u;
  const uint Dv4 = Dv >> 2u;
  const float inv_sqrt_dk = rsqrt(float(Dk));

  threadgroup half sK[B * 128u];   // 8 KiB
  threadgroup half sQV[B * 128u];  // 8 KiB (holds Q, then beta*V)
  threadgroup float sA[B * B];     // 4 KiB (holds strictly lower-triangular A)
  threadgroup half sT[B * B];      // 2 KiB (holds T = (I + A)^-1)
  threadgroup float sG[B];
  threadgroup float sBeta[B];

  // 1. Prefix-sum log-decay G[t] <= 0 and load beta[t]
  if (sg == 0u) {
    float g = 0.0f;
    float b = 0.0f;
    if (lane < c_len) {
      const size_t ab_base = size_t(m0 + lane) * (2u * p.Hv);
      if (p.ab_precomp == 2u) {
        g = ab_buf[ab_base + hv];
        b = ab_buf[ab_base + p.Hv + hv];
      } else if (p.ab_precomp == 1u) {
        g = log(max(ab_buf[ab_base + hv], 1e-30f));
        b = ab_buf[ab_base + p.Hv + hv];
      } else {
        g = -exp(a_log[hv]) * softplus_f(ab_buf[ab_base + hv] + dt_bias[hv]);
        b = sigmoid_f(ab_buf[ab_base + p.Hv + hv]);
      }
    }
    const float G_val = simd_prefix_inclusive_sum(g);
    sG[lane] = G_val;
    sBeta[lane] = b;
    if (lane == c_len - 1u) {
      cw_gend[size_t(c) * p.Hv + hv] = G_val;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float G_end = sG[c_len - 1u];
  const size_t ch_idx = size_t(c) * p.Hv + hv;
  device half4* cw_q4 = (device half4*)(cw_q + ch_idx * B * Dk);
  device half4* cw_k4 = (device half4*)(cw_k + ch_idx * B * Dk);
  threadgroup half4* sK4 = (threadgroup half4*)sK;
  threadgroup half4* sQV4 = (threadgroup half4*)sQV;

  // 2. Load & L2-normalize Q (* Dk^-0.5) and K; write Q_scaled & K_decay directly to device
  for (uint sub = 0u; sub < 8u; ++sub) {
    const uint t = sg * 8u + sub;
    const uint r_off4 = t * Dk4 + lane;
    if (t < c_len) {
      const size_t cbase = size_t(m0 + t) * p.conv_dim;
      float4 qv = float4(0.0f);
      float4 kv = float4(0.0f);
      if (lane < Dk4) {
        qv = ((device const float4*)(conv_out + cbase + size_t(hk) * Dk))[lane];
        kv = ((device const float4*)(conv_out + cbase + key_dim + size_t(hk) * Dk))[lane];
      }
      const float q_ss = simd_sum(dot(qv, qv));
      const float k_ss = simd_sum(dot(kv, kv));
      if (lane < Dk4) {
        const float4 qn = qv * (rsqrt(q_ss + p.eps) * inv_sqrt_dk);
        const float4 kn = kv * rsqrt(k_ss + p.eps);
        sQV4[r_off4] = half4(qn);
        sK4[r_off4] = half4(kn);
        cw_q4[r_off4] = half4(qn * exp(sG[t]));
        cw_k4[r_off4] = half4(kn * exp(G_end - sG[t]));
      }
    } else if (lane < Dk4) {
      sQV4[r_off4] = half4(0.0h);
      sK4[r_off4] = half4(0.0h);
      cw_q4[r_off4] = half4(0.0h);
      cw_k4[r_off4] = half4(0.0h);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 3. Cooperative 4-SG NAX QK^T -> M_causal (device) and KK^T -> A_strict (sA)
  constexpr auto d_nt = matmul2d_descriptor(
      B, B, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d_nt, execution_simdgroups<4>> op_nt;
  using KTG = tensor<threadgroup half, extents<int32_t, 32, B>, tensor_inline>;

  auto cM = op_nt.template get_destination_cooperative_tensor<KTG, KTG, float>();
  auto cA = op_nt.template get_destination_cooperative_tensor<KTG, KTG, float>();
  for (uint16_t i = 0; i < cM.get_capacity(); ++i) {
    if (cM.is_valid_element(i)) {
      cM[i] = 0.0f;
      cA[i] = 0.0f;
    }
  }
  for (uint kd = 0u; kd < Dk; kd += 32u) {
    KTG tQ(sQV + kd, extents<int32_t, 32, B>(), array<int32_t, 2>{1, int32_t(Dk)});
    KTG tK(sK + kd, extents<int32_t, 32, B>(), array<int32_t, 2>{1, int32_t(Dk)});
    op_nt.run(tQ, tK, cM);
    op_nt.run(tK, tK, cA);
  }

  device half* my_m = cw_m + ch_idx * (B * B);
  for (uint16_t i = 0; i < cM.get_capacity(); ++i) {
    if (!cM.is_valid_element(i)) continue;
    const auto ix = cM.get_multidimensional_index(i);
    const uint t = ix[1];
    const uint j = ix[0];
    const float decay = (j <= t && t < c_len) ? exp(sG[t] - sG[j]) : 0.0f;
    my_m[t * B + j] = (j <= t && t < c_len) ? half(decay * cM[i]) : 0.0h;
    sA[t * B + j] = (j < t && t < c_len) ? (sBeta[t] * decay * cA[i]) : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 4. Exact FP32 Unit Lower-Triangular Inversion T = (I + A)^-1 in SG 0 (zero barriers!)
  //    Simultaneously scale sK *= beta*exp(G) and load sQV = beta*V across all 4 SGs!
  if (sg == 0u) {
    const uint j = lane;
    float t_col[B];
    for (uint t = 0u; t < B; ++t) t_col[t] = (t == j) ? 1.0f : 0.0f;
    for (uint t = j + 1u; t < c_len; ++t) {
      float s = 0.0f;
      for (uint r = j; r < t; ++r) {
        s = fma(sA[t * B + r], t_col[r], s);
      }
      t_col[t] = -s;
    }
    for (uint t = 0u; t < B; ++t) {
      sT[t * B + j] = half(t_col[t]);
    }
  }
  for (uint sub = 0u; sub < 8u; ++sub) {
    const uint t = sg * 8u + sub;
    const float b_t = sBeta[t];
    const float be_t = b_t * exp(sG[t]);
    if (lane < Dk4) {
      sK4[t * Dk4 + lane] = half4(float4(sK4[t * Dk4 + lane]) * be_t);
    }
    if (lane < Dv4) {
      if (t < c_len) {
        const size_t vbase = size_t(m0 + t) * p.conv_dim + 2u * key_dim + size_t(hv) * Dv;
        const float4 vv = ((device const float4*)(conv_out + vbase))[lane];
        sQV4[t * Dv4 + lane] = half4(vv * b_t);
      } else {
        sQV4[t * Dv4 + lane] = half4(0.0h);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 5. Parallel 4-SG NAX W = T @ (beta*exp(G)*K) and U = T @ (beta*V)
  constexpr auto d_nn = matmul2d_descriptor(
      B, 32, B, false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<d_nn, execution_simdgroup> op_nn;
  using TTG = tensor<threadgroup half, extents<int32_t, B, B>, tensor_inline>;
  using RTG = tensor<threadgroup half, extents<int32_t, 32, B>, tensor_inline>;
  const uint col0 = sg * 32u;
  TTG tT(sT, extents<int32_t, B, B>(), array<int32_t, 2>{1, int32_t(B)});

  if (col0 < Dk) {
    auto cW = op_nn.template get_destination_cooperative_tensor<TTG, RTG, float>();
    RTG tK(sK + col0, extents<int32_t, 32, B>(), array<int32_t, 2>{1, int32_t(Dk)});
    op_nn.run(tT, tK, cW);
    device half* my_w = cw_w + ch_idx * B * Dk;
    for (uint16_t i = 0; i < cW.get_capacity(); ++i) {
      if (!cW.is_valid_element(i)) continue;
      const auto ix = cW.get_multidimensional_index(i);
      my_w[ix[1] * Dk + col0 + ix[0]] = half(cW[i]);
    }
  }
  if (col0 < Dv) {
    auto cU = op_nn.template get_destination_cooperative_tensor<TTG, RTG, float>();
    RTG tV(sQV + col0, extents<int32_t, 32, B>(), array<int32_t, 2>{1, int32_t(Dv)});
    op_nn.run(tT, tV, cU);
    device half* my_u = cw_u + ch_idx * B * Dv;
    for (uint16_t i = 0; i < cU.get_capacity(); ++i) {
      if (!cU.is_valid_element(i)) continue;
      const auto ix = cU.get_multidimensional_index(i);
      my_u[ix[1] * Dv + col0 + ix[0]] = half(cU[i]);
    }
  }
}

// 12d-2. Chunkwise Parallel WY Gated DeltaNet Prefill (B = 32) — Stage 2:
//        Inter-chunk NAX state propagation + direct in-kernel periodic / M-1 / M snapshotting!
//        Grid = (Dv / 32, Hv, 1), TG = (32, 1, 1) (64 TGs saturating all M5 Pro cores, 26 KiB SRAM).
kernel void deltanet_cw_stage2(device const half* cw_w [[buffer(0)]],
                               device const half* cw_u [[buffer(1)]],
                               device const half* cw_q [[buffer(2)]],
                               device const half* cw_k [[buffer(3)]],
                               device const half* cw_m [[buffer(4)]],
                               device const float* cw_gend [[buffer(5)]],
                               device const float* conv_out [[buffer(6)]],
                               device const float* ab_buf [[buffer(7)]],
                               device const float* a_log [[buffer(8)]],
                               device const float* dt_bias [[buffer(9)]],
                               device void* ssm_state [[buffer(10)]],
                               device float* cw_o [[buffer(11)]],
                               device uchar* snap_pool [[buffer(12)]],
                               constant DeltaNetDims& p [[buffer(13)]],
                               constant DeltaNetSnapPlan& sp [[buffer(14)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint B = 32u;
  const uint dv0 = tg.x * 32u;
  const uint hv = tg.y;
  if (dv0 >= p.Dv || hv >= p.Hv) return;

  const uint M_eff = (sp.M_cw > 0u) ? sp.M_cw : p.M;
  const uint n_chunks = (M_eff + B - 1u) / B;
  const uint Dk = p.Dk;
  const uint Dv = p.Dv;
  const uint Dk4 = Dk >> 2u;

  threadgroup float sS[32u * 128u];  // 16 KiB exact FP32 state S[dv0..dv0+31, 0..Dk-1]
  threadgroup half sS_h[32u * 128u]; //  8 KiB FP16 view for peak-rate NAX matmul2d
  threadgroup half sU[B * 32u];      //  2 KiB U_true[32_t, 32_dv]

  threadgroup float4* sS4 = (threadgroup float4*)sS;
  threadgroup half4* sSh4 = (threadgroup half4*)sS_h;

  // Load initial recurrent state S[hv, dv0..dv0+31, 0..Dk-1] into FP32 SRAM
  device float4* ssm_f32 = (device float4*)ssm_state;
  device half4* ssm_f16 = (device half4*)ssm_state;
  for (uint r = 0u; r < 32u; ++r) {
    if (lane < Dk4) {
      const size_t s_idx = (size_t(hv) * Dv + dv0 + r) * Dk4 + lane;
      sS4[r * Dk4 + lane] = (p.state_fp16 != 0u) ? float4(ssm_f16[s_idx]) : ssm_f32[s_idx];
    }
  }

  auto dump_sram_state = [&](device void* dst_raw) {
    device float4* df = (device float4*)dst_raw;
    device half4* dh = (device half4*)dst_raw;
    for (uint r = 0u; r < 32u; ++r) {
      if (lane < Dk4) {
        const size_t s_idx = (size_t(hv) * Dv + dv0 + r) * Dk4 + lane;
        const float4 v = sS4[r * Dk4 + lane];
        if (p.state_fp16 != 0u) dh[s_idx] = half4(v);
        else df[s_idx] = v;
      }
    }
  };

  constexpr auto d_nt = matmul2d_descriptor(
      B, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto d_nn = matmul2d_descriptor(
      B, 32, B, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto d_tn = matmul2d_descriptor(
      32, 32, B, true, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<d_nt, execution_simdgroup> op_nt;
  matmul2d<d_nn, execution_simdgroup> op_nn;
  matmul2d<d_tn, execution_simdgroup> op_tn;

  using DDEV = tensor<device half, extents<int32_t, 32, B>, tensor_inline>;
  using MDEV = tensor<device half, extents<int32_t, B, B>, tensor_inline>;
  using STG = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>;
  using UTG = tensor<threadgroup half, extents<int32_t, 32, B>, tensor_inline>;

  uint snap_cur = 0u;
  const size_t hv_dv = size_t(p.Hv) * Dv;

  for (uint c = 0u; c < n_chunks; ++c) {
    // 1. Update FP16 view of sS for NAX reads
    for (uint r = 0u; r < 32u; ++r) {
      if (lane < Dk4) sSh4[r * Dk4 + lane] = half4(sS4[r * Dk4 + lane]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const size_t ch_idx = size_t(c) * p.Hv + hv;
    device const half* w_ptr = cw_w + ch_idx * B * Dk;
    device const half* u_ptr = cw_u + ch_idx * B * Dv + dv0;
    device const half* q_ptr = cw_q + ch_idx * B * Dk;
    device const half* k_ptr = cw_k + ch_idx * B * Dk;
    device const half* m_ptr = cw_m + ch_idx * (B * B);

    // 2. U_true = U - W @ S^T
    auto cWS = op_nt.template get_destination_cooperative_tensor<DDEV, STG, float>();
    for (uint16_t i = 0; i < cWS.get_capacity(); ++i) {
      if (cWS.is_valid_element(i)) cWS[i] = 0.0f;
    }
    for (uint kd = 0u; kd < Dk; kd += 32u) {
      DDEV tW((device half*)w_ptr + kd, extents<int32_t, 32, B>(), array<int32_t, 2>{1, int32_t(Dk)});
      STG tS(sS_h + kd, extents<int32_t, 32, 32>(), array<int32_t, 2>{1, int32_t(Dk)});
      op_nt.run(tW, tS, cWS);
    }
    for (uint16_t i = 0; i < cWS.get_capacity(); ++i) {
      if (!cWS.is_valid_element(i)) continue;
      const auto ix = cWS.get_multidimensional_index(i);
      const uint t = ix[1];
      const uint dv_l = ix[0];
      sU[t * 32u + dv_l] = half(float(u_ptr[t * Dv + dv_l]) - cWS[i]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 3. O = Q_scaled @ S^T + M_causal @ U_true -> cw_o (FP32)
    auto cO = op_nt.template get_destination_cooperative_tensor<DDEV, STG, float>();
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
      if (cO.is_valid_element(i)) cO[i] = 0.0f;
    }
    for (uint kd = 0u; kd < Dk; kd += 32u) {
      DDEV tQ((device half*)q_ptr + kd, extents<int32_t, 32, B>(), array<int32_t, 2>{1, int32_t(Dk)});
      STG tS(sS_h + kd, extents<int32_t, 32, 32>(), array<int32_t, 2>{1, int32_t(Dk)});
      op_nt.run(tQ, tS, cO);
    }
    {
      MDEV tM((device half*)m_ptr, extents<int32_t, B, B>(), array<int32_t, 2>{1, int32_t(B)});
      UTG tU(sU, extents<int32_t, 32, B>(), array<int32_t, 2>{1, 32});
      op_nn.run(tM, tU, cO);
    }
    const uint m0 = c * B;
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
      if (!cO.is_valid_element(i)) continue;
      const auto ix = cO.get_multidimensional_index(i);
      const uint m = m0 + ix[1];
      if (m < M_eff) {
        cw_o[size_t(m) * hv_dv + size_t(hv) * Dv + dv0 + ix[0]] = cO[i];
      }
    }

    // 4. Exact FP32 state update: S = exp(G_end) * S + U_true^T @ K_decay
    const float decay = exp(cw_gend[ch_idx]);
    UTG tU(sU, extents<int32_t, 32, B>(), array<int32_t, 2>{1, 32});
    for (uint kd = 0u; kd < Dk; kd += 32u) {
      auto cDS = op_tn.template get_destination_cooperative_tensor<UTG, DDEV, float>();
      DDEV tK((device half*)k_ptr + kd, extents<int32_t, 32, B>(), array<int32_t, 2>{1, int32_t(Dk)});
      op_tn.run(tU, tK, cDS);
      for (uint16_t i = 0; i < cDS.get_capacity(); ++i) {
        if (!cDS.is_valid_element(i)) continue;
        const auto ix = cDS.get_multidimensional_index(i);
        const uint s_off = ix[1] * Dk + kd + ix[0];
        sS[s_off] = fma(sS[s_off], decay, cDS[i]);
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 5. Periodic snapshot capture right at chunk boundary (zero extra pass!)
    const uint toks_done = min((c + 1u) * B, M_eff);
    if (snap_cur < sp.n_periodic && sp.periodic_m[snap_cur] == toks_done) {
      dump_sram_state(snap_pool + size_t(sp.periodic_slot[snap_cur]) * sp.slot_stride_bytes + sp.layer_ssm_off);
      ++snap_cur;
    }
  }

  // Optional exact M-1 snapshot + final single rank-1 FP32 delta step for token M-1!
  if (sp.snap_m1_slot >= 0 && M_eff < p.M) {
    dump_sram_state(snap_pool + size_t(sp.snap_m1_slot) * sp.slot_stride_bytes + sp.layer_ssm_off);

    const uint m_last = p.M - 1u;
    const uint hk = hv / (p.Hv / p.Hk);
    const uint key_dim = p.Hk * Dk;
    const size_t cbase = size_t(m_last) * p.conv_dim;
    float4 qv = float4(0.0f);
    float4 kv = float4(0.0f);
    if (lane < Dk4) {
      qv = ((device const float4*)(conv_out + cbase + size_t(hk) * Dk))[lane];
      kv = ((device const float4*)(conv_out + cbase + key_dim + size_t(hk) * Dk))[lane];
    }
    const float q_ss = simd_sum(dot(qv, qv));
    const float k_ss = simd_sum(dot(kv, kv));
    const float4 q4 = qv * (rsqrt(q_ss + p.eps) * rsqrt(float(Dk)));
    const float4 k4 = kv * rsqrt(k_ss + p.eps);

    const size_t ab_base = size_t(m_last) * (2u * p.Hv);
    float alpha, beta;
    if (p.ab_precomp == 2u) {
      alpha = exp(ab_buf[ab_base + hv]);
      beta = ab_buf[ab_base + p.Hv + hv];
    } else if (p.ab_precomp == 1u) {
      alpha = ab_buf[ab_base + hv];
      beta = ab_buf[ab_base + p.Hv + hv];
    } else {
      alpha = exp(-exp(a_log[hv]) * softplus_f(ab_buf[ab_base + hv] + dt_bias[hv]));
      beta = sigmoid_f(ab_buf[ab_base + p.Hv + hv]);
    }
    device const float* v_row = conv_out + cbase + 2u * key_dim + size_t(hv) * Dv + dv0;
    for (uint r = 0u; r < 32u; ++r) {
      float4 sr = (lane < Dk4) ? (sS4[r * Dk4 + lane] * alpha) : float4(0.0f);
      const float kv_mem = simd_sum(dot(sr, k4));
      const float delta = (v_row[r] - kv_mem) * beta;
      sr = fma(k4, delta, sr);
      if (lane < Dk4) sS4[r * Dk4 + lane] = sr;
      const float yv = simd_sum(dot(sr, q4));
      if (lane == 0u) {
        cw_o[size_t(m_last) * hv_dv + size_t(hv) * Dv + dv0 + r] = yv;
      }
    }
  }

  dump_sram_state(ssm_state);
  if (sp.snap_end_slot >= 0) {
    dump_sram_state(snap_pool + size_t(sp.snap_end_slot) * sp.slot_stride_bytes + sp.layer_ssm_off);
  }
}

// 12d-3. Chunkwise WY Stage 3: 100% Parallel Fused Gated RMSNorm(O) * norm_w * SiLU(z)
//        Grid = (Hv, M, 1), TG = (32, 1, 1).
kernel void deltanet_cw_norm(device const float* cw_o [[buffer(0)]],
                             device const void* z_in [[buffer(1)]],
                             device const half* norm_w [[buffer(2)]],
                             device void* out_buf [[buffer(3)]],
                             constant DeltaNetDims& p [[buffer(4)]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
  const uint hv = tg.x;
  const uint m = tg.y;
  if (hv >= p.Hv || m >= p.M) return;

  const uint Dv4 = p.Dv >> 2u;
  const size_t base4 = (size_t(m) * p.Hv + hv) * Dv4;
  const float4 ov = (lane < Dv4) ? ((device const float4*)cw_o)[base4 + lane] : float4(0.0f);
  const float ss = simd_sum(dot(ov, ov));
  if (lane < Dv4) {
    const float inv = rsqrt(ss / float(p.Dv) + p.eps);
    const float4 nw = float4(((device const half4*)norm_w)[lane]);
    const float4 zv = (p.qkv_is_f32 != 0u)
                          ? ((device const float4*)z_in)[base4 + lane]
                          : float4(((device const half4*)z_in)[base4 + lane]);
    const float4 gz = zv / (1.0f + exp(-zv));
    const float4 res = ov * inv * nw * gz;
    if (p.out_is_f32 != 0u) {
      ((device float4*)out_buf)[base4 + lane] = res;
    } else {
      ((device half4*)out_buf)[base4 + lane] = half4(res);
    }
  }
}

// ---------------------------------------------------------------------------
// 13. Gemma-4 Native Layer Primitives (layer_scalar, PLE residual injection)
//     Zero overhead when unused (completely skipped for Qwen3 / DeltaNet).
// ---------------------------------------------------------------------------

struct PleDims {
  uint H;
  uint P;
  uint M;
  uint tok_off;
  uint has_gate;
  uint has_norm;
  uint use_embed_table;
  float eps;
};

kernel void scale_residual_f32(device float4* h4 [[buffer(0)]],
                               constant float& scalar [[buffer(1)]],
                               constant uint& n4 [[buffer(2)]],
                               uint i [[thread_position_in_grid]]) {
  if (i < n4) h4[i] *= scalar;
}

// mid[m, p] = (has_gate ? gelu_tanh(dot(h[m], gate_w[p])) : 1.0f) * ple_tok[m, p]
// Grid = (P, M, 1), TG = (128, 1, 1).
kernel void ple_gate_mul(device const float* h [[buffer(0)]],
                         device const half* gate_w [[buffer(1)]],
                         device const half* ple_src [[buffer(2)]],
                         device const int* tokens [[buffer(3)]],
                         device float* mid [[buffer(4)]],
                         constant PleDims& p [[buffer(5)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
  const uint pid = tg.x;
  const uint m = tg.y;
  if (pid >= p.P || m >= p.M) return;

  float g = 1.0f;
  if (p.has_gate != 0u) {
    threadgroup float red[8];
    const uint H4 = p.H >> 2u;
    device const float4* h4 = (device const float4*)(h + size_t(m) * p.H);
    device const half4* gw4 = (device const half4*)(gate_w + size_t(pid) * p.H);
    float acc = 0.0f;
    for (uint i = tid; i < H4; i += 128u) {
      acc += dot(h4[i], float4(gw4[i]));
    }
    const float gv = tg_sum_fast(acc, red, sg, lane, 4u);
    g = gelu_tanh_f(gv);
  }

  if (tid == 0u) {
    const size_t row = (p.use_embed_table != 0u) ? size_t(tokens[p.tok_off + m]) : size_t(m);
    const float pe = float(ple_src[row * p.P + pid]);
    mid[size_t(m) * p.P + pid] = g * pe;
  }
}

// tmp_h[m, h] = dot(mid[m], proj_w[h])  (Grid = (ceil(H / 256), M, 1), TG = (256, 1, 1))
kernel void ple_proj_f32(device const float* mid [[buffer(0)]],
                         device const half* proj_w [[buffer(1)]],
                         device float* tmp_h [[buffer(2)]],
                         constant PleDims& p [[buffer(3)]],
                         uint2 g [[thread_position_in_grid]]) {
  const uint hid = g.x;
  const uint m = g.y;
  if (hid >= p.H || m >= p.M) return;
  device const float* mr = mid + size_t(m) * p.P;
  device const half* pw = proj_w + size_t(hid) * p.P;
  float acc = 0.0f;
  for (uint i = 0u; i < p.P; ++i) {
    acc = fma(mr[i], float(pw[i]), acc);
  }
  tmp_h[size_t(m) * p.H + hid] = acc;
}

// h[m] += (has_norm ? RMSNorm(tmp_h[m], norm_w, eps) : tmp_h[m])
// Grid = (M, 1, 1), TG = (256, 1, 1).
kernel void ple_norm_add_f32(device const float* tmp_h [[buffer(0)]],
                             device const half* norm_w [[buffer(1)]],
                             device float* h [[buffer(2)]],
                             constant PleDims& p [[buffer(3)]],
                             uint m [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  if (m >= p.M) return;
  const uint H4 = p.H >> 2u;
  device const float4* t4 = (device const float4*)(tmp_h + size_t(m) * p.H);
  device float4* h4 = (device float4*)(h + size_t(m) * p.H);

  if (p.has_norm == 0u) {
    for (uint i = tid; i < H4; i += 256u) {
      h4[i] += t4[i];
    }
    return;
  }

  threadgroup float red[16];
  float ss = 0.0f;
  for (uint i = tid; i < H4; i += 256u) {
    const float4 v = t4[i];
    ss += dot(v, v);
  }
  const float inv = rsqrt(tg_sum_fast(ss, red, sg, lane, 8u) / float(p.H) + p.eps);
  device const half4* nw4 = (device const half4*)norm_w;
  for (uint i = tid; i < H4; i += 256u) {
    h4[i] += t4[i] * inv * float4(nw4[i]);
  }
}

// GPU-speed (275 GB/s) strided per-head FP16 KV row copy for MTLStorageModePrivate dynamic growth,
// prefix snapshot/restore, and attn tests. Supports arbitrary head_dim D in {64, 128, 256, 512}.
// Dims: N = total_heads, M = copy_tokens, K = src_Lmax, Lmax = dst_Lmax, D = head_dim, extra = zero_tail.
kernel void kv_copy_rows(device const uint4* srcK [[buffer(0)]],
                         device const uint4* srcV [[buffer(1)]],
                         device uint4* dstK [[buffer(2)]],
                         device uint4* dstV [[buffer(3)]],
                         constant Dims& p [[buffer(4)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
  const uint row_u4 = p.D >> 3u;
  const uint fh = tg.y;
  const uint lim = p.extra ? p.Lmax : p.M;
  if (fh >= p.N) return;
  if (row_u4 == 16u) {
    // Fast 2-tokens-per-TG path for head_dim == 128
    const uint pos = tg.x * 2u + (lane >> 4u);
    const uint hl = lane & 15u;
    if (pos >= lim) return;
    const size_t dst_idx = (size_t(fh) * p.Lmax + pos) * 16u + hl;
    if (pos < p.M) {
      const size_t src_idx = (size_t(fh) * p.K + pos) * 16u + hl;
      dstK[dst_idx] = srcK[src_idx];
      dstV[dst_idx] = srcV[src_idx];
    } else {
      dstK[dst_idx] = uint4(0u);
      dstV[dst_idx] = uint4(0u);
    }
    return;
  }
  const uint pos = tg.x;
  if (pos >= lim) return;
  const size_t dst_base = (size_t(fh) * p.Lmax + pos) * row_u4;
  if (pos < p.M) {
    const size_t src_base = (size_t(fh) * p.K + pos) * row_u4;
    for (uint u = lane; u < row_u4; u += 32u) {
      dstK[dst_base + u] = srcK[src_base + u];
      dstV[dst_base + u] = srcV[src_base + u];
    }
  } else {
    for (uint u = lane; u < row_u4; u += 32u) {
      dstK[dst_base + u] = uint4(0u);
      dstV[dst_base + u] = uint4(0u);
    }
  }
}

// ---------------------------------------------------------------------------
// 14. Generalized Multi-Architecture Metal 4 Kernels
//     Supports:
//       - head_dim in {64, 128, 256, 512}, arbitrary GQA (including 3 on SmolLM2!)
//       - Optional QK-RMSNorm (Llama/Mistral/SmolLM skip), V-RMSNorm (Gemma-4), k_eq_v (Gemma-4)
//       - Partial NeoX RoPE (Qwen3.5), Proportional RoPE (Gemma-4), NoPE (SmolLM3)
//       - Attention Output Sigmoid Gate (Qwen3.5)
//       - Gemma-4 4-norm / 6-norm residual block helpers & final logit softcapping
//       - KIVI Q4 KV Cache for head_dim == 256 (Qwen3.5-2B)
// ---------------------------------------------------------------------------

struct GenAttnDims {
  uint Hq;
  uint Hkv;
  uint D;
  uint M;
  uint pos0;
  uint Lmax;
  uint qkv_stride;
  uint rotary_dim;
  uint nsplit;
  uint window_size;
  uint flags;          // b0=has_qk_norm, b1=has_v_norm, b2=k_eq_v, b3=verify, b4=tree, b5=chunk_slot
  uint gate_off;
  float eps;
  float attn_scale;
  uint n_sinks;
  uint S_cap;
  uint M_cap;
  uint T_cap;
  uint R_cap;
  uint n_blocks;
  uint bulk_end;
  uint res_len;
  uint n_sinks_cur;
  uint num_q_splits;
  uint num_total_splits;
  uint M_pad;
  uint extra0;
  uint extra1;
  uint ring_mask;      // 0 = linear KV addressing, (ring_cap - 1) = power-of-two circular sliding ring
};

// 14a. Generalized QK-(optional RMSNorm) + (full/partial/proportional/NoPE) RoPE + V-(optional RMSNorm) + KV write.
//      Supports D in {64, 128, 256, 512}, k_eq_v, chunk_slot (extra), M=1 / Prefill / Verify (contiguous [Hq, M_pad, D]).
kernel void qk_norm_rope_kv_write_gen(device const half* qkv [[buffer(0)]],
                                      device const half* qn [[buffer(1)]],
                                      device const half* kn [[buffer(2)]],
                                      device const float* inv_freq [[buffer(3)]],
                                      device half* Q [[buffer(4)]],
                                      device half* Kc [[buffer(5)]],
                                      device half* Vc [[buffer(6)]],
                                      device const int* tr [[buffer(7)]],
                                      constant GenAttnDims& p [[buffer(8)]],
                                      uint2 g [[threadgroup_position_in_grid]],
                                      uint lane [[thread_index_in_simdgroup]]) {
  const uint head = g.x, m = g.y;
  if (m >= p.M) return;
  const bool has_qk_norm = (p.flags & 1u) != 0u;
  const bool has_v_norm  = (p.flags & 2u) != 0u;
  const bool k_eq_v      = (p.flags & 4u) != 0u;
  const bool is_tree     = (p.flags & 16u) != 0u;
  const bool chunk_slot  = (p.flags & 32u) != 0u;

  const uint D = p.D;
  const uint lin_slot = chunk_slot ? m : (p.pos0 + m);
  const uint slot = (!chunk_slot && p.ring_mask != 0u) ? (lin_slot & p.ring_mask) : lin_slot;
  const uint pos = is_tree ? (p.pos0 + uint(tr[TR_DEPTH + m])) : (p.pos0 + m);
  device const half* row = qkv + size_t(m) * p.qkv_stride;

  if (head >= p.Hq + p.Hkv) {
    const uint hv = head - p.Hq - p.Hkv;
    const uint v_src_head = k_eq_v ? (p.Hq + hv) : (p.Hq + p.Hkv + hv);
    device const half* vr = row + size_t(v_src_head) * D;
    device half* vd = Vc + (size_t(hv) * p.Lmax + slot) * D;
    if (has_v_norm) {
      float ss = 0.0f;
      for (uint d = lane; d < D; d += 32u) {
        const float v = float(vr[d]);
        ss = fma(v, v, ss);
      }
      const float inv = rsqrt(simd_sum(ss) / float(D) + p.eps);
      for (uint d = lane; d < D; d += 32u) {
        vd[d] = half(float(vr[d]) * inv);
      }
    } else {
      for (uint d = lane; d < D; d += 32u) {
        vd[d] = vr[d];
      }
    }
    return;
  }

  const bool is_q = head < p.Hq;
  device const half* hr = row + size_t(head) * D;
  device const half* nw = is_q ? qn : kn;

  float inv = 1.0f;
  if (has_qk_norm) {
    float ss = 0.0f;
    for (uint d = lane; d < D; d += 32u) {
      const float v = float(hr[d]);
      ss = fma(v, v, ss);
    }
    inv = rsqrt(simd_sum(ss) / float(D) + p.eps);
  }

  device half* dst;
  if (is_q) {
    if (p.M == 1u) {
      dst = Q + size_t(head) * D;
    } else {
      const uint M_pad = (p.M + 63u) & ~63u;
      dst = Q + (size_t(head) * M_pad + m) * D;
    }
  } else {
    const uint hk = head - p.Hq;
    dst = Kc + (size_t(hk) * p.Lmax + slot) * D;
  }

  const uint half_rot = p.rotary_dim >> 1u;
  const float fpos = float(pos);
  for (uint i = lane; i < half_rot; i += 32u) {
    const uint j = i + half_rot;
    float x0 = float(hr[i]);
    float x1 = float(hr[j]);
    if (has_qk_norm) {
      x0 *= inv * float(nw[i]);
      x1 *= inv * float(nw[j]);
    }
    const float ang = fpos * inv_freq[i];
    float c;
    const float s = sincos(ang, c);
    dst[i] = half(x0 * c - x1 * s);
    dst[j] = half(x1 * c + x0 * s);
  }
  for (uint d = p.rotary_dim + lane; d < D; d += 32u) {
    float v = float(hr[d]);
    if (has_qk_norm) v *= inv * float(nw[d]);
    dst[d] = half(v);
  }
}

// 14b. Qwen3.5 Attention Output Sigmoid Gate: att[m, d] *= sigmoid(qkv[m, gate_off + d])
kernel void mul_sigmoid_gate(device half* att [[buffer(0)]],
                             device const half* qkv [[buffer(1)]],
                             constant GenAttnDims& p [[buffer(2)]],
                             uint2 g [[thread_position_in_grid]]) {
  const uint hqd = p.Hq * p.D;
  if (g.x >= hqd || g.y >= p.M) return;
  const size_t a_idx = size_t(g.y) * hqd + g.x;
  const size_t g_idx = size_t(g.y) * p.qkv_stride + p.gate_off + g.x;
  att[a_idx] = half(float(att[a_idx]) * sigmoid_f(float(qkv[g_idx])));
}

// 14c. Generalized M=1 FlashAttention Decode for D_T in {64, 128, 256, 512} & ANY GQA (1, 2, 3, 4, 8, ...).
//      Grid = (nsplit, Hq, 1), TG = (128, 1, 1) (4 simdgroups per split/head).
template <uint D_T>
kernel void attn_dec_gen(device const half* Q [[buffer(0)]],
                         device const half* Kc [[buffer(1)]],
                         device const half* Vc [[buffer(2)]],
                         device float* Op [[buffer(3)]],
                         device float2* ML [[buffer(4)]],
                         device half* O [[buffer(5)]],
                         constant GenAttnDims& p [[buffer(6)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint S_DEC = 4u;
  constexpr uint UK = 4u;
  constexpr uint E = D_T / 32u;  // 2 (D=64), 4 (D=128), 8 (D=256), 16 (D=512)
  constexpr uint N2 = E / 2u;    // 1, 2, 4, 8 half2 loads per lane

  const uint split = tg.x;
  const uint head = tg.y;
  if (split >= p.nsplit || head >= p.Hq) return;
  const uint gqa = p.Hq / p.Hkv;
  const uint hk = head / gqa;
  const uint Lk = p.pos0 + 1u;
  const uint k_start = (p.window_size > 0u && Lk > p.window_size) ? (Lk - p.window_size) : 0u;
  const uint k_count = Lk - k_start;
  const float qscale = p.attn_scale * LOG2E;

  float2 q[N2], o[N2];
  device const half2* qp = (device const half2*)(Q + size_t(head) * D_T) + lane * N2;
  #pragma unroll
  for (uint j = 0u; j < N2; ++j) {
    q[j] = float2(qp[j]) * qscale;
    o[j] = float2(0.0f);
  }
  float m = -INFINITY;
  float l = 0.0f;

  const uint per = (k_count + p.nsplit - 1u) / p.nsplit;
  const uint kb0 = min(k_start + split * per, Lk);
  const uint kb1 = min(kb0 + per, Lk);
  const uint per_sg = (kb1 - kb0 + S_DEC - 1u) / S_DEC;
  const uint s0 = min(kb0 + sg * per_sg, kb1);
  const uint s1 = min(s0 + per_sg, kb1);

  device const half2* kp = (device const half2*)(Kc + size_t(hk) * p.Lmax * D_T) + lane * N2;
  device const half2* vp = (device const half2*)(Vc + size_t(hk) * p.Lmax * D_T) + lane * N2;
  constexpr uint ROW_H2 = D_T / 2u;

  for (uint kb = s0; kb < s1; kb += UK) {
    float sc[UK];
    #pragma unroll
    for (uint i = 0u; i < UK; ++i) {
      const uint idx_lin = min(kb + i, Lk - 1u);
      const uint idx = (p.ring_mask != 0u) ? (idx_lin & p.ring_mask) : idx_lin;
      device const half2* kr = kp + size_t(idx) * ROW_H2;
      float dsum = 0.0f;
      #pragma unroll
      for (uint j = 0u; j < N2; ++j) {
        dsum += dot(q[j], float2(kr[j]));
      }
      sc[i] = (kb + i < s1) ? simd_sum(dsum) : -INFINITY;
    }
    float mx = m;
    #pragma unroll
    for (uint i = 0u; i < UK; ++i) mx = max(mx, sc[i]);
    const float base = (mx == -INFINITY) ? 0.0f : mx;
    const float alpha = exp2(m - base);
    m = mx;
    l *= alpha;
    #pragma unroll
    for (uint j = 0u; j < N2; ++j) o[j] *= alpha;
    #pragma unroll
    for (uint i = 0u; i < UK; ++i) {
      const float pv = exp2(sc[i] - base);
      l += pv;
      const uint idx_lin = min(kb + i, Lk - 1u);
      const uint idx = (p.ring_mask != 0u) ? (idx_lin & p.ring_mask) : idx_lin;
      device const half2* vr = vp + size_t(idx) * ROW_H2;
      #pragma unroll
      for (uint j = 0u; j < N2; ++j) {
        o[j] = fma(pv, float2(vr[j]), o[j]);
      }
    }
  }

  threadgroup float tm[S_DEC], tl[S_DEC];
  threadgroup float to[S_DEC][D_T];
  if (lane == 0u) {
    tm[sg] = m;
    tl[sg] = l;
  }
  #pragma unroll
  for (uint j = 0u; j < N2; ++j) {
    to[sg][lane * E + j * 2u + 0u] = o[j].x;
    to[sg][lane * E + j * 2u + 1u] = o[j].y;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint d = tid; d < D_T; d += S_DEC * 32u) {
    float mm = -INFINITY;
    for (uint g = 0u; g < S_DEC; ++g) mm = max(mm, tm[g]);
    const float base = (mm == -INFINITY) ? 0.0f : mm;
    float den = 0.0f, num = 0.0f;
    for (uint g = 0u; g < S_DEC; ++g) {
      const float wg = (tm[g] == -INFINITY) ? 0.0f : exp2(tm[g] - base);
      den += wg * tl[g];
      num += wg * to[g][d];
    }
    if (p.nsplit == 1u) {
      O[size_t(head) * D_T + d] = half((den > 0.0f) ? (num / den) : 0.0f);
    } else {
      Op[(size_t(split) * p.Hq + head) * D_T + d] = num;
      if (d == 0u) ML[size_t(split) * p.Hq + head] = float2(mm, den);
    }
  }
}

template <uint D_T>
kernel void attn_merge_gen(device const float* Op [[buffer(0)]],
                           device const float2* ML [[buffer(1)]],
                           device half* O [[buffer(2)]],
                           constant GenAttnDims& p [[buffer(3)]],
                           uint head [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint E = D_T / 32u;
  constexpr uint N2 = E / 2u;
  const float2 ml = (lane < p.nsplit) ? ML[size_t(lane) * p.Hq + head] : float2(-INFINITY, 0.0f);
  const float mx = simd_max(ml.x);
  const bool ok = ml.x != -INFINITY;
  const float w = ok ? exp2(ml.x - mx) : 0.0f;
  const float den = simd_sum(w * ml.y);
  const float inv_den = (den > 0.0f) ? (1.0f / den) : 0.0f;
  uint mask = uint(simd_vote::vote_t(simd_ballot(ok)));
  float2 num[N2];
  #pragma unroll
  for (uint j = 0u; j < N2; ++j) num[j] = float2(0.0f);
  while (mask) {
    const uint s = ctz(mask);
    mask &= mask - 1u;
    const float ws = simd_shuffle(w, s);
    device const float2* op2 = (device const float2*)(Op + (size_t(s) * p.Hq + head) * D_T) + lane * N2;
    #pragma unroll
    for (uint j = 0u; j < N2; ++j) num[j] = fma(ws, op2[j], num[j]);
  }
  device half2* o2 = (device half2*)(O + size_t(head) * D_T) + lane * N2;
  #pragma unroll
  for (uint j = 0u; j < N2; ++j) o2[j] = half2(num[j] * inv_den);
}

#define INST_ATTN_DEC_GEN(d) \
  template [[host_name("attn_dec_gen_d" #d)]] kernel void attn_dec_gen<d>( \
      device const half*, device const half*, device const half*, \
      device float*, device float2*, device half*, constant GenAttnDims&, uint2, uint, uint, uint); \
  template [[host_name("attn_merge_gen_d" #d)]] kernel void attn_merge_gen<d>( \
      device const float*, device const float2*, device half*, constant GenAttnDims&, uint, uint);

INST_ATTN_DEC_GEN(64)
INST_ATTN_DEC_GEN(128)
INST_ATTN_DEC_GEN(256)
INST_ATTN_DEC_GEN(512)

// 14c-fast. Zero-SRAM 4-SG Coalesced uint4 GQA-Grouped FlashAttention Decode for D=256 & D=512!
//           - D=256: 32 lanes x 1 uint4 (8 halves) = exact 256-half row in ONE 16B transaction!
//           - D=512: 32 lanes x 2 uint4 (16 halves) = exact 512-half row in TWO 16B transactions!
//           - All AT_G query heads of the same KV head share ONE K/V load (4x less KV traffic on Qwen3.5-2B!).
//           - Zero SRAM, zero barriers, 4 independent splits per TG, normalized half4 partials (supports <= 64 splits!).
template <uint D_T, uint AT_G>
kernel void attn_dec_gen_1sg(device const half* Q [[buffer(0)]],
                             device const half* Kc [[buffer(1)]],
                             device const half* Vc [[buffer(2)]],
                             device half* Op [[buffer(3)]],
                             device float2* ML [[buffer(4)]],
                             device half* O [[buffer(5)]],
                             constant GenAttnDims& p [[buffer(6)]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint UK = 4u;
  constexpr uint U4 = D_T / 256u;     // 1 (D=256), 2 (D=512)
  constexpr uint N4 = U4 * 2u;        // 2 float4 (D=256), 4 float4 (D=512)
  constexpr uint ROW_U4 = D_T / 8u;   // 32 (D=256), 64 (D=512)

  const uint split = tg.x * 4u + sg;
  const uint head0 = tg.y * AT_G;
  if (split >= p.nsplit || head0 >= p.Hq) return;

  const uint gqa = p.Hq / p.Hkv;
  const uint hk = head0 / gqa;
  const uint Lk = p.pos0 + 1u;
  const uint k_start = (p.window_size > 0u && Lk > p.window_size) ? (Lk - p.window_size) : 0u;
  const uint k_count = Lk - k_start;
  const float qscale = p.attn_scale * LOG2E;

  const uint per = (k_count + p.nsplit - 1u) / p.nsplit;
  const uint s0 = min(k_start + split * per, Lk);
  const uint s1 = min(s0 + per, Lk);

  if (s0 >= s1 && p.nsplit > 1u) {
    if (lane == 0u) {
      #pragma unroll
      for (uint g = 0u; g < AT_G; ++g) {
        ML[size_t(split) * p.Hq + head0 + g] = float2(-INFINITY, 0.0f);
      }
    }
    return;
  }

  float4 q[AT_G][N4];
  float4 o[AT_G][N4];
  float m[AT_G];
  float l[AT_G];
  #pragma unroll
  for (uint g = 0u; g < AT_G; ++g) {
    device const uint4* qp = (device const uint4*)(Q + size_t(head0 + g) * D_T) + lane * U4;
    #pragma unroll
    for (uint u = 0u; u < U4; ++u) {
      const uint4 qv = qp[u];
      q[g][u * 2u + 0u] = float4(as_type<half4>(qv.xy)) * qscale;
      q[g][u * 2u + 1u] = float4(as_type<half4>(qv.zw)) * qscale;
      o[g][u * 2u + 0u] = float4(0.0f);
      o[g][u * 2u + 1u] = float4(0.0f);
    }
    m[g] = -INFINITY;
    l[g] = 0.0f;
  }

  device const uint4* kp = (device const uint4*)(Kc + size_t(hk) * p.Lmax * D_T) + lane * U4;
  device const uint4* vp = (device const uint4*)(Vc + size_t(hk) * p.Lmax * D_T) + lane * U4;

  for (uint kb = s0; kb < s1; kb += UK) {
    float sc[UK][AT_G];
    #pragma unroll
    for (uint i = 0u; i < UK; ++i) {
      const uint idx_lin = min(kb + i, Lk - 1u);
      const uint idx = (p.ring_mask != 0u) ? (idx_lin & p.ring_mask) : idx_lin;
      device const uint4* kr = kp + size_t(idx) * ROW_U4;
      float4 kv[N4];
      #pragma unroll
      for (uint u = 0u; u < U4; ++u) {
        const uint4 raw = kr[u];
        kv[u * 2u + 0u] = float4(as_type<half4>(raw.xy));
        kv[u * 2u + 1u] = float4(as_type<half4>(raw.zw));
      }
      #pragma unroll
      for (uint g = 0u; g < AT_G; ++g) {
        float dsum = 0.0f;
        #pragma unroll
        for (uint n = 0u; n < N4; ++n) dsum += dot(q[g][n], kv[n]);
        sc[i][g] = (kb + i < s1) ? simd_sum(dsum) : -INFINITY;
      }
    }

    #pragma unroll
    for (uint g = 0u; g < AT_G; ++g) {
      float mx = m[g];
      #pragma unroll
      for (uint i = 0u; i < UK; ++i) mx = max(mx, sc[i][g]);
      const float base = (mx == -INFINITY) ? 0.0f : mx;
      const float alpha = exp2(m[g] - base);
      m[g] = mx;
      l[g] *= alpha;
      #pragma unroll
      for (uint n = 0u; n < N4; ++n) o[g][n] *= alpha;
      #pragma unroll
      for (uint i = 0u; i < UK; ++i) {
        const float pv = exp2(sc[i][g] - base);
        sc[i][g] = pv;
        l[g] += pv;
      }
    }

    #pragma unroll
    for (uint i = 0u; i < UK; ++i) {
      const uint idx_lin = min(kb + i, Lk - 1u);
      const uint idx = (p.ring_mask != 0u) ? (idx_lin & p.ring_mask) : idx_lin;
      device const uint4* vr = vp + size_t(idx) * ROW_U4;
      float4 vv[N4];
      #pragma unroll
      for (uint u = 0u; u < U4; ++u) {
        const uint4 raw = vr[u];
        vv[u * 2u + 0u] = float4(as_type<half4>(raw.xy));
        vv[u * 2u + 1u] = float4(as_type<half4>(raw.zw));
      }
      #pragma unroll
      for (uint g = 0u; g < AT_G; ++g) {
        const float pv = sc[i][g];
        #pragma unroll
        for (uint n = 0u; n < N4; ++n) o[g][n] = fma(pv, vv[n], o[g][n]);
      }
    }
  }

  #pragma unroll
  for (uint g = 0u; g < AT_G; ++g) {
    const uint h = head0 + g;
    const float inv_l = (l[g] > 0.0f) ? (1.0f / l[g]) : 0.0f;
    device half4* dst = (p.nsplit == 1u)
                            ? ((device half4*)(O + size_t(h) * D_T) + lane * N4)
                            : ((device half4*)(Op + (size_t(split) * p.Hq + h) * D_T) + lane * N4);
    #pragma unroll
    for (uint n = 0u; n < N4; ++n) {
      dst[n] = half4(o[g][n] * inv_l);
    }
    if (p.nsplit > 1u && lane == 0u) {
      ML[size_t(split) * p.Hq + h] = float2(m[g], l[g]);
    }
  }
}

// 2-wave (supports up to 64 splits!) uint4 half-Op merge paired with attn_dec_gen_1sg<D_T, AT_G>
template <uint D_T>
kernel void attn_merge_gen_h4(device const half* Op [[buffer(0)]],
                              device const float2* ML [[buffer(1)]],
                              device half* O [[buffer(2)]],
                              constant GenAttnDims& p [[buffer(3)]],
                              uint head [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint U4 = D_T / 256u;
  constexpr uint N4 = U4 * 2u;
  const float2 ml0 = (lane < p.nsplit) ? ML[size_t(lane) * p.Hq + head] : float2(-INFINITY, 0.0f);
  const float2 ml1 = (lane + 32u < p.nsplit) ? ML[size_t(lane + 32u) * p.Hq + head] : float2(-INFINITY, 0.0f);
  const float mx = simd_max(max(ml0.x, ml1.x));
  const bool ok0 = (ml0.x != -INFINITY);
  const bool ok1 = (ml1.x != -INFINITY);
  const float w0 = ok0 ? (exp2(ml0.x - mx) * ml0.y) : 0.0f;
  const float w1 = ok1 ? (exp2(ml1.x - mx) * ml1.y) : 0.0f;
  const float den = simd_sum(w0 + w1);
  const float inv_den = (den > 0.0f) ? (1.0f / den) : 0.0f;

  float4 num[N4];
  #pragma unroll
  for (uint n = 0u; n < N4; ++n) num[n] = float4(0.0f);

  uint mask0 = uint(simd_vote::vote_t(simd_ballot(ok0)));
  while (mask0) {
    const uint s = ctz(mask0);
    mask0 &= mask0 - 1u;
    const float ws = simd_shuffle(w0, s);
    device const uint4* op_u4 = (device const uint4*)(Op + (size_t(s) * p.Hq + head) * D_T) + lane * U4;
    #pragma unroll
    for (uint u = 0u; u < U4; ++u) {
      const uint4 raw = op_u4[u];
      num[u * 2u + 0u] = fma(ws, float4(as_type<half4>(raw.xy)), num[u * 2u + 0u]);
      num[u * 2u + 1u] = fma(ws, float4(as_type<half4>(raw.zw)), num[u * 2u + 1u]);
    }
  }

  uint mask1 = uint(simd_vote::vote_t(simd_ballot(ok1)));
  while (mask1) {
    const uint s = ctz(mask1);
    mask1 &= mask1 - 1u;
    const float ws = simd_shuffle(w1, s);
    device const uint4* op_u4 = (device const uint4*)(Op + (size_t(s + 32u) * p.Hq + head) * D_T) + lane * U4;
    #pragma unroll
    for (uint u = 0u; u < U4; ++u) {
      const uint4 raw = op_u4[u];
      num[u * 2u + 0u] = fma(ws, float4(as_type<half4>(raw.xy)), num[u * 2u + 0u]);
      num[u * 2u + 1u] = fma(ws, float4(as_type<half4>(raw.zw)), num[u * 2u + 1u]);
    }
  }

  device half4* o4 = (device half4*)(O + size_t(head) * D_T) + lane * N4;
  #pragma unroll
  for (uint n = 0u; n < N4; ++n) o4[n] = half4(num[n] * inv_den);
}

#define INST_ATTN_DEC_GEN_1SG(d, g) \
  template [[host_name("attn_dec_gen_d" #d "_g" #g)]] kernel void attn_dec_gen_1sg<d, g>( \
      device const half*, device const half*, device const half*, \
      device half*, device float2*, device half*, constant GenAttnDims&, uint2, uint, uint);

#define INST_ATTN_MERGE_GEN_H4(d) \
  template [[host_name("attn_merge_gen_h4_d" #d)]] kernel void attn_merge_gen_h4<d>( \
      device const half*, device const float2*, device half*, constant GenAttnDims&, uint, uint);

INST_ATTN_DEC_GEN_1SG(256, 1)
INST_ATTN_DEC_GEN_1SG(256, 2)
INST_ATTN_DEC_GEN_1SG(256, 4)
INST_ATTN_DEC_GEN_1SG(512, 1)
INST_ATTN_DEC_GEN_1SG(512, 2)
INST_ATTN_MERGE_GEN_H4(256)
INST_ATTN_MERGE_GEN_H4(512)

// 14d. Generalized Metal 4 NAX FlashAttention-2 Prefill & Verify for D_T in {64, 128, 256, 512},
//      arbitrary GQA, custom attn_scale, sliding_window, and causal/tree verify!
//      Grid = (ceil(M / (NSG * 16)), Hq, D_T / D_CHUNK), TG = (NSG * 32, 1, 1).
//      NSG = 4 for D_T <= 128 (coop registers); NSG = 1 for D_T >= 256 (22.5 KiB sO/sTmp SRAM, 0 spill!).
template <uint D_T>
kernel void attn_prefill_gen(device const half* Q [[buffer(0)]],
                             device const half* Kc [[buffer(1)]],
                             device const half* Vc [[buffer(2)]],
                             device const int* tr [[buffer(3)]],
                             device half* O [[buffer(4)]],
                             constant GenAttnDims& p [[buffer(5)]],
                             uint3 tg [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint SR = 16u;
  constexpr uint BK = 32u;
  constexpr uint S_STRIDE = 36u;
  constexpr uint NSG = (D_T <= 128u) ? 4u : 1u;
  constexpr uint D_CHUNK = (D_T == 512u) ? 256u : D_T;
  constexpr uint N_V64 = D_CHUNK / 64u;

  threadgroup float sS[NSG][SR * S_STRIDE];
  threadgroup float sA[NSG][SR];
  // sO & sTmp are tiny dummy arrays when D_T <= 128 (unused), and 16 KiB + 4 KiB when D_T >= 256
  threadgroup float sO[(D_T >= 256u) ? (SR * D_CHUNK) : 4u];
  threadgroup float sTmp[(D_T >= 256u) ? (SR * 64u) : 4u];

  const uint q0 = (tg.x * NSG + sg) * SR;
  const uint head = tg.y;
  const uint d_off = tg.z * D_CHUNK;
  if (q0 >= p.M || head >= p.Hq) return;

  const uint gqa = p.Hq / p.Hkv;
  const uint hk = head / gqa;
  const uint M_pad = (p.M + 63u) & ~63u;
  const bool is_tree = (p.flags & 16u) != 0u;
  const float qscale = p.attn_scale * LOG2E;

  using QT = tensor<device half, extents<int32_t, 64, SR>, tensor_inline>;
  using KT = tensor<device half, extents<int32_t, 64, BK>, tensor_inline>;
  using PT = tensor<threadgroup half, extents<int32_t, BK, SR>, tensor_inline>;
  using VT = tensor<device half, extents<int32_t, 64, BK>, tensor_inline>;
  using OT = tensor<threadgroup float, extents<int32_t, 64, SR>, tensor_inline>;

  constexpr auto dqk = matmul2d_descriptor(
      SR, BK, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto dpv_acc = matmul2d_descriptor(
      SR, 64, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto dpv_mul = matmul2d_descriptor(
      SR, 64, BK, false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<dqk, execution_simdgroup> qk;
  matmul2d<dpv_acc, execution_simdgroup> pv_acc;
  matmul2d<dpv_mul, execution_simdgroup> pv_mul;

  auto cO0 = pv_acc.template get_destination_cooperative_tensor<PT, VT, float>();
  auto cO1 = pv_acc.template get_destination_cooperative_tensor<PT, VT, float>();
  if (D_T <= 128u) {
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
      if (cO0.is_valid_element(i)) {
        cO0[i] = 0.0f;
        if (D_T == 128u) cO1[i] = 0.0f;
      }
    }
  } else {
    for (uint idx = lane; idx < SR * D_CHUNK; idx += 32u) sO[idx] = 0.0f;
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint rr = lane >> 1u;
  const uint hf = lane & 1u;
  const uint q_idx = q0 + rr;
  const bool q_valid = (q_idx < p.M);
  const uint q_safe = min(q_idx, p.M - 1u);
  const uint qpos = is_tree ? (p.pos0 + uint(tr[TR_DEPTH + q_safe])) : (p.pos0 + q_idx);
  const uint anc = is_tree ? uint(tr[TR_ANC + q_safe]) : ((2u << min(q_safe, 31u)) - 1u);
  const uint q_kmin = (p.window_size > 0u && qpos + 1u > p.window_size)
                          ? (qpos + 1u - p.window_size)
                          : 0u;

  const uint sg_qfirst = p.pos0 + q0;
  const uint sg_qlast = is_tree ? (p.pos0 + p.M - 1u) : (p.pos0 + min(q0 + SR, p.M) - 1u);
  const uint kstart_raw = (p.window_size > 0u && (is_tree ? p.pos0 : sg_qfirst) + 1u > p.window_size)
                              ? ((is_tree ? p.pos0 : sg_qfirst) + 1u - p.window_size)
                              : 0u;
  const uint kstart = (p.ring_mask != 0u) ? (kstart_raw & ~(BK - 1u)) : kstart_raw;
  const uint kend = p.pos0 + p.M;

  float m_r = -INFINITY, l_r = 0.0f;
  device const half* qb = Q + (size_t(head) * M_pad + q0) * D_T;
  device const half* kb = Kc + size_t(hk) * p.Lmax * D_T;
  device const half* vb = Vc + size_t(hk) * p.Lmax * D_T;
  threadgroup half* myP = (threadgroup half*)(sS[sg]);

  for (uint k0 = kstart; k0 <= sg_qlast; k0 += BK) {
    const uint k_phys = (p.ring_mask != 0u) ? (k0 & p.ring_mask) : k0;
    // 1. QK^T accumulated in 64-dim NAX strips across full D_T
    auto cS = qk.template get_destination_cooperative_tensor<QT, KT, float>();
    for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
      if (cS.is_valid_element(i)) cS[i] = 0.0f;
    }
    for (uint kd = 0u; kd < D_T; kd += 64u) {
      QT tQ((device half*)qb + kd, extents<int32_t, 64, SR>(), array<int32_t, 2>{1, int32_t(D_T)});
      KT tK((device half*)kb + size_t(k_phys) * D_T + kd,
            extents<int32_t, 64, BK>(), array<int32_t, 2>{1, int32_t(D_T)});
      qk.run(tQ, tK, cS);
    }
    for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
      if (cS.is_valid_element(i)) {
        const auto ix = cS.get_multidimensional_index(i);
        sS[sg][ix[1] * S_STRIDE + ix[0]] = cS[i];
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Online Softmax with causal / sliding-window / tree mask
    const bool full_block =
        !is_tree && q_valid && (k0 >= q_kmin) && (k0 + BK <= qpos + 1u) && (k0 + BK <= kend);
    threadgroup const float4* sS4 = (threadgroup const float4*)(sS[sg] + rr * S_STRIDE + hf * 16u);
    float4 sc[4];
    float mx = -INFINITY;
    if (full_block) {
      #pragma unroll
      for (uint q = 0u; q < 4u; ++q) {
        sc[q] = sS4[q] * qscale;
        mx = max(mx, max(max(sc[q].x, sc[q].y), max(sc[q].z, sc[q].w)));
      }
    } else {
      #pragma unroll
      for (uint q = 0u; q < 4u; ++q) {
        const float4 sv = sS4[q] * qscale;
        float4 v;
        for (uint bit = 0u; bit < 4u; ++bit) {
          const uint kp = k0 + hf * 16u + q * 4u + bit;
          bool ok = q_valid && (kp < kend);
          if (ok) {
            if (!is_tree) {
              ok = (kp >= q_kmin) && (kp <= qpos);
            } else if (kp < p.pos0) {
              ok = (kp >= q_kmin);
            } else {
              const uint kn = kp - p.pos0;
              const uint klpos = p.pos0 + uint(tr[TR_DEPTH + min(kn, p.M - 1u)]);
              ok = (kn < p.M) && bool((anc >> kn) & 1u) && (klpos >= q_kmin);
            }
          }
          v[bit] = ok ? sv[bit] : -INFINITY;
        }
        sc[q] = v;
        mx = max(mx, max(max(v.x, v.y), max(v.z, v.w)));
      }
    }
    mx = max(mx, simd_shuffle_xor(mx, ushort(1)));
    const float m_new = max(m_r, mx);
    const float base = (m_new == -INFINITY) ? 0.0f : m_new;
    const float alpha = exp2(m_r - base);

    simdgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup half4* sP4 = (threadgroup half4*)(myP + rr * BK + hf * 16u);
    float4 sum4 = 0.0f;
    #pragma unroll
    for (uint q = 0u; q < 4u; ++q) {
      const float4 ev = exp2(sc[q] - base);
      sum4 += ev;
      sP4[q] = half4(ev);
    }
    float sum = (sum4.x + sum4.y) + (sum4.z + sum4.w);
    sum += simd_shuffle_xor(sum, ushort(1));
    l_r = l_r * alpha + sum;
    m_r = m_new;
    if (hf == 0u) sA[sg][rr] = alpha;
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 3. PV accumulation
    PT tP(myP, extents<int32_t, BK, SR>());
    if (D_T <= 128u) {
      if (!simd_all(alpha == 1.0f)) {
        for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
          if (cO0.is_valid_element(i)) {
            const float a = sA[sg][cO0.get_multidimensional_index(i)[1]];
            cO0[i] *= a;
            if (D_T == 128u) cO1[i] *= a;
          }
        }
      }
      VT tV0((device half*)vb + size_t(k_phys) * D_T,
             extents<int32_t, 64, BK>(), array<int32_t, 2>{1, int32_t(D_T)});
      pv_acc.run(tP, tV0, cO0);
      if (D_T == 128u) {
        VT tV1((device half*)vb + size_t(k_phys) * D_T + 64u,
               extents<int32_t, 64, BK>(), array<int32_t, 2>{1, int32_t(D_T)});
        pv_acc.run(tP, tV1, cO1);
      }
    } else {
      for (uint vs = 0u; vs < N_V64; ++vs) {
        const uint col0 = vs * 64u;
        VT tV((device half*)vb + size_t(k_phys) * D_T + d_off + col0,
              extents<int32_t, 64, BK>(), array<int32_t, 2>{1, int32_t(D_T)});
        OT tTmp(sTmp, extents<int32_t, 64, SR>());
        pv_mul.run(tP, tV, tTmp);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < SR * 64u; idx += 32u) {
          const uint r_loc = idx >> 6u;
          const uint c_loc = idx & 63u;
          const uint o_idx = r_loc * D_CHUNK + col0 + c_loc;
          sO[o_idx] = fma(sO[o_idx], sA[sg][r_loc], sTmp[idx]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (hf == 0u) sA[sg][rr] = (l_r > 0.0f) ? (1.0f / l_r) : 0.0f;
  simdgroup_barrier(mem_flags::mem_threadgroup);
  const size_t QS = size_t(p.Hq) * D_T;
  if (D_T <= 128u) {
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
      if (!cO0.is_valid_element(i)) continue;
      const auto ix = cO0.get_multidimensional_index(i);
      const uint q = q0 + ix[1];
      if (q >= p.M) continue;
      const float inv_l = sA[sg][ix[1]];
      O[size_t(q) * QS + size_t(head) * D_T + ix[0]] = half(cO0[i] * inv_l);
      if (D_T == 128u) {
        O[size_t(q) * QS + size_t(head) * D_T + 64u + ix[0]] = half(cO1[i] * inv_l);
      }
    }
  } else {
    for (uint idx = lane; idx < SR * D_CHUNK; idx += 32u) {
      const uint r_loc = idx / D_CHUNK;
      const uint c_loc = idx % D_CHUNK;
      const uint q = q0 + r_loc;
      if (q < p.M) {
        O[size_t(q) * QS + size_t(head) * D_T + d_off + c_loc] = half(sO[idx] * sA[sg][r_loc]);
      }
    }
  }
}

// High-occupancy 4-SG Register-Accumulator BK=64 NAX FlashAttention-2 for Wide Heads (D=256, D=512).
// Eliminates NSG=1 (3.1% occupancy), 20 KiB sO/sTmp SRAM RMWs, and 2x redundant QK^T on D=512!
// D=256: SR=32, BK=64, NSG=4 (each SG owns 64 cols in 1 register cO, 8.2 KiB SRAM -> 3-4 TGs/core!).
// D=512: SR=16, BK=64, NSG=4 (each SG owns 128 cols in 2 register cO0/cO1, 4.1 KiB SRAM!).
template <uint D_T>
kernel void attn_prefill_gen_wide(device const half* Q [[buffer(0)]],
                                  device const half* Kc [[buffer(1)]],
                                  device const half* Vc [[buffer(2)]],
                                  device const int* tr [[buffer(3)]],
                                  device half* O [[buffer(4)]],
                                  constant GenAttnDims& p [[buffer(5)]],
                                  uint3 tg [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint SR = (D_T == 256u) ? 32u : 16u;
  constexpr uint BK = 64u;
  constexpr uint D_PER_SG = D_T / 4u;  // 64 for D=256, 128 for D=512
  constexpr uint ROWS_PER_SG = SR / 4u;  // 8 for D=256, 4 for D=512
  constexpr uint LANES_PER_ROW = 32u / ROWS_PER_SG;  // 4 for D=256, 8 for D=512
  constexpr uint K_PER_LANE = BK / LANES_PER_ROW;    // 16 for D=256, 8 for D=512
  constexpr uint VEC4 = K_PER_LANE / 4u;             // 4 for D=256, 2 for D=512

  threadgroup float sS[SR * BK];
  threadgroup float sA[SR];
  threadgroup uint sNeedsScale;

  const uint n_qtiles = (p.M + SR - 1u) / SR;
  const uint q_tile = (n_qtiles - 1u) - tg.x;
  const uint q0 = q_tile * SR;
  const uint head = tg.y;
  if (q0 >= p.M || head >= p.Hq) return;

  const uint gqa = p.Hq / p.Hkv;
  const uint hk = head / gqa;
  const uint M_pad = (p.M + 63u) & ~63u;
  const bool is_tree = (p.flags & 16u) != 0u;
  const float qscale = p.attn_scale * LOG2E;

  using QT = tensor<device half, extents<int32_t, 64, SR>, tensor_inline>;
  using KT = tensor<device half, extents<int32_t, 64, BK>, tensor_inline>;
  using PT = tensor<threadgroup half, extents<int32_t, BK, SR>, tensor_inline>;
  using VT = tensor<device half, extents<int32_t, 64, BK>, tensor_inline>;

  constexpr auto dqk = matmul2d_descriptor(
      SR, BK, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto dpv = matmul2d_descriptor(
      SR, 64, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<dqk, execution_simdgroups<4>> qk;
  matmul2d<dpv, execution_simdgroup> pv;

  auto cO0 = pv.template get_destination_cooperative_tensor<PT, VT, float>();
  auto cO1 = pv.template get_destination_cooperative_tensor<PT, VT, float>();
  for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
    if (cO0.is_valid_element(i)) {
      cO0[i] = 0.0f;
      if (D_T == 512u) cO1[i] = 0.0f;
    }
  }

  const uint r = sg * ROWS_PER_SG + (lane / LANES_PER_ROW);
  const uint seg = lane % LANES_PER_ROW;
  const uint q_idx = q0 + r;
  const bool q_valid = (q_idx < p.M);
  const uint q_safe = min(q_idx, p.M - 1u);
  const uint qpos = is_tree ? (p.pos0 + uint(tr[TR_DEPTH + q_safe])) : (p.pos0 + q_idx);
  const uint anc = is_tree ? uint(tr[TR_ANC + q_safe]) : ((2u << min(q_safe, 31u)) - 1u);
  const uint q_kmin = (p.window_size > 0u && qpos + 1u > p.window_size)
                          ? (qpos + 1u - p.window_size)
                          : 0u;

  const uint tg_qfirst = p.pos0 + q0;
  const uint tg_qlast = is_tree ? (p.pos0 + p.M - 1u) : (p.pos0 + min(q0 + SR, p.M) - 1u);
  const uint kstart_raw = (p.window_size > 0u && (is_tree ? p.pos0 : tg_qfirst) + 1u > p.window_size)
                              ? ((is_tree ? p.pos0 : tg_qfirst) + 1u - p.window_size)
                              : 0u;
  const uint kstart = (p.ring_mask != 0u) ? (kstart_raw & ~(BK - 1u)) : kstart_raw;
  const uint kend = p.pos0 + p.M;

  float m_r = -INFINITY, l_r = 0.0f;
  device const half* qb = Q + (size_t(head) * M_pad + q0) * D_T;
  device const half* kb = Kc + size_t(hk) * p.Lmax * D_T;
  device const half* vb = Vc + size_t(hk) * p.Lmax * D_T;
  threadgroup half* myP = (threadgroup half*)sS;
  const uint d_sg = sg * D_PER_SG;

  for (uint k0 = kstart; k0 <= tg_qlast; k0 += BK) {
    const uint k_phys = (p.ring_mask != 0u) ? (k0 & p.ring_mask) : k0;
    // 1. Cooperative 4-SG QK^T across full D_T (zero redundant QK work!)
    auto cS = qk.template get_destination_cooperative_tensor<QT, KT, float>();
    for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
      if (cS.is_valid_element(i)) cS[i] = 0.0f;
    }
    for (uint kd = 0u; kd < D_T; kd += 64u) {
      QT tQ((device half*)qb + kd, extents<int32_t, 64, SR>(), array<int32_t, 2>{1, int32_t(D_T)});
      KT tK((device half*)kb + size_t(k_phys) * D_T + kd,
            extents<int32_t, 64, BK>(), array<int32_t, 2>{1, int32_t(D_T)});
      qk.run(tQ, tK, cS);
    }
    for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
      if (cS.is_valid_element(i)) {
        const auto ix = cS.get_multidimensional_index(i);
        sS[ix[1] * BK + ix[0]] = cS[i];
      }
    }
    if (tid == 0u) sNeedsScale = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Parallel 4-SG Online Softmax (causal / sliding-window / tree mask)
    const bool full_block =
        !is_tree && q_valid && (k0 >= q_kmin) && (k0 + BK <= qpos + 1u) && (k0 + BK <= kend);
    threadgroup const float4* sS4 = (threadgroup const float4*)(sS + r * BK + seg * K_PER_LANE);
    float4 sc[VEC4];
    float mx = -INFINITY;
    if (full_block) {
      #pragma unroll
      for (uint q = 0u; q < VEC4; ++q) {
        sc[q] = sS4[q] * qscale;
        mx = max(mx, max(max(sc[q].x, sc[q].y), max(sc[q].z, sc[q].w)));
      }
    } else {
      #pragma unroll
      for (uint q = 0u; q < VEC4; ++q) {
        const float4 sv = sS4[q] * qscale;
        float4 v;
        for (uint bit = 0u; bit < 4u; ++bit) {
          const uint kp = k0 + seg * K_PER_LANE + q * 4u + bit;
          bool ok = q_valid && (kp < kend);
          if (ok) {
            if (!is_tree) {
              ok = (kp >= q_kmin) && (kp <= qpos);
            } else if (kp < p.pos0) {
              ok = (kp >= q_kmin);
            } else {
              const uint kn = kp - p.pos0;
              const uint klpos = p.pos0 + uint(tr[TR_DEPTH + min(kn, p.M - 1u)]);
              ok = (kn < p.M) && bool((anc >> kn) & 1u) && (klpos >= q_kmin);
            }
          }
          v[bit] = ok ? sv[bit] : -INFINITY;
        }
        sc[q] = v;
        mx = max(mx, max(max(v.x, v.y), max(v.z, v.w)));
      }
    }
    mx = max(mx, simd_shuffle_xor(mx, ushort(1)));
    mx = max(mx, simd_shuffle_xor(mx, ushort(2)));
    if (LANES_PER_ROW == 8u) mx = max(mx, simd_shuffle_xor(mx, ushort(4)));

    const float m_new = max(m_r, mx);
    const float base = (m_new == -INFINITY) ? 0.0f : m_new;
    const float alpha = exp2(m_r - base);

    // Barrier before aliasing sS -> myP (all SGs have loaded sc[] into registers)
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup half4* sP4 = (threadgroup half4*)(myP + r * BK + seg * K_PER_LANE);
    float4 sum4 = 0.0f;
    #pragma unroll
    for (uint q = 0u; q < VEC4; ++q) {
      const float4 ev = exp2(sc[q] - base);
      sum4 += ev;
      sP4[q] = half4(ev);
    }
    float sum = (sum4.x + sum4.y) + (sum4.z + sum4.w);
    sum += simd_shuffle_xor(sum, ushort(1));
    sum += simd_shuffle_xor(sum, ushort(2));
    if (LANES_PER_ROW == 8u) sum += simd_shuffle_xor(sum, ushort(4));
    l_r = l_r * alpha + sum;
    m_r = m_new;
    if (seg == 0u) {
      sA[r] = alpha;
      if (alpha != 1.0f) sNeedsScale = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Per-SG Register-Resident PV Accumulation (zero sO/sTmp SRAM!)
    if (sNeedsScale != 0u) {
      for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
          const float a = sA[cO0.get_multidimensional_index(i)[1]];
          cO0[i] *= a;
          if (D_T == 512u) cO1[i] *= a;
        }
      }
    }
    PT tP(myP, extents<int32_t, BK, SR>(), array<int32_t, 2>{1, int32_t(BK)});
    VT tV0((device half*)vb + size_t(k_phys) * D_T + d_sg,
           extents<int32_t, 64, BK>(), array<int32_t, 2>{1, int32_t(D_T)});
    pv.run(tP, tV0, cO0);
    if (D_T == 512u) {
      VT tV1((device half*)vb + size_t(k_phys) * D_T + d_sg + 64u,
             extents<int32_t, 64, BK>(), array<int32_t, 2>{1, int32_t(D_T)});
      pv.run(tP, tV1, cO1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (seg == 0u) sA[r] = (l_r > 0.0f) ? (1.0f / l_r) : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const size_t QS = size_t(p.Hq) * D_T;
  for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
    if (!cO0.is_valid_element(i)) continue;
    const auto ix = cO0.get_multidimensional_index(i);
    const uint q = q0 + ix[1];
    if (q >= p.M) continue;
    const float inv_l = sA[ix[1]];
    O[size_t(q) * QS + size_t(head) * D_T + d_sg + ix[0]] = half(cO0[i] * inv_l);
    if (D_T == 512u) {
      O[size_t(q) * QS + size_t(head) * D_T + d_sg + 64u + ix[0]] = half(cO1[i] * inv_l);
    }
  }
}

#define INST_ATTN_PREFILL_GEN(d) \
  template [[host_name("attn_prefill_gen_d" #d)]] kernel void attn_prefill_gen<d>( \
      device const half*, device const half*, device const half*, \
      device const int*, device half*, constant GenAttnDims&, uint3, uint, uint);

#define INST_ATTN_PREFILL_GEN_WIDE(d) \
  template [[host_name("attn_prefill_gen_d" #d)]] kernel void attn_prefill_gen_wide<d>( \
      device const half*, device const half*, device const half*, \
      device const int*, device half*, constant GenAttnDims&, uint3, uint, uint, uint);

INST_ATTN_PREFILL_GEN(64)
INST_ATTN_PREFILL_GEN(128)
INST_ATTN_PREFILL_GEN_WIDE(256)
INST_ATTN_PREFILL_GEN_WIDE(512)

// 14e. Generalized KIVI Q4 Kernels for D = 256 (Qwen3.5-2B) & arbitrary D M=1 write/copy
kernel void qk_norm_rope_kivi_m1_gen(device const half* qkv [[buffer(0)]],
                                     device const half* qn [[buffer(1)]],
                                     device const half* kn [[buffer(2)]],
                                     device const float* inv_freq [[buffer(3)]],
                                     device half* Q [[buffer(4)]],
                                     device half* sink_k [[buffer(5)]],
                                     device half* sink_v [[buffer(6)]],
                                     device half* res_k [[buffer(7)]],
                                     device half* res_v [[buffer(8)]],
                                     constant GenAttnDims& p [[buffer(9)]],
                                     uint head [[threadgroup_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]]) {
  const bool has_qk_norm = (p.flags & 1u) != 0u;
  const bool has_v_norm  = (p.flags & 2u) != 0u;
  const bool k_eq_v      = (p.flags & 4u) != 0u;
  const uint D = p.D;
  const uint pos = p.pos0;

  if (head >= p.Hq + p.Hkv) {
    const uint hv = head - p.Hq - p.Hkv;
    const uint v_src_head = k_eq_v ? (p.Hq + hv) : (p.Hq + p.Hkv + hv);
    device const half* vr = qkv + size_t(v_src_head) * D;
    device half* vd;
    if (pos < p.n_sinks) {
      vd = sink_v + (size_t(hv) * p.S_cap + pos) * D;
    } else {
      const uint rslot = (pos - p.n_sinks) % p.R_cap;
      vd = res_v + (size_t(hv) * p.R_cap + rslot) * D;
    }
    if (has_v_norm) {
      float ss = 0.0f;
      for (uint d = lane; d < D; d += 32u) {
        const float v = float(vr[d]);
        ss = fma(v, v, ss);
      }
      const float inv = rsqrt(simd_sum(ss) / float(D) + p.eps);
      for (uint d = lane; d < D; d += 32u) vd[d] = half(float(vr[d]) * inv);
    } else {
      for (uint d = lane; d < D; d += 32u) vd[d] = vr[d];
    }
    return;
  }

  const bool is_q = head < p.Hq;
  device const half* hr = qkv + size_t(head) * D;
  device const half* nw = is_q ? qn : kn;
  float inv = 1.0f;
  if (has_qk_norm) {
    float ss = 0.0f;
    for (uint d = lane; d < D; d += 32u) {
      const float v = float(hr[d]);
      ss = fma(v, v, ss);
    }
    inv = rsqrt(simd_sum(ss) / float(D) + p.eps);
  }

  device half* dst;
  if (is_q) {
    dst = Q + size_t(head) * D;
  } else {
    const uint hk = head - p.Hq;
    if (pos < p.n_sinks) {
      dst = sink_k + (size_t(hk) * p.S_cap + pos) * D;
    } else {
      const uint rslot = (pos - p.n_sinks) % p.R_cap;
      dst = res_k + (size_t(hk) * p.R_cap + rslot) * D;
    }
  }

  const uint half_rot = p.rotary_dim >> 1u;
  const float fpos = float(pos);
  for (uint i = lane; i < half_rot; i += 32u) {
    const uint j = i + half_rot;
    float x0 = float(hr[i]);
    float x1 = float(hr[j]);
    if (has_qk_norm) {
      x0 *= inv * float(nw[i]);
      x1 *= inv * float(nw[j]);
    }
    const float ang = fpos * inv_freq[i];
    float c;
    const float s = sincos(ang, c);
    dst[i] = half(x0 * c - x1 * s);
    dst[j] = half(x1 * c + x0 * s);
  }
  for (uint d = p.rotary_dim + lane; d < D; d += 32u) {
    float v = float(hr[d]);
    if (has_qk_norm) v *= inv * float(nw[d]);
    dst[d] = half(v);
  }
}

kernel void kivi_copy_chunk_to_fp16_gen(device const half* chunk_k [[buffer(0)]],
                                        device const half* chunk_v [[buffer(1)]],
                                        device half* sink_k [[buffer(2)]],
                                        device half* sink_v [[buffer(3)]],
                                        device half* res_k [[buffer(4)]],
                                        device half* res_v [[buffer(5)]],
                                        constant GenAttnDims& p [[buffer(6)]],
                                        uint2 tg [[threadgroup_position_in_grid]],
                                        uint lane [[thread_index_in_simdgroup]]) {
  const uint pos = p.extra0 + tg.x;
  const uint hk = tg.y;
  const uint cslot = pos - p.pos0;
  const uint D = p.D;
  const uint D4 = D >> 2u;
  device const half4* ck4 = (device const half4*)(chunk_k + (size_t(hk) * p.M_pad + cslot) * D);
  device const half4* cv4 = (device const half4*)(chunk_v + (size_t(hk) * p.M_pad + cslot) * D);
  device half4* dk4;
  device half4* dv4;
  if (pos < p.n_sinks) {
    dk4 = (device half4*)(sink_k + (size_t(hk) * p.S_cap + pos) * D);
    dv4 = (device half4*)(sink_v + (size_t(hk) * p.S_cap + pos) * D);
  } else {
    const uint rslot = (pos - p.n_sinks) % p.R_cap;
    dk4 = (device half4*)(res_k + (size_t(hk) * p.R_cap + rslot) * D);
    dv4 = (device half4*)(res_v + (size_t(hk) * p.R_cap + rslot) * D);
  }
  for (uint d4 = lane; d4 < D4; d4 += 32u) {
    dk4[d4] = ck4[d4];
    dv4[d4] = cv4[d4];
  }
}

kernel void kivi_q4_quantize_block_k_d256(device const half* res_k [[buffer(0)]],
                                          device const half* chunk_k [[buffer(1)]],
                                          device uint* kivi_kw [[buffer(2)]],
                                          device half2* kivi_ksb [[buffer(3)]],
                                          constant GenAttnDims& p [[buffer(4)]],
                                          uint2 tg [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint D = 256u;
  constexpr uint STRIDE = 132u;
  threadgroup half sK[64u * STRIDE];

  const uint blk = p.n_blocks + tg.x;
  const uint hk = tg.y;
  const uint blk_pos0 = p.n_sinks + blk * 64u;

  for (uint pass = 0u; pass < 2u; ++pass) {
    const uint d_base = pass * 128u;
    for (uint idx = tid; idx < 64u * 32u; idx += 256u) {
      const uint t_loc = idx >> 5u;
      const uint d4 = idx & 31u;
      const uint pos = blk_pos0 + t_loc;
      half4 v;
      if (pos < p.pos0) {
        const uint rslot = (pos - p.n_sinks) % p.R_cap;
        v = ((device const half4*)(res_k + (size_t(hk) * p.R_cap + rslot) * D + d_base))[d4];
      } else {
        const uint cslot = pos - p.pos0;
        v = ((device const half4*)(chunk_k + (size_t(hk) * p.M_pad + cslot) * D + d_base))[d4];
      }
      const uint sbase = t_loc * STRIDE + d4 * 4u;
      sK[sbase + 0u] = v.x;
      sK[sbase + 1u] = v.y;
      sK[sbase + 2u] = v.z;
      sK[sbase + 3u] = v.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint d_loc = tid >> 1u;
    const uint half_id = tid & 1u;
    const uint t0 = half_id * 32u;
    float vals[32];
    float mn = INFINITY, mx = -INFINITY;
    for (uint i = 0u; i < 32u; ++i) {
      const float fv = float(sK[(t0 + i) * STRIDE + d_loc]);
      vals[i] = fv;
      mn = min(mn, fv);
      mx = max(mx, fv);
    }
    mn = min(mn, simd_shuffle_xor(mn, ushort(1)));
    mx = max(mx, simd_shuffle_xor(mx, ushort(1)));

    const half s_h = half((mx - mn) * (1.0f / 15.0f));
    const half b_h = half(mn);
    const float sf = float(s_h), bf = float(b_h);
    const float inv_s = (sf > 0.0f) ? (1.0f / sf) : 0.0f;

    const size_t chan_idx = (size_t(hk) * p.M_cap + blk) * D + d_base + d_loc;
    device uint* dst_w = kivi_kw + chan_idx * 8u + half_id * 4u;
    for (uint w = 0u; w < 4u; ++w) {
      uint packed = 0u;
      for (uint j = 0u; j < 8u; ++j) {
        const float qf = clamp(rint((vals[w * 8u + j] - bf) * inv_s), 0.0f, 15.0f);
        packed |= (uint(qf) & 0xFu) << (j * 4u);
      }
      dst_w[w] = packed;
    }
    if (half_id == 0u) kivi_ksb[chan_idx] = half2(s_h, b_h);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void kivi_q4_quantize_block_v_d256(device const half* res_v [[buffer(0)]],
                                          device const half* chunk_v [[buffer(1)]],
                                          device uint* kivi_vw [[buffer(2)]],
                                          device half2* kivi_vsb [[buffer(3)]],
                                          constant GenAttnDims& p [[buffer(4)]],
                                          uint2 tg [[threadgroup_position_in_grid]],
                                          uint sg [[simdgroup_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint D = 256u;
  const uint blk = p.n_blocks + tg.x;
  const uint hk = tg.y;
  const uint blk_pos0 = p.n_sinks + blk * 64u;
  const uint grp_in_sg = lane >> 3u;  // 0..3
  const uint lk = lane & 7u;          // 0..7

  // 64 tokens * 4 groups = 256 groups; 8 SGs * 4 groups = 32/iter -> 8 iters
  for (uint iter = 0u; iter < 8u; ++iter) {
    const uint g_flat = iter * 32u + sg * 4u + grp_in_sg;
    const uint t_loc = g_flat >> 2u;
    const uint gv = g_flat & 3u;
    const uint pos = blk_pos0 + t_loc;
    const uint d_base = gv * 64u + lk * 8u;

    device const half* src;
    if (pos < p.pos0) {
      const uint rslot = (pos - p.n_sinks) % p.R_cap;
      src = res_v + (size_t(hk) * p.R_cap + rslot) * D + d_base;
    } else {
      const uint cslot = pos - p.pos0;
      src = chunk_v + (size_t(hk) * p.M_pad + cslot) * D + d_base;
    }
    const float4 v0 = float4(*(device const half4*)(src));
    const float4 v1 = float4(*(device const half4*)(src + 4u));
    float mn = min(min(min(v0.x, v0.y), min(v0.z, v0.w)), min(min(v1.x, v1.y), min(v1.z, v1.w)));
    float mx = max(max(max(v0.x, v0.y), max(v0.z, v0.w)), max(max(v1.x, v1.y), max(v1.z, v1.w)));
    mn = min(mn, simd_shuffle_xor(mn, ushort(1))); mx = max(mx, simd_shuffle_xor(mx, ushort(1)));
    mn = min(mn, simd_shuffle_xor(mn, ushort(2))); mx = max(mx, simd_shuffle_xor(mx, ushort(2)));
    mn = min(mn, simd_shuffle_xor(mn, ushort(4))); mx = max(mx, simd_shuffle_xor(mx, ushort(4)));

    const half s_h = half((mx - mn) * (1.0f / 15.0f));
    const half b_h = half(mn);
    const float sf = float(s_h), bf = float(b_h);
    const float inv_s = (sf > 0.0f) ? (1.0f / sf) : 0.0f;

    float vals[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    uint packed = 0u;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
      const float qf = clamp(rint((vals[j] - bf) * inv_s), 0.0f, 15.0f);
      packed |= (uint(qf) & 0xFu) << (j * 4u);
    }
    const size_t tok_abs = size_t(hk) * p.T_cap + size_t(blk) * 64u + t_loc;
    kivi_vw[tok_abs * 32u + gv * 8u + lk] = packed;
    if (lk == 0u) kivi_vsb[tok_abs * 4u + gv] = half2(s_h, b_h);
  }
}

// KIVI Q4 Decode Attention for head_dim == 256 (Grid = (num_total_splits, Hq, 1), TG = (128, 1, 1))
kernel void attn_dec_kivi_q4_d256(device const half* Q [[buffer(0)]],
                                  device const uint* kivi_kw [[buffer(1)]],
                                  device const half2* kivi_ksb [[buffer(2)]],
                                  device const uint* kivi_vw [[buffer(3)]],
                                  device const half2* kivi_vsb [[buffer(4)]],
                                  device const half* sink_k [[buffer(5)]],
                                  device const half* sink_v [[buffer(6)]],
                                  device const half* res_k [[buffer(7)]],
                                  device const half* res_v [[buffer(8)]],
                                  device float* Op [[buffer(9)]],
                                  device float2* ML [[buffer(10)]],
                                  device half* O [[buffer(11)]],
                                  constant GenAttnDims& p [[buffer(12)]],
                                  uint2 tg [[threadgroup_position_in_grid]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint D = 256u;
  constexpr uint S_KIVI = 4u;
  constexpr uint PACK = 8u;
  constexpr uint W_K = 8u;
  constexpr uint W_V = 32u;
  constexpr uint G_K = 64u;

  const uint split_id = tg.x;
  const uint head = tg.y;
  const uint gqa = p.Hq / p.Hkv;
  const uint hk = head / gqa;
  const uint Lk = p.pos0 + 1u;
  const uint k_start = (p.window_size > 0u && Lk > p.window_size) ? (Lk - p.window_size) : 0u;
  const float qscale = p.attn_scale * LOG2E;

  threadgroup float sh_q[D];
  threadgroup float sh_p[S_KIVI][G_K];
  threadgroup float tm[S_KIVI];
  threadgroup float tl[S_KIVI];
  threadgroup float to[S_KIVI][D];

  for (uint d = tid; d < D; d += 128u) {
    sh_q[d] = float(Q[size_t(head) * D + d]) * qscale;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float2 o_reg[4] = {float2(0.0f), float2(0.0f), float2(0.0f), float2(0.0f)};
  float m_reg = -INFINITY;
  float l_reg = 0.0f;

  const uint lane_c = lane >> 3u;  // 0..3
  const uint lane_w = lane & 7u;   // 0..7
  const uint v_w = lane;           // 0..31 (all 32 words = 256 dims in 1 pass!)
  const uint v_gv = lane >> 3u;    // 0..3

  if (split_id < p.num_q_splits) {
    const uint total_q_sgs = p.num_q_splits * S_KIVI;
    const uint my_q_sg = split_id * S_KIVI + sg;
    const uint m_start = (my_q_sg * p.n_blocks) / total_q_sgs;
    const uint m_end = ((my_q_sg + 1u) * p.n_blocks) / total_q_sgs;

    for (uint m = m_start; m < m_end; ++m) {
      const uint blk_pos0 = p.n_sinks + m * G_K;
      if (blk_pos0 + G_K <= k_start) continue;

      const size_t blk_k_idx = (size_t(hk) * p.M_cap + m) * D;
      const size_t kw_blk_base = blk_k_idx * W_K;

      float2 acc[4] = {float2(0.0f), float2(0.0f), float2(0.0f), float2(0.0f)};
      float bias = 0.0f;
      for (uint d0 = 0u; d0 < D; d0 += 4u) {
        const uint d = d0 + lane_c;
        const uint w = kivi_kw[kw_blk_base + size_t(d) * W_K + lane_w];
        const uint w8 = w >> 8u;
        const half2 sb = kivi_ksb[blk_k_idx + d];
        const float s_k = float(sb.x), b_k = float(sb.y);
        const float2 k04 = float2(as_type<half2>((w  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h));
        const float2 k15 = float2(as_type<half2>((w  & 0x00F000F0u) | 0x54005400u) - half2(64.0h));
        const float2 k26 = float2(as_type<half2>((w8 & 0x000F000Fu) | 0x64006400u) - half2(1024.0h));
        const float2 k37 = float2(as_type<half2>((w8 & 0x00F000F0u) | 0x54005400u) - half2(64.0h));
        const float qv = sh_q[d];
        const float2 qs = float2(qv * s_k);
        bias = fma(qv, b_k, bias);
        acc[0] = fma(qs, k04, acc[0]);
        acc[1] = fma(qs, k15, acc[1]);
        acc[2] = fma(qs, k26, acc[2]);
        acc[3] = fma(qs, k37, acc[3]);
      }

      const bool full_interior = (blk_pos0 >= k_start);
      bias += simd_shuffle_xor(bias, ushort(16));
      bias += simd_shuffle_xor(bias, ushort(8));
      float lmax = -INFINITY;
      #pragma unroll
      for (uint k = 0u; k < 4u; ++k) {
        float2 sc = acc[k];
        sc += simd_shuffle_xor(sc, ushort(16));
        sc += simd_shuffle_xor(sc, ushort(8));
        sc += float2(bias);
        if (!full_interior) {
          const uint kp0 = blk_pos0 + lane_w * PACK + k;
          if (kp0 < k_start) sc.x = -INFINITY;
          if (kp0 + 4u < k_start) sc.y = -INFINITY;
        }
        acc[k] = sc;
        lmax = max(lmax, max(sc.x, sc.y));
      }
      const float blk_max = simd_max(lmax);
      if (blk_max == -INFINITY) {
        if (lane_c == 0u) {
          for (uint j = 0u; j < PACK; ++j) sh_p[sg][lane_w * PACK + j] = 0.0f;
        }
      } else {
        const float m_prev = m_reg;
        const float m_new = max(m_prev, blk_max);
        const float alpha = (m_prev == -INFINITY) ? 0.0f : exp2(m_prev - m_new);
        float2 p_sum2 = float2(0.0f);
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
          const float2 sc = acc[k];
          const float p0 = (sc.x == -INFINITY) ? 0.0f : exp2(sc.x - m_new);
          const float p1 = (sc.y == -INFINITY) ? 0.0f : exp2(sc.y - m_new);
          if (lane_c == 0u) {
            sh_p[sg][lane_w * PACK + k] = p0;
            sh_p[sg][lane_w * PACK + k + 4u] = p1;
          }
          p_sum2 += float2(p0, p1);
        }
        const float tot_p = simd_sum((lane_c == 0u) ? (p_sum2.x + p_sum2.y) : 0.0f);
        l_reg = l_reg * alpha + tot_p;
        m_reg = m_new;
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) o_reg[k] *= alpha;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

      const size_t v_head_tok = size_t(hk) * p.T_cap + size_t(m) * G_K;
      for (uint t_loc = 0u; t_loc < G_K; ++t_loc) {
        const float2 pt = float2(sh_p[sg][t_loc]);
        const size_t tok_abs = v_head_tok + t_loc;
        const uint w = kivi_vw[tok_abs * W_V + v_w];
        const uint w8 = w >> 8u;
        const half2 sb = kivi_vsb[tok_abs * 4u + v_gv];
        const float2 sv = float2(sb.x), bv = float2(sb.y);
        o_reg[0] = fma(pt, fma(float2(as_type<half2>((w  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h)), sv, bv), o_reg[0]);
        o_reg[1] = fma(pt, fma(float2(as_type<half2>((w  & 0x00F000F0u) | 0x54005400u) - half2(64.0h)),   sv, bv), o_reg[1]);
        o_reg[2] = fma(pt, fma(float2(as_type<half2>((w8 & 0x000F000Fu) | 0x64006400u) - half2(1024.0h)), sv, bv), o_reg[2]);
        o_reg[3] = fma(pt, fma(float2(as_type<half2>((w8 & 0x00F000F0u) | 0x54005400u) - half2(64.0h)),   sv, bv), o_reg[3]);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  } else {
    const uint num_fp_sgs = (p.num_total_splits - p.num_q_splits) * S_KIVI;
    const uint my_fp_sg = (split_id - p.num_q_splits) * S_KIVI + sg;
    const uint fp_total = p.n_sinks_cur + p.res_len;
    const uint fp_start = (my_fp_sg * fp_total) / num_fp_sgs;
    const uint fp_end = ((my_fp_sg + 1u) * fp_total) / num_fp_sgs;

    const size_t sink_base = size_t(hk) * p.S_cap;
    const size_t res_base = size_t(hk) * p.R_cap;
    for (uint c0 = fp_start; c0 < fp_end; c0 += 32u) {
      const uint tc = min(32u, fp_end - c0);
      for (uint ti = 0u; ti < tc; ++ti) {
        const uint idx = c0 + ti;
        device const half4* kr4;
        if (idx < p.n_sinks_cur) {
          kr4 = (device const half4*)(sink_k + (sink_base + idx) * D);
        } else {
          const uint pos = p.bulk_end + (idx - p.n_sinks_cur);
          const uint rslot = (pos - p.n_sinks) % p.R_cap;
          kr4 = (device const half4*)(res_k + (res_base + rslot) * D);
        }
        float dsum = 0.0f;
        for (uint p2 = 0u; p2 < 2u; ++p2) {
          const uint d4 = p2 * 32u + lane;
          const uint d0 = d4 * 4u;
          const float4 qv = float4(sh_q[d0], sh_q[d0 + 1u], sh_q[d0 + 2u], sh_q[d0 + 3u]);
          dsum += dot(qv, float4(kr4[d4]));
        }
        const float sc = simd_sum(dsum);
        if (lane == 0u) sh_p[sg][ti] = sc;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

      const uint lane_idx = c0 + lane;
      const uint lane_pos = (lane_idx < p.n_sinks_cur)
                                ? lane_idx
                                : (p.bulk_end + (lane_idx - p.n_sinks_cur));
      const bool lane_ok = (lane < tc) && (lane_pos >= k_start);
      const float sv = lane_ok ? sh_p[sg][lane] : -INFINITY;
      const float blk_max = simd_max(sv);
      if (blk_max == -INFINITY) {
        sh_p[sg][lane] = 0.0f;
      } else {
        const float m_prev = m_reg;
        const float m_new = max(m_prev, blk_max);
        const float alpha = (m_prev == -INFINITY) ? 0.0f : exp2(m_prev - m_new);
        const float pv = (sv == -INFINITY) ? 0.0f : exp2(sv - m_new);
        sh_p[sg][lane] = pv;
        l_reg = l_reg * alpha + simd_sum(pv);
        m_reg = m_new;
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) o_reg[k] *= alpha;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

      for (uint dt = 0u; dt < tc; ++dt) {
        const float2 pt = float2(sh_p[sg][dt]);
        const uint idx = c0 + dt;
        device const half* vr;
        if (idx < p.n_sinks_cur) {
          vr = sink_v + (sink_base + idx) * D + v_w * PACK;
        } else {
          const uint pos = p.bulk_end + (idx - p.n_sinks_cur);
          const uint rslot = (pos - p.n_sinks) % p.R_cap;
          vr = res_v + (res_base + rslot) * D + v_w * PACK;
        }
        const float4 v0 = float4(*(device const half4*)(vr));
        const float4 v1 = float4(*(device const half4*)(vr + 4u));
        o_reg[0] = fma(pt, float2(v0.x, v1.x), o_reg[0]);
        o_reg[1] = fma(pt, float2(v0.y, v1.y), o_reg[1]);
        o_reg[2] = fma(pt, float2(v0.z, v1.z), o_reg[2]);
        o_reg[3] = fma(pt, float2(v0.w, v1.w), o_reg[3]);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (v_w == 0u) {
    tm[sg] = m_reg;
    tl[sg] = l_reg;
  }
  #pragma unroll
  for (uint k = 0u; k < 4u; ++k) {
    to[sg][v_w * PACK + k] = o_reg[k].x;
    to[sg][v_w * PACK + k + 4u] = o_reg[k].y;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint d = tid; d < D; d += 128u) {
    float mm = -INFINITY;
    for (uint g = 0u; g < S_KIVI; ++g) mm = max(mm, tm[g]);
    const float base = (mm == -INFINITY) ? 0.0f : mm;
    float den = 0.0f, num = 0.0f;
    for (uint g = 0u; g < S_KIVI; ++g) {
      const float wg = (tm[g] == -INFINITY) ? 0.0f : exp2(tm[g] - base);
      den += wg * tl[g];
      num += wg * to[g][d];
    }
    if (p.num_total_splits == 1u) {
      O[size_t(head) * D + d] = half((den > 0.0f) ? (num / den) : 0.0f);
    } else {
      Op[(size_t(split_id) * p.Hq + head) * D + d] = num;
      if (d == 0u) ML[size_t(split_id) * p.Hq + head] = float2(mm, den);
    }
  }
}

// KIVI Q4 Prefill & Verify for head_dim == 256 (Grid = (ceil(M / 16), Hq, 1), TG = (128, 1, 1))
kernel void attn_prefill_kivi_q4_d256(device const half* Q [[buffer(0)]],
                                      device const uint* kivi_kw [[buffer(1)]],
                                      device const half2* kivi_ksb [[buffer(2)]],
                                      device const uint* kivi_vw [[buffer(3)]],
                                      device const half2* kivi_vsb [[buffer(4)]],
                                      device const half* sink_k [[buffer(5)]],
                                      device const half* sink_v [[buffer(6)]],
                                      device const half* res_k [[buffer(7)]],
                                      device const half* res_v [[buffer(8)]],
                                      device const half* chunk_k [[buffer(9)]],
                                      device const half* chunk_v [[buffer(10)]],
                                      device const int* tr [[buffer(11)]],
                                      device half* O [[buffer(12)]],
                                      constant GenAttnDims& p [[buffer(13)]],
                                      uint2 tg [[threadgroup_position_in_grid]],
                                      uint sg [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint D = 256u;
  constexpr uint SR = 16u;
  constexpr uint BK = 16u;
  constexpr uint S_STRIDE = 20u;
  threadgroup half sKV[BK * D];      // 8 KiB
  threadgroup float sO[SR * D];      // 16 KiB
  threadgroup float sTmp[SR * 64u];  // 4 KiB
  threadgroup float sS[SR * S_STRIDE]; // 1.28 KiB
  threadgroup float sA[SR];

  const uint q0 = tg.x * SR;
  const uint head = tg.y;
  if (q0 >= p.M || head >= p.Hq) return;

  const uint gqa = p.Hq / p.Hkv;
  const uint hk = head / gqa;
  const bool is_tree = (p.flags & 16u) != 0u;
  const float qscale = p.attn_scale * LOG2E;

  for (uint idx = tid; idx < SR * D; idx += 128u) sO[idx] = 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  using QT = tensor<device half, extents<int32_t, 64, SR>, tensor_inline>;
  using KTG = tensor<threadgroup half, extents<int32_t, 64, BK>, tensor_inline>;
  using KDEV = tensor<device half, extents<int32_t, 64, BK>, tensor_inline>;
  using PT = tensor<threadgroup half, extents<int32_t, BK, SR>, tensor_inline>;
  using VTG = tensor<threadgroup half, extents<int32_t, 64, BK>, tensor_inline>;
  using VDEV = tensor<device half, extents<int32_t, 64, BK>, tensor_inline>;
  using OT = tensor<threadgroup float, extents<int32_t, 64, SR>, tensor_inline>;

  constexpr auto dqk = matmul2d_descriptor(
      SR, BK, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto dpv = matmul2d_descriptor(
      SR, 64, BK, false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<dqk, execution_simdgroup> qk;
  matmul2d<dpv, execution_simdgroup> pv;

  const uint rr = lane >> 1u;
  const uint hf = lane & 1u;
  const uint q_idx = q0 + rr;
  const bool q_valid = (q_idx < p.M);
  const uint q_safe = min(q_idx, p.M - 1u);
  const uint qpos = is_tree ? (p.pos0 + uint(tr[TR_DEPTH + q_safe])) : (p.pos0 + q_idx);
  const uint anc = is_tree ? uint(tr[TR_ANC + q_safe]) : ((2u << min(q_safe, 31u)) - 1u);
  const uint q_kmin = (p.window_size > 0u && qpos + 1u > p.window_size)
                          ? (qpos + 1u - p.window_size)
                          : 0u;
  const uint tg_qfirst = p.pos0 + q0;
  const uint tg_qlast = is_tree ? (p.pos0 + p.M - 1u) : (p.pos0 + min(q0 + SR, p.M) - 1u);
  const uint kstart_tg = (p.window_size > 0u && (is_tree ? p.pos0 : tg_qfirst) + 1u > p.window_size)
                             ? ((is_tree ? p.pos0 : tg_qfirst) + 1u - p.window_size)
                             : 0u;
  const uint kend = p.pos0 + p.M;

  float m_r = -INFINITY, l_r = 0.0f;
  device const half* qb = Q + (size_t(head) * p.M_pad + q0) * D;
  threadgroup half* myP = (threadgroup half*)sS;

#define SG_KIVI_D256_QK_SOFTMAX(TILE_LEN, BASE_KPOS, IS_FP_LIST, F0_VAL) \
  do { \
    if (sg == 0u) { \
      auto cS = qk.template get_destination_cooperative_tensor<QT, KTG, float>(); \
      for (uint16_t ci = 0; ci < cS.get_capacity(); ++ci) { \
        if (cS.is_valid_element(ci)) cS[ci] = 0.0f; \
      } \
      for (uint kd = 0u; kd < D; kd += 64u) { \
        QT tQ((device half*)qb + kd, extents<int32_t, 64, SR>(), array<int32_t, 2>{1, int32_t(D)}); \
        KTG tK(sKV + kd, extents<int32_t, 64, BK>(), array<int32_t, 2>{1, int32_t(D)}); \
        qk.run(tQ, tK, cS); \
      } \
      for (uint16_t ci = 0; ci < cS.get_capacity(); ++ci) { \
        if (cS.is_valid_element(ci)) { \
          const auto ix = cS.get_multidimensional_index(ci); \
          sS[ix[1] * S_STRIDE + ix[0]] = cS[ci]; \
        } \
      } \
      simdgroup_barrier(mem_flags::mem_threadgroup); \
      threadgroup const float4* sS4 = (threadgroup const float4*)(sS + rr * S_STRIDE + hf * 8u); \
      float4 sc4[2]; \
      float mx = -INFINITY; \
      for (uint qi = 0u; qi < 2u; ++qi) { \
        const float4 sv = sS4[qi] * qscale; \
        float4 v; \
        for (uint bit = 0u; bit < 4u; ++bit) { \
          const uint kk = hf * 8u + qi * 4u + bit; \
          bool ok = q_valid && (kk < (TILE_LEN)); \
          if (ok) { \
            uint kp; \
            if (IS_FP_LIST) { \
              const uint fi = (F0_VAL) + kk; \
              kp = (fi < p.n_sinks_cur) ? fi : (p.bulk_end + (fi - p.n_sinks_cur)); \
            } else { \
              kp = (BASE_KPOS) + kk; \
            } \
            if (kp >= kend) { \
              ok = false; \
            } else if (kp < p.pos0) { \
              ok = (kp >= q_kmin); \
            } else if (!is_tree) { \
              ok = (kp >= q_kmin) && (kp <= qpos); \
            } else { \
              const uint kn = kp - p.pos0; \
              const uint klpos = p.pos0 + uint(tr[TR_DEPTH + min(kn, p.M - 1u)]); \
              ok = (kn < p.M) && bool((anc >> kn) & 1u) && (klpos >= q_kmin); \
            } \
          } \
          v[bit] = ok ? sv[bit] : -INFINITY; \
        } \
        sc4[qi] = v; \
        mx = max(mx, max(max(v.x, v.y), max(v.z, v.w))); \
      } \
      mx = max(mx, simd_shuffle_xor(mx, ushort(1))); \
      const float m_new = max(m_r, mx); \
      const float base = (m_new == -INFINITY) ? 0.0f : m_new; \
      const float alpha = exp2(m_r - base); \
      simdgroup_barrier(mem_flags::mem_threadgroup); \
      threadgroup half4* sP4 = (threadgroup half4*)(myP + rr * BK + hf * 8u); \
      float4 sum4 = 0.0f; \
      for (uint qi = 0u; qi < 2u; ++qi) { \
        const float4 ev = exp2(sc4[qi] - base); \
        sum4 += ev; \
        sP4[qi] = half4(ev); \
      } \
      float sum = (sum4.x + sum4.y) + (sum4.z + sum4.w); \
      sum += simd_shuffle_xor(sum, ushort(1)); \
      l_r = l_r * alpha + sum; \
      m_r = m_new; \
      if (hf == 0u) sA[rr] = alpha; \
    } \
  } while (0)

  // Phase 1: Quantized KIVI Q4 blocks (64 toks = four 16-tok tiles)
  for (uint b = 0u; b < p.n_blocks; ++b) {
    for (uint qtr = 0u; qtr < 4u; ++qtr) {
      const uint t_base = qtr * 16u;
      const uint k0 = p.n_sinks + b * 64u + t_base;
      if (k0 > tg_qlast || (k0 + 16u <= kstart_tg)) continue;

      // Dequantize 16 K vectors (256 channels, 2 channels per thread across 128 threads)
      for (uint cpass = 0u; cpass < 2u; ++cpass) {
        const uint d = cpass * 128u + tid;
        const size_t chan_idx = (size_t(hk) * p.M_cap + b) * D + d;
        const half2 sb = kivi_ksb[chan_idx];
        const float sc = float(sb.x), bi = float(sb.y);
        device const uint* kw_p = kivi_kw + chan_idx * 8u + qtr * 2u;
        for (uint w = 0u; w < 2u; ++w) {
          const uint pw = kw_p[w];
          #pragma unroll
          for (uint j = 0u; j < 8u; ++j) {
            sKV[(w * 8u + j) * D + d] = half(fma(float((pw >> (j * 4u)) & 0xFu), sc, bi));
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      SG_KIVI_D256_QK_SOFTMAX(16u, k0, false, 0u);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      // Dequantize 16 V vectors (8 threads/token, 32 dims/thread = 4 words)
      {
        const uint t_loc = tid >> 3u;   // 0..15
        const uint ch = tid & 7u;       // 0..7 (32 dims)
        const uint gv = ch >> 1u;       // 0..3
        const size_t tok_abs = size_t(hk) * p.T_cap + size_t(b) * 64u + t_base + t_loc;
        const half2 sb = kivi_vsb[tok_abs * 4u + gv];
        const float sc = float(sb.x), bi = float(sb.y);
        device const uint* vw_p = kivi_vw + tok_abs * 32u + ch * 4u;
        threadgroup half* dst = sKV + t_loc * D + ch * 32u;
        for (uint w = 0u; w < 4u; ++w) {
          const uint pw = vw_p[w];
          #pragma unroll
          for (uint j = 0u; j < 8u; ++j) {
            dst[w * 8u + j] = half(fma(float((pw >> (j * 4u)) & 0xFu), sc, bi));
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (sg == 0u) {
        PT tP(myP, extents<int32_t, BK, SR>());
        for (uint vs = 0u; vs < 4u; ++vs) {
          const uint col0 = vs * 64u;
          VTG tV(sKV + col0, extents<int32_t, 64, BK>(), array<int32_t, 2>{1, int32_t(D)});
          OT tTmp(sTmp, extents<int32_t, 64, SR>());
          pv.run(tP, tV, tTmp);
          simdgroup_barrier(mem_flags::mem_threadgroup);
          for (uint idx = lane; idx < SR * 64u; idx += 32u) {
            const uint r_loc = idx >> 6u, c_loc = idx & 63u;
            const uint o_idx = r_loc * D + col0 + c_loc;
            sO[o_idx] = fma(sO[o_idx], sA[r_loc], sTmp[idx]);
          }
          simdgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  // Phase 2: FP16 sinks + circular residual in 16-token tiles
  const uint fp_total = p.n_sinks_cur + p.res_len;
  const size_t sink_base = size_t(hk) * p.S_cap;
  const size_t res_base = size_t(hk) * p.R_cap;
  for (uint f0 = 0u; f0 < fp_total; f0 += BK) {
    const uint tc = min(BK, fp_total - f0);
    for (uint idx = tid; idx < BK * 64u; idx += 128u) {
      const uint t_loc = idx >> 6u;
      const uint d4 = idx & 63u;
      half4 v = half4(0.0h);
      if (t_loc < tc) {
        const uint fi = f0 + t_loc;
        if (fi < p.n_sinks_cur) {
          v = ((device const half4*)(sink_k + (sink_base + fi) * D))[d4];
        } else {
          const uint pos = p.bulk_end + (fi - p.n_sinks_cur);
          const uint rslot = (pos - p.n_sinks) % p.R_cap;
          v = ((device const half4*)(res_k + (res_base + rslot) * D))[d4];
        }
      }
      ((threadgroup half4*)(sKV + t_loc * D))[d4] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    SG_KIVI_D256_QK_SOFTMAX(tc, 0u, true, f0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BK * 64u; idx += 128u) {
      const uint t_loc = idx >> 6u;
      const uint d4 = idx & 63u;
      half4 v = half4(0.0h);
      if (t_loc < tc) {
        const uint fi = f0 + t_loc;
        if (fi < p.n_sinks_cur) {
          v = ((device const half4*)(sink_v + (sink_base + fi) * D))[d4];
        } else {
          const uint pos = p.bulk_end + (fi - p.n_sinks_cur);
          const uint rslot = (pos - p.n_sinks) % p.R_cap;
          v = ((device const half4*)(res_v + (res_base + rslot) * D))[d4];
        }
      }
      ((threadgroup half4*)(sKV + t_loc * D))[d4] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
      PT tP(myP, extents<int32_t, BK, SR>());
      for (uint vs = 0u; vs < 4u; ++vs) {
        const uint col0 = vs * 64u;
        VTG tV(sKV + col0, extents<int32_t, 64, BK>(), array<int32_t, 2>{1, int32_t(D)});
        OT tTmp(sTmp, extents<int32_t, 64, SR>());
        pv.run(tP, tV, tTmp);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < SR * 64u; idx += 32u) {
          const uint r_loc = idx >> 6u, c_loc = idx & 63u;
          const uint o_idx = r_loc * D + col0 + c_loc;
          sO[o_idx] = fma(sO[o_idx], sA[r_loc], sTmp[idx]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#undef SG_KIVI_D256_QK_SOFTMAX

  // Phase 3: Current chunk FP16 keys in chunk_k / chunk_v (16-token tiles)
  if (p.extra1 != 0u) {
    device const half* ckb = chunk_k + size_t(hk) * p.M_pad * D;
    device const half* cvb = chunk_v + size_t(hk) * p.M_pad * D;
    for (uint c0 = 0u; c0 < p.M; c0 += BK) {
      const uint k0 = p.pos0 + c0;
      if (k0 > tg_qlast || (k0 + BK <= kstart_tg)) continue;
      if (sg == 0u) {
        auto cS = qk.template get_destination_cooperative_tensor<QT, KDEV, float>();
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
          if (cS.is_valid_element(i)) cS[i] = 0.0f;
        }
        for (uint kd = 0u; kd < D; kd += 64u) {
          QT tQ((device half*)qb + kd, extents<int32_t, 64, SR>(), array<int32_t, 2>{1, int32_t(D)});
          KDEV tK((device half*)ckb + size_t(c0) * D + kd,
                  extents<int32_t, 64, BK>(), array<int32_t, 2>{1, int32_t(D)});
          qk.run(tQ, tK, cS);
        }
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
          if (cS.is_valid_element(i)) {
            const auto ix = cS.get_multidimensional_index(i);
            sS[ix[1] * S_STRIDE + ix[0]] = cS[i];
          }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const float4* sS4 = (threadgroup const float4*)(sS + rr * S_STRIDE + hf * 8u);
        float4 sc4[2];
        float mx = -INFINITY;
        #pragma unroll
        for (uint q = 0u; q < 2u; ++q) {
          const float4 sv = sS4[q] * qscale;
          float4 v;
          for (uint bit = 0u; bit < 4u; ++bit) {
            const uint kn = c0 + hf * 8u + q * 4u + bit;
            const uint kp = p.pos0 + kn;
            bool ok = q_valid && (kn < p.M);
            if (ok) {
              if (!is_tree) {
                ok = (kp >= q_kmin) && (kp <= qpos);
              } else {
                const uint klpos = p.pos0 + uint(tr[TR_DEPTH + min(kn, p.M - 1u)]);
                ok = bool((anc >> kn) & 1u) && (klpos >= q_kmin);
              }
            }
            v[bit] = ok ? sv[bit] : -INFINITY;
          }
          sc4[q] = v;
          mx = max(mx, max(max(v.x, v.y), max(v.z, v.w)));
        }
        mx = max(mx, simd_shuffle_xor(mx, ushort(1)));
        const float m_new = max(m_r, mx);
        const float base = (m_new == -INFINITY) ? 0.0f : m_new;
        const float alpha = exp2(m_r - base);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup half4* sP4 = (threadgroup half4*)(myP + rr * BK + hf * 8u);
        float4 sum4 = 0.0f;
        #pragma unroll
        for (uint q = 0u; q < 2u; ++q) {
          const float4 ev = exp2(sc4[q] - base);
          sum4 += ev;
          sP4[q] = half4(ev);
        }
        float sum = (sum4.x + sum4.y) + (sum4.z + sum4.w);
        sum += simd_shuffle_xor(sum, ushort(1));
        l_r = l_r * alpha + sum;
        m_r = m_new;
        if (hf == 0u) sA[rr] = alpha;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        PT tP(myP, extents<int32_t, BK, SR>());
        for (uint vs = 0u; vs < 4u; ++vs) {
          const uint col0 = vs * 64u;
          VDEV tV((device half*)cvb + size_t(c0) * D + col0,
                  extents<int32_t, 64, BK>(), array<int32_t, 2>{1, int32_t(D)});
          OT tTmp(sTmp, extents<int32_t, 64, SR>());
          pv.run(tP, tV, tTmp);
          simdgroup_barrier(mem_flags::mem_threadgroup);
          for (uint idx = lane; idx < SR * 64u; idx += 32u) {
            const uint r_loc = idx >> 6u, c_loc = idx & 63u;
            const uint o_idx = r_loc * D + col0 + c_loc;
            sO[o_idx] = fma(sO[o_idx], sA[r_loc], sTmp[idx]);
          }
          simdgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (sg == 0u && hf == 0u) sA[rr] = (l_r > 0.0f) ? (1.0f / l_r) : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const size_t QS = size_t(p.Hq) * D;
  for (uint idx = tid; idx < SR * D; idx += 128u) {
    const uint r_loc = idx >> 8u;
    const uint c_loc = idx & 255u;
    const uint q = q0 + r_loc;
    if (q < p.M) {
      O[size_t(q) * QS + size_t(head) * D + c_loc] = half(sO[idx] * sA[r_loc]);
    }
  }
}

// 14f. Gemma-4 Norm & Softcap Helpers + Multi-Layer Hidden Tap Packing
kernel void cast_f32_to_f16(device const float4* src [[buffer(0)]],
                            device half4* dst [[buffer(1)]],
                            constant uint& n4 [[buffer(2)]],
                            uint i [[thread_position_in_grid]]) {
  if (i < n4) dst[i] = half4(src[i]);
}

// Pack [M, H] FP32 -> token-major tap_buf[(out_off + m) * (N * H) + K * H .. + H] FP16
kernel void tap_pack_f32_to_f16(device const float4* src [[buffer(0)]],
                                device half4* dst [[buffer(1)]],
                                constant Dims& p [[buffer(2)]],
                                uint2 g [[thread_position_in_grid]]) {
  const uint h4 = p.H >> 2u;
  if (g.x >= h4 || g.y >= p.M) return;
  const size_t src_i = size_t(g.y) * h4 + g.x;
  const size_t dst_i = (size_t(p.out_off + g.y) * size_t(p.N) + size_t(p.K)) * h4 + g.x;
  dst[dst_i] = half4(src[src_i]);
}

// Pack [M, H] FP16 -> token-major tap_buf[(out_off + m) * (N * H) + K * H .. + H] FP16
kernel void tap_pack_f16_to_f16(device const half4* src [[buffer(0)]],
                                device half4* dst [[buffer(1)]],
                                constant Dims& p [[buffer(2)]],
                                uint2 g [[thread_position_in_grid]]) {
  const uint h4 = p.H >> 2u;
  if (g.x >= h4 || g.y >= p.M) return;
  const size_t src_i = size_t(g.y) * h4 + g.x;
  const size_t dst_i = (size_t(p.out_off + g.y) * size_t(p.N) + size_t(p.K)) * h4 + g.x;
  dst[dst_i] = src[src_i];
}

// RMSNorm on FP32 tensor -> FP32 output (add_mode == 0: overwrite, add_mode == 1: += into dst)
// Dims: H = hidden_size, M = tokens, eps = rms_norm_eps, extra = add_mode
kernel void rmsnorm_f32_out(device const float* src [[buffer(0)]],
                            device const half* w [[buffer(1)]],
                            device float* dst [[buffer(2)]],
                            constant Dims& p [[buffer(3)]],
                            uint m [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  if (m >= p.M) return;
  threadgroup float red[16];
  const uint H4 = p.H >> 2u;
  device const float4* s4 = (device const float4*)(src + size_t(m) * p.H);
  device const half4* w4 = (device const half4*)w;
  device float4* d4 = (device float4*)(dst + size_t(m) * p.H);
  float ss = 0.0f;
  for (uint i = tid; i < H4; i += 256u) {
    const float4 v = s4[i];
    ss += dot(v, v);
  }
  const float inv = rsqrt(tg_sum_fast(ss, red, sg, lane, 8u) / float(p.H) + p.eps);
  if (p.extra != 0u) {
    for (uint i = tid; i < H4; i += 256u) {
      d4[i] += s4[i] * inv * float4(w4[i]);
    }
  } else {
    for (uint i = tid; i < H4; i += 256u) {
      d4[i] = s4[i] * inv * float4(w4[i]);
    }
  }
}

kernel void apply_logit_softcap(device float* logits [[buffer(0)]],
                                constant float& cap [[buffer(1)]],
                                constant uint& count [[buffer(2)]],
                                uint i [[thread_position_in_grid]]) {
  if (i >= count) return;
  const float z = logits[i] / cap;
  logits[i] = (z >= 15.0f) ? cap : ((z <= -15.0f) ? -cap : (cap * tanh(z)));
}

// ===========================================================================
// 14. Mathematically Lossless In-Place BP-Q4 Screened Exact Q8 lm_head
//     Zero extra weight RAM: head_w (tile-major q_hi + exact q8 sb) + QLO [V, K/2] == 784 MB!
//     Exact intra-256-row-chunk TOP-2 compatible with `argmax_final_margin` & R21 tie_margin=1.00!
// ===========================================================================

struct SQ8ScreenDims {
  uint V;
  uint K;
  uint M;
  uint B_ch;        // channel blocks (1..15)
  uint B_eff;       // B_ch + (p_rank > 0 ? 1 : 0)
  uint p_rank;      // ActPCA rank (0..128)
  uint nch;         // ceil(V / 256)
  float cert_m;     // 0.0f = unconditional exact top-2; >0 = R21 raw margin certification
};

inline float sq8_q8_bp4_dot_sg(device const uint* WT,
                               device const uchar* QLO,
                               device const half* xm,
                               uint row,
                               uint K,
                               uint lane) {
  constexpr uint TILE_U32 = 288u;
  const uint ng2 = K >> 6u;
  const size_t tile_n = size_t(row >> 5u);
  const uint r_tile = row & 31u;
  const uint j = r_tile >> 3u;
  const uint noff = r_tile & 7u;
  const uint gl = lane >> 4u;
  const uint c0 = (lane & 15u) << 1u;
  const uint kw = (c0 & 15u) >> 2u;
  const uint sh0 = (c0 & 16u) + ((c0 & 3u) << 2u);
  const uint l_idx = ((noff & 4u) << 2u) | ((kw & 2u) << 2u) | ((noff & 3u) << 1u) | (kw & 1u);
  const uint word_slot = (j * 2u + gl) * 32u + l_idx;

  device const uint* wt_base = WT + tile_n * size_t(ng2) * TILE_U32;
  device const uchar* qlo_row = QLO + size_t(row) * size_t(K >> 1u);
  float acc = 0.0f;
  for (uint gp = 0u; gp < ng2; ++gp) {
    device const uint* tp = wt_base + size_t(gp) * TILE_U32;
    const half2 sb = ((device const half2*)(tp + 256u))[r_tile];
    const float s = float(sb.x);
    const float b = float(sb.y);
    const uint word = tp[word_slot];
    const uint qhi0 = (word >> sh0) & 0xFu;
    const uint qhi1 = (word >> (sh0 + 4u)) & 0xFu;
    const uchar qlob = qlo_row[gp * 32u + lane];
    const uint q0 = (qhi0 << 4u) | uint(qlob & 0xFu);
    const uint q1 = (qhi1 << 4u) | uint(qlob >> 4u);
    const half2 x2 = ((device const half2*)(xm + gp * 64u))[lane];
    acc = fma(fma(float(q0), s, b), float(x2.x), fma(fma(float(q1), s, b), float(x2.y), acc));
  }
  return simd_sum(acc);
}

// Kernel SQ8-1: Compute c = x @ Q, x_perp = half(x - c @ Q^T), and safe sub-block L2 norms x_bn.
// Grid: (M, 1, 1), TG: (256, 1, 1). Works identically for p_rank == 0 (calibration-free fallback!).
kernel void sq8_prep_x_pca(device const half* x_in [[buffer(0)]],
                           device const float* qt [[buffer(1)]],
                           device const uint* block_ids [[buffer(2)]],
                           device half* x_perp_out [[buffer(3)]],
                           device float* c_out [[buffer(4)]],
                           device float* x_bn_out [[buffer(5)]],
                           constant SQ8ScreenDims& p [[buffer(6)]],
                           uint m [[threadgroup_position_in_grid]],
                           uint t [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  if (m >= p.M) return;
  threadgroup float red[8];
  threadgroup float c_sh[128];

  device const half* xm = x_in + size_t(m) * size_t(p.K);
  device half* xpm = x_perp_out + size_t(m) * size_t(p.K);
  device float* cm = c_out + size_t(m) * size_t(max(p.p_rank, 1u));
  device float* xbn_m = x_bn_out + size_t(m) * size_t(p.B_eff);

  float c_ss = 0.0f;
  for (uint j = 0u; j < p.p_rank; ++j) {
    device const float* q_row = qt + size_t(j) * size_t(p.K);
    float acc = 0.0f;
    for (uint k = t; k < p.K; k += 256u) {
      acc = fma(float(xm[k]), q_row[k], acc);
    }
    const float cj = tg_sum_fast(acc, red, sg, lane, 8u);
    if (t == 0u) {
      c_sh[j] = cj;
      cm[j] = cj;
      c_ss = fma(cj, cj, c_ss);
    }
  }
  if (p.p_rank > 0u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  float bss[16];
  for (uint b = 0u; b < p.B_ch; ++b) bss[b] = 0.0f;

  for (uint k = t; k < p.K; k += 256u) {
    float xv = float(xm[k]);
    if (p.p_rank > 0u) {
      for (uint j = 0u; j < p.p_rank; ++j) {
        xv = fma(-c_sh[j], qt[size_t(j) * size_t(p.K) + size_t(k)], xv);
      }
      xpm[k] = half(xv);
    } else {
      xpm[k] = xm[k];
    }
    const uint bid = block_ids[k];
    bss[bid] = fma(xv, xv, bss[bid]);
  }

  for (uint b = 0u; b < p.B_ch; ++b) {
    const float tot = tg_sum_fast(bss[b], red, sg, lane, 8u);
    if (t == 0u) {
      xbn_m[b] = sqrt(tot) * 1.00001f + 1e-7f;
    }
  }
  if (p.p_rank > 0u && t == 0u) {
    xbn_m[p.B_ch] = sqrt(c_ss) * 1.00001f + 1e-7f;
  }
}

// Kernel SQ8-2: Fused (W@Q)@c addition into lq + per-256-row-chunk top-2 screening logits & lower bounds.
// Grid: (nch, M, 1), TG: (256, 1, 1).
kernel void sq8_pca_and_lo_subblock(device float* lq [[buffer(0)]],
                                    device const half* wq [[buffer(1)]],
                                    device const float* c_in [[buffer(2)]],
                                    device const half* E [[buffer(3)]],
                                    device const float* x_bn [[buffer(4)]],
                                    device float* lo_out [[buffer(5)]],
                                    constant SQ8ScreenDims& p [[buffer(6)]],
                                    uint2 gr [[threadgroup_position_in_grid]],
                                    uint t [[thread_index_in_threadgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float c_sh[128];
  threadgroup float xbn_sh[16];
  threadgroup float sb1[8], sb2[8], sl1[8], sl2[8];
  threadgroup int si1[8], si2[8];

  const uint g = gr.x;
  const uint m = gr.y;
  const uint i = g * HC + t;

  if (t < p.p_rank) {
    c_sh[t] = c_in[size_t(m) * size_t(p.p_rank) + size_t(t)];
  }
  if (t < p.B_eff) {
    xbn_sh[t] = x_bn[size_t(m) * size_t(p.B_eff) + size_t(t)];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device float* lq_m = lq + size_t(m) * size_t(p.V);

  float v = -INFINITY;
  float lb = -INFINITY;
  int id = int(i);
  if (i < p.V) {
    v = lq_m[i];
    if (p.p_rank > 0u) {
      device const half* wqr = wq + size_t(i) * size_t(p.p_rank);
      float pca = 0.0f;
      uint j = 0u;
      for (; j + 3u < p.p_rank; j += 4u) {
        const half4 w4 = *(device const half4*)(wqr + j);
        const float4 c4 = float4(c_sh[j], c_sh[j + 1u], c_sh[j + 2u], c_sh[j + 3u]);
        pca += dot(float4(w4), c4);
      }
      for (; j < p.p_rank; ++j) {
        pca = fma(float(wqr[j]), c_sh[j], pca);
      }
      v += pca;
      lq_m[i] = v;
    }
    device const half* er = E + size_t(i) * size_t(p.B_eff);
    float d = 0.0f;
    for (uint b = 0u; b < p.B_eff; ++b) {
      d = fma(float(er[b]), xbn_sh[b], d);
    }
    lb = v - d;
  }

  float t1 = v; int id1 = id;
  for (uint o = 16u; o > 0u; o >>= 1u) {
    best_of(t1, id1, simd_shuffle_xor(t1, ushort(o)), simd_shuffle_xor(id1, ushort(o)));
  }
  float t2 = (id == id1 && v == t1) ? -INFINITY : v;
  int id2 = (id == id1 && v == t1) ? 0x7fffffff : id;
  for (uint o = 16u; o > 0u; o >>= 1u) {
    best_of(t2, id2, simd_shuffle_xor(t2, ushort(o)), simd_shuffle_xor(id2, ushort(o)));
  }

  float l1 = lb; int lid1 = id;
  for (uint o = 16u; o > 0u; o >>= 1u) {
    best_of(l1, lid1, simd_shuffle_xor(l1, ushort(o)), simd_shuffle_xor(lid1, ushort(o)));
  }
  const float l2 = simd_max((id == lid1 && lb == l1) ? -INFINITY : lb);

  if (lane == 0u) {
    sb1[sg] = t1; si1[sg] = id1;
    sb2[sg] = t2; si2[sg] = id2;
    sl1[sg] = l1; sl2[sg] = l2;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (t == 0u) {
    float g1 = -INFINITY, g2 = -INFINITY;
    int gi1 = 0x7fffffff, gi2 = 0x7fffffff;
    float gl1 = -INFINITY, gl2 = -INFINITY;
    for (uint s = 0u; s < 8u; ++s) {
      float cv[2] = {sb1[s], sb2[s]};
      int ci[2] = {si1[s], si2[s]};
      for (uint c = 0u; c < 2u; ++c) {
        if (cv[c] > g1 || (cv[c] == g1 && ci[c] < gi1)) {
          g2 = g1; gi2 = gi1; g1 = cv[c]; gi1 = ci[c];
        } else if (cv[c] > g2 || (cv[c] == g2 && ci[c] < gi2)) {
          g2 = cv[c]; gi2 = ci[c];
        }
      }
      if (sl1[s] > gl1) { gl2 = max(gl1, sl2[s]); gl1 = sl1[s]; }
      else { gl2 = max(gl2, max(sl1[s], sl2[s])); }
    }
    const size_t base = (size_t(m) * size_t(p.nch) + size_t(g)) * 6u;
    lo_out[base + 0u] = g1;
    lo_out[base + 1u] = as_type<float>(gi1);
    lo_out[base + 2u] = g2;
    lo_out[base + 3u] = as_type<float>(gi2);
    lo_out[base + 4u] = gl1;
    lo_out[base + 5u] = gl2;
  }
}

// Kernel SQ8-3: Global top-4 seed reduction + exact BP-Q4 Q8 dot -> provably sound threshold L[m].
// Grid: (M, 1, 1), TG: (256, 1, 1).
kernel void sq8_head_bound_top2_q8_bp4(device const float* lo_in [[buffer(0)]],
                                       device const half* x_in [[buffer(1)]],
                                       device const uint* WT [[buffer(2)]],
                                       device const uchar* QLO [[buffer(3)]],
                                       device float* hb_thresh [[buffer(4)]],
                                       constant SQ8ScreenDims& p [[buffer(5)]],
                                       uint m [[threadgroup_position_in_grid]],
                                       uint t [[thread_index_in_threadgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sb[8][4], sl1[8], sl2[8], exact_seeds[4];
  threadgroup int si[8][4], g_seeds[4];

  device const float* lo_m = lo_in + size_t(m) * size_t(p.nch) * 6u;
  device const half* xm = x_in + size_t(m) * size_t(p.K);

  float tv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  int ti[4] = {0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff};
  float gl1 = -INFINITY, gl2 = -INFINITY;

  for (uint c = t; c < p.nch; c += 256u) {
    const size_t o = size_t(c) * 6u;
    const float cv[2] = {lo_m[o + 0u], lo_m[o + 2u]};
    const int ci[2] = {as_type<int>(lo_m[o + 1u]), as_type<int>(lo_m[o + 3u])};
    for (uint j = 0u; j < 2u; ++j) {
      float xv = cv[j]; int xi = ci[j];
      for (uint slot = 0u; slot < 4u; ++slot) {
        if (xv > tv[slot] || (xv == tv[slot] && xi < ti[slot])) {
          float tmpv = tv[slot]; int tmpi = ti[slot];
          tv[slot] = xv; ti[slot] = xi; xv = tmpv; xi = tmpi;
        }
      }
    }
    const float lv1 = lo_m[o + 4u];
    const float lv2 = lo_m[o + 5u];
    if (lv1 > gl1) { gl2 = max(gl1, lv2); gl1 = lv1; }
    else { gl2 = max(gl2, max(lv1, lv2)); }
  }

  float s_tv[4]; int s_ti[4];
  for (uint pick = 0u; pick < 4u; ++pick) {
    float cur_v = tv[0]; int cur_i = ti[0];
    for (uint o = 16u; o > 0u; o >>= 1u) {
      best_of(cur_v, cur_i, simd_shuffle_xor(cur_v, ushort(o)), simd_shuffle_xor(cur_i, ushort(o)));
    }
    s_tv[pick] = cur_v; s_ti[pick] = cur_i;
    if (ti[0] == cur_i && tv[0] == cur_v) {
      tv[0] = tv[1]; ti[0] = ti[1];
      tv[1] = tv[2]; ti[1] = ti[2];
      tv[2] = tv[3]; ti[2] = ti[3];
      tv[3] = -INFINITY; ti[3] = 0x7fffffff;
    }
  }
  float sg_l1 = gl1; int sg_l1_lane = int(lane);
  for (uint o = 16u; o > 0u; o >>= 1u) {
    best_of(sg_l1, sg_l1_lane, simd_shuffle_xor(sg_l1, ushort(o)), simd_shuffle_xor(sg_l1_lane, ushort(o)));
  }
  const float sg_l2 = simd_max((int(lane) == sg_l1_lane) ? gl2 : gl1);

  if (lane == 0u) {
    for (uint k = 0u; k < 4u; ++k) { sb[sg][k] = s_tv[k]; si[sg][k] = s_ti[k]; }
    sl1[sg] = sg_l1; sl2[sg] = sg_l2;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (t == 0u) {
    float gv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int gi[4] = {0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff};
    float fl1 = -INFINITY, fl2 = -INFINITY;
    for (uint s = 0u; s < 8u; ++s) {
      for (uint k = 0u; k < 4u; ++k) {
        float xv = sb[s][k]; int xi = si[s][k];
        for (uint slot = 0u; slot < 4u; ++slot) {
          if (xv > gv[slot] || (xv == gv[slot] && xi < gi[slot])) {
            float tmpv = gv[slot]; int tmpi = gi[slot];
            gv[slot] = xv; gi[slot] = xi; xv = tmpv; xi = tmpi;
          }
        }
      }
      if (sl1[s] > fl1) { fl2 = max(fl1, sl2[s]); fl1 = sl1[s]; }
      else { fl2 = max(fl2, max(sl1[s], sl2[s])); }
    }
    for (uint k = 0u; k < 4u; ++k) g_seeds[k] = gi[k];
    sl1[0] = fl2;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg < 4u) {
    const int sid = g_seeds[sg];
    const float ez = (sid >= 0 && uint(sid) < p.V)
                         ? sq8_q8_bp4_dot_sg(WT, QLO, xm, uint(sid), p.K, lane)
                         : -INFINITY;
    if (lane == 0u) exact_seeds[sg] = ez;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (t == 0u) {
    float e1 = -INFINITY, e2 = -INFINITY;
    for (uint k = 0u; k < 4u; ++k) {
      const float ev = exact_seeds[k];
      if (ev > e1) { e2 = e1; e1 = ev; }
      else if (ev > e2) { e2 = ev; }
    }
    float L = max(e2, sl1[0]);
    if (p.cert_m > 0.0f && isfinite(e1)) {
      L = max(L, e1 - p.cert_m);
    }
    hb_thresh[m] = L;
  }
}

// Kernel SQ8-4: Fused filter + sparse exact Q8 BP-Q4 rescore + exact intra-chunk top-2 into float4 part_buf.
// Output format matches `argmax_final_margin`: float4(best1_val, as_float(best1_id), best2_val, n_rescored).
// Grid: (nch, M, 1), TG: (256, 1, 1).
kernel void sq8_head_rescore_top2_q8_bp4(device const float* lq [[buffer(0)]],
                                         device const half* E [[buffer(1)]],
                                         device const float* x_bn [[buffer(2)]],
                                         device const float* hb_thresh [[buffer(3)]],
                                         device const half* x_in [[buffer(4)]],
                                         device const uint* WT [[buffer(5)]],
                                         device const uchar* QLO [[buffer(6)]],
                                         device float4* part [[buffer(7)]],
                                         constant SQ8ScreenDims& p [[buffer(8)]],
                                         uint2 gr [[threadgroup_position_in_grid]],
                                         uint t [[thread_index_in_threadgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float xbn_sh[16];
  threadgroup float bv1[8], bv2[8];
  threadgroup int bi1[8];
  threadgroup uint list[HC + 4u];
  threadgroup atomic_uint count;

  const uint g = gr.x;
  const uint m = gr.y;
  const uint i = g * HC + t;

  if (t == 0u) atomic_store_explicit(&count, 0u, memory_order_relaxed);
  if (t < p.B_eff) xbn_sh[t] = x_bn[size_t(m) * size_t(p.B_eff) + size_t(t)];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device const float* lq_m = lq + size_t(m) * size_t(p.V);
  device const half* xm = x_in + size_t(m) * size_t(p.K);
  const float L = hb_thresh[m];

  if (i < p.V) {
    device const half* er = E + size_t(i) * size_t(p.B_eff);
    float d = 0.0f;
    for (uint b = 0u; b < p.B_eff; ++b) {
      d = fma(float(er[b]), xbn_sh[b], d);
    }
    if (lq_m[i] + d >= L) {
      list[atomic_fetch_add_explicit(&count, 1u, memory_order_relaxed)] = i;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint n = atomic_load_explicit(&count, memory_order_relaxed);
  if (n == 0u) {
    if (t == 0u) {
      part[size_t(m) * size_t(p.nch) + size_t(g)] = float4(-INFINITY, as_type<float>(0), -INFINITY, 0.0f);
    }
    return;
  }

  float b1 = -INFINITY, b2 = -INFINITY;
  int i1 = 0x7fffffff;
  for (uint c = sg; c < n; c += 8u) {
    const uint row_id = list[c];
    const float z = sq8_q8_bp4_dot_sg(WT, QLO, xm, row_id, p.K, lane);
    if (lane == 0u) {
      const int rid = int(row_id);
      if (z > b1 || (z == b1 && rid < i1)) {
        b2 = max(b2, b1);
        b1 = z;
        i1 = rid;
      } else if (z > b2) {
        b2 = z;
      }
    }
  }
  if (lane == 0u) {
    bv1[sg] = b1;
    bi1[sg] = i1;
    bv2[sg] = b2;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (t == 0u) {
    float g1 = -INFINITY, g2 = -INFINITY;
    int gi1 = 0x7fffffff;
    for (uint s = 0u; s < 8u; ++s) {
      const float v1 = bv1[s];
      const int id1 = bi1[s];
      const float v2 = bv2[s];
      if (v1 > g1 || (v1 == g1 && id1 < gi1)) {
        g2 = max(g1, v2);
        g1 = v1;
        gi1 = id1;
      } else {
        g2 = max(g2, max(v1, v2));
      }
    }
    part[size_t(m) * size_t(p.nch) + size_t(g)] = float4(g1, as_type<float>(gi1), g2, float(n));
  }
}

// Kernel SQ8-5: Exact dense Q8 logits from in-place BP-Q4 head_w + QLO (materialize_logits == true).
// Grid: (ceil(V / 8), M, 1), TG: (256, 1, 1) (8 simdgroups = 8 rows per threadgroup).
kernel void sq8_dense_q8_bp4_f32(device const half* x_in [[buffer(0)]],
                                 device const uint* WT [[buffer(1)]],
                                 device const uchar* QLO [[buffer(2)]],
                                 device float* logits_out [[buffer(3)]],
                                 constant SQ8ScreenDims& p [[buffer(4)]],
                                 uint2 tg [[threadgroup_position_in_grid]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tg.x * 8u + sg;
  const uint m = tg.y;
  if (row >= p.V || m >= p.M) return;
  const float z = sq8_q8_bp4_dot_sg(WT, QLO, x_in + size_t(m) * size_t(p.K), row, p.K, lane);
  if (lane == 0u) {
    logits_out[size_t(m) * size_t(p.V) + size_t(row)] = z;
  }
}

// Kernel SQ8-6: Batched exact dense Q8 logits (2 <= M <= 8) reading WT + QLO ONCE across all M rows!
// Grid: (ceil(V / 8), 1, 1), TG: (256, 1, 1). Cuts B=4 sampled lm_head bandwidth 4x (3.1 GB -> 784 MB).
kernel void sq8_dense_q8_bp4_batch_f32(device const half* x_in [[buffer(0)]],
                                       device const uint* WT [[buffer(1)]],
                                       device const uchar* QLO [[buffer(2)]],
                                       device float* logits_out [[buffer(3)]],
                                       constant SQ8ScreenDims& p [[buffer(4)]],
                                       uint tg_x [[threadgroup_position_in_grid]],
                                       uint sg [[simdgroup_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint TILE_U32 = 288u;
  const uint row = tg_x * 8u + sg;
  if (row >= p.V) return;

  const uint M = min(p.M, 8u);
  const uint ng2 = p.K >> 6u;
  const size_t tile_n = size_t(row >> 5u);
  const uint r_tile = row & 31u;
  const uint j = r_tile >> 3u;
  const uint noff = r_tile & 7u;
  const uint gl = lane >> 4u;
  const uint c0 = (lane & 15u) << 1u;
  const uint kw = (c0 & 15u) >> 2u;
  const uint sh0 = (c0 & 16u) + ((c0 & 3u) << 2u);
  const uint l_idx = ((noff & 4u) << 2u) | ((kw & 2u) << 2u) | ((noff & 3u) << 1u) | (kw & 1u);
  const uint word_slot = (j * 2u + gl) * 32u + l_idx;

  device const uint* wt_base = WT + tile_n * size_t(ng2) * TILE_U32;
  device const uchar* qlo_row = QLO + size_t(row) * size_t(p.K >> 1u);

  float acc[8];
  #pragma unroll
  for (uint m = 0u; m < 8u; ++m) acc[m] = 0.0f;

  for (uint gp = 0u; gp < ng2; ++gp) {
    device const uint* tp = wt_base + size_t(gp) * TILE_U32;
    const half2 sb = ((device const half2*)(tp + 256u))[r_tile];
    const float s = float(sb.x);
    const float b = float(sb.y);
    const uint word = tp[word_slot];
    const uint qhi0 = (word >> sh0) & 0xFu;
    const uint qhi1 = (word >> (sh0 + 4u)) & 0xFu;
    const uchar qlob = qlo_row[gp * 32u + lane];
    const float w0 = fma(float((qhi0 << 4u) | uint(qlob & 0xFu)), s, b);
    const float w1 = fma(float((qhi1 << 4u) | uint(qlob >> 4u)), s, b);
    const size_t x_off = size_t(gp) * 64u;
    for (uint m = 0u; m < M; ++m) {
      const half2 x2 = ((device const half2*)(x_in + size_t(m) * size_t(p.K) + x_off))[lane];
      acc[m] = fma(w0, float(x2.x), fma(w1, float(x2.y), acc[m]));
    }
  }
  for (uint m = 0u; m < M; ++m) {
    const float z = simd_sum(acc[m]);
    if (lane == 0u) {
      logits_out[size_t(m) * size_t(p.V) + size_t(row)] = z;
    }
  }
}

// ===========================================================================
// 15. Spruce Round 22: Native Per-Layer Heterogeneous Rotating Q8 KV (SG_KV_Q8)
//     & Zero-Copy Shared-Prefix Batched Decode (B = 1..8) over Q8 / FP16 KV
//     - Group-64 affine Q8 KV: 1.0625 B/elem (-46.9% KV VRAM vs FP16)
//     - Exact single-scale-per-lane alignment for ALL D in {64, 128, 256, 512}
//     - Supports heterogeneous per-layer (Hkv, D) + power-of-2 circular sliding ring
//     - Two branch-free attention loops spanning [shared prefix] + [branch b tail]
// ===========================================================================

struct BatchQ8Dims {
  uint Hq;
  uint Hkv;
  uint D;
  uint B;             // batch size (1..8) in batch mode, or M in prefill/verify mode
  uint pos0;          // write position (batch_prefix_len + tail_pos in batch, or pos0 in prefill)
  uint prefix_len;    // shared prefix token count [0 .. prefix_len - 1]
  uint tail_len;      // private branch tail token count [prefix_len .. prefix_len + tail_len - 1]
  uint tail_pos;      // write index inside private branch tail (tail_len - 1)
  uint Lmax;          // shared prefix KV head stride
  uint tail_cap;      // private branch tail KV head stride
  uint qkv_stride;
  uint rotary_dim;
  uint nsplit;
  uint window_size;
  uint ring_mask;     // 0 = linear, (rcap - 1) = power-of-two circular sliding ring on shared prefix
  uint flags;         // b0=has_qk_norm, b1=has_v_norm, b2=k_eq_v, b3=is_batch, b4=tree
  float eps;
  float attn_scale;
  uint deq_start;
  uint deq_valid_end;
  uint deq_count;
  uint _pad;
};

// 15a. Generalized QK/V-norm + RoPE + On-the-fly Group-64 Affine Q8 KV Quantize & Write.
//      Works for M=1 decode, M>1 prefill/verify (linear or rotating ring), AND B=1..8 batched decode!
//      Grid: (is_shared ? Hq : (Hq + 2 * Hkv), B, 1), TG: (32, 1, 1).
kernel void qk_norm_rope_kv_write_q8(device const half* qkv [[buffer(0)]],
                                     device const half* qn [[buffer(1)]],
                                     device const half* kn [[buffer(2)]],
                                     device const float* inv_freq [[buffer(3)]],
                                     device half* Q [[buffer(4)]],
                                     device uchar* Kq8 [[buffer(5)]],
                                     device half2* Ksb [[buffer(6)]],
                                     device uchar* Vq8 [[buffer(7)]],
                                     device half2* Vsb [[buffer(8)]],
                                     device const int* tr [[buffer(9)]],
                                     constant BatchQ8Dims& p [[buffer(10)]],
                                     uint2 g [[threadgroup_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]]) {
  const uint head = g.x;
  const uint m = g.y;
  if (m >= p.B) return;

  const bool has_qk_norm = (p.flags & 1u) != 0u;
  const bool has_v_norm  = (p.flags & 2u) != 0u;
  const bool k_eq_v      = (p.flags & 4u) != 0u;
  const bool is_batch    = (p.flags & 8u) != 0u;
  const bool is_tree     = (p.flags & 16u) != 0u;

  const uint D = p.D;
  const uint G = D >> 6u;
  const uint pos = is_batch ? p.pos0
                            : (is_tree ? (p.pos0 + uint(tr[TR_DEPTH + m])) : (p.pos0 + m));
  device const half* row = qkv + size_t(m) * p.qkv_stride;

  // Query head: write directly to Q_buf in FP16
  if (head < p.Hq) {
    device const half* hr = row + size_t(head) * D;
    float inv = 1.0f;
    if (has_qk_norm) {
      float ss = 0.0f;
      for (uint d = lane; d < D; d += 32u) {
        const float v = float(hr[d]);
        ss = fma(v, v, ss);
      }
      inv = rsqrt(simd_sum(ss) / float(D) + p.eps);
    }
    device half* dst;
    if (is_batch) {
      dst = Q + (size_t(m) * p.Hq + head) * D;
    } else if (p.B == 1u) {
      dst = Q + size_t(head) * D;
    } else {
      const uint M_pad = (p.B + 63u) & ~63u;
      dst = Q + (size_t(head) * M_pad + m) * D;
    }
    const uint half_rot = p.rotary_dim >> 1u;
    const float fpos = float(pos);
    for (uint i = lane; i < half_rot; i += 32u) {
      const uint j = i + half_rot;
      float x0 = float(hr[i]);
      float x1 = float(hr[j]);
      if (has_qk_norm) {
        x0 *= inv * float(qn[i]);
        x1 *= inv * float(qn[j]);
      }
      const float ang = fpos * inv_freq[i];
      float c;
      const float s = sincos(ang, c);
      dst[i] = half(x0 * c - x1 * s);
      dst[j] = half(x1 * c + x0 * s);
    }
    for (uint d = p.rotary_dim + lane; d < D; d += 32u) {
      float v = float(hr[d]);
      if (has_qk_norm) v *= inv * float(qn[d]);
      dst[d] = half(v);
    }
    return;
  }

  // K or V head: compute exact FP32 normed/rotated vector into 2 KiB SRAM, then quantize group-64 affine Q8
  threadgroup float tmp[512];
  const bool is_v = (head >= p.Hq + p.Hkv);
  const uint hkv_idx = is_v ? (head - p.Hq - p.Hkv) : (head - p.Hq);

  if (is_v) {
    const uint v_src_head = k_eq_v ? (p.Hq + hkv_idx) : (p.Hq + p.Hkv + hkv_idx);
    device const half* vr = row + size_t(v_src_head) * D;
    if (has_v_norm) {
      float ss = 0.0f;
      for (uint d = lane; d < D; d += 32u) {
        const float v = float(vr[d]);
        ss = fma(v, v, ss);
      }
      const float inv = rsqrt(simd_sum(ss) / float(D) + p.eps);
      for (uint d = lane; d < D; d += 32u) {
        tmp[d] = float(vr[d]) * inv;
      }
    } else {
      for (uint d = lane; d < D; d += 32u) {
        tmp[d] = float(vr[d]);
      }
    }
  } else {
    device const half* kr = row + size_t(head) * D;
    float inv = 1.0f;
    if (has_qk_norm) {
      float ss = 0.0f;
      for (uint d = lane; d < D; d += 32u) {
        const float v = float(kr[d]);
        ss = fma(v, v, ss);
      }
      inv = rsqrt(simd_sum(ss) / float(D) + p.eps);
    }
    const uint half_rot = p.rotary_dim >> 1u;
    const float fpos = float(pos);
    for (uint i = lane; i < half_rot; i += 32u) {
      const uint j = i + half_rot;
      float x0 = float(kr[i]);
      float x1 = float(kr[j]);
      if (has_qk_norm) {
        x0 *= inv * float(kn[i]);
        x1 *= inv * float(kn[j]);
      }
      const float ang = fpos * inv_freq[i];
      float c;
      const float s = sincos(ang, c);
      tmp[i] = x0 * c - x1 * s;
      tmp[j] = x1 * c + x0 * s;
    }
    for (uint d = p.rotary_dim + lane; d < D; d += 32u) {
      float v = float(kr[d]);
      if (has_qk_norm) v *= inv * float(kn[d]);
      tmp[d] = v;
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  size_t row_idx;
  if (is_batch) {
    row_idx = (size_t(m) * p.Hkv + hkv_idx) * p.tail_cap + p.tail_pos;
  } else {
    const uint lin_slot = p.pos0 + m;
    const uint slot = (p.ring_mask != 0u) ? (lin_slot & p.ring_mask) : lin_slot;
    row_idx = size_t(hkv_idx) * p.Lmax + slot;
  }
  device uchar* dst_q8 = (is_v ? Vq8 : Kq8) + row_idx * D;
  device half2* dst_sb = (is_v ? Vsb : Ksb) + row_idx * G;

  for (uint gi = 0u; gi < G; ++gi) {
    const float v0 = tmp[gi * 64u + lane * 2u + 0u];
    const float v1 = tmp[gi * 64u + lane * 2u + 1u];
    const float gmin = simd_min(min(v0, v1));
    const float gmax = simd_max(max(v0, v1));
    const float span = gmax - gmin;
    const half h_sc = half((span > 0.0f) ? (span / 255.0f) : 0.0f);
    const half h_bi = half(gmin);
    const float sc = float(h_sc);
    const float bi = float(h_bi);
    const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    const uchar q0 = uchar(clamp(rint((v0 - bi) * inv_sc), 0.0f, 255.0f));
    const uchar q1 = uchar(clamp(rint((v1 - bi) * inv_sc), 0.0f, 255.0f));
    ((device uchar2*)dst_q8)[gi * 32u + lane] = uchar2(q0, q1);
    if (lane == 0u) {
      dst_sb[gi] = half2(h_sc, h_bi);
    }
  }
}

// 15b. Batched FP16 QK/V-norm + RoPE + Private Branch Tail KV Write (B = 1..8).
//      Writes Q[B, Hq, D] and branch K/V [B, Hkv, tail_cap, D] at slot tail_pos.
kernel void qk_norm_rope_kv_write_batch_f16(device const half* qkv [[buffer(0)]],
                                            device const half* qn [[buffer(1)]],
                                            device const half* kn [[buffer(2)]],
                                            device const float* inv_freq [[buffer(3)]],
                                            device half* Q [[buffer(4)]],
                                            device half* bKc [[buffer(5)]],
                                            device half* bVc [[buffer(6)]],
                                            constant BatchQ8Dims& p [[buffer(7)]],
                                            uint2 g [[threadgroup_position_in_grid]],
                                            uint lane [[thread_index_in_simdgroup]]) {
  const uint head = g.x;
  const uint b = g.y;
  if (b >= p.B) return;

  const bool has_qk_norm = (p.flags & 1u) != 0u;
  const bool has_v_norm  = (p.flags & 2u) != 0u;
  const bool k_eq_v      = (p.flags & 4u) != 0u;
  const uint D = p.D;
  device const half* row = qkv + size_t(b) * p.qkv_stride;

  if (head >= p.Hq + p.Hkv) {
    const uint hv = head - p.Hq - p.Hkv;
    const uint v_src_head = k_eq_v ? (p.Hq + hv) : (p.Hq + p.Hkv + hv);
    device const half* vr = row + size_t(v_src_head) * D;
    device half* vd = bVc + ((size_t(b) * p.Hkv + hv) * p.tail_cap + p.tail_pos) * D;
    if (has_v_norm) {
      float ss = 0.0f;
      for (uint d = lane; d < D; d += 32u) {
        const float v = float(vr[d]);
        ss = fma(v, v, ss);
      }
      const float inv = rsqrt(simd_sum(ss) / float(D) + p.eps);
      for (uint d = lane; d < D; d += 32u) vd[d] = half(float(vr[d]) * inv);
    } else {
      for (uint d = lane; d < D; d += 32u) vd[d] = vr[d];
    }
    return;
  }

  const bool is_q = (head < p.Hq);
  device const half* hr = row + size_t(head) * D;
  device const half* nw = is_q ? qn : kn;
  float inv = 1.0f;
  if (has_qk_norm) {
    float ss = 0.0f;
    for (uint d = lane; d < D; d += 32u) {
      const float v = float(hr[d]);
      ss = fma(v, v, ss);
    }
    inv = rsqrt(simd_sum(ss) / float(D) + p.eps);
  }
  device half* dst = is_q
                         ? (Q + (size_t(b) * p.Hq + head) * D)
                         : (bKc + ((size_t(b) * p.Hkv + (head - p.Hq)) * p.tail_cap + p.tail_pos) * D);
  const uint half_rot = p.rotary_dim >> 1u;
  const float fpos = float(p.pos0);
  for (uint i = lane; i < half_rot; i += 32u) {
    const uint j = i + half_rot;
    float x0 = float(hr[i]);
    float x1 = float(hr[j]);
    if (has_qk_norm) {
      x0 *= inv * float(nw[i]);
      x1 *= inv * float(nw[j]);
    }
    const float ang = fpos * inv_freq[i];
    float c;
    const float s = sincos(ang, c);
    dst[i] = half(x0 * c - x1 * s);
    dst[j] = half(x1 * c + x0 * s);
  }
  for (uint d = p.rotary_dim + lane; d < D; d += 32u) {
    float v = float(hr[d]);
    if (has_qk_norm) v *= inv * float(nw[d]);
    dst[d] = half(v);
  }
}

// 15c. Dequantize one layer's active Q8 KV slice into reused FP16 scratch for Metal 4 NAX prefill/verify.
//      Grid: (deq_count, Hkv, 1), TG: (32, 1, 1). Zero-fills rows >= deq_valid_end for safe NAX BK-tails!
kernel void dequant_kv_q8_to_f16(device const uchar* Kq8 [[buffer(0)]],
                                 device const half2* Ksb [[buffer(1)]],
                                 device const uchar* Vq8 [[buffer(2)]],
                                 device const half2* Vsb [[buffer(3)]],
                                 device half* dstK [[buffer(4)]],
                                 device half* dstV [[buffer(5)]],
                                 constant BatchQ8Dims& p [[buffer(6)]],
                                 uint2 tg [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
  const uint pos = p.deq_start + tg.x;
  const uint hk = tg.y;
  if (tg.x >= p.deq_count || hk >= p.Hkv || pos >= p.Lmax) return;
  const uint D = p.D;
  const uint G = D >> 6u;
  const size_t row_idx = size_t(hk) * p.Lmax + pos;
  device half2* dk2 = (device half2*)(dstK + row_idx * D);
  device half2* dv2 = (device half2*)(dstV + row_idx * D);
  if (pos >= p.deq_valid_end) {
    for (uint i = lane; i < (D >> 1u); i += 32u) {
      dk2[i] = half2(0.0h);
      dv2[i] = half2(0.0h);
    }
    return;
  }
  device const uchar2* kq2 = (device const uchar2*)(Kq8 + row_idx * D);
  device const uchar2* vq2 = (device const uchar2*)(Vq8 + row_idx * D);
  device const half2* ksb = Ksb + row_idx * G;
  device const half2* vsb = Vsb + row_idx * G;
  for (uint gi = 0u; gi < G; ++gi) {
    const float2 ks = float2(ksb[gi]);
    const float2 vs = float2(vsb[gi]);
    const uint idx2 = gi * 32u + lane;
    dk2[idx2] = half2(float2(kq2[idx2]) * ks.x + ks.y);
    dv2[idx2] = half2(float2(vq2[idx2]) * vs.x + vs.y);
  }
}

// 15d. Copy Q8 KV rows between different Lmax strides (for dynamic KV grow & snapshot/restore).
//      Dims: N = Hkv, M = copy_tokens, K = src_Lmax, Lmax = dst_Lmax, D = head_dim.
kernel void kv_copy_rows_q8(device const uint4* srcKq8 [[buffer(0)]],
                            device const half2* srcKsb [[buffer(1)]],
                            device const uint4* srcVq8 [[buffer(2)]],
                            device const half2* srcVsb [[buffer(3)]],
                            device uint4* dstKq8 [[buffer(4)]],
                            device half2* dstKsb [[buffer(5)]],
                            device uint4* dstVq8 [[buffer(6)]],
                            device half2* dstVsb [[buffer(7)]],
                            constant Dims& p [[buffer(8)]],
                            uint2 tg [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
  const uint pos = tg.x;
  const uint hk = tg.y;
  if (pos >= p.M || hk >= p.N) return;
  const uint row_u4 = p.D >> 4u;  // D / 16 (4, 8, 16, 32)
  const uint G = p.D >> 6u;       // D / 64 (1, 2, 4, 8)
  const size_t src_row = size_t(hk) * p.K + pos;
  const size_t dst_row = size_t(hk) * p.Lmax + pos;
  for (uint u = lane; u < row_u4; u += 32u) {
    dstKq8[dst_row * row_u4 + u] = srcKq8[src_row * row_u4 + u];
    dstVq8[dst_row * row_u4 + u] = srcVq8[src_row * row_u4 + u];
  }
  if (lane < G) {
    dstKsb[dst_row * G + lane] = srcKsb[src_row * G + lane];
    dstVsb[dst_row * G + lane] = srcVsb[src_row * G + lane];
  }
}

// 15e. Zero-SRAM Single-Scale-Per-Lane Q8 FlashAttention Decode for BOTH B=1 AND B=1..8 Shared-Prefix!
//      - Exact single-scale-per-lane alignment for ALL D_T in {64, 128, 256, 512}:
//          E = D_T / 32 in {2, 4, 8, 16} -> lane's E elements stay inside ONE 64-elem group g_lane = (lane*E)>>6!
//      - Two branch-free loops: Loop 1 reads shared prefix KV [p0..p1), Loop 2 reads branch b tail [t0..t1).
//      - Grid: (ceil(nsplit / 4), Hq / AT_G, B), TG: (min(nsplit, 4) * 32, 1, 1).
template <uint D_T, uint AT_G>
kernel void attn_dec_batch_q8(device const half* Q [[buffer(0)]],
                              device const uchar* pKq8 [[buffer(1)]],
                              device const half2* pKsb [[buffer(2)]],
                              device const uchar* pVq8 [[buffer(3)]],
                              device const half2* pVsb [[buffer(4)]],
                              device const uchar* bKq8 [[buffer(5)]],
                              device const half2* bKsb [[buffer(6)]],
                              device const uchar* bVq8 [[buffer(7)]],
                              device const half2* bVsb [[buffer(8)]],
                              device half* Op [[buffer(9)]],
                              device float2* ML [[buffer(10)]],
                              device half* O [[buffer(11)]],
                              constant BatchQ8Dims& p [[buffer(12)]],
                              uint3 tg [[threadgroup_position_in_grid]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint UK = 4u;
  constexpr uint E = D_T / 32u;    // 2, 4, 8, 16
  constexpr uint N2 = E / 2u;      // 1, 2, 4, 8 float2 registers per head
  constexpr uint G = D_T / 64u;    // 1, 2, 4, 8 groups per row

  const uint split = tg.x * 4u + sg;
  const uint head0 = tg.y * AT_G;
  const uint b = tg.z;
  if (split >= p.nsplit || head0 >= p.Hq || b >= p.B) return;

  const uint gqa = p.Hq / p.Hkv;
  const uint hk = head0 / gqa;
  const uint Lk = p.prefix_len + p.tail_len;
  const uint k_start = (p.window_size > 0u && Lk > p.window_size) ? (Lk - p.window_size) : 0u;
  const uint k_count = Lk - k_start;
  const float qscale = p.attn_scale * LOG2E;

  const uint per = (k_count + p.nsplit - 1u) / p.nsplit;
  const uint s0 = min(k_start + split * per, Lk);
  const uint s1 = min(s0 + per, Lk);

  if (s0 >= s1 && p.nsplit > 1u) {
    if (lane == 0u) {
      #pragma unroll
      for (uint g = 0u; g < AT_G; ++g) {
        ML[(size_t(b) * p.nsplit + split) * p.Hq + head0 + g] = float2(-INFINITY, 0.0f);
      }
    }
    return;
  }

  const uint g_lane = (lane * E) >> 6u;
  float2 q[AT_G][N2];
  float2 o[AT_G][N2];
  float q_sum[AT_G];
  float m[AT_G];
  float l[AT_G];

  #pragma unroll
  for (uint g = 0u; g < AT_G; ++g) {
    device const half2* qp = (device const half2*)(Q + (size_t(b) * p.Hq + head0 + g) * D_T) + lane * N2;
    float qs = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < N2; ++j) {
      const float2 qv = float2(qp[j]) * qscale;
      q[g][j] = qv;
      qs += qv.x + qv.y;
      o[g][j] = float2(0.0f);
    }
    q_sum[g] = qs;
    m[g] = -INFINITY;
    l[g] = 0.0f;
  }

  // Helper lambda macro-style inline via loop over two contiguous segments:
  //   seg 0: shared prefix [s0 .. min(s1, p.prefix_len))
  //   seg 1: branch b tail [max(s0, p.prefix_len) .. s1)
  const uint p0 = s0;
  const uint p1 = min(s1, p.prefix_len);
  const size_t p_head_row = size_t(hk) * p.Lmax;

  for (uint kb = p0; kb < p1; kb += UK) {
    float sc[UK][AT_G];
    #pragma unroll
    for (uint i = 0u; i < UK; ++i) {
      const uint idx_lin = min(kb + i, p1 - 1u);
      const uint slot = (p.ring_mask != 0u) ? (idx_lin & p.ring_mask) : idx_lin;
      const size_t row_id = p_head_row + slot;
      const float2 sb = float2(pKsb[row_id * G + g_lane]);
      float2 kv[N2];
      if constexpr (D_T == 64u) {
        const uchar2 r = ((device const uchar2*)pKq8)[row_id * 32u + lane];
        kv[0] = float2(r);
      } else if constexpr (D_T == 128u) {
        const uchar4 r = ((device const uchar4*)pKq8)[row_id * 32u + lane];
        kv[0] = float2(r.x, r.y);
        kv[1] = float2(r.z, r.w);
      } else if constexpr (D_T == 256u) {
        const uint2 raw = ((device const uint2*)pKq8)[row_id * 32u + lane];
        const uchar4 r0 = as_type<uchar4>(raw.x);
        const uchar4 r1 = as_type<uchar4>(raw.y);
        kv[0] = float2(r0.x, r0.y);
        kv[1] = float2(r0.z, r0.w);
        kv[2] = float2(r1.x, r1.y);
        kv[3] = float2(r1.z, r1.w);
      } else {
        const uint4 raw = ((device const uint4*)pKq8)[row_id * 32u + lane];
        const uchar4 r0 = as_type<uchar4>(raw.x);
        const uchar4 r1 = as_type<uchar4>(raw.y);
        const uchar4 r2 = as_type<uchar4>(raw.z);
        const uchar4 r3 = as_type<uchar4>(raw.w);
        kv[0] = float2(r0.x, r0.y);
        kv[1] = float2(r0.z, r0.w);
        kv[2] = float2(r1.x, r1.y);
        kv[3] = float2(r1.z, r1.w);
        kv[4] = float2(r2.x, r2.y);
        kv[5] = float2(r2.z, r2.w);
        kv[6] = float2(r3.x, r3.y);
        kv[7] = float2(r3.z, r3.w);
      }
      #pragma unroll
      for (uint g = 0u; g < AT_G; ++g) {
        float dsum = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < N2; ++j) dsum += dot(q[g][j], kv[j]);
        const float lane_dot = fma(sb.x, dsum, sb.y * q_sum[g]);
        sc[i][g] = (kb + i < p1) ? simd_sum(lane_dot) : -INFINITY;
      }
    }

    #pragma unroll
    for (uint g = 0u; g < AT_G; ++g) {
      float mx = m[g];
      #pragma unroll
      for (uint i = 0u; i < UK; ++i) mx = max(mx, sc[i][g]);
      const float base = (mx == -INFINITY) ? 0.0f : mx;
      const float alpha = exp2(m[g] - base);
      m[g] = mx;
      l[g] *= alpha;
      #pragma unroll
      for (uint j = 0u; j < N2; ++j) o[g][j] *= alpha;
      #pragma unroll
      for (uint i = 0u; i < UK; ++i) {
        const float pv = exp2(sc[i][g] - base);
        sc[i][g] = pv;
        l[g] += pv;
      }
    }

    #pragma unroll
    for (uint i = 0u; i < UK; ++i) {
      const uint idx_lin = min(kb + i, p1 - 1u);
      const uint slot = (p.ring_mask != 0u) ? (idx_lin & p.ring_mask) : idx_lin;
      const size_t row_id = p_head_row + slot;
      const float2 sb = float2(pVsb[row_id * G + g_lane]);
      float2 vv[N2];
      if constexpr (D_T == 64u) {
        const uchar2 r = ((device const uchar2*)pVq8)[row_id * 32u + lane];
        vv[0] = fma(float2(r), sb.x, sb.y);
      } else if constexpr (D_T == 128u) {
        const uchar4 r = ((device const uchar4*)pVq8)[row_id * 32u + lane];
        vv[0] = fma(float2(r.x, r.y), sb.x, sb.y);
        vv[1] = fma(float2(r.z, r.w), sb.x, sb.y);
      } else if constexpr (D_T == 256u) {
        const uint2 raw = ((device const uint2*)pVq8)[row_id * 32u + lane];
        const uchar4 r0 = as_type<uchar4>(raw.x);
        const uchar4 r1 = as_type<uchar4>(raw.y);
        vv[0] = fma(float2(r0.x, r0.y), sb.x, sb.y);
        vv[1] = fma(float2(r0.z, r0.w), sb.x, sb.y);
        vv[2] = fma(float2(r1.x, r1.y), sb.x, sb.y);
        vv[3] = fma(float2(r1.z, r1.w), sb.x, sb.y);
      } else {
        const uint4 raw = ((device const uint4*)pVq8)[row_id * 32u + lane];
        const uchar4 r0 = as_type<uchar4>(raw.x);
        const uchar4 r1 = as_type<uchar4>(raw.y);
        const uchar4 r2 = as_type<uchar4>(raw.z);
        const uchar4 r3 = as_type<uchar4>(raw.w);
        vv[0] = fma(float2(r0.x, r0.y), sb.x, sb.y);
        vv[1] = fma(float2(r0.z, r0.w), sb.x, sb.y);
        vv[2] = fma(float2(r1.x, r1.y), sb.x, sb.y);
        vv[3] = fma(float2(r1.z, r1.w), sb.x, sb.y);
        vv[4] = fma(float2(r2.x, r2.y), sb.x, sb.y);
        vv[5] = fma(float2(r2.z, r2.w), sb.x, sb.y);
        vv[6] = fma(float2(r3.x, r3.y), sb.x, sb.y);
        vv[7] = fma(float2(r3.z, r3.w), sb.x, sb.y);
      }
      #pragma unroll
      for (uint g = 0u; g < AT_G; ++g) {
        const float pv = sc[i][g];
        #pragma unroll
        for (uint j = 0u; j < N2; ++j) o[g][j] = fma(pv, vv[j], o[g][j]);
      }
    }
  }

  // Segment 2: Private per-branch tail KV [max(s0, p.prefix_len) .. s1) (0 iterations on B=1 non-batch!)
  const uint t0 = max(s0, p.prefix_len);
  const uint t1 = s1;
  const size_t b_head_row = (size_t(b) * p.Hkv + hk) * p.tail_cap;

  for (uint kb = t0; kb < t1; kb += UK) {
    float sc[UK][AT_G];
    #pragma unroll
    for (uint i = 0u; i < UK; ++i) {
      const uint tail_slot = min(kb + i, t1 - 1u) - p.prefix_len;
      const size_t row_id = b_head_row + tail_slot;
      const float2 sb = float2(bKsb[row_id * G + g_lane]);
      float2 kv[N2];
      if constexpr (D_T == 64u) {
        const uchar2 r = ((device const uchar2*)bKq8)[row_id * 32u + lane];
        kv[0] = float2(r);
      } else if constexpr (D_T == 128u) {
        const uchar4 r = ((device const uchar4*)bKq8)[row_id * 32u + lane];
        kv[0] = float2(r.x, r.y);
        kv[1] = float2(r.z, r.w);
      } else if constexpr (D_T == 256u) {
        const uint2 raw = ((device const uint2*)bKq8)[row_id * 32u + lane];
        const uchar4 r0 = as_type<uchar4>(raw.x);
        const uchar4 r1 = as_type<uchar4>(raw.y);
        kv[0] = float2(r0.x, r0.y);
        kv[1] = float2(r0.z, r0.w);
        kv[2] = float2(r1.x, r1.y);
        kv[3] = float2(r1.z, r1.w);
      } else {
        const uint4 raw = ((device const uint4*)bKq8)[row_id * 32u + lane];
        const uchar4 r0 = as_type<uchar4>(raw.x);
        const uchar4 r1 = as_type<uchar4>(raw.y);
        const uchar4 r2 = as_type<uchar4>(raw.z);
        const uchar4 r3 = as_type<uchar4>(raw.w);
        kv[0] = float2(r0.x, r0.y);
        kv[1] = float2(r0.z, r0.w);
        kv[2] = float2(r1.x, r1.y);
        kv[3] = float2(r1.z, r1.w);
        kv[4] = float2(r2.x, r2.y);
        kv[5] = float2(r2.z, r2.w);
        kv[6] = float2(r3.x, r3.y);
        kv[7] = float2(r3.z, r3.w);
      }
      #pragma unroll
      for (uint g = 0u; g < AT_G; ++g) {
        float dsum = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < N2; ++j) dsum += dot(q[g][j], kv[j]);
        const float lane_dot = fma(sb.x, dsum, sb.y * q_sum[g]);
        sc[i][g] = (kb + i < t1) ? simd_sum(lane_dot) : -INFINITY;
      }
    }

    #pragma unroll
    for (uint g = 0u; g < AT_G; ++g) {
      float mx = m[g];
      #pragma unroll
      for (uint i = 0u; i < UK; ++i) mx = max(mx, sc[i][g]);
      const float base = (mx == -INFINITY) ? 0.0f : mx;
      const float alpha = exp2(m[g] - base);
      m[g] = mx;
      l[g] *= alpha;
      #pragma unroll
      for (uint j = 0u; j < N2; ++j) o[g][j] *= alpha;
      #pragma unroll
      for (uint i = 0u; i < UK; ++i) {
        const float pv = exp2(sc[i][g] - base);
        sc[i][g] = pv;
        l[g] += pv;
      }
    }

    #pragma unroll
    for (uint i = 0u; i < UK; ++i) {
      const uint tail_slot = min(kb + i, t1 - 1u) - p.prefix_len;
      const size_t row_id = b_head_row + tail_slot;
      const float2 sb = float2(bVsb[row_id * G + g_lane]);
      float2 vv[N2];
      if constexpr (D_T == 64u) {
        const uchar2 r = ((device const uchar2*)bVq8)[row_id * 32u + lane];
        vv[0] = fma(float2(r), sb.x, sb.y);
      } else if constexpr (D_T == 128u) {
        const uchar4 r = ((device const uchar4*)bVq8)[row_id * 32u + lane];
        vv[0] = fma(float2(r.x, r.y), sb.x, sb.y);
        vv[1] = fma(float2(r.z, r.w), sb.x, sb.y);
      } else if constexpr (D_T == 256u) {
        const uint2 raw = ((device const uint2*)bVq8)[row_id * 32u + lane];
        const uchar4 r0 = as_type<uchar4>(raw.x);
        const uchar4 r1 = as_type<uchar4>(raw.y);
        vv[0] = fma(float2(r0.x, r0.y), sb.x, sb.y);
        vv[1] = fma(float2(r0.z, r0.w), sb.x, sb.y);
        vv[2] = fma(float2(r1.x, r1.y), sb.x, sb.y);
        vv[3] = fma(float2(r1.z, r1.w), sb.x, sb.y);
      } else {
        const uint4 raw = ((device const uint4*)bVq8)[row_id * 32u + lane];
        const uchar4 r0 = as_type<uchar4>(raw.x);
        const uchar4 r1 = as_type<uchar4>(raw.y);
        const uchar4 r2 = as_type<uchar4>(raw.z);
        const uchar4 r3 = as_type<uchar4>(raw.w);
        vv[0] = fma(float2(r0.x, r0.y), sb.x, sb.y);
        vv[1] = fma(float2(r0.z, r0.w), sb.x, sb.y);
        vv[2] = fma(float2(r1.x, r1.y), sb.x, sb.y);
        vv[3] = fma(float2(r1.z, r1.w), sb.x, sb.y);
        vv[4] = fma(float2(r2.x, r2.y), sb.x, sb.y);
        vv[5] = fma(float2(r2.z, r2.w), sb.x, sb.y);
        vv[6] = fma(float2(r3.x, r3.y), sb.x, sb.y);
        vv[7] = fma(float2(r3.z, r3.w), sb.x, sb.y);
      }
      #pragma unroll
      for (uint g = 0u; g < AT_G; ++g) {
        const float pv = sc[i][g];
        #pragma unroll
        for (uint j = 0u; j < N2; ++j) o[g][j] = fma(pv, vv[j], o[g][j]);
      }
    }
  }

  #pragma unroll
  for (uint g = 0u; g < AT_G; ++g) {
    const uint h = head0 + g;
    const float inv_l = (l[g] > 0.0f) ? (1.0f / l[g]) : 0.0f;
    device half2* dst = (p.nsplit == 1u)
                            ? ((device half2*)(O + (size_t(b) * p.Hq + h) * D_T) + lane * N2)
                            : ((device half2*)(Op + ((size_t(b) * p.nsplit + split) * p.Hq + h) * D_T) + lane * N2);
    #pragma unroll
    for (uint j = 0u; j < N2; ++j) dst[j] = half2(o[g][j] * inv_l);
    if (p.nsplit > 1u && lane == 0u) {
      ML[(size_t(b) * p.nsplit + split) * p.Hq + h] = float2(m[g], l[g]);
    }
  }
}

// 15f. Zero-SRAM Shared-Prefix Batched FP16 FlashAttention Decode (B = 1..8, ALL D in {64, 128, 256, 512}).
//      Grid: (ceil(nsplit / 4), Hq / AT_G, B), TG: (min(nsplit, 4) * 32, 1, 1).
template <uint D_T, uint AT_G>
kernel void attn_dec_batch_f16(device const half* Q [[buffer(0)]],
                               device const half* pKc [[buffer(1)]],
                               device const half* pVc [[buffer(2)]],
                               device const half* bKc [[buffer(3)]],
                               device const half* bVc [[buffer(4)]],
                               device half* Op [[buffer(5)]],
                               device float2* ML [[buffer(6)]],
                               device half* O [[buffer(7)]],
                               constant BatchQ8Dims& p [[buffer(8)]],
                               uint3 tg [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint UK = 4u;
  constexpr uint E = D_T / 32u;
  constexpr uint N2 = E / 2u;
  constexpr uint ROW_H2 = D_T / 2u;

  const uint split = tg.x * 4u + sg;
  const uint head0 = tg.y * AT_G;
  const uint b = tg.z;
  if (split >= p.nsplit || head0 >= p.Hq || b >= p.B) return;

  const uint gqa = p.Hq / p.Hkv;
  const uint hk = head0 / gqa;
  const uint Lk = p.prefix_len + p.tail_len;
  const uint k_start = (p.window_size > 0u && Lk > p.window_size) ? (Lk - p.window_size) : 0u;
  const uint k_count = Lk - k_start;
  const float qscale = p.attn_scale * LOG2E;

  const uint per = (k_count + p.nsplit - 1u) / p.nsplit;
  const uint s0 = min(k_start + split * per, Lk);
  const uint s1 = min(s0 + per, Lk);

  if (s0 >= s1 && p.nsplit > 1u) {
    if (lane == 0u) {
      #pragma unroll
      for (uint g = 0u; g < AT_G; ++g) {
        ML[(size_t(b) * p.nsplit + split) * p.Hq + head0 + g] = float2(-INFINITY, 0.0f);
      }
    }
    return;
  }

  float2 q[AT_G][N2];
  float2 o[AT_G][N2];
  float m[AT_G];
  float l[AT_G];
  #pragma unroll
  for (uint g = 0u; g < AT_G; ++g) {
    device const half2* qp = (device const half2*)(Q + (size_t(b) * p.Hq + head0 + g) * D_T) + lane * N2;
    #pragma unroll
    for (uint j = 0u; j < N2; ++j) {
      q[g][j] = float2(qp[j]) * qscale;
      o[g][j] = float2(0.0f);
    }
    m[g] = -INFINITY;
    l[g] = 0.0f;
  }

  const uint p0 = s0;
  const uint p1 = min(s1, p.prefix_len);
  device const half2* pkp = (device const half2*)(pKc + size_t(hk) * p.Lmax * D_T) + lane * N2;
  device const half2* pvp = (device const half2*)(pVc + size_t(hk) * p.Lmax * D_T) + lane * N2;

  for (uint kb = p0; kb < p1; kb += UK) {
    float sc[UK][AT_G];
    #pragma unroll
    for (uint i = 0u; i < UK; ++i) {
      const uint idx_lin = min(kb + i, p1 - 1u);
      const uint slot = (p.ring_mask != 0u) ? (idx_lin & p.ring_mask) : idx_lin;
      device const half2* kr = pkp + size_t(slot) * ROW_H2;
      float2 kv[N2];
      #pragma unroll
      for (uint j = 0u; j < N2; ++j) kv[j] = float2(kr[j]);
      #pragma unroll
      for (uint g = 0u; g < AT_G; ++g) {
        float dsum = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < N2; ++j) dsum += dot(q[g][j], kv[j]);
        sc[i][g] = (kb + i < p1) ? simd_sum(dsum) : -INFINITY;
      }
    }
    #pragma unroll
    for (uint g = 0u; g < AT_G; ++g) {
      float mx = m[g];
      #pragma unroll
      for (uint i = 0u; i < UK; ++i) mx = max(mx, sc[i][g]);
      const float base = (mx == -INFINITY) ? 0.0f : mx;
      const float alpha = exp2(m[g] - base);
      m[g] = mx;
      l[g] *= alpha;
      #pragma unroll
      for (uint j = 0u; j < N2; ++j) o[g][j] *= alpha;
      #pragma unroll
      for (uint i = 0u; i < UK; ++i) {
        const float pv = exp2(sc[i][g] - base);
        sc[i][g] = pv;
        l[g] += pv;
      }
    }
    #pragma unroll
    for (uint i = 0u; i < UK; ++i) {
      const uint idx_lin = min(kb + i, p1 - 1u);
      const uint slot = (p.ring_mask != 0u) ? (idx_lin & p.ring_mask) : idx_lin;
      device const half2* vr = pvp + size_t(slot) * ROW_H2;
      float2 vv[N2];
      #pragma unroll
      for (uint j = 0u; j < N2; ++j) vv[j] = float2(vr[j]);
      #pragma unroll
      for (uint g = 0u; g < AT_G; ++g) {
        const float pv = sc[i][g];
        #pragma unroll
        for (uint j = 0u; j < N2; ++j) o[g][j] = fma(pv, vv[j], o[g][j]);
      }
    }
  }

  const uint t0 = max(s0, p.prefix_len);
  const uint t1 = s1;
  device const half2* bkp = (device const half2*)(bKc + (size_t(b) * p.Hkv + hk) * p.tail_cap * D_T) + lane * N2;
  device const half2* bvp = (device const half2*)(bVc + (size_t(b) * p.Hkv + hk) * p.tail_cap * D_T) + lane * N2;

  for (uint kb = t0; kb < t1; kb += UK) {
    float sc[UK][AT_G];
    #pragma unroll
    for (uint i = 0u; i < UK; ++i) {
      const uint tail_slot = min(kb + i, t1 - 1u) - p.prefix_len;
      device const half2* kr = bkp + size_t(tail_slot) * ROW_H2;
      float2 kv[N2];
      #pragma unroll
      for (uint j = 0u; j < N2; ++j) kv[j] = float2(kr[j]);
      #pragma unroll
      for (uint g = 0u; g < AT_G; ++g) {
        float dsum = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < N2; ++j) dsum += dot(q[g][j], kv[j]);
        sc[i][g] = (kb + i < t1) ? simd_sum(dsum) : -INFINITY;
      }
    }
    #pragma unroll
    for (uint g = 0u; g < AT_G; ++g) {
      float mx = m[g];
      #pragma unroll
      for (uint i = 0u; i < UK; ++i) mx = max(mx, sc[i][g]);
      const float base = (mx == -INFINITY) ? 0.0f : mx;
      const float alpha = exp2(m[g] - base);
      m[g] = mx;
      l[g] *= alpha;
      #pragma unroll
      for (uint j = 0u; j < N2; ++j) o[g][j] *= alpha;
      #pragma unroll
      for (uint i = 0u; i < UK; ++i) {
        const float pv = exp2(sc[i][g] - base);
        sc[i][g] = pv;
        l[g] += pv;
      }
    }
    #pragma unroll
    for (uint i = 0u; i < UK; ++i) {
      const uint tail_slot = min(kb + i, t1 - 1u) - p.prefix_len;
      device const half2* vr = bvp + size_t(tail_slot) * ROW_H2;
      float2 vv[N2];
      #pragma unroll
      for (uint j = 0u; j < N2; ++j) vv[j] = float2(vr[j]);
      #pragma unroll
      for (uint g = 0u; g < AT_G; ++g) {
        const float pv = sc[i][g];
        #pragma unroll
        for (uint j = 0u; j < N2; ++j) o[g][j] = fma(pv, vv[j], o[g][j]);
      }
    }
  }

  #pragma unroll
  for (uint g = 0u; g < AT_G; ++g) {
    const uint h = head0 + g;
    const float inv_l = (l[g] > 0.0f) ? (1.0f / l[g]) : 0.0f;
    device half2* dst = (p.nsplit == 1u)
                            ? ((device half2*)(O + (size_t(b) * p.Hq + h) * D_T) + lane * N2)
                            : ((device half2*)(Op + ((size_t(b) * p.nsplit + split) * p.Hq + h) * D_T) + lane * N2);
    #pragma unroll
    for (uint j = 0u; j < N2; ++j) dst[j] = half2(o[g][j] * inv_l);
    if (p.nsplit > 1u && lane == 0u) {
      ML[(size_t(b) * p.nsplit + split) * p.Hq + h] = float2(m[g], l[g]);
    }
  }
}

// 15g. 2-wave (up to 64 splits!) Batched Split-K Merge paired with attn_dec_batch_q8 & attn_dec_batch_f16.
//      Grid: (Hq, B, 1), TG: (32, 1, 1).
template <uint D_T>
kernel void attn_merge_batch(device const half* Op [[buffer(0)]],
                             device const float2* ML [[buffer(1)]],
                             device half* O [[buffer(2)]],
                             constant BatchQ8Dims& p [[buffer(3)]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint E = D_T / 32u;
  constexpr uint N2 = E / 2u;
  const uint head = tg.x;
  const uint b = tg.y;
  if (head >= p.Hq || b >= p.B) return;

  const size_t ml_b = size_t(b) * p.nsplit;
  const float2 ml0 = (lane < p.nsplit) ? ML[(ml_b + lane) * p.Hq + head] : float2(-INFINITY, 0.0f);
  const float2 ml1 = (lane + 32u < p.nsplit) ? ML[(ml_b + lane + 32u) * p.Hq + head] : float2(-INFINITY, 0.0f);
  const float mx = simd_max(max(ml0.x, ml1.x));
  const bool ok0 = (ml0.x != -INFINITY);
  const bool ok1 = (ml1.x != -INFINITY);
  const float w0 = ok0 ? (exp2(ml0.x - mx) * ml0.y) : 0.0f;
  const float w1 = ok1 ? (exp2(ml1.x - mx) * ml1.y) : 0.0f;
  const float den = simd_sum(w0 + w1);
  const float inv_den = (den > 0.0f) ? (1.0f / den) : 0.0f;

  float2 num[N2];
  #pragma unroll
  for (uint j = 0u; j < N2; ++j) num[j] = float2(0.0f);

  uint mask0 = uint(simd_vote::vote_t(simd_ballot(ok0)));
  while (mask0) {
    const uint s = ctz(mask0);
    mask0 &= mask0 - 1u;
    const float ws = simd_shuffle(w0, s);
    device const half2* op2 = (device const half2*)(Op + ((ml_b + s) * p.Hq + head) * D_T) + lane * N2;
    #pragma unroll
    for (uint j = 0u; j < N2; ++j) num[j] = fma(ws, float2(op2[j]), num[j]);
  }

  uint mask1 = uint(simd_vote::vote_t(simd_ballot(ok1)));
  while (mask1) {
    const uint s = ctz(mask1);
    mask1 &= mask1 - 1u;
    const float ws = simd_shuffle(w1, s);
    device const half2* op2 = (device const half2*)(Op + ((ml_b + s + 32u) * p.Hq + head) * D_T) + lane * N2;
    #pragma unroll
    for (uint j = 0u; j < N2; ++j) num[j] = fma(ws, float2(op2[j]), num[j]);
  }

  device half2* o2 = (device half2*)(O + (size_t(b) * p.Hq + head) * D_T) + lane * N2;
  #pragma unroll
  for (uint j = 0u; j < N2; ++j) o2[j] = half2(num[j] * inv_den);
}

#define INST_ATTN_DEC_BATCH_Q8(d, g) \
  template [[host_name("attn_dec_batch_q8_d" #d "_g" #g)]] kernel void attn_dec_batch_q8<d, g>( \
      device const half*, device const uchar*, device const half2*, \
      device const uchar*, device const half2*, device const uchar*, device const half2*, \
      device const uchar*, device const half2*, device half*, device float2*, device half*, \
      constant BatchQ8Dims&, uint3, uint, uint);

#define INST_ATTN_DEC_BATCH_F16(d, g) \
  template [[host_name("attn_dec_batch_f16_d" #d "_g" #g)]] kernel void attn_dec_batch_f16<d, g>( \
      device const half*, device const half*, device const half*, \
      device const half*, device const half*, device half*, device float2*, device half*, \
      constant BatchQ8Dims&, uint3, uint, uint);

#define INST_ATTN_MERGE_BATCH(d) \
  template [[host_name("attn_merge_batch_d" #d)]] kernel void attn_merge_batch<d>( \
      device const half*, device const float2*, device half*, constant BatchQ8Dims&, uint2, uint);

INST_ATTN_DEC_BATCH_Q8(64, 1)
INST_ATTN_DEC_BATCH_Q8(128, 1)
INST_ATTN_DEC_BATCH_Q8(128, 2)
INST_ATTN_DEC_BATCH_Q8(256, 1)
INST_ATTN_DEC_BATCH_Q8(256, 2)
INST_ATTN_DEC_BATCH_Q8(512, 1)
INST_ATTN_DEC_BATCH_Q8(512, 2)

INST_ATTN_DEC_BATCH_F16(64, 1)
INST_ATTN_DEC_BATCH_F16(128, 1)
INST_ATTN_DEC_BATCH_F16(128, 2)
INST_ATTN_DEC_BATCH_F16(256, 1)
INST_ATTN_DEC_BATCH_F16(256, 2)
INST_ATTN_DEC_BATCH_F16(512, 1)
INST_ATTN_DEC_BATCH_F16(512, 2)

INST_ATTN_MERGE_BATCH(64)
INST_ATTN_MERGE_BATCH(128)
INST_ATTN_MERGE_BATCH(256)
INST_ATTN_MERGE_BATCH(512)
