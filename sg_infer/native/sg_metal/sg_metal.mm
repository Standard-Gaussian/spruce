// sg_metal.mm — Bare-metal Objective-C++ / Metal 4 host engine for Qwen3 inference.
//
// Encodes ALL layers + lm_head + GPU argmax into ONE Metal command buffer per token,
// supports 2-deep pipelined GPU decoding completely inside C++, M=1..32 NAX speculative
// verification (causal or tree) with O(1) KV rollback, and zero-copy B8 LoRA slots.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dlfcn.h>
#include <mach/mach_time.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "sg_metal.h"

namespace {

[[noreturn]] static void die(const std::string& msg) { throw std::runtime_error(msg); }

static double now_sec() {
  static mach_timebase_info_data_t tb = [] {
    mach_timebase_info_data_t t;
    mach_timebase_info(&t);
    return t;
  }();
  return double(mach_absolute_time()) * double(tb.numer) / double(tb.denom) * 1e-9;
}

static void write_err(const std::exception& x, char* err, size_t err_len) {
  if (err && err_len > 0) snprintf(err, err_len, "%s", x.what());
}

static size_t align_up(size_t v, size_t a) { return (v + a - 1) / a * a; }

struct Dims {
  uint32_t H;
  uint32_t N;
  uint32_t K;
  uint32_t M;
  uint32_t pos0;
  uint32_t Lmax;
  uint32_t Hq;
  uint32_t Hkv;
  uint32_t D;
  float eps;
  uint32_t nsplit;
  uint32_t verify;
  uint32_t tree;
  uint32_t xn;
  uint32_t out_off;
  uint32_t extra;
  uint32_t pfN;
  uint32_t pfT;
  uint32_t window_size;
  uint32_t ring_mask;
};

struct MoeDims {
  uint32_t H;
  uint32_t I;
  uint32_t E;
  uint32_t K;
  uint32_t M;
  uint32_t gs;
  uint32_t softmax_mode;
  uint32_t norm_topk_prob;
  uint32_t has_router_norm;
  uint32_t has_expert_scale;
  float router_eps;
  uint32_t max_buckets;
};

struct KiviDims {
  uint32_t Hq;
  uint32_t Hkv;
  uint32_t D;
  uint32_t M;
  uint32_t pos0;
  uint32_t n_sinks;
  uint32_t S_cap;
  uint32_t M_cap;
  uint32_t T_cap;
  uint32_t R_cap;
  uint32_t n_blocks;
  uint32_t bulk_end;
  uint32_t res_len;
  uint32_t n_sinks_cur;
  uint32_t num_q_splits;
  uint32_t num_total_splits;
  uint32_t M_pad;
  uint32_t window_size;
  uint32_t verify;
  uint32_t tree;
  uint32_t extra0;
  uint32_t extra1;
  float eps;
  uint32_t qkv_stride;
};

struct DeltaNetDims {
  uint32_t H;
  uint32_t Hk;
  uint32_t Hv;
  uint32_t Dk;
  uint32_t Dv;
  uint32_t conv_dim;
  uint32_t conv_k;
  uint32_t M;
  uint32_t state_fp16;
  uint32_t qkv_is_f32;
  uint32_t out_is_f32;
  uint32_t ab_precomp;
  float eps;
};

struct DeltaNetSnapPlan {
  uint32_t n_periodic;
  int32_t  snap_m1_slot;
  int32_t  snap_end_slot;
  uint32_t M_cw;
  uint32_t periodic_m[12];
  uint32_t periodic_slot[12];
  uint64_t slot_stride_bytes;
  uint64_t layer_conv_off;
  uint64_t layer_ssm_off;
};

struct DeltaNetSnapSlot {
  bool valid = false;
  int pos = -1;
};

struct PleDims {
  uint32_t H;
  uint32_t P;
  uint32_t M;
  uint32_t tok_off;
  uint32_t has_gate;
  uint32_t has_norm;
  uint32_t use_embed_table;
  float eps;
};

struct GenAttnDims {
  uint32_t Hq;
  uint32_t Hkv;
  uint32_t D;
  uint32_t M;
  uint32_t pos0;
  uint32_t Lmax;
  uint32_t qkv_stride;
  uint32_t rotary_dim;
  uint32_t nsplit;
  uint32_t window_size;
  uint32_t flags;
  uint32_t gate_off;
  float eps;
  float attn_scale;
  uint32_t n_sinks;
  uint32_t S_cap;
  uint32_t M_cap;
  uint32_t T_cap;
  uint32_t R_cap;
  uint32_t n_blocks;
  uint32_t bulk_end;
  uint32_t res_len;
  uint32_t n_sinks_cur;
  uint32_t num_q_splits;
  uint32_t num_total_splits;
  uint32_t M_pad;
  uint32_t extra0;
  uint32_t extra1;
  uint32_t ring_mask;
};

struct ModelExtras {
  float embed_scale = 1.0f;
  float final_logit_softcap = 0.0f;
  bool default_has_qk_norm = true;
  int default_rotary_dim = 0;
  float default_attn_scale = 0.0f;
  bool default_has_q_gate = false;
};

struct LayerAttnState {
  int head_dim = 128;
  int num_kv_heads = 0;
  float rope_theta = 1000000.0f;
  int rotary_dim = 128;
  bool rope_proportional = false;
  float rope_factor = 1.0f;
  float attn_scale = 0.0f;
  bool has_qk_norm = true;
  bool has_v_norm = false;
  bool k_eq_v = false;
  bool has_q_gate = false;
  bool use_gen_path = false;
  id<MTLBuffer> inv_freq_buf = nil;
};

struct Gemma4NormsState {
  bool has_post_attn_norm = false;
  bool has_pre_ff_norm_2 = false;
  bool has_post_ff_norm_1 = false;
  bool has_post_ff_norm_2 = false;
  bool has_post_ff_norm = false;
  bool router_on_unnormed_h = false;
  id<MTLBuffer> post_attn_norm = nil;
  id<MTLBuffer> pre_ff_norm_2 = nil;
  id<MTLBuffer> post_ff_norm_1 = nil;
  id<MTLBuffer> post_ff_norm_2 = nil;
  id<MTLBuffer> post_ff_norm = nil;
};

static inline float f16_bits_to_f32(uint16_t bits) {
  __fp16 h;
  memcpy(&h, &bits, sizeof(bits));
  return float(h);
}

static inline uint16_t f32_to_f16_bits(float v) {
  __fp16 h = __fp16(v);
  uint16_t bits;
  memcpy(&bits, &h, sizeof(bits));
  return bits;
}

constexpr int VMAX = 32;
constexpr int HC = 256;

struct SQ8ScreenDims {
  uint32_t V;
  uint32_t K;
  uint32_t M;
  uint32_t B_ch;
  uint32_t B_eff;
  uint32_t p_rank;
  uint32_t nch;
  float cert_m;
};

struct BatchQ8Dims {
  uint32_t Hq;
  uint32_t Hkv;
  uint32_t D;
  uint32_t B;
  uint32_t pos0;
  uint32_t prefix_len;
  uint32_t tail_len;
  uint32_t tail_pos;
  uint32_t Lmax;
  uint32_t tail_cap;
  uint32_t qkv_stride;
  uint32_t rotary_dim;
  uint32_t nsplit;
  uint32_t window_size;
  uint32_t ring_mask;
  uint32_t flags;
  float eps;
  float attn_scale;
  uint32_t deq_start;
  uint32_t deq_valid_end;
  uint32_t deq_count;
  uint32_t _pad;
};

constexpr int BMAX = 8;
constexpr int DEC_SPLIT_BATCH = 32;
constexpr int MAX_SPLIT = 32;
constexpr int DEC_SPLIT = 32;
constexpr int DEC_SPLIT_GEN = 64;
constexpr int KIVI_MAX_SPLIT = 32;
constexpr int KIVI_GK = 64;
constexpr int SG_DN_SNAP_INTERVAL = 256;
constexpr int SG_DN_SNAP_MAX = 12;

struct WeightSlice {
  size_t wt_off = 0;      // offset in unified tile-major wt_buf (1152 B/tile for Q4, 2176 B/tile for Q8)
  int N = 0;
  int K = 0;
  int bits = 4;           // 4 (Q4_0/Q4_AFFINE) or 8 (Q8_AFFINE gs=64)
};

struct MoeLayerState {
  bool present = false;
  int num_experts = 0;
  int top_k = 0;
  int moe_inter = 0;
  int group_size = 64;
  int activation_type = SG_ACT_SWIGLU;
  int softmax_mode = SG_MOE_SOFTMAX_POST_TOPK;
  int norm_topk_prob = 1;
  float router_norm_eps = 1e-6f;
  bool has_router_norm = false;
  bool has_expert_scale = false;
  bool has_shared_mlp = false;
  bool has_shared_gate = false;
  int shared_inter = 0;
  uint64_t active_bytes = 0;

  id<MTLBuffer> router_w = nil;
  id<MTLBuffer> router_w_f32 = nil;
  id<MTLBuffer> router_norm_w = nil;
  id<MTLBuffer> per_expert_scale = nil;

  id<MTLBuffer> w_gate = nil;
  id<MTLBuffer> s_gate = nil;
  id<MTLBuffer> b_gate = nil;
  id<MTLBuffer> w_up = nil;
  id<MTLBuffer> s_up = nil;
  id<MTLBuffer> b_up = nil;
  id<MTLBuffer> w_down = nil;
  id<MTLBuffer> s_down = nil;
  id<MTLBuffer> b_down = nil;

  // Optional parallel shared dense MLP (unified tile-major Q4_AFFINE gs=64)
  id<MTLBuffer> shared_wt = nil;
  id<MTLBuffer> shared_gate_w = nil;
  WeightSlice shared_gate_up{};
  WeightSlice shared_down{};
};

struct DeltaNetLayerState {
  bool present = false;
  int Hk = 0;
  int Hv = 0;
  int Dk = 128;
  int Dv = 128;
  int conv_dim = 0;
  int conv_k = 4;
  int state_fp16 = 0;
  float norm_eps = 1e-6f;
  uint64_t active_bytes = 0;

  id<MTLBuffer> wt = nil;
  WeightSlice qkv_w{};
  WeightSlice z_w{};
  WeightSlice out_w{};

  id<MTLBuffer> ab_w = nil;
  id<MTLBuffer> a_log = nil;
  id<MTLBuffer> dt_bias = nil;
  id<MTLBuffer> conv_w = nil;
  id<MTLBuffer> norm_w = nil;

  id<MTLBuffer> conv_state = nil;  // [conv_k - 1, conv_dim] fp32
  id<MTLBuffer> ssm_state = nil;   // [Hv, Dv, Dk] fp32 or fp16
};

struct Gemma4LayerState {
  float layer_scalar = 1.0f;
  bool has_layer_scalar = false;
  int shared_kv_from_layer = -1;
  bool q_only_proj = false;

  bool has_ple = false;
  int ple_dim = 0;
  bool ple_has_gate = false;
  bool ple_has_norm = false;
  bool ple_has_embed = false;
  bool ple_has_runtime_in = false;
  float ple_norm_eps = 1e-6f;
  id<MTLBuffer> ple_gate_w = nil;
  id<MTLBuffer> ple_proj_w = nil;
  id<MTLBuffer> ple_norm_w = nil;
  id<MTLBuffer> ple_embed = nil;
  id<MTLBuffer> ple_runtime_in = nil;
};

struct LayerSlices {
  size_t input_norm_off = 0;
  size_t post_norm_off = 0;
  size_t q_norm_off = 0;
  size_t k_norm_off = 0;
  bool has_dense_mlp = false;
  int layer_type = SG_LAYER_ATTENTION;
  int kv_slot = -1;
  WeightSlice qkv;
  WeightSlice o_proj;
  WeightSlice gate_up;
  WeightSlice down_proj;
  MoeLayerState moe;
  DeltaNetLayerState deltanet;
  Gemma4LayerState gemma4;
  LayerAttnState attn;
  Gemma4NormsState g4_norms;
};

struct LoraSlotEntry {
  bool present = false;
  int rank = 0;
  int d_in = 0;
  int d_out = 0;
  float scale = 0.0f;
  id<MTLBuffer> buf_a = nil;
  id<MTLBuffer> buf_b = nil;
};

struct EngineImpl {
  sg_model_config cfg{};
  id<MTLDevice> dev = nil;
  id<MTLCommandQueue> queue = nil;
  std::map<std::string, id<MTLComputePipelineState>> pso;

  // Weight buffers (populated in load_weights / streaming load)
  id<MTLBuffer> norms_buf = nil;   // all 1D fp16 norms
  id<MTLBuffer> embed_f16 = nil;   // [V, H] fp16 (only when head_mode==SCREEN_FP16 or use_q4_embed==0)
  id<MTLBuffer> head_err = nil;    // [V] fp16 Cauchy-Schwarz error bounds
  id<MTLBuffer> wt_buf = nil;      // MTLStorageModePrivate unified 1152-byte tile-major Q4 (serves ALL kernels!)
  size_t final_norm_off = 0;
  WeightSlice head_w;

  // In-place BP-Q4 Screened Exact Q8 lm_head buffers (allocated ONLY when head_mode==SG_HEAD_SCREEN_Q8)
  id<MTLBuffer> sq8_qlo_buf = nil;        // [V, H/2] uint8 packed low nibbles (0 extra weight RAM!)
  id<MTLBuffer> sq8_err_buf = nil;        // [V, B_eff] fp16 strictly upward-rounded bounds
  id<MTLBuffer> sq8_block_ids_buf = nil;  // [H] uint32 channel -> block id
  id<MTLBuffer> sq8_pca_qt_buf = nil;     // optional [p_rank, H] fp32 transposed Q^T (coalesced!)
  id<MTLBuffer> sq8_pca_wq_buf = nil;     // optional [V, p_rank] fp16 exact W @ Q
  id<MTLBuffer> sq8_xperp_buf = nil;      // [VMAX, H] fp16 scratch
  id<MTLBuffer> sq8_c_buf = nil;          // [VMAX, 128] fp32 scratch
  id<MTLBuffer> sq8_xbn_buf = nil;        // [VMAX, 16] fp32 scratch
  id<MTLBuffer> sq8_lo_buf = nil;         // [VMAX, ceil(V/256) * 6] fp32 scratch
  id<MTLBuffer> sq8_hb_buf = nil;         // [VMAX] fp32 scratch
  int sq8_num_blocks = 0;
  int sq8_num_err_cols = 0;
  int sq8_pca_rank = 0;
  float sq8_cert_margin = 0.0f;
  size_t sq8_screen_active_extra_bytes = 0;
  bool sq8_ready = false;
  std::vector<LayerSlices> layers;
  std::vector<int32_t> layer_windows;
  bool weights_loaded = false;

  // Streaming per-layer load temporary state (freed immediately in end_load!)
  id<MTLBuffer> load_stage_q4 = nil;
  id<MTLBuffer> load_stage_sb = nil;
  size_t load_tot_wt = 0;
  size_t load_norm_off = 0;
  bool load_in_progress = false;

  // Precomputed RoPE inv_freq [D/2] float32
  id<MTLBuffer> inv_freq_buf = nil;

  // Multi-architecture model extras & max attention geometry across layers
  ModelExtras extras{};
  int max_attn_d = 128;
  int max_attn_hkv = 1;
  size_t max_qkv_stride = 0;

  // Dynamic KV cache (FP16, KIVI Q4, or SG_KV_Q8); allocates ONLY num_kv_layers (0 for DeltaNet & shared-KV!)
  int num_kv_layers = 0;
  int alloc_kv_layers = 0;
  id<MTLBuffer> kvK = nil;
  id<MTLBuffer> kvV = nil;
  size_t kv_layer_bytes = 0;
  std::vector<int> kv_slot_hkv;
  std::vector<int> kv_slot_d;
  std::vector<int> kv_slot_win;
  std::vector<int> kv_slot_ring_cap;
  std::vector<int> kv_slot_lmax;
  std::vector<size_t> kv_slot_off;
  std::vector<size_t> kv_slot_bytes;
  std::vector<int> alloc_slot_hkv;
  std::vector<int> alloc_slot_d;
  std::vector<int> alloc_slot_ring_cap;
  size_t kv_total_half_bytes = 0;
  int kv_len = 0;
  int kv_high_water = 0;
  int kv_cap = 0;
  int Lmax = 0;
  std::vector<int32_t> engine_eos_ids;

  // Native per-layer heterogeneous rotating group-64 affine Q8 KV cache (SG_KV_Q8 = 2)
  id<MTLBuffer> kvK_q8 = nil;
  id<MTLBuffer> kvK_sb = nil;
  id<MTLBuffer> kvV_q8 = nil;
  id<MTLBuffer> kvV_sb = nil;
  id<MTLBuffer> q8_tmp_K = nil;   // single-layer reused FP16 scratch for M>1 NAX prefill/verify
  id<MTLBuffer> q8_tmp_V = nil;
  std::vector<size_t> kv_q8_slot_off;
  std::vector<size_t> kv_q8_sb_slot_off;
  std::vector<size_t> kv_q8_slot_bytes;
  std::vector<size_t> kv_q8_sb_slot_bytes;
  size_t kv_q8_total_bytes = 0;
  size_t kv_q8_sb_total_bytes = 0;

  // Zero-copy shared-prefix batched decode (B = 1..8) private per-branch tail KV state
  bool batch_active = false;
  int batch_size = 0;
  int batch_prefix_len = 0;
  int batch_max_branch_tokens = 0;
  int batch_tail_cap = 0;
  int batch_step = 0;
  id<MTLBuffer> b_kvK_q8 = nil;
  id<MTLBuffer> b_kvK_sb = nil;
  id<MTLBuffer> b_kvV_q8 = nil;
  id<MTLBuffer> b_kvV_sb = nil;
  id<MTLBuffer> b_kvK_f16 = nil;
  id<MTLBuffer> b_kvV_f16 = nil;
  std::vector<size_t> b_kv_slot_off;
  std::vector<size_t> b_kv_branch_stride;
  std::vector<size_t> b_kv_sb_slot_off;
  std::vector<size_t> b_kv_sb_branch_stride;
  size_t b_kv_bytes = 0;

  // Lazy Gemma-4 4-norm / 6-norm FP32 scratch buffers
  id<MTLBuffer> g4_tmp1_buf = nil;
  id<MTLBuffer> g4_tmp2_buf = nil;

  // Native Metal 4 KIVI Q4 KV cache state (allocated ONLY when cfg.kv_mode == SG_KV_KIVI_Q4)
  int kivi_n_sinks = 4;
  int kivi_S_cap = 4;
  int kivi_R_win = 64;
  int kivi_R_cap = 192;
  int kivi_M_cap = 0;
  int kivi_T_cap = 0;
  int kivi_n_blocks = 0;
  int kivi_res_valid_start = 4;
  size_t kivi_kw_layer_bytes = 0;
  size_t kivi_ksb_layer_bytes = 0;
  size_t kivi_vw_layer_bytes = 0;
  size_t kivi_vsb_layer_bytes = 0;
  size_t kivi_sink_layer_bytes = 0;
  size_t kivi_res_layer_bytes = 0;
  id<MTLBuffer> kivi_kw = nil;
  id<MTLBuffer> kivi_ksb = nil;
  id<MTLBuffer> kivi_vw = nil;
  id<MTLBuffer> kivi_vsb = nil;
  id<MTLBuffer> kivi_sink_k = nil;
  id<MTLBuffer> kivi_sink_v = nil;
  id<MTLBuffer> kivi_res_k = nil;
  id<MTLBuffer> kivi_res_v = nil;
  // Single-layer temporary FP16 chunk scratch (lazy, NOT counted in kv_bytes!)
  id<MTLBuffer> kivi_chunk_k = nil;
  id<MTLBuffer> kivi_chunk_v = nil;

  // Gated DeltaNet lazy scratch buffers (allocated ONLY if a DeltaNet layer is attached)
  id<MTLBuffer> dn_qkv_buf = nil;
  id<MTLBuffer> dn_conv_out_buf = nil;
  id<MTLBuffer> dn_z_buf = nil;
  id<MTLBuffer> dn_ab_buf = nil;
  id<MTLBuffer> dn_out_buf = nil;
  size_t dn_cap_conv_elems = 0;
  size_t dn_cap_val_elems = 0;
  size_t dn_cap_ab_elems = 0;

  // Chunkwise WY NAX DeltaNet prefill scratch (Private, lazy on M >= 32)
  id<MTLBuffer> dn_cw_w = nil;
  id<MTLBuffer> dn_cw_u = nil;
  id<MTLBuffer> dn_cw_q = nil;
  id<MTLBuffer> dn_cw_k = nil;
  id<MTLBuffer> dn_cw_m = nil;
  id<MTLBuffer> dn_cw_gend = nil;
  id<MTLBuffer> dn_cw_o = nil;
  size_t dn_cw_cap_chunks = 0;
  int dn_cw_cap_hv = 0;
  int dn_cw_cap_dk = 0;
  int dn_cw_cap_dv = 0;

  // DeltaNet GPU prefix-cache snapshot ring (MTLStorageModePrivate, lazy grow up to SG_DN_SNAP_MAX)
  id<MTLBuffer> dn_snap_pool = nil;
  int dn_snap_cap = 0;
  std::vector<DeltaNetSnapSlot> dn_snaps;
  std::vector<int> dn_layer_indices;
  std::vector<size_t> dn_layer_conv_off;
  std::vector<size_t> dn_layer_ssm_off;
  size_t dn_snap_total_bytes = 0;

  // Gemma-4 PLE lazy scratch buffers (allocated ONLY if a PLE layer is attached)
  id<MTLBuffer> ple_mid_buf = nil;
  id<MTLBuffer> ple_tmp_h_buf = nil;
  size_t ple_cap_mid_elems = 0;

  // Activation scratch buffers
  id<MTLBuffer> h_buf = nil;       // [R, H] fp32 residual
  id<MTLBuffer> x_buf = nil;       // [R, H] fp16 normed input
  id<MTLBuffer> qkv_buf = nil;     // [R, (Hq + 2*Hkv)*D] fp16
  id<MTLBuffer> Q_buf = nil;       // [max(R*Hq, Hkv*G4*VMAX), D] fp16
  id<MTLBuffer> att_buf = nil;     // [R, Hq*D] fp16
  id<MTLBuffer> ff_buf = nil;      // [R, I] fp16
  id<MTLBuffer> Op_buf = nil;      // split-K attention partials (grows lazily for verify M>1)
  id<MTLBuffer> ML_buf = nil;      // split-K attention (m, l) (grows lazily for verify M>1)
  id<MTLBuffer> xnorm_buf = nil;   // [R] fp32 ||x||_2
  id<MTLBuffer> logits_buf = nil;  // lazy [rows, V] fp32 (0 B when q4_argmax without return_logits!)
  id<MTLBuffer> part_buf = nil;    // lazy [rows, ceil(V/32)] float2
  id<MTLBuffer> lo_buf = nil;      // lazy [VMAX, ceil(V/32)] float4 (SCREEN_FP16 only)
  id<MTLBuffer> hb_buf = nil;      // lazy [VMAX] float2 (SCREEN_FP16 only)
  id<MTLBuffer> tok_buf = nil;     // [max_seq_len + 64] int32 (shared for zero-copy pipelining)
  id<MTLBuffer> vout_buf = nil;    // [VMAX] int32
  id<MTLBuffer> vmargin_buf = nil; // [VMAX] float32 (top-2 chunk margin per verify row)
  id<MTLBuffer> tr_buf = nil;      // [3 * VMAX] int32
  id<MTLBuffer> lora_tmp = nil;    // lazy [R, 64] fp32 (allocated on first register_lora)
  id<MTLBuffer> pf_sink = nil;     // 16-byte dummy sink
  int logits_buf_rows = 0;
  int part_buf_rows = 0;
  bool verify_attn_bufs_ready = false;

  // Optional multi-layer hidden-state tap capture (e.g. DFlash-2; 0 B when disabled!)
  bool tap_enabled = false;
  bool tap_include_final_norm = false;
  std::vector<int> tap_layer_slot;
  int tap_n_taps = 0;
  int tap_cap_tokens = 0;
  int tap_window_cap = 0;
  int tap_captured_tokens = 0;
  id<MTLBuffer> tap_buf = nil;       // [tap_cap_tokens, tap_n_taps * H] fp16 shared
  id<MTLBuffer> emb_q_tok = nil;     // tiny lazy scratch for sg_engine_lookup_embed
  id<MTLBuffer> emb_q_f32 = nil;
  id<MTLBuffer> emb_q_f16 = nil;
  int emb_q_cap = 0;

  // Sparse MoE scratch buffers (allocated lazily on first sg_layer_set_moe_weights)
  id<MTLBuffer> moe_dummy_f32 = nil;
  id<MTLBuffer> moe_ids_buf = nil;
  id<MTLBuffer> moe_wts_buf = nil;
  id<MTLBuffer> moe_mid_buf = nil;
  id<MTLBuffer> moe_b_expert = nil;
  id<MTLBuffer> moe_b_start = nil;
  id<MTLBuffer> moe_b_count = nil;
  id<MTLBuffer> moe_b_meta = nil;
  id<MTLBuffer> moe_s_tok = nil;
  id<MTLBuffer> moe_s_slot = nil;
  id<MTLBuffer> moe_s_wt = nil;
  id<MTLBuffer> moe_t_expert = nil;
  id<MTLBuffer> moe_t_start = nil;
  id<MTLBuffer> moe_t_count = nil;
  id<MTLBuffer> moe_io_buf = nil;
  id<MTLBuffer> moe_shared_ff = nil;
  id<MTLBuffer> moe_shared_out = nil;
  size_t moe_cap_slots = 0;
  size_t moe_cap_tiles = 0;
  size_t moe_cap_mid_elems = 0;
  size_t moe_cap_io_elems = 0;
  size_t moe_cap_shared_ff_elems = 0;
  size_t alloc_R = 64;

  // Zero-copy B8 LoRA slots: [slot][layer][proj]
  int active_slot = SG_ADAPTER_NONE;
  std::vector<std::vector<LoraSlotEntry>> lora_slots[SG_ADAPTER_MAX_SLOTS];

  // Telemetry
  uint64_t active_decode_bytes = 0;
  uint64_t total_vram_bytes = 0;
  uint64_t kv_bytes = 0;
  double last_prefill_ms = 0.0;
  double last_decode_ms = 0.0;
  double last_gpu_decode_ms = 0.0;
  double last_verify_ms = 0.0;
  bool supports_nax = false;

  id<MTLBuffer> alloc_shared(size_t bytes) {
    const size_t sz = std::max<size_t>(bytes, 16);
    id<MTLBuffer> b = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
    if (!b) die("Metal shared buffer allocation failed (" + std::to_string(sz) + " bytes)");
    memset(b.contents, 0, sz);
    total_vram_bytes += size_t(b.length);
    return b;
  }

  id<MTLBuffer> alloc_private(size_t bytes) {
    const size_t sz = std::max<size_t>(bytes, 16);
    id<MTLBuffer> b = [dev newBufferWithLength:sz options:MTLResourceStorageModePrivate];
    if (!b) die("Metal private buffer allocation failed (" + std::to_string(sz) + " bytes)");
    total_vram_bytes += size_t(b.length);
    return b;
  }

  void free_tracked_buf(__strong id<MTLBuffer>& b) {
    if (b) {
      const size_t len = size_t(b.length);
      total_vram_bytes = (total_vram_bytes >= len) ? (total_vram_bytes - len) : 0;
      b = nil;
    }
  }

  int kivi_canonical_blocks(int len) const {
    if (len <= kivi_n_sinks) return 0;
    const int unq = len - kivi_n_sinks;
    return (unq >= kivi_R_win + KIVI_GK) ? ((unq - kivi_R_win) / KIVI_GK) : 0;
  }

  void free_batch_kv_buffers() {
    free_tracked_buf(b_kvK_q8);
    free_tracked_buf(b_kvK_sb);
    free_tracked_buf(b_kvV_q8);
    free_tracked_buf(b_kvV_sb);
    free_tracked_buf(b_kvK_f16);
    free_tracked_buf(b_kvV_f16);
    b_kv_slot_off.clear();
    b_kv_branch_stride.clear();
    b_kv_sb_slot_off.clear();
    b_kv_sb_branch_stride.clear();
    if (kv_bytes >= b_kv_bytes) kv_bytes -= b_kv_bytes;
    else kv_bytes = 0;
    b_kv_bytes = 0;
    batch_active = false;
    batch_size = 0;
    batch_prefix_len = 0;
    batch_max_branch_tokens = 0;
    batch_tail_cap = 0;
    batch_step = 0;
  }

  void free_all_kv_buffers() {
    free_batch_kv_buffers();
    free_tracked_buf(kvK);
    free_tracked_buf(kvV);
    free_tracked_buf(kvK_q8);
    free_tracked_buf(kvK_sb);
    free_tracked_buf(kvV_q8);
    free_tracked_buf(kvV_sb);
    free_tracked_buf(q8_tmp_K);
    free_tracked_buf(q8_tmp_V);
    free_tracked_buf(kivi_kw);
    free_tracked_buf(kivi_ksb);
    free_tracked_buf(kivi_vw);
    free_tracked_buf(kivi_vsb);
    free_tracked_buf(kivi_sink_k);
    free_tracked_buf(kivi_sink_v);
    free_tracked_buf(kivi_res_k);
    free_tracked_buf(kivi_res_v);
    kv_bytes = 0;
    kv_cap = 0;
    Lmax = 0;
    kv_high_water = 0;
    kivi_M_cap = 0;
    kivi_T_cap = 0;
    alloc_kv_layers = 0;
    alloc_slot_hkv.clear();
    alloc_slot_d.clear();
    alloc_slot_ring_cap.clear();
    kv_slot_lmax.clear();
    kv_slot_off.clear();
    kv_slot_bytes.clear();
    kv_q8_slot_off.clear();
    kv_q8_sb_slot_off.clear();
    kv_q8_slot_bytes.clear();
    kv_q8_sb_slot_bytes.clear();
    kv_total_half_bytes = 0;
    kv_q8_total_bytes = 0;
    kv_q8_sb_total_bytes = 0;
  }

  bool is_eos_token(int32_t tok, int32_t call_eos_id) const {
    if (call_eos_id >= 0 && tok == call_eos_id) return true;
    for (int32_t eid : engine_eos_ids) {
      if (eid >= 0 && tok == eid) return true;
    }
    return false;
  }

  int slot_lmax_for(int kv_slot) const {
    if (kv_slot >= 0 && size_t(kv_slot) < kv_slot_lmax.size()) {
      return kv_slot_lmax[size_t(kv_slot)];
    }
    return Lmax;
  }

  uint32_t slot_ring_mask_for(int kv_slot) const {
    if (kv_slot >= 0 &&
        size_t(kv_slot) < kv_slot_ring_cap.size() &&
        size_t(kv_slot) < kv_slot_lmax.size()) {
      const int rcap = kv_slot_ring_cap[size_t(kv_slot)];
      if (rcap > 0 && kv_slot_lmax[size_t(kv_slot)] == rcap) {
        return uint32_t(rcap - 1);
      }
    }
    return 0u;
  }

  int max_prefill_chunk() const {
    int ch = std::max<int>(cfg.max_batch_tokens, 64);
    for (size_t s = 0; s < kv_slot_ring_cap.size(); ++s) {
      const int rcap = kv_slot_ring_cap[s];
      const int w = (s < kv_slot_win.size()) ? kv_slot_win[s] : 0;
      if (rcap > 0 && w > 0 && rcap > w) {
        ch = std::min<int>(ch, rcap - w);
      }
    }
    return std::max<int>(ch, 1);
  }

  void recompute_layer_attn_flags(LayerAttnState& st) const {
    const int gqa = cfg.num_heads / std::max(1, st.num_kv_heads);
    const float def_sc = 1.0f / std::sqrt(float(st.head_dim));
    st.use_gen_path = (st.head_dim != 128) ||
                      (gqa != 1 && gqa != 2 && gqa != 4 && gqa != 8) ||
                      (!st.has_qk_norm) || st.has_v_norm || st.k_eq_v || st.has_q_gate ||
                      (st.rotary_dim != 128) || st.rope_proportional ||
                      (std::fabs(st.attn_scale - def_sc) > 1e-6f) ||
                      (st.inv_freq_buf != nil);
  }

  void recompute_max_attn_geometry() {
    int md = cfg.head_dim;
    int mhkv = cfg.num_kv_heads;
    size_t mstr = size_t(cfg.num_heads + 2 * cfg.num_kv_heads) * size_t(cfg.head_dim);
    for (const auto& ly : layers) {
      if (ly.layer_type == SG_LAYER_DELTANET) continue;
      md = std::max(md, ly.attn.head_dim);
      mhkv = std::max(mhkv, ly.attn.num_kv_heads);
      const size_t qn = size_t(cfg.num_heads) * size_t(ly.attn.head_dim);
      const size_t kvn = size_t(ly.attn.num_kv_heads) * size_t(ly.attn.head_dim);
      const size_t qkv_n = qn + (ly.attn.k_eq_v ? kvn : 2 * kvn) + (ly.attn.has_q_gate ? qn : 0);
      mstr = std::max(mstr, qkv_n);
    }
    const bool grew = (md > max_attn_d) || (mstr > max_qkv_stride);
    max_attn_d = md;
    max_attn_hkv = mhkv;
    max_qkv_stride = mstr;
    if (grew && h_buf) {
      const size_t prev_R = alloc_R;
      alloc_R = 0;
      ensure_batch_scratch(int(prev_R));
      const size_t dec_splits = (cfg.kv_mode == SG_KV_KIVI_Q4) ? size_t(KIVI_MAX_SPLIT) : size_t(DEC_SPLIT);
      const size_t need_op = std::max(
          dec_splits * size_t(cfg.num_heads) * size_t(max_attn_d) * 4,
          size_t(DEC_SPLIT_GEN) * size_t(cfg.num_heads) * size_t(max_attn_d) * 2);
      const size_t need_ml = size_t(DEC_SPLIT_GEN) * size_t(cfg.num_heads) * 8;
      if (!Op_buf || size_t(Op_buf.length) < need_op) {
        free_tracked_buf(Op_buf);
        Op_buf = alloc_private(need_op);
        verify_attn_bufs_ready = false;
      }
      if (!ML_buf || size_t(ML_buf.length) < need_ml) {
        free_tracked_buf(ML_buf);
        ML_buf = alloc_private(need_ml);
        verify_attn_bufs_ready = false;
      }
    }
  }

  void ensure_g4_norm_scratch(bool need_tmp2) {
    const size_t bytes = alloc_R * size_t(cfg.hidden_size) * sizeof(float);
    if (!g4_tmp1_buf || size_t(g4_tmp1_buf.length) < bytes) {
      free_tracked_buf(g4_tmp1_buf);
      g4_tmp1_buf = alloc_private(bytes);
    }
    if (need_tmp2 && (!g4_tmp2_buf || size_t(g4_tmp2_buf.length) < bytes)) {
      free_tracked_buf(g4_tmp2_buf);
      g4_tmp2_buf = alloc_private(bytes);
    }
  }

  id<MTLBuffer> build_inv_freq_buf(int head_dim, int rotary_dim, float theta,
                                   bool proportional, float factor,
                                   const float* custom_inv_freq) {
    const int half_d = head_dim / 2;
    id<MTLBuffer> buf = alloc_shared(size_t(half_d) * sizeof(float));
    float* p = (float*)buf.contents;
    if (custom_inv_freq) {
      memcpy(p, custom_inv_freq, size_t(half_d) * sizeof(float));
      return buf;
    }
    const double fac = (factor > 0.0f) ? double(factor) : 1.0;
    if (proportional) {
      const int half_rot = std::clamp(rotary_dim / 2, 0, half_d);
      for (int i = 0; i < half_d; ++i) {
        if (i < half_rot) {
          p[i] = float(1.0 / (fac * std::pow(double(theta), double(2 * i) / double(head_dim))));
        } else {
          p[i] = 0.0f;
        }
      }
    } else {
      const int eff_rot = (rotary_dim > 0) ? rotary_dim : head_dim;
      const int half_rot = std::clamp(eff_rot / 2, 0, half_d);
      for (int i = 0; i < half_d; ++i) {
        if (i < half_rot) {
          p[i] = float(1.0 / (fac * std::pow(double(theta), double(2 * i) / double(eff_rot))));
        } else {
          p[i] = 0.0f;
        }
      }
    }
    return buf;
  }

  void rebuild_kv_topology() {
    const int L = cfg.num_layers;
    int next_slot = 0;
    kv_slot_hkv.clear();
    kv_slot_d.clear();
    kv_slot_win.clear();
    for (int l = 0; l < L; ++l) {
      LayerSlices& ly = layers[size_t(l)];
      const int lwin = (size_t(l) < layer_windows.size()) ? layer_windows[size_t(l)] : 0;
      if (ly.layer_type == SG_LAYER_DELTANET) {
        ly.kv_slot = -1;
      } else if (ly.gemma4.shared_kv_from_layer >= 0) {
        const int src = ly.gemma4.shared_kv_from_layer;
        if (src >= l || layers[size_t(src)].layer_type != SG_LAYER_ATTENTION ||
            layers[size_t(src)].kv_slot < 0) {
          die("shared_kv_from_layer must reference an earlier KV-owning attention layer");
        }
        ly.kv_slot = layers[size_t(src)].kv_slot;
        const size_t s = size_t(ly.kv_slot);
        if (lwin <= 0 || kv_slot_win[s] <= 0) {
          kv_slot_win[s] = 0;
        } else {
          kv_slot_win[s] = std::max(kv_slot_win[s], lwin);
        }
      } else {
        ly.kv_slot = next_slot++;
        kv_slot_hkv.push_back(ly.attn.num_kv_heads);
        kv_slot_d.push_back(ly.attn.head_dim);
        kv_slot_win.push_back(lwin > 0 ? lwin : 0);
      }
    }
    num_kv_layers = next_slot;
    kv_slot_ring_cap.assign(size_t(num_kv_layers), 0);
    if (cfg.kv_mode != SG_KV_KIVI_Q4) {
      for (int s = 0; s < num_kv_layers; ++s) {
        const int w = kv_slot_win[size_t(s)];
        if (w > 0) {
          const int margin = std::max(64, std::min(w, 1024));
          const int need = w + margin;
          int rcap = 128;
          while (rcap < need) rcap <<= 1;
          if (rcap < cfg.max_seq_len + 64) {
            kv_slot_ring_cap[size_t(s)] = rcap;
          }
        }
      }
    }
    const bool geom_changed = (num_kv_layers != alloc_kv_layers) ||
                              (kv_slot_hkv != alloc_slot_hkv) ||
                              (kv_slot_d != alloc_slot_d) ||
                              (kv_slot_ring_cap != alloc_slot_ring_cap);
    if (geom_changed) {
      const int target_cap = (kv_cap > 0) ? kv_cap : std::min(cfg.max_seq_len, 512);
      kv_len = 0;
      kv_high_water = 0;
      kivi_n_blocks = 0;
      kivi_res_valid_start = kivi_n_sinks;
      free_all_kv_buffers();
      if (num_kv_layers > 0) {
        ensure_kv_capacity(target_cap);
      }
    }
  }

  void ensure_kv_capacity(int needed_tokens) {
    if (needed_tokens > cfg.max_seq_len) die("KV cache capacity exceeded (max_seq_len)");
    if (num_kv_layers <= 0) {
      kv_cap = cfg.max_seq_len;
      kv_bytes = 0;
      return;
    }

    if (cfg.kv_mode == SG_KV_KIVI_Q4) {
      const int D_kivi = kv_slot_d.empty() ? cfg.head_dim : kv_slot_d[0];
      const int Hkv_kivi = kv_slot_hkv.empty() ? cfg.num_kv_heads : kv_slot_hkv[0];
      for (int s = 0; s < num_kv_layers; ++s) {
        if (kv_slot_d[size_t(s)] != D_kivi || kv_slot_hkv[size_t(s)] != Hkv_kivi) {
          die("SG_KV_KIVI_Q4 requires uniform head_dim and num_kv_heads across KV-owning layers");
        }
      }
      if (D_kivi != 128 && D_kivi != 256) {
        die("SG_KV_KIVI_Q4 supports head_dim 128 or 256");
      }
      if (needed_tokens <= kv_cap && kivi_kw && kivi_vw &&
          alloc_kv_layers == num_kv_layers &&
          alloc_slot_hkv == kv_slot_hkv && alloc_slot_d == kv_slot_d) return;

      int new_cap = (kv_cap > 0) ? kv_cap : std::min(cfg.max_seq_len, 512);
      while (new_cap < needed_tokens && new_cap < cfg.max_seq_len) {
        new_cap = std::min(cfg.max_seq_len, std::max(new_cap * 2, 512));
      }
      if (new_cap < needed_tokens) new_cap = cfg.max_seq_len;

      const size_t Lkv = size_t(num_kv_layers);
      const size_t Hkv = size_t(Hkv_kivi);
      const size_t D = size_t(D_kivi);
      const size_t vw_words = D / 8;
      const size_t v_groups = D / 64;
      const int new_M_cap = std::max(1, (new_cap + KIVI_GK - 1) / KIVI_GK);
      const int new_T_cap = new_M_cap * KIVI_GK;

      const size_t new_kw_lb = Hkv * size_t(new_M_cap) * D * 8 * sizeof(uint32_t);
      const size_t new_ksb_lb = Hkv * size_t(new_M_cap) * D * 4;
      const size_t new_vw_lb = Hkv * size_t(new_T_cap) * vw_words * sizeof(uint32_t);
      const size_t new_vsb_lb = Hkv * size_t(new_T_cap) * v_groups * 4;

      id<MTLBuffer> new_kw = alloc_shared(Lkv * new_kw_lb);
      id<MTLBuffer> new_ksb = alloc_shared(Lkv * new_ksb_lb);
      id<MTLBuffer> new_vw = alloc_shared(Lkv * new_vw_lb);
      id<MTLBuffer> new_vsb = alloc_shared(Lkv * new_vsb_lb);

      if (kivi_n_blocks > 0 && kivi_kw && kivi_ksb && kivi_vw && kivi_vsb &&
          alloc_kv_layers == num_kv_layers &&
          alloc_slot_hkv == kv_slot_hkv && alloc_slot_d == kv_slot_d) {
        const size_t nb = size_t(kivi_n_blocks);
        const size_t nt = nb * KIVI_GK;
        const size_t old_kw_h = size_t(kivi_M_cap) * D * 8 * sizeof(uint32_t);
        const size_t new_kw_h = size_t(new_M_cap) * D * 8 * sizeof(uint32_t);
        const size_t cpy_kw = nb * D * 8 * sizeof(uint32_t);

        const size_t old_ksb_h = size_t(kivi_M_cap) * D * 4;
        const size_t new_ksb_h = size_t(new_M_cap) * D * 4;
        const size_t cpy_ksb = nb * D * 4;

        const size_t old_vw_h = size_t(kivi_T_cap) * vw_words * sizeof(uint32_t);
        const size_t new_vw_h = size_t(new_T_cap) * vw_words * sizeof(uint32_t);
        const size_t cpy_vw = nt * vw_words * sizeof(uint32_t);

        const size_t old_vsb_h = size_t(kivi_T_cap) * v_groups * 4;
        const size_t new_vsb_h = size_t(new_T_cap) * v_groups * 4;
        const size_t cpy_vsb = nt * v_groups * 4;

        for (size_t fh = 0; fh < Lkv * Hkv; ++fh) {
          memcpy((char*)new_kw.contents + fh * new_kw_h, (const char*)kivi_kw.contents + fh * old_kw_h, cpy_kw);
          memcpy((char*)new_ksb.contents + fh * new_ksb_h, (const char*)kivi_ksb.contents + fh * old_ksb_h, cpy_ksb);
          memcpy((char*)new_vw.contents + fh * new_vw_h, (const char*)kivi_vw.contents + fh * old_vw_h, cpy_vw);
          memcpy((char*)new_vsb.contents + fh * new_vsb_h, (const char*)kivi_vsb.contents + fh * old_vsb_h, cpy_vsb);
        }
      }

      free_tracked_buf(kivi_kw);
      free_tracked_buf(kivi_ksb);
      free_tracked_buf(kivi_vw);
      free_tracked_buf(kivi_vsb);
      kivi_kw = new_kw;
      kivi_ksb = new_ksb;
      kivi_vw = new_vw;
      kivi_vsb = new_vsb;

      if (!kivi_sink_k || alloc_kv_layers != num_kv_layers ||
          alloc_slot_hkv != kv_slot_hkv || alloc_slot_d != kv_slot_d) {
        free_tracked_buf(kivi_sink_k);
        free_tracked_buf(kivi_sink_v);
        free_tracked_buf(kivi_res_k);
        free_tracked_buf(kivi_res_v);
        kivi_sink_layer_bytes = Hkv * size_t(kivi_S_cap) * D * 2;
        kivi_res_layer_bytes = Hkv * size_t(kivi_R_cap) * D * 2;
        kivi_sink_k = alloc_shared(Lkv * kivi_sink_layer_bytes);
        kivi_sink_v = alloc_shared(Lkv * kivi_sink_layer_bytes);
        kivi_res_k = alloc_shared(Lkv * kivi_res_layer_bytes);
        kivi_res_v = alloc_shared(Lkv * kivi_res_layer_bytes);
      }

      kv_cap = new_cap;
      kivi_M_cap = new_M_cap;
      kivi_T_cap = new_T_cap;
      kivi_kw_layer_bytes = new_kw_lb;
      kivi_ksb_layer_bytes = new_ksb_lb;
      kivi_vw_layer_bytes = new_vw_lb;
      kivi_vsb_layer_bytes = new_vsb_lb;
      alloc_kv_layers = num_kv_layers;
      alloc_slot_hkv = kv_slot_hkv;
      alloc_slot_d = kv_slot_d;
      kv_bytes = size_t(kivi_kw.length) + size_t(kivi_ksb.length) +
                 size_t(kivi_vw.length) + size_t(kivi_vsb.length) +
                 size_t(kivi_sink_k.length) + size_t(kivi_sink_v.length) +
                 size_t(kivi_res_k.length) + size_t(kivi_res_v.length);
      return;
    }

    if (cfg.kv_mode == SG_KV_Q8) {
      if (needed_tokens <= kv_cap && kvK_q8 && kvK_sb && kvV_q8 && kvV_sb &&
          alloc_kv_layers == num_kv_layers &&
          alloc_slot_hkv == kv_slot_hkv && alloc_slot_d == kv_slot_d &&
          alloc_slot_ring_cap == kv_slot_ring_cap) return;

      int new_cap = (kv_cap > 0) ? kv_cap : std::min(cfg.max_seq_len, 512);
      while (new_cap < needed_tokens && new_cap < cfg.max_seq_len) {
        if (new_cap < 4096) {
          new_cap = std::min(cfg.max_seq_len, std::max(new_cap * 2, 512));
        } else {
          new_cap = std::min(cfg.max_seq_len, new_cap + 2048);
        }
      }
      if (new_cap < needed_tokens) new_cap = cfg.max_seq_len;

      const int new_Lmax = new_cap + 64;
      std::vector<int> new_slot_lmax(size_t(num_kv_layers), new_Lmax);
      std::vector<size_t> new_q8_off(size_t(num_kv_layers), 0);
      std::vector<size_t> new_sb_off(size_t(num_kv_layers), 0);
      std::vector<size_t> new_q8_bytes(size_t(num_kv_layers), 0);
      std::vector<size_t> new_sb_bytes(size_t(num_kv_layers), 0);
      size_t tot_q8 = 0, tot_sb = 0;
      for (int s = 0; s < num_kv_layers; ++s) {
        const int rcap = (size_t(s) < kv_slot_ring_cap.size()) ? kv_slot_ring_cap[size_t(s)] : 0;
        const int sl = (rcap > 0) ? std::min(new_Lmax, rcap) : new_Lmax;
        const size_t hkv_s = size_t(kv_slot_hkv[size_t(s)]);
        const size_t d_s = size_t(kv_slot_d[size_t(s)]);
        const size_t g_s = d_s / 64;
        new_slot_lmax[size_t(s)] = sl;
        const size_t qb = hkv_s * size_t(sl) * d_s;
        const size_t sbb = hkv_s * size_t(sl) * g_s * 4;
        new_q8_off[size_t(s)] = tot_q8;
        new_sb_off[size_t(s)] = tot_sb;
        new_q8_bytes[size_t(s)] = qb;
        new_sb_bytes[size_t(s)] = sbb;
        tot_q8 += align_up(qb, 256);
        tot_sb += align_up(sbb, 256);
      }

      const bool need_copy = (kv_len > 0 && kvK_q8 && kvK_sb && kvV_q8 && kvV_sb &&
                              alloc_kv_layers == num_kv_layers &&
                              alloc_slot_hkv == kv_slot_hkv && alloc_slot_d == kv_slot_d &&
                              alloc_slot_ring_cap == kv_slot_ring_cap);
      if (!need_copy) {
        free_tracked_buf(kvK_q8);
        free_tracked_buf(kvK_sb);
        free_tracked_buf(kvV_q8);
        free_tracked_buf(kvV_sb);
      }

      id<MTLBuffer> newKq8 = alloc_private(tot_q8);
      id<MTLBuffer> newKsb = alloc_private(tot_sb);
      id<MTLBuffer> newVq8 = alloc_private(tot_q8);
      id<MTLBuffer> newVsb = alloc_private(tot_sb);

      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
      [blit fillBuffer:newKq8 range:NSMakeRange(0, tot_q8) value:0];
      [blit fillBuffer:newKsb range:NSMakeRange(0, tot_sb) value:0];
      [blit fillBuffer:newVq8 range:NSMakeRange(0, tot_q8) value:0];
      [blit fillBuffer:newVsb range:NSMakeRange(0, tot_sb) value:0];
      [blit endEncoding];

      if (need_copy) {
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        for (int s = 0; s < num_kv_layers; ++s) {
          const int old_sl = (size_t(s) < kv_slot_lmax.size()) ? kv_slot_lmax[size_t(s)] : Lmax;
          const int new_sl = new_slot_lmax[size_t(s)];
          const int rcap = (size_t(s) < kv_slot_ring_cap.size()) ? kv_slot_ring_cap[size_t(s)] : 0;
          const int copy_rows = (rcap > 0)
                                    ? std::min(std::max(kv_len, kv_high_water), old_sl)
                                    : std::min(kv_len, old_sl);
          encode_kv_copy_rows_q8(
              ce, kvK_q8, kv_q8_slot_off[size_t(s)], kvK_sb, kv_q8_sb_slot_off[size_t(s)],
              kvV_q8, kv_q8_slot_off[size_t(s)], kvV_sb, kv_q8_sb_slot_off[size_t(s)],
              newKq8, new_q8_off[size_t(s)], newKsb, new_sb_off[size_t(s)],
              newVq8, new_q8_off[size_t(s)], newVsb, new_sb_off[size_t(s)],
              kv_slot_hkv[size_t(s)], copy_rows, old_sl, new_sl, kv_slot_d[size_t(s)]);
        }
        [ce endEncoding];
      }
      [cb commit];
      wait_cb(cb, false);

      if (need_copy) {
        free_tracked_buf(kvK_q8);
        free_tracked_buf(kvK_sb);
        free_tracked_buf(kvV_q8);
        free_tracked_buf(kvV_sb);
      }
      kvK_q8 = newKq8;
      kvK_sb = newKsb;
      kvV_q8 = newVq8;
      kvV_sb = newVsb;
      kv_cap = new_cap;
      Lmax = new_Lmax;
      kv_slot_lmax = std::move(new_slot_lmax);
      kv_q8_slot_off = std::move(new_q8_off);
      kv_q8_sb_slot_off = std::move(new_sb_off);
      kv_q8_slot_bytes = std::move(new_q8_bytes);
      kv_q8_sb_slot_bytes = std::move(new_sb_bytes);
      kv_q8_total_bytes = tot_q8;
      kv_q8_sb_total_bytes = tot_sb;
      alloc_kv_layers = num_kv_layers;
      alloc_slot_hkv = kv_slot_hkv;
      alloc_slot_d = kv_slot_d;
      alloc_slot_ring_cap = kv_slot_ring_cap;
      kv_bytes = size_t(kvK_q8.length) + size_t(kvK_sb.length) +
                 size_t(kvV_q8.length) + size_t(kvV_sb.length) + b_kv_bytes;
      return;
    }

    if (needed_tokens <= kv_cap && kvK && kvV &&
        alloc_kv_layers == num_kv_layers &&
        alloc_slot_hkv == kv_slot_hkv && alloc_slot_d == kv_slot_d &&
        alloc_slot_ring_cap == kv_slot_ring_cap) return;

    int new_cap = (kv_cap > 0) ? kv_cap : std::min(cfg.max_seq_len, 512);
    while (new_cap < needed_tokens && new_cap < cfg.max_seq_len) {
      if (new_cap < 4096) {
        new_cap = std::min(cfg.max_seq_len, std::max(new_cap * 2, 512));
      } else {
        new_cap = std::min(cfg.max_seq_len, new_cap + 2048);
      }
    }
    if (new_cap < needed_tokens) new_cap = cfg.max_seq_len;

    const int new_Lmax = new_cap + 64;
    std::vector<int> new_slot_lmax(size_t(num_kv_layers), new_Lmax);
    std::vector<size_t> new_slot_off(size_t(num_kv_layers), 0);
    std::vector<size_t> new_slot_bytes(size_t(num_kv_layers), 0);
    size_t new_half_bytes = 0;
    for (int s = 0; s < num_kv_layers; ++s) {
      const int rcap = (size_t(s) < kv_slot_ring_cap.size()) ? kv_slot_ring_cap[size_t(s)] : 0;
      const int sl = (rcap > 0) ? std::min(new_Lmax, rcap) : new_Lmax;
      new_slot_lmax[size_t(s)] = sl;
      const size_t sb = size_t(kv_slot_hkv[size_t(s)]) * size_t(sl) * size_t(kv_slot_d[size_t(s)]) * 2;
      new_slot_off[size_t(s)] = new_half_bytes;
      new_slot_bytes[size_t(s)] = sb;
      new_half_bytes += align_up(sb, 256);
    }

    const bool need_copy = (kv_len > 0 && kvK && kvV &&
                            alloc_kv_layers == num_kv_layers &&
                            alloc_slot_hkv == kv_slot_hkv && alloc_slot_d == kv_slot_d &&
                            alloc_slot_ring_cap == kv_slot_ring_cap);
    if (!need_copy) {
      // Free old KV BEFORE allocating new KV to eliminate >1 GB double-allocation peak RAM spike!
      free_tracked_buf(kvK);
      free_tracked_buf(kvV);
    }

    id<MTLBuffer> newK = alloc_private(new_half_bytes);
    id<MTLBuffer> newV = alloc_private(new_half_bytes);

    id<MTLCommandBuffer> cb = [queue commandBuffer];
    // GPU blit zero-fill (275 GB/s, zero CPU page faults!) guarantees finite 0.0h in unaligned prefill tails
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit fillBuffer:newK range:NSMakeRange(0, new_half_bytes) value:0];
    [blit fillBuffer:newV range:NSMakeRange(0, new_half_bytes) value:0];
    [blit endEncoding];

    if (need_copy) {
      id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
      for (int s = 0; s < num_kv_layers; ++s) {
        const int old_sl = (size_t(s) < kv_slot_lmax.size()) ? kv_slot_lmax[size_t(s)] : Lmax;
        const int new_sl = new_slot_lmax[size_t(s)];
        const int rcap = (size_t(s) < kv_slot_ring_cap.size()) ? kv_slot_ring_cap[size_t(s)] : 0;
        const int copy_rows = (rcap > 0)
                                  ? std::min(std::max(kv_len, kv_high_water), old_sl)
                                  : std::min(kv_len, old_sl);
        encode_kv_copy_rows(ce, kvK, kv_slot_off[size_t(s)], kvV, kv_slot_off[size_t(s)],
                            newK, new_slot_off[size_t(s)], newV, new_slot_off[size_t(s)],
                            kv_slot_hkv[size_t(s)], copy_rows, old_sl, new_sl, false,
                            kv_slot_d[size_t(s)]);
      }
      [ce endEncoding];
    }
    [cb commit];
    wait_cb(cb, false);

    if (need_copy) {
      free_tracked_buf(kvK);
      free_tracked_buf(kvV);
    }
    kvK = newK;
    kvV = newV;
    kv_cap = new_cap;
    Lmax = new_Lmax;
    kv_slot_lmax = std::move(new_slot_lmax);
    kv_slot_off = std::move(new_slot_off);
    kv_slot_bytes = std::move(new_slot_bytes);
    kv_layer_bytes = kv_slot_bytes.empty() ? 0 : kv_slot_bytes[0];
    kv_total_half_bytes = new_half_bytes;
    alloc_kv_layers = num_kv_layers;
    alloc_slot_hkv = kv_slot_hkv;
    alloc_slot_d = kv_slot_d;
    alloc_slot_ring_cap = kv_slot_ring_cap;
    kv_bytes = size_t(kvK.length) + size_t(kvV.length);
  }

  void encode_kv_copy_rows_q8(id<MTLComputeCommandEncoder> e,
                              id<MTLBuffer> srcKq8, size_t srcKq8_off,
                              id<MTLBuffer> srcKsb, size_t srcKsb_off,
                              id<MTLBuffer> srcVq8, size_t srcVq8_off,
                              id<MTLBuffer> srcVsb, size_t srcVsb_off,
                              id<MTLBuffer> dstKq8, size_t dstKq8_off,
                              id<MTLBuffer> dstKsb, size_t dstKsb_off,
                              id<MTLBuffer> dstVq8, size_t dstVq8_off,
                              id<MTLBuffer> dstVsb, size_t dstVsb_off,
                              int total_heads, int copy_tokens,
                              int src_Lmax, int dst_Lmax, int head_dim) const {
    if (total_heads <= 0 || copy_tokens <= 0) return;
    Dims d = make_dims(total_heads, src_Lmax, copy_tokens, 0);
    d.Lmax = uint32_t(dst_Lmax);
    d.D = uint32_t(head_dim);
    [e setComputePipelineState:pso.at("kv_copy_rows_q8")];
    [e setBuffer:srcKq8 offset:srcKq8_off atIndex:0];
    [e setBuffer:srcKsb offset:srcKsb_off atIndex:1];
    [e setBuffer:srcVq8 offset:srcVq8_off atIndex:2];
    [e setBuffer:srcVsb offset:srcVsb_off atIndex:3];
    [e setBuffer:dstKq8 offset:dstKq8_off atIndex:4];
    [e setBuffer:dstKsb offset:dstKsb_off atIndex:5];
    [e setBuffer:dstVq8 offset:dstVq8_off atIndex:6];
    [e setBuffer:dstVsb offset:dstVsb_off atIndex:7];
    [e setBytes:&d length:sizeof(d) atIndex:8];
    [e dispatchThreadgroups:MTLSizeMake(size_t(copy_tokens), size_t(total_heads), 1)
      threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  }

  void ensure_q8_tmp_bufs(size_t need_bytes) {
    if (q8_tmp_K && size_t(q8_tmp_K.length) >= need_bytes &&
        q8_tmp_V && size_t(q8_tmp_V.length) >= need_bytes) return;
    free_tracked_buf(q8_tmp_K);
    free_tracked_buf(q8_tmp_V);
    q8_tmp_K = alloc_private(need_bytes);
    q8_tmp_V = alloc_private(need_bytes);
  }

  void ensure_batch_attn_bufs(int B, int max_splits) {
    const size_t need_op = size_t(B) * size_t(max_splits) * size_t(cfg.num_heads) * size_t(max_attn_d) * 2;
    const size_t need_ml = size_t(B) * size_t(max_splits) * size_t(cfg.num_heads) * 8;
    if (!Op_buf || size_t(Op_buf.length) < need_op) {
      free_tracked_buf(Op_buf);
      Op_buf = alloc_private(need_op);
      verify_attn_bufs_ready = false;
    }
    if (!ML_buf || size_t(ML_buf.length) < need_ml) {
      free_tracked_buf(ML_buf);
      ML_buf = alloc_private(need_ml);
      verify_attn_bufs_ready = false;
    }
  }

  void encode_kv_copy_rows(id<MTLComputeCommandEncoder> e,
                           id<MTLBuffer> srcK, size_t srcK_off,
                           id<MTLBuffer> srcV, size_t srcV_off,
                           id<MTLBuffer> dstK, size_t dstK_off,
                           id<MTLBuffer> dstV, size_t dstV_off,
                           int total_heads, int copy_tokens,
                           int src_Lmax, int dst_Lmax, bool zero_tail,
                           int head_dim = 0) const {
    const int lim = zero_tail ? dst_Lmax : copy_tokens;
    if (total_heads <= 0 || lim <= 0) return;
    const int D_eff = (head_dim > 0) ? head_dim : cfg.head_dim;
    Dims d = make_dims(total_heads, src_Lmax, copy_tokens, 0);
    d.Lmax = uint32_t(dst_Lmax);
    d.D = uint32_t(D_eff);
    d.extra = zero_tail ? 1u : 0u;
    [e setComputePipelineState:pso.at("kv_copy_rows")];
    [e setBuffer:srcK offset:srcK_off atIndex:0];
    [e setBuffer:srcV offset:srcV_off atIndex:1];
    [e setBuffer:dstK offset:dstK_off atIndex:2];
    [e setBuffer:dstV offset:dstV_off atIndex:3];
    [e setBytes:&d length:sizeof(d) atIndex:4];
    const size_t gx = (D_eff == 128) ? size_t((lim + 1) / 2) : size_t(lim);
    [e dispatchThreadgroups:MTLSizeMake(gx, size_t(total_heads), 1)
      threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  }

  void upload_to_private(id<MTLBuffer> dst, const void* src, size_t bytes) const {
    if (bytes == 0) return;
    @autoreleasepool {
      id<MTLBuffer> stg = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
      if (!stg) die("Metal test staging upload allocation failed");
      memcpy(stg.contents, src, bytes);
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
      [blit copyFromBuffer:stg sourceOffset:0 toBuffer:dst destinationOffset:0 size:bytes];
      [blit endEncoding];
      [cb commit];
      wait_cb(cb, false);
    }
  }

  void download_from_private(void* dst, id<MTLBuffer> src, size_t bytes) const {
    if (bytes == 0) return;
    @autoreleasepool {
      id<MTLBuffer> stg = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
      if (!stg) die("Metal test staging download allocation failed");
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
      [blit copyFromBuffer:src sourceOffset:0 toBuffer:stg destinationOffset:0 size:bytes];
      [blit endEncoding];
      [cb commit];
      wait_cb(cb, false);
      memcpy(dst, stg.contents, bytes);
    }
  }

  void ensure_batch_scratch(int needed_m) {
    const size_t target_R = align_up(std::max<int>(needed_m, 64), 64);
    if (h_buf && target_R <= alloc_R) return;

    const bool had_lora = (lora_tmp != nil);
    const bool had_ple_tmp = (ple_tmp_h_buf != nil);
    const bool had_moe_sh_out = (moe_shared_out != nil);
    const bool had_g4_1 = (g4_tmp1_buf != nil);
    const bool had_g4_2 = (g4_tmp2_buf != nil);

    free_tracked_buf(h_buf);
    free_tracked_buf(x_buf);
    free_tracked_buf(qkv_buf);
    free_tracked_buf(Q_buf);
    free_tracked_buf(att_buf);
    free_tracked_buf(ff_buf);
    free_tracked_buf(xnorm_buf);
    if (had_lora) free_tracked_buf(lora_tmp);
    if (had_ple_tmp) free_tracked_buf(ple_tmp_h_buf);
    if (had_moe_sh_out) free_tracked_buf(moe_shared_out);
    if (had_g4_1) free_tracked_buf(g4_tmp1_buf);
    if (had_g4_2) free_tracked_buf(g4_tmp2_buf);

    alloc_R = target_R;
    const size_t QKV_W = std::max(
        max_qkv_stride,
        size_t(cfg.num_heads + 2 * cfg.num_kv_heads) * size_t(max_attn_d));
    const size_t Q_rows = std::max(alloc_R * size_t(cfg.num_heads), size_t(cfg.num_heads) * VMAX);
    // MTLStorageModePrivate enables Apple GPU lossless bandwidth compression & zero coherency snoops!
    h_buf = alloc_private(alloc_R * size_t(cfg.hidden_size) * 4);
    x_buf = alloc_private(alloc_R * size_t(cfg.hidden_size) * 2);
    qkv_buf = alloc_private(alloc_R * QKV_W * 2);
    Q_buf = alloc_private(Q_rows * size_t(max_attn_d) * 2);
    att_buf = alloc_private(alloc_R * size_t(cfg.num_heads) * size_t(max_attn_d) * 2);
    ff_buf = alloc_private(alloc_R * size_t(std::max<int>(cfg.intermediate_size, 64)) * 2);
    xnorm_buf = alloc_private(alloc_R * 4);

    if (had_lora) ensure_lora_tmp();
    if (had_g4_1 || had_g4_2) ensure_g4_norm_scratch(had_g4_2);
    for (const auto& ly : layers) {
      if (ly.moe.present) {
        ensure_moe_scratch(ly.moe.top_k, ly.moe.moe_inter, ly.moe.shared_inter, ly.moe.has_shared_gate);
      }
      if (ly.deltanet.present) {
        ensure_deltanet_scratch(ly.deltanet.conv_dim, ly.deltanet.Hv * ly.deltanet.Dv, ly.deltanet.Hv);
      }
      if (ly.gemma4.has_ple) {
        ensure_ple_scratch(ly.gemma4.ple_dim);
      }
    }
  }

  void ensure_kivi_chunk_bufs(size_t need_m_pad) {
    const size_t D_kivi = size_t(kv_slot_d.empty() ? cfg.head_dim : kv_slot_d[0]);
    const size_t Hkv_kivi = size_t(kv_slot_hkv.empty() ? cfg.num_kv_heads : kv_slot_hkv[0]);
    const size_t bytes = Hkv_kivi * need_m_pad * D_kivi * 2;
    if (!kivi_chunk_k || size_t(kivi_chunk_k.length) < bytes) {
      free_tracked_buf(kivi_chunk_k);
      free_tracked_buf(kivi_chunk_v);
      kivi_chunk_k = alloc_shared(bytes);
      kivi_chunk_v = alloc_shared(bytes);
    }
  }

  // Deep-rollback fallback: dequantize tokens [pos_begin .. pos_end) from KIVI Q4 blocks into res_k/v.
  void kivi_dequant_to_res(int pos_begin, int pos_end) {
    if (pos_end <= pos_begin || num_kv_layers <= 0) return;
    const size_t Lkv = size_t(num_kv_layers);
    const size_t Hkv = size_t(kv_slot_hkv.empty() ? cfg.num_kv_heads : kv_slot_hkv[0]);
    const size_t D = size_t(kv_slot_d.empty() ? cfg.head_dim : kv_slot_d[0]);
    const size_t vw_words = D / 8;
    const size_t v_groups = D / 64;
    const uint32_t* kw = (const uint32_t*)kivi_kw.contents;
    const uint16_t* ksb = (const uint16_t*)kivi_ksb.contents;
    const uint32_t* vw = (const uint32_t*)kivi_vw.contents;
    const uint16_t* vsb = (const uint16_t*)kivi_vsb.contents;
    uint16_t* rk = (uint16_t*)kivi_res_k.contents;
    uint16_t* rv = (uint16_t*)kivi_res_v.contents;

    for (size_t l = 0; l < Lkv; ++l) {
      for (size_t hk = 0; hk < Hkv; ++hk) {
        const size_t fh = l * Hkv + hk;
        for (int pos = pos_begin; pos < pos_end; ++pos) {
          const int rel = pos - kivi_n_sinks;
          const int blk = rel / KIVI_GK;
          const int t_loc = rel % KIVI_GK;
          const int rslot = rel % kivi_R_cap;
          const size_t res_row = (fh * size_t(kivi_R_cap) + size_t(rslot)) * D;

          // Dequantize K (per-channel)
          const int w_idx = t_loc / 8;
          const int nib_shift = (t_loc % 8) * 4;
          const size_t k_blk_base = (fh * size_t(kivi_M_cap) + size_t(blk)) * D;
          for (size_t d = 0; d < D; ++d) {
            const size_t cidx = k_blk_base + d;
            const float sc = f16_bits_to_f32(ksb[cidx * 2 + 0]);
            const float bi = f16_bits_to_f32(ksb[cidx * 2 + 1]);
            const uint32_t q = (kw[cidx * 8 + size_t(w_idx)] >> nib_shift) & 0xFu;
            rk[res_row + d] = f32_to_f16_bits(float(q) * sc + bi);
          }

          // Dequantize V (per-token, D/64 groups of 64)
          const size_t tok_abs = fh * size_t(kivi_T_cap) + size_t(blk * KIVI_GK + t_loc);
          for (size_t gv = 0; gv < v_groups; ++gv) {
            const float sc = f16_bits_to_f32(vsb[(tok_abs * v_groups + gv) * 2 + 0]);
            const float bi = f16_bits_to_f32(vsb[(tok_abs * v_groups + gv) * 2 + 1]);
            for (size_t wi = 0; wi < 8; ++wi) {
              const uint32_t pw = vw[tok_abs * vw_words + gv * 8 + wi];
              for (size_t j = 0; j < 8; ++j) {
                const uint32_t q = (pw >> (j * 4)) & 0xFu;
                rv[res_row + gv * 64 + wi * 8 + j] = f32_to_f16_bits(float(q) * sc + bi);
              }
            }
          }
        }
      }
    }
  }

  void rebuild_dn_snap_layout() {
    dn_layer_indices.clear();
    dn_layer_conv_off.assign(size_t(cfg.num_layers), 0);
    dn_layer_ssm_off.assign(size_t(cfg.num_layers), 0);
    size_t off = 0;
    for (int l = 0; l < cfg.num_layers; ++l) {
      const auto& dn = layers[size_t(l)].deltanet;
      if (!dn.present || !dn.conv_state || !dn.ssm_state) continue;
      dn_layer_indices.push_back(l);
      dn_layer_conv_off[size_t(l)] = off;
      off = align_up(off + size_t(dn.conv_state.length), 256);
      dn_layer_ssm_off[size_t(l)] = off;
      off = align_up(off + size_t(dn.ssm_state.length), 256);
    }
    if (off != dn_snap_total_bytes) {
      free_tracked_buf(dn_snap_pool);
      dn_snap_cap = 0;
      dn_snaps.clear();
      dn_snap_total_bytes = off;
    } else {
      for (auto& s : dn_snaps) {
        s.valid = false;
        s.pos = -1;
      }
    }
  }

  void ensure_dn_snap_pool(int need_slots) {
    if (dn_snap_total_bytes == 0 || need_slots <= dn_snap_cap) return;
    const int new_cap = std::min(SG_DN_SNAP_MAX, std::max(need_slots, std::max(dn_snap_cap * 2, 4)));
    id<MTLBuffer> nb = alloc_private(size_t(new_cap) * dn_snap_total_bytes);
    if (dn_snap_pool && dn_snap_cap > 0) {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
      [be copyFromBuffer:dn_snap_pool
            sourceOffset:0
                toBuffer:nb
       destinationOffset:0
                    size:size_t(dn_snap_cap) * dn_snap_total_bytes];
      [be endEncoding];
      [cb commit];
    }
    free_tracked_buf(dn_snap_pool);
    dn_snap_pool = nb;
    dn_snap_cap = new_cap;
    dn_snaps.resize(size_t(new_cap));
  }

  int alloc_or_pick_dn_snap_slot(int target_pos, const std::vector<int>& protected_slots) {
    if (dn_snap_total_bytes == 0 || target_pos <= 0) return -1;
    // 1. Reuse existing slot at exact target_pos
    for (int i = 0; i < int(dn_snaps.size()); ++i) {
      if (dn_snaps[size_t(i)].valid && dn_snaps[size_t(i)].pos == target_pos) {
        return i;
      }
    }
    // 2. Reuse any free slot
    for (int i = 0; i < int(dn_snaps.size()); ++i) {
      if (!dn_snaps[size_t(i)].valid) {
        dn_snaps[size_t(i)].valid = true;
        dn_snaps[size_t(i)].pos = target_pos;
        return i;
      }
    }
    // 3. Grow pool lazily up to SG_DN_SNAP_MAX
    if (dn_snap_cap < SG_DN_SNAP_MAX) {
      const int idx = dn_snap_cap;
      ensure_dn_snap_pool(dn_snap_cap + 1);
      dn_snaps[size_t(idx)].valid = true;
      dn_snaps[size_t(idx)].pos = target_pos;
      return idx;
    }
    // 4. Evict interior non-protected slot minimizing gap (pos[i+1] - pos[i-1])
    auto is_prot = [&](int idx) {
      for (int p : protected_slots) if (p == idx) return true;
      return false;
    };
    std::vector<std::pair<int, int>> ordered;
    ordered.reserve(dn_snaps.size());
    for (int i = 0; i < int(dn_snaps.size()); ++i) {
      if (dn_snaps[size_t(i)].valid) ordered.push_back({dn_snaps[size_t(i)].pos, i});
    }
    std::sort(ordered.begin(), ordered.end());
    int best_slot = -1;
    int best_gap = INT_MAX;
    for (size_t k = 1; k + 1 < ordered.size(); ++k) {
      const int idx = ordered[k].second;
      if (is_prot(idx)) continue;
      const int gap = ordered[k + 1].first - ordered[k - 1].first;
      if (gap < best_gap) {
        best_gap = gap;
        best_slot = idx;
      }
    }
    if (best_slot < 0) {
      // Fallback: evict oldest non-protected slot
      for (size_t k = 0; k < ordered.size(); ++k) {
        if (!is_prot(ordered[k].second)) {
          best_slot = ordered[k].second;
          break;
        }
      }
    }
    if (best_slot < 0) return -1;
    dn_snaps[size_t(best_slot)].valid = true;
    dn_snaps[size_t(best_slot)].pos = target_pos;
    return best_slot;
  }

  DeltaNetSnapPlan make_empty_dn_snap_plan(int M) const {
    DeltaNetSnapPlan sp{};
    sp.n_periodic = 0;
    sp.snap_m1_slot = -1;
    sp.snap_end_slot = -1;
    sp.M_cw = uint32_t(M);
    sp.slot_stride_bytes = uint64_t(dn_snap_total_bytes);
    return sp;
  }

  DeltaNetSnapPlan build_dn_snap_plan(int pos0, int M, bool save_m1, bool save_end) {
    DeltaNetSnapPlan sp = make_empty_dn_snap_plan(M);
    if (dn_snap_total_bytes == 0 || M <= 0) return sp;
    // Invalidate any stale future snapshots beyond pos0
    for (auto& s : dn_snaps) {
      if (s.valid && s.pos > pos0) {
        s.valid = false;
        s.pos = -1;
      }
    }
    const bool do_m1 = save_m1 && (M >= 2);
    const int M_cw = do_m1 ? (M - 1) : M;
    sp.M_cw = uint32_t(M_cw);

    // Pre-size pool if we know how many slots this prefill wants (avoids multiple blits!)
    int n_per_want = 0;
    if (M >= 32) {
      for (int rel = SG_DN_SNAP_INTERVAL; rel < M_cw; rel += SG_DN_SNAP_INTERVAL) ++n_per_want;
    }
    int cur_valid = 0;
    for (const auto& s : dn_snaps) if (s.valid) ++cur_valid;
    const int need_total = std::min(SG_DN_SNAP_MAX, cur_valid + n_per_want + (do_m1 ? 1 : 0) + (save_end ? 1 : 0));
    ensure_dn_snap_pool(need_total);

    std::vector<int> prot;
    if (M >= 32) {
      // Collect interior periodic checkpoints aligned to 32 (every 256 tokens; stride up if > 10)
      int step = SG_DN_SNAP_INTERVAL;
      while ((M_cw - 1) / step > 9) step *= 2;
      for (int rel = step; rel < M_cw && sp.n_periodic < 10u; rel += step) {
        const int slot = alloc_or_pick_dn_snap_slot(pos0 + rel, prot);
        if (slot >= 0) {
          sp.periodic_m[sp.n_periodic] = uint32_t(rel);
          sp.periodic_slot[sp.n_periodic] = uint32_t(slot);
          sp.n_periodic++;
          prot.push_back(slot);
        }
      }
    }
    if (do_m1) {
      const int slot = alloc_or_pick_dn_snap_slot(pos0 + M - 1, prot);
      sp.snap_m1_slot = slot;
      if (slot >= 0) prot.push_back(slot);
    }
    if (save_end) {
      const int slot = alloc_or_pick_dn_snap_slot(pos0 + M, prot);
      sp.snap_end_slot = slot;
      if (slot >= 0) prot.push_back(slot);
    }
    sp.slot_stride_bytes = uint64_t(dn_snap_total_bytes);
    return sp;
  }

  int restore_dn_snapshot_at_or_before(int target_len) {
    if (dn_snap_total_bytes == 0 || !dn_snap_pool) return 0;
    int best_slot = -1;
    int best_pos = 0;
    for (int i = 0; i < int(dn_snaps.size()); ++i) {
      if (dn_snaps[size_t(i)].valid &&
          dn_snaps[size_t(i)].pos <= target_len &&
          dn_snaps[size_t(i)].pos > best_pos) {
        best_pos = dn_snaps[size_t(i)].pos;
        best_slot = i;
      }
    }
    if (best_slot < 0) {
      reset_deltanet_state(-1);
      return 0;
    }
    for (auto& s : dn_snaps) {
      if (s.valid && s.pos > best_pos) {
        s.valid = false;
        s.pos = -1;
      }
    }
    const size_t base = size_t(best_slot) * dn_snap_total_bytes;
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
    for (int l : dn_layer_indices) {
      const auto& dn = layers[size_t(l)].deltanet;
      [be copyFromBuffer:dn_snap_pool
            sourceOffset:base + dn_layer_conv_off[size_t(l)]
                toBuffer:dn.conv_state
       destinationOffset:0
                    size:size_t(dn.conv_state.length)];
      [be copyFromBuffer:dn_snap_pool
            sourceOffset:base + dn_layer_ssm_off[size_t(l)]
                toBuffer:dn.ssm_state
       destinationOffset:0
                    size:size_t(dn.ssm_state.length)];
    }
    [be endEncoding];
    [cb commit];
    wait_cb(cb, false);
    return best_pos;
  }

  void reset_deltanet_state(int layer_idx) {
    const int L = cfg.num_layers;
    for (int l = 0; l < L; ++l) {
      if (layer_idx >= 0 && l != layer_idx) continue;
      auto& dn = layers[size_t(l)].deltanet;
      if (!dn.present) continue;
      if (dn.conv_state) memset(dn.conv_state.contents, 0, size_t(dn.conv_state.length));
      if (dn.ssm_state) memset(dn.ssm_state.contents, 0, size_t(dn.ssm_state.length));
    }
    for (auto& s : dn_snaps) {
      s.valid = false;
      s.pos = -1;
    }
  }

  void reset_kv_and_states() {
    free_batch_kv_buffers();
    kv_len = 0;
    kv_high_water = 0;
    kivi_n_blocks = 0;
    kivi_res_valid_start = kivi_n_sinks;
    reset_deltanet_state(-1);
  }

  int rollback_kv_internal(int new_len) {
    if (batch_active) return -1;
    if (new_len < 0 || new_len > kv_len) return -1;
    if (new_len == kv_len) return 0;
    if (new_len == 0) {
      reset_kv_and_states();
      return 0;
    }
    int eff_len = new_len;
    if (dn_snap_total_bytes > 0) {
      eff_len = restore_dn_snapshot_at_or_before(new_len);
      if (eff_len == 0) {
        kv_len = 0;
        kv_high_water = 0;
        kivi_n_blocks = 0;
        kivi_res_valid_start = kivi_n_sinks;
        return 0;
      }
    }
    if (cfg.kv_mode == SG_KV_FP16 || cfg.kv_mode == SG_KV_Q8) {
      for (size_t s = 0; s < kv_slot_ring_cap.size(); ++s) {
        const int rcap = kv_slot_ring_cap[s];
        const int w = (s < kv_slot_win.size()) ? kv_slot_win[s] : 0;
        if (rcap > 0 && w > 0 && kv_high_water > rcap) {
          const int oldest_valid = kv_high_water - rcap;
          const int oldest_needed = std::max(0, eff_len + 1 - w);
          if (oldest_needed < oldest_valid) {
            // Sliding ring overwrote required history prior to eff_len -> safe full reset!
            reset_kv_and_states();
            return 0;
          }
        }
      }
    }
    if (cfg.kv_mode == SG_KV_KIVI_Q4) {
      if (eff_len <= kivi_n_sinks) {
        kv_len = eff_len;
        kivi_n_blocks = 0;
        kivi_res_valid_start = kivi_n_sinks;
        return 0;
      }
      const int target_blocks = kivi_canonical_blocks(eff_len);
      const int target_bulk_end = kivi_n_sinks + target_blocks * KIVI_GK;
      if (target_bulk_end < kivi_res_valid_start) {
        const int dq_end = std::min(eff_len, kivi_res_valid_start);
        kivi_dequant_to_res(target_bulk_end, dq_end);
        kivi_res_valid_start = target_bulk_end;
      }
      kivi_n_blocks = target_blocks;
      kv_len = eff_len;
      return 0;
    }
    kv_len = eff_len;
    return 0;
  }

  void ensure_deltanet_cw_scratch(int M, int Hv, int Dk, int Dv) {
    const size_t need_chunks = size_t((std::max<int>(M, int(alloc_R)) + 31) / 32);
    if (need_chunks <= dn_cw_cap_chunks && Hv <= dn_cw_cap_hv &&
        Dk <= dn_cw_cap_dk && Dv <= dn_cw_cap_dv && dn_cw_w) {
      return;
    }
    const size_t nc = std::max(need_chunks, dn_cw_cap_chunks);
    const int hv = std::max(Hv, dn_cw_cap_hv);
    const int dk = std::max(Dk, dn_cw_cap_dk);
    const int dv = std::max(Dv, dn_cw_cap_dv);
    free_tracked_buf(dn_cw_w);
    free_tracked_buf(dn_cw_u);
    free_tracked_buf(dn_cw_q);
    free_tracked_buf(dn_cw_k);
    free_tracked_buf(dn_cw_m);
    free_tracked_buf(dn_cw_gend);
    free_tracked_buf(dn_cw_o);
    dn_cw_w = alloc_private(nc * size_t(hv) * 32 * size_t(dk) * sizeof(uint16_t));
    dn_cw_u = alloc_private(nc * size_t(hv) * 32 * size_t(dv) * sizeof(uint16_t));
    dn_cw_q = alloc_private(nc * size_t(hv) * 32 * size_t(dk) * sizeof(uint16_t));
    dn_cw_k = alloc_private(nc * size_t(hv) * 32 * size_t(dk) * sizeof(uint16_t));
    dn_cw_m = alloc_private(nc * size_t(hv) * 32 * 32 * sizeof(uint16_t));
    dn_cw_gend = alloc_private(nc * size_t(hv) * sizeof(float));
    dn_cw_o = alloc_private(nc * 32 * size_t(hv) * size_t(dv) * sizeof(float));
    dn_cw_cap_chunks = nc;
    dn_cw_cap_hv = hv;
    dn_cw_cap_dk = dk;
    dn_cw_cap_dv = dv;
  }

  void ensure_deltanet_scratch(int conv_dim, int val_dim, int Hv) {
    const size_t need_conv = alloc_R * size_t(conv_dim);
    if (need_conv > dn_cap_conv_elems) {
      free_tracked_buf(dn_qkv_buf);
      free_tracked_buf(dn_conv_out_buf);
      dn_qkv_buf = alloc_shared(need_conv * sizeof(float));       // holds half OR float in pure-FP32 test
      dn_conv_out_buf = alloc_shared(need_conv * sizeof(float));  // exact FP32 conv1d+SiLU output
      dn_cap_conv_elems = need_conv;
    }
    const size_t need_val = alloc_R * size_t(val_dim);
    if (need_val > dn_cap_val_elems) {
      free_tracked_buf(dn_z_buf);
      free_tracked_buf(dn_out_buf);
      dn_z_buf = alloc_shared(need_val * sizeof(float));    // holds half OR float
      dn_out_buf = alloc_shared(need_val * sizeof(float));  // holds half OR float
      dn_cap_val_elems = need_val;
    }
    const size_t need_ab = alloc_R * size_t(2 * Hv);
    if (need_ab > dn_cap_ab_elems) {
      free_tracked_buf(dn_ab_buf);
      dn_ab_buf = alloc_shared(need_ab * sizeof(float));
      dn_cap_ab_elems = need_ab;
    }
  }

  void ensure_ple_scratch(int ple_dim) {
    const size_t need_mid = alloc_R * size_t(ple_dim);
    if (need_mid > ple_cap_mid_elems) {
      free_tracked_buf(ple_mid_buf);
      ple_mid_buf = alloc_shared(need_mid * sizeof(float));
      ple_cap_mid_elems = need_mid;
    }
    if (!ple_tmp_h_buf) {
      ple_tmp_h_buf = alloc_shared(alloc_R * size_t(cfg.hidden_size) * sizeof(float));
    }
  }

  void ensure_logits_buf(int rows) {
    if (rows <= logits_buf_rows && logits_buf) return;
    const int target = (rows <= 1) ? 1 : VMAX;
    free_tracked_buf(logits_buf);
    logits_buf = alloc_shared(size_t(target) * size_t(cfg.vocab_size) * 4);
    logits_buf_rows = target;
  }

  void ensure_part_buf(int rows) {
    if (rows <= part_buf_rows && part_buf) return;
    const int target = (rows <= 1) ? 1 : VMAX;
    const size_t max_chunks = size_t((cfg.vocab_size + 31) / 32);
    free_tracked_buf(part_buf);
    part_buf = alloc_shared(size_t(target) * max_chunks * 16);
    part_buf_rows = target;
  }

  void ensure_screen_head_bufs() {
    if (!lo_buf) lo_buf = alloc_shared(size_t(VMAX) * size_t((cfg.vocab_size + 31) / 32 + 1) * 16);
    if (!hb_buf) hb_buf = alloc_shared(size_t(VMAX) * 8);
  }

  void ensure_sq8_screen_scratch() {
    const int nch = (cfg.vocab_size + HC - 1) / HC;
    if (!sq8_xperp_buf) sq8_xperp_buf = alloc_private(size_t(VMAX) * size_t(cfg.hidden_size) * 2);
    if (!sq8_c_buf) sq8_c_buf = alloc_private(size_t(VMAX) * 128 * 4);
    if (!sq8_xbn_buf) sq8_xbn_buf = alloc_private(size_t(VMAX) * 16 * 4);
    if (!sq8_lo_buf) sq8_lo_buf = alloc_private(size_t(VMAX) * size_t(nch) * 6 * 4);
    if (!sq8_hb_buf) sq8_hb_buf = alloc_private(size_t(VMAX) * 4);
  }

  void ensure_verify_attn_bufs() {
    if (verify_attn_bufs_ready) return;
    const size_t op_dec = std::max(
        size_t(DEC_SPLIT) * size_t(cfg.num_heads) * size_t(max_attn_d) * 4,
        size_t(DEC_SPLIT_GEN) * size_t(cfg.num_heads) * size_t(max_attn_d) * 2);
    const size_t op_ver = size_t(MAX_SPLIT) * size_t(cfg.num_heads) * VMAX * size_t(max_attn_d) * 2;
    const size_t ml_dec = size_t(DEC_SPLIT_GEN) * size_t(cfg.num_heads) * 8;
    const size_t ml_ver = size_t(MAX_SPLIT) * size_t(cfg.num_heads) * VMAX * 8;
    if (!Op_buf || size_t(Op_buf.length) < std::max(op_dec, op_ver)) {
      free_tracked_buf(Op_buf);
      Op_buf = alloc_private(std::max(op_dec, op_ver));
    }
    if (!ML_buf || size_t(ML_buf.length) < std::max(ml_dec, ml_ver)) {
      free_tracked_buf(ML_buf);
      ML_buf = alloc_private(std::max(ml_dec, ml_ver));
    }
    verify_attn_bufs_ready = true;
  }

  void ensure_lora_tmp() {
    if (!lora_tmp) lora_tmp = alloc_shared(alloc_R * 64 * 4);
  }

  id<MTLBuffer> wrap_or_copy_buffer(const void* ptr, size_t bytes, bool zero_copy) {
    const size_t sz = std::max<size_t>(bytes, 16);
    const size_t ps = size_t(getpagesize());
    if (zero_copy && ptr && bytes >= ps &&
        (uintptr_t(ptr) % ps) == 0 && (bytes % ps) == 0) {
      id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:const_cast<void*>(ptr)
                                               length:bytes
                                              options:MTLResourceStorageModeShared
                                          deallocator:nil];
      if (b) return b;
    }
    if (!zero_copy && ptr && bytes >= 65536) {
      // Upload large non-zero-copy MoE weight tensors into MTLStorageModePrivate for lossless compression & peak BW!
      id<MTLBuffer> b = alloc_private(sz);
      upload_to_private(b, ptr, bytes);
      return b;
    }
    id<MTLBuffer> b = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
    if (!b) die("Metal MoE buffer allocation failed (" + std::to_string(sz) + " bytes)");
    if (ptr && bytes > 0) memcpy(b.contents, ptr, bytes);
    if (sz > bytes) memset((char*)b.contents + bytes, 0, sz - bytes);
    total_vram_bytes += sz;
    return b;
  }

  void ensure_moe_scratch(int top_k, int moe_inter, int shared_inter, bool need_shared_out) {
    if (!moe_dummy_f32) moe_dummy_f32 = alloc_shared(16);
    const size_t max_slots = std::max<size_t>(512, alloc_R * size_t(top_k));
    if (max_slots > moe_cap_slots) {
      free_tracked_buf(moe_ids_buf);
      free_tracked_buf(moe_wts_buf);
      free_tracked_buf(moe_s_tok);
      free_tracked_buf(moe_s_slot);
      free_tracked_buf(moe_s_wt);
      moe_ids_buf = alloc_shared(max_slots * sizeof(uint32_t));
      moe_wts_buf = alloc_shared(max_slots * sizeof(float));
      moe_s_tok = alloc_private(max_slots * sizeof(uint32_t));
      moe_s_slot = alloc_private(max_slots * sizeof(uint32_t));
      moe_s_wt = alloc_private(max_slots * sizeof(float));
      moe_cap_slots = max_slots;
    }
    const size_t need_tiles = 256 + (max_slots / 32) + 16;
    if (need_tiles > moe_cap_tiles) {
      free_tracked_buf(moe_t_expert);
      free_tracked_buf(moe_t_start);
      free_tracked_buf(moe_t_count);
      moe_t_expert = alloc_private(need_tiles * sizeof(uint32_t));
      moe_t_start = alloc_private(need_tiles * sizeof(uint32_t));
      moe_t_count = alloc_private(need_tiles * sizeof(uint32_t));
      moe_cap_tiles = need_tiles;
    }
    if (!moe_b_expert) {
      moe_b_expert = alloc_private(256 * sizeof(uint32_t));
      moe_b_start = alloc_private(256 * sizeof(uint32_t));
      moe_b_count = alloc_private(256 * sizeof(uint32_t));
      moe_b_meta = alloc_private(16);
    }
    // Cap batched MoE prefill chunk at 16,384 slots (M=2048 for top_k=8 -> ~128 tok/expert = 1 full NAX tile!)
    // Reuses a single ~93 MB private moe_io_buf for both gathered X and sorted Y_down (zero atomics, 1x weight pass!)
    const size_t chunk_slots = std::min<size_t>(16384, max_slots) + 128;
    const size_t need_mid = chunk_slots * size_t(moe_inter);
    if (need_mid > moe_cap_mid_elems) {
      free_tracked_buf(moe_mid_buf);
      moe_mid_buf = alloc_private(need_mid * sizeof(uint16_t));
      moe_cap_mid_elems = need_mid;
    }
    const size_t need_io = std::max(chunk_slots, size_t(64) * size_t(top_k)) * size_t(cfg.hidden_size);
    if (need_io > moe_cap_io_elems) {
      free_tracked_buf(moe_io_buf);
      moe_io_buf = alloc_private(need_io * sizeof(uint16_t));
      moe_cap_io_elems = need_io;
    }
    if (shared_inter > 0) {
      const size_t need_sh = alloc_R * size_t(shared_inter);
      if (need_sh > moe_cap_shared_ff_elems) {
        free_tracked_buf(moe_shared_ff);
        moe_shared_ff = alloc_private(need_sh * sizeof(uint16_t));
        moe_cap_shared_ff_elems = need_sh;
      }
    }
    if (need_shared_out && !moe_shared_out) {
      moe_shared_out = alloc_private(alloc_R * size_t(cfg.hidden_size) * sizeof(uint16_t));
    }
  }

  void add_pso(id<MTLLibrary> lib, const std::string& name) {
    NSError* err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:@(name.c_str())];
    if (!fn) die("Metal function not found: " + name);
    MTLComputePipelineDescriptor* pd = [MTLComputePipelineDescriptor new];
    pd.computeFunction = fn;
    pd.label = @(name.c_str());
    id<MTLComputePipelineState> st =
        [dev newComputePipelineStateWithDescriptor:pd options:MTLPipelineOptionNone reflection:nil error:&err];
    if (!st) die("Pipeline creation failed for " + name + ": " +
                 (err ? err.localizedDescription.UTF8String : "unknown"));
    pso[name] = st;
  }

  std::string qtag() const { return cfg.quant_mode == SG_QUANT_Q4_0 ? "q4_0" : "q4_affine"; }
  static const char* act_epi_for(int act) { return act == SG_ACT_GEGLU ? "_geglu" : "_swiglu"; }
  const char* act_epi() const { return act_epi_for(cfg.activation_type); }

  static std::string default_metal_path() {
    Dl_info info{};
    if (dladdr((void*)&sg_engine_create, &info) && info.dli_fname) {
      std::string p(info.dli_fname);
      auto slash = p.find_last_of('/');
      if (slash != std::string::npos) return p.substr(0, slash) + "/sg_metal.metal";
    }
    return "sg_metal.metal";
  }

  EngineImpl(const sg_model_config& c, const char* metal_path) : cfg(c) {
    if (cfg.head_dim != 64 && cfg.head_dim != 128 && cfg.head_dim != 256 && cfg.head_dim != 512)
      die("head_dim must be 64, 128, 256, or 512");
    if (cfg.hidden_size <= 0 || (cfg.hidden_size % 64) != 0) die("hidden_size must be a positive multiple of 64");
    if (cfg.intermediate_size < 0 || (cfg.intermediate_size % 64) != 0)
      die("intermediate_size must be 0 or a positive multiple of 64");
    if (cfg.num_heads <= 0 || cfg.num_kv_heads <= 0 || (cfg.num_heads % cfg.num_kv_heads) != 0)
      die("num_heads must be a positive multiple of num_kv_heads");
    const int gqa = cfg.num_heads / cfg.num_kv_heads;
    if (cfg.quant_mode != SG_QUANT_Q4_0 && cfg.quant_mode != SG_QUANT_Q4_AFFINE)
      die("invalid quant_mode");
    if (cfg.activation_type != SG_ACT_SWIGLU && cfg.activation_type != SG_ACT_GEGLU)
      die("invalid activation_type (supported: 0=SWIGLU, 1=GEGLU)");
    if (cfg.sliding_window < 0) die("sliding_window must be >= 0");
    if (cfg.kv_mode != SG_KV_FP16 && cfg.kv_mode != SG_KV_KIVI_Q4 && cfg.kv_mode != SG_KV_Q8)
      die("invalid kv_mode (supported: 0=SG_KV_FP16, 1=SG_KV_KIVI_Q4, 2=SG_KV_Q8)");

    kivi_n_sinks = (cfg.kivi_n_sinks > 0) ? cfg.kivi_n_sinks : 4;
    kivi_S_cap = std::max(kivi_n_sinks, 4);
    kivi_R_win = (cfg.kivi_residual_window > 0) ? cfg.kivi_residual_window : 64;
    if ((kivi_R_win % KIVI_GK) != 0) die("kivi_residual_window must be a multiple of 64");
    kivi_R_cap = int(align_up(size_t(kivi_R_win) + 128, KIVI_GK));  // default 192 = 3 * 64
    kivi_res_valid_start = kivi_n_sinks;

    layer_windows.assign(size_t(cfg.num_layers), cfg.sliding_window);
    if (cfg.layer_window_sizes != nullptr) {
      for (int l = 0; l < cfg.num_layers; ++l) {
        if (cfg.layer_window_sizes[l] < 0) die("layer_window_sizes entries must be >= 0");
        layer_windows[size_t(l)] = cfg.layer_window_sizes[l];
      }
    }
    cfg.layer_window_sizes = nullptr;  // never retain caller pointer after copy

    dev = MTLCreateSystemDefaultDevice();
    if (!dev) die("No Metal GPU device available");
    queue = [dev newCommandQueue];
    if (!queue) die("Failed to create Metal command queue");
    supports_nax = [dev supportsFamily:MTLGPUFamilyApple10];

    std::string mpath = (metal_path && metal_path[0]) ? std::string(metal_path) : default_metal_path();
    NSError* err = nil;
    NSString* src = [NSString stringWithContentsOfFile:@(mpath.c_str())
                                              encoding:NSUTF8StringEncoding
                                                 error:&err];
    if (!src) die("Cannot read Metal shader source at " + mpath);
    MTLCompileOptions* opts = [MTLCompileOptions new];
    opts.languageVersion = MTLLanguageVersion4_0;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (!lib) {
      die("Metal 4 shader compilation failed: " +
          std::string(err ? err.localizedDescription.UTF8String : "unknown"));
    }

    const std::string qt = qtag();
    add_pso(lib, "embed_f16");
    add_pso(lib, "embed_" + qt);
    add_pso(lib, "embed_q8_affine");
    add_pso(lib, "embed_q8_bp4");
    add_pso(lib, "rmsnorm_f32");
    add_pso(lib, "residual_rmsnorm");
    add_pso(lib, "repack_q4_tile_" + qt);
    add_pso(lib, "kv_copy_rows");
    for (const char* sfx : {"_s2", "_s4", "_s8", "_1sg"}) {
      for (const char* epi : {"", "_swiglu", "_geglu", "_f32", "_res", "_argmax"}) {
        add_pso(lib, "qgemv_tm_" + qt + epi + sfx);
      }
    }
    for (const std::string& name : {
             std::string("8_m16"), std::string("8_m16_swiglu"), std::string("8_m16_geglu"),
             std::string("8_m16_res"), std::string("4_m16"), std::string("4_m16_f32"),
             std::string("4_m16_swiglu"), std::string("4_m16_geglu"), std::string("4_m16_res"),
             std::string("4_m16_head"), std::string("4_m16_argmax"), std::string("4_m32"),
             std::string("4_m32_f32"), std::string("4_m32_swiglu"), std::string("4_m32_geglu"),
             std::string("4_m32_res"), std::string("4_m32_head"), std::string("4_m32_argmax"),
             std::string("4_m64"), std::string("4_m64_f32"), std::string("4_m64_swiglu"),
             std::string("4_m64_geglu"), std::string("4_m64_res")}) {
      add_pso(lib, "qgemm_vk_" + qt + "_" + name);
    }
    for (const std::string& name : {
             std::string("32_32"), std::string("32_32_f32"), std::string("32_32_swiglu"),
             std::string("32_32_geglu"), std::string("32_32_res")}) {
      add_pso(lib, "qgemm_r_" + qt + "_" + name);
    }
    // Native Q8 affine (bits=8, gs=64) tile-major pipelines for mixed-precision dense MLP & Q8 lm_head
    add_pso(lib, "repack_q8_tile_affine");
    for (const char* sfx : {"_s2", "_s4", "_s8"}) {
      for (const char* epi : {"", "_swiglu", "_geglu", "_f32", "_res", "_argmax"}) {
        add_pso(lib, std::string("qgemv_tm_q8_affine") + epi + sfx);
      }
      add_pso(lib, std::string("qgemv_tm_bp4_affine_f32") + sfx);
    }
    for (const std::string& name : {
             std::string("8_m16"), std::string("8_m16_swiglu"), std::string("8_m16_geglu"),
             std::string("8_m16_res"), std::string("4_m16"), std::string("4_m16_f32"),
             std::string("4_m16_swiglu"), std::string("4_m16_geglu"), std::string("4_m16_res"),
             std::string("4_m16_argmax"), std::string("4_m32"), std::string("4_m32_f32"),
             std::string("4_m32_swiglu"), std::string("4_m32_geglu"), std::string("4_m32_res"),
             std::string("4_m32_argmax"), std::string("4_m64"), std::string("4_m64_f32"),
             std::string("4_m64_swiglu"), std::string("4_m64_geglu"), std::string("4_m64_res")}) {
      add_pso(lib, "qgemm_vk_q8_affine_" + name);
    }
    add_pso(lib, "qgemm_vk_bp4_affine_4_m16_f32");
    add_pso(lib, "qgemm_vk_bp4_affine_4_m32_f32");
    add_pso(lib, "qgemm_vk_bp4_affine_4_m64_f32");
    add_pso(lib, "sq8_prep_x_pca");
    add_pso(lib, "sq8_pca_and_lo_subblock");
    add_pso(lib, "sq8_head_bound_top2_q8_bp4");
    add_pso(lib, "sq8_head_rescore_top2_q8_bp4");
    add_pso(lib, "sq8_dense_q8_bp4_f32");
    add_pso(lib, "sq8_dense_q8_bp4_batch_f32");
    // Round 22: Native heterogeneous rotating Q8 KV + zero-copy B=1..8 shared-prefix batched decode
    add_pso(lib, "qk_norm_rope_kv_write_q8");
    add_pso(lib, "qk_norm_rope_kv_write_batch_f16");
    add_pso(lib, "dequant_kv_q8_to_f16");
    add_pso(lib, "kv_copy_rows_q8");
    for (const char* dt : {"64", "128", "256", "512"}) {
      add_pso(lib, std::string("attn_dec_batch_q8_d") + dt + "_g1");
      add_pso(lib, std::string("attn_dec_batch_f16_d") + dt + "_g1");
      add_pso(lib, std::string("attn_merge_batch_d") + dt);
    }
    for (const char* dt : {"128", "256", "512"}) {
      add_pso(lib, std::string("attn_dec_batch_q8_d") + dt + "_g2");
      add_pso(lib, std::string("attn_dec_batch_f16_d") + dt + "_g2");
    }
    for (const std::string& name : {
             std::string("32_32"), std::string("32_32_f32"), std::string("32_32_swiglu"),
             std::string("32_32_geglu"), std::string("32_32_res")}) {
      add_pso(lib, "qgemm_r_q8_affine_" + name);
    }
    // Sparse MoE Metal 4 pipelines (native 4-bit affine gs=64 & gs=128 + Batched NAX prefill)
    add_pso(lib, "argmax_final_margin");
    add_pso(lib, "moe_router_topk_dec");
    add_pso(lib, "moe_router_topk_f32_x32");
    add_pso(lib, "moe_router_topk_f32_x16");
    add_pso(lib, "moe_router_nax_topk");
    add_pso(lib, "tap_pack_f32_to_f16");
    add_pso(lib, "tap_pack_f16_to_f16");
    add_pso(lib, "moe_qgemv_gate_up_swiglu_g64");
    add_pso(lib, "moe_qgemv_gate_up_geglu_g64");
    add_pso(lib, "moe_qgemv_gate_up_swiglu_g128");
    add_pso(lib, "moe_qgemv_gate_up_geglu_g128");
    add_pso(lib, "moe_qgemv_down_reduce_add_g64");
    add_pso(lib, "moe_qgemv_down_reduce_set_g64");
    add_pso(lib, "moe_qgemv_down_reduce_add_g128");
    add_pso(lib, "moe_qgemv_down_reduce_set_g128");
    add_pso(lib, "moe_build_buckets");
    add_pso(lib, "moe_build_buckets_tiled");
    add_pso(lib, "moe_gather_x_u4");
    add_pso(lib, "moe_grouped_gate_up_swiglu_g64");
    add_pso(lib, "moe_grouped_gate_up_geglu_g64");
    add_pso(lib, "moe_grouped_gate_up_swiglu_g128");
    add_pso(lib, "moe_grouped_gate_up_geglu_g128");
    add_pso(lib, "moe_grouped_down_reduce_g64");
    add_pso(lib, "moe_grouped_down_reduce_g128");
    add_pso(lib, "moe_nax_proj_g64");
    add_pso(lib, "moe_nax_up_swiglu_g64");
    add_pso(lib, "moe_nax_up_geglu_g64");
    add_pso(lib, "moe_nax_proj_g128");
    add_pso(lib, "moe_nax_up_swiglu_g128");
    add_pso(lib, "moe_nax_up_geglu_g128");
    add_pso(lib, "moe_weighted_reduce_add");
    add_pso(lib, "moe_weighted_reduce_set");
    add_pso(lib, "moe_slot_reduce_add");
    add_pso(lib, "moe_slot_reduce_set");
    add_pso(lib, "moe_zero_f32");
    add_pso(lib, "moe_gated_shared_add");
    add_pso(lib, "qk_norm_rope_kv_write");
    if (gqa == 1 || gqa == 2 || gqa == 4 || gqa == 8) {
      add_pso(lib, "attn_dec_g" + std::to_string(gqa));
    }
    if (gqa == 1 || gqa == 2 || gqa == 4) {
      add_pso(lib, "fused_qk_rope_attn_dec_g" + std::to_string(gqa));
    }
    add_pso(lib, "attn_merge");
    add_pso(lib, "attn_merge_h4");
    add_pso(lib, "attn_verify_sg2");
    add_pso(lib, "attn_verify_sg4");
    add_pso(lib, "attn_verify_sg8");
    add_pso(lib, "attn_merge_v");
    add_pso(lib, "attn_prefill");
    add_pso(lib, "head_lo");
    add_pso(lib, "head_bound");
    add_pso(lib, "head_rescore");
    add_pso(lib, "argmax_logits_chunk");
    add_pso(lib, "argmax_final");
    add_pso(lib, "lora_down_f16");
    add_pso(lib, "lora_up_add_f16");
    add_pso(lib, "lora_up_add_f32");

    // KIVI Q4 KV Cache pipelines
    add_pso(lib, "qk_norm_rope_kivi_m1");
    add_pso(lib, "kivi_q4_quantize_block_k");
    add_pso(lib, "kivi_q4_quantize_block_v");
    add_pso(lib, "kivi_copy_chunk_to_fp16");
    add_pso(lib, "attn_dec_kivi_q4_g1");
    add_pso(lib, "attn_dec_kivi_q4_g2");
    add_pso(lib, "attn_dec_kivi_q4_g4");
    add_pso(lib, "attn_prefill_kivi_q4");

    // Gated DeltaNet recurrent & Chunkwise WY NAX prefill pipelines
    add_pso(lib, "deltanet_ab_proj");
    add_pso(lib, "deltanet_ab_proj_nax");
    add_pso(lib, "deltanet_conv_step");
    add_pso(lib, "deltanet_conv_prefill");
    add_pso(lib, "deltanet_conv_update_state");
    add_pso(lib, "deltanet_sram_recurrence");
    add_pso(lib, "deltanet_cw_stage1");
    add_pso(lib, "deltanet_cw_stage2");
    add_pso(lib, "deltanet_cw_norm");

    // Gemma-4 native layer primitive pipelines
    add_pso(lib, "scale_residual_f32");
    add_pso(lib, "ple_gate_mul");
    add_pso(lib, "ple_proj_f32");
    add_pso(lib, "ple_norm_add_f32");

    // Multi-architecture generalized attention, KIVI D=256, Qwen3.5 q_gate, Gemma-4 norm & softcap
    add_pso(lib, "qk_norm_rope_kv_write_gen");
    add_pso(lib, "mul_sigmoid_gate");
    for (const char* dt : {"64", "128", "256", "512"}) {
      add_pso(lib, std::string("attn_dec_gen_d") + dt);
      add_pso(lib, std::string("attn_merge_gen_d") + dt);
      add_pso(lib, std::string("attn_prefill_gen_d") + dt);
    }
    add_pso(lib, "attn_dec_gen_d256_g1");
    add_pso(lib, "attn_dec_gen_d256_g2");
    add_pso(lib, "attn_dec_gen_d256_g4");
    add_pso(lib, "attn_dec_gen_d512_g1");
    add_pso(lib, "attn_dec_gen_d512_g2");
    add_pso(lib, "attn_merge_gen_h4_d256");
    add_pso(lib, "attn_merge_gen_h4_d512");
    add_pso(lib, "qk_norm_rope_kivi_m1_gen");
    add_pso(lib, "kivi_copy_chunk_to_fp16_gen");
    add_pso(lib, "kivi_q4_quantize_block_k_d256");
    add_pso(lib, "kivi_q4_quantize_block_v_d256");
    add_pso(lib, "attn_dec_kivi_q4_d256");
    add_pso(lib, "attn_prefill_kivi_q4_d256");
    add_pso(lib, "cast_f32_to_f16");
    add_pso(lib, "rmsnorm_f32_out");
    add_pso(lib, "apply_logit_softcap");

    // Precompute NeoX RoPE inv_freq in double -> float32
    inv_freq_buf = alloc_shared((cfg.head_dim / 2) * sizeof(float));
    float* invp = (float*)inv_freq_buf.contents;
    for (int i = 0; i < cfg.head_dim / 2; ++i) {
      invp[i] = float(1.0 / std::pow(double(cfg.rope_theta), double(2 * i) / double(cfg.head_dim)));
    }

    layers.assign(size_t(cfg.num_layers), LayerSlices{});
    max_attn_d = cfg.head_dim;
    max_attn_hkv = cfg.num_kv_heads;
    max_qkv_stride = size_t(cfg.num_heads + 2 * cfg.num_kv_heads) * size_t(cfg.head_dim);
    kv_slot_hkv.assign(size_t(cfg.num_layers), cfg.num_kv_heads);
    kv_slot_d.assign(size_t(cfg.num_layers), cfg.head_dim);
    for (int l = 0; l < cfg.num_layers; ++l) {
      layers[size_t(l)].kv_slot = l;
      auto& at = layers[size_t(l)].attn;
      at.head_dim = cfg.head_dim;
      at.num_kv_heads = cfg.num_kv_heads;
      at.rope_theta = cfg.rope_theta;
      at.rotary_dim = cfg.head_dim;
      at.attn_scale = 1.0f / std::sqrt(float(cfg.head_dim));
      at.has_qk_norm = true;
      recompute_layer_attn_flags(at);
    }

    // Dynamic KV cache: start at min(max_seq_len, 512), ring-cap sliding layers, grow granularly > 4K!
    kv_cap = 0;
    rebuild_kv_topology();

    // Allocate initial activation scratch lazily (starts at min(max_batch_tokens, 512), grows on demand!)
    const int init_R = std::min<int>(std::max<int>(cfg.max_batch_tokens, 64), 512);
    ensure_batch_scratch(init_R);

    const size_t dec_splits = (cfg.kv_mode == SG_KV_KIVI_Q4) ? size_t(KIVI_MAX_SPLIT) : size_t(DEC_SPLIT);
    const size_t op_dec = std::max(
        dec_splits * size_t(cfg.num_heads) * size_t(cfg.head_dim) * 4,
        size_t(DEC_SPLIT_GEN) * size_t(cfg.num_heads) * size_t(cfg.head_dim) * 2);
    const size_t ml_dec = size_t(DEC_SPLIT_GEN) * size_t(cfg.num_heads) * 8;
    Op_buf = alloc_private(op_dec);
    ML_buf = alloc_private(ml_dec);

    ensure_part_buf(1);
    if (cfg.head_mode == SG_HEAD_SCREEN_FP16) {
      ensure_logits_buf(1);
      ensure_screen_head_bufs();
    } else if (cfg.head_mode == SG_HEAD_SCREEN_Q8) {
      ensure_logits_buf(1);
      ensure_sq8_screen_scratch();
    }
    tok_buf = alloc_shared(size_t(cfg.max_seq_len + 64) * 4);
    vout_buf = alloc_shared(size_t(VMAX) * 4);
    vmargin_buf = alloc_shared(size_t(VMAX) * 4);
    tr_buf = alloc_shared(3 * size_t(VMAX) * 4);
    pf_sink = alloc_shared(16);

    for (int s = 0; s < SG_ADAPTER_MAX_SLOTS; ++s) {
      lora_slots[s].assign(size_t(cfg.num_layers), std::vector<LoraSlotEntry>(SG_PROJ_COUNT));
    }
  }

  size_t q_bytes(int N, int K, int bits = 4) const {
    return (bits == 8) ? (size_t(N) * size_t(K)) : (size_t(N) * size_t(K / 8) * 4);
  }
  size_t q4_bytes(int N, int K) const { return q_bytes(N, K, 4); }
  size_t sb_bytes(int N, int K) const {
    // Q4_0 (gs=32, 1 fp16/32), Q4_AFFINE (gs=64, 2 fp16/64), and Q8_AFFINE (gs=64, 2 fp16/64) all use N*(K/32)*2 B!
    return size_t(N) * size_t(K / 32) * 2;
  }
  size_t wt_bytes(int N, int K, int bits = 4) const {
    // Unified tile-major layout: 1152 B/tile (4.5 bpw) for Q4, 2176 B/tile (8.5 bpw) for Q8 affine gs=64!
    const size_t tile_b = (bits == 8) ? 2176 : 1152;
    return size_t((N + 31) / 32) * size_t(K / 64) * tile_b;
  }

  void encode_repack_tile(id<MTLComputeCommandEncoder> ce,
                          id<MTLBuffer> stage_q, size_t q_off,
                          id<MTLBuffer> stage_sb, size_t sb_off,
                          id<MTLBuffer> dst_wt, size_t wt_off,
                          int N, int K, int bits = 4) {
    Dims d = make_dims(N, K, 1, 0);
    const std::string kname = (bits == 8) ? std::string("repack_q8_tile_affine")
                                          : ("repack_q4_tile_" + qtag());
    [ce setComputePipelineState:pso[kname]];
    [ce setBuffer:stage_q offset:q_off atIndex:0];
    [ce setBuffer:stage_sb offset:sb_off atIndex:1];
    [ce setBuffer:dst_wt offset:wt_off atIndex:2];
    [ce setBytes:&d length:sizeof(d) atIndex:3];
    [ce dispatchThreadgroups:MTLSizeMake(K / 64, (N + 31) / 32, 1)
      threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  }

  void set_model_extras(const sg_model_extras* ex) {
    if (!ex) die("set_model_extras: extras is NULL");
    extras.embed_scale = (ex->embed_scale == 0.0f) ? 1.0f : ex->embed_scale;
    extras.final_logit_softcap = (ex->final_logit_softcap > 0.0f) ? ex->final_logit_softcap : 0.0f;
    extras.default_has_qk_norm = (ex->default_has_qk_norm != 0);
    extras.default_rotary_dim = ex->default_rotary_dim;
    extras.default_attn_scale = ex->default_attn_scale;
    extras.default_has_q_gate = (ex->default_has_q_gate != 0);

    // Apply defaults cleanly to all layers
    for (int l = 0; l < cfg.num_layers; ++l) {
      auto& at = layers[size_t(l)].attn;
      at.has_qk_norm = extras.default_has_qk_norm;
      at.rotary_dim = (extras.default_rotary_dim > 0) ? extras.default_rotary_dim : at.head_dim;
      at.attn_scale = (extras.default_attn_scale > 0.0f)
                          ? extras.default_attn_scale
                          : (1.0f / std::sqrt(float(at.head_dim)));
      at.has_q_gate = extras.default_has_q_gate;
      if (at.rotary_dim != at.head_dim && at.rotary_dim > 0) {
        free_tracked_buf(at.inv_freq_buf);
        at.inv_freq_buf = build_inv_freq_buf(at.head_dim, at.rotary_dim, at.rope_theta,
                                             at.rope_proportional, at.rope_factor, nullptr);
      }
      recompute_layer_attn_flags(at);
    }
    recompute_max_attn_geometry();
  }

  void set_layer_attn_config(int layer_idx, const sg_layer_attn_config* ac) {
    if (layer_idx < 0 || layer_idx >= cfg.num_layers) die("set_layer_attn_config: invalid layer_idx");
    if (!ac) die("set_layer_attn_config: acfg is NULL");
    auto& at = layers[size_t(layer_idx)].attn;

    const int d = (ac->head_dim > 0) ? ac->head_dim : cfg.head_dim;
    if (d != 64 && d != 128 && d != 256 && d != 512)
      die("set_layer_attn_config: head_dim must be 64, 128, 256, or 512");
    const int hkv = (ac->num_kv_heads > 0) ? ac->num_kv_heads : cfg.num_kv_heads;
    if (hkv <= 0 || (cfg.num_heads % hkv) != 0)
      die("set_layer_attn_config: num_kv_heads must divide num_heads");

    at.head_dim = d;
    at.num_kv_heads = hkv;
    at.rope_theta = (ac->rope_theta > 0.0f) ? ac->rope_theta : cfg.rope_theta;
    at.rope_proportional = (ac->rope_proportional != 0);
    at.rope_factor = (ac->rope_factor > 0.0f) ? ac->rope_factor : 1.0f;
    if (ac->rotary_dim < 0) {
      at.rotary_dim = (extras.default_rotary_dim > 0) ? extras.default_rotary_dim : d;
    } else {
      if (ac->rotary_dim > d || (ac->rotary_dim % 2) != 0)
        die("set_layer_attn_config: rotary_dim must be even and <= head_dim");
      at.rotary_dim = ac->rotary_dim;
    }
    if (ac->attn_scale > 0.0f) {
      at.attn_scale = ac->attn_scale;
    } else if (extras.default_attn_scale > 0.0f) {
      at.attn_scale = extras.default_attn_scale;
    } else {
      at.attn_scale = 1.0f / std::sqrt(float(d));
    }
    at.has_qk_norm = (ac->has_qk_norm < 0) ? extras.default_has_qk_norm : (ac->has_qk_norm != 0);
    at.has_v_norm = (ac->has_v_norm != 0);
    at.k_eq_v = (ac->k_eq_v != 0);
    at.has_q_gate = (ac->has_q_gate < 0) ? extras.default_has_q_gate : (ac->has_q_gate != 0);

    free_tracked_buf(at.inv_freq_buf);
    const bool need_custom_freq =
        (ac->custom_inv_freq != nullptr) || (d != cfg.head_dim) ||
        (std::fabs(at.rope_theta - cfg.rope_theta) > 1e-3f) ||
        (at.rotary_dim != d) || at.rope_proportional ||
        (std::fabs(at.rope_factor - 1.0f) > 1e-6f);
    if (need_custom_freq) {
      at.inv_freq_buf = build_inv_freq_buf(d, at.rotary_dim, at.rope_theta,
                                           at.rope_proportional, at.rope_factor,
                                           ac->custom_inv_freq);
    }
    recompute_layer_attn_flags(at);
    recompute_max_attn_geometry();
    rebuild_kv_topology();
  }

  void set_gemma4_norms(int layer_idx, const sg_gemma4_layer_norms* gn) {
    if (layer_idx < 0 || layer_idx >= cfg.num_layers) die("set_gemma4_norms: invalid layer_idx");
    if (!gn) die("set_gemma4_norms: gn is NULL");
    auto& dst = layers[size_t(layer_idx)].g4_norms;
    free_tracked_buf(dst.post_attn_norm);
    free_tracked_buf(dst.pre_ff_norm_2);
    free_tracked_buf(dst.post_ff_norm_1);
    free_tracked_buf(dst.post_ff_norm_2);
    free_tracked_buf(dst.post_ff_norm);
    dst = Gemma4NormsState{};

    const size_t h_bytes = size_t(cfg.hidden_size) * sizeof(uint16_t);
    auto copy_norm = [&](const uint16_t* src, bool& flag, __strong id<MTLBuffer>& buf) {
      if (!src) return;
      buf = alloc_shared(h_bytes);
      memcpy(buf.contents, src, h_bytes);
      flag = true;
    };
    copy_norm(gn->post_attn_norm_f16, dst.has_post_attn_norm, dst.post_attn_norm);
    copy_norm(gn->pre_ff_norm_2_f16, dst.has_pre_ff_norm_2, dst.pre_ff_norm_2);
    copy_norm(gn->post_ff_norm_1_f16, dst.has_post_ff_norm_1, dst.post_ff_norm_1);
    copy_norm(gn->post_ff_norm_2_f16, dst.has_post_ff_norm_2, dst.post_ff_norm_2);
    copy_norm(gn->post_ff_norm_f16, dst.has_post_ff_norm, dst.post_ff_norm);
    dst.router_on_unnormed_h = (gn->router_on_unnormed_h != 0);

    if (dst.has_post_attn_norm || dst.has_post_ff_norm) {
      ensure_g4_norm_scratch(dst.has_post_ff_norm_1 || dst.has_post_ff_norm_2 || dst.has_pre_ff_norm_2);
    }
  }

  void begin_load(const uint8_t* layer_has_dense_mlp) {
    const int H = cfg.hidden_size, L = cfg.num_layers, I = cfg.intermediate_size;
    const int Hq = cfg.num_heads, V = cfg.vocab_size;

    // Free any previously loaded weight buffers cleanly
    free_tracked_buf(norms_buf);
    free_tracked_buf(embed_f16);
    free_tracked_buf(head_err);
    free_tracked_buf(wt_buf);
    free_tracked_buf(sq8_qlo_buf);
    free_tracked_buf(sq8_err_buf);
    free_tracked_buf(sq8_block_ids_buf);
    free_tracked_buf(sq8_pca_qt_buf);
    free_tracked_buf(sq8_pca_wq_buf);
    sq8_ready = false;
    sq8_screen_active_extra_bytes = 0;
    load_stage_q4 = nil;
    load_stage_sb = nil;
    weights_loaded = false;

    recompute_max_attn_geometry();

    // 1. Plan norm offsets (per-layer head_dim D_l for Q/K norms!)
    size_t norm_off = 0;
    if (layers.size() != size_t(L)) layers.assign(size_t(L), LayerSlices{});
    for (int l = 0; l < L; ++l) {
      const int D_l = layers[l].attn.head_dim;
      layers[l].input_norm_off = norm_off; norm_off += align_up(size_t(H) * 2, 256);
      layers[l].post_norm_off = norm_off;  norm_off += align_up(size_t(H) * 2, 256);
      layers[l].q_norm_off = norm_off;     norm_off += align_up(size_t(D_l) * 2, 256);
      layers[l].k_norm_off = norm_off;     norm_off += align_up(size_t(D_l) * 2, 256);
    }
    final_norm_off = norm_off;
    norm_off += align_up(size_t(H) * 2, 256);
    norms_buf = alloc_shared(norm_off);

    // 2. Plan unified tile-major wt_buf offsets (1152 B/tile Q4, 2176 B/tile Q8; ZERO duplicate storage!)
    size_t tot_wt = 0;
    size_t max_layer_q4 = 0, max_layer_sb = 0;
    auto plan = [&](WeightSlice& sl, int N, int K, size_t& lq, size_t& ls, int bits = 4) {
      sl.N = N;
      sl.K = K;
      sl.bits = bits;
      sl.wt_off = tot_wt;
      tot_wt += align_up(wt_bytes(N, K, bits), 256);
      lq += align_up(q_bytes(N, K, bits), 256);
      ls += align_up(sb_bytes(N, K), 256);
    };

    for (int l = 0; l < L; ++l) {
      size_t lq = 0, ls = 0;
      const uint8_t dense_flag = layer_has_dense_mlp ? layer_has_dense_mlp[l] : (I > 0 ? 1 : 0);
      const uint8_t mlp_mode = dense_flag & 3u;
      const int attn_bits = (dense_flag & 4u) ? 8 : 4;
      if (attn_bits == 8 && cfg.quant_mode != SG_QUANT_Q4_AFFINE)
        die("begin_load: Q8 attention (flag bit 4) requires SG_QUANT_Q4_AFFINE");
      if (layers[l].layer_type != SG_LAYER_DELTANET) {
        const auto& at = layers[l].attn;
        const int D_l = at.head_dim;
        const int Hkv_l = at.num_kv_heads;
        const int Q_N = Hq * D_l;
        const bool is_shared_q_only =
            (layers[l].gemma4.shared_kv_from_layer >= 0 && layers[l].gemma4.q_only_proj);
        int qkv_n = is_shared_q_only
                        ? Q_N
                        : ((at.k_eq_v ? (Hq + Hkv_l) : (Hq + 2 * Hkv_l)) * D_l);
        if (at.has_q_gate) qkv_n += Q_N;
        plan(layers[l].qkv, qkv_n, H, lq, ls, attn_bits);
        plan(layers[l].o_proj, H, Q_N, lq, ls, attn_bits);
      }
      if (mlp_mode != 0) {
        if (I <= 0) die("begin_load: dense MLP requested with intermediate_size == 0");
        const int mlp_bits = (mlp_mode == 2) ? 8 : 4;
        if (mlp_bits == 8 && cfg.quant_mode != SG_QUANT_Q4_AFFINE)
          die("begin_load: Q8 dense MLP (flag=2) requires SG_QUANT_Q4_AFFINE");
        layers[l].has_dense_mlp = true;
        plan(layers[l].gate_up, 2 * I, H, lq, ls, mlp_bits);
        plan(layers[l].down_proj, H, I, lq, ls, mlp_bits);
      } else {
        layers[l].has_dense_mlp = false;
      }
      max_layer_q4 = std::max(max_layer_q4, lq);
      max_layer_sb = std::max(max_layer_sb, ls);
    }

    size_t dummy_q = 0, dummy_s = 0;
    const int head_bits = (cfg.head_mode == SG_HEAD_Q8_ARGMAX) ? 8 : 4;
    if ((cfg.head_mode == SG_HEAD_Q8_ARGMAX || cfg.head_mode == SG_HEAD_SCREEN_Q8) &&
        cfg.quant_mode != SG_QUANT_Q4_AFFINE) {
      die("begin_load: SG_HEAD_Q8_ARGMAX / SG_HEAD_SCREEN_Q8 requires SG_QUANT_Q4_AFFINE");
    }
    plan(head_w, V, H, dummy_q, dummy_s, head_bits);

    wt_buf = alloc_private(tot_wt);

    // Reusable single-layer staging buffers (only ~57 MB on Qwen3-4B; holds >=32-row aligned head strips!)
    const int head_strip_rows = int(align_up(size_t(std::min(V, 16384)), 32));
    const size_t stage_q4_sz = std::max(max_layer_q4, align_up(q_bytes(head_strip_rows, H, head_bits), 256));
    const size_t stage_sb_sz = std::max(max_layer_sb, align_up(sb_bytes(head_strip_rows, H), 256));
    load_stage_q4 = [dev newBufferWithLength:std::max<size_t>(stage_q4_sz, 256)
                                     options:MTLResourceStorageModeShared];
    load_stage_sb = [dev newBufferWithLength:std::max<size_t>(stage_sb_sz, 256)
                                     options:MTLResourceStorageModeShared];
    if (!load_stage_q4 || !load_stage_sb) die("Single-layer staging buffer allocation failed");

    load_tot_wt = tot_wt;
    load_norm_off = norm_off;
    load_in_progress = true;
  }

  void load_layer(int layer_idx, const sg_layer_weights* lw) {
    if (!load_in_progress) die("load_layer called outside begin_load/end_load");
    if (layer_idx < 0 || layer_idx >= cfg.num_layers) die("load_layer: invalid layer_idx");
    if (!lw || !lw->input_norm_f16 || !lw->post_norm_f16)
      die("load_layer: missing required input_norm / post_norm pointers");

    const int H = cfg.hidden_size;
    const LayerSlices& ly = layers[size_t(layer_idx)];
    const int D_l = ly.attn.head_dim;
    const bool is_dn = (ly.layer_type == SG_LAYER_DELTANET);
    const bool is_shared_kv = (!is_dn && ly.gemma4.shared_kv_from_layer >= 0);

    char* np = (char*)norms_buf.contents;
    memcpy(np + ly.input_norm_off, lw->input_norm_f16, size_t(H) * 2);
    memcpy(np + ly.post_norm_off, lw->post_norm_f16, size_t(H) * 2);

    struct SliceCopy {
      const WeightSlice* sl;
      size_t stg_q4_off;
      size_t stg_sb_off;
    };
    SliceCopy copies[4];
    int n_copies = 0;
    size_t sq = 0, ss = 0;
    auto add_copy = [&](const WeightSlice* sl, const uint32_t* q_ptr, const uint16_t* sb) {
      const size_t qb = q_bytes(sl->N, sl->K, sl->bits);
      const size_t sbb = sb_bytes(sl->N, sl->K);
      memcpy((char*)load_stage_q4.contents + sq, q_ptr, qb);
      memcpy((char*)load_stage_sb.contents + ss, sb, sbb);
      copies[n_copies++] = {sl, sq, ss};
      sq += align_up(qb, 256);
      ss += align_up(sbb, 256);
    };

    if (!is_dn) {
      if (!lw->qkv_q4 || !lw->qkv_sb || !lw->o_q4 || !lw->o_sb)
        die("load_layer: missing required attention projection weight pointers");
      if (ly.attn.has_qk_norm) {
        if (!lw->q_norm_f16 || (!is_shared_kv && !lw->k_norm_f16))
          die("load_layer: missing required q_norm / k_norm pointers");
        memcpy(np + ly.q_norm_off, lw->q_norm_f16, size_t(D_l) * 2);
        if (lw->k_norm_f16) {
          memcpy(np + ly.k_norm_off, lw->k_norm_f16, size_t(D_l) * 2);
        }
      }
      add_copy(&ly.qkv, lw->qkv_q4, lw->qkv_sb);
      add_copy(&ly.o_proj, lw->o_q4, lw->o_sb);
    }
    if (ly.has_dense_mlp) {
      if (!lw->gate_up_q4 || !lw->gate_up_sb || !lw->down_q4 || !lw->down_sb)
        die("load_layer: missing dense MLP pointers for dense layer");
      add_copy(&ly.gate_up, lw->gate_up_q4, lw->gate_up_sb);
      add_copy(&ly.down_proj, lw->down_q4, lw->down_sb);
    }
    if (n_copies == 0) return;

    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    for (int i = 0; i < n_copies; ++i) {
      encode_repack_tile(ce, load_stage_q4, copies[i].stg_q4_off,
                         load_stage_sb, copies[i].stg_sb_off,
                         wt_buf, copies[i].sl->wt_off,
                         copies[i].sl->N, copies[i].sl->K, copies[i].sl->bits);
    }
    [ce endEncoding];
    [cb commit];
    wait_cb(cb, false);
  }

  void load_head(const uint16_t* embed_f16_ptr, const uint32_t* head_q4_ptr,
                 const uint16_t* head_sb_ptr, const uint16_t* head_err_ptr,
                 const uint16_t* final_norm_ptr) {
    if (!load_in_progress) die("load_head called outside begin_load/end_load");
    if (!final_norm_ptr || !head_q4_ptr || !head_sb_ptr)
      die("load_head: missing required head/final_norm pointers");
    if (cfg.head_mode == SG_HEAD_SCREEN_FP16 && (!embed_f16_ptr || !head_err_ptr))
      die("SG_HEAD_SCREEN_FP16 requires embed_f16 and head_err_f16");
    if (!cfg.use_q4_embed && !embed_f16_ptr)
      die("use_q4_embed == 0 requires embed_f16");

    const int H = cfg.hidden_size, V = cfg.vocab_size;
    memcpy((char*)norms_buf.contents + final_norm_off, final_norm_ptr, size_t(H) * 2);

    if (embed_f16_ptr) {
      free_tracked_buf(embed_f16);
      embed_f16 = alloc_shared(size_t(V) * size_t(H) * 2);
      memcpy(embed_f16.contents, embed_f16_ptr, size_t(V) * size_t(H) * 2);
    }
    if (head_err_ptr) {
      free_tracked_buf(head_err);
      head_err = alloc_shared(size_t(V) * 2);
      memcpy(head_err.contents, head_err_ptr, size_t(V) * 2);
    }

    // Stream lm_head in 32-row-aligned strips so tile boundaries align seamlessly inside wt_buf!
    const size_t row_q4_b = q4_bytes(1, H);
    const size_t row_sb_b = sb_bytes(1, H);
    const int max_rows_q4 = int(size_t(load_stage_q4.length) / row_q4_b);
    const int max_rows_sb = int(size_t(load_stage_sb.length) / row_sb_b);
    const int strip_rows = std::max(32, (std::min(max_rows_q4, max_rows_sb) / 32) * 32);

    for (int r0 = 0; r0 < V; r0 += strip_rows) {
      const int rc = std::min(strip_rows, V - r0);
      const size_t qb = size_t(rc) * row_q4_b;
      const size_t sbb = size_t(rc) * row_sb_b;
      const size_t dst_wt_off = head_w.wt_off + size_t(r0 / 32) * size_t(H / 64) * 1152;
      memcpy(load_stage_q4.contents, (const char*)head_q4_ptr + size_t(r0) * row_q4_b, qb);
      memcpy(load_stage_sb.contents, (const char*)head_sb_ptr + size_t(r0) * row_sb_b, sbb);

      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
      encode_repack_tile(ce, load_stage_q4, 0, load_stage_sb, 0, wt_buf, dst_wt_off, rc, H);
      [ce endEncoding];

      [cb commit];
      wait_cb(cb, false);
    }
  }

  void load_head_q8(const uint32_t* head_q8_ptr, const uint16_t* head_sb_ptr,
                    const uint16_t* final_norm_ptr) {
    if (!load_in_progress) die("load_head_q8 called outside begin_load/end_load");
    if (cfg.head_mode != SG_HEAD_Q8_ARGMAX)
      die("load_head_q8 requires cfg.head_mode == SG_HEAD_Q8_ARGMAX");
    if (!final_norm_ptr || !head_q8_ptr || !head_sb_ptr)
      die("load_head_q8: missing required pointers");

    const int H = cfg.hidden_size, V = cfg.vocab_size;
    memcpy((char*)norms_buf.contents + final_norm_off, final_norm_ptr, size_t(H) * 2);

    const size_t row_q8_b = q_bytes(1, H, 8);
    const size_t row_sb_b = sb_bytes(1, H);
    const int max_rows_q = int(size_t(load_stage_q4.length) / row_q8_b);
    const int max_rows_sb = int(size_t(load_stage_sb.length) / row_sb_b);
    const int strip_rows = std::max(32, (std::min(max_rows_q, max_rows_sb) / 32) * 32);

    for (int r0 = 0; r0 < V; r0 += strip_rows) {
      const int rc = std::min(strip_rows, V - r0);
      const size_t qb = size_t(rc) * row_q8_b;
      const size_t sbb = size_t(rc) * row_sb_b;
      const size_t dst_wt_off = head_w.wt_off + size_t(r0 / 32) * size_t(H / 64) * 2176;
      memcpy(load_stage_q4.contents, (const char*)head_q8_ptr + size_t(r0) * row_q8_b, qb);
      memcpy(load_stage_sb.contents, (const char*)head_sb_ptr + size_t(r0) * row_sb_b, sbb);

      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
      encode_repack_tile(ce, load_stage_q4, 0, load_stage_sb, 0, wt_buf, dst_wt_off, rc, H, 8);
      [ce endEncoding];

      [cb commit];
      wait_cb(cb, false);
    }
  }

  void load_screened_q8_head(const sg_screened_q8_head_desc* d) {
    if (!load_in_progress) die("load_screened_q8_head called outside begin_load/end_load");
    if (cfg.head_mode != SG_HEAD_SCREEN_Q8)
      die("load_screened_q8_head requires cfg.head_mode == SG_HEAD_SCREEN_Q8");
    if (!d || !d->head_qhi_u32 || !d->head_q8_sb_f16 || !d->head_qlo_u8 ||
        !d->final_norm_f16 || !d->block_ids_u32 || !d->err_bounds_f16)
      die("load_screened_q8_head: missing required pointers");
    if (d->num_blocks < 1 || d->num_blocks > 15)
      die("load_screened_q8_head: num_blocks must be in 1..15");
    if (d->act_pca_rank < 0 || d->act_pca_rank > 128)
      die("load_screened_q8_head: act_pca_rank must be in 0..128");
    const int expected_err_cols = d->num_blocks + (d->act_pca_rank > 0 ? 1 : 0);
    if (d->num_err_cols != expected_err_cols)
      die("load_screened_q8_head: num_err_cols mismatch");
    if (d->act_pca_rank > 0 && (!d->act_pca_q_f32 || !d->act_pca_wq_f16))
      die("load_screened_q8_head: act_pca_rank > 0 requires act_pca_q_f32 and act_pca_wq_f16");

    const int H = cfg.hidden_size, V = cfg.vocab_size;
    memcpy((char*)norms_buf.contents + final_norm_off, d->final_norm_f16, size_t(H) * 2);

    // 1. Repack top-4-bit q_hi + exact half2(s_q8, b_q8) into unified tile-major wt_buf (415 MB)
    const size_t row_q4_b = q4_bytes(1, H);
    const size_t row_sb_b = sb_bytes(1, H);
    const int max_rows_q4 = int(size_t(load_stage_q4.length) / row_q4_b);
    const int max_rows_sb = int(size_t(load_stage_sb.length) / row_sb_b);
    const int strip_rows = std::max(32, (std::min(max_rows_q4, max_rows_sb) / 32) * 32);

    for (int r0 = 0; r0 < V; r0 += strip_rows) {
      const int rc = std::min(strip_rows, V - r0);
      const size_t qb = size_t(rc) * row_q4_b;
      const size_t sbb = size_t(rc) * row_sb_b;
      const size_t dst_wt_off = head_w.wt_off + size_t(r0 / 32) * size_t(H / 64) * 1152;
      memcpy(load_stage_q4.contents, (const char*)d->head_qhi_u32 + size_t(r0) * row_q4_b, qb);
      memcpy(load_stage_sb.contents, (const char*)d->head_q8_sb_f16 + size_t(r0) * row_sb_b, sbb);

      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
      encode_repack_tile(ce, load_stage_q4, 0, load_stage_sb, 0, wt_buf, dst_wt_off, rc, H, 4);
      [ce endEncoding];

      [cb commit];
      wait_cb(cb, false);
    }

    // 2. Upload packed low 4-bit nibbles [V, H/2] uint8 (369 MB -> total weights == 784 MB = 0 extra!)
    free_tracked_buf(sq8_qlo_buf);
    free_tracked_buf(sq8_err_buf);
    free_tracked_buf(sq8_block_ids_buf);
    free_tracked_buf(sq8_pca_qt_buf);
    free_tracked_buf(sq8_pca_wq_buf);

    const size_t qlo_b = size_t(V) * size_t(H / 2);
    sq8_qlo_buf = alloc_shared(qlo_b);
    memcpy(sq8_qlo_buf.contents, d->head_qlo_u8, qlo_b);

    const size_t err_b = size_t(V) * size_t(d->num_err_cols) * 2;
    sq8_err_buf = alloc_shared(err_b);
    memcpy(sq8_err_buf.contents, d->err_bounds_f16, err_b);

    const size_t bid_b = size_t(H) * sizeof(uint32_t);
    sq8_block_ids_buf = alloc_shared(bid_b);
    memcpy(sq8_block_ids_buf.contents, d->block_ids_u32, bid_b);

    size_t pca_wq_b = 0;
    if (d->act_pca_rank > 0) {
      const int p_r = d->act_pca_rank;
      // Store Q transposed [p_r, H] FP32 so sq8_prep_x_pca reads are 100% coalesced across 256 threads!
      const size_t qt_b = size_t(p_r) * size_t(H) * sizeof(float);
      sq8_pca_qt_buf = alloc_shared(qt_b);
      float* qt_dst = (float*)sq8_pca_qt_buf.contents;
      for (int k = 0; k < H; ++k) {
        const float* q_row = d->act_pca_q_f32 + size_t(k) * size_t(p_r);
        for (int j = 0; j < p_r; ++j) {
          qt_dst[size_t(j) * size_t(H) + size_t(k)] = q_row[j];
        }
      }
      pca_wq_b = size_t(V) * size_t(p_r) * 2;
      sq8_pca_wq_buf = alloc_shared(pca_wq_b);
      memcpy(sq8_pca_wq_buf.contents, d->act_pca_wq_f16, pca_wq_b);
    }

    sq8_num_blocks = d->num_blocks;
    sq8_num_err_cols = d->num_err_cols;
    sq8_pca_rank = d->act_pca_rank;
    sq8_cert_margin = d->certify_margin;
    sq8_screen_active_extra_bytes = err_b + pca_wq_b;
    sq8_ready = true;
    ensure_sq8_screen_scratch();
  }

  void end_load() {
    if (!load_in_progress) die("end_load called without begin_load");
    load_stage_q4 = nil;
    load_stage_sb = nil;
    load_in_progress = false;

    active_decode_bytes = load_tot_wt + load_norm_off + sq8_screen_active_extra_bytes;
    for (int l = 0; l < cfg.num_layers; ++l) {
      if (layers[size_t(l)].moe.present) active_decode_bytes += layers[size_t(l)].moe.active_bytes;
      if (layers[size_t(l)].deltanet.present) active_decode_bytes += layers[size_t(l)].deltanet.active_bytes;
    }
    weights_loaded = true;
  }

  void set_deltanet_weights(int layer_idx, const sg_deltanet_layer_weights* dn) {
    if (layer_idx < 0 || layer_idx >= cfg.num_layers) die("set_deltanet_weights: invalid layer_idx");
    if (!dn) die("set_deltanet_weights: descriptor is NULL");
    const int H = cfg.hidden_size;
    const int Hk = dn->num_k_heads;
    const int Hv = dn->num_v_heads;
    const int Dk = dn->head_k_dim;
    const int Dv = dn->head_v_dim;
    const int Kc = (dn->conv_kernel_size > 0) ? dn->conv_kernel_size : 4;
    if (Hk <= 0 || Hv <= 0 || (Hv % Hk) != 0) die("set_deltanet_weights: Hv must be positive multiple of Hk");
    if ((Dk != 64 && Dk != 128) || (Dv != 64 && Dv != 128))
      die("set_deltanet_weights: head_k_dim and head_v_dim must be 64 or 128");
    if (Kc < 2 || Kc > 8) die("set_deltanet_weights: conv_kernel_size must be in 2..8");
    const int key_dim = Hk * Dk;
    const int val_dim = Hv * Dv;
    const int conv_dim = 2 * key_dim + val_dim;
    if ((conv_dim % 64) != 0 || (val_dim % 64) != 0)
      die("set_deltanet_weights: conv_dim and Hv*Dv must be multiples of 64");
    if (!dn->qkv_q4 || !dn->qkv_sb || !dn->z_q4 || !dn->z_sb || !dn->out_q4 || !dn->out_sb ||
        !dn->ab_w_f16 || !dn->a_log_f32 || !dn->dt_bias_f32 || !dn->conv_w_f16 || !dn->norm_w_f16)
      die("set_deltanet_weights: missing required weight pointers");

    LayerSlices& ly = layers[size_t(layer_idx)];
    if (ly.deltanet.present) {
      if (active_decode_bytes >= ly.deltanet.active_bytes) {
        active_decode_bytes -= ly.deltanet.active_bytes;
      }
      free_tracked_buf(ly.deltanet.wt);
      free_tracked_buf(ly.deltanet.ab_w);
      free_tracked_buf(ly.deltanet.a_log);
      free_tracked_buf(ly.deltanet.dt_bias);
      free_tracked_buf(ly.deltanet.conv_w);
      free_tracked_buf(ly.deltanet.norm_w);
      free_tracked_buf(ly.deltanet.conv_state);
      free_tracked_buf(ly.deltanet.ssm_state);
    }

    DeltaNetLayerState st{};
    st.present = true;
    st.Hk = Hk;
    st.Hv = Hv;
    st.Dk = Dk;
    st.Dv = Dv;
    st.conv_dim = conv_dim;
    st.conv_k = Kc;
    st.state_fp16 = dn->state_fp16 ? 1 : 0;
    st.norm_eps = (dn->norm_eps > 0.0f) ? dn->norm_eps : cfg.rms_norm_eps;

    // Plan and repack Q4 projections (qkv, z, out) into dedicated unified tile-major private buffer
    size_t tot_wt = 0, tot_q4 = 0, tot_sb = 0;
    size_t qkv_q4_o = 0, qkv_sb_o = 0, z_q4_o = 0, z_sb_o = 0, out_q4_o = 0, out_sb_o = 0;
    auto plan_dn = [&](WeightSlice& sl, int N, int K, size_t& qo, size_t& so) {
      sl.N = N;
      sl.K = K;
      sl.wt_off = tot_wt;
      qo = tot_q4;
      so = tot_sb;
      tot_wt += align_up(wt_bytes(N, K), 256);
      tot_q4 += align_up(q4_bytes(N, K), 256);
      tot_sb += align_up(sb_bytes(N, K), 256);
    };
    plan_dn(st.qkv_w, conv_dim, H, qkv_q4_o, qkv_sb_o);
    plan_dn(st.z_w, val_dim, H, z_q4_o, z_sb_o);
    plan_dn(st.out_w, H, val_dim, out_q4_o, out_sb_o);

    id<MTLBuffer> stage_q4 = [dev newBufferWithLength:tot_q4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> stage_sb = [dev newBufferWithLength:tot_sb options:MTLResourceStorageModeShared];
    if (!stage_q4 || !stage_sb) die("DeltaNet Q4 staging allocation failed");

    memcpy((char*)stage_q4.contents + qkv_q4_o, dn->qkv_q4, q4_bytes(conv_dim, H));
    memcpy((char*)stage_sb.contents + qkv_sb_o, dn->qkv_sb, sb_bytes(conv_dim, H));
    memcpy((char*)stage_q4.contents + z_q4_o, dn->z_q4, q4_bytes(val_dim, H));
    memcpy((char*)stage_sb.contents + z_sb_o, dn->z_sb, sb_bytes(val_dim, H));
    memcpy((char*)stage_q4.contents + out_q4_o, dn->out_q4, q4_bytes(H, val_dim));
    memcpy((char*)stage_sb.contents + out_sb_o, dn->out_sb, sb_bytes(H, val_dim));

    st.wt = alloc_private(tot_wt);

    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    encode_repack_tile(ce, stage_q4, qkv_q4_o, stage_sb, qkv_sb_o, st.wt, st.qkv_w.wt_off, conv_dim, H);
    encode_repack_tile(ce, stage_q4, z_q4_o, stage_sb, z_sb_o, st.wt, st.z_w.wt_off, val_dim, H);
    encode_repack_tile(ce, stage_q4, out_q4_o, stage_sb, out_sb_o, st.wt, st.out_w.wt_off, H, val_dim);
    [ce endEncoding];
    [cb commit];
    wait_cb(cb, false);

    const size_t ab_bytes = size_t(2 * Hv) * size_t(H) * sizeof(uint16_t);
    const size_t hv_f32_bytes = size_t(Hv) * sizeof(float);
    const size_t conv_w_bytes = size_t(conv_dim) * size_t(Kc) * sizeof(uint16_t);
    const size_t norm_w_bytes = size_t(Dv) * sizeof(uint16_t);

    st.ab_w = alloc_shared(ab_bytes);
    memcpy(st.ab_w.contents, dn->ab_w_f16, ab_bytes);
    st.a_log = alloc_shared(hv_f32_bytes);
    memcpy(st.a_log.contents, dn->a_log_f32, hv_f32_bytes);
    st.dt_bias = alloc_shared(hv_f32_bytes);
    memcpy(st.dt_bias.contents, dn->dt_bias_f32, hv_f32_bytes);
    st.conv_w = alloc_shared(conv_w_bytes);
    memcpy(st.conv_w.contents, dn->conv_w_f16, conv_w_bytes);
    st.norm_w = alloc_shared(norm_w_bytes);
    memcpy(st.norm_w.contents, dn->norm_w_f16, norm_w_bytes);

    st.conv_state = alloc_shared(size_t(Kc - 1) * size_t(conv_dim) * sizeof(float));
    const size_t elem_bytes = st.state_fp16 ? sizeof(uint16_t) : sizeof(float);
    st.ssm_state = alloc_shared(size_t(Hv) * size_t(Dv) * size_t(Dk) * elem_bytes);

    st.active_bytes = uint64_t(tot_wt + ab_bytes + 2 * hv_f32_bytes + conv_w_bytes + norm_w_bytes);

    ensure_deltanet_scratch(conv_dim, val_dim, Hv);
    ly.deltanet = std::move(st);
    ly.layer_type = SG_LAYER_DELTANET;
    active_decode_bytes += ly.deltanet.active_bytes;
    rebuild_dn_snap_layout();
    rebuild_kv_topology();
  }

  void set_gemma4_hooks(int layer_idx, const sg_gemma4_layer_hooks* hooks) {
    if (layer_idx < 0 || layer_idx >= cfg.num_layers) die("set_gemma4_hooks: invalid layer_idx");
    if (!hooks) die("set_gemma4_hooks: hooks is NULL");
    LayerSlices& ly = layers[size_t(layer_idx)];
    auto& g4 = ly.gemma4;

    if (hooks->shared_kv_from_layer >= 0) {
      if (hooks->shared_kv_from_layer >= layer_idx)
        die("set_gemma4_hooks: shared_kv_from_layer must be < layer_idx");
      if (layers[size_t(hooks->shared_kv_from_layer)].layer_type != SG_LAYER_ATTENTION)
        die("set_gemma4_hooks: shared_kv_from_layer must point to an attention layer");
    }

    g4.layer_scalar = (hooks->layer_scalar == 0.0f) ? 1.0f : hooks->layer_scalar;
    g4.has_layer_scalar = (std::fabs(g4.layer_scalar - 1.0f) > 1e-7f);
    g4.shared_kv_from_layer = hooks->shared_kv_from_layer;
    g4.q_only_proj = (hooks->q_only_proj != 0);

    free_tracked_buf(g4.ple_gate_w);
    free_tracked_buf(g4.ple_proj_w);
    free_tracked_buf(g4.ple_norm_w);
    free_tracked_buf(g4.ple_embed);
    free_tracked_buf(g4.ple_runtime_in);
    g4.has_ple = false;
    g4.ple_dim = 0;
    g4.ple_has_gate = false;
    g4.ple_has_norm = false;
    g4.ple_has_embed = false;
    g4.ple_has_runtime_in = false;

    if (hooks->ple_dim > 0) {
      const int P = hooks->ple_dim;
      const int H = cfg.hidden_size;
      const int V = cfg.vocab_size;
      if (!hooks->ple_proj_w_f16) die("set_gemma4_hooks: ple_proj_w_f16 required when ple_dim > 0");
      g4.has_ple = true;
      g4.ple_dim = P;
      g4.ple_norm_eps = (hooks->ple_norm_eps > 0.0f) ? hooks->ple_norm_eps : cfg.rms_norm_eps;

      const size_t proj_b = size_t(H) * size_t(P) * sizeof(uint16_t);
      g4.ple_proj_w = alloc_shared(proj_b);
      memcpy(g4.ple_proj_w.contents, hooks->ple_proj_w_f16, proj_b);

      if (hooks->ple_gate_w_f16) {
        const size_t gate_b = size_t(P) * size_t(H) * sizeof(uint16_t);
        g4.ple_gate_w = alloc_shared(gate_b);
        memcpy(g4.ple_gate_w.contents, hooks->ple_gate_w_f16, gate_b);
        g4.ple_has_gate = true;
      }
      if (hooks->ple_has_norm && hooks->ple_norm_w_f16) {
        const size_t norm_b = size_t(H) * sizeof(uint16_t);
        g4.ple_norm_w = alloc_shared(norm_b);
        memcpy(g4.ple_norm_w.contents, hooks->ple_norm_w_f16, norm_b);
        g4.ple_has_norm = true;
      }
      if (hooks->ple_embed_f16) {
        const size_t emb_b = size_t(V) * size_t(P) * sizeof(uint16_t);
        g4.ple_embed = alloc_shared(emb_b);
        memcpy(g4.ple_embed.contents, hooks->ple_embed_f16, emb_b);
        g4.ple_has_embed = true;
      }
      ensure_ple_scratch(P);
    }

    rebuild_kv_topology();
  }

  void set_ple_input(int layer_idx, const uint16_t* ple_in_f16, int m) {
    if (layer_idx < 0 || layer_idx >= cfg.num_layers) die("set_ple_input: invalid layer_idx");
    auto& g4 = layers[size_t(layer_idx)].gemma4;
    if (!g4.has_ple) die("set_ple_input: layer does not have PLE configured");
    if (!ple_in_f16 || m <= 0) {
      free_tracked_buf(g4.ple_runtime_in);
      g4.ple_has_runtime_in = false;
      return;
    }
    const size_t bytes = size_t(m) * size_t(g4.ple_dim) * sizeof(uint16_t);
    if (!g4.ple_runtime_in || size_t(g4.ple_runtime_in.length) < bytes) {
      free_tracked_buf(g4.ple_runtime_in);
      g4.ple_runtime_in = alloc_shared(bytes);
    }
    memcpy(g4.ple_runtime_in.contents, ple_in_f16, bytes);
    g4.ple_has_runtime_in = true;
  }

  void load_weights(const sg_model_weights* w) {
    if (!w || !w->layers || !w->final_norm_f16 || !w->head_q4 || !w->head_sb)
      die("load_weights: missing required weight pointers");
    const int L = cfg.num_layers;
    std::vector<uint8_t> has_dense(size_t(L), 0);
    for (int l = 0; l < L; ++l) {
      if (w->layers[l].gate_up_q4 && w->layers[l].gate_up_sb &&
          w->layers[l].down_q4 && w->layers[l].down_sb) {
        has_dense[size_t(l)] = 1;
      }
    }
    begin_load(has_dense.data());
    for (int l = 0; l < L; ++l) {
      load_layer(l, &w->layers[l]);
    }
    load_head(w->embed_f16, w->head_q4, w->head_sb, w->head_err_f16, w->final_norm_f16);
    end_load();
  }

  Dims make_dims(int N = 0, int K = 0, int M = 1, int pos0 = 0) const {
    Dims d{};
    d.H = uint32_t(cfg.hidden_size);
    d.N = uint32_t(N);
    d.K = uint32_t(K);
    d.M = uint32_t(M);
    d.pos0 = uint32_t(pos0);
    d.Lmax = uint32_t(Lmax);
    d.Hq = uint32_t(cfg.num_heads);
    d.Hkv = uint32_t(cfg.num_kv_heads);
    d.D = uint32_t(cfg.head_dim);
    d.eps = cfg.rms_norm_eps;
    d.nsplit = 1;
    return d;
  }

  void set_moe_weights(int layer_idx, const sg_moe_layer_weights* mw) {
    if (layer_idx < 0 || layer_idx >= cfg.num_layers) die("set_moe_weights: invalid layer_idx");
    if (!mw) die("set_moe_weights: moe descriptor is NULL");
    const int H = cfg.hidden_size;
    const int E = mw->num_experts;
    const int K = mw->top_k;
    const int Im = mw->moe_intermediate_size;
    const int gs = mw->group_size;
    if (E <= 0 || E > 256) die("set_moe_weights: num_experts must be in 1..256");
    if (K <= 0 || K > 16 || K > E) die("set_moe_weights: top_k must be in 1..min(16, E)");
    if (gs != 64 && gs != 128) die("set_moe_weights: group_size must be 64 or 128");
    if (Im <= 0 || (Im % gs) != 0) die("set_moe_weights: moe_intermediate_size must be positive multiple of group_size");
    if ((H % gs) != 0) die("set_moe_weights: hidden_size must be multiple of group_size");
    if (mw->activation_type != SG_ACT_SWIGLU && mw->activation_type != SG_ACT_GEGLU)
      die("set_moe_weights: invalid activation_type");
    if (mw->softmax_mode != SG_MOE_SOFTMAX_POST_TOPK && mw->softmax_mode != SG_MOE_SOFTMAX_PRE_TOPK)
      die("set_moe_weights: invalid softmax_mode");
    if (!mw->router_w_f16 || !mw->w_gate_q4 || !mw->s_gate_f16 || !mw->b_gate_f16 ||
        !mw->w_up_q4 || !mw->s_up_f16 || !mw->b_up_f16 ||
        !mw->w_down_q4 || !mw->s_down_f16 || !mw->b_down_f16)
      die("set_moe_weights: missing required router or expert weight pointers");

    auto& dst = layers[size_t(layer_idx)].moe;
    if (dst.present && active_decode_bytes >= dst.active_bytes) {
      active_decode_bytes -= dst.active_bytes;
    }

    MoeLayerState st{};
    st.present = true;
    st.num_experts = E;
    st.top_k = K;
    st.moe_inter = Im;
    st.group_size = gs;
    st.activation_type = mw->activation_type;
    st.softmax_mode = mw->softmax_mode;
    st.norm_topk_prob = mw->norm_topk_prob ? 1 : 0;
    st.router_norm_eps = mw->router_norm_eps > 0.0f ? mw->router_norm_eps : cfg.rms_norm_eps;
    st.has_router_norm = (mw->router_norm_w_f32 != nullptr);
    st.has_expert_scale = (mw->per_expert_scale_f32 != nullptr);

    const bool zc = (mw->zero_copy != 0);
    const size_t router_bytes = size_t(E) * size_t(H) * sizeof(uint16_t);
    const size_t gu_q4_bytes = size_t(E) * size_t(Im) * size_t(H / 8) * sizeof(uint32_t);
    const size_t gu_sb_bytes = size_t(E) * size_t(Im) * size_t(H / gs) * sizeof(uint16_t);
    const size_t dn_q4_bytes = size_t(E) * size_t(H) * size_t(Im / 8) * sizeof(uint32_t);
    const size_t dn_sb_bytes = size_t(E) * size_t(H) * size_t(Im / gs) * sizeof(uint16_t);

    st.router_w = wrap_or_copy_buffer(mw->router_w_f16, router_bytes, zc);
    if (st.has_router_norm) {
      st.router_norm_w = wrap_or_copy_buffer(mw->router_norm_w_f32, size_t(H) * sizeof(float), false);
    }
    if (st.has_expert_scale) {
      st.per_expert_scale = wrap_or_copy_buffer(mw->per_expert_scale_f32, size_t(E) * sizeof(float), false);
    }

    st.w_gate = wrap_or_copy_buffer(mw->w_gate_q4, gu_q4_bytes, zc);
    st.s_gate = wrap_or_copy_buffer(mw->s_gate_f16, gu_sb_bytes, zc);
    st.b_gate = wrap_or_copy_buffer(mw->b_gate_f16, gu_sb_bytes, zc);

    st.w_up = wrap_or_copy_buffer(mw->w_up_q4, gu_q4_bytes, zc);
    st.s_up = wrap_or_copy_buffer(mw->s_up_f16, gu_sb_bytes, zc);
    st.b_up = wrap_or_copy_buffer(mw->b_up_f16, gu_sb_bytes, zc);

    st.w_down = wrap_or_copy_buffer(mw->w_down_q4, dn_q4_bytes, zc);
    st.s_down = wrap_or_copy_buffer(mw->s_down_f16, dn_sb_bytes, zc);
    st.b_down = wrap_or_copy_buffer(mw->b_down_f16, dn_sb_bytes, zc);

    // Active decode bytes for M=1: router + K active experts (gate + up + down codes & scales/biases)
    const uint64_t one_exp_gu = uint64_t(Im) * uint64_t(H / 8) * 4ULL + uint64_t(Im) * uint64_t(H / gs) * 4ULL;
    const uint64_t one_exp_dn = uint64_t(H) * uint64_t(Im / 8) * 4ULL + uint64_t(H) * uint64_t(Im / gs) * 4ULL;
    st.active_bytes = uint64_t(router_bytes) + uint64_t(K) * (2ULL * one_exp_gu + one_exp_dn);

    // Optional parallel shared dense MLP (repacked Q4_AFFINE gs=64)
    if (mw->shared_intermediate_size > 0) {
      const int Ish = mw->shared_intermediate_size;
      if ((Ish % 64) != 0) die("set_moe_weights: shared_intermediate_size must be multiple of 64");
      if (cfg.quant_mode != SG_QUANT_Q4_AFFINE)
        die("set_moe_weights: parallel shared dense MLP requires SG_QUANT_Q4_AFFINE");
      if (!mw->shared_gate_up_q4 || !mw->shared_gate_up_sb ||
          !mw->shared_down_q4 || !mw->shared_down_sb)
        die("set_moe_weights: missing parallel shared dense MLP weight pointers");

      st.has_shared_mlp = true;
      st.shared_inter = Ish;
      st.has_shared_gate = (mw->shared_gate_w_f16 != nullptr);
      if (st.has_shared_gate) {
        st.shared_gate_w = wrap_or_copy_buffer(mw->shared_gate_w_f16, size_t(H) * sizeof(uint16_t), false);
      }

      const size_t gu_q4_sz = q4_bytes(2 * Ish, H);
      const size_t gu_sb_sz = sb_bytes(2 * Ish, H);
      const size_t dn_q4_sz = q4_bytes(H, Ish);
      const size_t dn_sb_sz = sb_bytes(H, Ish);

      st.shared_gate_up.N = 2 * Ish;
      st.shared_gate_up.K = H;
      st.shared_gate_up.wt_off = 0;

      st.shared_down.N = H;
      st.shared_down.K = Ish;
      st.shared_down.wt_off = align_up(wt_bytes(2 * Ish, H), 256);

      const size_t dn_q4_off = align_up(gu_q4_sz, 256);
      const size_t dn_sb_off = align_up(gu_sb_sz, 256);
      const size_t tot_q4 = dn_q4_off + align_up(dn_q4_sz, 256);
      const size_t tot_sb = dn_sb_off + align_up(dn_sb_sz, 256);
      const size_t tot_wt = st.shared_down.wt_off + align_up(wt_bytes(H, Ish), 256);

      id<MTLBuffer> stage_q4 = [dev newBufferWithLength:tot_q4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> stage_sb = [dev newBufferWithLength:tot_sb options:MTLResourceStorageModeShared];
      if (!stage_q4 || !stage_sb) die("Shared MLP staging allocation failed");
      memcpy((char*)stage_q4.contents, mw->shared_gate_up_q4, gu_q4_sz);
      memcpy((char*)stage_q4.contents + dn_q4_off, mw->shared_down_q4, dn_q4_sz);
      memcpy((char*)stage_sb.contents, mw->shared_gate_up_sb, gu_sb_sz);
      memcpy((char*)stage_sb.contents + dn_sb_off, mw->shared_down_sb, dn_sb_sz);

      st.shared_wt = alloc_private(tot_wt);

      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
      encode_repack_tile(ce, stage_q4, 0, stage_sb, 0, st.shared_wt, st.shared_gate_up.wt_off, 2 * Ish, H);
      encode_repack_tile(ce, stage_q4, dn_q4_off, stage_sb, dn_sb_off, st.shared_wt, st.shared_down.wt_off, H, Ish);
      [ce endEncoding];
      [cb commit];
      wait_cb(cb, false);

      st.active_bytes += uint64_t(tot_wt);
    }

    ensure_moe_scratch(K, Im, st.shared_inter, st.has_shared_gate);
    dst = std::move(st);
    active_decode_bytes += dst.active_bytes;
  }

  void set_moe_router_f32(int layer_idx, const float* router_w_f32) {
    if (layer_idx < 0 || layer_idx >= cfg.num_layers) die("set_moe_router_f32: invalid layer_idx");
    if (!router_w_f32) die("set_moe_router_f32: router_w_f32 is NULL");
    auto& moe = layers[size_t(layer_idx)].moe;
    if (!moe.present) die("set_moe_router_f32: layer has no MoE weights attached");
    const size_t bytes = size_t(moe.num_experts) * size_t(cfg.hidden_size) * sizeof(float);
    free_tracked_buf(moe.router_w_f32);
    moe.router_w_f32 = alloc_private(bytes);
    upload_to_private(moe.router_w_f32, router_w_f32, bytes);
  }

  void ensure_tap_capacity(int needed_tokens) {
    if (!tap_enabled || tap_n_taps <= 0 || needed_tokens <= 0) return;
    if (tap_buf && needed_tokens <= tap_cap_tokens) return;
    const int new_cap = std::max(needed_tokens, std::max(tap_cap_tokens * 2, 64));
    const size_t bytes = size_t(new_cap) * size_t(tap_n_taps) * size_t(cfg.hidden_size) * sizeof(uint16_t);
    free_tracked_buf(tap_buf);
    tap_buf = alloc_shared(bytes);
    tap_cap_tokens = new_cap;
  }

  void set_hidden_taps(const int32_t* layer_indices, int32_t n_layers,
                       int32_t include_final_norm, int32_t max_tokens) {
    tap_layer_slot.assign(size_t(cfg.num_layers), -1);
    tap_captured_tokens = 0;
    const int n_inter = (layer_indices && n_layers > 0) ? int(n_layers) : 0;
    if (n_inter > 8) die("set_hidden_taps: at most 8 intermediate tap layers supported");
    const bool inc_final = (include_final_norm != 0);
    if (n_inter == 0 && !inc_final) {
      tap_enabled = false;
      tap_include_final_norm = false;
      tap_n_taps = 0;
      tap_cap_tokens = 0;
      tap_window_cap = 0;
      free_tracked_buf(tap_buf);
      return;
    }
    for (int i = 0; i < n_inter; ++i) {
      const int li = int(layer_indices[i]);
      if (li < 0 || li >= cfg.num_layers) die("set_hidden_taps: layer index out of range");
      if (tap_layer_slot[size_t(li)] >= 0) die("set_hidden_taps: duplicate layer index");
      tap_layer_slot[size_t(li)] = i;
    }
    tap_include_final_norm = inc_final;
    tap_n_taps = n_inter + (inc_final ? 1 : 0);
    tap_enabled = true;
    tap_cap_tokens = 0;
    tap_window_cap = (max_tokens > 0) ? int(max_tokens) : 0;
    free_tracked_buf(tap_buf);
    if (max_tokens > 0) {
      ensure_tap_capacity(max_tokens);
    }
  }

  // Dispatch Q4 or Q8 affine matmul using unified tile-major wt_buf: Y[M, N] = X[M, K] @ W^T
  // epi: "" (half), "_swiglu"/"_geglu" (half [M, N/2]), "_f32" (float), "_res" (h += acc float), "_argmax"
  void encode_matmul_bufs(id<MTLComputeCommandEncoder> e,
                          id<MTLBuffer> wt,
                          const WeightSlice& ws,
                          id<MTLBuffer> in_buf, size_t in_off,
                          id<MTLBuffer> out_buf, size_t out_off,
                          int M, const char* epi = "") {
    const int N = ws.N, K = ws.K;
    const bool is_q8 = (ws.bits == 8);
    const std::string qt = is_q8 ? std::string("q8_affine") : qtag();
    Dims d = make_dims(N, K, M, 0);

    if (M == 1) {
      const int ng2 = K / 64;
      const int ntiles = (N + 31) / 32;
      int S = 4;
      if (N <= 2560 && ng2 >= 32) {
        S = 8;
      } else if (ng2 < 4) {
        S = 2;
      }
      const std::string kname = "qgemv_tm_" + qt + epi + "_s" + std::to_string(S);
      [e setComputePipelineState:pso[kname]];
      [e setBuffer:wt offset:ws.wt_off atIndex:0];
      [e setBuffer:in_buf offset:in_off atIndex:1];
      [e setBuffer:out_buf offset:out_off atIndex:2];
      [e setBytes:&d length:sizeof(d) atIndex:3];
      [e dispatchThreadgroups:MTLSizeMake(ntiles, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32 * S, 1, 1)];
      return;
    }

    if (M <= 16) {
      const bool wide = (N >= 6144) || !strcmp(epi, "_f32") || !strcmp(epi, "_argmax");
      const int sgk = wide ? 4 : 8;
      const std::string kname = "qgemm_vk_" + qt + "_" + std::to_string(sgk) + "_m16" + epi;
      [e setComputePipelineState:pso[kname]];
      [e setBuffer:in_buf offset:in_off atIndex:0];
      [e setBuffer:wt offset:ws.wt_off atIndex:1];
      [e setBuffer:out_buf offset:out_off atIndex:2];
      [e setBytes:&d length:sizeof(d) atIndex:3];
      if (!is_q8) {
        [e setBuffer:head_err ? head_err : xnorm_buf offset:0 atIndex:4];
        [e setBuffer:xnorm_buf offset:0 atIndex:5];
        [e setBuffer:lo_buf ? lo_buf : xnorm_buf offset:0 atIndex:6];
      }
      [e dispatchThreadgroups:MTLSizeMake(1, (N + 31) / 32, 1)
        threadsPerThreadgroup:MTLSizeMake(32 * sgk, 1, 1)];
      return;
    }

    if (M <= 128 || !strcmp(epi, "_argmax")) {
      const int tm = (M <= 32 || !strcmp(epi, "_argmax")) ? 32 : 64;
      const std::string kname = "qgemm_vk_" + qt + "_4_m" + std::to_string(tm) + epi;
      [e setComputePipelineState:pso[kname]];
      [e setBuffer:in_buf offset:in_off atIndex:0];
      [e setBuffer:wt offset:ws.wt_off atIndex:1];
      [e setBuffer:out_buf offset:out_off atIndex:2];
      [e setBytes:&d length:sizeof(d) atIndex:3];
      if (!is_q8) {
        [e setBuffer:head_err ? head_err : xnorm_buf offset:0 atIndex:4];
        [e setBuffer:xnorm_buf offset:0 atIndex:5];
        [e setBuffer:lo_buf ? lo_buf : xnorm_buf offset:0 atIndex:6];
      }
      [e dispatchThreadgroups:MTLSizeMake((M + tm - 1) / tm, (N + 31) / 32, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      return;
    }

    // TM=32, TN=32, KC=32, SG=2 (64 rows/TG) hits 30.3 TFLOP/s (97.4% M5 Pro peak) on ALL shapes (incl. _f32)!
    const std::string kname = "qgemm_r_" + qt + "_32_32" + epi;
    [e setComputePipelineState:pso[kname]];
    [e setBuffer:in_buf offset:in_off atIndex:0];
    [e setBuffer:wt offset:ws.wt_off atIndex:1];
    [e setBuffer:out_buf offset:out_off atIndex:2];
    [e setBytes:&d length:sizeof(d) atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake((M + 63) / 64, (N + 31) / 32, 1)
      threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
  }

  void encode_matmul(id<MTLComputeCommandEncoder> e, const WeightSlice& ws,
                     id<MTLBuffer> in_buf, size_t in_off,
                     id<MTLBuffer> out_buf, size_t out_off,
                     int M, const char* epi = "") {
    encode_matmul_bufs(e, wt_buf, ws, in_buf, in_off, out_buf, out_off, M, epi);
  }

  MoeDims make_moe_dims(const MoeLayerState& moe, int M) const {
    MoeDims md{};
    md.H = uint32_t(cfg.hidden_size);
    md.I = uint32_t(moe.moe_inter);
    md.E = uint32_t(moe.num_experts);
    md.K = uint32_t(moe.top_k);
    md.M = uint32_t(M);
    md.gs = uint32_t(moe.group_size);
    md.softmax_mode = uint32_t(moe.softmax_mode);
    md.norm_topk_prob = uint32_t(moe.norm_topk_prob);
    md.has_router_norm = moe.has_router_norm ? 1u : 0u;
    md.has_expert_scale = moe.has_expert_scale ? 1u : 0u;
    md.router_eps = moe.router_norm_eps;
    md.max_buckets = uint32_t(std::min(moe.num_experts, M * moe.top_k));
    return md;
  }

  void encode_moe_router(id<MTLComputeCommandEncoder> e, const MoeLayerState& moe,
                         id<MTLBuffer> x_in, size_t x_off,
                         id<MTLBuffer> ids_out, size_t ids_off,
                         id<MTLBuffer> wts_out, size_t wts_off, int M,
                         bool x_is_f32 = false) {
    MoeDims md = make_moe_dims(moe, M);
    if (moe.router_w_f32 && M < 64) {
      [e setComputePipelineState:pso[x_is_f32 ? "moe_router_topk_f32_x32" : "moe_router_topk_f32_x16"]];
      [e setBuffer:x_in offset:x_off atIndex:0];
      [e setBuffer:moe.router_w_f32 offset:0 atIndex:1];
      [e setBuffer:(moe.router_norm_w ? moe.router_norm_w : moe_dummy_f32) offset:0 atIndex:2];
      [e setBuffer:(moe.per_expert_scale ? moe.per_expert_scale : moe_dummy_f32) offset:0 atIndex:3];
      [e setBuffer:ids_out offset:ids_off atIndex:4];
      [e setBuffer:wts_out offset:wts_off atIndex:5];
      [e setBytes:&md length:sizeof(md) atIndex:6];
      [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      return;
    }
    if (M >= 64 && !x_is_f32 && (moe.num_experts % 32) == 0 && moe.num_experts <= 256) {
      [e setComputePipelineState:pso["moe_router_nax_topk"]];
      [e setBuffer:x_in offset:x_off atIndex:0];
      [e setBuffer:moe.router_w offset:0 atIndex:1];
      [e setBuffer:(moe.router_norm_w ? moe.router_norm_w : moe_dummy_f32) offset:0 atIndex:2];
      [e setBuffer:(moe.per_expert_scale ? moe.per_expert_scale : moe_dummy_f32) offset:0 atIndex:3];
      [e setBuffer:ids_out offset:ids_off atIndex:4];
      [e setBuffer:wts_out offset:wts_off atIndex:5];
      [e setBytes:&md length:sizeof(md) atIndex:6];
      [e dispatchThreadgroups:MTLSizeMake((M + 15) / 16, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      return;
    }
    [e setComputePipelineState:pso["moe_router_topk_dec"]];
    [e setBuffer:x_in offset:x_off atIndex:0];
    [e setBuffer:moe.router_w offset:0 atIndex:1];
    [e setBuffer:(moe.router_norm_w ? moe.router_norm_w : moe_dummy_f32) offset:0 atIndex:2];
    [e setBuffer:(moe.per_expert_scale ? moe.per_expert_scale : moe_dummy_f32) offset:0 atIndex:3];
    [e setBuffer:ids_out offset:ids_off atIndex:4];
    [e setBuffer:wts_out offset:wts_off atIndex:5];
    [e setBytes:&md length:sizeof(md) atIndex:6];
    [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }

  void encode_moe_chunk(id<MTLComputeCommandEncoder> e, const MoeLayerState& moe,
                        id<MTLBuffer> x_in, size_t x_off,
                        id<MTLBuffer> h_out, size_t h_off,
                        size_t ids_off, size_t wts_off,
                        int mc, bool overwrite, bool skip_router = false) {
    const int H = cfg.hidden_size;
    const int I = moe.moe_inter;
    const int K = moe.top_k;
    const std::string gs_tag = (moe.group_size == 128) ? "g128" : "g64";
    const std::string act_tag = (moe.activation_type == SG_ACT_GEGLU) ? "geglu" : "swiglu";
    MoeDims md = make_moe_dims(moe, mc);

    // 1. Single-TG GPU Top-K Router (zero CPU sync; skipped when pre-routed on un-normed h for Gemma-4!)
    if (!skip_router) {
      encode_moe_router(e, moe, x_in, x_off, moe_ids_buf, ids_off, moe_wts_buf, wts_off, mc);
    }

    if (mc == 1) {
      // 2. M=1 Fused Gate/Up + GLU -> moe_mid[K, I]
      const std::string gu_name = "moe_qgemv_gate_up_" + act_tag + "_" + gs_tag;
      [e setComputePipelineState:pso[gu_name]];
      [e setBuffer:x_in offset:x_off atIndex:0];
      [e setBuffer:moe_ids_buf offset:ids_off atIndex:1];
      [e setBuffer:moe.w_gate offset:0 atIndex:2];
      [e setBuffer:moe.s_gate offset:0 atIndex:3];
      [e setBuffer:moe.b_gate offset:0 atIndex:4];
      [e setBuffer:moe.w_up offset:0 atIndex:5];
      [e setBuffer:moe.s_up offset:0 atIndex:6];
      [e setBuffer:moe.b_up offset:0 atIndex:7];
      [e setBuffer:moe_mid_buf offset:0 atIndex:8];
      [e setBytes:&md length:sizeof(md) atIndex:9];
      [e dispatchThreadgroups:MTLSizeMake((I + 31) / 32, K, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

      // 3. M=1 Zero-Atomic Weighted Down-Reduce + Residual Add -> h_out[1, H]
      const std::string dn_name =
          std::string("moe_qgemv_down_reduce_") + (overwrite ? "set_" : "add_") + gs_tag;
      [e setComputePipelineState:pso[dn_name]];
      [e setBuffer:moe_mid_buf offset:0 atIndex:0];
      [e setBuffer:moe_ids_buf offset:ids_off atIndex:1];
      [e setBuffer:moe_wts_buf offset:wts_off atIndex:2];
      [e setBuffer:moe.w_down offset:0 atIndex:3];
      [e setBuffer:moe.s_down offset:0 atIndex:4];
      [e setBuffer:moe.b_down offset:0 atIndex:5];
      [e setBuffer:h_out offset:h_off atIndex:6];
      [e setBytes:&md length:sizeof(md) atIndex:7];
      [e dispatchThreadgroups:MTLSizeMake((H + 15) / 16, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      return;
    }

    if (mc >= 32) {
      // M >= 32: Zero-Atomic 2D-Tiled Metal 4 NAX MoE Prefill (BM=64, BN=64, BK=32, 8 KB SRAM, 1 cT!)
      const int total_slots = mc * K;
      const int max_tiles = std::min(total_slots, moe.num_experts + total_slots / 64);

      [e setComputePipelineState:pso["moe_build_buckets_tiled"]];
      [e setBuffer:moe_ids_buf offset:ids_off atIndex:0];
      [e setBuffer:moe_wts_buf offset:wts_off atIndex:1];
      [e setBuffer:moe_b_meta offset:0 atIndex:2];
      [e setBuffer:moe_s_tok offset:0 atIndex:3];
      [e setBuffer:moe_s_slot offset:0 atIndex:4];
      [e setBuffer:moe_t_expert offset:0 atIndex:5];
      [e setBuffer:moe_t_start offset:0 atIndex:6];
      [e setBuffer:moe_t_count offset:0 atIndex:7];
      [e setBytes:&md length:sizeof(md) atIndex:8];
      [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      [e setComputePipelineState:pso["moe_gather_x_u4"]];
      [e setBuffer:x_in offset:x_off atIndex:0];
      [e setBuffer:moe_s_tok offset:0 atIndex:1];
      [e setBuffer:moe_io_buf offset:0 atIndex:2];
      [e setBytes:&md length:sizeof(md) atIndex:3];
      [e dispatchThreads:MTLSizeMake(H / 8, total_slots, 1)
        threadsPerThreadgroup:MTLSizeMake(std::min(256, H / 8), 1, 1)];

      // Gate: moe_mid = x_sorted @ W_gate^T (execution_simdgroups<4>, tg.x = tile_id for 100% L2 W hit!)
      [e setComputePipelineState:pso["moe_nax_proj_" + gs_tag]];
      [e setBuffer:moe_io_buf offset:0 atIndex:0];
      [e setBuffer:moe_b_meta offset:0 atIndex:1];
      [e setBuffer:moe_t_expert offset:0 atIndex:2];
      [e setBuffer:moe_t_start offset:0 atIndex:3];
      [e setBuffer:moe_t_count offset:0 atIndex:4];
      [e setBuffer:moe.w_gate offset:0 atIndex:5];
      [e setBuffer:moe.s_gate offset:0 atIndex:6];
      [e setBuffer:moe.b_gate offset:0 atIndex:7];
      [e setBuffer:moe_mid_buf offset:0 atIndex:8];
      [e setBytes:&md length:sizeof(md) atIndex:9];
      [e dispatchThreadgroups:MTLSizeMake(max_tiles, (I + 63) / 64, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

      // Up + fused in-place GLU: moe_mid = GLU(moe_mid, x_sorted @ W_up^T)
      [e setComputePipelineState:pso["moe_nax_up_" + act_tag + "_" + gs_tag]];
      [e setBuffer:moe_io_buf offset:0 atIndex:0];
      [e setBuffer:moe_b_meta offset:0 atIndex:1];
      [e setBuffer:moe_t_expert offset:0 atIndex:2];
      [e setBuffer:moe_t_start offset:0 atIndex:3];
      [e setBuffer:moe_t_count offset:0 atIndex:4];
      [e setBuffer:moe.w_up offset:0 atIndex:5];
      [e setBuffer:moe.s_up offset:0 atIndex:6];
      [e setBuffer:moe.b_up offset:0 atIndex:7];
      [e setBuffer:moe_mid_buf offset:0 atIndex:8];
      [e setBytes:&md length:sizeof(md) atIndex:9];
      [e dispatchThreadgroups:MTLSizeMake(max_tiles, (I + 63) / 64, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

      // Down: moe_io_buf = moe_mid @ W_down^T (swap K_in=I, N_out=H in md_dn!)
      MoeDims md_dn = md;
      md_dn.H = uint32_t(I);
      md_dn.I = uint32_t(H);
      [e setComputePipelineState:pso["moe_nax_proj_" + gs_tag]];
      [e setBuffer:moe_mid_buf offset:0 atIndex:0];
      [e setBuffer:moe_b_meta offset:0 atIndex:1];
      [e setBuffer:moe_t_expert offset:0 atIndex:2];
      [e setBuffer:moe_t_start offset:0 atIndex:3];
      [e setBuffer:moe_t_count offset:0 atIndex:4];
      [e setBuffer:moe.w_down offset:0 atIndex:5];
      [e setBuffer:moe.s_down offset:0 atIndex:6];
      [e setBuffer:moe.b_down offset:0 atIndex:7];
      [e setBuffer:moe_io_buf offset:0 atIndex:8];
      [e setBytes:&md_dn length:sizeof(md_dn) atIndex:9];
      [e dispatchThreadgroups:MTLSizeMake(max_tiles, (H + 63) / 64, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

      const std::string red_name = overwrite ? "moe_weighted_reduce_set" : "moe_weighted_reduce_add";
      [e setComputePipelineState:pso[red_name]];
      [e setBuffer:moe_io_buf offset:0 atIndex:0];
      [e setBuffer:moe_s_slot offset:0 atIndex:1];
      [e setBuffer:moe_wts_buf offset:wts_off atIndex:2];
      [e setBuffer:h_out offset:h_off atIndex:3];
      [e setBytes:&md length:sizeof(md) atIndex:4];
      [e dispatchThreads:MTLSizeMake(H / 8, mc, 1)
        threadsPerThreadgroup:MTLSizeMake(std::min(256, H / 8), 1, 1)];
      return;
    }

    // M in 2..31 (verify / small prompt): Expert-Coalesced CSR Bucketing + Grouped Gate/Up + Down-Reduce
    [e setComputePipelineState:pso["moe_build_buckets"]];
    [e setBuffer:moe_ids_buf offset:ids_off atIndex:0];
    [e setBuffer:moe_wts_buf offset:wts_off atIndex:1];
    [e setBuffer:moe_b_expert offset:0 atIndex:2];
    [e setBuffer:moe_b_start offset:0 atIndex:3];
    [e setBuffer:moe_b_count offset:0 atIndex:4];
    [e setBuffer:moe_b_meta offset:0 atIndex:5];
    [e setBuffer:moe_s_tok offset:0 atIndex:6];
    [e setBuffer:moe_s_slot offset:0 atIndex:7];
    [e setBuffer:moe_s_wt offset:0 atIndex:8];
    [e setBytes:&md length:sizeof(md) atIndex:9];
    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    const std::string ggu_name = "moe_grouped_gate_up_" + act_tag + "_" + gs_tag;
    [e setComputePipelineState:pso[ggu_name]];
    [e setBuffer:x_in offset:x_off atIndex:0];
    [e setBuffer:moe_b_expert offset:0 atIndex:1];
    [e setBuffer:moe_b_start offset:0 atIndex:2];
    [e setBuffer:moe_b_count offset:0 atIndex:3];
    [e setBuffer:moe_b_meta offset:0 atIndex:4];
    [e setBuffer:moe_s_tok offset:0 atIndex:5];
    [e setBuffer:moe_s_slot offset:0 atIndex:6];
    [e setBuffer:moe.w_gate offset:0 atIndex:7];
    [e setBuffer:moe.s_gate offset:0 atIndex:8];
    [e setBuffer:moe.b_gate offset:0 atIndex:9];
    [e setBuffer:moe.w_up offset:0 atIndex:10];
    [e setBuffer:moe.s_up offset:0 atIndex:11];
    [e setBuffer:moe.b_up offset:0 atIndex:12];
    [e setBuffer:moe_mid_buf offset:0 atIndex:13];
    [e setBytes:&md length:sizeof(md) atIndex:14];
    [e dispatchThreadgroups:MTLSizeMake((I + 15) / 16, md.max_buckets, 1)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    const std::string gdn_name = "moe_grouped_down_reduce_" + gs_tag;
    [e setComputePipelineState:pso[gdn_name]];
    [e setBuffer:moe_mid_buf offset:0 atIndex:0];
    [e setBuffer:moe_b_expert offset:0 atIndex:1];
    [e setBuffer:moe_b_start offset:0 atIndex:2];
    [e setBuffer:moe_b_count offset:0 atIndex:3];
    [e setBuffer:moe_b_meta offset:0 atIndex:4];
    [e setBuffer:moe_s_tok offset:0 atIndex:5];
    [e setBuffer:moe_s_slot offset:0 atIndex:6];
    [e setBuffer:moe_s_wt offset:0 atIndex:7];
    [e setBuffer:moe.w_down offset:0 atIndex:8];
    [e setBuffer:moe.s_down offset:0 atIndex:9];
    [e setBuffer:moe.b_down offset:0 atIndex:10];
    [e setBuffer:moe_io_buf offset:0 atIndex:11];
    [e setBytes:&md length:sizeof(md) atIndex:12];
    [e dispatchThreadgroups:MTLSizeMake((H + 15) / 16, md.max_buckets, 1)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    // Deterministic zero-atomic k=0..K-1 FP32 slot sum (matches M=1 exact reduction order!)
    const std::string srm_name = overwrite ? "moe_slot_reduce_set" : "moe_slot_reduce_add";
    [e setComputePipelineState:pso[srm_name]];
    [e setBuffer:moe_io_buf offset:0 atIndex:0];
    [e setBuffer:h_out offset:h_off atIndex:1];
    [e setBytes:&md length:sizeof(md) atIndex:2];
    [e dispatchThreads:MTLSizeMake(H / 4, mc, 1)
      threadsPerThreadgroup:MTLSizeMake(std::min(256, H / 4), 1, 1)];
  }

  void encode_moe_mlp(id<MTLComputeCommandEncoder> e, const MoeLayerState& moe,
                      id<MTLBuffer> x_in, size_t x_base_off,
                      id<MTLBuffer> h_out, size_t h_base_off,
                      int M, bool overwrite, bool skip_router = false) {
    const int H = cfg.hidden_size;
    // Process up to 16,384 token-expert slots (M=2048 for top_k=8 -> ~128 tok/expert = 1 full NAX tile!)
    const int max_m_chunk = std::max(1, 16384 / moe.top_k);
    for (int m0 = 0; m0 < M; m0 += max_m_chunk) {
      const int mc = std::min(max_m_chunk, M - m0);
      const size_t xo = x_base_off + size_t(m0) * size_t(H) * sizeof(uint16_t);
      const size_t ho = h_base_off + size_t(m0) * size_t(H) * sizeof(float);
      const size_t idso = size_t(m0) * size_t(moe.top_k) * sizeof(uint32_t);
      const size_t wtso = size_t(m0) * size_t(moe.top_k) * sizeof(float);
      encode_moe_chunk(e, moe, x_in, xo, h_out, ho, idso, wtso, mc, overwrite, skip_router);
    }

    // Optional parallel shared dense MLP branch (Gemma-4 / Qwen-MoE / Qwen3-Next)
    if (moe.has_shared_mlp) {
      const char* sa_epi = act_epi_for(moe.activation_type);
      encode_matmul_bufs(e, moe.shared_wt,
                         moe.shared_gate_up, x_in, x_base_off, moe_shared_ff, 0, M, sa_epi);
      if (moe.has_shared_gate) {
        encode_matmul_bufs(e, moe.shared_wt,
                           moe.shared_down, moe_shared_ff, 0, moe_shared_out, 0, M, "");
        MoeDims md = make_moe_dims(moe, M);
        [e setComputePipelineState:pso["moe_gated_shared_add"]];
        [e setBuffer:x_in offset:x_base_off atIndex:0];
        [e setBuffer:moe.shared_gate_w offset:0 atIndex:1];
        [e setBuffer:moe_shared_out offset:0 atIndex:2];
        [e setBuffer:h_out offset:h_base_off atIndex:3];
        [e setBytes:&md length:sizeof(md) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      } else {
        encode_matmul_bufs(e, moe.shared_wt,
                           moe.shared_down, moe_shared_ff, 0, h_out, h_base_off, M, "_res");
      }
    }
  }

  // Zero-copy B8 LoRA apply helper (called ONLY when active_slot != 0 && entry.present)
  void encode_lora_if_active(id<MTLComputeCommandEncoder> e, int layer, int proj_id,
                             id<MTLBuffer> x_in, id<MTLBuffer> y_out, int M,
                             int y_stride, int y_col_off, bool is_f32_res) {
    if (active_slot == SG_ADAPTER_NONE) return;
    const auto& entry = lora_slots[active_slot][layer][proj_id];
    if (!entry.present) return;

    Dims dl = make_dims(entry.d_out, entry.d_in, M, 0);
    dl.H = uint32_t(y_stride);
    dl.out_off = uint32_t(y_col_off);
    dl.extra = uint32_t(entry.rank);
    dl.eps = entry.scale;

    [e setComputePipelineState:pso["lora_down_f16"]];
    [e setBuffer:x_in offset:0 atIndex:0];
    [e setBuffer:entry.buf_a offset:0 atIndex:1];
    [e setBuffer:lora_tmp offset:0 atIndex:2];
    [e setBytes:&dl length:sizeof(dl) atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(entry.rank, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [e setComputePipelineState:pso[is_f32_res ? "lora_up_add_f32" : "lora_up_add_f16"]];
    [e setBuffer:lora_tmp offset:0 atIndex:0];
    [e setBuffer:entry.buf_b offset:0 atIndex:1];
    [e setBuffer:y_out offset:0 atIndex:2];
    [e setBytes:&dl length:sizeof(dl) atIndex:3];
    [e dispatchThreads:MTLSizeMake(entry.d_out, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
  }

  void encode_rmsnorm(id<MTLComputeCommandEncoder> e, size_t norm_off, int M,
                      bool need_xnorm = false, const WeightSlice* /*prefetch_ws*/ = nullptr,
                      int h_row_off = 0) {
    Dims d = make_dims(0, 0, M, 0);
    d.xn = need_xnorm ? 1u : 0u;
    const size_t h_off = size_t(h_row_off) * size_t(cfg.hidden_size) * sizeof(float);
    [e setComputePipelineState:pso["rmsnorm_f32"]];
    [e setBuffer:h_buf offset:h_off atIndex:0];
    [e setBuffer:norms_buf offset:norm_off atIndex:1];
    [e setBuffer:x_buf offset:0 atIndex:2];
    [e setBuffer:xnorm_buf offset:0 atIndex:3];
    [e setBytes:&d length:sizeof(d) atIndex:4];
    [e setBuffer:pf_sink offset:0 atIndex:29];
    [e setBuffer:pf_sink offset:0 atIndex:28];
    [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }

  void encode_argmax_final(id<MTLComputeCommandEncoder> e, int nch, int rows,
                           id<MTLBuffer> out_tok_buf, int tok_write_off,
                           bool write_margins) {
    Dims df = make_dims(cfg.vocab_size, nch, rows, 0);
    df.out_off = uint32_t(tok_write_off);
    if (write_margins && vmargin_buf) {
      [e setComputePipelineState:pso["argmax_final_margin"]];
      [e setBuffer:part_buf offset:0 atIndex:0];
      [e setBuffer:out_tok_buf offset:0 atIndex:1];
      [e setBuffer:vmargin_buf offset:0 atIndex:2];
      [e setBytes:&df length:sizeof(df) atIndex:3];
    } else {
      [e setComputePipelineState:pso["argmax_final"]];
      [e setBuffer:part_buf offset:0 atIndex:0];
      [e setBuffer:out_tok_buf offset:0 atIndex:1];
      [e setBytes:&df length:sizeof(df) atIndex:2];
    }
    [e dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }

  // Encode lm_head + GPU argmax for `rows` rows of x_buf starting at `x_row_off`.
  // Writes token ID(s) to out_tok_buf[tok_write_off .. tok_write_off + rows - 1].
  // If materialize_logits == true, also leaves float32 logits[rows, V] in logits_buf.
  void encode_lm_head(id<MTLComputeCommandEncoder> e, int x_row_off, int rows,
                      id<MTLBuffer> out_tok_buf, int tok_write_off, bool materialize_logits,
                      bool write_margins = false) {
    const int H = cfg.hidden_size, V = cfg.vocab_size;
    const size_t xo = size_t(x_row_off) * size_t(H) * 2;
    const size_t xno = size_t(x_row_off) * 4;
    const bool use_screen = (cfg.head_mode == SG_HEAD_SCREEN_FP16) && !materialize_logits;

    ensure_part_buf(rows);

    if (cfg.head_mode == SG_HEAD_SCREEN_Q8 && sq8_ready) {
      ensure_logits_buf(rows);
      ensure_sq8_screen_scratch();
      const int nch = (V + HC - 1) / HC;
      SQ8ScreenDims bd{};
      bd.V = uint32_t(V);
      bd.K = uint32_t(H);
      bd.M = uint32_t(rows);
      bd.B_ch = uint32_t(sq8_num_blocks);
      bd.B_eff = uint32_t(sq8_num_err_cols);
      bd.p_rank = uint32_t(sq8_pca_rank);
      bd.nch = uint32_t(nch);
      bd.cert_m = sq8_cert_margin;

      if (!materialize_logits && rows <= VMAX) {
        // 1. Project x -> (c, x_perp, x_bn) (also handles p_rank == 0 calibration-free fallback!)
        [e setComputePipelineState:pso["sq8_prep_x_pca"]];
        [e setBuffer:x_buf offset:xo atIndex:0];
        [e setBuffer:(sq8_pca_qt_buf ? sq8_pca_qt_buf : pf_sink) offset:0 atIndex:1];
        [e setBuffer:sq8_block_ids_buf offset:0 atIndex:2];
        [e setBuffer:sq8_xperp_buf offset:0 atIndex:3];
        [e setBuffer:sq8_c_buf offset:0 atIndex:4];
        [e setBuffer:sq8_xbn_buf offset:0 atIndex:5];
        [e setBytes:&bd length:sizeof(bd) atIndex:6];
        [e dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // 2. Ultra-low-bandwidth BP-Q4 screening matmul over tile-major head_w (415 MB vs 784 MB!)
        Dims dm = make_dims(V, H, rows, 0);
        if (rows == 1) {
          const int ng2 = H / 64;
          const int S = (ng2 < 4) ? 2 : 4;
          const std::string kname = "qgemv_tm_bp4_affine_f32_s" + std::to_string(S);
          [e setComputePipelineState:pso[kname]];
          [e setBuffer:wt_buf offset:head_w.wt_off atIndex:0];
          [e setBuffer:sq8_xperp_buf offset:0 atIndex:1];
          [e setBuffer:logits_buf offset:0 atIndex:2];
          [e setBytes:&dm length:sizeof(dm) atIndex:3];
          [e dispatchThreadgroups:MTLSizeMake((V + 31) / 32, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32 * S, 1, 1)];
        } else {
          const int tm = (rows <= 16) ? 16 : 32;
          const std::string kname = "qgemm_vk_bp4_affine_4_m" + std::to_string(tm) + "_f32";
          [e setComputePipelineState:pso[kname]];
          [e setBuffer:sq8_xperp_buf offset:0 atIndex:0];
          [e setBuffer:wt_buf offset:head_w.wt_off atIndex:1];
          [e setBuffer:logits_buf offset:0 atIndex:2];
          [e setBytes:&dm length:sizeof(dm) atIndex:3];
          [e setBuffer:pf_sink offset:0 atIndex:4];
          [e setBuffer:pf_sink offset:0 atIndex:5];
          [e setBuffer:pf_sink offset:0 atIndex:6];
          [e dispatchThreadgroups:MTLSizeMake((rows + tm - 1) / tm, (V + 31) / 32, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        // 3. Fused (W@Q)@c addition + chunk top-2 screening candidates & lower bounds
        [e setComputePipelineState:pso["sq8_pca_and_lo_subblock"]];
        [e setBuffer:logits_buf offset:0 atIndex:0];
        [e setBuffer:(sq8_pca_wq_buf ? sq8_pca_wq_buf : pf_sink) offset:0 atIndex:1];
        [e setBuffer:sq8_c_buf offset:0 atIndex:2];
        [e setBuffer:sq8_err_buf offset:0 atIndex:3];
        [e setBuffer:sq8_xbn_buf offset:0 atIndex:4];
        [e setBuffer:sq8_lo_buf offset:0 atIndex:5];
        [e setBytes:&bd length:sizeof(bd) atIndex:6];
        [e dispatchThreadgroups:MTLSizeMake(nch, rows, 1) threadsPerThreadgroup:MTLSizeMake(HC, 1, 1)];

        // 4. Exact top-4 Q8 seed evaluation -> sound threshold hb_thresh[m]
        [e setComputePipelineState:pso["sq8_head_bound_top2_q8_bp4"]];
        [e setBuffer:sq8_lo_buf offset:0 atIndex:0];
        [e setBuffer:x_buf offset:xo atIndex:1];
        [e setBuffer:wt_buf offset:head_w.wt_off atIndex:2];
        [e setBuffer:sq8_qlo_buf offset:0 atIndex:3];
        [e setBuffer:sq8_hb_buf offset:0 atIndex:4];
        [e setBytes:&bd length:sizeof(bd) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // 5. Fused candidate filter + sparse exact Q8 rescore + intra-256-row-chunk top-2
        [e setComputePipelineState:pso["sq8_head_rescore_top2_q8_bp4"]];
        [e setBuffer:logits_buf offset:0 atIndex:0];
        [e setBuffer:sq8_err_buf offset:0 atIndex:1];
        [e setBuffer:sq8_xbn_buf offset:0 atIndex:2];
        [e setBuffer:sq8_hb_buf offset:0 atIndex:3];
        [e setBuffer:x_buf offset:xo atIndex:4];
        [e setBuffer:wt_buf offset:head_w.wt_off atIndex:5];
        [e setBuffer:sq8_qlo_buf offset:0 atIndex:6];
        [e setBuffer:part_buf offset:0 atIndex:7];
        [e setBytes:&bd length:sizeof(bd) atIndex:8];
        [e dispatchThreadgroups:MTLSizeMake(nch, rows, 1) threadsPerThreadgroup:MTLSizeMake(HC, 1, 1)];

        // 6. Final global exact top-1 + exact top-2 margin (vmargin_buf!)
        encode_argmax_final(e, nch, rows, out_tok_buf, tok_write_off, write_margins);
        return;
      }

      // Full dense Q8 logits reconstructed directly from in-place BP-Q4 head_w + QLO (zero extra RAM!)
      if (rows >= 2 && rows <= BMAX) {
        [e setComputePipelineState:pso["sq8_dense_q8_bp4_batch_f32"]];
        [e setBuffer:x_buf offset:xo atIndex:0];
        [e setBuffer:wt_buf offset:head_w.wt_off atIndex:1];
        [e setBuffer:sq8_qlo_buf offset:0 atIndex:2];
        [e setBuffer:logits_buf offset:0 atIndex:3];
        [e setBytes:&bd length:sizeof(bd) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake((V + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      } else {
        [e setComputePipelineState:pso["sq8_dense_q8_bp4_f32"]];
        [e setBuffer:x_buf offset:xo atIndex:0];
        [e setBuffer:wt_buf offset:head_w.wt_off atIndex:1];
        [e setBuffer:sq8_qlo_buf offset:0 atIndex:2];
        [e setBuffer:logits_buf offset:0 atIndex:3];
        [e setBytes:&bd length:sizeof(bd) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake((V + 7) / 8, rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
      if (extras.final_logit_softcap > 0.0f) {
        const float cap = extras.final_logit_softcap;
        const uint32_t cnt = uint32_t(size_t(rows) * size_t(V));
        [e setComputePipelineState:pso["apply_logit_softcap"]];
        [e setBuffer:logits_buf offset:0 atIndex:0];
        [e setBytes:&cap length:sizeof(cap) atIndex:1];
        [e setBytes:&cnt length:sizeof(cnt) atIndex:2];
        [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
      Dims dc = make_dims(V, H, rows, 0);
      [e setComputePipelineState:pso["argmax_logits_chunk"]];
      [e setBuffer:logits_buf offset:0 atIndex:0];
      [e setBuffer:part_buf offset:0 atIndex:1];
      [e setBytes:&dc length:sizeof(dc) atIndex:2];
      [e dispatchThreadgroups:MTLSizeMake(nch, rows, 1) threadsPerThreadgroup:MTLSizeMake(HC, 1, 1)];
      encode_argmax_final(e, nch, rows, out_tok_buf, tok_write_off, write_margins);
      return;
    }

    if (use_screen) {
      ensure_logits_buf(rows);
      ensure_screen_head_bufs();
      // Exact Cauchy-Schwarz INT4-screened FP16 lm_head argmax!
      const int nch = (V + HC - 1) / HC;
      Dims dh = make_dims(V, H, rows, 0);
      if (rows == 1) {
        encode_matmul(e, head_w, x_buf, xo, logits_buf, 0, 1, "_f32");
        [e setComputePipelineState:pso["head_lo"]];
        [e setBuffer:logits_buf offset:0 atIndex:0];
        [e setBuffer:head_err offset:0 atIndex:1];
        [e setBuffer:xnorm_buf offset:xno atIndex:2];
        [e setBuffer:lo_buf offset:0 atIndex:3];
        [e setBytes:&dh length:sizeof(dh) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(nch, 1, 1) threadsPerThreadgroup:MTLSizeMake(HC, 1, 1)];
        dh.nsplit = 0;
      } else {
        const int tm = (rows <= 16) ? 16 : 32;
        const std::string kname = "qgemm_vk_" + qtag() + "_4_m" + std::to_string(tm) + "_head";
        [e setComputePipelineState:pso[kname]];
        [e setBuffer:x_buf offset:xo atIndex:0];
        [e setBuffer:wt_buf offset:head_w.wt_off atIndex:1];
        [e setBuffer:logits_buf offset:0 atIndex:2];
        [e setBytes:&dh length:sizeof(dh) atIndex:3];
        [e setBuffer:head_err offset:0 atIndex:4];
        [e setBuffer:xnorm_buf offset:xno atIndex:5];
        [e setBuffer:lo_buf offset:0 atIndex:6];
        [e dispatchThreadgroups:MTLSizeMake((rows + tm - 1) / tm, (V + 31) / 32, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        dh.nsplit = 32;
      }

      [e setComputePipelineState:pso["head_bound"]];
      [e setBuffer:lo_buf offset:0 atIndex:0];
      [e setBuffer:x_buf offset:xo atIndex:1];
      [e setBuffer:embed_f16 offset:0 atIndex:2];
      [e setBuffer:hb_buf offset:0 atIndex:3];
      [e setBytes:&dh length:sizeof(dh) atIndex:4];
      [e dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      [e setComputePipelineState:pso["head_rescore"]];
      [e setBuffer:logits_buf offset:0 atIndex:0];
      [e setBuffer:head_err offset:0 atIndex:1];
      [e setBuffer:hb_buf offset:0 atIndex:2];
      [e setBuffer:embed_f16 offset:0 atIndex:3];
      [e setBuffer:x_buf offset:xo atIndex:4];
      [e setBuffer:part_buf offset:0 atIndex:5];
      [e setBytes:&dh length:sizeof(dh) atIndex:6];
      [e dispatchThreadgroups:MTLSizeMake(nch, rows, 1) threadsPerThreadgroup:MTLSizeMake(HC, 1, 1)];

      encode_argmax_final(e, nch, rows, out_tok_buf, tok_write_off, write_margins);
      return;
    }

    if (!materialize_logits) {
      // Both qgemv_argmax_4_8 (M=1), qgemv16_argmax_2_8 (M=1 K=2560), and qgemm_vk_argmax (M>1) emit 1 float2 per 32 rows!
      encode_matmul(e, head_w, x_buf, xo, part_buf, 0, rows, "_argmax");
      const int nchunks = (V + 31) / 32;
      encode_argmax_final(e, nchunks, rows, out_tok_buf, tok_write_off, write_margins);
      return;
    }

    // Materialize full float32 logits + optional Gemma-4 logit softcap + GPU argmax
    ensure_logits_buf(rows);
    encode_matmul(e, head_w, x_buf, xo, logits_buf, 0, rows, "_f32");
    if (extras.final_logit_softcap > 0.0f) {
      const float cap = extras.final_logit_softcap;
      const uint32_t cnt = uint32_t(size_t(rows) * size_t(V));
      [e setComputePipelineState:pso["apply_logit_softcap"]];
      [e setBuffer:logits_buf offset:0 atIndex:0];
      [e setBytes:&cap length:sizeof(cap) atIndex:1];
      [e setBytes:&cnt length:sizeof(cnt) atIndex:2];
      [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    const int nch = (V + HC - 1) / HC;
    Dims dc = make_dims(V, H, rows, 0);
    [e setComputePipelineState:pso["argmax_logits_chunk"]];
    [e setBuffer:logits_buf offset:0 atIndex:0];
    [e setBuffer:part_buf offset:0 atIndex:1];
    [e setBytes:&dc length:sizeof(dc) atIndex:2];
    [e dispatchThreadgroups:MTLSizeMake(nch, rows, 1) threadsPerThreadgroup:MTLSizeMake(HC, 1, 1)];

    encode_argmax_final(e, nch, rows, out_tok_buf, tok_write_off, write_margins);
  }

  KiviDims make_kivi_dims(int M, int pos0, int n_blocks, int res_len, int n_sinks_cur,
                          int win, int M_pad) const {
    KiviDims kd{};
    kd.Hq = uint32_t(cfg.num_heads);
    kd.Hkv = uint32_t(cfg.num_kv_heads);
    kd.D = uint32_t(cfg.head_dim);
    kd.M = uint32_t(M);
    kd.pos0 = uint32_t(pos0);
    kd.n_sinks = uint32_t(kivi_n_sinks);
    kd.S_cap = uint32_t(kivi_S_cap);
    kd.M_cap = uint32_t(kivi_M_cap);
    kd.T_cap = uint32_t(kivi_T_cap);
    kd.R_cap = uint32_t(kivi_R_cap);
    kd.n_blocks = uint32_t(n_blocks);
    kd.bulk_end = uint32_t(kivi_n_sinks + n_blocks * KIVI_GK);
    kd.res_len = uint32_t(res_len);
    kd.n_sinks_cur = uint32_t(n_sinks_cur);
    kd.M_pad = uint32_t(M_pad);
    kd.window_size = uint32_t(win);
    kd.eps = cfg.rms_norm_eps;
    return kd;
  }

  void encode_kivi_dec_attn(id<MTLComputeCommandEncoder> e, int kv_slot, int pos0,
                            int n_blocks, int res_len, int n_sinks_cur, int win) {
    const int Hq = cfg.num_heads, Hkv = cfg.num_kv_heads;
    const int gqa = Hq / Hkv;
    const int g_tile = std::min(gqa, 2);
    const int q_tiles = gqa / g_tile;
    const int fp_total = n_sinks_cur + res_len;

    const int num_fp16_splits = (fp_total > 0) ? 1 : 0;
    int num_q_splits = 0;
    if (n_blocks > 0) {
      // Each TG runs 4 SIMDgroups (128 threads): launch up to 16 Q splits (~1,024 SGs across M5 Pro!)
      const int max_q = std::min(16, KIVI_MAX_SPLIT - num_fp16_splits);
      const int by_work = std::max(1, (n_blocks + 3) / 4);
      num_q_splits = std::min(max_q, by_work);
    }
    const int num_total_splits = std::max(1, num_q_splits + num_fp16_splits);

    KiviDims kd = make_kivi_dims(1, pos0, n_blocks, res_len, n_sinks_cur, win, 64);
    kd.num_q_splits = uint32_t(num_q_splits);
    kd.num_total_splits = uint32_t(num_total_splits);
    kd.extra0 = uint32_t(q_tiles);

    const size_t s = size_t(kv_slot);
    [e setComputePipelineState:pso["attn_dec_kivi_q4_g" + std::to_string(g_tile)]];
    [e setBuffer:Q_buf offset:0 atIndex:0];
    [e setBuffer:kivi_kw offset:s * kivi_kw_layer_bytes atIndex:1];
    [e setBuffer:kivi_ksb offset:s * kivi_ksb_layer_bytes atIndex:2];
    [e setBuffer:kivi_vw offset:s * kivi_vw_layer_bytes atIndex:3];
    [e setBuffer:kivi_vsb offset:s * kivi_vsb_layer_bytes atIndex:4];
    [e setBuffer:kivi_sink_k offset:s * kivi_sink_layer_bytes atIndex:5];
    [e setBuffer:kivi_sink_v offset:s * kivi_sink_layer_bytes atIndex:6];
    [e setBuffer:kivi_res_k offset:s * kivi_res_layer_bytes atIndex:7];
    [e setBuffer:kivi_res_v offset:s * kivi_res_layer_bytes atIndex:8];
    [e setBuffer:Op_buf offset:0 atIndex:9];
    [e setBuffer:ML_buf offset:0 atIndex:10];
    [e setBuffer:att_buf offset:0 atIndex:11];
    [e setBytes:&kd length:sizeof(kd) atIndex:12];
    [e dispatchThreadgroups:MTLSizeMake(num_total_splits, Hkv * q_tiles, 1)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    if (num_total_splits > 1) {
      Dims dm = make_dims(0, 0, 1, pos0);
      dm.nsplit = uint32_t(num_total_splits);
      [e setComputePipelineState:pso["attn_merge"]];
      [e setBuffer:Op_buf offset:0 atIndex:0];
      [e setBuffer:ML_buf offset:0 atIndex:1];
      [e setBuffer:att_buf offset:0 atIndex:2];
      [e setBytes:&dm length:sizeof(dm) atIndex:3];
      [e dispatchThreadgroups:MTLSizeMake(Hq, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
  }

  void encode_kivi_flush_blocks(id<MTLComputeCommandEncoder> e, int kv_slot,
                                int first_blk, int num_blks, int pos0, int M_pad,
                                id<MTLBuffer> chunk_k_buf, id<MTLBuffer> chunk_v_buf) {
    if (num_blks <= 0) return;
    const int Hkv = cfg.num_kv_heads;
    KiviDims kd = make_kivi_dims(0, pos0, first_blk, 0, 0, 0, M_pad);
    kd.extra0 = uint32_t(num_blks);
    const size_t s = size_t(kv_slot);

    [e setComputePipelineState:pso["kivi_q4_quantize_block_k"]];
    [e setBuffer:kivi_res_k offset:s * kivi_res_layer_bytes atIndex:0];
    [e setBuffer:(chunk_k_buf ? chunk_k_buf : kivi_res_k) offset:0 atIndex:1];
    [e setBuffer:kivi_kw offset:s * kivi_kw_layer_bytes atIndex:2];
    [e setBuffer:kivi_ksb offset:s * kivi_ksb_layer_bytes atIndex:3];
    [e setBytes:&kd length:sizeof(kd) atIndex:4];
    [e dispatchThreadgroups:MTLSizeMake(num_blks, Hkv, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [e setComputePipelineState:pso["kivi_q4_quantize_block_v"]];
    [e setBuffer:kivi_res_v offset:s * kivi_res_layer_bytes atIndex:0];
    [e setBuffer:(chunk_v_buf ? chunk_v_buf : kivi_res_v) offset:0 atIndex:1];
    [e setBuffer:kivi_vw offset:s * kivi_vw_layer_bytes atIndex:2];
    [e setBuffer:kivi_vsb offset:s * kivi_vsb_layer_bytes atIndex:3];
    [e setBytes:&kd length:sizeof(kd) atIndex:4];
    [e dispatchThreadgroups:MTLSizeMake(num_blks, Hkv, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }

  void encode_kivi_layer_attn(id<MTLComputeCommandEncoder> e, const LayerSlices& ly,
                              int M, int pos0, bool verify, bool tree_mode, int win,
                              int kivi_blocks_in, int kivi_blocks_out) {
    const int Hq = cfg.num_heads, Hkv = cfg.num_kv_heads;
    const int gqa = Hq / Hkv;
    const int kv_slot = ly.kv_slot;
    const bool is_shared = (ly.gemma4.shared_kv_from_layer >= 0);
    const size_t s = size_t(kv_slot);
    const int qkv_stride = ly.qkv.N;

    if (M == 1) {
      // M=1: QK-RMSNorm + RoPE + direct write into Q_buf (+ sink/res for KV-owning layer)
      KiviDims kd = make_kivi_dims(1, pos0, kivi_blocks_in, 0, 0, win, 64);
      kd.qkv_stride = uint32_t(qkv_stride);
      [e setComputePipelineState:pso["qk_norm_rope_kivi_m1"]];
      [e setBuffer:qkv_buf offset:0 atIndex:0];
      [e setBuffer:norms_buf offset:ly.q_norm_off atIndex:1];
      [e setBuffer:norms_buf offset:ly.k_norm_off atIndex:2];
      [e setBuffer:inv_freq_buf offset:0 atIndex:3];
      [e setBuffer:Q_buf offset:0 atIndex:4];
      [e setBuffer:kivi_sink_k offset:s * kivi_sink_layer_bytes atIndex:5];
      [e setBuffer:kivi_sink_v offset:s * kivi_sink_layer_bytes atIndex:6];
      [e setBuffer:kivi_res_k offset:s * kivi_res_layer_bytes atIndex:7];
      [e setBuffer:kivi_res_v offset:s * kivi_res_layer_bytes atIndex:8];
      [e setBytes:&kd length:sizeof(kd) atIndex:9];
      [e dispatchThreadgroups:MTLSizeMake(is_shared ? Hq : (Hq + 2 * Hkv), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

      const int attn_blocks = is_shared ? kivi_blocks_out : kivi_blocks_in;
      const int attn_bulk_end = kivi_n_sinks + attn_blocks * KIVI_GK;
      const int n_sinks_cur = std::min(pos0 + 1, kivi_n_sinks);
      const int res_len = std::max(0, (pos0 + 1) - attn_bulk_end);
      encode_kivi_dec_attn(e, kv_slot, pos0, attn_blocks, res_len, n_sinks_cur, win);

      if (!is_shared && kivi_blocks_out > kivi_blocks_in) {
        // Flush oldest 64 residual tokens (all positions < pos0 + 1 are already in res_k/v!)
        encode_kivi_flush_blocks(e, kv_slot, kivi_blocks_in, kivi_blocks_out - kivi_blocks_in,
                                 pos0 + 1, 64, nil, nil);
      }
      return;
    }

    // M > 1 (Prefill or Verify): write new K/V into tiny single-layer chunkK/V (zero full-seq FP16 KV!)
    const size_t M_pad = align_up(size_t(M), 64);
    ensure_kivi_chunk_bufs(M_pad);

    {
      Dims dr = make_dims(0, qkv_stride, M, pos0);
      dr.Lmax = uint32_t(M_pad);
      dr.verify = 0u;  // always write contiguous per-head Q[Hq, M_pad, D] for attn_prefill_kivi_q4
      dr.tree = (verify && tree_mode) ? 1u : 0u;
      dr.extra = 1u;   // write K/V into chunk slot `m` instead of `pos0 + m`
      [e setComputePipelineState:pso["qk_norm_rope_kv_write"]];
      [e setBuffer:qkv_buf offset:0 atIndex:0];
      [e setBuffer:norms_buf offset:ly.q_norm_off atIndex:1];
      [e setBuffer:norms_buf offset:ly.k_norm_off atIndex:2];
      [e setBuffer:inv_freq_buf offset:0 atIndex:3];
      [e setBuffer:Q_buf offset:0 atIndex:4];
      [e setBuffer:kivi_chunk_k offset:0 atIndex:5];
      [e setBuffer:kivi_chunk_v offset:0 atIndex:6];
      [e setBuffer:tr_buf offset:0 atIndex:7];
      [e setBytes:&dr length:sizeof(dr) atIndex:8];
      [e dispatchThreadgroups:MTLSizeMake(is_shared ? Hq : (Hq + 2 * Hkv), M, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    // Metal 4 NAX FlashAttention-2 directly over KIVI Q4 blocks + FP16 sinks/res + current chunk
    const int attn_blocks = is_shared ? kivi_blocks_out : kivi_blocks_in;
    const int attn_bulk_end = kivi_n_sinks + attn_blocks * KIVI_GK;
    const int past_len = is_shared ? (pos0 + M) : pos0;
    const int n_sinks_cur = std::min(past_len, kivi_n_sinks);
    const int res_len = std::max(0, past_len - attn_bulk_end);

    KiviDims kd = make_kivi_dims(M, pos0, attn_blocks, res_len, n_sinks_cur, win, int(M_pad));
    kd.verify = verify ? 1u : 0u;
    kd.tree = (verify && tree_mode) ? 1u : 0u;
    kd.extra1 = is_shared ? 0u : 1u;  // shared-KV reads already-committed src KIVI cache

    const int g_heads = std::min(gqa, 4);
    const int bq_tg = (4 / g_heads) * 16;
    [e setComputePipelineState:pso["attn_prefill_kivi_q4"]];
    [e setBuffer:Q_buf offset:0 atIndex:0];
    [e setBuffer:kivi_kw offset:s * kivi_kw_layer_bytes atIndex:1];
    [e setBuffer:kivi_ksb offset:s * kivi_ksb_layer_bytes atIndex:2];
    [e setBuffer:kivi_vw offset:s * kivi_vw_layer_bytes atIndex:3];
    [e setBuffer:kivi_vsb offset:s * kivi_vsb_layer_bytes atIndex:4];
    [e setBuffer:kivi_sink_k offset:s * kivi_sink_layer_bytes atIndex:5];
    [e setBuffer:kivi_sink_v offset:s * kivi_sink_layer_bytes atIndex:6];
    [e setBuffer:kivi_res_k offset:s * kivi_res_layer_bytes atIndex:7];
    [e setBuffer:kivi_res_v offset:s * kivi_res_layer_bytes atIndex:8];
    [e setBuffer:kivi_chunk_k offset:0 atIndex:9];
    [e setBuffer:kivi_chunk_v offset:0 atIndex:10];
    [e setBuffer:tr_buf offset:0 atIndex:11];
    [e setBuffer:att_buf offset:0 atIndex:12];
    [e setBytes:&kd length:sizeof(kd) atIndex:13];
    [e dispatchThreadgroups:MTLSizeMake((M + bq_tg - 1) / bq_tg, Hq / g_heads, 1)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    if (is_shared) return;

    // Commit current chunk [pos0 .. pos0 + M) into KIVI Q4 storage (ZERO CPU sync!):
    // 1. Flush completed 64-token blocks BEFORE updating circular res_k/v (so p < pos0 in res is intact!)
    if (kivi_blocks_out > kivi_blocks_in) {
      encode_kivi_flush_blocks(e, kv_slot, kivi_blocks_in, kivi_blocks_out - kivi_blocks_in,
                               pos0, int(M_pad), kivi_chunk_k, kivi_chunk_v);
    }

    // 2. Copy any sink tokens [pos0 .. min(pos0 + M, n_sinks)) into sink_k/v
    const int sink_end = std::min(pos0 + M, kivi_n_sinks);
    if (pos0 < sink_end) {
      KiviDims kc = make_kivi_dims(M, pos0, 0, 0, 0, 0, int(M_pad));
      kc.extra0 = uint32_t(pos0);
      [e setComputePipelineState:pso["kivi_copy_chunk_to_fp16"]];
      [e setBuffer:kivi_chunk_k offset:0 atIndex:0];
      [e setBuffer:kivi_chunk_v offset:0 atIndex:1];
      [e setBuffer:kivi_sink_k offset:s * kivi_sink_layer_bytes atIndex:2];
      [e setBuffer:kivi_sink_v offset:s * kivi_sink_layer_bytes atIndex:3];
      [e setBuffer:kivi_res_k offset:s * kivi_res_layer_bytes atIndex:4];
      [e setBuffer:kivi_res_v offset:s * kivi_res_layer_bytes atIndex:5];
      [e setBytes:&kc length:sizeof(kc) atIndex:6];
      [e dispatchThreadgroups:MTLSizeMake(sink_end - pos0, Hkv, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    // 3. Copy the last min(post_count, R_cap) post-sink tokens into circular res_k/v
    const int post_start = std::max(pos0, kivi_n_sinks);
    const int post_end = pos0 + M;
    if (post_end > post_start) {
      const int copy_start = std::max(post_start, post_end - kivi_R_cap);
      const int copy_count = post_end - copy_start;
      KiviDims kc = make_kivi_dims(M, pos0, 0, 0, 0, 0, int(M_pad));
      kc.extra0 = uint32_t(copy_start);
      [e setComputePipelineState:pso["kivi_copy_chunk_to_fp16"]];
      [e setBuffer:kivi_chunk_k offset:0 atIndex:0];
      [e setBuffer:kivi_chunk_v offset:0 atIndex:1];
      [e setBuffer:kivi_sink_k offset:s * kivi_sink_layer_bytes atIndex:2];
      [e setBuffer:kivi_sink_v offset:s * kivi_sink_layer_bytes atIndex:3];
      [e setBuffer:kivi_res_k offset:s * kivi_res_layer_bytes atIndex:4];
      [e setBuffer:kivi_res_v offset:s * kivi_res_layer_bytes atIndex:5];
      [e setBytes:&kc length:sizeof(kc) atIndex:6];
      [e dispatchThreadgroups:MTLSizeMake(copy_count, Hkv, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
  }

  DeltaNetDims make_deltanet_dims(const DeltaNetLayerState& dn, int M,
                                  bool qkv_f32, bool out_f32, uint32_t ab_precomp) const {
    DeltaNetDims dd{};
    dd.H = uint32_t(cfg.hidden_size);
    dd.Hk = uint32_t(dn.Hk);
    dd.Hv = uint32_t(dn.Hv);
    dd.Dk = uint32_t(dn.Dk);
    dd.Dv = uint32_t(dn.Dv);
    dd.conv_dim = uint32_t(dn.conv_dim);
    dd.conv_k = uint32_t(dn.conv_k);
    dd.M = uint32_t(M);
    dd.state_fp16 = uint32_t(dn.state_fp16);
    dd.qkv_is_f32 = qkv_f32 ? 1u : 0u;
    dd.out_is_f32 = out_f32 ? 1u : 0u;
    dd.ab_precomp = ab_precomp;
    dd.eps = dn.norm_eps;
    return dd;
  }

  void encode_deltanet_conv_and_recurrence(id<MTLComputeCommandEncoder> e,
                                           const DeltaNetLayerState& dn,
                                           const DeltaNetDims& dd,
                                           const DeltaNetSnapPlan& sp_in,
                                           int layer_idx) {
    const int M = int(dd.M);
    DeltaNetSnapPlan sp = sp_in;
    if (layer_idx >= 0 && size_t(layer_idx) < dn_layer_conv_off.size()) {
      sp.layer_conv_off = uint64_t(dn_layer_conv_off[size_t(layer_idx)]);
      sp.layer_ssm_off = uint64_t(dn_layer_ssm_off[size_t(layer_idx)]);
    }
    const bool has_snap = (sp.n_periodic > 0u || sp.snap_m1_slot >= 0 || sp.snap_end_slot >= 0);
    id<MTLBuffer> pool = dn_snap_pool ? dn_snap_pool : pf_sink;

    // 1. Causal depthwise Conv1d + SiLU + conv_state update (+ optional snapshots!)
    if (M >= 16 || has_snap) {
      [e setComputePipelineState:pso["deltanet_conv_prefill"]];
      [e setBuffer:dn_qkv_buf offset:0 atIndex:0];
      [e setBuffer:dn.conv_w offset:0 atIndex:1];
      [e setBuffer:dn.conv_state offset:0 atIndex:2];
      [e setBuffer:dn_conv_out_buf offset:0 atIndex:3];
      [e setBytes:&dd length:sizeof(dd) atIndex:4];
      [e dispatchThreadgroups:MTLSizeMake((dn.conv_dim + 63) / 64, (M + 15) / 16, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

      [e setComputePipelineState:pso["deltanet_conv_update_state"]];
      [e setBuffer:dn_qkv_buf offset:0 atIndex:0];
      [e setBuffer:dn.conv_state offset:0 atIndex:1];
      [e setBuffer:pool offset:0 atIndex:2];
      [e setBytes:&dd length:sizeof(dd) atIndex:3];
      [e setBytes:&sp length:sizeof(sp) atIndex:4];
      [e dispatchThreads:MTLSizeMake(dn.conv_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
      [e setComputePipelineState:pso["deltanet_conv_step"]];
      [e setBuffer:dn_qkv_buf offset:0 atIndex:0];
      [e setBuffer:dn.conv_w offset:0 atIndex:1];
      [e setBuffer:dn.conv_state offset:0 atIndex:2];
      [e setBuffer:dn_conv_out_buf offset:0 atIndex:3];
      [e setBytes:&dd length:sizeof(dd) atIndex:4];
      [e dispatchThreads:MTLSizeMake(dn.conv_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // 2. Gated DeltaNet Recurrence + Gated RMSNorm:
    //    M >= 32 (model path) or M >= 64 (pure-FP32 test): 3-stage Chunkwise Parallel WY Metal 4 NAX!
    //    Smaller M: On-chip Register/SRAM sequential FP32 recurrence (fast for M=1 decode & tiny warm turns!)
    if (M >= 64 || (M >= 32 && dd.out_is_f32 == 0u)) {
      ensure_deltanet_cw_scratch(M, dn.Hv, dn.Dk, dn.Dv);
      const int M_eff = (sp.M_cw > 0u) ? int(sp.M_cw) : M;
      const int n_chunks = (M_eff + 31) / 32;

      [e setComputePipelineState:pso["deltanet_cw_stage1"]];
      [e setBuffer:dn_conv_out_buf offset:0 atIndex:0];
      [e setBuffer:dn_ab_buf offset:0 atIndex:1];
      [e setBuffer:dn.a_log offset:0 atIndex:2];
      [e setBuffer:dn.dt_bias offset:0 atIndex:3];
      [e setBuffer:dn_cw_w offset:0 atIndex:4];
      [e setBuffer:dn_cw_u offset:0 atIndex:5];
      [e setBuffer:dn_cw_q offset:0 atIndex:6];
      [e setBuffer:dn_cw_k offset:0 atIndex:7];
      [e setBuffer:dn_cw_m offset:0 atIndex:8];
      [e setBuffer:dn_cw_gend offset:0 atIndex:9];
      [e setBytes:&dd length:sizeof(dd) atIndex:10];
      [e setBytes:&sp length:sizeof(sp) atIndex:11];
      [e dispatchThreadgroups:MTLSizeMake(n_chunks, dn.Hv, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

      [e setComputePipelineState:pso["deltanet_cw_stage2"]];
      [e setBuffer:dn_cw_w offset:0 atIndex:0];
      [e setBuffer:dn_cw_u offset:0 atIndex:1];
      [e setBuffer:dn_cw_q offset:0 atIndex:2];
      [e setBuffer:dn_cw_k offset:0 atIndex:3];
      [e setBuffer:dn_cw_m offset:0 atIndex:4];
      [e setBuffer:dn_cw_gend offset:0 atIndex:5];
      [e setBuffer:dn_conv_out_buf offset:0 atIndex:6];
      [e setBuffer:dn_ab_buf offset:0 atIndex:7];
      [e setBuffer:dn.a_log offset:0 atIndex:8];
      [e setBuffer:dn.dt_bias offset:0 atIndex:9];
      [e setBuffer:dn.ssm_state offset:0 atIndex:10];
      [e setBuffer:dn_cw_o offset:0 atIndex:11];
      [e setBuffer:pool offset:0 atIndex:12];
      [e setBytes:&dd length:sizeof(dd) atIndex:13];
      [e setBytes:&sp length:sizeof(sp) atIndex:14];
      [e dispatchThreadgroups:MTLSizeMake(dn.Dv / 32, dn.Hv, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

      [e setComputePipelineState:pso["deltanet_cw_norm"]];
      [e setBuffer:dn_cw_o offset:0 atIndex:0];
      [e setBuffer:dn_z_buf offset:0 atIndex:1];
      [e setBuffer:dn.norm_w offset:0 atIndex:2];
      [e setBuffer:dn_out_buf offset:0 atIndex:3];
      [e setBytes:&dd length:sizeof(dd) atIndex:4];
      [e dispatchThreadgroups:MTLSizeMake(dn.Hv, M, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    } else {
      [e setComputePipelineState:pso["deltanet_sram_recurrence"]];
      [e setBuffer:dn_conv_out_buf offset:0 atIndex:0];
      [e setBuffer:dn_z_buf offset:0 atIndex:1];
      [e setBuffer:dn_ab_buf offset:0 atIndex:2];
      [e setBuffer:dn.a_log offset:0 atIndex:3];
      [e setBuffer:dn.dt_bias offset:0 atIndex:4];
      [e setBuffer:dn.norm_w offset:0 atIndex:5];
      [e setBuffer:dn.ssm_state offset:0 atIndex:6];
      [e setBuffer:dn_out_buf offset:0 atIndex:7];
      [e setBytes:&dd length:sizeof(dd) atIndex:8];
      [e setBuffer:pool offset:0 atIndex:9];
      [e setBytes:&sp length:sizeof(sp) atIndex:10];
      [e dispatchThreadgroups:MTLSizeMake(dn.Hv, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
  }

  void encode_deltanet_layer(id<MTLComputeCommandEncoder> e, const DeltaNetLayerState& dn,
                             id<MTLBuffer> x_in, id<MTLBuffer> h_out, int M, bool overwrite_out,
                             const DeltaNetSnapPlan* snap_plan = nullptr, int layer_idx = -1) {
    if (!dn.present) die("encode_deltanet_layer: DeltaNet weights not set");
    // 1. Q4 projections: qkv_raw [M, conv_dim], z [M, Hv*Dv]
    encode_matmul_bufs(e, dn.wt, dn.qkv_w, x_in, 0, dn_qkv_buf, 0, M, "");
    encode_matmul_bufs(e, dn.wt, dn.z_w, x_in, 0, dn_z_buf, 0, M, "");

    // 2. FP16 [a_t, b_t] projection -> FP32 [log-decay g_t <= 0, beta_t] (ab_precomp == 2u!)
    DeltaNetDims dd = make_deltanet_dims(dn, M, /*qkv_f32=*/false, /*out_f32=*/false, /*ab_precomp=*/2u);
    if (M >= 16 && ((2 * dn.Hv) % 32) == 0) {
      [e setComputePipelineState:pso["deltanet_ab_proj_nax"]];
      [e setBuffer:x_in offset:0 atIndex:0];
      [e setBuffer:dn.ab_w offset:0 atIndex:1];
      [e setBuffer:dn.a_log offset:0 atIndex:2];
      [e setBuffer:dn.dt_bias offset:0 atIndex:3];
      [e setBuffer:dn_ab_buf offset:0 atIndex:4];
      [e setBytes:&dd length:sizeof(dd) atIndex:5];
      [e dispatchThreadgroups:MTLSizeMake((M + 31) / 32, (2 * dn.Hv) / 32, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    } else {
      [e setComputePipelineState:pso["deltanet_ab_proj"]];
      [e setBuffer:x_in offset:0 atIndex:0];
      [e setBuffer:dn.ab_w offset:0 atIndex:1];
      [e setBuffer:dn.a_log offset:0 atIndex:2];
      [e setBuffer:dn.dt_bias offset:0 atIndex:3];
      [e setBuffer:dn_ab_buf offset:0 atIndex:4];
      [e setBytes:&dd length:sizeof(dd) atIndex:5];
      [e dispatchThreadgroups:MTLSizeMake(2 * dn.Hv, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // 3 & 4. Conv1d + SiLU + Gated DeltaNet Recurrence (Chunkwise WY NAX for M>=32, SRAM for M<32)
    DeltaNetSnapPlan empty_sp = make_empty_dn_snap_plan(M);
    encode_deltanet_conv_and_recurrence(e, dn, dd, snap_plan ? *snap_plan : empty_sp, layer_idx);

    // 5. Q4 out_proj -> add directly into FP32 residual h_out (or overwrite in standalone test)
    encode_matmul_bufs(e, dn.wt, dn.out_w, dn_out_buf, 0, h_out, 0, M,
                       overwrite_out ? "_f32" : "_res");
  }

  void encode_gemma4_ple(id<MTLComputeCommandEncoder> e, const Gemma4LayerState& g4,
                         int tok_in_off, int M) {
    if (!g4.has_ple) return;
    if (!g4.ple_has_runtime_in && !g4.ple_has_embed) return;
    PleDims pd{};
    pd.H = uint32_t(cfg.hidden_size);
    pd.P = uint32_t(g4.ple_dim);
    pd.M = uint32_t(M);
    pd.tok_off = uint32_t(tok_in_off);
    pd.has_gate = g4.ple_has_gate ? 1u : 0u;
    pd.has_norm = g4.ple_has_norm ? 1u : 0u;
    pd.use_embed_table = g4.ple_has_runtime_in ? 0u : 1u;
    pd.eps = g4.ple_norm_eps;

    id<MTLBuffer> src_ple = g4.ple_has_runtime_in ? g4.ple_runtime_in : g4.ple_embed;
    [e setComputePipelineState:pso["ple_gate_mul"]];
    [e setBuffer:h_buf offset:0 atIndex:0];
    [e setBuffer:(g4.ple_has_gate ? g4.ple_gate_w : src_ple) offset:0 atIndex:1];
    [e setBuffer:src_ple offset:0 atIndex:2];
    [e setBuffer:tok_buf offset:0 atIndex:3];
    [e setBuffer:ple_mid_buf offset:0 atIndex:4];
    [e setBytes:&pd length:sizeof(pd) atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake(g4.ple_dim, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [e setComputePipelineState:pso["ple_proj_f32"]];
    [e setBuffer:ple_mid_buf offset:0 atIndex:0];
    [e setBuffer:g4.ple_proj_w offset:0 atIndex:1];
    [e setBuffer:ple_tmp_h_buf offset:0 atIndex:2];
    [e setBytes:&pd length:sizeof(pd) atIndex:3];
    [e dispatchThreads:MTLSizeMake(cfg.hidden_size, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [e setComputePipelineState:pso["ple_norm_add_f32"]];
    [e setBuffer:ple_tmp_h_buf offset:0 atIndex:0];
    [e setBuffer:(g4.ple_has_norm ? g4.ple_norm_w : g4.ple_proj_w) offset:0 atIndex:1];
    [e setBuffer:h_buf offset:0 atIndex:2];
    [e setBytes:&pd length:sizeof(pd) atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }

  GenAttnDims make_gen_attn_dims(const LayerSlices& ly, int M, int pos0, int win,
                                 bool verify, bool tree_mode, bool chunk_slot = false) const {
    const auto& at = ly.attn;
    GenAttnDims gd{};
    gd.Hq = uint32_t(cfg.num_heads);
    gd.Hkv = uint32_t(at.num_kv_heads);
    gd.D = uint32_t(at.head_dim);
    gd.M = uint32_t(M);
    gd.pos0 = uint32_t(pos0);
    gd.Lmax = uint32_t(slot_lmax_for(ly.kv_slot));
    gd.qkv_stride = uint32_t(ly.qkv.N);
    gd.rotary_dim = uint32_t(at.rope_proportional ? at.head_dim : at.rotary_dim);
    gd.nsplit = 1u;
    gd.window_size = uint32_t(std::max(0, win));
    gd.ring_mask = chunk_slot ? 0u : slot_ring_mask_for(ly.kv_slot);
    gd.flags = (at.has_qk_norm ? 1u : 0u) |
               (at.has_v_norm ? 2u : 0u) |
               (at.k_eq_v ? 4u : 0u) |
               ((verify && M > 1) ? 8u : 0u) |
               ((verify && tree_mode) ? 16u : 0u) |
               (chunk_slot ? 32u : 0u);
    const bool is_shared_q_only = (ly.gemma4.shared_kv_from_layer >= 0 && ly.gemma4.q_only_proj);
    gd.gate_off = uint32_t(
        is_shared_q_only
            ? (cfg.num_heads * at.head_dim)
            : ((at.k_eq_v ? (cfg.num_heads + at.num_kv_heads)
                          : (cfg.num_heads + 2 * at.num_kv_heads)) *
               at.head_dim));
    gd.eps = cfg.rms_norm_eps;
    gd.attn_scale = at.attn_scale;
    gd.n_sinks = uint32_t(kivi_n_sinks);
    gd.S_cap = uint32_t(kivi_S_cap);
    gd.M_cap = uint32_t(kivi_M_cap);
    gd.T_cap = uint32_t(kivi_T_cap);
    gd.R_cap = uint32_t(kivi_R_cap);
    return gd;
  }

  void encode_kivi_flush_blocks_d256(id<MTLComputeCommandEncoder> e, int kv_slot,
                                     int first_blk, int num_blks, int pos0, int M_pad,
                                     id<MTLBuffer> chunk_k_buf, id<MTLBuffer> chunk_v_buf) {
    if (num_blks <= 0) return;
    const int Hkv = kv_slot_hkv.empty() ? cfg.num_kv_heads : kv_slot_hkv[size_t(kv_slot)];
    GenAttnDims gd{};
    gd.Hq = uint32_t(cfg.num_heads);
    gd.Hkv = uint32_t(Hkv);
    gd.D = 256u;
    gd.pos0 = uint32_t(pos0);
    gd.n_sinks = uint32_t(kivi_n_sinks);
    gd.S_cap = uint32_t(kivi_S_cap);
    gd.M_cap = uint32_t(kivi_M_cap);
    gd.T_cap = uint32_t(kivi_T_cap);
    gd.R_cap = uint32_t(kivi_R_cap);
    gd.n_blocks = uint32_t(first_blk);
    gd.M_pad = uint32_t(M_pad);
    gd.extra0 = uint32_t(num_blks);
    const size_t s = size_t(kv_slot);

    [e setComputePipelineState:pso["kivi_q4_quantize_block_k_d256"]];
    [e setBuffer:kivi_res_k offset:s * kivi_res_layer_bytes atIndex:0];
    [e setBuffer:(chunk_k_buf ? chunk_k_buf : kivi_res_k) offset:0 atIndex:1];
    [e setBuffer:kivi_kw offset:s * kivi_kw_layer_bytes atIndex:2];
    [e setBuffer:kivi_ksb offset:s * kivi_ksb_layer_bytes atIndex:3];
    [e setBytes:&gd length:sizeof(gd) atIndex:4];
    [e dispatchThreadgroups:MTLSizeMake(num_blks, Hkv, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [e setComputePipelineState:pso["kivi_q4_quantize_block_v_d256"]];
    [e setBuffer:kivi_res_v offset:s * kivi_res_layer_bytes atIndex:0];
    [e setBuffer:(chunk_v_buf ? chunk_v_buf : kivi_res_v) offset:0 atIndex:1];
    [e setBuffer:kivi_vw offset:s * kivi_vw_layer_bytes atIndex:2];
    [e setBuffer:kivi_vsb offset:s * kivi_vsb_layer_bytes atIndex:3];
    [e setBytes:&gd length:sizeof(gd) atIndex:4];
    [e dispatchThreadgroups:MTLSizeMake(num_blks, Hkv, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }

  void encode_kivi_layer_attn_gen(id<MTLComputeCommandEncoder> e, const LayerSlices& ly,
                                  int M, int pos0, bool verify, bool tree_mode, int win,
                                  int kivi_blocks_in, int kivi_blocks_out) {
    const int Hq = cfg.num_heads;
    const int Hkv = ly.attn.num_kv_heads;
    const int D_l = ly.attn.head_dim;
    const int kv_slot = ly.kv_slot;
    const bool is_shared = (ly.gemma4.shared_kv_from_layer >= 0);
    const size_t s = size_t(kv_slot);
    id<MTLBuffer> ifb = ly.attn.inv_freq_buf ? ly.attn.inv_freq_buf : inv_freq_buf;

    if (D_l != 128 && D_l != 256) die("KIVI Q4 generalized path requires head_dim 128 or 256");

    if (M == 1) {
      GenAttnDims gd = make_gen_attn_dims(ly, 1, pos0, win, false, false, false);
      [e setComputePipelineState:pso["qk_norm_rope_kivi_m1_gen"]];
      [e setBuffer:qkv_buf offset:0 atIndex:0];
      [e setBuffer:norms_buf offset:ly.q_norm_off atIndex:1];
      [e setBuffer:norms_buf offset:ly.k_norm_off atIndex:2];
      [e setBuffer:ifb offset:0 atIndex:3];
      [e setBuffer:Q_buf offset:0 atIndex:4];
      [e setBuffer:kivi_sink_k offset:s * kivi_sink_layer_bytes atIndex:5];
      [e setBuffer:kivi_sink_v offset:s * kivi_sink_layer_bytes atIndex:6];
      [e setBuffer:kivi_res_k offset:s * kivi_res_layer_bytes atIndex:7];
      [e setBuffer:kivi_res_v offset:s * kivi_res_layer_bytes atIndex:8];
      [e setBytes:&gd length:sizeof(gd) atIndex:9];
      [e dispatchThreadgroups:MTLSizeMake(is_shared ? Hq : (Hq + 2 * Hkv), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

      const int attn_blocks = is_shared ? kivi_blocks_out : kivi_blocks_in;
      const int attn_bulk_end = kivi_n_sinks + attn_blocks * KIVI_GK;
      const int n_sinks_cur = std::min(pos0 + 1, kivi_n_sinks);
      const int res_len = std::max(0, (pos0 + 1) - attn_bulk_end);

      if (D_l == 128) {
        encode_kivi_dec_attn(e, kv_slot, pos0, attn_blocks, res_len, n_sinks_cur, win);
        if (!is_shared && kivi_blocks_out > kivi_blocks_in) {
          encode_kivi_flush_blocks(e, kv_slot, kivi_blocks_in, kivi_blocks_out - kivi_blocks_in,
                                   pos0 + 1, 64, nil, nil);
        }
        return;
      }

      const int fp_total = n_sinks_cur + res_len;
      const int num_fp16_splits = (fp_total > 0) ? 1 : 0;
      int num_q_splits = 0;
      if (attn_blocks > 0) {
        const int max_q = std::min(16, KIVI_MAX_SPLIT - num_fp16_splits);
        const int by_work = std::max(1, (attn_blocks + 3) / 4);
        num_q_splits = std::min(max_q, by_work);
      }
      const int num_total_splits = std::max(1, num_q_splits + num_fp16_splits);

      gd.n_blocks = uint32_t(attn_blocks);
      gd.bulk_end = uint32_t(attn_bulk_end);
      gd.res_len = uint32_t(res_len);
      gd.n_sinks_cur = uint32_t(n_sinks_cur);
      gd.num_q_splits = uint32_t(num_q_splits);
      gd.num_total_splits = uint32_t(num_total_splits);
      gd.nsplit = uint32_t(num_total_splits);

      [e setComputePipelineState:pso["attn_dec_kivi_q4_d256"]];
      [e setBuffer:Q_buf offset:0 atIndex:0];
      [e setBuffer:kivi_kw offset:s * kivi_kw_layer_bytes atIndex:1];
      [e setBuffer:kivi_ksb offset:s * kivi_ksb_layer_bytes atIndex:2];
      [e setBuffer:kivi_vw offset:s * kivi_vw_layer_bytes atIndex:3];
      [e setBuffer:kivi_vsb offset:s * kivi_vsb_layer_bytes atIndex:4];
      [e setBuffer:kivi_sink_k offset:s * kivi_sink_layer_bytes atIndex:5];
      [e setBuffer:kivi_sink_v offset:s * kivi_sink_layer_bytes atIndex:6];
      [e setBuffer:kivi_res_k offset:s * kivi_res_layer_bytes atIndex:7];
      [e setBuffer:kivi_res_v offset:s * kivi_res_layer_bytes atIndex:8];
      [e setBuffer:Op_buf offset:0 atIndex:9];
      [e setBuffer:ML_buf offset:0 atIndex:10];
      [e setBuffer:att_buf offset:0 atIndex:11];
      [e setBytes:&gd length:sizeof(gd) atIndex:12];
      [e dispatchThreadgroups:MTLSizeMake(num_total_splits, Hq, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

      if (num_total_splits > 1) {
        [e setComputePipelineState:pso["attn_merge_gen_d256"]];
        [e setBuffer:Op_buf offset:0 atIndex:0];
        [e setBuffer:ML_buf offset:0 atIndex:1];
        [e setBuffer:att_buf offset:0 atIndex:2];
        [e setBytes:&gd length:sizeof(gd) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(Hq, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      }

      if (!is_shared && kivi_blocks_out > kivi_blocks_in) {
        encode_kivi_flush_blocks_d256(e, kv_slot, kivi_blocks_in, kivi_blocks_out - kivi_blocks_in,
                                      pos0 + 1, 64, nil, nil);
      }
      return;
    }

    // M > 1 (Prefill or Verify)
    const size_t M_pad = align_up(size_t(M), 64);
    ensure_kivi_chunk_bufs(M_pad);

    {
      GenAttnDims gd = make_gen_attn_dims(ly, M, pos0, win, verify, tree_mode, /*chunk_slot=*/true);
      gd.Lmax = uint32_t(M_pad);
      [e setComputePipelineState:pso["qk_norm_rope_kv_write_gen"]];
      [e setBuffer:qkv_buf offset:0 atIndex:0];
      [e setBuffer:norms_buf offset:ly.q_norm_off atIndex:1];
      [e setBuffer:norms_buf offset:ly.k_norm_off atIndex:2];
      [e setBuffer:ifb offset:0 atIndex:3];
      [e setBuffer:Q_buf offset:0 atIndex:4];
      [e setBuffer:kivi_chunk_k offset:0 atIndex:5];
      [e setBuffer:kivi_chunk_v offset:0 atIndex:6];
      [e setBuffer:tr_buf offset:0 atIndex:7];
      [e setBytes:&gd length:sizeof(gd) atIndex:8];
      [e dispatchThreadgroups:MTLSizeMake(is_shared ? Hq : (Hq + 2 * Hkv), M, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    const int attn_blocks = is_shared ? kivi_blocks_out : kivi_blocks_in;
    const int attn_bulk_end = kivi_n_sinks + attn_blocks * KIVI_GK;
    const int past_len = is_shared ? (pos0 + M) : pos0;
    const int n_sinks_cur = std::min(past_len, kivi_n_sinks);
    const int res_len = std::max(0, past_len - attn_bulk_end);

    if (D_l == 128) {
      const int gqa = Hq / Hkv;
      KiviDims kd = make_kivi_dims(M, pos0, attn_blocks, res_len, n_sinks_cur, win, int(M_pad));
      kd.verify = verify ? 1u : 0u;
      kd.tree = (verify && tree_mode) ? 1u : 0u;
      kd.extra1 = is_shared ? 0u : 1u;
      const int g_heads = std::min(gqa, 4);
      const int bq_tg = (4 / g_heads) * 16;
      [e setComputePipelineState:pso["attn_prefill_kivi_q4"]];
      [e setBuffer:Q_buf offset:0 atIndex:0];
      [e setBuffer:kivi_kw offset:s * kivi_kw_layer_bytes atIndex:1];
      [e setBuffer:kivi_ksb offset:s * kivi_ksb_layer_bytes atIndex:2];
      [e setBuffer:kivi_vw offset:s * kivi_vw_layer_bytes atIndex:3];
      [e setBuffer:kivi_vsb offset:s * kivi_vsb_layer_bytes atIndex:4];
      [e setBuffer:kivi_sink_k offset:s * kivi_sink_layer_bytes atIndex:5];
      [e setBuffer:kivi_sink_v offset:s * kivi_sink_layer_bytes atIndex:6];
      [e setBuffer:kivi_res_k offset:s * kivi_res_layer_bytes atIndex:7];
      [e setBuffer:kivi_res_v offset:s * kivi_res_layer_bytes atIndex:8];
      [e setBuffer:kivi_chunk_k offset:0 atIndex:9];
      [e setBuffer:kivi_chunk_v offset:0 atIndex:10];
      [e setBuffer:tr_buf offset:0 atIndex:11];
      [e setBuffer:att_buf offset:0 atIndex:12];
      [e setBytes:&kd length:sizeof(kd) atIndex:13];
      [e dispatchThreadgroups:MTLSizeMake((M + bq_tg - 1) / bq_tg, Hq / g_heads, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
      GenAttnDims gd = make_gen_attn_dims(ly, M, pos0, win, verify, tree_mode, false);
      gd.n_blocks = uint32_t(attn_blocks);
      gd.bulk_end = uint32_t(attn_bulk_end);
      gd.res_len = uint32_t(res_len);
      gd.n_sinks_cur = uint32_t(n_sinks_cur);
      gd.M_pad = uint32_t(M_pad);
      gd.extra1 = is_shared ? 0u : 1u;
      [e setComputePipelineState:pso["attn_prefill_kivi_q4_d256"]];
      [e setBuffer:Q_buf offset:0 atIndex:0];
      [e setBuffer:kivi_kw offset:s * kivi_kw_layer_bytes atIndex:1];
      [e setBuffer:kivi_ksb offset:s * kivi_ksb_layer_bytes atIndex:2];
      [e setBuffer:kivi_vw offset:s * kivi_vw_layer_bytes atIndex:3];
      [e setBuffer:kivi_vsb offset:s * kivi_vsb_layer_bytes atIndex:4];
      [e setBuffer:kivi_sink_k offset:s * kivi_sink_layer_bytes atIndex:5];
      [e setBuffer:kivi_sink_v offset:s * kivi_sink_layer_bytes atIndex:6];
      [e setBuffer:kivi_res_k offset:s * kivi_res_layer_bytes atIndex:7];
      [e setBuffer:kivi_res_v offset:s * kivi_res_layer_bytes atIndex:8];
      [e setBuffer:kivi_chunk_k offset:0 atIndex:9];
      [e setBuffer:kivi_chunk_v offset:0 atIndex:10];
      [e setBuffer:tr_buf offset:0 atIndex:11];
      [e setBuffer:att_buf offset:0 atIndex:12];
      [e setBytes:&gd length:sizeof(gd) atIndex:13];
      [e dispatchThreadgroups:MTLSizeMake((M + 15) / 16, Hq, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    if (is_shared) return;

    if (kivi_blocks_out > kivi_blocks_in) {
      if (D_l == 128) {
        encode_kivi_flush_blocks(e, kv_slot, kivi_blocks_in, kivi_blocks_out - kivi_blocks_in,
                                 pos0, int(M_pad), kivi_chunk_k, kivi_chunk_v);
      } else {
        encode_kivi_flush_blocks_d256(e, kv_slot, kivi_blocks_in, kivi_blocks_out - kivi_blocks_in,
                                      pos0, int(M_pad), kivi_chunk_k, kivi_chunk_v);
      }
    }

    auto copy_chunk_range = [&](int start_pos, int count) {
      if (count <= 0) return;
      GenAttnDims kc = make_gen_attn_dims(ly, M, pos0, 0, false, false, false);
      kc.M_pad = uint32_t(M_pad);
      kc.extra0 = uint32_t(start_pos);
      [e setComputePipelineState:pso["kivi_copy_chunk_to_fp16_gen"]];
      [e setBuffer:kivi_chunk_k offset:0 atIndex:0];
      [e setBuffer:kivi_chunk_v offset:0 atIndex:1];
      [e setBuffer:kivi_sink_k offset:s * kivi_sink_layer_bytes atIndex:2];
      [e setBuffer:kivi_sink_v offset:s * kivi_sink_layer_bytes atIndex:3];
      [e setBuffer:kivi_res_k offset:s * kivi_res_layer_bytes atIndex:4];
      [e setBuffer:kivi_res_v offset:s * kivi_res_layer_bytes atIndex:5];
      [e setBytes:&kc length:sizeof(kc) atIndex:6];
      [e dispatchThreadgroups:MTLSizeMake(count, Hkv, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    };

    const int sink_end = std::min(pos0 + M, kivi_n_sinks);
    if (pos0 < sink_end) copy_chunk_range(pos0, sink_end - pos0);

    const int post_start = std::max(pos0, kivi_n_sinks);
    const int post_end = pos0 + M;
    if (post_end > post_start) {
      const int copy_start = std::max(post_start, post_end - kivi_R_cap);
      copy_chunk_range(copy_start, post_end - copy_start);
    }
  }

  void encode_rmsnorm_buf(id<MTLComputeCommandEncoder> e, id<MTLBuffer> w_buf, size_t w_off, int M) {
    Dims d = make_dims(0, 0, M, 0);
    [e setComputePipelineState:pso["rmsnorm_f32"]];
    [e setBuffer:h_buf offset:0 atIndex:0];
    [e setBuffer:w_buf offset:w_off atIndex:1];
    [e setBuffer:x_buf offset:0 atIndex:2];
    [e setBuffer:xnorm_buf offset:0 atIndex:3];
    [e setBytes:&d length:sizeof(d) atIndex:4];
    [e setBuffer:pf_sink offset:0 atIndex:29];
    [e setBuffer:pf_sink offset:0 atIndex:28];
    [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }

  void encode_rmsnorm_f32_out(id<MTLComputeCommandEncoder> e, id<MTLBuffer> src,
                              id<MTLBuffer> w_buf, id<MTLBuffer> dst, int M, bool add_mode) {
    Dims d = make_dims(0, 0, M, 0);
    d.extra = add_mode ? 1u : 0u;
    [e setComputePipelineState:pso["rmsnorm_f32_out"]];
    [e setBuffer:src offset:0 atIndex:0];
    [e setBuffer:w_buf offset:0 atIndex:1];
    [e setBuffer:dst offset:0 atIndex:2];
    [e setBytes:&d length:sizeof(d) atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }

  BatchQ8Dims make_batch_q8_dims(const LayerSlices& ly, int B, int pos0,
                                 int prefix_len, int tail_len, int tail_pos,
                                 int tail_cap, int win, bool is_batch, bool tree_mode) const {
    const auto& at = ly.attn;
    BatchQ8Dims bd{};
    bd.Hq = uint32_t(cfg.num_heads);
    bd.Hkv = uint32_t(at.num_kv_heads);
    bd.D = uint32_t(at.head_dim);
    bd.B = uint32_t(B);
    bd.pos0 = uint32_t(pos0);
    bd.prefix_len = uint32_t(prefix_len);
    bd.tail_len = uint32_t(tail_len);
    bd.tail_pos = uint32_t(tail_pos);
    bd.Lmax = uint32_t(slot_lmax_for(ly.kv_slot));
    bd.tail_cap = uint32_t(std::max(1, tail_cap));
    bd.qkv_stride = uint32_t(ly.qkv.N);
    bd.rotary_dim = uint32_t(at.rope_proportional ? at.head_dim : at.rotary_dim);
    bd.nsplit = 1u;
    bd.window_size = uint32_t(std::max(0, win));
    bd.ring_mask = slot_ring_mask_for(ly.kv_slot);
    bd.flags = (at.has_qk_norm ? 1u : 0u) |
               (at.has_v_norm ? 2u : 0u) |
               (at.k_eq_v ? 4u : 0u) |
               (is_batch ? 8u : 0u) |
               (tree_mode ? 16u : 0u);
    bd.eps = cfg.rms_norm_eps;
    bd.attn_scale = at.attn_scale;
    return bd;
  }

  void encode_q8_layer_attn(id<MTLComputeCommandEncoder> e, const LayerSlices& ly,
                            int M, int pos0, bool verify, bool tree_mode, int win) {
    const int Hq = cfg.num_heads;
    const int Hkv_l = ly.attn.num_kv_heads;
    const int D_l = ly.attn.head_dim;
    const int s = ly.kv_slot;
    const bool is_shared_kv = (ly.gemma4.shared_kv_from_layer >= 0);
    const std::string dtag = std::to_string(D_l);
    id<MTLBuffer> ifb = ly.attn.inv_freq_buf ? ly.attn.inv_freq_buf : inv_freq_buf;

    const size_t q8_off = (!kv_q8_slot_off.empty() && s >= 0) ? kv_q8_slot_off[size_t(s)] : 0;
    const size_t sb_off = (!kv_q8_sb_slot_off.empty() && s >= 0) ? kv_q8_sb_slot_off[size_t(s)] : 0;

    // 1. QK/V-norm + RoPE + On-the-fly Group-64 Affine Q8 KV Quantize & Write
    BatchQ8Dims bd = make_batch_q8_dims(
        ly, M, pos0, /*prefix_len=*/pos0 + 1, /*tail_len=*/0, /*tail_pos=*/0,
        /*tail_cap=*/1, win, /*is_batch=*/false, /*tree_mode=*/verify && tree_mode);
    [e setComputePipelineState:pso["qk_norm_rope_kv_write_q8"]];
    [e setBuffer:qkv_buf offset:0 atIndex:0];
    [e setBuffer:norms_buf offset:ly.q_norm_off atIndex:1];
    [e setBuffer:norms_buf offset:ly.k_norm_off atIndex:2];
    [e setBuffer:ifb offset:0 atIndex:3];
    [e setBuffer:Q_buf offset:0 atIndex:4];
    [e setBuffer:kvK_q8 offset:q8_off atIndex:5];
    [e setBuffer:kvK_sb offset:sb_off atIndex:6];
    [e setBuffer:kvV_q8 offset:q8_off atIndex:7];
    [e setBuffer:kvV_sb offset:sb_off atIndex:8];
    [e setBuffer:tr_buf offset:0 atIndex:9];
    [e setBytes:&bd length:sizeof(bd) atIndex:10];
    [e dispatchThreadgroups:MTLSizeMake(is_shared_kv ? Hq : (Hq + 2 * Hkv_l), M, 1)
      threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    if (M == 1) {
      // 2a. Zero-SRAM Single-Scale-Per-Lane Q8 FlashAttention Decode (B=1, tail_len=0)
      const int eff_lk = (win > 0 && (pos0 + 1) > win) ? win : (pos0 + 1);
      const int gqa_l = Hq / Hkv_l;
      const int at_g = (D_l >= 128 && (gqa_l % 2) == 0) ? 2 : 1;
      const int max_sp = (Hkv_l <= 2) ? DEC_SPLIT_GEN : DEC_SPLIT;
      bd.nsplit = uint32_t(std::clamp((eff_lk + 63) / 64, 1, max_sp));
      ensure_batch_attn_bufs(1, int(bd.nsplit));
      const uint32_t gx = (bd.nsplit + 3u) / 4u;
      const uint32_t tpg = std::min<uint32_t>(bd.nsplit, 4u) * 32u;

      [e setComputePipelineState:pso["attn_dec_batch_q8_d" + dtag + "_g" + std::to_string(at_g)]];
      [e setBuffer:Q_buf offset:0 atIndex:0];
      [e setBuffer:kvK_q8 offset:q8_off atIndex:1];
      [e setBuffer:kvK_sb offset:sb_off atIndex:2];
      [e setBuffer:kvV_q8 offset:q8_off atIndex:3];
      [e setBuffer:kvV_sb offset:sb_off atIndex:4];
      [e setBuffer:kvK_q8 offset:q8_off atIndex:5];  // unused when tail_len == 0
      [e setBuffer:kvK_sb offset:sb_off atIndex:6];
      [e setBuffer:kvV_q8 offset:q8_off atIndex:7];
      [e setBuffer:kvV_sb offset:sb_off atIndex:8];
      [e setBuffer:Op_buf offset:0 atIndex:9];
      [e setBuffer:ML_buf offset:0 atIndex:10];
      [e setBuffer:att_buf offset:0 atIndex:11];
      [e setBytes:&bd length:sizeof(bd) atIndex:12];
      [e dispatchThreadgroups:MTLSizeMake(gx, uint32_t(Hq / at_g), 1)
        threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];

      if (bd.nsplit > 1u) {
        [e setComputePipelineState:pso["attn_merge_batch_d" + dtag]];
        [e setBuffer:Op_buf offset:0 atIndex:0];
        [e setBuffer:ML_buf offset:0 atIndex:1];
        [e setBuffer:att_buf offset:0 atIndex:2];
        [e setBytes:&bd length:sizeof(bd) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(Hq, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      }
    } else {
      // 2b. M > 1 (Prefill or Verify): dequant single layer's active Q8 KV slice -> Metal 4 NAX FlashAttention-2!
      const int sl = slot_lmax_for(s);
      const uint32_t rmask = slot_ring_mask_for(s);
      const size_t tmp_bytes = size_t(Hkv_l) * size_t(sl) * size_t(D_l) * sizeof(uint16_t);
      ensure_q8_tmp_bufs(tmp_bytes);

      if (rmask != 0u && (pos0 + M) >= sl) {
        bd.deq_start = 0u;
        bd.deq_valid_end = uint32_t(sl);
        bd.deq_count = uint32_t(sl);
      } else {
        const int k_min_raw = (win > 0 && (pos0 + 1) > win) ? (pos0 + 1 - win) : 0;
        const int d_start = (k_min_raw & ~63);
        const int d_end = std::min(sl, int(align_up(size_t(pos0 + M), 64)));
        bd.deq_start = uint32_t(d_start);
        bd.deq_valid_end = uint32_t(pos0 + M);
        bd.deq_count = uint32_t(std::max(0, d_end - d_start));
      }

      if (bd.deq_count > 0u) {
        [e setComputePipelineState:pso["dequant_kv_q8_to_f16"]];
        [e setBuffer:kvK_q8 offset:q8_off atIndex:0];
        [e setBuffer:kvK_sb offset:sb_off atIndex:1];
        [e setBuffer:kvV_q8 offset:q8_off atIndex:2];
        [e setBuffer:kvV_sb offset:sb_off atIndex:3];
        [e setBuffer:q8_tmp_K offset:0 atIndex:4];
        [e setBuffer:q8_tmp_V offset:0 atIndex:5];
        [e setBytes:&bd length:sizeof(bd) atIndex:6];
        [e dispatchThreadgroups:MTLSizeMake(bd.deq_count, uint32_t(Hkv_l), 1)
          threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      }

      GenAttnDims gd = make_gen_attn_dims(ly, M, pos0, win, verify, tree_mode, false);
      const int nsg = 4;
      const int q_per_tg = (D_l <= 128) ? 64 : ((D_l == 256) ? 32 : 16);
      [e setComputePipelineState:pso["attn_prefill_gen_d" + dtag]];
      [e setBuffer:Q_buf offset:0 atIndex:0];
      [e setBuffer:q8_tmp_K offset:0 atIndex:1];
      [e setBuffer:q8_tmp_V offset:0 atIndex:2];
      [e setBuffer:tr_buf offset:0 atIndex:3];
      [e setBuffer:att_buf offset:0 atIndex:4];
      [e setBytes:&gd length:sizeof(gd) atIndex:5];
      [e dispatchThreadgroups:MTLSizeMake((M + q_per_tg - 1) / q_per_tg, Hq, 1)
        threadsPerThreadgroup:MTLSizeMake(nsg * 32, 1, 1)];
    }

    if (ly.attn.has_q_gate) {
      GenAttnDims gg = make_gen_attn_dims(ly, M, pos0, 0, false, false, false);
      const int hqd = Hq * D_l;
      [e setComputePipelineState:pso["mul_sigmoid_gate"]];
      [e setBuffer:att_buf offset:0 atIndex:0];
      [e setBuffer:qkv_buf offset:0 atIndex:1];
      [e setBytes:&gg length:sizeof(gg) atIndex:2];
      [e dispatchThreads:MTLSizeMake(hqd, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
  }

  void encode_batch_layer_attn(id<MTLComputeCommandEncoder> e, const LayerSlices& ly,
                               int B, int prefix_len, int tail_pos, int tail_cap, int win) {
    const int Hq = cfg.num_heads;
    const int Hkv_l = ly.attn.num_kv_heads;
    const int D_l = ly.attn.head_dim;
    const int s = ly.kv_slot;
    const bool is_shared_kv = (ly.gemma4.shared_kv_from_layer >= 0);
    const std::string dtag = std::to_string(D_l);
    id<MTLBuffer> ifb = ly.attn.inv_freq_buf ? ly.attn.inv_freq_buf : inv_freq_buf;

    const int pos0 = prefix_len + tail_pos;
    const int tail_len = tail_pos + 1;
    const int Lk = prefix_len + tail_len;
    const int eff_lk = (win > 0 && Lk > win) ? win : Lk;
    const int gqa_l = Hq / Hkv_l;
    const int at_g = (D_l >= 128 && (gqa_l % 2) == 0) ? 2 : 1;
    const int max_sp = (B == 1 && Hkv_l <= 2) ? DEC_SPLIT_GEN : DEC_SPLIT_BATCH;

    BatchQ8Dims bd = make_batch_q8_dims(
        ly, B, pos0, prefix_len, tail_len, tail_pos, tail_cap, win,
        /*is_batch=*/true, /*tree_mode=*/false);
    bd.nsplit = uint32_t(std::clamp((eff_lk + 63) / 64, 1, max_sp));
    ensure_batch_attn_bufs(B, int(bd.nsplit));
    const uint32_t gx = (bd.nsplit + 3u) / 4u;
    const uint32_t tpg = std::min<uint32_t>(bd.nsplit, 4u) * 32u;

    if (cfg.kv_mode == SG_KV_Q8) {
      const size_t pq8_off = (!kv_q8_slot_off.empty() && s >= 0) ? kv_q8_slot_off[size_t(s)] : 0;
      const size_t psb_off = (!kv_q8_sb_slot_off.empty() && s >= 0) ? kv_q8_sb_slot_off[size_t(s)] : 0;
      const size_t bq8_off = (!b_kv_slot_off.empty() && s >= 0) ? b_kv_slot_off[size_t(s)] : 0;
      const size_t bsb_off = (!b_kv_sb_slot_off.empty() && s >= 0) ? b_kv_sb_slot_off[size_t(s)] : 0;

      [e setComputePipelineState:pso["qk_norm_rope_kv_write_q8"]];
      [e setBuffer:qkv_buf offset:0 atIndex:0];
      [e setBuffer:norms_buf offset:ly.q_norm_off atIndex:1];
      [e setBuffer:norms_buf offset:ly.k_norm_off atIndex:2];
      [e setBuffer:ifb offset:0 atIndex:3];
      [e setBuffer:Q_buf offset:0 atIndex:4];
      [e setBuffer:b_kvK_q8 offset:bq8_off atIndex:5];
      [e setBuffer:b_kvK_sb offset:bsb_off atIndex:6];
      [e setBuffer:b_kvV_q8 offset:bq8_off atIndex:7];
      [e setBuffer:b_kvV_sb offset:bsb_off atIndex:8];
      [e setBuffer:tr_buf offset:0 atIndex:9];
      [e setBytes:&bd length:sizeof(bd) atIndex:10];
      [e dispatchThreadgroups:MTLSizeMake(is_shared_kv ? Hq : (Hq + 2 * Hkv_l), B, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

      [e setComputePipelineState:pso["attn_dec_batch_q8_d" + dtag + "_g" + std::to_string(at_g)]];
      [e setBuffer:Q_buf offset:0 atIndex:0];
      [e setBuffer:(kvK_q8 ? kvK_q8 : pf_sink) offset:pq8_off atIndex:1];
      [e setBuffer:(kvK_sb ? kvK_sb : pf_sink) offset:psb_off atIndex:2];
      [e setBuffer:(kvV_q8 ? kvV_q8 : pf_sink) offset:pq8_off atIndex:3];
      [e setBuffer:(kvV_sb ? kvV_sb : pf_sink) offset:psb_off atIndex:4];
      [e setBuffer:b_kvK_q8 offset:bq8_off atIndex:5];
      [e setBuffer:b_kvK_sb offset:bsb_off atIndex:6];
      [e setBuffer:b_kvV_q8 offset:bq8_off atIndex:7];
      [e setBuffer:b_kvV_sb offset:bsb_off atIndex:8];
      [e setBuffer:Op_buf offset:0 atIndex:9];
      [e setBuffer:ML_buf offset:0 atIndex:10];
      [e setBuffer:att_buf offset:0 atIndex:11];
      [e setBytes:&bd length:sizeof(bd) atIndex:12];
      [e dispatchThreadgroups:MTLSizeMake(gx, uint32_t(Hq / at_g), uint32_t(B))
        threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
    } else {
      const size_t pk_off = (!kv_slot_off.empty() && s >= 0) ? kv_slot_off[size_t(s)] : 0;
      const size_t bk_off = (!b_kv_slot_off.empty() && s >= 0) ? b_kv_slot_off[size_t(s)] : 0;

      [e setComputePipelineState:pso["qk_norm_rope_kv_write_batch_f16"]];
      [e setBuffer:qkv_buf offset:0 atIndex:0];
      [e setBuffer:norms_buf offset:ly.q_norm_off atIndex:1];
      [e setBuffer:norms_buf offset:ly.k_norm_off atIndex:2];
      [e setBuffer:ifb offset:0 atIndex:3];
      [e setBuffer:Q_buf offset:0 atIndex:4];
      [e setBuffer:b_kvK_f16 offset:bk_off atIndex:5];
      [e setBuffer:b_kvV_f16 offset:bk_off atIndex:6];
      [e setBytes:&bd length:sizeof(bd) atIndex:7];
      [e dispatchThreadgroups:MTLSizeMake(is_shared_kv ? Hq : (Hq + 2 * Hkv_l), B, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

      [e setComputePipelineState:pso["attn_dec_batch_f16_d" + dtag + "_g" + std::to_string(at_g)]];
      [e setBuffer:Q_buf offset:0 atIndex:0];
      [e setBuffer:(kvK ? kvK : pf_sink) offset:pk_off atIndex:1];
      [e setBuffer:(kvV ? kvV : pf_sink) offset:pk_off atIndex:2];
      [e setBuffer:b_kvK_f16 offset:bk_off atIndex:3];
      [e setBuffer:b_kvV_f16 offset:bk_off atIndex:4];
      [e setBuffer:Op_buf offset:0 atIndex:5];
      [e setBuffer:ML_buf offset:0 atIndex:6];
      [e setBuffer:att_buf offset:0 atIndex:7];
      [e setBytes:&bd length:sizeof(bd) atIndex:8];
      [e dispatchThreadgroups:MTLSizeMake(gx, uint32_t(Hq / at_g), uint32_t(B))
        threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
    }

    if (bd.nsplit > 1u) {
      [e setComputePipelineState:pso["attn_merge_batch_d" + dtag]];
      [e setBuffer:Op_buf offset:0 atIndex:0];
      [e setBuffer:ML_buf offset:0 atIndex:1];
      [e setBuffer:att_buf offset:0 atIndex:2];
      [e setBytes:&bd length:sizeof(bd) atIndex:3];
      [e dispatchThreadgroups:MTLSizeMake(uint32_t(Hq), uint32_t(B), 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    if (ly.attn.has_q_gate) {
      GenAttnDims gg = make_gen_attn_dims(ly, B, pos0, 0, false, false, false);
      const int hqd = Hq * D_l;
      [e setComputePipelineState:pso["mul_sigmoid_gate"]];
      [e setBuffer:att_buf offset:0 atIndex:0];
      [e setBuffer:qkv_buf offset:0 atIndex:1];
      [e setBytes:&gg length:sizeof(gg) atIndex:2];
      [e dispatchThreads:MTLSizeMake(hqd, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
  }

  // Encode ONE lockstep batched decode pass for B in 1..8 branches sharing [0..prefix_len) KV!
  void encode_forward_batch(id<MTLComputeCommandEncoder> e, int B, int prefix_len,
                            int tail_pos, int tail_cap, bool materialize_logits) {
    const int H = cfg.hidden_size, L = cfg.num_layers;
    const int Hq = cfg.num_heads, Hkv = cfg.num_kv_heads, D = cfg.head_dim;
    const int qkv_stride = (Hq + 2 * Hkv) * D;
    const int pos0 = prefix_len + tail_pos;

    // 1. Embed B branch tokens from tok_buf[0..B-1] -> h_buf[B, H]
    {
      Dims de = make_dims(0, 0, B, pos0);
      de.out_off = 0u;
      if (cfg.head_mode == SG_HEAD_Q8_ARGMAX && !embed_f16) {
        [e setComputePipelineState:pso["embed_q8_affine"]];
        [e setBuffer:tok_buf offset:0 atIndex:0];
        [e setBuffer:wt_buf offset:head_w.wt_off atIndex:1];
        [e setBuffer:h_buf offset:0 atIndex:2];
        [e setBytes:&de length:sizeof(de) atIndex:3];
      } else if (cfg.head_mode == SG_HEAD_SCREEN_Q8 && sq8_ready && !embed_f16) {
        [e setComputePipelineState:pso["embed_q8_bp4"]];
        [e setBuffer:tok_buf offset:0 atIndex:0];
        [e setBuffer:wt_buf offset:head_w.wt_off atIndex:1];
        [e setBuffer:sq8_qlo_buf offset:0 atIndex:2];
        [e setBuffer:h_buf offset:0 atIndex:3];
        [e setBytes:&de length:sizeof(de) atIndex:4];
      } else if (cfg.use_q4_embed) {
        [e setComputePipelineState:pso["embed_" + qtag()]];
        [e setBuffer:tok_buf offset:0 atIndex:0];
        [e setBuffer:wt_buf offset:head_w.wt_off atIndex:1];
        [e setBuffer:h_buf offset:0 atIndex:2];
        [e setBytes:&de length:sizeof(de) atIndex:3];
      } else {
        [e setComputePipelineState:pso["embed_f16"]];
        [e setBuffer:tok_buf offset:0 atIndex:0];
        [e setBuffer:embed_f16 offset:0 atIndex:1];
        [e setBuffer:h_buf offset:0 atIndex:2];
        [e setBytes:&de length:sizeof(de) atIndex:3];
      }
      [e dispatchThreads:MTLSizeMake(H, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    if (std::fabs(extras.embed_scale - 1.0f) > 1e-7f) {
      const uint32_t n4 = uint32_t((size_t(B) * size_t(H)) >> 2u);
      const float sc = extras.embed_scale;
      [e setComputePipelineState:pso["scale_residual_f32"]];
      [e setBuffer:h_buf offset:0 atIndex:0];
      [e setBytes:&sc length:sizeof(sc) atIndex:1];
      [e setBytes:&n4 length:sizeof(n4) atIndex:2];
      [e dispatchThreads:MTLSizeMake(n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    encode_rmsnorm(e, layers[0].input_norm_off, B, false, &layers[0].qkv);

    for (int l = 0; l < L; ++l) {
      const LayerSlices& ly = layers[l];
      const bool is_shared_kv = (ly.gemma4.shared_kv_from_layer >= 0);

      // QKV projection (reads weights ONCE across all B branches!)
      encode_matmul(e, ly.qkv, x_buf, 0, qkv_buf, 0, B, "");
      if (active_slot != SG_ADAPTER_NONE) {
        encode_lora_if_active(e, l, SG_PROJ_Q, x_buf, qkv_buf, B, ly.qkv.N, 0, false);
        if (!is_shared_kv && !ly.attn.use_gen_path) {
          encode_lora_if_active(e, l, SG_PROJ_K, x_buf, qkv_buf, B, qkv_stride, Hq * D, false);
          encode_lora_if_active(e, l, SG_PROJ_V, x_buf, qkv_buf, B, qkv_stride, (Hq + Hkv) * D, false);
        }
      }

      // Shared-prefix + private-branch-tail Q8/FP16 FlashAttention
      const int win = layer_windows[size_t(l)];
      encode_batch_layer_attn(e, ly, B, prefix_len, tail_pos, tail_cap, win);

      // o_proj + residual add (+ optional Gemma-4 post_attn_norm)
      if (ly.g4_norms.has_post_attn_norm) {
        encode_matmul(e, ly.o_proj, att_buf, 0, g4_tmp1_buf, 0, B, "_f32");
        encode_rmsnorm_f32_out(e, g4_tmp1_buf, ly.g4_norms.post_attn_norm, h_buf, B, /*add_mode=*/true);
      } else {
        encode_matmul(e, ly.o_proj, att_buf, 0, h_buf, 0, B, "_res");
        if (active_slot != SG_ADAPTER_NONE) {
          encode_lora_if_active(e, l, SG_PROJ_O, att_buf, h_buf, B, H, 0, true);
        }
      }

      // Feedforward / Sparse MoE (FP32 routers + zero-atomic moe_slot_reduce!)
      if (!ly.moe.present && !ly.has_dense_mlp) {
        die("Layer " + std::to_string(l) + " has neither dense MLP nor Sparse MoE weights");
      }
      if (ly.g4_norms.has_post_ff_norm) {
        if (ly.has_dense_mlp && ly.moe.present) {
          encode_rmsnorm(e, ly.post_norm_off, B, false, &ly.gate_up);
          encode_matmul(e, ly.gate_up, x_buf, 0, ff_buf, 0, B, act_epi());
          encode_matmul(e, ly.down_proj, ff_buf, 0, g4_tmp1_buf, 0, B, "_f32");
          if (ly.g4_norms.has_post_ff_norm_1) {
            encode_rmsnorm_f32_out(e, g4_tmp1_buf, ly.g4_norms.post_ff_norm_1, g4_tmp1_buf, B, false);
          }
          if (ly.g4_norms.router_on_unnormed_h) {
            if (ly.moe.router_w_f32) {
              encode_moe_router(e, ly.moe, h_buf, 0, moe_ids_buf, 0, moe_wts_buf, 0, B, /*x_is_f32=*/true);
            } else {
              const uint32_t n4 = uint32_t((size_t(B) * size_t(H)) >> 2u);
              [e setComputePipelineState:pso["cast_f32_to_f16"]];
              [e setBuffer:h_buf offset:0 atIndex:0];
              [e setBuffer:x_buf offset:0 atIndex:1];
              [e setBytes:&n4 length:sizeof(n4) atIndex:2];
              [e dispatchThreads:MTLSizeMake(n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
              encode_moe_router(e, ly.moe, x_buf, 0, moe_ids_buf, 0, moe_wts_buf, 0, B, /*x_is_f32=*/false);
            }
          }
          if (ly.g4_norms.has_pre_ff_norm_2) {
            encode_rmsnorm_buf(e, ly.g4_norms.pre_ff_norm_2, 0, B);
          } else {
            encode_rmsnorm(e, ly.post_norm_off, B);
          }
          encode_moe_mlp(e, ly.moe, x_buf, 0, g4_tmp2_buf, 0, B, /*overwrite=*/true,
                         /*skip_router=*/ly.g4_norms.router_on_unnormed_h);
          if (ly.g4_norms.has_post_ff_norm_2) {
            encode_rmsnorm_f32_out(e, g4_tmp2_buf, ly.g4_norms.post_ff_norm_2, g4_tmp1_buf, B, true);
          }
          encode_rmsnorm_f32_out(e, g4_tmp1_buf, ly.g4_norms.post_ff_norm, h_buf, B, true);
        } else {
          encode_rmsnorm(e, ly.post_norm_off, B, false, &ly.gate_up);
          encode_matmul(e, ly.gate_up, x_buf, 0, ff_buf, 0, B, act_epi());
          encode_matmul(e, ly.down_proj, ff_buf, 0, g4_tmp1_buf, 0, B, "_f32");
          encode_rmsnorm_f32_out(e, g4_tmp1_buf, ly.g4_norms.post_ff_norm, h_buf, B, true);
        }
      } else {
        encode_rmsnorm(e, ly.post_norm_off, B, false, ly.has_dense_mlp ? &ly.gate_up : nullptr);
        if (ly.moe.present) {
          encode_moe_mlp(e, ly.moe, x_buf, 0, h_buf, 0, B, /*overwrite=*/false);
        }
        if (ly.has_dense_mlp) {
          encode_matmul(e, ly.gate_up, x_buf, 0, ff_buf, 0, B, act_epi());
          encode_matmul(e, ly.down_proj, ff_buf, 0, h_buf, 0, B, "_res");
          if (active_slot != SG_ADAPTER_NONE) {
            encode_lora_if_active(e, l, SG_PROJ_DOWN, ff_buf, h_buf, B, H, 0, true);
          }
        }
      }

      if (ly.gemma4.has_ple) encode_gemma4_ple(e, ly.gemma4, 0, B);
      if (ly.gemma4.has_layer_scalar) {
        const uint32_t n4 = uint32_t((size_t(B) * size_t(H)) >> 2u);
        const float sc = ly.gemma4.layer_scalar;
        [e setComputePipelineState:pso["scale_residual_f32"]];
        [e setBuffer:h_buf offset:0 atIndex:0];
        [e setBytes:&sc length:sizeof(sc) atIndex:1];
        [e setBytes:&n4 length:sizeof(n4) atIndex:2];
        [e dispatchThreads:MTLSizeMake(n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }

      if (l + 1 < L) {
        encode_rmsnorm(e, layers[l + 1].input_norm_off, B, false, &layers[l + 1].qkv);
      } else {
        const bool need_xn = (cfg.head_mode == SG_HEAD_SCREEN_FP16) && !materialize_logits;
        encode_rmsnorm(e, final_norm_off, B, need_xn, &head_w, 0);
      }
    }

    // 3. Batched lm_head (screened Q8 / dense Q8 / Q4 — reads lm_head weights ONCE across all B!)
    encode_lm_head(e, 0, B, vout_buf, 0, materialize_logits, /*write_margins=*/true);
  }

  // Encode FULL forward pass (embed -> all L layers -> optional final norm & lm_head + argmax) into ONE encoder!
  // compute_head: false skips final_norm + lm_head on intermediate prefill chunks (saves 219 MB/chunk on Qwen3-4B!).
  void encode_forward(id<MTLComputeCommandEncoder> e, int tok_in_off, int M, int pos0,
                      bool verify, bool tree_mode, bool materialize_logits,
                      bool compute_head = true, int kivi_blocks_in = -1,
                      const DeltaNetSnapPlan* dn_snap = nullptr,
                      int tap_tok_off = -1,
                      bool skip_embed = false) {
    const int H = cfg.hidden_size, L = cfg.num_layers;
    const int Hq = cfg.num_heads, Hkv = cfg.num_kv_heads, D = cfg.head_dim;
    const int gqa = Hq / Hkv;
    const int qkv_stride = (Hq + 2 * Hkv) * D;
    const bool use_kivi = (cfg.kv_mode == SG_KV_KIVI_Q4);
    const int kb_in = (kivi_blocks_in >= 0) ? kivi_blocks_in : kivi_canonical_blocks(pos0);
    const int kb_out = verify ? kb_in : kivi_canonical_blocks(pos0 + M);

    if (verify && M > 1 && !use_kivi) ensure_verify_attn_bufs();

    // 1. Embedding lookup -> FP32 h_buf[M, H] (+ optional Gemma-4 sqrt(H) embed_scale)
    if (!skip_embed) {
      {
        Dims de = make_dims(0, 0, M, pos0);
        de.out_off = uint32_t(tok_in_off);
        if (cfg.head_mode == SG_HEAD_Q8_ARGMAX && !embed_f16) {
          [e setComputePipelineState:pso["embed_q8_affine"]];
          [e setBuffer:tok_buf offset:0 atIndex:0];
          [e setBuffer:wt_buf offset:head_w.wt_off atIndex:1];
          [e setBuffer:h_buf offset:0 atIndex:2];
          [e setBytes:&de length:sizeof(de) atIndex:3];
        } else if (cfg.head_mode == SG_HEAD_SCREEN_Q8 && sq8_ready && !embed_f16) {
          [e setComputePipelineState:pso["embed_q8_bp4"]];
          [e setBuffer:tok_buf offset:0 atIndex:0];
          [e setBuffer:wt_buf offset:head_w.wt_off atIndex:1];
          [e setBuffer:sq8_qlo_buf offset:0 atIndex:2];
          [e setBuffer:h_buf offset:0 atIndex:3];
          [e setBytes:&de length:sizeof(de) atIndex:4];
        } else if (cfg.use_q4_embed) {
          [e setComputePipelineState:pso["embed_" + qtag()]];
          [e setBuffer:tok_buf offset:0 atIndex:0];
          [e setBuffer:wt_buf offset:head_w.wt_off atIndex:1];
          [e setBuffer:h_buf offset:0 atIndex:2];
          [e setBytes:&de length:sizeof(de) atIndex:3];
        } else {
          [e setComputePipelineState:pso["embed_f16"]];
          [e setBuffer:tok_buf offset:0 atIndex:0];
          [e setBuffer:embed_f16 offset:0 atIndex:1];
          [e setBuffer:h_buf offset:0 atIndex:2];
          [e setBytes:&de length:sizeof(de) atIndex:3];
        }
        [e dispatchThreads:MTLSizeMake(H, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
      if (std::fabs(extras.embed_scale - 1.0f) > 1e-7f) {
        const uint32_t n4 = uint32_t((size_t(M) * size_t(H)) >> 2u);
        const float sc = extras.embed_scale;
        [e setComputePipelineState:pso["scale_residual_f32"]];
        [e setBuffer:h_buf offset:0 atIndex:0];
        [e setBytes:&sc length:sizeof(sc) atIndex:1];
        [e setBytes:&n4 length:sizeof(n4) atIndex:2];
        [e dispatchThreads:MTLSizeMake(n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
    }

    // Layer 0 input RMSNorm
    encode_rmsnorm(e, layers[0].input_norm_off, M, false, &layers[0].qkv);

    // 2. All L transformer layers (ZERO CPU sync!)
    for (int l = 0; l < L; ++l) {
      const LayerSlices& ly = layers[l];

      if (ly.layer_type == SG_LAYER_DELTANET) {
        // 2a-2d. Gated DeltaNet recurrent / chunkwise WY NAX layer (0 KV bytes, single command buffer!)
        encode_deltanet_layer(e, ly.deltanet, x_buf, h_buf, M, /*overwrite_out=*/false, dn_snap, l);
      } else {
        const size_t kv_off =
            (!kv_slot_off.empty() && ly.kv_slot >= 0) ? kv_slot_off[size_t(ly.kv_slot)] : 0;
        const bool is_shared_kv = (ly.gemma4.shared_kv_from_layer >= 0);

        // 2a. Fused QKV (or Q-only / QK k_eq_v / QKV+Gate) projection
        encode_matmul(e, ly.qkv, x_buf, 0, qkv_buf, 0, M, "");
        if (active_slot != SG_ADAPTER_NONE) {
          encode_lora_if_active(e, l, SG_PROJ_Q, x_buf, qkv_buf, M, ly.qkv.N, 0, false);
          if (!is_shared_kv && !ly.attn.use_gen_path) {
            encode_lora_if_active(e, l, SG_PROJ_K, x_buf, qkv_buf, M, qkv_stride, Hq * D, false);
            encode_lora_if_active(e, l, SG_PROJ_V, x_buf, qkv_buf, M, qkv_stride, (Hq + Hkv) * D, false);
          }
        }

        // 2b + 2c. Attention (SG_KV_Q8 OR 100% untouched Qwen3 fast path OR generalized multi-arch path!)
        const int win = layer_windows[size_t(l)];
        const int eff_lk = (win > 0 && (pos0 + 1) > win) ? win : (pos0 + 1);
        if (cfg.kv_mode == SG_KV_Q8) {
          encode_q8_layer_attn(e, ly, M, pos0, verify, tree_mode, win);
        } else if (ly.attn.use_gen_path) {
          if (use_kivi) {
            encode_kivi_layer_attn_gen(e, ly, M, pos0, verify, tree_mode, win, kb_in, kb_out);
          } else {
            const int D_l = ly.attn.head_dim;
            const int Hkv_l = ly.attn.num_kv_heads;
            const std::string dtag = std::to_string(D_l);
            id<MTLBuffer> ifb = ly.attn.inv_freq_buf ? ly.attn.inv_freq_buf : inv_freq_buf;

            GenAttnDims gd = make_gen_attn_dims(ly, M, pos0, win, verify, tree_mode, false);
            [e setComputePipelineState:pso["qk_norm_rope_kv_write_gen"]];
            [e setBuffer:qkv_buf offset:0 atIndex:0];
            [e setBuffer:norms_buf offset:ly.q_norm_off atIndex:1];
            [e setBuffer:norms_buf offset:ly.k_norm_off atIndex:2];
            [e setBuffer:ifb offset:0 atIndex:3];
            [e setBuffer:Q_buf offset:0 atIndex:4];
            [e setBuffer:kvK offset:kv_off atIndex:5];
            [e setBuffer:kvV offset:kv_off atIndex:6];
            [e setBuffer:tr_buf offset:0 atIndex:7];
            [e setBytes:&gd length:sizeof(gd) atIndex:8];
            [e dispatchThreadgroups:MTLSizeMake(is_shared_kv ? Hq : (Hq + 2 * Hkv_l), M, 1)
              threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            if (M == 1) {
              if ((D_l == 256 || D_l == 512) && eff_lk >= 256) {
                // Zero-SRAM uint4 GQA-Coalesced 4-SG FlashAttention Decode (up to 64 splits!)
                const int gqa_l = Hq / Hkv_l;
                const int at_g = (D_l == 256 && (gqa_l % 4) == 0) ? 4 : (((gqa_l % 2) == 0) ? 2 : 1);
                const int max_sp = (Hkv_l <= 2) ? DEC_SPLIT_GEN : DEC_SPLIT;
                gd.nsplit = uint32_t(std::clamp((eff_lk + 63) / 64, 1, max_sp));
                const uint32_t gx = (gd.nsplit + 3u) / 4u;
                const uint32_t tpg = std::min<uint32_t>(gd.nsplit, 4u) * 32u;
                [e setComputePipelineState:pso["attn_dec_gen_d" + dtag + "_g" + std::to_string(at_g)]];
                [e setBuffer:Q_buf offset:0 atIndex:0];
                [e setBuffer:kvK offset:kv_off atIndex:1];
                [e setBuffer:kvV offset:kv_off atIndex:2];
                [e setBuffer:Op_buf offset:0 atIndex:3];
                [e setBuffer:ML_buf offset:0 atIndex:4];
                [e setBuffer:att_buf offset:0 atIndex:5];
                [e setBytes:&gd length:sizeof(gd) atIndex:6];
                [e dispatchThreadgroups:MTLSizeMake(gx, uint32_t(Hq / at_g), 1)
                  threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
                if (gd.nsplit > 1u) {
                  [e setComputePipelineState:pso["attn_merge_gen_h4_d" + dtag]];
                  [e setBuffer:Op_buf offset:0 atIndex:0];
                  [e setBuffer:ML_buf offset:0 atIndex:1];
                  [e setBuffer:att_buf offset:0 atIndex:2];
                  [e setBytes:&gd length:sizeof(gd) atIndex:3];
                  [e dispatchThreadgroups:MTLSizeMake(Hq, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
              } else {
                gd.nsplit = uint32_t(std::clamp((eff_lk + 127) / 128, 1, DEC_SPLIT));
                [e setComputePipelineState:pso["attn_dec_gen_d" + dtag]];
                [e setBuffer:Q_buf offset:0 atIndex:0];
                [e setBuffer:kvK offset:kv_off atIndex:1];
                [e setBuffer:kvV offset:kv_off atIndex:2];
                [e setBuffer:Op_buf offset:0 atIndex:3];
                [e setBuffer:ML_buf offset:0 atIndex:4];
                [e setBuffer:att_buf offset:0 atIndex:5];
                [e setBytes:&gd length:sizeof(gd) atIndex:6];
                [e dispatchThreadgroups:MTLSizeMake(gd.nsplit, Hq, 1)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                if (gd.nsplit > 1u) {
                  [e setComputePipelineState:pso["attn_merge_gen_d" + dtag]];
                  [e setBuffer:Op_buf offset:0 atIndex:0];
                  [e setBuffer:ML_buf offset:0 atIndex:1];
                  [e setBuffer:att_buf offset:0 atIndex:2];
                  [e setBytes:&gd length:sizeof(gd) atIndex:3];
                  [e dispatchThreadgroups:MTLSizeMake(Hq, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
              }
            } else {
              const int nsg = 4;
              const int q_per_tg = (D_l <= 128) ? 64 : ((D_l == 256) ? 32 : 16);
              [e setComputePipelineState:pso["attn_prefill_gen_d" + dtag]];
              [e setBuffer:Q_buf offset:0 atIndex:0];
              [e setBuffer:kvK offset:kv_off atIndex:1];
              [e setBuffer:kvV offset:kv_off atIndex:2];
              [e setBuffer:tr_buf offset:0 atIndex:3];
              [e setBuffer:att_buf offset:0 atIndex:4];
              [e setBytes:&gd length:sizeof(gd) atIndex:5];
              [e dispatchThreadgroups:MTLSizeMake((M + q_per_tg - 1) / q_per_tg, Hq, 1)
                threadsPerThreadgroup:MTLSizeMake(nsg * 32, 1, 1)];
            }
          }

          if (ly.attn.has_q_gate) {
            GenAttnDims gg = make_gen_attn_dims(ly, M, pos0, 0, false, false, false);
            const int hqd = Hq * ly.attn.head_dim;
            [e setComputePipelineState:pso["mul_sigmoid_gate"]];
            [e setBuffer:att_buf offset:0 atIndex:0];
            [e setBuffer:qkv_buf offset:0 atIndex:1];
            [e setBytes:&gg length:sizeof(gg) atIndex:2];
            [e dispatchThreads:MTLSizeMake(hqd, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          }
        } else if (use_kivi) {
          encode_kivi_layer_attn(e, ly, M, pos0, verify, tree_mode, win, kb_in, kb_out);
        } else if (M == 1 && !is_shared_kv && eff_lk <= 256 && (gqa == 1 || gqa == 2 || gqa == 4)) {
          Dims da = make_dims(0, 0, 1, pos0);
          da.Lmax = uint32_t(slot_lmax_for(ly.kv_slot));
          da.window_size = uint32_t(win);
          da.ring_mask = slot_ring_mask_for(ly.kv_slot);
          [e setComputePipelineState:pso["fused_qk_rope_attn_dec_g" + std::to_string(gqa)]];
          [e setBuffer:qkv_buf offset:0 atIndex:0];
          [e setBuffer:norms_buf offset:ly.q_norm_off atIndex:1];
          [e setBuffer:norms_buf offset:ly.k_norm_off atIndex:2];
          [e setBuffer:inv_freq_buf offset:0 atIndex:3];
          [e setBuffer:kvK offset:kv_off atIndex:4];
          [e setBuffer:kvV offset:kv_off atIndex:5];
          [e setBuffer:att_buf offset:0 atIndex:6];
          [e setBytes:&da length:sizeof(da) atIndex:7];
          [e dispatchThreadgroups:MTLSizeMake(Hkv, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
          // 2b. Fused QK-RMSNorm + NeoX RoPE + flat FP16 KV cache write (Q-only when shared_kv!)
          {
            Dims dr = make_dims(0, ly.qkv.N, M, pos0);
            dr.Lmax = uint32_t(slot_lmax_for(ly.kv_slot));
            dr.ring_mask = slot_ring_mask_for(ly.kv_slot);
            dr.verify = (verify && M > 1) ? 1u : 0u;
            dr.tree = (verify && tree_mode) ? 1u : 0u;
            [e setComputePipelineState:pso["qk_norm_rope_kv_write"]];
            [e setBuffer:qkv_buf offset:0 atIndex:0];
            [e setBuffer:norms_buf offset:ly.q_norm_off atIndex:1];
            [e setBuffer:norms_buf offset:ly.k_norm_off atIndex:2];
            [e setBuffer:inv_freq_buf offset:0 atIndex:3];
            [e setBuffer:Q_buf offset:0 atIndex:4];
            [e setBuffer:kvK offset:kv_off atIndex:5];
            [e setBuffer:kvV offset:kv_off atIndex:6];
            [e setBuffer:tr_buf offset:0 atIndex:7];
            [e setBytes:&dr length:sizeof(dr) atIndex:8];
            [e dispatchThreadgroups:MTLSizeMake(is_shared_kv ? Hq : (Hq + 2 * Hkv), M, 1)
              threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
          }

          // 2c. FlashAttention (M=1 decode / M=2..32 verify NAX / M>1 prefill FlashAttention-2 NAX)
          if (M == 1) {
            Dims da = make_dims(0, 0, 1, pos0);
            da.Lmax = uint32_t(slot_lmax_for(ly.kv_slot));
            da.window_size = uint32_t(win);
            da.ring_mask = slot_ring_mask_for(ly.kv_slot);
            if (gqa <= 4) {
              da.nsplit = uint32_t(std::clamp((eff_lk + 63) / 64, 1, DEC_SPLIT));
              const uint32_t gx = (da.nsplit + 3u) / 4u;
              const uint32_t tpg = std::min<uint32_t>(da.nsplit, 4u) * 32u;
              [e setComputePipelineState:pso["attn_dec_g" + std::to_string(gqa)]];
              [e setBuffer:Q_buf offset:0 atIndex:0];
              [e setBuffer:kvK offset:kv_off atIndex:1];
              [e setBuffer:kvV offset:kv_off atIndex:2];
              [e setBuffer:Op_buf offset:0 atIndex:3];
              [e setBuffer:ML_buf offset:0 atIndex:4];
              [e setBuffer:att_buf offset:0 atIndex:5];
              [e setBytes:&da length:sizeof(da) atIndex:6];
              [e dispatchThreadgroups:MTLSizeMake(gx, Hkv, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
              if (da.nsplit > 1u) {
                [e setComputePipelineState:pso["attn_merge_h4"]];
                [e setBuffer:Op_buf offset:0 atIndex:0];
                [e setBuffer:ML_buf offset:0 atIndex:1];
                [e setBuffer:att_buf offset:0 atIndex:2];
                [e setBytes:&da length:sizeof(da) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(Hq, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
              }
            } else {
              da.nsplit = uint32_t(std::clamp((eff_lk + 127) / 128, 1, DEC_SPLIT));
              [e setComputePipelineState:pso["attn_dec_g8"]];
              [e setBuffer:Q_buf offset:0 atIndex:0];
              [e setBuffer:kvK offset:kv_off atIndex:1];
              [e setBuffer:kvV offset:kv_off atIndex:2];
              [e setBuffer:Op_buf offset:0 atIndex:3];
              [e setBuffer:ML_buf offset:0 atIndex:4];
              [e setBuffer:att_buf offset:0 atIndex:5];
              [e setBytes:&da length:sizeof(da) atIndex:6];
              [e setBuffer:pf_sink offset:0 atIndex:29];
              [e setBuffer:pf_sink offset:0 atIndex:28];
              [e dispatchThreadgroups:MTLSizeMake(da.nsplit, Hkv, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
              if (da.nsplit > 1u) {
                [e setComputePipelineState:pso["attn_merge"]];
                [e setBuffer:Op_buf offset:0 atIndex:0];
                [e setBuffer:ML_buf offset:0 atIndex:1];
                [e setBuffer:att_buf offset:0 atIndex:2];
                [e setBytes:&da length:sizeof(da) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(Hq, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
              }
            }
          } else if (verify) {
            const uint32_t rmask = slot_ring_mask_for(ly.kv_slot);
            const int kend = pos0 + M;
            int k_min_all = (win > 0 && (pos0 + 1) > win) ? (pos0 + 1 - win) : 0;
            if (rmask != 0u) k_min_all &= ~31;
            const int k_span = kend - k_min_all;
            Dims da = make_dims(0, 0, M, pos0);
            da.Lmax = uint32_t(slot_lmax_for(ly.kv_slot));
            da.ring_mask = rmask;
            da.verify = 1u;
            da.tree = tree_mode ? 1u : 0u;
            da.window_size = uint32_t(win);
            da.nsplit = uint32_t(std::clamp((k_span + 31) / 32, 1, MAX_SPLIT));
            const int rows_per_kv = gqa * M;
            const int nsg = (rows_per_kv <= 32) ? 2 : (rows_per_kv <= 64 ? 4 : 8);
            [e setComputePipelineState:pso["attn_verify_sg" + std::to_string(nsg)]];
            [e setBuffer:Q_buf offset:0 atIndex:0];
            [e setBuffer:kvK offset:kv_off atIndex:1];
            [e setBuffer:kvV offset:kv_off atIndex:2];
            [e setBuffer:Op_buf offset:0 atIndex:3];
            [e setBuffer:ML_buf offset:0 atIndex:4];
            [e setBuffer:tr_buf offset:0 atIndex:5];
            [e setBuffer:att_buf offset:0 atIndex:6];
            [e setBytes:&da length:sizeof(da) atIndex:7];
            [e dispatchThreadgroups:MTLSizeMake(da.nsplit, Hkv, 1) threadsPerThreadgroup:MTLSizeMake(32 * nsg, 1, 1)];
            if (da.nsplit > 1u) {
              [e setComputePipelineState:pso["attn_merge_v"]];
              [e setBuffer:Op_buf offset:0 atIndex:0];
              [e setBuffer:ML_buf offset:0 atIndex:1];
              [e setBuffer:att_buf offset:0 atIndex:2];
              [e setBytes:&da length:sizeof(da) atIndex:3];
              [e dispatchThreadgroups:MTLSizeMake((M * Hq + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
          } else {
            // Upgraded GQA-Coalesced Lockstep FlashAttention-2 NAX Prefill (NSG=4, SR=16, BK=64)
            const int g_heads = std::min(gqa, 4);
            const int bq_tg = (4 / g_heads) * 16;
            Dims da = make_dims(0, 0, M, pos0);
            da.Lmax = uint32_t(slot_lmax_for(ly.kv_slot));
            da.window_size = uint32_t(win);
            da.ring_mask = slot_ring_mask_for(ly.kv_slot);
            [e setComputePipelineState:pso["attn_prefill"]];
            [e setBuffer:Q_buf offset:0 atIndex:0];
            [e setBuffer:kvK offset:kv_off atIndex:1];
            [e setBuffer:kvV offset:kv_off atIndex:2];
            [e setBuffer:att_buf offset:0 atIndex:3];
            [e setBytes:&da length:sizeof(da) atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake((M + bq_tg - 1) / bq_tg, Hq / g_heads, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          }
        }

        // 2d. o_proj + residual add (with optional Gemma-4 post_attention_layernorm before residual add!)
        if (ly.g4_norms.has_post_attn_norm) {
          encode_matmul(e, ly.o_proj, att_buf, 0, g4_tmp1_buf, 0, M, "_f32");
          encode_rmsnorm_f32_out(e, g4_tmp1_buf, ly.g4_norms.post_attn_norm, h_buf, M, /*add_mode=*/true);
        } else {
          encode_matmul(e, ly.o_proj, att_buf, 0, h_buf, 0, M, "_res");
          if (active_slot != SG_ADAPTER_NONE) {
            encode_lora_if_active(e, l, SG_PROJ_O, att_buf, h_buf, M, H, 0, true);
          }
        }
      }

      // 2e + 2f + 2g. Feedforward / Sparse MoE block (Gemma-4 4/6-norm OR standard 2-norm!)
      if (!ly.moe.present && !ly.has_dense_mlp) {
        die("Layer " + std::to_string(l) + " has neither dense MLP nor Sparse MoE weights");
      }
      if (ly.g4_norms.has_post_ff_norm) {
        if (ly.has_dense_mlp && ly.moe.present) {
          // Gemma-4 6-norm parallel dense GeGLU + Sparse MoE GeGLU block (100% exact!)
          // Branch 1: h1 = post_ff_norm_1(mlp(pre_ff_norm(h))) -> g4_tmp1_buf
          encode_rmsnorm(e, ly.post_norm_off, M, false, &ly.gate_up);
          encode_matmul(e, ly.gate_up, x_buf, 0, ff_buf, 0, M, act_epi());
          encode_matmul(e, ly.down_proj, ff_buf, 0, g4_tmp1_buf, 0, M, "_f32");
          if (ly.g4_norms.has_post_ff_norm_1) {
            encode_rmsnorm_f32_out(e, g4_tmp1_buf, ly.g4_norms.post_ff_norm_1, g4_tmp1_buf, M, /*add_mode=*/false);
          }
          // Branch 2: router(h), h2 = post_ff_norm_2(experts(pre_ff_norm_2(h))) -> add onto g4_tmp1_buf
          if (ly.g4_norms.router_on_unnormed_h) {
            if (ly.moe.router_w_f32 && M < 64) {
              // Exact full-FP32 routing directly on h_buf (zero FP16 cast, zero M=1 vs M=17 tie flips!)
              encode_moe_router(e, ly.moe, h_buf, 0, moe_ids_buf, 0, moe_wts_buf, 0, M, /*x_is_f32=*/true);
            } else {
              const uint32_t n4 = uint32_t((size_t(M) * size_t(H)) >> 2u);
              [e setComputePipelineState:pso["cast_f32_to_f16"]];
              [e setBuffer:h_buf offset:0 atIndex:0];
              [e setBuffer:x_buf offset:0 atIndex:1];
              [e setBytes:&n4 length:sizeof(n4) atIndex:2];
              [e dispatchThreads:MTLSizeMake(n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
              encode_moe_router(e, ly.moe, x_buf, 0, moe_ids_buf, 0, moe_wts_buf, 0, M, /*x_is_f32=*/false);
            }
          }
          if (ly.g4_norms.has_pre_ff_norm_2) {
            encode_rmsnorm_buf(e, ly.g4_norms.pre_ff_norm_2, 0, M);
          } else {
            encode_rmsnorm(e, ly.post_norm_off, M);
          }
          encode_moe_mlp(e, ly.moe, x_buf, 0, g4_tmp2_buf, 0, M, /*overwrite=*/true,
                         /*skip_router=*/ly.g4_norms.router_on_unnormed_h);
          if (ly.g4_norms.has_post_ff_norm_2) {
            encode_rmsnorm_f32_out(e, g4_tmp2_buf, ly.g4_norms.post_ff_norm_2, g4_tmp1_buf, M, /*add_mode=*/true);
          }
          // Combined post_feedforward_layernorm + residual add onto h_buf
          encode_rmsnorm_f32_out(e, g4_tmp1_buf, ly.g4_norms.post_ff_norm, h_buf, M, /*add_mode=*/true);
        } else {
          // Gemma-4 4-norm dense MLP block
          encode_rmsnorm(e, ly.post_norm_off, M, false, &ly.gate_up);
          encode_matmul(e, ly.gate_up, x_buf, 0, ff_buf, 0, M, act_epi());
          encode_matmul(e, ly.down_proj, ff_buf, 0, g4_tmp1_buf, 0, M, "_f32");
          encode_rmsnorm_f32_out(e, g4_tmp1_buf, ly.g4_norms.post_ff_norm, h_buf, M, /*add_mode=*/true);
        }
      } else {
        // Standard 2-norm block (Qwen3, Llama, Mistral, SmolLM2/3, Qwen3.5, Qwen3.5-MoE)
        encode_rmsnorm(e, ly.post_norm_off, M, false, ly.has_dense_mlp ? &ly.gate_up : nullptr);
        if (ly.moe.present) {
          encode_moe_mlp(e, ly.moe, x_buf, 0, h_buf, 0, M, /*overwrite=*/false);
        }
        if (ly.has_dense_mlp) {
          encode_matmul(e, ly.gate_up, x_buf, 0, ff_buf, 0, M, act_epi());
          encode_matmul(e, ly.down_proj, ff_buf, 0, h_buf, 0, M, "_res");
          if (active_slot != SG_ADAPTER_NONE) {
            encode_lora_if_active(e, l, SG_PROJ_DOWN, ff_buf, h_buf, M, H, 0, true);
          }
        }
      }

      // 2g+. Optional Gemma-4 Per-Layer Embedding (PLE) residual injection & layer_scalar (ZERO overhead when unused!)
      if (ly.gemma4.has_ple) {
        encode_gemma4_ple(e, ly.gemma4, tok_in_off, M);
      }
      if (ly.gemma4.has_layer_scalar) {
        const uint32_t n4 = uint32_t((size_t(M) * size_t(H)) >> 2u);
        const float sc = ly.gemma4.layer_scalar;
        [e setComputePipelineState:pso["scale_residual_f32"]];
        [e setBuffer:h_buf offset:0 atIndex:0];
        [e setBytes:&sc length:sizeof(sc) atIndex:1];
        [e setBytes:&n4 length:sizeof(n4) atIndex:2];
        [e dispatchThreads:MTLSizeMake(n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }

      // Optional zero-overhead intermediate hidden-state tap capture (e.g. DFlash-2)
      if (tap_enabled && tap_tok_off >= 0 && tap_buf &&
          size_t(l) < tap_layer_slot.size() && tap_layer_slot[size_t(l)] >= 0) {
        Dims dt = make_dims(tap_n_taps, tap_layer_slot[size_t(l)], M, 0);
        dt.out_off = uint32_t(tap_tok_off);
        [e setComputePipelineState:pso["tap_pack_f32_to_f16"]];
        [e setBuffer:h_buf offset:0 atIndex:0];
        [e setBuffer:tap_buf offset:0 atIndex:1];
        [e setBytes:&dt length:sizeof(dt) atIndex:2];
        [e dispatchThreads:MTLSizeMake(size_t(H >> 2), size_t(M), 1)
          threadsPerThreadgroup:MTLSizeMake(std::min<size_t>(256, size_t(H >> 2)), 1, 1)];
      }

      // 2h. Next layer's input_norm OR final_norm (skip completely on non-final prefill chunks unless tapping!)
      if (l + 1 < L) {
        encode_rmsnorm(e, layers[l + 1].input_norm_off, M, false, &layers[l + 1].qkv);
      } else {
        const bool tap_final = (tap_enabled && tap_tok_off >= 0 && tap_buf && tap_include_final_norm);
        const bool need_xn = (cfg.head_mode == SG_HEAD_SCREEN_FP16) && !materialize_logits;
        if (verify || tap_final) {
          encode_rmsnorm(e, final_norm_off, M, need_xn, &head_w, 0);
          if (tap_final) {
            Dims dt = make_dims(tap_n_taps, tap_n_taps - 1, M, 0);
            dt.out_off = uint32_t(tap_tok_off);
            [e setComputePipelineState:pso["tap_pack_f16_to_f16"]];
            [e setBuffer:x_buf offset:0 atIndex:0];
            [e setBuffer:tap_buf offset:0 atIndex:1];
            [e setBytes:&dt length:sizeof(dt) atIndex:2];
            [e dispatchThreads:MTLSizeMake(size_t(H >> 2), size_t(M), 1)
              threadsPerThreadgroup:MTLSizeMake(std::min<size_t>(256, size_t(H >> 2)), 1, 1)];
          }
        } else if (compute_head) {
          // Only normalize the last token row (M - 1) into x_buf[0] & xnorm_buf[0]!
          encode_rmsnorm(e, final_norm_off, 1, need_xn, &head_w, M - 1);
        }
      }
    }

    // 3. lm_head + GPU argmax (skipped on non-final prefill chunks!)
    if (!compute_head) return;
    if (verify) {
      encode_lm_head(e, 0, M, vout_buf, 0, materialize_logits, /*write_margins=*/true);
    } else {
      const bool tap_final = (tap_enabled && tap_tok_off >= 0 && tap_buf && tap_include_final_norm);
      encode_lm_head(e, tap_final ? (M - 1) : 0, 1, tok_buf, tok_in_off + M, materialize_logits,
                     /*write_margins=*/(vmargin_buf != nil && M == 1));
    }
  }

  id<MTLCommandBuffer> submit_forward(int tok_in_off, int M, int pos0,
                                      bool verify, bool tree_mode, bool materialize_logits,
                                      bool compute_head = true,
                                      const DeltaNetSnapPlan* dn_snap = nullptr,
                                      int tap_tok_off = -1,
                                      id<MTLBuffer> ext_emb_src = nil,
                                      size_t ext_emb_off = 0) {
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    if (ext_emb_src != nil) {
      id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
      [blit copyFromBuffer:ext_emb_src
              sourceOffset:ext_emb_off
                  toBuffer:h_buf
         destinationOffset:0
                      size:size_t(M) * size_t(cfg.hidden_size) * sizeof(float)];
      [blit endEncoding];
    }
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];

    int kb_in = kivi_n_blocks;
    if (cfg.kv_mode == SG_KV_KIVI_Q4 && num_kv_layers > 0) {
      // If back-to-back verify_block calls would exceed circular res_cap, flush committed blocks first!
      const int bulk_end_in = kivi_n_sinks + kb_in * KIVI_GK;
      if (verify && (pos0 + M) > bulk_end_in + kivi_R_cap) {
        const int flush_to = kivi_canonical_blocks(pos0);
        if (flush_to > kb_in) {
          const int D_kivi = kv_slot_d.empty() ? cfg.head_dim : kv_slot_d[0];
          for (int slot = 0; slot < num_kv_layers; ++slot) {
            if (D_kivi == 256) {
              encode_kivi_flush_blocks_d256(e, slot, kb_in, flush_to - kb_in, pos0, 64, nil, nil);
            } else {
              encode_kivi_flush_blocks(e, slot, kb_in, flush_to - kb_in, pos0, 64, nil, nil);
            }
          }
          kb_in = flush_to;
        }
      }
    }

    encode_forward(e, tok_in_off, M, pos0, verify, tree_mode, materialize_logits, compute_head,
                   kb_in, dn_snap, tap_tok_off, /*skip_embed=*/ext_emb_src != nil);
    [e endEncoding];
    [cb commit];

    if (cfg.kv_mode == SG_KV_KIVI_Q4 && num_kv_layers > 0) {
      kivi_n_blocks = verify ? kb_in : kivi_canonical_blocks(pos0 + M);
      const int new_end = pos0 + M;
      if (new_end > kivi_n_sinks + kivi_R_cap) {
        kivi_res_valid_start = std::max(kivi_res_valid_start, new_end - kivi_R_cap);
      }
    }
    return cb;
  }

  static void wait_cb(id<MTLCommandBuffer> cb, bool spin = false) {
    if (spin) {
      while (cb.status < MTLCommandBufferStatusCompleted) {}
    }
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusError) {
      die("Metal GPU error: " + std::string(cb.error.localizedDescription.UTF8String));
    }
  }
};

}  // namespace

struct sg_engine {
  EngineImpl* impl = nullptr;
};

// ---------------------------------------------------------------------------
// Public C ABI Implementation
// ---------------------------------------------------------------------------

sg_engine* sg_engine_create(const sg_model_config* cfg, const char* metal_source_path,
                            char* err, size_t err_len) {
  @autoreleasepool {
    try {
      if (!cfg) die("sg_engine_create: cfg is NULL");
      auto* eng = new sg_engine();
      eng->impl = new EngineImpl(*cfg, metal_source_path);
      return eng;
    } catch (const std::exception& x) {
      write_err(x, err, err_len);
      return nullptr;
    }
  }
}

void sg_engine_destroy(sg_engine* e) {
  @autoreleasepool {
    if (!e) return;
    delete e->impl;
    delete e;
  }
}

int sg_engine_load_weights(sg_engine* e, const sg_model_weights* weights,
                           char* err, size_t err_len) {
  @autoreleasepool {
    try {
      if (!e || !e->impl) die("invalid engine handle");
      e->impl->load_weights(weights);
      return 0;
    } catch (const std::exception& x) {
      write_err(x, err, err_len);
      return -1;
    }
  }
}

int sg_engine_begin_load(sg_engine* e, const uint8_t* layer_has_dense_mlp,
                         char* err, size_t err_len) {
  @autoreleasepool {
    try {
      if (!e || !e->impl) die("invalid engine handle");
      e->impl->begin_load(layer_has_dense_mlp);
      return 0;
    } catch (const std::exception& x) {
      write_err(x, err, err_len);
      return -1;
    }
  }
}

int sg_engine_load_layer(sg_engine* e, int32_t layer_idx,
                         const sg_layer_weights* layer,
                         char* err, size_t err_len) {
  @autoreleasepool {
    try {
      if (!e || !e->impl) die("invalid engine handle");
      e->impl->load_layer(layer_idx, layer);
      return 0;
    } catch (const std::exception& x) {
      write_err(x, err, err_len);
      return -1;
    }
  }
}

int sg_engine_load_head(sg_engine* e,
                        const uint16_t* embed_f16,
                        const uint32_t* head_q4,
                        const uint16_t* head_sb,
                        const uint16_t* head_err_f16,
                        const uint16_t* final_norm_f16,
                        char* err, size_t err_len) {
  @autoreleasepool {
    try {
      if (!e || !e->impl) die("invalid engine handle");
      e->impl->load_head(embed_f16, head_q4, head_sb, head_err_f16, final_norm_f16);
      return 0;
    } catch (const std::exception& x) {
      write_err(x, err, err_len);
      return -1;
    }
  }
}

int sg_engine_load_head_q8(sg_engine* e,
                           const uint32_t* head_q8_u32,
                           const uint16_t* head_sb_f16,
                           const uint16_t* final_norm_f16,
                           char* err, size_t err_len) {
  @autoreleasepool {
    try {
      if (!e || !e->impl) die("invalid engine handle");
      e->impl->load_head_q8(head_q8_u32, head_sb_f16, final_norm_f16);
      return 0;
    } catch (const std::exception& x) {
      write_err(x, err, err_len);
      return -1;
    }
  }
}

int sg_engine_load_screened_q8_head(sg_engine* e,
                                    const sg_screened_q8_head_desc* desc,
                                    char* err, size_t err_len) {
  @autoreleasepool {
    try {
      if (!e || !e->impl) die("invalid engine handle");
      e->impl->load_screened_q8_head(desc);
      return 0;
    } catch (const std::exception& x) {
      write_err(x, err, err_len);
      return -1;
    }
  }
}

int sg_engine_end_load(sg_engine* e, char* err, size_t err_len) {
  @autoreleasepool {
    try {
      if (!e || !e->impl) die("invalid engine handle");
      e->impl->end_load();
      return 0;
    } catch (const std::exception& x) {
      write_err(x, err, err_len);
      return -1;
    }
  }
}

int sg_engine_register_lora(sg_engine* e, const sg_lora_desc* desc, char* err, size_t err_len) {
  @autoreleasepool {
    try {
      if (!e || !e->impl || !desc) die("invalid arguments to sg_engine_register_lora");
      auto* im = e->impl;
      if (desc->slot_id <= 0 || desc->slot_id >= SG_ADAPTER_MAX_SLOTS) die("invalid LoRA slot_id");
      if (desc->layer_idx < 0 || desc->layer_idx >= im->cfg.num_layers) die("invalid layer_idx");
      if (desc->proj_id < 0 || desc->proj_id >= SG_PROJ_COUNT) die("invalid proj_id");
      if (desc->rank <= 0 || desc->rank > 64) die("LoRA rank must be 1..64");
      if (!desc->lora_a || !desc->lora_b) die("LoRA A/B pointers cannot be NULL");

      int d_in = im->cfg.hidden_size, d_out = im->cfg.hidden_size;
      const int H = im->cfg.hidden_size, HqD = im->cfg.num_heads * im->cfg.head_dim;
      const int HkvD = im->cfg.num_kv_heads * im->cfg.head_dim, I = im->cfg.intermediate_size;
      switch (desc->proj_id) {
        case SG_PROJ_Q:    d_in = H; d_out = HqD; break;
        case SG_PROJ_K:    d_in = H; d_out = HkvD; break;
        case SG_PROJ_V:    d_in = H; d_out = HkvD; break;
        case SG_PROJ_O:    d_in = HqD; d_out = H; break;
        case SG_PROJ_GATE: d_in = H; d_out = I; break;
        case SG_PROJ_UP:   d_in = H; d_out = I; break;
        case SG_PROJ_DOWN: d_in = I; d_out = H; break;
        default: die("unsupported proj_id");
      }

      auto& ent = im->lora_slots[desc->slot_id][desc->layer_idx][desc->proj_id];
      im->ensure_lora_tmp();
      im->free_tracked_buf(ent.buf_a);
      im->free_tracked_buf(ent.buf_b);
      ent.rank = desc->rank;
      ent.d_in = d_in;
      ent.d_out = d_out;
      ent.scale = desc->scale;
      const size_t a_bytes = size_t(desc->rank) * size_t(d_in) * 2;
      const size_t b_bytes = size_t(d_out) * size_t(desc->rank) * 2;
      ent.buf_a = im->alloc_shared(a_bytes);
      ent.buf_b = im->alloc_shared(b_bytes);
      memcpy(ent.buf_a.contents, desc->lora_a, a_bytes);
      memcpy(ent.buf_b.contents, desc->lora_b, b_bytes);
      ent.present = true;
      return 0;
    } catch (const std::exception& x) {
      write_err(x, err, err_len);
      return -1;
    }
  }
}

int sg_engine_set_adapter_slot(sg_engine* e, int32_t slot_id) {
  if (!e || !e->impl) return -1;
  if (slot_id < 0 || slot_id >= SG_ADAPTER_MAX_SLOTS) return -1;
  e->impl->active_slot = slot_id;
  return 0;
}

void sg_engine_reset_kv(sg_engine* e) {
  if (!e || !e->impl) return;
  e->impl->reset_kv_and_states();
}

int sg_engine_rollback_kv(sg_engine* e, int32_t new_len) {
  if (!e || !e->impl) return -1;
  return e->impl->rollback_kv_internal(new_len);
}

int sg_engine_compact_kv(sg_engine* e, int32_t base_pos,
                         const int32_t* keep_indices, int32_t n_keep) {
  if (!e || !e->impl || base_pos < 0 || n_keep < 0) return -1;
  auto* im = e->impl;
  if (base_pos > im->kv_len) return -1;
  if (n_keep == 0) return im->rollback_kv_internal(base_pos);
  if (!keep_indices) return -1;

  bool is_contiguous = true;
  int32_t prev_idx = -1;
  for (int32_t k = 0; k < n_keep; ++k) {
    const int32_t idx = keep_indices[k];
    if (idx <= prev_idx || base_pos + idx >= im->kv_len) return -1;
    if (idx != k) is_contiguous = false;
    prev_idx = idx;
  }
  if (is_contiguous) return im->rollback_kv_internal(base_pos + n_keep);
  if (im->batch_active) return -1;
  if (im->cfg.kv_mode != SG_KV_FP16 && im->cfg.kv_mode != SG_KV_Q8) return -1;

  @autoreleasepool {
    const size_t Lkv = size_t(im->num_kv_layers);
    if (Lkv > 0) {
      id<MTLCommandBuffer> cb = [im->queue commandBuffer];
      id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
      for (size_t s = 0; s < Lkv; ++s) {
        const int rcap = (s < im->kv_slot_ring_cap.size()) ? im->kv_slot_ring_cap[s] : 0;
        const size_t lmax = size_t(im->slot_lmax_for(int(s)));
        const size_t Hkv = size_t(im->kv_slot_hkv[s]);
        const size_t D_s = size_t(im->kv_slot_d[s]);
        if (im->cfg.kv_mode == SG_KV_Q8) {
          const size_t row_q8_b = D_s;
          const size_t row_sb_b = (D_s / 64) * 4;
          const size_t base_q8 = im->kv_q8_slot_off[s];
          const size_t base_sb = im->kv_q8_sb_slot_off[s];
          for (int32_t k = 0; k < n_keep; ++k) {
            const int32_t idx = keep_indices[k];
            if (idx == k) continue;
            const size_t src_row = (rcap > 0) ? size_t((base_pos + idx) % rcap) : size_t(base_pos + idx);
            const size_t dst_row = (rcap > 0) ? size_t((base_pos + k) % rcap) : size_t(base_pos + k);
            if (src_row == dst_row) continue;
            for (size_t h = 0; h < Hkv; ++h) {
              const size_t hq_off = base_q8 + h * lmax * row_q8_b;
              const size_t hs_off = base_sb + h * lmax * row_sb_b;
              [blit copyFromBuffer:im->kvK_q8 sourceOffset:hq_off + src_row * row_q8_b
                          toBuffer:im->kvK_q8 destinationOffset:hq_off + dst_row * row_q8_b
                              size:row_q8_b];
              [blit copyFromBuffer:im->kvV_q8 sourceOffset:hq_off + src_row * row_q8_b
                          toBuffer:im->kvV_q8 destinationOffset:hq_off + dst_row * row_q8_b
                              size:row_q8_b];
              [blit copyFromBuffer:im->kvK_sb sourceOffset:hs_off + src_row * row_sb_b
                          toBuffer:im->kvK_sb destinationOffset:hs_off + dst_row * row_sb_b
                              size:row_sb_b];
              [blit copyFromBuffer:im->kvV_sb sourceOffset:hs_off + src_row * row_sb_b
                          toBuffer:im->kvV_sb destinationOffset:hs_off + dst_row * row_sb_b
                              size:row_sb_b];
            }
          }
        } else {
          const size_t row_bytes = D_s * 2;
          const size_t base_off = im->kv_slot_off[s];
          for (int32_t k = 0; k < n_keep; ++k) {
            const int32_t idx = keep_indices[k];
            if (idx == k) continue;
            const size_t src_row = (rcap > 0) ? size_t((base_pos + idx) % rcap) : size_t(base_pos + idx);
            const size_t dst_row = (rcap > 0) ? size_t((base_pos + k) % rcap) : size_t(base_pos + k);
            if (src_row == dst_row) continue;
            for (size_t h = 0; h < Hkv; ++h) {
              const size_t h_off = base_off + h * lmax * row_bytes;
              [blit copyFromBuffer:im->kvK sourceOffset:h_off + src_row * row_bytes
                          toBuffer:im->kvK destinationOffset:h_off + dst_row * row_bytes
                              size:row_bytes];
              [blit copyFromBuffer:im->kvV sourceOffset:h_off + src_row * row_bytes
                          toBuffer:im->kvV destinationOffset:h_off + dst_row * row_bytes
                              size:row_bytes];
            }
          }
        }
      }
      [blit endEncoding];
      [cb commit];
      EngineImpl::wait_cb(cb, true);
    }
    im->kv_len = base_pos + n_keep;
  }
  return 0;
}

int32_t sg_engine_kv_len(const sg_engine* e) {
  return (e && e->impl) ? e->impl->kv_len : 0;
}

int32_t sg_engine_kv_cap(const sg_engine* e) {
  return (e && e->impl) ? e->impl->kv_cap : 0;
}

size_t sg_engine_kv_snapshot_bytes(const sg_engine* e, int32_t n_tokens) {
  if (!e || !e->impl || n_tokens < 0) return 0;
  const auto* im = e->impl;
  if (im->num_kv_layers <= 0 || n_tokens == 0) return 0;
  const size_t Lkv = size_t(im->num_kv_layers);
  if (im->cfg.kv_mode == SG_KV_KIVI_Q4) {
    const size_t Hkv = size_t(im->kv_slot_hkv.empty() ? im->cfg.num_kv_heads : im->kv_slot_hkv[0]);
    const size_t D = size_t(im->kv_slot_d.empty() ? im->cfg.head_dim : im->kv_slot_d[0]);
    const size_t vw_words = D / 8;
    const size_t v_groups = D / 64;
    const size_t nb = size_t(im->kivi_canonical_blocks(n_tokens));
    const size_t bulk_end = size_t(im->kivi_n_sinks) + nb * KIVI_GK;
    const size_t ns = size_t(std::min<int>(n_tokens, im->kivi_n_sinks));
    const size_t nr = (size_t(n_tokens) > bulk_end) ? (size_t(n_tokens) - bulk_end) : 0;
    const size_t per_head = nb * (D * 8 * 4 + D * 4 + KIVI_GK * (vw_words * 4 + v_groups * 4)) +
                            2 * (ns + nr) * D * 2;
    return 16 + Lkv * Hkv * per_head;
  }
  if (im->cfg.kv_mode == SG_KV_Q8) {
    size_t tot_q8 = 0, tot_sb = 0;
    for (size_t s = 0; s < Lkv; ++s) {
      const int rcap = (s < im->kv_slot_ring_cap.size()) ? im->kv_slot_ring_cap[s] : 0;
      const size_t rows = (rcap > 0) ? size_t(std::min<int>(n_tokens, rcap)) : size_t(n_tokens);
      const size_t hkv = size_t(im->kv_slot_hkv[s]);
      const size_t d = size_t(im->kv_slot_d[s]);
      tot_q8 += align_up(hkv * rows * d, 16);
      tot_sb += align_up(hkv * rows * (d / 64) * 4, 16);
    }
    return 16 + 2 * (tot_q8 + tot_sb);
  }
  size_t half_sz = 0;
  for (size_t s = 0; s < Lkv; ++s) {
    const int rcap = (s < im->kv_slot_ring_cap.size()) ? im->kv_slot_ring_cap[s] : 0;
    const size_t rows = (rcap > 0) ? size_t(std::min<int>(n_tokens, rcap)) : size_t(n_tokens);
    half_sz += size_t(im->kv_slot_hkv[s]) * rows * size_t(im->kv_slot_d[s]) * 2;
  }
  return 2 * half_sz;
}

int sg_engine_snapshot_kv(const sg_engine* e, int32_t n_tokens, void* out_buf, size_t buf_bytes) {
  if (!e || !e->impl || n_tokens < 0) return -1;
  const auto* im = e->impl;
  if (n_tokens > im->kv_len) return -1;
  const size_t req = sg_engine_kv_snapshot_bytes(e, n_tokens);
  if (req == 0) return 0;
  if (!out_buf || buf_bytes < req) return -1;

  const size_t Lkv = size_t(im->num_kv_layers);

  if (im->cfg.kv_mode == SG_KV_KIVI_Q4) {
    const size_t Hkv = size_t(im->kv_slot_hkv.empty() ? im->cfg.num_kv_heads : im->kv_slot_hkv[0]);
    const size_t D = size_t(im->kv_slot_d.empty() ? im->cfg.head_dim : im->kv_slot_d[0]);
    const size_t vw_words = D / 8;
    const size_t v_groups = D / 64;
    const int nb = im->kivi_canonical_blocks(n_tokens);
    const int bulk_end = im->kivi_n_sinks + nb * KIVI_GK;
    const int ns = std::min<int>(n_tokens, im->kivi_n_sinks);
    const int nr = std::max(0, n_tokens - bulk_end);
    if (nb > im->kivi_n_blocks) return -1;
    uint32_t hdr[4] = {0x4B495634u, uint32_t(nb), uint32_t(ns), uint32_t(nr)};
    char* dst = (char*)out_buf;
    memcpy(dst, hdr, 16);
    dst += 16;

    const size_t cpy_kw = size_t(nb) * D * 8 * 4;
    const size_t cpy_ksb = size_t(nb) * D * 4;
    const size_t cpy_vw = size_t(nb) * KIVI_GK * vw_words * 4;
    const size_t cpy_vsb = size_t(nb) * KIVI_GK * v_groups * 4;
    const size_t kw_hs = size_t(im->kivi_M_cap) * D * 8 * 4;
    const size_t ksb_hs = size_t(im->kivi_M_cap) * D * 4;
    const size_t vw_hs = size_t(im->kivi_T_cap) * vw_words * 4;
    const size_t vsb_hs = size_t(im->kivi_T_cap) * v_groups * 4;
    const size_t sk_hs = size_t(im->kivi_S_cap) * D * 2;
    const size_t rk_hs = size_t(im->kivi_R_cap) * D * 2;

    for (size_t fh = 0; fh < Lkv * Hkv; ++fh) {
      if (nb > 0) {
        memcpy(dst, (const char*)im->kivi_kw.contents + fh * kw_hs, cpy_kw); dst += cpy_kw;
        memcpy(dst, (const char*)im->kivi_ksb.contents + fh * ksb_hs, cpy_ksb); dst += cpy_ksb;
        memcpy(dst, (const char*)im->kivi_vw.contents + fh * vw_hs, cpy_vw); dst += cpy_vw;
        memcpy(dst, (const char*)im->kivi_vsb.contents + fh * vsb_hs, cpy_vsb); dst += cpy_vsb;
      }
      if (ns > 0) {
        const size_t sb = size_t(ns) * D * 2;
        memcpy(dst, (const char*)im->kivi_sink_k.contents + fh * sk_hs, sb); dst += sb;
        memcpy(dst, (const char*)im->kivi_sink_v.contents + fh * sk_hs, sb); dst += sb;
      }
      for (int r = 0; r < nr; ++r) {
        const int pos = bulk_end + r;
        const size_t rslot = size_t((pos - im->kivi_n_sinks) % im->kivi_R_cap);
        memcpy(dst, (const char*)im->kivi_res_k.contents + fh * rk_hs + rslot * D * 2, D * 2);
        dst += D * 2;
        memcpy(dst, (const char*)im->kivi_res_v.contents + fh * rk_hs + rslot * D * 2, D * 2);
        dst += D * 2;
      }
    }
    return 0;
  }

  if (im->cfg.kv_mode == SG_KV_Q8) {
    @autoreleasepool {
      size_t tot_q8 = 0, tot_sb = 0;
      for (size_t s = 0; s < Lkv; ++s) {
        const int rcap = (s < im->kv_slot_ring_cap.size()) ? im->kv_slot_ring_cap[s] : 0;
        const size_t rows = (rcap > 0) ? size_t(std::min<int>(n_tokens, rcap)) : size_t(n_tokens);
        const size_t hkv = size_t(im->kv_slot_hkv[s]);
        const size_t d = size_t(im->kv_slot_d[s]);
        tot_q8 += align_up(hkv * rows * d, 16);
        tot_sb += align_up(hkv * rows * (d / 64) * 4, 16);
      }
      const size_t payload = 2 * (tot_q8 + tot_sb);
      id<MTLBuffer> stg = [im->dev newBufferWithLength:payload options:MTLResourceStorageModeShared];
      if (!stg) return -1;
      const size_t base_kq8 = 0;
      const size_t base_ksb = tot_q8;
      const size_t base_vq8 = tot_q8 + tot_sb;
      const size_t base_vsb = 2 * tot_q8 + tot_sb;
      id<MTLCommandBuffer> cb = [im->queue commandBuffer];
      id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
      size_t off_q8 = 0, off_sb = 0;
      for (size_t s = 0; s < Lkv; ++s) {
        const int rcap = (s < im->kv_slot_ring_cap.size()) ? im->kv_slot_ring_cap[s] : 0;
        const int rows = (rcap > 0) ? std::min<int>(n_tokens, rcap) : n_tokens;
        const int src_lmax = im->slot_lmax_for(int(s));
        const size_t hkv = size_t(im->kv_slot_hkv[s]);
        const size_t d = size_t(im->kv_slot_d[s]);
        im->encode_kv_copy_rows_q8(
            ce, im->kvK_q8, im->kv_q8_slot_off[s], im->kvK_sb, im->kv_q8_sb_slot_off[s],
            im->kvV_q8, im->kv_q8_slot_off[s], im->kvV_sb, im->kv_q8_sb_slot_off[s],
            stg, base_kq8 + off_q8, stg, base_ksb + off_sb,
            stg, base_vq8 + off_q8, stg, base_vsb + off_sb,
            int(hkv), rows, src_lmax, rows, int(d));
        off_q8 += align_up(hkv * size_t(rows) * d, 16);
        off_sb += align_up(hkv * size_t(rows) * (d / 64) * 4, 16);
      }
      [ce endEncoding];
      [cb commit];
      EngineImpl::wait_cb(cb, false);
      uint32_t hdr[4] = {0x51384B56u, uint32_t(n_tokens), uint32_t(Lkv), 0u};
      memcpy(out_buf, hdr, 16);
      memcpy((char*)out_buf + 16, stg.contents, payload);
    }
    return 0;
  }

  @autoreleasepool {
    const size_t half_sz = req / 2;
    id<MTLBuffer> stg = [im->dev newBufferWithLength:req options:MTLResourceStorageModeShared];
    if (!stg) return -1;
    id<MTLCommandBuffer> cb = [im->queue commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    size_t stg_off = 0;
    for (size_t s = 0; s < Lkv; ++s) {
      const int rcap = (s < im->kv_slot_ring_cap.size()) ? im->kv_slot_ring_cap[s] : 0;
      const int rows = (rcap > 0) ? std::min<int>(n_tokens, rcap) : n_tokens;
      const int src_lmax = im->slot_lmax_for(int(s));
      const size_t slot_sz = size_t(im->kv_slot_hkv[s]) * size_t(rows) * size_t(im->kv_slot_d[s]) * 2;
      im->encode_kv_copy_rows(ce, im->kvK, im->kv_slot_off[s], im->kvV, im->kv_slot_off[s],
                              stg, stg_off, stg, half_sz + stg_off,
                              im->kv_slot_hkv[s], rows, src_lmax, rows, false,
                              im->kv_slot_d[s]);
      stg_off += slot_sz;
    }
    [ce endEncoding];
    [cb commit];
    EngineImpl::wait_cb(cb, false);
    memcpy(out_buf, stg.contents, req);
  }
  return 0;
}

int sg_engine_restore_kv(sg_engine* e, int32_t n_tokens, const void* in_buf, size_t buf_bytes) {
  if (!e || !e->impl || n_tokens < 0) return -1;
  auto* im = e->impl;
  if (n_tokens > im->cfg.max_seq_len) return -1;
  const size_t req = sg_engine_kv_snapshot_bytes(e, n_tokens);
  if (n_tokens == 0 || im->num_kv_layers <= 0) {
    im->reset_kv_and_states();
    im->kv_len = n_tokens;
    return 0;
  }
  if (!in_buf || buf_bytes < req) return -1;
  try {
    im->kv_len = 0;
    im->kivi_n_blocks = 0;
    im->ensure_kv_capacity(n_tokens);
  } catch (...) {
    return -1;
  }

  const size_t Lkv = size_t(im->num_kv_layers);

  if (im->cfg.kv_mode == SG_KV_KIVI_Q4) {
    const size_t Hkv = size_t(im->kv_slot_hkv.empty() ? im->cfg.num_kv_heads : im->kv_slot_hkv[0]);
    const size_t D = size_t(im->kv_slot_d.empty() ? im->cfg.head_dim : im->kv_slot_d[0]);
    const size_t vw_words = D / 8;
    const size_t v_groups = D / 64;
    uint32_t hdr[4];
    const char* src = (const char*)in_buf;
    memcpy(hdr, src, 16);
    src += 16;
    if (hdr[0] != 0x4B495634u) return -1;
    const int nb = int(hdr[1]), ns = int(hdr[2]), nr = int(hdr[3]);
    const int bulk_end = im->kivi_n_sinks + nb * KIVI_GK;

    const size_t cpy_kw = size_t(nb) * D * 8 * 4;
    const size_t cpy_ksb = size_t(nb) * D * 4;
    const size_t cpy_vw = size_t(nb) * KIVI_GK * vw_words * 4;
    const size_t cpy_vsb = size_t(nb) * KIVI_GK * v_groups * 4;
    const size_t kw_hs = size_t(im->kivi_M_cap) * D * 8 * 4;
    const size_t ksb_hs = size_t(im->kivi_M_cap) * D * 4;
    const size_t vw_hs = size_t(im->kivi_T_cap) * vw_words * 4;
    const size_t vsb_hs = size_t(im->kivi_T_cap) * v_groups * 4;
    const size_t sk_hs = size_t(im->kivi_S_cap) * D * 2;
    const size_t rk_hs = size_t(im->kivi_R_cap) * D * 2;

    for (size_t fh = 0; fh < Lkv * Hkv; ++fh) {
      if (nb > 0) {
        memcpy((char*)im->kivi_kw.contents + fh * kw_hs, src, cpy_kw); src += cpy_kw;
        memcpy((char*)im->kivi_ksb.contents + fh * ksb_hs, src, cpy_ksb); src += cpy_ksb;
        memcpy((char*)im->kivi_vw.contents + fh * vw_hs, src, cpy_vw); src += cpy_vw;
        memcpy((char*)im->kivi_vsb.contents + fh * vsb_hs, src, cpy_vsb); src += cpy_vsb;
      }
      if (ns > 0) {
        const size_t sb = size_t(ns) * D * 2;
        memcpy((char*)im->kivi_sink_k.contents + fh * sk_hs, src, sb); src += sb;
        memcpy((char*)im->kivi_sink_v.contents + fh * sk_hs, src, sb); src += sb;
      }
      for (int r = 0; r < nr; ++r) {
        const int pos = bulk_end + r;
        const size_t rslot = size_t((pos - im->kivi_n_sinks) % im->kivi_R_cap);
        memcpy((char*)im->kivi_res_k.contents + fh * rk_hs + rslot * D * 2, src, D * 2);
        src += D * 2;
        memcpy((char*)im->kivi_res_v.contents + fh * rk_hs + rslot * D * 2, src, D * 2);
        src += D * 2;
      }
    }
    im->kivi_n_blocks = nb;
    im->kivi_res_valid_start = bulk_end;
    im->kv_len = n_tokens;
    return 0;
  }

  if (im->cfg.kv_mode == SG_KV_Q8) {
    uint32_t hdr[4];
    memcpy(hdr, in_buf, 16);
    if (hdr[0] != 0x51384B56u || int32_t(hdr[1]) != n_tokens || size_t(hdr[2]) != Lkv) return -1;
    @autoreleasepool {
      size_t tot_q8 = 0, tot_sb = 0;
      for (size_t s = 0; s < Lkv; ++s) {
        const int rcap = (s < im->kv_slot_ring_cap.size()) ? im->kv_slot_ring_cap[s] : 0;
        const size_t rows = (rcap > 0) ? size_t(std::min<int>(n_tokens, rcap)) : size_t(n_tokens);
        const size_t hkv = size_t(im->kv_slot_hkv[s]);
        const size_t d = size_t(im->kv_slot_d[s]);
        tot_q8 += align_up(hkv * rows * d, 16);
        tot_sb += align_up(hkv * rows * (d / 64) * 4, 16);
      }
      const size_t payload = 2 * (tot_q8 + tot_sb);
      id<MTLBuffer> stg = [im->dev newBufferWithLength:payload options:MTLResourceStorageModeShared];
      if (!stg) return -1;
      memcpy(stg.contents, (const char*)in_buf + 16, payload);
      const size_t base_kq8 = 0;
      const size_t base_ksb = tot_q8;
      const size_t base_vq8 = tot_q8 + tot_sb;
      const size_t base_vsb = 2 * tot_q8 + tot_sb;
      id<MTLCommandBuffer> cb = [im->queue commandBuffer];
      id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
      size_t off_q8 = 0, off_sb = 0;
      for (size_t s = 0; s < Lkv; ++s) {
        const int rcap = (s < im->kv_slot_ring_cap.size()) ? im->kv_slot_ring_cap[s] : 0;
        const int rows = (rcap > 0) ? std::min<int>(n_tokens, rcap) : n_tokens;
        const int dst_lmax = im->slot_lmax_for(int(s));
        const size_t hkv = size_t(im->kv_slot_hkv[s]);
        const size_t d = size_t(im->kv_slot_d[s]);
        im->encode_kv_copy_rows_q8(
            ce, stg, base_kq8 + off_q8, stg, base_ksb + off_sb,
            stg, base_vq8 + off_q8, stg, base_vsb + off_sb,
            im->kvK_q8, im->kv_q8_slot_off[s], im->kvK_sb, im->kv_q8_sb_slot_off[s],
            im->kvV_q8, im->kv_q8_slot_off[s], im->kvV_sb, im->kv_q8_sb_slot_off[s],
            int(hkv), rows, rows, dst_lmax, int(d));
        off_q8 += align_up(hkv * size_t(rows) * d, 16);
        off_sb += align_up(hkv * size_t(rows) * (d / 64) * 4, 16);
      }
      [ce endEncoding];
      [cb commit];
      EngineImpl::wait_cb(cb, false);
    }
    im->kv_len = n_tokens;
    im->kv_high_water = n_tokens;
    return 0;
  }

  @autoreleasepool {
    const size_t half_sz = req / 2;
    id<MTLBuffer> stg = [im->dev newBufferWithLength:req options:MTLResourceStorageModeShared];
    if (!stg) return -1;
    memcpy(stg.contents, in_buf, req);
    id<MTLCommandBuffer> cb = [im->queue commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    size_t stg_off = 0;
    for (size_t s = 0; s < Lkv; ++s) {
      const int rcap = (s < im->kv_slot_ring_cap.size()) ? im->kv_slot_ring_cap[s] : 0;
      const int rows = (rcap > 0) ? std::min<int>(n_tokens, rcap) : n_tokens;
      const int dst_lmax = im->slot_lmax_for(int(s));
      const size_t slot_sz = size_t(im->kv_slot_hkv[s]) * size_t(rows) * size_t(im->kv_slot_d[s]) * 2;
      im->encode_kv_copy_rows(ce, stg, stg_off, stg, half_sz + stg_off,
                              im->kvK, im->kv_slot_off[s], im->kvV, im->kv_slot_off[s],
                              im->kv_slot_hkv[s], rows, rows, dst_lmax, false,
                              im->kv_slot_d[s]);
      stg_off += slot_sz;
    }
    [ce endEncoding];
    [cb commit];
    EngineImpl::wait_cb(cb, false);
  }
  im->kv_len = n_tokens;
  im->kv_high_water = n_tokens;
  return 0;
}

int sg_engine_set_eos_ids(sg_engine* e, const int32_t* ids, int32_t n_ids) {
  if (!e || !e->impl) return -1;
  auto* im = e->impl;
  im->engine_eos_ids.clear();
  if (ids && n_ids > 0) {
    const int32_t cap = std::min<int32_t>(n_ids, 16);
    for (int32_t i = 0; i < cap; ++i) {
      const int32_t tid = ids[i];
      if (tid < 0) continue;
      if (std::find(im->engine_eos_ids.begin(), im->engine_eos_ids.end(), tid) ==
          im->engine_eos_ids.end()) {
        im->engine_eos_ids.push_back(tid);
      }
    }
  }
  return 0;
}

int sg_engine_prefill(sg_engine* e, const int32_t* tokens, int32_t n_tokens,
                      float* out_logits, int32_t* out_next_token,
                      char* err, size_t err_len) {
  @autoreleasepool {
    try {
      if (!e || !e->impl || !tokens || n_tokens <= 0) die("sg_engine_prefill: invalid args");
      auto* im = e->impl;
      if (!im->weights_loaded) die("weights not loaded");
      if (im->batch_active) die("sg_engine_prefill called while batch_active; call sg_engine_batch_end first");
      if (im->kv_len + n_tokens > im->cfg.max_seq_len) die("KV cache overflow in prefill");
      const int max_chunk = im->max_prefill_chunk();
      im->ensure_batch_scratch(std::min(n_tokens, max_chunk));
      im->ensure_kv_capacity(im->kv_len + n_tokens);
      const int raw_tap_start = (im->tap_enabled && im->tap_window_cap > 0 && n_tokens > im->tap_window_cap)
                                    ? (n_tokens - im->tap_window_cap)
                                    : 0;
      // Align tap_start down to a prefill chunk boundary so chunk sizes stay 100% bit-identical to AR!
      const int tap_start = (raw_tap_start / max_chunk) * max_chunk;
      const int tap_need = n_tokens - tap_start;
      if (im->tap_enabled) {
        im->ensure_tap_capacity(tap_need);
        im->tap_captured_tokens = 0;
      }

      const double t0 = now_sec();
      int32_t* tb = (int32_t*)im->tok_buf.contents;
      std::vector<id<MTLCommandBuffer>> cbs;
      int done = 0;
      while (done < n_tokens) {
        const int chunk = std::min(max_chunk, n_tokens - done);
        const bool is_last = (done + chunk == n_tokens);
        const int pos0 = im->kv_len;
        memcpy(tb + pos0, tokens + done, size_t(chunk) * sizeof(int32_t));
        DeltaNetSnapPlan sp = im->build_dn_snap_plan(pos0, chunk, /*save_m1=*/is_last, /*save_end=*/true);
        const DeltaNetSnapPlan* sp_ptr = (im->dn_snap_total_bytes > 0) ? &sp : nullptr;
        const int tap_off = (im->tap_enabled && done >= tap_start) ? (done - tap_start) : -1;
        id<MTLCommandBuffer> cb = im->submit_forward(
            pos0, chunk, pos0, false, false,
            is_last && (out_logits != nullptr),
            /*compute_head=*/is_last, sp_ptr,
            /*tap_tok_off=*/tap_off);
        cbs.push_back(cb);
        im->kv_len += chunk;
        im->kv_high_water = std::max(im->kv_high_water, im->kv_len);
        done += chunk;
      }
      for (id<MTLCommandBuffer> cb : cbs) {
        EngineImpl::wait_cb(cb, false);
      }
      if (im->tap_enabled) im->tap_captured_tokens = tap_need;
      im->last_prefill_ms = (now_sec() - t0) * 1e3;

      if (out_next_token) *out_next_token = tb[im->kv_len];
      if (out_logits) {
        memcpy(out_logits, im->logits_buf.contents, size_t(im->cfg.vocab_size) * sizeof(float));
      }
      return 0;
    } catch (const std::exception& x) {
      write_err(x, err, err_len);
      return -1;
    }
  }
}

int sg_engine_prefill_embeddings(sg_engine* e, const float* embeds_f32, int32_t n_tokens,
                                 float* out_logits, int32_t* out_next_token,
                                 char* err, size_t err_len) {
  @autoreleasepool {
    try {
      if (!e || !e->impl || !embeds_f32 || n_tokens <= 0)
        die("sg_engine_prefill_embeddings: invalid args");
      auto* im = e->impl;
      if (!im->weights_loaded) die("weights not loaded");
      if (im->batch_active) die("sg_engine_prefill_embeddings called while batch_active; call sg_engine_batch_end first");
      if (im->kv_len + n_tokens > im->cfg.max_seq_len)
        die("KV cache overflow in prefill_embeddings");
      const int H = im->cfg.hidden_size;
      const int max_chunk = im->max_prefill_chunk();
      im->ensure_batch_scratch(std::min(n_tokens, max_chunk));
      im->ensure_kv_capacity(im->kv_len + n_tokens);
      const int raw_tap_start = (im->tap_enabled && im->tap_window_cap > 0 && n_tokens > im->tap_window_cap)
                                    ? (n_tokens - im->tap_window_cap)
                                    : 0;
      const int tap_start = (raw_tap_start / max_chunk) * max_chunk;
      const int tap_need = n_tokens - tap_start;
      if (im->tap_enabled) {
        im->ensure_tap_capacity(tap_need);
        im->tap_captured_tokens = 0;
      }

      const size_t emb_bytes = size_t(n_tokens) * size_t(H) * sizeof(float);
      id<MTLBuffer> ext_emb = im->alloc_shared(emb_bytes);
      try {
        memcpy(ext_emb.contents, embeds_f32, emb_bytes);

        const double t0 = now_sec();
        int32_t* tb = (int32_t*)im->tok_buf.contents;
        std::vector<id<MTLCommandBuffer>> cbs;
        int done = 0;
        while (done < n_tokens) {
          const int chunk = std::min(max_chunk, n_tokens - done);
          const bool is_last = (done + chunk == n_tokens);
          const int pos0 = im->kv_len;
          memset(tb + pos0, 0, size_t(chunk) * sizeof(int32_t));
          DeltaNetSnapPlan sp = im->build_dn_snap_plan(pos0, chunk, /*save_m1=*/is_last, /*save_end=*/true);
          const DeltaNetSnapPlan* sp_ptr = (im->dn_snap_total_bytes > 0) ? &sp : nullptr;
          const int tap_off = (im->tap_enabled && done >= tap_start) ? (done - tap_start) : -1;
          const size_t emb_off = size_t(done) * size_t(H) * sizeof(float);
          id<MTLCommandBuffer> cb = im->submit_forward(
              pos0, chunk, pos0, false, false,
              is_last && (out_logits != nullptr),
              /*compute_head=*/is_last, sp_ptr,
              /*tap_tok_off=*/tap_off,
              /*ext_emb_src=*/ext_emb,
              /*ext_emb_off=*/emb_off);
          cbs.push_back(cb);
          im->kv_len += chunk;
          im->kv_high_water = std::max(im->kv_high_water, im->kv_len);
          done += chunk;
        }
        for (id<MTLCommandBuffer> cb : cbs) {
          EngineImpl::wait_cb(cb, false);
        }
        if (im->tap_enabled) im->tap_captured_tokens = tap_need;
        im->last_prefill_ms = (now_sec() - t0) * 1e3;

        if (out_next_token) *out_next_token = tb[im->kv_len];
        if (out_logits) {
          memcpy(out_logits, im->logits_buf.contents, size_t(im->cfg.vocab_size) * sizeof(float));
        }
        im->free_tracked_buf(ext_emb);
        return 0;
      } catch (...) {
        im->free_tracked_buf(ext_emb);
        throw;
      }
    } catch (const std::exception& x) {
      write_err(x, err, err_len);
      return -1;
    }
  }
}

int sg_engine_decode_step(sg_engine* e, int32_t token,
                          float* out_logits, int32_t* out_next_token,
                          char* err, size_t err_len) {
  @autoreleasepool {
    try {
      if (!e || !e->impl) die("sg_engine_decode_step: invalid engine");
      auto* im = e->impl;
      if (!im->weights_loaded) die("weights not loaded");
      if (im->batch_active) die("sg_engine_decode_step called while batch_active; call sg_engine_batch_end first");
      if (im->kv_len + 1 > im->cfg.max_seq_len) die("KV cache overflow in decode_step");
      im->ensure_kv_capacity(im->kv_len + 1);
      if (im->tap_enabled) {
        im->ensure_tap_capacity(1);
        im->tap_captured_tokens = 0;
      }

      int32_t* tb = (int32_t*)im->tok_buf.contents;
      const int pos0 = im->kv_len;
      tb[pos0] = token;

      const double t0 = now_sec();
      id<MTLCommandBuffer> cb = im->submit_forward(
          pos0, 1, pos0, false, false, out_logits != nullptr, true, nullptr,
          /*tap_tok_off=*/im->tap_enabled ? 0 : -1);
      EngineImpl::wait_cb(cb, true);
      if (im->tap_enabled) im->tap_captured_tokens = 1;
      im->last_decode_ms = (now_sec() - t0) * 1e3;
      im->last_gpu_decode_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
      im->kv_len += 1;
      im->kv_high_water = std::max(im->kv_high_water, im->kv_len);

      if (out_next_token) *out_next_token = tb[im->kv_len];
      if (out_logits) {
        memcpy(out_logits, im->logits_buf.contents, size_t(im->cfg.vocab_size) * sizeof(float));
      }
      return 0;
    } catch (const std::exception& x) {
      write_err(x, err, err_len);
      return -1;
    }
  }
}

int sg_engine_batch_begin(sg_engine* e, int32_t batch_size, int32_t max_branch_tokens,
                          char* err, size_t err_len) {
  @autoreleasepool {
    try {
      if (!e || !e->impl) die("sg_engine_batch_begin: invalid engine");
      auto* im = e->impl;
      if (!im->weights_loaded) die("sg_engine_batch_begin: weights not loaded");
      if (im->batch_active) die("sg_engine_batch_begin: batch already active; call sg_engine_batch_end first");
      if (batch_size < 1 || batch_size > BMAX)
        die("sg_engine_batch_begin: batch_size must be in 1..8");
      if (max_branch_tokens < 1)
        die("sg_engine_batch_begin: max_branch_tokens must be >= 1");
      if (im->kv_len + max_branch_tokens > im->cfg.max_seq_len)
        die("sg_engine_batch_begin: prefix kv_len + max_branch_tokens exceeds max_seq_len");
      if (batch_size > 1 && im->cfg.kv_mode == SG_KV_KIVI_Q4) {
        die("sg_engine_batch_begin: SG_KV_KIVI_Q4 is blocked for B > 1 batched decode "
            "(use SG_KV_Q8 or SG_KV_FP16 to prevent reasoning quality degradation)");
      }
      if (im->cfg.kv_mode != SG_KV_Q8 && im->cfg.kv_mode != SG_KV_FP16) {
        die("sg_engine_batch_begin: requires SG_KV_Q8 or SG_KV_FP16");
      }
      for (int l = 0; l < im->cfg.num_layers; ++l) {
        if (im->layers[size_t(l)].layer_type == SG_LAYER_DELTANET) {
          die("sg_engine_batch_begin: DeltaNet recurrent layers are not supported in batched decode");
        }
      }

      im->ensure_batch_scratch(batch_size);
      im->ensure_batch_attn_bufs(batch_size, (batch_size == 1) ? DEC_SPLIT_GEN : DEC_SPLIT_BATCH);

      const int tail_cap = int(align_up(size_t(max_branch_tokens), 16));
      const int Lkv = im->num_kv_layers;
      im->b_kv_slot_off.assign(size_t(Lkv), 0);
      im->b_kv_branch_stride.assign(size_t(Lkv), 0);
      im->b_kv_sb_slot_off.assign(size_t(Lkv), 0);
      im->b_kv_sb_branch_stride.assign(size_t(Lkv), 0);

      if (Lkv > 0) {
        if (im->cfg.kv_mode == SG_KV_Q8) {
          size_t tot_q8 = 0, tot_sb = 0;
          for (int s = 0; s < Lkv; ++s) {
            const size_t hkv = size_t(im->kv_slot_hkv[size_t(s)]);
            const size_t d = size_t(im->kv_slot_d[size_t(s)]);
            const size_t g = d / 64;
            const size_t b_q8 = hkv * size_t(tail_cap) * d;
            const size_t b_sb = hkv * size_t(tail_cap) * g * 4;
            im->b_kv_slot_off[size_t(s)] = tot_q8;
            im->b_kv_branch_stride[size_t(s)] = b_q8;
            im->b_kv_sb_slot_off[size_t(s)] = tot_sb;
            im->b_kv_sb_branch_stride[size_t(s)] = b_sb;
            tot_q8 += align_up(size_t(batch_size) * b_q8, 256);
            tot_sb += align_up(size_t(batch_size) * b_sb, 256);
          }
          im->b_kvK_q8 = im->alloc_private(tot_q8);
          im->b_kvK_sb = im->alloc_private(tot_sb);
          im->b_kvV_q8 = im->alloc_private(tot_q8);
          im->b_kvV_sb = im->alloc_private(tot_sb);
          im->b_kv_bytes = size_t(im->b_kvK_q8.length) + size_t(im->b_kvK_sb.length) +
                           size_t(im->b_kvV_q8.length) + size_t(im->b_kvV_sb.length);
        } else {
          size_t tot_f16 = 0;
          for (int s = 0; s < Lkv; ++s) {
            const size_t hkv = size_t(im->kv_slot_hkv[size_t(s)]);
            const size_t d = size_t(im->kv_slot_d[size_t(s)]);
            const size_t b_f16 = hkv * size_t(tail_cap) * d * 2;
            im->b_kv_slot_off[size_t(s)] = tot_f16;
            im->b_kv_branch_stride[size_t(s)] = b_f16;
            tot_f16 += align_up(size_t(batch_size) * b_f16, 256);
          }
          im->b_kvK_f16 = im->alloc_private(tot_f16);
          im->b_kvV_f16 = im->alloc_private(tot_f16);
          im->b_kv_bytes = size_t(im->b_kvK_f16.length) + size_t(im->b_kvV_f16.length);
        }
        im->kv_bytes += im->b_kv_bytes;
      }

      im->batch_active = true;
      im->batch_size = batch_size;
      im->batch_prefix_len = im->kv_len;
      im->batch_max_branch_tokens = max_branch_tokens;
      im->batch_tail_cap = tail_cap;
      im->batch_step = 0;
      return 0;
    } catch (const std::exception& x) {
      write_err(x, err, err_len);
      return -1;
    }
  }
}

int sg_engine_decode_batch(sg_engine* e, const int32_t* tokens, int32_t batch_size,
                           float* out_logits, int32_t* out_argmax,
                           char* err, size_t err_len) {
  @autoreleasepool {
    try {
      if (!e || !e->impl || !tokens) die("sg_engine_decode_batch: invalid args");
      auto* im = e->impl;
      if (!im->batch_active) die("sg_engine_decode_batch: batch not active; call sg_engine_batch_begin first");
      if (batch_size != im->batch_size)
        die("sg_engine_decode_batch: batch_size mismatch with active batch");
      if (im->batch_step >= im->batch_max_branch_tokens)
        die("sg_engine_decode_batch: exceeded max_branch_tokens");

      int32_t* tb = (int32_t*)im->tok_buf.contents;
      memcpy(tb, tokens, size_t(batch_size) * sizeof(int32_t));

      const double t0 = now_sec();
      id<MTLCommandBuffer> cb = [im->queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      im->encode_forward_batch(enc, batch_size, im->batch_prefix_len,
                               im->batch_step, im->batch_tail_cap,
                               out_logits != nullptr);
      [enc endEncoding];
      [cb commit];
      EngineImpl::wait_cb(cb, true);
      im->last_decode_ms = (now_sec() - t0) * 1e3;
      im->last_gpu_decode_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
      im->batch_step += 1;

      if (out_argmax) {
        memcpy(out_argmax, im->vout_buf.contents, size_t(batch_size) * sizeof(int32_t));
      }
      if (out_logits) {
        memcpy(out_logits, im->logits_buf.contents,
               size_t(batch_size) * size_t(im->cfg.vocab_size) * sizeof(float));
      }
      return 0;
    } catch (const std::exception& x) {
      write_err(x, err, err_len);
      return -1;
    }
  }
}

int sg_engine_batch_compact(sg_engine* e, const int32_t* keep_branches, int32_t n_keep,
                            char* err, size_t err_len) {
  @autoreleasepool {
    try {
      if (!e || !e->impl || !keep_branches) die("sg_engine_batch_compact: invalid args");
      auto* im = e->impl;
      if (!im->batch_active) die("sg_engine_batch_compact: batch not active");
      if (n_keep < 1 || n_keep > im->batch_size)
        die("sg_engine_batch_compact: n_keep out of range [1, batch_size]");

      int32_t prev = -1;
      bool need_copy = false;
      for (int32_t k = 0; k < n_keep; ++k) {
        const int32_t src_b = keep_branches[k];
        if (src_b <= prev || src_b >= im->batch_size)
          die("sg_engine_batch_compact: keep_branches must be strictly increasing in [0, batch_size)");
        if (src_b != k) need_copy = true;
        prev = src_b;
      }

      if (need_copy && im->batch_step > 0 && im->num_kv_layers > 0) {
        id<MTLCommandBuffer> cb = [im->queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        for (int s = 0; s < im->num_kv_layers; ++s) {
          const size_t base_off = im->b_kv_slot_off[size_t(s)];
          const size_t b_stride = im->b_kv_branch_stride[size_t(s)];
          if (im->cfg.kv_mode == SG_KV_Q8) {
            const size_t sb_off = im->b_kv_sb_slot_off[size_t(s)];
            const size_t sb_stride = im->b_kv_sb_branch_stride[size_t(s)];
            for (int32_t k = 0; k < n_keep; ++k) {
              const int32_t src_b = keep_branches[k];
              if (src_b == k) continue;
              [blit copyFromBuffer:im->b_kvK_q8 sourceOffset:base_off + size_t(src_b) * b_stride
                          toBuffer:im->b_kvK_q8 destinationOffset:base_off + size_t(k) * b_stride
                              size:b_stride];
              [blit copyFromBuffer:im->b_kvV_q8 sourceOffset:base_off + size_t(src_b) * b_stride
                          toBuffer:im->b_kvV_q8 destinationOffset:base_off + size_t(k) * b_stride
                              size:b_stride];
              [blit copyFromBuffer:im->b_kvK_sb sourceOffset:sb_off + size_t(src_b) * sb_stride
                          toBuffer:im->b_kvK_sb destinationOffset:sb_off + size_t(k) * sb_stride
                              size:sb_stride];
              [blit copyFromBuffer:im->b_kvV_sb sourceOffset:sb_off + size_t(src_b) * sb_stride
                          toBuffer:im->b_kvV_sb destinationOffset:sb_off + size_t(k) * sb_stride
                              size:sb_stride];
            }
          } else {
            for (int32_t k = 0; k < n_keep; ++k) {
              const int32_t src_b = keep_branches[k];
              if (src_b == k) continue;
              [blit copyFromBuffer:im->b_kvK_f16 sourceOffset:base_off + size_t(src_b) * b_stride
                          toBuffer:im->b_kvK_f16 destinationOffset:base_off + size_t(k) * b_stride
                              size:b_stride];
              [blit copyFromBuffer:im->b_kvV_f16 sourceOffset:base_off + size_t(src_b) * b_stride
                          toBuffer:im->b_kvV_f16 destinationOffset:base_off + size_t(k) * b_stride
                              size:b_stride];
            }
          }
        }
        [blit endEncoding];
        [cb commit];
        EngineImpl::wait_cb(cb, true);
      }

      im->batch_size = n_keep;
      return 0;
    } catch (const std::exception& x) {
      write_err(x, err, err_len);
      return -1;
    }
  }
}

int sg_engine_batch_end(sg_engine* e) {
  @autoreleasepool {
    if (!e || !e->impl) return -1;
    auto* im = e->impl;
    if (!im->batch_active) return 0;
    const int saved_prefix = im->batch_prefix_len;
    im->free_batch_kv_buffers();
    im->kv_len = saved_prefix;
    return 0;
  }
}

int sg_engine_generate_greedy(sg_engine* e,
                              const int32_t* prompt, int32_t n_prompt,
                              int32_t max_new_tokens, int32_t eos_id,
                              int32_t reset_kv, int32_t ignore_eos,
                              int32_t* out_tokens, int32_t* out_n_generated,
                              double* itl_ms_buf,
                              sg_gen_stats* out_stats,
                              char* err, size_t err_len) {
  @autoreleasepool {
    try {
      if (!e || !e->impl || !prompt || n_prompt <= 0 || max_new_tokens <= 0)
        die("sg_engine_generate_greedy: invalid args");
      auto* im = e->impl;
      if (!im->weights_loaded) die("weights not loaded");
      if (im->batch_active) die("sg_engine_generate_greedy called while batch_active; call sg_engine_batch_end first");
      if (reset_kv) im->reset_kv_and_states();
      if (im->kv_len + n_prompt + max_new_tokens > im->cfg.max_seq_len)
        die("KV cache capacity exceeded in generate_greedy");
      const int max_chunk = im->max_prefill_chunk();
      im->ensure_batch_scratch(std::min(n_prompt, max_chunk));
      // Pre-grow KV for prompt + up to 256 decode tokens BEFORE timing to eliminate mid-decode realloc stalls!
      const int pre_kv = std::min(im->cfg.max_seq_len,
                                  im->kv_len + n_prompt + std::min(max_new_tokens, 256));
      im->ensure_kv_capacity(pre_kv);

      int32_t* tb = (int32_t*)im->tok_buf.contents;

      // 1. Pipelined chunked prefill (skips lm_head on non-final chunks + zero inter-chunk CPU sync!)
      const double tp0 = now_sec();
      double gpu_pf_s = 0.0;
      std::vector<id<MTLCommandBuffer>> pf_cbs;
      int pf_done = 0;
      while (pf_done < n_prompt) {
        const int chunk = std::min(max_chunk, n_prompt - pf_done);
        const bool is_last = (pf_done + chunk == n_prompt);
        const int pos0 = im->kv_len;
        memcpy(tb + pos0, prompt + pf_done, size_t(chunk) * sizeof(int32_t));
        DeltaNetSnapPlan sp = im->build_dn_snap_plan(pos0, chunk, /*save_m1=*/is_last, /*save_end=*/true);
        const DeltaNetSnapPlan* sp_ptr = (im->dn_snap_total_bytes > 0) ? &sp : nullptr;
        id<MTLCommandBuffer> cb = im->submit_forward(
            pos0, chunk, pos0, false, false, false, /*compute_head=*/is_last, sp_ptr);
        pf_cbs.push_back(cb);
        im->kv_len += chunk;
        im->kv_high_water = std::max(im->kv_high_water, im->kv_len);
        pf_done += chunk;
      }
      for (id<MTLCommandBuffer> cb : pf_cbs) {
        EngineImpl::wait_cb(cb, false);
        gpu_pf_s += (cb.GPUEndTime - cb.GPUStartTime);
      }
      const double tp1 = now_sec();
      const double prefill_ms = (tp1 - tp0) * 1e3;
      im->last_prefill_ms = prefill_ms;

      const int base_pos = im->kv_len;
      int generated = 1;
      const int32_t first_tok = tb[base_pos];
      if (out_tokens) out_tokens[0] = first_tok;

      // 2. 2-deep pipelined GPU decode completely inside C++ (with dynamic KV grow-on-demand!)
      std::vector<double> itls;
      itls.reserve(size_t(max_new_tokens));
      double gpu_dec_s = 0.0;
      const double td0 = now_sec();
      double prev_t = td0;

      const bool stop_immediately = (!ignore_eos && im->is_eos_token(first_tok, eos_id));
      if (!stop_immediately && max_new_tokens > 1) {
        std::deque<id<MTLCommandBuffer>> inflight;
        const int steps_wanted = max_new_tokens - 1;
        int submitted = 0;

        while (submitted < steps_wanted || !inflight.empty()) {
          if (submitted < steps_wanted && inflight.empty() &&
              (base_pos + submitted + 1) > im->kv_cap) {
            im->kv_len = base_pos + submitted;
            im->kv_high_water = std::max(im->kv_high_water, im->kv_len);
            im->ensure_kv_capacity(base_pos + submitted + 1);
          }
          while (submitted < steps_wanted && inflight.size() < 2u &&
                 (base_pos + submitted + 1) <= im->kv_cap) {
            const int p = base_pos + submitted;
            inflight.push_back(im->submit_forward(p, 1, p, false, false, false));
            ++submitted;
          }
          id<MTLCommandBuffer> cb = inflight.front();
          inflight.pop_front();
          EngineImpl::wait_cb(cb, false);
          const double cur_t = now_sec();
          const double itl = (cur_t - prev_t) * 1e3;
          prev_t = cur_t;
          gpu_dec_s += (cb.GPUEndTime - cb.GPUStartTime);

          const int32_t tok = tb[base_pos + generated];
          if (out_tokens) out_tokens[generated] = tok;
          if (itl_ms_buf) itl_ms_buf[generated - 1] = itl;
          itls.push_back(itl);
          ++generated;

          if (!ignore_eos && im->is_eos_token(tok, eos_id)) {
            while (!inflight.empty()) {
              EngineImpl::wait_cb(inflight.front(), false);
              inflight.pop_front();
            }
            break;
          }
        }
        im->kv_len = base_pos + submitted;
        im->kv_high_water = std::max(im->kv_high_water, im->kv_len);
        im->rollback_kv_internal(base_pos + (generated - 1));
      }

      const double td1 = now_sec();
      const double decode_ms = (td1 - td0) * 1e3;
      const int decode_steps = generated - 1;
      im->last_decode_ms = decode_ms;
      im->last_gpu_decode_ms = gpu_dec_s * 1e3;

      if (out_n_generated) *out_n_generated = generated;
      if (out_stats) {
        sg_gen_stats st{};
        st.prompt_tokens = n_prompt;
        st.generated_tokens = generated;
        st.prefill_ms = prefill_ms;
        st.decode_ms = decode_ms;
        st.gpu_prefill_ms = gpu_pf_s * 1e3;
        st.gpu_decode_ms = gpu_dec_s * 1e3;
        if (decode_steps > 0) {
          st.cpu_gap_us = std::max(0.0, (decode_ms - st.gpu_decode_ms) * 1e3 / double(decode_steps));
          const double sec_per_tok = (decode_ms * 1e-3) / double(decode_steps);
          st.effective_gbs = (double(im->active_decode_bytes) / 1e9) / std::max(sec_per_tok, 1e-9);
        }
        if (!itls.empty()) {
          std::sort(itls.begin(), itls.end());
          auto pct = [&](double q) {
            const double idx = q * double(itls.size() - 1);
            const size_t lo = size_t(idx), hi = std::min(lo + 1, itls.size() - 1);
            const double frac = idx - double(lo);
            return itls[lo] * (1.0 - frac) + itls[hi] * frac;
          };
          st.itl_p50_ms = pct(0.50);
          st.itl_p95_ms = pct(0.95);
          st.itl_p99_ms = pct(0.99);
        }
        *out_stats = st;
      }
      return 0;
    } catch (const std::exception& x) {
      write_err(x, err, err_len);
      return -1;
    }
  }
}

int sg_engine_decode_greedy_stream(sg_engine* e,
                                   int32_t start_token,
                                   int32_t max_steps,
                                   const int32_t* eos_ids, int32_t n_eos,
                                   int32_t ignore_eos,
                                   int32_t* out_tokens, int32_t* out_n_generated,
                                   double* itl_ms_buf,
                                   sg_token_callback on_token,
                                   void* user_data,
                                   double* out_decode_ms,
                                   double* out_gpu_decode_ms,
                                   char* err, size_t err_len) {
  @autoreleasepool {
    try {
      if (!e || !e->impl || max_steps <= 0) die("sg_engine_decode_greedy_stream: invalid args");
      auto* im = e->impl;
      if (!im->weights_loaded) die("weights not loaded");
      if (im->batch_active) die("sg_engine_decode_greedy_stream called while batch_active; call sg_engine_batch_end first");
      if (im->kv_len + max_steps > im->cfg.max_seq_len)
        die("KV cache capacity exceeded in decode_greedy_stream");

      auto is_eos_tok = [&](int32_t t) -> bool {
        if (ignore_eos) return false;
        if (eos_ids && n_eos > 0) {
          for (int32_t i = 0; i < n_eos; ++i) {
            if (eos_ids[i] == t) return true;
          }
        }
        return im->is_eos_token(t, -1);
      };

      const int base_pos = im->kv_len;
      const int pre_kv = std::min(im->cfg.max_seq_len, base_pos + std::min(max_steps, 256));
      im->ensure_kv_capacity(pre_kv);
      int32_t* tb = (int32_t*)im->tok_buf.contents;
      tb[base_pos] = start_token;

      std::deque<id<MTLCommandBuffer>> inflight;
      int submitted = 0;
      int produced = 0;
      double gpu_dec_s = 0.0;
      const double td0 = now_sec();
      double prev_t = td0;

      while (submitted < max_steps || !inflight.empty()) {
        if (submitted < max_steps && inflight.empty() &&
            (base_pos + submitted + 1) > im->kv_cap) {
          im->kv_len = base_pos + submitted;
          im->kv_high_water = std::max(im->kv_high_water, im->kv_len);
          im->ensure_kv_capacity(base_pos + submitted + 1);
        }
        while (submitted < max_steps && inflight.size() < 2u &&
               (base_pos + submitted + 1) <= im->kv_cap) {
          const int p = base_pos + submitted;
          inflight.push_back(im->submit_forward(p, 1, p, false, false, false));
          ++submitted;
        }
        id<MTLCommandBuffer> cb = inflight.front();
        inflight.pop_front();
        EngineImpl::wait_cb(cb, false);
        const double cur_t = now_sec();
        const double itl = (cur_t - prev_t) * 1e3;
        prev_t = cur_t;
        gpu_dec_s += (cb.GPUEndTime - cb.GPUStartTime);

        const int32_t tok = tb[base_pos + produced + 1];
        if (out_tokens) out_tokens[produced] = tok;
        if (itl_ms_buf) itl_ms_buf[produced] = itl;
        ++produced;

        bool stop = is_eos_tok(tok);
        if (on_token) {
          if (on_token(tok, itl, user_data) != 0) stop = true;
        }
        if (stop) {
          while (!inflight.empty()) {
            EngineImpl::wait_cb(inflight.front(), false);
            inflight.pop_front();
          }
          break;
        }
      }

      im->kv_len = base_pos + submitted;
      im->kv_high_water = std::max(im->kv_high_water, im->kv_len);
      im->rollback_kv_internal(base_pos + produced);
      const double decode_ms = (now_sec() - td0) * 1e3;
      im->last_decode_ms = decode_ms;
      im->last_gpu_decode_ms = gpu_dec_s * 1e3;
      if (out_n_generated) *out_n_generated = produced;
      if (out_decode_ms) *out_decode_ms = decode_ms;
      if (out_gpu_decode_ms) *out_gpu_decode_ms = gpu_dec_s * 1e3;
      return 0;
    } catch (const std::exception& x) {
      write_err(x, err, err_len);
      return -1;
    }
  }
}

int sg_engine_verify_block(sg_engine* e,
                           const int32_t* tokens, int32_t m,
                           const int32_t* tree_parent,
                           const int32_t* tree_depth,
                           const uint32_t* tree_anc,
                           float* out_logits,
                           int32_t* out_argmax,
                           char* err, size_t err_len) {
  @autoreleasepool {
    try {
      if (!e || !e->impl || !tokens || m < 1 || m > VMAX)
        die("sg_engine_verify_block: m must be in 1..32");
      auto* im = e->impl;
      if (!im->weights_loaded) die("weights not loaded");
      if (im->batch_active) die("sg_engine_verify_block called while batch_active; call sg_engine_batch_end first");
      if (im->kv_len + m > im->cfg.max_seq_len) die("KV cache overflow in verify_block");
      im->ensure_kv_capacity(im->kv_len + m);
      if (im->tap_enabled) {
        im->ensure_tap_capacity(m);
        im->tap_captured_tokens = 0;
      }

      const int pos0 = im->kv_len;
      int32_t* tb = (int32_t*)im->tok_buf.contents;
      memcpy(tb + pos0, tokens, size_t(m) * sizeof(int32_t));

      const bool is_tree = (tree_depth != nullptr && tree_anc != nullptr);
      if (is_tree) {
        int32_t* tr = (int32_t*)im->tr_buf.contents;
        for (int r = 0; r < m; ++r) {
          tr[r] = tree_parent ? tree_parent[r] : (r - 1);
          tr[VMAX + r] = tree_depth[r];
          tr[2 * VMAX + r] = int32_t(tree_anc[r]);
        }
      }

      const double t0 = now_sec();
      id<MTLCommandBuffer> cb = im->submit_forward(
          pos0, m, pos0, true, is_tree, out_logits != nullptr, true, nullptr,
          /*tap_tok_off=*/im->tap_enabled ? 0 : -1);
      EngineImpl::wait_cb(cb, true);
      if (im->tap_enabled) im->tap_captured_tokens = m;
      im->last_verify_ms = (now_sec() - t0) * 1e3;
      im->kv_len += m;
      im->kv_high_water = std::max(im->kv_high_water, im->kv_len);

      if (out_argmax) {
        memcpy(out_argmax, im->vout_buf.contents, size_t(m) * sizeof(int32_t));
      }
      if (out_logits) {
        memcpy(out_logits, im->logits_buf.contents,
               size_t(m) * size_t(im->cfg.vocab_size) * sizeof(float));
      }
      return 0;
    } catch (const std::exception& x) {
      write_err(x, err, err_len);
      return -1;
    }
  }
}

void sg_engine_get_stats(const sg_engine* e, sg_engine_stats* out_stats) {
  if (!e || !e->impl || !out_stats) return;
  const auto* im = e->impl;
  memset(out_stats, 0, sizeof(*out_stats));
  out_stats->weight_bytes_active_decode = im->active_decode_bytes;
  out_stats->weight_bytes_total_vram = im->total_vram_bytes;
  out_stats->kv_cache_bytes = im->kv_bytes;
  out_stats->kv_len = im->kv_len;
  out_stats->active_adapter_slot = im->active_slot;
  out_stats->supports_metal4_nax = im->supports_nax ? 1 : 0;
  out_stats->last_prefill_ms = im->last_prefill_ms;
  out_stats->last_decode_ms = im->last_decode_ms;
  out_stats->last_gpu_decode_ms = im->last_gpu_decode_ms;
  out_stats->last_verify_ms = im->last_verify_ms;
  snprintf(out_stats->device_name, sizeof(out_stats->device_name), "%s",
           im->dev ? im->dev.name.UTF8String : "unknown");
}

int sg_layer_set_moe_weights(sg_engine* e, int32_t layer_idx,
                             const sg_moe_layer_weights* moe,
                             char* err, size_t err_len) {
  @autoreleasepool {
    try {
      if (!e || !e->impl) die("sg_layer_set_moe_weights: invalid engine handle");
      e->impl->set_moe_weights(layer_idx, moe);
      return 0;
    } catch (const std::exception& x) {
      write_err(x, err, err_len);
      return -1;
    }
  }
}

int sg_layer_set_moe_router_f32(sg_engine* e, int32_t layer_idx,
                                const float* router_w_f32,
                                char* err, size_t err_len) {
  @autoreleasepool {
    try {
      if (!e || !e->impl) die("sg_layer_set_moe_router_f32: invalid engine handle");
      e->impl->set_moe_router_f32(layer_idx, router_w_f32);
      return 0;
    } catch (const std::exception& x) {
      write_err(x, err, err_len);
      return -1;
    }
  }
}

int sg_engine_get_verify_margins(const sg_engine* e, float* out_margins, int32_t m) {
  if (!e || !e->impl || !out_margins || m <= 0 || m > VMAX) return -1;
  const auto* im = e->impl;
  if (!im->vmargin_buf) return -1;
  memcpy(out_margins, im->vmargin_buf.contents, size_t(m) * sizeof(float));
  return 0;
}

int sg_engine_set_hidden_taps(sg_engine* e,
                              const int32_t* layer_indices, int32_t n_layers,
                              int32_t include_final_norm, int32_t max_tokens,
                              char* err, size_t err_len) {
  @autoreleasepool {
    try {
      if (!e || !e->impl) die("sg_engine_set_hidden_taps: invalid engine handle");
      e->impl->set_hidden_taps(layer_indices, n_layers, include_final_norm, max_tokens);
      return 0;
    } catch (const std::exception& x) {
      write_err(x, err, err_len);
      return -1;
    }
  }
}

int sg_engine_read_hidden_taps(const sg_engine* e,
                               uint16_t* out_f16,
                               int32_t* out_n_tokens,
                               int32_t* out_n_taps,
                               char* err, size_t err_len) {
  @autoreleasepool {
    try {
      if (!e || !e->impl) die("sg_engine_read_hidden_taps: invalid engine handle");
      const auto* im = e->impl;
      if (out_n_tokens) *out_n_tokens = im->tap_captured_tokens;
      if (out_n_taps) *out_n_taps = im->tap_n_taps;
      if (out_f16 && im->tap_enabled && im->tap_buf && im->tap_captured_tokens > 0 && im->tap_n_taps > 0) {
        const size_t bytes = size_t(im->tap_captured_tokens) * size_t(im->tap_n_taps) *
                             size_t(im->cfg.hidden_size) * sizeof(uint16_t);
        memcpy(out_f16, im->tap_buf.contents, bytes);
      }
      return 0;
    } catch (const std::exception& x) {
      write_err(x, err, err_len);
      return -1;
    }
  }
}

int sg_engine_lookup_embed(sg_engine* e,
                           const int32_t* tokens, int32_t n_tokens,
                           int32_t apply_embed_scale,
                           uint16_t* out_f16,
                           char* err, size_t err_len) {
  @autoreleasepool {
    try {
      if (!e || !e->impl || !tokens || !out_f16 || n_tokens <= 0)
        die("sg_engine_lookup_embed: invalid args");
      auto* im = e->impl;
      if (!im->weights_loaded) die("sg_engine_lookup_embed: weights not loaded");
      const int H = im->cfg.hidden_size;
      const int chunk_cap = std::min(n_tokens, 2048);
      if (chunk_cap > im->emb_q_cap || !im->emb_q_tok) {
        const int cap = std::max(chunk_cap, std::max(im->emb_q_cap, 32));
        im->free_tracked_buf(im->emb_q_tok);
        im->free_tracked_buf(im->emb_q_f32);
        im->free_tracked_buf(im->emb_q_f16);
        im->emb_q_tok = im->alloc_shared(size_t(cap) * sizeof(int32_t));
        im->emb_q_f32 = im->alloc_private(size_t(cap) * size_t(H) * sizeof(float));
        im->emb_q_f16 = im->alloc_shared(size_t(cap) * size_t(H) * sizeof(uint16_t));
        im->emb_q_cap = cap;
      }
      const bool do_scale = (apply_embed_scale != 0) && (std::fabs(im->extras.embed_scale - 1.0f) > 1e-7f);
      int done = 0;
      while (done < n_tokens) {
        const int ch = std::min(im->emb_q_cap, n_tokens - done);
        memcpy(im->emb_q_tok.contents, tokens + done, size_t(ch) * sizeof(int32_t));
        id<MTLCommandBuffer> cb = [im->queue commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        Dims de = im->make_dims(0, 0, ch, 0);
        de.out_off = 0u;
        if (im->cfg.head_mode == SG_HEAD_Q8_ARGMAX && !im->embed_f16) {
          [ce setComputePipelineState:im->pso["embed_q8_affine"]];
          [ce setBuffer:im->emb_q_tok offset:0 atIndex:0];
          [ce setBuffer:im->wt_buf offset:im->head_w.wt_off atIndex:1];
          [ce setBuffer:im->emb_q_f32 offset:0 atIndex:2];
          [ce setBytes:&de length:sizeof(de) atIndex:3];
        } else if (im->cfg.head_mode == SG_HEAD_SCREEN_Q8 && im->sq8_ready && !im->embed_f16) {
          [ce setComputePipelineState:im->pso["embed_q8_bp4"]];
          [ce setBuffer:im->emb_q_tok offset:0 atIndex:0];
          [ce setBuffer:im->wt_buf offset:im->head_w.wt_off atIndex:1];
          [ce setBuffer:im->sq8_qlo_buf offset:0 atIndex:2];
          [ce setBuffer:im->emb_q_f32 offset:0 atIndex:3];
          [ce setBytes:&de length:sizeof(de) atIndex:4];
        } else if (im->cfg.use_q4_embed) {
          [ce setComputePipelineState:im->pso["embed_" + im->qtag()]];
          [ce setBuffer:im->emb_q_tok offset:0 atIndex:0];
          [ce setBuffer:im->wt_buf offset:im->head_w.wt_off atIndex:1];
          [ce setBuffer:im->emb_q_f32 offset:0 atIndex:2];
          [ce setBytes:&de length:sizeof(de) atIndex:3];
        } else {
          [ce setComputePipelineState:im->pso["embed_f16"]];
          [ce setBuffer:im->emb_q_tok offset:0 atIndex:0];
          [ce setBuffer:im->embed_f16 offset:0 atIndex:1];
          [ce setBuffer:im->emb_q_f32 offset:0 atIndex:2];
          [ce setBytes:&de length:sizeof(de) atIndex:3];
        }
        [ce dispatchThreads:MTLSizeMake(size_t(H), size_t(ch), 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        const uint32_t n4 = uint32_t((size_t(ch) * size_t(H)) >> 2u);
        if (do_scale) {
          const float sc = im->extras.embed_scale;
          [ce setComputePipelineState:im->pso["scale_residual_f32"]];
          [ce setBuffer:im->emb_q_f32 offset:0 atIndex:0];
          [ce setBytes:&sc length:sizeof(sc) atIndex:1];
          [ce setBytes:&n4 length:sizeof(n4) atIndex:2];
          [ce dispatchThreads:MTLSizeMake(n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [ce setComputePipelineState:im->pso["cast_f32_to_f16"]];
        [ce setBuffer:im->emb_q_f32 offset:0 atIndex:0];
        [ce setBuffer:im->emb_q_f16 offset:0 atIndex:1];
        [ce setBytes:&n4 length:sizeof(n4) atIndex:2];
        [ce dispatchThreads:MTLSizeMake(n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [ce endEncoding];
        [cb commit];
        EngineImpl::wait_cb(cb, ch <= 32);
        memcpy(out_f16 + size_t(done) * size_t(H), im->emb_q_f16.contents,
               size_t(ch) * size_t(H) * sizeof(uint16_t));
        done += ch;
      }
      return 0;
    } catch (const std::exception& x) {
      write_err(x, err, err_len);
      return -1;
    }
  }
}

int sg_moe_router_test(sg_engine* e, int32_t layer_idx,
                       const uint16_t* x_f16, int32_t m,
                       uint32_t* out_ids, float* out_weights,
                       double* out_gpu_ms,
                       char* err, size_t err_len) {
  @autoreleasepool {
    try {
      if (!e || !e->impl || !x_f16 || !out_ids || !out_weights || m <= 0)
        die("sg_moe_router_test: invalid args");
      auto* im = e->impl;
      if (layer_idx < 0 || layer_idx >= im->cfg.num_layers)
        die("sg_moe_router_test: invalid layer_idx");
      const auto& moe = im->layers[size_t(layer_idx)].moe;
      if (!moe.present) die("sg_moe_router_test: layer has no MoE weights");
      if (m > std::max<int>(im->cfg.max_batch_tokens, 64))
        die("sg_moe_router_test: m exceeds max_batch_tokens");
      im->ensure_batch_scratch(m);

      const int H = im->cfg.hidden_size;
      const int K = moe.top_k;
      im->upload_to_private(im->x_buf, x_f16, size_t(m) * size_t(H) * sizeof(uint16_t));

      id<MTLCommandBuffer> cb = [im->queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      im->encode_moe_router(enc, moe, im->x_buf, 0, im->moe_ids_buf, 0, im->moe_wts_buf, 0, m);
      [enc endEncoding];
      [cb commit];
      EngineImpl::wait_cb(cb, true);

      if (out_gpu_ms) *out_gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
      memcpy(out_ids, im->moe_ids_buf.contents, size_t(m) * size_t(K) * sizeof(uint32_t));
      memcpy(out_weights, im->moe_wts_buf.contents, size_t(m) * size_t(K) * sizeof(float));
      return 0;
    } catch (const std::exception& x) {
      write_err(x, err, err_len);
      return -1;
    }
  }
}

int sg_moe_layer_forward_test(sg_engine* e, int32_t layer_idx,
                              const uint16_t* x_f16,
                              const float* residual_f32,
                              int32_t m, int32_t iters,
                              float* out_f32,
                              uint32_t* out_ids,
                              float* out_weights,
                              double* out_wall_ms,
                              double* out_gpu_ms,
                              char* err, size_t err_len) {
  @autoreleasepool {
    try {
      if (!e || !e->impl || !x_f16 || !out_f32 || m <= 0 || iters <= 0)
        die("sg_moe_layer_forward_test: invalid args");
      auto* im = e->impl;
      if (layer_idx < 0 || layer_idx >= im->cfg.num_layers)
        die("sg_moe_layer_forward_test: invalid layer_idx");
      const auto& moe = im->layers[size_t(layer_idx)].moe;
      if (!moe.present) die("sg_moe_layer_forward_test: layer has no MoE weights");
      if (m > std::max<int>(im->cfg.max_batch_tokens, 64))
        die("sg_moe_layer_forward_test: m exceeds max_batch_tokens");
      im->ensure_batch_scratch(m);

      const int H = im->cfg.hidden_size;
      const int K = moe.top_k;
      const size_t x_bytes = size_t(m) * size_t(H) * sizeof(uint16_t);
      const size_t h_bytes = size_t(m) * size_t(H) * sizeof(float);
      im->upload_to_private(im->x_buf, x_f16, x_bytes);

      const bool has_res = (residual_f32 != nullptr);
      if (has_res) {
        im->upload_to_private(im->h_buf, residual_f32, h_bytes);
      }

      double total_gpu_s = 0.0;
      const double t0 = now_sec();
      for (int it = 0; it < iters; ++it) {
        id<MTLCommandBuffer> cb = [im->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        im->encode_moe_mlp(enc, moe, im->x_buf, 0, im->h_buf, 0, m, /*overwrite=*/!has_res);
        [enc endEncoding];
        [cb commit];
        EngineImpl::wait_cb(cb, true);
        total_gpu_s += (cb.GPUEndTime - cb.GPUStartTime);
      }
      const double t1 = now_sec();

      // If iters > 1 with residual, run one clean final pass with fresh residual for exact out_f32
      if (has_res && iters > 1) {
        im->upload_to_private(im->h_buf, residual_f32, h_bytes);
        id<MTLCommandBuffer> cb = [im->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        im->encode_moe_mlp(enc, moe, im->x_buf, 0, im->h_buf, 0, m, /*overwrite=*/false);
        [enc endEncoding];
        [cb commit];
        EngineImpl::wait_cb(cb, true);
      }

      im->download_from_private(out_f32, im->h_buf, h_bytes);
      if (out_ids) {
        memcpy(out_ids, im->moe_ids_buf.contents, size_t(m) * size_t(K) * sizeof(uint32_t));
      }
      if (out_weights) {
        memcpy(out_weights, im->moe_wts_buf.contents, size_t(m) * size_t(K) * sizeof(float));
      }
      if (out_wall_ms) *out_wall_ms = ((t1 - t0) * 1e3) / double(iters);
      if (out_gpu_ms) *out_gpu_ms = (total_gpu_s * 1e3) / double(iters);
      return 0;
    } catch (const std::exception& x) {
      write_err(x, err, err_len);
      return -1;
    }
  }
}

int sg_attn_prefill_test(sg_engine* e,
                         const uint16_t* q_f16,
                         const uint16_t* k_f16,
                         const uint16_t* v_f16,
                         int32_t m,
                         int32_t pos0,
                         int32_t window_size,
                         int32_t iters,
                         uint16_t* out_f16,
                         double* out_wall_ms,
                         double* out_gpu_ms,
                         char* err, size_t err_len) {
  @autoreleasepool {
    try {
      if (!e || !e->impl || !q_f16 || !k_f16 || !v_f16 || !out_f16 || m <= 0 || pos0 < 0 || iters <= 0)
        die("sg_attn_prefill_test: invalid args");
      auto* im = e->impl;
      const int Hq = im->cfg.num_heads;
      const int Hkv = im->cfg.num_kv_heads;
      const int D = im->cfg.head_dim;
      const int L_total = pos0 + m;
      if (m > std::max<int>(im->cfg.max_batch_tokens, 64))
        die("sg_attn_prefill_test: m exceeds max_batch_tokens");
      if (L_total > im->cfg.max_seq_len) die("sg_attn_prefill_test: pos0 + m exceeds max_seq_len");
      im->ensure_batch_scratch(m);
      im->ensure_kv_capacity(L_total);

      // Transpose Q from [m, Hq, D] into Q_buf [Hq, M_pad, D] via staging upload
      const size_t M_pad = align_up(size_t(m), 64);
      {
        std::vector<uint16_t> q_tmp(size_t(Hq) * M_pad * size_t(D), 0);
        for (int qi = 0; qi < m; ++qi) {
          for (int h = 0; h < Hq; ++h) {
            memcpy(q_tmp.data() + (size_t(h) * M_pad + size_t(qi)) * size_t(D),
                   q_f16 + (size_t(qi) * size_t(Hq) + size_t(h)) * size_t(D),
                   size_t(D) * sizeof(uint16_t));
          }
        }
        im->upload_to_private(im->Q_buf, q_tmp.data(), q_tmp.size() * sizeof(uint16_t));
      }

      // Upload K, V [Hkv, L_total, D] into private layer 0 kvK, kvV [Hkv, Lmax, D] (zero-padded tail)
      {
        const size_t kv_half = size_t(Hkv) * size_t(L_total) * size_t(D) * sizeof(uint16_t);
        id<MTLBuffer> stg = [im->dev newBufferWithLength:2 * kv_half options:MTLResourceStorageModeShared];
        if (!stg) die("sg_attn_prefill_test: staging alloc failed");
        memcpy(stg.contents, k_f16, kv_half);
        memcpy((char*)stg.contents + kv_half, v_f16, kv_half);
        id<MTLCommandBuffer> ucb = [im->queue commandBuffer];
        id<MTLComputeCommandEncoder> uce = [ucb computeCommandEncoder];
        im->encode_kv_copy_rows(uce, stg, 0, stg, kv_half, im->kvK, 0, im->kvV, 0,
                                Hkv, L_total, L_total, im->Lmax, true);
        [uce endEncoding];
        [ucb commit];
        EngineImpl::wait_cb(ucb, false);
      }

      Dims da = im->make_dims(0, 0, m, pos0);
      da.window_size = uint32_t(std::max(0, window_size));
      const int gqa = Hq / Hkv;
      const int g_heads = std::min(gqa, 4);
      const int bq_tg = (4 / g_heads) * 16;
      MTLSize grid = MTLSizeMake((m + bq_tg - 1) / bq_tg, Hq / g_heads, 1);
      MTLSize tpg = MTLSizeMake(128, 1, 1);

      double total_gpu_s = 0.0;
      const double t0 = now_sec();
      for (int it = 0; it < iters; ++it) {
        id<MTLCommandBuffer> cb = [im->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:im->pso["attn_prefill"]];
        [enc setBuffer:im->Q_buf offset:0 atIndex:0];
        [enc setBuffer:im->kvK offset:0 atIndex:1];
        [enc setBuffer:im->kvV offset:0 atIndex:2];
        [enc setBuffer:im->att_buf offset:0 atIndex:3];
        [enc setBytes:&da length:sizeof(da) atIndex:4];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tpg];
        [enc endEncoding];
        [cb commit];
        EngineImpl::wait_cb(cb, true);
        total_gpu_s += (cb.GPUEndTime - cb.GPUStartTime);
      }
      const double t1 = now_sec();

      im->download_from_private(out_f16, im->att_buf, size_t(m) * size_t(Hq) * size_t(D) * sizeof(uint16_t));
      if (out_wall_ms) *out_wall_ms = ((t1 - t0) * 1e3) / double(iters);
      if (out_gpu_ms) *out_gpu_ms = (total_gpu_s * 1e3) / double(iters);
      return 0;
    } catch (const std::exception& x) {
      write_err(x, err, err_len);
      return -1;
    }
  }
}

int sg_attn_dec_test(sg_engine* e,
                     const uint16_t* q_f16,
                     const uint16_t* k_f16,
                     const uint16_t* v_f16,
                     int32_t seq_len,
                     int32_t window_size,
                     int32_t iters,
                     uint16_t* out_f16,
                     double* out_wall_ms,
                     double* out_gpu_ms,
                     char* err, size_t err_len) {
  @autoreleasepool {
    try {
      if (!e || !e->impl || !q_f16 || !k_f16 || !v_f16 || !out_f16 || seq_len <= 0 || iters <= 0)
        die("sg_attn_dec_test: invalid args");
      auto* im = e->impl;
      const int Hq = im->cfg.num_heads;
      const int Hkv = im->cfg.num_kv_heads;
      const int D = im->cfg.head_dim;
      const int gqa = Hq / Hkv;
      if (seq_len > im->cfg.max_seq_len) die("sg_attn_dec_test: seq_len exceeds max_seq_len");
      im->ensure_kv_capacity(seq_len);

      im->upload_to_private(im->Q_buf, q_f16, size_t(Hq) * size_t(D) * sizeof(uint16_t));
      const int pos0 = seq_len - 1;
      const int win = std::max(0, window_size);

      if (im->cfg.kv_mode == SG_KV_FP16) {
        {
          const size_t kv_half = size_t(Hkv) * size_t(seq_len) * size_t(D) * sizeof(uint16_t);
          id<MTLBuffer> stg = [im->dev newBufferWithLength:2 * kv_half options:MTLResourceStorageModeShared];
          if (!stg) die("sg_attn_dec_test: staging alloc failed");
          memcpy(stg.contents, k_f16, kv_half);
          memcpy((char*)stg.contents + kv_half, v_f16, kv_half);
          id<MTLCommandBuffer> ucb = [im->queue commandBuffer];
          id<MTLComputeCommandEncoder> uce = [ucb computeCommandEncoder];
          im->encode_kv_copy_rows(uce, stg, 0, stg, kv_half, im->kvK, 0, im->kvV, 0,
                                  Hkv, seq_len, seq_len, im->Lmax, false);
          [uce endEncoding];
          [ucb commit];
          EngineImpl::wait_cb(ucb, false);
        }
        const int eff_lk = (win > 0 && seq_len > win) ? win : seq_len;
        Dims da = im->make_dims(0, 0, 1, pos0);
        da.window_size = uint32_t(win);
        da.nsplit = (gqa <= 4)
                        ? uint32_t(std::clamp((eff_lk + 63) / 64, 1, DEC_SPLIT))
                        : uint32_t(std::clamp((eff_lk + 127) / 128, 1, DEC_SPLIT));
        const uint32_t dec_gx = (gqa <= 4) ? ((da.nsplit + 3u) / 4u) : da.nsplit;
        const uint32_t dec_tpg = (gqa <= 4) ? (std::min<uint32_t>(da.nsplit, 4u) * 32u) : 128u;
        const std::string merge_name = (gqa <= 4) ? "attn_merge_h4" : "attn_merge";

        double total_gpu_s = 0.0;
        const double t0 = now_sec();
        for (int it = 0; it < iters; ++it) {
          id<MTLCommandBuffer> cb = [im->queue commandBuffer];
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          [enc setComputePipelineState:im->pso["attn_dec_g" + std::to_string(gqa)]];
          [enc setBuffer:im->Q_buf offset:0 atIndex:0];
          [enc setBuffer:im->kvK offset:0 atIndex:1];
          [enc setBuffer:im->kvV offset:0 atIndex:2];
          [enc setBuffer:im->Op_buf offset:0 atIndex:3];
          [enc setBuffer:im->ML_buf offset:0 atIndex:4];
          [enc setBuffer:im->att_buf offset:0 atIndex:5];
          [enc setBytes:&da length:sizeof(da) atIndex:6];
          if (gqa >= 8) {
            [enc setBuffer:im->pf_sink offset:0 atIndex:29];
            [enc setBuffer:im->pf_sink offset:0 atIndex:28];
          }
          [enc dispatchThreadgroups:MTLSizeMake(dec_gx, Hkv, 1)
              threadsPerThreadgroup:MTLSizeMake(dec_tpg, 1, 1)];
          if (da.nsplit > 1u) {
            [enc setComputePipelineState:im->pso[merge_name]];
            [enc setBuffer:im->Op_buf offset:0 atIndex:0];
            [enc setBuffer:im->ML_buf offset:0 atIndex:1];
            [enc setBuffer:im->att_buf offset:0 atIndex:2];
            [enc setBytes:&da length:sizeof(da) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(Hq, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
          }
          [enc endEncoding];
          [cb commit];
          EngineImpl::wait_cb(cb, true);
          total_gpu_s += (cb.GPUEndTime - cb.GPUStartTime);
        }
        const double t1 = now_sec();
        im->download_from_private(out_f16, im->att_buf, size_t(Hq) * size_t(D) * sizeof(uint16_t));
        if (out_wall_ms) *out_wall_ms = ((t1 - t0) * 1e3) / double(iters);
        if (out_gpu_ms) *out_gpu_ms = (total_gpu_s * 1e3) / double(iters);
        return 0;
      }

      // KIVI Q4 mode: populate layer 0 sinks, quantize canonical blocks on GPU, copy FP16 residual
      const int n_sinks_cur = std::min(seq_len, im->kivi_n_sinks);
      const int n_blocks = im->kivi_canonical_blocks(seq_len);
      const int bulk_end = im->kivi_n_sinks + n_blocks * KIVI_GK;
      const int res_len = std::max(0, seq_len - bulk_end);

      // Copy sinks
      uint16_t* sk_dst = (uint16_t*)im->kivi_sink_k.contents;
      uint16_t* sv_dst = (uint16_t*)im->kivi_sink_v.contents;
      for (int hk = 0; hk < Hkv; ++hk) {
        if (n_sinks_cur > 0) {
          memcpy(sk_dst + size_t(hk) * size_t(im->kivi_S_cap) * size_t(D),
                 k_f16 + size_t(hk) * size_t(seq_len) * size_t(D),
                 size_t(n_sinks_cur) * size_t(D) * sizeof(uint16_t));
          memcpy(sv_dst + size_t(hk) * size_t(im->kivi_S_cap) * size_t(D),
                 v_f16 + size_t(hk) * size_t(seq_len) * size_t(D),
                 size_t(n_sinks_cur) * size_t(D) * sizeof(uint16_t));
        }
      }

      // Quantize blocks in strips fitting in chunk scratch
      if (n_blocks > 0) {
        const int strip_blks = std::max(1, std::min(n_blocks, 32));
        const size_t strip_toks = size_t(strip_blks) * KIVI_GK;
        im->ensure_kivi_chunk_bufs(strip_toks);
        for (int b0 = 0; b0 < n_blocks; b0 += strip_blks) {
          const int bc = std::min(strip_blks, n_blocks - b0);
          const int p_start = im->kivi_n_sinks + b0 * KIVI_GK;
          const size_t copy_t = size_t(bc) * KIVI_GK;
          uint16_t* ck = (uint16_t*)im->kivi_chunk_k.contents;
          uint16_t* cv = (uint16_t*)im->kivi_chunk_v.contents;
          for (int hk = 0; hk < Hkv; ++hk) {
            memcpy(ck + size_t(hk) * strip_toks * size_t(D),
                   k_f16 + (size_t(hk) * size_t(seq_len) + size_t(p_start)) * size_t(D),
                   copy_t * size_t(D) * sizeof(uint16_t));
            memcpy(cv + size_t(hk) * strip_toks * size_t(D),
                   v_f16 + (size_t(hk) * size_t(seq_len) + size_t(p_start)) * size_t(D),
                   copy_t * size_t(D) * sizeof(uint16_t));
          }
          id<MTLCommandBuffer> cb = [im->queue commandBuffer];
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          im->encode_kivi_flush_blocks(enc, 0, b0, bc, p_start, int(strip_toks),
                                       im->kivi_chunk_k, im->kivi_chunk_v);
          [enc endEncoding];
          [cb commit];
          EngineImpl::wait_cb(cb, false);
        }
      }

      // Copy FP16 residual tokens
      uint16_t* rk_dst = (uint16_t*)im->kivi_res_k.contents;
      uint16_t* rv_dst = (uint16_t*)im->kivi_res_v.contents;
      for (int hk = 0; hk < Hkv; ++hk) {
        for (int r = 0; r < res_len; ++r) {
          const int pos = bulk_end + r;
          const size_t rslot = size_t((pos - im->kivi_n_sinks) % im->kivi_R_cap);
          memcpy(rk_dst + (size_t(hk) * size_t(im->kivi_R_cap) + rslot) * size_t(D),
                 k_f16 + (size_t(hk) * size_t(seq_len) + size_t(pos)) * size_t(D),
                 size_t(D) * sizeof(uint16_t));
          memcpy(rv_dst + (size_t(hk) * size_t(im->kivi_R_cap) + rslot) * size_t(D),
                 v_f16 + (size_t(hk) * size_t(seq_len) + size_t(pos)) * size_t(D),
                 size_t(D) * sizeof(uint16_t));
        }
      }

      double total_gpu_s = 0.0;
      const double t0 = now_sec();
      for (int it = 0; it < iters; ++it) {
        id<MTLCommandBuffer> cb = [im->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        im->encode_kivi_dec_attn(enc, 0, pos0, n_blocks, res_len, n_sinks_cur, win);
        [enc endEncoding];
        [cb commit];
        EngineImpl::wait_cb(cb, true);
        total_gpu_s += (cb.GPUEndTime - cb.GPUStartTime);
      }
      const double t1 = now_sec();

      im->download_from_private(out_f16, im->att_buf, size_t(Hq) * size_t(D) * sizeof(uint16_t));
      if (out_wall_ms) *out_wall_ms = ((t1 - t0) * 1e3) / double(iters);
      if (out_gpu_ms) *out_gpu_ms = (total_gpu_s * 1e3) / double(iters);
      return 0;
    } catch (const std::exception& x) {
      write_err(x, err, err_len);
      return -1;
    }
  }
}

int sg_layer_set_deltanet_weights(sg_engine* e, int32_t layer_idx,
                                  const sg_deltanet_layer_weights* dn,
                                  char* err, size_t err_len) {
  @autoreleasepool {
    try {
      if (!e || !e->impl) die("sg_layer_set_deltanet_weights: invalid engine handle");
      e->impl->set_deltanet_weights(layer_idx, dn);
      return 0;
    } catch (const std::exception& x) {
      write_err(x, err, err_len);
      return -1;
    }
  }
}

void sg_deltanet_reset_state(sg_engine* e, int32_t layer_idx) {
  if (!e || !e->impl) return;
  e->impl->reset_deltanet_state(layer_idx);
}

int sg_deltanet_step_test(sg_engine* e, int32_t layer_idx,
                          const uint16_t* x_f16,
                          const float* residual_f32,
                          int32_t m, int32_t iters,
                          int32_t reset_state,
                          float* out_f32,
                          double* out_wall_ms,
                          double* out_gpu_ms,
                          char* err, size_t err_len) {
  @autoreleasepool {
    try {
      if (!e || !e->impl || !x_f16 || !out_f32 || m <= 0 || iters <= 0)
        die("sg_deltanet_step_test: invalid args");
      auto* im = e->impl;
      if (layer_idx < 0 || layer_idx >= im->cfg.num_layers)
        die("sg_deltanet_step_test: invalid layer_idx");
      const auto& dn = im->layers[size_t(layer_idx)].deltanet;
      if (!dn.present) die("sg_deltanet_step_test: layer has no DeltaNet weights");
      if (m > std::max<int>(im->cfg.max_batch_tokens, 64))
        die("sg_deltanet_step_test: m exceeds max_batch_tokens");
      im->ensure_batch_scratch(m);

      const int H = im->cfg.hidden_size;
      const size_t x_bytes = size_t(m) * size_t(H) * sizeof(uint16_t);
      const size_t h_bytes = size_t(m) * size_t(H) * sizeof(float);
      im->upload_to_private(im->x_buf, x_f16, x_bytes);
      const bool has_res = (residual_f32 != nullptr);
      if (has_res) im->upload_to_private(im->h_buf, residual_f32, h_bytes);
      if (reset_state) im->reset_deltanet_state(layer_idx);

      double total_gpu_s = 0.0;
      const double t0 = now_sec();
      for (int it = 0; it < iters; ++it) {
        if (it > 0 && reset_state) im->reset_deltanet_state(layer_idx);
        if (has_res && it > 0) im->upload_to_private(im->h_buf, residual_f32, h_bytes);
        id<MTLCommandBuffer> cb = [im->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        im->encode_deltanet_layer(enc, dn, im->x_buf, im->h_buf, m, /*overwrite_out=*/!has_res);
        [enc endEncoding];
        [cb commit];
        EngineImpl::wait_cb(cb, true);
        total_gpu_s += (cb.GPUEndTime - cb.GPUStartTime);
      }
      const double t1 = now_sec();

      im->download_from_private(out_f32, im->h_buf, h_bytes);
      if (out_wall_ms) *out_wall_ms = ((t1 - t0) * 1e3) / double(iters);
      if (out_gpu_ms) *out_gpu_ms = (total_gpu_s * 1e3) / double(iters);
      return 0;
    } catch (const std::exception& x) {
      write_err(x, err, err_len);
      return -1;
    }
  }
}

int sg_deltanet_recurrence_test(sg_engine* e, int32_t layer_idx,
                                const float* qkv_f32,
                                const float* z_f32,
                                const float* a_f32,
                                const float* b_f32,
                                int32_t m, int32_t iters,
                                int32_t reset_state,
                                float* out_f32,
                                double* out_wall_ms,
                                double* out_gpu_ms,
                                char* err, size_t err_len) {
  @autoreleasepool {
    try {
      if (!e || !e->impl || !qkv_f32 || !z_f32 || !a_f32 || !b_f32 || !out_f32 || m <= 0 || iters <= 0)
        die("sg_deltanet_recurrence_test: invalid args");
      auto* im = e->impl;
      if (layer_idx < 0 || layer_idx >= im->cfg.num_layers)
        die("sg_deltanet_recurrence_test: invalid layer_idx");
      const auto& dn = im->layers[size_t(layer_idx)].deltanet;
      if (!dn.present) die("sg_deltanet_recurrence_test: layer has no DeltaNet weights");
      if (m > std::max<int>(im->cfg.max_batch_tokens, 64))
        die("sg_deltanet_recurrence_test: m exceeds max_batch_tokens");
      im->ensure_batch_scratch(m);

      const int val_dim = dn.Hv * dn.Dv;
      memcpy(im->dn_qkv_buf.contents, qkv_f32, size_t(m) * size_t(dn.conv_dim) * sizeof(float));
      memcpy(im->dn_z_buf.contents, z_f32, size_t(m) * size_t(val_dim) * sizeof(float));
      float* ab_dst = (float*)im->dn_ab_buf.contents;
      for (int t = 0; t < m; ++t) {
        memcpy(ab_dst + size_t(t) * size_t(2 * dn.Hv), a_f32 + size_t(t) * size_t(dn.Hv),
               size_t(dn.Hv) * sizeof(float));
        memcpy(ab_dst + size_t(t) * size_t(2 * dn.Hv) + size_t(dn.Hv),
               b_f32 + size_t(t) * size_t(dn.Hv), size_t(dn.Hv) * sizeof(float));
      }
      if (reset_state) im->reset_deltanet_state(layer_idx);

      DeltaNetDims dd = im->make_deltanet_dims(dn, m, /*qkv_f32=*/true, /*out_f32=*/true, /*ab_precomp=*/0u);
      DeltaNetSnapPlan empty_sp = im->make_empty_dn_snap_plan(m);
      double total_gpu_s = 0.0;
      const double t0 = now_sec();
      for (int it = 0; it < iters; ++it) {
        if (it > 0 && reset_state) im->reset_deltanet_state(layer_idx);
        id<MTLCommandBuffer> cb = [im->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        im->encode_deltanet_conv_and_recurrence(enc, dn, dd, empty_sp, -1);

        [enc endEncoding];
        [cb commit];
        EngineImpl::wait_cb(cb, true);
        total_gpu_s += (cb.GPUEndTime - cb.GPUStartTime);
      }
      const double t1 = now_sec();

      memcpy(out_f32, im->dn_out_buf.contents, size_t(m) * size_t(val_dim) * sizeof(float));
      if (out_wall_ms) *out_wall_ms = ((t1 - t0) * 1e3) / double(iters);
      if (out_gpu_ms) *out_gpu_ms = (total_gpu_s * 1e3) / double(iters);
      return 0;
    } catch (const std::exception& x) {
      write_err(x, err, err_len);
      return -1;
    }
  }
}

int sg_layer_set_gemma4_hooks(sg_engine* e, int32_t layer_idx,
                              const sg_gemma4_layer_hooks* hooks,
                              char* err, size_t err_len) {
  @autoreleasepool {
    try {
      if (!e || !e->impl) die("sg_layer_set_gemma4_hooks: invalid engine handle");
      e->impl->set_gemma4_hooks(layer_idx, hooks);
      return 0;
    } catch (const std::exception& x) {
      write_err(x, err, err_len);
      return -1;
    }
  }
}

int sg_layer_set_ple_input(sg_engine* e, int32_t layer_idx,
                           const uint16_t* ple_in_f16, int32_t m,
                           char* err, size_t err_len) {
  @autoreleasepool {
    try {
      if (!e || !e->impl) die("sg_layer_set_ple_input: invalid engine handle");
      e->impl->set_ple_input(layer_idx, ple_in_f16, m);
      return 0;
    } catch (const std::exception& x) {
      write_err(x, err, err_len);
      return -1;
    }
  }
}

int sg_engine_set_model_extras(sg_engine* e, const sg_model_extras* extras,
                               char* err, size_t err_len) {
  @autoreleasepool {
    try {
      if (!e || !e->impl) die("sg_engine_set_model_extras: invalid engine handle");
      e->impl->set_model_extras(extras);
      return 0;
    } catch (const std::exception& x) {
      write_err(x, err, err_len);
      return -1;
    }
  }
}

int sg_layer_set_attn_config(sg_engine* e, int32_t layer_idx,
                             const sg_layer_attn_config* acfg,
                             char* err, size_t err_len) {
  @autoreleasepool {
    try {
      if (!e || !e->impl) die("sg_layer_set_attn_config: invalid engine handle");
      e->impl->set_layer_attn_config(layer_idx, acfg);
      return 0;
    } catch (const std::exception& x) {
      write_err(x, err, err_len);
      return -1;
    }
  }
}

int sg_layer_set_gemma4_norms(sg_engine* e, int32_t layer_idx,
                              const sg_gemma4_layer_norms* gn,
                              char* err, size_t err_len) {
  @autoreleasepool {
    try {
      if (!e || !e->impl) die("sg_layer_set_gemma4_norms: invalid engine handle");
      e->impl->set_gemma4_norms(layer_idx, gn);
      return 0;
    } catch (const std::exception& x) {
      write_err(x, err, err_len);
      return -1;
    }
  }
}
