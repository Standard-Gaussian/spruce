// sg_metal.h — Bare-metal C ABI for libsg_metal.dylib (Apple Silicon Metal 4 / NAX Qwen3 engine).
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct sg_engine sg_engine;

// Weight quantization formats (both 4.5 bits/weight, identical 1152-byte 32x64 tile layout):
//   SG_QUANT_Q4_0      : symmetric group_size=32, w = (q - 8) * s, scales FP16 [N, K/32]
//   SG_QUANT_Q4_AFFINE : MLX-exact affine group_size=64, w = q * s + b, packed FP16 half2(s, b) [N, K/64]
enum sg_quant_mode {
  SG_QUANT_Q4_0 = 0,
  SG_QUANT_Q4_AFFINE = 1,
};

// lm_head execution modes:
//   SG_HEAD_Q4_ARGMAX       : fused Q4 lm_head + GPU argmax (zero logit DRAM write on M=1; matches MLX Q4 exact)
//   SG_HEAD_SCREEN_FP16     : Cauchy-Schwarz INT4-screened exact FP16 lm_head argmax (matches FP16 head bit-exact)
//   SG_HEAD_SCREEN_Q8       : In-place BP-Q4 + ActPCA + sub-block Cauchy-Schwarz screened exact Q8 (gs=64) lm_head
//   SG_HEAD_Q8_ARGMAX       : native tile-major dense Q8 (gs=64) lm_head + exact top-2 GPU argmax
enum sg_head_mode {
  SG_HEAD_Q4_ARGMAX = 0,
  SG_HEAD_SCREEN_FP16 = 1,
  SG_HEAD_SCREEN_Q8 = 2,
  SG_HEAD_Q8_ARGMAX = 3,
};

// Gated MLP activation types:
//   SG_ACT_SWIGLU : SiLU(gate) * up (Qwen3, Llama, Muse)
//   SG_ACT_GEGLU  : tanh-approx GELU(gate) * up (Gemma-4, Cortex-Net)
enum sg_activation_type {
  SG_ACT_SWIGLU = 0,
  SG_ACT_GEGLU = 1,
};

// Zero-copy B8 LoRA adapter slots (matches sg_infer.engine.adapters.hotswap_lora.AdapterSlot)
enum sg_adapter_slot {
  SG_ADAPTER_NONE = 0,
  SG_ADAPTER_THINK_PRM = 1,
  SG_ADAPTER_SLEEP_DELTA = 2,
  SG_ADAPTER_POLICY = 3,
  SG_ADAPTER_MAX_SLOTS = 4,
};

// Projection identifiers for per-layer LoRA hooks
enum sg_proj_id {
  SG_PROJ_Q = 0,
  SG_PROJ_K = 1,
  SG_PROJ_V = 2,
  SG_PROJ_O = 3,
  SG_PROJ_GATE = 4,
  SG_PROJ_UP = 5,
  SG_PROJ_DOWN = 6,
  SG_PROJ_COUNT = 7,
};

// KV cache storage modes:
//   SG_KV_FP16    : standard FP16 KV cache [L_kv][Hkv][Lmax][D] (default, 100% backward compat)
//   SG_KV_KIVI_Q4 : native Metal 4 KIVI Q4 (FP16 BOS sinks + per-channel Q4 K + per-token Q4 V + FP16 residual)
//   SG_KV_Q8      : native per-layer heterogeneous rotating affine Q8 (gs=64) KV cache (-46.9% KV VRAM, B=1..8 safe)
enum sg_kv_mode {
  SG_KV_FP16 = 0,
  SG_KV_KIVI_Q4 = 1,
  SG_KV_Q8 = 2,
};

// Decoder layer sequence-mixing types:
//   SG_LAYER_ATTENTION : standard GQA FlashAttention (with optional sliding window / shared KV / KIVI Q4)
//   SG_LAYER_DELTANET  : Qwen3.5 / Qwen3.8 Gated DeltaNet recurrent layer (Conv1d(k=4) + SRAM delta-rule)
enum sg_layer_type {
  SG_LAYER_ATTENTION = 0,
  SG_LAYER_DELTANET = 1,
};

typedef struct {
  int32_t hidden_size;        // H (e.g. 1024, 2048, 2560)
  int32_t num_layers;         // L (e.g. 28, 36)
  int32_t num_heads;          // Hq (e.g. 16, 32)
  int32_t num_kv_heads;       // Hkv (e.g. 8)
  int32_t head_dim;           // D (128)
  int32_t intermediate_size;  // I (e.g. 3072, 6144, 9728)
  int32_t vocab_size;         // V (e.g. 151936)
  int32_t max_seq_len;        // KV cache capacity (e.g. 4096)
  int32_t max_batch_tokens;   // Max tokens in single prefill chunk (e.g. 512..2048)
  float rms_norm_eps;         // e.g. 1e-6f
  float rope_theta;           // e.g. 1e6f or 5e6f
  int32_t quant_mode;         // sg_quant_mode (0=Q4_0 gs=32, 1=Q4_AFFINE gs=64)
  int32_t head_mode;          // sg_head_mode (0=Q4_ARGMAX, 1=SCREEN_FP16)
  int32_t tie_word_embeddings; // 1 if tied, 0 if separate lm_head
  int32_t use_q4_embed;       // 1 to look up embeddings directly from Q4 table (exact MLX QuantizedEmbedding parity)
  int32_t activation_type;    // sg_activation_type (0=SWIGLU, 1=GEGLU)
  int32_t sliding_window;     // default sliding-window bound (0 = global/full attention)
  int32_t kv_mode;            // sg_kv_mode (0=SG_KV_FP16, 1=SG_KV_KIVI_Q4)
  const int32_t* layer_window_sizes; // optional [num_layers] per-layer window sizes (0 = global); NULL = use sliding_window
  int32_t kivi_n_sinks;       // KIVI FP16 BOS anchors (0 -> default 4)
  int32_t kivi_residual_window; // KIVI FP16 recent residual window (0 -> default 64, multiple of 64)
} sg_model_config;

// Per-layer weight pointers (all Q4 weights are raw row-major uint32 codes [N, K/8], low nibble first;
// scales are FP16 [N, K/32] for Q4_0, or interleaved FP16 half2(scale, bias) [N, K/64] for Q4_AFFINE).
typedef struct {
  const uint16_t* input_norm_f16;   // [H]
  const uint16_t* post_norm_f16;    // [H]
  const uint16_t* q_norm_f16;       // [D]
  const uint16_t* k_norm_f16;       // [D]

  const uint32_t* qkv_q4;           // [(Hq + 2*Hkv)*D, H/8]
  const uint16_t* qkv_sb;           // scales/biases

  const uint32_t* o_q4;             // [H, (Hq*D)/8]
  const uint16_t* o_sb;

  // Interleaved row-by-row: row 2*i = gate[i], row 2*i+1 = up[i] -> [2*I, H]
  const uint32_t* gate_up_q4;       // [2*I, H/8]
  const uint16_t* gate_up_sb;

  const uint32_t* down_q4;          // [H, I/8]
  const uint16_t* down_sb;
} sg_layer_weights;

// Full model weight bundle passed to sg_engine_load_weights().
typedef struct {
  const uint16_t* embed_f16;        // [V, H] FP16 (required if head_mode==SCREEN_FP16 or use_q4_embed==0; optional otherwise)
  const uint32_t* head_q4;          // [V, H/8] Q4 codes for lm_head (and embed if use_q4_embed==1)
  const uint16_t* head_sb;          // [V, H/32] (Q4_0) or [V, 2*(H/64)] (Q4_AFFINE)
  const uint16_t* head_err_f16;     // [V] FP16 Cauchy-Schwarz row bounds (required if head_mode==SCREEN_FP16)
  const uint16_t* final_norm_f16;   // [H] FP16
  const sg_layer_weights* layers;   // array of cfg.num_layers entries
} sg_model_weights;

// Zero-copy B8 LoRA adapter hook descriptor for one (slot, layer, proj).
typedef struct {
  int32_t slot_id;          // 1..3 (sg_adapter_slot)
  int32_t layer_idx;        // 0..L-1
  int32_t proj_id;          // sg_proj_id
  int32_t rank;             // r (e.g. 8, 16, 32)
  float scale;              // alpha / r
  const uint16_t* lora_a;   // [rank, d_in] FP16
  const uint16_t* lora_b;   // [d_out, rank] FP16
} sg_lora_desc;

typedef struct {
  int32_t prompt_tokens;
  int32_t generated_tokens;
  double prefill_ms;
  double decode_ms;
  double gpu_prefill_ms;
  double gpu_decode_ms;
  double cpu_gap_us;        // mean CPU gap per decode step = (decode_ms - gpu_decode_ms) * 1000 / decode_steps
  double itl_p50_ms;
  double itl_p95_ms;
  double itl_p99_ms;
  double effective_gbs;     // active weight bytes per decode token / (decode_ms / decode_steps)
} sg_gen_stats;

typedef struct {
  uint64_t weight_bytes_active_decode; // bytes read per M=1 decode token
  uint64_t weight_bytes_total_vram;    // total allocated Metal buffer bytes
  uint64_t kv_cache_bytes;
  int32_t kv_len;
  int32_t active_adapter_slot;
  int32_t supports_metal4_nax;
  double last_prefill_ms;
  double last_decode_ms;
  double last_gpu_decode_ms;
  double last_verify_ms;
  char device_name[128];
} sg_engine_stats;

// Lifecycle
sg_engine* sg_engine_create(const sg_model_config* cfg, const char* metal_source_path,
                            char* err, size_t err_len);
void sg_engine_destroy(sg_engine* e);

// Weight loading & GPU repacking (unified compact repacked Q4 layout)
int sg_engine_load_weights(sg_engine* e, const sg_model_weights* weights,
                           char* err, size_t err_len);

// Streaming per-layer weight loading (minimal peak RSS: stages only 1 layer at a time).
// layer_has_dense_mlp: optional [num_layers] bitmask flags:
//   bits[1:0]: 0=MoE-only, 1=Q4 dense MLP, 2=Q8 affine gs=64 dense MLP;
//   bit[2] (4): Q8 affine gs=64 attention projections (qkv + o_proj);
//   NULL = all Q4 dense if intermediate_size > 0.
int sg_engine_begin_load(sg_engine* e, const uint8_t* layer_has_dense_mlp,
                         char* err, size_t err_len);
int sg_engine_load_layer(sg_engine* e, int32_t layer_idx,
                         const sg_layer_weights* layer,
                         char* err, size_t err_len);
// Descriptor for In-place Bit-Plane BP-Q4 Screened Exact Q8 (gs=64) lm_head.
// Zero extra weight RAM: head_qhi_u32 + head_q8_sb_f16 (415 MB tile-major) + head_qlo_u8 (369 MB)
// equals the exact 784 MB of dense Q8; optional ActPCA32 subspace adds only 21.86 MB total extra RAM.
typedef struct {
  const uint32_t* head_qhi_u32;       // [V, H/8] uint32 packed top-4-bit codes (q_u8 >> 4)
  const uint16_t* head_q8_sb_f16;     // [V, 2*(H/64)] FP16 interleaved half2(s_q8, b_q8)
  const uint8_t*  head_qlo_u8;        // [V, H/2] uint8 packed low-4-bit nibbles (even=lo, odd=hi)
  const uint16_t* final_norm_f16;     // [H] FP16 final RMSNorm weight

  int32_t         num_blocks;         // B in 1..15 channel sub-blocks
  int32_t         num_err_cols;       // B (act_pca_rank == 0) or B + 1 (act_pca_rank > 0)
  const uint32_t* block_ids_u32;      // [H] uint32 channel -> block id in [0..B-1]
  const uint16_t* err_bounds_f16;     // [V, num_err_cols] FP16 strictly upward-rounded bounds

  int32_t         act_pca_rank;       // 0 = calibration-free fallback, e.g. 32 for ActPCA32
  const float*    act_pca_q_f32;      // optional [H, act_pca_rank] FP32 orthonormal columns
  const uint16_t* act_pca_wq_f16;     // optional [V, act_pca_rank] FP16 exact W @ Q

  float           certify_margin;     // 0.0f = unconditional exact top-2; >0 = R21 margin cert
  float           final_logit_softcap; // 0.0f = raw; 30.0f for Gemma-4
} sg_screened_q8_head_desc;

int sg_engine_load_head(sg_engine* e,
                        const uint16_t* embed_f16,
                        const uint32_t* head_q4,
                        const uint16_t* head_sb,
                        const uint16_t* head_err_f16,
                        const uint16_t* final_norm_f16,
                        char* err, size_t err_len);
// Load native tile-major dense Q8 (gs=64) lm_head + tied embed_tokens (SG_HEAD_Q8_ARGMAX).
int sg_engine_load_head_q8(sg_engine* e,
                           const uint32_t* head_q8_u32,
                           const uint16_t* head_sb_f16,
                           const uint16_t* final_norm_f16,
                           char* err, size_t err_len);
// Load In-place BP-Q4 Screened Exact Q8 (gs=64) lm_head + tied embed_tokens (SG_HEAD_SCREEN_Q8).
int sg_engine_load_screened_q8_head(sg_engine* e,
                                    const sg_screened_q8_head_desc* desc,
                                    char* err, size_t err_len);
int sg_engine_end_load(sg_engine* e, char* err, size_t err_len);

// Zero-copy B8 LoRA slot management
int sg_engine_register_lora(sg_engine* e, const sg_lora_desc* desc, char* err, size_t err_len);
int sg_engine_set_adapter_slot(sg_engine* e, int32_t slot_id);

// KV Cache management (O(1) reset & rollback for speculative decoding + prefix-KV snapshot/restore)
void sg_engine_reset_kv(sg_engine* e);
int sg_engine_rollback_kv(sg_engine* e, int32_t new_len);
// Compact non-contiguous accepted tree KV slots `[base_pos + keep_indices[k]] -> [base_pos + k]`
// (monotonically increasing keep_indices[0..n_keep-1], FP16 KV) and set kv_len = base_pos + n_keep.
int sg_engine_compact_kv(sg_engine* e, int32_t base_pos,
                         const int32_t* keep_indices, int32_t n_keep);
int32_t sg_engine_kv_len(const sg_engine* e);
int32_t sg_engine_kv_cap(const sg_engine* e);
size_t sg_engine_kv_snapshot_bytes(const sg_engine* e, int32_t n_tokens);
int sg_engine_snapshot_kv(const sg_engine* e, int32_t n_tokens, void* out_buf, size_t buf_bytes);
int sg_engine_restore_kv(sg_engine* e, int32_t n_tokens, const void* in_buf, size_t buf_bytes);

// Single-call prefill (appends n_tokens to KV cache starting at current kv_len).
// out_logits (optional, [vocab_size] float32 for last token), out_next_token (optional, greedy argmax).
int sg_engine_prefill(sg_engine* e, const int32_t* tokens, int32_t n_tokens,
                      float* out_logits, int32_t* out_next_token,
                      char* err, size_t err_len);

// Prefill pre-computed FP32 residual embeddings [n_tokens, H] directly into the KV cache
// (skips token embedding lookup and embed_scale; enables native multimodal vision/audio prefill
// while preserving full hidden-tap capture for speculative decoding).
int sg_engine_prefill_embeddings(sg_engine* e, const float* embeds_f32, int32_t n_tokens,
                                 float* out_logits, int32_t* out_next_token,
                                 char* err, size_t err_len);

// Single-token decode step (appends 1 token at current kv_len).
// out_logits (optional, [vocab_size] float32), out_next_token (optional, greedy argmax).
int sg_engine_decode_step(sg_engine* e, int32_t token,
                          float* out_logits, int32_t* out_next_token,
                          char* err, size_t err_len);

// Zero-copy shared-prefix batched decode (B = 1..8) over SG_KV_Q8 or SG_KV_FP16.
// Freezes the current resident KV cache [0..kv_len) in place (0 bytes copied, 0 ms fork) and
// allocates private per-branch tail KV storage for up to `max_branch_tokens` decode steps.
// Rejects SG_KV_KIVI_Q4 when batch_size > 1 (enforces Q8/FP16 KV guardrail for B > 1 reasoning).
int sg_engine_batch_begin(sg_engine* e, int32_t batch_size, int32_t max_branch_tokens,
                          char* err, size_t err_len);

// Lockstep batched decode step for all `batch_size` active branches (ONE Metal command buffer).
// tokens: [batch_size] int32; out_logits: optional [batch_size * vocab_size] float32;
// out_argmax: optional [batch_size] int32.
int sg_engine_decode_batch(sg_engine* e, const int32_t* tokens, int32_t batch_size,
                           float* out_logits, int32_t* out_argmax,
                           char* err, size_t err_len);

// Compact surviving branches in-place (e.g. Turn-5 PRM pruning B=4 -> B=2).
// keep_branches[0..n_keep-1] must be strictly increasing indices in [0, current_batch_size).
int sg_engine_batch_compact(sg_engine* e, const int32_t* keep_branches, int32_t n_keep,
                            char* err, size_t err_len);

// End batched decode, release private branch tail KV storage, and leave shared prefix KV intact.
int sg_engine_batch_end(sg_engine* e);

// Configure engine-level multi-EOS stop token IDs (up to 16 IDs, checked alongside `eos_id`
// inside sg_engine_generate_greedy and sg_engine_decode_greedy_stream whenever ignore_eos == 0).
// Passing ids == NULL or n_ids <= 0 clears engine-level EOS IDs.
int sg_engine_set_eos_ids(sg_engine* e, const int32_t* ids, int32_t n_ids);

// Zero-Python-overhead end-to-end greedy generation (prefill + 2-deep pipelined GPU decode loop inside C++).
// out_tokens receives up to max_new_tokens generated token IDs (including first token from prefill).
// itl_ms_buf (optional, capacity >= max_new_tokens) receives per-token inter-token latency in ms.
int sg_engine_generate_greedy(sg_engine* e,
                              const int32_t* prompt, int32_t n_prompt,
                              int32_t max_new_tokens, int32_t eos_id,
                              int32_t reset_kv, int32_t ignore_eos,
                              int32_t* out_tokens, int32_t* out_n_generated,
                              double* itl_ms_buf,
                              sg_gen_stats* out_stats,
                              char* err, size_t err_len);

// Token streaming callback invoked as each token completes during 2-deep pipelined GPU decode.
// Return 0 to continue decoding, non-zero to stop early cleanly (e.g., stop sequence or spec switch).
typedef int (*sg_token_callback)(int32_t token_id, double itl_ms, void* user_data);

// 2-deep pipelined greedy decode loop starting from `start_token` (written at current kv_len).
// Checks against eos_ids[0..n_eos-1] unless ignore_eos != 0.
// Advances kv_len by *out_n_generated (leaving out_tokens[n-1] as the next pending token).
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
                                   char* err, size_t err_len);

// Speculative verification block (M = 1..32 tokens at current kv_len, causal or tree mask).
// If tree_parent/tree_depth/tree_anc are NULL, uses standard causal chain mask.
// out_argmax (optional, [M] int32), out_logits (optional, [M * vocab_size] float32).
// Advances kv_len by M; caller uses sg_engine_rollback_kv(new_len) on rejection.
int sg_engine_verify_block(sg_engine* e,
                           const int32_t* tokens, int32_t m,
                           const int32_t* tree_parent,
                           const int32_t* tree_depth,
                           const uint32_t* tree_anc,
                           float* out_logits,
                           int32_t* out_argmax,
                           char* err, size_t err_len);

// Read per-row top-2 logit chunk margins [m] float32 from the most recent verify_block
// (0 B extra VRAM; enables exact near-tie re-verification without copying [M, V] logits!).
int sg_engine_get_verify_margins(const sg_engine* e, float* out_margins, int32_t m);

// Configure optional zero-overhead multi-layer hidden-state tap capture (e.g. for DFlash-2!).
// Captures post-layer residual h_buf at up to 8 intermediate layer_indices plus optional final RMSNorm x_buf.
// Passing n_layers <= 0 && include_final_norm == 0 disables taps and frees the tap buffer.
int sg_engine_set_hidden_taps(sg_engine* e,
                              const int32_t* layer_indices, int32_t n_layers,
                              int32_t include_final_norm, int32_t max_tokens,
                              char* err, size_t err_len);

// Copy the contiguous [n_tokens, n_taps * H] FP16 hidden taps captured by the most recent
// prefill / decode_step / verify_block call. Passing out_f16 == NULL queries counts only.
int sg_engine_read_hidden_taps(const sg_engine* e,
                               uint16_t* out_f16,
                               int32_t* out_n_tokens,
                               int32_t* out_n_taps,
                               char* err, size_t err_len);

// Look up [n_tokens, H] FP16 embeddings directly from the engine's resident embedding table
// (Q4 or FP16, optionally multiplied by model embed_scale — zero duplicate embedding table in RAM!).
int sg_engine_lookup_embed(sg_engine* e,
                           const int32_t* tokens, int32_t n_tokens,
                           int32_t apply_embed_scale,
                           uint16_t* out_f16,
                           char* err, size_t err_len);

// Attach exact FP32 [E, H] router weights onto an existing MoE layer (eliminates FP16 top-k
// tie flips between M=1 decode and M=2..32 block verification on Gemma-4 / DFlash-2!).
int sg_layer_set_moe_router_f32(sg_engine* e, int32_t layer_idx,
                                const float* router_w_f32,
                                char* err, size_t err_len);

// Telemetry
void sg_engine_get_stats(const sg_engine* e, sg_engine_stats* out_stats);

// ---------------------------------------------------------------------------
// Native Metal 4 Sparse MoE Extension (Gemma-4-26B-A4B, Qwen4-35B-A3B, Qwen-MoE)
// ---------------------------------------------------------------------------

// Sparse MoE router softmax normalization modes:
//   SG_MOE_SOFTMAX_POST_TOPK : Top-K on raw logits, then FP32 softmax over top-k (Gemma-4)
//   SG_MOE_SOFTMAX_PRE_TOPK  : FP32 softmax over all E logits, then top-k (+ optional renorm) (Qwen-MoE)
enum sg_moe_softmax_mode {
  SG_MOE_SOFTMAX_POST_TOPK = 0,
  SG_MOE_SOFTMAX_PRE_TOPK = 1,
};

// Per-layer Sparse MoE weight descriptor (4-bit affine MLX QuantizedSwitchLinear layout, gs=64 or 128).
// Expert weights follow native MLX 3D row-major layout (zero repacking; zero-copy when page-aligned):
//   w_gate_q4, w_up_q4 : [E, I_moe, H/8] uint32
//   s_gate/b_gate/s_up/b_up : [E, I_moe, H/gs] fp16
//   w_down_q4          : [E, H, I_moe/8] uint32
//   s_down/b_down      : [E, H, I_moe/gs] fp16
typedef struct {
  int32_t num_experts;              // E (1..256)
  int32_t top_k;                    // K (1..16, <= E)
  int32_t moe_intermediate_size;    // I_moe (positive multiple of group_size)
  int32_t group_size;               // 64 or 128 (4-bit affine)
  int32_t activation_type;          // sg_activation_type (0=SWIGLU, 1=GEGLU)
  int32_t softmax_mode;             // sg_moe_softmax_mode (0=POST_TOPK, 1=PRE_TOPK)
  int32_t norm_topk_prob;           // 1 = renormalize top-k probs to sum to 1 (used in PRE_TOPK)
  int32_t zero_copy;                // 1 = wrap page-aligned unified memory pointers via newBufferWithBytesNoCopy
  float router_norm_eps;            // RMSNorm eps for optional pre-RMSNorm router (e.g. 1e-6f)
  int32_t shared_intermediate_size; // 0 = no shared dense MLP inside this descriptor; else multiple of 64

  // Router weights
  const uint16_t* router_w_f16;         // [E, H] FP16 (required)
  const float* router_norm_w_f32;       // optional [H] FP32 pre-RMSNorm weight (e.g. Gemma-4 scale * H^-0.5)
  const float* per_expert_scale_f32;    // optional [E] FP32 post-softmax per-expert scale (Gemma-4)

  // Stacked 3D Q4 affine expert weights
  const uint32_t* w_gate_q4;            // [E, I_moe, H/8]
  const uint16_t* s_gate_f16;           // [E, I_moe, H/gs]
  const uint16_t* b_gate_f16;           // [E, I_moe, H/gs]

  const uint32_t* w_up_q4;              // [E, I_moe, H/8]
  const uint16_t* s_up_f16;             // [E, I_moe, H/gs]
  const uint16_t* b_up_f16;             // [E, I_moe, H/gs]

  const uint32_t* w_down_q4;            // [E, H, I_moe/8]
  const uint16_t* s_down_f16;           // [E, H, I_moe/gs]
  const uint16_t* b_down_f16;           // [E, H, I_moe/gs]

  // Optional parallel shared dense MLP (Q4 affine gs=64 interleaved gate_up [2*I_sh, H] + down [H, I_sh])
  const uint32_t* shared_gate_up_q4;    // optional [2*I_sh, H/8]
  const uint16_t* shared_gate_up_sb;    // optional [2*I_sh, 2*(H/64)] interleaved half2(s, b)
  const uint32_t* shared_down_q4;       // optional [H, I_sh/8]
  const uint16_t* shared_down_sb;       // optional [H, 2*(I_sh/64)] interleaved half2(s, b)
  const uint16_t* shared_gate_w_f16;    // optional [H] FP16 sigmoid gate (Qwen3-Next); NULL = ungated
} sg_moe_layer_weights;

// Attach or replace Sparse MoE weights for transformer layer `layer_idx`.
// Can be called before or after sg_engine_load_weights(), or standalone for single-layer tests.
int sg_layer_set_moe_weights(sg_engine* e, int32_t layer_idx,
                             const sg_moe_layer_weights* moe,
                             char* err, size_t err_len);

// Standalone GPU Top-K router test on layer `layer_idx` for x_f16[m, H].
// Writes out_ids[m, top_k] (uint32) and out_weights[m, top_k] (float32).
int sg_moe_router_test(sg_engine* e, int32_t layer_idx,
                       const uint16_t* x_f16, int32_t m,
                       uint32_t* out_ids, float* out_weights,
                       double* out_gpu_ms,
                       char* err, size_t err_len);

// Standalone single-layer Sparse MoE forward & microbenchmark entrypoint (zero dummy attention/KV).
// Executes router -> gate_up_act -> down_reduce (+ optional parallel shared dense MLP) on x_f16[m, H]
// inside ONE Metal command buffer per iteration. If residual_f32 != NULL, adds to residual_f32[m, H].
// Writes final output to out_f32[m, H] (and optional out_ids[m, top_k], out_weights[m, top_k]).
// When iters > 1, runs `iters` command buffers and returns average per-iteration wall/GPU ms.
int sg_moe_layer_forward_test(sg_engine* e, int32_t layer_idx,
                              const uint16_t* x_f16,
                              const float* residual_f32,
                              int32_t m, int32_t iters,
                              float* out_f32,
                              uint32_t* out_ids,
                              float* out_weights,
                              double* out_wall_ms,
                              double* out_gpu_ms,
                              char* err, size_t err_len);

// Standalone single-layer FlashAttention prefill parity & microbenchmark entrypoint.
// q_f16: [m, Hq, D] FP16; k_f16, v_f16: [Hkv, pos0 + m, D] FP16; out_f16: [m, Hq, D] FP16.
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
                         char* err, size_t err_len);

// Standalone single-layer decode attention parity & microbenchmark (FP16 vs KIVI Q4 at any L).
// Populates layer 0 KV cache with k_f16, v_f16 [Hkv, seq_len, D] (quantizing into KIVI Q4 if
// kv_mode == SG_KV_KIVI_Q4), then runs `iters` single-token decode attention passes for q_f16 [Hq, D].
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
                     char* err, size_t err_len);

// ---------------------------------------------------------------------------
// Native Metal 4 Gated DeltaNet Recurrent Layer Extension (Qwen3.5 / Qwen3.8-27B)
// ---------------------------------------------------------------------------

// Per-layer Gated DeltaNet weight descriptor.
// Q4 projections use the engine's quant_mode (Q4_AFFINE gs=64 or Q4_0 gs=32):
//   qkv_q4/qkv_sb : [conv_dim, H] where conv_dim = 2 * Hk * Dk + Hv * Dv
//   z_q4/z_sb     : [Hv * Dv, H]
//   out_q4/out_sb : [H, Hv * Dv]
//   ab_w_f16      : [2 * Hv, H] FP16 (rows 0..Hv-1 = a_proj, rows Hv..2*Hv-1 = b_proj)
//   a_log_f32     : [Hv] FP32 (decay alpha = exp(-exp(a_log) * softplus(a + dt_bias)))
//   dt_bias_f32   : [Hv] FP32
//   conv_w_f16    : [conv_dim, conv_kernel_size] FP16 (causal depthwise conv1d weights)
//   norm_w_f16    : [Dv] FP16 (output gated RMSNorm weight)
typedef struct {
  int32_t num_k_heads;      // Hk (e.g. 2, 4, 16)
  int32_t num_v_heads;      // Hv (multiple of Hk, e.g. 4, 8, 48)
  int32_t head_k_dim;       // Dk (64 or 128)
  int32_t head_v_dim;       // Dv (64 or 128)
  int32_t conv_kernel_size; // K_conv (default 4, supported 2..8)
  int32_t state_fp16;       // 0 = FP32 recurrent state (exact <1e-4), 1 = FP16 state (32 KiB/head)
  float norm_eps;           // RMSNorm & L2-norm eps (<= 0 -> cfg.rms_norm_eps)
  int32_t _pad;

  const uint32_t* qkv_q4;       // [conv_dim, H/8]
  const uint16_t* qkv_sb;       // scales/biases
  const uint32_t* z_q4;         // [Hv*Dv, H/8]
  const uint16_t* z_sb;         // scales/biases
  const uint32_t* out_q4;       // [H, (Hv*Dv)/8]
  const uint16_t* out_sb;       // scales/biases

  const uint16_t* ab_w_f16;     // [2*Hv, H] FP16
  const float* a_log_f32;       // [Hv] FP32
  const float* dt_bias_f32;     // [Hv] FP32
  const uint16_t* conv_w_f16;   // [conv_dim, conv_kernel_size] FP16
  const uint16_t* norm_w_f16;   // [Dv] FP16
} sg_deltanet_layer_weights;

// Attach Gated DeltaNet recurrent layer weights to `layer_idx` (marks layer as SG_LAYER_DELTANET;
// allocates 0 KV cache bytes for this layer). Can be called before/after load_weights or standalone.
int sg_layer_set_deltanet_weights(sg_engine* e, int32_t layer_idx,
                                  const sg_deltanet_layer_weights* dn,
                                  char* err, size_t err_len);

// Reset Gated DeltaNet recurrent state (conv_state + ssm_state). layer_idx < 0 resets all layers.
void sg_deltanet_reset_state(sg_engine* e, int32_t layer_idx);

// Standalone single-layer Gated DeltaNet forward & microbenchmark entrypoint (single command buffer).
// Executes qkv_proj + z_proj + ab_proj + conv1d_silu + sram_recurrence + gated_rmsnorm + out_proj.
int sg_deltanet_step_test(sg_engine* e, int32_t layer_idx,
                          const uint16_t* x_f16,
                          const float* residual_f32,
                          int32_t m, int32_t iters,
                          int32_t reset_state,
                          float* out_f32,
                          double* out_wall_ms,
                          double* out_gpu_ms,
                          char* err, size_t err_len);

// Standalone pure-FP32 Gated DeltaNet Conv1d + SRAM Recurrence kernel test (zero Q4 quant noise).
// qkv_f32: [m, conv_dim], z_f32: [m, Hv*Dv], a_f32: [m, Hv], b_f32: [m, Hv] -> out_f32: [m, Hv*Dv].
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
                                char* err, size_t err_len);

// ---------------------------------------------------------------------------
// Gemma-4 Native Layer Primitives (layer_scalar, shared_kv_from_layer, PLE)
// Zero overhead (branch skipped, 0 bytes allocated) when unused.
// ---------------------------------------------------------------------------

typedef struct {
  float layer_scalar;               // residual multiplier at end of layer (1.0f = disabled)
  int32_t shared_kv_from_layer;     // -1 = own KV; >= 0 and < layer_idx = share KV from earlier layer (0 KV bytes!)
  int32_t q_only_proj;              // 1 = shared-KV layer's qkv weights hold Q-only [Hq*D, H]; 0 = standard QKV
  int32_t ple_dim;                  // 0 = disabled; > 0 = Per-Layer Embedding dimension P
  int32_t ple_has_norm;             // 1 = apply RMSNorm(ple_norm_w_f16) after ple_proj
  float ple_norm_eps;               // <= 0 -> cfg.rms_norm_eps
  const uint16_t* ple_gate_w_f16;   // optional [P, H] FP16 (Gemma-4 per_layer_input_gate; NULL = ungated)
  const uint16_t* ple_proj_w_f16;   // [H, P] FP16 (required if ple_dim > 0)
  const uint16_t* ple_norm_w_f16;   // optional [H] FP16 (post_per_layer_input_norm)
  const uint16_t* ple_embed_f16;    // optional [V, P] FP16 token-indexed per-layer embedding table
} sg_gemma4_layer_hooks;

// Configure Gemma-4 per-layer hooks on `layer_idx`.
int sg_layer_set_gemma4_hooks(sg_engine* e, int32_t layer_idx,
                              const sg_gemma4_layer_hooks* hooks,
                              char* err, size_t err_len);

// Optional runtime Per-Layer Embedding input [m, ple_dim] FP16 (NULL clears runtime override).
int sg_layer_set_ple_input(sg_engine* e, int32_t layer_idx,
                           const uint16_t* ple_in_f16, int32_t m,
                           char* err, size_t err_len);

// ---------------------------------------------------------------------------
// Pluggable Multi-Architecture Primitives (Llama/Mistral/SmolLM, Qwen3.5, Gemma-4)
// Zero overhead and 100% untouched fast path on default Qwen3 models.
// ---------------------------------------------------------------------------

typedef struct {
  float embed_scale;            // 0.0f or 1.0f = disabled; sqrt(H) for Gemma-4
  float final_logit_softcap;    // 0.0f = disabled; 30.0f for Gemma-4 (tanh(x/cap)*cap)
  int32_t default_has_qk_norm;  // 1 = QK-RMSNorm enabled (Qwen3/Qwen3.5/Gemma-4), 0 = skip (Llama/Mistral/SmolLM)
  int32_t default_rotary_dim;   // 0 = full head_dim; > 0 = partial NeoX rotary dim (e.g. 64 for Qwen3.5)
  float default_attn_scale;     // 0.0f = 1/sqrt(head_dim); > 0 = explicit scale (e.g. 1.0f for Gemma-4)
  int32_t default_has_q_gate;   // 0 = standard Q; 1 = gated attention o_proj(att * sigmoid(gate)) (Qwen3.5)
} sg_model_extras;

// Configure optional model-level scaling & attention defaults. Call before begin_load().
int sg_engine_set_model_extras(sg_engine* e, const sg_model_extras* extras,
                               char* err, size_t err_len);

typedef struct {
  int32_t head_dim;             // 0 = inherit cfg.head_dim; else 64, 128, 256, or 512
  int32_t num_kv_heads;         // 0 = inherit cfg.num_kv_heads; else positive divisor of cfg.num_heads
  float rope_theta;             // <= 0 = inherit cfg.rope_theta
  int32_t rotary_dim;           // -1 = inherit default/full; 0 = NoPE (skip RoPE!); > 0 = partial rotary dim
  int32_t rope_proportional;    // 0 = standard/partial NeoX; 1 = Gemma-4 ProportionalRoPE
  float rope_factor;            // <= 0 -> 1.0f (scaling factor for linear/proportional RoPE)
  float attn_scale;             // <= 0 = inherit default (or 1/sqrt(head_dim)); > 0 = explicit scale (e.g. 1.0f)
  int32_t has_qk_norm;          // -1 = inherit default; 0 = skip QK-RMSNorm; 1 = apply QK-RMSNorm
  int32_t has_v_norm;           // 0 = none; 1 = apply Gemma-4 RMSNormNoScale to V
  int32_t k_eq_v;               // 0 = separate K & V projs; 1 = V derived from raw K proj (Gemma-4 full attn)
  int32_t has_q_gate;           // -1 = inherit default; 0 = standard Q; 1 = Qwen3.5 sigmoid attention output gate
  const float* custom_inv_freq; // optional [head_dim/2] FP32 exact inv_freq override (e.g. Llama3/YaRN RoPE)
} sg_layer_attn_config;

// Configure per-layer attention geometry, RoPE, QK/V norm, k_eq_v, and q_gate. Call before begin_load().
int sg_layer_set_attn_config(sg_engine* e, int32_t layer_idx,
                             const sg_layer_attn_config* acfg,
                             char* err, size_t err_len);

typedef struct {
  const uint16_t* post_attn_norm_f16; // optional [H] FP16: applied to o_proj output BEFORE residual add
  const uint16_t* pre_ff_norm_2_f16;  // optional [H] FP16: applied to h BEFORE Sparse MoE branch
  const uint16_t* post_ff_norm_1_f16; // optional [H] FP16: applied to dense MLP output in parallel MoE+dense
  const uint16_t* post_ff_norm_2_f16; // optional [H] FP16: applied to Sparse MoE output in parallel MoE+dense
  const uint16_t* post_ff_norm_f16;   // optional [H] FP16: applied to combined MLP(+MoE) BEFORE residual add
  int32_t router_on_unnormed_h;       // 1 = Gemma-4 router receives un-normed h (does its own pre-RMSNorm)
} sg_gemma4_layer_norms;

// Configure Gemma-4 4-norm / 6-norm residual block weights for `layer_idx`.
int sg_layer_set_gemma4_norms(sg_engine* e, int32_t layer_idx,
                              const sg_gemma4_layer_norms* gn,
                              char* err, size_t err_len);

#ifdef __cplusplus
}
#endif
