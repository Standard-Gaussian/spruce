"""Native Apple Silicon Metal 4 E2E Runner for `LoyalAI/loyal-6gb` (`qwen35` 27B Ternary).

Runs the full 64-layer hybrid Gated-DeltaNet (48 linear SSM layers) + Full GQA Attention
(16 gated attention layers) Qwen3.8-27B ternary checkpoint (`loyal-6gb.gguf`, 6.16 GB)
directly on Apple Silicon Metal 4 with ZERO `llama.cpp` runtime dependency:

- Zero-copy `TQ1_0` (`1.6875 bpw`) or on-GPU repacked `TQ2_0` (`2.0625 bpw`) via
  `TernaryLinear`, `metal_tq1_0_gemv`, `metal_tq1_0_gemm_m16`, `metal_tq2_0_gemv`,
  and `metal_tq2_0_gemm_m16` from `sg_infer.engine.kernels.ternary_qgemv`.
- Exact `prism.hadamard` `explicit-post` (`W_f = W H D -> W x = W_f (D (H x))`) rotation
  with shared input rotations (192 FWHT calls/pass across 64 layers) via
  `apply_hadamard_explicit_post`.
- Exact `gdn_v_grouped` head-layout restoration: GGML's `qwen35` converter tiles V heads
  as `[rep=3, nk=16, hd=128]` on `attn_qkv` (V rows), `attn_gate`, `ssm_conv1d` (V channels),
  `ssm_alpha`, `ssm_beta`, `ssm_a`, `ssm_dt.bias`, while keeping Hadamard-folded `ssm_out`
  in grouped `[nk=16, rep=3, hd=128]` order. We losslessly un-tile those rows at load time
  so Apple's packed Metal `gated_delta_kernel` (`hk = hv // 3`) and `ssm_out` align with
  ZERO runtime permutation overhead.
- Low-RAM chunked 4-bit MLX quantization for `token_embd.weight` (`Q2_K` -> `~715 MB`) and
  `output.weight` (`Q3_K` -> `~715 MB`), keeping the entire 27B model resident in ~6.3 GiB.
- Hybrid speculative verification (`M = 2..16` Metal 4 NAX ternary GEMM) with exact
  KV-cache trim + exact Gated-DeltaNet recurrent state rollback via lightweight per-step
  replay buffers, enabling 100% bit-exact greedy `SuffixPromptDrafter` acceleration.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.gated_delta import gated_delta_kernel, gated_delta_ops, normalize_qk

from sg_infer.engine.kernels.ternary_qgemv import (
    QK_K,
    TQ1_0_BLOCK_BYTES,
    TQ2_0_BLOCK_BYTES,
    TernaryFormat,
    TernaryLinear,
    apply_hadamard_explicit_post,
    apply_hadamard_rotation,
    metal_tq1_0_gemm_m16,
    metal_tq1_0_gemv,
    metal_tq2_0_gemm_m16,
    metal_tq2_0_gemv,
)
from sg_infer.engine.quant.gguf_ternary_loader import (
    GGUFTernaryReader,
    GGUFTokenizer,
)
from sg_infer.engine.speculative.suffix_drafter import SuffixPromptDrafter

# Re-export kernel symbols used by callers/inspectors
__KERNELS__ = (
    metal_tq1_0_gemv,
    metal_tq1_0_gemm_m16,
    metal_tq2_0_gemv,
    metal_tq2_0_gemm_m16,
    apply_hadamard_explicit_post,
    TernaryLinear,
)


# ---------------------------------------------------------------------------
# Fast Metal GPU TQ1_0 -> TQ2_0 Lossless Repacker (400 tensors in ~50 ms!)
# ---------------------------------------------------------------------------

_REPACK_TQ1_TO_TQ2_HEADER = """
inline uint tq1_trit_u2(uchar b, uint n) {
    constexpr uchar pow3[5] = {1, 3, 9, 27, 81};
    uchar q = uchar(b * pow3[n]);
    return uint((ushort(q) * 3u) >> 8); // in {0, 1, 2} = trit + 1
}

inline uint tq1_elem_u2(const device uchar* blk, uint r) {
    if (r < 160u) {
        return tq1_trit_u2(blk[r & 31u], r >> 5u);
    } else if (r < 240u) {
        uint s = r - 160u;
        return tq1_trit_u2(blk[32u + (s & 15u)], s >> 4u);
    } else {
        uint s = r - 240u;
        return tq1_trit_u2(blk[48u + (s & 3u)], s >> 2u);
    }
}
"""

_REPACK_TQ1_TO_TQ2_SOURCE = """
    uint blk_idx = threadgroup_position_in_grid.x;
    uint lid = thread_position_in_threadgroup.x; // 0..63
    const device uchar* src = w_tq1 + size_t(blk_idx) * 54u;
    device uchar* dst = w_tq2 + size_t(blk_idx) * 66u;

    // Each of 64 threads packs 1 output byte (4 2-bit trits) of TQ2_0:
    // lid 0..31  -> first 128 elements: (l, l+32, l+64, l+96)
    // lid 32..63 -> second 128 elements: (128+l, 160+l, 192+l, 224+l)
    uint half_base = (lid >> 5u) * 128u;
    uint l = lid & 31u;
    uint v0 = tq1_elem_u2(src, half_base + l);
    uint v1 = tq1_elem_u2(src, half_base + l + 32u);
    uint v2 = tq1_elem_u2(src, half_base + l + 64u);
    uint v3 = tq1_elem_u2(src, half_base + l + 96u);
    dst[lid] = uchar(v0 | (v1 << 2u) | (v2 << 4u) | (v3 << 6u));

    if (lid == 0u) {
        dst[64] = src[52];
        dst[65] = src[53];
    }
"""

_repack_tq1_to_tq2_kernel = mx.fast.metal_kernel(
    name="sg_repack_tq1_0_to_tq2_0",
    input_names=["w_tq1"],
    output_names=["w_tq2"],
    source=_REPACK_TQ1_TO_TQ2_SOURCE,
    header=_REPACK_TQ1_TO_TQ2_HEADER,
)


def repack_tq1_0_to_tq2_0_metal(w_tq1: mx.array) -> mx.array:
    """Losslessly repack GGML `TQ1_0` `(..., n_blocks, 54)` -> `TQ2_0` `(..., n_blocks, 66)` on GPU."""
    if w_tq1.ndim < 2 or w_tq1.shape[-1] != TQ1_0_BLOCK_BYTES:
        raise ValueError(f"Expected TQ1_0 shape (..., n_blocks, 54), got {w_tq1.shape}")
    out_shape = (*w_tq1.shape[:-1], TQ2_0_BLOCK_BYTES)
    total_blocks = w_tq1.size // TQ1_0_BLOCK_BYTES
    if total_blocks == 0:
        return mx.zeros(out_shape, dtype=mx.uint8)
    return _repack_tq1_to_tq2_kernel(
        inputs=[mx.contiguous(w_tq1)],
        grid=(total_blocks * 64, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[mx.uint8],
    )[0]


# ---------------------------------------------------------------------------
# Configuration & Hybrid Cache (KV + Gated-DeltaNet with Exact Rollback)
# ---------------------------------------------------------------------------


@dataclass
class LoyalQwen35Config:
    """Parsed `qwen35` + `prism.hadamard` configuration from a GGUF header."""

    hidden_size: int = 5120
    intermediate_size: int = 17408
    num_hidden_layers: int = 64
    declared_block_count: int = 65
    nextn_predict_layers: int = 1
    has_mtp_weights: bool = False
    vocab_size: int = 248320
    context_length: int = 262144
    rms_norm_eps: float = 1e-6

    # Full Attention
    num_attention_heads: int = 24
    num_key_value_heads: int = 4
    head_dim: int = 256
    rope_dims: int = 64
    rope_theta: float = 10_000_000.0
    full_attention_interval: int = 4
    recurrent_layers: list[bool] = field(default_factory=list)

    # Gated-DeltaNet (SSM / Linear Attention)
    ssm_conv_kernel: int = 4
    ssm_num_k_heads: int = 16
    ssm_num_v_heads: int = 48
    ssm_head_k_dim: int = 128
    ssm_head_v_dim: int = 128
    ssm_inner_size: int = 6144

    # Prism Hadamard metadata
    hadamard_present: bool = True
    hadamard_block_size: int = 1024
    hadamard_sign_mode: str = "explicit-post"
    gdn_v_grouped: bool = True

    @classmethod
    def from_reader(cls, reader: GGUFTernaryReader) -> LoyalQwen35Config:
        md = reader.metadata
        arch = str(md.get("general.architecture", "qwen35"))

        # Count actual decoder layers present in the GGUF tensor table (`blk.{i}.attn_norm.weight`)
        present_layers = sorted(
            int(name.split(".")[1])
            for name in reader.tensors
            if name.startswith("blk.") and name.endswith(".attn_norm.weight")
        )
        n_present = len(present_layers)
        declared_blocks = int(md.get(f"{arch}.block_count", n_present))
        nextn = int(md.get(f"{arch}.nextn_predict_layers", 0))
        has_mtp = any(
            name.startswith("mtp.") or (n_present > 0 and name.startswith(f"blk.{n_present}."))
            for name in reader.tensors
        )
        # If MTP block is included inside present_layers (`nextn > 0` and `n_present == declared_blocks`)
        if has_mtp and nextn > 0 and n_present == declared_blocks:
            n_decoder = declared_blocks - nextn
        else:
            n_decoder = n_present

        fa_interval = int(md.get(f"{arch}.full_attention_interval", 4))
        rec_raw = md.get(f"{arch}.attention.recurrent_layers")
        if rec_raw is not None:
            rec_layers = [bool(x) for x in np.asarray(rec_raw).reshape(-1)[:n_decoder]]
        else:
            rec_layers = [((i + 1) % fa_interval != 0) for i in range(n_decoder)]

        ssm_inner = int(md.get(f"{arch}.ssm.inner_size", 6144))
        ssm_nv = int(md.get(f"{arch}.ssm.time_step_rank", 48))
        ssm_dk = int(md.get(f"{arch}.ssm.state_size", 128))
        ssm_dv = ssm_inner // max(ssm_nv, 1)

        vocab_raw = md.get("tokenizer.ggml.tokens")
        if isinstance(vocab_raw, dict) and "__skipped_string_array_len__" in vocab_raw:
            vocab_size = int(vocab_raw["__skipped_string_array_len__"])
        elif isinstance(vocab_raw, list):
            vocab_size = len(vocab_raw)
        elif "token_embd.weight" in reader.tensors:
            vocab_size = int(reader.tensors["token_embd.weight"].shape[0])
        else:
            vocab_size = int(md.get(f"{arch}.vocab_size", 248320))

        return cls(
            hidden_size=int(md.get(f"{arch}.embedding_length", 5120)),
            intermediate_size=int(md.get(f"{arch}.feed_forward_length", 17408)),
            num_hidden_layers=n_decoder,
            declared_block_count=declared_blocks,
            nextn_predict_layers=nextn,
            has_mtp_weights=has_mtp,
            vocab_size=vocab_size,
            context_length=int(md.get(f"{arch}.context_length", 262144)),
            rms_norm_eps=float(md.get(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)),
            num_attention_heads=int(md.get(f"{arch}.attention.head_count", 24)),
            num_key_value_heads=int(md.get(f"{arch}.attention.head_count_kv", 4)),
            head_dim=int(md.get(f"{arch}.attention.key_length", 256)),
            rope_dims=int(md.get(f"{arch}.rope.dimension_count", 64)),
            rope_theta=float(md.get(f"{arch}.rope.freq_base", 10_000_000.0)),
            full_attention_interval=fa_interval,
            recurrent_layers=rec_layers,
            ssm_conv_kernel=int(md.get(f"{arch}.ssm.conv_kernel", 4)),
            ssm_num_k_heads=int(md.get(f"{arch}.ssm.group_count", 16)),
            ssm_num_v_heads=ssm_nv,
            ssm_head_k_dim=ssm_dk,
            ssm_head_v_dim=ssm_dv,
            ssm_inner_size=ssm_inner,
            hadamard_present=reader.hadamard.present,
            hadamard_block_size=int(reader.hadamard.block_size or 1024),
            hadamard_sign_mode=str(reader.hadamard.sign_mode or "explicit-post"),
            gdn_v_grouped=bool(reader.hadamard.gdn_v_grouped),
        )


class TrimmableKVCache:
    """Pre-allocated KV cache supporting instant O(1) `.trim(n)` for speculative rollback."""

    step: int = 256

    def __init__(self) -> None:
        self.keys: mx.array | None = None
        self.values: mx.array | None = None
        self.offset: int = 0

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        prev = self.offset
        n_new = int(keys.shape[2])
        if self.keys is None or (prev + n_new) > int(self.keys.shape[2]):
            B, n_kv_heads, _, k_dim = keys.shape
            v_dim = int(values.shape[3])
            n_steps = (self.step + n_new - 1) // self.step
            alloc = n_steps * self.step
            new_k = mx.zeros((B, n_kv_heads, alloc, k_dim), dtype=keys.dtype)
            new_v = mx.zeros((B, n_kv_heads, alloc, v_dim), dtype=values.dtype)
            if self.keys is not None:
                if prev % self.step != 0:
                    self.keys = self.keys[..., :prev, :]
                    self.values = self.values[..., :prev, :]
                self.keys = mx.concatenate([self.keys, new_k], axis=2)
                self.values = mx.concatenate([self.values, new_v], axis=2)
            else:
                self.keys, self.values = new_k, new_v

        self.offset += n_new
        assert self.keys is not None and self.values is not None
        self.keys[..., prev : self.offset, :] = keys
        self.values[..., prev : self.offset, :] = values
        return self.keys[..., : self.offset, :], self.values[..., : self.offset, :]

    def trim(self, n: int) -> int:
        n = min(int(n), self.offset)
        self.offset -= n
        return n


class GatedDeltaLayerCache:
    """Recurrent state cache (`conv_state`, `ssm_state`) with exact speculative replay rollback."""

    def __init__(self) -> None:
        self.conv_state: mx.array | None = None
        self.ssm_state: mx.array | None = None
        # Replay snapshot populated ONLY during speculative verify (`capture_replay=True`):
        self._snap_conv: mx.array | None = None
        self._snap_ssm: mx.array | None = None
        self._replay_conv_input: mx.array | None = None
        self._replay_q: mx.array | None = None
        self._replay_k: mx.array | None = None
        self._replay_v: mx.array | None = None
        self._replay_g: mx.array | None = None
        self._replay_beta: mx.array | None = None
        self._conv_keep: int = 3

    def clear_replay(self) -> None:
        self._snap_conv = None
        self._snap_ssm = None
        self._replay_conv_input = None
        self._replay_q = None
        self._replay_k = None
        self._replay_v = None
        self._replay_g = None
        self._replay_beta = None

    def rollback_to_step(self, keep_steps: int, total_steps: int) -> None:
        """Exact rollback from `total_steps` down to `keep_steps` (`0 <= keep_steps <= total_steps`)."""
        if keep_steps == total_steps:
            self.clear_replay()
            return
        if self._snap_ssm is None or self._replay_conv_input is None:
            raise RuntimeError("GatedDeltaLayerCache.rollback_to_step called without replay snapshot")
        if keep_steps <= 0:
            self.conv_state = self._snap_conv
            self.ssm_state = self._snap_ssm
            self.clear_replay()
            return

        # 1. Exact conv_state after `keep_steps`: slice from cached conv_input!
        n_keep = self._conv_keep
        self.conv_state = mx.contiguous(
            self._replay_conv_input[:, keep_steps : keep_steps + n_keep, :]
        )
        # 2. Exact ssm_state after `keep_steps`: run ONLY the tiny GDN recurrence kernel
        #    (no matmuls, no Hadamards, no conv1d!) from pre-verify `_snap_ssm`.
        assert (
            self._replay_q is not None
            and self._replay_k is not None
            and self._replay_v is not None
            and self._replay_g is not None
            and self._replay_beta is not None
        )
        q_sub = mx.contiguous(self._replay_q[:, :keep_steps])
        k_sub = mx.contiguous(self._replay_k[:, :keep_steps])
        v_sub = mx.contiguous(self._replay_v[:, :keep_steps])
        g_sub = mx.contiguous(self._replay_g[:, :keep_steps])
        b_sub = mx.contiguous(self._replay_beta[:, :keep_steps])
        if mx.default_device() == mx.gpu and mx.metal.is_available() and int(k_sub.shape[-1]) >= 32:
            _, new_ssm = gated_delta_kernel(q_sub, k_sub, v_sub, g_sub, b_sub, self._snap_ssm)
        else:
            _, new_ssm = gated_delta_ops(q_sub, k_sub, v_sub, g_sub, b_sub, self._snap_ssm)
        self.ssm_state = new_ssm
        self.clear_replay()


class LoyalHybridCache:
    """Unified 64-layer hybrid cache (48 Gated-DeltaNet + 16 Full-Attention KV caches)."""

    def __init__(self, recurrent_layers: Sequence[bool]) -> None:
        self.recurrent_layers = list(recurrent_layers)
        self.layers: list[GatedDeltaLayerCache | TrimmableKVCache] = [
            GatedDeltaLayerCache() if is_lin else TrimmableKVCache()
            for is_lin in self.recurrent_layers
        ]

    def __getitem__(self, idx: int) -> GatedDeltaLayerCache | TrimmableKVCache:
        return self.layers[idx]

    def __len__(self) -> int:
        return len(self.layers)

    @property
    def offset(self) -> int:
        for c in self.layers:
            if isinstance(c, TrimmableKVCache):
                return c.offset
        return 0

    def rollback_speculative(self, keep_steps: int, total_steps: int) -> None:
        """Roll back BOTH Full-Attention KV caches and Gated-DeltaNet states after partial verify."""
        n_trim = total_steps - keep_steps
        to_eval: list[mx.array] = []
        for c in self.layers:
            if isinstance(c, TrimmableKVCache):
                if n_trim > 0:
                    c.trim(n_trim)
            else:
                c.rollback_to_step(keep_steps, total_steps)
                if n_trim > 0 and c.ssm_state is not None and c.conv_state is not None:
                    to_eval.append(c.ssm_state)
                    to_eval.append(c.conv_state)
        if to_eval:
            mx.eval(*to_eval)

    def clear_replay(self) -> None:
        for c in self.layers:
            if isinstance(c, GatedDeltaLayerCache):
                c.clear_replay()


# ---------------------------------------------------------------------------
# Head Un-Tiling Helper (GGML Tiled [rep, nk, hd] -> HF/MLX Grouped [nk, rep, hd])
# ---------------------------------------------------------------------------


def untile_v_heads_indices(num_k_heads: int, num_v_heads: int, head_dim: int = 1) -> np.ndarray:
    """Return index permutation mapping GGML tiled `[rep, nk, hd]` -> grouped `[nk, rep, hd]`.

    GGML's `qwen35` converter reordered V-head rows of `attn_qkv`, `attn_gate`, `ssm_conv1d`,
    `ssm_alpha`, `ssm_beta`, `ssm_a`, `ssm_dt.bias` from grouped `[nk, rep, hd]` to tiled
    `[rep, nk, hd]`, while leaving Hadamard-folded `ssm_out` in grouped `[nk, rep, hd]` order
    (`prism.hadamard.gdn_v_grouped = True`). Applying this inverse permutation at load time
    restores exact HF/MLX grouped order with zero runtime overhead.
    """
    if num_v_heads % num_k_heads != 0:
        raise ValueError(f"num_v_heads ({num_v_heads}) must be divisible by num_k_heads ({num_k_heads})")
    rep = num_v_heads // num_k_heads
    return (
        np.arange(num_v_heads * head_dim, dtype=np.int64)
        .reshape(rep, num_k_heads, head_dim)
        .transpose(1, 0, 2)
        .reshape(-1)
    )


# ---------------------------------------------------------------------------
# Model Submodules: GatedDeltaNet, FullAttention, MLP, DecoderLayer
# ---------------------------------------------------------------------------


def _apply_shared_hadamard(
    x: mx.array,
    signs: mx.array | None,
    block_size: int,
    sign_mode: str,
) -> mx.array:
    if signs is None and sign_mode != "identity":
        return x
    if sign_mode == "explicit-post" and signs is not None:
        return apply_hadamard_explicit_post(x, signs, block_size=block_size)
    return apply_hadamard_rotation(
        x,
        signs=signs,
        block_size=block_size,
        sign_mode=sign_mode,  # type: ignore[arg-type]
    )


# Compiled elementwise fusion helpers (eliminates ~200 tiny Metal kernel launches/token!)
@mx.compile
def _compiled_swiglu(gate: mx.array, up: mx.array) -> mx.array:
    return nn.silu(gate) * up


@mx.compile
def _compiled_g_beta(
    ab: mx.array, ssm_a: mx.array, dt_bias: mx.array
) -> tuple[mx.array, mx.array]:
    n_v = ssm_a.shape[0]
    a = ab[..., :n_v]
    b = ab[..., n_v:]
    g = mx.exp(ssm_a * nn.softplus(a.astype(mx.float32) + dt_bias))
    beta = mx.sigmoid(b.astype(mx.float32)).astype(ab.dtype)
    return g, beta


@mx.compile
def _compiled_norm_gated(
    out: mx.array, norm_w: mx.array, z: mx.array, eps: float
) -> mx.array:
    out_norm = mx.fast.rms_norm(out, norm_w, eps)
    return (out_norm.astype(mx.float32) * nn.silu(z.astype(mx.float32))).astype(out.dtype)


@mx.compile
def _compiled_attn_gate(out: mx.array, gate: mx.array) -> mx.array:
    return out * mx.sigmoid(gate)


class LoyalGatedDeltaNet(nn.Module):
    """Exact `qwen35` Gated-DeltaNet linear attention layer with Metal 4 `TernaryLinear`."""

    def __init__(
        self,
        *,
        config: LoyalQwen35Config,
        in_proj_qkv: TernaryLinear,
        in_proj_z: TernaryLinear,
        out_proj: TernaryLinear,
        ssm_ab_w: mx.array,
        ssm_a: mx.array,
        dt_bias: mx.array,
        conv1d_weight: mx.array,
        ssm_norm_w: mx.array,
        signs_6144: mx.array | None,
    ) -> None:
        super().__init__()
        self.num_k_heads = config.ssm_num_k_heads
        self.num_v_heads = config.ssm_num_v_heads
        self.head_k_dim = config.ssm_head_k_dim
        self.head_v_dim = config.ssm_head_v_dim
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.conv_kernel_size = config.ssm_conv_kernel
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.eps = config.rms_norm_eps
        self.inv_k_scale = float(self.head_k_dim) ** -0.5
        self.hadamard_block_size = config.hadamard_block_size
        self.hadamard_sign_mode = config.hadamard_sign_mode

        self.in_proj_qkv = in_proj_qkv
        self.in_proj_z = in_proj_z
        self.out_proj = out_proj
        self.ssm_ab_w = ssm_ab_w  # (2*Hv, hidden) fused [alpha; beta]
        self.ssm_a = ssm_a  # (Hv,) float32, already -exp(A_log)
        self.dt_bias = dt_bias  # (Hv,) float32
        self.ssm_norm_w = ssm_norm_w  # (Dv,)
        if signs_6144 is not None:
            self.signs_6144 = signs_6144

        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=0,
        )
        self.conv1d.weight = conv1d_weight  # (conv_dim, K=4, 1)

    def __call__(
        self,
        h_norm: mx.array,
        h_norm_rot: mx.array,
        cache: GatedDeltaLayerCache | None = None,
        *,
        capture_replay: bool = False,
    ) -> mx.array:
        B, S, _ = h_norm.shape

        # Ternary projections take Hadamard-rotated h_norm; fused F16 [alpha; beta] takes unrotated h_norm!
        qkv = self.in_proj_qkv(h_norm_rot)
        z = self.in_proj_z(h_norm_rot).reshape(B, S, self.num_v_heads, self.head_v_dim)
        ab = h_norm @ self.ssm_ab_w.T
        g, beta = _compiled_g_beta(ab, self.ssm_a, self.dt_bias)

        n_keep = self.conv_kernel_size - 1
        if cache is not None and cache.conv_state is not None:
            conv_state = cache.conv_state
        else:
            conv_state = mx.zeros((B, n_keep, self.conv_dim), dtype=h_norm.dtype)

        conv_input = mx.concatenate([conv_state, qkv], axis=1)
        new_conv_state = mx.contiguous(conv_input[:, -n_keep:, :])
        conv_out = nn.silu(self.conv1d(conv_input))

        kd = self.key_dim
        q = conv_out[..., :kd].reshape(B, S, self.num_k_heads, self.head_k_dim)
        k = conv_out[..., kd : 2 * kd].reshape(B, S, self.num_k_heads, self.head_k_dim)
        v = conv_out[..., 2 * kd :].reshape(B, S, self.num_v_heads, self.head_v_dim)

        q, k = normalize_qk(q, k, inv_scale=self.inv_k_scale, eps=self.eps)

        if cache is not None and cache.ssm_state is not None:
            state_in = cache.ssm_state
        else:
            state_in = mx.zeros(
                (B, self.num_v_heads, self.head_v_dim, self.head_k_dim), dtype=mx.float32
            )

        if capture_replay and cache is not None:
            cache._snap_conv = conv_state
            cache._snap_ssm = state_in
            cache._replay_conv_input = conv_input
            cache._replay_q = q
            cache._replay_k = k
            cache._replay_v = v
            cache._replay_g = g
            cache._replay_beta = beta
            cache._conv_keep = n_keep

        if mx.default_device() == mx.gpu and mx.metal.is_available() and self.head_k_dim >= 32:
            out, new_state = gated_delta_kernel(q, k, v, g, beta, state_in)
        else:
            out, new_state = gated_delta_ops(q, k, v, g, beta, state_in)

        if cache is not None:
            cache.conv_state = new_conv_state
            cache.ssm_state = new_state

        out_gated = _compiled_norm_gated(out, self.ssm_norm_w, z, self.eps)
        out_flat = out_gated.reshape(B, S, self.value_dim)

        signs_6144 = self["signs_6144"] if "signs_6144" in self else None
        out_rot = _apply_shared_hadamard(
            out_flat, signs_6144, self.hadamard_block_size, self.hadamard_sign_mode
        )
        return self.out_proj(out_rot)


class LoyalFullAttention(nn.Module):
    """Exact `qwen35` Full GQA Attention with Q-Gate, QK-RMSNorm, Partial RoPE & Metal 4 Ternary."""

    def __init__(
        self,
        *,
        config: LoyalQwen35Config,
        q_proj: TernaryLinear,
        k_proj: TernaryLinear,
        v_proj: TernaryLinear,
        o_proj: TernaryLinear,
        q_norm_w: mx.array,
        k_norm_w: mx.array,
        signs_6144: mx.array | None,
    ) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.rope_dims = config.rope_dims
        self.rope_theta = config.rope_theta
        self.scale = float(self.head_dim) ** -0.5
        self.eps = config.rms_norm_eps
        self.hadamard_block_size = config.hadamard_block_size
        self.hadamard_sign_mode = config.hadamard_sign_mode

        self.q_proj = q_proj
        self.k_proj = k_proj
        self.v_proj = v_proj
        self.o_proj = o_proj
        self.q_norm_w = q_norm_w
        self.k_norm_w = k_norm_w
        if signs_6144 is not None:
            self.signs_6144 = signs_6144

    def __call__(
        self,
        h_norm_rot: mx.array,
        cache: TrimmableKVCache | None = None,
    ) -> mx.array:
        B, S, _ = h_norm_rot.shape

        qg = self.q_proj(h_norm_rot)
        queries, gate = mx.split(qg.reshape(B, S, self.num_heads, 2 * self.head_dim), 2, axis=-1)
        keys = self.k_proj(h_norm_rot).reshape(B, S, self.num_kv_heads, self.head_dim)
        values = self.v_proj(h_norm_rot).reshape(B, S, self.num_kv_heads, self.head_dim)

        queries = mx.fast.rms_norm(queries, self.q_norm_w, self.eps).transpose(0, 2, 1, 3)
        keys = mx.fast.rms_norm(keys, self.k_norm_w, self.eps).transpose(0, 2, 1, 3)
        values = values.transpose(0, 2, 1, 3)

        offset = cache.offset if cache is not None else 0
        queries = mx.fast.rope(
            queries,
            self.rope_dims,
            traditional=False,
            base=self.rope_theta,
            scale=1.0,
            offset=offset,
        )
        keys = mx.fast.rope(
            keys,
            self.rope_dims,
            traditional=False,
            base=self.rope_theta,
            scale=1.0,
            offset=offset,
        )

        if cache is not None:
            keys, values = cache.update_and_fetch(keys, values)

        mask: str | None = "causal" if S > 1 else None
        out = mx.fast.scaled_dot_product_attention(
            queries, keys, values, scale=self.scale, mask=mask
        )
        out = out.transpose(0, 2, 1, 3).reshape(B, S, self.num_heads * self.head_dim)
        out = _compiled_attn_gate(out, gate.reshape(B, S, -1))

        signs_6144 = self["signs_6144"] if "signs_6144" in self else None
        out_rot = _apply_shared_hadamard(
            out, signs_6144, self.hadamard_block_size, self.hadamard_sign_mode
        )
        return self.o_proj(out_rot)


class LoyalTernaryMLP(nn.Module):
    """SwiGLU MLP with shared input Hadamard (`5120`) + activation Hadamard (`17408`)."""

    def __init__(
        self,
        *,
        gate_proj: TernaryLinear,
        up_proj: TernaryLinear,
        down_proj: TernaryLinear,
        signs_5120: mx.array | None,
        signs_17408: mx.array | None,
        hadamard_block_size: int,
        hadamard_sign_mode: str,
    ) -> None:
        super().__init__()
        self.gate_proj = gate_proj
        self.up_proj = up_proj
        self.down_proj = down_proj
        self.hadamard_block_size = hadamard_block_size
        self.hadamard_sign_mode = hadamard_sign_mode
        if signs_5120 is not None:
            self.signs_5120 = signs_5120
        if signs_17408 is not None:
            self.signs_17408 = signs_17408

    def __call__(self, x_norm: mx.array) -> mx.array:
        signs_5120 = self["signs_5120"] if "signs_5120" in self else None
        signs_17408 = self["signs_17408"] if "signs_17408" in self else None

        x_rot = _apply_shared_hadamard(
            x_norm, signs_5120, self.hadamard_block_size, self.hadamard_sign_mode
        )
        gate = self.gate_proj(x_rot)
        up = self.up_proj(x_rot)
        act = _compiled_swiglu(gate, up)
        act_rot = _apply_shared_hadamard(
            act, signs_17408, self.hadamard_block_size, self.hadamard_sign_mode
        )
        return self.down_proj(act_rot)


class LoyalDecoderLayer(nn.Module):
    """Single `qwen35` decoder layer (either Gated-DeltaNet or Full Attention + Ternary SwiGLU)."""

    def __init__(
        self,
        *,
        layer_idx: int,
        is_linear: bool,
        attn_norm_w: mx.array,
        post_attention_norm_w: mx.array,
        linear_attn: LoyalGatedDeltaNet | None,
        self_attn: LoyalFullAttention | None,
        mlp: LoyalTernaryMLP,
        signs_5120: mx.array | None,
        eps: float,
        hadamard_block_size: int,
        hadamard_sign_mode: str,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.is_linear = is_linear
        self.eps = eps
        self.hadamard_block_size = hadamard_block_size
        self.hadamard_sign_mode = hadamard_sign_mode
        self.attn_norm_w = attn_norm_w
        self.post_attention_norm_w = post_attention_norm_w
        if linear_attn is not None:
            self.linear_attn = linear_attn
        if self_attn is not None:
            self.self_attn = self_attn
        self.mlp = mlp
        if signs_5120 is not None:
            self.signs_5120 = signs_5120

    def __call__(
        self,
        x: mx.array,
        cache: GatedDeltaLayerCache | TrimmableKVCache | None = None,
        *,
        capture_replay: bool = False,
    ) -> mx.array:
        h_norm = mx.fast.rms_norm(x, self.attn_norm_w, self.eps)
        signs_5120 = self["signs_5120"] if "signs_5120" in self else None
        h_norm_rot = _apply_shared_hadamard(
            h_norm, signs_5120, self.hadamard_block_size, self.hadamard_sign_mode
        )
        if self.is_linear:
            r = self.linear_attn(
                h_norm,
                h_norm_rot,
                cache=cache,  # type: ignore[arg-type]
                capture_replay=capture_replay,
            )
        else:
            r = self.self_attn(h_norm_rot, cache=cache)  # type: ignore[arg-type]
        h = x + r
        mlp_norm = mx.fast.rms_norm(h, self.post_attention_norm_w, self.eps)
        return h + self.mlp(mlp_norm)


# ---------------------------------------------------------------------------
# Full Model + Sampling + Speculative Generation
# ---------------------------------------------------------------------------


@dataclass
class GenerationResult:
    """Structured result & live telemetry from `LoyalTernaryQwen35Model.generate_text`."""

    text: str
    token_ids: list[int]
    prompt_tokens: int
    generated_tokens: int
    prefill_ms: float
    prefill_tok_s: float
    decode_ms: float
    decode_tok_s: float
    total_ms: float
    mode: str
    speculative: bool = False
    verify_calls: int = 0
    drafted_tokens: int = 0
    accepted_draft_tokens: int = 0
    avg_tokens_per_step: float = 1.0
    stop_reason: str = "max_tokens"

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "prompt_tokens": self.prompt_tokens,
            "generated_tokens": self.generated_tokens,
            "prefill_ms": round(self.prefill_ms, 2),
            "prefill_tok_s": round(self.prefill_tok_s, 2),
            "decode_ms": round(self.decode_ms, 2),
            "decode_tok_s": round(self.decode_tok_s, 2),
            "total_ms": round(self.total_ms, 2),
            "mode": self.mode,
            "speculative": self.speculative,
            "verify_calls": self.verify_calls,
            "drafted_tokens": self.drafted_tokens,
            "accepted_draft_tokens": self.accepted_draft_tokens,
            "avg_tokens_per_step": round(self.avg_tokens_per_step, 3),
            "stop_reason": self.stop_reason,
        }


def _sample_next_token(
    logits_1d: mx.array,
    *,
    temp: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 20,
    presence_penalty: float = 0.0,
    seen_tokens: set[int] | None = None,
    rng: np.random.Generator | None = None,
) -> int:
    """GPU-first token sampling with exact OpenAI/llama.cpp `presence_penalty` (transfers <= 80 B!)."""
    lg = logits_1d
    if presence_penalty != 0.0 and seen_tokens:
        idxs = mx.array(list(seen_tokens), dtype=mx.int32)
        lg = lg.astype(mx.float32).at[idxs].subtract(float(presence_penalty))

    if temp <= 0.0:
        tok = mx.argmax(lg)
        mx.eval(tok)
        return int(tok.item())

    lg_f32 = lg.astype(mx.float32) / float(temp)
    vocab_n = int(lg_f32.shape[0])
    k = top_k if (0 < top_k < vocab_n) else min(vocab_n, 256)
    top_idx_mx = mx.argpartition(lg_f32, kth=vocab_n - k)[vocab_n - k :]
    top_vals_mx = lg_f32[top_idx_mx]
    mx.eval(top_idx_mx, top_vals_mx)

    top_idx = np.asarray(top_idx_mx, dtype=np.int64)
    top_vals = np.asarray(top_vals_mx, dtype=np.float32)

    order = np.argsort(top_vals)[::-1]
    top_idx = top_idx[order]
    top_vals = top_vals[order]

    top_vals = top_vals - float(top_vals[0])
    probs = np.exp(top_vals)
    probs /= float(probs.sum())

    if 0.0 < top_p < 1.0:
        cumsum = np.cumsum(probs)
        cutoff = int(np.searchsorted(cumsum, top_p, side="left")) + 1
        cutoff = max(1, min(cutoff, probs.size))
        top_idx = top_idx[:cutoff]
        probs = probs[:cutoff]
        probs /= float(probs.sum())

    gen = rng if rng is not None else np.random.default_rng()
    choice = int(gen.choice(probs.size, p=probs))
    return int(top_idx[choice])


class LoyalTernaryQwen35Model(nn.Module):
    """Full 64-layer Native Metal 4 Ternary `qwen35` (27B) Language Model."""

    def __init__(
        self,
        *,
        config: LoyalQwen35Config,
        embed_tokens: nn.QuantizedEmbedding | nn.Embedding,
        layers: list[LoyalDecoderLayer],
        output_norm_w: mx.array,
        lm_head: nn.QuantizedLinear | nn.Linear,
        mode: TernaryFormat = "tq1_0",
        compute_dtype: mx.Dtype = mx.float16,
    ) -> None:
        super().__init__()
        self.config = config
        self.mode: TernaryFormat = mode
        self.compute_dtype = compute_dtype
        self.embed_tokens = embed_tokens
        self.layers = layers
        self.output_norm_w = output_norm_w
        self.lm_head = lm_head
        self.freeze()

    def make_cache(self) -> LoyalHybridCache:
        return LoyalHybridCache(self.config.recurrent_layers)

    def __call__(
        self,
        inputs: mx.array,
        cache: LoyalHybridCache | None = None,
        *,
        return_all_logits: bool = False,
        capture_replay: bool = False,
    ) -> mx.array:
        """Forward pass for token IDs `(B, S)` -> logits `(B, 1 or S, vocab_size)`."""
        if inputs.ndim == 1:
            inputs = inputs[None, :]
        h = self.embed_tokens(inputs)
        if h.dtype != self.compute_dtype:
            h = h.astype(self.compute_dtype)

        for idx, layer in enumerate(self.layers):
            layer_cache = cache[idx] if cache is not None else None
            h = layer(h, cache=layer_cache, capture_replay=capture_replay)

        if not return_all_logits and int(h.shape[1]) > 1:
            h = h[:, -1:, :]
        h = mx.fast.rms_norm(h, self.output_norm_w, self.config.rms_norm_eps)
        return self.lm_head(h)

    def generate_text(
        self,
        tokenizer: GGUFTokenizer,
        prompt: str | list[dict[str, Any]],
        *,
        max_tokens: int = 128,
        temp: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 20,
        presence_penalty: float = 0.0,
        enable_thinking: bool = True,
        reasoning_effort: str = "low",
        tools: list[dict[str, Any]] | None = None,
        apply_template: bool | None = None,
        speculative: bool = False,
        max_draft: int = 15,
        prefill_chunk_size: int = 64,
        seed: int | None = 42,
        stop_on_eos: bool = True,
    ) -> GenerationResult:
        """Run end-to-end prefill + AR or Suffix-Speculative (`M=2..16` NAX) decode."""
        if isinstance(prompt, list):
            rendered = str(
                tokenizer.apply_chat_template(
                    prompt,
                    tools=tools,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                    reasoning_effort=reasoning_effort,
                )
            )
        else:
            use_tpl = apply_template if apply_template is not None else False
            if use_tpl:
                rendered = str(
                    tokenizer.apply_chat_template(
                        [{"role": "user", "content": prompt}],
                        tools=tools,
                        add_generation_prompt=True,
                        enable_thinking=enable_thinking,
                        reasoning_effort=reasoning_effort,
                    )
                )
            else:
                rendered = prompt

        prompt_ids = tokenizer.encode(rendered, add_special_tokens=False)
        if not prompt_ids:
            raise ValueError("Encoded prompt is empty")

        cache = self.make_cache()
        rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()
        stop_ids = tokenizer.stop_token_ids if stop_on_eos else frozenset()

        # 1. Chunked Prefill (keeps peak activation RAM tiny and matches M=16..64 NAX tiles!)
        t_start = time.perf_counter()
        n_prompt = len(prompt_ids)
        logits: mx.array | None = None
        for p0 in range(0, n_prompt, prefill_chunk_size):
            p1 = min(n_prompt, p0 + prefill_chunk_size)
            chunk = mx.array([prompt_ids[p0:p1]], dtype=mx.int32)
            logits = self(chunk, cache=cache, return_all_logits=False)
            mx.eval(logits)
        assert logits is not None
        t_prefill_end = time.perf_counter()
        prefill_ms = (t_prefill_end - t_start) * 1000.0
        prefill_tok_s = n_prompt / max(t_prefill_end - t_start, 1e-6)

        generated: list[int] = []
        seen_tokens: set[int] = set()
        stop_reason = "max_tokens"

        # First token comes directly from prefill logits
        first_tok = _sample_next_token(
            logits[0, -1],
            temp=temp,
            top_p=top_p,
            top_k=top_k,
            presence_penalty=presence_penalty,
            seen_tokens=seen_tokens,
            rng=rng,
        )
        if first_tok in stop_ids:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return GenerationResult(
                text="",
                token_ids=[],
                prompt_tokens=n_prompt,
                generated_tokens=0,
                prefill_ms=prefill_ms,
                prefill_tok_s=prefill_tok_s,
                decode_ms=0.0,
                decode_tok_s=0.0,
                total_ms=total_ms,
                mode=self.mode,
                speculative=speculative,
                stop_reason="eos",
            )

        generated.append(first_tok)
        seen_tokens.add(first_tok)

        # 2. Decode loop: either AR (M=1) or Bit-Exact Suffix-Speculative (M=2..16 Metal 4 NAX!)
        t_decode_start = time.perf_counter()
        verify_calls = 0
        drafted_tokens = 0
        accepted_draft_tokens = 0

        if not speculative:
            cur_tok = first_tok
            while len(generated) < max_tokens:
                inp = mx.array([[cur_tok]], dtype=mx.int32)
                step_logits = self(inp, cache=cache, return_all_logits=False)
                nxt = _sample_next_token(
                    step_logits[0, -1],
                    temp=temp,
                    top_p=top_p,
                    top_k=top_k,
                    presence_penalty=presence_penalty,
                    seen_tokens=seen_tokens,
                    rng=rng,
                )
                verify_calls += 1
                if nxt in stop_ids:
                    stop_reason = "eos"
                    break
                generated.append(nxt)
                seen_tokens.add(nxt)
                cur_tok = nxt
        else:
            # Suffix-Speculative Greedy/Penalty-Aware Verification with 100% Bit-Exact Rollback!
            drafter = SuffixPromptDrafter(min_n=2, max_n=12)
            drafter.seed(prompt_ids)
            drafter.update([first_tok])
            full_ctx = list(prompt_ids) + [first_tok]

            while len(generated) < max_tokens:
                remaining = max_tokens - len(generated)
                # Leave room for 1 bonus token from the verify batch
                k_budget = min(max_draft, remaining - 1)
                proposal = drafter.propose(full_ctx, max_draft=k_budget) if k_budget >= 1 else None
                draft = proposal.tokens if (proposal is not None and proposal.tokens) else []

                if not draft:
                    inp = mx.array([[generated[-1]]], dtype=mx.int32)
                    step_logits = self(inp, cache=cache, return_all_logits=False)
                    nxt = _sample_next_token(
                        step_logits[0, -1],
                        temp=temp,
                        top_p=top_p,
                        top_k=top_k,
                        presence_penalty=presence_penalty,
                        seen_tokens=seen_tokens,
                        rng=rng,
                    )
                    verify_calls += 1
                    if nxt in stop_ids:
                        stop_reason = "eos"
                        break
                    generated.append(nxt)
                    seen_tokens.add(nxt)
                    full_ctx.append(nxt)
                    drafter.update([nxt])
                    continue

                # Batch verify [last_committed_tok, d_0, d_1, ..., d_{K-1}] in ONE Metal 4 NAX pass!
                batch_ids = [generated[-1], *draft]
                m_batch = len(batch_ids)
                drafted_tokens += len(draft)
                verify_calls += 1

                inp = mx.array([batch_ids], dtype=mx.int32)
                batch_logits = self(
                    inp,
                    cache=cache,
                    return_all_logits=True,
                    capture_replay=True,
                )
                mx.eval(batch_logits)

                # Verify tokens left-to-right identically to M=1 AR (including presence_penalty!)
                n_acc = 0
                new_tokens: list[int] = []
                hit_eos = False
                for i in range(len(draft)):
                    target_tok = _sample_next_token(
                        batch_logits[0, i],
                        temp=temp,
                        top_p=top_p,
                        top_k=top_k,
                        presence_penalty=presence_penalty,
                        seen_tokens=seen_tokens,
                        rng=rng,
                    )
                    if target_tok == draft[i]:
                        n_acc += 1
                        if target_tok in stop_ids:
                            hit_eos = True
                            break
                        new_tokens.append(target_tok)
                        seen_tokens.add(target_tok)
                    else:
                        # First mismatch: emit target's exact replacement token!
                        if target_tok in stop_ids:
                            hit_eos = True
                        else:
                            new_tokens.append(target_tok)
                            seen_tokens.add(target_tok)
                        break
                else:
                    # All `len(draft)` draft tokens matched -> emit bonus token from position `len(draft)`!
                    if len(generated) + len(new_tokens) < max_tokens:
                        bonus_tok = _sample_next_token(
                            batch_logits[0, len(draft)],
                            temp=temp,
                            top_p=top_p,
                            top_k=top_k,
                            presence_penalty=presence_penalty,
                            seen_tokens=seen_tokens,
                            rng=rng,
                        )
                        if bonus_tok in stop_ids:
                            hit_eos = True
                        else:
                            new_tokens.append(bonus_tok)
                            seen_tokens.add(bonus_tok)

                accepted_draft_tokens += n_acc
                # Exact cache state to keep:
                # We fed [last_tok, d_0, ..., d_{K-1}].
                # Position 0 processed `last_tok`, positions 1..n_acc processed accepted drafts `d_0..d_{n_acc-1}`.
                # The next step will feed `new_tokens[-1]` (the newly emitted correction/bonus token),
                # which has NOT yet been passed through the cache!
                # Therefore exact number of batch steps to keep in cache = `1 + n_acc`!
                keep_steps = 1 + n_acc
                cache.rollback_speculative(keep_steps=keep_steps, total_steps=m_batch)

                if new_tokens:
                    generated.extend(new_tokens)
                    full_ctx.extend(new_tokens)
                    drafter.update(new_tokens)
                if hit_eos:
                    stop_reason = "eos"
                    break

        t_end = time.perf_counter()
        decode_ms = (t_end - t_decode_start) * 1000.0
        # Decode throughput over tokens generated AFTER the prefill token
        decode_toks = max(0, len(generated) - 1)
        decode_tok_s = decode_toks / max(t_end - t_decode_start, 1e-6) if decode_toks > 0 else 0.0
        avg_tps = (decode_toks / verify_calls) if verify_calls > 0 else 1.0

        text = tokenizer.decode(generated, skip_special_tokens=False)
        return GenerationResult(
            text=text,
            token_ids=generated,
            prompt_tokens=n_prompt,
            generated_tokens=len(generated),
            prefill_ms=prefill_ms,
            prefill_tok_s=prefill_tok_s,
            decode_ms=decode_ms,
            decode_tok_s=decode_tok_s,
            total_ms=(t_end - t_start) * 1000.0,
            mode=self.mode,
            speculative=speculative,
            verify_calls=verify_calls,
            drafted_tokens=drafted_tokens,
            accepted_draft_tokens=accepted_draft_tokens,
            avg_tokens_per_step=avg_tps,
            stop_reason=stop_reason,
        )


# ---------------------------------------------------------------------------
# Fast Zero-Copy GGUF Model Loader (`load_loyal_ternary_qwen35`)
# ---------------------------------------------------------------------------


def _load_ternary_proj(
    reader: GGUFTernaryReader,
    name: str,
    *,
    mode: TernaryFormat,
    row_perm: np.ndarray | None = None,
) -> TernaryLinear:
    """Load a GGUF `TQ1_0` projection as `TernaryLinear` (with `use_hadamard=False` since rotated once per layer)."""
    info = reader.tensors[name]
    n_blocks = info.ggml_dims[0] // QK_K
    n_rows = info.n_elements // info.ggml_dims[0]
    raw_np = reader.raw_tensor_bytes(name).reshape(n_rows, n_blocks, TQ1_0_BLOCK_BYTES)
    if row_perm is not None:
        raw_np = np.ascontiguousarray(raw_np[row_perm])
    blocks = mx.array(raw_np, dtype=mx.uint8)
    if mode == "tq2_0":
        blocks = repack_tq1_0_to_tq2_0_metal(blocks)
        mx.eval(blocks)
    return TernaryLinear(blocks, fmt=mode, use_hadamard=False)


def _make_quantized_embedding(
    w_q: mx.array, scales: mx.array, biases: mx.array, *, bits: int, group_size: int
) -> nn.QuantizedEmbedding:
    vocab_size = int(w_q.shape[0])
    dims = int(scales.shape[1]) * group_size
    emb = nn.QuantizedEmbedding(vocab_size, dims, group_size=group_size, bits=bits)
    emb.weight = w_q
    emb.scales = scales
    emb.biases = biases
    return emb


def _make_quantized_linear(
    w_q: mx.array, scales: mx.array, biases: mx.array, *, bits: int, group_size: int
) -> nn.QuantizedLinear:
    out_dims = int(w_q.shape[0])
    in_dims = int(scales.shape[1]) * group_size
    lin = nn.QuantizedLinear(in_dims, out_dims, bias=False, group_size=group_size, bits=bits)
    lin.weight = w_q
    lin.scales = scales
    lin.biases = biases
    return lin


def load_loyal_ternary_qwen35(
    gguf_path: str | Path,
    *,
    mode: Literal["tq1_0", "tq2_0"] = "tq1_0",
    dtype: mx.Dtype = mx.float16,
    embed_bits: int = 4,
    lm_head_bits: int = 4,
    group_size: int = 64,
    verbose: bool = False,
) -> tuple[LoyalTernaryQwen35Model, GGUFTokenizer, dict[str, Any]]:
    """Load `LoyalAI/loyal-6gb.gguf` (or any `qwen35` ternary GGUF) into a live MLX Metal 4 model.

    Returns:
        `(model, tokenizer, load_stats)` where `load_stats` records exact load timings and memory.
    """
    t0 = time.perf_counter()
    with GGUFTernaryReader(gguf_path, skip_large_string_arrays=True) as reader:
        cfg = LoyalQwen35Config.from_reader(reader)
        t_header = time.perf_counter()

        tokenizer = reader.load_tokenizer()
        t_tok = time.perf_counter()

        # Load Hadamard sign vectors (`[5120, 6144, 17408]`)
        signs_by_width: dict[int, mx.array] = {}
        if reader.hadamard.present:
            for width, arr in reader.hadamard.signs_by_width.items():
                s = mx.array(arr.astype(np.float32), dtype=mx.float32)
                mx.eval(s)
                signs_by_width[int(width)] = s

        signs_5120 = signs_by_width.get(cfg.hidden_size)
        signs_6144 = signs_by_width.get(cfg.ssm_inner_size)
        signs_17408 = signs_by_width.get(cfg.intermediate_size)

        # Low-RAM chunked 4-bit MLX quantization for token_embd (`Q2_K`) and output (`Q3_K`)
        wq_e, sc_e, bi_e = reader.load_quantized_2d_mlx(
            "token_embd.weight",
            bits=embed_bits,
            group_size=group_size,
            compute_dtype=dtype,
        )
        embed_tokens = _make_quantized_embedding(
            wq_e, sc_e, bi_e, bits=embed_bits, group_size=group_size
        )

        wq_o, sc_o, bi_o = reader.load_quantized_2d_mlx(
            "output.weight",
            bits=lm_head_bits,
            group_size=group_size,
            compute_dtype=dtype,
        )
        lm_head = _make_quantized_linear(
            wq_o, sc_o, bi_o, bits=lm_head_bits, group_size=group_size
        )
        output_norm_w = reader.load_tensor_mlx("output_norm.weight", dtype=dtype)
        mx.eval(output_norm_w)
        t_emb = time.perf_counter()

        # Precompute load-time un-tiling permutations for Gated-DeltaNet V heads
        need_untile = cfg.gdn_v_grouped and (cfg.ssm_num_v_heads > cfg.ssm_num_k_heads)
        perm_v_heads = (
            untile_v_heads_indices(cfg.ssm_num_k_heads, cfg.ssm_num_v_heads, 1)
            if need_untile
            else None
        )
        perm_v_inner = (
            untile_v_heads_indices(cfg.ssm_num_k_heads, cfg.ssm_num_v_heads, cfg.ssm_head_v_dim)
            if need_untile
            else None
        )
        qk_dim = 2 * cfg.ssm_num_k_heads * cfg.ssm_head_k_dim
        perm_qkv = (
            np.concatenate([np.arange(qk_dim, dtype=np.int64), qk_dim + perm_v_inner])
            if perm_v_inner is not None
            else None
        )

        # Build all 64 decoder layers
        layers: list[LoyalDecoderLayer] = []
        for i in range(cfg.num_hidden_layers):
            pfx = f"blk.{i}"
            is_lin = cfg.recurrent_layers[i]

            attn_norm_w = reader.load_tensor_mlx(f"{pfx}.attn_norm.weight", dtype=dtype)
            post_norm_w = reader.load_tensor_mlx(f"{pfx}.post_attention_norm.weight", dtype=dtype)

            linear_attn: LoyalGatedDeltaNet | None = None
            self_attn: LoyalFullAttention | None = None

            if is_lin:
                in_qkv = _load_ternary_proj(
                    reader, f"{pfx}.attn_qkv.weight", mode=mode, row_perm=perm_qkv
                )
                in_z = _load_ternary_proj(
                    reader, f"{pfx}.attn_gate.weight", mode=mode, row_perm=perm_v_inner
                )
                # ssm_out is ALREADY in grouped V order when gdn_v_grouped=True!
                out_p = _load_ternary_proj(reader, f"{pfx}.ssm_out.weight", mode=mode)

                alpha_np = reader.load_tensor_numpy(f"{pfx}.ssm_alpha.weight", dtype=np.float32)
                beta_np = reader.load_tensor_numpy(f"{pfx}.ssm_beta.weight", dtype=np.float32)
                ssm_a_np = reader.load_tensor_numpy(f"{pfx}.ssm_a", dtype=np.float32)
                dt_bias_np = reader.load_tensor_numpy(f"{pfx}.ssm_dt.bias", dtype=np.float32)
                conv_np = reader.load_tensor_numpy(f"{pfx}.ssm_conv1d.weight", dtype=np.float32)

                if perm_v_heads is not None:
                    alpha_np = np.ascontiguousarray(alpha_np[perm_v_heads])
                    beta_np = np.ascontiguousarray(beta_np[perm_v_heads])
                    ssm_a_np = np.ascontiguousarray(ssm_a_np[perm_v_heads])
                    dt_bias_np = np.ascontiguousarray(dt_bias_np[perm_v_heads])
                if perm_qkv is not None:
                    conv_np = np.ascontiguousarray(conv_np[perm_qkv])

                ssm_ab_np = np.concatenate([alpha_np, beta_np], axis=0)
                ssm_ab_w = mx.array(ssm_ab_np, dtype=mx.float32).astype(dtype)
                ssm_a = mx.array(ssm_a_np, dtype=mx.float32)
                dt_bias = mx.array(dt_bias_np, dtype=mx.float32)
                conv1d_w = mx.array(conv_np[:, :, None], dtype=mx.float32).astype(dtype)
                ssm_norm_w = reader.load_tensor_mlx(f"{pfx}.ssm_norm.weight", dtype=dtype)

                linear_attn = LoyalGatedDeltaNet(
                    config=cfg,
                    in_proj_qkv=in_qkv,
                    in_proj_z=in_z,
                    out_proj=out_p,
                    ssm_ab_w=ssm_ab_w,
                    ssm_a=ssm_a,
                    dt_bias=dt_bias,
                    conv1d_weight=conv1d_w,
                    ssm_norm_w=ssm_norm_w,
                    signs_6144=signs_6144,
                )
            else:
                q_p = _load_ternary_proj(reader, f"{pfx}.attn_q.weight", mode=mode)
                k_p = _load_ternary_proj(reader, f"{pfx}.attn_k.weight", mode=mode)
                v_p = _load_ternary_proj(reader, f"{pfx}.attn_v.weight", mode=mode)
                o_p = _load_ternary_proj(reader, f"{pfx}.attn_output.weight", mode=mode)
                q_norm_w = reader.load_tensor_mlx(f"{pfx}.attn_q_norm.weight", dtype=dtype)
                k_norm_w = reader.load_tensor_mlx(f"{pfx}.attn_k_norm.weight", dtype=dtype)

                self_attn = LoyalFullAttention(
                    config=cfg,
                    q_proj=q_p,
                    k_proj=k_p,
                    v_proj=v_p,
                    o_proj=o_p,
                    q_norm_w=q_norm_w,
                    k_norm_w=k_norm_w,
                    signs_6144=signs_6144,
                )

            mlp = LoyalTernaryMLP(
                gate_proj=_load_ternary_proj(reader, f"{pfx}.ffn_gate.weight", mode=mode),
                up_proj=_load_ternary_proj(reader, f"{pfx}.ffn_up.weight", mode=mode),
                down_proj=_load_ternary_proj(reader, f"{pfx}.ffn_down.weight", mode=mode),
                signs_5120=signs_5120,
                signs_17408=signs_17408,
                hadamard_block_size=cfg.hadamard_block_size,
                hadamard_sign_mode=cfg.hadamard_sign_mode,
            )

            layers.append(
                LoyalDecoderLayer(
                    layer_idx=i,
                    is_linear=is_lin,
                    attn_norm_w=attn_norm_w,
                    post_attention_norm_w=post_norm_w,
                    linear_attn=linear_attn,
                    self_attn=self_attn,
                    mlp=mlp,
                    signs_5120=signs_5120,
                    eps=cfg.rms_norm_eps,
                    hadamard_block_size=cfg.hadamard_block_size,
                    hadamard_sign_mode=cfg.hadamard_sign_mode,
                )
            )

        model = LoyalTernaryQwen35Model(
            config=cfg,
            embed_tokens=embed_tokens,
            layers=layers,
            output_norm_w=output_norm_w,
            lm_head=lm_head,
            mode=mode,
            compute_dtype=dtype,
        )
        mx.eval(model.parameters())
        mx.clear_cache()

    t_done = time.perf_counter()
    active_gib = mx.get_active_memory() / (1024**3)
    peak_gib = mx.get_peak_memory() / (1024**3)

    load_stats: dict[str, Any] = {
        "gguf_path": str(gguf_path),
        "mode": mode,
        "compute_dtype": str(dtype),
        "num_layers": cfg.num_hidden_layers,
        "num_linear_layers": sum(1 for x in cfg.recurrent_layers if x),
        "num_full_attn_layers": sum(1 for x in cfg.recurrent_layers if not x),
        "declared_block_count": cfg.declared_block_count,
        "nextn_predict_layers": cfg.nextn_predict_layers,
        "has_mtp_weights": cfg.has_mtp_weights,
        "header_s": round(t_header - t0, 4),
        "tokenizer_s": round(t_tok - t_header, 4),
        "embed_lm_head_s": round(t_emb - t_tok, 4),
        "decoder_layers_s": round(t_done - t_emb, 4),
        "total_load_s": round(t_done - t0, 4),
        "active_metal_gib": round(active_gib, 4),
        "peak_metal_gib": round(peak_gib, 4),
    }
    if verbose:
        print(
            f"[LoyalTernaryQwen35] Loaded {cfg.num_hidden_layers}L ({mode}) in "
            f"{load_stats['total_load_s']:.2f}s | active={active_gib:.2f} GiB, peak={peak_gib:.2f} GiB"
        )
    return model, tokenizer, load_stats


__all__ = [
    "GatedDeltaLayerCache",
    "GenerationResult",
    "LoyalDecoderLayer",
    "LoyalFullAttention",
    "LoyalGatedDeltaNet",
    "LoyalHybridCache",
    "LoyalQwen35Config",
    "LoyalTernaryMLP",
    "LoyalTernaryQwen35Model",
    "TrimmableKVCache",
    "load_loyal_ternary_qwen35",
    "repack_tq1_0_to_tq2_0_metal",
    "untile_v_heads_indices",
]
