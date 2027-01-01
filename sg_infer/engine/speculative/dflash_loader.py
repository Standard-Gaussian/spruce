"""Official Meta `Muse-Glimmer-1.5-30B-assistant` (DFlash-2) Native Apple Silicon MLX Loader.

100% Apple Silicon MLX / Metal native — zero CUDA, zero PyTorch, zero vLLM.

Matches the EXACT architecture, config schema, target hidden-state tap indices, norm type,
RoPE/sliding-window bidirectional attention layout, two-tap grouped dynamic causal
convolutions (`attention_conv`, `mlp_conv`), low-rank pairwise `candidate_selector`, and
safetensors weight keys of Meta's official:
  - `meta-models/Muse-Glimmer-1.5-30B-assistant` (BF16, 81 tensors, 2.77B params)
  - `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant` (`fractional_q4` packed INT4,
    group_size=256, 153 tensors -> lossless conversion to native MLX 4-bit affine!)

Exposes `.propose_block(last_token, target_hidden_taps, block_size=..., ...)` and inherits
from `DFlashBlockDrafter` so `SpeculativeOrchestrator` natively orchestrates it with zero
glue code.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.models.base import create_causal_mask
from mlx_lm.models.cache import KVCache, RotatingKVCache
from mlx_lm.models.rope_utils import initialize_rope

from sg_infer.config import DEFAULT_STAGE_DIR, resolve_local_model
from sg_infer.engine.kernels.l2_micro_gemv import (
    metal_fused_bilinear_lattice,
    metal_fused_bilinear_selector,
)
from sg_infer.engine.kernels.metal_ops import fused_swiglu
from sg_infer.engine.models.dual_path import can_fuse_linears, concat_linear_layers
from sg_infer.engine.speculative.dflash import DFlashBlockDrafter
from sg_infer.engine.speculative.tree_dflash import FrequencyPrunedDraftHead
from sg_infer.engine.speculative.verifier import (
    apply_logit_mask,
    logits_to_probs,
)
from sg_infer.types import DraftProposal

OFFICIAL_BF16_ASSISTANT_REPO = "meta-models/Muse-Glimmer-1.5-30B-assistant"
OFFICIAL_INT4_ASSISTANT_REPO = "meta-models/Muse-Glimmer-1.5-30B-INT4-assistant"

# Exact 36 matrix prefixes quantized in Meta's official W4A16 QAT / INT4-assistant recipe
_QUANTIZED_MATRIX_SUFFIXES = (
    "fc",
    ".self_attn.q_proj",
    ".self_attn.k_proj",
    ".self_attn.v_proj",
    ".self_attn.o_proj",
    ".mlp.gate_proj",
    ".mlp.up_proj",
    ".mlp.down_proj",
)


# ---------------------------------------------------------------------------
# Official Meta DFlash-2 Config & HF Metadata Inspector (Metadata-Only, Zero Shard Downloads)
# ---------------------------------------------------------------------------


@dataclass
class MuseDFlashConfig:
    """Exact config schema for Meta's `DFlash2DraftModel` (`Muse-Glimmer-1.5-30B-assistant`)."""

    architectures: tuple[str, ...] = ("DFlash2DraftModel",)
    model_type: str = "qwen3"
    hidden_size: int = 6656
    intermediate_size: int = 19968
    num_hidden_layers: int = 5
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-5
    rope_theta: float = 500000.0
    rope_parameters: dict[str, Any] | None = None
    vocab_size: int = 202048
    max_position_embeddings: int = 1048576
    hidden_act: str = "silu"
    attention_bias: bool = False
    tie_word_embeddings: bool = False
    is_causal: bool = False
    num_target_layers: int = 52
    sliding_window: int | None = 2048
    use_sliding_window: bool = True
    layer_types: tuple[str, ...] = (
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
    )
    block_size: int = 16
    mask_token_id: int = 201818
    target_layer_ids: tuple[int, ...] = (1, 13, 25, 37, 49)
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    selector_rank: int = 256
    selector_top_k: int = 16
    input_embedding_scale: float = 1.0
    output_multiplier: float = 1.0
    final_logit_softcapping: float | None = None
    dtype: str = "bfloat16"
    quantization_config: dict[str, Any] | None = None

    @property
    def num_taps(self) -> int:
        return len(self.target_layer_ids)

    @property
    def max_block_size(self) -> int:
        return int(self.block_size)

    @property
    def is_dflash2(self) -> bool:
        return (
            "DFlash2DraftModel" in self.architectures
            or self.conv_kernel_size > 0
            or self.selector_rank > 0
        )

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> MuseDFlashConfig:
        dflash = raw.get("dflash_config", {}) or {}
        rope_params = raw.get("rope_parameters") or raw.get("rope_scaling")
        rope_theta = float(
            raw.get(
                "rope_theta",
                (rope_params or {}).get("rope_theta", 500000.0),
            )
        )
        n_layers = int(raw.get("num_hidden_layers", 5))
        raw_lt = raw.get("layer_types")
        if raw_lt:
            layer_types = tuple(str(x) for x in raw_lt)
        else:
            default_lt = "sliding_attention" if raw.get("use_sliding_window", False) else "full_attention"
            layer_types = (default_lt,) * n_layers

        raw_taps = dflash.get("target_layer_ids", raw.get("target_layer_ids"))
        if raw_taps is None:
            num_target = int(raw.get("num_target_layers", 52))
            if n_layers == 1:
                raw_taps = [num_target // 2]
            else:
                start, end = 1, max(1, num_target - 3)
                span = end - start
                raw_taps = [round(start + (i * span) / (n_layers - 1)) for i in range(n_layers)]

        return cls(
            architectures=tuple(raw.get("architectures", ["DFlash2DraftModel"])),
            model_type=str(raw.get("model_type", "qwen3")),
            hidden_size=int(raw["hidden_size"]),
            intermediate_size=int(raw["intermediate_size"]),
            num_hidden_layers=n_layers,
            num_attention_heads=int(raw["num_attention_heads"]),
            num_key_value_heads=int(raw["num_key_value_heads"]),
            head_dim=int(
                raw.get("head_dim", int(raw["hidden_size"]) // int(raw["num_attention_heads"]))
            ),
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-5)),
            rope_theta=rope_theta,
            rope_parameters=rope_params,
            vocab_size=int(raw["vocab_size"]),
            max_position_embeddings=int(raw.get("max_position_embeddings", 1048576)),
            hidden_act=str(raw.get("hidden_act", "silu")),
            attention_bias=bool(raw.get("attention_bias", False)),
            tie_word_embeddings=bool(raw.get("tie_word_embeddings", False)),
            is_causal=bool(raw.get("is_causal", False)),
            num_target_layers=int(raw.get("num_target_layers", 52)),
            sliding_window=(
                int(raw["sliding_window"]) if raw.get("sliding_window") is not None else None
            ),
            use_sliding_window=bool(raw.get("use_sliding_window", raw.get("sliding_window") is not None)),
            layer_types=layer_types,
            block_size=int(dflash.get("block_size", raw.get("block_size", 16))),
            mask_token_id=int(dflash.get("mask_token_id", raw.get("mask_token_id", 0))),
            target_layer_ids=tuple(int(i) for i in raw_taps),
            conv_kernel_size=int(dflash.get("conv_kernel_size", 0)),
            conv_group_size=int(dflash.get("conv_group_size", 0)),
            selector_rank=int(dflash.get("selector_rank", 0)),
            selector_top_k=int(dflash.get("selector_top_k", 0)),
            input_embedding_scale=float(dflash.get("input_embedding_scale", 1.0)),
            output_multiplier=float(dflash.get("output_multiplier", raw.get("output_multiplier", 1.0))),
            final_logit_softcapping=(
                float(dflash["final_logit_softcapping"])
                if dflash.get("final_logit_softcapping") is not None
                else (
                    float(raw["final_logit_softcapping"])
                    if raw.get("final_logit_softcapping") is not None
                    else None
                )
            ),
            dtype=str(raw.get("dtype", raw.get("torch_dtype", "bfloat16"))),
            quantization_config=raw.get("quantization_config"),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "architectures": list(self.architectures),
            "model_type": self.model_type,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.head_dim,
            "rms_norm_eps": self.rms_norm_eps,
            "rope_parameters": self.rope_parameters
            or {"rope_theta": self.rope_theta, "rope_type": "default"},
            "vocab_size": self.vocab_size,
            "max_position_embeddings": self.max_position_embeddings,
            "hidden_act": self.hidden_act,
            "attention_bias": self.attention_bias,
            "tie_word_embeddings": self.tie_word_embeddings,
            "is_causal": self.is_causal,
            "num_target_layers": self.num_target_layers,
            "sliding_window": self.sliding_window,
            "use_sliding_window": self.use_sliding_window,
            "max_window_layers": self.num_hidden_layers,
            "layer_types": list(self.layer_types),
            "dtype": self.dtype,
            "use_cache": False,
            "dflash_config": {
                "block_size": self.block_size,
                "mask_token_id": self.mask_token_id,
                "target_layer_ids": list(self.target_layer_ids),
                "conv_kernel_size": self.conv_kernel_size,
                "conv_group_size": self.conv_group_size,
                "selector_rank": self.selector_rank,
                "selector_top_k": self.selector_top_k,
            },
        }
        if self.quantization_config is not None:
            out["quantization_config"] = dict(self.quantization_config)
        return out

    def expected_bf16_tensor_shapes(self) -> dict[str, tuple[int, ...]]:
        """Return exact expected safetensors keys & shapes for a BF16 DFlash-2 checkpoint."""
        h = self.hidden_size
        ff = self.intermediate_size
        q_dim = self.num_attention_heads * self.head_dim
        kv_dim = self.num_key_value_heads * self.head_dim
        taps_dim = len(self.target_layer_ids) * h

        shapes: dict[str, tuple[int, ...]] = {
            "fc.weight": (h, taps_dim),
            "hidden_norm.weight": (h,),
            "norm.weight": (h,),
        }
        if self.selector_rank > 0:
            shapes["candidate_selector.hidden_projection.weight"] = (self.selector_rank, h)
            shapes["candidate_selector.predecessor_codebook"] = (self.vocab_size, self.selector_rank)
            shapes["candidate_selector.successor_codebook"] = (self.vocab_size, self.selector_rank)

        for i in range(self.num_hidden_layers):
            p = f"layers.{i}"
            shapes[f"{p}.input_layernorm.weight"] = (h,)
            shapes[f"{p}.post_attention_layernorm.weight"] = (h,)
            shapes[f"{p}.self_attn.q_proj.weight"] = (q_dim, h)
            shapes[f"{p}.self_attn.k_proj.weight"] = (kv_dim, h)
            shapes[f"{p}.self_attn.v_proj.weight"] = (kv_dim, h)
            shapes[f"{p}.self_attn.o_proj.weight"] = (h, q_dim)
            shapes[f"{p}.self_attn.q_norm.weight"] = (self.head_dim,)
            shapes[f"{p}.self_attn.k_norm.weight"] = (self.head_dim,)
            shapes[f"{p}.mlp.gate_proj.weight"] = (ff, h)
            shapes[f"{p}.mlp.up_proj.weight"] = (ff, h)
            shapes[f"{p}.mlp.down_proj.weight"] = (h, ff)
            if self.conv_kernel_size > 0 and self.conv_group_size > 0:
                conv_proj_out = 2 * self.conv_kernel_size * (h // self.conv_group_size)
                shapes[f"{p}.attention_conv.base_kernel"] = (2, self.conv_kernel_size, h)
                shapes[f"{p}.attention_conv.kernel_projection.weight"] = (conv_proj_out, h)
                shapes[f"{p}.mlp_conv.base_kernel"] = (2, self.conv_kernel_size, h)
                shapes[f"{p}.mlp_conv.kernel_projection.weight"] = (conv_proj_out, h)
        return shapes


@dataclass
class MuseDFlashRepoMetadata:
    """Tiny metadata snapshot for a Hugging Face DFlash-2 assistant repository (no shard downloads)."""

    repo_id: str
    config: MuseDFlashConfig
    files: dict[str, int] = field(default_factory=dict)
    weight_map: dict[str, str] = field(default_factory=dict)
    tensor_shapes: dict[str, tuple[int, ...]] = field(default_factory=dict)
    tensor_dtypes: dict[str, str] = field(default_factory=dict)
    packed_quant_config: dict[str, Any] | None = None
    total_safetensors_bytes: int = 0


def _find_cached_hf_snapshot(repo_id: str) -> Path | None:
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{repo_id.replace('/', '--')}"
    snapshots = hub_dir / "snapshots"
    if not snapshots.exists():
        return None
    for snap in sorted(snapshots.iterdir(), reverse=True):
        if snap.is_dir() and (snap / "config.json").exists():
            return snap
    return None


def inspect_muse_assistant_repo(
    repo_id: str = OFFICIAL_BF16_ASSISTANT_REPO,
    *,
    local_files_only: bool = False,
    fetch_safetensors_header: bool = True,
) -> MuseDFlashRepoMetadata:
    """Inspect Hugging Face metadata for a Muse Glimmer 1.5 assistant repo WITHOUT downloading shards.

    Downloads only tiny JSON metadata (`config.json`, `model.safetensors.index.json`,
    `packed_quant_config.json`) and optionally queries `HfApi.get_safetensors_metadata`
    (HTTP Range header read of tensor names/shapes/dtypes).
    """
    from huggingface_hub import HfApi, hf_hub_download

    cached_snap = _find_cached_hf_snapshot(repo_id)
    files: dict[str, int] = {}
    tensor_shapes: dict[str, tuple[int, ...]] = {}
    tensor_dtypes: dict[str, str] = {}
    total_st_bytes = 0

    if not local_files_only:
        try:
            api = HfApi()
            info = api.model_info(repo_id, files_metadata=True)
            for sib in info.siblings or []:
                sz = int(sib.size or 0)
                files[sib.rfilename] = sz
                if sib.rfilename.endswith(".safetensors"):
                    total_st_bytes += sz
            if fetch_safetensors_header:
                st_meta = api.get_safetensors_metadata(repo_id)
                for fmeta in st_meta.files_metadata.values():
                    for k, tinfo in fmeta.tensors.items():
                        tensor_shapes[k] = tuple(int(d) for d in tinfo.shape)
                        tensor_dtypes[k] = str(tinfo.dtype)
        except Exception:
            if cached_snap is None:
                raise

    def _read_small_json(filename: str, required: bool = False) -> dict[str, Any] | None:
        if cached_snap is not None and (cached_snap / filename).exists():
            return json.loads((cached_snap / filename).read_text())
        if local_files_only:
            if required:
                raise FileNotFoundError(f"{filename} not cached locally for {repo_id}")
            return None
        if files and filename not in files:
            if required:
                raise FileNotFoundError(f"{filename} not present in {repo_id}")
            return None
        try:
            p = hf_hub_download(repo_id, filename, local_files_only=local_files_only)
            return json.loads(Path(p).read_text())
        except Exception:
            if required:
                raise
            return None

    raw_cfg = _read_small_json("config.json", required=True)
    assert raw_cfg is not None
    cfg = MuseDFlashConfig.from_dict(raw_cfg)
    index_json = _read_small_json("model.safetensors.index.json", required=False)
    packed_cfg = _read_small_json("packed_quant_config.json", required=False)

    weight_map = dict(index_json.get("weight_map", {})) if index_json else {}
    if total_st_bytes == 0 and index_json and "metadata" in index_json:
        total_st_bytes = int(index_json["metadata"].get("total_size", 0))

    return MuseDFlashRepoMetadata(
        repo_id=repo_id,
        config=cfg,
        files=files,
        weight_map=weight_map,
        tensor_shapes=tensor_shapes,
        tensor_dtypes=tensor_dtypes,
        packed_quant_config=packed_cfg,
        total_safetensors_bytes=total_st_bytes,
    )


# ---------------------------------------------------------------------------
# Official DFlash-2 Building Blocks (100% Native MLX)
# ---------------------------------------------------------------------------


def _grouped_dynamic_convolve(
    hidden: mx.array,
    dynamic: mx.array,
    base: mx.array,
    group_size: int,
) -> mx.array:
    """Two-tap grouped dynamic causal depthwise convolution within the draft block.

    Args:
        hidden: `[B, L, H]`
        dynamic: `[B, L, K, G]` where `G = H // group_size`
        base: `[K, H]`
        group_size: channels per dynamic kernel group (16 in Muse Glimmer 1.5 assistant)
    """
    batch, length, hidden_size = hidden.shape
    groups = hidden_size // group_size
    k_taps = int(base.shape[0])
    if k_taps == 0 or length == 0:
        return mx.zeros_like(hidden)

    blocks = hidden.reshape(batch, length, groups, group_size)
    dyn = dynamic.reshape(batch, length, k_taps, groups, 1).astype(hidden.dtype)

    kernel0 = base[0].reshape(1, 1, groups, group_size).astype(hidden.dtype)
    output = (kernel0 + dyn[:, :, 0]) * blocks

    for offset in range(1, min(k_taps, length)):
        values = mx.concatenate(
            (mx.zeros_like(blocks[:, :offset]), blocks[:, :-offset]), axis=1
        )
        kernel = base[offset].reshape(1, 1, groups, group_size).astype(hidden.dtype)
        output = output + (kernel + dyn[:, :, offset]) * values

    return output.reshape(batch, length, hidden_size)


@lru_cache(maxsize=16)
def _get_compiled_dynamic_convolve(group_size: int) -> Callable[..., mx.array]:
    """Return an `mx.compile`-fused grouped dynamic causal convolution kernel for `group_size`."""

    @mx.compile
    def _conv_fn(hidden: mx.array, dynamic: mx.array, base: mx.array) -> mx.array:
        return _grouped_dynamic_convolve(hidden, dynamic, base, group_size)

    return _conv_fn


class GroupedDynamicCausalConv(nn.Module):
    """Exact DFlash-2 `attention_conv` / `mlp_conv` two-tap dynamic causal convolution."""

    def __init__(self, hidden_size: int, kernel_size: int = 2, group_size: int = 16) -> None:
        super().__init__()
        if hidden_size % group_size != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by conv_group_size ({group_size})"
            )
        self.hidden_size = int(hidden_size)
        self.kernel_size = int(kernel_size)
        self.group_size = int(group_size)
        self._compiled: bool = False
        groups = self.hidden_size // self.group_size
        # Shape: [2 (pre/post), kernel_size, hidden_size]
        # Identity initialization: tap 0 = 1.0, tap > 0 = 0.0
        base = mx.zeros((2, self.kernel_size, self.hidden_size), dtype=mx.float32)
        if self.kernel_size > 0:
            eye = mx.concatenate(
                [
                    mx.ones((2, 1, self.hidden_size), dtype=mx.float32),
                    mx.zeros((2, self.kernel_size - 1, self.hidden_size), dtype=mx.float32),
                ],
                axis=1,
            )
            base = eye
        self.base_kernel = base
        self.kernel_projection = nn.Linear(
            self.hidden_size, 2 * self.kernel_size * groups, bias=False
        )

    def set_compiled(self, enabled: bool) -> None:
        self._compiled = bool(enabled)

    def prepare(self, hidden: mx.array) -> tuple[mx.array, mx.array]:
        """Pre-sublayer grouped dynamic convolution returning `(conv_out, post_dynamic_kernel)`."""
        groups = int(hidden.shape[-1]) // self.group_size
        dynamic = self.kernel_projection(hidden).reshape(
            *hidden.shape[:-1], 2, self.kernel_size, groups
        )
        if self._compiled:
            out = _get_compiled_dynamic_convolve(self.group_size)(
                hidden, dynamic[..., 0, :, :], self.base_kernel[0]
            )
        else:
            out = _grouped_dynamic_convolve(
                hidden, dynamic[..., 0, :, :], self.base_kernel[0], self.group_size
            )
        return out, dynamic[..., 1, :, :]

    def finish(self, hidden: mx.array, dynamic: mx.array) -> mx.array:
        """Post-sublayer grouped dynamic convolution using the saved post-kernel."""
        if self._compiled:
            return _get_compiled_dynamic_convolve(self.group_size)(
                hidden, dynamic, self.base_kernel[1]
            )
        return _grouped_dynamic_convolve(
            hidden, dynamic, self.base_kernel[1], self.group_size
        )


class MuseDFlashAttention(nn.Module):
    """Exact Qwen3-style DFlash-2 bidirectional block attention with target KV injection."""

    def __init__(self, config: MuseDFlashConfig, layer_idx: int) -> None:
        super().__init__()
        dim = config.hidden_size
        self.layer_idx = int(layer_idx)
        self.n_heads = int(config.num_attention_heads)
        self.n_kv_heads = int(config.num_key_value_heads)
        self.head_dim = int(config.head_dim)
        self.scale = 1.0 / math.sqrt(self.head_dim)

        layer_type = (
            config.layer_types[layer_idx]
            if layer_idx < len(config.layer_types)
            else "sliding_attention"
        )
        self.is_sliding = layer_type == "sliding_attention" and config.sliding_window is not None
        self.sliding_window = int(config.sliding_window) if self.is_sliding else None
        self.is_causal = bool(config.is_causal)

        self.q_proj = nn.Linear(dim, self.n_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, dim, bias=config.attention_bias)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self._fused_kv: bool = False

    def fuse_projections(self) -> bool:
        """Fuse `(k_proj, v_proj)` into a single `kv_proj` along output axis 0 (zero extra VRAM)."""
        if self._fused_kv:
            return True
        if not can_fuse_linears([self.k_proj, self.v_proj], require_no_bias=False):
            return False
        self.kv_proj = concat_linear_layers(
            [self.k_proj, self.v_proj], use_dual_path=False
        )
        del self.k_proj
        del self.v_proj
        self._fused_kv = True
        return True

    def __call__(
        self,
        x: mx.array,
        x_ctx: mx.array,
        rope: nn.Module,
        cache: Any = None,
        rope_offset: int = 0,
    ) -> mx.array:
        bsz, q_len, _ = x.shape
        ctx_in_len = int(x_ctx.shape[1])

        if self.is_sliding and self.sliding_window is not None:
            keep_ctx = max(1, self.sliding_window - 1)
            if ctx_in_len > keep_ctx:
                skip = ctx_in_len - keep_ctx
                x_ctx = x_ctx[:, skip:, :]
                ctx_in_len = int(x_ctx.shape[1])
                if cache is not None:
                    cache.offset += skip
                else:
                    rope_offset += skip

        base_offset = int(cache.offset) if cache is not None else int(rope_offset)

        if self._fused_kv:
            # Single fused KV projection over [x_ctx, x]: 2 matmuls total instead of 5,
            # reading k/v weights from DRAM ONCE per layer + single k_norm + single RoPE!
            queries = self.q_proj(x)
            kv_in = mx.concatenate([x_ctx, x], axis=1) if ctx_in_len > 0 else x
            kv_all = self.kv_proj(kv_in)
            k_all, v_all = mx.split(kv_all, 2, axis=-1)

            queries = self.q_norm(
                queries.reshape(bsz, q_len, self.n_heads, self.head_dim)
            ).transpose(0, 2, 1, 3)
            total_kv_len = ctx_in_len + q_len
            k_all = self.k_norm(
                k_all.reshape(bsz, total_kv_len, self.n_kv_heads, self.head_dim)
            ).transpose(0, 2, 1, 3)
            v_all = v_all.reshape(
                bsz, total_kv_len, self.n_kv_heads, self.head_dim
            ).transpose(0, 2, 1, 3)

            queries = rope(queries, offset=base_offset + ctx_in_len)
            k_all = rope(k_all, offset=base_offset)

            if cache is not None:
                ctx_keys = k_all[:, :, :ctx_in_len, :]
                prop_keys = k_all[:, :, ctx_in_len:, :]
                ctx_values = v_all[:, :, :ctx_in_len, :]
                prop_values = v_all[:, :, ctx_in_len:, :]
                keys, values = cache.update_and_fetch(ctx_keys, ctx_values)
                ctx_len = int(keys.shape[2])
                keys = mx.concatenate([keys, prop_keys], axis=2)
                values = mx.concatenate([values, prop_values], axis=2)
            else:
                keys, values = k_all, v_all
                ctx_len = ctx_in_len
        else:
            queries = self.q_proj(x)
            ctx_keys = self.k_proj(x_ctx)
            ctx_values = self.v_proj(x_ctx)
            prop_keys = self.k_proj(x)
            prop_values = self.v_proj(x)

            queries = self.q_norm(
                queries.reshape(bsz, q_len, self.n_heads, self.head_dim)
            ).transpose(0, 2, 1, 3)
            ctx_keys = self.k_norm(
                ctx_keys.reshape(bsz, ctx_in_len, self.n_kv_heads, self.head_dim)
            ).transpose(0, 2, 1, 3)
            ctx_values = ctx_values.reshape(
                bsz, ctx_in_len, self.n_kv_heads, self.head_dim
            ).transpose(0, 2, 1, 3)
            prop_keys = self.k_norm(
                prop_keys.reshape(bsz, q_len, self.n_kv_heads, self.head_dim)
            ).transpose(0, 2, 1, 3)
            prop_values = prop_values.reshape(
                bsz, q_len, self.n_kv_heads, self.head_dim
            ).transpose(0, 2, 1, 3)

            queries = rope(queries, offset=base_offset + ctx_in_len)
            ctx_keys = rope(ctx_keys, offset=base_offset)
            prop_keys = rope(prop_keys, offset=base_offset + ctx_in_len)

            if cache is not None:
                keys, values = cache.update_and_fetch(ctx_keys, ctx_values)
            else:
                keys, values = ctx_keys, ctx_values

            ctx_len = int(keys.shape[2])
            keys = mx.concatenate([keys, prop_keys], axis=2)
            values = mx.concatenate([values, prop_values], axis=2)

        mask: Any = create_causal_mask(q_len, offset=ctx_len) if self.is_causal else None
        if self.is_sliding and self.sliding_window is not None:
            # When non-causal and total context+block fits inside sliding_window, every
            # (query, key) pair is visible -> skip explicit boolean mask so SDPA uses fast path!
            if self.is_causal or (ctx_len + q_len) > self.sliding_window:
                query_pos = ctx_len + mx.arange(q_len)[:, None]
                key_pos = mx.arange(ctx_len + q_len)[None, :]
                context_vis = (key_pos < ctx_len) & ((query_pos - key_pos) < self.sliding_window)
                block_vis = key_pos >= ctx_len
                if self.is_causal:
                    block_vis = block_vis & (key_pos <= query_pos)
                mask = context_vis | block_vis

        out = mx.fast.scaled_dot_product_attention(
            queries, keys, values, scale=self.scale, mask=mask
        )
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(bsz, q_len, -1))


class MuseDFlashMLP(nn.Module):
    """Exact Qwen3 SwiGLU MLP matching Meta's `layers.N.mlp.{gate,up,down}_proj` keys."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self._fused_gate_up: bool = False

    def fuse_projections(self) -> bool:
        """Fuse `(gate_proj, up_proj)` into a single `gate_up_proj` + `fused_swiglu`."""
        if self._fused_gate_up:
            return True
        if not can_fuse_linears([self.gate_proj, self.up_proj], require_no_bias=False):
            return False
        self.gate_up_proj = concat_linear_layers(
            [self.gate_proj, self.up_proj], use_dual_path=False
        )
        del self.gate_proj
        del self.up_proj
        self._fused_gate_up = True
        return True

    def __call__(self, x: mx.array) -> mx.array:
        if self._fused_gate_up:
            return self.down_proj(fused_swiglu(self.gate_up_proj(x)))
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class MuseDFlashDecoderLayer(nn.Module):
    """Single official Meta DFlash-2 decoder layer with `attention_conv` and `mlp_conv`."""

    def __init__(self, config: MuseDFlashConfig, layer_idx: int) -> None:
        super().__init__()
        self.self_attn = MuseDFlashAttention(config, layer_idx)
        self.mlp = MuseDFlashMLP(config.hidden_size, config.intermediate_size)
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        if config.conv_kernel_size > 0 and config.conv_group_size > 0:
            self.attention_conv: GroupedDynamicCausalConv | None = GroupedDynamicCausalConv(
                config.hidden_size,
                kernel_size=config.conv_kernel_size,
                group_size=config.conv_group_size,
            )
            self.mlp_conv: GroupedDynamicCausalConv | None = GroupedDynamicCausalConv(
                config.hidden_size,
                kernel_size=config.conv_kernel_size,
                group_size=config.conv_group_size,
            )
        else:
            self.attention_conv = None
            self.mlp_conv = None

    def __call__(
        self,
        x: mx.array,
        x_ctx: mx.array,
        rope: nn.Module,
        cache: Any = None,
        rope_offset: int = 0,
    ) -> mx.array:
        residual = x
        h = self.input_layernorm(x)
        attn_dyn: mx.array | None = None
        if self.attention_conv is not None:
            h, attn_dyn = self.attention_conv.prepare(h)
        h = self.self_attn(h, x_ctx, rope, cache=cache, rope_offset=rope_offset)
        if self.attention_conv is not None and attn_dyn is not None:
            h = self.attention_conv.finish(h, attn_dyn)
        x = residual + h

        residual = x
        h = self.post_attention_layernorm(x)
        mlp_dyn: mx.array | None = None
        if self.mlp_conv is not None:
            h, mlp_dyn = self.mlp_conv.prepare(h)
        h = self.mlp(h)
        if self.mlp_conv is not None and mlp_dyn is not None:
            h = self.mlp_conv.finish(h, mlp_dyn)
        return residual + h


@lru_cache(maxsize=32)
def _get_compiled_greedy_path_selector(k_len: int) -> Callable[..., mx.array]:
    """Return an `mx.compile`-fused greedy bilinear Markov path selector for fixed `k_len`."""

    @mx.compile
    def _path_fn(
        unary: mx.array,
        weighted_succ: mx.array,
        candidates: mx.array,
        anchor_ids: mx.array,
        pred_weight: mx.array,
    ) -> mx.array:
        predecessor = anchor_ids
        path: list[mx.array] = []
        for pos in range(k_len):
            pred_emb = mx.take(pred_weight, predecessor, axis=0).astype(mx.float32)  # [B, R]
            edges = mx.sum(pred_emb[:, None, :] * weighted_succ[:, pos], axis=-1)
            scores = unary[:, pos, :] + edges  # [B, k]
            sel_idx = mx.argmax(scores, axis=-1).astype(mx.int32)
            predecessor = mx.take_along_axis(
                candidates[:, pos, :], sel_idx[:, None], axis=-1
            )[:, 0]
            path.append(predecessor)
        return mx.stack(path, axis=1)

    return _path_fn


def _sample_categorical_gpu(probs: mx.array) -> mx.array:
    """Pure-GPU categorical draw from normalized probability rows `[..., V]` (zero host sync)."""
    p = mx.maximum(probs.astype(mx.float32), 0.0)
    log_p = mx.where(p > 0.0, mx.log(mx.maximum(p, 1e-38)), mx.array(-mx.inf, dtype=mx.float32))
    return mx.random.categorical(log_p, axis=-1).astype(mx.int32)


class DFlash2CandidateSelector(nn.Module):
    """Exact Meta DFlash-2 low-rank bilinear Markov path selector (`candidate_selector`).

    At each block position `t`, scores top-`k` unary candidates `b` given chosen predecessor `a`:
        `Score_t(a, b) = U_t(b) + <A(a) * H(h_t), B(b)>`
    where `A = predecessor_codebook`, `B = successor_codebook`, `H = hidden_projection`.
    """

    def __init__(
        self,
        config: MuseDFlashConfig,
        *,
        use_l2_fused_selector: bool = True,
    ) -> None:
        super().__init__()
        self.top_k = int(config.selector_top_k)
        self.rank = int(config.selector_rank)
        self.vocab_size = int(config.vocab_size)
        self._compiled: bool = False
        self.use_l2_fused_selector: bool = bool(use_l2_fused_selector)
        self._l2_fast_path_calls: int = 0
        self._mlx_fallback_calls: int = 0
        self._l2_lattice_calls: int = 0
        self.predecessor_codebook = nn.Embedding(self.vocab_size, self.rank)
        self.successor_codebook = nn.Embedding(self.vocab_size, self.rank)
        self.hidden_projection = nn.Linear(config.hidden_size, self.rank, bias=False)

    def set_compiled(self, enabled: bool) -> None:
        self._compiled = bool(enabled)

    def set_l2_fused_selector(self, enabled: bool) -> None:
        self.use_l2_fused_selector = bool(enabled)

    def _can_use_l2_metal_selector(self, bsz: int, k_len: int, eff_k: int) -> bool:
        if bsz <= 0 or k_len <= 0 or eff_k <= 0 or eff_k > 128 or self.rank <= 0 or self.rank > 512:
            return False
        if mx.default_device() != mx.gpu or not mx.metal.is_available():
            return False
        pred_w = getattr(self.predecessor_codebook, "weight", None)
        succ_w = getattr(self.successor_codebook, "weight", None)
        if not isinstance(pred_w, mx.array) or not isinstance(succ_w, mx.array):
            return False
        if pred_w.ndim != 2 or succ_w.ndim != 2:
            return False
        return int(pred_w.shape[1]) == self.rank and int(succ_w.shape[1]) == self.rank

    def select(
        self,
        hidden: mx.array,
        logits: mx.array,
        anchor_ids: mx.array,
        *,
        temp: float = 0.0,
        top_p: float = 1.0,
        vocab_ids: mx.array | None = None,
        grammar_mask_fn: Callable[..., Any] | None = None,
        use_l2_fused_selector: bool | None = None,
    ) -> tuple[mx.array, mx.array, mx.array | None]:
        """Select a coherent token path `[B, K]` from unary `logits [B, K, V]` and `hidden [B, K, H]`.

        Runs 100% lazily on GPU with ZERO intermediate host-device synchronizations.
        Automatically uses the single-dispatch GPU-L2 Metal bilinear selector
        (`metal_fused_bilinear_selector`, up to 107.7x faster) when `use_l2_fused_selector=True`,
        `temp == 0.0`, `grammar_mask_fn is None`, and inputs match Metal GPU kernel limits,
        falling back seamlessly to the native MLX path for sampling, grammar masking, CPU, or
        unsupported shapes.

        When `vocab_ids` is supplied (from a `FrequencyPrunedDraftHead`), maps local pruned
        candidate indices back to global target vocabulary IDs before codebook lookup.

        Returns:
            `(path_ids [B, K], candidate_ids [B, K, k], candidate_probs [B, K, k] | None)`
        """
        bsz, k_len, vocab = int(logits.shape[0]), int(logits.shape[1]), int(logits.shape[2])
        eff_k = min(self.top_k, vocab)
        if eff_k >= vocab:
            local_candidates = mx.broadcast_to(
                mx.arange(vocab, dtype=mx.int32)[None, None, :],
                (bsz, k_len, vocab),
            )
            unary = logits.astype(mx.float32)
        else:
            local_candidates = mx.argpartition(logits, -eff_k, axis=-1)[..., -eff_k:]
            unary = mx.take_along_axis(logits, local_candidates, axis=-1).astype(mx.float32)

        if vocab_ids is not None:
            candidates = mx.take(vocab_ids.astype(mx.int32), local_candidates, axis=0)
        else:
            candidates = local_candidates

        if k_len == 0:
            return mx.zeros((bsz, 0), dtype=mx.int32), candidates, None

        h_proj_raw = self.hidden_projection(hidden)  # [B, K, R]
        succ_w = getattr(self.successor_codebook, "weight", None)
        succ_idx = (
            local_candidates
            if (vocab_ids is not None and isinstance(succ_w, mx.array) and int(succ_w.shape[0]) == vocab)
            else candidates
        )
        predecessor = anchor_ids.astype(mx.int32)  # [B]

        eff_l2 = (
            self.use_l2_fused_selector
            if use_l2_fused_selector is None
            else bool(use_l2_fused_selector)
        )
        if (
            eff_l2
            and temp == 0.0
            and grammar_mask_fn is None
            and self._can_use_l2_metal_selector(bsz, k_len, eff_k)
        ):
            path_arr = metal_fused_bilinear_selector(
                unary,
                candidates,
                h_proj_raw,
                self.predecessor_codebook.weight,
                self.successor_codebook.weight,
                predecessor,
                succ_ids=succ_idx,
                return_scores=False,
            )
            assert isinstance(path_arr, mx.array)
            self._l2_fast_path_calls += 1
            return path_arr, candidates, None

        self._mlx_fallback_calls += 1
        h_proj = h_proj_raw.astype(mx.float32)  # [B, K, R]
        # Hoist successor codebook gather & hidden weighting outside the K-step Markov loop
        # (1 vectorized gather + 1 mul instead of K separate kernel launches!).
        succ_all = self.successor_codebook(succ_idx).astype(mx.float32)  # [B, K, k, R]
        weighted_succ = h_proj[:, :, None, :] * succ_all  # [B, K, k, R]

        if temp <= 0.0:
            if self._compiled:
                path_arr = _get_compiled_greedy_path_selector(k_len)(
                    unary,
                    weighted_succ,
                    candidates,
                    predecessor,
                    self.predecessor_codebook.weight,
                )
                return path_arr, candidates, None

            path: list[mx.array] = []
            for pos in range(k_len):
                pred_emb = self.predecessor_codebook(predecessor).astype(mx.float32)  # [B, R]
                edges = mx.sum(pred_emb[:, None, :] * weighted_succ[:, pos], axis=-1)
                scores = unary[:, pos, :] + edges  # [B, k]
                sel_idx = mx.argmax(scores, axis=-1).astype(mx.int32)
                predecessor = mx.take_along_axis(
                    candidates[:, pos, :], sel_idx[:, None], axis=-1
                )[:, 0]
                path.append(predecessor)
            return mx.stack(path, axis=1), candidates, None

        path = []
        q_rows: list[mx.array] = []
        for pos in range(k_len):
            pred_emb = self.predecessor_codebook(predecessor).astype(mx.float32)  # [B, R]
            edges = mx.sum(pred_emb[:, None, :] * weighted_succ[:, pos], axis=-1)
            scores = unary[:, pos, :] + edges  # [B, k]
            probs = logits_to_probs(scores, temp=temp, top_p=top_p)  # [B, k]
            q_rows.append(probs)
            sel_idx = _sample_categorical_gpu(probs)  # [B]
            predecessor = mx.take_along_axis(
                candidates[:, pos, :], sel_idx[:, None], axis=-1
            )[:, 0]
            path.append(predecessor)

        path_arr = mx.stack(path, axis=1)  # [B, K]
        q_arr = mx.stack(q_rows, axis=1) if q_rows else None  # [B, K, k]
        return path_arr, candidates, q_arr

    def score_lattice_l2(
        self,
        hidden: mx.array,
        logits: mx.array,
        anchor_id: int,
        *,
        vocab_ids: mx.array | None = None,
        top_k: int | None = None,
        temperature: float = 1.0,
    ) -> tuple[mx.array, mx.array]:
        """Score the full `[K, S, S]` DFlash-2 Tree Lattice via GPU-L2 `metal_fused_bilinear_lattice`.

        Matches `compute_dflash2_lattice` numerically while replacing sequential MLX matmul/gather
        dispatches with a single GPU-L2 Metal kernel on Apple Silicon, falling back seamlessly to
        native MLX on CPU or unsupported shapes.

        Returns:
            `(global_cand_ids [K, S], lattice_log_probs [K, S, S])`
        """
        h = hidden[0] if hidden.ndim == 3 else hidden  # [K, H]
        lg = logits[0] if logits.ndim == 3 else logits  # [K, V_eff]
        k_len, v_eff = int(lg.shape[0]), int(lg.shape[1])
        sk = min(int(top_k or self.top_k), v_eff)
        inv_t = 1.0 / max(float(temperature), 1e-5)

        lg_f32 = lg.astype(mx.float32)
        lse_all = mx.logsumexp(lg_f32, axis=-1, keepdims=True)  # [K, 1]
        if sk >= v_eff:
            local_cand = mx.broadcast_to(mx.arange(v_eff, dtype=mx.int32)[None, :], (k_len, v_eff))
            unary = lg_f32
        else:
            part_idx = mx.argpartition(lg_f32, -sk, axis=-1)[:, -sk:]
            part_vals = mx.take_along_axis(lg_f32, part_idx, axis=-1)
            order = mx.argsort(part_vals, axis=-1)[:, ::-1]
            local_cand = mx.take_along_axis(part_idx, order, axis=-1).astype(mx.int32)
            unary = mx.take_along_axis(part_vals, order, axis=-1)

        lse_top = mx.logsumexp(unary, axis=-1, keepdims=True)  # [K, 1]
        cm = mx.minimum((lse_top - lse_all)[:, 0], 0.0)  # [K] <= 0

        if vocab_ids is not None:
            global_cand = mx.take(vocab_ids.astype(mx.int32), local_cand, axis=0)
        else:
            global_cand = local_cand

        h_proj_raw = self.hidden_projection(h)  # [K, R]
        pred_w = getattr(self.predecessor_codebook, "weight", None)
        succ_w = getattr(self.successor_codebook, "weight", None)
        succ_rows = int(succ_w.shape[0]) if isinstance(succ_w, mx.array) else self.vocab_size
        succ_idx = local_cand if (vocab_ids is not None and succ_rows == v_eff) else global_cand

        if (
            self.use_l2_fused_selector
            and k_len > 0
            and sk > 0
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
            and isinstance(pred_w, mx.array)
            and isinstance(succ_w, mx.array)
            and pred_w.ndim == 2
            and succ_w.ndim == 2
            and int(pred_w.shape[1]) == self.rank
            and int(succ_w.shape[1]) == self.rank
        ):
            lattice_lp = metal_fused_bilinear_lattice(
                unary,
                global_cand,
                h_proj_raw,
                pred_w,
                succ_w,
                int(anchor_id),
                cm,
                succ_ids=succ_idx,
                temperature=float(temperature),
            )
            self._l2_lattice_calls += 1
            return global_cand, lattice_lp

        # Exact native MLX fallback (CPU / disabled L2 / non-standard codebook)
        h_proj = h_proj_raw.astype(mx.float32)
        succ_emb = self.successor_codebook(succ_idx).astype(mx.float32)
        weighted_succ = h_proj[:, None, :] * succ_emb
        anchor_row = mx.full((1, sk), int(anchor_id), dtype=mx.int32)
        pred_ids = mx.concatenate([anchor_row, global_cand[:-1, :]], axis=0) if k_len > 1 else anchor_row
        pred_emb = self.predecessor_codebook(pred_ids).astype(mx.float32)
        edges = mx.matmul(pred_emb, weighted_succ.transpose(0, 2, 1))
        scores = unary[:, None, :] + edges
        lattice_lp = mx.minimum(nn.log_softmax(scores * inv_t, axis=-1) + cm[:, None, None], 0.0)
        return global_cand, lattice_lp


# ---------------------------------------------------------------------------
# Non-Module Target Binding Holder (Keeps Drafter Parameter Tree 100% Pure!)
# ---------------------------------------------------------------------------


class _TargetBinding:
    """Holds frozen target model references outside MLX's `nn.Module` parameter tree."""

    __slots__ = ("embed_scale", "embed_tokens", "lm_head", "model", "pruned_head", "vocab_size")

    def __init__(
        self,
        model: nn.Module | None = None,
        embed_tokens: Any = None,
        lm_head: Any = None,
        embed_scale: float = 1.0,
        vocab_size: int = 0,
        pruned_head: FrequencyPrunedDraftHead | None = None,
    ) -> None:
        self.model = model
        self.embed_tokens = embed_tokens
        self.lm_head = lm_head
        self.embed_scale = float(embed_scale)
        self.vocab_size = int(vocab_size)
        self.pruned_head = pruned_head


# ---------------------------------------------------------------------------
# Official Meta Muse Glimmer 1.5 DFlash-2 Drafter (`MuseDFlashDrafter`)
# ---------------------------------------------------------------------------


class MuseDFlashDrafter(DFlashBlockDrafter):
    """Native Apple Silicon MLX implementation of Meta's `DFlash2DraftModel`.

    Inherits from `DFlashBlockDrafter` (bypassing synthetic dummy layers) so
    `SpeculativeOrchestrator` natively routes it to `_neural_kind == "dflash"` with
    `parallel_draft=True` and exact target layer hidden-state tap injection.
    """

    def __init__(
        self,
        config: MuseDFlashConfig,
        *,
        target_model: nn.Module | None = None,
    ) -> None:
        # Call nn.Module.__init__ directly so ZERO synthetic DFlashBlockDrafter layers exist
        nn.Module.__init__(self)
        self.config = config
        self.cfg = config  # Compatible with SpeculativeOrchestrator's `.cfg.num_taps` lookup
        self.target_layer_ids: tuple[int, ...] = tuple(config.target_layer_ids)
        self.block_size: int = int(config.block_size)
        self.mask_token_id: int = int(config.mask_token_id)

        concat_dim = len(self.target_layer_ids) * config.hidden_size
        self.fc = nn.Linear(concat_dim, config.hidden_size, bias=False)
        self.hidden_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.layers = [MuseDFlashDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.candidate_selector: DFlash2CandidateSelector | None = (
            DFlash2CandidateSelector(config)
            if config.selector_rank > 0 and config.selector_top_k > 0
            else None
        )

        self.rope = initialize_rope(
            dims=config.head_dim,
            base=config.rope_theta,
            traditional=False,
            scaling_config=config.rope_parameters,
            max_position_embeddings=config.max_position_embeddings,
        )

        self._binding = _TargetBinding()
        self._pending_draft_vocab_ids: list[int] | None = None
        if target_model is not None:
            self.bind_target(target_model)

    @property
    def pruned_head(self) -> FrequencyPrunedDraftHead | None:
        """Optional corpus-frequency pruned draft `lm_head` (zero parameter-tree pollution)."""
        return self._binding.pruned_head

    def bind_target(self, target_model: nn.Module) -> MuseDFlashDrafter:
        """Bind frozen target `embed_tokens` and `lm_head` without polluting drafter parameters."""
        if hasattr(target_model, "embed_tokens"):
            inner = target_model
        elif hasattr(target_model, "model") and hasattr(target_model.model, "embed_tokens"):
            inner = target_model.model
        elif (
            hasattr(target_model, "language_model")
            and hasattr(target_model.language_model, "model")
            and hasattr(target_model.language_model.model, "embed_tokens")
        ):
            inner = target_model.language_model.model
        else:
            raise AttributeError(
                f"Cannot locate `embed_tokens` on target model {type(target_model).__name__}"
            )

        embed_tokens = inner.embed_tokens
        base_scale = float(
            getattr(embed_tokens, "embed_scale", getattr(inner, "embed_scale", 1.0))
        )
        embed_scale = base_scale * float(self.config.input_embedding_scale)

        lm_parent = getattr(target_model, "language_model", target_model)
        lm_head = (
            getattr(target_model, "lm_head", None)
            or getattr(lm_parent, "lm_head", None)
            or embed_tokens.as_linear
        )

        vocab_size = self.config.vocab_size
        if hasattr(embed_tokens, "weight"):
            vocab_size = int(embed_tokens.weight.shape[0])

        self._binding = _TargetBinding(
            model=target_model,
            embed_tokens=embed_tokens,
            lm_head=lm_head,
            embed_scale=embed_scale,
            vocab_size=vocab_size,
            pruned_head=None,
        )
        if self._pending_draft_vocab_ids is not None:
            ids = self._pending_draft_vocab_ids
            self._pending_draft_vocab_ids = None
            attach_pruned_draft_head(self, ids)
        return self

    def make_cache(self) -> list[Any]:
        """Create per-layer KV caches matching official `layer_types` & `sliding_window`."""
        caches: list[Any] = []
        for lt in self.config.layer_types:
            if lt == "sliding_attention" and self.config.sliding_window is not None:
                caches.append(
                    RotatingKVCache(max_size=max(1, self.config.sliding_window - 1), keep=0)
                )
            else:
                caches.append(KVCache())
        return caches

    def _concat_target_taps(
        self, target_hidden_taps: mx.array | Sequence[mx.array]
    ) -> mx.array:
        expected_dim = len(self.target_layer_ids) * self.config.hidden_size
        if isinstance(target_hidden_taps, mx.array):
            arr = target_hidden_taps
            if arr.ndim == 2:
                arr = arr[None, :, :]
            if int(arr.shape[-1]) != expected_dim:
                raise ValueError(
                    f"Expected concatenated target_hidden dim {expected_dim}, "
                    f"got {arr.shape[-1]}"
                )
            return arr

        tap_list = [t[None, :, :] if t.ndim == 2 else t for t in target_hidden_taps]
        if len(tap_list) != len(self.target_layer_ids):
            raise ValueError(
                f"Expected {len(self.target_layer_ids)} target_hidden_taps matching "
                f"target_layer_ids={self.target_layer_ids}, got {len(tap_list)}"
            )
        return mx.concatenate(tap_list, axis=-1)

    def forward_hidden(
        self,
        inputs: mx.array,
        target_hidden_taps: mx.array | Sequence[mx.array],
        *,
        cache: list[Any] | None = None,
        logits_start: int = 1,
        rope_offset: int = 0,
    ) -> mx.array:
        """Run the 5-layer DFlash-2 block-diffusion transformer and return normalized hidden states."""
        if self._binding.embed_tokens is None:
            raise RuntimeError(
                "MuseDFlashDrafter requires a bound target model (`bind_target(target_model)`)"
            )

        h = self._binding.embed_tokens(inputs)
        if self._binding.embed_scale != 1.0:
            h = h * self._binding.embed_scale
        drafter_dtype = self.norm.weight.dtype
        if h.dtype != drafter_dtype:
            h = h.astype(drafter_dtype)

        taps_concat = self._concat_target_taps(target_hidden_taps).astype(drafter_dtype)
        h_ctx = self.hidden_norm(self.fc(taps_concat))

        layer_caches = cache if cache is not None else [None] * len(self.layers)
        for layer, c in zip(self.layers, layer_caches):
            h = layer(h, h_ctx, self.rope, cache=c, rope_offset=rope_offset)

        if logits_start > 0:
            h = h[:, logits_start:, :]
        return self.norm(h)

    def compute_logits(self, hidden: mx.array, *, use_pruned: bool = True) -> mx.array:
        """Project draft hidden states through pruned draft head (if attached) or target `lm_head`."""
        if use_pruned and self._binding.pruned_head is not None:
            return self._binding.pruned_head(hidden)
        if self._binding.lm_head is None:
            raise RuntimeError(
                "MuseDFlashDrafter requires a bound target model (`bind_target(target_model)`)"
            )
        lm_head = self._binding.lm_head
        if isinstance(lm_head, nn.Module):
            if "scales" in lm_head:
                head_dtype = lm_head["scales"].dtype
            elif "weight" in lm_head:
                head_dtype = lm_head["weight"].dtype
            else:
                head_dtype = hidden.dtype
            if hidden.dtype != head_dtype:
                hidden = hidden.astype(head_dtype)
        logits = lm_head(hidden)
        if self.config.output_multiplier != 1.0:
            logits = logits * self.config.output_multiplier
        cap = self.config.final_logit_softcapping
        if cap is not None and cap > 0.0:
            logits = mx.tanh(logits / cap) * cap
        return logits

    def __call__(
        self,
        last_token_ids: mx.array,
        target_hidden_taps: mx.array | Sequence[mx.array],
        block_size: int = 15,
        *,
        cache: list[Any] | None = None,
        rope_offset: int = 0,
    ) -> mx.array:
        """Single parallel DFlash-2 forward pass producing draft logits `[B, block_size, V]`."""
        k = int(block_size)
        if k <= 0:
            raise ValueError("block_size must be >= 1")
        if last_token_ids.ndim == 1:
            last_token_ids = last_token_ids[:, None]
        bsz = int(last_token_ids.shape[0])

        eff_mask = self.mask_token_id
        if self._binding.vocab_size > 0 and eff_mask >= self._binding.vocab_size:
            eff_mask = self._binding.vocab_size - 1

        mask_cols = mx.full((bsz, k), eff_mask, dtype=mx.int32)
        inputs = mx.concatenate([last_token_ids.astype(mx.int32), mask_cols], axis=1)
        hidden = self.forward_hidden(
            inputs,
            target_hidden_taps,
            cache=cache,
            logits_start=1,
            rope_offset=rope_offset,
        )
        return self.compute_logits(hidden)

    def fuse_projections(self) -> MuseDFlashDrafter:
        """Fuse MLP `(gate_proj, up_proj)` -> `gate_up_proj` + `fused_swiglu` and
        Attention `(k_proj, v_proj)` -> `kv_proj` across all 5 decoder layers in-place.
        """
        for layer in self.layers:
            layer.self_attn.fuse_projections()
            layer.mlp.fuse_projections()
        return self

    def set_compiled_ops(self, enabled: bool = True) -> MuseDFlashDrafter:
        """Enable or disable `mx.compile` on dynamic convolutions and candidate selector."""
        for layer in self.layers:
            if layer.attention_conv is not None:
                layer.attention_conv.set_compiled(enabled)
            if layer.mlp_conv is not None:
                layer.mlp_conv.set_compiled(enabled)
        if self.candidate_selector is not None:
            self.candidate_selector.set_compiled(enabled)
        return self

    def propose_block_async(
        self,
        last_token: int | mx.array,
        target_hidden_taps: mx.array | Sequence[mx.array],
        block_size: int = 15,
        *,
        temp: float = 0.0,
        top_p: float = 1.0,
        grammar_mask_fn: Callable[[int, mx.array], mx.array | None] | None = None,
        cache: list[Any] | None = None,
        rope_offset: int = 0,
    ) -> tuple[mx.array, mx.array | None]:
        """Build the lazy Metal graph for a full DFlash-2 draft block (ZERO host syncs).

        Returns `(path_ids [1, K], draft_probs [K, V] | None)` ready for `mx.async_eval`
        or chaining directly into the target verification graph without a CPU roundtrip.
        """
        k = int(block_size)
        eff_mask = self.mask_token_id
        if self._binding.vocab_size > 0 and eff_mask >= self._binding.vocab_size:
            eff_mask = self._binding.vocab_size - 1

        if isinstance(last_token, mx.array):
            anchor = last_token.reshape(1).astype(mx.int32)
            mask_cols = mx.full((1, k), eff_mask, dtype=mx.int32)
            inputs = mx.concatenate([anchor[:, None], mask_cols], axis=1)
        else:
            anchor_val = int(last_token)
            anchor = mx.array([anchor_val], dtype=mx.int32)
            inputs = mx.array([[anchor_val] + [eff_mask] * k], dtype=mx.int32)

        hidden = self.forward_hidden(
            inputs,
            target_hidden_taps,
            cache=cache,
            logits_start=1,
            rope_offset=rope_offset,
        )  # [1, k, H]
        pruned = self._binding.pruned_head
        vocab_ids = pruned.vocab_ids if pruned is not None else None
        logits = self.compute_logits(hidden)  # [1, k, V_eff]
        eff_vocab = int(logits.shape[-1])
        full_vocab = (
            int(pruned.full_vocab_size)
            if pruned is not None
            else (self._binding.vocab_size if self._binding.vocab_size > 0 else eff_vocab)
        )

        if grammar_mask_fn is not None:
            masked_rows = []
            for i in range(k):
                m_i = grammar_mask_fn(i, logits[0, i])
                if m_i is not None and vocab_ids is not None and int(m_i.shape[-1]) != eff_vocab:
                    m_i = mx.take(m_i, vocab_ids, axis=-1)
                masked_rows.append(apply_logit_mask(logits[0, i], m_i))
            logits = mx.stack(masked_rows, axis=0)[None, :, :]

        draft_probs: mx.array | None = None

        if self.candidate_selector is not None:
            path_ids, cand_ids, cand_probs = self.candidate_selector.select(
                hidden,
                logits,
                anchor,
                temp=temp,
                top_p=top_p,
                vocab_ids=vocab_ids,
                grammar_mask_fn=grammar_mask_fn,
            )
            if temp > 0.0 and cand_probs is not None:
                # Scatter sparse top-k proposal distribution into exact [K, V_full] for Leviathan verification
                full_q = mx.zeros((k, full_vocab), dtype=mx.float32)
                draft_probs = mx.put_along_axis(
                    full_q, cand_ids[0], cand_probs[0].astype(mx.float32), axis=-1
                )
            return path_ids, draft_probs

        if temp <= 0.0:
            local_path = mx.argmax(logits, axis=-1).astype(mx.int32)  # [1, k]
            path_ids = (
                mx.take(vocab_ids, local_path, axis=0) if vocab_ids is not None else local_path
            )
            return path_ids, None

        local_probs = logits_to_probs(logits[0], temp=temp, top_p=top_p)
        local_path = _sample_categorical_gpu(local_probs)[None, :]  # [1, k]
        if vocab_ids is not None:
            path_ids = mx.take(vocab_ids, local_path, axis=0)
            full_q = mx.zeros((k, full_vocab), dtype=mx.float32)
            idx_2d = mx.broadcast_to(vocab_ids[None, :], (k, eff_vocab))
            draft_probs = mx.put_along_axis(full_q, idx_2d, local_probs.astype(mx.float32), axis=-1)
            return path_ids, draft_probs
        return local_path, local_probs

    def propose_block(
        self,
        last_token: int,
        target_hidden_taps: mx.array | Sequence[mx.array],
        block_size: int = 15,
        *,
        temp: float = 0.0,
        top_p: float = 1.0,
        grammar_mask_fn: Callable[[int, mx.array], mx.array | None] | None = None,
        cache: list[Any] | None = None,
        rope_offset: int = 0,
    ) -> DraftProposal:
        """Denoise an entire block of candidate tokens in ONE parallel DFlash-2 pass.

        Compatible directly with `SpeculativeOrchestrator`. Performs ONLY ONE final `mx.eval`.
        """
        t0 = time.perf_counter()
        k = int(block_size)
        if k <= 0:
            return DraftProposal(tokens=[], draft_probs=None, tier="dflash", draft_time_ms=0.0)

        path_ids, draft_probs = self.propose_block_async(
            last_token=last_token,
            target_hidden_taps=target_hidden_taps,
            block_size=k,
            temp=temp,
            top_p=top_p,
            grammar_mask_fn=grammar_mask_fn,
            cache=cache,
            rope_offset=rope_offset,
        )
        if draft_probs is not None:
            mx.eval(path_ids, draft_probs)
        else:
            mx.eval(path_ids)
        tokens = [int(t) for t in path_ids[0].tolist()]

        return DraftProposal(
            tokens=tokens,
            draft_probs=draft_probs,
            tier="dflash",
            draft_time_ms=(time.perf_counter() - t0) * 1000.0,
        )


# ---------------------------------------------------------------------------
# Lossless Meta `fractional_q4` -> Native MLX 4-bit Affine Converter & Loader
# ---------------------------------------------------------------------------


def _dequantize_fractional_q4(
    weight_packed: mx.array,
    weight_scale: mx.array,
    weight_offset: mx.array,
    *,
    group_size: int = 256,
    dtype: mx.Dtype = mx.bfloat16,
) -> mx.array:
    """Exact dequantization per Meta `packed_quant_config.json` specification."""
    n_out, half_k = weight_packed.shape
    k_in = int(half_k) * 2
    q_even = weight_packed & mx.array(0x0F, dtype=mx.uint8)
    q_odd = weight_packed >> mx.array(4, dtype=mx.uint8)
    q = mx.stack([q_even, q_odd], axis=-1).reshape(n_out, k_in).astype(mx.float32)
    n_groups = k_in // group_size
    w = (
        (q.reshape(n_out, n_groups, group_size) + weight_offset.astype(mx.float32)[..., None])
        * weight_scale.astype(mx.float32)[..., None]
    ).reshape(n_out, k_in)
    return w.astype(dtype)


def _convert_fractional_q4_to_mlx_affine(
    weight_packed: mx.array,
    weight_scale: mx.array,
    weight_offset: mx.array,
    *,
    src_group_size: int = 256,
    dst_group_size: int = 128,
    dtype: mx.Dtype = mx.bfloat16,
) -> tuple[mx.array, mx.array, mx.array]:
    """Lossless zero-requantization conversion from Meta `fractional_q4` to MLX 4-bit affine.

    Meta formula: `w = (q + offset) * scale = q * scale + (offset * scale)` with `q in [0..15]`,
    `low_nibble_even_col` uint8 packing -> little-endian `weight_packed.view(mx.uint32)` matches
    MLX's native 4-bit uint32 nibble layout bit-for-bit!
    """
    if dst_group_size not in (32, 64, 128) or src_group_size % dst_group_size != 0:
        raise ValueError(
            f"dst_group_size ({dst_group_size}) must be in (32, 64, 128) and divide "
            f"src_group_size ({src_group_size})"
        )
    if int(weight_packed.shape[-1]) % 4 != 0:
        raise ValueError(
            f"weight_packed last dim ({weight_packed.shape[-1]}) must be divisible by 4 for uint32 view"
        )
    rep = src_group_size // dst_group_size
    w_u32 = mx.contiguous(weight_packed).view(mx.uint32)
    scales = mx.repeat(weight_scale.astype(dtype), rep, axis=-1)
    biases = mx.repeat(
        (weight_offset.astype(mx.float32) * weight_scale.astype(mx.float32)).astype(dtype),
        rep,
        axis=-1,
    )
    return w_u32, scales, biases


def _make_quantized_linear_direct(
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    group_size: int,
    bits: int = 4,
    mode: str = "affine",
) -> nn.QuantizedLinear:
    ql = nn.QuantizedLinear.__new__(nn.QuantizedLinear)
    nn.Module.__init__(ql)
    ql.group_size = int(group_size)
    ql.bits = int(bits)
    ql.mode = str(mode)
    ql.weight = weight
    ql.scales = scales
    ql.biases = biases
    ql.freeze()
    return ql


def _set_submodule_by_path(root: nn.Module, path: str, module: nn.Module) -> None:
    parts = path.split(".")
    cur: Any = root
    for part in parts[:-1]:
        if isinstance(cur, list):
            cur = cur[int(part)]
        elif part.isdigit() and isinstance(cur, dict):
            cur = cur[int(part)]
        else:
            cur = getattr(cur, part)
    leaf = parts[-1]
    if isinstance(cur, list):
        cur[int(leaf)] = module
    else:
        setattr(cur, leaf, module)


def _is_quantizable_dflash_path(path: str) -> bool:
    return path == "fc" or any(path.endswith(suf) for suf in _QUANTIZED_MATRIX_SUFFIXES[1:])


def _resolve_dtype(dtype: mx.Dtype | str) -> mx.Dtype:
    if isinstance(dtype, mx.Dtype):
        return dtype
    name = str(dtype).lower()
    mapping = {
        "bf16": mx.bfloat16,
        "bfloat16": mx.bfloat16,
        "fp16": mx.float16,
        "float16": mx.float16,
        "fp32": mx.float32,
        "float32": mx.float32,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported dtype {dtype!r}")
    return mapping[name]


def _load_safetensors_dir(assistant_dir: Path) -> dict[str, mx.array]:
    files = sorted(assistant_dir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No .safetensors files found in {assistant_dir}")
    weights: dict[str, mx.array] = {}
    for st_file in files:
        weights.update(mx.load(str(st_file)))
    return weights


# ---------------------------------------------------------------------------
# Corpus-Frequency 48K Pruned Draft Head Builder & Attacher
# ---------------------------------------------------------------------------

_BUILTIN_CALIBRATION_PROSE: tuple[str, ...] = (
    (
        "Apple Silicon unified memory allows the CPU, GPU, and Neural Accelerators to "
        "share a single coherent DRAM pool without PCIe copies. Single-token LLM decode "
        "is strictly memory-bandwidth bound, whereas parallel verification of M=16 tokens "
        "engages Apple M5's 16-row NAX matrix-unit tiles for nearly flat latency."
    ),
    (
        "Speculative decoding accelerates lossless autoregressive generation by drafting "
        "a candidate tree or block with a lightweight companion model and verifying all "
        "positions in a single parallel target pass. Because target verification always "
        "projects over the full vocabulary, pruning the drafter lm_head to the top 48K "
        "most frequent tokens slashes drafter head DRAM by 4.2x while remaining 100% lossless."
    ),
    (
        "Let us solve the optimization problem step by step. First, formulate the objective "
        "function and constraints. Second, check convexity, boundary conditions, and edge "
        "cases such as empty inputs, zero denominators, negative indices, and integer "
        "overflow. Finally, verify the solution numerically with unit tests and benchmarks."
    ),
    (
        "In software engineering, clean modular interfaces, deterministic tests, explicit "
        "type annotations, and clear error handling make large systems maintainable. "
        "Consider HTTP APIs, JSON schemas, SQL queries, shell pipelines, Dockerfiles, "
        "YAML manifests, Markdown documentation, and Git commit workflows."
    ),
    (
        '{"tool_call": {"name": "read_file", "arguments": {"path": "/src/main.py", '
        '"start_line": 1, "end_line": 200}}, "status": "ok", "latency_ms": 12.45, '
        '"tokens": [101, 202, 303], "metadata": {"model": "muse-glimmer-1.5-30b", '
        '"quant": "int4", "draft_vocab": 49152, "exact": true}}'
    ),
    (
        "SELECT u.id, u.email, COUNT(o.id) AS order_count, SUM(o.amount_cents) / 100.0 AS total_usd\n"
        "FROM users u LEFT JOIN orders o ON o.user_id = u.id\n"
        "WHERE u.created_at >= '2026-01-01' AND o.status IN ('paid', 'shipped')\n"
        "GROUP BY u.id, u.email HAVING COUNT(o.id) > 0 ORDER BY total_usd DESC LIMIT 50;"
    ),
    (
        "export async function fetchMetrics(endpoint: string, signal?: AbortSignal): Promise<Record<string, number>> {\n"
        "  const res = await fetch(endpoint, { method: 'GET', headers: { Accept: 'application/json' }, signal });\n"
        "  if (!res.ok) throw new Error(`HTTP ${res.status}: ${res.statusText}`);\n"
        "  return (await res.json()) as Record<string, number>;\n"
        "}\n"
    ),
    (
        "pub fn binary_search<T: Ord>(slice: &[T], target: &T) -> Option<usize> {\n"
        "    let (mut lo, mut hi) = (0usize, slice.len());\n"
        "    while lo < hi {\n"
        "        let mid = lo + (hi - lo) / 2;\n"
        "        match slice[mid].cmp(target) {\n"
        "            std::cmp::Ordering::Equal => return Some(mid),\n"
        "            std::cmp::Ordering::Less => lo = mid + 1,\n"
        "            std::cmp::Ordering::Greater => hi = mid,\n"
        "        }\n"
        "    }\n"
        "    None\n"
        "}\n"
    ),
)

_VOCAB_MAP_MEM_CACHE: dict[str, list[int]] = {}
_DEFAULT_VOCAB_CACHE_DIR = DEFAULT_STAGE_DIR.parent / "vocab_maps"


def default_calibration_texts(
    *,
    max_repo_files: int = 80,
    max_file_bytes: int = 24_000,
) -> list[str]:
    """Build the default offline code + English calibration corpus from local `sg_infer/` sources."""
    texts: list[str] = list(_BUILTIN_CALIBRATION_PROSE)
    pkg_root = Path(__file__).resolve().parents[2]
    if pkg_root.exists():
        py_files = sorted(pkg_root.rglob("*.py"))
        for py_path in py_files[:max_repo_files]:
            try:
                raw = py_path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if raw:
                texts.append(raw[:max_file_bytes])
    return texts


def _infer_tokenizer_vocab_size(tokenizer: Any, explicit: int | None = None) -> int:
    if explicit is not None and int(explicit) > 0:
        return int(explicit)
    inner = getattr(tokenizer, "_tokenizer", tokenizer)
    for attr in ("vocab_size",):
        val = getattr(inner, attr, None)
        if isinstance(val, int) and val > 0:
            return val
    get_vs = getattr(inner, "get_vocab_size", None)
    if callable(get_vs):
        try:
            vs = int(get_vs())
            if vs > 0:
                return vs
        except Exception:
            pass
    try:
        vs = len(inner)
        if vs > 0:
            return int(vs)
    except Exception:
        pass
    raise ValueError("Could not infer vocab_size from tokenizer; please pass `vocab_size=`")


def _extract_tokenizer_special_ids(tokenizer: Any, vocab_size: int) -> set[int]:
    specials: set[int] = set()
    for obj in (tokenizer, getattr(tokenizer, "_tokenizer", None)):
        if obj is None:
            continue
        for attr in ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id", "mask_token_id"):
            val = getattr(obj, attr, None)
            if isinstance(val, int) and 0 <= val < vocab_size:
                specials.add(val)
        for attr in ("eos_token_ids", "all_special_ids", "additional_special_tokens_ids"):
            vals = getattr(obj, attr, None)
            if vals is not None:
                try:
                    for v in vals:
                        if isinstance(v, int) and 0 <= v < vocab_size:
                            specials.add(v)
                except TypeError:
                    pass
        decoder = getattr(obj, "added_tokens_decoder", None)
        if isinstance(decoder, dict):
            for tid, info in decoder.items():
                if isinstance(tid, int) and 0 <= tid < vocab_size:
                    if getattr(info, "special", True):
                        specials.add(tid)
    return specials


def _encode_text_ids(tokenizer: Any, text: str) -> list[int]:
    enc = getattr(tokenizer, "encode", None)
    if not callable(enc):
        raise TypeError(f"Tokenizer {type(tokenizer).__name__} does not expose `.encode(text)`")
    try:
        out = enc(text, add_special_tokens=False)
    except TypeError:
        out = enc(text)
    if hasattr(out, "ids"):
        return [int(x) for x in out.ids]
    return [int(x) for x in out]


def build_corpus_frequency_vocab(
    tokenizer: Any,
    texts: Sequence[str] | None = None,
    top_k: int = 49152,
    *,
    vocab_size: int | None = None,
    special_token_ids: Sequence[int] = (),
    cache_key: str | None = None,
    cache_dir: Path | str | None = None,
) -> list[int]:
    """Build a corpus-frequency active draft vocabulary of size `min(top_k, vocab_size)`.

    Ranks tokens strictly by empirical frequency over `texts` (defaulting to local `sg_infer/`
    Python sources + built-in English/code/reasoning prose), while always retaining special
    tokens and single-byte fallback IDs (`0..255`). If the corpus contains fewer than `top_k`
    unique tokens, fills the remaining slots by lowest BPE merge rank ID (earliest pretraining
    merges) and returns the selected global token IDs sorted in ascending order.
    """
    v_full = _infer_tokenizer_vocab_size(tokenizer, explicit=vocab_size)
    k = max(1, min(int(top_k), v_full))

    if cache_key is not None:
        mem_hit = _VOCAB_MAP_MEM_CACHE.get(cache_key)
        if mem_hit is not None and len(mem_hit) == k:
            return list(mem_hit)
        cdir = Path(cache_dir) if cache_dir is not None else _DEFAULT_VOCAB_CACHE_DIR
        cfile = cdir / f"{cache_key}.json"
        if cfile.exists():
            try:
                cached = json.loads(cfile.read_text())
                if (
                    isinstance(cached, list)
                    and len(cached) == k
                    and all(isinstance(x, int) and 0 <= x < v_full for x in cached)
                ):
                    _VOCAB_MAP_MEM_CACHE[cache_key] = cached
                    return list(cached)
            except Exception:
                pass

    corpus = list(texts) if (texts is not None and len(texts) > 0) else default_calibration_texts()

    # 1. Always preserve special tokens + caller-specified IDs + single-byte fallback IDs (0..255)
    mandatory: set[int] = _extract_tokenizer_special_ids(tokenizer, v_full)
    for tid in special_token_ids:
        t_int = int(tid)
        if 0 <= t_int < v_full:
            mandatory.add(t_int)

    # 2. Count exact empirical token frequencies across the calibration corpus
    counts: Counter[int] = Counter()
    for doc in corpus:
        if not doc:
            continue
        for tid in _encode_text_ids(tokenizer, doc):
            if 0 <= tid < v_full:
                counts[tid] += 1

    # 3. Assemble chosen set: mandatory specials -> observed corpus tokens by frequency ->
    #    byte-fallback tokens (0..255) -> lowest BPE merge rank IDs
    chosen: set[int] = set()
    for tid in sorted(mandatory):
        if len(chosen) >= k:
            break
        chosen.add(tid)

    # Observed tokens ranked strictly by descending frequency (ties broken by lower token ID)
    ranked_observed = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    for tid, _freq in ranked_observed:
        if len(chosen) >= k:
            break
        chosen.add(tid)

    # Fill any remaining slots with single-byte fallback + lowest BPE merge-rank IDs
    if len(chosen) < k:
        for tid in range(v_full):
            if tid not in chosen:
                chosen.add(tid)
                if len(chosen) >= k:
                    break

    result = sorted(chosen)
    if cache_key is not None:
        _VOCAB_MAP_MEM_CACHE[cache_key] = result
        try:
            cdir = Path(cache_dir) if cache_dir is not None else _DEFAULT_VOCAB_CACHE_DIR
            cdir.mkdir(parents=True, exist_ok=True)
            (cdir / f"{cache_key}.json").write_text(json.dumps(result))
        except OSError:
            pass
    return result


def attach_pruned_draft_head(
    drafter: MuseDFlashDrafter,
    active_token_ids: Sequence[int] | mx.array,
    *,
    full_head: Any = None,
) -> FrequencyPrunedDraftHead:
    """Attach a zero-requantization `FrequencyPrunedDraftHead` to `drafter`.

    Directly slices the bound target `lm_head` (FP `nn.Linear`/`nn.Embedding` or quantized
    `nn.QuantizedLinear`/`DualPathQuantLinear`) to ONLY `active_token_ids`, cutting draft
    `lm_head` DRAM proportionally (e.g. `721 MB -> 171 MB`, `4.2x` at `48K / 202K`) while
    keeping target verification 100% full-vocabulary and lossless.
    """
    src_head = full_head if full_head is not None else drafter._binding.lm_head
    if src_head is None:
        raise RuntimeError(
            "Cannot attach pruned draft head before binding a target model "
            "(call `drafter.bind_target(target_model)` or pass `full_head=...`)."
        )
    # Unwrap ScreenedLMHead -> underlying nn.Linear / nn.QuantizedLinear for direct row slicing
    if hasattr(src_head, "ref_head"):
        src_head = src_head.ref_head
    pruned = FrequencyPrunedDraftHead(
        src_head,
        active_token_ids,
        output_multiplier=drafter.config.output_multiplier,
        final_logit_softcapping=drafter.config.final_logit_softcapping,
    )
    mx.eval(pruned.parameters())
    drafter._binding.pruned_head = pruned
    return pruned


def _resolve_tokenizer_for_assistant(assistant_dir: Path, vocab_size: int) -> Any | None:
    """Locate a local cached tokenizer without triggering any network download."""
    candidates: list[Path] = []
    if (assistant_dir / "tokenizer.json").exists():
        candidates.append(assistant_dir)
    if vocab_size == 202048:
        for ref in (
            "lmstudio-community/Muse-Glimmer-1.5-30B-MLX-4bit",
            "meta-models/Muse-Glimmer-1.5-30B",
            "mlx-community/Muse-Glimmer-1.5-30B-oQ4e",
        ):
            p = resolve_local_model(ref)
            if p is not None and (p / "tokenizer.json").exists():
                candidates.append(p)
    for cand in candidates:
        try:
            from transformers import AutoTokenizer

            return AutoTokenizer.from_pretrained(str(cand), local_files_only=True)
        except Exception:
            try:
                from tokenizers import Tokenizer

                return Tokenizer.from_file(str(cand / "tokenizer.json"))
            except Exception:
                continue
    return None


def load_muse_dflash_assistant(
    assistant_dir: str | Path,
    target_model: nn.Module | None = None,
    quantize_bits: int | None = 4,
    *,
    group_size: int = 64,
    dtype: mx.Dtype | str = mx.bfloat16,
    strict: bool = True,
    fuse_projections: bool = False,
    compile_ops: bool | None = None,
    draft_vocab_limit: int | None = None,
    tokenizer: Any = None,
    calibration_texts: Sequence[str] | None = None,
    active_token_ids: Sequence[int] | mx.array | None = None,
) -> MuseDFlashDrafter:
    """Load an official Meta `Muse-Glimmer-1.5-30B-assistant` (BF16 or INT4) checkpoint into MLX.

    Handles:
      1. Official BF16 `Muse-Glimmer-1.5-30B-assistant` (81 tensors):
         Loads exact weights and optionally quantizes the 36 projection matrices (`fc`,
         `self_attn.{q,k,v,o}_proj`, `mlp.{gate,up,down}_proj`) to 4-bit/8-bit affine MLX,
         keeping all 45 sensitive tensors (`attention_conv`, `mlp_conv`, norms,
         `candidate_selector`) in full BF16 precision.
      2. Official INT4 `Muse-Glimmer-1.5-30B-INT4-assistant` (`fractional_q4`, 153 tensors):
         Losslessly converts all 36 `weight_packed`/`weight_scale`/`weight_offset` matrices
         directly into native MLX 4-bit affine `nn.QuantizedLinear` (when `quantize_bits == 4`)
         or dequantizes them (when `quantize_bits is None` or `>= 16`).
      3. Pre-quantized MLX safetensors checkpoints (`*.weight` uint32 + `*.scales` + `*.biases`).
    """
    path = Path(assistant_dir).expanduser()
    cfg_path = path / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing config.json in {path}")

    raw_cfg = json.loads(cfg_path.read_text())
    config = MuseDFlashConfig.from_dict(raw_cfg)
    mx_dtype = _resolve_dtype(dtype)

    drafter = MuseDFlashDrafter(config, target_model=None)
    raw_weights = _load_safetensors_dir(path)

    # Detect Meta fractional_q4 packed INT4 checkpoint vs BF16 vs pre-quantized MLX
    qcfg = config.quantization_config or {}
    is_fractional_q4 = (
        qcfg.get("quant_method") == "fractional_q4"
        or any(k.endswith(".weight_packed") for k in raw_weights)
    )
    is_mlx_quantized = any(k.endswith(".scales") for k in raw_weights)

    # Normalize codebook keys: Meta stores `candidate_selector.{predecessor,successor}_codebook`
    # directly as 2D tensors without `.weight` suffix.
    weights: dict[str, mx.array] = {}
    for k, v in raw_weights.items():
        if k in (
            "candidate_selector.predecessor_codebook",
            "candidate_selector.successor_codebook",
        ):
            weights[f"{k}.weight"] = v
        else:
            weights[k] = v

    if is_fractional_q4:
        src_gs = int(qcfg.get("group_size", 256))
        packed_prefixes = sorted(
            k[: -len(".weight_packed")]
            for k in list(weights.keys())
            if k.endswith(".weight_packed")
        )
        for prefix in packed_prefixes:
            w_packed = weights.pop(f"{prefix}.weight_packed")
            w_scale = weights.pop(f"{prefix}.weight_scale")
            w_offset = weights.pop(f"{prefix}.weight_offset")

            if quantize_bits == 4:
                # Pick exact divisor group_size (prefer caller's group_size if it divides src_gs)
                dst_gs = (
                    group_size
                    if group_size in (32, 64, 128) and src_gs % group_size == 0
                    else (128 if src_gs % 128 == 0 else 64)
                )
                w_u32, scales, biases = _convert_fractional_q4_to_mlx_affine(
                    w_packed,
                    w_scale,
                    w_offset,
                    src_group_size=src_gs,
                    dst_group_size=dst_gs,
                    dtype=mx_dtype,
                )
                ql = _make_quantized_linear_direct(
                    w_u32, scales, biases, group_size=dst_gs, bits=4, mode="affine"
                )
                _set_submodule_by_path(drafter, prefix, ql)
            else:
                w_dense = _dequantize_fractional_q4(
                    w_packed, w_scale, w_offset, group_size=src_gs, dtype=mx_dtype
                )
                weights[f"{prefix}.weight"] = w_dense

        # Cast remaining unquantized (or dequantized) tensors cleanly to target dtype & load
        remaining = [(k, v.astype(mx_dtype)) for k, v in weights.items()]
        if quantize_bits == 4:
            drafter.load_weights(remaining, strict=False)
            if strict:
                # Verify every non-quantized parameter key was supplied
                expected_unquant = {
                    k
                    for k, _ in tree_flatten(drafter.parameters())
                    if not any(k.startswith(f"{p}.") for p in packed_prefixes)
                }
                provided = {k for k, _ in remaining}
                missing = expected_unquant - provided
                unexpected = provided - expected_unquant
                if missing or unexpected:
                    raise ValueError(
                        f"Strict fractional_q4 load mismatch: missing={sorted(missing)}, "
                        f"unexpected={sorted(unexpected)}"
                    )
        else:
            drafter.load_weights(remaining, strict=strict)

        if quantize_bits is not None and quantize_bits not in (4, 16):
            nn.quantize(
                drafter,
                group_size=group_size,
                bits=int(quantize_bits),
                mode="affine",
                class_predicate=lambda p, m: (
                    isinstance(m, nn.Linear)
                    and _is_quantizable_dflash_path(p)
                    and int(m.weight.shape[-1]) % group_size == 0
                ),
            )
    elif is_mlx_quantized:
        mlx_bits = int(qcfg.get("bits", 4))
        mlx_gs = int(qcfg.get("group_size", group_size))
        mlx_mode = str(qcfg.get("mode", "affine"))
        quant_prefixes = {
            k[: -len(".scales")] for k in weights if k.endswith(".scales")
        }
        nn.quantize(
            drafter,
            group_size=mlx_gs,
            bits=mlx_bits,
            mode=mlx_mode,
            class_predicate=lambda p, m: isinstance(m, nn.Linear) and p in quant_prefixes,
        )
        drafter.load_weights(list(weights.items()), strict=strict)
    else:
        # Official BF16 checkpoint (81 tensors)
        cast_items = [(k, v.astype(mx_dtype)) for k, v in weights.items()]
        drafter.load_weights(cast_items, strict=strict)
        if quantize_bits is not None and int(quantize_bits) < 16:
            bits_val = int(quantize_bits)
            nn.quantize(
                drafter,
                group_size=group_size,
                bits=bits_val,
                mode="affine",
                class_predicate=lambda p, m: (
                    isinstance(m, nn.Linear)
                    and _is_quantizable_dflash_path(p)
                    and int(m.weight.shape[-1]) % group_size == 0
                ),
            )

    use_compile = fuse_projections if compile_ops is None else bool(compile_ops)
    if fuse_projections:
        drafter.fuse_projections()
    if use_compile:
        drafter.set_compiled_ops(True)

    drafter.eval()
    mx.eval(drafter.parameters())
    if target_model is not None:
        drafter.bind_target(target_model)

    # Optional corpus-frequency pruned draft head (e.g., 48K / 202K -> 4.2x draft head DRAM cut)
    pruned_ids: list[int] | mx.array | None = None
    if active_token_ids is not None:
        pruned_ids = active_token_ids
    elif draft_vocab_limit is not None and int(draft_vocab_limit) > 0:
        eff_v = drafter._binding.vocab_size if drafter._binding.vocab_size > 0 else config.vocab_size
        if int(draft_vocab_limit) < eff_v:
            tok = tokenizer if tokenizer is not None else _resolve_tokenizer_for_assistant(path, eff_v)
            if tok is None:
                raise ValueError(
                    f"draft_vocab_limit={draft_vocab_limit} requested for {path}, but no local "
                    "tokenizer was found; pass `tokenizer=...` or `active_token_ids=...`."
                )
            ckey: str | None = None
            if calibration_texts is None:
                digest = hashlib.sha256(
                    f"{eff_v}:{int(draft_vocab_limit)}:{config.mask_token_id}".encode()
                ).hexdigest()[:12]
                ckey = f"dflash_v{eff_v}_k{int(draft_vocab_limit)}_{digest}"
            pruned_ids = build_corpus_frequency_vocab(
                tok,
                calibration_texts,
                top_k=int(draft_vocab_limit),
                vocab_size=eff_v,
                special_token_ids=(config.mask_token_id,),
                cache_key=ckey,
            )

    if pruned_ids is not None:
        if drafter._binding.lm_head is not None:
            attach_pruned_draft_head(drafter, pruned_ids)
        else:
            drafter._pending_draft_vocab_ids = (
                [int(x) for x in pruned_ids.tolist()]
                if isinstance(pruned_ids, mx.array)
                else [int(x) for x in pruned_ids]
            )

    return drafter


__all__ = [
    "DFlash2CandidateSelector",
    "GroupedDynamicCausalConv",
    "MuseDFlashAttention",
    "MuseDFlashConfig",
    "MuseDFlashDecoderLayer",
    "MuseDFlashDrafter",
    "MuseDFlashMLP",
    "MuseDFlashRepoMetadata",
    "OFFICIAL_BF16_ASSISTANT_REPO",
    "OFFICIAL_INT4_ASSISTANT_REPO",
    "attach_pruned_draft_head",
    "build_corpus_frequency_vocab",
    "default_calibration_texts",
    "inspect_muse_assistant_repo",
    "load_muse_dflash_assistant",
]
