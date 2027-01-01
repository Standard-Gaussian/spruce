"""Apple Silicon M5 Pro MLX-native quantization toolkit (`sg-oQ`).

Supports:
- Uniform quantization modes:
  - `affine` (2/3/4/5/6/8-bit, `group_size` in {32, 64, 128})
  - `mxfp4` (`group_size=32`, E8M0 scale, bias-free 4.25 bpw)
  - `nvfp4` (`group_size=16`, E4M3 scale, 4.50 bpw)
  - `mxfp8` (`group_size=32`, E8M0 scale, 8.25 bpw)
- QuaRot-style randomized Walsh-Hadamard outlier smoothing (`apply_hadamard_weight_smoothing`)
- Sensitivity-aware mixed-precision bit allocation (`sg-oQ`: `compute_layer_sensitivities`,
  `allocate_mixed_precision`, `quantize_model_mixed`)
- Verified `compression-v1` dense presets (`q4_hadamard_gs64`, `kquant_4.7b`,
  `sgoq_hadamard_4.7b`, `awq_q3`)
- Sparse MoE routing-frequency mixed precision (`moe_expert_oq`: `freq_6_4_2`, `freq_4_3_2`,
  `freq_4_3_1_ternary` with native `TQ1_0` cold experts & FP16 router/shared invariants)
- Empirical conflict matrix validator (`validate_compression_stack`)
- 64 GB Unified-Memory MacBook deployment profiles (`MAC64GB_DEPLOYMENT_PROFILES`)
- `lm_head` precision sweep (`sweep_lm_head_precision`) across 4/6/8/16-bit
- Quality regression gate (`evaluate_quant_gate`) checking perplexity delta, KL divergence,
  and top-1 token agreement.
"""

from __future__ import annotations

import copy
import math
import re
import time
import warnings as _warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx.utils import tree_flatten, tree_unflatten

from sg_infer.bench.telemetry import model_parameter_bytes
from sg_infer.config import APPLE_M5_PRO_BANDWIDTH_GBS
from sg_infer.engine.kernels.ternary_qgemv import (
    QK_K,
    TQ1_0_BPW,
    TernaryLinear,
    metal_tq1_0_gemm_m16,
    metal_tq1_0_gemv,
    quantize_tq1_0,
)

SUPPORTED_QUANT_MODES: dict[str, dict[str, Any]] = {
    "affine": {"bits": (2, 3, 4, 5, 6, 8), "group_sizes": (32, 64, 128), "default_bits": 4, "default_gs": 64},
    "mxfp4": {"bits": (4,), "group_sizes": (32,), "default_bits": 4, "default_gs": 32},
    "nvfp4": {"bits": (4,), "group_sizes": (16,), "default_bits": 4, "default_gs": 16},
    "mxfp8": {"bits": (8,), "group_sizes": (32,), "default_bits": 8, "default_gs": 32},
}

_LAYER_INDEX_RE = re.compile(r"(?:^|\.)(?:layers|blocks|h)\.(\d+)(?:\.|$)")


# ---------------------------------------------------------------------------
# Dataclasses & Metrics Helpers
# ---------------------------------------------------------------------------


@dataclass
class LayerSensitivity:
    """Per-layer quantization sensitivity and multi-bit error profile."""

    path: str
    num_params: int
    weight_shape: tuple[int, ...]
    dtype_bytes: int
    group_size: int
    is_embedding: bool = False
    is_lm_head: bool = False
    is_tied_lm_head: bool = False
    layer_index: int | None = None
    activation_rms: float = 0.0
    kl_alignment: float = 0.0
    output_mse_by_bits: dict[int, float] = field(default_factory=dict)
    output_sq_err_by_bits: dict[int, float] = field(default_factory=dict)
    weighted_error_by_bits: dict[int, float] = field(default_factory=dict)
    sensitivity: float = 0.0

    def error_at(self, bits: int) -> float:
        if bits in self.weighted_error_by_bits:
            return self.weighted_error_by_bits[bits]
        if bits in self.output_sq_err_by_bits:
            return self.output_sq_err_by_bits[bits]
        if bits in self.output_mse_by_bits:
            return self.output_mse_by_bits[bits] * max(self.weight_shape[0], 1)
        # Fallback exponential scaling (~4x error drop per extra bit)
        if self.weighted_error_by_bits:
            ref_b = min(self.weighted_error_by_bits.keys(), key=lambda b: abs(b - bits))
            return self.weighted_error_by_bits[ref_b] * (4.0 ** (ref_b - bits))
        return self.sensitivity * (4.0 ** (4 - bits))


class SensitivityMap(dict[str, LayerSensitivity]):
    """Dict mapping layer path -> `LayerSensitivity`, with model-level budget metadata."""

    def __init__(
        self,
        *args: Any,
        non_quantized_bytes: int = 0,
        non_quantized_params: int = 0,
        default_group_size: int = 64,
        default_mode: str = "affine",
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.non_quantized_bytes = int(non_quantized_bytes)
        self.non_quantized_params = int(non_quantized_params)
        self.default_group_size = int(default_group_size)
        self.default_mode = str(default_mode)


@dataclass
class QuantizationReport:
    """Exact byte footprint, effective bpw, and theoretical M5 Pro decode ceiling."""

    mode: str
    effective_bpw: float
    total_bytes: int
    total_params: int
    original_bytes: int
    compression_ratio: float
    theoretical_decode_tok_s: float
    peak_bandwidth_gbs: float = APPLE_M5_PRO_BANDWIDTH_GBS
    bit_histogram: dict[int, int] = field(default_factory=dict)
    param_histogram: dict[int, int] = field(default_factory=dict)
    layer_specs: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "effective_bpw": round(self.effective_bpw, 4),
            "total_bytes": self.total_bytes,
            "total_mb": round(self.total_bytes / (1024**2), 3),
            "total_params": self.total_params,
            "original_bytes": self.original_bytes,
            "compression_ratio": round(self.compression_ratio, 4),
            "theoretical_decode_tok_s": round(self.theoretical_decode_tok_s, 2),
            "peak_bandwidth_gbs": self.peak_bandwidth_gbs,
            "bit_histogram": self.bit_histogram,
            "param_histogram": self.param_histogram,
        }


@dataclass
class LMHeadSweepEntry:
    """Result for a single `lm_head` precision setting."""

    precision: str
    bits: int
    mode: str
    group_size: int | None
    kl_divergence: float
    top1_agreement_pct: float
    logits_mse: float
    nbytes: int
    bytes_saved: int
    latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "precision": self.precision,
            "bits": self.bits,
            "mode": self.mode,
            "group_size": self.group_size,
            "kl_divergence": round(self.kl_divergence, 6),
            "top1_agreement_pct": round(self.top1_agreement_pct, 3),
            "logits_mse": round(self.logits_mse, 6),
            "nbytes": self.nbytes,
            "bytes_saved": self.bytes_saved,
            "bytes_saved_mb": round(self.bytes_saved / (1024**2), 3),
            "latency_ms": round(self.latency_ms, 4),
        }


@dataclass
class QuantGateResult:
    """Quality regression gate outcome comparing quantized model vs full precision."""

    fp_ppl: float
    quant_ppl: float
    ppl_delta: float
    ppl_delta_pct: float
    top1_agreement_pct: float
    mean_kl_div: float
    logits_mse: float
    num_tokens: int
    passed: bool
    failure_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "fp_ppl": round(self.fp_ppl, 4),
            "quant_ppl": round(self.quant_ppl, 4),
            "ppl_delta": round(self.ppl_delta, 4),
            "ppl_delta_pct": round(self.ppl_delta_pct, 4),
            "top1_agreement_pct": round(self.top1_agreement_pct, 3),
            "mean_kl_div": round(self.mean_kl_div, 6),
            "logits_mse": round(self.logits_mse, 6),
            "num_tokens": self.num_tokens,
            "passed": self.passed,
            "failure_reasons": self.failure_reasons,
        }


def validate_quant_mode(mode: str, bits: int | None = None, group_size: int | None = None) -> tuple[str, int, int]:
    """Validate and resolve defaults for `affine`, `mxfp4`, `nvfp4`, and `mxfp8`."""
    if mode not in SUPPORTED_QUANT_MODES:
        raise ValueError(f"Unsupported quant mode {mode!r}; supported: {tuple(SUPPORTED_QUANT_MODES)}")
    spec = SUPPORTED_QUANT_MODES[mode]
    b = spec["default_bits"] if bits is None else int(bits)
    gs = spec["default_gs"] if group_size is None else int(group_size)
    if b not in spec["bits"]:
        raise ValueError(f"Mode {mode!r} does not support bits={b}; allowed: {spec['bits']}")
    if gs not in spec["group_sizes"]:
        raise ValueError(f"Mode {mode!r} does not support group_size={gs}; allowed: {spec['group_sizes']}")
    return mode, b, gs


def layer_effective_bpw(
    bits: int,
    group_size: int,
    mode: str = "affine",
    dtype_bytes: int = 2,
) -> float:
    """Exact storage bits-per-weight including per-group scales (and biases for affine)."""
    if bits >= 16 or bits <= 0:
        return float(dtype_bytes * 8)
    mode, b, gs = validate_quant_mode(mode, bits=bits, group_size=group_size)
    if mode == "mxfp4":
        return 4.0 + 8.0 / 32.0  # 4.25 bpw (E8M0 uint8 scale, no bias)
    if mode == "nvfp4":
        return 4.0 + 8.0 / 16.0  # 4.50 bpw (E4M3 uint8 scale, no bias)
    if mode == "mxfp8":
        return 8.0 + 8.0 / 32.0  # 8.25 bpw (E8M0 uint8 scale, no bias)
    # affine: `bits` packed + 1 scale + 1 bias of size `dtype_bytes` per `group_size` weights
    return float(b) + (2.0 * dtype_bytes * 8.0) / float(gs)


def count_model_parameters(model: nn.Module) -> int:
    """Count logical scalar parameters in an MLX model (handling packed quantized & ternary weights)."""
    leaves = tree_flatten(model.leaf_modules(), is_leaf=nn.Module.is_module)
    total = 0
    for _, mod in leaves:
        if hasattr(mod, "weight_blocks") and hasattr(mod, "logical_num_params"):
            total += int(mod.logical_num_params)
            if "bias" in mod and isinstance(mod["bias"], mx.array):
                total += int(mod["bias"].size)
        elif hasattr(mod, "weight_blocks") and hasattr(mod, "in_features") and hasattr(mod, "out_features"):
            total += int(mod.out_features) * int(mod.in_features)
            if "bias" in mod and isinstance(mod["bias"], mx.array):
                total += int(mod["bias"].size)
        elif hasattr(mod, "bits") and hasattr(mod, "weight"):
            total += int(mod.weight.size) * 32 // int(mod.bits)
            if hasattr(mod, "bias") and isinstance(mod.bias, mx.array):
                total += int(mod.bias.size)
        else:
            for _, arr in tree_flatten(mod.parameters()):
                if isinstance(arr, mx.array):
                    total += int(arr.size)
    return total


def compute_model_bpw(model: nn.Module) -> tuple[float, int, int]:
    """Return `(effective_bpw, total_bytes, total_params)` for an MLX model."""
    total_bytes = model_parameter_bytes(model)
    total_params = count_model_parameters(model)
    bpw = (total_bytes * 8.0 / total_params) if total_params > 0 else 0.0
    return bpw, total_bytes, total_params


def theoretical_decode_ceiling_tok_s(
    total_bytes: int,
    peak_bandwidth_gbs: float = APPLE_M5_PRO_BANDWIDTH_GBS,
) -> float:
    """Batch=1 memory-bandwidth decode ceiling (tok/s) at peak Apple Silicon bandwidth."""
    if total_bytes <= 0:
        return 0.0
    return (peak_bandwidth_gbs * 1e9) / float(total_bytes)


def _parse_layer_index(path: str) -> int | None:
    m = _LAYER_INDEX_RE.search(path)
    return int(m.group(1)) if m else None


def _is_lm_head_path(path: str) -> bool:
    last = path.split(".")[-1]
    return last in ("lm_head", "output")


def _normalize_token_batches(calibration_token_batches: Any) -> list[mx.array]:
    """Normalize token batches (2D array, list of 1D/2D arrays or int lists) into `[B, S]` int32 arrays."""
    if isinstance(calibration_token_batches, mx.array):
        if calibration_token_batches.ndim == 1:
            return [calibration_token_batches[None, :].astype(mx.int32)]
        if calibration_token_batches.ndim == 2:
            return [calibration_token_batches.astype(mx.int32)]
        raise ValueError(f"Expected 1D or 2D token array, got shape {calibration_token_batches.shape}")

    batches: list[mx.array] = []
    for item in calibration_token_batches:
        arr = item if isinstance(item, mx.array) else mx.array(item, dtype=mx.int32)
        if arr.ndim == 1:
            arr = arr[None, :]
        elif arr.ndim != 2:
            raise ValueError(f"Expected 1D or 2D token batch, got shape {arr.shape}")
        batches.append(arr.astype(mx.int32))
    if not batches:
        raise ValueError("calibration_token_batches must be non-empty")
    return batches


def _kl_div_from_logits(fp_logits: mx.array, q_logits: mx.array) -> mx.array:
    """Exact token-level KL(p_fp || p_q) computed in float32, shape `[...,]`."""
    fp_f32 = fp_logits.astype(mx.float32)
    q_f32 = q_logits.astype(mx.float32)
    log_p = nn.log_softmax(fp_f32, axis=-1)
    log_q = nn.log_softmax(q_f32, axis=-1)
    p = mx.exp(log_p)
    kl = mx.sum(p * (log_p - log_q), axis=-1)
    return mx.maximum(kl, 0.0)


# ---------------------------------------------------------------------------
# 1. Uniform Quantization
# ---------------------------------------------------------------------------


def quantize_model_uniform(
    model: nn.Module,
    mode: str = "affine",
    bits: int | None = None,
    group_size: int | None = None,
    *,
    quantize_embeddings: bool = True,
    quantize_lm_head: bool = True,
    inplace: bool = False,
    peak_bandwidth_gbs: float = APPLE_M5_PRO_BANDWIDTH_GBS,
) -> tuple[nn.Module, QuantizationReport]:
    """Apply uniform quantization (`affine`, `mxfp4`, `nvfp4`, `mxfp8`) to an MLX model."""
    mode, b, gs = validate_quant_mode(mode, bits=bits, group_size=group_size)
    orig_bytes = model_parameter_bytes(model)
    q_model = model if inplace else copy.deepcopy(model)
    layer_specs: dict[str, dict[str, Any]] = {}

    def predicate(path: str, mod: nn.Module) -> bool | dict[str, Any]:
        if not hasattr(mod, "to_quantized") or not hasattr(mod, "weight"):
            return False
        if isinstance(mod, nn.Embedding) and not quantize_embeddings:
            return False
        if _is_lm_head_path(path) and not quantize_lm_head:
            return False
        if int(mod.weight.shape[-1]) % gs != 0:
            return False
        spec = {"bits": b, "group_size": gs, "mode": mode}
        layer_specs[path] = spec
        return spec

    nn.quantize(q_model, group_size=gs, bits=b, mode=mode, class_predicate=predicate)
    mx.eval(q_model.parameters())
    return q_model, _build_quant_report(
        q_model,
        mode=mode,
        original_bytes=orig_bytes,
        layer_specs=layer_specs,
        peak_bandwidth_gbs=peak_bandwidth_gbs,
    )


def _build_quant_report(
    q_model: nn.Module,
    *,
    mode: str,
    original_bytes: int,
    layer_specs: dict[str, dict[str, Any]],
    peak_bandwidth_gbs: float = APPLE_M5_PRO_BANDWIDTH_GBS,
) -> QuantizationReport:
    bpw, total_bytes, total_params = compute_model_bpw(q_model)
    bit_hist: dict[int, int] = {}
    param_hist: dict[int, int] = {}
    for _, mod in tree_flatten(q_model.leaf_modules(), is_leaf=nn.Module.is_module):
        if hasattr(mod, "weight_blocks") and hasattr(mod, "logical_num_params"):
            n_p = int(mod.logical_num_params)
            n_items = int(getattr(mod, "num_experts", 1))
            bit_hist[1] = bit_hist.get(1, 0) + n_items
            param_hist[1] = param_hist.get(1, 0) + n_p
        elif hasattr(mod, "weight_blocks") and hasattr(mod, "in_features") and hasattr(mod, "out_features"):
            n_p = int(mod.out_features) * int(mod.in_features)
            bit_hist[1] = bit_hist.get(1, 0) + 1
            param_hist[1] = param_hist.get(1, 0) + n_p
        elif hasattr(mod, "bits") and hasattr(mod, "weight"):
            b = int(mod.bits)
            n_p = int(mod.weight.size) * 32 // b
            n_items = int(getattr(mod, "num_experts", 1)) if hasattr(mod, "is_expert_tier") else 1
            bit_hist[b] = bit_hist.get(b, 0) + n_items
            param_hist[b] = param_hist.get(b, 0) + n_p
    compression = original_bytes / total_bytes if total_bytes > 0 else 1.0
    ceiling = theoretical_decode_ceiling_tok_s(total_bytes, peak_bandwidth_gbs=peak_bandwidth_gbs)
    return QuantizationReport(
        mode=mode,
        effective_bpw=bpw,
        total_bytes=total_bytes,
        total_params=total_params,
        original_bytes=original_bytes,
        compression_ratio=compression,
        theoretical_decode_tok_s=ceiling,
        peak_bandwidth_gbs=peak_bandwidth_gbs,
        bit_histogram=dict(sorted(bit_hist.items())),
        param_histogram=dict(sorted(param_hist.items())),
        layer_specs=layer_specs,
    )


# ---------------------------------------------------------------------------
# 2. QuaRot-style Randomized Walsh-Hadamard Outlier Smoothing
# ---------------------------------------------------------------------------


def _is_native_hadamard_size(n: int, *, require_involutive: bool = True, max_pow2: int = 8192) -> bool:
    """Check whether `mx.hadamard_transform` natively and accurately supports size `n`.

    MLX natively supports `n = m * 2^k` for `m in (1, 12, 20, 28)` and `2^k <= max_pow2`.
    Note: `m in (1, 12)` are symmetric & involutive (`H^2 = I`), while `m in (20, 28)`
    are orthogonal (`(Hx)(Hw)^T = xw^T`) but not symmetric.
    """
    if n <= 1:
        return False
    allowed_m = (1, 12) if require_involutive else (1, 12, 20, 28)
    for m in allowed_m:
        if n % m == 0:
            q = n // m
            if q > 0 and (q & (q - 1)) == 0 and q <= max_pow2:
                return True
    return False


def resolve_hadamard_block_size(
    dim: int,
    block_size: int | None = None,
    *,
    require_involutive: bool = True,
) -> int:
    """Resolve the largest supported Hadamard block size dividing `dim`."""
    if block_size is not None:
        if block_size <= 1 or dim % block_size != 0:
            raise ValueError(f"block_size={block_size} must divide dim={dim} and be > 1")
        if not _is_native_hadamard_size(block_size, require_involutive=require_involutive):
            raise ValueError(
                f"block_size={block_size} is not a supported MLX Hadamard size "
                f"(require_involutive={require_involutive})"
            )
        return block_size

    if _is_native_hadamard_size(dim, require_involutive=require_involutive):
        return dim

    # Try largest factor of the form m * 2^k dividing dim
    allowed_m = (1, 12) if require_involutive else (1, 12, 20, 28)
    best = 0
    for m in allowed_m:
        if dim % m != 0:
            continue
        q = dim // m
        # Largest power of 2 dividing q, capped at 8192
        pow2 = q & -q
        pow2 = min(pow2, 8192)
        cand = m * pow2
        if cand > best and _is_native_hadamard_size(cand, require_involutive=require_involutive):
            best = cand
    if best <= 1:
        raise ValueError(f"Dimension {dim} has no valid Hadamard block divisor > 1")
    return best


def generate_rademacher_signs(dim: int, seed: int = 42, dtype: mx.Dtype = mx.float32) -> mx.array:
    """Generate deterministic random signs `s in {-1, +1}^dim` for randomized Hadamard rotation."""
    key = mx.random.key(seed)
    bits = mx.random.bernoulli(0.5, shape=(dim,), key=key)
    signs = mx.where(bits, mx.array(1.0, dtype=dtype), mx.array(-1.0, dtype=dtype))
    return signs


def hadamard_rotate(
    x: mx.array,
    signs: mx.array,
    block_size: int | None = None,
) -> mx.array:
    """Apply orthonormal randomized Walsh-Hadamard transform `R(x) = H (x * signs)` along axis=-1."""
    dim = int(x.shape[-1])
    bs = resolve_hadamard_block_size(dim, block_size=block_size, require_involutive=True)
    orig_dtype = x.dtype
    y = x.astype(mx.float32) * signs.astype(mx.float32)
    if bs == dim:
        rot = mx.hadamard_transform(y)
    else:
        orig_shape = y.shape
        rot = mx.hadamard_transform(y.reshape(*orig_shape[:-1], dim // bs, bs)).reshape(orig_shape)
    return rot.astype(orig_dtype)


def hadamard_unrotate(
    y: mx.array,
    signs: mx.array,
    block_size: int | None = None,
) -> mx.array:
    """Exact inverse of `hadamard_rotate` (`R^{-1}(y) = (H y) * signs`) for involutive blocks."""
    dim = int(y.shape[-1])
    bs = resolve_hadamard_block_size(dim, block_size=block_size, require_involutive=True)
    orig_dtype = y.dtype
    y_f32 = y.astype(mx.float32)
    if bs == dim:
        inv = mx.hadamard_transform(y_f32)
    else:
        orig_shape = y_f32.shape
        inv = mx.hadamard_transform(y_f32.reshape(*orig_shape[:-1], dim // bs, bs)).reshape(orig_shape)
    return (inv * signs.astype(mx.float32)).astype(orig_dtype)


# Alias for readability when pairing with smoothed weights
rotate_activations = hadamard_rotate


class HadamardLinear(nn.Module):
    """Linear (or QuantizedLinear) layer with QuaRot randomized Walsh-Hadamard input rotation."""

    def __init__(
        self,
        linear: nn.Module,
        signs: mx.array,
        block_size: int,
    ) -> None:
        super().__init__()
        self.linear = linear
        self.signs = signs
        self.block_size = int(block_size)

    def __call__(self, x: mx.array) -> mx.array:
        x_rot = hadamard_rotate(x, self.signs, block_size=self.block_size)
        return self.linear(x_rot)

    def to_quantized(
        self,
        group_size: int = 64,
        bits: int = 4,
        mode: str = "affine",
    ) -> HadamardLinear:
        """Quantize the smoothed inner linear layer while preserving the input Hadamard rotation."""
        q_inner = self.linear.to_quantized(group_size=group_size, bits=bits, mode=mode)
        return HadamardLinear(q_inner, self.signs, self.block_size)


def apply_hadamard_weight_smoothing(
    weight_or_layer: mx.array | nn.Linear,
    seed: int = 42,
    block_size: int | None = None,
) -> tuple[mx.array, mx.array] | HadamardLinear:
    """Apply QuaRot-style randomized Walsh-Hadamard rotation along input channels (`axis=-1`).

    Flattens heavy-tailed channel outliers before low-bit (3-bit / 4-bit) quantization while
    preserving exact inner products `(R(x)) (R(w))^T = x w^T`.

    - If given an `mx.array` weight `[d_out, d_in]`, returns `(w_smoothed, signs)`.
    - If given an `nn.Linear`, returns a `HadamardLinear` module with smoothed weights and
      paired activation rotation.
    """
    if isinstance(weight_or_layer, nn.Linear):
        w = weight_or_layer.weight
        dim = int(w.shape[-1])
        bs = resolve_hadamard_block_size(dim, block_size=block_size, require_involutive=True)
        signs = generate_rademacher_signs(dim, seed=seed, dtype=w.dtype)
        w_rot = hadamard_rotate(w, signs, block_size=bs)

        has_bias = "bias" in weight_or_layer and weight_or_layer.bias is not None
        new_lin = nn.Linear(dim, int(w.shape[0]), bias=has_bias)
        new_lin.weight = w_rot
        if has_bias:
            new_lin.bias = weight_or_layer.bias
        return HadamardLinear(new_lin, signs, block_size=bs)

    if isinstance(weight_or_layer, mx.array):
        if weight_or_layer.ndim < 2:
            raise ValueError(f"Expected weight with ndim >= 2, got shape {weight_or_layer.shape}")
        dim = int(weight_or_layer.shape[-1])
        bs = resolve_hadamard_block_size(dim, block_size=block_size, require_involutive=True)
        signs = generate_rademacher_signs(dim, seed=seed, dtype=weight_or_layer.dtype)
        w_rot = hadamard_rotate(weight_or_layer, signs, block_size=bs)
        return w_rot, signs

    raise TypeError(f"Expected mx.array or nn.Linear, got {type(weight_or_layer).__name__}")


# ---------------------------------------------------------------------------
# 3. Sensitivity-Aware Mixed-Precision Allocator (`sg-oQ`)
# ---------------------------------------------------------------------------


class _LinearActivationCatcher(nn.Module):
    """Lightweight forward wrapper recording input activations for a linear layer."""

    def __init__(self, wrapped: nn.Linear, max_tokens: int = 256) -> None:
        super().__init__()
        self._wrapped = wrapped
        self._max_tokens = max_tokens
        self.samples: list[mx.array] = []
        self._collected = 0

    def __call__(self, x: mx.array) -> mx.array:
        if self._collected < self._max_tokens:
            flat = x.reshape(-1, int(x.shape[-1]))
            need = self._max_tokens - self._collected
            if int(flat.shape[0]) > need:
                stride = max(1, int(flat.shape[0]) // need)
                flat = flat[::stride][:need]
            self.samples.append(mx.stop_gradient(flat))
            self._collected += int(flat.shape[0])
        return self._wrapped(x)


class _EmbeddingActivationCatcher(nn.Module):
    """Forward wrapper recording token IDs and tied `as_linear` hidden states."""

    def __init__(self, wrapped: nn.Embedding, max_tokens: int = 256) -> None:
        super().__init__()
        self._wrapped = wrapped
        self._max_tokens = max_tokens
        self.token_samples: list[mx.array] = []
        self.linear_samples: list[mx.array] = []
        self._collected_tokens = 0
        self._collected_linear = 0

    def __call__(self, x: mx.array) -> mx.array:
        if self._collected_tokens < self._max_tokens:
            flat = x.reshape(-1)
            need = self._max_tokens - self._collected_tokens
            take = flat[:need]
            self.token_samples.append(mx.stop_gradient(take))
            self._collected_tokens += int(take.shape[0])
        return self._wrapped(x)

    def as_linear(self, x: mx.array) -> mx.array:
        if self._collected_linear < self._max_tokens:
            flat = x.reshape(-1, int(x.shape[-1]))
            need = self._max_tokens - self._collected_linear
            if int(flat.shape[0]) > need:
                stride = max(1, int(flat.shape[0]) // need)
                flat = flat[::stride][:need]
            self.linear_samples.append(mx.stop_gradient(flat))
            self._collected_linear += int(flat.shape[0])
        return self._wrapped.as_linear(x)


def _qdq_weight(w: mx.array, bits: int, group_size: int, mode: str = "affine") -> mx.array:
    """Quantize and immediately dequantize weight tensor `w`."""
    q = mx.quantize(w, group_size=group_size, bits=bits, mode=mode)
    return mx.dequantize(*q, group_size=group_size, bits=bits, mode=mode)


class _FisherShapeCatcher(nn.Module):
    """Records input activations and output shapes during Fisher calibration forward pass."""

    def __init__(
        self,
        path: str,
        wrapped: nn.Module,
        local_lx: dict[str, mx.array],
        lin_shapes: dict[str, tuple[int, ...]],
        local_et: dict[str, mx.array],
        emb_shapes: dict[str, tuple[int, ...]],
        tied_set: set[str],
    ) -> None:
        super().__init__()
        self._p = path
        self._w = wrapped
        self._local_lx = local_lx
        self._lin_shapes = lin_shapes
        self._local_et = local_et
        self._emb_shapes = emb_shapes
        self._tied_set = tied_set

    def __call__(self, x: mx.array) -> mx.array:
        y = self._w(x)
        if isinstance(self._w, nn.Linear):
            self._local_lx[self._p] = mx.stop_gradient(x.reshape(-1, int(x.shape[-1])))
            self._lin_shapes[self._p] = tuple(int(d) for d in y.shape)
        elif isinstance(self._w, nn.Embedding):
            self._local_et[self._p] = mx.stop_gradient(x.reshape(-1))
            self._emb_shapes[self._p] = tuple(int(d) for d in y.shape)
        return y

    def as_linear(self, x: mx.array) -> mx.array:
        self._tied_set.add(self._p)
        self._local_lx[self._p] = mx.stop_gradient(x.reshape(-1, int(x.shape[-1])))
        y = self._w.as_linear(x)
        self._lin_shapes[self._p] = tuple(int(d) for d in y.shape)
        return y


class _FisherDeltaInject(nn.Module):
    """Injects differentiable zero perturbations `y + delta` to read exact `dL / dy`."""

    def __init__(
        self,
        path: str,
        wrapped: nn.Module,
        d_lin: dict[str, mx.array],
        d_emb: dict[str, mx.array],
    ) -> None:
        super().__init__()
        self._p = path
        self._w = wrapped
        self._d_lin = d_lin
        self._d_emb = d_emb

    def __call__(self, x: mx.array) -> mx.array:
        y = self._w(x)
        if isinstance(self._w, nn.Linear) and self._p in self._d_lin:
            return y + self._d_lin[self._p].astype(y.dtype)
        if isinstance(self._w, nn.Embedding) and self._p in self._d_emb:
            return y + self._d_emb[self._p].astype(y.dtype)
        return y

    def as_linear(self, x: mx.array) -> mx.array:
        y = self._w.as_linear(x)
        if self._p in self._d_lin:
            return y + self._d_lin[self._p].astype(y.dtype)
        return y


def _run_fisher_grad_step(
    model: nn.Module,
    inp: mx.array,
    tgt: mx.array | None,
    self_tgt: mx.array,
    deltas_lin: dict[str, mx.array],
    deltas_emb: dict[str, mx.array],
    flat_leaves: list[tuple[str, nn.Module]],
    orig_leaves: Any,
    quantizable_mods: dict[str, nn.Module],
) -> tuple[dict[str, mx.array], dict[str, mx.array]]:
    def loss_fn(d_lin: dict[str, mx.array], d_emb: dict[str, mx.array]) -> mx.array:
        inj_items = [
            (p, _FisherDeltaInject(p, m, d_lin, d_emb) if p in quantizable_mods else m)
            for p, m in flat_leaves
        ]
        model.update_modules(tree_unflatten(inj_items))
        try:
            out = model(inp).astype(mx.float32)
        finally:
            model.update_modules(orig_leaves)

        if tgt is not None:
            return nn.losses.cross_entropy(out, tgt, reduction="sum")
        return nn.losses.cross_entropy(out, self_tgt, reduction="sum")

    g_lin, g_emb = mx.grad(loss_fn, argnums=(0, 1))(deltas_lin, deltas_emb)
    mx.eval(g_lin, g_emb)
    return g_lin, g_emb


def _capture_output_fisher_stats(
    model: nn.Module,
    batches: list[mx.array],
    flat_leaves: list[tuple[str, nn.Module]],
    orig_leaves: Any,
    quantizable_mods: dict[str, nn.Module],
    max_calib_tokens: int,
    use_fisher: bool,
    max_fisher_batches: int,
) -> tuple[
    dict[str, list[mx.array]],
    dict[str, list[mx.array]],
    dict[str, list[mx.array]],
    dict[str, list[mx.array]],
    set[str],
]:
    """Capture per-layer activations `X` and (optionally) exact per-token output Fisher gradients `dL/dy`.

    Uses zero-valued additive output perturbations (`y + delta`) on the UNPERTURBED FP model
    so gradients have exact consistent units across all linear layers, tied `as_linear` heads,
    and input embeddings, with zero cross-layer perturbation noise.
    """
    lin_x: dict[str, list[mx.array]] = {p: [] for p in quantizable_mods}
    lin_g: dict[str, list[mx.array]] = {p: [] for p in quantizable_mods}
    emb_tok: dict[str, list[mx.array]] = {p: [] for p in quantizable_mods}
    emb_g: dict[str, list[mx.array]] = {p: [] for p in quantizable_mods}
    tied_set: set[str] = set()

    collected_tokens = 0
    for b_idx, batch in enumerate(batches):
        if collected_tokens >= max_calib_tokens:
            break
        use_next_tok = int(batch.shape[1]) >= 2
        inp = batch[:, :-1] if use_next_tok else batch
        tgt = batch[:, 1:] if use_next_tok else None

        lin_shapes: dict[str, tuple[int, ...]] = {}
        emb_shapes: dict[str, tuple[int, ...]] = {}
        local_lx: dict[str, mx.array] = {}
        local_et: dict[str, mx.array] = {}

        wrapped_items = [
            (
                p,
                _FisherShapeCatcher(p, m, local_lx, lin_shapes, local_et, emb_shapes, tied_set)
                if p in quantizable_mods
                else m,
            )
            for p, m in flat_leaves
        ]
        model.update_modules(tree_unflatten(wrapped_items))
        try:
            fp_logits = model(inp)
            mx.eval(fp_logits)
        finally:
            model.update_modules(orig_leaves)

        run_grad = use_fisher and (b_idx < max(1, max_fisher_batches))
        if run_grad and (lin_shapes or emb_shapes):
            self_tgt = mx.stop_gradient(mx.argmax(fp_logits, axis=-1))
            deltas_lin = {p: mx.zeros(sh, dtype=mx.float32) for p, sh in lin_shapes.items()}
            deltas_emb = {p: mx.zeros(sh, dtype=mx.float32) for p, sh in emb_shapes.items()}
            g_lin, g_emb = _run_fisher_grad_step(
                model=model,
                inp=inp,
                tgt=tgt,
                self_tgt=self_tgt,
                deltas_lin=deltas_lin,
                deltas_emb=deltas_emb,
                flat_leaves=flat_leaves,
                orig_leaves=orig_leaves,
                quantizable_mods=quantizable_mods,
            )
            for p in lin_shapes:
                lin_x[p].append(local_lx[p])
                lin_g[p].append(g_lin[p].reshape(-1, int(g_lin[p].shape[-1])))
            for p in emb_shapes:
                emb_tok[p].append(local_et[p])
                emb_g[p].append(g_emb[p].reshape(-1, int(g_emb[p].shape[-1])))
        else:
            for p in lin_shapes:
                lin_x[p].append(local_lx[p])
            for p in emb_shapes:
                emb_tok[p].append(local_et[p])

        collected_tokens += int(inp.size)

    return lin_x, lin_g, emb_tok, emb_g, tied_set


def compute_layer_sensitivities(
    model: nn.Module,
    calibration_token_batches: Sequence[mx.array] | mx.array,
    *,
    candidate_bits: tuple[int, ...] = (3, 4, 5, 6, 8),
    group_size: int = 64,
    mode: str = "affine",
    max_calib_tokens: int = 256,
    use_kl_proxy: bool = True,
    max_kl_batches: int = 3,
    include_embeddings: bool = True,
    use_hadamard: bool = False,
    hadamard_block_size: int | None = 128,
    hadamard_seed: int = 42,
) -> SensitivityMap:
    """Compute activation-weighted & Output-Fisher quantization sensitivity per layer.

    Captures real calibration activations `X_l` and exact per-token output Fisher
    gradients `g_{y_l} = dL / dy_l` on the unperturbed full-precision model, then
    evaluates exact multi-bit quantization error across every candidate bit-width
    `{3, 4, 5, 6, 8}`:
        `E_l(b) = mean_t sum_o (g_{y_l,t,o} * (X_{l,t} (W_l - W_hat_l(b))^T)_o)^2`
    When `use_kl_proxy=False`, uses pure activation-weighted output squared error
    `mean_t ||X_{l,t} (W_l - W_hat_l(b))^T||_2^2`.
    """
    batches = _normalize_token_batches(calibration_token_batches)
    cand_bits = tuple(sorted({int(b) for b in candidate_bits}))

    orig_leaves = model.leaf_modules()
    flat_leaves = tree_flatten(orig_leaves, is_leaf=nn.Module.is_module)

    quantizable_mods: dict[str, nn.Module] = {}
    non_quant_bytes = 0
    non_quant_params = 0

    for path, mod in flat_leaves:
        if isinstance(mod, nn.Linear) and int(mod.weight.shape[-1]) % group_size == 0:
            quantizable_mods[path] = mod
            if hasattr(mod, "bias") and isinstance(mod.bias, mx.array):
                non_quant_bytes += int(mod.bias.nbytes)
                non_quant_params += int(mod.bias.size)
        elif (
            include_embeddings
            and isinstance(mod, nn.Embedding)
            and int(mod.weight.shape[-1]) % group_size == 0
        ):
            quantizable_mods[path] = mod
        else:
            for _, arr in tree_flatten(mod.parameters()):
                if isinstance(arr, mx.array):
                    non_quant_bytes += int(arr.nbytes)
                    non_quant_params += int(arr.size)

    lin_x, lin_g, emb_tok, emb_g, tied_set = _capture_output_fisher_stats(
        model=model,
        batches=batches,
        flat_leaves=flat_leaves,
        orig_leaves=orig_leaves,
        quantizable_mods=quantizable_mods,
        max_calib_tokens=max_calib_tokens,
        use_fisher=use_kl_proxy,
        max_fisher_batches=max_kl_batches,
    )

    # Confirm whether Fisher gradients were collected cleanly so units stay 100% consistent across all layers
    has_fisher = use_kl_proxy and (
        any(len(v) > 0 for v in lin_g.values()) or any(len(v) > 0 for v in emb_g.values())
    )

    sens_map = SensitivityMap(
        non_quantized_bytes=non_quant_bytes,
        non_quantized_params=non_quant_params,
        default_group_size=group_size,
        default_mode=mode,
    )

    for path, mod in quantizable_mods.items():
        w = mod.weight
        w_shape = tuple(int(d) for d in w.shape)
        num_params = int(w.size)
        dtype_bytes = int(w.dtype.size)
        is_emb = isinstance(mod, nn.Embedding)
        is_tied_lm_head = path in tied_set

        x_act = mx.concatenate(lin_x[path], axis=0).astype(mx.float32) if lin_x[path] else None
        g_lin = mx.concatenate(lin_g[path], axis=0).astype(mx.float32) if lin_g[path] else None
        t_ids = mx.concatenate(emb_tok[path], axis=0) if emb_tok[path] else None
        g_emb = mx.concatenate(emb_g[path], axis=0).astype(mx.float32) if emb_g[path] else None

        if x_act is not None and int(x_act.shape[0]) > max_calib_tokens:
            x_act = x_act[:max_calib_tokens]
            if g_lin is not None:
                g_lin = g_lin[:max_calib_tokens]
        if g_lin is not None and x_act is not None and int(g_lin.shape[0]) < int(x_act.shape[0]):
            x_act = x_act[: int(g_lin.shape[0])]

        if t_ids is not None and int(t_ids.shape[0]) > max_calib_tokens:
            t_ids = t_ids[:max_calib_tokens]
            if g_emb is not None:
                g_emb = g_emb[:max_calib_tokens]
        if g_emb is not None and t_ids is not None and int(g_emb.shape[0]) < int(t_ids.shape[0]):
            t_ids = t_ids[: int(g_emb.shape[0])]

        act_rms = float(mx.sqrt(mx.mean(x_act * x_act)).item()) if x_act is not None else 1.0
        mse_by_bits: dict[int, float] = {}
        sq_err_by_bits: dict[int, float] = {}
        weighted_by_bits: dict[int, float] = {}

        # Optional post-Hadamard distortion profiling (exact via orthogonality: R(x) (R(W) - Q(R(W)))^T)
        w_eval = w
        x_eval = x_act
        if use_hadamard and isinstance(mod, nn.Linear):
            eff_bs = _safe_hadamard_block_size(w_shape[-1], hadamard_block_size)
            if eff_bs is not None:
                signs_h = generate_rademacher_signs(w_shape[-1], seed=hadamard_seed, dtype=w.dtype)
                w_eval = hadamard_rotate(w, signs_h, block_size=eff_bs)
                if x_eval is not None:
                    x_eval = hadamard_rotate(x_eval, signs_h, block_size=eff_bs)

        for b in cand_bits:
            w_hat = _qdq_weight(w_eval, bits=b, group_size=group_size, mode=mode)
            dw = (w_eval - w_hat).astype(mx.float32)

            total_sq = 0.0
            total_fisher = 0.0
            denom_out = 0

            if x_eval is not None:
                d_out = w_shape[0]
                denom_out += d_out
                if d_out > 16384:
                    row_chunk = 8192
                    for r0 in range(0, d_out, row_chunk):
                        dy_c = mx.matmul(x_eval, dw[r0 : r0 + row_chunk].T)
                        total_sq += float(mx.mean(mx.sum(dy_c * dy_c, axis=-1)).item())
                        if has_fisher and g_lin is not None:
                            gc = g_lin[:, r0 : r0 + row_chunk]
                            total_fisher += float(mx.mean(mx.sum((gc * dy_c) ** 2, axis=-1)).item())
                else:
                    dy = mx.matmul(x_eval, dw.T)
                    total_sq += float(mx.mean(mx.sum(dy * dy, axis=-1)).item())
                    if has_fisher and g_lin is not None:
                        total_fisher += float(mx.mean(mx.sum((g_lin * dy) ** 2, axis=-1)).item())

            if t_ids is not None and is_emb:
                denom_out += w_shape[-1]
                de = dw[t_ids]
                total_sq += float(mx.mean(mx.sum(de * de, axis=-1)).item())
                if has_fisher and g_emb is not None:
                    total_fisher += float(mx.mean(mx.sum((g_emb * de) ** 2, axis=-1)).item())

            if denom_out == 0:
                total_sq = float(mx.sum(dw * dw).item()) / max(w_shape[-1], 1)
                denom_out = max(w_shape[0], 1)
                total_fisher = 0.0

            mse_by_bits[b] = total_sq / float(max(denom_out, 1))
            sq_err_by_bits[b] = total_sq
            weighted_by_bits[b] = total_fisher if has_fisher else total_sq

        low_b = cand_bits[0]
        high_b = cand_bits[-1]
        ref_b = 4 if 4 in cand_bits else low_b
        sens_scalar = (weighted_by_bits[low_b] - weighted_by_bits[high_b]) / max(num_params / 1e6, 1e-6)

        sens_map[path] = LayerSensitivity(
            path=path,
            num_params=num_params,
            weight_shape=w_shape,
            dtype_bytes=dtype_bytes,
            group_size=group_size,
            is_embedding=is_emb,
            is_lm_head=_is_lm_head_path(path) or is_tied_lm_head,
            is_tied_lm_head=is_tied_lm_head,
            layer_index=_parse_layer_index(path),
            activation_rms=act_rms,
            kl_alignment=weighted_by_bits[ref_b] if has_fisher else 0.0,
            output_mse_by_bits=mse_by_bits,
            output_sq_err_by_bits=sq_err_by_bits,
            weighted_error_by_bits=weighted_by_bits,
            sensitivity=sens_scalar,
        )

    return sens_map


def allocate_mixed_precision(
    sensitivities: dict[str, LayerSensitivity],
    target_bpw: float = 3.8,
    protect_lm_head_bits: int = 6,
    protect_first_last: bool = True,
    *,
    candidate_bits: tuple[int, ...] = (3, 4, 5, 6, 8),
    group_size: int | None = None,
    mode: str = "affine",
    first_last_min_bits: int = 4,
    non_quantized_bytes: int | None = None,
    non_quantized_params: int | None = None,
) -> dict[str, int]:
    """Greedy budget-constrained `sg-oQ` bit allocator assigning `{3, 4, 5, 6, 8}` bits per layer.

    Maximizes total weighted quantization error reduction per added byte while honoring
    `protect_lm_head_bits`, `protect_first_last`, and the `target_bpw` storage budget.
    """
    if not sensitivities:
        return {}

    cand_bits = tuple(sorted({int(b) for b in candidate_bits}))
    min_cand = cand_bits[0]
    max_cand = cand_bits[-1]

    gs = group_size if group_size is not None else int(getattr(sensitivities, "default_group_size", 64))
    nq_bytes = (
        int(non_quantized_bytes)
        if non_quantized_bytes is not None
        else int(getattr(sensitivities, "non_quantized_bytes", 0))
    )
    nq_params = (
        int(non_quantized_params)
        if non_quantized_params is not None
        else int(getattr(sensitivities, "non_quantized_params", 0))
    )

    total_params = nq_params + sum(s.num_params for s in sensitivities.values())
    budget_bytes = (float(target_bpw) / 8.0) * float(total_params)

    def _layer_bytes(ls: LayerSensitivity, bits: int) -> float:
        eff_bpw = layer_effective_bpw(bits, group_size=gs, mode=mode, dtype_bytes=ls.dtype_bytes)
        return (eff_bpw / 8.0) * float(ls.num_params)

    # Identify first and last transformer block indices automatically
    layer_indices = [s.layer_index for s in sensitivities.values() if s.layer_index is not None]
    first_idx = min(layer_indices) if layer_indices else None
    last_idx = max(layer_indices) if layer_indices else None

    def _is_first_or_last(ls: LayerSensitivity) -> bool:
        return (
            protect_first_last
            and ls.layer_index is not None
            and (ls.layer_index == first_idx or ls.layer_index == last_idx)
        )

    # Initialize floor bit allocation respecting protection constraints.
    # For a dedicated `lm_head` (or tied `embed_tokens` <= 15% of total params, as in >=3B LLMs),
    # honor full `protect_lm_head_bits`. For vocab-dominated small models with tied embeddings
    # (>15% of total params, e.g., Qwen3-0.6B at 26.1%), protect at >=4-bit floor so embeddings
    # do not starve >70% of transformer blocks down to 3-bit, while still allowing greedy Fisher
    # upgrades to 5/6/8-bit whenever marginal KL gain per byte wins.
    bit_map: dict[str, int] = {}
    for path, ls in sensitivities.items():
        b = min_cand
        if _is_first_or_last(ls):
            b = max(b, min(first_last_min_bits, max_cand))
        if ls.is_lm_head and protect_lm_head_bits:
            param_share = ls.num_params / max(total_params, 1)
            if ls.is_tied_lm_head and param_share > 0.15:
                lm_floor = min(int(protect_lm_head_bits), max(4, min_cand))
            else:
                lm_floor = min(int(protect_lm_head_bits), max_cand)
            b = max(b, lm_floor)
        # Snap to nearest valid candidate >= b if needed
        valid_ge = [cb for cb in cand_bits if cb >= b]
        bit_map[path] = valid_ge[0] if valid_ge else max_cand

    used_bytes = float(nq_bytes) + sum(_layer_bytes(ls, bit_map[p]) for p, ls in sensitivities.items())

    # If protection floors alone exceed target_bpw (e.g., vocab-heavy 0.6B model at 3.8 bpw),
    # gracefully relax in lowest-priority order (first/last -> tied lm_head -> lm_head)
    # ONLY enough to satisfy budget_bytes.
    if used_bytes > budget_bytes:
        # Step 1: relax first/last non-lm_head layers by least error increase per byte freed
        while used_bytes > budget_bytes:
            best_drop: tuple[float, str, int, float] | None = None
            for path, ls in sensitivities.items():
                cur_b = bit_map[path]
                if cur_b <= min_cand or ls.is_lm_head:
                    continue
                lower_bs = [cb for cb in cand_bits if cb < cur_b]
                if not lower_bs:
                    continue
                next_b = lower_bs[-1]
                freed = _layer_bytes(ls, cur_b) - _layer_bytes(ls, next_b)
                err_inc = max(ls.error_at(next_b) - ls.error_at(cur_b), 0.0)
                cost_per_byte = err_inc / max(freed, 1.0)
                if best_drop is None or cost_per_byte < best_drop[0]:
                    best_drop = (cost_per_byte, path, next_b, freed)
            if best_drop is None:
                break
            _, path, next_b, freed = best_drop
            bit_map[path] = next_b
            used_bytes -= freed

        # Step 2: if still over budget, relax lm_head step by step down toward min_cand
        while used_bytes > budget_bytes:
            best_drop = None
            for path, ls in sensitivities.items():
                cur_b = bit_map[path]
                if cur_b <= min_cand or not ls.is_lm_head:
                    continue
                lower_bs = [cb for cb in cand_bits if cb < cur_b]
                if not lower_bs:
                    continue
                next_b = lower_bs[-1]
                freed = _layer_bytes(ls, cur_b) - _layer_bytes(ls, next_b)
                err_inc = max(ls.error_at(next_b) - ls.error_at(cur_b), 0.0)
                cost_per_byte = err_inc / max(freed, 1.0)
                if best_drop is None or cost_per_byte < best_drop[0]:
                    best_drop = (cost_per_byte, path, next_b, freed)
            if best_drop is None:
                break
            _, path, next_b, freed = best_drop
            bit_map[path] = next_b
            used_bytes -= freed

    # Greedy marginal-error-reduction-per-byte upgrade loop
    # At every step, pick the feasible `(layer, b_next)` maximizing `delta_error / delta_bytes`
    while used_bytes < budget_bytes:
        best_upgrade: tuple[float, str, int, float] | None = None
        remaining_bytes = budget_bytes - used_bytes

        for path, ls in sensitivities.items():
            cur_b = bit_map[path]
            if cur_b >= max_cand:
                continue
            cur_bytes = _layer_bytes(ls, cur_b)
            cur_err = ls.error_at(cur_b)
            for next_b in cand_bits:
                if next_b <= cur_b:
                    continue
                delta_bytes = _layer_bytes(ls, next_b) - cur_bytes
                if delta_bytes <= 0.0 or delta_bytes > remaining_bytes + 1e-6:
                    continue
                delta_err = cur_err - ls.error_at(next_b)
                if delta_err <= 0.0:
                    continue
                gain = delta_err / delta_bytes
                if best_upgrade is None or gain > best_upgrade[0]:
                    best_upgrade = (gain, path, next_b, delta_bytes)

        if best_upgrade is None:
            break
        _, path, next_b, delta_bytes = best_upgrade
        bit_map[path] = next_b
        used_bytes += delta_bytes

    return bit_map


def quantize_model_mixed(
    model: nn.Module,
    bit_map: dict[str, int | dict[str, Any] | bool],
    mode: str = "affine",
    group_size: int | None = None,
    *,
    default_bits: int | None = None,
    inplace: bool = False,
    peak_bandwidth_gbs: float = APPLE_M5_PRO_BANDWIDTH_GBS,
) -> tuple[nn.Module, QuantizationReport]:
    """Apply per-layer mixed-precision quantization via `nn.quantize` with custom `class_predicate`.

    `bit_map` values may be:
    - `int` in `{2, 3, 4, 5, 6, 8}`: quantize that layer with `(bits, group_size, mode)`
    - `dict` with keys `bits`, optional `group_size`, optional `mode`
    - `False` or `0` or `16`: keep layer unquantized in FP16/BF16

    Returns `(quantized_model, QuantizationReport)` including exact effective bpw,
    total model bytes, compression ratio, and theoretical 307 GB/s decode ceiling.
    """
    orig_bytes = model_parameter_bytes(model)
    q_model = model if inplace else copy.deepcopy(model)
    applied_specs: dict[str, dict[str, Any]] = {}

    def predicate(path: str, mod: nn.Module) -> bool | dict[str, Any]:
        if not hasattr(mod, "to_quantized") or not hasattr(mod, "weight"):
            return False
        if path in bit_map:
            entry = bit_map[path]
        elif default_bits is not None:
            entry = default_bits
        else:
            return False

        if entry is False or entry == 0 or entry == 16:
            return False

        if isinstance(entry, dict):
            l_mode, l_bits, l_gs = validate_quant_mode(
                str(entry.get("mode", mode)),
                bits=entry.get("bits"),
                group_size=entry.get("group_size", group_size),
            )
        elif isinstance(entry, int):
            l_mode, l_bits, l_gs = validate_quant_mode(mode, bits=entry, group_size=group_size)
        else:
            return False

        if int(mod.weight.shape[-1]) % l_gs != 0:
            return False

        spec = {"bits": l_bits, "group_size": l_gs, "mode": l_mode}
        applied_specs[path] = spec
        return spec

    fallback_mode, fallback_bits, fallback_gs = validate_quant_mode(
        mode, bits=default_bits, group_size=group_size
    )
    nn.quantize(
        q_model,
        group_size=fallback_gs,
        bits=fallback_bits,
        mode=fallback_mode,
        class_predicate=predicate,
    )
    mx.eval(q_model.parameters())

    modes_used = sorted({s["mode"] for s in applied_specs.values()})
    report_mode = f"mixed({','.join(modes_used)})" if len(modes_used) > 1 else (
        f"mixed-{modes_used[0]}" if modes_used else mode
    )
    return q_model, _build_quant_report(
        q_model,
        mode=report_mode,
        original_bytes=orig_bytes,
        layer_specs=applied_specs,
        peak_bandwidth_gbs=peak_bandwidth_gbs,
    )


# ---------------------------------------------------------------------------
# 4. `lm_head` Precision Sweep
# ---------------------------------------------------------------------------


def _locate_lm_head_and_hidden(
    model: nn.Module,
    batches: list[mx.array],
    max_tokens: int = 256,
) -> tuple[str, nn.Module, bool, mx.array]:
    """Find `lm_head` (or tied `embed_tokens`) and capture exact input hidden states `H`."""
    orig_leaves = model.leaf_modules()
    flat_leaves = tree_flatten(orig_leaves, is_leaf=nn.Module.is_module)

    lm_head_entry: tuple[str, nn.Module] | None = None
    embed_entry: tuple[str, nn.Embedding] | None = None

    for path, mod in flat_leaves:
        if _is_lm_head_path(path) and isinstance(mod, nn.Linear):
            lm_head_entry = (path, mod)
        elif isinstance(mod, nn.Embedding) and embed_entry is None:
            embed_entry = (path, mod)

    if lm_head_entry is not None:
        path, mod = lm_head_entry
        catcher = _LinearActivationCatcher(mod, max_tokens=max_tokens)
        wrapped = [(p, catcher if p == path else m) for p, m in flat_leaves]
        model.update_modules(tree_unflatten(wrapped))
        try:
            for batch in batches:
                out = model(batch)
                mx.eval(out)
        finally:
            model.update_modules(orig_leaves)
        if not catcher.samples:
            raise RuntimeError(f"lm_head at {path!r} was not invoked during calibration forward pass")
        hidden = mx.concatenate(catcher.samples, axis=0)
        mx.eval(hidden)
        return path, mod, False, hidden

    if embed_entry is not None:
        path, emb = embed_entry
        catcher = _EmbeddingActivationCatcher(emb, max_tokens=max_tokens)
        wrapped = [(p, catcher if p == path else m) for p, m in flat_leaves]
        model.update_modules(tree_unflatten(wrapped))
        try:
            for batch in batches:
                out = model(batch)
                mx.eval(out)
        finally:
            model.update_modules(orig_leaves)
        if catcher.linear_samples:
            hidden = mx.concatenate(catcher.linear_samples, axis=0)
            mx.eval(hidden)
            return path, emb, True, hidden

    raise ValueError("Could not locate `lm_head` or tied `embed_tokens.as_linear` in model")


def _module_nbytes(mod: nn.Module) -> int:
    total = 0
    for _, arr in tree_flatten(mod.parameters()):
        if isinstance(arr, mx.array):
            total += int(arr.nbytes)
    return total


def sweep_lm_head_precision(
    model: nn.Module,
    calibration_token_batches: Sequence[mx.array] | mx.array,
    precisions: Sequence[int | str] = (4, 6, 8, 16),
    *,
    group_size: int = 64,
    mode: str = "affine",
    max_calib_tokens: int = 128,
    warmup_iters: int = 2,
    bench_iters: int = 5,
) -> list[LMHeadSweepEntry]:
    """Evaluate `lm_head` (or tied `embed_tokens.as_linear`) at 4/6/8-bit and FP16/BF16.

    Reports exact KL divergence vs full-precision logits, top-1 token agreement %,
    logits MSE, exact `lm_head` latency (ms), and bytes saved.
    """
    batches = _normalize_token_batches(calibration_token_batches)
    _, lm_mod, is_tied_emb, hidden = _locate_lm_head_and_hidden(
        model, batches, max_tokens=max_calib_tokens
    )

    def _project(mod: nn.Module, h: mx.array) -> mx.array:
        return mod.as_linear(h) if is_tied_emb else mod(h)

    # Reference full-precision logits
    fp_logits = _project(lm_mod, hidden)
    mx.eval(fp_logits)
    fp_nbytes = _module_nbytes(lm_mod)
    fp_top1 = mx.argmax(fp_logits, axis=-1)
    fp_dtype_name = str(lm_mod.weight.dtype).split(".")[-1]
    mx.eval(fp_top1)

    results: list[LMHeadSweepEntry] = []

    for prec in precisions:
        if isinstance(prec, str) and prec.lower() in ("fp16", "bf16", "bfloat16", "float16", "fp32", "float32", "full"):
            cand_mod = lm_mod
            label = fp_dtype_name
            bits_val = int(lm_mod.weight.dtype.size * 8)
            used_mode = "full"
            used_gs: int | None = None
        elif isinstance(prec, str) and prec.lower() in ("mxfp4", "nvfp4", "mxfp8"):
            m_name, b_val, gs_val = validate_quant_mode(prec.lower())
            cand_mod = lm_mod.to_quantized(group_size=gs_val, bits=b_val, mode=m_name)
            label = m_name
            bits_val = b_val
            used_mode = m_name
            used_gs = gs_val
        elif isinstance(prec, int) and prec >= 16:
            cand_mod = lm_mod
            label = fp_dtype_name
            bits_val = int(lm_mod.weight.dtype.size * 8)
            used_mode = "full"
            used_gs = None
        elif isinstance(prec, int):
            m_name, b_val, gs_val = validate_quant_mode(mode, bits=prec, group_size=group_size)
            cand_mod = lm_mod.to_quantized(group_size=gs_val, bits=b_val, mode=m_name)
            label = f"{b_val}bit-{m_name}-gs{gs_val}"
            bits_val = b_val
            used_mode = m_name
            used_gs = gs_val
        else:
            raise ValueError(f"Unsupported precision entry in sweep_lm_head_precision: {prec!r}")

        mx.eval(cand_mod.parameters())
        q_logits = _project(cand_mod, hidden)
        mx.eval(q_logits)

        kl = float(mx.mean(_kl_div_from_logits(fp_logits, q_logits)).item())
        q_top1 = mx.argmax(q_logits, axis=-1)
        top1_pct = float(mx.mean((q_top1 == fp_top1).astype(mx.float32)).item() * 100.0)
        diff = (fp_logits - q_logits).astype(mx.float32)
        logits_mse = float(mx.mean(diff * diff).item())
        nbytes = _module_nbytes(cand_mod)
        bytes_saved = fp_nbytes - nbytes

        # Latency micro-benchmark (synchronized with mx.eval)
        for _ in range(max(1, warmup_iters)):
            y = _project(cand_mod, hidden)
            mx.eval(y)
        times_ms: list[float] = []
        for _ in range(max(1, bench_iters)):
            t0 = time.perf_counter()
            y = _project(cand_mod, hidden)
            mx.eval(y)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        times_ms.sort()
        median_ms = times_ms[len(times_ms) // 2]

        results.append(
            LMHeadSweepEntry(
                precision=label,
                bits=bits_val,
                mode=used_mode,
                group_size=used_gs,
                kl_divergence=kl,
                top1_agreement_pct=top1_pct,
                logits_mse=logits_mse,
                nbytes=nbytes,
                bytes_saved=bytes_saved,
                latency_ms=median_ms,
            )
        )

    return results


# ---------------------------------------------------------------------------
# 5. Quality Regression Gate
# ---------------------------------------------------------------------------


def evaluate_quant_gate(
    fp_model: nn.Module,
    quant_model: nn.Module,
    calibration_token_batches: Sequence[mx.array] | mx.array,
    *,
    max_ppl_delta_pct: float = 5.0,
    min_top1_agreement_pct: float = 85.0,
    max_kl_div: float = 0.25,
) -> QuantGateResult:
    """Measure perplexity delta, KL divergence, and top-1 token agreement against FP baseline.

    Acts as an automated quality regression gate so no quantization format can
    silently degrade model accuracy.
    """
    batches = _normalize_token_batches(calibration_token_batches)

    fp_nll_sum = 0.0
    q_nll_sum = 0.0
    nll_tokens = 0

    kl_sum = 0.0
    mse_sum = 0.0
    top1_matches = 0
    total_positions = 0

    for batch in batches:
        if int(batch.shape[1]) < 2:
            raise ValueError("Each calibration sequence must have length >= 2 for perplexity evaluation")
        inputs = batch[:, :-1]
        targets = batch[:, 1:]

        fp_logits = fp_model(inputs).astype(mx.float32)
        q_logits = quant_model(inputs).astype(mx.float32)
        mx.eval(fp_logits, q_logits)

        fp_ce = nn.losses.cross_entropy(fp_logits, targets, reduction="sum")
        q_ce = nn.losses.cross_entropy(q_logits, targets, reduction="sum")
        kl = mx.sum(_kl_div_from_logits(fp_logits, q_logits))
        diff = fp_logits - q_logits
        mse_val = mx.mean(diff * diff)
        matches = mx.sum((mx.argmax(fp_logits, axis=-1) == mx.argmax(q_logits, axis=-1)).astype(mx.int32))
        mx.eval(fp_ce, q_ce, kl, mse_val, matches)

        n_tok = int(targets.size)
        fp_nll_sum += float(fp_ce.item())
        q_nll_sum += float(q_ce.item())
        nll_tokens += n_tok

        kl_sum += float(kl.item())
        mse_sum += float(mse_val.item()) * n_tok
        top1_matches += int(matches.item())
        total_positions += n_tok

    fp_avg_nll = fp_nll_sum / max(nll_tokens, 1)
    q_avg_nll = q_nll_sum / max(nll_tokens, 1)
    # Guard against float overflow on completely broken models
    fp_ppl = math.exp(min(fp_avg_nll, 80.0))
    quant_ppl = math.exp(min(q_avg_nll, 80.0))
    ppl_delta = quant_ppl - fp_ppl
    ppl_delta_pct = (100.0 * ppl_delta / fp_ppl) if fp_ppl > 0 else float("inf")
    top1_pct = 100.0 * top1_matches / max(total_positions, 1)
    mean_kl = kl_sum / max(total_positions, 1)
    logits_mse = mse_sum / max(total_positions, 1)

    failures: list[str] = []
    if ppl_delta_pct > max_ppl_delta_pct:
        failures.append(
            f"Perplexity delta {ppl_delta_pct:.2f}% exceeds gate max {max_ppl_delta_pct:.2f}% "
            f"(fp={fp_ppl:.3f}, quant={quant_ppl:.3f})"
        )
    if top1_pct < min_top1_agreement_pct:
        failures.append(
            f"Top-1 token agreement {top1_pct:.2f}% below gate min {min_top1_agreement_pct:.2f}%"
        )
    if mean_kl > max_kl_div:
        failures.append(f"Mean KL divergence {mean_kl:.4f} exceeds gate max {max_kl_div:.4f}")

    return QuantGateResult(
        fp_ppl=fp_ppl,
        quant_ppl=quant_ppl,
        ppl_delta=ppl_delta,
        ppl_delta_pct=ppl_delta_pct,
        top1_agreement_pct=top1_pct,
        mean_kl_div=mean_kl,
        logits_mse=logits_mse,
        num_tokens=total_positions,
        passed=len(failures) == 0,
        failure_reasons=failures,
    )


# ---------------------------------------------------------------------------
# 6. Verified Dense Quant Presets (`compression-v1`)
# ---------------------------------------------------------------------------

_AWQ_ALPHA_GRID: tuple[float, ...] = (0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0)


def _get_submodule(root: nn.Module, path: str) -> Any:
    if not path:
        return root
    cur: Any = root
    for seg in path.split("."):
        if isinstance(cur, list):
            cur = cur[int(seg)]
        elif isinstance(cur, dict):
            cur = cur[seg]
        else:
            cur = getattr(cur, seg)
    return cur


def _set_submodule(root: nn.Module, path: str, new_module: nn.Module) -> None:
    parts = path.split(".")
    cur: Any = root
    for seg in parts[:-1]:
        if isinstance(cur, list):
            cur = cur[int(seg)]
        elif isinstance(cur, dict):
            cur = cur[seg]
        else:
            cur = getattr(cur, seg)
    last = parts[-1]
    if isinstance(cur, list):
        cur[int(last)] = new_module
    elif isinstance(cur, dict):
        cur[last] = new_module
    else:
        setattr(cur, last, new_module)


def _safe_hadamard_block_size(dim: int, preferred: int | None = 128) -> int | None:
    """Resolve an involutive MLX Hadamard block size dividing `dim`, or `None` if unavailable."""
    if dim <= 1:
        return None
    if preferred is not None:
        if preferred > 1 and dim % preferred == 0 and _is_native_hadamard_size(preferred, require_involutive=True):
            return preferred
        bs = 1 << (min(dim, max(preferred, 1)).bit_length() - 1)
        while bs > 1:
            if dim % bs == 0 and _is_native_hadamard_size(bs, require_involutive=True):
                return bs
            bs >>= 1
    try:
        return resolve_hadamard_block_size(dim, block_size=None, require_involutive=True)
    except ValueError:
        return None


def _bookend_layer_indices(layer_indices: Sequence[int]) -> tuple[set[int], set[int]]:
    """Return `(bookends, first_last)` layer index sets (`{0, 1, N-2, N-1}` when `N >= 4`)."""
    if not layer_indices:
        return set(), set()
    uniq = sorted(set(int(i) for i in layer_indices))
    first_last = {uniq[0], uniq[-1]}
    if len(uniq) >= 4:
        bookends = {uniq[0], uniq[1], uniq[-2], uniq[-1]}
    else:
        bookends = set(first_last)
    return bookends, first_last


def _heuristic_kquant_priority(
    path: str,
    layer_index: int | None,
    bookends: set[int],
    first_last: set[int],
    *,
    is_lm_head: bool = False,
) -> float:
    """llama.cpp / `compression-v1` K-Quant architectural sensitivity prior multiplier."""
    prio = 1.0
    low = path.lower()
    leaf = low.split(".")[-1]

    if is_lm_head or _is_lm_head_path(path):
        prio *= 4.0
    if layer_index is not None:
        if layer_index in first_last:
            prio *= 3.0
        elif layer_index in bookends:
            prio *= 2.0
    if "down_proj" in leaf or leaf in {"w2", "fc2", "c_proj"}:
        prio *= 2.5
    elif "v_proj" in leaf or leaf in {"wv", "value"}:
        prio *= 2.2
    elif "o_proj" in leaf or leaf in {"wo", "out_proj"}:
        prio *= 1.5
    return prio


class ScaledQuantLinear(nn.Module):
    """AWQ-scaled Linear wrapper storing quantized `W' = Q(W * diag(s))` and FP16 `inv_scale = 1 / s`."""

    def __init__(self, linear: nn.Module, inv_scale: mx.array) -> None:
        super().__init__()
        self.linear = linear
        self.inv_scale = inv_scale.astype(mx.float16)

    def __call__(self, x: mx.array) -> mx.array:
        x_scaled = (x.astype(mx.float32) * self.inv_scale.astype(mx.float32)).astype(x.dtype)
        return self.linear(x_scaled)


DENSE_QUANT_PRESETS: dict[str, dict[str, Any]] = {
    "q6_g64": {
        "name": "q6_g64",
        "mode": "affine",
        "bits": 6,
        "group_size": 64,
        "enhancer": "rtn",
        "quantize_embed_lm_head": True,
        "target_bpw": None,
        "empirical_tok_s": 104.4,
        "description": (
            "Post-trained <=2B & drafter precision floor: uniform affine Q6 (gs=64); "
            "avoids the -8.88 pp Q4 accuracy cliff on small post-trained models while sustaining 104.4 tok/s."
        ),
    },
    "q4_hadamard_gs64": {
        "name": "q4_hadamard_gs64",
        "mode": "affine",
        "bits": 4,
        "group_size": 64,
        "enhancer": "hadamard",
        "hadamard_block_size": 128,
        "quantize_embed_lm_head": True,
        "target_bpw": None,
        "empirical_dev_pct": 89.84,
        "empirical_confirm_pct": (89.06, 90.62),
        "description": (
            "Dense Gold Standard: QuaRot Walsh-Hadamard rotation + affine Q4 (gs=64); "
            "lossless on 4B & 8B; quantize_embed_lm_head=True saves ~20% RAM on 4B at 0 pp loss."
        ),
    },
    "kquant_4.7b": {
        "name": "kquant_4.7b",
        "mode": "affine",
        "bits": None,
        "group_size": 64,
        "enhancer": "rtn",
        "allocator": "heuristic_kquant",
        "candidate_bits": (3, 4, 6, 8),
        "target_bpw": 4.71,
        "quantize_embed_lm_head": True,
        "empirical_dev_pct": 87.50,
        "description": (
            "Heuristic K-Quant sub-5 bpw winner (+14.06 pp over Q3, ZERO extra Metal dispatch): "
            "allocates 6/8/4-bit to sensitive projections (down_proj, v_proj, early/late blocks, lm_head) "
            "and 3/4-bit to middle gate/up projections targeting ~4.71 bpw."
        ),
    },
    "sgoq_hadamard_4.7b": {
        "name": "sgoq_hadamard_4.7b",
        "mode": "affine",
        "bits": None,
        "group_size": 64,
        "enhancer": "hadamard",
        "allocator": "sg_oq_fisher",
        "hadamard_block_size": 128,
        "candidate_bits": (3, 4, 5, 6, 8),
        "target_bpw": 4.71,
        "quantize_embed_lm_head": True,
        "empirical_dev_pct": 85.16,
        "description": (
            "QuaRot Walsh-Hadamard + Output-Fisher sg-oQ knapsack mixed-precision targeting ~4.71 bpw "
            "(verified +0.78 pp synergy and lower KL than uniform Q4)."
        ),
    },
    "awq_q3": {
        "name": "awq_q3",
        "mode": "affine",
        "bits": 3,
        "group_size": 64,
        "enhancer": "awq",
        "quantize_embed_lm_head": False,
        "target_bpw": None,
        "empirical_dev_pct": 75.78,
        "description": (
            "Uniform 3-bit activation-aware per-channel scaling (AWQ): beats RTN, Hadamard, "
            "and GPTQ at uniform 3-bit."
        ),
    },
}


def quantize_q4_hadamard_gs64(
    model: nn.Module,
    *,
    quantize_embed_lm_head: bool = True,
    hadamard_block_size: int | None = 128,
    seed: int = 42,
    inplace: bool = False,
    peak_bandwidth_gbs: float = APPLE_M5_PRO_BANDWIDTH_GBS,
) -> tuple[nn.Module, QuantizationReport]:
    """Dense Gold Standard (`q4_hadamard_gs64`): QuaRot Walsh-Hadamard + affine Q4 (`gs=64`).

    When `quantize_embed_lm_head=True` (default), quantizes `embed_tokens` and `lm_head` to
    affine 4-bit (`gs=64`), saving ~20% RAM on 4B-class dense models at 0 pp verified loss.
    """
    orig_bytes = model_parameter_bytes(model)
    q_model = model if inplace else copy.deepcopy(model)
    layer_specs: dict[str, dict[str, Any]] = {}

    leaves = tree_flatten(q_model.leaf_modules(), is_leaf=nn.Module.is_module)
    for path, mod in leaves:
        if isinstance(mod, nn.Embedding):
            if not quantize_embed_lm_head or int(mod.weight.shape[-1]) % 64 != 0:
                continue
            q_emb = mod.to_quantized(group_size=64, bits=4, mode="affine")
            _set_submodule(q_model, path, q_emb)
            layer_specs[path] = {"bits": 4, "group_size": 64, "mode": "affine", "enhancer": "rtn"}
        elif isinstance(mod, nn.Linear):
            if _is_lm_head_path(path) and not quantize_embed_lm_head:
                continue
            dim_in = int(mod.weight.shape[-1])
            if dim_in % 64 != 0:
                continue
            eff_bs = _safe_hadamard_block_size(dim_in, hadamard_block_size)
            if eff_bs is not None:
                h_lin = apply_hadamard_weight_smoothing(mod, seed=seed, block_size=eff_bs)
                assert isinstance(h_lin, HadamardLinear)
                q_lin = h_lin.to_quantized(group_size=64, bits=4, mode="affine")
                _set_submodule(q_model, path, q_lin)
                layer_specs[path] = {
                    "bits": 4,
                    "group_size": 64,
                    "mode": "affine",
                    "enhancer": "hadamard",
                    "hadamard_block_size": eff_bs,
                }
            else:
                q_lin = mod.to_quantized(group_size=64, bits=4, mode="affine")
                _set_submodule(q_model, path, q_lin)
                layer_specs[path] = {"bits": 4, "group_size": 64, "mode": "affine", "enhancer": "rtn"}

    mx.eval(q_model.parameters())
    return q_model, _build_quant_report(
        q_model,
        mode="q4_hadamard_gs64",
        original_bytes=orig_bytes,
        layer_specs=layer_specs,
        peak_bandwidth_gbs=peak_bandwidth_gbs,
    )


def compute_kquant_sensitivities(
    model: nn.Module,
    *,
    candidate_bits: tuple[int, ...] = (3, 4, 6, 8),
    group_size: int = 64,
    mode: str = "affine",
    include_embeddings: bool = True,
    use_hadamard: bool = False,
    hadamard_block_size: int | None = 128,
    hadamard_seed: int = 42,
) -> SensitivityMap:
    """Calibration-free Heuristic K-Quant sensitivity map prioritizing `down_proj`, `v_proj`, bookends, and `lm_head`."""
    cand_bits = tuple(sorted({int(b) for b in candidate_bits}))
    flat_leaves = tree_flatten(model.leaf_modules(), is_leaf=nn.Module.is_module)

    quantizable: dict[str, nn.Module] = {}
    non_quant_bytes = 0
    non_quant_params = 0
    has_separate_lm_head = any(isinstance(m, nn.Linear) and _is_lm_head_path(p) for p, m in flat_leaves)

    for path, mod in flat_leaves:
        if isinstance(mod, nn.Linear) and int(mod.weight.shape[-1]) % group_size == 0:
            quantizable[path] = mod
            if hasattr(mod, "bias") and isinstance(mod.bias, mx.array):
                non_quant_bytes += int(mod.bias.nbytes)
                non_quant_params += int(mod.bias.size)
        elif (
            include_embeddings
            and isinstance(mod, nn.Embedding)
            and int(mod.weight.shape[-1]) % group_size == 0
        ):
            quantizable[path] = mod
        else:
            for _, arr in tree_flatten(mod.parameters()):
                if isinstance(arr, mx.array):
                    non_quant_bytes += int(arr.nbytes)
                    non_quant_params += int(arr.size)

    all_indices = [idx for p in quantizable if (idx := _parse_layer_index(p)) is not None]
    bookends, first_last = _bookend_layer_indices(all_indices)

    sens_map = SensitivityMap(
        non_quantized_bytes=non_quant_bytes,
        non_quantized_params=non_quant_params,
        default_group_size=group_size,
        default_mode=mode,
    )

    for path, mod in quantizable.items():
        w = mod.weight
        w_shape = tuple(int(d) for d in w.shape)
        num_params = int(w.size)
        dtype_bytes = int(w.dtype.size)
        is_emb = isinstance(mod, nn.Embedding)
        is_tied_lm = is_emb and not has_separate_lm_head
        is_lm = _is_lm_head_path(path) or is_tied_lm
        layer_idx = _parse_layer_index(path)

        prio = _heuristic_kquant_priority(path, layer_idx, bookends, first_last, is_lm_head=is_lm)

        w_eval = w
        if use_hadamard and isinstance(mod, nn.Linear):
            eff_bs = _safe_hadamard_block_size(w_shape[-1], hadamard_block_size)
            if eff_bs is not None:
                signs_h = generate_rademacher_signs(w_shape[-1], seed=hadamard_seed, dtype=w.dtype)
                w_eval = hadamard_rotate(w, signs_h, block_size=eff_bs)

        mse_by_bits: dict[int, float] = {}
        sq_err_by_bits: dict[int, float] = {}
        weighted_by_bits: dict[int, float] = {}

        for b in cand_bits:
            w_hat = _qdq_weight(w_eval, bits=b, group_size=group_size, mode=mode)
            dw = (w_eval - w_hat).astype(mx.float32)
            sq = float(mx.sum(dw * dw).item())
            mse_by_bits[b] = sq / max(num_params, 1)
            sq_err_by_bits[b] = sq
            weighted_by_bits[b] = prio * sq

        # Enforce monotonically non-increasing weighted distortion with bitwidth
        running = 0.0
        for b in sorted(cand_bits, reverse=True):
            if weighted_by_bits[b] < running:
                weighted_by_bits[b] = running
            else:
                running = weighted_by_bits[b]

        low_b, high_b = cand_bits[0], cand_bits[-1]
        sens_scalar = (weighted_by_bits[low_b] - weighted_by_bits[high_b]) / max(num_params / 1e6, 1e-6)

        sens_map[path] = LayerSensitivity(
            path=path,
            num_params=num_params,
            weight_shape=w_shape,
            dtype_bytes=dtype_bytes,
            group_size=group_size,
            is_embedding=is_emb,
            is_lm_head=is_lm,
            is_tied_lm_head=is_tied_lm,
            layer_index=layer_idx,
            activation_rms=1.0,
            kl_alignment=0.0,
            output_mse_by_bits=mse_by_bits,
            output_sq_err_by_bits=sq_err_by_bits,
            weighted_error_by_bits=weighted_by_bits,
            sensitivity=sens_scalar,
        )

    return sens_map


def quantize_kquant_4_7b(
    model: nn.Module,
    *,
    target_bpw: float = 4.71,
    candidate_bits: tuple[int, ...] = (3, 4, 6, 8),
    group_size: int = 64,
    protect_lm_head_bits: int = 6,
    protect_first_last: bool = True,
    quantize_embed_lm_head: bool = True,
    inplace: bool = False,
    peak_bandwidth_gbs: float = APPLE_M5_PRO_BANDWIDTH_GBS,
) -> tuple[nn.Module, QuantizationReport]:
    """Heuristic K-Quant sub-5 bpw preset (`kquant_4.7b`, ZERO extra Metal dispatch).

    Allocates higher bits (`6/8/4-bit`) to sensitive projections (`down_proj`, `v_proj`,
    early/late bookend blocks, `lm_head`) and `3/4-bit` to middle gate/up projections
    targeting `~4.71 bpw` using pure native `nn.QuantizedLinear` / `nn.QuantizedEmbedding`.
    """
    sens = compute_kquant_sensitivities(
        model,
        candidate_bits=candidate_bits,
        group_size=group_size,
        mode="affine",
        include_embeddings=quantize_embed_lm_head,
    )
    bit_map = allocate_mixed_precision(
        sens,
        target_bpw=target_bpw,
        protect_lm_head_bits=protect_lm_head_bits,
        protect_first_last=protect_first_last,
        candidate_bits=candidate_bits,
        group_size=group_size,
        mode="affine",
        first_last_min_bits=4,
    )
    if not quantize_embed_lm_head:
        for path, ls in sens.items():
            if ls.is_lm_head or ls.is_embedding:
                bit_map[path] = 16

    q_model, report = quantize_model_mixed(
        model,
        bit_map,
        mode="affine",
        group_size=group_size,
        inplace=inplace,
        peak_bandwidth_gbs=peak_bandwidth_gbs,
    )
    report.mode = "kquant_4.7b"
    return q_model, report


def quantize_sgoq_hadamard_4_7b(
    model: nn.Module,
    calibration_token_batches: Sequence[mx.array] | mx.array | None = None,
    *,
    target_bpw: float = 4.71,
    candidate_bits: tuple[int, ...] = (3, 4, 5, 6, 8),
    group_size: int = 64,
    hadamard_block_size: int | None = 128,
    seed: int = 42,
    protect_lm_head_bits: int = 6,
    protect_first_last: bool = True,
    quantize_embed_lm_head: bool = True,
    max_calib_tokens: int = 256,
    max_kl_batches: int = 3,
    inplace: bool = False,
    peak_bandwidth_gbs: float = APPLE_M5_PRO_BANDWIDTH_GBS,
) -> tuple[nn.Module, QuantizationReport]:
    """QuaRot Walsh-Hadamard + Output-Fisher `sg-oQ` knapsack mixed-precision (`sgoq_hadamard_4.7b`)."""
    orig_bytes = model_parameter_bytes(model)
    if calibration_token_batches is not None:
        sens = compute_layer_sensitivities(
            model,
            calibration_token_batches,
            candidate_bits=candidate_bits,
            group_size=group_size,
            mode="affine",
            max_calib_tokens=max_calib_tokens,
            use_kl_proxy=True,
            max_kl_batches=max_kl_batches,
            include_embeddings=quantize_embed_lm_head,
            use_hadamard=True,
            hadamard_block_size=hadamard_block_size,
            hadamard_seed=seed,
        )
    else:
        sens = compute_kquant_sensitivities(
            model,
            candidate_bits=candidate_bits,
            group_size=group_size,
            mode="affine",
            include_embeddings=quantize_embed_lm_head,
            use_hadamard=True,
            hadamard_block_size=hadamard_block_size,
            hadamard_seed=seed,
        )

    bit_map = allocate_mixed_precision(
        sens,
        target_bpw=target_bpw,
        protect_lm_head_bits=protect_lm_head_bits,
        protect_first_last=protect_first_last,
        candidate_bits=candidate_bits,
        group_size=group_size,
        mode="affine",
        first_last_min_bits=4,
    )

    q_model = model if inplace else copy.deepcopy(model)
    layer_specs: dict[str, dict[str, Any]] = {}

    leaves = tree_flatten(q_model.leaf_modules(), is_leaf=nn.Module.is_module)
    for path, mod in leaves:
        if path not in bit_map:
            continue
        bits = int(bit_map[path])
        if bits >= 16 or bits <= 0:
            continue
        if isinstance(mod, nn.Embedding):
            if not quantize_embed_lm_head or int(mod.weight.shape[-1]) % group_size != 0:
                continue
            _set_submodule(q_model, path, mod.to_quantized(group_size=group_size, bits=bits, mode="affine"))
            layer_specs[path] = {"bits": bits, "group_size": group_size, "mode": "affine", "enhancer": "rtn"}
        elif isinstance(mod, nn.Linear):
            if _is_lm_head_path(path) and not quantize_embed_lm_head:
                continue
            dim_in = int(mod.weight.shape[-1])
            if dim_in % group_size != 0:
                continue
            eff_bs = _safe_hadamard_block_size(dim_in, hadamard_block_size)
            if eff_bs is not None:
                h_lin = apply_hadamard_weight_smoothing(mod, seed=seed, block_size=eff_bs)
                assert isinstance(h_lin, HadamardLinear)
                q_lin = h_lin.to_quantized(group_size=group_size, bits=bits, mode="affine")
                _set_submodule(q_model, path, q_lin)
                layer_specs[path] = {
                    "bits": bits,
                    "group_size": group_size,
                    "mode": "affine",
                    "enhancer": "hadamard",
                    "hadamard_block_size": eff_bs,
                }
            else:
                q_lin = mod.to_quantized(group_size=group_size, bits=bits, mode="affine")
                _set_submodule(q_model, path, q_lin)
                layer_specs[path] = {"bits": bits, "group_size": group_size, "mode": "affine", "enhancer": "rtn"}

    mx.eval(q_model.parameters())
    return q_model, _build_quant_report(
        q_model,
        mode="sgoq_hadamard_4.7b",
        original_bytes=orig_bytes,
        layer_specs=layer_specs,
        peak_bandwidth_gbs=peak_bandwidth_gbs,
    )


class _AWQStatsCatcher(nn.Module):
    """Streaming per-input-channel activation statistics catcher for AWQ channel scaling."""

    def __init__(self, wrapped: nn.Linear, max_tokens: int = 256) -> None:
        super().__init__()
        self._wrapped = wrapped
        self._max_tokens = int(max_tokens)
        self.abs_sum: mx.array | None = None
        self.sq_sum: mx.array | None = None
        self.count: int = 0

    def __call__(self, x: mx.array) -> mx.array:
        if self.count < self._max_tokens:
            flat = mx.stop_gradient(x.reshape(-1, int(x.shape[-1])).astype(mx.float32))
            need = self._max_tokens - self.count
            if int(flat.shape[0]) > need:
                stride = max(1, int(flat.shape[0]) // need)
                flat = flat[::stride][:need]
            cur_abs = mx.sum(mx.abs(flat), axis=0)
            cur_sq = mx.sum(flat * flat, axis=0)
            self.abs_sum = cur_abs if self.abs_sum is None else (self.abs_sum + cur_abs)
            self.sq_sum = cur_sq if self.sq_sum is None else (self.sq_sum + cur_sq)
            self.count += int(flat.shape[0])
        return self._wrapped(x)


def _capture_awq_channel_stats(
    model: nn.Module,
    batches: list[mx.array],
    *,
    max_calib_tokens: int = 256,
) -> dict[str, tuple[mx.array, mx.array]]:
    """Capture per-input-channel `(act_abs_mean, act_rms)` for every `nn.Linear` in `model`."""
    orig_leaves = model.leaf_modules()
    flat_leaves = tree_flatten(orig_leaves, is_leaf=nn.Module.is_module)
    catchers: dict[str, _AWQStatsCatcher] = {}

    wrapped: list[tuple[str, nn.Module]] = []
    for path, mod in flat_leaves:
        if isinstance(mod, nn.Linear):
            c = _AWQStatsCatcher(mod, max_tokens=max_calib_tokens)
            catchers[path] = c
            wrapped.append((path, c))
        else:
            wrapped.append((path, mod))

    model.update_modules(tree_unflatten(wrapped))
    try:
        for batch in batches:
            out = model(batch)
            mx.eval(out)
    finally:
        model.update_modules(orig_leaves)

    stats: dict[str, tuple[mx.array, mx.array]] = {}
    for path, c in catchers.items():
        if c.count > 0 and c.abs_sum is not None and c.sq_sum is not None:
            abs_mean = mx.maximum(c.abs_sum / float(c.count), 1e-6)
            rms = mx.sqrt(mx.maximum(c.sq_sum / float(c.count), 1e-12))
            mx.eval(abs_mean, rms)
            stats[path] = (abs_mean, rms)
    return stats


def _awq_quantize_linear(
    mod: nn.Linear,
    *,
    bits: int = 3,
    group_size: int = 64,
    channel_stats: tuple[mx.array, mx.array] | None = None,
    alpha_grid: tuple[float, ...] = _AWQ_ALPHA_GRID,
) -> tuple[nn.Module, float]:
    """Grid-search per-input-channel AWQ scale `s = act_abs^alpha` and quantize `mod`."""
    w = mod.weight
    w_f32 = w.astype(mx.float32)
    d_out, d_in = int(w.shape[0]), int(w.shape[1])

    if channel_stats is not None:
        act_abs, act_rms = channel_stats
    else:
        act_abs = mx.maximum(mx.mean(mx.abs(w_f32), axis=0), 1e-6)
        act_rms = mx.ones((d_in,), dtype=mx.float32)

    best_mse = float("inf")
    best_alpha = 0.0
    best_w_scaled = w
    best_inv_scale: mx.array | None = None

    for alpha in alpha_grid:
        if alpha == 0.0:
            s_eff = mx.ones((d_in,), dtype=mx.float32)
            inv_s_f32 = s_eff
            inv_s_fp16: mx.array | None = None
        else:
            s_raw = mx.power(act_abs, float(alpha))
            geom = mx.sqrt(mx.maximum(mx.max(s_raw) * mx.min(s_raw), 1e-12))
            s_norm = mx.clip(s_raw / geom, 1e-3, 1e3)
            inv_s_fp16 = mx.clip(1.0 / s_norm, 1e-4, 65504.0).astype(mx.float16)
            inv_s_f32 = inv_s_fp16.astype(mx.float32)
            s_eff = 1.0 / mx.maximum(inv_s_f32, 1e-12)

        w_scaled = (w_f32 * s_eff[None, :]).astype(w.dtype)
        w_scaled_q = _qdq_weight(w_scaled, bits=bits, group_size=group_size, mode="affine")
        diff = (w_f32 - w_scaled_q.astype(mx.float32) * inv_s_f32[None, :]) * act_rms[None, :]
        mse = float(mx.sum(diff * diff).item())

        if mse < best_mse:
            best_mse = mse
            best_alpha = float(alpha)
            best_w_scaled = w_scaled
            best_inv_scale = inv_s_fp16

    has_bias = "bias" in mod and mod.bias is not None
    scaled_lin = nn.Linear(d_in, d_out, bias=has_bias)
    scaled_lin.weight = best_w_scaled
    if has_bias:
        scaled_lin.bias = mod.bias
    q_lin = scaled_lin.to_quantized(group_size=group_size, bits=bits, mode="affine")

    if best_alpha > 0.0 and best_inv_scale is not None:
        return ScaledQuantLinear(q_lin, best_inv_scale), best_alpha
    return q_lin, 0.0


def quantize_awq_q3(
    model: nn.Module,
    calibration_token_batches: Sequence[mx.array] | mx.array | None = None,
    *,
    group_size: int = 64,
    quantize_embed_lm_head: bool = False,
    alpha_grid: tuple[float, ...] = _AWQ_ALPHA_GRID,
    max_calib_tokens: int = 256,
    inplace: bool = False,
    peak_bandwidth_gbs: float = APPLE_M5_PRO_BANDWIDTH_GBS,
) -> tuple[nn.Module, QuantizationReport]:
    """Uniform 3-bit activation-aware channel scaling preset (`awq_q3`).

    Empirical `compression-v1` winner at uniform 3-bit (`75.78%` on 4B, beating RTN,
    Hadamard, and GPTQ at uniform 3-bit).
    """
    orig_bytes = model_parameter_bytes(model)
    channel_stats: dict[str, tuple[mx.array, mx.array]] = {}
    if calibration_token_batches is not None:
        batches = _normalize_token_batches(calibration_token_batches)
        channel_stats = _capture_awq_channel_stats(model, batches, max_calib_tokens=max_calib_tokens)

    q_model = model if inplace else copy.deepcopy(model)
    layer_specs: dict[str, dict[str, Any]] = {}

    leaves = tree_flatten(q_model.leaf_modules(), is_leaf=nn.Module.is_module)
    for path, mod in leaves:
        if isinstance(mod, nn.Embedding):
            if not quantize_embed_lm_head or int(mod.weight.shape[-1]) % group_size != 0:
                continue
            _set_submodule(q_model, path, mod.to_quantized(group_size=group_size, bits=3, mode="affine"))
            layer_specs[path] = {"bits": 3, "group_size": group_size, "mode": "affine", "enhancer": "rtn"}
        elif isinstance(mod, nn.Linear):
            if _is_lm_head_path(path) and not quantize_embed_lm_head:
                continue
            if int(mod.weight.shape[-1]) % group_size != 0:
                continue
            q_mod, alpha = _awq_quantize_linear(
                mod,
                bits=3,
                group_size=group_size,
                channel_stats=channel_stats.get(path),
                alpha_grid=alpha_grid,
            )
            _set_submodule(q_model, path, q_mod)
            layer_specs[path] = {
                "bits": 3,
                "group_size": group_size,
                "mode": "affine",
                "enhancer": "awq",
                "awq_alpha": alpha,
            }

    mx.eval(q_model.parameters())
    return q_model, _build_quant_report(
        q_model,
        mode="awq_q3",
        original_bytes=orig_bytes,
        layer_specs=layer_specs,
        peak_bandwidth_gbs=peak_bandwidth_gbs,
    )


def quantize_q6_g64(
    model: nn.Module,
    *,
    quantize_embed_lm_head: bool = True,
    inplace: bool = False,
    peak_bandwidth_gbs: float = APPLE_M5_PRO_BANDWIDTH_GBS,
) -> tuple[nn.Module, QuantizationReport]:
    """Post-trained <=2B & drafter floor (`q6_g64`): uniform affine Q6 (`bits=6, group_size=64`).

    Avoids the empirical `-8.88 pp` Q4 accuracy cliff on post-trained `<= 2B` models and
    drafters while maintaining high decode throughput (`~104.4 tok/s`).
    """
    q_model, report = quantize_model_uniform(
        model,
        mode="affine",
        bits=6,
        group_size=64,
        quantize_embeddings=quantize_embed_lm_head,
        quantize_lm_head=quantize_embed_lm_head,
        inplace=inplace,
        peak_bandwidth_gbs=peak_bandwidth_gbs,
    )
    report.mode = "q6_g64"
    return q_model, report


def quantize_with_preset(
    model: nn.Module,
    preset: str,
    *,
    calibration_token_batches: Sequence[mx.array] | mx.array | None = None,
    **kwargs: Any,
) -> tuple[nn.Module, QuantizationReport]:
    """Apply a verified `compression-v1` / `posttrain-v1` dense quantization preset by name.

    Supported presets:
    - `"q6_g64"`: Post-trained <=2B & drafter precision floor (affine Q6 gs=64)
    - `"q4_hadamard_gs64"`: Dense Gold Standard (QuaRot Hadamard + affine Q4 gs=64)
    - `"kquant_4.7b"`: Heuristic K-Quant sub-5 bpw mixed-precision (ZERO extra dispatch)
    - `"sgoq_hadamard_4.7b"`: QuaRot Hadamard + Output-Fisher sg-oQ (~4.71 bpw)
    - `"awq_q3"`: Uniform 3-bit AWQ activation-aware channel scaling
    """
    key = preset.strip().lower()
    if key in ("q6_g64", "q6_gs64"):
        return quantize_q6_g64(model, **kwargs)
    if key == "q4_hadamard_gs64":
        return quantize_q4_hadamard_gs64(model, **kwargs)
    if key == "kquant_4.7b":
        return quantize_kquant_4_7b(model, **kwargs)
    if key == "sgoq_hadamard_4.7b":
        return quantize_sgoq_hadamard_4_7b(
            model, calibration_token_batches=calibration_token_batches, **kwargs
        )
    if key == "awq_q3":
        return quantize_awq_q3(model, calibration_token_batches=calibration_token_batches, **kwargs)
    raise ValueError(
        f"Unknown dense quant preset {preset!r}; expected one of {tuple(DENSE_QUANT_PRESETS)}"
    )


# ---------------------------------------------------------------------------
# 7. Sparse MoE Routing-Frequency Mixed Precision (`moe_expert_oq`)
# ---------------------------------------------------------------------------

MOE_EXPERT_OQ_PRESETS: dict[str, dict[str, Any]] = {
    "freq_6_4_2": {
        "name": "freq_6_4_2",
        "hot_bits": 6,
        "mid_bits": 4,
        "cold_bits": 2,
        "hot_frac": 0.20,
        "mid_frac": 0.40,
        "cold_format": "affine",
        "description": "Top 20% hot experts 6-bit, middle 40% warm 4-bit, bottom 40% cold 2-bit (+6.25 pp over iso-memory Q4).",
    },
    "freq_4_3_2": {
        "name": "freq_4_3_2",
        "hot_bits": 4,
        "mid_bits": 3,
        "cold_bits": 2,
        "hot_frac": 0.20,
        "mid_frac": 0.40,
        "cold_format": "affine",
        "description": "Top 20% hot experts 4-bit, middle 40% warm 3-bit, bottom 40% cold 2-bit (+9.38 pp on sealed confirm).",
    },
    "freq_4_3_1_ternary": {
        "name": "freq_4_3_1_ternary",
        "hot_bits": 4,
        "mid_bits": 3,
        "cold_bits": 1,
        "hot_frac": 0.20,
        "mid_frac": 0.40,
        "cold_format": "tq1_0",
        "description": (
            "Top 20% hot experts 4-bit, middle 40% warm 3-bit, bottom 40% cold experts packed into "
            "native 1.69-bit TQ1_0 ternary (4.0x compression, +1.56 pp over BF16)."
        ),
    },
}


@dataclass
class MoEBlockInfo:
    """Normalized metadata for a detected Sparse MoE block in an MLX model."""

    block_path: str
    router_path: str
    experts_path: str
    experts_kind: Literal["switch", "expert_list"]
    shared_paths: tuple[str, ...]
    num_experts: int
    top_k: int


@dataclass
class MoEQuantizationReport(QuantizationReport):
    """Quantization report extended with per-layer MoE Expert-oQ tier & protection telemetry."""

    preset: str = "freq_4_3_2"
    num_moe_layers: int = 0
    expert_bit_map: dict[str, list[int]] = field(default_factory=dict)
    tier_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    protected_router_paths: list[str] = field(default_factory=list)
    protected_shared_paths: list[str] = field(default_factory=list)
    ternary_cold_experts: int = 0

    def to_dict(self) -> dict[str, Any]:
        base = super().to_dict()
        base.update(
            {
                "preset": self.preset,
                "num_moe_layers": self.num_moe_layers,
                "expert_bit_map": self.expert_bit_map,
                "tier_counts": self.tier_counts,
                "protected_router_paths": self.protected_router_paths,
                "protected_shared_paths": self.protected_shared_paths,
                "ternary_cold_experts": self.ternary_cold_experts,
            }
        )
        return base


def _is_switch_linear(mod: Any) -> bool:
    return (
        isinstance(mod, nn.Module)
        and hasattr(mod, "weight")
        and isinstance(mod.weight, mx.array)
        and mod.weight.ndim == 3
        and hasattr(mod, "num_experts")
        and hasattr(mod, "input_dims")
        and hasattr(mod, "output_dims")
    )


def _find_switch_linear_children(container: nn.Module, base_path: str) -> list[tuple[str, nn.Module]]:
    found: list[tuple[str, nn.Module]] = []
    for rel, sub in container.named_modules():
        if _is_switch_linear(sub):
            full = f"{base_path}.{rel}" if (base_path and rel) else (rel or base_path)
            found.append((full, sub))
    return found


def _infer_moe_top_k(block: nn.Module, router: nn.Module, model: nn.Module, num_experts: int) -> int:
    for obj, attr in (
        (router, "top_k"),
        (router, "top_k_experts"),
        (router, "num_experts_per_tok"),
        (block, "top_k"),
        (block, "top_k_experts"),
        (block, "num_experts_per_tok"),
        (getattr(router, "config", None), "top_k_experts"),
        (getattr(router, "config", None), "num_experts_per_tok"),
        (getattr(block, "config", None), "top_k_experts"),
        (getattr(block, "config", None), "num_experts_per_tok"),
        (getattr(model, "args", None), "num_experts_per_tok"),
        (getattr(model, "args", None), "top_k_experts"),
        (getattr(model, "config", None), "num_experts_per_tok"),
        (getattr(model, "config", None), "top_k_experts"),
    ):
        if obj is not None:
            val = getattr(obj, attr, None)
            if isinstance(val, int) and 0 < val <= num_experts:
                return val
    return min(2, num_experts)


def detect_moe_blocks(model: nn.Module) -> list[MoEBlockInfo]:
    """Detect all Sparse MoE blocks across SwitchGLU/SwitchMLP (`mlx_lm`) and list-of-experts MLX models."""
    blocks: list[MoEBlockInfo] = []
    seen_experts_ids: set[int] = set()

    for block_path, mod in model.named_modules():
        if not isinstance(mod, nn.Module):
            continue

        # Identify router (`router` or `gate`)
        router_attr: str | None = None
        router_mod: nn.Module | None = None
        for rattr in ("router", "gate"):
            cand = getattr(mod, rattr, None)
            if isinstance(cand, nn.Module):
                router_attr = rattr
                router_mod = cand
                break
        if router_mod is None or router_attr is None:
            continue

        # Identify expert container (`switch_mlp`, `switch_glu`, `experts`)
        experts_kind: Literal["switch", "expert_list"] | None = None
        experts_path: str | None = None
        experts_obj: Any = None
        num_experts = 0

        for eattr in ("switch_mlp", "switch_glu", "experts"):
            cand = getattr(mod, eattr, None)
            if cand is None:
                continue
            cand_path = f"{block_path}.{eattr}" if block_path else eattr
            if isinstance(cand, list) and len(cand) > 1 and all(isinstance(x, nn.Module) for x in cand):
                experts_kind = "expert_list"
                experts_path = cand_path
                experts_obj = cand
                num_experts = len(cand)
                break
            if isinstance(cand, nn.Module):
                sw = _find_switch_linear_children(cand, cand_path)
                if sw:
                    experts_kind = "switch"
                    experts_path = cand_path
                    experts_obj = cand
                    num_experts = int(sw[0][1].num_experts)
                    break

        if experts_kind is None or experts_path is None or num_experts <= 1:
            continue
        if id(experts_obj) in seen_experts_ids:
            continue
        seen_experts_ids.add(id(experts_obj))

        router_path = f"{block_path}.{router_attr}" if block_path else router_attr

        # Identify shared expert / parallel dense MLP modules (MUST remain protected!)
        shared_paths: list[str] = []
        for sattr in ("shared_expert", "shared_experts", "shared_mlp"):
            scand = getattr(mod, sattr, None)
            if isinstance(scand, nn.Module):
                shared_paths.append(f"{block_path}.{sattr}" if block_path else sattr)
        # Gemma4-style parallel dense `mlp` inside a decoder layer alongside MoE `router` + `experts`
        mlp_cand = getattr(mod, "mlp", None)
        if isinstance(mlp_cand, nn.Module) and mlp_cand is not experts_obj:
            mlp_path = f"{block_path}.mlp" if block_path else "mlp"
            if mlp_path not in shared_paths and mlp_path != experts_path:
                shared_paths.append(mlp_path)

        top_k = _infer_moe_top_k(mod, router_mod, model, num_experts)
        blocks.append(
            MoEBlockInfo(
                block_path=block_path or "root",
                router_path=router_path,
                experts_path=experts_path,
                experts_kind=experts_kind,
                shared_paths=tuple(shared_paths),
                num_experts=num_experts,
                top_k=top_k,
            )
        )

    blocks.sort(key=lambda b: b.block_path)
    return blocks


def _gini_coefficient(values: Sequence[float]) -> float:
    n = len(values)
    if n <= 1:
        return 0.0
    total = float(sum(values))
    if total <= 0.0:
        return 0.0
    sorted_vals = sorted(float(v) for v in values)
    weighted = sum((2 * (i + 1) - n - 1) * v for i, v in enumerate(sorted_vals))
    return max(0.0, min(1.0, weighted / (n * total)))


_INT_DTYPES = frozenset({mx.int8, mx.int16, mx.int32, mx.int64, mx.uint8, mx.uint16, mx.uint32, mx.uint64})


class _RouterFrequencyCatcher(nn.Module):
    """Non-invasive wrapper intercepting MoE router outputs to record per-expert frequencies."""

    def __init__(self, wrapped: nn.Module, num_experts: int, top_k: int) -> None:
        super().__init__()
        self._wrapped = wrapped
        self._num_experts = int(num_experts)
        self._top_k = int(top_k)
        self.counts = np.zeros(self._num_experts, dtype=np.float64)
        self.weight_sums = np.zeros(self._num_experts, dtype=np.float64)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        out = self._wrapped(*args, **kwargs)
        top_idx: mx.array | None = None
        top_w: mx.array | None = None

        if isinstance(out, tuple) and len(out) >= 3:
            top_w = out[1]
            top_idx = out[2]
        elif isinstance(out, tuple) and len(out) == 2:
            a, b = out
            if isinstance(a, mx.array) and a.dtype in _INT_DTYPES:
                top_idx, top_w = a, b
            else:
                top_w, top_idx = a, b
        elif isinstance(out, mx.array):
            logits = mx.stop_gradient(out.astype(mx.float32)).reshape(-1, int(out.shape[-1]))
            probs = mx.softmax(logits, axis=-1)
            k = min(self._top_k, int(logits.shape[-1]))
            top_idx = mx.argpartition(-probs, kth=k - 1, axis=-1)[..., :k]
            top_w = mx.take_along_axis(probs, top_idx, axis=-1)

        if isinstance(top_idx, mx.array):
            mx.eval(top_idx)
            idx_np = np.asarray(top_idx).reshape(-1).astype(np.int64)
            valid = (idx_np >= 0) & (idx_np < self._num_experts)
            idx_np = idx_np[valid]
            if idx_np.size > 0:
                np.add.at(self.counts, idx_np, 1.0)
                if isinstance(top_w, mx.array):
                    mx.eval(top_w)
                    w_np = np.asarray(top_w.astype(mx.float32)).reshape(-1).astype(np.float64)[valid]
                    np.add.at(self.weight_sums, idx_np, w_np)
                else:
                    np.add.at(self.weight_sums, idx_np, 1.0)

        return out


def calibrate_moe_expert_frequencies(
    model: nn.Module,
    calibration_token_batches: Sequence[mx.array] | mx.array,
    *,
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Profile per-layer, per-expert routing frequencies across all Sparse MoE blocks in `model`."""
    blocks = detect_moe_blocks(model)
    if not blocks:
        return {"num_moe_layers": 0, "mean_gini": 0.0, "mean_entropy": 0.0, "layers": {}}

    batches = _normalize_token_batches(calibration_token_batches)
    if max_batches is not None:
        batches = batches[: max(1, int(max_batches))]

    orig_routers: list[tuple[str, nn.Module]] = []
    catchers: dict[str, _RouterFrequencyCatcher] = {}

    try:
        for b in blocks:
            rmod = _get_submodule(model, b.router_path)
            orig_routers.append((b.router_path, rmod))
            catcher = _RouterFrequencyCatcher(rmod, num_experts=b.num_experts, top_k=b.top_k)
            catchers[b.block_path] = catcher
            _set_submodule(model, b.router_path, catcher)

        for batch in batches:
            out = model(batch)
            mx.eval(out)
    finally:
        for rpath, rmod in orig_routers:
            _set_submodule(model, rpath, rmod)

    layers_out: dict[str, dict[str, Any]] = {}
    ginis: list[float] = []
    entropies: list[float] = []

    for b in blocks:
        c = catchers[b.block_path].counts
        ws = catchers[b.block_path].weight_sums
        total_slots = float(c.sum())
        if total_slots > 0.0:
            freqs = [float(ci / total_slots) for ci in c]
        else:
            freqs = [1.0 / float(b.num_experts)] * b.num_experts
        mean_gw = [float(ws[i] / c[i]) if c[i] > 0.0 else 0.0 for i in range(b.num_experts)]
        entropy = -sum(p * math.log(p) for p in freqs if p > 1e-12)
        norm_ent = entropy / math.log(max(2, b.num_experts))
        gini = _gini_coefficient(c.tolist() if total_slots > 0.0 else freqs)
        ginis.append(gini)
        entropies.append(entropy)

        layers_out[b.block_path] = {
            "num_experts": b.num_experts,
            "top_k": b.top_k,
            "total_slots": int(round(total_slots)),
            "token_counts": [int(round(ci)) for ci in c],
            "routing_freq": [round(p, 6) for p in freqs],
            "mean_gate_weight": [round(g, 6) for g in mean_gw],
            "entropy": round(entropy, 6),
            "normalized_entropy": round(norm_ent, 6),
            "hot_cold_gini": round(gini, 6),
        }

    return {
        "num_moe_layers": len(blocks),
        "mean_gini": round(sum(ginis) / max(1, len(ginis)), 6),
        "mean_entropy": round(sum(entropies) / max(1, len(entropies)), 6),
        "layers": layers_out,
    }


class _PaddedTernaryLinear(nn.Module):
    """Thin padding wrapper around `TernaryLinear` when `in_features % 256 != 0`."""

    def __init__(self, linear: nn.Linear, *, scale_mode: Literal["absmax", "absmean"] = "absmean") -> None:
        super().__init__()
        w = linear.weight
        d_out, d_in = int(w.shape[0]), int(w.shape[1])
        pad = (QK_K - (d_in % QK_K)) % QK_K
        w_pad = mx.pad(w, [(0, 0), (0, pad)]) if pad > 0 else w
        bias = linear.bias if ("bias" in linear and linear.bias is not None) else None
        self.ternary = TernaryLinear.from_float(w_pad, bias=bias, fmt="tq1_0", scale_mode=scale_mode)
        self.in_features = d_in
        self.out_features = d_out
        self.pad = pad
        self.logical_num_params = d_out * d_in

    def __call__(self, x: mx.array) -> mx.array:
        if self.pad > 0:
            pad_widths = [(0, 0)] * (x.ndim - 1) + [(0, self.pad)]
            x = mx.pad(x, pad_widths)
        return self.ternary(x)


class _AffineExpertTier(nn.Module):
    """Packed native MLX affine quantized 3D expert bucket for `MixedPrecisionSwitchLinear`."""

    is_expert_tier: bool = True

    def __init__(self, weight_3d: mx.array, *, bits: int, group_size: int = 64) -> None:
        super().__init__()
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.num_experts = int(weight_3d.shape[0])
        self.out_features = int(weight_3d.shape[1])
        self.in_features = int(weight_3d.shape[2])
        q_w, scales, biases = mx.quantize(weight_3d, group_size=self.group_size, bits=self.bits, mode="affine")
        self.weight = q_w
        self.scales = scales
        self.biases = biases
        self.freeze()

    def __call__(self, x: mx.array, local_indices: mx.array) -> mx.array:
        return mx.gather_qmm(
            x,
            self["weight"],
            self["scales"],
            self["biases"],
            rhs_indices=local_indices,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode="affine",
        )


class _TernaryExpertTier(nn.Module):
    """Packed native GGML `TQ1_0` (1.6875 bpw) 3D cold-expert bucket for `MixedPrecisionSwitchLinear`."""

    is_expert_tier: bool = True

    def __init__(
        self,
        weight_3d: mx.array,
        *,
        scale_mode: Literal["absmax", "absmean"] = "absmean",
    ) -> None:
        super().__init__()
        e_cnt, d_out, d_in = int(weight_3d.shape[0]), int(weight_3d.shape[1]), int(weight_3d.shape[2])
        pad = (QK_K - (d_in % QK_K)) % QK_K
        w_pad = mx.pad(weight_3d, [(0, 0), (0, 0), (0, pad)]) if pad > 0 else weight_3d
        self.num_experts = e_cnt
        self.out_features = d_out
        self.in_features = d_in
        self.pad = pad
        self.logical_num_params = e_cnt * d_out * d_in
        self.bpw = TQ1_0_BPW
        self.weight_blocks = mx.contiguous(quantize_tq1_0(w_pad, scale_mode=scale_mode))
        self.freeze()

    def __call__(self, x: mx.array, local_indices_np: np.ndarray) -> mx.array:
        # x has shape (N_t, 1, in_features)
        x_2d = x.squeeze(1)
        if self.pad > 0:
            x_2d = mx.pad(x_2d, [(0, 0), (0, self.pad)])
        n_t = int(x_2d.shape[0])
        out = mx.zeros((n_t, self.out_features), dtype=x.dtype)
        wb_all = self["weight_blocks"]
        for le in np.unique(local_indices_np):
            pos = np.flatnonzero(local_indices_np == le)
            pos_mx = mx.array(pos, dtype=mx.int32)
            x_sub = x_2d[pos_mx]
            wb_le = wb_all[int(le)]
            y_sub = (
                metal_tq1_0_gemv(x_sub, wb_le)
                if pos.size <= 4
                else metal_tq1_0_gemm_m16(x_sub, wb_le)
            )
            out[pos_mx] = y_sub.astype(x.dtype)
        return out[:, None, :]


class MixedPrecisionSwitchLinear(nn.Module):
    """Per-expert mixed-precision drop-in replacement for `SwitchLinear` supporting affine + native `TQ1_0` tiers."""

    def __init__(
        self,
        weight: mx.array,
        expert_bits: Sequence[int],
        *,
        bias: mx.array | None = None,
        group_size: int = 64,
    ) -> None:
        super().__init__()
        if weight.ndim != 3:
            raise ValueError(f"Expected 3D SwitchLinear weight (E, out, in), got {weight.shape}")
        e_cnt, d_out, d_in = int(weight.shape[0]), int(weight.shape[1]), int(weight.shape[2])
        if len(expert_bits) != e_cnt:
            raise ValueError(f"Expected {e_cnt} expert bitwidths, got {len(expert_bits)}")

        self.num_experts = e_cnt
        self.out_features = d_out
        self.in_features = d_in
        self.group_size = int(group_size)
        self.expert_bits = tuple(int(b) for b in expert_bits)

        unique_bits = sorted(set(self.expert_bits), reverse=True)
        tiers: list[nn.Module] = []
        tier_bits: list[int] = []
        expert_to_tier = [0] * e_cnt
        expert_to_local = [0] * e_cnt

        for t_idx, b in enumerate(unique_bits):
            e_ids = [e for e, eb in enumerate(self.expert_bits) if eb == b]
            w_sub = weight[mx.array(e_ids, dtype=mx.int32)]
            if b == 1:
                tier_mod: nn.Module = _TernaryExpertTier(w_sub, scale_mode="absmean")
            else:
                tier_mod = _AffineExpertTier(w_sub, bits=b, group_size=self.group_size)
            tiers.append(tier_mod)
            tier_bits.append(b)
            for local_i, global_e in enumerate(e_ids):
                expert_to_tier[global_e] = t_idx
                expert_to_local[global_e] = local_i

        self.tiers = tiers
        self._tier_bits = tuple(tier_bits)
        self._expert_to_tier_np = np.asarray(expert_to_tier, dtype=np.int32)
        self._expert_to_local_np = np.asarray(expert_to_local, dtype=np.int32)
        if bias is not None:
            self.bias = bias
        self.freeze()

    @property
    def input_dims(self) -> int:
        return self.in_features

    @property
    def output_dims(self) -> int:
        return self.out_features

    def __call__(self, x: mx.array, indices: mx.array, sorted_indices: bool = False) -> mx.array:
        idx_shape = tuple(int(s) for s in indices.shape)
        x_bcast = mx.broadcast_to(x, (*idx_shape, 1, self.in_features))
        x_flat = x_bcast.reshape(-1, 1, self.in_features)
        idx_flat = indices.reshape(-1)
        mx.eval(idx_flat)
        idx_np = np.asarray(idx_flat, dtype=np.int64)

        n_slots = int(idx_np.size)
        out_flat = mx.zeros((n_slots, 1, self.out_features), dtype=x.dtype)
        slot_tiers = self._expert_to_tier_np[idx_np]

        for t_idx, tier in enumerate(self.tiers):
            pos = np.flatnonzero(slot_tiers == t_idx)
            if pos.size == 0:
                continue
            pos_mx = mx.array(pos, dtype=mx.int32)
            x_t = x_flat[pos_mx]
            local_np = self._expert_to_local_np[idx_np[pos]]
            if isinstance(tier, _TernaryExpertTier):
                y_t = tier(x_t, local_np)
            else:
                y_t = tier(x_t, mx.array(local_np, dtype=mx.int32))
            out_flat[pos_mx] = y_t.astype(x.dtype)

        out = out_flat.reshape(*idx_shape, 1, self.out_features)
        if "bias" in self:
            out = out + mx.expand_dims(self["bias"][indices], -2)
        return out


def _fallback_moe_frequencies(model: nn.Module, block: MoEBlockInfo) -> list[float]:
    """Deterministic L2 weight-norm fallback when no routing frequencies are supplied."""
    exp_obj = _get_submodule(model, block.experts_path)
    norms: list[float] = []
    if block.experts_kind == "switch":
        sw_list = _find_switch_linear_children(exp_obj, block.experts_path)
        for e in range(block.num_experts):
            sq = 0.0
            for _, sw in sw_list:
                w_e = sw.weight[e].astype(mx.float32)
                sq += float(mx.sum(w_e * w_e).item())
            norms.append(math.sqrt(sq) + 1e-6)
    else:
        for e in range(block.num_experts):
            sq = 0.0
            for _, arr in tree_flatten(exp_obj[e].parameters()):
                if isinstance(arr, mx.array):
                    a = arr.astype(mx.float32)
                    sq += float(mx.sum(a * a).item())
            norms.append(math.sqrt(sq) + 1e-6)
    total = sum(norms)
    return [v / total for v in norms]


def _resolve_block_frequencies(
    model: nn.Module,
    block: MoEBlockInfo,
    expert_freqs: dict[str, Any] | None,
) -> list[float]:
    if expert_freqs is not None:
        # Format 1: output dict of `calibrate_moe_expert_frequencies`
        if "layers" in expert_freqs and isinstance(expert_freqs["layers"], dict):
            layer_entry = expert_freqs["layers"].get(block.block_path)
            if isinstance(layer_entry, dict) and "routing_freq" in layer_entry:
                rf = list(layer_entry["routing_freq"])
                if len(rf) == block.num_experts:
                    return [float(v) for v in rf]
        # Format 2: direct mapping `{block_path: [f_0, ..., f_{E-1}]}` or `{block_path: {"routing_freq": [...]}}`
        direct = expert_freqs.get(block.block_path)
        if isinstance(direct, dict) and "routing_freq" in direct and len(direct["routing_freq"]) == block.num_experts:
            return [float(v) for v in direct["routing_freq"]]
        if isinstance(direct, Sequence) and not isinstance(direct, (str, bytes)) and len(direct) == block.num_experts:
            return [float(v) for v in direct]
    return _fallback_moe_frequencies(model, block)


def _quantize_linear_to_tq1_0(mod: nn.Linear) -> nn.Module:
    if int(mod.weight.shape[-1]) % QK_K == 0:
        return TernaryLinear.from_linear(mod, fmt="tq1_0", scale_mode="absmean")
    return _PaddedTernaryLinear(mod, scale_mode="absmean")


def apply_moe_expert_oq(
    model: nn.Module,
    expert_freqs: dict[str, Any] | None = None,
    *,
    preset: str = "freq_4_3_2",
    group_size: int = 64,
    hot_frac: float | None = None,
    mid_frac: float | None = None,
    protect_router_bits: int = 16,
    protect_shared_bits: int = 16,
    quantize_attention_bits: int | None = None,
    inplace: bool = False,
    peak_bandwidth_gbs: float = APPLE_M5_PRO_BANDWIDTH_GBS,
) -> tuple[nn.Module, MoEQuantizationReport]:
    """Apply Sparse MoE routing-frequency mixed precision (`moe_expert_oq`) in-place or on a copy.

    Supported verified presets (`compression-v1`):
    - `"freq_6_4_2"`: Top hot experts 6-bit, warm 4-bit, cold 2-bit (`+6.25 pp` over iso-memory Q4)
    - `"freq_4_3_2"`: Hot 4-bit, warm 3-bit, cold 2-bit (`+9.38 pp` on sealed confirm)
    - `"freq_4_3_1_ternary"`: Hot 4-bit, warm 3-bit, cold experts packed into native 1.69-bit `TQ1_0`

    Hard Invariant:
    - ALWAYS protects MoE routers (`gate`/`router`) and shared experts (`shared_expert`/dense `mlp`)
      in FP16/BF16 by default (never quantized below 8-bit/FP16; raises `ValueError` if < 8).
    """
    preset_key = preset.strip().lower()
    if preset_key not in MOE_EXPERT_OQ_PRESETS:
        raise ValueError(
            f"Unknown MoE Expert-oQ preset {preset!r}; expected one of {tuple(MOE_EXPERT_OQ_PRESETS)}"
        )
    if protect_router_bits < 8:
        raise ValueError(
            f"Hard invariant violated: protect_router_bits={protect_router_bits}; "
            "MoE routers (`gate`/`router`) must NEVER be quantized below 8-bit/FP16 (default 16)."
        )
    if protect_shared_bits < 8:
        raise ValueError(
            f"Hard invariant violated: protect_shared_bits={protect_shared_bits}; "
            "MoE shared experts / parallel dense MLPs must NEVER be quantized below 8-bit/FP16 (default 16)."
        )

    spec = MOE_EXPERT_OQ_PRESETS[preset_key]
    hot_bits = int(spec["hot_bits"])
    mid_bits = int(spec["mid_bits"])
    cold_bits = int(spec["cold_bits"])
    h_frac = float(spec["hot_frac"]) if hot_frac is None else float(hot_frac)
    m_frac = float(spec["mid_frac"]) if mid_frac is None else float(mid_frac)

    orig_bytes = model_parameter_bytes(model)
    q_model = model if inplace else copy.deepcopy(model)
    blocks = detect_moe_blocks(q_model)

    expert_bit_map: dict[str, list[int]] = {}
    tier_counts: dict[str, dict[str, int]] = {}
    protected_router_paths: list[str] = []
    protected_shared_paths: list[str] = []
    protected_prefixes: set[str] = set()
    layer_specs: dict[str, dict[str, Any]] = {}
    ternary_cold_experts = 0

    for block in blocks:
        protected_router_paths.append(block.router_path)
        protected_prefixes.add(block.router_path)
        for sp in block.shared_paths:
            protected_shared_paths.append(sp)
            protected_prefixes.add(sp)

        e_cnt = block.num_experts
        freqs = _resolve_block_frequencies(q_model, block, expert_freqs)
        ranked = sorted(range(e_cnt), key=lambda i: (-freqs[i], i))

        n_hot = max(1, int(round(h_frac * e_cnt)))
        n_mid = min(max(0, e_cnt - n_hot), int(round(m_frac * e_cnt)))
        n_cold = e_cnt - n_hot - n_mid

        assigned = [cold_bits] * e_cnt
        for pos, e_idx in enumerate(ranked):
            if pos < n_hot:
                assigned[e_idx] = hot_bits
            elif pos < n_hot + n_mid:
                assigned[e_idx] = mid_bits
            else:
                assigned[e_idx] = cold_bits

        if cold_bits == 1:
            ternary_cold_experts += n_cold

        expert_bit_map[block.block_path] = list(assigned)
        tier_counts[block.block_path] = {"hot": n_hot, "mid": n_mid, "cold": n_cold}

        exp_obj = _get_submodule(q_model, block.experts_path)
        if block.experts_kind == "switch":
            sw_children = _find_switch_linear_children(exp_obj, block.experts_path)
            for sw_path, sw_mod in sw_children:
                bias = sw_mod.bias if ("bias" in sw_mod and sw_mod.bias is not None) else None
                mixed_sw = MixedPrecisionSwitchLinear(
                    sw_mod.weight,
                    assigned,
                    bias=bias,
                    group_size=group_size,
                )
                _set_submodule(q_model, sw_path, mixed_sw)
                layer_specs[sw_path] = {
                    "preset": preset_key,
                    "expert_bits": list(assigned),
                    "group_size": group_size,
                    "cold_format": spec["cold_format"],
                }
        else:
            for e_idx, bits in enumerate(assigned):
                exp_mod = exp_obj[e_idx]
                exp_prefix = f"{block.experts_path}.{e_idx}"
                for rel, sub in list(exp_mod.named_modules()):
                    if not isinstance(sub, nn.Linear):
                        continue
                    sub_path = f"{exp_prefix}.{rel}" if rel else exp_prefix
                    if bits == 1:
                        q_sub = _quantize_linear_to_tq1_0(sub)
                        _set_submodule(q_model, sub_path, q_sub)
                        layer_specs[sub_path] = {"bits": 1, "mode": "tq1_0", "bpw": TQ1_0_BPW}
                    elif int(sub.weight.shape[-1]) % group_size == 0:
                        q_sub = sub.to_quantized(group_size=group_size, bits=bits, mode="affine")
                        _set_submodule(q_model, sub_path, q_sub)
                        layer_specs[sub_path] = {"bits": bits, "group_size": group_size, "mode": "affine"}

        # Optional explicit Q8 quantization for routers/shared ONLY when requested (default 16 = strictly FP16/BF16!)
        if protect_router_bits == 8:
            rmod = _get_submodule(q_model, block.router_path)
            for rel, sub in list(rmod.named_modules()):
                if isinstance(sub, nn.Linear) and int(sub.weight.shape[-1]) % group_size == 0:
                    r_sub_path = f"{block.router_path}.{rel}" if rel else block.router_path
                    _set_submodule(q_model, r_sub_path, sub.to_quantized(group_size=group_size, bits=8, mode="affine"))
        if protect_shared_bits == 8:
            for sp in block.shared_paths:
                smod = _get_submodule(q_model, sp)
                for rel, sub in list(smod.named_modules()):
                    if isinstance(sub, nn.Linear) and int(sub.weight.shape[-1]) % group_size == 0:
                        s_sub_path = f"{sp}.{rel}" if rel else sp
                        _set_submodule(q_model, s_sub_path, sub.to_quantized(group_size=group_size, bits=8, mode="affine"))

    # Optional non-MoE attention/linear quantization (strictly excluding routers, shared experts, embeddings, lm_head)
    if quantize_attention_bits is not None:
        _, attn_bits, attn_gs = validate_quant_mode("affine", bits=int(quantize_attention_bits), group_size=group_size)
        expert_prefixes = {b.experts_path for b in blocks}

        def _under_any(path: str, prefixes: set[str]) -> bool:
            return any(path == p or path.startswith(f"{p}.") for p in prefixes)

        for path, mod in tree_flatten(q_model.leaf_modules(), is_leaf=nn.Module.is_module):
            if not isinstance(mod, nn.Linear):
                continue
            if _is_lm_head_path(path):
                continue
            if _under_any(path, protected_prefixes) or _under_any(path, expert_prefixes):
                continue
            if int(mod.weight.shape[-1]) % attn_gs != 0:
                continue
            _set_submodule(q_model, path, mod.to_quantized(group_size=attn_gs, bits=attn_bits, mode="affine"))
            layer_specs[path] = {"bits": attn_bits, "group_size": attn_gs, "mode": "affine"}

    mx.eval(q_model.parameters())
    base_rep = _build_quant_report(
        q_model,
        mode=f"moe_expert_oq:{preset_key}",
        original_bytes=orig_bytes,
        layer_specs=layer_specs,
        peak_bandwidth_gbs=peak_bandwidth_gbs,
    )

    return q_model, MoEQuantizationReport(
        mode=base_rep.mode,
        effective_bpw=base_rep.effective_bpw,
        total_bytes=base_rep.total_bytes,
        total_params=base_rep.total_params,
        original_bytes=base_rep.original_bytes,
        compression_ratio=base_rep.compression_ratio,
        theoretical_decode_tok_s=base_rep.theoretical_decode_tok_s,
        peak_bandwidth_gbs=base_rep.peak_bandwidth_gbs,
        bit_histogram=base_rep.bit_histogram,
        param_histogram=base_rep.param_histogram,
        layer_specs=base_rep.layer_specs,
        preset=preset_key,
        num_moe_layers=len(blocks),
        expert_bit_map=expert_bit_map,
        tier_counts=tier_counts,
        protected_router_paths=protected_router_paths,
        protected_shared_paths=protected_shared_paths,
        ternary_cold_experts=ternary_cold_experts,
    )


# ---------------------------------------------------------------------------
# 8. Empirical Deployment Guardrails & Conflict Matrix Validator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CompressionDiagnostic:
    """Single empirical guardrail diagnostic from `compression-v1`."""

    code: str
    severity: Literal["error", "warning", "advisory"]
    message: str
    empirical_delta_pp: float | None = None
    recommendation: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "empirical_delta_pp": self.empirical_delta_pp,
            "recommendation": self.recommendation,
        }


class CompressionConflictError(ValueError):
    """Raised when a compression stack violates a hard empirical conflict rule."""

    def __init__(self, conflicts: Sequence[CompressionDiagnostic]) -> None:
        self.conflicts = tuple(conflicts)
        lines = [f"Compression stack rejected ({len(self.conflicts)} hard conflict(s)):"]
        for c in self.conflicts:
            delta_str = f" [empirical {c.empirical_delta_pp:+.2f} pp]" if c.empirical_delta_pp is not None else ""
            rec_str = f" -> Recommended: {c.recommendation}" if c.recommendation else ""
            lines.append(f"  - [{c.code}]{delta_str} {c.message}{rec_str}")
        super().__init__("\n".join(lines))


@dataclass(frozen=True)
class StackValidationResult:
    """Structured outcome from `validate_compression_stack`."""

    valid: bool
    errors: tuple[CompressionDiagnostic, ...] = ()
    warnings: tuple[CompressionDiagnostic, ...] = ()
    advisories: tuple[CompressionDiagnostic, ...] = ()
    synergies: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "errors": [e.to_dict() for e in self.errors],
            "warnings": [w.to_dict() for w in self.warnings],
            "advisories": [a.to_dict() for a in self.advisories],
            "synergies": list(self.synergies),
        }


SMALL_POSTTRAINED_Q6_FLOOR_B: float = 2.0

CONFLICT_MATRIX_RULES: dict[str, dict[str, Any]] = {
    "SMALL_POSTTRAINED_Q4_CLIFF": {
        "empirical_delta_pp": -8.88,
        "severity": "error",
        "recommendation": "q6_g64",
    },
    "UNROTATED_MXFP4_GS32": {
        "empirical_delta_pp": -10.94,
        "severity": "warning_or_strict_error",
        "recommendation": "q4_hadamard_gs64 or nvfp4_gs16",
    },
    "UNROTATED_Q4_GS128": {
        "empirical_delta_pp": -10.16,
        "severity": "warning_or_strict_error",
        "recommendation": "q4_hadamard_gs64 or nvfp4_gs16",
    },
    "PRUNING_SUB4BIT_KURTOSIS": {
        "empirical_delta_pp": -17.19,
        "severity": "error",
        "recommendation": "Remove static pruning; use kquant_4.7b, sgoq_hadamard_4.7b, or dynamic TEAL sparsity.",
    },
    "ASVD_QUANT_CONFLICT": {
        "empirical_delta_pp": -6.25,
        "severity": "error",
        "recommendation": "Do not stack ASVD with <=4-bit weight quantization; use q4_hadamard_gs64 or sgoq_hadamard_4.7b.",
    },
    "UNIFORM_KV_LONG_CONTEXT": {
        "empirical_delta_pp": -36.72,
        "severity": "error",
        "recommendation": "kivi_q4 (3.56x, 100% lossless) or turboquant_fixed (5.12x, pad-aware 3-bit).",
    },
    "STOCK_TURBOQUANT_COLLAPSE": {
        "empirical_delta_pp": -88.28,
        "severity": "error",
        "recommendation": "turboquant_fixed (FP16 BOS sinks + per-channel centering + sqrt-RMS equalization) or kivi_q4.",
    },
    "GPTQ_QALORA_DOUBLE_GRID": {
        "empirical_delta_pp": -14.06,
        "severity": "error",
        "recommendation": "Warm-start QA-LoRA directly from BF16 or use zero-cost q4_hadamard_gs64.",
    },
    "ISO_MEMORY_CROSS_SCALE": {
        "empirical_delta_pp": -3.91,
        "severity": "advisory",
        "recommendation": "Apply q4_hadamard_gs64 or Q5 before stepping up dense parameter tier (8B Q8 beats 14B RTN Q4).",
    },
}

_STATIC_PRUNING_METHODS = frozenset(
    {
        "wanda",
        "sparsegpt",
        "2:4",
        "4:8",
        "wanda_2:4",
        "sparsegpt_2:4",
        "wanda_4:8",
        "shortgpt",
        "magnitude",
        "swiglu_width",
        "width",
        "depth",
        "gqa_head",
        "static_pruning",
        "unstructured",
        "structured",
        "csr",
    }
)

_UNIFORM_LOWBIT_KV_MODES = frozenset(
    {
        "affine_q4",
        "uniform_q4",
        "uniform_affine_q4",
        "q4",
        "quantized_q4",
        "affine_q3",
        "uniform_q3",
        "uniform_affine_q3",
        "q3",
        "affine_q2",
        "uniform_q2",
        "uniform_affine_q2",
        "q2",
    }
)

_STOCK_TURBOQUANT_MODES = frozenset(
    {
        "turboquant_stock",
        "turboquant_stock_3bit",
        "turboquant_stock_4bit",
        "stock_turboquant",
    }
)


def _normalize_preset_config(
    weight_preset: str | None,
    weight_mode: str | None,
    weight_bits: int | float | None,
    weight_group_size: int | None,
    weight_enhancer: str,
    hadamard_rotated: bool | None,
) -> tuple[str | None, int | float | None, int | None, str, bool]:
    mode = weight_mode.strip().lower() if weight_mode else None
    bits = weight_bits
    gs = weight_group_size
    enh = weight_enhancer.strip().lower() if weight_enhancer else "rtn"
    had = hadamard_rotated

    if weight_preset:
        pk = weight_preset.strip().lower()
        if pk in ("q6_g64", "q6_gs64", "q6", "affine_q6", "affine_q6_gs64"):
            mode, bits, gs = "affine", 6, gs or 64
        elif pk == "q4_hadamard_gs64":
            mode, bits, gs, enh, had = mode or "affine", bits or 4, gs or 64, "hadamard", True
        elif pk == "kquant_4.7b":
            mode, bits, gs = mode or "affine", bits or 4.71, gs or 64
        elif pk == "sgoq_hadamard_4.7b":
            mode, bits, gs, enh, had = mode or "affine", bits or 4.71, gs or 64, "hadamard", True
        elif pk == "awq_q3":
            mode, bits, gs, enh = mode or "affine", bits or 3, gs or 64, "awq"
        elif pk in ("mxfp4", "mxfp4_gs32"):
            mode, bits, gs = "mxfp4", 4, gs or 32
        elif pk in ("nvfp4", "nvfp4_gs16"):
            mode, bits, gs = "nvfp4", 4, gs or 16
        elif pk in ("q4_gs128", "affine_q4_gs128"):
            mode, bits, gs = "affine", 4, 128
        elif pk in ("q4_gs64", "q4", "affine_q4", "affine_q4_gs64"):
            mode, bits, gs = "affine", 4, gs or 64
        elif pk in ("q3", "q3_gs64", "affine_q3"):
            mode, bits, gs = "affine", 3, gs or 64
        elif pk in ("q2", "q2_gs64", "affine_q2"):
            mode, bits, gs = "affine", 2, gs or 64
        elif pk in ("tq1_0", "tq2_0", "ternary"):
            mode, bits = pk, 1.69 if pk != "tq2_0" else 2.06
        elif pk in MOE_EXPERT_OQ_PRESETS:
            mode = pk
            bits = 4.19 if pk == "freq_4_3_2" else (4.94 if pk == "freq_6_4_2" else 3.98)
            gs = gs or 64

    if had is None:
        had = (enh == "hadamard") or (weight_preset is not None and "hadamard" in weight_preset.lower())
    return mode, bits, gs, enh, bool(had)


def validate_compression_stack(
    *,
    weight_preset: str | None = None,
    weight_mode: str | None = None,
    weight_bits: int | float | None = None,
    weight_group_size: int | None = None,
    weight_enhancer: str = "rtn",
    hadamard_rotated: bool | None = None,
    pruning_method: str | None = None,
    low_rank_method: str | None = None,
    qat_method: str | None = None,
    kv_cache_mode: str | None = None,
    context_length: int = 16384,
    architecture: str = "dense",
    model_params_b: float | None = None,
    post_trained: bool = False,
    is_drafter: bool = False,
    allow_small_q4: bool = False,
    workload: str = "assistant",
    strict: bool = False,
    raise_on_conflict: bool = True,
) -> StackValidationResult:
    """Validate a proposed compression stack against `compression-v1` empirical guardrails & conflict matrix.

    Raises `CompressionConflictError` when `raise_on_conflict=True` and any hard conflict is detected
    (or when `strict=True` escalates unrotated MXFP4 / Q4 gs=128 warnings to hard blocks).
    """
    mode, bits, gs, enh, had = _normalize_preset_config(
        weight_preset, weight_mode, weight_bits, weight_group_size, weight_enhancer, hadamard_rotated
    )
    arch = architecture.strip().lower()
    wkld = workload.strip().lower()
    prune = pruning_method.strip().lower() if pruning_method else None
    low_rank = low_rank_method.strip().lower() if low_rank_method else None
    qat = qat_method.strip().lower() if qat_method else None
    kv_mode = kv_cache_mode.strip().lower() if kv_cache_mode else None

    errors: list[CompressionDiagnostic] = []
    warnings: list[CompressionDiagnostic] = []
    advisories: list[CompressionDiagnostic] = []
    synergies: list[str] = []

    def _add_warn_or_strict_err(diag: CompressionDiagnostic) -> None:
        if strict:
            errors.append(
                CompressionDiagnostic(
                    code=diag.code,
                    severity="error",
                    message=diag.message,
                    empirical_delta_pp=diag.empirical_delta_pp,
                    recommendation=diag.recommendation,
                )
            )
        else:
            warnings.append(diag)

    # 1. Unrotated MXFP4 (gs=32) warning / strict hard block
    if mode == "mxfp4" and not had and wkld == "assistant":
        _add_warn_or_strict_err(
            CompressionDiagnostic(
                code="UNROTATED_MXFP4_GS32",
                severity="warning",
                message=(
                    "Unrotated MXFP4 (gs=32) exhibits a silent -10.94 pp coding/tool accuracy drop "
                    "on dense assistant models despite flat WikiText perplexity."
                ),
                empirical_delta_pp=-10.94,
                recommendation="q4_hadamard_gs64 or nvfp4_gs16",
            )
        )

    # 2. Unrotated Q4 (gs=128) warning / strict hard block
    if mode == "affine" and bits == 4 and gs == 128 and not had and wkld == "assistant":
        _add_warn_or_strict_err(
            CompressionDiagnostic(
                code="UNROTATED_Q4_GS128",
                severity="warning",
                message=(
                    "Unrotated affine Q4 (gs=128) drops -10.16 pp on verifiable assistant tasks "
                    "despite near-flat perplexity."
                ),
                empirical_delta_pp=-10.16,
                recommendation="q4_hadamard_gs64 or nvfp4_gs16",
            )
        )

    # 3. Static pruning + weight quantization conflicts
    is_static_pruning = prune is not None and (
        prune in _STATIC_PRUNING_METHODS
        or any(tok in prune for tok in ("wanda", "sparsegpt", "2:4", "4:8", "shortgpt", "magnitude", "width", "depth", "csr"))
    ) and "teal" not in prune
    is_sub4_quant = (
        (bits is not None and float(bits) < 4.0)
        or mode in {"tq1_0", "tq2_0", "ternary"}
    )

    if is_static_pruning and is_sub4_quant:
        errors.append(
            CompressionDiagnostic(
                code="PRUNING_SUB4BIT_KURTOSIS",
                severity="error",
                message=(
                    f"Static pruning ({pruning_method!r}) stacked with sub-4-bit quantization "
                    f"(mode={mode!r}, bits={bits}) triggers a super-antagonistic kurtosis catastrophe "
                    "(-17.19 pp Wanda 50% + Q3 collapse)."
                ),
                empirical_delta_pp=-17.19,
                recommendation="Remove static pruning; use kquant_4.7b, sgoq_hadamard_4.7b, or dynamic TEAL sparsity.",
            )
        )
    elif is_static_pruning and bits is not None and float(bits) == 4.0:
        _add_warn_or_strict_err(
            CompressionDiagnostic(
                code="PRUNING_Q4_CONFLICT",
                severity="warning",
                message=(
                    f"Static pruning ({pruning_method!r}) stacked with Q4 incurs a documented "
                    "-1.56 to -2.34 pp antagonistic conflict and sits strictly below the quantization Pareto frontier."
                ),
                empirical_delta_pp=-2.34,
                recommendation="q4_hadamard_gs64 + dynamic TEAL sparsity (0.0 KL).",
            )
        )
    if prune is not None and "csr" in prune:
        errors.append(
            CompressionDiagnostic(
                code="CSR_SPARSITY_OVERHEAD",
                severity="error",
                message="Unstructured 50% CSR storage (7.50 GiB) exceeds uncompressed BF16 (7.49 GiB).",
                empirical_delta_pp=-17.97,
                recommendation="Use q4_hadamard_gs64 or dynamic TEAL sparsity instead of CSR unstructured pruning.",
            )
        )

    # 4. Low-rank factorization conflicts (ASVD + <=Q4, naive SVD, cross-layer tying)
    if low_rank is not None:
        if low_rank in {"svd", "naive_svd", "unweighted_svd", "cross_layer_tying", "weight_tying"}:
            errors.append(
                CompressionDiagnostic(
                    code="NAIVE_SVD_OR_WEIGHT_TYING",
                    severity="error",
                    message=(
                        f"Low-rank method {low_rank_method!r} collapses verifiable assistant accuracy to 0.0% "
                        "(PPL 139K-2.42M)."
                    ),
                    empirical_delta_pp=-88.28,
                    recommendation="Use q4_hadamard_gs64, kquant_4.7b, or sgoq_hadamard_4.7b.",
                )
            )
        elif "asvd" in low_rank and (
            (bits is not None and float(bits) <= 4.0) or mode in {"mxfp4", "nvfp4", "tq1_0", "tq2_0", "ternary"}
        ):
            errors.append(
                CompressionDiagnostic(
                    code="ASVD_QUANT_CONFLICT",
                    severity="error",
                    message=(
                        f"ASVD ({low_rank_method!r}) stacked with <=4-bit weight quantization "
                        f"(mode={mode!r}, bits={bits}) causes super-antagonistic sequential matmul "
                        "error compounding (-6.25 pp ASVD 80% + Q4 conflict)."
                    ),
                    empirical_delta_pp=-6.25,
                    recommendation="Remove ASVD; use q4_hadamard_gs64 or sgoq_hadamard_4.7b.",
                )
            )

    # 5. Double-grid GPTQ + QA-LoRA conflict
    if enh == "gptq" and qat is not None and any(tok in qat for tok in ("qalora", "qa_lora", "qa-lora")):
        errors.append(
            CompressionDiagnostic(
                code="GPTQ_QALORA_DOUBLE_GRID",
                severity="error",
                message=(
                    "Stacking QA-LoRA on top of GPTQ causes double-grid re-quantization degradation "
                    "(-14.06 pp conflict on Q3)."
                ),
                empirical_delta_pp=-14.06,
                recommendation="Warm-start QA-LoRA from BF16 or use zero-cost q4_hadamard_gs64.",
            )
        )

    # 6. Long-context KV-cache conflicts (Uniform Affine Q4/Q3/Q2 > 2K & Stock TurboQuant)
    if kv_mode is not None:
        if kv_mode in _STOCK_TURBOQUANT_MODES:
            errors.append(
                CompressionDiagnostic(
                    code="STOCK_TURBOQUANT_COLLAPSE",
                    severity="error",
                    message=(
                        f"Stock TurboQuant ({kv_cache_mode!r}) collapses long-context retrieval "
                        "(0% needle at 3-bit, KL 3.14-5.81; 20% at 4-bit)."
                    ),
                    empirical_delta_pp=-88.28,
                    recommendation="turboquant_fixed (FP16 BOS sinks + centering + sqrt-RMS equalization) or kivi_q4",
                )
            )
        elif kv_mode in _UNIFORM_LOWBIT_KV_MODES and context_length > 2048 and wkld == "assistant":
            errors.append(
                CompressionDiagnostic(
                    code="UNIFORM_KV_LONG_CONTEXT",
                    severity="error",
                    message=(
                        f"Uniform per-token {kv_cache_mode!r} KV cache at context_length={context_length} (> 2048) "
                        "fails long-context needle retrieval (15-20% needle, -36.72 pp 6-pillar on 4B) "
                        "due to RoPE outlier channels."
                    ),
                    empirical_delta_pp=-36.72,
                    recommendation="kivi_q4 (3.56x, 100% lossless) or turboquant_fixed (5.12x, pad-aware 3-bit)",
                )
            )

    # 7. Iso-Memory Cross-Scale Advisory (dense >=7B at raw unrotated RTN Q4)
    if (
        arch == "dense"
        and model_params_b is not None
        and float(model_params_b) >= 7.0
        and mode == "affine"
        and bits == 4
        and not had
        and enh == "rtn"
    ):
        advisories.append(
            CompressionDiagnostic(
                code="ISO_MEMORY_CROSS_SCALE",
                severity="advisory",
                message=(
                    f"Stepping up to a {model_params_b:.1f}B dense model with raw unrotated RTN Q4 "
                    "is dominated at iso-memory by a smaller tier at Q8 or by applying QuaRot Hadamard "
                    "(e.g., 8B Q8 12.09 GiB / 91.41% beats 14B RTN Q4 12.97 GiB / 88.28%; "
                    "4B Q8 7.22 GiB / 90.62% beats 8B RTN Q4 8.86 GiB / 88.28%)."
                ),
                empirical_delta_pp=-3.91,
                recommendation="q4_hadamard_gs64 or Q5 (gs=64) before stepping up dense parameter tier",
            )
        )

    # 7b. Post-trained <= 2.0B model / drafter Q4 cliff guardrail (-8.88 pp -> q6_g64 floor)
    is_small_posttrained_or_drafter = bool(is_drafter) or (
        bool(post_trained)
        and model_params_b is not None
        and float(model_params_b) <= SMALL_POSTTRAINED_Q6_FLOOR_B
    )
    is_le_4bit_quant = (
        (bits is not None and float(bits) <= 4.0)
        or mode in {"mxfp4", "nvfp4", "tq1_0", "tq2_0", "ternary"}
    )
    if is_small_posttrained_or_drafter and is_le_4bit_quant:
        role_desc = (
            "drafter model"
            if is_drafter
            else f"post-trained {float(model_params_b):.2f}B (<= {SMALL_POSTTRAINED_Q6_FLOOR_B:.1f}B) model"
        )
        cliff_msg = (
            f"Assigning <=4-bit quantization (mode={mode!r}, bits={bits}) to a {role_desc} "
            "hits the empirical -8.88 pp Q4 accuracy cliff. Use 'q6_g64' (bits=6, group_size=64; "
            "preserves full accuracy at ~104.4 tok/s) or pass allow_small_q4=True explicitly to override."
        )
        if allow_small_q4:
            warnings.append(
                CompressionDiagnostic(
                    code="SMALL_POSTTRAINED_Q4_CLIFF",
                    severity="warning",
                    message=f"{cliff_msg} [explicit override allow_small_q4=True active]",
                    empirical_delta_pp=-8.88,
                    recommendation="q6_g64",
                )
            )
            _warnings.warn(cliff_msg, UserWarning, stacklevel=2)
        else:
            errors.append(
                CompressionDiagnostic(
                    code="SMALL_POSTTRAINED_Q4_CLIFF",
                    severity="error",
                    message=cliff_msg,
                    empirical_delta_pp=-8.88,
                    recommendation="q6_g64",
                )
            )

    # 8. Verified Synergies
    if mode == "affine" and bits == 6 and gs == 64 and is_small_posttrained_or_drafter:
        synergies.append(
            "q6_g64 small post-trained / drafter floor: avoids the -8.88 pp Q4 cliff while sustaining ~104.4 tok/s."
        )
    if weight_preset and weight_preset.strip().lower() == "sgoq_hadamard_4.7b":
        synergies.append("sg-oQ Output-Fisher + QuaRot Hadamard: verified +0.78 to +1.56 pp synergy & lower KL.")
    if mode in MOE_EXPERT_OQ_PRESETS:
        synergies.append(
            f"MoE Expert-oQ ({mode}): verified +6.25 to +9.38 pp gain over uniform Q4 with FP16 router & shared protection."
        )
    if had and bits == 4 and kv_mode in {"kivi_q4", "turboquant_fixed"}:
        synergies.append(f"q4_hadamard_gs64 + {kv_mode}: verified production-orthogonal Pareto frontier stack.")
    if prune is not None and "teal" in prune:
        synergies.append("Dynamic TEAL activation sparsity: +11.8% decode bandwidth gain at 0.0 KL (orthogonal to weight quant).")

    result = StackValidationResult(
        valid=len(errors) == 0,
        errors=tuple(errors),
        warnings=tuple(warnings),
        advisories=tuple(advisories),
        synergies=tuple(synergies),
    )
    if raise_on_conflict and not result.valid:
        raise CompressionConflictError(result.errors)
    return result


def recommend_quant_preset(
    param_count_b: float,
    *,
    post_trained: bool = False,
    is_moe: bool = False,
    is_drafter: bool = False,
) -> str:
    """Recommend the verified quantization preset for a model tier (`posttrain-v1` + `compression-v1`).

    Rules:
    - Any drafter (`is_drafter=True`) OR any post-trained `<= 2.0B` model (`post_trained=True`
      and `param_count_b <= 2.0`) -> `"q6_g64"` (avoids the `-8.88 pp` Q4 accuracy cliff at `104.4 tok/s`).
    - Sparse MoE models (`is_moe=True`) -> `"freq_4_3_2"` (MoE Expert-oQ champion).
    - All other dense models (`> 2.0B` or base non-post-trained) -> `"q4_hadamard_gs64"`.
    """
    params = float(param_count_b)
    if not math.isfinite(params) or params <= 0.0:
        raise ValueError(f"param_count_b must be finite and > 0, got {param_count_b!r}")
    if is_drafter or (post_trained and params <= SMALL_POSTTRAINED_Q6_FLOOR_B):
        return "q6_g64"
    if is_moe:
        return "freq_4_3_2"
    return "q4_hadamard_gs64"


def validate_quant_config(
    *,
    preset: str | None = None,
    mode: str | None = None,
    bits: int | float | None = None,
    group_size: int | None = None,
    param_count_b: float | None = None,
    post_trained: bool = False,
    is_drafter: bool = False,
    is_moe: bool = False,
    allow_small_q4: bool = False,
    strict: bool = False,
    raise_on_conflict: bool = True,
    **stack_kwargs: Any,
) -> StackValidationResult:
    """Validate a quantization preset/config with the `<= 2.0B -> q6_g64` post-trained guardrail.

    Blocks (raises `CompressionConflictError` when `raise_on_conflict=True`, or returns
    `valid=False` when `raise_on_conflict=False`) whenever a post-trained `<= 2.0B` model
    or speculative drafter is assigned `<= 4`-bit quantization without explicit
    `allow_small_q4=True` override.
    """
    if param_count_b is not None:
        p_val = float(param_count_b)
        if not math.isfinite(p_val) or p_val <= 0.0:
            raise ValueError(f"param_count_b must be finite and > 0, got {param_count_b!r}")
    return validate_compression_stack(
        weight_preset=preset,
        weight_mode=mode,
        weight_bits=bits,
        weight_group_size=group_size,
        architecture="moe" if is_moe else "dense",
        model_params_b=param_count_b,
        post_trained=post_trained,
        is_drafter=is_drafter,
        allow_small_q4=allow_small_q4,
        strict=strict,
        raise_on_conflict=raise_on_conflict,
        **stack_kwargs,
    )


# ---------------------------------------------------------------------------
# 9. 64 GB Unified-Memory MacBook Deployment Profiles (`compression-v1`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Mac64GBDeploymentProfile:
    """Verified 64 GB Unified-Memory MacBook deployment tier from `compression-v1`."""

    name: str
    title: str
    architecture: str
    param_range_b: tuple[float, float]
    example_models: tuple[str, ...]
    weight_preset: str
    alternative_weight_presets: tuple[str, ...]
    kv_cache_mode: str
    long_context_kv_cache_mode: str
    accelerators: tuple[str, ...]
    resident_ram_gib_range: tuple[float, float]
    m5_pro_tok_s_range: tuple[float, float]
    m5_max_tok_s_range: tuple[float, float]
    usable_wired_limit_gib: float = 48.0
    rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "title": self.title,
            "architecture": self.architecture,
            "param_range_b": list(self.param_range_b),
            "example_models": list(self.example_models),
            "weight_preset": self.weight_preset,
            "alternative_weight_presets": list(self.alternative_weight_presets),
            "kv_cache_mode": self.kv_cache_mode,
            "long_context_kv_cache_mode": self.long_context_kv_cache_mode,
            "accelerators": list(self.accelerators),
            "resident_ram_gib_range": list(self.resident_ram_gib_range),
            "m5_pro_tok_s_range": list(self.m5_pro_tok_s_range),
            "m5_max_tok_s_range": list(self.m5_max_tok_s_range),
            "usable_wired_limit_gib": self.usable_wired_limit_gib,
            "rationale": self.rationale,
        }


@dataclass(frozen=True)
class Mac64GBProfileRecommendation:
    """Resolved deployment recommendation for a 64 GB MacBook workload."""

    name: str
    profile: Mac64GBDeploymentProfile
    weight_preset: str
    kv_cache_mode: str
    accelerators: tuple[str, ...]
    resident_ram_gib_range: tuple[float, float]
    estimated_tok_s_range: tuple[float, float]
    fits_budget: bool
    soc: str
    context_length: int
    validation: StackValidationResult

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "weight_preset": self.weight_preset,
            "kv_cache_mode": self.kv_cache_mode,
            "accelerators": list(self.accelerators),
            "resident_ram_gib_range": list(self.resident_ram_gib_range),
            "estimated_tok_s_range": list(self.estimated_tok_s_range),
            "fits_budget": self.fits_budget,
            "soc": self.soc,
            "context_length": self.context_length,
            "profile": self.profile.to_dict(),
            "validation": self.validation.to_dict(),
        }


MAC64GB_DEPLOYMENT_PROFILES: dict[str, Mac64GBDeploymentProfile] = {
    "flagship_moe": Mac64GBDeploymentProfile(
        name="flagship_moe",
        title="Max-Intelligence Flagship (Primary Daily Assistant)",
        architecture="moe",
        param_range_b=(26.0, 35.0),
        example_models=("Gemma-4-26B-A4B-it-QAT", "Qwen3-30B-A3B", "Qwen3-35B-A3B"),
        weight_preset="freq_4_3_2",
        alternative_weight_presets=("freq_6_4_2", "freq_4_3_1_ternary"),
        kv_cache_mode="kivi_q4",
        long_context_kv_cache_mode="turboquant_fixed",
        accelerators=("suffix_spec", "radix_prefix_cache"),
        resident_ram_gib_range=(13.0, 21.0),
        m5_pro_tok_s_range=(75.0, 85.0),
        m5_max_tok_s_range=(150.0, 200.0),
        usable_wired_limit_gib=48.0,
        rationale=(
            "Decouples intelligence (26B-35B capacity) from decode bandwidth (3B-4B active); "
            "MoE Expert-oQ freq_4_3_2 (+9.38 pp confirm) + kivi_q4 / turboquant_fixed leaves "
            ">28 GiB free on a 64 GB MacBook at 75-200 tok/s."
        ),
    ),
    "dense_reasoning": Mac64GBDeploymentProfile(
        name="dense_reasoning",
        title="High-Reliability Dense Reasoning (No-MoE Fallback)",
        architecture="dense",
        param_range_b=(14.0, 27.0),
        example_models=("Qwen3-14B", "Qwen3.8-27B", "Muse-Glimmer-1.5-30B"),
        weight_preset="q4_hadamard_gs64",
        alternative_weight_presets=("q5_gs64", "sgoq_hadamard_4.7b"),
        kv_cache_mode="kivi_q4",
        long_context_kv_cache_mode="turboquant_fixed",
        accelerators=("dflash2_spec", "teal_sparsity", "radix_prefix_cache"),
        resident_ram_gib_range=(10.5, 17.0),
        m5_pro_tok_s_range=(25.0, 30.0),
        m5_max_tok_s_range=(45.0, 65.0),
        usable_wired_limit_gib=48.0,
        rationale=(
            "Recovers the -3.1 to -3.9 pp RTN Q4 penalty via QuaRot Hadamard (or Q5) + kivi_q4 "
            "paired with DFlash-2 speculative decoding (~3x speedup) and dynamic TEAL sparsity (0.0 KL)."
        ),
    ),
    "coresident_sidecar": Mac64GBDeploymentProfile(
        name="coresident_sidecar",
        title="Ultra-Fast Co-Resident / Multi-Agent Sidecar",
        architecture="dense",
        param_range_b=(4.0, 8.0),
        example_models=("Qwen3-4B", "Qwen3-8B", "Qwen3.5-2B"),
        weight_preset="q4_hadamard_gs64",
        alternative_weight_presets=("kquant_4.7b", "sgoq_hadamard_4.7b"),
        kv_cache_mode="kivi_q4",
        long_context_kv_cache_mode="turboquant_fixed",
        accelerators=("suffix_spec", "radix_prefix_cache"),
        resident_ram_gib_range=(3.2, 7.0),
        m5_pro_tok_s_range=(55.0, 105.0),
        m5_max_tok_s_range=(110.0, 230.0),
        usable_wired_limit_gib=48.0,
        rationale=(
            "Beats 1.7B/2B BF16 by +21-25 pp in LESS RAM (3.2-7.0 GiB total @ 16K), "
            "delivering peak Intelligence/GB at 110-230 tok/s on M5 Max."
        ),
    ),
}


def recommend_mac64gb_profile(
    *,
    available_ram_gib: float = 48.0,
    architecture: str | None = None,
    model_params_b: float | None = None,
    context_length: int = 16384,
    priority: str = "intelligence",
    soc: str = "m5_max",
) -> Mac64GBProfileRecommendation:
    """Resolve the optimal 64 GB MacBook deployment profile & verified compression stack.

    Args:
        available_ram_gib: Usable GPU wired memory budget in GiB (48.0-49.9 GiB on 64 GB MacBook).
        architecture: Optional model family constraint (`None`, `"moe"`, `"dense"`, `"hybrid"`).
        model_params_b: Optional parameter count in billions.
        context_length: Target context window length (`>= 65536` selects `turboquant_fixed` 5.12x).
        priority: `"intelligence"`, `"reliability"` / `"reasoning"`, `"speed"` / `"coresident"`.
        soc: Apple Silicon tier (`"m5_pro"`, `"m4_max"`, `"m5_max"`).
    """
    arch_norm = architecture.strip().lower() if architecture else None
    prio_norm = priority.strip().lower()
    soc_norm = soc.strip().lower()

    if (
        prio_norm in {"coresident", "sidecar", "speed", "fast", "multi_agent"}
        or available_ram_gib < 10.5
        or (model_params_b is not None and float(model_params_b) <= 10.0 and arch_norm != "moe")
    ):
        prof = MAC64GB_DEPLOYMENT_PROFILES["coresident_sidecar"]
    elif arch_norm == "moe" or (
        arch_norm is None
        and prio_norm in {"intelligence", "flagship", "balanced"}
        and available_ram_gib >= 13.0
        and (model_params_b is None or float(model_params_b) >= 20.0)
    ):
        prof = MAC64GB_DEPLOYMENT_PROFILES["flagship_moe"]
    else:
        prof = MAC64GB_DEPLOYMENT_PROFILES["dense_reasoning"]

    kv_mode = prof.long_context_kv_cache_mode if context_length >= 65536 else prof.kv_cache_mode

    if soc_norm == "m5_pro":
        tok_range = prof.m5_pro_tok_s_range
    elif soc_norm == "m4_max":
        scale = 546.0 / 614.0
        tok_range = (round(prof.m5_max_tok_s_range[0] * scale, 1), round(prof.m5_max_tok_s_range[1] * scale, 1))
    else:
        tok_range = prof.m5_max_tok_s_range

    fits = float(available_ram_gib) >= prof.resident_ram_gib_range[0]
    val_arch = "moe" if prof.architecture == "moe" else "dense"
    validation = validate_compression_stack(
        weight_preset=prof.weight_preset,
        kv_cache_mode=kv_mode,
        context_length=context_length,
        architecture=val_arch,
        model_params_b=model_params_b,
        workload="assistant",
        strict=True,
        raise_on_conflict=False,
    )

    return Mac64GBProfileRecommendation(
        name=prof.name,
        profile=prof,
        weight_preset=prof.weight_preset,
        kv_cache_mode=kv_mode,
        accelerators=prof.accelerators,
        resident_ram_gib_range=prof.resident_ram_gib_range,
        estimated_tok_s_range=tok_range,
        fits_budget=fits,
        soc=soc_norm,
        context_length=int(context_length),
        validation=validation,
    )
