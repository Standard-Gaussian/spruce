"""Zero-Training Ragged-Width & Carved-Core Speculative Drafter for Apple Silicon MLX.

Inspired by `ParkingSoman`'s `Cale_Experimentation` finding: dense/MoE decoder models contain a
compact reasoning core with **non-uniform (ragged) per-layer MLP widths** — middle layers keeping
50–70% of intermediate channels while outer layers keep 15–30%, plus skipped low-sensitivity layers —
recoverable in-memory with **zero gradient training / zero backprop** via:

1. **Activation-Energy Channel Ranking** (output-weighted SwiGLU channel energy
   `E_j = ||z_j||_2^2 * ||W_down[:, j]||_2^2` when calibration hidden states are supplied, or
   multiplicative SwiGLU weight energy when `calib_hidden=None`).
2. **Closed-Form Ridge / Cholesky `down_proj` Repair** (exact Woodbury dual Cholesky when `N <= k`
   and primal Cholesky when `k < N`, regularizing toward the sliced parent weights `W_S` so
   calibration-set residual energy is absorbed without destabilizing out-of-distribution inputs).
3. **Clean FP & `nn.QuantizedLinear` Support** (automatically dequantizes quantized MLP projections,
   aligns each ragged width `d_ff[l]` to `group_size`, performs float32 ranking + Cholesky repair,
   and re-quantizes cleanly — without EVER mutating `target_model`!).
4. **`CarvedCoreDrafter`**: Subclasses `SmallModelDrafter` with rollback-safe `RollbackKVCache`,
   O(1) `sync_after_verify(num_accepted)` rollback, and automatic prefix-diff KV reuse, dropping
   directly into `SpeculativeOrchestrator` for **100% lossless exact speculative decoding**.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import mlx.core as mx
import mlx.nn as nn

from sg_infer.engine.cache.rollback_cache import RollbackKVCache, make_rollback_cache
from sg_infer.engine.speculative.orchestrator import (
    SmallModelDrafter,
    _grammar_advance,
    _grammar_clone,
    _grammar_token_mask,
)
from sg_infer.engine.speculative.verifier import (
    apply_lm_head,
    apply_logit_mask,
    logits_to_probs,
    sample_from_probs,
    trim_cache,
)
from sg_infer.types import DraftProposal

try:
    from mlx_lm.models.activations import swiglu as _mlx_swiglu
except Exception:
    _mlx_swiglu = None

try:
    from mlx_lm.models.base import create_attention_mask as _mlx_create_attention_mask
except Exception:
    _mlx_create_attention_mask = None


# ---------------------------------------------------------------------------
# Specifications, Calibration Data & Telemetry Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class RaggedCarveSpec:
    """Declarative specification for carving a ragged-width child draft model from a parent LM."""

    layer_keep_ratios: list[float]
    skip_layers: list[int] = field(default_factory=list)
    ridge_lambda: float = 0.05
    repair_down_proj: bool = True
    align_to: int = 32
    min_intermediate: int = 64
    preserve_quantization: bool = True
    quantize_bits: int | None = None
    quantize_group_size: int = 64
    quantize_attention: bool = False

    @classmethod
    def bell_profile(
        cls,
        num_layers: int,
        *,
        target_avg_keep: float = 0.35,
        outer_keep: float = 0.20,
        middle_keep: float = 0.60,
        skip_layers: Sequence[int] | None = None,
        ridge_lambda: float = 0.05,
        repair_down_proj: bool = True,
        align_to: int = 32,
        min_intermediate: int = 64,
        preserve_quantization: bool = True,
        quantize_bits: int | None = None,
        quantize_group_size: int = 64,
        quantize_attention: bool = False,
    ) -> RaggedCarveSpec:
        """Build a Cale-style non-uniform bell/arch profile (wide middle layers, narrow outer layers).

        Rescales the smooth raised-cosine bell `[outer_keep .. middle_keep]` so the mean keep ratio
        across non-skipped layers matches `target_avg_keep`.
        """
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}")
        skip_set = {int(i) for i in (skip_layers or []) if 0 <= int(i) < num_layers}

        raw: list[float] = []
        for idx in range(num_layers):
            if num_layers == 1:
                t = 0.5
            else:
                t = idx / float(num_layers - 1)
            # Smooth raised-sine bell peaking at layer center (t = 0.5)
            bell = math.sin(math.pi * t) ** 1.35
            raw.append(outer_keep + (middle_keep - outer_keep) * bell)

        active_indices = [i for i in range(num_layers) if i not in skip_set]
        if active_indices and target_avg_keep > 0.0:
            cur_mean = sum(raw[i] for i in active_indices) / len(active_indices)
            if cur_mean > 0.0:
                scale = float(target_avg_keep) / cur_mean
                raw = [min(1.0, max(0.05, r * scale)) for r in raw]

        return cls(
            layer_keep_ratios=raw,
            skip_layers=sorted(skip_set),
            ridge_lambda=ridge_lambda,
            repair_down_proj=repair_down_proj,
            align_to=align_to,
            min_intermediate=min_intermediate,
            preserve_quantization=preserve_quantization,
            quantize_bits=quantize_bits,
            quantize_group_size=quantize_group_size,
            quantize_attention=quantize_attention,
        )

    @classmethod
    def uniform(
        cls,
        num_layers: int,
        keep_ratio: float = 0.35,
        *,
        skip_layers: Sequence[int] | None = None,
        **kwargs: Any,
    ) -> RaggedCarveSpec:
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}")
        r = min(1.0, max(0.0, float(keep_ratio)))
        skip_sorted = sorted({int(i) for i in (skip_layers or []) if 0 <= int(i) < num_layers})
        return cls(layer_keep_ratios=[r] * num_layers, skip_layers=skip_sorted, **kwargs)


@dataclass
class LayerCarveMetrics:
    """Per-layer diagnostics emitted by `carve_ragged_draft_model`."""

    layer_idx: int
    skipped: bool
    orig_intermediate: int
    carved_intermediate: int
    keep_ratio_actual: float
    mlp_params_orig: int
    mlp_params_carved: int
    used_calib: bool = False
    used_cholesky_repair: bool = False
    rel_error_before: float | None = None
    rel_error_after: float | None = None
    quantized_bits: int | None = None


@dataclass
class CarveReport:
    """Aggregate parameter, memory, and reconstruction report for a carved ragged child model."""

    num_layers_orig: int
    num_layers_kept: int
    skipped_layers: list[int]
    layer_widths: dict[int, int]
    total_params_orig: int
    total_params_carved: int
    non_embed_params_orig: int
    non_embed_params_carved: int
    mlp_params_orig: int
    mlp_params_carved: int
    extra_allocated_bytes: int
    carve_time_ms: float
    per_layer: list[LayerCarveMetrics] = field(default_factory=list)

    @property
    def param_reduction_ratio(self) -> float:
        if self.total_params_orig <= 0:
            return 0.0
        return 1.0 - (self.total_params_carved / self.total_params_orig)

    @property
    def non_embed_reduction_ratio(self) -> float:
        if self.non_embed_params_orig <= 0:
            return 0.0
        return 1.0 - (self.non_embed_params_carved / self.non_embed_params_orig)

    @property
    def mlp_reduction_ratio(self) -> float:
        if self.mlp_params_orig <= 0:
            return 0.0
        return 1.0 - (self.mlp_params_carved / self.mlp_params_orig)

    def summary_dict(self) -> dict[str, Any]:
        return {
            "num_layers_orig": self.num_layers_orig,
            "num_layers_kept": self.num_layers_kept,
            "skipped_layers": list(self.skipped_layers),
            "min_width": min(self.layer_widths.values()) if self.layer_widths else 0,
            "max_width": max(self.layer_widths.values()) if self.layer_widths else 0,
            "total_params_orig": self.total_params_orig,
            "total_params_carved": self.total_params_carved,
            "total_param_reduction_pct": round(self.param_reduction_ratio * 100.0, 2),
            "non_embed_params_orig": self.non_embed_params_orig,
            "non_embed_params_carved": self.non_embed_params_carved,
            "non_embed_reduction_pct": round(self.non_embed_reduction_ratio * 100.0, 2),
            "mlp_params_orig": self.mlp_params_orig,
            "mlp_params_carved": self.mlp_params_carved,
            "mlp_reduction_pct": round(self.mlp_reduction_ratio * 100.0, 2),
            "extra_allocated_mb": round(self.extra_allocated_bytes / (1024**2), 2),
            "carve_time_ms": round(self.carve_time_ms, 2),
        }


@dataclass
class CalibrationData:
    """Zero-backprop calibration activations and per-layer Block Influence sensitivity scores."""

    mlp_inputs: dict[int, mx.array]  # layer_idx -> [N, d_model] float32 post-attn-norm activations
    layer_block_influence: list[float]  # 1 - E[cos(h_in, h_out)] per layer (lower = more skippable)
    num_tokens: int


# ---------------------------------------------------------------------------
# Linear / QuantizedLinear Inspection & Construction Helpers
# ---------------------------------------------------------------------------


def _extract_linear_weight_fp32(
    proj: nn.Module,
) -> tuple[mx.array, mx.Dtype, tuple[int, int, str] | None, mx.array | None]:
    """Return `(weight_fp32 [out, in], orig_dtype, quant_info, bias)` without mutating `proj`."""
    bias = getattr(proj, "bias", None)
    if isinstance(proj, (nn.QuantizedLinear, nn.QuantizedEmbedding)):
        bits = int(proj.bits)
        group_size = int(proj.group_size)
        mode = str(getattr(proj, "mode", "affine"))
        scales = proj.scales
        biases = getattr(proj, "biases", None)
        orig_dtype = scales.dtype
        w = mx.dequantize(
            proj.weight,
            scales,
            biases,
            group_size=group_size,
            bits=bits,
            mode=mode,
        ).astype(mx.float32)
        return w, orig_dtype, (bits, group_size, mode), bias

    w_raw = proj.weight
    orig_dtype = w_raw.dtype
    return w_raw.astype(mx.float32), orig_dtype, None, bias


def _build_linear_from_weight(
    weight_fp32: mx.array,
    orig_dtype: mx.Dtype,
    *,
    quant_info: tuple[int, int, str] | None = None,
    bias: mx.array | None = None,
) -> nn.Linear | nn.QuantizedLinear:
    """Build a fresh `nn.Linear` or `nn.QuantizedLinear` from a float32 weight matrix `[out, in]`."""
    out_dim, in_dim = int(weight_fp32.shape[0]), int(weight_fp32.shape[1])
    lin = nn.Linear(in_dim, out_dim, bias=(bias is not None))
    lin.weight = weight_fp32.astype(orig_dtype)
    if bias is not None:
        lin.bias = bias.astype(orig_dtype)
    if quant_info is not None:
        bits, group_size, mode = quant_info
        if in_dim % group_size == 0:
            return nn.QuantizedLinear.from_linear(lin, group_size=group_size, bits=bits, mode=mode)
    return lin


def _linear_logical_params(proj: nn.Module) -> int:
    """Logical scalar parameter count `[out_features * in_features (+ bias)]` for Linear or QuantizedLinear."""
    if isinstance(proj, (nn.QuantizedLinear, nn.QuantizedEmbedding)):
        out_dim = int(proj.weight.shape[0])
        in_dim = int(proj.scales.shape[1]) * int(proj.group_size)
        n = out_dim * in_dim
        bias = getattr(proj, "bias", None)
        return n + (int(bias.size) if bias is not None else 0)
    w = getattr(proj, "weight", None)
    n = int(w.size) if w is not None else 0
    bias = getattr(proj, "bias", None)
    return n + (int(bias.size) if bias is not None else 0)


def _linear_nbytes(proj: nn.Module) -> int:
    total = 0
    for attr in ("weight", "scales", "biases", "bias"):
        arr = getattr(proj, attr, None)
        if isinstance(arr, mx.array):
            total += int(arr.nbytes)
    return total


def _align_intermediate_width(
    d_ff: int,
    keep_ratio: float,
    *,
    align_to: int,
    min_intermediate: int,
) -> int:
    """Compute aligned kept intermediate dimension `k in [0, d_ff]` respecting quantization `group_size`."""
    if keep_ratio <= 0.0:
        return 0
    if keep_ratio >= 1.0:
        return d_ff
    step = max(1, int(align_to))
    raw_k = int(round(d_ff * keep_ratio))
    floor_k = min(d_ff, max(step, int(min_intermediate)))
    raw_k = max(floor_k, min(d_ff, raw_k))
    # Round to nearest multiple of `step` within [step, d_ff]
    aligned = int(round(raw_k / step)) * step
    aligned = max(step, min(d_ff, aligned))
    if aligned > d_ff:
        aligned = (d_ff // step) * step
    return max(1, aligned)


def _extract_mlp_projections(layer: nn.Module) -> tuple[nn.Module, nn.Module, nn.Module, bool]:
    """Return `(gate_proj, up_proj, down_proj, is_nested_mlp)` for standard or inline decoder blocks."""
    mlp = getattr(layer, "mlp", None)
    if mlp is not None and hasattr(mlp, "gate_proj") and hasattr(mlp, "up_proj") and hasattr(mlp, "down_proj"):
        return mlp.gate_proj, mlp.up_proj, mlp.down_proj, True
    if hasattr(layer, "gate_proj") and hasattr(layer, "up_proj") and hasattr(layer, "down_proj"):
        return layer.gate_proj, layer.up_proj, layer.down_proj, False
    raise TypeError(
        f"Unsupported decoder layer {type(layer).__name__}: expected SwiGLU gate_proj/up_proj/down_proj"
    )


def _get_post_attn_norm(layer: nn.Module) -> nn.Module | None:
    for name in ("post_attention_layernorm", "norm2", "ffn_norm", "pre_feedforward_layernorm"):
        mod = getattr(layer, name, None)
        if mod is not None:
            return mod
    return None


def _get_input_norm(layer: nn.Module) -> nn.Module | None:
    for name in ("input_layernorm", "norm1", "attention_norm"):
        mod = getattr(layer, name, None)
        if mod is not None:
            return mod
    return None


def _create_mask(h: mx.array, cache_layer: Any) -> Any:
    if _mlx_create_attention_mask is not None:
        try:
            return _mlx_create_attention_mask(h, cache_layer)
        except Exception:
            pass
    seq_len = int(h.shape[1])
    if seq_len <= 1:
        return None
    if cache_layer is not None and hasattr(cache_layer, "make_mask"):
        return cache_layer.make_mask(N=seq_len)
    return "causal"


# ---------------------------------------------------------------------------
# Zero-Backprop Calibration & Block-Influence Layer Selection
# ---------------------------------------------------------------------------


def collect_calibration_data(
    target_model: nn.Module,
    calib_token_batches: Sequence[Sequence[int]],
    *,
    max_tokens_per_layer: int = 512,
) -> CalibrationData:
    """Run 1 forward pass per prompt batch on `target_model` (zero gradients!) to collect:

    1. Per-layer post-attention-norm hidden states (`[N, d_model]`) for SwiGLU activation-energy
       channel ranking and closed-form Cholesky `down_proj` repair.
    2. Per-layer Block Influence sensitivity `BI[l] = 1 - E[cos(h_in, h_out)]` for selecting
       low-sensitivity `skip_layers`.
    """
    inner = getattr(target_model, "model", None)
    if inner is None or not hasattr(inner, "layers") or not hasattr(inner, "embed_tokens"):
        raise ValueError(f"Model {type(target_model).__name__} lacks standard `.model.layers` backbone")

    layers = inner.layers
    num_layers = len(layers)
    collected_x: list[list[mx.array]] = [[] for _ in range(num_layers)]
    cos_sums = [0.0] * num_layers
    cos_counts = [0] * num_layers
    total_tokens = 0

    for batch in calib_token_batches:
        toks = [int(t) for t in batch]
        if not toks:
            continue
        if total_tokens >= max_tokens_per_layer:
            break
        remaining = max_tokens_per_layer - total_tokens
        if len(toks) > remaining:
            toks = toks[:remaining]

        x_ids = mx.array([toks], dtype=mx.int32)
        h = inner.embed_tokens(x_ids)
        mask = _create_mask(h, None)

        for l_idx, layer in enumerate(layers):
            h_in = h
            # Extract exact MLP input (post-attention residual -> post_attention_layernorm)
            if hasattr(layer, "self_attn") and hasattr(layer, "mlp"):
                in_norm = _get_input_norm(layer)
                h_norm = in_norm(h_in) if in_norm is not None else h_in
                attn_out = layer.self_attn(h_norm, mask, None)
                h_mid = h_in + attn_out
                post_norm = _get_post_attn_norm(layer)
                mlp_in = post_norm(h_mid) if post_norm is not None else h_mid
                h_out = h_mid + layer.mlp(mlp_in)
            else:
                # Inline block (e.g. TinyCausalLM): run layer and approximate MLP input via norm2
                h_out = layer(h_in, mask, None)
                post_norm = _get_post_attn_norm(layer)
                mlp_in = post_norm(h_in) if post_norm is not None else h_in

            # Compute Block Influence cosine similarity between h_in and h_out
            in_f = h_in[0].astype(mx.float32)
            out_f = h_out[0].astype(mx.float32)
            dot = mx.sum(in_f * out_f, axis=-1)
            denom = mx.maximum(
                mx.sqrt(mx.sum(in_f * in_f, axis=-1)) * mx.sqrt(mx.sum(out_f * out_f, axis=-1)),
                1e-8,
            )
            mean_cos = mx.mean(dot / denom)
            mlp_in_2d = mlp_in[0].astype(mx.float32)
            mx.eval(mean_cos, mlp_in_2d, h_out)

            cos_sums[l_idx] += float(mean_cos.item()) * len(toks)
            cos_counts[l_idx] += len(toks)
            collected_x[l_idx].append(mlp_in_2d)
            h = h_out

        total_tokens += len(toks)

    mlp_inputs: dict[int, mx.array] = {}
    bi_scores: list[float] = []
    for l_idx in range(num_layers):
        if collected_x[l_idx]:
            cat = mx.concatenate(collected_x[l_idx], axis=0)[:max_tokens_per_layer]
            mx.eval(cat)
            mlp_inputs[l_idx] = cat
        avg_cos = cos_sums[l_idx] / max(1, cos_counts[l_idx])
        bi_scores.append(max(0.0, 1.0 - avg_cos))

    return CalibrationData(
        mlp_inputs=mlp_inputs,
        layer_block_influence=bi_scores,
        num_tokens=total_tokens,
    )


def select_low_sensitivity_layers(
    block_influence: Sequence[float],
    num_skip: int,
    *,
    protect_first: int = 1,
    protect_last: int = 1,
    min_spacing: int = 2,
) -> list[int]:
    """Select `num_skip` lowest-Block-Influence layers while protecting outer anchor layers.

    Enforces `min_spacing` (default 2 = non-adjacent) between skipped layers so multiple
    consecutive residual blocks are never removed in a row (preventing cumulative drift).
    """
    n = len(block_influence)
    if num_skip <= 0 or n <= protect_first + protect_last:
        return []
    eligible = list(range(protect_first, n - protect_last))
    eligible.sort(key=lambda i: (float(block_influence[i]), i))

    spacing = max(1, int(min_spacing))
    chosen: list[int] = []
    for idx in eligible:
        if len(chosen) >= int(num_skip):
            break
        if all(abs(idx - c) >= spacing for c in chosen):
            chosen.append(idx)

    # If spacing prevented reaching num_skip, fill remaining from lowest BI eligible layers
    if len(chosen) < int(num_skip):
        for idx in eligible:
            if len(chosen) >= int(num_skip):
                break
            if idx not in chosen:
                chosen.append(idx)
    return sorted(chosen)


# ---------------------------------------------------------------------------
# Closed-Form Activation-Energy Selection & Cholesky Ridge Repair
# ---------------------------------------------------------------------------


def _cholesky_solve_spd(gram: mx.array, rhs: mx.array) -> mx.array:
    """Solve `gram @ X = rhs` for symmetric positive definite `gram` via Cholesky on CPU stream."""
    n = int(gram.shape[0])
    eye = mx.eye(n, dtype=mx.float32)
    jitter = 0.0
    for _ in range(5):
        mat = gram if jitter == 0.0 else (gram + jitter * eye)
        try:
            chol = mx.linalg.cholesky(mat, stream=mx.cpu)
            y = mx.linalg.solve_triangular(chol, rhs, upper=False, stream=mx.cpu)
            x = mx.linalg.solve_triangular(chol.T, y, upper=True, stream=mx.cpu)
            mx.eval(x)
            if not bool(mx.any(mx.isnan(x)).item()) and not bool(mx.any(mx.isinf(x)).item()):
                return x
        except Exception:
            pass
        jitter = 1e-4 if jitter == 0.0 else jitter * 10.0
    return mx.zeros_like(rhs)


def _carve_swiglu_weights(
    w_gate: mx.array,
    w_up: mx.array,
    w_down: mx.array,
    keep_k: int,
    *,
    calib_x: mx.array | None = None,
    gate_bias: mx.array | None = None,
    up_bias: mx.array | None = None,
    repair_down_proj: bool = True,
    ridge_lambda: float = 0.05,
) -> tuple[mx.array, mx.array, mx.array, mx.array, bool, float | None, float | None]:
    """Prune SwiGLU `(W_gate, W_up, W_down)` from `d_ff` to `keep_k` with optional Cholesky repair.

    Returns `(w_gate_c, w_up_c, w_down_c, keep_idx, did_repair, rel_err_before, rel_err_after)`.
    """
    d_ff = int(w_gate.shape[0])
    if keep_k >= d_ff:
        all_idx = mx.arange(d_ff, dtype=mx.int32)
        return (
            w_gate,
            w_up,
            w_down,
            all_idx,
            False,
            0.0 if calib_x is not None else None,
            0.0 if calib_x is not None else None,
        )

    if calib_x is not None and int(calib_x.shape[0]) > 0:
        x_f = calib_x.astype(mx.float32)
        if x_f.ndim == 3:
            x_f = x_f.reshape(-1, x_f.shape[-1])
        # Intermediate SwiGLU activations Z: [N, d_ff]
        g_act = x_f @ w_gate.T
        u_act = x_f @ w_up.T
        if gate_bias is not None:
            g_act = g_act + gate_bias.astype(mx.float32)
        if up_bias is not None:
            u_act = u_act + up_bias.astype(mx.float32)
        z = nn.silu(g_act) * u_act
        # Exact single-channel output energy E_j = ||z[:, j]||_2^2 * ||W_down[:, j]||_2^2
        z_energy = mx.sum(z * z, axis=0)
        down_col_energy = mx.sum(w_down * w_down, axis=0)
        scores = z_energy * down_col_energy
    else:
        z = None
        gate_norm = mx.sqrt(mx.sum(w_gate * w_gate, axis=1) + 1e-12)
        up_norm = mx.sqrt(mx.sum(w_up * w_up, axis=1) + 1e-12)
        down_norm = mx.sqrt(mx.sum(w_down * w_down, axis=0) + 1e-12)
        scores = down_norm * mx.sqrt(gate_norm * up_norm)

    # Select top-k channels sorted ascending for coalesced memory access
    order = mx.argsort(scores)
    keep_idx = mx.sort(order[d_ff - keep_k :])
    mx.eval(keep_idx)

    w_gate_c = w_gate[keep_idx, :]
    w_up_c = w_up[keep_idx, :]
    w_down_s = w_down[:, keep_idx]

    if z is None:
        mx.eval(w_gate_c, w_up_c, w_down_s)
        return w_gate_c, w_up_c, w_down_s, keep_idx, False, None, None

    # Measure calibration reconstruction error before repair
    y_full = z @ w_down.T  # [N, d_model]
    z_s = z[:, keep_idx]  # [N, k]
    y_sliced = z_s @ w_down_s.T
    delta_y = y_full - y_sliced  # residual dropped by pruning

    y_norm = mx.sqrt(mx.sum(y_full * y_full)) + 1e-8
    err_before = mx.sqrt(mx.sum(delta_y * delta_y)) / y_norm
    mx.eval(err_before)
    rel_before = float(err_before.item())

    if not repair_down_proj:
        mx.eval(w_gate_c, w_up_c, w_down_s)
        return w_gate_c, w_up_c, w_down_s, keep_idx, False, rel_before, rel_before

    # Closed-form Cholesky ridge repair of `down_proj` regularized toward `w_down_s`:
    #   min_{dW} (1/N) || Z_S dW^T - delta_Y ||_F^2 + lam_eff || dW ||_F^2
    # Exact Woodbury dual when N <= k; primal when k < N.
    n_tok = int(z_s.shape[0])
    diag_scale = float(mx.mean(mx.sum(z_s * z_s, axis=0) / max(1, n_tok)).item())
    lam_eff = max(float(ridge_lambda) * max(diag_scale, 1e-6), 1e-6)

    if n_tok <= keep_k:
        # Dual solve: (Z_S Z_S^T + N * lam_eff * I_N) U = delta_Y  =>  dW^T = Z_S^T U
        gram = (z_s @ z_s.T) + (float(n_tok) * lam_eff) * mx.eye(n_tok, dtype=mx.float32)
        u = _cholesky_solve_spd(gram, delta_y)  # [N, d_model]
        dw_t = z_s.T @ u  # [k, d_model]
    else:
        # Primal solve: ((1/N) Z_S^T Z_S + lam_eff * I_k) dW^T = (1/N) Z_S^T delta_Y
        inv_n = 1.0 / float(n_tok)
        gram = (inv_n * (z_s.T @ z_s)) + lam_eff * mx.eye(keep_k, dtype=mx.float32)
        rhs = inv_n * (z_s.T @ delta_y)
        dw_t = _cholesky_solve_spd(gram, rhs)  # [k, d_model]

    w_down_repaired = w_down_s + dw_t.T
    y_after = z_s @ w_down_repaired.T
    err_after = mx.sqrt(mx.sum((y_full - y_after) ** 2)) / y_norm
    mx.eval(w_gate_c, w_up_c, w_down_repaired, err_after)
    rel_after = float(err_after.item())

    # Safety guard: never accept a repair that degrades calibration error
    if rel_after > rel_before + 1e-5 or math.isnan(rel_after):
        return w_gate_c, w_up_c, w_down_s, keep_idx, False, rel_before, rel_before

    return w_gate_c, w_up_c, w_down_repaired, keep_idx, True, rel_before, rel_after


# ---------------------------------------------------------------------------
# Carved Ragged Child Architecture (Non-Mutating Wrapper around Parent)
# ---------------------------------------------------------------------------


class RaggedSwiGLUMLP(nn.Module):
    """Per-layer carved SwiGLU MLP with custom intermediate width `d_ff[l]`."""

    def __init__(
        self,
        gate_proj: nn.Linear | nn.QuantizedLinear,
        up_proj: nn.Linear | nn.QuantizedLinear,
        down_proj: nn.Linear | nn.QuantizedLinear,
        intermediate_size: int,
    ) -> None:
        super().__init__()
        self.gate_proj = gate_proj
        self.up_proj = up_proj
        self.down_proj = down_proj
        self.intermediate_size = int(intermediate_size)

    def __call__(self, x: mx.array) -> mx.array:
        g = self.gate_proj(x)
        u = self.up_proj(x)
        if _mlx_swiglu is not None:
            return self.down_proj(_mlx_swiglu(g, u))
        return self.down_proj(nn.silu(g) * u)


class _QuantizedAttentionClone(nn.Module):
    """Non-mutating quantized copy of a standard `mlx_lm` attention module for low-bandwidth drafting."""

    def __init__(self, src_attn: nn.Module, bits: int, group_size: int) -> None:
        super().__init__()
        self._src = src_attn
        self.n_heads = src_attn.n_heads
        self.n_kv_heads = src_attn.n_kv_heads
        self.scale = src_attn.scale
        self.rope = src_attn.rope
        self.q_norm = getattr(src_attn, "q_norm", None)
        self.k_norm = getattr(src_attn, "k_norm", None)
        self.q_proj = self._quant_copy(src_attn.q_proj, bits, group_size)
        self.k_proj = self._quant_copy(src_attn.k_proj, bits, group_size)
        self.v_proj = self._quant_copy(src_attn.v_proj, bits, group_size)
        self.o_proj = self._quant_copy(src_attn.o_proj, bits, group_size)

    @staticmethod
    def _quant_copy(proj: nn.Module, bits: int, group_size: int) -> nn.Module:
        w_f, orig_dtype, _, bias = _extract_linear_weight_fp32(proj)
        return _build_linear_from_weight(
            w_f, orig_dtype, quant_info=(bits, group_size, "affine"), bias=bias
        )

    def __call__(self, x: mx.array, mask: Any = None, cache: Any = None) -> mx.array:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = q.reshape(bsz, seq_len, self.n_heads, -1)
        k = k.reshape(bsz, seq_len, self.n_kv_heads, -1)
        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)
        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.reshape(bsz, seq_len, self.n_kv_heads, -1).transpose(0, 2, 1, 3)

        if cache is not None:
            q = self.rope(q, offset=cache.offset)
            k = self.rope(k, offset=cache.offset)
            k, v = cache.update_and_fetch(k, v)
        else:
            q = self.rope(q)
            k = self.rope(k)

        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(bsz, seq_len, -1)
        return self.o_proj(out)


class CarvedTransformerBlock(nn.Module):
    """Non-mutating decoder block pairing parent attention with a carved `RaggedSwiGLUMLP`."""

    def __init__(
        self,
        src_layer: nn.Module,
        carved_mlp: RaggedSwiGLUMLP | None,
        *,
        is_nested_mlp: bool = True,
        quantized_attn: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self._is_nested_mlp = bool(is_nested_mlp)
        self.mlp = carved_mlp

        if is_nested_mlp:
            self.self_attn = quantized_attn if quantized_attn is not None else src_layer.self_attn
            self.input_layernorm = _get_input_norm(src_layer)
            self.post_attention_layernorm = _get_post_attn_norm(src_layer)
        else:
            # Inline decoder block (e.g. TinyCausalLM._TinyBlock)
            self.n_heads = src_layer.n_heads
            self.n_kv_heads = src_layer.n_kv_heads
            self.head_dim = src_layer.head_dim
            self.scale = src_layer.scale
            self.norm1 = src_layer.norm1
            self.q_proj = src_layer.q_proj
            self.k_proj = src_layer.k_proj
            self.v_proj = src_layer.v_proj
            self.o_proj = src_layer.o_proj
            self.rope = src_layer.rope
            self.norm2 = src_layer.norm2

    def __call__(self, x: mx.array, mask: Any = None, cache: Any = None) -> mx.array:
        if self._is_nested_mlp:
            h_in = self.input_layernorm(x) if self.input_layernorm is not None else x
            h = x + self.self_attn(h_in, mask, cache)
            if self.mlp is not None:
                h_mlp = (
                    self.post_attention_layernorm(h)
                    if self.post_attention_layernorm is not None
                    else h
                )
                h = h + self.mlp(h_mlp)
            return h

        # Inline attention + carved MLP
        bsz, seq_len, d = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).reshape(bsz, seq_len, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(h).reshape(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(h).reshape(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        offset = int(cache.offset) if cache is not None else 0
        q = self.rope(q, offset=offset)
        k = self.rope(k, offset=offset)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)

        eff_mask = mask
        if seq_len > 1 and offset > 0:
            tot = offset + seq_len
            r = mx.arange(seq_len)[:, None] + offset
            c = mx.arange(tot)[None, :]
            eff_mask = mx.where(c <= r, mx.array(0.0, dtype=q.dtype), mx.array(-mx.inf, dtype=q.dtype))
        elif seq_len > 1 and eff_mask is None:
            eff_mask = "causal"

        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=eff_mask)
        attn = attn.transpose(0, 2, 1, 3).reshape(bsz, seq_len, d)
        x = x + self.o_proj(attn)
        if self.mlp is not None:
            x = x + self.mlp(self.norm2(x))
        return x


class _CarvedBackbone(nn.Module):
    def __init__(self, embed_tokens: nn.Module, layers: list[CarvedTransformerBlock], norm: nn.Module | None) -> None:
        super().__init__()
        self.embed_tokens = embed_tokens
        self.layers = layers
        self.norm = norm

    def __call__(self, inputs: mx.array, cache: Any = None) -> mx.array:
        h = self.embed_tokens(inputs)
        layer_caches = cache if isinstance(cache, (list, tuple)) else [cache] * len(self.layers)
        mask = _create_mask(h, layer_caches[0] if layer_caches else None)
        for layer, c in zip(self.layers, layer_caches):
            h = layer(h, mask, c)
        if self.norm is not None:
            h = self.norm(h)
        return h


class CarvedRaggedModel(nn.Module):
    """Lightweight ragged-width child LM carved in memory from a parent MLX causal LM."""

    def __init__(
        self,
        *,
        parent_model: nn.Module,
        carved_layers: list[CarvedTransformerBlock],
        carve_report: CarveReport,
        lm_head_override: nn.Module | None = None,
    ) -> None:
        super().__init__()
        inner = parent_model.model
        self.args = getattr(parent_model, "args", None)
        self.model = _CarvedBackbone(
            embed_tokens=inner.embed_tokens,
            layers=carved_layers,
            norm=getattr(inner, "norm", None),
        )
        self._parent_tie = bool(
            self.args is not None and getattr(self.args, "tie_word_embeddings", False)
        )
        if lm_head_override is not None:
            self.lm_head = lm_head_override
            self._use_override_head = True
        else:
            self.lm_head = getattr(parent_model, "lm_head", None)
            self._use_override_head = False
        self.carve_report = carve_report

    @property
    def layers(self) -> list[CarvedTransformerBlock]:
        return self.model.layers

    def make_cache(self) -> list[RollbackKVCache]:
        return [RollbackKVCache() for _ in range(len(self.model.layers))]

    def __call__(self, inputs: mx.array, cache: Any = None) -> mx.array:
        hidden = self.model(inputs, cache=cache)
        if self._use_override_head and self.lm_head is not None:
            return self.lm_head(hidden)
        return apply_lm_head(self, hidden)


# ---------------------------------------------------------------------------
# Main Carving Entrypoint
# ---------------------------------------------------------------------------


def _normalize_keep_ratios(
    num_layers: int,
    layer_keep_ratios: RaggedCarveSpec | Sequence[float] | Mapping[int, float] | float | None,
) -> list[float]:
    if layer_keep_ratios is None:
        return RaggedCarveSpec.bell_profile(num_layers).layer_keep_ratios
    if isinstance(layer_keep_ratios, RaggedCarveSpec):
        ratios = list(layer_keep_ratios.layer_keep_ratios)
    elif isinstance(layer_keep_ratios, (int, float)):
        ratios = [float(layer_keep_ratios)] * num_layers
    elif isinstance(layer_keep_ratios, Mapping):
        ratios = [float(layer_keep_ratios.get(i, 1.0)) for i in range(num_layers)]
    else:
        ratios = [float(r) for r in layer_keep_ratios]

    if len(ratios) != num_layers:
        raise ValueError(
            f"layer_keep_ratios length ({len(ratios)}) must match num_layers ({num_layers})"
        )
    return [min(1.0, max(0.0, float(r))) for r in ratios]


def _normalize_calib_hidden(
    calib_hidden: CalibrationData | Mapping[int, mx.array] | Sequence[mx.array | None] | None,
) -> dict[int, mx.array]:
    if calib_hidden is None:
        return {}
    if isinstance(calib_hidden, CalibrationData):
        return dict(calib_hidden.mlp_inputs)
    if isinstance(calib_hidden, Mapping):
        return {int(k): v for k, v in calib_hidden.items() if v is not None}
    return {idx: arr for idx, arr in enumerate(calib_hidden) if arr is not None}


def _count_attention_and_norm_params(layer: nn.Module) -> int:
    total = 0
    attn = getattr(layer, "self_attn", None)
    if attn is not None:
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            proj = getattr(attn, name, None)
            if proj is not None:
                total += _linear_logical_params(proj)
        for name in ("q_norm", "k_norm"):
            nm = getattr(attn, name, None)
            w = getattr(nm, "weight", None)
            if isinstance(w, mx.array):
                total += int(w.size)
    else:
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            proj = getattr(layer, name, None)
            if proj is not None:
                total += _linear_logical_params(proj)
    for norm_name in ("input_layernorm", "post_attention_layernorm", "norm1", "norm2"):
        nm = getattr(layer, norm_name, None)
        w = getattr(nm, "weight", None)
        if isinstance(w, mx.array):
            total += int(w.size)
    return total


def carve_ragged_draft_model(
    target_model: nn.Module,
    layer_keep_ratios: RaggedCarveSpec | Sequence[float] | Mapping[int, float] | float | None = None,
    skip_layers: Sequence[int] | None = None,
    calib_hidden: CalibrationData | Mapping[int, mx.array] | Sequence[mx.array | None] | None = None,
    *,
    spec: RaggedCarveSpec | None = None,
) -> CarvedRaggedModel:
    """Carve a zero-training ragged-width child draft model in memory from any loaded MLX decoder.

    Does NOT mutate `target_model`. Supports both FP (`nn.Linear`) and quantized (`nn.QuantizedLinear`)
    MLP layers cleanly via activation-energy channel ranking + optional closed-form Cholesky ridge
    `down_proj` repair.
    """
    t0 = time.perf_counter()
    inner = getattr(target_model, "model", None)
    if inner is None or not hasattr(inner, "layers") or not hasattr(inner, "embed_tokens"):
        raise ValueError(
            f"Unsupported target_model {type(target_model).__name__}: expected `.model.layers` and `.model.embed_tokens`"
        )

    src_layers = inner.layers
    num_layers = len(src_layers)
    if num_layers == 0:
        raise ValueError("target_model has 0 decoder layers")

    # Resolve specification
    if spec is None and isinstance(layer_keep_ratios, RaggedCarveSpec):
        spec = layer_keep_ratios

    if spec is not None:
        ratios = _normalize_keep_ratios(num_layers, spec.layer_keep_ratios)
        skip_set = {int(i) for i in (skip_layers if skip_layers is not None else spec.skip_layers)}
        ridge_lambda = float(spec.ridge_lambda)
        repair_down = bool(spec.repair_down_proj)
        align_to = int(spec.align_to)
        min_inter = int(spec.min_intermediate)
        preserve_quant = bool(spec.preserve_quantization)
        quantize_bits = spec.quantize_bits
        quantize_gs = int(spec.quantize_group_size)
        quantize_attn = bool(spec.quantize_attention)
    else:
        ratios = _normalize_keep_ratios(num_layers, layer_keep_ratios)
        skip_set = {int(i) for i in (skip_layers or [])}
        ridge_lambda = 0.05
        repair_down = True
        align_to = 32
        min_inter = 64
        preserve_quant = True
        quantize_bits = None
        quantize_gs = 64
        quantize_attn = False

    skip_set = {i for i in skip_set if 0 <= i < num_layers}
    if len(skip_set) >= num_layers:
        raise ValueError(f"Cannot skip all {num_layers} layers of target_model")

    calib_map = _normalize_calib_hidden(calib_hidden)

    # Count embedding & LM head params
    embed_params = _linear_logical_params(inner.embed_tokens)
    args = getattr(target_model, "args", None)
    tied = bool(args is not None and getattr(args, "tie_word_embeddings", False))
    lm_head_mod = getattr(target_model, "lm_head", None)
    head_params = 0 if (tied or lm_head_mod is None) else _linear_logical_params(lm_head_mod)
    final_norm_params = (
        int(inner.norm.weight.size)
        if (getattr(inner, "norm", None) is not None and hasattr(inner.norm, "weight"))
        else 0
    )

    carved_layers: list[CarvedTransformerBlock] = []
    per_layer_metrics: list[LayerCarveMetrics] = []
    layer_widths: dict[int, int] = {}

    mlp_params_orig = 0
    mlp_params_carved = 0
    non_embed_orig = final_norm_params
    non_embed_carved = final_norm_params
    extra_bytes = 0

    for l_idx, layer in enumerate(src_layers):
        gate_p, up_p, down_p, is_nested_mlp = _extract_mlp_projections(layer)
        l_mlp_orig = (
            _linear_logical_params(gate_p)
            + _linear_logical_params(up_p)
            + _linear_logical_params(down_p)
        )
        l_attn_norm = _count_attention_and_norm_params(layer)
        mlp_params_orig += l_mlp_orig
        non_embed_orig += l_mlp_orig + l_attn_norm

        w_gate_probe_out = int(gate_p.weight.shape[0])

        if l_idx in skip_set:
            per_layer_metrics.append(
                LayerCarveMetrics(
                    layer_idx=l_idx,
                    skipped=True,
                    orig_intermediate=w_gate_probe_out,
                    carved_intermediate=0,
                    keep_ratio_actual=0.0,
                    mlp_params_orig=l_mlp_orig,
                    mlp_params_carved=0,
                )
            )
            continue

        # Extract float32 weights + quantization metadata cleanly without mutating parent
        w_gate_f, gate_dtype, gate_q, gate_bias = _extract_linear_weight_fp32(gate_p)
        w_up_f, up_dtype, up_q, up_bias = _extract_linear_weight_fp32(up_p)
        w_down_f, down_dtype, down_q, down_bias = _extract_linear_weight_fp32(down_p)

        d_ff = int(w_gate_f.shape[0])

        # Determine target quantization for carved MLP projections
        eff_q: tuple[int, int, str] | None = None
        if quantize_bits is not None:
            eff_q = (int(quantize_bits), quantize_gs, "affine")
        elif preserve_quant and (gate_q is not None or up_q is not None or down_q is not None):
            eff_q = down_q or gate_q or up_q

        # Align `d_ff[l]` to quantization group_size so `down_proj` is always cleanly quantizable
        eff_align = align_to if eff_q is not None else min(align_to, max(1, d_ff // 8))
        eff_min = min_inter if eff_q is not None else min(min_inter, max(eff_align, d_ff // 8))
        if eff_q is not None:
            gs = eff_q[1]
            eff_align = max(gs, ((eff_align + gs - 1) // gs) * gs)
            eff_min = max(gs, min_inter)

        keep_k = _align_intermediate_width(
            d_ff,
            ratios[l_idx],
            align_to=eff_align,
            min_intermediate=eff_min,
        )

        # Optional quantized attention copy (only when explicitly requested)
        q_attn_mod: nn.Module | None = None
        if quantize_attn and quantize_bits is not None and is_nested_mlp and hasattr(layer, "self_attn"):
            q_attn_mod = _QuantizedAttentionClone(layer.self_attn, int(quantize_bits), quantize_gs)
            for pname in ("q_proj", "k_proj", "v_proj", "o_proj"):
                extra_bytes += _linear_nbytes(getattr(q_attn_mod, pname))

        if keep_k <= 0:
            block = CarvedTransformerBlock(
                layer, None, is_nested_mlp=is_nested_mlp, quantized_attn=q_attn_mod
            )
            carved_layers.append(block)
            layer_widths[l_idx] = 0
            non_embed_carved += l_attn_norm
            per_layer_metrics.append(
                LayerCarveMetrics(
                    layer_idx=l_idx,
                    skipped=False,
                    orig_intermediate=d_ff,
                    carved_intermediate=0,
                    keep_ratio_actual=0.0,
                    mlp_params_orig=l_mlp_orig,
                    mlp_params_carved=0,
                    quantized_bits=eff_q[0] if eff_q is not None else None,
                )
            )
            continue

        calib_x = calib_map.get(l_idx)
        w_gate_c, w_up_c, w_down_c, keep_idx, did_repair, err_before, err_after = _carve_swiglu_weights(
            w_gate_f,
            w_up_f,
            w_down_f,
            keep_k,
            calib_x=calib_x,
            gate_bias=gate_bias,
            up_bias=up_bias,
            repair_down_proj=repair_down,
            ridge_lambda=ridge_lambda,
        )

        new_gate_bias = gate_bias[keep_idx] if gate_bias is not None else None
        new_up_bias = up_bias[keep_idx] if up_bias is not None else None

        gate_new = _build_linear_from_weight(w_gate_c, gate_dtype, quant_info=eff_q, bias=new_gate_bias)
        up_new = _build_linear_from_weight(w_up_c, up_dtype, quant_info=eff_q, bias=new_up_bias)
        down_new = _build_linear_from_weight(w_down_c, down_dtype, quant_info=eff_q, bias=down_bias)
        mx.eval(gate_new.parameters(), up_new.parameters(), down_new.parameters())

        carved_mlp = RaggedSwiGLUMLP(gate_new, up_new, down_new, intermediate_size=keep_k)
        block = CarvedTransformerBlock(
            layer, carved_mlp, is_nested_mlp=is_nested_mlp, quantized_attn=q_attn_mod
        )
        carved_layers.append(block)
        layer_widths[l_idx] = keep_k

        l_mlp_carved = (
            _linear_logical_params(gate_new)
            + _linear_logical_params(up_new)
            + _linear_logical_params(down_new)
        )
        mlp_params_carved += l_mlp_carved
        non_embed_carved += l_mlp_carved + l_attn_norm
        extra_bytes += _linear_nbytes(gate_new) + _linear_nbytes(up_new) + _linear_nbytes(down_new)

        per_layer_metrics.append(
            LayerCarveMetrics(
                layer_idx=l_idx,
                skipped=False,
                orig_intermediate=d_ff,
                carved_intermediate=keep_k,
                keep_ratio_actual=round(keep_k / max(1, d_ff), 4),
                mlp_params_orig=l_mlp_orig,
                mlp_params_carved=l_mlp_carved,
                used_calib=(calib_x is not None),
                used_cholesky_repair=did_repair,
                rel_error_before=err_before,
                rel_error_after=err_after,
                quantized_bits=eff_q[0] if eff_q is not None else None,
            )
        )

    # Optional quantized LM head copy when quantize_attention + quantize_bits requested
    lm_head_override: nn.Module | None = None
    if quantize_attn and quantize_bits is not None:
        if tied:
            emb_w, emb_dtype, _, _ = _extract_linear_weight_fp32(inner.embed_tokens)
            lm_head_override = _build_linear_from_weight(
                emb_w, emb_dtype, quant_info=(int(quantize_bits), quantize_gs, "affine")
            )
        elif lm_head_mod is not None:
            head_w, head_dtype, _, head_b = _extract_linear_weight_fp32(lm_head_mod)
            lm_head_override = _build_linear_from_weight(
                head_w, head_dtype, quant_info=(int(quantize_bits), quantize_gs, "affine"), bias=head_b
            )
        if lm_head_override is not None:
            mx.eval(lm_head_override.parameters())
            extra_bytes += _linear_nbytes(lm_head_override)

    total_params_orig = non_embed_orig + embed_params + head_params
    total_params_carved = non_embed_carved + embed_params + head_params

    report = CarveReport(
        num_layers_orig=num_layers,
        num_layers_kept=len(carved_layers),
        skipped_layers=sorted(skip_set),
        layer_widths=layer_widths,
        total_params_orig=total_params_orig,
        total_params_carved=total_params_carved,
        non_embed_params_orig=non_embed_orig,
        non_embed_params_carved=non_embed_carved,
        mlp_params_orig=mlp_params_orig,
        mlp_params_carved=mlp_params_carved,
        extra_allocated_bytes=extra_bytes,
        carve_time_ms=(time.perf_counter() - t0) * 1000.0,
        per_layer=per_layer_metrics,
    )

    return CarvedRaggedModel(
        parent_model=target_model,
        carved_layers=carved_layers,
        carve_report=report,
        lm_head_override=lm_head_override,
    )


# ---------------------------------------------------------------------------
# CarvedCoreDrafter (RollbackKVCache + SpeculativeOrchestrator Drop-In)
# ---------------------------------------------------------------------------


class CarvedCoreDrafter(SmallModelDrafter):
    """Wraps a carved ragged-width child model with `RollbackKVCache` + sync/rollback state.

    Subclasses `SmallModelDrafter` so `SpeculativeOrchestrator` automatically handles lifecycle
    (`reset()`, `propose(...)`, and `sync_after_verify(num_accepted)`) with 100% lossless exact
    target verification. Also performs automatic prefix-diff KV reuse if called standalone without
    explicit `sync_after_verify()`.
    """

    def __init__(
        self,
        carved_model: CarvedRaggedModel | nn.Module,
        *,
        cache_mode: str = "rollback",
        tier: str = "small_model",
    ) -> None:
        super().__init__(carved_model)
        self.cache_mode = str(cache_mode)
        self.tier = str(tier)
        self._last_draft_tokens: list[int] = []
        self._total_draft_calls: int = 0
        self._total_tokens_drafted: int = 0

    @classmethod
    def from_target(
        cls,
        target_model: nn.Module,
        layer_keep_ratios: RaggedCarveSpec | Sequence[float] | Mapping[int, float] | float | None = None,
        skip_layers: Sequence[int] | None = None,
        calib_hidden: CalibrationData | Mapping[int, mx.array] | Sequence[mx.array | None] | None = None,
        *,
        spec: RaggedCarveSpec | None = None,
        calib_token_batches: Sequence[Sequence[int]] | None = None,
        auto_skip_count: int = 0,
        cache_mode: str = "rollback",
        tier: str = "small_model",
    ) -> CarvedCoreDrafter:
        """One-line zero-training constructor: optionally calibrate, carve ragged child, wrap drafter."""
        eff_calib = calib_hidden
        if eff_calib is None and calib_token_batches:
            eff_calib = collect_calibration_data(target_model, calib_token_batches)

        eff_skip = skip_layers
        if eff_skip is None and auto_skip_count > 0 and isinstance(eff_calib, CalibrationData):
            eff_skip = select_low_sensitivity_layers(
                eff_calib.layer_block_influence, auto_skip_count
            )

        child = carve_ragged_draft_model(
            target_model,
            layer_keep_ratios=layer_keep_ratios,
            skip_layers=eff_skip,
            calib_hidden=eff_calib,
            spec=spec,
        )
        return cls(child, cache_mode=cache_mode, tier=tier)

    @property
    def carve_report(self) -> CarveReport | None:
        return getattr(self.draft_model, "carve_report", None)

    @property
    def cache(self) -> list[Any] | None:
        return self._cache

    @property
    def synced_len(self) -> int:
        return self._synced_len

    def reset(self) -> None:
        self._cache = make_rollback_cache(self.draft_model, mode=self.cache_mode)
        self._synced_len = 0
        self._last_draft_extra = 0
        self._last_draft_tokens = []

    def sync_after_verify(self, num_accepted: int) -> None:
        """Keep `min(num_accepted, last_draft_extra)` KV entries and O(1) rollback rejected tail."""
        if self._last_draft_extra <= 0:
            self._last_draft_tokens = []
            return
        keep = min(max(0, int(num_accepted)), self._last_draft_extra)
        to_trim = self._last_draft_extra - keep
        if to_trim > 0:
            trim_cache(self._cache, to_trim)
        self._synced_len += keep
        self._last_draft_extra = 0
        self._last_draft_tokens = []

    def _reconcile_unverified_tail(self, full_sequence: Sequence[int]) -> None:
        """If `sync_after_verify` wasn't called, reuse exact matching prefix of cached draft tokens."""
        if self._last_draft_extra <= 0:
            return
        cached_toks = self._last_draft_tokens
        seq_len = len(full_sequence)
        max_cmp = min(len(cached_toks), self._last_draft_extra, max(0, seq_len - self._synced_len))
        keep = 0
        while keep < max_cmp and int(full_sequence[self._synced_len + keep]) == cached_toks[keep]:
            keep += 1
        to_trim = self._last_draft_extra - keep
        if to_trim > 0:
            trim_cache(self._cache, to_trim)
        self._synced_len += keep
        self._last_draft_extra = 0
        self._last_draft_tokens = []

    def propose(
        self,
        full_sequence: Sequence[int],
        max_draft: int = 8,
        *,
        temp: float = 0.0,
        top_p: float = 1.0,
        eos_token_ids: set[int] | None = None,
        grammar_controller: Any = None,
    ) -> DraftProposal:
        """Sync RollbackKVCache with `full_sequence` and draft up to `max_draft` tokens."""
        t0 = time.perf_counter()
        if max_draft <= 0 or not full_sequence:
            return DraftProposal(tokens=[], draft_probs=None, tier=self.tier, draft_time_ms=0.0)

        if self._cache is None:
            self.reset()

        # Reconcile any un-synced draft KV tail from prior step
        self._reconcile_unverified_tail(full_sequence)

        seq_len = len(full_sequence)
        if self._synced_len > seq_len:
            trim_cache(self._cache, self._synced_len - seq_len)
            self._synced_len = seq_len

        to_feed = [int(t) for t in full_sequence[self._synced_len : seq_len]]
        if not to_feed:
            trim_cache(self._cache, 1)
            self._synced_len -= 1
            to_feed = [int(full_sequence[-1])]

        eos_set = eos_token_ids or set()
        g_sim = _grammar_clone(grammar_controller)

        logits = self.draft_model(mx.array([to_feed], dtype=mx.int32), cache=self._cache)
        self._synced_len = seq_len
        cur_logits = logits[0, -1, :]
        vocab_size = int(cur_logits.shape[-1])

        draft_tokens: list[int] = []
        fed_draft_tokens: list[int] = []
        prob_rows: list[mx.array] = []
        extra_fed = 0

        for step_i in range(int(max_draft)):
            mask = _grammar_token_mask(
                g_sim if g_sim is not None else (grammar_controller if step_i == 0 else None),
                vocab_size,
            )
            if temp <= 0.0:
                row = apply_logit_mask(cur_logits, mask) if mask is not None else cur_logits
                tok = int(mx.argmax(row).item())
            else:
                probs = logits_to_probs(cur_logits, temp=temp, top_p=top_p, mask=mask)
                tok = sample_from_probs(probs)
                prob_rows.append(probs)

            draft_tokens.append(tok)
            if g_sim is not None:
                _grammar_advance(g_sim, tok)
            if tok in eos_set or step_i + 1 >= int(max_draft):
                break

            next_logits = self.draft_model(mx.array([[tok]], dtype=mx.int32), cache=self._cache)
            cur_logits = next_logits[0, -1, :]
            fed_draft_tokens.append(tok)
            extra_fed += 1

        self._last_draft_extra = extra_fed
        self._last_draft_tokens = fed_draft_tokens
        self._total_draft_calls += 1
        self._total_tokens_drafted += len(draft_tokens)

        draft_probs: mx.array | None = None
        if temp > 0.0 and prob_rows:
            draft_probs = mx.stack(prob_rows, axis=0)
            mx.eval(draft_probs)

        return DraftProposal(
            tokens=draft_tokens,
            draft_probs=draft_probs,
            tier=self.tier,
            draft_time_ms=(time.perf_counter() - t0) * 1000.0,
        )


__all__ = [
    "CalibrationData",
    "CarveReport",
    "CarvedCoreDrafter",
    "CarvedRaggedModel",
    "CarvedTransformerBlock",
    "LayerCarveMetrics",
    "RaggedCarveSpec",
    "RaggedSwiGLUMLP",
    "carve_ragged_draft_model",
    "collect_calibration_data",
    "select_low_sensitivity_layers",
]
