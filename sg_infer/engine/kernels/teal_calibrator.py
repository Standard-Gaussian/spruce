"""Real End-to-End TEAL Activation Sparsity Calibration, Installation, and Pareto Benchmarking.

100% Apple Silicon MLX / Metal native — zero CUDA, zero PyTorch, zero vLLM.

Supports ANY 4-bit MLX decoder model (`Qwen3`, `FastMuseGlimmerModel`, `Llama`, etc.):
1. `calibrate_model_teal_thresholds(...)`:
   Hooks every matching linear projection (default: MLP `down_proj` consuming real SwiGLU
   intermediate activations `h = silu(gate) * up`), records per-block activation magnitudes
   (`rms` or `max`), and fits exact per-layer thresholds achieving `target_sparsity`.
2. `apply_teal_to_model(...)`:
   Replaces matching 4-bit `nn.QuantizedLinear` / `DualPathQuantLinear` modules in-place
   with `TEALSparseLinear` (a `ColumnBlockSparseQuantLinear` subclass) configured with the
   calibrated per-layer `threshold` and `force_sparse_kernel=True`.
3. `benchmark_teal_pareto(...)`:
   Measures REAL end-to-end model decode `tok/s` (synced Metal timings), real runtime block
   sparsity %, real Perplexity & delta, KL divergence vs dense, and Top-1 token agreement %
   across sparsity levels.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import mlx.core as mx
import numpy as np
from mlx import nn

from sg_infer.engine.kernels.sparse_qgemv import (
    ColumnBlockSparseQuantLinear,
    MetricKind,
    _block_metrics,
    repack_weights_column_blocks,
)
from sg_infer.engine.models.dual_path import DualPathQuantLinear
from sg_infer.engine.speculative.verifier import make_cache_for_model

_SUPPORTED_GROUP_SIZES = frozenset((32, 64, 128))
_DEFAULT_EXCLUDED_LEAVES = frozenset(("lm_head", "embed_tokens"))


# ---------------------------------------------------------------------------
# Dataclasses & Calibration Result Map
# ---------------------------------------------------------------------------


class TEALCalibrationMap(dict[str, float]):
    """`dict[layer_path, threshold]` with per-layer calibration telemetry attached."""

    def __init__(
        self,
        *args: Any,
        target_sparsity: float = 0.40,
        block_size: int = 64,
        metric: MetricKind = "rms",
        layer_sparsity: dict[str, float] | None = None,
        num_tokens: int = 0,
        target_projections: tuple[str, ...] = ("down_proj",),
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.target_sparsity = float(target_sparsity)
        self.block_size = int(block_size)
        self.metric: MetricKind = metric
        self.layer_sparsity: dict[str, float] = dict(layer_sparsity or {})
        self.num_tokens = int(num_tokens)
        self.target_projections = tuple(target_projections)

    @property
    def mean_sparsity(self) -> float:
        if not self.layer_sparsity:
            return 0.0
        vals = list(self.layer_sparsity.values())
        return float(sum(vals) / len(vals))

    def summary(self) -> dict[str, Any]:
        vals = list(self.layer_sparsity.values())
        return {
            "target_sparsity": round(self.target_sparsity, 4),
            "mean_calibrated_sparsity": round(self.mean_sparsity, 4),
            "min_layer_sparsity": round(min(vals), 4) if vals else 0.0,
            "max_layer_sparsity": round(max(vals), 4) if vals else 0.0,
            "num_layers": len(self),
            "num_tokens": self.num_tokens,
            "block_size": self.block_size,
            "metric": self.metric,
            "target_projections": list(self.target_projections),
        }


@dataclass
class TEALReport:
    """Summary of in-place TEAL `ColumnBlockSparseQuantLinear` installation."""

    replaced_layers: list[str]
    skipped_layers: list[str]
    keep_dense: bool
    force_sparse_kernel: bool
    metric: MetricKind
    thresholds: dict[str, float]
    repacked_bytes: int = 0

    @property
    def num_replaced(self) -> int:
        return len(self.replaced_layers)

    @property
    def mean_threshold(self) -> float:
        if not self.replaced_layers:
            return 0.0
        vals = [self.thresholds[p] for p in self.replaced_layers if p in self.thresholds]
        return float(sum(vals) / len(vals)) if vals else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_replaced": self.num_replaced,
            "num_skipped": len(self.skipped_layers),
            "keep_dense": self.keep_dense,
            "force_sparse_kernel": self.force_sparse_kernel,
            "metric": self.metric,
            "mean_threshold": round(self.mean_threshold, 6),
            "repacked_mb": round(self.repacked_bytes / (1024**2), 3),
            "replaced_layers": list(self.replaced_layers),
            "skipped_layers": list(self.skipped_layers),
        }


@dataclass
class TEALParetoPoint:
    """End-to-end decode throughput vs quality Pareto point for a TEAL sparsity level."""

    target_sparsity: float
    measured_sparsity: float
    decode_tok_s: float
    decode_speedup_vs_dense: float
    decode_ms_per_tok: float
    ppl: float
    dense_ppl: float
    ppl_delta: float
    ppl_delta_pct: float
    kl_divergence: float
    top1_agreement_pct: float
    num_replaced_layers: int
    generated_tokens: int
    eval_tokens: int
    layer_sparsity: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_sparsity": round(self.target_sparsity, 4),
            "measured_sparsity": round(self.measured_sparsity, 4),
            "decode_tok_s": round(self.decode_tok_s, 2),
            "decode_speedup_vs_dense": round(self.decode_speedup_vs_dense, 4),
            "decode_ms_per_tok": round(self.decode_ms_per_tok, 3),
            "ppl": round(self.ppl, 4),
            "dense_ppl": round(self.dense_ppl, 4),
            "ppl_delta": round(self.ppl_delta, 4),
            "ppl_delta_pct": round(self.ppl_delta_pct, 4),
            "kl_divergence": round(self.kl_divergence, 6),
            "top1_agreement_pct": round(self.top1_agreement_pct, 3),
            "num_replaced_layers": self.num_replaced_layers,
            "generated_tokens": self.generated_tokens,
            "eval_tokens": self.eval_tokens,
        }


# ---------------------------------------------------------------------------
# ColumnBlockSparseQuantLinear Subclass with Persistent force_sparse_kernel & Tracking
# ---------------------------------------------------------------------------


class TEALSparseLinear(ColumnBlockSparseQuantLinear):
    """`ColumnBlockSparseQuantLinear` storing persistent `force_sparse_kernel` and optional stats.

    Ensures plain `self.down_proj(x)` calls inside any decoder forward pass automatically
    honor `force_sparse_kernel=True` during single-token decode (`M == 1`), while adding
    zero overhead when `track_sparsity=False`.
    """

    def __init__(
        self,
        weight: mx.array,
        scales: mx.array,
        biases: mx.array | None = None,
        *,
        bias: mx.array | None = None,
        group_size: int = 64,
        bits: int = 4,
        mode: str = "affine",
        threshold: float = 0.0,
        metric: MetricKind = "rms",
        keep_dense: bool = True,
        nax_crossover_k: int | None = None,
        unroll_n: int | None = None,
        force_sparse_kernel: bool = True,
        layer_path: str = "",
        prepacked: tuple[mx.array, mx.array, mx.array] | None = None,
    ) -> None:
        n_out = int(weight.shape[0])
        resolved_unroll = int(unroll_n) if unroll_n is not None else (1 if n_out <= 4096 else 2)

        if prepacked is not None:
            # Avoid redundant column-block repacking when upgrading from an existing sparse module
            nn.Module.__init__(self)
            self.group_size = int(group_size)
            self.bits = int(bits)
            self.mode = str(mode)
            self.threshold = float(threshold)
            self.metric: MetricKind = metric
            self.keep_dense = bool(keep_dense)
            self.unroll_n = resolved_unroll
            self._nax_available = (
                bool(mx.metal.is_nax_available())
                if hasattr(mx.metal, "is_nax_available")
                else False
            )
            self.nax_crossover_k = int(nax_crossover_k) if nax_crossover_k is not None else 8
            self._can_sparse = (
                self.mode == "affine"
                and self.bits == 4
                and self.group_size in _SUPPORTED_GROUP_SIZES
                and biases is not None
            )
            self.w_q_col, self.scales_col, self.biases_col = prepacked
            if keep_dense or not self._can_sparse:
                self.weight = weight
                self.scales = scales
                if biases is not None:
                    self.biases = biases
            if bias is not None:
                self.bias = bias
            self.freeze()
        else:
            super().__init__(
                weight=weight,
                scales=scales,
                biases=biases,
                bias=bias,
                group_size=group_size,
                bits=bits,
                mode=mode,
                threshold=threshold,
                metric=metric,
                keep_dense=keep_dense,
                nax_crossover_k=nax_crossover_k,
                unroll_n=resolved_unroll,
            )

        self.force_sparse_kernel = bool(force_sparse_kernel)
        self.layer_path = str(layer_path)
        self.track_sparsity: bool = False
        self._tracked_skipped: int = 0
        self._tracked_total: int = 0

    @classmethod
    def from_module(
        cls,
        mod: nn.Module,
        *,
        threshold: float = 0.0,
        metric: MetricKind = "rms",
        keep_dense: bool = True,
        force_sparse_kernel: bool = True,
        unroll_n: int | None = None,
        layer_path: str = "",
    ) -> TEALSparseLinear:
        if isinstance(mod, TEALSparseLinear):
            mod.threshold = float(threshold)
            mod.metric = metric
            mod.force_sparse_kernel = bool(force_sparse_kernel)
            if unroll_n is not None:
                mod.unroll_n = int(unroll_n)
            if layer_path:
                mod.layer_path = layer_path
            return mod

        if isinstance(mod, ColumnBlockSparseQuantLinear):
            w_q, scales, biases = mod._dense_weights()
            prepacked = (
                (mod["w_q_col"], mod["scales_col"], mod["biases_col"])
                if "w_q_col" in mod
                else None
            )
            return cls(
                weight=w_q,
                scales=scales,
                biases=biases,
                bias=mod.get("bias"),
                group_size=mod.group_size,
                bits=mod.bits,
                mode=mod.mode,
                threshold=threshold,
                metric=metric,
                keep_dense=keep_dense,
                nax_crossover_k=mod.nax_crossover_k,
                unroll_n=unroll_n,
                force_sparse_kernel=force_sparse_kernel,
                layer_path=layer_path,
                prepacked=prepacked,
            )

        if isinstance(mod, DualPathQuantLinear):
            prepacked = (
                (mod["w_q_col"], mod["scales_col"], mod["biases_col"])
                if getattr(mod, "_teal_repacked", False) and "w_q_col" in mod
                else None
            )
            return cls(
                weight=mod["weight"],
                scales=mod["scales"],
                biases=mod.get("biases"),
                bias=mod.get("bias"),
                group_size=mod.group_size,
                bits=mod.bits,
                mode=mod.mode,
                threshold=threshold,
                metric=metric,
                keep_dense=keep_dense,
                nax_crossover_k=mod.nax_crossover_k,
                unroll_n=unroll_n,
                force_sparse_kernel=force_sparse_kernel,
                layer_path=layer_path,
                prepacked=prepacked,
            )

        if isinstance(mod, nn.QuantizedLinear):
            return cls(
                weight=mod["weight"],
                scales=mod["scales"],
                biases=mod.get("biases"),
                bias=mod.get("bias"),
                group_size=mod.group_size,
                bits=mod.bits,
                mode=mod.mode,
                threshold=threshold,
                metric=metric,
                keep_dense=keep_dense,
                unroll_n=unroll_n,
                force_sparse_kernel=force_sparse_kernel,
                layer_path=layer_path,
            )

        raise TypeError(
            f"TEALSparseLinear requires QuantizedLinear / DualPathQuantLinear / "
            f"ColumnBlockSparseQuantLinear, got {type(mod).__name__}"
        )

    def reset_sparsity_stats(self) -> None:
        self._tracked_skipped = 0
        self._tracked_total = 0

    @property
    def measured_sparsity(self) -> float:
        if self._tracked_total <= 0:
            return 0.0
        return float(self._tracked_skipped / self._tracked_total)

    def set_threshold(
        self, threshold: float, *, force_sparse_kernel: bool | None = None
    ) -> None:
        self.threshold = float(threshold)
        if force_sparse_kernel is not None:
            self.force_sparse_kernel = bool(force_sparse_kernel)

    def __call__(
        self,
        x: mx.array,
        *,
        threshold: float | None = None,
        force_sparse_kernel: bool | None = None,
    ) -> mx.array:
        tau = self.threshold if threshold is None else float(threshold)
        use_force = (
            self.force_sparse_kernel
            if force_sparse_kernel is None
            else bool(force_sparse_kernel)
        )
        if self.track_sparsity and self._can_sparse and (x.size // x.shape[-1]) == 1:
            if tau > 0.0 or use_force:
                m = _block_metrics(x, block_size=self.group_size, metric=self.metric)
                active = (m > 0.0) & (m >= max(0.0, tau))
                total = int(active.size)
                n_active = int(mx.sum(active.astype(mx.int32)).item())
                self._tracked_total += total
                self._tracked_skipped += total - n_active
            else:
                n_blocks = int(x.shape[-1]) // self.group_size
                self._tracked_total += n_blocks

        return super().__call__(
            x,
            threshold=tau,
            force_sparse_kernel=use_force,
        )


# ---------------------------------------------------------------------------
# Generic Module Tree Walker (Qwen3 / FastMuseGlimmerModel / Llama / Gemma)
# ---------------------------------------------------------------------------


@dataclass
class _LocatedLinear:
    parent: Any
    key: str | int
    path: str
    leaf: str
    module: nn.Module

    def replace(self, new_module: nn.Module) -> None:
        if isinstance(self.parent, nn.Module):
            setattr(self.parent, str(self.key), new_module)
        else:
            self.parent[self.key] = new_module


def _is_linear_like(mod: Any) -> bool:
    return isinstance(
        mod,
        (
            nn.QuantizedLinear,
            DualPathQuantLinear,
            ColumnBlockSparseQuantLinear,
            nn.Linear,
        ),
    )


def _is_teal_eligible_4bit(mod: nn.Module) -> bool:
    if not isinstance(
        mod, (nn.QuantizedLinear, DualPathQuantLinear, ColumnBlockSparseQuantLinear)
    ):
        return False
    return (
        str(getattr(mod, "mode", "")) == "affine"
        and int(getattr(mod, "bits", 0)) == 4
        and int(getattr(mod, "group_size", 0)) in _SUPPORTED_GROUP_SIZES
        and (mod.get("biases") is not None or "biases_col" in mod)
    )


def _iter_linear_modules(model: nn.Module) -> list[_LocatedLinear]:
    """Walk all linear-like modules in `model` in deterministic order."""
    found: list[_LocatedLinear] = []
    visited: set[int] = set()

    def _walk(node: Any, prefix: str) -> None:
        nid = id(node)
        if nid in visited:
            return
        visited.add(nid)

        if isinstance(node, nn.Module):
            for k, v in list(node.children().items()):
                path = f"{prefix}.{k}" if prefix else k
                if _is_linear_like(v):
                    found.append(_LocatedLinear(node, k, path, k, v))
                elif isinstance(v, (nn.Module, list, dict)):
                    _walk(v, path)
        elif isinstance(node, list):
            for idx, item in enumerate(node):
                path = f"{prefix}.{idx}" if prefix else str(idx)
                if _is_linear_like(item):
                    found.append(_LocatedLinear(node, idx, path, str(idx), item))
                elif isinstance(item, (nn.Module, list, dict)):
                    _walk(item, path)
        elif isinstance(node, dict):
            for dk, item in list(node.items()):
                path = f"{prefix}.{dk}" if prefix else str(dk)
                if _is_linear_like(item):
                    found.append(_LocatedLinear(node, dk, path, str(dk), item))
                elif isinstance(item, (nn.Module, list, dict)):
                    _walk(item, path)

    _walk(model, "")
    return found


def _matches_projection(
    loc: _LocatedLinear, target_projections: Sequence[str]
) -> bool:
    targets = set(target_projections)
    if loc.leaf in _DEFAULT_EXCLUDED_LEAVES and loc.leaf not in targets:
        return False
    if loc.leaf in targets or loc.path in targets:
        return True
    return any(loc.path.endswith(f".{t}") for t in targets)


def _normalize_token_batches(calibration_token_batches: Any) -> list[mx.array]:
    if isinstance(calibration_token_batches, mx.array):
        if calibration_token_batches.ndim == 1:
            return [calibration_token_batches[None, :].astype(mx.int32)]
        if calibration_token_batches.ndim == 2:
            return [calibration_token_batches.astype(mx.int32)]
        raise ValueError(
            f"Expected 1D or 2D token array, got shape {calibration_token_batches.shape}"
        )

    batches: list[mx.array] = []
    for item in calibration_token_batches:
        arr = item if isinstance(item, mx.array) else mx.array(item, dtype=mx.int32)
        if arr.ndim == 1:
            arr = arr[None, :]
        elif arr.ndim != 2:
            raise ValueError(f"Expected 1D or 2D token batch, got shape {arr.shape}")
        if int(arr.size) > 0:
            batches.append(arr.astype(mx.int32))
    if not batches:
        raise ValueError("calibration_token_batches must contain at least one non-empty batch")
    return batches


# ---------------------------------------------------------------------------
# 1. Real Activation Hook & Per-Layer TEAL Threshold Calibration
# ---------------------------------------------------------------------------


class _BlockMetricCaptureHook(nn.Module):
    """Transient forward hook capturing exact input block-magnitude scores (`rms`/`max`).

    When `mask_threshold > 0.0`, also zeroes out input blocks below `mask_threshold`
    identically to `teal_sparse_qgemv_4bit`, enabling closed-loop sparse-aware calibration
    that compensates for cascading residual-stream activation drift across deep layers.
    """

    def __init__(
        self,
        wrapped: nn.Module,
        *,
        block_size: int,
        metric: MetricKind,
        max_tokens: int,
        mask_threshold: float = 0.0,
    ) -> None:
        super().__init__()
        self._wrapped = wrapped
        self._block_size = int(block_size)
        self._metric: MetricKind = metric
        self._max_tokens = int(max_tokens)
        self._mask_threshold = max(0.0, float(mask_threshold))
        self.score_chunks: list[np.ndarray] = []
        self.num_tokens: int = 0

    def __call__(self, x: mx.array, *args: Any, **kwargs: Any) -> mx.array:
        k_dim = int(x.shape[-1])
        can_block = k_dim % self._block_size == 0
        metrics_arr: mx.array | None = None

        if can_block and (self.num_tokens < self._max_tokens or self._mask_threshold > 0.0):
            orig_shape = x.shape
            flat = x.reshape(-1, k_dim)
            metrics_arr = _block_metrics(
                flat, block_size=self._block_size, metric=self._metric
            )
            if self.num_tokens < self._max_tokens:
                need = self._max_tokens - self.num_tokens
                take = metrics_arr[:need] if int(metrics_arr.shape[0]) > need else metrics_arr
                flat_scores = take.reshape(-1)
                mx.eval(flat_scores)
                self.score_chunks.append(np.asarray(flat_scores, dtype=np.float32))
                self.num_tokens += int(take.shape[0])

            if self._mask_threshold > 0.0:
                xb = flat.reshape(-1, k_dim // self._block_size, self._block_size)
                active = (metrics_arr > 0.0) & (metrics_arr >= self._mask_threshold)
                x = mx.where(active[..., None], xb, mx.zeros_like(xb)).reshape(orig_shape)

        return self._wrapped(x, *args, **kwargs)


def _collect_layer_block_scores(
    model: nn.Module,
    calibration_token_batches: Sequence[mx.array] | mx.array | Sequence[Sequence[int]],
    *,
    block_size: int = 64,
    metric: MetricKind = "rms",
    target_projections: Sequence[str] = ("down_proj",),
    max_calib_tokens: int = 1024,
    mask_thresholds: dict[str, float] | None = None,
) -> tuple[dict[str, np.ndarray], int]:
    """Run real calibration batches through `model` and collect per-layer block scores."""
    batches = _normalize_token_batches(calibration_token_batches)
    matched = [
        loc
        for loc in _iter_linear_modules(model)
        if _matches_projection(loc, target_projections)
    ]
    if not matched:
        raise ValueError(
            f"No linear modules matched target_projections={tuple(target_projections)!r}"
        )

    tmap = mask_thresholds or {}
    hooks: list[tuple[_LocatedLinear, _BlockMetricCaptureHook]] = []
    for loc in matched:
        eff_bs = int(getattr(loc.module, "group_size", block_size))
        if block_size is not None and block_size > 0:
            eff_bs = int(block_size)
        hook = _BlockMetricCaptureHook(
            loc.module,
            block_size=eff_bs,
            metric=metric,
            max_tokens=max_calib_tokens,
            mask_threshold=float(tmap.get(loc.path, 0.0)),
        )
        hooks.append((loc, hook))

    try:
        for loc, hook in hooks:
            loc.replace(hook)

        tokens_seen = 0
        for batch in batches:
            if tokens_seen >= max_calib_tokens:
                break
            out = model(batch)
            if isinstance(out, tuple):
                mx.eval(out[0])
            else:
                mx.eval(out)
            tokens_seen += int(batch.size)
    finally:
        for loc, _ in hooks:
            loc.replace(loc.module)

    score_map: dict[str, np.ndarray] = {}
    total_recorded = 0
    for loc, hook in hooks:
        if hook.score_chunks:
            arr = np.concatenate(hook.score_chunks, axis=0)
            score_map[loc.path] = arr
            total_recorded = max(total_recorded, hook.num_tokens)
        else:
            score_map[loc.path] = np.empty((0,), dtype=np.float32)

    return score_map, total_recorded


def _fit_thresholds_from_scores(
    score_map: dict[str, np.ndarray],
    *,
    target_sparsity: float,
    block_size: int,
    metric: MetricKind,
    num_tokens: int,
    target_projections: Sequence[str],
) -> TEALCalibrationMap:
    if not (0.0 <= target_sparsity <= 1.0):
        raise ValueError(f"target_sparsity must be in [0, 1], got {target_sparsity}")

    thresholds: dict[str, float] = {}
    layer_sparsity: dict[str, float] = {}

    for path, scores in score_map.items():
        if scores.size == 0 or target_sparsity <= 0.0:
            tau = 0.0
        elif target_sparsity >= 1.0:
            tau = float(np.max(scores)) + 1e-6
        else:
            tau = float(np.quantile(scores, float(target_sparsity)))
        thresholds[path] = tau

        if scores.size > 0:
            active = (scores > 0.0) & (scores >= max(0.0, tau))
            layer_sparsity[path] = float(1.0 - np.mean(active.astype(np.float32)))
        else:
            layer_sparsity[path] = 0.0

    return TEALCalibrationMap(
        thresholds,
        target_sparsity=target_sparsity,
        block_size=block_size,
        metric=metric,
        layer_sparsity=layer_sparsity,
        num_tokens=num_tokens,
        target_projections=tuple(target_projections),
    )


def calibrate_model_teal_thresholds(
    model: nn.Module,
    calibration_token_batches: Sequence[mx.array] | mx.array | Sequence[Sequence[int]],
    target_sparsity: float = 0.40,
    block_size: int = 64,
    metric: MetricKind = "rms",
    target_projections: Sequence[str] = ("down_proj",),
    *,
    max_calib_tokens: int = 1024,
    closed_loop_passes: int = 3,
) -> TEALCalibrationMap:
    """Calibrate per-layer TEAL thresholds on real SwiGLU / linear activations of `model`.

    Runs `calibration_token_batches` through `model`, hooks every module matching
    `target_projections` (default `("down_proj",)`), captures real input block-magnitude
    distributions (`rms` or `max`), and computes exact quantile thresholds achieving
    `target_sparsity`.

    When `target_sparsity > 0.0` and `closed_loop_passes > 1`, performs iterative
    sparse-aware closed-loop passes that mask inactive blocks during calibration so
    downstream layers calibrate against the true post-TEAL activation distribution.

    Returns:
        `TEALCalibrationMap` (a `dict[str, float]` subclass mapping `layer_path -> threshold`,
        with `.layer_sparsity`, `.mean_sparsity`, and `.summary()`).
    """
    if metric not in ("rms", "max"):
        raise ValueError(f"metric must be 'rms' or 'max', got {metric!r}")
    if not (0.0 <= target_sparsity <= 1.0):
        raise ValueError(f"target_sparsity must be in [0, 1], got {target_sparsity}")

    n_passes = 1 if target_sparsity <= 0.0 else max(1, int(closed_loop_passes))
    current_thresholds: dict[str, float] | None = None
    cal_map: TEALCalibrationMap | None = None

    for _ in range(n_passes):
        score_map, num_tokens = _collect_layer_block_scores(
            model,
            calibration_token_batches,
            block_size=block_size,
            metric=metric,
            target_projections=target_projections,
            max_calib_tokens=max_calib_tokens,
            mask_thresholds=current_thresholds,
        )
        cal_map = _fit_thresholds_from_scores(
            score_map,
            target_sparsity=target_sparsity,
            block_size=block_size,
            metric=metric,
            num_tokens=num_tokens,
            target_projections=target_projections,
        )
        current_thresholds = dict(cal_map)

    assert cal_map is not None
    return cal_map


# ---------------------------------------------------------------------------
# 2. In-Place TEAL Installation (`ColumnBlockSparseQuantLinear`)
# ---------------------------------------------------------------------------


def _lookup_threshold(path: str, thresholds: dict[str, float]) -> float | None:
    if path in thresholds:
        return float(thresholds[path])
    if path.startswith("model."):
        short = path[len("model.") :]
        if short in thresholds:
            return float(thresholds[short])
    else:
        prefixed = f"model.{path}"
        if prefixed in thresholds:
            return float(thresholds[prefixed])
    return None


def apply_teal_to_model(
    model: nn.Module,
    thresholds: dict[str, float],
    keep_dense: bool = True,
    *,
    metric: MetricKind = "rms",
    force_sparse_kernel: bool = True,
    unroll_n: int | None = None,
) -> TEALReport:
    """Replace matching 4-bit quantized linear layers in-place with `ColumnBlockSparseQuantLinear`.

    Works cleanly for `Qwen3` (`model.layers[i].mlp.down_proj`), `FastMuseGlimmerModel`
    (`model.layers[i].mlp.down_proj`), `Llama`, and any MLX decoder exposing 4-bit affine
    `nn.QuantizedLinear` or `DualPathQuantLinear` modules.
    """
    if isinstance(thresholds, TEALCalibrationMap):
        metric = thresholds.metric

    replaced: list[str] = []
    skipped: list[str] = []
    applied_thresholds: dict[str, float] = {}
    repacked_bytes = 0

    for loc in _iter_linear_modules(model):
        tau = _lookup_threshold(loc.path, thresholds)
        if tau is None:
            continue

        if not _is_teal_eligible_4bit(loc.module):
            skipped.append(loc.path)
            continue

        sparse_mod = TEALSparseLinear.from_module(
            loc.module,
            threshold=tau,
            metric=metric,
            keep_dense=keep_dense,
            force_sparse_kernel=force_sparse_kernel,
            unroll_n=unroll_n,
            layer_path=loc.path,
        )
        loc.replace(sparse_mod)
        replaced.append(loc.path)
        applied_thresholds[loc.path] = tau
        if "w_q_col" in sparse_mod:
            repacked_bytes += (
                int(sparse_mod["w_q_col"].nbytes)
                + int(sparse_mod["scales_col"].nbytes)
                + int(sparse_mod["biases_col"].nbytes)
            )

    if replaced:
        mx.eval(model.parameters())

    return TEALReport(
        replaced_layers=replaced,
        skipped_layers=skipped,
        keep_dense=bool(keep_dense),
        force_sparse_kernel=bool(force_sparse_kernel),
        metric=metric,
        thresholds=applied_thresholds,
        repacked_bytes=repacked_bytes,
    )


def set_model_teal_tracking(
    model: nn.Module, enabled: bool, *, reset: bool = True
) -> int:
    """Enable or disable exact per-layer runtime block-sparsity tracking on installed TEAL layers."""
    count = 0
    for loc in _iter_linear_modules(model):
        if isinstance(loc.module, TEALSparseLinear):
            loc.module.track_sparsity = bool(enabled)
            if reset:
                loc.module.reset_sparsity_stats()
            count += 1
    return count


def measure_model_runtime_sparsity(
    model: nn.Module, *, reset: bool = False
) -> tuple[float, dict[str, float]]:
    """Aggregate measured runtime block sparsity across all installed `TEALSparseLinear` layers."""
    per_layer: dict[str, float] = {}
    total_skipped = 0
    total_blocks = 0
    for loc in _iter_linear_modules(model):
        mod = loc.module
        if isinstance(mod, TEALSparseLinear):
            per_layer[loc.path] = mod.measured_sparsity
            total_skipped += mod._tracked_skipped
            total_blocks += mod._tracked_total
            if reset:
                mod.reset_sparsity_stats()
    overall = float(total_skipped / total_blocks) if total_blocks > 0 else 0.0
    return overall, per_layer


# ---------------------------------------------------------------------------
# 3. Real End-to-End Decode & Perplexity / KL Pareto Benchmark
# ---------------------------------------------------------------------------


def _encode_texts(
    tokenizer: Any, texts: Sequence[str], *, max_tokens_per_text: int = 256
) -> list[mx.array]:
    batches: list[mx.array] = []
    for text in texts:
        ids = tokenizer.encode(text)
        if not ids:
            continue
        ids = [int(t) for t in ids[:max_tokens_per_text]]
        if len(ids) >= 2:
            batches.append(mx.array([ids], dtype=mx.int32))
    if not batches:
        raise ValueError("Tokenizer produced no valid token sequences of length >= 2")
    return batches


def _kl_div_rows(ref_logits: mx.array, cand_logits: mx.array) -> mx.array:
    """Exact token-level KL(p_ref || p_cand) in float32."""
    r = ref_logits.astype(mx.float32)
    c = cand_logits.astype(mx.float32)
    log_p = nn.log_softmax(r, axis=-1)
    log_q = nn.log_softmax(c, axis=-1)
    p = mx.exp(log_p)
    return mx.maximum(mx.sum(p * (log_p - log_q), axis=-1), 0.0)


def _eval_decode_quality(
    model: nn.Module,
    eval_batches: Sequence[mx.array],
    *,
    ref_logits_by_batch: list[mx.array] | None = None,
    max_eval_tokens: int = 160,
) -> tuple[float, float, float, int, list[mx.array]]:
    """Evaluate real single-token (`M == 1`) decode Perplexity, KL, and Top-1 agreement.

    Feeds each eval sequence token-by-token through `model` with KV cache so EVERY
    token executes the actual `teal_sparse_qgemv_4bit` single-token decode path.
    """
    nll_sum = 0.0
    kl_sum = 0.0
    top1_matches = 0
    total_tokens = 0
    captured_logits: list[mx.array] = []

    for b_idx, batch in enumerate(eval_batches):
        if total_tokens >= max_eval_tokens:
            break
        seq = batch[0]
        seq_len = int(seq.shape[0])
        if seq_len < 2:
            continue
        remaining = max_eval_tokens - total_tokens
        steps = min(seq_len - 1, remaining)

        cache = make_cache_for_model(model)
        step_logits: list[mx.array] = []
        for t in range(steps):
            tok = seq[t : t + 1][None, :]  # [1, 1] -> triggers M == 1 TEAL sparse GEMV!
            out = model(tok, cache=cache)
            if isinstance(out, tuple):
                out = out[0]
            step_logits.append(out[0, -1, :])

        logits_2d = mx.stack(step_logits, axis=0)  # [steps, V]
        targets = seq[1 : steps + 1]
        ce = nn.losses.cross_entropy(logits_2d.astype(mx.float32), targets, reduction="sum")
        mx.eval(logits_2d, ce)

        nll_sum += float(ce.item())
        total_tokens += steps

        if ref_logits_by_batch is not None:
            ref_2d = ref_logits_by_batch[b_idx][:steps]
            kl = mx.sum(_kl_div_rows(ref_2d, logits_2d))
            matches = mx.sum(
                (mx.argmax(ref_2d, axis=-1) == mx.argmax(logits_2d, axis=-1)).astype(
                    mx.int32
                )
            )
            mx.eval(kl, matches)
            kl_sum += float(kl.item())
            top1_matches += int(matches.item())
        else:
            captured_logits.append(logits_2d)

    ppl = math.exp(min(nll_sum / max(total_tokens, 1), 80.0))
    if ref_logits_by_batch is None:
        return ppl, 0.0, 100.0, total_tokens, captured_logits

    mean_kl = kl_sum / max(total_tokens, 1)
    top1_pct = 100.0 * top1_matches / max(total_tokens, 1)
    return ppl, mean_kl, top1_pct, total_tokens, captured_logits


def _benchmark_decode_tok_s(
    model: nn.Module,
    prompt_ids: mx.array,
    *,
    decode_tokens: int = 80,
    warmup_tokens: int = 8,
) -> tuple[float, float]:
    """Measure real synced Metal end-to-end single-token decode throughput (`tok/s`)."""
    # Warmup pass (compiles Metal kernels & populates page tables cleanly)
    warm_cache = make_cache_for_model(model)
    out = model(prompt_ids, cache=warm_cache)
    if isinstance(out, tuple):
        out = out[0]
    tok = mx.argmax(out[:, -1, :], axis=-1, keepdims=True)
    mx.eval(tok)
    for _ in range(max(1, warmup_tokens)):
        out = model(tok, cache=warm_cache)
        if isinstance(out, tuple):
            out = out[0]
        tok = mx.argmax(out[:, -1, :], axis=-1, keepdims=True)
        mx.eval(tok)
    mx.synchronize()
    del warm_cache

    # Timed decode run (prefill excluded from decode tok/s!)
    cache = make_cache_for_model(model)
    out = model(prompt_ids, cache=cache)
    if isinstance(out, tuple):
        out = out[0]
    tok = mx.argmax(out[:, -1, :], axis=-1, keepdims=True)
    mx.eval(tok)
    mx.synchronize()

    t0 = time.perf_counter()
    for _ in range(decode_tokens):
        out = model(tok, cache=cache)
        if isinstance(out, tuple):
            out = out[0]
        tok = mx.argmax(out[:, -1, :], axis=-1, keepdims=True)
        mx.eval(tok)
    mx.synchronize()
    elapsed_s = time.perf_counter() - t0

    tok_s = float(decode_tokens) / max(elapsed_s, 1e-9)
    ms_per_tok = (elapsed_s * 1000.0) / max(decode_tokens, 1)
    return tok_s, ms_per_tok


def benchmark_teal_pareto(
    model: nn.Module,
    tokenizer: Any,
    calibration_texts: Sequence[str],
    eval_texts: Sequence[str],
    sparsity_levels: Sequence[float] = (0.0, 0.25, 0.35, 0.45, 0.50),
    *,
    block_size: int = 64,
    metric: MetricKind = "rms",
    target_projections: Sequence[str] = ("down_proj",),
    keep_dense: bool = True,
    decode_tokens: int = 80,
    warmup_tokens: int = 8,
    eval_max_tokens: int = 160,
    max_calib_tokens: int = 1024,
    prompt_text: str | None = None,
    unroll_n: int | None = None,
    closed_loop_passes: int = 4,
) -> list[TEALParetoPoint]:
    """Run real end-to-end TEAL calibration + decode tok/s + PPL/KL Pareto sweep on `model`.

    1. Captures dense baseline scores and installs `TEALSparseLinear`
       (`ColumnBlockSparseQuantLinear`) ONCE in-place.
    2. For each sparsity target in `sparsity_levels` (ensuring `0.0` dense baseline is
       evaluated first for reference logits and baseline `tok/s`):
       - Fits exact closed-loop sparse-aware per-layer thresholds (`closed_loop_passes`)
         and updates `threshold` in-place (`force_sparse_kernel=False` for dense `0.0`,
         `force_sparse_kernel=True` for sparse > 0).
       - Benchmarks REAL end-to-end decode `tok/s` (`decode_tokens` tokens, Metal synced,
         tracking disabled for zero measurement overhead).
       - Measures REAL single-token decode runtime block sparsity %, Perplexity, KL
         divergence vs dense, and Top-1 token agreement % across `eval_texts`.
    """
    calib_batches = _encode_texts(tokenizer, calibration_texts, max_tokens_per_text=256)
    eval_batches = _encode_texts(tokenizer, eval_texts, max_tokens_per_text=256)

    prompt_src = prompt_text if prompt_text is not None else eval_texts[0]
    prompt_toks = [int(t) for t in tokenizer.encode(prompt_src)][:128]
    if not prompt_toks:
        prompt_toks = [int(eval_batches[0][0, 0].item())]
    prompt_ids = mx.array([prompt_toks], dtype=mx.int32)

    # Step 1: Dense baseline score pass (also gives initial warm-start thresholds for all levels)
    dense_scores, calib_tokens = _collect_layer_block_scores(
        model,
        calib_batches,
        block_size=block_size,
        metric=metric,
        target_projections=target_projections,
        max_calib_tokens=max_calib_tokens,
    )

    # Ensure dense reference (0.0) runs first so we have exact dense tok/s and dense logits
    requested = [float(s) for s in sparsity_levels]
    need_dense_ref = 0.0 not in requested
    ordered_levels = ([0.0] if need_dense_ref else []) + [
        s for s in requested if s == 0.0
    ] + [s for s in requested if s != 0.0]
    seen: set[float] = set()
    sweep_levels: list[float] = []
    for s in ordered_levels:
        if s not in seen:
            seen.add(s)
            sweep_levels.append(s)

    # Step 2: Install ColumnBlockSparseQuantLinear once (dense mode at tau=0.0 initially)
    zero_thresholds = {path: 0.0 for path in dense_scores}
    report = apply_teal_to_model(
        model,
        zero_thresholds,
        keep_dense=keep_dense,
        metric=metric,
        force_sparse_kernel=False,
        unroll_n=unroll_n,
    )

    dense_tok_s: float = 0.0
    dense_ppl: float = 0.0
    dense_ref_logits: list[mx.array] | None = None
    points_by_level: dict[float, TEALParetoPoint] = {}

    # Step 3: Sweep sparsity levels using closed-loop sparse-aware threshold refinement
    for sp in sweep_levels:
        is_dense = sp <= 0.0
        cal_map = _fit_thresholds_from_scores(
            dense_scores,
            target_sparsity=sp,
            block_size=block_size,
            metric=metric,
            num_tokens=calib_tokens,
            target_projections=target_projections,
        )
        if not is_dense and closed_loop_passes > 1:
            # Ensure model is in dense mode during prefill calibration hook passes
            apply_teal_to_model(
                model,
                zero_thresholds,
                keep_dense=keep_dense,
                metric=metric,
                force_sparse_kernel=False,
                unroll_n=unroll_n,
            )
            cur_t = dict(cal_map)
            for _ in range(closed_loop_passes - 1):
                sp_scores, sp_tokens = _collect_layer_block_scores(
                    model,
                    calib_batches,
                    block_size=block_size,
                    metric=metric,
                    target_projections=target_projections,
                    max_calib_tokens=max_calib_tokens,
                    mask_thresholds=cur_t,
                )
                cal_map = _fit_thresholds_from_scores(
                    sp_scores,
                    target_sparsity=sp,
                    block_size=block_size,
                    metric=metric,
                    num_tokens=sp_tokens,
                    target_projections=target_projections,
                )
                cur_t = dict(cal_map)

        apply_teal_to_model(
            model,
            cal_map,
            keep_dense=keep_dense,
            metric=metric,
            force_sparse_kernel=(not is_dense),
            unroll_n=unroll_n,
        )

        # Pure synced end-to-end decode tok/s (tracking OFF -> zero overhead)
        set_model_teal_tracking(model, False, reset=True)
        tok_s, ms_per_tok = _benchmark_decode_tok_s(
            model,
            prompt_ids,
            decode_tokens=decode_tokens,
            warmup_tokens=warmup_tokens,
        )

        # Single-token decode quality + real runtime block sparsity (tracking ON)
        set_model_teal_tracking(model, True, reset=True)
        ppl, mean_kl, top1_pct, n_eval, captured = _eval_decode_quality(
            model,
            eval_batches,
            ref_logits_by_batch=None if is_dense else dense_ref_logits,
            max_eval_tokens=eval_max_tokens,
        )
        measured_sp, layer_sp = measure_model_runtime_sparsity(model, reset=True)
        set_model_teal_tracking(model, False, reset=True)

        if is_dense:
            dense_tok_s = tok_s
            dense_ppl = ppl
            dense_ref_logits = captured

        ppl_delta = ppl - dense_ppl
        ppl_delta_pct = (100.0 * ppl_delta / dense_ppl) if dense_ppl > 0 else 0.0
        speedup = (tok_s / dense_tok_s) if dense_tok_s > 0 else 1.0

        points_by_level[sp] = TEALParetoPoint(
            target_sparsity=sp,
            measured_sparsity=measured_sp,
            decode_tok_s=tok_s,
            decode_speedup_vs_dense=speedup,
            decode_ms_per_tok=ms_per_tok,
            ppl=ppl,
            dense_ppl=dense_ppl,
            ppl_delta=ppl_delta,
            ppl_delta_pct=ppl_delta_pct,
            kl_divergence=mean_kl,
            top1_agreement_pct=top1_pct,
            num_replaced_layers=report.num_replaced,
            generated_tokens=decode_tokens,
            eval_tokens=n_eval,
            layer_sparsity=layer_sp,
        )

    return [points_by_level[float(s)] for s in sparsity_levels]


__all__ = [
    "TEALCalibrationMap",
    "TEALParetoPoint",
    "TEALReport",
    "TEALSparseLinear",
    "apply_teal_to_model",
    "benchmark_teal_pareto",
    "calibrate_model_teal_thresholds",
    "measure_model_runtime_sparsity",
    "repack_weights_column_blocks",
    "set_model_teal_tracking",
]
