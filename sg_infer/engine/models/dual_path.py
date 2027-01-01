"""BaseRT-inspired workload-aware Dual-Path Quantized Linear dispatcher for Apple M5.

Routes each matmul to the optimal hardware path based on batch/token count M = B * L,
quantization format, M5 NAX availability, and optional TEAL activation sparsity:
  1. M == 1 + TEAL enabled + 4-bit affine + threshold > 0 -> `teal_sparse_qgemv_4bit`
  2. M >= nax_crossover_k + NAX mode (nvfp4/mxfp4/mxfp8) + NAX available -> `mx.qqmm`
  3. Otherwise -> `mx.quantized_matmul`
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import mlx.core as mx
from mlx import nn

from sg_infer.config import detect_hardware
from sg_infer.engine.kernels.sparse_qgemv import (
    MetricKind,
    repack_weights_column_blocks,
    teal_sparse_qgemv_4bit,
)

_NAX_MODES = frozenset(("nvfp4", "mxfp4", "mxfp8"))
_TEAL_GROUP_SIZES = frozenset((32, 64, 128))
DispatchPath = Literal["teal_sparse", "nax_qqmm", "quantized_matmul"]


class DualPathQuantLinear(nn.Module):
    """Workload-aware quantized linear layer wrapping MLX quantized weights."""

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
        nax_crossover_k: int | None = None,
        use_teal: bool = False,
        teal_threshold: float = 0.0,
        teal_metric: MetricKind = "rms",
        unroll_n: int = 2,
    ):
        super().__init__()
        self.group_size = int(group_size)
        self.bits = int(bits)
        self.mode = str(mode)
        self.nax_crossover_k = (
            int(nax_crossover_k)
            if nax_crossover_k is not None
            else detect_hardware().nax_crossover_k
        )
        self._nax_available = (
            bool(mx.metal.is_nax_available())
            if hasattr(mx.metal, "is_nax_available")
            else False
        )
        self.use_teal = bool(use_teal)
        self.teal_threshold = float(teal_threshold)
        self.teal_metric: MetricKind = teal_metric
        self.unroll_n = int(unroll_n)

        self.weight = weight
        self.scales = scales
        self.biases = biases
        self._has_q_biases = biases is not None
        self._has_bias = bias is not None
        if bias is not None:
            self.bias = bias

        self._is_nax_mode = self.mode in _NAX_MODES
        self._can_teal = (
            self.mode == "affine"
            and self.bits == 4
            and self.group_size in _TEAL_GROUP_SIZES
            and biases is not None
        )
        self._teal_repacked = False
        if self.use_teal and self._can_teal:
            self._repack_for_teal()
        self._fast_static_path = (not self._is_nax_mode) and (not self.use_teal)

        self.freeze()

    def _repack_for_teal(self) -> None:
        if not self._can_teal or self._teal_repacked:
            return
        w_q_col, scales_col, biases_col = repack_weights_column_blocks(
            self["weight"],
            self["scales"],
            self["biases"],
            group_size=self.group_size,
            bits=self.bits,
        )
        self.w_q_col = w_q_col
        self.scales_col = scales_col
        self.biases_col = biases_col
        self._teal_repacked = True

    def enable_teal(
        self, threshold: float, metric: MetricKind | None = None
    ) -> bool:
        """Enable TEAL sparse decode path with the given threshold. Returns True if eligible."""
        if not self._can_teal:
            return False
        if metric is not None:
            self.teal_metric = metric
        self.use_teal = True
        self.teal_threshold = float(threshold)
        self._repack_for_teal()
        self._fast_static_path = False
        self.freeze()
        return True

    def set_teal_threshold(self, threshold: float) -> None:
        self.teal_threshold = float(threshold)

    @classmethod
    def from_quantized_linear(
        cls,
        ql: nn.QuantizedLinear,
        *,
        nax_crossover_k: int | None = None,
        use_teal: bool = False,
        teal_threshold: float = 0.0,
        teal_metric: MetricKind = "rms",
        unroll_n: int = 2,
    ) -> DualPathQuantLinear:
        return cls(
            weight=ql["weight"],
            scales=ql["scales"],
            biases=ql.get("biases"),
            bias=ql.get("bias"),
            group_size=ql.group_size,
            bits=ql.bits,
            mode=ql.mode,
            nax_crossover_k=nax_crossover_k,
            use_teal=use_teal,
            teal_threshold=teal_threshold,
            teal_metric=teal_metric,
            unroll_n=unroll_n,
        )

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        group_size: int | None = None,
        bits: int | None = None,
        mode: str = "affine",
        nax_crossover_k: int | None = None,
        use_teal: bool = False,
        teal_threshold: float = 0.0,
        teal_metric: MetricKind = "rms",
    ) -> DualPathQuantLinear:
        ql = nn.QuantizedLinear.from_linear(
            linear, group_size=group_size, bits=bits, mode=mode
        )
        return cls.from_quantized_linear(
            ql,
            nax_crossover_k=nax_crossover_k,
            use_teal=use_teal,
            teal_threshold=teal_threshold,
            teal_metric=teal_metric,
        )

    def select_path(self, m_tokens: int) -> DispatchPath:
        """Pure routing decision for a given token count M = B * L."""
        if (
            m_tokens == 1
            and self.use_teal
            and self._teal_repacked
            and self.teal_threshold > 0.0
        ):
            return "teal_sparse"
        if (
            self.mode in _NAX_MODES
            and m_tokens >= self.nax_crossover_k
            and self._nax_available
        ):
            return "nax_qqmm"
        return "quantized_matmul"

    def _extra_repr(self) -> str:
        out_dims, in_packed = self["weight"].shape
        in_dims = (in_packed * 32) // self.bits
        return (
            f"input_dims={in_dims}, output_dims={out_dims}, bias={'bias' in self}, "
            f"group_size={self.group_size}, bits={self.bits}, mode={self.mode}, "
            f"nax_crossover_k={self.nax_crossover_k}, use_teal={self.use_teal}"
        )

    def __call__(self, x: mx.array) -> mx.array:
        if self._fast_static_path:
            y = mx.quantized_matmul(
                x,
                self["weight"],
                scales=self["scales"],
                biases=self["biases"] if self._has_q_biases else None,
                transpose=True,
                group_size=self.group_size,
                bits=self.bits,
                mode=self.mode,
            )
            return y + self["bias"] if self._has_bias else y

        m_tokens = x.size // x.shape[-1]
        path = self.select_path(m_tokens)

        if path == "teal_sparse":
            y = teal_sparse_qgemv_4bit(
                x,
                self["w_q_col"],
                self["scales_col"],
                self["biases_col"],
                group_size=self.group_size,
                threshold=self.teal_threshold,
                metric=self.teal_metric,
                unroll_n=self.unroll_n,
            )
        elif path == "nax_qqmm":
            y = mx.qqmm(
                x,
                self["weight"],
                self["scales"],
                group_size=self.group_size,
                bits=self.bits,
                mode=self.mode,
            )
        else:
            y = mx.quantized_matmul(
                x,
                self["weight"],
                scales=self["scales"],
                biases=self["biases"] if self._has_q_biases else None,
                transpose=True,
                group_size=self.group_size,
                bits=self.bits,
                mode=self.mode,
            )

        if self._has_bias:
            y = y + self["bias"]
        return y


# ---------------------------------------------------------------------------
# Shared Weight-Concatenation Helpers (FP & Quantized)
# ---------------------------------------------------------------------------

def _is_quant_linear(layer: nn.Module) -> bool:
    return isinstance(layer, (nn.QuantizedLinear, DualPathQuantLinear))


def can_fuse_linears(
    projs: Sequence[nn.Module], *, require_no_bias: bool = False
) -> bool:
    """Return True if all linear layers can be concatenated along output axis 0."""
    if len(projs) < 2:
        return False

    first = projs[0]
    if isinstance(first, nn.Linear):
        if not all(isinstance(p, nn.Linear) for p in projs):
            return False
        in_dim = first["weight"].shape[1]
        dtype = first["weight"].dtype
        for p in projs:
            if p["weight"].shape[1] != in_dim or p["weight"].dtype != dtype:
                return False
            if require_no_bias and "bias" in p:
                return False
        return True

    if _is_quant_linear(first):
        if not all(_is_quant_linear(p) for p in projs):
            return False
        in_packed = first["weight"].shape[1]
        key = (first.group_size, first.bits, first.mode)
        has_q_biases = first.get("biases") is not None
        for p in projs:
            if (p.group_size, p.bits, p.mode) != key:
                return False
            if p["weight"].shape[1] != in_packed:
                return False
            if (p.get("biases") is not None) != has_q_biases:
                return False
            if require_no_bias and "bias" in p:
                return False
        return True

    return False


def _make_quantized_linear_direct(
    weight: mx.array,
    scales: mx.array,
    biases: mx.array | None,
    bias: mx.array | None,
    group_size: int,
    bits: int,
    mode: str,
) -> nn.QuantizedLinear:
    """Construct an nn.QuantizedLinear directly without allocating throwaway random weights."""
    ql = nn.QuantizedLinear.__new__(nn.QuantizedLinear)
    nn.Module.__init__(ql)
    ql.group_size = int(group_size)
    ql.bits = int(bits)
    ql.mode = str(mode)
    ql.weight = weight
    ql.scales = scales
    ql.biases = biases
    if bias is not None:
        ql.bias = bias
    ql.freeze()
    return ql


def _make_linear_direct(weight: mx.array, bias: mx.array | None) -> nn.Linear:
    """Construct an nn.Linear directly without allocating throwaway random weights."""
    lin = nn.Linear.__new__(nn.Linear)
    nn.Module.__init__(lin)
    lin.weight = weight
    if bias is not None:
        lin.bias = bias
    return lin


def concat_linear_layers(
    projs: Sequence[nn.Module],
    *,
    use_dual_path: bool = True,
    nax_crossover_k: int | None = None,
    use_teal: bool = False,
    teal_threshold: float = 0.0,
    teal_metric: MetricKind = "rms",
) -> nn.Module:
    """Concatenate compatible Linear or QuantizedLinear layers along output axis 0."""
    if not can_fuse_linears(projs, require_no_bias=False):
        raise ValueError("Linear layers are incompatible for output-axis concatenation")

    first = projs[0]
    any_bias = any("bias" in p for p in projs)
    fused_bias: mx.array | None = None
    if any_bias:
        bias_dtype = next(p["bias"].dtype for p in projs if "bias" in p)
        bias_parts = [
            p["bias"]
            if "bias" in p
            else mx.zeros((p["weight"].shape[0],), dtype=bias_dtype)
            for p in projs
        ]
        fused_bias = mx.concatenate(bias_parts, axis=0)

    if isinstance(first, nn.Linear):
        w = mx.concatenate([p["weight"] for p in projs], axis=0)
        return _make_linear_direct(w, fused_bias)

    w = mx.concatenate([p["weight"] for p in projs], axis=0)
    scales = mx.concatenate([p["scales"] for p in projs], axis=0)
    has_q_biases = first.get("biases") is not None
    biases = (
        mx.concatenate([p["biases"] for p in projs], axis=0)
        if has_q_biases
        else None
    )

    if use_dual_path or use_teal:
        return DualPathQuantLinear(
            weight=w,
            scales=scales,
            biases=biases,
            bias=fused_bias,
            group_size=first.group_size,
            bits=first.bits,
            mode=first.mode,
            nax_crossover_k=nax_crossover_k,
            use_teal=use_teal,
            teal_threshold=teal_threshold,
            teal_metric=teal_metric,
        )
    return _make_quantized_linear_direct(
        weight=w,
        scales=scales,
        biases=biases,
        bias=fused_bias,
        group_size=first.group_size,
        bits=first.bits,
        mode=first.mode,
    )


# ---------------------------------------------------------------------------
# In-Place Model Upgrader
# ---------------------------------------------------------------------------

def upgrade_model_dual_path(
    model: nn.Module,
    nax_crossover_k: int | None = None,
    *,
    use_teal: bool = False,
    teal_thresholds: dict[str, float] | None = None,
    teal_metric: MetricKind = "rms",
    exclude_names: Sequence[str] = (),
    teal_exclude: Sequence[str] = ("lm_head", "embed_tokens"),
) -> nn.Module:
    """Convert all eligible `nn.QuantizedLinear` layers in `model` to `DualPathQuantLinear` in-place."""
    crossover = (
        int(nax_crossover_k)
        if nax_crossover_k is not None
        else detect_hardware().nax_crossover_k
    )
    thresholds = teal_thresholds or {}
    excl = set(exclude_names)
    t_excl = set(teal_exclude)

    def _is_excluded(path: str, leaf: str, names: set[str]) -> bool:
        return leaf in names or path in names or any(
            path.endswith(f".{n}") for n in names
        )

    def _upgrade_leaf(layer: nn.Module, path: str, leaf: str) -> nn.Module:
        if _is_excluded(path, leaf, excl):
            return layer
        allow_teal = use_teal and not _is_excluded(path, leaf, t_excl)
        tau = float(thresholds.get(path, thresholds.get(leaf, 0.0)))
        if isinstance(layer, DualPathQuantLinear):
            layer.nax_crossover_k = crossover
            if allow_teal:
                layer.enable_teal(tau, metric=teal_metric)
            return layer
        if isinstance(layer, nn.QuantizedLinear):
            return DualPathQuantLinear.from_quantized_linear(
                layer,
                nax_crossover_k=crossover,
                use_teal=allow_teal,
                teal_threshold=tau,
                teal_metric=teal_metric,
            )
        return layer

    def _walk(mod: nn.Module, prefix: str) -> None:
        for k, v in list(mod.children().items()):
            path = f"{prefix}.{k}" if prefix else k
            if isinstance(v, (nn.QuantizedLinear, DualPathQuantLinear)):
                setattr(mod, k, _upgrade_leaf(v, path, k))
            elif isinstance(v, nn.Module):
                _walk(v, path)
            elif isinstance(v, list):
                for idx, item in enumerate(v):
                    item_path = f"{path}.{idx}"
                    if isinstance(item, (nn.QuantizedLinear, DualPathQuantLinear)):
                        v[idx] = _upgrade_leaf(item, item_path, str(idx))
                    elif isinstance(item, nn.Module):
                        _walk(item, item_path)
            elif isinstance(v, dict):
                for dk, item in list(v.items()):
                    item_path = f"{path}.{dk}"
                    if isinstance(item, (nn.QuantizedLinear, DualPathQuantLinear)):
                        v[dk] = _upgrade_leaf(item, item_path, str(dk))
                    elif isinstance(item, nn.Module):
                        _walk(item, item_path)

    _walk(model, "")
    return model
