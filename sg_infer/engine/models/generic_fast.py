"""Generic decoder optimizer & non-intrusive hidden-state capture for Qwen3 / Qwen3.5 / Llama / Gemma4.

Provides:
  - `optimize_generic_decoder(model, use_dual_path=True, use_teal=False, teal_sparsity=0.40)`:
      * Fuses bias-free compatible `(q_proj, k_proj, v_proj)` -> single `qkv_proj`.
      * Fuses `(mlp.gate_proj, mlp.up_proj)` -> single `gate_up_proj` + `fused_swiglu`
        (or `geglu` for Gemma-family GeGLU MLPs).
      * Upgrades quantized linears to `DualPathQuantLinear` (M5 NAX + optional TEAL).
  - `HiddenStateTapModel(model, tap_layers)`:
      * Non-intrusive wrapper returning `(logits, taps)` for MTP / EAGLE-3 / DFlash
        speculative drafters without mutating model parameter trees.
"""

from __future__ import annotations

import inspect
from collections.abc import Sequence
from typing import Any

import mlx.core as mx
from mlx import nn
from mlx_lm.models.activations import swiglu as _mlx_swiglu
from mlx_lm.models.base import scaled_dot_product_attention

from sg_infer.engine.kernels.metal_ops import fused_sigmoid_mul
from sg_infer.engine.models.dual_path import (
    can_fuse_linears,
    concat_linear_layers,
    upgrade_model_dual_path,
)
from sg_infer.engine.models.muse_glimmer_fast import (
    FastMuseGlimmerModel,
    optimize_muse_glimmer,
)


class FusedSwiGLUMLP(nn.Module):
    """Fused gate_up projection + bit-exact compiled SwiGLU + down_proj."""

    def __init__(self, gate_up_proj: nn.Module, down_proj: nn.Module):
        super().__init__()
        self.gate_up_proj = gate_up_proj
        self.down_proj = down_proj

    def __call__(self, x: mx.array) -> mx.array:
        gate, up = mx.split(self.gate_up_proj(x), 2, axis=-1)
        return self.down_proj(_mlx_swiglu(gate, up))


class FusedGeGLUMLP(nn.Module):
    """Fused gate_up projection + GeGLU (for Gemma-family decoders) + down_proj."""

    def __init__(self, gate_up_proj: nn.Module, down_proj: nn.Module):
        super().__init__()
        self.gate_up_proj = gate_up_proj
        self.down_proj = down_proj

    def __call__(self, x: mx.array) -> mx.array:
        gate_up = self.gate_up_proj(x)
        gate, up = mx.split(gate_up, 2, axis=-1)
        return self.down_proj(nn.gelu_approx(gate) * up)


class FusedQKVAttention(nn.Module):
    """Drop-in fused-QKV attention supporting Qwen3, Qwen3.5 (gated Q), Llama, and standard Gemma."""

    def __init__(
        self,
        *,
        qkv_proj: nn.Module,
        o_proj: nn.Module,
        q_dim: int,
        k_dim: int,
        v_dim: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        scale: float,
        rope: nn.Module | None,
        q_norm: nn.Module | None = None,
        k_norm: nn.Module | None = None,
        v_norm: nn.Module | None = None,
        has_q_gate: bool = False,
        extra_attrs: dict[str, Any] | None = None,
    ):
        super().__init__()
        self.qkv_proj = qkv_proj
        self.o_proj = o_proj
        self.q_dim = int(q_dim)
        self.k_dim = int(k_dim)
        self.v_dim = int(v_dim)
        self.n_heads = int(n_heads)
        self.n_kv_heads = int(n_kv_heads)
        self.num_attention_heads = self.n_heads
        self.num_key_value_heads = self.n_kv_heads
        self.head_dim = int(head_dim)
        self.scale = float(scale)
        self.has_q_gate = bool(has_q_gate)

        if rope is not None:
            self.rope = rope
        if q_norm is not None:
            self.q_norm = q_norm
        if k_norm is not None:
            self.k_norm = k_norm
        if v_norm is not None:
            self.v_norm = v_norm

        if extra_attrs:
            for k, v in extra_attrs.items():
                if not hasattr(self, k):
                    setattr(self, k, v)

    def __call__(
        self,
        x: mx.array,
        mask: Any = None,
        cache: Any = None,
    ) -> mx.array:
        B, L, _ = x.shape
        qkv = self.qkv_proj(x)
        q_raw, k_raw, v_raw = mx.split(
            qkv, [self.q_dim, self.q_dim + self.k_dim], axis=-1
        )

        gate: mx.array | None = None
        if self.has_q_gate:
            queries, gate = mx.split(
                q_raw.reshape(B, L, self.n_heads, -1), 2, axis=-1
            )
            gate = gate.reshape(B, L, -1)
        else:
            queries = q_raw.reshape(B, L, self.n_heads, self.head_dim)

        keys = k_raw.reshape(B, L, self.n_kv_heads, self.head_dim)
        values = v_raw.reshape(B, L, self.n_kv_heads, self.head_dim)

        if "q_norm" in self:
            queries = self.q_norm(queries)
        if "k_norm" in self:
            keys = self.k_norm(keys)
        if "v_norm" in self:
            values = self.v_norm(values)

        queries = queries.transpose(0, 2, 1, 3)
        keys = keys.transpose(0, 2, 1, 3)
        values = values.transpose(0, 2, 1, 3)

        if "rope" in self:
            if cache is not None:
                queries = self.rope(queries, offset=cache.offset)
                keys = self.rope(keys, offset=cache.offset)
            else:
                queries = self.rope(queries)
                keys = self.rope(keys)

        if cache is not None:
            keys, values = cache.update_and_fetch(keys, values)

        output = scaled_dot_product_attention(
            queries, keys, values, cache=cache, scale=self.scale, mask=mask
        )
        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)

        if gate is not None:
            output = fused_sigmoid_mul(output, gate)
        return self.o_proj(output)


def _is_geglu_mlp(model: nn.Module, mlp: nn.Module) -> bool:
    model_type = str(getattr(model, "model_type", "")).lower()
    mlp_mod = type(mlp).__module__.lower()
    if "gemma" in model_type or "gemma" in mlp_mod:
        return True
    args = getattr(model, "args", None)
    act = str(getattr(args, "hidden_activation", "")).lower() if args else ""
    return "gelu" in act


def _try_fuse_attention(
    attn: nn.Module,
    *,
    use_dual_path: bool,
    nax_crossover_k: int | None,
    use_teal: bool,
    qkv_threshold: float,
) -> nn.Module:
    if isinstance(attn, FusedQKVAttention):
        return attn
    if not all(hasattr(attn, name) for name in ("q_proj", "k_proj", "v_proj", "o_proj")):
        return attn
    # Skip Gemma4 shared-KV or k_eq_v layers cleanly
    if not getattr(attn, "has_kv", True) or getattr(attn, "use_k_eq_v", False):
        return attn
    # Skip models with custom attention output gating (like Muse Glimmer's separate gate_proj)
    if hasattr(attn, "gate_proj"):
        return attn
    # Skip non-standard Attention.__call__ signatures (e.g., Gemma4's shared_kv/offset 3-tuple)
    sig_params = set(inspect.signature(attn.__call__).parameters.keys())
    if not sig_params.issubset({"x", "inputs", "mask", "cache"}):
        return attn

    projs = [attn.q_proj, attn.k_proj, attn.v_proj]
    if not can_fuse_linears(projs, require_no_bias=True):
        return attn

    n_heads = getattr(attn, "n_heads", getattr(attn, "num_attention_heads", None))
    n_kv_heads = getattr(
        attn, "n_kv_heads", getattr(attn, "num_key_value_heads", None)
    )
    if n_heads is None or n_kv_heads is None:
        return attn

    q_dim = int(attn.q_proj["weight"].shape[0])
    k_dim = int(attn.k_proj["weight"].shape[0])
    v_dim = int(attn.v_proj["weight"].shape[0])
    head_dim = getattr(attn, "head_dim", None)
    if head_dim is None:
        head_dim = k_dim // int(n_kv_heads)
    head_dim = int(head_dim)

    has_q_gate = q_dim == 2 * int(n_heads) * head_dim
    if not has_q_gate and q_dim != int(n_heads) * head_dim:
        return attn
    if k_dim != int(n_kv_heads) * head_dim or v_dim != int(n_kv_heads) * head_dim:
        return attn

    qkv_proj = concat_linear_layers(
        projs,
        use_dual_path=use_dual_path,
        nax_crossover_k=nax_crossover_k,
        use_teal=use_teal,
        teal_threshold=qkv_threshold,
    )

    extra_attrs: dict[str, Any] = {}
    for attr in ("layer_type", "is_sliding", "layer_idx"):
        if hasattr(attn, attr):
            extra_attrs[attr] = getattr(attn, attr)

    return FusedQKVAttention(
        qkv_proj=qkv_proj,
        o_proj=attn.o_proj,
        q_dim=q_dim,
        k_dim=k_dim,
        v_dim=v_dim,
        n_heads=int(n_heads),
        n_kv_heads=int(n_kv_heads),
        head_dim=head_dim,
        scale=float(getattr(attn, "scale", head_dim**-0.5)),
        rope=getattr(attn, "rope", None),
        q_norm=getattr(attn, "q_norm", None),
        k_norm=getattr(attn, "k_norm", None),
        v_norm=getattr(attn, "v_norm", None),
        has_q_gate=has_q_gate,
        extra_attrs=extra_attrs,
    )


def _try_fuse_mlp(
    model: nn.Module,
    mlp: nn.Module,
    *,
    use_dual_path: bool,
    nax_crossover_k: int | None,
    use_teal: bool,
    gate_up_threshold: float,
) -> nn.Module:
    if isinstance(mlp, (FusedSwiGLUMLP, FusedGeGLUMLP)):
        return mlp
    # Skip MoE blocks (they have switch_glu / experts / router)
    if any(hasattr(mlp, attr) for attr in ("switch_glu", "experts", "gate")):
        return mlp
    if not all(hasattr(mlp, name) for name in ("gate_proj", "up_proj", "down_proj")):
        return mlp

    projs = [mlp.gate_proj, mlp.up_proj]
    if not can_fuse_linears(projs, require_no_bias=False):
        return mlp

    gate_up_proj = concat_linear_layers(
        projs,
        use_dual_path=use_dual_path,
        nax_crossover_k=nax_crossover_k,
        use_teal=use_teal,
        teal_threshold=gate_up_threshold,
    )
    if _is_geglu_mlp(model, mlp):
        return FusedGeGLUMLP(gate_up_proj=gate_up_proj, down_proj=mlp.down_proj)
    return FusedSwiGLUMLP(gate_up_proj=gate_up_proj, down_proj=mlp.down_proj)


def optimize_generic_decoder(
    model: nn.Module,
    use_dual_path: bool = True,
    use_teal: bool = False,
    teal_sparsity: float = 0.40,
    *,
    use_dual_path_nax: bool | None = None,
    nax_crossover_k: int | None = None,
    teal_thresholds: dict[str, float] | None = None,
) -> nn.Module:
    """Optimize a Qwen3 / Qwen3.5 / Llama / Gemma4 (or MuseGlimmer) decoder in-place.

    - Fuses compatible bias-free `(q_proj, k_proj, v_proj)` into a single `qkv_proj`.
    - Fuses `(mlp.gate_proj, mlp.up_proj)` into `gate_up_proj` + `fused_swiglu` (or GeGLU).
    - Upgrades quantized linear layers to `DualPathQuantLinear` (M5 NAX + optional TEAL).
    """
    if use_dual_path_nax is not None:
        use_dual_path = bool(use_dual_path_nax)
    if (
        getattr(model, "model_type", None) == "muse_glimmer"
        and not isinstance(model, FastMuseGlimmerModel)
    ):
        return optimize_muse_glimmer(
            model,
            use_dual_path=use_dual_path,
            use_teal=use_teal,
            nax_crossover_k=nax_crossover_k,
            teal_thresholds=teal_thresholds,
        )

    tmap = teal_thresholds or {}
    layers = getattr(model, "layers", None)
    if layers is not None:
        for i, layer in enumerate(layers):
            prefix = f"model.layers.{i}"
            if hasattr(layer, "self_attn"):
                layer.self_attn = _try_fuse_attention(
                    layer.self_attn,
                    use_dual_path=use_dual_path,
                    nax_crossover_k=nax_crossover_k,
                    use_teal=use_teal,
                    qkv_threshold=float(tmap.get(f"{prefix}.self_attn.qkv_proj", 0.0)),
                )
            if hasattr(layer, "mlp"):
                layer.mlp = _try_fuse_mlp(
                    model,
                    layer.mlp,
                    use_dual_path=use_dual_path,
                    nax_crossover_k=nax_crossover_k,
                    use_teal=use_teal,
                    gate_up_threshold=float(tmap.get(f"{prefix}.mlp.gate_up_proj", 0.0)),
                )

    if use_dual_path or use_teal:
        upgrade_model_dual_path(
            model,
            nax_crossover_k=nax_crossover_k,
            use_teal=use_teal,
            teal_thresholds=teal_thresholds,
        )

    if use_teal:
        model._teal_target_sparsity = float(teal_sparsity)

    return model


# ---------------------------------------------------------------------------
# Non-Intrusive Hidden-State Capture Wrapper (MTP / EAGLE-3 / DFlash)
# ---------------------------------------------------------------------------

class _ActiveTapProxy:
    """Transient per-call callable proxy capturing a decoder layer's output."""

    __slots__ = ("_keys", "_layer", "_taps")

    def __init__(
        self,
        layer: nn.Module,
        taps: dict[int, mx.array],
        keys: list[int],
    ):
        self._layer = layer
        self._taps = taps
        self._keys = keys

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        out = self._layer(*args, **kwargs)
        hidden = out[0] if isinstance(out, tuple) else out
        for k in self._keys:
            self._taps[k] = hidden
        return out

    def __getattr__(self, name: str) -> Any:
        return getattr(self._layer, name)


class HiddenStateTapModel(nn.Module):
    """Non-intrusive hidden-state tap wrapper returning `(logits, taps)`.

    Works with any decoder exposing `.layers` (Qwen3, Qwen3.5, Llama, Gemma4,
    Muse Glimmer, FastMuseGlimmerModel) without mutating parameter trees.
    """

    def __init__(self, model: nn.Module, tap_layers: Sequence[int]):
        super().__init__()
        self.model = model
        self.tap_layers = tuple(int(i) for i in tap_layers)

        layers = getattr(model, "layers", None)
        if layers is None:
            raise ValueError("Wrapped model must expose a `.layers` attribute")
        n_layers = len(layers)
        for idx in self.tap_layers:
            norm_idx = idx if idx >= 0 else n_layers + idx
            if not (0 <= norm_idx < n_layers):
                raise IndexError(
                    f"tap_layers index {idx} out of range for model with {n_layers} layers"
                )

    def __getattr__(self, key: str) -> Any:
        if (value := self.get(key, None)) is not None:
            return value
        inner = self.get("model", None)
        if inner is not None and hasattr(inner, key):
            return getattr(inner, key)
        return super().__getattr__(key)

    def __call__(
        self, inputs: mx.array, cache: Any = None, **kwargs: Any
    ) -> tuple[mx.array, dict[int, mx.array]]:
        if isinstance(self.model, FastMuseGlimmerModel):
            return self.model(
                inputs, cache=cache, capture_layers=self.tap_layers, **kwargs
            )

        layers = self.model.layers
        n_layers = len(layers)
        tap_map: dict[int, list[int]] = {}
        for orig_idx in self.tap_layers:
            norm_idx = orig_idx if orig_idx >= 0 else n_layers + orig_idx
            tap_map.setdefault(norm_idx, []).append(orig_idx)

        taps: dict[int, mx.array] = {}
        saved: list[tuple[int, Any]] = []
        try:
            for norm_idx, keys in tap_map.items():
                orig_layer = layers[norm_idx]
                saved.append((norm_idx, orig_layer))
                layers[norm_idx] = _ActiveTapProxy(orig_layer, taps, keys)
            logits = self.model(inputs, cache=cache, **kwargs)
        finally:
            for norm_idx, orig_layer in saved:
                layers[norm_idx] = orig_layer

        return logits, taps
