"""Fused Apple Silicon M5-optimized Muse Glimmer decoder.

Optimizations over stock `mlx_lm.models.muse_glimmer.Model` with exact numerical parity:
  1. Load-time `CenteredRMSNorm` weight folding: `w_eff = 1.0 + weight` (eliminates
     208 vector additions/token across 52 layers).
  2. Load-time quantized & FP weight concatenation:
     - Attention: `(q_proj, k_proj, v_proj, gate_proj)` -> single `qkvg_proj`
     - MLP: `(gate_proj, up_proj)` -> single `gate_up_proj`
     Preserving exact `QuantizedLinear` scales & biases concatenation along output axis 0.
  3. Fused Metal kernels: `fused_norm_add_norm`, `fused_qk_norm_scale`, `fused_swiglu`,
     and `fused_sigmoid_mul` — eliminating >830 kernel launches/token on 52L Glimmer.
  4. Native hidden-state capture via `capture_layers: tuple[int, ...] | None` for
     DFlash-2 / MTP speculative drafters with zero overhead when unused.
  5. Optional Dual-Path M5 NAX (`mx.qqmm`) and TEAL activation-sparse 4-bit GEMV.
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx
from mlx import nn
from mlx_lm.models.base import create_attention_mask, scaled_dot_product_attention
from mlx_lm.models.cache import KVCache, RotatingKVCache

from sg_infer.engine.kernels.metal_ops import (
    fused_norm_add_norm,
    fused_qk_norm_scale,
    fused_sigmoid_mul,
    fused_swiglu,
)
from sg_infer.engine.kernels.screened_head import ScreenedLMHead
from sg_infer.engine.models.dual_path import (
    DualPathQuantLinear,
    can_fuse_linears,
    concat_linear_layers,
    upgrade_model_dual_path,
)


def _fold_centered_weight(norm_module: nn.Module) -> mx.array:
    w = norm_module.weight
    return (1.0 + w).astype(w.dtype)


def _maybe_upgrade_linear(
    layer: nn.Module,
    *,
    use_dual_path: bool,
    nax_crossover_k: int | None,
    use_teal: bool,
    teal_threshold: float,
) -> nn.Module:
    if isinstance(layer, DualPathQuantLinear):
        if nax_crossover_k is not None:
            layer.nax_crossover_k = nax_crossover_k
        if use_teal:
            layer.enable_teal(teal_threshold)
        return layer
    if isinstance(layer, nn.QuantizedLinear) and (use_dual_path or use_teal):
        return DualPathQuantLinear.from_quantized_linear(
            layer,
            nax_crossover_k=nax_crossover_k,
            use_teal=use_teal,
            teal_threshold=teal_threshold,
        )
    return layer


class FastMuseGlimmerAttention(nn.Module):
    """Muse Glimmer attention with fused QKVG projection, QK-norm+scale, and sigmoid gate."""

    def __init__(
        self,
        *,
        qkvg_proj: nn.Module | None,
        o_proj: nn.Module,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        scale: float,
        qk_scale_factor: float,
        eps: float,
        layer_type: str,
        is_sliding: bool,
        use_rope: bool,
        rope: nn.Module | None,
        fallback_projs: tuple[nn.Module, nn.Module, nn.Module, nn.Module] | None = None,
    ):
        super().__init__()
        self.n_heads = int(n_heads)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.q_dim = self.n_heads * self.head_dim
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.scale = float(scale)
        self.qk_scale_factor = float(qk_scale_factor)
        self.eps = float(eps)
        self.layer_type = layer_type
        self.is_sliding = bool(is_sliding)
        self.use_rope = bool(use_rope)

        self._fused_qkvg = qkvg_proj is not None
        if qkvg_proj is not None:
            self.qkvg_proj = qkvg_proj
        elif fallback_projs is not None:
            self.q_proj, self.k_proj, self.v_proj, self.gate_proj = fallback_projs
        else:
            raise ValueError("Either qkvg_proj or fallback_projs must be provided")

        self.o_proj = o_proj
        if rope is not None:
            self.rope = rope

    @classmethod
    def from_stock(
        cls,
        stock_attn: nn.Module,
        *,
        use_dual_path: bool = True,
        nax_crossover_k: int | None = None,
        use_teal: bool = False,
        qkvg_threshold: float = 0.0,
        o_threshold: float = 0.0,
    ) -> FastMuseGlimmerAttention:
        projs = [
            stock_attn.q_proj,
            stock_attn.k_proj,
            stock_attn.v_proj,
            stock_attn.gate_proj,
        ]
        if can_fuse_linears(projs, require_no_bias=False):
            qkvg_proj = concat_linear_layers(
                projs,
                use_dual_path=use_dual_path,
                nax_crossover_k=nax_crossover_k,
                use_teal=use_teal,
                teal_threshold=qkvg_threshold,
            )
            fallback = None
        else:
            qkvg_proj = None
            fallback = tuple(
                _maybe_upgrade_linear(
                    p,
                    use_dual_path=use_dual_path,
                    nax_crossover_k=nax_crossover_k,
                    use_teal=use_teal,
                    teal_threshold=qkvg_threshold,
                )
                for p in projs
            )

        o_proj = _maybe_upgrade_linear(
            stock_attn.o_proj,
            use_dual_path=use_dual_path,
            nax_crossover_k=nax_crossover_k,
            use_teal=use_teal,
            teal_threshold=o_threshold,
        )

        return cls(
            qkvg_proj=qkvg_proj,
            o_proj=o_proj,
            n_heads=stock_attn.n_heads,
            n_kv_heads=stock_attn.n_kv_heads,
            head_dim=stock_attn.head_dim,
            scale=stock_attn.scale,
            qk_scale_factor=stock_attn.qk_scale_factor,
            eps=stock_attn.eps,
            layer_type=stock_attn.layer_type,
            is_sliding=stock_attn.is_sliding,
            use_rope=stock_attn.use_rope,
            rope=getattr(stock_attn, "rope", None),
            fallback_projs=fallback,
        )

    def __call__(
        self, x: mx.array, mask: Any = None, cache: Any = None
    ) -> mx.array:
        B, L, _ = x.shape

        if self._fused_qkvg:
            qkvg = self.qkvg_proj(x)
            q_raw, k_raw, v_raw, gate = mx.split(
                qkvg,
                [
                    self.q_dim,
                    self.q_dim + self.kv_dim,
                    self.q_dim + 2 * self.kv_dim,
                ],
                axis=-1,
            )
        else:
            q_raw = self.q_proj(x)
            k_raw = self.k_proj(x)
            v_raw = self.v_proj(x)
            gate = self.gate_proj(x)

        q = q_raw.reshape(B, L, self.n_heads, self.head_dim)
        k = k_raw.reshape(B, L, self.n_kv_heads, self.head_dim)
        v = v_raw.reshape(B, L, self.n_kv_heads, self.head_dim)

        q, k = fused_qk_norm_scale(q, k, self.qk_scale_factor, self.eps)

        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)

        if self.use_rope:
            offset = cache.offset if cache is not None else 0
            q = self.rope(q, offset=offset)
            k = self.rope(k, offset=offset)

        if cache is not None:
            k, v = cache.update_and_fetch(k, v)

        out = scaled_dot_product_attention(
            q, k, v, cache=cache, scale=self.scale, mask=mask
        )
        out = out.transpose(0, 2, 1, 3).reshape(B, L, -1)
        out = fused_sigmoid_mul(out, gate)
        return self.o_proj(out)


class FastMuseGlimmerMLP(nn.Module):
    """Muse Glimmer MLP with fused gate_up projection and fused SwiGLU Metal kernel."""

    def __init__(
        self,
        *,
        gate_up_proj: nn.Module | None,
        down_proj: nn.Module,
        fallback_projs: tuple[nn.Module, nn.Module] | None = None,
    ):
        super().__init__()
        self._fused_gate_up = gate_up_proj is not None
        if gate_up_proj is not None:
            self.gate_up_proj = gate_up_proj
        elif fallback_projs is not None:
            self.gate_proj, self.up_proj = fallback_projs
        else:
            raise ValueError("Either gate_up_proj or fallback_projs must be provided")
        self.down_proj = down_proj

    @classmethod
    def from_stock(
        cls,
        stock_mlp: nn.Module,
        *,
        use_dual_path: bool = True,
        nax_crossover_k: int | None = None,
        use_teal: bool = False,
        gate_up_threshold: float = 0.0,
        down_threshold: float = 0.0,
    ) -> FastMuseGlimmerMLP:
        projs = [stock_mlp.gate_proj, stock_mlp.up_proj]
        if can_fuse_linears(projs, require_no_bias=False):
            gate_up_proj = concat_linear_layers(
                projs,
                use_dual_path=use_dual_path,
                nax_crossover_k=nax_crossover_k,
                use_teal=use_teal,
                teal_threshold=gate_up_threshold,
            )
            fallback = None
        else:
            gate_up_proj = None
            fallback = (
                _maybe_upgrade_linear(
                    stock_mlp.gate_proj,
                    use_dual_path=use_dual_path,
                    nax_crossover_k=nax_crossover_k,
                    use_teal=use_teal,
                    teal_threshold=gate_up_threshold,
                ),
                _maybe_upgrade_linear(
                    stock_mlp.up_proj,
                    use_dual_path=use_dual_path,
                    nax_crossover_k=nax_crossover_k,
                    use_teal=use_teal,
                    teal_threshold=gate_up_threshold,
                ),
            )

        down_proj = _maybe_upgrade_linear(
            stock_mlp.down_proj,
            use_dual_path=use_dual_path,
            nax_crossover_k=nax_crossover_k,
            use_teal=use_teal,
            teal_threshold=down_threshold,
        )
        return cls(
            gate_up_proj=gate_up_proj,
            down_proj=down_proj,
            fallback_projs=fallback,
        )

    def __call__(self, x: mx.array) -> mx.array:
        if self._fused_gate_up:
            return self.down_proj(fused_swiglu(self.gate_up_proj(x)))
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class FastMuseGlimmerDecoderLayer(nn.Module):
    """Muse Glimmer decoder block with folded CenteredRMSNorm weights and fused_norm_add_norm."""

    def __init__(
        self,
        *,
        self_attn: FastMuseGlimmerAttention,
        mlp: FastMuseGlimmerMLP,
        input_w_eff: mx.array,
        post_attn_w_eff: mx.array,
        pre_ff_w_eff: mx.array,
        post_ff_w_eff: mx.array,
        rms_norm_eps: float,
        post_norm_eps: float,
    ):
        super().__init__()
        self.self_attn = self_attn
        self.mlp = mlp
        self.input_w_eff = input_w_eff
        self.post_attn_w_eff = post_attn_w_eff
        self.pre_ff_w_eff = pre_ff_w_eff
        self.post_ff_w_eff = post_ff_w_eff
        self.rms_norm_eps = float(rms_norm_eps)
        self.post_norm_eps = float(post_norm_eps)

    @classmethod
    def from_stock(
        cls,
        stock_layer: nn.Module,
        *,
        layer_idx: int = 0,
        use_dual_path: bool = True,
        nax_crossover_k: int | None = None,
        use_teal: bool = False,
        teal_thresholds: dict[str, float] | None = None,
    ) -> FastMuseGlimmerDecoderLayer:
        tmap = teal_thresholds or {}
        prefix = f"model.layers.{layer_idx}"
        attn = FastMuseGlimmerAttention.from_stock(
            stock_layer.self_attn,
            use_dual_path=use_dual_path,
            nax_crossover_k=nax_crossover_k,
            use_teal=use_teal,
            qkvg_threshold=float(tmap.get(f"{prefix}.self_attn.qkvg_proj", 0.0)),
            o_threshold=float(tmap.get(f"{prefix}.self_attn.o_proj", 0.0)),
        )
        mlp = FastMuseGlimmerMLP.from_stock(
            stock_layer.mlp,
            use_dual_path=use_dual_path,
            nax_crossover_k=nax_crossover_k,
            use_teal=use_teal,
            gate_up_threshold=float(tmap.get(f"{prefix}.mlp.gate_up_proj", 0.0)),
            down_threshold=float(tmap.get(f"{prefix}.mlp.down_proj", 0.0)),
        )
        return cls(
            self_attn=attn,
            mlp=mlp,
            input_w_eff=_fold_centered_weight(stock_layer.input_layernorm),
            post_attn_w_eff=_fold_centered_weight(
                stock_layer.post_attention_layernorm
            ),
            pre_ff_w_eff=_fold_centered_weight(
                stock_layer.pre_feedforward_layernorm
            ),
            post_ff_w_eff=_fold_centered_weight(
                stock_layer.post_feedforward_layernorm
            ),
            rms_norm_eps=stock_layer.input_layernorm.eps,
            post_norm_eps=stock_layer.post_attention_layernorm.eps,
        )

    def forward_fused(
        self,
        stream: mx.array,
        h_norm: mx.array,
        next_pre_w: mx.array | None,
        next_pre_eps: float,
        mask: Any = None,
        cache: Any = None,
    ) -> tuple[mx.array, mx.array]:
        """Execute layer with cross-boundary fused_norm_add_norm."""
        attn_out = self.self_attn(h_norm, mask=mask, cache=cache)
        stream, mlp_in = fused_norm_add_norm(
            attn_out,
            stream,
            self.post_attn_w_eff,
            self.pre_ff_w_eff,
            self.post_norm_eps,
            self.rms_norm_eps,
        )
        mlp_out = self.mlp(mlp_in)
        stream, next_normed = fused_norm_add_norm(
            mlp_out,
            stream,
            self.post_ff_w_eff,
            next_pre_w,
            self.post_norm_eps,
            next_pre_eps,
        )
        return stream, next_normed

    def __call__(
        self, x: mx.array, mask: Any = None, cache: Any = None
    ) -> mx.array:
        """Standalone layer call (exact parity with stock DecoderLayer)."""
        h_norm = mx.fast.rms_norm(x, self.input_w_eff, self.rms_norm_eps)
        attn_out = self.self_attn(h_norm, mask=mask, cache=cache)
        stream, mlp_in = fused_norm_add_norm(
            attn_out,
            x,
            self.post_attn_w_eff,
            self.pre_ff_w_eff,
            self.post_norm_eps,
            self.rms_norm_eps,
        )
        mlp_out = self.mlp(mlp_in)
        return stream + mx.fast.rms_norm(
            mlp_out, self.post_ff_w_eff, self.post_norm_eps
        )


class FastMuseGlimmerBackbone(nn.Module):
    """Fused Muse Glimmer backbone carrying (stream, pre_normed) across layer boundaries."""

    def __init__(
        self,
        *,
        args: Any,
        embed_tokens: nn.Module,
        embed_eps: float,
        layers: list[FastMuseGlimmerDecoderLayer],
        norm: nn.RMSNorm,
        window: int,
    ):
        super().__init__()
        self.args = args
        self.embed_tokens = embed_tokens
        self.embed_eps = float(embed_eps)
        self.layers = layers
        self.norm = norm
        self.window = int(window)

    def _masks(self, h: mx.array, cache: list[Any]) -> list[Any]:
        made: dict[str, Any] = {}
        out: list[Any] = []
        for layer, c in zip(self.layers, cache):
            t = layer.self_attn.layer_type
            if t not in made:
                if t == "sliding_attention":
                    made[t] = create_attention_mask(h, c, window_size=self.window)
                else:
                    made[t] = create_attention_mask(h, c)
            out.append(made[t])
        return out

    def __call__(
        self,
        inputs: mx.array,
        cache: list[Any] | None = None,
        capture_layers: tuple[int, ...] | None = None,
    ) -> tuple[mx.array, dict[int, mx.array]]:
        stream = self.embed_tokens(inputs)
        stream = mx.fast.rms_norm(stream, None, self.embed_eps)

        n_layers = len(self.layers)
        if cache is None:
            cache = [None] * n_layers

        captured: dict[int, mx.array] = {}
        capture_map: dict[int, list[int]] = {}
        if capture_layers is not None:
            for orig_idx in capture_layers:
                norm_idx = orig_idx if orig_idx >= 0 else n_layers + orig_idx
                if not (0 <= norm_idx < n_layers):
                    raise IndexError(
                        f"capture_layers index {orig_idx} out of range for {n_layers} layers"
                    )
                capture_map.setdefault(norm_idx, []).append(orig_idx)

        if n_layers == 0:
            return self.norm(stream), captured

        masks = self._masks(stream, cache)
        h_norm = mx.fast.rms_norm(
            stream, self.layers[0].input_w_eff, self.layers[0].rms_norm_eps
        )

        for i, (layer, c, mask) in enumerate(zip(self.layers, cache, masks)):
            if i + 1 < n_layers:
                next_layer = self.layers[i + 1]
                next_w = next_layer.input_w_eff
                next_eps = next_layer.rms_norm_eps
            else:
                next_w = self.norm.weight
                next_eps = self.norm.eps

            stream, h_norm = layer.forward_fused(
                stream, h_norm, next_w, next_eps, mask=mask, cache=c
            )
            if i in capture_map:
                for orig_idx in capture_map[i]:
                    captured[orig_idx] = stream

        return h_norm, captured


class FastMuseGlimmerModel(nn.Module):
    """Drop-in fast Muse Glimmer model with fused Metal kernels and hidden-state capture."""

    def __init__(
        self,
        *,
        args: Any,
        backbone: FastMuseGlimmerBackbone,
        lm_head: nn.Module | None = None,
    ):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = backbone
        self.tie_word_embeddings = bool(args.tie_word_embeddings)
        if not self.tie_word_embeddings and lm_head is not None:
            self.lm_head = lm_head

    @classmethod
    def from_stock(
        cls,
        stock_model: nn.Module,
        *,
        use_dual_path: bool = True,
        use_teal: bool = False,
        nax_crossover_k: int | None = None,
        teal_thresholds: dict[str, float] | None = None,
        use_screened_lm_head: bool = False,
        screened_proxy_group_size: int = 64,
        screened_top_k: int = 2,
    ) -> FastMuseGlimmerModel:
        inner = stock_model.model
        fast_layers = [
            FastMuseGlimmerDecoderLayer.from_stock(
                layer,
                layer_idx=i,
                use_dual_path=use_dual_path,
                nax_crossover_k=nax_crossover_k,
                use_teal=use_teal,
                teal_thresholds=teal_thresholds,
            )
            for i, layer in enumerate(inner.layers)
        ]
        backbone = FastMuseGlimmerBackbone(
            args=stock_model.args,
            embed_tokens=inner.embed_tokens,
            embed_eps=inner.embed_eps,
            layers=fast_layers,
            norm=inner.norm,
            window=inner.window,
        )
        lm_head = None
        if not stock_model.tie_word_embeddings:
            # Keep TEAL disabled on lm_head to preserve exact top-k logit fidelity
            lm_head = _maybe_upgrade_linear(
                stock_model.lm_head,
                use_dual_path=use_dual_path,
                nax_crossover_k=nax_crossover_k,
                use_teal=False,
                teal_threshold=0.0,
            )
            if use_screened_lm_head:
                lm_head = ScreenedLMHead.from_linear(
                    lm_head,
                    proxy_group_size=screened_proxy_group_size,
                    screen_top_k=screened_top_k,
                )
        return cls(args=stock_model.args, backbone=backbone, lm_head=lm_head)

    def _project_logits(self, out: mx.array) -> mx.array:
        if self.tie_word_embeddings:
            out = self.model.embed_tokens.as_linear(out)
        else:
            out = self.lm_head(out)
        out = out * self.args.output_multiplier
        cap = self.args.final_logit_softcapping
        if cap is not None and cap > 0:
            out = mx.tanh(out / cap) * cap
        return out

    def forward_with_taps(
        self,
        inputs: mx.array,
        cache: Any = None,
        tap_layer_indices: list[int] | tuple[int, ...] | None = None,
    ) -> tuple[mx.array, mx.array, list[mx.array]]:
        """Adapter matching `sg_infer.engine.speculative.verifier.forward_target` contract."""
        indices = tuple(tap_layer_indices) if tap_layer_indices else ()
        hidden, captured = self.model(inputs, cache=cache, capture_layers=indices)
        logits = self._project_logits(hidden)
        taps = [captured[i] for i in indices]
        return logits, hidden, taps

    def forward_with_hidden(self, inputs: mx.array, cache: Any = None) -> tuple[mx.array, mx.array]:
        hidden, _ = self.model(inputs, cache=cache, capture_layers=None)
        return self._project_logits(hidden), hidden

    def __call__(
        self,
        inputs: mx.array,
        cache: list[Any] | None = None,
        capture_layers: tuple[int, ...] | None = None,
    ) -> mx.array | tuple[mx.array, dict[int, mx.array]]:
        out, captured = self.model(
            inputs, cache=cache, capture_layers=capture_layers
        )
        if self.tie_word_embeddings:
            out = self.model.embed_tokens.as_linear(out)
        else:
            out = self.lm_head(out)
        out = out * self.args.output_multiplier
        cap = self.args.final_logit_softcapping
        if cap is not None and cap > 0:
            logits = mx.tanh(out / cap) * cap
        else:
            logits = out

        if capture_layers is not None:
            return logits, captured
        return logits

    @property
    def layers(self) -> list[FastMuseGlimmerDecoderLayer]:
        return self.model.layers

    @property
    def head_dim(self) -> int:
        return self.args.head_dim

    @property
    def n_kv_heads(self) -> int:
        return self.args.num_key_value_heads

    def make_cache(self) -> list[Any]:
        caches = []
        for lt in self.args.layer_types:
            if lt == "sliding_attention":
                caches.append(
                    RotatingKVCache(max_size=self.args.sliding_window, keep=0)
                )
            else:
                caches.append(KVCache())
        return caches


def optimize_muse_glimmer(
    stock_model: nn.Module,
    use_dual_path: bool = True,
    use_teal: bool = False,
    *,
    nax_crossover_k: int | None = None,
    teal_thresholds: dict[str, float] | None = None,
    use_screened_lm_head: bool = False,
    screened_proxy_group_size: int = 64,
    screened_top_k: int = 2,
) -> FastMuseGlimmerModel:
    """Transform a stock `mlx_lm.models.muse_glimmer.Model` into `FastMuseGlimmerModel`."""
    if isinstance(stock_model, FastMuseGlimmerModel):
        has_screened = isinstance(getattr(stock_model, "lm_head", None), ScreenedLMHead)
        if use_dual_path or use_teal:
            upgrade_model_dual_path(
                stock_model,
                nax_crossover_k=nax_crossover_k,
                use_teal=use_teal,
                teal_thresholds=teal_thresholds,
                exclude_names=("lm_head",) if has_screened else (),
            )
        if (
            use_screened_lm_head
            and not stock_model.tie_word_embeddings
            and hasattr(stock_model, "lm_head")
            and not isinstance(stock_model.lm_head, ScreenedLMHead)
        ):
            stock_model.lm_head = ScreenedLMHead.from_linear(
                stock_model.lm_head,
                proxy_group_size=screened_proxy_group_size,
                screen_top_k=screened_top_k,
            )
        return stock_model
    return FastMuseGlimmerModel.from_stock(
        stock_model,
        use_dual_path=use_dual_path,
        use_teal=use_teal,
        nax_crossover_k=nax_crossover_k,
        teal_thresholds=teal_thresholds,
        use_screened_lm_head=use_screened_lm_head,
        screened_proxy_group_size=screened_proxy_group_size,
        screened_top_k=screened_top_k,
    )
