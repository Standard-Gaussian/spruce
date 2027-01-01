"""Primitive 2.4: Constant-Memory `B4` TTT-Titans Fast-Weight Prefill Hook.

Implements surprise-gated causal chunked Test-Time Training (Titans) residual
fast-weight MLP adapters attached strictly to the top upper decoder layers
(e.g., 3 upper layers -> exact `1.509 MB <= 3.0 MB` FP32 state, constant `O(1)`
across `8K -> 16K -> 32K+` contexts).

Key invariants:
- Strict `< trigger_min_tokens` (`8192` default) bypass & untouched-session
  fast-path: exact `0.0` delta and `0.0 ms` adapter overhead.
- Upper-layer-only backpropagation via MLX `mx.value_and_grad` strictly over
  `W_fast` ONLY (`h_lower` detached via `mx.stop_gradient`; all base weights frozen).
- Titans momentum + forget-decay update toward meta-learned `W_init`:
      m_k = beta * m_{k-1} - eta_eff * grad
      W_fast = (1 - alpha) * W_fast + alpha * W_init + m_k
  with strict L2 drift clamp `||W_fast - W_init||_2 <= max_fast_delta_norm`.
- Strict per-session isolation via `create_session` / `reset_session` guaranteeing
  zero cross-session contamination and bit-exact reset back to `W_init`.
"""

from __future__ import annotations

import inspect
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

import mlx.core as mx
import mlx.nn as nn

LayerWeights = tuple[mx.array, mx.array, mx.array, mx.array]


@dataclass
class TTTConfig:
    """Configuration for `B4` TTT-Titans upper-layer fast-weight prefill adaptation."""

    layer_indices: tuple[int, ...] = (25, 27, 29)
    d_model: int = 2560
    d_bottleneck: int = 128
    d_hidden: int = 256
    trigger_min_tokens: int = 8192
    chunk_size: int = 128
    context_overlap: int = 64
    fast_weight_dtype: str = "float32"
    max_fast_delta_norm: float = 2.0
    lr: float = 0.05
    momentum_beta: float = 0.9
    forget_alpha: float = 0.02
    surprise_scale: float = 1.5
    surprise_threshold: float = 0.0
    max_grad_norm: float = 1.0
    inner_steps_per_chunk: int = 1
    max_adapt_chunks: int | None = None
    output_scale_init: float = 0.25
    use_surprise_gate: bool = True
    use_chunk_gate_scaling: bool = True

    def __post_init__(self) -> None:
        self.layer_indices = tuple(int(i) for i in self.layer_indices)
        if not self.layer_indices:
            raise ValueError("layer_indices must be non-empty")
        if self.fast_weight_dtype != "float32":
            raise ValueError(
                f"TTT fast weights MUST be float32 to prevent FP16 underflow, got {self.fast_weight_dtype!r}"
            )
        if self.d_model < 1 or self.d_bottleneck < 1 or self.d_hidden < 1:
            raise ValueError("d_model, d_bottleneck, and d_hidden must be >= 1")
        if self.chunk_size < 2:
            raise ValueError(f"chunk_size must be >= 2, got {self.chunk_size}")
        if self.context_overlap < 0:
            raise ValueError(f"context_overlap must be >= 0, got {self.context_overlap}")
        if self.max_fast_delta_norm <= 0.0:
            raise ValueError(f"max_fast_delta_norm must be > 0, got {self.max_fast_delta_norm}")

    def expected_state_bytes(self) -> int:
        """Exact FP32 byte footprint for `(W_fast, M_fast)` across all adapted layers."""
        params_per_layer = (
            self.d_hidden * self.d_bottleneck
            + self.d_hidden
            + self.d_bottleneck * self.d_hidden
            + self.d_bottleneck
        )
        # W_fast + M_fast in FP32 (4 bytes/elem)
        return int(len(self.layer_indices) * params_per_layer * 4 * 2)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["layer_indices"] = list(self.layer_indices)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TTTConfig:
        kw = dict(data)
        kw["layer_indices"] = tuple(int(x) for x in kw["layer_indices"])
        return cls(**kw)


@dataclass
class TTTFastState:
    """Strictly FP32 per-session fast-weight state `(W_fast, M_fast)` + EMA surprise stats."""

    session_id: str
    W_fast: dict[int, LayerWeights]
    M_fast: dict[int, LayerWeights]
    ema_mu: float | None = None
    ema_var: float = 1.0
    _session_dirty: bool = False
    chunks_adapted: int = 0
    tokens_adapted: int = 0

    def __post_init__(self) -> None:
        self._assert_fp32()

    def _assert_fp32(self) -> None:
        for group_name, group in (("W_fast", self.W_fast), ("M_fast", self.M_fast)):
            for layer_idx, tensors in group.items():
                for arr in tensors:
                    if arr.dtype != mx.float32:
                        raise TypeError(
                            f"{group_name}[{layer_idx}] must be float32, got {arr.dtype}"
                        )

    @property
    def dirty(self) -> bool:
        return self._session_dirty

    def memory_bytes(self) -> int:
        """Return exact byte count of all FP32 `(W_fast, M_fast)` buffers in this session."""
        total = 0
        for group in (self.W_fast, self.M_fast):
            for tensors in group.values():
                for arr in tensors:
                    total += int(arr.nbytes)
        return total

    def memory_mb(self) -> float:
        return self.memory_bytes() / (1024.0 * 1024.0)


@dataclass
class TTTAdaptStats:
    """Structured telemetry returned by `TTTTitansController.adapt_prefill`."""

    session_id: str
    adapted: bool
    bypassed: bool
    seq_len: int
    trigger_min_tokens: int
    chunks_processed: int
    mean_surprise_nll: float
    max_surprise_nll: float
    mean_gate_weight: float
    fast_delta_norm: float
    layer_delta_norms: dict[int, float] = field(default_factory=dict)
    state_bytes: int = 0
    state_mb: float = 0.0
    adapt_time_ms: float = 0.0


def _l2_diff_norm(w_fast: LayerWeights, w_init: LayerWeights) -> mx.array:
    sq = mx.array(0.0, dtype=mx.float32)
    for fw, iw in zip(w_fast, w_init, strict=True):
        diff = fw - iw
        sq = sq + mx.sum(diff * diff)
    return mx.sqrt(sq + 1e-18)


def _clamp_layer_delta(
    w_fast: LayerWeights,
    w_init: LayerWeights,
    max_norm: float,
) -> LayerWeights:
    """Strictly clamp `||W_fast - W_init||_2 <= max_norm` for a single layer."""
    diff_norm = _l2_diff_norm(w_fast, w_init)
    # Apply tiny 1e-6 safety factor when scaling so float32 rounding never exceeds max_norm.
    target = max_norm * (1.0 - 1e-6)
    scale = mx.minimum(mx.array(1.0, dtype=mx.float32), target / mx.maximum(diff_norm, 1e-12))
    return tuple(iw + (fw - iw) * scale for fw, iw in zip(w_fast, w_init, strict=True))  # type: ignore[return-value]


class TTTTitansLayerAdapter(nn.Module):
    """Per-layer residual fast-weight MLP adapter with Titans momentum + forget decay.

    Forward formula:
        z = W_in(RMSNorm(h))
        delta = output_scale * W_out(MLP(z; W_fast) - MLP(z; W_init))
        h' = h + delta

    When `not dirty` and `not force_compute`, returns `hidden_states` untouched
    (exact `0.0` delta, `0.0 ms` compute). Even on chunk 0 when `W_fast == W_init`
    and `force_compute=True`, `delta == 0.0` bit-for-bit while `d(delta)/d(W_fast)`
    is immediately non-zero.
    """

    def __init__(self, config: TTTConfig, *, seed: int | None = None) -> None:
        super().__init__()
        self.d_model = int(config.d_model)
        self.d_bottleneck = int(config.d_bottleneck)
        self.d_hidden = int(config.d_hidden)
        self.max_fast_delta_norm = float(config.max_fast_delta_norm)
        self.lr = float(config.lr)
        self.momentum_beta = float(config.momentum_beta)
        self.forget_alpha = float(config.forget_alpha)

        key = mx.random.key(seed) if seed is not None else None

        def _randn(shape: tuple[int, ...], std: float) -> mx.array:
            nonlocal key
            if key is not None:
                key, sub = mx.random.split(key)
                return mx.random.normal(shape, dtype=mx.float32, key=sub) * std
            return mx.random.normal(shape, dtype=mx.float32) * std

        # Frozen slow projections
        self.norm = nn.RMSNorm(self.d_model, eps=1e-6)
        self.w_in = nn.Linear(self.d_model, self.d_bottleneck, bias=False)
        self.w_out = nn.Linear(self.d_bottleneck, self.d_model, bias=False)
        self.w_in.weight = _randn((self.d_bottleneck, self.d_model), 1.0 / math.sqrt(self.d_model))
        self.w_out.weight = _randn((self.d_model, self.d_bottleneck), 0.05)

        # Frozen slow meta-learned initialization `W_init` (strictly FP32)
        self.w1_init = _randn((self.d_hidden, self.d_bottleneck), 1.0 / math.sqrt(self.d_bottleneck))
        self.b1_init = mx.zeros((self.d_hidden,), dtype=mx.float32)
        self.w2_init = _randn((self.d_bottleneck, self.d_hidden), 1.0 / math.sqrt(self.d_hidden))
        self.b2_init = mx.zeros((self.d_bottleneck,), dtype=mx.float32)
        self.output_scale = mx.array(float(config.output_scale_init), dtype=mx.float32)

    def w_init_tuple(self) -> LayerWeights:
        return (self.w1_init, self.b1_init, self.w2_init, self.b2_init)

    def make_initial_fast_state(self) -> tuple[LayerWeights, LayerWeights]:
        """Return fresh independent FP32 `(W_fast, M_fast)` initialized to `(W_init, 0)`."""
        w_init = self.w_init_tuple()
        w_fast: LayerWeights = tuple(mx.array(w, dtype=mx.float32) for w in w_init)  # type: ignore[assignment]
        m_fast: LayerWeights = tuple(mx.zeros_like(w, dtype=mx.float32) for w in w_init)  # type: ignore[assignment]
        return w_fast, m_fast

    def delta_norm(self, w_fast: LayerWeights) -> float:
        val = _l2_diff_norm(w_fast, self.w_init_tuple())
        mx.eval(val)
        return float(val.item())

    def forward_with_fast_weights(
        self,
        hidden_states: mx.array,
        w_fast: LayerWeights,
        *,
        dirty: bool = True,
        force_compute: bool = False,
    ) -> mx.array:
        """Apply fast-weight residual MLP using caller-supplied session `w_fast`."""
        if not dirty and not force_compute:
            return hidden_states

        orig_dtype = hidden_states.dtype
        h = hidden_states.astype(mx.float32)
        z = self.w_in(self.norm(h))  # (..., d_bottleneck)

        w1, b1, w2, b2 = w_fast
        out_fast = nn.silu(z @ w1.T + b1) @ w2.T + b2
        out_base = nn.silu(z @ self.w1_init.T + self.b1_init) @ self.w2_init.T + self.b2_init
        delta = self.w_out(out_fast - out_base) * self.output_scale
        return hidden_states + delta.astype(orig_dtype)

    def compute_titans_update(
        self,
        w_fast: LayerWeights,
        m_fast: LayerWeights,
        grads: LayerWeights,
        *,
        lr_mult: float | mx.array = 1.0,
    ) -> tuple[LayerWeights, LayerWeights]:
        """Apply Titans momentum + forget-decay update toward `W_init` with strict L2 clamp."""
        w_init = self.w_init_tuple()
        eta = mx.array(self.lr, dtype=mx.float32) * lr_mult
        beta = mx.array(self.momentum_beta, dtype=mx.float32)
        alpha = mx.array(self.forget_alpha, dtype=mx.float32)
        one_minus_alpha = mx.array(1.0 - self.forget_alpha, dtype=mx.float32)

        new_m: list[mx.array] = []
        new_w: list[mx.array] = []
        for fw, mw, iw, g in zip(w_fast, m_fast, w_init, grads, strict=True):
            g_f32 = g.astype(mx.float32)
            m_k = beta * mw - eta * g_f32
            w_k = one_minus_alpha * fw + alpha * iw + m_k
            new_m.append(m_k)
            new_w.append(w_k)

        clamped_w = _clamp_layer_delta(tuple(new_w), w_init, self.max_fast_delta_norm)  # type: ignore[arg-type]
        return clamped_w, tuple(new_m)  # type: ignore[return-value]


@dataclass
class _ResolvedDecoder:
    embed_tokens: Any
    layers: list[Any]
    norm: Any | None
    lm_head: Callable[[mx.array], mx.array]


def resolve_mlx_decoder(model: Any) -> _ResolvedDecoder:
    """Resolve `(embed_tokens, layers, norm, lm_head)` across MLX decoder layouts."""
    backbone_candidates = [
        getattr(model, "model", None),
        getattr(getattr(model, "language_model", None), "model", None),
        model,
    ]
    backbone = None
    for cand in backbone_candidates:
        if cand is not None and hasattr(cand, "layers") and hasattr(cand, "embed_tokens"):
            backbone = cand
            break
    if backbone is None:
        raise AttributeError(
            f"Could not resolve `(embed_tokens, layers)` on model of type {type(model).__name__}"
        )

    lm_head_mod = getattr(model, "lm_head", None)
    if lm_head_mod is None and hasattr(model, "language_model"):
        lm_head_mod = getattr(model.language_model, "lm_head", None)

    if lm_head_mod is not None:
        lm_head_fn: Callable[[mx.array], mx.array] = lm_head_mod
    elif hasattr(backbone.embed_tokens, "as_linear"):
        lm_head_fn = backbone.embed_tokens.as_linear
    else:
        raise AttributeError(
            f"Could not resolve `lm_head` or tied `embed_tokens.as_linear` on {type(model).__name__}"
        )

    return _ResolvedDecoder(
        embed_tokens=backbone.embed_tokens,
        layers=list(backbone.layers),
        norm=getattr(backbone, "norm", None),
        lm_head=lm_head_fn,
    )


def _call_decoder_layer(
    layer: Any,
    h: mx.array,
    mask: mx.array | str | None,
    cache: Any | None,
) -> mx.array:
    """Invoke an MLX decoder layer robustly across `(x, mask, cache)` and `(x,)` signatures."""
    sig = getattr(layer, "_sg_ttt_call_arity", None)
    if sig is None:
        params = list(inspect.signature(layer.__call__).parameters.values())
        names = [p.name for p in params]
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
        sig = (len(params), "mask" in names, "cache" in names, has_varargs, has_varkw)
        try:
            setattr(layer, "_sg_ttt_call_arity", sig)
        except Exception:
            pass

    n_params, has_mask, has_cache, has_varargs, has_varkw = sig
    if has_mask and has_cache:
        out = layer(h, mask=mask, cache=cache)
    elif has_mask:
        out = layer(h, mask=mask)
    elif has_varargs or n_params >= 3:
        out = layer(h, mask, cache)
    elif n_params == 2:
        out = layer(h, mask)
    elif has_varkw:
        out = layer(h, mask=mask, cache=cache)
    else:
        out = layer(h)
    return out[0] if isinstance(out, tuple) else out


def _make_causal_mask(seq_len: int, dtype: mx.Dtype) -> mx.array | None:
    if seq_len <= 1:
        return None
    return nn.MultiHeadAttention.create_additive_causal_mask(seq_len).astype(dtype)


class TTTTitansController:
    """Controller managing `B4` TTT-Titans upper-layer fast-weight sessions & prefill adaptation."""

    def __init__(self, config: TTTConfig, *, seed: int = 20261222) -> None:
        self.config = config
        self.layer_indices = tuple(sorted(set(config.layer_indices)))
        self.adapters: dict[int, TTTTitansLayerAdapter] = {
            idx: TTTTitansLayerAdapter(config, seed=seed + idx * 97)
            for idx in self.layer_indices
        }
        self._sessions: dict[str, TTTFastState] = {}
        # Materialize slow meta-weights immediately so session clones are deterministic.
        slow_arrays: list[mx.array] = []
        for adapter in self.adapters.values():
            slow_arrays.extend(adapter.w_init_tuple())
            slow_arrays.append(adapter.w_in.weight)
            slow_arrays.append(adapter.w_out.weight)
            slow_arrays.append(adapter.output_scale)
        mx.eval(*slow_arrays)

    def create_session(self, session_id: str) -> TTTFastState:
        """Create a clean, isolated FP32 fast-weight session initialized to `W_init`."""
        w_fast_map: dict[int, LayerWeights] = {}
        m_fast_map: dict[int, LayerWeights] = {}
        to_eval: list[mx.array] = []
        for idx in self.layer_indices:
            wf, mf = self.adapters[idx].make_initial_fast_state()
            w_fast_map[idx] = wf
            m_fast_map[idx] = mf
            to_eval.extend(wf)
            to_eval.extend(mf)
        mx.eval(*to_eval)
        state = TTTFastState(
            session_id=session_id,
            W_fast=w_fast_map,
            M_fast=m_fast_map,
            ema_mu=None,
            ema_var=1.0,
            _session_dirty=False,
        )
        self._sessions[session_id] = state
        return state

    def get_session(self, session_id: str) -> TTTFastState:
        state = self._sessions.get(session_id)
        if state is None:
            state = self.create_session(session_id)
        return state

    def reset_session(self, session_id: str) -> TTTFastState:
        """Reset `session_id` bit-exactly back to `W_init`, zero momentum, and `dirty=False`."""
        return self.create_session(session_id)

    def delete_session(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    def list_sessions(self) -> list[str]:
        return list(self._sessions.keys())

    def layer_delta_norms(self, session_id: str) -> dict[int, float]:
        state = self.get_session(session_id)
        if not state.dirty:
            return {idx: 0.0 for idx in self.layer_indices}
        return {
            idx: self.adapters[idx].delta_norm(state.W_fast[idx])
            for idx in self.layer_indices
        }

    def fast_delta_norm(self, session_id: str) -> float:
        """Global L2 norm `||W_fast - W_init||_2` across all adapted layers for `session_id`."""
        norms = self.layer_delta_norms(session_id)
        return math.sqrt(sum(v * v for v in norms.values()))

    def apply_layer_hook(
        self,
        layer_idx: int,
        hidden_states: mx.array,
        *,
        session_id: str = "default",
    ) -> mx.array:
        """Apply adapted fast-weight residual at `layer_idx`, or bypass bit-identically if clean."""
        adapter = self.adapters.get(layer_idx)
        if adapter is None:
            return hidden_states
        state = self._sessions.get(session_id)
        if state is None or not state.dirty:
            return hidden_states
        return adapter.forward_with_fast_weights(
            hidden_states,
            state.W_fast[layer_idx],
            dirty=True,
            force_compute=False,
        )

    def forward_model(
        self,
        model: Any,
        input_ids: mx.array,
        *,
        session_id: str = "default",
        mask: mx.array | str | None = None,
        cache: list[Any] | None = None,
    ) -> mx.array:
        """Run forward pass through `model`, bypassing adapters with exact 0.0 delta if session is clean."""
        state = self._sessions.get(session_id)
        if state is None or not state.dirty:
            # Strict zero-overhead bit-exact bypass when untouched / < 8K.
            if cache is not None:
                return model(input_ids, cache=cache)
            return model(input_ids)

        dec = resolve_mlx_decoder(model)
        h = dec.embed_tokens(input_ids)
        seq_len = int(input_ids.shape[1])
        attn_mask = mask if mask is not None else _make_causal_mask(seq_len, h.dtype)

        for i, layer in enumerate(dec.layers):
            layer_cache = cache[i] if cache is not None else None
            h = _call_decoder_layer(layer, h, attn_mask, layer_cache)
            adapter = self.adapters.get(i)
            if adapter is not None:
                h = adapter.forward_with_fast_weights(
                    h,
                    state.W_fast[i],
                    dirty=True,
                    force_compute=False,
                )

        if dec.norm is not None:
            h = dec.norm(h)
        return dec.lm_head(h)

    def evaluate_nll(
        self,
        model: Any,
        input_ids: mx.array,
        *,
        session_id: str = "default",
    ) -> float:
        """Compute mean causal next-token NLL of `input_ids` `(B, T)` under `session_id`."""
        if input_ids.ndim == 1:
            input_ids = input_ids[None, :]
        logits = self.forward_model(model, input_ids, session_id=session_id)
        shift_logits = logits[:, :-1, :].astype(mx.float32)
        shift_labels = input_ids[:, 1:]
        loss = nn.losses.cross_entropy(shift_logits, shift_labels, reduction="mean")
        mx.eval(loss)
        return float(loss.item())

    def _clamp_global_delta(self, w_fast_map: dict[int, LayerWeights]) -> dict[int, LayerWeights]:
        """Enforce global `||W_fast - W_init||_2 <= max_fast_delta_norm` across all adapted layers."""
        max_norm = float(self.config.max_fast_delta_norm)
        sq = mx.array(0.0, dtype=mx.float32)
        for idx in self.layer_indices:
            for fw, iw in zip(w_fast_map[idx], self.adapters[idx].w_init_tuple(), strict=True):
                diff = fw - iw
                sq = sq + mx.sum(diff * diff)
        global_norm = mx.sqrt(sq + 1e-18)
        target = max_norm * (1.0 - 1e-6)
        scale = mx.minimum(mx.array(1.0, dtype=mx.float32), target / mx.maximum(global_norm, 1e-12))

        clamped: dict[int, LayerWeights] = {}
        for idx in self.layer_indices:
            w_init = self.adapters[idx].w_init_tuple()
            clamped[idx] = tuple(
                iw + (fw - iw) * scale for fw, iw in zip(w_fast_map[idx], w_init, strict=True)
            )  # type: ignore[assignment]
        return clamped

    def adapt_prefill(
        self,
        model: Any,
        input_ids: mx.array,
        *,
        session_id: str = "default",
        trigger_min_tokens: int | None = None,
        chunk_size: int | None = None,
        context_overlap: int | None = None,
        inner_steps_per_chunk: int | None = None,
        lr_mult: float = 1.0,
        reset_first: bool = True,
    ) -> TTTAdaptStats:
        """Causal chunked surprise-gated fast-weight adaptation over prefill `input_ids` `(B, T)`.

        - Strictly bypasses when `T < trigger_min_tokens` (exact `0.0` delta, `0.0 ms` compute).
        - Runs lower layers `0 .. min(layer_indices) - 1` outside the gradient graph
          (`mx.stop_gradient`), then differentiates via `mx.value_and_grad` strictly over
          `W_fast` ONLY across upper layers `min(layer_indices) .. L - 1`.
        - Updates `(W_fast, M_fast)` with Titans momentum + forget decay toward `W_init` and
          enforces `||W_fast - W_init||_2 <= max_fast_delta_norm`.
        """
        t0 = time.perf_counter()
        if input_ids.ndim == 1:
            input_ids = input_ids[None, :]
        elif input_ids.ndim != 2:
            raise ValueError(f"Expected 1D or 2D input_ids, got shape {input_ids.shape}")

        seq_len = int(input_ids.shape[1])
        min_tok = int(self.config.trigger_min_tokens if trigger_min_tokens is None else trigger_min_tokens)
        c_size = int(self.config.chunk_size if chunk_size is None else chunk_size)
        overlap = int(self.config.context_overlap if context_overlap is None else context_overlap)
        steps = int(self.config.inner_steps_per_chunk if inner_steps_per_chunk is None else inner_steps_per_chunk)

        state = self.reset_session(session_id) if reset_first else self.get_session(session_id)

        # Strict < 8K (trigger_min_tokens) bypass: exact 0.0 delta & 0.0 ms adapt compute.
        if seq_len < max(2, min_tok):
            return TTTAdaptStats(
                session_id=session_id,
                adapted=False,
                bypassed=True,
                seq_len=seq_len,
                trigger_min_tokens=min_tok,
                chunks_processed=0,
                mean_surprise_nll=0.0,
                max_surprise_nll=0.0,
                mean_gate_weight=0.0,
                fast_delta_norm=0.0 if not state.dirty else self.fast_delta_norm(session_id),
                layer_delta_norms=self.layer_delta_norms(session_id),
                state_bytes=state.memory_bytes(),
                state_mb=round(state.memory_mb(), 4),
                adapt_time_ms=0.0,
            )

        dec = resolve_mlx_decoder(model)
        num_layers = len(dec.layers)
        invalid = [idx for idx in self.layer_indices if idx < 0 or idx >= num_layers]
        if invalid:
            raise ValueError(
                f"Configured layer_indices {invalid} out of range for model with {num_layers} layers"
            )
        min_layer = self.layer_indices[0]
        lower_layers = dec.layers[:min_layer]
        upper_layers = dec.layers[min_layer:]

        starts = list(range(0, seq_len - 1, c_size))
        if self.config.max_adapt_chunks is not None:
            starts = starts[: int(self.config.max_adapt_chunks)]

        nll_history: list[float] = []
        gate_history: list[float] = []
        chunks_processed = 0

        for start in starts:
            end = min(seq_len, start + c_size)
            if end - start < 2:
                continue
            win_start = max(0, start - overlap)
            win_ids = input_ids[:, win_start:end]
            win_len = int(win_ids.shape[1])
            chunk_offset = start - win_start
            pred_start = max(0, chunk_offset - 1)
            shift_labels = win_ids[:, pred_start + 1 :]
            if int(shift_labels.size) == 0:
                continue

            # 1) Lower-layer forward pass (`0 .. min_layer - 1`) strictly outside grad graph.
            h_lower = dec.embed_tokens(win_ids)
            attn_mask = _make_causal_mask(win_len, h_lower.dtype)
            for layer in lower_layers:
                h_lower = _call_decoder_layer(layer, h_lower, attn_mask, None)
            h_lower = mx.stop_gradient(h_lower)
            mx.eval(h_lower)

            # 2) Upper-layer `mx.value_and_grad` strictly over `W_fast` ONLY.
            for _ in range(steps):
                ema_mu_prev = state.ema_mu
                ema_var_prev = state.ema_var

                def _upper_loss(
                    fast_weights: dict[int, LayerWeights],
                ) -> tuple[mx.array, tuple[mx.array, mx.array, mx.array, mx.array]]:
                    h = h_lower
                    for rel_i, layer in enumerate(upper_layers):
                        abs_i = min_layer + rel_i
                        h = _call_decoder_layer(layer, h, attn_mask, None)
                        adapter = self.adapters.get(abs_i)
                        if adapter is not None:
                            h = adapter.forward_with_fast_weights(
                                h,
                                fast_weights[abs_i],
                                dirty=True,
                                force_compute=True,
                            )
                    if dec.norm is not None:
                        h = dec.norm(h)
                    logits = dec.lm_head(h)
                    shift_logits = logits[:, pred_start:-1, :].astype(mx.float32)
                    tok_nll = nn.losses.cross_entropy(shift_logits, shift_labels, reduction="none")

                    s_det = mx.stop_gradient(tok_nll)
                    c_mean = mx.mean(s_det)
                    c_var = (
                        mx.var(s_det)
                        if int(s_det.size) > 1
                        else mx.array(1.0, dtype=mx.float32)
                    )
                    if ema_mu_prev is None:
                        mu = c_mean
                        var = mx.maximum(mx.array(0.05, dtype=mx.float32), c_var)
                    else:
                        mu = 0.8 * ema_mu_prev + 0.2 * c_mean
                        var = mx.maximum(
                            mx.array(0.05, dtype=mx.float32),
                            0.8 * ema_var_prev + 0.2 * c_var,
                        )
                    sigma = mx.sqrt(var)
                    if self.config.use_surprise_gate:
                        z_t = (s_det - mu) / (sigma + 0.25)
                        w_t = mx.sigmoid(
                            self.config.surprise_scale * (z_t - self.config.surprise_threshold)
                        )
                    else:
                        w_t = mx.ones_like(s_det)
                    mean_w = mx.mean(w_t)
                    weighted_loss = mx.sum(w_t * tok_nll) / (mx.sum(w_t) + 1e-6)
                    return weighted_loss, (c_mean, mu, var, mean_w)

                (loss_val, (c_mean_arr, mu_arr, var_arr, mean_w_arr)), grads = mx.value_and_grad(
                    _upper_loss, argnums=0
                )(state.W_fast)

                # Global fast-gradient norm clipping across all adapted layers.
                if self.config.max_grad_norm > 0.0:
                    g_sq = mx.array(0.0, dtype=mx.float32)
                    for idx in self.layer_indices:
                        for g in grads[idx]:
                            g_sq = g_sq + mx.sum(g * g)
                    g_norm = mx.sqrt(g_sq + 1e-12)
                    clip = mx.minimum(
                        mx.array(1.0, dtype=mx.float32),
                        self.config.max_grad_norm / (g_norm + 1e-8),
                    )
                    clipped_grads: dict[int, LayerWeights] = {
                        idx: tuple(g * clip for g in grads[idx])  # type: ignore[misc]
                        for idx in self.layer_indices
                    }
                else:
                    clipped_grads = grads

                eff_mult: float | mx.array = (
                    mean_w_arr * float(lr_mult)
                    if (self.config.use_surprise_gate and self.config.use_chunk_gate_scaling)
                    else float(lr_mult)
                )

                next_w_map: dict[int, LayerWeights] = {}
                next_m_map: dict[int, LayerWeights] = {}
                for idx in self.layer_indices:
                    nw, nm = self.adapters[idx].compute_titans_update(
                        state.W_fast[idx],
                        state.M_fast[idx],
                        clipped_grads[idx],
                        lr_mult=eff_mult,
                    )
                    next_w_map[idx] = nw
                    next_m_map[idx] = nm

                next_w_map = self._clamp_global_delta(next_w_map)

                # Materialize per chunk so MLX graph memory stays strictly O(1) across 8K->32K!
                eval_list: list[mx.array] = [loss_val, c_mean_arr, mu_arr, var_arr, mean_w_arr]
                for idx in self.layer_indices:
                    eval_list.extend(next_w_map[idx])
                    eval_list.extend(next_m_map[idx])
                mx.eval(*eval_list)

                state.W_fast = next_w_map
                state.M_fast = next_m_map
                state.ema_mu = float(mu_arr.item())
                state.ema_var = float(var_arr.item())
                state._session_dirty = True

                nll_history.append(float(c_mean_arr.item()))
                gate_history.append(float(mean_w_arr.item()))

            chunks_processed += 1

        state.chunks_adapted += chunks_processed
        state.tokens_adapted += seq_len
        layer_norms = self.layer_delta_norms(session_id)
        total_norm = math.sqrt(sum(v * v for v in layer_norms.values()))
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return TTTAdaptStats(
            session_id=session_id,
            adapted=chunks_processed > 0,
            bypassed=False,
            seq_len=seq_len,
            trigger_min_tokens=min_tok,
            chunks_processed=chunks_processed,
            mean_surprise_nll=round(sum(nll_history) / max(1, len(nll_history)), 4),
            max_surprise_nll=round(max(nll_history) if nll_history else 0.0, 4),
            mean_gate_weight=round(sum(gate_history) / max(1, len(gate_history)), 4),
            fast_delta_norm=round(total_norm, 6),
            layer_delta_norms={k: round(v, 6) for k, v in layer_norms.items()},
            state_bytes=state.memory_bytes(),
            state_mb=round(state.memory_mb(), 4),
            adapt_time_ms=elapsed_ms,
        )


__all__ = [
    "LayerWeights",
    "TTTAdaptStats",
    "TTTConfig",
    "TTTFastState",
    "TTTTitansController",
    "TTTTitansLayerAdapter",
    "resolve_mlx_decoder",
]
