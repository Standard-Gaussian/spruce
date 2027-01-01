"""Exact speculative verification (greedy + Leviathan rejection sampling) and M5 Pro ridge control.

100% Apple Silicon MLX native — zero CUDA, zero PyTorch.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import mlx.core as mx
import mlx.nn as nn

from sg_infer.config import DEFAULT_RIDGE_PROFILE_PATH
from sg_infer.types import DraftProposal, RollbackCacheProtocol

# ---------------------------------------------------------------------------
# Unified KV-cache & model backbone helpers
# ---------------------------------------------------------------------------


def cache_offset(cache: Any) -> int:
    """Return current sequence offset for either a single RollbackCacheProtocol or list[KVCache]."""
    if cache is None:
        return 0
    if isinstance(cache, (list, tuple)):
        for c in cache:
            if c is not None:
                return int(getattr(c, "offset", c.size() if hasattr(c, "size") else 0))
        return 0
    return int(getattr(cache, "offset", cache.size() if hasattr(cache, "size") else 0))


def trim_cache(cache: Any, num_tokens: int) -> int:
    """Roll back `num_tokens` entries from any RollbackCacheProtocol or mlx_lm cache list."""
    if cache is None or num_tokens <= 0:
        return 0
    if isinstance(cache, (list, tuple)):
        trimmed = 0
        for c in cache:
            if c is None:
                continue
            if hasattr(c, "is_trimmable") and not c.is_trimmable():
                raise RuntimeError(f"Cache layer {type(c).__name__} is not trimmable for speculative rollback")
            if hasattr(c, "trim"):
                trimmed = int(c.trim(num_tokens))
        return trimmed
    if hasattr(cache, "is_trimmable") and not cache.is_trimmable():
        raise RuntimeError(f"Cache {type(cache).__name__} is not trimmable for speculative rollback")
    if hasattr(cache, "trim"):
        return int(cache.trim(num_tokens))
    if isinstance(cache, RollbackCacheProtocol):
        return int(cache.trim(num_tokens))
    raise TypeError(f"Unsupported cache object for rollback: {type(cache).__name__}")


def make_cache_for_model(model: Any) -> Any:
    """Create a trimmable KV cache compatible with `model`."""
    if hasattr(model, "make_cache"):
        return model.make_cache()
    try:
        from mlx_lm.models.cache import KVCache, make_prompt_cache

        if hasattr(model, "layers"):
            return make_prompt_cache(model)
        inner = getattr(model, "model", None)
        if inner is not None and hasattr(inner, "layers"):
            return [KVCache() for _ in range(len(inner.layers))]
    except Exception:
        pass
    return None


def extract_embed_tokens(model: Any) -> Any:
    """Locate token embedding module on an mlx_lm or custom MLX causal LM."""
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "embed_tokens"):
        return inner.embed_tokens
    if hasattr(model, "embed_tokens"):
        return model.embed_tokens
    raise ValueError(f"Could not locate embed_tokens on {type(model).__name__}")


def apply_lm_head(model: Any, hidden: mx.array) -> mx.array:
    """Project normalized hidden states [B, L, D] to vocab logits [B, L, V]."""
    args = getattr(model, "args", None)
    if args is not None and getattr(args, "tie_word_embeddings", False):
        emb = extract_embed_tokens(model)
        if hasattr(emb, "as_linear"):
            return emb.as_linear(hidden)
        return hidden @ emb.weight.T
    lm_head = getattr(model, "lm_head", None)
    if lm_head is not None:
        return lm_head(hidden)
    emb = extract_embed_tokens(model)
    if hasattr(emb, "as_linear"):
        return emb.as_linear(hidden)
    return hidden @ emb.weight.T


def _create_causal_mask(h: mx.array, cache_layer: Any) -> Any:
    try:
        from mlx_lm.models.base import create_attention_mask

        return create_attention_mask(h, cache_layer)
    except Exception:
        seq_len = int(h.shape[1])
        if seq_len <= 1:
            return None
        if cache_layer is not None and hasattr(cache_layer, "make_mask"):
            return cache_layer.make_mask(N=seq_len)
        return "causal"


def forward_target(
    model: Any,
    input_ids: mx.array,
    cache: Any = None,
    *,
    return_hidden: bool = False,
    tap_layer_indices: Sequence[int] | None = None,
) -> tuple[mx.array, mx.array | None, list[mx.array] | None]:
    """Run target model forward pass, optionally capturing final hidden states & intermediate taps.

    Fast path: when `return_hidden=False` and `tap_layer_indices is None`, delegates directly
    to `model(input_ids, cache=cache)` with zero overhead.
    """
    want_taps = tap_layer_indices is not None and len(tap_layer_indices) > 0
    if not return_hidden and not want_taps:
        return model(input_ids, cache=cache), None, None

    if want_taps and hasattr(model, "forward_with_taps"):
        return model.forward_with_taps(input_ids, cache=cache, tap_layer_indices=tap_layer_indices)

    if not want_taps and hasattr(model, "forward_with_hidden"):
        logits, hidden = model.forward_with_hidden(input_ids, cache=cache)
        return logits, hidden, None

    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "layers") and hasattr(inner, "embed_tokens"):
        if not want_taps:
            hidden = inner(input_ids, cache=cache)
            logits = apply_lm_head(model, hidden)
            return logits, hidden, None

        layers = inner.layers
        num_layers = len(layers)
        norm_indices = {idx % num_layers for idx in tap_layer_indices} if tap_layer_indices else set()
        ordered_indices = [idx % num_layers for idx in (tap_layer_indices or [])]

        h = inner.embed_tokens(input_ids)
        layer_caches = cache if isinstance(cache, (list, tuple)) else [cache] * num_layers
        mask = _create_causal_mask(h, layer_caches[0] if layer_caches else None)

        captured: dict[int, mx.array] = {}
        for idx, (layer, c) in enumerate(zip(layers, layer_caches)):
            h = layer(h, mask, c)
            if idx in norm_indices:
                captured[idx] = h
        if hasattr(inner, "norm") and inner.norm is not None:
            h = inner.norm(h)
        logits = apply_lm_head(model, h)
        taps = [captured[i] for i in ordered_indices]
        return logits, h if return_hidden else None, taps

    # Fallback for arbitrary nn.Module without standard backbone
    logits = model(input_ids, cache=cache)
    return logits, None, None


# ---------------------------------------------------------------------------
# Exact sampling & probability utilities (100% MLX float32)
# ---------------------------------------------------------------------------


def apply_logit_mask(logits: mx.array, mask: mx.array | None) -> mx.array:
    """Apply either a boolean allowed-token mask or additive float mask to 1D/ND logits."""
    if mask is None:
        return logits
    if mask.dtype == mx.bool_:
        masked = mx.where(mask, logits, mx.array(-mx.inf, dtype=logits.dtype))
        # Guard against all-False mask
        any_valid = mx.any(mask, axis=-1, keepdims=True)
        return mx.where(any_valid, masked, logits)
    masked = logits + mask.astype(logits.dtype)
    all_neg_inf = mx.all(mx.isneginf(masked), axis=-1, keepdims=True)
    return mx.where(all_neg_inf, logits, masked)


def _apply_top_p_probs(probs: mx.array, top_p: float) -> mx.array:
    """Apply exact nucleus (top-p) truncation and renormalization on float32 probability vector(s)."""
    if top_p >= 1.0 or top_p <= 0.0:
        return probs
    # Sort ascending, then reverse to descending (MLX argsort is ascending)
    sorted_indices = mx.argsort(probs, axis=-1)[..., ::-1]
    sorted_probs = mx.take_along_axis(probs, sorted_indices, axis=-1)
    cum_probs = mx.cumsum(sorted_probs, axis=-1)
    # Keep token if cumulative prob *before* this token < top_p (always keep rank-0 token)
    shifted_cum = cum_probs - sorted_probs
    keep_sorted = shifted_cum < top_p
    # Guarantee rank-0 is always kept
    if probs.ndim == 1:
        keep_sorted = mx.concatenate([mx.array([True]), keep_sorted[1:]], axis=0)
    else:
        ones = mx.ones(probs.shape[:-1] + (1,), dtype=mx.bool_)
        keep_sorted = mx.concatenate([ones, keep_sorted[..., 1:]], axis=-1)
    filtered_sorted = mx.where(keep_sorted, sorted_probs, mx.zeros_like(sorted_probs))
    # Scatter back into original vocab order
    inv_indices = mx.argsort(sorted_indices, axis=-1)
    filtered = mx.take_along_axis(filtered_sorted, inv_indices, axis=-1)
    total = mx.sum(filtered, axis=-1, keepdims=True)
    return filtered / mx.maximum(total, 1e-30)


def logits_to_probs(
    logits: mx.array,
    *,
    temp: float = 1.0,
    top_p: float = 1.0,
    mask: mx.array | None = None,
) -> mx.array:
    """Convert raw logits to normalized float32 probability distribution."""
    f_logits = logits.astype(mx.float32)
    if mask is not None:
        f_logits = apply_logit_mask(f_logits, mask)
    if temp <= 0.0:
        # One-hot at argmax
        idx = mx.argmax(f_logits, axis=-1, keepdims=True)
        vocab = f_logits.shape[-1]
        return (mx.arange(vocab) == idx).astype(mx.float32)
    scaled = f_logits / float(temp)
    probs = mx.softmax(scaled, axis=-1)
    if 0.0 < top_p < 1.0:
        probs = _apply_top_p_probs(probs, top_p)
    return probs


def sample_from_probs(probs: mx.array) -> int:
    """Exact categorical draw from a 1D float32 probability vector (zero-prob tokens never drawn)."""
    p = probs.astype(mx.float32)
    p = mx.maximum(p, 0.0)
    total = mx.sum(p)
    p = p / mx.maximum(total, 1e-30)
    log_p = mx.where(p > 0.0, mx.log(mx.maximum(p, 1e-38)), mx.array(-mx.inf, dtype=mx.float32))
    return int(mx.random.categorical(log_p).item())


# ---------------------------------------------------------------------------
# Hardware-aware M5 Pro Ridge Adaptive Speculation Controller
# ---------------------------------------------------------------------------


_DEFAULT_M5_PRO_LATENCY_RATIOS: dict[int, float] = {
    1: 1.000,
    2: 1.000,
    4: 1.080,
    8: 1.123,
    12: 1.173,
    16: 1.194,
    24: 1.433,
    32: 1.464,
    64: 1.833,
    128: 3.078,
}


class RidgeAdaptiveController:
    """Dynamically tunes speculative draft length K* in [0, K_max] using M5 Pro ridge telemetry.

    Combines:
    1. Empirical M5 Pro verify-latency ridge profile from `results/m5_pro_ridge.json`
       (`spec_ridge_k = 16` where M=1..16 stays ~1.19x of M=1 before jumping to 1.43x at M=24).
    2. Exponential moving average of token acceptance rate alpha_hat.
    3. Observed draft vs verify timings (supporting both autoregressive linear-in-K drafters
       and O(1) parallel block/suffix drafters).

    Automatically throttles down to K* = 0 when drafting + verification overhead exceeds
    expected accepted-token savings, eliminating speculative regressions on Apple Silicon.
    """

    def __init__(
        self,
        *,
        max_k: int = 16,
        ridge_profile_path: Path | str | None = DEFAULT_RIDGE_PROFILE_PATH,
        respect_ridge_cap: bool = True,
        ema_decay: float = 0.70,
        initial_alpha: float = 0.65,
        initial_k: int | None = None,
        speedup_margin: float = 0.02,
        probe_interval: int = 16,
        parallel_draft: bool = False,
    ) -> None:
        self.spec_ridge_k = 16
        self._ratio_table: dict[int, float] = dict(_DEFAULT_M5_PRO_LATENCY_RATIOS)
        self._load_ridge_profile(ridge_profile_path)

        eff_max = min(int(max_k), self.spec_ridge_k) if respect_ridge_cap else int(max_k)
        self.max_k = max(0, eff_max)
        self.ema_decay = float(ema_decay)
        self.alpha_ema = float(initial_alpha)
        self.speedup_margin = float(speedup_margin)
        self.probe_interval = int(probe_interval)
        self.parallel_draft = bool(parallel_draft)

        # Observed timing estimators (normalized relative to baseline M=1 verify time)
        self._verify_1_ms: float | None = None
        self._verify_scale_ema: float = 1.0  # empirical calibration factor on top of ridge curve
        self._draft_per_tok_ratio: float = 0.04 if not parallel_draft else 0.002
        self._draft_fixed_ratio: float = 0.01 if parallel_draft else 0.0
        self._seen_draft_timing: bool = False
        self._observations: int = 0
        self._zero_streak: int = 0

        self._initial_k = (
            min(max(0, int(initial_k)), self.max_k)
            if initial_k is not None
            else min(4, self.max_k)
        )
        self.current_k = self._initial_k

    def _load_ridge_profile(self, path: Path | str | None) -> None:
        if path is None:
            return
        p = Path(path)
        if not p.exists():
            return
        try:
            data = json.loads(p.read_text())
        except Exception:
            return
        if "recommended_spec_ridge_k" in data:
            self.spec_ridge_k = max(1, int(data["recommended_spec_ridge_k"]))
        sweeps = data.get("sweeps", [])
        if sweeps:
            grouped: dict[int, list[float]] = {}
            for row in sweeps:
                k_tok = row.get("k_tokens")
                ratio = row.get("latency_ratio_vs_k1")
                if k_tok is not None and ratio is not None:
                    grouped.setdefault(int(k_tok), []).append(float(ratio))
            if grouped:
                table: dict[int, float] = {}
                for k_tok, vals in sorted(grouped.items()):
                    # Enforce monotone lower bound >= 1.0 for k >= 1 to keep optimization stable
                    table[k_tok] = max(1.0, sum(vals) / len(vals))
                table[1] = 1.0
                self._ratio_table = table

    def prior_verify_ratio(self, m_tokens: int) -> float:
        """Interpolate measured M5 Pro latency_ratio_vs_k1 at verify batch size M = K + 1."""
        if m_tokens <= 1:
            return 1.0
        keys = sorted(self._ratio_table.keys())
        if m_tokens <= keys[0]:
            return self._ratio_table[keys[0]]
        if m_tokens >= keys[-1]:
            # Linear extrapolation beyond largest profiled K
            k_hi = keys[-1]
            k_prev = keys[-2] if len(keys) >= 2 else 1
            slope = (self._ratio_table[k_hi] - self._ratio_table[k_prev]) / max(1, k_hi - k_prev)
            return self._ratio_table[k_hi] + slope * (m_tokens - k_hi)
        for i in range(len(keys) - 1):
            lo, hi = keys[i], keys[i + 1]
            if lo <= m_tokens <= hi:
                if hi == lo:
                    return self._ratio_table[lo]
                t = (m_tokens - lo) / (hi - lo)
                return self._ratio_table[lo] * (1.0 - t) + self._ratio_table[hi] * t
        return 1.0

    def verify_cost_ratio(self, m_tokens: int) -> float:
        """Calibrated verify step cost relative to single-token decode (M=1)."""
        if m_tokens <= 1:
            return 1.0
        prior = self.prior_verify_ratio(m_tokens)
        # Scale excess over 1.0 by observed runtime calibration factor
        return 1.0 + max(0.0, (prior - 1.0) * self._verify_scale_ema)

    def _draft_cost_ratio(self, k: int, *, parallel_draft: bool | None = None) -> float:
        if k <= 0:
            return 0.0
        is_parallel = self.parallel_draft if parallel_draft is None else parallel_draft
        if is_parallel:
            return self._draft_fixed_ratio + 0.001 * k
        return self._draft_fixed_ratio + k * self._draft_per_tok_ratio

    @staticmethod
    def expected_tokens(k: int, alpha: float) -> float:
        """Leviathan et al. exact expected tokens emitted per verification pass."""
        if k <= 0:
            return 1.0
        a = min(max(float(alpha), 0.0), 1.0)
        if a >= 0.9999:
            return float(k + 1)
        return (1.0 - (a ** (k + 1))) / (1.0 - a)

    def expected_speedup(
        self,
        k: int,
        *,
        alpha: float | None = None,
        parallel_draft: bool | None = None,
    ) -> float:
        """Predicted throughput multiplier vs plain K=0 autoregressive decode."""
        if k <= 0:
            return 1.0
        a = self.alpha_ema if alpha is None else float(alpha)
        et = self.expected_tokens(k, a)
        cost = self.verify_cost_ratio(k + 1) + self._draft_cost_ratio(k, parallel_draft=parallel_draft)
        return et / max(cost, 1e-6)

    def _compute_optimal_k(self, *, parallel_draft: bool | None = None) -> int:
        if self.max_k <= 0:
            return 0
        if self._observations == 0:
            return self._initial_k
        best_k = 0
        best_speedup = 1.0 + self.speedup_margin
        for k in range(1, self.max_k + 1):
            sp = self.expected_speedup(k, parallel_draft=parallel_draft)
            if sp > best_speedup:
                best_speedup = sp
                best_k = k
        return best_k

    def next_k(self, *, parallel_draft: bool | None = None) -> int:
        """Select optimal draft block length K* in [0, max_k] for the next decode step."""
        opt_k = self._compute_optimal_k(parallel_draft=parallel_draft)
        if opt_k == 0:
            self._zero_streak += 1
            if self.probe_interval > 0 and self._zero_streak >= self.probe_interval and self.max_k > 0:
                self._zero_streak = 0
                self.current_k = min(2, self.max_k)
                return self.current_k
            self.current_k = 0
            return 0
        self._zero_streak = 0
        self.current_k = opt_k
        return opt_k

    def observe(
        self,
        num_drafted: int,
        num_accepted: int,
        *,
        verify_time_ms: float = 0.0,
        draft_time_ms: float = 0.0,
        parallel_draft: bool | None = None,
    ) -> int:
        """Update acceptance EMA and timing model after a verification step."""
        d = self.ema_decay
        self._observations += 1

        # 1. Update verify baseline T_verify(1) and empirical ridge scale
        if verify_time_ms > 0.0:
            m = num_drafted + 1
            prior_r = self.prior_verify_ratio(m)
            if m == 1:
                if self._verify_1_ms is None:
                    self._verify_1_ms = float(verify_time_ms)
                else:
                    self._verify_1_ms = d * self._verify_1_ms + (1.0 - d) * float(verify_time_ms)
            else:
                est_v1 = float(verify_time_ms) / max(prior_r, 1.0)
                if self._verify_1_ms is None:
                    self._verify_1_ms = est_v1
                else:
                    obs_ratio = float(verify_time_ms) / max(self._verify_1_ms, 1e-6)
                    if prior_r > 1.01:
                        emp_scale = max(0.25, min(4.0, (obs_ratio - 1.0) / (prior_r - 1.0)))
                        self._verify_scale_ema = 0.85 * self._verify_scale_ema + 0.15 * emp_scale
                    # Slowly drift baseline estimate so regime shifts (longer KV cache) are tracked
                    self._verify_1_ms = 0.90 * self._verify_1_ms + 0.10 * est_v1

        # 2. Update acceptance rate EMA and draft cost ratio EMA
        if num_drafted > 0:
            step_alpha = max(0.0, min(1.0, float(num_accepted) / float(num_drafted)))
            if self._observations == 1:
                self.alpha_ema = 0.5 * self.alpha_ema + 0.5 * step_alpha
            else:
                self.alpha_ema = d * self.alpha_ema + (1.0 - d) * step_alpha

            is_parallel = self.parallel_draft if parallel_draft is None else parallel_draft
            if draft_time_ms >= 0.0 and self._verify_1_ms is not None and self._verify_1_ms > 0.0:
                total_draft_ratio = float(draft_time_ms) / self._verify_1_ms
                if is_parallel:
                    self._draft_fixed_ratio = (
                        total_draft_ratio
                        if not self._seen_draft_timing
                        else d * self._draft_fixed_ratio + (1.0 - d) * total_draft_ratio
                    )
                else:
                    per_tok = total_draft_ratio / float(num_drafted)
                    self._draft_per_tok_ratio = (
                        per_tok
                        if not self._seen_draft_timing
                        else d * self._draft_per_tok_ratio + (1.0 - d) * per_tok
                    )
                self._seen_draft_timing = True

        self.current_k = self._compute_optimal_k(parallel_draft=parallel_draft)
        return self.current_k


# ---------------------------------------------------------------------------
# Speculative Verifier (Exact Greedy + Exact Leviathan Rejection Sampling)
# ---------------------------------------------------------------------------


@dataclass
class VerificationResult:
    """Outcome of a single parallel speculative verification pass."""

    emitted_tokens: list[int]
    num_drafted: int
    num_accepted: int
    num_rejected: int
    accepted_all: bool
    bonus_token: int | None
    hit_eos: bool
    verify_time_ms: float
    last_hidden: mx.array | None = None
    accepted_hiddens: mx.array | None = None
    prefix_hiddens: mx.array | None = None
    target_hidden_taps: list[mx.array] | None = None
    tie_guard_fallbacks: int = 0


def _default_tie_margin(dtype: mx.Dtype) -> float:
    """Numerical safety margin for M=K+1 vs M=1 Metal GEMM tiling invariance in greedy mode."""
    if dtype == mx.bfloat16:
        return 0.40
    if dtype == mx.float16:
        return 0.12
    return 1e-4


class SpeculativeVerifier:
    """Lossless parallel target verifier supporting greedy and stochastic rejection sampling.

    Invariants (for both greedy and stochastic verification):
    - Before `verify(...)`: `cache` contains all tokens UP TO (but NOT including)
      `[*prefix_tokens, pending_token]`.
    - After `verify(...)`:
      - If `hit_eos` is False, `cache` contains all tokens UP TO (but NOT including)
        `emitted_tokens[-1]`, which becomes the next step's `pending_token`.
      - All rejected draft KV entries are rolled back via `trim_cache(cache, num_rejected)`.
    """

    def __init__(
        self,
        target_model: nn.Module,
        *,
        exact_greedy_guard: bool = True,
        tie_margin: float | None = None,
    ) -> None:
        self.target_model = target_model
        self.exact_greedy_guard = bool(exact_greedy_guard)
        self.tie_margin = tie_margin
        self.tie_guard_fallbacks: int = 0

    def reset_stats(self) -> None:
        """Reset cumulative verifier instrumentation counters."""
        self.tie_guard_fallbacks = 0

    def verify(
        self,
        pending_token: int,
        proposal: DraftProposal | None,
        cache: Any,
        *,
        temp: float = 0.0,
        top_p: float = 1.0,
        eos_token_ids: set[int] | None = None,
        max_new_tokens: int | None = None,
        prefix_tokens: Sequence[int] | None = None,
        grammar_masks: Sequence[mx.array | None] | None = None,
        return_hidden: bool = False,
        tap_layer_indices: Sequence[int] | None = None,
    ) -> VerificationResult:
        """Verify K proposed draft tokens in ONE parallel target forward pass."""
        eos_set = eos_token_ids or set()
        draft_tokens: list[int] = list(proposal.tokens) if proposal is not None else []
        draft_probs: mx.array | None = proposal.draft_probs if proposal is not None else None

        # Never overshoot remaining token budget (we always emit between 1 and K+1 tokens)
        if max_new_tokens is not None:
            if max_new_tokens <= 0:
                return VerificationResult(
                    emitted_tokens=[],
                    num_drafted=0,
                    num_accepted=0,
                    num_rejected=0,
                    accepted_all=True,
                    bonus_token=None,
                    hit_eos=False,
                    verify_time_ms=0.0,
                )
            max_draft = max(0, int(max_new_tokens) - 1)
            if len(draft_tokens) > max_draft:
                draft_tokens = draft_tokens[:max_draft]
                if draft_probs is not None:
                    draft_probs = draft_probs[:max_draft]

        prefix = list(prefix_tokens) if prefix_tokens else []
        verify_start = len(prefix)
        input_seq = prefix + [int(pending_token)] + draft_tokens

        t0 = time.perf_counter()
        input_arr = mx.array([input_seq], dtype=mx.int32)
        full_logits, full_hidden, full_taps = forward_target(
            self.target_model,
            input_arr,
            cache=cache,
            return_hidden=return_hidden,
            tap_layer_indices=tap_layer_indices,
        )
        v_logits = full_logits[:, verify_start:, :]  # [1, K + 1, V]
        v_hidden = full_hidden[:, verify_start:, :] if full_hidden is not None else None
        p_hidden = full_hidden[:, :verify_start, :] if (full_hidden is not None and verify_start > 0) else None
        v_taps = [t[:, verify_start:, :] for t in full_taps] if full_taps is not None else None

        # Keep graph lazy so greedy argmax/topk or stochastic softmax fuses into ONE Metal eval!
        if temp <= 0.0:
            res = self._verify_greedy(
                input_seq=input_seq,
                verify_start=verify_start,
                draft_tokens=draft_tokens,
                v_logits=v_logits,
                v_hidden=v_hidden,
                p_hidden=p_hidden,
                v_taps=v_taps,
                cache=cache,
                eos_set=eos_set,
                grammar_masks=grammar_masks,
                return_hidden=return_hidden,
                tap_layer_indices=tap_layer_indices,
            )
        else:
            res = self._verify_stochastic(
                draft_tokens=draft_tokens,
                draft_probs=draft_probs,
                v_logits=v_logits,
                v_hidden=v_hidden,
                p_hidden=p_hidden,
                v_taps=v_taps,
                cache=cache,
                temp=temp,
                top_p=top_p,
                eos_set=eos_set,
                grammar_masks=grammar_masks,
            )

        res.prefix_hiddens = p_hidden
        res.verify_time_ms = (time.perf_counter() - t0) * 1000.0
        return res

    def _mask_at(self, grammar_masks: Sequence[mx.array | None] | None, pos: int) -> mx.array | None:
        if grammar_masks is None or pos >= len(grammar_masks):
            return None
        return grammar_masks[pos]

    def build_greedy_verify_graph(
        self,
        input_arr: mx.array,
        *,
        verify_start: int = 0,
        k: int,
        cache: Any,
        grammar_masks: Sequence[mx.array | None] | None = None,
        return_hidden: bool = False,
        tap_layer_indices: Sequence[int] | None = None,
    ) -> tuple[
        mx.array,
        mx.array | None,
        float,
        mx.array | None,
        mx.array | None,
        list[mx.array] | None,
    ]:
        """Build the lazy Metal graph for greedy parallel verification (zero host sync).

        Returns `(preds_arr, margins_arr, margin_thresh, v_hidden, p_hidden, v_taps)`.
        When `exact_greedy_guard=False`, skips `mx.topk` completely so only a single fused
        `mx.argmax` runs on GPU.
        """
        full_logits, full_hidden, full_taps = forward_target(
            self.target_model,
            input_arr,
            cache=cache,
            return_hidden=return_hidden,
            tap_layer_indices=tap_layer_indices,
        )
        v_logits = full_logits[:, verify_start:, :]  # [1, K + 1, V]
        v_hidden = full_hidden[:, verify_start:, :] if full_hidden is not None else None
        p_hidden = (
            full_hidden[:, :verify_start, :]
            if (full_hidden is not None and verify_start > 0)
            else None
        )
        v_taps = [t[:, verify_start:, :] for t in full_taps] if full_taps is not None else None

        logits_2d = v_logits[0]  # [K + 1, V]
        if grammar_masks is not None:
            masked_rows = [
                apply_logit_mask(logits_2d[j], self._mask_at(grammar_masks, j))
                for j in range(k + 1)
            ]
            logits_2d = mx.stack(masked_rows, axis=0)

        preds_arr = mx.argmax(logits_2d, axis=-1)  # [K + 1]

        margins_arr: mx.array | None = None
        margin_thresh = 0.0
        use_guard = self.exact_greedy_guard and (k > 0 or verify_start > 0)
        if use_guard:
            margin_thresh = (
                float(self.tie_margin)
                if self.tie_margin is not None
                else _default_tie_margin(v_logits.dtype)
            )
            if margin_thresh > 0.0 and logits_2d.shape[-1] >= 2:
                top2_vals = mx.topk(logits_2d, k=2, axis=-1).astype(mx.float32)  # [K + 1, 2]
                margins_arr = mx.max(top2_vals, axis=-1) - mx.min(top2_vals, axis=-1)

        return preds_arr, margins_arr, margin_thresh, v_hidden, p_hidden, v_taps

    def finalize_greedy_verify(
        self,
        *,
        input_seq: list[int],
        verify_start: int,
        draft_tokens: list[int],
        preds_arr: mx.array,
        margins_arr: mx.array | None,
        margin_thresh: float,
        v_hidden: mx.array | None,
        p_hidden: mx.array | None,
        v_taps: list[mx.array] | None,
        cache: Any,
        eos_set: set[int],
        grammar_masks: Sequence[mx.array | None] | None,
        return_hidden: bool,
        tap_layer_indices: Sequence[int] | None,
    ) -> VerificationResult:
        """Materialize greedy verify predictions in ONE host sync and perform exact rollback."""
        k = len(draft_tokens)
        eval_items: list[mx.array] = [preds_arr]
        if margins_arr is not None:
            eval_items.append(margins_arr)
        if v_hidden is not None:
            eval_items.append(v_hidden)
        if p_hidden is not None:
            eval_items.append(p_hidden)
        if v_taps is not None:
            eval_items.extend(v_taps)

        mx.eval(*eval_items)

        preds = [int(x) for x in preds_arr.tolist()]
        margins_list: list[float] | None = margins_arr.tolist() if margins_arr is not None else None
        emitted: list[int] = []
        num_accepted = 0

        for j in range(k):
            pred_j = preds[j]
            if margins_list is not None and margins_list[j] < margin_thresh:
                # Rare near-tie under M>1 GEMM tiling -> roll back to exact M=1 position j and re-evaluate
                self.tie_guard_fallbacks += 1
                trim_cache(cache, (k + 1) - j)
                tok_j = mx.array([[input_seq[verify_start + j]]], dtype=mx.int32)
                s_logits, s_hidden, s_taps = forward_target(
                    self.target_model,
                    tok_j,
                    cache=cache,
                    return_hidden=return_hidden,
                    tap_layer_indices=tap_layer_indices,
                )
                row = apply_logit_mask(s_logits[0, -1, :].astype(mx.float32), self._mask_at(grammar_masks, j))
                exact_tok_arr = mx.argmax(row)
                s_extras: list[mx.array] = [exact_tok_arr]
                if s_hidden is not None:
                    s_extras.append(s_hidden)
                if s_taps is not None:
                    s_extras.extend(s_taps)
                mx.eval(*s_extras)
                exact_tok = int(exact_tok_arr.item())
                emitted.append(exact_tok)
                acc_h = (
                    (mx.concatenate([v_hidden[:, :j, :], s_hidden], axis=1) if j > 0 else s_hidden)
                    if (v_hidden is not None and s_hidden is not None)
                    else None
                )
                acc_taps = (
                    [
                        mx.concatenate([vt[:, :j, :], st], axis=1) if j > 0 else st
                        for vt, st in zip(v_taps, s_taps)
                    ]
                    if (v_taps is not None and s_taps is not None)
                    else None
                )
                return VerificationResult(
                    emitted_tokens=emitted,
                    num_drafted=k,
                    num_accepted=num_accepted,
                    num_rejected=k - num_accepted,
                    accepted_all=False,
                    bonus_token=exact_tok,
                    hit_eos=exact_tok in eos_set,
                    verify_time_ms=0.0,
                    last_hidden=s_hidden[:, -1:, :] if s_hidden is not None else None,
                    accepted_hiddens=acc_h,
                    prefix_hiddens=p_hidden,
                    target_hidden_taps=acc_taps,
                    tie_guard_fallbacks=1,
                )

            if pred_j == draft_tokens[j]:
                num_accepted += 1
                emitted.append(draft_tokens[j])
                if draft_tokens[j] in eos_set:
                    # Stop immediately at EOS; trim remaining unused draft tokens
                    num_rej = k - num_accepted
                    trim_cache(cache, num_rej)
                    return VerificationResult(
                        emitted_tokens=emitted,
                        num_drafted=k,
                        num_accepted=num_accepted,
                        num_rejected=num_rej,
                        accepted_all=(num_accepted == k),
                        bonus_token=None,
                        hit_eos=True,
                        verify_time_ms=0.0,
                        last_hidden=v_hidden[:, num_accepted - 1 : num_accepted, :] if v_hidden is not None else None,
                        accepted_hiddens=v_hidden[:, :num_accepted, :] if v_hidden is not None else None,
                        prefix_hiddens=p_hidden,
                        target_hidden_taps=[t[:, :num_accepted, :] for t in v_taps] if v_taps is not None else None,
                        tie_guard_fallbacks=0,
                    )
            else:
                # First mismatch at draft index j -> emit target's exact token and trim K - j entries
                emitted.append(pred_j)
                num_rej = k - num_accepted
                trim_cache(cache, num_rej)
                return VerificationResult(
                    emitted_tokens=emitted,
                    num_drafted=k,
                    num_accepted=num_accepted,
                    num_rejected=num_rej,
                    accepted_all=False,
                    bonus_token=pred_j,
                    hit_eos=pred_j in eos_set,
                    verify_time_ms=0.0,
                    last_hidden=v_hidden[:, num_accepted : num_accepted + 1, :] if v_hidden is not None else None,
                    accepted_hiddens=v_hidden[:, : num_accepted + 1, :] if v_hidden is not None else None,
                    prefix_hiddens=p_hidden,
                    target_hidden_taps=[t[:, : num_accepted + 1, :] for t in v_taps] if v_taps is not None else None,
                    tie_guard_fallbacks=0,
                )

        # All K draft tokens accepted -> emit bonus token at position K (cache has exact length!)
        bonus_tok = preds[k]
        if margins_list is not None and margins_list[k] < margin_thresh:
            self.tie_guard_fallbacks += 1
            trim_cache(cache, 1)
            tok_b = mx.array([[input_seq[verify_start + k]]], dtype=mx.int32)
            s_logits, s_hidden, s_taps = forward_target(
                self.target_model,
                tok_b,
                cache=cache,
                return_hidden=return_hidden,
                tap_layer_indices=tap_layer_indices,
            )
            row = apply_logit_mask(s_logits[0, -1, :].astype(mx.float32), self._mask_at(grammar_masks, k))
            bonus_tok_arr = mx.argmax(row)
            s_extras = [bonus_tok_arr]
            if s_hidden is not None:
                s_extras.append(s_hidden)
            if s_taps is not None:
                s_extras.extend(s_taps)
            mx.eval(*s_extras)
            bonus_tok = int(bonus_tok_arr.item())
            emitted.append(bonus_tok)
            acc_h = (
                (mx.concatenate([v_hidden[:, :k, :], s_hidden], axis=1) if k > 0 else s_hidden)
                if (v_hidden is not None and s_hidden is not None)
                else None
            )
            acc_taps = (
                [
                    mx.concatenate([vt[:, :k, :], st], axis=1) if k > 0 else st
                    for vt, st in zip(v_taps, s_taps)
                ]
                if (v_taps is not None and s_taps is not None)
                else None
            )
            return VerificationResult(
                emitted_tokens=emitted,
                num_drafted=k,
                num_accepted=k,
                num_rejected=0,
                accepted_all=True,
                bonus_token=bonus_tok,
                hit_eos=bonus_tok in eos_set,
                verify_time_ms=0.0,
                last_hidden=s_hidden[:, -1:, :] if s_hidden is not None else None,
                accepted_hiddens=acc_h,
                prefix_hiddens=p_hidden,
                target_hidden_taps=acc_taps,
                tie_guard_fallbacks=1,
            )

        emitted.append(bonus_tok)
        return VerificationResult(
            emitted_tokens=emitted,
            num_drafted=k,
            num_accepted=k,
            num_rejected=0,
            accepted_all=True,
            bonus_token=bonus_tok,
            hit_eos=bonus_tok in eos_set,
            verify_time_ms=0.0,
            last_hidden=v_hidden[:, k : k + 1, :] if v_hidden is not None else None,
            accepted_hiddens=v_hidden if v_hidden is not None else None,
            prefix_hiddens=p_hidden,
            target_hidden_taps=v_taps,
            tie_guard_fallbacks=0,
        )

    def _verify_greedy(
        self,
        *,
        input_seq: list[int],
        verify_start: int,
        draft_tokens: list[int],
        v_logits: mx.array,
        v_hidden: mx.array | None,
        p_hidden: mx.array | None,
        v_taps: list[mx.array] | None,
        cache: Any,
        eos_set: set[int],
        grammar_masks: Sequence[mx.array | None] | None,
        return_hidden: bool,
        tap_layer_indices: Sequence[int] | None,
    ) -> VerificationResult:
        k = len(draft_tokens)
        logits_2d = v_logits[0]  # [K + 1, V]

        # Apply per-position grammar masks if provided
        if grammar_masks is not None:
            masked_rows = [
                apply_logit_mask(logits_2d[j], self._mask_at(grammar_masks, j))
                for j in range(k + 1)
            ]
            logits_2d = mx.stack(masked_rows, axis=0)

        # Compute argmax & optional top-2 margin directly in native dtype in ONE fused GPU pass!
        preds_arr = mx.argmax(logits_2d, axis=-1)  # [K + 1]

        margins_arr: mx.array | None = None
        margin_thresh = 0.0
        use_guard = self.exact_greedy_guard and (k > 0 or verify_start > 0)
        if use_guard:
            margin_thresh = (
                float(self.tie_margin)
                if self.tie_margin is not None
                else _default_tie_margin(v_logits.dtype)
            )
            if margin_thresh > 0.0 and logits_2d.shape[-1] >= 2:
                top2_vals = mx.topk(logits_2d, k=2, axis=-1).astype(mx.float32)  # [K + 1, 2]
                margins_arr = mx.max(top2_vals, axis=-1) - mx.min(top2_vals, axis=-1)

        return self.finalize_greedy_verify(
            input_seq=input_seq,
            verify_start=verify_start,
            draft_tokens=draft_tokens,
            preds_arr=preds_arr,
            margins_arr=margins_arr,
            margin_thresh=margin_thresh,
            v_hidden=v_hidden,
            p_hidden=p_hidden,
            v_taps=v_taps,
            cache=cache,
            eos_set=eos_set,
            grammar_masks=grammar_masks,
            return_hidden=return_hidden,
            tap_layer_indices=tap_layer_indices,
        )

    def _verify_stochastic(
        self,
        *,
        draft_tokens: list[int],
        draft_probs: mx.array | None,
        v_logits: mx.array,
        v_hidden: mx.array | None,
        p_hidden: mx.array | None,
        v_taps: list[mx.array] | None,
        cache: Any,
        temp: float,
        top_p: float,
        eos_set: set[int],
        grammar_masks: Sequence[mx.array | None] | None,
    ) -> VerificationResult:
        """Exact Leviathan et al. Rejection Sampling.

        Supports:
        - `draft_probs` of shape `[K, V]`: exact full-vocab rejection sampling.
        - `draft_probs is None`: exact point-mass rejection sampling (`q = one_hot(x_i)`),
          where accept prob is `p_target(x_i)` and residual is `norm(max(0, p_target - one_hot(x_i)))`.
        - `draft_probs` of shape `[K]`: scalar draft probability per drafted token.
        """
        k = len(draft_tokens)
        logits_2d = v_logits[0]  # [K + 1, V]
        vocab_size = int(logits_2d.shape[-1])

        # Compute exact target probabilities [K + 1, V] in float32
        if grammar_masks is None:
            target_probs_all = logits_to_probs(logits_2d, temp=temp, top_p=top_p)
        else:
            p_rows = [
                logits_to_probs(logits_2d[j], temp=temp, top_p=top_p, mask=self._mask_at(grammar_masks, j))
                for j in range(k + 1)
            ]
            target_probs_all = mx.stack(p_rows, axis=0)

        extra_evals: list[mx.array] = []
        if v_hidden is not None:
            extra_evals.append(v_hidden)
        if p_hidden is not None:
            extra_evals.append(p_hidden)
        if v_taps is not None:
            extra_evals.extend(v_taps)

        # Draw K uniform variates up front and materialize in ONE fused GPU eval
        u_vals: list[float] = []
        if k > 0:
            u_arr = mx.random.uniform(shape=(k,), dtype=mx.float32)
            mx.eval(target_probs_all, u_arr, *extra_evals)
            u_vals = [float(x) for x in u_arr.tolist()]
        else:
            mx.eval(target_probs_all, *extra_evals)

        emitted: list[int] = []
        num_accepted = 0

        for j in range(k):
            x_j = int(draft_tokens[j])
            p_j = target_probs_all[j]  # [V] float32
            p_x = float(p_j[x_j].item())

            if draft_probs is None:
                # Deterministic point-mass proposal: q(x_j) = 1.0, q(y != x_j) = 0.0
                accept_prob = min(1.0, p_x)
                if u_vals[j] < accept_prob:
                    num_accepted += 1
                    emitted.append(x_j)
                    if x_j in eos_set:
                        num_rej = k - num_accepted
                        trim_cache(cache, num_rej)
                        return VerificationResult(
                            emitted_tokens=emitted,
                            num_drafted=k,
                            num_accepted=num_accepted,
                            num_rejected=num_rej,
                            accepted_all=(num_accepted == k),
                            bonus_token=None,
                            hit_eos=True,
                            verify_time_ms=0.0,
                            last_hidden=v_hidden[:, num_accepted - 1 : num_accepted, :] if v_hidden is not None else None,
                            accepted_hiddens=v_hidden[:, :num_accepted, :] if v_hidden is not None else None,
                            target_hidden_taps=[t[:, :num_accepted, :] for t in v_taps] if v_taps is not None else None,
                        )
                    continue

                # Rejected under point-mass q = e_{x_j}: residual = norm(max(0, p_j - one_hot(x_j)))
                one_hot = (mx.arange(vocab_size, dtype=mx.int32) == x_j).astype(mx.float32)
                residual = mx.maximum(p_j - one_hot, 0.0)
                z = float(mx.sum(residual).item())
                resampled = sample_from_probs(residual / z) if z > 1e-12 else sample_from_probs(p_j)

            elif draft_probs.ndim == 2:
                # Full distribution q_j of shape [V]
                q_j = mx.maximum(draft_probs[j].astype(mx.float32), 0.0)
                q_sum = float(mx.sum(q_j).item())
                if q_sum > 0.0 and abs(q_sum - 1.0) > 1e-5:
                    q_j = q_j / q_sum
                q_x = float(q_j[x_j].item())
                if q_x <= 0.0:
                    accept_prob = 1.0 if p_x > 0.0 else 0.0
                else:
                    accept_prob = min(1.0, p_x / q_x)

                if u_vals[j] < accept_prob:
                    num_accepted += 1
                    emitted.append(x_j)
                    if x_j in eos_set:
                        num_rej = k - num_accepted
                        trim_cache(cache, num_rej)
                        return VerificationResult(
                            emitted_tokens=emitted,
                            num_drafted=k,
                            num_accepted=num_accepted,
                            num_rejected=num_rej,
                            accepted_all=(num_accepted == k),
                            bonus_token=None,
                            hit_eos=True,
                            verify_time_ms=0.0,
                            last_hidden=v_hidden[:, num_accepted - 1 : num_accepted, :] if v_hidden is not None else None,
                            accepted_hiddens=v_hidden[:, :num_accepted, :] if v_hidden is not None else None,
                            target_hidden_taps=[t[:, :num_accepted, :] for t in v_taps] if v_taps is not None else None,
                        )
                    continue

                # Exact Leviathan residual: norm(max(0, p_target - p_draft))
                residual = mx.maximum(p_j - q_j, 0.0)
                z = float(mx.sum(residual).item())
                resampled = sample_from_probs(residual / z) if z > 1e-12 else sample_from_probs(p_j)

            else:
                # 1D scalar draft_probs [K]: q_x = draft_probs[j]
                q_x = max(1e-12, min(1.0, float(draft_probs[j].item())))
                accept_prob = min(1.0, p_x / q_x)
                if u_vals[j] < accept_prob:
                    num_accepted += 1
                    emitted.append(x_j)
                    if x_j in eos_set:
                        num_rej = k - num_accepted
                        trim_cache(cache, num_rej)
                        return VerificationResult(
                            emitted_tokens=emitted,
                            num_drafted=k,
                            num_accepted=num_accepted,
                            num_rejected=num_rej,
                            accepted_all=(num_accepted == k),
                            bonus_token=None,
                            hit_eos=True,
                            verify_time_ms=0.0,
                            last_hidden=v_hidden[:, num_accepted - 1 : num_accepted, :] if v_hidden is not None else None,
                            accepted_hiddens=v_hidden[:, :num_accepted, :] if v_hidden is not None else None,
                            target_hidden_taps=[t[:, :num_accepted, :] for t in v_taps] if v_taps is not None else None,
                        )
                    continue

                delta = mx.where(
                    mx.arange(vocab_size, dtype=mx.int32) == x_j,
                    mx.array(q_x, dtype=mx.float32),
                    mx.array(0.0, dtype=mx.float32),
                )
                residual = mx.maximum(p_j - delta, 0.0)
                z = float(mx.sum(residual).item())
                resampled = sample_from_probs(residual / z) if z > 1e-12 else sample_from_probs(p_j)

            # Rejection occurred at j -> emit resampled token, roll back K - j rejected entries, stop
            emitted.append(resampled)
            num_rej = k - num_accepted
            trim_cache(cache, num_rej)
            return VerificationResult(
                emitted_tokens=emitted,
                num_drafted=k,
                num_accepted=num_accepted,
                num_rejected=num_rej,
                accepted_all=False,
                bonus_token=resampled,
                hit_eos=resampled in eos_set,
                verify_time_ms=0.0,
                last_hidden=v_hidden[:, num_accepted : num_accepted + 1, :] if v_hidden is not None else None,
                accepted_hiddens=v_hidden[:, : num_accepted + 1, :] if v_hidden is not None else None,
                target_hidden_taps=[t[:, : num_accepted + 1, :] for t in v_taps] if v_taps is not None else None,
            )

        # All K draft tokens accepted -> sample 1 bonus token from p_target at position K
        bonus_tok = sample_from_probs(target_probs_all[k])
        emitted.append(bonus_tok)
        return VerificationResult(
            emitted_tokens=emitted,
            num_drafted=k,
            num_accepted=k,
            num_rejected=0,
            accepted_all=True,
            bonus_token=bonus_tok,
            hit_eos=bonus_tok in eos_set,
            verify_time_ms=0.0,
            last_hidden=v_hidden[:, k : k + 1, :] if v_hidden is not None else None,
            accepted_hiddens=v_hidden if v_hidden is not None else None,
            target_hidden_taps=v_taps,
        )
