"""End-to-end Speculative Decoding Orchestrator for Apple Silicon M5 Pro MLX.

Coordinates:
1. Optional Grammar Jump-Forward (skipping forward passes for forced deterministic tokens and
   queueing them for batched target KV ingestion).
2. Cascade Drafting:
   - Tier 0: `SuffixPromptDrafter` (zero GPU cost, <0.1 ms CPU lookup).
   - Tier 1: Neural drafter (`DFlashBlockDrafter`, `MLXShortlistMTPDrafter`, or small `nn.Module`
     draft model), applying optional grammar token masks.
3. Parallel Target Verification via `SpeculativeVerifier` + `RidgeAdaptiveController`.
4. Full `StepTelemetry` instrumentation.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, Sequence, runtime_checkable

import mlx.core as mx
import mlx.nn as nn

from sg_infer.engine.speculative.dflash import DFlashBlockDrafter, default_tap_layers
from sg_infer.engine.speculative.mtp_adapter import MLXShortlistMTPDrafter
from sg_infer.engine.speculative.suffix_drafter import SuffixPromptDrafter
from sg_infer.engine.speculative.tree_dflash import (
    DraftTree,
    _forward_attn_with_tree,
    build_dynamic_dflash2_tree,
    build_tree_attention_mask,
    compact_tree_kv_cache,
    compute_dflash2_lattice,
    forward_target_tree,
    tree_rope_positions,
    verify_tree_greedy,
    verify_tree_sampling,
)
from sg_infer.engine.speculative.verifier import (
    RidgeAdaptiveController,
    SpeculativeVerifier,
    VerificationResult,
    _default_tie_margin,
    apply_lm_head,
    apply_logit_mask,
    cache_offset,
    forward_target,
    logits_to_probs,
    make_cache_for_model,
    sample_from_probs,
    trim_cache,
)
from sg_infer.types import DraftProposal, StepTelemetry

NAX_TILE_M = 16
NAX_MIN_PAD_M = 6
MOE_DEFAULT_MAX_K = 5
MOE_MIN_DYNAMIC_M = 2
MOE_MAX_DYNAMIC_M = 8
AUTO_CHAIN_CONFIDENCE_THRESHOLD = 0.85


# ---------------------------------------------------------------------------
# Sparse MoE Detection, Zero-Tax Pre-Forward MoE Tree Sizer & Chain/Tree Router
# ---------------------------------------------------------------------------


def _extract_moe_params_from_cfg(cfg: Any) -> tuple[int | None, int | None]:
    if cfg is None:
        return None, None
    n_exp: int | None = None
    top_k: int | None = None
    exp_keys = ("num_local_experts", "num_experts", "n_routed_experts", "num_routed_experts")
    topk_keys = ("num_experts_per_tok", "top_k_experts", "num_experts_per_token", "moe_top_k", "top_k")

    if isinstance(cfg, dict):
        for k in exp_keys:
            v = cfg.get(k)
            if isinstance(v, (int, float)) and int(v) >= 2:
                n_exp = int(v)
                break
        for k in topk_keys:
            v = cfg.get(k)
            if isinstance(v, (int, float)) and int(v) >= 1:
                top_k = int(v)
                break
        if (n_exp is None or top_k is None) and cfg.get("text_config") is not None:
            sub_e, sub_k = _extract_moe_params_from_cfg(cfg["text_config"])
            n_exp = n_exp if n_exp is not None else sub_e
            top_k = top_k if top_k is not None else sub_k
        return n_exp, top_k

    for k in exp_keys:
        v = getattr(cfg, k, None)
        if isinstance(v, (int, float)) and int(v) >= 2:
            n_exp = int(v)
            break
    for k in topk_keys:
        v = getattr(cfg, k, None)
        if isinstance(v, (int, float)) and int(v) >= 1:
            top_k = int(v)
            break
    tc = getattr(cfg, "text_config", None)
    if (n_exp is None or top_k is None) and tc is not None:
        sub_e, sub_k = _extract_moe_params_from_cfg(tc)
        n_exp = n_exp if n_exp is not None else sub_e
        top_k = top_k if top_k is not None else sub_k
    return n_exp, top_k


def extract_moe_params(model: Any) -> tuple[int, int]:
    """Extract `(num_experts, top_k_experts)` from a sparse MoE model, defaulting to `(128, 8)`."""
    if model is None:
        return 128, 8
    holders = [
        model,
        getattr(model, "model", None),
        getattr(model, "language_model", None),
        getattr(getattr(model, "language_model", None), "model", None),
    ]
    found_e: int | None = None
    found_k: int | None = None
    for obj in holders:
        if obj is None:
            continue
        for attr in ("args", "config"):
            e, k = _extract_moe_params_from_cfg(getattr(obj, attr, None))
            if found_e is None and e is not None:
                found_e = e
            if found_k is None and k is not None:
                found_k = k
    return (found_e if found_e is not None else 128), (found_k if found_k is not None else 8)


def estimate_moe_verify_cost(
    m_nodes: int,
    *,
    num_experts: int = 128,
    top_k_experts: int = 8,
    f_moe: float = 0.30,
    alpha_fragmentation: float = 0.38,
) -> float:
    """Zero-tax pre-forward MoE verify latency ratio `cost_moe(M)` relative to `M = 1` AR.

    Anchored directly to Round 4 live Apple M5 Pro measurements (`Gemma-4-26B-A4B`, E=128, k=8):
    models both effective unique experts `E_eff(M)` under intra-batch routing correlation
    and `SwitchGLU` kernel fragmentation without paying any Stage-1 prefix forward cost.
    """
    m = max(1, int(m_nodes))
    if m == 1:
        return 1.0
    k_exp = max(1.0, float(top_k_experts))
    n_exp = max(k_exp, float(num_experts))
    e_eff = min(n_exp, k_exp * (1.0 + 0.64 * ((m - 1) ** 0.65)))
    e_ratio = max(1.0, e_eff / k_exp)
    phi_moe = (1.0 - float(f_moe)) + float(f_moe) * e_ratio
    frag = 1.0 + float(alpha_fragmentation) * ((e_ratio - 1.0) / 4.0) * (max(0, m - 1) / 15.0)
    return phi_moe * frag


def select_moe_dynamic_tree_size(
    path_log_probs: Sequence[float],
    *,
    min_m: int = MOE_MIN_DYNAMIC_M,
    max_m: int = MOE_MAX_DYNAMIC_M,
    num_experts: int = 128,
    top_k_experts: int = 8,
    f_moe: float = 0.30,
    alpha_fragmentation: float = 0.38,
) -> tuple[int, float, float]:
    """Zero-tax pre-forward MoE dynamic tree sizer picking `M* in [min_m..max_m]` before Layer 0.

    Maximizes `E[tau(M)] / cost_moe(M)` directly from the drafter's cumulative path probabilities
    `E[tau(M)] = 1 + sum_{i=1}^{M-1} exp(path_log_probs[i])` in microseconds on CPU (zero Stage-1
    `M=16` prefix tax, zero Metal graph break, zero sync overhead).

    Returns:
        `(m_star, expected_tau_at_m_star, throughput_ratio_at_m_star)`
    """
    avail = len(path_log_probs)
    if avail <= 1:
        return max(1, avail), 1.0, 1.0

    hi_m = min(max(1, int(max_m)), avail)
    lo_m = min(max(1, int(min_m)), hi_m)

    # Precompute cumulative expected accepted tokens E[tau(M)] for M = 1..hi_m
    cum_tau: list[float] = [1.0]
    running = 1.0
    for idx in range(1, hi_m):
        lp = min(0.0, float(path_log_probs[idx]))
        running += math.exp(lp) if math.isfinite(lp) else 0.0
        cum_tau.append(running)

    best_m = lo_m
    best_tau = cum_tau[lo_m - 1]
    best_score = best_tau / estimate_moe_verify_cost(
        lo_m,
        num_experts=num_experts,
        top_k_experts=top_k_experts,
        f_moe=f_moe,
        alpha_fragmentation=alpha_fragmentation,
    )

    for m in range(lo_m + 1, hi_m + 1):
        tau_m = cum_tau[m - 1]
        cost_m = estimate_moe_verify_cost(
            m,
            num_experts=num_experts,
            top_k_experts=top_k_experts,
            f_moe=f_moe,
            alpha_fragmentation=alpha_fragmentation,
        )
        score = tau_m / max(cost_m, 1e-6)
        if score > best_score:
            best_m = m
            best_tau = tau_m
            best_score = score

    return best_m, best_tau, best_score


def slice_draft_tree(tree: DraftTree, num_nodes: int) -> DraftTree:
    """Slice a topological best-first `DraftTree` to its first `num_nodes` nodes (connected subtree)."""
    m = max(1, min(int(num_nodes), tree.num_nodes))
    if m == tree.num_nodes:
        return tree
    return DraftTree(
        node_tokens=list(tree.node_tokens[:m]),
        parents=list(tree.parents[:m]),
        depths=list(tree.depths[:m]),
        ancestor_masks=list(tree.ancestor_masks[:m]),
        path_log_probs=list(tree.path_log_probs[:m]),
    )


@dataclass(frozen=True)
class ChainTreeRouteDecision:
    """Per-step decision from the Adaptive Chain-vs-Tree confidence/entropy router."""

    mode: Literal["chain", "tree"]
    mean_top1_prob: float
    mean_top1_margin: float
    chain_tokens: list[int]
    chain_path_log_probs: list[float]


def route_chain_or_tree(
    cand_ids: Sequence[Sequence[int]] | mx.array,
    lattice_log_probs: Sequence[Sequence[Sequence[float]]] | mx.array,
    *,
    max_steps: int,
    confidence_threshold: float = AUTO_CHAIN_CONFIDENCE_THRESHOLD,
) -> ChainTreeRouteDecision:
    """Inspect draft candidate top-1 path confidence & margin to route between Chain and Tree.

    - High-confidence (`mean_top1_prob >= confidence_threshold`, default `0.85`):
      routes to `"chain"` for fast zero-mask causal verification (beats Tree +7% on confident prose).
    - Uncertain / branching (`mean_top1_prob < confidence_threshold`):
      routes to `"tree"` for dynamic connected branching tree verification (+25.8% on code).
    """
    if isinstance(cand_ids, mx.array) and isinstance(lattice_log_probs, mx.array):
        mx.eval(cand_ids, lattice_log_probs)
        cands = [[int(x) for x in row] for row in cand_ids.tolist()]
        lps = [[[float(v) for v in row] for row in mat] for mat in lattice_log_probs.tolist()]
    else:
        if isinstance(cand_ids, mx.array):
            mx.eval(cand_ids)
            cands = [[int(x) for x in row] for row in cand_ids.tolist()]
        else:
            cands = [[int(x) for x in row] for row in cand_ids]
        if isinstance(lattice_log_probs, mx.array):
            mx.eval(lattice_log_probs)
            lps = [[[float(v) for v in row] for row in mat] for mat in lattice_log_probs.tolist()]
        else:
            lps = [[[float(v) for v in row] for row in mat] for mat in lattice_log_probs]

    steps = min(max(0, int(max_steps)), len(cands), len(lps))
    if steps == 0:
        return ChainTreeRouteDecision(
            mode="chain",
            mean_top1_prob=1.0,
            mean_top1_margin=1.0,
            chain_tokens=[],
            chain_path_log_probs=[0.0],
        )

    chain_tokens: list[int] = []
    chain_path_lps: list[float] = [0.0]
    step_probs: list[float] = []
    step_margins: list[float] = []
    prev_slot = 0
    cum_lp = 0.0

    for t in range(steps):
        row = lps[t][0 if t == 0 else prev_slot]
        best_slot = 0
        best_lp = -float("inf")
        second_lp = -float("inf")
        for c_idx, raw_lp in enumerate(row):
            lp = min(0.0, float(raw_lp))
            if lp > best_lp:
                second_lp = best_lp
                best_lp = lp
                best_slot = c_idx
            elif lp > second_lp:
                second_lp = lp

        p1 = math.exp(best_lp) if math.isfinite(best_lp) else 0.0
        p2 = math.exp(second_lp) if math.isfinite(second_lp) else 0.0
        step_probs.append(p1)
        step_margins.append(max(0.0, p1 - p2))
        chain_tokens.append(int(cands[t][best_slot]))
        cum_lp = (cum_lp + best_lp) if math.isfinite(best_lp) else -1e9
        chain_path_lps.append(cum_lp)
        prev_slot = best_slot

    mean_p1 = sum(step_probs) / len(step_probs)
    mean_margin = sum(step_margins) / len(step_margins)
    chosen_mode: Literal["chain", "tree"] = (
        "chain" if mean_p1 >= float(confidence_threshold) else "tree"
    )
    return ChainTreeRouteDecision(
        mode=chosen_mode,
        mean_top1_prob=mean_p1,
        mean_top1_margin=mean_margin,
        chain_tokens=chain_tokens,
        chain_path_log_probs=chain_path_lps,
    )


def _check_moe_config_obj(cfg: Any) -> bool:
    if cfg is None:
        return False
    if isinstance(cfg, dict):
        if cfg.get("enable_moe_block") is True:
            return True
        for key in ("num_local_experts", "num_experts", "n_routed_experts", "num_routed_experts"):
            val = cfg.get(key)
            if isinstance(val, (int, float)) and val >= 16:
                return True
        tc = cfg.get("text_config")
        if tc is not None and _check_moe_config_obj(tc):
            return True
        return False

    if getattr(cfg, "enable_moe_block", False) is True:
        return True
    for key in ("num_local_experts", "num_experts", "n_routed_experts", "num_routed_experts"):
        val = getattr(cfg, key, None)
        if isinstance(val, (int, float)) and val >= 16:
            return True
    tc = getattr(cfg, "text_config", None)
    if tc is not None and _check_moe_config_obj(tc):
        return True
    return False


def detect_sparse_moe(model: Any) -> bool:
    """Detect whether `model` is a sparse Mixture-of-Experts LM (`switch_mlp` / `experts` / `>=16` experts).

    Used to automatically cap speculative draft length (`max_k = 5`) and disable `M=16`
    dense NAX tile padding so sparse MoE models avoid the proven 3.39x expert-explosion
    penalty at large verification batch sizes.
    """
    if model is None:
        return False

    holders = [
        model,
        getattr(model, "model", None),
        getattr(model, "language_model", None),
        getattr(getattr(model, "language_model", None), "model", None),
    ]
    for obj in holders:
        if obj is None:
            continue
        for attr in ("args", "config"):
            if _check_moe_config_obj(getattr(obj, attr, None)):
                return True

    layers = None
    for holder in holders:
        if holder is None:
            continue
        cand = getattr(holder, "layers", None)
        if isinstance(cand, (list, tuple)) and len(cand) > 0:
            layers = cand
            break

    if layers is not None:
        n_l = len(layers)
        sample_indices = sorted({0, min(1, n_l - 1), min(2, n_l - 1), n_l // 2, n_l - 1})
        for idx in sample_indices:
            layer = layers[idx]
            if layer is None:
                continue
            for sub in (
                layer,
                getattr(layer, "mlp", None),
                getattr(layer, "feed_forward", None),
                getattr(layer, "block_sparse_moe", None),
                getattr(layer, "moe", None),
            ):
                if sub is None:
                    continue
                if getattr(sub, "switch_mlp", None) is not None:
                    return True
                experts = getattr(sub, "experts", None)
                if experts is not None:
                    if isinstance(experts, (list, tuple)):
                        if len(experts) > 0:
                            return True
                    elif isinstance(experts, nn.Module):
                        return True
                for attr in ("num_local_experts", "num_experts", "n_routed_experts", "num_routed_experts"):
                    val = getattr(sub, attr, None)
                    if isinstance(val, (int, float)) and val >= 16:
                        return True
    return False


def _can_pad_nax_tile(
    cache: Any,
    m_real: int,
    *,
    target_tile: int = NAX_TILE_M,
    min_pad_m: int = NAX_MIN_PAD_M,
) -> bool:
    """Return True iff `m_real` (`6 <= M < 16`) can be padded safely to `target_tile=16` and trimmed."""
    if not (min_pad_m <= m_real < target_tile) or cache is None:
        return False
    layers = cache if isinstance(cache, (list, tuple)) else [cache]
    for c in layers:
        if c is None:
            continue
        if hasattr(c, "is_trimmable") and not c.is_trimmable():
            return False
        if hasattr(c, "max_spec_tokens"):
            if int(getattr(c, "max_spec_tokens", 0)) < target_tile:
                return False
            max_sz = getattr(c, "max_size", None)
            if max_sz is not None and int(max_sz) < target_tile:
                return False
        else:
            max_sz = getattr(c, "max_size", None)
            if max_sz is not None:
                cur_off = int(getattr(c, "offset", 0))
                if cur_off + target_tile > int(max_sz):
                    return False
    return True


def _pad_draft_tree_to_tile(tree: DraftTree, target_tile: int = NAX_TILE_M) -> DraftTree:
    """Pad a `DraftTree` of `M < target_tile` nodes with hidden dummy leaves to hit M5's 16-row NAX tile.

    Dummy leaves attach to root node `0` at depth `1` with bits `>= M`; no real node `0..M-1`
    has any bit `>= M` set in `ancestor_masks`, so real attention outputs are 100% invariant.
    """
    m = tree.num_nodes
    if m == 0 or m >= target_tile:
        return tree
    node_tokens = list(tree.node_tokens)
    parents = list(tree.parents)
    depths = list(tree.depths)
    ancestor_masks = list(tree.ancestor_masks)
    path_log_probs = list(tree.path_log_probs)
    pad_tok = int(node_tokens[0])
    for idx in range(m, target_tile):
        node_tokens.append(pad_tok)
        parents.append(0)
        depths.append(1)
        ancestor_masks.append(1 | (1 << idx))
        path_log_probs.append(-1e9)
    return DraftTree(
        node_tokens=node_tokens,
        parents=parents,
        depths=depths,
        ancestor_masks=ancestor_masks,
        path_log_probs=path_log_probs,
    )


def _supports_tree_forward(model: nn.Module) -> bool:
    inner = getattr(model, "model", model)
    if not (hasattr(inner, "embed_tokens") and hasattr(inner, "layers")):
        return False
    layers = getattr(inner, "layers", None)
    if not isinstance(layers, (list, tuple)) or len(layers) == 0:
        return False
    return hasattr(layers[0], "self_attn")


def _forward_target_tree_safe(
    model: nn.Module,
    tree: DraftTree,
    cache: Any,
    *,
    tap_layer_indices: Sequence[int] | None = None,
) -> tuple[mx.array, list[mx.array] | None]:
    """Run `forward_target_tree`, safely handling wrapped `RollbackRotatingKVCache` rings."""
    inner = getattr(model, "model", model)
    layers = inner.layers
    n_layers = len(layers)
    layer_caches = cache if isinstance(cache, (list, tuple)) else [cache] * n_layers

    has_wrapped_ring = any(
        c is not None
        and hasattr(c, "_ring_cap")
        and getattr(c, "max_size", None) is not None
        and (int(getattr(c, "offset", 0)) + tree.num_nodes > int(c.max_size))
        for c in layer_caches
    )
    if not has_wrapped_ring:
        return forward_target_tree(
            model,
            tree,
            cache=cache,
            tap_layer_indices=tap_layer_indices,
        )

    prefix_len = cache_offset(layer_caches[0]) if layer_caches else 0
    input_ids = mx.array([tree.node_tokens], dtype=mx.int32)
    h = inner.embed_tokens(input_ids)
    if hasattr(inner, "embed_eps"):
        h = mx.fast.rms_norm(h, None, inner.embed_eps)

    positions = tree_rope_positions(tree, prefix_len)
    mask_dtype = h.dtype
    mask_cache: dict[tuple[int, int | None], mx.array] = {}

    def _get_ring_mask(c_layer: Any, window: int | None) -> mx.array:
        cur_cached = 0
        if c_layer is not None:
            prev = int(getattr(c_layer, "offset", 0))
            max_sz = getattr(c_layer, "max_size", None)
            if max_sz is not None and hasattr(c_layer, "_ring_cap"):
                # RollbackRotatingKVCache returns min(prev, max_size - 1) past slots + M new slots
                cur_cached = prev if (prev + tree.num_nodes <= int(max_sz)) else min(prev, int(max_sz) - 1)
            elif max_sz is not None:
                cur_cached = min(prev, max(0, int(max_sz) - tree.num_nodes))
            else:
                cur_cached = prev
        key = (cur_cached, window)
        if key not in mask_cache:
            mask_cache[key] = build_tree_attention_mask(
                tree, cur_cached, sliding_window=window, dtype=mask_dtype
            )
        return mask_cache[key]

    want_taps = tap_layer_indices is not None and len(tap_layer_indices) > 0
    ordered_taps = [idx % n_layers for idx in (tap_layer_indices or [])]
    tap_set = set(ordered_taps)
    captured: dict[int, mx.array] = {}
    default_window = getattr(inner, "window", None)

    for idx, (layer, c_layer) in enumerate(zip(layers, layer_caches)):
        attn = layer.self_attn
        is_sliding = bool(getattr(attn, "is_sliding", False))
        win = default_window if is_sliding else getattr(attn, "sliding_window", None)
        mask = _get_ring_mask(c_layer, win)

        if hasattr(layer, "input_w_eff"):
            h_norm = mx.fast.rms_norm(h, layer.input_w_eff, layer.rms_norm_eps)
            attn_out = _forward_attn_with_tree(attn, h_norm, mask, c_layer, positions)
            stream = h + mx.fast.rms_norm(attn_out, layer.post_attn_w_eff, layer.post_norm_eps)
            mlp_in = mx.fast.rms_norm(stream, layer.pre_ff_w_eff, layer.rms_norm_eps)
            mlp_out = layer.mlp(mlp_in)
            h = stream + mx.fast.rms_norm(mlp_out, layer.post_ff_w_eff, layer.post_norm_eps)
        else:
            r = _forward_attn_with_tree(attn, layer.input_layernorm(h), mask, c_layer, positions)
            h = h + r
            r = layer.mlp(layer.post_attention_layernorm(h))
            h = h + r

        if idx in tap_set:
            captured[idx] = h

    if hasattr(inner, "norm") and inner.norm is not None:
        h = inner.norm(h)
    logits = model._project_logits(h) if hasattr(model, "_project_logits") else apply_lm_head(model, h)
    taps = [captured[i] for i in ordered_taps] if want_taps else None
    return logits, taps


def _compact_tree_kv_cache_safe(
    cache: Any,
    tree_size: int,
    accepted_node_indices: Sequence[int],
) -> int:
    """Compact accepted tree path KV slots for both linear caches and circular `RollbackRotatingKVCache`."""
    m = int(tree_size)
    kept = len(accepted_node_indices)
    if cache is None or m <= 0:
        return 0

    layers = cache if isinstance(cache, (list, tuple)) else [cache]
    has_ring = any(c is not None and hasattr(c, "_slot_for_pos") and hasattr(c, "_ring_cap") for c in layers)
    if not has_ring:
        return compact_tree_kv_cache(cache, m, accepted_node_indices)

    need_move = any(int(accepted_node_indices[i]) != i for i in range(kept))
    to_trim = max(0, m - kept)
    for c in layers:
        if c is None:
            continue
        if hasattr(c, "_slot_for_pos") and hasattr(c, "_ring_cap"):
            if need_move and c.keys is not None and c.values is not None:
                cur_end = int(c.offset)
                pos0 = cur_end - m
                if pos0 >= 0:
                    src_slots = [c._slot_for_pos(pos0 + int(p)) for p in accepted_node_indices]
                    src_arr = mx.array(src_slots, dtype=mx.int32)
                    gk = mx.take(c.keys, src_arr, axis=2)
                    gv = mx.take(c.values, src_arr, axis=2)
                    for i in range(kept):
                        dst_slot = c._slot_for_pos(pos0 + i)
                        c.keys[:, :, dst_slot : dst_slot + 1, :] = gk[:, :, i : i + 1, :]
                        c.values[:, :, dst_slot : dst_slot + 1, :] = gv[:, :, i : i + 1, :]
            if to_trim > 0:
                c.trim(to_trim)
        else:
            compact_tree_kv_cache(c, m, accepted_node_indices)
    return to_trim

# ---------------------------------------------------------------------------
# Duck-typed Grammar Controller Protocol & helpers
# ---------------------------------------------------------------------------


@runtime_checkable
class GrammarControllerProtocol(Protocol):
    """Minimal grammar-guided decoding interface for jump-forward & logit masking."""

    def advance(self, token_id: int) -> None: ...
    def jump_forward(self) -> list[int]: ...
    def get_token_mask(self, vocab_size: int) -> mx.array | None: ...


def _grammar_jump_forward(ctrl: Any) -> list[int]:
    if ctrl is None:
        return []
    # Prefer non-consuming probe on JumpForwardController / LazyToolGrammarController so
    # SpeculativeOrchestrator can cleanly cap to `remaining` and advance token-by-token.
    ff_fn = getattr(ctrl, "get_forced_jump_tokens", None)
    if callable(ff_fn):
        try:
            toks = ff_fn(consume=False)
        except TypeError:
            toks = ff_fn()
        return [int(t) for t in toks] if toks else []
    for name in ("jump_forward", "get_jump_forward_tokens", "forced_tokens"):
        fn = getattr(ctrl, name, None)
        if callable(fn):
            toks = fn()
            return [int(t) for t in toks] if toks else []
    return []


def _grammar_advance(ctrl: Any, token_id: int) -> None:
    if ctrl is None:
        return
    for name in ("consume_token", "advance", "accept_token", "consume"):
        fn = getattr(ctrl, name, None)
        if callable(fn):
            fn(int(token_id))
            return


def _grammar_token_mask(ctrl: Any, vocab_size: int) -> mx.array | None:
    if ctrl is None:
        return None
    for name in ("compute_mask_mlx", "get_token_mask", "token_mask"):
        fn = getattr(ctrl, name, None)
        if callable(fn):
            try:
                return fn(vocab_size)
            except TypeError:
                return fn()
    return None


def _grammar_clone(ctrl: Any) -> Any:
    if ctrl is None:
        return None
    clone_fn = getattr(ctrl, "clone", None)
    if callable(clone_fn):
        return clone_fn()
    return None


def _grammar_validate_prefix(ctrl: Any, tokens: Sequence[int], vocab_size: int) -> list[int]:
    """Return longest valid prefix of `tokens` under `ctrl` without mutating `ctrl`'s state."""
    if ctrl is None or not tokens:
        return list(tokens)
    g_sim = _grammar_clone(ctrl)
    if g_sim is not None:
        valid: list[int] = []
        for tok in tokens:
            m = _grammar_token_mask(g_sim, vocab_size)
            if m is not None:
                allowed = bool(m[tok].item()) if m.dtype == mx.bool_ else (not bool(mx.isneginf(m[tok]).item()))
                if not allowed:
                    break
            valid.append(int(tok))
            _grammar_advance(g_sim, int(tok))
        return valid

    rollback_fn = getattr(ctrl, "rollback", None)
    if callable(rollback_fn):
        valid = []
        advanced = 0
        try:
            for tok in tokens:
                m = _grammar_token_mask(ctrl, vocab_size)
                if m is not None:
                    allowed = (
                        bool(m[tok].item()) if m.dtype == mx.bool_ else (not bool(mx.isneginf(m[tok]).item()))
                    )
                    if not allowed:
                        break
                _grammar_advance(ctrl, int(tok))
                advanced += 1
                valid.append(int(tok))
        finally:
            if advanced > 0:
                rollback_fn(advanced)
        return valid

    # Fallback: validate first token only
    m0 = _grammar_token_mask(ctrl, vocab_size)
    if m0 is not None:
        t0 = int(tokens[0])
        allowed = bool(m0[t0].item()) if m0.dtype == mx.bool_ else (not bool(mx.isneginf(m0[t0]).item()))
        if not allowed:
            return []
    return list(tokens)


def _grammar_is_stopped(ctrl: Any) -> bool:
    """True only when a non-lazy grammar controller (e.g., JumpForwardController) reaches its terminal stop state."""
    if ctrl is None or hasattr(ctrl, "is_active"):
        return False
    stopped = getattr(ctrl, "is_stopped", False)
    return bool(stopped() if callable(stopped) else stopped)


def _normalize_eos(eos_token_ids: int | Sequence[int] | set[int] | None) -> set[int]:
    if eos_token_ids is None:
        return set()
    if isinstance(eos_token_ids, int):
        return {eos_token_ids}
    return {int(x) for x in eos_token_ids}


# ---------------------------------------------------------------------------
# Small Draft nn.Module Adapter (Synchronized Rollback KV Cache)
# ---------------------------------------------------------------------------


class SmallModelDrafter:
    """Wraps any small MLX causal LM (`nn.Module`) as a rollback-synchronized speculative drafter."""

    def __init__(self, draft_model: nn.Module) -> None:
        self.draft_model = draft_model
        self._cache: Any = None
        self._synced_len: int = 0
        self._last_draft_extra: int = 0  # extra KV entries left in draft cache from last proposal

    def reset(self) -> None:
        self._cache = make_cache_for_model(self.draft_model)
        self._synced_len = 0
        self._last_draft_extra = 0

    def sync_after_verify(self, num_accepted: int) -> None:
        """Keep accepted draft KV entries and roll back rejected ones."""
        if self._last_draft_extra <= 0:
            return
        keep = min(int(num_accepted), self._last_draft_extra)
        to_trim = self._last_draft_extra - keep
        if to_trim > 0:
            trim_cache(self._cache, to_trim)
        self._synced_len += keep
        self._last_draft_extra = 0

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
        """Sync draft KV cache with `full_sequence` and autoregressively draft `max_draft` tokens."""
        t0 = time.perf_counter()
        if max_draft <= 0 or not full_sequence:
            return DraftProposal(tokens=[], draft_probs=None, tier="small_model", draft_time_ms=0.0)

        if self._cache is None:
            self.reset()

        # Defensive rollback if previous draft extras weren't cleared
        if self._last_draft_extra > 0:
            trim_cache(self._cache, self._last_draft_extra)
            self._last_draft_extra = 0

        seq_len = len(full_sequence)
        if self._synced_len > seq_len:
            trim_cache(self._cache, self._synced_len - seq_len)
            self._synced_len = seq_len

        to_feed = list(full_sequence[self._synced_len : seq_len])
        if not to_feed:
            # Should not happen under normal invariant, re-feed last token after trimming 1
            trim_cache(self._cache, 1)
            self._synced_len -= 1
            to_feed = [int(full_sequence[-1])]

        eos_set = eos_token_ids or set()
        g_sim = _grammar_clone(grammar_controller)

        # 1. Sync un-ingested prefix into draft KV cache -> produces logits for d_0
        logits = self.draft_model(mx.array([to_feed], dtype=mx.int32), cache=self._cache)
        self._synced_len = seq_len
        cur_logits = logits[0, -1, :]
        vocab_size = int(cur_logits.shape[-1])

        draft_tokens: list[int] = []
        prob_rows: list[mx.array] = []
        extra_fed = 0

        for step_i in range(int(max_draft)):
            mask = _grammar_token_mask(g_sim if g_sim is not None else (grammar_controller if step_i == 0 else None), vocab_size)
            if temp <= 0.0:
                row = apply_logit_mask(cur_logits, mask)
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
            extra_fed += 1

        self._last_draft_extra = extra_fed

        draft_probs: mx.array | None = None
        if temp > 0.0 and prob_rows:
            draft_probs = mx.stack(prob_rows, axis=0)
            mx.eval(draft_probs)

        return DraftProposal(
            tokens=draft_tokens,
            draft_probs=draft_probs,
            tier="small_model",
            draft_time_ms=(time.perf_counter() - t0) * 1000.0,
        )


# ---------------------------------------------------------------------------
# Generation Result & Plain Autoregressive Reference Decoder
# ---------------------------------------------------------------------------


# Dedicated Metal command stream for overlapped async_eval generation pipelines
generation_stream = mx.new_stream(mx.default_device())


def _sample_token_gpu(
    logits_1d: mx.array,
    *,
    temp: float = 0.0,
    top_p: float = 1.0,
    mask: mx.array | None = None,
) -> mx.array:
    """Sample next token ID entirely on GPU (returns scalar int32 mx.array, zero host sync)."""
    row = apply_logit_mask(logits_1d, mask) if mask is not None else logits_1d
    if temp <= 0.0:
        return mx.argmax(row, axis=-1).astype(mx.int32)
    if top_p >= 1.0 or top_p <= 0.0:
        return mx.random.categorical(row.astype(mx.float32) / float(temp)).astype(mx.int32)
    probs = logits_to_probs(row, temp=temp, top_p=top_p)
    p = mx.maximum(probs, 0.0)
    log_p = mx.where(p > 0.0, mx.log(mx.maximum(p, 1e-38)), mx.array(-mx.inf, dtype=mx.float32))
    return mx.random.categorical(log_p).astype(mx.int32)


@dataclass
class GenerationResult:
    """Output tokens and rich per-tier speculation telemetry."""

    tokens: list[int]
    telemetry: StepTelemetry
    tier_counts: dict[str, int] = field(default_factory=dict)
    tier_drafted: dict[str, int] = field(default_factory=dict)
    tier_accepted: dict[str, int] = field(default_factory=dict)
    tie_guard_fallbacks: int = 0
    off_chain_accepts: int = 0
    nax_padded_steps: int = 0
    mean_tree_depth: float = 0.0
    mean_branching_factor: float = 0.0
    auto_chain_steps: int = 0
    auto_tree_steps: int = 0
    moe_dynamic_m_sizes: list[int] = field(default_factory=list)

    def __iter__(self):
        yield self.tokens
        yield self.telemetry


def autoregressive_generate(
    model: nn.Module,
    prompt_tokens: Sequence[int],
    *,
    max_tokens: int = 128,
    temp: float = 0.0,
    top_p: float = 1.0,
    grammar_controller: Any = None,
    cache: Any = None,
    eos_token_ids: int | Sequence[int] | set[int] | None = None,
    telemetry: StepTelemetry | None = None,
    async_eval: bool = True,
    stream: mx.Stream | None = None,
) -> GenerationResult:
    """Autoregressive single-token decoder with double-buffered Metal `mx.async_eval` pipelining.

    When unconstrained (`grammar_controller is None`) and `async_eval=True`, uses a dedicated
    Metal stream (`generation_stream`) and double-buffers step `t+1` via `mx.async_eval` while
    CPU reads token `t` via `.item()`, matching/exceeding `mlx_lm.generate_step` throughput
    with 100% bit-exact output parity and exact KV-cache invariants.
    """
    prompt = [int(t) for t in prompt_tokens]
    eos_set = _normalize_eos(eos_token_ids)
    tel = telemetry if telemetry is not None else StepTelemetry()
    tel.prompt_tokens = len(prompt)

    if max_tokens <= 0 or not prompt:
        return GenerationResult(tokens=[], telemetry=tel)

    if cache is None:
        cache = make_cache_for_model(model)
    cached_prefix = cache_offset(cache)
    tel.cached_prefix_tokens = cached_prefix

    active_prompt = prompt[cached_prefix:] if cached_prefix < len(prompt) else prompt[-1:]
    mx.reset_peak_memory()

    # Fast double-buffered Metal async_eval path (unconstrained decode)
    if async_eval and grammar_controller is None:
        eff_stream = stream if stream is not None else generation_stream

        def _step(input_ids: mx.array) -> mx.array:
            step_logits = model(input_ids, cache=cache)[0, -1, :]
            return _sample_token_gpu(step_logits, temp=temp, top_p=top_p)

        t_prefill0 = time.perf_counter()
        with mx.stream(eff_stream):
            prompt_arr = mx.array([active_prompt], dtype=mx.int32)
            y = _step(prompt_arr)
            mx.async_eval(y)

            # Enqueue decode step 1 BEFORE blocking on token 0 so GPU never stalls!
            next_y: mx.array | None = None
            if max_tokens > 1:
                next_y = _step(y.reshape(1, 1))
                mx.async_eval(next_y)

            mx.eval(y)
            tok = int(y.item())
            prefill_ms = (time.perf_counter() - t_prefill0) * 1000.0
            tel.prefill_time_ms = prefill_ms
            tel.ttft_ms = prefill_ms

            generated = [tok]
            tel.decode_steps = 1

            t_dec0 = time.perf_counter()
            if tok in eos_set:
                if next_y is not None:
                    mx.eval(next_y)
                    try:
                        trim_cache(cache, 1)
                    except Exception:
                        pass
            else:
                y = next_y
                n = 1
                while n < max_tokens and y is not None:
                    t_step = time.perf_counter()
                    if n + 1 < max_tokens:
                        next_y = _step(y.reshape(1, 1))
                        mx.async_eval(next_y)
                    else:
                        next_y = None

                    tok = int(y.item())
                    step_ms = (time.perf_counter() - t_step) * 1000.0
                    tel.itl_ms.append(step_ms)
                    tel.decode_steps += 1
                    generated.append(tok)
                    if n % 256 == 0:
                        mx.clear_cache()

                    if tok in eos_set:
                        if next_y is not None:
                            mx.eval(next_y)
                            try:
                                trim_cache(cache, 1)
                            except Exception:
                                pass
                        break

                    y = next_y
                    n += 1

        tel.decode_time_ms = (time.perf_counter() - t_dec0) * 1000.0
        if len(generated) == 1 and tel.decode_time_ms <= 0.0:
            tel.decode_time_ms = prefill_ms
        tel.generated_tokens = len(generated)
        tel.peak_memory_bytes = max(tel.peak_memory_bytes, int(mx.get_peak_memory()))
        return GenerationResult(tokens=generated, telemetry=tel)

    # Grammar-constrained async-overlap or explicit synchronous path (`async_eval=False`)
    eff_stream = stream if stream is not None else generation_stream
    t_prefill0 = time.perf_counter()
    if async_eval:
        with mx.stream(eff_stream):
            logits = model(mx.array([active_prompt], dtype=mx.int32), cache=cache)
            last_logits = logits[0, -1, :]
            vocab_size = int(last_logits.shape[-1])
            mx.async_eval(last_logits)
            mask0 = _grammar_token_mask(grammar_controller, vocab_size)
            y0 = _sample_token_gpu(last_logits, temp=temp, top_p=top_p, mask=mask0)
            pending = int(y0.item())
    else:
        logits = model(mx.array([active_prompt], dtype=mx.int32), cache=cache)
        last_logits = logits[0, -1, :]
        mx.eval(last_logits)
        vocab_size = int(last_logits.shape[-1])
        mask0 = _grammar_token_mask(grammar_controller, vocab_size)
        if temp <= 0.0:
            pending = int(mx.argmax(apply_logit_mask(last_logits, mask0)).item())
        else:
            pending = sample_from_probs(logits_to_probs(last_logits, temp=temp, top_p=top_p, mask=mask0))

    prefill_ms = (time.perf_counter() - t_prefill0) * 1000.0
    tel.prefill_time_ms = prefill_ms
    tel.ttft_ms = prefill_ms

    generated = [pending]
    tel.decode_steps = 1
    _grammar_advance(grammar_controller, pending)

    t_dec0 = time.perf_counter()
    while len(generated) < max_tokens and pending not in eos_set:
        t_step = time.perf_counter()
        if async_eval:
            with mx.stream(eff_stream):
                step_logits = model(mx.array([[pending]], dtype=mx.int32), cache=cache)[0, -1, :]
                # Overlap CPU grammar bitmask computation with GPU forward pass!
                mx.async_eval(step_logits)
                mask = _grammar_token_mask(grammar_controller, vocab_size)
                y_step = _sample_token_gpu(step_logits, temp=temp, top_p=top_p, mask=mask)
                pending = int(y_step.item())
        else:
            step_logits = model(mx.array([[pending]], dtype=mx.int32), cache=cache)[0, -1, :]
            mx.eval(step_logits)
            mask = _grammar_token_mask(grammar_controller, vocab_size)
            if temp <= 0.0:
                pending = int(mx.argmax(apply_logit_mask(step_logits, mask)).item())
            else:
                pending = sample_from_probs(logits_to_probs(step_logits, temp=temp, top_p=top_p, mask=mask))
        step_ms = (time.perf_counter() - t_step) * 1000.0
        tel.itl_ms.append(step_ms)
        tel.decode_steps += 1
        generated.append(pending)
        _grammar_advance(grammar_controller, pending)

    tel.decode_time_ms = (time.perf_counter() - t_dec0) * 1000.0
    if len(generated) == 1 and tel.decode_time_ms <= 0.0:
        tel.decode_time_ms = prefill_ms
    tel.generated_tokens = len(generated)
    tel.peak_memory_bytes = max(tel.peak_memory_bytes, int(mx.get_peak_memory()))
    return GenerationResult(tokens=generated, telemetry=tel)


# ---------------------------------------------------------------------------
# Speculative Orchestrator (Jump-Forward + Suffix -> Neural Cascade + Verifier)
# ---------------------------------------------------------------------------


class SpeculativeOrchestrator:
    """Unified speculative decoding loop for Apple Silicon M5 Pro.

    Orchestrates:
    - Grammar Jump-Forward (zero target forward pass for forced tokens, batched KV ingestion)
    - Tier-0 `SuffixPromptDrafter` (sub-millisecond CPU match over prompt + generated tokens)
    - Tier-1 Neural Drafter (`DFlashBlockDrafter`, `MLXShortlistMTPDrafter`, or small `nn.Module`)
    - Exact parallel verification (`SpeculativeVerifier`) governed by `RidgeAdaptiveController`
    """

    def __init__(
        self,
        target_model: nn.Module,
        *,
        suffix_drafter: SuffixPromptDrafter | None = None,
        neural_drafter: DFlashBlockDrafter | MLXShortlistMTPDrafter | SmallModelDrafter | nn.Module | None = None,
        drafter: Any | None = None,
        verifier: SpeculativeVerifier | None = None,
        controller: RidgeAdaptiveController | None = None,
        max_spec_tokens: int | None = None,
        max_draft_tokens: int | None = None,
        max_k: int | None = None,
        min_suffix_draft: int = 1,
        tap_layer_indices: Sequence[int] | None = None,
        eos_token_ids: int | Sequence[int] | set[int] | None = None,
        exact_greedy_guard: bool = True,
        fast_greedy: bool = False,
        stream: mx.Stream | None = None,
        draft_mode: Literal["chain", "tree", "auto"] = "chain",
        align_nax_tile: bool = True,
        auto_chain_confidence_threshold: float = AUTO_CHAIN_CONFIDENCE_THRESHOLD,
        moe_dynamic_tree_sizer: bool = True,
    ) -> None:
        if draft_mode not in ("chain", "tree", "auto"):
            raise ValueError(f"draft_mode must be 'chain', 'tree', or 'auto', got {draft_mode!r}")

        if drafter is not None:
            if isinstance(drafter, SuffixPromptDrafter) and suffix_drafter is None:
                suffix_drafter = drafter
            elif neural_drafter is None:
                neural_drafter = drafter
        if max_draft_tokens is not None and max_spec_tokens is None:
            max_spec_tokens = int(max_draft_tokens)

        self.target_model = target_model
        self.suffix_drafter = suffix_drafter
        self.min_suffix_draft = max(1, int(min_suffix_draft))
        self.draft_mode: Literal["chain", "tree", "auto"] = draft_mode
        self.auto_chain_confidence_threshold: float = float(auto_chain_confidence_threshold)
        self.is_sparse_moe: bool = detect_sparse_moe(target_model)
        self.moe_dynamic_tree_sizer: bool = bool(moe_dynamic_tree_sizer) and self.is_sparse_moe
        self._moe_num_experts, self._moe_top_k_experts = extract_moe_params(target_model)
        # M=16 NAX tile padding applies strictly to dense models (never pad sparse MoEs into expert explosion!)
        self.align_nax_tile: bool = bool(align_nax_tile) and not self.is_sparse_moe

        user_forced_k = (max_k is not None) or (max_spec_tokens is not None)
        self._user_forced_k: bool = user_forced_k
        if max_k is not None:
            eff_max_spec = max(0, int(max_k))
        elif max_spec_tokens is not None:
            eff_max_spec = max(0, int(max_spec_tokens))
        elif controller is not None:
            eff_max_spec = max(0, int(controller.max_k))
        elif self.is_sparse_moe:
            eff_max_spec = MOE_DEFAULT_MAX_K
        else:
            eff_max_spec = NAX_TILE_M

        self.max_spec_tokens = eff_max_spec
        self.default_eos = _normalize_eos(eos_token_ids)
        self._stream = stream if stream is not None else generation_stream
        eff_guard = False if fast_greedy else bool(exact_greedy_guard)

        # Normalize neural drafter (wrap raw nn.Module small draft LM automatically)
        if neural_drafter is None:
            self.neural_drafter: Any = None
            self._neural_kind = "none"
        elif isinstance(neural_drafter, DFlashBlockDrafter):
            self.neural_drafter = neural_drafter
            self._neural_kind = "dflash"
        elif isinstance(neural_drafter, MLXShortlistMTPDrafter):
            self.neural_drafter = neural_drafter
            self._neural_kind = "mtp"
        elif isinstance(neural_drafter, SmallModelDrafter):
            self.neural_drafter = neural_drafter
            self._neural_kind = "small_model"
        elif isinstance(neural_drafter, nn.Module):
            self.neural_drafter = SmallModelDrafter(neural_drafter)
            self._neural_kind = "small_model"
        else:
            # Duck-typed custom drafter exposing `.propose(...)`
            self.neural_drafter = neural_drafter
            self._neural_kind = "custom"

        self.verifier = (
            verifier
            if verifier is not None
            else SpeculativeVerifier(target_model, exact_greedy_guard=eff_guard)
        )

        # Determine tap layer indices automatically when using DFlashBlockDrafter / MuseDFlashDrafter
        if tap_layer_indices is not None:
            self.tap_layer_indices: list[int] | None = [int(i) for i in tap_layer_indices]
        elif self._neural_kind == "dflash":
            cfg_obj = getattr(self.neural_drafter, "cfg", None)
            explicit_taps = getattr(cfg_obj, "target_layer_ids", None)
            if explicit_taps:
                # Meta's DFlash2DraftModel config.json stores HF 1-indexed `output_hidden_states`
                # indices (where 0 = embeddings, so [1,13,25,37,49] -> 0-indexed decoder layers [0,12,24,36,48]).
                if getattr(cfg_obj, "is_dflash2", False) and min(explicit_taps) >= 1:
                    self.tap_layer_indices = [int(i) - 1 for i in explicit_taps]
                else:
                    self.tap_layer_indices = [int(i) for i in explicit_taps]
            else:
                inner = getattr(target_model, "model", None)
                num_layers = len(inner.layers) if (inner is not None and hasattr(inner, "layers")) else 0
                if num_layers > 0:
                    self.tap_layer_indices = default_tap_layers(num_layers, self.neural_drafter.cfg.num_taps)
                else:
                    self.tap_layer_indices = None
        else:
            self.tap_layer_indices = None

        if controller is not None:
            self.controller = controller
        else:
            parallel = self._neural_kind in ("none", "dflash")
            ctrl_max_k = (
                MOE_DEFAULT_MAX_K
                if (self.is_sparse_moe and not user_forced_k)
                else self.max_spec_tokens
            )
            self.controller = RidgeAdaptiveController(
                max_k=ctrl_max_k,
                parallel_draft=parallel,
            )

    def _build_verify_grammar_masks(
        self,
        grammar_controller: Any,
        draft_tokens: list[int],
        vocab_size: int,
    ) -> list[mx.array | None] | None:
        if grammar_controller is None:
            return None
        if not draft_tokens:
            return [_grammar_token_mask(grammar_controller, vocab_size)]
        # Fast path: JumpForwardController native speculative bitmask kernel (0 mutation!)
        spec_fn = getattr(grammar_controller, "compute_speculative_masks_mlx", None)
        if callable(spec_fn) and getattr(grammar_controller, "is_active", True):
            packed = spec_fn(list(draft_tokens), vocab_size=vocab_size)
            return [packed[i] for i in range(len(draft_tokens) + 1)]
        g_sim = _grammar_clone(grammar_controller)
        if g_sim is not None:
            masks: list[mx.array | None] = [_grammar_token_mask(g_sim, vocab_size)]
            for tok in draft_tokens:
                _grammar_advance(g_sim, tok)
                masks.append(_grammar_token_mask(g_sim, vocab_size))
            return masks
        rollback_fn = getattr(grammar_controller, "rollback", None)
        if callable(rollback_fn):
            masks = [_grammar_token_mask(grammar_controller, vocab_size)]
            advanced = 0
            try:
                for tok in draft_tokens:
                    _grammar_advance(grammar_controller, tok)
                    advanced += 1
                    masks.append(_grammar_token_mask(grammar_controller, vocab_size))
            finally:
                if advanced > 0:
                    rollback_fn(advanced)
            return masks
        return [_grammar_token_mask(grammar_controller, vocab_size) for _ in range(len(draft_tokens) + 1)]

    def _append_taps(
        self,
        accum: list[mx.array] | None,
        new_taps: list[mx.array] | None,
        max_ctx: int = 128,
    ) -> list[mx.array] | None:
        if new_taps is None:
            return accum
        if accum is None:
            return [t[:, -max_ctx:, :] for t in new_taps]
        return [mx.concatenate([a, b], axis=1)[:, -max_ctx:, :] for a, b in zip(accum, new_taps)]

    def _verify_chain_with_nax_padding(
        self,
        *,
        pending_token: int,
        proposal: DraftProposal | None,
        cache: Any,
        temp: float,
        top_p: float,
        eos_set: set[int],
        max_new_tokens: int,
        prefix_tokens: Sequence[int] | None,
        grammar_masks: Sequence[mx.array | None] | None,
        return_hidden: bool,
        tap_layer_indices: Sequence[int] | None,
    ) -> tuple[VerificationResult, bool]:
        """Verify chain proposal, padding `6 <= M < 16` to `M = 16` on dense models to hit M5 NAX."""
        draft_tokens: list[int] = list(proposal.tokens) if proposal is not None else []
        draft_probs: mx.array | None = proposal.draft_probs if proposal is not None else None
        max_draft = max(0, int(max_new_tokens) - 1)
        if len(draft_tokens) > max_draft:
            draft_tokens = draft_tokens[:max_draft]
            if draft_probs is not None:
                draft_probs = draft_probs[:max_draft]

        prefix = list(prefix_tokens) if prefix_tokens else []
        verify_start = len(prefix)
        input_seq = prefix + [int(pending_token)] + draft_tokens
        m_real = len(input_seq)

        if not (
            self.align_nax_tile
            and isinstance(self.verifier, SpeculativeVerifier)
            and _can_pad_nax_tile(cache, m_real, target_tile=NAX_TILE_M, min_pad_m=NAX_MIN_PAD_M)
        ):
            vres = self.verifier.verify(
                pending_token=pending_token,
                proposal=proposal,
                cache=cache,
                temp=temp,
                top_p=top_p,
                eos_token_ids=eos_set,
                max_new_tokens=max_new_tokens,
                prefix_tokens=prefix_tokens,
                grammar_masks=grammar_masks,
                return_hidden=return_hidden,
                tap_layer_indices=tap_layer_indices,
            )
            return vres, False

        pad = NAX_TILE_M - m_real
        padded_seq = input_seq + [int(pending_token)] * pad
        t0 = time.perf_counter()
        padded_arr = mx.array([padded_seq], dtype=mx.int32)
        full_logits, full_hidden, full_taps = forward_target(
            self.target_model,
            padded_arr,
            cache=cache,
            return_hidden=return_hidden,
            tap_layer_indices=tap_layer_indices,
        )
        # Immediately trim dummy pad KV slots so cache holds strictly the `m_real` real tokens
        trim_cache(cache, pad)

        v_logits = full_logits[:, verify_start:m_real, :]
        v_hidden = full_hidden[:, verify_start:m_real, :] if full_hidden is not None else None
        p_hidden = (
            full_hidden[:, :verify_start, :]
            if (full_hidden is not None and verify_start > 0)
            else None
        )
        v_taps = (
            [t[:, verify_start:m_real, :] for t in full_taps]
            if full_taps is not None
            else None
        )

        if temp <= 0.0:
            res = self.verifier._verify_greedy(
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
            res = self.verifier._verify_stochastic(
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
        return res, True

    def _build_tree_grammar_masks(
        self,
        grammar_controller: Any,
        tree: DraftTree,
        vocab_size: int,
    ) -> list[mx.array | None] | None:
        """Compute exact per-node grammar token masks by cloning `grammar_controller` along tree edges."""
        if grammar_controller is None:
            return None
        root_sim = _grammar_clone(grammar_controller)
        if root_sim is None:
            return None
        node_states: list[Any] = [root_sim]
        masks: list[mx.array | None] = [_grammar_token_mask(root_sim, vocab_size)]
        for i in range(1, tree.num_nodes):
            p = tree.parents[i]
            st = _grammar_clone(node_states[p])
            if st is None:
                return None
            _grammar_advance(st, int(tree.node_tokens[i]))
            node_states.append(st)
            masks.append(_grammar_token_mask(st, vocab_size))
        return masks

    def _run_tree_dflash_step(
        self,
        *,
        pending: int,
        k_budget: int,
        remaining: int,
        vocab_size: int,
        dflash_taps: list[mx.array],
        dflash_cache: list[Any] | None,
        dflash_use_cache: bool,
        cache: Any,
        tap_indices: list[int] | None,
        temp: float,
        top_p: float,
        eos_set: set[int],
        grammar_controller: Any,
    ) -> tuple[VerificationResult, DraftProposal, bool, bool, int, float, Literal["chain", "tree"], int | None]:
        """Run ONE parallel DFlash-2 draft step supporting Tree, Adaptive Chain-vs-Tree (`auto`),
        GPU-L2 fused lattice scoring, and Zero-Tax Pre-Forward MoE Dynamic Tree Sizing (`M* in [2..8]`)."""
        td0 = time.perf_counter()
        if self.moe_dynamic_tree_sizer:
            moe_max_m = (
                min(MOE_MAX_DYNAMIC_M, remaining)
                if not self._user_forced_k
                else min(MOE_MAX_DYNAMIC_M, self.max_spec_tokens + 1, remaining)
            )
            pool_k = max(1, moe_max_m - 1)
        else:
            moe_max_m = k_budget + 1
            pool_k = k_budget

        if hasattr(self.neural_drafter, "forward_hidden"):
            max_b = max(1, int(getattr(self.neural_drafter, "block_size", 16)) - 1)
            b_len = min(max_b, max(pool_k, 1))
            eff_mask = int(getattr(self.neural_drafter, "mask_token_id", 0))
            if eff_mask >= vocab_size:
                eff_mask = vocab_size - 1
            d_inputs = mx.array([[int(pending)] + [eff_mask] * b_len], dtype=mx.int32)
            hidden = self.neural_drafter.forward_hidden(
                d_inputs,
                dflash_taps,
                cache=dflash_cache if dflash_use_cache else None,
                logits_start=1,
            )
            d_logits = self.neural_drafter.compute_logits(hidden)
            pruned = getattr(self.neural_drafter, "pruned_head", None)
            v_ids = pruned.vocab_ids if pruned is not None else None
            selector = getattr(self.neural_drafter, "candidate_selector", None)
        else:
            b_len = min(int(self.neural_drafter.cfg.max_block_size), max(pool_k, 1))
            d_logits = self.neural_drafter(
                mx.array([[int(pending)]], dtype=mx.int32),
                dflash_taps,
                block_size=b_len,
            )
            hidden = mx.zeros((1, b_len, 1), dtype=mx.float32)
            v_ids = None
            selector = None

        lat_temp = max(float(temp), 1.0) if temp > 0.0 else 1.0
        if selector is not None and hasattr(selector, "score_lattice_l2"):
            cand_ids, lattice_lp = selector.score_lattice_l2(
                hidden,
                d_logits,
                int(pending),
                vocab_ids=v_ids,
                temperature=lat_temp,
            )
        else:
            cand_ids, lattice_lp = compute_dflash2_lattice(
                selector,
                hidden,
                d_logits,
                int(pending),
                vocab_ids=v_ids,
                temperature=lat_temp,
            )

        # Adaptive Chain-vs-Tree confidence router (`draft_mode == "auto"`)
        if self.draft_mode == "auto":
            decision = route_chain_or_tree(
                cand_ids,
                lattice_lp,
                max_steps=min(pool_k, b_len),
                confidence_threshold=self.auto_chain_confidence_threshold,
            )
            if decision.mode == "chain":
                chain_toks = list(decision.chain_tokens)
                chosen_m: int | None = None
                if self.moe_dynamic_tree_sizer and len(decision.chain_path_log_probs) >= 2:
                    m_star, _, _ = select_moe_dynamic_tree_size(
                        decision.chain_path_log_probs,
                        min_m=MOE_MIN_DYNAMIC_M,
                        max_m=moe_max_m,
                        num_experts=self._moe_num_experts,
                        top_k_experts=self._moe_top_k_experts,
                    )
                    chain_toks = chain_toks[: max(1, m_star - 1)]
                    chosen_m = 1 + len(chain_toks)
                draft_ms = (time.perf_counter() - td0) * 1000.0
                proposal = DraftProposal(
                    tokens=chain_toks,
                    draft_probs=None,
                    tier="dflash",
                    draft_time_ms=draft_ms,
                )
                v_masks = self._build_verify_grammar_masks(grammar_controller, chain_toks, vocab_size)
                vres, did_pad = self._verify_chain_with_nax_padding(
                    pending_token=pending,
                    proposal=proposal,
                    cache=cache,
                    temp=temp,
                    top_p=top_p,
                    eos_set=eos_set,
                    max_new_tokens=remaining,
                    prefix_tokens=None,
                    grammar_masks=v_masks,
                    return_hidden=False,
                    tap_layer_indices=tap_indices,
                )
                return vres, proposal, False, did_pad, len(chain_toks), 1.0, "chain", chosen_m

        tree = build_dynamic_dflash2_tree(
            int(pending),
            cand_ids,
            lattice_lp,
            num_nodes=pool_k,
        )
        # Zero-tax pre-forward MoE dynamic tree sizer (picks M* in [2..8] BEFORE Layer 0!)
        chosen_tree_m: int | None = None
        if self.moe_dynamic_tree_sizer and tree.num_nodes >= 2:
            m_star, _, _ = select_moe_dynamic_tree_size(
                tree.path_log_probs,
                min_m=MOE_MIN_DYNAMIC_M,
                max_m=moe_max_m,
                num_experts=self._moe_num_experts,
                top_k_experts=self._moe_top_k_experts,
            )
            tree = slice_draft_tree(tree, m_star)
            chosen_tree_m = tree.num_nodes
        draft_ms = (time.perf_counter() - td0) * 1000.0

        m_real = tree.num_nodes
        run_tree = tree
        did_pad = False
        if self.align_nax_tile and _can_pad_nax_tile(
            cache, m_real, target_tile=NAX_TILE_M, min_pad_m=NAX_MIN_PAD_M
        ):
            run_tree = _pad_draft_tree_to_tile(tree, target_tile=NAX_TILE_M)
            did_pad = True

        tv0 = time.perf_counter()
        v_logits_full, v_taps_full = _forward_target_tree_safe(
            self.target_model,
            run_tree,
            cache=cache,
            tap_layer_indices=tap_indices,
        )
        v_logits = v_logits_full[:, :m_real, :]
        v_taps = [t[:, :m_real, :] for t in v_taps_full] if v_taps_full is not None else None

        tree_masks = self._build_tree_grammar_masks(grammar_controller, tree, vocab_size)
        if tree_masks is not None:
            masked_rows = [
                apply_logit_mask(v_logits[0, i], tree_masks[i]) for i in range(m_real)
            ]
            v_logits = mx.stack(masked_rows, axis=0)[None, :, :]

        tie_fallbacks = 0
        acc_taps: list[mx.array] | None = None
        off_chain = False

        if temp <= 0.0 and getattr(self.verifier, "exact_greedy_guard", False) and tree.num_draft_nodes > 0:
            lg = v_logits[0]  # [m_real, V]
            preds_arr = mx.argmax(lg, axis=-1)
            margin_thresh = (
                float(self.verifier.tie_margin)
                if getattr(self.verifier, "tie_margin", None) is not None
                else _default_tie_margin(v_logits.dtype)
            )
            margins_arr: mx.array | None = None
            if margin_thresh > 0.0 and int(lg.shape[-1]) >= 2:
                top2_vals = mx.topk(lg, k=2, axis=-1).astype(mx.float32)
                margins_arr = mx.max(top2_vals, axis=-1) - mx.min(top2_vals, axis=-1)

            eval_list: list[mx.array] = [preds_arr]
            if margins_arr is not None:
                eval_list.append(margins_arr)
            if v_taps is not None:
                eval_list.extend(v_taps)
            mx.eval(*eval_list)

            preds = [int(x) for x in preds_arr.tolist()]
            margins = [float(x) for x in margins_arr.tolist()] if margins_arr is not None else None
            children = tree.children_by_node
            row = 0
            accepted_nodes = [0]
            emitted: list[int] = []
            hit_eos = False

            while len(emitted) < remaining:
                if margins is not None and margins[row] < margin_thresh:
                    # Near-tie under parallel M>1 tiling -> compact prior accepted nodes and run exact M=1!
                    tie_fallbacks = 1
                    self.verifier.tie_guard_fallbacks += 1
                    prior_nodes = accepted_nodes[:-1]
                    _compact_tree_kv_cache_safe(cache, run_tree.num_nodes, prior_nodes)
                    tok_r = mx.array([[int(tree.node_tokens[row])]], dtype=mx.int32)
                    s_logits, _, s_taps = forward_target(
                        self.target_model,
                        tok_r,
                        cache=cache,
                        return_hidden=False,
                        tap_layer_indices=tap_indices,
                    )
                    mask_r = tree_masks[row] if tree_masks is not None else None
                    s_row = apply_logit_mask(s_logits[0, -1, :].astype(mx.float32), mask_r)
                    exact_arr = mx.argmax(s_row)
                    s_evals: list[mx.array] = [exact_arr]
                    if s_taps is not None:
                        s_evals.extend(s_taps)
                    mx.eval(*s_evals)
                    exact_tok = int(exact_arr.item())
                    emitted.append(exact_tok)
                    hit_eos = exact_tok in eos_set
                    if v_taps is not None and s_taps is not None:
                        if prior_nodes:
                            p_idx = mx.array(prior_nodes, dtype=mx.int32)
                            acc_taps = [
                                mx.concatenate([mx.take(vt, p_idx, axis=1), st], axis=1)
                                for vt, st in zip(v_taps, s_taps)
                            ]
                        else:
                            acc_taps = list(s_taps)
                    off_chain = any(accepted_nodes[i] != i for i in range(len(accepted_nodes)))
                    break

                target_tok = preds[row]
                matched_child = -1
                for child in children[row]:
                    if tree.node_tokens[child] == target_tok:
                        matched_child = child
                        break

                emitted.append(target_tok)
                if target_tok in eos_set:
                    hit_eos = True
                    break
                if matched_child < 0 or len(emitted) >= remaining:
                    break
                accepted_nodes.append(matched_child)
                row = matched_child

            if tie_fallbacks == 0:
                keep_nodes = accepted_nodes[: len(emitted)]
                _compact_tree_kv_cache_safe(cache, run_tree.num_nodes, keep_nodes)
                if v_taps is not None:
                    k_idx = mx.array(keep_nodes, dtype=mx.int32)
                    acc_taps = [mx.take(t, k_idx, axis=1) for t in v_taps]
                off_chain = any(keep_nodes[i] != i for i in range(len(keep_nodes)))

            num_acc = max(0, len(emitted) - (0 if (hit_eos and len(accepted_nodes) == len(emitted)) else 1))
            # More exact: number of drafted nodes matched equals len(accepted_nodes) - 1 (capped by len(emitted))
            if tie_fallbacks > 0:
                num_acc = len(accepted_nodes) - 1
            else:
                num_acc = min(len(accepted_nodes) - 1, len(emitted))
            verify_ms = (time.perf_counter() - tv0) * 1000.0
            vres = VerificationResult(
                emitted_tokens=emitted,
                num_drafted=tree.num_draft_nodes,
                num_accepted=num_acc,
                num_rejected=max(0, tree.num_draft_nodes - num_acc),
                accepted_all=(num_acc == tree.num_draft_nodes and tree.num_draft_nodes > 0),
                bonus_token=emitted[-1] if emitted else None,
                hit_eos=hit_eos,
                verify_time_ms=verify_ms,
                target_hidden_taps=acc_taps,
                tie_guard_fallbacks=tie_fallbacks,
            )
        else:
            outcome = (
                verify_tree_greedy(tree, v_logits)
                if temp <= 0.0
                else verify_tree_sampling(tree, v_logits, temp=temp, top_p=top_p)
            )
            raw_emitted = outcome.emitted_tokens
            raw_nodes = outcome.accepted_node_indices
            emitted = []
            hit_eos = False
            for tok in raw_emitted[:remaining]:
                emitted.append(tok)
                if tok in eos_set:
                    hit_eos = True
                    break

            n_keep = len(emitted)
            keep_nodes = raw_nodes[:n_keep]
            _compact_tree_kv_cache_safe(cache, run_tree.num_nodes, keep_nodes)
            if v_taps is not None and keep_nodes:
                k_idx = mx.array(keep_nodes, dtype=mx.int32)
                acc_taps = [mx.take(t, k_idx, axis=1) for t in v_taps]
                mx.eval(*acc_taps)

            off_chain = any(keep_nodes[i] != i for i in range(len(keep_nodes)))
            num_acc = min(outcome.num_accepted_drafts, n_keep)
            verify_ms = (time.perf_counter() - tv0) * 1000.0
            vres = VerificationResult(
                emitted_tokens=emitted,
                num_drafted=tree.num_draft_nodes,
                num_accepted=num_acc,
                num_rejected=max(0, tree.num_draft_nodes - num_acc),
                accepted_all=(num_acc == tree.num_draft_nodes and tree.num_draft_nodes > 0),
                bonus_token=emitted[-1] if emitted else None,
                hit_eos=hit_eos,
                verify_time_ms=verify_ms,
                target_hidden_taps=acc_taps,
                tie_guard_fallbacks=0,
            )

        proposal = DraftProposal(
            tokens=tree.node_tokens[1:],
            draft_probs=None,
            tier="dflash_tree",
            draft_time_ms=draft_ms,
        )
        return (
            vres,
            proposal,
            off_chain,
            did_pad,
            tree.max_depth,
            tree.mean_branching_factor,
            "tree",
            chosen_tree_m,
        )

    def generate(
        self,
        prompt_tokens: Sequence[int] | None = None,
        *,
        prompt_ids: Sequence[int] | None = None,
        max_tokens: int = 128,
        temp: float = 0.0,
        temperature: float | None = None,
        top_p: float = 1.0,
        grammar_controller: Any = None,
        telemetry: StepTelemetry | None = None,
        cache: Any = None,
        eos_token_ids: int | Sequence[int] | set[int] | None = None,
    ) -> GenerationResult:
        """Run end-to-end speculative generation with exact target verification."""
        if prompt_tokens is None:
            if prompt_ids is None:
                raise TypeError("SpeculativeOrchestrator.generate() requires prompt_tokens (or prompt_ids)")
            prompt_tokens = prompt_ids
        if temperature is not None:
            temp = float(temperature)
        prompt = [int(t) for t in prompt_tokens]
        eos_set = _normalize_eos(eos_token_ids) if eos_token_ids is not None else set(self.default_eos)
        tel = telemetry if telemetry is not None else StepTelemetry()
        tel.prompt_tokens = len(prompt)

        tier_counts: dict[str, int] = {}
        tier_drafted: dict[str, int] = {}
        tier_accepted: dict[str, int] = {}
        tie_guard_fallbacks: int = 0
        off_chain_accepts: int = 0
        nax_padded_steps: int = 0
        tree_depths: list[int] = []
        tree_branching: list[float] = []
        auto_chain_steps: int = 0
        auto_tree_steps: int = 0
        moe_dynamic_m_sizes: list[int] = []

        if max_tokens <= 0 or not prompt:
            return GenerationResult(
                tokens=[],
                telemetry=tel,
                tier_counts=tier_counts,
                tier_drafted=tier_drafted,
                tier_accepted=tier_accepted,
                tie_guard_fallbacks=0,
            )

        if cache is None:
            cache = make_cache_for_model(self.target_model)
        cached_prefix = cache_offset(cache)
        tel.cached_prefix_tokens = cached_prefix

        # Seed suffix index & reset neural drafter states
        if self.suffix_drafter is not None:
            self.suffix_drafter.seed(prompt)
        if self._neural_kind == "mtp":
            self.neural_drafter.reset_cache()
        elif self._neural_kind == "small_model":
            self.neural_drafter.reset()

        need_hidden = self._neural_kind == "mtp"
        need_taps = self._neural_kind == "dflash"
        tap_indices = self.tap_layer_indices if need_taps else None
        eff_stream = self._stream

        # ------------------------------------------------------------------
        # 1. Target Prompt Prefill (single fused Metal eval on generation_stream)
        # ------------------------------------------------------------------
        mx.reset_peak_memory()
        t_prefill0 = time.perf_counter()
        active_prompt = prompt[cached_prefix:] if cached_prefix < len(prompt) else prompt[-1:]
        with mx.stream(eff_stream):
            prompt_arr = mx.array([active_prompt], dtype=mx.int32)
            p_logits, p_hidden, p_taps = forward_target(
                self.target_model,
                prompt_arr,
                cache=cache,
                return_hidden=need_hidden,
                tap_layer_indices=tap_indices,
            )
            last_logits = p_logits[0, -1, :]
            vocab_size = int(last_logits.shape[-1])
            mask0 = _grammar_token_mask(grammar_controller, vocab_size)
            pending_arr = _sample_token_gpu(last_logits, temp=temp, top_p=top_p, mask=mask0)
            eval_items: list[mx.array] = [pending_arr]
            if p_hidden is not None:
                eval_items.append(p_hidden)
            if p_taps is not None:
                eval_items.extend(p_taps)
            mx.eval(*eval_items)
            pending = int(pending_arr.item())

        prefill_ms = (time.perf_counter() - t_prefill0) * 1000.0
        tel.prefill_time_ms = prefill_ms
        tel.ttft_ms = prefill_ms

        generated: list[int] = [pending]
        full_sequence: list[int] = prompt + [pending]
        tel.decode_steps = 1
        _grammar_advance(grammar_controller, pending)
        if self.suffix_drafter is not None:
            self.suffix_drafter.update([pending])

        # Seed MTP KV cache on prompt hidden states
        last_hidden: mx.array | None = None
        if need_hidden and p_hidden is not None:
            self.neural_drafter.prefill(p_hidden, active_prompt)
            last_hidden = p_hidden[:, -1:, :]

        # Maintain incremental KV cache for DFlash-2 (zero redundant fc/k/v recomputation!)
        # or rolling tap window fallback for cacheless synthetic DFlashBlockDrafter.
        dflash_use_cache = bool(need_taps and hasattr(self.neural_drafter, "make_cache"))
        dflash_cache: list[Any] | None = self.neural_drafter.make_cache() if dflash_use_cache else None
        dflash_taps: list[mx.array] | None = None
        if need_taps:
            if p_taps is not None:
                dflash_taps = list(p_taps) if dflash_use_cache else self._append_taps(None, p_taps)
            elif p_hidden is not None:
                dflash_taps = [p_hidden] if dflash_use_cache else [p_hidden[:, -128:, :]]

        # Queue of un-ingested prefix tokens accumulated during Grammar Jump-Forward
        queued_prefix: list[int] = []
        calibrated_dflash_ms: float | None = None

        # ------------------------------------------------------------------
        # 2. Main Speculative Decode Loop (dedicated generation_stream)
        # ------------------------------------------------------------------
        t_dec0 = time.perf_counter()
        with mx.stream(eff_stream):
            while len(generated) < max_tokens and pending not in eos_set:
                t_step0 = time.perf_counter()

                # Step A: Optional Grammar Jump-Forward (forced deterministic tokens -> 0 forward passes!)
                if grammar_controller is not None:
                    forced = _grammar_jump_forward(grammar_controller)
                    if forced:
                        remaining = max_tokens - len(generated)
                        applied: list[int] = []
                        for tok in forced[:remaining]:
                            applied.append(tok)
                            _grammar_advance(grammar_controller, tok)
                            if tok in eos_set:
                                break
                        if applied:
                            tel.jump_forward_tokens += len(applied)
                            tier_counts["jump"] = tier_counts.get("jump", 0) + 1
                            generated.extend(applied)
                            full_sequence.extend(applied)
                            if self.suffix_drafter is not None:
                                self.suffix_drafter.update(applied)
                            # Queue old pending + all forced except the last one; last forced becomes pending
                            queued_prefix.append(pending)
                            queued_prefix.extend(applied[:-1])
                            pending = applied[-1]
                            if (
                                len(generated) >= max_tokens
                                or pending in eos_set
                                or _grammar_is_stopped(grammar_controller)
                            ):
                                break

                if _grammar_is_stopped(grammar_controller):
                    break

                remaining = max_tokens - len(generated)
                if remaining <= 0:
                    break

                # Step B: Determine adaptive draft length K* via M5 Pro RidgeAdaptiveController
                max_allowed_k = min(self.max_spec_tokens, remaining - 1)
                k_budget = min(self.controller.next_k(), max_allowed_k) if max_allowed_k > 0 else 0

                # Step C: Cascade Drafting (Tier 0: Suffix CPU lookup -> Tier 1: Neural Drafter)
                proposal: DraftProposal | None = None
                is_parallel_draft = True

                if k_budget > 0 and self.suffix_drafter is not None:
                    suf_prop = self.suffix_drafter.propose(full_sequence, max_draft=k_budget)
                    if len(suf_prop.tokens) >= self.min_suffix_draft:
                        # Validate suffix tokens against grammar if constrained
                        if grammar_controller is not None:
                            valid_toks = _grammar_validate_prefix(
                                grammar_controller, suf_prop.tokens, vocab_size
                            )
                            suf_prop = DraftProposal(
                                tokens=valid_toks,
                                draft_probs=None,
                                tier="suffix",
                                draft_time_ms=suf_prop.draft_time_ms,
                            )
                        if len(suf_prop.tokens) >= self.min_suffix_draft:
                            proposal = suf_prop
                            is_parallel_draft = True

                # Production Tree / Adaptive Auto Chain-vs-Tree DFlash-2 path (`draft_mode in ("tree", "auto")`)
                use_tree_step = (
                    self.draft_mode in ("tree", "auto")
                    and proposal is None
                    and k_budget > 0
                    and self._neural_kind == "dflash"
                    and dflash_taps is not None
                    and not queued_prefix
                    and _supports_tree_forward(self.target_model)
                    and (grammar_controller is None or _grammar_clone(grammar_controller) is not None)
                )

                if use_tree_step:
                    assert dflash_taps is not None
                    (
                        vres,
                        proposal,
                        off_chain,
                        did_pad,
                        t_depth,
                        t_branch,
                        routed_mode,
                        chosen_moe_m,
                    ) = self._run_tree_dflash_step(
                        pending=pending,
                        k_budget=k_budget,
                        remaining=remaining,
                        vocab_size=vocab_size,
                        dflash_taps=dflash_taps,
                        dflash_cache=dflash_cache,
                        dflash_use_cache=dflash_use_cache,
                        cache=cache,
                        tap_indices=tap_indices,
                        temp=temp,
                        top_p=top_p,
                        eos_set=eos_set,
                        grammar_controller=grammar_controller,
                    )
                    if dflash_use_cache:
                        dflash_taps = None
                    if off_chain:
                        off_chain_accepts += 1
                    if did_pad:
                        nax_padded_steps += 1
                    if self.draft_mode == "auto":
                        if routed_mode == "chain":
                            auto_chain_steps += 1
                        else:
                            auto_tree_steps += 1
                    if chosen_moe_m is not None:
                        moe_dynamic_m_sizes.append(chosen_moe_m)
                    if routed_mode == "tree":
                        tree_depths.append(t_depth)
                        tree_branching.append(t_branch)
                    draft_toks = proposal.tokens
                    verify_prefix = None
                    is_parallel_draft = True

                # Fast Zero-Bubble Async Draft+Verify Pipeline for DFlash-2 greedy unconstrained chain decode:
                # Step 1 calibrates true draft_ms vs verify_ms for RidgeAdaptiveController; all
                # subsequent steps overlap 30B verify graph construction with DFlash-2 Metal execution
                # so GPU transitions seamlessly from drafter -> 30B verifier with ONE host sync!
                elif (
                    proposal is None
                    and k_budget > 0
                    and calibrated_dflash_ms is not None
                    and self._neural_kind == "dflash"
                    and dflash_taps is not None
                    and not queued_prefix
                    and temp <= 0.0
                    and grammar_controller is None
                    and hasattr(self.neural_drafter, "propose_block_async")
                    and hasattr(self.verifier, "build_greedy_verify_graph")
                ):
                    t_draft0 = time.perf_counter()
                    path_ids, _ = self.neural_drafter.propose_block_async(
                        last_token=pending,
                        target_hidden_taps=dflash_taps,
                        block_size=k_budget,
                        temp=0.0,
                        top_p=top_p,
                        cache=dflash_cache if dflash_use_cache else None,
                    )
                    if dflash_use_cache:
                        dflash_taps = None
                    # Start DFlash-2 on Metal immediately while CPU builds the target verify graph!
                    mx.async_eval(path_ids)

                    # Enqueue target verify graph right behind DFlash-2 on the same Metal stream!
                    # Pad `6 <= M < 16` to `M = 16` on dense models to engage M5's 16-row NAX tile!
                    m_real = k_budget + 1
                    async_pad = 0
                    if self.align_nax_tile and _can_pad_nax_tile(
                        cache, m_real, target_tile=NAX_TILE_M, min_pad_m=NAX_MIN_PAD_M
                    ):
                        async_pad = NAX_TILE_M - m_real
                        pad_cols = mx.full((1, async_pad), int(pending), dtype=mx.int32)
                        input_arr = mx.concatenate(
                            [mx.array([[int(pending)]], dtype=mx.int32), path_ids, pad_cols], axis=1
                        )
                        nax_padded_steps += 1
                    else:
                        input_arr = mx.concatenate(
                            [mx.array([[int(pending)]], dtype=mx.int32), path_ids], axis=1
                        )

                    if async_pad > 0:
                        full_logits, full_hidden, full_taps = forward_target(
                            self.target_model,
                            input_arr,
                            cache=cache,
                            return_hidden=need_hidden,
                            tap_layer_indices=tap_indices,
                        )
                        trim_cache(cache, async_pad)
                        v_logits = full_logits[:, :m_real, :]
                        v_hidden = full_hidden[:, :m_real, :] if full_hidden is not None else None
                        p_hidden = None
                        v_taps = [t[:, :m_real, :] for t in full_taps] if full_taps is not None else None
                        logits_2d = v_logits[0]
                        preds_arr = mx.argmax(logits_2d, axis=-1)
                        margins_arr = None
                        margin_thresh = 0.0
                        if self.verifier.exact_greedy_guard and k_budget > 0:
                            margin_thresh = (
                                float(self.verifier.tie_margin)
                                if self.verifier.tie_margin is not None
                                else _default_tie_margin(v_logits.dtype)
                            )
                            if margin_thresh > 0.0 and int(logits_2d.shape[-1]) >= 2:
                                top2_vals = mx.topk(logits_2d, k=2, axis=-1).astype(mx.float32)
                                margins_arr = mx.max(top2_vals, axis=-1) - mx.min(top2_vals, axis=-1)
                    else:
                        preds_arr, margins_arr, margin_thresh, v_hidden, p_hidden, v_taps = (
                            self.verifier.build_greedy_verify_graph(
                                input_arr,
                                verify_start=0,
                                k=k_budget,
                                cache=cache,
                                grammar_masks=None,
                                return_hidden=need_hidden,
                                tap_layer_indices=tap_indices,
                            )
                        )
                    verify_async_items: list[mx.array] = [preds_arr]
                    if margins_arr is not None:
                        verify_async_items.append(margins_arr)
                    if v_hidden is not None:
                        verify_async_items.append(v_hidden)
                    if v_taps is not None:
                        verify_async_items.extend(v_taps)
                    # Single host sync materializing BOTH draft path and target verify predictions!
                    mx.eval(path_ids, *verify_async_items)

                    draft_toks = [int(t) for t in path_ids[0].tolist()]
                    verify_prefix = None
                    is_parallel_draft = True

                    vres = self.verifier.finalize_greedy_verify(
                        input_seq=[int(pending)] + draft_toks,
                        verify_start=0,
                        draft_tokens=draft_toks,
                        preds_arr=preds_arr,
                        margins_arr=margins_arr,
                        margin_thresh=margin_thresh,
                        v_hidden=v_hidden,
                        p_hidden=p_hidden,
                        v_taps=v_taps,
                        cache=cache,
                        eos_set=eos_set,
                        grammar_masks=None,
                        return_hidden=need_hidden,
                        tap_layer_indices=tap_indices,
                    )
                    total_ms = (time.perf_counter() - t_draft0) * 1000.0
                    est_draft_ms = min(calibrated_dflash_ms, 0.35 * total_ms)
                    vres.verify_time_ms = max(total_ms - est_draft_ms, 0.01)
                    proposal = DraftProposal(
                        tokens=draft_toks,
                        draft_probs=None,
                        tier="dflash",
                        draft_time_ms=est_draft_ms,
                    )
                else:
                    if proposal is None and k_budget > 0 and self.neural_drafter is not None and not queued_prefix:
                        if self._neural_kind == "dflash" and dflash_taps is not None:
                            # Single parallel forward pass block diffusion (DFlash-2 / DSpark)
                            def _dflash_mask(pos_i: int, _row: mx.array) -> mx.array | None:
                                if grammar_controller is None or pos_i > 0:
                                    return None
                                return _grammar_token_mask(grammar_controller, vocab_size)

                            if dflash_use_cache:
                                proposal = self.neural_drafter.propose_block(
                                    last_token=pending,
                                    target_hidden_taps=dflash_taps,
                                    block_size=k_budget,
                                    temp=temp,
                                    top_p=top_p,
                                    grammar_mask_fn=_dflash_mask if grammar_controller is not None else None,
                                    cache=dflash_cache,
                                )
                                # Newly appended taps are now stored inside dflash_cache
                                dflash_taps = None
                            else:
                                proposal = self.neural_drafter.propose_block(
                                    last_token=pending,
                                    target_hidden_taps=dflash_taps,
                                    block_size=k_budget,
                                    temp=temp,
                                    top_p=top_p,
                                    grammar_mask_fn=_dflash_mask if grammar_controller is not None else None,
                                )
                            if calibrated_dflash_ms is None and proposal is not None:
                                calibrated_dflash_ms = proposal.draft_time_ms
                            is_parallel_draft = True

                        elif self._neural_kind == "mtp" and last_hidden is not None:
                            # 1-layer shortlisted MTP / EAGLE-3 drafter
                            def _mtp_mask(pos_i: int, shortlist_ids: mx.array) -> mx.array | None:
                                if grammar_controller is None or pos_i > 0:
                                    return None
                                full_m = _grammar_token_mask(grammar_controller, vocab_size)
                                return full_m[shortlist_ids] if full_m is not None else None

                            proposal = self.neural_drafter.propose(
                                last_hidden=last_hidden,
                                last_token=pending,
                                max_draft=k_budget,
                                temp=temp,
                                top_p=top_p,
                                grammar_mask_fn=_mtp_mask if grammar_controller is not None else None,
                                eos_token_ids=eos_set,
                            )
                            is_parallel_draft = False

                        elif self._neural_kind == "small_model":
                            proposal = self.neural_drafter.propose(
                                full_sequence=full_sequence,
                                max_draft=k_budget,
                                temp=temp,
                                top_p=top_p,
                                eos_token_ids=eos_set,
                                grammar_controller=grammar_controller,
                            )
                            is_parallel_draft = False

                        elif self._neural_kind == "custom":
                            proposal = self.neural_drafter.propose(
                                full_sequence,
                                k_budget,
                                temp=temp,
                                top_p=top_p,
                            )
                            is_parallel_draft = False

                    # Step D: Parallel Target Verification (also batch-ingests any queued jump-forward tokens!)
                    draft_toks = proposal.tokens if proposal is not None else []
                    v_masks = self._build_verify_grammar_masks(grammar_controller, draft_toks, vocab_size)

                    # For MTP, if jump-forward queued extra tokens, sync them after target gives their hiddens
                    verify_prefix = queued_prefix if queued_prefix else None
                    queued_prefix = []

                    vres, did_pad = self._verify_chain_with_nax_padding(
                        pending_token=pending,
                        proposal=proposal,
                        cache=cache,
                        temp=temp,
                        top_p=top_p,
                        eos_set=eos_set,
                        max_new_tokens=remaining,
                        prefix_tokens=verify_prefix,
                        grammar_masks=v_masks,
                        return_hidden=need_hidden,
                        tap_layer_indices=tap_indices,
                    )
                    if did_pad:
                        nax_padded_steps += 1

                # Step E: Update controller, drafter states, grammar state, and telemetry
                tie_guard_fallbacks += vres.tie_guard_fallbacks
                tier = proposal.tier if (proposal is not None and vres.num_drafted > 0) else "target_ar"
                draft_ms = proposal.draft_time_ms if proposal is not None else 0.0

                self.controller.observe(
                    num_drafted=vres.num_drafted,
                    num_accepted=vres.num_accepted,
                    verify_time_ms=vres.verify_time_ms,
                    draft_time_ms=draft_ms,
                    parallel_draft=is_parallel_draft,
                )

                tier_counts[tier] = tier_counts.get(tier, 0) + 1
                tier_drafted[tier] = tier_drafted.get(tier, 0) + vres.num_drafted
                tier_accepted[tier] = tier_accepted.get(tier, 0) + vres.num_accepted

                tel.decode_steps += 1
                tel.spec_draft_tokens += vres.num_drafted
                tel.spec_accepted_tokens += vres.num_accepted

                emitted = vres.emitted_tokens
                if not emitted:
                    break

                kept_emitted: list[int] = []
                for tok in emitted:
                    kept_emitted.append(tok)
                    _grammar_advance(grammar_controller, tok)
                    if _grammar_is_stopped(grammar_controller):
                        break
                emitted = kept_emitted
                generated.extend(emitted)
                full_sequence.extend(emitted)
                if self.suffix_drafter is not None:
                    self.suffix_drafter.update(emitted)

                # Sync neural drafter caches cleanly
                if self._neural_kind == "small_model" and tier == "small_model":
                    self.neural_drafter.sync_after_verify(vres.num_accepted)
                elif self._neural_kind == "mtp" and last_hidden is not None:
                    if verify_prefix and vres.prefix_hiddens is not None:
                        acc_seq = list(verify_prefix) + [pending] + draft_toks[: vres.num_accepted]
                        combined_h = (
                            mx.concatenate([vres.prefix_hiddens, vres.accepted_hiddens], axis=1)
                            if vres.accepted_hiddens is not None
                            else vres.prefix_hiddens
                        )
                        self.neural_drafter.sync_accepted(
                            prev_hidden=last_hidden,
                            accepted_tokens=acc_seq,
                            target_hiddens=combined_h,
                        )
                    else:
                        acc_seq = [pending] + draft_toks[: vres.num_accepted]
                        self.neural_drafter.sync_accepted(
                            prev_hidden=last_hidden,
                            accepted_tokens=acc_seq,
                            target_hiddens=vres.accepted_hiddens,
                        )
                    if vres.last_hidden is not None:
                        last_hidden = vres.last_hidden
                elif self._neural_kind == "dflash" and vres.target_hidden_taps is not None:
                    if dflash_use_cache:
                        dflash_taps = (
                            list(vres.target_hidden_taps)
                            if dflash_taps is None
                            else [
                                mx.concatenate([a, b], axis=1)
                                for a, b in zip(dflash_taps, vres.target_hidden_taps)
                            ]
                        )
                    else:
                        dflash_taps = self._append_taps(dflash_taps, vres.target_hidden_taps)

                step_ms = (time.perf_counter() - t_step0) * 1000.0
                per_tok_itl = step_ms / max(1, len(emitted))
                tel.itl_ms.extend([per_tok_itl] * len(emitted))

                pending = emitted[-1]
                if vres.hit_eos or pending in eos_set or _grammar_is_stopped(grammar_controller):
                    break

        tel.decode_time_ms = (time.perf_counter() - t_dec0) * 1000.0
        if len(generated) == 1 and tel.decode_time_ms <= 0.0:
            tel.decode_time_ms = prefill_ms
        tel.generated_tokens = len(generated)
        tel.peak_memory_bytes = max(tel.peak_memory_bytes, int(mx.get_peak_memory()))

        return GenerationResult(
            tokens=generated,
            telemetry=tel,
            tier_counts=tier_counts,
            tier_drafted=tier_drafted,
            tier_accepted=tier_accepted,
            tie_guard_fallbacks=tie_guard_fallbacks,
            off_chain_accepts=off_chain_accepts,
            nax_padded_steps=nax_padded_steps,
            mean_tree_depth=(sum(tree_depths) / len(tree_depths)) if tree_depths else 0.0,
            mean_branching_factor=(sum(tree_branching) / len(tree_branching)) if tree_branching else 0.0,
            auto_chain_steps=auto_chain_steps,
            auto_tree_steps=auto_tree_steps,
            moe_dynamic_m_sizes=moe_dynamic_m_sizes,
        )
