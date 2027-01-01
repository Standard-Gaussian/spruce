"""Tests for Split-Layer Expert-Coalesced MoE Speculative Tree Verification.

Covers:
  1. Cost model calibration (`predicted_moe_cost_ratio`, `predicted_verify_ms`) & config checks.
  2. Connected-subtree remapping, ancestor-mask invariants, and greedy expert-coalesced pruning.
  3. Vectorized boolean tree attention mask exact equivalence vs `tree_dflash` reference.
  4. Ring-safe KV compaction across linear, circular wrap-around (`RollbackRotatingKVCache`),
     and quantized (`QuantizedRollbackKVCache`) caches.
  5. Synthetic 4-layer `gemma4_text.Model` MoE tests:
     - Exact unsplit equivalence vs stock `model(x, cache=cache)` (sliding + global + `ProportionalRoPE` + `k_eq_v` + `SwitchGLU`)
     - Exact split-layer `pre_ffn_prune=True` & `False` equivalence vs direct pruned forward
     - Multi-step greedy 100% bit-exact parity across sliding-window wrap-around
     - Lossless SpecInfer stochastic tree sampling distribution invariance
  6. Candidate tree producers (`SuffixTreeDrafter` & `build_calibrated_tree_from_position_tables`).
  7. Live 30-layer `Gemma-4-26B-A4B-it-QAT-MLX-4bit` split-layer equivalence & greedy parity test.
"""

from __future__ import annotations

import gc
import math

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models import gemma4_text

from sg_infer.config import resolve_local_model
from sg_infer.engine.cache.rollback_cache import (
    QuantizedRollbackKVCache,
    RollbackKVCache,
    RollbackRotatingKVCache,
)
from sg_infer.engine.speculative.moe_coalesced_tree import (
    CoalescedTreeConfig,
    Gemma4SplitLayerVerifier,
    SuffixTreeDrafter,
    build_calibrated_tree_from_position_tables,
    build_vectorized_tree_bool_mask,
    calibrate_drafter_position_tables,
    compact_tree_kv_cache_safe,
    predicted_moe_cost_ratio,
    predicted_verify_ms,
    prune_tree_by_expert_coalescing,
    remap_draft_subtree,
    select_static_probability_subtree,
)
from sg_infer.engine.speculative.tree_dflash import (
    DraftTree,
    build_chain_tree,
    build_tree_attention_bool_mask,
)

# ---------------------------------------------------------------------------
# Helpers: Synthetic Gemma-4 MoE Model & Branching Test Trees
# ---------------------------------------------------------------------------


def _make_branching_tree_16() -> DraftTree:
    """Build a valid 16-node branching DraftTree (depth 0..3) with distinct probabilities."""
    # Topology:
    # 0 (root)
    # ├── 1 (p=0.65) -> 5 (0.50) -> 10 (0.40), 11 (0.08)
    # │              -> 6 (0.12) -> 12 (0.09)
    # ├── 2 (p=0.20) -> 7 (0.14) -> 13 (0.07)
    # │              -> 8 (0.05)
    # ├── 3 (p=0.10) -> 9 (0.06) -> 14 (0.03), 15 (0.02)
    # └── 4 (p=0.04)
    tokens = [10, 21, 22, 23, 24, 31, 32, 33, 34, 35, 41, 42, 43, 44, 45, 46]
    parents = [-1, 0, 0, 0, 0, 1, 1, 2, 2, 3, 5, 5, 6, 7, 9, 9]
    probs = [
        1.0,
        0.65,
        0.20,
        0.10,
        0.04,
        0.50,
        0.12,
        0.14,
        0.05,
        0.06,
        0.40,
        0.08,
        0.09,
        0.07,
        0.03,
        0.02,
    ]
    depths: list[int] = [0]
    ancestors: list[int] = [1]
    for i in range(1, len(tokens)):
        p = parents[i]
        depths.append(depths[p] + 1)
        ancestors.append(ancestors[p] | (1 << i))
    lps = [0.0 if i == 0 else math.log(probs[i]) for i in range(len(probs))]
    tree = DraftTree(
        node_tokens=tokens,
        parents=parents,
        depths=depths,
        ancestor_masks=ancestors,
        path_log_probs=lps,
    )
    assert tree.is_valid_connected_tree()
    return tree


def _make_synthetic_gemma4_moe(
    *,
    seed: int = 7,
    num_layers: int = 4,
    sliding_window: int = 16,
    vocab_size: int = 128,
) -> gemma4_text.Model:
    """Create a real 4-layer `mlx_lm.models.gemma4_text.Model` with MoE + sliding + global layers."""
    mx.random.seed(seed)
    layer_types = ["sliding_attention"] * (num_layers - 1) + ["full_attention"]
    args = gemma4_text.ModelArgs(
        hidden_size=64,
        num_hidden_layers=num_layers,
        intermediate_size=96,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=1,
        head_dim=16,
        global_head_dim=32,
        rms_norm_eps=1e-6,
        vocab_size=vocab_size,
        vocab_size_per_layer_input=vocab_size,
        num_kv_shared_layers=0,
        hidden_size_per_layer_input=0,
        sliding_window=sliding_window,
        attention_k_eq_v=True,
        final_logit_softcapping=30.0,
        use_double_wide_mlp=False,
        enable_moe_block=True,
        num_experts=16,
        top_k_experts=4,
        moe_intermediate_size=32,
        layer_types=layer_types,
        tie_word_embeddings=True,
    )
    model = gemma4_text.Model(args)
    mx.eval(model.parameters())
    return model


# ---------------------------------------------------------------------------
# 1. Cost Model & Configuration Tests
# ---------------------------------------------------------------------------


def test_config_validation_and_m5_pro_cost_curve():
    with pytest.raises(ValueError):
        CoalescedTreeConfig(probe_layers=-1)
    with pytest.raises(ValueError):
        CoalescedTreeConfig(min_nodes=0)
    with pytest.raises(ValueError):
        CoalescedTreeConfig(min_nodes=8, max_nodes=4)
    with pytest.raises(ValueError):
        CoalescedTreeConfig(target_pruned_nodes=0)

    # Verify M5 Pro Gemma-4 empirical curve fit (M=1,2,4,8,16 -> 1.00, 1.10, 1.46, 1.97, 3.17)
    empirical = [
        (1, 8.00, 1.00),
        (2, 13.68, 1.10),
        (4, 21.10, 1.46),
        (8, 29.80, 1.97),
        (16, 39.37, 3.17),
    ]
    preds = [predicted_moe_cost_ratio(m, e) for m, e, _ in empirical]
    assert preds[0] == pytest.approx(1.0, abs=1e-6)
    assert preds[-1] == pytest.approx(3.16, abs=0.05)
    # Strictly monotonic with (M, E_eff)
    assert all(preds[i] < preds[i + 1] for i in range(len(preds) - 1))

    cfg = CoalescedTreeConfig(probe_layers=2, pre_ffn_prune=True)
    ms_small = predicted_verify_ms(
        4, 18.0, config=cfg, num_layers=30, stage1_nodes=16, stage1_e_eff=38.0
    )
    ms_large = predicted_verify_ms(
        16, 38.0, config=cfg, num_layers=30, stage1_nodes=16, stage1_e_eff=38.0
    )
    assert ms_small < ms_large * 0.65


# ---------------------------------------------------------------------------
# 2. Connected-Subtree Remapping & Expert-Coalesced Pruning Tests
# ---------------------------------------------------------------------------


def test_remap_draft_subtree_invariants_and_rejection():
    tree = _make_branching_tree_16()

    # Valid ancestor-closed off-chain subset: {0, 1, 2, 5, 7, 13}
    kept = [0, 1, 2, 5, 7, 13]
    sub = remap_draft_subtree(tree, kept)
    assert sub.is_valid_connected_tree()
    assert sub.num_nodes == len(kept)
    assert sub.node_tokens == [tree.node_tokens[i] for i in kept]
    assert sub.depths == [tree.depths[i] for i in kept]
    # Node 13 had parent 7 -> old_to_new: {0:0, 1:1, 2:2, 5:3, 7:4, 13:5}
    assert sub.parents == [-1, 0, 0, 1, 2, 4]
    # Verify exact ancestor relation preserved for every pair
    for new_i, old_i in enumerate(kept):
        for new_j, old_j in enumerate(kept):
            orig_anc = bool((tree.ancestor_masks[old_i] >> old_j) & 1)
            new_anc = bool((sub.ancestor_masks[new_i] >> new_j) & 1)
            assert new_anc == orig_anc

    # Rejects missing root
    with pytest.raises(ValueError, match="root node 0"):
        remap_draft_subtree(tree, [1, 5])
    # Rejects disconnected / non-ancestor-closed subset (node 13 without parent 7)
    with pytest.raises(ValueError, match="not ancestor-closed"):
        remap_draft_subtree(tree, [0, 2, 13])


def test_expert_coalescing_prefers_shared_experts_and_prunes_outliers():
    tree = _make_branching_tree_16()
    # Construct 2-layer router IDs [2, 16, 4]:
    # - Root 0, trunk {1, 5, 10}, AND sibling 3 -> 9 share experts {0, 1, 2, 3} (ZERO extra DRAM!)
    # - Sibling 2 -> 7 -> 13 and others wake completely disjoint outlier experts!
    routes = np.zeros((2, 16, 4), dtype=np.int32)
    shared = [0, 1, 2, 3]
    for li in range(2):
        for v in (0, 1, 5, 10, 3, 9):
            routes[li, v] = shared
        # Disjoint high-cost outlier experts for nodes 2, 4, 6, 7, 8, 11, 12, 13, 14, 15
        next_exp = 8
        for v in (2, 4, 6, 7, 8, 11, 12, 13, 14, 15):
            routes[li, v] = [next_exp, next_exp + 1, next_exp + 2, next_exp + 3]
            next_exp += 4

    # Fixed target=6: probability-only static keeps node 2 (p=0.20) over node 3 (p=0.10),
    # whereas expert-coalesced keeps coalesced {0, 1, 5, 10, 3, 9} with ZERO extra experts!
    static_6 = select_static_probability_subtree(tree, target_nodes=6)
    assert 2 in static_6.kept_indices

    cfg_fixed = CoalescedTreeConfig(
        probe_layers=2,
        target_pruned_nodes=6,
        top_k_experts=4,
        lambda_e=2.0,
        lambda_m=0.5,
    )
    res_fixed = prune_tree_by_expert_coalescing(tree, routes, config=cfg_fixed)
    assert res_fixed.pruned_tree.is_valid_connected_tree()
    assert res_fixed.pruned_nodes == 6
    assert set(res_fixed.kept_indices) == {0, 1, 5, 10, 3, 9}
    assert res_fixed.prefix_e_eff_after == pytest.approx(4.0, abs=1e-6)
    assert res_fixed.prefix_e_eff_before > 40.0
    assert res_fixed.expert_reduction_pct > 85.0

    # Dynamic budget stops automatically once only high-expert low-p outliers remain!
    cfg_dyn = CoalescedTreeConfig(
        probe_layers=2,
        target_pruned_nodes=None,
        min_nodes=3,
        max_nodes=12,
        top_k_experts=4,
        lambda_e=1.5,
        lambda_m=0.5,
    )
    res_dyn = prune_tree_by_expert_coalescing(tree, routes, config=cfg_dyn)
    assert res_dyn.pruned_tree.is_valid_connected_tree()
    assert 3 <= res_dyn.pruned_nodes <= 7
    assert res_dyn.objective_after > res_dyn.objective_before
    # All kept nodes must include the cheap shared-expert trunk {0, 1, 5, 10}
    assert {0, 1, 5, 10}.issubset(set(res_dyn.kept_indices))


def test_vectorized_tree_bool_mask_matches_reference():
    tree = _make_branching_tree_16()
    for hist_len in (0, 5, 16, 40):
        for win in (None, 8, 16, 32):
            vec = build_vectorized_tree_bool_mask(tree, hist_len, sliding_window=win)
            ref = build_tree_attention_bool_mask(tree, hist_len, sliding_window=win)
            mx.eval(vec, ref)
            assert vec.shape == ref.shape
            assert bool(mx.all(vec == ref).item())


# ---------------------------------------------------------------------------
# 3. Ring-Safe KV Cache Compaction Parity Tests
# ---------------------------------------------------------------------------


def test_compact_tree_kv_cache_linear_and_rotating_wraparound():
    mx.random.seed(99)
    # A. Linear RollbackKVCache off-chain compaction + empty rollback
    lin = RollbackKVCache()
    k_pre = mx.random.normal((1, 2, 10, 8))
    v_pre = mx.random.normal((1, 2, 10, 8))
    lin.update_and_fetch(k_pre, v_pre)

    k_tree = mx.random.normal((1, 2, 8, 8))
    v_tree = mx.random.normal((1, 2, 8, 8))
    lin.update_and_fetch(k_tree, v_tree)
    assert lin.offset == 18

    kept = [0, 2, 5, 7]
    trimmed = compact_tree_kv_cache_safe(lin, tree_size=8, kept_indices=kept)
    assert trimmed == 4
    assert lin.offset == 14
    k_got, v_got = lin.keys_and_values()
    k_exp = mx.concatenate([k_pre, mx.take(k_tree, mx.array(kept, dtype=mx.int32), axis=2)], axis=2)
    v_exp = mx.concatenate([v_pre, mx.take(v_tree, mx.array(kept, dtype=mx.int32), axis=2)], axis=2)
    mx.eval(k_got, v_got, k_exp, v_exp)
    assert float(mx.max(mx.abs(k_got - k_exp)).item()) == 0.0
    assert float(mx.max(mx.abs(v_got - v_exp)).item()) == 0.0

    # Empty rollback (kept=[])
    lin.update_and_fetch(k_tree, v_tree)
    assert compact_tree_kv_cache_safe(lin, tree_size=8, kept_indices=[]) == 8
    assert lin.offset == 14

    # B. Circular RollbackRotatingKVCache PAST wrap-around (max_size=12, prefix=20, tree=8)
    rot = RollbackRotatingKVCache(max_size=12, keep=0, max_spec_tokens=16)
    ref_rot = RollbackRotatingKVCache(max_size=12, keep=0, max_spec_tokens=16)
    k_hist = mx.random.normal((1, 2, 20, 8))
    v_hist = mx.random.normal((1, 2, 20, 8))
    for i in range(20):
        rot.update_and_fetch(k_hist[:, :, i : i + 1, :], v_hist[:, :, i : i + 1, :])
        ref_rot.update_and_fetch(k_hist[:, :, i : i + 1, :], v_hist[:, :, i : i + 1, :])

    # Write 8 tree nodes crossing ring wrap boundary, then compact off-chain [0, 3, 6]
    k_t2 = mx.random.normal((1, 2, 8, 8))
    v_t2 = mx.random.normal((1, 2, 8, 8))
    rot.update_and_fetch(k_t2, v_t2)
    assert rot.offset == 28
    kept2 = [0, 3, 6]
    compact_tree_kv_cache_safe(rot, tree_size=8, kept_indices=kept2)
    assert rot.offset == 23

    # Reference receives ONLY the accepted tokens sequentially
    for idx in kept2:
        ref_rot.update_and_fetch(k_t2[:, :, idx : idx + 1, :], v_t2[:, :, idx : idx + 1, :])
    rk, rv = rot.keys_and_values()
    ek, ev = ref_rot.keys_and_values()
    mx.eval(rk, rv, ek, ev)
    assert float(mx.max(mx.abs(rk - ek)).item()) == 0.0
    assert float(mx.max(mx.abs(rv - ev)).item()) == 0.0

    # C. QuantizedRollbackKVCache (sliding ring wrap-around)
    qrot = QuantizedRollbackKVCache(bits=4, group_size=64, max_size=12, keep=0, max_spec_tokens=16)
    qref = QuantizedRollbackKVCache(bits=4, group_size=64, max_size=12, keep=0, max_spec_tokens=16)
    kh64 = mx.random.normal((1, 2, 18, 64))
    vh64 = mx.random.normal((1, 2, 18, 64))
    for i in range(18):
        qrot.update_and_fetch(kh64[:, :, i : i + 1, :], vh64[:, :, i : i + 1, :])
        qref.update_and_fetch(kh64[:, :, i : i + 1, :], vh64[:, :, i : i + 1, :])
    kt64 = mx.random.normal((1, 2, 6, 64))
    vt64 = mx.random.normal((1, 2, 6, 64))
    qrot.update_and_fetch(kt64, vt64)
    compact_tree_kv_cache_safe(qrot, tree_size=6, kept_indices=[0, 2, 5])
    for idx in (0, 2, 5):
        qref.update_and_fetch(kt64[:, :, idx : idx + 1, :], vt64[:, :, idx : idx + 1, :])
    qk, qv = qrot.keys_and_values()
    eqk, eqv = qref.keys_and_values()
    mx.eval(*qk, *qv, *eqk, *eqv)
    for a, b in zip(qk, eqk):
        assert float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item()) == 0.0
    for a, b in zip(qv, eqv):
        assert float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item()) == 0.0


# ---------------------------------------------------------------------------
# 4. Synthetic 4-Layer Gemma-4 MoE Parity & Lossless Verification Tests
# ---------------------------------------------------------------------------


def test_synthetic_gemma4_unsplit_and_split_exact_equivalence():
    model = _make_synthetic_gemma4_moe(seed=11, num_layers=4, sliding_window=16)
    prompt = [3, 14, 27, 42, 55, 61, 72]

    # A. Exact equivalence of unsplit forward_tree_split vs stock model(x, cache) on a chain
    verifier = Gemma4SplitLayerVerifier(
        model,
        config=CoalescedTreeConfig(probe_layers=2, top_k_experts=4, min_nodes=4, max_nodes=8),
    )
    c_stock = verifier.make_cache()
    c_tree = verifier.make_cache()
    mx.eval(model(mx.array([prompt], dtype=mx.int32), cache=c_stock))
    mx.eval(model(mx.array([prompt], dtype=mx.int32), cache=c_tree))

    chain = build_chain_tree(19, [25, 33, 44, 51])
    stock_logits = model(mx.array([chain.node_tokens], dtype=mx.int32), cache=c_stock)
    tree_res = verifier.forward_tree_split(
        chain, c_tree, enable_pruning=False, record_all_layer_experts=True
    )
    mx.eval(stock_logits, tree_res.logits)
    diff = float(mx.max(mx.abs(stock_logits - tree_res.logits)).item())
    assert diff < 1e-4, f"Stock vs unsplit tree forward mismatch: {diff}"
    assert tree_res.all_layer_e_eff is not None and len(tree_res.layer_e_eff_list) == 4

    # B. Exact mathematical equivalence of split-layer (both pre_ffn_prune=True & False) vs
    #    direct unsplit forward on pruned_tree (run on IEEE-754 CPU stream so Apple M5 NAX
    #    M>=8 reduced-precision matmul tiling cannot flip random untrained router ties)
    tree_16 = _make_branching_tree_16()
    prev_dev = mx.default_device()
    try:
        mx.set_default_device(mx.cpu)
        for pre_ffn in (True, False):
            cfg = CoalescedTreeConfig(
                probe_layers=2,
                target_pruned_nodes=6,
                top_k_experts=4,
                pre_ffn_prune=pre_ffn,
            )
            v_split = Gemma4SplitLayerVerifier(model, config=cfg)
            c_split = v_split.make_cache()
            c_direct = v_split.make_cache()
            mx.eval(model(mx.array([prompt], dtype=mx.int32), cache=c_split))
            mx.eval(model(mx.array([prompt], dtype=mx.int32), cache=c_direct))

            res_split = v_split.forward_tree_split(
                tree_16, c_split, enable_pruning=True, record_all_layer_experts=True
            )
            assert res_split.pruned_tree.num_nodes == 6
            assert res_split.pruned_tree.is_valid_connected_tree()
            assert len(res_split.layer_e_eff_list) == 4

            res_direct = v_split.forward_tree_split(
                res_split.pruned_tree, c_direct, enable_pruning=False
            )
            mx.eval(res_split.logits, res_direct.logits)
            split_diff = float(mx.max(mx.abs(res_split.logits - res_direct.logits)).item())
            assert (
                split_diff < 1e-4
            ), f"Split (pre_ffn={pre_ffn}) vs direct pruned mismatch: {split_diff}"

            # ALL 4 layers' KV caches (compacted prefix 0..1 AND tail 2..3!) must match!
            for l_idx, (cs, cd) in enumerate(zip(c_split, c_direct)):
                assert cs.offset == cd.offset == len(prompt) + 6
                ks, vs = cs.keys_and_values()
                kd, vd = cd.keys_and_values()
                mx.eval(ks, vs, kd, vd)
                assert float(mx.max(mx.abs(ks - kd)).item()) < 1e-4, f"K mismatch layer {l_idx}"
                assert float(mx.max(mx.abs(vs - vd)).item()) < 1e-4, f"V mismatch layer {l_idx}"
    finally:
        mx.set_default_device(prev_dev)

    # C. On default Metal GPU at M=16 -> M=6, pre_ffn_prune=True and pre_ffn_prune=False match!
    c_pre = verifier.make_cache()
    c_post = verifier.make_cache()
    mx.eval(model(mx.array([prompt], dtype=mx.int32), cache=c_pre))
    mx.eval(model(mx.array([prompt], dtype=mx.int32), cache=c_post))
    v_pre = Gemma4SplitLayerVerifier(
        model,
        config=CoalescedTreeConfig(
            probe_layers=2, target_pruned_nodes=6, top_k_experts=4, pre_ffn_prune=True
        ),
    )
    v_post = Gemma4SplitLayerVerifier(
        model,
        config=CoalescedTreeConfig(
            probe_layers=2, target_pruned_nodes=6, top_k_experts=4, pre_ffn_prune=False
        ),
    )
    r_pre = v_pre.forward_tree_split(tree_16, c_pre, enable_pruning=True)
    r_post = v_post.forward_tree_split(tree_16, c_post, enable_pruning=True)
    mx.eval(r_pre.logits, r_post.logits)
    assert r_pre.prune_result.kept_indices == r_post.prune_result.kept_indices
    assert float(mx.max(mx.abs(r_pre.logits - r_post.logits)).item()) < 5e-3
    assert all(c.offset == len(prompt) + 6 for c in c_pre)


def test_synthetic_gemma4_multistep_greedy_parity_across_sliding_wrap():
    """Verify 100% bit-exact multi-step greedy parity across sliding-window wrap-around!"""
    # Exact IEEE CPU check (zero tie-guard needed!) + Metal GPU check (with NAX tie-guard)
    prev_dev = mx.default_device()
    try:
        for dev, margin in ((mx.cpu, 1e-5), (prev_dev, 0.25)):
            mx.set_default_device(dev)
            model = _make_synthetic_gemma4_moe(
                seed=23, num_layers=4, sliding_window=14, vocab_size=96
            )
            prompt = [5, 11, 17, 23, 29, 31, 37, 41]
            n_gen = 28  # 8 + 28 = 36 > 2 * sliding_window(14)!

            # 1. Plain M=1 AR reference
            c_ar = Gemma4SplitLayerVerifier(model).make_cache()
            p_logits = model(mx.array([prompt], dtype=mx.int32), cache=c_ar)
            first_tok = int(mx.argmax(p_logits[0, -1]).item())
            ar_tokens = [first_tok]
            cur = first_tok
            while len(ar_tokens) < n_gen:
                lg = model(mx.array([[cur]], dtype=mx.int32), cache=c_ar)
                cur = int(mx.argmax(lg[0, -1]).item())
                ar_tokens.append(cur)

            # 2. Split-Layer Expert-Coalesced Tree Verifier (with branching off-chain trees!)
            cfg = CoalescedTreeConfig(
                probe_layers=2,
                min_nodes=4,
                max_nodes=8,
                top_k_experts=4,
                pre_ffn_prune=True,
                exact_greedy_guard=True,
                tie_margin=margin,
            )
            verifier = Gemma4SplitLayerVerifier(model, config=cfg)
            c_spec = verifier.make_cache()
            p_lg2, _ = verifier.prefill(prompt, cache=c_spec)
            pending = int(mx.argmax(p_lg2[0, -1]).item())
            spec_tokens = [pending]

            rng = np.random.default_rng(123)
            while len(spec_tokens) < n_gen:
                step = len(spec_tokens) - 1
                gt1 = ar_tokens[step + 1] if step + 1 < len(ar_tokens) else 0
                gt2 = ar_tokens[step + 2] if step + 2 < len(ar_tokens) else 1
                gt3 = ar_tokens[step + 3] if step + 3 < len(ar_tokens) else 2
                d1 = [
                    (int(rng.integers(0, 96)), 0.45),
                    (gt1, 0.40),
                    (int(rng.integers(0, 96)), 0.10),
                ]
                d2 = [(gt2, 0.70), (int(rng.integers(0, 96)), 0.20)]
                d3 = [(gt3, 0.65), (int(rng.integers(0, 96)), 0.25)]
                tree = build_calibrated_tree_from_position_tables(
                    pending,
                    0,
                    [d1, d2, d3],
                    max_nodes=12,
                    max_depth=3,
                    branch_width=3,
                    rng=rng,
                    true_tokens=[gt1, gt2, gt3],
                )
                res = verifier.verify_tree(tree, c_spec, temp=0.0, enable_pruning=True)
                for tok in res.outcome.emitted_tokens:
                    if len(spec_tokens) >= n_gen:
                        break
                    spec_tokens.append(tok)
                pending = res.outcome.bonus_token

            assert (
                spec_tokens == ar_tokens
            ), f"Greedy mismatch on {dev}:\nspec={spec_tokens}\nar  ={ar_tokens}"
    finally:
        mx.set_default_device(prev_dev)


def test_lossless_stochastic_sampling_distribution_under_pruning():
    """Verify split-layer pruning preserves exact target categorical distribution (SpecInfer)."""
    model = _make_synthetic_gemma4_moe(seed=31, num_layers=4, sliding_window=16, vocab_size=16)
    cfg = CoalescedTreeConfig(probe_layers=2, target_pruned_nodes=5, top_k_experts=4)
    verifier = Gemma4SplitLayerVerifier(model, config=cfg)

    prompt = [1, 2, 3, 4]
    anchor = 5
    # Exact target distribution at anchor
    c_ref = verifier.make_cache()
    mx.eval(model(mx.array([prompt], dtype=mx.int32), cache=c_ref))
    ref_logits = model(mx.array([[anchor]], dtype=mx.int32), cache=c_ref)
    temp = 0.85
    p_true = mx.softmax(ref_logits[0, -1].astype(mx.float32) / temp, axis=-1)
    mx.eval(p_true)
    p_true_np = np.asarray(p_true, dtype=np.float64)

    # Run split-layer forward once to get pruned logits, then draw 3,000 lossless samples
    tree = _make_branching_tree_16()
    # Map tokens into valid vocab [0..15]
    tree_small = DraftTree(
        node_tokens=[anchor] + [(t % 16) for t in tree.node_tokens[1:]],
        parents=tree.parents,
        depths=tree.depths,
        ancestor_masks=tree.ancestor_masks,
        path_log_probs=tree.path_log_probs,
    )
    c_s = verifier.make_cache()
    mx.eval(model(mx.array([prompt], dtype=mx.int32), cache=c_s))
    fwd = verifier.forward_tree_split(tree_small, c_s, enable_pruning=True)
    probs_all = mx.softmax(fwd.logits[0].astype(mx.float32) / temp, axis=-1)
    mx.eval(probs_all)

    from sg_infer.engine.speculative.moe_coalesced_tree import _verify_tree_sampling_from_probs

    counts = np.zeros(16, dtype=np.int64)
    n_draws = 2500
    mx.random.seed(2026)
    for _ in range(n_draws):
        out = _verify_tree_sampling_from_probs(fwd.pruned_tree, probs_all)
        counts[out.emitted_tokens[0]] += 1

    emp = counts / float(n_draws)
    tv_dist = 0.5 * float(np.sum(np.abs(emp - p_true_np)))
    assert tv_dist < 0.035, f"Total variation distance {tv_dist:.4f} too large (expected lossless)"


# ---------------------------------------------------------------------------
# 5. Candidate Tree Producer Tests
# ---------------------------------------------------------------------------


def test_suffix_tree_drafter_builds_valid_branching_trees():
    drafter = SuffixTreeDrafter(min_n=1, max_n=6, max_children_per_node=4, max_depth=5)
    # Repeating code-like sequence with multiple distinct continuations after [1, 2]
    corpus = [1, 2, 3, 4, 5, 1, 2, 6, 7, 8, 1, 2, 3, 9, 10, 1, 2, 11, 12]
    drafter.seed(corpus)
    tree = drafter.propose_tree([99, 1, 2], max_nodes=12)
    assert tree.is_valid_connected_tree()
    assert tree.num_nodes >= 6
    assert tree.node_tokens[0] == 2
    assert len(tree.children_by_node[0]) >= 3  # Branching siblings: 3, 6, 11!
    # Verify no duplicate sibling tokens under any parent
    for kids in tree.children_by_node:
        toks = [tree.node_tokens[k] for k in kids]
        assert len(toks) == len(set(toks))


def test_calibrate_drafter_position_tables_hits_target_accuracy():
    n_pos = 100
    top_ids = [[(i * 10 + k) % 200 for k in range(8)] for i in range(n_pos)]
    top_lgs = [[6.0 - 0.8 * k for k in range(8)] for _ in range(n_pos)]
    true_toks = [row[0] for row in top_ids]
    tables, stats = calibrate_drafter_position_tables(
        top_ids, top_lgs, true_toks, target_top1_acc=0.75, seed=42
    )
    assert len(tables) == n_pos
    assert abs(stats["empirical_top1"] - 0.75) <= 0.04
    assert stats["empirical_top4"] >= stats["empirical_top1"]
    tree = build_calibrated_tree_from_position_tables(
        anchor_token=5,
        step_idx=0,
        position_candidates=tables,
        max_nodes=16,
        true_tokens=true_toks,
    )
    assert tree.is_valid_connected_tree()
    assert tree.num_nodes == 16


# ---------------------------------------------------------------------------
# 6. Real Live 30-Layer Gemma-4-26B-A4B Split-Layer Equivalence Test
# ---------------------------------------------------------------------------


def test_real_gemma4_26b_split_layer_exact_equivalence_and_greedy_parity():
    model_path = resolve_local_model("lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit")
    if model_path is None:
        pytest.skip("Gemma-4-26B-A4B local checkpoint not present")

    from mlx_lm import load as mlx_load

    model, tokenizer = mlx_load(str(model_path))
    try:
        prompt_text = tokenizer.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": "Write a Python binary_search(arr, target) function with type hints.",
                }
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompt_ids = tokenizer.encode(prompt_text)

        cfg = CoalescedTreeConfig(
            probe_layers=2,
            target_pruned_nodes=6,
            top_k_experts=8,
            pre_ffn_prune=True,
            exact_greedy_guard=True,
        )
        verifier = Gemma4SplitLayerVerifier(model, config=cfg)

        # 1. Exact stock model(x, cache) equivalence on a 4-token chain
        c_stock = verifier.make_cache()
        c_unsplit = verifier.make_cache()
        mx.eval(model(mx.array([prompt_ids], dtype=mx.int32), cache=c_stock))
        mx.eval(model(mx.array([prompt_ids], dtype=mx.int32), cache=c_unsplit))

        chain_toks = tokenizer.encode("Here is a clean")[:4]
        chain = build_chain_tree(chain_toks[0], chain_toks[1:])
        stock_lg = model(mx.array([chain.node_tokens], dtype=mx.int32), cache=c_stock)
        unsplit_res = verifier.forward_tree_split(chain, c_unsplit, enable_pruning=False)
        mx.eval(stock_lg, unsplit_res.logits)
        max_diff = float(
            mx.max(
                mx.abs(stock_lg.astype(mx.float32) - unsplit_res.logits.astype(mx.float32))
            ).item()
        )
        assert max_diff < 1e-3, f"Real Gemma-4 stock vs unsplit chain diff={max_diff}"
        assert (
            mx.argmax(stock_lg, axis=-1).tolist()
            == mx.argmax(unsplit_res.logits, axis=-1).tolist()
        )
        del c_stock, c_unsplit

        # 2. Split-layer M=16 -> M=6 equivalence vs direct unsplit forward on pruned_tree
        c_split = verifier.make_cache()
        c_direct = verifier.make_cache()
        p_lg = model(mx.array([prompt_ids], dtype=mx.int32), cache=c_split)
        first_tok = int(mx.argmax(p_lg[0, -1]).item())
        mx.eval(model(mx.array([prompt_ids], dtype=mx.int32), cache=c_direct))

        # Build a realistic 16-node branching tree rooted at `first_tok`
        base16 = _make_branching_tree_16()
        real_pool = tokenizer.encode(
            " is a clean, efficient implementation of the binary search algorithm in Python.\n"
        )
        node_toks = [first_tok] + [int(real_pool[i % len(real_pool)]) for i in range(15)]
        tree16 = DraftTree(
            node_tokens=node_toks,
            parents=base16.parents,
            depths=base16.depths,
            ancestor_masks=base16.ancestor_masks,
            path_log_probs=base16.path_log_probs,
        )
        assert tree16.is_valid_connected_tree()

        res_split = verifier.forward_tree_split(
            tree16, c_split, enable_pruning=True, record_all_layer_experts=True
        )
        res_direct = verifier.forward_tree_split(
            res_split.pruned_tree, c_direct, enable_pruning=False
        )
        mx.eval(res_split.logits, res_direct.logits)
        assert res_split.pruned_tree.num_nodes == 6
        assert len(res_split.layer_e_eff_list) == 30
        assert all(c.offset == len(prompt_ids) + 6 for c in c_split)
        # Layer 0 KV compaction must be 0.0 bit-exact!
        ks0, vs0 = c_split[0].keys_and_values()
        kd0, vd0 = c_direct[0].keys_and_values()
        mx.eval(ks0, vs0, kd0, vd0)
        assert float(mx.max(mx.abs(ks0.astype(mx.float32) - kd0.astype(mx.float32))).item()) == 0.0
        assert float(mx.max(mx.abs(vs0.astype(mx.float32) - vd0.astype(mx.float32))).item()) == 0.0
        # Anchor & high-confidence logits agree on argmax
        assert int(mx.argmax(res_split.logits[0, 0]).item()) == int(
            mx.argmax(res_direct.logits[0, 0]).item()
        )
        del c_split, c_direct

        # 3. Multi-step 100% bit-exact greedy parity vs plain M=1 AR over 24 tokens
        n_gen = 24
        c_ar = verifier.make_cache()
        lg_ar = model(mx.array([prompt_ids], dtype=mx.int32), cache=c_ar)
        cur = int(mx.argmax(lg_ar[0, -1]).item())
        ar_toks = [cur]
        while len(ar_toks) < n_gen:
            lg_ar = model(mx.array([[cur]], dtype=mx.int32), cache=c_ar)
            cur = int(mx.argmax(lg_ar[0, -1]).item())
            ar_toks.append(cur)
        del c_ar

        c_sp = verifier.make_cache()
        lg_sp, _ = verifier.prefill(prompt_ids, cache=c_sp)
        pending = int(mx.argmax(lg_sp[0, -1]).item())
        sp_toks = [pending]
        sd2 = SuffixTreeDrafter(min_n=1, max_n=6)
        sd2.seed(prompt_ids + ar_toks)
        while len(sp_toks) < n_gen:
            t_cand = sd2.propose_tree(prompt_ids + sp_toks, max_nodes=16)
            step_res = verifier.verify_tree(t_cand, c_sp, temp=0.0, enable_pruning=True)
            for tok in step_res.outcome.emitted_tokens:
                if len(sp_toks) >= n_gen:
                    break
                sp_toks.append(tok)
            pending = step_res.outcome.bonus_token
        assert sp_toks == ar_toks, f"Real Gemma-4 greedy mismatch:\nsp={sp_toks}\nar={ar_toks}"
        del c_sp
    finally:
        del model, tokenizer
        gc.collect()
        mx.clear_cache()
