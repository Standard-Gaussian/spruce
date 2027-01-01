"""Unit tests for energy telemetry, Tree DFlash2 prototype, and 64 GB Apple Silicon roofline solver."""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx_lm.models.cache import KVCache

from sg_infer.bench.energy import (
    UWH_TO_JOULES,
    aggregate_ioreport_channels,
    compute_battery_delta,
    parse_apple_smart_battery_ioreg,
    unit_scale_to_joules,
)
from sg_infer.bench.mac64gb_matrix import (
    MAC_PROFILES,
    MODEL_SPECS,
    effective_bpw,
    generate_analytical_summary,
    kv_cache_bytes_at_context,
    max_total_params_for_budget,
    memory_budget_64gb,
    moe_bandwidth_inflation,
    moe_expected_unique_experts,
    predict_speculative_step,
    roofline_ridge_k,
    solve_optimal_tree_k,
)
from sg_infer.engine.speculative.tree_dflash import (
    FrequencyPrunedDraftHead,
    build_chain_tree,
    build_dynamic_dflash2_tree,
    build_tree_attention_bool_mask,
    build_tree_attention_mask,
    compact_tree_kv_cache,
    compute_dflash2_lattice,
    forward_target_tree,
    tree_rope_positions,
    verify_tree_greedy,
    verify_tree_sampling,
)

# ---------------------------------------------------------------------------
# 1. Energy Telemetry Parser Tests
# ---------------------------------------------------------------------------

SAMPLE_IOREG_T0 = """
+-o AppleSmartBattery  <class AppleSmartBattery, id 0x100000b31>
    {
      "ExternalConnected" = Yes
      "PowerTelemetryData" = {"AccumulatedWallEnergyEstimate"=5384832949,"SystemEnergyConsumed"=21963,"SystemPowerInAccumulatorCount"=528063,"AdapterEfficiencyLoss"=2070,"SystemLoad"=79068,"AccumulatedSystemLoad"=18687043123,"AccumulatedSystemEnergyConsumed"=3772674166894,"SystemCurrentIn"=2883,"WallEnergyEstimate"=24033,"SystemLoadAccumulatorCount"=1059072,"SystemVoltageIn"=27430,"SystemPowerIn"=79068,"BatteryPower"=0}
    }
"""

SAMPLE_IOREG_T1 = """
+-o AppleSmartBattery  <class AppleSmartBattery, id 0x100000b31>
    {
      "ExternalConnected" = Yes
      "PowerTelemetryData" = {"AccumulatedWallEnergyEstimate"=5385435634,"SystemEnergyConsumed"=18015,"SystemPowerInAccumulatorCount"=528123,"AdapterEfficiencyLoss"=1620,"SystemLoad"=64854,"AccumulatedSystemLoad"=18689076457,"AccumulatedSystemEnergyConsumed"=3772674731534,"SystemCurrentIn"=2369,"WallEnergyEstimate"=19635,"SystemLoadAccumulatorCount"=1059132,"SystemVoltageIn"=27447,"SystemPowerIn"=64854,"BatteryPower"=0}
    }
"""


def test_parse_apple_smart_battery_ioreg_exact() -> None:
    snap0 = parse_apple_smart_battery_ioreg(SAMPLE_IOREG_T0, timestamp_s=100.0)
    snap1 = parse_apple_smart_battery_ioreg(SAMPLE_IOREG_T1, timestamp_s=160.0)
    assert snap0 is not None and snap1 is not None
    assert snap0.external_connected is True
    assert snap0.system_power_in_w == pytest.approx(79.068, rel=1e-6)
    assert snap0.system_load_w == pytest.approx(79.068, rel=1e-6)
    assert snap0.system_energy_consumed_j == pytest.approx(21963 * UWH_TO_JOULES, rel=1e-6)

    # Verify cross-rail consistency: AccumulatedSystemLoad (mW*s) == AccumulatedSystemEnergyConsumed (uWh * 3.6e-3)
    d_load_j = snap1.accumulated_system_load_j - snap0.accumulated_system_load_j
    d_energy_j = snap1.accumulated_system_energy_j - snap0.accumulated_system_energy_j
    assert d_load_j == pytest.approx(d_energy_j, rel=0.002)

    delta = compute_battery_delta(snap0, snap1)
    assert delta["available"] is True
    assert delta["smc_updated"] is True
    assert delta["smc_tick_delta"] == 60
    assert delta["avg_system_w"] == pytest.approx(d_load_j / 60.0, rel=1e-4)
    assert delta["total_system_joules"] == pytest.approx(d_load_j, rel=1e-4)

    # Short window (SMC did not tick yet) -> clean trapezoidal fallback
    snap0_same = parse_apple_smart_battery_ioreg(SAMPLE_IOREG_T0, timestamp_s=102.0)
    delta_short = compute_battery_delta(snap0, snap0_same)
    assert delta_short["smc_updated"] is False
    assert delta_short["avg_system_w"] == pytest.approx(79.068, rel=1e-4)
    assert delta_short["total_system_joules"] == pytest.approx(79.068 * 2.0, rel=1e-4)


def test_parse_apple_smart_battery_missing_returns_none() -> None:
    assert parse_apple_smart_battery_ioreg("no battery telemetry here") is None


def test_ioreport_channel_aggregation_no_double_count() -> None:
    assert unit_scale_to_joules("nJ") == 1e-9
    assert unit_scale_to_joules("uJ") == 1e-6
    assert unit_scale_to_joules("mJ") == 1e-3
    assert unit_scale_to_joules("J") == 1.0

    # Both `GPU` (mJ) and `GPU Energy` (nJ) present -> must prefer `GPU Energy` and NOT double-count!
    rail = aggregate_ioreport_channels(
        {
            "CPU Energy": (1000, "mJ"),
            "MCPU0": (200, "mJ"),
            "PCPU": (800, "mJ"),
            "GPU": (5000, "mJ"),
            "GPU Energy": (5_000_000_000, "nJ"),
            "DRAM": (2000, "mJ"),
            "AMCC": (1000, "mJ"),
            "DCS": (1000, "mJ"),
            "AFR": (500, "mJ"),
            "FAB": (500, "mJ"),
            "ANE": (0, "mJ"),
        },
        duration_s=0.5,
    )
    assert rail.gpu_j == pytest.approx(5.0, rel=1e-6)
    assert rail.cpu_j == pytest.approx(1.0, rel=1e-6)
    assert rail.memory_subsystem_j == pytest.approx(4.0, rel=1e-6)
    assert rail.fabric_j == pytest.approx(1.0, rel=1e-6)
    assert rail.soc_total_j == pytest.approx(11.0, rel=1e-6)
    assert rail.soc_total_w == pytest.approx(22.0, rel=1e-6)


# ---------------------------------------------------------------------------
# 2. Tree DFlash2 Connected-Tree, Mask, Verification & Pruned Head Tests
# ---------------------------------------------------------------------------


def test_dynamic_tree_connected_invariant_confident_vs_uncertain() -> None:
    # Case 1: High-confidence distribution -> dynamic tree adapts into a deep chain!
    b_len, sk = 8, 4
    cands = [[10 * d + c + 1 for c in range(sk)] for d in range(b_len)]
    lps_conf = [[[-0.01 if c == 0 else -8.0 for c in range(sk)] for _ in range(sk)] for _ in range(b_len)]
    t_conf = build_dynamic_dflash2_tree(anchor_token=0, cand_ids=cands, lattice_log_probs=lps_conf, num_nodes=8)
    assert t_conf.is_valid_connected_tree()
    assert t_conf.num_draft_nodes == 8
    assert t_conf.max_depth == 8  # Pure deep chain!

    # Case 2: High-entropy distribution at depth 1 -> dynamic tree branches widely!
    lps_unc = [[[-1.386 for _ in range(sk)] for _ in range(sk)] for _ in range(b_len)]
    t_unc = build_dynamic_dflash2_tree(anchor_token=0, cand_ids=cands, lattice_log_probs=lps_unc, num_nodes=15)
    assert t_unc.is_valid_connected_tree()
    assert t_unc.num_draft_nodes == 15
    assert t_unc.max_depth < 8  # Branches instead of wasting budget on a doomed chain!
    assert t_unc.mean_branching_factor > 1.5
    # Verify non-increasing path score order (global top-K)
    for i in range(1, t_unc.num_nodes - 1):
        assert t_unc.path_log_probs[i] >= t_unc.path_log_probs[i + 1] - 1e-6

    # Chain helper produces a valid linear tree of exact depth K
    chain = build_chain_tree(0, [11, 22, 33, 44])
    assert chain.is_valid_connected_tree()
    assert chain.max_depth == 4
    assert chain.parents == [-1, 0, 1, 2, 3]


def test_tree_ancestor_mask_and_sliding_window() -> None:
    # Branching tree:
    #   0 (anchor, depth 0)
    #   ├── 1 (depth 1) -> 3 (depth 2)
    #   └── 2 (depth 1) -> 4 (depth 2)
    cands = [[10, 20], [30, 40]]
    lps = [
        [[-0.6, -0.7], [-9.0, -9.0]],
        [[-0.5, -5.0], [-5.0, -0.5]],
    ]
    tree = build_dynamic_dflash2_tree(0, cands, lps, num_nodes=4)
    assert tree.is_valid_connected_tree()
    assert tree.parents == [-1, 0, 0, 1, 2]
    assert tree.depths == [0, 1, 1, 2, 2]

    bmask = build_tree_attention_bool_mask(tree, prefix_len=3)[0, 0].tolist()
    # Every node sees all 3 prefix tokens (cols 0,1,2)
    for i in range(5):
        assert bmask[i][:3] == [True, True, True]
    # Node 3 (child of 1) sees 0, 1, 3 — MUST NOT see sibling 2 or cousin 4!
    assert bmask[3][3:] == [True, True, False, True, False]
    # Node 4 (child of 2) sees 0, 2, 4 — MUST NOT see sibling 1 or cousin 3!
    assert bmask[4][3:] == [True, False, True, False, True]

    # Additive mask has 0.0 for allowed and -inf for masked
    amask = build_tree_attention_mask(tree, prefix_len=3)[0, 0]
    assert float(amask[3, 3 + 1].item()) == 0.0
    assert math.isinf(float(amask[3, 3 + 2].item())) and float(amask[3, 3 + 2].item()) < 0

    # Sliding window = 3 at prefix_len = 3: node 3 has q_pos = 3 + 2 = 5 -> sees k in {3, 4, 5}, NOT k=0,1,2!
    sw_mask = build_tree_attention_bool_mask(tree, prefix_len=3, sliding_window=3)[0, 0].tolist()
    assert sw_mask[0][:3] == [False, True, True]  # q_pos=3 -> k=1,2 allowed, k=0 outside window 3
    assert sw_mask[3][:3] == [False, False, False]  # q_pos=5 -> k=0,1,2 all outside window 3
    assert sw_mask[3][3:] == [True, True, False, True, False]  # depths 0,1,2 -> diff <= 2 < 3

    # RoPE positions must match prefix_len + depths[i]
    assert tree_rope_positions(tree, prefix_len=10).tolist() == [10, 11, 11, 12, 12]


class _TinyAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int, n_kv_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = dim // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.rope = nn.RoPE(self.head_dim, traditional=False)

    def __call__(self, x: mx.array, mask: mx.array | str | None = None, cache: KVCache | None = None) -> mx.array:
        b, seq_len, _ = x.shape
        q = self.q_proj(x).reshape(b, seq_len, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(b, seq_len, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(b, seq_len, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        off = cache.offset if cache is not None else 0
        q = self.rope(q, offset=off)
        k = self.rope(k, offset=off)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(b, seq_len, -1))


class _TinyLayer(nn.Module):
    def __init__(self, dim: int, n_heads: int, n_kv_heads: int) -> None:
        super().__init__()
        self.input_layernorm = nn.RMSNorm(dim)
        self.self_attn = _TinyAttention(dim, n_heads, n_kv_heads)
        self.post_attention_layernorm = nn.RMSNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 2, bias=False), nn.SiLU(), nn.Linear(dim * 2, dim, bias=False))

    def __call__(self, x: mx.array, mask: mx.array | str | None = None, cache: KVCache | None = None) -> mx.array:
        x = x + self.self_attn(self.input_layernorm(x), mask=mask, cache=cache)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 64, dim: int = 32, layers: int = 2) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, dim)
        self.model.layers = [_TinyLayer(dim, n_heads=4, n_kv_heads=2) for _ in range(layers)]
        self.model.norm = nn.RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def make_cache(self) -> list[KVCache]:
        return [KVCache() for _ in self.model.layers]

    def __call__(self, inputs: mx.array, cache: list[KVCache] | None = None) -> mx.array:
        h = self.model.embed_tokens(inputs)
        c_list = cache if cache is not None else [None] * len(self.model.layers)
        mask: str | None = "causal" if int(h.shape[1]) > 1 else None
        for layer, c in zip(self.model.layers, c_list):
            h = layer(h, mask=mask, cache=c)
        return self.lm_head(self.model.norm(h))


def test_tree_forward_verify_and_kv_compaction_exact_ar_parity() -> None:
    """Prove single-pass tree verification + off-chain KV compaction matches AR token-for-token!"""
    mx.random.seed(123)
    model = _TinyCausalLM(vocab=64, dim=32, layers=2)
    mx.eval(model.parameters())

    prompt = [3, 7, 11, 15, 2]
    # 1. Exact autoregressive ground-truth tokens
    ar_cache = model.make_cache()
    p_lg = model(mx.array([prompt], dtype=mx.int32), cache=ar_cache)
    t0 = int(mx.argmax(p_lg[0, -1, :]).item())
    ar_seq = [t0]
    cur = t0
    for _ in range(5):
        lg = model(mx.array([[cur]], dtype=mx.int32), cache=ar_cache)
        cur = int(mx.argmax(lg[0, -1, :]).item())
        ar_seq.append(cur)

    # 2. Construct a branching tree where the TRUE AR path takes an OFF-CHAIN branch!
    #    Node 0: t0
    #    Node 1 (wrong sibling, depth 1): (ar_seq[1] + 1) % 64
    #    Node 2 (TRUE child of 0, depth 1): ar_seq[1]
    #    Node 3 (wrong child of 1, depth 2): 9
    #    Node 4 (TRUE child of 2, depth 2): ar_seq[2]
    #    Node 5 (wrong child of 2, depth 2): (ar_seq[2] + 3) % 64
    wrong1 = (ar_seq[1] + 1) % 64
    wrong2 = (ar_seq[2] + 3) % 64
    cands = [[wrong1, ar_seq[1]], [9, ar_seq[2], wrong2]]
    lps = [
        [[-0.4, -0.5], [-9.0, -9.0]],
        [[-0.4, -9.0, -9.0], [-9.0, -0.4, -0.6]],
    ]
    tree = build_dynamic_dflash2_tree(t0, cands, lps, num_nodes=5)
    assert tree.is_valid_connected_tree()

    tree_cache = model.make_cache()
    model(mx.array([prompt], dtype=mx.int32), cache=tree_cache)
    v_logits, v_taps = forward_target_tree(model, tree, cache=tree_cache, tap_layer_indices=[0, 1])
    assert v_taps is not None and len(v_taps) == 2

    outcome = verify_tree_greedy(tree, v_logits)
    assert outcome.off_chain is True
    assert outcome.num_accepted_drafts == 2
    # Must emit exact [ar_seq[1], ar_seq[2], ar_seq[3]]!
    assert outcome.emitted_tokens == ar_seq[1:4]

    # Compact KV cache along off-chain accepted path [0, 2, 4] and continue AR decoding!
    compact_tree_kv_cache(tree_cache, tree.num_nodes, outcome.accepted_node_indices)
    assert tree_cache[0].offset == len(prompt) + 3  # prompt + t0 + ar_seq[1] + ar_seq[2]

    next_cur = outcome.bonus_token  # ar_seq[3]
    continued = [t0, *outcome.emitted_tokens]
    for _ in range(2):
        lg = model(mx.array([[next_cur]], dtype=mx.int32), cache=tree_cache)
        next_cur = int(mx.argmax(lg[0, -1, :]).item())
        continued.append(next_cur)
    assert continued == ar_seq


def test_tree_sampling_verification_lossless_marginal_distribution() -> None:
    """Statistical proof that `verify_tree_sampling` reproduces the EXACT target distribution."""
    # Target logits over 6 tokens (non-uniform sharp + tail distribution)
    logits_0 = mx.array([2.2, 1.8, 1.1, 0.3, -0.5, -1.2], dtype=mx.float32)
    true_probs = mx.softmax(logits_0, axis=-1).tolist()

    # Tree with 3 children under root proposing tokens {0, 2, 4} (leaving {1, 3, 5} unproposed!)
    tree = build_dynamic_dflash2_tree(
        anchor_token=0,
        cand_ids=[[0, 2, 4]],
        lattice_log_probs=[[[-0.5, -0.8, -1.2], [-9.0, -9.0, -9.0], [-9.0, -9.0, -9.0]]],
        num_nodes=3,
    )
    target_logits = mx.stack([logits_0] * tree.num_nodes, axis=0)

    mx.random.seed(2026)
    counts = [0] * 6
    n_trials = 6000
    for _ in range(n_trials):
        out = verify_tree_sampling(tree, target_logits, temp=1.0)
        counts[out.emitted_tokens[0]] += 1

    emp_probs = [c / n_trials for c in counts]
    tv_dist = 0.5 * sum(abs(e - t) for e, t in zip(emp_probs, true_probs))
    # For N=6000 over 6 categories, expected TV noise ~ 0.01; assert < 0.025 (lossless!)
    assert tv_dist < 0.025, f"TV distance too large: {tv_dist:.4f} (emp={emp_probs}, true={true_probs})"


def test_frequency_pruned_draft_head_exact_parity_fp_and_quantized() -> None:
    """Verify `FrequencyPrunedDraftHead` matches full `lm_head` bit-for-bit for FP & Q4 heads."""
    mx.random.seed(7)
    full_fp = nn.Linear(64, 512, bias=False)
    mx.eval(full_fp.parameters())
    h = mx.random.normal((1, 4, 64)).astype(mx.float16)

    freqs = [1.0 / (i + 1) for i in range(512)]
    pruned_fp = FrequencyPrunedDraftHead.from_frequencies(
        full_fp, freqs, draft_vocab_size=128, special_token_ids=[500, 511]
    )
    assert pruned_fp.draft_vocab_size == 128
    assert 500 in pruned_fp.vocab_ids.tolist() and 511 in pruned_fp.vocab_ids.tolist()
    assert pruned_fp.dram_reduction_ratio == pytest.approx(4.0, rel=1e-4)

    full_out = full_fp(h.astype(full_fp.weight.dtype))
    pruned_out = pruned_fp(h)
    expected = mx.take(full_out, pruned_fp.vocab_ids, axis=-1)
    max_diff_fp = float(mx.max(mx.abs(pruned_out.astype(mx.float32) - expected.astype(mx.float32))).item())
    assert max_diff_fp < 1e-4

    # 4-bit QuantizedLinear parity (same path used on Muse-Glimmer 30B 202K -> 48K!)
    full_q4 = full_fp.to_quantized(group_size=64, bits=4, mode="affine")
    pruned_q4 = FrequencyPrunedDraftHead(full_q4, pruned_fp.vocab_ids)
    assert pruned_q4.is_quantized is True
    assert pruned_q4.dram_reduction_ratio == pytest.approx(4.0, rel=1e-4)

    full_q4_out = full_q4(h.astype(full_q4.scales.dtype))
    pruned_q4_out = pruned_q4(h)
    expected_q4 = mx.take(full_q4_out, pruned_q4.vocab_ids, axis=-1)
    max_diff_q4 = float(mx.max(mx.abs(pruned_q4_out.astype(mx.float32) - expected_q4.astype(mx.float32))).item())
    assert max_diff_q4 < 1e-3


def test_dflash2_lattice_with_pruned_vocab() -> None:
    """Verify `compute_dflash2_lattice` produces valid non-positive log-probs and global token IDs."""
    class _StubSelector:
        def __init__(self) -> None:
            self.top_k = 4
            self.predecessor_codebook = nn.Embedding(200, 16)
            self.successor_codebook = nn.Embedding(200, 16)
            self.hidden_projection = nn.Linear(32, 16, bias=False)

    sel = _StubSelector()
    vocab_ids = mx.array(list(range(10, 60)), dtype=mx.int32)  # 50 pruned tokens
    hidden = mx.random.normal((1, 3, 32))
    logits = mx.random.normal((1, 3, 50))
    cands, lattice = compute_dflash2_lattice(sel, hidden, logits, anchor_id=15, vocab_ids=vocab_ids)
    mx.eval(cands, lattice)
    assert cands.shape == (3, 4)
    assert lattice.shape == (3, 4, 4)
    assert float(mx.max(lattice).item()) <= 1e-6
    for row in cands.tolist():
        assert all(10 <= tid < 60 for tid in row)
    tree = build_dynamic_dflash2_tree(15, cands, lattice, num_nodes=6)
    assert tree.is_valid_connected_tree()


# ---------------------------------------------------------------------------
# 3. 64 GB Apple Silicon Analytical Roofline & MoE Solver Tests
# ---------------------------------------------------------------------------


def test_roofline_ridge_matches_m5_nax_tile() -> None:
    # Effective Q4 bpw checks
    assert effective_bpw(4, 32, "q4_0") == pytest.approx(4.50)
    assert effective_bpw(4, 32, "mxfp4") == pytest.approx(4.25)
    assert effective_bpw(4, 64, "affine") == pytest.approx(4.50)
    assert effective_bpw(8, 64, "affine") == pytest.approx(8.50)

    # M5 Pro & M5 Max effective Q4 ridge points sit right near K=16 (16-row NAX tile!)
    m5p = MAC_PROFILES["m5_pro_48gb"]
    m5m = MAC_PROFILES["m5_max_64gb"]
    k_m5p = roofline_ridge_k(m5p.c_eff_q4_tflops, m5p.bw_eff_gbs, 4.50)
    k_m5m = roofline_ridge_k(m5m.c_eff_q4_tflops, m5m.bw_eff_gbs, 4.50)
    assert 12.0 <= k_m5p <= 22.0
    assert 12.0 <= k_m5m <= 22.0


def test_moe_tree_bandwidth_penalty_math() -> None:
    # Uniform formula verification at E=128, k=8, M=16
    e1 = moe_expected_unique_experts(128, 8, 1)
    assert e1 == pytest.approx(8.0)
    e16_unif = moe_expected_unique_experts(128, 8, 16, zipf_s=0.0, sibling_corr=0.0)
    expected_unif = 128.0 * (1.0 - (120.0 / 128.0) ** 16)
    assert e16_unif == pytest.approx(expected_unif, rel=1e-6)
    assert e16_unif > 80.0  # >10x expert explosion!

    # Zipfian skew + sibling correlation lowers unique experts vs uniform, yet stays >> k
    e16_zipf = moe_expected_unique_experts(128, 8, 16, zipf_s=0.7, sibling_corr=0.2)
    assert 8.0 < e16_zipf < e16_unif

    # Dense models suffer ZERO MoE inflation (Phi == 1.0)
    assert moe_bandwidth_inflation(MODEL_SPECS["muse_glimmer_30b"], 16) == 1.0
    # Sparse MoE Gemma-4-26B-A4B suffers massive DRAM inflation at M=16!
    phi_gemma = moe_bandwidth_inflation(MODEL_SPECS["gemma4_26b_a4b"], 16, zipf_s=0.65, sibling_corr=0.20)
    assert phi_gemma > 3.0

    # Optimal K* for Dense 30B on M5 Max should be >= optimal K* for 128-expert Sparse MoE!
    m5m = MAC_PROFILES["m5_max_64gb"]
    opt_dense = solve_optimal_tree_k(m5m, MODEL_SPECS["muse_glimmer_30b"])
    opt_moe = solve_optimal_tree_k(m5m, MODEL_SPECS["gemma4_26b_a4b"])
    assert opt_dense["optimal_k"] > opt_moe["optimal_k"]
    assert opt_dense["optimal_k"] == 15  # NAX 16-row tile optimum!
    assert opt_moe["optimal_k"] <= 7


def test_64gb_memory_frontier_and_kv_scaling() -> None:
    m5m = MAC_PROFILES["m5_max_64gb"]
    # Max Q4 params in 50 GiB wired (~45 GiB for weights) ~ 80-86B!
    max_b = max_total_params_for_budget(m5m.usable_wired_gib, 4.50, kv_gib=2.0, draft_gib=1.5)
    assert 80.0 <= max_b <= 90.0

    # Hybrid ShortConv/DeltaNet/MLA KV footprint at 128K is dramatically smaller than Pure Dense GQA
    kv_qwen4 = kv_cache_bytes_at_context(MODEL_SPECS["qwen3_4b"], 131072, b_kv=16.0)
    kv_lfm3 = kv_cache_bytes_at_context(MODEL_SPECS["lfm3_1.7b"], 131072, b_kv=16.0)
    kv_mla = kv_cache_bytes_at_context(MODEL_SPECS["frontier_60b_a3b_mla_hybrid"], 131072, b_kv=16.0)
    assert kv_lfm3 < kv_qwen4 / 8.0
    assert kv_mla < kv_qwen4 / 4.0

    # 60B A3.2B hybrid+MLA+MoE Q4 fits comfortably on M5 Max 64 GB with huge context headroom!
    bud = memory_budget_64gb(m5m, MODEL_SPECS["frontier_60b_a3b_mla_hybrid"], b_w_eff=4.50, context_len=32768)
    assert bud["fits"] is True
    assert bud["max_context_len"] > 100_000

    # Smoke test full summary + step predictor
    step = predict_speculative_step(m5m, MODEL_SPECS["lfm3_1.7b"], k_nodes=15)
    assert step["tok_s"] > 500.0
    summary = generate_analytical_summary()
    assert len(summary["hardware_ridge_table"]) == 5
    assert len(summary["memory_frontier_m5_max_64gb"]) == len(MODEL_SPECS)
