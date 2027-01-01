"""Unit & micro-kernel tests for `sg_infer.bench.moonshot_probes`."""

from __future__ import annotations

import os
import struct
import tempfile

import mlx.core as mx
import numpy as np
import pytest

from sg_infer.bench.moonshot_probes import (
    _GLOBAL_BW_KERNEL,
    _TG_PART_BW_KERNEL,
    build_coreml_ane_mlp_protobuf,
    build_ten_x_physics_map,
    compute_contention_metrics,
    compute_early_exit_speedup,
    compute_slc_l2_resident_ceilings,
    detect_memory_cliffs,
    fit_tuned_lens_ridge,
    fit_zipf_exponent,
    infer_effective_temporal_correlation,
    is_trivial_token,
    moe_dram_inflation_phi,
    optimize_expert_coalesced_tree,
    uniform_moe_expected_experts,
)


def test_detect_memory_cliffs_identifies_l2_slc_dram() -> None:
    pts = [
        {"working_set_mb": 1.0, "diff_gbs": 3500.0, "dram_w": 0.6},
        {"working_set_mb": 4.0, "diff_gbs": 3600.0, "dram_w": 0.7},
        {"working_set_mb": 8.0, "diff_gbs": 2700.0, "dram_w": 0.7},
        {"working_set_mb": 12.0, "diff_gbs": 1050.0, "dram_w": 0.8},
        {"working_set_mb": 16.0, "diff_gbs": 520.0, "dram_w": 1.2},
        {"working_set_mb": 24.0, "diff_gbs": 525.0, "dram_w": 2.1},
        {"working_set_mb": 32.0, "diff_gbs": 515.0, "dram_w": 5.5},
        {"working_set_mb": 48.0, "diff_gbs": 430.0, "dram_w": 8.8},
        {"working_set_mb": 96.0, "diff_gbs": 275.0, "dram_w": 8.5},
        {"working_set_mb": 256.0, "diff_gbs": 272.0, "dram_w": 8.4},
        {"working_set_mb": 512.0, "diff_gbs": 276.0, "dram_w": 8.5},
    ]
    cliffs = detect_memory_cliffs(pts)
    assert cliffs["l2_cliff_mb"] == 8.0
    assert cliffs["slc_clean_cliff_mb"] == 24.0
    assert cliffs["slc_effective_cliff_mb"] == 48.0
    assert cliffs["dram_floor_gbs"] == pytest.approx(275.0, rel=0.02)
    assert cliffs["l2_vs_dram_mult"] > 12.0
    assert 1.8 <= cliffs["slc_vs_dram_mult"] <= 2.2


def test_compute_slc_l2_resident_ceilings_math() -> None:
    c = compute_slc_l2_resident_ceilings(
        l2_bw_gbs=3600.0,
        slc_bw_gbs=520.0,
        dram_bw_gbs=275.0,
        l2_mb=8.0,
        slc_mb=24.0,
    )
    assert c["l2_drafter_speedup"] == pytest.approx(3600.0 / 275.0, rel=0.02)
    assert c["slc_drafter_speedup"] == pytest.approx(520.0 / 275.0, rel=0.02)
    assert c["dense_30b_over_slc_ratio"] > 500.0
    assert c["looped_l2_8x_ceiling_tok_s"] > c["looped_slc_8x_ceiling_tok_s"]


def test_moe_uniform_phi_zipf_and_correlation() -> None:
    assert uniform_moe_expected_experts(128, 8, 1) == pytest.approx(8.0)
    assert uniform_moe_expected_experts(128, 8, 16) == pytest.approx(82.416, rel=1e-3)
    assert moe_dram_inflation_phi(8.0, 8, 0.6) == pytest.approx(1.0)
    assert moe_dram_inflation_phi(40.0, 8, 0.5) == pytest.approx(3.0)

    ranks = np.arange(1, 129, dtype=np.float64)
    counts = np.round(10000.0 * (ranks ** -0.75))
    s = fit_zipf_exponent(counts)
    assert 0.70 <= s <= 0.80

    p = np.full(128, 8.0 / 128.0)
    e_unif16 = uniform_moe_expected_experts(128, 8, 16)
    assert infer_effective_temporal_correlation(e_unif16, p, 16) == pytest.approx(0.0, abs=1e-3)
    assert infer_effective_temporal_correlation(8.0, p, 16) == pytest.approx(1.0, abs=1e-3)
    rho_mid = infer_effective_temporal_correlation(40.0, p, 16)
    assert 0.4 < rho_mid < 0.8


def test_optimize_expert_coalesced_tree_beats_standard_on_outlier_branch() -> None:
    # Root 0 + two depth-1 candidates:
    #   Node 1: prob 0.40, activates 8 BRAND NEW experts -> high Phi penalty
    #   Node 2: prob 0.35, shares ALL 8 experts with Root 0 -> ZERO extra DRAM cost!
    #   Node 3: prob 0.05, activates 8 brand new experts -> low value outlier
    node_probs = [1.0, 0.40, 0.35, 0.05]
    parents = [-1, 0, 0, 0]
    node_exp = [
        [{0, 1, 2, 3, 4, 5, 6, 7}],          # root
        [{8, 9, 10, 11, 12, 13, 14, 15}],    # disjoint expensive branch
        [{0, 1, 2, 3, 4, 5, 6, 7}],          # 100% expert-coalesced branch!
        [{16, 17, 18, 19, 20, 21, 22, 23}],  # low-prob expensive outlier
    ]
    std = optimize_expert_coalesced_tree(
        node_probs=node_probs,
        parents=parents,
        node_experts_per_layer=node_exp,
        budget_m=4,
        top_k=8,
        f_moe=0.70,
        mode="standard",
    )
    coa = optimize_expert_coalesced_tree(
        node_probs=node_probs,
        parents=parents,
        node_experts_per_layer=node_exp,
        budget_m=4,
        top_k=8,
        f_moe=0.70,
        mode="coalesced",
    )
    assert coa["selected_indices"] == [0, 2]
    assert coa["true_e_eff"] == pytest.approx(8.0)
    assert coa["efficiency_tau_over_phi"] > std["efficiency_tau_over_phi"] * 1.5


def test_compute_early_exit_speedup_and_trivial_tokens() -> None:
    # 100% agreement at 25% depth with K=4 should clearly beat 1.0x
    perfect = compute_early_exit_speedup(
        agreements=[True] * 64, depth_fraction=0.25, k_draft=4, verify_ratio_k=1.18, head_fraction=0.04
    )
    assert perfect["empirical_tau_ee"] == pytest.approx(5.0)
    assert perfect["empirical_speedup_s_ee"] > 2.2

    # 10% agreement at 50% depth must be < 1.0x (falsifying untrained early exit!)
    poor = compute_early_exit_speedup(
        agreements=[i % 10 == 0 for i in range(100)], depth_fraction=0.50, k_draft=4
    )
    assert poor["empirical_speedup_s_ee"] < 0.8

    assert is_trivial_token("    ")
    assert is_trivial_token("return")
    assert is_trivial_token(".")
    assert not is_trivial_token("quantization")


def test_fit_tuned_lens_ridge_recovers_linear_rotation() -> None:
    rng = np.random.default_rng(42)
    d = 32
    x_tr = rng.standard_normal((128, d)).astype(np.float32)
    # Orthogonal-like linear rotation + shift
    rot = rng.standard_normal((d, d)).astype(np.float32) * 0.15
    shift = rng.standard_normal((d,)).astype(np.float32) * 0.5
    y_tr = x_tr + (x_tr @ rot + shift)

    w, b = fit_tuned_lens_ridge(x_tr, y_tr, ridge_lambda=1e-4)
    x_te = rng.standard_normal((32, d)).astype(np.float32)
    y_te = x_te + (x_te @ rot + shift)
    pred = x_te + (x_te @ w + b)
    rel_err = np.linalg.norm(pred - y_te) / np.linalg.norm(y_te)
    assert rel_err < 0.02


def test_compute_contention_metrics_and_coreml_protobuf_builder() -> None:
    c = compute_contention_metrics(
        gpu_alone_ms=10.0, gpu_concurrent_ms=11.5, coproc_alone_ms=2.0, coproc_concurrent_ms=2.4
    )
    assert c["gpu_slowdown_pct"] == pytest.approx(15.0)
    assert c["gpu_bw_retention_pct"] == pytest.approx(86.96, abs=0.05)
    assert c["coproc_slowdown_pct"] == pytest.approx(20.0)

    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "tiny.mlmodel")
        wb = build_coreml_ane_mlp_protobuf(p, dim=64, n_layers=2)
        assert wb == 2 * 64 * 64 * 2
        assert os.path.getsize(p) > wb


def test_metal_streaming_kernels_smoke_and_non_zero() -> None:
    """Smoke-test both custom Metal float4 streaming kernels on live Apple Silicon GPU."""
    n_bytes = 256 * 1024  # 256 KB
    n_vec = n_bytes // 16
    buf = mx.ones((n_bytes // 4,), dtype=mx.float32)
    decay_u32 = struct.unpack("<I", struct.pack("<f", 1.0))[0]
    params = mx.array([n_vec, 2, decay_u32], dtype=mx.uint32)
    mx.eval(buf, params)
    nt = 1024
    tg = 256
    for kern in (_GLOBAL_BW_KERNEL, _TG_PART_BW_KERNEL):
        out = kern(
            inputs=[buf, params],
            grid=(nt, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[(nt,)],
            output_dtypes=[mx.float32],
        )[0]
        mx.eval(out)
        total = float(mx.sum(out).item())
        # Exact sum of 2 passes over 256KB of float32 1.0s = 2 * 65536 = 131072.0!
        assert total == pytest.approx(2.0 * (n_bytes // 4), rel=1e-4)


def test_build_ten_x_physics_map_structure() -> None:
    p1 = {
        "global_shared_cliffs": {
            "l2_peak_gbs": 3600.0,
            "l2_cliff_mb": 8.0,
            "slc_plateau_gbs": 520.0,
            "slc_clean_cliff_mb": 24.0,
            "dram_floor_gbs": 275.0,
            "l2_vs_dram_mult": 13.09,
            "slc_vs_dram_mult": 1.89,
        }
    }
    p2 = {
        "combined_512tok": {"e_eff_by_m": {"16": {"empirical": 62.5}}},
        "live_verify_latency_ratio_vs_m1": {"16": 3.39},
    }
    p3 = {
        "qwen3_4b_36l": {"depth_sweep": [{"requested_depth_pct": 50, "raw_top1_agree_pct": 3.5}]},
        "muse_glimmer_30b_52l": {"depth_sweep": [{"requested_depth_pct": 50, "raw_top1_agree_pct": 2.0}]},
    }
    p4 = {
        "regimes": {
            "gpu_plus_ane_sram_16mb": {"gpu_slowdown_pct": 0.5},
            "gpu_plus_cpu_amx_l2_3mb": {"gpu_slowdown_pct": 0.2},
            "gpu_plus_cpu_amx_dram_192mb": {"gpu_slowdown_pct": 18.0},
        }
    }
    mp = build_ten_x_physics_map(probe1=p1, probe2=p2, probe3=p3, probe4=p4)
    assert len(mp["viable_paths"]) == 3
    assert mp["viable_paths"][0]["reaches_10x_general"] is False
    assert mp["viable_paths"][1]["reaches_10x_general"] is True
    assert mp["viable_paths"][1]["combined_mult_general"] >= 10.0
    assert len(mp["debunked_hype_claims"]) == 5
