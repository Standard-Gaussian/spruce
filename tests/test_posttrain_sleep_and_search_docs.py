"""Pure-CPU tests for Post-Training & Context-Memory production upgrades.

Strictly 100% pure CPU (zero GPU / zero MLX model inference):
  1. `b11_sleep_daemon.py`: On-policy KL-anchored Cascade DAPO & I-SDPO Phase C consolidation,
     explicit rejection of off-policy SFT by default, L3 procedural-only scope guard, and
     Phase D Rollback Canary Gate (Brier calibration, general retention, Qwen/Gemma-4 tool syntax).
  2. `sg_infer/engine/quant/pipeline.py`: First-class `q6_g64` preset, `recommend_quant_preset`,
     and `validate_quant_config` `<= 2.0B` post-trained / drafter Q4 cliff guardrail.
  3. `sg_infer/engine/adapters/posttrain_loader.py`: `recommended_quant_bits_for_adapter`,
     single-pass BF16-fold helpers, `load_drafter_token_freq_histogram` + `select_top_k_drafter_vocab`,
     and discovery/inference of all 4 champion adapters (including Gemma-4-26B MoE 205-module adapter).
  4. `sg_infer/harness/tools.py`: First-class pure-CPU Okapi BM25 `search_docs` workspace tool
     (65-file synthetic workspace in `< 50 ms`, grounded `[file:line_start-line_end]` snippets,
     sandbox confinement, skip-dir enforcement, parallel batch & speculative prefetch integration).
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from sg_infer.engine.adapters.posttrain_loader import (
    DEFAULT_DRAFTER_TOKEN_FREQ_PATH,
    DEFAULT_POSTTRAIN_ARTIFACTS_ROOT,
    PosttrainAdapterInfo,
    discover_local_posttrain_adapters,
    fold_lora_delta_bf16_np,
    fuse_bf16_and_quantize_mlx,
    inspect_posttrain_adapter,
    load_drafter_token_freq_histogram,
    recommended_quant_bits_for_adapter,
    select_top_k_drafter_vocab,
)
from sg_infer.engine.quant.pipeline import (
    CONFLICT_MATRIX_RULES,
    DENSE_QUANT_PRESETS,
    CompressionConflictError,
    quantize_q6_g64,
    quantize_with_preset,
    recommend_quant_preset,
    validate_quant_config,
)
from sg_infer.harness.b11_sleep_daemon import (
    HostTelemetry,
    LocalSleepConsolidator,
    SleepCanaryConfig,
    SleepCanaryMetrics,
    SleepConsolidationConfig,
    SleepPreconditions,
    WakeEpisode,
    compute_brier_score,
    compute_grouped_anchor_bases,
    evaluate_sleep_canary,
    is_isdpo_bridge_available,
    is_l3_procedural_episode,
    run_mlx_lora_consolidation,
    verify_tool_syntax_canary_outputs,
)
from sg_infer.harness.tools import (
    SEARCH_DOCS_EXTENSIONS,
    ToolPolicy,
    ToolRegistry,
    search_workspace_docs,
)
from sg_infer.server.spec_tool_prefetch import SpeculativeToolPrefetcher
from sg_infer.types import ToolCallResult

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_subspace_problem(
    *,
    d_in: int = 64,
    n_classes: int = 6,
    anchor_rank: int = 8,
    seed: int = 20261223,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    q_full, _ = np.linalg.qr(rng.normal(size=(d_in, d_in)))
    u_anc = q_full[:, :anchor_rank]
    u_tail = q_full[:, anchor_rank : anchor_rank + 4]
    u_new = q_full[:, anchor_rank + 4 : anchor_rank + 20]

    z_anc_raw = rng.normal(size=(240, anchor_rank))
    z_anc_q, _ = np.linalg.qr(z_anc_raw, mode="reduced")
    x_anchor = (
        (z_anc_q * math.sqrt(240.0) * 1.5) @ u_anc.T
        + rng.normal(scale=0.02, size=(240, 4)) @ u_tail.T
    ).astype(np.float32)

    x_train = (
        rng.normal(scale=1.5, size=(96, anchor_rank)) @ u_anc.T
        + rng.normal(scale=1.2, size=(96, 16)) @ u_new.T
    ).astype(np.float32)

    w_oracle = rng.normal(scale=1.0, size=(16, n_classes))
    y_train = np.argmax((x_train @ u_new) @ w_oracle, axis=-1).astype(np.int32)
    w_proj = rng.normal(0.0, 0.5 / math.sqrt(d_in), size=(n_classes, d_in)).astype(np.float32)
    return {
        "base_weights": {"proj": w_proj},
        "anchor_activations": {"proj": x_anchor},
        "x_train": x_train,
        "y_train": y_train,
        "x_anchor": x_anchor,
    }


def _make_call(name: str, arguments: dict[str, Any], call_id: str = "c1") -> ToolCallResult:
    return ToolCallResult(id=call_id, name=name, arguments=arguments, dialect="json")


# ===========================================================================
# 1. Deliverable 1: b11_sleep_daemon.py On-Policy Phase C & Phase D Canary
# ===========================================================================


def test_sleep_config_defaults_and_off_policy_sft_rejection() -> None:
    cfg = SleepConsolidationConfig()
    assert cfg.consolidation_objective == "on_policy_kl_dapo"
    assert cfg.kl_coef == pytest.approx(0.03)
    assert cfg.clip_low == pytest.approx(0.20)
    assert cfg.clip_high == pytest.approx(0.28)
    assert cfg.scope == "l3_procedural_only"
    assert cfg.allow_legacy_off_policy_sft is False

    # Valid I-SDPO config
    cfg_isdpo = SleepConsolidationConfig(consolidation_objective="on_policy_isdpo")
    assert cfg_isdpo.consolidation_objective == "on_policy_isdpo"

    # Explicit rejection of off_policy_sft by default
    with pytest.raises(ValueError, match="REJECTED"):
        SleepConsolidationConfig(consolidation_objective="off_policy_sft")  # type: ignore[arg-type]

    # Explicit rejection of non-L3 scope (mutable user facts must stay external!)
    with pytest.raises(ValueError, match="l3_procedural_only"):
        SleepConsolidationConfig(scope="mutable_user_facts")  # type: ignore[arg-type]

    # Explicit opt-in emits loud warning
    with pytest.warns(UserWarning, match="legacy off-policy SFT"):
        SleepConsolidationConfig(
            consolidation_objective="off_policy_sft",  # type: ignore[arg-type]
            allow_legacy_off_policy_sft=True,
        )

    # L3 procedural scope filter rejects mutable user facts and allows procedural skills
    ep_fact = WakeEpisode("e1", "p", "f", "v", "rule", 1.5, 1.0, domain="user_fact")
    ep_mutable = WakeEpisode("e2", "p", "f", "v", "rule", 1.5, 1.0, domain="mutable_user_fact")
    ep_proc = WakeEpisode("e3", "p", "f", "v", "pytest", 1.5, 1.0, domain="tools")
    assert is_l3_procedural_episode(ep_fact) is False
    assert is_l3_procedural_episode(ep_mutable) is False
    assert is_l3_procedural_episode(ep_proc) is True


@pytest.mark.parametrize("objective", ["on_policy_kl_dapo", "on_policy_isdpo"])
def test_phase_c_on_policy_objectives_with_b11_null_space_cpu(objective: str) -> None:
    prob = _make_subspace_problem(seed=42)
    bases, _, _ = compute_grouped_anchor_bases(
        prob["anchor_activations"],
        energy_threshold=0.92,
        max_rank_ratio=0.55,
    )

    b11 = run_mlx_lora_consolidation(
        base_weights=prob["base_weights"],
        x_train=prob["x_train"],
        y_train=prob["y_train"],
        x_anchor=prob["x_anchor"],
        bases_by_module=bases,
        lora_r=8,
        lora_alpha=16.0,
        steps=60,
        lr=8e-3,
        use_null_space=True,
        device="cpu",
        seed=42,
        consolidation_objective=objective,
        kl_coef=0.03,
        clip_low=0.20,
        clip_high=0.28,
        scope="l3_procedural_only",
    )
    naive = run_mlx_lora_consolidation(
        base_weights=prob["base_weights"],
        x_train=prob["x_train"],
        y_train=prob["y_train"],
        x_anchor=prob["x_anchor"],
        bases_by_module=bases,
        lora_r=8,
        lora_alpha=16.0,
        steps=60,
        lr=8e-3,
        use_null_space=False,
        device="cpu",
        seed=42,
        consolidation_objective=objective,
        kl_coef=0.03,
        clip_low=0.20,
        clip_high=0.28,
        scope="l3_procedural_only",
    )

    assert b11["consolidation_objective"] == objective
    assert b11["scope"] == "l3_procedural_only"
    assert b11["final_loss"] < b11["initial_loss"] * 0.5
    assert b11["train_accuracy"] >= 0.85
    assert b11["anchor_leak"] <= 1e-6
    assert b11["anchor_kl"] <= 0.005
    assert naive["anchor_kl"] / max(1e-12, b11["anchor_kl"]) >= 25.0

    # Calling run_mlx_lora_consolidation directly with off_policy_sft also fails fast
    with pytest.raises(ValueError, match="REJECTED"):
        run_mlx_lora_consolidation(
            base_weights=prob["base_weights"],
            x_train=prob["x_train"],
            y_train=prob["y_train"],
            x_anchor=prob["x_anchor"],
            bases_by_module=bases,
            steps=5,
            device="cpu",
            consolidation_objective="off_policy_sft",
        )


def test_phase_d_rollback_canary_gate_brier_retention_and_tool_syntax(tmp_path: Path) -> None:
    # 1. Passing canary across all 7 mandatory predicates
    ok_metrics = SleepCanaryMetrics(
        anchor_leak=2e-8,
        anchor_kl=0.0012,
        smoke_regressions=0,
        brier_score=0.155,
        baseline_brier_score=0.145,
        general_retention_delta=-0.005,
        tool_syntax_pass_rate=0.98,
    )
    ok_res = evaluate_sleep_canary(ok_metrics, config=SleepCanaryConfig())
    assert ok_res.passed is True
    assert ok_res.should_rollback is False
    assert ok_res.brier_score_delta == pytest.approx(0.01)
    assert all(ok_res.checks.values())

    # 2. Calibration degradation (Brier 0.145 -> 0.45 empirical SFT collapse!) -> immediate rollback
    brier_collapse = evaluate_sleep_canary(
        SleepCanaryMetrics(
            anchor_leak=1e-8,
            anchor_kl=0.001,
            brier_score=0.45,
            baseline_brier_score=0.145,
            general_retention_delta=0.0,
            tool_syntax_pass_rate=1.0,
        )
    )
    assert brier_collapse.passed is False
    assert brier_collapse.should_rollback is True
    assert brier_collapse.checks["brier_score"] is False
    assert brier_collapse.checks["brier_score_delta"] is False

    # 3. Absolute Brier > 0.22 rejected even if delta <= 0.03
    brier_abs_fail = evaluate_sleep_canary(
        SleepCanaryMetrics(
            anchor_leak=1e-8,
            anchor_kl=0.001,
            brier_score=0.23,
            brier_score_delta=0.01,
            general_retention_delta=0.0,
            tool_syntax_pass_rate=1.0,
        )
    )
    assert brier_abs_fail.passed is False
    assert brier_abs_fail.checks["brier_score"] is False
    assert brier_abs_fail.checks["brier_score_delta"] is True

    # 4. General retention forgetting (< -0.02) -> immediate rollback
    ret_fail = evaluate_sleep_canary(
        SleepCanaryMetrics(
            anchor_leak=1e-8,
            anchor_kl=0.001,
            brier_score=0.15,
            brier_score_delta=0.005,
            general_retention_delta=-0.035,
            tool_syntax_pass_rate=0.99,
        )
    )
    assert ret_fail.passed is False
    assert ret_fail.checks["general_retention_delta"] is False

    # 5. Tool syntax canary parser over real Qwen & Gemma-4 native syntax (100% vs broken 40%)
    valid_tool_outputs = [
        '<tool_call>{"name": "search_docs", "arguments": {"query": "budget"}}</tool_call>',
        '<|tool_call>call:read_file{path:<|"|>README.md<|"|>, start_line:1}<tool_call|>',
        '<|tool_call>call:search_docs{query:<|"|>gemma4<|"|>, top_k:4}<tool_call|>',
        '<tool_call>{"name": "read_file", "arguments": {"path": "src/app.py"}}</tool_call>',
    ]
    assert verify_tool_syntax_canary_outputs(valid_tool_outputs) == pytest.approx(1.0)

    degraded_outputs = [
        '<|tool_call>call:read_file{path:<|"|>README.md<|"|>}<tool_call|>',
        "BROKEN_CALL read_file(path=README.md)",
        "<|tool_call>call:broken{unterminated",
        "plain text without any tool call",
        '<tool_call>{"name": "read_file", "arguments": {"path": "ok.py"}}</tool_call>',
    ]
    degraded_rate = verify_tool_syntax_canary_outputs(degraded_outputs)
    assert degraded_rate == pytest.approx(0.40)

    syntax_fail = evaluate_sleep_canary(
        SleepCanaryMetrics(
            anchor_leak=1e-8,
            anchor_kl=0.001,
            brier_score=0.15,
            brier_score_delta=0.005,
            general_retention_delta=0.0,
            tool_syntax_pass_rate=degraded_rate,
        )
    )
    assert syntax_fail.passed is False
    assert syntax_fail.checks["tool_syntax_pass_rate"] is False

    # 6. Exact Brier score helper check
    brier_val = compute_brier_score(np.array([[0.9, 0.1], [0.2, 0.8]]), np.array([0, 1]))
    assert brier_val == pytest.approx(0.05)

    # 7. End-to-end LocalSleepConsolidator: L3 filter + Phase D canary rejection preserves active delta!
    prob = _make_subspace_problem(seed=108)
    good_tel = HostTelemetry(True, 2400.0, "Nominal", 1.0, 32.0, 10)
    cons = LocalSleepConsolidator(
        tmp_path / "sleep",
        config=SleepConsolidationConfig(steps=40, lr=8e-3),
        preconditions=SleepPreconditions(telemetry_probe=lambda: good_tel),
    )
    try:
        # Mix L3 procedural episodes and mutable user-fact episodes
        for i in range(6):
            cons.buffer.record_episode(
                episode_id=f"proc-{i}",
                prompt=f"Fix tool call formatting #{i}",
                failed_draft="bad",
                verified_solution="good",
                verifier_kind="pytest",
                surprise_nll=1.8,
                domain="tools",
            )
        cons.buffer.record_episode(
            episode_id="fact-secret-pref",
            prompt="User moved to Austin on Tuesday",
            failed_draft="Seattle",
            verified_solution="Austin",
            verifier_kind="fact",
            surprise_nll=3.0,
            domain="user_fact",
        )

        rep1 = cons.run_consolidation_cycle(
            base_weights=prob["base_weights"],
            anchor_activations=prob["anchor_activations"],
            x_train=prob["x_train"],
            y_train=prob["y_train"],
            x_anchor=prob["x_anchor"],
            canary_metrics=ok_metrics,
        )
        assert rep1.promoted is True
        assert rep1.consolidation_objective == "on_policy_kl_dapo"
        assert rep1.scope == "l3_procedural_only"
        assert "fact-secret-pref" in rep1.excluded_non_l3_episode_ids
        assert "fact-secret-pref" not in rep1.selected_episode_ids
        assert rep1.canary_result is not None and rep1.canary_result.passed is True
        prev_active = cons.ring.active_checkpoint()
        assert prev_active is not None

        # Cycle 2 with broken tool-syntax canary -> MUST NOT promote, keeping prev_active intact!
        for i in range(4):
            cons.buffer.record_episode(
                episode_id=f"proc-bad-{i}",
                prompt=f"Tool task #{i}",
                failed_draft="bad",
                verified_solution="good",
                verifier_kind="pytest",
                surprise_nll=2.0,
                domain="coding",
            )
        rep2 = cons.run_consolidation_cycle(
            base_weights=prob["base_weights"],
            anchor_activations=prob["anchor_activations"],
            x_train=prob["x_train"],
            y_train=prob["y_train"],
            x_anchor=prob["x_anchor"],
            canary_evaluator=lambda _t: SleepCanaryMetrics(
                anchor_leak=1e-8,
                anchor_kl=0.001,
                brier_score=0.16,
                brier_score_delta=0.015,
                general_retention_delta=0.0,
                tool_syntax_pass_rate=0.409,
            ),
        )
        assert rep2.promoted is False
        assert rep2.canary_result is not None and rep2.canary_result.should_rollback is True
        assert cons.ring.active_checkpoint() == prev_active
    finally:
        cons.close()


# ===========================================================================
# 2. Deliverable 2: <= 2B -> q6_g64 Floor in sg_infer/engine/quant/pipeline.py
# ===========================================================================


def test_q6_g64_preset_recommend_and_validate_quant_config_cpu() -> None:
    assert "q6_g64" in DENSE_QUANT_PRESETS
    assert DENSE_QUANT_PRESETS["q6_g64"]["bits"] == 6
    assert DENSE_QUANT_PRESETS["q6_g64"]["group_size"] == 64
    assert "SMALL_POSTTRAINED_Q4_CLIFF" in CONFLICT_MATRIX_RULES

    # Recommendations across model sizes, post-training, drafter, and MoE
    assert recommend_quant_preset(0.6, post_trained=True) == "q6_g64"
    assert recommend_quant_preset(1.7, post_trained=True) == "q6_g64"
    assert recommend_quant_preset(2.0, post_trained=True) == "q6_g64"
    assert recommend_quant_preset(0.6, is_drafter=True) == "q6_g64"
    assert recommend_quant_preset(1.7, is_drafter=True) == "q6_g64"
    assert recommend_quant_preset(1.7, post_trained=False, is_drafter=False) == "q4_hadamard_gs64"
    assert recommend_quant_preset(3.0, post_trained=True) == "q4_hadamard_gs64"
    assert recommend_quant_preset(4.0, post_trained=True) == "q4_hadamard_gs64"
    assert recommend_quant_preset(26.0, post_trained=True, is_moe=True) == "freq_4_3_2"

    # Guardrail blocks <=4-bit on post-trained <= 2.0B models & drafters by default
    with pytest.raises(CompressionConflictError, match="SMALL_POSTTRAINED_Q4_CLIFF") as exc_17b:
        validate_quant_config(preset="q4_hadamard_gs64", param_count_b=1.7, post_trained=True)
    assert "q6_g64" in str(exc_17b.value)

    with pytest.raises(CompressionConflictError, match="SMALL_POSTTRAINED_Q4_CLIFF"):
        validate_quant_config(mode="affine", bits=4, group_size=64, param_count_b=2.0, post_trained=True)

    with pytest.raises(CompressionConflictError, match="SMALL_POSTTRAINED_Q4_CLIFF"):
        validate_quant_config(mode="affine", bits=4, group_size=64, param_count_b=0.6, is_drafter=True)

    # Non-raising validation returns valid=False with exact diagnostic
    non_raise = validate_quant_config(
        preset="q4_hadamard_gs64",
        param_count_b=1.7,
        post_trained=True,
        raise_on_conflict=False,
    )
    assert non_raise.valid is False
    assert any(e.code == "SMALL_POSTTRAINED_Q4_CLIFF" for e in non_raise.errors)

    # Explicit override allow_small_q4=True emits UserWarning and passes
    with pytest.warns(UserWarning, match="-8.88 pp"):
        override_res = validate_quant_config(
            preset="q4_hadamard_gs64",
            param_count_b=1.7,
            post_trained=True,
            allow_small_q4=True,
        )
    assert override_res.valid is True
    assert any(w.code == "SMALL_POSTTRAINED_Q4_CLIFF" for w in override_res.warnings)

    # q6_g64 passes cleanly on <= 2B post-trained & drafters; q4_hadamard_gs64 passes on >= 3B!
    ok_q6 = validate_quant_config(preset="q6_g64", param_count_b=1.7, post_trained=True, strict=True)
    assert ok_q6.valid is True and len(ok_q6.warnings) == 0

    ok_4b = validate_quant_config(
        preset="q4_hadamard_gs64", param_count_b=4.0, post_trained=True, strict=True
    )
    assert ok_4b.valid is True and len(ok_4b.warnings) == 0

    # Pure-CPU MLX quantization smoke test for quantize_q6_g64 / quantize_with_preset("q6_g64")
    class _TinyLinearNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(128, 64, bias=False)

        def __call__(self, x: mx.array) -> mx.array:
            return self.proj(x)

    with mx.stream(mx.cpu):
        net = _TinyLinearNet()
        net.proj.weight = mx.array(np.random.default_rng(7).normal(size=(64, 128)).astype(np.float16))
        mx.eval(net.parameters())
        q_net, rep = quantize_with_preset(net, "q6_g64")
        q_net2, rep2 = quantize_q6_g64(net)
        assert rep.mode == "q6_g64" and rep2.mode == "q6_g64"
        assert isinstance(q_net.proj, nn.QuantizedLinear)
        assert q_net.proj.bits == 6 and q_net.proj.group_size == 64
        assert q_net2.proj.bits == 6 and q_net2.proj.group_size == 64
        out = q_net(mx.ones((2, 128), dtype=mx.float16))
        mx.eval(out)
        assert out.shape == (2, 64)


# ===========================================================================
# 3. Deliverable 3: posttrain_loader.py BF16 Fold, Histogram & Champions
# ===========================================================================


def _dummy_info(name: str, hint: str | None, layer_count: int = 28) -> PosttrainAdapterInfo:
    p = Path("/tmp/dummy")
    return PosttrainAdapterInfo(
        adapter_dir=p,
        name=name,
        weights_path=p / "adapters.safetensors",
        config_path=p / "adapter_config.json",
        fine_tune_type="lora",
        rank=16,
        scale=2.0,
        alpha=32.0,
        dropout=0.0,
        target_modules=("self_attn.q_proj",),
        layer_count=layer_count,
        num_tensors=2,
        num_pairs=1,
        parameter_count=1024,
        source_dtypes=("F32",),
        file_bytes=4096,
        fp16_bytes=2048,
        model_prefix="model.",
        base_model_hint=hint,
    )


def test_recommended_quant_bits_single_pass_bf16_fold_and_histogram_cpu(tmp_path: Path) -> None:
    # 1. recommended_quant_bits_for_adapter across <=2B and >=3B families
    assert recommended_quant_bits_for_adapter(_dummy_info("qwen06b", "Qwen/Qwen3-0.6B", 28)) == 6
    assert recommended_quant_bits_for_adapter(_dummy_info("s6a_qwen17b_rlvr_std", "Qwen/Qwen3-1.7B", 28)) == 6
    assert recommended_quant_bits_for_adapter(_dummy_info("r2_qwen35_2b", "Qwen/Qwen3.5-2B", 24)) == 6
    assert recommended_quant_bits_for_adapter(_dummy_info("qwen17b_no_hint", None, 28)) == 6
    assert recommended_quant_bits_for_adapter(_dummy_info("r2_smollm3_3b_pure_drgrpo", "HuggingFaceTB/SmolLM3-3B", 36)) == 4
    assert recommended_quant_bits_for_adapter(_dummy_info("s2_qwen4b_cascade_dapo", "Qwen/Qwen3-4B-Instruct-2507", 36)) == 4
    assert recommended_quant_bits_for_adapter(_dummy_info("r2_qwen35_4b_pure_drgrpo", "Qwen/Qwen3.5-4B", 32)) == 4
    assert recommended_quant_bits_for_adapter(_dummy_info("s6b_transfer_gemma4_26b_moe_mlx", "google/gemma-4-26B-A4B-it", 30)) == 4

    # 2. Pure-CPU single-pass BF16-fold NumPy helper (both MLX-LM and PEFT layouts)
    rng = np.random.default_rng(13)
    w0 = rng.normal(size=(32, 64)).astype(np.float32)
    a_mlx = rng.normal(size=(64, 4)).astype(np.float32)
    b_mlx = rng.normal(size=(4, 32)).astype(np.float32)
    expected = w0 + 2.0 * (b_mlx.T @ a_mlx.T)
    fused_mlx_layout = fold_lora_delta_bf16_np(w0, a_mlx, b_mlx, scale=2.0)
    fused_peft_layout = fold_lora_delta_bf16_np(w0, a_mlx.T, b_mlx.T, scale=2.0)
    np.testing.assert_allclose(fused_mlx_layout, expected, atol=1e-6)
    np.testing.assert_allclose(fused_peft_layout, expected, atol=1e-6)

    # 3. Single-pass fuse_bf16_and_quantize_mlx on CPU enforces <= 2B -> q6_g64 floor!
    small_ad = tmp_path / "r2_qwen17b_test" / "mlx_adapter"
    small_ad.mkdir(parents=True)
    (small_ad / "adapter_config.json").write_text(
        json.dumps(
            {
                "fine_tune_type": "lora",
                "base_model_name_or_path": "Qwen/Qwen3-1.7B",
                "lora_parameters": {"rank": 4, "scale": 2.0, "dropout": 0.0, "keys": ["proj"]},
            }
        ),
        encoding="utf-8",
    )
    with mx.stream(mx.cpu):
        mx.save_safetensors(
            str(small_ad / "adapters.safetensors"),
            {
                "proj.lora_a": mx.array(rng.normal(0.0, 0.02, size=(128, 4)).astype(np.float32)),
                "proj.lora_b": mx.array(rng.normal(0.0, 0.02, size=(4, 64)).astype(np.float32)),
            },
        )

        class _SingleProj(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = nn.Linear(128, 64, bias=False)

        m_auto = _SingleProj()
        m_auto.proj.weight = mx.array(rng.normal(size=(64, 128)).astype(np.float16))
        mx.eval(m_auto.parameters())
        _, meta_auto = fuse_bf16_and_quantize_mlx(m_auto, small_ad)
        assert meta_auto["quant_bits"] == 6
        assert meta_auto["single_pass_bf16_fold"] is True
        assert isinstance(m_auto.proj, nn.QuantizedLinear) and m_auto.proj.bits == 6

        # Explicitly requesting Q4 on 1.7B without allow_small_q4=True is blocked!
        m_block = _SingleProj()
        m_block.proj.weight = mx.array(rng.normal(size=(64, 128)).astype(np.float16))
        mx.eval(m_block.parameters())
        with pytest.raises(CompressionConflictError, match="SMALL_POSTTRAINED_Q4_CLIFF"):
            fuse_bf16_and_quantize_mlx(m_block, small_ad, bits=4)

    # 4. Drafter token frequency histogram loader (CI-safe None + synthetic + real if present)
    assert load_drafter_token_freq_histogram(tmp_path / "missing_histogram.npy") is None

    synth_hist = np.zeros(20000, dtype=np.int64)
    synth_hist[19999] = 500
    synth_hist[42] = 1200
    synth_hist[777] = 500  # tie with 19999 -> ascending token_id puts 777 before 19999
    hist_file = tmp_path / "token_freq_mix.npy"
    np.save(hist_file, synth_hist)

    loaded = load_drafter_token_freq_histogram(hist_file)
    assert loaded is not None
    assert loaded.shape == (20000,)
    top_16k = select_top_k_drafter_vocab(loaded, k=16384, pinned_token_ids=[19990])
    assert top_16k.shape == (16384,)
    assert top_16k.dtype == np.int32
    assert len(np.unique(top_16k)) == 16384
    assert list(top_16k[:3]) == [42, 777, 19999]
    assert 19990 in set(top_16k.tolist())

    # If real posttrain histogram exists on disk, verify clean read-only loading & top-16k selection!
    real_hist = load_drafter_token_freq_histogram(DEFAULT_DRAFTER_TOKEN_FREQ_PATH)
    if real_hist is not None:
        assert real_hist.ndim == 1 and real_hist.size >= 16384
        real_top = select_top_k_drafter_vocab(real_hist, k=16384)
        assert real_top.shape == (16384,)
        assert len(np.unique(real_top)) == 16384
        # Top-16k captures 100% of all observed token frequency mass when nnz <= 16384
        assert float(real_hist[real_top].sum()) == pytest.approx(float(real_hist.sum()))


def test_gemma4_26b_moe_205_module_synthetic_inference_and_real_champions(tmp_path: Path) -> None:
    # 1. Synthetic Gemma-4-26B-A4B MoE shared-only adapter (30 layers, 205 modules, ZERO metadata JSON!)
    gemma_dir = tmp_path / "gemma_shape_only" / "mlx_adapter"
    gemma_dir.mkdir(parents=True)
    (gemma_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "fine_tune_type": "lora",
                "lora_parameters": {
                    "rank": 16,
                    "scale": 2.0,
                    "dropout": 0.0,
                    "keys": [
                        "mlp.down_proj",
                        "mlp.gate_proj",
                        "mlp.up_proj",
                        "self_attn.k_proj",
                        "self_attn.o_proj",
                        "self_attn.q_proj",
                        "self_attn.v_proj",
                    ],
                },
            }
        ),
        encoding="utf-8",
    )
    # Build header-valid safetensors with exact Gemma-4-26B 30-layer 205-module geometry (tiny rank=1? use rank=16 zero-filled tiny? no, write raw safetensors or tiny rank=2!)
    # Wait: real shape test checks max(shape) == 2816 / 2112 with rank=1 -> only ~2.5 MB total, super fast!
    gemma_tensors: dict[str, np.ndarray] = {}
    for layer_idx in range(30):
        pfx = f"language_model.model.layers.{layer_idx}"
        # 5 global k_eq_v layers omit v_proj -> 25*7 + 5*6 = 205 modules!
        projs = [
            ("mlp.gate_proj", 2816, 2112),
            ("mlp.up_proj", 2816, 2112),
            ("mlp.down_proj", 2112, 2816),
            ("self_attn.q_proj", 2816, 16),
            ("self_attn.k_proj", 2816, 16),
            ("self_attn.o_proj", 16, 2816),
        ]
        if layer_idx not in (5, 11, 17, 23, 29):
            projs.append(("self_attn.v_proj", 2816, 16))
        for rel, d_in, d_out in projs:
            gemma_tensors[f"{pfx}.{rel}.lora_a"] = np.zeros((d_in, 1), dtype=np.float16)
            gemma_tensors[f"{pfx}.{rel}.lora_b"] = np.zeros((1, d_out), dtype=np.float16)

    from safetensors.numpy import save_file as save_st_np

    save_st_np(gemma_tensors, str(gemma_dir / "adapters.safetensors"))
    info_syn = inspect_posttrain_adapter(gemma_dir)
    assert info_syn.layer_count == 30
    assert info_syn.num_pairs == 205
    assert info_syn.base_model_hint == "google/gemma-4-26B-A4B-it"
    assert recommended_quant_bits_for_adapter(info_syn) == 4

    # 2. Real local champions discovery (read-only header inspection, gracefully skipped if absent in CI)
    if DEFAULT_POSTTRAIN_ARTIFACTS_ROOT.exists():
        discovered = discover_local_posttrain_adapters(DEFAULT_POSTTRAIN_ARTIFACTS_ROOT)
        by_name = {a.name: a for a in discovered}
        expected_champions = {
            "s2_qwen4b_cascade_dapo": ("Qwen/Qwen3-4B-Instruct-2507", 252, 4),
            "r2_qwen35_4b_pure_drgrpo": ("Qwen/Qwen3.5-4B", 248, 4),
            "r2_smollm3_3b_pure_drgrpo": ("HuggingFaceTB/SmolLM3-3B", 252, 4),
            "s6b_transfer_gemma4_26b_moe_mlx": ("google/gemma-4-26B-A4B-it", 205, 4),
        }
        for cname, (exp_hint, exp_pairs, exp_bits) in expected_champions.items():
            assert cname in by_name, f"Expected champion {cname!r} not discovered"
            cinfo = by_name[cname]
            assert cinfo.base_model_hint == exp_hint
            assert cinfo.num_pairs == exp_pairs
            assert recommended_quant_bits_for_adapter(cinfo) == exp_bits


# ===========================================================================
# 4. Deliverable 4: Pure-CPU `search_docs` Workspace Tool in tools.py
# ===========================================================================


def _build_65_file_synthetic_workspace(root: Path) -> None:
    """Create a 65-file multi-format workspace simulating `cm_large_doc_synthesis`."""
    (root / "docs").mkdir(parents=True)
    (root / "configs").mkdir()
    (root / "src").mkdir()
    (root / "logs").mkdir()
    (root / "data").mkdir()

    # 58 filler documents across all supported extensions
    exts = [".md", ".txt", ".json", ".csv", ".py", ".yaml", ".yml", ".rst", ".log"]
    for i in range(58):
        ext = exts[i % len(exts)]
        sub = ("docs", "configs", "src", "logs", "data")[i % 5]
        fp = root / sub / f"note_{i:02d}{ext}"
        fp.write_text(
            f"# Operational Note {i}\n"
            f"Routine maintenance summary for cluster shard_{i:02d}.\n"
            f"Latency remained nominal across regional workers during window {i}.\n"
            f"No anomalies detected in telemetry stream batch_{i:02d}.\n" * 4,
            encoding="utf-8",
        )

    # 7 targeted multi-document synthesis evidence files across diverse formats
    (root / "docs" / "q4_budget_policy.md").write_text(
        "# Finance Policy Overview\n"
        "General guidance for regional cost centers.\n\n"
        "## Quarterly Hardware Cap\n"
        "The approved quarterly hardware budget cap for Project Aurora is $48,500 USD.\n"
        "Any purchase exceeding $10,000 requires VP Engineering co-signature.\n",
        encoding="utf-8",
    )
    (root / "configs" / "aurora_limits.yaml").write_text(
        "project: aurora\n"
        "hardware_budget_cap_usd: 48500\n"
        "escalation_approver: vp_engineering\n",
        encoding="utf-8",
    )
    (root / "src" / "budget_guard.py").write_text(
        '"""Aurora budget guard module."""\n\n'
        "def enforce_aurora_budget_cap(spend_usd: float) -> bool:\n"
        "    # Project Aurora quarterly hardware budget cap\n"
        "    return spend_usd <= 48500.0\n",
        encoding="utf-8",
    )
    (root / "data" / "expenses.csv").write_text(
        "project,quarter,category,amount_usd\n"
        "aurora,Q4,hardware,31200\n"
        "aurora,Q4,cloud,9400\n",
        encoding="utf-8",
    )
    (root / "logs" / "deploy_aurora.log").write_text(
        "2026-12-20 INFO starting aurora deployment\n"
        "2026-12-20 WARN hardware spend approaching quarterly budget cap 48500\n",
        encoding="utf-8",
    )
    (root / "docs" / "release_notes.rst").write_text(
        "Release Notes\n=============\n\n"
        "Added Project Aurora failover protocol and canary rollback checks.\n",
        encoding="utf-8",
    )
    (root / "configs" / "service.json").write_text(
        json.dumps({"service": "aurora-api", "port": 8443, "tls": True}, indent=2) + "\n",
        encoding="utf-8",
    )

    # Excluded noisy directories + binary file that MUST NEVER appear in search_docs results!
    for skip_dir in (".git", ".venv", "__pycache__", "node_modules"):
        d = root / skip_dir
        d.mkdir()
        (d / "poison_aurora.md").write_text(
            "# Quarterly Hardware Cap\n"
            "Project Aurora quarterly hardware budget cap POISON_999999.\n",
            encoding="utf-8",
        )
    (root / "data" / "blob.bin").write_bytes(b"\x00\x01Project Aurora budget cap\x00\xff")


def test_search_docs_65_file_workspace_speed_ranking_sandbox_and_prefetch(tmp_path: Path) -> None:
    ws = tmp_path / "ws65"
    ws.mkdir()
    _build_65_file_synthetic_workspace(ws)

    # Outside file & escaping symlink for sandbox verification
    outside = tmp_path / "secret_outside.md"
    outside.write_text("# Quarterly Hardware Cap\nOUTSIDE_SECRET_AURORA_CAP\n", encoding="utf-8")
    os.symlink(outside, ws / "docs" / "escape_link.md")

    policy = ToolPolicy(workspace_root=ws)
    registry = ToolRegistry(policy)

    # 1. Registered as built-in read_only=True tool with deterministic schema
    spec = registry.get("search_docs")
    assert spec is not None
    assert spec.read_only is True
    assert "search_docs" in registry.tool_names(read_only_only=True)
    assert SEARCH_DOCS_EXTENSIONS >= {".md", ".txt", ".json", ".csv", ".py", ".yaml", ".yml", ".rst", ".log"}

    # 2. Sub-50 ms pure-CPU BM25 ranking across 65 files with grounded [file:line_start-line_end]
    t0 = time.perf_counter()
    hits, files_scanned, elapsed_ms = search_workspace_docs(
        policy,
        "Project Aurora quarterly hardware budget cap",
        path=".",
        top_k=6,
        max_snippet_chars=400,
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    assert files_scanned == 65
    assert wall_ms < 50.0, f"search_docs took {wall_ms:.2f} ms (> 50 ms budget) over 65 files!"
    assert elapsed_ms < 50.0
    assert len(hits) >= 3
    hit_paths = [h.path for h in hits]
    assert "docs/q4_budget_policy.md" in hit_paths[:2]
    assert len(set(hit_paths[:4])) >= 3  # Multi-document synthesis spans multiple files!
    for h in hits:
        assert h.line_start >= 1 and h.line_end >= h.line_start
        assert h.score > 0.0
        assert len(h.snippet) <= 400
        assert "POISON_999999" not in h.snippet
        assert "OUTSIDE_SECRET_AURORA_CAP" not in h.snippet
        assert not any(bad in h.path for bad in (".git", ".venv", "__pycache__", "node_modules", "escape_link"))

    # 3. ToolRegistry execution format `[file:line_start-line_end]` + score + snippet
    res = registry.execute(
        _make_call(
            "search_docs",
            {"query": "Project Aurora quarterly hardware budget cap", "top_k": 5, "max_snippet_chars": 300},
        )
    )
    assert res.ok is True
    assert "[docs/q4_budget_policy.md:" in res.output
    assert "score=" in res.output
    assert "48,500" in res.output or "48500" in res.output
    assert "POISON_999999" not in res.output
    assert "OUTSIDE_SECRET_AURORA_CAP" not in res.output

    # 4. Strict workspace boundary confinement
    esc_rel = registry.execute(_make_call("search_docs", {"query": "OUTSIDE_SECRET", "path": ".."}))
    esc_abs = registry.execute(_make_call("search_docs", {"query": "OUTSIDE_SECRET", "path": str(outside)}))
    esc_sym = registry.execute(
        _make_call("search_docs", {"query": "OUTSIDE_SECRET", "path": "docs/escape_link.md"})
    )
    for bad_res in (esc_rel, esc_abs, esc_sym):
        assert bad_res.ok is False
        assert "outside workspace" in (bad_res.error or "").lower()

    # 5. Participates cleanly in parallel read-only batching AND SpeculativeToolPrefetcher!
    batch_res = registry.execute_batch(
        [
            _make_call("search_docs", {"query": "hardware budget cap"}, "b1"),
            _make_call("search_docs", {"query": "failover protocol canary"}, "b2"),
            _make_call("search_docs", {"query": "aurora-api port 8443"}, "b3"),
        ]
    )
    assert all(r.ok for r in batch_res)
    assert "docs/q4_budget_policy.md" in batch_res[0].output
    assert "docs/release_notes.rst" in batch_res[1].output
    assert "configs/service.json" in batch_res[2].output

    prefetcher = SpeculativeToolPrefetcher(root_dir=ws, max_workers=2)
    try:
        registered = registry.register_read_only_with_prefetcher(prefetcher)
        assert "search_docs" in registered
        events = prefetcher.feed(
            "req_sdocs",
            '<tool_call>{"name":"search_docs","arguments":{"query":"aurora-api port 8443"}}</tool_call>',
        )
        assert len(events) == 1 and events[0].status == "dispatched"
        pf_res = registry.execute_batch(
            [_make_call("search_docs", {"query": "aurora-api port 8443"}, "pf1")],
            prefetcher=prefetcher,
            request_id="req_sdocs",
        )[0]
        assert pf_res.ok is True
        assert pf_res.from_prefetch is True
        assert "configs/service.json" in pf_res.output
    finally:
        prefetcher.shutdown(wait=True)


# ===========================================================================
# 5. Deliverable 2: `b11_isdpo_bridge` Wired Into `b11_sleep_daemon.py` Phase C
# ===========================================================================


@pytest.mark.parametrize("objective", ["on_policy_isdpo", "on_policy_kl_dapo"])
def test_b11_isdpo_bridge_phase_c_grad_checkpoint_and_brier_rollback_canary(
    tmp_path: Path, objective: str
) -> None:
    import importlib.util

    if importlib.util.find_spec("sg_online_isdpo") is None:
        pytest.skip("Optional sg_online_isdpo plugin package not installed")
    assert is_isdpo_bridge_available() is True

    captured_cfg: dict[str, Any] = {}
    captured_ep_ids: list[str] = []

    def _pure_cpu_mock_isdpo_runner(
        model_path: str | Path,
        sleep_episodes: list[Any],
        isdpo_cfg: Any,
        *,
        anchor_examples: list[Any],
        out_dir: Path,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        del model_path, anchor_examples
        captured_cfg["grad_checkpoint"] = bool(getattr(isdpo_cfg, "grad_checkpoint", False))
        captured_cfg["kl_coef"] = float(getattr(isdpo_cfg, "kl_coef", 0.0))
        captured_cfg["max_brier_increase"] = float(getattr(isdpo_cfg, "max_brier_increase", 0.0))
        captured_cfg["max_ret_drop"] = float(getattr(isdpo_cfg, "max_ret_drop", 0.0))
        captured_ep_ids.clear()
        captured_ep_ids.extend(str(ep.episode_id) for ep in sleep_episodes)
        return {
            "adapter_dir": str(out_dir),
            "anchor_leak": 1e-8,
            "anchor_kl": 0.0008,
            "initial_loss": 1.25,
            "final_loss": 0.42,
            "tensors": {
                "model.layers.0.self_attn.q_proj.lora_A": np.zeros((8, 16), dtype=np.float32),
                "model.layers.0.self_attn.q_proj.lora_B": np.zeros((16, 8), dtype=np.float32),
            },
        }

    cfg = SleepConsolidationConfig(
        consolidation_objective=objective,  # type: ignore[arg-type]
        grad_checkpoint=True,
        max_brier_increase=0.02,
        max_retention_drop=0.01,
        kl_coef=0.03,
    )
    cons = LocalSleepConsolidator(tmp_path / f"sleep_{objective}", config=cfg)
    try:
        # Mix valid L3 verified episodes, unverified model inference, and mutable L2 user facts
        for i in range(3):
            cons.buffer.record_episode(
                episode_id=f"l3-ok-{i}",
                prompt=f"Fix schema error #{i}",
                failed_draft="bad json",
                verified_solution='{"status": "ok"}',
                verifier_kind="pytest",
                surprise_nll=1.9,
                domain="tools",
            )
        cons.buffer.record_episode(
            episode_id="l2-mutable-fact",
            prompt="User moved to Tokyo",
            failed_draft="Boston",
            verified_solution="Tokyo",
            verifier_kind="pytest",
            surprise_nll=2.5,
            domain="user_fact",
        )
        cons.buffer.record_episode(
            episode_id="unverified-guess",
            prompt="Guess timeout value",
            failed_draft="10",
            verified_solution="30",
            verifier_kind="model_inference",
            surprise_nll=2.2,
            domain="tools",
        )

        # Cycle 1: Calibrated Brier PASS (ΔBrier = +0.01 <= +0.02, retention_drop = 0.004 <= 0.01)
        rep_pass = cons.run_consolidation_cycle(
            model_path="/tmp/mock-deltanet-model",
            anchor_examples=[{"prompt": "anchor"}],
            isdpo_runner=_pure_cpu_mock_isdpo_runner,
            canary_fn=lambda _ctx: {
                "anchor_leak": 1e-8,
                "anchor_kl": 0.0008,
                "smoke_regressions": 0,
                "baseline_brier": 0.145,
                "candidate_brier": 0.155,  # ΔBrier = +0.010 <= +0.02!
                "baseline_retention": 0.90,
                "candidate_retention": 0.896,  # drop = 0.004 <= 0.01!
                "tool_syntax_pass_rate": 1.0,
            },
        )
        assert rep_pass.promoted is True
        assert rep_pass.consolidation_objective == objective
        assert rep_pass.grad_checkpoint is True
        assert captured_cfg["grad_checkpoint"] is True
        assert captured_cfg["max_brier_increase"] == pytest.approx(0.02)
        assert captured_cfg["max_ret_drop"] == pytest.approx(0.01)
        assert set(captured_ep_ids) == {"l3-ok-0", "l3-ok-1", "l3-ok-2"}
        assert "l2-mutable-fact" in rep_pass.excluded_non_l3_episode_ids
        assert "unverified-guess" in rep_pass.excluded_non_l3_episode_ids
        assert rep_pass.canary_result is not None and rep_pass.canary_result.passed is True
        active_after_pass = cons.ring.active_checkpoint()
        assert active_after_pass is not None

        # Cycle 2: Calibrated Brier FAIL (ΔBrier = +0.035 > +0.02!) -> MUST reject & keep slot 1 intact!
        cons.buffer.record_episode(
            episode_id="l3-brier-fail",
            prompt="Refactor tool dispatch",
            failed_draft="broken",
            verified_solution="fixed",
            verifier_kind="verified_test_pass",
            surprise_nll=2.1,
            domain="coding",
        )
        rep_fail = cons.run_isdpo_bridge_cycle(
            model_path="/tmp/mock-deltanet-model",
            anchor_examples=[{"prompt": "anchor"}],
            isdpo_runner=_pure_cpu_mock_isdpo_runner,
            canary_fn=lambda _ctx: {
                "anchor_leak": 1e-8,
                "anchor_kl": 0.001,
                "smoke_regressions": 0,
                "baseline_brier": 0.145,
                "candidate_brier": 0.180,  # ΔBrier = +0.035 > +0.02!
                "baseline_retention": 0.90,
                "candidate_retention": 0.90,
                "tool_syntax_pass_rate": 1.0,
            },
        )
        assert rep_fail.promoted is False
        assert rep_fail.gate_result.passed is False
        assert any("brier_increase" in r for r in rep_fail.gate_result.failure_reasons)
        assert rep_fail.canary_result is not None and rep_fail.canary_result.should_rollback is True
        assert cons.ring.active_checkpoint() == active_after_pass  # Atomic rollback ring preserved!
    finally:
        cons.close()
