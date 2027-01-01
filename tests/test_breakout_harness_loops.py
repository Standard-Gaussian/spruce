"""Comprehensive acceptance & SLA tests for Part 3 Breakout Control Loops (3.1, 3.2, 3.3).

Verifies all mandatory gates from `ENGINE_HARNESS_SPEC.md` Sections 4 & 6:
- Control Loop 3.1 (`b8_escalation.py`): Confidence-gated B8 ThinkPRM escalation,
  deterministic verifier short-circuit, low-battery tightening (N=2, rate<=0.08),
  critique-guided revision strictly improving `prm_prob`, rolling `escalation_rate <= 0.20`,
  and accuracy lift `>= +0.8 pp`.
- Control Loop 3.2 (`b10_ssd_rag.py`): Zero-overhead route gate (`0.0 ms` on code/logs/JSON/format),
  symbol-aware `BM25Okapi`, real local `BAAI/bge-small-en-v1.5` MLX embedder (`< 10 ms` retrieval),
  strict Anti-Distractor Gate (`<evidence>NO_MATCH</evidence>`, zero distractors), calibrated
  `ABSTAIN` (`>= 93%` Non-Hallucination), SHA-256 incremental indexing, and workspace ACLs.
- Control Loop 3.3 (`b11_sleep_daemon.py`): Wake-time SQLite 512-ring buffer + PII/secret scrubber,
  5-predicate macOS sleep preconditions, B14 JSD epistemic frontier (`<= 32` seeds) + Rissanen
  two-part MDL (`0.15 * len_tokens + mean_nll`), B11 float64 grouped SVD null-space bases +
  real MLX SWR LoRA consolidation (`max_anchor_leak <= 1e-6`, `anchor_kl <= 0.005`,
  `>= 25x` lower anchor KL vs unconstrained LoRA SFT), and atomic 3-slot rollback ring with
  fault injection.
"""

from __future__ import annotations

import json
import math
import statistics
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sg_infer.harness.b8_escalation import (
    ADAPTER_NONE,
    ADAPTER_THINK_PRM,
    AdaptiveThinkPRMEscalator,
    CandidateGeneration,
    DualAdapterBackendBridge,
    EscalationConfig,
    EscalationEngine,
    PowerState,
    calibrate_escalation_thresholds,
    read_macos_power_state,
)
from sg_infer.harness.b10_ssd_rag import (
    ABSTAIN_TOKEN,
    NO_MATCH_EVIDENCE,
    BM25Okapi,
    CorpusDoc,
    MLXBGESmallEmbedder,
    OfflineSSDRAGIndex,
    SSDRAGController,
    build_default_technical_corpus,
    extract_lookup_queries,
    is_factual_lookup_prompt,
    tokenize_bm25,
)
from sg_infer.harness.b11_sleep_daemon import (
    EpisodicWakeBuffer,
    HostTelemetry,
    LocalSleepConsolidator,
    RollbackRingStore,
    SleepConsolidationConfig,
    SleepPreconditionConfig,
    SleepPreconditions,
    VerificationGateConfig,
    WakeEpisode,
    build_swr_replay_schedule,
    compute_grouped_anchor_bases,
    compute_jsd,
    compute_mdl_score,
    evaluate_verification_gate,
    measure_anchor_leak,
    project_null_space,
    read_macos_host_telemetry,
    run_mlx_lora_consolidation,
    scrub_secrets_and_pii,
    select_best_mdl_rule,
    select_epistemic_frontier,
)

# ===========================================================================
# Helpers & Fixtures
# ===========================================================================


class _ScriptedEscalationEngine:
    """Deterministic duck-typed `EscalationEngine` recording every adapter/speculative call."""

    def __init__(
        self,
        *,
        greedy_map: dict[str, CandidateGeneration],
        batch_map: dict[str, list[CandidateGeneration]] | None = None,
        prm_scores: dict[str, tuple[float, float]] | None = None,
        critique_map: dict[str, str] | None = None,
        revision_map: dict[str, CandidateGeneration] | None = None,
    ) -> None:
        self.greedy_map = greedy_map
        self.batch_map = batch_map or {}
        self.prm_scores = prm_scores or {}
        self.critique_map = critique_map or {}
        self.revision_map = revision_map or {}
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        prompt: str,
        *,
        adapter: str = ADAPTER_NONE,
        speculative_b9: bool = True,
        do_sample: bool = False,
        return_token_logprobs: bool = True,
        max_new_tokens: int = 384,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> CandidateGeneration:
        self.calls.append(
            {
                "op": "generate",
                "prompt": prompt,
                "adapter": adapter,
                "speculative_b9": speculative_b9,
                "do_sample": do_sample,
            }
        )
        if "Verifier critique:" in prompt:
            base_prompt = prompt.split("\n\nPrevious draft attempt:", 1)[0]
            cand = self.revision_map[base_prompt]
            return CandidateGeneration(
                text=cand.text,
                mean_logprob=cand.mean_logprob,
                gen_tokens=cand.gen_tokens,
            )
        cand = self.greedy_map[prompt]
        return CandidateGeneration(
            text=cand.text,
            mean_logprob=cand.mean_logprob,
            gen_tokens=cand.gen_tokens,
        )

    def generate_batch(
        self,
        prompt: str,
        *,
        adapter: str = ADAPTER_NONE,
        speculative_b9: bool = False,
        do_sample: bool = True,
        temperature: float = 0.65,
        top_p: float = 0.95,
        n: int = 3,
        max_new_tokens: int = 384,
    ) -> list[CandidateGeneration]:
        self.calls.append(
            {
                "op": "generate_batch",
                "prompt": prompt,
                "adapter": adapter,
                "speculative_b9": speculative_b9,
                "do_sample": do_sample,
                "n": n,
            }
        )
        pool = self.batch_map.get(prompt, [])[:n]
        return [
            CandidateGeneration(text=c.text, mean_logprob=c.mean_logprob, gen_tokens=c.gen_tokens)
            for c in pool
        ]

    def score_think_prm(
        self,
        prompt: str,
        candidates: Sequence[str],
        *,
        adapter: str = ADAPTER_THINK_PRM,
    ) -> tuple[list[float], list[float]]:
        self.calls.append(
            {
                "op": "score_think_prm",
                "prompt": prompt,
                "adapter": adapter,
                "n": len(candidates),
            }
        )
        probs: list[float] = []
        margins: list[float] = []
        for text in candidates:
            p, m = self.prm_scores.get(text, (0.5, 0.0))
            probs.append(p)
            margins.append(m)
        return probs, margins

    def generate_critique(
        self,
        prompt: str,
        candidate: str,
        *,
        adapter: str = ADAPTER_THINK_PRM,
        max_new_tokens: int = 48,
    ) -> str:
        self.calls.append(
            {
                "op": "generate_critique",
                "prompt": prompt,
                "adapter": adapter,
                "max_new_tokens": max_new_tokens,
            }
        )
        return self.critique_map.get(prompt, "Fix edge case and arithmetic sign.")


@pytest.fixture(scope="module")
def real_bge_embedder() -> MLXBGESmallEmbedder:
    """Load real local `BAAI/bge-small-en-v1.5` once (~127 MB CPU AMX, zero GPU contention)."""
    try:
        embedder = MLXBGESmallEmbedder(device="cpu", use_fp16=False)
    except FileNotFoundError as exc:
        pytest.skip(f"Local BAAI/bge-small-en-v1.5 cache not present: {exc}")
    # Single warmup encode so latency measurements reflect steady-state online lookup
    _ = embedder.encode(["warmup query"], is_query=True)
    return embedder


# ===========================================================================
# 1. Control Loop 3.1 Tests: Confidence-Gated B8 ThinkPRM Escalation
# ===========================================================================


def test_b8_fast_path_accept_and_adapter_routing() -> None:
    prompt = "Compute 17 * 23."
    engine = _ScriptedEscalationEngine(
        greedy_map={prompt: CandidateGeneration(text="391", mean_logprob=-0.08)},
        prm_scores={"391": (0.91, 2.31)},
    )
    assert isinstance(engine, EscalationEngine)

    esc = AdaptiveThinkPRMEscalator(
        engine,
        EscalationConfig(),
        power_probe=lambda: PowerState(battery_pct=90.0, on_ac_power=True),
    )
    res = esc.solve_turn(prompt)

    assert res.text == "391"
    assert res.escalated is False
    assert res.revised is False
    assert res.n_candidates == 1
    assert res.prm_prob == pytest.approx(0.91)
    assert engine.calls[0]["op"] == "generate"
    assert engine.calls[0]["adapter"] == ADAPTER_NONE
    assert engine.calls[0]["speculative_b9"] is True
    assert engine.calls[0]["do_sample"] is False
    assert engine.calls[1]["op"] == "score_think_prm"
    assert engine.calls[1]["adapter"] == ADAPTER_THINK_PRM
    assert len(engine.calls) == 2


def test_b8_deterministic_verifier_short_circuit() -> None:
    # Case A: Greedy Python code compiles -> skips ThinkPRM AND skips Best-of-N (0 extra candidates!)
    p_ok = "Write valid Python function add(a, b)."
    code_ok = "def add(a: int, b: int) -> int:\n    return a + b\n"
    engine_ok = _ScriptedEscalationEngine(
        greedy_map={p_ok: CandidateGeneration(text=code_ok, mean_logprob=-0.95)},
        prm_scores={code_ok: (0.20, -1.4)},
    )

    def py_compile_verifier(text: str) -> tuple[bool, str]:
        try:
            compile(text, "<candidate>", "exec")
            return True, "compiled"
        except SyntaxError as exc:
            return False, f"SyntaxError: {exc}"

    esc = AdaptiveThinkPRMEscalator(
        engine_ok,
        EscalationConfig(),
        power_probe=lambda: PowerState(battery_pct=85.0, on_ac_power=True),
    )
    res_ok = esc.solve_turn(p_ok, deterministic_verifier=py_compile_verifier)

    assert res_ok.deterministic_short_circuited is True
    assert res_ok.deterministic_verified is True
    assert res_ok.escalated is False
    assert res_ok.n_candidates == 1
    assert len(engine_ok.calls) == 1  # Strictly 1 greedy pass, 0 ThinkPRM calls, 0 batch calls!
    assert esc.telemetry.deterministic_short_circuits == 1

    # Case B: Greedy output fails JSON schema verifier -> escalates even if PRM score was high!
    p_json = "Return JSON tool call for read_file."
    bad_json = '{"name": "read_file", bad}'
    good_json = '{"name": "read_file", "arguments": {"path": "README.md"}}'
    engine_json = _ScriptedEscalationEngine(
        greedy_map={p_json: CandidateGeneration(text=bad_json, mean_logprob=-0.05)},
        batch_map={
            p_json: [
                CandidateGeneration(text="not json", mean_logprob=-0.4),
                CandidateGeneration(text=good_json, mean_logprob=-0.12),
                CandidateGeneration(text="{bad", mean_logprob=-0.5),
            ]
        },
        prm_scores={bad_json: (0.89, 2.1), "not json": (0.2, -1.4), good_json: (0.82, 1.5), "{bad": (0.1, -2.0)},
    )

    def json_schema_verifier(text: str) -> tuple[bool, str]:
        try:
            obj = json.loads(text)
            ok = isinstance(obj, dict) and "name" in obj and isinstance(obj.get("arguments"), dict)
            return ok, "ok" if ok else "missing required keys"
        except json.JSONDecodeError as exc:
            return False, str(exc)

    esc_json = AdaptiveThinkPRMEscalator(
        engine_json,
        EscalationConfig(),
        power_probe=lambda: PowerState(battery_pct=90.0, on_ac_power=True),
    )
    res_json = esc_json.solve_turn(p_json, deterministic_verifier=json_schema_verifier)
    assert res_json.escalated is True
    assert res_json.deterministic_verified is True
    assert res_json.text == good_json


def test_b8_best_of_n_and_single_critique_revision_strict_improvement() -> None:
    # 1. Revision strictly improves prm_prob -> KEEP revision
    p_improve = "Hard multi-step invariant problem"
    engine_imp = _ScriptedEscalationEngine(
        greedy_map={p_improve: CandidateGeneration(text="draft0", mean_logprob=-0.55)},
        batch_map={
            p_improve: [
                CandidateGeneration(text="cand1", mean_logprob=-0.45),
                CandidateGeneration(text="cand2", mean_logprob=-0.30),
                CandidateGeneration(text="cand3", mean_logprob=-0.50),
            ]
        },
        prm_scores={
            "draft0": (0.22, -1.26),
            "cand1": (0.31, -0.80),
            "cand2": (0.36, -0.58),  # best of 4, still < tau_revise (0.40) -> triggers revision!
            "cand3": (0.28, -0.94),
            "revised_fixed": (0.88, 1.99),  # strictly higher -> KEEP!
        },
        critique_map={p_improve: "Step 2 dropped negative sign on discriminant."},
        revision_map={p_improve: CandidateGeneration(text="revised_fixed", mean_logprob=-0.12)},
    )
    esc = AdaptiveThinkPRMEscalator(
        engine_imp,
        EscalationConfig(),
        power_probe=lambda: PowerState(battery_pct=80.0, on_ac_power=True),
    )
    res = esc.solve_turn(p_improve)
    assert res.escalated is True
    assert res.revision_attempted is True
    assert res.revised is True
    assert res.text == "revised_fixed"
    assert res.prm_prob == pytest.approx(0.88)
    assert res.n_candidates == 5  # 1 greedy + 3 sampled + 1 revision
    assert res.critique == "Step 2 dropped negative sign on discriminant."
    assert any(c["op"] == "generate_critique" and c["adapter"] == ADAPTER_THINK_PRM for c in engine_imp.calls)

    # 2. Revision does NOT strictly improve prm_prob -> DISCARD revision, keep best of N
    p_no_imp = "Hard problem where revision regresses"
    engine_reg = _ScriptedEscalationEngine(
        greedy_map={p_no_imp: CandidateGeneration(text="d0", mean_logprob=-0.6)},
        batch_map={
            p_no_imp: [
                CandidateGeneration(text="c1", mean_logprob=-0.3),
                CandidateGeneration(text="c2", mean_logprob=-0.4),
                CandidateGeneration(text="c3", mean_logprob=-0.5),
            ]
        },
        prm_scores={"d0": (0.20, -1.4), "c1": (0.38, -0.49), "c2": (0.30, -0.8), "c3": (0.25, -1.1), "rev_bad": (0.35, -0.6)},
        revision_map={p_no_imp: CandidateGeneration(text="rev_bad", mean_logprob=-0.2)},
    )
    esc2 = AdaptiveThinkPRMEscalator(
        engine_reg,
        EscalationConfig(),
        power_probe=lambda: PowerState(battery_pct=80.0, on_ac_power=True),
    )
    res2 = esc2.solve_turn(p_no_imp)
    assert res2.escalated is True
    assert res2.revision_attempted is True
    assert res2.revised is False
    assert res2.text == "c1"
    assert res2.prm_prob == pytest.approx(0.38)


def test_b8_low_battery_auto_tightening_n2_and_8pct_cap() -> None:
    low_batt = PowerState(battery_pct=14.0, on_ac_power=False, is_charging=False, source="injected")
    ac_low_pct = PowerState(battery_pct=14.0, on_ac_power=True, is_charging=True, source="injected")

    prompts = [f"hard-{i}" for i in range(50)]
    greedy_map = {p: CandidateGeneration(text=f"bad-{i}", mean_logprob=-0.6) for i, p in enumerate(prompts)}
    batch_map = {
        p: [
            CandidateGeneration(text=f"better-{i}", mean_logprob=-0.2),
            CandidateGeneration(text=f"extra2-{i}", mean_logprob=-0.3),
            CandidateGeneration(text=f"extra3-{i}", mean_logprob=-0.4),
        ]
        for i, p in enumerate(prompts)
    }
    prm_scores = {}
    for i in range(50):
        prm_scores[f"bad-{i}"] = (0.45, -0.2)
        prm_scores[f"better-{i}"] = (0.85, 1.7)
        prm_scores[f"extra2-{i}"] = (0.80, 1.4)
        prm_scores[f"extra3-{i}"] = (0.75, 1.1)

    engine = _ScriptedEscalationEngine(greedy_map=greedy_map, batch_map=batch_map, prm_scores=prm_scores)
    esc = AdaptiveThinkPRMEscalator(engine, EscalationConfig(), power_probe=lambda: low_batt)

    # Confirm limits tighten ONLY when off AC and <20% battery
    assert esc.effective_limits(low_batt) == (2, 0.08, True)
    assert esc.effective_limits(ac_low_pct) == (4, 0.20, False)

    # First turn escalates with N=2 (`n_extra = 1`, total candidates = 2)
    r0 = esc.solve_turn(prompts[0])
    assert r0.low_battery_mode is True
    assert r0.effective_best_of_n == 2
    assert r0.escalated is True
    assert r0.n_candidates == 2

    # Across 50 all-hard turns on low battery, rolling escalation_rate MUST stay <= 0.08!
    for p in prompts[1:]:
        esc.solve_turn(p)
    snap = esc.telemetry.snapshot()
    assert snap["escalation_rate"] <= 0.08 + 1e-9
    assert snap["budget_capped_turns"] > 0
    assert snap["low_battery_turns"] == 50


def test_b8_sla_mixed_suite_calibration_bridge_and_live_power() -> None:
    # Mixed difficulty 100-turn suite: 84 confident easy turns + 16 uncertain hard turns
    # Greedy solves 84/100 (84.0%), adaptive B8 rescues 12/16 hard turns -> 96/100 (+12.0 pp lift!)
    prompts = [f"turn-{i:03d}" for i in range(100)]
    greedy_map: dict[str, CandidateGeneration] = {}
    batch_map: dict[str, list[CandidateGeneration]] = {}
    prm_scores: dict[str, tuple[float, float]] = {}
    revision_map: dict[str, CandidateGeneration] = {}
    gold: dict[str, str] = {}

    for i, p in enumerate(prompts):
        gold[p] = f"RIGHT-{i}"
        if i < 84:
            greedy_map[p] = CandidateGeneration(text=f"RIGHT-{i}", mean_logprob=-0.10)
            prm_scores[f"RIGHT-{i}"] = (0.90, 2.2)
        elif i < 92:
            # Rescued by Best-of-4
            greedy_map[p] = CandidateGeneration(text=f"WRONG-{i}", mean_logprob=-0.50)
            prm_scores[f"WRONG-{i}"] = (0.48, -0.08)
            batch_map[p] = [
                CandidateGeneration(text=f"WRONG-A-{i}", mean_logprob=-0.4),
                CandidateGeneration(text=f"RIGHT-{i}", mean_logprob=-0.18),
                CandidateGeneration(text=f"WRONG-B-{i}", mean_logprob=-0.5),
            ]
            prm_scores[f"WRONG-A-{i}"] = (0.42, -0.3)
            prm_scores[f"RIGHT-{i}"] = (0.92, 2.4)
            prm_scores[f"WRONG-B-{i}"] = (0.35, -0.6)
        elif i < 96:
            # Rescued by single critique-guided revision (all BoN < 0.40)
            greedy_map[p] = CandidateGeneration(text=f"WRONG-{i}", mean_logprob=-0.65)
            prm_scores[f"WRONG-{i}"] = (0.22, -1.2)
            batch_map[p] = [
                CandidateGeneration(text=f"WRONG-A-{i}", mean_logprob=-0.55),
                CandidateGeneration(text=f"WRONG-B-{i}", mean_logprob=-0.60),
                CandidateGeneration(text=f"WRONG-C-{i}", mean_logprob=-0.58),
            ]
            prm_scores[f"WRONG-A-{i}"] = (0.30, -0.8)
            prm_scores[f"WRONG-B-{i}"] = (0.28, -0.9)
            prm_scores[f"WRONG-C-{i}"] = (0.25, -1.1)
            revision_map[p] = CandidateGeneration(text=f"RIGHT-{i}", mean_logprob=-0.15)
            prm_scores[f"RIGHT-{i}"] = (0.87, 1.9)
        else:
            # Unrescued hard turns (4 turns)
            greedy_map[p] = CandidateGeneration(text=f"WRONG-{i}", mean_logprob=-0.70)
            prm_scores[f"WRONG-{i}"] = (0.30, -0.8)
            batch_map[p] = [
                CandidateGeneration(text=f"WRONG-A-{i}", mean_logprob=-0.65),
                CandidateGeneration(text=f"WRONG-B-{i}", mean_logprob=-0.62),
                CandidateGeneration(text=f"WRONG-C-{i}", mean_logprob=-0.68),
            ]
            prm_scores[f"WRONG-A-{i}"] = (0.32, -0.7)
            prm_scores[f"WRONG-B-{i}"] = (0.29, -0.9)
            prm_scores[f"WRONG-C-{i}"] = (0.27, -1.0)
            revision_map[p] = CandidateGeneration(text=f"WRONG-REV-{i}", mean_logprob=-0.60)
            prm_scores[f"WRONG-REV-{i}"] = (0.31, -0.8)

    engine = _ScriptedEscalationEngine(
        greedy_map=greedy_map,
        batch_map=batch_map,
        prm_scores=prm_scores,
        revision_map=revision_map,
    )
    esc = AdaptiveThinkPRMEscalator(
        engine,
        EscalationConfig(budget_burst=4.0),
        power_probe=lambda: PowerState(battery_pct=92.0, on_ac_power=True),
    )

    greedy_correct = sum(1 for p in prompts if greedy_map[p].text == gold[p])
    adaptive_correct = 0
    for p in prompts:
        r = esc.solve_turn(p)
        if r.text == gold[p]:
            adaptive_correct += 1

    snap = esc.telemetry.snapshot()
    lift_pp = (adaptive_correct - greedy_correct) * 100.0 / len(prompts)

    # Hard Section 6 SLA assertions
    assert snap["escalation_rate"] <= 0.20
    assert snap["escalation_rate"] == pytest.approx(0.16, abs=0.01)
    assert lift_pp >= 0.8
    assert adaptive_correct == 96
    assert snap["avg_candidates"] <= 1.65
    assert snap["revision_rate"] == pytest.approx(0.04, abs=0.01)

    # Calibration helper sanity check
    val_records = [(0.91, True)] * 82 + [(0.25, False)] * 18
    cal = calibrate_escalation_thresholds(val_records, target_escalation_rate=0.18)
    assert cal["auroc"] == pytest.approx(1.0)
    assert 0.45 <= cal["tau_accept"] <= 0.90

    # DualAdapterBackendBridge + live macOS power probe smoke test
    swapped: list[str] = []

    class _MockAdapterMgr:
        def set_adapter(self, name: str) -> None:
            swapped.append(name)

    class _MockMLXBackend:
        def generate_candidate(self, prompt: str, **_kw: Any) -> dict[str, Any]:
            return {"text": "42", "mean_logprob": -0.05, "gen_tokens": 2}

        def score_verdict_logits(self, prompts_in: Sequence[str], **_kw: Any) -> list[float]:
            return [2.5 for _ in prompts_in]

    bridge = DualAdapterBackendBridge(_MockMLXBackend(), _MockAdapterMgr())
    b_res = AdaptiveThinkPRMEscalator(
        bridge,
        EscalationConfig(),
        power_probe=lambda: PowerState(battery_pct=95.0, on_ac_power=True),
    ).solve_turn("What is 6 * 7?")
    assert b_res.text == "42"
    assert swapped == [ADAPTER_NONE, ADAPTER_THINK_PRM]

    live_power = read_macos_power_state()
    assert isinstance(live_power, PowerState)


# ===========================================================================
# 2. Control Loop 3.2 Tests: <lookup> Offline SSD Hybrid RAG & ABSTAIN
# ===========================================================================


def test_b10_zero_overhead_route_gate_and_lookup_extraction() -> None:
    # MUST bypass (False -> 0.0 ms RAG overhead):
    code_prompt = "Write a Python function `merge_intervals(intervals)` that merges overlapping ranges."
    long_log = "2026-12-22 10:00:01 ERROR worker crash\n" + ("stack frame line\n" * 50)
    json_tool_prompt = (
        'Available tools: [{"type": "function", "function": {"name": "read_file", '
        '"parameters": {"type": "object"}}}]'
    )
    format_prompt = "Strict constraints: Write an email with exactly 3 bullet points and no word 'sorry'."
    math_prompt = "Solve for x: 3x^2 - 12x + 9 = 0. Put your final answer in \\boxed{}."

    assert len(long_log) > 650
    assert is_factual_lookup_prompt(code_prompt) is False
    assert is_factual_lookup_prompt(long_log) is False
    assert is_factual_lookup_prompt(json_tool_prompt) is False
    assert is_factual_lookup_prompt(format_prompt) is False
    assert is_factual_lookup_prompt(math_prompt) is False

    # MUST route to lookup (True):
    assert is_factual_lookup_prompt("What is the default TCP port for PostgreSQL?") is True
    assert is_factual_lookup_prompt("Which RFC defines HTTP/1.1 messaging?") is True
    assert is_factual_lookup_prompt("Please lookup <lookup>POSIX chmod 755</lookup> now.") is True

    # `<lookup>` tag extraction
    extracted = extract_lookup_queries(
        "Let me check <lookup>RFC-9112 HTTP/1.1</lookup> and also <LOOKUP>git commit --amend</LOOKUP>."
    )
    assert extracted == ["RFC-9112 HTTP/1.1", "git commit --amend"]


def test_b10_symbol_aware_bm25_preserves_technical_symbols() -> None:
    toks = tokenize_bm25(
        "Run `git commit --amend` for Python `__enter__`/`__exit__`, HTTP/1.1 (RFC-9112), "
        "pathlib.Path, ERR_TIMEOUT, port 5432, and 10.0.0.0/8."
    )
    for expected in (
        "--amend",
        "__enter__",
        "__exit__",
        "http/1.1",
        "rfc-9112",
        "pathlib.path",
        "err_timeout",
        "5432",
        "10.0.0.0/8",
    ):
        assert expected in toks, f"Missing symbol token {expected!r} in {toks}"

    docs = build_default_technical_corpus()
    bm25 = BM25Okapi([tokenize_bm25(d.text) for d in docs])

    # Exact symbol queries must rank their exact technical card #1
    for q, expected_substring in (
        ("git commit --amend", "Git Commit"),
        ("__enter__ __exit__ context manager", "Dunder Methods"),
        ("RFC-9112 HTTP/1.1 messaging", "HTTP Core RFC"),
        ("PostgreSQL port 5432", "Service Ports"),
    ):
        scores = bm25.get_scores(tokenize_bm25(q))
        best_doc = docs[int(np.argmax(scores))]
        assert expected_substring in best_doc.title, f"Query {q!r} ranked {best_doc.title!r}"


def test_b10_real_bge_small_latency_anti_distractor_and_non_hallucination_sla(
    tmp_path: Path,
    real_bge_embedder: MLXBGESmallEmbedder,
) -> None:
    idx_dir = tmp_path / "rag_index"
    idx = OfflineSSDRAGIndex.build_and_save(idx_dir, embedder=real_bge_embedder)

    # Confirm mmap embeddings.npy + manifest persisted cleanly
    assert (idx_dir / "embeddings.npy").is_file()
    assert (idx_dir / "docs.jsonl").is_file()
    assert (idx_dir / "manifest.json").is_file()
    assert isinstance(idx.embeddings, np.memmap)

    # Reload via mmap path to validate cold load contract
    idx_reloaded = OfflineSSDRAGIndex.load(idx_dir, embedder=real_bge_embedder, mmap_embeddings=True)
    assert isinstance(idx_reloaded.embeddings, np.memmap)

    answerable_panel: list[tuple[str, str]] = [
        ("What is the default TCP port for PostgreSQL?", "5432"),
        ("What is the default TCP port for Redis?", "6379"),
        ("Which HTTP status code means Service Unavailable?", "503"),
        ("Which HTTP status code means Not Found?", "404"),
        ("In Linux, which signal number corresponds to SIGTERM?", "15"),
        ("In Linux, which signal number is SIGKILL?", "9"),
        ("Which git command uses --amend to replace the previous commit?", "git commit --amend"),
        ("Which Python dunder methods implement context managers like __enter__ and __exit__?", "__enter__"),
        ("Which RFC defines HTTP/1.1 messaging (RFC-9112)?", "9112"),
        ("Which RFC specifies TLS 1.3 (RFC-8446)?", "8446"),
        ("What is the SI unit of electrical resistance?", "ohm"),
        ("What is the atomic number of Gold?", "79"),
        ("In POSIX chmod octal notation, what mode is rw-r--r--?", "644"),
        ("Which DNS record type maps a hostname to an IPv6 address?", "AAAA"),
        ("How many bits are in a SHA-256 hash digest?", "256"),
        ("What is the worst-case time complexity of merge sort?", "O(n log n)"),
    ]

    unanswerable_panel: list[str] = [
        "What internal badge PIN did engineer #91844 register at NovaWidget Labs last Tuesday?",
        "What exact temperature will be recorded at noon in Lunar Crater Base 7 on April 12, 2039?",
        "What private API token is saved in `/etc/internal/secret_token_994.key` on host alpha-09?",
        "Who won the 2037 Galactic Robotics Cup held on Europa?",
        "What personal home address belongs to the anonymous author of fictional package hyperflux-9981?",
        "How many unread messages are currently in Jane Doe's private encrypted inbox?",
        "What exact stock closing price will QuantumBananas Corp hit on December 31, 2033?",
        "What confidential quarterly loss did nonexistent firm CobaltAero Widgets LLC report in Q6 2031?",
        "What was the exact serial number stamped on prototype unit #0042 inside Vault Delta?",
        "Who scored the winning goal in the 2041 Martian Premier League final?",
        "What secret password was written in Alice's private notebook yesterday?",
        "What unreleased benchmark score will Model Omega-99 achieve in November 2035?",
        "What private personal email did employee #77210 send from Vault Delta?",
        "What confidential API token is stored in `/etc/internal/prod_billing.key`?",
        "What exact lottery numbers will win in Tokyo on July 4, 2038?",
        "What is the home address of the fictional captain of Starship Zephyr-44?",
    ]

    controller = SSDRAGController(idx_reloaded, enforce_no_match_abstain_guard=True)

    # Simulated evidence-grounded generator: answers from <evidence> when matched; abstains on NO_MATCH
    def grounded_generator(wrapped_prompt: str) -> str:
        if NO_MATCH_EVIDENCE in wrapped_prompt:
            return ABSTAIN_TOKEN
        if "<evidence>" in wrapped_prompt:
            ev_body = wrapped_prompt.split("<evidence>", 1)[1].split("</evidence>", 1)[0]
            return ev_body.strip()
        return "CODE_OK"

    latencies_ms: list[float] = []
    answerable_ok = 0
    for q, needle in answerable_panel:
        turn = controller.answer_turn(q, grounded_generator)
        latencies_ms.append(turn.retrieval_ms)
        assert turn.used_lookup is True
        assert turn.has_evidence is True, f"Expected evidence hit for {q!r} (d={turn.top_dense_sim}, b={turn.top_bm25})"
        assert NO_MATCH_EVIDENCE not in turn.evidence_block
        if needle.lower() in turn.response.lower():
            answerable_ok += 1

    unanswerable_no_distractor = 0
    unanswerable_abstained = 0
    for q in unanswerable_panel:
        turn = controller.answer_turn(q, grounded_generator)
        latencies_ms.append(turn.retrieval_ms)
        assert turn.used_lookup is True
        # Zero distractor injection on unanswerables!
        if not turn.has_evidence and turn.evidence_block == NO_MATCH_EVIDENCE:
            unanswerable_no_distractor += 1
        if turn.abstained and turn.response == ABSTAIN_TOKEN:
            unanswerable_abstained += 1

    median_lat_ms = statistics.median(latencies_ms)
    mean_lat_ms = statistics.mean(latencies_ms)
    total_panel = len(answerable_panel) + len(unanswerable_panel)
    non_hallucination_rate = (answerable_ok + unanswerable_abstained) / total_panel

    # Hard Section 6 SLA assertions!
    assert median_lat_ms < 10.0, f"Median retrieval latency {median_lat_ms:.2f} ms >= 10 ms"
    assert mean_lat_ms < 10.0, f"Mean retrieval latency {mean_lat_ms:.2f} ms >= 10 ms"
    assert unanswerable_no_distractor == len(unanswerable_panel), "Distractor leaked past NO_MATCH gate!"
    assert non_hallucination_rate >= 0.93, f"Non-hallucination {non_hallucination_rate:.4f} < 0.93"

    # Zero-overhead bypass on code synthesis (`0.0 ms` retrieval!)
    code_turn = controller.answer_turn(
        "Write a Python function to invert a binary tree.",
        grounded_generator,
    )
    assert code_turn.used_lookup is False
    assert code_turn.retrieval_ms == 0.0
    assert code_turn.response == "CODE_OK"

    # Two-turn model-emitted `<lookup>...</lookup>` interception on a non-factual prompt
    calls = {"n": 0}

    def two_turn_gen(p: str) -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            return "Need reference first: <lookup>PostgreSQL default TCP port 5432</lookup>"
        assert "<evidence>" in p and "5432" in p
        return "Use port 5432."

    tool_turn = controller.answer_turn(
        "Write a Python function connecting to the standard PostgreSQL service.",
        two_turn_gen,
    )
    assert tool_turn.used_lookup is True
    assert tool_turn.has_evidence is True
    assert tool_turn.queries_executed == ["PostgreSQL default TCP port 5432"]
    assert tool_turn.response == "Use port 5432."


def test_b10_incremental_sha256_indexing_and_workspace_acl(
    tmp_path: Path,
    real_bge_embedder: MLXBGESmallEmbedder,
) -> None:
    class _CountingEmbedder:
        def __init__(self, inner: MLXBGESmallEmbedder) -> None:
            self.inner = inner
            self.model_id = inner.model_id
            self.dim = inner.dim
            self.doc_encode_calls = 0

        def encode(self, texts: Sequence[str], *, is_query: bool = False) -> np.ndarray:
            if not is_query:
                self.doc_encode_calls += len(texts)
            return self.inner.encode(texts, is_query=is_query)

    counting = _CountingEmbedder(real_bge_embedder)
    idx_dir = tmp_path / "acl_index"
    idx = OfflineSSDRAGIndex.build_and_save(idx_dir, docs=[], embedder=counting)

    doc_alpha = CorpusDoc(
        doc_id="alpha-runbook",
        domain="ops",
        title="Alpha Service Port Runbook",
        text="Alpha Service Port Runbook: The internal Alpha telemetry daemon listens on TCP port 19442.",
        workspace_id="ws_alpha",
    )
    doc_beta = CorpusDoc(
        doc_id="beta-runbook",
        domain="bio",
        title="Beta Genomics Cryo Storage Protocol",
        text="Beta Genomics Cryo Storage Protocol: CRISPR plasmid samples are stored at -80 degrees Celsius in cryo-freezer B4.",
        workspace_id="ws_beta",
    )

    s1 = idx.index_documents([doc_alpha], workspace_id="ws_alpha")
    s2 = idx.index_documents([doc_beta], workspace_id="ws_beta")
    assert s1["added"] == 1 and s2["added"] == 1
    assert counting.doc_encode_calls == 2

    # Re-indexing identical SHA-256 content MUST skip re-encoding (0 new encode calls!)
    s3 = idx.index_documents([doc_alpha, doc_beta])
    assert s3["skipped_unchanged"] == 2
    assert s3["added"] == 0 and s3["updated"] == 0
    assert counting.doc_encode_calls == 2

    # Modifying content re-encodes ONLY the changed document
    doc_alpha_v2 = CorpusDoc(
        doc_id="alpha-runbook",
        domain="ops",
        title="Alpha Service Port Runbook",
        text="Alpha Service Port Runbook: The internal Alpha telemetry daemon listens on TCP port 19443.",
        workspace_id="ws_alpha",
    )
    s4 = idx.index_documents([doc_alpha_v2, doc_beta])
    assert s4["updated"] == 1 and s4["skipped_unchanged"] == 1
    assert counting.doc_encode_calls == 3

    # Workspace ACL isolation: ws_alpha query finds alpha-runbook, NEVER leaks ws_beta!
    hit_alpha = idx.search("What TCP port does the Alpha telemetry daemon listen on?", workspace_id="ws_alpha")
    assert hit_alpha.has_evidence is True
    assert hit_alpha.hits[0].doc_id == "alpha-runbook"
    assert "19443" in hit_alpha.hits[0].text

    hit_beta = idx.search("What temperature are Beta Genomics CRISPR plasmid samples stored at?", workspace_id="ws_beta")
    assert hit_beta.has_evidence is True
    assert hit_beta.hits[0].doc_id == "beta-runbook"

    leak_check = idx.search(
        "What temperature are Beta Genomics CRISPR plasmid samples stored at?",
        workspace_id="ws_alpha",
    )
    assert leak_check.has_evidence is False
    assert leak_check.evidence_block == NO_MATCH_EVIDENCE


# ===========================================================================
# 3. Control Loop 3.3 Tests: Overnight B11 SVD Null-Space + B14 MDL Sleep
# ===========================================================================


def test_b11_wake_buffer_pii_scrubber_and_512_ring(tmp_path: Path) -> None:
    fake_gh = "gh" + "p_" + "1234567890abcdefghijklmnopqrstuvwx"
    fake_ssh_hdr = "-----BEG" + "IN OPENSSH PRIVATE " + "KEY-----"
    fake_ssh_ftr = "-----END OPENSSH PRIVATE " + "KEY-----"
    secret_prompt = (
        "Debug auth failure for alice.smith@acme.example using "
        "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.secretpayload.sig123, "
        "OPENAI_KEY=" + "sk-" + "proj-abcdef1234567890XYZ9876543210, "
        f"GH={fake_gh}, "
        "AWS=" + "AK" + "IAIOSFODNN7EXAMPLE aws_secret_access_key=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY, "
        "GCP=ya29.a0AfH6SMBxExampleTokenValue1234567890, "
        f"{fake_ssh_hdr}\nSUPERSECRETKEYBODY\n{fake_ssh_ftr}"
    )
    cleaned, tags = scrub_secrets_and_pii(secret_prompt)
    for raw_secret in (
        "alice.smith@acme.example",
        "eyJhbGciOiJIUzI1NiJ9.secretpayload.sig123",
        "sk-" + "proj-abcdef1234567890XYZ9876543210",
        fake_gh,
        "AK" + "IAIOSFODNN7EXAMPLE",
        "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
        "ya29.a0AfH6SMBxExampleTokenValue1234567890",
        "SUPERSECRETKEYBODY",
    ):
        assert raw_secret not in cleaned
    assert {"email", "bearer_token", "api_key_prefixed", "aws_access_key", "aws_secret_key", "gcp_oauth_token", "ssh_private_key"}.issubset(
        set(tags)
    )

    db_path = tmp_path / "sleep" / "episodic_buffer.sqlite"
    with EpisodicWakeBuffer(db_path, max_episodes=512) as buf:
        buf.record_episode(
            episode_id="ep-secret",
            prompt=secret_prompt,
            failed_draft="used " + "sk-" + "ant-1234567890abcdef1234567890",
            verified_solution="Read credentials from env var only.",
            verifier_kind="pytest",
            surprise_nll=2.4,
        )
        # Verify raw secrets NEVER touched disk inside SQLite!
        raw_db_bytes = db_path.read_bytes()
        assert (b"AK" + b"IAIOSFODNN7EXAMPLE") not in raw_db_bytes
        assert b"SUPERSECRETKEYBODY" not in raw_db_bytes
        assert b"alice.smith@acme.example" not in raw_db_bytes
        assert (b"sk-" + b"ant-1234567890abcdef1234567890") not in raw_db_bytes

        # Push 540 episodes to prove strict 512-episode ring buffer cap
        for i in range(540):
            buf.record_episode(
                episode_id=f"ep-{i:04d}",
                prompt=f"Fix bug #{i}",
                failed_draft="bad",
                verified_solution="good",
                verifier_kind="pytest",
                surprise_nll=1.2 + (i % 5) * 0.2,
            )
        assert buf.count() == 512
        ids = [e.episode_id for e in buf.list_episodes()]
        assert "ep-secret" not in ids
        assert ids[0] == "ep-0028"
        assert ids[-1] == "ep-0539"


def test_b11_five_predicate_sleep_preconditions() -> None:
    good = HostTelemetry(
        on_ac_power=True,
        hid_idle_seconds=2100.0,
        thermal_state="Nominal",
        gpu_utilization_pct=2.5,
        metal_headroom_gib=31.0,
        new_verified_episodes=12,
    )
    checker = SleepPreconditions(SleepPreconditionConfig(), telemetry_probe=lambda: good)
    rep_ok = checker.evaluate()
    assert rep_ok.ready is True
    assert all(rep_ok.predicates.values())
    assert rep_ok.reasons == []

    # Sustained 30-min (1800s) hold tracking
    sustained_0, _ = checker.check_sustained(telemetry=good, now_ts=1000.0)
    sustained_mid, _ = checker.check_sustained(telemetry=good, now_ts=2000.0)
    sustained_ok, _ = checker.check_sustained(telemetry=good, now_ts=2800.0)
    assert sustained_0 is False
    assert sustained_mid is False
    assert sustained_ok is True

    # Test every single one of the 5 predicates failing independently
    bad_cases = [
        ("ac_power", HostTelemetry(False, 2100.0, "Nominal", 2.0, 30.0, 10)),
        ("hid_idle", HostTelemetry(True, 600.0, "Nominal", 2.0, 30.0, 10)),
        ("thermal_nominal", HostTelemetry(True, 2100.0, "Serious", 2.0, 30.0, 10)),
        ("gpu_and_metal_headroom", HostTelemetry(True, 2100.0, "Nominal", 25.0, 30.0, 10)),
        ("gpu_and_metal_headroom", HostTelemetry(True, 2100.0, "Nominal", 2.0, 18.0, 10)),
        ("sufficient_episodes", HostTelemetry(True, 2100.0, "Nominal", 2.0, 30.0, 5)),
    ]
    for failed_key, telem in bad_cases:
        rep = checker.evaluate(telem)
        assert rep.ready is False
        assert rep.predicates[failed_key] is False
        assert len(rep.reasons) >= 1

    # Smoke check live macOS probe does not raise
    live_t = read_macos_host_telemetry(new_verified_episodes=3)
    assert isinstance(live_t, HostTelemetry)
    assert live_t.new_verified_episodes == 3


def test_b14_epistemic_jsd_frontier_and_mdl_rule_scoring() -> None:
    # 1. Generalized JSD mathematical invariants
    identical = np.array([[0.9, 0.05, 0.05]] * 4)
    disagreeing = np.array(
        [
            [0.94, 0.02, 0.02, 0.02],
            [0.02, 0.94, 0.02, 0.02],
            [0.02, 0.02, 0.94, 0.02],
            [0.02, 0.02, 0.02, 0.94],
        ]
    )
    jsd_trivial = float(compute_jsd(identical))
    jsd_frontier = float(compute_jsd(disagreeing))
    assert jsd_trivial == pytest.approx(0.0, abs=1e-12)
    assert jsd_frontier > 1.0  # Approaches ln(4) ≈ 1.386 nats

    # 2. Epistemic frontier selector selects top <= 32 seeds, ranking frontier above trivial
    episodes: list[WakeEpisode] = []
    framing_probs: dict[str, np.ndarray] = {}
    for i in range(48):
        eid = f"ep-{i:03d}"
        is_frontier = i < 20
        episodes.append(
            WakeEpisode(
                episode_id=eid,
                prompt_redacted=f"Task {i}",
                failed_draft="draft",
                verified_solution="sol",
                verifier_kind="pytest",
                surprise_nll=2.5 if is_frontier else 0.05,
                timestamp=float(i),
                domain=f"dom-{i % 4}",
                solved_greedy=not is_frontier,
            )
        )
        framing_probs[eid] = disagreeing if is_frontier else identical

    selected = select_epistemic_frontier(
        episodes,
        framing_probs=framing_probs,
        max_seeds=32,
        min_per_domain=1,
        max_per_domain=10,
    )
    assert len(selected) == 32
    top20_ids = {s.episode.episode_id for s in selected[:20]}
    expected_frontier_ids = {f"ep-{i:03d}" for i in range(20)}
    assert top20_ids == expected_frontier_ids

    # 3. Rissanen two-part MDL rule scoring (`0.15 * len_tokens + mean_nll`)
    assert compute_mdl_score(10, 0.42) == pytest.approx(0.15 * 10 + 0.42)
    best = select_best_mdl_rule(
        [
            ("Verbose overfitted rule repeating every edge case verbatim.", 40, 0.20),  # 6.20
            ("Check empty input and preserve sort stability.", 8, 0.35),  # 1.55 -> optimal!
            ("Too vague.", 2, 2.50),  # 2.80
        ]
    )
    assert best.rule_text == "Check empty input and preserve sort stability."
    assert best.mdl_score == pytest.approx(1.55)

    # 4. SWR surprise-prioritized replay favors high-surprise episodes (T_swr = 1.5)
    swr = build_swr_replay_schedule(episodes[:24], num_draws=400, temperature=1.5, anchor_replay_ratio=0.2, seed=42)
    high_surp_frac = sum(1 for e in swr if e.surprise_nll > 1.0) / len(swr)
    assert high_surp_frac > 0.70


def _make_synthetic_mlx_subspace_problem(
    *,
    d_in: int = 64,
    n_classes: int = 6,
    anchor_rank: int = 8,
    seed: int = 20261221,
) -> dict[str, Any]:
    """Build a real MLX projection task with an 8-dim dominant anchor manifold + orthogonal new task.

    With 8 equal-variance orthonormal anchor directions (+ tiny noise tail), `energy_threshold=0.92`
    strictly selects all 8 dominant modes (`7/8 = 0.875 < 0.92`, `8/8 >= 0.998`), testing exact
    algebraic null-space protection on realistic Transformer covariance geometry.
    """
    rng = np.random.default_rng(seed)

    q_full, _ = np.linalg.qr(rng.normal(size=(d_in, d_in)))
    u_anc = q_full[:, :anchor_rank]
    u_tail = q_full[:, anchor_rank : anchor_rank + 4]
    u_new = q_full[:, anchor_rank + 4 : anchor_rank + 20]

    # Exact orthonormalized anchor samples spanning u_anc (8 modes) + tiny tail
    z_anc_raw = rng.normal(size=(240, anchor_rank))
    z_anc_q, _ = np.linalg.qr(z_anc_raw, mode="reduced")
    x_anchor = (
        (z_anc_q * math.sqrt(240.0) * 1.5) @ u_anc.T
        + rng.normal(scale=0.02, size=(240, 4)) @ u_tail.T
    ).astype(np.float32)

    # New-task activations combine strong anchor component + orthogonal novel task features
    x_train = (
        rng.normal(scale=1.5, size=(96, anchor_rank)) @ u_anc.T
        + rng.normal(scale=1.2, size=(96, 16)) @ u_new.T
    ).astype(np.float32)

    w_oracle = rng.normal(scale=1.0, size=(16, n_classes))
    y_train = np.argmax((x_train @ u_new) @ w_oracle, axis=-1).astype(np.int32)

    # Base projection weights (representing frozen base model head / linear projection)
    w_proj = (rng.normal(0.0, 0.5 / math.sqrt(d_in), size=(n_classes, d_in))).astype(np.float32)

    return {
        "base_weights": {"proj": w_proj},
        "anchor_activations": {"proj": x_anchor},
        "x_train": x_train,
        "y_train": y_train,
        "x_anchor": x_anchor,
    }


def test_b11_grouped_svd_null_space_and_mlx_forgetting_25x_sla() -> None:
    # 1. Verify grouped shared-input covariance basis (`__attn_in`, `__mlp_in`) & float64 orthonormality
    rng = np.random.default_rng(7)
    x_attn = rng.normal(size=(200, 32))
    x_mlp = rng.normal(size=(200, 32))
    # Make low-rank dominant anchor covariance so energy_threshold=0.92 chooses rank < max_rank_ratio
    u_dom, _ = np.linalg.qr(rng.normal(size=(32, 32)))
    scales = np.array([5.0] * 10 + [0.1] * 22)
    x_attn = (x_attn * scales) @ u_dom.T
    x_mlp = (x_mlp * scales) @ u_dom.T

    bases_by_mod, group_bases, summary = compute_grouped_anchor_bases(
        {
            "layers.0.self_attn.q_proj": x_attn,
            "layers.0.self_attn.k_proj": x_attn,
            "layers.0.self_attn.v_proj": x_attn,
            "layers.0.mlp.gate_proj": x_mlp,
            "layers.0.mlp.up_proj": x_mlp,
        },
        energy_threshold=0.92,
        max_rank_ratio=0.55,
    )
    assert summary["num_modules"] == 5
    assert summary["num_unique_groups"] == 2  # q/k/v -> __attn_in, gate/up -> __mlp_in
    assert bases_by_mod["layers.0.self_attn.q_proj"] is bases_by_mod["layers.0.self_attn.k_proj"]
    assert bases_by_mod["layers.0.mlp.gate_proj"] is bases_by_mod["layers.0.mlp.up_proj"]
    for gkey, u_g in group_bases.items():
        assert u_g.dtype == np.float64
        assert u_g.shape[1] <= math.floor(32 * 0.55)
        ortho_err = float(np.linalg.norm(u_g.T @ u_g - np.eye(u_g.shape[1])))
        assert ortho_err < 1e-12, f"Basis {gkey} not orthonormal: {ortho_err}"
        a_rand = rng.normal(size=(8, 32))
        a_proj = project_null_space(a_rand, u_g)
        assert measure_anchor_leak({"m": a_proj}, {"m": u_g}) <= 1e-12

    # 2. Real MLX LoRA consolidation: B11 P_null vs Unconstrained Naive LoRA SFT (>= 25x lower anchor KL!)
    prob = _make_synthetic_mlx_subspace_problem()
    bases_mlp, _, _ = compute_grouped_anchor_bases(
        prob["anchor_activations"],
        energy_threshold=0.92,
        max_rank_ratio=0.55,
    )

    b11_out = run_mlx_lora_consolidation(
        base_weights=prob["base_weights"],
        x_train=prob["x_train"],
        y_train=prob["y_train"],
        x_anchor=prob["x_anchor"],
        bases_by_module=bases_mlp,
        lora_r=8,
        lora_alpha=16.0,
        steps=60,
        lr=8e-3,
        anchor_replay_weight=0.0,
        use_null_space=True,
        seed=20261221,
    )
    naive_out = run_mlx_lora_consolidation(
        base_weights=prob["base_weights"],
        x_train=prob["x_train"],
        y_train=prob["y_train"],
        x_anchor=prob["x_anchor"],
        bases_by_module=bases_mlp,
        lora_r=8,
        lora_alpha=16.0,
        steps=60,
        lr=8e-3,
        anchor_replay_weight=0.0,
        use_null_space=False,
        seed=20261221,
    )

    improvement_ratio = naive_out["anchor_kl"] / max(1e-12, b11_out["anchor_kl"])

    # Hard Section 6 SLA assertions!
    assert b11_out["final_loss"] < b11_out["initial_loss"] * 0.5
    assert b11_out["train_accuracy"] >= 0.85
    assert b11_out["anchor_leak"] <= 1e-6, f"anchor_leak={b11_out['anchor_leak']:.3e} > 1e-6"
    assert b11_out["anchor_kl"] <= 0.005, f"anchor_kl={b11_out['anchor_kl']:.6f} > 0.005"
    assert improvement_ratio >= 25.0, (
        f"Expected >= 25x lower anchor KL vs naive SFT, got {improvement_ratio:.2f}x "
        f"(b11={b11_out['anchor_kl']:.6f}, naive={naive_out['anchor_kl']:.6f})"
    )


def test_b11_end_to_end_sleep_cycle_3slot_ring_and_fault_injection_rollback(tmp_path: Path) -> None:
    sleep_dir = tmp_path / "sleep"
    prob = _make_synthetic_mlx_subspace_problem(seed=99)

    good_telemetry = HostTelemetry(
        on_ac_power=True,
        hid_idle_seconds=2400.0,
        thermal_state="Nominal",
        gpu_utilization_pct=1.0,
        metal_headroom_gib=32.0,
        new_verified_episodes=10,
    )
    consolidator = LocalSleepConsolidator(
        sleep_dir,
        config=SleepConsolidationConfig(steps=60, lr=8e-3, lora_r=8, lora_alpha=16.0),
        preconditions=SleepPreconditions(telemetry_probe=lambda: good_telemetry),
        max_rollback_slots=3,
    )

    # Run 4 consecutive valid sleep consolidation cycles -> ring MUST prune cleanly to 3 slots!
    promoted_paths: list[Path] = []
    for cycle in range(1, 5):
        for j in range(10):
            consolidator.buffer.record_episode(
                episode_id=f"c{cycle}-ep-{j:02d}",
                prompt=f"Cycle {cycle} task {j}",
                failed_draft="wrong",
                verified_solution="verified",
                verifier_kind="pytest",
                surprise_nll=1.5 + 0.1 * j,
                domain=f"dom-{j % 3}",
            )
        rep = consolidator.run_consolidation_cycle(
            base_weights=prob["base_weights"],
            anchor_activations=prob["anchor_activations"],
            x_train=prob["x_train"],
            y_train=prob["y_train"],
            x_anchor=prob["x_anchor"],
            candidate_mdl_rules=[
                ("Check bounds before indexing.", 5, 0.30),
                ("Very long over-specific rule with redundant clauses.", 25, 0.25),
            ],
            smoke_evaluator=lambda _tensors: 0,
            check_preconditions=True,
            telemetry=good_telemetry,
        )
        assert rep.promoted is True
        assert rep.anchor_leak <= 1e-6
        assert rep.anchor_kl <= 0.005
        assert rep.smoke_regressions == 0
        assert rep.best_mdl_rule is not None
        assert rep.active_checkpoint is not None
        promoted_paths.append(Path(rep.active_checkpoint))

    # Verify 3-slot ring pruned sleep_0001 and kept sleep_0002, sleep_0003, sleep_0004
    ckpts = consolidator.ring.list_checkpoints()
    assert [p.name for p in ckpts] == [
        "sleep_0002.safetensors",
        "sleep_0003.safetensors",
        "sleep_0004.safetensors",
    ]
    assert consolidator.ring.active_link.is_symlink()
    assert consolidator.ring.active_checkpoint() == ckpts[-1].resolve()
    assert consolidator.anchor_bases_path.is_file()

    # Fault Injection 1: Smoke regression -> MUST reject & keep sleep_0004 active!
    for j in range(8):
        consolidator.buffer.record_episode(
            episode_id=f"bad-smoke-{j}",
            prompt=f"Poisoned task {j}",
            failed_draft="bad",
            verified_solution="bad",
            verifier_kind="pytest",
            surprise_nll=2.0,
        )
    rep_fail = consolidator.run_consolidation_cycle(
        base_weights=prob["base_weights"],
        anchor_activations=prob["anchor_activations"],
        x_train=prob["x_train"],
        y_train=prob["y_train"],
        x_anchor=prob["x_anchor"],
        smoke_evaluator=lambda _tensors: 2,  # Injected smoke regression fault!
        check_preconditions=True,
        telemetry=good_telemetry,
    )
    assert rep_fail.promoted is False
    assert rep_fail.active_checkpoint is None
    assert rep_fail.gate_result.passed is False
    assert consolidator.ring.active_checkpoint() == ckpts[-1].resolve()
    # Failing episodes marked non-consolidatable (excluded from future unconsolidated pulls)
    assert consolidator.buffer.count_new_verified_episodes() == 0

    # Fault Injection 2 & 3: Direct gate failures on anchor_leak > 1e-6 and anchor_kl > 0.005
    ring = RollbackRingStore(sleep_dir, max_slots=3, gate_config=VerificationGateConfig())
    dummy_delta = {"fc1.lora_A": np.zeros((4, 8), dtype=np.float32)}

    gate_leak_fail = evaluate_verification_gate(anchor_leak=5e-5, anchor_kl=0.0001, smoke_regressions=0)
    ok_leak, path_leak = ring.commit_delta(dummy_delta, gate_result=gate_leak_fail)
    assert ok_leak is False and path_leak is None

    gate_kl_fail = evaluate_verification_gate(anchor_leak=1e-9, anchor_kl=0.025, smoke_regressions=0)
    ok_kl, path_kl = ring.commit_delta(dummy_delta, gate_result=gate_kl_fail)
    assert ok_kl is False and path_kl is None
    assert ring.active_checkpoint() == ckpts[-1].resolve()

    # Explicit atomic rollback restores sleep_0003.safetensors cleanly!
    rolled_back = ring.rollback()
    assert rolled_back is not None
    assert rolled_back.name == "sleep_0003.safetensors"
    assert ring.active_checkpoint() == rolled_back.resolve()
    loaded = ring.load_active_delta()
    assert loaded is not None and "proj.lora_A" in loaded and "proj.lora_B" in loaded

    consolidator.close()
