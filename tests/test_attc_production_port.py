"""Deterministic CPU/mock unit & contract tests for Pillar A Tier-1 ATTC Production Port.

Covers:
1. `sg_infer.harness.attc_cascade`:
   - Zero-sudo Apple Silicon power/thermal/unified-memory sensor (macOS parsing + non-macOS fallback)
   - Co-resident 48 GB (`37.44 GiB`) & 64 GB (`49.92 GiB`) Metal fit validation
   - `<1 ms` zero-leakage `IntrinsicVerifier` (Python AST, balanced JSON, `</think>`, repetition loops)
   - O(n) prefix-sum `compute_deepconf` & stabilized voting weights
   - `<1 MB` pure-NumPy `PrefillDifficultyProbe`
   - `CoResidentCascadeEngine` selective escalation, token-bucket rate cap, battery/thermal/headroom
     governor, flagship-only (`>= 20B`) `SelectivePairwiseVerifier` capacity gate, and `CascadeMetrics`
2. `sg_infer.engine.speculative.nax_search_scheduler`:
   - `NAXJointSearchScheduler` (`M <= 16` dense vs `M = 64` Gemma-4 MoE SwitchGLU phase transition,
     `M = 32` cliff avoidance, and power/thermal/headroom clamping)
   - `KVPrecisionGuard` (`Q4 KV -> Q8 KV / FP16` safety rule at `B > 1` on reasoning/long-context,
     preserving `Q8 KV` and emitting explicit warning telemetry)
   - `SharedQuantizedKVStub` for Gemma-4 trailing KV-shared layers (`previous_kvs`)
   - 512-token `chunked_shared_prefix_prefill` exact parity with unchunked causal attention prefill
   - Live KV cache batch slicing (`slice_batched_cache`, `ConfidencePrunedBatchRunner` with
     always-keep-greedy-slot-0 safety guarantee and EOS dropping)
   - Monte Carlo Bayesian `DirichletStoppingMonitor` early consensus stop & tie continuation
"""

from __future__ import annotations

import math
import subprocess
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sg_infer.engine.speculative.nax_search_scheduler import (
    KV_COMPRESSION_RATIO_Q8,
    ConfidencePrunedBatchRunner,
    DirichletStoppingMonitor,
    KVPrecisionGuard,
    NAXJointSearchScheduler,
    PrunedBatchConfig,
    SharedQuantizedKVStub,
    attach_shared_quantized_kv_stubs,
    broadcast_prompt_cache,
    chunked_shared_prefix_prefill,
    select_kv_precision_for_search,
    slice_batched_cache,
)
from sg_infer.harness.attc_cascade import (
    METAL_WS_48GB_GIB,
    METAL_WS_64GB_GIB,
    ATTCSystemPowerState,
    CascadeGeneration,
    CoResidentCascadeConfig,
    CoResidentCascadeEngine,
    CoResidentFitError,
    IntrinsicVerifier,
    PrefillDifficultyProbe,
    SelectivePairwiseVerifier,
    VerifierCapacityError,
    compute_deepconf,
    compute_stabilized_voting_weights,
    read_apple_silicon_power_state,
    validate_coresident_fit,
    verify_response_intrinsic,
)

# ===========================================================================
# Test Helpers & Deterministic CPU/NumPy Mocks
# ===========================================================================


class _ScriptedRunner:
    """Deterministic duck-typed `CascadeModelRunner` recording every call."""

    def __init__(self, handler: Any) -> None:
        self.handler = handler
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 42,
    ) -> CascadeGeneration:
        call_idx = len(self.calls)
        self.calls.append(
            {
                "prompt": prompt,
                "max_new_tokens": max_new_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "seed": seed,
            }
        )
        if callable(self.handler):
            return self.handler(prompt, call_idx, temperature, seed)
        return self.handler


class _MockNumpyKVCache:
    """Minimal NumPy KV cache supporting causal prefill, broadcast, and physical batch slicing."""

    def __init__(self, *, bits: int | None = None, group_size: int = 64) -> None:
        self.keys: np.ndarray | None = None  # (B, H, T, D)
        self.values: np.ndarray | None = None  # (B, H, T, D)
        self.offset: int = 0
        if bits is not None:
            self.bits = bits
            self.group_size = group_size

    def update_and_fetch(self, k: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.keys is None or self.values is None:
            self.keys = k.copy()
            self.values = v.copy()
        else:
            self.keys = np.concatenate([self.keys, k], axis=2)
            self.values = np.concatenate([self.values, v], axis=2)
        self.offset = int(self.keys.shape[2])
        return self.keys, self.values

    def size(self) -> int:
        return self.offset

    def make_mask(self, n: int) -> str:
        return f"causal:{self.offset}:{n}"


class _CausalAttentionMockModel:
    """Pure-NumPy single-layer causal scaled dot-product attention model for exact prefill parity."""

    def __init__(self, vocab_size: int = 64, d_model: int = 16, n_heads: int = 2, seed: int = 7) -> None:
        rng = np.random.default_rng(seed)
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.embed = rng.standard_normal((vocab_size, d_model)).astype(np.float64) * 0.25
        self.wq = rng.standard_normal((d_model, d_model)).astype(np.float64) * 0.2
        self.wk = rng.standard_normal((d_model, d_model)).astype(np.float64) * 0.2
        self.wv = rng.standard_normal((d_model, d_model)).astype(np.float64) * 0.2
        self.wo = rng.standard_normal((d_model, d_model)).astype(np.float64) * 0.2
        self.lm_head = rng.standard_normal((d_model, vocab_size)).astype(np.float64) * 0.2

    def __call__(self, token_ids: np.ndarray, cache: list[_MockNumpyKVCache]) -> np.ndarray:
        arr = np.asarray(token_ids, dtype=np.int32)
        B, T = arr.shape
        x = self.embed[arr]  # (B, T, D)
        prev_len = cache[0].offset

        q = (x @ self.wq).reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = (x @ self.wk).reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = (x @ self.wv).reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)

        all_k, all_v = cache[0].update_and_fetch(k, v)  # (B, H, prev_len + T, Dh)
        total_len = all_k.shape[2]

        scores = (q @ all_k.transpose(0, 1, 3, 2)) / math.sqrt(self.head_dim)
        # Strict causal mask: query at absolute position (prev_len + i) attends only to <= prev_len + i
        q_pos = np.arange(prev_len, prev_len + T)[:, None]
        k_pos = np.arange(total_len)[None, :]
        mask = k_pos > q_pos
        scores = np.where(mask[None, None, :, :], -1e30, scores)

        scores -= np.max(scores, axis=-1, keepdims=True)
        weights = np.exp(scores)
        weights /= np.sum(weights, axis=-1, keepdims=True)

        ctx = (weights @ all_v).transpose(0, 2, 1, 3).reshape(B, T, self.d_model)
        h = x + ctx @ self.wo
        return h @ self.lm_head  # (B, T, V)


class _BranchConfidenceMockModel:
    """Deterministic NumPy decode model controlling per-branch confidence and optional EOS emission."""

    def __init__(
        self,
        *,
        vocab_size: int = 16,
        branch_peak_logits: dict[int, float] | None = None,
        eos_on_branch_step: dict[tuple[int, int], int] | None = None,
    ) -> None:
        self.vocab_size = vocab_size
        self.branch_peak_logits = branch_peak_logits or {}
        self.eos_on_branch_step = eos_on_branch_step or {}
        self.step_batch_sizes: list[int] = []
        self._decode_step = 0

    def __call__(self, token_ids: np.ndarray, cache: list[_MockNumpyKVCache]) -> np.ndarray:
        arr = np.asarray(token_ids, dtype=np.int32)
        B, T = arr.shape
        # Encode original branch identity inside the KV cache keys on first decode step if B > 1
        if cache[0].keys is None:
            # B=1 prompt prefill: store zeros in keys/values with shape (1, 1, T, 2)
            k = np.zeros((B, 1, T, 2), dtype=np.float32)
            v = np.zeros((B, 1, T, 2), dtype=np.float32)
            cache[0].update_and_fetch(k, v)
            # First prefill logits: slightly flat so diverse branches pick distinct tokens at step 0
            logits = np.zeros((B, T, self.vocab_size), dtype=np.float64)
            logits[:, :, 1] = 1.5
            logits[:, :, 2] = 1.2
            logits[:, :, 3] = 1.1
            return logits

        # Tag each broadcasted slot with its original branch ID on the first decode call
        if self._decode_step == 0:
            for slot in range(B):
                cache[0].keys[slot, 0, 0, 0] = float(slot)
        self._decode_step += 1
        self.step_batch_sizes.append(B)

        # Append one token step to KV cache (matching real decode cache growth)
        k_new = np.zeros((B, 1, T, 2), dtype=np.float32)
        v_new = np.zeros((B, 1, T, 2), dtype=np.float32)
        cache[0].update_and_fetch(k_new, v_new)

        logits = np.zeros((B, T, self.vocab_size), dtype=np.float64)
        for local_i in range(B):
            orig_id = int(round(float(cache[0].keys[local_i, 0, 0, 0])))
            eos_tok = self.eos_on_branch_step.get((orig_id, self._decode_step))
            if eos_tok is not None:
                logits[local_i, :, eos_tok] = 25.0
            else:
                peak = self.branch_peak_logits.get(orig_id, 5.0)
                target_tok = (orig_id % (self.vocab_size - 2)) + 1
                logits[local_i, :, target_tok] = peak
        return logits


# ===========================================================================
# 1. Power State Sensor & Co-Resident 48 GB / 64 GB Fit Validation
# ===========================================================================


def test_power_state_non_darwin_degrades_to_nominal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("platform.system", lambda: "Linux")

    ps48 = read_apple_silicon_power_state(profile_id="m5_pro_48gb", current_metal_gib=10.0)
    assert ps48.thermal_state == "nominal"
    assert ps48.battery_pct == 100.0
    assert ps48.on_ac is True
    assert ps48.source == "non_darwin"
    assert ps48.metal_ws_gib == pytest.approx(METAL_WS_48GB_GIB)
    assert ps48.headroom_gib <= METAL_WS_48GB_GIB - 10.0 + 1e-3

    ps64 = read_apple_silicon_power_state(profile_id="m5_pro_64gb", current_metal_gib=10.0)
    assert ps64.metal_ws_gib == pytest.approx(METAL_WS_64GB_GIB)
    assert ps64.total_ram_gb == pytest.approx(64.0)


def test_power_state_macos_ioreg_and_pmset_therm_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("platform.system", lambda: "Darwin")

    def _fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[0] == "ioreg":
            stdout = (
                '  "CurrentCapacity" = 15\n'
                '  "MaxCapacity" = 100\n'
                '  "ExternalConnected" = No\n'
                '  "IsCharging" = No\n'
            )
            return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")
        if cmd[:3] == ["pmset", "-g", "therm"]:
            stdout = "CPU_Speed_Limit = 65\nThermal_Level = 2\n"
            return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")

    monkeypatch.setattr("subprocess.run", _fake_run)
    ps = read_apple_silicon_power_state(profile_id="m5_pro_48gb", current_metal_gib=17.91)
    assert ps.battery_pct == pytest.approx(15.0)
    assert ps.on_ac is False
    assert ps.is_charging is False
    assert ps.thermal_state == "serious"
    assert ps.is_low_battery(20.0) is True
    assert ps.is_thermally_throttled() is True
    assert "ioreg" in ps.source and "pmset_therm" in ps.source


def test_coresident_fit_canonical_pairs_48gb_and_64gb() -> None:
    fit_4b = validate_coresident_fit("qwen3-4b", "gemma4-26b")
    assert fit_4b.uses_empirical_peak is True
    assert fit_4b.estimated_peak_gib == pytest.approx(17.91)
    assert fit_4b.fits_48gb is True
    assert fit_4b.headroom_48gb_gib == pytest.approx(METAL_WS_48GB_GIB - 17.91, abs=1e-3)
    assert fit_4b.os_safe_48gb is True
    assert fit_4b.fits_64gb is True

    fit_2b = validate_coresident_fit("qwen3.5-2b", "gemma4-26b")
    assert fit_2b.uses_empirical_peak is True
    assert fit_2b.estimated_peak_gib == pytest.approx(15.89)
    assert fit_2b.fits_48gb is True
    assert fit_2b.headroom_48gb_gib == pytest.approx(METAL_WS_48GB_GIB - 15.89, abs=1e-3)
    assert fit_2b.os_safe_48gb is True


def test_coresident_fit_rejects_oversized_pair_on_48gb_allows_64gb() -> None:
    fit = validate_coresident_fit(
        "custom-fast",
        "custom-strong",
        fast_weights_gib=18.0,
        strong_weights_gib=20.0,
        kv_and_runtime_overhead_gib=2.33,
    )
    assert fit.estimated_peak_gib == pytest.approx(40.33)
    assert fit.fits_48gb is False
    assert fit.fits_64gb is True

    dummy = _ScriptedRunner(CascadeGeneration(text="ok"))
    with pytest.raises(CoResidentFitError):
        CoResidentCascadeEngine(
            dummy,
            dummy,
            CoResidentCascadeConfig(
                fast_model="custom-fast",
                strong_model="custom-strong",
                fast_weights_gib=18.0,
                strong_weights_gib=20.0,
                target_profile="m5_pro_48gb",
                strict_memory_fit=True,
            ),
        )

    engine_64 = CoResidentCascadeEngine(
        dummy,
        dummy,
        CoResidentCascadeConfig(
            fast_model="custom-fast",
            strong_model="custom-strong",
            fast_weights_gib=18.0,
            strong_weights_gib=20.0,
            target_profile="m5_pro_64gb",
            strict_memory_fit=True,
        ),
    )
    assert engine_64.fit_report.fits_64gb is True


# ===========================================================================
# 2. IntrinsicVerifier (<1 ms Zero-Leakage Syntactic / Format Verifier)
# ===========================================================================


def test_intrinsic_verifier_python_ast_valid_and_invalid() -> None:
    good_code = "Here is the fix:\n```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```"
    ok, reasons = verify_response_intrinsic(good_code, task_hint="python")
    assert ok is True
    assert reasons == []

    bad_code = "```python\ndef broken(a, b:\n    return a + b\n```"
    ok_bad, reasons_bad = verify_response_intrinsic(bad_code, task_hint="coding")
    assert ok_bad is False
    assert any(r.startswith("python_syntax_error:") for r in reasons_bad)

    prose_only = "Just add the two numbers together without code."
    ok_prose, reasons_prose = verify_response_intrinsic(prose_only, task_hint="python")
    assert ok_prose is False
    assert "missing_or_invalid_python_block" in reasons_prose


def test_intrinsic_verifier_balanced_json() -> None:
    good_json = 'Result:\n```json\n{"status": "ok", "items": [1, 2, 3]}\n```'
    ok, reasons = verify_response_intrinsic(good_json, task_hint="json")
    assert ok is True
    assert reasons == []

    bad_json = '```json\n{"status": "ok", "items": [1, 2\n```'
    ok_bad, reasons_bad = verify_response_intrinsic(bad_json, task_hint="json")
    assert ok_bad is False
    assert "invalid_json_output" in reasons_bad

    raw_truncated = '{"answer": 42, "nested": {"x": 1'
    ok_trunc, reasons_trunc = verify_response_intrinsic(raw_truncated, task_hint="structured_json")
    assert ok_trunc is False
    assert "invalid_json_output" in reasons_trunc


def test_intrinsic_verifier_think_tags_and_empty_visible() -> None:
    good = "<think>Step 1: 6 * 7 = 42.</think>\nFinal Answer: \\boxed{42}"
    assert verify_response_intrinsic(good, task_hint="math") == (True, [])

    unclosed = "<think>Step 1: computing 6 * 7 forever without closing"
    ok_unclosed, reasons_unclosed = verify_response_intrinsic(unclosed)
    assert ok_unclosed is False
    assert "unclosed_think_trace" in reasons_unclosed

    empty_after_think = "<think>Thought everything through.</think>   \n\t "
    ok_empty_vis, reasons_empty_vis = verify_response_intrinsic(empty_after_think)
    assert ok_empty_vis is False
    assert "empty_visible_answer" in reasons_empty_vis

    ok_empty, reasons_empty = verify_response_intrinsic("   ")
    assert ok_empty is False
    assert reasons_empty == ["empty_output"]


def test_intrinsic_verifier_tail_repetition_and_sub_millisecond_latency() -> None:
    looping = "We start solving carefully. " + ("Wait let me check again " * 25)
    ok_loop, reasons_loop = verify_response_intrinsic(looping)
    assert ok_loop is False
    assert "degenerate_repetition" in reasons_loop

    verifier = IntrinsicVerifier()
    sample = (
        "<think>Checking edge cases carefully.</think>\n"
        '```python\ndef fib(n: int) -> int:\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n```'
    )
    t0 = time.perf_counter()
    for _ in range(50):
        res = verifier.verify(sample, task_hint="python")
        assert res.passed is True
    avg_ms = ((time.perf_counter() - t0) * 1000.0) / 50.0
    assert avg_ms < 1.0


# ===========================================================================
# 3. DeepConf O(n) Rolling-Window Confidence & Stabilized Voting Weights
# ===========================================================================


def test_deepconf_exact_rolling_window_matches_bruteforce() -> None:
    rng = np.random.default_rng(123)
    lps = (-rng.uniform(0.05, 0.20, size=100)).tolist()
    # Inject a localized uncertainty trough at indices [40:72]
    for i in range(40, 72):
        lps[i] = -1.25
    ents = [abs(x) * 1.1 for x in lps]

    window = 32
    stats = compute_deepconf(lps, ents, window_size=window, tail_size=16)

    # Brute-force reference
    expected_lgc = min(sum(lps[i : i + window]) / window for i in range(len(lps) - window + 1))
    expected_tail = sum(lps[-16:]) / 16.0
    expected_mean = sum(lps) / len(lps)
    expected_ent = sum(ents) / len(ents)

    assert stats.lowest_group_confidence == pytest.approx(expected_lgc, abs=1e-6)
    assert stats.lowest_group_confidence == pytest.approx(-1.25, abs=1e-6)
    assert stats.lowest_group_confidence < stats.mean_logprob
    assert stats.tail_confidence == pytest.approx(expected_tail, abs=1e-6)
    assert stats.mean_logprob == pytest.approx(expected_mean, abs=1e-6)
    assert stats.mean_entropy == pytest.approx(expected_ent, abs=1e-6)
    assert stats.n_tokens == 100

    empty = compute_deepconf([])
    assert empty.n_tokens == 0
    assert empty.confidence_weight == 0.0


def test_deepconf_stabilized_voting_weights_no_underflow() -> None:
    weights = compute_stabilized_voting_weights([-50.0, -51.0, -53.0], beta=1.0)
    assert len(weights) == 3
    assert sum(weights) == pytest.approx(1.0, abs=1e-6)
    assert weights[0] > weights[1] > weights[2] > 0.0
    assert all(math.isfinite(w) for w in weights)


# ===========================================================================
# 4. Pure-NumPy <1 MB PrefillDifficultyProbe
# ===========================================================================


def test_prefill_difficulty_probe_fit_predict_size_and_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    easy_prompts = [f"Say hello to user {i}" for i in range(12)]
    hard_prompts = [
        f"Prove equation \\frac{{x^2}}{{{i + 2}}} = \\sum k and debug ```python\ndef f(x): pass\n``` strictly JSON"
        for i in range(12)
    ]
    prompts = easy_prompts + hard_prompts
    y = [1.0] * 12 + [0.0] * 12
    hiddens = np.vstack(
        [
            rng.normal(loc=1.0, scale=0.3, size=(12, 512)),
            rng.normal(loc=-1.0, scale=0.3, size=(12, 512)),
        ]
    ).astype(np.float32)

    probe = PrefillDifficultyProbe(hidden_proj_dim=32, seed=42)
    summary = probe.fit(prompts, y, prefill_hiddens=hiddens)
    assert summary["train_acc"] >= 0.95
    assert probe.size_bytes() < 1024 * 1024  # strictly < 1 MB

    p_easy = probe.predict_p_easy("Say hello to Alice", prefill_hidden=np.ones(512, dtype=np.float32))
    p_hard = probe.predict_p_easy(
        "Solve \\sum x^2 = 10 and strictly output valid JSON",
        prefill_hidden=-np.ones(512, dtype=np.float32),
    )
    assert p_easy > 0.8
    assert p_hard < 0.2

    saved = probe.save(tmp_path / "difficulty_probe.npz")
    loaded = PrefillDifficultyProbe.load(saved)
    assert loaded.predict_p_easy("Say hello to Alice", prefill_hidden=np.ones(512, dtype=np.float32)) == pytest.approx(
        p_easy, abs=1e-6
    )

    # Wire the fitted <1 MB probe into CoResidentCascadeEngine: even a high-confidence fast pass
    # escalates when the prefill probe predicts hard (p_easy < probe_hard_threshold).
    nominal = ATTCSystemPowerState(thermal_state="nominal", battery_pct=100.0, on_ac=True, headroom_gib=24.0)
    fast_runner = _ScriptedRunner(
        CascadeGeneration(
            text="Final Answer: 7",
            token_logprobs=[-0.05] * 32,
            token_entropies=[0.10] * 32,
            generated_tokens=32,
            prefill_hidden=-np.ones(512, dtype=np.float32),
        )
    )
    strong_runner = _ScriptedRunner(CascadeGeneration(text="Final Answer: 42", generated_tokens=48))
    engine = CoResidentCascadeEngine(
        fast_runner,
        strong_runner,
        CoResidentCascadeConfig(target_escalation_rate=1.0, probe_hard_threshold=0.35),
        power_state_fn=lambda: nominal,
        difficulty_probe=loaded,
    )
    turn = engine.run_turn("Solve \\sum x^2 = 10 and strictly output valid JSON")
    assert turn.escalated is True
    assert turn.probe_p_easy is not None and turn.probe_p_easy < 0.35
    assert any(r.startswith("probe_predicted_hard:") for r in turn.reasons)
    assert turn.text == "Final Answer: 42"


# ===========================================================================
# 5. CoResidentCascadeEngine (Selective Escalation, Rate Cap, Governor, Pairwise)
# ===========================================================================


def test_cascade_fast_short_circuit_and_selective_escalation_triggers() -> None:
    nominal = ATTCSystemPowerState(thermal_state="nominal", battery_pct=100.0, on_ac=True, headroom_gib=22.0)

    def _fast(prompt: str, _idx: int, _temp: float, _seed: int) -> CascadeGeneration:
        if prompt == "easy":
            return CascadeGeneration(
                text="Final Answer: 42",
                token_logprobs=[-0.05] * 40,
                token_entropies=[0.12] * 40,
                generated_tokens=40,
                decode_tok_s=120.0,
                wall_time_s=0.33,
            )
        if prompt == "bad_python":
            return CascadeGeneration(
                text="```python\ndef oops(x:\n    return x\n```",
                token_logprobs=[-0.05] * 40,
                token_entropies=[0.10] * 40,
                generated_tokens=40,
                decode_tok_s=110.0,
                wall_time_s=0.36,
            )
        return CascadeGeneration(
            text="Uncertain draft answer",
            token_logprobs=[-0.95] * 40,
            token_entropies=[1.35] * 40,
            generated_tokens=40,
            decode_tok_s=105.0,
            wall_time_s=0.38,
        )

    strong = _ScriptedRunner(
        CascadeGeneration(
            text="```python\ndef fixed(x):\n    return x\n```",
            token_logprobs=[-0.04] * 60,
            token_entropies=[0.08] * 60,
            generated_tokens=60,
            decode_tok_s=58.0,
            wall_time_s=1.03,
        )
    )
    fast = _ScriptedRunner(_fast)

    engine = CoResidentCascadeEngine(
        fast,
        strong,
        CoResidentCascadeConfig(target_escalation_rate=0.75, token_bucket_capacity=2.0),
        power_state_fn=lambda: nominal,
    )

    r_easy = engine.run_turn("easy")
    assert r_easy.escalated is False
    assert r_easy.intrinsic_short_circuited is True
    assert r_easy.model_used == "qwen3-4b"
    assert len(strong.calls) == 0

    r_bad_py = engine.run_turn("bad_python", task_hint="python")
    assert r_bad_py.escalated is True
    assert r_bad_py.model_used == "gemma4-26b"
    assert any(r.startswith("verifier:python_syntax_error:") for r in r_bad_py.reasons)

    r_low_conf = engine.run_turn("uncertain")
    assert r_low_conf.escalated is True
    assert any(r.startswith("low_deepconf:") for r in r_low_conf.reasons)
    assert any(r.startswith("high_entropy:") for r in r_low_conf.reasons)

    snap = engine.metrics.snapshot()
    assert snap["total_turns"] == 3
    assert snap["escalated_turns"] == 2
    assert snap["intrinsic_short_circuit_turns"] == 1
    assert snap["fast_tokens"] == 120
    assert snap["strong_tokens"] == 120


def test_cascade_token_bucket_rate_cap_enforced() -> None:
    nominal = ATTCSystemPowerState(thermal_state="nominal", battery_pct=100.0, on_ac=True, headroom_gib=24.0)
    fast = _ScriptedRunner(
        CascadeGeneration(
            text="Uncertain guess",
            token_logprobs=[-1.1] * 32,
            token_entropies=[1.5] * 32,
            generated_tokens=32,
        )
    )
    strong = _ScriptedRunner(CascadeGeneration(text="Strong answer", generated_tokens=48))
    engine = CoResidentCascadeEngine(
        fast,
        strong,
        CoResidentCascadeConfig(
            target_escalation_rate=0.25,
            enforce_rate_cap=True,
            token_bucket_capacity=1.0,
        ),
        power_state_fn=lambda: nominal,
    )

    for i in range(20):
        engine.run_turn(f"hard_prompt_{i}")

    assert engine.metrics.escalated_turns == 5
    assert engine.metrics.rate_capped_turns == 15
    assert engine.metrics.escalation_rate == pytest.approx(0.25)
    assert len(strong.calls) == 5


def test_cascade_governor_clamps_escalation_off_on_battery_thermal_headroom() -> None:
    fast = _ScriptedRunner(
        CascadeGeneration(
            text="Uncertain guess",
            token_logprobs=[-1.2] * 32,
            token_entropies=[1.4] * 32,
            generated_tokens=32,
        )
    )
    strong = _ScriptedRunner(CascadeGeneration(text="Strong answer", generated_tokens=64))
    engine = CoResidentCascadeEngine(
        fast,
        strong,
        CoResidentCascadeConfig(target_escalation_rate=1.0),
    )

    # 1. Off-AC low battery (<20%) -> clamped off & B=1
    r_batt = engine.run_turn(
        "hard",
        desired_batch_size=4,
        power_state=ATTCSystemPowerState(thermal_state="nominal", battery_pct=15.0, on_ac=False, headroom_gib=20.0),
    )
    assert r_batt.escalated is False
    assert r_batt.throttled is True
    assert r_batt.effective_batch_size == 1

    # 2. Thermal serious -> clamped off & B=1
    r_therm = engine.run_turn(
        "hard",
        desired_batch_size=4,
        power_state=ATTCSystemPowerState(thermal_state="serious", battery_pct=90.0, on_ac=True, headroom_gib=20.0),
    )
    assert r_therm.escalated is False
    assert r_therm.throttled is True
    assert r_therm.effective_batch_size == 1

    # 3. Low unified-memory headroom (<8 GiB) -> clamped off & B=1
    r_ram = engine.run_turn(
        "hard",
        desired_batch_size=4,
        power_state=ATTCSystemPowerState(thermal_state="nominal", battery_pct=90.0, on_ac=True, headroom_gib=5.5),
    )
    assert r_ram.escalated is False
    assert r_ram.throttled is True
    assert r_ram.effective_batch_size == 1

    assert len(strong.calls) == 0
    assert engine.metrics.battery_throttled_turns == 1
    assert engine.metrics.thermal_throttled_turns == 1
    assert engine.metrics.headroom_throttled_turns == 1

    # 4. On-AC at 15% battery is NOT low-battery throttled -> escalation permitted
    r_ac = engine.run_turn(
        "hard",
        desired_batch_size=4,
        power_state=ATTCSystemPowerState(thermal_state="nominal", battery_pct=15.0, on_ac=True, headroom_gib=20.0),
    )
    assert r_ac.escalated is True
    assert r_ac.effective_batch_size == 4
    assert len(strong.calls) == 1


def test_flagship_pairwise_verifier_capacity_gate_blocks_4b() -> None:
    runner_4b = _ScriptedRunner(
        CascadeGeneration(
            text="Draft answer",
            token_logprobs=[-1.0] * 32,
            token_entropies=[1.3] * 32,
            generated_tokens=32,
        )
    )

    # Non-strict mode: short-circuits safely on 4B with 0 critique calls
    verifier_soft = SelectivePairwiseVerifier(
        runner_4b,
        model_name="qwen3-4b",
        min_strong_params_b=20.0,
        strict_capacity_gate=False,
    )
    assert verifier_soft.meets_capacity_threshold is False
    res = verifier_soft.verify_or_refine("Solve hard puzzle")
    assert res.capacity_gated is True
    assert res.short_circuited is True
    assert res.verdict == "CAPACITY_GATED_SKIP"
    assert len(runner_4b.calls) == 1  # only c0, zero c1 / critique / revision calls

    # Strict mode: explicitly raises VerifierCapacityError on 4B
    verifier_strict = SelectivePairwiseVerifier(
        runner_4b,
        model_name="qwen3-4b",
        min_strong_params_b=20.0,
        strict_capacity_gate=True,
    )
    with pytest.raises(VerifierCapacityError):
        verifier_strict.verify_or_refine("Solve hard puzzle")


def test_flagship_pairwise_verifier_gemma4_26b_verdict_b_revise_and_cascade_telemetry() -> None:
    def _gemma_handler(prompt: str, call_idx: int, temperature: float, _seed: int) -> CascadeGeneration:
        if "VERIFICATION CRITIQUE:" in prompt:
            return CascadeGeneration(
                text="Final Answer: \\boxed{144}",
                token_logprobs=[-0.04] * 32,
                token_entropies=[0.08] * 32,
                generated_tokens=32,
            )
        if "CANDIDATE A:" in prompt and "VERDICT: REVISE" in prompt:
            if "need_revise" in prompt:
                return CascadeGeneration(text="Both drafts had sign error.\nVERDICT: REVISE", generated_tokens=20)
            return CascadeGeneration(text="Candidate B fixes the bug.\nVERDICT: B", generated_tokens=18)
        if temperature > 0.0:
            return CascadeGeneration(
                text="Final Answer: \\boxed{42}",
                token_logprobs=[-0.08] * 32,
                token_entropies=[0.15] * 32,
                generated_tokens=32,
            )
        return CascadeGeneration(
            text="Uncertain initial draft",
            token_logprobs=[-0.85] * 32,
            token_entropies=[1.15] * 32,
            generated_tokens=32,
        )

    gemma_runner = _ScriptedRunner(_gemma_handler)
    verifier = SelectivePairwiseVerifier(gemma_runner, model_name="gemma4-26b", min_strong_params_b=20.0)
    assert verifier.meets_capacity_threshold is True

    # Verdict B wins over uncertain c0
    res_b = verifier.verify_or_refine("Compute 6 * 7", task_hint="math")
    assert res_b.capacity_gated is False
    assert res_b.verdict == "B"
    assert res_b.chosen_source == "c1"
    assert res_b.pairwise_win is True
    assert "42" in res_b.text

    # Verdict REVISE triggers targeted synthesis revision
    res_rev = verifier.verify_or_refine("need_revise: Compute 12 * 12", task_hint="math")
    assert res_rev.verdict == "REVISE"
    assert res_rev.revised is True
    assert res_rev.chosen_source == "revision"
    assert res_rev.pairwise_win is True
    assert "144" in res_rev.text

    # End-to-end CoResidentCascadeEngine with flagship pairwise enabled records pairwise wins
    nominal = ATTCSystemPowerState(thermal_state="nominal", battery_pct=100.0, on_ac=True, headroom_gib=24.0)
    fast = _ScriptedRunner(
        CascadeGeneration(text="Bad draft", token_logprobs=[-1.0] * 32, token_entropies=[1.4] * 32, generated_tokens=32)
    )
    cascade = CoResidentCascadeEngine(
        fast,
        _ScriptedRunner(_gemma_handler),
        CoResidentCascadeConfig(
            fast_model="qwen3-4b",
            strong_model="gemma4-26b",
            enable_strong_pairwise_verify=True,
            target_escalation_rate=1.0,
        ),
        power_state_fn=lambda: nominal,
    )
    turn = cascade.run_turn("Compute 6 * 7", task_hint="math")
    assert turn.escalated is True
    assert turn.pairwise_result is not None and turn.pairwise_result.pairwise_win is True
    assert cascade.metrics.pairwise_runs == 1
    assert cascade.metrics.pairwise_wins == 1


# ===========================================================================
# 6. NAXJointSearchScheduler (Dense M <= 16 vs Sparse MoE M = 64 + Pressure)
# ===========================================================================


def test_nax_scheduler_dense_row_budget_and_optimal_joint_point() -> None:
    sched = NAXJointSearchScheduler()

    # Optimal joint point on dense: (B=4, K=3) -> M=16 (100% single NAX tile)
    p_opt = sched.plan(architecture="dense", desired_B=4, enable_speculative=True)
    assert (p_opt.batch_size_B, p_opt.spec_k, p_opt.row_budget_M) == (4, 3, 16)
    assert p_opt.nax_tiles == 1
    assert p_opt.nax_tile_utilization == pytest.approx(1.0)
    assert p_opt.uses_switch_glu_phase_transition is False

    # Oversized K gets clamped to maintain M <= 16
    p_clamp = sched.plan(architecture="dense", desired_B=4, desired_K=7, enable_speculative=True)
    assert p_clamp.row_budget_M <= 16
    assert (p_clamp.batch_size_B, p_clamp.spec_k) == (4, 3)

    # Pure batched search up to B=8 stays near-free within M <= 16
    p_b8 = sched.plan(architecture="dense", desired_B=8, enable_speculative=False)
    assert (p_b8.batch_size_B, p_b8.spec_k, p_b8.row_budget_M) == (8, 0, 8)


def test_nax_scheduler_sparse_moe_switch_glu_m64_phase_transition() -> None:
    sched = NAXJointSearchScheduler()

    # Gemma-4-26B-A4B (128E top-8): (B=4, K=15) -> M=64 SwitchGLU sorted-GEMM sweet spot
    p4 = sched.plan(architecture="moe", num_experts=128, desired_B=4, enable_speculative=True)
    assert (p4.batch_size_B, p4.spec_k, p4.row_budget_M) == (4, 15, 64)
    assert p4.uses_switch_glu_phase_transition is True
    assert p4.expected_step_latency_regime == "moe_switch_glu_sorted_gemm_m64"

    # (B=8, K=7) -> M=64 wide-search SwitchGLU sweet spot
    p8 = sched.plan(architecture="moe", num_experts=128, desired_B=8, enable_speculative=True)
    assert (p8.batch_size_B, p8.spec_k, p8.row_budget_M) == (8, 7, 64)
    assert p8.uses_switch_glu_phase_transition is True

    # Avoid the M=32 unsorted-GEMM latency cliff (179.5 ms -> promote to M=64 at 106.1 ms!)
    p_cliff = sched.plan(architecture="moe", num_experts=128, desired_B=4, desired_K=7, enable_speculative=True)
    assert (p_cliff.batch_size_B, p_cliff.spec_k, p_cliff.row_budget_M) == (4, 15, 64)
    assert p_cliff.uses_switch_glu_phase_transition is True

    # Exceeding M=64 clamps cleanly to M <= 64
    p_over = sched.plan(architecture="moe", num_experts=128, desired_B=8, desired_K=15, enable_speculative=True)
    assert p_over.row_budget_M == 64
    assert (p_over.batch_size_B, p_over.spec_k) == (8, 7)


def test_nax_scheduler_clamps_under_battery_thermal_and_headroom_pressure() -> None:
    sched = NAXJointSearchScheduler()

    low_batt = ATTCSystemPowerState(thermal_state="nominal", battery_pct=14.0, on_ac=False, headroom_gib=22.0)
    p_batt = sched.plan(architecture="moe", num_experts=128, desired_B=8, power_state=low_batt)
    assert p_batt.throttled is True
    assert p_batt.batch_size_B == 1
    assert p_batt.spec_k <= 3
    assert p_batt.uses_switch_glu_phase_transition is False
    assert any("low_battery_off_ac" in r for r in p_batt.throttle_reasons)

    crit_therm = ATTCSystemPowerState(thermal_state="critical", battery_pct=100.0, on_ac=True, headroom_gib=24.0)
    p_crit = sched.plan(architecture="moe", num_experts=128, desired_B=4, power_state=crit_therm)
    assert p_crit.throttled is True
    assert p_crit.batch_size_B == 1
    assert p_crit.spec_k <= 1

    low_ram = ATTCSystemPowerState(thermal_state="nominal", battery_pct=100.0, on_ac=True, headroom_gib=5.0)
    p_ram = sched.plan(architecture="dense", desired_B=4, power_state=low_ram)
    assert p_ram.throttled is True
    assert p_ram.batch_size_B == 1
    assert any("low_headroom_gib" in r for r in p_ram.throttle_reasons)


# ===========================================================================
# 7. KVPrecisionGuard (Q8 KV Safety Rule & Warning Telemetry)
# ===========================================================================


def test_kv_precision_guard_blocks_q4_at_b_gt_1_reasoning_and_long_ctx() -> None:
    guard = KVPrecisionGuard(safe_fallback_bits=8, emit_python_warning=True)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        dec_reason = guard.select_kv_precision_for_search(
            batch_size=4,
            is_reasoning_or_long_ctx=True,
            requested_kv_bits=4,
        )
    assert dec_reason.effective_kv_bits == 8
    assert dec_reason.clamped is True
    assert dec_reason.warning is not None and "-20.0 pp" in dec_reason.warning
    assert dec_reason.estimated_kv_compression_ratio == pytest.approx(KV_COMPRESSION_RATIO_Q8)
    assert len(caught) == 1

    # Also clamps when context_length > 2048 even if flag is False
    dec_long = select_kv_precision_for_search(
        batch_size=2,
        is_reasoning_or_long_ctx=False,
        requested_kv_bits=4,
        context_length=4096,
        emit_python_warning=False,
    )
    assert dec_long.effective_kv_bits == 8
    assert dec_long.clamped is True

    # Supports FP16 fallback (None) when configured
    dec_fp16 = select_kv_precision_for_search(
        batch_size=4,
        is_reasoning_or_long_ctx=True,
        requested_kv_bits=4,
        safe_fallback_bits=None,
        emit_python_warning=False,
    )
    assert dec_fp16.effective_kv_bits is None
    assert dec_fp16.clamped is True

    assert guard.telemetry()["clamped_count"] == 1


def test_kv_precision_guard_allows_q8_and_safe_q4_cases_plus_scheduler_interop() -> None:
    guard = KVPrecisionGuard(emit_python_warning=False)

    # Q8 KV is preserved cleanly at B=4 reasoning (~1.9x savings)
    dec_q8 = guard.select_kv_precision_for_search(4, True, 8)
    assert dec_q8.effective_kv_bits == 8
    assert dec_q8.clamped is False
    assert dec_q8.warning is None
    assert dec_q8.estimated_kv_compression_ratio == pytest.approx(KV_COMPRESSION_RATIO_Q8)

    # Q4 KV permitted at B=1 reasoning or short non-reasoning turns
    dec_b1 = guard.select_kv_precision_for_search(1, True, 4)
    assert dec_b1.effective_kv_bits == 4 and dec_b1.clamped is False

    dec_short = guard.select_kv_precision_for_search(4, False, 4, context_length=512)
    assert dec_short.effective_kv_bits == 4 and dec_short.clamped is False

    # Scheduler integrates KVPrecisionGuard automatically
    sched = NAXJointSearchScheduler(kv_guard=KVPrecisionGuard(emit_python_warning=False))
    plan = sched.plan(
        architecture="moe",
        num_experts=128,
        desired_B=4,
        is_reasoning_or_long_ctx=True,
        requested_kv_bits=4,
    )
    assert plan.kv_bits == 8
    assert plan.kv_precision_clamped is True
    assert plan.kv_guard_warning is not None


# ===========================================================================
# 8. SharedQuantizedKVStub & 512-Token Chunked Shared-Prefix Prefill Parity
# ===========================================================================


def test_shared_quantized_kv_stub_gemma4_previous_kvs_broadcast_and_slice() -> None:
    class _FakeGemma4Model:
        previous_kvs = [0, 1, 2, 3, 2, 3]  # layers 4 & 5 reuse quantized KV from layers 2 & 3

    base_caches: list[Any] = [_MockNumpyKVCache(bits=8, group_size=64) for _ in range(4)]
    for c in base_caches:
        c.update_and_fetch(np.ones((1, 2, 10, 8), dtype=np.float32), np.ones((1, 2, 10, 8), dtype=np.float32))

    attached = attach_shared_quantized_kv_stubs(base_caches, model=_FakeGemma4Model())
    assert len(attached) == 6
    assert isinstance(attached[4], SharedQuantizedKVStub)
    assert isinstance(attached[5], SharedQuantizedKVStub)
    assert attached[4].source_idx == 2 and attached[4].bits == 8 and attached[4].group_size == 64
    assert attached[4].nbytes == 0
    assert attached[4].offset == 10
    assert attached[4].make_mask(1) == "causal:10:1"
    sentinel_k, sentinel_v = ("qk",), ("qv",)
    assert attached[4].update_and_fetch(sentinel_k, sentinel_v) == (sentinel_k, sentinel_v)

    # Broadcast B=1 -> B=4 rebinds trailing stubs to broadcasted source caches
    batched = broadcast_prompt_cache(attached, batch_size=4)
    assert batched[2].keys.shape[0] == 4
    assert isinstance(batched[4], SharedQuantizedKVStub)
    assert batched[4].source_cache is batched[2]
    assert batched[4].source_cache is not attached[2]

    # Physical batch slicing shrinks source layers cleanly while passing over stubs
    slice_batched_cache(batched, [0, 2])
    assert batched[2].keys.shape[0] == 2
    assert batched[3].keys.shape[0] == 2
    assert batched[4].nbytes == 0


def test_chunked_512_prefill_exact_parity_with_unchunked_causal_attention() -> None:
    model = _CausalAttentionMockModel(vocab_size=64, d_model=16, n_heads=2, seed=2026)
    rng = np.random.default_rng(2026)

    # Test both general prompt length (1300) and boundary case (1025 = 512*2 + 1 -> keeps >=2 tail!)
    for prompt_len in (1300, 1025):
        prompt_ids = rng.integers(0, 64, size=prompt_len, dtype=np.int32)

        cache_unchunked = [_MockNumpyKVCache()]
        logits_unchunked, stats_unchunked = chunked_shared_prefix_prefill(
            model, prompt_ids, cache_unchunked, chunk_size=4096
        )

        cache_chunked = [_MockNumpyKVCache()]
        flushes = 0

        def _on_flush(_c: Any) -> None:
            nonlocal flushes
            flushes += 1

        logits_chunked, stats_chunked = chunked_shared_prefix_prefill(
            model, prompt_ids, cache_chunked, chunk_size=512, eval_fn=_on_flush
        )

        # Chunk geometry checks: max chunk <= 512, final tail >= 2, peak attention matrix strictly < L^2
        assert stats_unchunked.n_chunks == 1
        assert stats_chunked.n_chunks == 3
        assert stats_chunked.max_chunk_len <= 512
        assert stats_chunked.chunk_lengths[-1] >= 2
        assert sum(stats_chunked.chunk_lengths) == prompt_len
        assert stats_chunked.peak_attention_matrix_elems < prompt_len * prompt_len
        assert flushes == stats_chunked.n_chunks

        # Exact KV cache keys & values and causal attention logits parity (within float64 GEMM ULP)
        assert cache_chunked[0].keys is not None and cache_unchunked[0].keys is not None
        assert cache_chunked[0].keys.shape == cache_unchunked[0].keys.shape
        assert np.allclose(cache_chunked[0].keys, cache_unchunked[0].keys, atol=1e-13, rtol=1e-13)
        assert np.allclose(cache_chunked[0].values, cache_unchunked[0].values, atol=1e-13, rtol=1e-13)
        assert np.allclose(logits_chunked, logits_unchunked, atol=1e-12, rtol=1e-12)

    # Also verify strict bit-exact (0-ULP) token-indexing parity across 512-token chunk boundaries
    class _ExactBitCausalModel:
        def __call__(self, token_ids: np.ndarray, cache: list[_MockNumpyKVCache]) -> np.ndarray:
            arr = np.asarray(token_ids, dtype=np.int64)
            B, T = arr.shape
            k = arr.reshape(B, 1, T, 1).astype(np.float64)
            v = (arr * 2).reshape(B, 1, T, 1).astype(np.float64)
            all_k, all_v = cache[0].update_and_fetch(k, v)
            prefix_sum = np.cumsum(all_k[:, 0, :, 0], axis=1)[:, -T:]
            out = np.zeros((B, T, 4), dtype=np.float64)
            out[:, :, 0] = prefix_sum
            out[:, :, 1] = all_v[:, 0, -T:, 0]
            return out

    exact_model = _ExactBitCausalModel()
    prompt_exact = np.arange(1, 1026, dtype=np.int32)
    c_un, c_ch = [_MockNumpyKVCache()], [_MockNumpyKVCache()]
    l_un, _ = chunked_shared_prefix_prefill(exact_model, prompt_exact, c_un, chunk_size=4096)
    l_ch, st_ch = chunked_shared_prefix_prefill(exact_model, prompt_exact, c_ch, chunk_size=512)
    assert st_ch.chunk_lengths == (512, 511, 2)
    assert np.array_equal(c_ch[0].keys, c_un[0].keys)
    assert np.array_equal(c_ch[0].values, c_un[0].values)
    assert np.array_equal(l_ch, l_un)


# ===========================================================================
# 9. Live KV Slicing (ConfidencePrunedBatchRunner) & DirichletStoppingMonitor
# ===========================================================================


def test_confidence_pruned_batch_runner_live_slicing_and_slot0_safety_guarantee() -> None:
    # Intentionally give greedy slot 0 the LOWEST peak logit (lowest DeepConf!) among all 8 branches
    # to prove the always-keep-greedy-slot-0 safety guarantee preserves slot 0 across every checkpoint!
    peak_map = {
        0: 0.4,  # greedy slot 0: intentionally lowest confidence!
        1: 9.0,
        2: 8.5,
        3: 7.5,
        4: 2.0,
        5: 1.5,
        6: 1.2,
        7: 0.9,
    }
    model = _BranchConfidenceMockModel(vocab_size=16, branch_peak_logits=peak_map)
    runner = ConfidencePrunedBatchRunner(
        PrunedBatchConfig(
            batch_size=8,
            max_new_tokens=24,
            checkpoints=(6, 14),
            keep_fraction=0.5,
            min_active=2,
            keep_greedy_slot=True,
            greedy_first=True,
            window_size=4,
            temperature=0.7,
            seed=42,
        )
    )
    res = runner.run(model, [1, 2, 3, 4], cache_factory=lambda: [_MockNumpyKVCache()])

    # Active batch shrinks 8 -> 4 -> 2 across checkpoints 6 and 14
    assert res.active_counts_by_step[0] == 8
    assert res.active_counts_by_step[7] == 4
    assert res.active_counts_by_step[15] == 2
    assert res.cache_batch_dim_final == 2
    assert min(model.step_batch_sizes) == 2

    # Always-keep-greedy-slot-0 safety guarantee holds despite slot 0 having lowest DeepConf
    assert res.pruned_at_step[0] is None
    assert 0 in res.survivor_indices
    assert len(res.survivor_indices) == 2
    assert len(res.tokens[0]) == 24

    # Pruned branches stopped immediately at their prune step and saved tokens
    pruned_ids = [i for i, p in enumerate(res.pruned_at_step) if p is not None]
    assert len(pruned_ids) == 6
    for pid in pruned_ids:
        assert len(res.tokens[pid]) == (res.pruned_at_step[pid] or 0) + 1
    assert res.tokens_saved_estimate > 0


def test_confidence_pruned_batch_runner_drops_eos_branches_physically() -> None:
    eos_id = 15
    model = _BranchConfidenceMockModel(
        vocab_size=16,
        branch_peak_logits={0: 6.0, 1: 6.0, 2: 6.0, 3: 6.0},
        eos_on_branch_step={(1, 3): eos_id},  # branch 1 hits EOS on decode step 3 (token step 3)
    )
    runner = ConfidencePrunedBatchRunner(
        PrunedBatchConfig(
            batch_size=4,
            max_new_tokens=10,
            checkpoints=(),
            eos_token_ids=(eos_id,),
            temperature=0.0,
            seed=7,
        )
    )
    res = runner.run(model, [1, 2, 3], cache_factory=lambda: [_MockNumpyKVCache()])

    assert res.finished[1] is True
    assert res.tokens[1][-1] == eos_id
    assert len(res.tokens[1]) == 4  # steps 0, 1, 2, 3
    assert len(res.tokens[0]) == 10
    assert res.cache_batch_dim_final == 3
    assert res.active_counts_by_step[-1] == 3


def test_dirichlet_stopping_monitor_early_consensus_tie_and_weighted_eval() -> None:
    mon = DirichletStoppingMonitor(
        alpha_0=0.5,
        confidence_threshold=0.90,
        n_mc_draws=4000,
        min_samples=2,
        max_samples=12,
        seed=42,
    )

    # Strong early consensus halts well before max_samples=12
    d1 = mon.update("42")
    assert d1.should_stop is False  # below min_samples=2
    stopped_at = None
    for step in range(2, 10):
        dec = mon.update("42")
        if dec.should_stop:
            stopped_at = step
            assert dec.reason == "dirichlet_consensus_reached"
            assert dec.leader == "42"
            assert dec.p_leader_wins >= 0.90
            break
    assert stopped_at is not None and stopped_at <= 5

    # Ambiguous tie must NOT stop prematurely
    tie_dec = mon.evaluate_samples(["42", "43", "42", "43"])
    assert tie_dec.should_stop is False
    assert tie_dec.reason == "sampling_more"
    assert tie_dec.p_leader_wins < 0.70

    # DeepConf-weighted consensus promotes a high-confidence leader to early stop
    weighted_dec = mon.evaluate_samples(
        ["42", "42", "42", "99"],
        weights=[0.98, 0.97, 0.96, 0.02],
    )
    assert weighted_dec.should_stop is True
    assert weighted_dec.leader == "42"
    assert weighted_dec.p_leader_wins >= 0.90

    # Hitting max_samples always terminates cleanly
    mon_cap = DirichletStoppingMonitor(max_samples=4, confidence_threshold=0.9999, seed=42)
    cap_dec = mon_cap.update_batch(["A", "B", "A", "B"])
    assert cap_dec.should_stop is True
    assert cap_dec.reason == "max_samples_reached"
