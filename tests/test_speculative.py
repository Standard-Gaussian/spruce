"""Comprehensive verification & performance test suite for Apple Silicon MLX Speculative Decoding.

Covers:
1. 100.0% bit-exact greedy equivalence (temp=0.0) across ALL drafters:
   - SuffixPromptDrafter
   - MLXShortlistMTPDrafter (+ fit_on_policy_mtp & safetensors/npz checkpoint roundtrip)
   - DFlashBlockDrafter (+ DSpark rank-256 Markov refinement head)
   - Small draft nn.Module
   - Multi-tier Cascade (Suffix -> Neural)
   - Custom RollbackCacheProtocol & EOS stopping
2. Exact stochastic distribution equivalence (temp=0.8) via Monte Carlo chi-squared & TV-distance:
   - Intentionally adversarial / inverted full-vocab drafter
   - Deterministic point-mass drafter (draft_probs=None)
   - Partial-support shortlisted drafter (proving out-of-shortlist tokens stay exact!)
3. RidgeAdaptiveController:
   - M5 Pro m5_pro_ridge.json loading (spec_ridge_k=16)
   - Expansion under high acceptance, throttling down to K=0 under near-zero acceptance or high draft overhead
4. SuffixPromptDrafter sub-0.1ms lookup latency, recency/frequency ranking, boundary safety
5. Grammar Jump-Forward & constrained speculative decoding parity
6. Real local model test on cached Qwen3-0.6B (bit-exact greedy parity + real speedup measurement)
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import pytest

from sg_infer.config import DEFAULT_RIDGE_PROFILE_PATH, resolve_local_model
from sg_infer.engine.speculative import (
    DFlashBlockDrafter,
    DFlashConfig,
    MLXShortlistMTPDrafter,
    MTPConfig,
    RidgeAdaptiveController,
    SpeculativeOrchestrator,
    SpeculativeVerifier,
    SuffixPromptDrafter,
    autoregressive_generate,
    cache_offset,
    fit_on_policy_mtp,
)
from sg_infer.types import DraftProposal, RollbackCacheProtocol, StepTelemetry

# ---------------------------------------------------------------------------
# Lightweight Pure-MLX Causal Transformer & Custom RollbackCacheProtocol
# ---------------------------------------------------------------------------


class SimpleRollbackCache:
    """Minimal pure-MLX cache conforming strictly to `RollbackCacheProtocol`."""

    def __init__(self) -> None:
        self.keys: mx.array | None = None
        self.values: mx.array | None = None
        self.offset: int = 0

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        # keys/values: [B, H, L, Dh]
        if self.keys is None or self.offset == 0:
            self.keys = keys
            self.values = values
        else:
            self.keys = mx.concatenate([self.keys[:, :, : self.offset, :], keys], axis=2)
            self.values = mx.concatenate([self.values[:, :, : self.offset, :], values], axis=2)
        self.offset = int(self.keys.shape[2])
        return self.keys[:, :, : self.offset, :], self.values[:, :, : self.offset, :]

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        n = min(self.offset, max(0, int(n)))
        self.offset -= n
        return n

    def size(self) -> int:
        return self.offset

    def make_mask(self, N: int, window_size: int | None = None, return_array: bool = False) -> Any:
        if N <= 1:
            return None
        return "causal"

    def clone_shallow(self) -> SimpleRollbackCache:
        c = SimpleRollbackCache()
        c.keys = self.keys
        c.values = self.values
        c.offset = self.offset
        return c

    @property
    def nbytes(self) -> int:
        if self.keys is None or self.values is None:
            return 0
        return int(self.keys.nbytes + self.values.nbytes)


class _TinyBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, d_ff: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.norm1 = nn.RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.rope = nn.RoPE(self.head_dim, traditional=False)
        self.norm2 = nn.RMSNorm(d_model)
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def __call__(self, x: mx.array, mask: Any = None, cache: Any = None) -> mx.array:
        bsz, seq_len, d = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).reshape(bsz, seq_len, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(h).reshape(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(h).reshape(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        offset = int(cache.offset) if cache is not None else 0
        q = self.rope(q, offset=offset)
        k = self.rope(k, offset=offset)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)

        eff_mask = mask
        if seq_len > 1 and offset > 0:
            tot = offset + seq_len
            r = mx.arange(seq_len)[:, None] + offset
            c = mx.arange(tot)[None, :]
            eff_mask = mx.where(c <= r, mx.array(0.0, dtype=q.dtype), mx.array(-mx.inf, dtype=q.dtype))
        elif seq_len > 1 and eff_mask is None:
            eff_mask = "causal"

        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=eff_mask)
        attn = attn.transpose(0, 2, 1, 3).reshape(bsz, seq_len, d)
        x = x + self.o_proj(attn)
        h2 = self.norm2(x)
        return x + self.down_proj(nn.silu(self.gate_proj(h2)) * self.up_proj(h2))


class _TinyBackbone(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, num_layers: int, n_heads: int, n_kv_heads: int, d_ff: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.layers = [_TinyBlock(d_model, n_heads, n_kv_heads, d_ff) for _ in range(num_layers)]
        self.norm = nn.RMSNorm(d_model)

    def __call__(self, inputs: mx.array, cache: Any = None) -> mx.array:
        h = self.embed_tokens(inputs)
        layer_caches = cache if isinstance(cache, (list, tuple)) else [cache] * len(self.layers)
        mask = "causal" if h.shape[1] > 1 else None
        for layer, c in zip(self.layers, layer_caches):
            h = layer(h, mask=mask, cache=c)
        return self.norm(h)


@dataclass
class _TinyArgs:
    vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    tie_word_embeddings: bool = False


class TinyCausalLM(nn.Module):
    """Pure-MLX miniature Qwen/Llama-compatible Causal LM for deterministic unit testing."""

    def __init__(
        self,
        vocab_size: int = 96,
        d_model: int = 64,
        num_layers: int = 4,
        n_heads: int = 4,
        n_kv_heads: int = 2,
        d_ff: int = 128,
        tie_word_embeddings: bool = False,
        use_protocol_cache: bool = False,
    ) -> None:
        super().__init__()
        self.args = _TinyArgs(vocab_size, d_model, num_layers, tie_word_embeddings)
        self.model = _TinyBackbone(vocab_size, d_model, num_layers, n_heads, n_kv_heads, d_ff)
        self.lm_head = None if tie_word_embeddings else nn.Linear(d_model, vocab_size, bias=False)
        self._use_protocol_cache = use_protocol_cache

    def make_cache(self) -> list[Any]:
        if self._use_protocol_cache:
            return [SimpleRollbackCache() for _ in range(len(self.model.layers))]
        from mlx_lm.models.cache import KVCache

        return [KVCache() for _ in range(len(self.model.layers))]

    def __call__(self, inputs: mx.array, cache: Any = None) -> mx.array:
        h = self.model(inputs, cache=cache)
        if self.args.tie_word_embeddings or self.lm_head is None:
            return self.model.embed_tokens.as_linear(h)
        return self.lm_head(h)


class ConstantLogitsModel(nn.Module):
    """Stateless target model emitting exact fixed logits at every position (for Monte Carlo proofs)."""

    def __init__(self, logits_vec: list[float]) -> None:
        super().__init__()
        self._logits = mx.array(logits_vec, dtype=mx.float32)

    def make_cache(self) -> SimpleRollbackCache:
        return SimpleRollbackCache()

    def __call__(self, inputs: mx.array, cache: Any = None) -> mx.array:
        bsz, seq_len = inputs.shape
        if cache is not None:
            dummy = mx.zeros((bsz, 1, seq_len, 1), dtype=mx.float32)
            cache.update_and_fetch(dummy, dummy)
        return mx.broadcast_to(self._logits[None, None, :], (bsz, seq_len, int(self._logits.shape[0])))


class MockGrammarController:
    """Deterministic grammar controller with forced jump-forward spans & token masks."""

    def __init__(
        self,
        vocab_size: int,
        forced_map: dict[int, list[int]],
        allowed_even: list[int] | None = None,
        step: int = 0,
    ) -> None:
        self.vocab_size = vocab_size
        self.forced_map = forced_map
        self.allowed_even = allowed_even
        self.step = step
        self._triggered: set[int] = set()

    def clone(self) -> MockGrammarController:
        c = MockGrammarController(self.vocab_size, self.forced_map, self.allowed_even, step=self.step)
        c._triggered = set(self._triggered)
        return c

    def advance(self, token_id: int) -> None:
        self.step += 1

    def jump_forward(self) -> list[int]:
        if self.step in self.forced_map and self.step not in self._triggered:
            self._triggered.add(self.step)
            return list(self.forced_map[self.step])
        return []

    def get_token_mask(self, vocab_size: int) -> mx.array | None:
        # When forced tokens apply at this step (for AR baseline without jump-forward), force exact token!
        for start_step, toks in self.forced_map.items():
            offset = self.step - start_step
            if 0 <= offset < len(toks):
                m = mx.zeros((vocab_size,), dtype=mx.bool_)
                return m.at[toks[offset]].add(True)
        if self.allowed_even is not None and self.step % 2 == 0:
            m = mx.zeros((vocab_size,), dtype=mx.bool_)
            return m.at[mx.array(self.allowed_even, dtype=mx.int32)].add(True)
        return None


# ---------------------------------------------------------------------------
# 1. Bit-Exact Greedy Equivalence Tests (temp == 0.0) across ALL Drafters
# ---------------------------------------------------------------------------


def test_rollback_cache_protocol_conformance() -> None:
    c = SimpleRollbackCache()
    assert isinstance(c, RollbackCacheProtocol)
    k = mx.zeros((1, 2, 5, 8))
    v = mx.zeros((1, 2, 5, 8))
    k_out, v_out = c.update_and_fetch(k, v)
    assert k_out.shape == (1, 2, 5, 8)
    assert c.offset == 5
    assert c.trim(3) == 3
    assert c.offset == 2
    assert c.size() == 2


def test_greedy_bit_exact_suffix_drafter() -> None:
    mx.random.seed(101)
    model = TinyCausalLM(vocab_size=96, d_model=64, num_layers=4, use_protocol_cache=True)
    mx.eval(model.parameters())

    # Prompt containing repeated spans + regular tokens
    prompt = [3, 7, 11, 15, 19, 23, 3, 7, 11, 15, 19, 23, 5, 9, 13, 17]
    base = autoregressive_generate(model, prompt, max_tokens=48, temp=0.0)

    suffix = SuffixPromptDrafter(min_n=2, max_n=12)
    orch = SpeculativeOrchestrator(model, suffix_drafter=suffix, max_spec_tokens=8)
    spec = orch.generate(prompt, max_tokens=48, temp=0.0)

    assert spec.tokens == base.tokens, "SuffixPromptDrafter must be 100.0% bit-exact in greedy mode"
    assert spec.telemetry.generated_tokens == 48
    assert spec.telemetry.decode_steps > 0


def test_greedy_bit_exact_mtp_drafter_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    mx.random.seed(202)
    model = TinyCausalLM(vocab_size=80, d_model=64, num_layers=4, tie_word_embeddings=True)
    mx.eval(model.parameters())

    # Generate on-policy training sequences directly from target model
    prompts = [
        [1, 4, 8, 12, 16, 20, 24, 28],
        [2, 5, 9, 13, 17, 21, 25, 29],
        [3, 6, 10, 14, 18, 22, 26, 30],
    ]
    rollouts = [p + autoregressive_generate(model, p, max_tokens=24, temp=0.0).tokens for p in prompts]

    # Calibrate pure-MLX 1-layer shortlisted MTP drafter on M5 Pro
    mtp, metrics = fit_on_policy_mtp(
        model,
        rollouts,
        d_draft=64,
        d_ff=128,
        n_heads=4,
        n_kv_heads=2,
        shortlist_size=48,
        steps=30,
        unroll_steps=2,
        lr=3e-3,
        seed=42,
    )
    assert metrics["shortlist_size"] == 48
    assert metrics["final_loss"] < metrics["initial_loss"]

    # Verify safetensors & npz checkpoint roundtrip compatibility
    st_path = mtp.save_checkpoint(tmp_path / "mtp_head.safetensors")
    npz_path = mtp.save_checkpoint(tmp_path / "mtp_head.npz")
    mtp_st = MLXShortlistMTPDrafter.from_checkpoint(st_path, target_model=model)
    mtp_npz = MLXShortlistMTPDrafter.from_checkpoint(npz_path, target_model=model)

    eval_prompt = prompts[0]
    base = autoregressive_generate(model, eval_prompt, max_tokens=40, temp=0.0)

    for loaded_mtp in (mtp, mtp_st, mtp_npz):
        ctrl = RidgeAdaptiveController(max_k=6, initial_k=4, parallel_draft=False)
        orch = SpeculativeOrchestrator(model, neural_drafter=loaded_mtp, controller=ctrl, max_spec_tokens=6)
        spec = orch.generate(eval_prompt, max_tokens=40, temp=0.0)
        assert spec.tokens == base.tokens, "MLXShortlistMTPDrafter must be 100.0% bit-exact in greedy mode"
        assert spec.telemetry.spec_draft_tokens > 0
        # Calibrated on-policy MTP should accept tokens!
        assert spec.telemetry.spec_accepted_tokens > 0


def test_greedy_bit_exact_dflash_and_dspark_drafter() -> None:
    mx.random.seed(303)
    model = TinyCausalLM(vocab_size=96, d_model=64, num_layers=4)
    mx.eval(model.parameters())

    prompt = [5, 10, 15, 20, 25, 30, 35, 40]
    base = autoregressive_generate(model, prompt, max_tokens=36, temp=0.0)

    for use_markov in (True, False):
        cfg = DFlashConfig(
            vocab_size=96,
            target_hidden_size=64,
            d_model=64,
            num_layers=4,
            n_heads=4,
            n_kv_heads=2,
            d_ff=128,
            max_block_size=16,
            num_taps=4,
            use_markov_head=use_markov,
            markov_rank=32,
        )
        dflash = DFlashBlockDrafter(cfg, target_model=model)
        mx.eval(dflash.parameters())

        # Standalone single-pass propose_block smoke test (block_size=16, zero sequential draft loop!)
        fake_taps = [mx.random.normal((1, 8, 64)) for _ in range(4)]
        prop = dflash.propose_block(last_token=5, target_hidden_taps=fake_taps, block_size=16, temp=0.0)
        assert len(prop.tokens) == 16
        assert prop.tier == "dflash"
        assert prop.draft_probs is None

        # End-to-end greedy bit-exact equivalence
        ctrl = RidgeAdaptiveController(max_k=8, initial_k=8, parallel_draft=True)
        orch = SpeculativeOrchestrator(model, neural_drafter=dflash, controller=ctrl, max_spec_tokens=8)
        spec = orch.generate(prompt, max_tokens=36, temp=0.0)
        assert spec.tokens == base.tokens, f"DFlashBlockDrafter (markov={use_markov}) must be 100.0% bit-exact"
        assert spec.telemetry.spec_draft_tokens > 0


def test_greedy_bit_exact_small_draft_model_and_cascade_and_eos() -> None:
    mx.random.seed(404)
    target = TinyCausalLM(vocab_size=96, d_model=64, num_layers=4)
    draft = TinyCausalLM(vocab_size=96, d_model=64, num_layers=1)
    mx.eval(target.parameters(), draft.parameters())

    prompt = [2, 4, 6, 8, 10, 12, 2, 4, 6, 8, 10, 12]
    base = autoregressive_generate(target, prompt, max_tokens=44, temp=0.0)

    # 1. Small draft model standalone
    ctrl = RidgeAdaptiveController(max_k=6, initial_k=4, parallel_draft=False)
    orch_small = SpeculativeOrchestrator(target, neural_drafter=draft, controller=ctrl, max_spec_tokens=6)
    spec_small = orch_small.generate(prompt, max_tokens=44, temp=0.0)
    assert spec_small.tokens == base.tokens
    assert spec_small.telemetry.spec_draft_tokens > 0

    # 2. Cascade: SuffixPromptDrafter + Small draft model
    suffix = SuffixPromptDrafter(min_n=2, max_n=12)
    ctrl_cas = RidgeAdaptiveController(max_k=6, initial_k=4, parallel_draft=False)
    orch_cas = SpeculativeOrchestrator(
        target,
        suffix_drafter=suffix,
        neural_drafter=draft,
        controller=ctrl_cas,
        max_spec_tokens=6,
    )
    spec_cas = orch_cas.generate(prompt, max_tokens=44, temp=0.0)
    assert spec_cas.tokens == base.tokens

    # 3. Exact EOS stopping parity (pick token appearing midway in baseline as EOS!)
    eos_tok = base.tokens[15]
    base_eos = autoregressive_generate(target, prompt, max_tokens=44, temp=0.0, eos_token_ids=eos_tok)
    spec_eos = SpeculativeOrchestrator(
        target,
        suffix_drafter=SuffixPromptDrafter(),
        neural_drafter=draft,
        controller=RidgeAdaptiveController(max_k=6, initial_k=6),
        max_spec_tokens=6,
    ).generate(prompt, max_tokens=44, temp=0.0, eos_token_ids=eos_tok)
    assert spec_eos.tokens == base_eos.tokens
    assert spec_eos.tokens[-1] == eos_tok


# ---------------------------------------------------------------------------
# 2. Exact Stochastic Distribution Equivalence (Leviathan Rejection Sampling)
# ---------------------------------------------------------------------------


def _chi_squared_and_tv(counts: list[int], expected_probs: list[float]) -> tuple[float, float]:
    n = sum(counts)
    emp = [c / n for c in counts]
    tv = 0.5 * sum(abs(a - b) for a, b in zip(emp, expected_probs))
    chi2 = sum(((c - n * p) ** 2) / max(n * p, 1e-12) for c, p in zip(counts, expected_probs))
    return chi2, tv


@pytest.mark.parametrize("mode", ["adversarial_full", "point_mass_none", "partial_shortlist"])
def test_stochastic_leviathan_exact_distribution(mode: str) -> None:
    """Monte Carlo chi-squared & TV-distance proof that Leviathan rejection matches target at temp=0.8."""
    mx.random.seed(2026)
    temp = 0.8
    target_logits = [2.2, 1.4, 0.9, 0.5, 0.1, -0.3, -0.7, -1.1]
    vocab = len(target_logits)
    target = ConstantLogitsModel(target_logits)
    verifier = SpeculativeVerifier(target)

    p_true_arr = mx.softmax(mx.array(target_logits, dtype=mx.float32) / temp)
    mx.eval(p_true_arr)
    p_true = [float(x) for x in p_true_arr.tolist()]

    if mode == "adversarial_full":
        # Intentionally terrible drafter heavily skewed toward target's LEAST likely tokens!
        q_vec = mx.array([0.02, 0.03, 0.05, 0.05, 0.10, 0.15, 0.25, 0.35], dtype=mx.float32)
    elif mode == "partial_shortlist":
        # Shortlist covering ONLY 4 of 8 tokens (q=0 on tokens 4..7!)
        q_vec = mx.array([0.10, 0.20, 0.30, 0.40, 0.0, 0.0, 0.0, 0.0], dtype=mx.float32)
    else:
        q_vec = None

    n_trials = 10_000
    counts = [0] * vocab
    cache = target.make_cache()

    if q_vec is not None:
        log_q = mx.where(q_vec > 0.0, mx.log(mx.maximum(q_vec, 1e-38)), mx.array(-mx.inf, dtype=mx.float32))
        draft_draws = mx.random.categorical(log_q, shape=(n_trials,)).tolist()
        q_mat = q_vec[None, :]  # [1, V]
    else:
        # Deterministic point-mass proposal alternating between an unlikely token (7) and likely token (0)
        draft_draws = [7 if i % 2 == 0 else 0 for i in range(n_trials)]
        q_mat = None

    for i in range(n_trials):
        cache.offset = 0
        d_tok = int(draft_draws[i])
        prop = DraftProposal(tokens=[d_tok], draft_probs=q_mat, tier=mode)
        res = verifier.verify(pending_token=0, proposal=prop, cache=cache, temp=temp)
        # First emitted token is ALWAYS drawn from exact p_target at position 0!
        tok0 = res.emitted_tokens[0]
        counts[tok0] += 1

    chi2, tv = _chi_squared_and_tv(counts, p_true)
    # For df = 7, chi2 critical value at p = 0.001 is 24.32; TV for N=10,000 is typically ~0.005..0.015
    assert tv < 0.025, f"mode={mode}: TV distance {tv:.4f} too large (counts={counts}, p_true={p_true})"
    assert chi2 < 24.32, f"mode={mode}: chi2={chi2:.2f} rejected exact match (counts={counts}, p_true={p_true})"


def test_stochastic_orchestrator_end_to_end() -> None:
    """Verify end-to-end stochastic speculative generation with temp=0.8 & top_p=0.9."""
    mx.random.seed(505)
    target = TinyCausalLM(vocab_size=64, d_model=64, num_layers=3)
    draft = TinyCausalLM(vocab_size=64, d_model=64, num_layers=1)
    mx.eval(target.parameters(), draft.parameters())

    prompt = [1, 2, 3, 4, 5, 6]
    cache = target.make_cache()
    orch = SpeculativeOrchestrator(
        target,
        suffix_drafter=SuffixPromptDrafter(),
        neural_drafter=draft,
        controller=RidgeAdaptiveController(max_k=4, initial_k=4),
        max_spec_tokens=4,
    )
    res = orch.generate(prompt, max_tokens=30, temp=0.8, top_p=0.9, cache=cache)
    assert len(res.tokens) == 30
    assert all(0 <= t < 64 for t in res.tokens)
    # Cache invariant: prompt (6) + generated (30) - final pending (1) == 35
    assert cache_offset(cache) == len(prompt) + len(res.tokens) - 1


# ---------------------------------------------------------------------------
# 3. RidgeAdaptiveController Tests (M5 Pro ridge profile + throttling to K=0)
# ---------------------------------------------------------------------------


def test_ridge_adaptive_controller_expands_and_throttles(tmp_path: Path) -> None:
    profile_path = DEFAULT_RIDGE_PROFILE_PATH
    if not profile_path.exists():
        import json

        profile_path = tmp_path / "m5_pro_ridge.json"
        profile_path.write_text(
            json.dumps(
                {
                    "recommended_spec_ridge_k": 16,
                    "sweeps": [
                        {"k_tokens": 1, "latency_ratio_vs_k1": 1.0},
                        {"k_tokens": 8, "latency_ratio_vs_k1": 1.08},
                        {"k_tokens": 16, "latency_ratio_vs_k1": 1.16},
                        {"k_tokens": 24, "latency_ratio_vs_k1": 1.43},
                    ],
                }
            ),
            encoding="utf-8",
        )
    ctrl = RidgeAdaptiveController(
        max_k=16,
        ridge_profile_path=profile_path,
        initial_k=4,
        parallel_draft=True,
        probe_interval=0,  # disable periodic probing so throttle assertion is deterministic
    )
    assert ctrl.spec_ridge_k == 16
    assert ctrl.max_k == 16
    assert ctrl.prior_verify_ratio(1) == pytest.approx(1.0)
    assert ctrl.prior_verify_ratio(16) < 1.30
    assert ctrl.prior_verify_ratio(24) > ctrl.prior_verify_ratio(16)

    # Phase 1: High acceptance (~95%) + fast drafting -> expands K* toward spec_ridge_k (16)!
    for _ in range(12):
        ctrl.observe(num_drafted=8, num_accepted=8, verify_time_ms=11.5, draft_time_ms=0.2, parallel_draft=True)
    k_high = ctrl.next_k()
    assert k_high >= 12, f"Expected K* to expand toward spec_ridge_k=16 under high acceptance, got {k_high}"

    # Phase 2: Near-zero acceptance (~0%) -> automatically throttles down to K* == 0!
    for _ in range(12):
        ctrl.observe(num_drafted=4, num_accepted=0, verify_time_ms=11.0, draft_time_ms=1.0, parallel_draft=True)
    k_low = ctrl.next_k()
    assert k_low == 0, f"Expected K* == 0 when acceptance is near 0, got {k_low}"

    # Phase 3: Excessive draft overhead even with 50% acceptance -> throttles K down to 1 then 0 (no regression!)
    ctrl_slow = RidgeAdaptiveController(
        max_k=16,
        ridge_profile_path=DEFAULT_RIDGE_PROFILE_PATH,
        initial_k=4,
        parallel_draft=False,
        probe_interval=0,
    )
    for _ in range(8):
        # Moderate draft overhead: 15ms for 4 tokens (~0.42x T_verify(1) per tok < alpha=0.50) -> shrinks K to 1
        ctrl_slow.observe(num_drafted=4, num_accepted=2, verify_time_ms=10.0, draft_time_ms=15.0, parallel_draft=False)
    assert ctrl_slow.next_k() <= 1, "Controller must shrink K under high per-token draft overhead"

    for _ in range(10):
        # Severe draft overhead: 24ms for 4 tokens (~0.67x T_verify(1) per tok > alpha=0.50) -> throttles to K=0!
        ctrl_slow.observe(num_drafted=4, num_accepted=2, verify_time_ms=10.0, draft_time_ms=24.0, parallel_draft=False)
    assert ctrl_slow.next_k() == 0, "Controller must throttle to K=0 when draft overhead exceeds verify savings"


# ---------------------------------------------------------------------------
# 4. SuffixPromptDrafter Performance & Matching Tests
# ---------------------------------------------------------------------------


def test_suffix_drafter_matching_ranking_and_latency() -> None:
    drafter = SuffixPromptDrafter(min_n=2, max_n=12)
    # Build a 2000-token realistic prompt with repeated JSON/code motifs
    motif_a = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150]
    motif_b = [10, 20, 30, 40, 999, 998, 997]
    filler = list(range(200, 2100))
    prompt = filler[:500] + motif_b + filler[500:1000] + motif_a + filler[1000:1500] + motif_a[:6] + [77, 78, 79]
    drafter.seed(prompt)

    # Longer match (len 6 -> motif_a) must beat shorter match (len 4 -> motif_b), and recency breaks ties!
    prop = drafter.propose([10, 20, 30, 40, 50, 60], max_draft=8)
    assert prop.tier == "suffix"
    assert prop.draft_probs is None
    assert prop.tokens[:3] == [77, 78, 79]  # Most recent 6-gram match wins over earlier motif_a!

    # Incremental update over generated tokens
    drafter.update([5001, 5002, 5003, 5004, 5005, 5006, 5007])
    prop_gen = drafter.propose([5001, 5002, 5003], max_draft=4)
    assert prop_gen.tokens == [5004, 5005, 5006, 5007]

    # Reference corpus isolation (must not bleed across boundary sentinel)
    drafter.index_reference([8001, 8002, 8003, 8004])
    prop_ref = drafter.propose([8001, 8002], max_draft=8)
    assert prop_ref.tokens == [8003, 8004]

    # Latency benchmark: average propose() time < 0.1 ms on CPU
    ctx = [10, 20, 30, 40, 50, 60]
    t0 = time.perf_counter()
    iters = 200
    for _ in range(iters):
        _ = drafter.propose(ctx, max_draft=16)
    avg_ms = ((time.perf_counter() - t0) * 1000.0) / iters
    assert avg_ms < 0.1, f"SuffixPromptDrafter propose() took {avg_ms:.4f} ms (must be < 0.1 ms)"


# ---------------------------------------------------------------------------
# 5. Grammar Jump-Forward & Constrained Speculative Decoding
# ---------------------------------------------------------------------------


def test_grammar_jump_forward_bit_exact_and_fewer_steps() -> None:
    mx.random.seed(606)
    model = TinyCausalLM(vocab_size=64, d_model=64, num_layers=3)
    mx.eval(model.parameters())

    prompt = [1, 3, 5, 7, 9, 11]
    forced_map = {
        3: [20, 21, 22, 23, 24],  # 5 forced deterministic tokens at step 3
        14: [30, 31, 32, 33],     # 4 forced deterministic tokens at step 14
    }
    allowed_even = [0, 2, 4, 6, 8, 10, 12, 14]

    # Baseline constrained autoregressive decode (no jump-forward)
    g_base = MockGrammarController(64, forced_map, allowed_even)
    base = autoregressive_generate(model, prompt, max_tokens=28, temp=0.0, grammar_controller=g_base)

    # Speculative orchestrator with jump-forward + suffix drafter
    g_spec = MockGrammarController(64, forced_map, allowed_even)
    tel = StepTelemetry()
    orch = SpeculativeOrchestrator(
        model,
        suffix_drafter=SuffixPromptDrafter(),
        controller=RidgeAdaptiveController(max_k=4, initial_k=4),
        max_spec_tokens=4,
    )
    spec = orch.generate(prompt, max_tokens=28, temp=0.0, grammar_controller=g_spec, telemetry=tel)

    assert spec.tokens == base.tokens, "Grammar jump-forward + constrained spec decode must be 100% bit-exact"
    assert tel.jump_forward_tokens == 9
    assert tel.decode_steps < base.telemetry.decode_steps


# ---------------------------------------------------------------------------
# 6. Real Local Model Test (Qwen3-0.6B — no download, bit-exact + speedup)
# ---------------------------------------------------------------------------


def test_real_qwen3_0_6b_suffix_bit_exact_and_speedup() -> None:
    model_dir = resolve_local_model("Qwen/Qwen3-0.6B")
    if model_dir is None:
        pytest.skip("Cached Qwen3-0.6B model not found locally; skipping real model test without downloading.")

    from mlx_lm import load

    model, tokenizer = load(str(model_dir))
    eos_ids = getattr(tokenizer, "eos_token_ids", None)
    if eos_ids is None:
        eos_id = getattr(tokenizer, "eos_token_id", None)
        eos_ids = {eos_id} if eos_id is not None else set()

    # Repetitive structured JSON / code continuation prompt where SuffixPromptDrafter shines!
    prompt_text = (
        "Repeat the exact following JSON configuration block verbatim without changing a single character:\n"
        "```json\n"
        "{\n"
        '  "engine": "sg_infer_m5_pro",\n'
        '  "speculative": {\n'
        '    "tier0_suffix": {"enabled": true, "min_n": 2, "max_n": 12},\n'
        '    "tier1_mtp": {"enabled": true, "shortlist_vocab": 16384},\n'
        '    "tier2_dflash": {"enabled": true, "block_size": 16, "markov_rank": 256},\n'
        '    "ridge_k": 16,\n'
        '    "exact_verification": true\n'
        "  }\n"
        "}\n"
        "```\n"
        "Verbatim copy:\n"
        "```json\n"
    )
    prompt_tokens = tokenizer.encode(prompt_text)
    max_tokens = 88

    # Warmup both AR (M=1) and parallel verify (M>1) Metal shaders before steady-state timing
    _ = autoregressive_generate(model, prompt_tokens[:16], max_tokens=4, temp=0.0, eos_token_ids=eos_ids)
    _ = SpeculativeOrchestrator(
        model,
        suffix_drafter=SuffixPromptDrafter(min_n=2, max_n=12),
        controller=RidgeAdaptiveController(max_k=16, initial_k=12, parallel_draft=True),
        max_spec_tokens=16,
        eos_token_ids=eos_ids,
    ).generate(prompt_tokens, max_tokens=18, temp=0.0)

    # 1. Plain autoregressive baseline
    base = autoregressive_generate(model, prompt_tokens, max_tokens=max_tokens, temp=0.0, eos_token_ids=eos_ids)

    # 2. SpeculativeOrchestrator with SuffixPromptDrafter (zero weights, zero VRAM)
    suffix = SuffixPromptDrafter(min_n=2, max_n=12)
    ctrl = RidgeAdaptiveController(max_k=16, initial_k=12, parallel_draft=True)
    orch = SpeculativeOrchestrator(
        model,
        suffix_drafter=suffix,
        controller=ctrl,
        max_spec_tokens=16,
        eos_token_ids=eos_ids,
    )
    spec = orch.generate(prompt_tokens, max_tokens=max_tokens, temp=0.0)

    assert spec.tokens == base.tokens, (
        f"Qwen3-0.6B greedy mismatch! len(base)={len(base.tokens)}, len(spec)={len(spec.tokens)}"
    )

    speedup = spec.telemetry.decode_tok_s / max(base.telemetry.decode_tok_s, 1e-6)
    print(
        f"\n[Qwen3-0.6B M5 Pro Real Model Benchmark]\n"
        f"  Exact greedy match: 100.0% ({len(spec.tokens)}/{len(base.tokens)} tokens)\n"
        f"  Baseline AR:  {base.telemetry.decode_tok_s:.2f} tok/s "
        f"({base.telemetry.decode_steps} steps, {base.telemetry.decode_time_ms:.1f} ms)\n"
        f"  Spec Suffix:  {spec.telemetry.decode_tok_s:.2f} tok/s "
        f"({spec.telemetry.decode_steps} steps, {spec.telemetry.decode_time_ms:.1f} ms)\n"
        f"  Mean accepted length tau: {spec.telemetry.mean_accepted_length:.2f} tok/step\n"
        f"  Drafted / Accepted: {spec.telemetry.spec_draft_tokens} / {spec.telemetry.spec_accepted_tokens}\n"
        f"  Measured decode speedup: {speedup:.2f}x"
    )
    assert spec.telemetry.spec_accepted_tokens > 0
    assert spec.telemetry.mean_accepted_length > 1.5
    assert speedup > 1.15, f"Expected real M5 Pro speedup > 1.15x on repetitive JSON copy, got {speedup:.2f}x"

    # 3. Also verify real Qwen3-0.6B works seamlessly with MLXShortlistMTPDrafter (V_draft=4096 vs 151936!)
    #    and DFlashBlockDrafter for 100.0% greedy bit-exactness!
    d_model = int(model.args.hidden_size)
    vocab_size = int(model.args.vocab_size)
    shortlist = list(range(4096))
    mtp_qwen = MLXShortlistMTPDrafter(
        MTPConfig(d_model=d_model, d_draft=256, n_heads=4, n_kv_heads=2, d_ff=512, vocab_shortlist_size=4096),
        shortlist,
        target_model=model,
    )
    mx.eval(mtp_qwen.parameters())
    base_short = autoregressive_generate(model, prompt_tokens, max_tokens=16, temp=0.0, eos_token_ids=eos_ids)
    spec_mtp = SpeculativeOrchestrator(
        model,
        neural_drafter=mtp_qwen,
        controller=RidgeAdaptiveController(max_k=4, initial_k=4, parallel_draft=False),
        max_spec_tokens=4,
        eos_token_ids=eos_ids,
    ).generate(prompt_tokens, max_tokens=16, temp=0.0)
    assert spec_mtp.tokens == base_short.tokens

    dflash_qwen = DFlashBlockDrafter(
        DFlashConfig(
            vocab_size=vocab_size,
            target_hidden_size=d_model,
            d_model=256,
            num_layers=4,
            n_heads=4,
            n_kv_heads=2,
            d_ff=512,
            max_block_size=8,
            num_taps=4,
            use_markov_head=True,
            markov_rank=128,
        ),
        target_model=model,
    )
    mx.eval(dflash_qwen.parameters())
    spec_dflash = SpeculativeOrchestrator(
        model,
        neural_drafter=dflash_qwen,
        controller=RidgeAdaptiveController(max_k=8, initial_k=8, parallel_draft=True),
        max_spec_tokens=8,
        eos_token_ids=eos_ids,
    ).generate(prompt_tokens, max_tokens=16, temp=0.0)
    assert spec_dflash.tokens == base_short.tokens
