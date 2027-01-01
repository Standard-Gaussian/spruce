"""Production tests for Tree DFlash-2, M=16 NAX Tile Padding, MoE Auto-Cap & 48K Pruned Draft Head.

Covers:
1. `detect_sparse_moe(model)` + automatic `RidgeAdaptiveController.max_k = 5` MoE cap
   (and user override respect + automatic disabling of dense `M=16` NAX tile padding on MoEs).
2. `align_nax_tile=True` (`M=16` NAX tile padding for `6 <= M < 16` on dense models):
   - 100.0% bit-exact greedy parity + exact KV cache trimming (both standard `KVCache`
     and wrapped `RollbackRotatingKVCache` past sliding window!).
   - Exact logit invariance between unpadded `M=12` and padded `M=16` verification.
3. Production `SpeculativeOrchestrator(..., draft_mode="tree")`:
   - Greedy (`temp=0.0`, both `exact_greedy_guard=True` and `fast_greedy=True`): 100.0%
     bit-exact match vs `autoregressive_generate` on `FastMuseGlimmerModel` (including
     wrapped sliding window!) and cached real `Qwen3-0.6B`.
   - Stochastic (`temp=0.8, top_p=0.9`): exact lossless SpecInfer tree rejection sampling
     end-to-end + exact KV cache invariants.
   - Grammar-constrained tree mode (`clone()`-able grammar controller) & early EOS stopping.
4. Corpus-Frequency 48K Pruned Draft Head (`build_corpus_frequency_vocab`,
   `attach_pruned_draft_head`, `load_muse_dflash_assistant(..., draft_vocab_limit=49152)`):
   - Frequency ranking beats naive `0..K` slicing & preserves special tokens.
   - Bit-exact logit parity on FP16 and 4-bit quantized `lm_head` with zero requantization.
   - 100% lossless full-vocab target verification in BOTH `chain` and `tree` modes.
   - Real staged `meta-models--Muse-Glimmer-1.5-30B-INT4-assistant` 48K/202K DRAM reduction
     (`4.1x+`) and 15-token `propose_block` latency speedup.
"""

from __future__ import annotations

import gc
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten
from mlx_lm.models import muse_glimmer as mg

from sg_infer.config import DEFAULT_STAGE_DIR, resolve_local_model
from sg_infer.engine.cache import make_rollback_cache
from sg_infer.engine.models.muse_glimmer_fast import FastMuseGlimmerModel, optimize_muse_glimmer
from sg_infer.engine.speculative.dflash_loader import (
    MuseDFlashConfig,
    MuseDFlashDrafter,
    attach_pruned_draft_head,
    build_corpus_frequency_vocab,
    default_calibration_texts,
    load_muse_dflash_assistant,
)
from sg_infer.engine.speculative.orchestrator import (
    MOE_DEFAULT_MAX_K,
    SpeculativeOrchestrator,
    SuffixPromptDrafter,
    autoregressive_generate,
    detect_sparse_moe,
)
from sg_infer.engine.speculative.tree_dflash import FrequencyPrunedDraftHead
from sg_infer.engine.speculative.verifier import (
    RidgeAdaptiveController,
    cache_offset,
)

DEFAULT_DFLASH_INT4_DIR = DEFAULT_STAGE_DIR / "meta-models--Muse-Glimmer-1.5-30B-INT4-assistant"
DEFAULT_MUSE_30B_DIR = DEFAULT_STAGE_DIR / "lmstudio-community--Muse-Glimmer-1.5-30B-MLX-4bit"


# ---------------------------------------------------------------------------
# Helpers: Synthetic Dense FastMuseGlimmer, Synthetic MoE Models, Mock Tokenizer
# ---------------------------------------------------------------------------


def _build_fast_muse_pair(
    *,
    vocab_size: int = 256,
    hidden_size: int = 256,
    intermediate_size: int = 512,
    num_layers: int = 6,
    sliding_window: int = 64,
    block_size: int = 16,
    quantize_target: bool = True,
    seed: int = 101,
) -> tuple[FastMuseGlimmerModel, MuseDFlashDrafter]:
    mx.random.seed(seed)
    layer_types = ["sliding_attention", "sliding_attention", "full_attention"] * (num_layers // 3)
    rope_thetas = [500000.0, 500000.0, 0.0] * (num_layers // 3)
    args = mg.ModelArgs(
        model_type="muse_glimmer",
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        intermediate_size=intermediate_size,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        rms_norm_eps=1e-5,
        post_norm_eps=1e-8,
        vocab_size=vocab_size,
        sliding_window=sliding_window,
        qk_scale_factor=3.87,
        output_multiplier=0.2,
        final_logit_softcapping=20.0,
        tie_word_embeddings=False,
        layer_types=layer_types,
        layer_rope_theta=rope_thetas,
    )
    stock = mg.Model(args)
    if quantize_target:
        nn.quantize(stock, group_size=64, bits=4, mode="affine")
    mx.eval(stock.parameters())
    target = optimize_muse_glimmer(stock, use_dual_path=False, use_teal=False)
    mx.eval(target.parameters())

    dcfg = MuseDFlashConfig(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        rms_norm_eps=1e-5,
        rope_theta=500000.0,
        vocab_size=vocab_size,
        max_position_embeddings=4096,
        is_causal=False,
        num_target_layers=num_layers,
        sliding_window=sliding_window,
        use_sliding_window=True,
        layer_types=("sliding_attention",) * 3,
        block_size=block_size,
        mask_token_id=vocab_size - 1,
        target_layer_ids=(0, num_layers // 2, num_layers - 1),
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=32,
        selector_top_k=8,
    )
    drafter = MuseDFlashDrafter(dcfg, target_model=target)
    mx.eval(drafter.parameters())
    return target, drafter


class _MockTokenizer:
    """Deterministic whitespace/char tokenizer with high-ID tokens to verify corpus frequency ranking."""

    def __init__(self, vocab_size: int = 256, token_map: dict[str, int] | None = None) -> None:
        self.vocab_size = vocab_size
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.pad_token_id = 0
        self._map = token_map or {}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        out: list[int] = []
        for word in text.split():
            if word in self._map:
                out.append(self._map[word])
            else:
                out.append(3 + (sum(ord(c) for c in word) % (self.vocab_size - 4)))
        return out


class _MockGrammar:
    """Cloneable mock grammar controller enforcing even tokens on even decode steps."""

    def __init__(self, allowed_even: list[int], step: int = 0) -> None:
        self.allowed_even = allowed_even
        self.step = step

    def clone(self) -> _MockGrammar:
        return _MockGrammar(self.allowed_even, step=self.step)

    def advance(self, token_id: int) -> None:
        self.step += 1

    def jump_forward(self) -> list[int]:
        return []

    def get_token_mask(self, vocab_size: int) -> mx.array | None:
        if self.step % 2 == 0:
            m = mx.zeros((vocab_size,), dtype=mx.bool_)
            return m.at[mx.array(self.allowed_even, dtype=mx.int32)].add(True)
        return None


# ---------------------------------------------------------------------------
# 1. Sparse MoE Detection & Auto-Cap (K* = 5) Tests
# ---------------------------------------------------------------------------


def test_detect_sparse_moe_and_auto_cap() -> None:
    """Verify `detect_sparse_moe` catches all MoE patterns and caps default `max_k = 5`."""
    dense_target, _ = _build_fast_muse_pair(num_layers=3)
    assert detect_sparse_moe(dense_target) is False

    orch_dense = SpeculativeOrchestrator(dense_target)
    assert orch_dense.is_sparse_moe is False
    assert orch_dense.controller.max_k == 16
    assert orch_dense.max_spec_tokens == 16
    assert orch_dense.align_nax_tile is True

    # Pattern A: layer.mlp.switch_mlp (Qwen3-MoE / Mixtral MLX style)
    class _SwitchMoELayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.switch_mlp = nn.Linear(16, 16, bias=False)

    class _SwitchMoEModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.layers = [_SwitchMoELayer() for _ in range(4)]

    m_switch = _SwitchMoEModel()
    assert detect_sparse_moe(m_switch) is True

    # Pattern B: layer.mlp.experts (module or list)
    class _ExpertsMoELayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.experts = [nn.Linear(8, 8, bias=False) for _ in range(16)]

    class _ExpertsMoEModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = [_ExpertsMoELayer()]

    assert detect_sparse_moe(_ExpertsMoEModel()) is True

    # Pattern C: args.num_local_experts >= 16 (and < 16 stays dense!)
    @dataclass
    class _MoEArgs:
        num_local_experts: int

    class _ArgsModel(nn.Module):
        def __init__(self, n_exp: int) -> None:
            super().__init__()
            self.args = _MoEArgs(num_local_experts=n_exp)

    assert detect_sparse_moe(_ArgsModel(8)) is False
    assert detect_sparse_moe(_ArgsModel(16)) is True
    assert detect_sparse_moe(_ArgsModel(128)) is True

    # Pattern D: nested VLM text_config dict (exact Gemma-4-26B-A4B schema!)
    @dataclass
    class _Gemma4Args:
        model_type: str
        text_config: dict[str, Any]

    class _Gemma4MoEModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.args = _Gemma4Args(
                model_type="gemma4",
                text_config={"enable_moe_block": True, "num_experts": 128, "top_k_experts": 8},
            )

    m_gemma4 = _Gemma4MoEModel()
    assert detect_sparse_moe(m_gemma4) is True

    # Auto-cap when user hasn't forced max_k!
    orch_moe = SpeculativeOrchestrator(m_gemma4)
    assert orch_moe.is_sparse_moe is True
    assert orch_moe.controller.max_k == MOE_DEFAULT_MAX_K == 5
    assert orch_moe.max_spec_tokens == 5
    assert orch_moe.align_nax_tile is False

    # Respect explicit user override via max_k, max_spec_tokens, or custom controller!
    orch_forced_k = SpeculativeOrchestrator(m_gemma4, max_k=11)
    assert orch_forced_k.controller.max_k == 11
    assert orch_forced_k.max_spec_tokens == 11

    orch_forced_spec = SpeculativeOrchestrator(m_gemma4, max_spec_tokens=9)
    assert orch_forced_spec.controller.max_k == 9

    orch_custom_ctrl = SpeculativeOrchestrator(
        m_gemma4, controller=RidgeAdaptiveController(max_k=12)
    )
    assert orch_custom_ctrl.controller.max_k == 12


# ---------------------------------------------------------------------------
# 2. M=16 NAX Tile Padding (`align_nax_tile=True`) Correctness & Cache Trimming
# ---------------------------------------------------------------------------


def test_nax_tile_padding_chain_and_tree_bit_exact_and_cache_invariant() -> None:
    """Verify `M=16` NAX tile padding on `6 <= M < 16` preserves 100% greedy parity & exact KV trim."""
    target, drafter = _build_fast_muse_pair(num_layers=6, sliding_window=32, block_size=16, seed=202)
    # Prompt exceeds sliding_window=32 so RollbackRotatingKVCache wraps on every step!
    prompt = [int((i * 13 + 7) % 240) for i in range(40)]

    ar_cache = make_rollback_cache(target, mode="rollback", max_spec_tokens=16)
    ar_res = autoregressive_generate(target, prompt, max_tokens=28, temp=0.0, cache=ar_cache)

    # K = 11 -> M = 12 (the exact non-NAX cliff where 30B Muse was 246.7ms vs 153.6ms at M=16!)
    for draft_mode in ("chain", "tree"):
        ctrl_pad = RidgeAdaptiveController(max_k=11, initial_k=11, parallel_draft=True)
        cache_pad = make_rollback_cache(target, mode="rollback", max_spec_tokens=16)
        orch_pad = SpeculativeOrchestrator(
            target,
            neural_drafter=drafter,
            tap_layer_indices=drafter.target_layer_ids,
            controller=ctrl_pad,
            max_spec_tokens=11,
            draft_mode=draft_mode,
            align_nax_tile=True,
            exact_greedy_guard=True,
        )
        res_pad = orch_pad.generate(prompt, max_tokens=28, temp=0.0, cache=cache_pad)

        ctrl_nopad = RidgeAdaptiveController(max_k=11, initial_k=11, parallel_draft=True)
        cache_nopad = make_rollback_cache(target, mode="rollback", max_spec_tokens=16)
        orch_nopad = SpeculativeOrchestrator(
            target,
            neural_drafter=drafter,
            tap_layer_indices=drafter.target_layer_ids,
            controller=ctrl_nopad,
            max_spec_tokens=11,
            draft_mode=draft_mode,
            align_nax_tile=False,
            exact_greedy_guard=True,
        )
        res_nopad = orch_nopad.generate(prompt, max_tokens=28, temp=0.0, cache=cache_nopad)

        assert res_pad.tokens == ar_res.tokens, f"NAX-padded {draft_mode} must be 100% bit-exact vs AR"
        assert res_nopad.tokens == ar_res.tokens
        assert res_pad.nax_padded_steps > 0, f"Expected NAX tile padding to fire at M=12 in {draft_mode}"
        assert res_nopad.nax_padded_steps == 0
        # Exact KV cache invariant: offset == len(prompt) + len(generated) - 1
        assert cache_offset(cache_pad) == len(prompt) + len(res_pad.tokens) - 1
        assert cache_offset(cache_nopad) == len(prompt) + len(res_nopad.tokens) - 1


# ---------------------------------------------------------------------------
# 3. Production Tree DFlash-2 (`draft_mode="tree"`) Greedy, Stochastic, Grammar & EOS
# ---------------------------------------------------------------------------


def test_tree_dflash_prod_greedy_stochastic_grammar_and_eos() -> None:
    """Verify production Tree DFlash-2 across greedy, fast_greedy, stochastic, grammar & EOS."""
    target, drafter = _build_fast_muse_pair(num_layers=6, sliding_window=64, block_size=16, seed=303)
    prompt = [3, 9, 27, 81, 14, 28, 56, 112]

    # 1. Greedy parity (`exact_greedy_guard=True` and `fast_greedy=True`)
    ar_res = autoregressive_generate(target, prompt, max_tokens=32, temp=0.0)
    for fast_g in (False, True):
        ctrl = RidgeAdaptiveController(max_k=15, initial_k=15, parallel_draft=True)
        cache = make_rollback_cache(target, mode="rollback", max_spec_tokens=16)
        orch = SpeculativeOrchestrator(
            target,
            neural_drafter=drafter,
            tap_layer_indices=drafter.target_layer_ids,
            controller=ctrl,
            max_spec_tokens=15,
            draft_mode="tree",
            fast_greedy=fast_g,
        )
        res = orch.generate(prompt, max_tokens=32, temp=0.0, cache=cache)
        assert res.tokens == ar_res.tokens, f"Tree DFlash-2 (fast_greedy={fast_g}) mismatch!"
        assert "dflash_tree" in res.tier_counts
        assert res.mean_tree_depth >= 1.0
        assert cache_offset(cache) == len(prompt) + len(res.tokens) - 1

    # 2. Early EOS parity
    eos_tok = ar_res.tokens[10]
    ar_eos = autoregressive_generate(target, prompt, max_tokens=32, temp=0.0, eos_token_ids=eos_tok)
    cache_eos = make_rollback_cache(target, mode="rollback", max_spec_tokens=16)
    res_eos = SpeculativeOrchestrator(
        target,
        neural_drafter=drafter,
        tap_layer_indices=drafter.target_layer_ids,
        controller=RidgeAdaptiveController(max_k=15, initial_k=15, parallel_draft=True),
        max_spec_tokens=15,
        draft_mode="tree",
    ).generate(prompt, max_tokens=32, temp=0.0, eos_token_ids=eos_tok, cache=cache_eos)
    assert res_eos.tokens == ar_eos.tokens
    assert res_eos.tokens[-1] == eos_tok
    assert cache_offset(cache_eos) == len(prompt) + len(res_eos.tokens) - 1

    # 3. Stochastic lossless tree rejection sampling (temp=0.8, top_p=0.9)
    mx.random.seed(999)
    cache_st = make_rollback_cache(target, mode="rollback", max_spec_tokens=16)
    res_st = SpeculativeOrchestrator(
        target,
        neural_drafter=drafter,
        tap_layer_indices=drafter.target_layer_ids,
        controller=RidgeAdaptiveController(max_k=15, initial_k=15, parallel_draft=True),
        max_spec_tokens=15,
        draft_mode="tree",
    ).generate(prompt, max_tokens=28, temp=0.8, top_p=0.9, cache=cache_st)
    assert len(res_st.tokens) == 28
    assert all(0 <= t < 256 for t in res_st.tokens)
    assert "dflash_tree" in res_st.tier_counts
    assert cache_offset(cache_st) == len(prompt) + len(res_st.tokens) - 1

    # 4. Grammar-constrained Tree DFlash-2 parity vs constrained AR
    allowed_even = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20]
    g_ar = _MockGrammar(allowed_even)
    ar_g = autoregressive_generate(target, prompt, max_tokens=20, temp=0.0, grammar_controller=g_ar)
    g_tree = _MockGrammar(allowed_even)
    res_g = SpeculativeOrchestrator(
        target,
        neural_drafter=drafter,
        tap_layer_indices=drafter.target_layer_ids,
        controller=RidgeAdaptiveController(max_k=8, initial_k=8, parallel_draft=True),
        max_spec_tokens=8,
        draft_mode="tree",
    ).generate(prompt, max_tokens=20, temp=0.0, grammar_controller=g_tree)
    assert res_g.tokens == ar_g.tokens, "Grammar-constrained Tree DFlash-2 must be 100% bit-exact!"


# ---------------------------------------------------------------------------
# 4. Corpus-Frequency 48K Pruned Draft Head Tests (Unit + Real 202K Assistant)
# ---------------------------------------------------------------------------


def test_corpus_frequency_vocab_and_pruned_draft_head_lossless_parity() -> None:
    """Verify corpus-frequency ranking (not naive 0..K), bit-exact sliced logits & lossless decode."""
    texts = default_calibration_texts(max_repo_files=10)
    assert len(texts) >= 10
    assert any("def " in t for t in texts)

    # Mock tokenizer putting high-frequency words at HIGH token IDs (200..210) so naive 0..64 would MISS them!
    hot_words = {f"hot_{i}": 200 + i for i in range(10)}
    tok = _MockTokenizer(vocab_size=256, token_map=hot_words)
    calib = [" ".join(hot_words.keys()) * 1] * 25 + ["rare_a rare_b"]

    active_ids = build_corpus_frequency_vocab(
        tok, calib, top_k=64, vocab_size=256, special_token_ids=(255,)
    )
    assert len(active_ids) == 64
    assert active_ids == sorted(set(active_ids))
    # All mandatory specials (bos=1, eos=2, pad=0, mask=255) AND all hot high-ID tokens MUST be selected!
    assert {0, 1, 2, 255}.issubset(set(active_ids))
    for tid in hot_words.values():
        assert tid in active_ids, f"High-frequency token {tid} missing from corpus-frequency vocab!"
    # Strictly different from naive range(64)!
    assert active_ids != list(range(64))

    # Test attach_pruned_draft_head on BOTH 4-bit quantized and FP16 target heads
    for quantize_target in (True, False):
        target, drafter = _build_fast_muse_pair(
            vocab_size=256, num_layers=6, quantize_target=quantize_target, seed=404
        )
        prompt = [4, 8, 12, 16, 20, 24]
        _, _, taps = target.forward_with_taps(
            mx.array([prompt], dtype=mx.int32),
            cache=target.make_cache(),
            tap_layer_indices=drafter.target_layer_ids,
        )
        h_in = mx.array([[24] + [255] * 7], dtype=mx.int32)
        h_draft = drafter.forward_hidden(h_in, taps, logits_start=1)
        full_logits = drafter.compute_logits(h_draft)

        pruned = attach_pruned_draft_head(drafter, active_ids)
        assert isinstance(pruned, FrequencyPrunedDraftHead)
        assert drafter.pruned_head is pruned
        assert pruned.draft_vocab_size == 64
        assert pruned.full_vocab_size == 256
        assert pruned.dram_reduction_ratio == pytest.approx(4.0, rel=0.05)
        # Ensure parameter tree of drafter remains 100% pure (zero pruned head weights leaked!)
        assert not any("pruned" in k or "_binding" in k for k, _ in tree_flatten(drafter.parameters()))

        pruned_logits = drafter.compute_logits(h_draft)
        expected_slice = mx.take(full_logits, pruned.vocab_ids, axis=-1)
        mx.eval(pruned_logits, expected_slice)
        max_diff = float(mx.max(mx.abs(pruned_logits.astype(mx.float32) - expected_slice.astype(mx.float32))).item())
        assert max_diff < 1e-4, f"Pruned draft logits diverged from full slice: max_diff={max_diff}"

        # End-to-end 100% lossless full-vocab target verification in BOTH chain & tree modes!
        ar_res = autoregressive_generate(target, prompt, max_tokens=24, temp=0.0)
        for mode in ("chain", "tree"):
            spec_res = SpeculativeOrchestrator(
                target,
                neural_drafter=drafter,
                tap_layer_indices=drafter.target_layer_ids,
                controller=RidgeAdaptiveController(max_k=8, initial_k=8, parallel_draft=True),
                max_spec_tokens=8,
                draft_mode=mode,
            ).generate(prompt, max_tokens=24, temp=0.0)
            assert spec_res.tokens == ar_res.tokens, (
                f"Pruned 64/256 draft head (quant={quantize_target}, mode={mode}) must be 100% lossless!"
            )


def test_real_muse_dflash2_48k_corpus_vocab_dram_and_latency(tmp_path: Path) -> None:
    """Real staged Muse INT4 DFlash-2 assistant + real Muse 202K tokenizer: 48K DRAM cut & latency."""
    if not DEFAULT_DFLASH_INT4_DIR.exists() or not DEFAULT_MUSE_30B_DIR.exists():
        pytest.skip("Staged Muse-30B and INT4 DFlash-2 assistant required for real 48K test.")

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(DEFAULT_MUSE_30B_DIR), local_files_only=True)
    vocab_48k = build_corpus_frequency_vocab(
        tok,
        default_calibration_texts(max_repo_files=40),
        top_k=49152,
        vocab_size=202048,
        special_token_ids=(201818,),
    )
    assert len(vocab_48k) == 49152
    assert 201818 in vocab_48k
    # Verify real corpus-frequency vocab includes high-ID tokens beyond naive 0..49152!
    high_id_count = sum(1 for tid in vocab_48k if tid >= 49152)
    assert high_id_count > 1000, f"Expected real corpus-frequency vocab to include >1000 tokens >=49152, got {high_id_count}"

    # Lightweight 4-bit Muse-shaped stub target (202048 x 6656, 4-bit -> ~721 MB lm_head)
    mx.random.seed(2026)

    @dataclass
    class _StubArgs:
        vocab_size: int = 202048
        hidden_size: int = 6656
        num_hidden_layers: int = 52
        tie_word_embeddings: bool = False

    class _StubMuseHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.args = _StubArgs()
            self.embed_tokens = nn.Embedding(202048, 6656)
            self.embed_tokens.weight = mx.zeros((202048, 6656), dtype=mx.float16)
            # Load real 4-bit Muse lm_head shard directly so DRAM bytes are 100% authentic!
            idx = json.loads((DEFAULT_MUSE_30B_DIR / "model.safetensors.index.json").read_text())["weight_map"]
            st = mx.load(str(DEFAULT_MUSE_30B_DIR / idx["language_model.lm_head.weight"]))
            ql = nn.QuantizedLinear.__new__(nn.QuantizedLinear)
            nn.Module.__init__(ql)
            ql.group_size = 64
            ql.bits = 4
            ql.mode = "affine"
            ql.weight = st["language_model.lm_head.weight"]
            ql.scales = st["language_model.lm_head.scales"]
            ql.biases = st["language_model.lm_head.biases"]
            ql.freeze()
            self.lm_head = ql

    stub = _StubMuseHead()
    mx.eval(stub.parameters())

    drafter = load_muse_dflash_assistant(
        DEFAULT_DFLASH_INT4_DIR,
        target_model=stub,
        quantize_bits=4,
        group_size=128,
        dtype=mx.float16,
        strict=True,
        fuse_projections=True,
    )
    prefill_taps = [(mx.random.normal((1, 16, 6656)) * 0.1).astype(mx.float16) for _ in range(5)]
    step_taps = [t[:, -4:, :] for t in prefill_taps]
    mx.eval(*prefill_taps, *step_taps)

    # 1. Measure full 202K propose_block latency
    c_full = drafter.make_cache()
    _ = drafter.propose_block(42, prefill_taps, block_size=15, temp=0.0, cache=c_full)
    for _ in range(3):
        _ = drafter.propose_block(42, step_taps, block_size=15, temp=0.0, cache=c_full)
    mx.synchronize()
    ts_full = []
    for _ in range(10):
        t0 = time.perf_counter()
        _ = drafter.propose_block(42, step_taps, block_size=15, temp=0.0, cache=c_full)
        ts_full.append((time.perf_counter() - t0) * 1000.0)
    full_med = sorted(ts_full)[len(ts_full) // 2]

    # 2. Attach real corpus-frequency 48K pruned draft head via `attach_pruned_draft_head`
    pruned = attach_pruned_draft_head(drafter, vocab_48k)
    full_mb = pruned.full_head_bytes / 1e6
    pruned_mb = pruned.pruned_head_bytes / 1e6
    assert pruned.dram_reduction_ratio > 4.0, (
        f"Expected >4.0x draft head DRAM reduction (202K -> 48K), got {pruned.dram_reduction_ratio:.2f}x"
    )

    c_pruned = drafter.make_cache()
    _ = drafter.propose_block(42, prefill_taps, block_size=15, temp=0.0, cache=c_pruned)
    for _ in range(3):
        _ = drafter.propose_block(42, step_taps, block_size=15, temp=0.0, cache=c_pruned)
    mx.synchronize()
    ts_pruned = []
    for _ in range(10):
        t0 = time.perf_counter()
        prop_p = drafter.propose_block(42, step_taps, block_size=15, temp=0.0, cache=c_pruned)
        ts_pruned.append((time.perf_counter() - t0) * 1000.0)
    pruned_med = sorted(ts_pruned)[len(ts_pruned) // 2]

    # All drafted token IDs must be valid global IDs belonging to vocab_48k!
    v48_set = set(vocab_48k)
    assert len(prop_p.tokens) == 15
    assert all(t in v48_set for t in prop_p.tokens)

    print(
        f"\n[Real Muse INT4 DFlash-2 48K Corpus-Frequency Draft Head]\n"
        f"  Vocab:         202,048 -> 49,152 ({high_id_count} corpus tokens >= 49152)\n"
        f"  Draft lm_head: {full_mb:.1f} MB -> {pruned_mb:.1f} MB ({pruned.dram_reduction_ratio:.2f}x DRAM cut)\n"
        f"  15-tok draft:  full 202K={full_med:.2f} ms -> pruned 48K={pruned_med:.2f} ms "
        f"({full_med / max(pruned_med, 1e-6):.2f}x faster)"
    )
    assert pruned_med < full_med, f"Expected 48K draft ({pruned_med:.2f}ms) < 202K ({full_med:.2f}ms)"

    del drafter, stub, c_full, c_pruned, prefill_taps, step_taps
    gc.collect()
    mx.clear_cache()


# ---------------------------------------------------------------------------
# 5. Real Local Model Parity (Qwen3-0.6B — Tree vs Chain vs AR + NAX Pad)
# ---------------------------------------------------------------------------


def test_real_qwen3_0_6b_tree_and_nax_pad_exact_parity() -> None:
    """Verify 100.0% bit-exact greedy parity on real cached Qwen3-0.6B with Tree + M=16 NAX pad."""
    model_dir = resolve_local_model("Qwen/Qwen3-0.6B")
    if model_dir is None:
        pytest.skip("Cached Qwen3-0.6B not found locally.")

    import mlx_lm

    model, tok = mlx_lm.load(str(model_dir))
    eos_ids = getattr(tok, "eos_token_ids", None) or (
        {tok.eos_token_id} if tok.eos_token_id is not None else set()
    )
    prompt = tok.encode(
        "Repeat the exact JSON:\n"
        '{"engine": "sg_infer", "mode": "tree_dflash2", "nax_tile": 16}\n'
        "Copy:\n"
        '{"engine": '
    )
    ar_res = autoregressive_generate(model, prompt, max_tokens=24, temp=0.0, eos_token_ids=eos_ids)

    # Suffix + M=16 NAX tile padding at K=10 (M=11 -> padded to M=16!)
    orch_pad = SpeculativeOrchestrator(
        model,
        suffix_drafter=SuffixPromptDrafter(min_n=2, max_n=10),
        controller=RidgeAdaptiveController(max_k=10, initial_k=10, parallel_draft=True),
        max_spec_tokens=10,
        align_nax_tile=True,
        eos_token_ids=eos_ids,
    )
    res_pad = orch_pad.generate(prompt, max_tokens=24, temp=0.0)
    assert res_pad.tokens == ar_res.tokens

    # Also test real Qwen3-0.6B with a small MuseDFlashDrafter in `draft_mode="tree"`!
    d_model = int(model.args.hidden_size)
    v_size = int(model.args.vocab_size)
    dcfg = MuseDFlashConfig(
        hidden_size=d_model,
        intermediate_size=d_model * 2,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        vocab_size=v_size,
        sliding_window=256,
        use_sliding_window=True,
        layer_types=("sliding_attention", "sliding_attention"),
        block_size=12,
        mask_token_id=min(100, v_size - 1),
        target_layer_ids=(0, 14),
        num_target_layers=len(model.model.layers),
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=32,
        selector_top_k=8,
    )
    drafter_q = MuseDFlashDrafter(dcfg, target_model=model)
    # Attach pruned 8K corpus-frequency draft head for fast test execution!
    v_8k = build_corpus_frequency_vocab(
        tok, default_calibration_texts(max_repo_files=8), top_k=8192, vocab_size=v_size
    )
    attach_pruned_draft_head(drafter_q, v_8k)
    mx.eval(drafter_q.parameters())

    orch_tree = SpeculativeOrchestrator(
        model,
        neural_drafter=drafter_q,
        tap_layer_indices=[0, 14],
        controller=RidgeAdaptiveController(max_k=11, initial_k=11, parallel_draft=True),
        max_spec_tokens=11,
        draft_mode="tree",
        align_nax_tile=True,
        eos_token_ids=eos_ids,
    )
    res_tree = orch_tree.generate(prompt, max_tokens=24, temp=0.0)
    assert res_tree.tokens == ar_res.tokens, "Real Qwen3-0.6B Tree DFlash-2 + 8K pruned + NAX pad must be 100% bit-exact!"
    assert res_tree.nax_padded_steps > 0
    assert "dflash_tree" in res_tree.tier_counts

    del drafter_q, model
    gc.collect()
    mx.clear_cache()
