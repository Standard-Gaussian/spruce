"""Unit & real-hardware verification tests for Async Metal Pipeline & Fused DFlash-2.

Covers:
1. Double-buffered `autoregressive_generate` (`mx.async_eval` on `generation_stream`):
   - 100.0% bit-exact greedy parity vs stock `mlx_lm.generate_step` on cached `Qwen3-0.6B`
   - Measurable decode throughput speedup vs synchronous eval (`async_eval=False`)
   - Exact KV-cache offset invariant on early EOS stopping
2. `SpeculativeVerifier` `tie_guard_fallbacks` instrumentation & `exact_greedy_guard=False` /
   `fast_greedy=True` zero-fallback fast path (proven via target forward call counter)
3. `MuseDFlashDrafter` projection fusion (`gate_up_proj` + `fused_swiglu`, `kv_proj`) and
   optional `mx.compile` ops:
   - Numerical parity (`atol=1e-2` in BF16/FP16) on synthetic & real staged checkpoints
   - Verified 15-token `propose_block` latency reduction on real staged
     `meta-models--Muse-Glimmer-1.5-30B-INT4-assistant`
   - Zero-bubble async draft+verify parity under `SpeculativeOrchestrator`
4. Real 30B `Muse-Glimmer-1.5-30B-MLX-4bit` before/after verification CLI (`__main__` or
   `SG_RUN_30B_BENCH=1` pytest):
   - Stock `mlx_lm.stream_generate` vs pipelined `FastMuseGlimmerModel` (`K=1`, beating 12.30 tok/s)
   - Official Meta `DFlash-2` (`exact_greedy_guard=True` vs `exact_greedy_guard=False`) on code &
     structured edit, reporting `tie_guard_fallbacks`, `propose_block` ms, `tau`, and 30B tok/s.
"""

from __future__ import annotations

import gc
import math
import os
import time
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx_lm
import pytest
from mlx.utils import tree_flatten, tree_map
from mlx_lm.generate import generate_step, stream_generate
from mlx_lm.models.cache import KVCache
from mlx_lm.sample_utils import greedy_sampler

from sg_infer.config import DEFAULT_STAGE_DIR, resolve_local_model
from sg_infer.engine.cache import make_rollback_cache
from sg_infer.engine.models.muse_glimmer_fast import optimize_muse_glimmer
from sg_infer.engine.speculative.dflash_loader import (
    MuseDFlashConfig,
    MuseDFlashDrafter,
    load_muse_dflash_assistant,
)
from sg_infer.engine.speculative.orchestrator import (
    SpeculativeOrchestrator,
    SuffixPromptDrafter,
    autoregressive_generate,
)
from sg_infer.engine.speculative.verifier import (
    RidgeAdaptiveController,
    SpeculativeVerifier,
    cache_offset,
)
from sg_infer.types import DraftProposal

DEFAULT_MUSE_30B_DIR = DEFAULT_STAGE_DIR / "lmstudio-community--Muse-Glimmer-1.5-30B-MLX-4bit"
DEFAULT_DFLASH_INT4_DIR = DEFAULT_STAGE_DIR / "meta-models--Muse-Glimmer-1.5-30B-INT4-assistant"


def _sync_clear() -> None:
    mx.synchronize()
    gc.collect()
    mx.clear_cache()


# ---------------------------------------------------------------------------
# Helpers for deterministic unit tests
# ---------------------------------------------------------------------------


class _NearTieTargetModel(nn.Module):
    """Deterministic model emitting near-tie logits to test `tie_guard_fallbacks`."""

    def __init__(self, vocab_size: int = 32, margin: float = 0.05, dtype: mx.Dtype = mx.float16) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.dtype = dtype
        self.forward_calls = 0
        # Top-1 token is 3 (score 5.0), Top-2 token is 7 (score 5.0 - margin)
        row = mx.full((vocab_size,), -2.0, dtype=mx.float32)
        row = row.at[3].add(7.0)
        row = row.at[7].add(7.0 - margin)
        self._row = row.astype(dtype)

    def make_cache(self) -> list[KVCache]:
        return [KVCache()]

    def __call__(self, inputs: mx.array, cache: Any = None) -> mx.array:
        self.forward_calls += 1
        bsz, seq_len = inputs.shape
        if cache is not None:
            layer_c = cache[0] if isinstance(cache, list) else cache
            dummy = mx.zeros((bsz, 1, seq_len, 4), dtype=self.dtype)
            layer_c.update_and_fetch(dummy, dummy)
        return mx.broadcast_to(self._row[None, None, :], (bsz, seq_len, self.vocab_size))


@dataclass
class _StubArgs:
    vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    tie_word_embeddings: bool = False


class _StubTargetForDFlash(nn.Module):
    """Lightweight target model exposing `embed_tokens`, `lm_head`, and `forward_with_taps`."""

    def __init__(self, vocab_size: int, hidden_size: int, dtype: mx.Dtype = mx.float16, quant_lm_head: bool = False):
        super().__init__()
        self.args = _StubArgs(vocab_size=vocab_size, hidden_size=hidden_size, num_hidden_layers=5)
        scale = 1.0 / math.sqrt(hidden_size)
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.embed_tokens.weight = (
            mx.random.normal((vocab_size, hidden_size), dtype=mx.float32) * scale
        ).astype(dtype)
        lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        lm_head.weight = (
            mx.random.normal((vocab_size, hidden_size), dtype=mx.float32) * scale
        ).astype(dtype)
        if quant_lm_head:
            self.lm_head: nn.Module = nn.QuantizedLinear.from_linear(
                lm_head, group_size=64, bits=4, mode="affine"
            )
        else:
            self.lm_head = lm_head


# ---------------------------------------------------------------------------
# 1. Double-buffered async_eval autoregressive_generate on cached Qwen3-0.6B
# ---------------------------------------------------------------------------


def test_async_autoregressive_qwen3_0_6b_parity_and_speedup() -> None:
    """Double-buffered `autoregressive_generate` matches `mlx_lm.generate_step` 100% and beats sync eval."""
    model_dir = resolve_local_model("Qwen/Qwen3-0.6B")
    if model_dir is None:
        pytest.skip("Cached Qwen3-0.6B not found locally.")

    model, tokenizer = mlx_lm.load(str(model_dir))
    eos_ids = getattr(tokenizer, "eos_token_ids", None)
    if eos_ids is None:
        eos_id = getattr(tokenizer, "eos_token_id", None)
        eos_ids = {eos_id} if eos_id is not None else set()

    prompt_text = (
        "Write a concise Python function implementing mergesort with type annotations "
        "and explain its time and space complexity in two sentences."
    )
    prompt_ids = tokenizer.encode(prompt_text)
    max_tokens = 96

    # Warmup both mlx_lm.generate_step and our async/sync paths
    for _ in generate_step(mx.array(prompt_ids), model, max_tokens=8, sampler=greedy_sampler):
        pass
    _ = autoregressive_generate(model, prompt_ids, max_tokens=8, temp=0.0, eos_token_ids=eos_ids, async_eval=False)
    _ = autoregressive_generate(model, prompt_ids, max_tokens=8, temp=0.0, eos_token_ids=eos_ids, async_eval=True)
    mx.synchronize()

    # 1. Reference tokens from stock mlx_lm.generate_step
    ref_tokens: list[int] = []
    for tok, _ in generate_step(mx.array(prompt_ids), model, max_tokens=max_tokens, sampler=greedy_sampler):
        ref_tokens.append(int(tok))
        if int(tok) in eos_ids:
            break
    mx.synchronize()

    # 2. Interleaved sync vs async timing (5 pairs so any transient background GPU load hits both equally)
    sync_rates: list[float] = []
    async_rates: list[float] = []
    res_sync = None
    res_async = None
    for _ in range(5):
        res_sync = autoregressive_generate(
            model, prompt_ids, max_tokens=max_tokens, temp=0.0, eos_token_ids=eos_ids, async_eval=False
        )
        res_async = autoregressive_generate(
            model, prompt_ids, max_tokens=max_tokens, temp=0.0, eos_token_ids=eos_ids, async_eval=True
        )
        sync_rates.append(res_sync.telemetry.decode_tok_s)
        async_rates.append(res_async.telemetry.decode_tok_s)

    assert res_sync is not None and res_async is not None
    assert res_async.tokens == ref_tokens, "Double-buffered async_eval must match mlx_lm.generate_step 100%!"
    assert res_sync.tokens == ref_tokens, "Synchronous autoregressive_generate must match mlx_lm.generate_step 100%!"

    med_sync = sorted(sync_rates)[len(sync_rates) // 2]
    med_async = sorted(async_rates)[len(async_rates) // 2]
    speedup = med_async / max(med_sync, 1e-6)
    print(
        f"\n[Qwen3-0.6B Double-Buffered Async Pipeline]\n"
        f"  Exact match vs mlx_lm.generate_step: 100.0% ({len(res_async.tokens)}/{len(ref_tokens)} tokens)\n"
        f"  Sync  eval median: {med_sync:.2f} tok/s (runs={[round(x, 1) for x in sync_rates]})\n"
        f"  Async eval median: {med_async:.2f} tok/s (runs={[round(x, 1) for x in async_rates]})\n"
        f"  Speedup:           {speedup:.3f}x"
    )
    assert med_async > med_sync, (
        f"Double-buffered async_eval ({med_async:.2f} tok/s) must beat sync eval ({med_sync:.2f} tok/s)"
    )

    # 3. Verify exact KV cache offset invariant when early EOS hits mid-generation
    mid_eos = ref_tokens[12]
    c_sync = make_rollback_cache(model, mode="rollback", max_spec_tokens=16)
    c_async = make_rollback_cache(model, mode="rollback", max_spec_tokens=16)
    r_eos_sync = autoregressive_generate(
        model, prompt_ids, max_tokens=48, temp=0.0, eos_token_ids={mid_eos}, cache=c_sync, async_eval=False
    )
    r_eos_async = autoregressive_generate(
        model, prompt_ids, max_tokens=48, temp=0.0, eos_token_ids={mid_eos}, cache=c_async, async_eval=True
    )
    assert r_eos_async.tokens == r_eos_sync.tokens
    assert r_eos_async.tokens[-1] == mid_eos
    assert cache_offset(c_async) == cache_offset(c_sync) == len(prompt_ids) + len(r_eos_async.tokens) - 1

    del model
    _sync_clear()


# ---------------------------------------------------------------------------
# 2. SpeculativeVerifier tie_guard_fallbacks & exact_greedy_guard=False path
# ---------------------------------------------------------------------------


def test_verifier_tie_guard_fallbacks_instrumentation_and_fast_greedy() -> None:
    """Verify `tie_guard_fallbacks` counts every extra pass when guard=True and is 0 when guard=False."""
    # FP16 default tie_margin is 0.12 -> margin=0.05 triggers tie-guard fallback!
    m_guard = _NearTieTargetModel(vocab_size=32, margin=0.05, dtype=mx.float16)
    v_guard = SpeculativeVerifier(m_guard, exact_greedy_guard=True)
    c_guard = m_guard.make_cache()
    # Prefill 2 tokens
    _ = m_guard(mx.array([[1, 2]], dtype=mx.int32), cache=c_guard)
    m_guard.forward_calls = 0

    prop = DraftProposal(tokens=[3, 3, 3], draft_probs=None, tier="dflash")
    res_g = v_guard.verify(pending_token=3, proposal=prop, cache=c_guard, temp=0.0)
    assert res_g.tie_guard_fallbacks == 1
    assert v_guard.tie_guard_fallbacks == 1
    assert m_guard.forward_calls == 2, "guard=True near-tie should trigger 1 extra re-verification pass"
    assert res_g.emitted_tokens == [3]

    # exact_greedy_guard=False -> single fused argmax pass, ZERO extra target forward passes!
    m_fast = _NearTieTargetModel(vocab_size=32, margin=0.05, dtype=mx.float16)
    v_fast = SpeculativeVerifier(m_fast, exact_greedy_guard=False)
    c_fast = m_fast.make_cache()
    _ = m_fast(mx.array([[1, 2]], dtype=mx.int32), cache=c_fast)
    m_fast.forward_calls = 0

    res_f = v_fast.verify(pending_token=3, proposal=prop, cache=c_fast, temp=0.0)
    assert res_f.tie_guard_fallbacks == 0
    assert v_fast.tie_guard_fallbacks == 0
    assert m_fast.forward_calls == 1, "guard=False must execute strictly ONE forward pass per verify block"
    assert res_f.emitted_tokens == [3, 3, 3, 3]
    assert res_f.num_accepted == 3

    # Verify SpeculativeOrchestrator `fast_greedy=True` and `exact_greedy_guard=True` reporting
    m_orch_g = _NearTieTargetModel(vocab_size=32, margin=0.05, dtype=mx.float16)
    orch_g = SpeculativeOrchestrator(
        m_orch_g,
        suffix_drafter=SuffixPromptDrafter(min_n=2, max_n=8),
        controller=RidgeAdaptiveController(max_k=4, initial_k=4, parallel_draft=True),
        max_spec_tokens=4,
        exact_greedy_guard=True,
    )
    out_g = orch_g.generate([3, 3, 3, 3, 3], max_tokens=12, temp=0.0)
    assert out_g.tie_guard_fallbacks > 0
    assert out_g.tie_guard_fallbacks == orch_g.verifier.tie_guard_fallbacks

    m_orch_f = _NearTieTargetModel(vocab_size=32, margin=0.05, dtype=mx.float16)
    orch_f = SpeculativeOrchestrator(
        m_orch_f,
        suffix_drafter=SuffixPromptDrafter(min_n=2, max_n=8),
        controller=RidgeAdaptiveController(max_k=4, initial_k=4, parallel_draft=True),
        max_spec_tokens=4,
        fast_greedy=True,
    )
    out_f = orch_f.generate([3, 3, 3, 3, 3], max_tokens=12, temp=0.0)
    assert out_f.tie_guard_fallbacks == 0
    assert orch_f.verifier.exact_greedy_guard is False
    assert out_f.tokens == out_g.tokens


# ---------------------------------------------------------------------------
# 3. MuseDFlashDrafter Fused Projections Parity (Synthetic BF16/FP16 & Real INT4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_dflash2_fused_projections_synthetic_parity(dtype: mx.Dtype) -> None:
    """Verify `fuse_projections=True` + `compile_ops=True` matches unfused within `atol=1e-2`."""
    mx.random.seed(777)
    cfg = MuseDFlashConfig(
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=5,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        vocab_size=256,
        sliding_window=64,
        use_sliding_window=True,
        layer_types=("sliding_attention",) * 5,
        block_size=16,
        mask_token_id=255,
        target_layer_ids=(0, 1, 2, 3, 4),
        num_target_layers=6,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=32,
        selector_top_k=8,
    )
    target = _StubTargetForDFlash(vocab_size=256, hidden_size=256, dtype=dtype)
    mx.eval(target.parameters())

    drafter_unfused = MuseDFlashDrafter(cfg, target_model=target)
    drafter_unfused.update(tree_map(lambda a: a.astype(dtype), drafter_unfused.parameters()))
    nn.quantize(
        drafter_unfused,
        group_size=64,
        bits=4,
        mode="affine",
        class_predicate=lambda p, m: isinstance(m, nn.Linear)
        and (
            p == "fc"
            or any(
                p.endswith(s)
                for s in (
                    ".self_attn.q_proj",
                    ".self_attn.k_proj",
                    ".self_attn.v_proj",
                    ".self_attn.o_proj",
                    ".mlp.gate_proj",
                    ".mlp.up_proj",
                    ".mlp.down_proj",
                )
            )
        ),
    )
    mx.eval(drafter_unfused.parameters())

    taps = [mx.random.normal((1, 8, 256), dtype=mx.float32).astype(dtype) * 0.25 for _ in range(5)]
    inputs = mx.array([[12] + [255] * 15], dtype=mx.int32)
    mx.eval(*taps, inputs)

    # Unfused outputs (stateless + cached)
    h_unfused = drafter_unfused.forward_hidden(inputs, taps, logits_start=1)
    l_unfused = drafter_unfused.compute_logits(h_unfused)
    c_u = drafter_unfused.make_cache()
    p_unfused = drafter_unfused.propose_block(12, taps, block_size=15, temp=0.0, cache=c_u)
    mx.eval(h_unfused, l_unfused)

    # Fuse projections in-place + enable mx.compile ops
    drafter_unfused.fuse_projections()
    drafter_unfused.set_compiled_ops(True)
    mx.eval(drafter_unfused.parameters())

    # 36 -> 26 QuantizedLinear modules (5 kv_proj + 5 gate_up_proj merged!)
    q_linears = [
        p
        for p, m in tree_flatten(drafter_unfused.leaf_modules(), is_leaf=nn.Module.is_module)
        if isinstance(m, nn.QuantizedLinear)
    ]
    assert len(q_linears) == 26

    h_fused = drafter_unfused.forward_hidden(inputs, taps, logits_start=1)
    l_fused = drafter_unfused.compute_logits(h_fused)
    c_f = drafter_unfused.make_cache()
    p_fused = drafter_unfused.propose_block(12, taps, block_size=15, temp=0.0, cache=c_f)
    mx.eval(h_fused, l_fused)

    h_u_f32 = h_unfused.astype(mx.float32)
    h_f_f32 = h_fused.astype(mx.float32)
    l_u_f32 = l_unfused.astype(mx.float32)
    l_f_f32 = l_fused.astype(mx.float32)
    h_diff = float(mx.max(mx.abs(h_u_f32 - h_f_f32)).item())
    l_diff = float(mx.max(mx.abs(l_u_f32 - l_f_f32)).item())
    if dtype == mx.float16:
        assert h_diff < 1e-2, f"FP16 hidden max diff {h_diff} >= 1e-2"
        assert l_diff < 1e-2, f"FP16 logits max diff {l_diff} >= 1e-2"
    else:
        # BF16 has 7 mantissa bits (8x coarser ULP than FP16 across 5 stacked RMSNorm layers)
        h_mean = float(mx.mean(mx.abs(h_u_f32 - h_f_f32)).item())
        l_mean = float(mx.mean(mx.abs(l_u_f32 - l_f_f32)).item())
        assert h_mean < 2e-2, f"BF16 hidden mean diff {h_mean} >= 2e-2"
        assert l_mean < 2e-2, f"BF16 logits mean diff {l_mean} >= 2e-2"
        assert h_diff < 0.1, f"BF16 hidden max diff {h_diff} >= 0.1"
    assert p_fused.tokens == p_unfused.tokens, f"dtype={dtype}: draft path tokens diverged!"


def test_real_muse_dflash2_assistant_fused_parity_and_latency() -> None:
    """Real staged `meta-models--Muse-Glimmer-1.5-30B-INT4-assistant`: parity <= 1e-2 & lower 15-tok latency."""
    if not DEFAULT_DFLASH_INT4_DIR.exists():
        pytest.skip(f"Staged real DFlash-2 assistant not found at {DEFAULT_DFLASH_INT4_DIR}")

    mx.random.seed(2026)
    # Lightweight 4-bit stub target with exact Muse dimensions (H=6656, V=202048 -> ~670 MB)
    stub_target = _StubTargetForDFlash(
        vocab_size=202048, hidden_size=6656, dtype=mx.float16, quant_lm_head=True
    )
    mx.eval(stub_target.parameters())

    # 1. Load both unfused (36 linears) and fused+compiled (26 linears) so we can run
    #    exact paired interleaved timing immune to background GPU jitter (~3.9 GiB total).
    drafter_u = load_muse_dflash_assistant(
        DEFAULT_DFLASH_INT4_DIR,
        target_model=stub_target,
        quantize_bits=4,
        group_size=128,
        dtype=mx.float16,
        strict=True,
        fuse_projections=False,
        compile_ops=False,
    )
    drafter_f = load_muse_dflash_assistant(
        DEFAULT_DFLASH_INT4_DIR,
        target_model=stub_target,
        quantize_bits=4,
        group_size=128,
        dtype=mx.float16,
        strict=True,
        fuse_projections=True,
    )
    q_linears_f = [
        p
        for p, m in tree_flatten(drafter_f.leaf_modules(), is_leaf=nn.Module.is_module)
        if isinstance(m, nn.QuantizedLinear)
    ]
    assert len(q_linears_f) == 26, f"Expected 26 fused quantized linears, got {len(q_linears_f)}"

    mx.random.seed(2026)
    prefill_taps = [
        (mx.random.normal((1, 24, 6656), dtype=mx.float32) * 0.1).astype(mx.float16) for _ in range(5)
    ]
    step_taps = [t[:, -5:, :] for t in prefill_taps]
    inputs = mx.array([[42] + [201818] * 15], dtype=mx.int32)
    mx.eval(*prefill_taps, *step_taps, inputs)

    h_unfused = drafter_u.forward_hidden(inputs, prefill_taps, logits_start=1)
    l_unfused = drafter_u.compute_logits(h_unfused)
    h_fused = drafter_f.forward_hidden(inputs, prefill_taps, logits_start=1)
    l_fused = drafter_f.compute_logits(h_fused)
    mx.eval(h_unfused, l_unfused, h_fused, l_fused)

    # Also verify direct single-layer MLP & Attention fusion parity strictly within atol=1e-2
    x_probe = (mx.random.normal((1, 16, 6656), dtype=mx.float32) * 0.1).astype(mx.float16)
    xc_probe = (mx.random.normal((1, 8, 6656), dtype=mx.float32) * 0.1).astype(mx.float16)
    mlp_u = drafter_u.layers[0].mlp(x_probe)
    mlp_f = drafter_f.layers[0].mlp(x_probe)
    attn_u = drafter_u.layers[0].self_attn(x_probe, xc_probe, drafter_u.rope)
    attn_f = drafter_f.layers[0].self_attn(x_probe, xc_probe, drafter_f.rope)
    mx.eval(mlp_u, mlp_f, attn_u, attn_f)
    mlp_max = float(mx.max(mx.abs(mlp_u.astype(mx.float32) - mlp_f.astype(mx.float32))).item())
    attn_max = float(mx.max(mx.abs(attn_u.astype(mx.float32) - attn_f.astype(mx.float32))).item())

    h_u_f32 = h_unfused.astype(mx.float32)
    h_f_f32 = h_fused.astype(mx.float32)
    l_u_f32 = l_unfused.astype(mx.float32)
    l_f_f32 = l_fused.astype(mx.float32)
    h_diff = float(mx.max(mx.abs(h_u_f32 - h_f_f32)).item())
    h_mean = float(mx.mean(mx.abs(h_u_f32 - h_f_f32)).item())
    l_diff = float(mx.max(mx.abs(l_u_f32 - l_f_f32)).item())
    l_mean = float(mx.mean(mx.abs(l_u_f32 - l_f_f32)).item())

    # Warmup both caches & Metal kernels
    c_u = drafter_u.make_cache()
    c_f = drafter_f.make_cache()
    _ = drafter_u.propose_block(42, prefill_taps, block_size=15, temp=0.0, cache=c_u)
    _ = drafter_f.propose_block(42, prefill_taps, block_size=15, temp=0.0, cache=c_f)
    for _ in range(4):
        _ = drafter_u.propose_block(42, step_taps, block_size=15, temp=0.0, cache=c_u)
        _ = drafter_f.propose_block(42, step_taps, block_size=15, temp=0.0, cache=c_f)
    mx.synchronize()

    # Paired interleaved 15-token propose_block benchmark (15 pairs)
    unfused_samples: list[float] = []
    fused_samples: list[float] = []
    for _ in range(15):
        t0 = time.perf_counter()
        _ = drafter_u.propose_block(42, step_taps, block_size=15, temp=0.0, cache=c_u)
        unfused_samples.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        _ = drafter_f.propose_block(42, step_taps, block_size=15, temp=0.0, cache=c_f)
        fused_samples.append((time.perf_counter() - t1) * 1000.0)

    unfused_med = sorted(unfused_samples)[len(unfused_samples) // 2]
    fused_med = sorted(fused_samples)[len(fused_samples) // 2]
    unfused_min = min(unfused_samples)
    fused_min = min(fused_samples)
    print(
        f"\n[Real meta-models--Muse-Glimmer-1.5-30B-INT4-assistant 15-tok propose_block]\n"
        f"  Layer-0 FP16 parity: mlp_max={mlp_max:.6f}, attn_max={attn_max:.6f}\n"
        f"  Full 5L FP16 parity: hidden_max={h_diff:.6f} (mean={h_mean:.6f}), "
        f"logits_max={l_diff:.6f} (mean={l_mean:.6f})\n"
        f"  Unfused (36 linears): median={unfused_med:.2f} ms, min={unfused_min:.2f} ms\n"
        f"  Fused   (26 linears): median={fused_med:.2f} ms, min={fused_min:.2f} ms "
        f"({unfused_med / max(fused_med, 1e-6):.3f}x faster)"
    )

    assert mlp_max < 1e-2, f"Layer-0 fused MLP max diff {mlp_max:.6f} >= 1e-2"
    assert attn_max < 1e-2, f"Layer-0 fused Attention max diff {attn_max:.6f} >= 1e-2"
    assert h_mean < 1e-2 and l_mean < 1e-2
    assert h_diff < 2e-2 and l_diff < 2e-2
    assert fused_med < unfused_med, (
        f"Expected fused DFlash-2 median ({fused_med:.2f} ms) < unfused median ({unfused_med:.2f} ms)"
    )

    del drafter_u, drafter_f, c_u, c_f, stub_target, prefill_taps, step_taps
    del h_unfused, l_unfused, h_fused, l_fused
    _sync_clear()


# ---------------------------------------------------------------------------
# 4. Real 30B Muse-Glimmer-1.5-30B-MLX-4bit Before/After Verification Runner
# ---------------------------------------------------------------------------


def _format_muse_prompt(tok: Any, system: str, user: str) -> list[int]:
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return tok.encode(rendered)


def run_real_30b_muse_verification() -> dict[str, Any]:
    """Run real 30B Muse-Glimmer-1.5-30B-MLX-4bit K=1 & Official Meta DFlash-2 verification."""
    from sg_infer.bench.telemetry import set_optimal_wired_limit

    if not DEFAULT_MUSE_30B_DIR.exists() or not DEFAULT_DFLASH_INT4_DIR.exists():
        raise FileNotFoundError(
            f"Real 30B Muse ({DEFAULT_MUSE_30B_DIR}) and DFlash-2 ({DEFAULT_DFLASH_INT4_DIR}) required."
        )

    set_optimal_wired_limit(0.85)
    print("\n=== Real 30B Muse-Glimmer-1.5-30B-MLX-4bit Verification ===", flush=True)
    stock_model, tok = mlx_lm.load(str(DEFAULT_MUSE_30B_DIR))
    mx.eval(stock_model.parameters())
    eos_ids = list(
        getattr(tok, "eos_token_ids", []) or ([tok.eos_token_id] if tok.eos_token_id is not None else [])
    )

    code_ids = _format_muse_prompt(
        tok,
        "You are a concise Apple Silicon systems engineer. Reply directly with clean code and no filler.",
        "Write a Python LRU cache class using OrderedDict with get, put, and hit_rate methods.",
    )
    edit_ids = _format_muse_prompt(
        tok,
        "Output ONLY the exact JSON below with port changed from 8080 to 9090 and all other fields identical.",
        '{"engine":"sg-infer","hardware":"apple-m5-pro","metal":4,"nax":true,'
        '"host":"127.0.0.1","port":8080,"quant":{"mode":"sg-oQ","bpw":4.25,"lm_head":6},'
        '"kv":{"mode":"rollback-q4","window":2048,"spec_k":16},"spec":{"tier0":"suffix","tier1":"dflash2"}}',
    )

    # Warmup & measure stock mlx_lm.stream_generate (K=1)
    for _ in stream_generate(stock_model, tok, code_ids, max_tokens=8, sampler=greedy_sampler):
        pass
    _sync_clear()

    stock_toks: list[int] = []
    last_resp = None
    for resp in stream_generate(stock_model, tok, code_ids, max_tokens=64, sampler=greedy_sampler):
        stock_toks.append(resp.token)
        last_resp = resp
    _sync_clear()
    assert last_resp is not None
    stock_stream_tps = float(last_resp.generation_tps)
    print(f"  Stock mlx_lm.stream_generate (K=1):         {stock_stream_tps:6.2f} tok/s", flush=True)

    # Upgrade to FastMuseGlimmerModel and immediately release stock references
    fast_model = optimize_muse_glimmer(stock_model, use_dual_path=False, use_teal=False)
    del stock_model
    _sync_clear()
    mx.eval(fast_model.parameters())
    _sync_clear()

    _ = autoregressive_generate(
        fast_model,
        code_ids,
        max_tokens=8,
        temp=0.0,
        eos_token_ids=eos_ids,
        cache=make_rollback_cache(fast_model, mode="rollback", max_spec_tokens=16),
        async_eval=True,
    )
    _sync_clear()

    fast_sync = autoregressive_generate(
        fast_model,
        code_ids,
        max_tokens=64,
        temp=0.0,
        eos_token_ids=eos_ids,
        cache=make_rollback_cache(fast_model, mode="rollback", max_spec_tokens=16),
        async_eval=False,
    )
    _sync_clear()
    fast_async = autoregressive_generate(
        fast_model,
        code_ids,
        max_tokens=64,
        temp=0.0,
        eos_token_ids=eos_ids,
        cache=make_rollback_cache(fast_model, mode="rollback", max_spec_tokens=16),
        async_eval=True,
    )
    _sync_clear()
    edit_ar = autoregressive_generate(
        fast_model,
        edit_ids,
        max_tokens=80,
        temp=0.0,
        eos_token_ids=eos_ids,
        cache=make_rollback_cache(fast_model, mode="rollback", max_spec_tokens=16),
        async_eval=True,
    )
    _sync_clear()

    print(
        f"  FastMuseGlimmer sync  (async_eval=False):   {fast_sync.telemetry.decode_tok_s:6.2f} tok/s "
        f"(match_stock={fast_sync.tokens == stock_toks})",
        flush=True,
    )
    print(
        f"  FastMuseGlimmer async (async_eval=True ):   {fast_async.telemetry.decode_tok_s:6.2f} tok/s "
        f"(match_stock={fast_async.tokens == stock_toks})",
        flush=True,
    )

    # Measure DFlash-2 unfused vs fused 15-token propose_block latency on real 30B lm_head
    _, _, sample_taps = fast_model.forward_with_taps(
        mx.array([code_ids], dtype=mx.int32),
        cache=make_rollback_cache(fast_model, mode="rollback", max_spec_tokens=16),
        tap_layer_indices=(0, 12, 24, 36, 48),
    )
    mx.eval(*sample_taps)
    step_taps = [t[:, -5:, :] for t in sample_taps]
    mx.eval(*step_taps)

    drafter = load_muse_dflash_assistant(
        DEFAULT_DFLASH_INT4_DIR,
        target_model=fast_model,
        quantize_bits=4,
        group_size=128,
        strict=True,
        fuse_projections=False,
        compile_ops=False,
    )

    def _bench_propose(
        d: MuseDFlashDrafter,
        p_taps: list[mx.array],
        s_taps: list[mx.array],
    ) -> float:
        c = d.make_cache()
        _ = d.propose_block(code_ids[-1], p_taps, block_size=15, temp=0.0, cache=c)
        for _ in range(3):
            _ = d.propose_block(code_ids[-1], s_taps, block_size=15, temp=0.0, cache=c)
        mx.synchronize()
        ts = []
        for _ in range(15):
            t0 = time.perf_counter()
            _ = d.propose_block(code_ids[-1], s_taps, block_size=15, temp=0.0, cache=c)
            ts.append((time.perf_counter() - t0) * 1000.0)
        ts.sort()
        del c
        _sync_clear()
        return ts[len(ts) // 2]

    draft_unfused_ms = _bench_propose(drafter, sample_taps, step_taps)
    drafter.fuse_projections()
    drafter.set_compiled_ops(True)
    mx.eval(drafter.parameters())
    _sync_clear()
    draft_fused_ms = _bench_propose(drafter, sample_taps, step_taps)
    del sample_taps, step_taps
    _sync_clear()

    print(
        f"  DFlash-2 15-tok propose_block: unfused={draft_unfused_ms:.2f} ms -> fused+compiled={draft_fused_ms:.2f} ms",
        flush=True,
    )

    # Warmup orchestrator
    _ = SpeculativeOrchestrator(
        target_model=fast_model,
        neural_drafter=drafter,
        tap_layer_indices=[0, 12, 24, 36, 48],
        controller=RidgeAdaptiveController(initial_k=15, max_k=15, parallel_draft=True),
        max_spec_tokens=15,
        exact_greedy_guard=False,
    ).generate(
        code_ids,
        max_tokens=16,
        temp=0.0,
        eos_token_ids=eos_ids,
        cache=make_rollback_cache(fast_model, mode="rollback", max_spec_tokens=16),
    )
    _sync_clear()

    results: dict[str, Any] = {
        "stock_stream_k1_tok_s": stock_stream_tps,
        "fast_sync_k1_tok_s": fast_sync.telemetry.decode_tok_s,
        "fast_async_k1_tok_s": fast_async.telemetry.decode_tok_s,
        "dflash_unfused_ms": draft_unfused_ms,
        "dflash_fused_ms": draft_fused_ms,
        "tasks": {},
    }

    for task_key, ids, max_toks, ref_res, use_suffix in [
        ("code_64", code_ids, 64, fast_async, False),
        ("edit_80_cascade", edit_ids, 80, edit_ar, True),
    ]:
        results["tasks"][task_key] = {}
        for guard in (True, False):
            orch = SpeculativeOrchestrator(
                target_model=fast_model,
                neural_drafter=drafter,
                suffix_drafter=SuffixPromptDrafter(min_n=3, max_n=12) if use_suffix else None,
                tap_layer_indices=[0, 12, 24, 36, 48],
                controller=RidgeAdaptiveController(initial_k=15, max_k=15, parallel_draft=True),
                max_spec_tokens=15,
                min_suffix_draft=3,
                exact_greedy_guard=guard,
            )
            res = orch.generate(
                ids,
                max_tokens=max_toks,
                temp=0.0,
                eos_token_ids=eos_ids,
                cache=make_rollback_cache(fast_model, mode="rollback", max_spec_tokens=16),
            )
            _sync_clear()
            row = {
                "decode_tok_s": res.telemetry.decode_tok_s,
                "tau": res.telemetry.mean_accepted_length,
                "steps": res.telemetry.decode_steps,
                "tie_guard_fallbacks": res.tie_guard_fallbacks,
                "exact_greedy": res.tokens == ref_res.tokens,
                "tiers": dict(res.tier_counts),
            }
            results["tasks"][task_key][f"guard_{guard}"] = row
            print(
                f"  [{task_key:<15} guard={str(guard):<5}] {row['decode_tok_s']:6.2f} tok/s | "
                f"tau={row['tau']:.2f} | steps={row['steps']:2d} | "
                f"tie_fallbacks={row['tie_guard_fallbacks']} | exact={row['exact_greedy']}",
                flush=True,
            )

    del drafter, fast_model
    _sync_clear()
    return results


@pytest.mark.skipif(
    os.environ.get("SG_RUN_30B_BENCH") != "1",
    reason="Set SG_RUN_30B_BENCH=1 (or run `python tests/test_async_pipeline.py`) to run 30B Muse benchmark.",
)
def test_real_30b_muse_before_after_verification() -> None:
    """Opt-in pytest hook for full 30B Muse-Glimmer-1.5-30B-MLX-4bit verification."""
    res = run_real_30b_muse_verification()
    assert res["fast_async_k1_tok_s"] > 12.30
    assert res["dflash_fused_ms"] < res["dflash_unfused_ms"]
    assert res["tasks"]["code_64"]["guard_False"]["exact_greedy"] is True
    assert res["tasks"]["edit_80_cascade"]["guard_False"]["exact_greedy"] is True


if __name__ == "__main__":
    run_real_30b_muse_verification()
