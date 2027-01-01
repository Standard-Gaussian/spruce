"""Comprehensive Unit & Live Apple Silicon M5 Pro Integration Tests for Bio-Inspired Inference.

Tests all 3 bio-inspired first-principles mechanisms in `sg_infer.engine.bio`:
1. V1 Lateral-Inhibition Predict-Before-Fetch & Lossless Self-Speculative Decoding:
   - Custom Metal 4 row-sparse (`metal_row_sparse_q4_gemv`, fused `metal_row_sparse_q4_swiglu`)
     and zero-atomic column-sparse (`metal_col_sparse_q4_gemv`) Q4 GEMV numerical exactness.
   - Single-dispatch Metal 4 V1 Histogram-WTA Top-K (`metal_wta_topk_select`) exactness.
   - Closed-form zero-backprop Reduced-Rank Ridge `LateralInhibitionGate` (`< 150 KB/layer`).
   - Live `Qwen3-0.6B` 100.000% bit-exact lossless self-speculative parity (`Zero extra weights`).
2. Cerebellar Motor Chunking (Sequitur / LZ78) & Predictive-Surprise System-1/System-2 Router:
   - Nevill-Manning & Witten (1997) `SequiturGrammar` digram-uniqueness & rule-utility invariants
     plus 100% lossless sequence reconstruction.
   - `LZ78PhraseTree` and `CerebellarChunkDrafter` Turn-1 proposals, `< 50 us` CPU latency,
     and strict `< 1 MB` JSON persistence (`save`/`load`).
   - Single-dispatch Metal 4 online-softmax `SurpriseSystem12Controller` exact Shannon entropy,
     top-2 probabilities/margin, surprisal, and dual-process routing.
   - Live `Qwen3-0.6B` `ForkOnlySystem2Escalator` (lookahead & sparse-to-dense precision escalation).
3. Hippocampal Sharp-Wave Engram KV Compaction:
   - `RollbackCacheProtocol` conformance, strict 3-zone bounds (BOS anchors, prefrontal working
     memory, bounded chronological episodic engrams), physical DRAM shrinkage, and O(1) rollback.
   - Predictive-surprise spike + synaptic-tagging local pooling preserving multi-token needles.
   - Live `Qwen3-0.6B` `engram_attention_observer` + compaction + `trim(n)` re-forward parity.
"""

from __future__ import annotations

import math
import random
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from sg_infer.config import resolve_local_model
from sg_infer.engine.bio import (
    CerebellarChunkDrafter,
    ForkOnlySystem2Escalator,
    HippocampalEngramKVCache,
    LateralInhibitionGate,
    LateralInhibitionSelfSpeculator,
    LZ78PhraseTree,
    RandomEvictionKVCache,
    RecencyOnlyKVCache,
    SequiturGrammar,
    SurpriseSystem12Controller,
    calibrate_lateral_inhibition_gate,
    calibrate_model_lateral_inhibition,
    engram_attention_observer,
    install_lateral_inhibition,
    make_hippocampal_cache,
    metal_col_sparse_q4_gemv,
    metal_row_sparse_q4_gemv,
    metal_row_sparse_q4_swiglu,
    metal_sparse_q4_mlp,
    metal_wta_topk_select,
    repack_down_proj_col_major,
    set_lateral_inhibition_mode,
)
from sg_infer.engine.bio.hippocampal_engram import (
    compute_prefill_surprisals,
    consolidate_hippocampal_caches,
)
from sg_infer.engine.speculative.suffix_drafter import SuffixPromptDrafter
from sg_infer.types import RollbackCacheProtocol


@pytest.fixture(scope="module")
def qwen3_06b_q4():
    """Load locally cached Qwen3-0.6B (FP16 -> 4-bit affine, <= 0.5 GiB RAM; zero downloads)."""
    mx.set_cache_limit(1024**3)
    path = resolve_local_model("Qwen/Qwen3-0.6B")
    if path is None:
        pytest.skip("Local cached Qwen/Qwen3-0.6B not found.")
    from mlx_lm import load as mlx_lm_load

    model, tokenizer = mlx_lm_load(str(path))
    model.set_dtype(mx.float16)
    nn.quantize(model, group_size=64, bits=4, mode="affine")
    mx.eval(model.parameters())
    yield model, tokenizer
    mx.clear_cache()


# ===========================================================================
# 1. Mechanism 1: V1 Lateral-Inhibition Metal 4 Kernels & Self-Speculation
# ===========================================================================


@pytest.mark.parametrize("group_size", [64, 128])
def test_metal_row_and_col_sparse_q4_gemv_exactness(group_size: int) -> None:
    """Verify numerical exactness of row-sparse GEMV, fused SwiGLU, and col-sparse GEMV."""
    mx.random.seed(101 + group_size)
    d_model, d_ff = 512, 1536
    x = mx.random.normal((1, 1, d_model)).astype(mx.float16) * 0.25
    w_g = mx.random.normal((d_ff, d_model)).astype(mx.float16) * 0.06
    w_u = mx.random.normal((d_ff, d_model)).astype(mx.float16) * 0.06
    w_d = mx.random.normal((d_model, d_ff)).astype(mx.float16) * 0.06

    g_q = mx.quantize(w_g, group_size=group_size, bits=4, mode="affine")
    u_q = mx.quantize(w_u, group_size=group_size, bits=4, mode="affine")
    dt_q = repack_down_proj_col_major(w_d, group_size=group_size, bits=4)

    k_active = 512
    idx_np = np.random.default_rng(7).choice(d_ff, size=k_active, replace=False)
    active_idx = mx.array(idx_np, dtype=mx.uint32)
    mx.eval(x, g_q, u_q, dt_q, active_idx)

    # Exact dequantized references
    wg_dq = mx.dequantize(*g_q, group_size=group_size, bits=4)
    wu_dq = mx.dequantize(*u_q, group_size=group_size, bits=4)
    wdt_dq = mx.dequantize(*dt_q, group_size=group_size, bits=4)

    x_1d = x.reshape(-1)
    g_ref = x_1d @ wg_dq[active_idx].T
    g_ker = metal_row_sparse_q4_gemv(x, *g_q, active_idx, group_size=group_size).reshape(-1)

    sw_ref = nn.silu(g_ref) * (x_1d @ wu_dq[active_idx].T)
    sw_ker = metal_row_sparse_q4_swiglu(x, *g_q, *u_q, active_idx, group_size=group_size).reshape(-1)

    d_ref = (sw_ref @ wdt_dq[active_idx]) * 1.15
    d_ker = metal_col_sparse_q4_gemv(
        sw_ker, *dt_q, active_idx, group_size=group_size, output_scale=1.15
    ).reshape(-1)

    mlp_ker = metal_sparse_q4_mlp(
        x, g_q, u_q, dt_q, active_idx, group_size=group_size, output_scale=1.15
    ).reshape(-1)
    mx.eval(g_ref, g_ker, sw_ref, sw_ker, d_ref, d_ker, mlp_ker)

    assert float(mx.max(mx.abs(g_ref - g_ker)).item()) < 5e-3
    assert float(mx.max(mx.abs(sw_ref - sw_ker)).item()) < 5e-3
    assert float(mx.max(mx.abs(d_ref - d_ker)).item()) < 5e-3
    assert float(mx.max(mx.abs(d_ref - mlp_ker)).item()) < 5e-3

    # Edge case: k_active = 0 returns exact empty/zeros cleanly
    empty_idx = mx.zeros((0,), dtype=mx.uint32)
    z_row = metal_row_sparse_q4_gemv(x, *g_q, empty_idx, group_size=group_size)
    z_col = metal_col_sparse_q4_gemv(z_row, *dt_q, empty_idx, group_size=group_size)
    mx.eval(z_row, z_col)
    assert z_row.shape == (1, 1, 0)
    assert z_col.shape == (1, 1, d_model) and float(mx.max(mx.abs(z_col)).item()) == 0.0


def test_metal_wta_topk_select_exactness() -> None:
    """Verify Metal 4 V1 Histogram-WTA Top-K returns exact K unique winners with >98% recall."""
    mx.random.seed(2026)
    for n, k in [(9728, 3404), (18944, 6630), (1024, 256)]:
        scores = mx.random.normal((n,)).astype(mx.float16) * 2.0
        mx.eval(scores)
        wta_idx = metal_wta_topk_select(scores, k)
        ref_idx = mx.argpartition(-scores, kth=k - 1)[:k].astype(mx.uint32)
        mx.eval(wta_idx, ref_idx)

        assert wta_idx.shape == (k,) and wta_idx.dtype == mx.uint32
        wta_set = set(wta_idx.tolist())
        ref_set = set(ref_idx.tolist())
        assert len(wta_set) == k, "WTA indices must be unique"
        assert min(wta_set) >= 0 and max(wta_set) < n
        overlap = len(wta_set & ref_set) / k
        assert overlap >= 0.98, f"Expected >=98% top-k overlap, got {overlap*100:.2f}%"


def test_lateral_inhibition_gate_calibration_and_l2_footprint() -> None:
    """Verify closed-form Reduced-Rank Ridge gate beats static pruning and fits <150 KB/layer."""
    rng = np.random.default_rng(99)
    t_tr, t_ev, d_model, d_ff = 256, 64, 2560, 9728
    # Synthetic structured activations with low-rank contextual correlation
    z_tr = rng.standard_normal((t_tr, 16)).astype(np.float32)
    z_ev = rng.standard_normal((t_ev, 16)).astype(np.float32)
    basis_x = rng.standard_normal((16, d_model)).astype(np.float32) * 0.1
    basis_h = rng.standard_normal((16, d_ff)).astype(np.float32) * 0.5
    x_tr = z_tr @ basis_x + rng.standard_normal((t_tr, d_model)).astype(np.float32) * 0.02
    x_ev = z_ev @ basis_x + rng.standard_normal((t_ev, d_model)).astype(np.float32) * 0.02
    h_tr = np.maximum(0.0, z_tr @ basis_h + 0.2)
    h_ev = np.maximum(0.0, z_ev @ basis_h + 0.2)

    gate, stats = calibrate_lateral_inhibition_gate(
        x_tr,
        h_tr,
        rank=16,
        quantize_v=True,
        quantize_u=True,
        target_keep_ratio=0.35,
    )
    assert isinstance(gate, LateralInhibitionGate)
    assert stats["gate_kb"] < 150.0, f"Expected <150 KB/layer L2 gate, got {stats['gate_kb']:.1f} KB"
    assert stats["cal_energy_capture"] > 0.85

    # Evaluate on held-out tokens: contextual gate must vastly outperform static mean
    s_ev = np.array(gate.score(mx.array(x_ev, dtype=mx.float16)).astype(mx.float32))
    k_act = int(0.35 * d_ff)
    idx_p = np.argpartition(-s_ev, kth=k_act - 1, axis=1)[:, :k_act]
    idx_static = np.argpartition(-h_tr.mean(axis=0), kth=k_act - 1)[:k_act]
    tot_e = np.sum(h_ev**2, axis=1) + 1e-12
    e_pred = float(np.mean(np.sum(np.take_along_axis(h_ev, idx_p, axis=1) ** 2, axis=1) / tot_e))
    e_stat = float(np.mean(np.sum(h_ev[:, idx_static] ** 2, axis=1) / tot_e))
    assert e_pred > e_stat + 0.15, f"Contextual gate ({e_pred:.3f}) should beat static ({e_stat:.3f})"

    sel = gate.select_active(mx.array(x_ev[0], dtype=mx.float16), k_act)
    mx.eval(sel)
    assert sel.shape == (k_act,) and sel.dtype == mx.uint32


def test_lateral_inhibition_self_speculator_bit_exact_live(qwen3_06b_q4) -> None:
    """Live Qwen3-0.6B test proving 100.000% bit-exact lossless self-speculative parity."""
    model, tok = qwen3_06b_q4
    cal_texts = [
        "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target: return mid\n        elif arr[mid] < target: lo = mid + 1\n        else: hi = mid - 1\n    return -1\n" * 4,
        "Apple Silicon unified memory lets GPU and CPU share DRAM without PCIe copies. SwiGLU MLPs are sparse.\n" * 6,
    ]
    gates, cal_res = calibrate_model_lateral_inhibition(
        model, tok, cal_texts, rank=16, quantize_v=True, quantize_u=True, max_tokens_per_text=128
    )
    assert cal_res.num_layers == 28
    assert cal_res.calibration_time_s < 5.0
    assert cal_res.per_layer_gate_kb < 80.0

    installed = install_lateral_inhibition(
        model, gates, keep_ratio=0.40, sparse_enabled=False, keep_original_down=False
    )
    assert len(installed) == 28
    assert all(m.down_proj is None for m in installed), "Zero duplicate down_proj weights allowed!"

    prompt_ids = tok.encode("Write a Python function to reverse a linked list:\n\n```python\n")
    spec = LateralInhibitionSelfSpeculator(model, keep_ratio=0.45, draft_k=3)
    ar_toks, _, _ = spec.generate_exact_ar(prompt_ids, max_tokens=40)
    res = spec.generate(prompt_ids, max_tokens=40)

    assert res.tokens == ar_toks, "Lossless self-speculation MUST be 100.000% bit-exact!"
    assert res.generated_tokens == 40
    assert res.total_drafted > 0 and 0.0 <= res.acceptance_rate <= 1.0
    assert res.mean_accepted_length_tau >= 1.0
    set_lateral_inhibition_mode(model, enabled=False)


# ===========================================================================
# 2. Mechanism 2: Cerebellar Motor Chunking + Surprise System-1/System-2
# ===========================================================================


def test_sequitur_grammar_invariants_and_lossless_reconstruction() -> None:
    """Verify Sequitur digram uniqueness, rule utility (>=2), and 100% lossless expansion."""
    rng = random.Random(1997)
    for _ in range(25):
        vocab = rng.choice([3, 6, 12, 24])
        length = rng.randint(25, 250)
        seq = [rng.randint(0, vocab - 1) for _ in range(length)]
        sg = SequiturGrammar(max_rules=5000)
        sg.feed(seq)
        ok, msg = sg.verify_invariants()
        assert ok, f"Sequitur invariant violated: {msg}"
        recon = list(sg.expand_rule(0, _max_len=length + 10))
        assert recon == seq, "Rule 0 expansion must losslessly reconstruct input stream!"

    # Structured repeating motor program must yield hierarchical chunks
    motif = [10, 20, 30, 40, 50]
    stream = motif * 5 + [99, 88, 77, 99, 88, 77] + motif * 2
    sg2 = SequiturGrammar()
    sg2.feed(stream)
    ok2, msg2 = sg2.verify_invariants()
    assert ok2, msg2
    chunks = sg2.extract_chunks(min_len=3, max_len=16, min_count=2)
    assert len(chunks) > 0
    assert any(tuple(motif) == c or set(motif).issubset(set(c)) for c, _ in chunks)


def test_lz78_phrase_tree_and_cerebellar_chunk_persistence(tmp_path: Path) -> None:
    """Verify LZ78, Cerebellar Turn-1 proposals (<50 us), and strict <1 MB JSON save/load."""
    lz = LZ78PhraseTree()
    repeated = [1, 2, 3, 4, 5, 6] * 12
    lz.feed(repeated)
    phrases = lz.extract_phrases(min_len=3, min_count=2)
    assert len(phrases) > 0

    # Consolidate real sg_infer python files into CerebellarChunkDrafter (simple byte-level tokenizer)
    repo = Path(__file__).resolve().parents[1] / "sg_infer"
    py_files = [repo / "config.py", repo / "types.py", repo / "engine/speculative/suffix_drafter.py"]
    seqs = [list(p.read_bytes()[:4000]) for p in py_files if p.exists()]

    drafter = CerebellarChunkDrafter(min_ctx=2, max_ctx=8, max_chunk_len=16)
    stats = drafter.consolidate_sequences(seqs)
    assert stats["sequitur_rules"] > 0 and stats["lz78_phrases"] > 0
    assert drafter.num_motor_entries > 0

    # Save & reload strict < 1 MB JSON (prunes gracefully if raw table > 950 KB, then exact round-trip!)
    save_path = tmp_path / "cerebellar_motor.json"
    n_bytes = drafter.save(save_path, max_json_bytes=950_000)
    assert 0 < n_bytes < 1_000_000, f"JSON size must be < 1 MB, got {n_bytes} bytes"
    loaded = CerebellarChunkDrafter.load(save_path)
    assert 0 < loaded.num_motor_entries <= drafter.num_motor_entries
    save_path2 = tmp_path / "cerebellar_motor_rt.json"
    loaded.save(save_path2, max_json_bytes=950_000)
    loaded2 = CerebellarChunkDrafter.load(save_path2)
    assert loaded2.num_motor_entries == loaded.num_motor_entries

    # Turn-1 brand-new prompt test: context has a recurring idiom (`from __future__ import `)
    # that is NOT repeated inside the prompt itself -> SuffixPromptDrafter gets 0, Cerebellar hits!
    prompt_bytes = list(b"from __future__ ")
    suf = SuffixPromptDrafter(min_n=2, max_n=8)
    suf.seed(prompt_bytes)
    loaded.seed(prompt_bytes)

    suf_prop = suf.propose(prompt_bytes, max_draft=12)
    cer_prop = loaded.propose(prompt_bytes, max_draft=12)
    assert len(suf_prop.tokens) == 0, "Single-prompt suffix cannot match unseen Turn-1 continuation"
    assert len(cer_prop.tokens) > 0, "Persistent CerebellarChunkDrafter MUST fire on Turn 1!"
    assert bytes(cer_prop.tokens).startswith(b"import"), f"Expected 'import...', got {bytes(cer_prop.tokens)!r}"

    # Verify CPU lookup latency is strictly < 50 us median!
    times_us = []
    for _ in range(200):
        t0 = time.perf_counter()
        _ = loaded.propose(prompt_bytes, max_draft=12)
        times_us.append((time.perf_counter() - t0) * 1e6)
    assert float(np.median(times_us)) < 50.0, f"Expected <50 us propose(), got {np.median(times_us):.1f} us"


def test_surprise_system12_metal4_kernel_exactness_and_routing() -> None:
    """Verify single-dispatch Metal 4 online-softmax Surprise kernel vs FP32 exact reference."""
    mx.random.seed(777)
    ctrl = SurpriseSystem12Controller(
        system1_p1_min=0.80,
        system1_entropy_max=1.0,
        fork_p1_max=0.55,
        fork_margin_max=0.15,
    )

    # Case 1: Sharp System-1 distribution (p1 > 0.90, low entropy)
    v = 32768
    z_s1 = mx.random.normal((v,)).astype(mx.float16) * 1.5
    z_s1 = z_s1.at[1234].add(20.0)
    mx.eval(z_s1)
    m_s1 = ctrl.compute_step_metrics(z_s1)

    lf = z_s1.astype(mx.float32)
    lse = float(mx.logsumexp(lf).item())
    pr = mx.softmax(lf)
    h_ref = float(-mx.sum(pr * (lf - lse)).item())
    p_np = np.array(pr)
    order = np.argsort(-p_np)

    assert m_s1.top1_id == int(order[0]) == 1234
    assert m_s1.top2_id == int(order[1])
    assert abs(m_s1.entropy_nats - h_ref) < 1e-4
    assert abs(m_s1.entropy_bits - h_ref / math.log(2.0)) < 1e-4
    assert abs(m_s1.p1 - float(p_np[order[0]])) < 1e-5
    assert abs(m_s1.p2 - float(p_np[order[1]])) < 1e-5
    assert abs(m_s1.margin - (m_s1.p1 - m_s1.p2)) < 1e-6
    assert m_s1.regime == "system1"

    # Case 2: Ambiguous System-2 decision fork (two nearly equal peaks -> margin < 0.15!)
    z_s2 = mx.random.normal((v,)).astype(mx.float16) * 1.0
    z_s2 = z_s2.at[50].add(18.0).at[99].add(17.95)
    mx.eval(z_s2)
    m_s2 = ctrl.compute_step_metrics(z_s2, realized_token=99)
    assert m_s2.top1_id == 50 and m_s2.top2_id == 99
    assert m_s2.margin < 0.15
    assert m_s2.regime == "system2"
    # Verify realized surprisal of non-top1 token 99 equals -log(p2)!
    assert abs(m_s2.surprisal_nats - (-math.log(max(m_s2.p2, 1e-12)))) < 1e-3


def test_fork_only_system2_escalation_live(qwen3_06b_q4) -> None:
    """Live Qwen3-0.6B test exercising Fork-Only System-2 lookahead & precision escalation."""
    model, tok = qwen3_06b_q4
    set_lateral_inhibition_mode(model, enabled=False)
    ctrl = SurpriseSystem12Controller()
    esc = ForkOnlySystem2Escalator(model, ctrl)

    pids = tok.encode("Solve step by step: What is 17 * 24? Let's compute:")
    res_la = esc.run_fork_lookahead(pids, max_tokens=24, lookahead_steps=2)
    assert res_la.total_tokens == 24
    assert 0.0 <= res_la.escalation_rate <= 1.0
    assert res_la.mlp_compute_fraction <= 1.0
    assert len(res_la.trace) == 24

    # Also test sparse-to-dense precision escalation (requires LateralInhibitionMLP installed)
    res_sp = esc.run_sparse_precision_escalation(pids, max_tokens=20, sparse_keep_ratio=0.50)
    assert res_sp.total_tokens == 20
    assert len(res_sp.trace) == 20
    set_lateral_inhibition_mode(model, enabled=False)


# ===========================================================================
# 3. Mechanism 3: Hippocampal Sharp-Wave Engram KV Compaction
# ===========================================================================


def test_hippocampal_engram_kv_cache_bounds_and_rollback() -> None:
    """Verify 3-zone bounds, chronological order, DRAM reduction, mask offset, and O(1) trim."""
    mx.random.seed(303)
    cache = HippocampalEngramKVCache(max_total_tokens=64, n_sinks=4, recent_window=16)
    assert isinstance(cache, RollbackCacheProtocol)
    assert cache.is_trimmable() is True
    assert cache.empty() is True
    assert cache.size() == 0

    # Prefill 256 tokens
    k = mx.random.normal((1, 4, 256, 64)).astype(mx.float16)
    v = mx.random.normal((1, 4, 256, 64)).astype(mx.float16)
    k_out, v_out = cache.update_and_fetch(k, v)
    assert k_out.shape == (1, 4, 256, 64) and v_out.shape == (1, 4, 256, 64)
    assert cache.offset == 256 and cache.size() == 256
    bytes_before = cache.nbytes

    evicted = cache.consolidate()
    assert evicted == 192
    assert cache.size() == 64, "Physical KV length MUST be strictly bounded to max_total_tokens!"
    assert cache.offset == 256, "Logical RoPE offset MUST stay monotonic!"
    assert cache.nbytes < bytes_before * 0.30, "Physical KV DRAM must shrink proportionally!"

    # Verify strict 3-zone invariants & chronological order
    lp = cache._logical_pos.tolist()
    assert lp == sorted(lp), "Episodic engram positions MUST preserve strict chronological order!"
    assert lp[:4] == [0, 1, 2, 3], "Perceptual BOS sinks must be pinned!"
    assert lp[-16:] == list(range(240, 256)), "Prefrontal working memory tail must be exact!"

    # Verify make_mask uses PHYSICAL length (64), NOT logical offset (256)
    m_dec = cache.make_mask(1)
    assert m_dec is None
    m_chunk = cache.make_mask(8)
    assert m_chunk.shape == (8, 64 + 8)

    # Verify O(1) rollback trim
    for _ in range(5):
        cache.update_and_fetch(
            mx.random.normal((1, 4, 1, 64)).astype(mx.float16),
            mx.random.normal((1, 4, 1, 64)).astype(mx.float16),
        )
    assert cache.size() == 69 and cache.offset == 261
    trimmed = cache.trim(5)
    assert trimmed == 5 and cache.size() == 64 and cache.offset == 256

    # Verify baseline ablation caches respect identical budget
    for cls in (RecencyOnlyKVCache, RandomEvictionKVCache):
        bc = cls(max_total_tokens=64, n_sinks=4)
        bc.update_and_fetch(k, v)
        bc.consolidate()
        assert bc.size() == 64 and bc.offset == 256


def test_hippocampal_engram_surprise_and_synaptic_pooling() -> None:
    """Verify high-surprise needle spike + synaptic-tagging window survives 25% compaction intact."""
    mx.random.seed(505)
    L = 400
    cache = HippocampalEngramKVCache(
        max_total_tokens=100,  # 25% budget
        n_sinks=4,
        recent_window=32,
        w_attn=0.0,
        w_surprise=0.90,
        w_novelty=0.10,
        pool_kernel=9,
    )
    k = mx.random.normal((1, 4, L, 64)).astype(mx.float16)
    v = mx.random.normal((1, 4, L, 64)).astype(mx.float16)
    cache.update_and_fetch(k, v)

    # Background has low uniform surprise ~1.0; needle at positions [150..154] has surprise spike ~12.0!
    surp = np.full((L,), 1.0, dtype=np.float32)
    surp[152] = 12.0  # Single peak at center of needle
    cache.inject_surprise(surp)
    cache.consolidate()

    kept = set(cache._logical_pos.tolist())
    assert cache.size() == 100
    # Synaptic-tagging local pooling (kernel=9 -> radius=4) must keep the entire needle span [149..155]!
    for pos in range(149, 156):
        assert pos in kept, f"Expected needle neighbor pos {pos} to be preserved via synaptic tagging!"


def test_hippocampal_engram_live_qwen3_06b_retrieval_and_trim(qwen3_06b_q4) -> None:
    """Live Qwen3-0.6B test: observer + surprise compaction + strict KV savings + trim parity."""
    model, tok = qwen3_06b_q4
    set_lateral_inhibition_mode(model, enabled=False)

    filler = (
        "Unified memory architectures streamline neural network execution on Apple Silicon by "
        "eliminating redundant host-to-device memory copies across compute units. "
    )
    text = (
        "Archive log:\n"
        + (filler * 6)
        + "\nCRITICAL PASSKEY: Vault-Alpha code is 519273.\n"
        + (filler * 8)
        + "\nQuestion: What is the 6-digit Vault-Alpha code? Code:"
    )
    ids = tok.encode(text)
    budget = max(48, int(0.25 * len(ids)))
    caches = make_hippocampal_cache(
        model,
        max_total_tokens=budget,
        mode="hippocampal",
        n_sinks=4,
        recent_window=32,
        pool_kernel=9,
    )

    inp = mx.array([ids], dtype=mx.int32)
    with engram_attention_observer(obs_window=24, track_decode=False):
        logits = model(inp, cache=caches)
        mx.eval(logits)
    surp = compute_prefill_surprisals(logits, inp)
    summary = consolidate_hippocampal_caches(caches, surprisals=surp)

    assert summary["mean_physical_tokens"] <= budget
    assert all(c.offset == len(ids) and c.size() <= budget for c in caches)
    assert all(c._has_attn_signal and c._has_surprise_signal for c in caches)

    # Verify O(1) trim + re-forward bit-for-bit logit parity on compacted cache!
    step_toks = mx.array([[10, 20, 30]], dtype=mx.int32)
    # Prevent auto-compaction during this 3-token trim test
    for c in caches:
        c.consolidate_slack = 128
    l_first = model(step_toks, cache=caches)
    mx.eval(l_first)
    for c in caches:
        c.trim(3)
    l_second = model(step_toks, cache=caches)
    mx.eval(l_second)
    assert float(mx.max(mx.abs(l_first - l_second)).item()) == 0.0, "trim(3) + re-forward MUST be bit-exact!"
