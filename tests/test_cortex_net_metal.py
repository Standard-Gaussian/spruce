"""Comprehensive Unit Tests for Cortex-Net (EFWT) Metal 4 Inference Engine on Apple Silicon.

Verifies:
  (a) Exact numerical parity of `metal_sg_delta_decode_step`, `metal_sg_delta_prefill_chunk`,
      and `metal_nope_verbatim_ptr_attn` vs pure-MLX reference implementations across
      `d_h in {64, 128}`, FP16 (`< 2e-3`) & FP32 (`< 1e-5`), unaligned lengths
      (`L = 17, 64, 130, 512`), strict causality, and zero RoPE decay.
  (b) Constant O(1) state memory invariant (`CortexRingAnchorCache` & `CortexModelCache`)
      from `T = 1K -> 64K -> 256K` (exact byte count unchanged) + priority anchor retention.
  (c) `PELoopCoreMetal` Banach fixed-point residual energy tracking, deep unrolling (`K=16`),
      and adaptive early halting monotonicity.
  (d) `EpistemicMemBank` 0-SGD 100-fact injection (`< 5 ms`), 100% immediate in-place
      `edit_fact` override, and calibrated monotonic `<ABSTAIN>` on unseen queries.
  (e) `consolidate_cortex_nullspace` Section 6 Failure Mode #3 cure: exact `0.0000`
      anchor drift (`< 1e-4`) vs drift without anchoring the 6 scalar/1D mixer gates.
  (f) End-to-end `CortexNetMetalModel` generation, PyTorch `.safetensors` state-dict
      weight conversion, ablation variants, and Q4 quantized weights parity.
"""

from __future__ import annotations

import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten, tree_unflatten
from safetensors.numpy import save_file as save_safetensors

from sg_infer.engine.kernels.cortex_metal import (
    CortexRingAnchorCache,
    metal_nope_verbatim_ptr_attn,
    metal_sg_delta_decode_step,
    metal_sg_delta_decode_step_fused,
    metal_sg_delta_prefill_chunk,
    metal_sg_delta_prefill_fused,
    mlx_nope_verbatim_ptr_attn_ref,
    mlx_sg_delta_decode_step_ref,
)
from sg_infer.engine.models.cortex_net_metal import (
    CortexConfigMetal,
    CortexNetMetalModel,
    consolidate_cortex_nullspace,
    convert_pytorch_state_dict,
    quantize_cortex_model,
)


@pytest.fixture(autouse=True)
def _ram_guard():
    mx.set_cache_limit(1024**3)
    yield
    mx.clear_cache()


def _small_metal_cfg(**overrides) -> CortexConfigMetal:
    base = {
        "vocab_size": 256,
        "d_model": 128,
        "n_heads": 2,  # d_h = 64 -> uses Metal 4 SRAM kernels
        "d_ff": 256,
        "bilinear_rank": 64,
        "mem_dim": 64,
        "n_stem_layers": 1,
        "n_loop_blocks": 2,
        "k_train": 2,
        "k_eval_default": 2,
        "delta_chunk_size": 32,
        "ptr_local_window": 16,
        "ptr_top_k": 64,
        "ptr_block_size": 32,
        "abstain_token_id": 6,
        "tie_embeddings": False,
    }
    base.update(overrides)
    return CortexConfigMetal(**base)


# ---------------------------------------------------------------------------
# (a) Exact Numerical Parity of Custom Metal 4 Kernels
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("d_h", [64, 128])
@pytest.mark.parametrize(
    "dtype,tol",
    [
        (mx.float32, 1e-5),
        (mx.float16, 2e-3),
    ],
)
def test_metal_sg_delta_decode_step_parity(d_h: int, dtype: mx.Dtype, tol: float) -> None:
    mx.random.seed(100 + d_h)
    b, h = 2, 8
    q = mx.random.normal((b, h, d_h)).astype(dtype)
    k = mx.random.normal((b, h, d_h)).astype(dtype)
    v = mx.random.normal((b, h, d_h)).astype(dtype)
    state = (mx.random.normal((b, h, d_h, d_h)) * 0.1).astype(dtype)
    alpha = mx.clip(mx.sigmoid(mx.random.normal((b, h)) + 2.0), 1e-3, 1.0 - 1e-4)
    beta = mx.sigmoid(mx.random.normal((b, h)))
    b_s = mx.random.normal((b, h)) * 0.5
    w_s = mx.full((h,), 1.6, dtype=mx.float32)

    o_met, r_met, st_met = metal_sg_delta_decode_step(q, k, v, state, alpha, beta, b_s, w_s)
    o_ref, r_ref, st_ref = mlx_sg_delta_decode_step_ref(q, k, v, state, alpha, beta, b_s, w_s)
    mx.eval(o_met, r_met, st_met, o_ref, r_ref, st_ref)

    err_o = float(mx.max(mx.abs(o_met.astype(mx.float32) - o_ref.astype(mx.float32))))
    err_r = float(mx.max(mx.abs(r_met - r_ref)))
    err_s = float(mx.max(mx.abs(st_met.astype(mx.float32) - st_ref.astype(mx.float32))))
    assert err_o < tol, f"d_h={d_h} {dtype} out err {err_o} >= {tol}"
    assert err_r < tol, f"d_h={d_h} {dtype} surp err {err_r} >= {tol}"
    assert err_s < tol, f"d_h={d_h} {dtype} state err {err_s} >= {tol}"


@pytest.mark.parametrize("d_h", [64, 128])
def test_metal_sg_delta_decode_fused_qkv_parity(d_h: int) -> None:
    mx.random.seed(202 + d_h)
    b, h = 2, 6
    d_model = h * d_h
    qkv = mx.random.normal((b, 1, 3 * d_model)).astype(mx.float32)
    gates = mx.random.normal((b, 1, 3 * h)).astype(mx.float32)
    surp_scale = mx.full((1, h, 1), 1.5, dtype=mx.float32)
    state = mx.random.normal((b, h, d_h, d_h)) * 0.1

    o_f, r_f, s_f = metal_sg_delta_decode_step_fused(qkv, gates, surp_scale, state)

    qkv5 = qkv.reshape(b, 3, h, d_h)
    g3 = gates.reshape(b, 3, h)
    alpha = mx.clip(mx.sigmoid(g3[:, 0, :]), 1e-3, 1.0 - 1e-4)
    beta = mx.sigmoid(g3[:, 1, :])
    b_s = g3[:, 2, :]
    w_s = mx.logaddexp(mx.array(0.0), surp_scale.reshape(h))
    o_r, r_r, s_r = mlx_sg_delta_decode_step_ref(
        qkv5[:, 0], qkv5[:, 1], qkv5[:, 2], state, alpha, beta, b_s, w_s
    )
    mx.eval(o_f, r_f, s_f, o_r, r_r, s_r)

    assert float(mx.max(mx.abs(o_f - o_r.reshape(b, d_model)))) < 1e-5
    assert float(mx.max(mx.abs(r_f - r_r))) < 1e-5
    assert float(mx.max(mx.abs(s_f - s_r))) < 1e-5


@pytest.mark.parametrize("d_h", [64, 128])
@pytest.mark.parametrize("seq_len", [17, 64, 130, 512])
def test_metal_sg_delta_prefill_chunk_vs_sequential_unaligned(d_h: int, seq_len: int) -> None:
    mx.random.seed(300 + d_h + seq_len)
    b, h = 1, 4
    q = mx.random.normal((b, h, seq_len, d_h))
    k = mx.random.normal((b, h, seq_len, d_h))
    v = mx.random.normal((b, h, seq_len, d_h))
    st0 = mx.random.normal((b, h, d_h, d_h)) * 0.05
    alpha = mx.clip(mx.sigmoid(mx.random.normal((b, h, seq_len)) + 2.0), 1e-3, 1.0 - 1e-4)
    beta = mx.sigmoid(mx.random.normal((b, h, seq_len)))
    b_s = mx.random.normal((b, h, seq_len)) * 0.5
    w_s = mx.full((h,), 1.5, dtype=mx.float32)

    o_wy, r_wy, s_wy = metal_sg_delta_prefill_chunk(
        q, k, v, st0, alpha, beta, b_s, w_s, chunk_size=32, exact_surprise=True
    )

    m = st0
    outs, surps = [], []
    for t in range(seq_len):
        ot, rt, m = metal_sg_delta_decode_step(
            q[:, :, t], k[:, :, t], v[:, :, t], m, alpha[:, :, t], beta[:, :, t], b_s[:, :, t], w_s
        )
        outs.append(ot)
        surps.append(rt)
    o_seq = mx.stack(outs, axis=2)
    r_seq = mx.stack(surps, axis=2)
    mx.eval(o_wy, r_wy, s_wy, o_seq, r_seq, m)

    assert float(mx.max(mx.abs(o_wy - o_seq))) < 1e-5
    assert float(mx.max(mx.abs(r_wy - r_seq))) < 1e-5
    assert float(mx.max(mx.abs(s_wy - m))) < 1e-5


def test_metal_sg_delta_prefill_fp16_and_chunk_entry_wy() -> None:
    mx.random.seed(404)
    b, h, seq_len, d_h = 2, 4, 75, 128
    q = mx.random.normal((b, h, seq_len, d_h)).astype(mx.float16)
    k = mx.random.normal((b, h, seq_len, d_h)).astype(mx.float16)
    v = mx.random.normal((b, h, seq_len, d_h)).astype(mx.float16)
    st0 = (mx.random.normal((b, h, d_h, d_h)) * 0.05).astype(mx.float16)
    alpha = mx.clip(mx.sigmoid(mx.random.normal((b, h, seq_len)) + 2.2), 1e-3, 1.0 - 1e-4)
    beta = mx.sigmoid(mx.random.normal((b, h, seq_len)))
    b_s = mx.random.normal((b, h, seq_len)) * 0.5
    # With w_s = 0, exact_surprise=True and exact_surprise=False must agree to machine precision!
    w_zero = mx.zeros((h,), dtype=mx.float32)

    o_ex, r_ex, s_ex = metal_sg_delta_prefill_chunk(
        q, k, v, st0, alpha, beta, b_s, w_zero, exact_surprise=True
    )
    o_ch, r_ch, s_ch = metal_sg_delta_prefill_chunk(
        q, k, v, st0, alpha, beta, b_s, w_zero, exact_surprise=False
    )
    # Also verify FP16 prefill vs sequential FP16 decode
    m = st0
    outs = []
    for t in range(seq_len):
        ot, _, m = metal_sg_delta_decode_step(
            q[:, :, t], k[:, :, t], v[:, :, t], m, alpha[:, :, t], beta[:, :, t], b_s[:, :, t], w_zero
        )
        outs.append(ot)
    o_seq = mx.stack(outs, axis=2)
    mx.eval(o_ex, o_ch, s_ex, s_ch, o_seq, m)

    assert float(mx.max(mx.abs(o_ex.astype(mx.float32) - o_ch.astype(mx.float32)))) < 2e-3
    assert float(mx.max(mx.abs(s_ex.astype(mx.float32) - s_ch.astype(mx.float32)))) < 2e-3
    assert float(mx.max(mx.abs(o_ex.astype(mx.float32) - o_seq.astype(mx.float32)))) < 2e-3
    assert float(mx.max(mx.abs(s_ex.astype(mx.float32) - m.astype(mx.float32)))) < 2e-3


def test_metal_sg_delta_prefill_fused_matches_unfused() -> None:
    mx.random.seed(405)
    b, h, seq_len, d_h = 2, 4, 67, 64
    d_model = h * d_h
    qkv = mx.random.normal((b, seq_len, 3 * d_model))
    gates = mx.random.normal((b, seq_len, 3 * h))
    surp_scale = mx.full((1, h, 1), 1.5, dtype=mx.float32)

    o_f, r_f, s_f = metal_sg_delta_prefill_fused(qkv, gates, surp_scale, n_heads=h, exact_surprise=True)

    qkv5 = qkv.reshape(b, seq_len, 3, h, d_h)
    q = mx.transpose(qkv5[:, :, 0], (0, 2, 1, 3))
    k = mx.transpose(qkv5[:, :, 1], (0, 2, 1, 3))
    v = mx.transpose(qkv5[:, :, 2], (0, 2, 1, 3))
    o_u, r_u, s_u = metal_sg_delta_prefill_chunk(
        q, k, v, None, gates, w_s=surp_scale, raw_gates=True, exact_surprise=True
    )
    o_u_btd = mx.transpose(o_u, (0, 2, 1, 3)).reshape(b, seq_len, d_model)
    mx.eval(o_f, r_f, s_f, o_u_btd, r_u, s_u)

    assert float(mx.max(mx.abs(o_f - o_u_btd))) < 1e-6
    assert float(mx.max(mx.abs(r_f - r_u))) < 1e-6
    assert float(mx.max(mx.abs(s_f - s_u))) < 1e-6


@pytest.mark.parametrize("d_h", [64, 128])
@pytest.mark.parametrize("q_len", [1, 32])
@pytest.mark.parametrize(
    "dtype,tol",
    [
        (mx.float32, 1e-5),
        (mx.float16, 2e-3),
    ],
)
def test_metal_nope_verbatim_ptr_attn_parity_and_causality(
    d_h: int, q_len: int, dtype: mx.Dtype, tol: float
) -> None:
    mx.random.seed(500 + d_h + q_len)
    b, h, n_loc, n_anc = 2, 8, 17, 64
    q = mx.random.normal((b, h, q_len, d_h)).astype(dtype)
    k_loc = mx.random.normal((b, h, n_loc, d_h)).astype(dtype)
    v_loc = mx.random.normal((b, h, n_loc, d_h)).astype(dtype)
    loc_pos = mx.broadcast_to(mx.arange(200, 200 + n_loc, dtype=mx.int32)[None, :], (b, n_loc))
    k_anc = mx.random.normal((b, h, n_anc, d_h)).astype(dtype)
    v_anc = mx.random.normal((b, h, n_anc, d_h)).astype(dtype)
    anc_sal = mx.random.normal((b, n_anc))
    anc_pos = mx.broadcast_to(mx.arange(0, n_anc, dtype=mx.int32)[None, :], (b, n_anc))
    rel_bias = mx.random.normal((h, 49)) * 0.25
    q_pos = mx.arange(200, 200 + q_len, dtype=mx.int32)

    o_met = metal_nope_verbatim_ptr_attn(
        q, k_loc, v_loc, loc_pos, k_anc, v_anc, anc_sal, anc_pos, rel_bias, 0.75, q_pos
    )
    # Run FP32 reference on exact IEEE-754 CPU stream (M5 Pro GPU mx.matmul uses TF32 NAX for Q>1)
    with mx.stream(mx.cpu):
        o_ref = mlx_nope_verbatim_ptr_attn_ref(
            q, k_loc, v_loc, loc_pos, k_anc, v_anc, anc_sal, anc_pos, rel_bias, 0.75, q_pos
        )
    mx.eval(o_met, o_ref)
    err = float(mx.max(mx.abs(o_met.astype(mx.float32) - o_ref.astype(mx.float32))))
    assert err < tol, f"NoPE ptr d_h={d_h} Q={q_len} {dtype}: err={err} >= {tol}"

    # Verify ZERO RoPE decay: moving anchors from pos [0..63] to pos [0..63] with query at 260,000
    # produces IDENTICAL anchor attention output!
    if q_len == 1:
        q_pos_far = mx.array([260000], dtype=mx.int32)
        loc_pos_far = mx.broadcast_to(mx.arange(260000 - n_loc + 1, 260001, dtype=mx.int32)[None, :], (b, n_loc))
        # Compare query at 216 (rel_dist 0..16) vs query at 260000 (rel_dist 0..16) with same anchors
        q_pos_near = mx.array([216], dtype=mx.int32)
        o_near = metal_nope_verbatim_ptr_attn(
            q, k_loc, v_loc, loc_pos, k_anc, v_anc, anc_sal, anc_pos, rel_bias, 0.75, q_pos_near
        )
        o_far = metal_nope_verbatim_ptr_attn(
            q, k_loc, v_loc, loc_pos_far, k_anc, v_anc, anc_sal, anc_pos, rel_bias, 0.75, q_pos_far
        )
        mx.eval(o_near, o_far)
        assert float(mx.max(mx.abs(o_near.astype(mx.float32) - o_far.astype(mx.float32)))) == 0.0

    # Strict causality: mutating future local slot (pos > q_pos[0]) must NOT alter q_idx=0 output!
    if q_len > 1:
        k_loc_mut = mx.array(np.asarray(k_loc))
        v_loc_mut = mx.array(np.asarray(v_loc))
        k_loc_mut[:, :, 5:, :] = k_loc_mut[:, :, 5:, :] + 10.0
        v_loc_mut[:, :, 5:, :] = v_loc_mut[:, :, 5:, :] - 10.0
        o_mut = metal_nope_verbatim_ptr_attn(
            q, k_loc_mut, v_loc_mut, loc_pos, k_anc, v_anc, anc_sal, anc_pos, rel_bias, 0.75, q_pos
        )
        mx.eval(o_mut)
        assert float(mx.max(mx.abs(o_met[:, :, :5, :] - o_mut[:, :, :5, :]))) == 0.0


# ---------------------------------------------------------------------------
# (b) Strictly Constant O(1) State Memory Invariant: T = 1K -> 64K -> 256K
# ---------------------------------------------------------------------------

def test_o1_state_memory_invariant_1k_to_256k_and_priority_anchors() -> None:
    mx.random.seed(601)
    cache = CortexRingAnchorCache(
        batch_size=1,
        n_heads=8,
        d_head=128,
        w_loc=16,
        k_anc=64,
        conv_kernel_size=3,
        state_dtype=mx.float16,
    )
    nbytes_t0 = cache.nbytes()
    assert nbytes_t0 > 0

    # Stream in chunks up to T = 1,024 -> 65,536 -> 262,144 and plant high-salience needles early!
    needle_positions = {10, 42, 777}
    k_chunk = mx.random.normal((1, 8, 1024, 128)).astype(mx.float16)
    v_chunk = mx.random.normal((1, 8, 1024, 128)).astype(mx.float16)
    sal_low = mx.random.uniform(-1.0, 1.0, shape=(1, 1024))
    sal_first = np.asarray(sal_low).copy()
    for p in needle_positions:
        sal_first[0, p] = 50.0 + p * 0.01  # huge surprise salience!
    cache.update_ptr_prefill(k_chunk, v_chunk, mx.array(sal_first))
    mx.eval(cache.loc_k, cache.anc_k, cache.anc_pos, cache.anc_sal)
    assert cache.seq_len == 1024
    nbytes_1k = cache.nbytes()
    assert nbytes_1k == nbytes_t0

    # Advance to T = 65,536 via chunked updates (keeps peak RAM < 10 MB!)
    for _ in range(63):
        cache.update_ptr_prefill(k_chunk, v_chunk, sal_low)
    mx.eval(cache.loc_k, cache.anc_k, cache.anc_pos, cache.anc_sal)
    assert cache.seq_len == 65536
    nbytes_64k = cache.nbytes()
    assert nbytes_64k == nbytes_1k == nbytes_t0

    # Advance to T = 262,144 (256K context!)
    for _ in range(192):
        cache.update_ptr_prefill(k_chunk, v_chunk, sal_low)
    mx.eval(cache.loc_k, cache.anc_k, cache.anc_pos, cache.anc_sal)
    assert cache.seq_len == 262144
    nbytes_256k = cache.nbytes()
    assert nbytes_256k == nbytes_64k == nbytes_1k == nbytes_t0

    # Verify the high-salience needles planted at T < 1K SURVIVED all 262,144 distractor tokens!
    assert cache.anc_pos is not None
    stored_pos = set(int(p) for p in np.asarray(cache.anc_pos)[0].tolist())
    assert needle_positions.issubset(stored_pos), f"Needles lost: {needle_positions - stored_pos}"

    # Also verify streaming single-token decode steps beyond 256K preserve exact nbytes
    for _ in range(25):
        cache.update_ptr_decode_step(k_chunk[:, :, 0, :], v_chunk[:, :, 0, :], mx.array([-0.5]))
    assert cache.seq_len == 262169
    assert cache.nbytes() == nbytes_t0
    stored_pos_after = set(int(p) for p in np.asarray(cache.anc_pos)[0].tolist())
    assert needle_positions.issubset(stored_pos_after)


# ---------------------------------------------------------------------------
# (c) PE-Loop Banach Energy Tracking & Adaptive Early Halting
# ---------------------------------------------------------------------------

def test_pe_loop_banach_energy_and_adaptive_halting() -> None:
    mx.random.seed(701)
    cfg = _small_metal_cfg(k_train=4, k_eval_default=4)
    model = CortexNetMetalModel(cfg)
    mx.eval(model.parameters())

    x = mx.random.randint(1, 255, (2, 24))
    # Deep test-time unrolling K=16 far past K_train=4 must stay finite with tracked Banach energies
    out_16 = model(x, k_steps=16, return_step_logits=True)
    mx.eval(out_16.logits)
    assert out_16.pe_telemetry["executed_steps"] == 16
    assert len(out_16.pe_telemetry["energies"]) == 16
    assert len(out_16.pe_telemetry["pred_errors"]) == 16
    assert len(out_16.step_logits) == 16
    assert all(e >= 0.0 and np.isfinite(e) for e in out_16.pe_telemetry["energies"])
    assert bool(mx.all(mx.isfinite(out_16.logits)).item())

    # Adaptive halting monotonicity: looser tau must halt in <= steps than tighter tau
    out_tight = model(x, k_steps=10, adaptive_halt=True, energy_threshold=1e-6)
    out_loose = model(x, k_steps=10, adaptive_halt=True, energy_threshold=10.0)
    assert out_tight.pe_telemetry["executed_steps"] == 10
    assert out_loose.pe_telemetry["executed_steps"] == 1
    assert out_loose.pe_telemetry["mean_steps"] == pytest.approx(1.0)
    assert out_loose.pe_telemetry["mean_steps"] <= out_tight.pe_telemetry["mean_steps"]

    # Open-loop control (use_pred_error=False) also runs cleanly
    cfg_open = _small_metal_cfg(use_pred_error=False)
    m_open = CortexNetMetalModel(cfg_open)
    out_open = m_open(x, k_steps=4)
    mx.eval(out_open.logits)
    assert out_open.pe_telemetry["executed_steps"] == 4
    assert bool(mx.all(mx.isfinite(out_open.logits)).item())


# ---------------------------------------------------------------------------
# (d) EpistemicMemBank: 0-SGD 100-Fact Inject (<5 ms), In-Place Edit, <ABSTAIN>
# ---------------------------------------------------------------------------

def test_epistemic_mem_zero_sgd_inject_edit_and_calibrated_abstain() -> None:
    mx.random.seed(801)
    cfg = _small_metal_cfg(abstain_token_id=6)
    model = CortexNetMetalModel(cfg)
    mx.eval(model.parameters())
    assert model.epistemic_mem is not None

    rng = np.random.default_rng(801)
    # Generate 100 unique compositional 3-token keys & target value IDs
    k_set: set[tuple[int, int, int]] = set()
    keys_list = []
    while len(keys_list) < 100:
        cand = (int(rng.integers(10, 120)), int(rng.integers(120, 190)), int(rng.integers(190, 220)))
        if cand not in k_set:
            k_set.add(cand)
            keys_list.append(cand)
    k100 = np.array(keys_list, dtype=np.int32)
    v100 = rng.integers(220, 255, size=(100,), dtype=np.int32)

    # Warmup once, then measure 100-fact 0-SGD write latency (< 5 ms requirement)
    model.inject_facts(k100[:4], v100[:4], replace=True)
    t0 = time.perf_counter()
    n_stored = model.inject_facts(k100, v100, replace=True)
    write_ms = (time.perf_counter() - t0) * 1e3
    assert n_stored == 100
    assert write_ms < 5.0, f"100-fact 0-SGD write took {write_ms:.2f} ms (expected < 5 ms)"

    # Calibrate gates for deterministic query-match unit verification (zero SGD!)
    mem = model.epistemic_mem
    mem.use_gate.bias = mx.array([12.0], dtype=mx.float32)  # g_use -> 1.0
    mem.conf_tau = mx.array(0.50, dtype=mx.float32)
    mem.conf_w_sim = mx.array(12.0, dtype=mx.float32)
    mx.eval(mem.parameters())

    # Construct hidden state h whose query_proj(h) aligns exactly with stored bank_keys[slot]
    w_q_np = np.asarray(mem.query_proj.weight, dtype=np.float64)  # [mem_dim, d_model]
    pinv_np = np.linalg.pinv(w_q_np)  # [d_model, mem_dim]
    bank_k_np = np.asarray(mem.bank_keys, dtype=np.float64)  # [100, mem_dim]

    # Verify exact retrieval on 20 stored facts
    zero_alg = mx.zeros((1, 1, cfg.vocab_size), dtype=mx.float32)
    for slot in range(20):
        h_match = mx.array((pinv_np @ bank_k_np[slot])[None, None, :].astype(np.float32))
        adj, tel = mem.query_and_adjust_logits(h_match, zero_alg, model.tok_emb)
        mx.eval(adj, tel["g_conf"], tel["s_max"])
        assert int(mx.argmax(adj[0, 0]).item()) == int(v100[slot])
        assert float(tel["g_conf"][0, 0].item()) > 0.95

    # In-place 0-SGD fact edit on 10 facts -> 100% immediate override & exact slot count unchanged!
    for slot in range(10):
        new_val = 220 + ((int(v100[slot]) - 220 + 7) % 35)
        existed = model.edit_fact(k100[slot], new_val)
        assert existed is True
        assert mem.num_facts == 100  # edited in-place, never duplicated!
        h_match = mx.array((pinv_np @ bank_k_np[slot])[None, None, :].astype(np.float32))
        adj_ed, _ = mem.query_and_adjust_logits(h_match, zero_alg, model.tok_emb)
        mx.eval(adj_ed)
        assert int(mx.argmax(adj_ed[0, 0]).item()) == new_val

    # Calibrated <ABSTAIN> on unseen/orthogonal query (use 3 facts so orthogonal complement exists)
    model.inject_facts(k100[:3], v100[:3], replace=True)
    bk3 = np.asarray(mem.bank_keys, dtype=np.float64)  # [3, 64]
    rv = rng.standard_normal(cfg.mem_dim)
    coeff, *_ = np.linalg.lstsq(bk3.T, rv, rcond=None)
    q_orth = rv - bk3.T @ coeff
    q_orth = q_orth / np.linalg.norm(q_orth)
    h_unseen = mx.array((pinv_np @ q_orth)[None, None, :].astype(np.float32))
    adj_abs, tel_abs = mem.query_and_adjust_logits(h_unseen, zero_alg, model.tok_emb)
    mx.eval(adj_abs, tel_abs["s_max"], tel_abs["g_conf"])
    assert float(tel_abs["s_max"][0, 0].item()) < 0.05
    assert float(tel_abs["g_conf"][0, 0].item()) < 0.05
    assert int(mx.argmax(adj_abs[0, 0]).item()) == cfg.abstain_token_id


# ---------------------------------------------------------------------------
# (e) consolidate_cortex_nullspace: Section 6 Failure Mode #3 Cure (0.0000 Drift!)
# ---------------------------------------------------------------------------

def test_consolidate_cortex_nullspace_zero_anchor_drift_failure_mode_3_cure() -> None:
    mx.random.seed(901)
    cfg = _small_metal_cfg()
    model = CortexNetMetalModel(cfg)
    mx.eval(model.parameters())

    # Use anchor inputs with L=1 tokens (exact IEEE-754 GPU FP32 GEMV path, no NAX TF32 noise)
    anchor_inputs = [mx.array([[11 + i]], dtype=mx.int32) for i in range(4)]
    base_logits = [model(inp, k_steps=2).logits for inp in anchor_inputs]
    mx.eval(*base_logits)

    cons, cap_stats = consolidate_cortex_nullspace(
        model,
        anchor_inputs,
        k_steps=2,
        energy_threshold=0.999999,
        max_rank_frac=0.72,
    )
    assert cap_stats["layers_consolidated"] > 20
    # Verify all 6 Section-6 Failure Mode #3 scalar/1D mixer gate families are explicitly anchored!
    gate_keys = cap_stats["anchored_mixer_gate_keys"]
    for expected_sub in (
        "delta.gate_proj.bias",     # alpha_bias
        "delta.surp_scale",         # surp_scale
        "ptr.salience_bias_scale",  # salience_bias_scale
        "ptr.local_rel_bias",       # local_rel_bias
        "op_core.bi_scale",         # bi_scale
        "mixer.mix_gate.bias",      # mix_gate.bias
    ):
        assert any(expected_sub in k for k in gate_keys), f"Missing anchored gate {expected_sub}"

    # Simulate Task B SGD perturbing EVERY parameter (linear weights + norms + all 6 mixer gates!)
    orig_flat = dict(tree_flatten(model.parameters()))
    perturbed = [(k, v + 0.03 * mx.random.normal(v.shape).astype(v.dtype)) for k, v in orig_flat.items()]

    # Control: WITHOUT anchoring the 6 scalar/1D mixer gates -> Failure Mode #3 drift occurs!
    model.update(tree_unflatten(perturbed))
    _, stats_old = consolidate_cortex_nullspace(
        model, anchor_inputs, consolidator=cons, anchor_mixer_gates=False
    )
    old_drifts = [
        float(mx.max(mx.abs(model(inp, k_steps=2).logits - b_l)))
        for inp, b_l in zip(anchor_inputs, base_logits)
    ]
    assert max(old_drifts) > 1e-2, f"Expected Failure Mode #3 drift without gate anchor, got {old_drifts}"

    # Cure: WITH anchoring the 6 scalar/1D mixer gates + RMSNorm -> EXACT 0.0000 drift!
    model.update(tree_unflatten(perturbed))
    _, stats_cured = consolidate_cortex_nullspace(
        model, anchor_inputs, consolidator=cons, anchor_mixer_gates=True
    )
    cured_drifts = [
        float(mx.max(mx.abs(model(inp, k_steps=2).logits - b_l)))
        for inp, b_l in zip(anchor_inputs, base_logits)
    ]
    assert stats_cured["max_subspace_leak"] < 1e-6
    assert stats_cured["mean_nullspace_delta_norm"] > 0.05  # plastic orthogonal Task B weights preserved!
    assert max(cured_drifts) < 5e-5, f"Expected 0.0000 anchor drift, got {cured_drifts}"


# ---------------------------------------------------------------------------
# (f) End-to-End Model Generation, PyTorch Weight Loader, Ablations & Q4 Parity
# ---------------------------------------------------------------------------

def test_end_to_end_generation_weight_loader_and_q4_quantization(tmp_path: Path) -> None:
    mx.random.seed(1001)
    cfg = _small_metal_cfg(tie_embeddings=True)
    model = CortexNetMetalModel(cfg)
    mx.eval(model.parameters())

    # 1. End-to-end streaming generation + exact O(1) cache invariance during decode
    prompt = mx.array([[5, 12, 33, 44, 55, 66, 77, 88]], dtype=mx.int32)
    full_seq, cache = model.generate(prompt, max_new_tokens=16, k_steps=2, temperature=0.0)
    assert full_seq.shape == (1, 24)
    assert cache.seq_len == 24
    nbytes_24 = cache.nbytes()
    # Continue decoding 20 more tokens -> cache nbytes stays identical!
    tok = full_seq[:, -1:]
    for _ in range(20):
        out = model.decode_step(tok, cache, k_steps=2)
        tok = mx.argmax(out.logits[:, -1:, :], axis=-1).astype(mx.int32)
    mx.eval(tok)
    assert cache.seq_len == 44
    assert cache.nbytes() == nbytes_24

    # 2. PyTorch-format `.safetensors` state-dict conversion & strict roundtrip loading
    flat_mlx = dict(tree_flatten(model.parameters()))
    pt_like_np: dict[str, np.ndarray] = {}
    for k, v in flat_mlx.items():
        arr = np.asarray(v)
        if ".mixer.conv.weight" in k:
            pt_k = k.replace(".mixer.conv.weight", ".mixer.conv.conv.weight")
            pt_like_np[pt_k] = arr[:, None, :]  # [D, 1, K] PyTorch Conv1d layout
        elif ".mixer.conv.bias" in k:
            pt_like_np[k.replace(".mixer.conv.bias", ".mixer.conv.conv.bias")] = arr
        elif "pe_core.pred_net_w1." in k:
            pt_like_np[k.replace("pe_core.pred_net_w1.", "pe_core.pred_net.0.")] = arr
        elif "pe_core.pred_net_w2." in k:
            pt_like_np[k.replace("pe_core.pred_net_w2.", "pe_core.pred_net.2.")] = arr
        else:
            pt_like_np[k] = arr
    # Include tied lm_head.weight as PyTorch state_dict() does
    pt_like_np["lm_head.weight"] = np.asarray(flat_mlx["tok_emb.weight"])

    ckpt_path = tmp_path / "cortex_pt_format.safetensors"
    save_safetensors(pt_like_np, str(ckpt_path))
    converted = convert_pytorch_state_dict(pt_like_np, tie_embeddings=True)
    assert "lm_head.weight" not in converted

    reloaded = CortexNetMetalModel(cfg)
    load_res = reloaded.load_weights_from_file(ckpt_path, strict=True)
    assert load_res == {"missing": [], "unexpected": []}
    logits_orig = model(prompt, k_steps=2).logits
    logits_rel = reloaded(prompt, k_steps=2).logits
    mx.eval(logits_orig, logits_rel)
    assert float(mx.max(mx.abs(logits_orig - logits_rel))) == 0.0

    # 3. Q4 affine quantization parity & weight compression
    fp_bytes = sum(int(v.nbytes) for _, v in tree_flatten(reloaded.parameters()))
    quantize_cortex_model(reloaded, bits=4, group_size=64)
    q4_bytes = sum(int(v.nbytes) for _, v in tree_flatten(reloaded.parameters()))
    assert q4_bytes < fp_bytes * 0.45, f"Expected >2.2x Q4 weight reduction: {q4_bytes} vs {fp_bytes}"
    # Verify QuantizedLinear was actually applied
    has_qlinear = any(isinstance(m, nn.QuantizedLinear) for _, m in reloaded.named_modules())
    assert has_qlinear

    logits_q4 = reloaded(prompt, k_steps=2).logits
    mx.eval(logits_q4)
    assert bool(mx.all(mx.isfinite(logits_q4)).item())
    # Cosine similarity between FP32 and Q4 logits should be very high (> 0.97)
    a = np.asarray(logits_orig, dtype=np.float64).ravel()
    b_q = np.asarray(logits_q4, dtype=np.float64).ravel()
    cos = float(np.dot(a, b_q) / (np.linalg.norm(a) * np.linalg.norm(b_q) + 1e-12))
    assert cos > 0.97, f"Q4 logit cosine similarity too low: {cos:.4f}"

    q4_seq, _ = reloaded.generate(prompt, max_new_tokens=6, k_steps=2, temperature=0.0)
    assert q4_seq.shape == (1, 14)


def test_ablation_variants_and_tier_presets() -> None:
    x = mx.random.randint(1, 255, (1, 16))
    for overrides in (
        {"use_pe_loop": False},
        {"use_sg_delta": False},
        {"use_verbatim_ptr": False},
        {"use_decoupled_mem": False},
    ):
        m = CortexNetMetalModel(_small_metal_cfg(**overrides))
        out = m(x, k_steps=2)
        mx.eval(out.logits)
        assert out.logits.shape == (1, 16, 256)
        assert bool(mx.all(mx.isfinite(out.logits)).item())

    # Verify Whitepaper §7.1 tier presets instantiate valid configs without allocating giant models
    for fn, exp_d, exp_h in (
        (CortexConfigMetal.tier_1b, 1536, 12),
        (CortexConfigMetal.tier_4b, 2560, 20),
        (CortexConfigMetal.tier_12b, 4096, 32),
        (CortexConfigMetal.tier_26b, 5120, 40),
    ):
        c = fn()
        assert c.d_model == exp_d and c.n_heads == exp_h and c.d_head == 128
