"""Rigorous verification & benchmarks for Rollback KV Caches and TurboQuant Metal kernels."""

from __future__ import annotations

import math
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_lm.models.base import (
    create_attention_mask,
    create_causal_mask,
    scaled_dot_product_attention,
)
from mlx_lm.models.cache import ArraysCache, KVCache, RotatingKVCache

from sg_infer.engine.cache import (
    QuantizedRollbackKVCache,
    RollbackKVCache,
    RollbackRotatingKVCache,
    TurboQuantFixedKVCache,
    TurboQuantKVCache,
    fwht_metal,
    make_rademacher_signs,
    make_rollback_cache,
    turboquant_dequant_v,
    turboquant_pv_weighted_sum,
    turboquant_qk_scores,
)
from sg_infer.types import RollbackCacheProtocol

# ---------------------------------------------------------------------------
# Helper: unrolled full-history sliding-window reference attention
# ---------------------------------------------------------------------------

def _reference_sliding_attention(
    q: mx.array,
    k_hist: mx.array,
    v_hist: mx.array,
    q_start_pos: int,
    window_size: int,
    scale: float,
) -> mx.array:
    """Exact sliding-window attention against full unrolled K/V history `[0 .. q_start_pos + L_q - 1]`.

    Uses exact FP64 NumPy math so parity verification isn't masked by GPU FlashAttention
    block-tiling or M5 NAX tensor-core rounding differences across distinct sequence lengths.
    """
    L_q = q.shape[2]
    total_k = q_start_pos + L_q
    k_all = k_hist[:, :, :total_k, :]
    v_all = v_hist[:, :, :total_k, :]
    mask = create_causal_mask(L_q, offset=q_start_pos, window_size=window_size)
    return _exact_fp64_attention(q, k_all, v_all, scale=scale, mask=mask)


def _exact_fp64_attention(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    scale: float,
    mask: mx.array | str | None,
) -> mx.array:
    """Exact IEEE FP64 reference SDPA for strict numerical parity checks (atol=1e-4)."""
    mx.eval(q, k, v)
    q_np = np.array(q.astype(mx.float32), dtype=np.float64)
    k_np = np.array(k.astype(mx.float32), dtype=np.float64)
    v_np = np.array(v.astype(mx.float32), dtype=np.float64)
    n_rep = q_np.shape[1] // k_np.shape[1]
    if n_rep > 1:
        k_np = np.repeat(k_np, n_rep, axis=1)
        v_np = np.repeat(v_np, n_rep, axis=1)
    scores = np.matmul(q_np, np.swapaxes(k_np, -1, -2)) * float(scale)
    if mask is not None:
        if isinstance(mask, str):
            L_q, L_k = scores.shape[-2:]
            m_np = np.arange(L_k - L_q, L_k)[:, None] >= np.arange(L_k)[None, :]
        else:
            mx.eval(mask)
            m_np = np.array(mask)
        if m_np.dtype == np.bool_:
            scores = np.where(m_np, scores, -1e9)
        else:
            scores = scores + m_np.astype(np.float64)
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    out = np.matmul(probs, v_np)
    return mx.array(out.astype(np.float32), dtype=q.dtype)


# ---------------------------------------------------------------------------
# 1. Protocol conformance & RollbackKVCache
# ---------------------------------------------------------------------------

def test_protocol_conformance():
    caches = [
        RollbackKVCache(),
        RollbackRotatingKVCache(max_size=32, max_spec_tokens=8),
        QuantizedRollbackKVCache(bits=4, group_size=64, max_size=None),
        QuantizedRollbackKVCache(bits=4, group_size=64, max_size=32, max_spec_tokens=8),
        TurboQuantKVCache(bits=3, max_size=None),
        TurboQuantKVCache(bits=3, max_size=32, max_spec_tokens=8),
    ]
    for c in caches:
        assert isinstance(c, RollbackCacheProtocol), f"{type(c)} failed RollbackCacheProtocol"
        assert c.is_trimmable() is True
        assert c.empty() is True
        assert c.nbytes == 0
        assert c.size() == 0


def test_rollback_kv_cache_full_and_shallow_clone():
    mx.random.seed(101)
    B, H_q, H_kv, D = 1, 8, 2, 64
    scale = D**-0.5

    cache = RollbackKVCache(step=16)
    k_all = mx.random.normal((B, H_kv, 64, D)).astype(mx.float16)
    v_all = mx.random.normal((B, H_kv, 64, D)).astype(mx.float16)
    q_all = mx.random.normal((B, H_q, 64, D)).astype(mx.float16)

    # Prefill 20 tokens
    h0 = mx.zeros((B, 20, 1))
    m0 = create_attention_mask(h0, cache)
    k0, v0 = cache.update_and_fetch(k_all[:, :, :20, :], v_all[:, :, :20, :])
    out0 = scaled_dot_product_attention(q_all[:, :, :20, :], k0, v0, cache, scale, m0)
    assert cache.offset == 20
    assert cache.size() == 20
    assert cache.nbytes > 0

    # Clone shallow and verify COW isolation
    snap = cache.clone_shallow()
    assert snap.offset == 20

    # Speculatively append 12 tokens -> crosses step=16 boundary -> trim 12 back to 20 -> re-append 20..40
    junk_k = mx.random.normal((B, H_kv, 12, D)).astype(mx.float16) * 50.0
    junk_v = mx.random.normal((B, H_kv, 12, D)).astype(mx.float16) * 50.0
    cache.update_and_fetch(junk_k, junk_v)
    assert cache.offset == 32
    assert cache.trim(12) == 12
    assert cache.offset == 20

    # Verify shallow clone was untouched by junk write
    sk, sv = snap.keys_and_values()
    mx.eval(sk, sv)
    assert mx.abs(sk - k_all[:, :, :20, :]).max().item() == 0.0
    assert mx.abs(sv - v_all[:, :, :20, :]).max().item() == 0.0

    # Append true tokens 20..40 (forces step reallocation when prev=20 != buffer_len=32!)
    h1 = mx.zeros((B, 20, 1))
    m1 = create_attention_mask(h1, cache)
    k1, v1 = cache.update_and_fetch(k_all[:, :, 20:40, :], v_all[:, :, 20:40, :])
    out1 = scaled_dot_product_attention(q_all[:, :, 20:40, :], k1, v1, cache, scale, m1)
    ref1 = mx.fast.scaled_dot_product_attention(
        q_all[:, :, 20:40, :],
        k_all[:, :, :40, :],
        v_all[:, :, :40, :],
        scale=scale,
        mask=create_causal_mask(20, offset=20),
    )
    mx.eval(out0, out1, ref1)
    assert mx.abs(out1 - ref1).max().item() < 1e-4

    # State roundtrip + to_quantized
    restored = RollbackKVCache.from_state(cache.state)
    assert restored.offset == 40
    rk, rv = restored.keys_and_values()
    mx.eval(rk, rv)
    assert mx.abs(rk - k_all[:, :, :40, :]).max().item() == 0.0
    qc = cache.to_quantized(group_size=64, bits=4)
    assert isinstance(qc, QuantizedRollbackKVCache)
    assert qc.offset == 40


# ---------------------------------------------------------------------------
# 2. RollbackRotatingKVCache: Wrap-around & Muse-Glimmer-scale parity tests
# ---------------------------------------------------------------------------

def test_rollback_rotating_wrap_around_stress_exact_parity():
    """Stress test: window=32, max_spec=8, push to offset=120 with repeated speculative
    append + partial/full rollback + accept cycles. Proves exact numerical parity
    (atol=1e-4) against an unrolled full KV cache with sliding-window causal mask!
    """
    mx.random.seed(2026)
    B, H_q, H_kv, D = 1, 8, 2, 64
    window = 32
    max_spec = 8
    total_target = 120
    scale = D**-0.5

    # Use float32 for strict atol=1e-4 numerical parity against exact unrolled reference
    # (avoids FP16 1-ULP = 0.000488 quantization noise while exercising the exact Metal SDPA path!)
    k_true = mx.random.normal((B, H_kv, total_target + 16, D)).astype(mx.float32)
    v_true = mx.random.normal((B, H_kv, total_target + 16, D)).astype(mx.float32)
    q_true = mx.random.normal((B, H_q, total_target + 16, D)).astype(mx.float32)
    mx.eval(k_true, v_true, q_true)

    cache = RollbackRotatingKVCache(max_size=window, keep=0, max_spec_tokens=max_spec, step=16)

    # Initial prefill of 18 tokens
    pos = 0
    prefill = 18
    m = create_attention_mask(mx.zeros((B, prefill, 1)), cache, window_size=window)
    kc, vc = cache.update_and_fetch(k_true[:, :, :prefill, :], v_true[:, :, :prefill, :])
    out_exact = _exact_fp64_attention(q_true[:, :, :prefill, :], kc, vc, scale, m)
    out_sdpa = scaled_dot_product_attention(q_true[:, :, :prefill, :], kc, vc, cache, scale, m)
    ref = _reference_sliding_attention(q_true[:, :, :prefill, :], k_true, v_true, 0, window, scale)
    ref_sdpa = mx.fast.scaled_dot_product_attention(
        q_true[:, :, :prefill, :],
        k_true[:, :, :prefill, :],
        v_true[:, :, :prefill, :],
        scale=scale,
        mask=create_causal_mask(prefill, offset=0, window_size=window),
    )
    mx.eval(out_exact, out_sdpa, ref, ref_sdpa)
    assert mx.abs(out_exact - ref).max().item() < 1e-6
    assert mx.abs(out_sdpa - ref_sdpa).max().item() < 1e-3
    pos = prefill

    rng = np.random.default_rng(77)
    max_err_seen = 0.0
    cycles = 0

    while pos < total_target:
        cycles += 1
        assert cache.is_trimmable() is True
        assert cache.offset == pos

        # Alternate single-token decode (S=1) and multi-token speculative verification (S=2..8)
        if cycles % 4 == 0:
            S = 1
            accept = 1
        else:
            S = int(rng.integers(2, max_spec + 1))
            accept = int(rng.integers(0, S + 1))  # includes 0 (full reject) and S (full accept)!

        # Build speculative block: accepted prefix is true tokens, rejected tail is noisy junk!
        if accept < S:
            junk_len = S - accept
            junk_k = mx.random.normal((B, H_kv, junk_len, D)).astype(mx.float32) * 10.0
            junk_v = mx.random.normal((B, H_kv, junk_len, D)).astype(mx.float32) * 10.0
            if accept > 0:
                k_step = mx.concatenate([k_true[:, :, pos : pos + accept, :], junk_k], axis=2)
                v_step = mx.concatenate([v_true[:, :, pos : pos + accept, :], junk_v], axis=2)
            else:
                k_step, v_step = junk_k, junk_v
        else:
            k_step = k_true[:, :, pos : pos + S, :]
            v_step = v_true[:, :, pos : pos + S, :]

        q_step = q_true[:, :, pos : pos + S, :]
        mask = create_attention_mask(mx.zeros((B, S, 1)), cache, window_size=window)
        kc, vc = cache.update_and_fetch(k_step, v_step)
        out_exact = _exact_fp64_attention(q_step, kc, vc, scale, mask)
        out_sdpa = scaled_dot_product_attention(q_step, kc, vc, cache, scale, mask)

        # Verify accepted prefix outputs match exact unrolled sliding-window attention!
        if accept > 0:
            ref = _reference_sliding_attention(q_step[:, :, :accept, :], k_true, v_true, pos, window, scale)
            ref_sdpa = mx.fast.scaled_dot_product_attention(
                q_step[:, :, :accept, :],
                k_true[:, :, : pos + accept, :],
                v_true[:, :, : pos + accept, :],
                scale=scale,
                mask=create_causal_mask(accept, offset=pos, window_size=window),
            )
            mx.eval(out_exact, out_sdpa, ref, ref_sdpa)
            err = mx.abs(out_exact[:, :, :accept, :] - ref).max().item()
            max_err_seen = max(max_err_seen, err)
            assert err < 1e-4, f"Mismatch at pos={pos}, S={S}, accept={accept}: max_err={err}"
            assert mx.abs(out_sdpa[:, :, :accept, :] - ref_sdpa).max().item() < 1e-3

        # Roll back rejected speculative tokens!
        reject = S - accept
        if reject > 0:
            trimmed = cache.trim(reject)
            assert trimmed == reject
        pos += accept
        assert cache.offset == pos

        # Every few steps after rollback, also verify a clean S=1 probe matches exact reference!
        if reject > 0 and pos < total_target:
            probe_q = q_true[:, :, pos : pos + 1, :]
            probe_k = k_true[:, :, pos : pos + 1, :]
            probe_v = v_true[:, :, pos : pos + 1, :]
            m_probe = create_attention_mask(mx.zeros((B, 1, 1)), cache, window_size=window)
            kc_p, vc_p = cache.update_and_fetch(probe_k, probe_v)
            out_p = _exact_fp64_attention(probe_q, kc_p, vc_p, scale, m_probe)
            out_p_sdpa = scaled_dot_product_attention(probe_q, kc_p, vc_p, cache, scale, m_probe)
            ref_p = _reference_sliding_attention(probe_q, k_true, v_true, pos, window, scale)
            ref_p_sdpa = mx.fast.scaled_dot_product_attention(
                probe_q,
                k_true[:, :, : pos + 1, :],
                v_true[:, :, : pos + 1, :],
                scale=scale,
                mask=create_causal_mask(1, offset=pos, window_size=window),
            )
            mx.eval(out_p, out_p_sdpa, ref_p, ref_p_sdpa)
            err_p = mx.abs(out_p - ref_p).max().item()
            max_err_seen = max(max_err_seen, err_p)
            assert err_p < 1e-4, f"Post-rollback probe mismatch at pos={pos}: max_err={err_p}"
            assert mx.abs(out_p_sdpa - ref_p_sdpa).max().item() < 1e-3
            # Trim the probe back so we exercise consecutive rollback stability too!
            assert cache.trim(1) == 1
            assert cache.offset == pos

    assert pos >= total_target
    assert max_err_seen < 1e-4


def test_rollback_rotating_muse_glimmer_scale_2048():
    """Muse-Glimmer-scale test: window=2048, offset=2040 -> 2056 -> trim 12 -> 2060 -> trim 8.
    Proves `is_trimmable() == True` past 2,048 (fixing upstream RotatingKVCache bug)
    with exact numerical parity against unrolled sliding-window attention!
    """
    mx.random.seed(999)
    B, H_q, H_kv, D = 1, 8, 2, 64
    window = 2048
    max_spec = 32
    scale = D**-0.5

    # Confirm upstream bug exists (documents why RollbackRotatingKVCache is essential)
    upstream = RotatingKVCache(max_size=window, keep=0)
    upstream.offset = 2048
    assert upstream.is_trimmable() is False

    cache = RollbackRotatingKVCache(max_size=window, keep=0, max_spec_tokens=max_spec)

    k_all = mx.random.normal((B, H_kv, 2080, D)).astype(mx.float16)
    v_all = mx.random.normal((B, H_kv, 2080, D)).astype(mx.float16)
    q_all = mx.random.normal((B, H_q, 2080, D)).astype(mx.float16)
    mx.eval(k_all, v_all, q_all)

    # 1. Prefill to offset = 2040
    cache.update_and_fetch(k_all[:, :, :2040, :], v_all[:, :, :2040, :])
    assert cache.offset == 2040
    assert cache.is_trimmable() is True

    # 2. Speculative append 16 tokens -> offset = 2056 (crosses 2048!)
    m1 = create_attention_mask(mx.zeros((B, 16, 1)), cache, window_size=window)
    k1, v1 = cache.update_and_fetch(k_all[:, :, 2040:2056, :], v_all[:, :, 2040:2056, :])
    out1 = _exact_fp64_attention(q_all[:, :, 2040:2056, :], k1, v1, scale, m1)
    out1_sdpa = scaled_dot_product_attention(q_all[:, :, 2040:2056, :], k1, v1, cache, scale, m1)
    ref1 = _reference_sliding_attention(q_all[:, :, 2040:2056, :], k_all, v_all, 2040, window, scale)
    mx.eval(out1, out1_sdpa, ref1)
    assert cache.offset == 2056
    assert cache.is_trimmable() is True  # Upstream would be False here!
    assert mx.abs(out1 - ref1).max().item() < 1e-4
    assert mx.abs(out1_sdpa - ref1).max().item() < 2e-3

    # 3. Trim 12 -> offset = 2044 (tokens 0..7 MUST still be intact!)
    assert cache.trim(12) == 12
    assert cache.offset == 2044
    assert cache.is_trimmable() is True
    kc_after, _ = cache.keys_and_values()
    mx.eval(kc_after)
    assert kc_after.shape[2] == 2044
    assert mx.abs(kc_after[:, :, :8, :] - k_all[:, :, :8, :]).max().item() == 0.0

    # 4. Speculative append 16 tokens -> offset = 2060 (crosses 2048 again!)
    m2 = create_attention_mask(mx.zeros((B, 16, 1)), cache, window_size=window)
    k2, v2 = cache.update_and_fetch(k_all[:, :, 2044:2060, :], v_all[:, :, 2044:2060, :])
    out2 = _exact_fp64_attention(q_all[:, :, 2044:2060, :], k2, v2, scale, m2)
    out2_sdpa = scaled_dot_product_attention(q_all[:, :, 2044:2060, :], k2, v2, cache, scale, m2)
    ref2 = _reference_sliding_attention(q_all[:, :, 2044:2060, :], k_all, v_all, 2044, window, scale)
    mx.eval(out2, out2_sdpa, ref2)
    assert cache.offset == 2060
    assert cache.is_trimmable() is True
    assert mx.abs(out2 - ref2).max().item() < 1e-4
    assert mx.abs(out2_sdpa - ref2).max().item() < 2e-3

    # 5. Trim 8 -> offset = 2052 (live window [4..2051] MUST be 100% intact!)
    assert cache.trim(8) == 8
    assert cache.offset == 2052
    assert cache.is_trimmable() is True
    assert cache.size() == 2048

    # 6. Single-token decode at pos = 2052 must match exact unrolled window [5..2052]
    m3 = create_attention_mask(mx.zeros((B, 1, 1)), cache, window_size=window)
    k3, v3 = cache.update_and_fetch(k_all[:, :, 2052:2053, :], v_all[:, :, 2052:2053, :])
    out3 = _exact_fp64_attention(q_all[:, :, 2052:2053, :], k3, v3, scale, m3)
    out3_sdpa = scaled_dot_product_attention(q_all[:, :, 2052:2053, :], k3, v3, cache, scale, m3)
    ref3 = _reference_sliding_attention(q_all[:, :, 2052:2053, :], k_all, v_all, 2052, window, scale)
    mx.eval(out3, out3_sdpa, ref3)
    assert mx.abs(out3 - ref3).max().item() < 1e-4
    assert mx.abs(out3_sdpa - ref3).max().item() < 2e-3


def test_rollback_rotating_long_prefill_chunked_and_keep_sinks():
    """Verify S > max_size prefill, S > max_spec chunked prefill after wrap, and keep > 0 sinks."""
    mx.random.seed(55)
    B, H_q, H_kv, D = 1, 4, 2, 64
    window = 32
    max_spec = 8
    scale = D**-0.5

    k_all = mx.random.normal((B, H_kv, 120, D)).astype(mx.float16)
    v_all = mx.random.normal((B, H_kv, 120, D)).astype(mx.float16)
    q_all = mx.random.normal((B, H_q, 120, D)).astype(mx.float16)
    mx.eval(k_all, v_all, q_all)

    # Case A: Single-shot prefill S=80 > max_size=32, then chunked prefill S=24 > max_spec=8, then trim 6!
    cache = RollbackRotatingKVCache(max_size=window, keep=0, max_spec_tokens=max_spec)
    m0 = create_attention_mask(mx.zeros((B, 80, 1)), cache, window_size=window)
    k0, v0 = cache.update_and_fetch(k_all[:, :, :80, :], v_all[:, :, :80, :])
    out0 = _exact_fp64_attention(q_all[:, :, :80, :], k0, v0, scale, m0)
    out0_sdpa = scaled_dot_product_attention(q_all[:, :, :80, :], k0, v0, cache, scale, m0)
    ref0 = _reference_sliding_attention(q_all[:, :, :80, :], k_all, v_all, 0, window, scale)
    mx.eval(out0, out0_sdpa, ref0)
    assert mx.abs(out0 - ref0).max().item() < 1e-4
    assert mx.abs(out0_sdpa - ref0).max().item() < 2e-3

    # Chunked prefill S=24 (> max_spec=8) after wrap
    m1 = create_attention_mask(mx.zeros((B, 24, 1)), cache, window_size=window)
    k1, v1 = cache.update_and_fetch(k_all[:, :, 80:104, :], v_all[:, :, 80:104, :])
    out1 = _exact_fp64_attention(q_all[:, :, 80:104, :], k1, v1, scale, m1)
    out1_sdpa = scaled_dot_product_attention(q_all[:, :, 80:104, :], k1, v1, cache, scale, m1)
    ref1 = _reference_sliding_attention(q_all[:, :, 80:104, :], k_all, v_all, 80, window, scale)
    mx.eval(out1, out1_sdpa, ref1)
    assert mx.abs(out1 - ref1).max().item() < 1e-4
    assert mx.abs(out1_sdpa - ref1).max().item() < 2e-3

    # Trim 6 back to 98 -> decode token 98 must match exact sliding window [67..98]
    assert cache.trim(6) == 6
    assert cache.offset == 98
    m2 = create_attention_mask(mx.zeros((B, 1, 1)), cache, window_size=window)
    k2, v2 = cache.update_and_fetch(k_all[:, :, 98:99, :], v_all[:, :, 98:99, :])
    out2 = _exact_fp64_attention(q_all[:, :, 98:99, :], k2, v2, scale, m2)
    out2_sdpa = scaled_dot_product_attention(q_all[:, :, 98:99, :], k2, v2, cache, scale, m2)
    ref2 = _reference_sliding_attention(q_all[:, :, 98:99, :], k_all, v_all, 98, window, scale)
    mx.eval(out2, out2_sdpa, ref2)
    assert mx.abs(out2 - ref2).max().item() < 1e-4
    assert mx.abs(out2_sdpa - ref2).max().item() < 2e-3

    # Case B: Attention sinks keep=4 pinned across wrap + rollback
    sink_cache = RollbackRotatingKVCache(max_size=32, keep=4, max_spec_tokens=8)
    sink_cache.update_and_fetch(k_all[:, :, :70, :], v_all[:, :, :70, :])
    sink_cache.update_and_fetch(k_all[:, :, 70:76, :], v_all[:, :, 70:76, :])
    assert sink_cache.trim(6) == 6
    ks, _ = sink_cache.keys_and_values()
    mx.eval(ks)
    assert ks.shape[2] == 32
    assert mx.abs(ks[:, :, :4, :] - k_all[:, :, :4, :]).max().item() == 0.0
    assert mx.abs(ks[:, :, 4:, :] - k_all[:, :, 42:70, :]).max().item() == 0.0

    # Case C: to_quantized works (upstream raises NotImplementedError!)
    qc = cache.to_quantized(group_size=64, bits=4)
    assert isinstance(qc, QuantizedRollbackKVCache)
    assert qc.max_size == window
    assert qc.offset == cache.offset


# ---------------------------------------------------------------------------
# 3. QuantizedRollbackKVCache (full & sliding) + SDPA compatibility
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("max_size", [None, 32])
def test_quantized_rollback_kv_cache_and_sdpa_compat(max_size):
    mx.random.seed(314)
    B, H_q, H_kv, D = 1, 8, 2, 64
    max_spec = 8
    scale = D**-0.5

    k_all = mx.random.normal((B, H_kv, 80, D)).astype(mx.float16)
    v_all = mx.random.normal((B, H_kv, 80, D)).astype(mx.float16)
    q_all = mx.random.normal((B, H_q, 80, D)).astype(mx.float16)
    mx.eval(k_all, v_all, q_all)

    # Cache A experiences speculative appends + rollbacks; Cache B only sees clean accepted tokens
    cache_a = QuantizedRollbackKVCache(bits=4, group_size=64, max_size=max_size, max_spec_tokens=max_spec)
    cache_b = QuantizedRollbackKVCache(bits=4, group_size=64, max_size=max_size, max_spec_tokens=max_spec)

    # Prefill 40 tokens (past max_size=32 for sliding case!)
    cache_a.update_and_fetch(k_all[:, :, :40, :], v_all[:, :, :40, :])
    cache_b.update_and_fetch(k_all[:, :, :40, :], v_all[:, :, :40, :])

    pos = 40
    for step_idx in range(6):
        assert cache_a.is_trimmable() is True
        # Speculate 6 tokens (3 accepted, 3 rejected junk)
        junk_k = mx.random.normal((B, H_kv, 3, D)).astype(mx.float16) * 20.0
        junk_v = mx.random.normal((B, H_kv, 3, D)).astype(mx.float16) * 20.0
        k_spec = mx.concatenate([k_all[:, :, pos : pos + 3, :], junk_k], axis=2)
        v_spec = mx.concatenate([v_all[:, :, pos : pos + 3, :], junk_v], axis=2)

        ma = create_attention_mask(mx.zeros((B, 6, 1)), cache_a, window_size=max_size)
        ka, va = cache_a.update_and_fetch(k_spec, v_spec)
        # Note: copy q because mlx_lm's quantized_scaled_dot_product_attention scales queries in-place!
        out_a_spec = scaled_dot_product_attention(
            mx.array(q_all[:, :, pos : pos + 6, :]), ka, va, cache_a, scale, ma
        )
        assert cache_a.trim(3) == 3

        mb = create_attention_mask(mx.zeros((B, 3, 1)), cache_b, window_size=max_size)
        kb, vb = cache_b.update_and_fetch(k_all[:, :, pos : pos + 3, :], v_all[:, :, pos : pos + 3, :])
        out_b = scaled_dot_product_attention(
            mx.array(q_all[:, :, pos : pos + 3, :]), kb, vb, cache_b, scale, mb
        )
        mx.eval(out_a_spec, out_b)
        # Note: M=6 vs M=3 quantized_matmul dispatches different FP16 tile shapes (~1 ULP FP16 <= 1e-3),
        # while the underlying rolled-back quantized cache buffers are BIT-FOR-BIT identical (verified below)!
        assert mx.abs(out_a_spec[:, :, :3, :] - out_b).max().item() < 1e-3
        # Verify exact bit-for-bit equality of rolled-back quantized (weights, scales, biases)!
        ka_post, va_post = cache_a.keys_and_values()
        kb_post, vb_post = cache_b.keys_and_values()
        mx.eval(ka_post, va_post, kb_post, vb_post)
        for ta, tb in zip(ka_post + va_post, kb_post + vb_post):
            assert mx.array_equal(ta, tb).item() is True
        pos += 3

    # Verify post-rollback S=1 decode via mlx_lm scaled_dot_product_attention matches bit-for-bit!
    ma1 = create_attention_mask(mx.zeros((B, 1, 1)), cache_a, window_size=max_size)
    mb1 = create_attention_mask(mx.zeros((B, 1, 1)), cache_b, window_size=max_size)
    ka1, va1 = cache_a.update_and_fetch(k_all[:, :, pos : pos + 1, :], v_all[:, :, pos : pos + 1, :])
    kb1, vb1 = cache_b.update_and_fetch(k_all[:, :, pos : pos + 1, :], v_all[:, :, pos : pos + 1, :])
    out_a1 = scaled_dot_product_attention(mx.array(q_all[:, :, pos : pos + 1, :]), ka1, va1, cache_a, scale, ma1)
    out_b1 = scaled_dot_product_attention(mx.array(q_all[:, :, pos : pos + 1, :]), kb1, vb1, cache_b, scale, mb1)
    mx.eval(out_a1, out_b1)
    assert mx.abs(out_a1 - out_b1).max().item() == 0.0
    assert cache_a.nbytes > 0
    assert cache_a.offset == pos + 1

    # Shallow clone COW check
    clone = cache_a.clone_shallow()
    cache_a.update_and_fetch(k_all[:, :, pos + 1 : pos + 2, :], v_all[:, :, pos + 1 : pos + 2, :])
    assert clone.offset == pos + 1
    assert cache_a.offset == pos + 2


# ---------------------------------------------------------------------------
# 4. make_rollback_cache factory across heterogeneous architectures
# ---------------------------------------------------------------------------

def test_make_rollback_cache_factory():
    class _MockMuseGlimmer(nn.Module):
        def make_cache(self):
            # 39 sliding-window layers + 13 global layers (e.g., 3:1 sliding:global)
            return [
                KVCache() if (i + 1) % 4 == 0 else RotatingKVCache(max_size=2048, keep=0)
                for i in range(52)
            ]

    class _MockHybridSSM(nn.Module):
        def make_cache(self):
            return [ArraysCache(size=2), RotatingKVCache(max_size=1024, keep=4), KVCache()]

    class _MockQwen3(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [object() for _ in range(4)]

    muse = _MockMuseGlimmer()
    rb = make_rollback_cache(muse, mode="rollback", max_spec_tokens=32)
    assert len(rb) == 52
    assert sum(isinstance(c, RollbackRotatingKVCache) for c in rb) == 39
    assert sum(isinstance(c, RollbackKVCache) for c in rb) == 13
    assert all(c.is_trimmable() for c in rb)
    assert rb[0].max_size == 2048 and rb[0].capacity == 2080

    qb = make_rollback_cache(muse, mode="quantized", max_spec_tokens=16, kv_bits=4, kv_group_size=64)
    assert all(isinstance(c, QuantizedRollbackKVCache) for c in qb)
    assert qb[0].max_size == 2048 and qb[3].max_size is None

    tq = make_rollback_cache(muse, mode="turboquant", max_spec_tokens=16, kv_bits=3)
    assert all(isinstance(c, TurboQuantFixedKVCache) for c in tq)
    assert tq[0].max_size == 2048 and tq[3].max_size is None

    tq_leg = make_rollback_cache(muse, mode="turboquant_legacy", max_spec_tokens=16, kv_bits=3)
    assert all(isinstance(c, TurboQuantKVCache) for c in tq_leg)
    assert tq_leg[0].max_size == 2048 and tq_leg[3].max_size is None

    hybrid = _MockHybridSSM()
    hc = make_rollback_cache(hybrid, mode="rollback", max_spec_tokens=16)
    assert isinstance(hc[0], ArraysCache)
    assert isinstance(hc[1], RollbackRotatingKVCache) and hc[1].keep == 4
    assert isinstance(hc[2], RollbackKVCache)

    qwen = _MockQwen3()
    qc = make_rollback_cache(qwen, mode="rollback")
    assert len(qc) == 4 and all(isinstance(c, RollbackKVCache) for c in qc)


# ---------------------------------------------------------------------------
# 5. TurboQuant Metal Kernels: FWHT, Compression Ratio, Unbiasedness, Rollback, Benchmark
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("head_dim", [32, 64, 128, 256])
def test_fwht_metal_orthogonality_and_invariance(head_dim):
    mx.random.seed(42 + head_dim)
    B, H_q, H_kv, L = 1, 8, 2, 16
    signs = make_rademacher_signs(H_kv, head_dim, seed=777)
    q = mx.random.normal((B, H_q, L, head_dim)).astype(mx.float32)
    k = mx.random.normal((B, H_kv, L, head_dim)).astype(mx.float32)

    q_rot = fwht_metal(q, signs, n_repeats=H_q // H_kv)
    k_rot = fwht_metal(k, signs, n_repeats=1)
    k_back = fwht_metal(k_rot, signs, post_sign=True, n_repeats=1)

    # Inner-product invariance: <Q(q), Q(k)> == <q, k> (evaluated in exact FP32 NumPy to avoid M5 NAX TF32 rounding!)
    mx.eval(q, k, q_rot, k_rot, k_back)
    assert mx.abs(k - k_back).max().item() < 1e-5
    q_np = np.array(q, dtype=np.float32)
    k_np = np.repeat(np.array(k, dtype=np.float32), H_q // H_kv, axis=1)
    qr_np = np.array(q_rot, dtype=np.float32)
    kr_np = np.repeat(np.array(k_rot, dtype=np.float32), H_q // H_kv, axis=1)
    dot_orig = np.matmul(q_np, np.swapaxes(k_np, -1, -2))
    dot_rot = np.matmul(qr_np, np.swapaxes(kr_np, -1, -2))
    assert float(np.abs(dot_orig - dot_rot).max()) < 1e-4


def test_turboquant_compression_ratio_vs_fp16():
    """Verify exact compressed footprint (~3.25-4.25 bits/channel = ~4x-5x compression vs FP16)."""
    mx.random.seed(11)
    B, H_kv, L, D = 1, 4, 4096, 128
    k = mx.random.normal((B, H_kv, L, D)).astype(mx.float16)
    v = mx.random.normal((B, H_kv, L, D)).astype(mx.float16)
    mx.eval(k, v)
    fp16_bytes = k.nbytes + v.nbytes  # 4,194,304 bytes (4.0 MiB)

    # bits=3 (2b Polar + 1b QJL for K = 3.25 bpc; 3b Polar for V = 3.125 bpc; avg = 3.1875 bpc -> 5.02x!)
    tq3 = TurboQuantKVCache(bits=3)
    tq3.update_and_fetch(k, v)
    ratio_3 = fp16_bytes / tq3.nbytes
    bpc_3 = tq3.bits_per_channel
    assert 4.8 <= ratio_3 <= 5.2, f"Expected ~5.02x compression for bits=3, got {ratio_3:.2f}x"
    assert 3.1 <= bpc_3 <= 3.3, f"Expected ~3.19 bpc for bits=3, got {bpc_3:.3f}"

    # bits=3, key_mse_bits=3 (3b Polar + 1b QJL for K = 4.25 bpc; 3b Polar for V = 3.125 bpc; avg = 3.6875 -> 4.34x!)
    tq3p = TurboQuantKVCache(bits=3, key_mse_bits=3)
    tq3p.update_and_fetch(k, v)
    ratio_3p = fp16_bytes / tq3p.nbytes
    bpc_3p = tq3p.bits_per_channel
    assert 4.2 <= ratio_3p <= 4.5, f"Expected ~4.34x compression, got {ratio_3p:.2f}x"
    assert 3.6 <= bpc_3p <= 3.8

    # bits=4 (3b Polar + 1b QJL for K = 4.25 bpc; 4b Polar for V = 4.125 bpc; avg = 4.1875 -> 3.82x!)
    tq4 = TurboQuantKVCache(bits=4)
    tq4.update_and_fetch(k, v)
    ratio_4 = fp16_bytes / tq4.nbytes
    bpc_4 = tq4.bits_per_channel
    assert 3.7 <= ratio_4 <= 4.0, f"Expected ~3.82x compression for bits=4, got {ratio_4:.2f}x"
    assert 4.1 <= bpc_4 <= 4.3

    print(
        f"\n[TurboQuant Compression @ D=128, L=4096, H_kv=4] "
        f"FP16={fp16_bytes/1e6:.2f}MB | "
        f"bits=3: {tq3.nbytes/1e6:.2f}MB ({ratio_3:.2f}x, {bpc_3:.3f} bpc) | "
        f"bits=3+3bK: {tq3p.nbytes/1e6:.2f}MB ({ratio_3p:.2f}x, {bpc_3p:.3f} bpc) | "
        f"bits=4: {tq4.nbytes/1e6:.2f}MB ({ratio_4:.2f}x, {bpc_4:.3f} bpc)"
    )


def test_turboquant_unbiased_inner_product_beats_naive_3bit_uniform():
    """Prove PolarQuant + 1-bit QJL is unbiased and has strictly lower bias & cosine error
    than naive 3-bit uniform quantization at 3-bit budget on realistic outlier-channel LLM keys!
    """
    rng = np.random.default_rng(2026)
    B, H_q, H_kv, L_k, L_q, D = 1, 4, 4, 2048, 64, 128

    # Realistic LLM keys with massive outlier channels (common in Llama/Qwen/Gemma)
    k_np = rng.standard_normal((B, H_kv, L_k, D)).astype(np.float32)
    k_np[..., :4] *= 10.0
    k_np[..., 4:12] *= 3.0
    # Queries correlated with keys + general queries
    q_np = rng.standard_normal((B, H_q, L_q, D)).astype(np.float32)
    q_np[..., :4] *= 2.5

    q_mx = mx.array(q_np, dtype=mx.float16)
    k_mx = mx.array(k_np, dtype=mx.float16)
    v_mx = mx.zeros_like(k_mx)

    true_scores = np.matmul(q_np, np.swapaxes(k_np, -1, -2))  # (B, H, L_q, L_k)
    # Self inner-product <k, k> directly measures MSE contraction bias E[<k, k_hat> - <k, k>]!
    true_self = np.sum(k_np * k_np, axis=-1)

    # 1. Naive 3-bit uniform quantization (symmetric per-token, 8 levels in [-maxabs, maxabs])
    k_abs = np.max(np.abs(k_np), axis=-1, keepdims=True)
    sc_sym = np.maximum(k_abs / 3.5, 1e-8)
    k_u3_sym = np.clip(np.round(k_np / sc_sym), -4, 3) * sc_sym
    scores_u3_sym = np.matmul(q_np, np.swapaxes(k_u3_sym, -1, -2))
    self_u3_sym = np.sum(k_np * k_u3_sym, axis=-1)

    # 2. Naive 3-bit affine uniform quantization (per-token min-max, 8 levels)
    k_min = k_np.min(axis=-1, keepdims=True)
    k_max = k_np.max(axis=-1, keepdims=True)
    sc_aff = np.maximum((k_max - k_min) / 7.0, 1e-8)
    k_u3_aff = np.round((k_np - k_min) / sc_aff) * sc_aff + k_min
    scores_u3_aff = np.matmul(q_np, np.swapaxes(k_u3_aff, -1, -2))

    # 3. PolarQuant 2-bit WITHOUT QJL (shows contraction bias!)
    tq_no_qjl = TurboQuantKVCache(bits=2, use_qjl=False, key_mse_bits=2)
    k_nq, _ = tq_no_qjl.update_and_fetch(k_mx, v_mx)
    scores_nq = np.array(
        turboquant_qk_scores(
            q_mx, *k_nq, tq_no_qjl._k_signs, tq_no_qjl._k_qjl_signs, mse_bits=2, scale=1.0, use_qjl=False
        )
    )
    self_nq = np.array(
        turboquant_qk_scores(
            k_mx[:, :, :256, :],
            *tuple(x[:, :, :256, :] if x.ndim == 4 else x[:, :, :256] for x in k_nq),
            tq_no_qjl._k_signs,
            tq_no_qjl._k_qjl_signs,
            mse_bits=2,
            scale=1.0,
            use_qjl=False,
        )
    )
    self_nq_diag = np.diagonal(self_nq, axis1=-2, axis2=-1)

    # 4. Full TurboQuant 3-bit (2-bit PolarQuant + 1-bit QJL = 3.25 bpc!)
    tq3 = TurboQuantKVCache(bits=3, use_qjl=True)
    k_tq3, _ = tq3.update_and_fetch(k_mx, v_mx)
    scores_tq3 = np.array(
        turboquant_qk_scores(
            q_mx, *k_tq3, tq3._k_signs, tq3._k_qjl_signs, mse_bits=tq3.key_mse_bits, scale=1.0, use_qjl=True
        )
    )
    self_tq3 = np.array(
        turboquant_qk_scores(
            k_mx[:, :, :256, :],
            *tuple(x[:, :, :256, :] if x.ndim == 4 else x[:, :, :256] for x in k_tq3),
            tq3._k_signs,
            tq3._k_qjl_signs,
            mse_bits=tq3.key_mse_bits,
            scale=1.0,
            use_qjl=True,
        )
    )
    self_tq3_diag = np.diagonal(self_tq3, axis1=-2, axis2=-1)

    # 5. Full TurboQuant 4-bit (3-bit PolarQuant + 1-bit QJL = 4.25 bpc!)
    tq4 = TurboQuantKVCache(bits=4, use_qjl=True)
    k_tq4, _ = tq4.update_and_fetch(k_mx, v_mx)
    scores_tq4 = np.array(
        turboquant_qk_scores(
            q_mx, *k_tq4, tq4._k_signs, tq4._k_qjl_signs, mse_bits=tq4.key_mse_bits, scale=1.0, use_qjl=True
        )
    )

    def _metrics(est: np.ndarray, ref: np.ndarray) -> tuple[float, float, float]:
        err = est - ref
        rel_rmse = float(np.sqrt(np.mean(err**2)) / np.std(ref))
        cos = np.sum(est * ref, axis=-1) / (
            np.linalg.norm(est, axis=-1) * np.linalg.norm(ref, axis=-1) + 1e-12
        )
        cos_err = float(1.0 - np.mean(cos))
        mean_bias = float(abs(np.mean(err)) / np.std(ref))
        return mean_bias, rel_rmse, cos_err

    _, rmse_sym, cos_sym = _metrics(scores_u3_sym, true_scores)
    _, rmse_aff, cos_aff = _metrics(scores_u3_aff, true_scores)
    _, rmse_nq, cos_nq = _metrics(scores_nq, true_scores)
    _, rmse_tq3, cos_tq3 = _metrics(scores_tq3, true_scores)
    _, rmse_tq4, cos_tq4 = _metrics(scores_tq4, true_scores)

    bias_sym = float(abs(np.mean(self_u3_sym - true_self)) / np.mean(true_self))
    bias_nq = float(abs(np.mean(self_nq_diag - true_self[..., :256])) / np.mean(true_self[..., :256]))
    bias_tq3 = float(abs(np.mean(self_tq3_diag - true_self[..., :256])) / np.mean(true_self[..., :256]))

    print(
        f"\n[Dot-Product Accuracy @ D=128, L=2048, Outlier Keys]\n"
        f"  Naive 3b symm uniform : self_bias={bias_sym:.5f}, rel_rmse={rmse_sym:.5f}, cos_err={cos_sym:.5f}\n"
        f"  Naive 3b aff  uniform : rel_rmse={rmse_aff:.5f}, cos_err={cos_aff:.5f}\n"
        f"  Polar 2b (no QJL)     : self_bias={bias_nq:.5f}, rel_rmse={rmse_nq:.5f}, cos_err={cos_nq:.5f}\n"
        f"  TurboQuant 3b (+QJL)  : self_bias={bias_tq3:.5f}, rel_rmse={rmse_tq3:.5f}, cos_err={cos_tq3:.5f}\n"
        f"  TurboQuant 4b (+QJL)  : rel_rmse={rmse_tq4:.5f}, cos_err={cos_tq4:.5f}"
    )

    # Assertions:
    # 1. 1-bit QJL dramatically eliminates PolarQuant's MSE contraction bias!
    assert bias_tq3 < 0.015, f"TurboQuant 3b should be unbiased, got self_bias={bias_tq3}"
    assert bias_tq3 < bias_nq * 0.25, f"QJL should slash contraction bias ({bias_tq3} vs {bias_nq})"
    # 2. TurboQuant 3b strictly beats BOTH naive 3-bit uniform quantizers in bias, RMSE, and cosine error!
    assert bias_tq3 < bias_sym
    assert cos_tq3 < cos_sym * 0.45
    assert cos_tq3 < cos_aff * 0.45
    assert rmse_tq3 < rmse_aff * 0.65
    # 3. TurboQuant 4b achieves ultra-low cosine error (< 0.015)
    assert cos_tq4 < 0.015


def test_turboquant_fused_pv_matches_dequant_v():
    """Verify fused Metal `turboquant_pv_weighted_sum` + single inverse FWHT matches
    explicit `probs @ turboquant_dequant_v(..., unrotate=True)` to < 1e-4!
    """
    mx.random.seed(88)
    B, H_q, H_kv, L_q, L_k, D = 1, 8, 2, 4, 512, 128
    k = mx.random.normal((B, H_kv, L_k, D)).astype(mx.float16)
    v = mx.random.normal((B, H_kv, L_k, D)).astype(mx.float16)
    logits = mx.random.normal((B, H_q, L_q, L_k)).astype(mx.float32)
    probs = mx.softmax(logits, axis=-1, precise=True)

    tq = TurboQuantKVCache(bits=3)
    _, (v_codes, v_norms) = tq.update_and_fetch(k, v)

    # Path 1: fused Metal PV + single inverse FWHT
    out_rot = turboquant_pv_weighted_sum(probs, v_codes, v_norms, v_bits=tq.value_bits, head_dim=D)
    out_fused = fwht_metal(
        out_rot, tq._v_signs, scale=1.0 / math.sqrt(D), post_sign=True, n_repeats=H_q // H_kv, output_dtype=mx.float32
    )

    # Path 2: explicit dequantize V back to unrotated space + exact FP32 NumPy matmul
    v_deq = turboquant_dequant_v(
        v_codes, v_norms, v_bits=tq.value_bits, head_dim=D, v_signs=tq._v_signs, unrotate=True, dtype=mx.float32
    )
    mx.eval(out_fused, probs, v_deq)
    v_rep_np = np.repeat(np.array(v_deq, dtype=np.float32), H_q // H_kv, axis=1)
    out_ref_np = np.matmul(np.array(probs, dtype=np.float32), v_rep_np)
    max_diff = float(np.abs(np.array(out_fused, dtype=np.float32) - out_ref_np).max())
    assert max_diff < 1e-5, f"Fused PV vs dequant V mismatch: {max_diff}"


@pytest.mark.parametrize("max_size", [None, 32])
def test_turboquant_o1_rollback_exact_parity(max_size):
    """Verify TurboQuantKVCache O(1) rollback (global & sliding wrap-around) produces
    identical attention output to a clean cache that never saw rejected speculative tokens!
    """
    mx.random.seed(505)
    B, H_q, H_kv, D = 1, 8, 2, 128
    max_spec = 8
    scale = D**-0.5

    k_all = mx.random.normal((B, H_kv, 96, D)).astype(mx.float16)
    v_all = mx.random.normal((B, H_kv, 96, D)).astype(mx.float16)
    q_all = mx.random.normal((B, H_q, 96, D)).astype(mx.float16)
    mx.eval(k_all, v_all, q_all)

    cache_a = TurboQuantKVCache(bits=3, max_size=max_size, max_spec_tokens=max_spec, seed=12345)
    cache_b = TurboQuantKVCache(bits=3, max_size=max_size, max_spec_tokens=max_spec, seed=12345)

    # Prefill 44 tokens (past max_size=32 for sliding case!)
    cache_a.update_and_fetch(k_all[:, :, :44, :], v_all[:, :, :44, :])
    cache_b.update_and_fetch(k_all[:, :, :44, :], v_all[:, :, :44, :])

    pos = 44
    for _ in range(8):
        assert cache_a.is_trimmable() is True
        junk_k = mx.random.normal((B, H_kv, 4, D)).astype(mx.float16) * 25.0
        junk_v = mx.random.normal((B, H_kv, 4, D)).astype(mx.float16) * 25.0
        k_spec = mx.concatenate([k_all[:, :, pos : pos + 3, :], junk_k], axis=2)
        v_spec = mx.concatenate([v_all[:, :, pos : pos + 3, :], junk_v], axis=2)

        ma = cache_a.make_mask(7, window_size=max_size)
        ka, va = cache_a.update_and_fetch(k_spec, v_spec)
        out_a_spec = cache_a.attention(q_all[:, :, pos : pos + 7, :], scale=scale, mask=ma, keys=ka, values=va)
        assert cache_a.trim(4) == 4

        mb = cache_b.make_mask(3, window_size=max_size)
        kb, vb = cache_b.update_and_fetch(k_all[:, :, pos : pos + 3, :], v_all[:, :, pos : pos + 3, :])
        out_b = cache_b.attention(q_all[:, :, pos : pos + 3, :], scale=scale, mask=mb, keys=kb, values=vb)
        mx.eval(out_a_spec, out_b)
        assert mx.abs(out_a_spec[:, :, :3, :] - out_b).max().item() < 1e-4
        pos += 3

    # Post-rollback decode probe (S=1)
    ma1 = cache_a.make_mask(1, window_size=max_size)
    mb1 = cache_b.make_mask(1, window_size=max_size)
    cache_a.update_and_fetch(k_all[:, :, pos : pos + 1, :], v_all[:, :, pos : pos + 1, :])
    cache_b.update_and_fetch(k_all[:, :, pos : pos + 1, :], v_all[:, :, pos : pos + 1, :])
    out_a1 = cache_a.attention(q_all[:, :, pos : pos + 1, :], scale=scale, mask=ma1)
    out_b1 = cache_b.attention(q_all[:, :, pos : pos + 1, :], scale=scale, mask=mb1)
    mx.eval(out_a1, out_b1)
    assert mx.abs(out_a1 - out_b1).max().item() < 1e-5

    # State roundtrip & shallow clone COW check
    clone = cache_a.clone_shallow()
    cache_a.update_and_fetch(k_all[:, :, pos + 1 : pos + 2, :], v_all[:, :, pos + 1 : pos + 2, :])
    assert clone.offset == pos + 1
    assert cache_a.offset == pos + 2
    restored = TurboQuantKVCache.from_state(clone.state)
    out_r = restored.attention(q_all[:, :, pos : pos + 1, :], scale=scale, mask=mb1)
    mx.eval(out_r)
    assert mx.abs(out_r - out_b1).max().item() < 1e-5


def test_turboquant_microbenchmark_d128_l4096():
    """Microbenchmark attention latency & memory on Apple Silicon M5 Pro (`head_dim=128, L=4096`)."""
    mx.random.seed(7)
    B, H_q, H_kv, L, D = 1, 32, 4, 4096, 128
    scale = D**-0.5

    k_fp16 = mx.random.normal((B, H_kv, L, D)).astype(mx.float16)
    v_fp16 = mx.random.normal((B, H_kv, L, D)).astype(mx.float16)
    q_dec = mx.random.normal((B, H_q, 1, D)).astype(mx.float16)
    q_spec = mx.random.normal((B, H_q, 16, D)).astype(mx.float16)
    mx.eval(k_fp16, v_fp16, q_dec, q_spec)

    tq3 = TurboQuantKVCache(bits=3)
    tq3.update_and_fetch(k_fp16, v_fp16)
    tq4 = TurboQuantKVCache(bits=4)
    tq4.update_and_fetch(k_fp16, v_fp16)
    mx.eval(tq3.keys, tq3.values, tq4.keys, tq4.values)

    def _bench(fn, warmup=5, iters=30) -> float:
        for _ in range(warmup):
            out = fn()
            mx.eval(out)
        t0 = time.perf_counter()
        for _ in range(iters):
            out = fn()
            mx.eval(out)
        return (time.perf_counter() - t0) * 1000.0 / iters

    fp16_dec_ms = _bench(
        lambda: mx.fast.scaled_dot_product_attention(q_dec, k_fp16, v_fp16, scale=scale)
    )
    tq3_dec_ms = _bench(lambda: tq3.attention(q_dec, scale=scale))
    tq4_dec_ms = _bench(lambda: tq4.attention(q_dec, scale=scale))

    mask_spec = create_causal_mask(16, offset=L - 16)
    mx.eval(mask_spec)
    fp16_spec_ms = _bench(
        lambda: mx.fast.scaled_dot_product_attention(q_spec, k_fp16, v_fp16, scale=scale, mask=mask_spec)
    )
    tq3_spec_ms = _bench(lambda: tq3.attention(q_spec, scale=scale, mask=mask_spec))

    # End-to-end attention output cosine similarity vs FP16 SDPA
    ref_out = mx.fast.scaled_dot_product_attention(q_dec, k_fp16, v_fp16, scale=scale)
    tq3_out = tq3.attention(q_dec, scale=scale)
    tq4_out = tq4.attention(q_dec, scale=scale)
    mx.eval(ref_out, tq3_out, tq4_out)

    def _cos_sim(a: mx.array, b: mx.array) -> float:
        af = a.astype(mx.float32).reshape(-1)
        bf = b.astype(mx.float32).reshape(-1)
        return float((mx.sum(af * bf) / (mx.sqrt(mx.sum(af * af)) * mx.sqrt(mx.sum(bf * bf)) + 1e-12)).item())

    cos3 = _cos_sim(tq3_out, ref_out)
    cos4 = _cos_sim(tq4_out, ref_out)

    fp16_mb = (k_fp16.nbytes + v_fp16.nbytes) / (1024**2)
    tq3_mb = tq3.nbytes / (1024**2)
    tq4_mb = tq4.nbytes / (1024**2)

    print(
        f"\n[M5 Pro Microbenchmark @ H_q=32, H_kv=4, D=128, L=4096]\n"
        f"  Memory  : FP16={fp16_mb:.2f} MiB | TQ3={tq3_mb:.2f} MiB ({fp16_mb/tq3_mb:.2f}x) | TQ4={tq4_mb:.2f} MiB ({fp16_mb/tq4_mb:.2f}x)\n"
        f"  Decode1 : FP16={fp16_dec_ms:.3f} ms | TQ3={tq3_dec_ms:.3f} ms | TQ4={tq4_dec_ms:.3f} ms\n"
        f"  Spec16  : FP16={fp16_spec_ms:.3f} ms | TQ3={tq3_spec_ms:.3f} ms\n"
        f"  OutCos  : TQ3={cos3:.4f} | TQ4={cos4:.4f}"
    )

    assert tq3_dec_ms < 10.0  # Sanity check: sub-millisecond / low-ms GPU execution
    assert cos3 > 0.85
    assert cos4 > 0.95
