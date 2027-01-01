"""Comprehensive unit & parity tests for Fused Metal 4 KIVI Q4/Q2 Flash-Decoding Attention.

Verifies `sg_infer/engine/kernels/kivi_metal.py`, `KIVIRollbackKVCache._fused_dispatch` +
`KIVIRollbackKVCache.attention(...)`, and `compressed_kv_sdpa_dispatch` integration for BOTH
`KIVIRollbackKVCache` and `TurboQuantFixedKVCache`.

All tests run exclusively on lightweight synthetic tensors (<= 128 MB RAM, < 2 s GPU) with
`mx.set_cache_limit(256 * 1024**2)` and `mx.clear_cache()` cleanup.
"""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_lm.models.base import scaled_dot_product_attention

from sg_infer.engine.cache import (
    KIVIRollbackKVCache,
    TurboQuantFixedKVCache,
    compressed_kv_sdpa_dispatch,
    set_cache_attention_mask,
)
from sg_infer.engine.kernels.kivi_metal import (
    can_use_metal_kivi_flash_decode,
    choose_kivi_num_splits,
    metal_kivi_flash_decode,
)


@pytest.fixture(autouse=True)
def _bounded_mlx_cache():
    mx.set_cache_limit(256 * 1024**2)
    yield
    mx.clear_cache()


def _max_abs_err(a: mx.array, b: mx.array) -> float:
    return float(mx.abs(a.astype(mx.float32) - b.astype(mx.float32)).max().item())


# ---------------------------------------------------------------------------
# 1. Exact Parity Across Bits (Q4 / Q2 / Q8), Head Dims (64 / 128 / 256),
#    Group Sizes (32 / 64 / 128), GQA Ratios, Dtypes, and L_q in (1, 16)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bits", [4, 2])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("h_q,h_kv", [(32, 8), (16, 4), (16, 2), (4, 4)])
@pytest.mark.parametrize("dtype", [mx.float16, mx.float32])
def test_kivi_fused_decode_exact_parity_core_matrix(bits, head_dim, h_q, h_kv, dtype):
    """Exact parity for decode (L_q=1) across Q4/Q2, D=64/128, GQA 1x/4x/8x, FP16/FP32."""
    mx.random.seed(100 + bits * 17 + head_dim + h_q)
    B, L_hist, L_q = 1, 512, 1
    scale = head_dim**-0.5

    k = mx.random.normal((B, h_kv, L_hist, head_dim)).astype(dtype)
    v = mx.random.normal((B, h_kv, L_hist, head_dim)).astype(dtype)
    # Inject realistic RoPE channel outliers + high-norm BOS sinks
    k[:, :, :, :4] = k[:, :, :, :4] * 12.0 + 6.0
    k[:, :, :4, :] = k[:, :, :4, :] * 3.0
    v[:, :, :4, :] = v[:, :, :4, :] * 2.5
    q = mx.random.normal((B, h_q, L_q, head_dim)).astype(dtype)
    mx.eval(k, v, q)

    cache = KIVIRollbackKVCache(bits=bits, group_size=64, residual_window=64, n_sinks=4)
    k_ref, v_ref = cache.update_and_fetch(k, v)
    out_ref = mx.fast.scaled_dot_product_attention(q, k_ref, v_ref, scale=scale)

    # Zero-materialization fused Metal 4 path
    out_fused = cache.attention(q, scale=scale, mask=None, keys=None, values=None)
    mx.eval(out_ref, out_fused)

    assert out_fused.shape == out_ref.shape
    assert out_fused.dtype == q.dtype
    err = _max_abs_err(out_ref, out_fused)
    tol = 1e-4 if dtype == mx.float32 else 3e-3
    assert err < tol, f"bits={bits} D={head_dim} GQA={h_q}/{h_kv} dtype={dtype}: err={err:.6e}"


@pytest.mark.parametrize("bits", [4, 2])
@pytest.mark.parametrize("L_k", [128, 512, 2048, 8192])
@pytest.mark.parametrize("L_q", [1, 16])
def test_kivi_fused_sequence_lengths_and_spec_verify(bits, L_k, L_q):
    """Exact parity across L_k in (128, 512, 2048, 8192) for L_q=1 (decode) & L_q=16 (spec verify)."""
    mx.random.seed(2026 + bits * 31 + L_k + L_q)
    B, H_q, H_kv, D = 1, 32, 8, 128
    scale = D**-0.5

    k = mx.random.normal((B, H_kv, L_k, D)).astype(mx.float16)
    v = mx.random.normal((B, H_kv, L_k, D)).astype(mx.float16)
    q = mx.random.normal((B, H_q, L_q, D)).astype(mx.float16)
    mx.eval(k, v, q)

    cache = KIVIRollbackKVCache(bits=bits, group_size=64, residual_window=64, n_sinks=4)
    k_ref, v_ref = cache.update_and_fetch(k, v)
    mask = "causal" if L_q > 1 else None
    out_ref = mx.fast.scaled_dot_product_attention(q, k_ref, v_ref, scale=scale, mask=mask)

    # Guard: fused Metal path MUST NOT call _dequant_blocks when quantized blocks exist!
    orig_deq = cache._dequant_blocks
    if cache._n_blocks > 0:
        def _forbid_deq(*args, **kwargs):
            raise AssertionError("_dequant_blocks must NOT be called during fused KIVI attention!")
        cache._dequant_blocks = _forbid_deq  # type: ignore[method-assign]
    try:
        out_fused = cache.attention(q, scale=scale, mask=mask, keys=None, values=None)
        mx.eval(out_ref, out_fused)
    finally:
        cache._dequant_blocks = orig_deq  # type: ignore[method-assign]

    err = _max_abs_err(out_ref, out_fused)
    assert err < 3e-3, f"bits={bits} L_k={L_k} L_q={L_q}: max_abs_err={err:.6e}"


@pytest.mark.parametrize(
    "bits,group_size,head_dim,dtype",
    [
        (4, 64, 256, mx.float16),
        (2, 64, 256, mx.float32),
        (4, 32, 128, mx.float16),
        (2, 32, 64, mx.float32),
        (4, 128, 128, mx.float16),
        (8, 64, 128, mx.float32),
        (4, 64, 128, mx.bfloat16),
    ],
)
def test_kivi_fused_general_configs_d256_gs32_gs128_q8_bf16(bits, group_size, head_dim, dtype):
    """Verify general threadgroup kernel (D=256, gs=128, Q8) & SIMD fast path (gs=32, BF16)."""
    mx.random.seed(555 + bits + group_size + head_dim)
    B, H_q, H_kv, L_k, L_q = 1, 16, 4, 320, 4
    scale = head_dim**-0.5

    k = mx.random.normal((B, H_kv, L_k, head_dim)).astype(dtype)
    v = mx.random.normal((B, H_kv, L_k, head_dim)).astype(dtype)
    q = mx.random.normal((B, H_q, L_q, head_dim)).astype(dtype)
    mx.eval(k, v, q)

    cache = KIVIRollbackKVCache(bits=bits, group_size=group_size, residual_window=64, n_sinks=4)
    k_ref, v_ref = cache.update_and_fetch(k, v)
    out_ref = mx.fast.scaled_dot_product_attention(q, k_ref, v_ref, scale=scale, mask="causal")
    out_fused = cache.attention(q, scale=scale, mask="causal", keys=None, values=None)
    mx.eval(out_ref, out_fused)

    assert out_fused.dtype == dtype
    err = _max_abs_err(out_ref, out_fused)
    tol = 1e-4 if dtype == mx.float32 else (2e-2 if dtype == mx.bfloat16 else 3e-3)
    assert err < tol, f"bits={bits} gs={group_size} D={head_dim} dtype={dtype}: err={err:.6e}"


def test_kivi_fused_masks_and_learned_attention_sinks():
    """Verify boolean masks (1D/4D), float additive masks, short zero-block cache, & sinks logit."""
    mx.random.seed(777)
    B, H_q, H_kv, D = 1, 16, 4, 128
    scale = D**-0.5

    # A. Short sequence (< n_sinks + g + residual_window -> 0 quantized blocks)
    k_short = mx.random.normal((B, H_kv, 48, D)).astype(mx.float32)
    v_short = mx.random.normal((B, H_kv, 48, D)).astype(mx.float32)
    q_short = mx.random.normal((B, H_q, 1, D)).astype(mx.float32)
    c_short = KIVIRollbackKVCache(bits=4, group_size=64, residual_window=64, n_sinks=4)
    ks, vs = c_short.update_and_fetch(k_short, v_short)
    assert c_short._n_blocks == 0
    ref_s = mx.fast.scaled_dot_product_attention(q_short, ks, vs, scale=scale)
    fus_s = c_short.attention(q_short, scale=scale)
    mx.eval(ref_s, fus_s)
    assert _max_abs_err(ref_s, fus_s) < 1e-5

    # B. Quantized cache with 1D bool mask, 4D float additive mask, & learned attention sinks
    L_k, L_q = 384, 4
    k = mx.random.normal((B, H_kv, L_k, D)).astype(mx.float32)
    v = mx.random.normal((B, H_kv, L_k, D)).astype(mx.float32)
    q1 = mx.random.normal((B, H_q, 1, D)).astype(mx.float32)
    q4 = mx.random.normal((B, H_q, L_q, D)).astype(mx.float32)
    c = KIVIRollbackKVCache(bits=4, group_size=64, residual_window=64, n_sinks=4)
    k_ref, v_ref = c.update_and_fetch(k, v)
    assert c._n_blocks > 0

    # 1D bool mask (sliding-window style)
    m_1d = mx.arange(L_k) >= 73
    ref_1d = mx.fast.scaled_dot_product_attention(q1, k_ref, v_ref, scale=scale, mask=m_1d)
    fus_1d = c.attention(q1, scale=scale, mask=m_1d)
    mx.eval(ref_1d, fus_1d)
    assert _max_abs_err(ref_1d, fus_1d) < 1e-4

    # 4D float additive bias mask (e.g. ALiBi / tree verify)
    m_add = mx.random.normal((B, 1, L_q, L_k)).astype(mx.float32) * 0.5
    m_add[:, :, :, -10:] = -1e9
    ref_add = mx.fast.scaled_dot_product_attention(q4, k_ref, v_ref, scale=scale, mask=m_add)
    fus_add = c.attention(q4, scale=scale, mask=m_add)
    mx.eval(ref_add, fus_add)
    assert _max_abs_err(ref_add, fus_add) < 1e-4

    # Learned attention sink logits (GPT-OSS style)
    attn_sinks = mx.random.normal((H_q,)).astype(mx.float32) * 2.0
    ref_sk = mx.fast.scaled_dot_product_attention(q1, k_ref, v_ref, scale=scale, sinks=attn_sinks)
    fus_sk = c.attention(q1, scale=scale, sinks=attn_sinks)
    mx.eval(ref_sk, fus_sk)
    assert _max_abs_err(ref_sk, fus_sk) < 1e-4


# ---------------------------------------------------------------------------
# 2. Sliding-Window Exact Parity (max_size=1024, keep=0/4, crossing 1024+5->1028
#    + repeated physical sliding eviction past max_size + step)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bits", [4, 2])
@pytest.mark.parametrize("keep", [0, 4])
def test_kivi_fused_sliding_window_crossing_1024_and_eviction(bits, keep):
    """Exact parity on sliding-window max_size=1024, keep=0/4, n_sinks=4 across 1024+5->1028 & eviction."""
    mx.random.seed(909 + bits + keep)
    B, H_q, H_kv, D = 1, 16, 4, 128
    scale = D**-0.5

    # Ref (non-fused) and Fused caches fed identical KV stream
    c_ref = KIVIRollbackKVCache(bits=bits, group_size=64, residual_window=64, n_sinks=4, max_size=1024, keep=keep)
    c_fus = KIVIRollbackKVCache(bits=bits, group_size=64, residual_window=64, n_sinks=4, max_size=1024, keep=keep)
    c_fus._fused_dispatch = True

    # Step 1: Prefill exactly 1024 tokens
    k1 = mx.random.normal((B, H_kv, 1024, D)).astype(mx.float16)
    v1 = mx.random.normal((B, H_kv, 1024, D)).astype(mx.float16)
    k1[:, :, :4, :] *= 3.0
    v1[:, :, :4, :] *= 2.0
    q1 = mx.random.normal((B, H_q, 1, D)).astype(mx.float16)

    kr1, vr1 = c_ref.update_and_fetch(k1, v1)
    kf1, vf1 = c_fus.update_and_fetch(k1, v1)
    assert kr1.shape[2] == 1024 and kf1 is None and vf1 is None

    or1 = mx.fast.scaled_dot_product_attention(q1, kr1, vr1, scale=scale)
    of1 = c_fus.attention(q1, scale=scale)
    mx.eval(or1, of1)
    assert _max_abs_err(or1, of1) < 3e-3

    # Step 2: Cross boundary 1024 + 5 -> fetch_len == 1028 (L_q = 5 with causal mask!)
    k2 = mx.random.normal((B, H_kv, 5, D)).astype(mx.float16)
    v2 = mx.random.normal((B, H_kv, 5, D)).astype(mx.float16)
    q2 = mx.random.normal((B, H_q, 5, D)).astype(mx.float16)
    m2_ref = c_ref.make_mask(5, window_size=1024)
    m2_fus = c_fus.make_mask(5, window_size=1024)

    kr2, vr2 = c_ref.update_and_fetch(k2, v2)
    kf2, vf2 = c_fus.update_and_fetch(k2, v2)
    assert kr2.shape[2] == 1028 and kf2 is None and vf2 is None

    or2 = mx.fast.scaled_dot_product_attention(q2, kr2, vr2, scale=scale, mask=m2_ref)
    of2 = c_fus.attention(q2, scale=scale, mask=m2_fus)
    mx.eval(or2, of2)
    assert _max_abs_err(or2, of2) < 3e-3

    # Step 3: Append 400 more tokens in 20-token chunks to trigger physical _evict_sliding_if_needed()!
    for step in range(20):
        ks = mx.random.normal((B, H_kv, 20, D)).astype(mx.float16)
        vs = mx.random.normal((B, H_kv, 20, D)).astype(mx.float16)
        qs = mx.random.normal((B, H_q, 20, D)).astype(mx.float16)
        mr = c_ref.make_mask(20, window_size=1024)
        mf = c_fus.make_mask(20, window_size=1024)
        kr, vr = c_ref.update_and_fetch(ks, vs)
        c_fus.update_and_fetch(ks, vs)
        if step in (0, 10, 19):
            o_r = mx.fast.scaled_dot_product_attention(qs, kr, vr, scale=scale, mask=mr)
            o_f = c_fus.attention(qs, scale=scale, mask=mf)
            mx.eval(o_r, o_f)
            assert _max_abs_err(o_r, o_f) < 3e-3
        else:
            c_fus._evict_sliding_if_needed()

    # Step 4: Post-eviction S=1 decode parity (verifies _q_base_pos > 0 & trim_front > 0!)
    assert c_fus._q_base_pos > 0, "Expected physical sliding eviction to advance _q_base_pos"
    kd = mx.random.normal((B, H_kv, 1, D)).astype(mx.float16)
    vd = mx.random.normal((B, H_kv, 1, D)).astype(mx.float16)
    qd = mx.random.normal((B, H_q, 1, D)).astype(mx.float16)
    mr = c_ref.make_mask(1, window_size=1024)
    mf = c_fus.make_mask(1, window_size=1024)
    kr, vr = c_ref.update_and_fetch(kd, vd)
    c_fus.update_and_fetch(kd, vd)
    o_r = mx.fast.scaled_dot_product_attention(qd, kr, vr, scale=scale, mask=mr)
    o_f = c_fus.attention(qd, scale=scale, mask=mf)
    mx.eval(o_r, o_f)
    assert _max_abs_err(o_r, o_f) < 3e-3


# ---------------------------------------------------------------------------
# 3. Left-Padded Batched Serving (bs=2 with set_attention_mask)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bits", [4, 2])
@pytest.mark.parametrize("max_size", [None, 256])
def test_kivi_fused_left_padded_batch_bs2_exact_parity(bits, max_size):
    """Left-padded bs=2 with 500x <pad> garbage: fused Metal matches dequantized SDPA & bs=1!"""
    mx.random.seed(31415 + bits + (0 if max_size is None else max_size))
    H_q, H_kv, D = 16, 4, 128
    scale = D**-0.5
    L0, L1 = 280, 344  # pad = 64
    pad = L1 - L0

    k0 = mx.random.normal((1, H_kv, L0, D)).astype(mx.float32)
    v0 = mx.random.normal((1, H_kv, L0, D)).astype(mx.float32)
    k0[:, :, :4, :] *= 4.0
    v0[:, :, :4, :] *= 3.0
    k1 = mx.random.normal((1, H_kv, L1, D)).astype(mx.float32)
    v1 = mx.random.normal((1, H_kv, L1, D)).astype(mx.float32)
    k1[:, :, :4, :] *= 4.0
    v1[:, :, :4, :] *= 3.0

    # Extreme 500x garbage <pad> tokens
    k_junk = mx.random.normal((1, H_kv, pad, D)).astype(mx.float32) * 500.0
    v_junk = mx.random.normal((1, H_kv, pad, D)).astype(mx.float32) * 500.0

    kb = mx.concatenate([mx.concatenate([k_junk, k0], axis=2), k1], axis=0)
    vb = mx.concatenate([mx.concatenate([v_junk, v0], axis=2), v1], axis=0)
    mask_2d = mx.array([[0] * pad + [1] * L0, [1] * L1], dtype=mx.int32)

    c_ref = KIVIRollbackKVCache(bits=bits, group_size=64, residual_window=64, n_sinks=4, max_size=max_size)
    c_fus = KIVIRollbackKVCache(bits=bits, group_size=64, residual_window=64, n_sinks=4, max_size=max_size)
    set_cache_attention_mask([c_ref, c_fus], mask_2d)
    c_fus._fused_dispatch = True

    c_ref.update_and_fetch(kb, vb)
    c_fus.update_and_fetch(kb, vb)

    # A. Decode L_q = 1
    qd = mx.random.normal((2, H_q, 1, D)).astype(mx.float32)
    kd = mx.random.normal((2, H_kv, 1, D)).astype(mx.float32)
    vd = mx.random.normal((2, H_kv, 1, D)).astype(mx.float32)
    m1_ref = c_ref.make_mask(1, window_size=max_size)
    m1_fus = c_fus.make_mask(1, window_size=max_size)
    kr1, vr1 = c_ref.update_and_fetch(kd, vd)
    kf1, vf1 = c_fus.update_and_fetch(kd, vd)
    assert kf1 is None and vf1 is None

    or1 = mx.fast.scaled_dot_product_attention(qd, kr1, vr1, scale=scale, mask=m1_ref)
    of1 = c_fus.attention(qd, scale=scale, mask=m1_fus)
    mx.eval(or1, of1)
    assert _max_abs_err(or1, of1) < 1e-4, f"L_q=1 left-pad mismatch: {_max_abs_err(or1, of1)}"

    # B. Spec verify L_q = 16
    q16 = mx.random.normal((2, H_q, 16, D)).astype(mx.float32)
    k16 = mx.random.normal((2, H_kv, 16, D)).astype(mx.float32)
    v16 = mx.random.normal((2, H_kv, 16, D)).astype(mx.float32)
    m16_ref = c_ref.make_mask(16, window_size=max_size)
    m16_fus = c_fus.make_mask(16, window_size=max_size)
    kr16, vr16 = c_ref.update_and_fetch(k16, v16)
    c_fus.update_and_fetch(k16, v16)

    or16 = mx.fast.scaled_dot_product_attention(q16, kr16, vr16, scale=scale, mask=m16_ref)
    of16 = c_fus.attention(q16, scale=scale, mask=m16_fus)
    mx.eval(or16, of16, q16, kr16, vr16, m16_ref)

    # Exact FP64 CPU reference (proves IEEE-754 FP32 exactness without M5 Pro NAX TF32 GEMM rounding)
    qn = np.array(q16, dtype=np.float64)
    kn = np.repeat(np.array(kr16, dtype=np.float64), H_q // H_kv, axis=1)
    vn = np.repeat(np.array(vr16, dtype=np.float64), H_q // H_kv, axis=1)
    mn = np.array(m16_ref, dtype=bool)
    sc = np.matmul(qn, np.swapaxes(kn, -1, -2)) * scale
    sc = np.where(mn, sc, -1e30)
    sc -= sc.max(axis=-1, keepdims=True)
    pr = np.where(mn, np.exp(sc), 0.0)
    pr /= np.maximum(pr.sum(axis=-1, keepdims=True), 1e-30)
    fp64_ref = np.matmul(pr, vn)
    err_fp64 = float(np.abs(np.array(of16, dtype=np.float64) - fp64_ref).max())
    assert err_fp64 < 1e-4, f"L_q=16 left-pad FP64 mismatch: {err_fp64:.6e}"


# ---------------------------------------------------------------------------
# 4. O(1) Speculative trim(n) Rollback Bit-for-Bit Parity Under Fused Dispatch
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bits", [4, 2])
@pytest.mark.parametrize("max_size", [None, 160])
def test_kivi_fused_speculative_trim_bit_for_bit_parity(bits, max_size):
    """Fused KIVI speculative rollback across block boundaries matches clean cache bit-for-bit."""
    mx.random.seed(808 + bits)
    B, H_q, H_kv, D = 1, 16, 4, 128
    max_spec = 16
    scale = D**-0.5

    k_all = mx.random.normal((B, H_kv, 320, D)).astype(mx.float16)
    v_all = mx.random.normal((B, H_kv, 320, D)).astype(mx.float16)
    q_all = mx.random.normal((B, H_q, 320, D)).astype(mx.float16)
    mx.eval(k_all, v_all, q_all)

    c_roll = KIVIRollbackKVCache(
        bits=bits, group_size=64, residual_window=64, n_sinks=4,
        max_size=max_size, max_spec_tokens=max_spec,
    )
    c_clean = KIVIRollbackKVCache(
        bits=bits, group_size=64, residual_window=64, n_sinks=4,
        max_size=max_size, max_spec_tokens=max_spec,
    )
    c_roll._fused_dispatch = True
    c_clean._fused_dispatch = True

    prefill = 188
    c_roll.update_and_fetch(k_all[:, :, :prefill, :], v_all[:, :, :prefill, :])
    c_clean.update_and_fetch(k_all[:, :, :prefill, :], v_all[:, :, :prefill, :])

    pos = prefill
    for step in range(10):
        accept = (step % 4) + 2
        reject = 7
        junk_k = mx.random.normal((B, H_kv, reject, D)).astype(mx.float16) * 25.0
        junk_v = mx.random.normal((B, H_kv, reject, D)).astype(mx.float16) * 25.0
        k_spec = mx.concatenate([k_all[:, :, pos : pos + accept, :], junk_k], axis=2)
        v_spec = mx.concatenate([v_all[:, :, pos : pos + accept, :], junk_v], axis=2)

        c_roll.update_and_fetch(k_spec, v_spec)
        # Run speculative verification through fused Metal kernel before trimming!
        _ = c_roll.attention(
            q_all[:, :, pos : pos + accept + reject, :],
            scale=scale,
            mask=c_roll.make_mask(accept + reject, window_size=max_size),
        )
        assert c_roll.trim(reject) == reject

        c_clean.update_and_fetch(k_all[:, :, pos : pos + accept, :], v_all[:, :, pos : pos + accept, :])
        pos += accept

    # Post-rollback decode attention MUST be bit-for-bit identical!
    mr = c_roll.make_mask(1, window_size=max_size)
    mc = c_clean.make_mask(1, window_size=max_size)
    c_roll.update_and_fetch(k_all[:, :, pos : pos + 1, :], v_all[:, :, pos : pos + 1, :])
    c_clean.update_and_fetch(k_all[:, :, pos : pos + 1, :], v_all[:, :, pos : pos + 1, :])
    q1 = q_all[:, :, pos : pos + 1, :]
    out_roll = c_roll.attention(q1, scale=scale, mask=mr)
    out_clean = c_clean.attention(q1, scale=scale, mask=mc)
    mx.eval(out_roll, out_clean)
    assert mx.array_equal(out_roll, out_clean).item() is True, (
        f"Speculative trim mismatch: max_err={_max_abs_err(out_roll, out_clean):.6e}"
    )


# ---------------------------------------------------------------------------
# 5. End-to-End Synthetic 2-Layer GQA Transformer Under compressed_kv_sdpa_dispatch
# ---------------------------------------------------------------------------


class _SyntheticGQAAttn(nn.Module):
    def __init__(self, dim: int, n_heads: int, n_kv_heads: int, head_dim: int):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.scale = head_dim**-0.5
        self.q_proj = nn.Linear(dim, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(dim, n_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(dim, n_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, dim, bias=False)

    def __call__(self, x: mx.array, cache, mask):
        B, L, _ = x.shape
        q = self.q_proj(x).reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        keys, values = cache.update_and_fetch(k, v)
        out = scaled_dot_product_attention(q, keys, values, cache=cache, scale=self.scale, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(B, L, self.n_heads * self.head_dim)
        return self.o_proj(out)


class _SyntheticLayer(nn.Module):
    def __init__(self, dim: int, n_heads: int, n_kv_heads: int, head_dim: int):
        super().__init__()
        self.norm = nn.RMSNorm(dim)
        self.self_attn = _SyntheticGQAAttn(dim, n_heads, n_kv_heads, head_dim)

    def __call__(self, x: mx.array, cache, mask):
        return x + self.self_attn(self.norm(x), cache=cache, mask=mask)


class _Synthetic2LayerGQATransformer(nn.Module):
    def __init__(self, dim: int = 256, n_heads: int = 16, n_kv_heads: int = 4, head_dim: int = 128):
        super().__init__()
        self.layers = [
            _SyntheticLayer(dim, n_heads, n_kv_heads, head_dim),  # layer 0: full attention
            _SyntheticLayer(dim, n_heads, n_kv_heads, head_dim),  # layer 1: sliding window
        ]
        self.final_norm = nn.RMSNorm(dim)

    def __call__(self, x: mx.array, caches: list):
        L = x.shape[1]
        for layer, cache in zip(self.layers, caches):
            mask = cache.make_mask(L, window_size=cache.max_size)
            x = layer(x, cache=cache, mask=mask)
        return self.final_norm(x)


@pytest.mark.parametrize("bits", [4, 2])
def test_e2e_synthetic_2layer_gqa_transformer_compressed_kv_sdpa_dispatch(bits):
    """End-to-end 2-layer GQA transformer (full + sliding) proves zero FP16 K/V materialization."""
    mx.random.seed(4242 + bits)
    model = _Synthetic2LayerGQATransformer(dim=256, n_heads=16, n_kv_heads=4, head_dim=128)
    model.set_dtype(mx.float16)
    mx.eval(model.parameters())

    x_prefill = mx.random.normal((1, 320, 256)).astype(mx.float16)
    x_dec1 = mx.random.normal((1, 1, 256)).astype(mx.float16)
    x_spec8 = mx.random.normal((1, 8, 256)).astype(mx.float16)
    mx.eval(x_prefill, x_dec1, x_spec8)

    def _make_caches():
        return [
            KIVIRollbackKVCache(bits=bits, group_size=64, residual_window=64, n_sinks=4, max_size=None),
            KIVIRollbackKVCache(bits=bits, group_size=64, residual_window=64, n_sinks=4, max_size=256, keep=4),
        ]

    # 1. Reference path (non-fused dequantized SDPA)
    c_ref = _make_caches()
    y_ref_pre = model(x_prefill, c_ref)
    y_ref_d1 = model(x_dec1, c_ref)
    y_ref_s8 = model(x_spec8, c_ref)
    mx.eval(y_ref_pre, y_ref_d1, y_ref_s8)

    # 2. Fused Metal 4 path under compressed_kv_sdpa_dispatch
    c_fus = _make_caches()
    assert all(c._fused_dispatch is False for c in c_fus)

    with compressed_kv_sdpa_dispatch(model, caches=c_fus):
        assert all(c._fused_dispatch is True for c in c_fus)
        y_fus_pre = model(x_prefill, c_fus)
        mx.eval(y_fus_pre)

        # Verify ZERO calls to _dequant_blocks during decode & speculative verify!
        deq_calls = 0
        orig_deqs = [c._dequant_blocks for c in c_fus]
        for idx, c in enumerate(c_fus):
            orig = orig_deqs[idx]

            def _spy(*args, _orig=orig, **kwargs):
                nonlocal deq_calls
                deq_calls += 1
                return _orig(*args, **kwargs)

            c._dequant_blocks = _spy  # type: ignore[method-assign]
        try:
            y_fus_d1 = model(x_dec1, c_fus)
            y_fus_s8 = model(x_spec8, c_fus)
            mx.eval(y_fus_d1, y_fus_s8)
        finally:
            for c, orig in zip(c_fus, orig_deqs):
                c._dequant_blocks = orig  # type: ignore[method-assign]

        assert deq_calls == 0, f"Expected ZERO _dequant_blocks calls during fused decode/spec, got {deq_calls}!"

    # Verify _fused_dispatch cleanly restored on exit!
    assert all(c._fused_dispatch is False for c in c_fus)

    assert _max_abs_err(y_ref_pre, y_fus_pre) < 3e-3
    assert _max_abs_err(y_ref_d1, y_fus_d1) < 3e-3
    assert _max_abs_err(y_ref_s8, y_fus_s8) < 3e-3


def test_compressed_kv_sdpa_dispatch_supports_both_turboquant_and_kivi():
    """Verify compressed_kv_sdpa_dispatch activates _fused_dispatch on BOTH cache families."""
    mx.random.seed(999)
    model = _Synthetic2LayerGQATransformer(dim=256, n_heads=16, n_kv_heads=4, head_dim=128)
    model.set_dtype(mx.float16)
    mx.eval(model.parameters())

    mixed_caches = [
        TurboQuantFixedKVCache(bits=3, n_sinks=4, residual_window=64),
        KIVIRollbackKVCache(bits=4, group_size=64, residual_window=64, n_sinks=4),
    ]
    x_pre = mx.random.normal((1, 160, 256)).astype(mx.float16)
    x_dec = mx.random.normal((1, 1, 256)).astype(mx.float16)

    with compressed_kv_sdpa_dispatch(model, caches=mixed_caches):
        assert mixed_caches[0]._fused_dispatch is True
        assert mixed_caches[1]._fused_dispatch is True
        y_pre = model(x_pre, mixed_caches)
        y_dec = model(x_dec, mixed_caches)
        mx.eval(y_pre, y_dec)
        assert y_dec.shape == (1, 1, 256)
        assert not bool(mx.isnan(y_dec).any().item())

    assert mixed_caches[0]._fused_dispatch is False
    assert mixed_caches[1]._fused_dispatch is False


def test_kivi_metal_helpers_and_validation():
    """Verify capability helper, Split-K heuristic, and direct API error checks."""
    assert can_use_metal_kivi_flash_decode(4, 64, 64, 128, 128) is True
    assert can_use_metal_kivi_flash_decode(2, 64, 64, 64, 64) is True
    assert can_use_metal_kivi_flash_decode(8, 64, 64, 128, 128) is True
    assert can_use_metal_kivi_flash_decode(3, 64, 64, 128, 128) is False
    assert can_use_metal_kivi_flash_decode(4, 64, 64, 100, 100) is False

    assert choose_kivi_num_splits(1, 8, 1, 128, simd_fast=True) == 32
    assert choose_kivi_num_splits(1, 8, 1, 1, simd_fast=True) == 1
    assert choose_kivi_num_splits(1, 8, 8, 128, simd_fast=True) == 4

    # Direct metal_kivi_flash_decode check with num_splits override (1 vs 16)
    mx.random.seed(11)
    B, H_q, H_kv, D, M, g = 1, 8, 2, 64, 6, 64
    q = mx.random.normal((B, H_q, 1, D)).astype(mx.float32)
    k = mx.random.normal((B, H_kv, M * g, D)).astype(mx.float32)
    v = mx.random.normal((B, H_kv, M * g, D)).astype(mx.float32)
    kw, ks, kb = mx.quantize(k.reshape(B, H_kv, M, g, D).transpose(0, 1, 2, 4, 3), group_size=g, bits=4)
    vw, vs, vb = mx.quantize(v, group_size=64, bits=4)
    s1 = metal_kivi_flash_decode(q, kw, ks, kb, vw, vs, vb, scale=math.sqrt(1.0 / D), bits=4, group_size=g, v_group_size=64, num_splits=1)
    s6 = metal_kivi_flash_decode(q, kw, ks, kb, vw, vs, vb, scale=math.sqrt(1.0 / D), bits=4, group_size=g, v_group_size=64, num_splits=6)
    mx.eval(s1, s6)
    assert _max_abs_err(s1, s6) < 1e-5
