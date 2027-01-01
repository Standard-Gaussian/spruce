"""Comprehensive verification for TurboQuantFixedKVCache (3-bit, 5.12x) & KIVIRollbackKVCache (Q4/Q2).

Covers:
1. Protocol conformance (`RollbackCacheProtocol`), `make_rollback_cache` modes (`compressed`,
   `kivi_q4`, `kivi_q2`, `turboquant_fixed`) and backward-compatible `bits`/`group_size` aliases.
2. Exact resident compression ratios at `D=128, L=4096` (`5.12x` TurboQuantFixed 3b, `3.56x` KIVI Q4,
   `6.40x` KIVI Q2).
3. Metal kernel exactness: `_QUANT_PACK_LS_KERNEL` least-squares scalar `s*` vs FP64 analytical
   reference, fused Metal `TurboQuantFixedKVCache.attention` vs dequantized SDPA parity, and
   KIVI per-channel K outlier resilience vs uniform per-token Affine Q4.
4. O(1) speculative rollback bit-for-bit parity (full & sliding-window, within residual & across
   quantized block boundaries, plus real-model `trim(n)` + re-forward bit-for-bit parity).
5. Left-padded batched serving (`set_attention_mask`): single-layer FP32 parity under 500x `<pad>`
   garbage + real `Qwen3-0.6B` batched `bs=2` vs unpadded `bs=1` parity (`KL < 1e-3`, exact argmax).
6. Real `Qwen3-0.6B` E2E KL divergence (>100x drop vs stock 3b QJL) & multi-needle exact retrieval.
"""

from __future__ import annotations

import contextlib
import math
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_lm.models.base import scaled_dot_product_attention
from mlx_lm.models.cache import ArraysCache, KVCache, RotatingKVCache

from sg_infer.engine.cache import (
    KIVIRollbackKVCache,
    QuantizedRollbackKVCache,
    RollbackKVCache,
    RollbackRotatingKVCache,
    TurboQuantFixedKVCache,
    TurboQuantKVCache,
    compressed_kv_sdpa_dispatch,
    fwht_metal,
    get_lloyd_max_tables,
    make_rademacher_signs,
    make_rollback_cache,
    set_cache_attention_mask,
    turboquant_quantize_ls,
)
from sg_infer.types import RollbackCacheProtocol

SG_MODELS_ROOT = Path.home() / ".local" / "share" / "standard-gaussian" / "models"


def _find_local_model(folder_name: str) -> Path | None:
    base = SG_MODELS_ROOT / folder_name
    if not base.exists():
        return None
    for child in sorted(base.iterdir()):
        if child.is_dir() and (child / "config.json").exists():
            return child
    return None


def _kl_div(ref_logits: mx.array, cand_logits: mx.array) -> float:
    log_p = nn.log_softmax(ref_logits.astype(mx.float32), axis=-1)
    log_q = nn.log_softmax(cand_logits.astype(mx.float32), axis=-1)
    kl = mx.mean(mx.maximum(mx.sum(mx.exp(log_p) * (log_p - log_q), axis=-1), 0.0))
    mx.eval(kl)
    return float(kl.item())


# ---------------------------------------------------------------------------
# 1. Protocol conformance & make_rollback_cache factory modes + aliases
# ---------------------------------------------------------------------------


def test_protocol_and_factory_modes():
    caches = [
        KIVIRollbackKVCache(bits=4, group_size=64, max_size=None),
        KIVIRollbackKVCache(bits=2, group_size=64, max_size=128, max_spec_tokens=16),
        TurboQuantFixedKVCache(bits=3, max_size=None),
        TurboQuantFixedKVCache(bits=3, max_size=128, max_spec_tokens=16),
    ]
    for c in caches:
        assert isinstance(c, RollbackCacheProtocol), f"{type(c)} failed RollbackCacheProtocol"
        assert c.is_trimmable() is True
        assert c.empty() is True
        assert c.nbytes == 0
        assert c.size() == 0
        # Intentionally no `.bits` attribute so unmodified mlx_lm models dispatch cleanly!
        assert not hasattr(c, "bits"), f"{type(c)} must use kv_bits, not bits"

    with pytest.raises(ValueError, match="drops 1-bit QJL"):
        TurboQuantFixedKVCache(bits=3, use_qjl=True)
    with pytest.raises(ValueError):
        KIVIRollbackKVCache(bits=5)
    with pytest.raises(ValueError):
        KIVIRollbackKVCache(bits=4, group_size=48)

    class _MockHybridModel(nn.Module):
        def make_cache(self):
            return [
                ArraysCache(size=2),
                RotatingKVCache(max_size=2048, keep=4),
                KVCache(),
            ]

    m = _MockHybridModel()

    # mode="compressed" defaults to KIVI Q4!
    comp = make_rollback_cache(m, mode="compressed", max_spec_tokens=16)
    assert isinstance(comp[0], ArraysCache)
    assert isinstance(comp[1], KIVIRollbackKVCache) and comp[1].kv_bits == 4 and comp[1].max_size == 2048
    assert isinstance(comp[2], KIVIRollbackKVCache) and comp[2].kv_bits == 4 and comp[2].max_size is None

    # mode="kivi_q4" & mode="kivi_q2"
    kq4 = make_rollback_cache(m, mode="kivi_q4")
    assert isinstance(kq4[2], KIVIRollbackKVCache) and kq4[2].kv_bits == 4
    kq2 = make_rollback_cache(m, mode="kivi_q2")
    assert isinstance(kq2[2], KIVIRollbackKVCache) and kq2[2].kv_bits == 2

    # mode="turboquant_fixed" defaults to 3-bit, use_qjl=False!
    tqf = make_rollback_cache(m, mode="turboquant_fixed", max_spec_tokens=16)
    assert isinstance(tqf[0], ArraysCache)
    assert isinstance(tqf[1], TurboQuantFixedKVCache) and tqf[1].kv_bits == 3 and not tqf[1].use_qjl
    assert tqf[1].max_size == 2048 and tqf[1].keep == 4
    assert isinstance(tqf[2], TurboQuantFixedKVCache) and tqf[2].kv_bits == 3 and tqf[2].max_size is None

    # Backward-compatible keyword aliases: bits=... and group_size=...
    q_alias = make_rollback_cache(m, mode="quantized", bits=4, group_size=64)
    assert isinstance(q_alias[2], QuantizedRollbackKVCache)
    assert q_alias[2].bits == 4 and q_alias[2].group_size == 64

    tq_alias = make_rollback_cache(m, mode="turboquant", bits=3)
    assert isinstance(tq_alias[2], TurboQuantFixedKVCache) and tq_alias[2].kv_bits == 3

    tq_legacy = make_rollback_cache(m, mode="turboquant_legacy", bits=3)
    assert isinstance(tq_legacy[2], TurboQuantKVCache) and tq_legacy[2].bits == 3

    rb = make_rollback_cache(m, mode="rollback")
    assert isinstance(rb[1], RollbackRotatingKVCache) and isinstance(rb[2], RollbackKVCache)


# ---------------------------------------------------------------------------
# 2. Exact Compression Ratios at D=128, L=4096 (5.12x / 3.56x / 6.40x)
# ---------------------------------------------------------------------------


def test_compression_ratios_d128_l4096():
    mx.random.seed(2026)
    B, H_kv, L, D = 1, 8, 4096, 128
    k = mx.random.normal((B, H_kv, L, D)).astype(mx.float16)
    v = mx.random.normal((B, H_kv, L, D)).astype(mx.float16)
    mx.eval(k, v)
    fp16_bytes = k.nbytes + v.nbytes

    # TurboQuantFixed 3-bit: bulk = 3.125 bpc (5.12x); live @ 4K > 4.75x
    tqf = TurboQuantFixedKVCache(bits=3, n_sinks=4, residual_window=64)
    tqf.update_and_fetch(k, v)
    assert math.isclose(tqf.bulk_bits_per_channel, 3.125, abs_tol=1e-6)
    assert math.isclose(16.0 / tqf.bulk_bits_per_channel, 5.12, abs_tol=1e-6)
    tqf_ratio = fp16_bytes / tqf.active_nbytes
    assert tqf_ratio > 4.75, f"Expected >4.75x live at 4K (5.12x bulk), got {tqf_ratio:.2f}x"

    # KIVI Q4 (gs=64): bulk = 4.500 bpc (3.56x); live @ 4K > 3.25x
    kivi4 = KIVIRollbackKVCache(bits=4, group_size=64, residual_window=64, n_sinks=4)
    kivi4.update_and_fetch(k, v)
    assert math.isclose(kivi4.bulk_bits_per_channel, 4.5, abs_tol=1e-6)
    assert math.isclose(16.0 / kivi4.bulk_bits_per_channel, 16.0 / 4.5, abs_tol=1e-6)
    k4_ratio = fp16_bytes / kivi4.active_nbytes
    assert k4_ratio > 3.25, f"Expected >3.25x live at 4K (3.56x bulk), got {k4_ratio:.2f}x"

    # KIVI Q2 (gs=64): bulk = 2.500 bpc (6.40x); live @ 4K > 5.40x
    kivi2 = KIVIRollbackKVCache(bits=2, group_size=64, residual_window=64, n_sinks=4)
    kivi2.update_and_fetch(k, v)
    assert math.isclose(kivi2.bulk_bits_per_channel, 2.5, abs_tol=1e-6)
    assert math.isclose(16.0 / kivi2.bulk_bits_per_channel, 6.4, abs_tol=1e-6)
    k2_ratio = fp16_bytes / kivi2.active_nbytes
    assert k2_ratio > 5.40, f"Expected >5.40x live at 4K (6.40x bulk), got {k2_ratio:.2f}x"


# ---------------------------------------------------------------------------
# 3. Metal Kernel LS s* Exactness, Fused Attention Parity & RoPE Outlier Resilience
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("head_dim", [32, 64, 128, 256])
def test_metal_ls_kernel_matches_fp64_reference(head_dim):
    mx.random.seed(99 + head_dim)
    B, H, L, D = 2, 4, 32, head_dim
    x = mx.random.normal((B, H, L, D)).astype(mx.float32)
    signs = make_rademacher_signs(H, D, seed=1234)
    x_rot = fwht_metal(x, signs, scale=1.0 / math.sqrt(D), post_sign=False, output_dtype=mx.float32)
    codes, s_opt = turboquant_quantize_ls(x_rot, bits=3)
    mx.eval(x_rot, codes, s_opt)

    cb, bounds, scaled_cb = get_lloyd_max_tables(3, D)
    mx.eval(cb, bounds, scaled_cb)

    xr_np = np.array(x_rot, dtype=np.float64)
    b_np = np.array(bounds, dtype=np.float64)
    scb_np = np.array(scaled_cb, dtype=np.float64)

    r_np = np.linalg.norm(xr_np, axis=-1, keepdims=True)
    u_np = xr_np / np.maximum(r_np, 1e-8) * math.sqrt(D)
    idx_np = np.digitize(u_np, b_np, right=False)
    c_np = scb_np[idx_np]
    s_ref = np.sum(xr_np * c_np, axis=-1) / np.maximum(np.sum(c_np * c_np, axis=-1), 1e-8)
    s_ref_fp16 = s_ref.astype(np.float16).astype(np.float32)

    s_got = np.array(s_opt.astype(mx.float32))
    assert float(np.abs(s_got - s_ref_fp16).max()) < 2e-2

    # Prove exact LS scalar s* strictly reduces MSE vs naive raw norm scaling!
    rec_ls = s_ref[..., None] * c_np
    rec_raw = r_np * c_np
    mse_ls = float(np.mean((xr_np - rec_ls) ** 2))
    mse_raw = float(np.mean((xr_np - rec_raw) ** 2))
    assert mse_ls < mse_raw


def test_rope_outlier_resilience_kivi_and_tqfixed_vs_affine_q4():
    """Under realistic RoPE channel outliers + DC bias, KIVI Q4 and TurboQuantFixed 3b
    dramatically beat per-token Affine Q4 and legacy stock 3b QJL TurboQuant!
    """
    rng = np.random.default_rng(42)
    B, H_q, H_kv, L, D = 1, 16, 4, 512, 128
    scale = D**-0.5

    k_np = rng.standard_normal((B, H_kv, L, D)).astype(np.float32)
    v_np = rng.standard_normal((B, H_kv, L, D)).astype(np.float32)
    # Realistic RoPE high-variance outlier channels + persistent DC channel bias
    k_np[:, :, :, :4] = k_np[:, :, :, :4] * 20.0 + 12.0
    k_np[:, :, :, 4:10] = k_np[:, :, :, 4:10] * 6.0 - 5.0
    # High-norm BOS attention sinks
    k_np[:, :, :4, :] *= 4.0
    v_np[:, :, :4, :] *= 3.0
    q_np = rng.standard_normal((B, H_q, 8, D)).astype(np.float32)

    k_mx = mx.array(k_np, dtype=mx.float16)
    v_mx = mx.array(v_np, dtype=mx.float16)
    q_mx = mx.array(q_np, dtype=mx.float16)

    ref_out = mx.fast.scaled_dot_product_attention(q_mx, k_mx, v_mx, scale=scale)

    # 1. Per-token Affine Q4
    c_aff = QuantizedRollbackKVCache(bits=4, group_size=64)
    ka, va = c_aff.update_and_fetch(k_mx, v_mx)
    out_aff = scaled_dot_product_attention(mx.array(q_mx), ka, va, c_aff, scale, None)

    # 2. Legacy Stock TurboQuant 3b (2b Polar + 1b QJL)
    c_stock = TurboQuantKVCache(bits=3, use_qjl=True)
    ks, vs = c_stock.update_and_fetch(k_mx, v_mx)
    out_stock = c_stock.attention(q_mx, scale=scale, keys=ks, values=vs)

    # 3. KIVI Q4 (per-channel K, per-token V + sinks + R=64)
    c_kivi = KIVIRollbackKVCache(bits=4, group_size=64, residual_window=64, n_sinks=4)
    kk, vk = c_kivi.update_and_fetch(k_mx, v_mx)
    out_kivi = mx.fast.scaled_dot_product_attention(q_mx, kk, vk, scale=scale)

    # 4. TurboQuantFixed 3b (both dequant SDPA and fused Metal!)
    c_tqf = TurboQuantFixedKVCache(bits=3, n_sinks=4, residual_window=64)
    kt, vt = c_tqf.update_and_fetch(k_mx, v_mx)
    out_tqf_deq = mx.fast.scaled_dot_product_attention(q_mx, kt, vt, scale=scale)
    out_tqf_fused = c_tqf.attention(q_mx, scale=scale)

    mx.eval(ref_out, out_aff, out_stock, out_kivi, out_tqf_deq, out_tqf_fused)

    def _rel_err(a: mx.array, b: mx.array) -> float:
        af = a.astype(mx.float32)
        bf = b.astype(mx.float32)
        return float((mx.sqrt(mx.mean((af - bf) ** 2)) / (mx.sqrt(mx.mean(bf**2)) + 1e-8)).item())

    err_aff = _rel_err(out_aff, ref_out)
    err_stock = _rel_err(out_stock, ref_out)
    err_kivi = _rel_err(out_kivi, ref_out)
    err_tqf_deq = _rel_err(out_tqf_deq, ref_out)
    err_tqf_fused = _rel_err(out_tqf_fused, ref_out)

    assert err_kivi < err_aff * 0.25, f"KIVI Q4 ({err_kivi:.4f}) should crush Affine Q4 ({err_aff:.4f})"
    assert err_tqf_deq < err_stock * 0.25, (
        f"TurboQuantFixed 3b ({err_tqf_deq:.4f}) should crush Stock 3b ({err_stock:.4f})"
    )
    assert err_tqf_fused < err_stock * 0.25
    assert _rel_err(out_tqf_fused, out_tqf_deq) < 0.02


# ---------------------------------------------------------------------------
# 4. O(1) Speculative Rollback Bit-for-Bit Parity (Full & Sliding, Both Caches)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cache_kind", ["kivi_q4", "kivi_q2", "tq_fixed_deq", "tq_fixed_fused"])
@pytest.mark.parametrize("max_size", [None, 160])
def test_speculative_rollback_bit_for_bit_parity(cache_kind, max_size):
    """Speculatively append accepted+junk tokens across flush & block boundaries, trim rejected,
    and prove bit-for-bit equality against a clean cache that never saw rejected tokens!
    """
    mx.random.seed(707)
    B, H_q, H_kv, D = 1, 8, 2, 128
    max_spec = 16
    scale = D**-0.5

    k_all = mx.random.normal((B, H_kv, 320, D)).astype(mx.float16)
    v_all = mx.random.normal((B, H_kv, 320, D)).astype(mx.float16)
    q_all = mx.random.normal((B, H_q, 320, D)).astype(mx.float16)
    mx.eval(k_all, v_all, q_all)

    def _make():
        if cache_kind == "kivi_q4":
            return KIVIRollbackKVCache(
                bits=4, group_size=64, residual_window=64, n_sinks=4,
                max_size=max_size, max_spec_tokens=max_spec,
            )
        if cache_kind == "kivi_q2":
            return KIVIRollbackKVCache(
                bits=2, group_size=64, residual_window=64, n_sinks=4,
                max_size=max_size, max_spec_tokens=max_spec,
            )
        return TurboQuantFixedKVCache(
            bits=3, n_sinks=4, residual_window=64,
            max_size=max_size, max_spec_tokens=max_spec, seed=12345,
        )

    cache_a = _make()
    cache_b = _make()

    # Prefill 188 tokens (crosses max_size=160 for sliding AND puts KIVI right near 64-tok block flush!)
    prefill_n = 188
    cache_a.update_and_fetch(k_all[:, :, :prefill_n, :], v_all[:, :, :prefill_n, :])
    cache_b.update_and_fetch(k_all[:, :, :prefill_n, :], v_all[:, :, :prefill_n, :])

    pos = prefill_n
    # Run 12 speculative cycles crossing multiple 64-token KIVI block boundaries!
    for step_idx in range(12):
        assert cache_a.is_trimmable() is True
        accept = (step_idx % 4) + 2  # 2..5 accepted
        reject = 7  # 7 rejected junk tokens (total S <= 12 <= max_spec=16)
        junk_k = mx.random.normal((B, H_kv, reject, D)).astype(mx.float16) * 30.0
        junk_v = mx.random.normal((B, H_kv, reject, D)).astype(mx.float16) * 30.0
        k_spec = mx.concatenate([k_all[:, :, pos : pos + accept, :], junk_k], axis=2)
        v_spec = mx.concatenate([v_all[:, :, pos : pos + accept, :], junk_v], axis=2)

        cache_a.update_and_fetch(k_spec, v_spec)
        assert cache_a.trim(reject) == reject
        cache_b.update_and_fetch(
            k_all[:, :, pos : pos + accept, :], v_all[:, :, pos : pos + accept, :]
        )
        pos += accept
        assert cache_a.offset == pos == cache_b.offset
        assert cache_a.size() == cache_b.size()

        # Verify bit-for-bit identical KV view after EVERY rollback!
        ka, va = cache_a.keys_and_values()
        kb, vb = cache_b.keys_and_values()
        mx.eval(ka, va, kb, vb)
        assert mx.array_equal(ka, kb).item() is True, f"K mismatch at step {step_idx} ({cache_kind}, max_size={max_size})"
        assert mx.array_equal(va, vb).item() is True, f"V mismatch at step {step_idx} ({cache_kind}, max_size={max_size})"

    # Post-rollback S=1 decode attention must match BIT-FOR-BIT!
    ma = cache_a.make_mask(1, window_size=max_size)
    mb = cache_b.make_mask(1, window_size=max_size)
    ka1, va1 = cache_a.update_and_fetch(k_all[:, :, pos : pos + 1, :], v_all[:, :, pos : pos + 1, :])
    kb1, vb1 = cache_b.update_and_fetch(k_all[:, :, pos : pos + 1, :], v_all[:, :, pos : pos + 1, :])
    q1 = q_all[:, :, pos : pos + 1, :]
    if cache_kind == "tq_fixed_fused":
        oa = cache_a.attention(q1, scale=scale, mask=ma)
        ob = cache_b.attention(q1, scale=scale, mask=mb)
    else:
        oa = mx.fast.scaled_dot_product_attention(q1, ka1, va1, scale=scale, mask=ma)
        ob = mx.fast.scaled_dot_product_attention(q1, kb1, vb1, scale=scale, mask=mb)
    mx.eval(oa, ob)
    assert mx.array_equal(oa, ob).item() is True

    # Shallow clone COW isolation + state/from_state roundtrip
    clone = cache_a.clone_shallow()
    cache_a.update_and_fetch(k_all[:, :, pos + 1 : pos + 2, :], v_all[:, :, pos + 1 : pos + 2, :])
    assert clone.offset == pos + 1
    assert cache_a.offset == pos + 2
    restored = type(clone).from_state(clone.state)
    rk, rv = restored.keys_and_values()
    ck, cv = clone.keys_and_values()
    mx.eval(rk, rv, ck, cv)
    assert mx.array_equal(rk, ck).item() is True
    assert mx.array_equal(rv, cv).item() is True

    # Deep rollback past residual boundary (trim 100 tokens!) must stay consistent & valid
    if max_size is None:
        deep_trim = 100
        assert cache_a.trim(deep_trim) == deep_trim
        assert cache_a.offset == pos + 2 - deep_trim
        dk, dv = cache_a.keys_and_values()
        mx.eval(dk, dv)
        assert dk.shape[2] == cache_a.offset and dv.shape[2] == cache_a.offset


# ---------------------------------------------------------------------------
# 5. Left-Padded Batched Serving (`set_attention_mask`) Single-Layer FP32 Proof
# ---------------------------------------------------------------------------


def test_left_padded_single_layer_fp32_pad_isolation():
    """With 500x garbage `<pad>` tokens, `set_attention_mask` isolates BOS sinks and channel stats."""
    mx.random.seed(31415)
    H_q, H_kv, D = 16, 8, 128
    scale = D**-0.5
    L0, L1 = 200, 264  # pad = 64
    pad = L1 - L0

    k0 = mx.random.normal((1, H_kv, L0, D)).astype(mx.float32)
    v0 = mx.random.normal((1, H_kv, L0, D)).astype(mx.float32)
    q0 = mx.random.normal((1, H_q, L0, D)).astype(mx.float32)
    qd0 = mx.random.normal((1, H_q, 1, D)).astype(mx.float32)
    kd0 = mx.random.normal((1, H_kv, 1, D)).astype(mx.float32)
    vd0 = mx.random.normal((1, H_kv, 1, D)).astype(mx.float32)

    k1 = mx.random.normal((1, H_kv, L1, D)).astype(mx.float32)
    v1 = mx.random.normal((1, H_kv, L1, D)).astype(mx.float32)
    q1 = mx.random.normal((1, H_q, L1, D)).astype(mx.float32)
    qd1 = mx.random.normal((1, H_q, 1, D)).astype(mx.float32)
    kd1 = mx.random.normal((1, H_kv, 1, D)).astype(mx.float32)
    vd1 = mx.random.normal((1, H_kv, 1, D)).astype(mx.float32)

    # Extreme 500x garbage pad tokens
    k_junk = mx.random.normal((1, H_kv, pad, D)).astype(mx.float32) * 500.0
    v_junk = mx.random.normal((1, H_kv, pad, D)).astype(mx.float32) * 500.0
    q_junk = mx.random.normal((1, H_q, pad, D)).astype(mx.float32) * 500.0

    kb = mx.concatenate([mx.concatenate([k_junk, k0], axis=2), k1], axis=0)
    vb = mx.concatenate([mx.concatenate([v_junk, v0], axis=2), v1], axis=0)
    qb = mx.concatenate([mx.concatenate([q_junk, q0], axis=2), q1], axis=0)
    qdb = mx.concatenate([qd0, qd1], axis=0)
    kdb = mx.concatenate([kd0, kd1], axis=0)
    vdb = mx.concatenate([vd0, vd1], axis=0)
    mask_2d = mx.array([[0] * pad + [1] * L0, [1] * L1], dtype=mx.int32)

    # A. TurboQuantFixed (both deq SDPA and fused Metal!)
    t0 = TurboQuantFixedKVCache(bits=3, n_sinks=4, residual_window=64)
    t1 = TurboQuantFixedKVCache(bits=3, n_sinks=4, residual_window=64)
    tb = TurboQuantFixedKVCache(bits=3, n_sinks=4, residual_window=64)
    tb.set_attention_mask(mask_2d)

    m0 = t0.make_mask(L0)
    m1 = t1.make_mask(L1)
    mb = tb.make_mask(L1)
    t0.update_and_fetch(k0, v0)
    t1.update_and_fetch(k1, v1)
    tb.update_and_fetch(kb, vb)

    o0_p = t0.attention(q0, scale, m0)
    o1_p = t1.attention(q1, scale, m1)
    ob_p = tb.attention(qb, scale, mb)
    mx.eval(o0_p, o1_p, ob_p)
    assert mx.abs(o0_p - ob_p[0:1, :, pad:, :]).max().item() < 1e-3
    assert mx.abs(o1_p - ob_p[1:2]).max().item() < 1e-3

    # Channel stats for seq 0 MUST match unpadded seq 0 identically (zero <pad> leakage!)
    mx.eval(t0._mu_k, t0._sigma_k, tb._mu_k, tb._sigma_k)
    assert mx.array_equal(t0._mu_k, tb._mu_k[0:1]).item() is True
    assert mx.array_equal(t0._sigma_k, tb._sigma_k[0:1]).item() is True

    # Decode step parity (< 1e-5 for BOTH deq and fused Metal!)
    md0, md1, mdb = t0.make_mask(1), t1.make_mask(1), tb.make_mask(1)
    kd0o, vd0o = t0.update_and_fetch(kd0, vd0)
    kd1o, vd1o = t1.update_and_fetch(kd1, vd1)
    kdbo, vdbo = tb.update_and_fetch(kdb, vdb)

    od0_f = t0.attention(qd0, scale, md0)
    od1_f = t1.attention(qd1, scale, md1)
    odb_f = tb.attention(qdb, scale, mdb)
    od0_d = mx.fast.scaled_dot_product_attention(qd0, kd0o, vd0o, scale=scale, mask=md0)
    od1_d = mx.fast.scaled_dot_product_attention(qd1, kd1o, vd1o, scale=scale, mask=md1)
    odb_d = mx.fast.scaled_dot_product_attention(qdb, kdbo, vdbo, scale=scale, mask=mdb)
    mx.eval(od0_f, od1_f, odb_f, od0_d, od1_d, odb_d)

    assert mx.abs(od0_f - odb_f[0:1]).max().item() < 1e-5
    assert mx.abs(od1_f - odb_f[1:2]).max().item() < 1e-5
    assert mx.abs(od0_d - odb_d[0:1]).max().item() < 1e-5
    assert mx.abs(od1_d - odb_d[1:2]).max().item() < 1e-5
    assert m0 == "causal" and m1 == "causal" and mb.shape == (2, 1, L1, L1)

    # B. KIVI Q4 left-pad isolation
    kv0 = KIVIRollbackKVCache(bits=4, group_size=64, residual_window=64, n_sinks=4)
    kv1 = KIVIRollbackKVCache(bits=4, group_size=64, residual_window=64, n_sinks=4)
    kvb = KIVIRollbackKVCache(bits=4, group_size=64, residual_window=64, n_sinks=4)
    kvb.set_attention_mask(mask_2d)

    kv0.update_and_fetch(k0, v0)
    kv1.update_and_fetch(k1, v1)
    kvb.update_and_fetch(kb, vb)
    mk0, mk1, mkb = kv0.make_mask(1), kv1.make_mask(1), kvb.make_mask(1)
    kd0_k, vd0_k = kv0.update_and_fetch(kd0, vd0)
    kd1_k, vd1_k = kv1.update_and_fetch(kd1, vd1)
    kdb_k, vdb_k = kvb.update_and_fetch(kdb, vdb)

    ok0 = mx.fast.scaled_dot_product_attention(qd0, kd0_k, vd0_k, scale=scale, mask=mk0)
    ok1 = mx.fast.scaled_dot_product_attention(qd1, kd1_k, vd1_k, scale=scale, mask=mk1)
    okb = mx.fast.scaled_dot_product_attention(qdb, kdb_k, vdb_k, scale=scale, mask=mkb)
    mx.eval(ok0, ok1, okb)
    # BOS sinks [pad : pad + 4] preserved verbatim in FP32!
    assert mx.array_equal(kdb_k[0:1, :, pad : pad + 4, :], k0[:, :, :4, :]).item() is True
    assert mx.abs(ok0 - okb[0:1]).max().item() < 2e-2
    assert mx.abs(ok1 - okb[1:2]).max().item() < 2e-2


# ---------------------------------------------------------------------------
# 6. Real Cached Qwen3-0.6B End-to-End Tests (KL Drop, Needle, Left-Pad, Rollback)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def qwen3_06b():
    m_dir = _find_local_model("Qwen--Qwen3-0.6B")
    if m_dir is None:
        pytest.skip("Local cached Qwen3-0.6B not available")
    import gc

    import mlx_lm

    model, tok = mlx_lm.load(str(m_dir))
    yield model, tok
    del model, tok
    gc.collect()
    mx.clear_cache()


def test_qwen3_06b_kl_drop_and_needle(qwen3_06b):
    """Prove >100x KL drop on real Qwen3-0.6B + 100% exact needle retrieval for KIVI Q4 & TQFixed 3b."""
    model, tok = qwen3_06b
    needle_code = "847293"
    haystack = (
        "Apple Silicon unified memory enables local transformer inference with minimal latency. "
        "Rotary position embeddings inject persistent outlier channels along head dimension. "
    ) * 28
    prompt = (
        "Read the following document carefully.\n"
        + haystack[: len(haystack) // 2]
        + f"\nIMPORTANT FACT: The secret vault passcode is {needle_code}.\n"
        + haystack[len(haystack) // 2 :]
        + "\nQuestion: What is the secret vault passcode? Respond with ONLY the 6-digit number.\nAnswer: "
    )
    toks = tok.encode(prompt)
    prefix = toks[:-12]
    cont = toks[-12:]

    def _run_kl(mode: str, bits: int | None = None, fused: bool = False) -> mx.array:
        caches = make_rollback_cache(model, mode=mode, bits=bits)
        ctx = (
            compressed_kv_sdpa_dispatch(model, caches=caches)
            if (mode in ("turboquant", "turboquant_legacy") or fused)
            else contextlib.nullcontext()
        )
        with ctx:
            _ = model(mx.array([prefix], dtype=mx.int32), cache=caches)
            step_logits = []
            for t in cont:
                lg = model(mx.array([[t]], dtype=mx.int32), cache=caches)[0, -1, :].astype(mx.float32)
                mx.eval(lg)
                step_logits.append(lg)
        return mx.stack(step_logits, axis=0)

    ref_l = _run_kl("rollback")
    stock_l = _run_kl("turboquant_legacy", bits=3, fused=True)
    aff_l = _run_kl("quantized", bits=4)
    kivi4_l = _run_kl("kivi_q4")
    tqf_deq_l = _run_kl("turboquant_fixed", bits=3, fused=False)
    tqf_fused_l = _run_kl("turboquant_fixed", bits=3, fused=True)

    kl_stock = _kl_div(ref_l, stock_l)
    kl_aff = _kl_div(ref_l, aff_l)
    kl_kivi4 = _kl_div(ref_l, kivi4_l)
    kl_tqf_deq = _kl_div(ref_l, tqf_deq_l)
    kl_tqf_fused = _kl_div(ref_l, tqf_fused_l)

    assert kl_stock > 2.0, f"Expected stock 3b QJL collapse, got KL={kl_stock:.4f}"
    assert kl_kivi4 < 0.02, f"Expected KIVI Q4 KL < 0.02, got {kl_kivi4:.5f}"
    assert kl_tqf_deq < 0.05, f"Expected TurboQuantFixed 3b KL < 0.05, got {kl_tqf_deq:.5f}"
    assert kl_tqf_fused < 0.05, f"Expected TurboQuantFixed 3b fused KL < 0.05, got {kl_tqf_fused:.5f}"
    assert kl_tqf_deq < kl_stock / 100.0, (
        f"Expected >100x KL reduction vs stock ({kl_stock:.4f} -> {kl_tqf_deq:.5f})"
    )
    assert kl_kivi4 < kl_aff / 10.0

    # Exact needle greedy decode on both KIVI Q4 & TurboQuantFixed 3b
    for mode, fused in (("kivi_q4", False), ("turboquant_fixed", False), ("turboquant_fixed", True)):
        caches = make_rollback_cache(model, mode=mode)
        ctx = (
            compressed_kv_sdpa_dispatch(model, caches=caches)
            if fused
            else contextlib.nullcontext()
        )
        gen: list[int] = []
        with ctx:
            lg = model(mx.array([toks], dtype=mx.int32), cache=caches)[0, -1, :]
            next_t = int(mx.argmax(lg).item())
            gen.append(next_t)
            for _ in range(11):
                lg = model(mx.array([[next_t]], dtype=mx.int32), cache=caches)[0, -1, :]
                next_t = int(mx.argmax(lg).item())
                gen.append(next_t)
        decoded = tok.decode(gen)
        assert needle_code in decoded, f"Needle {needle_code} missed in {mode} (fused={fused}): {decoded!r}"


def test_qwen3_06b_speculative_rollback_bit_for_bit(qwen3_06b):
    """Prove `trim(n)` + re-forward matches un-trimmed forward bit-for-bit on real Qwen3-0.6B!"""
    model, tok = qwen3_06b
    text = (
        "Apple Silicon unified memory and Metal 4 NAX accelerate local reasoning models. " * 20
        + "Therefore, speculative decoding with O(1) rollback guarantees exact output parity."
    )
    toks = tok.encode(text)
    prefix = toks[:-20]
    tail = toks[-20:]

    for mode, fused in (("kivi_q4", False), ("turboquant_fixed", False), ("turboquant_fixed", True)):
        # Clean untrimmed forward: prefill(prefix) -> decode tail one-by-one (or block)
        c_clean = make_rollback_cache(model, mode=mode, max_spec_tokens=32)
        c_roll = make_rollback_cache(model, mode=mode, max_spec_tokens=32)
        ctx_clean = (
            compressed_kv_sdpa_dispatch(model, caches=c_clean)
            if fused
            else contextlib.nullcontext()
        )
        ctx_roll = (
            compressed_kv_sdpa_dispatch(model, caches=c_roll)
            if fused
            else contextlib.nullcontext()
        )

        with ctx_clean:
            _ = model(mx.array([prefix], dtype=mx.int32), cache=c_clean)
            ref_logits = model(mx.array([tail], dtype=mx.int32), cache=c_clean)[0, -1, :].astype(mx.float32)
            ref_next = model(mx.array([[tail[-1]]], dtype=mx.int32), cache=c_clean)[0, -1, :].astype(mx.float32)

        with ctx_roll:
            _ = model(mx.array([prefix], dtype=mx.int32), cache=c_roll)
            # Speculatively forward 14 junk tokens, trim(14), then forward true `tail`!
            junk = [123, 456, 789, 1011, 2022, 3033, 4044, 5055, 6066, 7077, 8088, 9099, 111, 222]
            _ = model(mx.array([junk], dtype=mx.int32), cache=c_roll)
            for c in c_roll:
                assert c.trim(len(junk)) == len(junk)
            # Forward true `tail`, then trim(len(tail)) and re-forward `tail`!
            _ = model(mx.array([tail], dtype=mx.int32), cache=c_roll)
            for c in c_roll:
                assert c.trim(len(tail)) == len(tail)
            roll_logits = model(mx.array([tail], dtype=mx.int32), cache=c_roll)[0, -1, :].astype(mx.float32)
            roll_next = model(mx.array([[tail[-1]]], dtype=mx.int32), cache=c_roll)[0, -1, :].astype(mx.float32)

        mx.eval(ref_logits, ref_next, roll_logits, roll_next)
        assert mx.array_equal(ref_logits, roll_logits).item() is True, (
            f"Rollback prefill tail mismatch on {mode} (fused={fused}): "
            f"max_diff={mx.abs(ref_logits - roll_logits).max().item()}"
        )
        assert mx.array_equal(ref_next, roll_next).item() is True, (
            f"Rollback decode mismatch on {mode} (fused={fused}): "
            f"max_diff={mx.abs(ref_next - roll_next).max().item()}"
        )


def test_qwen3_06b_left_padded_batched_serving(qwen3_06b):
    """Prove left-padded bs=2 with `set_attention_mask` matches unpadded bs=1 (KL < 1e-3, exact argmax)
    and fixes the massive corruption caused by unmasked left-padding!
    """
    model, tok = qwen3_06b
    p_short = tok.encode(
        "The secret access code for Vault Alpha is 739184. "
        + "Apple Silicon unified memory enables local transformer inference with minimal latency. " * 20
        + "Question: What is the secret access code for Vault Alpha? Answer: "
    )
    p_long = tok.encode(
        "The secret access code for Vault Beta is 582910. "
        + "Rotary position embeddings create persistent outlier channels along head dimension in transformers. " * 32
        + "Question: What is the secret access code for Vault Beta? Answer: "
    )
    pad_len = len(p_long) - len(p_short)
    assert pad_len > 32
    p_short_pad = [0] * pad_len + p_short
    attn_mask = mx.array([[0] * pad_len + [1] * len(p_short), [1] * len(p_long)], dtype=mx.int32)

    for mode, fused in (("kivi_q4", False), ("turboquant_fixed", False), ("turboquant_fixed", True)):
        # Unpadded bs=1
        c0 = make_rollback_cache(model, mode=mode)
        ctx0 = compressed_kv_sdpa_dispatch(model, caches=c0) if fused else contextlib.nullcontext()
        with ctx0:
            l0 = model(mx.array([p_short], dtype=mx.int32), cache=c0)[0, -1, :].astype(mx.float32)
            t0 = int(mx.argmax(l0).item())
            d0 = model(mx.array([[t0]], dtype=mx.int32), cache=c0)[0, -1, :].astype(mx.float32)

        c1 = make_rollback_cache(model, mode=mode)
        ctx1 = compressed_kv_sdpa_dispatch(model, caches=c1) if fused else contextlib.nullcontext()
        with ctx1:
            l1 = model(mx.array([p_long], dtype=mx.int32), cache=c1)[0, -1, :].astype(mx.float32)
            t1 = int(mx.argmax(l1).item())
            d1 = model(mx.array([[t1]], dtype=mx.int32), cache=c1)[0, -1, :].astype(mx.float32)

        # Left-padded bs=2 WITH set_attention_mask
        cb = make_rollback_cache(model, mode=mode)
        set_cache_attention_mask(cb, attn_mask)
        ctxb = compressed_kv_sdpa_dispatch(model, caches=cb) if fused else contextlib.nullcontext()
        with ctxb:
            lb = model(mx.array([p_short_pad, p_long], dtype=mx.int32), cache=cb)[:, -1, :].astype(mx.float32)
            db = model(mx.array([[t0], [t1]], dtype=mx.int32), cache=cb)[:, -1, :].astype(mx.float32)

        mx.eval(l0, d0, l1, d1, lb, db)
        kl_dec_s0 = _kl_div(d0, db[0])
        kl_dec_s1 = _kl_div(d1, db[1])

        # Verify broken unmasked bs=2 diverges significantly worse than masked bs=2!
        if mode == "turboquant_fixed":
            cb_bad = make_rollback_cache(model, mode=mode)
            ctx_bad = compressed_kv_sdpa_dispatch(model, caches=cb_bad) if fused else contextlib.nullcontext()
            with ctx_bad:
                lb_bad = model(mx.array([p_short_pad, p_long], dtype=mx.int32), cache=cb_bad)[:, -1, :].astype(mx.float32)
            mx.eval(lb_bad)
            kl_bad = _kl_div(l0, lb_bad[0])
            assert kl_bad > 0.05 and kl_bad > kl_dec_s0 * 10.0, (
                f"Expected unmasked left-pad corruption ({kl_bad:.4f} vs masked {kl_dec_s0:.6f})"
            )

        assert int(mx.argmax(l0).item()) == int(mx.argmax(lb[0]).item()), f"{mode} prefill argmax mismatch s0"
        assert int(mx.argmax(l1).item()) == int(mx.argmax(lb[1]).item()), f"{mode} prefill argmax mismatch s1"
        assert int(mx.argmax(d0).item()) == int(mx.argmax(db[0]).item()), f"{mode} decode argmax mismatch s0"
        assert int(mx.argmax(d1).item()) == int(mx.argmax(db[1]).item()), f"{mode} decode argmax mismatch s1"
        assert kl_dec_s0 < 1e-3, f"{mode} (fused={fused}) decode left-pad KL s0 too high: {kl_dec_s0}"
        assert kl_dec_s1 < 1e-3, f"{mode} (fused={fused}) decode left-pad KL s1 too high: {kl_dec_s1}"


def test_gemma4_sliding_window_sink_overlap_boundary() -> None:
    """Regression test: sliding-window keep=0 crossing max_size=1024 with n_sinks=4 preserves exact length."""
    for cls, bits in ((TurboQuantFixedKVCache, 3), (KIVIRollbackKVCache, 4)):
        cache = cls(bits=bits, max_size=1024, keep=0, n_sinks=4)
        k1 = mx.random.normal((1, 4, 1024, 128)).astype(mx.float16)
        v1 = mx.random.normal((1, 4, 1024, 128)).astype(mx.float16)
        ko1, _ = cache.update_and_fetch(k1, v1)
        assert ko1.shape[2] == 1024
        k2 = mx.random.normal((1, 4, 5, 128)).astype(mx.float16)
        v2 = mx.random.normal((1, 4, 5, 128)).astype(mx.float16)
        ko2, _ = cache.update_and_fetch(k2, v2)
        assert ko2.shape[2] == 1028, f"{cls.__name__} returned {ko2.shape[2]} != 1028"

