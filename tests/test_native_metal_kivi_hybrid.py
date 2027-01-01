"""Tests for native Metal 4 KIVI Q4 KV cache (`SG_KV_KIVI_Q4`), Gated DeltaNet
recurrent layers (`SG_LAYER_DELTANET`), and Gemma-4 native layer primitives
(`layer_scalar`, `shared_kv_from_layer`, Per-Layer Embedding `PLE`).

All tests are strictly lightweight (<= 400 MB RAM, synthetic 2-4 layer models,
`mx.set_cache_limit(256 MiB)`) for safe execution alongside shared GPU workloads.
"""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_lm.models import qwen3
from mlx_lm.models.gated_delta import compute_g, gated_delta_ops, normalize_qk

from sg_infer.engine.native_metal import NativeMetalEngine


def _set_lightweight_cache() -> None:
    mx.set_cache_limit(256 * 1024**2)
    mx.clear_cache()


def _make_synthetic_qwen3(
    *,
    hidden_size: int = 256,
    num_layers: int = 2,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    intermediate_size: int = 512,
    vocab_size: int = 512,
    seed: int = 42,
    quantize: bool = True,
) -> qwen3.Model:
    mx.random.seed(seed)
    args = qwen3.ModelArgs(
        model_type="qwen3",
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        intermediate_size=intermediate_size,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=128,
        rms_norm_eps=1e-6,
        vocab_size=vocab_size,
        max_position_embeddings=16384,
        tie_word_embeddings=True,
        rope_theta=1000000.0,
    )
    model = qwen3.Model(args)
    model.set_dtype(mx.float16)
    if quantize:
        nn.quantize(model, group_size=64, bits=4)
    mx.eval(model.parameters())
    return model


def _softmax_kl(logits_p: np.ndarray, logits_q: np.ndarray) -> float:
    """Compute exact KL(softmax(logits_p) || softmax(logits_q)) in float64."""
    p = logits_p.astype(np.float64)
    q = logits_q.astype(np.float64)
    p = p - np.max(p)
    q = q - np.max(q)
    log_p = p - np.log(np.sum(np.exp(p)))
    log_q = q - np.log(np.sum(np.exp(q)))
    probs_p = np.exp(log_p)
    return float(np.sum(probs_p * (log_p - log_q)))


def _exact_fp32_dec_sdpa(
    q_f16: np.ndarray,
    k_f16: np.ndarray,
    v_f16: np.ndarray,
    *,
    window_size: int = 0,
) -> np.ndarray:
    """Exact FP32 single-token decode SDPA: q[Hq, D], k/v[Hkv, L, D] -> [Hq, D] float32."""
    hq, d = q_f16.shape
    hkv, seq_len, _ = k_f16.shape
    gqa = hq // hkv
    k_start = max(0, seq_len - window_size) if window_size > 0 else 0
    qf = q_f16.astype(np.float32) * (1.0 / math.sqrt(d))
    kf = np.repeat(k_f16[:, k_start:, :].astype(np.float32), gqa, axis=0)
    vf = np.repeat(v_f16[:, k_start:, :].astype(np.float32), gqa, axis=0)
    scores = np.einsum("hd,hld->hl", qf, kf)
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs /= np.sum(probs, axis=-1, keepdims=True)
    return np.einsum("hl,hld->hd", probs, vf)


def _exact_kivi_q4_ref_sdpa(
    q_f16: np.ndarray,
    k_f16: np.ndarray,
    v_f16: np.ndarray,
    *,
    n_sinks: int = 4,
    r_win: int = 64,
    window_size: int = 0,
) -> np.ndarray:
    """Exact FP32 reference matching KIVI Q4 asymmetric per-channel K + per-token V quantization."""
    hkv, seq_len, d = k_f16.shape
    unq = max(0, seq_len - n_sinks)
    n_blocks = (unq - r_win) // 64 if unq >= r_win + 64 else 0
    k_hat = k_f16.astype(np.float32).copy()
    v_hat = v_f16.astype(np.float32).copy()

    for b in range(n_blocks):
        s = n_sinks + b * 64
        e = s + 64
        # Per-channel K affine Q4 along sequence axis [Hkv, 64, D]
        kb = k_f16[:, s:e, :].astype(np.float32)
        k_min = np.min(kb, axis=1, keepdims=True)
        k_max = np.max(kb, axis=1, keepdims=True)
        k_sc = ((k_max - k_min) / 15.0).astype(np.float16).astype(np.float32)
        k_bi = k_min.astype(np.float16).astype(np.float32)
        k_inv = np.where(k_sc > 0.0, 1.0 / np.where(k_sc > 0.0, k_sc, 1.0), 0.0)
        k_q = np.clip(np.rint((kb - k_bi) * k_inv), 0.0, 15.0)
        k_hat[:, s:e, :] = k_q * k_sc + k_bi

        # Per-token V affine Q4 along head_dim (g=64 -> [Hkv, 64, 2, 64])
        vb = v_f16[:, s:e, :].astype(np.float32).reshape(hkv, 64, 2, 64)
        v_min = np.min(vb, axis=-1, keepdims=True)
        v_max = np.max(vb, axis=-1, keepdims=True)
        v_sc = ((v_max - v_min) / 15.0).astype(np.float16).astype(np.float32)
        v_bi = v_min.astype(np.float16).astype(np.float32)
        v_inv = np.where(v_sc > 0.0, 1.0 / np.where(v_sc > 0.0, v_sc, 1.0), 0.0)
        v_q = np.clip(np.rint((vb - v_bi) * v_inv), 0.0, 15.0)
        v_hat[:, s:e, :] = (v_q * v_sc + v_bi).reshape(hkv, 64, d)

    return _exact_fp32_dec_sdpa(
        q_f16, k_hat.astype(np.float16), v_hat.astype(np.float16), window_size=window_size
    )


# =============================================================================
# 1. Native Metal 4 KIVI Q4 KV Cache (`SG_KV_KIVI_Q4`) Tests
# =============================================================================


@pytest.mark.parametrize(
    "hq,hkv,seq_len,window_size",
    [
        (8, 8, 512, 0),       # GQA=1
        (16, 8, 1024, 0),     # GQA=2
        (32, 8, 2048, 0),     # GQA=4 (Qwen3-4B)
        (16, 2, 1024, 0),     # GQA=8
        (32, 8, 1024, 256),   # Sliding window with KIVI Q4
        (32, 8, 132, 0),      # Exact first KIVI block boundary (4 + 64 + 64)
        (32, 8, 40, 0),       # Pure FP16 sinks + residual (0 quantized blocks)
    ],
)
def test_kivi_q4_dec_kernel_exact_parity_all_gqa_and_window(
    hq: int, hkv: int, seq_len: int, window_size: int
) -> None:
    """Verify `attn_dec_kivi_q4` matches exact KIVI Q4 FP32 SDPA across GQA={1,2,4,8} & windows."""
    _set_lightweight_cache()
    rng = np.random.default_rng(700 + hq * 11 + seq_len + window_size)
    d = 128
    q = np.ascontiguousarray(rng.normal(0.0, 0.4, (hq, d)).astype(np.float16))
    k = np.ascontiguousarray(rng.normal(0.0, 0.4, (hkv, seq_len, d)).astype(np.float16))
    v = np.ascontiguousarray(rng.normal(0.0, 0.4, (hkv, seq_len, d)).astype(np.float16))

    ref_kivi = _exact_kivi_q4_ref_sdpa(q, k, v, n_sinks=4, r_win=64, window_size=window_size)
    with NativeMetalEngine.for_attn_test(
        num_heads=hq,
        num_kv_heads=hkv,
        head_dim=d,
        max_seq_len=max(seq_len, 512),
        max_batch_tokens=256,
        kv_mode="kivi_q4",
    ) as eng:
        out, _, _ = eng.attn_dec_test(q, k, v, window_size=window_size, iters=1)
    max_err = float(np.max(np.abs(ref_kivi - out.astype(np.float32))))
    assert max_err < 2.5e-3, (
        f"GQA={hq // hkv}, L={seq_len}, win={window_size}: max_err={max_err:.6f}"
    )
    _set_lightweight_cache()


def test_kivi_q4_single_layer_8k_needle_retrieval_and_speedup() -> None:
    """Verify 100% needle retrieval at L=8192 and KIVI Q4 decode latency vs FP16 `attn_dec`."""
    _set_lightweight_cache()
    rng = np.random.default_rng(8192)
    hq, hkv, d, seq_len = 32, 8, 128, 8192

    k = rng.normal(0.0, 0.25, (hkv, seq_len, d)).astype(np.float16)
    v = rng.normal(0.0, 0.25, (hkv, seq_len, d)).astype(np.float16)
    # Plant distinct high-signal needles deep inside quantized KIVI blocks (positions 213, 3333, 6789)
    needle_positions = [213, 3333, 6789]
    needles_k = []
    needles_v = []
    for idx, pos in enumerate(needle_positions):
        # Need ||nk||^2 / sqrt(128) >> log(8192) = 9.01 so needle dominates 8191 distractors!
        nk = rng.normal(0.0, 1.0, (hkv, d)).astype(np.float32)
        nk = (nk / np.linalg.norm(nk, axis=-1, keepdims=True) * 14.0).astype(np.float16)
        nv = rng.normal(0.0, 1.0, (hkv, d)).astype(np.float32)
        nv = (nv / np.linalg.norm(nv, axis=-1, keepdims=True) * 3.0).astype(np.float16)
        k[:, pos, :] = nk
        v[:, pos, :] = nv
        needles_k.append(nk)
        needles_v.append(nv)

    with (
        NativeMetalEngine.for_attn_test(
            num_heads=hq, num_kv_heads=hkv, max_seq_len=8192, max_batch_tokens=256, kv_mode="fp16"
        ) as eng_fp16,
        NativeMetalEngine.for_attn_test(
            num_heads=hq,
            num_kv_heads=hkv,
            max_seq_len=8192,
            max_batch_tokens=256,
            kv_mode="kivi_q4",
        ) as eng_kivi,
    ):
        # 1. Verify 100% needle retrieval accuracy across all 3 deep quantized positions!
        for idx, (nk, nv) in enumerate(zip(needles_k, needles_v, strict=True)):
            q_needle = np.ascontiguousarray(np.repeat(nk, hq // hkv, axis=0))
            out_kivi, _, _ = eng_kivi.attn_dec_test(q_needle, k, v, iters=1)
            out_fp16, _, _ = eng_fp16.attn_dec_test(q_needle, k, v, iters=1)
            # Check cosine similarity against target needle V vs distractor needles
            target_v = np.repeat(nv.astype(np.float32), hq // hkv, axis=0)
            out_f = out_kivi.astype(np.float32)
            cos_target = float(
                np.mean(
                    np.sum(out_f * target_v, axis=-1)
                    / (
                        np.linalg.norm(out_f, axis=-1) * np.linalg.norm(target_v, axis=-1) + 1e-8
                    )
                )
            )
            assert cos_target > 0.99, f"Needle {idx} cosine={cos_target:.4f} <= 0.99"
            # Verify nearest neighbor among all 3 planted needles is 100% exact
            sims = [
                float(np.sum(out_f * np.repeat(cand.astype(np.float32), hq // hkv, axis=0)))
                for cand in needles_v
            ]
            assert int(np.argmax(sims)) == idx
            cos_vs_fp16 = float(
                np.sum(out_f * out_fp16.astype(np.float32))
                / (np.linalg.norm(out_f) * np.linalg.norm(out_fp16.astype(np.float32)) + 1e-8)
            )
            assert cos_vs_fp16 > 0.995

        # 2. Check KV VRAM reduction at 8K (>= 3.0x) and latency speedup!
        vram_fp16 = eng_fp16.stats().kv_cache_bytes
        vram_kivi = eng_kivi.stats().kv_cache_bytes
        vram_ratio = vram_fp16 / vram_kivi
        assert vram_ratio >= 3.0, f"8K KV VRAM ratio {vram_ratio:.2f}x < 3.0x"

        q_rand = np.ascontiguousarray(rng.normal(0.0, 0.4, (hq, d)).astype(np.float16))
        _ = eng_fp16.attn_dec_test(q_rand, k, v, iters=2)
        _ = eng_kivi.attn_dec_test(q_rand, k, v, iters=2)
        _, _, fp16_gpu_ms = eng_fp16.attn_dec_test(q_rand, k, v, iters=10)
        _, _, kivi_gpu_ms = eng_kivi.attn_dec_test(q_rand, k, v, iters=10)
        assert fp16_gpu_ms > 0.0 and kivi_gpu_ms > 0.0
        assert kivi_gpu_ms < fp16_gpu_ms, (
            f"Expected KIVI Q4 8K decode ({kivi_gpu_ms:.3f} ms) < FP16 ({fp16_gpu_ms:.3f} ms)"
        )
    _set_lightweight_cache()


@pytest.mark.parametrize("seq_len", [1024, 4096, 8192])
def test_kivi_q4_multilayer_vram_kl_and_argmax_parity(seq_len: int) -> None:
    """Multi-layer Q4 decoder KIVI Q4 vs FP16 at L=1024, 4096, 8192: VRAM, KL<0.02, argmax>=95%."""
    _set_lightweight_cache()
    model = _make_synthetic_qwen3(
        hidden_size=256,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        intermediate_size=512,
        vocab_size=512,
        seed=123,
        quantize=True,
    )
    prompt = [int((i * 47 + 19) % 512) for i in range(seq_len)]

    with (
        NativeMetalEngine.from_mlx_model(
            model,
            quant_mode="q4_affine",
            head_mode="q4_argmax",
            max_seq_len=max(seq_len + 64, 2048),
            max_batch_tokens=512,
            kv_mode="fp16",
        ) as eng_fp16,
        NativeMetalEngine.from_mlx_model(
            model,
            quant_mode="q4_affine",
            head_mode="q4_argmax",
            max_seq_len=max(seq_len + 64, 2048),
            max_batch_tokens=512,
            kv_mode="kivi_q4",
        ) as eng_kivi,
    ):
        assert eng_kivi.kv_mode == "kivi_q4"
        assert eng_fp16.kv_mode == "fp16"

        t_fp16, lg_fp16 = eng_fp16.prefill(prompt, return_logits=True)
        t_kivi, lg_kivi = eng_kivi.prefill(prompt, return_logits=True)
        assert lg_fp16 is not None and lg_kivi is not None

        kl = _softmax_kl(lg_fp16, lg_kivi)
        assert kl < 0.02, f"L={seq_len} prefill KL={kl:.6f} >= 0.02"

        # Check KV VRAM reduction
        kv_fp16 = eng_fp16.stats().kv_cache_bytes
        kv_kivi = eng_kivi.stats().kv_cache_bytes
        ratio = kv_fp16 / kv_kivi
        if seq_len >= 4096:
            assert ratio >= 3.0, f"L={seq_len} KV VRAM ratio {ratio:.2f}x < 3.0x"
        else:
            assert ratio >= 2.0, f"L={seq_len} KV VRAM ratio {ratio:.2f}x < 2.0x"

        # Teacher-forced 24-step decode parity check (exact same input tokens -> measure KL & argmax match)
        matches = int(t_fp16 == t_kivi)
        total = 1
        cur_tok = t_fp16
        for step in range(23):
            nf, lf = eng_fp16.decode_step(cur_tok, return_logits=True)
            nk, lk = eng_kivi.decode_step(cur_tok, return_logits=True)
            assert lf is not None and lk is not None
            step_kl = _softmax_kl(lf, lk)
            assert step_kl < 0.02, f"L={seq_len} step={step} KL={step_kl:.6f} >= 0.02"
            matches += int(nf == nk)
            total += 1
            cur_tok = nf
        match_rate = matches / total
        assert match_rate >= 0.95, f"L={seq_len} argmax match {match_rate:.2%} < 95%"
    _set_lightweight_cache()


def test_kivi_q4_rollback_kv_bit_parity_across_block_boundaries_and_spec_verify() -> None:
    """Verify exact bit parity of `rollback_kv`, `reuse_prefix`, `snapshot_kv`, and `verify_block`
    crossing KIVI Q4 64-token block boundaries!"""
    _set_lightweight_cache()
    model = _make_synthetic_qwen3(
        hidden_size=256,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        intermediate_size=512,
        vocab_size=512,
        seed=321,
        quantize=True,
    )
    # Boundary at 4 + 3*64 + 64 = 260! Prefill 256 (n_blocks=2), decode 10 -> 266 (n_blocks=3),
    # then rollback_kv(256) right back across the block-2 flush boundary!
    prompt_256 = [int((i * 31 + 5) % 512) for i in range(256)]
    extra_10 = [int((i * 17 + 99) % 512) for i in range(10)]
    probe_tok = 42

    with (
        NativeMetalEngine.from_mlx_model(
            model, max_seq_len=1024, max_batch_tokens=256, kv_mode="kivi_q4"
        ) as eng_rb,
        NativeMetalEngine.from_mlx_model(
            model, max_seq_len=1024, max_batch_tokens=256, kv_mode="kivi_q4"
        ) as eng_clean,
    ):
        # Clean baseline at 256
        eng_clean.prefill(prompt_256)
        clean_tok, clean_lg = eng_clean.decode_step(probe_tok, return_logits=True)
        assert clean_lg is not None

        # Cross KIVI block boundary 256 -> 266 (flushes block 2 at 260!), then rollback to 256!
        eng_rb.prefill(prompt_256)
        for t in extra_10:
            eng_rb.decode_step(t)
        assert eng_rb.kv_len == 266
        eng_rb.rollback_kv(256)
        assert eng_rb.kv_len == 256
        rb_tok, rb_lg = eng_rb.decode_step(probe_tok, return_logits=True)
        assert rb_lg is not None
        assert rb_tok == clean_tok
        assert float(np.max(np.abs(rb_lg - clean_lg))) == 0.0, (
            f"Rollback across KIVI block boundary not bit-exact: "
            f"max_diff={float(np.max(np.abs(rb_lg - clean_lg)))}"
        )

        # Snapshot & restore in KIVI Q4 mode
        snap = eng_rb.snapshot_kv(257)
        eng_rb.reset_kv()
        eng_rb.restore_kv(snap)
        assert eng_rb.kv_len == 257
        t_after_snap, lg_after_snap = eng_rb.decode_step(77, return_logits=True)
        t_after_clean, lg_after_clean = eng_clean.decode_step(77, return_logits=True)
        assert lg_after_snap is not None and lg_after_clean is not None
        assert t_after_snap == t_after_clean
        assert float(np.max(np.abs(lg_after_snap - lg_after_clean))) == 0.0

        # Speculative verify_block + suffix-spec lossless parity in KIVI Q4 mode (crossing 260!)
        eng_clean.reset_kv()
        gen_base = eng_clean.generate(prompt_256, max_new_tokens=20, ignore_eos=True).token_ids
        gen_spec = eng_rb.generate_suffix_spec(
            prompt_256, max_new_tokens=20, max_draft=8, ignore_eos=True
        ).token_ids
        assert gen_spec == gen_base, f"KIVI Q4 spec mismatch: {gen_spec} vs {gen_base}"

        # Prefix reuse in KIVI Q4 mode
        ext_prompt = prompt_256 + [13, 27, 51, 88]
        eng_clean.reset_kv()
        t_full, lg_full = eng_clean.prefill(ext_prompt, return_logits=True)
        eng_rb.reset_kv()
        eng_rb.prefill(prompt_256 + [9, 9, 9, 9, 9, 9])  # crosses 260!
        t_reuse, lg_reuse, reused = eng_rb.prefill_with_prefix_reuse(
            ext_prompt, return_logits=True
        )
        assert reused == 256
        assert lg_full is not None and lg_reuse is not None
        assert t_reuse == t_full
        assert float(np.max(np.abs(lg_reuse - lg_full))) < 1e-4

        # Deep rollback (> 192 tokens back into quantized history) should run cleanly
        long_seq = [int((i * 29 + 3) % 512) for i in range(600)]
        eng_rb.reset_kv()
        eng_rb.prefill(long_seq)
        assert eng_rb.kv_len == 600
        eng_rb.rollback_kv(150)
        assert eng_rb.kv_len == 150
        t_deep, lg_deep = eng_rb.decode_step(11, return_logits=True)
        assert lg_deep is not None and np.all(np.isfinite(lg_deep)) and 0 <= t_deep < 512
    _set_lightweight_cache()


# =============================================================================
# 2. Native Metal 4 Gated DeltaNet Recurrent Layer (`SG_LAYER_DELTANET`) Tests
# =============================================================================


def _mlx_deltanet_conv_and_recurrence_ref(
    qkv: mx.array,      # [1, T, conv_dim]
    z: mx.array,        # [1, T, Hv * Dv]
    a: mx.array,        # [1, T, Hv]
    b: mx.array,        # [1, T, Hv]
    conv_w: mx.array,   # [conv_dim, K]
    a_log: mx.array,    # [Hv]
    dt_bias: mx.array,  # [Hv]
    norm_w: mx.array,   # [Dv]
    *,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    eps: float = 1e-6,
    conv_state: mx.array | None = None,
    ssm_state: mx.array | None = None,
) -> tuple[mx.array, mx.array, mx.array]:
    """Exact pure-MLX Qwen3.5/3.8 Gated DeltaNet reference (FP32 exact)."""
    bsz, seq_len, conv_dim = qkv.shape
    k_conv = int(conv_w.shape[1])
    n_keep = k_conv - 1
    key_dim = num_k_heads * head_k_dim

    if conv_state is None:
        conv_state = mx.zeros((bsz, n_keep, conv_dim), dtype=mx.float32)
    conv_in = mx.concatenate([conv_state.astype(mx.float32), qkv.astype(mx.float32)], axis=1)
    new_conv_state = conv_in[:, -n_keep:, :]

    # Exact causal depthwise Conv1d in FP32
    cw = conv_w.astype(mx.float32)
    y_conv = mx.zeros((bsz, seq_len, conv_dim), dtype=mx.float32)
    for j in range(k_conv):
        y_conv = y_conv + conv_in[:, j : j + seq_len, :] * cw[None, None, :, j]
    conv_out = nn.silu(y_conv)

    q = conv_out[..., :key_dim].reshape(bsz, seq_len, num_k_heads, head_k_dim)
    k = conv_out[..., key_dim : 2 * key_dim].reshape(bsz, seq_len, num_k_heads, head_k_dim)
    v = conv_out[..., 2 * key_dim :].reshape(bsz, seq_len, num_v_heads, head_v_dim)

    q, k = normalize_qk(q, k, inv_scale=float(head_k_dim) ** -0.5, eps=eps)
    g = compute_g(a_log.astype(mx.float32), a.astype(mx.float32), dt_bias.astype(mx.float32))
    beta = mx.sigmoid(b.astype(mx.float32))

    if ssm_state is None:
        ssm_state = mx.zeros((bsz, num_v_heads, head_v_dim, head_k_dim), dtype=mx.float32)
    y, new_ssm = gated_delta_ops(q, k, v, g, beta, ssm_state)

    z_h = z.astype(mx.float32).reshape(bsz, seq_len, num_v_heads, head_v_dim)
    y_norm = mx.fast.rms_norm(y.astype(mx.float32), norm_w.astype(mx.float32), eps)
    out = (y_norm * nn.silu(z_h)).reshape(bsz, seq_len, num_v_heads * head_v_dim)
    return out, new_conv_state, new_ssm


def _make_deltanet_layer_bundle(
    *,
    hidden_size: int = 256,
    num_k_heads: int = 2,
    num_v_heads: int = 4,
    head_k_dim: int = 128,
    head_v_dim: int = 128,
    conv_kernel_size: int = 4,
    seed: int = 42,
) -> dict[str, object]:
    """Create matching MLX Q4 projections + DeltaNet parameters for exact parity tests."""
    mx.random.seed(seed)
    key_dim = num_k_heads * head_k_dim
    val_dim = num_v_heads * head_v_dim
    conv_dim = 2 * key_dim + val_dim

    qkv_proj = nn.Linear(hidden_size, conv_dim, bias=False)
    z_proj = nn.Linear(hidden_size, val_dim, bias=False)
    out_proj = nn.Linear(val_dim, hidden_size, bias=False)
    for mod in (qkv_proj, z_proj, out_proj):
        mod.set_dtype(mx.float16)
    qkv_proj = nn.QuantizedLinear.from_linear(qkv_proj, group_size=64, bits=4)
    z_proj = nn.QuantizedLinear.from_linear(z_proj, group_size=64, bits=4)
    out_proj = nn.QuantizedLinear.from_linear(out_proj, group_size=64, bits=4)

    ab_w = (mx.random.normal((2 * num_v_heads, hidden_size)) * 0.08).astype(mx.float16)
    a_log = (mx.random.normal((num_v_heads,)) * 0.3 - 0.5).astype(mx.float32)
    dt_bias = (mx.random.normal((num_v_heads,)) * 0.2).astype(mx.float32)
    conv_w = (mx.random.normal((conv_dim, conv_kernel_size)) * 0.25).astype(mx.float16)
    norm_w = (mx.ones((head_v_dim,)) + mx.random.normal((head_v_dim,)) * 0.1).astype(mx.float16)
    mx.eval(
        qkv_proj.parameters(), z_proj.parameters(), out_proj.parameters(),
        ab_w, a_log, dt_bias, conv_w, norm_w,
    )
    return {
        "num_k_heads": num_k_heads,
        "num_v_heads": num_v_heads,
        "head_k_dim": head_k_dim,
        "head_v_dim": head_v_dim,
        "conv_kernel_size": conv_kernel_size,
        "qkv_proj": qkv_proj,
        "z_proj": z_proj,
        "out_proj": out_proj,
        "ab_w": ab_w,
        "a_log": a_log,
        "dt_bias": dt_bias,
        "conv_w": conv_w,
        "norm_w": norm_w,
    }


@pytest.mark.parametrize(
    "hk,hv,dk,dv",
    [
        (2, 4, 128, 128),  # 2:1 V/K ratio, 128x128
        (2, 6, 128, 128),  # Qwen3.5/3.8 3:1 V/K ratio (48/16=3), 128x128!
        (2, 4, 64, 64),    # 64x64 compact heads
    ],
)
def test_deltanet_pure_fp32_recurrence_32_steps_exact_parity(
    hk: int, hv: int, dk: int, dv: int
) -> None:
    """Verify pure-FP32 Conv1d + SRAM DeltaNet recurrence achieves max_abs_err < 1e-4 over 32 steps."""
    _set_lightweight_cache()
    steps = 32
    bundle = _make_deltanet_layer_bundle(
        hidden_size=256, num_k_heads=hk, num_v_heads=hv, head_k_dim=dk, head_v_dim=dv, seed=500 + hv
    )
    conv_dim = 2 * hk * dk + hv * dv
    val_dim = hv * dv

    rng = np.random.default_rng(600 + hv + dk)
    qkv_np = rng.normal(0.0, 0.5, (steps, conv_dim)).astype(np.float32)
    z_np = rng.normal(0.0, 0.5, (steps, val_dim)).astype(np.float32)
    a_np = rng.normal(0.0, 0.5, (steps, hv)).astype(np.float32)
    b_np = rng.normal(0.0, 0.5, (steps, hv)).astype(np.float32)

    ref_out, _, _ = _mlx_deltanet_conv_and_recurrence_ref(
        mx.array(qkv_np)[None],
        mx.array(z_np)[None],
        mx.array(a_np)[None],
        mx.array(b_np)[None],
        bundle["conv_w"],   # type: ignore[arg-type]
        bundle["a_log"],    # type: ignore[arg-type]
        bundle["dt_bias"],  # type: ignore[arg-type]
        bundle["norm_w"],   # type: ignore[arg-type]
        num_k_heads=hk,
        num_v_heads=hv,
        head_k_dim=dk,
        head_v_dim=dv,
        eps=1e-6,
    )
    mx.eval(ref_out)
    ref_np = np.asarray(ref_out[0], dtype=np.float32)

    with NativeMetalEngine.for_deltanet_test(hidden_size=256, max_batch_tokens=64) as eng:
        eng.set_deltanet_layer_weights(0, state_fp16=False, **bundle)  # type: ignore[arg-type]
        # DeltaNet-only engine allocates 0 KV cache bytes!
        assert eng.stats().kv_cache_bytes == 0

        # 1. Single-call M=32 on-chip recurrence
        out_chunk, _, _ = eng.deltanet_recurrence_test(
            0, qkv_np, z_np, a_np, b_np, iters=1, reset_state=True
        )
        err_chunk = float(np.max(np.abs(ref_np - out_chunk)))
        assert err_chunk < 1e-4, f"M=32 FP32 recurrence max_err={err_chunk:.2e} >= 1e-4"

        # 2. 32 sequential M=1 decode steps
        eng.reset_deltanet_state(0)
        seq_outs = []
        for t in range(steps):
            ot, _, _ = eng.deltanet_recurrence_test(
                0, qkv_np[t : t + 1], z_np[t : t + 1], a_np[t : t + 1], b_np[t : t + 1],
                iters=1, reset_state=False,
            )
            seq_outs.append(ot[0])
        out_seq = np.stack(seq_outs, axis=0)
        err_seq = float(np.max(np.abs(ref_np - out_seq)))
        assert err_seq < 1e-4, f"32x M=1 FP32 recurrence max_err={err_seq:.2e} >= 1e-4"
        assert float(np.max(np.abs(out_chunk - out_seq))) < 1e-5
    _set_lightweight_cache()


@pytest.mark.parametrize("state_fp16", [False, True])
def test_deltanet_full_q4_layer_32_steps_parity(state_fp16: bool) -> None:
    """Verify full Q4 DeltaNet layer (`sg_deltanet_step_test`) matches pure MLX over 32 steps."""
    _set_lightweight_cache()
    steps = 32
    h = 256
    hk, hv, dk, dv = 2, 4, 128, 128
    bundle = _make_deltanet_layer_bundle(
        hidden_size=h, num_k_heads=hk, num_v_heads=hv, head_k_dim=dk, head_v_dim=dv, seed=777
    )
    rng = np.random.default_rng(778)
    x_np = rng.normal(0.0, 0.4, (steps, h)).astype(np.float16)

    # Pure MLX Q4 DeltaNet reference
    x_mx = mx.array(x_np)[None]
    qkv_mx = bundle["qkv_proj"](x_mx)  # type: ignore[operator]
    z_mx = bundle["z_proj"](x_mx)      # type: ignore[operator]
    ab_mx = x_mx.astype(mx.float32) @ bundle["ab_w"].astype(mx.float32).T  # type: ignore[union-attr]
    a_mx = ab_mx[..., :hv]
    b_mx = ab_mx[..., hv:]
    mid_mx, _, _ = _mlx_deltanet_conv_and_recurrence_ref(
        qkv_mx, z_mx, a_mx, b_mx,
        bundle["conv_w"], bundle["a_log"], bundle["dt_bias"], bundle["norm_w"],  # type: ignore[arg-type]
        num_k_heads=hk, num_v_heads=hv, head_k_dim=dk, head_v_dim=dv, eps=1e-6,
    )
    ref_mx = bundle["out_proj"](mid_mx.astype(mx.float16)).astype(mx.float32)  # type: ignore[operator]
    mx.eval(ref_mx)
    ref_np = np.asarray(ref_mx[0], dtype=np.float32)

    with NativeMetalEngine.for_deltanet_test(hidden_size=h, max_batch_tokens=64) as eng:
        eng.set_deltanet_layer_weights(0, state_fp16=state_fp16, **bundle)  # type: ignore[arg-type]
        eng.reset_deltanet_state(0)
        seq_outs = []
        for t in range(steps):
            ot, _, _ = eng.deltanet_step_test(0, x_np[t : t + 1], iters=1, reset_state=False)
            seq_outs.append(ot[0])
        out_seq = np.stack(seq_outs, axis=0)
        max_err = float(np.max(np.abs(ref_np - out_seq)))
        assert max_err < 3e-3, (
            f"Full Q4 DeltaNet (state_fp16={state_fp16}) 32-step max_err={max_err:.5f} >= 3e-3"
        )
    _set_lightweight_cache()


@pytest.mark.parametrize("kv_mode", ["fp16", "kivi_q4"])
def test_hybrid_3_deltanet_plus_1_attention_e2e_token_parity(kv_mode: str) -> None:
    """Verify Qwen3.5/3.8 3:1 hybrid (3 DeltaNet + 1 Attention) end-to-end token & logit parity
    and prove DeltaNet layers allocate ZERO KV cache bytes!"""
    _set_lightweight_cache()
    h, num_layers, hq, hkv, inter, vocab = 256, 4, 4, 2, 512, 512
    base_model = _make_synthetic_qwen3(
        hidden_size=h,
        num_layers=num_layers,
        num_heads=hq,
        num_kv_heads=hkv,
        intermediate_size=inter,
        vocab_size=vocab,
        seed=901,
        quantize=True,
    )
    dn_layers = {
        i: _make_deltanet_layer_bundle(
            hidden_size=h, num_k_heads=2, num_v_heads=4, head_k_dim=128, head_v_dim=128, seed=910 + i
        )
        for i in (0, 1, 2)
    }

    # Pure MLX 4-layer hybrid reference (layers 0,1,2 = DeltaNet, layer 3 = Attention)
    def _mlx_hybrid_forward(tokens: list[int]) -> np.ndarray:
        x_ids = mx.array([tokens], dtype=mx.int32)
        h_cur = base_model.model.embed_tokens(x_ids).astype(mx.float32)
        for li in range(num_layers):
            ly = base_model.model.layers[li]
            x_in = mx.fast.rms_norm(
                h_cur, ly.input_layernorm.weight.astype(mx.float32), 1e-6
            ).astype(mx.float16)
            if li in dn_layers:
                b = dn_layers[li]
                qkv_m = b["qkv_proj"](x_in)  # type: ignore[operator]
                z_m = b["z_proj"](x_in)      # type: ignore[operator]
                ab_m = x_in.astype(mx.float32) @ b["ab_w"].astype(mx.float32).T  # type: ignore[union-attr]
                hv = int(b["num_v_heads"])   # type: ignore[arg-type]
                mid_m, _, _ = _mlx_deltanet_conv_and_recurrence_ref(
                    qkv_m, z_m, ab_m[..., :hv], ab_m[..., hv:],
                    b["conv_w"], b["a_log"], b["dt_bias"], b["norm_w"],  # type: ignore[arg-type]
                    num_k_heads=int(b["num_k_heads"]),  # type: ignore[arg-type]
                    num_v_heads=hv,
                    head_k_dim=128,
                    head_v_dim=128,
                    eps=1e-6,
                )
                attn_out = b["out_proj"](mid_m.astype(mx.float16)).astype(mx.float32)  # type: ignore[operator]
            else:
                attn_out = ly.self_attn(x_in, mask="causal", cache=None).astype(mx.float32)
            h_cur = h_cur + attn_out
            x_mlp = mx.fast.rms_norm(
                h_cur, ly.post_attention_layernorm.weight.astype(mx.float32), 1e-6
            ).astype(mx.float16)
            h_cur = h_cur + ly.mlp(x_mlp).astype(mx.float32)
        h_fin = mx.fast.rms_norm(
            h_cur, base_model.model.norm.weight.astype(mx.float32), 1e-6
        ).astype(mx.float16)
        logits = base_model.model.embed_tokens.as_linear(h_fin).astype(mx.float32)
        mx.eval(logits)
        return np.asarray(logits[0, -1], dtype=np.float32)

    prompt = [7, 42, 113, 255, 8, 91, 304, 19, 64, 128, 17, 33]
    with (
        NativeMetalEngine.from_mlx_model(
            base_model,
            max_seq_len=512,
            max_batch_tokens=64,
            kv_mode=kv_mode,  # type: ignore[arg-type]
        ) as eng_all_attn,
        NativeMetalEngine.from_mlx_model(
            base_model,
            max_seq_len=512,
            max_batch_tokens=64,
            kv_mode=kv_mode,  # type: ignore[arg-type]
            deltanet_layers=dn_layers,
        ) as eng_hybrid,
    ):
        # Verify exact 1/4 KV cache memory (0 KV bytes for the 3 DeltaNet layers!)
        assert eng_hybrid.stats().kv_cache_bytes * 4 == eng_all_attn.stats().kv_cache_bytes

        # Prefill + 16 sequential decode steps: 100% exact token parity vs MLX reference!
        tok, lg = eng_hybrid.prefill(prompt, return_logits=True)
        assert lg is not None
        ref_lg = _mlx_hybrid_forward(prompt)
        assert float(np.max(np.abs(lg - ref_lg))) < 2e-2
        assert tok == int(np.argmax(ref_lg))

        seq = list(prompt) + [tok]
        for step in range(15):
            tok, lg = eng_hybrid.decode_step(tok, return_logits=True)
            assert lg is not None
            ref_lg = _mlx_hybrid_forward(seq)
            assert float(np.max(np.abs(lg - ref_lg))) < 2e-2, f"Hybrid step {step} logit drift"
            assert tok == int(np.argmax(ref_lg)), f"Hybrid step {step} token mismatch"
            seq.append(tok)
    _set_lightweight_cache()


# =============================================================================
# 3. Gemma-4 Native Layer Primitives (`layer_scalar`, `shared_kv_from_layer`, PLE)
# =============================================================================


@pytest.mark.parametrize("kv_mode", ["fp16", "kivi_q4"])
def test_gemma4_layer_scalar_shared_kv_and_ple_exact_parity(kv_mode: str) -> None:
    """Verify Gemma-4 `layer_scalar`, `shared_kv_from_layer` (0 extra KV bytes!), and PLE
    residual injection match pure MLX Gemma-4 reference across prefill + decode!"""
    _set_lightweight_cache()
    h, num_layers, hq, hkv, inter, vocab, ple_dim = 256, 4, 4, 2, 512, 512, 64
    model = _make_synthetic_qwen3(
        hidden_size=h,
        num_layers=num_layers,
        num_heads=hq,
        num_kv_heads=hkv,
        intermediate_size=inter,
        vocab_size=vocab,
        seed=1111,
        quantize=True,
    )
    scalars = [0.85, 1.15, 0.70, 1.05]
    # Layers 0, 1 own KV; layers 2, 3 share KV from layers 0, 1 (50% KV savings = 0 bytes for 2,3!)
    shared_kv = [-1, -1, 0, 1]

    # Configure PLE on layers 1 and 3 (gated + post-norm matching Gemma-4)
    mx.random.seed(1112)
    ple_hooks: dict[int, dict[str, mx.array]] = {}
    for li in (1, 3):
        ple_hooks[li] = {
            "ple_gate_w": (mx.random.normal((ple_dim, h)) * 0.08).astype(mx.float16),
            "ple_proj_w": (mx.random.normal((h, ple_dim)) * 0.08).astype(mx.float16),
            "ple_norm_w": (mx.ones((h,)) + mx.random.normal((h,)) * 0.05).astype(mx.float16),
            "ple_embed": (mx.random.normal((vocab, ple_dim)) * 0.25).astype(mx.float16),
        }
    mx.eval(*[v for d in ple_hooks.values() for v in d.values()])

    # Pure MLX Gemma-4 reference (exact shared KV + PLE + layer_scalar)
    def _mlx_gemma4_ref(tokens: list[int]) -> np.ndarray:
        x_ids = mx.array([tokens], dtype=mx.int32)
        seq_l = len(tokens)
        h_cur = model.model.embed_tokens(x_ids).astype(mx.float32)
        saved_kv: dict[int, tuple[mx.array, mx.array]] = {}
        for li in range(num_layers):
            ly = model.model.layers[li]
            attn = ly.self_attn
            x_in = mx.fast.rms_norm(
                h_cur, ly.input_layernorm.weight.astype(mx.float32), 1e-6
            ).astype(mx.float16)
            q = attn.q_proj(x_in).reshape(1, seq_l, hq, 128)
            q = attn.q_norm(q).transpose(0, 2, 1, 3)
            q = attn.rope(q)
            if shared_kv[li] >= 0:
                k, v = saved_kv[shared_kv[li]]
            else:
                k = attn.k_proj(x_in).reshape(1, seq_l, hkv, 128)
                v = attn.v_proj(x_in).reshape(1, seq_l, hkv, 128).transpose(0, 2, 1, 3)
                k = attn.k_norm(k).transpose(0, 2, 1, 3)
                k = attn.rope(k)
                saved_kv[li] = (k, v)
            ao = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=128**-0.5, mask="causal" if seq_l > 1 else None
            )
            ao = ao.transpose(0, 2, 1, 3).reshape(1, seq_l, hq * 128)
            h_cur = h_cur + attn.o_proj(ao).astype(mx.float32)
            x_mlp = mx.fast.rms_norm(
                h_cur, ly.post_attention_layernorm.weight.astype(mx.float32), 1e-6
            ).astype(mx.float16)
            h_cur = h_cur + ly.mlp(x_mlp).astype(mx.float32)
            if li in ple_hooks:
                ph = ple_hooks[li]
                gate = nn.gelu_approx(h_cur @ ph["ple_gate_w"].astype(mx.float32).T)
                pe = ph["ple_embed"][x_ids].astype(mx.float32)
                proj = (gate * pe) @ ph["ple_proj_w"].astype(mx.float32).T
                proj = mx.fast.rms_norm(proj, ph["ple_norm_w"].astype(mx.float32), 1e-6)
                h_cur = h_cur + proj
            h_cur = h_cur * scalars[li]
        h_fin = mx.fast.rms_norm(
            h_cur, model.model.norm.weight.astype(mx.float32), 1e-6
        ).astype(mx.float16)
        logits = model.model.embed_tokens.as_linear(h_fin).astype(mx.float32)
        mx.eval(logits)
        return np.asarray(logits[0, -1], dtype=np.float32)

    # Use > 132 tokens so KIVI Q4 mode exercises quantized shared-KV blocks too!
    prompt = [int((i * 53 + 11) % vocab) for i in range(160)]
    with (
        NativeMetalEngine.from_mlx_model(
            model, max_seq_len=512, max_batch_tokens=256, kv_mode=kv_mode  # type: ignore[arg-type]
        ) as eng_full,
        NativeMetalEngine.from_mlx_model(
            model,
            max_seq_len=512,
            max_batch_tokens=256,
            kv_mode=kv_mode,  # type: ignore[arg-type]
            layer_scalars=scalars,
            shared_kv_from_layer=shared_kv,
            ple_hooks=ple_hooks,
        ) as eng_g4,
    ):
        # Prove EXACTLY 0 extra KV bytes allocated for the 2 shared-KV layers (2/4 = 50%!)
        assert eng_g4.stats().kv_cache_bytes * 2 == eng_full.stats().kv_cache_bytes

        tok, lg = eng_g4.prefill(prompt, return_logits=True)
        assert lg is not None
        ref_lg = _mlx_gemma4_ref(prompt)
        if kv_mode == "fp16":
            assert float(np.max(np.abs(lg - ref_lg))) < 2e-2
            assert tok == int(np.argmax(ref_lg))
        else:
            assert _softmax_kl(ref_lg, lg) < 0.02
            assert tok == int(np.argmax(ref_lg))

        # 8 decode steps verifying shared-KV + PLE + layer_scalar continuity!
        seq = list(prompt) + [int(np.argmax(ref_lg))]
        cur_tok = int(np.argmax(ref_lg))
        kivi_matches = int(tok == cur_tok)
        for step in range(8):
            tok, lg = eng_g4.decode_step(cur_tok, return_logits=True)
            assert lg is not None
            ref_lg = _mlx_gemma4_ref(seq)
            ref_tok = int(np.argmax(ref_lg))
            if kv_mode == "fp16":
                assert float(np.max(np.abs(lg - ref_lg))) < 2e-2, f"Gemma-4 step {step} drift"
                assert tok == ref_tok, f"Gemma-4 FP16 step {step} argmax mismatch"
            else:
                assert _softmax_kl(ref_lg, lg) < 0.02, f"Gemma-4 KIVI step {step} KL"
                kivi_matches += int(tok == ref_tok)
            cur_tok = ref_tok
            seq.append(cur_tok)
        if kv_mode == "kivi_q4":
            assert kivi_matches >= 8, f"Gemma-4 KIVI argmax match {kivi_matches}/9"

        # Verify Q-only shared-KV model (no k_proj/v_proj/k_norm on shared layers) matches bit-exact!
        if kv_mode == "fp16":
            model_qonly = _make_synthetic_qwen3(
                hidden_size=h,
                num_layers=num_layers,
                num_heads=hq,
                num_kv_heads=hkv,
                intermediate_size=inter,
                vocab_size=vocab,
                seed=1111,
                quantize=True,
            )
            for li in (2, 3):
                delattr(model_qonly.model.layers[li].self_attn, "k_proj")
                delattr(model_qonly.model.layers[li].self_attn, "v_proj")
                model_qonly.model.layers[li].self_attn.k_norm = None
            with NativeMetalEngine.from_mlx_model(
                model_qonly,
                max_seq_len=512,
                max_batch_tokens=256,
                kv_mode="fp16",
                layer_scalars=scalars,
                shared_kv_from_layer=shared_kv,
                ple_hooks=ple_hooks,
            ) as eng_qonly:
                assert eng_qonly.stats().kv_cache_bytes == eng_g4.stats().kv_cache_bytes
                assert (
                    eng_qonly.stats().weight_bytes_active_decode
                    < eng_g4.stats().weight_bytes_active_decode
                )
                tq, lgq = eng_qonly.prefill(prompt, return_logits=True)
                assert lgq is not None
                ref0 = _mlx_gemma4_ref(prompt)
                assert tq == int(np.argmax(ref0))
                assert float(np.max(np.abs(lgq - ref0))) < 2e-2

        # Also verify runtime PLE override (`set_ple_input`) changes logits identically to embed table!
        if kv_mode == "fp16":
            eng_g4.reset_kv()
            t_tab, lg_tab = eng_g4.prefill(prompt[:8], return_logits=True)
            eng_g4.reset_kv()
            for li in (1, 3):
                pe_in = ple_hooks[li]["ple_embed"][mx.array(prompt[:8], dtype=mx.int32)]
                eng_g4.set_ple_input(li, pe_in)
            t_rt, lg_rt = eng_g4.prefill(prompt[:8], return_logits=True)
            assert lg_tab is not None and lg_rt is not None
            assert t_rt == t_tab
            assert float(np.max(np.abs(lg_rt - lg_tab))) == 0.0
    _set_lightweight_cache()
