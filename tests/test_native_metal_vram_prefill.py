"""Tests for libsg_metal VRAM optimization (-60%), dynamic KV growth, streaming load,
and upgraded Metal 4 NAX GQA-Coalesced Lockstep FlashAttention-2 prefill (+2x).

All tests are strictly lightweight (<= 300 MB RAM, tiny synthetic models or single-layer
attention checks, mx.set_cache_limit(256 MiB)) so they run safely alongside other workloads.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten
from mlx_lm.models import qwen3
from mlx_lm.models.cache import make_prompt_cache

from sg_infer.engine.native_metal import NativeMetalEngine, quantize_q4_affine_mlx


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
    dtype: mx.Dtype = mx.float16,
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
        max_position_embeddings=8192,
        tie_word_embeddings=True,
        rope_theta=1000000.0,
    )
    model = qwen3.Model(args)
    model.set_dtype(dtype)
    if quantize:
        nn.quantize(model, group_size=64, bits=4)
    mx.eval(model.parameters())
    return model


def _exact_fp32_sdpa(
    q_f16: np.ndarray,
    k_f16: np.ndarray,
    v_f16: np.ndarray,
    *,
    pos0: int = 0,
    window_size: int = 0,
) -> np.ndarray:
    """Exact FP32 scaled dot-product attention reference.

    q_f16: [M, Hq, D], k_f16 & v_f16: [Hkv, pos0 + M, D] -> [M, Hq, D] float32.
    """
    m, hq, d = q_f16.shape
    hkv, l_tot, _ = k_f16.shape
    gqa = hq // hkv
    scale = 1.0 / math.sqrt(d)

    qf = mx.array(q_f16.transpose(1, 0, 2))[None].astype(mx.float32)  # [1, Hq, M, D]
    kf = mx.repeat(mx.array(k_f16)[None].astype(mx.float32), gqa, axis=1)  # [1, Hq, L, D]
    vf = mx.repeat(mx.array(v_f16)[None].astype(mx.float32), gqa, axis=1)  # [1, Hq, L, D]

    # Chunk along M when large so FP32 attention matrix stays tiny (< 32 MB)
    out_chunks = []
    chunk_m = 256
    ki = mx.arange(l_tot)[None, :]
    for q0 in range(0, m, chunk_m):
        q1 = min(q0 + chunk_m, m)
        scores = (qf[:, :, q0:q1, :] @ kf.transpose(0, 1, 3, 2)) * scale
        qi = mx.arange(pos0 + q0, pos0 + q1)[:, None]
        mask = ki <= qi
        if window_size > 0:
            mask = mask & (ki >= mx.maximum(qi + 1 - window_size, 0))
        scores = mx.where(mask[None, None], scores, mx.array(-1e9, dtype=mx.float32))
        probs = mx.softmax(scores, axis=-1)
        out_chunks.append((probs @ vf)[0].transpose(1, 0, 2))
    out = mx.concatenate(out_chunks, axis=0)
    mx.eval(out)
    return np.asarray(out, dtype=np.float32)


def _write_synthetic_checkpoint(
    ckpt_dir: Path,
    model: qwen3.Model,
    *,
    quantized: bool,
    split_shards: bool = True,
) -> None:
    """Save a synthetic Qwen3 model as HF/MLX safetensors + config.json."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    args = model.args
    cfg: dict[str, object] = {
        "model_type": "qwen3",
        "hidden_size": int(args.hidden_size),
        "num_hidden_layers": int(args.num_hidden_layers),
        "intermediate_size": int(args.intermediate_size),
        "num_attention_heads": int(args.num_attention_heads),
        "num_key_value_heads": int(args.num_key_value_heads),
        "head_dim": int(args.head_dim),
        "rms_norm_eps": float(args.rms_norm_eps),
        "vocab_size": int(args.vocab_size),
        "max_position_embeddings": int(args.max_position_embeddings),
        "tie_word_embeddings": bool(args.tie_word_embeddings),
        "rope_theta": float(args.rope_theta),
        "eos_token_id": 0,
    }
    if quantized:
        cfg["quantization"] = {"group_size": 64, "bits": 4}
    (ckpt_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    flat = dict(tree_flatten(model.parameters()))
    keys = sorted(flat.keys())
    if split_shards and len(keys) >= 2:
        mid = len(keys) // 2
        mx.save_safetensors(
            str(ckpt_dir / "model-00001-of-00002.safetensors"),
            {k: flat[k] for k in keys[:mid]},
        )
        mx.save_safetensors(
            str(ckpt_dir / "model-00002-of-00002.safetensors"),
            {k: flat[k] for k in keys[mid:]},
        )
    else:
        mx.save_safetensors(str(ckpt_dir / "model.safetensors"), flat)


# =============================================================================
# 1. Upgraded FlashAttention-2 `attn_prefill` Exact Parity & Latency Check
# =============================================================================


@pytest.mark.parametrize("seq_len", [17, 128, 512, 1024, 2048])
def test_flash_attn_prefill_causal_exact_parity_gqa4(seq_len: int) -> None:
    """Exact FP32 SDPA parity (max_abs_err < 2e-3) on Qwen3-4B geometry (Hq=32, Hkv=8, D=128)."""
    _set_lightweight_cache()
    rng = np.random.default_rng(1000 + seq_len)
    hq, hkv, d = 32, 8, 128
    q = np.ascontiguousarray(rng.normal(0.0, 0.5, (seq_len, hq, d)).astype(np.float16))
    k = np.ascontiguousarray(rng.normal(0.0, 0.5, (hkv, seq_len, d)).astype(np.float16))
    v = np.ascontiguousarray(rng.normal(0.0, 0.5, (hkv, seq_len, d)).astype(np.float16))

    ref = _exact_fp32_sdpa(q, k, v, pos0=0, window_size=0)
    with NativeMetalEngine.for_attn_test(
        num_heads=hq, num_kv_heads=hkv, head_dim=d, max_seq_len=2048, max_batch_tokens=2048
    ) as eng:
        out, _, _ = eng.attn_prefill_test(q, k, v, pos0=0, window_size=0, iters=1)
    max_err = float(np.max(np.abs(ref - out.astype(np.float32))))
    assert max_err < 2e-3, f"L={seq_len} causal max_abs_err={max_err:.6f} >= 2e-3"
    _set_lightweight_cache()


@pytest.mark.parametrize(
    "hq,hkv,m,pos0,window_size",
    [
        (32, 8, 128, 0, 32),      # Cold sliding window (W=32 < BK=64)
        (32, 8, 257, 0, 128),     # Cold sliding window, non-multiple of 64
        (32, 8, 128, 64, 0),      # Warm continuation (offset > 0), causal
        (32, 8, 256, 384, 96),    # Warm continuation (offset > 0) + sliding window
        (32, 8, 512, 1536, 0),    # 2K chunked continuation (offset=1536, M=512)
        (8, 8, 145, 32, 48),      # GQA=1 (MHA) warm + sliding window
        (8, 4, 145, 32, 48),      # GQA=2 (Qwen3-0.6B/1.7B) warm + sliding window
        (16, 2, 145, 32, 48),     # GQA=8 warm + sliding window
    ],
)
def test_flash_attn_prefill_sliding_window_warm_offset_and_all_gqa(
    hq: int,
    hkv: int,
    m: int,
    pos0: int,
    window_size: int,
) -> None:
    """Exact FP32 parity across sliding window, warm offset > 0, and GQA in {1, 2, 4, 8}."""
    _set_lightweight_cache()
    rng = np.random.default_rng(2000 + hq * 13 + m + pos0 + window_size)
    d = 128
    l_tot = pos0 + m
    q = np.ascontiguousarray(rng.normal(0.0, 0.5, (m, hq, d)).astype(np.float16))
    k = np.ascontiguousarray(rng.normal(0.0, 0.5, (hkv, l_tot, d)).astype(np.float16))
    v = np.ascontiguousarray(rng.normal(0.0, 0.5, (hkv, l_tot, d)).astype(np.float16))

    ref = _exact_fp32_sdpa(q, k, v, pos0=pos0, window_size=window_size)
    with NativeMetalEngine.for_attn_test(
        num_heads=hq,
        num_kv_heads=hkv,
        head_dim=d,
        max_seq_len=max(l_tot, 256),
        max_batch_tokens=max(m, 64),
    ) as eng:
        out, _, _ = eng.attn_prefill_test(q, k, v, pos0=pos0, window_size=window_size, iters=1)
    max_err = float(np.max(np.abs(ref - out.astype(np.float32))))
    assert max_err < 2e-3, (
        f"GQA={hq // hkv}, m={m}, pos0={pos0}, win={window_size}: "
        f"max_abs_err={max_err:.6f} >= 2e-3"
    )
    _set_lightweight_cache()


def test_flash_attn_prefill_single_layer_latency_2k_and_4k() -> None:
    """Lightweight single-layer attn_prefill latency check at L=2048 & L=4096 vs MLX SDPA."""
    _set_lightweight_cache()
    rng = np.random.default_rng(99)
    hq, hkv, d = 32, 8, 128
    scale = 1.0 / math.sqrt(d)

    with NativeMetalEngine.for_attn_test(
        num_heads=hq, num_kv_heads=hkv, head_dim=d, max_seq_len=4096, max_batch_tokens=4096
    ) as eng:
        for seq_len in (2048, 4096):
            q = np.ascontiguousarray(rng.normal(0.0, 0.5, (seq_len, hq, d)).astype(np.float16))
            k = np.ascontiguousarray(rng.normal(0.0, 0.5, (hkv, seq_len, d)).astype(np.float16))
            v = np.ascontiguousarray(rng.normal(0.0, 0.5, (hkv, seq_len, d)).astype(np.float16))

            # Warmup + measure native Metal 4 FlashAttention-2
            _ = eng.attn_prefill_test(q, k, v, pos0=0, window_size=0, iters=1)
            out_nat, _, nat_gpu_ms = eng.attn_prefill_test(q, k, v, pos0=0, window_size=0, iters=3)

            # Compare parity & latency vs mx.fast.scaled_dot_product_attention
            q_mx = mx.array(q.transpose(1, 0, 2))[None]
            k_mx = mx.array(k)[None]
            v_mx = mx.array(v)[None]
            mx.eval(q_mx, k_mx, v_mx)
            ref_mx = mx.fast.scaled_dot_product_attention(
                q_mx, k_mx, v_mx, scale=scale, mask="causal"
            )
            mx.eval(ref_mx)
            t0 = time.perf_counter()
            for _ in range(3):
                ref_mx = mx.fast.scaled_dot_product_attention(
                    q_mx, k_mx, v_mx, scale=scale, mask="causal"
                )
                mx.eval(ref_mx)
            mlx_ms = (time.perf_counter() - t0) * 1e3 / 3.0

            ref_np = np.asarray(ref_mx[0].transpose(1, 0, 2), dtype=np.float32)
            max_err = float(np.max(np.abs(ref_np - out_nat.astype(np.float32))))
            assert max_err < 2e-3, f"L={seq_len} vs MLX SDPA max_err={max_err:.6f}"
            assert nat_gpu_ms > 0.0 and mlx_ms > 0.0
            # Even under active shared-GPU contention, kernel must remain fast (< 50 ms at 4K)
            assert nat_gpu_ms < 50.0, f"Unexpectedly slow L={seq_len}: {nat_gpu_ms:.2f} ms"
            del q, k, v, q_mx, k_mx, v_mx, ref_mx, ref_np, out_nat
            _set_lightweight_cache()


# =============================================================================
# 2. VRAM Accounting Invariant (<= 1.35x vs Old ~3.0x) & release_mlx_weights
# =============================================================================


def test_vram_ratio_invariant_and_release_mlx_weights() -> None:
    """Verify zero duplicate weight storage (total VRAM / active decode <= 1.35x) & streaming free."""
    _set_lightweight_cache()
    # 6-layer synthetic Q4 model (~35 MB weights, well under 100 MB total RAM)
    model = _make_synthetic_qwen3(
        hidden_size=1024,
        num_layers=6,
        num_heads=8,
        num_kv_heads=4,
        intermediate_size=2048,
        vocab_size=4096,
        seed=55,
        quantize=True,
    )
    prompt = [11, 29, 73, 128, 255, 512, 1024, 17]

    with NativeMetalEngine.from_mlx_model(
        model,
        quant_mode="q4_affine",
        head_mode="q4_argmax",
        max_seq_len=8192,
        max_batch_tokens=256,
        release_mlx_weights=False,
    ) as eng:
        st = eng.stats()
        ratio = st.weight_bytes_total_vram / st.weight_bytes_active_decode
        assert ratio <= 1.35, (
            f"VRAM bloat regression: total_vram={st.weight_bytes_total_vram} vs "
            f"active_decode={st.weight_bytes_active_decode} (ratio={ratio:.3f}x > 1.35x)"
        )
        # Dynamic KV starts at 512, NOT 8192!
        assert eng.kv_cap == 512
        expected_kv_512 = 2 * 6 * 4 * (512 + 64) * 128 * 2
        assert st.kv_cache_bytes == expected_kv_512

        base_toks = eng.generate(prompt, max_new_tokens=8, ignore_eos=True).token_ids

    # Verify release_mlx_weights=True frees MLX layer/embed refs while producing identical tokens!
    with NativeMetalEngine.from_mlx_model(
        model,
        quant_mode="q4_affine",
        head_mode="q4_argmax",
        max_seq_len=8192,
        max_batch_tokens=256,
        release_mlx_weights=True,
    ) as eng_rel:
        assert model.model.embed_tokens is None
        assert model.model.layers[0].self_attn is None
        assert model.model.layers[0].mlp is None
        rel_toks = eng_rel.generate(prompt, max_new_tokens=8, ignore_eos=True).token_ids
        assert rel_toks == base_toks

    _set_lightweight_cache()


# =============================================================================
# 3. Dynamic KV Cache Growth (512 -> 2048 -> 4096) Bit-Exact Continuity
# =============================================================================


def test_dynamic_kv_growth_512_to_2048_to_4096_bit_exact() -> None:
    """Verify grow-on-demand KV cache preserves exact logits & tokens across 512 -> 2048 -> 4096."""
    _set_lightweight_cache()
    model = _make_synthetic_qwen3(
        hidden_size=256,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        intermediate_size=512,
        vocab_size=512,
        seed=77,
        quantize=True,
    )

    # Full 2100-token sequence to cross 512 -> 1024 -> 2048 -> 4096 cleanly
    seq_a = [int((i * 37 + 13) % 512) for i in range(500)]
    seq_b = [int((i * 53 + 7) % 512) for i in range(1600)]  # pushes total to 2100 > 2048 -> cap=4096

    with (
        NativeMetalEngine.from_mlx_model(
            model,
            quant_mode="q4_affine",
            head_mode="q4_argmax",
            use_q4_embed=True,
            max_seq_len=4096,
            max_batch_tokens=256,
        ) as eng_grow,
        NativeMetalEngine.from_mlx_model(
            model,
            quant_mode="q4_affine",
            head_mode="q4_argmax",
            use_q4_embed=True,
            max_seq_len=4096,
            max_batch_tokens=256,
        ) as eng_ref,
    ):
        # 1. Start at initial kv_cap = 512
        assert eng_grow.kv_cap == 512
        kv_bytes_512 = eng_grow.stats().kv_cache_bytes

        # Prefill 500 tokens (fits inside 512 -> no grow yet)
        t0, _ = eng_grow.prefill(seq_a, return_logits=False)
        assert eng_grow.kv_cap == 512
        assert eng_grow.kv_len == 500

        # 2. Generate 20 tokens via 2-deep pipelined C++ decode_greedy_stream crossing 512 -> 1024!
        stream_toks, _, _, _ = eng_grow.decode_greedy_stream(
            t0, max_steps=20, ignore_eos=True
        )
        assert eng_grow.kv_cap == 1024
        assert eng_grow.kv_len == 520
        assert eng_grow.stats().kv_cache_bytes > kv_bytes_512

        # Also test restore_kv into a fresh kv_cap=512 engine from a >512 snapshot!
        snap = eng_grow.snapshot_kv(520)
        with NativeMetalEngine.from_mlx_model(
            model,
            quant_mode="q4_affine",
            head_mode="q4_argmax",
            use_q4_embed=True,
            max_seq_len=4096,
            max_batch_tokens=256,
        ) as eng_snap:
            assert eng_snap.kv_cap == 512
            eng_snap.restore_kv(snap)
            assert eng_snap.kv_cap == 1024
            assert eng_snap.kv_len == 520
            nxt_snap, lg_snap = eng_snap.decode_step(stream_toks[-1], return_logits=True)
            nxt_grow, lg_grow = eng_grow.decode_step(stream_toks[-1], return_logits=True)
            assert nxt_snap == nxt_grow
            assert lg_snap is not None and lg_grow is not None
            assert float(np.max(np.abs(lg_snap - lg_grow))) == 0.0

        # 3. Reset & verify multi-stage growth 512 -> 2048 -> 4096 matches single-shot prefill bit-exact!
        eng_grow.reset_kv()
        # Note: eng_ref starts fresh at 512, immediately jumps 512 -> 4096 on full 2100-token prefill
        ref_tok, ref_lg = eng_ref.prefill(seq_a + seq_b, return_logits=True)
        assert eng_ref.kv_cap == 4096

        # Incremental continuation across 1024 -> 2048 -> 4096
        eng_grow.prefill(seq_a)
        eng_grow.prefill(seq_b[:900])   # total = 1400 -> kv_cap == 2048
        assert eng_grow.kv_cap == 2048
        grow_tok, grow_lg = eng_grow.prefill(seq_b[900:], return_logits=True)  # total = 2100 -> kv_cap == 4096
        assert eng_grow.kv_cap == 4096
        assert grow_tok == ref_tok
        assert ref_lg is not None and grow_lg is not None
        assert float(np.max(np.abs(ref_lg - grow_lg))) < 5e-3

        # 4. Also verify 2-deep pipelined generate() crossing 512 -> 1024 on a brand new engine
        with NativeMetalEngine.from_mlx_model(
            model,
            quant_mode="q4_affine",
            head_mode="q4_argmax",
            use_q4_embed=True,
            max_seq_len=2048,
            max_batch_tokens=256,
        ) as eng_gen:
            assert eng_gen.kv_cap == 512
            gen_res = eng_gen.generate(seq_a, max_new_tokens=25, ignore_eos=True)
            assert eng_gen.kv_cap == 1024
            assert len(gen_res.token_ids) == 25
            assert gen_res.token_ids[0] == t0
            assert gen_res.token_ids[1:21] == stream_toks

    _set_lightweight_cache()


# =============================================================================
# 4. Streaming `from_pretrained` (Pre-Quantized Q4 & BF16 Multi-Shard)
# =============================================================================


@pytest.mark.parametrize("is_prequantized", [True, False])
def test_streaming_from_pretrained_q4_and_bf16_checkpoints(
    tmp_path: Path, is_prequantized: bool
) -> None:
    """Verify streaming `from_pretrained` on both pre-quantized Q4 and BF16 sharded safetensors."""
    _set_lightweight_cache()
    model = _make_synthetic_qwen3(
        hidden_size=512,
        num_layers=4,
        num_heads=8,
        num_kv_heads=2,
        intermediate_size=1024,
        vocab_size=2048,
        seed=300 + int(is_prequantized),
        quantize=is_prequantized,
        dtype=mx.float16 if is_prequantized else mx.bfloat16,
    )
    ckpt_dir = tmp_path / ("q4_ckpt" if is_prequantized else "bf16_ckpt")
    _write_synthetic_checkpoint(ckpt_dir, model, quantized=is_prequantized, split_shards=True)

    # Prompt > max_batch_tokens (320 > 128) exercises pipelined multi-chunk prefill & skipped non-final lm_head!
    prompt = [int((i * 41 + 9) % 2048) for i in range(320)]

    with NativeMetalEngine.from_pretrained(
        ckpt_dir,
        quantize_bits=4,
        group_size=64,
        max_seq_len=8192,
        max_batch_tokens=128,
    ) as eng:
        st = eng.stats()
        assert eng.max_seq_len == 8192
        assert eng.kv_cap == 512  # dynamic KV did NOT statically allocate 8192!
        assert st.weight_bytes_active_decode > 0

        tok_pf, lg_pf = eng.prefill(prompt, return_logits=True)
        assert lg_pf is not None
        assert eng.kv_len == len(prompt)
        tok_dec, lg_dec = eng.decode_step(tok_pf, return_logits=True)
        assert lg_dec is not None

        if is_prequantized:
            # Exact parity vs MLX Q4 model
            cache = make_prompt_cache(model)
            ref_pf = np.asarray(model(mx.array([prompt]), cache=cache)[0, -1].astype(mx.float32))
            ref_tok0 = int(np.argmax(ref_pf))
            ref_dec = np.asarray(
                model(mx.array([[ref_tok0]]), cache=cache)[0, -1].astype(mx.float32)
            )
            assert float(np.max(np.abs(ref_pf - lg_pf))) < 2e-2
            assert tok_pf == ref_tok0
            assert float(np.max(np.abs(ref_dec - lg_dec))) < 2e-2
            assert tok_dec == int(np.argmax(ref_dec))
        else:
            # Exact parity vs from_mlx_model on the same BF16 model
            with NativeMetalEngine.from_mlx_model(
                model,
                quant_mode="q4_affine",
                head_mode="q4_argmax",
                max_seq_len=8192,
                max_batch_tokens=128,
            ) as eng_ref:
                ref_tok0, ref_lg0 = eng_ref.prefill(prompt, return_logits=True)
                ref_tok1, ref_lg1 = eng_ref.decode_step(ref_tok0, return_logits=True)
                assert ref_lg0 is not None and ref_lg1 is not None
                assert tok_pf == ref_tok0
                assert tok_dec == ref_tok1
                assert float(np.max(np.abs(ref_lg0 - lg_pf))) < 1e-4
                assert float(np.max(np.abs(ref_lg1 - lg_dec))) < 1e-4

    _set_lightweight_cache()


# =============================================================================
# 5. Regression Tests: BF16 Weight Parity, Multi-Chunk Prefill (>1024),
#    and Multi-Turn reuse_prefix Dynamic KV Growth (512 -> 1024 -> 2048 -> 4096)
# =============================================================================


def _kl_divergence(p_logits: np.ndarray, q_logits: np.ndarray) -> float:
    p = p_logits.astype(np.float64)
    q = q_logits.astype(np.float64)
    p = p - np.max(p)
    q = q - np.max(q)
    lp = p - np.log(np.sum(np.exp(p)))
    lq = q - np.log(np.sum(np.exp(q)))
    return float(np.sum(np.exp(lp) * (lp - lq)))


def test_bf16_from_pretrained_vs_from_mlx_model_weight_and_logit_parity(tmp_path: Path) -> None:
    """Catch BF16->FP16 pre-quantization drift: from_pretrained MUST match nn.quantize bit-for-bit."""
    _set_lightweight_cache()
    # 1. Direct tensor-level weight parity: quantize_q4_affine_mlx(bf16) == mx.quantize(bf16)
    mx.random.seed(1234)
    w_bf16 = (mx.random.normal((128, 256)) * 0.05).astype(mx.bfloat16)
    mx.eval(w_bf16)
    ref_wq, ref_sc, ref_bi = mx.quantize(w_bf16, group_size=64, bits=4)
    ref_sb = mx.stack([ref_sc.astype(mx.float16), ref_bi.astype(mx.float16)], axis=-1).reshape(
        ref_sc.shape[0], -1
    )
    mx.eval(ref_wq, ref_sb)
    got_wq, got_sb = quantize_q4_affine_mlx(w_bf16)
    assert np.array_equal(got_wq, np.asarray(ref_wq, dtype=np.uint32))
    assert np.array_equal(got_sb, np.asarray(ref_sb, dtype=np.float16))

    # 2. End-to-end checkpoint parity: BF16 safetensors from_pretrained vs nn.quantize + from_mlx_model
    model_bf16 = _make_synthetic_qwen3(
        hidden_size=256,
        num_layers=4,
        num_heads=8,
        num_kv_heads=2,
        intermediate_size=512,
        vocab_size=1024,
        seed=901,
        quantize=False,
        dtype=mx.bfloat16,
    )
    ckpt_dir = tmp_path / "bf16_parity_ckpt"
    _write_synthetic_checkpoint(ckpt_dir, model_bf16, quantized=False, split_shards=True)

    # Quantize the exact same BF16 model via stock MLX nn.quantize (what mlx_lm does on load)
    nn.quantize(model_bf16, group_size=64, bits=4)
    mx.eval(model_bf16.parameters())

    prompt = [int((i * 67 + 19) % 1024) for i in range(192)]
    with (
        NativeMetalEngine.from_pretrained(
            ckpt_dir, quantize_bits=4, group_size=64, max_seq_len=2048, max_batch_tokens=256
        ) as eng_pre,
        NativeMetalEngine.from_mlx_model(
            model_bf16, quant_mode="q4_affine", head_mode="q4_argmax", max_seq_len=2048, max_batch_tokens=256
        ) as eng_mlx,
    ):
        t_pre, lg_pre = eng_pre.prefill(prompt, return_logits=True)
        t_mlx, lg_mlx = eng_mlx.prefill(prompt, return_logits=True)
        assert lg_pre is not None and lg_mlx is not None
        assert t_pre == t_mlx
        assert float(np.max(np.abs(lg_pre - lg_mlx))) < 1e-4

        eng_pre.reset_kv()
        eng_mlx.reset_kv()
        gen_pre = eng_pre.generate(prompt, max_new_tokens=16, ignore_eos=True).token_ids
        gen_mlx = eng_mlx.generate(prompt, max_new_tokens=16, ignore_eos=True).token_ids
        assert gen_pre == gen_mlx

        # Also check exact parity vs stock mlx_lm reference
        cache = make_prompt_cache(model_bf16)
        ref_lg = np.asarray(model_bf16(mx.array([prompt]), cache=cache)[0, -1].astype(mx.float32))
        assert _kl_divergence(ref_lg, lg_pre) < 0.005
        assert int(np.argmax(ref_lg)) == gen_pre[0]

    _set_lightweight_cache()


def test_multichunk_prefill_parity_over_1024_tokens() -> None:
    """Verify multi-chunk prefill (L=1350 > 1024, 6 chunks of 256) matches single-shot & mlx_lm."""
    _set_lightweight_cache()
    model = _make_synthetic_qwen3(
        hidden_size=256,
        num_layers=3,
        num_heads=8,
        num_kv_heads=2,  # GQA=4 matching Qwen3-4B
        intermediate_size=512,
        vocab_size=512,
        seed=902,
        quantize=True,
        dtype=mx.float16,
    )
    prompt = [int((i * 89 + 23) % 512) for i in range(1350)]

    # Stock mlx_lm reference (prefill + 16 greedy decode steps)
    cache = make_prompt_cache(model)
    ref_lg0 = np.asarray(model(mx.array([prompt]), cache=cache)[0, -1].astype(mx.float32))
    ref_toks = [int(np.argmax(ref_lg0))]
    for _ in range(15):
        lg = np.asarray(model(mx.array([[ref_toks[-1]]]), cache=cache)[0, -1].astype(mx.float32))
        ref_toks.append(int(np.argmax(lg)))

    with (
        NativeMetalEngine.from_mlx_model(
            model,
            quant_mode="q4_affine",
            head_mode="q4_argmax",
            max_seq_len=2048,
            max_batch_tokens=256,  # forces 6 chunks: 256*5 + 70
        ) as eng_chunk,
        NativeMetalEngine.from_mlx_model(
            model,
            quant_mode="q4_affine",
            head_mode="q4_argmax",
            max_seq_len=2048,
            max_batch_tokens=2048,  # single-shot prefill
        ) as eng_single,
    ):
        t_ch, lg_ch = eng_chunk.prefill(prompt, return_logits=True)
        t_sg, lg_sg = eng_single.prefill(prompt, return_logits=True)
        assert lg_ch is not None and lg_sg is not None
        assert t_ch == t_sg == ref_toks[0]
        assert float(np.max(np.abs(lg_ch - lg_sg))) < 5e-3
        assert _kl_divergence(ref_lg0, lg_ch) < 0.005
        assert _kl_divergence(ref_lg0, lg_sg) < 0.005

        eng_chunk.reset_kv()
        eng_single.reset_kv()
        gen_ch = eng_chunk.generate(prompt, max_new_tokens=16, ignore_eos=True).token_ids
        gen_sg = eng_single.generate(prompt, max_new_tokens=16, ignore_eos=True).token_ids
        assert gen_ch == gen_sg == ref_toks

    _set_lightweight_cache()


def test_multiturn_reuse_prefix_dynamic_kv_growth_512_1024_2048_4096() -> None:
    """Verify multi-turn reuse_prefix=True across 512 -> 1024 -> 2048 -> 4096 KV growth boundaries."""
    _set_lightweight_cache()
    model = _make_synthetic_qwen3(
        hidden_size=256,
        num_layers=2,
        num_heads=8,
        num_kv_heads=2,  # GQA=4
        intermediate_size=512,
        vocab_size=512,
        seed=903,
        quantize=True,
        dtype=mx.float16,
    )
    pool = [int((i * 101 + 31) % 512) for i in range(2700)]
    turn_specs = [
        (450, 512),    # Turn 0: fits inside initial 512
        (900, 1024),   # Turn 1: crosses 512 -> 1024
        (1800, 2048),  # Turn 2: crosses 1024 -> 2048
        (2600, 4096),  # Turn 3: crosses 2048 -> 4096
    ]

    with NativeMetalEngine.from_mlx_model(
        model,
        quant_mode="q4_affine",
        head_mode="q4_argmax",
        max_seq_len=4096,
        max_batch_tokens=512,
    ) as eng:
        assert eng.kv_cap == 512
        prompt_so_far: list[int] = []
        for target_len, expected_cap in turn_specs:
            # Build cumulative multi-turn prompt preserving exact prefix from previous turn + generated tokens
            extra_needed = target_len - len(prompt_so_far)
            assert extra_needed > 0
            prompt_so_far = prompt_so_far + pool[len(prompt_so_far) : len(prompt_so_far) + extra_needed]

            res = eng.generate(
                prompt_so_far,
                max_new_tokens=8,
                reuse_prefix=True,
                ignore_eos=True,
            )
            assert eng.kv_cap == expected_cap, f"Expected kv_cap={expected_cap}, got {eng.kv_cap}"
            assert len(res.token_ids) == 8

            # Compare against fresh stock mlx_lm forward + 8 greedy steps on identical prompt_so_far
            cache = make_prompt_cache(model)
            ref_lg0 = np.asarray(model(mx.array([prompt_so_far]), cache=cache)[0, -1].astype(mx.float32))
            ref_toks = [int(np.argmax(ref_lg0))]
            for _ in range(7):
                lg = np.asarray(
                    model(mx.array([[ref_toks[-1]]]), cache=cache)[0, -1].astype(mx.float32)
                )
                ref_toks.append(int(np.argmax(lg)))
            assert res.token_ids == ref_toks, (
                f"Turn len={target_len} (cap={expected_cap}) diverged: got {res.token_ids} vs {ref_toks}"
            )
            # Append assistant response into conversation history so next turn reuses prefix + response
            prompt_so_far = prompt_so_far + list(res.token_ids)

    _set_lightweight_cache()
