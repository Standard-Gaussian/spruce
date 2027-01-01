"""Comprehensive tests for GGML K-quant dequantizers, GGUF tokenizer, and Live 27B Ternary Qwen3.5 E2E."""

from __future__ import annotations

import struct
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from sg_infer.engine.kernels.ternary_qgemv import (
    QK_K,
    TernaryLinear,
    convert_tq1_0_to_tq2_0,
    pack_tq1_0_trits,
)
from sg_infer.engine.models.loyal_ternary_qwen35 import (
    LoyalDecoderLayer,
    LoyalFullAttention,
    LoyalGatedDeltaNet,
    LoyalQwen35Config,
    LoyalTernaryMLP,
    LoyalTernaryQwen35Model,
    _sample_next_token,
    load_loyal_ternary_qwen35,
    repack_tq1_0_to_tq2_0_metal,
    untile_v_heads_indices,
)
from sg_infer.engine.quant.gguf_ternary_loader import (
    Q2_K_BLOCK_BYTES,
    Q3_K_BLOCK_BYTES,
    Q4_K_BLOCK_BYTES,
    Q6_K_BLOCK_BYTES,
    GGUFTernaryReader,
    dequantize_q2_k,
    dequantize_q2_k_metal,
    dequantize_q3_k,
    dequantize_q3_k_metal,
    dequantize_q4_k,
    dequantize_q6_k,
)

LOYAL_6GB_PATH = Path.home() / ".cache" / "sg-infer" / "models" / "LoyalAI--loyal-6gb" / "loyal-6gb.gguf"


# ---------------------------------------------------------------------------
# Scalar C-Reference Ports of `ggml-quants.c` for Bit-Exact Verification
# ---------------------------------------------------------------------------


def _ref_dequantize_q2_k_block(blk: bytes) -> np.ndarray:
    scales = blk[0:16]
    qs = blk[16:80]
    d = float(np.frombuffer(blk[80:82], dtype="<f2")[0])
    dmin = float(np.frombuffer(blk[82:84], dtype="<f2")[0])
    out: list[float] = []
    is_idx = 0
    q_off = 0
    for _n in range(0, 256, 128):
        shift = 0
        for _j in range(4):
            sc = scales[is_idx]
            is_idx += 1
            dl = d * (sc & 0xF)
            ml = dmin * (sc >> 4)
            for idx in range(16):
                out.append(dl * ((qs[q_off + idx] >> shift) & 3) - ml)
            sc = scales[is_idx]
            is_idx += 1
            dl = d * (sc & 0xF)
            ml = dmin * (sc >> 4)
            for idx in range(16):
                out.append(dl * ((qs[q_off + idx + 16] >> shift) & 3) - ml)
            shift += 2
        q_off += 32
    return np.array(out, dtype=np.float32)


def _ref_dequantize_q3_k_block(blk: bytes) -> np.ndarray:
    hm = blk[0:32]
    qs = blk[32:96]
    a0, a1, tmp = struct.unpack("<3I", blk[96:108])
    d_all = float(np.frombuffer(blk[108:110], dtype="<f2")[0])
    km1, km2 = 0x03030303, 0x0F0F0F0F
    out2 = ((a0 >> 4) & km2) | (((tmp >> 4) & km1) << 4)
    out3 = ((a1 >> 4) & km2) | (((tmp >> 6) & km1) << 4)
    out0 = (a0 & km2) | (((tmp >> 0) & km1) << 4)
    out1 = (a1 & km2) | (((tmp >> 2) & km1) << 4)
    sc_bytes = struct.pack("<4I", out0, out1, out2, out3)
    scales = [int.from_bytes([b], "little", signed=True) for b in sc_bytes]
    out: list[float] = []
    m = 1
    is_idx = 0
    q_off = 0
    for _n in range(0, 256, 128):
        shift = 0
        for _j in range(4):
            dl = d_all * (scales[is_idx] - 32)
            is_idx += 1
            for idx in range(16):
                qv = ((qs[q_off + idx] >> shift) & 3) - (0 if (hm[idx] & m) else 4)
                out.append(dl * qv)
            dl = d_all * (scales[is_idx] - 32)
            is_idx += 1
            for idx in range(16):
                qv = ((qs[q_off + idx + 16] >> shift) & 3) - (0 if (hm[idx + 16] & m) else 4)
                out.append(dl * qv)
            shift += 2
            m <<= 1
        q_off += 32
    return np.array(out, dtype=np.float32)


def _ref_dequantize_q4_k_block(blk: bytes) -> np.ndarray:
    d = float(np.frombuffer(blk[0:2], dtype="<f2")[0])
    dmin = float(np.frombuffer(blk[2:4], dtype="<f2")[0])
    scales = blk[4:16]
    qs = blk[16:144]

    def get_sm(j: int) -> tuple[int, int]:
        if j < 4:
            return scales[j] & 63, scales[j + 4] & 63
        sc = (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4)
        m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4)
        return sc, m

    out: list[float] = []
    q_off = 0
    is_idx = 0
    for _j in range(0, 256, 64):
        sc1, m1 = get_sm(is_idx)
        sc2, m2 = get_sm(is_idx + 1)
        d1, min1 = d * sc1, dmin * m1
        d2, min2 = d * sc2, dmin * m2
        for idx in range(32):
            out.append(d1 * (qs[q_off + idx] & 0xF) - min1)
        for idx in range(32):
            out.append(d2 * (qs[q_off + idx] >> 4) - min2)
        q_off += 32
        is_idx += 2
    return np.array(out, dtype=np.float32)


def _ref_dequantize_q6_k_block(blk: bytes) -> np.ndarray:
    ql = blk[0:128]
    qh = blk[128:192]
    sc = [int.from_bytes([b], "little", signed=True) for b in blk[192:208]]
    d = float(np.frombuffer(blk[208:210], dtype="<f2")[0])
    y = np.zeros(256, dtype=np.float32)
    y_off = 0
    ql_off = 0
    qh_off = 0
    sc_off = 0
    for _n in range(0, 256, 128):
        for idx in range(32):
            is_idx = idx // 16
            q1 = ((ql[ql_off + idx] & 0xF) | (((qh[qh_off + idx] >> 0) & 3) << 4)) - 32
            q2 = ((ql[ql_off + idx + 32] & 0xF) | (((qh[qh_off + idx] >> 2) & 3) << 4)) - 32
            q3 = ((ql[ql_off + idx] >> 4) | (((qh[qh_off + idx] >> 4) & 3) << 4)) - 32
            q4 = ((ql[ql_off + idx + 32] >> 4) | (((qh[qh_off + idx] >> 6) & 3) << 4)) - 32
            y[y_off + idx + 0] = d * sc[sc_off + is_idx + 0] * q1
            y[y_off + idx + 32] = d * sc[sc_off + is_idx + 2] * q2
            y[y_off + idx + 64] = d * sc[sc_off + is_idx + 4] * q3
            y[y_off + idx + 96] = d * sc[sc_off + is_idx + 6] * q4
        y_off += 128
        ql_off += 64
        qh_off += 32
        sc_off += 8
    return y


# ---------------------------------------------------------------------------
# 1. Exact GGML K-Quant Dequantization Tests (Q2_K, Q3_K, Q4_K, Q6_K)
# ---------------------------------------------------------------------------


def test_kquant_dequantizers_bit_exact_against_ggml_c_ref() -> None:
    """Verify Q2_K, Q3_K, Q4_K, Q6_K NumPy & Metal GPU dequantizers bit-for-bit vs ggml-quants.c."""
    rng = np.random.default_rng(12345)
    n_blocks = 8

    # Q2_K (84 B)
    raw_q2 = rng.integers(0, 256, size=(n_blocks, Q2_K_BLOCK_BYTES), dtype=np.uint8)
    d_q2 = rng.uniform(0.001, 0.05, size=(n_blocks, 2)).astype("<f2")
    raw_q2[:, 80:84] = d_q2.view(np.uint8)
    ref_q2 = np.stack([_ref_dequantize_q2_k_block(raw_q2[i].tobytes()) for i in range(n_blocks)])
    got_q2_np = dequantize_q2_k(raw_q2.reshape(2, 4, Q2_K_BLOCK_BYTES)).reshape(n_blocks, QK_K)
    got_q2_gpu = dequantize_q2_k_metal(
        mx.array(raw_q2.reshape(2, 4, Q2_K_BLOCK_BYTES), dtype=mx.uint8), dtype=mx.float32
    ).reshape(n_blocks, QK_K)
    mx.eval(got_q2_gpu)
    np.testing.assert_allclose(got_q2_np, ref_q2, atol=1e-7, rtol=0.0)
    np.testing.assert_allclose(np.asarray(got_q2_gpu), ref_q2, atol=1e-7, rtol=0.0)

    # Q3_K (110 B)
    raw_q3 = rng.integers(0, 256, size=(n_blocks, Q3_K_BLOCK_BYTES), dtype=np.uint8)
    d_q3 = rng.uniform(0.001, 0.05, size=(n_blocks, 1)).astype("<f2")
    raw_q3[:, 108:110] = d_q3.view(np.uint8)
    ref_q3 = np.stack([_ref_dequantize_q3_k_block(raw_q3[i].tobytes()) for i in range(n_blocks)])
    got_q3_np = dequantize_q3_k(raw_q3.reshape(2, 4, Q3_K_BLOCK_BYTES)).reshape(n_blocks, QK_K)
    got_q3_gpu = dequantize_q3_k_metal(
        mx.array(raw_q3.reshape(2, 4, Q3_K_BLOCK_BYTES), dtype=mx.uint8), dtype=mx.float32
    ).reshape(n_blocks, QK_K)
    mx.eval(got_q3_gpu)
    np.testing.assert_allclose(got_q3_np, ref_q3, atol=1e-7, rtol=0.0)
    np.testing.assert_allclose(np.asarray(got_q3_gpu), ref_q3, atol=1e-7, rtol=0.0)

    # Q4_K (144 B)
    raw_q4 = rng.integers(0, 256, size=(n_blocks, Q4_K_BLOCK_BYTES), dtype=np.uint8)
    d_q4 = rng.uniform(0.001, 0.05, size=(n_blocks, 2)).astype("<f2")
    raw_q4[:, 0:4] = d_q4.view(np.uint8)
    ref_q4 = np.stack([_ref_dequantize_q4_k_block(raw_q4[i].tobytes()) for i in range(n_blocks)])
    got_q4 = dequantize_q4_k(raw_q4.reshape(2, 4, Q4_K_BLOCK_BYTES)).reshape(n_blocks, QK_K)
    np.testing.assert_allclose(got_q4, ref_q4, atol=1e-7, rtol=0.0)

    # Q6_K (210 B)
    raw_q6 = rng.integers(0, 256, size=(n_blocks, Q6_K_BLOCK_BYTES), dtype=np.uint8)
    d_q6 = rng.uniform(0.001, 0.05, size=(n_blocks, 1)).astype("<f2")
    raw_q6[:, 208:210] = d_q6.view(np.uint8)
    ref_q6 = np.stack([_ref_dequantize_q6_k_block(raw_q6[i].tobytes()) for i in range(n_blocks)])
    got_q6 = dequantize_q6_k(raw_q6.reshape(2, 4, Q6_K_BLOCK_BYTES)).reshape(n_blocks, QK_K)
    np.testing.assert_allclose(got_q6, ref_q6, atol=1e-7, rtol=0.0)


def test_repack_tq1_0_to_tq2_0_metal_bit_exact() -> None:
    """Verify fast GPU TQ1_0 -> TQ2_0 repacker matches CPU reference byte-for-byte."""
    rng = np.random.default_rng(999)
    trits = rng.integers(-1, 2, size=(32, 1024), dtype=np.int8)
    scales = rng.uniform(0.005, 0.2, size=(32, 4)).astype(np.float16)
    tq1 = pack_tq1_0_trits(trits, scales)
    tq2_ref = convert_tq1_0_to_tq2_0(tq1)
    tq2_gpu = repack_tq1_0_to_tq2_0_metal(tq1)
    mx.eval(tq2_ref, tq2_gpu)
    np.testing.assert_array_equal(np.asarray(tq2_gpu), np.asarray(tq2_ref))


def test_untile_v_heads_indices_exact_inverse() -> None:
    """Verify `untile_v_heads_indices` inverts GGML's grouped->tiled V-head reorder."""
    nk, nv, hd = 16, 48, 128
    rep = nv // nk
    grouped = np.arange(nv * hd, dtype=np.int64)
    # Forward GGML reorder: grouped [nk, rep, hd] -> tiled [rep, nk, hd]
    tiled = grouped.reshape(nk, rep, hd).transpose(1, 0, 2).reshape(-1)
    perm = untile_v_heads_indices(nk, nv, hd)
    restored = tiled[perm]
    np.testing.assert_array_equal(restored, grouped)


# ---------------------------------------------------------------------------
# 2. Synthetic Mini Hybrid Qwen3.5 E2E + Cache Rollback Bit-Exact Parity Test
# ---------------------------------------------------------------------------


def _make_mini_ternary_linear(
    rng: np.random.Generator, n_out: int, k_in: int, mode: str
) -> TernaryLinear:
    trits = rng.integers(-1, 2, size=(n_out, k_in), dtype=np.int8)
    scales = rng.uniform(0.01, 0.03, size=(n_out, k_in // QK_K)).astype(np.float16)
    blk = pack_tq1_0_trits(trits, scales)
    if mode == "tq2_0":
        blk = repack_tq1_0_to_tq2_0_metal(blk)
    mx.eval(blk)
    return TernaryLinear(blk, fmt=mode, use_hadamard=False)  # type: ignore[arg-type]


def _build_mini_qwen35(seed: int = 123, mode: str = "tq1_0") -> LoyalTernaryQwen35Model:
    rng = np.random.default_rng(seed)
    cfg = LoyalQwen35Config(
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=4,
        declared_block_count=4,
        nextn_predict_layers=0,
        has_mtp_weights=False,
        vocab_size=128,
        rms_norm_eps=1e-6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        rope_dims=16,
        rope_theta=10_000_000.0,
        full_attention_interval=4,
        recurrent_layers=[True, True, True, False],
        ssm_conv_kernel=4,
        ssm_num_k_heads=2,
        ssm_num_v_heads=4,
        ssm_head_k_dim=64,
        ssm_head_v_dim=64,
        ssm_inner_size=256,
        hadamard_present=True,
        hadamard_block_size=256,
        hadamard_sign_mode="explicit-post",
        gdn_v_grouped=True,
    )
    dt = mx.float32
    signs_256 = mx.array(rng.choice([-1.0, 1.0], size=(256,)).astype(np.float32))
    signs_512 = mx.array(rng.choice([-1.0, 1.0], size=(512,)).astype(np.float32))

    emb = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
    emb.weight = mx.array(rng.standard_normal((cfg.vocab_size, cfg.hidden_size)).astype(np.float32) * 0.05)
    lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
    lm_head.weight = mx.array(rng.standard_normal((cfg.vocab_size, cfg.hidden_size)).astype(np.float32) * 0.05)

    layers: list[LoyalDecoderLayer] = []
    for i in range(cfg.num_hidden_layers):
        is_lin = cfg.recurrent_layers[i]
        attn_norm_w = mx.ones((cfg.hidden_size,), dtype=dt)
        post_norm_w = mx.ones((cfg.hidden_size,), dtype=dt)
        linear_attn = None
        self_attn = None
        if is_lin:
            conv_dim = 2 * (cfg.ssm_num_k_heads * cfg.ssm_head_k_dim) + cfg.ssm_inner_size
            linear_attn = LoyalGatedDeltaNet(
                config=cfg,
                in_proj_qkv=_make_mini_ternary_linear(rng, conv_dim, cfg.hidden_size, mode),
                in_proj_z=_make_mini_ternary_linear(rng, cfg.ssm_inner_size, cfg.hidden_size, mode),
                out_proj=_make_mini_ternary_linear(rng, cfg.hidden_size, cfg.ssm_inner_size, mode),
                ssm_ab_w=mx.array(rng.standard_normal((2 * cfg.ssm_num_v_heads, cfg.hidden_size)).astype(np.float32) * 0.05),
                ssm_a=mx.full((cfg.ssm_num_v_heads,), -0.05, dtype=mx.float32),
                dt_bias=mx.zeros((cfg.ssm_num_v_heads,), dtype=mx.float32),
                conv1d_weight=mx.array(rng.standard_normal((conv_dim, 4, 1)).astype(np.float32) * 0.1),
                ssm_norm_w=mx.ones((cfg.ssm_head_v_dim,), dtype=dt),
                signs_6144=signs_256,
            )
        else:
            self_attn = LoyalFullAttention(
                config=cfg,
                q_proj=_make_mini_ternary_linear(rng, cfg.num_attention_heads * cfg.head_dim * 2, cfg.hidden_size, mode),
                k_proj=_make_mini_ternary_linear(rng, cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size, mode),
                v_proj=_make_mini_ternary_linear(rng, cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size, mode),
                o_proj=_make_mini_ternary_linear(rng, cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim, mode),
                q_norm_w=mx.ones((cfg.head_dim,), dtype=dt),
                k_norm_w=mx.ones((cfg.head_dim,), dtype=dt),
                signs_6144=signs_256,
            )
        mlp = LoyalTernaryMLP(
            gate_proj=_make_mini_ternary_linear(rng, cfg.intermediate_size, cfg.hidden_size, mode),
            up_proj=_make_mini_ternary_linear(rng, cfg.intermediate_size, cfg.hidden_size, mode),
            down_proj=_make_mini_ternary_linear(rng, cfg.hidden_size, cfg.intermediate_size, mode),
            signs_5120=signs_256,
            signs_17408=signs_512,
            hadamard_block_size=256,
            hadamard_sign_mode="explicit-post",
        )
        layers.append(
            LoyalDecoderLayer(
                layer_idx=i,
                is_linear=is_lin,
                attn_norm_w=attn_norm_w,
                post_attention_norm_w=post_norm_w,
                linear_attn=linear_attn,
                self_attn=self_attn,
                mlp=mlp,
                signs_5120=signs_256,
                eps=cfg.rms_norm_eps,
                hadamard_block_size=256,
                hadamard_sign_mode="explicit-post",
            )
        )

    return LoyalTernaryQwen35Model(
        config=cfg,
        embed_tokens=emb,
        layers=layers,
        output_norm_w=mx.ones((cfg.hidden_size,), dtype=dt),
        lm_head=lm_head,
        mode=mode,  # type: ignore[arg-type]
        compute_dtype=dt,
    )


def test_mini_hybrid_qwen35_tq1_tq2_parity_and_speculative_rollback() -> None:
    """Verify TQ1_0 == TQ2_0, sequential == batch forward, and exact GDN+KV rollback!"""
    m1 = _build_mini_qwen35(seed=42, mode="tq1_0")
    m2 = _build_mini_qwen35(seed=42, mode="tq2_0")

    prompt = mx.array([[3, 17, 5, 42, 11]], dtype=mx.int32)
    extra = mx.array([[9, 21, 7, 33, 6, 14]], dtype=mx.int32)
    full = mx.concatenate([prompt, extra], axis=1)

    # 1. TQ1_0 vs TQ2_0 exact logits parity on batch forward
    lg1 = m1(full, return_all_logits=True)
    lg2 = m2(full, return_all_logits=True)
    mx.eval(lg1, lg2)
    np.testing.assert_allclose(np.asarray(lg1), np.asarray(lg2), atol=5e-4, rtol=1e-3)

    # 2. Prefill + step-by-step M=1 vs full batch
    c_seq = m1.make_cache()
    _ = m1(prompt, cache=c_seq)
    step_logits = []
    for t in range(extra.shape[1]):
        step_logits.append(m1(extra[:, t : t + 1], cache=c_seq))
    lg_seq = mx.concatenate(step_logits, axis=1)
    mx.eval(lg_seq)
    np.testing.assert_allclose(
        np.asarray(lg_seq), np.asarray(lg1[:, prompt.shape[1] :, :]), atol=2e-3, rtol=2e-3
    )

    # 3. Hybrid speculative verify + partial rollback (keep_steps=3 out of 6) matches clean 3-step run!
    c_spec = m1.make_cache()
    _ = m1(prompt, cache=c_spec)
    _ = m1(extra, cache=c_spec, return_all_logits=True, capture_replay=True)
    c_spec.rollback_speculative(keep_steps=3, total_steps=6)

    c_clean = m1.make_cache()
    _ = m1(prompt, cache=c_clean)
    _ = m1(extra[:, :3], cache=c_clean)

    # Feed a brand new continuation token after rollback and verify exact parity!
    tail = mx.array([[88, 19]], dtype=mx.int32)
    out_spec = m1(tail, cache=c_spec, return_all_logits=True)
    out_clean = m1(tail, cache=c_clean, return_all_logits=True)
    mx.eval(out_spec, out_clean)
    assert c_spec.offset == c_clean.offset
    np.testing.assert_allclose(np.asarray(out_spec), np.asarray(out_clean), atol=5e-4, rtol=1e-3)


def test_presence_penalty_sampling() -> None:
    """Verify exact OpenAI/llama.cpp `presence_penalty` reduces seen token logits."""
    logits = mx.array([1.0, 2.0, 1.8, 0.5], dtype=mx.float32)
    assert _sample_next_token(logits, temp=0.0, presence_penalty=0.0, seen_tokens={1}) == 1
    assert _sample_next_token(logits, temp=0.0, presence_penalty=1.5, seen_tokens={1}) == 2


# ---------------------------------------------------------------------------
# 3. Live Real `loyal-6gb.gguf` (27B, 64-Layer) End-to-End Tests
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def loyal_27b_bundle():
    if not LOYAL_6GB_PATH.is_file():
        pytest.skip("loyal-6gb.gguf not staged locally")
    import gc

    gc.collect()
    mx.clear_cache()
    model, tok, load_stats = load_loyal_ternary_qwen35(
        LOYAL_6GB_PATH, mode="tq1_0", dtype=mx.float16
    )
    yield model, tok, load_stats
    del model
    gc.collect()
    mx.clear_cache()


@pytest.mark.skipif(not LOYAL_6GB_PATH.is_file(), reason="loyal-6gb.gguf not staged locally")
def test_real_loyal_6gb_kquant_and_tokenizer_metadata() -> None:
    """Verify real Q2_K/Q3_K dequantization bit-exactness, config, and GGUFTokenizer on loyal-6gb."""
    with GGUFTernaryReader(LOYAL_6GB_PATH) as r:
        cfg = LoyalQwen35Config.from_reader(r)
        assert cfg.num_hidden_layers == 64
        assert sum(cfg.recurrent_layers) == 48
        assert cfg.declared_block_count == 65
        assert cfg.nextn_predict_layers == 1
        assert cfg.has_mtp_weights is False
        assert cfg.gdn_v_grouped is True
        assert cfg.hadamard_block_size == 1024

        # Bit-exact check on real Q2_K token_embd & Q3_K output blocks
        raw_q2 = r.raw_tensor_bytes("token_embd.weight")[: Q2_K_BLOCK_BYTES * 4].reshape(1, 4, Q2_K_BLOCK_BYTES)
        ref_q2 = np.concatenate([_ref_dequantize_q2_k_block(raw_q2[0, i].tobytes()) for i in range(4)])
        got_q2 = dequantize_q2_k_metal(mx.array(raw_q2, dtype=mx.uint8), dtype=mx.float32)[0]
        mx.eval(got_q2)
        np.testing.assert_allclose(np.asarray(got_q2), ref_q2, atol=1e-7, rtol=0.0)

        raw_q3 = r.raw_tensor_bytes("output.weight")[: Q3_K_BLOCK_BYTES * 4].reshape(1, 4, Q3_K_BLOCK_BYTES)
        ref_q3 = np.concatenate([_ref_dequantize_q3_k_block(raw_q3[0, i].tobytes()) for i in range(4)])
        got_q3 = dequantize_q3_k_metal(mx.array(raw_q3, dtype=mx.uint8), dtype=mx.float32)[0]
        mx.eval(got_q3)
        np.testing.assert_allclose(np.asarray(got_q3), ref_q3, atol=1e-7, rtol=0.0)

        # GGUFTokenizer exact roundtrip with special tokens & tool template
        tok = r.load_tokenizer()
        assert tok.vocab_size == 248320
        assert tok.eos_token_id == 248046
        assert tok.im_start_id == 248045
        rendered = tok.apply_chat_template(
            [{"role": "user", "content": "What is 2 + 2?"}],
            enable_thinking=False,
        )
        assert isinstance(rendered, str)
        ids = tok.encode(rendered)
        assert ids[0] == 248045
        assert tok.decode(ids) == rendered


@pytest.mark.skipif(not LOYAL_6GB_PATH.is_file(), reason="loyal-6gb.gguf not staged locally")
def test_live_27b_coherent_factual_tool_and_bit_exact_suffix_spec(loyal_27b_bundle) -> None:
    """Live 64-layer 27B E2E test: coherent English + tool call + 100% bit-exact suffix-spec parity!"""
    model, tok, load_stats = loyal_27b_bundle
    assert load_stats["active_metal_gib"] < 7.5
    assert load_stats["num_layers"] == 64

    # 1. Coherent factual answer
    res_fact = model.generate_text(
        tok,
        [{"role": "user", "content": "What is the capital of France? Answer in one short sentence."}],
        max_tokens=32,
        temp=0.0,
        presence_penalty=1.5,
        enable_thinking=False,
    )
    assert "Paris" in res_fact.text

    # 2. Structured tool call
    res_tool = model.generate_text(
        tok,
        [{"role": "user", "content": "What is the weather in Lisbon right now?"}],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Current temperature in a city",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ],
        max_tokens=128,
        temp=0.0,
        presence_penalty=1.5,
        enable_thinking=True,
        reasoning_effort="low",
    )
    assert "get_weather" in res_tool.text
    assert "Lisbon" in res_tool.text

    # 3. 100% Bit-Exact Suffix-Speculative (M=2..16 Metal 4 NAX) vs AR (M=1) parity!
    edit_msg = [
        {
            "role": "user",
            "content": (
                'Update `"timeout_ms": 5000` to `"timeout_ms": 15000` in this JSON and return ONLY the JSON:\n'
                '```json\n{"service": "inference-gateway", "region": "us-west-2", "timeout_ms": 5000, "retries": 3}\n```'
            ),
        }
    ]
    res_ar = model.generate_text(
        tok,
        edit_msg,
        max_tokens=48,
        temp=0.0,
        presence_penalty=0.0,
        enable_thinking=False,
        speculative=False,
    )
    res_spec = model.generate_text(
        tok,
        edit_msg,
        max_tokens=48,
        temp=0.0,
        presence_penalty=0.0,
        enable_thinking=False,
        speculative=True,
        max_draft=15,
    )
    assert res_ar.token_ids == res_spec.token_ids
    assert res_spec.accepted_draft_tokens > 0
    assert "15000" in res_spec.text
