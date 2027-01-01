"""Tests for Round 22 native per-layer heterogeneous rotating Q8 KV (`SG_KV_Q8`)
and zero-copy shared-prefix `B = 1..8` batched decode in `libsg_metal.dylib`.
"""

from __future__ import annotations

import ctypes
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from sg_infer.engine.native_metal import (
    SG_ACT_GEGLU,
    SG_HEAD_Q4_ARGMAX,
    SG_HEAD_SCREEN_Q8,
    SG_KV_FP16,
    SG_KV_Q8,
    SG_QUANT_Q4_AFFINE,
    NativeMetalQwen3Engine,
    _SGGemma4LayerNorms,
    _SGLayerAttnConfig,
    _SGLayerWeights,
    _SGModelConfig,
    _SGModelExtras,
    _SGScreenedQ8HeadDesc,
    load_sg_metal_lib,
    quantize_q4_affine_mlx,
)
from sg_infer.engine.screened_lm_head import (
    Q8HeadWeights,
    ScreenedHeadConfig,
    build_screened_head_sidecar,
    prepare_native_bp4_arrays,
)


def _kl_from_logits(ref_logits: np.ndarray, cand_logits: np.ndarray) -> float:
    a = ref_logits.astype(np.float64)
    b = cand_logits.astype(np.float64)
    a -= np.max(a)
    b -= np.max(b)
    pa = np.exp(a)
    pa /= np.sum(pa)
    pb = np.exp(b)
    pb /= np.sum(pb)
    return float(np.sum(pa * np.log(np.clip(pa, 1e-12, 1.0) / np.clip(pb, 1e-12, 1.0))))


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64)
    bf = b.astype(np.float64)
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    return float(np.dot(af, bf) / denom) if denom > 0 else 1.0


def _make_mini_qwen3(
    *,
    seed: int = 7,
    hidden: int = 256,
    layers: int = 2,
    heads: int = 4,
    kv_heads: int = 2,
    head_dim: int = 128,
    inter: int = 512,
    vocab: int = 512,
):
    mx.random.seed(seed)

    class _MiniAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(hidden, heads * head_dim, bias=False)
            self.k_proj = nn.Linear(hidden, kv_heads * head_dim, bias=False)
            self.v_proj = nn.Linear(hidden, kv_heads * head_dim, bias=False)
            self.o_proj = nn.Linear(heads * head_dim, hidden, bias=False)
            self.q_norm = nn.RMSNorm(head_dim, eps=1e-6)
            self.k_norm = nn.RMSNorm(head_dim, eps=1e-6)

    class _MiniMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(hidden, inter, bias=False)
            self.up_proj = nn.Linear(hidden, inter, bias=False)
            self.down_proj = nn.Linear(inter, hidden, bias=False)

    class _MiniLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = nn.RMSNorm(hidden, eps=1e-6)
            self.post_attention_layernorm = nn.RMSNorm(hidden, eps=1e-6)
            self.self_attn = _MiniAttn()
            self.mlp = _MiniMLP()

    class _MiniInner(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab, hidden)
            self.layers = [_MiniLayer() for _ in range(layers)]
            self.norm = nn.RMSNorm(hidden, eps=1e-6)

    class _MiniQwen3(nn.Module):
        def __init__(self):
            super().__init__()
            self.model_type = "qwen3"
            self.args = SimpleNamespace(
                model_type="qwen3",
                hidden_size=hidden,
                num_hidden_layers=layers,
                num_attention_heads=heads,
                num_key_value_heads=kv_heads,
                head_dim=head_dim,
                intermediate_size=inter,
                vocab_size=vocab,
                rms_norm_eps=1e-6,
                rope_theta=1_000_000.0,
                tie_word_embeddings=True,
                attention_bias=False,
            )
            self.model = _MiniInner()

    m = _MiniQwen3()
    nn.quantize(m, group_size=64, bits=4)
    mx.eval(m.parameters())
    return m


def _build_hetero_gemma4_like_engine(
    *,
    kv_mode: int,
    head_mode: int = SG_HEAD_Q4_ARGMAX,
    seed: int = 19,
    max_seq_len: int = 512,
    sliding_window: int = 128,
) -> NativeMetalQwen3Engine:
    """Build a synthetic 3-layer heterogeneous Gemma-4-like model:
    - Layers 0, 1: sliding (W=128 -> ring_cap=256), Hkv=4, D=256, standard QKV
    - Layer 2: global (W=0), Hkv=2, D=512, k_eq_v=1, has_v_norm=1, proportional RoPE (0.25)
    - GeGLU MLP, embed_scale=sqrt(H), final_logit_softcap=30.0
    - Supports both SG_HEAD_Q4_ARGMAX and SG_HEAD_SCREEN_Q8!
    """
    lib = load_sg_metal_lib()
    rng = np.random.default_rng(seed)

    H = 256
    L = 3
    Hq = 8
    inter_size = 512
    V = 512

    win_arr = np.ascontiguousarray([sliding_window, sliding_window, 0], dtype=np.int32)
    cfg = _SGModelConfig(
        hidden_size=H,
        num_layers=L,
        num_heads=Hq,
        num_kv_heads=4,
        head_dim=256,
        intermediate_size=inter_size,
        vocab_size=V,
        max_seq_len=max_seq_len,
        max_batch_tokens=256,
        rms_norm_eps=1e-6,
        rope_theta=10_000.0,
        quant_mode=SG_QUANT_Q4_AFFINE,
        head_mode=head_mode,
        tie_word_embeddings=1,
        use_q4_embed=1,
        activation_type=SG_ACT_GEGLU,
        sliding_window=0,
        kv_mode=kv_mode,
        layer_window_sizes=win_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        kivi_n_sinks=4,
        kivi_residual_window=64,
    )
    eng = NativeMetalQwen3Engine(config=cfg, eos_token_id=V - 1)
    handle = eng._handle
    assert handle
    err = ctypes.create_string_buffer(1024)

    extras = _SGModelExtras(
        embed_scale=float(np.sqrt(H)),
        final_logit_softcap=30.0,
        default_has_qk_norm=1,
        default_rotary_dim=0,
        default_attn_scale=1.0,
        default_has_q_gate=0,
    )
    assert lib.sg_engine_set_model_extras(handle, ctypes.byref(extras), err, len(err)) == 0

    layer_geoms = [
        (256, 4, 10_000.0, 256, 0, 1, 0),
        (256, 4, 10_000.0, 256, 0, 1, 0),
        (512, 2, 1_000_000.0, 128, 1, 1, 1),
    ]
    for li, (d_l, hkv_l, theta_l, rot_l, prop_l, vnorm_l, keqv_l) in enumerate(layer_geoms):
        ac = _SGLayerAttnConfig(
            head_dim=d_l,
            num_kv_heads=hkv_l,
            rope_theta=theta_l,
            rotary_dim=rot_l,
            rope_proportional=prop_l,
            rope_factor=1.0,
            attn_scale=1.0,
            has_qk_norm=1,
            has_v_norm=vnorm_l,
            k_eq_v=keqv_l,
            has_q_gate=0,
            custom_inv_freq=None,
        )
        assert lib.sg_layer_set_attn_config(handle, li, ctypes.byref(ac), err, len(err)) == 0

    dense_flags = np.ascontiguousarray([1, 1, 1], dtype=np.uint8)
    assert (
        lib.sg_engine_begin_load(
            handle,
            dense_flags.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            err,
            len(err),
        )
        == 0
    )

    def _rand_q4(n_out: int, k_in: int) -> tuple[np.ndarray, np.ndarray]:
        w = mx.array((rng.standard_normal((n_out, k_in)) * 0.04).astype(np.float16))
        return quantize_q4_affine_mlx(w)

    def _rand_norm(n: int) -> np.ndarray:
        return np.ascontiguousarray(
            (1.0 + 0.05 * rng.standard_normal(n)).astype(np.float16)
        )

    for li, (d_l, hkv_l, _, _, _, _, keqv_l) in enumerate(layer_geoms):
        qkv_n = (Hq + (hkv_l if keqv_l else 2 * hkv_l)) * d_l
        qkv_q4, qkv_sb = _rand_q4(qkv_n, H)
        o_q4, o_sb = _rand_q4(H, Hq * d_l)
        g_q4, g_sb = _rand_q4(inter_size, H)
        u_q4, u_sb = _rand_q4(inter_size, H)
        gu_q4 = np.ascontiguousarray(np.stack([g_q4, u_q4], axis=1).reshape(-1, g_q4.shape[1]))
        gu_sb = np.ascontiguousarray(np.stack([g_sb, u_sb], axis=1).reshape(-1, g_sb.shape[1]))
        dn_q4, dn_sb = _rand_q4(H, inter_size)

        in_n = _rand_norm(H)
        post_n = _rand_norm(H)
        # Gemma-4 keeps attn_scale=1.0 and absorbs 1/sqrt(D) into learned q_norm/k_norm weights
        qk_scale = float(d_l ** -0.25)
        q_n = np.ascontiguousarray((qk_scale * (1.0 + 0.05 * rng.standard_normal(d_l))).astype(np.float16))
        k_n = np.ascontiguousarray((qk_scale * (1.0 + 0.05 * rng.standard_normal(d_l))).astype(np.float16))
        post_attn_n = _rand_norm(H)
        post_ff_n = _rand_norm(H)

        gn = _SGGemma4LayerNorms(
            post_attn_norm_f16=post_attn_n.ctypes.data,
            pre_ff_norm_2_f16=None,
            post_ff_norm_1_f16=None,
            post_ff_norm_2_f16=None,
            post_ff_norm_f16=post_ff_n.ctypes.data,
            router_on_unnormed_h=0,
        )
        assert lib.sg_layer_set_gemma4_norms(handle, li, ctypes.byref(gn), err, len(err)) == 0

        lw = _SGLayerWeights(
            input_norm_f16=in_n.ctypes.data,
            post_norm_f16=post_n.ctypes.data,
            q_norm_f16=q_n.ctypes.data,
            k_norm_f16=k_n.ctypes.data,
            qkv_q4=qkv_q4.ctypes.data,
            qkv_sb=qkv_sb.ctypes.data,
            o_q4=o_q4.ctypes.data,
            o_sb=o_sb.ctypes.data,
            gate_up_q4=gu_q4.ctypes.data,
            gate_up_sb=gu_sb.ctypes.data,
            down_q4=dn_q4.ctypes.data,
            down_sb=dn_sb.ctypes.data,
        )
        assert lib.sg_engine_load_layer(handle, li, ctypes.byref(lw), err, len(err)) == 0

    final_n = _rand_norm(H)
    head_w_f32 = (rng.standard_normal((V, H)) * 0.05).astype(np.float32)
    head_w_f16 = mx.array(head_w_f32.astype(np.float16))
    if head_mode == SG_HEAD_SCREEN_Q8:
        q8_head = Q8HeadWeights.from_dense_weights(head_w_f32, group_size=64, sb_dtype="float16")
        sidecar = build_screened_head_sidecar(
            q8_head,
            ScreenedHeadConfig(screen_bits=4, num_blocks=4, act_pca_rank=0, softcap=30.0),
            calib_x=None,
        )
        bp4 = prepare_native_bp4_arrays(q8_head, sidecar)
        desc = _SGScreenedQ8HeadDesc(
            head_qhi_u32=bp4["head_qhi_u32"].ctypes.data,
            head_q8_sb_f16=bp4["head_q8_sb_f16"].ctypes.data,
            head_qlo_u8=bp4["head_qlo_u8"].ctypes.data,
            final_norm_f16=final_n.ctypes.data,
            num_blocks=sidecar.num_channel_blocks,
            num_err_cols=sidecar.num_channel_blocks,
            block_ids_u32=bp4["block_ids_u32"].ctypes.data,
            err_bounds_f16=bp4["err_bounds_f16"].ctypes.data,
            act_pca_rank=0,
            act_pca_q_f32=None,
            act_pca_wq_f16=None,
            certify_margin=0.0,
            final_logit_softcap=30.0,
        )
        assert lib.sg_engine_load_screened_q8_head(handle, ctypes.byref(desc), err, len(err)) == 0
    else:
        head_q4, head_sb = quantize_q4_affine_mlx(head_w_f16)
        assert (
            lib.sg_engine_load_head(
                handle,
                None,
                head_q4.ctypes.data,
                head_sb.ctypes.data,
                None,
                final_n.ctypes.data,
                err,
                len(err),
            )
            == 0
        )

    assert lib.sg_engine_end_load(handle, err, len(err)) == 0
    return eng


def test_sg_kv_q8_vs_fp16_qwen3_parity_snapshot_and_compact() -> None:
    model = _make_mini_qwen3(seed=11)
    eng_fp16 = NativeMetalQwen3Engine.from_mlx_model(
        model, max_seq_len=512, kv_mode="fp16"
    )
    eng_q8 = NativeMetalQwen3Engine.from_mlx_model(
        model, max_seq_len=512, kv_mode="q8"
    )
    try:
        assert eng_q8.kv_mode == "q8"
        st_fp16 = eng_fp16.stats()
        st_q8 = eng_q8.stats()
        # Q8 KV is 1.0625 B/elem vs FP16 2.0 B/elem -> ~46.9% smaller!
        ratio = st_q8.kv_cache_bytes / st_fp16.kv_cache_bytes
        assert 0.50 <= ratio <= 0.58, f"Unexpected Q8/FP16 KV ratio: {ratio:.4f}"

        prompt = [1, 17, 42, 99, 203, 5, 88, 12, 300, 77, 19, 405, 63, 14, 222, 8] * 3
        tok_f, log_f = eng_fp16.prefill(prompt, return_logits=True)
        tok_q, log_q = eng_q8.prefill(prompt, return_logits=True)
        assert log_f is not None and log_q is not None
        assert _cosine_sim(log_f, log_q) > 0.999
        assert _kl_from_logits(log_f, log_q) < 0.005
        assert tok_f == tok_q

        # Verify decode parity over 16 steps
        cur = tok_f
        matches = 0
        for _ in range(16):
            nf, lf = eng_fp16.decode_step(cur, return_logits=True)
            nq, lq = eng_q8.decode_step(cur, return_logits=True)
            assert lf is not None and lq is not None
            assert _cosine_sim(lf, lq) > 0.999
            assert _kl_from_logits(lf, lq) < 0.005
            if nf == nq:
                matches += 1
            cur = nf
        assert matches >= 15

        # Verify verify_block(M=8) parity on SG_KV_Q8
        draft = [10, 20, 30, 40, 50, 60, 70, 80]
        base_len = eng_q8.kv_len
        vf, vlf, _ = eng_fp16.verify_block(draft, return_logits=True)
        vq, vlq, _ = eng_q8.verify_block(draft, return_logits=True)
        assert vlf is not None and vlq is not None
        assert vf == vq
        for r in range(len(draft)):
            assert _cosine_sim(vlf[r], vlq[r]) > 0.999

        # Verify compact_kv on SG_KV_Q8 (keep non-contiguous indices [0, 2, 5])
        eng_q8.compact_kv(base_len, [0, 2, 5])
        assert eng_q8.kv_len == base_len + 3

        # Verify snapshot_kv + restore_kv round-trip is bit-exact on SG_KV_Q8
        snap = eng_q8.snapshot_kv()
        ref_tok, ref_log = eng_q8.decode_step(123, return_logits=True)
        eng_q8.reset_kv()
        assert eng_q8.kv_len == 0
        eng_q8.restore_kv(snap)
        assert eng_q8.kv_len == base_len + 3
        got_tok, got_log = eng_q8.decode_step(123, return_logits=True)
        assert ref_tok == got_tok
        assert ref_log is not None and got_log is not None
        assert float(np.max(np.abs(ref_log - got_log))) == 0.0
    finally:
        eng_fp16.close()
        eng_q8.close()


def test_sg_kv_q8_heterogeneous_gemma4_rotating_ring_wrap() -> None:
    eng_fp16 = _build_hetero_gemma4_like_engine(
        kv_mode=SG_KV_FP16, max_seq_len=512, sliding_window=128
    )
    eng_q8 = _build_hetero_gemma4_like_engine(
        kv_mode=SG_KV_Q8, max_seq_len=512, sliding_window=128
    )
    try:
        assert eng_q8.kv_mode == "q8"
        ratio = eng_q8.stats().kv_cache_bytes / eng_fp16.stats().kv_cache_bytes
        assert 0.50 <= ratio <= 0.58, f"Heterogeneous Q8 KV ratio unexpected: {ratio:.4f}"

        # Prefill 300 tokens (> ring_cap=256 so layers 0 & 1 actually wrap circular ring!)
        rng = np.random.default_rng(123)
        prompt = [int(x) for x in rng.integers(1, 500, size=300).tolist()]
        tf, lf = eng_fp16.prefill(prompt, return_logits=True)
        tq, lq = eng_q8.prefill(prompt, return_logits=True)
        assert lf is not None and lq is not None
        assert np.all(np.isfinite(lq))
        assert _cosine_sim(lf, lq) > 0.999
        assert _kl_from_logits(lf, lq) < 0.005
        assert tf == tq

        # Decode 20 tokens across the wrapped ring boundary
        cur = tf
        for _ in range(20):
            nf, lf = eng_fp16.decode_step(cur, return_logits=True)
            nq, lq = eng_q8.decode_step(cur, return_logits=True)
            assert lf is not None and lq is not None
            assert np.all(np.isfinite(lq))
            assert _cosine_sim(lf, lq) > 0.999
            assert _kl_from_logits(lf, lq) < 0.005
            assert nf == nq
            cur = nf
    finally:
        eng_fp16.close()
        eng_q8.close()


@pytest.mark.parametrize("kv_mode_str", ["fp16", "q8"])
def test_zero_copy_shared_prefix_batch4_exact_parity(kv_mode_str: str) -> None:
    model = _make_mini_qwen3(seed=29)
    eng = NativeMetalQwen3Engine.from_mlx_model(
        model, max_seq_len=512, kv_mode=kv_mode_str
    )
    ref = NativeMetalQwen3Engine.from_mlx_model(
        model, max_seq_len=512, kv_mode=kv_mode_str
    )
    try:
        prefix = [3, 19, 44, 128, 7, 255, 91, 13, 400, 62] * 4  # 40 tokens
        B = 4
        steps = 12
        rng = np.random.default_rng(314)
        branch_inputs = rng.integers(1, 500, size=(B, steps)).tolist()

        # Reference: 4 independent B=1 runs
        ref_argmax: list[list[int]] = []
        ref_logits: list[list[np.ndarray]] = []
        for b in range(B):
            ref.reset_kv()
            ref.prefill(prefix, return_logits=False)
            ba: list[int] = []
            bl: list[np.ndarray] = []
            for t in range(steps):
                tok, lg = ref.decode_step(branch_inputs[b][t], return_logits=True)
                assert lg is not None
                ba.append(tok)
                bl.append(lg)
            ref_argmax.append(ba)
            ref_logits.append(bl)

        # Candidate: ONE shared prefill + zero-copy batch_begin(4) + 12 decode_batch steps!
        eng.prefill(prefix, return_logits=False)
        kv_before = eng.stats().kv_cache_bytes
        eng.batch_begin(B, steps)
        kv_during = eng.stats().kv_cache_bytes
        assert kv_during > kv_before

        for t in range(steps):
            toks_t = [branch_inputs[b][t] for b in range(B)]
            argm, logits_b = eng.decode_batch(toks_t, return_logits=True)
            assert logits_b is not None and logits_b.shape == (B, 512)
            for b in range(B):
                max_diff = float(np.max(np.abs(logits_b[b] - ref_logits[b][t])))
                assert max_diff < 5e-2, f"kv={kv_mode_str} b={b} t={t} max_diff={max_diff}"
                assert argm[b] == ref_argmax[b][t], f"kv={kv_mode_str} b={b} t={t} argmax mismatch"

        # batch_end restores shared prefix intact and releases branch KV!
        eng.batch_end()
        assert eng.kv_len == len(prefix)
        assert eng.stats().kv_cache_bytes == kv_before

        # Subsequent single-stream decode matches reference branch 0 step 0!
        post_tok, post_lg = eng.decode_step(branch_inputs[0][0], return_logits=True)
        assert post_lg is not None
        assert post_tok == ref_argmax[0][0]
        assert float(np.max(np.abs(post_lg - ref_logits[0][0]))) < 1e-4
    finally:
        eng.close()
        ref.close()


def test_batch_compact_turn5_prm_pruning_on_heterogeneous_q8() -> None:
    eng = _build_hetero_gemma4_like_engine(
        kv_mode=SG_KV_Q8, max_seq_len=512, sliding_window=128
    )
    ref = _build_hetero_gemma4_like_engine(
        kv_mode=SG_KV_Q8, max_seq_len=512, sliding_window=128
    )
    try:
        rng = np.random.default_rng(77)
        # 200-token prefix (near sliding window boundary so branch tail wraps across ring_cap=256!)
        prefix = [int(x) for x in rng.integers(1, 500, size=200).tolist()]
        branch_inputs = rng.integers(1, 500, size=(4, 12)).tolist()

        eng.prefill(prefix, return_logits=False)
        eng.batch_begin(4, 12)
        # Run 5 steps at B=4
        for t in range(5):
            eng.decode_batch([branch_inputs[b][t] for b in range(4)], return_logits=False)

        # Turn-5 PRM prunes branches 0 and 2, keeping [1, 3]!
        eng.batch_compact([1, 3])
        kept = [1, 3]
        got_argm: list[list[int]] = [[], []]
        got_logits: list[list[np.ndarray]] = [[], []]
        for t in range(5, 12):
            am, lg = eng.decode_batch([branch_inputs[b][t] for b in kept], return_logits=True)
            assert lg is not None
            for k in range(2):
                got_argm[k].append(am[k])
                got_logits[k].append(lg[k])
        eng.batch_end()

        # Verify against independent B=1 runs of branches 1 and 3!
        for k, orig_b in enumerate(kept):
            ref.reset_kv()
            ref.prefill(prefix, return_logits=False)
            for t in range(12):
                rt, rl = ref.decode_step(branch_inputs[orig_b][t], return_logits=(t >= 5))
                if t >= 5:
                    assert rl is not None
                    diff = float(np.max(np.abs(got_logits[k][t - 5] - rl)))
                    assert diff < 5e-2, f"orig_b={orig_b} t={t} diff={diff}"
                    assert got_argm[k][t - 5] == rt
    finally:
        eng.close()
        ref.close()


def test_batch_rejects_kivi_q4_for_b_gt_1() -> None:
    model = _make_mini_qwen3(seed=41)
    eng = NativeMetalQwen3Engine.from_mlx_model(
        model, max_seq_len=512, kv_mode="kivi_q4"
    )
    try:
        eng.prefill([1, 2, 3, 4, 5, 6, 7, 8], return_logits=False)
        with pytest.raises(RuntimeError, match="SG_KV_KIVI_Q4"):
            eng.batch_begin(4, 16)
    finally:
        eng.close()


def test_generate_batch_shared_prefix_with_screen_q8() -> None:
    eng = _build_hetero_gemma4_like_engine(
        kv_mode=SG_KV_Q8,
        head_mode=SG_HEAD_SCREEN_Q8,
        seed=53,
        max_seq_len=512,
        sliding_window=128,
    )
    try:
        prompt = [5, 11, 23, 47, 89, 131, 211, 307, 19, 41, 73, 109]
        # Reference B=1 greedy
        ref_gen = eng.generate(prompt, max_new_tokens=12, ignore_eos=True, reset_kv=True)

        # Shared-prefix B=4: 2 greedy branches + 2 sampled branches (exercises screened-Q8 batched dense Q8!)
        res1 = eng.generate_batch_shared_prefix(
            prompt,
            batch_size=4,
            max_new_tokens=12,
            temperatures=[0.0, 0.0, 0.8, 1.0],
            top_p=0.95,
            seed=42,
            ignore_eos=True,
            reuse_prefix=False,
        )
        assert len(res1.token_ids) == 4
        assert all(len(ts) == 12 for ts in res1.token_ids)
        assert res1.token_ids[0] == res1.token_ids[1]
        assert res1.token_ids[0] == ref_gen.token_ids
        assert res1.aggregate_decode_tok_s > 0.0
        assert eng.kv_len == len(prompt)

        # Second & third calls with reuse_prefix=True hit resident shared prefix and are bit-exact!
        res2 = eng.generate_batch_shared_prefix(
            prompt,
            batch_size=4,
            max_new_tokens=12,
            temperatures=[0.0, 0.0, 0.8, 1.0],
            top_p=0.95,
            seed=42,
            ignore_eos=True,
            reuse_prefix=True,
        )
        res3 = eng.generate_batch_shared_prefix(
            prompt,
            batch_size=4,
            max_new_tokens=12,
            temperatures=[0.0, 0.0, 0.8, 1.0],
            top_p=0.95,
            seed=42,
            ignore_eos=True,
            reuse_prefix=True,
        )
        assert res2.cached_tokens == len(prompt) - 1
        assert res2.token_ids[0] == res1.token_ids[0]
        assert res2.token_ids[1] == res1.token_ids[1]
        assert res3.token_ids == res2.token_ids
    finally:
        eng.close()
