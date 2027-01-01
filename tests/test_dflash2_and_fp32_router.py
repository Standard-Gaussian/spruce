"""Unit & parity tests for FP32 MoE router, hidden-state taps, verify margins, and MLX DFlash-2."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_lm.models import qwen3
from mlx_lm.models.switch_layers import SwiGLU, SwitchGLU

from sg_infer.engine.native_metal import NativeMetalEngine
from sg_infer.engine.speculative.dflash2_mlx import (
    DFlash2Config,
    DFlash2MLX,
    DFlash2NativeSpecDecoder,
    load_dflash2_mlx,
)


def _make_mini_qwen3(
    *,
    num_layers: int = 4,
    hidden_size: int = 256,
    vocab_size: int = 512,
    tie_word_embeddings: bool = True,
    seed: int = 7,
) -> qwen3.Model:
    mx.random.seed(seed)
    args = qwen3.ModelArgs(
        model_type="qwen3",
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        intermediate_size=hidden_size * 2,
        num_attention_heads=4,
        rms_norm_eps=1e-6,
        vocab_size=vocab_size,
        num_key_value_heads=2,
        head_dim=64,
        max_position_embeddings=1024,
        rope_theta=10000.0,
        tie_word_embeddings=tie_word_embeddings,
    )
    model = qwen3.Model(args)
    nn.quantize(model, group_size=64, bits=4)
    mx.eval(model.parameters())
    return model


def test_fp32_moe_router_eliminates_fp16_tie_flips_m1_vs_m17() -> None:
    """FP32 MoE router matches FP32 reference on 1e-4 near-ties and is bit-identical M=1 vs M=17."""
    mx.random.seed(11)
    h, e, k, inter = 256, 32, 8, 128
    model = _make_mini_qwen3(num_layers=2, hidden_size=h, vocab_size=256, seed=11)
    eng = NativeMetalEngine.from_mlx_model(model, max_seq_len=256, head_mode="q4_argmax")
    try:
        sw = SwitchGLU(h, inter, e, activation=SwiGLU())
        nn.quantize(sw, group_size=64, bits=4)
        # Construct exact FP32 router where experts 3 & 4 differ by 1.2e-4 (lost in FP16!)
        rng = np.random.default_rng(123)
        rw_f32 = rng.normal(0.0, 0.25, size=(e, h)).astype(np.float32)
        rw_f32[4] = rw_f32[3] + np.float32(1.2e-4)
        rnw_f32 = np.ones((h,), dtype=np.float32) * (h**-0.5)
        pes_f32 = np.linspace(0.9, 1.1, e, dtype=np.float32)

        eng.set_moe_layer_weights(
            0,
            num_experts=e,
            top_k=k,
            moe_intermediate_size=inter,
            group_size=64,
            router_w=rw_f32.astype(np.float16),
            router_norm_w=rnw_f32,
            router_norm_eps=1e-6,
            per_expert_scale=pes_f32,
            w_gate=sw.gate_proj.weight,
            s_gate=sw.gate_proj.scales,
            b_gate=sw.gate_proj.biases,
            w_up=sw.up_proj.weight,
            s_up=sw.up_proj.scales,
            b_up=sw.up_proj.biases,
            w_down=sw.down_proj.weight,
            s_down=sw.down_proj.scales,
            b_down=sw.down_proj.biases,
            zero_copy=False,
        )
        eng.set_moe_router_f32(0, rw_f32)

        x_m17 = rng.normal(0.5, 0.4, size=(17, h)).astype(np.float16)
        ids_m17, wts_m17, _ = eng.moe_router_test(0, x_m17)
        for r in range(17):
            ids_m1, wts_m1, _ = eng.moe_router_test(0, x_m17[r : r + 1])
            assert np.array_equal(ids_m1[0], ids_m17[r]), f"Row {r} M=1 vs M=17 router mismatch"
            assert np.allclose(wts_m1[0], wts_m17[r], atol=1e-5)

        # Verify against exact FP32 NumPy reference
        xf = x_m17.astype(np.float32)
        rms = 1.0 / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + 1e-6)
        xn = xf * rms * rnw_f32[None, :]
        logits = xn @ rw_f32.T
        for r in range(17):
            order = np.lexsort((np.arange(e), -logits[r]))[:k].astype(np.uint32)
            assert np.array_equal(ids_m17[r], order)
    finally:
        eng.close()


def test_hidden_taps_verify_margins_and_lookup_embeddings() -> None:
    """Verify hidden taps across prefill/decode/verify, top-2 verify margins, and embed lookup."""
    model = _make_mini_qwen3(num_layers=4, hidden_size=256, vocab_size=512, seed=19)
    eng = NativeMetalEngine.from_mlx_model(model, max_seq_len=512, head_mode="q4_argmax")
    try:
        # 1. Embedding lookup matches MLX dequantized embed_tokens
        toks = [1, 7, 42, 255, 511]
        got_emb = eng.lookup_embeddings(toks, apply_embed_scale=False)
        emb_w = mx.dequantize(
            model.model.embed_tokens.weight,
            model.model.embed_tokens.scales,
            model.model.embed_tokens.biases,
            group_size=64,
            bits=4,
            mode="affine",
        ).astype(mx.float16)
        ref_emb = np.asarray(mx.take(emb_w, mx.array(toks, dtype=mx.int32), axis=0), dtype=np.float16)
        assert got_emb.shape == (len(toks), 256)
        assert np.allclose(got_emb.astype(np.float32), ref_emb.astype(np.float32), atol=2e-3)

        # 2. Hidden taps across prefill, decode_step, and verify_block
        prompt = [5, 12, 33, 9, 44, 71, 2, 18]
        eng.set_hidden_taps([1, 3], include_final_norm=True, max_tokens=64)
        eng.reset_kv()
        p_tok, _ = eng.prefill(prompt, return_logits=False)
        p_taps = eng.read_hidden_taps()
        assert p_taps.shape == (len(prompt), 3 * 256)
        assert np.all(np.isfinite(p_taps))

        # Decode 2 steps and compare taps against verify_block of same 2 tokens from rolled-back KV
        base_kv = eng.kv_len
        d1, _ = eng.decode_step(p_tok, return_logits=False)
        t1 = eng.read_hidden_taps()
        assert t1.shape == (1, 3 * 256)
        d2, _ = eng.decode_step(d1, return_logits=False)
        t2 = eng.read_hidden_taps()

        eng.rollback_kv(base_kv)
        v_preds, _, _ = eng.verify_block([p_tok, d1], return_logits=False)
        v_margins = eng.get_verify_margins(2)
        v_taps = eng.read_hidden_taps()
        assert v_preds == [d1, d2]
        assert v_taps.shape == (2, 3 * 256)
        assert np.all(np.isfinite(v_margins)) and np.all(v_margins >= 0.0)
        assert np.allclose(v_taps[0].astype(np.float32), t1[0].astype(np.float32), atol=3e-2)
        assert np.allclose(v_taps[1].astype(np.float32), t2[0].astype(np.float32), atol=3e-2)

        # 3. Clear taps cleanly releases capture state
        eng.clear_hidden_taps()
        empty = eng.read_hidden_taps()
        assert empty.shape[0] == 0
    finally:
        eng.close()


def test_dflash2_native_spec_decoder_100pct_lossless_parity() -> None:
    """Synthetic DFlash2NativeSpecDecoder achieves 100% bit-exact parity vs Vanilla AR."""
    model = _make_mini_qwen3(num_layers=4, hidden_size=256, vocab_size=512, seed=29)
    eng = NativeMetalEngine.from_mlx_model(model, max_seq_len=512, head_mode="q4_argmax")
    try:
        prompt = [3, 19, 44, 12, 88, 7, 101, 25]
        ar = eng.generate(prompt, max_new_tokens=40, ignore_eos=True, reset_kv=True)

        cfg = DFlash2Config(
            d_model=256,
            d_draft=128,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            d_ff=256,
            max_block_size=8,
            context_layer_indices=(0, 2),
            include_final_norm_h=True,
            vocab_shortlist_size=256,
        )
        mx.random.seed(31)
        drafter = DFlash2MLX(cfg, np.arange(256, dtype=np.int32))
        mx.eval(drafter.parameters())

        for d_steps, suf, tm in [(1, False, 0.25), (2, False, 0.25), (1, True, 0.0)]:
            dec = DFlash2NativeSpecDecoder(
                eng,
                drafter,
                block_size=8,
                diffusion_steps=d_steps,
                tie_margin=tm,
                suffix_fallback=suf,
            )
            res = dec.generate(prompt, max_new_tokens=40, ignore_eos=True, reset_kv=True)
            assert res.token_ids == ar.token_ids, (
                f"Parity mismatch (steps={d_steps}, suf={suf}, tm={tm}): "
                f"{res.token_ids[:10]} != {ar.token_ids[:10]}"
            )
            assert res.generated_tokens == 40
            assert res.verify_calls > 0

        # Also check incremental vs bulk context KV equivalence on DFlash2MLX
        c_bulk = drafter.make_context_cache()
        c_inc = drafter.make_context_cache()
        taps = mx.random.normal((1, 10, 3 * 256)).astype(mx.float16)
        drafter.append_context_kv(taps, c_bulk)
        drafter.append_context_kv(taps[:, :4, :], c_inc)
        drafter.append_context_kv(taps[:, 4:, :], c_inc)
        a_emb = mx.random.normal((1, 256)).astype(mx.float16)
        a_nh = mx.random.normal((1, 256)).astype(mx.float16)
        out_bulk = drafter.draft_block(a_emb, a_nh, 6, c_bulk)
        out_inc = drafter.draft_block(a_emb, a_nh, 6, c_inc)
        mx.eval(out_bulk, out_inc)
        assert np.allclose(
            np.asarray(out_bulk, dtype=np.float32),
            np.asarray(out_inc, dtype=np.float32),
            atol=1e-3,
        )
    finally:
        eng.close()


def test_load_real_b26_dflash2_safetensors_zero_pytorch() -> None:
    """Verify real 58 MB B26 safetensors loads cleanly in pure MLX with zero PyTorch."""
    ckpt_dir = Path("~/.cache/sg-infer/models/b26_dflash2").expanduser()
    if not (ckpt_dir / "dflash2_v2_fp16.safetensors").exists():
        pytest.skip("Local B26 DFlash-2 safetensors checkpoint not present")
    drafter = load_dflash2_mlx(ckpt_dir)
    assert drafter.cfg.d_model == 2816
    assert drafter.cfg.d_draft == 640
    assert drafter.cfg.context_layer_indices == (5, 11, 17, 23)
    assert int(drafter.shortlist_ids.shape[0]) == 16384

    kv = drafter.make_context_cache()
    taps = mx.random.normal((1, 8, 5 * 2816)).astype(mx.float16) * 0.1
    drafter.append_context_kv(taps, kv)
    pred = drafter.draft_block(
        mx.random.normal((1, 2816)).astype(mx.float16) * 0.1,
        mx.random.normal((1, 2816)).astype(mx.float16) * 0.1,
        16,
        kv,
    )
    mx.eval(pred)
    assert tuple(pred.shape) == (1, 16, 2816)
    assert np.all(np.isfinite(np.asarray(pred, dtype=np.float32)))


def test_compact_kv_noncontiguous_tree_bit_exact() -> None:
    """Verify `sg_engine_compact_kv` compacts non-contiguous tree slots bit-identically to linear KV."""
    model = _make_mini_qwen3(num_layers=3, hidden_size=256, vocab_size=512, seed=41)
    eng = NativeMetalEngine.from_mlx_model(model, max_seq_len=256, head_mode="q4_argmax")
    try:
        prompt = [4, 15, 29, 7, 61, 12]
        eng.reset_kv()
        tok0, _ = eng.prefill(prompt, return_logits=False)
        base_kv = eng.kv_len

        # Build a branching 5-node tree:
        # 0 (tok0) -> 1 (99, rejected branch), 0 -> 2 (42, accepted child) -> 3 (88, rejected), 2 -> 4 (55, accepted!)
        tree_toks = [tok0, 99, 42, 88, 55]
        tree_parent = [-1, 0, 0, 2, 2]
        tree_depth = [0, 1, 1, 2, 2]
        tree_anc = [0b00001, 0b00011, 0b00101, 0b01101, 0b10101]
        eng.verify_block(
            tree_toks,
            tree_parent=tree_parent,
            tree_depth=tree_depth,
            tree_anc=tree_anc,
            return_logits=False,
        )
        # Compact non-contiguous path [0, 2, 4] -> tokens [tok0, 42, 55]
        eng.compact_kv(base_kv, [0, 2, 4], kept_tokens=[tok0, 42, 55])
        assert eng.kv_len == base_kv + 3
        got_next, got_logits = eng.decode_step(77, return_logits=True)

        # Reference: clean linear prefill of prompt + [tok0, 42, 55], then decode_step(77)
        eng.reset_kv()
        eng.prefill(prompt + [tok0, 42, 55], return_logits=False)
        ref_next, ref_logits = eng.decode_step(77, return_logits=True)
        assert got_next == ref_next
        assert got_logits is not None and ref_logits is not None
        assert np.allclose(got_logits, ref_logits, atol=2e-2)
    finally:
        eng.close()


def test_dflash_tree_v2_native_spec_decoder_lossless_and_real_drafter_load() -> None:
    """Verify DFlashTreeV2NativeSpecDecoder 100% lossless parity (linear + tree + Bayes) + real load."""
    from sg_infer.engine.speculative.dflash_tree_v2_mlx import (
        DFlashTreeV2Config,
        DFlashTreeV2MLX,
        DFlashTreeV2NativeSpecDecoder,
        load_dflash_tree_v2_mlx,
    )

    model = _make_mini_qwen3(num_layers=4, hidden_size=256, vocab_size=512, seed=53)
    eng = NativeMetalEngine.from_mlx_model(model, max_seq_len=512, head_mode="q4_argmax")
    try:
        prompt = [8, 21, 55, 14, 90, 3, 62, 19]
        ar = eng.generate(prompt, max_new_tokens=36, ignore_eos=True, reset_kv=True)

        cfg = DFlashTreeV2Config(
            d_model=256,
            d_draft=128,
            n_layers=1,
            n_heads=4,
            n_kv_heads=2,
            d_ff=256,
            context_layer_indices=(0, 1, 2, 3),
            vocab_shortlist_size=256,
        )
        mx.random.seed(59)
        drafter = DFlashTreeV2MLX(cfg, np.arange(256, dtype=np.int32))
        mx.eval(drafter.parameters())

        for kw in (
            {"max_tree_nodes": 5, "enable_tree_branches": False, "enable_repo_suffix": False},
            {"max_tree_nodes": 8, "enable_tree_branches": True, "enable_repo_suffix": True},
            {"max_tree_nodes": 10, "enable_tree_branches": True, "mac_bayes_adaptive": True},
        ):
            dec = DFlashTreeV2NativeSpecDecoder(eng, drafter, tie_margin=0.20, **kw)
            res = dec.generate(prompt, max_new_tokens=36, ignore_eos=True, reset_kv=True)
            assert res.token_ids == ar.token_ids, f"Tree v2 parity mismatch for {kw}"
            assert res.generated_tokens == 36
    finally:
        eng.close()

    drafter_dir = Path("~/.cache/spruce/models/maple-26b-mlx/drafter").expanduser()
    if (drafter_dir / "dflash_tree_v2_fp16.safetensors").exists():
        real_d = load_dflash_tree_v2_mlx(drafter_dir)
        assert real_d.cfg.d_model == 2816 and real_d.cfg.d_draft == 1024 and real_d.cfg.n_layers == 1
        assert real_d.cfg.context_layer_indices == (5, 11, 17, 23, 29)
        pc = real_d.make_prefix_cache()
        lat = real_d.prefill_or_append_kv(
            mx.random.normal((1, 6, 5 * 2816)).astype(mx.float16) * 0.1,
            mx.random.normal((1, 6, 2816)).astype(mx.float16) * 0.1,
            pc,
        )
        ph = real_d.project_hidden(lat)
        mx.eval(ph)
        assert tuple(ph.shape) == (1, 1, 2816)
        assert np.all(np.isfinite(np.asarray(ph, dtype=np.float32)))


def test_sg_agent_truncated_run_shell_nudge_guides_disk_read() -> None:
    """Eval R17 handoff: truncated run_shell calls get the concise disk-read python3 -c hint."""
    from sg_infer.harness.agent_loop import (
        _TRUNCATED_SHELL_CALL_RE,
        _TRUNCATED_TOOL_CALL_SHELL_RECOVERY_MESSAGE,
    )

    assert _TRUNCATED_SHELL_CALL_RE.search('<|tool_call>call:run_shell{command:"python3 -c \'data=[')
    assert "from disk" in _TRUNCATED_TOOL_CALL_SHELL_RECOVERY_MESSAGE
    assert "inline" in _TRUNCATED_TOOL_CALL_SHELL_RECOVERY_MESSAGE


def test_native_q8_attention_and_mlp_flag_bit4_matches_mlx() -> None:
    """Native Q8 affine gs=64 attention (flag bit 4) + Q8 MLP matches MLX across prefill/decode/verify."""
    from mlx_lm.models import gemma4_text

    mx.random.seed(99)
    args = gemma4_text.ModelArgs(
        model_type="gemma4_text",
        hidden_size=256,
        num_hidden_layers=2,
        intermediate_size=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        global_head_dim=64,
        vocab_size=256,
        rms_norm_eps=1e-6,
        sliding_window=128,
        layer_types=["sliding_attention", "full_attention"],
        num_kv_shared_layers=0,
        hidden_size_per_layer_input=0,
        enable_moe_block=False,
        final_logit_softcapping=30.0,
    )
    model = gemma4_text.Model(args)
    nn.quantize(
        model,
        group_size=64,
        bits=8,
        class_predicate=lambda p, m: hasattr(m, "to_quantized") and "embed_tokens" not in p,
    )
    nn.quantize(
        model,
        group_size=64,
        bits=4,
        class_predicate=lambda p, m: hasattr(m, "to_quantized") and "embed_tokens" in p,
    )
    mx.eval(model.parameters())

    eng = NativeMetalEngine.from_mlx_model(model, max_seq_len=256, head_mode="q4_argmax")
    try:
        prompt = [3, 17, 42, 9, 88, 12, 5, 77, 19, 64]
        ref_logits = model(mx.array([prompt], dtype=mx.int32))[0, -1, :].astype(mx.float32)
        mx.eval(ref_logits)
        ref_np = np.asarray(ref_logits, dtype=np.float32)

        eng.reset_kv()
        tok0, got_logits = eng.prefill(prompt, return_logits=True)
        assert got_logits is not None
        cos = float(
            np.dot(ref_np, got_logits)
            / (np.linalg.norm(ref_np) * np.linalg.norm(got_logits) + 1e-8)
        )
        assert cos > 0.9995, f"Q8 attn+MLP prefill cosine too low: {cos:.6f}"
        assert tok0 == int(np.argmax(ref_np))

        # Also verify M=1 decode and M=6 verify_block run cleanly on Q8 attention kernels
        ar_toks = [tok0]
        cur = tok0
        for _ in range(5):
            cur, _ = eng.decode_step(cur, return_logits=False)
            ar_toks.append(cur)

        eng.reset_kv()
        t0, _ = eng.prefill(prompt, return_logits=False)
        vtoks, _, _ = eng.verify_block(ar_toks[:5])
        assert t0 == ar_toks[0]
        assert list(vtoks[:5]) == ar_toks[1:6]
    finally:
        eng.close()


def test_tail_window_tap_capture_and_prefix_reuse_lossless() -> None:
    """Round 19: C++ tail-window tap cap + sliding drafter cache + reuse_prefix are 100% bit-exact."""
    from sg_infer.engine.speculative.dflash_tree_v2_mlx import (
        DFlashTreeV2Config,
        DFlashTreeV2MLX,
        DFlashTreeV2NativeSpecDecoder,
    )

    h, vocab = 256, 256
    model = _make_mini_qwen3(num_layers=4, hidden_size=h, vocab_size=vocab, seed=41)
    eng = NativeMetalEngine.from_mlx_model(model, max_seq_len=1536, max_batch_tokens=256, head_mode="q4_argmax")
    try:
        prompt_a = [(i * 7 + 3) % vocab for i in range(600)]
        prompt_b = prompt_a[:560] + [(i * 11 + 5) % vocab for i in range(40)]

        # 1. Verify chunk-aligned C++ tail-window tap cap skips early chunks AND stays bit-identical!
        eng.set_hidden_taps([1, 3], include_final_norm=False, max_tokens=1024)
        eng.reset_kv()
        eng.prefill(prompt_a, return_logits=False)
        full_taps = eng.read_hidden_taps().copy()
        assert full_taps.shape == (600, 2 * h)

        eng.set_hidden_taps([1, 3], include_final_norm=False, max_tokens=128)
        eng.reset_kv()
        eng.prefill(prompt_a, return_logits=False)
        tail_taps = eng.read_hidden_taps().copy()
        assert 128 <= tail_taps.shape[0] < 600
        assert np.array_equal(tail_taps, full_taps[-tail_taps.shape[0] :])
        eng.clear_hidden_taps()

        # 2. Verify DFlashTreeV2NativeSpecDecoder with max_draft_ctx=64 + reuse_prefix=True
        cfg = DFlashTreeV2Config(
            d_model=h, d_draft=128, n_layers=1, n_heads=4, n_kv_heads=2, d_ff=256,
            context_layer_indices=(1, 3), vocab_shortlist_size=128,
        )
        drafter = DFlashTreeV2MLX(cfg, np.arange(128, dtype=np.int32))
        mx.eval(drafter.parameters(), drafter.shortlist_ids)

        ar_a = eng.generate(prompt_a, max_new_tokens=24, ignore_eos=True, reset_kv=True)
        ar_b = eng.generate(prompt_b, max_new_tokens=24, ignore_eos=True, reset_kv=True)

        dec = DFlashTreeV2NativeSpecDecoder(
            eng, drafter, max_tree_nodes=6, mac_bayes_adaptive=True, max_draft_ctx=64
        )
        res_a = dec.generate(prompt_a, max_new_tokens=24, ignore_eos=True, reset_kv=True)
        assert res_a.token_ids == ar_a.token_ids
        assert res_a.cached_tokens == 0

        res_b = dec.generate(prompt_b, max_new_tokens=24, ignore_eos=True, reuse_prefix=True)
        assert res_b.cached_tokens == 560
        assert res_b.token_ids == ar_b.token_ids

        # 3. Verify DFlash2NativeSpecDecoder with max_draft_ctx=64 + reuse_prefix=True
        cfg2 = DFlash2Config(
            d_model=h, d_draft=128, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=256,
            max_block_size=8, context_layer_indices=(1, 3), include_final_norm_h=True,
            vocab_shortlist_size=128,
        )
        d2 = DFlash2MLX(cfg2, np.arange(128, dtype=np.int32))
        mx.eval(d2.parameters(), d2.shortlist_ids)
        dec2 = DFlash2NativeSpecDecoder(eng, d2, block_size=4, max_draft_ctx=64)
        r2_a = dec2.generate(prompt_a, max_new_tokens=24, ignore_eos=True, reset_kv=True)
        assert r2_a.token_ids == ar_a.token_ids
        r2_b = dec2.generate(prompt_b, max_new_tokens=24, ignore_eos=True, reuse_prefix=True)
        assert r2_b.cached_tokens == 560
        assert r2_b.token_ids == ar_b.token_ids

        # 4. Verify exact global top-2 margin (including intra-32-row-chunk top-2!)
        eng.reset_kv()
        eng.prefill(prompt_a[:32], return_logits=False)
        _, logits_v, _ = eng.verify_block(prompt_a[32:38], return_logits=True)
        assert logits_v is not None
        eng.rollback_kv(32)
        eng.verify_block(prompt_a[32:38], return_logits=False)
        got_m = eng.get_verify_margins(6)
        for row_i in range(6):
            s_row = np.sort(logits_v[row_i])
            exp_m = float(s_row[-1] - s_row[-2])
            assert abs(float(got_m[row_i]) - exp_m) < 1e-2, (
                f"Row {row_i} intra-chunk top2 margin mismatch: got={got_m[row_i]:.5f} exp={exp_m:.5f}"
            )
    finally:
        eng.close()


def test_zero_atomic_moe_grouped_down_deterministic_and_drafter_load() -> None:
    """Round 20: M=2..31 MoE down-reduce is zero-atomic bit-exact deterministic + DFlash-Tree v2 drop-in."""
    from sg_infer.engine.speculative.dflash_tree_v2_mlx import (
        DFlashTreeV2NativeSpecDecoder,
        load_dflash_tree_v2_mlx,
    )

    mx.random.seed(67)
    h, e, k, inter = 256, 32, 8, 128
    model = _make_mini_qwen3(num_layers=2, hidden_size=h, vocab_size=256, seed=67)
    eng = NativeMetalEngine.from_mlx_model(model, max_seq_len=256, head_mode="q4_argmax")
    try:
        sw = SwitchGLU(h, inter, e, activation=SwiGLU())
        nn.quantize(sw, group_size=64, bits=4)
        mx.eval(sw.parameters())
        rng = np.random.default_rng(77)
        rw_f32 = rng.normal(0.0, 0.25, size=(e, h)).astype(np.float32)
        eng.set_moe_layer_weights(
            0,
            num_experts=e,
            top_k=k,
            moe_intermediate_size=inter,
            group_size=64,
            router_w=rw_f32.astype(np.float16),
            w_gate=sw.gate_proj.weight,
            s_gate=sw.gate_proj.scales,
            b_gate=sw.gate_proj.biases,
            w_up=sw.up_proj.weight,
            s_up=sw.up_proj.scales,
            b_up=sw.up_proj.biases,
            w_down=sw.down_proj.weight,
            s_down=sw.down_proj.scales,
            b_down=sw.down_proj.biases,
            zero_copy=False,
        )
        eng.set_moe_router_f32(0, rw_f32)

        x_m8 = rng.normal(0.0, 0.5, size=(8, h)).astype(np.float16)
        res_m8 = rng.normal(0.0, 0.3, size=(8, h)).astype(np.float32)
        # 1. Bit-exact determinism across 5 repeats for BOTH overwrite=True (set) and overwrite=False (add)
        for res_arg in (None, res_m8):
            ref_out, _, _ = eng.moe_layer_forward_test(0, x_m8, residual=res_arg, iters=1)
            for _ in range(4):
                got_out, _, _ = eng.moe_layer_forward_test(0, x_m8, residual=res_arg, iters=1)
                assert np.array_equal(got_out, ref_out), "M=8 MoE down-reduce must be bit-exact deterministic!"
            # Verify row-by-row parity vs M=1 zero-atomic decode kernel
            for r in range(8):
                r_res = None if res_arg is None else res_arg[r : r + 1]
                m1_out, _, _ = eng.moe_layer_forward_test(0, x_m8[r : r + 1], residual=r_res, iters=1)
                assert np.allclose(ref_out[r : r + 1], m1_out, atol=2e-3), f"M=8 vs M=1 mismatch at row {r}"
    finally:
        eng.close()

    # 2. Verify Round 20 tie-guard defaults & DFlash-Tree v2 pure-MLX drop-in load if staged locally
    import inspect

    sig = inspect.signature(DFlashTreeV2NativeSpecDecoder.__init__)
    assert float(sig.parameters["tie_margin"].default) == 1.0
    assert float(sig.parameters["ultra_tie_margin"].default) == 0.0
    assert int(sig.parameters["max_draft_ctx"].default) == 512

    v21_dir = Path("~/.cache/spruce/models/maple-26b-mlx/drafter").expanduser()
    if (v21_dir / "model.safetensors").exists():
        d21 = load_dflash_tree_v2_mlx(v21_dir)
        assert d21.cfg.d_model == 2816 and d21.cfg.d_draft == 1024 and d21.cfg.n_layers == 1
        assert d21.cfg.context_layer_indices == (5, 11, 17, 23, 29)
        assert int(d21.shortlist_ids.shape[0]) == 16384
        pc = d21.make_prefix_cache(max_window=512)
        lat = d21.prefill_or_append_kv(
            mx.random.normal((1, 4, 5 * 2816)).astype(mx.float16) * 0.1,
            mx.random.normal((1, 4, 2816)).astype(mx.float16) * 0.1,
            pc,
        )
        ph = d21.project_hidden(lat)
        mx.eval(ph)
        assert tuple(ph.shape) == (1, 1, 2816) and np.all(np.isfinite(np.asarray(ph, dtype=np.float32)))
