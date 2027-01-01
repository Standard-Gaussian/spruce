"""Tests for Apple Silicon M5 Metal kernels, DualPathQuantLinear, FastMuseGlimmer, and generic decoder fusion."""

from __future__ import annotations

import copy
import math
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from mlx import nn
from mlx_lm.models import gemma4_text as stock_gemma4
from mlx_lm.models import llama as stock_llama
from mlx_lm.models import muse_glimmer as stock_glimmer
from mlx_lm.models import qwen3 as stock_qwen3
from mlx_lm.models import qwen3_5 as stock_qwen3_5

from sg_infer.config import resolve_local_model
from sg_infer.engine.kernels.metal_ops import (
    fused_norm_add_norm,
    fused_qk_norm_scale,
    fused_sigmoid_mul,
    fused_swiglu,
    fwht_128,
)
from sg_infer.engine.models.dual_path import (
    DualPathQuantLinear,
    upgrade_model_dual_path,
)
from sg_infer.engine.models.generic_fast import (
    FusedGeGLUMLP,
    FusedQKVAttention,
    FusedSwiGLUMLP,
    HiddenStateTapModel,
    optimize_generic_decoder,
)
from sg_infer.engine.models.muse_glimmer_fast import (
    FastMuseGlimmerModel,
    optimize_muse_glimmer,
)


def _tol(dtype: mx.Dtype) -> tuple[float, float]:
    if dtype == mx.float32:
        return (1e-5, 1e-5)
    if dtype == mx.float16:
        return (3e-3, 3e-3)
    return (1.5e-2, 1.5e-2)  # bfloat16


def _assert_close(actual: mx.array, expected: mx.array, atol: float, rtol: float) -> None:
    mx.eval(actual, expected)
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    a = np.asarray(actual.astype(mx.float32))
    e = np.asarray(expected.astype(mx.float32))
    np.testing.assert_allclose(a, e, atol=atol, rtol=rtol)


# ---------------------------------------------------------------------------
# 1. Metal Kernel Parity Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16])
@pytest.mark.parametrize("shape", [(1, 1, 128), (2, 5, 512), (1, 1, 6656), (1, 3, 257)])
def test_fused_norm_add_norm_parity(dtype: mx.Dtype, shape: tuple[int, ...]) -> None:
    mx.random.seed(101)
    dim = shape[-1]
    branch = mx.random.normal(shape, dtype=dtype) * 0.5
    stream = mx.random.normal(shape, dtype=dtype) * 0.5
    post_w = (1.0 + mx.random.normal((dim,), dtype=dtype) * 0.1).astype(dtype)
    pre_w = (1.0 + mx.random.normal((dim,), dtype=dtype) * 0.1).astype(dtype)
    post_eps, pre_eps = 1e-8, 1e-5

    new_stream, normed = fused_norm_add_norm(
        branch, stream, post_w, pre_w, post_eps, pre_eps
    )

    ref_post = mx.fast.rms_norm(branch, post_w, post_eps)
    ref_stream = stream + ref_post
    ref_normed = mx.fast.rms_norm(ref_stream, pre_w, pre_eps)

    atol, rtol = _tol(dtype)
    _assert_close(new_stream, ref_stream, atol=atol, rtol=rtol)
    _assert_close(normed, ref_normed, atol=atol, rtol=rtol)


def test_fused_norm_add_norm_scaleless_weights() -> None:
    mx.random.seed(102)
    branch = mx.random.normal((2, 4, 256), dtype=mx.float16)
    stream = mx.random.normal((2, 4, 256), dtype=mx.float16)
    new_stream, normed = fused_norm_add_norm(branch, stream, None, None, 1e-6, 1e-5)

    ref_stream = stream + mx.fast.rms_norm(branch, None, 1e-6)
    ref_normed = mx.fast.rms_norm(ref_stream, None, 1e-5)
    _assert_close(new_stream, ref_stream, atol=3e-3, rtol=3e-3)
    _assert_close(normed, ref_normed, atol=3e-3, rtol=3e-3)


@pytest.mark.parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16])
@pytest.mark.parametrize("shape", [(1, 1, 256), (2, 7, 1024), (1, 1, 39936), (3, 130)])
def test_fused_swiglu_parity(dtype: mx.Dtype, shape: tuple[int, ...]) -> None:
    mx.random.seed(201)
    gate_up = mx.random.normal(shape, dtype=dtype) * 2.0
    out = fused_swiglu(gate_up)

    d = shape[-1] // 2
    ref = nn.silu(gate_up[..., :d]) * gate_up[..., d:]
    atol, rtol = _tol(dtype)
    _assert_close(out, ref, atol=atol, rtol=rtol)


def test_fused_swiglu_extreme_values() -> None:
    gate = mx.array([-100.0, -50.0, 0.0, 50.0, 100.0, -20.0, 1.0, -1.0], dtype=mx.float32)
    up = mx.ones_like(gate) * 2.0
    gate_up = mx.concatenate([gate, up], axis=-1)[None, :]
    out = fused_swiglu(gate_up)
    ref = (nn.silu(gate) * up)[None, :]
    mx.eval(out, ref)
    assert not bool(mx.any(mx.isnan(out)).item())
    _assert_close(out, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16])
@pytest.mark.parametrize("shape", [(1, 1, 4096), (2, 6, 512), (5, 33)])
def test_fused_sigmoid_mul_parity(dtype: mx.Dtype, shape: tuple[int, ...]) -> None:
    mx.random.seed(301)
    x = mx.random.normal(shape, dtype=dtype)
    gate = mx.random.normal(shape, dtype=dtype) * 3.0
    out = fused_sigmoid_mul(x, gate)
    ref = x * mx.sigmoid(gate)
    atol, rtol = _tol(dtype)
    _assert_close(out, ref, atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16])
@pytest.mark.parametrize(
    "q_shape,k_shape",
    [
        ((1, 1, 32, 128), (1, 1, 2, 128)),
        ((2, 7, 16, 128), (2, 7, 4, 128)),
        ((1, 4, 8, 64), (1, 4, 2, 64)),
        ((1, 2, 4, 256), (1, 2, 1, 256)),
    ],
)
def test_fused_qk_norm_scale_parity(
    dtype: mx.Dtype,
    q_shape: tuple[int, ...],
    k_shape: tuple[int, ...],
) -> None:
    mx.random.seed(401)
    q = mx.random.normal(q_shape, dtype=dtype)
    k = mx.random.normal(k_shape, dtype=dtype)
    q_scale = 3.87
    eps = 1e-5

    q_out, k_out = fused_qk_norm_scale(q, k, q_scale, eps)
    q_ref = mx.fast.rms_norm(q, None, eps) * q_scale
    k_ref = mx.fast.rms_norm(k, None, eps)

    atol, rtol = _tol(dtype)
    _assert_close(q_out, q_ref, atol=atol * 4.0, rtol=rtol)
    _assert_close(k_out, k_ref, atol=atol, rtol=rtol)


def _hadamard_matrix(n: int) -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(n)


@pytest.mark.parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16])
@pytest.mark.parametrize("leading", [(1,), (4,), (2, 5, 8)])
def test_fwht_128_exact_orthogonal(dtype: mx.Dtype, leading: tuple[int, ...]) -> None:
    mx.random.seed(501)
    x = mx.random.normal(leading + (128,), dtype=dtype)
    y = fwht_128(x)
    x_rec = fwht_128(y)
    mx.eval(x, y, x_rec)

    h128 = _hadamard_matrix(128)
    x_np = np.asarray(x.astype(mx.float32))
    y_ref = (x_np @ h128).astype(np.float32)

    atol, rtol = _tol(dtype)
    np.testing.assert_allclose(
        np.asarray(y.astype(mx.float32)), y_ref, atol=atol * 2.0, rtol=rtol * 2.0
    )
    # Involution: H(H(x)) == x
    _assert_close(x_rec, x, atol=atol * 2.5, rtol=rtol * 2.5)
    # L2 norm preservation
    n_in = np.linalg.norm(x_np, axis=-1)
    n_out = np.linalg.norm(np.asarray(y.astype(mx.float32)), axis=-1)
    np.testing.assert_allclose(n_out, n_in, atol=atol * 2.0, rtol=rtol * 2.0)


def test_fwht_128_rejects_wrong_dim() -> None:
    with pytest.raises(ValueError, match="128"):
        fwht_128(mx.zeros((2, 64), dtype=mx.float16))


# ---------------------------------------------------------------------------
# 2. DualPathQuantLinear Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mode,bits,gs",
    [
        ("affine", 4, 64),
        ("affine", 3, 64),
        ("mxfp4", 4, 32),
        ("nvfp4", 4, 16),
        ("mxfp8", 8, 32),
    ],
)
def test_dual_path_quant_linear_routing_and_parity(
    mode: str, bits: int, gs: int
) -> None:
    mx.random.seed(601)
    lin = nn.Linear(128, 64, bias=True)
    ql = nn.QuantizedLinear.from_linear(lin, group_size=gs, bits=bits, mode=mode)
    dp = DualPathQuantLinear.from_quantized_linear(ql, nax_crossover_k=4)

    # Verify routing table
    assert dp.select_path(1) == "quantized_matmul"
    if mode in ("mxfp4", "nvfp4", "mxfp8") and mx.metal.is_nax_available():
        assert dp.select_path(4) == "nax_qqmm"
        assert dp.select_path(16) == "nax_qqmm"
    else:
        assert dp.select_path(4) == "quantized_matmul"

    # M = 1: exact match against stock QuantizedLinear
    x1 = mx.random.normal((1, 1, 128), dtype=mx.float16)
    _assert_close(dp(x1), ql(x1), atol=1e-4, rtol=1e-4)

    # M = 8: hits qqmm on NAX modes, quantized_matmul on affine
    x8 = mx.random.normal((1, 8, 128), dtype=mx.float16)
    y_dp = dp(x8)
    if dp.select_path(8) == "nax_qqmm":
        y_ref = (
            mx.qqmm(x8, ql["weight"], ql["scales"], group_size=gs, bits=bits, mode=mode)
            + ql["bias"]
        )
        _assert_close(y_dp, y_ref, atol=1e-4, rtol=1e-4)
    else:
        _assert_close(y_dp, ql(x8), atol=1e-4, rtol=1e-4)


def test_upgrade_model_dual_path_in_place() -> None:
    mx.random.seed(602)
    model = _make_small_qwen3(quantized=True)
    returned = upgrade_model_dual_path(model, nax_crossover_k=4)
    assert returned is model
    assert isinstance(model.layers[0].self_attn.q_proj, DualPathQuantLinear)
    assert isinstance(model.layers[0].mlp.down_proj, DualPathQuantLinear)
    assert model.layers[0].mlp.down_proj.nax_crossover_k == 4
    toks = mx.array([[1, 2, 3]], dtype=mx.int32)
    out = model(toks)
    mx.eval(out)
    assert out.shape == (1, 3, 512)


# ---------------------------------------------------------------------------
# 3. FastMuseGlimmerModel Parity + Hidden-State Capture Tests
# ---------------------------------------------------------------------------


def _make_small_glimmer(
    *, quantized: bool = False, dtype: mx.Dtype = mx.float16, tie: bool = False
) -> stock_glimmer.Model:
    mx.random.seed(701)
    args = stock_glimmer.ModelArgs(
        hidden_size=256,
        num_hidden_layers=4,  # [sliding, sliding, sliding, full]
        intermediate_size=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        vocab_size=512,
        sliding_window=16,
        tie_word_embeddings=tie,
    )
    model = stock_glimmer.Model(args)
    # Give CenteredRMSNorm layers non-zero weights so weight-folding bugs cannot hide!
    for layer in model.layers:
        layer.input_layernorm.weight = mx.random.normal((args.hidden_size,)) * 0.15
        layer.post_attention_layernorm.weight = mx.random.normal((args.hidden_size,)) * 0.15
        layer.pre_feedforward_layernorm.weight = mx.random.normal((args.hidden_size,)) * 0.15
        layer.post_feedforward_layernorm.weight = mx.random.normal((args.hidden_size,)) * 0.15
    model.set_dtype(dtype)
    if quantized:
        nn.quantize(model, group_size=64, bits=4, mode="affine")
    mx.eval(model.parameters())
    return model


def _cosine_sim(a: mx.array, b: mx.array) -> float:
    mx.eval(a, b)
    af = np.asarray(a.astype(mx.float32)).reshape(-1)
    bf = np.asarray(b.astype(mx.float32)).reshape(-1)
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom == 0.0:
        return 1.0
    return float(np.dot(af, bf) / denom)


def test_fast_muse_glimmer_fp32_exact_parity() -> None:
    """In float32, FastMuseGlimmerModel must match stock MuseGlimmer to < 1e-5."""
    stock = _make_small_glimmer(quantized=False, dtype=mx.float32, tie=False)
    fast = optimize_muse_glimmer(stock, use_dual_path=True, use_teal=False)
    tokens = mx.array([[5, 17, 42, 99, 128, 7]], dtype=mx.int32)
    stock_cache = stock.make_cache()
    fast_cache = fast.make_cache()

    h_ref = mx.fast.rms_norm(
        stock.model.embed_tokens(tokens), None, stock.model.embed_eps
    )
    masks_ref = stock.model._masks(h_ref, stock_cache)
    ref_taps: dict[int, mx.array] = {}
    for idx, (layer, c, m) in enumerate(zip(stock.layers, stock_cache, masks_ref)):
        h_ref = layer(h_ref, m, c)
        if idx in (0, 2, 3):
            ref_taps[idx] = h_ref
    out_ref = stock.model.norm(h_ref)
    logits_ref = stock.lm_head(out_ref) * stock.args.output_multiplier
    cap = stock.args.final_logit_softcapping
    logits_ref = mx.tanh(logits_ref / cap) * cap

    logits_fast, captured = fast(tokens, cache=fast_cache, capture_layers=(0, 2, -1))
    _assert_close(logits_fast, logits_ref, atol=1e-5, rtol=1e-5)
    _assert_close(captured[0], ref_taps[0], atol=1e-5, rtol=1e-5)
    _assert_close(captured[2], ref_taps[2], atol=1e-5, rtol=1e-5)
    _assert_close(captured[-1], ref_taps[3], atol=1e-5, rtol=1e-5)

    for step_tok in (33, 210, 14):
        nxt = mx.array([[step_tok]], dtype=mx.int32)
        _assert_close(fast(nxt, cache=fast_cache), stock(nxt, cache=stock_cache), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_fast_muse_glimmer_parity_and_capture(
    quantized: bool, dtype: mx.Dtype
) -> None:
    stock = _make_small_glimmer(quantized=quantized, dtype=dtype, tie=False)
    fast = optimize_muse_glimmer(stock, use_dual_path=True, use_teal=False)
    assert isinstance(fast, FastMuseGlimmerModel)
    assert hasattr(fast.layers[0].self_attn, "qkvg_proj")
    assert hasattr(fast.layers[0].mlp, "gate_up_proj")
    if quantized:
        assert isinstance(fast.layers[0].self_attn.qkvg_proj, DualPathQuantLinear)
        assert isinstance(fast.layers[0].mlp.gate_up_proj, DualPathQuantLinear)

    # Prefill parity + capture_layers
    tokens = mx.array([[5, 17, 42, 99, 128, 7]], dtype=mx.int32)
    stock_cache = stock.make_cache()
    fast_cache = fast.make_cache()

    # Manual reference capture from stock model
    h_ref = mx.fast.rms_norm(
        stock.model.embed_tokens(tokens), None, stock.model.embed_eps
    )
    masks_ref = stock.model._masks(h_ref, stock_cache)
    ref_taps: dict[int, mx.array] = {}
    for idx, (layer, c, m) in enumerate(zip(stock.layers, stock_cache, masks_ref)):
        h_ref = layer(h_ref, m, c)
        if idx in (0, 2, 3):
            ref_taps[idx] = h_ref
    out_ref = stock.model.norm(h_ref)
    logits_ref = stock.lm_head(out_ref) * stock.args.output_multiplier
    cap = stock.args.final_logit_softcapping
    logits_ref = mx.tanh(logits_ref / cap) * cap

    logits_fast, captured = fast(
        tokens, cache=fast_cache, capture_layers=(0, 2, -1)
    )
    logit_tol = 1.5e-2 if dtype == mx.float16 else 4e-2
    hidden_tol = 3.0e-2 if dtype == mx.float16 else 0.25
    min_cos = 0.9999 if dtype == mx.float16 else 0.9995

    _assert_close(logits_fast, logits_ref, atol=logit_tol, rtol=logit_tol)
    assert set(captured.keys()) == {0, 2, -1}
    for cap_k, ref_k in ((0, 0), (2, 2), (-1, 3)):
        _assert_close(captured[cap_k], ref_taps[ref_k], atol=hidden_tol, rtol=hidden_tol)
        assert _cosine_sim(captured[cap_k], ref_taps[ref_k]) > min_cos

    # Multi-step single-token decode parity with KV cache
    for step_tok in (33, 210, 14):
        nxt = mx.array([[step_tok]], dtype=mx.int32)
        l_ref = stock(nxt, cache=stock_cache)
        l_fast = fast(nxt, cache=fast_cache)
        _assert_close(l_fast, l_ref, atol=logit_tol * 1.5, rtol=logit_tol * 1.5)


# ---------------------------------------------------------------------------
# 4. Generic Decoder Fusion (Qwen3, Llama, Qwen3.5) + HiddenStateTapModel
# ---------------------------------------------------------------------------


def _make_small_qwen3(*, quantized: bool = False) -> stock_qwen3.Model:
    mx.random.seed(801)
    args = stock_qwen3.ModelArgs(
        model_type="qwen3",
        hidden_size=256,
        num_hidden_layers=3,
        intermediate_size=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        rms_norm_eps=1e-6,
        vocab_size=512,
        max_position_embeddings=512,
        tie_word_embeddings=True,
        rope_theta=1000000.0,
    )
    model = stock_qwen3.Model(args)
    model.set_dtype(mx.float16)
    if quantized:
        nn.quantize(model, group_size=64, bits=4, mode="affine")
    mx.eval(model.parameters())
    return model


@pytest.mark.parametrize("quantized", [False, True])
def test_optimize_generic_decoder_qwen3_and_taps(quantized: bool) -> None:
    ref_model = _make_small_qwen3(quantized=quantized)
    opt_model = copy.deepcopy(ref_model)
    optimize_generic_decoder(opt_model, use_dual_path=True, use_teal=False)

    assert isinstance(opt_model.layers[0].self_attn, FusedQKVAttention)
    assert isinstance(opt_model.layers[0].mlp, FusedSwiGLUMLP)
    if quantized:
        assert isinstance(opt_model.layers[0].self_attn.qkv_proj, DualPathQuantLinear)
        assert isinstance(opt_model.layers[0].mlp.gate_up_proj, DualPathQuantLinear)

    # Non-intrusive HiddenStateTapModel check
    orig_layer_objs = list(opt_model.layers)
    tapped = HiddenStateTapModel(opt_model, tap_layers=(0, -1))

    tokens = mx.array([[11, 22, 33, 44]], dtype=mx.int32)
    ref_logits = ref_model(tokens)
    opt_logits, taps = tapped(tokens)

    # Parameter tree / layers restored cleanly after call
    assert list(opt_model.layers) == orig_layer_objs
    assert set(taps.keys()) == {0, -1}
    assert taps[0].shape == (1, 4, 256)
    assert taps[-1].shape == (1, 4, 256)
    _assert_close(opt_logits, ref_logits, atol=1e-2, rtol=1e-2)

    # KV-cached decode parity
    from mlx_lm.models.cache import KVCache

    ref_cache = [KVCache() for _ in ref_model.layers]
    opt_cache = [KVCache() for _ in opt_model.layers]
    _ = ref_model(tokens, cache=ref_cache)
    _, _ = tapped(tokens, cache=opt_cache)

    nxt = mx.array([[77]], dtype=mx.int32)
    l_ref = ref_model(nxt, cache=ref_cache)
    l_opt, nxt_taps = tapped(nxt, cache=opt_cache)
    assert nxt_taps[-1].shape == (1, 1, 256)
    _assert_close(l_opt, l_ref, atol=1.5e-2, rtol=1.5e-2)


def test_optimize_generic_decoder_llama_and_qwen35() -> None:
    # Llama with bias=False (fuses QKV + MLP)
    mx.random.seed(811)
    llama_args = stock_llama.ModelArgs(
        model_type="llama",
        hidden_size=256,
        num_hidden_layers=2,
        intermediate_size=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        vocab_size=256,
        tie_word_embeddings=True,
    )
    llama_ref = stock_llama.Model(llama_args)
    llama_ref.set_dtype(mx.float16)
    mx.eval(llama_ref.parameters())
    llama_opt = copy.deepcopy(llama_ref)
    optimize_generic_decoder(llama_opt, use_dual_path=True)
    assert isinstance(llama_opt.layers[0].self_attn, FusedQKVAttention)
    assert isinstance(llama_opt.layers[0].mlp, FusedSwiGLUMLP)

    toks = mx.array([[3, 9, 15]], dtype=mx.int32)
    _assert_close(llama_opt(toks), llama_ref(toks), atol=1e-2, rtol=1e-2)

    # Qwen3.5 hybrid (linear_attn + gated-Q self_attn)
    mx.random.seed(812)
    q35_text_args = stock_qwen3_5.TextModelArgs(
        model_type="qwen3_5_text",
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        vocab_size=256,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        full_attention_interval=4,
        tie_word_embeddings=True,
    )
    q35_ref = stock_qwen3_5.TextModel(q35_text_args)
    q35_ref.set_dtype(mx.float16)
    mx.eval(q35_ref.parameters())
    q35_opt = copy.deepcopy(q35_ref)
    optimize_generic_decoder(q35_opt, use_dual_path=True)
    # Layer 3 is full_attention -> fused gated-Q QKV; all layers have fused SwiGLU MLP
    assert isinstance(q35_opt.layers[3].self_attn, FusedQKVAttention)
    assert q35_opt.layers[3].self_attn.has_q_gate is True
    assert isinstance(q35_opt.layers[0].mlp, FusedSwiGLUMLP)
    _assert_close(q35_opt(toks), q35_ref(toks), atol=2e-2, rtol=2e-2)

    # Gemma4 GeGLU + KV-shared layers
    mx.random.seed(813)
    g4_args = stock_gemma4.ModelArgs(
        model_type="gemma4_text",
        hidden_size=128,
        num_hidden_layers=4,
        intermediate_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        global_head_dim=32,
        vocab_size=256,
        vocab_size_per_layer_input=256,
        hidden_size_per_layer_input=32,
        num_kv_shared_layers=1,
        sliding_window=16,
        sliding_window_pattern=2,
        use_double_wide_mlp=False,
        tie_word_embeddings=True,
    )
    g4_ref = stock_gemma4.Model(g4_args)
    g4_ref.set_dtype(mx.float16)
    mx.eval(g4_ref.parameters())
    g4_opt = copy.deepcopy(g4_ref)
    optimize_generic_decoder(g4_opt, use_dual_path=True)
    assert isinstance(g4_opt.layers[0].mlp, FusedGeGLUMLP)
    # Gemma4 attention returns a 3-tuple (h, shared_kv, offset), so it is preserved safely
    assert not isinstance(g4_opt.layers[0].self_attn, FusedQKVAttention)
    assert not isinstance(g4_opt.layers[3].self_attn, FusedQKVAttention)
    _assert_close(g4_opt(toks), g4_ref(toks), atol=2.5e-2, rtol=2.5e-2)


def test_local_cached_qwen3_06b_parity_if_present() -> None:
    """Optional parity check on locally cached Qwen3-0.6B (never downloads)."""
    model_dir = resolve_local_model("Qwen/Qwen3-0.6B")
    if model_dir is None or not Path(model_dir).exists():
        pytest.skip("Local Qwen3-0.6B cache not found")

    from mlx_lm.models.cache import KVCache
    from mlx_lm.utils import load_model

    ref_model, _ = load_model(model_dir, lazy=False)
    opt_model, _ = load_model(model_dir, lazy=False)
    optimize_generic_decoder(opt_model, use_dual_path=True, use_teal=False)

    assert isinstance(opt_model.layers[0].self_attn, FusedQKVAttention)
    assert isinstance(opt_model.layers[0].mlp, FusedSwiGLUMLP)

    tapped = HiddenStateTapModel(opt_model, tap_layers=(0, 13, -1))
    tokens = mx.array([[151644, 872, 198, 9707, 11, 1879, 0]], dtype=mx.int32)

    ref_cache = [KVCache() for _ in ref_model.layers]
    opt_cache = [KVCache() for _ in opt_model.layers]

    ref_logits = ref_model(tokens, cache=ref_cache)
    opt_logits, taps = tapped(tokens, cache=opt_cache)
    mx.eval(ref_logits, opt_logits, *taps.values())

    assert set(taps.keys()) == {0, 13, -1}
    assert _cosine_sim(opt_logits, ref_logits) > 0.9995

    mean_diff = float(mx.mean(mx.abs(opt_logits - ref_logits)).item())
    assert mean_diff < 0.06, f"Unexpected Qwen3-0.6B mean logit diff: {mean_diff}"

    # Greedy next-token prediction at final position must match identically,
    # and every intermediate position's argmax must be within 2 bf16 ULPs of ref max.
    ref_top1 = np.asarray(mx.argmax(ref_logits, axis=-1))
    opt_top1 = np.asarray(mx.argmax(opt_logits, axis=-1))
    assert int(opt_top1[0, -1]) == int(ref_top1[0, -1])
    for pos in range(tokens.shape[1]):
        r_max = float(mx.max(ref_logits[0, pos]).item())
        r_at_opt = float(ref_logits[0, pos, int(opt_top1[0, pos])].item())
        assert r_max - r_at_opt <= 0.15

    # Multi-step KV-cached decode parity on real Qwen3-0.6B
    next_tok = mx.array([[int(ref_top1[0, -1])]], dtype=mx.int32)
    for _ in range(3):
        rl = ref_model(next_tok, cache=ref_cache)
        ol, dtaps = tapped(next_tok, cache=opt_cache)
        mx.eval(rl, ol, *dtaps.values())
        assert _cosine_sim(ol, rl) > 0.9995
        r_id = int(mx.argmax(rl[0, -1]).item())
        o_id = int(mx.argmax(ol[0, -1]).item())
        assert float(mx.max(rl[0, -1]).item()) - float(rl[0, -1, o_id].item()) <= 0.25
        next_tok = mx.array([[r_id]], dtype=mx.int32)
