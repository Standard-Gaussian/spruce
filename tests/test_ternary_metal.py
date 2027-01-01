"""Comprehensive tests for Apple Silicon Metal 4 Ternary (TQ1_0 & TQ2_0) + Hadamard Engine."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from mlx import nn

from sg_infer.engine.kernels.ternary_qgemv import (
    QK_K,
    TQ1_0_BLOCK_BYTES,
    TQ1_0_BPW,
    TQ2_0_BLOCK_BYTES,
    TQ2_0_BPW,
    TernaryLinear,
    apply_hadamard_explicit_post,
    apply_hadamard_rotation,
    convert_tq1_0_to_tq2_0,
    dense_sylvester_hadamard,
    dequantize_tq1_0_metal,
    dequantize_tq2_0_metal,
    largest_power_of_two_divisor,
    metal_tq1_0_gemm_m16,
    metal_tq1_0_gemv,
    metal_tq2_0_gemm_m16,
    metal_tq2_0_gemv,
    pack_tq1_0_trits,
    pack_tq2_0_trits,
    quantize_tq1_0,
    quantize_tq2_0,
    unpack_tq1_0,
    unpack_tq1_0_trits_and_scales,
    unpack_tq2_0,
    unpack_tq2_0_trits_and_scales,
)
from sg_infer.engine.quant.gguf_ternary_loader import (
    GGML_TYPE_TQ1_0,
    GGUFTernaryReader,
    write_minimal_tq1_0_gguf,
)

LOYAL_6GB_PATH = Path.home() / ".cache" / "sg-infer" / "models" / "LoyalAI--loyal-6gb" / "loyal-6gb.gguf"


# ---------------------------------------------------------------------------
# 1. Exact TQ1_0 & TQ2_0 Pack / Unpack Roundtrips
# ---------------------------------------------------------------------------


def test_tq1_0_exhaustive_all_243_5trit_and_81_4trit_combinations() -> None:
    """Exhaustively verify every single base-3 byte code in qs[0..47] and qh[0..3]."""
    # Construct 243 blocks so all 243 5-trit tuples appear in qs[0..31] & qs[32..47]
    # and all 81 4-trit tuples appear in qh[0..3].
    trits = np.zeros((243, QK_K), dtype=np.int8)
    for q in range(243):
        t5 = np.array([((q // (3 ** (4 - n))) % 3) - 1 for n in range(5)], dtype=np.int8)
        for n in range(5):
            trits[q, n * 32 : (n + 1) * 32] = t5[n]
            trits[q, 160 + n * 16 : 160 + (n + 1) * 16] = t5[n]
        q4 = q % 81
        t4 = np.array([((q4 // (3 ** (3 - n))) % 3) - 1 for n in range(4)], dtype=np.int8)
        for n in range(4):
            trits[q, 240 + n * 4 : 240 + (n + 1) * 4] = t4[n]

    scales = np.linspace(0.01, 1.5, 243, dtype=np.float16).reshape(243, 1)
    packed = pack_tq1_0_trits(trits, scales)
    mx.eval(packed)
    assert packed.shape == (243, 1, TQ1_0_BLOCK_BYTES)
    assert packed.dtype == mx.uint8
    assert TQ1_0_BPW == pytest.approx(1.6875)

    dec_trits, dec_scales = unpack_tq1_0_trits_and_scales(packed)
    np.testing.assert_array_equal(dec_trits, trits)
    np.testing.assert_array_equal(dec_scales, scales)

    # Verify GPU dequantize matches CPU unpack bit-for-bit!
    w_cpu = unpack_tq1_0(packed, mx.float32)
    w_gpu = dequantize_tq1_0_metal(packed, mx.float32)
    mx.eval(w_cpu, w_gpu)
    np.testing.assert_array_equal(np.asarray(w_cpu), np.asarray(w_gpu))


def test_tq2_0_roundtrip_and_tq1_conversion() -> None:
    """Verify exact TQ2_0 pack/unpack, GPU dequant, and lossless TQ1_0 -> TQ2_0 conversion."""
    rng = np.random.default_rng(123)
    trits = rng.integers(-1, 2, size=(64, 1024), dtype=np.int8)
    scales = rng.uniform(0.005, 0.25, size=(64, 4)).astype(np.float16)

    blk1 = pack_tq1_0_trits(trits, scales)
    blk2 = pack_tq2_0_trits(trits, scales)
    blk2_conv = convert_tq1_0_to_tq2_0(blk1)
    mx.eval(blk1, blk2, blk2_conv)

    assert blk2.shape == (64, 4, TQ2_0_BLOCK_BYTES)
    assert TQ2_0_BPW == pytest.approx(2.0625)
    np.testing.assert_array_equal(np.asarray(blk2), np.asarray(blk2_conv))

    dec_t2, dec_s2 = unpack_tq2_0_trits_and_scales(blk2)
    np.testing.assert_array_equal(dec_t2, trits)
    np.testing.assert_array_equal(dec_s2, scales)

    w_cpu2 = unpack_tq2_0(blk2, mx.float32)
    w_gpu2 = dequantize_tq2_0_metal(blk2, mx.float32)
    mx.eval(w_cpu2, w_gpu2)
    np.testing.assert_array_equal(np.asarray(w_cpu2), np.asarray(w_gpu2))


def test_quantize_tq1_0_and_tq2_0_exact_on_ternary_inputs_and_zero_blocks() -> None:
    """Quantizing already-ternary weights (and all-zero blocks) recovers exact values."""
    rng = np.random.default_rng(77)
    trits = rng.integers(-1, 2, size=(16, 512), dtype=np.int8)
    scales = np.array([[0.125, 0.0]] * 8 + [[0.0625, 0.25]] * 8, dtype=np.float16)
    w_exact = (
        trits.reshape(16, 2, QK_K).astype(np.float32)
        * scales.astype(np.float32)[..., None]
    ).reshape(16, 512)

    b1 = quantize_tq1_0(w_exact, scale_mode="absmax")
    b2 = quantize_tq2_0(w_exact, scale_mode="absmax")
    u1 = unpack_tq1_0(b1, mx.float32)
    u2 = unpack_tq2_0(b2, mx.float32)
    mx.eval(u1, u2)
    np.testing.assert_allclose(np.asarray(u1), w_exact, atol=1e-6, rtol=0.0)
    np.testing.assert_allclose(np.asarray(u2), w_exact, atol=1e-6, rtol=0.0)


# ---------------------------------------------------------------------------
# 2. Metal TQ1_0 & TQ2_0 GEMV (M = 1..4) & Metal 4 NAX GEMM (M = 8..32) Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16])
@pytest.mark.parametrize("m_tokens", [1, 2, 4])
@pytest.mark.parametrize("shape", [(13, 256), (128, 512), (257, 1024)])
def test_metal_tq1_0_and_tq2_0_gemv_parity(
    dtype: mx.Dtype, m_tokens: int, shape: tuple[int, int]
) -> None:
    """Verify M=1..4 Metal TQ1_0 & TQ2_0 GEMV against exact FP32 reference."""
    rng = np.random.default_rng(2025 + m_tokens)
    n_out, k_in = shape
    trits = rng.integers(-1, 2, size=(n_out, k_in), dtype=np.int8)
    scales = rng.uniform(0.005, 0.03, size=(n_out, k_in // QK_K)).astype(np.float16)

    w_tq1 = pack_tq1_0_trits(trits, scales)
    w_tq2 = pack_tq2_0_trits(trits, scales)
    w_ref = unpack_tq1_0(w_tq1, mx.float32)

    x_np = rng.standard_normal((m_tokens, k_in)).astype(np.float32) * 0.5
    x = mx.array(x_np, dtype=mx.float32).astype(dtype)
    y_ref = x.astype(mx.float32) @ w_ref.T

    y_tq1 = metal_tq1_0_gemv(x, w_tq1)
    y_tq2 = metal_tq2_0_gemv(x, w_tq2)
    mx.eval(y_ref, y_tq1, y_tq2)

    assert y_tq1.shape == (m_tokens, n_out) and y_tq1.dtype == dtype
    assert y_tq2.shape == (m_tokens, n_out) and y_tq2.dtype == dtype

    atol = 5e-4 if dtype == mx.float32 else (1e-3 if dtype == mx.float16 else 5e-3)
    np.testing.assert_allclose(np.asarray(y_tq1.astype(mx.float32)), np.asarray(y_ref), atol=atol, rtol=1e-3)
    np.testing.assert_allclose(np.asarray(y_tq2.astype(mx.float32)), np.asarray(y_ref), atol=atol, rtol=1e-3)


@pytest.mark.parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16])
@pytest.mark.parametrize("m_tokens", [8, 13, 16, 20])
@pytest.mark.parametrize("shape", [(100, 512), (257, 1024)])
def test_metal_tq1_0_and_tq2_0_gemm_m16_parity(
    dtype: mx.Dtype, m_tokens: int, shape: tuple[int, int]
) -> None:
    """Verify M=8..20 Metal 4 NAX TQ1_0 & TQ2_0 GEMM against exact FP32 reference."""
    rng = np.random.default_rng(3030 + m_tokens)
    n_out, k_in = shape
    trits = rng.integers(-1, 2, size=(n_out, k_in), dtype=np.int8)
    scales = rng.uniform(0.005, 0.03, size=(n_out, k_in // QK_K)).astype(np.float16)

    w_tq1 = pack_tq1_0_trits(trits, scales)
    w_tq2 = pack_tq2_0_trits(trits, scales)
    w_ref = unpack_tq1_0(w_tq1, mx.float32)

    x_np = rng.standard_normal((m_tokens, k_in)).astype(np.float32) * 0.5
    x = mx.array(x_np, dtype=mx.float32).astype(dtype)
    y_ref = x.astype(mx.float32) @ w_ref.T

    y_tq1 = metal_tq1_0_gemm_m16(x, w_tq1)
    y_tq2 = metal_tq2_0_gemm_m16(x, w_tq2)
    mx.eval(y_ref, y_tq1, y_tq2)

    assert y_tq1.shape == (m_tokens, n_out) and y_tq1.dtype == dtype
    assert y_tq2.shape == (m_tokens, n_out) and y_tq2.dtype == dtype

    atol = 5e-4 if dtype == mx.float32 else (1e-3 if dtype == mx.float16 else 5e-3)
    np.testing.assert_allclose(np.asarray(y_tq1.astype(mx.float32)), np.asarray(y_ref), atol=atol, rtol=1e-3)
    np.testing.assert_allclose(np.asarray(y_tq2.astype(mx.float32)), np.asarray(y_ref), atol=atol, rtol=1e-3)


# ---------------------------------------------------------------------------
# 3. Normalized Signed Sylvester Walsh-Hadamard Fusion (`explicit-post`, etc.)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("block_size", [32, 64, 128, 256, 512, 1024, 2048])
@pytest.mark.parametrize("sign_mode", ["explicit-post", "explicit", "identity"])
def test_hadamard_rotation_exact_vs_dense_sylvester(
    block_size: int, sign_mode: str
) -> None:
    """Verify Metal FWHT + sign fusion matches exact dense Sylvester matrix H_B / sqrt(B)."""
    rng = np.random.default_rng(4040 + block_size)
    n_blocks = 2 if block_size <= 1024 else 1
    k_dim = n_blocks * block_size
    x_np = rng.standard_normal((3, k_dim)).astype(np.float32)
    signs_np = rng.choice([-1.0, 1.0], size=(k_dim,)).astype(np.float32)

    h_mat = dense_sylvester_hadamard(block_size, normalized=True).astype(np.float32)
    # Orthogonality sanity check on H
    if block_size <= 256:
        np.testing.assert_allclose(h_mat @ h_mat.T, np.eye(block_size), atol=1e-5)

    x_blk = x_np.reshape(3, n_blocks, block_size)
    s_blk = signs_np.reshape(1, n_blocks, block_size)
    if sign_mode == "explicit-post":
        y_ref = ((x_blk @ h_mat) * s_blk).reshape(3, k_dim)
    elif sign_mode == "explicit":
        y_ref = ((x_blk * s_blk) @ h_mat).reshape(3, k_dim)
    else:
        y_ref = (x_blk @ h_mat).reshape(3, k_dim)

    y_gpu = apply_hadamard_rotation(
        mx.array(x_np),
        signs=None if sign_mode == "identity" else mx.array(signs_np),
        block_size=block_size,
        sign_mode=sign_mode,  # type: ignore[arg-type]
    )
    mx.eval(y_gpu)
    np.testing.assert_allclose(np.asarray(y_gpu), y_ref, atol=2e-5, rtol=1e-5)


def test_hadamard_explicit_post_orthogonal_invariance_qwen_width() -> None:
    """Verify exact LoyalAI identity: (W @ H @ D) @ (D @ H @ x) == W @ x on K=5120, B=1024."""
    assert largest_power_of_two_divisor(5120) == 1024
    assert largest_power_of_two_divisor(17408) == 1024

    rng = np.random.default_rng(5050)
    n_out, k_in = 64, 5120
    w = mx.array(rng.standard_normal((n_out, k_in)).astype(np.float32))
    x = mx.array(rng.standard_normal((4, k_in)).astype(np.float32))
    signs = mx.array(rng.choice([-1.0, 1.0], size=(k_in,)).astype(np.float32))

    # Fold W_f = W @ H @ D (row-wise D*(H*w_i)), rotate x_rot = D*(H*x)
    w_f = apply_hadamard_explicit_post(w, signs, block_size=1024)
    x_rot = apply_hadamard_explicit_post(x, signs, block_size=1024)
    y_plain = x @ w.T
    y_rot = x_rot @ w_f.T
    mx.eval(y_plain, y_rot)
    np.testing.assert_allclose(np.asarray(y_rot), np.asarray(y_plain), atol=2e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# 4. Drop-In `TernaryLinear` Module (TQ1_0 & TQ2_0 + Optional Hadamard)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["tq1_0", "tq2_0"])
@pytest.mark.parametrize("use_hadamard", [False, True])
def test_ternary_linear_module_decode_and_verify(fmt: str, use_hadamard: bool) -> None:
    """Verify TernaryLinear matches dequantized matmul for both M=1 decode and M=16 verify."""
    rng = np.random.default_rng(6060)
    k_in, n_out = 1024, 256
    lin = nn.Linear(k_in, n_out, bias=True)
    mx.eval(lin.parameters())

    signs = (
        mx.array(rng.choice([-1.0, 1.0], size=(k_in,)).astype(np.float32))
        if use_hadamard
        else None
    )
    mod = TernaryLinear.from_linear(
        lin,
        fmt=fmt,  # type: ignore[arg-type]
        hadamard_signs=signs,
        hadamard_block_size=1024 if use_hadamard else None,
        hadamard_sign_mode="explicit-post",
        use_hadamard=use_hadamard,
        fold_hadamard_into_weight=use_hadamard,
    )
    w_deq = mod.dequantize(mx.float32)

    for shape in [(1, 1, k_in), (1, 16, k_in), (2, 8, k_in)]:
        x = mx.array(rng.standard_normal(shape).astype(np.float32)).astype(mx.float16)
        y_mod = mod(x)
        x_ref = (
            apply_hadamard_explicit_post(x, signs, block_size=1024)
            if use_hadamard and signs is not None
            else x
        )
        y_ref = x_ref.astype(mx.float32) @ w_deq.T + lin["bias"].astype(mx.float32)
        mx.eval(y_mod, y_ref)
        assert y_mod.shape == (*shape[:-1], n_out)
        assert y_mod.dtype == mx.float16
        np.testing.assert_allclose(
            np.asarray(y_mod.astype(mx.float32)),
            np.asarray(y_ref),
            atol=3e-3,
            rtol=2e-3,
        )


# ---------------------------------------------------------------------------
# 5. Pure-Python/NumPy GGUF v3 Reader + Real `loyal-6gb.gguf` Verification
# ---------------------------------------------------------------------------


def test_gguf_ternary_reader_synthetic_roundtrip(tmp_path: Path) -> None:
    """Write a synthetic GGUF v3 file with TQ1_0 + prism.hadamard metadata and read it back."""
    rng = np.random.default_rng(7070)
    n_out, k_in = 128, 1024
    trits = rng.integers(-1, 2, size=(n_out, k_in), dtype=np.int8)
    scales = rng.uniform(0.01, 0.05, size=(n_out, k_in // QK_K)).astype(np.float16)
    blocks = pack_tq1_0_trits(trits, scales)
    mx.eval(blocks)
    signs = rng.choice([-1, 1], size=(k_in,)).astype(np.int32)

    gguf_path = write_minimal_tq1_0_gguf(
        tmp_path / "synthetic_tq1.gguf",
        {"blk.0.ffn_gate.weight": ((n_out, k_in), np.asarray(blocks, dtype=np.uint8))},
        metadata={
            "general.architecture": "qwen35",
            "general.name": "synthetic-ternary-test",
            "prism.hadamard.transform": "normalized-sylvester-walsh-hadamard",
            "prism.hadamard.axis": "input-last-dimension",
            "prism.hadamard.sign_mode": "explicit-post",
            "prism.hadamard.block_size": 1024,
            "prism.hadamard.weight_names": ["blk.0.ffn_gate.weight"],
            "prism.hadamard.sign_widths": np.array([k_in], dtype=np.int32),
            "prism.hadamard.sign_values": signs,
        },
    )

    with GGUFTernaryReader(gguf_path) as reader:
        assert reader.version == 3
        assert reader.tensor_count == 1
        assert reader.hadamard.present is True
        assert reader.hadamard.sign_mode == "explicit-post"
        assert reader.hadamard.block_size == 1024
        np.testing.assert_array_equal(reader.hadamard.sign_for_dim(k_in), signs.astype(np.int8))

        info = reader.tensors["blk.0.ffn_gate.weight"]
        assert info.ggml_type == GGML_TYPE_TQ1_0
        assert info.shape == (n_out, k_in)
        assert info.nbytes == n_out * (k_in // QK_K) * TQ1_0_BLOCK_BYTES

        layer = reader.load_ternary_linear("blk.0.ffn_gate.weight", apply_hadamard=True)
        x = mx.array(rng.standard_normal((16, k_in)).astype(np.float32))
        y_layer = layer(x)
        x_rot = apply_hadamard_explicit_post(x, mx.array(signs.astype(np.float32)), block_size=1024)
        y_ref = x_rot @ unpack_tq1_0(blocks, mx.float32).T
        mx.eval(y_layer, y_ref)
        np.testing.assert_allclose(np.asarray(y_layer), np.asarray(y_ref), atol=1e-3, rtol=1e-3)


@pytest.mark.skipif(not LOYAL_6GB_PATH.is_file(), reason="loyal-6gb.gguf not staged locally")
def test_real_loyal_6gb_gguf_inspection_and_metal_parity() -> None:
    """Verify zero-copy GGUF load and exact Metal M=1 & M=16 parity on real LoyalAI/loyal-6gb!"""
    with GGUFTernaryReader(LOYAL_6GB_PATH) as reader:
        summary = reader.summary()
        assert summary["gguf_version"] == 3
        assert summary["architecture"] == "qwen35"
        assert summary["tensor_count"] == 851
        assert summary["vocab_size"] == 248320
        assert summary["dtype_breakdown"]["TQ1_0"]["tensor_count"] == 400
        assert summary["dtype_breakdown"]["TQ1_0"]["effective_bpw"] == pytest.approx(1.6875)
        assert reader.hadamard.present is True
        assert reader.hadamard.sign_mode == "explicit-post"
        assert reader.hadamard.block_size == 1024
        assert sorted(reader.hadamard.signs_by_width.keys()) == [5120, 6144, 17408]

        # Test real (17408, 5120) gate proj AND real (5120, 17408) down proj slices
        rng = np.random.default_rng(8080)
        for tensor_name in ["blk.0.ffn_gate.weight", "blk.0.ffn_down.weight"]:
            blocks = reader.load_tq1_0_blocks(tensor_name)
            n_out, n_blk, _ = blocks.shape
            k_in = n_blk * QK_K
            sub_blocks = blocks[:256]  # 256 real output rows across full K (5120 or 17408)
            w_ref = unpack_tq1_0(sub_blocks, mx.float32)
            signs = mx.array(reader.hadamard.sign_for_dim(k_in).astype(np.float32))

            # M=1 decode parity (FP32 and FP16) + M=16 spec verify parity with explicit-post Hadamard!
            for m_tok in [1, 16]:
                x_f32 = mx.array(rng.standard_normal((m_tok, k_in)).astype(np.float32)) * 0.25
                x_rot = apply_hadamard_explicit_post(x_f32, signs, block_size=1024)
                y_ref = x_rot @ w_ref.T

                y_gpu_f32 = (
                    metal_tq1_0_gemv(x_rot, sub_blocks)
                    if m_tok == 1
                    else metal_tq1_0_gemm_m16(x_rot, sub_blocks)
                )
                y_gpu_f16 = (
                    metal_tq1_0_gemv(x_rot.astype(mx.float16), sub_blocks)
                    if m_tok == 1
                    else metal_tq1_0_gemm_m16(x_rot.astype(mx.float16), sub_blocks)
                )
                mx.eval(y_ref, y_gpu_f32, y_gpu_f16)
                atol_f32 = 1e-4 if m_tok == 1 else 5e-4
                np.testing.assert_allclose(
                    np.asarray(y_gpu_f32), np.asarray(y_ref), atol=atol_f32, rtol=1e-3
                )
                np.testing.assert_allclose(
                    np.asarray(y_gpu_f16.astype(mx.float32)),
                    np.asarray(y_ref),
                    atol=1e-3,
                    rtol=1e-3,
                )
