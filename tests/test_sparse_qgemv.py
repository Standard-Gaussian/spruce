"""Tests for TEAL training-free activation-sparse 4-bit quantized Metal GEMV."""

from __future__ import annotations

import time

import mlx.core as mx
import numpy as np
import pytest
from mlx import nn

from sg_infer.engine.kernels.sparse_qgemv import (
    ColumnBlockSparseQuantLinear,
    calibrate_teal_thresholds,
    measure_block_sparsity,
    repack_weights_column_blocks,
    teal_sparse_qgemv_4bit,
)
from sg_infer.engine.models.dual_path import DualPathQuantLinear


def _tol(dtype: mx.Dtype) -> tuple[float, float]:
    if dtype == mx.float32:
        return (2e-4, 2e-4)
    if dtype == mx.float16:
        return (8e-3, 8e-3)
    return (3e-2, 3e-2)  # bfloat16


def _assert_close(actual: mx.array, expected: mx.array, atol: float, rtol: float) -> None:
    mx.eval(actual, expected)
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    np.testing.assert_allclose(
        np.asarray(actual.astype(mx.float32)),
        np.asarray(expected.astype(mx.float32)),
        atol=atol,
        rtol=rtol,
    )


@pytest.mark.parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16])
@pytest.mark.parametrize("group_size", [32, 64, 128])
@pytest.mark.parametrize("shape", [(128, 256), (257, 512), (512, 1024)])
def test_teal_sparse_qgemv_tau_zero_exact_parity(
    dtype: mx.Dtype, group_size: int, shape: tuple[int, int]
) -> None:
    """At tau=0.0, teal_sparse_qgemv_4bit MUST match dense mx.quantized_matmul."""
    mx.random.seed(1001)
    n_out, k_in = shape
    w_fp = mx.random.normal((n_out, k_in), dtype=dtype) * 0.05
    w_q, scales, biases = mx.quantize(w_fp, group_size=group_size, bits=4, mode="affine")
    w_q_col, scales_col, biases_col = repack_weights_column_blocks(
        w_q, scales, biases, group_size=group_size, bits=4
    )

    x = mx.random.normal((1, 1, k_in), dtype=dtype)
    y_sparse = teal_sparse_qgemv_4bit(
        x, w_q_col, scales_col, biases_col, group_size=group_size, threshold=0.0
    )
    y_dense = mx.quantized_matmul(
        x, w_q, scales, biases, transpose=True, group_size=group_size, bits=4, mode="affine"
    )
    atol, rtol = _tol(dtype)
    _assert_close(y_sparse, y_dense, atol=atol, rtol=rtol)


@pytest.mark.parametrize("metric", ["rms", "max"])
@pytest.mark.parametrize("unroll_n", [1, 2, 4])
def test_teal_sparse_qgemv_exact_block_skipping(metric: str, unroll_n: int) -> None:
    """Sparse GEMV with threshold tau must exactly match dense GEMV on block-masked input."""
    mx.random.seed(1002)
    n_out, k_in, gs = 300, 1024, 64
    n_blocks = k_in // gs
    w_fp = mx.random.normal((n_out, k_in), dtype=mx.float16) * 0.04
    w_q, scales, biases = mx.quantize(w_fp, group_size=gs, bits=4, mode="affine")
    w_q_col, scales_col, biases_col = repack_weights_column_blocks(
        w_q, scales, biases, group_size=gs, bits=4
    )

    # Create input where half the blocks have small amplitude (~0.02) and half have ~1.0
    x_blocks = mx.random.normal((n_blocks, gs), dtype=mx.float16)
    small_mask = mx.array([i % 2 == 0 for i in range(n_blocks)])[:, None]
    x_scaled = mx.where(small_mask, x_blocks * 0.02, x_blocks * 1.5).reshape(1, 1, k_in)

    tau = 0.25
    achieved = measure_block_sparsity(x_scaled, tau, block_size=gs, metric=metric)
    assert abs(achieved - 0.50) < 1e-6

    # Reference: explicitly zero out blocks below tau and run dense quantized_matmul
    x_masked = mx.where(small_mask, mx.zeros_like(x_blocks), x_blocks * 1.5).reshape(1, 1, k_in)
    y_ref = mx.quantized_matmul(
        x_masked, w_q, scales, biases, transpose=True, group_size=gs, bits=4, mode="affine"
    )
    y_sparse = teal_sparse_qgemv_4bit(
        x_scaled,
        w_q_col,
        scales_col,
        biases_col,
        group_size=gs,
        threshold=tau,
        metric=metric,
        unroll_n=unroll_n,
    )
    _assert_close(y_sparse, y_ref, atol=8e-3, rtol=8e-3)


def test_teal_sparse_qgemv_all_zero_and_all_skipped() -> None:
    mx.random.seed(1003)
    n_out, k_in, gs = 128, 512, 64
    w_fp = mx.random.normal((n_out, k_in), dtype=mx.float16) * 0.05
    w_q, scales, biases = mx.quantize(w_fp, group_size=gs, bits=4, mode="affine")
    w_q_col, scales_col, biases_col = repack_weights_column_blocks(
        w_q, scales, biases, group_size=gs, bits=4
    )

    x_zero = mx.zeros((1, 1, k_in), dtype=mx.float16)
    y0 = teal_sparse_qgemv_4bit(x_zero, w_q_col, scales_col, biases_col, threshold=0.0)
    mx.eval(y0)
    assert float(mx.max(mx.abs(y0)).item()) == 0.0

    x_small = mx.ones((1, 1, k_in), dtype=mx.float16) * 0.1
    y_skip = teal_sparse_qgemv_4bit(x_small, w_q_col, scales_col, biases_col, threshold=10.0)
    mx.eval(y_skip)
    assert float(mx.max(mx.abs(y_skip)).item()) == 0.0


def test_teal_sparse_qgemv_multi_tile_k_gt_8192() -> None:
    """Exercise outer TILE_B=128 loop with n_blocks > 128 (K = 12288, G = 64 -> 192 blocks)."""
    mx.random.seed(1004)
    n_out, k_in, gs = 256, 12288, 64
    w_fp = mx.random.normal((n_out, k_in), dtype=mx.float16) * 0.02
    w_q, scales, biases = mx.quantize(w_fp, group_size=gs, bits=4, mode="affine")
    w_q_col, scales_col, biases_col = repack_weights_column_blocks(
        w_q, scales, biases, group_size=gs, bits=4
    )

    x = mx.random.normal((1, 1, k_in), dtype=mx.float16)
    y_sparse = teal_sparse_qgemv_4bit(x, w_q_col, scales_col, biases_col, group_size=gs, threshold=0.0)
    y_dense = mx.quantized_matmul(
        x, w_q, scales, biases, transpose=True, group_size=gs, bits=4, mode="affine"
    )
    _assert_close(y_sparse, y_dense, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("keep_dense", [True, False])
def test_column_block_sparse_quant_linear_module(keep_dense: bool) -> None:
    mx.random.seed(1005)
    lin = nn.Linear(512, 256, bias=True)
    ql = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=4, mode="affine")
    sparse_mod = ColumnBlockSparseQuantLinear.from_quantized_linear(
        ql, threshold=0.0, keep_dense=keep_dense
    )

    # Single-token decode forcing sparse kernel at tau=0.0 -> matches dense
    x1 = mx.random.normal((1, 1, 512), dtype=mx.float16)
    y_s = sparse_mod(x1, force_sparse_kernel=True)
    y_d = ql(x1)
    _assert_close(y_s, y_d, atol=8e-3, rtol=8e-3)

    # Prefill (L > 1) and batched (B > 1) fallback cleanly to dense
    x_prefill = mx.random.normal((1, 12, 512), dtype=mx.float16)
    _assert_close(sparse_mod(x_prefill), ql(x_prefill), atol=1e-4, rtol=1e-4)

    x_batch = mx.random.normal((2, 1, 512), dtype=mx.float16)
    _assert_close(sparse_mod(x_batch), ql(x_batch), atol=1e-4, rtol=1e-4)

    # Non-4bit / non-affine fallback
    ql3 = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=3, mode="affine")
    s3 = ColumnBlockSparseQuantLinear.from_quantized_linear(ql3, threshold=0.5)
    _assert_close(s3(x1), ql3(x1), atol=1e-4, rtol=1e-4)

    ql_nv = nn.QuantizedLinear.from_linear(lin, group_size=16, bits=4, mode="nvfp4")
    s_nv = ColumnBlockSparseQuantLinear.from_quantized_linear(ql_nv, threshold=0.5)
    _assert_close(s_nv(x1), ql_nv(x1), atol=1e-4, rtol=1e-4)


def test_calibrate_teal_thresholds_accuracy() -> None:
    mx.random.seed(1006)
    # Two layers with different activation scales
    act_l0 = mx.random.normal((64, 1024), dtype=mx.float16) * 0.5
    act_l1 = mx.random.normal((64, 1024), dtype=mx.float16) * 2.5

    # List API
    taus_list = calibrate_teal_thresholds([act_l0, act_l1], target_sparsity=0.45, block_size=64)
    assert isinstance(taus_list, list) and len(taus_list) == 2
    assert taus_list[1] > taus_list[0] * 3.0

    sp0 = measure_block_sparsity(act_l0, taus_list[0], block_size=64)
    sp1 = measure_block_sparsity(act_l1, taus_list[1], block_size=64)
    assert abs(sp0 - 0.45) < 0.02
    assert abs(sp1 - 0.45) < 0.02

    # Dict API with multiple batches per layer
    taus_dict = calibrate_teal_thresholds(
        {"layer0": [act_l0[:32], act_l0[32:]], "layer1": act_l1},
        target_sparsity=0.60,
        block_size=64,
        metric="max",
    )
    assert isinstance(taus_dict, dict)
    sp_d0 = measure_block_sparsity(act_l0, taus_dict["layer0"], block_size=64, metric="max")
    sp_d1 = measure_block_sparsity(act_l1, taus_dict["layer1"], block_size=64, metric="max")
    assert abs(sp_d0 - 0.60) < 0.02
    assert abs(sp_d1 - 0.60) < 0.02


def test_dual_path_with_teal_dispatch() -> None:
    mx.random.seed(1007)
    lin = nn.Linear(512, 256, bias=False)
    ql = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=4, mode="affine")
    dp = DualPathQuantLinear.from_quantized_linear(
        ql, use_teal=True, teal_threshold=0.5
    )

    assert dp.select_path(1) == "teal_sparse"
    assert dp.select_path(2) == "quantized_matmul"
    assert dp.select_path(16) == "quantized_matmul"

    # Zero threshold disables sparse path cleanly
    dp.set_teal_threshold(0.0)
    assert dp.select_path(1) == "quantized_matmul"


def test_teal_sparse_qgemv_beats_dense_at_50pct_sparsity() -> None:
    """Verify real DRAM bandwidth savings on Muse Glimmer MLP shape (6656 x 19968)."""
    mx.random.seed(1008)
    k_in, n_out, gs = 6656, 19968, 64
    w_fp = mx.random.normal((n_out, k_in), dtype=mx.float16) * 0.02
    w_q, scales, biases = mx.quantize(w_fp, group_size=gs, bits=4, mode="affine")
    w_q_col, scales_col, biases_col = repack_weights_column_blocks(
        w_q, scales, biases, group_size=gs, bits=4
    )
    mx.eval(w_q, scales, biases, w_q_col, scales_col, biases_col)
    del w_fp

    # 50% sparse activation blocks
    n_blocks = k_in // gs
    x_blk = mx.random.normal((n_blocks, gs), dtype=mx.float16)
    mask = mx.array([i % 2 == 0 for i in range(n_blocks)])[:, None]
    x = mx.where(mask, x_blk * 0.01, x_blk * 1.5).reshape(1, 1, k_in)
    mx.eval(x)

    def _bench(fn, warmup: int = 8, iters: int = 30) -> float:
        for _ in range(warmup):
            mx.eval(fn())
        mx.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            mx.eval(fn())
        mx.synchronize()
        return (time.perf_counter() - t0) / iters * 1000.0

    dense_ms = _bench(
        lambda: mx.quantized_matmul(
            x, w_q, scales, biases, transpose=True, group_size=gs, bits=4, mode="affine"
        )
    )
    sparse_ms = _bench(
        lambda: teal_sparse_qgemv_4bit(
            x, w_q_col, scales_col, biases_col, group_size=gs, threshold=0.25
        )
    )
    assert sparse_ms < dense_ms, (
        f"Expected TEAL 50%-sparse GEMV ({sparse_ms:.3f} ms) to beat dense ({dense_ms:.3f} ms)"
    )
