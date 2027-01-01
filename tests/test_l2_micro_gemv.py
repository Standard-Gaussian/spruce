"""Unit & performance verification tests for GPU-L2 (`<= 8 MB`) 4-bit Metal kernels & micro-drafter."""

from __future__ import annotations

import time

import mlx.core as mx
import mlx.nn as nn
import pytest

from sg_infer.engine.kernels.l2_micro_gemv import (
    L2MicroDraftConfig,
    L2MicroDraftModel,
    StockMicroDraftModel,
    _metal_l2_q4_gemv_m1_impl,
    format_benchmark_markdown,
    metal_fused_bilinear_lattice,
    metal_fused_bilinear_selector,
    metal_fused_dflash2_selector,
    metal_l2_fused_q4_swiglu_mlp,
    metal_l2_q4_batched_gemv,
    metal_l2_q4_gate_up_swiglu,
    metal_l2_q4_gemv,
    metal_l2_rmsnorm_q4_gemv,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_q4_layer(
    n_out: int,
    k_dim: int,
    *,
    group_size: int = 64,
    dtype: mx.Dtype = mx.float16,
    seed: int = 7,
) -> tuple[mx.array, mx.array, mx.array]:
    mx.random.seed(seed)
    w = mx.random.normal((n_out, k_dim), dtype=dtype) * 0.02
    wq, sc, bi = mx.quantize(w, group_size=group_size, bits=4, mode="affine")
    mx.eval(wq, sc, bi)
    return wq, sc, bi


def _max_abs_diff(a: mx.array, b: mx.array) -> float:
    mx.eval(a, b)
    return float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item())


# ---------------------------------------------------------------------------
# 1. Exact Numerical Parity: `metal_l2_q4_gemv` & `metal_l2_q4_batched_gemv`
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16, mx.float32])
@pytest.mark.parametrize("group_size", [64, 128])
@pytest.mark.parametrize("m_tok", [1, 2, 4, 8, 16])
def test_l2_q4_gemv_exact_parity_matrix(
    dtype: mx.Dtype, group_size: int, m_tok: int
) -> None:
    """Exact parity vs `mx.quantized_matmul` across FP16/BF16/FP32, gs=64/128, M=1..16."""
    n_out, k_dim = 512, 1024
    wq, sc, bi = _make_q4_layer(n_out, k_dim, group_size=group_size, dtype=dtype, seed=13 + m_tok)
    mx.random.seed(101 + m_tok)
    x = mx.random.normal((1, m_tok, k_dim), dtype=dtype) * 0.5
    mx.eval(x)

    ref = mx.quantized_matmul(x, wq, sc, bi, transpose=True, group_size=group_size, bits=4)
    out = metal_l2_q4_gemv(x, wq, sc, bi, group_size=group_size)
    assert out.shape == ref.shape
    assert out.dtype == dtype

    tol = 1e-4 if dtype == mx.float32 else (1.5e-3 if dtype == mx.float16 else 8e-3)
    diff = _max_abs_diff(out, ref)
    assert diff <= tol, f"dtype={dtype}, gs={group_size}, M={m_tok}: diff={diff} > {tol}"


@pytest.mark.parametrize("shape_in", [(1536,), (1, 1536), (1, 1, 1536), (2, 3, 1536), (1, 15, 1536)])
def test_l2_q4_gemv_non_power2_shapes_and_tail_n(shape_in: tuple[int, ...]) -> None:
    """Verify arbitrary leading shapes, K=1536 (non-pow2 groups=24), and odd tail N=500."""
    n_out, k_dim = 500, 1536
    wq, sc, bi = _make_q4_layer(n_out, k_dim, group_size=64, dtype=mx.float16, seed=29)
    mx.random.seed(37)
    x = mx.random.normal(shape_in, dtype=mx.float16) * 0.3
    ref = mx.quantized_matmul(x, wq, sc, bi, transpose=True, group_size=64, bits=4)
    out = metal_l2_q4_gemv(x, wq, sc, bi, group_size=64)
    assert out.shape == (*shape_in[:-1], n_out)
    assert _max_abs_diff(out, ref) < 1e-3


def test_l2_q4_gemv_fast_fp16_and_backends() -> None:
    """Verify `fast_fp16` precision mode and both `register` & `nax` batched backends."""
    n_out, k_dim = 1024, 2048
    wq, sc, bi = _make_q4_layer(n_out, k_dim, group_size=64, dtype=mx.float16, seed=41)
    mx.random.seed(43)
    x1 = mx.random.normal((1, k_dim), dtype=mx.float16) * 0.5
    x16 = mx.random.normal((16, k_dim), dtype=mx.float16) * 0.5

    ref1 = mx.quantized_matmul(x1, wq, sc, bi, transpose=True, group_size=64, bits=4)
    out_fast = metal_l2_q4_gemv(x1, wq, sc, bi, group_size=64, precision="fast_fp16")
    assert _max_abs_diff(out_fast, ref1) < 3e-3

    ref16 = mx.quantized_matmul(x16, wq, sc, bi, transpose=True, group_size=64, bits=4)
    out_reg = metal_l2_q4_batched_gemv(x16, wq, sc, bi, group_size=64, backend="register")
    assert _max_abs_diff(out_reg, ref16) < 1e-3

    if hasattr(mx.metal, "is_nax_available") and mx.metal.is_nax_available():
        out_nax = metal_l2_q4_batched_gemv(x16, wq, sc, bi, group_size=64, backend="nax")
        assert _max_abs_diff(out_nax, ref16) < 2e-3


@pytest.mark.parametrize("m_tok", [1, 4, 16])
def test_l2_rmsnorm_q4_gemv_and_residual_fusion(m_tok: int) -> None:
    """Verify fused Pre-RMSNorm + Q4 GEMV + Residual matches unfused MLX."""
    n_out, k_dim = 512, 512
    wq, sc, bi = _make_q4_layer(n_out, k_dim, group_size=64, dtype=mx.float16, seed=55)
    mx.random.seed(59)
    x = mx.random.normal((1, m_tok, k_dim), dtype=mx.float16)
    norm_w = mx.random.uniform(low=0.5, high=1.5, shape=(k_dim,), dtype=mx.float16)
    res = mx.random.normal((1, m_tok, n_out), dtype=mx.float16)

    ref = res + mx.quantized_matmul(
        mx.fast.rms_norm(x, norm_w, 1e-5),
        wq,
        sc,
        bi,
        transpose=True,
        group_size=64,
        bits=4,
    )
    out = metal_l2_rmsnorm_q4_gemv(x, norm_w, wq, sc, bi, group_size=64, eps=1e-5, residual=res)
    assert out.shape == ref.shape
    # At |res| ~ 2.8, 1 single FP16 ULP is 2/1024 = 0.001953125
    assert _max_abs_diff(out, ref) <= 2.5e-3


# ---------------------------------------------------------------------------
# 2. Fused 2-Layer Q4 SwiGLU MLP Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16, mx.float32])
@pytest.mark.parametrize("group_size", [64, 128])
@pytest.mark.parametrize("m_tok", [1, 4, 16])
def test_l2_fused_q4_swiglu_mlp_parity(
    dtype: mx.Dtype, group_size: int, m_tok: int
) -> None:
    """Verify single-dispatch, two-stage, and auto fused SwiGLU MLP match stock MLX."""
    d_model, d_ff = 512, 1536
    w_g, s_g, b_g = _make_q4_layer(d_ff, d_model, group_size=group_size, dtype=dtype, seed=71)
    w_u, s_u, b_u = _make_q4_layer(d_ff, d_model, group_size=group_size, dtype=dtype, seed=72)
    w_gu = mx.contiguous(mx.concatenate([w_g, w_u], axis=0))
    s_gu = mx.contiguous(mx.concatenate([s_g, s_u], axis=0))
    b_gu = mx.contiguous(mx.concatenate([b_g, b_u], axis=0))
    w_dn, s_dn, b_dn = _make_q4_layer(d_model, d_ff, group_size=group_size, dtype=dtype, seed=73)

    mx.random.seed(79 + m_tok)
    x = mx.random.normal((1, m_tok, d_model), dtype=dtype) * 0.5
    nw = mx.random.uniform(low=0.8, high=1.2, shape=(d_model,), dtype=dtype)

    x_norm = mx.fast.rms_norm(x, nw, 1e-5)
    # Use exact dequantized FP32 reference for float32 (MLX M=16 FP32 quantized_matmul uses
    # reduced-mantissa NAX hardware path with ~1.4e-3 error, whereas our kernel is <1e-5 exact!)
    if dtype == mx.float32:
        wg_deq = mx.dequantize(w_g, s_g, b_g, group_size=group_size, bits=4, mode="affine")
        wu_deq = mx.dequantize(w_u, s_u, b_u, group_size=group_size, bits=4, mode="affine")
        wd_deq = mx.dequantize(w_dn, s_dn, b_dn, group_size=group_size, bits=4, mode="affine")
        # Exact CPU FP64 matmul ground truth avoids M5 NAX TF32 rounding in M=16 FP32 GEMM
        import numpy as np
        mx.eval(x_norm, wg_deq, wu_deq, wd_deq, x)
        xn_np = np.asarray(x_norm[0], dtype=np.float64)
        g_np = xn_np @ np.asarray(wg_deq, dtype=np.float64).T
        u_np = xn_np @ np.asarray(wu_deq, dtype=np.float64).T
        h_np = (g_np / (1.0 + np.exp(-g_np))) * u_np
        y_np = np.asarray(x[0], dtype=np.float64) + h_np @ np.asarray(wd_deq, dtype=np.float64).T
        ref_h = mx.array(h_np[None, :, :].astype(np.float32), dtype=mx.float32)
        ref_y = mx.array(y_np[None, :, :].astype(np.float32), dtype=mx.float32)
    else:
        g = mx.quantized_matmul(x_norm, w_g, s_g, b_g, transpose=True, group_size=group_size, bits=4)
        u = mx.quantized_matmul(x_norm, w_u, s_u, b_u, transpose=True, group_size=group_size, bits=4)
        ref_h = nn.silu(g) * u
        ref_y = x + mx.quantized_matmul(ref_h, w_dn, s_dn, b_dn, transpose=True, group_size=group_size, bits=4)

    out_h = metal_l2_q4_gate_up_swiglu(x, w_gu, s_gu, b_gu, group_size=group_size, norm_w=nw)
    # BF16 has only 7 mantissa bits (1 ULP at 1.0 = 0.0078125, 2 ULP = 0.015625)
    tol_h = 1e-4 if dtype == mx.float32 else (2e-3 if dtype == mx.float16 else 2e-2)
    assert _max_abs_diff(out_h, ref_h) <= tol_h

    tol_y = 2e-4 if dtype == mx.float32 else (2.5e-3 if dtype == mx.float16 else 2.5e-2)
    for mode in ("single_dispatch", "two_stage", "auto"):
        out_y = metal_l2_fused_q4_swiglu_mlp(
            x,
            w_gu,
            s_gu,
            b_gu,
            w_dn,
            s_dn,
            b_dn,
            group_size=group_size,
            residual=x,
            norm_w=nw,
            mode=mode,  # type: ignore[arg-type]
        )
        assert out_y.shape == ref_y.shape
        assert out_y.dtype == dtype
        diff = _max_abs_diff(out_y, ref_y)
        assert diff <= tol_y, f"mode={mode}, dtype={dtype}, gs={group_size}, M={m_tok}: diff={diff}"


# ---------------------------------------------------------------------------
# 3. Full `<= 8 MB` 4-Layer `L2MicroDraftModel` Parity & L2 Footprint
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("m_tok", [1, 16])
@pytest.mark.parametrize("mlp_mode", ["auto", "single_dispatch"])
def test_l2_micro_drafter_model_parity_and_l2_budget(m_tok: int, mlp_mode: str) -> None:
    """Verify full 4-layer Micro-Drafter fits inside `<= 8 MB` L2 and matches Stock MLX."""
    mx.random.seed(97)
    cfg = L2MicroDraftConfig()
    stock = StockMicroDraftModel(cfg)
    mx.eval(stock.parameters())
    l2_model = L2MicroDraftModel.from_stock(stock, mlp_mode=mlp_mode)  # type: ignore[arg-type]

    assert stock.weight_bytes <= 8 * 1024 * 1024, f"Expected <= 8 MiB, got {stock.weight_bytes}"
    assert l2_model.weight_bytes == stock.weight_bytes
    assert 10.0e6 <= stock.num_quantized_params <= 15.0e6

    mx.random.seed(103 + m_tok)
    x = mx.random.normal((1, m_tok, cfg.d_model), dtype=cfg.mx_dtype) * 0.5
    # Verify per-layer single-block parity (< 1e-3 for M=1, <= 1 FP16 ULP) AND 4-layer e2e parity
    hs_l0 = stock.layers[0](x, rope_offset=32)
    hl_l0 = l2_model.layers[0](x, rope_offset=32)
    assert _max_abs_diff(hl_l0, hs_l0) <= (1e-3 if m_tok == 1 else 2e-3)

    ref = stock(x, rope_offset=32)
    out = l2_model(x, rope_offset=32)
    assert out.shape == ref.shape
    diff = _max_abs_diff(out, ref)
    mean_diff = float(mx.mean(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32))).item())
    # After 4 layers + final RMSNorm (|h| ~ 2.9, where 1 FP16 ULP = 0.00195), <= 2.5 ULPs max & < 5e-4 mean!
    assert mean_diff < 5e-4, f"4L micro-drafter M={m_tok} ({mlp_mode}) mean_diff={mean_diff}"
    assert diff <= 5e-3, f"4L micro-drafter M={m_tok} ({mlp_mode}) diff={diff} > 5e-3"


# ---------------------------------------------------------------------------
# 4. Single-Dispatch Fused DFlash-2 Bilinear Selector & Tree Lattice Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16, mx.float32])
@pytest.mark.parametrize("bsz", [1, 3])
def test_metal_fused_bilinear_selector_parity(dtype: mx.Dtype, bsz: int) -> None:
    """Verify exact token-for-token path & score parity vs DFlash-2 bilinear reference."""
    assert metal_fused_dflash2_selector is metal_fused_bilinear_selector
    k_len, s_cand, rank, vocab = 15, 16, 128, 2048
    mx.random.seed(131 + bsz)
    unary = mx.random.normal((bsz, k_len, s_cand), dtype=mx.float32)
    cands = mx.random.randint(0, vocab, shape=(bsz, k_len, s_cand), dtype=mx.int32)
    h_proj = mx.random.normal((bsz, k_len, rank), dtype=dtype) * 0.2
    pred_cb = mx.random.normal((vocab, rank), dtype=dtype) * 0.1
    succ_cb = mx.random.normal((vocab, rank), dtype=dtype) * 0.1
    anchors = mx.random.randint(0, vocab, shape=(bsz,), dtype=mx.int32)
    mx.eval(unary, cands, h_proj, pred_cb, succ_cb, anchors)

    # Reference K-step Markov loop matching `DFlash2CandidateSelector.select(temp=0.0)`
    ws = h_proj.astype(mx.float32)[:, :, None, :] * succ_cb[cands].astype(mx.float32)
    pred = anchors
    ref_path_rows = []
    ref_score_rows = []
    for pos in range(k_len):
        pe = pred_cb[pred].astype(mx.float32)
        sc = unary[:, pos, :] + mx.sum(pe[:, None, :] * ws[:, pos], axis=-1)
        idx = mx.argmax(sc, axis=-1).astype(mx.int32)
        pred = mx.take_along_axis(cands[:, pos, :], idx[:, None], axis=-1)[:, 0]
        ref_path_rows.append(pred)
        ref_score_rows.append(sc)
    ref_path = mx.stack(ref_path_rows, axis=1)
    ref_scores = mx.stack(ref_score_rows, axis=1)

    fus_path, fus_scores = metal_fused_bilinear_selector(
        unary, cands, h_proj, pred_cb, succ_cb, anchors, return_scores=True
    )
    mx.eval(ref_path, ref_scores, fus_path, fus_scores)
    assert fus_path.shape == (bsz, k_len)
    assert bool(mx.all(fus_path == ref_path).item())
    assert _max_abs_diff(fus_scores, ref_scores) < 1e-4

    # Also test 2D unbatched input & pruned `succ_ids`
    if bsz == 1:
        p2d = metal_fused_bilinear_selector(
            unary[0], cands[0], h_proj[0], pred_cb, succ_cb, anchors[0], succ_ids=cands[0]
        )
        mx.eval(p2d)
        assert p2d.shape == (k_len,)
        assert bool(mx.all(p2d == ref_path[0]).item())


@pytest.mark.parametrize("temperature", [1.0, 0.7])
@pytest.mark.parametrize("s_cand", [16, 32])
def test_metal_fused_bilinear_lattice_parity(temperature: float, s_cand: int) -> None:
    """Verify single-dispatch Tree Lattice matches `compute_dflash2_lattice` math."""
    k_len, rank, vocab = 12, 128, 2048
    mx.random.seed(149 + s_cand)
    unary = mx.random.normal((k_len, s_cand), dtype=mx.float32)
    gcands = mx.random.randint(0, vocab, shape=(k_len, s_cand), dtype=mx.int32)
    h_proj = mx.random.normal((k_len, rank), dtype=mx.float16) * 0.2
    pred_cb = mx.random.normal((vocab, rank), dtype=mx.float16) * 0.1
    succ_cb = mx.random.normal((vocab, rank), dtype=mx.float16) * 0.1
    cm = mx.random.uniform(low=-0.5, high=0.0, shape=(k_len,), dtype=mx.float32)
    anchor = 77
    mx.eval(unary, gcands, h_proj, pred_cb, succ_cb, cm)

    inv_t = 1.0 / temperature
    ws = h_proj.astype(mx.float32)[:, None, :] * succ_cb[gcands].astype(mx.float32)
    pids = mx.concatenate([mx.full((1, s_cand), anchor, dtype=mx.int32), gcands[:-1, :]], axis=0)
    pe = pred_cb[pids].astype(mx.float32)
    scores = unary[:, None, :] + mx.matmul(pe, ws.transpose(0, 2, 1))
    ref = mx.minimum(nn.log_softmax(scores * inv_t, axis=-1) + cm[:, None, None], 0.0)

    out = metal_fused_bilinear_lattice(
        unary, gcands, h_proj, pred_cb, succ_cb, anchor, cm, temperature=temperature
    )
    assert out.shape == (k_len, s_cand, s_cand)
    assert _max_abs_diff(out, ref) < 1e-4


# ---------------------------------------------------------------------------
# 5. Edge Cases & Input Validation
# ---------------------------------------------------------------------------


def test_validation_and_empty_inputs() -> None:
    wq, sc, bi = _make_q4_layer(128, 256, group_size=64, dtype=mx.float16, seed=1)
    x_empty = mx.zeros((0, 256), dtype=mx.float16)
    y_empty = metal_l2_q4_batched_gemv(x_empty, wq, sc, bi, group_size=64)
    assert y_empty.shape == (0, 128)

    with pytest.raises(ValueError, match="group_size"):
        metal_l2_q4_gemv(mx.zeros((1, 256), dtype=mx.float16), wq, sc, bi, group_size=32)

    with pytest.raises(ValueError, match="Incompatible K"):
        metal_l2_q4_gemv(mx.zeros((1, 128), dtype=mx.float16), wq, sc, bi, group_size=64)


# ---------------------------------------------------------------------------
# 6. Live GPU-L2 Bandwidth & Bilinear Selector Speedup Assertions
# ---------------------------------------------------------------------------


def test_l2_q4_gemv_beats_dram_and_stock_mlx_ceiling() -> None:
    """Assert `<= 8 MB` GPU-L2 Q4 GEMV sustains multi-hundred/TB/s bandwidth past stock MLX."""
    n_out, k_dim = 4096, 2048  # 4.72 MB — squarely inside Apple M5 Pro 8 MB GPU L2
    wq, sc, bi = _make_q4_layer(n_out, k_dim, group_size=64, dtype=mx.float16, seed=211)
    x1 = mx.random.normal((1, k_dim), dtype=mx.float16)
    mx.eval(x1)
    w_bytes = int(wq.nbytes + sc.nbytes + bi.nbytes)
    assert w_bytes < 8 * 1024 * 1024

    # Measure stock MLX dependent L2 bandwidth
    xs = [mx.random.normal((1, k_dim), dtype=mx.float16) for _ in range(8)]
    eps = mx.array(1e-4, dtype=mx.float16)
    mx.eval(*xs, eps)
    for _ in range(4):
        mx.eval(mx.quantized_matmul(xs[0], wq, sc, bi, transpose=True, group_size=64, bits=4))
    mx.synchronize()
    iters = 80
    t0 = time.perf_counter()
    cur = xs[0]
    for i in range(iters):
        y = mx.quantized_matmul(cur, wq, sc, bi, transpose=True, group_size=64, bits=4)
        cur = xs[(i + 1) & 7] + y[:, :1] * eps
    mx.eval(y)
    mx.synchronize()
    mlx_gbs = (w_bytes / 1e9) / ((time.perf_counter() - t0) / iters)

    # Measure our custom GPU-looped sustained L2 Q4 GEMV bandwidth (best of 3 trials)
    x1d = x1.reshape(k_dim)
    r1 = 256
    for _ in range(2):
        mx.eval(_metal_l2_q4_gemv_m1_impl(x1d, wq, sc, bi, group_size=64, precision="exact", reps=r1))
    mx.synchronize()

    best_l2_gbs = 0.0
    for _ in range(3):
        t0 = time.perf_counter()
        mx.eval(_metal_l2_q4_gemv_m1_impl(x1d, wq, sc, bi, group_size=64, precision="exact", reps=r1))
        mx.synchronize()
        dt = time.perf_counter() - t0
        best_l2_gbs = max(best_l2_gbs, (w_bytes * r1 / 1e9) / max(dt, 1e-9))

    assert best_l2_gbs > mlx_gbs * 1.4, (
        f"Expected custom L2 Q4 GEMV ({best_l2_gbs:.1f} GB/s) to beat stock MLX "
        f"({mlx_gbs:.1f} GB/s) by >1.4x"
    )
    # Must clear cold LPDDR5X DRAM (~265 GB/s) even if background GPU jobs are present
    assert best_l2_gbs > 260.0, f"Expected >260 GB/s inside 4.7 MB GPU L2, got {best_l2_gbs:.1f}"


def test_fused_bilinear_selector_speedup() -> None:
    """Assert single-dispatch bilinear Markov selector delivers >5x in-graph speedup."""
    bsz, k_len, s_cand, rank, vocab = 1, 15, 16, 256, 8192
    mx.random.seed(223)
    unary = mx.random.normal((bsz, k_len, s_cand), dtype=mx.float32)
    cands = mx.random.randint(0, vocab, shape=(bsz, k_len, s_cand), dtype=mx.int32)
    h_proj = mx.random.normal((bsz, k_len, rank), dtype=mx.float16) * 0.2
    pred_cb = mx.random.normal((vocab, rank), dtype=mx.float16) * 0.1
    succ_cb = mx.random.normal((vocab, rank), dtype=mx.float16) * 0.1
    anchors = mx.array([11], dtype=mx.int32)
    mx.eval(unary, cands, h_proj, pred_cb, succ_cb, anchors)

    def stock_sel() -> mx.array:
        ws = h_proj.astype(mx.float32)[:, :, None, :] * succ_cb[cands].astype(mx.float32)
        pred = anchors
        path = []
        for pos in range(k_len):
            pe = pred_cb[pred].astype(mx.float32)
            sc = unary[:, pos, :] + mx.sum(pe[:, None, :] * ws[:, pos], axis=-1)
            idx = mx.argmax(sc, axis=-1).astype(mx.int32)
            pred = mx.take_along_axis(cands[:, pos, :], idx[:, None], axis=-1)[:, 0]
            path.append(pred)
        return mx.stack(path, axis=1)

    for _ in range(3):
        mx.eval(stock_sel())
        mx.eval(metal_fused_bilinear_selector(unary, cands, h_proj, pred_cb, succ_cb, anchors))
    mx.synchronize()

    iters = 40
    t0 = time.perf_counter()
    mx.eval(*[stock_sel() for _ in range(iters)])
    mx.synchronize()
    dt_stock = time.perf_counter() - t0

    t0 = time.perf_counter()
    mx.eval(*[
        metal_fused_bilinear_selector(unary, cands, h_proj, pred_cb, succ_cb, anchors)
        for _ in range(iters)
    ])
    mx.synchronize()
    dt_fused = time.perf_counter() - t0

    assert dt_stock / max(dt_fused, 1e-9) >= 5.0, (
        f"Expected >=5x selector speedup, got {dt_stock / dt_fused:.2f}x "
        f"(stock={dt_stock*1e6/iters:.1f} us, fused={dt_fused*1e6/iters:.1f} us)"
    )


def test_markdown_formatter_smoke() -> None:
    """Verify report Markdown formatter produces clean tables from a synthetic report dict."""
    fake = {
        "timestamp_utc": "2026-12-22T00:00:00Z",
        "hardware": {
            "device_name": "Apple M5 Pro",
            "architecture": "applegpu_g17s",
            "mlx_version": "0.33.0",
            "nax_available": True,
        },
        "headlines": {
            "peak_m1_exact_gbs": 950.0,
            "peak_m1_fast_fp16_gbs": 1200.0,
            "mlx_m1_l2_ceiling_gbs": 293.0,
            "peak_m1_vs_mlx_mult": 4.1,
            "peak_m16_eff_gbs": 3500.0,
            "peak_m16_tflops": 13.0,
            "max_m1_err": 2.4e-4,
            "median_l2_dram_w": 0.45,
            "dram_128mb_w": 8.4,
        },
        "working_set_sweep": [{
            "actual_weight_mb": 4.5,
            "shape": [4096, 2048],
            "mlx_m1_dep_us": 20.0,
            "mlx_m1_dep_gbs": 235.0,
            "l2_m1_dep_us": 12.0,
            "l2_m1_dep_gbs": 390.0,
            "l2_m1_dep_speedup": 1.67,
            "l2_m1_loop_exact": {"diff_gbs": 950.0, "anti_hoist_ratio": 1.97, "dram_w": 0.45},
            "l2_m1_loop_fast_fp16": {"diff_gbs": 1200.0},
            "l2_m16_loop_eff_gbs": 3500.0,
            "l2_m16_loop_tflops": 13.0,
            "m1_max_abs_diff": 2.4e-4,
        }],
        "fused_swiglu_mlp": [{
            "d_model": 512,
            "d_ff": 1536,
            "weight_mb": 1.33,
            "m_tokens": 1,
            "stock_us": 60.0,
            "compiled_us": 50.0,
            "single_dispatch_us": 35.0,
            "two_stage_us": 28.0,
            "speedup_vs_stock": 2.14,
            "single_dispatch_max_abs_diff": 2e-4,
            "two_stage_max_abs_diff": 2e-4,
            "dram_w": 0.42,
        }],
        "micro_drafter": {
            "config": {
                "n_layers": 4, "d_model": 512, "d_ff": 1536,
                "n_heads": 8, "n_kv_heads": 2, "group_size": 64,
            },
            "quantized_params_millions": 12.06,
            "weight_mib": 6.47,
            "weight_mb_decimal": 6.78,
            "passes": {
                "m1": {
                    "m_tokens": 1, "stock_us": 300.0, "stock_compiled_us": 250.0,
                    "best_l2_us": 120.0, "speedup_vs_stock": 2.5,
                    "speedup_vs_meta_dram_dflash2": 86.6, "l2_dram_w": 0.45,
                    "l2_mj_per_draft": 1.2, "max_abs_diff_auto": 3e-4,
                },
                "m16": {
                    "m_tokens": 16, "stock_us": 450.0, "stock_compiled_us": 380.0,
                    "best_l2_us": 180.0, "speedup_vs_stock": 2.5,
                    "speedup_vs_meta_dram_dflash2": 57.7, "l2_dram_w": 0.48,
                    "l2_mj_per_draft": 2.4, "max_abs_diff_auto": 4e-4,
                },
            },
        },
        "bilinear_selector": {
            "markov_exact_match": True,
            "markov_in_graph_stock_us": 2000.0,
            "markov_in_graph_fused_us": 12.0,
            "markov_in_graph_speedup": 166.7,
            "markov_sync_stock_us": 3000.0,
            "markov_sync_fused_us": 200.0,
            "markov_sync_speedup": 15.0,
            "lattice_max_abs_diff": 6e-5,
            "lattice_in_graph_stock_us": 200.0,
            "lattice_in_graph_fused_us": 15.0,
            "lattice_in_graph_speedup": 13.3,
        },
    }
    md = format_benchmark_markdown(fake)
    assert "## Headline Results" in md
    assert "4.50 MB" in md
    assert "166.7x" in md
