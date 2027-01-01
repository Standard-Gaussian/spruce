"""Comprehensive unit & Apple Silicon integration tests for MLX Quantization (`sg-oQ`)."""

from __future__ import annotations

import mlx.core as mx
import pytest
from mlx import nn
from mlx.utils import tree_map

from sg_infer.config import APPLE_M5_PRO_BANDWIDTH_GBS, resolve_local_model
from sg_infer.engine.quant import (
    HadamardLinear,
    allocate_mixed_precision,
    apply_hadamard_weight_smoothing,
    compute_layer_sensitivities,
    evaluate_quant_gate,
    hadamard_rotate,
    hadamard_unrotate,
    quantize_model_mixed,
    quantize_model_uniform,
    rotate_activations,
    sweep_lm_head_precision,
)

# ---------------------------------------------------------------------------
# Synthetic FP16 Transformer for fast, deterministic quantization tests
# ---------------------------------------------------------------------------


class _SyntheticBlock(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = nn.RMSNorm(dim)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        h = self.norm1(x)
        attn_out = self.o_proj(nn.silu(self.q_proj(h)) * self.v_proj(h))
        x = x + attn_out
        m = self.norm2(x)
        x = x + self.down_proj(nn.silu(self.up_proj(m)))
        return x


class SyntheticTransformer(nn.Module):
    """Multi-layer FP16 Transformer with optional heterogeneous outlier layers."""

    def __init__(
        self,
        vocab_size: int = 512,
        dim: int = 256,
        hidden: int = 512,
        num_layers: int = 6,
        outlier_layers: tuple[int, ...] = (1, 3),
        seed: int = 7,
    ) -> None:
        super().__init__()
        mx.random.seed(seed)
        self.embed_tokens = nn.Embedding(vocab_size, dim)
        self.layers = [_SyntheticBlock(dim, hidden) for _ in range(num_layers)]
        self.norm = nn.RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

        self.update(tree_map(lambda a: a.astype(mx.float16), self.parameters()))

        for idx, blk in enumerate(self.layers):
            if idx in outlier_layers:
                for proj in (blk.up_proj, blk.down_proj, blk.o_proj):
                    w = proj.weight.astype(mx.float32) * 1.4
                    mask = mx.random.bernoulli(
                        0.015, shape=w.shape, key=mx.random.key(seed + idx * 31 + w.size)
                    )
                    spikes = mx.random.normal(
                        w.shape, key=mx.random.key(seed + idx * 97 + w.size)
                    ) * 6.5
                    proj.weight = mx.where(mask, spikes, w).astype(mx.float16)
            else:
                for proj in (blk.q_proj, blk.v_proj, blk.o_proj, blk.up_proj, blk.down_proj):
                    proj.weight = (proj.weight.astype(mx.float32) * 0.25).astype(mx.float16)
        mx.eval(self.parameters())

    def __call__(self, tokens: mx.array) -> mx.array:
        x = self.embed_tokens(tokens)
        for blk in self.layers:
            x = blk(x)
        return self.lm_head(self.norm(x))


def _make_calib_batches(
    vocab_size: int = 512, num_batches: int = 4, batch_size: int = 2, seq_len: int = 32
) -> list[mx.array]:
    batches = []
    for i in range(num_batches):
        toks = mx.random.randint(
            0, vocab_size, shape=(batch_size, seq_len), key=mx.random.key(100 + i)
        )
        batches.append(toks.astype(mx.int32))
    return batches


@pytest.mark.parametrize(
    "mode,bits,gs,expected_bpw_lo,expected_bpw_hi",
    [
        ("affine", 3, 64, 3.45, 3.60),
        ("affine", 4, 64, 4.45, 4.60),
        ("affine", 6, 64, 6.45, 6.60),
        ("mxfp4", 4, 32, 4.20, 4.35),
        ("nvfp4", 4, 16, 4.45, 4.60),
        ("mxfp8", 8, 32, 8.20, 8.35),
    ],
)
def test_uniform_quantization_modes(
    mode: str, bits: int, gs: int, expected_bpw_lo: float, expected_bpw_hi: float
) -> None:
    model = SyntheticTransformer(
        vocab_size=256, dim=128, hidden=256, num_layers=2, outlier_layers=()
    )
    q_model, report = quantize_model_uniform(model, mode=mode, bits=bits, group_size=gs)

    assert expected_bpw_lo <= report.effective_bpw <= expected_bpw_hi
    assert report.total_bytes < report.original_bytes
    assert report.compression_ratio > 1.5
    assert report.theoretical_decode_tok_s == pytest.approx(
        (APPLE_M5_PRO_BANDWIDTH_GBS * 1e9) / report.total_bytes, rel=1e-4
    )

    x = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
    logits = q_model(x)
    mx.eval(logits)
    assert logits.shape == (1, 4, 256)
    assert bool(mx.all(mx.isfinite(logits)).item())


def test_quarot_hadamard_smoothing_reconstruction_and_3bit_mse() -> None:
    mx.random.seed(123)
    d_in, d_out = 512, 256
    w_bg = mx.random.normal((d_out, d_in), key=mx.random.key(1)) * 0.15
    col_idx = mx.arange(d_in)[None, :]
    w_outlier = mx.where(
        col_idx == 5,
        mx.array(10.0),
        mx.where(col_idx == 19, mx.array(-10.0), w_bg),
    ).astype(mx.float16)
    x = mx.random.normal((64, d_in), key=mx.random.key(4)).astype(mx.float16)
    y_exact = x.astype(mx.float32) @ w_outlier.astype(mx.float32).T

    w_rot, signs = apply_hadamard_weight_smoothing(w_outlier, seed=42)
    x_rot = rotate_activations(x, signs)
    y_rot = x_rot.astype(mx.float32) @ w_rot.astype(mx.float32).T
    mx.eval(y_exact, y_rot)
    recon_err = float(mx.max(mx.abs(y_exact - y_rot)).item())
    assert recon_err < 0.05

    w_f32 = w_outlier.astype(mx.float32)
    w_f32_rot, signs_f32 = apply_hadamard_weight_smoothing(w_f32, seed=42)
    w_f32_inv = hadamard_unrotate(w_f32_rot, signs_f32)
    mx.eval(w_f32_inv)
    assert float(mx.max(mx.abs(w_f32 - w_f32_inv)).item()) < 1e-4

    wq_naive = mx.dequantize(
        *mx.quantize(w_outlier, group_size=64, bits=3, mode="affine"),
        group_size=64,
        bits=3,
        mode="affine",
    )
    y_naive = x.astype(mx.float32) @ wq_naive.astype(mx.float32).T

    wq_rot = mx.dequantize(
        *mx.quantize(w_rot, group_size=64, bits=3, mode="affine"),
        group_size=64,
        bits=3,
        mode="affine",
    )
    y_smooth_q = x_rot.astype(mx.float32) @ wq_rot.astype(mx.float32).T

    mse_naive = float(mx.mean((y_exact - y_naive) ** 2).item())
    mse_smooth = float(mx.mean((y_exact - y_smooth_q) ** 2).item())
    wmse_naive = float(
        mx.mean((w_outlier.astype(mx.float32) - wq_naive.astype(mx.float32)) ** 2).item()
    )
    wmse_smooth = float(
        mx.mean((w_rot.astype(mx.float32) - wq_rot.astype(mx.float32)) ** 2).item()
    )
    assert wmse_smooth < wmse_naive * 0.65
    assert mse_smooth < mse_naive * 0.70

    lin = nn.Linear(d_in, d_out, bias=False)
    lin.weight = w_outlier
    hlin = apply_hadamard_weight_smoothing(lin, seed=42)
    assert isinstance(hlin, HadamardLinear)
    hq = hlin.to_quantized(group_size=64, bits=3, mode="affine")
    y_hq = hq(x).astype(mx.float32)
    mx.eval(y_hq)
    assert float(mx.mean((y_exact - y_hq) ** 2).item()) < mse_naive * 0.70

    for dim_extra in (192, 300, 3072):
        w_e = mx.random.normal((8, dim_extra), key=mx.random.key(dim_extra)).astype(mx.float32)
        x_e = mx.random.normal((4, dim_extra), key=mx.random.key(dim_extra + 1)).astype(mx.float32)
        w_e_rot, s_e = apply_hadamard_weight_smoothing(w_e, seed=9)
        x_e_rot = hadamard_rotate(x_e, s_e)
        err_e = float(mx.max(mx.abs((x_e @ w_e.T) - (x_e_rot @ w_e_rot.T))).item())
        assert err_e < 1e-3, f"Block Hadamard failed for dim={dim_extra}: max_err={err_e}"


def test_sensitivity_aware_sgoq_allocator_beats_uniform() -> None:
    model = SyntheticTransformer(
        vocab_size=256,
        dim=256,
        hidden=512,
        num_layers=6,
        outlier_layers=(1, 3),
        seed=17,
    )
    calib = _make_calib_batches(vocab_size=256, num_batches=4, batch_size=2, seq_len=32)

    sens = compute_layer_sensitivities(model, calib, candidate_bits=(3, 4, 5, 6, 8), group_size=64)
    assert len(sens) > 20
    assert sens["lm_head"].is_lm_head

    q_unif, rep_unif = quantize_model_uniform(model, mode="affine", bits=4, group_size=64)

    bit_map = allocate_mixed_precision(
        sens,
        target_bpw=rep_unif.effective_bpw,
        protect_lm_head_bits=6,
        protect_first_last=True,
        group_size=64,
    )
    q_sgoq, rep_sgoq = quantize_model_mixed(model, bit_map, mode="affine", group_size=64)

    assert bit_map["lm_head"] >= 6
    assert all(bit_map[p] >= 4 for p, ls in sens.items() if ls.layer_index in (0, 5))
    assert rep_sgoq.effective_bpw <= rep_unif.effective_bpw + 0.02
    assert rep_sgoq.total_bytes <= rep_unif.total_bytes + 4096

    outlier_avg_bits = sum(bit_map[p] for p, ls in sens.items() if ls.layer_index in (1, 3)) / sum(
        1 for ls in sens.values() if ls.layer_index in (1, 3)
    )
    smooth_avg_bits = sum(bit_map[p] for p, ls in sens.items() if ls.layer_index in (2, 4)) / sum(
        1 for ls in sens.values() if ls.layer_index in (2, 4)
    )
    assert outlier_avg_bits > smooth_avg_bits

    eval_batches = _make_calib_batches(vocab_size=256, num_batches=3, batch_size=2, seq_len=32)
    gate_unif = evaluate_quant_gate(
        model,
        q_unif,
        eval_batches,
        max_ppl_delta_pct=999,
        min_top1_agreement_pct=0,
        max_kl_div=999,
    )
    gate_sgoq = evaluate_quant_gate(
        model,
        q_sgoq,
        eval_batches,
        max_ppl_delta_pct=999,
        min_top1_agreement_pct=0,
        max_kl_div=999,
    )

    assert gate_sgoq.logits_mse < gate_unif.logits_mse
    assert gate_sgoq.mean_kl_div < gate_unif.mean_kl_div

    sens_128 = compute_layer_sensitivities(
        model, calib, candidate_bits=(3, 4, 5, 6, 8), group_size=128, use_kl_proxy=False
    )
    bm_38 = allocate_mixed_precision(
        sens_128, target_bpw=3.8, protect_lm_head_bits=6, protect_first_last=True, group_size=128
    )
    _, rep_38 = quantize_model_mixed(model, bm_38, mode="affine", group_size=128)
    assert rep_38.effective_bpw <= 3.85


def test_lm_head_precision_sweep_and_quality_gate() -> None:
    model = SyntheticTransformer(
        vocab_size=512, dim=128, hidden=256, num_layers=2, outlier_layers=(), seed=33
    )
    calib = _make_calib_batches(vocab_size=512, num_batches=3, batch_size=2, seq_len=32)

    sweep = sweep_lm_head_precision(
        model, calib, precisions=(4, 6, 8, 16), group_size=64, warmup_iters=1, bench_iters=3
    )
    assert len(sweep) == 4
    by_bits = {e.bits: e for e in sweep}

    assert by_bits[16].kl_divergence == pytest.approx(0.0, abs=1e-6)
    assert by_bits[16].top1_agreement_pct == pytest.approx(100.0)
    assert by_bits[16].bytes_saved == 0
    assert by_bits[4].bytes_saved > by_bits[6].bytes_saved > by_bits[8].bytes_saved > 0
    assert by_bits[8].kl_divergence <= by_bits[6].kl_divergence + 1e-4
    assert by_bits[6].kl_divergence <= by_bits[4].kl_divergence + 1e-3
    assert all(e.latency_ms > 0.0 for e in sweep)

    q8, _ = quantize_model_uniform(model, mode="affine", bits=8, group_size=64)
    gate_pass = evaluate_quant_gate(
        model, q8, calib, max_ppl_delta_pct=2.0, min_top1_agreement_pct=90.0, max_kl_div=0.05
    )
    assert gate_pass.passed
    assert gate_pass.failure_reasons == []

    outlier_model = SyntheticTransformer(
        vocab_size=512, dim=128, hidden=256, num_layers=3, outlier_layers=(0, 1, 2), seed=44
    )
    q2, _ = quantize_model_uniform(outlier_model, mode="affine", bits=2, group_size=64)
    gate_fail = evaluate_quant_gate(
        outlier_model,
        q2,
        calib,
        max_ppl_delta_pct=2.0,
        min_top1_agreement_pct=95.0,
        max_kl_div=0.02,
    )
    assert not gate_fail.passed
    assert len(gate_fail.failure_reasons) >= 1


def test_qwen3_0_6b_real_quantization_pareto() -> None:
    """Fast real Apple Silicon quantization Pareto check on locally cached Qwen3-0.6B."""
    model_path = resolve_local_model("Qwen/Qwen3-0.6B")
    if model_path is None:
        pytest.skip("Qwen3-0.6B not locally cached — skipping real-model Pareto test")

    from mlx_lm.utils import load

    model, tokenizer = load(str(model_path))
    prompts = [
        "Apple Silicon unified memory architecture enables high-bandwidth local LLM inference via Metal 4 NAX matrix units and mixed-precision quantization.",
        "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
        "In probability theory, the Kullback-Leibler divergence measures how one probability distribution diverges from a second reference distribution.",
    ]
    calib_batches = []
    for text in prompts:
        ids = tokenizer.encode(text)[:48]
        if len(ids) >= 8:
            calib_batches.append(mx.array([ids], dtype=mx.int32))

    q_mxfp4, rep_mxfp4 = quantize_model_uniform(model, mode="mxfp4", group_size=32)
    q_nvfp4, rep_nvfp4 = quantize_model_uniform(model, mode="nvfp4", group_size=16)
    q_aff4, rep_aff4 = quantize_model_uniform(model, mode="affine", bits=4, group_size=64)

    sens = compute_layer_sensitivities(
        model,
        calib_batches,
        candidate_bits=(3, 4, 5, 6, 8),
        group_size=64,
        max_calib_tokens=144,
        use_kl_proxy=True,
        max_kl_batches=3,
    )
    bit_map = allocate_mixed_precision(
        sens,
        target_bpw=rep_aff4.effective_bpw,
        protect_lm_head_bits=6,
        protect_first_last=True,
        group_size=64,
    )
    q_sgoq, rep_sgoq = quantize_model_mixed(model, bit_map, mode="affine", group_size=64)

    gate_mxfp4 = evaluate_quant_gate(
        model,
        q_mxfp4,
        calib_batches,
        max_ppl_delta_pct=60.0,
        min_top1_agreement_pct=50.0,
        max_kl_div=1.0,
    )
    gate_nvfp4 = evaluate_quant_gate(
        model,
        q_nvfp4,
        calib_batches,
        max_ppl_delta_pct=60.0,
        min_top1_agreement_pct=50.0,
        max_kl_div=1.0,
    )
    gate_aff4 = evaluate_quant_gate(
        model,
        q_aff4,
        calib_batches,
        max_ppl_delta_pct=60.0,
        min_top1_agreement_pct=50.0,
        max_kl_div=1.0,
    )
    gate_sgoq = evaluate_quant_gate(
        model,
        q_sgoq,
        calib_batches,
        max_ppl_delta_pct=25.0,
        min_top1_agreement_pct=75.0,
        max_kl_div=0.25,
    )

    assert 4.20 <= rep_mxfp4.effective_bpw <= 4.35
    assert 4.45 <= rep_nvfp4.effective_bpw <= 4.60
    assert 4.45 <= rep_aff4.effective_bpw <= 4.60
    assert rep_sgoq.effective_bpw <= rep_aff4.effective_bpw + 0.05
    assert gate_mxfp4.passed
    assert gate_nvfp4.passed
    assert gate_sgoq.passed

    assert gate_sgoq.mean_kl_div < gate_aff4.mean_kl_div
    assert gate_sgoq.logits_mse < gate_aff4.logits_mse
    assert gate_sgoq.quant_ppl < gate_aff4.quant_ppl

    lm_sweep = sweep_lm_head_precision(
        model,
        calib_batches,
        precisions=(4, 6, 8, 16),
        group_size=64,
        max_calib_tokens=64,
        warmup_iters=1,
        bench_iters=3,
    )
    by_b = {e.bits: e for e in lm_sweep}
    assert by_b[16].kl_divergence == pytest.approx(0.0, abs=1e-5)
    assert by_b[6].kl_divergence < by_b[4].kl_divergence
    assert by_b[6].bytes_saved > 150 * 1024 * 1024
