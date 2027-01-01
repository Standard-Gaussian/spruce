"""Comprehensive tests for `compression-v1` Quant Presets, MoE Expert-oQ, Conflict Guardrails & 64 GB Profiles."""

from __future__ import annotations

import mlx.core as mx
import pytest
from mlx import nn
from mlx.utils import tree_flatten, tree_map
from mlx_lm.models.switch_layers import SwitchGLU

from sg_infer.config import resolve_local_model
from sg_infer.engine.kernels.ternary_qgemv import TQ1_0_BLOCK_BYTES, TernaryLinear
from sg_infer.engine.quant import (
    DENSE_QUANT_PRESETS,
    MAC64GB_DEPLOYMENT_PROFILES,
    MOE_EXPERT_OQ_PRESETS,
    CompressionConflictError,
    HadamardLinear,
    MixedPrecisionSwitchLinear,
    ScaledQuantLinear,
    apply_moe_expert_oq,
    calibrate_moe_expert_frequencies,
    detect_moe_blocks,
    evaluate_quant_gate,
    quantize_model_uniform,
    quantize_with_preset,
    recommend_mac64gb_profile,
    validate_compression_stack,
)

# ---------------------------------------------------------------------------
# Synthetic Dense & Sparse MoE Models for Fast Deterministic Tests
# ---------------------------------------------------------------------------


class _SyntheticDenseBlock(nn.Module):
    """Transformer-like block with explicit `q/k/v/o` and `gate/up/down` projection names."""

    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = nn.RMSNorm(dim)
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        h = self.norm1(x)
        attn = self.o_proj(nn.silu(self.q_proj(h)) * self.v_proj(h) + 0.1 * self.k_proj(h))
        x = x + attn
        m = self.norm2(x)
        x = x + self.down_proj(nn.silu(self.gate_proj(m)) * self.up_proj(m))
        return x


class SyntheticDenseLM(nn.Module):
    """6-layer FP16 dense Transformer with optional realistic weight & activation outliers."""

    def __init__(
        self,
        vocab_size: int = 256,
        dim: int = 256,
        hidden: int = 512,
        num_layers: int = 6,
        inject_outliers: bool = True,
        seed: int = 19,
    ) -> None:
        super().__init__()
        mx.random.seed(seed)
        self.embed_tokens = nn.Embedding(vocab_size, dim)
        self.layers = [_SyntheticDenseBlock(dim, hidden) for _ in range(num_layers)]
        self.norm = nn.RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

        self.update(tree_map(lambda a: a.astype(mx.float16), self.parameters()))

        if inject_outliers:
            norm_idx = mx.arange(dim)
            salient_norm = mx.where(
                (norm_idx == 7) | (norm_idx == 41) | (norm_idx == 133),
                mx.array(6.0),
                mx.array(1.0),
            ).astype(mx.float16)
            for idx, blk in enumerate(self.layers):
                # Salient input activation channels (realistic LLM RMSNorm scaling for AWQ)
                blk.norm1.weight = salient_norm
                blk.norm2.weight = salient_norm
                # Two-sided weight super-outlier channels (~20x background std, safe in FP16)
                is_bookend = idx in (0, num_layers - 1)
                for pname, proj in (
                    ("down_proj", blk.down_proj),
                    ("v_proj", blk.v_proj),
                    ("o_proj", blk.o_proj),
                    ("gate_proj", blk.gate_proj),
                    ("up_proj", blk.up_proj),
                    ("q_proj", blk.q_proj),
                    ("k_proj", blk.k_proj),
                ):
                    w = proj.weight.astype(mx.float32) * 0.5
                    if is_bookend or pname in ("down_proj", "v_proj"):
                        col_idx = mx.arange(w.shape[1])[None, :]
                        w = mx.where((col_idx % 64) == 5, mx.array(1.2), w)
                        w = mx.where((col_idx % 64) == 19, mx.array(-1.2), w)
                    else:
                        w = w * 0.6
                    proj.weight = w.astype(mx.float16)

        mx.eval(self.parameters())

    def __call__(self, tokens: mx.array) -> mx.array:
        x = self.embed_tokens(tokens)
        for blk in self.layers:
            x = blk(x)
        return self.lm_head(self.norm(x))


class _SyntheticSwitchMoEBlock(nn.Module):
    """MLX `SwitchGLU` Sparse MoE block with explicit `gate` router and `shared_expert`."""

    def __init__(self, dim: int, hidden: int, num_experts: int = 10, top_k: int = 2, seed: int = 0) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.norm1 = nn.RMSNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = nn.RMSNorm(dim)

        # Skewed router favoring experts 0, 1 (hot), 2..5 (warm), 6..9 (cold)
        self.gate = nn.Linear(dim, num_experts, bias=True)
        bias_vals = [3.5, 3.2, 1.4, 1.2, 1.0, 0.8, -2.5, -2.8, -3.1, -3.5][:num_experts]
        while len(bias_vals) < num_experts:
            bias_vals.append(-3.5)
        self.gate.weight = (
            mx.random.normal((num_experts, dim), key=mx.random.key(seed + 1)) * 0.05
        ).astype(mx.float16)
        self.gate.bias = mx.array(bias_vals, dtype=mx.float16)

        self.switch_mlp = SwitchGLU(dim, hidden, num_experts, bias=False)
        self.shared_expert = nn.Linear(dim, dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        h = self.norm1(x)
        x = x + self.o_proj(nn.silu(self.q_proj(h)))
        m = self.norm2(x)
        logits = self.gate(m)
        probs = mx.softmax(logits.astype(mx.float32), axis=-1)
        inds = mx.stop_gradient(mx.argpartition(-probs, kth=self.top_k - 1, axis=-1)[..., : self.top_k])
        scores = mx.take_along_axis(probs, inds, axis=-1)
        scores = scores / mx.sum(scores, axis=-1, keepdims=True)
        y_moe = (self.switch_mlp(m, inds) * scores[..., None]).sum(axis=-2).astype(m.dtype)
        y_shared = self.shared_expert(m)
        return x + y_moe + 0.25 * y_shared


class SyntheticSwitchMoELM(nn.Module):
    """2-layer `SwitchGLU` Sparse MoE LM (`dim=256`, `hidden=256`, `10 experts`, `top_k=2`)."""

    def __init__(self, vocab_size: int = 256, dim: int = 256, hidden: int = 256, num_experts: int = 10) -> None:
        super().__init__()
        mx.random.seed(55)
        self.embed_tokens = nn.Embedding(vocab_size, dim)
        self.layers = [
            _SyntheticSwitchMoEBlock(dim, hidden, num_experts=num_experts, top_k=2, seed=i * 17)
            for i in range(2)
        ]
        self.norm = nn.RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        self.update(tree_map(lambda a: a.astype(mx.float16), self.parameters()))
        mx.eval(self.parameters())

    def __call__(self, tokens: mx.array) -> mx.array:
        x = self.embed_tokens(tokens)
        for blk in self.layers:
            x = blk(x)
        return self.lm_head(self.norm(x))


class _ExpertMLP(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class _SyntheticListMoEBlock(nn.Module):
    """List-of-experts MoE block with Gemma4-style parallel dense `mlp` + `router`."""

    def __init__(self, dim: int, hidden: int, num_experts: int = 10, top_k: int = 2, seed: int = 0) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.norm = nn.RMSNorm(dim)
        self.router = nn.Linear(dim, num_experts, bias=True)
        bias_vals = [3.6, 3.1, 1.3, 1.1, 0.9, 0.7, -2.4, -2.7, -3.0, -3.4][:num_experts]
        self.router.weight = (
            mx.random.normal((num_experts, dim), key=mx.random.key(seed + 3)) * 0.05
        ).astype(mx.float16)
        self.router.bias = mx.array(bias_vals, dtype=mx.float16)
        self.experts = [_ExpertMLP(dim, hidden) for _ in range(num_experts)]
        self.mlp = _ExpertMLP(dim, hidden)  # Parallel dense shared MLP (MUST stay FP16!)

    def __call__(self, x: mx.array) -> mx.array:
        h = self.norm(x)
        logits = self.router(h)
        probs = mx.softmax(logits.astype(mx.float32), axis=-1)
        inds = mx.stop_gradient(mx.argpartition(-probs, kth=self.top_k - 1, axis=-1)[..., : self.top_k])
        scores = mx.take_along_axis(probs, inds, axis=-1)
        scores = scores / mx.sum(scores, axis=-1, keepdims=True)

        # Compute weighted sum over all experts cleanly for small synthetic model
        b, s, d = h.shape
        out_moe = mx.zeros((b, s, d), dtype=h.dtype)
        for e_idx, exp in enumerate(self.experts):
            mask = mx.sum(mx.where(inds == e_idx, scores, mx.zeros_like(scores)), axis=-1, keepdims=True)
            out_moe = out_moe + exp(h) * mask.astype(h.dtype)
        return x + out_moe + 0.25 * self.mlp(h)


class SyntheticListMoELM(nn.Module):
    def __init__(self, vocab_size: int = 256, dim: int = 256, hidden: int = 256, num_experts: int = 10) -> None:
        super().__init__()
        mx.random.seed(77)
        self.embed_tokens = nn.Embedding(vocab_size, dim)
        self.layers = [
            _SyntheticListMoEBlock(dim, hidden, num_experts=num_experts, top_k=2, seed=i * 19)
            for i in range(2)
        ]
        self.norm = nn.RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        self.update(tree_map(lambda a: a.astype(mx.float16), self.parameters()))
        mx.eval(self.parameters())

    def __call__(self, tokens: mx.array) -> mx.array:
        x = self.embed_tokens(tokens)
        for blk in self.layers:
            x = blk(x)
        return self.lm_head(self.norm(x))


def _make_batches(vocab_size: int = 256, n: int = 4, b: int = 2, s: int = 32) -> list[mx.array]:
    return [
        mx.random.randint(0, vocab_size, shape=(b, s), key=mx.random.key(500 + i)).astype(mx.int32)
        for i in range(n)
    ]


# ===========================================================================
# 1. Verified Dense Quant Presets Tests
# ===========================================================================


def test_dense_preset_registry_and_invalid_name() -> None:
    expected = {"q4_hadamard_gs64", "kquant_4.7b", "sgoq_hadamard_4.7b", "awq_q3"}
    assert expected.issubset(set(DENSE_QUANT_PRESETS))
    model = SyntheticDenseLM(num_layers=2, inject_outliers=False)
    with pytest.raises(ValueError, match="Unknown dense quant preset"):
        quantize_with_preset(model, "nonexistent_preset")


def test_q4_hadamard_gs64_preset_beats_rtn_q4_on_outliers_and_saves_embed_ram() -> None:
    model = SyntheticDenseLM(vocab_size=256, dim=256, hidden=512, num_layers=6, inject_outliers=True, seed=21)
    batches = _make_batches(vocab_size=256, n=4, b=2, s=32)

    q_rtn, rep_rtn = quantize_model_uniform(model, mode="affine", bits=4, group_size=64)
    q_had, rep_had = quantize_with_preset(model, "q4_hadamard_gs64", quantize_embed_lm_head=True)
    q_had_prot, rep_had_prot = quantize_with_preset(model, "q4_hadamard_gs64", quantize_embed_lm_head=False)

    assert rep_had.mode == "q4_hadamard_gs64"
    assert any(isinstance(m, HadamardLinear) for _, m in q_had.named_modules())
    # quantize_embed_lm_head=True saves meaningful RAM vs keeping embed+lm_head in FP16
    assert rep_had.total_bytes < rep_had_prot.total_bytes
    assert rep_had.effective_bpw < rep_had_prot.effective_bpw - 0.15
    assert isinstance(q_had.embed_tokens, nn.QuantizedEmbedding)
    assert isinstance(q_had_prot.embed_tokens, nn.Embedding)
    assert isinstance(q_had_prot.lm_head, nn.Linear)

    gate_rtn = evaluate_quant_gate(model, q_rtn, batches, max_ppl_delta_pct=999, min_top1_agreement_pct=0, max_kl_div=999)
    gate_had = evaluate_quant_gate(model, q_had, batches, max_ppl_delta_pct=999, min_top1_agreement_pct=0, max_kl_div=999)

    assert gate_had.mean_kl_div < gate_rtn.mean_kl_div, (
        f"Expected q4_hadamard_gs64 KL ({gate_had.mean_kl_div:.5f}) < RTN Q4 KL ({gate_rtn.mean_kl_div:.5f})"
    )
    assert gate_had.logits_mse < gate_rtn.logits_mse
    assert rep_had.effective_bpw == pytest.approx(rep_rtn.effective_bpw, abs=0.05)


def test_kquant_4_7b_zero_extra_dispatch_and_sensitive_projection_allocation() -> None:
    model = SyntheticDenseLM(vocab_size=256, dim=256, hidden=512, num_layers=6, inject_outliers=True, seed=29)

    q_kq, rep_kq = quantize_with_preset(model, "kquant_4.7b", target_bpw=4.71)
    assert rep_kq.mode == "kquant_4.7b"
    assert rep_kq.effective_bpw <= 4.76

    # ZERO extra Metal dispatch: no HadamardLinear or ScaledQuantLinear wrappers!
    assert not any(isinstance(m, (HadamardLinear, ScaledQuantLinear)) for _, m in q_kq.named_modules())

    # Sensitive projections (`lm_head`, bookends, `down_proj`, `v_proj`) must receive strictly
    # higher average bitwidth than middle `gate_proj` / `up_proj` projections!
    assert rep_kq.layer_specs["lm_head"]["bits"] >= 6
    sensitive_bits = [
        spec["bits"]
        for path, spec in rep_kq.layer_specs.items()
        if path.endswith(("down_proj", "v_proj")) or path.startswith(("layers.0.", "layers.5."))
    ]
    mid_gate_up_bits = [
        spec["bits"]
        for path, spec in rep_kq.layer_specs.items()
        if path.endswith(("gate_proj", "up_proj")) and not path.startswith(("layers.0.", "layers.5."))
    ]
    assert sum(sensitive_bits) / len(sensitive_bits) > sum(mid_gate_up_bits) / len(mid_gate_up_bits)


def test_sgoq_hadamard_4_7b_and_awq_q3_synthetic() -> None:
    model = SyntheticDenseLM(vocab_size=256, dim=256, hidden=512, num_layers=6, inject_outliers=True, seed=31)
    batches = _make_batches(vocab_size=256, n=4, b=2, s=32)

    q_rtn4, _ = quantize_model_uniform(model, mode="affine", bits=4, group_size=64)
    q_sgoq_h, rep_sgoq_h = quantize_with_preset(
        model, "sgoq_hadamard_4.7b", calibration_token_batches=batches, target_bpw=4.71
    )
    assert rep_sgoq_h.mode == "sgoq_hadamard_4.7b"
    assert rep_sgoq_h.effective_bpw <= 4.78
    assert any(isinstance(m, HadamardLinear) for _, m in q_sgoq_h.named_modules())

    g_rtn4 = evaluate_quant_gate(model, q_rtn4, batches, max_ppl_delta_pct=999, min_top1_agreement_pct=0, max_kl_div=999)
    g_sgoq_h = evaluate_quant_gate(model, q_sgoq_h, batches, max_ppl_delta_pct=999, min_top1_agreement_pct=0, max_kl_div=999)
    assert g_sgoq_h.mean_kl_div < g_rtn4.mean_kl_div
    assert g_sgoq_h.logits_mse < g_rtn4.logits_mse

    # AWQ 3-bit beats uniform RTN 3-bit (matched embed/lm_head protection)
    q_rtn3, _ = quantize_model_uniform(
        model, mode="affine", bits=3, group_size=64, quantize_embeddings=False, quantize_lm_head=False
    )
    q_awq3, rep_awq3 = quantize_with_preset(
        model, "awq_q3", calibration_token_batches=batches, quantize_embed_lm_head=False
    )
    assert rep_awq3.mode == "awq_q3"
    assert any(isinstance(m, ScaledQuantLinear) for _, m in q_awq3.named_modules())
    assert set(rep_awq3.bit_histogram.keys()) == {3}

    g_rtn3 = evaluate_quant_gate(model, q_rtn3, batches, max_ppl_delta_pct=999, min_top1_agreement_pct=0, max_kl_div=999)
    g_awq3 = evaluate_quant_gate(model, q_awq3, batches, max_ppl_delta_pct=999, min_top1_agreement_pct=0, max_kl_div=999)
    assert g_awq3.mean_kl_div < g_rtn3.mean_kl_div, (
        f"Expected awq_q3 KL ({g_awq3.mean_kl_div:.5f}) < RTN Q3 KL ({g_rtn3.mean_kl_div:.5f})"
    )


def test_qwen3_0_6b_real_verified_presets_v2() -> None:
    """Real Apple Silicon M5 verification of `q4_hadamard_gs64`, `kquant_4.7b`, `sgoq_hadamard_4.7b`, `awq_q3` on cached Qwen3-0.6B."""
    model_path = resolve_local_model("Qwen/Qwen3-0.6B")
    if model_path is None:
        pytest.skip("Qwen3-0.6B not locally cached — skipping real-model presets test")

    from mlx_lm.utils import load

    model, tokenizer = load(str(model_path))
    prompts = [
        "Apple Silicon unified memory architecture enables high-bandwidth local LLM inference via Metal 4 NAX matrix units and mixed-precision quantization.",
        "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
        "In probability theory, the Kullback-Leibler divergence measures how one probability distribution diverges from a second reference distribution.",
        "The quick brown fox jumps over the lazy dog while solving a system of linear equations using Cholesky decomposition and orthogonal transformations.",
    ]
    batches = [mx.array([tokenizer.encode(t)[:48]], dtype=mx.int32) for t in prompts]

    q_rtn4, rep_rtn4 = quantize_model_uniform(model, mode="affine", bits=4, group_size=64)
    q_rtn3, rep_rtn3 = quantize_model_uniform(model, mode="affine", bits=3, group_size=64)
    q_had4, rep_had4 = quantize_with_preset(model, "q4_hadamard_gs64", quantize_embed_lm_head=True)
    q_had4_prot, rep_had4_prot = quantize_with_preset(model, "q4_hadamard_gs64", quantize_embed_lm_head=False)
    q_kq, rep_kq = quantize_with_preset(model, "kquant_4.7b", target_bpw=4.71)
    q_sgoq_h, rep_sgoq_h = quantize_with_preset(
        model, "sgoq_hadamard_4.7b", calibration_token_batches=batches, target_bpw=4.71
    )
    q_awq3, rep_awq3 = quantize_with_preset(
        model, "awq_q3", calibration_token_batches=batches, quantize_embed_lm_head=True
    )

    g_rtn4 = evaluate_quant_gate(model, q_rtn4, batches, max_ppl_delta_pct=999, min_top1_agreement_pct=0, max_kl_div=999)
    g_rtn3 = evaluate_quant_gate(model, q_rtn3, batches, max_ppl_delta_pct=999, min_top1_agreement_pct=0, max_kl_div=999)
    g_had4 = evaluate_quant_gate(model, q_had4, batches, max_ppl_delta_pct=999, min_top1_agreement_pct=0, max_kl_div=999)
    g_kq = evaluate_quant_gate(model, q_kq, batches, max_ppl_delta_pct=999, min_top1_agreement_pct=0, max_kl_div=999)
    g_sgoq_h = evaluate_quant_gate(model, q_sgoq_h, batches, max_ppl_delta_pct=999, min_top1_agreement_pct=0, max_kl_div=999)
    g_awq3 = evaluate_quant_gate(model, q_awq3, batches, max_ppl_delta_pct=999, min_top1_agreement_pct=0, max_kl_div=999)

    # 1. q4_hadamard_gs64: embed quantization saves ~40% RAM on 0.6B with matching/higher Top-1 vs RTN Q4
    assert rep_had4.effective_bpw < 4.55
    assert rep_had4.total_bytes < rep_had4_prot.total_bytes * 0.65
    assert g_had4.top1_agreement_pct >= g_rtn4.top1_agreement_pct - 1.0

    # 2. kquant_4.7b: ZERO extra dispatch, strictly beats BOTH RTN Q3 and RTN Q4 in KL & Top-1!
    assert rep_kq.effective_bpw <= 4.75
    assert not any(isinstance(m, (HadamardLinear, ScaledQuantLinear)) for _, m in q_kq.named_modules())
    assert g_kq.mean_kl_div < g_rtn4.mean_kl_div
    assert g_kq.mean_kl_div < g_rtn3.mean_kl_div * 0.25
    assert g_kq.top1_agreement_pct >= g_rtn4.top1_agreement_pct
    assert g_kq.top1_agreement_pct > g_rtn3.top1_agreement_pct + 20.0

    # 3. sgoq_hadamard_4.7b: >2x lower KL than RTN Q4 and highest Top-1!
    assert rep_sgoq_h.effective_bpw <= 4.76
    assert g_sgoq_h.mean_kl_div < g_rtn4.mean_kl_div * 0.60
    assert g_sgoq_h.top1_agreement_pct > g_rtn4.top1_agreement_pct

    # 4. awq_q3: beats uniform RTN Q3 in KL and Top-1 at identical 3-bit weight storage!
    assert rep_awq3.effective_bpw == pytest.approx(rep_rtn3.effective_bpw, abs=0.05)
    assert g_awq3.mean_kl_div < g_rtn3.mean_kl_div * 0.75
    assert g_awq3.top1_agreement_pct > g_rtn3.top1_agreement_pct + 5.0


# ===========================================================================
# 2. Sparse MoE Routing-Frequency Mixed Precision (`moe_expert_oq`) Tests
# ===========================================================================


def test_calibrate_moe_expert_frequencies_and_router_restoration() -> None:
    model = SyntheticSwitchMoELM(vocab_size=256, dim=256, hidden=256, num_experts=10)
    batches = _make_batches(vocab_size=256, n=3, b=2, s=32)

    blocks = detect_moe_blocks(model)
    assert len(blocks) == 2
    assert all(b.experts_kind == "switch" for b in blocks)
    assert all(len(b.shared_paths) == 1 for b in blocks)

    # Record baseline logits before calibration
    ref_logits = model(batches[0])
    mx.eval(ref_logits)

    profile = calibrate_moe_expert_frequencies(model, batches)
    assert profile["num_moe_layers"] == 2
    assert profile["mean_gini"] > 0.25

    for layer_stats in profile["layers"].values():
        freqs = layer_stats["routing_freq"]
        assert len(freqs) == 10
        assert sum(freqs) == pytest.approx(1.0, abs=1e-4)
        # Experts 0 and 1 (biased +3.5, +3.2) MUST be the two hottest routed experts
        top2 = sorted(range(10), key=lambda i: -freqs[i])[:2]
        assert set(top2) == {0, 1}

    # Routers must be cleanly restored with exact bit-for-bit identical output
    post_logits = model(batches[0])
    mx.eval(post_logits)
    assert float(mx.max(mx.abs(ref_logits - post_logits)).item()) == 0.0
    assert all(isinstance(layer.gate, nn.Linear) for layer in model.layers)


@pytest.mark.parametrize("model_cls", [SyntheticSwitchMoELM, SyntheticListMoELM])
def test_moe_expert_oq_all_presets_and_tq1_0_cold_experts(model_cls: type[nn.Module]) -> None:
    assert set(MOE_EXPERT_OQ_PRESETS) == {"freq_6_4_2", "freq_4_3_2", "freq_4_3_1_ternary"}
    model = model_cls(vocab_size=256, dim=256, hidden=256, num_experts=10)
    batches = _make_batches(vocab_size=256, n=3, b=2, s=32)

    freqs = calibrate_moe_expert_frequencies(model, batches)

    reports = {}
    for preset in ("freq_6_4_2", "freq_4_3_2", "freq_4_3_1_ternary"):
        q_model, rep = apply_moe_expert_oq(model, freqs, preset=preset, group_size=64)
        reports[preset] = rep

        assert rep.preset == preset
        assert rep.num_moe_layers == 2
        assert rep.total_bytes < rep.original_bytes

        # Check exact tier allocation per layer (10 experts -> 2 hot, 4 warm, 4 cold)
        for bpath, bits_list in rep.expert_bit_map.items():
            assert len(bits_list) == 10
            assert rep.tier_counts[bpath] == {"hot": 2, "mid": 4, "cold": 4}
            expected_hot = MOE_EXPERT_OQ_PRESETS[preset]["hot_bits"]
            expected_cold = MOE_EXPERT_OQ_PRESETS[preset]["cold_bits"]
            # Hottest experts 0 and 1 MUST receive hot_bits
            assert bits_list[0] == expected_hot
            assert bits_list[1] == expected_hot
            # Coldest experts (biased -3.1, -3.5 -> indices 8, 9) MUST receive cold_bits
            assert bits_list[8] == expected_cold
            assert bits_list[9] == expected_cold

        # Forward pass on BOTH small batch (SwitchGLU unsorted path, < 64 slots) and large batch (sorted >= 64)
        small_out = q_model(batches[0][:, :4])
        large_out = q_model(batches[0])
        mx.eval(small_out, large_out)
        assert small_out.shape == (2, 4, 256)
        assert large_out.shape == (2, 32, 256)
        assert bool(mx.all(mx.isfinite(small_out)).item())
        assert bool(mx.all(mx.isfinite(large_out)).item())

        if preset == "freq_4_3_1_ternary":
            # 2 layers * 4 cold experts = 8 cold experts packed into native 1.69-bit TQ1_0!
            assert rep.ternary_cold_experts == 8
            if model_cls is SyntheticSwitchMoELM:
                sw_mods = [m for _, m in q_model.named_modules() if isinstance(m, MixedPrecisionSwitchLinear)]
                assert len(sw_mods) == 6  # 2 layers * (gate_proj, up_proj, down_proj)
                tq_blocks = [
                    t["weight_blocks"]
                    for m in sw_mods
                    for t in m.tiers
                    if hasattr(t, "weight_blocks")
                ]
                assert len(tq_blocks) == 6
                assert all(wb.dtype == mx.uint8 and wb.shape[-1] == TQ1_0_BLOCK_BYTES for wb in tq_blocks)
            else:
                tern_mods = [m for _, m in q_model.named_modules() if isinstance(m, TernaryLinear)]
                assert len(tern_mods) == 8 * 3  # 8 cold experts * 3 Linear projections each
                assert all(m.fmt == "tq1_0" and m["weight_blocks"].shape[-1] == TQ1_0_BLOCK_BYTES for m in tern_mods)

    # Monotonic effective BPW ordering: freq_4_3_1_ternary < freq_4_3_2 < freq_6_4_2
    assert reports["freq_4_3_1_ternary"].effective_bpw < reports["freq_4_3_2"].effective_bpw
    assert reports["freq_4_3_2"].effective_bpw < reports["freq_6_4_2"].effective_bpw

    # Verify quality gate on freq_6_4_2 vs FP16 baseline (hot experts at 6-bit stay very accurate!)
    q_642, _ = apply_moe_expert_oq(model, freqs, preset="freq_6_4_2", group_size=64)
    g_642 = evaluate_quant_gate(model, q_642, batches, max_ppl_delta_pct=999, min_top1_agreement_pct=0, max_kl_div=999)
    assert g_642.mean_kl_div < 0.05


def test_moe_router_and_shared_expert_fp16_hard_invariant() -> None:
    switch_model = SyntheticSwitchMoELM(vocab_size=256, dim=256, hidden=256, num_experts=10)
    list_model = SyntheticListMoELM(vocab_size=256, dim=256, hidden=256, num_experts=10)
    batches = _make_batches(vocab_size=256, n=2, b=2, s=16)

    # 1. Hard rejection if caller tries to quantize router or shared expert below 8-bit
    with pytest.raises(ValueError, match="Hard invariant violated"):
        apply_moe_expert_oq(switch_model, preset="freq_4_3_2", protect_router_bits=4)
    with pytest.raises(ValueError, match="Hard invariant violated"):
        apply_moe_expert_oq(switch_model, preset="freq_4_3_2", protect_shared_bits=4)

    # 2. Even with `quantize_attention_bits=4`, routers (`gate`/`router`) and shared experts
    # (`shared_expert` / Gemma4-style parallel dense `mlp`) remain strictly untouched in FP16!
    for m, router_attr, shared_attr in (
        (switch_model, "gate", "shared_expert"),
        (list_model, "router", "mlp"),
    ):
        freqs = calibrate_moe_expert_frequencies(m, batches)
        for preset in ("freq_6_4_2", "freq_4_3_2", "freq_4_3_1_ternary"):
            qm, rep = apply_moe_expert_oq(
                m, freqs, preset=preset, group_size=64, quantize_attention_bits=4
            )
            assert len(rep.protected_router_paths) == 2
            assert len(rep.protected_shared_paths) == 2

            for orig_layer, q_layer in zip(m.layers, qm.layers):
                q_router = getattr(q_layer, router_attr)
                o_router = getattr(orig_layer, router_attr)
                assert isinstance(q_router, nn.Linear)
                assert q_router.weight.dtype == mx.float16
                assert float(mx.max(mx.abs(q_router.weight - o_router.weight)).item()) == 0.0

                q_shared = getattr(q_layer, shared_attr)
                o_shared = getattr(orig_layer, shared_attr)
                for (_, q_mod), (_, o_mod) in zip(
                    tree_flatten(q_shared.leaf_modules(), is_leaf=nn.Module.is_module),
                    tree_flatten(o_shared.leaf_modules(), is_leaf=nn.Module.is_module),
                ):
                    assert isinstance(q_mod, nn.Linear)
                    assert q_mod.weight.dtype == mx.float16
                    assert float(mx.max(mx.abs(q_mod.weight - o_mod.weight)).item()) == 0.0


# ===========================================================================
# 3. Empirical Deployment Guardrails & Conflict Matrix Validator Tests
# ===========================================================================


def test_conflict_validator_mxfp4_and_q4_gs128_warnings_and_strict_blocks() -> None:
    # Unrotated MXFP4 (gs=32): warning by default, hard block when strict=True
    res_mxfp4 = validate_compression_stack(weight_mode="mxfp4", weight_bits=4, weight_group_size=32)
    assert res_mxfp4.valid is True
    assert any(w.code == "UNROTATED_MXFP4_GS32" and "q4_hadamard_gs64" in w.recommendation for w in res_mxfp4.warnings)

    with pytest.raises(CompressionConflictError, match="UNROTATED_MXFP4_GS32"):
        validate_compression_stack(weight_mode="mxfp4", weight_bits=4, weight_group_size=32, strict=True)

    # Unrotated Q4 (gs=128): warning by default, hard block when strict=True
    res_gs128 = validate_compression_stack(weight_mode="affine", weight_bits=4, weight_group_size=128)
    assert res_gs128.valid is True
    assert any(w.code == "UNROTATED_Q4_GS128" and "nvfp4_gs16" in w.recommendation for w in res_gs128.warnings)

    with pytest.raises(CompressionConflictError, match="UNROTATED_Q4_GS128"):
        validate_compression_stack(weight_mode="affine", weight_bits=4, weight_group_size=128, strict=True)

    # Recommended alternatives (`q4_hadamard_gs64`, `nvfp4_gs16`) pass strictly with 0 warnings!
    res_gold = validate_compression_stack(weight_preset="q4_hadamard_gs64", kv_cache_mode="kivi_q4", strict=True)
    assert res_gold.valid is True
    assert len(res_gold.warnings) == 0
    assert len(res_gold.synergies) >= 1

    res_nvfp4 = validate_compression_stack(weight_preset="nvfp4_gs16", kv_cache_mode="kivi_q4", strict=True)
    assert res_nvfp4.valid is True
    assert len(res_nvfp4.warnings) == 0


def test_conflict_validator_hard_conflict_rejections() -> None:
    # 1. Static pruning + sub-4-bit quant -> -17.19 pp kurtosis catastrophe
    for prune in ("wanda", "sparsegpt", "2:4", "shortgpt"):
        for preset in ("q3", "q2", "tq1_0", "awq_q3"):
            with pytest.raises(CompressionConflictError, match="PRUNING_SUB4BIT_KURTOSIS"):
                validate_compression_stack(weight_preset=preset, pruning_method=prune)

    # Dynamic TEAL sparsity is orthogonal (0.0 KL) -> allowed!
    res_teal = validate_compression_stack(
        weight_preset="q4_hadamard_gs64", pruning_method="teal", kv_cache_mode="kivi_q4", strict=True
    )
    assert res_teal.valid is True
    assert any("TEAL" in s for s in res_teal.synergies)

    # 2. ASVD + Q4 -> -6.25 pp conflict
    with pytest.raises(CompressionConflictError, match="ASVD_QUANT_CONFLICT"):
        validate_compression_stack(weight_preset="q4_gs64", low_rank_method="asvd_80")

    # Naive SVD / cross-layer tying -> 0% collapse
    with pytest.raises(CompressionConflictError, match="NAIVE_SVD_OR_WEIGHT_TYING"):
        validate_compression_stack(low_rank_method="naive_svd")

    # 3. Uniform per-token Affine Q4 KV cache on long context (> 2K) -> hard rejection
    with pytest.raises(CompressionConflictError, match="UNIFORM_KV_LONG_CONTEXT") as exc_info:
        validate_compression_stack(weight_preset="q4_hadamard_gs64", kv_cache_mode="affine_q4", context_length=16384)
    assert "kivi_q4" in str(exc_info.value)
    assert "turboquant_fixed" in str(exc_info.value)

    # Stock TurboQuant -> hard rejection
    with pytest.raises(CompressionConflictError, match="STOCK_TURBOQUANT_COLLAPSE"):
        validate_compression_stack(weight_preset="q4_hadamard_gs64", kv_cache_mode="turboquant_stock_3bit")

    # GPTQ + QA-LoRA -> hard double-grid rejection
    with pytest.raises(CompressionConflictError, match="GPTQ_QALORA_DOUBLE_GRID"):
        validate_compression_stack(weight_mode="affine", weight_bits=3, weight_enhancer="gptq", qat_method="qa_lora")

    # Safe long-context KV modes pass cleanly at 64K!
    for safe_kv in ("kivi_q4", "turboquant_fixed"):
        ok = validate_compression_stack(
            weight_preset="q4_hadamard_gs64", kv_cache_mode=safe_kv, context_length=65536, strict=True
        )
        assert ok.valid is True


def test_conflict_validator_iso_memory_cross_scale_advisory() -> None:
    # 14B dense at raw unrotated RTN Q4 triggers Iso-Memory Cross-Scale Advisory
    res_14b = validate_compression_stack(
        weight_mode="affine",
        weight_bits=4,
        weight_group_size=64,
        weight_enhancer="rtn",
        architecture="dense",
        model_params_b=14.0,
    )
    assert res_14b.valid is True
    assert any(a.code == "ISO_MEMORY_CROSS_SCALE" for a in res_14b.advisories)

    # Applying QuaRot Hadamard resolves the cross-scale advisory
    res_14b_had = validate_compression_stack(
        weight_preset="q4_hadamard_gs64",
        architecture="dense",
        model_params_b=14.0,
        kv_cache_mode="kivi_q4",
        strict=True,
    )
    assert res_14b_had.valid is True
    assert not any(a.code == "ISO_MEMORY_CROSS_SCALE" for a in res_14b_had.advisories)


# ===========================================================================
# 4. 64 GB MacBook Deployment Profiles Tests
# ===========================================================================


def test_mac64gb_deployment_profiles_and_recommender() -> None:
    assert set(MAC64GB_DEPLOYMENT_PROFILES) == {"flagship_moe", "dense_reasoning", "coresident_sidecar"}

    # Tier 1: Flagship MoE (26B-35B)
    rec_flagship = recommend_mac64gb_profile(available_ram_gib=48.0, priority="intelligence", soc="m5_max")
    assert rec_flagship.name == "flagship_moe"
    assert rec_flagship.weight_preset == "freq_4_3_2"
    assert rec_flagship.kv_cache_mode == "kivi_q4"
    assert rec_flagship.resident_ram_gib_range == (13.0, 21.0)
    assert rec_flagship.estimated_tok_s_range == (150.0, 200.0)
    assert rec_flagship.fits_budget is True
    assert rec_flagship.validation.valid is True
    assert len(rec_flagship.validation.warnings) == 0

    # Long context (>= 64K) upgrades KV cache to turboquant_fixed (5.12x)
    rec_64k = recommend_mac64gb_profile(available_ram_gib=48.0, architecture="moe", context_length=65536, soc="m5_pro")
    assert rec_64k.name == "flagship_moe"
    assert rec_64k.kv_cache_mode == "turboquant_fixed"
    assert rec_64k.estimated_tok_s_range == (75.0, 85.0)
    assert rec_64k.validation.valid is True

    # Tier 2: Dense Reasoning (14B-27B)
    rec_dense = recommend_mac64gb_profile(
        available_ram_gib=48.0, architecture="dense", model_params_b=14.0, soc="m5_max"
    )
    assert rec_dense.name == "dense_reasoning"
    assert rec_dense.weight_preset == "q4_hadamard_gs64"
    assert rec_dense.kv_cache_mode == "kivi_q4"
    assert "dflash2_spec" in rec_dense.accelerators
    assert "teal_sparsity" in rec_dense.accelerators
    assert rec_dense.validation.valid is True

    # Tier 3: Co-Resident Sidecar (4B-8B)
    rec_sidecar = recommend_mac64gb_profile(available_ram_gib=8.0, priority="coresident", soc="m5_max")
    assert rec_sidecar.name == "coresident_sidecar"
    assert rec_sidecar.weight_preset == "q4_hadamard_gs64"
    assert rec_sidecar.kv_cache_mode == "kivi_q4"
    assert rec_sidecar.resident_ram_gib_range == (3.2, 7.0)
    assert rec_sidecar.estimated_tok_s_range == (110.0, 230.0)
    assert rec_sidecar.fits_budget is True
    assert rec_sidecar.validation.valid is True

    # Serialization check
    payload = rec_flagship.to_dict()
    assert payload["name"] == "flagship_moe"
    assert payload["validation"]["valid"] is True
