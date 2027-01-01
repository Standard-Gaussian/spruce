"""End-to-End TEAL Activation Sparsity & Official Meta DFlash-2 Loader Test Suite.

100% Apple Silicon MLX / Metal native — zero CUDA, zero PyTorch, zero vLLM, zero HF downloads.

Covers:
1. Real End-to-End TEAL calibration & installation on cached local Qwen3-0.6B (4-bit)
   (both stock MLP `down_proj` and fused `optimize_generic_decoder` `down_proj` + `gate_up_proj`),
   verifying calibrated thresholds hit within +-5% of target block sparsity on real SwiGLU activations.
2. Real End-to-End TEAL installation on `FastMuseGlimmerModel` (4-bit).
3. Real full-model 36-layer `Qwen3-4B-Instruct-2507` (4-bit) end-to-end decode `tok/s` AND
   Perplexity / KL / Top-1 Pareto sweep across 0%, 25%, 35%, 45%, 50% TEAL sparsity.
4. Official Meta `Muse-Glimmer-1.5-30B-assistant` & `Muse-Glimmer-1.5-30B-INT4-assistant`
   exact schema validation, `GroupedDynamicCausalConv` & `DFlash2CandidateSelector` parity,
   lossless `fractional_q4` -> native MLX 4-bit affine conversion, `load_muse_dflash_assistant`
   for both BF16 (81 tensors) and INT4 `fractional_q4` (153 tensors), and 100% bit-exact
   greedy parity under `SpeculativeOrchestrator`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten

from sg_infer.config import resolve_local_model
from sg_infer.engine.kernels.sparse_qgemv import ColumnBlockSparseQuantLinear
from sg_infer.engine.kernels.teal_calibrator import (
    TEALCalibrationMap,
    TEALSparseLinear,
    apply_teal_to_model,
    benchmark_teal_pareto,
    calibrate_model_teal_thresholds,
    measure_model_runtime_sparsity,
    set_model_teal_tracking,
)
from sg_infer.engine.models.generic_fast import optimize_generic_decoder
from sg_infer.engine.models.muse_glimmer_fast import FastMuseGlimmerModel, optimize_muse_glimmer
from sg_infer.engine.speculative.dflash import DFlashBlockDrafter
from sg_infer.engine.speculative.dflash_loader import (
    OFFICIAL_BF16_ASSISTANT_REPO,
    OFFICIAL_INT4_ASSISTANT_REPO,
    DFlash2CandidateSelector,
    GroupedDynamicCausalConv,
    MuseDFlashConfig,
    MuseDFlashDrafter,
    _convert_fractional_q4_to_mlx_affine,
    _dequantize_fractional_q4,
    inspect_muse_assistant_repo,
    load_muse_dflash_assistant,
)
from sg_infer.engine.speculative.orchestrator import (
    SpeculativeOrchestrator,
    autoregressive_generate,
)

# ---------------------------------------------------------------------------
# Calibration & Evaluation Text Corpora (Real English + Code, Offline)
# ---------------------------------------------------------------------------

CALIBRATION_TEXTS = [
    (
        "Apple Silicon unified memory architecture allows the CPU, GPU, and Neural "
        "Accelerators to share a single high-bandwidth DRAM pool without PCIe copies. "
        "During single-token autoregressive decoding, transformer inference is strictly "
        "memory-bandwidth bound: each generated token requires streaming the active "
        "weight matrices from unified memory into on-chip registers and SIMDgroups."
    ),
    (
        "def binary_search(arr: list[int], target: int) -> int:\n"
        "    lo, hi = 0, len(arr) - 1\n"
        "    while lo <= hi:\n"
        "        mid = lo + (hi - lo) // 2\n"
        "        if arr[mid] == target:\n"
        "            return mid\n"
        "        if arr[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid - 1\n"
        "    return -1\n"
    ),
    (
        "SwiGLU feed-forward networks compute down_proj(silu(gate_proj(x)) * up_proj(x)). "
        "Because the gating product concentrates energy into a subset of channels, "
        "column-block-major 4-bit weight layouts allow skipping inactive 64-element "
        "activation blocks directly inside the Metal GEMV shader without touching DRAM."
    ),
    (
        "Speculative decoding accelerates lossless LLM generation by drafting a block of "
        "K candidate tokens with a fast companion model and verifying all K+1 positions "
        "in a single parallel target forward pass. Under Leviathan rejection sampling, "
        "the output distribution matches the target model identically."
    ),
]

EVAL_TEXTS = [
    (
        "Modern transformer inference engines optimize memory bandwidth utilization by "
        "combining low-bit weight quantization, fused RMSNorm residual kernels, and "
        "training-free activation sparsity. In particular, skipping low-magnitude blocks "
        "in the MLP down projection reduces DRAM traffic proportionally to sparsity."
    ),
    (
        "class LRUCache:\n"
        "    def __init__(self, capacity: int):\n"
        "        self.capacity = capacity\n"
        "        self.store = {}\n"
        "    def get(self, key: int) -> int:\n"
        "        if key not in self.store:\n"
        "            return -1\n"
        "        val = self.store.pop(key)\n"
        "        self.store[key] = val\n"
        "        return val\n"
    ),
]


# ---------------------------------------------------------------------------
# Helpers: Load Local Cached Models (ZERO HF Network Downloads) & Synthetic Checkpoints
# ---------------------------------------------------------------------------


def _load_local_4bit_model(model_ref: str) -> tuple[nn.Module, Any]:
    path = resolve_local_model(model_ref)
    if path is None:
        pytest.skip(f"Local cached model not found: {model_ref}")
    from mlx_lm import load as mlx_lm_load

    model, tokenizer = mlx_lm_load(str(path))
    # Quantize BF16 local checkpoint to 4-bit affine (gs=64) in memory (fast, ~2s for 4B)
    nn.quantize(model, group_size=64, bits=4, mode="affine")
    mx.eval(model.parameters())
    return model, tokenizer


def _build_synthetic_muse_glimmer_4bit(
    *,
    vocab_size: int = 256,
    hidden_size: int = 256,
    intermediate_size: int = 512,
    num_layers: int = 6,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 64,
) -> FastMuseGlimmerModel:
    from mlx_lm.models import muse_glimmer as mg

    args = mg.ModelArgs(
        model_type="muse_glimmer",
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        intermediate_size=intermediate_size,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        rms_norm_eps=1e-5,
        post_norm_eps=1e-8,
        vocab_size=vocab_size,
        sliding_window=64,
        qk_scale_factor=3.87,
        output_multiplier=0.2,
        final_logit_softcapping=20.0,
        tie_word_embeddings=False,
        layer_types=["sliding_attention", "sliding_attention", "full_attention"] * (num_layers // 3),
        layer_rope_theta=[500000.0, 500000.0, 0.0] * (num_layers // 3),
    )
    stock = mg.Model(args)
    nn.quantize(stock, group_size=64, bits=4, mode="affine")
    mx.eval(stock.parameters())
    fast = optimize_muse_glimmer(stock, use_dual_path=True, use_teal=False)
    mx.eval(fast.parameters())
    return fast


def _pack_fractional_q4(
    w_fp: mx.array, group_size: int = 256
) -> tuple[mx.array, mx.array, mx.array]:
    """Pack a 2D float weight `[N, K]` into Meta's exact `fractional_q4` format."""
    w = w_fp.astype(mx.float32)
    n_out, k_in = w.shape
    assert k_in % group_size == 0
    n_groups = k_in // group_size
    wg = w.reshape(n_out, n_groups, group_size)
    w_min = mx.min(wg, axis=-1)
    w_max = mx.max(wg, axis=-1)
    scale = mx.maximum((w_max - w_min) / 15.0, mx.array(1e-6, dtype=mx.float32))
    offset = w_min / scale
    q = mx.clip(mx.round(wg / scale[..., None] - offset[..., None]), 0.0, 15.0).astype(mx.uint8)
    q_flat = q.reshape(n_out, k_in)
    q_even = q_flat[:, 0::2]
    q_odd = q_flat[:, 1::2]
    packed = (q_even | (q_odd << mx.array(4, dtype=mx.uint8))).astype(mx.uint8)
    return packed, scale.astype(mx.float16), offset.astype(mx.float16)


def _write_synthetic_muse_dflash_checkpoint(
    out_dir: Path,
    config: MuseDFlashConfig,
    *,
    fmt: str = "bf16",
    seed: int = 123,
) -> Path:
    """Create an offline synthetic checkpoint matching Meta's EXACT 81/153-tensor layout."""
    out_dir.mkdir(parents=True, exist_ok=True)
    mx.random.seed(seed)

    ref_drafter = MuseDFlashDrafter(config)
    # Initialize all weights with small realistic scales
    flat_params: dict[str, mx.array] = {}
    for k, arr in tree_flatten(ref_drafter.parameters()):
        if k.endswith("base_kernel"):
            val = arr.astype(mx.bfloat16)
        elif k.endswith("_norm.weight") or k.endswith("layernorm.weight") or k == "norm.weight" or k == "hidden_norm.weight":
            val = mx.ones(arr.shape, dtype=mx.bfloat16)
        else:
            val = (mx.random.normal(arr.shape) * 0.02).astype(mx.bfloat16)
        flat_params[k] = val

    # Rename codebooks to Meta's exact checkpoint keys (no `.weight` suffix)
    export_tensors: dict[str, mx.array] = {}
    cfg_dict = config.to_dict()

    if fmt == "bf16":
        for k, v in flat_params.items():
            if k == "candidate_selector.predecessor_codebook.weight":
                export_tensors["candidate_selector.predecessor_codebook"] = v
            elif k == "candidate_selector.successor_codebook.weight":
                export_tensors["candidate_selector.successor_codebook"] = v
            else:
                export_tensors[k] = v
    elif fmt == "fractional_q4":
        q_gs = 256
        cfg_dict["quantization_config"] = {
            "quant_method": "fractional_q4",
            "bits": 4,
            "group_size": q_gs,
            "format": "packed",
            "packed_layout": "see packed_quant_config.json",
        }
        quant_suffixes = (
            "fc.weight",
            ".self_attn.q_proj.weight",
            ".self_attn.k_proj.weight",
            ".self_attn.v_proj.weight",
            ".self_attn.o_proj.weight",
            ".mlp.gate_proj.weight",
            ".mlp.up_proj.weight",
            ".mlp.down_proj.weight",
        )
        for k, v in flat_params.items():
            if k == "candidate_selector.predecessor_codebook.weight":
                export_tensors["candidate_selector.predecessor_codebook"] = v
            elif k == "candidate_selector.successor_codebook.weight":
                export_tensors["candidate_selector.successor_codebook"] = v
            elif k == "fc.weight" or any(k.endswith(s) for s in quant_suffixes[1:]):
                prefix = k[: -len(".weight")]
                packed, scale, offset = _pack_fractional_q4(v, group_size=q_gs)
                export_tensors[f"{prefix}.weight_packed"] = packed
                export_tensors[f"{prefix}.weight_scale"] = scale
                export_tensors[f"{prefix}.weight_offset"] = offset
            else:
                export_tensors[k] = v
    else:
        raise ValueError(f"Unsupported synthetic fmt={fmt!r}")

    mx.eval(*export_tensors.values())
    mx.save_safetensors(str(out_dir / "model.safetensors"), export_tensors)
    (out_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2))
    weight_map = {k: "model.safetensors" for k in sorted(export_tensors)}
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}, indent=2)
    )
    return out_dir


# ---------------------------------------------------------------------------
# 1. TEAL Calibration & Installation Unit Tests (Qwen3-0.6B & FastMuseGlimmerModel)
# ---------------------------------------------------------------------------


def test_teal_calibration_and_apply_qwen3_06b_real_activations() -> None:
    """Verify TEAL hits +-5% target sparsity on real Qwen3-0.6B SwiGLU activations."""
    model, tokenizer = _load_local_4bit_model("Qwen/Qwen3-0.6B")
    calib_batches = [mx.array([tokenizer.encode(t)[:128]], dtype=mx.int32) for t in CALIBRATION_TEXTS]
    eval_ids = mx.array([tokenizer.encode(EVAL_TEXTS[0])[:64]], dtype=mx.int32)

    target_sp = 0.40
    thresholds = calibrate_model_teal_thresholds(
        model,
        calib_batches,
        target_sparsity=target_sp,
        block_size=64,
        metric="rms",
        target_projections=("down_proj",),
    )
    assert isinstance(thresholds, dict)
    assert isinstance(thresholds, TEALCalibrationMap)
    assert len(thresholds) == 28  # Qwen3-0.6B has 28 layers
    assert all(path.endswith(".mlp.down_proj") for path in thresholds)
    assert all(tau > 0.0 for tau in thresholds.values())
    assert abs(thresholds.mean_sparsity - target_sp) < 0.03

    report = apply_teal_to_model(model, thresholds, keep_dense=True)
    assert report.num_replaced == 28
    assert report.force_sparse_kernel is True
    for layer in model.layers:
        assert isinstance(layer.mlp.down_proj, ColumnBlockSparseQuantLinear)
        assert isinstance(layer.mlp.down_proj, TEALSparseLinear)
        assert layer.mlp.down_proj.force_sparse_kernel is True

    # Verify real runtime block sparsity during single-token decode hits within +-5% of 40%
    set_model_teal_tracking(model, True, reset=True)
    from sg_infer.engine.speculative.verifier import make_cache_for_model

    cache = make_cache_for_model(model)
    for t in range(int(eval_ids.shape[1])):
        out = model(eval_ids[:, t : t + 1], cache=cache)
        mx.eval(out)
    measured_sp, per_layer = measure_model_runtime_sparsity(model, reset=True)
    set_model_teal_tracking(model, False)

    print(
        f"\n[Qwen3-0.6B TEAL] target={target_sp*100:.1f}% "
        f"calibrated={thresholds.mean_sparsity*100:.2f}% "
        f"runtime_eval={measured_sp*100:.2f}% (layers={len(per_layer)})"
    )
    assert abs(measured_sp - target_sp) <= 0.05, (
        f"Runtime sparsity {measured_sp:.4f} outside +-5% of target {target_sp:.4f}"
    )

    # Also verify fused generic decoder (gate_up_proj + down_proj) works cleanly
    opt_model = optimize_generic_decoder(model, use_dual_path=True, use_teal=False)
    dual_thresholds = calibrate_model_teal_thresholds(
        opt_model,
        calib_batches[:2],
        target_sparsity=0.35,
        block_size=64,
        metric="rms",
        target_projections=("down_proj", "gate_up_proj"),
    )
    assert len(dual_thresholds) == 56  # 28 down_proj + 28 gate_up_proj
    dual_report = apply_teal_to_model(opt_model, dual_thresholds, keep_dense=True)
    assert dual_report.num_replaced == 56


def test_teal_calibration_and_apply_fast_muse_glimmer() -> None:
    """Verify TEAL hooks and installs cleanly on FastMuseGlimmerModel (`model.layers[i].mlp.down_proj`)."""
    mx.random.seed(77)
    fast_glimmer = _build_synthetic_muse_glimmer_4bit(num_layers=6)
    calib = [mx.random.randint(0, 256, shape=(1, 48), dtype=mx.int32) for _ in range(3)]

    thresholds = calibrate_model_teal_thresholds(
        fast_glimmer,
        calib,
        target_sparsity=0.45,
        block_size=64,
        metric="rms",
        target_projections=("down_proj",),
    )
    assert len(thresholds) == 6
    assert abs(thresholds.mean_sparsity - 0.45) < 0.03

    report = apply_teal_to_model(fast_glimmer, thresholds, keep_dense=True)
    assert report.num_replaced == 6
    for layer in fast_glimmer.layers:
        assert isinstance(layer.mlp.down_proj, ColumnBlockSparseQuantLinear)
        assert layer.mlp.down_proj.force_sparse_kernel is True

    # Run real single-token decode step with cache and verify runtime sparsity
    set_model_teal_tracking(fast_glimmer, True, reset=True)
    cache = fast_glimmer.make_cache()
    prefill = fast_glimmer(calib[0][:, :16], cache=cache)
    mx.eval(prefill)
    for t in range(16, 40):
        logits = fast_glimmer(calib[0][:, t : t + 1], cache=cache)
        mx.eval(logits)
    measured_sp, _ = measure_model_runtime_sparsity(fast_glimmer, reset=True)
    set_model_teal_tracking(fast_glimmer, False)
    assert abs(measured_sp - 0.45) <= 0.06


# ---------------------------------------------------------------------------
# 2. REAL Full-Model 36-Layer Qwen3-4B (4-bit) End-to-End TEAL Pareto Benchmark
# ---------------------------------------------------------------------------


def test_teal_e2e_pareto_qwen3_4b_4bit() -> None:
    """Measure REAL 36-layer Qwen3-4B (4-bit) end-to-end decode tok/s + PPL/KL Pareto."""
    model, tokenizer = _load_local_4bit_model("Qwen/Qwen3-4B-Instruct-2507")
    sparsity_levels = (0.0, 0.25, 0.35, 0.45, 0.50)

    points = benchmark_teal_pareto(
        model,
        tokenizer,
        CALIBRATION_TEXTS,
        EVAL_TEXTS,
        sparsity_levels=sparsity_levels,
        block_size=64,
        metric="rms",
        target_projections=("down_proj",),
        keep_dense=True,
        decode_tokens=80,
        warmup_tokens=8,
        eval_max_tokens=128,
    )

    assert len(points) == len(sparsity_levels)

    print("\n" + "=" * 96)
    print("REAL END-TO-END Qwen3-4B-Instruct-2507 (4-bit, 36L, down_proj) TEAL PARETO ON APPLE M5 PRO")
    print("=" * 96)
    print(
        f"{'Target Sp%':>10} | {'Real Sp%':>8} | {'Decode tok/s':>12} | {'Speedup':>8} | "
        f"{'PPL':>8} | {'dPPL%':>7} | {'KL Div':>8} | {'Top-1%':>7}"
    )
    print("-" * 96)
    for pt in points:
        print(
            f"{pt.target_sparsity*100:9.1f}% | {pt.measured_sparsity*100:7.2f}% | "
            f"{pt.decode_tok_s:12.2f} | {pt.decode_speedup_vs_dense:7.3f}x | "
            f"{pt.ppl:8.3f} | {pt.ppl_delta_pct:+6.2f}% | "
            f"{pt.kl_divergence:8.5f} | {pt.top1_agreement_pct:6.2f}%"
        )
    print("=" * 96)

    # Validate dense point and sparsity calibration accuracy (+-5%) on real 36-layer Qwen3-4B
    dense_pt = points[0]
    assert dense_pt.target_sparsity == 0.0
    assert dense_pt.measured_sparsity < 0.01
    assert dense_pt.kl_divergence < 1e-6
    assert dense_pt.top1_agreement_pct == 100.0
    assert dense_pt.num_replaced_layers == 36
    assert dense_pt.decode_tok_s > 10.0

    for pt in points[1:]:
        assert abs(pt.measured_sparsity - pt.target_sparsity) <= 0.05, (
            f"Qwen3-4B runtime sparsity {pt.measured_sparsity:.4f} outside +-5% of "
            f"target {pt.target_sparsity:.4f}"
        )
        assert math.isfinite(pt.ppl) and pt.ppl > 0.0
        assert pt.kl_divergence >= 0.0

    # Runtime sparsity must increase monotonically with target sparsity
    measured = [pt.measured_sparsity for pt in points]
    assert all(measured[i] < measured[i + 1] for i in range(len(measured) - 1))


# ---------------------------------------------------------------------------
# 3. Official Meta Muse-Glimmer-1.5-30B-assistant (DFlash-2) Loader & Parity Tests
# ---------------------------------------------------------------------------


def test_official_muse_assistant_cached_metadata_schema() -> None:
    """Verify exact schema parity against cached Meta BF16 & INT4 assistant configs/indices."""
    try:
        bf16_meta = inspect_muse_assistant_repo(
            OFFICIAL_BF16_ASSISTANT_REPO, local_files_only=True
        )
    except FileNotFoundError as exc:
        pytest.skip(f"Cached Meta DFlash-2 assistant config not present: {exc}")
    cfg = bf16_meta.config
    assert cfg.architectures == ("DFlash2DraftModel",)
    assert cfg.hidden_size == 6656
    assert cfg.intermediate_size == 19968
    assert cfg.num_hidden_layers == 5
    assert cfg.num_attention_heads == 32
    assert cfg.num_key_value_heads == 8
    assert cfg.head_dim == 128
    assert cfg.rms_norm_eps == 1e-5
    assert cfg.rope_theta == 500000.0
    assert cfg.sliding_window == 2048
    assert cfg.vocab_size == 202048
    assert cfg.num_target_layers == 52
    assert cfg.block_size == 16
    assert cfg.mask_token_id == 201818
    assert cfg.target_layer_ids == (1, 13, 25, 37, 49)
    assert cfg.conv_kernel_size == 2
    assert cfg.conv_group_size == 16
    assert cfg.selector_rank == 256
    assert cfg.selector_top_k == 16
    assert cfg.is_causal is False

    expected_bf16 = cfg.expected_bf16_tensor_shapes()
    assert len(expected_bf16) == 81
    assert expected_bf16["fc.weight"] == (6656, 33280)
    assert expected_bf16["layers.0.attention_conv.base_kernel"] == (2, 2, 6656)
    assert expected_bf16["layers.0.attention_conv.kernel_projection.weight"] == (1664, 6656)
    assert expected_bf16["candidate_selector.hidden_projection.weight"] == (256, 6656)
    assert expected_bf16["candidate_selector.predecessor_codebook"] == (202048, 256)
    assert expected_bf16["candidate_selector.successor_codebook"] == (202048, 256)

    int4_meta = inspect_muse_assistant_repo(
        OFFICIAL_INT4_ASSISTANT_REPO, local_files_only=True
    )
    assert int4_meta.config.quantization_config is not None
    assert int4_meta.config.quantization_config["quant_method"] == "fractional_q4"
    assert int4_meta.config.quantization_config["group_size"] == 256
    assert len(int4_meta.weight_map) == 153
    packed_keys = [k for k in int4_meta.weight_map if k.endswith(".weight_packed")]
    assert len(packed_keys) == 36  # fc + 5 * (q,k,v,o,gate,up,down)
    unquant_keys = [
        k
        for k in int4_meta.weight_map
        if not k.endswith((".weight_packed", ".weight_scale", ".weight_offset"))
    ]
    assert len(unquant_keys) == 45  # 36 * 3 + 45 = 153!


def test_dflash2_dynamic_conv_and_candidate_selector_math() -> None:
    """Verify exact mathematical parity for GroupedDynamicCausalConv and DFlash2CandidateSelector."""
    mx.random.seed(2026)

    # 1. GroupedDynamicCausalConv: zero projection + identity base -> exact identity
    conv = GroupedDynamicCausalConv(hidden_size=64, kernel_size=2, group_size=16)
    conv.kernel_projection.weight = mx.zeros_like(conv.kernel_projection.weight)
    x = mx.random.normal((2, 8, 64), dtype=mx.float32)
    y_pre, dyn_post = conv.prepare(x)
    y_post = conv.finish(y_pre, dyn_post)
    mx.eval(y_pre, y_post)
    np.testing.assert_allclose(np.asarray(y_pre), np.asarray(x), atol=1e-6)
    np.testing.assert_allclose(np.asarray(y_post), np.asarray(x), atol=1e-6)

    # Non-zero dynamic weights match explicit 2-tap reference formula
    conv.base_kernel = mx.random.normal((2, 2, 64), dtype=mx.float32) * 0.1
    conv.kernel_projection.weight = mx.random.normal((16, 64), dtype=mx.float32) * 0.05
    y_pre, dyn_post = conv.prepare(x)
    y_post = conv.finish(y_pre, dyn_post)
    mx.eval(y_pre, y_post)

    # Explicit numpy reference for pre-conv
    x_np = np.asarray(x)
    base0 = np.asarray(conv.base_kernel[0])  # [2, 64]
    dyn_all = np.asarray(conv.kernel_projection(x)).reshape(2, 8, 2, 2, 4)
    dyn0 = np.repeat(dyn_all[:, :, 0, :, :], 16, axis=-1)  # [2, 8, 2, 64]
    x_prev = np.concatenate([np.zeros_like(x_np[:, :1, :]), x_np[:, :-1, :]], axis=1)
    ref_pre = (base0[0] + dyn0[:, :, 0, :]) * x_np + (base0[1] + dyn0[:, :, 1, :]) * x_prev
    np.testing.assert_allclose(np.asarray(y_pre), ref_pre, atol=1e-5, rtol=1e-5)

    # 2. DFlash2CandidateSelector exact score formula U_t(b) + <A(a) * H(h_t), B(b)>
    cfg = MuseDFlashConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=32,
        sliding_window=32,
        target_layer_ids=(0, 1),
        num_target_layers=2,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=16,
        selector_top_k=8,
    )
    sel = DFlash2CandidateSelector(cfg)
    h = mx.random.normal((1, 5, 64), dtype=mx.float32)
    logits = mx.random.normal((1, 5, 32), dtype=mx.float32)
    anchor = mx.array([7], dtype=mx.int32)
    path, cands, q_probs = sel.select(h, logits, anchor, temp=0.0)
    mx.eval(path, cands)
    assert q_probs is None
    assert path.shape == (1, 5)

    # Verify step-by-step against numpy reference
    A = np.asarray(sel.predecessor_codebook.weight)
    B = np.asarray(sel.successor_codebook.weight)
    H = np.asarray(sel.hidden_projection(h))[0]  # [5, 16]
    L = np.asarray(logits)[0]  # [5, 32]
    C = np.asarray(cands)[0]  # [5, 8]
    prev = 7
    ref_path = []
    for t in range(5):
        cand_t = C[t]
        scores = L[t, cand_t] + np.sum((A[prev] * H[t])[None, :] * B[cand_t], axis=-1)
        prev = int(cand_t[int(np.argmax(scores))])
        ref_path.append(prev)
    assert [int(t) for t in path[0].tolist()] == ref_path


def test_lossless_fractional_q4_to_mlx_affine_conversion() -> None:
    """Verify Meta fractional_q4 -> native MLX 4-bit affine has zero requantization loss."""
    mx.random.seed(3030)
    w_fp = mx.random.normal((64, 512), dtype=mx.float32) * 0.05
    packed, scale, offset = _pack_fractional_q4(w_fp, group_size=256)
    w_ref = _dequantize_fractional_q4(packed, scale, offset, group_size=256, dtype=mx.float32)

    for dst_gs in (64, 128):
        w_u32, scales_mlx, biases_mlx = _convert_fractional_q4_to_mlx_affine(
            packed, scale, offset, src_group_size=256, dst_group_size=dst_gs, dtype=mx.float32
        )
        w_mlx = mx.dequantize(
            w_u32, scales_mlx, biases_mlx, group_size=dst_gs, bits=4, mode="affine"
        )
        mx.eval(w_ref, w_mlx)
        max_diff = float(mx.max(mx.abs(w_ref - w_mlx)).item())
        assert max_diff < 1e-6, f"Expected exact lossless conversion at gs={dst_gs}, got {max_diff}"


def test_load_muse_dflash_assistant_bf16_and_int4_and_speculative_parity(
    tmp_path: Path,
) -> None:
    """Test load_muse_dflash_assistant (BF16 + INT4 fractional_q4) + SpeculativeOrchestrator parity."""
    mx.random.seed(4242)

    # Synthetic FastMuseGlimmerModel target (6 layers, H=256, FF=512, V=256)
    target = _build_synthetic_muse_glimmer_4bit(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_layers=6,
        num_heads=4,
        num_kv_heads=2,
        head_dim=64,
    )

    # Scaled MuseDFlashConfig using exact Meta DFlash-2 architecture (5 layers, 5 taps, gs=16, conv=2)
    cfg = MuseDFlashConfig(
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=5,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        rms_norm_eps=1e-5,
        rope_theta=500000.0,
        vocab_size=256,
        max_position_embeddings=4096,
        is_causal=False,
        num_target_layers=6,
        sliding_window=64,
        use_sliding_window=True,
        layer_types=("sliding_attention",) * 5,
        block_size=8,
        mask_token_id=255,
        target_layer_ids=(0, 1, 2, 3, 4),
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=32,
        selector_top_k=8,
    )

    # 1. BF16 checkpoint (81 tensors) -> load dense AND load 4-bit quantized
    bf16_dir = _write_synthetic_muse_dflash_checkpoint(
        tmp_path / "bf16_assistant", cfg, fmt="bf16", seed=101
    )
    assert len(mx.load(str(bf16_dir / "model.safetensors"))) == 81

    drafter_bf16 = load_muse_dflash_assistant(
        bf16_dir, target_model=target, quantize_bits=None, dtype=mx.float16, strict=True
    )
    assert isinstance(drafter_bf16, DFlashBlockDrafter)
    assert isinstance(drafter_bf16, MuseDFlashDrafter)
    assert drafter_bf16.target_layer_ids == (0, 1, 2, 3, 4)
    # Parameter tree must remain 100% pure (zero target weights leaked into drafter!)
    assert not any("_target" in k or "_binding" in k for k, _ in tree_flatten(drafter_bf16.parameters()))

    drafter_q4 = load_muse_dflash_assistant(
        bf16_dir, target_model=target, quantize_bits=4, group_size=64, dtype=mx.float16, strict=True
    )
    # Verify exactly 36 projection matrices quantized and all conv/norm/selector kept unquantized
    q_linears = [
        p
        for p, m in tree_flatten(drafter_q4.leaf_modules(), is_leaf=nn.Module.is_module)
        if isinstance(m, nn.QuantizedLinear)
    ]
    assert len(q_linears) == 36
    assert isinstance(drafter_q4.layers[0].attention_conv.kernel_projection, nn.Linear)
    assert isinstance(drafter_q4.candidate_selector.hidden_projection, nn.Linear)

    # 2. INT4 fractional_q4 checkpoint (153 tensors) -> lossless native MLX 4-bit load vs dense dequant
    int4_dir = _write_synthetic_muse_dflash_checkpoint(
        tmp_path / "int4_assistant", cfg, fmt="fractional_q4", seed=101
    )
    assert len(mx.load(str(int4_dir / "model.safetensors"))) == 153

    drafter_int4_mlx = load_muse_dflash_assistant(
        int4_dir, target_model=target, quantize_bits=4, group_size=128, dtype=mx.float32, strict=True
    )
    drafter_int4_dense = load_muse_dflash_assistant(
        int4_dir, target_model=target, quantize_bits=None, dtype=mx.float32, strict=True
    )
    q_linears_int4 = [
        p
        for p, m in tree_flatten(drafter_int4_mlx.leaf_modules(), is_leaf=nn.Module.is_module)
        if isinstance(m, nn.QuantizedLinear)
    ]
    assert len(q_linears_int4) == 36

    # Verify exact numerical parity between native 4-bit MLX load and dense dequantized reference!
    prompt = [5, 17, 42, 99, 12, 88, 33, 64]
    _, _, taps = target.forward_with_taps(
        mx.array([prompt], dtype=mx.int32),
        cache=target.make_cache(),
        tap_layer_indices=drafter_int4_mlx.target_layer_ids,
    )
    logits_mlx = drafter_int4_mlx(mx.array([[64]], dtype=mx.int32), taps, block_size=7)
    logits_ref = drafter_int4_dense(mx.array([[64]], dtype=mx.int32), taps, block_size=7)
    mx.eval(logits_mlx, logits_ref)
    max_logit_diff = float(mx.max(mx.abs(logits_mlx - logits_ref)).item())
    assert max_logit_diff < 5e-4, f"INT4 MLX vs dense dequant max diff = {max_logit_diff}"

    # Verify stateful RotatingKVCache path works identically on first step
    cache_d = drafter_int4_mlx.make_cache()
    prop_stateless = drafter_int4_mlx.propose_block(64, taps, block_size=7, temp=0.0)
    prop_cached = drafter_int4_mlx.propose_block(64, taps, block_size=7, temp=0.0, cache=cache_d)
    assert prop_stateless.tokens == prop_cached.tokens
    assert len(prop_stateless.tokens) == 7
    assert prop_stateless.tier == "dflash"

    # 3. End-to-end SpeculativeOrchestrator 100.0% bit-exact greedy parity on FastMuseGlimmerModel!
    ar_res = autoregressive_generate(target, prompt, max_tokens=24, temp=0.0)
    orch = SpeculativeOrchestrator(
        target,
        neural_drafter=drafter_int4_mlx,
        tap_layer_indices=drafter_int4_mlx.target_layer_ids,
        max_spec_tokens=7,
    )
    spec_res = orch.generate(prompt, max_tokens=24, temp=0.0)
    assert spec_res.tokens == ar_res.tokens, (
        f"Greedy speculative mismatch!\nAR:   {ar_res.tokens}\nSPEC: {spec_res.tokens}"
    )
    assert spec_res.telemetry.spec_draft_tokens > 0
    assert "dflash" in spec_res.tier_counts

    # 4. Stochastic temp=0.8 Leviathan rejection sampling smoke test with CandidateSelector
    stoch_res = orch.generate(prompt, max_tokens=16, temp=0.8, top_p=0.95)
    assert len(stoch_res.tokens) == 16
    assert all(0 <= t < 256 for t in stoch_res.tokens)
