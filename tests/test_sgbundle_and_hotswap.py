"""Tests for `.sgbundle-v1` loader/validator and Primitive 2.2 zero-copy dual-adapter hot-swap.

RAM-SAFE: Uses strictly tiny synthetic MLX tensors (`< 50 MB` total RAM) so tests can
run safely alongside large active GPU processes.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from sg_infer.engine.adapters import (
    AdapterSlot,
    DualAdapterManager,
    HotSwapLoRALinear,
    NamespaceKVCachePool,
)
from sg_infer.engine.bundle import (
    APPLE_SILICON_PAGE_BYTES,
    MAX_SHARD_BYTES_CAP,
    SGBUNDLE_FORMAT,
    BundleValidationError,
    SGBundleLoader,
    SGBundleManifest,
    create_synthetic_sgbundle,
    save_page_aligned_safetensors,
    validate_sgbundle,
)

# ---------------------------------------------------------------------------
# Tiny Synthetic Decoder Model (< 5 MB RAM) for MLX Hot-Swap Tests
# ---------------------------------------------------------------------------


class _TinyAttention(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        return self.o_proj(q + 0.1 * k + 0.1 * v)


class _TinyMLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinyDecoderLayer(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.self_attn = _TinyAttention(d_model)
        self.mlp = _TinyMLP(d_model, d_ff)

    def __call__(self, x: mx.array) -> mx.array:
        x = x + self.self_attn(x)
        x = x + self.mlp(x)
        return x


class _TinyBackbone(nn.Module):
    def __init__(self, num_layers: int, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.layers = [_TinyDecoderLayer(d_model, d_ff) for _ in range(num_layers)]

    def __call__(self, x: mx.array) -> mx.array:
        for layer in self.layers:
            x = layer(x)
        return x


class _TinyCausalModel(nn.Module):
    def __init__(
        self,
        num_layers: int = 2,
        d_model: int = 64,
        d_ff: int = 128,
        vocab_size: int = 256,
        *,
        quantize_4bit: bool = True,
    ) -> None:
        super().__init__()
        self.model = _TinyBackbone(num_layers, d_model, d_ff)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        if quantize_4bit:
            nn.quantize(
                self.model,
                group_size=64,
                bits=4,
                class_predicate=lambda _, m: isinstance(m, nn.Linear),
            )

    def __call__(self, x: mx.array) -> mx.array:
        return self.lm_head(self.model(x))


def _update_manifest(bundle_dir: Path, mutator) -> None:
    manifest_path = bundle_dir / "manifest.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    mutator(data)
    manifest_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Part 1: `.sgbundle-v1` Specification Loader & Validator Tests
# ---------------------------------------------------------------------------


def test_synthetic_sgbundle_valid_load_and_loader_api(tmp_path: Path) -> None:
    bundle_dir = create_synthetic_sgbundle(tmp_path / "demo.sgbundle")

    report = validate_sgbundle(bundle_dir, verify_sha256=True, check_alignment=True)
    assert report.valid is True
    assert report.errors == []
    assert report.bundle_format == SGBUNDLE_FORMAT
    assert report.verified_sha256_files >= 10
    assert report.alignment_checks["ple/engram_table.mmap"] is True
    assert report.alignment_checks["rag/embeddings.npy"] is True
    assert report.alignment_checks["base/model-00001-of-00001.safetensors"] is True
    assert report.hardware_fit is not None
    assert report.hardware_fit.status == "OK"

    # Verify 16 KiB-padded embeddings.npy remains cleanly mmap-readable by numpy
    emb_mmap = np.load(bundle_dir / "rag" / "embeddings.npy", mmap_mode="r")
    assert emb_mmap.shape == (16, 384)
    assert emb_mmap.dtype == np.float16

    # Boot SGBundleLoader and exercise every public method
    loader = SGBundleLoader(bundle_dir)
    assert loader.manifest.bundle_format == SGBUNDLE_FORMAT
    assert loader.manifest.commercial_clean_verified is True
    assert loader.manifest.zero_teacher_verified is True
    assert loader.manifest.b9_mtp_drafter.verify_dtype == "float16"
    assert loader.manifest.b9_mtp_drafter.forbid_bf16_verify is True
    assert loader.resolve_base_path() == (bundle_dir / "base").resolve()
    assert len(loader.resolve_base_shards()) == 1

    # Round-trip manifest dataclass serialization
    roundtrip = SGBundleManifest.from_dict(loader.manifest.to_dict())
    assert roundtrip == loader.manifest

    # Load ThinkPRM adapter
    prm = loader.load_think_prm_adapter()
    assert prm.rank == 8
    assert prm.alpha == 16.0
    assert len(prm.weights) == 2 * 7 * 2  # 2 layers * 7 projs * (A, B)
    assert prm.calibration["tau_accept"] == pytest.approx(0.72)

    # Load FP16 MTP drafter weights
    mtp = loader.load_mtp_drafter_weights()
    assert "shortlist_ids" in mtp
    assert mtp["fusion_proj.weight"].dtype == mx.float16

    # Load active sleep delta via symlink
    sleep_delta = loader.load_sleep_delta()
    assert sleep_delta is not None
    assert "model.layers.0.self_attn.q_proj.lora_A.weight" in sleep_delta

    # Memory budget summary
    budget = loader.memory_budget_summary()
    assert budget["status"] == "OK"
    assert budget["recommended_metal_ws_gib"] == pytest.approx(37.44)
    assert budget["kv_q8_trigger_gib"] == pytest.approx(29.952, abs=1e-3)
    assert budget["soft_cap_gib"] == pytest.approx(33.696, abs=1e-3)
    assert budget["hard_cap_gib"] == pytest.approx(35.568, abs=1e-3)
    assert budget["runtime_heads_within_flagship_cap"] is True
    assert budget["trigger_q8_kv"] is False
    assert budget["exceeds_soft_watermark"] is False
    assert budget["exceeds_hard_cap"] is False


def test_sgbundle_refuses_bf16_verify_hard_precision_lock(tmp_path: Path) -> None:
    # 1. Explicit verify_dtype="bfloat16" MUST refuse boot
    b_bf16 = create_synthetic_sgbundle(
        tmp_path / "bf16.sgbundle", verify_dtype="bfloat16"
    )
    with pytest.raises(BundleValidationError, match="bfloat16"):
        validate_sgbundle(b_bf16)
    with pytest.raises(BundleValidationError, match="bfloat16"):
        SGBundleLoader(b_bf16)

    # 2. forbid_bf16_verify=False MUST refuse boot even when verify_dtype="float16"
    b_no_forbid = create_synthetic_sgbundle(
        tmp_path / "no_forbid.sgbundle",
        verify_dtype="float16",
        forbid_bf16_verify=False,
    )
    with pytest.raises(BundleValidationError, match="forbid_bf16_verify"):
        validate_sgbundle(b_no_forbid)

    # 3. Actual bfloat16 tensor hidden inside mtp_fp16.safetensors MUST fail at load time
    b_sneaky = create_synthetic_sgbundle(tmp_path / "sneaky_bf16.sgbundle")
    save_page_aligned_safetensors(
        b_sneaky / "drafter" / "mtp_fp16.safetensors",
        {"bad_weight": mx.ones((16, 16), dtype=mx.bfloat16)},
    )
    loader = SGBundleLoader(b_sneaky, verify_sha256=False)
    with pytest.raises(BundleValidationError, match="bfloat16"):
        loader.load_mtp_drafter_weights()


def test_sgbundle_refuses_non_commercial_license_and_teacher_flags(
    tmp_path: Path,
) -> None:
    # 1. commercial_clean_verified=False
    b1 = create_synthetic_sgbundle(
        tmp_path / "nc1.sgbundle", commercial_clean_verified=False
    )
    with pytest.raises(BundleValidationError, match="commercial_clean_verified"):
        validate_sgbundle(b1)

    # 2. zero_teacher_verified=False
    b2 = create_synthetic_sgbundle(
        tmp_path / "nc2.sgbundle", zero_teacher_verified=False
    )
    with pytest.raises(BundleValidationError, match="zero_teacher_verified"):
        validate_sgbundle(b2)

    # 3. Non-commercial license string even if commercial_clean_verified=True
    b3 = create_synthetic_sgbundle(
        tmp_path / "nc3.sgbundle",
        license="mistral-non-commercial-eval-only",
        commercial_clean_verified=True,
    )
    with pytest.raises(BundleValidationError, match="license"):
        validate_sgbundle(b3)

    # 4. Wrong bundle_format
    b4 = create_synthetic_sgbundle(tmp_path / "bad_fmt.sgbundle")
    _update_manifest(b4, lambda d: d.__setitem__("bundle_format", "sgbundle-v0"))
    with pytest.raises(BundleValidationError, match="bundle_format"):
        validate_sgbundle(b4)


def test_sgbundle_refuses_sha256_tampering(tmp_path: Path) -> None:
    bdir = create_synthetic_sgbundle(tmp_path / "tampered.sgbundle")

    # Flip 1 byte in base shard without updating manifest
    shard = bdir / "base" / "model-00001-of-00001.safetensors"
    raw = bytearray(shard.read_bytes())
    raw[-1] ^= 0xFF
    shard.write_bytes(bytes(raw))

    with pytest.raises(BundleValidationError, match="SHA-256 mismatch"):
        validate_sgbundle(bdir, verify_sha256=True)

    # Empty sha256_manifest must also be rejected when verify_sha256=True
    b_empty = create_synthetic_sgbundle(tmp_path / "empty_sha.sgbundle")
    _update_manifest(b_empty, lambda d: d.__setitem__("sha256_manifest", {}))
    with pytest.raises(BundleValidationError, match="sha256_manifest is empty"):
        validate_sgbundle(b_empty, verify_sha256=True)

    # Path traversal inside sha256_manifest must be rejected
    b_trav = create_synthetic_sgbundle(tmp_path / "trav.sgbundle")
    _update_manifest(
        b_trav,
        lambda d: d["sha256_manifest"].__setitem__("../outside.bin", "0" * 64),
    )
    with pytest.raises(BundleValidationError, match="escapes bundle root"):
        validate_sgbundle(b_trav, verify_sha256=True)


def test_sgbundle_refuses_shard_exceeding_8gib(tmp_path: Path) -> None:
    bdir = create_synthetic_sgbundle(tmp_path / "oversized.sgbundle")

    # Create a 0-block APFS sparse file whose st_size is 8 GiB + 16 KiB (uses 0 RAM & 0 disk!)
    giant_shard = bdir / "base" / "model-00002-of-00002.safetensors"
    with open(giant_shard, "wb") as fh:
        fh.truncate(MAX_SHARD_BYTES_CAP + APPLE_SILICON_PAGE_BYTES)

    assert giant_shard.stat().st_size == MAX_SHARD_BYTES_CAP + APPLE_SILICON_PAGE_BYTES

    with pytest.raises(BundleValidationError, match="exceeds 8 GiB cap"):
        validate_sgbundle(bdir, verify_sha256=False, override_base_weights_gib=16.83)

    # Also refuse manifest declaring max_shard_bytes > 8 GiB
    b_bad_cap = create_synthetic_sgbundle(
        tmp_path / "bad_cap.sgbundle", max_shard_bytes=MAX_SHARD_BYTES_CAP + 1024
    )
    with pytest.raises(BundleValidationError, match="exceeds hard 8 GiB shard cap"):
        validate_sgbundle(b_bad_cap)


def test_sgbundle_checks_16kb_mmap_table_alignment(tmp_path: Path) -> None:
    b_unaligned = create_synthetic_sgbundle(
        tmp_path / "unaligned.sgbundle", page_align=False, include_ple=True
    )

    with pytest.raises(BundleValidationError) as exc_info:
        validate_sgbundle(b_unaligned, check_alignment=True)

    report = exc_info.value.report
    assert report is not None
    assert report.alignment_checks["ple/engram_table.mmap"] is False
    assert report.alignment_checks["rag/embeddings.npy"] is False

    # Disabling alignment check lets the rest of validation succeed
    ok_report = validate_sgbundle(b_unaligned, check_alignment=False)
    assert ok_report.valid is True


def test_sgbundle_hardware_fit_watermarks_m5_pro(tmp_path: Path) -> None:
    bdir = create_synthetic_sgbundle(tmp_path / "hwfit.sgbundle")

    # 1. Gemma-4-26B-A4B @ 64K (~19.0 GiB total vs 37.44 GiB WS) -> OK
    r_ok = validate_sgbundle(
        bdir,
        override_base_weights_gib=16.83,
        estimated_kv_gib=1.70,
        estimated_scratch_gib=0.50,
    )
    assert r_ok.valid is True
    assert r_ok.hardware_fit is not None
    assert r_ok.hardware_fit.status == "OK"
    assert r_ok.hardware_fit.trigger_q8_kv is False
    assert r_ok.hardware_fit.exceeds_soft_watermark is False

    # 2. Muse-Glimmer-30B @ 64K FP16 (~31.53 GiB: >= 80% 29.952 GiB, <= 90% 33.696 GiB) -> Q8_KV_TRIGGERED
    r_q8 = validate_sgbundle(
        bdir,
        override_base_weights_gib=18.03,
        estimated_kv_gib=13.00,
        estimated_scratch_gib=0.50,
    )
    assert r_q8.valid is True
    assert r_q8.hardware_fit is not None
    assert r_q8.hardware_fit.status == "Q8_KV_TRIGGERED"
    assert r_q8.hardware_fit.trigger_q8_kv is True
    assert r_q8.hardware_fit.exceeds_soft_watermark is False
    assert any("80% Q8 KV" in w for w in r_q8.warnings)

    # 3. Soft watermark breach (~34.5 GiB: > 90% 33.696 GiB, <= 95% 35.568 GiB) -> warning
    r_soft = validate_sgbundle(
        bdir,
        override_base_weights_gib=20.0,
        estimated_kv_gib=14.0,
        estimated_scratch_gib=0.5,
    )
    assert r_soft.valid is True
    assert r_soft.hardware_fit is not None
    assert r_soft.hardware_fit.status == "SOFT_WATERMARK_EXCEEDED"
    assert r_soft.hardware_fit.exceeds_soft_watermark is True
    assert r_soft.hardware_fit.exceeds_hard_cap is False
    assert any("90% soft watermark" in w for w in r_soft.warnings)

    # 4. Mistral 5 Nano 95B-A7B (~54.7 GiB > 95% hard cap 35.568 GiB) -> REFUSE BOOT
    with pytest.raises(BundleValidationError, match="Hardware Fit Hard Cap") as exc_info:
        validate_sgbundle(
            bdir,
            override_base_weights_gib=53.40,
            estimated_kv_gib=0.76,
            estimated_scratch_gib=0.50,
        )
    assert exc_info.value.report is not None
    assert exc_info.value.report.hardware_fit is not None
    assert exc_info.value.report.hardware_fit.status == "HARD_CAP_EXCEEDED"
    assert exc_info.value.report.hardware_fit.exceeds_hard_cap is True


# ---------------------------------------------------------------------------
# Part 2: Primitive 2.2 Zero-Copy Dual-Adapter Hot-Swap Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_bias", [False, True])
@pytest.mark.parametrize("dtype", [mx.float32, mx.float16])
def test_hotswap_lora_exact_parity_nn_linear(use_bias: bool, dtype: mx.Dtype) -> None:
    mx.random.seed(1234)
    d_in, d_out, rank, alpha = 128, 64, 8, 16.0

    base = nn.Linear(d_in, d_out, bias=use_bias)
    base.weight = base.weight.astype(dtype)
    if use_bias:
        base.bias = base.bias.astype(dtype)
    orig_weight_ref = base.weight

    wrapper = HotSwapLoRALinear(base, layer_name="layers.0.self_attn.q_proj")
    assert wrapper.base is base
    assert wrapper.base.weight is orig_weight_ref  # Zero base weight copy!
    assert wrapper.in_features == d_in
    assert wrapper.out_features == d_out

    lora_a = (mx.random.normal((rank, d_in)) * 0.1).astype(dtype)
    lora_b = (mx.random.normal((d_out, rank)) * 0.1).astype(dtype)
    wrapper.load_slot(
        AdapterSlot.THINK_PRM,
        lora_a,
        lora_b,
        alpha=alpha,
        rank=rank,
        dtype=dtype,
        eval_immediately=True,
    )

    # Also load a second slot in MLX-LM transposed layout ([d_in, r], [r, d_out])
    r2, alpha2 = 4, 12.0
    lora_a2_t = (mx.random.normal((d_in, r2)) * 0.1).astype(dtype)
    lora_b2_t = (mx.random.normal((r2, d_out)) * 0.1).astype(dtype)
    wrapper.load_slot(
        AdapterSlot.SLEEP_DELTA,
        lora_a2_t,
        lora_b2_t,
        alpha=alpha2,
        rank=r2,
        dtype=dtype,
        eval_immediately=True,
    )
    assert wrapper.slot_bank[AdapterSlot.SLEEP_DELTA][0].shape == (r2, d_in)
    assert wrapper.slot_bank[AdapterSlot.SLEEP_DELTA][1].shape == (d_out, r2)

    for shape in ((4, d_in), (2, 5, d_in)):
        x = (mx.random.normal(shape) * 0.5).astype(dtype)

        # 1. NONE slot -> bit-exact match with untouched base(x)
        wrapper.set_active_slot(AdapterSlot.NONE)
        y_none = wrapper(x)
        y_base = base(x)
        mx.eval(y_none, y_base)
        assert float(mx.max(mx.abs(y_none - y_base)).item()) == 0.0

        # 2. THINK_PRM slot -> exact parity vs manually merged W + (alpha/r) * B @ A
        wrapper.set_active_slot(AdapterSlot.THINK_PRM)
        y_prm = wrapper.forward(x)
        scale = alpha / rank
        w_merged = base.weight.astype(mx.float32) + scale * (
            lora_b.astype(mx.float32) @ lora_a.astype(mx.float32)
        )
        y_ref = x.astype(mx.float32) @ w_merged.T
        if use_bias:
            y_ref = y_ref + base.bias.astype(mx.float32)
        mx.eval(y_prm, y_ref)

        max_err = float(mx.max(mx.abs(y_prm.astype(mx.float32) - y_ref)).item())
        # Apple M5 NAX uses TF32-like mantissa for FP32 GPU GEMM (~1e-3); verify exact IEEE FP32 on CPU too
        tol = 2.5e-3 if dtype == mx.float32 else 1.5e-2
        assert max_err < tol, f"Linear parity diff {max_err} >= {tol} (dtype={dtype})"

        if dtype == mx.float32:
            with mx.stream(mx.cpu):
                y_prm_cpu = wrapper.forward(x)
                w_m_cpu = base.weight + scale * (lora_b @ lora_a)
                y_ref_cpu = x @ w_m_cpu.T + (base.bias if use_bias else 0.0)
                mx.eval(y_prm_cpu, y_ref_cpu)
                cpu_err = float(mx.max(mx.abs(y_prm_cpu - y_ref_cpu)).item())
                assert cpu_err < 1e-5, f"IEEE FP32 CPU linear parity diff {cpu_err} >= 1e-5"

        # 3. SLEEP_DELTA slot -> exact parity vs manually merged W + (alpha2/r2) * B2 @ A2
        wrapper.set_active_slot(AdapterSlot.SLEEP_DELTA)
        y_sleep = wrapper(x)
        w_merged2 = base.weight.astype(mx.float32) + (alpha2 / r2) * (
            mx.transpose(lora_b2_t).astype(mx.float32)
            @ mx.transpose(lora_a2_t).astype(mx.float32)
        )
        y_ref2 = x.astype(mx.float32) @ w_merged2.T
        if use_bias:
            y_ref2 = y_ref2 + base.bias.astype(mx.float32)
        mx.eval(y_sleep, y_ref2)
        max_err2 = float(mx.max(mx.abs(y_sleep.astype(mx.float32) - y_ref2)).item())
        assert max_err2 < tol


@pytest.mark.parametrize("use_bias", [False, True])
@pytest.mark.parametrize("dtype", [mx.float32, mx.float16])
def test_hotswap_lora_exact_parity_quantized_linear_4bit(
    use_bias: bool, dtype: mx.Dtype
) -> None:
    mx.random.seed(5678)
    d_in, d_out, rank, alpha = 128, 64, 8, 16.0

    lin = nn.Linear(d_in, d_out, bias=use_bias)
    lin.weight = lin.weight.astype(dtype)
    if use_bias:
        lin.bias = lin.bias.astype(dtype)
    ql = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=4, mode="affine")
    mx.eval(ql.weight, ql.scales, ql.biases)

    orig_q_weight = ql.weight
    orig_scales = ql.scales
    orig_biases = ql.biases

    wrapper = HotSwapLoRALinear(ql, layer_name="layers.0.mlp.down_proj")
    # Base QuantizedLinear stays strictly frozen, untouched, NEVER dequantized or copied!
    assert wrapper.base is ql
    assert isinstance(wrapper.base, nn.QuantizedLinear)
    assert wrapper.base.weight is orig_q_weight
    assert wrapper.base.weight.dtype == mx.uint32
    assert wrapper.base.scales is orig_scales
    assert wrapper.base.biases is orig_biases

    lora_a = (mx.random.normal((rank, d_in)) * 0.1).astype(dtype)
    lora_b = (mx.random.normal((d_out, rank)) * 0.1).astype(dtype)
    wrapper.load_slot(
        AdapterSlot.THINK_PRM,
        lora_a,
        lora_b,
        alpha=alpha,
        rank=rank,
        dtype=dtype,
        eval_immediately=True,
    )

    x = (mx.random.normal((2, 6, d_in)) * 0.5).astype(dtype)

    # 1. NONE slot -> bit-exact match with pure 4-bit quantized_matmul
    wrapper.set_active_slot(AdapterSlot.NONE)
    y_none = wrapper(x)
    y_base = ql(x)
    mx.eval(y_none, y_base)
    assert float(mx.max(mx.abs(y_none - y_base)).item()) == 0.0

    # 2. THINK_PRM slot -> exact parity vs dequantized W_deq + (alpha/r) * B @ A
    wrapper.set_active_slot(AdapterSlot.THINK_PRM)
    y_prm = wrapper(x)

    w_deq = mx.dequantize(
        ql.weight,
        ql.scales,
        ql.biases,
        group_size=ql.group_size,
        bits=ql.bits,
        mode=ql.mode,
    ).astype(mx.float32)
    w_merged = w_deq + (alpha / rank) * (
        lora_b.astype(mx.float32) @ lora_a.astype(mx.float32)
    )
    y_ref = x.astype(mx.float32) @ w_merged.T
    if use_bias:
        y_ref = y_ref + ql.bias.astype(mx.float32)
    mx.eval(y_prm, y_ref)

    max_err = float(mx.max(mx.abs(y_prm.astype(mx.float32) - y_ref)).item())
    # Apple M5 NAX uses TF32-like mantissa for FP32 GPU GEMM (~1e-3); verify exact IEEE FP32 on CPU too
    tol = 2.5e-3 if dtype == mx.float32 else 2.0e-2
    assert max_err < tol, f"Q4 parity diff {max_err} >= {tol} (dtype={dtype})"

    if dtype == mx.float32:
        with mx.stream(mx.cpu):
            y_prm_cpu = wrapper(x)
            w_deq_cpu = mx.dequantize(
                ql.weight,
                ql.scales,
                ql.biases,
                group_size=ql.group_size,
                bits=ql.bits,
                mode=ql.mode,
            )
            w_m_cpu = w_deq_cpu + (alpha / rank) * (lora_b @ lora_a)
            y_ref_cpu = x @ w_m_cpu.T + (ql.bias if use_bias else 0.0)
            mx.eval(y_prm_cpu, y_ref_cpu)
            cpu_err = float(mx.max(mx.abs(y_prm_cpu - y_ref_cpu)).item())
            assert cpu_err < 1e-5, f"IEEE FP32 CPU Q4 parity diff {cpu_err} >= 1e-5"

    # Base remained packed 4-bit throughout
    assert wrapper.base.weight is orig_q_weight
    assert wrapper.base.weight.dtype == mx.uint32


def test_dual_adapter_manager_with_sgbundle_adapters(tmp_path: Path) -> None:
    bundle_dir = create_synthetic_sgbundle(
        tmp_path / "e2e.sgbundle",
        hidden_size=64,
        intermediate_size=128,
        num_layers=2,
        lora_rank=8,
        lora_alpha=16.0,
    )
    loader = SGBundleLoader(bundle_dir)
    prm_bundle = loader.load_think_prm_adapter()
    sleep_weights = loader.load_sleep_delta()
    assert sleep_weights is not None

    model = _TinyCausalModel(num_layers=2, d_model=64, d_ff=128, quantize_4bit=True)
    mx.eval(model.parameters())

    manager = DualAdapterManager()
    n_wrapped = manager.attach(model)
    assert n_wrapped == 2 * 7  # 2 layers * 7 target projections
    assert not isinstance(model.lm_head, HotSwapLoRALinear)
    assert manager.kv_pool.num_layers == 2

    # Warm up MLX runtime once before measuring pinned slot load latency
    mx.eval(mx.zeros((4, 4), dtype=mx.float16))

    prm_meta = manager.load_slot(
        AdapterSlot.THINK_PRM,
        prm_bundle.weights,
        alpha=prm_bundle.alpha,
        rank=prm_bundle.rank,
    )
    assert prm_meta["matched_layers"] == 14
    assert prm_meta["load_ms"] < 50.0  # Generous CI bound; typically < 2 ms

    sleep_meta = manager.load_slot(
        AdapterSlot.SLEEP_DELTA,
        sleep_weights,
        alpha=16.0,
        rank=8,
    )
    assert sleep_meta["matched_layers"] == 1

    x = mx.random.normal((1, 4, 64)).astype(mx.float16)
    manager.set_active_slot(AdapterSlot.NONE)
    assert manager.active_kv_namespace == "gen"
    y_none = model(x)

    with manager.use_slot(AdapterSlot.THINK_PRM):
        assert manager.active_slot == AdapterSlot.THINK_PRM
        assert manager.active_kv_namespace == "prm"
        y_prm = model(x)

    # Context manager restored both slot and namespace
    assert manager.active_slot == AdapterSlot.NONE
    assert manager.active_kv_namespace == "gen"
    y_none_after = model(x)

    manager.set_active_slot(AdapterSlot.SLEEP_DELTA)
    assert manager.active_kv_namespace == "sleep"
    y_sleep = model(x)

    mx.eval(y_none, y_prm, y_none_after, y_sleep)
    assert float(mx.max(mx.abs(y_none - y_none_after)).item()) == 0.0
    assert float(mx.max(mx.abs(y_prm - y_none)).item()) > 1e-4
    assert float(mx.max(mx.abs(y_sleep - y_none)).item()) > 1e-5
    assert float(mx.max(mx.abs(y_prm - y_sleep)).item()) > 1e-4


def test_100x_hotswap_sla_and_zero_kv_cache_corruption() -> None:
    """Acceptance test (Spec Section 6): 100x NONE <-> THINK_PRM toggles,
    median swap latency < 1.0 ms (SLA < 7.0 ms), and 0 KV-cache corruption across
    'gen', 'prm', and 'sleep' namespaces on a 28-layer (196-projection) model!
    """
    mx.random.seed(9001)
    num_layers = 28
    d_model = 64
    d_ff = 64
    rank = 8
    alpha = 16.0

    # 28 layers * 7 projections = 196 wrapped 4-bit layers (< 10 MB RAM!)
    model = _TinyCausalModel(
        num_layers=num_layers,
        d_model=d_model,
        d_ff=d_ff,
        vocab_size=128,
        quantize_4bit=True,
    )
    mx.eval(model.parameters())

    manager = DualAdapterManager()
    wrapped_count = manager.attach(model)
    assert wrapped_count == num_layers * 7
    assert manager.kv_pool.num_layers == num_layers

    # Populate THINK_PRM slot weights for all 196 projections
    weights: dict[str, mx.array] = {}
    for layer_idx in range(num_layers):
        prefix = f"model.layers.{layer_idx}"
        for sub, proj in (
            ("self_attn", "q_proj"),
            ("self_attn", "k_proj"),
            ("self_attn", "v_proj"),
            ("self_attn", "o_proj"),
            ("mlp", "gate_proj"),
            ("mlp", "up_proj"),
            ("mlp", "down_proj"),
        ):
            weights[f"{prefix}.{sub}.{proj}.lora_A.weight"] = (
                mx.random.normal((rank, d_model)) * 0.02
            ).astype(mx.float16)
            weights[f"{prefix}.{sub}.{proj}.lora_B.weight"] = (
                mx.random.normal((d_model, rank)) * 0.02
            ).astype(mx.float16)

    mx.eval(*weights.values())
    t_load_start = time.perf_counter_ns()
    meta = manager.load_slot(AdapterSlot.THINK_PRM, weights, alpha=alpha, rank=rank)
    load_elapsed_ms = (time.perf_counter_ns() - t_load_start) / 1e6
    assert meta["matched_layers"] == wrapped_count
    assert load_elapsed_ms < 50.0

    # 1. Populate active conversation "gen" KV cache across all 28 layers
    manager.set_active_slot(AdapterSlot.NONE)
    assert manager.active_kv_namespace == "gen"
    gen_caches = manager.kv_pool.active_cache()
    for layer_idx, cache in enumerate(gen_caches):
        k_gen = (
            mx.full((1, 2, 16, 16), float(layer_idx + 1), dtype=mx.float16)
            + mx.random.normal((1, 2, 16, 16)).astype(mx.float16) * 0.01
        )
        v_gen = (
            mx.full((1, 2, 16, 16), float(-(layer_idx + 1)), dtype=mx.float16)
            + mx.random.normal((1, 2, 16, 16)).astype(mx.float16) * 0.01
        )
        cache.update_and_fetch(k_gen, v_gen)

    # Also populate "sleep" namespace to prove 3-way isolation
    sleep_caches = manager.kv_pool.get_cache("sleep")
    sleep_caches[0].update_and_fetch(
        mx.ones((1, 2, 4, 16), dtype=mx.float16) * 7.0,
        mx.ones((1, 2, 4, 16), dtype=mx.float16) * 9.0,
    )

    gen_fp_before = manager.kv_pool.snapshot_fingerprint("gen")
    sleep_fp_before = manager.kv_pool.snapshot_fingerprint("sleep")
    assert all(layer["offset"] == 16 for layer in gen_fp_before["layers"])

    # 2. Execute 100x consecutive NONE <-> THINK_PRM toggles while mutating & resetting "prm" KV
    for step in range(100):
        manager.set_active_slot(AdapterSlot.THINK_PRM)
        assert manager.active_kv_namespace == "prm"
        prm_caches = manager.kv_pool.active_cache()
        # Write adversarial values into layer 0 & last layer of "prm" namespace
        k_prm = mx.full((1, 2, 3, 16), float(1000 + step), dtype=mx.float16)
        v_prm = mx.full((1, 2, 3, 16), float(-1000 - step), dtype=mx.float16)
        prm_caches[0].update_and_fetch(k_prm, v_prm)
        prm_caches[-1].update_and_fetch(k_prm, v_prm)
        if step % 10 == 9:
            # Evicting/resetting "prm" must NEVER touch "gen" or "sleep"
            manager.kv_pool.reset_namespace("prm")

        manager.set_active_slot(AdapterSlot.NONE)
        assert manager.active_kv_namespace == "gen"

    # 3. Verify 0 KV-cache corruption & strict namespace isolation
    assert manager.kv_pool.assert_isolated("gen", "prm") is True
    assert manager.kv_pool.assert_isolated("gen", "sleep") is True
    assert manager.kv_pool.assert_isolated("prm", "sleep") is True

    gen_fp_after = manager.kv_pool.snapshot_fingerprint("gen")
    sleep_fp_after = manager.kv_pool.snapshot_fingerprint("sleep")
    assert gen_fp_after == gen_fp_before
    assert sleep_fp_after == sleep_fp_before

    # 4. Measure 100x consecutive hot-swap latency SLA on all 196 projections
    sla = manager.verify_hotswap_sla(n_toggles=100, target_slot=AdapterSlot.THINK_PRM)
    assert sla["n_toggles"] == 100
    assert sla["wrapped_layers"] == wrapped_count
    assert sla["passed"] is True
    assert sla["median_ms"] < 1.0, f"median swap {sla['median_ms']} ms >= 1.0 ms"
    assert sla["p99_ms"] < 7.0, f"p99 swap {sla['p99_ms']} ms >= 7.0 ms SLA"


def test_namespace_kv_cache_pool_validation_and_isolation() -> None:
    pool = NamespaceKVCachePool(num_layers=2)
    assert pool.active_namespace == "gen"

    with pytest.raises(ValueError, match="Invalid kv_namespace"):
        pool.get_cache("invalid")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Invalid kv_namespace"):
        pool.switch_namespace("unknown")  # type: ignore[arg-type]

    gen_c = pool.get_cache("gen")
    prm_c = pool.get_cache("prm")
    sleep_c = pool.get_cache("sleep")
    assert gen_c is not prm_c
    assert gen_c is not sleep_c
    assert prm_c is not sleep_c
    assert pool.assert_isolated("gen", "prm") is True
    assert pool.assert_isolated("gen", "sleep") is True
    assert pool.assert_isolated("prm", "sleep") is True
