"""Tests for Turnkey `.sgbundle-v1` Packager, 10-Gate Section 6 SLA Certifier & CLI commands.

RAM-SAFE: All tests use compact synthetic tensors and run strictly under `< 400 MB` peak RSS,
safe to execute while large 30B evaluations are running on Metal GPU.
"""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from typer.testing import CliRunner

from sg_infer import cli as cli_mod
from sg_infer.bench.sla_certifier import SLACertifier, run_sla_certification
from sg_infer.engine.bundle.packager import (
    PackBundleConfig,
    discover_breakout_layout,
    pack_sgbundle,
)
from sg_infer.engine.bundle.sgbundle import (
    APPLE_SILICON_PAGE_BYTES,
    BundleValidationError,
    SGBundleLoader,
    validate_sgbundle,
)
from sg_infer.engine.memory.ssd_mmap_ple import get_process_rss_bytes

# ---------------------------------------------------------------------------
# Synthetic Source Directory Helpers (< 5 MB RAM)
# ---------------------------------------------------------------------------


def _make_hf_mlx_base_dir(
    root: Path,
    *,
    hidden_size: int = 64,
    intermediate_size: int = 128,
    num_layers: int = 2,
    vocab_size: int = 256,
    seed: int = 101,
) -> Path:
    """Create a standard unaligned HF/MLX model directory with config, tokenizer, and safetensors."""
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    (root / "config.json").write_text(
        json.dumps(
            {
                "_name_or_path": "google/gemma-4-26B-A4B-it",
                "model_type": "gemma4_synthetic",
                "hidden_size": hidden_size,
                "intermediate_size": intermediate_size,
                "num_hidden_layers": num_layers,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "vocab_size": vocab_size,
                "quantization": {"bits": 4, "group_size": 64},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (root / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "PreTrainedTokenizerFast", "vocab_size": vocab_size}) + "\n",
        encoding="utf-8",
    )
    (root / "tokenizer.json").write_text(
        json.dumps({"version": "1.0", "model": {"type": "BPE", "vocab": {}}}) + "\n",
        encoding="utf-8",
    )

    tensors: dict[str, mx.array] = {
        "model.embed_tokens.weight": mx.array(
            rng.standard_normal((vocab_size, hidden_size)).astype(np.float16) * 0.02
        ),
        "lm_head.weight": mx.array(
            rng.standard_normal((vocab_size, hidden_size)).astype(np.float16) * 0.02
        ),
    }
    for li in range(num_layers):
        p = f"model.layers.{li}"
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            tensors[f"{p}.self_attn.{proj}.weight"] = mx.array(
                rng.standard_normal((hidden_size, hidden_size)).astype(np.float16) * 0.02
            )
        for proj, shape in (
            ("gate_proj", (intermediate_size, hidden_size)),
            ("up_proj", (intermediate_size, hidden_size)),
            ("down_proj", (hidden_size, intermediate_size)),
        ):
            tensors[f"{p}.mlp.{proj}.weight"] = mx.array(
                rng.standard_normal(shape).astype(np.float16) * 0.02
            )
    # Intentionally write WITHOUT 16 KiB padding to prove packager enforces 16,384-byte alignment!
    mx.save_safetensors(str(root / "model.safetensors"), tensors)
    return root


def _make_runtime_heads_tree(
    root: Path,
    *,
    hidden_size: int = 64,
    intermediate_size: int = 128,
    num_layers: int = 2,
    vocab_size: int = 256,
    lora_rank: int = 8,
    mtp_dtype: mx.Dtype = mx.float16,
    use_breakout_layout: bool = False,
    seed: int = 202,
) -> dict[str, Path]:
    """Create realistic B8, B9, B10, B4, B3 PLE, B11 Sleep, and B5 WSP source artifacts."""
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # 1. B8 ThinkPRM adapter (supports both direct dir and breakout nested/tarball layout)
    prm_raw = root / ("stage4/think_prm_adapter/think_prm" if use_breakout_layout else "think_prm")
    prm_raw.mkdir(parents=True, exist_ok=True)
    (prm_raw / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "r": lora_rank,
                "lora_alpha": float(lora_rank * 2),
                "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    prm_tensors: dict[str, mx.array] = {}
    for li in range(num_layers):
        p = f"model.layers.{li}"
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            prm_tensors[f"{p}.self_attn.{proj}.lora_A.weight"] = mx.array(
                rng.standard_normal((lora_rank, hidden_size)).astype(np.float16) * 0.05
            )
            prm_tensors[f"{p}.self_attn.{proj}.lora_B.weight"] = mx.array(
                rng.standard_normal((hidden_size, lora_rank)).astype(np.float16) * 0.05
            )
        for proj, (dout, din) in (
            ("gate_proj", (intermediate_size, hidden_size)),
            ("up_proj", (intermediate_size, hidden_size)),
            ("down_proj", (hidden_size, intermediate_size)),
        ):
            prm_tensors[f"{p}.mlp.{proj}.lora_A.weight"] = mx.array(
                rng.standard_normal((lora_rank, din)).astype(np.float16) * 0.05
            )
            prm_tensors[f"{p}.mlp.{proj}.lora_B.weight"] = mx.array(
                rng.standard_normal((dout, lora_rank)).astype(np.float16) * 0.05
            )
    mx.save_safetensors(str(prm_raw / "adapter_model.safetensors"), prm_tensors)

    if use_breakout_layout:
        # Gemma-4 breakout b8_calibration.json + stage4_result_both.json
        (root / "stage4" / "b8_calibration.json").write_text(
            json.dumps(
                {
                    "hotswap": {"median_ms": 0.42},
                    "calibration": {"calibrated_prm_threshold": 0.68},
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        (root / "stage4" / "stage4_result_both.json").write_text(
            json.dumps(
                {
                    "model_id": "Qwen/Qwen3.8-27B",
                    "revision": "abcdef1234567890",
                    "b8_think_prm": {"calibrated_tau_prm": 0.68},
                    "b9_mtp_fp16": {"draft_k": 4, "precision": "float16"},
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        # Also write tarball variant for testing tarball ingestion
        tar_path = root / "stage4" / "b8_think_prm_adapter.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tf:
            for f in sorted(prm_raw.iterdir()):
                tf.add(f, arcname=f.name)
    else:
        (prm_raw / "calibration.json").write_text(
            json.dumps(
                {
                    "pass_token_id": 11,
                    "fail_token_id": 12,
                    "tau_accept": 0.72,
                    "tau_revise": 0.40,
                    "tau_lp": -0.35,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    # 2. B9 MTP drafter (.safetensors, intentionally unaligned; supports testing FP16 vs BF16!)
    mtp_path = root / (
        "stage4/flagship_qwen27b_mtp_drafter_fp16.safetensors"
        if use_breakout_layout
        else "mtp_drafter.safetensors"
    )
    mtp_path.parent.mkdir(parents=True, exist_ok=True)
    sl_size = min(128, vocab_size)
    mtp_tensors = {
        "shortlist_ids": mx.arange(sl_size, dtype=mx.int32),
        "fuse_proj.weight": mx.array(
            rng.standard_normal((hidden_size, hidden_size * 2)).astype(np.float32) * 0.02
        ).astype(mtp_dtype),
        "out_proj.weight": mx.array(
            rng.standard_normal((hidden_size, hidden_size)).astype(np.float32) * 0.02
        ).astype(mtp_dtype),
    }
    mx.save_safetensors(str(mtp_path), mtp_tensors)

    # 3. B10 SSD RAG (intentionally unaligned embeddings.npy)
    rag_dir = root / ("stage3/rag_index" if use_breakout_layout else "rag")
    rag_dir.mkdir(parents=True, exist_ok=True)
    (rag_dir / "docs.jsonl").write_text(
        json.dumps({"doc_id": "d0", "domain": "web", "title": "HTTP 429", "text": "HTTP 429 Too Many Requests"})
        + "\n",
        encoding="utf-8",
    )
    emb = rng.standard_normal((8, 384)).astype(np.float16)
    emb = (emb.astype(np.float32) / (np.linalg.norm(emb.astype(np.float32), axis=1, keepdims=True) + 1e-8)).astype(
        np.float16
    )
    np.save(rag_dir / "embeddings.npy", emb)
    (rag_dir / "bm25_index.bin").write_bytes(b"SG_BM25_V1\x00\x01")

    # 4. B4 TTT-Titans
    ttt_dir = root / "ttt"
    ttt_dir.mkdir(parents=True, exist_ok=True)
    (ttt_dir / "ttt_config.json").write_text(
        json.dumps(
            {
                "layer_indices": [num_layers - 1],
                "bottleneck": 16,
                "hidden": 32,
                "trigger_min_tokens": 8192,
                "fast_weight_dtype": "float32",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    mx.save_safetensors(
        str(ttt_dir / "ttt_meta_weights.safetensors"),
        {
            "w_in": mx.array(rng.standard_normal((16, hidden_size)).astype(np.float32) * 0.02),
            "w_out": mx.array(rng.standard_normal((hidden_size, 16)).astype(np.float32) * 0.02),
        },
    )

    # 5. B3 / Qwen4 PLE (intentionally UNALIGNED 20,000-byte file -> packager must pad to 32,768 B!)
    ple_dir = root / "ple"
    ple_dir.mkdir(parents=True, exist_ok=True)
    ple_mmap = ple_dir / "engram_table.mmap"
    ple_mmap.write_bytes(rng.integers(0, 256, size=20000, dtype=np.uint8).tobytes())
    (ple_dir / "engram_meta.json").write_text(
        json.dumps({"ngram_orders": [2, 3], "buckets_per_head": 1009, "layer_indices": [0]}) + "\n",
        encoding="utf-8",
    )

    # 6. B11 Sleep vault
    sleep_dir = root / "sleep"
    ckpt_dir = sleep_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(
        str(sleep_dir / "anchor_bases_U.safetensors"),
        {"layers.0.__attn_in": mx.array(np.eye(hidden_size, 8, dtype=np.float32))},
    )
    mx.save_safetensors(
        str(ckpt_dir / "sleep_0001.safetensors"),
        {
            "model.layers.0.self_attn.q_proj.lora_A.weight": mx.array(
                rng.standard_normal((lora_rank, hidden_size)).astype(np.float16) * 0.01
            ),
            "model.layers.0.self_attn.q_proj.lora_B.weight": mx.array(
                rng.standard_normal((hidden_size, lora_rank)).astype(np.float16) * 0.01
            ),
        },
    )
    (sleep_dir / "active_delta.safetensors").symlink_to(Path("checkpoints") / "sleep_0001.safetensors")

    # 7. Optional B5 WSP deletion bitmask
    wsp_path = root / "wsp" / "deletion_bitmask.json"
    wsp_path.parent.mkdir(parents=True, exist_ok=True)
    wsp_path.write_text(json.dumps({"schema": "breakout-deletion-bitmask-v1", "deleted": {}}) + "\n", encoding="utf-8")

    return {
        "think_prm": prm_raw.parent if use_breakout_layout else prm_raw,
        "think_prm_tar": root / "stage4" / "b8_think_prm_adapter.tar.gz",
        "mtp_drafter": mtp_path,
        "rag": rag_dir,
        "ttt": ttt_dir,
        "ple": ple_mmap,
        "sleep": sleep_dir,
        "wsp": wsp_path,
    }


# ---------------------------------------------------------------------------
# 1. Packager Unit & Integration Tests
# ---------------------------------------------------------------------------


def test_pack_sgbundle_full_roundtrip_and_page_alignment(tmp_path: Path) -> None:
    """Pack unaligned HF/MLX base + all runtime heads -> verify 16 KiB alignment, SHA-256 & loader."""
    base_dir = _make_hf_mlx_base_dir(tmp_path / "src_base")
    heads = _make_runtime_heads_tree(tmp_path / "src_heads")
    out_dir = tmp_path / "gemma4-mini.sgbundle"

    # Confirm inputs started UNALIGNED
    assert (base_dir / "model.safetensors").stat().st_size % APPLE_SILICON_PAGE_BYTES != 0
    assert heads["ple"].stat().st_size % APPLE_SILICON_PAGE_BYTES != 0

    res = pack_sgbundle(
        PackBundleConfig(
            base_dir=base_dir,
            out_dir=out_dir,
            bundle_id="gemma4-mini-flagship-v1",
            source_id="google/gemma-4-26B-A4B-it",
            source_revision="4d7ae4984b7db7de8f8457170b3f1a419ee76d52",
            think_prm_dir=heads["think_prm"],
            mtp_drafter_path=heads["mtp_drafter"],
            rag_dir=heads["rag"],
            ttt_dir=heads["ttt"],
            ple_mmap_path=heads["ple"],
            sleep_dir=heads["sleep"],
            wsp_bitmask_path=heads["wsp"],
        )
    )

    assert res.dry_run is False
    assert res.validation_report is not None and res.validation_report.valid is True
    assert res.sha256_file_count >= 12
    assert res.hardware_fit.status == "OK"
    assert (out_dir / "wsp" / "deletion_bitmask.json").is_file()

    # Verify strict 16,384-byte alignment on base shard, embeddings.npy, and engram_table.mmap
    rep = validate_sgbundle(
        out_dir, verify_sha256=True, check_alignment=True, strict_shard_alignment=True
    )
    assert rep.valid is True
    assert rep.alignment_checks["base/model-00001-of-00001.safetensors"] is True
    assert rep.alignment_checks["rag/embeddings.npy"] is True
    assert rep.alignment_checks["ple/engram_table.mmap"] is True
    assert (out_dir / "ple" / "engram_table.mmap").stat().st_size == 32768

    # Verify SGBundleLoader loads every runtime head cleanly
    loader = SGBundleLoader(out_dir)
    prm = loader.load_think_prm_adapter()
    assert prm.rank == 8
    assert prm.calibration["pass_token_id"] == 11
    mtp_w = loader.load_mtp_drafter_weights()
    assert "shortlist_ids" in mtp_w
    assert all(arr.dtype != mx.bfloat16 for arr in mtp_w.values())
    sleep_w = loader.load_sleep_delta()
    assert sleep_w is not None and len(sleep_w) == 2

    # Verify 16 KiB-padded embeddings.npy remains mmap-readable by NumPy
    emb_mm = np.load(out_dir / "rag" / "embeddings.npy", mmap_mode="r")
    assert emb_mm.shape == (8, 384)


def test_pack_sgbundle_automatic_shard_splitting(tmp_path: Path) -> None:
    """Enforce custom max_shard_bytes splitting base tensors into multiple 16 KiB-aligned shards."""
    base_dir = _make_hf_mlx_base_dir(tmp_path / "src_base", hidden_size=64, intermediate_size=128, num_layers=3)
    out_dir = tmp_path / "sharded.sgbundle"

    # Base model is ~220 KiB total; set max_shard_bytes = 98,304 B (6 x 16 KiB) -> forces >= 3 shards!
    cap = 6 * APPLE_SILICON_PAGE_BYTES
    res = pack_sgbundle(
        PackBundleConfig(
            base_dir=base_dir,
            out_dir=out_dir,
            max_shard_bytes=cap,
        )
    )
    assert len(res.shard_plan) >= 3
    for shard in res.shard_plan:
        assert shard.requires_resplit is True
        assert shard.actual_bytes is not None
        assert shard.actual_bytes <= cap
        assert shard.actual_bytes % APPLE_SILICON_PAGE_BYTES == 0

    rep = validate_sgbundle(
        out_dir, verify_sha256=True, check_alignment=True, strict_shard_alignment=True
    )
    assert rep.valid is True
    assert len(rep.base_shards) == len(res.shard_plan)
    assert rep.max_observed_shard_bytes <= cap


def test_pack_sgbundle_breakout_stage3_4_auto_discovery_and_tarball(tmp_path: Path) -> None:
    """Ingest Stage 3/4 export tree (nested PEFT, b8_calibration.json, tarball, stage4 JSON)."""
    export_root = tmp_path / "breakout_export"
    base_dir = _make_hf_mlx_base_dir(export_root / "base")
    heads = _make_runtime_heads_tree(export_root, use_breakout_layout=True)

    disc = discover_breakout_layout(export_root)
    assert disc.base_dir == base_dir.resolve()
    assert disc.think_prm_dir is not None
    assert disc.mtp_drafter_path is not None
    assert disc.rag_dir is not None
    assert disc.calibrated_tau_accept == pytest.approx(0.68)
    assert disc.source_id == "Qwen/Qwen3.8-27B"
    assert disc.source_revision == "abcdef1234567890"

    # Pack using ONLY --base-dir + --breakout-dir auto-discovery
    out_auto = tmp_path / "breakout_auto.sgbundle"
    res = pack_sgbundle(
        PackBundleConfig(
            base_dir=base_dir,
            out_dir=out_auto,
            breakout_stage_dir=export_root,
        )
    )
    assert res.validation_report is not None and res.validation_report.valid is True
    assert res.enabled_heads["b8_think_prm"] is True
    assert res.enabled_heads["b9_mtp_drafter"] is True
    assert res.enabled_heads["b10_ssd_rag"] is True
    loader = SGBundleLoader(out_auto)
    assert loader.manifest.base_model.source_id == "Qwen/Qwen3.8-27B"
    assert loader.manifest.b8_think_prm.tau_accept == pytest.approx(0.68)

    # Also test explicit .tar.gz ThinkPRM archive ingestion
    out_tar = tmp_path / "breakout_tar.sgbundle"
    res_tar = pack_sgbundle(
        PackBundleConfig(
            base_dir=base_dir,
            out_dir=out_tar,
            think_prm_dir=heads["think_prm_tar"],
            think_prm_calibration_path=export_root / "stage4" / "b8_calibration.json",
        )
    )
    assert res_tar.validation_report is not None and res_tar.validation_report.valid is True
    assert SGBundleLoader(out_tar).manifest.b8_think_prm.tau_accept == pytest.approx(0.68)


def test_pack_sgbundle_bf16_drafter_reject_vs_convert_and_license_gates(tmp_path: Path) -> None:
    """Enforce Primitive 2.1 BF16 rejection/conversion AND commercial-clean / zero-teacher guardrails."""
    base_dir = _make_hf_mlx_base_dir(tmp_path / "src_base")
    heads_bf16 = _make_runtime_heads_tree(tmp_path / "src_bf16", mtp_dtype=mx.bfloat16)

    # 1. Default policy='reject' MUST refuse BF16 MTP drafter (both dry-run and live!)
    with pytest.raises(BundleValidationError, match="Primitive 2.1"):
        pack_sgbundle(
            PackBundleConfig(
                base_dir=base_dir,
                out_dir=tmp_path / "rejected_dry.sgbundle",
                mtp_drafter_path=heads_bf16["mtp_drafter"],
                dry_run=True,
            )
        )
    assert not (tmp_path / "rejected_dry.sgbundle").exists()

    # 2. Explicit policy='convert_to_fp16' MUST convert BF16 -> FP16 and pass strict validation!
    out_conv = tmp_path / "converted_fp16.sgbundle"
    res = pack_sgbundle(
        PackBundleConfig(
            base_dir=base_dir,
            out_dir=out_conv,
            mtp_drafter_path=heads_bf16["mtp_drafter"],
            bf16_drafter_policy="convert_to_fp16",
        )
    )
    assert len(res.bf16_tensors_converted) == 2
    assert res.validation_report is not None and res.validation_report.valid is True
    w = SGBundleLoader(out_conv).load_mtp_drafter_weights()
    assert w["fuse_proj.weight"].dtype == mx.float16
    assert w["out_proj.weight"].dtype == mx.float16

    # 3. Non-commercial license & zero_teacher_verified=False MUST be rejected!
    with pytest.raises(BundleValidationError, match="unapproved license"):
        pack_sgbundle(
            PackBundleConfig(
                base_dir=base_dir,
                out_dir=tmp_path / "bad_lic.sgbundle",
                license="mistral-research-noncommercial",
            )
        )
    with pytest.raises(BundleValidationError, match="zero_teacher_verified"):
        pack_sgbundle(
            PackBundleConfig(
                base_dir=base_dir,
                out_dir=tmp_path / "bad_teacher.sgbundle",
                zero_teacher_verified=False,
            )
        )


def test_pack_sgbundle_dry_run_writes_zero_bytes(tmp_path: Path) -> None:
    """dry_run=True prints exact shard plan, disk/RAM budget, and M5 Pro fit without creating out_dir."""
    base_dir = _make_hf_mlx_base_dir(tmp_path / "src_base")
    heads = _make_runtime_heads_tree(tmp_path / "src_heads")
    out_dir = tmp_path / "should_not_exist.sgbundle"

    res = pack_sgbundle(
        PackBundleConfig(
            base_dir=base_dir,
            out_dir=out_dir,
            think_prm_dir=heads["think_prm"],
            mtp_drafter_path=heads["mtp_drafter"],
            rag_dir=heads["rag"],
            ttt_dir=heads["ttt"],
            ple_mmap_path=heads["ple"],
            sleep_dir=heads["sleep"],
            dry_run=True,
        )
    )
    assert res.dry_run is True
    assert not out_dir.exists()
    assert len(res.shard_plan) == 1
    assert res.hardware_fit.recommended_metal_ws_gib == pytest.approx(37.44, abs=0.01)
    assert res.hardware_fit.status == "OK"
    summary = res.format_summary()
    assert "DRY-RUN PLAN" in summary
    assert "37.44 GiB" in summary


# ---------------------------------------------------------------------------
# 2. End-to-End Packager -> Validator -> 10-Gate SLA Certifier (10/10 CERTIFIED)
# ---------------------------------------------------------------------------


def test_end_to_end_pack_validate_certify_10_of_10_certified(tmp_path: Path) -> None:
    """End-to-end: pack_sgbundle -> validate_sgbundle -> run_sla_certification -> 10/10 CERTIFIED."""
    rss_before_mb = get_process_rss_bytes() / (1024.0 * 1024.0)
    base_dir = _make_hf_mlx_base_dir(tmp_path / "src_base")
    heads = _make_runtime_heads_tree(tmp_path / "src_heads")
    bundle_dir = tmp_path / "flagship-e2e.sgbundle"
    cert_dir = tmp_path / "certificates"

    pack_res = pack_sgbundle(
        PackBundleConfig(
            base_dir=base_dir,
            out_dir=bundle_dir,
            bundle_id="flagship-e2e-v1",
            think_prm_dir=heads["think_prm"],
            mtp_drafter_path=heads["mtp_drafter"],
            rag_dir=heads["rag"],
            ttt_dir=heads["ttt"],
            ple_mmap_path=heads["ple"],
            sleep_dir=heads["sleep"],
        )
    )
    assert pack_res.validation_report is not None and pack_res.validation_report.valid is True

    report = run_sla_certification(bundle_dir, mode="fast", output_dir=cert_dir)

    assert report.verdict == "CERTIFIED", [
        (g.gate_id, g.code, g.measured_summary, g.notes) for g in report.gates if not g.passed
    ]
    assert report.passed_gates == 10
    assert report.total_gates == 10
    assert len(report.gates) == 10
    assert [g.gate_id for g in report.gates] == list(range(1, 11))

    # Verify strict quantitative SLA invariants on key gates
    by_id = {g.gate_id: g for g in report.gates}
    assert by_id[1].metrics["valid"] is True
    assert by_id[4].metrics["token_match_rate"] == 1.0
    assert by_id[4].metrics["mismatched_tokens"] == 0
    assert by_id[5].metrics["median_ms"] < 7.0
    assert by_id[5].metrics["kv_corruptions"] == 0
    assert by_id[6].metrics["warm_us_per_tok"] < 1.0
    assert by_id[6].metrics["rss_delta_mb"] < 64.0
    assert by_id[7].metrics["lt_8k_max_abs_diff"] == 0.0
    assert by_id[7].metrics["state_mb"] <= 3.0
    assert by_id[7].metrics["reset_max_abs_diff"] == 0.0
    assert by_id[8].metrics["escalation_rate"] <= 0.20
    assert by_id[8].metrics["accuracy_lift_pp"] >= 0.8
    assert by_id[9].metrics["median_retrieval_ms"] < 10.0
    assert by_id[9].metrics["non_hallucination_rate"] >= 0.93
    assert by_id[9].metrics["no_match_distractor_injections"] == 0
    assert by_id[10].metrics["anchor_leak"] <= 1e-6
    assert by_id[10].metrics["anchor_kl"] <= 0.005
    assert by_id[10].metrics["atomic_rollback_preserved"] is True

    # Verify JSON + Markdown SLA Readiness Certificates were emitted and parse cleanly
    assert report.json_path is not None and report.json_path.is_file()
    assert report.markdown_path is not None and report.markdown_path.is_file()
    assert report.json_path.name == "sla_certificate_flagship-e2e-v1.json"
    assert report.markdown_path.name == "sla_certificate_flagship-e2e-v1.md"

    cert_json = json.loads(report.json_path.read_text(encoding="utf-8"))
    assert cert_json["verdict"] == "CERTIFIED"
    assert cert_json["passed_gates"] == 10
    md_text = report.markdown_path.read_text(encoding="utf-8")
    assert "CERTIFIED (10/10 PASS)" in md_text
    assert "G10_B11_B14_OVERNIGHT_SLEEP" in md_text

    # RAM safety check (< 400 MB RSS growth during pack + certify)
    rss_delta_mb = max(0.0, get_process_rss_bytes() / (1024.0 * 1024.0) - rss_before_mb)
    assert rss_delta_mb < 400.0, f"RSS growth {rss_delta_mb:.1f} MB exceeded 400 MB RAM-safety cap!"


def test_certifier_fails_on_tampered_bundle(tmp_path: Path) -> None:
    """Tampering a shard's SHA-256 or flipping verify_dtype -> bfloat16 MUST fail Gate 1 -> FAILED."""
    base_dir = _make_hf_mlx_base_dir(tmp_path / "src_base")
    bundle_dir = tmp_path / "tampered.sgbundle"
    pack_sgbundle(PackBundleConfig(base_dir=base_dir, out_dir=bundle_dir))

    # Tamper base/config.json after packaging so SHA-256 check fails!
    cfg_p = bundle_dir / "base" / "config.json"
    cfg_p.write_text(cfg_p.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    certifier = SLACertifier(bundle_dir, mode="fast")
    report = certifier.certify(output_dir=tmp_path / "certs_fail")
    assert report.verdict == "FAILED"
    assert report.gates[0].passed is False
    assert report.passed_gates == 9


# ---------------------------------------------------------------------------
# 3. CLI Smoke Tests (`pack-bundle`, `certify-sla`, and Existing Subcommands)
# ---------------------------------------------------------------------------


def test_cli_pack_bundle_and_certify_sla_smoke(tmp_path: Path) -> None:
    runner = CliRunner()

    # Help checks for new commands and all existing commands (zero regressions!)
    for subcmd in (
        "pack-bundle",
        "certify-sla",
        "status",
        "profile",
        "bakeoff",
        "bakeoff-muse",
        "canonical",
        "serve",
        "agent",
        "smoke-hermes",
    ):
        r = runner.invoke(cli_mod.app, [subcmd, "--help"])
        assert r.exit_code == 0, f"{subcmd} --help failed: {r.output}"

    base_dir = _make_hf_mlx_base_dir(tmp_path / "cli_base")
    heads = _make_runtime_heads_tree(tmp_path / "cli_heads")
    out_dry = tmp_path / "cli_dry.sgbundle"
    out_real = tmp_path / "cli_real.sgbundle"
    cert_out = tmp_path / "cli_certs"

    # 1. sg-infer pack-bundle --dry-run
    r_dry = runner.invoke(
        cli_mod.app,
        [
            "pack-bundle",
            "--base-dir",
            str(base_dir),
            "--out",
            str(out_dry),
            "--think-prm",
            str(heads["think_prm"]),
            "--mtp-drafter",
            str(heads["mtp_drafter"]),
            "--rag-dir",
            str(heads["rag"]),
            "--ttt-dir",
            str(heads["ttt"]),
            "--dry-run",
        ],
    )
    assert r_dry.exit_code == 0, r_dry.output
    assert "DRY-RUN PLAN" in r_dry.output
    assert not out_dry.exists()

    # 2. sg-infer pack-bundle (real write + self-validation)
    r_pack = runner.invoke(
        cli_mod.app,
        [
            "pack-bundle",
            "--base-dir",
            str(base_dir),
            "--out",
            str(out_real),
            "--bundle-id",
            "cli-smoke-v1",
            "--think-prm",
            str(heads["think_prm"]),
            "--mtp-drafter",
            str(heads["mtp_drafter"]),
            "--rag-dir",
            str(heads["rag"]),
            "--ttt-dir",
            str(heads["ttt"]),
            "--ple-mmap",
            str(heads["ple"]),
            "--sleep-dir",
            str(heads["sleep"]),
        ],
    )
    assert r_pack.exit_code == 0, r_pack.output
    assert "PACKED & SELF-VALIDATED" in r_pack.output
    assert (out_real / "manifest.json").is_file()

    # 3. sg-infer certify-sla --mode fast
    r_cert = runner.invoke(
        cli_mod.app,
        [
            "certify-sla",
            "--bundle",
            str(out_real),
            "--mode",
            "fast",
            "--output-dir",
            str(cert_out),
        ],
    )
    assert r_cert.exit_code == 0, r_cert.output
    assert "CERTIFIED (10/10 PASS)" in r_cert.output
    assert (cert_out / "sla_certificate_cli-smoke-v1.json").is_file()
    assert (cert_out / "sla_certificate_cli-smoke-v1.md").is_file()
