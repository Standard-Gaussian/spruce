"""Turnkey 1-Command `.sgbundle-v1` Unified Artifact Packager.

Packages either:
  1. Standard HuggingFace / MLX model directories (`config.json` + `*.safetensors` + tokenizer), OR
  2. Stage 3 / Stage 4 flagship training export trees (supporting BOTH
     `flagship_qwen27b` and `flagship_gemma26b` artifact conventions: folded base shards,
     B8 ThinkPRM PEFT dirs or `.tar.gz` archives + `b8_calibration.json` / `stage4_result*.json`,
     B9 FP16 MTP drafter `.safetensors` / `.npz` / `.pt`, B10 `rag_index/`, B4 `ttt/`,
     B3/Qwen4 `ple/engram_table.mmap`, B11 `sleep/anchor_bases_U.safetensors`, and
     optional B5 `deletion_bitmask.json`).

Enforces every mandatory `.sgbundle-v1` invariant from `ENGINE_HARNESS_SPEC.md` Section 2 & 3.1:
  - Commercial-clean license allowlist & `zero_teacher_verified == True`
  - `<= 8 GiB` Metal shard splitting (`max_shard_bytes <= 8589934592`)
  - 16,384-byte Apple Silicon VM page alignment via `save_page_aligned_safetensors` and
    `save_page_aligned_npy` (plus 16 KiB padding for binary `engram_table.mmap`)
  - Primitive 2.1 FP16 precision lock on `B9` MTP drafter (explicitly rejects or converts `bfloat16`)
  - Full streaming SHA-256 `sha256_manifest`
  - Immediate self-validation via `validate_sgbundle(..., verify_sha256=True, check_alignment=True)`
  - Zero-write `dry_run=True` planning with exact shard plan, disk/RAM budget, and M5 Pro
    `37.44 GiB` Metal working-set hardware fit assessment.
"""

from __future__ import annotations

import json
import re
import shutil
import struct
import tarfile
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import mlx.core as mx
import numpy as np

from sg_infer.engine.bundle.sgbundle import (
    ALLOWED_COMMERCIAL_LICENSES,
    APPLE_SILICON_PAGE_BYTES,
    FLAGSHIP_RUNTIME_HEADS_CAP_MB,
    M5_PRO_RECOMMENDED_METAL_WS_GIB,
    MAX_SHARD_BYTES_CAP,
    SGBUNDLE_FORMAT,
    B4TTTSpec,
    B8ThinkPRMSpec,
    B9MTPDrafterSpec,
    B10SSDRAGSpec,
    B11SleepSpec,
    BaseModelSpec,
    BundleValidationError,
    HardwareFitAssessment,
    HardwareFitConstraints,
    HardwareFitStatus,
    QuantizationSpec,
    SGBundleManifest,
    SGBundleValidationReport,
    compute_file_sha256,
    save_page_aligned_npy,
    save_page_aligned_safetensors,
    validate_sgbundle,
)

BF16DrafterPolicy = Literal["reject", "convert_to_fp16"]

_GIB = float(1024**3)
_MIB = float(1024**2)
_COPY_CHUNK_BYTES = 1024 * 1024  # 1 MiB streaming copy buffer
_DIRECT_REWRITE_THRESHOLD_BYTES = 128 * 1024 * 1024  # Use mx.load+save_page_aligned <= 128 MiB

_TOKENIZER_FILES: tuple[str, ...] = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    "added_tokens.json",
    "generation_config.json",
    "preprocessor_config.json",
)


# ---------------------------------------------------------------------------
# Structured Config, Discovery & Result Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class BreakoutDiscoveryResult:
    """Auto-discovered artifacts inside a Stage 3/4 export tree."""

    root_dir: Path
    base_dir: Path | None = None
    think_prm_dir: Path | None = None
    think_prm_calibration_path: Path | None = None
    mtp_drafter_path: Path | None = None
    rag_dir: Path | None = None
    ttt_dir: Path | None = None
    ple_mmap_path: Path | None = None
    sleep_dir: Path | None = None
    wsp_bitmask_path: Path | None = None
    source_id: str | None = None
    source_revision: str | None = None
    license: str | None = None
    vision_tower_frozen_sha256: str | None = None
    calibrated_tau_accept: float | None = None
    draft_k: int | None = None
    metadata_sources: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ShardPlanEntry:
    """Planned or emitted base safetensors shard descriptor."""

    shard_filename: str
    relative_path: str
    tensor_names: tuple[str, ...]
    source_shards: tuple[str, ...]
    payload_bytes: int
    estimated_aligned_bytes: int
    actual_bytes: int | None = None
    aligned_16k: bool = True
    within_shard_cap: bool = True
    requires_resplit: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "shard_filename": self.shard_filename,
            "relative_path": self.relative_path,
            "tensor_count": len(self.tensor_names),
            "source_shards": list(self.source_shards),
            "payload_bytes": self.payload_bytes,
            "estimated_aligned_bytes": self.estimated_aligned_bytes,
            "actual_bytes": self.actual_bytes,
            "aligned_16k": self.aligned_16k,
            "within_shard_cap": self.within_shard_cap,
            "requires_resplit": self.requires_resplit,
        }


@dataclass
class PackBundleConfig:
    """Configuration for `pack_sgbundle(...)`."""

    base_dir: Path
    out_dir: Path
    bundle_id: str | None = None
    source_id: str | None = None
    source_revision: str = ""
    license: str = "apache-2.0"
    commercial_clean_verified: bool = True
    zero_teacher_verified: bool = True
    folded_stages: tuple[str, ...] = (
        "B5_stage0",
        "B14_mdl_seed",
        "B11_svd_sleep",
        "B7_cascade_rlvr",
        "C1_dare_ties_4way",
    )
    think_prm_dir: Path | None = None
    think_prm_calibration_path: Path | None = None
    mtp_drafter_path: Path | None = None
    bf16_drafter_policy: BF16DrafterPolicy = "reject"
    rag_dir: Path | None = None
    ttt_dir: Path | None = None
    ple_mmap_path: Path | None = None
    sleep_dir: Path | None = None
    wsp_bitmask_path: Path | None = None
    breakout_stage_dir: Path | None = None
    tokenizer_dir: Path | None = None
    max_shard_bytes: int = MAX_SHARD_BYTES_CAP
    page_alignment_bytes: int = APPLE_SILICON_PAGE_BYTES
    draft_k: int = 4
    near_tie_margin_fp16: float = 0.15
    vision_tower_frozen_sha256: str | None = None
    estimated_kv_gib: float = 1.70
    estimated_scratch_gib: float = 0.50
    available_metal_ws_gib: float = M5_PRO_RECOMMENDED_METAL_WS_GIB
    overwrite: bool = False
    dry_run: bool = False

    def __post_init__(self) -> None:
        self.base_dir = Path(self.base_dir).expanduser()
        self.out_dir = Path(self.out_dir).expanduser()
        for attr in (
            "think_prm_dir",
            "think_prm_calibration_path",
            "mtp_drafter_path",
            "rag_dir",
            "ttt_dir",
            "ple_mmap_path",
            "sleep_dir",
            "wsp_bitmask_path",
            "breakout_stage_dir",
            "tokenizer_dir",
        ):
            val = getattr(self, attr)
            if val is not None and not isinstance(val, Path):
                setattr(self, attr, Path(val).expanduser())
        if self.bf16_drafter_policy not in ("reject", "convert_to_fp16"):
            raise ValueError(
                f"bf16_drafter_policy must be 'reject' or 'convert_to_fp16', "
                f"got {self.bf16_drafter_policy!r}"
            )


@dataclass
class PackBundleResult:
    """Structured output returned by `pack_sgbundle(...)`."""

    bundle_dir: Path
    bundle_id: str
    dry_run: bool
    shard_plan: list[ShardPlanEntry]
    total_disk_bytes: int
    base_weights_bytes: int
    runtime_heads_bytes: int
    head_breakdown_mb: dict[str, float]
    hardware_fit: HardwareFitAssessment
    enabled_heads: dict[str, bool]
    bf16_tensors_converted: list[str] = field(default_factory=list)
    sha256_file_count: int = 0
    manifest_path: Path | None = None
    validation_report: SGBundleValidationReport | None = None
    warnings: list[str] = field(default_factory=list)
    elapsed_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "bundle_dir": str(self.bundle_dir),
            "bundle_id": self.bundle_id,
            "dry_run": self.dry_run,
            "shard_count": len(self.shard_plan),
            "shard_plan": [s.to_dict() for s in self.shard_plan],
            "total_disk_bytes": self.total_disk_bytes,
            "total_disk_gib": round(self.total_disk_bytes / _GIB, 6),
            "base_weights_bytes": self.base_weights_bytes,
            "base_weights_gib": round(self.base_weights_bytes / _GIB, 6),
            "runtime_heads_bytes": self.runtime_heads_bytes,
            "runtime_heads_mb": round(self.runtime_heads_bytes / _MIB, 4),
            "runtime_heads_within_flagship_cap": (
                (self.runtime_heads_bytes / _MIB) <= FLAGSHIP_RUNTIME_HEADS_CAP_MB
            ),
            "head_breakdown_mb": dict(self.head_breakdown_mb),
            "hardware_fit": asdict(self.hardware_fit),
            "enabled_heads": dict(self.enabled_heads),
            "bf16_tensors_converted": list(self.bf16_tensors_converted),
            "sha256_file_count": self.sha256_file_count,
            "manifest_path": str(self.manifest_path) if self.manifest_path else None,
            "validated": (
                bool(self.validation_report.valid)
                if self.validation_report is not None
                else False
            ),
            "warnings": list(self.warnings),
            "elapsed_s": round(self.elapsed_s, 4),
        }

    def format_summary(self) -> str:
        """Render a human-readable shard plan, disk/RAM budget, and M5 Pro fit report."""
        mode_tag = "DRY-RUN PLAN (no bytes written)" if self.dry_run else "PACKED & SELF-VALIDATED"
        hw = self.hardware_fit
        lines = [
            f"=== .sgbundle-v1 Packager [{mode_tag}] ===",
            f"Bundle ID : {self.bundle_id}",
            f"Target Dir: {self.bundle_dir}",
            f"Shards    : {len(self.shard_plan)} (page alignment 16,384 B, cap <= 8 GiB)",
        ]
        for s in self.shard_plan:
            size_b = s.actual_bytes if s.actual_bytes is not None else s.estimated_aligned_bytes
            lines.append(
                f"  - {s.relative_path}: {len(s.tensor_names)} tensors, "
                f"{size_b / _MIB:.2f} MiB ({size_b:,} B), "
                f"aligned_16k={s.aligned_16k}, resplit={s.requires_resplit}"
            )
        lines.extend(
            [
                "Runtime Heads:",
                f"  - Enabled  : {', '.join(k for k, v in self.enabled_heads.items() if v) or 'none'}",
                f"  - Resident : {self.runtime_heads_bytes / _MIB:.2f} MiB "
                f"(flagship cap <= {FLAGSHIP_RUNTIME_HEADS_CAP_MB:.1f} MiB)",
                f"  - Total Disk: {self.total_disk_bytes / _MIB:.2f} MiB "
                f"({self.total_disk_bytes / _GIB:.4f} GiB)",
                "Apple M5 Pro Metal Working-Set Fit:",
                f"  - Base Weights   : {hw.base_weights_gib:.4f} GiB",
                f"  - Runtime Heads  : {hw.runtime_heads_mb:.2f} MiB",
                f"  - Est. KV + Scr. : {hw.kv_cache_gib:.2f} + {hw.scratch_gib:.2f} GiB",
                f"  - Est. Total RAM : {hw.estimated_total_ram_gib:.4f} GiB / "
                f"{hw.recommended_metal_ws_gib:.2f} GiB Metal WS "
                f"(headroom {hw.headroom_gib:+.2f} GiB)",
                f"  - Fit Verdict    : {hw.status} "
                f"(Q8 KV trigger={hw.kv_q8_trigger_gib:.2f} GiB, "
                f"soft={hw.soft_cap_gib:.2f} GiB, hard={hw.hard_cap_gib:.2f} GiB)",
            ]
        )
        if self.bf16_tensors_converted:
            lines.append(
                f"  - B9 BF16->FP16  : converted {len(self.bf16_tensors_converted)} tensor(s)"
            )
        if self.validation_report is not None:
            lines.append(
                f"Self-Validation: PASS ({self.validation_report.verified_sha256_files} "
                f"SHA-256 digests verified, 16 KiB alignment OK)"
            )
        if self.warnings:
            lines.append("Warnings:")
            for w in self.warnings:
                lines.append(f"  ! {w}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Low-Level Safetensors Header Inspection & Streaming Page Alignment
# ---------------------------------------------------------------------------


def _align_up(n_bytes: int, alignment: int) -> int:
    if alignment <= 1:
        return int(n_bytes)
    rem = n_bytes % alignment
    return n_bytes if rem == 0 else n_bytes + (alignment - rem)


def _read_safetensors_header(
    path: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, str], int, int]:
    """Read ONLY the safetensors JSON header without loading tensor payloads into RAM.

    Returns `(tensors_meta, metadata, header_len, total_file_bytes)`.
    """
    file_size = path.stat().st_size
    if file_size < 8:
        raise BundleValidationError(f"Malformed safetensors file (too small): {path}")
    with open(path, "rb") as fh:
        raw_len = fh.read(8)
        header_len = struct.unpack("<Q", raw_len)[0]
        if header_len <= 0 or (8 + header_len) > file_size:
            raise BundleValidationError(
                f"Malformed safetensors header length ({header_len}) in {path}"
            )
        header_bytes = fh.read(header_len)
    header = json.loads(header_bytes.decode("utf-8"))
    if not isinstance(header, dict):
        raise BundleValidationError(f"Invalid safetensors header JSON in {path}")
    metadata_raw = header.pop("__metadata__", None)
    metadata = (
        {str(k): str(v) for k, v in metadata_raw.items()}
        if isinstance(metadata_raw, dict)
        else {}
    )
    tensors: dict[str, dict[str, Any]] = {}
    for name, desc in header.items():
        if not isinstance(desc, dict) or "data_offsets" not in desc:
            continue
        tensors[str(name)] = desc
    return tensors, metadata, int(header_len), int(file_size)


def _copy_safetensors_page_aligned(
    src: Path,
    dst: Path,
    *,
    alignment_bytes: int = APPLE_SILICON_PAGE_BYTES,
) -> Path:
    """Stream-copy a safetensors file with 16 KiB header padding (< 2 MiB RAM for 8 GiB shards)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    file_size = src.stat().st_size
    with open(src, "rb") as fin:
        header_len = struct.unpack("<Q", fin.read(8))[0]
        header = fin.read(header_len)
        payload_len = file_size - 8 - header_len
        unpadded_total = 8 + header_len + payload_len
        pad = (-unpadded_total) % alignment_bytes if alignment_bytes > 1 else 0
        new_header = header + (b" " * pad)
        with open(dst, "wb") as fout:
            fout.write(struct.pack("<Q", len(new_header)))
            fout.write(new_header)
            while True:
                buf = fin.read(_COPY_CHUNK_BYTES)
                if not buf:
                    break
                fout.write(buf)
    return dst


def _copy_binary_page_aligned(
    src: Path,
    dst: Path,
    *,
    alignment_bytes: int = APPLE_SILICON_PAGE_BYTES,
) -> Path:
    """Stream-copy a binary mmap table and zero-pad to an exact `alignment_bytes` boundary."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with open(src, "rb") as fin, open(dst, "wb") as fout:
        while True:
            buf = fin.read(_COPY_CHUNK_BYTES)
            if not buf:
                break
            fout.write(buf)
            written += len(buf)
        pad = (-written) % alignment_bytes if alignment_bytes > 1 else 0
        if pad:
            fout.write(b"\x00" * pad)
    return dst


def _safe_extract_tar_gz(archive: Path, dest_dir: Path) -> Path:
    """Extract a `.tar.gz` archive safely into `dest_dir`, rejecting path traversal."""
    dest_root = dest_dir.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tf:
        for member in tf.getmembers():
            if member.issym() or member.islnk():
                continue
            target = (dest_root / member.name).resolve()
            try:
                target.relative_to(dest_root)
            except ValueError as exc:
                raise BundleValidationError(
                    f"Tar archive {archive} contains unsafe path {member.name!r}"
                ) from exc
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                extracted = tf.extractfile(member)
                if extracted is not None:
                    with open(target, "wb") as fout:
                        shutil.copyfileobj(extracted, fout, length=_COPY_CHUNK_BYTES)
    return dest_root


def _dir_size_bytes(path: Path | None) -> int:
    if path is None or not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for item in path.rglob("*"):
        if item.is_file() and not item.is_symlink():
            total += item.stat().st_size
    return total


def _slugify_bundle_id(raw: str) -> str:
    cleaned = re.sub(r"\.sgbundle$", "", raw.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", cleaned).strip("-._")
    return cleaned.lower() or "sgbundle-v1"


# ---------------------------------------------------------------------------
# Breakout Stage 3/4 Export Auto-Discovery (Qwen3.8-27B & Gemma-4-26B)
# ---------------------------------------------------------------------------


def _first_existing(candidates: list[Path]) -> Path | None:
    for p in candidates:
        if p.exists():
            return p
    return None


def _first_glob(root: Path, patterns: tuple[str, ...]) -> Path | None:
    for pat in patterns:
        matches = sorted(root.glob(pat))
        if matches:
            return matches[0]
    return None


def discover_breakout_layout(root_dir: str | Path) -> BreakoutDiscoveryResult:
    """Inspect a Stage 3/4 export tree and locate all runtime heads & metadata.

    Supports both `flagship_qwen27b` (`stage3/`, `stage4/flagship_qwen27b_*`) and
    `flagship_gemma26b` (`b8_think_prm_adapter.tar.gz`, `b8_calibration.json`,
    `b9_mtp_drafter_fp16.pt`, `stage4_b8_b9_result.json`) layouts, as well as
    canonical `.sgbundle-v1` directory trees.
    """
    root = Path(root_dir).expanduser().resolve()
    res = BreakoutDiscoveryResult(root_dir=root)
    if not root.is_dir():
        return res

    # Base model dir
    if (root / "base" / "config.json").is_file() and any((root / "base").glob("*.safetensors")):
        res.base_dir = root / "base"
    elif (root / "config.json").is_file() and any(root.glob("*.safetensors")):
        res.base_dir = root

    # B8 ThinkPRM adapter dir or .tar.gz archive
    res.think_prm_dir = _first_existing(
        [
            root / "adapters" / "think_prm",
            root / "think_prm_adapter" / "think_prm",
            root / "think_prm_adapter",
            root / "stage4" / "think_prm_adapter" / "think_prm",
            root / "stage4" / "think_prm_adapter",
            root / "think_prm",
        ]
    ) or _first_glob(
        root,
        (
            "stage4/*think_prm*.tar.gz",
            "*think_prm*.tar.gz",
            "b8_think_prm*.tar.gz",
        ),
    )

    # B8 Calibration JSON
    cal_candidates = [
        root / "adapters" / "think_prm" / "calibration.json",
        root / "think_prm_adapter" / "calibration.json",
        root / "think_prm_adapter" / "think_prm" / "calibration.json",
        root / "b8_calibration.json",
        root / "stage4" / "b8_calibration.json",
    ]
    res.think_prm_calibration_path = _first_existing(cal_candidates)

    # B9 MTP FP16 Drafter (.safetensors preferred over .npz over .pt)
    res.mtp_drafter_path = _first_existing(
        [
            root / "drafter" / "mtp_fp16.safetensors",
            root / "mtp_fp16.safetensors",
            root / "stage4" / "mtp_fp16.safetensors",
            root / "b9_mtp_drafter_fp16.safetensors",
            root / "stage4" / "b9_mtp_drafter_fp16.safetensors",
        ]
    ) or _first_glob(
        root,
        (
            "drafter/*.safetensors",
            "stage4/*mtp*fp16*.safetensors",
            "*mtp*fp16*.safetensors",
            "stage4/*mtp*drafter*.safetensors",
            "*mtp*drafter*.safetensors",
            "stage4/*mtp*fp16*.pt",
            "*mtp*fp16*.pt",
            "b9_mtp_drafter*.pt",
        ),
    )

    # B10 SSD Hybrid RAG
    res.rag_dir = _first_existing(
        [
            root / "rag",
            root / "rag_index",
            root / "stage3" / "rag_index",
            root / "stage4" / "rag_index",
        ]
    )

    # B4 TTT-Titans
    res.ttt_dir = _first_existing([root / "ttt", root / "stage4" / "ttt"])

    # B3 / Qwen4 PLE mmap table
    res.ple_mmap_path = _first_existing(
        [
            root / "ple" / "engram_table.mmap",
            root / "ple",
            root / "engram_table.mmap",
        ]
    )

    # B11 Overnight Sleep vault
    res.sleep_dir = _first_existing([root / "sleep", root / "stage1" / "sleep"])

    # Optional B5 1-bit STE deletion bitmask
    res.wsp_bitmask_path = _first_existing(
        [
            root / "wsp" / "deletion_bitmask.json",
            root / "deletion_bitmask.json",
            root / "stage0" / "deletion_bitmask.json",
            root / "b5_bitmask.json",
        ]
    )

    # Metadata extraction from breakout Stage 3/4 reports & handoff manifests
    meta_files = [
        root / "manifest.json",
        root / "stage3_merge_result.json",
        root / "stage3" / "stage3_result.json",
        root / "stage3_result.json",
        root / "stage4_b8_b9_result.json",
        root / "stage4_b8_result.json",
        root / "stage4_b9_result.json",
        root / "stage4" / "stage4_result_both.json",
        root / "stage4" / "stage4_result_b8_only.json",
        root / "stage4" / "stage4_result_b9_only.json",
        root / "b8_calibration.json",
        root / "stage4" / "b8_calibration.json",
    ]
    for mf in meta_files:
        if not mf.is_file():
            continue
        try:
            data = json.loads(mf.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(data, dict):
            continue
        res.metadata_sources.append(str(mf))

        if res.source_id is None:
            for k in ("base_model_id", "model_id"):
                if isinstance(data.get(k), str) and data[k].strip():
                    res.source_id = data[k].strip()
                    break
            if res.source_id is None and isinstance(data.get("base_model"), dict):
                sid = data["base_model"].get("source_id")
                if isinstance(sid, str) and sid.strip():
                    res.source_id = sid.strip()

        if res.source_revision is None:
            for k in ("base_model_revision", "revision"):
                if isinstance(data.get(k), str) and data[k].strip():
                    res.source_revision = data[k].strip()
                    break
            if res.source_revision is None and isinstance(data.get("base_model"), dict):
                rev = data["base_model"].get("source_revision")
                if isinstance(rev, str) and rev.strip():
                    res.source_revision = rev.strip()

        if res.license is None:
            for k in ("base_model_license", "license"):
                if isinstance(data.get(k), str) and data[k].strip():
                    res.license = data[k].strip().lower()
                    break

        if res.vision_tower_frozen_sha256 is None:
            for k in ("vision_sha256", "vision_tower_frozen_sha256"):
                if isinstance(data.get(k), str) and data[k].strip():
                    res.vision_tower_frozen_sha256 = data[k].strip()
                    break

        # Extract calibrated tau_accept from breakout Stage 4 B8 reports
        if res.calibrated_tau_accept is None:
            cal = data.get("calibration")
            if isinstance(cal, dict) and "calibrated_prm_threshold" in cal:
                res.calibrated_tau_accept = float(cal["calibrated_prm_threshold"])
            elif isinstance(data.get("b8_think_prm"), dict):
                b8d = data["b8_think_prm"]
                if "calibrated_tau_prm" in b8d and b8d["calibrated_tau_prm"] is not None:
                    res.calibrated_tau_accept = float(b8d["calibrated_tau_prm"])
                elif isinstance(b8d.get("calibration"), dict) and "calibrated_prm_threshold" in b8d["calibration"]:
                    res.calibrated_tau_accept = float(b8d["calibration"]["calibrated_prm_threshold"])
            elif isinstance(data.get("stage4_b8_think_prm"), dict):
                tau = data["stage4_b8_think_prm"].get("calibrated_tau_prm")
                if tau is not None:
                    res.calibrated_tau_accept = float(tau)

        if res.draft_k is None:
            for container_key in ("b9_mtp_fp16", "b9_mtp_drafter", "stage4_b9_mtp_fp16"):
                sub = data.get(container_key)
                if isinstance(sub, dict) and sub.get("draft_k") is not None:
                    res.draft_k = int(sub["draft_k"])
                    break

    return res


# ---------------------------------------------------------------------------
# Base Shard Planning & Quantization Inference
# ---------------------------------------------------------------------------


def _resolve_base_source_dir(base_dir: Path) -> Path:
    """Resolve `base_dir` supporting both standard HF/MLX dirs and `.sgbundle/base/`."""
    if not base_dir.is_dir():
        raise BundleValidationError(f"Base model directory does not exist: {base_dir}")
    if (base_dir / "config.json").is_file() and any(base_dir.glob("*.safetensors")):
        return base_dir
    nested_base = base_dir / "base"
    if (nested_base / "config.json").is_file() and any(nested_base.glob("*.safetensors")):
        return nested_base
    if not (base_dir / "config.json").is_file():
        raise BundleValidationError(f"Missing config.json in base model directory: {base_dir}")
    raise BundleValidationError(f"No .safetensors weight shards found in {base_dir}")


def _infer_quantization_spec(config_json: dict[str, Any]) -> QuantizationSpec:
    q = config_json.get("quantization") or config_json.get("quantization_config") or {}
    if not isinstance(q, dict) or not q:
        return QuantizationSpec()
    bits = int(q.get("bits", 4))
    group_size = int(q.get("group_size", 64))
    method = str(q.get("method", q.get("mode", f"affine_q{bits}")))
    if method == "affine":
        method = f"affine_q{bits}"
    # Exact effective bits/param for affine Q4 g=64 is bits + (2 * 16 / group_size) = 4.50
    eff_bpp = float(q.get("effective_bits_per_param", round(bits + (32.0 / max(1, group_size)), 4)))
    return QuantizationSpec(
        method=method,
        bits=bits,
        group_size=group_size,
        effective_bits_per_param=eff_bpp,
    )


def _estimate_safetensors_aligned_size(
    tensor_names: list[str],
    payload_bytes: int,
    alignment_bytes: int,
) -> int:
    """Conservative upper-bound byte estimate for a page-aligned safetensors file."""
    # Each tensor JSON entry is roughly `"{name}":{"dtype":"FLOAT16","shape":[...],"data_offsets":[...]},`
    est_header = 64 + sum(len(n) + 96 for n in tensor_names)
    return _align_up(8 + est_header + payload_bytes, alignment_bytes)


def plan_base_shards(
    base_dir: str | Path,
    *,
    max_shard_bytes: int = MAX_SHARD_BYTES_CAP,
    page_alignment_bytes: int = APPLE_SILICON_PAGE_BYTES,
) -> tuple[list[ShardPlanEntry], dict[str, Path]]:
    """Inspect base `.safetensors` headers (zero weight RAM) and produce a `<= max_shard_bytes` plan.

    If every input shard already satisfies `aligned_size <= max_shard_bytes`, preserves the
    exact shard boundaries (1-to-1) for fast streaming page-aligned copy. If ANY input shard
    would exceed `max_shard_bytes`, deterministically bin-packs all tensors into shards strictly
    `<= max_shard_bytes` (accounting for JSON header + 16 KiB Apple Silicon VM page alignment).
    """
    if max_shard_bytes <= 0 or max_shard_bytes > MAX_SHARD_BYTES_CAP:
        raise BundleValidationError(
            f"max_shard_bytes ({max_shard_bytes}) must be in (0, {MAX_SHARD_BYTES_CAP}]"
        )
    if (
        page_alignment_bytes < APPLE_SILICON_PAGE_BYTES
        or page_alignment_bytes % APPLE_SILICON_PAGE_BYTES != 0
    ):
        raise BundleValidationError(
            f"page_alignment_bytes ({page_alignment_bytes}) must be a positive multiple "
            f"of {APPLE_SILICON_PAGE_BYTES}"
        )
    if max_shard_bytes < page_alignment_bytes:
        raise BundleValidationError(
            f"max_shard_bytes ({max_shard_bytes}) cannot be smaller than "
            f"page_alignment_bytes ({page_alignment_bytes})"
        )

    src_dir = _resolve_base_source_dir(Path(base_dir))
    input_shards = sorted(src_dir.glob("*.safetensors"))
    if not input_shards:
        raise BundleValidationError(f"No .safetensors shards found under {src_dir}")

    tensor_to_shard: dict[str, Path] = {}
    input_records: list[tuple[Path, list[tuple[str, int]], int]] = []
    needs_resplit = False

    for shard_path in input_shards:
        tensors_meta, _, header_len, file_size = _read_safetensors_header(shard_path)
        items: list[tuple[str, int]] = []
        for tname in sorted(tensors_meta.keys()):
            offsets = tensors_meta[tname]["data_offsets"]
            nbytes = int(offsets[1]) - int(offsets[0])
            if tname in tensor_to_shard:
                raise BundleValidationError(
                    f"Duplicate tensor {tname!r} across shards "
                    f"{tensor_to_shard[tname].name} and {shard_path.name}"
                )
            tensor_to_shard[tname] = shard_path
            items.append((tname, nbytes))
        aligned_size = _align_up(file_size, page_alignment_bytes)
        if aligned_size > max_shard_bytes:
            needs_resplit = True
        input_records.append((shard_path, items, aligned_size))

    plan: list[ShardPlanEntry] = []

    if not needs_resplit:
        total_out = len(input_records)
        for idx, (shard_path, items, aligned_size) in enumerate(input_records, start=1):
            fname = f"model-{idx:05d}-of-{total_out:05d}.safetensors"
            names = tuple(t for t, _ in items)
            payload = sum(b for _, b in items)
            plan.append(
                ShardPlanEntry(
                    shard_filename=fname,
                    relative_path=f"base/{fname}",
                    tensor_names=names,
                    source_shards=(shard_path.name,),
                    payload_bytes=payload,
                    estimated_aligned_bytes=aligned_size,
                    aligned_16k=True,
                    within_shard_cap=aligned_size <= max_shard_bytes,
                    requires_resplit=False,
                )
            )
        return plan, tensor_to_shard

    # Deterministic greedy bin-packing across all tensors strictly honoring <= max_shard_bytes
    all_tensors: list[tuple[str, int, str]] = []
    for shard_path, items, _ in input_records:
        for tname, nbytes in items:
            all_tensors.append((tname, nbytes, shard_path.name))

    buckets: list[tuple[list[str], set[str], int]] = []
    cur_names: list[str] = []
    cur_sources: set[str] = set()
    cur_payload = 0

    for tname, nbytes, src_name in all_tensors:
        single_est = _estimate_safetensors_aligned_size([tname], nbytes, page_alignment_bytes)
        if single_est > max_shard_bytes:
            raise BundleValidationError(
                f"Single tensor {tname!r} ({nbytes} bytes, aligned ~{single_est} bytes) "
                f"exceeds max_shard_bytes ({max_shard_bytes} bytes)"
            )
        candidate_est = _estimate_safetensors_aligned_size(
            cur_names + [tname], cur_payload + nbytes, page_alignment_bytes
        )
        if cur_names and candidate_est > max_shard_bytes:
            buckets.append((cur_names, cur_sources, cur_payload))
            cur_names = [tname]
            cur_sources = {src_name}
            cur_payload = nbytes
        else:
            cur_names.append(tname)
            cur_sources.add(src_name)
            cur_payload += nbytes

    if cur_names:
        buckets.append((cur_names, cur_sources, cur_payload))

    total_out = len(buckets)
    for idx, (names, sources, payload) in enumerate(buckets, start=1):
        fname = f"model-{idx:05d}-of-{total_out:05d}.safetensors"
        est_aligned = _estimate_safetensors_aligned_size(names, payload, page_alignment_bytes)
        plan.append(
            ShardPlanEntry(
                shard_filename=fname,
                relative_path=f"base/{fname}",
                tensor_names=tuple(names),
                source_shards=tuple(sorted(sources)),
                payload_bytes=payload,
                estimated_aligned_bytes=est_aligned,
                aligned_16k=True,
                within_shard_cap=est_aligned <= max_shard_bytes,
                requires_resplit=True,
            )
        )
    return plan, tensor_to_shard


# ---------------------------------------------------------------------------
# Runtime Head Inspection & Packaging Helpers
# ---------------------------------------------------------------------------


def _inspect_mtp_drafter(
    drafter_path: Path,
    *,
    bf16_policy: BF16DrafterPolicy,
) -> tuple[list[str], int | None, int]:
    """Inspect B9 MTP drafter without materializing large arrays during dry-run.

    Returns `(bf16_tensor_names, shortlist_size, est_aligned_bytes)`.
    Raises `BundleValidationError` immediately if `bfloat16` tensors are found and
    `bf16_policy == "reject"` (Primitive 2.1 hard precision lock).
    """
    if not drafter_path.is_file():
        raise BundleValidationError(f"B9 MTP drafter file does not exist: {drafter_path}")

    suffix = drafter_path.suffix.lower()
    bf16_names: list[str] = []
    shortlist_size: int | None = None
    est_bytes = _align_up(drafter_path.stat().st_size, APPLE_SILICON_PAGE_BYTES)

    if suffix == ".safetensors":
        tensors_meta, _, _, _ = _read_safetensors_header(drafter_path)
        for name, desc in sorted(tensors_meta.items()):
            dtype_str = str(desc.get("dtype", "")).upper()
            if dtype_str == "BF16":
                bf16_names.append(name)
            if name == "shortlist_ids":
                shape = desc.get("shape", [])
                if shape:
                    shortlist_size = int(shape[0])
    elif suffix == ".npz":
        loaded = mx.load(str(drafter_path))
        if not isinstance(loaded, dict):
            raise BundleValidationError(f"Expected weight mapping in {drafter_path}")
        for name, arr in sorted(loaded.items()):
            if arr.dtype == mx.bfloat16:
                bf16_names.append(str(name))
            if str(name) == "shortlist_ids" and arr.ndim >= 1:
                shortlist_size = int(arr.shape[0])
    elif suffix in (".pt", ".pth", ".bin"):
        tensors, _, sl = _load_pytorch_mtp_checkpoint(drafter_path)
        shortlist_size = sl
        for name, arr in sorted(tensors.items()):
            if arr.dtype == mx.bfloat16:
                bf16_names.append(str(name))
    else:
        raise BundleValidationError(
            f"Unsupported B9 MTP drafter format {drafter_path.suffix!r}; "
            f"expected .safetensors, .npz, or .pt"
        )

    if bf16_names and bf16_policy == "reject":
        sample = ", ".join(bf16_names[:5])
        more = f" (+{len(bf16_names) - 5} more)" if len(bf16_names) > 5 else ""
        raise BundleValidationError(
            f"Refusing to pack B9 MTP drafter (Primitive 2.1 violation): "
            f"{len(bf16_names)} tensor(s) have forbidden dtype bfloat16 ({sample}{more}). "
            f"Export strictly in float16 or pass bf16_drafter_policy='convert_to_fp16'."
        )
    return bf16_names, shortlist_size, est_bytes


def _load_pytorch_mtp_checkpoint(
    path: Path,
) -> tuple[dict[str, mx.array], dict[str, str], int | None]:
    """Load a breakout Stage 4 PyTorch `.pt` MTP drafter checkpoint when `torch` is installed."""
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as exc:
        raise BundleValidationError(
            f"Cannot ingest PyTorch MTP checkpoint {path.name} because 'torch' is not "
            f"installed in this environment. Convert the drafter to .safetensors first "
            f"(e.g., via breakout's FP16 safetensors exporter) or run in an environment with torch."
        ) from exc

    obj = torch.load(str(path), map_location="cpu", weights_only=False)
    if not isinstance(obj, dict) or "state_dict" not in obj:
        raise BundleValidationError(
            f"Invalid breakout MTP checkpoint {path}: expected dict with 'state_dict'"
        )
    metadata: dict[str, str] = {}
    if isinstance(obj.get("cfg"), dict):
        metadata["mtp_config"] = json.dumps(obj["cfg"])

    tensors: dict[str, mx.array] = {}
    for name, t in obj["state_dict"].items():
        if t.dtype == torch.bfloat16:
            # Preserve BF16 marker in MLX so Primitive 2.1 policy decides reject vs convert!
            arr = mx.array(t.detach().cpu().float().numpy()).astype(mx.bfloat16)
        elif t.dtype == torch.float16:
            arr = mx.array(t.detach().cpu().numpy(), dtype=mx.float16)
        elif t.dtype in (torch.int64, torch.int32):
            arr = mx.array(t.detach().cpu().numpy().astype(np.int32))
        else:
            arr = mx.array(t.detach().cpu().numpy())
        tensors[str(name)] = arr

    shortlist_size: int | None = None
    if "shortlist_ids" in obj and obj["shortlist_ids"] is not None:
        sl = [int(x) for x in obj["shortlist_ids"]]
        tensors["shortlist_ids"] = mx.array(sl, dtype=mx.int32)
        shortlist_size = len(sl)
    elif "shortlist_ids" in tensors:
        shortlist_size = int(tensors["shortlist_ids"].shape[0])
    return tensors, metadata, shortlist_size


def _package_mtp_drafter(
    src_path: Path,
    out_path: Path,
    *,
    bf16_policy: BF16DrafterPolicy,
    alignment_bytes: int,
) -> tuple[list[str], int | None]:
    """Load, enforce Primitive 2.1 FP16 lock, and write 16 KiB-aligned `drafter/mtp_fp16.safetensors`."""
    suffix = src_path.suffix.lower()
    metadata: dict[str, str] = {}
    if suffix == ".safetensors":
        loaded_pair = mx.load(str(src_path), return_metadata=True)
        raw_weights, raw_meta = loaded_pair
        weights = {str(k): v for k, v in raw_weights.items()}
        metadata = {str(k): str(v) for k, v in (raw_meta or {}).items()}
    elif suffix == ".npz":
        loaded = mx.load(str(src_path))
        if not isinstance(loaded, dict):
            raise BundleValidationError(f"Expected dict from {src_path}")
        weights = {str(k): v for k, v in loaded.items()}
    elif suffix in (".pt", ".pth", ".bin"):
        weights, metadata, _ = _load_pytorch_mtp_checkpoint(src_path)
    else:
        raise BundleValidationError(f"Unsupported B9 MTP drafter format: {src_path.suffix}")

    converted: list[str] = []
    out_weights: dict[str, mx.array] = {}
    for name, arr in sorted(weights.items()):
        if arr.dtype == mx.bfloat16:
            if bf16_policy == "reject":
                raise BundleValidationError(
                    f"Refusing to pack B9 MTP drafter tensor {name!r}: bfloat16 is forbidden "
                    f"under Primitive 2.1 (pass bf16_drafter_policy='convert_to_fp16' to convert)"
                )
            arr = arr.astype(mx.float16)
            converted.append(name)
        elif arr.dtype == mx.float32 and name != "shortlist_ids":
            arr = arr.astype(mx.float16)
        out_weights[name] = arr

    metadata["verify_dtype"] = "float16"
    metadata["forbid_bf16_verify"] = "true"
    save_page_aligned_safetensors(
        out_path,
        out_weights,
        metadata=metadata,
        alignment_bytes=alignment_bytes,
    )
    shortlist_size = (
        int(out_weights["shortlist_ids"].shape[0])
        if "shortlist_ids" in out_weights and out_weights["shortlist_ids"].ndim >= 1
        else None
    )
    return converted, shortlist_size


def _resolve_think_prm_source(
    src_path: Path,
    tmp_root: Path,
) -> Path:
    """Resolve a B8 ThinkPRM adapter from flat dir, nested PEFT `think_prm/` dir, or `.tar.gz`."""
    if not src_path.exists():
        raise BundleValidationError(f"B8 ThinkPRM source does not exist: {src_path}")

    candidate_dir = src_path
    if src_path.is_file() and src_path.name.endswith(".tar.gz"):
        candidate_dir = _safe_extract_tar_gz(src_path, tmp_root / "think_prm_extracted")

    if (candidate_dir / "adapter_config.json").is_file() and (
        candidate_dir / "adapter_model.safetensors"
    ).is_file():
        return candidate_dir

    # Support `PeftModel.save_pretrained(save_dir, selected_adapters=["think_prm"])` nested layout
    for sub in (candidate_dir / "think_prm",):
        if (sub / "adapter_config.json").is_file() and (
            sub / "adapter_model.safetensors"
        ).is_file():
            return sub

    # Generic single-child subdirectory search
    for cfg in sorted(candidate_dir.rglob("adapter_config.json")):
        if (cfg.parent / "adapter_model.safetensors").is_file():
            return cfg.parent

    raise BundleValidationError(
        f"B8 ThinkPRM source {src_path} is missing adapter_config.json and adapter_model.safetensors"
    )


def _load_think_prm_calibration(
    prm_src_dir: Path,
    explicit_cal_path: Path | None,
    discovered_tau_accept: float | None,
) -> dict[str, Any]:
    """Normalize ThinkPRM calibration from native `calibration.json` or breakout Stage 4 JSONs."""
    cal: dict[str, Any] = {
        "pass_token_id": 0,
        "fail_token_id": 0,
        "tau_accept": 0.72,
        "tau_revise": 0.40,
        "tau_lp": -0.35,
    }
    if discovered_tau_accept is not None:
        cal["tau_accept"] = float(discovered_tau_accept)

    cal_candidates = [
        p
        for p in (
            explicit_cal_path,
            prm_src_dir / "calibration.json",
            prm_src_dir.parent / "calibration.json",
            prm_src_dir.parent / "b8_calibration.json",
        )
        if p is not None and p.is_file()
    ]
    for cal_path in cal_candidates:
        raw = json.loads(cal_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            continue
        # Native .sgbundle calibration.json
        for k in ("pass_token_id", "fail_token_id"):
            if k in raw and raw[k] is not None:
                cal[k] = int(raw[k])
        for k in ("tau_accept", "tau_revise", "tau_lp"):
            if k in raw and raw[k] is not None:
                cal[k] = float(raw[k])
        if "min_mean_logprob" in raw and raw["min_mean_logprob"] is not None:
            cal["tau_lp"] = float(raw["min_mean_logprob"])
        # Breakout Gemma-4 `b8_calibration.json` schema
        nested = raw.get("calibration")
        if isinstance(nested, dict):
            if "calibrated_prm_threshold" in nested:
                cal["tau_accept"] = float(nested["calibrated_prm_threshold"])
            if "tau_accept" in nested:
                cal["tau_accept"] = float(nested["tau_accept"])
            if "tau_revise" in nested:
                cal["tau_revise"] = float(nested["tau_revise"])
        # Breakout Qwen3.8 `stage4_result*.json` schema
        if "calibrated_tau_prm" in raw and raw["calibrated_tau_prm"] is not None:
            cal["tau_accept"] = float(raw["calibrated_tau_prm"])
        break
    return cal


def _package_think_prm(
    src_path: Path,
    out_dir: Path,
    *,
    explicit_cal_path: Path | None,
    discovered_tau_accept: float | None,
    alignment_bytes: int,
    tmp_root: Path,
) -> B8ThinkPRMSpec:
    prm_src = _resolve_think_prm_source(src_path, tmp_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(prm_src / "adapter_config.json", out_dir / "adapter_config.json")
    raw_weights = mx.load(str(prm_src / "adapter_model.safetensors"))
    if not isinstance(raw_weights, dict):
        raise BundleValidationError("Expected dict in ThinkPRM adapter_model.safetensors")
    fp16_weights: dict[str, mx.array] = {
        str(k): (v.astype(mx.float16) if v.dtype == mx.bfloat16 else v)
        for k, v in raw_weights.items()
    }
    save_page_aligned_safetensors(
        out_dir / "adapter_model.safetensors",
        fp16_weights,
        alignment_bytes=alignment_bytes,
    )

    cal = _load_think_prm_calibration(prm_src, explicit_cal_path, discovered_tau_accept)
    (out_dir / "calibration.json").write_text(
        json.dumps(cal, indent=2) + "\n", encoding="utf-8"
    )
    return B8ThinkPRMSpec(
        enabled=True,
        path="adapters/think_prm",
        mode="dual_adapter_hotswap",
        on_policy_verified=True,
        max_hotswap_ms=7.0,
        pass_token_id=int(cal["pass_token_id"]),
        fail_token_id=int(cal["fail_token_id"]),
        tau_accept=float(cal["tau_accept"]),
        tau_revise=float(cal["tau_revise"]),
        min_mean_logprob=float(cal["tau_lp"]),
        max_escalation_rate=0.20,
    )


def _package_rag(
    src_dir: Path,
    out_dir: Path,
    *,
    alignment_bytes: int,
) -> B10SSDRAGSpec:
    if not src_dir.is_dir():
        raise BundleValidationError(f"B10 RAG directory does not exist: {src_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    docs_src = src_dir / "docs.jsonl"
    if docs_src.is_file():
        shutil.copy2(docs_src, out_dir / "docs.jsonl")

    emb_src = src_dir / "embeddings.npy"
    if emb_src.is_file():
        emb = np.load(emb_src)
        save_page_aligned_npy(
            out_dir / "embeddings.npy", emb, alignment_bytes=alignment_bytes
        )

    for opt_name in ("bm25_index.bin", "bge_small_fp16.onnx"):
        cand = src_dir / opt_name
        if cand.is_file():
            shutil.copy2(cand, out_dir / opt_name)

    rag_meta: dict[str, Any] = {}
    if (src_dir / "manifest.json").is_file():
        rag_meta = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))

    if (out_dir / "docs.jsonl").is_file():
        doc_lines = [
            ln
            for ln in (out_dir / "docs.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        rag_meta["doc_count"] = len(doc_lines)
        rag_meta["docs_sha256"] = compute_file_sha256(out_dir / "docs.jsonl")
    if (out_dir / "embeddings.npy").is_file():
        rag_meta["embeddings_sha256"] = compute_file_sha256(out_dir / "embeddings.npy")

    thresholds = rag_meta.get("thresholds") if isinstance(rag_meta.get("thresholds"), dict) else {}
    min_dense = float(rag_meta.get("min_dense_sim", thresholds.get("min_dense_sim", 0.68)))
    min_bm25 = float(rag_meta.get("min_bm25", thresholds.get("min_bm25", 8.0)))
    dense_w = float(rag_meta.get("dense_weight", thresholds.get("dense_weight", 0.65)))
    rag_meta.setdefault("min_dense_sim", min_dense)
    rag_meta.setdefault("min_bm25", min_bm25)
    rag_meta.setdefault("dense_weight", dense_w)
    (out_dir / "manifest.json").write_text(
        json.dumps(rag_meta, indent=2) + "\n", encoding="utf-8"
    )
    return B10SSDRAGSpec(
        enabled=True,
        path="rag",
        min_dense_sim=min_dense,
        min_bm25=min_bm25,
        dense_weight=dense_w,
        abstain_token="ABSTAIN",
        target_non_hallucination=0.9375,
    )


def _package_ttt(
    src_dir: Path,
    out_dir: Path,
    *,
    alignment_bytes: int,
) -> B4TTTSpec:
    if not src_dir.is_dir():
        raise BundleValidationError(f"B4 TTT-Titans directory does not exist: {src_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg_data: dict[str, Any] = {
        "layer_indices": [25, 27, 29],
        "bottleneck": 128,
        "hidden": 256,
        "trigger_min_tokens": 8192,
        "chunk_size": 128,
        "context_overlap": 64,
        "fast_weight_dtype": "float32",
        "max_fast_delta_norm": 2.0,
    }
    cfg_src = src_dir / "ttt_config.json"
    if cfg_src.is_file():
        cfg_data.update(json.loads(cfg_src.read_text(encoding="utf-8")))
    if str(cfg_data.get("fast_weight_dtype", "float32")).lower() != "float32":
        raise BundleValidationError(
            f"B4 TTT-Titans fast_weight_dtype must be 'float32', got {cfg_data.get('fast_weight_dtype')!r}"
        )
    (out_dir / "ttt_config.json").write_text(
        json.dumps(cfg_data, indent=2) + "\n", encoding="utf-8"
    )

    wt_src = src_dir / "ttt_meta_weights.safetensors"
    if wt_src.is_file():
        raw_wt = mx.load(str(wt_src))
        if not isinstance(raw_wt, dict):
            raise BundleValidationError("Expected dict in ttt_meta_weights.safetensors")
        save_page_aligned_safetensors(
            out_dir / "ttt_meta_weights.safetensors",
            {str(k): v.astype(mx.float32) if v.dtype in (mx.float16, mx.bfloat16) else v for k, v in raw_wt.items()},
            alignment_bytes=alignment_bytes,
        )

    return B4TTTSpec(
        enabled=True,
        path="ttt",
        trigger_min_tokens=int(cfg_data.get("trigger_min_tokens", 8192)),
        chunk_size=int(cfg_data.get("chunk_size", 128)),
        context_overlap=int(cfg_data.get("context_overlap", 64)),
        fast_weight_dtype="float32",
        max_fast_delta_norm=float(cfg_data.get("max_fast_delta_norm", 2.0)),
    )


def _package_ple(
    src_path: Path,
    out_dir: Path,
    *,
    alignment_bytes: int,
) -> None:
    if not src_path.exists():
        raise BundleValidationError(f"B3/Qwen4 PLE path does not exist: {src_path}")
    out_dir.mkdir(parents=True, exist_ok=True)
    if src_path.is_dir():
        mmap_src = src_path / "engram_table.mmap"
        meta_src = src_path / "engram_meta.json"
    else:
        mmap_src = src_path
        meta_src = src_path.parent / "engram_meta.json"

    if not mmap_src.is_file():
        raise BundleValidationError(f"Missing PLE engram_table.mmap at {mmap_src}")

    dst_mmap = out_dir / "engram_table.mmap"
    _copy_binary_page_aligned(mmap_src, dst_mmap, alignment_bytes=alignment_bytes)

    meta: dict[str, Any] = {}
    if meta_src.is_file():
        meta = json.loads(meta_src.read_text(encoding="utf-8"))
    meta["aligned_bytes"] = dst_mmap.stat().st_size
    meta["page_size"] = alignment_bytes
    meta["checksum"] = compute_file_sha256(dst_mmap)
    (out_dir / "engram_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )


def _package_sleep(
    src_dir: Path,
    out_dir: Path,
    *,
    alignment_bytes: int,
) -> B11SleepSpec:
    if not src_dir.exists():
        raise BundleValidationError(f"B11 Sleep source does not exist: {src_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_out = out_dir / "checkpoints"
    ckpt_out.mkdir(parents=True, exist_ok=True)

    if src_dir.is_file():
        # Single `anchor_bases_U.safetensors` file provided directly
        raw = mx.load(str(src_dir))
        if not isinstance(raw, dict):
            raise BundleValidationError(f"Expected dict in {src_dir}")
        save_page_aligned_safetensors(
            out_dir / "anchor_bases_U.safetensors",
            {str(k): v for k, v in raw.items()},
            alignment_bytes=alignment_bytes,
        )
        return B11SleepSpec(enabled=True, path="sleep")

    anchor_src = src_dir / "anchor_bases_U.safetensors"
    if anchor_src.is_file():
        raw = mx.load(str(anchor_src))
        if not isinstance(raw, dict):
            raise BundleValidationError(f"Expected dict in {anchor_src}")
        save_page_aligned_safetensors(
            out_dir / "anchor_bases_U.safetensors",
            {str(k): v for k, v in raw.items()},
            alignment_bytes=alignment_bytes,
        )

    ep_db = src_dir / "episodic_buffer.sqlite"
    if ep_db.is_file():
        shutil.copy2(ep_db, out_dir / "episodic_buffer.sqlite")

    ckpt_in = src_dir / "checkpoints"
    copied_ckpts: list[Path] = []
    if ckpt_in.is_dir():
        for ckpt in sorted(ckpt_in.glob("*.safetensors")):
            raw_c = mx.load(str(ckpt))
            if isinstance(raw_c, dict):
                dst_c = ckpt_out / ckpt.name
                save_page_aligned_safetensors(
                    dst_c,
                    {str(k): v for k, v in raw_c.items()},
                    alignment_bytes=alignment_bytes,
                )
                copied_ckpts.append(dst_c)

    active_src = src_dir / "active_delta.safetensors"
    if active_src.is_symlink() or active_src.is_file():
        resolved = active_src.resolve()
        target_name = resolved.name
        if not (ckpt_out / target_name).is_file() and resolved.is_file():
            raw_a = mx.load(str(resolved))
            if isinstance(raw_a, dict):
                target_name = "sleep_0001.safetensors"
                save_page_aligned_safetensors(
                    ckpt_out / target_name,
                    {str(k): v for k, v in raw_a.items()},
                    alignment_bytes=alignment_bytes,
                )
        if (ckpt_out / target_name).is_file():
            link_path = out_dir / "active_delta.safetensors"
            if link_path.exists() or link_path.is_symlink():
                link_path.unlink()
            link_path.symlink_to(Path("checkpoints") / target_name)

    return B11SleepSpec(
        enabled=True,
        path="sleep",
        energy_threshold=0.92,
        max_rank_ratio=0.55,
        max_anchor_leak=1e-6,
        rollback_ring_size=3,
    )


def _estimate_hardware_fit_from_plan(
    *,
    base_weights_bytes: int,
    head_breakdown_mb: dict[str, float],
    hfc: HardwareFitConstraints,
    estimated_kv_gib: float,
    estimated_scratch_gib: float,
    available_metal_ws_gib: float,
) -> HardwareFitAssessment:
    base_gib = base_weights_bytes / _GIB
    runtime_heads_mb = sum(head_breakdown_mb.values())
    total_gib = base_gib + (runtime_heads_mb / 1024.0) + estimated_kv_gib + estimated_scratch_gib

    ws_gib = float(available_metal_ws_gib)
    kv_q8_trigger = ws_gib * hfc.kv_auto_quantize_q8_watermark_pct
    soft_cap = ws_gib * hfc.soft_working_set_watermark_pct
    hard_cap = ws_gib * hfc.hard_working_set_watermark_pct
    headroom = ws_gib - total_gib

    exceeds_hard = total_gib > hard_cap
    exceeds_soft = total_gib > soft_cap
    trigger_q8 = total_gib >= kv_q8_trigger
    status: HardwareFitStatus
    if exceeds_hard:
        status = "HARD_CAP_EXCEEDED"
    elif exceeds_soft:
        status = "SOFT_WATERMARK_EXCEEDED"
    elif trigger_q8:
        status = "Q8_KV_TRIGGERED"
    else:
        status = "OK"

    return HardwareFitAssessment(
        base_weights_gib=round(base_gib, 4),
        runtime_heads_mb=round(runtime_heads_mb, 4),
        kv_cache_gib=round(float(estimated_kv_gib), 4),
        scratch_gib=round(float(estimated_scratch_gib), 4),
        estimated_total_ram_gib=round(total_gib, 4),
        recommended_metal_ws_gib=round(ws_gib, 4),
        kv_q8_trigger_gib=round(kv_q8_trigger, 4),
        soft_cap_gib=round(soft_cap, 4),
        hard_cap_gib=round(hard_cap, 4),
        headroom_gib=round(headroom, 4),
        trigger_q8_kv=trigger_q8,
        exceeds_soft_watermark=exceeds_soft,
        exceeds_hard_cap=exceeds_hard,
        status=status,
        head_breakdown_mb={k: round(v, 4) for k, v in head_breakdown_mb.items()},
    )


# ---------------------------------------------------------------------------
# Public Turnkey Packager Entry Point (`pack_sgbundle`)
# ---------------------------------------------------------------------------


def pack_sgbundle(config: PackBundleConfig) -> PackBundleResult:
    """Package a base HF/MLX model + optional Breakout runtime heads into a validated `.sgbundle-v1`.

    When `config.dry_run=True`, computes the exact shard plan, disk/RAM budget, and
    Apple M5 Pro (`37.44 GiB` Metal working set) hardware fit assessment WITHOUT creating
    `config.out_dir` or writing any bytes to disk.
    """
    t0 = time.perf_counter()
    warnings: list[str] = []

    # 1. Optional breakout Stage 3/4 export auto-discovery
    discovered: BreakoutDiscoveryResult | None = None
    if config.breakout_stage_dir is not None:
        discovered = discover_breakout_layout(config.breakout_stage_dir)

    effective_license = (config.license or (discovered.license if discovered else "") or "apache-2.0").strip().lower()
    if config.commercial_clean_verified is not True:
        raise BundleValidationError(
            "Refusing to pack: commercial_clean_verified must be True (100% commercial-clean policy)"
        )
    if config.zero_teacher_verified is not True:
        raise BundleValidationError(
            "Refusing to pack: zero_teacher_verified must be True (zero external teacher policy)"
        )
    if effective_license not in ALLOWED_COMMERCIAL_LICENSES:
        raise BundleValidationError(
            f"Refusing to pack: unapproved license {effective_license!r}; "
            f"allowed: {sorted(ALLOWED_COMMERCIAL_LICENSES)}"
        )

    think_prm_src = config.think_prm_dir or (discovered.think_prm_dir if discovered else None)
    think_prm_cal_src = config.think_prm_calibration_path or (
        discovered.think_prm_calibration_path if discovered else None
    )
    mtp_drafter_src = config.mtp_drafter_path or (discovered.mtp_drafter_path if discovered else None)
    rag_src = config.rag_dir or (discovered.rag_dir if discovered else None)
    ttt_src = config.ttt_dir or (discovered.ttt_dir if discovered else None)
    ple_src = config.ple_mmap_path or (discovered.ple_mmap_path if discovered else None)
    sleep_src = config.sleep_dir or (discovered.sleep_dir if discovered else None)
    wsp_src = config.wsp_bitmask_path or (discovered.wsp_bitmask_path if discovered else None)

    # 2. Resolve base model dir, read config.json, and plan <= 8 GiB 16 KiB-aligned shards
    base_src_dir = _resolve_base_source_dir(config.base_dir)
    base_cfg = json.loads((base_src_dir / "config.json").read_text(encoding="utf-8"))
    quant_spec = _infer_quantization_spec(base_cfg)

    shard_plan, tensor_to_shard = plan_base_shards(
        base_src_dir,
        max_shard_bytes=config.max_shard_bytes,
        page_alignment_bytes=config.page_alignment_bytes,
    )

    bundle_id = config.bundle_id or _slugify_bundle_id(
        config.out_dir.name if config.out_dir.name else base_src_dir.name
    )
    source_id = (
        config.source_id
        or (discovered.source_id if discovered else None)
        or str(base_cfg.get("_name_or_path") or base_src_dir.name)
    )
    source_revision = config.source_revision or (
        discovered.source_revision if discovered and discovered.source_revision else ""
    )
    vision_sha = config.vision_tower_frozen_sha256 or (
        discovered.vision_tower_frozen_sha256 if discovered else None
    )
    draft_k = (
        discovered.draft_k
        if discovered is not None and discovered.draft_k is not None and config.draft_k == 4
        else config.draft_k
    )

    # 3. Validate Primitive 2.1 on B9 MTP drafter UP FRONT (including during dry_run!)
    bf16_names: list[str] = []
    shortlist_size: int | None = None
    est_mtp_bytes = 0
    if mtp_drafter_src is not None:
        bf16_names, shortlist_size, est_mtp_bytes = _inspect_mtp_drafter(
            mtp_drafter_src, bf16_policy=config.bf16_drafter_policy
        )
        if bf16_names and config.bf16_drafter_policy == "convert_to_fp16":
            warnings.append(
                f"B9 MTP drafter contains {len(bf16_names)} bfloat16 tensor(s); "
                f"will convert to strict float16 per Primitive 2.1"
            )

    # 4. Estimate disk & resident RAM breakdown for dry-run & pre-flight hardware fit check
    enabled_heads = {
        "b8_think_prm": think_prm_src is not None,
        "b9_mtp_drafter": mtp_drafter_src is not None,
        "b10_ssd_rag": rag_src is not None,
        "b4_ttt_titans": ttt_src is not None,
        "b11_local_sleep": sleep_src is not None,
        "b3_ple_mmap": ple_src is not None,
    }
    est_head_breakdown_mb: dict[str, float] = {
        "b8_think_prm": _dir_size_bytes(think_prm_src) / _MIB if think_prm_src else 0.0,
        "b9_mtp_drafter": est_mtp_bytes / _MIB if mtp_drafter_src else 0.0,
        "b10_ssd_rag": _dir_size_bytes(rag_src) / _MIB if rag_src else 0.0,
        "b4_ttt_titans": _dir_size_bytes(ttt_src) / _MIB if ttt_src else 0.0,
        "b11_local_sleep": (
            (sleep_src / "active_delta.safetensors").stat().st_size / _MIB
            if (sleep_src is not None and sleep_src.is_dir() and (sleep_src / "active_delta.safetensors").is_file())
            else 0.0
        ),
    }
    est_base_bytes = sum(s.estimated_aligned_bytes for s in shard_plan)
    est_ple_bytes = _dir_size_bytes(ple_src) if ple_src else 0
    est_sleep_disk_bytes = _dir_size_bytes(sleep_src) if sleep_src else 0
    est_wsp_bytes = _dir_size_bytes(wsp_src) if wsp_src else 0
    est_runtime_heads_bytes = int(round(sum(est_head_breakdown_mb.values()) * _MIB))
    est_total_disk_bytes = (
        est_base_bytes
        + est_runtime_heads_bytes
        + est_ple_bytes
        + est_sleep_disk_bytes
        + est_wsp_bytes
    )

    hfc = HardwareFitConstraints(
        recommended_metal_ws_gib=float(config.available_metal_ws_gib)
    )
    est_hw_fit = _estimate_hardware_fit_from_plan(
        base_weights_bytes=est_base_bytes,
        head_breakdown_mb=est_head_breakdown_mb,
        hfc=hfc,
        estimated_kv_gib=config.estimated_kv_gib,
        estimated_scratch_gib=config.estimated_scratch_gib,
        available_metal_ws_gib=config.available_metal_ws_gib,
    )
    if est_hw_fit.exceeds_hard_cap:
        warnings.append(
            f"Estimated total RAM ({est_hw_fit.estimated_total_ram_gib:.2f} GiB) exceeds "
            f"95% hard Metal WS cap ({est_hw_fit.hard_cap_gib:.2f} GiB)"
        )
    elif est_hw_fit.exceeds_soft_watermark:
        warnings.append(
            f"Estimated total RAM ({est_hw_fit.estimated_total_ram_gib:.2f} GiB) exceeds "
            f"90% soft Metal WS watermark ({est_hw_fit.soft_cap_gib:.2f} GiB)"
        )
    elif est_hw_fit.trigger_q8_kv:
        warnings.append(
            f"Estimated total RAM ({est_hw_fit.estimated_total_ram_gib:.2f} GiB) triggers "
            f"80% Q8 KV quantization watermark ({est_hw_fit.kv_q8_trigger_gib:.2f} GiB)"
        )

    if config.dry_run:
        return PackBundleResult(
            bundle_dir=config.out_dir,
            bundle_id=bundle_id,
            dry_run=True,
            shard_plan=shard_plan,
            total_disk_bytes=est_total_disk_bytes,
            base_weights_bytes=est_base_bytes,
            runtime_heads_bytes=est_runtime_heads_bytes,
            head_breakdown_mb={k: round(v, 4) for k, v in est_head_breakdown_mb.items()},
            hardware_fit=est_hw_fit,
            enabled_heads=enabled_heads,
            bf16_tensors_converted=bf16_names if config.bf16_drafter_policy == "convert_to_fp16" else [],
            sha256_file_count=0,
            manifest_path=None,
            validation_report=None,
            warnings=warnings,
            elapsed_s=round(time.perf_counter() - t0, 4),
        )

    # 5. Live packaging: prepare output directory cleanly
    out_dir = config.out_dir
    if out_dir.exists():
        if not config.overwrite:
            raise FileExistsError(
                f"Output bundle directory already exists: {out_dir} (pass overwrite=True to replace)"
            )
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 5a. tokenizer/
    tok_out = out_dir / "tokenizer"
    tok_out.mkdir(parents=True, exist_ok=True)
    tok_sources: list[Path] = []
    if config.tokenizer_dir is not None:
        tok_sources.append(config.tokenizer_dir)
    if (config.base_dir / "tokenizer").is_dir():
        tok_sources.append(config.base_dir / "tokenizer")
    tok_sources.append(base_src_dir)
    if base_src_dir != config.base_dir:
        tok_sources.append(config.base_dir)

    copied_tok_files: set[str] = set()
    for tsrc in tok_sources:
        if not tsrc.is_dir():
            continue
        for fname in _TOKENIZER_FILES:
            if fname in copied_tok_files:
                continue
            cand = tsrc / fname
            if cand.is_file():
                shutil.copy2(cand, tok_out / fname)
                copied_tok_files.add(fname)

    # 5b. base/ (config.json + <= 8 GiB, 16 KiB-aligned safetensors shards)
    base_out = out_dir / "base"
    base_out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(base_src_dir / "config.json", base_out / "config.json")

    actual_plan: list[ShardPlanEntry] = []
    loaded_cache: dict[Path, dict[str, mx.array]] = {}

    for entry in shard_plan:
        dst_shard = base_out / entry.shard_filename
        if not entry.requires_resplit and len(entry.source_shards) == 1:
            src_shard = base_src_dir / entry.source_shards[0]
            if src_shard.stat().st_size <= _DIRECT_REWRITE_THRESHOLD_BYTES:
                loaded = mx.load(str(src_shard))
                if not isinstance(loaded, dict):
                    raise BundleValidationError(f"Expected weight dict in {src_shard}")
                save_page_aligned_safetensors(
                    dst_shard,
                    {str(k): v for k, v in loaded.items()},
                    alignment_bytes=config.page_alignment_bytes,
                )
            else:
                _copy_safetensors_page_aligned(
                    src_shard, dst_shard, alignment_bytes=config.page_alignment_bytes
                )
        else:
            shard_arrays: dict[str, mx.array] = {}
            for tname in entry.tensor_names:
                src_shard = tensor_to_shard[tname]
                if src_shard not in loaded_cache:
                    raw = mx.load(str(src_shard))
                    if not isinstance(raw, dict):
                        raise BundleValidationError(f"Expected weight dict in {src_shard}")
                    loaded_cache[src_shard] = {str(k): v for k, v in raw.items()}
                shard_arrays[tname] = loaded_cache[src_shard][tname]
            save_page_aligned_safetensors(
                dst_shard,
                shard_arrays,
                alignment_bytes=config.page_alignment_bytes,
            )

        actual_size = dst_shard.stat().st_size
        aligned_ok = actual_size > 0 and (actual_size % config.page_alignment_bytes == 0)
        cap_ok = actual_size <= config.max_shard_bytes
        if not cap_ok:
            raise BundleValidationError(
                f"Emitted shard {entry.relative_path} ({actual_size} bytes) exceeded "
                f"max_shard_bytes ({config.max_shard_bytes} bytes)"
            )
        actual_plan.append(
            ShardPlanEntry(
                shard_filename=entry.shard_filename,
                relative_path=entry.relative_path,
                tensor_names=entry.tensor_names,
                source_shards=entry.source_shards,
                payload_bytes=entry.payload_bytes,
                estimated_aligned_bytes=entry.estimated_aligned_bytes,
                actual_bytes=actual_size,
                aligned_16k=aligned_ok,
                within_shard_cap=cap_ok,
                requires_resplit=entry.requires_resplit,
            )
        )
    loaded_cache.clear()

    # 5c. Optional runtime heads & sidecars
    converted_bf16: list[str] = []
    with tempfile.TemporaryDirectory(prefix="sgbundle_pack_") as tmp_str:
        tmp_root = Path(tmp_str)

        if think_prm_src is not None:
            b8_spec = _package_think_prm(
                think_prm_src,
                out_dir / "adapters" / "think_prm",
                explicit_cal_path=think_prm_cal_src,
                discovered_tau_accept=discovered.calibrated_tau_accept if discovered else None,
                alignment_bytes=config.page_alignment_bytes,
                tmp_root=tmp_root,
            )
        else:
            b8_spec = B8ThinkPRMSpec(enabled=False)

        if mtp_drafter_src is not None:
            converted_bf16, actual_shortlist = _package_mtp_drafter(
                mtp_drafter_src,
                out_dir / "drafter" / "mtp_fp16.safetensors",
                bf16_policy=config.bf16_drafter_policy,
                alignment_bytes=config.page_alignment_bytes,
            )
            b9_spec = B9MTPDrafterSpec(
                enabled=True,
                path="drafter/mtp_fp16.safetensors",
                verify_dtype="float16",
                forbid_bf16_verify=True,
                draft_k=int(draft_k),
                vocab_shortlist_size=int(actual_shortlist or shortlist_size or 16384),
                near_tie_margin_fp16=float(config.near_tie_margin_fp16),
            )
        else:
            b9_spec = B9MTPDrafterSpec(enabled=False)

        if rag_src is not None:
            b10_spec = _package_rag(
                rag_src,
                out_dir / "rag",
                alignment_bytes=config.page_alignment_bytes,
            )
        else:
            b10_spec = B10SSDRAGSpec(enabled=False)

        if ttt_src is not None:
            b4_spec = _package_ttt(
                ttt_src,
                out_dir / "ttt",
                alignment_bytes=config.page_alignment_bytes,
            )
        else:
            b4_spec = B4TTTSpec(enabled=False)

        if ple_src is not None:
            _package_ple(
                ple_src,
                out_dir / "ple",
                alignment_bytes=config.page_alignment_bytes,
            )

        if sleep_src is not None:
            b11_spec = _package_sleep(
                sleep_src,
                out_dir / "sleep",
                alignment_bytes=config.page_alignment_bytes,
            )
        else:
            b11_spec = B11SleepSpec(enabled=False)

        if wsp_src is not None and wsp_src.is_file():
            wsp_out = out_dir / "wsp"
            wsp_out.mkdir(parents=True, exist_ok=True)
            shutil.copy2(wsp_src, wsp_out / "deletion_bitmask.json")

    # 6. Streaming SHA-256 content-addressed manifest across all regular non-symlink files
    sha_manifest: dict[str, str] = {}
    total_disk_bytes = 0
    for fpath in sorted(out_dir.rglob("*")):
        if not fpath.is_file() or fpath.is_symlink():
            continue
        rel = fpath.relative_to(out_dir).as_posix()
        if rel == "manifest.json":
            continue
        sha_manifest[rel] = compute_file_sha256(fpath)
        total_disk_bytes += fpath.stat().st_size

    manifest = SGBundleManifest(
        bundle_format=SGBUNDLE_FORMAT,
        bundle_id=bundle_id,
        license=effective_license,
        commercial_clean_verified=True,
        zero_teacher_verified=True,
        base_model=BaseModelSpec(
            source_id=source_id,
            source_revision=source_revision,
            quantization=quant_spec,
            folded_stages=tuple(config.folded_stages),
            max_shard_bytes=int(config.max_shard_bytes),
            page_alignment_bytes=int(config.page_alignment_bytes),
            vision_tower_frozen_sha256=vision_sha,
        ),
        b8_think_prm=b8_spec,
        b9_mtp_drafter=b9_spec,
        b10_ssd_rag=b10_spec,
        b4_ttt_titans=b4_spec,
        b11_local_sleep=b11_spec,
        hardware_fit_constraints=hfc,
        sha256_manifest=sha_manifest,
    )
    manifest_path = out_dir / "manifest.json"
    manifest.to_json_file(manifest_path)
    total_disk_bytes += manifest_path.stat().st_size

    # 7. Immediate self-validation via `validate_sgbundle(..., verify_sha256=True, check_alignment=True)`!
    report = validate_sgbundle(
        out_dir,
        verify_sha256=True,
        check_alignment=True,
        strict_shard_alignment=True,
        raise_on_error=True,
        estimated_kv_gib=config.estimated_kv_gib,
        estimated_scratch_gib=config.estimated_scratch_gib,
        available_metal_ws_gib=config.available_metal_ws_gib,
    )
    assert report.hardware_fit is not None

    actual_base_bytes = sum(s.actual_bytes or 0 for s in actual_plan)
    actual_runtime_heads_bytes = int(round(report.hardware_fit.runtime_heads_mb * _MIB))

    return PackBundleResult(
        bundle_dir=out_dir.resolve(),
        bundle_id=bundle_id,
        dry_run=False,
        shard_plan=actual_plan,
        total_disk_bytes=total_disk_bytes,
        base_weights_bytes=actual_base_bytes,
        runtime_heads_bytes=actual_runtime_heads_bytes,
        head_breakdown_mb=dict(report.hardware_fit.head_breakdown_mb),
        hardware_fit=report.hardware_fit,
        enabled_heads=enabled_heads,
        bf16_tensors_converted=converted_bf16,
        sha256_file_count=len(sha_manifest),
        manifest_path=manifest_path.resolve(),
        validation_report=report,
        warnings=list(warnings) + list(report.warnings),
        elapsed_s=round(time.perf_counter() - t0, 4),
    )


__all__ = [
    "BF16DrafterPolicy",
    "BreakoutDiscoveryResult",
    "PackBundleConfig",
    "PackBundleResult",
    "ShardPlanEntry",
    "discover_breakout_layout",
    "pack_sgbundle",
    "plan_base_shards",
]
