"""`.sgbundle-v1` Unified Artifact Bundle Loader, Validator, and Synthetic Builder.

Implements Section 2 (Unified Artifact Bundle Format `.sgbundle` v1), Primitive 2.1
hard precision lock (`FP16` mandatory / `BF16` forbidden for B9 MTP speculative
verification), 16 KiB Apple Silicon VM page alignment checks, `<= 8 GiB` Metal shard
caps, SHA-256 content-addressed manifest verification, and M5 Pro (`37.44 GiB` Metal
working set) hardware-fit watermark governance from `ENGINE_HARNESS_SPEC.md`.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import mlx.core as mx
import numpy as np

# ---------------------------------------------------------------------------
# Spec Constants (`ENGINE_HARNESS_SPEC.md` Sections 1, 2, 3.1, 6)
# ---------------------------------------------------------------------------

SGBUNDLE_FORMAT = "sgbundle-v1"
APPLE_SILICON_PAGE_BYTES = 16384  # 16 KiB Apple Silicon VM page boundary
MAX_SHARD_BYTES_CAP = 8 * (1024**3)  # 8589934592 bytes (8 GiB < 28.08 GiB Metal cap)

M5_PRO_METAL_MAX_BUFFER_GIB = 28.08
M5_PRO_RECOMMENDED_METAL_WS_GIB = 37.44
KV_Q8_AUTO_WATERMARK_PCT = 0.80  # 29.952 GiB on 37.44 GiB WS
SOFT_WATERMARK_PCT = 0.90  # 33.696 GiB on 37.44 GiB WS
HARD_WATERMARK_PCT = 0.95  # 35.568 GiB on 37.44 GiB WS
FLAGSHIP_RUNTIME_HEADS_CAP_MB = 138.5  # Section 2.2 flagship runtime sidecars bound

ALLOWED_COMMERCIAL_LICENSES: frozenset[str] = frozenset(
    {
        "apache-2.0",
        "mit",
        "openmdw-1.1",
        "bsd-3-clause",
        "bsd-2-clause",
        "isc",
    }
)

_SHA256_CHUNK_BYTES = 1024 * 1024  # 1 MiB streaming digest reads
_GIB = float(1024**3)
_MIB = float(1024**2)

HardwareFitStatus = Literal[
    "OK",
    "Q8_KV_TRIGGERED",
    "SOFT_WATERMARK_EXCEEDED",
    "HARD_CAP_EXCEEDED",
]


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class BundleValidationError(ValueError):
    """Raised when an `.sgbundle-v1` artifact violates a mandatory boot invariant."""

    def __init__(
        self,
        message: str,
        *,
        errors: list[str] | tuple[str, ...] = (),
        report: SGBundleValidationReport | None = None,
    ) -> None:
        super().__init__(message)
        self.errors: tuple[str, ...] = tuple(errors) if errors else (message,)
        self.report: SGBundleValidationReport | None = report


# ---------------------------------------------------------------------------
# Structured Manifest Dataclasses (Verbatim Section 2.3 Contract)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QuantizationSpec:
    """Base weight quantization descriptor."""

    method: str = "affine_q4"
    bits: int = 4
    group_size: int = 64
    effective_bits_per_param: float = 4.5

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> QuantizationSpec:
        d = data or {}
        return cls(
            method=str(d.get("method", "affine_q4")),
            bits=int(d.get("bits", 4)),
            group_size=int(d.get("group_size", 64)),
            effective_bits_per_param=float(d.get("effective_bits_per_param", 4.5)),
        )


@dataclass(frozen=True)
class BaseModelSpec:
    """Canonical `base_model` block of `.sgbundle-v1` `manifest.json`."""

    source_id: str
    source_revision: str = ""
    quantization: QuantizationSpec = field(default_factory=QuantizationSpec)
    folded_stages: tuple[str, ...] = (
        "B5_stage0",
        "B14_mdl_seed",
        "B11_svd_sleep",
        "B7_cascade_rlvr",
        "C1_dare_ties_4way",
    )
    max_shard_bytes: int = MAX_SHARD_BYTES_CAP
    page_alignment_bytes: int = APPLE_SILICON_PAGE_BYTES
    vision_tower_frozen_sha256: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BaseModelSpec:
        if not isinstance(data, dict):
            raise ValueError("base_model must be a JSON object")
        q_raw = data.get("quantization")
        quant = (
            q_raw
            if isinstance(q_raw, QuantizationSpec)
            else QuantizationSpec.from_dict(q_raw)
        )
        stages_raw = data.get(
            "folded_stages",
            (
                "B5_stage0",
                "B14_mdl_seed",
                "B11_svd_sleep",
                "B7_cascade_rlvr",
                "C1_dare_ties_4way",
            ),
        )
        vision_sha = data.get("vision_tower_frozen_sha256")
        return cls(
            source_id=str(data.get("source_id", "")),
            source_revision=str(data.get("source_revision", "")),
            quantization=quant,
            folded_stages=tuple(str(s) for s in stages_raw),
            max_shard_bytes=int(data.get("max_shard_bytes", MAX_SHARD_BYTES_CAP)),
            page_alignment_bytes=int(
                data.get("page_alignment_bytes", APPLE_SILICON_PAGE_BYTES)
            ),
            vision_tower_frozen_sha256=(
                str(vision_sha) if vision_sha is not None else None
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "source_id": self.source_id,
            "source_revision": self.source_revision,
            "quantization": asdict(self.quantization),
            "folded_stages": list(self.folded_stages),
            "max_shard_bytes": int(self.max_shard_bytes),
            "page_alignment_bytes": int(self.page_alignment_bytes),
        }
        if self.vision_tower_frozen_sha256 is not None:
            out["vision_tower_frozen_sha256"] = self.vision_tower_frozen_sha256
        return out


@dataclass(frozen=True)
class B8ThinkPRMSpec:
    """Canonical `runtime_heads.b8_think_prm` specification."""

    enabled: bool = True
    path: str = "adapters/think_prm"
    mode: str = "dual_adapter_hotswap"
    on_policy_verified: bool = True
    max_hotswap_ms: float = 7.0
    pass_token_id: int = 0
    fail_token_id: int = 0
    tau_accept: float = 0.72
    tau_revise: float = 0.40
    min_mean_logprob: float = -0.35
    max_escalation_rate: float = 0.20

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> B8ThinkPRMSpec:
        d = data or {}
        return cls(
            enabled=bool(d.get("enabled", True)),
            path=str(d.get("path", "adapters/think_prm")),
            mode=str(d.get("mode", "dual_adapter_hotswap")),
            on_policy_verified=bool(d.get("on_policy_verified", True)),
            max_hotswap_ms=float(d.get("max_hotswap_ms", 7.0)),
            pass_token_id=int(d.get("pass_token_id", 0)),
            fail_token_id=int(d.get("fail_token_id", 0)),
            tau_accept=float(d.get("tau_accept", 0.72)),
            tau_revise=float(d.get("tau_revise", 0.40)),
            min_mean_logprob=float(d.get("min_mean_logprob", -0.35)),
            max_escalation_rate=float(d.get("max_escalation_rate", 0.20)),
        )


@dataclass(frozen=True)
class B9MTPDrafterSpec:
    """Canonical `runtime_heads.b9_mtp_drafter` specification (Primitive 2.1)."""

    enabled: bool = True
    path: str = "drafter/mtp_fp16.safetensors"
    verify_dtype: str = "float16"
    forbid_bf16_verify: bool = True
    draft_k: int = 4
    vocab_shortlist_size: int = 16384
    near_tie_margin_fp16: float = 0.15

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> B9MTPDrafterSpec:
        d = data or {}
        return cls(
            enabled=bool(d.get("enabled", True)),
            path=str(d.get("path", "drafter/mtp_fp16.safetensors")),
            verify_dtype=str(d.get("verify_dtype", "float16")),
            forbid_bf16_verify=bool(d.get("forbid_bf16_verify", True)),
            draft_k=int(d.get("draft_k", 4)),
            vocab_shortlist_size=int(d.get("vocab_shortlist_size", 16384)),
            near_tie_margin_fp16=float(d.get("near_tie_margin_fp16", 0.15)),
        )


@dataclass(frozen=True)
class B10SSDRAGSpec:
    """Canonical `runtime_heads.b10_ssd_rag` specification."""

    enabled: bool = True
    path: str = "rag"
    min_dense_sim: float = 0.68
    min_bm25: float = 8.0
    dense_weight: float = 0.65
    abstain_token: str = "ABSTAIN"
    target_non_hallucination: float = 0.9375

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> B10SSDRAGSpec:
        d = data or {}
        return cls(
            enabled=bool(d.get("enabled", True)),
            path=str(d.get("path", "rag")),
            min_dense_sim=float(d.get("min_dense_sim", 0.68)),
            min_bm25=float(d.get("min_bm25", 8.0)),
            dense_weight=float(d.get("dense_weight", 0.65)),
            abstain_token=str(d.get("abstain_token", "ABSTAIN")),
            target_non_hallucination=float(d.get("target_non_hallucination", 0.9375)),
        )


@dataclass(frozen=True)
class B4TTTSpec:
    """Canonical `runtime_heads.b4_ttt_titans` specification."""

    enabled: bool = True
    path: str = "ttt"
    trigger_min_tokens: int = 8192
    chunk_size: int = 128
    context_overlap: int = 64
    fast_weight_dtype: str = "float32"
    max_fast_delta_norm: float = 2.0

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> B4TTTSpec:
        d = data or {}
        return cls(
            enabled=bool(d.get("enabled", True)),
            path=str(d.get("path", "ttt")),
            trigger_min_tokens=int(d.get("trigger_min_tokens", 8192)),
            chunk_size=int(d.get("chunk_size", 128)),
            context_overlap=int(d.get("context_overlap", 64)),
            fast_weight_dtype=str(d.get("fast_weight_dtype", "float32")),
            max_fast_delta_norm=float(d.get("max_fast_delta_norm", 2.0)),
        )


@dataclass(frozen=True)
class B11SleepSpec:
    """Canonical `runtime_heads.b11_local_sleep` specification."""

    enabled: bool = True
    path: str = "sleep"
    energy_threshold: float = 0.92
    max_rank_ratio: float = 0.55
    max_anchor_leak: float = 1e-6
    rollback_ring_size: int = 3

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> B11SleepSpec:
        d = data or {}
        return cls(
            enabled=bool(d.get("enabled", True)),
            path=str(d.get("path", "sleep")),
            energy_threshold=float(d.get("energy_threshold", 0.92)),
            max_rank_ratio=float(d.get("max_rank_ratio", 0.55)),
            max_anchor_leak=float(d.get("max_anchor_leak", 1e-6)),
            rollback_ring_size=int(d.get("rollback_ring_size", 3)),
        )


@dataclass(frozen=True)
class HardwareFitConstraints:
    """Canonical `hardware_fit_constraints` block (M5 Pro 48 GB / 37.44 GiB Metal WS)."""

    min_unified_memory_gib: float = 36.0
    recommended_metal_ws_gib: float = M5_PRO_RECOMMENDED_METAL_WS_GIB
    soft_working_set_watermark_pct: float = SOFT_WATERMARK_PCT
    hard_working_set_watermark_pct: float = HARD_WATERMARK_PCT
    kv_auto_quantize_q8_watermark_pct: float = KV_Q8_AUTO_WATERMARK_PCT

    @property
    def soft_cap_gib(self) -> float:
        return self.recommended_metal_ws_gib * self.soft_working_set_watermark_pct

    @property
    def hard_cap_gib(self) -> float:
        return self.recommended_metal_ws_gib * self.hard_working_set_watermark_pct

    @property
    def kv_q8_trigger_gib(self) -> float:
        return self.recommended_metal_ws_gib * self.kv_auto_quantize_q8_watermark_pct

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> HardwareFitConstraints:
        d = data or {}
        return cls(
            min_unified_memory_gib=float(d.get("min_unified_memory_gib", 36.0)),
            recommended_metal_ws_gib=float(
                d.get("recommended_metal_ws_gib", M5_PRO_RECOMMENDED_METAL_WS_GIB)
            ),
            soft_working_set_watermark_pct=float(
                d.get("soft_working_set_watermark_pct", SOFT_WATERMARK_PCT)
            ),
            hard_working_set_watermark_pct=float(
                d.get("hard_working_set_watermark_pct", HARD_WATERMARK_PCT)
            ),
            kv_auto_quantize_q8_watermark_pct=float(
                d.get("kv_auto_quantize_q8_watermark_pct", KV_Q8_AUTO_WATERMARK_PCT)
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_unified_memory_gib": self.min_unified_memory_gib,
            "recommended_metal_ws_gib": self.recommended_metal_ws_gib,
            "soft_working_set_watermark_pct": self.soft_working_set_watermark_pct,
            "hard_working_set_watermark_pct": self.hard_working_set_watermark_pct,
            "kv_auto_quantize_q8_watermark_pct": self.kv_auto_quantize_q8_watermark_pct,
        }


@dataclass(frozen=True)
class SGBundleManifest:
    """Canonical top-level `.sgbundle-v1` manifest."""

    bundle_format: str
    bundle_id: str
    license: str
    commercial_clean_verified: bool
    zero_teacher_verified: bool
    base_model: BaseModelSpec
    b8_think_prm: B8ThinkPRMSpec = field(default_factory=B8ThinkPRMSpec)
    b9_mtp_drafter: B9MTPDrafterSpec = field(default_factory=B9MTPDrafterSpec)
    b10_ssd_rag: B10SSDRAGSpec = field(default_factory=B10SSDRAGSpec)
    b4_ttt_titans: B4TTTSpec = field(default_factory=B4TTTSpec)
    b11_local_sleep: B11SleepSpec = field(default_factory=B11SleepSpec)
    hardware_fit_constraints: HardwareFitConstraints = field(
        default_factory=HardwareFitConstraints
    )
    sha256_manifest: dict[str, str] = field(default_factory=dict)

    @property
    def runtime_heads(self) -> dict[str, Any]:
        return {
            "b8_think_prm": self.b8_think_prm,
            "b9_mtp_drafter": self.b9_mtp_drafter,
            "b10_ssd_rag": self.b10_ssd_rag,
            "b4_ttt_titans": self.b4_ttt_titans,
            "b11_local_sleep": self.b11_local_sleep,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SGBundleManifest:
        if not isinstance(data, dict):
            raise ValueError("manifest.json root must be a JSON object")
        heads = data.get("runtime_heads")
        if not isinstance(heads, dict):
            heads = {}
        sha_raw = data.get("sha256_manifest", {})
        if not isinstance(sha_raw, dict):
            raise ValueError("sha256_manifest must be a JSON object mapping paths to hex digests")
        return cls(
            bundle_format=str(data.get("bundle_format", "")),
            bundle_id=str(data.get("bundle_id", "")),
            license=str(data.get("license", "")),
            commercial_clean_verified=data.get("commercial_clean_verified") is True,
            zero_teacher_verified=data.get("zero_teacher_verified") is True,
            base_model=BaseModelSpec.from_dict(data.get("base_model", {})),
            b8_think_prm=B8ThinkPRMSpec.from_dict(heads.get("b8_think_prm")),
            b9_mtp_drafter=B9MTPDrafterSpec.from_dict(heads.get("b9_mtp_drafter")),
            b10_ssd_rag=B10SSDRAGSpec.from_dict(heads.get("b10_ssd_rag")),
            b4_ttt_titans=B4TTTSpec.from_dict(heads.get("b4_ttt_titans")),
            b11_local_sleep=B11SleepSpec.from_dict(heads.get("b11_local_sleep")),
            hardware_fit_constraints=HardwareFitConstraints.from_dict(
                data.get("hardware_fit_constraints")
            ),
            sha256_manifest={str(k): str(v) for k, v in sha_raw.items()},
        )

    @classmethod
    def from_json_file(cls, path: str | Path) -> SGBundleManifest:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    def to_dict(self) -> dict[str, Any]:
        return {
            "bundle_format": self.bundle_format,
            "bundle_id": self.bundle_id,
            "license": self.license,
            "commercial_clean_verified": self.commercial_clean_verified,
            "zero_teacher_verified": self.zero_teacher_verified,
            "base_model": self.base_model.to_dict(),
            "runtime_heads": {
                "b8_think_prm": asdict(self.b8_think_prm),
                "b9_mtp_drafter": asdict(self.b9_mtp_drafter),
                "b10_ssd_rag": asdict(self.b10_ssd_rag),
                "b4_ttt_titans": asdict(self.b4_ttt_titans),
                "b11_local_sleep": asdict(self.b11_local_sleep),
            },
            "hardware_fit_constraints": self.hardware_fit_constraints.to_dict(),
            "sha256_manifest": dict(sorted(self.sha256_manifest.items())),
        }

    def to_json_file(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=False) + "\n",
            encoding="utf-8",
        )


@dataclass(frozen=True)
class HardwareFitAssessment:
    """Computed M5 Pro Metal working-set fit & watermark telemetry."""

    base_weights_gib: float
    runtime_heads_mb: float
    kv_cache_gib: float
    scratch_gib: float
    estimated_total_ram_gib: float
    recommended_metal_ws_gib: float
    kv_q8_trigger_gib: float
    soft_cap_gib: float
    hard_cap_gib: float
    headroom_gib: float
    trigger_q8_kv: bool
    exceeds_soft_watermark: bool
    exceeds_hard_cap: bool
    status: HardwareFitStatus
    head_breakdown_mb: dict[str, float] = field(default_factory=dict)


@dataclass
class SGBundleValidationReport:
    """Structured report produced by `validate_sgbundle`."""

    bundle_dir: Path
    valid: bool
    bundle_format: str
    bundle_id: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    checked_files: int = 0
    verified_sha256_files: int = 0
    base_shards: list[dict[str, Any]] = field(default_factory=list)
    max_observed_shard_bytes: int = 0
    alignment_checks: dict[str, bool] = field(default_factory=dict)
    hardware_fit: HardwareFitAssessment | None = None
    manifest: SGBundleManifest | None = None


@dataclass(frozen=True)
class LoadedThinkPRMAdapter:
    """Loaded `B8` On-Policy ThinkPRM LoRA adapter bundle ready for hot-swap slots."""

    path: Path
    weights: dict[str, mx.array]
    adapter_config: dict[str, Any]
    calibration: dict[str, Any]
    rank: int
    alpha: float
    spec: B8ThinkPRMSpec


@dataclass(frozen=True)
class LoadedSGBundle:
    """Validated, resolved handles to all components of an `.sgbundle-v1` directory."""

    bundle_dir: Path
    manifest: SGBundleManifest
    validation_report: SGBundleValidationReport
    base_dir: Path
    base_shards: tuple[Path, ...]
    tokenizer_dir: Path
    think_prm_dir: Path | None = None
    mtp_drafter_path: Path | None = None
    rag_dir: Path | None = None
    ttt_dir: Path | None = None
    sleep_dir: Path | None = None
    ple_dir: Path | None = None


# ---------------------------------------------------------------------------
# Low-Level Hashing & 16 KiB Alignment Helpers
# ---------------------------------------------------------------------------


def compute_file_sha256(path: str | Path) -> str:
    """Stream-compute lowercase SHA-256 hex digest for `path` without loading into RAM."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(_SHA256_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _safe_resolve_under(bundle_dir: Path, rel_path: str) -> Path:
    """Resolve `rel_path` strictly inside `bundle_dir`, rejecting path traversal."""
    if not rel_path or os.path.isabs(rel_path):
        raise ValueError(f"Invalid relative bundle path: {rel_path!r}")
    root = bundle_dir.resolve()
    target = (root / rel_path).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ValueError(
            f"Bundle path {rel_path!r} escapes bundle root {root}"
        ) from exc
    return target


def save_page_aligned_safetensors(
    path: str | Path,
    arrays: dict[str, mx.array],
    *,
    metadata: dict[str, str] | None = None,
    alignment_bytes: int = APPLE_SILICON_PAGE_BYTES,
) -> Path:
    """Write a safetensors file whose total size is padded to `alignment_bytes`.

    Pads the safetensors JSON header with trailing ASCII spaces (`0x20`), which is
    strictly valid per the safetensors format and readable by both `mx.load` and
    `safetensors.safe_open`, while keeping file size aligned to 16 KiB Apple Silicon
    VM pages for zero-copy Metal buffer mapping.
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if metadata:
        mx.save_safetensors(str(out), arrays, metadata=metadata)
    else:
        mx.save_safetensors(str(out), arrays)

    if alignment_bytes > 1:
        raw = out.read_bytes()
        if len(raw) < 8:
            raise RuntimeError(f"Malformed safetensors file written to {out}")
        header_len = struct.unpack("<Q", raw[:8])[0]
        header = raw[8 : 8 + header_len]
        payload = raw[8 + header_len :]
        pad = (-len(raw)) % alignment_bytes
        if pad:
            new_header = header + (b" " * pad)
            out.write_bytes(
                struct.pack("<Q", len(new_header)) + new_header + payload
            )
    return out


def save_page_aligned_npy(
    path: str | Path,
    array: np.ndarray,
    *,
    alignment_bytes: int = APPLE_SILICON_PAGE_BYTES,
) -> Path:
    """Write a `.npy` file padded to an `alignment_bytes` boundary (mmap-safe)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, array)
    if alignment_bytes > 1:
        cur_size = out.stat().st_size
        pad = (-cur_size) % alignment_bytes
        if pad:
            with open(out, "ab") as fh:
                fh.write(b"\x00" * pad)
    return out


def _dir_resident_bytes(
    root: Path,
    *,
    exclude_suffixes: tuple[str, ...] = (),
    exclude_names: tuple[str, ...] = (),
) -> int:
    """Compute resident on-disk bytes under `root` (following symlinks safely)."""
    if not root.exists():
        return 0
    if root.is_file():
        return root.stat().st_size
    total = 0
    for item in root.rglob("*"):
        if not item.is_file():
            continue
        if item.name in exclude_names:
            continue
        if exclude_suffixes and item.suffix.lower() in exclude_suffixes:
            continue
        total += item.stat().st_size
    return total


def evaluate_hardware_fit(
    manifest: SGBundleManifest,
    bundle_dir: Path,
    *,
    base_shards: list[Path],
    estimated_kv_gib: float = 1.70,
    estimated_scratch_gib: float = 0.50,
    override_base_weights_gib: float | None = None,
    available_metal_ws_gib: float | None = None,
) -> HardwareFitAssessment:
    """Assess estimated runtime RAM vs M5 Pro `37.44 GiB` Metal working-set watermarks."""
    if override_base_weights_gib is not None:
        base_weights_gib = float(override_base_weights_gib)
    else:
        base_weights_gib = sum(p.stat().st_size for p in base_shards) / _GIB

    breakdown_mb: dict[str, float] = {}
    if manifest.b8_think_prm.enabled:
        b8_dir = bundle_dir / manifest.b8_think_prm.path
        breakdown_mb["b8_think_prm"] = _dir_resident_bytes(b8_dir) / _MIB
    else:
        breakdown_mb["b8_think_prm"] = 0.0

    if manifest.b9_mtp_drafter.enabled:
        b9_path = bundle_dir / manifest.b9_mtp_drafter.path
        breakdown_mb["b9_mtp_drafter"] = (
            b9_path.stat().st_size / _MIB if b9_path.is_file() else 0.0
        )
    else:
        breakdown_mb["b9_mtp_drafter"] = 0.0

    if manifest.b10_ssd_rag.enabled:
        b10_dir = bundle_dir / manifest.b10_ssd_rag.path
        # Lazy query embedder (.onnx) is excluded from baseline resident index footprint
        breakdown_mb["b10_ssd_rag"] = (
            _dir_resident_bytes(b10_dir, exclude_suffixes=(".onnx",)) / _MIB
        )
    else:
        breakdown_mb["b10_ssd_rag"] = 0.0

    if manifest.b4_ttt_titans.enabled:
        b4_dir = bundle_dir / manifest.b4_ttt_titans.path
        breakdown_mb["b4_ttt_titans"] = _dir_resident_bytes(b4_dir) / _MIB
    else:
        breakdown_mb["b4_ttt_titans"] = 0.0

    if manifest.b11_local_sleep.enabled:
        active_delta = bundle_dir / manifest.b11_local_sleep.path / "active_delta.safetensors"
        breakdown_mb["b11_local_sleep"] = (
            active_delta.stat().st_size / _MIB if active_delta.is_file() else 0.0
        )
    else:
        breakdown_mb["b11_local_sleep"] = 0.0

    runtime_heads_mb = sum(breakdown_mb.values())
    estimated_total_ram_gib = (
        base_weights_gib
        + (runtime_heads_mb / 1024.0)
        + float(estimated_kv_gib)
        + float(estimated_scratch_gib)
    )

    hfc = manifest.hardware_fit_constraints
    ws_gib = (
        float(available_metal_ws_gib)
        if available_metal_ws_gib is not None
        else hfc.recommended_metal_ws_gib
    )
    kv_q8_trigger_gib = ws_gib * hfc.kv_auto_quantize_q8_watermark_pct
    soft_cap_gib = ws_gib * hfc.soft_working_set_watermark_pct
    hard_cap_gib = ws_gib * hfc.hard_working_set_watermark_pct
    headroom_gib = ws_gib - estimated_total_ram_gib

    exceeds_hard = estimated_total_ram_gib > hard_cap_gib
    exceeds_soft = estimated_total_ram_gib > soft_cap_gib
    trigger_q8_kv = estimated_total_ram_gib >= kv_q8_trigger_gib

    status: HardwareFitStatus
    if exceeds_hard:
        status = "HARD_CAP_EXCEEDED"
    elif exceeds_soft:
        status = "SOFT_WATERMARK_EXCEEDED"
    elif trigger_q8_kv:
        status = "Q8_KV_TRIGGERED"
    else:
        status = "OK"

    return HardwareFitAssessment(
        base_weights_gib=round(base_weights_gib, 4),
        runtime_heads_mb=round(runtime_heads_mb, 4),
        kv_cache_gib=round(float(estimated_kv_gib), 4),
        scratch_gib=round(float(estimated_scratch_gib), 4),
        estimated_total_ram_gib=round(estimated_total_ram_gib, 4),
        recommended_metal_ws_gib=round(ws_gib, 4),
        kv_q8_trigger_gib=round(kv_q8_trigger_gib, 4),
        soft_cap_gib=round(soft_cap_gib, 4),
        hard_cap_gib=round(hard_cap_gib, 4),
        headroom_gib=round(headroom_gib, 4),
        trigger_q8_kv=trigger_q8_kv,
        exceeds_soft_watermark=exceeds_soft,
        exceeds_hard_cap=exceeds_hard,
        status=status,
        head_breakdown_mb={k: round(v, 4) for k, v in breakdown_mb.items()},
    )


# ---------------------------------------------------------------------------
# Mandatory Spec Validator (`validate_sgbundle`)
# ---------------------------------------------------------------------------


def validate_sgbundle(
    bundle_dir: str | Path,
    *,
    verify_sha256: bool = True,
    check_alignment: bool = True,
    strict_shard_alignment: bool = False,
    raise_on_error: bool = True,
    estimated_kv_gib: float = 1.70,
    estimated_scratch_gib: float = 0.50,
    override_base_weights_gib: float | None = None,
    available_metal_ws_gib: float | None = None,
) -> SGBundleValidationReport:
    """Validate an `.sgbundle-v1` directory against ALL mandatory spec invariants.

    By default (`raise_on_error=True`), refuses boot with `BundleValidationError`
    whenever ANY mandatory invariant fails:
      - `bundle_format == "sgbundle-v1"`
      - `commercial_clean_verified == True`, `zero_teacher_verified == True`, and
        commercial-clean license (`Apache-2.0`, `MIT`, `OpenMDW-1.1`, BSD/ISC)
      - Primitive 2.1 Hard Precision Lock: when `b9_mtp_drafter.enabled`, strictly
        requires `verify_dtype == "float16"` and `forbid_bf16_verify == True`
        (explicitly refuses `verify_dtype == "bfloat16"`)
      - Shard Cap: every `base/*.safetensors` shard `<= 8 GiB` (`8589934592` bytes)
      - 16 KiB Apple Silicon VM page alignment on binary `mmap` tables
        (`ple/engram_table.mmap`, `rag/embeddings.npy`, any `*.mmap`)
      - SHA-256 content-addressed manifest verification across all listed files
      - M5 Pro `37.44 GiB` Metal working-set fit check (`95%` hard cap refusal,
        `90%` soft watermark warning, `80%` Q8 KV auto-trigger)
    """
    bdir = Path(bundle_dir)
    errors: list[str] = []
    warnings: list[str] = []
    base_shard_records: list[dict[str, Any]] = []
    alignment_checks: dict[str, bool] = {}
    checked_files = 0
    verified_sha256_files = 0
    max_observed_shard_bytes = 0
    manifest: SGBundleManifest | None = None
    hw_fit: HardwareFitAssessment | None = None

    if not bdir.is_dir():
        errors.append(f"Bundle directory does not exist: {bdir}")
        report = SGBundleValidationReport(
            bundle_dir=bdir,
            valid=False,
            bundle_format="",
            bundle_id="",
            errors=errors,
        )
        if raise_on_error:
            raise BundleValidationError(errors[0], errors=errors, report=report)
        return report

    manifest_path = bdir / "manifest.json"
    if not manifest_path.is_file():
        errors.append(f"Missing required manifest.json in {bdir}")
        report = SGBundleValidationReport(
            bundle_dir=bdir,
            valid=False,
            bundle_format="",
            bundle_id="",
            errors=errors,
        )
        if raise_on_error:
            raise BundleValidationError(errors[0], errors=errors, report=report)
        return report

    try:
        raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest = SGBundleManifest.from_dict(raw_manifest)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"Invalid manifest.json: {exc}")
        report = SGBundleValidationReport(
            bundle_dir=bdir,
            valid=False,
            bundle_format="",
            bundle_id="",
            errors=errors,
        )
        if raise_on_error:
            raise BundleValidationError(errors[0], errors=errors, report=report)
        return report

    # 1. Bundle format invariant
    if manifest.bundle_format != SGBUNDLE_FORMAT:
        errors.append(
            f"Unsupported bundle_format {manifest.bundle_format!r}; "
            f"expected {SGBUNDLE_FORMAT!r}"
        )
    if not manifest.bundle_id.strip():
        errors.append("manifest.bundle_id must be a non-empty string")

    # 2. Commercial-clean & zero-teacher provenance invariants
    if manifest.commercial_clean_verified is not True:
        errors.append(
            "Refusing boot: commercial_clean_verified must be True "
            "(100% commercial-clean policy)"
        )
    if manifest.zero_teacher_verified is not True:
        errors.append(
            "Refusing boot: zero_teacher_verified must be True "
            "(zero external teacher policy)"
        )
    lic_norm = manifest.license.strip().lower()
    if lic_norm not in ALLOWED_COMMERCIAL_LICENSES:
        errors.append(
            f"Refusing boot: non-commercial or unapproved license {manifest.license!r}; "
            f"allowed: {sorted(ALLOWED_COMMERCIAL_LICENSES)}"
        )

    # 3. Primitive 2.1 Hard Precision Lock (B9 MTP Drafter)
    b9 = manifest.b9_mtp_drafter
    if b9.enabled:
        vdtype = b9.verify_dtype.strip().lower()
        if vdtype == "bfloat16":
            errors.append(
                "Refusing boot (Primitive 2.1 violation): b9_mtp_drafter.verify_dtype "
                "is 'bfloat16' (BF16 verification is FORBIDDEN due to 7-bit mantissa "
                "argmax drift; must be 'float16')"
            )
        elif vdtype != "float16":
            errors.append(
                f"Refusing boot (Primitive 2.1 violation): b9_mtp_drafter.verify_dtype "
                f"must be 'float16', got {b9.verify_dtype!r}"
            )
        if b9.forbid_bf16_verify is not True:
            errors.append(
                "Refusing boot (Primitive 2.1 violation): "
                "b9_mtp_drafter.forbid_bf16_verify must be True"
            )
        try:
            drafter_path = _safe_resolve_under(bdir, b9.path)
            if not drafter_path.is_file():
                errors.append(f"Missing B9 MTP drafter artifact: {b9.path}")
            else:
                checked_files += 1
        except ValueError as exc:
            errors.append(str(exc))

    # 4. Base model spec, shard size cap (<= 8 GiB), and base layout
    bm = manifest.base_model
    if bm.max_shard_bytes <= 0 or bm.max_shard_bytes > MAX_SHARD_BYTES_CAP:
        errors.append(
            f"base_model.max_shard_bytes ({bm.max_shard_bytes}) exceeds hard "
            f"8 GiB shard cap ({MAX_SHARD_BYTES_CAP} bytes)"
        )
    if (
        bm.page_alignment_bytes < APPLE_SILICON_PAGE_BYTES
        or bm.page_alignment_bytes % APPLE_SILICON_PAGE_BYTES != 0
    ):
        errors.append(
            f"base_model.page_alignment_bytes ({bm.page_alignment_bytes}) must be a "
            f"positive multiple of Apple Silicon 16 KiB page size "
            f"({APPLE_SILICON_PAGE_BYTES})"
        )

    effective_shard_cap = min(max(bm.max_shard_bytes, 1), MAX_SHARD_BYTES_CAP)
    align_unit = (
        bm.page_alignment_bytes
        if bm.page_alignment_bytes > 0
        and bm.page_alignment_bytes % APPLE_SILICON_PAGE_BYTES == 0
        else APPLE_SILICON_PAGE_BYTES
    )

    base_dir = bdir / "base"
    base_shards: list[Path] = []
    if not base_dir.is_dir():
        errors.append("Missing required base/ directory")
    else:
        if not (base_dir / "config.json").is_file():
            errors.append("Missing required base/config.json")
        else:
            checked_files += 1
        base_shards = sorted(base_dir.glob("*.safetensors"))
        if not base_shards:
            errors.append("No .safetensors weight shards found under base/")
        for shard in base_shards:
            checked_files += 1
            size = shard.stat().st_size
            max_observed_shard_bytes = max(max_observed_shard_bytes, size)
            rel_shard = shard.relative_to(bdir).as_posix()
            aligned = size > 0 and (size % align_unit == 0)
            base_shard_records.append(
                {
                    "path": rel_shard,
                    "bytes": size,
                    "aligned_16k": aligned,
                }
            )
            if size > MAX_SHARD_BYTES_CAP:
                errors.append(
                    f"Shard {rel_shard} size ({size} bytes = {size / _GIB:.3f} GiB) "
                    f"exceeds 8 GiB cap ({MAX_SHARD_BYTES_CAP} bytes)"
                )
            elif size > effective_shard_cap:
                errors.append(
                    f"Shard {rel_shard} size ({size} bytes) exceeds manifest "
                    f"max_shard_bytes ({effective_shard_cap} bytes)"
                )
            if check_alignment:
                alignment_checks[rel_shard] = aligned
                if not aligned:
                    msg = (
                        f"Weight shard {rel_shard} ({size} bytes) is not aligned to "
                        f"{align_unit}-byte Apple Silicon VM page boundary"
                    )
                    if strict_shard_alignment:
                        errors.append(msg)
                    else:
                        warnings.append(msg)

    # 5. Enabled runtime head presence & parameter invariants
    b8 = manifest.b8_think_prm
    if b8.enabled:
        if b8.max_hotswap_ms > 7.0:
            errors.append(
                f"b8_think_prm.max_hotswap_ms ({b8.max_hotswap_ms}) violates "
                f"<= 7.0 ms SLA"
            )
        try:
            prm_dir = _safe_resolve_under(bdir, b8.path)
            if not prm_dir.is_dir():
                errors.append(f"Missing B8 ThinkPRM adapter directory: {b8.path}")
            else:
                for req in (
                    "adapter_config.json",
                    "adapter_model.safetensors",
                    "calibration.json",
                ):
                    if not (prm_dir / req).is_file():
                        errors.append(f"Missing B8 ThinkPRM file: {b8.path}/{req}")
                    else:
                        checked_files += 1
        except ValueError as exc:
            errors.append(str(exc))

    b10 = manifest.b10_ssd_rag
    if b10.enabled:
        try:
            rag_dir = _safe_resolve_under(bdir, b10.path)
            if not rag_dir.is_dir():
                errors.append(f"Missing B10 SSD RAG directory: {b10.path}")
            else:
                checked_files += 1
        except ValueError as exc:
            errors.append(str(exc))

    b4 = manifest.b4_ttt_titans
    if b4.enabled:
        if b4.fast_weight_dtype.strip().lower() != "float32":
            errors.append(
                f"b4_ttt_titans.fast_weight_dtype must be 'float32' "
                f"(prevents FP16 underflow), got {b4.fast_weight_dtype!r}"
            )
        try:
            ttt_dir = _safe_resolve_under(bdir, b4.path)
            if not ttt_dir.is_dir():
                errors.append(f"Missing B4 TTT-Titans directory: {b4.path}")
            else:
                checked_files += 1
        except ValueError as exc:
            errors.append(str(exc))

    b11 = manifest.b11_local_sleep
    if b11.enabled:
        if b11.max_anchor_leak > 1e-6:
            errors.append(
                f"b11_local_sleep.max_anchor_leak ({b11.max_anchor_leak}) exceeds "
                f"mandatory <= 1e-6 orthogonality bound"
            )
        try:
            sleep_dir = _safe_resolve_under(bdir, b11.path)
            if not sleep_dir.is_dir():
                errors.append(f"Missing B11 Sleep directory: {b11.path}")
            else:
                checked_files += 1
        except ValueError as exc:
            errors.append(str(exc))

    # 6. 16 KiB Apple Silicon VM page alignment on binary mmap tables
    if check_alignment:
        mmap_candidates: list[Path] = []
        ple_mmap = bdir / "ple" / "engram_table.mmap"
        if ple_mmap.is_file():
            mmap_candidates.append(ple_mmap)
        rag_emb = bdir / b10.path / "embeddings.npy"
        if rag_emb.is_file():
            mmap_candidates.append(rag_emb)
        for extra_mmap in sorted(bdir.rglob("*.mmap")):
            if extra_mmap.is_file() and extra_mmap not in mmap_candidates:
                mmap_candidates.append(extra_mmap)

        for tbl in mmap_candidates:
            rel_tbl = tbl.relative_to(bdir).as_posix()
            size = tbl.stat().st_size
            aligned = size > 0 and (size % align_unit == 0)
            alignment_checks[rel_tbl] = aligned
            if not aligned:
                errors.append(
                    f"Binary mmap table {rel_tbl} ({size} bytes) is NOT aligned to "
                    f"{align_unit}-byte Apple Silicon VM page boundary"
                )

    # 7. SHA-256 content-addressed manifest verification
    if verify_sha256:
        if not manifest.sha256_manifest:
            errors.append(
                "sha256_manifest is empty; content-addressed integrity verification "
                "requires SHA-256 digests for bundle artifacts"
            )
        else:
            for rel_path, expected_hex in sorted(manifest.sha256_manifest.items()):
                try:
                    target = _safe_resolve_under(bdir, rel_path)
                except ValueError as exc:
                    errors.append(str(exc))
                    continue
                if not target.is_file():
                    errors.append(
                        f"sha256_manifest entry missing on disk: {rel_path}"
                    )
                    continue
                actual_hex = compute_file_sha256(target)
                checked_files += 1
                if actual_hex.lower() != expected_hex.strip().lower():
                    errors.append(
                        f"SHA-256 mismatch for {rel_path}: "
                        f"expected {expected_hex}, got {actual_hex}"
                    )
                else:
                    verified_sha256_files += 1

    # 8. Hardware Fit Governor Check (M5 Pro 37.44 GiB Metal working set)
    hw_fit = evaluate_hardware_fit(
        manifest,
        bdir,
        base_shards=base_shards,
        estimated_kv_gib=estimated_kv_gib,
        estimated_scratch_gib=estimated_scratch_gib,
        override_base_weights_gib=override_base_weights_gib,
        available_metal_ws_gib=available_metal_ws_gib,
    )
    if hw_fit.exceeds_hard_cap:
        errors.append(
            f"Refusing boot (Hardware Fit Hard Cap): estimated total RAM "
            f"{hw_fit.estimated_total_ram_gib:.2f} GiB exceeds 95% Metal working-set "
            f"hard cap ({hw_fit.hard_cap_gib:.2f} GiB of "
            f"{hw_fit.recommended_metal_ws_gib:.2f} GiB)"
        )
    elif hw_fit.exceeds_soft_watermark:
        warnings.append(
            f"Estimated total RAM {hw_fit.estimated_total_ram_gib:.2f} GiB exceeds "
            f"90% soft watermark ({hw_fit.soft_cap_gib:.2f} GiB); Q8 KV quantization "
            f"and tight eviction policy required"
        )
    elif hw_fit.trigger_q8_kv:
        warnings.append(
            f"Estimated total RAM {hw_fit.estimated_total_ram_gib:.2f} GiB reached "
            f"80% Q8 KV auto-trigger ({hw_fit.kv_q8_trigger_gib:.2f} GiB)"
        )

    valid = len(errors) == 0
    report = SGBundleValidationReport(
        bundle_dir=bdir,
        valid=valid,
        bundle_format=manifest.bundle_format,
        bundle_id=manifest.bundle_id,
        errors=errors,
        warnings=warnings,
        checked_files=checked_files,
        verified_sha256_files=verified_sha256_files,
        base_shards=base_shard_records,
        max_observed_shard_bytes=max_observed_shard_bytes,
        alignment_checks=alignment_checks,
        hardware_fit=hw_fit,
        manifest=manifest,
    )
    if not valid and raise_on_error:
        summary = f"sgbundle-v1 validation failed ({len(errors)} error(s)): " + "; ".join(
            errors
        )
        raise BundleValidationError(summary, errors=errors, report=report)
    return report


# ---------------------------------------------------------------------------
# Clean Runtime Loader (`SGBundleLoader`)
# ---------------------------------------------------------------------------


class SGBundleLoader:
    """Validated loader for `.sgbundle-v1` unified model artifacts."""

    def __init__(
        self,
        bundle_dir: str | Path,
        *,
        verify_sha256: bool = True,
        check_alignment: bool = True,
        strict_shard_alignment: bool = False,
        estimated_kv_gib: float = 1.70,
        estimated_scratch_gib: float = 0.50,
        override_base_weights_gib: float | None = None,
        available_metal_ws_gib: float | None = None,
    ) -> None:
        self._bundle_dir = Path(bundle_dir).resolve()
        self._estimated_kv_gib = float(estimated_kv_gib)
        self._estimated_scratch_gib = float(estimated_scratch_gib)
        self._override_base_weights_gib = override_base_weights_gib
        self._available_metal_ws_gib = available_metal_ws_gib

        report = validate_sgbundle(
            self._bundle_dir,
            verify_sha256=verify_sha256,
            check_alignment=check_alignment,
            strict_shard_alignment=strict_shard_alignment,
            raise_on_error=True,
            estimated_kv_gib=estimated_kv_gib,
            estimated_scratch_gib=estimated_scratch_gib,
            override_base_weights_gib=override_base_weights_gib,
            available_metal_ws_gib=available_metal_ws_gib,
        )
        assert report.manifest is not None
        self._report = report
        self._manifest = report.manifest

        base_dir = self._bundle_dir / "base"
        base_shards = tuple(sorted(base_dir.glob("*.safetensors")))
        ple_dir = self._bundle_dir / "ple"

        self._loaded = LoadedSGBundle(
            bundle_dir=self._bundle_dir,
            manifest=self._manifest,
            validation_report=self._report,
            base_dir=base_dir,
            base_shards=base_shards,
            tokenizer_dir=self._bundle_dir / "tokenizer",
            think_prm_dir=(
                _safe_resolve_under(self._bundle_dir, self._manifest.b8_think_prm.path)
                if self._manifest.b8_think_prm.enabled
                else None
            ),
            mtp_drafter_path=(
                _safe_resolve_under(
                    self._bundle_dir, self._manifest.b9_mtp_drafter.path
                )
                if self._manifest.b9_mtp_drafter.enabled
                else None
            ),
            rag_dir=(
                _safe_resolve_under(self._bundle_dir, self._manifest.b10_ssd_rag.path)
                if self._manifest.b10_ssd_rag.enabled
                else None
            ),
            ttt_dir=(
                _safe_resolve_under(
                    self._bundle_dir, self._manifest.b4_ttt_titans.path
                )
                if self._manifest.b4_ttt_titans.enabled
                else None
            ),
            sleep_dir=(
                _safe_resolve_under(
                    self._bundle_dir, self._manifest.b11_local_sleep.path
                )
                if self._manifest.b11_local_sleep.enabled
                else None
            ),
            ple_dir=ple_dir if ple_dir.is_dir() else None,
        )

    @property
    def manifest(self) -> SGBundleManifest:
        return self._manifest

    @property
    def validation_report(self) -> SGBundleValidationReport:
        return self._report

    @property
    def loaded_bundle(self) -> LoadedSGBundle:
        return self._loaded

    def resolve_base_path(self) -> Path:
        """Return the resolved path to the folded base model directory (`base/`)."""
        return self._loaded.base_dir

    def resolve_base_shards(self) -> tuple[Path, ...]:
        """Return sorted resolved paths to all `base/*.safetensors` shards."""
        return self._loaded.base_shards

    def load_think_prm_adapter(self) -> LoadedThinkPRMAdapter:
        """Load the `B8` On-Policy ThinkPRM LoRA weights, config, and calibration."""
        spec = self._manifest.b8_think_prm
        if not spec.enabled or self._loaded.think_prm_dir is None:
            raise RuntimeError("b8_think_prm adapter is disabled in this bundle")

        prm_dir = self._loaded.think_prm_dir
        adapter_cfg = json.loads(
            (prm_dir / "adapter_config.json").read_text(encoding="utf-8")
        )
        calibration = json.loads(
            (prm_dir / "calibration.json").read_text(encoding="utf-8")
        )
        raw_weights = mx.load(str(prm_dir / "adapter_model.safetensors"))
        if not isinstance(raw_weights, dict):
            raise RuntimeError("Expected safetensors weight dictionary for ThinkPRM")
        weights: dict[str, mx.array] = {
            str(k): (v.astype(mx.float16) if v.dtype == mx.bfloat16 else v)
            for k, v in raw_weights.items()
        }
        rank = int(adapter_cfg.get("r", adapter_cfg.get("lora_r", 16)))
        alpha = float(adapter_cfg.get("lora_alpha", adapter_cfg.get("alpha", 32.0)))
        return LoadedThinkPRMAdapter(
            path=prm_dir,
            weights=weights,
            adapter_config=adapter_cfg,
            calibration=calibration,
            rank=rank,
            alpha=alpha,
            spec=spec,
        )

    def load_mtp_drafter_weights(self) -> dict[str, mx.array]:
        """Load the `B9` FP16 MTP drafter tensors, enforcing Primitive 2.1 precision lock."""
        spec = self._manifest.b9_mtp_drafter
        if not spec.enabled or self._loaded.mtp_drafter_path is None:
            raise RuntimeError("b9_mtp_drafter is disabled in this bundle")
        if spec.verify_dtype.strip().lower() != "float16" or not spec.forbid_bf16_verify:
            raise BundleValidationError(
                "Refusing to load B9 MTP drafter: Primitive 2.1 requires float16 verify"
            )
        raw_weights = mx.load(str(self._loaded.mtp_drafter_path))
        if not isinstance(raw_weights, dict):
            raise RuntimeError("Expected safetensors weight dictionary for MTP drafter")
        for name, arr in raw_weights.items():
            if arr.dtype == mx.bfloat16:
                raise BundleValidationError(
                    f"Refusing to load B9 MTP drafter tensor {name!r}: "
                    f"bfloat16 is forbidden under Primitive 2.1 (expected float16)"
                )
        return {str(k): v for k, v in raw_weights.items()}

    def load_sleep_delta(self) -> dict[str, mx.array] | None:
        """Load the active `B11` overnight sleep consolidation delta if present."""
        spec = self._manifest.b11_local_sleep
        if not spec.enabled or self._loaded.sleep_dir is None:
            return None
        active_path = self._loaded.sleep_dir / "active_delta.safetensors"
        if not active_path.is_file():
            return None
        resolved = active_path.resolve()
        # Ensure symlink target remains inside bundle root
        resolved.relative_to(self._bundle_dir)
        raw_weights = mx.load(str(resolved))
        if not isinstance(raw_weights, dict):
            raise RuntimeError("Expected safetensors weight dictionary for sleep delta")
        return {str(k): v for k, v in raw_weights.items()}

    def memory_budget_summary(
        self,
        *,
        kv_cache_gib: float | None = None,
        scratch_gib: float | None = None,
        override_base_weights_gib: float | None = None,
        available_metal_ws_gib: float | None = None,
    ) -> dict[str, Any]:
        """Return a structured memory & Metal working-set budget report."""
        hw = evaluate_hardware_fit(
            self._manifest,
            self._bundle_dir,
            base_shards=list(self._loaded.base_shards),
            estimated_kv_gib=(
                self._estimated_kv_gib if kv_cache_gib is None else float(kv_cache_gib)
            ),
            estimated_scratch_gib=(
                self._estimated_scratch_gib
                if scratch_gib is None
                else float(scratch_gib)
            ),
            override_base_weights_gib=(
                self._override_base_weights_gib
                if override_base_weights_gib is None
                else float(override_base_weights_gib)
            ),
            available_metal_ws_gib=(
                self._available_metal_ws_gib
                if available_metal_ws_gib is None
                else float(available_metal_ws_gib)
            ),
        )
        ple_disk_mb = (
            _dir_resident_bytes(self._loaded.ple_dir) / _MIB
            if self._loaded.ple_dir is not None
            else 0.0
        )
        return {
            "bundle_id": self._manifest.bundle_id,
            "base_weights_gib": hw.base_weights_gib,
            "base_weights_mb": round(hw.base_weights_gib * 1024.0, 4),
            "runtime_heads_mb": hw.runtime_heads_mb,
            "runtime_heads_within_flagship_cap": (
                hw.runtime_heads_mb <= FLAGSHIP_RUNTIME_HEADS_CAP_MB
            ),
            "head_breakdown_mb": hw.head_breakdown_mb,
            "ple_disk_mb": round(ple_disk_mb, 4),
            "kv_cache_gib": hw.kv_cache_gib,
            "scratch_gib": hw.scratch_gib,
            "estimated_total_ram_gib": hw.estimated_total_ram_gib,
            "recommended_metal_ws_gib": hw.recommended_metal_ws_gib,
            "kv_q8_trigger_gib": hw.kv_q8_trigger_gib,
            "soft_cap_gib": hw.soft_cap_gib,
            "hard_cap_gib": hw.hard_cap_gib,
            "headroom_gib": hw.headroom_gib,
            "trigger_q8_kv": hw.trigger_q8_kv,
            "exceeds_soft_watermark": hw.exceeds_soft_watermark,
            "exceeds_hard_cap": hw.exceeds_hard_cap,
            "status": hw.status,
        }


# ---------------------------------------------------------------------------
# Synthetic `.sgbundle-v1` Builder for CI & Local Smoke Tests (< 5 MB RAM)
# ---------------------------------------------------------------------------


def create_synthetic_sgbundle(
    out_dir: str | Path,
    *,
    bundle_id: str = "synthetic-flagship-v1",
    license: str = "apache-2.0",
    commercial_clean_verified: bool = True,
    zero_teacher_verified: bool = True,
    verify_dtype: str = "float16",
    forbid_bf16_verify: bool = True,
    hidden_size: int = 64,
    intermediate_size: int = 128,
    num_layers: int = 2,
    vocab_size: int = 256,
    lora_rank: int = 8,
    lora_alpha: float = 16.0,
    include_ple: bool = True,
    include_sleep_delta: bool = True,
    page_align: bool = True,
    max_shard_bytes: int = MAX_SHARD_BYTES_CAP,
    seed: int = 20261222,
) -> Path:
    """Create a complete, valid, content-addressed synthetic `.sgbundle-v1` on disk.

    Uses tiny synthetic tensors (`< 1 MB` total) safe to run while large models occupy
    unified memory, with real safetensors shards, 16 KiB-aligned binary mmap tables,
    ThinkPRM LoRA weights, FP16 MTP drafter weights, RAG embeddings, TTT meta weights,
    sleep consolidation checkpoints, and computed `sha256_manifest`.
    """
    bdir = Path(out_dir)
    bdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    align_bytes = APPLE_SILICON_PAGE_BYTES if page_align else 1

    # 1. tokenizer/
    tok_dir = bdir / "tokenizer"
    tok_dir.mkdir(parents=True, exist_ok=True)
    (tok_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "vocab_size": vocab_size,
                "eos_token": "<|endoftext|>",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (tok_dir / "tokenizer.json").write_text(
        json.dumps({"version": "1.0", "model": {"type": "BPE", "vocab": {}}}, indent=2)
        + "\n",
        encoding="utf-8",
    )

    # 2. base/
    base_dir = bdir / "base"
    base_dir.mkdir(parents=True, exist_ok=True)
    (base_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "synthetic_breakout",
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

    base_tensors: dict[str, mx.array] = {
        "model.embed_tokens.weight": mx.array(
            rng.standard_normal((vocab_size, hidden_size)).astype(np.float16) * 0.02
        ),
        "lm_head.weight": mx.array(
            rng.standard_normal((vocab_size, hidden_size)).astype(np.float16) * 0.02
        ),
    }
    for layer_idx in range(num_layers):
        prefix = f"model.layers.{layer_idx}"
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            base_tensors[f"{prefix}.self_attn.{proj}.weight"] = mx.array(
                rng.standard_normal((hidden_size, hidden_size)).astype(np.float16)
                * 0.02
            )
        for proj, (r_out, r_in) in (
            ("gate_proj", (intermediate_size, hidden_size)),
            ("up_proj", (intermediate_size, hidden_size)),
            ("down_proj", (hidden_size, intermediate_size)),
        ):
            base_tensors[f"{prefix}.mlp.{proj}.weight"] = mx.array(
                rng.standard_normal((r_out, r_in)).astype(np.float16) * 0.02
            )
    save_page_aligned_safetensors(
        base_dir / "model-00001-of-00001.safetensors",
        base_tensors,
        alignment_bytes=align_bytes,
    )

    # 3. adapters/think_prm/
    prm_dir = bdir / "adapters" / "think_prm"
    prm_dir.mkdir(parents=True, exist_ok=True)
    target_modules = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]
    (prm_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "r": lora_rank,
                "lora_alpha": lora_alpha,
                "target_modules": target_modules,
                "bias": "none",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (prm_dir / "calibration.json").write_text(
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
    prm_tensors: dict[str, mx.array] = {}
    for layer_idx in range(num_layers):
        prefix = f"model.layers.{layer_idx}"
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            prm_tensors[f"{prefix}.self_attn.{proj}.lora_A.weight"] = mx.array(
                rng.standard_normal((lora_rank, hidden_size)).astype(np.float16) * 0.05
            )
            prm_tensors[f"{prefix}.self_attn.{proj}.lora_B.weight"] = mx.array(
                rng.standard_normal((hidden_size, lora_rank)).astype(np.float16) * 0.05
            )
        for proj, (d_out, d_in) in (
            ("gate_proj", (intermediate_size, hidden_size)),
            ("up_proj", (intermediate_size, hidden_size)),
            ("down_proj", (hidden_size, intermediate_size)),
        ):
            prm_tensors[f"{prefix}.mlp.{proj}.lora_A.weight"] = mx.array(
                rng.standard_normal((lora_rank, d_in)).astype(np.float16) * 0.05
            )
            prm_tensors[f"{prefix}.mlp.{proj}.lora_B.weight"] = mx.array(
                rng.standard_normal((d_out, lora_rank)).astype(np.float16) * 0.05
            )
    save_page_aligned_safetensors(
        prm_dir / "adapter_model.safetensors",
        prm_tensors,
        alignment_bytes=align_bytes,
    )

    # 4. drafter/mtp_fp16.safetensors (strict FP16 tensors)
    drafter_dir = bdir / "drafter"
    drafter_dir.mkdir(parents=True, exist_ok=True)
    shortlist_size = min(128, vocab_size)
    mtp_tensors = {
        "shortlist_ids": mx.arange(shortlist_size, dtype=mx.int32),
        "fusion_proj.weight": mx.array(
            rng.standard_normal((hidden_size, hidden_size * 2)).astype(np.float16)
            * 0.02
        ),
        "out_proj.weight": mx.array(
            rng.standard_normal((hidden_size, hidden_size)).astype(np.float16) * 0.02
        ),
    }
    save_page_aligned_safetensors(
        drafter_dir / "mtp_fp16.safetensors",
        mtp_tensors,
        metadata={"verify_dtype": verify_dtype},
        alignment_bytes=align_bytes,
    )

    # 5. rag/
    rag_dir = bdir / "rag"
    rag_dir.mkdir(parents=True, exist_ok=True)
    docs_path = rag_dir / "docs.jsonl"
    docs_path.write_text(
        json.dumps(
            {
                "doc_id": "synthetic-001",
                "title": "Synthetic Reference",
                "text": "Apple M5 Pro has 37.44 GiB recommended Metal working set.",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    emb = rng.standard_normal((16, 384)).astype(np.float16)
    norms = np.linalg.norm(emb.astype(np.float32), axis=1, keepdims=True) + 1e-8
    emb = (emb.astype(np.float32) / norms).astype(np.float16)
    save_page_aligned_npy(
        rag_dir / "embeddings.npy", emb, alignment_bytes=align_bytes
    )
    (rag_dir / "bm25_index.bin").write_bytes(b"SG_BM25_V1\x00\x00\x00\x01")
    (rag_dir / "manifest.json").write_text(
        json.dumps(
            {
                "doc_count": 1,
                "docs_sha256": compute_file_sha256(docs_path),
                "decontaminated_12gram": True,
                "min_dense_sim": 0.68,
                "min_bm25": 8.0,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # 6. ttt/
    ttt_dir = bdir / "ttt"
    ttt_dir.mkdir(parents=True, exist_ok=True)
    (ttt_dir / "ttt_config.json").write_text(
        json.dumps(
            {
                "layer_indices": [max(0, num_layers - 1)],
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
    ttt_tensors = {
        "w_in": mx.array(
            rng.standard_normal((16, hidden_size)).astype(np.float32) * 0.02
        ),
        "w_out": mx.array(
            rng.standard_normal((hidden_size, 16)).astype(np.float32) * 0.02
        ),
        "w_init": mx.array(rng.standard_normal((32, 16)).astype(np.float32) * 0.02),
    }
    save_page_aligned_safetensors(
        ttt_dir / "ttt_meta_weights.safetensors",
        ttt_tensors,
        alignment_bytes=align_bytes,
    )

    # 7. sleep/
    sleep_dir = bdir / "sleep"
    ckpt_dir = sleep_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    save_page_aligned_safetensors(
        sleep_dir / "anchor_bases_U.safetensors",
        {
            "layers.0.__attn_in": mx.array(
                np.eye(hidden_size, 8, dtype=np.float32)
            )
        },
        alignment_bytes=align_bytes,
    )
    if include_sleep_delta:
        ckpt_file = ckpt_dir / "sleep_0001.safetensors"
        sleep_tensors = {
            "model.layers.0.self_attn.q_proj.lora_A.weight": mx.array(
                rng.standard_normal((lora_rank, hidden_size)).astype(np.float16) * 0.01
            ),
            "model.layers.0.self_attn.q_proj.lora_B.weight": mx.array(
                rng.standard_normal((hidden_size, lora_rank)).astype(np.float16) * 0.01
            ),
        }
        save_page_aligned_safetensors(
            ckpt_file,
            sleep_tensors,
            metadata={"max_anchor_leak": "1e-8"},
            alignment_bytes=align_bytes,
        )
        active_link = sleep_dir / "active_delta.safetensors"
        if active_link.exists() or active_link.is_symlink():
            active_link.unlink()
        active_link.symlink_to(Path("checkpoints") / "sleep_0001.safetensors")

    # 8. Optional ple/ (16 KiB-aligned binary mmap table)
    if include_ple:
        ple_dir = bdir / "ple"
        ple_dir.mkdir(parents=True, exist_ok=True)
        table_bytes = APPLE_SILICON_PAGE_BYTES * 2 if page_align else 12345
        engram_path = ple_dir / "engram_table.mmap"
        engram_path.write_bytes(
            rng.integers(0, 256, size=table_bytes, dtype=np.uint8).tobytes()
        )
        (ple_dir / "engram_meta.json").write_text(
            json.dumps(
                {
                    "ngram_orders": [2, 3],
                    "buckets_per_head": 1009,
                    "layer_indices": [0],
                    "checksum": compute_file_sha256(engram_path),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    # 9. Compute content-addressed sha256_manifest over all regular bundle files
    sha_manifest: dict[str, str] = {}
    for file_path in sorted(bdir.rglob("*")):
        if not file_path.is_file() or file_path.is_symlink():
            continue
        rel = file_path.relative_to(bdir).as_posix()
        if rel == "manifest.json":
            continue
        sha_manifest[rel] = compute_file_sha256(file_path)

    manifest = SGBundleManifest(
        bundle_format=SGBUNDLE_FORMAT,
        bundle_id=bundle_id,
        license=license,
        commercial_clean_verified=commercial_clean_verified,
        zero_teacher_verified=zero_teacher_verified,
        base_model=BaseModelSpec(
            source_id=f"synthetic/{bundle_id}",
            source_revision="0000000000000000000000000000000000000000",
            quantization=QuantizationSpec(
                method="affine_q4",
                bits=4,
                group_size=64,
                effective_bits_per_param=4.5,
            ),
            max_shard_bytes=max_shard_bytes,
            page_alignment_bytes=APPLE_SILICON_PAGE_BYTES,
        ),
        b8_think_prm=B8ThinkPRMSpec(
            enabled=True,
            path="adapters/think_prm",
            pass_token_id=11,
            fail_token_id=12,
        ),
        b9_mtp_drafter=B9MTPDrafterSpec(
            enabled=True,
            path="drafter/mtp_fp16.safetensors",
            verify_dtype=verify_dtype,
            forbid_bf16_verify=forbid_bf16_verify,
            draft_k=4,
            vocab_shortlist_size=shortlist_size,
        ),
        b10_ssd_rag=B10SSDRAGSpec(enabled=True, path="rag"),
        b4_ttt_titans=B4TTTSpec(enabled=True, path="ttt"),
        b11_local_sleep=B11SleepSpec(enabled=True, path="sleep"),
        hardware_fit_constraints=HardwareFitConstraints(),
        sha256_manifest=sha_manifest,
    )
    manifest.to_json_file(bdir / "manifest.json")
    return bdir
