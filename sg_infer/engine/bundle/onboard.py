"""Turnkey One-Command Custom-Model Onboarding Pipeline (`sg-infer onboard`).

Prepares ANY custom model checkpoint (`Gemma-4 MoE`, `Qwen3.8-27B`, `Qwen4-35B-A3B`,
`Qwen3 Dense`, `Qwen3.5 Hybrid`, `Muse Glimmer`, `Cortex-Net`, `.gguf` Ternary, or
`.sgbundle-v1`) for Day-1 Apple Silicon deployment:

1. `detect_model_architecture(model_path)`:
   Detects `gemma4_moe`, `qwen4_moe`, `qwen35_hybrid`, `qwen3_dense`, `muse_glimmer`,
   `cortex_net`, `gguf_ternary`, and `sgbundle_v1`.
2. `plan_onboarding(model_path, *, ram_gb=64, context_length=32768, ...)`:
   - Selects the optimal 48 GB / 64 GB deployment profile from `MAC64GB_DEPLOYMENT_PROFILES`,
   - Strictly validates the compression stack via `validate_compression_stack(..., strict=True)`
     (hard-blocking catastrophic conflict pairs such as uniform Q4 KV > 2K, stock TurboQuant,
     unrotated MXFP4 / Q4 gs=128, static pruning + sub-4-bit, or ASVD + <=4-bit!),
   - Estimates exact weight GiB, KV GiB at 8K / 32K / 64K context lengths, usable Metal wired
     budget fit, recommended execution engine (`libsg_metal` vs `cortex_net_metal` vs `mlx`),
     and recommended speculative drafter stack (`l2_micro_drafter` + `cerebellar`).
3. `run_onboarding(model_path, output_dir, *, workspace_dir=None, certify=True, dry_run=False, ...)`:
   Emits `onboard_report.json`, optionally builds & persists a `< 1 MB` Cerebellar workspace
   motor-chunk index, packages a validated `.sgbundle-v1` manifest when requested, and runs
   the 10-gate `ENGINE_HARNESS_SPEC.md` Section 6 SLA certifier (`certify_bundle_sla`).
"""

from __future__ import annotations

import json
import re
import time
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from sg_infer.bench.sla_certifier import (
    CertMode,
    SLACertificationReport,
    run_sla_certification,
)
from sg_infer.engine.bio.predictive_surprise import CerebellarChunkDrafter
from sg_infer.engine.bundle.packager import PackBundleConfig, PackBundleResult, pack_sgbundle
from sg_infer.engine.quant.pipeline import (
    MAC64GB_DEPLOYMENT_PROFILES,
    CompressionConflictError,
    Mac64GBDeploymentProfile,
    StackValidationResult,
    validate_compression_stack,
)

SUPPORTED_ARCHITECTURES: tuple[str, ...] = (
    "gemma4_moe",
    "qwen4_moe",
    "qwen35_hybrid",
    "qwen3_dense",
    "muse_glimmer",
    "cortex_net",
    "gguf_ternary",
    "sgbundle_v1",
)

_GIB: float = float(1024**3)
_AUTO_PACKAGE_MAX_BYTES: int = 256 * 1024 * 1024  # Auto-package lightweight models <= 256 MiB
_LOYAL_ALIASES: frozenset[str] = frozenset({"loyal-6gb", "loyalai/loyal-6gb", "loyalai--loyal-6gb"})
_FALLBACK_TOK_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]|\s+")
_WORKSPACE_SKIP_DIRS: frozenset[str] = frozenset(
    {".git", "__pycache__", "node_modules", ".venv", "venv", "build", "dist", ".pytest_cache"}
)
_WORKSPACE_EXTS: frozenset[str] = frozenset(
    {".py", ".ts", ".tsx", ".js", ".rs", ".go", ".c", ".cpp", ".h", ".metal", ".md", ".json", ".toml", ".yaml", ".yml"}
)

# Effective bits-per-weight lookup for verified compression-v1 & GGUF presets
_PRESET_EFFECTIVE_BPW: dict[str, float] = {
    "tq1_0": 1.69,
    "ternary": 1.69,
    "tq2_0": 2.06,
    "q2": 2.50,
    "q2_gs64": 2.50,
    "awq_q3": 3.50,
    "q3": 3.50,
    "q3_gs64": 3.50,
    "freq_4_3_1_ternary": 3.98,
    "freq_4_3_2": 4.19,
    "mxfp4": 4.25,
    "mxfp4_gs32": 4.25,
    "q4_gs128": 4.25,
    "nvfp4": 4.50,
    "nvfp4_gs16": 4.50,
    "q4_hadamard_gs64": 4.50,
    "q4_gs64": 4.50,
    "q4": 4.50,
    "affine_q4": 4.50,
    "kquant_4.7b": 4.71,
    "sgoq_hadamard_4.7b": 4.71,
    "freq_6_4_2": 4.94,
    "q5_gs64": 5.50,
    "q6_gs64": 6.50,
    "q8": 8.50,
    "q8_gs64": 8.50,
    "fp16": 16.0,
    "bf16": 16.0,
}

# Effective bytes per KV channel (K or V scalar) for each KV-cache mode
_KV_BYTES_PER_ELEM: dict[str, float] = {
    "fp16": 2.0,
    "rollback": 2.0,
    "q8": 8.5 / 8.0,  # 1.0625 B (1.88x)
    "q4": 4.5 / 8.0,  # 0.5625 B (3.56x)
    "kivi_q4": 4.5 / 8.0,  # 0.5625 B (3.56x lossless)
    "kivi_q2": 2.5 / 8.0,  # 0.3125 B (6.40x)
    "turboquant": 3.125 / 8.0,  # 0.390625 B (5.12x)
    "turboquant_fixed": 3.125 / 8.0,  # 0.390625 B (5.12x)
    "hippocampal_25": 2.0 * 0.25,  # 0.50 B (4.00x)
    "hippocampal_15": 2.0 * 0.15,  # 0.30 B (6.67x)
    "o1_ring_anchor": 0.0,  # Cortex-Net uses O(1) recurrent + ring-anchor SRAM state
}


# ---------------------------------------------------------------------------
# SLA Certifier Wrapper
# ---------------------------------------------------------------------------


def certify_bundle_sla(
    bundle_dir: Path | str,
    *,
    mode: CertMode = "fast",
    output_dir: Path | str | None = None,
) -> SLACertificationReport:
    """Run all 10 `ENGINE_HARNESS_SPEC.md` Section 6 quantitative SLA gates on an `.sgbundle-v1`."""
    return run_sla_certification(bundle_dir, mode=mode, output_dir=output_dir)


# ---------------------------------------------------------------------------
# Structured Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelInspection:
    """Parsed metadata and dimensional profile of a local model checkpoint."""

    model_path: str
    architecture: str
    inner_architecture: str
    model_type: str
    num_layers: int
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    num_experts: int = 0
    num_experts_per_tok: int = 0
    moe_intermediate_size: int = 0
    sliding_window: int | None = None
    full_attn_layers: int = 0
    sliding_attn_layers: int = 0
    linear_attn_layers: int = 0
    tie_word_embeddings: bool = True
    estimated_params_b: float = 0.0
    disk_weight_bytes: int = 0
    has_safetensors: bool = False
    is_cortex_net: bool = False
    cortex_k_eval: int = 4
    cortex_ptr_window: int = 16
    cortex_ptr_top_k: int = 64

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OnboardingPlan:
    """Validated Day-1 Apple Silicon deployment plan produced by `plan_onboarding(...)`."""

    model_path: str
    architecture: str
    inner_architecture: str
    ram_gb: int
    usable_wired_gib: float
    context_length: int
    profile_name: str
    profile_title: str
    weight_preset: str
    kv_cache_mode: str
    recommended_engine: Literal["libsg_metal", "cortex_net_metal", "mlx"]
    recommended_drafter: str
    recommended_drafters: tuple[str, ...]
    estimated_params_b: float
    estimated_weight_gib: float
    kv_gib_8k: float
    kv_gib_32k: float
    kv_gib_64k: float
    kv_gib_at_context: float
    estimated_total_ram_gib: float
    headroom_gib: float
    fits_ram_budget: bool
    validation: StackValidationResult
    recommended_serve_command: str
    inspection: ModelInspection
    notes: tuple[str, ...] = ()

    @property
    def kv_gib_by_context(self) -> dict[str, float]:
        return {
            "8k": self.kv_gib_8k,
            "32k": self.kv_gib_32k,
            "64k": self.kv_gib_64k,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_path": self.model_path,
            "architecture": self.architecture,
            "inner_architecture": self.inner_architecture,
            "ram_gb": self.ram_gb,
            "usable_wired_gib": self.usable_wired_gib,
            "context_length": self.context_length,
            "profile_name": self.profile_name,
            "profile_title": self.profile_title,
            "weight_preset": self.weight_preset,
            "kv_cache_mode": self.kv_cache_mode,
            "recommended_engine": self.recommended_engine,
            "recommended_drafter": self.recommended_drafter,
            "recommended_drafters": list(self.recommended_drafters),
            "estimated_params_b": round(self.estimated_params_b, 4),
            "estimated_weight_gib": round(self.estimated_weight_gib, 4),
            "kv_gib_8k": round(self.kv_gib_8k, 4),
            "kv_gib_32k": round(self.kv_gib_32k, 4),
            "kv_gib_64k": round(self.kv_gib_64k, 4),
            "kv_gib_by_context": {
                "8k": round(self.kv_gib_8k, 4),
                "32k": round(self.kv_gib_32k, 4),
                "64k": round(self.kv_gib_64k, 4),
            },
            "kv_gib_at_context": round(self.kv_gib_at_context, 4),
            "estimated_total_ram_gib": round(self.estimated_total_ram_gib, 4),
            "headroom_gib": round(self.headroom_gib, 4),
            "fits_ram_budget": self.fits_ram_budget,
            "validation": self.validation.to_dict(),
            "recommended_serve_command": self.recommended_serve_command,
            "inspection": self.inspection.to_dict(),
            "notes": list(self.notes),
        }

    def format_summary(self) -> str:
        fit_tag = "FITS" if self.fits_ram_budget else "EXCEEDS_BUDGET"
        lines = [
            "=== sg-infer Turnkey Model Onboarding Plan ===",
            f"Model Path        : {self.model_path}",
            f"Architecture      : {self.architecture} (inner={self.inner_architecture}, ~{self.estimated_params_b:.2f}B params)",
            f"Mac Profile       : {self.profile_name} ({self.profile_title}) @ {self.ram_gb} GB RAM ({self.usable_wired_gib:.2f} GiB Metal WS)",
            f"Weight Preset     : {self.weight_preset} (est. {self.estimated_weight_gib:.3f} GiB)",
            f"KV-Cache Mode     : {self.kv_cache_mode} | 8K={self.kv_gib_8k:.3f} GiB, 32K={self.kv_gib_32k:.3f} GiB, 64K={self.kv_gib_64k:.3f} GiB",
            f"Total RAM @ {self.context_length}: {self.estimated_total_ram_gib:.3f} GiB / {self.usable_wired_gib:.2f} GiB ({fit_tag}, headroom {self.headroom_gib:+.2f} GiB)",
            f"Recommended Engine: {self.recommended_engine}",
            f"Recommended Draft : {self.recommended_drafter}",
            f"Conflict Check    : PASS (strict=True, {len(self.validation.synergies)} synergy rule(s))",
            f"Serve Command     : {self.recommended_serve_command}",
        ]
        if self.notes:
            lines.append("Notes:")
            for n in self.notes:
                lines.append(f"  - {n}")
        return "\n".join(lines)


@dataclass
class OnboardingResult:
    """Output emitted by `run_onboarding(...)`."""

    plan: OnboardingPlan
    output_dir: Path
    dry_run: bool
    report_path: Path | None = None
    cerebellar_index_path: Path | None = None
    cerebellar_rules: int = 0
    cerebellar_bytes: int = 0
    bundle_dir: Path | None = None
    bundle_manifest_path: Path | None = None
    bundle_result: PackBundleResult | None = None
    sla_report: SLACertificationReport | None = None
    warnings: list[str] = field(default_factory=list)
    elapsed_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "sg-onboard-report-v1",
            "dry_run": self.dry_run,
            "output_dir": str(self.output_dir),
            "report_path": str(self.report_path) if self.report_path else None,
            "plan": self.plan.to_dict(),
            "cerebellar": {
                "enabled": self.cerebellar_index_path is not None,
                "index_path": str(self.cerebellar_index_path) if self.cerebellar_index_path else None,
                "rules": self.cerebellar_rules,
                "bytes": self.cerebellar_bytes,
            },
            "bundle": {
                "bundle_dir": str(self.bundle_dir) if self.bundle_dir else None,
                "manifest_path": str(self.bundle_manifest_path) if self.bundle_manifest_path else None,
                "packaged": self.bundle_result is not None and not self.bundle_result.dry_run,
                "summary": self.bundle_result.to_dict() if self.bundle_result is not None else None,
            },
            "sla_certification": (
                self.sla_report.to_dict() if self.sla_report is not None else None
            ),
            "warnings": list(self.warnings),
            "elapsed_s": round(self.elapsed_s, 4),
        }

    def format_summary(self) -> str:
        mode = "DRY-RUN (zero bytes written)" if self.dry_run else "ONBOARDING COMPLETE"
        lines = [f"[{mode}]", self.plan.format_summary()]
        if self.cerebellar_index_path is not None:
            lines.append(
                f"Cerebellar Index  : {self.cerebellar_index_path} "
                f"({self.cerebellar_rules} rules, {self.cerebellar_bytes:,} B)"
            )
        if self.bundle_manifest_path is not None:
            lines.append(f"SGBundle Manifest : {self.bundle_manifest_path}")
        if self.sla_report is not None:
            lines.append(
                f"10-Gate SLA Cert  : {self.sla_report.verdict} "
                f"({self.sla_report.passed_gates}/{self.sla_report.total_gates} PASS, mode={self.sla_report.mode})"
            )
        if self.report_path is not None:
            lines.append(f"Onboard Report    : {self.report_path}")
        if self.warnings:
            lines.append("Warnings:")
            for w in self.warnings:
                lines.append(f"  ! {w}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# 1. Architecture Auto-Detection & Checkpoint Inspection
# ---------------------------------------------------------------------------


def _read_json_dict(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def _cfg_get(cfg: dict[str, Any], *keys: str, default: Any = None) -> Any:
    text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
    for k in keys:
        if k in cfg and cfg[k] is not None:
            return cfg[k]
        if k in text_cfg and text_cfg[k] is not None:
            return text_cfg[k]
    return default


def _classify_config_dict(cfg: dict[str, Any], name_hint: str = "") -> str:
    """Classify a parsed `config.json` / `cortex_config.json` dict into a canonical architecture."""
    mtype = str(_cfg_get(cfg, "model_type", "arch", "architecture", default="") or "").lower()
    archs = " ".join(str(a) for a in (cfg.get("architectures") or [])).lower()
    hint = f"{mtype} {archs} {str(cfg.get('_name_or_path') or '')} {name_hint}".lower()

    if "cortex" in mtype or "cortexnet" in archs or "n_loop_blocks" in cfg or "use_sg_delta" in cfg:
        return "cortex_net"

    num_experts = int(
        _cfg_get(cfg, "num_local_experts", "num_experts", "n_routed_experts", "num_routed_experts", default=0) or 0
    )
    is_moe = num_experts >= 2 or bool(_cfg_get(cfg, "enable_moe_block", default=False))

    layer_types = _cfg_get(cfg, "layer_types", default=[]) or []
    layer_types_str = " ".join(str(x).lower() for x in layer_types)
    has_linear_hybrid = (
        any(tok in layer_types_str for tok in ("linear_attention", "gated_deltanet", "deltanet", "mamba", "ssm"))
        or _cfg_get(cfg, "linear_num_key_heads", "linear_conv_kernel_dim", default=None) is not None
    )

    if "muse_glimmer" in hint or "muse_spark" in hint or "muse-glimmer" in hint:
        return "muse_glimmer"

    if "gemma4" in hint or "gemma_4" in hint or "gemma-4" in hint:
        return "gemma4_moe"

    if (
        "qwen4" in hint
        or "qwen3_moe" in hint
        or "qwen3-moe" in hint
        or "qwen3_5_moe" in hint
        or "qwen3.5_moe" in hint
        or "qwen2_moe" in hint
        or ("qwen" in hint and is_moe)
    ):
        return "qwen4_moe"

    if (
        "qwen3_5" in hint
        or "qwen3.5" in hint
        or "qwen35" in hint
        or "qwen3_next" in hint
        or has_linear_hybrid
    ):
        return "qwen35_hybrid"

    if is_moe:
        return "gemma4_moe" if "gemma" in hint else "qwen4_moe"

    if "qwen" in hint or (_cfg_get(cfg, "hidden_size") and _cfg_get(cfg, "num_hidden_layers")):
        return "qwen3_dense"

    raise ValueError(f"Unrecognized model config architecture (model_type={mtype!r}, hint={name_hint!r})")


def detect_model_architecture(model_path: str | Path) -> str:
    """Detect canonical architecture slug for any custom checkpoint or bundle.

    Returns one of:
      `gemma4_moe`, `qwen4_moe`, `qwen35_hybrid`, `qwen3_dense`,
      `muse_glimmer`, `cortex_net`, `gguf_ternary`, `sgbundle_v1`.
    """
    raw = str(model_path).strip()
    if not raw:
        raise ValueError("model_path must be non-empty")
    if raw.lower() in _LOYAL_ALIASES or raw.lower().endswith(".gguf"):
        return "gguf_ternary"

    p = Path(raw).expanduser()
    if p.is_file():
        if p.suffix.lower() == ".gguf":
            return "gguf_ternary"
        if p.name == "cortex_config.json":
            return "cortex_net"
        if p.name == "manifest.json":
            m = _read_json_dict(p)
            if m.get("format") == "sgbundle-v1" or "base_model" in m:
                return "sgbundle_v1"
        if p.name == "config.json":
            return _classify_config_dict(_read_json_dict(p), name_hint=p.parent.name)
        raise ValueError(f"Unsupported model file for architecture detection: {p}")

    if not p.exists():
        raise FileNotFoundError(f"Model path does not exist: {p}")

    # 1. `.sgbundle-v1` check first
    manifest_p = p / "manifest.json"
    if manifest_p.is_file():
        m = _read_json_dict(manifest_p)
        if m.get("format") == "sgbundle-v1" or p.name.lower().endswith(".sgbundle"):
            return "sgbundle_v1"

    # 2. Cortex-Net check (`cortex_config.json` or cortex `config.json`)
    if (p / "cortex_config.json").is_file():
        return "cortex_net"

    # 3. Standard HF / MLX `config.json`
    cfg_p = p / "config.json"
    if cfg_p.is_file():
        return _classify_config_dict(_read_json_dict(cfg_p), name_hint=p.name)

    # 4. Directory containing `.gguf` file(s)
    if any(p.glob("*.gguf")):
        return "gguf_ternary"

    raise ValueError(
        f"Unable to detect model architecture at {p}: expected config.json, cortex_config.json, "
        f"manifest.json (.sgbundle-v1), or *.gguf."
    )


def _estimate_transformer_params(
    *,
    num_layers: int,
    hidden_size: int,
    intermediate_size: int,
    num_attention_heads: int,
    num_key_value_heads: int,
    head_dim: int,
    vocab_size: int,
    num_experts: int,
    moe_intermediate_size: int,
    tie_word_embeddings: bool,
) -> float:
    """Estimate logical parameter count (in billions) from config dimensions."""
    emb = vocab_size * hidden_size * (1 if tie_word_embeddings else 2)
    q_dim = num_attention_heads * head_dim
    kv_dim = num_key_value_heads * head_dim
    attn_per_layer = hidden_size * (q_dim + 2 * kv_dim + q_dim)
    if num_experts >= 2:
        eff_moe_i = moe_intermediate_size if moe_intermediate_size > 0 else max(256, intermediate_size // 4)
        mlp_per_layer = num_experts * 3 * hidden_size * eff_moe_i + 3 * hidden_size * eff_moe_i
    else:
        mlp_per_layer = 3 * hidden_size * intermediate_size
    total = emb + num_layers * (attn_per_layer + mlp_per_layer)
    return float(total) / 1e9


def inspect_model_checkpoint(model_path: str | Path) -> ModelInspection:
    """Inspect a checkpoint directory/file without loading model weights into RAM."""
    arch = detect_model_architecture(model_path)
    p = Path(str(model_path)).expanduser()

    # Handle GGUF ternary checkpoint or alias
    if arch == "gguf_ternary":
        disk_bytes = 0
        if p.is_file():
            disk_bytes = p.stat().st_size
        elif p.is_dir():
            disk_bytes = sum(f.stat().st_size for f in p.glob("*.gguf") if f.is_file())
        # Default to Loyal-6GB (Qwen3.5-27B ternary) dimensions when inspecting an unparsed GGUF
        est_b = (disk_bytes * 8.0 / 1.69) / 1e9 if disk_bytes > 50_000_000 else 27.0
        return ModelInspection(
            model_path=str(model_path),
            architecture="gguf_ternary",
            inner_architecture="qwen35_hybrid",
            model_type="loyal_ternary_qwen35",
            num_layers=64,
            hidden_size=5120,
            intermediate_size=17408,
            num_attention_heads=24,
            num_key_value_heads=4,
            head_dim=256,
            vocab_size=248320,
            full_attn_layers=16,
            sliding_attn_layers=0,
            linear_attn_layers=48,
            tie_word_embeddings=False,
            estimated_params_b=round(est_b, 4),
            disk_weight_bytes=disk_bytes,
            has_safetensors=False,
        )

    # Resolve inner config directory (for `.sgbundle-v1`, inspect `base/`)
    cfg_dir = p if p.is_dir() else p.parent
    inner_arch = arch
    if arch == "sgbundle_v1":
        base_dir = cfg_dir / "base"
        if (base_dir / "config.json").is_file():
            cfg_dir = base_dir
            inner_arch = _classify_config_dict(_read_json_dict(cfg_dir / "config.json"), name_hint=p.name)

    # Handle Cortex-Net
    if arch == "cortex_net" or inner_arch == "cortex_net":
        cfg_file = cfg_dir / "cortex_config.json"
        if not cfg_file.is_file():
            cfg_file = cfg_dir / "config.json"
        cfg = _read_json_dict(cfg_file)
        d_model = int(cfg.get("d_model", 1536))
        n_heads = int(cfg.get("n_heads", max(1, d_model // 128)))
        d_ff = int(cfg.get("d_ff", int(d_model * 2.66)))
        r_bi = int(cfg.get("bilinear_rank", d_model // 2))
        n_stem = int(cfg.get("n_stem_layers", 4))
        n_loop = int(cfg.get("n_loop_blocks", 4))
        k_eval = int(cfg.get("k_eval_default", 4))
        vocab = int(cfg.get("vocab_size", 32768))
        tie = bool(cfg.get("tie_embeddings", True))
        ptr_w = int(cfg.get("ptr_local_window", 16))
        ptr_k = int(cfg.get("ptr_top_k", 64))
        n_phys_blocks = n_stem + n_loop
        per_block = 7 * d_model * d_model + 3 * d_model * d_ff + 3 * d_model * r_bi
        emb = vocab * d_model * (1 if tie else 2)
        est_b = float(emb + n_phys_blocks * per_block) / 1e9
        st_files = list(cfg_dir.glob("*.safetensors"))
        disk_bytes = sum(f.stat().st_size for f in st_files if f.is_file())
        return ModelInspection(
            model_path=str(model_path),
            architecture=arch,
            inner_architecture="cortex_net",
            model_type="cortex_net",
            num_layers=n_stem + n_loop * k_eval,
            hidden_size=d_model,
            intermediate_size=d_ff,
            num_attention_heads=n_heads,
            num_key_value_heads=n_heads,
            head_dim=d_model // max(1, n_heads),
            vocab_size=vocab,
            tie_word_embeddings=tie,
            estimated_params_b=round(est_b, 4),
            disk_weight_bytes=disk_bytes,
            has_safetensors=bool(st_files),
            is_cortex_net=True,
            cortex_k_eval=k_eval,
            cortex_ptr_window=ptr_w,
            cortex_ptr_top_k=ptr_k,
        )

    # Standard Transformer / MoE / Hybrid `config.json`
    cfg = _read_json_dict(cfg_dir / "config.json")
    mtype = str(_cfg_get(cfg, "model_type", default=inner_arch) or inner_arch).lower()
    num_layers = int(_cfg_get(cfg, "num_hidden_layers", "n_layer", default=32) or 32)
    hidden_size = int(_cfg_get(cfg, "hidden_size", "d_model", default=4096) or 4096)
    inter_size = int(_cfg_get(cfg, "intermediate_size", default=hidden_size * 3) or hidden_size * 3)
    n_heads = int(_cfg_get(cfg, "num_attention_heads", default=32) or 32)
    n_kv_heads = int(_cfg_get(cfg, "num_key_value_heads", default=min(8, n_heads)) or min(8, n_heads))
    head_dim = int(_cfg_get(cfg, "head_dim", default=max(1, hidden_size // max(1, n_heads))) or 128)
    vocab_size = int(_cfg_get(cfg, "vocab_size", default=151936) or 151936)
    num_experts = int(
        _cfg_get(cfg, "num_local_experts", "num_experts", "n_routed_experts", "num_routed_experts", default=0) or 0
    )
    top_k_exp = int(
        _cfg_get(cfg, "num_experts_per_tok", "top_k_experts", "num_experts_per_token", default=0) or 0
    )
    moe_inter = int(_cfg_get(cfg, "moe_intermediate_size", "expert_intermediate_size", default=0) or 0)
    tie_emb = bool(_cfg_get(cfg, "tie_word_embeddings", default=False))
    sliding_win = _cfg_get(cfg, "sliding_window", default=None)
    sliding_win_int = int(sliding_win) if isinstance(sliding_win, (int, float)) and int(sliding_win) > 0 else None

    layer_types = _cfg_get(cfg, "layer_types", default=None)
    full_l = 0
    slide_l = 0
    lin_l = 0
    if isinstance(layer_types, list) and layer_types:
        for lt in layer_types:
            s = str(lt).lower()
            if any(k in s for k in ("linear", "delta", "mamba", "ssm")):
                lin_l += 1
            elif "sliding" in s:
                slide_l += 1
            else:
                full_l += 1
    elif inner_arch == "qwen35_hybrid":
        # Qwen3.5 / Qwen3.8 3:1 GDN-to-full-attention hybrid topology
        full_l = max(1, num_layers // 4)
        lin_l = max(0, num_layers - full_l)
    elif sliding_win_int is not None and inner_arch in ("gemma4_moe", "muse_glimmer"):
        full_l = max(1, num_layers // 5)
        slide_l = max(0, num_layers - full_l)
    else:
        full_l = num_layers

    est_b = _estimate_transformer_params(
        num_layers=num_layers,
        hidden_size=hidden_size,
        intermediate_size=inter_size,
        num_attention_heads=n_heads,
        num_key_value_heads=n_kv_heads,
        head_dim=head_dim,
        vocab_size=vocab_size,
        num_experts=num_experts,
        moe_intermediate_size=moe_inter,
        tie_word_embeddings=tie_emb,
    )
    st_files = list(cfg_dir.glob("*.safetensors"))
    disk_bytes = sum(f.stat().st_size for f in st_files if f.is_file())

    return ModelInspection(
        model_path=str(model_path),
        architecture=arch,
        inner_architecture=inner_arch,
        model_type=mtype,
        num_layers=num_layers,
        hidden_size=hidden_size,
        intermediate_size=inter_size,
        num_attention_heads=n_heads,
        num_key_value_heads=n_kv_heads,
        head_dim=head_dim,
        vocab_size=vocab_size,
        num_experts=num_experts,
        num_experts_per_tok=top_k_exp,
        moe_intermediate_size=moe_inter,
        sliding_window=sliding_win_int,
        full_attn_layers=full_l,
        sliding_attn_layers=slide_l,
        linear_attn_layers=lin_l,
        tie_word_embeddings=tie_emb,
        estimated_params_b=round(est_b, 4),
        disk_weight_bytes=disk_bytes,
        has_safetensors=bool(st_files),
    )


# ---------------------------------------------------------------------------
# 2. Deployment Profile Selection, Strict Conflict Validation & Memory Budget
# ---------------------------------------------------------------------------


def _usable_wired_gib(ram_gb: int) -> float:
    """Return Apple Silicon Metal recommended wired working-set limit in GiB."""
    r = max(8, int(ram_gb))
    if r == 48:
        return 37.44  # Exact Apple M5 Pro 48 GB max_recommended_working_set_size
    if r == 64:
        return 48.0  # Exact 64 GB MacBook usable wired limit in MAC64GB_DEPLOYMENT_PROFILES
    return round(r * 0.75, 2)


def _select_deployment_profile(inspection: ModelInspection) -> Mac64GBDeploymentProfile:
    eff_arch = inspection.inner_architecture
    if eff_arch in ("gemma4_moe", "qwen4_moe"):
        return MAC64GB_DEPLOYMENT_PROFILES["flagship_moe"]
    if eff_arch in ("muse_glimmer", "qwen35_hybrid"):
        return MAC64GB_DEPLOYMENT_PROFILES["dense_reasoning"]
    if eff_arch == "gguf_ternary":
        return MAC64GB_DEPLOYMENT_PROFILES["coresident_sidecar"]
    if eff_arch == "cortex_net":
        return (
            MAC64GB_DEPLOYMENT_PROFILES["dense_reasoning"]
            if inspection.estimated_params_b >= 10.0
            else MAC64GB_DEPLOYMENT_PROFILES["coresident_sidecar"]
        )
    # Dense decoder (`qwen3_dense`)
    if inspection.estimated_params_b >= 10.0:
        return MAC64GB_DEPLOYMENT_PROFILES["dense_reasoning"]
    return MAC64GB_DEPLOYMENT_PROFILES["coresident_sidecar"]


def _estimate_kv_gib(inspection: ModelInspection, kv_cache_mode: str, context_length: int) -> float:
    """Estimate resident KV (or Cortex-Net O(1) SRAM state) GiB at `context_length`."""
    ctx = max(1, int(context_length))
    if inspection.is_cortex_net:
        # Strictly O(1) constant state across 8K, 32K, 64K, 256K!
        n_blocks = max(1, inspection.num_layers)
        h = max(1, inspection.num_attention_heads)
        d_h = max(1, inspection.head_dim)
        delta_bytes = h * d_h * d_h * 2
        ring_bytes = 2 * h * (inspection.cortex_ptr_window + inspection.cortex_ptr_top_k) * d_h * 2
        conv_bytes = 2 * inspection.hidden_size * 2
        return float(n_blocks * (delta_bytes + ring_bytes + conv_bytes)) / _GIB

    mode_key = kv_cache_mode.strip().lower()
    bpe = _KV_BYTES_PER_ELEM.get(mode_key, 2.0)

    # Full-attention layers scale with context_length; sliding layers cap at sliding_window;
    # linear/GDN layers occupy O(1) recurrent state!
    kv_per_tok_per_layer = 2 * inspection.num_key_value_heads * inspection.head_dim * bpe
    full_bytes = inspection.full_attn_layers * ctx * kv_per_tok_per_layer
    sw = inspection.sliding_window or min(ctx, 2048)
    slide_bytes = inspection.sliding_attn_layers * min(ctx, sw) * kv_per_tok_per_layer
    linear_bytes = (
        inspection.linear_attn_layers
        * inspection.num_key_value_heads
        * inspection.head_dim
        * inspection.head_dim
        * 2
    )
    return float(full_bytes + slide_bytes + linear_bytes) / _GIB


def _estimate_weight_gib(inspection: ModelInspection, weight_preset: str) -> float:
    pk = weight_preset.strip().lower()
    if inspection.architecture == "gguf_ternary" and inspection.disk_weight_bytes > 0:
        return float(inspection.disk_weight_bytes) / _GIB
    bpw = _PRESET_EFFECTIVE_BPW.get(pk, 4.50)
    est_bytes = (inspection.estimated_params_b * 1e9) * (bpw / 8.0)
    if est_bytes <= 0.0 and inspection.disk_weight_bytes > 0:
        est_bytes = float(inspection.disk_weight_bytes)
    return float(est_bytes) / _GIB


def _recommend_engine_and_drafter(
    inspection: ModelInspection,
    kv_cache_mode: str,
) -> tuple[Literal["libsg_metal", "cortex_net_metal", "mlx"], str, tuple[str, ...]]:
    eff_arch = inspection.inner_architecture
    if eff_arch == "cortex_net":
        return "cortex_net_metal", "none", ()
    if eff_arch == "qwen3_dense" and kv_cache_mode in ("fp16", "rollback"):
        return "libsg_metal", "l2_micro_drafter+cerebellar", ("cerebellar", "l2_micro_drafter")
    if eff_arch == "qwen3_dense":
        # Qwen3 dense natively supports libsg_metal at FP16 KV and MLX with KIVI/TurboQuant KV
        return "libsg_metal", "l2_micro_drafter+cerebellar", ("cerebellar", "l2_micro_drafter")
    return "mlx", "l2_micro_drafter+cerebellar", ("cerebellar", "l2_micro_drafter")


def plan_onboarding(
    model_path: str | Path,
    *,
    ram_gb: int = 64,
    context_length: int = 32768,
    kv_cache_mode: str | None = None,
    weight_preset: str | None = None,
    pruning_method: str | None = None,
    low_rank_method: str | None = None,
    qat_method: str | None = None,
    strict: bool = True,
) -> OnboardingPlan:
    """Build and strictly validate a Day-1 Apple Silicon onboarding plan for any model checkpoint.

    Raises:
        CompressionConflictError: if the chosen compression stack violates any `compression-v1`
            empirical conflict-matrix guardrail under `strict=True`.
    """
    inspection = inspect_model_checkpoint(model_path)
    profile = _select_deployment_profile(inspection)
    usable_wired = _usable_wired_gib(ram_gb)

    eff_arch = inspection.inner_architecture
    if weight_preset is not None:
        chosen_weight_preset = weight_preset.strip().lower()
    elif inspection.architecture == "gguf_ternary":
        chosen_weight_preset = "tq1_0"
    else:
        chosen_weight_preset = profile.weight_preset

    if kv_cache_mode is not None:
        chosen_kv_mode = kv_cache_mode.strip().lower()
        if chosen_kv_mode == "turboquant":
            chosen_kv_mode = "turboquant_fixed"
    elif inspection.is_cortex_net:
        chosen_kv_mode = "o1_ring_anchor"
    else:
        chosen_kv_mode = (
            profile.long_context_kv_cache_mode if int(context_length) >= 65536 else profile.kv_cache_mode
        )

    # Strictly validate compression stack via compression-v1 empirical conflict matrix!
    val_arch = "moe" if eff_arch in ("gemma4_moe", "qwen4_moe") else "dense"
    val_kv = None if chosen_kv_mode == "o1_ring_anchor" else chosen_kv_mode
    validation = validate_compression_stack(
        weight_preset=chosen_weight_preset,
        kv_cache_mode=val_kv,
        context_length=int(context_length),
        architecture=val_arch,
        model_params_b=inspection.estimated_params_b if inspection.estimated_params_b > 0 else None,
        pruning_method=pruning_method,
        low_rank_method=low_rank_method,
        qat_method=qat_method,
        workload="assistant",
        strict=strict,
        raise_on_conflict=True,
    )

    est_weight_gib = _estimate_weight_gib(inspection, chosen_weight_preset)
    kv_8k = _estimate_kv_gib(inspection, chosen_kv_mode, 8192)
    kv_32k = _estimate_kv_gib(inspection, chosen_kv_mode, 32768)
    kv_64k = _estimate_kv_gib(inspection, chosen_kv_mode, 65536)
    kv_at_ctx = _estimate_kv_gib(inspection, chosen_kv_mode, int(context_length))

    # Reserve compact runtime scratch/heads overhead (scaled down for tiny synthetic test models)
    scratch_gib = 0.50 if est_weight_gib >= 1.0 else round(max(0.02, est_weight_gib * 0.25), 4)
    total_ram_gib = est_weight_gib + kv_at_ctx + scratch_gib
    headroom_gib = usable_wired - total_ram_gib
    fits = total_ram_gib <= usable_wired

    rec_engine, rec_drafter, rec_drafters = _recommend_engine_and_drafter(inspection, chosen_kv_mode)

    notes: list[str] = []
    if inspection.is_cortex_net:
        notes.append(
            "Cortex-Net runs on Metal 4 SRAM SG-DeltaPtr + NoPE Verbatim Pointer with strictly O(1) "
            "constant state across 8K/32K/64K+ and live 0-SGD POST /v1/epistemic/facts."
        )
    if chosen_kv_mode == "turboquant_fixed":
        notes.append("TurboQuant Fixed (5.12x) automatically enables fused Metal compressed_kv_sdpa_dispatch.")
    if not fits:
        notes.append(
            f"Estimated resident RAM ({total_ram_gib:.2f} GiB) exceeds {ram_gb} GB usable Metal WS "
            f"({usable_wired:.2f} GiB); consider turboquant_fixed or hippocampal_25 KV compaction."
        )

    serve_parts = ["sg-infer serve", f"--model {model_path}"]
    if rec_engine == "cortex_net_metal":
        serve_parts.append("--arch cortex_net")
    else:
        serve_parts.append(f"--engine {'metal' if rec_engine == 'libsg_metal' else 'mlx'}")
        if chosen_kv_mode != "o1_ring_anchor":
            serve_parts.append(f"--kv-cache {chosen_kv_mode}")
    if "cerebellar" in rec_drafters:
        serve_parts.append("--cerebellar-workspace .")
    if inspection.architecture == "gguf_ternary":
        serve_parts.append("--presence-penalty 1.5")
    serve_cmd = " ".join(serve_parts)

    return OnboardingPlan(
        model_path=str(model_path),
        architecture=inspection.architecture,
        inner_architecture=inspection.inner_architecture,
        ram_gb=int(ram_gb),
        usable_wired_gib=usable_wired,
        context_length=int(context_length),
        profile_name=profile.name,
        profile_title=profile.title,
        weight_preset=chosen_weight_preset,
        kv_cache_mode=chosen_kv_mode,
        recommended_engine=rec_engine,
        recommended_drafter=rec_drafter,
        recommended_drafters=rec_drafters,
        estimated_params_b=inspection.estimated_params_b,
        estimated_weight_gib=est_weight_gib,
        kv_gib_8k=kv_8k,
        kv_gib_32k=kv_32k,
        kv_gib_64k=kv_64k,
        kv_gib_at_context=kv_at_ctx,
        estimated_total_ram_gib=total_ram_gib,
        headroom_gib=headroom_gib,
        fits_ram_budget=fits,
        validation=validation,
        recommended_serve_command=serve_cmd,
        inspection=inspection,
        notes=tuple(notes),
    )


# ---------------------------------------------------------------------------
# 3. Turnkey Execution: Cerebellar Index + .sgbundle-v1 + 10-Gate Certifier
# ---------------------------------------------------------------------------


class _LightweightWordTokenizer:
    """Fast deterministic CPU tokenizer fallback for Cerebellar workspace consolidation."""

    def encode(self, text: str) -> list[int]:
        return [
            (zlib.crc32(piece.encode("utf-8")) & 0x0FFFFFFF) + 1
            for piece in _FALLBACK_TOK_RE.findall(text)
        ]


def _load_tokenizer_for_workspace(model_path: Path) -> Any:
    cand_dir = model_path / "base" if (model_path / "base" / "tokenizer.json").is_file() else model_path
    if cand_dir.is_dir() and (
        (cand_dir / "tokenizer.json").is_file() or (cand_dir / "tokenizer_config.json").is_file()
    ):
        try:
            from mlx_lm.tokenizer_utils import load_tokenizer

            return load_tokenizer(cand_dir)
        except Exception:  # noqa: BLE001
            pass
    return _LightweightWordTokenizer()


def _build_cerebellar_workspace_index(
    workspace_dir: Path,
    model_path: Path,
    out_index_path: Path,
    *,
    max_files: int = 64,
) -> tuple[int, int]:
    files: list[Path] = []
    for p in sorted(workspace_dir.rglob("*")):
        if len(files) >= max_files:
            break
        if any(part in _WORKSPACE_SKIP_DIRS for part in p.parts):
            continue
        if p.is_file() and p.suffix.lower() in _WORKSPACE_EXTS:
            try:
                if 0 < p.stat().st_size <= 256 * 1024:
                    files.append(p)
            except OSError:
                continue

    tok = _load_tokenizer_for_workspace(model_path)
    drafter = CerebellarChunkDrafter()
    if files:
        drafter.consolidate_files(files, tok)
    written_bytes = drafter.save(out_index_path)
    return int(drafter.num_motor_entries), int(written_bytes)


def run_onboarding(
    model_path: str | Path,
    output_dir: str | Path,
    *,
    ram_gb: int = 64,
    context_length: int = 32768,
    kv_cache_mode: str | None = None,
    weight_preset: str | None = None,
    workspace_dir: str | Path | None = None,
    package_bundle: bool | None = None,
    certify: bool = True,
    cert_mode: CertMode = "fast",
    dry_run: bool = False,
    overwrite: bool = True,
    license_name: str = "apache-2.0",
) -> OnboardingResult:
    """Execute turnkey model onboarding: plan -> optional Cerebellar index -> `.sgbundle-v1` -> 10-gate SLA."""
    t0 = time.perf_counter()
    src_path = Path(str(model_path)).expanduser()
    out_dir = Path(output_dir).expanduser().resolve()

    plan = plan_onboarding(
        model_path,
        ram_gb=ram_gb,
        context_length=context_length,
        kv_cache_mode=kv_cache_mode,
        weight_preset=weight_preset,
        strict=True,
    )

    warnings: list[str] = []
    if dry_run:
        ws_planned = (
            (out_dir / "cerebellar_index.json") if workspace_dir is not None else None
        )
        bundle_planned: Path | None = None
        if plan.architecture == "sgbundle_v1":
            bundle_planned = src_path.resolve()
        elif package_bundle is True or (
            package_bundle is None and plan.inspection.has_safetensors and not plan.inspection.is_cortex_net
        ):
            bundle_planned = out_dir / "bundle"
        return OnboardingResult(
            plan=plan,
            output_dir=out_dir,
            dry_run=True,
            report_path=out_dir / "onboard_report.json",
            cerebellar_index_path=ws_planned,
            bundle_dir=bundle_planned,
            bundle_manifest_path=(bundle_planned / "manifest.json") if bundle_planned is not None else None,
            warnings=warnings,
            elapsed_s=time.perf_counter() - t0,
        )

    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Optional Cerebellar Workspace Motor-Chunk Index (< 1 MB JSON)
    cerebellar_path: Path | None = None
    cerebellar_rules = 0
    cerebellar_bytes = 0
    if workspace_dir is not None:
        ws_p = Path(workspace_dir).expanduser().resolve()
        if ws_p.is_dir():
            cerebellar_path = out_dir / "cerebellar_index.json"
            cerebellar_rules, cerebellar_bytes = _build_cerebellar_workspace_index(
                ws_p, src_path, cerebellar_path
            )
        else:
            warnings.append(f"Workspace directory not found; skipped Cerebellar index: {ws_p}")

    # 2. Optional `.sgbundle-v1` Packaging
    bundle_dir: Path | None = None
    bundle_manifest_path: Path | None = None
    bundle_result: PackBundleResult | None = None

    if plan.architecture == "sgbundle_v1":
        bundle_dir = src_path.resolve()
        bundle_manifest_path = bundle_dir / "manifest.json"
    elif (
        src_path.is_dir()
        and (src_path / "config.json").is_file()
        and plan.inspection.has_safetensors
        and not plan.inspection.is_cortex_net
    ):
        should_pack = (
            package_bundle is True
            or (
                package_bundle is None
                and plan.inspection.disk_weight_bytes <= _AUTO_PACKAGE_MAX_BYTES
            )
        )
        target_bundle_dir = out_dir / "bundle"
        if should_pack:
            pack_cfg = PackBundleConfig(
                base_dir=src_path,
                out_dir=target_bundle_dir,
                license=license_name,
                overwrite=overwrite,
                dry_run=False,
            )
            bundle_result = pack_sgbundle(pack_cfg)
            bundle_dir = bundle_result.bundle_dir
            bundle_manifest_path = bundle_result.manifest_path
        else:
            pack_cfg = PackBundleConfig(
                base_dir=src_path,
                out_dir=target_bundle_dir,
                license=license_name,
                overwrite=overwrite,
                dry_run=True,
            )
            bundle_result = pack_sgbundle(pack_cfg)
            warnings.append(
                f"Base weights exceed {_AUTO_PACKAGE_MAX_BYTES // (1024**2)} MiB auto-package threshold; "
                f"wrote dry-run shard plan (pass package_bundle=True / --package to materialize shards)."
            )

    # 3. 10-Gate SLA Certification (`certify_bundle_sla`)
    sla_report: SLACertificationReport | None = None
    if certify and bundle_dir is not None and (bundle_dir / "manifest.json").is_file():
        sla_report = certify_bundle_sla(
            bundle_dir,
            mode=cert_mode,
            output_dir=out_dir,
        )
    elif certify and bundle_dir is None:
        warnings.append(
            "Skipped 10-gate .sgbundle-v1 SLA certification because no materialized .sgbundle-v1 directory was produced."
        )

    # 4. Write `onboard_report.json`
    report_path = out_dir / "onboard_report.json"
    result = OnboardingResult(
        plan=plan,
        output_dir=out_dir,
        dry_run=False,
        report_path=report_path,
        cerebellar_index_path=cerebellar_path,
        cerebellar_rules=cerebellar_rules,
        cerebellar_bytes=cerebellar_bytes,
        bundle_dir=bundle_dir,
        bundle_manifest_path=bundle_manifest_path,
        bundle_result=bundle_result,
        sla_report=sla_report,
        warnings=warnings,
        elapsed_s=time.perf_counter() - t0,
    )
    report_path.write_text(json.dumps(result.to_dict(), indent=2) + "\n", encoding="utf-8")
    return result


__all__ = [
    "CompressionConflictError",
    "ModelInspection",
    "OnboardingPlan",
    "OnboardingResult",
    "SUPPORTED_ARCHITECTURES",
    "certify_bundle_sla",
    "detect_model_architecture",
    "inspect_model_checkpoint",
    "plan_onboarding",
    "run_onboarding",
]
