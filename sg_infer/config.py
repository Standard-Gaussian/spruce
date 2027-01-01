"""Hardware profile and disk safety limits for Apple Silicon inference."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mlx.core as mx

LOCAL_CACHED_MODELS_DIR = Path.home() / ".local" / "share" / "standard-gaussian" / "models"
DEFAULT_STAGE_DIR = Path.home() / ".cache" / "sg-infer" / "models"
DEFAULT_KV_SSD_DIR = Path.home() / ".cache" / "sg-infer" / "kv-cold"
DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
DEFAULT_RIDGE_PROFILE_PATH = DEFAULT_RESULTS_DIR / "m5_pro_ridge.json"

# Strict local disk safety guard (protects macOS SSD headroom)
MIN_FREE_DISK_GIB = float(os.environ.get("SG_INFER_MIN_FREE_GIB", "6.0"))
MAX_COLD_KV_SSD_GIB = float(os.environ.get("SG_INFER_MAX_COLD_KV_GIB", "2.0"))

# Apple M5 Pro verified hardware constants
APPLE_M5_PRO_BANDWIDTH_GBS = 307.0


@dataclass(frozen=True)
class HardwareProfile:
    device_name: str
    architecture: str
    memory_size_bytes: int
    recommended_working_set_bytes: int
    nax_available: bool
    peak_bandwidth_gbs: float = APPLE_M5_PRO_BANDWIDTH_GBS
    nax_crossover_k: int = 8
    spec_ridge_k: int = 16


def detect_hardware() -> HardwareProfile:
    """Query live Apple Silicon Metal / MLX hardware capabilities."""
    info = mx.device_info()
    name = str(info.get("device_name", "Apple Silicon"))
    arch = str(info.get("architecture", "unknown"))
    mem_bytes = int(info.get("memory_size", 0))
    working_set = int(info.get("max_recommended_working_set_size", 0))
    nax = bool(mx.metal.is_nax_available()) if hasattr(mx.metal, "is_nax_available") else False

    # Estimate theoretical peak unified memory bandwidth by SoC tier
    bw = APPLE_M5_PRO_BANDWIDTH_GBS
    lname = name.lower()
    if "m5 ultra" in lname:
        bw = 1228.0
    elif "m5 max" in lname:
        bw = 614.0
    elif "m5 pro" in lname:
        bw = 307.0
    elif "m5" in lname:
        bw = 153.6
    elif "m4 max" in lname:
        bw = 546.0
    elif "m4 pro" in lname:
        bw = 273.0

    nax_k = 8
    ridge_k = 16
    if DEFAULT_RIDGE_PROFILE_PATH.exists():
        try:
            data = json.loads(DEFAULT_RIDGE_PROFILE_PATH.read_text())
            nax_k = int(data.get("recommended_nax_crossover_k", nax_k))
            ridge_k = int(data.get("recommended_spec_ridge_k", ridge_k))
        except Exception:
            pass

    return HardwareProfile(
        device_name=name,
        architecture=arch,
        memory_size_bytes=mem_bytes,
        recommended_working_set_bytes=working_set,
        nax_available=nax,
        peak_bandwidth_gbs=bw,
        nax_crossover_k=nax_k,
        spec_ridge_k=ridge_k,
    )


def resolve_local_model(model_ref: str) -> Path | None:
    """Resolve an already-cached local model directory without triggering downloads."""
    p = Path(model_ref).expanduser()
    if p.exists():
        return p
    slug = model_ref.replace("/", "--")
    for base in (LOCAL_CACHED_MODELS_DIR, DEFAULT_STAGE_DIR):
        cand = base / slug
        if cand.exists() and (cand / "config.json").exists():
            return cand
        # Check nested snapshot directory
        if cand.exists():
            for cfg in cand.rglob("config.json"):
                if (cfg.parent / "tokenizer.json").exists() or any(cfg.parent.glob("*.safetensors")):
                    return cfg.parent
    return None


@dataclass
class EngineConfig:
    model_path: str
    use_fast_kernels: bool = True
    use_dual_path_nax: bool = True
    nax_min_tokens: int = 8
    use_teal_sparsity: bool = False
    teal_sparsity_ratio: float = 0.40
    kv_cache_mode: str = "rollback"  # "rollback" | "fp16" | "quantized" | "q8" | "kivi_q4" | "kivi_q2" | "turboquant" | "turboquant_fixed"
    kv_bits: int = 4
    kv_group_size: int = 64
    max_spec_tokens: int = 16
    prefill_step_size: int = 2048
    dynamic_memory_governance: bool = True
    wired_memory: bool = True
    extra: dict[str, Any] = field(default_factory=dict)
