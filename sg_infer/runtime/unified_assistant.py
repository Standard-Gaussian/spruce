"""Modular, Bring-Your-Own-Model / Bring-Your-Own-Component Unified Local Assistant Runtime.

Unifies our complete Apple Silicon inference + harness stack behind clean pluggable protocols:
- **Any Model**: `Qwen3`, `Qwen3.5`, `Gemma-4`, `Muse`, `Inkling`, `Llama`, `Mistral`, `SmolLM3`,
  `Cortex-Net`, local GGUF/MLX/HF/`.sgbundle-v1` checkpoints, post-trained LoRAs, OpenAI-compatible
  local/remote HTTP endpoints (`OpenAIHTTPEngineProvider`), or any custom `ModelProvider`.
- **Any Memory**: `SGContextMemoryProvider` (bridging `research/context_memory/sg_context` with
  graceful fallback), `BuiltInMemoryProvider` (`MemorySkillStore` + `EviMemWriteGate` +
  `resolve_provenance_conflicts` + frozen L0), `NullMemoryProvider`, or any custom `MemoryProvider`.
- **Any Cascade**: Single-model passthrough (`PassthroughCascadeProvider`), co-resident ATTC
  `fast -> strong` cascade (`ATTCCascadeProvider` with `IntrinsicVerifier`, DeepConf, token-bucket
  rate cap, and macOS battery/thermal/headroom governor), or any custom `CascadeRouterProvider`.
- **Any KV Policy**: `DefaultKVPolicyProvider` wrapping `KVPrecisionGuard` (`Q8 KV` enforced
  whenever `batch_size > 1` on reasoning / long-context turns!) + `NAXJointSearchScheduler`.
- **Prefix-Locked Agent + ReFold Branch-and-Drop**: Immutable Block 0 (`PrefixLockedSession`),
  6-dialect universal tool calling (`SGAgent`), `>12` tools `DynamicToolRouter` tail injection,
  `search_docs` BM25 workspace retrieval, `.json`/`.py` pre-write syntax validation, and
  `run_folded_subtask()` using `RadixPrefixCache.open_branch`/`drop_branch`.

100% pure-CPU safe at import, construction, `describe_stack()`, and dry-run time: zero GPU/Metal
weights are loaded until a local engine's `.complete()` is explicitly invoked.
"""

from __future__ import annotations

import base64
import copy
import inspect
import json
import math
import mimetypes
import os
import re
import sys
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx
import numpy as np

try:
    import yaml
except ImportError:  # pragma: no cover - PyYAML is installed in core env
    yaml = None  # type: ignore[assignment]

from sg_infer.config import resolve_local_model
from sg_infer.engine.adapters.posttrain_loader import (
    DEFAULT_POSTTRAIN_ARTIFACTS_ROOT,
    PosttrainAdapterInfo,
    discover_local_posttrain_adapters,
    inspect_posttrain_adapter,
    recommended_quant_bits_for_adapter,
)
from sg_infer.engine.speculative.nax_search_scheduler import (
    KV_COMPRESSION_RATIO_FP16,
    KV_COMPRESSION_RATIO_Q4,
    KV_COMPRESSION_RATIO_Q8,
    KVPrecisionGuard,
    NAXJointSearchScheduler,
)
from sg_infer.harness.agent_loop import (
    DEFAULT_AGENT_SYSTEM_PROMPT,
    AgentRunResult,
    SGAgent,
    _prompt_requests_file_output,
    _run_coro_sync,
)
from sg_infer.harness.attc_cascade import (
    HARDWARE_ENVELOPES,
    KNOWN_CORESIDENT_MODELS,
    ATTCSystemPowerState,
    CascadeGeneration,
    CoResidentCascadeConfig,
    CoResidentCascadeEngine,
    CoResidentFitReport,
    EscalationTokenBucket,
    IntrinsicVerifier,
    read_apple_silicon_power_state,
)
from sg_infer.harness.memory_skills import (
    PROVENANCE_TRUST_POLICY_PROMPT,
    ConflictResolution,
    EvidenceSource,
    EviMemWriteGate,
    MemoryBudgetError,
    MemorySkillStore,
    ProvenanceBlock,
    TrustTier,
    WriteGateDecision,
    format_provenance_block,
    resolve_provenance_conflicts,
)
from sg_infer.harness.prefix_context import (
    PrefixLockedSession,
    SubtaskFoldOutcome,
    build_subtask_fold_outcome,
)
from sg_infer.harness.tool_protocol import (
    DynamicToolRouter,
    extract_universal_tool_calls,
)
from sg_infer.harness.tools import (
    ToolPolicy,
    ToolRegistry,
    ToolSpec,
)
from sg_infer.runtime.protocols import (
    DEFAULT_COMPONENT_REGISTRY,
    AdapterProvider,
    CascadeDecision,
    CascadeRouterProvider,
    CompletionResponse,
    ComponentRegistry,
    KnowledgeHit,
    KnowledgeLookupResult,
    KnowledgeSidecarProvider,
    KVPolicyDecision,
    KVPolicyProvider,
    MemoryProvider,
    ModelCapabilities,
    ModelProvider,
    PrefillRefineResult,
    PrefillRefinerProvider,
)
from sg_infer.server.prefix_cache import BranchDropStats, RadixPrefixCache

DEFAULT_SG_CONTEXT_ROOT = Path("/path/to/spruce/research/context_memory")
DEFAULT_ADAPTIVE_TTC_ROOT = Path("/path/to/spruce/research/adaptive_ttc")
DEFAULT_BREAKOUT_RESEARCH_ROOT = Path("/path/to/spruce/research")
DEFAULT_POSTTRAIN_FOLDED_ROOT = Path("/path/to/spruce/posttrain/results/folded_models")
DEFAULT_POSTTRAIN_UNIFIED_ADAPTERS_ROOT = Path("/path/to/spruce/posttrain/results/unified_adapters")

_DISABLE_SCOPE_VALUES: frozenset[str] = frozenset({"", "none", "off", "false", "disabled"})


def _default_global_user_db_path() -> Path:
    return Path.home() / ".local" / "share" / "standard-gaussian" / "user_memory.sqlite"


def _default_user_profile_md_path() -> Path:
    return Path.home() / ".local" / "share" / "standard-gaussian" / "USER_PROFILE.md"


def _resolve_global_user_db_path(value: str | Path | None) -> str | None:
    if value is None:
        return None
    raw = str(value).strip()
    if raw.lower() in _DISABLE_SCOPE_VALUES:
        return None
    if raw == ":memory:":
        return ":memory:"
    if raw.lower() == "auto":
        env_override = os.environ.get("SG_GLOBAL_USER_DB_PATH")
        if env_override is not None:
            env_raw = env_override.strip()
            if env_raw.lower() in _DISABLE_SCOPE_VALUES:
                return None
            if env_raw == ":memory:":
                return ":memory:"
            if env_raw.lower() == "auto":
                return "auto"
            return str(Path(env_raw).expanduser())
        return "auto"
    return str(Path(raw).expanduser())


def _resolve_profile_md_path(
    value: str | Path | None,
    resolved_global_db: str | None = None,
) -> str | None:
    if value is None:
        return None
    raw = str(value).strip()
    if raw.lower() in _DISABLE_SCOPE_VALUES:
        return None
    if raw.lower() == "auto":
        env_override = os.environ.get("SG_USER_PROFILE_MD_PATH")
        if env_override is not None:
            env_raw = env_override.strip()
            if env_raw.lower() in _DISABLE_SCOPE_VALUES:
                return None
            if env_raw.lower() != "auto":
                return str(Path(env_raw).expanduser())
        if resolved_global_db is None or resolved_global_db == ":memory:":
            return None
        return str(_default_user_profile_md_path())
    return str(Path(raw).expanduser())

_FLAGSHIP_B_WEIGHTS_GIB = 17.65  # Qwen3-4B (2.11 GiB) + Gemma-4-26B-A4B (15.54 GiB)
_L3_JACCARD_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is", "it",
        "of", "on", "or", "that", "the", "to", "when", "with",
    }
)
_ABSTAIN_MARKERS: tuple[str, ...] = (
    "NOT_IN_DOCUMENT",
    "INSUFFICIENT_EVIDENCE",
    "MISSING_INFORMATION",
)
_MULTI_DOC_HINTS: tuple[str, ...] = (
    "synthesize",
    "compare across",
    "cross-reference",
    "reconcile",
    "all documents",
    "across files",
    "across reports",
    "root cause across",
    "multi-document",
)

_PARAMS_B_RE = re.compile(r"(?:^|[^0-9a-zA-Z])(\d+(?:\.\d+)?)\s*[bB](?=$|[^0-9a-zA-Z])")
_LEXICAL_TOK_RE = re.compile(r"[a-z0-9]+")

_KV_MODE_TO_BITS: dict[str, int | None] = {
    "fp16": None,
    "rollback": None,
    "standard": None,
    "q8": 8,
    "q4": 4,
    "kivi_q4": 4,
    "kivi_q2": 4,  # guarded by KVPrecisionGuard as sub-8-bit on batched reasoning
    "turboquant": 4,
    "turboquant_fixed": 4,
    "hippocampal_25": None,
    "hippocampal_15": None,
}


# ---------------------------------------------------------------------------
# Pure-CPU Model Capability & Quantization Floor Inference
# ---------------------------------------------------------------------------


def _infer_tool_dialect(model_ref: str) -> str:
    low = model_ref.lower()
    if "gemma" in low:
        return "gemma4"
    if "muse" in low:
        return "xml_atem"
    if any(tok in low for tok in ("qwen", "smollm", "inkling")):
        return "qwen"
    if any(tok in low for tok in ("llama", "mistral", "ministral", "mixtral")):
        return "llama_mistral"
    if "claude" in low or "anthropic" in low:
        return "anthropic"
    return "openai_json"


def _infer_architecture(
    model_ref: str,
    cfg: Mapping[str, Any] | None = None,
) -> Literal["dense", "moe", "hybrid_deltanet", "hybrid_conv", "cortex_net", "unknown"]:
    low = model_ref.lower()
    if cfg is not None:
        tcfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), Mapping) else cfg
        mtype = str(cfg.get("model_type") or tcfg.get("model_type") or "").lower()
        if "cortex" in mtype or "d_model" in cfg and "n_loop_blocks" in cfg:
            return "cortex_net"
        n_exp = int(
            cfg.get("num_local_experts")
            or cfg.get("num_experts")
            or tcfg.get("num_local_experts")
            or tcfg.get("num_experts")
            or 0
        )
        if n_exp >= 4 or "moe" in mtype:
            return "moe"
        layer_types = cfg.get("layer_types") or tcfg.get("layer_types") or []
        if isinstance(layer_types, list) and any("linear" in str(lt).lower() for lt in layer_types):
            return "hybrid_deltanet"
        if "qwen3_5" in mtype or "qwen3.5" in mtype:
            return "hybrid_deltanet"
        return "dense"

    if "cortex" in low:
        return "cortex_net"
    if any(tok in low for tok in ("a4b", "a3b", "moe", "mixtral", "26b-a4b", "gemma4-26b")):
        return "moe"
    if any(tok in low for tok in ("qwen3.5", "qwen35", "loyal-6gb", "loyal-27b", "deltanet")):
        return "hybrid_deltanet"
    return "dense"


def _read_local_model_config(model_ref: str) -> dict[str, Any] | None:
    """Pure-CPU JSON-only inspection of local checkpoint `config.json` / `cortex_config.json`."""
    if model_ref.startswith(("http://", "https://")):
        return None
    p = Path(model_ref).expanduser()
    if not p.exists():
        resolved = resolve_local_model(model_ref)
        if resolved is None:
            return None
        p = resolved
    if p.is_file():
        return None
    for cand in (p / "config.json", p / "base" / "config.json", p / "cortex_config.json"):
        if cand.is_file():
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception:  # noqa: BLE001
                pass
    return None


def _estimate_params_b_from_ref(model_ref: str, cfg: Mapping[str, Any] | None = None) -> float:
    low = model_ref.lower()
    # Direct match against KNOWN_CORESIDENT_MODELS aliases
    for alias, spec in KNOWN_CORESIDENT_MODELS.items():
        if alias in low:
            return float(spec.total_params_b)

    # Known shorthand tokens (avoid matching 'qwen17b' as 17B!)
    for needle, val in (
        ("qwen06b", 0.6),
        ("qwen17b", 1.7),
        ("qwen35_2b", 2.0),
        ("qwen35-2b", 2.0),
        ("qwen3.5-2b", 2.0),
        ("smollm3-3b", 3.0),
        ("smollm3_3b", 3.0),
        ("gemma-4-26b", 25.23),
        ("gemma4-26b", 25.23),
        ("loyal-6gb", 26.9),
        ("muse-glimmer-1.5-30b", 30.0),
        ("muse-30b", 30.0),
    ):
        if needle in low:
            return val

    m = _PARAMS_B_RE.search(model_ref)
    if m is not None:
        return float(m.group(1))

    if cfg is not None:
        h = int(cfg.get("hidden_size") or cfg.get("d_model") or 0)
        n_layers = int(cfg.get("num_hidden_layers") or cfg.get("n_stem_layers") or 0)
        inter = int(cfg.get("intermediate_size") or cfg.get("d_ff") or (h * 3))
        vocab = int(cfg.get("vocab_size") or 32000)
        if h > 0 and n_layers > 0:
            per_layer = 4 * h * h + 3 * h * inter
            total = n_layers * per_layer + vocab * h
            return round(total / 1e9, 3)

    return 0.0


def recommended_quant_bits_for_model(
    params_b: float,
    *,
    adapter_info: PosttrainAdapterInfo | None = None,
) -> int:
    """Enforce empirical quantization floor: ``<= 2B`` class (``<= 2.2B``, e.g. Qwen3.5-2B at 2.03B) -> ``6`` (`q6_g64`), ``>= 3B`` -> ``4``."""
    bits = 6 if (0.0 < float(params_b) <= 2.2) else 4
    if adapter_info is not None:
        bits = max(bits, recommended_quant_bits_for_adapter(adapter_info))
    return bits


def infer_model_capabilities(
    model_ref: str,
    *,
    backend_hint: str = "auto",
    adapter_path: str | None = None,
) -> ModelCapabilities:
    """Infer ``ModelCapabilities`` purely on CPU without loading GPU weights."""
    is_http = backend_hint == "openai_http" or model_ref.startswith(("http://", "https://"))
    cfg = None if is_http else _read_local_model_config(model_ref)
    params_b = _estimate_params_b_from_ref(model_ref, cfg=cfg)
    arch = _infer_architecture(model_ref, cfg=cfg)
    dialect = _infer_tool_dialect(model_ref)

    adapter_info: PosttrainAdapterInfo | None = None
    if adapter_path:
        try:
            adapter_info = inspect_posttrain_adapter(adapter_path)
        except Exception:  # noqa: BLE001
            adapter_info = None

    rec_bits = recommended_quant_bits_for_model(params_b, adapter_info=adapter_info)

    # Check bare-metal libsg_metal eligibility on pure CPU
    supports_metal = False
    if not is_http:
        if cfg is not None:
            try:
                from sg_infer.engine.native_metal import resolve_native_arch

                adapter = resolve_native_arch(dict(cfg))
                if adapter is not None and adapter.can_load_config(dict(cfg)):
                    supports_metal = True
            except Exception:  # noqa: BLE001
                supports_metal = False
            if not supports_metal and arch == "dense":
                mtype = str(cfg.get("model_type", "")).lower()
                head_dim = int(cfg.get("head_dim", 128))
                supports_metal = (mtype == "qwen3") and (head_dim == 128)
        elif arch == "dense":
            low = model_ref.lower()
            supports_metal = ("qwen3-" in low or "qwen3_" in low) and ("qwen3.5" not in low)
        elif arch == "moe" and ("gemma-4-26b" in model_ref.lower() or "gemma4-26b" in model_ref.lower()):
            supports_metal = True

    # Estimate weight footprint in GiB for 48/64 GB hardware fit checks
    weights_gib: float | None = None
    low = model_ref.lower()
    canon_alias = _canonical_coresident_alias(model_ref)
    if canon_alias in KNOWN_CORESIDENT_MODELS:
        weights_gib = KNOWN_CORESIDENT_MODELS[canon_alias].q4_weights_gib
        if rec_bits >= 6:
            weights_gib = round(weights_gib * (6.5 / 4.5), 3)
    else:
        for alias, spec in KNOWN_CORESIDENT_MODELS.items():
            if alias in low:
                weights_gib = spec.q4_weights_gib
                if rec_bits >= 6:
                    weights_gib = round(weights_gib * (6.5 / 4.5), 3)
                break
    if weights_gib is None and params_b > 0.0:
        bpw = 6.5 if rec_bits >= 6 else 4.5
        weights_gib = round((params_b * 1e9 * bpw / 8.0) / (1024**3), 3)

    return ModelCapabilities(
        params_b=params_b,
        supports_native_metal=supports_metal,
        supports_prefix_cache=not is_http,
        supports_kv_branching=not is_http,
        default_tool_dialect=dialect,
        recommended_quant_bits=rec_bits,
        architecture=arch,
        weights_gib=weights_gib,
    )


def _canonical_coresident_alias(model_ref: str) -> str:
    low = model_ref.lower()
    for alias in KNOWN_CORESIDENT_MODELS:
        if alias in low:
            return alias
    if "gemma-4-26b" in low or "gemma4-26b" in low:
        return "gemma4-26b"
    if "qwen3-4b" in low:
        return "qwen3-4b"
    if "qwen3.5-2b" in low or "qwen35-2b" in low:
        return "qwen3.5-2b"
    if "qwen3-1.7b" in low:
        return "qwen3-1.7b"
    if "muse" in low and "30b" in low:
        return "muse-30b"
    if "loyal" in low:
        return "loyal-27b"
    return model_ref


# ---------------------------------------------------------------------------
# Pure-CPU Champion-Ready Local Checkpoint Discovery Helpers
# ---------------------------------------------------------------------------


def _is_ready_model_dir(path: Path) -> bool:
    """Return True iff `path` is a complete local model dir (`config.json` + `.safetensors`)."""
    if not path.is_dir() or not (path / "config.json").is_file():
        return False
    return any(path.glob("*.safetensors"))


def _is_ready_adapter_dir(path: Path) -> Path | None:
    """Return ready MLX adapter directory if `adapter_config.json` + `adapters.safetensors` exist."""
    for cand in (path, path / "mlx_adapter"):
        if (
            cand.is_dir()
            and (cand / "adapter_config.json").is_file()
            and (cand / "adapters.safetensors").is_file()
        ):
            return cand
    return None


def _discover_ready_fast_model(
    *,
    folded_root: Path = DEFAULT_POSTTRAIN_FOLDED_ROOT,
) -> str:
    """Auto-discover ready folded local fast checkpoint if present; else canonical HF ID."""
    for slug in (
        "qwen3-4b-unified-v4-4skill-q4",
        "qwen3-4b-unified-v4-3skill-q4",
        "qwen3-4b-cascade-budget-dapo-q4",
        "qwen3-4b-cascade-dapo-q4",
    ):
        cand = folded_root / slug
        if _is_ready_model_dir(cand):
            return str(cand)
    local_hf = resolve_local_model("Qwen/Qwen3-4B-Instruct-2507")
    if local_hf is not None and _is_ready_model_dir(local_hf):
        return str(local_hf)
    return "Qwen/Qwen3-4B-Instruct-2507"


def _discover_ready_strong_model(
    *,
    folded_root: Path = DEFAULT_POSTTRAIN_FOLDED_ROOT,
) -> str:
    """Auto-discover ready folded local flagship checkpoint if present; else cached/HF Gemma-4-26B."""
    for slug in (
        "gemma4-26b-unified-v4-q4",
        "gemma4-26b-unified-v4",
        "gemma-4-26b-unified-v4-q4",
    ):
        cand = folded_root / slug
        if _is_ready_model_dir(cand):
            return str(cand)
    local_hf = resolve_local_model("lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit")
    if local_hf is not None and _is_ready_model_dir(local_hf):
        return str(local_hf)
    return "lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit"


def _discover_ready_strong_adapter(
    *,
    unified_adapters_root: Path = DEFAULT_POSTTRAIN_UNIFIED_ADAPTERS_ROOT,
) -> str | None:
    for slug in ("gemma4-26b-unified-v4", "gemma4-26b-flagship-b", "gemma4-26b-attc-budget"):
        found = _is_ready_adapter_dir(unified_adapters_root / slug)
        if found is not None:
            return str(found)
    return None


def _discover_ready_qat_refiner_path(
    *,
    adaptive_ttc_root: Path = DEFAULT_ADAPTIVE_TTC_ROOT,
) -> str | None:
    candidates = (
        adaptive_ttc_root / "results" / "qat_pc_refine_v21_qwen3_4b.safetensors",
        adaptive_ttc_root / "artifacts" / "qat_pc_refine_v21_qwen3_4b.safetensors",
        Path.home() / ".cache" / "sg-infer" / "sidecars" / "qat_pc_refine_v21_qwen3_4b.safetensors",
    )
    for w_path in candidates:
        c_path = w_path.with_name("qat_pc_refine_v21_config.json")
        if w_path.is_file() and c_path.is_file():
            return str(w_path)
    return None


def _discover_ready_wiki_ssd_dir() -> str | None:
    candidates = (
        Path.home() / ".local" / "share" / "standard-gaussian" / "wiki_ssd",
        Path.home() / ".cache" / "sg-infer" / "wiki_ssd",
        DEFAULT_BREAKOUT_RESEARCH_ROOT / "breakout" / "wiki_ssd" / "bundle",
    )
    for d in candidates:
        if d.is_dir() and (d / "wiki_meta.json").is_file() and (d / "wiki_fts.sqlite").is_file():
            return str(d)
    return None


# ---------------------------------------------------------------------------
# Serializable AssistantStackConfig (JSON & YAML + Deployment Profiles)
# ---------------------------------------------------------------------------

DeploymentProfile = Literal["flagship_48gb", "flagship_64gb", "single_fast", "byo"]
SUPPORTED_DEPLOYMENT_PROFILES: tuple[DeploymentProfile, ...] = (
    "flagship_48gb",
    "flagship_64gb",
    "single_fast",
    "byo",
)


@dataclass
class AssistantStackConfig:
    """Declarative, JSON/YAML-serializable configuration for ``UnifiedAssistant``."""

    model: str = "Qwen/Qwen3-4B-Instruct-2507"
    strong_model: str | None = None
    engine_backend: str = "auto"  # "auto" | "sg_metal" | "mlx" | "openai_http" | "custom" | <plugin>
    adapter_path: str | None = None
    adapter_fuse_mode: Literal["bf16_fold_quant", "hotswap", "none"] = "hotswap"
    drafter_path: str | None = None
    kv_cache_mode: str = "kivi_q4"
    memory_backend: str = "auto"  # "auto" | "sg_context" | "builtin" | "none" | "custom" | <plugin>
    memory_dir: str | None = None
    global_user_db_path: str | None = None
    profile_md_path: str | None = None
    workspace_root: str = "."
    enable_cascade: bool = False
    enable_dynamic_tool_router: bool = True
    enable_branch_and_fold: bool = True
    mcp_servers: list[dict[str, Any]] = field(default_factory=list)
    tool_plugins: list[str] = field(default_factory=list)
    max_turns: int = 12
    max_tokens: int = 1024
    temperature: float = 0.0
    batch_size: int = 1
    context_tokens: int = 8192
    hardware_profile: Literal["m5_pro_48gb", "m5_pro_64gb", "auto"] = "auto"
    base_url: str | None = None
    api_key: str = "sg-infer-local"
    system_prompt: str | None = None
    cascade_backend: str = "auto"
    kv_policy_backend: str = "default"
    adapter_backend: str = "default"
    cascade_target_escalation_rate: float = 0.35
    cascade_enforce_rate_cap: bool = True
    profile: str | None = None
    enable_prefill_refiner: bool = False
    prefill_refiner_path: str | None = None
    prefill_refiner_backend: str = "auto"
    prefill_refiner_tau_e_ver: float | None = None
    prefill_refiner_relax_steps: int = 2
    enable_wiki_sidecar: bool = False
    wiki_ssd_index_dir: str | None = None
    wiki_sidecar_backend: str = "auto"
    wiki_tau_abstain: float = 0.60
    wiki_nprobe: int = 48
    wiki_cpu_threads: int = 2
    enable_web_tools: bool = False
    sleep_consolidation_objective: Literal["on_policy_kl_dapo", "on_policy_isdpo"] = (
        "on_policy_isdpo"
    )
    sleep_grad_checkpoint: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not str(self.model).strip():
            raise ValueError("AssistantStackConfig.model must be non-empty.")
        if self.strong_model is not None and not str(self.strong_model).strip():
            self.strong_model = None
        if self.drafter_path is not None and not str(self.drafter_path).strip():
            self.drafter_path = None
        if self.strong_model is not None:
            self.enable_cascade = True
        if self.prefill_refiner_path is not None and not str(self.prefill_refiner_path).strip():
            self.prefill_refiner_path = None
        if self.prefill_refiner_path is not None:
            self.enable_prefill_refiner = True
        if self.wiki_ssd_index_dir is not None and not str(self.wiki_ssd_index_dir).strip():
            self.wiki_ssd_index_dir = None
        if self.wiki_ssd_index_dir is not None:
            self.enable_wiki_sidecar = True
        if self.global_user_db_path is not None and not str(self.global_user_db_path).strip():
            self.global_user_db_path = None
        if self.profile_md_path is not None and not str(self.profile_md_path).strip():
            self.profile_md_path = None
        if self.adapter_fuse_mode not in ("bf16_fold_quant", "hotswap", "none"):
            raise ValueError(
                f"adapter_fuse_mode must be 'bf16_fold_quant', 'hotswap', or 'none'; "
                f"got {self.adapter_fuse_mode!r}"
            )
        if self.hardware_profile not in ("m5_pro_48gb", "m5_pro_64gb", "auto"):
            raise ValueError(
                f"hardware_profile must be 'm5_pro_48gb', 'm5_pro_64gb', or 'auto'; "
                f"got {self.hardware_profile!r}"
            )
        if self.max_turns < 1:
            raise ValueError(f"max_turns must be >= 1, got {self.max_turns}")
        if self.max_tokens < 1:
            raise ValueError(f"max_tokens must be >= 1, got {self.max_tokens}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")

    @classmethod
    def from_profile(
        cls,
        profile_name: DeploymentProfile,
        **overrides: Any,
    ) -> AssistantStackConfig:
        """Build a champion-ready ``AssistantStackConfig`` for a named deployment profile.

        Profiles:
        - ``flagship_48gb``: Full co-resident 48 GB Apple Silicon cascade (`RuntimeMemoryBridge`
          AMX `sq8`, `kivi_q4` with `B>1 -> q8` guard, ReFold branch-and-fold, `DynamicToolRouter`,
          on-policy I-SDPO sleep + `--grad-checkpoint`), auto-discovering ready local folded
          checkpoints ONLY if present on disk while accepting any user ``model=`` / ``strong_model=``.
        - ``flagship_64gb``: Full co-resident 64 GB Apple Silicon cascade with 64K default context.
        - ``single_fast``: Single fast model (auto-discovers ready folded Q4 fast checkpoint if present).
        - ``byo``: Clean neutral Bring-Your-Own-Model / Bring-Your-Own-Component template.
        """
        norm = str(profile_name).strip().lower()
        if norm not in SUPPORTED_DEPLOYMENT_PROFILES:
            raise ValueError(
                f"Unknown deployment profile {profile_name!r}; expected one of "
                f"{list(SUPPORTED_DEPLOYMENT_PROFILES)}"
            )

        folded_root = Path(
            overrides.pop("folded_models_root", DEFAULT_POSTTRAIN_FOLDED_ROOT)
        ).expanduser()
        unified_adapters_root = Path(
            overrides.pop("unified_adapters_root", DEFAULT_POSTTRAIN_UNIFIED_ADAPTERS_ROOT)
        ).expanduser()

        discovered_refiner = _discover_ready_qat_refiner_path()
        discovered_wiki = _discover_ready_wiki_ssd_dir()

        if norm in ("flagship_48gb", "flagship_64gb"):
            is_64 = norm == "flagship_64gb"
            fast_model = _discover_ready_fast_model(folded_root=folded_root)
            strong_model = _discover_ready_strong_model(folded_root=folded_root)
            strong_adapter = _discover_ready_strong_adapter(
                unified_adapters_root=unified_adapters_root
            )
            base: dict[str, Any] = {
                "profile": norm,
                "model": fast_model,
                "strong_model": strong_model,
                "engine_backend": "auto",
                "kv_cache_mode": "kivi_q4",
                "memory_backend": "auto",
                "enable_cascade": True,
                "enable_dynamic_tool_router": True,
                "enable_branch_and_fold": True,
                "hardware_profile": "m5_pro_64gb" if is_64 else "m5_pro_48gb",
                "context_tokens": 65536 if is_64 else 32768,
                "batch_size": 1,
                "cascade_target_escalation_rate": 0.35,
                "cascade_enforce_rate_cap": True,
                "enable_prefill_refiner": discovered_refiner is not None,
                "prefill_refiner_path": discovered_refiner,
                "enable_wiki_sidecar": discovered_wiki is not None,
                "wiki_ssd_index_dir": discovered_wiki,
                "sleep_consolidation_objective": "on_policy_isdpo",
                "sleep_grad_checkpoint": True,
                "extra": (
                    {"discovered_strong_adapter": strong_adapter}
                    if strong_adapter is not None
                    else {}
                ),
            }
        elif norm == "single_fast":
            fast_model = _discover_ready_fast_model(folded_root=folded_root)
            base = {
                "profile": "single_fast",
                "model": fast_model,
                "strong_model": None,
                "engine_backend": "auto",
                "kv_cache_mode": "kivi_q4",
                "memory_backend": "auto",
                "enable_cascade": False,
                "enable_dynamic_tool_router": True,
                "enable_branch_and_fold": True,
                "hardware_profile": "auto",
                "context_tokens": 16384,
                "batch_size": 1,
                "enable_prefill_refiner": discovered_refiner is not None,
                "prefill_refiner_path": discovered_refiner,
                "enable_wiki_sidecar": discovered_wiki is not None,
                "wiki_ssd_index_dir": discovered_wiki,
                "sleep_consolidation_objective": "on_policy_isdpo",
                "sleep_grad_checkpoint": True,
                "extra": {},
            }
        else:  # "byo"
            base = {
                "profile": "byo",
                "model": "Qwen/Qwen3-4B-Instruct-2507",
                "strong_model": None,
                "engine_backend": "auto",
                "kv_cache_mode": "kivi_q4",
                "memory_backend": "auto",
                "enable_cascade": False,
                "enable_dynamic_tool_router": True,
                "enable_branch_and_fold": True,
                "hardware_profile": "auto",
                "context_tokens": 8192,
                "batch_size": 1,
                "enable_prefill_refiner": False,
                "prefill_refiner_path": None,
                "enable_wiki_sidecar": False,
                "wiki_ssd_index_dir": None,
                "sleep_consolidation_objective": "on_policy_isdpo",
                "sleep_grad_checkpoint": False,
                "extra": {},
            }

        # Apply user overrides cleanly (user `--model` / `--strong-model` ALWAYS win!)
        if "strong_model" in overrides and overrides["strong_model"] is None:
            base["enable_cascade"] = bool(overrides.get("enable_cascade", False))
        extra_override = overrides.pop("extra", None)
        if isinstance(extra_override, Mapping):
            base["extra"] = {**base.get("extra", {}), **dict(extra_override)}
        base.update(overrides)
        return cls.from_dict(base)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AssistantStackConfig:
        if not isinstance(data, Mapping):
            raise TypeError(f"Expected mapping for AssistantStackConfig, got {type(data).__name__}")
        known_fields = set(cls.__dataclass_fields__.keys())
        kwargs: dict[str, Any] = {}
        extra: dict[str, Any] = dict(data.get("extra", {})) if isinstance(data.get("extra"), Mapping) else {}
        for k, v in data.items():
            if k == "extra":
                continue
            if k in known_fields:
                kwargs[k] = copy.deepcopy(v)
            else:
                extra[str(k)] = copy.deepcopy(v)
        kwargs["extra"] = extra
        return cls(**kwargs)

    def to_file(self, path: str | Path) -> Path:
        """Serialize configuration to ``.json`` or ``.yaml``/``.yml``."""
        target = Path(path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()
        suffix = target.suffix.lower()
        if suffix in (".yaml", ".yml"):
            if yaml is None:
                raise RuntimeError("PyYAML is required to write .yaml/.yml config files.")
            text = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
        else:
            text = json.dumps(payload, indent=2, sort_keys=False) + "\n"
        target.write_text(text, encoding="utf-8")
        return target

    @classmethod
    def from_file(cls, path: str | Path) -> AssistantStackConfig:
        """Load configuration from ``.json`` or ``.yaml``/``.yml``."""
        src = Path(path).expanduser()
        if not src.is_file():
            raise FileNotFoundError(f"AssistantStackConfig file not found: {src}")
        raw = src.read_text(encoding="utf-8")
        suffix = src.suffix.lower()
        if suffix in (".yaml", ".yml"):
            if yaml is None:
                raise RuntimeError("PyYAML is required to read .yaml/.yml config files.")
            parsed = yaml.safe_load(raw) or {}
        else:
            parsed = json.loads(raw)
        if not isinstance(parsed, Mapping):
            raise ValueError(f"Config file {src} must decode to a JSON/YAML object.")
        return cls.from_dict(parsed)


# ---------------------------------------------------------------------------
# Built-in Memory Providers (BuiltInMemoryProvider, SGContextMemoryProvider, Null)
# ---------------------------------------------------------------------------


def _pure_numpy_gelu(x: np.ndarray) -> np.ndarray:
    """Zero-scipy exact FP32 GELU (`max_abs_err < 1.5e-7` vs `scipy.special.erf`)."""
    xf = np.asarray(x, dtype=np.float32)
    z = xf * np.float32(0.7071067811865476)
    sign = np.sign(z)
    az = np.abs(z)
    t = np.float32(1.0) / (np.float32(1.0) + np.float32(0.3275911) * az)
    poly = (
        (
            (
                (np.float32(1.061405429) * t - np.float32(1.453152027)) * t
                + np.float32(1.421413741)
            )
            * t
            - np.float32(0.284496736)
        )
        * t
        + np.float32(0.254829592)
    ) * t
    erf_z = sign * (np.float32(1.0) - poly * np.exp(-(az * az)))
    return np.float32(0.5) * xf * (np.float32(1.0) + erf_z)


def _patch_numpy_embedder_gelu_if_no_scipy(embedder: Any) -> None:
    """Attach pure-NumPy FP32 GELU on `LocalAMXEmbedder(backend='numpy')` when scipy is absent."""
    if str(getattr(embedder, "backend", "")).lower() != "numpy":
        return
    if not hasattr(embedder, "_np_gelu"):
        return
    try:
        import scipy.special  # noqa: F401
    except ImportError:
        embedder._np_gelu = _pure_numpy_gelu


def _tokenize_lexical(text: str) -> list[str]:
    return [t for t in _LEXICAL_TOK_RE.findall(text.lower()) if len(t) >= 2]


def _l3_rule_tokens(text: str) -> set[str]:
    raw = re.findall(r"[a-z0-9_]+", text.lower())
    filtered = {t for t in raw if t not in _L3_JACCARD_STOPWORDS and (len(t) >= 2 or t.isdigit())}
    return filtered if filtered else set(raw)


def _l3_rule_jaccard(a: str, b: str) -> float:
    ta, tb = _l3_rule_tokens(a), _l3_rule_tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / float(len(ta | tb))


def _render_deduped_l3_playbook(
    procedures: Sequence[Mapping[str, Any]],
    *,
    archetype: str | None = None,
    max_bullets: int = 5,
    jaccard_threshold: float = 0.55,
) -> str:
    """Render Jaccard >= 0.55 deduped L3 procedural playbook capped at `<= max_bullets` / archetype."""
    cap = max(1, int(max_bullets))
    arch_filter = archetype.strip().lower() if archetype and archetype.strip() else None
    bullets_by_arch: dict[str, int] = {}
    seen: list[tuple[str, str]] = []
    lines: list[str] = ["[L3 VERIFIED PROCEDURAL PLAYBOOK]"]
    kept_any = False

    for proc in procedures:
        if not bool(proc.get("verified", True)):
            continue
        title = str(proc.get("title", "")).strip() or "procedure"
        err_sig = str(proc.get("error_signature", "")).strip()
        trigger = str(proc.get("trigger", "")).strip()
        arch_key = str(proc.get("archetype") or err_sig or title).strip().lower() or "general"
        if arch_filter is not None and (
            arch_filter not in arch_key
            and arch_filter not in title.lower()
            and arch_filter not in trigger.lower()
            and arch_filter not in err_sig.lower()
        ):
            continue
        used = bullets_by_arch.get(arch_key, 0)
        if used >= cap:
            continue

        steps = [str(s).strip() for s in (proc.get("steps") or ()) if str(s).strip()]
        quirk = str(proc.get("cli_quirks", "")).strip()
        if quirk:
            steps.append(f"CLI quirk: {quirk}")
        if not steps:
            steps = [trigger or title]

        chosen: list[str] = []
        for step in steps:
            if used + len(chosen) >= cap:
                break
            fp = " ".join(re.findall(r"[a-z0-9_./:-]+", step.lower()))
            if not fp:
                continue
            is_dup = False
            for prev_raw, prev_fp in seen:
                if (
                    fp == prev_fp
                    or (len(fp) >= 12 and fp in prev_fp)
                    or (len(prev_fp) >= 12 and prev_fp in fp)
                    or _l3_rule_jaccard(step, prev_raw) >= jaccard_threshold
                ):
                    is_dup = True
                    break
            if is_dup:
                continue
            chosen.append(step)
            seen.append((step, fp))

        if not chosen:
            continue
        kept_any = True
        header = f"- {title}" + (f" ({err_sig})" if err_sig else "")
        lines.append(header)
        for st in chosen:
            lines.append(f"  * {st}")
        bullets_by_arch[arch_key] = used + len(chosen)

    return "\n".join(lines) if kept_any else ""


def _compute_flagship_b_turn_budget(
    *,
    context_tokens: int,
    batch_size: int = 1,
    concurrent_apps_gib: float = 10.0,
    hardware_profile: str = "m5_pro_48gb",
    headroom_gib: float | None = None,
    pressure_level: str = "normal",
    is_batched_reasoning: bool = False,
    model_weights_gib: float = _FLAGSHIP_B_WEIGHTS_GIB,
    bridge: Any | None = None,
) -> dict[str, Any]:
    """Compute per-turn context budget incorporating the Flagship B `17.65 GiB` Heavy
    `B=4 -> B=1` + `turboquant_fixed` unified-memory pressure rule and `B > 1 => q8` floor.
    """
    req_batch = max(1, int(batch_size))
    ctx = max(512, int(context_tokens))
    is_64 = "64" in str(hardware_profile).lower()
    total_ram_gib = 64.0 if is_64 else 48.0
    metal_ws_gib = 48.0 if is_64 else 37.44
    os_gib = 7.0
    fixed_overhead_gib = 2.5  # prefix cache + scratch + AMX embedder + SQLite store
    # Estimate Q8 batched KV footprint (~0.45 GiB per beam at 32K for Flagship B 5F+25S)
    est_kv_per_beam_gib = 0.45 * (ctx / 32768.0)

    if headroom_gib is None:
        base_ram_hr = total_ram_gib - (
            float(model_weights_gib) + os_gib + fixed_overhead_gib + float(concurrent_apps_gib)
        )
        base_metal_hr = metal_ws_gib - (float(model_weights_gib) + fixed_overhead_gib)
        raw_headroom_gib = min(base_ram_hr, base_metal_hr)
    else:
        raw_headroom_gib = float(headroom_gib)

    headroom_at_req_batch = raw_headroom_gib - (req_batch * est_kv_per_beam_gib)
    pressure = str(pressure_level or "normal").strip().lower()

    # Flagship B (17.65 GiB) Heavy app load / tight headroom rule:
    # When B > 1 cannot maintain >= 2.0 GiB safety headroom (e.g. 48 GB + 16 GiB Heavy apps),
    # clamp B=4 -> B=1 and shift single-user KV to `turboquant_fixed` (~3.5x KV savings)!
    heavy_pressure_clamp = (
        req_batch > 1
        and (
            headroom_at_req_batch < 3.5
            or pressure in ("warn", "critical")
            or (not is_64 and float(concurrent_apps_gib) >= 15.0 and float(model_weights_gib) >= 15.0)
        )
    )
    if heavy_pressure_clamp:
        eff_batch = 1
        eff_batched_reasoning = False
        eff_headroom = min(max(raw_headroom_gib - est_kv_per_beam_gib, 1.5), 3.5)
        batch_clamp_reason = (
            f"flagship_b_heavy_pressure_b{req_batch}_to_b1"
            f"(weights={model_weights_gib:.2f}GiB,apps={concurrent_apps_gib:.1f}GiB)"
        )
    else:
        eff_batch = req_batch
        eff_batched_reasoning = bool(is_batched_reasoning)
        eff_headroom = max(0.5, headroom_at_req_batch)
        batch_clamp_reason = ""

    if bridge is not None:
        rec = bridge.recommend_turn_budget(
            ctx,
            headroom_gib=eff_headroom,
            pressure_level=pressure,
            batch_size=eff_batch,
            is_batched_reasoning=eff_batched_reasoning,
        )
        rt_kv = str(rec.runtime_kv_mode)
        if heavy_pressure_clamp and eff_batch == 1 and rt_kv != "turboquant_fixed":
            rt_kv = "turboquant_fixed"
        return {
            "requested_batch_size": req_batch,
            "effective_batch_size": eff_batch,
            "batch_clamped": eff_batch < req_batch,
            "runtime_kv_mode": rt_kv,
            "kv_floor_enforced": rec.kv_floor_enforced,
            "degradation_tier": int(rec.allocation.policy.tier),
            "prefill_chunk_size": int(rec.prefill_chunk_size),
            "max_prefix_cache_gib": float(rec.max_prefix_cache_gib),
            "effective_headroom_gib": round(eff_headroom, 3),
            "concurrent_apps_gib": float(concurrent_apps_gib),
            "model_weights_gib": float(model_weights_gib),
            "hardware_profile": str(hardware_profile),
            "slots": dict(rec.allocation.slots),
            "reason": batch_clamp_reason or str(rec.allocation.policy.reason),
        }

    # Pure built-in fallback mirroring DynamicContextAllocator tiers + B>1 => q8 floor
    enforce_q8 = eff_batch > 1 or eff_batched_reasoning
    if enforce_q8:
        kv_mode = "q8"
        kv_floor: str | None = "q8"
        tier = 3 if (pressure in ("warn", "critical") or eff_headroom < 2.0) else (
            2 if eff_headroom < 4.0 else (1 if eff_headroom < 8.0 else 0)
        )
        chunk = 512
        max_pfx = {0: 1.5, 1: 0.75, 2: 0.25, 3: 0.0}[tier]
    else:
        kv_floor = None
        if heavy_pressure_clamp or eff_headroom < 4.0 or pressure in ("warn", "critical"):
            tier = 3 if (pressure == "critical" or eff_headroom < 2.0) else 2
            kv_mode = "kivi_q2" if (pressure == "critical" and not heavy_pressure_clamp) else "turboquant_fixed"
            chunk = 256 if tier == 2 else 128
            max_pfx = 0.75 if tier == 2 else 0.25
        elif eff_headroom < 8.0:
            tier = 1
            kv_mode = "kivi_q4"
            chunk = 512
            max_pfx = 1.5
        else:
            tier = 0
            kv_mode = "kivi_q4"
            chunk = 1024
            max_pfx = 4.0

    scale = {0: 1.0, 1: 0.85, 2: 0.70, 3: 0.50}[tier]
    eff_budget = max(512, int(round(ctx * scale)))
    slots = {
        "L0_pinned": int(eff_budget * 0.10),
        "generation_reserve": int(eff_budget * 0.15),
        "recent_turns": int(eff_budget * 0.30),
        "retrieved_evidence": int(eff_budget * 0.20),
        "L2_semantic_mem": int(eff_budget * 0.10),
        "compacted_history": int(eff_budget * 0.10),
        "L3_procedures": eff_budget - int(eff_budget * 0.95),
    }
    return {
        "requested_batch_size": req_batch,
        "effective_batch_size": eff_batch,
        "batch_clamped": eff_batch < req_batch,
        "runtime_kv_mode": kv_mode,
        "kv_floor_enforced": kv_floor,
        "degradation_tier": tier,
        "prefill_chunk_size": chunk,
        "max_prefix_cache_gib": max_pfx,
        "effective_headroom_gib": round(eff_headroom, 3),
        "concurrent_apps_gib": float(concurrent_apps_gib),
        "model_weights_gib": float(model_weights_gib),
        "hardware_profile": str(hardware_profile),
        "slots": slots,
        "reason": batch_clamp_reason or f"headroom={eff_headroom:.2f}GiB,tier={tier}",
    }


def _evaluate_memory_escalation(
    query: str,
    *,
    fast_answer: str = "",
    epistemic_confidence: float | None = None,
    trust_conflicts: int = 0,
    folded_subtasks: int = 0,
    unverified_write_blocks: int = 0,
    epistemic_confidence_threshold: float = 0.60,
) -> tuple[bool, str]:
    """Deterministic `EXP-CM-12` asymmetric cascade escalation rule."""
    reasons: list[str] = []
    ans_upper = str(fast_answer or "").upper()
    clean_abstain = any(tok in ans_upper for tok in _ABSTAIN_MARKERS)

    if (
        epistemic_confidence is not None
        and float(epistemic_confidence) < float(epistemic_confidence_threshold)
        and not clean_abstain
    ):
        reasons.append("epistemic_low_confidence")
    if int(trust_conflicts) > 0:
        reasons.append("trust_gap_conflict")
    q_low = str(query or "").lower()
    is_multi_doc = any(hint in q_low for hint in _MULTI_DOC_HINTS)
    if int(folded_subtasks) >= 2 or (int(folded_subtasks) >= 1 and is_multi_doc):
        reasons.append("folded_multi_doc_synthesis")
    if int(unverified_write_blocks) > 0:
        reasons.append("evimem_write_blocked")

    return (len(reasons) > 0), (",".join(reasons) if reasons else "ok")


def _lexical_bm25_rank(
    query: str,
    blocks: Sequence[ProvenanceBlock],
    *,
    top_k: int,
) -> list[ProvenanceBlock]:
    """Sub-millisecond pure-CPU Okapi BM25 ranking over ``ProvenanceBlock``s."""
    if not blocks or top_k <= 0:
        return []
    q_terms = list(dict.fromkeys(_tokenize_lexical(query)))
    if not q_terms:
        ordered = sorted(
            blocks,
            key=lambda b: (int(b.trust_tier), float(b.timestamp)),
            reverse=True,
        )
        return ordered[:top_k]

    doc_tokens: list[list[str]] = []
    df: Counter[str] = Counter()
    for blk in blocks:
        combined = " ".join(
            p for p in (blk.entity_key or "", blk.fact_key or "", blk.value or "", blk.content) if p
        )
        toks = _tokenize_lexical(combined)
        doc_tokens.append(toks)
        for t in set(toks):
            df[t] += 1

    n_docs = len(blocks)
    avgdl = sum(len(d) for d in doc_tokens) / max(n_docs, 1)
    k1 = 1.5
    b_param = 0.75

    scored: list[tuple[float, int, float, ProvenanceBlock]] = []
    for blk, toks in zip(blocks, doc_tokens):
        tf = Counter(toks)
        dl = len(toks) or 1
        score = 0.0
        for qt in q_terms:
            freq = tf.get(qt, 0)
            if freq <= 0:
                continue
            idf = math.log(1.0 + (n_docs - df[qt] + 0.5) / (df[qt] + 0.5))
            denom = freq + k1 * (1.0 - b_param + b_param * (dl / max(avgdl, 1.0)))
            score += idf * ((freq * (k1 + 1.0)) / denom)
        # Boost exact key substring match
        if blk.fact_key and blk.fact_key.lower() in query.lower():
            score += 2.0
        if score > 0.0:
            scored.append((score, int(blk.trust_tier), float(blk.timestamp), blk))

    scored.sort(key=lambda item: (-item[0], -item[1], -item[2]))
    return [item[3] for item in scored[:top_k]]


class BuiltInMemoryProvider:
    """Built-in ``MemoryProvider`` wrapping ``MemorySkillStore`` + ``EviMemWriteGate``
    + ``resolve_provenance_conflicts`` + frozen session-start L0 snapshot.
    """

    def __init__(
        self,
        root_dir: str | Path,
        *,
        max_memory_chars: int = 8000,
        max_user_chars: int = 4000,
        enable_session_search: bool = True,
        write_gate: EviMemWriteGate | None = None,
    ) -> None:
        self.root_dir = Path(root_dir).expanduser().resolve()
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.write_gate = write_gate or EviMemWriteGate()
        search_db = (self.root_dir / "sessions.sqlite") if enable_session_search else None
        self.store = MemorySkillStore(
            root_dir=self.root_dir,
            max_memory_chars=max_memory_chars,
            max_user_chars=max_user_chars,
            enforce_evimem_gate=True,
            write_gate=self.write_gate,
            skills_dir=self.root_dir / "skills",
            search_db_path=search_db,
        )
        self._facts_path = self.root_dir / "verified_facts.json"
        self._procedures_path = self.root_dir / "l3_procedures.json"
        self._lock = threading.RLock()
        self._facts: list[ProvenanceBlock] = self._load_facts_disk()
        self._procedures: list[dict[str, Any]] = self._load_procedures_disk()
        self._frozen_l0_snapshot: str | None = None
        self._frozen_l0_sha256: str = ""

    def _load_procedures_disk(self) -> list[dict[str, Any]]:
        if not self._procedures_path.is_file():
            return []
        try:
            raw = json.loads(self._procedures_path.read_text(encoding="utf-8"))
            return [dict(item) for item in raw if isinstance(item, Mapping)] if isinstance(raw, list) else []
        except Exception:  # noqa: BLE001
            return []

    def _save_procedures_disk(self) -> None:
        self._procedures_path.write_text(
            json.dumps(self._procedures, indent=2) + "\n", encoding="utf-8"
        )

    def _load_facts_disk(self) -> list[ProvenanceBlock]:
        if not self._facts_path.is_file():
            return []
        try:
            raw = json.loads(self._facts_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return []
        if not isinstance(raw, list):
            return []
        loaded: list[ProvenanceBlock] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            try:
                loaded.append(
                    ProvenanceBlock(
                        content=str(item.get("content", "")),
                        trust_tier=TrustTier(int(item.get("trust_tier", TrustTier.VERIFIED_L2_FACT))),
                        source=str(item.get("source", "MEMORY.md")),
                        fact_key=item.get("fact_key"),
                        entity_key=item.get("entity_key"),
                        value=item.get("value"),
                        timestamp=float(item.get("timestamp", 0.0)),
                        evidence_ref=str(item.get("evidence_ref", "")),
                    )
                )
            except Exception:  # noqa: BLE001
                continue
        return loaded

    def _save_facts_disk(self) -> None:
        payload = [
            {
                "content": blk.content,
                "trust_tier": int(blk.trust_tier),
                "source": blk.source,
                "fact_key": blk.fact_key,
                "entity_key": blk.entity_key,
                "value": blk.value,
                "timestamp": blk.timestamp,
                "evidence_ref": blk.evidence_ref,
            }
            for blk in self._facts
        ]
        self._facts_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def set_l0_profile(self, text: str) -> None:
        """Persist bounded L0 profile text to ``USER.md`` (never mutates an active frozen snapshot)."""
        with self._lock:
            self.store.write_user(text)

    def snapshot_l0_profile(self) -> str:
        """Capture and freeze the session-start L0 snapshot ONCE for immutable Block 0."""
        with self._lock:
            if self._frozen_l0_snapshot is None:
                snap = self.store.capture_snapshot()
                self._frozen_l0_snapshot = snap.rendered
                self._frozen_l0_sha256 = snap.sha256
            return self._frozen_l0_snapshot

    def write_fact(
        self,
        key: str,
        value: str,
        *,
        evidence_source: EvidenceSource | str,
        evidence_ref: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> WriteGateDecision:
        """Persist a verified L2 fact strictly gated by ``EviMemWriteGate``."""
        meta = dict(metadata or {})
        entity_key = str(meta["entity_key"]).strip() if meta.get("entity_key") else None
        category = str(meta["category"]).strip() if meta.get("category") else None
        target_raw = str(meta.get("target", "memory")).strip().lower()
        target: Literal["memory", "user"] = "user" if target_raw == "user" else "memory"

        clean_key = str(key).strip()
        clean_val = " ".join(str(value).strip().splitlines()).strip()
        entry_text = f"{clean_key} = {clean_val}" if clean_key else clean_val

        with self._lock:
            try:
                res = self.store.write_verified_fact(
                    entry_text,
                    evidence_source=evidence_source,
                    evidence_ref=evidence_ref,
                    target=target,
                    category=category,
                    fact_key=clean_key or None,
                    entity_key=entity_key,
                )
            except MemoryBudgetError as exc:
                return WriteGateDecision(
                    allowed=False,
                    reason=f"Memory budget exceeded: {exc}",
                    evidence_source=EviMemWriteGate._coerce_source(evidence_source),
                    evidence_ref=(evidence_ref or "").strip(),
                    fact_key=clean_key or None,
                )

            if not res.allowed:
                return res.decision

            ts = float(meta["timestamp"]) if "timestamp" in meta else time.time()
            block = ProvenanceBlock(
                content=entry_text,
                trust_tier=TrustTier.VERIFIED_L2_FACT,
                source=f"builtin:{self.store.memory_path.name}",
                fact_key=clean_key or None,
                entity_key=entity_key,
                value=clean_val,
                timestamp=ts,
                evidence_ref=(evidence_ref or "").strip(),
            )
            self._facts.append(block)
            self._facts, _ = resolve_provenance_conflicts(self._facts)
            self._save_facts_disk()
            return res.decision

    def recall(
        self,
        query: str,
        *,
        top_k: int = 6,
        min_trust: TrustTier = TrustTier.L1_EPISODIC_NOTE,
    ) -> list[ProvenanceBlock]:
        """Recall verified L2 facts and optional L1 episodic notes ranked by pure-CPU BM25."""
        with self._lock:
            candidates: list[ProvenanceBlock] = list(self._facts)

            # Include any unindexed MEMORY.md lines written outside write_fact()
            indexed_contents = {b.content for b in candidates}
            raw_mem = self.store.read_memory()
            for line in raw_mem.splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                body = stripped[2:].strip() if stripped.startswith("- ") else stripped
                if body in indexed_contents:
                    continue
                tier = TrustTier.VERIFIED_L2_FACT if "[ev:" in body else TrustTier.L1_EPISODIC_NOTE
                candidates.append(
                    ProvenanceBlock(
                        content=body,
                        trust_tier=tier,
                        source="builtin:MEMORY.md",
                        timestamp=0.0,
                    )
                )

            # Include optional FTS5 past-session hits when L1 notes are requested
            if self.store.search_index is not None and min_trust <= TrustTier.L1_EPISODIC_NOTE:
                try:
                    hits = self.store.search_index.search(query, limit=max(1, top_k))
                except Exception:  # noqa: BLE001
                    hits = []
                for hit in hits:
                    candidates.append(
                        ProvenanceBlock(
                            content=hit.content,
                            trust_tier=TrustTier.L1_EPISODIC_NOTE,
                            source=f"builtin:session:{hit.session_id}#t{hit.turn_index}",
                            timestamp=hit.created_at,
                        )
                    )

        filtered = [blk for blk in candidates if blk.trust_tier >= min_trust]
        resolved, _ = resolve_provenance_conflicts(filtered)
        return _lexical_bm25_rank(query, resolved, top_k=top_k)

    def resolve_conflicts(
        self,
        blocks: Sequence[ProvenanceBlock],
    ) -> tuple[list[ProvenanceBlock], list[ConflictResolution]]:
        return resolve_provenance_conflicts(blocks)

    def add_procedure(
        self,
        *,
        title: str,
        trigger: str,
        steps: Sequence[str],
        error_signature: str = "",
        cli_quirks: str = "",
        verified: bool = True,
        archetype: str | None = None,
    ) -> dict[str, Any]:
        """Persist a verified L3 procedural rule for Jaccard-deduped playbook rendering."""
        rec = {
            "procedure_id": f"proc-{uuid.uuid4().hex[:10]}",
            "title": str(title).strip(),
            "trigger": str(trigger).strip(),
            "steps": [str(s).strip() for s in steps if str(s).strip()],
            "error_signature": str(error_signature).strip(),
            "cli_quirks": str(cli_quirks).strip(),
            "verified": bool(verified),
            "archetype": str(archetype or error_signature or title).strip().lower(),
        }
        with self._lock:
            self._procedures.append(rec)
            self._save_procedures_disk()
        return rec

    def render_procedural_playbook(
        self,
        archetype: str | None = None,
        *,
        max_bullets: int = 5,
    ) -> str:
        """Render Jaccard >= 0.55 deduped L3 procedural playbook capped at `<= max_bullets`/archetype."""
        with self._lock:
            return _render_deduped_l3_playbook(
                self._procedures,
                archetype=archetype,
                max_bullets=max_bullets,
            )

    def retract_fact(
        self,
        fact_id_or_key: str,
        *,
        reason: str = "user_retracted",
    ) -> bool:
        """Atomically retract a semantic fact by key or evidence reference."""
        del reason
        target = str(fact_id_or_key).strip().lower()
        if not target:
            return False
        with self._lock:
            kept: list[ProvenanceBlock] = []
            removed = 0
            for blk in self._facts:
                fk = (blk.fact_key or "").strip().lower()
                ek = (blk.entity_key or "").strip().lower()
                qual = f"{ek}.{fk}" if ek and fk else fk
                qual2 = f"{ek}::{fk}" if ek and fk else fk
                ref = (blk.evidence_ref or "").strip().lower()
                if target in (fk, qual, qual2, ref):
                    removed += 1
                    continue
                kept.append(blk)
            if removed == 0:
                return False
            self._facts = kept
            self._save_facts_disk()
            # Scrub matching lines from MEMORY.md so recall() cannot resurrect retracted lines
            raw_mem = self.store.read_memory()
            if raw_mem:
                new_lines = [ln for ln in raw_mem.splitlines() if target not in ln.lower()]
                self.store.memory_path.write_text(
                    ("\n".join(new_lines) + "\n") if new_lines else "",
                    encoding="utf-8",
                )
            return True

    def forget_entity(
        self,
        entity: str,
        *,
        reason: str = "user_forget_request",
    ) -> dict[str, Any]:
        """Atomically delete all traces of ``entity`` across L0, L1, and L2 stores."""
        del reason
        target = str(entity).strip()
        if not target:
            return {"l0_removed": 0, "l1_scrubbed": 0, "l2_retracted": 0}
        t_low = target.lower()
        l0_removed = 0
        l1_scrubbed = 0
        l2_retracted = 0

        with self._lock:
            # 1. Scrub L0 USER.md
            raw_user = self.store.read_user()
            if raw_user and t_low in raw_user.lower():
                kept_u = [ln for ln in raw_user.splitlines() if t_low not in ln.lower()]
                l0_removed = len(raw_user.splitlines()) - len(kept_u)
                self.store.user_path.write_text(
                    ("\n".join(kept_u) + "\n") if kept_u else "",
                    encoding="utf-8",
                )

            # 2. Scrub L2 facts + MEMORY.md
            kept_facts: list[ProvenanceBlock] = []
            for blk in self._facts:
                hay = " ".join(
                    p for p in (blk.entity_key or "", blk.fact_key or "", blk.value or "", blk.content)
                ).lower()
                if t_low in hay:
                    l2_retracted += 1
                    continue
                kept_facts.append(blk)
            self._facts = kept_facts
            self._save_facts_disk()

            raw_mem = self.store.read_memory()
            if raw_mem and t_low in raw_mem.lower():
                kept_m = [ln for ln in raw_mem.splitlines() if t_low not in ln.lower()]
                self.store.memory_path.write_text(
                    ("\n".join(kept_m) + "\n") if kept_m else "",
                    encoding="utf-8",
                )

            # 3. Scrub L1 session FTS5 index if enabled
            if self.store.search_index is not None:
                try:
                    conn = self.store.search_index._conn
                    cur = conn.execute(
                        "DELETE FROM session_turns WHERE lower(content) LIKE ?",
                        (f"%{t_low}%",),
                    )
                    l1_scrubbed = max(0, int(cur.rowcount))
                    conn.commit()
                except Exception:  # noqa: BLE001
                    pass

        return {
            "l0_removed": l0_removed,
            "l1_scrubbed": l1_scrubbed,
            "l2_retracted": l2_retracted,
        }

    def resolve_live_evidence(
        self,
        live_blocks: Sequence[ProvenanceBlock | Mapping[str, Any]],
        recalled_blocks: Sequence[ProvenanceBlock] | None = None,
        *,
        auto_supersede: bool = True,
    ) -> tuple[list[ProvenanceBlock], list[ConflictResolution]]:
        """Resolve live tool blocks against recalled L2 blocks and optionally supersede stale L2."""
        live_parsed: list[ProvenanceBlock] = []
        for item in live_blocks:
            if isinstance(item, ProvenanceBlock):
                live_parsed.append(item)
            elif isinstance(item, Mapping):
                fk = str(item.get("fact_key") or item.get("predicate") or "").strip() or None
                ek = str(item.get("entity_key") or item.get("subject") or "").strip() or None
                val = str(item.get("value", ""))
                live_parsed.append(
                    ProvenanceBlock(
                        content=str(item.get("content") or f"{fk or 'fact'} = {val}"),
                        trust_tier=TrustTier.LIVE_TOOL_OUTPUT,
                        source=str(item.get("source") or item.get("tool_name") or "live_tool"),
                        fact_key=fk,
                        entity_key=ek,
                        value=val,
                        timestamp=float(item.get("timestamp") or time.time()),
                        evidence_ref=str(item.get("evidence_ref") or "live_tool"),
                    )
                )

        with self._lock:
            base_recalled = list(recalled_blocks) if recalled_blocks is not None else list(self._facts)
            resolved, conflicts = resolve_provenance_conflicts(base_recalled + live_parsed)
            if auto_supersede and live_parsed:
                # Auto-supersede contradicted L2 facts in local store so future recalls stay fresh
                l2_updates = [
                    ProvenanceBlock(
                        content=f"{blk.fact_key} = {blk.value}" if blk.fact_key else blk.content,
                        trust_tier=TrustTier.VERIFIED_L2_FACT,
                        source=f"supersede:{blk.source}",
                        fact_key=blk.fact_key,
                        entity_key=blk.entity_key,
                        value=blk.value,
                        timestamp=max(blk.timestamp, time.time()),
                        evidence_ref=blk.evidence_ref or "live_tool_supersede",
                    )
                    for blk in live_parsed
                    if blk.fact_key
                ]
                if l2_updates:
                    self._facts, _ = resolve_provenance_conflicts(self._facts + l2_updates)
                    self._save_facts_disk()
                    # Also rewrite MEMORY.md with fresh active facts so unindexed line scan stays clean
                    lines = [f"- {b.content} [ev:VERIFIED_TOOL_OUTPUT ref={b.evidence_ref}]" for b in self._facts]
                    self.store.memory_path.write_text(
                        ("\n".join(lines) + "\n") if lines else "",
                        encoding="utf-8",
                    )
            return resolved, conflicts

    def recommend_turn_budget(
        self,
        *,
        context_tokens: int,
        batch_size: int = 1,
        concurrent_apps_gib: float = 10.0,
        hardware_profile: str = "m5_pro_48gb",
        headroom_gib: float | None = None,
        pressure_level: str = "normal",
        is_batched_reasoning: bool = False,
        model_weights_gib: float = _FLAGSHIP_B_WEIGHTS_GIB,
    ) -> dict[str, Any]:
        return _compute_flagship_b_turn_budget(
            context_tokens=context_tokens,
            batch_size=batch_size,
            concurrent_apps_gib=concurrent_apps_gib,
            hardware_profile=hardware_profile,
            headroom_gib=headroom_gib,
            pressure_level=pressure_level,
            is_batched_reasoning=is_batched_reasoning,
            model_weights_gib=model_weights_gib,
            bridge=None,
        )

    def should_escalate_turn(
        self,
        query: str,
        *,
        fast_answer: str = "",
        epistemic_confidence: float | None = None,
        trust_conflicts: int = 0,
        folded_subtasks: int = 0,
        unverified_write_blocks: int = 0,
    ) -> tuple[bool, str]:
        return _evaluate_memory_escalation(
            query,
            fast_answer=fast_answer,
            epistemic_confidence=epistemic_confidence,
            trust_conflicts=trust_conflicts,
            folded_subtasks=folded_subtasks,
            unverified_write_blocks=unverified_write_blocks,
        )

    def observe_turn(
        self,
        user_text: str,
        assistant_text: str = "",
        *,
        session_id: str = "default",
        tool_trace: str = "",
        project_hint: bool = False,
    ) -> dict[str, Any]:
        del user_text, assistant_text, tool_trace, project_hint
        return {
            "session_id": session_id,
            "episode_ids": [],
            "events": [],
            "blocked_signals": [],
            "latency_ms": 0.0,
        }

    def consolidate_session(
        self,
        session_id: str,
        *,
        generate_fn: Any = None,
        sync_markdown: bool = True,
    ) -> dict[str, Any]:
        del generate_fn, sync_markdown
        return {
            "session_id": session_id,
            "episodes_scanned": 0,
            "llm_signals_extracted": 0,
            "llm_signals_rejected_ungrounded": 0,
            "events": [],
            "l0_promoted_keys": [],
            "l0_demoted_keys": [],
            "profile_md_path": None,
        }

    def recall_federated_raw(
        self,
        query: str,
        *,
        top_k: int = 6,
        include_overridden: bool = False,
    ) -> list[dict[str, Any]]:
        del include_overridden
        if top_k <= 0:
            return []
        blocks = self.recall(query, top_k=top_k, min_trust=TrustTier.VERIFIED_L2_FACT)
        return [
            {
                "fact_id": blk.evidence_ref or blk.canonical_key or "",
                "scope": "project_workspace",
                "subject": blk.entity_key or "workspace",
                "predicate": blk.fact_key or "fact",
                "value": blk.effective_value,
                "text": blk.content,
                "score": 1.0,
                "valid_from": float(blk.timestamp),
                "overridden": False,
            }
            for blk in blocks
        ]

    def recall_federated(
        self,
        query: str,
        *,
        top_k: int = 6,
        include_overridden: bool = False,
    ) -> list[ProvenanceBlock]:
        del include_overridden
        if top_k <= 0:
            return []
        return self.recall(query, top_k=top_k, min_trust=TrustTier.VERIFIED_L2_FACT)

    def undo_event(self, event_id: str) -> bool:
        del event_id
        return False

    def recent_memory_events(self, limit: int = 20) -> list[dict[str, Any]]:
        del limit
        return []

    def export_profile_markdown(self, path: str | Path | None = None) -> str:
        with self._lock:
            raw = self.store.read_user().strip()
            md = f"# User Profile\n\n{raw}\n" if raw else "# User Profile\n"
            if path is not None:
                out = Path(path).expanduser()
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(md, encoding="utf-8")
            return md

    def sync_from_markdown(self, md_text_or_path: str | Path) -> dict[str, int]:
        del md_text_or_path
        return {"added": 0, "updated": 0, "retracted": 0, "unchanged": 0}

    def profile_summary(self) -> dict[str, Any]:
        with self._lock:
            snap = self.snapshot_l0_profile()
            return {
                "backend": "builtin",
                "global_db_path": None,
                "project_db_path": str(self.root_dir),
                "global_active_facts": 0,
                "project_active_facts": len(self._facts),
                "l0_pinned_count": len(
                    [ln for ln in self.store.read_user().splitlines() if ln.strip()]
                ),
                "l0_estimated_tokens": max(1, (len(snap) + 3) // 4) if snap else 0,
                "l0_snapshot_sha256": self._frozen_l0_sha256,
                "events_recorded": 0,
            }

    def refresh_l0_snapshot(self) -> str:
        """Refresh the frozen L0 Block-0 snapshot strictly at a session boundary."""
        with self._lock:
            self._frozen_l0_snapshot = None
            self._frozen_l0_sha256 = ""
            return self.snapshot_l0_profile()

    def unfold_trace(
        self,
        handle_or_ref_id: str,
        *,
        line_query: str | None = None,
        max_tokens: int = 1024,
    ) -> dict[str, Any]:
        del line_query, max_tokens
        return {
            "handle": str(handle_or_ref_id),
            "found": False,
            "content": "",
            "turns": [],
        }

    def pin_file_span(
        self,
        path: str,
        start_line: int,
        end_line: int,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return {
            "pinned": False,
            "path": str(path),
            "start_line": int(start_line),
            "end_line": int(end_line),
            "reason": "unsupported_in_builtin_memory",
            "metadata": dict(kwargs),
        }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "backend": "builtin",
                "root_dir": str(self.root_dir),
                "l2_facts_count": len(self._facts),
                "l3_procedures_count": len(self._procedures),
                "l0_frozen": self._frozen_l0_snapshot is not None,
                "l0_snapshot_sha256": self._frozen_l0_sha256,
                "evimem_gate": self.write_gate.stats(),
                "budget": self.store.budget_status(),
            }

    def close(self) -> None:
        self.store.close()


class SGContextMemoryProvider:
    """``MemoryProvider`` bridging ``/path/to/spruce/research/context_memory/sg_context`` via
    ``RuntimeMemoryBridge`` + ``load_metal_safe_embedder()`` (`backend="numpy"` Apple Accelerate
    AMX, `MRR=0.972`, `mlx_imported=False`, `sq8` quantized vectors — strictly zero `mx.cpu`
    or CoreML ANE).

    Exposes first-class zero-leak forgetting (`forget_entity`, `retract_fact`), Jaccard `>= 0.55`
    deduped L3 playbooks capped at `<= 5` bullets/archetype (`render_procedural_playbook`),
    runtime live-tool auto-superseding (`resolve_live_evidence`), Flagship B dynamic turn
    budgeting (`recommend_turn_budget`), `EXP-CM-12` escalation advising (`should_escalate_turn`),
    and reversible ReFold branch handles (`open_fold_branch` / `fold_branch` / `unfold_branch`).

    Gracefully falls back to ``BuiltInMemoryProvider`` when ``sg_context`` or local encoder files
    are unavailable (and ``fallback_to_builtin=True``).
    """

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        sg_context_root: str | Path = DEFAULT_SG_CONTEXT_ROOT,
        fallback_to_builtin: bool = True,
        fallback_dir: str | Path | None = None,
        write_gate: EviMemWriteGate | None = None,
        embedder: Any | None = None,
        quant_mode: str = "sq8",
        require_neural_embedder: bool = False,
        global_user_db_path: str | Path | None = None,
        profile_md_path: str | Path | None = None,
        repo_root: str | Path | None = None,
    ) -> None:
        self.sg_context_root = Path(sg_context_root).expanduser()
        self.db_path = str(db_path)
        self.quant_mode = str(quant_mode or "sq8")
        self.global_user_db_path: str | None = _resolve_global_user_db_path(global_user_db_path)
        self.profile_md_path: str | None = _resolve_profile_md_path(
            profile_md_path, resolved_global_db=self.global_user_db_path
        )

        self.repo_root: str | None = (
            str(Path(repo_root).expanduser().resolve())
            if repo_root is not None and str(repo_root).strip()
            else None
        )
        self.write_gate = write_gate or EviMemWriteGate()
        self._lock = threading.RLock()
        self._bridge: Any | None = None
        self._store: Any | None = None
        self._fallback: BuiltInMemoryProvider | None = None
        self.degraded_to_builtin: bool = False
        self.import_error: str | None = None
        self.last_fact_id: str | None = None
        self._frozen_l0_snapshot: str | None = None
        self._frozen_l0_sha256: str = ""

        bridge_cls, loader_fn, err = self._lazy_import_sg_context(self.sg_context_root)
        if bridge_cls is not None and loader_fn is not None:
            try:
                resolved_embedder = (
                    embedder
                    if embedder is not None
                    else loader_fn(allow_fallback=not bool(require_neural_embedder))
                )
                # Enforce zero mx.cpu / CoreML ANE invariant
                emb_backend = str(getattr(resolved_embedder, "backend", "unknown")).lower()
                if emb_backend in ("mlx", "mlx_cpu", "ane", "coreml"):
                    raise RuntimeError(
                        f"Forbidden embedder backend {emb_backend!r}: must use Accelerate AMX numpy."
                    )
                _patch_numpy_embedder_gelu_if_no_scipy(resolved_embedder)
                bridge_kwargs: dict[str, Any] = {
                    "db_path": self.db_path,
                    "embedder": resolved_embedder,
                    "quant_mode": self.quant_mode,
                }
                try:
                    sig_target = (
                        bridge_cls.__init__ if isinstance(bridge_cls, type) else bridge_cls
                    )
                    init_params = inspect.signature(sig_target).parameters
                    accepts_var_kw = any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in init_params.values()
                    )
                except (TypeError, ValueError):
                    init_params = {}
                    accepts_var_kw = False

                optional_kwargs: dict[str, Any] = {}
                if self.global_user_db_path is not None:
                    optional_kwargs["global_user_db_path"] = self.global_user_db_path
                if self.profile_md_path is not None:
                    optional_kwargs["profile_md_path"] = self.profile_md_path
                if self.repo_root is not None:
                    optional_kwargs["repo_root"] = self.repo_root

                for opt_key, opt_val in optional_kwargs.items():
                    if accepts_var_kw or opt_key in init_params:
                        bridge_kwargs[opt_key] = opt_val

                self._bridge = bridge_cls(**bridge_kwargs)
                self._store = self._bridge.store
            except Exception as exc:  # noqa: BLE001
                err = f"{type(exc).__name__}: {exc}"
                self._bridge = None
                self._store = None

        if self._bridge is None:
            self.import_error = err
            if not fallback_to_builtin:
                raise ImportError(
                    f"sg_context RuntimeMemoryBridge unavailable at {self.sg_context_root}: {err}"
                )
            fb_dir = (
                Path(fallback_dir).expanduser()
                if fallback_dir is not None
                else (
                    Path(self.db_path).expanduser().parent / "builtin_fallback"
                    if self.db_path != ":memory:"
                    else Path.cwd() / ".sg_assistant" / "memory_fallback"
                )
            )
            self._fallback = BuiltInMemoryProvider(
                root_dir=fb_dir,
                write_gate=self.write_gate,
            )
            self.degraded_to_builtin = True

    @staticmethod
    def _lazy_import_sg_context(
        sg_context_root: Path,
    ) -> tuple[type[Any] | None, Any | None, str | None]:
        root_str = str(sg_context_root.resolve()) if sg_context_root.exists() else None
        added = False
        if root_str and root_str not in sys.path:
            sys.path.insert(0, root_str)
            added = True
        try:
            from sg_context.retrieval.embedder import load_metal_safe_embedder
            from sg_context.runtime_bridge import RuntimeMemoryBridge

            return RuntimeMemoryBridge, load_metal_safe_embedder, None
        except Exception as exc:  # noqa: BLE001
            if added and root_str in sys.path:
                sys.path.remove(root_str)
            return None, None, f"{type(exc).__name__}: {exc}"

    @classmethod
    def is_available(cls, sg_context_root: str | Path = DEFAULT_SG_CONTEXT_ROOT) -> bool:
        root = Path(sg_context_root).expanduser()
        bridge_cls, _, _ = cls._lazy_import_sg_context(root)
        return bridge_cls is not None

    @staticmethod
    def _split_key(key: str, metadata: Mapping[str, Any] | None) -> tuple[str, str]:
        meta = metadata or {}
        if meta.get("entity_key"):
            return str(meta["entity_key"]).strip(), str(key).strip()
        clean = str(key).strip()
        for sep in ("::", ".", ":"):
            if sep in clean:
                lhs, rhs = clean.split(sep, 1)
                if lhs.strip() and rhs.strip():
                    return lhs.strip(), rhs.strip()
        return "workspace", clean or "fact"

    def _provenance_tier_for_source(self, source: EvidenceSource | None) -> int:
        if source in (EvidenceSource.VERIFIED_TOOL_OUTPUT, EvidenceSource.VERIFIED_TEST_PASS):
            return 50  # ProvenanceTier.LIVE_TOOL_VERIFIED
        if source == EvidenceSource.EXPLICIT_USER_STATEMENT:
            return 40  # ProvenanceTier.ACTIVE_USER_TURN
        return 10  # ProvenanceTier.UNVERIFIED_MODEL_INFERENCE

    def set_l0_pinned(self, key: str, value: str) -> None:
        """Persist a bounded L0 pinned fact (for next session's prefix snapshot)."""
        with self._lock:
            if self._fallback is not None:
                self._fallback.set_l0_profile(f"- {key}: {value}")
                return
            assert self._bridge is not None
            self._bridge.set_l0_pinned(key, value)

    def snapshot_l0_profile(self) -> str:
        with self._lock:
            if self._fallback is not None:
                return self._fallback.snapshot_l0_profile()
            if self._frozen_l0_snapshot is None:
                assert self._bridge is not None
                self._frozen_l0_snapshot = str(self._bridge.snapshot_l0_profile())
                self._frozen_l0_sha256 = str(self._bridge.l0_snapshot_sha256)
            return self._frozen_l0_snapshot

    def refresh_l0_snapshot(self) -> str:
        """Refresh the frozen L0 Block-0 snapshot strictly at a session boundary (never mid-chat)."""
        with self._lock:
            self._frozen_l0_snapshot = None
            self._frozen_l0_sha256 = ""
            if self._fallback is not None:
                snap = self._fallback.refresh_l0_snapshot()
                self._frozen_l0_snapshot = snap
                self._frozen_l0_sha256 = self._fallback._frozen_l0_sha256
                return snap
            assert self._bridge is not None
            if hasattr(self._bridge, "refresh_l0_snapshot"):
                self._frozen_l0_snapshot = str(self._bridge.refresh_l0_snapshot())
            else:
                if hasattr(self._bridge, "_frozen_l0_rendered"):
                    self._bridge._frozen_l0_rendered = None
                self._frozen_l0_snapshot = str(self._bridge.snapshot_l0_profile())
            self._frozen_l0_sha256 = str(getattr(self._bridge, "l0_snapshot_sha256", ""))
            return self._frozen_l0_snapshot

    @staticmethod
    def _federated_hits_to_blocks(hits: Sequence[Any]) -> list[ProvenanceBlock]:
        """Convert `FederatedFactHit`s to `ProvenanceBlock`s preserving `PROJECT_WORKSPACE > GLOBAL_USER`."""
        if not hits:
            return []
        max_global_ts = max(
            (
                float(h.fact.valid_from)
                for h in hits
                if str(h.scope.value if hasattr(h.scope, "value") else h.scope)
                != "project_workspace"
            ),
            default=0.0,
        )
        blocks: list[ProvenanceBlock] = []
        for hit in hits:
            fact = hit.fact
            scope_val = str(hit.scope.value if hasattr(hit.scope, "value") else hit.scope)
            is_project = scope_val == "project_workspace"
            source = "sg_context:project_l2" if is_project else "sg_context:global_l2"
            entity_key = None if fact.subject == "workspace" else fact.subject
            raw_ts = float(fact.valid_from)
            # Keep both project and global L2 at VERIFIED_L2_FACT so LIVE_TOOL_OUTPUT and
            # ACTIVE_USER_TURN still win, while boosting project timestamp so PROJECT_WORKSPACE
            # deterministically overrides GLOBAL_USER under resolve_provenance_conflicts().
            eff_ts = max(raw_ts + 1e6, max_global_ts + 1.0) if is_project else raw_ts
            blocks.append(
                ProvenanceBlock(
                    content=fact.text,
                    trust_tier=TrustTier.VERIFIED_L2_FACT,
                    source=source,
                    fact_key=fact.predicate,
                    entity_key=entity_key,
                    value=fact.obj,
                    timestamp=eff_ts,
                    evidence_ref=str(fact.source_episode_id),
                    stale_superseded=bool(getattr(hit, "overridden_by_project", False)),
                )
            )
        return blocks

    def observe_turn(
        self,
        user_text: str,
        assistant_text: str = "",
        *,
        session_id: str = "default",
        tool_trace: str = "",
        project_hint: bool = False,
    ) -> Any:
        """Passively ingest a chat turn into L1/L2 + next-session L0 (never mutates active Block 0)."""
        with self._lock:
            if self._fallback is not None:
                return self._fallback.observe_turn(
                    user_text,
                    assistant_text,
                    session_id=session_id,
                    tool_trace=tool_trace,
                    project_hint=project_hint,
                )
            if self._bridge is not None and hasattr(self._bridge, "observe_turn"):
                return self._bridge.observe_turn(
                    user_text,
                    assistant_text,
                    session_id=session_id,
                    tool_trace=tool_trace,
                    project_hint=project_hint,
                )
            return {
                "session_id": session_id,
                "episode_ids": [],
                "events": [],
                "blocked_signals": [],
                "latency_ms": 0.0,
            }

    def consolidate_session(
        self,
        session_id: str,
        *,
        generate_fn: Any = None,
        sync_markdown: bool = True,
    ) -> Any:
        """Run end-of-session profile consolidation and optional USER_PROFILE.md sync."""
        with self._lock:
            if self._fallback is not None:
                return self._fallback.consolidate_session(
                    session_id,
                    generate_fn=generate_fn,
                    sync_markdown=sync_markdown,
                )
            if self._bridge is not None and hasattr(self._bridge, "consolidate_session"):
                return self._bridge.consolidate_session(
                    session_id,
                    generate_fn=generate_fn,
                    sync_markdown=sync_markdown,
                )
            return {
                "session_id": session_id,
                "episodes_scanned": 0,
                "llm_signals_extracted": 0,
                "llm_signals_rejected_ungrounded": 0,
                "events": [],
                "l0_promoted_keys": [],
                "l0_demoted_keys": [],
                "profile_md_path": None,
            }

    def recall_federated_raw(
        self,
        query: str,
        *,
        top_k: int = 6,
        include_overridden: bool = False,
    ) -> list[dict[str, Any]]:
        """Recall raw federated fact dicts across Project and Global User memory."""
        if top_k <= 0:
            return []
        with self._lock:
            if self._fallback is not None:
                return self._fallback.recall_federated_raw(
                    query, top_k=top_k, include_overridden=include_overridden
                )
            assert self._bridge is not None
            if hasattr(self._bridge, "recall_federated"):
                hits = self._bridge.recall_federated(
                    query,
                    top_k=max(1, int(top_k)),
                    include_overridden=bool(include_overridden),
                )
                return [
                    {
                        "fact_id": str(hit.fact.fact_id),
                        "scope": str(
                            hit.scope.value if hasattr(hit.scope, "value") else hit.scope
                        ),
                        "subject": str(hit.fact.subject),
                        "predicate": str(hit.fact.predicate),
                        "value": str(hit.fact.obj),
                        "text": str(hit.fact.text),
                        "score": float(hit.score),
                        "valid_from": float(hit.fact.valid_from),
                        "overridden": bool(getattr(hit, "overridden_by_project", False)),
                    }
                    for hit in hits
                ]
            rec = self._bridge.recall(
                query,
                top_k=max(1, int(top_k)),
                include_episodes=False,
                include_procedures=False,
            )
            fallback_scope = (
                "project_workspace" if self.global_user_db_path is not None else "global_user"
            )
            return [
                {
                    "fact_id": str(fact.fact_id),
                    "scope": fallback_scope,
                    "subject": str(fact.subject),
                    "predicate": str(fact.predicate),
                    "value": str(fact.obj),
                    "text": str(fact.text),
                    "score": float(score),
                    "valid_from": float(fact.valid_from),
                    "overridden": False,
                }
                for fact, score in rec.l2_facts
            ]

    def recall_federated(
        self,
        query: str,
        *,
        top_k: int = 6,
        include_overridden: bool = False,
    ) -> list[ProvenanceBlock]:
        """Recall federated facts as `ProvenanceBlock`s (`PROJECT_WORKSPACE > GLOBAL_USER`)."""
        if top_k <= 0:
            return []
        with self._lock:
            if self._fallback is not None:
                return self._fallback.recall_federated(
                    query, top_k=top_k, include_overridden=include_overridden
                )
            assert self._bridge is not None
            if hasattr(self._bridge, "recall_federated"):
                hits = self._bridge.recall_federated(
                    query,
                    top_k=max(1, int(top_k)),
                    include_overridden=bool(include_overridden),
                )
                blocks = self._federated_hits_to_blocks(hits)
                if include_overridden:
                    return blocks[:top_k]
                resolved, _ = resolve_provenance_conflicts(blocks)
                return resolved[:top_k]
            return self.recall(query, top_k=top_k, min_trust=TrustTier.VERIFIED_L2_FACT)

    def undo_event(self, event_id: str) -> bool:
        """Reverse a reversible profile `MemoryEvent` by `event_id`."""
        with self._lock:
            if self._fallback is not None:
                return self._fallback.undo_event(event_id)
            if self._bridge is not None and hasattr(self._bridge, "undo_event"):
                return bool(self._bridge.undo_event(event_id))
            return False

    def recent_memory_events(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return recent profile `MemoryEvent` records as serializable dicts (newest first)."""
        with self._lock:
            if self._fallback is not None:
                return self._fallback.recent_memory_events(limit=limit)
            if self._bridge is None or not hasattr(self._bridge, "recent_memory_events"):
                return []
            events = self._bridge.recent_memory_events(limit=max(1, int(limit)))
            out: list[dict[str, Any]] = []
            for ev in events:
                if isinstance(ev, Mapping):
                    out.append(dict(ev))
                elif hasattr(ev, "to_dict") and callable(ev.to_dict):
                    out.append(dict(ev.to_dict()))
                else:
                    out.append({"event": str(ev)})
            return out

    def export_profile_markdown(self, path: str | Path | None = None) -> str:
        """Render (and optionally write) human-readable `USER_PROFILE.md`."""
        with self._lock:
            if self._fallback is not None:
                return self._fallback.export_profile_markdown(path=path)
            if self._bridge is not None and hasattr(self._bridge, "export_profile_markdown"):
                resolved_path = Path(path).expanduser() if path is not None else None
                return str(self._bridge.export_profile_markdown(path=resolved_path))
            return ""

    def sync_from_markdown(self, md_text_or_path: str | Path) -> dict[str, int]:
        """Synchronize edits from `USER_PROFILE.md` text or file path back into L0 & L2."""
        with self._lock:
            if self._fallback is not None:
                return self._fallback.sync_from_markdown(md_text_or_path)
            if self._bridge is not None and hasattr(self._bridge, "sync_from_markdown"):
                arg: str | Path = md_text_or_path
                if isinstance(md_text_or_path, Path):
                    arg = md_text_or_path.expanduser()
                elif isinstance(md_text_or_path, str) and "\n" not in md_text_or_path:
                    expanded = Path(md_text_or_path).expanduser()
                    if expanded.is_file():
                        arg = expanded
                return dict(self._bridge.sync_from_markdown(arg))
            return {"added": 0, "updated": 0, "retracted": 0, "unchanged": 0}

    def profile_summary(self) -> dict[str, Any]:
        """Return compact user-profile telemetry across global & project scopes."""
        with self._lock:
            if self._fallback is not None:
                return self._fallback.profile_summary()
            if self._bridge is not None and hasattr(self._bridge, "profile_summary"):
                return dict(self._bridge.profile_summary())
            return {
                "global_active_facts": 0,
                "project_active_facts": 0,
                "l0_pinned_count": 0,
                "events_recorded": 0,
            }

    def unfold_trace(
        self,
        handle_or_ref_id: str,
        *,
        line_query: str | None = None,
        max_tokens: int = 1024,
    ) -> Any:
        """Re-expand a folded trace/branch handle via `CodingReFoldSession` or ReFold archive."""
        with self._lock:
            if self._fallback is not None:
                return self._fallback.unfold_trace(
                    handle_or_ref_id,
                    line_query=line_query,
                    max_tokens=max_tokens,
                )
            if self._bridge is None:
                raise KeyError(
                    f"RuntimeMemoryBridge inactive; cannot unfold {handle_or_ref_id!r}"
                )
            if hasattr(self._bridge, "unfold_trace"):
                try:
                    return self._bridge.unfold_trace(
                        handle_or_ref_id,
                        line_query=line_query,
                        max_tokens=max_tokens,
                    )
                except KeyError:
                    return self.unfold_branch(handle_or_ref_id)
            return self.unfold_branch(handle_or_ref_id)

    def pin_file_span(
        self,
        path: str,
        start_line: int,
        end_line: int,
        **kwargs: Any,
    ) -> Any:
        """Pin an active file line span inside the W=1024 sliding-window tail."""
        with self._lock:
            if self._fallback is not None:
                return self._fallback.pin_file_span(path, start_line, end_line, **kwargs)
            if self._bridge is not None and hasattr(self._bridge, "pin_file_span"):
                return self._bridge.pin_file_span(path, start_line, end_line, **kwargs)
            return None

    def write_fact(
        self,
        key: str,
        value: str,
        *,
        evidence_source: EvidenceSource | str,
        evidence_ref: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> WriteGateDecision:
        """Enforce ``EviMemWriteGate`` + ``RuntimeMemoryBridge.write_fact`` unconditionally."""
        with self._lock:
            if self._fallback is not None:
                return self._fallback.write_fact(
                    key,
                    value,
                    evidence_source=evidence_source,
                    evidence_ref=evidence_ref,
                    metadata=metadata,
                )

            decision = self.write_gate.evaluate(
                evidence_source=evidence_source,
                evidence_ref=evidence_ref,
                content=value,
                fact_key=key,
            )
            if not decision.allowed:
                return decision

            assert self._bridge is not None
            subject, predicate = self._split_key(key, metadata)
            clean_val = " ".join(str(value).strip().splitlines()).strip()
            src_name = decision.evidence_source.name if decision.evidence_source else "VERIFIED"
            ref = (evidence_ref or "").strip()
            meta = metadata or {}
            valid_from = float(meta["timestamp"]) if "timestamp" in meta else None
            tier = self._provenance_tier_for_source(decision.evidence_source)

            wdec = self._bridge.write_fact(
                subject=subject,
                predicate=predicate,
                value=clean_val,
                source_tier=tier,
                verifier_passed=True,
                evidence_ref=ref,
                tool_name=str(meta.get("tool_name") or src_name.lower()),
                evidence_span=str(meta.get("evidence_span") or ""),
                confidence=float(meta.get("confidence", 0.98)),
                timestamp=valid_from,
            )
            self.last_fact_id = getattr(wdec, "fact_id", None)
            if not getattr(wdec, "admitted", False):
                return WriteGateDecision(
                    allowed=False,
                    reason=f"Blocked by RuntimeMemoryBridge write gate: {getattr(wdec, 'reason', 'rejected')}",
                    evidence_source=decision.evidence_source,
                    evidence_ref=ref,
                    fact_key=key,
                )
            return decision

    def recall(
        self,
        query: str,
        *,
        top_k: int = 6,
        min_trust: TrustTier = TrustTier.L1_EPISODIC_NOTE,
    ) -> list[ProvenanceBlock]:
        if top_k <= 0:
            return []
        with self._lock:
            if self._fallback is not None:
                return self._fallback.recall(query, top_k=top_k, min_trust=min_trust)

            assert self._bridge is not None
            include_l1 = min_trust <= TrustTier.L1_EPISODIC_NOTE
            blocks: list[ProvenanceBlock] = []

            if hasattr(self._bridge, "recall_federated"):
                if min_trust <= TrustTier.VERIFIED_L2_FACT:
                    fed_hits = self._bridge.recall_federated(
                        query,
                        top_k=max(1, top_k * 2),
                        include_overridden=False,
                    )
                    blocks.extend(self._federated_hits_to_blocks(fed_hits))

                if include_l1:
                    rec = self._bridge.recall(
                        query,
                        top_k=max(1, top_k * 2),
                        include_episodes=True,
                        include_procedures=False,
                    )
                    for ep in rec.l1_episodes:
                        blocks.append(
                            ProvenanceBlock(
                                content=ep.content,
                                trust_tier=TrustTier.L1_EPISODIC_NOTE,
                                source=f"sg_context:l1:{ep.session_id}",
                                timestamp=float(ep.created_at),
                                evidence_ref=str(ep.episode_id),
                            )
                        )
            else:
                rec = self._bridge.recall(
                    query,
                    top_k=max(1, top_k * 2),
                    include_episodes=include_l1,
                    include_procedures=False,
                )

                if min_trust <= TrustTier.VERIFIED_L2_FACT:
                    for fact, _score in rec.l2_facts:
                        entity_key = None if fact.subject == "workspace" else fact.subject
                        blocks.append(
                            ProvenanceBlock(
                                content=fact.text,
                                trust_tier=TrustTier.VERIFIED_L2_FACT,
                                source="sg_context:l2",
                                fact_key=fact.predicate,
                                entity_key=entity_key,
                                value=fact.obj,
                                timestamp=float(fact.valid_from),
                                evidence_ref=str(fact.source_episode_id),
                            )
                        )

                if include_l1:
                    for ep in rec.l1_episodes:
                        blocks.append(
                            ProvenanceBlock(
                                content=ep.content,
                                trust_tier=TrustTier.L1_EPISODIC_NOTE,
                                source=f"sg_context:l1:{ep.session_id}",
                                timestamp=float(ep.created_at),
                                evidence_ref=str(ep.episode_id),
                            )
                        )

        filtered = [b for b in blocks if b.trust_tier >= min_trust]
        resolved, _ = resolve_provenance_conflicts(filtered)
        return resolved[:top_k]

    def resolve_conflicts(
        self,
        blocks: Sequence[ProvenanceBlock],
    ) -> tuple[list[ProvenanceBlock], list[ConflictResolution]]:
        return resolve_provenance_conflicts(blocks)

    def forget_entity(
        self,
        entity: str,
        *,
        reason: str = "user_forget_request",
    ) -> dict[str, Any]:
        """Atomic zero-leak deletion across L0, L1, L2, FTS5, and compacted `sq8` vectors."""
        with self._lock:
            if self._fallback is not None:
                return self._fallback.forget_entity(entity, reason=reason)
            if self._bridge is not None and hasattr(self._bridge, "forget_entity"):
                return dict(self._bridge.forget_entity(entity, reason=reason))
            return {"l0_removed": 0, "l1_scrubbed": 0, "l2_retracted": 0}

    def retract_fact(
        self,
        fact_id_or_key: str,
        *,
        reason: str = "user_retracted",
    ) -> bool:
        """Atomically tombstone a semantic fact by exact `fact_id` OR canonical key."""
        target = str(fact_id_or_key).strip()
        if not target:
            return False
        with self._lock:
            if self._fallback is not None:
                return self._fallback.retract_fact(target, reason=reason)
            assert self._bridge is not None
            if self._bridge.retract_fact(target, reason=reason):
                return True
            # Fallback: match by human-readable key (`subject.predicate`, `subject::predicate`, or `predicate`)
            subj, pred = self._split_key(target, None)
            matches = self._bridge.store.query_facts(subject=subj, predicate=pred)
            if not matches:
                t_low = target.lower()
                matches = [
                    f
                    for f in self._bridge.store.query_facts()
                    if f.predicate.lower() == t_low
                    or f"{f.subject}.{f.predicate}".lower() == t_low
                    or f"{f.subject}::{f.predicate}".lower() == t_low
                ]
            retracted_any = False
            for f in matches:
                if self._bridge.retract_fact(f.fact_id, reason=reason):
                    retracted_any = True
            return retracted_any

    def add_procedure(
        self,
        *,
        title: str,
        trigger: str,
        steps: Sequence[str],
        error_signature: str = "",
        cli_quirks: str = "",
        verified: bool = True,
    ) -> Any:
        """Register a verified L3 procedure inside `RuntimeMemoryBridge`."""
        with self._lock:
            if self._fallback is not None:
                return self._fallback.add_procedure(
                    title=title,
                    trigger=trigger,
                    steps=steps,
                    error_signature=error_signature,
                    cli_quirks=cli_quirks,
                    verified=verified,
                )
            assert self._bridge is not None
            return self._bridge.add_procedure(
                title=title,
                trigger=trigger,
                steps=steps,
                error_signature=error_signature,
                cli_quirks=cli_quirks,
                verified=verified,
            )

    def render_procedural_playbook(
        self,
        archetype: str | None = None,
        *,
        max_bullets: int = 5,
        query: str | None = None,
        error_signature: str | None = None,
    ) -> str:
        """Render Jaccard `>= 0.55` deduped L3 procedural playbook capped at `<= 5` bullets/archetype."""
        cap = max(1, int(max_bullets))
        with self._lock:
            if self._fallback is not None:
                return self._fallback.render_procedural_playbook(
                    archetype=archetype, max_bullets=cap
                )
            assert self._bridge is not None
            eff_query = str(query if query is not None else (archetype or "")).strip()
            eff_err = error_signature
            playbook, _procs = self._bridge.store.render_procedural_playbook(
                eff_query,
                error_signature=eff_err,
                top_k=max(16, cap * 4),
                max_bullets_per_archetype=cap,
                max_total_bullets=cap if (archetype and archetype.strip()) else max(12, cap * 3),
                jaccard_threshold=0.55,
                verified_only=True,
            )
            return str(playbook)

    def _normalize_live_block(
        self,
        item: ProvenanceBlock | Mapping[str, Any],
    ) -> tuple[ProvenanceBlock, dict[str, Any]]:
        if isinstance(item, ProvenanceBlock):
            raw_key = item.fact_key or "fact"
            subj, pred = self._split_key(raw_key, {"entity_key": item.entity_key})
            norm_ek = None if subj == "workspace" else subj
            val = item.value if item.value is not None else item.content
            norm_blk = ProvenanceBlock(
                content=item.content,
                trust_tier=item.trust_tier,
                source=item.source,
                fact_key=pred,
                entity_key=norm_ek,
                value=val,
                timestamp=item.timestamp if item.timestamp > 0 else time.time(),
                evidence_ref=item.evidence_ref,
            )
            obs = {
                "subject": subj,
                "predicate": pred,
                "value": val,
                "tool_name": item.source or "live_tool",
                "timestamp": norm_blk.timestamp,
                "tier": 50 if item.trust_tier >= TrustTier.LIVE_TOOL_OUTPUT else 40,
                "raw_output": item.content,
            }
            return norm_blk, obs

        raw_subj = str(item.get("subject") or item.get("entity_key") or "").strip()
        raw_pred = str(item.get("predicate") or item.get("fact_key") or "fact").strip()
        if raw_subj:
            subj, pred = raw_subj, raw_pred
        else:
            subj, pred = self._split_key(raw_pred, None)
        val = str(item.get("value", item.get("obj", "")))
        tool_name = str(item.get("tool_name") or item.get("source") or "live_tool")
        ts = float(item.get("timestamp") or time.time())
        norm_ek = None if subj == "workspace" else subj
        norm_blk = ProvenanceBlock(
            content=str(item.get("content") or f"{subj}.{pred} = {val}"),
            trust_tier=TrustTier.LIVE_TOOL_OUTPUT,
            source=tool_name,
            fact_key=pred,
            entity_key=norm_ek,
            value=val,
            timestamp=ts,
            evidence_ref=str(item.get("evidence_ref") or f"live_tool:{tool_name}"),
        )
        obs = {
            "subject": subj,
            "predicate": pred,
            "value": val,
            "tool_name": tool_name,
            "timestamp": ts,
            "tier": int(item.get("tier", 50)),
            "raw_output": str(item.get("raw_output") or norm_blk.content),
        }
        return norm_blk, obs

    def resolve_live_evidence(
        self,
        live_blocks: Sequence[ProvenanceBlock | Mapping[str, Any]],
        recalled_blocks: Sequence[ProvenanceBlock] | None = None,
        *,
        auto_supersede: bool = True,
    ) -> tuple[list[ProvenanceBlock], list[ConflictResolution]]:
        """Resolve live tool outputs against stored L2 facts and auto-supersede stale SQLite rows."""
        with self._lock:
            if self._fallback is not None:
                return self._fallback.resolve_live_evidence(
                    live_blocks,
                    recalled_blocks,
                    auto_supersede=auto_supersede,
                )

            assert self._bridge is not None
            norm_live_blocks: list[ProvenanceBlock] = []
            live_obs: list[dict[str, Any]] = []
            for item in live_blocks:
                blk, obs = self._normalize_live_block(item)
                norm_live_blocks.append(blk)
                live_obs.append(obs)

            bridge_res = (
                self._bridge.resolve_live_evidence(live_obs, auto_supersede=auto_supersede)
                if live_obs
                else None
            )

            # Normalize recalled_blocks keys consistently so resolve_provenance_conflicts matches!
            norm_recalled: list[ProvenanceBlock] = []
            for rblk in recalled_blocks or ():
                if rblk.fact_key and rblk.entity_key is None and any(
                    sep in rblk.fact_key for sep in ("::", ".", ":")
                ):
                    r_subj, r_pred = self._split_key(rblk.fact_key, None)
                    norm_recalled.append(
                        ProvenanceBlock(
                            content=rblk.content,
                            trust_tier=rblk.trust_tier,
                            source=rblk.source,
                            fact_key=r_pred,
                            entity_key=None if r_subj == "workspace" else r_subj,
                            value=rblk.value,
                            timestamp=rblk.timestamp,
                            evidence_ref=rblk.evidence_ref,
                        )
                    )
                else:
                    norm_recalled.append(rblk)

            resolved, conflicts = resolve_provenance_conflicts(norm_recalled + norm_live_blocks)

            # Include any SQLite-level auto-superseded conflicts even when recalled_blocks was empty
            if bridge_res is not None and bridge_res.conflicts:
                seen_keys = {c.key.lower() for c in conflicts}
                for tc in bridge_res.conflicts:
                    ckey = tc.predicate if tc.subject == "workspace" else f"{tc.subject}::{tc.predicate}"
                    if ckey.lower() not in seen_keys and tc.predicate.lower() not in seen_keys:
                        conflicts.append(
                            ConflictResolution(
                                key=ckey,
                                winning_tier=TrustTier.LIVE_TOOL_OUTPUT,
                                winning_value=tc.authoritative_value,
                                winning_source=tc.tool_name,
                                superseded_tier=TrustTier.VERIFIED_L2_FACT,
                                superseded_value=tc.stale_value,
                                superseded_source="sg_context:l2",
                                reason=(
                                    f"LIVE_TOOL_VERIFIED ({tc.tool_name}) superseded stale L2 "
                                    f"(auto_superseded={tc.auto_superseded})"
                                ),
                                stale_superseded=True,
                            )
                        )
                        seen_keys.add(ckey.lower())

            return resolved, conflicts

    def recommend_turn_budget(
        self,
        *,
        context_tokens: int,
        batch_size: int = 1,
        concurrent_apps_gib: float = 10.0,
        hardware_profile: str = "m5_pro_48gb",
        headroom_gib: float | None = None,
        pressure_level: str = "normal",
        is_batched_reasoning: bool = False,
        model_weights_gib: float = _FLAGSHIP_B_WEIGHTS_GIB,
    ) -> dict[str, Any]:
        """Compute 7-slot token budget + Flagship B `17.65 GiB` Heavy `B=4 -> B=1` + `turboquant_fixed`."""
        with self._lock:
            if self._fallback is not None:
                return self._fallback.recommend_turn_budget(
                    context_tokens=context_tokens,
                    batch_size=batch_size,
                    concurrent_apps_gib=concurrent_apps_gib,
                    hardware_profile=hardware_profile,
                    headroom_gib=headroom_gib,
                    pressure_level=pressure_level,
                    is_batched_reasoning=is_batched_reasoning,
                    model_weights_gib=model_weights_gib,
                )
            return _compute_flagship_b_turn_budget(
                context_tokens=context_tokens,
                batch_size=batch_size,
                concurrent_apps_gib=concurrent_apps_gib,
                hardware_profile=hardware_profile,
                headroom_gib=headroom_gib,
                pressure_level=pressure_level,
                is_batched_reasoning=is_batched_reasoning,
                model_weights_gib=model_weights_gib,
                bridge=self._bridge,
            )

    def should_escalate_turn(
        self,
        query: str,
        *,
        fast_answer: str = "",
        epistemic_confidence: float | None = None,
        trust_conflicts: int = 0,
        folded_subtasks: int = 0,
        unverified_write_blocks: int = 0,
    ) -> tuple[bool, str]:
        """Deterministic `EXP-CM-12` asymmetric cascade advisor backed by `RuntimeMemoryBridge`."""
        with self._lock:
            if self._fallback is not None:
                return self._fallback.should_escalate_turn(
                    query,
                    fast_answer=fast_answer,
                    epistemic_confidence=epistemic_confidence,
                    trust_conflicts=trust_conflicts,
                    folded_subtasks=folded_subtasks,
                    unverified_write_blocks=unverified_write_blocks,
                )
            assert self._bridge is not None
            verdict = self._bridge.should_escalate_turn(
                query,
                fast_answer=fast_answer,
                epistemic_confidence=epistemic_confidence,
                trust_conflicts=trust_conflicts,
                folded_subtasks=folded_subtasks,
                unverified_write_blocks=unverified_write_blocks,
            )
            reason = ",".join(verdict.reasons) if verdict.reasons else "ok"
            return bool(verdict.escalate), reason

    # --- Reversible ReFold Handle Bridge ---

    @property
    def has_live_runtime_bridge(self) -> bool:
        return self._bridge is not None and not self.degraded_to_builtin

    def open_fold_branch(
        self,
        parent_messages: Sequence[dict[str, Any]],
        goal: str,
        *,
        readonly_tools_only: bool = True,
        branch_id: str | None = None,
    ) -> Any:
        with self._lock:
            if self._bridge is None:
                return None
            return self._bridge.open_fold_branch(
                parent_messages,
                goal,
                readonly_tools_only=readonly_tools_only,
                branch_id=branch_id,
            )

    open_branch = open_fold_branch

    def fold_branch(
        self,
        branch_or_id: Any,
        *,
        verified_outcome: str | None = None,
        key_artifacts: Sequence[str] | None = None,
        append_to_parent: bool = False,
    ) -> Any:
        with self._lock:
            if self._bridge is None:
                return None
            return self._bridge.fold_branch(
                branch_or_id,
                verified_outcome=verified_outcome,
                key_artifacts=key_artifacts,
                append_to_parent=append_to_parent,
            )

    def unfold_branch(
        self,
        handle_or_branch_id: str,
        *,
        turn_indices: Sequence[int] | None = None,
        tool_names: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        with self._lock:
            if self._bridge is None:
                raise KeyError(f"RuntimeMemoryBridge inactive; cannot unfold {handle_or_branch_id!r}")
            return list(
                self._bridge.unfold_branch(
                    handle_or_branch_id,
                    turn_indices=turn_indices,
                    tool_names=tool_names,
                )
            )

    def stats(self) -> dict[str, Any]:
        with self._lock:
            if self._fallback is not None:
                fb = self._fallback.stats()
                return {
                    **fb,
                    "backend": "sg_context_fallback_builtin",
                    "bridge": "fallback_builtin",
                    "available": False,
                    "degraded_to_builtin": True,
                    "mlx_imported": False,
                    "import_error": self.import_error,
                    "global_user_db_path": self.global_user_db_path,
                    "profile_md_path": self.profile_md_path,
                    "dual_scope": bool(self.global_user_db_path is not None),
                }
            assert self._bridge is not None
            bstats = self._bridge.stats()
            emb_backend = str(bstats.get("embedder_backend", "unknown"))
            return {
                "backend": "sg_context",
                "bridge": "RuntimeMemoryBridge",
                "available": True,
                "degraded_to_builtin": False,
                "db_path": self.db_path,
                "global_user_db_path": self.global_user_db_path,
                "profile_md_path": self.profile_md_path,
                "dual_scope": bool(self.global_user_db_path is not None),
                "quant_mode": self.quant_mode,
                "embedder_model_id": str(bstats.get("embedder_model_id", "unknown")),
                "embedder_backend": emb_backend,
                "mlx_imported": emb_backend in ("mlx", "mlx_cpu"),
                "active_l2_facts": int(bstats.get("active_l2_facts", 0)),
                "l0_frozen": self._frozen_l0_snapshot is not None,
                "l0_snapshot_sha256": self._frozen_l0_sha256,
                "evimem_gate": self.write_gate.stats(),
                "runtime_bridge": bstats,
            }

    def close(self) -> None:
        with self._lock:
            if self._bridge is not None:
                self._bridge.close()
                self._bridge = None
                self._store = None
            if self._fallback is not None:
                self._fallback.close()
                self._fallback = None


class NullMemoryProvider:
    """No-op ``MemoryProvider`` (for ``memory_backend='none'``) still enforcing ``EviMemWriteGate``."""

    def __init__(self, *, write_gate: EviMemWriteGate | None = None) -> None:
        self.write_gate = write_gate or EviMemWriteGate()

    def recall(
        self,
        query: str,
        *,
        top_k: int = 6,
        min_trust: TrustTier = TrustTier.L1_EPISODIC_NOTE,
    ) -> list[ProvenanceBlock]:
        return []

    def write_fact(
        self,
        key: str,
        value: str,
        *,
        evidence_source: EvidenceSource | str,
        evidence_ref: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> WriteGateDecision:
        return self.write_gate.evaluate(
            evidence_source=evidence_source,
            evidence_ref=evidence_ref,
            content=value,
            fact_key=key,
        )

    def resolve_conflicts(
        self,
        blocks: Sequence[ProvenanceBlock],
    ) -> tuple[list[ProvenanceBlock], list[ConflictResolution]]:
        return resolve_provenance_conflicts(blocks)

    def forget_entity(
        self,
        entity: str,
        *,
        reason: str = "user_forget_request",
    ) -> dict[str, Any]:
        del entity, reason
        return {"l0_removed": 0, "l1_scrubbed": 0, "l2_retracted": 0}

    def retract_fact(
        self,
        fact_id_or_key: str,
        *,
        reason: str = "user_retracted",
    ) -> bool:
        del fact_id_or_key, reason
        return False

    def render_procedural_playbook(
        self,
        archetype: str | None = None,
        *,
        max_bullets: int = 5,
    ) -> str:
        del archetype, max_bullets
        return ""

    def resolve_live_evidence(
        self,
        live_blocks: Sequence[ProvenanceBlock | Mapping[str, Any]],
        recalled_blocks: Sequence[ProvenanceBlock] | None = None,
        *,
        auto_supersede: bool = True,
    ) -> tuple[list[ProvenanceBlock], list[ConflictResolution]]:
        del auto_supersede
        combined = list(recalled_blocks or ()) + [
            b for b in live_blocks if isinstance(b, ProvenanceBlock)
        ]
        return resolve_provenance_conflicts(combined)

    def recommend_turn_budget(
        self,
        *,
        context_tokens: int,
        batch_size: int = 1,
        concurrent_apps_gib: float = 10.0,
        hardware_profile: str = "m5_pro_48gb",
        headroom_gib: float | None = None,
        pressure_level: str = "normal",
        is_batched_reasoning: bool = False,
        model_weights_gib: float = _FLAGSHIP_B_WEIGHTS_GIB,
    ) -> dict[str, Any]:
        return _compute_flagship_b_turn_budget(
            context_tokens=context_tokens,
            batch_size=batch_size,
            concurrent_apps_gib=concurrent_apps_gib,
            hardware_profile=hardware_profile,
            headroom_gib=headroom_gib,
            pressure_level=pressure_level,
            is_batched_reasoning=is_batched_reasoning,
            model_weights_gib=model_weights_gib,
            bridge=None,
        )

    def should_escalate_turn(
        self,
        query: str,
        *,
        fast_answer: str = "",
        epistemic_confidence: float | None = None,
        trust_conflicts: int = 0,
        folded_subtasks: int = 0,
        unverified_write_blocks: int = 0,
    ) -> tuple[bool, str]:
        return _evaluate_memory_escalation(
            query,
            fast_answer=fast_answer,
            epistemic_confidence=epistemic_confidence,
            trust_conflicts=trust_conflicts,
            folded_subtasks=folded_subtasks,
            unverified_write_blocks=unverified_write_blocks,
        )

    def snapshot_l0_profile(self) -> str:
        return ""

    def refresh_l0_snapshot(self) -> str:
        return ""

    def observe_turn(
        self,
        user_text: str,
        assistant_text: str = "",
        *,
        session_id: str = "default",
        tool_trace: str = "",
        project_hint: bool = False,
    ) -> dict[str, Any]:
        del user_text, assistant_text, tool_trace, project_hint
        return {
            "session_id": session_id,
            "episode_ids": [],
            "events": [],
            "blocked_signals": [],
            "latency_ms": 0.0,
        }

    def consolidate_session(
        self,
        session_id: str,
        *,
        generate_fn: Any = None,
        sync_markdown: bool = True,
    ) -> dict[str, Any]:
        del generate_fn, sync_markdown
        return {
            "session_id": session_id,
            "episodes_scanned": 0,
            "llm_signals_extracted": 0,
            "llm_signals_rejected_ungrounded": 0,
            "events": [],
            "l0_promoted_keys": [],
            "l0_demoted_keys": [],
            "profile_md_path": None,
        }

    def recall_federated_raw(
        self,
        query: str,
        *,
        top_k: int = 6,
        include_overridden: bool = False,
    ) -> list[dict[str, Any]]:
        del query, top_k, include_overridden
        return []

    def recall_federated(
        self,
        query: str,
        *,
        top_k: int = 6,
        include_overridden: bool = False,
    ) -> list[ProvenanceBlock]:
        del query, top_k, include_overridden
        return []

    def undo_event(self, event_id: str) -> bool:
        del event_id
        return False

    def recent_memory_events(self, limit: int = 20) -> list[dict[str, Any]]:
        del limit
        return []

    def export_profile_markdown(self, path: str | Path | None = None) -> str:
        del path
        return ""

    def sync_from_markdown(self, md_text_or_path: str | Path) -> dict[str, int]:
        del md_text_or_path
        return {"added": 0, "updated": 0, "retracted": 0, "unchanged": 0}

    def profile_summary(self) -> dict[str, Any]:
        return {
            "backend": "none",
            "global_db_path": None,
            "project_db_path": None,
            "global_active_facts": 0,
            "project_active_facts": 0,
            "l0_pinned_count": 0,
            "l0_estimated_tokens": 0,
            "l0_snapshot_sha256": "",
            "events_recorded": 0,
        }

    def unfold_trace(
        self,
        handle_or_ref_id: str,
        *,
        line_query: str | None = None,
        max_tokens: int = 1024,
    ) -> dict[str, Any]:
        del line_query, max_tokens
        return {
            "handle": str(handle_or_ref_id),
            "found": False,
            "content": "",
            "turns": [],
        }

    def pin_file_span(
        self,
        path: str,
        start_line: int,
        end_line: int,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return {
            "pinned": False,
            "path": str(path),
            "start_line": int(start_line),
            "end_line": int(end_line),
            "reason": "unsupported_in_null_memory",
            "metadata": dict(kwargs),
        }

    def stats(self) -> dict[str, Any]:
        return {
            "backend": "none",
            "evimem_gate": self.write_gate.stats(),
        }

    def close(self) -> None:
        return None


# ---------------------------------------------------------------------------
# Built-in Model / Engine Providers (OpenAI HTTP + Lazy Local Auto)
# ---------------------------------------------------------------------------


def _normalize_openai_base_url(raw_url: str) -> str:
    cleaned = raw_url.strip().rstrip("/")
    if cleaned.endswith("/chat/completions"):
        cleaned = cleaned[: -len("/chat/completions")].rstrip("/")
    if not cleaned.endswith("/v1"):
        cleaned = f"{cleaned}/v1"
    return cleaned


class OpenAIHTTPEngineProvider:
    """Bring ANY OpenAI-compatible local or remote server (`sg-infer serve`, `ollama`, `vllm`,
    `llama-server`, cloud endpoint, or custom server) into the full ``UnifiedAssistant`` stack.
    """

    def __init__(
        self,
        model_id: str,
        *,
        base_url: str = "http://127.0.0.1:8080/v1",
        api_key: str = "sg-infer-local",
        timeout_s: float = 120.0,
        headers: Mapping[str, str] | None = None,
        capabilities: ModelCapabilities | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self._model_id = str(model_id).strip()
        self.base_url = _normalize_openai_base_url(base_url)
        self.api_key = api_key
        self.timeout_s = float(timeout_s)
        self._extra_headers = dict(headers or {})
        self._capabilities = capabilities or infer_model_capabilities(
            self._model_id, backend_hint="openai_http"
        )
        self._owns_client = client is None
        self._client = client

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def backend_name(self) -> str:
        return "openai_http"

    @property
    def capabilities(self) -> ModelCapabilities:
        return self._capabilities

    def _get_client(self) -> httpx.Client:
        if self._client is None or self._client.is_closed:
            req_headers = {"Content-Type": "application/json"}
            if self.api_key:
                req_headers["Authorization"] = f"Bearer {self.api_key}"
            req_headers.update(self._extra_headers)
            self._client = httpx.Client(
                base_url=self.base_url,
                headers=req_headers,
                timeout=httpx.Timeout(self.timeout_s, connect=15.0),
            )
            self._owns_client = True
        return self._client

    @staticmethod
    def _image_to_data_uri(image: Any) -> str:
        if isinstance(image, str) and image.strip().lower().startswith("data:image/"):
            return image.strip()
        if isinstance(image, (bytes, bytearray, memoryview)):
            raw = bytes(image)
            mime = "image/png"
            if raw.startswith(b"\xff\xd8\xff"):
                mime = "image/jpeg"
            elif raw.startswith(b"RIFF") and raw[8:12] == b"WEBP":
                mime = "image/webp"
            b64 = base64.b64encode(raw).decode("ascii")
            return f"data:{mime};base64,{b64}"
        p = Path(image).expanduser()
        raw = p.read_bytes()
        guessed, _ = mimetypes.guess_type(str(p))
        mime = guessed if (guessed and guessed.startswith("image/")) else "image/png"
        b64 = base64.b64encode(raw).decode("ascii")
        return f"data:{mime};base64,{b64}"

    def complete(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        effort: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        msg_list = [copy.deepcopy(m) for m in messages]
        images = kwargs.pop("images", None)
        if images:
            img_blocks = [
                {"type": "image_url", "image_url": {"url": self._image_to_data_uri(img)}}
                for img in images
            ]
            for idx in range(len(msg_list) - 1, -1, -1):
                if str(msg_list[idx].get("role", "")) == "user":
                    existing = msg_list[idx].get("content", "")
                    if isinstance(existing, list):
                        msg_list[idx]["content"] = [*existing, *img_blocks]
                    else:
                        msg_list[idx]["content"] = [
                            {"type": "text", "text": str(existing)},
                            *img_blocks,
                        ]
                    break
        payload: dict[str, Any] = {
            "model": self._model_id,
            "messages": msg_list,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "stream": False,
        }
        if tools:
            payload["tools"] = list(tools)
        if effort:
            payload["reasoning_effort"] = effort
        for extra_k in ("top_p", "presence_penalty", "stop", "tool_choice", "logprobs"):
            if extra_k in kwargs and kwargs[extra_k] is not None:
                payload[extra_k] = kwargs[extra_k]

        t0 = time.perf_counter()
        resp = self._get_client().post("/chat/completions", json=payload)
        resp.raise_for_status()
        data = resp.json()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        choices = data.get("choices") or []
        first = choices[0] if choices else {}
        msg = first.get("message") or {}
        content = str(msg.get("content") or "")
        reasoning = str(msg.get("reasoning_content") or "")
        raw_tcs = msg.get("tool_calls") or []
        tool_calls: list[dict[str, Any]] = list(raw_tcs) if isinstance(raw_tcs, list) else []

        # Universal 6-dialect fallback when server returns inline tool tags in content
        if not tool_calls and content:
            visible, parsed = extract_universal_tool_calls(content)
            if parsed:
                tool_calls = [p.to_openai_tool_call() for p in parsed]
                content = visible

        usage = data.get("usage") or {}
        p_tok = int(usage.get("prompt_tokens", 0))
        c_tok = int(usage.get("completion_tokens", 0))
        cached_tok = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
        decode_tok_s = (c_tok / max(elapsed_ms / 1000.0, 1e-4)) if c_tok > 0 else 0.0

        token_logprobs: list[float] = []
        lp_block = first.get("logprobs")
        if isinstance(lp_block, dict) and isinstance(lp_block.get("content"), list):
            for tok_entry in lp_block["content"]:
                if isinstance(tok_entry, dict) and tok_entry.get("logprob") is not None:
                    token_logprobs.append(float(tok_entry["logprob"]))

        return CompletionResponse(
            content=content,
            reasoning_content=reasoning,
            tool_calls=tool_calls,
            finish_reason=str(first.get("finish_reason") or ("tool_calls" if tool_calls else "stop")),
            model=str(data.get("model") or self._model_id),
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            cached_tokens=cached_tok,
            ttft_ms=round(elapsed_ms, 3),
            total_ms=round(elapsed_ms, 3),
            decode_tok_s=round(decode_tok_s, 3),
            token_logprobs=token_logprobs,
            metadata={"base_url": self.base_url},
        )

    def health(self) -> dict[str, Any]:
        ok = False
        status_code: int | None = None
        error: str | None = None
        try:
            resp = self._get_client().get("/models")
            status_code = int(resp.status_code)
            ok = 200 <= status_code < 400
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"
        return {
            "ok": ok,
            "backend": self.backend_name,
            "model_id": self._model_id,
            "base_url": self.base_url,
            "status_code": status_code,
            "error": error,
        }

    def close(self) -> None:
        if self._owns_client and self._client is not None and not self._client.is_closed:
            self._client.close()
        self._client = None


class LocalAutoEngineProvider:
    """Lazy local Apple Silicon engine provider (`NativeMetalEngine` -> `MLXLocalBackend` fallback).

    Zero GPU allocation at import or ``__init__`` time! Pure-CPU inspection resolves local paths,
    ``ModelCapabilities``, adapter metadata, and quantization floor (`<=2B -> q6_g64`). GPU
    weights are loaded strictly on first ``.complete(...)`` invocation.
    """

    def __init__(
        self,
        model_id: str,
        *,
        preferred_backend: Literal["auto", "sg_metal", "mlx"] = "auto",
        kv_cache_mode: str = "kivi_q4",
        adapter_path: str | None = None,
        adapter_fuse_mode: Literal["bf16_fold_quant", "hotswap", "none"] = "hotswap",
        drafter_path: str | None = None,
        workspace_root: str | Path | None = None,
    ) -> None:
        self._model_id = str(model_id).strip()
        self.preferred_backend: Literal["auto", "sg_metal", "mlx"] = preferred_backend
        self.kv_cache_mode = kv_cache_mode
        self.adapter_path = adapter_path
        self.adapter_fuse_mode: Literal["bf16_fold_quant", "hotswap", "none"] = adapter_fuse_mode
        self.drafter_path: str | None = str(drafter_path).strip() if drafter_path else None
        self.workspace_root = Path(workspace_root).expanduser().resolve() if workspace_root else None

        self._resolved_path: Path | None = self._resolve_path_cpu(self._model_id)
        self._adapter_info: PosttrainAdapterInfo | None = None
        if adapter_path:
            try:
                self._adapter_info = inspect_posttrain_adapter(adapter_path)
            except Exception:  # noqa: BLE001
                self._adapter_info = None

        self._capabilities = infer_model_capabilities(
            str(self._resolved_path or self._model_id),
            backend_hint=preferred_backend,
            adapter_path=adapter_path,
        )

        # Planned backend without touching GPU
        if preferred_backend == "sg_metal":
            self._planned_backend = "sg_metal"
        elif preferred_backend == "mlx":
            self._planned_backend = "mlx"
        else:
            self._planned_backend = "sg_metal" if self._capabilities.supports_native_metal else "mlx"

        self._lock = threading.RLock()
        self._backend: Any | None = None
        self._active_backend_name: str = self._planned_backend

    @staticmethod
    def _resolve_path_cpu(model_ref: str) -> Path | None:
        raw = Path(model_ref).expanduser()
        if raw.exists():
            return raw.resolve()
        return resolve_local_model(model_ref)

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def backend_name(self) -> str:
        return self._active_backend_name

    @property
    def capabilities(self) -> ModelCapabilities:
        return self._capabilities

    @property
    def is_loaded(self) -> bool:
        return self._backend is not None

    def _ensure_loaded(self) -> Any:
        with self._lock:
            if self._backend is not None:
                return self._backend

            from sg_infer.engine.adapters.posttrain_loader import (
                load_posttrain_adapter_mlx,
                load_posttrain_adapter_native_metal,
            )
            from sg_infer.engine.native_metal import is_native_metal_supported
            from sg_infer.server.app import MLXLocalBackend

            target = str(self._resolved_path or self._model_id)
            engine_arg: Literal["auto", "metal", "mlx"] = (
                "metal"
                if (
                    self.preferred_backend == "sg_metal"
                    or (self.preferred_backend == "auto" and self.drafter_path is not None)
                )
                else ("mlx" if self.preferred_backend == "mlx" else "auto")
            )

            backend = MLXLocalBackend(
                model_path=target,
                workspace_dir=self.workspace_root,
                engine_backend=engine_arg,
                kv_cache_mode=self.kv_cache_mode,
                drafter_path=self.drafter_path,
            )

            # Determine active runtime engine cleanly
            if backend.native_metal_engine is not None or (
                engine_arg == "auto" and is_native_metal_supported(getattr(backend, "model", None))
            ):
                self._active_backend_name = "sg_metal"
            else:
                self._active_backend_name = "mlx"

            # Attach post-trained adapter cleanly per single-pass BF16-fold / hotswap policy
            if self.adapter_path and self.adapter_fuse_mode != "none":
                if backend.native_metal_engine is not None and self.adapter_fuse_mode == "hotswap":
                    load_posttrain_adapter_native_metal(
                        backend.native_metal_engine,
                        self.adapter_path,
                        slot_name="custom",
                        activate=True,
                    )
                elif getattr(backend, "model", None) is not None:
                    load_posttrain_adapter_mlx(
                        backend.model,
                        self.adapter_path,
                        fuse=(self.adapter_fuse_mode == "bf16_fold_quant"),
                    )

            self._backend = backend
            return self._backend

    def complete(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        effort: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        from sg_infer.server.app import GenerationRequest

        images = kwargs.pop("images", None)
        backend = self._ensure_loaded()
        req = GenerationRequest(
            request_id=f"unified_{uuid.uuid4().hex[:12]}",
            model=self._model_id,
            messages=[copy.deepcopy(m) for m in messages],
            tools=list(tools) if tools else None,
            temperature=float(temperature),
            max_tokens=int(max_tokens),
            reasoning_effort=effort,
            stream=False,
            images=list(images) if images else None,
        )
        t0 = time.perf_counter()
        out = backend.generate(req)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        tool_calls = [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.name,
                    "arguments": json.dumps(tc.arguments, sort_keys=True, separators=(",", ":")),
                },
            }
            for tc in out.tool_calls
        ]
        decode_tok_s = (
            out.completion_tokens / max(elapsed_ms / 1000.0, 1e-4)
            if out.completion_tokens > 0
            else 0.0
        )
        return CompletionResponse(
            content=out.content,
            reasoning_content=out.reasoning_content or "",
            tool_calls=tool_calls,
            finish_reason=out.finish_reason,
            model=out.model,
            prompt_tokens=int(out.prompt_tokens),
            completion_tokens=int(out.completion_tokens),
            cached_tokens=int(out.cached_tokens),
            ttft_ms=round(elapsed_ms, 3),
            total_ms=round(elapsed_ms, 3),
            decode_tok_s=round(decode_tok_s, 3),
            metadata={"active_engine": self._active_backend_name},
        )

    def health(self) -> dict[str, Any]:
        return {
            "ok": True,
            "loaded": self.is_loaded,
            "backend": self._active_backend_name,
            "planned_backend": self._planned_backend,
            "model_id": self._model_id,
            "resolved_path": str(self._resolved_path) if self._resolved_path else None,
            "kv_cache_mode": self.kv_cache_mode,
            "adapter_path": self.adapter_path,
            "adapter_fuse_mode": self.adapter_fuse_mode,
            "adapter_info": self._adapter_info.to_dict() if self._adapter_info else None,
            "drafter_path": self.drafter_path,
            "b34_drafter_active": bool(
                self._backend is not None and getattr(self._backend, "b34_decoder", None) is not None
            ),
            "recommended_quant_bits": self._capabilities.recommended_quant_bits,
            "recommended_quant_preset": self._capabilities.recommended_quant_preset,
        }

    def close(self) -> None:
        with self._lock:
            if self._backend is not None:
                self._backend.close()
                self._backend = None


# ---------------------------------------------------------------------------
# Built-in Adapter, Cascade, and KV Policy Providers
# ---------------------------------------------------------------------------


class LocalAdapterProvider:
    """Pure-CPU post-trained MLX adapter inspector, discovery service, and slot manager."""

    def __init__(
        self,
        *,
        adapter_path: str | None = None,
        fuse_mode: Literal["bf16_fold_quant", "hotswap", "none"] = "hotswap",
        search_root: str | Path = DEFAULT_POSTTRAIN_ARTIFACTS_ROOT,
    ) -> None:
        self.adapter_path = adapter_path
        self.fuse_mode = fuse_mode
        self.search_root = Path(search_root).expanduser()
        self._active_slot: str = "base"
        self._slots: dict[str, dict[str, Any]] = {"base": {"name": "base", "kind": "base"}}
        self._configured_info: PosttrainAdapterInfo | None = None
        if adapter_path:
            try:
                info = inspect_posttrain_adapter(adapter_path)
                self._configured_info = info
                rec_bits = recommended_quant_bits_for_adapter(info)
                self._slots[info.name] = {
                    **info.to_dict(),
                    "recommended_quant_bits": rec_bits,
                    "recommended_quant_preset": "q6_g64" if rec_bits >= 6 else "q4_g64",
                    "fuse_mode": fuse_mode,
                }
                if fuse_mode != "none":
                    self._active_slot = info.name
            except Exception:  # noqa: BLE001
                pass

    def inspect(self, adapter_dir: str | Path) -> dict[str, Any]:
        info = inspect_posttrain_adapter(adapter_dir)
        rec_bits = recommended_quant_bits_for_adapter(info)
        return {
            **info.to_dict(),
            "recommended_quant_bits": rec_bits,
            "recommended_quant_preset": "q6_g64" if rec_bits >= 6 else "q4_g64",
            "single_pass_bf16_fold_rule": (
                "Fold LoRA delta in BF16/FP32 BEFORE single-pass quantization "
                "(never Q4 -> dequant -> fold -> requant); <=2B models enforce q6_g64."
            ),
        }

    def list_adapters(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for name, meta in sorted(self._slots.items()):
            if name == "base":
                continue
            out.append(dict(meta))
            seen.add(name)
        for info in discover_local_posttrain_adapters(self.search_root):
            if info.name in seen:
                continue
            rec_bits = recommended_quant_bits_for_adapter(info)
            out.append(
                {
                    **info.to_dict(),
                    "recommended_quant_bits": rec_bits,
                    "recommended_quant_preset": "q6_g64" if rec_bits >= 6 else "q4_g64",
                }
            )
            seen.add(info.name)
        return out

    def active_adapter(self) -> str:
        return self._active_slot

    def activate(self, slot_name: str) -> str:
        cleaned = str(slot_name).strip()
        if not cleaned:
            raise ValueError("slot_name must be non-empty.")
        if cleaned != "base" and cleaned not in self._slots:
            # Allow activating by directory path or discovered adapter name
            p = Path(cleaned).expanduser()
            if p.exists():
                inspected = self.inspect(p)
                cleaned = str(inspected["name"])
                self._slots[cleaned] = inspected
            else:
                for info in discover_local_posttrain_adapters(self.search_root):
                    if info.name == cleaned:
                        self._slots[cleaned] = self.inspect(info.adapter_dir)
                        break
                else:
                    raise KeyError(
                        f"Adapter slot {slot_name!r} not found; available: {sorted(self._slots)}"
                    )
        self._active_slot = cleaned
        return self._active_slot


class PassthroughCascadeProvider:
    """Single-model passthrough ``CascadeRouterProvider`` (never escalates)."""

    def decide(
        self,
        prompt: str,
        *,
        fast_response: CompletionResponse | str | None = None,
        power_state: Any | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> CascadeDecision:
        return CascadeDecision(
            escalate=False,
            selected_tier="fast",
            reasons=("single_model_passthrough",),
            intrinsic_passed=True,
            throttled=False,
            throttle_reasons=(),
            rate_capped=False,
            effective_batch_size=1,
        )

    def stats(self) -> dict[str, Any]:
        return {"backend": "passthrough", "total_decisions": 0, "escalations": 0}


class ATTCCascadeProvider:
    """Co-resident ATTC ``fast -> strong`` cascade router wrapping ``CoResidentCascadeEngine``,
    ``CoResidentCascadeConfig``, ``IntrinsicVerifier``, O(n) DeepConf, ``EscalationTokenBucket``,
    Apple Silicon battery/thermal/unified-memory headroom governance, and optional
    `RuntimeMemoryBridge.should_escalate_turn` (`EXP-CM-12`) escalation advising.
    """

    def __init__(
        self,
        *,
        fast_model: str = "qwen3-4b",
        strong_model: str = "gemma4-26b",
        config: CoResidentCascadeConfig | None = None,
        fast_weights_gib: float | None = None,
        strong_weights_gib: float | None = None,
        hardware_profile: Literal["m5_pro_48gb", "m5_pro_64gb", "auto"] = "auto",
        target_escalation_rate: float = 0.35,
        enforce_rate_cap: bool = True,
        power_state_fn: Callable[[], ATTCSystemPowerState] | None = None,
        intrinsic_verifier: IntrinsicVerifier | None = None,
        memory_escalation_fn: Callable[..., tuple[bool, str]] | None = None,
    ) -> None:
        resolved_profile: Literal["m5_pro_48gb", "m5_pro_64gb"] = (
            "m5_pro_64gb" if hardware_profile == "m5_pro_64gb" else "m5_pro_48gb"
        )
        self.fast_alias = _canonical_coresident_alias(fast_model)
        self.strong_alias = _canonical_coresident_alias(strong_model)
        self.config = config or CoResidentCascadeConfig(
            fast_model=self.fast_alias,
            strong_model=self.strong_alias,
            fast_weights_gib=fast_weights_gib,
            strong_weights_gib=strong_weights_gib,
            target_profile=resolved_profile,
            strict_memory_fit=False,
            target_escalation_rate=target_escalation_rate,
            enforce_rate_cap=enforce_rate_cap,
        )
        self.intrinsic_verifier = intrinsic_verifier or IntrinsicVerifier()
        self.memory_escalation_fn = memory_escalation_fn
        self.power_state_fn: Callable[[], ATTCSystemPowerState] = (
            power_state_fn
            or (lambda: read_apple_silicon_power_state(profile_id=hardware_profile))
        )
        self._probe_fast_gen: CascadeGeneration = CascadeGeneration(text="")
        self._probe_escalated: bool = False

        def _fast_stub(_prompt: str, **_kw: Any) -> CascadeGeneration:
            return self._probe_fast_gen

        def _strong_stub(_prompt: str, **_kw: Any) -> CascadeGeneration:
            self._probe_escalated = True
            return CascadeGeneration(text="__ESCALATE__")

        self.cascade_engine = CoResidentCascadeEngine(
            fast_runner=_fast_stub,
            strong_runner=_strong_stub,
            config=self.config,
            power_state_fn=self.power_state_fn,
            intrinsic_verifier=self.intrinsic_verifier,
        )
        self.fit_report: CoResidentFitReport = self.cascade_engine.fit_report
        self.rate_limiter: EscalationTokenBucket = self.cascade_engine.rate_limiter
        self._total_decisions = 0
        self._escalations = 0
        self._memory_escalations = 0
        self._throttled_clamps = 0
        self._rate_capped = 0

    def decide(
        self,
        prompt: str,
        *,
        fast_response: CompletionResponse | str | None = None,
        power_state: Any | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> CascadeDecision:
        self._total_decisions += 1
        meta = dict(metadata or {})

        if isinstance(fast_response, CompletionResponse):
            text = fast_response.content
            token_logprobs = list(fast_response.token_logprobs)
            token_entropies = list(fast_response.token_entropies)
            resp_meta = dict(fast_response.metadata or {})
            prompt_tokens = int(fast_response.prompt_tokens)
            gen_tokens = int(fast_response.completion_tokens)
            decode_tok_s = float(fast_response.decode_tok_s)
        else:
            text = str(fast_response or "")
            token_logprobs = list(meta.get("token_logprobs") or ())
            token_entropies = list(meta.get("token_entropies") or ())
            resp_meta = {}
            prompt_tokens = 0
            gen_tokens = len(text.split())
            decode_tok_s = 0.0

        if "lowest_group_confidence" in meta and "lowest_group_confidence" not in resp_meta:
            resp_meta["lowest_group_confidence"] = float(meta["lowest_group_confidence"])
            resp_meta.setdefault("mean_logprob", float(meta.get("mean_logprob", meta["lowest_group_confidence"])))

        task_hint = str(meta.get("task_hint", "")) or None
        desired_batch = max(1, int(meta.get("batch_size", 1)))
        agent_failed = bool(meta.get("agent_failed", False))
        unrecovered_tool_errors = int(meta.get("tool_errors", 0)) > 0 and not bool(
            meta.get("recovered", True)
        )

        # Feed fast response through CoResidentCascadeEngine (handles IntrinsicVerifier, DeepConf,
        # Apple Silicon battery/thermal/headroom governor, and EscalationTokenBucket rate cap!)
        effective_text = "" if (agent_failed or unrecovered_tool_errors) else text
        self._probe_fast_gen = CascadeGeneration(
            text=effective_text,
            token_logprobs=token_logprobs,
            token_entropies=token_entropies,
            prompt_tokens=prompt_tokens,
            generated_tokens=gen_tokens,
            decode_tok_s=decode_tok_s,
            metadata=resp_meta,
        )
        self._probe_escalated = False

        turn_res = self.cascade_engine.run_turn(
            prompt,
            task_hint=task_hint,
            power_state=power_state,
            desired_batch_size=desired_batch,
        )

        reasons = list(turn_res.reasons)
        if agent_failed and "agent_failed" not in reasons:
            reasons.insert(0, "agent_failed")
        if unrecovered_tool_errors:
            reasons.insert(0, f"unrecovered_tool_errors:{int(meta.get('tool_errors', 0))}")

        escalated = bool(turn_res.escalated)
        rate_capped = bool(turn_res.rate_capped)
        memory_signal_reason: str | None = None

        # Optional EXP-CM-12 memory escalation signal alongside IntrinsicVerifier & DeepConf
        # Strictly respects Apple Silicon power/thermal throttling and rate cap!
        epistemic_conf = meta.get("epistemic_confidence", resp_meta.get("epistemic_confidence"))
        trust_conflicts = int(meta.get("trust_conflicts", 0))
        folded_subtasks = int(meta.get("folded_subtasks", 0))
        unverified_blocks = int(meta.get("unverified_write_blocks", 0))

        if (
            self.memory_escalation_fn is not None
            and not turn_res.throttled
            and (
                epistemic_conf is not None
                or trust_conflicts > 0
                or folded_subtasks > 0
                or unverified_blocks > 0
            )
        ):
            mem_esc, mem_reason = self.memory_escalation_fn(
                prompt,
                fast_answer=text,
                epistemic_confidence=float(epistemic_conf) if epistemic_conf is not None else None,
                trust_conflicts=trust_conflicts,
                folded_subtasks=folded_subtasks,
                unverified_write_blocks=unverified_blocks,
            )
            if mem_esc:
                memory_signal_reason = str(mem_reason or "memory_bridge_signal")
                tag = f"memory_bridge:{memory_signal_reason}"
                if tag not in reasons:
                    reasons.append(tag)
                if not escalated and not rate_capped:
                    if not self.config.enforce_rate_cap or self.rate_limiter.allow_escalation():
                        escalated = True
                        self._memory_escalations += 1
                    else:
                        rate_capped = True

        if turn_res.throttled:
            self._throttled_clamps += 1
        if rate_capped:
            self._rate_capped += 1
        if escalated:
            self._escalations += 1

        return CascadeDecision(
            escalate=escalated,
            selected_tier="strong" if escalated else "fast",
            reasons=tuple(reasons),
            intrinsic_passed=bool(turn_res.intrinsic_passed),
            throttled=bool(turn_res.throttled),
            throttle_reasons=turn_res.throttle_reasons,
            rate_capped=rate_capped,
            effective_batch_size=int(turn_res.effective_batch_size),
            metadata={
                "model_used": self.config.strong_model if escalated else turn_res.model_used,
                "intrinsic_short_circuited": turn_res.intrinsic_short_circuited,
                "memory_escalation_reason": memory_signal_reason,
            },
        )

    def stats(self) -> dict[str, Any]:
        return {
            "backend": "attc_coresident",
            "fast_model": self.config.fast_model,
            "strong_model": self.config.strong_model,
            "total_decisions": self._total_decisions,
            "escalations": self._escalations,
            "memory_escalations": self._memory_escalations,
            "memory_advisor_wired": self.memory_escalation_fn is not None,
            "throttled_clamps": self._throttled_clamps,
            "rate_capped": self._rate_capped,
            "cascade_metrics": self.cascade_engine.metrics.snapshot(),
            "fit_report": asdict(self.fit_report),
        }


class DefaultKVPolicyProvider:
    """Default ``KVPolicyProvider`` wrapping ``KVPrecisionGuard`` + ``NAXJointSearchScheduler``.

    Guarantees:
    - Enforces ``Q8 KV`` whenever ``batch_size > 1`` on reasoning or long-context (``> 2048``)
      turns, automatically upgrading ``kivi_q4`` / ``q4`` -> ``q8`` with explicit warning telemetry.
    - Preserves ``kivi_q4`` (or configured ``hippocampal_*`` / ``turboquant_fixed``) for single-user
      ``batch_size == 1`` long-context serving.
    """

    def __init__(
        self,
        *,
        requested_mode: str = "kivi_q4",
        architecture: Literal["dense", "moe", "hybrid_deltanet", "hybrid_conv"] = "dense",
        emit_python_warning: bool = False,
        kv_guard: KVPrecisionGuard | None = None,
        nax_scheduler: NAXJointSearchScheduler | None = None,
    ) -> None:
        self.requested_mode = str(requested_mode or "kivi_q4").strip().lower()
        self.architecture: Literal["dense", "moe", "hybrid_deltanet", "hybrid_conv"] = (
            architecture
            if architecture in ("dense", "moe", "hybrid_deltanet", "hybrid_conv")
            else "dense"
        )
        self.kv_guard = kv_guard or KVPrecisionGuard(
            safe_fallback_bits=8,
            emit_python_warning=emit_python_warning,
        )
        self.nax_scheduler = nax_scheduler or NAXJointSearchScheduler(kv_guard=self.kv_guard)

    @staticmethod
    def _mode_to_bits(mode: str) -> int | None:
        norm = mode.strip().lower()
        return _KV_MODE_TO_BITS.get(norm, None)

    @staticmethod
    def _compression_for_mode(mode: str, bits: int | None) -> float:
        norm = mode.strip().lower()
        if norm == "hippocampal_15":
            return 6.67
        if norm == "hippocampal_25":
            return 4.0
        if norm in ("turboquant_fixed", "turboquant"):
            return 5.12
        if norm == "kivi_q2":
            return 6.4
        if bits == 8 or norm == "q8":
            return KV_COMPRESSION_RATIO_Q8
        if bits == 4 or norm in ("q4", "kivi_q4"):
            return KV_COMPRESSION_RATIO_Q4
        return KV_COMPRESSION_RATIO_FP16

    def select_kv_policy(
        self,
        *,
        context_tokens: int,
        batch_size: int,
        is_reasoning: bool,
        power_state: Any | None = None,
    ) -> KVPolicyDecision:
        req_mode = self.requested_mode
        req_bits = self._mode_to_bits(req_mode)

        plan = self.nax_scheduler.plan(
            architecture=self.architecture,
            desired_B=max(1, int(batch_size)),
            is_reasoning_or_long_ctx=bool(is_reasoning),
            context_length=max(0, int(context_tokens)),
            requested_kv_bits=req_bits,
            power_state=power_state,
        )

        # Ensure KVPrecisionGuard protects batched reasoning even if NAX capped desired_B > 8
        if plan.kv_precision_clamped:
            eff_mode = "q8" if plan.kv_bits == 8 else "fp16"
            eff_bits = plan.kv_bits
            clamped = True
            reason = "q4_kv_upgraded_to_q8_for_batched_reasoning"
            warning = plan.kv_guard_warning
        else:
            eff_mode = req_mode
            eff_bits = plan.kv_bits
            clamped = False
            reason = f"{req_mode}_allowed_for_B{plan.batch_size_B}"
            warning = None

        return KVPolicyDecision(
            requested_mode=req_mode,
            effective_mode=eff_mode,
            effective_kv_bits=eff_bits,
            clamped=clamped,
            reason=reason,
            warning=warning,
            estimated_compression_ratio=self._compression_for_mode(eff_mode, eff_bits),
            batch_size_B=plan.batch_size_B,
            spec_k=plan.spec_k,
            row_budget_M=plan.row_budget_M,
            throttled=plan.throttled,
            throttle_reasons=plan.throttle_reasons,
        )

    def stats(self) -> dict[str, Any]:
        return {
            "backend": "default_kv_policy",
            "requested_mode": self.requested_mode,
            "architecture": self.architecture,
            "kv_guard": self.kv_guard.telemetry(),
        }


# ---------------------------------------------------------------------------
# Pluggable Prefill Refiner (QAT-PC-Refine v2.1) & Offline Wiki SSD Sidecar
# ---------------------------------------------------------------------------


class _PureNumpyQATBoundaryPCRefine:
    """Zero-torch pure-CPU mirror of `MLXQATBoundaryPCRefine` for loading real
    `qat_pc_refine_v21_*.safetensors` when PyTorch is not installed in the inference venv.

    Implements exact FP32 `E_ver(h_0) = softplus(logit_fail)` confidence gating and bounded
    prefill-only relaxation with `0.00%` decode overhead (`seq_len == 1` immediate bypass).
    """

    def __init__(
        self,
        weights: Mapping[str, np.ndarray],
        config: Mapping[str, Any],
        *,
        enable_confidence_gate: bool | None = None,
        tau_e_ver: float | None = None,
    ) -> None:
        self.weights: dict[str, np.ndarray] = {
            str(k): np.asarray(v, dtype=np.float32) for k, v in weights.items()
        }
        self.config = dict(config)
        self.norm_eps = float(self.config.get("norm_eps", 1e-6))
        self.relax_steps = int(self.config.get("relax_steps", 2))
        self.max_rel_norm = float(self.config.get("max_rel_norm", 0.30))
        self.prefill_boundary_only = bool(self.config.get("prefill_boundary_only", True))
        self.enable_confidence_gate = (
            bool(self.config.get("enable_confidence_gate", True))
            if enable_confidence_gate is None
            else bool(enable_confidence_gate)
        )
        self.tau_e_ver = float(
            self.config.get("tau_e_ver", 0.430783) if tau_e_ver is None else tau_e_ver
        )
        self.gate_trigger_calls = 0
        self.gate_skip_calls = 0
        self.decode_bypass_calls = 0
        self.boundary_relax_calls = 0
        self.last_e_ver: list[float] = []
        self.last_diagnostics: dict[str, Any] = {}

    @classmethod
    def from_safetensors(
        cls,
        weights_path: str | Path,
        config_path: str | Path | None = None,
        *,
        enable_confidence_gate: bool | None = None,
        tau_e_ver: float | None = None,
    ) -> _PureNumpyQATBoundaryPCRefine:
        from safetensors.numpy import load_file as load_st_np

        w_path = Path(weights_path)
        c_path = (
            Path(config_path)
            if config_path is not None
            else w_path.with_name("qat_pc_refine_v21_config.json")
        )
        cfg = json.loads(c_path.read_text(encoding="utf-8")) if c_path.is_file() else {}
        weights = load_st_np(str(w_path))
        return cls(
            weights=weights,
            config=cfg,
            enable_confidence_gate=enable_confidence_gate,
            tau_e_ver=tau_e_ver,
        )

    @staticmethod
    def _rmsnorm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
        inv_rms = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
        return x * inv_rms * w

    @staticmethod
    def _silu(x: np.ndarray) -> np.ndarray:
        sig = 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))
        return x * sig

    @staticmethod
    def _softplus(x: np.ndarray) -> np.ndarray:
        return np.logaddexp(0.0, x)

    @staticmethod
    def _linear(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
        return x @ w.T + b

    def verifier_energy(self, h_mid: Any) -> np.ndarray:
        w = self.weights
        eps = self.norm_eps
        u_mid = self._rmsnorm(np.asarray(h_mid, dtype=np.float32), w["norm_mid.weight"], eps)
        c_mid = self._silu(self._linear(u_mid, w["down_mid.weight"], w["down_mid.bias"]))
        u_high = self._rmsnorm(
            u_mid + self._linear(c_mid, w["up_mid_to_high.weight"], w["up_mid_to_high.bias"]),
            w["norm_high.weight"],
            eps,
        )
        c_high = self._silu(self._linear(u_high, w["down_high.weight"], w["down_high.bias"]))
        u_top = self._rmsnorm(
            u_high + self._linear(c_high, w["up_high_to_top.weight"], w["up_high_to_top.bias"]),
            w["norm_top.weight"],
            eps,
        )
        c_top = self._silu(self._linear(u_top, w["down_top.weight"], w["down_top.bias"]))
        feat = np.concatenate([c_mid, c_high, c_top], axis=-1)
        vh = self._silu(self._linear(feat, w["ver_fc1.weight"], w["ver_fc1.bias"]))
        vh = self._silu(self._linear(vh, w["ver_fc2.weight"], w["ver_fc2.bias"]))
        logit_fail = np.squeeze(self._linear(vh, w["ver_out.weight"], w["ver_out.bias"]), axis=-1)
        return self._softplus(logit_fail)

    def relax_and_gate(
        self,
        h_mid: Any,
        h_low: Any | None = None,
        *,
        relax_steps: int | None = None,
        boundary_indices: Sequence[int] | None = None,
    ) -> np.ndarray:
        del h_low
        arr = np.asarray(h_mid, dtype=np.float32)
        steps = int(self.relax_steps if relax_steps is None else relax_steps)
        if steps <= 0:
            return arr
        if self.prefill_boundary_only and arr.ndim >= 2 and arr.shape[1] == 1:
            self.decode_bypass_calls += 1
            return arr

        seq_len = int(arr.shape[1]) if arr.ndim >= 2 else 1
        bnd_last = (
            max(0, min(seq_len - 1, int(boundary_indices[-1])))
            if boundary_indices
            else (seq_len - 1)
        )
        h_probe = arr[:, bnd_last : bnd_last + 1, :] if arr.ndim == 3 else arr
        e_ver = self.verifier_energy(h_probe)
        self.last_e_ver = [float(x) for x in np.asarray(e_ver).reshape(-1).tolist()]
        trig_flags = (
            [ev > self.tau_e_ver for ev in self.last_e_ver]
            if self.enable_confidence_gate
            else [True] * len(self.last_e_ver)
        )
        if not any(trig_flags):
            self.gate_skip_calls += len(trig_flags)
            self.last_diagnostics = {
                "steps": 0,
                "gated_skipped": True,
                "e_ver": [round(x, 6) for x in self.last_e_ver],
                "tau_e_ver": round(self.tau_e_ver, 6),
            }
            return arr

        # Apply bounded zero-initialized gamma gate (`tanh(gamma) == 0` -> bit-exact identity)
        self.gate_trigger_calls += sum(trig_flags)
        self.gate_skip_calls += sum(not f for f in trig_flags)
        self.boundary_relax_calls += 1
        gamma = np.tanh(self.weights["gamma"]) if "gamma" in self.weights else np.zeros(arr.shape[-1], dtype=np.float32)
        out = arr.copy()
        w = self.weights
        step_sz = float(np.clip(self._softplus(w.get("raw_step_size", np.array(-2.0, dtype=np.float32))), 0.005, 0.50))
        if np.any(gamma != 0.0):
            # Bounded cortical residual shift strictly on triggered boundary positions
            for b_idx, tr in enumerate(trig_flags):
                if not tr:
                    continue
                z = out[b_idx : b_idx + 1, bnd_last : bnd_last + 1, :] if out.ndim == 3 else out
                u_mid = self._rmsnorm(z, w["norm_mid.weight"], self.norm_eps)
                c_mid = self._silu(self._linear(u_mid, w["down_mid.weight"], w["down_mid.bias"]))
                delta = step_sz * float(steps) * self._linear(c_mid, w["up_mid_to_high.weight"], w["up_mid_to_high.bias"])
                d_norm = np.linalg.norm(delta, axis=-1, keepdims=True)
                b_norm = np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-6)
                scale = np.minimum((self.max_rel_norm * b_norm) / np.maximum(d_norm, 1e-8), 1.0)
                z_new = z + gamma * (delta * scale)
                if out.ndim == 3:
                    out[b_idx : b_idx + 1, bnd_last : bnd_last + 1, :] = z_new
                else:
                    out = z_new
        self.last_diagnostics = {
            "steps": steps,
            "gated_skipped": False,
            "e_ver": [round(x, 6) for x in self.last_e_ver],
            "tau_e_ver": round(self.tau_e_ver, 6),
        }
        return out

    def gate_summary(self) -> dict[str, Any]:
        tot = self.gate_trigger_calls + self.gate_skip_calls
        return {
            "enable_confidence_gate": self.enable_confidence_gate,
            "tau_e_ver": round(self.tau_e_ver, 6),
            "gate_trigger_calls": self.gate_trigger_calls,
            "gate_skip_calls": self.gate_skip_calls,
            "trigger_rate": round(self.gate_trigger_calls / tot, 4) if tot else 0.0,
            "decode_bypass_calls": self.decode_bypass_calls,
            "boundary_relax_calls": self.boundary_relax_calls,
        }


class QATPCRefineProvider:
    """Lazy, zero-GPU-at-init ``PrefillRefinerProvider`` bridging `QAT-PC-Refine v2.1`
    (`MLXQATBoundaryPCRefine` — 15.97 MB prefill-only sidecar, `E_ver` confidence gate,
    `+8.33 pp` on live M5 Pro MLX Q4, strictly `0.00%` decode overhead).

    Never allocates GPU memory or reads `.safetensors` at `__init__`. Loads strictly on first
    prefill boundary invocation (with automatic zero-torch pure-CPU fallback when `torch` is
    absent, and injectable `engine_factory` for BYO/mock DI).
    """

    def __init__(
        self,
        weights_path: str | Path | None = None,
        *,
        config_path: str | Path | None = None,
        enable_confidence_gate: bool = True,
        tau_e_ver: float | None = None,
        relax_steps: int = 2,
        adaptive_ttc_root: str | Path = DEFAULT_ADAPTIVE_TTC_ROOT,
        engine_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.weights_path = Path(weights_path).expanduser() if weights_path else None
        self.config_path = Path(config_path).expanduser() if config_path else None
        self.enable_confidence_gate = bool(enable_confidence_gate)
        self.relax_steps = max(0, int(relax_steps))
        self.adaptive_ttc_root = Path(adaptive_ttc_root).expanduser()
        self._engine_factory = engine_factory
        self._lock = threading.RLock()
        self._engine: Any | None = None
        self._engine_backend: str = "unloaded"
        self._decode_bypass_calls: int = 0
        self._prefill_calls: int = 0
        self._triggered_calls: int = 0
        self._skipped_calls: int = 0
        self._last_e_ver: tuple[float, ...] = ()

        # Pure-CPU JSON metadata inspection (zero tensor loading!)
        self._config_meta: dict[str, Any] = self._read_config_meta_cpu()
        self.tau_e_ver = float(
            tau_e_ver
            if tau_e_ver is not None
            else self._config_meta.get("tau_e_ver", 0.430783)
        )

    def _read_config_meta_cpu(self) -> dict[str, Any]:
        c_path = self.config_path
        if c_path is None and self.weights_path is not None:
            c_path = self.weights_path.with_name("qat_pc_refine_v21_config.json")
        if c_path is not None and c_path.is_file():
            try:
                data = json.loads(c_path.read_text(encoding="utf-8"))
                return dict(data) if isinstance(data, Mapping) else {}
            except Exception:  # noqa: BLE001
                return {}
        return {}

    @property
    def refiner_name(self) -> str:
        return "qat_pc_refine_v21"

    @property
    def is_loaded(self) -> bool:
        return self._engine is not None

    def _ensure_loaded(self) -> Any:
        with self._lock:
            if self._engine is not None:
                return self._engine
            if self._engine_factory is not None:
                self._engine = self._engine_factory(
                    weights_path=self.weights_path,
                    config_path=self.config_path,
                    enable_confidence_gate=self.enable_confidence_gate,
                    tau_e_ver=self.tau_e_ver,
                )
                self._engine_backend = type(self._engine).__name__
                return self._engine

            if self.weights_path is None or not self.weights_path.is_file():
                raise FileNotFoundError(
                    f"QAT-PC-Refine v2.1 weights not found: {self.weights_path}"
                )

            root_str = str(self.adaptive_ttc_root.resolve()) if self.adaptive_ttc_root.exists() else None
            if root_str and root_str not in sys.path:
                sys.path.insert(0, root_str)
            try:
                from adaptive_ttc.qat_pc_refine_v21 import MLXQATBoundaryPCRefine

                self._engine = MLXQATBoundaryPCRefine.from_safetensors(
                    self.weights_path,
                    config_path=self.config_path,
                    enable_confidence_gate=self.enable_confidence_gate,
                    tau_e_ver=self.tau_e_ver,
                )
                self._engine_backend = "MLXQATBoundaryPCRefine"
            except ImportError:
                # Zero-torch pure-CPU safetensors loader (identical E_ver gate & 0% decode overhead)
                self._engine = _PureNumpyQATBoundaryPCRefine.from_safetensors(
                    self.weights_path,
                    config_path=self.config_path,
                    enable_confidence_gate=self.enable_confidence_gate,
                    tau_e_ver=self.tau_e_ver,
                )
                self._engine_backend = "PureNumpyQATBoundaryPCRefine"
            return self._engine

    def refine_prefill(
        self,
        h_mid: Any,
        h_low: Any | None = None,
        *,
        relax_steps: int | None = None,
        boundary_indices: Sequence[int] | None = None,
    ) -> PrefillRefineResult:
        """Apply confidence-gated prefill-only boundary relaxation (`0%` decode overhead)."""
        # STRICT 0.00% decode overhead invariant: bypass single-token decode BEFORE touching engine!
        shape = getattr(h_mid, "shape", None)
        if shape is not None and len(shape) >= 2 and int(shape[1]) == 1:
            self._decode_bypass_calls += 1
            return PrefillRefineResult(
                refined_hidden=h_mid,
                triggered=False,
                e_ver=(),
                tau_e_ver=self.tau_e_ver,
                relax_steps=0,
                decode_bypassed=True,
                metadata={"backend": self._engine_backend, "decode_overhead_pct": 0.0},
            )

        steps = self.relax_steps if relax_steps is None else max(0, int(relax_steps))
        if steps <= 0:
            self._skipped_calls += 1
            return PrefillRefineResult(
                refined_hidden=h_mid,
                triggered=False,
                e_ver=(),
                tau_e_ver=self.tau_e_ver,
                relax_steps=0,
                decode_bypassed=False,
                metadata={"backend": self._engine_backend, "reason": "relax_steps_zero"},
            )

        engine = self._ensure_loaded()
        self._prefill_calls += 1
        bnd_list = [int(i) for i in boundary_indices] if boundary_indices is not None else None
        was_numpy = isinstance(h_mid, np.ndarray)
        h_mid_in = h_mid
        h_low_in = h_low
        if self._engine_backend == "MLXQATBoundaryPCRefine" and was_numpy:
            import mlx.core as mx

            h_mid_in = mx.array(h_mid)
            if isinstance(h_low, np.ndarray):
                h_low_in = mx.array(h_low)
        refined = engine.relax_and_gate(
            h_mid_in,
            h_low_in,
            relax_steps=steps,
            boundary_indices=bnd_list,
        )
        if self._engine_backend == "MLXQATBoundaryPCRefine" and was_numpy:
            import mlx.core as mx

            mx.eval(refined)
            refined = np.asarray(refined, dtype=h_mid.dtype)
        diag = dict(getattr(engine, "last_diagnostics", {}) or {})
        raw_e = getattr(engine, "last_e_ver", diag.get("e_ver", [])) or []
        e_tuple = tuple(float(x) for x in raw_e)
        self._last_e_ver = e_tuple
        gated_skipped = bool(diag.get("gated_skipped", False))
        triggered = not gated_skipped and int(diag.get("steps", steps)) > 0
        if triggered:
            self._triggered_calls += 1
        else:
            self._skipped_calls += 1

        return PrefillRefineResult(
            refined_hidden=refined,
            triggered=triggered,
            e_ver=e_tuple,
            tau_e_ver=float(getattr(engine, "tau_e_ver", self.tau_e_ver)),
            relax_steps=int(diag.get("steps", steps if triggered else 0)),
            decode_bypassed=False,
            metadata={
                "backend": self._engine_backend,
                "gated_skipped": gated_skipped,
                "decode_overhead_pct": 0.0,
                **diag,
            },
        )

    def stats(self) -> dict[str, Any]:
        gate_sum: dict[str, Any] = {}
        if self._engine is not None and hasattr(self._engine, "gate_summary"):
            try:
                gate_sum = dict(self._engine.gate_summary())
            except Exception:  # noqa: BLE001
                gate_sum = {}
        return {
            "backend": "qat_pc_refine_v21",
            "engine_backend": self._engine_backend,
            "loaded": self.is_loaded,
            "weights_path": str(self.weights_path) if self.weights_path else None,
            "weights_ready": bool(self.weights_path is not None and self.weights_path.is_file()),
            "enable_confidence_gate": self.enable_confidence_gate,
            "tau_e_ver": round(self.tau_e_ver, 6),
            "relax_steps": self.relax_steps,
            "prefill_only": True,
            "decode_overhead_pct": 0.0,
            "prefill_calls": self._prefill_calls,
            "triggered_calls": self._triggered_calls,
            "skipped_calls": self._skipped_calls,
            "decode_bypass_calls": self._decode_bypass_calls,
            "last_e_ver": [round(x, 6) for x in self._last_e_ver],
            "gate_summary": gate_sum,
        }

    def close(self) -> None:
        with self._lock:
            self._engine = None
            self._engine_backend = "unloaded"


class WikiSSDSidecarProvider:
    """Lazy, zero-GPU-at-init ``KnowledgeSidecarProvider`` bridging B21's isolated CPU
    `SidecarWikiRetriever` (SQLite FTS5 + `sq8` mmap + Apple Accelerate AMX `NumpyBGEEmbedder`,
    `142 MB` RSS, `<1%` Metal stall, `mlx_imported=False`, zero internet).

    Never spawns the child sidecar process at `__init__` — connects strictly on first `.search()`.
    """

    def __init__(
        self,
        index_dir: str | Path | None = None,
        *,
        nprobe: int = 48,
        tau_abstain: float = 0.60,
        cpu_threads: int = 2,
        breakout_research_root: str | Path = DEFAULT_BREAKOUT_RESEARCH_ROOT,
        retriever_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.index_dir = Path(index_dir).expanduser() if index_dir else None
        self.nprobe = max(1, int(nprobe))
        self.tau_abstain = float(tau_abstain)
        self.cpu_threads = max(1, int(cpu_threads))
        self.breakout_research_root = Path(breakout_research_root).expanduser()
        self._retriever_factory = retriever_factory
        self._lock = threading.RLock()
        self._sidecar: Any | None = None
        self._queries_served: int = 0
        self._abstain_count: int = 0
        self._index_meta: dict[str, Any] = self._read_index_meta_cpu()

    def _read_index_meta_cpu(self) -> dict[str, Any]:
        if self.index_dir is None:
            return {}
        meta_path = self.index_dir / "wiki_meta.json"
        if meta_path.is_file():
            try:
                data = json.loads(meta_path.read_text(encoding="utf-8"))
                return dict(data) if isinstance(data, Mapping) else {}
            except Exception:  # noqa: BLE001
                return {}
        return {}

    @property
    def sidecar_name(self) -> str:
        return "b21_wiki_ssd_sidecar"

    @property
    def is_connected(self) -> bool:
        return self._sidecar is not None

    @property
    def index_ready(self) -> bool:
        return bool(
            self.index_dir is not None
            and (self.index_dir / "wiki_meta.json").is_file()
            and (self.index_dir / "wiki_fts.sqlite").is_file()
        )

    def _ensure_connected(self) -> Any:
        with self._lock:
            if self._sidecar is not None:
                return self._sidecar
            if self._retriever_factory is not None:
                self._sidecar = self._retriever_factory(
                    bundle_dir=self.index_dir,
                    nprobe=self.nprobe,
                    tau_abstain=self.tau_abstain,
                    cpu_threads=self.cpu_threads,
                )
                return self._sidecar

            if not self.index_ready or self.index_dir is None:
                return None

            root_str = (
                str(self.breakout_research_root.resolve())
                if self.breakout_research_root.exists()
                else None
            )
            if root_str and root_str not in sys.path:
                sys.path.insert(0, root_str)
            from breakout.wiki_ssd.retriever import SidecarWikiRetriever

            self._sidecar = SidecarWikiRetriever(
                self.index_dir,
                nprobe=self.nprobe,
                tau_abstain=self.tau_abstain,
                cpu_threads=self.cpu_threads,
            )
            return self._sidecar

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        tau_abstain: float | None = None,
    ) -> KnowledgeLookupResult:
        """Query the isolated CPU Wiki SSD sidecar and return calibrated `[P3]` results."""
        eff_tau = self.tau_abstain if tau_abstain is None else float(tau_abstain)
        sidecar = self._ensure_connected()
        self._queries_served += 1
        if sidecar is None:
            self._abstain_count += 1
            return KnowledgeLookupResult(
                query=query,
                status="NO_VERIFIED_SOURCE",
                has_evidence=False,
                s_max=0.0,
                tau_abstain=eff_tau,
                hits=(),
                latency_ms=0.0,
                provenance_tag="P3: OFFLINE_WIKI_SSD",
                metadata={
                    "reason": "wiki_ssd_index_not_configured",
                    "mlx_imported": False,
                },
            )

        raw = sidecar.retrieve(query, top_k=max(1, int(top_k)), tau_abstain=eff_tau)
        if isinstance(raw, KnowledgeLookupResult):
            if not raw.has_evidence:
                self._abstain_count += 1
            return raw

        raw_hits = getattr(raw, "hits", None)
        if raw_hits is None and isinstance(raw, Mapping):
            raw_hits = raw.get("hits", ())
        hits: list[KnowledgeHit] = []
        for h in raw_hits or ():
            if isinstance(h, KnowledgeHit):
                hits.append(h)
            elif isinstance(h, Mapping):
                hits.append(
                    KnowledgeHit(
                        title=str(h.get("title", "")),
                        text=str(h.get("text", "")),
                        support_score=float(h.get("support_score", 0.0)),
                        source=str(h.get("source", "OFFLINE_WIKI_SSD")),
                        doc_id=h.get("doc_id", ""),
                    )
                )
            else:
                hits.append(
                    KnowledgeHit(
                        title=str(getattr(h, "title", "")),
                        text=str(getattr(h, "text", "")),
                        support_score=float(getattr(h, "support_score", 0.0)),
                        source=str(getattr(h, "source", "OFFLINE_WIKI_SSD")),
                        doc_id=getattr(h, "doc_id", ""),
                    )
                )

        has_ev = bool(
            raw.get("has_evidence", False)
            if isinstance(raw, Mapping)
            else getattr(raw, "has_evidence", False)
        )
        if not has_ev:
            self._abstain_count += 1
        s_max = float(
            raw.get("s_max", 0.0) if isinstance(raw, Mapping) else getattr(raw, "s_max", 0.0)
        )
        status = str(
            raw.get("status", "VERIFIED_SOURCE" if has_ev else "NO_VERIFIED_SOURCE")
            if isinstance(raw, Mapping)
            else getattr(raw, "status", "VERIFIED_SOURCE" if has_ev else "NO_VERIFIED_SOURCE")
        )
        lat_ms = float(
            raw.get("latency_ms", 0.0)
            if isinstance(raw, Mapping)
            else getattr(raw, "latency_ms", 0.0)
        )
        return KnowledgeLookupResult(
            query=query,
            status=status,
            has_evidence=has_ev,
            s_max=s_max,
            tau_abstain=eff_tau,
            hits=tuple(hits),
            latency_ms=lat_ms,
            provenance_tag="P3: OFFLINE_WIKI_SSD",
            metadata={"mlx_imported": False, "isolated_cpu_sidecar": True},
        )

    def stats(self) -> dict[str, Any]:
        rss_mb: float | None = None
        if self._sidecar is not None and hasattr(self._sidecar, "get_rss_mb"):
            try:
                rss_mb = round(float(self._sidecar.get_rss_mb()), 2)
            except Exception:  # noqa: BLE001
                rss_mb = None
        return {
            "backend": "b21_wiki_ssd_sidecar",
            "connected": self.is_connected,
            "index_dir": str(self.index_dir) if self.index_dir else None,
            "index_ready": self.index_ready,
            "num_docs": int(self._index_meta.get("num_docs", 0)),
            "mlx_imported": False,
            "isolated_cpu_sidecar": True,
            "tau_abstain": self.tau_abstain,
            "nprobe": self.nprobe,
            "cpu_threads": self.cpu_threads,
            "queries_served": self._queries_served,
            "abstain_count": self._abstain_count,
            "sidecar_rss_mb": rss_mb,
        }

    def close(self) -> None:
        with self._lock:
            if self._sidecar is not None and hasattr(self._sidecar, "close"):
                try:
                    self._sidecar.close()
                except Exception:  # noqa: BLE001
                    pass
            self._sidecar = None


# ---------------------------------------------------------------------------
# Turn Result & ReFold Subtask Result Payloads
# ---------------------------------------------------------------------------


@dataclass
class AssistantTurnResult:
    """Structured result returned by ``UnifiedAssistant.chat_turn()`` / ``.run()``."""

    answer: str
    tool_calls: list[dict[str, Any]]
    model_used: str
    escalated: bool
    block0_sha256: str
    block0_intact: bool
    kv_policy: KVPolicyDecision
    cascade_decision: CascadeDecision
    memory_hits: list[ProvenanceBlock] = field(default_factory=list)
    conflict_resolutions: list[ConflictResolution] = field(default_factory=list)
    retrieved_tools: list[str] = field(default_factory=list)
    success: bool = True
    stop_reason: str = "completed"
    error: str | None = None
    telemetry: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "tool_calls": list(self.tool_calls),
            "model_used": self.model_used,
            "escalated": bool(self.escalated),
            "block0_sha256": self.block0_sha256,
            "block0_intact": bool(self.block0_intact),
            "kv_policy": self.kv_policy.to_dict(),
            "cascade_decision": self.cascade_decision.to_dict(),
            "memory_hits": [
                {
                    "content": b.content,
                    "trust_tier": b.trust_tier.name,
                    "source": b.source,
                    "fact_key": b.fact_key,
                    "entity_key": b.entity_key,
                    "evidence_ref": b.evidence_ref,
                }
                for b in self.memory_hits
            ],
            "conflict_resolutions": [
                {
                    "key": c.key,
                    "winning_value": c.winning_value,
                    "superseded_value": c.superseded_value,
                    "reason": c.reason,
                    "stale_superseded": c.stale_superseded,
                }
                for c in self.conflict_resolutions
            ],
            "retrieved_tools": list(self.retrieved_tools),
            "success": bool(self.success),
            "stop_reason": self.stop_reason,
            "error": self.error,
            "telemetry": dict(self.telemetry),
        }


@dataclass(frozen=True)
class SubtaskFoldReport:
    """Structured outcome from ``UnifiedAssistant.run_folded_subtask()``."""

    branch_id: str
    goal: str
    outcome: SubtaskFoldOutcome
    drop_stats: BranchDropStats
    block0_sha256: str
    block0_intact: bool
    active_branches_after: int
    parent_blocks_intact: bool
    fold_handle: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "branch_id": self.branch_id,
            "fold_handle": self.fold_handle or f"fold://{self.branch_id}",
            "goal": self.goal,
            "folded_text": self.outcome.folded_text,
            "token_count": self.outcome.token_count,
            "max_tokens": self.outcome.max_tokens,
            "truncated": self.outcome.truncated,
            "verified_findings": list(self.outcome.verified_findings),
            "cited_sources": list(self.outcome.cited_sources),
            "branch_blocks_dropped": self.drop_stats.branch_blocks_dropped,
            "branch_bytes_reclaimed": self.drop_stats.branch_bytes_reclaimed,
            "parent_tokens_reused": self.drop_stats.parent_tokens_reused,
            "parent_blocks_intact": self.parent_blocks_intact,
            "active_branches_after": self.active_branches_after,
            "block0_sha256": self.block0_sha256,
            "block0_intact": self.block0_intact,
        }


@dataclass(frozen=True)
class _CPUPrefixBlock:
    """Pure-CPU placeholder KV block for exercising real ``RadixPrefixCache`` branch lifecycle."""

    block_idx: int
    nbytes: int = 4096


# ---------------------------------------------------------------------------
# UnifiedAssistant Orchestrator (True Modular BYO-Anything Runtime)
# ---------------------------------------------------------------------------


def _call_factory_flexibly(
    factory: Callable[..., Any],
    *,
    config: AssistantStackConfig,
    workspace_root: Path,
    model: str | None = None,
    **extras: Any,
) -> Any:
    """Invoke a user-registered factory supporting 0-arg, `(config)`, or keyword signatures."""
    try:
        sig = inspect.signature(factory)
    except (TypeError, ValueError):
        return factory(config)

    params = list(sig.parameters.values())
    if not params:
        return factory()

    available: dict[str, Any] = {
        "config": config,
        "workspace_root": workspace_root,
        "model": model or config.model,
        **extras,
    }
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
    if has_var_kw:
        return factory(**available)

    accepted = {
        p.name
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    matched_kw = {k: v for k, v in available.items() if k in accepted}
    if matched_kw:
        return factory(**matched_kw)
    if len(params) == 1:
        return factory(config)
    return factory()


class UnifiedAssistant:
    """Modular, Bring-Your-Own-Model / Bring-Your-Own-Component Unified Local Assistant.

    Every subsystem (`engine`, `strong_engine`, `memory`, `cascade`, `kv_policy`,
    `adapter_manager`, `tool_registry`, `extra_tools`, `prefix_cache`) can be swapped either
    via direct constructor dependency injection OR via named plugins in `ComponentRegistry`.
    """

    def __init__(
        self,
        config: AssistantStackConfig | None = None,
        *,
        engine: ModelProvider | None = None,
        strong_engine: ModelProvider | None = None,
        memory: MemoryProvider | None = None,
        cascade: CascadeRouterProvider | None = None,
        kv_policy: KVPolicyProvider | None = None,
        adapter_manager: AdapterProvider | None = None,
        prefill_refiner: PrefillRefinerProvider | None = None,
        knowledge_sidecar: KnowledgeSidecarProvider | None = None,
        tool_registry: ToolRegistry | None = None,
        extra_tools: Sequence[ToolSpec] | None = None,
        prefix_cache: RadixPrefixCache | None = None,
        registry: ComponentRegistry | None = None,
        power_state_fn: Callable[[], ATTCSystemPowerState] | None = None,
    ) -> None:
        self.config = copy.deepcopy(config) if config is not None else AssistantStackConfig()
        self.workspace_root = Path(self.config.workspace_root).expanduser().resolve()
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        self.registry = registry or DEFAULT_COMPONENT_REGISTRY
        self._power_state_fn = power_state_fn or (
            lambda: read_apple_silicon_power_state(profile_id=self.config.hardware_profile)
        )
        self._origins: dict[str, str] = {}
        self._byo_tool_names: list[str] = []
        self._mcp_clients: list[Any] = []
        self._folded_subtask_archive: dict[str, dict[str, Any]] = {}
        self._folded_subtask_count: int = 0

        # 1. Resolve Primary Engine
        self.engine, self._origins["engine"] = self._resolve_engine(
            model_ref=self.config.model,
            backend_name=self.config.engine_backend,
            direct_override=engine,
            is_strong=False,
        )

        # 2. Resolve Optional Co-Resident Strong Engine
        self.strong_engine: ModelProvider | None = None
        if strong_engine is not None or self.config.strong_model:
            strong_ref = (
                strong_engine.model_id
                if strong_engine is not None
                else str(self.config.strong_model)
            )
            self.strong_engine, self._origins["strong_engine"] = self._resolve_engine(
                model_ref=strong_ref,
                backend_name=(
                    "custom"
                    if strong_engine is not None
                    else self.config.engine_backend
                ),
                direct_override=strong_engine,
                is_strong=True,
            )
            self.config.enable_cascade = True
        else:
            self._origins["strong_engine"] = "disabled"

        # 3. Resolve Memory Backend (ALWAYS behind EviMemWriteGate)
        self.memory, self._origins["memory"] = self._resolve_memory(direct_override=memory)

        # 4. Resolve Cascade Router (wires self.memory.should_escalate_turn into ATTCCascadeProvider!)
        self.cascade, self._origins["cascade"] = self._resolve_cascade(direct_override=cascade)

        # 5. Resolve KV Policy (enforces KVPrecisionGuard Q8 rule for B > 1 reasoning)
        self.kv_policy, self._origins["kv_policy"] = self._resolve_kv_policy(
            direct_override=kv_policy
        )

        # 6. Resolve Adapter Manager
        self.adapter_manager, self._origins["adapter_manager"] = self._resolve_adapter_manager(
            direct_override=adapter_manager
        )

        # 6b. Resolve Optional Pluggable Prefill Refiner (`QAT-PC-Refine v2.1`) & Knowledge Sidecar (`B21`)
        self.prefill_refiner, self._origins["prefill_refiner"] = self._resolve_prefill_refiner(
            direct_override=prefill_refiner
        )
        self.knowledge_sidecar, self._origins["knowledge_sidecar"] = (
            self._resolve_knowledge_sidecar(direct_override=knowledge_sidecar)
        )

        # 7. Resolve Tools + BYO Tool Plugins + optional read-only `search_wiki_offline` + DynamicToolRouter
        self.tool_registry, self._origins["tools"] = self._resolve_tools(
            direct_registry=tool_registry,
            extra_tools=extra_tools,
        )
        if self.knowledge_sidecar is not None:
            self._register_wiki_sidecar_tool(self.tool_registry)
        if self.config.enable_web_tools:
            self._register_web_tools(self.tool_registry)
        self.tool_router: DynamicToolRouter | None = (
            DynamicToolRouter(max_active_tools=12, min_tools_for_routing=13)
            if self.config.enable_dynamic_tool_router
            else None
        )

        # 8. Prefix Cache for ReFold Branch-and-Drop (pure-CPU safe, zero SSD writes by default)
        self.prefix_cache = prefix_cache or RadixPrefixCache(
            block_size=256,
            cold_dir=None,
            max_ssd_bytes=0,
        )

        # 9. Build Immutable Block 0 (PrefixLockedSession):
        #    DEFAULT_AGENT_SYSTEM_PROMPT + PROVENANCE_TRUST_POLICY_PROMPT + frozen L0 + Block 0 tools
        self._frozen_l0_profile: str = self.memory.snapshot_l0_profile()
        base_sys = (
            self.config.system_prompt
            if self.config.system_prompt is not None
            else DEFAULT_AGENT_SYSTEM_PROMPT
        )
        if PROVENANCE_TRUST_POLICY_PROMPT not in base_sys:
            composed_sys = f"{base_sys.strip()}\n\n{PROVENANCE_TRUST_POLICY_PROMPT}"
        else:
            composed_sys = base_sys.strip()
        self._composed_system_prompt: str = composed_sys

        all_tool_schemas = self.tool_registry.to_openai_tools()
        if self.tool_router is not None and self.tool_router.should_route(all_tool_schemas):
            self._block0_tools = self.tool_router.pinned_core_tools(all_tool_schemas)
        else:
            self._block0_tools = all_tool_schemas

        self.session = PrefixLockedSession(
            system_prompt=self._composed_system_prompt,
            tools=self._block0_tools,
            pinned_memory=self._frozen_l0_profile,
            block_size=256,
        )
        self._initial_block0_sha256: str = self.session.prefix_sha256
        self._turn_count: int = 0

    # --- Component Resolution Helpers ---

    def _resolve_engine(
        self,
        *,
        model_ref: str,
        backend_name: str,
        direct_override: ModelProvider | None,
        is_strong: bool,
    ) -> tuple[ModelProvider, str]:
        if direct_override is not None:
            if not isinstance(direct_override, ModelProvider):
                raise TypeError(
                    f"Provided engine {type(direct_override).__name__} does not satisfy ModelProvider."
                )
            return direct_override, "byo_instance"

        # Registry lookup by backend_name OR exact model_ref (enables `model="my-inkling-v1"`!)
        for lookup_key in (backend_name, model_ref):
            if lookup_key and lookup_key not in ("auto", "sg_metal", "mlx", "openai_http", "custom"):
                entry = self.registry.get_engine_factory(lookup_key)
                if entry is not None:
                    inst = (
                        entry
                        if isinstance(entry, ModelProvider)
                        else _call_factory_flexibly(
                            entry,
                            config=self.config,
                            workspace_root=self.workspace_root,
                            model=model_ref,
                            is_strong=is_strong,
                        )
                    )
                    if not isinstance(inst, ModelProvider):
                        raise TypeError(
                            f"Registered engine {lookup_key!r} returned {type(inst).__name__}, "
                            "which does not satisfy ModelProvider."
                        )
                    return inst, "byo_registry"

        # OpenAI-compatible HTTP endpoint detection
        is_http_url = model_ref.startswith(("http://", "https://"))
        if backend_name == "openai_http" or self.config.base_url or is_http_url:
            if is_http_url and not self.config.base_url:
                base_url = model_ref
                effective_model = str(self.config.extra.get("remote_model_id", "default"))
            else:
                base_url = self.config.base_url or "http://127.0.0.1:8080/v1"
                effective_model = model_ref
            return (
                OpenAIHTTPEngineProvider(
                    model_id=effective_model,
                    base_url=base_url,
                    api_key=self.config.api_key,
                ),
                "builtin",
            )

        if backend_name == "custom":
            raise ValueError(
                f"engine_backend='custom' requires passing `engine=` or registering "
                f"{model_ref!r} in ComponentRegistry."
            )

        if backend_name not in ("auto", "sg_metal", "mlx"):
            raise ValueError(
                f"Unknown engine_backend {backend_name!r}: not a built-in backend "
                "('auto', 'sg_metal', 'mlx', 'openai_http') and not registered in ComponentRegistry."
            )

        return (
            LocalAutoEngineProvider(
                model_id=model_ref,
                preferred_backend=backend_name,  # type: ignore[arg-type]
                kv_cache_mode=self.config.kv_cache_mode,
                adapter_path=None if is_strong else self.config.adapter_path,
                adapter_fuse_mode="none" if is_strong else self.config.adapter_fuse_mode,
                drafter_path=None if is_strong else self.config.drafter_path,
                workspace_root=self.workspace_root,
            ),
            "builtin",
        )

    def _resolve_memory(
        self,
        *,
        direct_override: MemoryProvider | None,
    ) -> tuple[MemoryProvider, str]:
        if direct_override is not None:
            if not isinstance(direct_override, MemoryProvider):
                raise TypeError(
                    f"Provided memory {type(direct_override).__name__} does not satisfy MemoryProvider."
                )
            return direct_override, "byo_instance"

        choice = str(self.config.memory_backend or "auto").strip()
        if choice not in ("auto", "sg_context", "builtin", "none", "custom"):
            entry = self.registry.get_memory_factory(choice)
            if entry is not None:
                inst = (
                    entry
                    if isinstance(entry, MemoryProvider)
                    else _call_factory_flexibly(
                        entry,
                        config=self.config,
                        workspace_root=self.workspace_root,
                    )
                )
                if not isinstance(inst, MemoryProvider):
                    raise TypeError(
                        f"Registered memory provider {choice!r} returned {type(inst).__name__}, "
                        "which does not satisfy MemoryProvider."
                    )
                return inst, "byo_registry"
            raise ValueError(
                f"Unknown memory_backend {choice!r}: register it in ComponentRegistry or use "
                "'auto', 'sg_context', 'builtin', or 'none'."
            )

        if choice == "custom":
            raise ValueError(
                "memory_backend='custom' requires passing `memory=` or registering a named backend."
            )

        if choice == "none":
            return NullMemoryProvider(), "builtin"

        mem_root = (
            Path(self.config.memory_dir).expanduser().resolve()
            if self.config.memory_dir
            else (self.workspace_root / ".sg_assistant" / "memory")
        )

        if choice == "builtin":
            return BuiltInMemoryProvider(root_dir=mem_root), "builtin"

        eff_global_db = (
            self.config.global_user_db_path
            if self.config.global_user_db_path is not None
            else os.environ.get("SG_GLOBAL_USER_DB_PATH")
        )
        eff_profile_md = (
            self.config.profile_md_path
            if self.config.profile_md_path is not None
            else os.environ.get("SG_USER_PROFILE_MD_PATH")
        )

        if choice == "sg_context":
            return (
                SGContextMemoryProvider(
                    db_path=mem_root / "sg_context.sqlite",
                    fallback_to_builtin=True,
                    fallback_dir=mem_root / "builtin",
                    global_user_db_path=eff_global_db,
                    profile_md_path=eff_profile_md,
                    repo_root=self.workspace_root,
                ),
                "builtin",
            )

        # choice == "auto"
        if SGContextMemoryProvider.is_available():
            return (
                SGContextMemoryProvider(
                    db_path=mem_root / "sg_context.sqlite",
                    fallback_to_builtin=True,
                    fallback_dir=mem_root / "builtin",
                    global_user_db_path=eff_global_db,
                    profile_md_path=eff_profile_md,
                    repo_root=self.workspace_root,
                ),
                "builtin",
            )
        return BuiltInMemoryProvider(root_dir=mem_root), "builtin"

    def _resolve_cascade(
        self,
        *,
        direct_override: CascadeRouterProvider | None,
    ) -> tuple[CascadeRouterProvider, str]:
        if direct_override is not None:
            if not isinstance(direct_override, CascadeRouterProvider):
                raise TypeError(
                    f"Provided cascade {type(direct_override).__name__} does not satisfy "
                    "CascadeRouterProvider."
                )
            return direct_override, "byo_instance"

        choice = str(self.config.cascade_backend or "auto").strip()
        if choice not in ("auto", "attc", "passthrough"):
            entry = self.registry.get_cascade_factory(choice)
            if entry is not None:
                inst = (
                    entry
                    if isinstance(entry, CascadeRouterProvider)
                    else _call_factory_flexibly(
                        entry,
                        config=self.config,
                        workspace_root=self.workspace_root,
                    )
                )
                if not isinstance(inst, CascadeRouterProvider):
                    raise TypeError(
                        f"Registered cascade {choice!r} does not satisfy CascadeRouterProvider."
                    )
                return inst, "byo_registry"
            raise ValueError(f"Unknown cascade_backend {choice!r}.")

        if (choice == "attc") or (
            choice == "auto" and (self.config.enable_cascade or self.strong_engine is not None)
        ):
            strong_id = (
                self.strong_engine.model_id
                if self.strong_engine is not None
                else (self.config.strong_model or "gemma4-26b")
            )
            strong_w = (
                self.strong_engine.capabilities.weights_gib
                if self.strong_engine is not None
                else None
            )
            return (
                ATTCCascadeProvider(
                    fast_model=self.engine.model_id,
                    strong_model=strong_id,
                    fast_weights_gib=self.engine.capabilities.weights_gib,
                    strong_weights_gib=strong_w,
                    hardware_profile=self.config.hardware_profile,
                    target_escalation_rate=self.config.cascade_target_escalation_rate,
                    enforce_rate_cap=self.config.cascade_enforce_rate_cap,
                    power_state_fn=self._power_state_fn,
                    memory_escalation_fn=(
                        self.memory.should_escalate_turn
                        if hasattr(self.memory, "should_escalate_turn")
                        else None
                    ),
                ),
                "builtin",
            )

        return PassthroughCascadeProvider(), "builtin"

    def _resolve_kv_policy(
        self,
        *,
        direct_override: KVPolicyProvider | None,
    ) -> tuple[KVPolicyProvider, str]:
        if direct_override is not None:
            if not isinstance(direct_override, KVPolicyProvider):
                raise TypeError(
                    f"Provided kv_policy {type(direct_override).__name__} does not satisfy "
                    "KVPolicyProvider."
                )
            return direct_override, "byo_instance"

        choice = str(self.config.kv_policy_backend or "default").strip()
        if choice != "default":
            entry = self.registry.get_kv_policy_factory(choice)
            if entry is not None:
                inst = (
                    entry
                    if isinstance(entry, KVPolicyProvider)
                    else _call_factory_flexibly(
                        entry,
                        config=self.config,
                        workspace_root=self.workspace_root,
                    )
                )
                if not isinstance(inst, KVPolicyProvider):
                    raise TypeError(
                        f"Registered kv_policy {choice!r} does not satisfy KVPolicyProvider."
                    )
                return inst, "byo_registry"
            raise ValueError(f"Unknown kv_policy_backend {choice!r}.")

        arch_raw = self.engine.capabilities.architecture
        arch: Literal["dense", "moe", "hybrid_deltanet", "hybrid_conv"] = (
            arch_raw
            if arch_raw in ("dense", "moe", "hybrid_deltanet", "hybrid_conv")
            else "dense"
        )
        return (
            DefaultKVPolicyProvider(
                requested_mode=self.config.kv_cache_mode,
                architecture=arch,
            ),
            "builtin",
        )

    def _resolve_adapter_manager(
        self,
        *,
        direct_override: AdapterProvider | None,
    ) -> tuple[AdapterProvider, str]:
        if direct_override is not None:
            if not isinstance(direct_override, AdapterProvider):
                raise TypeError(
                    f"Provided adapter_manager {type(direct_override).__name__} does not satisfy "
                    "AdapterProvider."
                )
            return direct_override, "byo_instance"

        choice = str(self.config.adapter_backend or "default").strip()
        if choice != "default":
            entry = self.registry.get_adapter_factory(choice)
            if entry is not None:
                inst = (
                    entry
                    if isinstance(entry, AdapterProvider)
                    else _call_factory_flexibly(
                        entry,
                        config=self.config,
                        workspace_root=self.workspace_root,
                    )
                )
                if not isinstance(inst, AdapterProvider):
                    raise TypeError(
                        f"Registered adapter provider {choice!r} does not satisfy AdapterProvider."
                    )
                return inst, "byo_registry"
            raise ValueError(f"Unknown adapter_backend {choice!r}.")

        return (
            LocalAdapterProvider(
                adapter_path=self.config.adapter_path,
                fuse_mode=self.config.adapter_fuse_mode,
            ),
            "builtin",
        )

    def _resolve_prefill_refiner(
        self,
        *,
        direct_override: PrefillRefinerProvider | None,
    ) -> tuple[PrefillRefinerProvider | None, str]:
        if direct_override is not None:
            if not isinstance(direct_override, PrefillRefinerProvider):
                raise TypeError(
                    f"Provided prefill_refiner {type(direct_override).__name__} does not satisfy "
                    "PrefillRefinerProvider."
                )
            return direct_override, "byo_instance"

        choice = str(self.config.prefill_refiner_backend or "auto").strip()
        if choice not in ("auto", "qat_pc_refine_v21", "none"):
            entry = self.registry.get_prefill_refiner_factory(choice)
            if entry is not None:
                inst = (
                    entry
                    if isinstance(entry, PrefillRefinerProvider)
                    else _call_factory_flexibly(
                        entry,
                        config=self.config,
                        workspace_root=self.workspace_root,
                    )
                )
                if not isinstance(inst, PrefillRefinerProvider):
                    raise TypeError(
                        f"Registered prefill_refiner {choice!r} does not satisfy "
                        "PrefillRefinerProvider."
                    )
                return inst, "byo_registry"
            raise ValueError(f"Unknown prefill_refiner_backend {choice!r}.")

        if choice == "none" or (
            not self.config.enable_prefill_refiner and not self.config.prefill_refiner_path
        ):
            return None, "disabled"

        return (
            QATPCRefineProvider(
                weights_path=self.config.prefill_refiner_path,
                tau_e_ver=self.config.prefill_refiner_tau_e_ver,
                relax_steps=self.config.prefill_refiner_relax_steps,
            ),
            "builtin",
        )

    def _resolve_knowledge_sidecar(
        self,
        *,
        direct_override: KnowledgeSidecarProvider | None,
    ) -> tuple[KnowledgeSidecarProvider | None, str]:
        if direct_override is not None:
            if not isinstance(direct_override, KnowledgeSidecarProvider):
                raise TypeError(
                    f"Provided knowledge_sidecar {type(direct_override).__name__} does not satisfy "
                    "KnowledgeSidecarProvider."
                )
            return direct_override, "byo_instance"

        choice = str(self.config.wiki_sidecar_backend or "auto").strip()
        if choice not in ("auto", "wiki_ssd", "none"):
            entry = self.registry.get_knowledge_sidecar_factory(choice)
            if entry is not None:
                inst = (
                    entry
                    if isinstance(entry, KnowledgeSidecarProvider)
                    else _call_factory_flexibly(
                        entry,
                        config=self.config,
                        workspace_root=self.workspace_root,
                    )
                )
                if not isinstance(inst, KnowledgeSidecarProvider):
                    raise TypeError(
                        f"Registered knowledge_sidecar {choice!r} does not satisfy "
                        "KnowledgeSidecarProvider."
                    )
                return inst, "byo_registry"
            raise ValueError(f"Unknown wiki_sidecar_backend {choice!r}.")

        if choice == "none" or (
            not self.config.enable_wiki_sidecar and not self.config.wiki_ssd_index_dir
        ):
            return None, "disabled"

        return (
            WikiSSDSidecarProvider(
                index_dir=self.config.wiki_ssd_index_dir,
                nprobe=self.config.wiki_nprobe,
                tau_abstain=self.config.wiki_tau_abstain,
                cpu_threads=self.config.wiki_cpu_threads,
            ),
            "builtin",
        )

    def _register_wiki_sidecar_tool(self, reg: ToolRegistry) -> None:
        """Expose read-only `search_wiki_offline(query, top_k=5)` strictly injecting grounded
        `[P3: OFFLINE_WIKI_SSD]` citations at the conversation tail (Block 0 stays immutable!).
        """
        sidecar = self.knowledge_sidecar
        if sidecar is None:
            return

        def _handle_wiki_search(args: dict[str, Any]) -> dict[str, Any]:
            q = str(args.get("query", "")).strip()
            top_k = max(1, min(10, int(args.get("top_k", 5))))
            res = sidecar.search(q, top_k=top_k)
            return {
                **res.to_dict(),
                "formatted_context": res.format_p3_context(),
            }

        spec = ToolSpec(
            name="search_wiki_offline",
            description=(
                "Search the offline local Wikipedia SSD index (isolated Accelerate CPU sidecar, "
                "zero internet) and return grounded [P3: OFFLINE_WIKI_SSD] citations or "
                "[NO_VERIFIED_SOURCE]."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Concise factual lookup query.",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Maximum passages to return (1-10, default 5).",
                        "default": 5,
                    },
                },
                "required": ["query"],
            },
            handler=_handle_wiki_search,
            read_only=True,
            source="wiki_ssd_sidecar",
        )
        reg.register(spec, overwrite=True)
        if "search_wiki_offline" not in self._byo_tool_names:
            self._byo_tool_names.append("search_wiki_offline")

    def search_wiki_offline(
        self,
        query: str,
        *,
        top_k: int = 5,
        tau_abstain: float | None = None,
    ) -> KnowledgeLookupResult:
        """Query the attached offline Wiki SSD knowledge sidecar directly."""
        if self.knowledge_sidecar is None:
            return KnowledgeLookupResult(
                query=query,
                status="NO_VERIFIED_SOURCE",
                has_evidence=False,
                s_max=0.0,
                tau_abstain=self.config.wiki_tau_abstain if tau_abstain is None else float(tau_abstain),
                hits=(),
                metadata={"reason": "wiki_sidecar_disabled"},
            )
        return self.knowledge_sidecar.search(query, top_k=top_k, tau_abstain=tau_abstain)

    def _register_web_tools(self, reg: ToolRegistry) -> None:
        """Register read-only ``web_search`` and ``web_fetch`` wired to offline Wiki fallback."""
        registered = reg.register_web_tools(
            offline_wiki_fn=lambda q: self.search_wiki_offline(q, top_k=10),
            overwrite=True,
        )
        for name in registered:
            if name not in self._byo_tool_names:
                self._byo_tool_names.append(name)

    def web_search(
        self,
        query: str,
        *,
        max_results: int = 5,
        region: str = "wt-wt",
        timeout_s: float = 8.0,
        providers: Sequence[str] | None = None,
        http_client: Any | None = None,
    ) -> dict[str, Any]:
        """Search the live web with automatic Airplane-Mode fallback to ``search_wiki_offline``."""
        from sg_infer.harness.web_search import web_search as _harness_web_search

        return _harness_web_search(
            query,
            max_results=max_results,
            region=region,
            timeout_s=timeout_s,
            offline_wiki_fn=lambda q: self.search_wiki_offline(q, top_k=max_results),
            http_client=http_client,
            providers=providers,
        )

    def web_fetch(
        self,
        url: str,
        *,
        max_chars: int = 8000,
        timeout_s: float = 10.0,
        max_bytes: int = 2_000_000,
        resolve_dns_fn: Any | None = None,
        http_client: Any | None = None,
    ) -> dict[str, Any]:
        """Fetch and extract readable Markdown from a public URL with strict SSRF protection."""
        from sg_infer.harness.web_search import web_fetch as _harness_web_fetch

        return _harness_web_fetch(
            url,
            max_chars=max_chars,
            timeout_s=timeout_s,
            max_bytes=max_bytes,
            resolve_dns_fn=resolve_dns_fn,
            http_client=http_client,
        )

    def _resolve_tools(
        self,
        *,
        direct_registry: ToolRegistry | None,
        extra_tools: Sequence[ToolSpec] | None,
    ) -> tuple[ToolRegistry, str]:
        if direct_registry is not None:
            reg = direct_registry
            origin = "byo_instance"
        else:
            reg = ToolRegistry(ToolPolicy(workspace_root=self.workspace_root), include_builtin=True)
            origin = "builtin"

        # Register named tool plugins from ComponentRegistry
        for plugin_name in self.config.tool_plugins:
            plugin = self.registry.get_tool_plugin(plugin_name)
            if plugin is None:
                raise KeyError(f"Tool plugin {plugin_name!r} is not registered in ComponentRegistry.")
            self._attach_tool_plugin(reg, plugin)
            if origin == "builtin":
                origin = "builtin+byo_plugins"

        # Register directly injected ToolSpecs
        if extra_tools:
            for spec in extra_tools:
                reg.register(spec, overwrite=True)
                self._byo_tool_names.append(spec.name)
            if origin == "builtin":
                origin = "builtin+byo_tools"

        return reg, origin

    def _attach_tool_plugin(self, reg: ToolRegistry, plugin: Any) -> None:
        if isinstance(plugin, ToolSpec):
            reg.register(plugin, overwrite=True)
            self._byo_tool_names.append(plugin.name)
            return
        if hasattr(plugin, "register_tools") and callable(plugin.register_tools):
            names = plugin.register_tools(reg)
            if isinstance(names, Sequence):
                self._byo_tool_names.extend(str(n) for n in names)
            return
        if callable(plugin):
            produced = _call_factory_flexibly(
                plugin,
                config=self.config,
                workspace_root=self.workspace_root,
                registry=reg,
            )
            if isinstance(produced, ToolSpec):
                reg.register(produced, overwrite=True)
                self._byo_tool_names.append(produced.name)
            elif isinstance(produced, Sequence):
                for item in produced:
                    if isinstance(item, ToolSpec):
                        reg.register(item, overwrite=True)
                        self._byo_tool_names.append(item.name)
            return
        if isinstance(plugin, Sequence):
            for item in plugin:
                if isinstance(item, ToolSpec):
                    reg.register(item, overwrite=True)
                    self._byo_tool_names.append(item.name)

    def connect_mcp_servers(self) -> list[str]:
        """Connect configured stdio MCP servers and bind their tools into ``self.tool_registry``."""
        if not self.config.mcp_servers:
            return []
        from sg_infer.harness.mcp_client import MCPStdioClient

        bound_names: list[str] = []
        for idx, srv in enumerate(self.config.mcp_servers):
            name = str(srv.get("name") or f"mcp_{idx}")
            command = srv.get("command")
            if not command:
                continue
            cmd_list = [command] if isinstance(command, str) else list(command)
            if isinstance(srv.get("args"), list):
                cmd_list.extend(str(a) for a in srv["args"])
            client = MCPStdioClient(
                server_name=name,
                command=cmd_list,
                cwd=srv.get("cwd") or str(self.workspace_root),
                env=srv.get("env"),
            )
            client.start()
            registered = client.register_into_registry(self.tool_registry)
            self._mcp_clients.append(client)
            bound_names.extend(registered)
            self._byo_tool_names.extend(registered)
        return bound_names

    # --- Immutable Prefix Properties & Memory Helpers ---

    @property
    def block0_sha256(self) -> str:
        """SHA-256 fingerprint of immutable Block 0 (system + provenance policy + L0 + pinned tools)."""
        return self.session.prefix_sha256

    def refresh_session_prefix(
        self,
        *,
        clear_messages: bool = True,
        refresh_memory: bool = True,
    ) -> str:
        """Rebuild immutable Block 0 strictly at a session boundary (NEVER call mid-session!)."""
        prior_messages = [] if clear_messages else self.session.history
        if (
            refresh_memory
            and hasattr(self.memory, "refresh_l0_snapshot")
            and callable(self.memory.refresh_l0_snapshot)
        ):
            self._frozen_l0_profile = str(self.memory.refresh_l0_snapshot())
        else:
            self._frozen_l0_profile = str(self.memory.snapshot_l0_profile())

        self.session = PrefixLockedSession(
            system_prompt=self._composed_system_prompt,
            tools=self._block0_tools,
            pinned_memory=self._frozen_l0_profile,
            block_size=256,
            initial_messages=prior_messages if prior_messages else None,
        )
        self._initial_block0_sha256 = self.session.prefix_sha256
        return self._initial_block0_sha256

    def consolidate_and_refresh_session(
        self,
        session_id: str,
        *,
        sync_markdown: bool = True,
        clear_messages: bool = True,
    ) -> dict[str, Any]:
        """Run session-boundary profile consolidation and rebuild Block 0 for the next session."""
        prev_sha = self.block0_sha256
        consolidation_payload: Any = None
        if hasattr(self.memory, "consolidate_session") and callable(
            self.memory.consolidate_session
        ):
            raw_res = self.memory.consolidate_session(
                session_id,
                sync_markdown=sync_markdown,
            )
            if hasattr(raw_res, "to_dict") and callable(raw_res.to_dict):
                consolidation_payload = raw_res.to_dict()
            elif isinstance(raw_res, Mapping):
                consolidation_payload = dict(raw_res)
            else:
                consolidation_payload = raw_res

        new_sha = self.refresh_session_prefix(clear_messages=clear_messages)
        return {
            "session_id": session_id,
            "consolidation": consolidation_payload,
            "previous_block0_sha256": prev_sha,
            "block0_sha256": new_sha,
            "prefix_changed": new_sha != prev_sha,
            "messages_cleared": bool(clear_messages),
        }

    def remember(
        self,
        key: str,
        value: str,
        *,
        evidence_source: EvidenceSource | str,
        evidence_ref: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> WriteGateDecision:
        """Write a fact through ``self.memory`` strictly enforced by ``EviMemWriteGate``."""
        return self.memory.write_fact(
            key,
            value,
            evidence_source=evidence_source,
            evidence_ref=evidence_ref,
            metadata=metadata,
        )

    write_memory_fact = remember

    # --- Core Turn Execution ---

    def _make_completion_fn(
        self,
        provider: ModelProvider,
        captured: list[CompletionResponse],
        kv_decision: KVPolicyDecision,
        *,
        images: Sequence[Any] | None = None,
    ) -> Callable[..., CompletionResponse]:
        pending_images: list[Any] | None = list(images) if images else None

        def _complete(
            messages: Sequence[dict[str, Any]],
            tools: Sequence[dict[str, Any]] | None = None,
            max_tokens: int = 1024,
            temperature: float = 0.0,
            reasoning_effort: str | None = None,
            **kwargs: Any,
        ) -> CompletionResponse:
            nonlocal pending_images
            call_kwargs = dict(kwargs)
            if pending_images:
                call_kwargs["images"] = pending_images
                pending_images = None
            resp = provider.complete(
                messages,
                tools=tools,
                max_tokens=max_tokens,
                temperature=temperature,
                effort=reasoning_effort,
                kv_mode=kv_decision.effective_mode,
                **call_kwargs,
            )
            captured.append(resp)
            return resp

        return _complete

    async def _run_agent_pass(
        self,
        *,
        provider: ModelProvider,
        prompt_text: str,
        original_user_prompt: str,
        initial_messages: list[dict[str, Any]],
        kv_decision: KVPolicyDecision,
        max_turns: int,
        on_event: Any | None = None,
        readonly_only: bool = False,
        images: Sequence[Any] | None = None,
    ) -> tuple[AgentRunResult, list[CompletionResponse], list[str]]:
        captured: list[CompletionResponse] = []
        agent = SGAgent(
            completion_fn=self._make_completion_fn(
                provider, captured, kv_decision, images=images
            ),
            model=provider.model_id,
            system_prompt=self.session.frozen_prefix.rendered_system_content,
            tool_registry=self.tool_registry,
            tool_router=self.tool_router,
            workspace_root=self.workspace_root,
            max_turns=max_turns,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
            readonly_only=readonly_only,
            # Check file-write intent strictly against original user prompt (never recalled memory!)
            enforce_requested_file_writes=(
                (not readonly_only) and _prompt_requests_file_output(original_user_prompt)
            ),
            initial_messages=initial_messages,
            fetch_server_telemetry=False,
            on_event=on_event,
        )
        try:
            res = await agent.run(prompt_text)
            retrieved = list(agent.last_retrieved_tool_names)
            return res, captured, retrieved
        finally:
            await agent.aclose()

    @staticmethod
    def _extract_tool_call_dicts(run_res: AgentRunResult) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for turn in run_res.turns:
            for rec in turn.tool_records:
                out.append(rec.to_dict())
        return out

    async def achat_turn(
        self,
        user_prompt: str,
        *,
        batch_size: int | None = None,
        context_tokens: int | None = None,
        is_reasoning: bool = False,
        task_hint: str | None = None,
        max_turns: int | None = None,
        live_evidence: Sequence[ProvenanceBlock] | None = None,
        power_state: ATTCSystemPowerState | None = None,
        on_event: Any | None = None,
        images: Sequence[Any] | None = None,
        observe_memory: bool = True,
        session_id: str | None = None,
    ) -> AssistantTurnResult:
        """Execute one full modular assistant turn asynchronously."""
        t0 = time.perf_counter()
        self._turn_count += 1
        turn_limit = max(1, int(max_turns)) if max_turns is not None else self.config.max_turns
        turn_images: list[Any] | None = list(images) if images else None

        # 1. Recall relevant memories & resolve live evidence / provenance conflicts (tail-injected!)
        recalled = self.memory.recall(
            user_prompt,
            top_k=6,
            min_trust=TrustTier.L1_EPISODIC_NOTE,
        )
        if live_evidence:
            resolved_blocks, conflicts = self.memory.resolve_live_evidence(
                live_evidence,
                recalled,
                auto_supersede=True,
            )
        else:
            resolved_blocks, conflicts = self.memory.resolve_conflicts(recalled)

        if resolved_blocks:
            rendered_mem = "\n".join(format_provenance_block(blk) for blk in resolved_blocks)
            effective_prompt = (
                f"{user_prompt}\n\n<recalled_memory>\n{rendered_mem}\n</recalled_memory>"
            )
        else:
            effective_prompt = user_prompt

        # 2. Sample power state & select KV policy (enforces KVPrecisionGuard Q8 rule)
        ps = power_state if power_state is not None else self._power_state_fn()
        est_ctx_tokens = (
            int(context_tokens)
            if context_tokens is not None
            else (len(self.session.tokenize_prompt()) + max(1, len(effective_prompt) // 4))
        )
        eff_batch = int(batch_size) if batch_size is not None else int(self.config.batch_size)
        kv_decision = self.kv_policy.select_kv_policy(
            context_tokens=est_ctx_tokens,
            batch_size=eff_batch,
            is_reasoning=bool(is_reasoning),
            power_state=ps,
        )

        # Snapshot pre-turn append-only messages (immutable Block 0 + prior turns)
        pre_turn_messages = self.session.build_messages()
        pre_count = len(pre_turn_messages)

        # 3. Execute fast engine through SGAgent (6-dialect tools, search_docs, syntax guard, router)
        fast_res, fast_completions, retrieved_tools = await self._run_agent_pass(
            provider=self.engine,
            prompt_text=effective_prompt,
            original_user_prompt=user_prompt,
            initial_messages=copy.deepcopy(pre_turn_messages),
            kv_decision=kv_decision,
            max_turns=turn_limit,
            on_event=on_event,
            images=turn_images,
        )

        # Assemble final CompletionResponse for CascadeRouterProvider
        last_comp = fast_completions[-1] if fast_completions else CompletionResponse(
            content=fast_res.final_answer,
            model=self.engine.model_id,
        )
        fast_check_resp = CompletionResponse(
            content=fast_res.final_answer,
            reasoning_content=last_comp.reasoning_content,
            tool_calls=last_comp.tool_calls,
            finish_reason=last_comp.finish_reason,
            model=self.engine.model_id,
            prompt_tokens=fast_res.total_prompt_tokens,
            completion_tokens=fast_res.total_completion_tokens,
            cached_tokens=fast_res.total_cached_tokens,
            decode_tok_s=fast_res.mean_decode_tok_s,
            token_logprobs=last_comp.token_logprobs,
            token_entropies=last_comp.token_entropies,
            metadata=last_comp.metadata,
        )

        # 4. Evaluate cascade router & escalate cleanly to strong_engine when triggered
        cascade_decision = self.cascade.decide(
            user_prompt,
            fast_response=fast_check_resp,
            power_state=ps,
            metadata={
                "task_hint": task_hint,
                "batch_size": eff_batch,
                "tool_errors": fast_res.total_tool_errors,
                "agent_failed": not fast_res.success,
                "recovered": fast_res.success,
                "trust_conflicts": len(conflicts),
                "folded_subtasks": self._folded_subtask_count,
                "epistemic_confidence": last_comp.metadata.get("epistemic_confidence"),
            },
        )

        escalated = False
        active_res = fast_res
        model_used = self.engine.model_id

        if cascade_decision.escalate and self.strong_engine is not None:
            escalated = True
            strong_res, _strong_comps, strong_retrieved = await self._run_agent_pass(
                provider=self.strong_engine,
                prompt_text=effective_prompt,
                original_user_prompt=user_prompt,
                initial_messages=copy.deepcopy(pre_turn_messages),
                kv_decision=kv_decision,
                max_turns=turn_limit,
                on_event=on_event,
                images=turn_images,
            )
            active_res = strong_res
            model_used = self.strong_engine.model_id
            if strong_retrieved:
                retrieved_tools = strong_retrieved

        # 5. Append winning turn strictly to session tail & verify immutable Block 0
        for msg in active_res.transcript[pre_count:]:
            if msg.get("role") != "system":
                self.session.append_message(msg)

        turn_prefix_metrics = self.session.record_turn_snapshot()
        block0_intact = (
            self.session.prefix_sha256 == self._initial_block0_sha256
            and self.session.verify_prefix_invariant()
            and turn_prefix_metrics.immutable_prefix_intact
        )

        memory_events: list[dict[str, Any]] = []
        if (
            observe_memory
            and hasattr(self.memory, "observe_turn")
            and callable(self.memory.observe_turn)
        ):
            try:
                obs = self.memory.observe_turn(
                    user_prompt,
                    active_res.final_answer,
                    session_id=session_id or f"ua_{id(self)}",
                )
                raw_events = (
                    obs.get("events")
                    if isinstance(obs, Mapping)
                    else getattr(obs, "events", None)
                )
                if raw_events:
                    memory_events = [
                        ev.to_dict() if hasattr(ev, "to_dict") else dict(ev)
                        for ev in raw_events
                    ]
            except Exception:  # noqa: BLE001
                pass

        wall_ms = (time.perf_counter() - t0) * 1000.0
        telemetry = {
            "turn_number": self._turn_count,
            "wall_clock_ms": round(wall_ms, 3),
            "agent_turns": len(active_res.turns),
            "prompt_tokens": active_res.total_prompt_tokens,
            "completion_tokens": active_res.total_completion_tokens,
            "cached_tokens": active_res.total_cached_tokens,
            "prefix_reuse_rate": round(turn_prefix_metrics.reuse_rate, 4),
            "fast_model": self.engine.model_id,
            "strong_model": self.strong_engine.model_id if self.strong_engine else None,
            "image_count": len(turn_images) if turn_images else 0,
            "power_state": asdict(ps),
            "repaired_tool_calls": active_res.repaired_tool_calls,
            "deduplicated_readonly_calls": active_res.deduplicated_readonly_calls,
            "memory_events": memory_events,
        }

        return AssistantTurnResult(
            answer=active_res.final_answer,
            tool_calls=self._extract_tool_call_dicts(active_res),
            model_used=model_used,
            escalated=escalated,
            block0_sha256=self.block0_sha256,
            block0_intact=block0_intact,
            kv_policy=kv_decision,
            cascade_decision=cascade_decision,
            memory_hits=resolved_blocks,
            conflict_resolutions=conflicts,
            retrieved_tools=retrieved_tools,
            success=active_res.success,
            stop_reason=active_res.stop_reason,
            error=active_res.error,
            telemetry=telemetry,
        )

    def chat_turn(
        self,
        user_prompt: str,
        *,
        batch_size: int | None = None,
        context_tokens: int | None = None,
        is_reasoning: bool = False,
        task_hint: str | None = None,
        max_turns: int | None = None,
        live_evidence: Sequence[ProvenanceBlock] | None = None,
        power_state: ATTCSystemPowerState | None = None,
        on_event: Any | None = None,
        images: Sequence[Any] | None = None,
        observe_memory: bool = True,
        session_id: str | None = None,
    ) -> AssistantTurnResult:
        """Synchronous entry point for one modular assistant turn."""
        return _run_coro_sync(
            self.achat_turn(
                user_prompt,
                batch_size=batch_size,
                context_tokens=context_tokens,
                is_reasoning=is_reasoning,
                task_hint=task_hint,
                max_turns=max_turns,
                live_evidence=live_evidence,
                power_state=power_state,
                on_event=on_event,
                images=images,
                observe_memory=observe_memory,
                session_id=session_id,
            )
        )

    # Ergonomic aliases
    run = chat_turn
    arun = achat_turn

    # --- ReFold Branch-and-Drop Subtask Folding ---

    def _seed_parent_prefix_blocks_cpu(self, parent_tokens: Sequence[int]) -> None:
        """Ensure parent prefix blocks exist in ``self.prefix_cache`` using pure-CPU placeholders."""
        n_full = len(parent_tokens) // self.prefix_cache.block_size
        if n_full <= 0:
            return
        match = self.prefix_cache.match_prefix(parent_tokens)
        if match.matched_tokens >= n_full * self.prefix_cache.block_size:
            return
        placeholders = [_CPUPrefixBlock(block_idx=i, nbytes=4096) for i in range(n_full)]
        self.prefix_cache.insert_prefix(parent_tokens, placeholders)

    def run_folded_subtask(
        self,
        goal: str,
        *,
        branch_id: str | None = None,
        max_summary_tokens: int = 200,
        max_turns: int = 4,
        read_only: bool = True,
        cited_sources: Sequence[str] = (),
        findings_override: Sequence[str] | None = None,
        simulated_branch_kv_bytes: int = 0,
    ) -> SubtaskFoldReport:
        """Run an isolated ReFold CoW subtask branch, drop 100% of branch KV, and append a
        bounded ``<= 200``-token summary strictly at the tail while preserving Block 0 byte-for-byte.
        """
        if not self.config.enable_branch_and_fold:
            raise RuntimeError("Branch-and-fold is disabled in AssistantStackConfig.")

        parent_tokens = self.session.tokenize_prompt()
        self._seed_parent_prefix_blocks_cpu(parent_tokens)

        block0_sha_before = self.block0_sha256
        bid = branch_id or f"subtask_{uuid.uuid4().hex[:10]}"
        parent_messages_snapshot = self.session.build_messages()
        handle = self.prefix_cache.open_branch(parent_tokens, branch_id=bid)

        findings: list[str] = []
        sources: list[str] = list(cited_sources)
        branch_trace_msgs: list[dict[str, Any]] = []

        try:
            child_session = self.session.fork_subagent(goal)
            if findings_override is not None:
                findings.extend(str(f) for f in findings_override if str(f).strip())
                for f_item in findings:
                    branch_trace_msgs.append({"role": "assistant", "content": f_item})
                alloc_bytes = (
                    int(simulated_branch_kv_bytes)
                    if simulated_branch_kv_bytes > 0
                    else max(4096, sum(len(f) * 64 for f in findings))
                )
            else:
                kv_dec = self.kv_policy.select_kv_policy(
                    context_tokens=len(parent_tokens),
                    batch_size=1,
                    is_reasoning=False,
                    power_state=self._power_state_fn(),
                )
                child_msgs = child_session.build_messages()
                child_prompt = str(child_msgs[-1]["content"]) if child_msgs else goal
                base_len = len(child_msgs) - 1
                child_res, _, _ = _run_coro_sync(
                    self._run_agent_pass(
                        provider=self.engine,
                        prompt_text=child_prompt,
                        original_user_prompt=goal,
                        initial_messages=child_msgs[:-1],
                        kv_decision=kv_dec,
                        max_turns=max_turns,
                        readonly_only=read_only,
                    )
                )
                branch_trace_msgs = [
                    copy.deepcopy(m)
                    for m in child_res.transcript[base_len:]
                    if m.get("role") != "system"
                ]
                if child_res.final_answer.strip():
                    findings.append(child_res.final_answer.strip())
                for turn in child_res.turns:
                    for rec in turn.tool_records:
                        if not rec.is_error:
                            p_arg = rec.arguments.get("path") or rec.arguments.get("file_path")
                            if isinstance(p_arg, str) and p_arg.strip() and p_arg.strip() not in sources:
                                sources.append(p_arg.strip())
                alloc_bytes = (
                    int(simulated_branch_kv_bytes)
                    if simulated_branch_kv_bytes > 0
                    else max(4096, (child_res.total_completion_tokens + 64) * 512)
                )

            self.prefix_cache.record_branch_allocation(
                handle.branch_id,
                {"branch_id": handle.branch_id, "goal": goal},
                nbytes=alloc_bytes,
            )
        finally:
            drop_stats = self.prefix_cache.drop_branch(handle.branch_id, clear_mlx_cache=False)

        verified_findings = findings or ["Subtask completed with no additional findings."]
        outcome = build_subtask_fold_outcome(
            branch_id=handle.branch_id,
            goal=goal,
            verified_findings=verified_findings,
            cited_sources=sources,
            max_tokens=max_summary_tokens,
        )

        # Persist reversible unfold handle via RuntimeMemoryBridge ReFold (or local fallback archive!)
        fold_handle = f"fold://{handle.branch_id}"
        archived_via_bridge = False
        if (
            isinstance(self.memory, SGContextMemoryProvider)
            and self.memory.has_live_runtime_bridge
        ):
            try:
                refold_branch = self.memory.open_fold_branch(
                    parent_messages_snapshot,
                    goal,
                    readonly_tools_only=read_only,
                    branch_id=handle.branch_id,
                )
                if refold_branch is not None:
                    for msg in branch_trace_msgs:
                        refold_branch.append_message(msg)
                    folded_blk = self.memory.fold_branch(
                        refold_branch,
                        verified_outcome="; ".join(verified_findings),
                        key_artifacts=sources,
                        append_to_parent=False,
                    )
                    if folded_blk is not None:
                        fold_handle = str(folded_blk.handle)
                        archived_via_bridge = True
            except Exception:  # noqa: BLE001
                archived_via_bridge = False

        archive_record = {
            "fold_handle": fold_handle,
            "branch_id": handle.branch_id,
            "goal": goal,
            "source": "sg_context_refold" if archived_via_bridge else "local_fallback",
            "turns": copy.deepcopy(branch_trace_msgs),
            "verified_findings": list(verified_findings),
            "cited_sources": list(sources),
            "folded_text": outcome.folded_text,
        }
        self._folded_subtask_archive[fold_handle] = archive_record
        self._folded_subtask_archive[handle.branch_id] = archive_record
        self._folded_subtask_count += 1

        self.session.append_folded_subtask(
            outcome,
            role="user",
            verify_block0_invariant=True,
        )

        block0_intact = (
            self.block0_sha256 == block0_sha_before and self.session.verify_prefix_invariant()
        )
        cache_stats = self.prefix_cache.stats()

        return SubtaskFoldReport(
            branch_id=handle.branch_id,
            goal=goal,
            outcome=outcome,
            drop_stats=drop_stats,
            block0_sha256=self.block0_sha256,
            block0_intact=block0_intact,
            active_branches_after=int(cache_stats["active_branches"]),
            parent_blocks_intact=bool(drop_stats.parent_blocks_intact),
            fold_handle=fold_handle,
        )

    def unfold_subtask(
        self,
        fold_handle: str,
        *,
        turn_indices: Sequence[int] | None = None,
        tool_names: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Reversibly re-expand an archived folded subtask trace on demand (zero Block-0 mutation)."""
        raw = str(fold_handle).strip()
        if not raw:
            raise KeyError("fold_handle must be a non-empty string.")
        bid = raw[len("fold://") :] if raw.startswith("fold://") else raw
        canonical_handle = f"fold://{bid}"

        meta = (
            self._folded_subtask_archive.get(canonical_handle)
            or self._folded_subtask_archive.get(bid)
            or self._folded_subtask_archive.get(raw)
        )

        turns: list[dict[str, Any]] | None = None
        source = "local_fallback"
        if (
            isinstance(self.memory, SGContextMemoryProvider)
            and self.memory.has_live_runtime_bridge
        ):
            try:
                turns = self.memory.unfold_branch(
                    canonical_handle,
                    turn_indices=turn_indices,
                    tool_names=tool_names,
                )
                source = "sg_context_refold"
            except KeyError:
                turns = None

        if turns is None:
            if meta is None:
                raise KeyError(f"Unknown folded subtask handle: {fold_handle!r}")
            all_turns = copy.deepcopy(meta.get("turns", []))
            if turn_indices is not None:
                idx_set = {int(i) for i in turn_indices}
                all_turns = [t for i, t in enumerate(all_turns) if i in idx_set]
            if tool_names is not None:
                wanted = {str(n).strip().lower() for n in tool_names}
                filtered: list[dict[str, Any]] = []
                for msg in all_turns:
                    role = str(msg.get("role", ""))
                    if role == "tool" and str(msg.get("name", "")).strip().lower() in wanted:
                        filtered.append(msg)
                    elif role == "assistant" and msg.get("tool_calls"):
                        tcs = msg.get("tool_calls") or []
                        if any(
                            str((tc.get("function") or {}).get("name", "")).strip().lower() in wanted
                            for tc in tcs
                            if isinstance(tc, Mapping)
                        ):
                            filtered.append(msg)
                all_turns = filtered
            turns = all_turns

        return {
            "fold_handle": canonical_handle,
            "branch_id": bid,
            "goal": str((meta or {}).get("goal", "")),
            "source": source,
            "turns": turns,
            "turn_count": len(turns),
            "verified_findings": list((meta or {}).get("verified_findings", ())),
            "cited_sources": list((meta or {}).get("cited_sources", ())),
            "folded_text": str((meta or {}).get("folded_text", "")),
        }

    # --- Pure-CPU Stack Introspection ---

    def describe_stack(self, *, preview_is_reasoning: bool = False) -> dict[str, Any]:
        """Return complete pure-CPU description of active components, BYO provenance, guardrails,
        adapter discovery, and 48 GB / 64 GB Apple Silicon hardware fit.
        """
        ps = self._power_state_fn()
        all_tools = self.tool_registry.to_openai_tools()
        router_active = bool(
            self.tool_router is not None and self.tool_router.should_route(all_tools)
        )
        caps = self.engine.capabilities
        strong_caps = self.strong_engine.capabilities if self.strong_engine else None

        env48 = HARDWARE_ENVELOPES["m5_pro_48gb"]
        env64 = HARDWARE_ENVELOPES["m5_pro_64gb"]
        fast_w = caps.weights_gib if caps.weights_gib is not None else 2.5
        strong_w = (
            strong_caps.weights_gib
            if (strong_caps is not None and strong_caps.weights_gib is not None)
            else 0.0
        )
        est_total_gib = round(fast_w + strong_w + 2.33, 3)

        coresident_fit: dict[str, Any] | None = None
        if isinstance(self.cascade, ATTCCascadeProvider):
            coresident_fit = asdict(self.cascade.fit_report)
            est_total_gib = self.cascade.fit_report.estimated_peak_gib

        kv_preview = self.kv_policy.select_kv_policy(
            context_tokens=self.config.context_tokens,
            batch_size=self.config.batch_size,
            is_reasoning=bool(preview_is_reasoning),
            power_state=ps,
        )

        discovered_adapters = self.adapter_manager.list_adapters()
        configured_adapter_info: dict[str, Any] | None = None
        if self.config.adapter_path:
            try:
                configured_adapter_info = self.adapter_manager.inspect(self.config.adapter_path)
            except Exception as exc:  # noqa: BLE001
                configured_adapter_info = {"error": str(exc), "path": self.config.adapter_path}

        from sg_infer.harness.b11_sleep_daemon import is_isdpo_bridge_available

        mem_stats = self.memory.stats()
        sg_ctx_active = bool(
            isinstance(self.memory, SGContextMemoryProvider)
            and self.memory.has_live_runtime_bridge
        )
        b11_bridge_ok = is_isdpo_bridge_available()

        return {
            "profile": self.config.profile,
            "model": self.engine.model_id,
            "strong_model": self.strong_engine.model_id if self.strong_engine else None,
            "workspace_root": str(self.workspace_root),
            "hardware_profile": self.config.hardware_profile,
            "bridges": {
                "profile": self.config.profile,
                "sg_context_runtime_bridge": {
                    "active": sg_ctx_active,
                    "backend": mem_stats.get("backend"),
                    "bridge": mem_stats.get("bridge"),
                    "embedder_model_id": mem_stats.get("embedder_model_id"),
                    "embedder_backend": mem_stats.get("embedder_backend"),
                    "quant_mode": mem_stats.get("quant_mode"),
                    "mlx_imported": bool(mem_stats.get("mlx_imported", False)),
                },
                "b11_isdpo_bridge": {
                    "available": b11_bridge_ok,
                    "consolidation_objective": self.config.sleep_consolidation_objective,
                    "grad_checkpoint": bool(self.config.sleep_grad_checkpoint),
                    "max_brier_increase": 0.02,
                    "max_retention_drop": 0.01,
                },
                "prefill_refiner": {
                    "enabled": self.prefill_refiner is not None,
                    "class": (
                        type(self.prefill_refiner).__name__
                        if self.prefill_refiner is not None
                        else None
                    ),
                    "origin": self._origins["prefill_refiner"],
                    "loaded": (
                        bool(self.prefill_refiner.is_loaded)
                        if self.prefill_refiner is not None
                        else False
                    ),
                    "stats": (
                        self.prefill_refiner.stats()
                        if self.prefill_refiner is not None
                        else {}
                    ),
                },
                "wiki_ssd_sidecar": {
                    "enabled": self.knowledge_sidecar is not None,
                    "class": (
                        type(self.knowledge_sidecar).__name__
                        if self.knowledge_sidecar is not None
                        else None
                    ),
                    "origin": self._origins["knowledge_sidecar"],
                    "connected": (
                        bool(self.knowledge_sidecar.is_connected)
                        if self.knowledge_sidecar is not None
                        else False
                    ),
                    "tool_registered": self.tool_registry.get("search_wiki_offline") is not None,
                    "mlx_imported": False,
                    "stats": (
                        self.knowledge_sidecar.stats()
                        if self.knowledge_sidecar is not None
                        else {}
                    ),
                },
            },
            "components": {
                "engine": {
                    "class": type(self.engine).__name__,
                    "backend": self.engine.backend_name,
                    "origin": self._origins["engine"],
                    "drafter_path": self.config.drafter_path,
                    "capabilities": caps.to_dict(),
                },
                "strong_engine": (
                    {
                        "class": type(self.strong_engine).__name__,
                        "backend": self.strong_engine.backend_name,
                        "origin": self._origins["strong_engine"],
                        "capabilities": strong_caps.to_dict() if strong_caps else None,
                    }
                    if self.strong_engine is not None
                    else {"class": None, "backend": None, "origin": "disabled"}
                ),
                "memory": {
                    "class": type(self.memory).__name__,
                    "origin": self._origins["memory"],
                    "stats": mem_stats,
                },
                "cascade": {
                    "class": type(self.cascade).__name__,
                    "origin": self._origins["cascade"],
                    "enabled": bool(self.strong_engine is not None),
                    "stats": self.cascade.stats() if hasattr(self.cascade, "stats") else {},
                },
                "kv_policy": {
                    "class": type(self.kv_policy).__name__,
                    "origin": self._origins["kv_policy"],
                    "preview": kv_preview.to_dict(),
                },
                "adapter_manager": {
                    "class": type(self.adapter_manager).__name__,
                    "origin": self._origins["adapter_manager"],
                    "active_adapter": self.adapter_manager.active_adapter(),
                    "fuse_mode": self.config.adapter_fuse_mode,
                    "configured_adapter": configured_adapter_info,
                },
                "prefill_refiner": {
                    "class": (
                        type(self.prefill_refiner).__name__
                        if self.prefill_refiner is not None
                        else None
                    ),
                    "origin": self._origins["prefill_refiner"],
                    "enabled": self.prefill_refiner is not None,
                    "stats": (
                        self.prefill_refiner.stats()
                        if self.prefill_refiner is not None
                        else {}
                    ),
                },
                "wiki_ssd_sidecar": {
                    "class": (
                        type(self.knowledge_sidecar).__name__
                        if self.knowledge_sidecar is not None
                        else None
                    ),
                    "origin": self._origins["knowledge_sidecar"],
                    "enabled": self.knowledge_sidecar is not None,
                    "tool_registered": self.tool_registry.get("search_wiki_offline") is not None,
                    "stats": (
                        self.knowledge_sidecar.stats()
                        if self.knowledge_sidecar is not None
                        else {}
                    ),
                },
                "tools": {
                    "class": type(self.tool_registry).__name__,
                    "origin": self._origins["tools"],
                    "total_tools": len(all_tools),
                    "block0_tools": len(self._block0_tools),
                    "byo_tools": sorted(set(self._byo_tool_names)),
                    "dynamic_router_active": router_active,
                    "mcp_servers_configured": len(self.config.mcp_servers),
                    "web_tools_enabled": bool(
                        self.config.enable_web_tools
                        or self.tool_registry.get("web_search") is not None
                    ),
                },
            },
            "guardrails": {
                "block0_sha256": self.block0_sha256,
                "block0_tokens": self.session.prefix_token_count,
                "block0_intact": self.session.verify_prefix_invariant(),
                "evimem_write_gate_enabled": True,
                "provenance_conflict_resolution_enabled": True,
                "kv_precision_guard": "Q8 KV enforced for batch_size > 1 on reasoning/long-context",
                "dynamic_tool_router_enabled": self.config.enable_dynamic_tool_router,
                "dynamic_tool_router_threshold": 12,
                "dynamic_tool_router_active": router_active,
                "branch_and_fold_enabled": self.config.enable_branch_and_fold,
                "recommended_quant_bits": caps.recommended_quant_bits,
                "recommended_quant_preset": caps.recommended_quant_preset,
                "adapter_quant_floor_rule": "<=2B post-trained models require q6_g64; single-pass BF16 fold",
            },
            "hardware": {
                "power_state": asdict(ps),
                "estimated_peak_gib": est_total_gib,
                "m5_pro_48gb": {
                    "usable_metal_ws_gib": env48.usable_metal_ws_gib,
                    "fits": est_total_gib <= env48.usable_metal_ws_gib,
                    "headroom_gib": round(env48.usable_metal_ws_gib - est_total_gib, 3),
                },
                "m5_pro_64gb": {
                    "usable_metal_ws_gib": env64.usable_metal_ws_gib,
                    "fits": est_total_gib <= env64.usable_metal_ws_gib,
                    "headroom_gib": round(env64.usable_metal_ws_gib - est_total_gib, 3),
                },
                "coresident_fit": coresident_fit,
            },
            "discovered_local_adapters": discovered_adapters,
            "registered_plugins": self.registry.list_components(),
        }

    def close(self) -> None:
        """Cleanly release any open engine, memory, sidecar, refiner, and MCP resources."""
        for client in self._mcp_clients:
            try:
                client.close()
            except Exception:  # noqa: BLE001
                pass
        self._mcp_clients.clear()
        for comp in (
            self.engine,
            self.strong_engine,
            self.memory,
            self.prefill_refiner,
            self.knowledge_sidecar,
        ):
            if comp is not None and hasattr(comp, "close") and callable(comp.close):
                try:
                    comp.close()
                except Exception:  # noqa: BLE001
                    pass

    def __enter__(self) -> UnifiedAssistant:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


__all__ = [
    "ATTCCascadeProvider",
    "AssistantStackConfig",
    "AssistantTurnResult",
    "BuiltInMemoryProvider",
    "DEFAULT_ADAPTIVE_TTC_ROOT",
    "DEFAULT_BREAKOUT_RESEARCH_ROOT",
    "DEFAULT_POSTTRAIN_FOLDED_ROOT",
    "DEFAULT_POSTTRAIN_UNIFIED_ADAPTERS_ROOT",
    "DEFAULT_SG_CONTEXT_ROOT",
    "DefaultKVPolicyProvider",
    "DeploymentProfile",
    "LocalAdapterProvider",
    "LocalAutoEngineProvider",
    "NullMemoryProvider",
    "OpenAIHTTPEngineProvider",
    "PassthroughCascadeProvider",
    "QATPCRefineProvider",
    "SGContextMemoryProvider",
    "SUPPORTED_DEPLOYMENT_PROFILES",
    "SubtaskFoldReport",
    "UnifiedAssistant",
    "WikiSSDSidecarProvider",
    "infer_model_capabilities",
    "recommended_quant_bits_for_model",
]
