"""Pluggable component protocols and registry for the Modular Unified Local Assistant Runtime.

Allows users and internal teams to bring ANY model (`Qwen3`, `Qwen3.5`, `Gemma-4`, `Muse`,
`Inkling`, `Llama`, `Mistral`, `SmolLM3`, `Cortex-Net`, local GGUF/MLX/HF checkpoints,
fine-tuned LoRAs, or OpenAI-compatible HTTP endpoints) OR bring ANY individual component
(memory backend, cascade router, KV policy, adapter manager, or tool/MCP plugin) via direct
dependency injection or named `ComponentRegistry` plugins.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from sg_infer.harness.memory_skills import (
    ConflictResolution,
    EvidenceSource,
    ProvenanceBlock,
    TrustTier,
    WriteGateDecision,
)

# ---------------------------------------------------------------------------
# Typed Component Contracts & Telemetry Payloads
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelCapabilities:
    """Static capability & hardware-fit metadata advertised by a ``ModelProvider``."""

    params_b: float = 0.0
    supports_native_metal: bool = False
    supports_prefix_cache: bool = True
    supports_kv_branching: bool = False
    default_tool_dialect: str = "auto"
    recommended_quant_bits: int = 4
    architecture: Literal[
        "dense", "moe", "hybrid_deltanet", "hybrid_conv", "cortex_net", "unknown"
    ] = "dense"
    weights_gib: float | None = None

    @property
    def recommended_quant_preset(self) -> str:
        """Return canonical quantization preset respecting the ``<=2B -> q6_g64`` floor."""
        return "q6_g64" if int(self.recommended_quant_bits) >= 6 else "q4_g64"

    def to_dict(self) -> dict[str, Any]:
        return {
            "params_b": round(float(self.params_b), 3),
            "architecture": self.architecture,
            "supports_native_metal": bool(self.supports_native_metal),
            "supports_prefix_cache": bool(self.supports_prefix_cache),
            "supports_kv_branching": bool(self.supports_kv_branching),
            "default_tool_dialect": self.default_tool_dialect,
            "recommended_quant_bits": int(self.recommended_quant_bits),
            "recommended_quant_preset": self.recommended_quant_preset,
            "weights_gib": round(float(self.weights_gib), 3) if self.weights_gib is not None else None,
        }


@dataclass
class CompletionResponse:
    """Normalized model completion matching ``SGAgent``'s ``completion_fn`` contract."""

    content: str = ""
    reasoning_content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str = "stop"
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    ttft_ms: float = 0.0
    total_ms: float = 0.0
    decode_tok_s: float = 0.0
    token_logprobs: list[float] = field(default_factory=list)
    token_entropies: list[float] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "content": self.content,
            "reasoning_content": self.reasoning_content,
            "tool_calls": list(self.tool_calls),
            "finish_reason": self.finish_reason,
            "model": self.model,
            "prompt_tokens": int(self.prompt_tokens),
            "completion_tokens": int(self.completion_tokens),
            "cached_tokens": int(self.cached_tokens),
            "ttft_ms": round(float(self.ttft_ms), 3),
            "total_ms": round(float(self.total_ms), 3),
            "decode_tok_s": round(float(self.decode_tok_s), 3),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class CascadeDecision:
    """Structured routing decision emitted by a ``CascadeRouterProvider``."""

    escalate: bool
    selected_tier: Literal["fast", "strong"] = "fast"
    reasons: tuple[str, ...] = ()
    intrinsic_passed: bool = True
    throttled: bool = False
    throttle_reasons: tuple[str, ...] = ()
    rate_capped: bool = False
    effective_batch_size: int = 1
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "escalate": bool(self.escalate),
            "selected_tier": self.selected_tier,
            "reasons": list(self.reasons),
            "intrinsic_passed": bool(self.intrinsic_passed),
            "throttled": bool(self.throttled),
            "throttle_reasons": list(self.throttle_reasons),
            "rate_capped": bool(self.rate_capped),
            "effective_batch_size": int(self.effective_batch_size),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class KVPolicyDecision:
    """Structured KV-cache precision & NAX row-budget decision from a ``KVPolicyProvider``."""

    requested_mode: str
    effective_mode: str
    effective_kv_bits: int | None
    clamped: bool
    reason: str
    warning: str | None = None
    estimated_compression_ratio: float = 1.0
    batch_size_B: int = 1
    spec_k: int = 0
    row_budget_M: int = 1
    throttled: bool = False
    throttle_reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested_mode": self.requested_mode,
            "effective_mode": self.effective_mode,
            "effective_kv_bits": self.effective_kv_bits,
            "clamped": bool(self.clamped),
            "reason": self.reason,
            "warning": self.warning,
            "estimated_compression_ratio": round(float(self.estimated_compression_ratio), 3),
            "batch_size_B": int(self.batch_size_B),
            "spec_k": int(self.spec_k),
            "row_budget_M": int(self.row_budget_M),
            "throttled": bool(self.throttled),
            "throttle_reasons": list(self.throttle_reasons),
        }


@dataclass(frozen=True)
class PrefillRefineResult:
    """Structured prefill-only refinement outcome from a ``PrefillRefinerProvider``."""

    refined_hidden: Any
    triggered: bool
    e_ver: tuple[float, ...] = ()
    tau_e_ver: float = 0.430783
    relax_steps: int = 0
    decode_bypassed: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "triggered": bool(self.triggered),
            "e_ver": [round(float(x), 6) for x in self.e_ver],
            "tau_e_ver": round(float(self.tau_e_ver), 6),
            "relax_steps": int(self.relax_steps),
            "decode_bypassed": bool(self.decode_bypassed),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class KnowledgeHit:
    """Single offline knowledge passage returned by a ``KnowledgeSidecarProvider``."""

    title: str
    text: str
    support_score: float
    source: str = "OFFLINE_WIKI_SSD"
    doc_id: int | str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "text": self.text,
            "support_score": round(float(self.support_score), 4),
            "source": self.source,
            "doc_id": self.doc_id,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class KnowledgeLookupResult:
    """Calibrated offline knowledge lookup payload from a ``KnowledgeSidecarProvider``."""

    query: str
    status: str  # "VERIFIED_SOURCE" | "NO_VERIFIED_SOURCE"
    has_evidence: bool
    s_max: float
    tau_abstain: float
    hits: tuple[KnowledgeHit, ...] = ()
    latency_ms: float = 0.0
    provenance_tag: str = "P3: OFFLINE_WIKI_SSD"
    metadata: dict[str, Any] = field(default_factory=dict)

    def format_p3_context(self, max_chars_per_hit: int = 900) -> str:
        """Render grounded ``[P3: OFFLINE_WIKI_SSD]`` citations or ``[NO_VERIFIED_SOURCE]``."""
        if not self.has_evidence or not self.hits:
            return "[NO_VERIFIED_SOURCE]"
        blocks: list[str] = []
        for hit in self.hits:
            body = hit.text[:max_chars_per_hit].strip()
            blocks.append(
                f"[{self.provenance_tag} | {hit.title} | score={hit.support_score:.3f}]\n{body}"
            )
        return "\n\n".join(blocks)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "status": self.status,
            "has_evidence": bool(self.has_evidence),
            "s_max": round(float(self.s_max), 4),
            "tau_abstain": round(float(self.tau_abstain), 4),
            "hits": [h.to_dict() for h in self.hits],
            "latency_ms": round(float(self.latency_ms), 3),
            "provenance_tag": self.provenance_tag,
            "metadata": dict(self.metadata),
        }


# ---------------------------------------------------------------------------
# Runtime-Checkable Component Protocols
# ---------------------------------------------------------------------------


@runtime_checkable
class ModelProvider(Protocol):
    """Pluggable LLM inference backend protocol (local bare-metal, MLX, HTTP, or custom)."""

    @property
    def model_id(self) -> str: ...

    @property
    def backend_name(self) -> str: ...

    @property
    def capabilities(self) -> ModelCapabilities: ...

    def complete(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        effort: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse: ...

    def health(self) -> dict[str, Any]: ...

    def close(self) -> None: ...


# Canonical alias so both `ModelProvider` and `EngineProvider` work identically.
EngineProvider = ModelProvider


@runtime_checkable
class MemoryProvider(Protocol):
    """Pluggable memory backend enforcing EviMem write gating, provenance trust, frozen L0,
    zero-leak forgetting, capped L3 procedural playbooks, live-evidence auto-superseding,
    dynamic turn memory budgeting, and asymmetric cascade escalation advising.
    """

    def recall(
        self,
        query: str,
        *,
        top_k: int = 6,
        min_trust: TrustTier = TrustTier.L1_EPISODIC_NOTE,
    ) -> list[ProvenanceBlock]: ...

    def write_fact(
        self,
        key: str,
        value: str,
        *,
        evidence_source: EvidenceSource | str,
        evidence_ref: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> WriteGateDecision: ...

    def resolve_conflicts(
        self,
        blocks: Sequence[ProvenanceBlock],
    ) -> tuple[list[ProvenanceBlock], list[ConflictResolution]]: ...

    def snapshot_l0_profile(self) -> str: ...

    def stats(self) -> dict[str, Any]: ...

    def forget_entity(
        self,
        entity: str,
        *,
        reason: str = "user_forget_request",
    ) -> dict[str, Any]:
        """Atomically purge all traces of ``entity`` across memory tiers."""
        del entity, reason
        return {"l0_removed": 0, "l1_scrubbed": 0, "l2_retracted": 0}

    def retract_fact(
        self,
        fact_id_or_key: str,
        *,
        reason: str = "user_retracted",
    ) -> bool:
        """Atomically retract a single semantic fact by fact ID or key."""
        del fact_id_or_key, reason
        return False

    def render_procedural_playbook(
        self,
        archetype: str | None = None,
        *,
        max_bullets: int = 5,
    ) -> str:
        """Render Jaccard-deduped L3 procedural playbook capped at ``<= max_bullets``/archetype."""
        del archetype, max_bullets
        return ""

    def resolve_live_evidence(
        self,
        live_blocks: Sequence[ProvenanceBlock | Mapping[str, Any]],
        recalled_blocks: Sequence[ProvenanceBlock] | None = None,
        *,
        auto_supersede: bool = True,
    ) -> tuple[list[ProvenanceBlock], list[ConflictResolution]]:
        """Resolve fresh live tool blocks against recalled memory (auto-superseding stale L2)."""
        del auto_supersede
        combined: list[ProvenanceBlock] = list(recalled_blocks or ())
        for blk in live_blocks:
            if isinstance(blk, ProvenanceBlock):
                combined.append(blk)
        return self.resolve_conflicts(combined)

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
        model_weights_gib: float = 17.65,
    ) -> dict[str, Any]:
        """Compute per-turn context budget, batch clamping, and KV precision mode."""
        del (
            context_tokens,
            concurrent_apps_gib,
            hardware_profile,
            headroom_gib,
            pressure_level,
            is_batched_reasoning,
            model_weights_gib,
        )
        eff_batch = max(1, int(batch_size))
        return {
            "requested_batch_size": eff_batch,
            "effective_batch_size": eff_batch,
            "batch_clamped": False,
            "runtime_kv_mode": "q8" if eff_batch > 1 else "kivi_q4",
            "kv_floor_enforced": "q8" if eff_batch > 1 else None,
            "degradation_tier": 0,
            "prefill_chunk_size": 1024,
            "max_prefix_cache_gib": 4.0,
            "slots": {},
            "reason": "protocol_default",
        }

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
        """Return ``(escalate, reason)`` advisory signal for ``ATTCCascadeProvider``."""
        del (
            query,
            fast_answer,
            epistemic_confidence,
            trust_conflicts,
            folded_subtasks,
            unverified_write_blocks,
        )
        return False, "ok"


@runtime_checkable
class CascadeRouterProvider(Protocol):
    """Pluggable fast -> strong escalation router (single-model passthrough, ATTC, or BYO)."""

    def decide(
        self,
        prompt: str,
        *,
        fast_response: CompletionResponse | str | None = None,
        power_state: Any | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> CascadeDecision: ...


@runtime_checkable
class KVPolicyProvider(Protocol):
    """Pluggable KV-cache precision & search-batch policy enforcing ``KVPrecisionGuard``."""

    def select_kv_policy(
        self,
        *,
        context_tokens: int,
        batch_size: int,
        is_reasoning: bool,
        power_state: Any | None = None,
    ) -> KVPolicyDecision: ...


@runtime_checkable
class AdapterProvider(Protocol):
    """Pluggable LoRA / post-trained adapter discovery, inspection, and hot-swap manager."""

    def list_adapters(self) -> list[dict[str, Any]]: ...

    def active_adapter(self) -> str: ...

    def activate(self, slot_name: str) -> str: ...

    def inspect(self, adapter_dir: str | Path) -> Any: ...


@runtime_checkable
class PrefillRefinerProvider(Protocol):
    """Pluggable prefill-only latent refiner (e.g., QAT-PC-Refine v2.1, 0% decode overhead)."""

    @property
    def refiner_name(self) -> str: ...

    @property
    def is_loaded(self) -> bool: ...

    def refine_prefill(
        self,
        h_mid: Any,
        h_low: Any | None = None,
        *,
        relax_steps: int | None = None,
        boundary_indices: Sequence[int] | None = None,
    ) -> PrefillRefineResult: ...

    def stats(self) -> dict[str, Any]: ...

    def close(self) -> None: ...


@runtime_checkable
class KnowledgeSidecarProvider(Protocol):
    """Pluggable offline CPU knowledge sidecar (e.g., B21 Wiki SSD, ``mlx_imported=False``)."""

    @property
    def sidecar_name(self) -> str: ...

    @property
    def is_connected(self) -> bool: ...

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        tau_abstain: float | None = None,
    ) -> KnowledgeLookupResult: ...

    def stats(self) -> dict[str, Any]: ...

    def close(self) -> None: ...


# ---------------------------------------------------------------------------
# Component Registry (Global + Per-Instance BYO Plugin System)
# ---------------------------------------------------------------------------

ComponentKind = Literal[
    "engine",
    "memory",
    "cascade",
    "kv_policy",
    "adapter",
    "tool_plugin",
    "prefill_refiner",
    "knowledge_sidecar",
]
_COMPONENT_KINDS: tuple[ComponentKind, ...] = (
    "engine",
    "memory",
    "cascade",
    "kv_policy",
    "adapter",
    "tool_plugin",
    "prefill_refiner",
    "knowledge_sidecar",
)


def _normalize_component_name(name: str) -> str:
    cleaned = str(name).strip()
    if not cleaned:
        raise ValueError("Component registration name must be a non-empty string.")
    return cleaned


class ComponentRegistry:
    """Thread-safe registry for BYO engines, memory backends, cascade routers, KV policies,
    adapters, and tool plugins.

    Supports both global registration (``DEFAULT_COMPONENT_REGISTRY``) and isolated per-instance
    registries that optionally fall back to a parent registry.
    """

    def __init__(self, *, parent: ComponentRegistry | None = None) -> None:
        self._parent = parent
        self._lock = threading.RLock()
        self._stores: dict[ComponentKind, dict[str, Any]] = {
            kind: {} for kind in _COMPONENT_KINDS
        }

    def _register(
        self,
        kind: ComponentKind,
        name: str,
        factory: Any,
        *,
        overwrite: bool = True,
    ) -> None:
        key = _normalize_component_name(name)
        with self._lock:
            store = self._stores[kind]
            if not overwrite and key in store:
                raise ValueError(f"{kind!r} component {key!r} is already registered.")
            store[key] = factory

    def _get(self, kind: ComponentKind, name: str) -> Any | None:
        key = _normalize_component_name(name)
        with self._lock:
            if key in self._stores[kind]:
                return self._stores[kind][key]
        if self._parent is not None:
            return self._parent._get(kind, key)
        return None

    def unregister(self, kind: ComponentKind, name: str) -> bool:
        """Remove a registered component from this registry level (does not mutate parent)."""
        if kind not in self._stores:
            raise ValueError(f"Unknown component kind {kind!r}; expected one of {_COMPONENT_KINDS}")
        key = _normalize_component_name(name)
        with self._lock:
            return self._stores[kind].pop(key, None) is not None

    def clear(self, kind: ComponentKind | None = None) -> None:
        """Clear registered components in this registry level."""
        with self._lock:
            if kind is None:
                for store in self._stores.values():
                    store.clear()
            else:
                if kind not in self._stores:
                    raise ValueError(f"Unknown component kind {kind!r}")
                self._stores[kind].clear()

    # --- Typed Registration Helpers ---

    def register_engine(
        self,
        name: str,
        factory: Callable[..., ModelProvider] | ModelProvider,
        *,
        overwrite: bool = True,
    ) -> None:
        """Register a BYO ``ModelProvider`` factory or singleton instance under ``name``."""
        self._register("engine", name, factory, overwrite=overwrite)

    def register_memory(
        self,
        name: str,
        factory: Callable[..., MemoryProvider] | MemoryProvider,
        *,
        overwrite: bool = True,
    ) -> None:
        """Register a BYO ``MemoryProvider`` factory or singleton instance under ``name``."""
        self._register("memory", name, factory, overwrite=overwrite)

    def register_cascade(
        self,
        name: str,
        factory: Callable[..., CascadeRouterProvider] | CascadeRouterProvider,
        *,
        overwrite: bool = True,
    ) -> None:
        """Register a BYO ``CascadeRouterProvider`` factory or instance under ``name``."""
        self._register("cascade", name, factory, overwrite=overwrite)

    def register_kv_policy(
        self,
        name: str,
        factory: Callable[..., KVPolicyProvider] | KVPolicyProvider,
        *,
        overwrite: bool = True,
    ) -> None:
        """Register a BYO ``KVPolicyProvider`` factory or instance under ``name``."""
        self._register("kv_policy", name, factory, overwrite=overwrite)

    def register_adapter(
        self,
        name: str,
        factory: Callable[..., AdapterProvider] | AdapterProvider,
        *,
        overwrite: bool = True,
    ) -> None:
        """Register a BYO ``AdapterProvider`` factory or instance under ``name``."""
        self._register("adapter", name, factory, overwrite=overwrite)

    def register_tool_plugin(
        self,
        name: str,
        plugin: Any,
        *,
        overwrite: bool = True,
    ) -> None:
        """Register a BYO tool plugin (``ToolSpec``, sequence of ``ToolSpec``, or factory callable)."""
        self._register("tool_plugin", name, plugin, overwrite=overwrite)

    def register_prefill_refiner(
        self,
        name: str,
        factory: Callable[..., PrefillRefinerProvider] | PrefillRefinerProvider,
        *,
        overwrite: bool = True,
    ) -> None:
        """Register a BYO ``PrefillRefinerProvider`` factory or singleton instance under ``name``."""
        self._register("prefill_refiner", name, factory, overwrite=overwrite)

    def register_knowledge_sidecar(
        self,
        name: str,
        factory: Callable[..., KnowledgeSidecarProvider] | KnowledgeSidecarProvider,
        *,
        overwrite: bool = True,
    ) -> None:
        """Register a BYO ``KnowledgeSidecarProvider`` factory or singleton instance under ``name``."""
        self._register("knowledge_sidecar", name, factory, overwrite=overwrite)

    # --- Lookup & Instantiation Helpers ---

    def has(self, kind: ComponentKind, name: str) -> bool:
        return self._get(kind, name) is not None

    def get_engine_factory(self, name: str) -> Any | None:
        return self._get("engine", name)

    def get_memory_factory(self, name: str) -> Any | None:
        return self._get("memory", name)

    def get_cascade_factory(self, name: str) -> Any | None:
        return self._get("cascade", name)

    def get_kv_policy_factory(self, name: str) -> Any | None:
        return self._get("kv_policy", name)

    def get_adapter_factory(self, name: str) -> Any | None:
        return self._get("adapter", name)

    def get_tool_plugin(self, name: str) -> Any | None:
        return self._get("tool_plugin", name)

    def get_prefill_refiner_factory(self, name: str) -> Any | None:
        return self._get("prefill_refiner", name)

    def get_knowledge_sidecar_factory(self, name: str) -> Any | None:
        return self._get("knowledge_sidecar", name)

    @staticmethod
    def _instantiate(
        entry: Any,
        expected_protocol: type[Any],
        kind: str,
        name: str,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        obj = entry if isinstance(entry, expected_protocol) else entry(*args, **kwargs)
        if not isinstance(obj, expected_protocol):
            raise TypeError(
                f"Registered {kind} plugin {name!r} returned {type(obj).__name__}, "
                f"which does not satisfy {expected_protocol.__name__}."
            )
        return obj

    def create_engine(self, name: str, *args: Any, **kwargs: Any) -> ModelProvider:
        entry = self._get("engine", name)
        if entry is None:
            raise KeyError(f"Unknown registered engine {name!r}")
        return self._instantiate(entry, ModelProvider, "engine", name, *args, **kwargs)

    def create_memory(self, name: str, *args: Any, **kwargs: Any) -> MemoryProvider:
        entry = self._get("memory", name)
        if entry is None:
            raise KeyError(f"Unknown registered memory provider {name!r}")
        return self._instantiate(entry, MemoryProvider, "memory", name, *args, **kwargs)

    def create_cascade(self, name: str, *args: Any, **kwargs: Any) -> CascadeRouterProvider:
        entry = self._get("cascade", name)
        if entry is None:
            raise KeyError(f"Unknown registered cascade router {name!r}")
        return self._instantiate(entry, CascadeRouterProvider, "cascade", name, *args, **kwargs)

    def create_kv_policy(self, name: str, *args: Any, **kwargs: Any) -> KVPolicyProvider:
        entry = self._get("kv_policy", name)
        if entry is None:
            raise KeyError(f"Unknown registered KV policy {name!r}")
        return self._instantiate(entry, KVPolicyProvider, "kv_policy", name, *args, **kwargs)

    def create_adapter(self, name: str, *args: Any, **kwargs: Any) -> AdapterProvider:
        entry = self._get("adapter", name)
        if entry is None:
            raise KeyError(f"Unknown registered adapter provider {name!r}")
        return self._instantiate(entry, AdapterProvider, "adapter", name, *args, **kwargs)

    def create_prefill_refiner(
        self, name: str, *args: Any, **kwargs: Any
    ) -> PrefillRefinerProvider:
        entry = self._get("prefill_refiner", name)
        if entry is None:
            raise KeyError(f"Unknown registered prefill refiner {name!r}")
        return self._instantiate(
            entry, PrefillRefinerProvider, "prefill_refiner", name, *args, **kwargs
        )

    def create_knowledge_sidecar(
        self, name: str, *args: Any, **kwargs: Any
    ) -> KnowledgeSidecarProvider:
        entry = self._get("knowledge_sidecar", name)
        if entry is None:
            raise KeyError(f"Unknown registered knowledge sidecar {name!r}")
        return self._instantiate(
            entry, KnowledgeSidecarProvider, "knowledge_sidecar", name, *args, **kwargs
        )

    def list_components(self) -> dict[str, list[str]]:
        """List all registered component names across every category (merging parent + local)."""
        merged: dict[str, set[str]] = {
            kind: set() for kind in _COMPONENT_KINDS
        }
        if self._parent is not None:
            parent_listing = self._parent.list_components()
            for kind, names in parent_listing.items():
                merged[kind].update(names)
        with self._lock:
            for kind, store in self._stores.items():
                merged[kind].update(store.keys())
        return {kind: sorted(names) for kind, names in merged.items()}


DEFAULT_COMPONENT_REGISTRY = ComponentRegistry()


def get_default_registry() -> ComponentRegistry:
    """Return the process-wide default ``ComponentRegistry``."""
    return DEFAULT_COMPONENT_REGISTRY


__all__ = [
    "AdapterProvider",
    "CascadeDecision",
    "CascadeRouterProvider",
    "CompletionResponse",
    "ComponentKind",
    "ComponentRegistry",
    "DEFAULT_COMPONENT_REGISTRY",
    "EngineProvider",
    "KVPolicyDecision",
    "KVPolicyProvider",
    "KnowledgeHit",
    "KnowledgeLookupResult",
    "KnowledgeSidecarProvider",
    "MemoryProvider",
    "ModelCapabilities",
    "ModelProvider",
    "PrefillRefineResult",
    "PrefillRefinerProvider",
    "get_default_registry",
]
