"""Drop-in non-conflicting bridge connecting `sg_infer` Sleep Daemon to an optional online I-SDPO plugin.

This module intentionally makes ZERO modifications to existing `sg_infer` files. It wires:
- `b11_sleep_daemon.EpisodicWakeBuffer` + `WakeEpisode`
- `memory_skills.EviMemWriteGate` + optional online `EvidenceWriteGate`
  (provenance validation + `L3_PROCEDURAL` vs `L2_FACT` filtering)
- `b11_sleep_daemon.SleepPreconditions` + `select_epistemic_frontier` (JSD frontier)
- Optional online `run_sleep_isdpo_mlx` (on-policy I-SDPO + SVD Null-Space + KL anchor)
- `CalibratedVerificationGateConfig` (extends `VerificationGateConfig` with `max_retention_drop`
  and `max_brier_increase`)
- `b11_sleep_daemon.RollbackRingStore` (atomic 3-slot promotion ONLY on gate PASS)
"""

from __future__ import annotations

import importlib.util
import inspect
import math
import sys
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import load_file as load_safetensors_np


def _load_b11_sleep_daemon() -> Any:
    """Import `b11_sleep_daemon` via package import or sibling module load (zero-httpx safe)."""
    if "sg_infer.harness.b11_sleep_daemon" in sys.modules:
        return sys.modules["sg_infer.harness.b11_sleep_daemon"]
    try:
        from sg_infer.harness import b11_sleep_daemon

        return b11_sleep_daemon
    except ModuleNotFoundError:
        daemon_path = Path(__file__).resolve().with_name("b11_sleep_daemon.py")
        spec = importlib.util.spec_from_file_location(
            "sg_infer.harness.b11_sleep_daemon", str(daemon_path)
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["sg_infer.harness.b11_sleep_daemon"] = mod
        spec.loader.exec_module(mod)
        return mod


_b11 = _load_b11_sleep_daemon()
EpisodicWakeBuffer = _b11.EpisodicWakeBuffer
HostTelemetry = _b11.HostTelemetry
RollbackRingStore = _b11.RollbackRingStore
SleepCanaryMetrics = _b11.SleepCanaryMetrics
SleepPreconditions = _b11.SleepPreconditions
VerificationGateConfig = _b11.VerificationGateConfig
VerificationGateResult = _b11.VerificationGateResult
WakeEpisode = _b11.WakeEpisode
is_l3_procedural_episode = _b11.is_l3_procedural_episode
select_epistemic_frontier = _b11.select_epistemic_frontier


try:
    from sg_infer.harness.memory_skills import EvidenceSource, EviMemWriteGate
except ModuleNotFoundError:
    # Scoped fallback when imported inside posttrain's venv (without inference's fastapi/httpx extras)
    class EvidenceSource(str, Enum):  # type: ignore[no-redef]
        EXPLICIT_USER_STATEMENT = "explicit_user_statement"
        VERIFIED_TOOL_OUTPUT = "verified_tool_output"
        VERIFIED_TEST_PASS = "verified_test_pass"
        MODEL_INFERENCE = "model_inference"
        UNVERIFIED_SUMMARY = "unverified_summary"
        SPECULATIVE_GUESS = "speculative_guess"

    @dataclass(frozen=True)
    class _FallbackWriteGateDecision:
        allowed: bool
        reason: str
        evidence_source: EvidenceSource | None = None
        evidence_ref: str = ""
        fact_key: str | None = None

    class EviMemWriteGate:  # type: ignore[no-redef]
        _ALLOWED = frozenset(
            {
                EvidenceSource.EXPLICIT_USER_STATEMENT,
                EvidenceSource.VERIFIED_TOOL_OUTPUT,
                EvidenceSource.VERIFIED_TEST_PASS,
            }
        )

        def evaluate(
            self,
            evidence_source: EvidenceSource | str | None,
            evidence_ref: str | None = "",
            *,
            content: str | None = None,
            fact_key: str | None = None,
        ) -> _FallbackWriteGateDecision:
            src: EvidenceSource | None = None
            if isinstance(evidence_source, EvidenceSource):
                src = evidence_source
            elif isinstance(evidence_source, str) and evidence_source.strip():
                try:
                    src = EvidenceSource(evidence_source.strip().lower())
                except ValueError:
                    try:
                        src = EvidenceSource[evidence_source.strip().upper()]
                    except KeyError:
                        src = None
            ref = (evidence_ref or "").strip()
            if src is None:
                return _FallbackWriteGateDecision(
                    False, f"Missing or unknown evidence_source: {evidence_source!r}.", None, ref, fact_key
                )
            if src not in self._ALLOWED:
                return _FallbackWriteGateDecision(
                    False, f"Evidence source {src.name} is blocked by EviMem write gate.", src, ref, fact_key
                )
            if not ref:
                return _FallbackWriteGateDecision(
                    False, f"Evidence source {src.name} requires a non-empty evidence_ref.", src, "", fact_key
                )
            if content is not None and not str(content).strip():
                return _FallbackWriteGateDecision(
                    False, "Cannot write empty content to persistent memory.", src, ref, fact_key
                )
            return _FallbackWriteGateDecision(
                True, f"Allowed by EviMem gate ({src.name} ref={ref}).", src, ref, fact_key
            )

# ---------------------------------------------------------------------------
# Lazy optional online I-SDPO trainer resolution (non-invasive plugin import)
# ---------------------------------------------------------------------------

DEFAULT_ONLINE_TRAINER_PACKAGE = "sg_online_isdpo"


def _load_online_symbols() -> tuple[type[Any], type[Any], Callable[..., Any], type[Any]]:
    """Lazily import `(SleepEpisode, ISDPOSleepConfig, run_sleep_isdpo_mlx, EvidenceWriteGate)`."""
    import importlib
    import os

    pkg = os.environ.get("SG_ONLINE_TRAINER_PACKAGE", DEFAULT_ONLINE_TRAINER_PACKAGE).strip()
    ace_mod = importlib.import_module(f"{pkg}.online.ace_playbook")
    isdpo_mod = importlib.import_module(f"{pkg}.online.sleep_isdpo")
    return (
        isdpo_mod.SleepEpisode,
        isdpo_mod.ISDPOSleepConfig,
        isdpo_mod.run_sleep_isdpo_mlx,
        ace_mod.EvidenceWriteGate,
    )


# ---------------------------------------------------------------------------
# Provenance & L3_PROCEDURAL Filtering (`wake_episodes_to_sleep_episodes`)
# ---------------------------------------------------------------------------

_VERIFIER_KIND_TO_SOURCE: dict[str, EvidenceSource] = {
    # Explicit user statements / corrections -> USER_EXPLICIT
    "explicit_user_statement": EvidenceSource.EXPLICIT_USER_STATEMENT,
    "explicit_user_correction": EvidenceSource.EXPLICIT_USER_STATEMENT,
    "user_explicit": EvidenceSource.EXPLICIT_USER_STATEMENT,
    "user_correction": EvidenceSource.EXPLICIT_USER_STATEMENT,
    "user_feedback": EvidenceSource.EXPLICIT_USER_STATEMENT,
    "user_confirmed": EvidenceSource.EXPLICIT_USER_STATEMENT,
    # Verified deterministic tool / linter / schema / compiler outputs -> LIVE_TOOL_VERIFIED
    "verified_tool_output": EvidenceSource.VERIFIED_TOOL_OUTPUT,
    "live_tool_verified": EvidenceSource.VERIFIED_TOOL_OUTPUT,
    "tool_output": EvidenceSource.VERIFIED_TOOL_OUTPUT,
    "traceback": EvidenceSource.VERIFIED_TOOL_OUTPUT,
    "compiler": EvidenceSource.VERIFIED_TOOL_OUTPUT,
    "linter": EvidenceSource.VERIFIED_TOOL_OUTPUT,
    "ruff": EvidenceSource.VERIFIED_TOOL_OUTPUT,
    "static_check": EvidenceSource.VERIFIED_TOOL_OUTPUT,
    "schema_verifier": EvidenceSource.VERIFIED_TOOL_OUTPUT,
    "programmatic_verifier": EvidenceSource.VERIFIED_TOOL_OUTPUT,
    "deterministic_verifier": EvidenceSource.VERIFIED_TOOL_OUTPUT,
    "policy_verifier": EvidenceSource.VERIFIED_TOOL_OUTPUT,
    "exit_code_0": EvidenceSource.VERIFIED_TOOL_OUTPUT,
    # Verified deterministic unit / integration test passes -> TEST_VERIFIED
    "verified_test_pass": EvidenceSource.VERIFIED_TEST_PASS,
    "test_verified": EvidenceSource.VERIFIED_TEST_PASS,
    "pytest": EvidenceSource.VERIFIED_TEST_PASS,
    "unit_test": EvidenceSource.VERIFIED_TEST_PASS,
    "unittest": EvidenceSource.VERIFIED_TEST_PASS,
    "test_pass": EvidenceSource.VERIFIED_TEST_PASS,
    "assert_pass": EvidenceSource.VERIFIED_TEST_PASS,
    "verifier_pass": EvidenceSource.VERIFIED_TEST_PASS,
    # Explicitly rejected unverified sources -> UNVERIFIED_MODEL_INFERENCE
    "model_inference": EvidenceSource.MODEL_INFERENCE,
    "unverified_model_inference": EvidenceSource.MODEL_INFERENCE,
    "unverified_summary": EvidenceSource.UNVERIFIED_SUMMARY,
    "speculative_guess": EvidenceSource.SPECULATIVE_GUESS,
    "unverified": EvidenceSource.UNVERIFIED_SUMMARY,
    "model_guess": EvidenceSource.SPECULATIVE_GUESS,
    "self_eval": EvidenceSource.MODEL_INFERENCE,
    "llm_judge": EvidenceSource.MODEL_INFERENCE,
    "heuristic": EvidenceSource.SPECULATIVE_GUESS,
}

_SOURCE_TO_PROVENANCE_KIND: dict[EvidenceSource, str] = {
    EvidenceSource.EXPLICIT_USER_STATEMENT: "USER_EXPLICIT",
    EvidenceSource.VERIFIED_TOOL_OUTPUT: "LIVE_TOOL_VERIFIED",
    EvidenceSource.VERIFIED_TEST_PASS: "TEST_VERIFIED",
    EvidenceSource.MODEL_INFERENCE: "UNVERIFIED_MODEL_INFERENCE",
    EvidenceSource.UNVERIFIED_SUMMARY: "UNVERIFIED_MODEL_INFERENCE",
    EvidenceSource.SPECULATIVE_GUESS: "UNVERIFIED_MODEL_INFERENCE",
}

_NON_L3_MARKERS: frozenset[str] = frozenset(
    {
        "l1",
        "l1_fact",
        "l1_episodic",
        "l1_episodic_note",
        "l2",
        "l2_fact",
        "l2_facts",
        "l2_semantic",
        "l2_memory",
        "verified_l2_fact",
        "mutable_fact",
        "mutable_facts",
        "user_fact",
        "user_facts",
        "personal_fact",
        "personal_facts",
        "episodic_fact",
        "episodic_facts",
        "fact",
    }
)


def _classify_memory_kind(ep: WakeEpisode) -> tuple[str, str]:
    """Classify a `WakeEpisode` into `L3_PROCEDURAL` vs `L2_FACT` (or reject reason)."""
    if ep.rejected:
        return "REJECTED", "episode_marked_rejected"

    if not is_l3_procedural_episode(ep):
        return "L2_FACT", f"non_l3_domain:{ep.domain}"

    dom_norm = str(ep.domain or "").strip().lower()
    if dom_norm in _NON_L3_MARKERS or dom_norm.startswith(("l1_", "l2_", "l1:", "l2:", "fact_")):
        return "L2_FACT", f"non_l3_domain:{ep.domain}"

    vk_norm = str(ep.verifier_kind or "").strip().lower()
    if vk_norm in _NON_L3_MARKERS or vk_norm.startswith(("l2_fact", "l1_fact", "mutable_fact")):
        return "L2_FACT", f"non_l3_verifier_kind:{ep.verifier_kind}"

    tier = (
        getattr(ep, "kind", None)
        or getattr(ep, "memory_tier", None)
        or getattr(ep, "tier", None)
        or getattr(ep, "layer", None)
    )
    if tier is not None:
        tier_norm = str(tier).strip().lower()
        if tier_norm not in {"l3", "l3_procedural", "procedural"}:
            return "L2_FACT", f"non_l3_memory_tier:{tier}"

    return "L3_PROCEDURAL", "ok"


def _resolve_evidence_source(ep: WakeEpisode) -> EvidenceSource | None:
    """Resolve `EvidenceSource` from explicit provenance/evidence_source or `WakeEpisode.verifier_kind`."""
    explicit = getattr(ep, "evidence_source", None) or getattr(ep, "provenance", None)
    if explicit is not None:
        if isinstance(explicit, EvidenceSource):
            return explicit
        key = str(explicit).strip().lower()
        if key in _VERIFIER_KIND_TO_SOURCE:
            return _VERIFIER_KIND_TO_SOURCE[key]
        try:
            return EvidenceSource(key)
        except ValueError:
            try:
                return EvidenceSource[key.upper()]
            except KeyError:
                return None

    vk = str(ep.verifier_kind or "").strip().lower()
    if not vk:
        return None
    if vk in _VERIFIER_KIND_TO_SOURCE:
        return _VERIFIER_KIND_TO_SOURCE[vk]
    # Support prefix notation such as "pytest:test_ledger" or "verified_test_pass:tc_01"
    prefix = vk.split(":", 1)[0].strip()
    return _VERIFIER_KIND_TO_SOURCE.get(prefix)


def _resolve_evidence_ref(ep: WakeEpisode) -> str:
    """Resolve provenance citation reference required by `EviMemWriteGate`."""
    if hasattr(ep, "evidence_ref"):
        return str(getattr(ep, "evidence_ref") or "").strip()
    vk = str(ep.verifier_kind or "").strip()
    eid = str(ep.episode_id or "").strip()
    if vk and eid:
        return f"{vk}:{eid}"
    return ""


@dataclass(frozen=True)
class EpisodeConversionAudit:
    """Audit summary emitted when converting `WakeEpisode` items into `SleepEpisode` items."""

    accepted_ids: list[str]
    rejected_ids: list[str]
    rejection_reasons: dict[str, str]


def wake_episodes_to_sleep_episodes(
    wake_episodes: Sequence[WakeEpisode],
    *,
    write_gate: EviMemWriteGate | None = None,
    return_audit: bool = False,
) -> list[Any] | tuple[list[Any], EpisodeConversionAudit]:
    """Convert `b11_sleep_daemon.WakeEpisode` rows into `SleepEpisode` records.

    Enforces two mandatory safety gates:
    1. EXP-CM-08 `L3_PROCEDURAL` filtering: skips `L2_FACT`, `L1_EPISODIC`, and mutable user-fact domains.
    2. `EviMemWriteGate` + `EvidenceWriteGate.can_consolidate_to_weights`: skips unverified, speculative,
       model-inferred, empty, or citation-less entries.
    """
    SleepEpisode, _, _, EvidenceWriteGate = _load_online_symbols()
    evimem_gate = write_gate if write_gate is not None else EviMemWriteGate()

    converted: list[Any] = []
    accepted_ids: list[str] = []
    rejected_ids: list[str] = []
    rejection_reasons: dict[str, str] = {}

    for ep in wake_episodes:
        eid = str(ep.episode_id)

        # 1. Strict L3_PROCEDURAL filter (never consolidate mutable L2_FACT entries into weights)
        mem_kind, kind_reason = _classify_memory_kind(ep)
        if mem_kind != "L3_PROCEDURAL":
            rejected_ids.append(eid)
            rejection_reasons[eid] = kind_reason
            continue

        # 2. Explicit verified flag check (if attached)
        if getattr(ep, "verified", True) is False:
            rejected_ids.append(eid)
            rejection_reasons[eid] = "episode_explicitly_unverified"
            continue

        # 3. Non-empty prompt and verified solution check
        prompt_text = str(ep.prompt_redacted or "").strip()
        verified_resp = str(ep.verified_solution or "").strip()
        if not prompt_text or not verified_resp:
            rejected_ids.append(eid)
            rejection_reasons[eid] = "empty_prompt_or_verified_solution"
            continue

        # 4. EviMemWriteGate provenance & citation enforcement
        ev_source = _resolve_evidence_source(ep)
        ev_ref = _resolve_evidence_ref(ep)
        decision = evimem_gate.evaluate(
            evidence_source=ev_source,
            evidence_ref=ev_ref,
            content=verified_resp,
            fact_key=eid,
        )
        if not decision.allowed or decision.evidence_source is None:
            rejected_ids.append(eid)
            rejection_reasons[eid] = f"evimem_gate_rejected:{decision.reason}"
            continue

        # 5. Optional EvidenceWriteGate (L3_PROCEDURAL + ProvenanceKind)
        provenance_kind = _SOURCE_TO_PROVENANCE_KIND.get(
            decision.evidence_source, "UNVERIFIED_MODEL_INFERENCE"
        )
        ok_gate, gate_reason = EvidenceWriteGate.can_consolidate_to_weights(mem_kind, provenance_kind)
        if not ok_gate:
            rejected_ids.append(eid)
            rejection_reasons[eid] = f"evidence_write_gate_rejected:{gate_reason}"
            continue

        rich_feedback = str(
            getattr(ep, "rich_feedback", None) or getattr(ep, "feedback", None) or ""
        ).strip()
        if not rich_feedback:
            rich_feedback = (
                f"Verified correction ({ep.verifier_kind}, ref={ev_ref}): "
                f"apply the verified solution cleanly instead of the failed draft."
            )

        prompt_messages = getattr(ep, "prompt_messages", None)
        if not prompt_messages:
            prompt_messages = [{"role": "user", "content": prompt_text}]

        sleep_ep = SleepEpisode(
            episode_id=eid,
            prompt_messages=list(prompt_messages),
            tools=getattr(ep, "tools", None),
            failed_attempt=str(ep.failed_draft or ""),
            rich_feedback=rich_feedback,
            verified_response=verified_resp,
            scope=str(ep.domain or "default"),
            kind="L3_PROCEDURAL",
            provenance=provenance_kind,
            surprise_nll=float(ep.surprise_nll),
        )
        converted.append(sleep_ep)
        accepted_ids.append(eid)

    if return_audit:
        return converted, EpisodeConversionAudit(
            accepted_ids=accepted_ids,
            rejected_ids=rejected_ids,
            rejection_reasons=rejection_reasons,
        )
    return converted


# ---------------------------------------------------------------------------
# CalibratedVerificationGateConfig (extends b11_sleep_daemon.VerificationGateConfig)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CalibratedVerificationGateConfig(VerificationGateConfig):
    """Extends B11 `VerificationGateConfig` with strict retention-drop and Brier-increase bounds.

    Enforces:
    - All B11 algebraic & KL gates (`anchor_leak <= 1e-6`, `anchor_kl <= 0.005`, `smoke_regressions <= 0`)
    - `retention_drop <= max_retention_drop` (default `0.01`, i.e. max 1.0pp general retention drop)
    - `brier_increase <= max_brier_increase` (default `0.02`, i.e. max +0.02 Brier score degradation)
    - Optional absolute `brier_score <= max_brier_score` and `tool_syntax_pass_rate >= min_tool_syntax_pass_rate`
    """

    max_retention_drop: float = 0.01
    max_brier_increase: float = 0.02

    def evaluate(
        self,
        *,
        anchor_leak: float,
        anchor_kl: float,
        smoke_regressions: int = 0,
        retention_drop: float | None = None,
        brier_increase: float | None = None,
        baseline_retention: float | None = None,
        candidate_retention: float | None = None,
        baseline_brier: float | None = None,
        candidate_brier: float | None = None,
        brier_score: float | None = None,
        tool_syntax_pass_rate: float | None = None,
    ) -> VerificationGateResult:
        return evaluate_calibrated_verification_gate(
            anchor_leak=anchor_leak,
            anchor_kl=anchor_kl,
            smoke_regressions=smoke_regressions,
            config=self,
            retention_drop=retention_drop,
            brier_increase=brier_increase,
            baseline_retention=baseline_retention,
            candidate_retention=candidate_retention,
            baseline_brier=baseline_brier,
            candidate_brier=candidate_brier,
            brier_score=brier_score,
            tool_syntax_pass_rate=tool_syntax_pass_rate,
        )


def evaluate_calibrated_verification_gate(
    *,
    anchor_leak: float,
    anchor_kl: float,
    smoke_regressions: int = 0,
    config: CalibratedVerificationGateConfig | None = None,
    retention_drop: float | None = None,
    brier_increase: float | None = None,
    baseline_retention: float | None = None,
    candidate_retention: float | None = None,
    baseline_brier: float | None = None,
    candidate_brier: float | None = None,
    brier_score: float | None = None,
    tool_syntax_pass_rate: float | None = None,
) -> VerificationGateResult:
    """Evaluate candidate sleep adapter against `CalibratedVerificationGateConfig`."""
    cfg = config or CalibratedVerificationGateConfig()

    resolved_ret_drop: float | None = retention_drop
    if resolved_ret_drop is None and baseline_retention is not None and candidate_retention is not None:
        resolved_ret_drop = float(baseline_retention) - float(candidate_retention)

    resolved_brier_inc: float | None = brier_increase
    if resolved_brier_inc is None and baseline_brier is not None and candidate_brier is not None:
        resolved_brier_inc = float(candidate_brier) - float(baseline_brier)

    resolved_brier_abs = brier_score if brier_score is not None else candidate_brier

    failures: list[str] = []
    if not math.isfinite(anchor_leak) or anchor_leak > cfg.max_anchor_leak:
        failures.append(f"anchor_leak {anchor_leak:.3e} > {cfg.max_anchor_leak:.3e}")
    if not math.isfinite(anchor_kl) or anchor_kl > cfg.max_anchor_kl:
        failures.append(f"anchor_kl {anchor_kl:.6f} > {cfg.max_anchor_kl:.6f}")
    if int(smoke_regressions) > cfg.max_smoke_regressions:
        failures.append(f"smoke_regressions {smoke_regressions} > {cfg.max_smoke_regressions}")

    if resolved_ret_drop is not None:
        if not math.isfinite(resolved_ret_drop) or resolved_ret_drop > cfg.max_retention_drop:
            failures.append(
                f"retention_drop {resolved_ret_drop:+.4f} > {cfg.max_retention_drop:.4f}"
            )

    if resolved_brier_inc is not None:
        if not math.isfinite(resolved_brier_inc) or resolved_brier_inc > cfg.max_brier_increase:
            failures.append(
                f"brier_increase {resolved_brier_inc:+.4f} > {cfg.max_brier_increase:.4f}"
            )

    if resolved_brier_abs is not None:
        if not math.isfinite(resolved_brier_abs) or resolved_brier_abs > cfg.max_brier_score:
            failures.append(f"brier_score {resolved_brier_abs:.4f} > {cfg.max_brier_score:.4f}")

    if tool_syntax_pass_rate is not None:
        if not math.isfinite(tool_syntax_pass_rate) or tool_syntax_pass_rate < cfg.min_tool_syntax_pass_rate:
            failures.append(
                f"tool_syntax_pass_rate {tool_syntax_pass_rate:.4f} < {cfg.min_tool_syntax_pass_rate:.4f}"
            )

    return VerificationGateResult(
        passed=not failures,
        anchor_leak=float(anchor_leak),
        anchor_kl=float(anchor_kl),
        smoke_regressions=int(smoke_regressions),
        failure_reasons=failures,
        brier_score=float(resolved_brier_abs) if resolved_brier_abs is not None else None,
        brier_score_delta=float(resolved_brier_inc) if resolved_brier_inc is not None else None,
        general_retention_delta=(-float(resolved_ret_drop)) if resolved_ret_drop is not None else None,
        tool_syntax_pass_rate=float(tool_syntax_pass_rate) if tool_syntax_pass_rate is not None else None,
    )


# ---------------------------------------------------------------------------
# Overnight Sleep Cycle Orchestrator (`run_b11_isdpo_sleep_cycle`)
# ---------------------------------------------------------------------------


@dataclass
class B11ISDPOBridgeConfig:
    """Configuration for `run_b11_isdpo_sleep_cycle`."""

    gate: CalibratedVerificationGateConfig = field(default_factory=CalibratedVerificationGateConfig)
    rank: int = 8
    alpha: float = 16.0
    lr: float = 2e-5
    kl_coef: float = 0.03
    epochs: int = 1
    seed: int = 42
    use_nullspace: bool = True
    max_frontier_seeds: int = 32
    min_per_domain: int = 1
    max_per_domain: int = 8
    isdpo_config: Any | None = None


def _resolve_bridge_config(config: Any | None) -> B11ISDPOBridgeConfig:
    if config is None:
        return B11ISDPOBridgeConfig()
    if isinstance(config, B11ISDPOBridgeConfig):
        return config
    if isinstance(config, CalibratedVerificationGateConfig):
        return B11ISDPOBridgeConfig(gate=config)
    if isinstance(config, VerificationGateConfig):
        return B11ISDPOBridgeConfig(
            gate=CalibratedVerificationGateConfig(
                max_anchor_leak=config.max_anchor_leak,
                max_anchor_kl=config.max_anchor_kl,
                max_smoke_regressions=config.max_smoke_regressions,
                max_brier_score_delta=config.max_brier_score_delta,
                max_brier_score=config.max_brier_score,
                min_general_retention_delta=config.min_general_retention_delta,
                min_tool_syntax_pass_rate=config.min_tool_syntax_pass_rate,
            )
        )
    if isinstance(config, Mapping):
        gate_raw = config.get("gate")
        gate = (
            gate_raw
            if isinstance(gate_raw, CalibratedVerificationGateConfig)
            else CalibratedVerificationGateConfig(
                max_anchor_leak=float(config.get("max_anchor_leak", 1e-6)),
                max_anchor_kl=float(config.get("max_anchor_kl", 0.005)),
                max_smoke_regressions=int(config.get("max_smoke_regressions", 0)),
                max_retention_drop=float(config.get("max_retention_drop", 0.01)),
                max_brier_increase=float(config.get("max_brier_increase", 0.02)),
            )
        )
        return B11ISDPOBridgeConfig(
            gate=gate,
            rank=int(config.get("rank", 8)),
            alpha=float(config.get("alpha", 16.0)),
            lr=float(config.get("lr", 2e-5)),
            kl_coef=float(config.get("kl_coef", 0.03)),
            epochs=int(config.get("epochs", 1)),
            seed=int(config.get("seed", 42)),
            use_nullspace=bool(config.get("use_nullspace", True)),
            max_frontier_seeds=int(config.get("max_frontier_seeds", 32)),
            min_per_domain=int(config.get("min_per_domain", 1)),
            max_per_domain=int(config.get("max_per_domain", 8)),
            isdpo_config=config.get("isdpo_config"),
        )
    # Caller passed `ISDPOSleepConfig` directly
    gate = CalibratedVerificationGateConfig(
        max_anchor_leak=float(getattr(config, "max_anchor_leak", 1e-6)),
        max_anchor_kl=float(getattr(config, "max_anchor_kl", 0.005)),
        max_smoke_regressions=int(getattr(config, "max_smoke_regressions", 0)),
        max_retention_drop=float(getattr(config, "max_ret_drop", 0.01)),
        max_brier_increase=float(getattr(config, "max_brier_increase", 0.02)),
    )
    return B11ISDPOBridgeConfig(gate=gate, isdpo_config=config)


def _build_isdpo_config(bridge_cfg: B11ISDPOBridgeConfig, cfg_cls: type[Any]) -> Any:
    if bridge_cfg.isdpo_config is not None:
        return bridge_cfg.isdpo_config
    return cfg_cls(
        rank=bridge_cfg.rank,
        alpha=bridge_cfg.alpha,
        lr=bridge_cfg.lr,
        kl_coef=bridge_cfg.kl_coef,
        epochs=bridge_cfg.epochs,
        seed=bridge_cfg.seed,
        use_nullspace=bridge_cfg.use_nullspace,
        max_anchor_leak=bridge_cfg.gate.max_anchor_leak,
        max_anchor_kl=bridge_cfg.gate.max_anchor_kl,
        max_ret_drop=bridge_cfg.gate.max_retention_drop,
        max_brier_increase=bridge_cfg.gate.max_brier_increase,
        max_smoke_regressions=bridge_cfg.gate.max_smoke_regressions,
    )


def _canary_expects_two_args(fn: Callable[..., Any]) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    pos_params = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    return len(pos_params) >= 2


def _extract_adapter_tensors(
    train_result: Mapping[str, Any],
    staging_dir: Path,
) -> dict[str, np.ndarray] | None:
    """Load NumPy adapter tensors from `train_result` or staging `adapters.safetensors`, if present."""
    raw_tensors = train_result.get("tensors")
    if isinstance(raw_tensors, Mapping) and raw_tensors:
        return {str(k): np.ascontiguousarray(np.asarray(v)) for k, v in raw_tensors.items()}

    candidates: list[Path] = []
    for key in ("adapter_dir", "adapter_path", "active_slot", "out_dir", "weights_path"):
        val = train_result.get(key)
        if val:
            p = Path(str(val))
            candidates.append(p / "adapters.safetensors" if p.is_dir() else p)
    candidates.append(staging_dir / "adapters.safetensors")

    for path in candidates:
        if path.is_file() and path.suffix == ".safetensors":
            return load_safetensors_np(str(path))
    return None


def _normalize_canary_output(
    canary_out: Any,
    train_result: Mapping[str, Any],
) -> dict[str, Any]:
    """Normalize dict or `SleepCanaryMetrics` returned by `canary_fn` or `train_result['canary_verdict']`."""
    verdict = train_result.get("canary_verdict")
    verdict_map = verdict if isinstance(verdict, Mapping) else {}

    out: dict[str, Any] = {
        "anchor_leak": float(train_result.get("anchor_leak", verdict_map.get("anchor_leak", 0.0))),
        "anchor_kl": float(train_result.get("anchor_kl", verdict_map.get("anchor_kl", 0.0))),
        "smoke_regressions": int(
            train_result.get("smoke_regressions", verdict_map.get("smoke_regressions", 0))
        ),
        "retention_drop": (
            -float(verdict_map["retention_delta"])
            if "retention_delta" in verdict_map and verdict_map["retention_delta"] is not None
            else None
        ),
        "brier_increase": (
            float(verdict_map["brier_delta"])
            if "brier_delta" in verdict_map and verdict_map["brier_delta"] is not None
            else None
        ),
        "baseline_retention": None,
        "candidate_retention": None,
        "baseline_brier": None,
        "candidate_brier": None,
        "brier_score": None,
        "tool_syntax_pass_rate": None,
    }
    if canary_out is None:
        return out

    if isinstance(canary_out, SleepCanaryMetrics):
        out["anchor_leak"] = float(canary_out.anchor_leak)
        out["anchor_kl"] = float(canary_out.anchor_kl)
        out["smoke_regressions"] = int(canary_out.smoke_regressions)
        out["retention_drop"] = -float(canary_out.general_retention_delta)
        out["brier_increase"] = float(canary_out.resolved_brier_score_delta())
        out["brier_score"] = float(canary_out.brier_score)
        out["tool_syntax_pass_rate"] = float(canary_out.tool_syntax_pass_rate)
        return out

    if isinstance(canary_out, Mapping):
        for key in (
            "anchor_leak",
            "anchor_kl",
            "retention_drop",
            "brier_increase",
            "baseline_retention",
            "candidate_retention",
            "baseline_brier",
            "candidate_brier",
            "brier_score",
            "tool_syntax_pass_rate",
        ):
            if key in canary_out and canary_out[key] is not None:
                out[key] = float(canary_out[key])
        if "smoke_regressions" in canary_out and canary_out["smoke_regressions"] is not None:
            out["smoke_regressions"] = int(canary_out["smoke_regressions"])
        if canary_out.get("retention_delta") is not None and canary_out.get("retention_drop") is None:
            out["retention_drop"] = -float(canary_out["retention_delta"])
        if canary_out.get("general_retention_delta") is not None and out["retention_drop"] is None:
            out["retention_drop"] = -float(canary_out["general_retention_delta"])
        if canary_out.get("brier_delta") is not None and canary_out.get("brier_increase") is None:
            out["brier_increase"] = float(canary_out["brier_delta"])
        if canary_out.get("brier_score_delta") is not None and out["brier_increase"] is None:
            out["brier_increase"] = float(canary_out["brier_score_delta"])
    return out


def run_b11_isdpo_sleep_cycle(
    model_path: str | Path,
    buffer: EpisodicWakeBuffer,
    ring_store: RollbackRingStore,
    *,
    anchor_examples: Sequence[Any],
    config: Any | None = None,
    preconditions: SleepPreconditions | None = None,
    canary_fn: Callable[..., Any] | None = None,
    telemetry: HostTelemetry | None = None,
    warm_start_adapter: str | Path | None = None,
    model_and_tokenizer: tuple[Any, Any] | None = None,
    projector: Any | None = None,
    isdpo_runner: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Run one complete overnight B11 + I-SDPO sleep consolidation cycle.

    Steps:
    1. Check `SleepPreconditions` (if provided); abort cleanly without promoting if not ready.
    2. Harvest unconsolidated episodes from `EpisodicWakeBuffer`, enforce `L3_PROCEDURAL` +
       `EviMemWriteGate` / `EvidenceWriteGate` provenance filtering, and select top `B14` frontier seeds.
    3. Execute `run_sleep_isdpo_mlx` (with B11 SVD Null-Space + KL anchor).
    4. Evaluate `canary_fn` and `CalibratedVerificationGateConfig` (`max_retention_drop`, `max_brier_increase`).
    5. Atomically promote via `RollbackRingStore` ONLY when the gate passes.
    """
    bridge_cfg = _resolve_bridge_config(config)
    active_before = ring_store.active_checkpoint()

    # 1. Preconditions gate
    if preconditions is not None:
        pre_report = preconditions.evaluate(telemetry)
        if not pre_report.ready:
            return {
                "promoted": False,
                "skipped": True,
                "skip_reason": "preconditions_not_met",
                "failure_reasons": list(pre_report.reasons),
                "precondition_predicates": dict(pre_report.predicates),
                "active_checkpoint": str(active_before) if active_before else None,
                "selected_episode_ids": [],
                "rejected_episode_ids": [],
                "rejection_reasons": {},
            }

    # 2. Harvest, filter (L3_PROCEDURAL + EvidenceWriteGate), and select B14 frontier
    raw_wake_eps = buffer.list_episodes(unconsolidated_only=True, exclude_rejected=True)
    _, audit = wake_episodes_to_sleep_episodes(raw_wake_eps, return_audit=True)
    accepted_set = set(audit.accepted_ids)
    eligible_wake_eps = [ep for ep in raw_wake_eps if ep.episode_id in accepted_set]

    if not eligible_wake_eps:
        return {
            "promoted": False,
            "skipped": True,
            "skip_reason": "no_eligible_l3_verified_episodes",
            "failure_reasons": ["No L3_PROCEDURAL provenance-verified episodes available"],
            "active_checkpoint": str(active_before) if active_before else None,
            "selected_episode_ids": [],
            "rejected_episode_ids": list(audit.rejected_ids),
            "rejection_reasons": dict(audit.rejection_reasons),
        }

    frontier = select_epistemic_frontier(
        eligible_wake_eps,
        max_seeds=bridge_cfg.max_frontier_seeds,
        min_per_domain=bridge_cfg.min_per_domain,
        max_per_domain=bridge_cfg.max_per_domain,
    )
    selected_wake_eps = [f.episode for f in frontier]
    selected_ids = [ep.episode_id for ep in selected_wake_eps]
    sleep_episodes = wake_episodes_to_sleep_episodes(selected_wake_eps)
    assert isinstance(sleep_episodes, list)

    # 3. Run on-policy I-SDPO + B11 Null-Space consolidation
    _, ISDPOSleepConfig, default_runner, _ = _load_online_symbols()
    runner = isdpo_runner if isdpo_runner is not None else default_runner
    isdpo_cfg = _build_isdpo_config(bridge_cfg, ISDPOSleepConfig)

    staging_dir = ring_store.sleep_dir / ".staging" / f"isdpo_{uuid.uuid4().hex[:10]}"
    staging_dir.mkdir(parents=True, exist_ok=True)

    captured_inner_canary: dict[str, Any] = {}
    pass_inner_canary = canary_fn is not None and _canary_expects_two_args(canary_fn)

    def _wrapped_two_arg_canary(model: Any, tokenizer: Any) -> dict[str, Any]:
        assert canary_fn is not None
        res = canary_fn(model, tokenizer)
        if isinstance(res, Mapping):
            captured_inner_canary.update(res)
            return dict(res)
        return {}

    runner_kwargs: dict[str, Any] = {
        "anchor_examples": list(anchor_examples),
        "out_dir": staging_dir,
    }
    if warm_start_adapter is not None:
        runner_kwargs["warm_start_adapter"] = warm_start_adapter
    if model_and_tokenizer is not None:
        runner_kwargs["model_and_tokenizer"] = model_and_tokenizer
    if projector is not None:
        runner_kwargs["projector"] = projector
    if pass_inner_canary:
        runner_kwargs["canary_fn"] = _wrapped_two_arg_canary

    sig = inspect.signature(runner)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    filtered_kwargs = {
        k: v for k, v in runner_kwargs.items() if has_var_kw or k in sig.parameters
    }
    train_result_raw = runner(model_path, sleep_episodes, isdpo_cfg, **filtered_kwargs)
    train_result = dict(train_result_raw) if isinstance(train_result_raw, Mapping) else {}

    tensors = _extract_adapter_tensors(train_result, staging_dir)

    # 4. Evaluate canary & CalibratedVerificationGateConfig
    if pass_inner_canary:
        raw_canary: Any = captured_inner_canary or None
    elif canary_fn is not None:
        canary_context = {
            "model_path": str(model_path),
            "staging_dir": str(staging_dir),
            "adapter_dir": str(train_result.get("adapter_dir") or staging_dir),
            "tensors": tensors,
            "train_result": train_result,
            "selected_episode_ids": selected_ids,
        }
        raw_canary = canary_fn(canary_context)
    else:
        raw_canary = None

    canary_metrics = _normalize_canary_output(raw_canary, train_result)
    gate_result = evaluate_calibrated_verification_gate(
        anchor_leak=canary_metrics["anchor_leak"],
        anchor_kl=canary_metrics["anchor_kl"],
        smoke_regressions=canary_metrics["smoke_regressions"],
        config=bridge_cfg.gate,
        retention_drop=canary_metrics["retention_drop"],
        brier_increase=canary_metrics["brier_increase"],
        baseline_retention=canary_metrics["baseline_retention"],
        candidate_retention=canary_metrics["candidate_retention"],
        baseline_brier=canary_metrics["baseline_brier"],
        candidate_brier=canary_metrics["candidate_brier"],
        brier_score=canary_metrics["brier_score"],
        tool_syntax_pass_rate=canary_metrics["tool_syntax_pass_rate"],
    )

    if gate_result.passed and tensors is None:
        gate_result = VerificationGateResult(
            passed=False,
            anchor_leak=gate_result.anchor_leak,
            anchor_kl=gate_result.anchor_kl,
            smoke_regressions=gate_result.smoke_regressions,
            failure_reasons=[
                *gate_result.failure_reasons,
                "candidate adapter tensors unavailable (rolled back internally or missing safetensors)",
            ],
            brier_score=gate_result.brier_score,
            brier_score_delta=gate_result.brier_score_delta,
            general_retention_delta=gate_result.general_retention_delta,
            tool_syntax_pass_rate=gate_result.tool_syntax_pass_rate,
        )

    # 5. Atomic 3-slot RollbackRingStore commit ONLY on PASS
    metadata = {
        "consolidation_objective": "on_policy_isdpo_b11",
        "scope": "l3_procedural_only",
        "selected_episode_ids": selected_ids,
        "rejected_episode_ids": list(audit.rejected_ids),
        "anchor_leak": gate_result.anchor_leak,
        "anchor_kl": gate_result.anchor_kl,
        "retention_drop": (
            -gate_result.general_retention_delta
            if gate_result.general_retention_delta is not None
            else None
        ),
        "brier_increase": gate_result.brier_score_delta,
        "brier_score": gate_result.brier_score,
        "gate_passed": gate_result.passed,
        "gate_failure_reasons": list(gate_result.failure_reasons),
    }

    if gate_result.passed and tensors is not None:
        promoted, ckpt_path = ring_store.commit_delta(
            tensors,
            gate_result=gate_result,
            metadata=metadata,
        )
    else:
        promoted, ckpt_path = False, None

    if promoted:
        buffer.mark_consolidated(selected_ids)
    else:
        buffer.mark_non_consolidatable(selected_ids)

    active_after = ring_store.active_checkpoint()
    return {
        "promoted": promoted,
        "skipped": False,
        "active_checkpoint": str(ckpt_path if promoted and ckpt_path else (active_after or "")) or None,
        "adapter_dir": str(train_result.get("adapter_dir") or staging_dir) if promoted else None,
        "selected_episode_ids": selected_ids,
        "rejected_episode_ids": list(audit.rejected_ids),
        "rejection_reasons": dict(audit.rejection_reasons),
        "anchor_leak": gate_result.anchor_leak,
        "anchor_kl": gate_result.anchor_kl,
        "smoke_regressions": gate_result.smoke_regressions,
        "retention_drop": metadata["retention_drop"],
        "brier_increase": gate_result.brier_score_delta,
        "brier_score": gate_result.brier_score,
        "gate_passed": gate_result.passed,
        "gate_failure_reasons": list(gate_result.failure_reasons),
        "train_result": {k: v for k, v in train_result.items() if k != "tensors"},
        "canary_metrics": canary_metrics,
    }


__all__ = [
    "B11ISDPOBridgeConfig",
    "CalibratedVerificationGateConfig",
    "EpisodeConversionAudit",
    "evaluate_calibrated_verification_gate",
    "run_b11_isdpo_sleep_cycle",
    "wake_episodes_to_sleep_episodes",
]
