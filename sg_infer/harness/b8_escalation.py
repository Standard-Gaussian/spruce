"""Control Loop 3.1: Confidence-Gated B8 On-Policy ThinkPRM Adaptive Escalation.

Implements Section 4 (Control Loop 3.1) and Section 6 acceptance gates from
`ENGINE_HARNESS_SPEC.md`:
- Fast System-1 greedy pass on the folded champion (`adapter="NONE"`, `speculative_b9=True`).
- Optional deterministic execution verifier short-circuit (`pytest`, JSON schema, `compile()`,
  linters, SQL checks) that bypasses `B8` escalation (`0` extra candidates) whenever the
  deterministic check passes.
- Single `THINK_PRM` prefill score pass (`<7 ms` hot-swap slot) gating Best-of-N escalation
  (`N <= 4`, automatically tightened to `N=2` and `max_escalation_rate=0.08` when macOS
  battery drops below `20%` off AC power).
- Optional single critique-guided revision ONLY when `best.prm_prob < tau_revise` (`0.40`),
  retaining the revision strictly if `rev.prm_prob > best.prm_prob`.
- Live rolling telemetry (`escalation_rate`, `avg_candidates`, `revision_rate`,
  `deterministic_short_circuits`, `budget_capped_turns`).
"""

from __future__ import annotations

import math
import platform
import re
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

ADAPTER_NONE = "NONE"
ADAPTER_THINK_PRM = "THINK_PRM"
ADAPTER_SLEEP_DELTA = "SLEEP_DELTA"

HARD_MAX_BEST_OF_N = 4

VERIFIER_SYSTEM_PROMPT = (
    "You are ThinkPRM, a strict step-by-step solution verifier. "
    "Check every reasoning step, code edge case, formatting constraint, calculation, "
    "and factual claim. Conclude with `Verdict: PASS` or `Verdict: FAIL`."
)


# ---------------------------------------------------------------------------
# Configuration, Power Sensing, Data Structures & Duck-Typed Engine Protocol
# ---------------------------------------------------------------------------


@dataclass
class EscalationConfig:
    """Configuration for Control Loop 3.1 confidence-gated B8 ThinkPRM escalation."""

    tau_accept: float = 0.72
    tau_revise: float = 0.40
    min_mean_logprob: float = -0.35
    best_of_n: int = 4
    enable_revision: bool = True
    max_escalation_rate: float = 0.20
    low_battery_pct: float = 20.0
    low_battery_best_of_n: int = 2
    low_battery_max_escalation_rate: float = 0.08

    # Generation & ranking parameters matching ENGINE_HARNESS_SPEC Control Loop 3.1
    max_new_tokens: int = 384
    temperature: float = 0.65
    top_p: float = 0.95
    critique_max_new_tokens: int = 48
    logprob_tiebreak_weight: float = 0.05

    # Token-bucket rate limiter guaranteeing rolling escalation_rate <= effective_max_escalation_rate
    enforce_escalation_budget: bool = True
    budget_burst: float = 1.0

    def __post_init__(self) -> None:
        if not (0.0 <= self.tau_revise <= 1.0):
            raise ValueError(f"tau_revise must be in [0, 1], got {self.tau_revise}")
        if not (0.0 <= self.tau_accept <= 1.0):
            raise ValueError(f"tau_accept must be in [0, 1], got {self.tau_accept}")
        if not (1 <= self.best_of_n <= HARD_MAX_BEST_OF_N):
            raise ValueError(
                f"best_of_n must be in [1, {HARD_MAX_BEST_OF_N}] (hard turn compute cap), "
                f"got {self.best_of_n}"
            )
        if not (1 <= self.low_battery_best_of_n <= HARD_MAX_BEST_OF_N):
            raise ValueError(
                f"low_battery_best_of_n must be in [1, {HARD_MAX_BEST_OF_N}], "
                f"got {self.low_battery_best_of_n}"
            )
        if not (0.0 <= self.max_escalation_rate <= 1.0):
            raise ValueError(f"max_escalation_rate must be in [0, 1], got {self.max_escalation_rate}")
        if not (0.0 <= self.low_battery_max_escalation_rate <= 1.0):
            raise ValueError(
                f"low_battery_max_escalation_rate must be in [0, 1], "
                f"got {self.low_battery_max_escalation_rate}"
            )


@dataclass(frozen=True)
class PowerState:
    """Host battery & AC power telemetry used for low-battery compute tightening."""

    battery_pct: float | None
    on_ac_power: bool
    is_charging: bool = False
    source: str = "unknown"

    def is_low_battery(self, threshold_pct: float = 20.0) -> bool:
        """Return True iff running on battery (not AC) strictly below `threshold_pct`."""
        if self.on_ac_power:
            return False
        if self.battery_pct is None:
            return False
        return self.battery_pct < threshold_pct


def read_macos_power_state(*, timeout_s: float = 1.5) -> PowerState:
    """Read live battery percentage and AC connection state via macOS `ioreg` / `pmset`.

    Falls back gracefully to `on_ac_power=True, battery_pct=None` on desktop Macs or non-macOS hosts.
    """
    if platform.system() != "Darwin":
        return PowerState(battery_pct=None, on_ac_power=True, is_charging=False, source="non_macos")

    # 1. Preferred: fast IOKit `ioreg -rn AppleSmartBattery`
    try:
        proc = subprocess.run(
            ["ioreg", "-rn", "AppleSmartBattery"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        out = proc.stdout or ""
        if proc.returncode == 0 and out.strip():
            m_cur = re.search(r'"CurrentCapacity"\s*=\s*(\d+)', out)
            m_max = re.search(r'"MaxCapacity"\s*=\s*(\d+)', out)
            m_ext = re.search(r'"ExternalConnected"\s*=\s*(Yes|No)', out)
            m_chg = re.search(r'"IsCharging"\s*=\s*(Yes|No)', out)
            if m_cur and m_max:
                cur = int(m_cur.group(1))
                mx_cap = max(1, int(m_max.group(1)))
                pct = round(100.0 * cur / mx_cap, 2)
                on_ac = (m_ext.group(1) == "Yes") if m_ext else False
                charging = (m_chg.group(1) == "Yes") if m_chg else False
                return PowerState(
                    battery_pct=pct,
                    on_ac_power=on_ac,
                    is_charging=charging,
                    source="ioreg",
                )
    except (OSError, subprocess.SubprocessError):
        pass

    # 2. Fallback: `pmset -g batt`
    try:
        proc = subprocess.run(
            ["pmset", "-g", "batt"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        out = proc.stdout or ""
        if proc.returncode == 0 and out.strip():
            on_ac = "'AC Power'" in out
            m_pct = re.search(r"(\d+)%", out)
            pct = float(m_pct.group(1)) if m_pct else None
            charging = "charging;" in out.lower() and "discharging;" not in out.lower()
            return PowerState(
                battery_pct=pct,
                on_ac_power=on_ac,
                is_charging=charging,
                source="pmset",
            )
    except (OSError, subprocess.SubprocessError):
        pass

    return PowerState(battery_pct=None, on_ac_power=True, is_charging=False, source="fallback_ac")


@dataclass
class CandidateGeneration:
    """Single candidate rollout with token confidence & optional ThinkPRM score."""

    text: str
    mean_logprob: float = 0.0
    min_token_prob: float = 1.0
    gen_tokens: int = 0
    prompt_tokens: int = 0
    prm_prob: float = 0.0
    prm_margin: float = 0.0
    source: str = "greedy"
    latency_ms: float = 0.0
    deterministic_passed: bool | None = None
    verifier_message: str = ""


@dataclass
class TurnResult:
    """Outcome of a single Control Loop 3.1 turn."""

    text: str
    escalated: bool
    revised: bool
    prm_prob: float
    prm_margin: float = 0.0
    mean_logprob: float = 0.0
    n_candidates: int = 1
    chosen_source: str = "greedy"
    deterministic_verified: bool | None = None
    deterministic_short_circuited: bool = False
    verifier_message: str = ""
    revision_attempted: bool = False
    budget_capped: bool = False
    low_battery_mode: bool = False
    effective_best_of_n: int = 4
    critique: str | None = None
    candidates: list[CandidateGeneration] = field(default_factory=list)
    latency_ms: float = 0.0


@dataclass
class EscalationTelemetry:
    """Live rolling telemetry for Control Loop 3.1 SLA tracking."""

    total_turns: int = 0
    escalated_turns: int = 0
    revised_turns: int = 0
    revision_attempted_turns: int = 0
    deterministic_short_circuits: int = 0
    budget_capped_turns: int = 0
    low_battery_turns: int = 0
    total_candidates: int = 0
    total_latency_ms: float = 0.0

    @property
    def escalation_rate(self) -> float:
        return self.escalated_turns / self.total_turns if self.total_turns > 0 else 0.0

    @property
    def avg_candidates(self) -> float:
        return self.total_candidates / self.total_turns if self.total_turns > 0 else 0.0

    @property
    def revision_rate(self) -> float:
        return self.revised_turns / self.total_turns if self.total_turns > 0 else 0.0

    @property
    def short_circuit_rate(self) -> float:
        return self.deterministic_short_circuits / self.total_turns if self.total_turns > 0 else 0.0

    @property
    def avg_latency_ms(self) -> float:
        return self.total_latency_ms / self.total_turns if self.total_turns > 0 else 0.0

    def record(self, result: TurnResult) -> None:
        self.total_turns += 1
        if result.escalated:
            self.escalated_turns += 1
        if result.revised:
            self.revised_turns += 1
        if result.revision_attempted:
            self.revision_attempted_turns += 1
        if result.deterministic_short_circuited:
            self.deterministic_short_circuits += 1
        if result.budget_capped:
            self.budget_capped_turns += 1
        if result.low_battery_mode:
            self.low_battery_turns += 1
        self.total_candidates += result.n_candidates
        self.total_latency_ms += result.latency_ms

    def snapshot(self) -> dict[str, Any]:
        return {
            "total_turns": self.total_turns,
            "escalated_turns": self.escalated_turns,
            "escalation_rate": round(self.escalation_rate, 4),
            "avg_candidates": round(self.avg_candidates, 4),
            "revised_turns": self.revised_turns,
            "revision_attempted_turns": self.revision_attempted_turns,
            "revision_rate": round(self.revision_rate, 4),
            "deterministic_short_circuits": self.deterministic_short_circuits,
            "short_circuit_rate": round(self.short_circuit_rate, 4),
            "budget_capped_turns": self.budget_capped_turns,
            "low_battery_turns": self.low_battery_turns,
            "avg_latency_ms": round(self.avg_latency_ms, 3),
        }

    def reset(self) -> None:
        self.total_turns = 0
        self.escalated_turns = 0
        self.revised_turns = 0
        self.revision_attempted_turns = 0
        self.deterministic_short_circuits = 0
        self.budget_capped_turns = 0
        self.low_battery_turns = 0
        self.total_candidates = 0
        self.total_latency_ms = 0.0


DeterministicVerifier = Callable[[str], tuple[bool, str]]
PowerProbe = Callable[[], PowerState]


@runtime_checkable
class EscalationEngine(Protocol):
    """Duck-typed engine contract compatible with `MLXLocalBackend` + `DualAdapterManager`.

    Implementations execute generation with `adapter="NONE"` (folded champion) and
    verification / critique with `adapter="THINK_PRM"` (`<7 ms` dual-adapter hot-swap).
    """

    def generate(
        self,
        prompt: str,
        *,
        adapter: str = ADAPTER_NONE,
        speculative_b9: bool = True,
        do_sample: bool = False,
        return_token_logprobs: bool = True,
        max_new_tokens: int = 384,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> CandidateGeneration: ...

    def generate_batch(
        self,
        prompt: str,
        *,
        adapter: str = ADAPTER_NONE,
        speculative_b9: bool = False,
        do_sample: bool = True,
        temperature: float = 0.65,
        top_p: float = 0.95,
        n: int = 3,
        max_new_tokens: int = 384,
    ) -> list[CandidateGeneration]: ...

    def score_think_prm(
        self,
        prompt: str,
        candidates: Sequence[str],
        *,
        adapter: str = ADAPTER_THINK_PRM,
    ) -> tuple[list[float], list[float]] | tuple[float, float]: ...

    def generate_critique(
        self,
        prompt: str,
        candidate: str,
        *,
        adapter: str = ADAPTER_THINK_PRM,
        max_new_tokens: int = 48,
    ) -> str: ...


# ---------------------------------------------------------------------------
# Prompt Builders & Threshold Calibration Helpers
# ---------------------------------------------------------------------------


def _truncate_for_prm(text: str, max_chars: int = 1800) -> str:
    if len(text) <= max_chars:
        return text
    head = (max_chars * 2) // 3
    tail = max_chars - head - 20
    return text[:head] + "\n...[truncated]...\n" + text[-tail:]


def build_direct_verdict_prompt(prompt: str, candidate: str) -> str:
    """Single-forward prefill prompt ending with `Verdict:` for ThinkPRM PASS/FAIL scoring."""
    return (
        f"{VERIFIER_SYSTEM_PROMPT}\n\n"
        f"[PROBLEM]\n{_truncate_for_prm(prompt, 1800)}\n\n"
        f"[CANDIDATE]\n{_truncate_for_prm(candidate, 1400)}\n\n"
        f"[VERIFICATION]\nVerdict:"
    )


def build_step_audit_prompt(prompt: str, candidate: str) -> str:
    """Generative step-level audit prompt for concise ThinkPRM critique generation."""
    return (
        f"{VERIFIER_SYSTEM_PROMPT}\n\n"
        f"[PROBLEM]\n{_truncate_for_prm(prompt, 1800)}\n\n"
        f"[CANDIDATE]\n{_truncate_for_prm(candidate, 1400)}\n\n"
        f"[STEP_AUDIT]\n"
    )


def build_revision_prompt(prompt: str, previous_draft: str, critique: str) -> str:
    """Construct the single critique-guided revision prompt."""
    return (
        f"{prompt}\n\n"
        f"Previous draft attempt:\n{_truncate_for_prm(previous_draft, 1200)}\n\n"
        f"Verifier critique:\n{critique.strip()}\n\n"
        "Carefully fix any issues noted above and provide ONLY the corrected final answer."
    )


def _normalize_prm_scores(
    raw: tuple[Any, Any],
    expected_n: int,
) -> tuple[list[float], list[float]]:
    """Accept either `(list[float], list[float])` or scalar `(float, float)` for N=1."""
    probs_raw, margins_raw = raw
    if isinstance(probs_raw, (int, float)):
        probs = [float(probs_raw)]
    else:
        probs = [float(x) for x in probs_raw]
    if isinstance(margins_raw, (int, float)):
        margins = [float(margins_raw)]
    else:
        margins = [float(x) for x in margins_raw]
    if len(probs) != expected_n or len(margins) != expected_n:
        raise ValueError(
            f"score_think_prm returned ({len(probs)}, {len(margins)}) items, expected {expected_n}"
        )
    probs = [max(0.0, min(1.0, p)) for p in probs]
    return probs, margins


def compute_binary_auroc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    """Compute exact Mann-Whitney / Wilcoxon AUROC without external dependencies."""
    if not pos_scores or not neg_scores:
        return 0.5
    wins = 0.0
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos_scores) * len(neg_scores))


def calibrate_escalation_thresholds(
    val_records: Sequence[tuple[float, bool]],
    *,
    target_escalation_rate: float = 0.18,
    min_tau_accept: float = 0.45,
    max_tau_accept: float = 0.90,
) -> dict[str, float]:
    """Calibrate `tau_accept` and `tau_revise` strictly on held-out on-policy `train_val` rollouts.

    Args:
        val_records: Sequence of `(prm_prob_c0, passed_verifier)` tuples from the Stage 3 champion.
        target_escalation_rate: Desired escalation budget (spec target: `[0.15, 0.20]`).
    """
    if not val_records:
        return {
            "tau_accept": 0.72,
            "tau_revise": 0.40,
            "auroc": 0.5,
            "expected_escalation_rate": 0.0,
        }
    probs = sorted(float(p) for p, _ in val_records)
    pos = [float(p) for p, ok in val_records if ok]
    neg = [float(p) for p, ok in val_records if not ok]

    q_idx = min(len(probs) - 1, max(0, int(math.floor(len(probs) * target_escalation_rate))))
    quantile_thr = probs[q_idx]
    if pos and neg:
        midpoint = 0.5 * ((sum(pos) / len(pos)) + (sum(neg) / len(neg)))
        tau_accept = max(min_tau_accept, min(max_tau_accept, 0.5 * midpoint + 0.5 * quantile_thr))
    else:
        tau_accept = max(min_tau_accept, min(max_tau_accept, quantile_thr))
    tau_revise = max(0.20, min(0.50, tau_accept - 0.30))

    esc_count = sum(1 for p, _ in val_records if p < tau_accept)
    return {
        "tau_accept": round(tau_accept, 4),
        "tau_revise": round(tau_revise, 4),
        "auroc": round(compute_binary_auroc(pos, neg), 4),
        "expected_escalation_rate": round(esc_count / len(val_records), 4),
    }


# ---------------------------------------------------------------------------
# Duck-Typed Bridge for MLXLocalBackend + DualAdapterManager
# ---------------------------------------------------------------------------


class DualAdapterBackendBridge:
    """Adapter bridging an `MLXLocalBackend` + `DualAdapterManager` onto `EscalationEngine`.

    Switches zero-copy LoRA slots via `adapter_manager.set_adapter(slot)` (or `activate(slot)`),
    routing System-1 generation to `NONE` (with B9 speculative verify enabled) and verification
    / critique to `THINK_PRM` with isolated KV namespaces (`kv_namespace="gen" | "prm"`).
    """

    def __init__(
        self,
        backend: Any,
        adapter_manager: Any | None = None,
        *,
        pass_token_id: int | None = None,
        fail_token_id: int | None = None,
    ) -> None:
        self.backend = backend
        self.adapter_manager = adapter_manager
        self.pass_token_id = pass_token_id
        self.fail_token_id = fail_token_id

    def _select_adapter(self, adapter: str) -> None:
        mgr = self.adapter_manager
        if mgr is None:
            return
        if hasattr(mgr, "set_adapter"):
            mgr.set_adapter(adapter)
        elif hasattr(mgr, "activate"):
            mgr.activate(adapter)
        elif hasattr(mgr, "switch"):
            mgr.switch(adapter)

    def _invoke_backend_generate(
        self,
        prompt: str,
        *,
        speculative_b9: bool,
        do_sample: bool,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        kv_namespace: str,
    ) -> CandidateGeneration:
        t0 = time.perf_counter()
        if hasattr(self.backend, "generate_candidate"):
            res = self.backend.generate_candidate(
                prompt,
                speculative_b9=speculative_b9,
                do_sample=do_sample,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                kv_namespace=kv_namespace,
            )
            if isinstance(res, CandidateGeneration):
                return res
            if isinstance(res, dict):
                return CandidateGeneration(
                    text=str(res.get("text", "")),
                    mean_logprob=float(res.get("mean_logprob", 0.0)),
                    min_token_prob=float(res.get("min_token_prob", 1.0)),
                    gen_tokens=int(res.get("gen_tokens", 0)),
                    prompt_tokens=int(res.get("prompt_tokens", 0)),
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                )
        if hasattr(self.backend, "generate_text"):
            text = str(
                self.backend.generate_text(
                    prompt,
                    max_tokens=max_new_tokens,
                    temperature=temperature if do_sample else 0.0,
                    top_p=top_p,
                )
            )
            return CandidateGeneration(
                text=text,
                mean_logprob=-0.1,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
        raise AttributeError(
            f"Backend {type(self.backend).__name__} must expose `generate_candidate` or `generate_text`"
        )

    def generate(
        self,
        prompt: str,
        *,
        adapter: str = ADAPTER_NONE,
        speculative_b9: bool = True,
        do_sample: bool = False,
        return_token_logprobs: bool = True,
        max_new_tokens: int = 384,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> CandidateGeneration:
        del return_token_logprobs
        self._select_adapter(adapter)
        cand = self._invoke_backend_generate(
            prompt,
            speculative_b9=speculative_b9,
            do_sample=do_sample,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            kv_namespace="gen",
        )
        cand.source = "greedy" if not do_sample else "sample"
        return cand

    def generate_batch(
        self,
        prompt: str,
        *,
        adapter: str = ADAPTER_NONE,
        speculative_b9: bool = False,
        do_sample: bool = True,
        temperature: float = 0.65,
        top_p: float = 0.95,
        n: int = 3,
        max_new_tokens: int = 384,
    ) -> list[CandidateGeneration]:
        self._select_adapter(adapter)
        if hasattr(self.backend, "generate_candidates_batch"):
            return list(
                self.backend.generate_candidates_batch(
                    prompt,
                    n=n,
                    speculative_b9=speculative_b9,
                    do_sample=do_sample,
                    temperature=temperature,
                    top_p=top_p,
                    max_new_tokens=max_new_tokens,
                    kv_namespace="gen",
                )
            )
        out: list[CandidateGeneration] = []
        for _ in range(max(0, n)):
            cand = self._invoke_backend_generate(
                prompt,
                speculative_b9=speculative_b9,
                do_sample=do_sample,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                kv_namespace="gen",
            )
            cand.source = "sample"
            out.append(cand)
        return out

    def score_think_prm(
        self,
        prompt: str,
        candidates: Sequence[str],
        *,
        adapter: str = ADAPTER_THINK_PRM,
    ) -> tuple[list[float], list[float]]:
        self._select_adapter(adapter)
        verdict_prompts = [build_direct_verdict_prompt(prompt, c) for c in candidates]
        if hasattr(self.backend, "score_verdict_logits"):
            margins = [
                float(m)
                for m in self.backend.score_verdict_logits(
                    verdict_prompts,
                    pass_token_id=self.pass_token_id,
                    fail_token_id=self.fail_token_id,
                    kv_namespace="prm",
                )
            ]
            probs = [1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, m)))) for m in margins]
            return probs, margins
        raise AttributeError(
            f"Backend {type(self.backend).__name__} must expose `score_verdict_logits` for ThinkPRM scoring"
        )

    def generate_critique(
        self,
        prompt: str,
        candidate: str,
        *,
        adapter: str = ADAPTER_THINK_PRM,
        max_new_tokens: int = 48,
    ) -> str:
        self._select_adapter(adapter)
        audit_prompt = build_step_audit_prompt(prompt, candidate)
        cand = self._invoke_backend_generate(
            audit_prompt,
            speculative_b9=False,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            top_p=1.0,
            kv_namespace="prm",
        )
        return cand.text.strip()


# ---------------------------------------------------------------------------
# Control Loop 3.1: AdaptiveThinkPRMEscalator
# ---------------------------------------------------------------------------


class AdaptiveThinkPRMEscalator:
    """Confidence-gated B8 On-Policy ThinkPRM Escalation controller (Control Loop 3.1).

    Exact execution flow:
    1. System-1 greedy decode (`adapter="NONE"`, `speculative_b9=True`, `do_sample=False`).
    2. Deterministic verifier short-circuit: if `deterministic_verifier` is supplied and passes,
       return immediately with `0` extra candidates and `0` ThinkPRM calls.
    3. Single `THINK_PRM` prefill score (`adapter="THINK_PRM"`). Fast-return if
       `p0 >= tau_accept` and `c0.mean_logprob >= min_mean_logprob` (and deterministic verifier
       did not explicitly reject `c0`).
    4. Best-of-N escalation (`N <= 4`, auto-tightened to `N=2` and `max_escalation_rate=0.08`
       when battery `< 20%` off AC power), respecting rolling escalation budget.
    5. Optional single critique-guided revision ONLY if `best.prm_prob < tau_revise`,
       retaining the revision strictly if `rev.prm_prob > best.prm_prob` (or if it fixes a
       previously failing deterministic verification check).
    """

    def __init__(
        self,
        engine: EscalationEngine,
        config: EscalationConfig | None = None,
        *,
        power_probe: PowerProbe | None = None,
    ) -> None:
        self.engine = engine
        self.config = config or EscalationConfig()
        self.power_probe: PowerProbe = power_probe or read_macos_power_state
        self.telemetry = EscalationTelemetry()

    def effective_limits(self, power_state: PowerState | None = None) -> tuple[int, float, bool]:
        """Compute `(effective_best_of_n, effective_max_escalation_rate, low_battery_mode)`."""
        ps = power_state if power_state is not None else self.power_probe()
        low_batt = ps.is_low_battery(self.config.low_battery_pct)
        if low_batt:
            eff_n = min(HARD_MAX_BEST_OF_N, self.config.best_of_n, self.config.low_battery_best_of_n)
            eff_rate = min(self.config.max_escalation_rate, self.config.low_battery_max_escalation_rate)
        else:
            eff_n = min(HARD_MAX_BEST_OF_N, self.config.best_of_n)
            eff_rate = self.config.max_escalation_rate
        return eff_n, eff_rate, low_batt

    def _can_consume_escalation_budget(self, eff_max_rate: float) -> bool:
        """Check whether rolling escalation budget allows escalating the current turn."""
        if not self.config.enforce_escalation_budget:
            return True
        if eff_max_rate <= 0.0:
            return False
        if eff_max_rate >= 1.0:
            return True
        # Allow initial burst up to `budget_burst` (e.g. 1.0 so a single turn on low battery
        # can still verify N=2 tightening), then enforce exact rolling rate <= eff_max_rate.
        next_escalated = self.telemetry.escalated_turns + 1
        next_total = self.telemetry.total_turns + 1
        if self.telemetry.escalated_turns < int(math.floor(self.config.budget_burst)):
            return True
        return (next_escalated / next_total) <= (eff_max_rate + 1e-9)

    def _update_budget(self, *, escalated: bool, eff_max_rate: float) -> None:
        del escalated, eff_max_rate

    def _rank_key(self, cand: CandidateGeneration) -> tuple[int, float]:
        det_rank = 1 if cand.deterministic_passed is True else 0
        score = cand.prm_prob + self.config.logprob_tiebreak_weight * cand.mean_logprob
        return (det_rank, score)

    def solve_turn(
        self,
        prompt: str,
        *,
        deterministic_verifier: DeterministicVerifier | None = None,
        power_state: PowerState | None = None,
    ) -> TurnResult:
        """Execute one full Control Loop 3.1 turn with live telemetry accounting."""
        t0 = time.perf_counter()
        cfg = self.config
        eff_best_of_n, eff_max_rate, low_battery = self.effective_limits(power_state)

        # 1. Fast System-1 pass: Folded Champion (adapter=NONE) + B9 FP16 MTP greedy decode
        c0 = self.engine.generate(
            prompt,
            adapter=ADAPTER_NONE,
            speculative_b9=True,
            do_sample=False,
            return_token_logprobs=True,
            max_new_tokens=cfg.max_new_tokens,
        )
        c0.source = "greedy"

        # 2. Deterministic Verifier Short-Circuit: skip ThinkPRM + Best-of-N when exact check passes!
        det_passed_c0: bool | None = None
        det_msg_c0 = ""
        if deterministic_verifier is not None:
            passed, msg = deterministic_verifier(c0.text)
            det_passed_c0 = bool(passed)
            det_msg_c0 = str(msg)
            c0.deterministic_passed = det_passed_c0
            c0.verifier_message = det_msg_c0
            if det_passed_c0:
                c0.prm_prob = 1.0
                c0.prm_margin = 10.0
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                res = TurnResult(
                    text=c0.text,
                    escalated=False,
                    revised=False,
                    prm_prob=1.0,
                    prm_margin=10.0,
                    mean_logprob=c0.mean_logprob,
                    n_candidates=1,
                    chosen_source="greedy",
                    deterministic_verified=True,
                    deterministic_short_circuited=True,
                    verifier_message=det_msg_c0,
                    low_battery_mode=low_battery,
                    effective_best_of_n=eff_best_of_n,
                    candidates=[c0],
                    latency_ms=elapsed_ms,
                )
                self._update_budget(escalated=False, eff_max_rate=eff_max_rate)
                self.telemetry.record(res)
                return res

        # 3. Single THINK_PRM prefill scoring pass (<7 ms hot-swap)
        probs0, margins0 = _normalize_prm_scores(
            self.engine.score_think_prm(prompt, [c0.text], adapter=ADAPTER_THINK_PRM),
            expected_n=1,
        )
        p0, m0 = probs0[0], margins0[0]
        c0.prm_prob = p0
        c0.prm_margin = m0

        # Fast-path accept if ThinkPRM confident AND base logprob confident AND not det-rejected
        if (
            det_passed_c0 is not False
            and p0 >= cfg.tau_accept
            and c0.mean_logprob >= cfg.min_mean_logprob
        ):
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            res = TurnResult(
                text=c0.text,
                escalated=False,
                revised=False,
                prm_prob=p0,
                prm_margin=m0,
                mean_logprob=c0.mean_logprob,
                n_candidates=1,
                chosen_source="greedy",
                deterministic_verified=det_passed_c0,
                deterministic_short_circuited=False,
                verifier_message=det_msg_c0,
                low_battery_mode=low_battery,
                effective_best_of_n=eff_best_of_n,
                candidates=[c0],
                latency_ms=elapsed_ms,
            )
            self._update_budget(escalated=False, eff_max_rate=eff_max_rate)
            self.telemetry.record(res)
            return res

        # 4. Escalation Gate: check N > 1 and rolling escalation budget
        if eff_best_of_n <= 1 or not self._can_consume_escalation_budget(eff_max_rate):
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            res = TurnResult(
                text=c0.text,
                escalated=False,
                revised=False,
                prm_prob=p0,
                prm_margin=m0,
                mean_logprob=c0.mean_logprob,
                n_candidates=1,
                chosen_source="greedy",
                deterministic_verified=det_passed_c0,
                deterministic_short_circuited=False,
                verifier_message=det_msg_c0,
                budget_capped=eff_best_of_n > 1,
                low_battery_mode=low_battery,
                effective_best_of_n=eff_best_of_n,
                candidates=[c0],
                latency_ms=elapsed_ms,
            )
            self._update_budget(escalated=False, eff_max_rate=eff_max_rate)
            self.telemetry.record(res)
            return res

        # 5. Escalation path: Best-of-N (N <= 4, or N=2 on low battery)
        n_extra = eff_best_of_n - 1
        extras = list(
            self.engine.generate_batch(
                prompt,
                adapter=ADAPTER_NONE,
                speculative_b9=False,
                do_sample=True,
                temperature=cfg.temperature,
                top_p=cfg.top_p,
                n=n_extra,
                max_new_tokens=cfg.max_new_tokens,
            )
        )[:n_extra]

        if extras:
            ex_probs, ex_margins = _normalize_prm_scores(
                self.engine.score_think_prm(
                    prompt,
                    [c.text for c in extras],
                    adapter=ADAPTER_THINK_PRM,
                ),
                expected_n=len(extras),
            )
            for cand, pv, mv in zip(extras, ex_probs, ex_margins, strict=True):
                cand.prm_prob = pv
                cand.prm_margin = mv
                cand.source = "sample"
                if deterministic_verifier is not None:
                    passed, msg = deterministic_verifier(cand.text)
                    cand.deterministic_passed = bool(passed)
                    cand.verifier_message = str(msg)

        candidates: list[CandidateGeneration] = [c0, *extras]
        best = max(candidates, key=self._rank_key)

        # 6. Optional single critique-guided revision ONLY if best.prm_prob < tau_revise
        #    (and not already verified by an exact deterministic verifier)
        critique_text: str | None = None
        revision_attempted = False
        revised = False
        if (
            cfg.enable_revision
            and best.deterministic_passed is not True
            and best.prm_prob < cfg.tau_revise
        ):
            revision_attempted = True
            critique_text = self.engine.generate_critique(
                prompt,
                best.text,
                adapter=ADAPTER_THINK_PRM,
                max_new_tokens=cfg.critique_max_new_tokens,
            )
            rev_prompt = build_revision_prompt(prompt, best.text, critique_text)
            rev = self.engine.generate(
                rev_prompt,
                adapter=ADAPTER_NONE,
                speculative_b9=True,
                do_sample=False,
                return_token_logprobs=True,
                max_new_tokens=cfg.max_new_tokens,
            )
            rev.source = "revision"
            rev_probs, rev_margins = _normalize_prm_scores(
                self.engine.score_think_prm(prompt, [rev.text], adapter=ADAPTER_THINK_PRM),
                expected_n=1,
            )
            rev.prm_prob = rev_probs[0]
            rev.prm_margin = rev_margins[0]
            if deterministic_verifier is not None:
                r_passed, r_msg = deterministic_verifier(rev.text)
                rev.deterministic_passed = bool(r_passed)
                rev.verifier_message = str(r_msg)
            candidates.append(rev)

            # Keep revision strictly if it improves deterministic pass or has strictly higher prm_prob
            keep_rev = (
                rev.deterministic_passed is True and best.deterministic_passed is not True
            ) or (
                (rev.deterministic_passed is not False or best.deterministic_passed is False)
                and rev.prm_prob > best.prm_prob
            )
            if keep_rev:
                best = rev
                revised = True

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        res = TurnResult(
            text=best.text,
            escalated=True,
            revised=revised,
            prm_prob=best.prm_prob,
            prm_margin=best.prm_margin,
            mean_logprob=best.mean_logprob,
            n_candidates=len(candidates),
            chosen_source=best.source,
            deterministic_verified=best.deterministic_passed,
            deterministic_short_circuited=False,
            verifier_message=best.verifier_message,
            revision_attempted=revision_attempted,
            low_battery_mode=low_battery,
            effective_best_of_n=eff_best_of_n,
            critique=critique_text,
            candidates=candidates,
            latency_ms=elapsed_ms,
        )
        self._update_budget(escalated=True, eff_max_rate=eff_max_rate)
        self.telemetry.record(res)
        return res


def solve_turn_adaptive(
    engine: EscalationEngine,
    prompt: str,
    cfg: EscalationConfig | None = None,
    *,
    deterministic_verifier: DeterministicVerifier | None = None,
    power_state: PowerState | None = None,
) -> TurnResult:
    """Stateless convenience entry point mirroring `ENGINE_HARNESS_SPEC.md` Control Loop 3.1."""
    escalator = AdaptiveThinkPRMEscalator(engine, cfg)
    return escalator.solve_turn(
        prompt,
        deterministic_verifier=deterministic_verifier,
        power_state=power_state,
    )


__all__ = [
    "ADAPTER_NONE",
    "ADAPTER_SLEEP_DELTA",
    "ADAPTER_THINK_PRM",
    "AdaptiveThinkPRMEscalator",
    "CandidateGeneration",
    "DeterministicVerifier",
    "DualAdapterBackendBridge",
    "EscalationConfig",
    "EscalationEngine",
    "EscalationTelemetry",
    "HARD_MAX_BEST_OF_N",
    "PowerProbe",
    "PowerState",
    "TurnResult",
    "VERIFIER_SYSTEM_PROMPT",
    "build_direct_verdict_prompt",
    "build_revision_prompt",
    "build_step_audit_prompt",
    "calibrate_escalation_thresholds",
    "compute_binary_auroc",
    "read_macos_power_state",
    "solve_turn_adaptive",
]
