"""Tier-1 ATTC Production Port: Co-Resident Cross-Scale Cascade & Flagship Pairwise Verifier.

Implements our empirically verified Apple Silicon M5 Pro Tier-1 inference-only winners:
- Zero-sudo macOS power, thermal, and unified-memory headroom sensor (`ATTCSystemPowerState`,
  `read_apple_silicon_power_state`) covering 48 GB (`37.44 GiB` Metal WS) and 64 GB (`49.92 GiB`)
  MacBook envelopes, degrading cleanly to nominal on non-macOS hosts.
- Zero-leakage `<1 ms` syntactic/format verifier (`IntrinsicVerifier`, `verify_response_intrinsic`)
  checking non-empty visible output, closed `</think>`, Python `ast.parse()`, balanced JSON
  parsing, and tail repetition-loop detection.
- Exact O(n) prefix-sum DeepConf rolling-window confidence (`DeepConfStats`, `compute_deepconf`,
  `compute_stabilized_voting_weights`).
- Optional `<1 MB` pure-NumPy `PrefillDifficultyProbe` predicting prompt easiness in `<0.5 ms`.
- Co-resident cross-scale fast -> strong cascade (`CoResidentCascadeConfig`,
  `CoResidentCascadeEngine`, `EscalationTokenBucket`, `CascadeMetrics`) with explicit 48/64 GB
  fit validation (`qwen3-4b + gemma4-26b` = `17.91 GiB`, `qwen3.5-2b + gemma4-26b` = `15.89 GiB`),
  selective escalation gated by intrinsic checks + DeepConf + token-bucket rate limiter, and an
  automatic battery/thermal/headroom governor.
- Flagship-only selective pairwise verification (`SelectivePairwiseVerifier`) enforcing the
  empirical Verifier Capacity Threshold Law (`min_strong_params_b = 20.0`).
"""

from __future__ import annotations

import ast
import json
import logging
import math
import os
import platform
import re
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

try:
    import psutil
except ImportError:  # pragma: no cover - psutil is a core sg-infer dependency
    psutil = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Hardware Envelopes & Co-Resident Model Registry (Apple Silicon M5 Pro)
# ---------------------------------------------------------------------------

METAL_WS_48GB_GIB = 37.44
METAL_WS_64GB_GIB = 49.92
DEFAULT_MIN_OS_HEADROOM_GIB = 8.0
DEFAULT_LOW_BATTERY_PCT = 20.0
VERIFIER_CAPACITY_THRESHOLD_B = 20.0

_THERMAL_ORDER: dict[str, int] = {
    "nominal": 0,
    "fair": 1,
    "serious": 2,
    "critical": 3,
}


@dataclass(frozen=True)
class HardwareEnvelope:
    """Reference Apple Silicon unified-memory hardware profile."""

    profile_id: str
    name: str
    total_ram_gb: float
    usable_metal_ws_gib: float
    min_os_headroom_gib: float = DEFAULT_MIN_OS_HEADROOM_GIB


HARDWARE_ENVELOPES: dict[str, HardwareEnvelope] = {
    "m5_pro_48gb": HardwareEnvelope(
        profile_id="m5_pro_48gb",
        name="MacBook Pro M5 Pro 48 GB (Primary)",
        total_ram_gb=48.0,
        usable_metal_ws_gib=METAL_WS_48GB_GIB,
        min_os_headroom_gib=8.0,
    ),
    "m5_pro_64gb": HardwareEnvelope(
        profile_id="m5_pro_64gb",
        name="MacBook Pro M5 Pro 64 GB (Secondary)",
        total_ram_gb=64.0,
        usable_metal_ws_gib=METAL_WS_64GB_GIB,
        min_os_headroom_gib=10.0,
    ),
}


@dataclass(frozen=True)
class CoResidentModelSpec:
    """Static footprint & capacity metadata for co-resident cascade models."""

    alias: str
    total_params_b: float
    active_params_b: float
    q4_weights_gib: float
    architecture: Literal["dense", "moe", "hybrid_deltanet", "hybrid_conv"]
    typical_decode_tok_s: float = 0.0


KNOWN_CORESIDENT_MODELS: dict[str, CoResidentModelSpec] = {
    "qwen3-1.7b": CoResidentModelSpec(
        alias="qwen3-1.7b",
        total_params_b=1.72,
        active_params_b=1.72,
        q4_weights_gib=0.90,
        architecture="dense",
        typical_decode_tok_s=165.0,
    ),
    "qwen3.5-2b": CoResidentModelSpec(
        alias="qwen3.5-2b",
        total_params_b=2.03,
        active_params_b=2.03,
        q4_weights_gib=1.30,
        architecture="hybrid_deltanet",
        typical_decode_tok_s=136.0,
    ),
    "qwen3-4b": CoResidentModelSpec(
        alias="qwen3-4b",
        total_params_b=4.02,
        active_params_b=4.02,
        q4_weights_gib=2.11,
        architecture="dense",
        typical_decode_tok_s=77.2,
    ),
    "gemma4-26b": CoResidentModelSpec(
        alias="gemma4-26b",
        total_params_b=25.23,
        active_params_b=4.00,
        q4_weights_gib=13.47,
        architecture="moe",
        typical_decode_tok_s=58.0,
    ),
    "loyal-27b": CoResidentModelSpec(
        alias="loyal-27b",
        total_params_b=26.90,
        active_params_b=26.90,
        q4_weights_gib=6.16,
        architecture="hybrid_deltanet",
        typical_decode_tok_s=45.0,
    ),
    "muse-30b": CoResidentModelSpec(
        alias="muse-30b",
        total_params_b=30.00,
        active_params_b=28.00,
        q4_weights_gib=14.59,
        architecture="dense",
        typical_decode_tok_s=18.0,
    ),
}

# Verified live M5 Pro peak Metal working-set measurements for canonical co-resident pairs
EMPIRICAL_CORESIDENT_PEAK_GIB: dict[tuple[str, str], float] = {
    ("qwen3-4b", "gemma4-26b"): 17.91,
    ("qwen3.5-2b", "gemma4-26b"): 15.89,
}


class CoResidentFitError(ValueError):
    """Raised when a co-resident model pair exceeds the target Apple Silicon Metal working set."""


class VerifierCapacityError(ValueError):
    """Raised when pairwise self-verification is strictly invoked on a model below capacity floor."""


# ---------------------------------------------------------------------------
# Zero-Sudo Apple Silicon Power, Thermal & Unified-Memory Headroom Sensor
# ---------------------------------------------------------------------------

_IOREG_CUR_CAP_RE = re.compile(r'"CurrentCapacity"\s*=\s*(\d+)')
_IOREG_MAX_CAP_RE = re.compile(r'"MaxCapacity"\s*=\s*(\d+)')
_IOREG_EXT_CONN_RE = re.compile(r'"ExternalConnected"\s*=\s*(Yes|No)')
_IOREG_CHARGING_RE = re.compile(r'"IsCharging"\s*=\s*(Yes|No)')
_PMSET_BATT_PCT_RE = re.compile(r"(\d+)%")
_THERM_SPEED_RE = re.compile(r"CPU_Speed_Limit\s*=\s*(\d+)")
_THERM_LEVEL_RE = re.compile(r"Thermal_Level\s*=\s*(\d+)")


@dataclass(frozen=True)
class ATTCSystemPowerState:
    """Zero-sudo macOS battery, AC power, thermal throttling, and unified-memory headroom state."""

    thermal_state: str = "nominal"  # nominal | fair | serious | critical
    battery_pct: float = 100.0
    on_ac: bool = True
    is_charging: bool = False
    headroom_gib: float = 24.0
    metal_ws_gib: float = METAL_WS_48GB_GIB
    total_ram_gb: float = 48.0
    source: str = "default"

    @property
    def on_ac_power(self) -> bool:
        """Compatibility alias matching `b8_escalation.PowerState.on_ac_power`."""
        return self.on_ac

    def is_low_battery(self, threshold_pct: float = DEFAULT_LOW_BATTERY_PCT) -> bool:
        """Return True iff running off AC power strictly below `threshold_pct`."""
        return (not self.on_ac) and (self.battery_pct < threshold_pct)

    def is_thermally_throttled(
        self,
        throttled_states: Sequence[str] = ("serious", "critical"),
    ) -> bool:
        """Return True iff current thermal state is in `throttled_states`."""
        return self.thermal_state.strip().lower() in {s.lower() for s in throttled_states}

    def is_memory_constrained(self, min_headroom_gib: float = DEFAULT_MIN_OS_HEADROOM_GIB) -> bool:
        """Return True iff unified-memory headroom falls below `min_headroom_gib`."""
        return self.headroom_gib < min_headroom_gib

    def throttle_reasons(
        self,
        *,
        low_battery_pct: float = DEFAULT_LOW_BATTERY_PCT,
        min_headroom_gib: float = DEFAULT_MIN_OS_HEADROOM_GIB,
        throttled_states: Sequence[str] = ("serious", "critical"),
    ) -> tuple[str, ...]:
        """Enumerate all active governor throttling triggers for telemetry."""
        reasons: list[str] = []
        if self.is_low_battery(low_battery_pct):
            reasons.append(f"low_battery_off_ac:{self.battery_pct:.1f}%")
        if self.is_thermally_throttled(throttled_states):
            reasons.append(f"thermal_{self.thermal_state.strip().lower()}")
        if self.is_memory_constrained(min_headroom_gib):
            reasons.append(f"low_headroom_gib:{self.headroom_gib:.2f}")
        return tuple(reasons)


def _worst_thermal_state(a: str, b: str) -> str:
    return a if _THERMAL_ORDER.get(a, 0) >= _THERMAL_ORDER.get(b, 0) else b


def _parse_ioreg_battery(output: str) -> tuple[float, bool, bool] | None:
    m_cur = _IOREG_CUR_CAP_RE.search(output)
    m_max = _IOREG_MAX_CAP_RE.search(output)
    if not (m_cur and m_max):
        return None
    cur = int(m_cur.group(1))
    mx_cap = max(1, int(m_max.group(1)))
    pct = round(min(100.0, max(0.0, 100.0 * cur / mx_cap)), 2)
    m_ext = _IOREG_EXT_CONN_RE.search(output)
    m_chg = _IOREG_CHARGING_RE.search(output)
    on_ac = (m_ext.group(1) == "Yes") if m_ext else True
    is_charging = (m_chg.group(1) == "Yes") if m_chg else False
    return pct, on_ac, is_charging


def _parse_pmset_therm(output: str) -> str:
    state = "nominal"
    m_speed = _THERM_SPEED_RE.search(output)
    if m_speed:
        speed_limit = int(m_speed.group(1))
        if speed_limit < 50:
            state = _worst_thermal_state(state, "critical")
        elif speed_limit < 75:
            state = _worst_thermal_state(state, "serious")
        elif speed_limit < 90:
            state = _worst_thermal_state(state, "fair")

    m_lvl = _THERM_LEVEL_RE.search(output)
    if m_lvl:
        lvl = int(m_lvl.group(1))
        if lvl >= 3:
            state = _worst_thermal_state(state, "critical")
        elif lvl == 2:
            state = _worst_thermal_state(state, "serious")
        elif lvl == 1:
            state = _worst_thermal_state(state, "fair")
    return state


def _sample_memory_headroom(
    profile_id: str,
    current_metal_gib: float | None = None,
) -> tuple[float, float, float]:
    """Return `(headroom_gib, usable_metal_ws_gib, total_ram_gb)` without triggering Metal init."""
    vm_avail_gib: float | None = None
    vm_total_gb: float | None = None
    rss_gib = 0.0
    if psutil is not None:
        try:
            vm = psutil.virtual_memory()
            vm_avail_gib = vm.available / (1024**3)
            vm_total_gb = vm.total / (1024**3)
            rss_gib = psutil.Process(os.getpid()).memory_info().rss / (1024**3)
        except Exception:
            pass

    if profile_id == "auto":
        resolved_id = "m5_pro_64gb" if (vm_total_gb is not None and vm_total_gb >= 56.0) else "m5_pro_48gb"
    else:
        resolved_id = profile_id if profile_id in HARDWARE_ENVELOPES else "m5_pro_48gb"

    env = HARDWARE_ENVELOPES[resolved_id]
    metal_gib = float(current_metal_gib) if current_metal_gib is not None else 0.0
    if current_metal_gib is None and "mlx.core" in sys.modules:
        try:
            mx = sys.modules["mlx.core"]
            if hasattr(mx, "get_active_memory"):
                active = float(mx.get_active_memory()) / (1024**3)
                peak = float(mx.get_peak_memory()) / (1024**3) if hasattr(mx, "get_peak_memory") else active
                metal_gib = max(active, peak)
        except Exception:
            pass

    used_gib = max(metal_gib, rss_gib)
    ws_headroom = max(0.0, env.usable_metal_ws_gib - used_gib)
    headroom_gib = min(ws_headroom, vm_avail_gib) if vm_avail_gib is not None else ws_headroom
    return round(headroom_gib, 3), env.usable_metal_ws_gib, env.total_ram_gb


def read_apple_silicon_power_state(
    *,
    profile_id: str = "m5_pro_48gb",
    timeout_s: float = 1.5,
    current_metal_gib: float | None = None,
) -> ATTCSystemPowerState:
    """Read live macOS battery, AC power, thermal throttling, and unified-memory headroom without sudo.

    Uses `ioreg -rn AppleSmartBattery` (with `pmset -g batt` fallback), `pmset -g therm`,
    and `psutil` unified-memory headroom against the 48 GB (`37.44 GiB`) or 64 GB (`49.92 GiB`)
    Apple Silicon Metal working-set envelope. Degrades cleanly to nominal on non-macOS systems.
    """
    headroom_gib, metal_ws_gib, total_ram_gb = _sample_memory_headroom(
        profile_id=profile_id,
        current_metal_gib=current_metal_gib,
    )

    if platform.system() != "Darwin":
        return ATTCSystemPowerState(
            thermal_state="nominal",
            battery_pct=100.0,
            on_ac=True,
            is_charging=False,
            headroom_gib=headroom_gib,
            metal_ws_gib=metal_ws_gib,
            total_ram_gb=total_ram_gb,
            source="non_darwin",
        )

    battery_pct = 100.0
    on_ac = True
    is_charging = False
    thermal_state = "nominal"
    sources: list[str] = []

    # 1. Preferred zero-sudo battery sensor: IOKit `ioreg -rn AppleSmartBattery`
    got_battery = False
    try:
        proc = subprocess.run(
            ["ioreg", "-rn", "AppleSmartBattery"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            parsed = _parse_ioreg_battery(proc.stdout)
            if parsed is not None:
                battery_pct, on_ac, is_charging = parsed
                got_battery = True
                sources.append("ioreg")
    except (OSError, subprocess.SubprocessError):
        pass

    # 2. Fallback battery sensor: `pmset -g batt`
    if not got_battery:
        try:
            proc = subprocess.run(
                ["pmset", "-g", "batt"],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                out = proc.stdout
                if "Battery Power" in out:
                    on_ac = False
                elif "AC Power" in out:
                    on_ac = True
                m_pct = _PMSET_BATT_PCT_RE.search(out)
                if m_pct:
                    battery_pct = float(m_pct.group(1))
                lower_out = out.lower()
                is_charging = "charging;" in lower_out and "discharging;" not in lower_out
                sources.append("pmset_batt")
        except (OSError, subprocess.SubprocessError):
            pass

    # 3. Thermal sensor: `pmset -g therm`
    try:
        proc = subprocess.run(
            ["pmset", "-g", "therm"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            thermal_state = _parse_pmset_therm(proc.stdout)
            sources.append("pmset_therm")
    except (OSError, subprocess.SubprocessError):
        pass

    return ATTCSystemPowerState(
        thermal_state=thermal_state,
        battery_pct=battery_pct,
        on_ac=on_ac,
        is_charging=is_charging,
        headroom_gib=headroom_gib,
        metal_ws_gib=metal_ws_gib,
        total_ram_gb=total_ram_gb,
        source="+".join(sources) if sources else "fallback_nominal",
    )


# ---------------------------------------------------------------------------
# Intrinsic Zero-Leakage Verifier (<1 ms)
# ---------------------------------------------------------------------------

_THINK_OPEN_RE = re.compile(r"<think>", re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)
_FENCED_BLOCK_RE = re.compile(r"```([a-zA-Z0-9_+-]*)[ \t]*\r?\n(.*?)```", re.DOTALL)
_FINAL_ANSWER_RE = re.compile(r"(?:final\s+answer|answer)\s*[:=]\s*(.+)", re.IGNORECASE)
_ABSTAIN_RE = re.compile(
    r"\b(?:ABSTAIN|cannot be determined|insufficient information|impossible to determine|not enough information)\b",
    re.IGNORECASE,
)


def strip_think_prefix(text: str) -> str:
    """Return visible text after the final `</think>` tag if present, else stripped original."""
    if not text:
        return ""
    matches = list(_THINK_CLOSE_RE.finditer(text))
    if matches:
        return text[matches[-1].end() :].strip()
    return text.strip()


def _extract_last_boxed(text: str) -> str | None:
    idx = text.rfind(r"\boxed{")
    if idx < 0:
        return None
    start = idx + len(r"\boxed{")
    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:pos].strip()
        pos += 1
    return None


def _has_balanced_json_span(text: str) -> tuple[bool, str | None]:
    """Find and validate the last balanced JSON object or array in `text`."""
    # Check explicitly fenced ```json blocks first
    json_fences: list[str] = []
    for m in _FENCED_BLOCK_RE.finditer(text):
        lang = m.group(1).strip().lower()
        body = m.group(2).strip()
        if lang == "json":
            json_fences.append(body)
        elif not lang and body.startswith(("{", "[")):
            json_fences.append(body)

    if json_fences:
        # Validate the final explicitly marked JSON block strictly
        last_block = json_fences[-1]
        try:
            parsed = json.loads(last_block)
            return True, json.dumps(parsed, sort_keys=True, separators=(",", ":"))
        except json.JSONDecodeError:
            return False, None

    # Scan for balanced `{...}` or `[...]` spans from right to left using JSONDecoder
    decoder = json.JSONDecoder()
    candidates: list[str] = []
    for opener in ("{", "["):
        idx = text.find(opener)
        while idx != -1:
            try:
                obj, end_idx = decoder.raw_decode(text, idx)
                # Ensure the entire balanced span is valid JSON
                if isinstance(obj, (dict, list)) and end_idx > idx:
                    candidates.append(json.dumps(obj, sort_keys=True, separators=(",", ":")))
            except json.JSONDecodeError:
                pass
            idx = text.find(opener, idx + 1)

    if candidates:
        return True, candidates[-1]
    return False, None


def _detect_tail_repetition_loop(visible: str) -> bool:
    """Detect degenerate generation repetition loops at the tail of visible output in <0.1 ms."""
    if len(visible) >= 120:
        tail = visible[-160:]
        for chunk_len in (20, 16, 12):
            if len(tail) >= chunk_len * 5:
                chunk = tail[-chunk_len:]
                if chunk.strip() and tail.count(chunk) >= 5:
                    return True

    words = visible.split()
    if len(words) >= 32:
        tail_words = words[-48:]
        ngram = 4
        if len(tail_words) >= ngram * 6:
            grams = [tuple(tail_words[i : i + ngram]) for i in range(len(tail_words) - ngram + 1)]
            counts: dict[tuple[str, ...], int] = {}
            for g in grams:
                counts[g] = counts.get(g, 0) + 1
                if counts[g] >= 5:
                    return True
            if len(grams) >= 24 and (len(counts) / len(grams)) < 0.25:
                return True
    return False


def extract_canonical_answer(text: str, task_hint: str | None = None) -> str:
    """Extract canonical answer string for consensus voting and math sanity verification."""
    visible = strip_think_prefix(text)
    if not visible:
        return ""
    hint = (task_hint or "").strip().lower()

    if "abstention" in hint or visible.strip().upper() == "ABSTAIN":
        if _ABSTAIN_RE.search(visible):
            return "ABSTAIN"

    boxed = _extract_last_boxed(visible)
    if boxed is not None:
        return re.sub(r"\s+", "", boxed).rstrip(".,;")

    if any(k in hint for k in ("json", "tool", "structured")):
        ok, canon_json = _has_balanced_json_span(visible)
        if ok and canon_json is not None:
            return canon_json

    blocks = [m.group(2).strip() for m in _FENCED_BLOCK_RE.finditer(visible) if m.group(2).strip()]
    if any(k in hint for k in ("code", "coding", "python", "debug")) and blocks:
        return blocks[-1]

    if "math" in hint:
        fa = list(_FINAL_ANSWER_RE.finditer(visible))
        if fa:
            return re.sub(r"\s+", "", fa[-1].group(1).splitlines()[0]).rstrip(".,;")
        nums = re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?", visible)
        if nums:
            return nums[-1]

    fa = list(_FINAL_ANSWER_RE.finditer(visible))
    if fa:
        return re.sub(r"\s+", " ", fa[-1].group(1).splitlines()[0]).strip().rstrip(".")

    lines = [ln.strip() for ln in visible.splitlines() if ln.strip()]
    return re.sub(r"\s+", " ", lines[-1]).strip() if lines else ""


@dataclass(frozen=True)
class IntrinsicVerificationResult:
    """Structured output from `IntrinsicVerifier`."""

    passed: bool
    reasons: tuple[str, ...]
    visible_text: str
    elapsed_ms: float
    checks_run: tuple[str, ...] = ()


class IntrinsicVerifier:
    """Zero-leakage `<1 ms` syntactic/format verifier using only model output & task hint."""

    def __init__(
        self,
        *,
        check_think_tags: bool = True,
        check_repetition: bool = True,
        check_python_ast: bool = True,
        check_json: bool = True,
    ) -> None:
        self.check_think_tags = bool(check_think_tags)
        self.check_repetition = bool(check_repetition)
        self.check_python_ast = bool(check_python_ast)
        self.check_json = bool(check_json)

    def verify(
        self,
        text: str,
        task_hint: str | None = None,
        *,
        prompt: str | None = None,
    ) -> IntrinsicVerificationResult:
        t0 = time.perf_counter()
        reasons: list[str] = []
        checks_run: list[str] = ["non_empty"]

        if not text or not text.strip():
            elapsed = (time.perf_counter() - t0) * 1000.0
            return IntrinsicVerificationResult(
                passed=False,
                reasons=("empty_output",),
                visible_text="",
                elapsed_ms=round(elapsed, 4),
                checks_run=tuple(checks_run),
            )

        has_open_think = bool(_THINK_OPEN_RE.search(text))
        has_close_think = bool(_THINK_CLOSE_RE.search(text))
        if self.check_think_tags:
            checks_run.append("think_tags")
            if has_open_think and not has_close_think:
                reasons.append("unclosed_think_trace")

        visible = strip_think_prefix(text)
        if not visible:
            reasons.append("empty_visible_answer")
            elapsed = (time.perf_counter() - t0) * 1000.0
            return IntrinsicVerificationResult(
                passed=False,
                reasons=tuple(reasons),
                visible_text="",
                elapsed_ms=round(elapsed, 4),
                checks_run=tuple(checks_run),
            )

        if self.check_repetition:
            checks_run.append("tail_repetition")
            if _detect_tail_repetition_loop(visible):
                reasons.append("degenerate_repetition")

        hint = (task_hint or "").strip().lower()
        prompt_lower = (prompt or "").lower()
        fenced_blocks = [
            (m.group(1).strip().lower(), m.group(2).strip())
            for m in _FENCED_BLOCK_RE.finditer(visible)
            if m.group(2).strip()
        ]

        # Python AST validation on code blocks
        wants_python = any(k in hint for k in ("python", "coding", "code", "debug"))
        python_blocks = [body for lang, body in fenced_blocks if lang in ("python", "py", "python3")]
        unlabeled_blocks = [body for lang, body in fenced_blocks if not lang]

        if self.check_python_ast and (wants_python or python_blocks):
            checks_run.append("python_ast")
            blocks_to_parse = python_blocks if python_blocks else (unlabeled_blocks[-1:] if wants_python else [])
            if blocks_to_parse:
                for blk in blocks_to_parse:
                    try:
                        ast.parse(blk)
                    except SyntaxError as exc:
                        reasons.append(f"python_syntax_error:{exc.msg}")
                        break
            elif wants_python and (
                "python" in hint
                or "python" in prompt_lower
                or "def " in prompt_lower
                or "def " in visible
                or "class " in visible
            ):
                try:
                    ast.parse(visible)
                except SyntaxError:
                    reasons.append("missing_or_invalid_python_block")

        # Balanced JSON validation when requested or fenced as json
        has_json_fence = any(lang == "json" for lang, _ in fenced_blocks)
        wants_json = (
            any(k in hint for k in ("json", "tool", "structured"))
            or has_json_fence
            or (
                "json" in prompt_lower
                and any(tok in prompt_lower for tok in ("object", "array", "valid json", "json format", "schema"))
            )
        )
        if self.check_json and wants_json:
            checks_run.append("balanced_json")
            ok_json, _ = _has_balanced_json_span(visible)
            if not ok_json:
                reasons.append("invalid_json_output")

        # Math answer presence check
        if "math" in hint:
            checks_run.append("math_answer")
            if not extract_canonical_answer(visible, task_hint=hint):
                reasons.append("missing_math_answer")

        elapsed = (time.perf_counter() - t0) * 1000.0
        return IntrinsicVerificationResult(
            passed=(len(reasons) == 0),
            reasons=tuple(reasons),
            visible_text=visible,
            elapsed_ms=round(elapsed, 4),
            checks_run=tuple(checks_run),
        )

    def check(
        self,
        text: str,
        task_hint: str | None = None,
        *,
        prompt: str | None = None,
    ) -> tuple[bool, list[str]]:
        res = self.verify(text, task_hint=task_hint, prompt=prompt)
        return res.passed, list(res.reasons)

    def __call__(
        self,
        text: str,
        task_hint: str | None = None,
        *,
        prompt: str | None = None,
    ) -> IntrinsicVerificationResult:
        return self.verify(text, task_hint=task_hint, prompt=prompt)


_DEFAULT_INTRINSIC_VERIFIER = IntrinsicVerifier()


def verify_response_intrinsic(
    text: str,
    task_hint: str | None = None,
    *,
    prompt: str | None = None,
) -> tuple[bool, list[str]]:
    """Verify syntactic & formatting integrity of a response in `<1 ms` with zero ground-truth leakage."""
    return _DEFAULT_INTRINSIC_VERIFIER.check(text, task_hint=task_hint, prompt=prompt)


# ---------------------------------------------------------------------------
# DeepConf O(n) Rolling-Window Confidence & Stabilized Voting Weights
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DeepConfStats:
    """Per-trace DeepConf statistics computed in O(n) via prefix sums."""

    mean_logprob: float
    lowest_group_confidence: float
    tail_confidence: float
    mean_entropy: float
    confidence_weight: float
    n_tokens: int
    window_size: int = 32


def compute_deepconf(
    token_logprobs: Sequence[float],
    token_entropies: Sequence[float] | None = None,
    window_size: int = 32,
    *,
    tail_size: int = 32,
    beta: float = 1.0,
) -> DeepConfStats:
    """Compute O(n) prefix-sum lowest-group-confidence, tail confidence, mean logprob & entropy."""
    n = len(token_logprobs)
    w_req = max(1, int(window_size))
    if n == 0:
        return DeepConfStats(
            mean_logprob=-10.0,
            lowest_group_confidence=-10.0,
            tail_confidence=-10.0,
            mean_entropy=10.0,
            confidence_weight=0.0,
            n_tokens=0,
            window_size=w_req,
        )

    lps = [float(x) for x in token_logprobs]
    prefix = [0.0] * (n + 1)
    acc = 0.0
    for i, v in enumerate(lps):
        acc += v
        prefix[i + 1] = acc

    mean_lp = acc / n
    w = max(1, min(w_req, n))
    lowest_group = min((prefix[i + w] - prefix[i]) / w for i in range(n - w + 1))

    t_w = max(1, min(max(1, int(tail_size)), n))
    tail_conf = (prefix[n] - prefix[n - t_w]) / t_w

    if token_entropies is not None and len(token_entropies) > 0:
        mean_ent = sum(float(e) for e in token_entropies) / len(token_entropies)
    else:
        mean_ent = max(0.0, -mean_lp)

    scaled = max(-20.0, min(0.0, float(beta) * lowest_group))
    weight = math.exp(scaled)

    return DeepConfStats(
        mean_logprob=round(mean_lp, 6),
        lowest_group_confidence=round(lowest_group, 6),
        tail_confidence=round(tail_conf, 6),
        mean_entropy=round(mean_ent, 6),
        confidence_weight=round(weight, 8),
        n_tokens=n,
        window_size=w,
    )


def compute_stabilized_voting_weights(
    candidates: Sequence[DeepConfStats | float],
    *,
    beta: float = 1.0,
) -> list[float]:
    """Compute overflow/underflow-safe normalized DeepConf voting weights summing to 1.0."""
    if not candidates:
        return []
    lgcs = [
        c.lowest_group_confidence if isinstance(c, DeepConfStats) else float(c)
        for c in candidates
    ]
    max_lgc = max(lgcs)
    raw = [math.exp(max(-20.0, float(beta) * (v - max_lgc))) for v in lgcs]
    total = sum(raw)
    if total <= 0.0:
        return [1.0 / len(raw)] * len(raw)
    return [round(w / total, 8) for w in raw]


# ---------------------------------------------------------------------------
# Optional <1 MB Pure-NumPy Prefill Difficulty Probe (Zero SciPy Dependency)
# ---------------------------------------------------------------------------

_MATH_TOKEN_RE = re.compile(
    r"(?:\\frac|\\sum|\\int|∑|∫|=|\^|\d+/\d+|prove|compute|solve|equation)", re.IGNORECASE
)
_CODE_TOKEN_RE = re.compile(
    r"(?:```|def\s+\w+|class\s+\w+|python|bug|traceback|stack\s*trace|function|algorithm)",
    re.IGNORECASE,
)
_CONSTRAINT_TOKEN_RE = re.compile(
    r"\b(?:exactly|must|strictly|json|without|exclude|format|at least|at most|words)\b",
    re.IGNORECASE,
)


def extract_prompt_surface_features(
    prompt_text: str,
    router_entropy: float | None = None,
) -> np.ndarray:
    """Extract 8 compact prompt-surface + router features in `<0.05 ms`."""
    text = str(prompt_text or "")
    n_chars = len(text)
    words = text.split()
    n_words = len(words)
    digits = sum(1 for ch in text if ch.isdigit())
    n_lines = text.count("\n") + 1

    math_hits = len(_MATH_TOKEN_RE.findall(text))
    code_hits = len(_CODE_TOKEN_RE.findall(text))
    constraint_hits = len(_CONSTRAINT_TOKEN_RE.findall(text))

    return np.asarray(
        [
            math.log1p(n_chars),
            math.log1p(n_words),
            digits / max(1.0, float(n_chars)),
            math.log1p(n_lines),
            math.log1p(math_hits),
            math.log1p(code_hits),
            math.log1p(constraint_hits),
            float(router_entropy) if router_entropy is not None else 0.0,
        ],
        dtype=np.float32,
    )


def _np_sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


class PrefillDifficultyProbe:
    """Compact `<1 MB` L2-regularized logistic probe predicting `P(solve_in_fast_pass | prompt)`.

    Pure-NumPy damped Newton-IRLS trainer (zero SciPy dependency) for production `sg-infer`.
    """

    MAX_SIZE_BYTES = 1024 * 1024

    def __init__(
        self,
        *,
        l2_reg: float = 1e-1,
        hidden_proj_dim: int = 32,
        seed: int = 42,
    ) -> None:
        self.l2_reg = float(l2_reg)
        self.hidden_proj_dim = max(0, int(hidden_proj_dim))
        self.seed = int(seed)

        self.hidden_dim: int = 0
        self.proj: np.ndarray | None = None
        self.feat_mean: np.ndarray | None = None
        self.feat_std: np.ndarray | None = None
        self.weights: np.ndarray | None = None
        self.bias: float = 0.0
        self.is_fitted: bool = False

    def _build_features(
        self,
        prompts: Sequence[str],
        prefill_hiddens: np.ndarray | None = None,
        router_entropies: Sequence[float | None] | None = None,
        *,
        fit_proj: bool = False,
    ) -> np.ndarray:
        n = len(prompts)
        r_ents = router_entropies if router_entropies is not None else [None] * n
        surf = np.stack(
            [extract_prompt_surface_features(p, r) for p, r in zip(prompts, r_ents, strict=True)],
            axis=0,
        ).astype(np.float64)

        if prefill_hiddens is None:
            return surf

        hs = np.asarray(prefill_hiddens, dtype=np.float64)
        if hs.ndim == 1:
            hs = hs[None, :]
        if hs.shape[0] != n:
            raise ValueError(f"prefill_hiddens batch ({hs.shape[0]}) != len(prompts) ({n})")

        h_dim = int(hs.shape[1])
        if fit_proj:
            self.hidden_dim = h_dim
            eff_proj = min(self.hidden_proj_dim, h_dim) if self.hidden_proj_dim > 0 else h_dim
            if eff_proj < h_dim:
                rng = np.random.default_rng(self.seed)
                scale = 1.0 / math.sqrt(float(h_dim))
                self.proj = (rng.standard_normal((h_dim, eff_proj)) * scale).astype(np.float32)
            else:
                self.proj = None

        h_feat = (hs @ self.proj.astype(np.float64)) if self.proj is not None else hs
        return np.concatenate([surf, h_feat], axis=1)

    def fit(
        self,
        prompts: Sequence[str],
        y_solved_fast: Sequence[float | bool] | np.ndarray,
        *,
        prefill_hiddens: np.ndarray | None = None,
        router_entropies: Sequence[float | None] | None = None,
        max_iter: int = 40,
        tol: float = 1e-6,
    ) -> dict[str, Any]:
        """Fit L2-regularized logistic regression via damped Newton-IRLS in pure NumPy."""
        x_raw = self._build_features(prompts, prefill_hiddens, router_entropies, fit_proj=True)
        y = np.asarray(y_solved_fast, dtype=np.float64).reshape(-1)
        if len(x_raw) != len(y):
            raise ValueError("prompts and y_solved_fast must have matching lengths")
        if len(x_raw) < 4:
            raise ValueError("Need at least 4 training samples to fit PrefillDifficultyProbe")

        mean = np.mean(x_raw, axis=0)
        std = np.std(x_raw, axis=0)
        std = np.where(std < 1e-6, 1.0, std)
        x = (x_raw - mean) / std
        n, d = x.shape

        # Augment design matrix with bias column
        x_aug = np.concatenate([x, np.ones((n, 1), dtype=np.float64)], axis=1)
        theta = np.zeros(d + 1, dtype=np.float64)
        reg_diag = np.full(d + 1, self.l2_reg, dtype=np.float64)
        reg_diag[-1] = 1e-6  # minimal damping on intercept

        def _loss(th: np.ndarray) -> float:
            p = _np_sigmoid(x_aug @ th)
            eps = 1e-9
            bce = -np.mean(y * np.log(p + eps) + (1.0 - y) * np.log(1.0 - p + eps))
            reg = 0.5 * self.l2_reg * float(np.sum(th[:-1] * th[:-1]))
            return float(bce + reg)

        cur_loss = _loss(theta)
        for _ in range(max_iter):
            p = _np_sigmoid(x_aug @ theta)
            grad = (x_aug.T @ (p - y)) / float(n)
            grad[:-1] += self.l2_reg * theta[:-1]
            if float(np.linalg.norm(grad)) < tol:
                break
            w_diag = np.maximum(p * (1.0 - p), 1e-6)
            hess = (x_aug.T * w_diag) @ x_aug / float(n) + np.diag(reg_diag)
            try:
                step = np.linalg.solve(hess, grad)
            except np.linalg.LinAlgError:
                step = grad
            # Backtracking line search
            alpha = 1.0
            while alpha > 1e-4:
                cand = theta - alpha * step
                cand_loss = _loss(cand)
                if cand_loss <= cur_loss + 1e-12:
                    theta = cand
                    cur_loss = cand_loss
                    break
                alpha *= 0.5
            else:
                break

        self.feat_mean = mean.astype(np.float32)
        self.feat_std = std.astype(np.float32)
        self.weights = theta[:-1].astype(np.float32)
        self.bias = float(theta[-1])
        self.is_fitted = True

        if self.size_bytes() >= self.MAX_SIZE_BYTES:
            raise ValueError(
                f"PrefillDifficultyProbe exceeded 1 MB limit: {self.size_bytes()} bytes"
            )

        preds = _np_sigmoid(x @ theta[:-1] + theta[-1])
        acc = float(np.mean((preds >= 0.5) == (y >= 0.5)))
        return {
            "n_samples": int(n),
            "feature_dim": int(d),
            "train_acc": round(acc, 4),
            "final_loss": round(cur_loss, 6),
            "size_bytes": self.size_bytes(),
        }

    def predict_p_easy(
        self,
        prompt_text: str = "",
        *,
        prefill_hidden: np.ndarray | None = None,
        router_entropy: float | None = None,
    ) -> float:
        """Predict `P(solve_in_fast_pass | prompt)` in `<0.5 ms`."""
        if not self.is_fitted or self.weights is None or self.feat_mean is None or self.feat_std is None:
            raise RuntimeError("PrefillDifficultyProbe must be fitted or loaded before prediction")
        x_raw = self._build_features(
            [prompt_text],
            prefill_hidden if self.hidden_dim > 0 else None,
            [router_entropy],
            fit_proj=False,
        )
        x = (x_raw[0] - self.feat_mean.astype(np.float64)) / self.feat_std.astype(np.float64)
        logit = float(np.dot(x, self.weights.astype(np.float64)) + self.bias)
        return float(_np_sigmoid(np.asarray([logit]))[0])

    def predict_is_hard(
        self,
        prompt_text: str = "",
        *,
        threshold: float = 0.35,
        prefill_hidden: np.ndarray | None = None,
        router_entropy: float | None = None,
    ) -> tuple[bool, float]:
        p_easy = self.predict_p_easy(
            prompt_text, prefill_hidden=prefill_hidden, router_entropy=router_entropy
        )
        return (p_easy < float(threshold)), p_easy

    def size_bytes(self) -> int:
        total = 8  # bias scalar
        for arr in (self.proj, self.feat_mean, self.feat_std, self.weights):
            if arr is not None:
                total += int(arr.nbytes)
        return total

    def save(self, path: str | Path) -> Path:
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted PrefillDifficultyProbe")
        p = Path(path)
        if p.suffix != ".npz":
            p = p.with_suffix(".npz")
        p.parent.mkdir(parents=True, exist_ok=True)
        meta = json.dumps(
            {
                "l2_reg": self.l2_reg,
                "hidden_proj_dim": self.hidden_proj_dim,
                "seed": self.seed,
                "hidden_dim": self.hidden_dim,
                "bias": self.bias,
            }
        )
        arrays: dict[str, Any] = {
            "meta_json": np.asarray(meta),
            "feat_mean": self.feat_mean,
            "feat_std": self.feat_std,
            "weights": self.weights,
        }
        if self.proj is not None:
            arrays["proj"] = self.proj
        np.savez(p, **arrays)
        return p

    @classmethod
    def load(cls, path: str | Path) -> PrefillDifficultyProbe:
        with np.load(Path(path), allow_pickle=False) as data:
            meta = json.loads(str(data["meta_json"].item()))
            probe = cls(
                l2_reg=float(meta["l2_reg"]),
                hidden_proj_dim=int(meta["hidden_proj_dim"]),
                seed=int(meta["seed"]),
            )
            probe.hidden_dim = int(meta["hidden_dim"])
            probe.bias = float(meta["bias"])
            probe.feat_mean = np.asarray(data["feat_mean"], dtype=np.float32)
            probe.feat_std = np.asarray(data["feat_std"], dtype=np.float32)
            probe.weights = np.asarray(data["weights"], dtype=np.float32)
            probe.proj = np.asarray(data["proj"], dtype=np.float32) if "proj" in data else None
            probe.is_fitted = True
        return probe


# ---------------------------------------------------------------------------
# Duck-Typed Model Runner Protocol & Data Structures
# ---------------------------------------------------------------------------


@dataclass
class CascadeGeneration:
    """Single-model rollout with optional token logprobs, entropies, and timing."""

    text: str
    token_logprobs: list[float] = field(default_factory=list)
    token_entropies: list[float] = field(default_factory=list)
    prompt_tokens: int = 0
    generated_tokens: int = 0
    wall_time_s: float = 0.0
    decode_tok_s: float = 0.0
    prefill_hidden: np.ndarray | None = None
    router_entropy: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def effective_generated_tokens(self) -> int:
        if self.generated_tokens > 0:
            return self.generated_tokens
        if self.token_logprobs:
            return len(self.token_logprobs)
        return max(0, len(self.text.split()))


@runtime_checkable
class CascadeModelRunner(Protocol):
    """Duck-typed model runner protocol matching `sg_infer` harness conventions."""

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 42,
    ) -> CascadeGeneration: ...


def _invoke_runner(
    runner: CascadeModelRunner | Callable[..., CascadeGeneration],
    prompt: str,
    *,
    max_new_tokens: int = 512,
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: int = 42,
) -> CascadeGeneration:
    if hasattr(runner, "generate"):
        return runner.generate(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
        )
    if callable(runner):
        return runner(prompt)
    raise TypeError(f"Runner {type(runner).__name__} must implement `.generate(...)` or be callable")


# ---------------------------------------------------------------------------
# Flagship-Only Selective Pairwise Verification (Capacity Threshold Law >= 20B)
# ---------------------------------------------------------------------------

_VERDICT_RE = re.compile(r"VERDICT\s*:\s*(A|B|REVISE)\b", re.IGNORECASE)


def build_pairwise_critique_prompt(prompt: str, cand_a: str, cand_b: str) -> str:
    """Build concise Candidate A vs Candidate B self-verification prompt."""
    return (
        "You are verifying two candidate solutions to the user prompt below. "
        "Check each candidate carefully for logical, mathematical, syntactic, or instruction-following errors.\n\n"
        f"USER PROMPT:\n{prompt}\n\n"
        f"CANDIDATE A:\n{cand_a}\n\n"
        f"CANDIDATE B:\n{cand_b}\n\n"
        "Compare Candidate A and Candidate B concisely, then end with a line containing exactly one of:\n"
        "VERDICT: A\n"
        "VERDICT: B\n"
        "VERDICT: REVISE"
    )


def build_pairwise_revision_prompt(
    prompt: str,
    cand_a: str,
    cand_b: str,
    critique: str | None = None,
) -> str:
    """Build targeted synthesis revision prompt grounded in disagreeing drafts and critique."""
    parts = [
        "Solve the user prompt below accurately. Two candidate drafts disagreed; "
        "synthesize the corrected final response by resolving any errors between them.\n",
        f"USER PROMPT:\n{prompt}\n",
        f"CANDIDATE A:\n{cand_a}\n",
        f"CANDIDATE B:\n{cand_b}\n",
    ]
    if critique:
        parts.append(f"VERIFICATION CRITIQUE:\n{critique}\n")
    parts.append("Provide only the corrected, complete final response.")
    return "\n".join(parts)


@dataclass
class PairwiseVerifyResult:
    """Outcome and telemetry of a selective pairwise verification pass."""

    text: str
    verdict: str  # SHORT_CIRCUIT_A | CAPACITY_GATED_SKIP | A | B | REVISE | FALLBACK
    short_circuited: bool
    capacity_gated: bool
    revised: bool
    pairwise_win: bool
    chosen_source: str  # c0 | c1 | revision
    model_name: str
    model_params_b: float
    total_generated_tokens: int
    total_prompt_tokens: int
    critique: str | None = None
    deepconf: DeepConfStats | None = None
    intrinsic_passed_c0: bool = True
    intrinsic_reasons_c0: tuple[str, ...] = ()
    wall_time_s: float = 0.0


class SelectivePairwiseVerifier:
    """Flagship-only selective pairwise verifier enforcing the Verifier Capacity Threshold Law.

    Empirical Apple M5 Pro finding:
    - On flagship `Gemma-4-26B` (`25.23B`), selective pairwise critique + revision gained
      `+6.67 pp` (`86.7% -> 93.3%`) at `-49%` tokens vs `BoN-4`.
    - On weak `Qwen3-4B` (`4.02B`), pairwise self-critique gained `0.0 pp` at `3.6x` energy.

    Therefore pairwise self-critique is permitted ONLY when `model_params_b >= min_strong_params_b`
    (default `20.0B`). Below the threshold, the verifier either short-circuits safely (returning
    `c0` with `capacity_gated=True` and zero critique calls) or raises `VerifierCapacityError`
    when `strict_capacity_gate=True`.
    """

    def __init__(
        self,
        runner: CascadeModelRunner | Callable[..., CascadeGeneration],
        *,
        model_name: str = "gemma4-26b",
        model_params_b: float | None = None,
        min_strong_params_b: float = VERIFIER_CAPACITY_THRESHOLD_B,
        strict_capacity_gate: bool = False,
        confidence_threshold: float = -0.35,
        entropy_threshold: float = 0.85,
        window_size: int = 32,
        temperature: float = 0.7,
        top_p: float = 0.95,
        max_new_tokens: int = 512,
        verify_max_tokens: int = 192,
        revise_max_tokens: int = 384,
        allow_revision: bool = True,
        seed: int = 42,
        intrinsic_verifier: IntrinsicVerifier | None = None,
    ) -> None:
        self.runner = runner
        self.model_name = str(model_name)
        if model_params_b is not None:
            self.model_params_b = float(model_params_b)
        elif self.model_name in KNOWN_CORESIDENT_MODELS:
            self.model_params_b = KNOWN_CORESIDENT_MODELS[self.model_name].total_params_b
        else:
            self.model_params_b = 0.0
        self.min_strong_params_b = float(min_strong_params_b)
        self.strict_capacity_gate = bool(strict_capacity_gate)
        self.confidence_threshold = float(confidence_threshold)
        self.entropy_threshold = float(entropy_threshold)
        self.window_size = int(window_size)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.max_new_tokens = int(max_new_tokens)
        self.verify_max_tokens = int(verify_max_tokens)
        self.revise_max_tokens = int(revise_max_tokens)
        self.allow_revision = bool(allow_revision)
        self.seed = int(seed)
        self.intrinsic_verifier = intrinsic_verifier or _DEFAULT_INTRINSIC_VERIFIER

    @property
    def meets_capacity_threshold(self) -> bool:
        return self.model_params_b >= self.min_strong_params_b

    def assert_capacity(self) -> None:
        if not self.meets_capacity_threshold:
            raise VerifierCapacityError(
                f"Verifier Capacity Threshold Law blocked pairwise self-critique on "
                f"{self.model_name!r} ({self.model_params_b:.2f}B < {self.min_strong_params_b:.1f}B)."
            )

    def _stats_for(self, gen: CascadeGeneration) -> DeepConfStats:
        if gen.token_logprobs:
            return compute_deepconf(
                gen.token_logprobs,
                gen.token_entropies if gen.token_entropies else None,
                window_size=self.window_size,
            )
        return DeepConfStats(
            mean_logprob=0.0,
            lowest_group_confidence=0.0,
            tail_confidence=0.0,
            mean_entropy=0.0,
            confidence_weight=1.0,
            n_tokens=gen.effective_generated_tokens,
            window_size=self.window_size,
        )

    def verify_or_refine(
        self,
        prompt: str,
        *,
        task_hint: str | None = None,
        initial_candidate: CascadeGeneration | None = None,
        max_new_tokens: int | None = None,
    ) -> PairwiseVerifyResult:
        """Run selective pairwise verification on flagship models (`>= 20B`), gating weak models."""
        t0 = time.perf_counter()
        cap = int(max_new_tokens) if max_new_tokens is not None else self.max_new_tokens

        # 0. Enforce Verifier Capacity Threshold Law BEFORE spending extra generation compute
        if not self.meets_capacity_threshold:
            if self.strict_capacity_gate:
                self.assert_capacity()
            logger.warning(
                "Skipping pairwise self-critique on %s (%.2fB < %.1fB capacity threshold).",
                self.model_name,
                self.model_params_b,
                self.min_strong_params_b,
            )
            c0 = (
                initial_candidate
                if initial_candidate is not None
                else _invoke_runner(
                    self.runner,
                    prompt,
                    max_new_tokens=cap,
                    temperature=0.0,
                    top_p=1.0,
                    seed=self.seed,
                )
            )
            stats0 = self._stats_for(c0)
            iv0 = self.intrinsic_verifier.verify(c0.text, task_hint=task_hint, prompt=prompt)
            return PairwiseVerifyResult(
                text=c0.text,
                verdict="CAPACITY_GATED_SKIP",
                short_circuited=True,
                capacity_gated=True,
                revised=False,
                pairwise_win=False,
                chosen_source="c0",
                model_name=self.model_name,
                model_params_b=self.model_params_b,
                total_generated_tokens=c0.effective_generated_tokens,
                total_prompt_tokens=c0.prompt_tokens,
                deepconf=stats0,
                intrinsic_passed_c0=iv0.passed,
                intrinsic_reasons_c0=iv0.reasons,
                wall_time_s=round(time.perf_counter() - t0, 5),
            )

        # 1. Fast greedy candidate c0 (reusing pre-generated candidate when provided)
        c0 = (
            initial_candidate
            if initial_candidate is not None
            else _invoke_runner(
                self.runner,
                prompt,
                max_new_tokens=cap,
                temperature=0.0,
                top_p=1.0,
                seed=self.seed,
            )
        )
        stats0 = self._stats_for(c0)
        iv0 = self.intrinsic_verifier.verify(c0.text, task_hint=task_hint, prompt=prompt)

        total_gen = c0.effective_generated_tokens
        total_prompt = c0.prompt_tokens

        # 2. Zero-cost intrinsic + DeepConf confidence short-circuit
        if (
            iv0.passed
            and stats0.lowest_group_confidence >= self.confidence_threshold
            and stats0.mean_entropy <= self.entropy_threshold
        ):
            return PairwiseVerifyResult(
                text=c0.text,
                verdict="SHORT_CIRCUIT_A",
                short_circuited=True,
                capacity_gated=False,
                revised=False,
                pairwise_win=False,
                chosen_source="c0",
                model_name=self.model_name,
                model_params_b=self.model_params_b,
                total_generated_tokens=total_gen,
                total_prompt_tokens=total_prompt,
                deepconf=stats0,
                intrinsic_passed_c0=True,
                intrinsic_reasons_c0=(),
                wall_time_s=round(time.perf_counter() - t0, 5),
            )

        # 3. Uncertain or failed intrinsic check -> generate diverse candidate c1
        c1 = _invoke_runner(
            self.runner,
            prompt,
            max_new_tokens=cap,
            temperature=self.temperature,
            top_p=self.top_p,
            seed=self.seed + 101,
        )
        stats1 = self._stats_for(c1)
        iv1 = self.intrinsic_verifier.verify(c1.text, task_hint=task_hint, prompt=prompt)
        total_gen += c1.effective_generated_tokens
        total_prompt += c1.prompt_tokens

        # 4. Single pairwise critique pass (Candidate A vs Candidate B)
        critique_prompt = build_pairwise_critique_prompt(prompt, c0.text, c1.text)
        gen_v = _invoke_runner(
            self.runner,
            critique_prompt,
            max_new_tokens=self.verify_max_tokens,
            temperature=0.0,
            top_p=1.0,
            seed=self.seed + 202,
        )
        critique = gen_v.text
        total_gen += gen_v.effective_generated_tokens
        total_prompt += gen_v.prompt_tokens

        verdict_matches = list(_VERDICT_RE.finditer(critique))
        verdict = verdict_matches[-1].group(1).upper() if verdict_matches else ""

        revised = False
        pairwise_win = False
        chosen_text = c0.text
        chosen_stats = stats0
        chosen_source = "c0"

        if verdict == "A":
            chosen_text, chosen_stats, chosen_source = c0.text, stats0, "c0"
        elif verdict == "B":
            chosen_text, chosen_stats, chosen_source = c1.text, stats1, "c1"
            pairwise_win = True
        elif (verdict == "REVISE" or (not iv0.passed and not iv1.passed)) and self.allow_revision:
            rev_prompt = build_pairwise_revision_prompt(prompt, c0.text, c1.text, critique=critique)
            gen_r = _invoke_runner(
                self.runner,
                rev_prompt,
                max_new_tokens=min(cap, self.revise_max_tokens),
                temperature=0.0,
                top_p=1.0,
                seed=self.seed + 303,
            )
            total_gen += gen_r.effective_generated_tokens
            total_prompt += gen_r.prompt_tokens
            if gen_r.text.strip():
                chosen_text = gen_r.text
                chosen_stats = self._stats_for(gen_r)
                chosen_source = "revision"
                revised = True
                iv_rev = self.intrinsic_verifier.verify(
                    gen_r.text, task_hint=task_hint, prompt=prompt
                )
                pairwise_win = bool(
                    iv_rev.passed
                    or chosen_stats.lowest_group_confidence > stats0.lowest_group_confidence
                )
            elif stats1.lowest_group_confidence > stats0.lowest_group_confidence:
                chosen_text, chosen_stats, chosen_source = c1.text, stats1, "c1"
                pairwise_win = True
        else:
            # Deterministic fallback to passing intrinsic check or higher DeepConf
            if iv1.passed and not iv0.passed:
                chosen_text, chosen_stats, chosen_source = c1.text, stats1, "c1"
                pairwise_win = True
            elif iv0.passed and not iv1.passed:
                chosen_text, chosen_stats, chosen_source = c0.text, stats0, "c0"
            elif stats1.lowest_group_confidence > stats0.lowest_group_confidence:
                chosen_text, chosen_stats, chosen_source = c1.text, stats1, "c1"
                pairwise_win = True

        return PairwiseVerifyResult(
            text=chosen_text,
            verdict=verdict or "FALLBACK",
            short_circuited=False,
            capacity_gated=False,
            revised=revised,
            pairwise_win=pairwise_win,
            chosen_source=chosen_source,
            model_name=self.model_name,
            model_params_b=self.model_params_b,
            total_generated_tokens=total_gen,
            total_prompt_tokens=total_prompt,
            critique=critique,
            deepconf=chosen_stats,
            intrinsic_passed_c0=iv0.passed,
            intrinsic_reasons_c0=iv0.reasons,
            wall_time_s=round(time.perf_counter() - t0, 5),
        )


# ---------------------------------------------------------------------------
# Token-Bucket Rate Limiter, Fit Validator, Telemetry & Co-Resident Engine
# ---------------------------------------------------------------------------


class EscalationTokenBucket:
    """Smooth token-bucket rate limiter bounding rolling escalation rate <= `rate`."""

    def __init__(self, *, rate: float, capacity: float = 2.0) -> None:
        if not (0.0 <= rate <= 1.0):
            raise ValueError(f"rate must be in [0, 1], got {rate}")
        if capacity < 1.0:
            raise ValueError(f"capacity must be >= 1.0, got {capacity}")
        self.rate = float(rate)
        self.capacity = float(capacity)
        self._tokens: float = 0.0
        self.reset()

    def reset(self) -> None:
        # Start at `1 - rate` (when rate > 0) so the very first hard turn hits `1.0` after refill
        # while N-turn total escalations remain tightly bounded by `floor((1 - rate) + N * rate)`.
        if self.rate <= 0.0:
            self._tokens = 0.0
        elif self.rate >= 1.0:
            self._tokens = self.capacity
        else:
            self._tokens = min(self.capacity, 1.0 - self.rate)

    @property
    def tokens(self) -> float:
        return self._tokens

    def refill(self) -> float:
        self._tokens = min(self.capacity, self._tokens + self.rate)
        return self._tokens

    def try_consume(self) -> bool:
        if self.rate <= 0.0:
            return False
        if self.rate >= 1.0:
            return True
        if self._tokens + 1e-12 >= 1.0:
            self._tokens = max(0.0, self._tokens - 1.0)
            return True
        return False


@dataclass(frozen=True)
class CoResidentFitReport:
    """48 GB primary & 64 GB secondary Apple Silicon memory fit validation report."""

    fast_model: str
    strong_model: str
    combined_weights_gib: float
    estimated_peak_gib: float
    fits_48gb: bool
    headroom_48gb_gib: float
    os_safe_48gb: bool
    fits_64gb: bool
    headroom_64gb_gib: float
    os_safe_64gb: bool
    uses_empirical_peak: bool = False


def validate_coresident_fit(
    fast_model: str,
    strong_model: str,
    *,
    fast_weights_gib: float | None = None,
    strong_weights_gib: float | None = None,
    kv_and_runtime_overhead_gib: float = 2.33,
) -> CoResidentFitReport:
    """Validate whether `(fast_model, strong_model)` fits co-resident inside 48 GB / 64 GB Metal WS."""
    fast_spec = KNOWN_CORESIDENT_MODELS.get(fast_model)
    strong_spec = KNOWN_CORESIDENT_MODELS.get(strong_model)

    f_gib = (
        float(fast_weights_gib)
        if fast_weights_gib is not None
        else (fast_spec.q4_weights_gib if fast_spec is not None else 2.5)
    )
    s_gib = (
        float(strong_weights_gib)
        if strong_weights_gib is not None
        else (strong_spec.q4_weights_gib if strong_spec is not None else 14.0)
    )
    combined_weights = round(f_gib + s_gib, 3)

    uses_empirical = (
        fast_weights_gib is None
        and strong_weights_gib is None
        and (fast_model, strong_model) in EMPIRICAL_CORESIDENT_PEAK_GIB
    )
    if uses_empirical:
        est_peak = EMPIRICAL_CORESIDENT_PEAK_GIB[(fast_model, strong_model)]
    else:
        est_peak = round(combined_weights + max(0.0, float(kv_and_runtime_overhead_gib)), 3)

    env48 = HARDWARE_ENVELOPES["m5_pro_48gb"]
    env64 = HARDWARE_ENVELOPES["m5_pro_64gb"]
    head48 = round(env48.usable_metal_ws_gib - est_peak, 3)
    head64 = round(env64.usable_metal_ws_gib - est_peak, 3)

    return CoResidentFitReport(
        fast_model=fast_model,
        strong_model=strong_model,
        combined_weights_gib=combined_weights,
        estimated_peak_gib=est_peak,
        fits_48gb=(est_peak <= env48.usable_metal_ws_gib),
        headroom_48gb_gib=head48,
        os_safe_48gb=(head48 >= env48.min_os_headroom_gib),
        fits_64gb=(est_peak <= env64.usable_metal_ws_gib),
        headroom_64gb_gib=head64,
        os_safe_64gb=(head64 >= env64.min_os_headroom_gib),
        uses_empirical_peak=uses_empirical,
    )


@dataclass
class CoResidentCascadeConfig:
    """Production configuration for the co-resident fast -> strong ATTC cascade."""

    fast_model: str = "qwen3-4b"
    strong_model: str = "gemma4-26b"
    fast_weights_gib: float | None = None
    strong_weights_gib: float | None = None
    strong_params_b: float | None = None
    kv_and_runtime_overhead_gib: float = 2.33
    target_profile: Literal["m5_pro_48gb", "m5_pro_64gb"] = "m5_pro_48gb"
    strict_memory_fit: bool = True

    # Selective escalation triggers
    min_lowest_group_conf: float = -0.45
    min_mean_logprob: float = -0.35
    max_mean_entropy: float = 0.85
    deepconf_window_size: int = 32
    use_intrinsic_verifier: bool = True
    probe_hard_threshold: float = 0.35

    # Token-bucket rate limiter
    target_escalation_rate: float = 0.35
    enforce_rate_cap: bool = True
    token_bucket_capacity: float = 2.0

    # Battery / thermal / unified-memory headroom governor
    low_battery_pct: float = DEFAULT_LOW_BATTERY_PCT
    min_headroom_gib: float = DEFAULT_MIN_OS_HEADROOM_GIB
    throttle_thermal_states: tuple[str, ...] = ("serious", "critical")

    # Flagship-only pairwise verification (Verifier Capacity Threshold Law >= 20B)
    enable_strong_pairwise_verify: bool = False
    min_strong_params_b: float = VERIFIER_CAPACITY_THRESHOLD_B
    strict_verifier_capacity_gate: bool = False
    pairwise_confidence_threshold: float = -0.35
    pairwise_entropy_threshold: float = 0.85
    allow_pairwise_revision: bool = True

    # Generation defaults
    fast_max_new_tokens: int = 512
    strong_max_new_tokens: int = 768
    seed: int = 42

    def __post_init__(self) -> None:
        if not (0.0 <= self.target_escalation_rate <= 1.0):
            raise ValueError(
                f"target_escalation_rate must be in [0, 1], got {self.target_escalation_rate}"
            )
        if self.token_bucket_capacity < 1.0:
            raise ValueError(
                f"token_bucket_capacity must be >= 1.0, got {self.token_bucket_capacity}"
            )
        if self.target_profile not in HARDWARE_ENVELOPES:
            raise ValueError(
                f"Unknown target_profile {self.target_profile!r}; expected one of {sorted(HARDWARE_ENVELOPES)}"
            )
        if self.deepconf_window_size < 1:
            raise ValueError("deepconf_window_size must be >= 1")
        if self.min_strong_params_b <= 0.0:
            raise ValueError("min_strong_params_b must be positive")

    def resolved_strong_params_b(self) -> float:
        if self.strong_params_b is not None:
            return float(self.strong_params_b)
        spec = KNOWN_CORESIDENT_MODELS.get(self.strong_model)
        return spec.total_params_b if spec is not None else 0.0


@dataclass
class CascadeTurnResult:
    """Detailed outcome for a single turn executed by `CoResidentCascadeEngine`."""

    text: str
    escalated: bool
    model_used: str
    reasons: tuple[str, ...]
    intrinsic_passed: bool
    intrinsic_short_circuited: bool
    rate_capped: bool
    throttled: bool
    throttle_reasons: tuple[str, ...]
    effective_batch_size: int
    fast_tokens: int
    strong_tokens: int
    wall_time_s: float
    fast_deepconf: DeepConfStats | None = None
    probe_p_easy: float | None = None
    pairwise_result: PairwiseVerifyResult | None = None


@dataclass
class CascadeMetrics:
    """Rolling production telemetry for `CoResidentCascadeEngine`."""

    total_turns: int = 0
    escalated_turns: int = 0
    intrinsic_short_circuit_turns: int = 0
    intrinsic_failure_turns: int = 0
    rate_capped_turns: int = 0
    battery_throttled_turns: int = 0
    thermal_throttled_turns: int = 0
    headroom_throttled_turns: int = 0
    pairwise_runs: int = 0
    pairwise_wins: int = 0
    pairwise_capacity_skips: int = 0
    fast_tokens: int = 0
    strong_tokens: int = 0
    total_wall_time_s: float = 0.0
    _fast_tok_s_sum: float = 0.0
    _fast_tok_s_count: int = 0

    @property
    def escalation_rate(self) -> float:
        return self.escalated_turns / self.total_turns if self.total_turns > 0 else 0.0

    @property
    def intrinsic_short_circuit_rate(self) -> float:
        return (
            self.intrinsic_short_circuit_turns / self.total_turns
            if self.total_turns > 0
            else 0.0
        )

    @property
    def total_tokens(self) -> int:
        return self.fast_tokens + self.strong_tokens

    @property
    def effective_tok_s(self) -> float:
        return self.total_tokens / self.total_wall_time_s if self.total_wall_time_s > 0 else 0.0

    @property
    def ordinary_fast_tok_s(self) -> float:
        return (
            self._fast_tok_s_sum / self._fast_tok_s_count if self._fast_tok_s_count > 0 else 0.0
        )

    def record(
        self,
        result: CascadeTurnResult,
        *,
        fast_decode_tok_s: float = 0.0,
        battery_throttled: bool = False,
        thermal_throttled: bool = False,
        headroom_throttled: bool = False,
    ) -> None:
        self.total_turns += 1
        if result.escalated:
            self.escalated_turns += 1
        if result.intrinsic_short_circuited:
            self.intrinsic_short_circuit_turns += 1
        if not result.intrinsic_passed:
            self.intrinsic_failure_turns += 1
        if result.rate_capped:
            self.rate_capped_turns += 1
        if battery_throttled:
            self.battery_throttled_turns += 1
        if thermal_throttled:
            self.thermal_throttled_turns += 1
        if headroom_throttled:
            self.headroom_throttled_turns += 1
        if result.pairwise_result is not None:
            if result.pairwise_result.capacity_gated:
                self.pairwise_capacity_skips += 1
            else:
                self.pairwise_runs += 1
                if result.pairwise_result.pairwise_win:
                    self.pairwise_wins += 1

        self.fast_tokens += result.fast_tokens
        self.strong_tokens += result.strong_tokens
        self.total_wall_time_s += result.wall_time_s
        if fast_decode_tok_s > 0.0:
            self._fast_tok_s_sum += float(fast_decode_tok_s)
            self._fast_tok_s_count += 1

    def snapshot(self) -> dict[str, Any]:
        return {
            "total_turns": self.total_turns,
            "escalated_turns": self.escalated_turns,
            "escalation_rate": round(self.escalation_rate, 4),
            "intrinsic_short_circuit_turns": self.intrinsic_short_circuit_turns,
            "intrinsic_short_circuit_rate": round(self.intrinsic_short_circuit_rate, 4),
            "intrinsic_failure_turns": self.intrinsic_failure_turns,
            "rate_capped_turns": self.rate_capped_turns,
            "battery_throttled_turns": self.battery_throttled_turns,
            "thermal_throttled_turns": self.thermal_throttled_turns,
            "headroom_throttled_turns": self.headroom_throttled_turns,
            "pairwise_runs": self.pairwise_runs,
            "pairwise_wins": self.pairwise_wins,
            "pairwise_capacity_skips": self.pairwise_capacity_skips,
            "fast_tokens": self.fast_tokens,
            "strong_tokens": self.strong_tokens,
            "total_tokens": self.total_tokens,
            "total_wall_time_s": round(self.total_wall_time_s, 4),
            "effective_tok_s": round(self.effective_tok_s, 3),
            "ordinary_fast_tok_s": round(self.ordinary_fast_tok_s, 3),
        }

    def reset(self) -> None:
        self.total_turns = 0
        self.escalated_turns = 0
        self.intrinsic_short_circuit_turns = 0
        self.intrinsic_failure_turns = 0
        self.rate_capped_turns = 0
        self.battery_throttled_turns = 0
        self.thermal_throttled_turns = 0
        self.headroom_throttled_turns = 0
        self.pairwise_runs = 0
        self.pairwise_wins = 0
        self.pairwise_capacity_skips = 0
        self.fast_tokens = 0
        self.strong_tokens = 0
        self.total_wall_time_s = 0.0
        self._fast_tok_s_sum = 0.0
        self._fast_tok_s_count = 0


class CoResidentCascadeEngine:
    """Co-resident Apple Silicon fast -> strong model cascade with power/thermal/RAM governor.

    Execution flow per turn:
    1. Run fast co-resident model (`77-136 tok/s`, e.g., `qwen3-4b` or `qwen3.5-2b`).
    2. Evaluate `<1 ms` `IntrinsicVerifier`, O(n) `compute_deepconf`, and optional `<1 MB`
       `PrefillDifficultyProbe`.
    3. Accept fast response immediately if all checks pass (zero strong-model cost).
    4. Otherwise, check the Battery/Thermal/Headroom Governor (clamping escalation off and `B=1`
       on off-AC `<20%` battery, `serious/critical` thermal, or `<8 GiB` memory headroom) and
       the `EscalationTokenBucket` rate limiter.
    5. Escalate to the co-resident strong flagship (`gemma4-26b`), optionally applying
       flagship-only `SelectivePairwiseVerifier` (`>= 20B` capacity gate).
    """

    def __init__(
        self,
        fast_runner: CascadeModelRunner | Callable[..., CascadeGeneration],
        strong_runner: CascadeModelRunner | Callable[..., CascadeGeneration],
        config: CoResidentCascadeConfig | None = None,
        *,
        power_state_fn: Callable[[], ATTCSystemPowerState] | None = None,
        intrinsic_verifier: IntrinsicVerifier | None = None,
        difficulty_probe: PrefillDifficultyProbe | None = None,
    ) -> None:
        self.fast_runner = fast_runner
        self.strong_runner = strong_runner
        self.config = config or CoResidentCascadeConfig()
        self.power_state_fn: Callable[[], ATTCSystemPowerState] = (
            power_state_fn
            or (lambda: read_apple_silicon_power_state(profile_id=self.config.target_profile))
        )
        self.intrinsic_verifier = intrinsic_verifier or _DEFAULT_INTRINSIC_VERIFIER
        self.difficulty_probe = difficulty_probe

        self.fit_report = validate_coresident_fit(
            self.config.fast_model,
            self.config.strong_model,
            fast_weights_gib=self.config.fast_weights_gib,
            strong_weights_gib=self.config.strong_weights_gib,
            kv_and_runtime_overhead_gib=self.config.kv_and_runtime_overhead_gib,
        )
        if self.config.strict_memory_fit:
            fits_target = (
                self.fit_report.fits_48gb
                if self.config.target_profile == "m5_pro_48gb"
                else self.fit_report.fits_64gb
            )
            if not fits_target:
                env = HARDWARE_ENVELOPES[self.config.target_profile]
                raise CoResidentFitError(
                    f"Co-resident pair ({self.config.fast_model}, {self.config.strong_model}) "
                    f"needs {self.fit_report.estimated_peak_gib:.2f} GiB peak Metal, exceeding "
                    f"{env.name} working-set limit ({env.usable_metal_ws_gib:.2f} GiB)."
                )

        self.rate_limiter = EscalationTokenBucket(
            rate=self.config.target_escalation_rate,
            capacity=self.config.token_bucket_capacity,
        )
        self.pairwise_verifier = SelectivePairwiseVerifier(
            self.strong_runner,
            model_name=self.config.strong_model,
            model_params_b=self.config.resolved_strong_params_b(),
            min_strong_params_b=self.config.min_strong_params_b,
            strict_capacity_gate=self.config.strict_verifier_capacity_gate,
            confidence_threshold=self.config.pairwise_confidence_threshold,
            entropy_threshold=self.config.pairwise_entropy_threshold,
            window_size=self.config.deepconf_window_size,
            max_new_tokens=self.config.strong_max_new_tokens,
            allow_revision=self.config.allow_pairwise_revision,
            seed=self.config.seed,
            intrinsic_verifier=self.intrinsic_verifier,
        )
        self.metrics = CascadeMetrics()

    def reset(self) -> None:
        self.metrics.reset()
        self.rate_limiter.reset()

    def _compute_fast_deepconf(self, fast_gen: CascadeGeneration) -> DeepConfStats | None:
        if fast_gen.token_logprobs:
            return compute_deepconf(
                fast_gen.token_logprobs,
                fast_gen.token_entropies if fast_gen.token_entropies else None,
                window_size=self.config.deepconf_window_size,
            )
        meta = fast_gen.metadata or {}
        if "lowest_group_confidence" in meta and "mean_logprob" in meta:
            lgc = float(meta["lowest_group_confidence"])
            mlp = float(meta["mean_logprob"])
            ment = float(meta.get("mean_entropy", max(0.0, -mlp)))
            return DeepConfStats(
                mean_logprob=mlp,
                lowest_group_confidence=lgc,
                tail_confidence=float(meta.get("tail_confidence", lgc)),
                mean_entropy=ment,
                confidence_weight=round(math.exp(max(-20.0, min(0.0, lgc))), 8),
                n_tokens=fast_gen.effective_generated_tokens,
                window_size=self.config.deepconf_window_size,
            )
        return None

    def run_turn(
        self,
        prompt: str,
        *,
        task_hint: str | None = None,
        power_state: ATTCSystemPowerState | None = None,
        desired_batch_size: int = 1,
    ) -> CascadeTurnResult:
        """Execute one co-resident cascade turn with full telemetry and safety governance."""
        t0 = time.perf_counter()
        cfg = self.config

        # Always refill token bucket once per turn
        self.rate_limiter.refill()

        # 1. Fast co-resident pass
        fast_gen = _invoke_runner(
            self.fast_runner,
            prompt,
            max_new_tokens=cfg.fast_max_new_tokens,
            temperature=0.0,
            top_p=1.0,
            seed=cfg.seed,
        )
        fast_toks = fast_gen.effective_generated_tokens
        fast_dc = self._compute_fast_deepconf(fast_gen)

        # 2. Evaluate escalation triggers
        reasons: list[str] = []
        intrinsic_passed = True
        if cfg.use_intrinsic_verifier:
            iv = self.intrinsic_verifier.verify(fast_gen.text, task_hint=task_hint, prompt=prompt)
            intrinsic_passed = iv.passed
            if not iv.passed:
                reasons.extend(f"verifier:{r}" for r in iv.reasons)

        if fast_dc is not None:
            if fast_dc.lowest_group_confidence < cfg.min_lowest_group_conf:
                reasons.append(f"low_deepconf:{fast_dc.lowest_group_confidence:.3f}")
            if fast_dc.mean_logprob < cfg.min_mean_logprob:
                reasons.append(f"low_mean_logprob:{fast_dc.mean_logprob:.3f}")
            if fast_dc.mean_entropy > cfg.max_mean_entropy:
                reasons.append(f"high_entropy:{fast_dc.mean_entropy:.3f}")

        probe_p_easy: float | None = None
        if self.difficulty_probe is not None and self.difficulty_probe.is_fitted:
            is_hard, p_easy = self.difficulty_probe.predict_is_hard(
                prompt,
                threshold=cfg.probe_hard_threshold,
                prefill_hidden=fast_gen.prefill_hidden,
                router_entropy=fast_gen.router_entropy,
            )
            probe_p_easy = round(p_easy, 4)
            if is_hard:
                reasons.append(f"probe_predicted_hard:{probe_p_easy:.3f}")

        ps = power_state if power_state is not None else self.power_state_fn()
        batt_throttled = ps.is_low_battery(cfg.low_battery_pct)
        therm_throttled = ps.is_thermally_throttled(cfg.throttle_thermal_states)
        headroom_throttled = ps.is_memory_constrained(cfg.min_headroom_gib)
        gov_reasons = ps.throttle_reasons(
            low_battery_pct=cfg.low_battery_pct,
            min_headroom_gib=cfg.min_headroom_gib,
            throttled_states=cfg.throttle_thermal_states,
        )
        throttled = len(gov_reasons) > 0
        eff_batch = 1 if throttled else max(1, int(desired_batch_size))

        want_escalate = len(reasons) > 0

        # 3. Fast-path short-circuit when all triggers are green
        if not want_escalate:
            wall_s = (
                fast_gen.wall_time_s if fast_gen.wall_time_s > 0.0 else (time.perf_counter() - t0)
            )
            res = CascadeTurnResult(
                text=fast_gen.text,
                escalated=False,
                model_used=cfg.fast_model,
                reasons=(),
                intrinsic_passed=intrinsic_passed,
                intrinsic_short_circuited=cfg.use_intrinsic_verifier and intrinsic_passed,
                rate_capped=False,
                throttled=throttled,
                throttle_reasons=gov_reasons,
                effective_batch_size=eff_batch,
                fast_tokens=fast_toks,
                strong_tokens=0,
                wall_time_s=round(wall_s, 5),
                fast_deepconf=fast_dc,
                probe_p_easy=probe_p_easy,
            )
            self.metrics.record(
                res,
                fast_decode_tok_s=fast_gen.decode_tok_s,
                battery_throttled=batt_throttled,
                thermal_throttled=therm_throttled,
                headroom_throttled=headroom_throttled,
            )
            return res

        # 4. Governor gate: clamp escalation OFF & B=1 under battery/thermal/headroom pressure
        if throttled:
            reasons.extend(f"governor_clamped:{r}" for r in gov_reasons)
            wall_s = (
                fast_gen.wall_time_s if fast_gen.wall_time_s > 0.0 else (time.perf_counter() - t0)
            )
            res = CascadeTurnResult(
                text=fast_gen.text,
                escalated=False,
                model_used=cfg.fast_model,
                reasons=tuple(reasons),
                intrinsic_passed=intrinsic_passed,
                intrinsic_short_circuited=False,
                rate_capped=False,
                throttled=True,
                throttle_reasons=gov_reasons,
                effective_batch_size=1,
                fast_tokens=fast_toks,
                strong_tokens=0,
                wall_time_s=round(wall_s, 5),
                fast_deepconf=fast_dc,
                probe_p_easy=probe_p_easy,
            )
            self.metrics.record(
                res,
                fast_decode_tok_s=fast_gen.decode_tok_s,
                battery_throttled=batt_throttled,
                thermal_throttled=therm_throttled,
                headroom_throttled=headroom_throttled,
            )
            return res

        # 5. Token-bucket rate limiter gate
        if cfg.enforce_rate_cap and not self.rate_limiter.try_consume():
            reasons.append("rate_cap_suppressed")
            wall_s = (
                fast_gen.wall_time_s if fast_gen.wall_time_s > 0.0 else (time.perf_counter() - t0)
            )
            res = CascadeTurnResult(
                text=fast_gen.text,
                escalated=False,
                model_used=cfg.fast_model,
                reasons=tuple(reasons),
                intrinsic_passed=intrinsic_passed,
                intrinsic_short_circuited=False,
                rate_capped=True,
                throttled=False,
                throttle_reasons=(),
                effective_batch_size=eff_batch,
                fast_tokens=fast_toks,
                strong_tokens=0,
                wall_time_s=round(wall_s, 5),
                fast_deepconf=fast_dc,
                probe_p_easy=probe_p_easy,
            )
            self.metrics.record(res, fast_decode_tok_s=fast_gen.decode_tok_s)
            return res

        # 6. Escalate to co-resident strong model (+ optional flagship-only pairwise verification)
        strong_gen = _invoke_runner(
            self.strong_runner,
            prompt,
            max_new_tokens=cfg.strong_max_new_tokens,
            temperature=0.0,
            top_p=1.0,
            seed=cfg.seed,
        )
        final_text = strong_gen.text
        strong_toks = strong_gen.effective_generated_tokens
        pairwise_res: PairwiseVerifyResult | None = None

        if cfg.enable_strong_pairwise_verify:
            pairwise_res = self.pairwise_verifier.verify_or_refine(
                prompt,
                task_hint=task_hint,
                initial_candidate=strong_gen,
                max_new_tokens=cfg.strong_max_new_tokens,
            )
            final_text = pairwise_res.text
            strong_toks = pairwise_res.total_generated_tokens

        wall_s = (
            (fast_gen.wall_time_s + strong_gen.wall_time_s)
            if (fast_gen.wall_time_s > 0.0 and strong_gen.wall_time_s > 0.0 and pairwise_res is None)
            else (time.perf_counter() - t0)
        )
        res = CascadeTurnResult(
            text=final_text,
            escalated=True,
            model_used=cfg.strong_model,
            reasons=tuple(reasons),
            intrinsic_passed=intrinsic_passed,
            intrinsic_short_circuited=False,
            rate_capped=False,
            throttled=False,
            throttle_reasons=(),
            effective_batch_size=eff_batch,
            fast_tokens=fast_toks,
            strong_tokens=strong_toks,
            wall_time_s=round(wall_s, 5),
            fast_deepconf=fast_dc,
            probe_p_easy=probe_p_easy,
            pairwise_result=pairwise_res,
        )
        self.metrics.record(res, fast_decode_tok_s=fast_gen.decode_tok_s)
        return res


__all__ = [
    "ATTCSystemPowerState",
    "CascadeGeneration",
    "CascadeMetrics",
    "CascadeModelRunner",
    "CascadeTurnResult",
    "CoResidentCascadeConfig",
    "CoResidentCascadeEngine",
    "CoResidentFitError",
    "CoResidentFitReport",
    "CoResidentModelSpec",
    "DEFAULT_LOW_BATTERY_PCT",
    "DEFAULT_MIN_OS_HEADROOM_GIB",
    "DeepConfStats",
    "EMPIRICAL_CORESIDENT_PEAK_GIB",
    "EscalationTokenBucket",
    "HARDWARE_ENVELOPES",
    "HardwareEnvelope",
    "IntrinsicVerificationResult",
    "IntrinsicVerifier",
    "KNOWN_CORESIDENT_MODELS",
    "METAL_WS_48GB_GIB",
    "METAL_WS_64GB_GIB",
    "PairwiseVerifyResult",
    "PrefillDifficultyProbe",
    "SelectivePairwiseVerifier",
    "VERIFIER_CAPACITY_THRESHOLD_B",
    "VerifierCapacityError",
    "build_pairwise_critique_prompt",
    "build_pairwise_revision_prompt",
    "compute_deepconf",
    "compute_stabilized_voting_weights",
    "extract_canonical_answer",
    "extract_prompt_surface_features",
    "read_apple_silicon_power_state",
    "strip_think_prefix",
    "validate_coresident_fit",
    "verify_response_intrinsic",
]
