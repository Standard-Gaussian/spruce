"""Control Loop 3.3: Overnight B11 SVD Null-Space + B14 MDL Sleep Consolidation Daemon.

Implements Section 4 (Control Loop 3.3) and Section 6 acceptance gates from
`ENGINE_HARNESS_SPEC.md`:
- **Phase A — Wake-Time Telemetry Harvester (`EpisodicWakeBuffer`):**
  SQLite ring buffer (`sleep/episodic_buffer.sqlite`, max 512 episodes) with mandatory local
  PII/secret scrubbing BEFORE writing to disk (API keys, bearer tokens, AWS/GCP secrets,
  SSH/PEM private keys, emails).
- **Phase B — 5-Predicate Sleep Precondition Checker (`SleepPreconditions`):**
  Verifies AC power connected, HID idle `>= 1800 s`, thermal state `Nominal`, GPU util `< 10%`
  and Metal headroom `>= 24 GiB`, and `>= 8` new verified high-surprise episodes, with live
  macOS `ioreg`/`pmset`/Metal probes and injectable probes for deterministic testing.
- **Phase C — 4-Stage Consolidation Engine (`LocalSleepConsolidator`):**
  1. `B14` Active Epistemic Frontier Selection via generalized Jensen-Shannon Divergence
     (`select_epistemic_frontier`, top `<= 32` seeds) + Rissanen two-part MDL rule scoring
     (`mdl_score = 0.15 * len_tokens + mean_nll`).
  2. `B11` Exact Float64 SVD Null-Space Basis (`compute_grouped_anchor_bases`): uncentered
     covariance `C_g = A^T A`, `float64` `eigh`, `energy_threshold = 0.92`,
     `max_rank_ratio = 0.55`, shared input groups (`__attn_in`, `__mlp_in`), orthonormal
     `U_g [d_in, r]`.
  3. Exact Projected Gradient + Weight Null-Space Projection (`project_null_space`) on
     initial `lora_A`, `grad_A`, and post-step `lora_A` + SWR surprise-prioritized replay
     (`T_swr = 1.5`), proving `max_g ||A_g @ U_g||_F / ||A_g||_F <= 1e-6` and
     `anchor_kl <= 0.005` (`>= 25x` lower than unconstrained LoRA SFT).
  4. Hard Verification Gate + Atomic 3-Slot Rollback Ring (`RollbackRingStore`): persists
     `sleep/checkpoints/sleep_<n>.safetensors`, atomically flips `sleep/active_delta.safetensors`
     symlink ONLY on gate PASS (`anchor_leak <= 1e-6`, `anchor_kl <= 0.005`, `0` smoke
     regressions), prunes beyond 3 slots, and rolls back cleanly on fault injection.
"""

from __future__ import annotations

import json
import math
import os
import platform
import random
import re
import sqlite3
import subprocess
import time
import uuid
import warnings
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from safetensors.numpy import load_file as load_safetensors_np
from safetensors.numpy import save_file as save_safetensors_np

# ---------------------------------------------------------------------------
# Phase A: Local PII / Secret Scrubber & EpisodicWakeBuffer (SQLite, max 512)
# ---------------------------------------------------------------------------

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "ssh_private_key",
        re.compile(
            r"-----BEG" r"IN (?:OPENSSH |RSA |EC |DSA |ENCRYPTED )?PRIVATE " r"KEY-----"
            r".*?"
            r"-----END (?:OPENSSH |RSA |EC |DSA |ENCRYPTED )?PRIVATE " r"KEY-----",
            flags=re.DOTALL,
        ),
        "[REDACTED_SSH_KEY]",
    ),
    (
        "gcp_private_key_json",
        re.compile(r'"private_key"\s*:\s*"[^"]{20,}"', flags=re.DOTALL),
        '"private_key": "[REDACTED_GCP_KEY]"',
    ),
    (
        "gcp_oauth_token",
        re.compile(r"\bya29\.[A-Za-z0-9_\-]{20,}\b"),
        "[REDACTED_GCP_TOKEN]",
    ),
    (
        "aws_access_key",
        re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
        "[REDACTED_AWS_KEY]",
    ),
    (
        "aws_secret_key",
        re.compile(
            r"(?i)(aws_secret_access_key\s*[:=]\s*['\"]?)[A-Za-z0-9/+=]{30,}(['\"]?)"
        ),
        r"\1[REDACTED_AWS_SECRET]\2",
    ),
    (
        "bearer_token",
        re.compile(r"(?i)\bBearer\s+[A-Za-z0-9\-._~+/]+=*"),
        "Bearer [REDACTED_BEARER]",
    ),
    (
        "api_key_prefixed",
        re.compile(
            r"\b(?:sk-ant-[A-Za-z0-9\-_]{16,}|sk-(?:proj-|live-|test-)?[A-Za-z0-9\-_]{16,}"
            r"|gh" r"p_[A-Za-z0-9]{20,}|gh" r"o_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"
            r"|xox[baprs]-[A-Za-z0-9\-]{16,}|AI" r"za[0-9A-Za-z\-_]{35})\b"
        ),
        "[REDACTED_API_KEY]",
    ),
    (
        "generic_kv_secret",
        re.compile(
            r"(?i)(\b(?:api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|password)\s*[:=]\s*['\"]?)"
            r"[A-Za-z0-9\-._~+/=!@#$%^&*]{12,}(['\"]?)"
        ),
        r"\1[REDACTED_SECRET]\2",
    ),
    (
        "email",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
)


def scrub_secrets_and_pii(text: str) -> tuple[str, list[str]]:
    """Locally scrub secrets and PII before persisting wake episodes to SQLite."""
    if not text:
        return "", []
    cleaned = text
    applied: list[str] = []
    for label, pattern, replacement in _SECRET_PATTERNS:
        new_text, count = pattern.subn(replacement, cleaned)
        if count > 0:
            cleaned = new_text
            applied.append(label)
    return cleaned, applied


@dataclass
class WakeEpisode:
    """Single deterministically verified daytime wake episode stored in SQLite."""

    episode_id: str
    prompt_redacted: str
    failed_draft: str
    verified_solution: str
    verifier_kind: str
    surprise_nll: float
    timestamp: float
    domain: str = "general"
    solved_greedy: bool = False
    consolidated: bool = False
    rejected: bool = False
    redactions_applied: list[str] = field(default_factory=list)


class EpisodicWakeBuffer:
    """SQLite ring buffer (`sleep/episodic_buffer.sqlite`, max 512 episodes) with secret scrubbing."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        max_episodes: int = 512,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_episodes = int(max_episodes)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS episodes (
                    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    episode_id TEXT UNIQUE NOT NULL,
                    prompt_redacted TEXT NOT NULL,
                    failed_draft TEXT NOT NULL,
                    verified_solution TEXT NOT NULL,
                    verifier_kind TEXT NOT NULL,
                    surprise_nll REAL NOT NULL,
                    timestamp REAL NOT NULL,
                    domain TEXT NOT NULL DEFAULT 'general',
                    solved_greedy INTEGER NOT NULL DEFAULT 0,
                    consolidated INTEGER NOT NULL DEFAULT 0,
                    rejected INTEGER NOT NULL DEFAULT 0,
                    redactions_json TEXT NOT NULL DEFAULT '[]'
                )
                """
            )

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> EpisodicWakeBuffer:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def record_episode(
        self,
        *,
        prompt: str,
        failed_draft: str,
        verified_solution: str,
        verifier_kind: str,
        surprise_nll: float,
        domain: str = "general",
        solved_greedy: bool = False,
        episode_id: str | None = None,
        timestamp: float | None = None,
    ) -> WakeEpisode:
        """Scrub PII/secrets locally and insert into the bounded 512-episode ring buffer."""
        p_clean, p_red = scrub_secrets_and_pii(prompt)
        f_clean, f_red = scrub_secrets_and_pii(failed_draft)
        v_clean, v_red = scrub_secrets_and_pii(verified_solution)
        redactions = sorted(set(p_red + f_red + v_red))

        ep = WakeEpisode(
            episode_id=episode_id or f"ep-{uuid.uuid4().hex[:12]}",
            prompt_redacted=p_clean,
            failed_draft=f_clean,
            verified_solution=v_clean,
            verifier_kind=verifier_kind,
            surprise_nll=float(surprise_nll),
            timestamp=float(timestamp if timestamp is not None else time.time()),
            domain=domain,
            solved_greedy=bool(solved_greedy),
            consolidated=False,
            rejected=False,
            redactions_applied=redactions,
        )

        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO episodes (
                    episode_id, prompt_redacted, failed_draft, verified_solution,
                    verifier_kind, surprise_nll, timestamp, domain, solved_greedy,
                    consolidated, rejected, redactions_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, ?)
                """,
                (
                    ep.episode_id,
                    ep.prompt_redacted,
                    ep.failed_draft,
                    ep.verified_solution,
                    ep.verifier_kind,
                    ep.surprise_nll,
                    ep.timestamp,
                    ep.domain,
                    int(ep.solved_greedy),
                    json.dumps(ep.redactions_applied),
                ),
            )
            # Enforce fixed ring-buffer capacity (evict oldest by seq_id)
            cur = self._conn.execute("SELECT COUNT(*) AS cnt FROM episodes")
            cnt = int(cur.fetchone()["cnt"])
            if cnt > self.max_episodes:
                excess = cnt - self.max_episodes
                self._conn.execute(
                    """
                    DELETE FROM episodes
                    WHERE seq_id IN (
                        SELECT seq_id FROM episodes ORDER BY seq_id ASC LIMIT ?
                    )
                    """,
                    (excess,),
                )
        return ep

    def _row_to_episode(self, row: sqlite3.Row) -> WakeEpisode:
        return WakeEpisode(
            episode_id=str(row["episode_id"]),
            prompt_redacted=str(row["prompt_redacted"]),
            failed_draft=str(row["failed_draft"]),
            verified_solution=str(row["verified_solution"]),
            verifier_kind=str(row["verifier_kind"]),
            surprise_nll=float(row["surprise_nll"]),
            timestamp=float(row["timestamp"]),
            domain=str(row["domain"]),
            solved_greedy=bool(row["solved_greedy"]),
            consolidated=bool(row["consolidated"]),
            rejected=bool(row["rejected"]),
            redactions_applied=list(json.loads(row["redactions_json"])),
        )

    def count(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) AS cnt FROM episodes").fetchone()
        return int(row["cnt"])

    def count_new_verified_episodes(self, *, min_surprise_nll: float = 0.0) -> int:
        row = self._conn.execute(
            """
            SELECT COUNT(*) AS cnt FROM episodes
            WHERE consolidated = 0 AND rejected = 0 AND surprise_nll >= ?
            """,
            (float(min_surprise_nll),),
        ).fetchone()
        return int(row["cnt"])

    def list_episodes(
        self,
        *,
        unconsolidated_only: bool = False,
        exclude_rejected: bool = True,
        limit: int | None = None,
    ) -> list[WakeEpisode]:
        clauses: list[str] = []
        if unconsolidated_only:
            clauses.append("consolidated = 0")
        if exclude_rejected:
            clauses.append("rejected = 0")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        lim = f"LIMIT {int(limit)}" if limit is not None else ""
        rows = self._conn.execute(f"SELECT * FROM episodes {where} ORDER BY seq_id ASC {lim}").fetchall()
        return [self._row_to_episode(r) for r in rows]

    def mark_consolidated(self, episode_ids: Sequence[str]) -> int:
        if not episode_ids:
            return 0
        with self._conn:
            cur = self._conn.executemany(
                "UPDATE episodes SET consolidated = 1 WHERE episode_id = ?",
                [(eid,) for eid in episode_ids],
            )
            return cur.rowcount

    def mark_non_consolidatable(self, episode_ids: Sequence[str]) -> int:
        if not episode_ids:
            return 0
        with self._conn:
            cur = self._conn.executemany(
                "UPDATE episodes SET rejected = 1 WHERE episode_id = ?",
                [(eid,) for eid in episode_ids],
            )
            return cur.rowcount


# ---------------------------------------------------------------------------
# Phase B: 5-Predicate Sleep Precondition Checker (macOS + Injectable Probes)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HostTelemetry:
    """Host OS power, idle, thermal, GPU, Metal headroom, and episode count snapshot."""

    on_ac_power: bool
    hid_idle_seconds: float
    thermal_state: str
    gpu_utilization_pct: float
    metal_headroom_gib: float
    new_verified_episodes: int
    source: str = "injected"


@dataclass(frozen=True)
class SleepPreconditionConfig:
    """Exact 5-predicate thresholds from `ENGINE_HARNESS_SPEC.md` Section 4 Control Loop 3.3."""

    min_hid_idle_s: float = 1800.0
    required_thermal_state: str = "Nominal"
    max_gpu_util_pct: float = 10.0
    min_metal_headroom_gib: float = 24.0
    min_new_episodes: int = 8
    continuous_hold_seconds: float = 1800.0


@dataclass(frozen=True)
class SleepPreconditionReport:
    ready: bool
    predicates: dict[str, bool]
    reasons: list[str]
    telemetry: HostTelemetry


def read_macos_host_telemetry(
    *,
    new_verified_episodes: int = 0,
    timeout_s: float = 1.5,
) -> HostTelemetry:
    """Read live macOS AC power, HID idle time, thermal state, GPU util, and Metal headroom."""
    on_ac = False
    hid_idle_s = 0.0
    thermal_state = "Nominal"
    gpu_util_pct = 0.0
    metal_headroom_gib = 0.0

    if platform.system() == "Darwin":
        # 1. AC power via `ioreg -rn AppleSmartBattery` / `pmset -g batt`
        try:
            proc = subprocess.run(
                ["pmset", "-g", "batt"],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                on_ac = "'AC Power'" in proc.stdout
        except (OSError, subprocess.SubprocessError):
            pass

        # 2. HID idle time via `ioreg -c IOHIDSystem -r -d 1` (nanoseconds -> seconds)
        try:
            proc = subprocess.run(
                ["ioreg", "-c", "IOHIDSystem", "-r", "-d", "1"],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            m_idle = re.search(r'"HIDIdleTime"\s*=\s*(\d+)', proc.stdout or "")
            if m_idle:
                hid_idle_s = round(int(m_idle.group(1)) / 1e9, 3)
        except (OSError, subprocess.SubprocessError):
            pass

        # 3. Thermal state via `pmset -g therm`
        try:
            proc = subprocess.run(
                ["pmset", "-g", "therm"],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            therm_out = (proc.stdout or "").lower()
            if "no thermal warning level has been recorded" in therm_out:
                thermal_state = "Nominal"
            elif "critical" in therm_out:
                thermal_state = "Critical"
            elif "serious" in therm_out or "heavy" in therm_out:
                thermal_state = "Serious"
            elif "cpu_speed_limit" in therm_out:
                m_lim = re.search(r"cpu_speed_limit\s*=\s*(\d+)", therm_out)
                if m_lim and int(m_lim.group(1)) < 100:
                    thermal_state = "Fair"
        except (OSError, subprocess.SubprocessError):
            pass

        # 4. GPU utilization via `ioreg -r -d 1 -c IOAccelerator`
        try:
            proc = subprocess.run(
                ["ioreg", "-r", "-d", "1", "-c", "IOAccelerator"],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            m_gpu = re.search(r'"Device Utilization %"\s*=\s*(\d+)', proc.stdout or "")
            if m_gpu:
                gpu_util_pct = float(m_gpu.group(1))
        except (OSError, subprocess.SubprocessError):
            pass

    # 5. Metal headroom via MLX `device_info` & `psutil`
    try:
        import mlx.core as mx

        info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
        max_ws = int(info.get("max_recommended_working_set_size", 0))
        active = int(mx.get_active_memory()) if hasattr(mx, "get_active_memory") else 0
        ws_free_gib = max(0.0, (max_ws - active) / (1024.0**3))
        try:
            import psutil

            sys_avail_gib = psutil.virtual_memory().available / (1024.0**3)
            metal_headroom_gib = round(min(ws_free_gib, sys_avail_gib), 3)
        except ImportError:
            metal_headroom_gib = round(ws_free_gib, 3)
    except Exception:  # noqa: BLE001
        metal_headroom_gib = 0.0

    return HostTelemetry(
        on_ac_power=on_ac,
        hid_idle_seconds=hid_idle_s,
        thermal_state=thermal_state,
        gpu_utilization_pct=gpu_util_pct,
        metal_headroom_gib=metal_headroom_gib,
        new_verified_episodes=int(new_verified_episodes),
        source="macos_live" if platform.system() == "Darwin" else "non_macos",
    )


class SleepPreconditions:
    """5-predicate overnight sleep precondition gate with sustained-hold tracking."""

    def __init__(
        self,
        config: SleepPreconditionConfig | None = None,
        *,
        telemetry_probe: Callable[[], HostTelemetry] | None = None,
    ) -> None:
        self.config = config or SleepPreconditionConfig()
        self.telemetry_probe = telemetry_probe or read_macos_host_telemetry
        self._first_ready_ts: float | None = None

    def evaluate(self, telemetry: HostTelemetry | None = None) -> SleepPreconditionReport:
        t = telemetry if telemetry is not None else self.telemetry_probe()
        cfg = self.config

        p_ac = bool(t.on_ac_power)
        p_idle = t.hid_idle_seconds >= cfg.min_hid_idle_s
        p_therm = t.thermal_state.strip().lower() == cfg.required_thermal_state.strip().lower()
        p_gpu_mem = (
            t.gpu_utilization_pct < cfg.max_gpu_util_pct
            and t.metal_headroom_gib >= cfg.min_metal_headroom_gib
        )
        p_eps = t.new_verified_episodes >= cfg.min_new_episodes

        predicates = {
            "ac_power": p_ac,
            "hid_idle": p_idle,
            "thermal_nominal": p_therm,
            "gpu_and_metal_headroom": p_gpu_mem,
            "sufficient_episodes": p_eps,
        }
        reasons: list[str] = []
        if not p_ac:
            reasons.append("AC power is not connected")
        if not p_idle:
            reasons.append(f"HID idle {t.hid_idle_seconds:.1f}s < {cfg.min_hid_idle_s:.1f}s")
        if not p_therm:
            reasons.append(f"thermal state {t.thermal_state!r} != {cfg.required_thermal_state!r}")
        if not p_gpu_mem:
            reasons.append(
                f"GPU util {t.gpu_utilization_pct:.1f}% (max <{cfg.max_gpu_util_pct:.1f}%) or "
                f"Metal headroom {t.metal_headroom_gib:.2f} GiB (min >={cfg.min_metal_headroom_gib:.1f} GiB)"
            )
        if not p_eps:
            reasons.append(f"new verified episodes {t.new_verified_episodes} < {cfg.min_new_episodes}")

        return SleepPreconditionReport(
            ready=all(predicates.values()),
            predicates=predicates,
            reasons=reasons,
            telemetry=t,
        )

    def check_sustained(
        self,
        *,
        telemetry: HostTelemetry | None = None,
        now_ts: float | None = None,
    ) -> tuple[bool, SleepPreconditionReport]:
        """Return `(sustained_ready, report)` enforcing `continuous_hold_seconds` continuity."""
        ts = float(now_ts if now_ts is not None else time.time())
        report = self.evaluate(telemetry)
        if not report.ready:
            self._first_ready_ts = None
            return False, report
        if self._first_ready_ts is None:
            self._first_ready_ts = ts
        held_s = ts - self._first_ready_ts
        return held_s >= self.config.continuous_hold_seconds, report


# ---------------------------------------------------------------------------
# Phase C.1: B14 Active Epistemic JSD Frontier Selector & Two-Part MDL Scorer
# ---------------------------------------------------------------------------


def compute_jsd(probs: np.ndarray, *, eps: float = 1e-12) -> np.ndarray:
    """Generalized Jensen-Shannon Divergence across M framing distributions on axis 0.

    I(y; theta | x) = H(mean_m p_m(.|x)) - mean_m H(p_m(.|x)) = JSD(p_1..p_M)
    """
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim < 2 or arr.shape[0] < 2:
        raise ValueError(f"Expected probs with shape (M>=2, ..., V), got {arr.shape}")
    p = np.maximum(arr, 0.0)
    p = p / np.maximum(p.sum(axis=-1, keepdims=True), eps)
    mean_p = p.mean(axis=0)
    h_mean = -np.sum(mean_p * np.log(np.maximum(mean_p, eps)), axis=-1)
    mean_h = -np.mean(np.sum(p * np.log(np.maximum(p, eps)), axis=-1), axis=0)
    return np.maximum(h_mean - mean_h, 0.0)


@dataclass(frozen=True)
class FrontierSelection:
    episode: WakeEpisode
    jsd_nats: float
    norm_jsd: float
    epistemic_score: float


def select_epistemic_frontier(
    episodes: Sequence[WakeEpisode],
    *,
    framing_probs: Mapping[str, np.ndarray] | None = None,
    hypothesis_signatures: Mapping[str, Sequence[str]] | None = None,
    max_seeds: int = 32,
    min_per_domain: int = 1,
    max_per_domain: int = 8,
    min_epistemic_score: float = 0.0,
) -> list[FrontierSelection]:
    """Select top `<= 32` high-leverage epistemic frontier episodes via B14 JSD scoring.

    Separates frontier episodes (high cognitive-framing JSD + structured competing hypotheses)
    from already-mastered (`JSD ≈ 0`) trivial items and degenerate noise.
    """
    if not episodes or max_seeds <= 0:
        return []

    scored: list[FrontierSelection] = []
    for ep in episodes:
        jsd_val = 0.0
        norm_jsd = 0.0
        clarity_factor = 1.0

        if framing_probs is not None and ep.episode_id in framing_probs:
            p_arr = np.asarray(framing_probs[ep.episode_id], dtype=np.float64)
            m_views = max(2, p_arr.shape[0])
            vocab_size = max(2, p_arr.shape[-1])
            jsd_val = float(np.mean(compute_jsd(p_arr)))
            norm_jsd = max(0.0, min(1.0, jsd_val / math.log(m_views)))
            # Aleatoric clarity gate penalizing flat uniform noise collapse
            p_norm = np.maximum(p_arr, 0.0)
            p_norm = p_norm / np.maximum(p_norm.sum(axis=-1, keepdims=True), 1e-12)
            mean_aleatoric = float(-np.mean(np.sum(p_norm * np.log(np.maximum(p_norm, 1e-12)), axis=-1)))
            aleatoric_ratio = max(0.0, min(1.0, mean_aleatoric / math.log(vocab_size)))
            clarity_factor = max(0.15, 1.0 - 0.85 * aleatoric_ratio)
        else:
            # Surprise-based smooth ZPD proxy when per-framing probabilities are not supplied
            # Peaks around moderate-to-high surprise (~2.0 nats), decays near 0 (mastered)
            s = max(0.0, float(ep.surprise_nll))
            norm_jsd = 1.0 - math.exp(-0.75 * s)
            jsd_val = norm_jsd * math.log(4.0)

        hyp_component = 0.0
        if hypothesis_signatures is not None and ep.episode_id in hypothesis_signatures:
            sigs = list(hypothesis_signatures[ep.episode_id])
            if sigs:
                counts = Counter(sigs)
                n_s = len(sigs)
                invalid = sum(
                    v for k, v in counts.items() if k.endswith(("__none__", "__invalid__", "__empty__"))
                )
                valid_frac = (n_s - invalid) / max(1, n_s)
                h_hyp = -sum((c / n_s) * math.log(c / n_s) for c in counts.values() if c > 0)
                hyp_component = (h_hyp / math.log(max(2, n_s))) * valid_frac
            epistemic = 0.45 * (norm_jsd * clarity_factor) + 0.55 * hyp_component
        else:
            # Bonus for episodes that required repair (not trivially solved greedily)
            novel_factor = 1.0 if not ep.solved_greedy else 0.35
            epistemic = norm_jsd * clarity_factor * novel_factor

        if epistemic >= min_epistemic_score:
            scored.append(
                FrontierSelection(
                    episode=ep,
                    jsd_nats=round(jsd_val, 6),
                    norm_jsd=round(norm_jsd, 6),
                    epistemic_score=round(epistemic, 6),
                )
            )

    ranked = sorted(scored, key=lambda x: (-x.epistemic_score, x.episode.episode_id))
    by_domain: dict[str, list[FrontierSelection]] = {}
    for item in ranked:
        by_domain.setdefault(item.episode.domain, []).append(item)

    selected: list[FrontierSelection] = []
    selected_ids: set[str] = set()
    domain_counts: Counter[str] = Counter()

    # 1. Domain floor (`min_per_domain`)
    for dom in sorted(by_domain):
        for item in by_domain[dom][:min_per_domain]:
            if len(selected) < max_seeds and item.episode.episode_id not in selected_ids:
                selected.append(item)
                selected_ids.add(item.episode.episode_id)
                domain_counts[dom] += 1

    # 2. Global highest epistemic score respecting `max_per_domain`
    for item in ranked:
        if len(selected) >= max_seeds:
            break
        eid = item.episode.episode_id
        dom = item.episode.domain
        if eid not in selected_ids and domain_counts[dom] < max_per_domain:
            selected.append(item)
            selected_ids.add(eid)
            domain_counts[dom] += 1

    # 3. Fallback fill if cap left unused slots
    for item in ranked:
        if len(selected) >= max_seeds:
            break
        eid = item.episode.episode_id
        if eid not in selected_ids:
            selected.append(item)
            selected_ids.add(eid)

    selected.sort(key=lambda x: (-x.epistemic_score, x.episode.episode_id))
    return selected


@dataclass(frozen=True)
class MDLRuleCandidate:
    rule_text: str
    len_tokens: int
    mean_nll: float
    mdl_score: float


def compute_mdl_score(
    len_tokens: int,
    mean_nll: float,
    *,
    alpha_len: float = 0.15,
) -> float:
    """Rissanen two-part MDL rule score: `mdl_score = 0.15 * len_tokens + mean_nll`."""
    return float(alpha_len) * int(len_tokens) + float(mean_nll)


def select_best_mdl_rule(
    candidates: Sequence[tuple[str, int, float]],
    *,
    alpha_len: float = 0.15,
) -> MDLRuleCandidate:
    """Select the concise causal rule minimizing two-part MDL (`0.15 * len_tokens + mean_nll`)."""
    if not candidates:
        raise ValueError("candidates must be non-empty")
    scored = [
        MDLRuleCandidate(
            rule_text=text,
            len_tokens=int(toks),
            mean_nll=float(nll),
            mdl_score=round(compute_mdl_score(toks, nll, alpha_len=alpha_len), 6),
        )
        for text, toks, nll in candidates
    ]
    return min(scored, key=lambda c: (c.mdl_score, c.len_tokens))


# ---------------------------------------------------------------------------
# Phase C.2: B11 Exact Float64 SVD Null-Space Basis & Projected SWR Replay
# ---------------------------------------------------------------------------


def canonical_input_group_key(module_name: str) -> str:
    """Group projections sharing identical input activations (`q/k/v -> __attn_in`, `gate/up -> __mlp_in`)."""
    for suffix, canonical in (
        (".q_proj", ".__attn_in"),
        (".k_proj", ".__attn_in"),
        (".v_proj", ".__attn_in"),
        (".gate_proj", ".__mlp_in"),
        (".up_proj", ".__mlp_in"),
    ):
        if module_name.endswith(suffix):
            return module_name[: -len(suffix)] + canonical
    return module_name


def compute_subspace_basis_from_covariance_f64(
    cov: np.ndarray,
    *,
    energy_threshold: float = 0.92,
    max_rank_ratio: float = 0.55,
    svd_tol: float = 1e-6,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Exact float64 eigendecomposition of uncentered covariance `C_g = A^T A` -> orthonormal `U_g [d_in, r]`."""
    c_f64 = np.asarray(cov, dtype=np.float64)
    if c_f64.ndim != 2 or c_f64.shape[0] != c_f64.shape[1]:
        raise ValueError(f"Expected square 2D covariance matrix, got shape {c_f64.shape}")
    d_in = int(c_f64.shape[0])
    cov_sym = 0.5 * (c_f64 + c_f64.T)
    eigvals, eigvecs = np.linalg.eigh(cov_sym)
    # Sort descending
    eigvals = np.maximum(eigvals[::-1], 0.0)
    eigvecs = eigvecs[:, ::-1]

    total_energy = float(eigvals.sum())
    if total_energy <= 0.0:
        return np.zeros((d_in, 0), dtype=np.float64), {
            "d_in": d_in,
            "effective_valid_rank": 0,
            "rank": 0,
            "null_dim": d_in,
            "energy_captured": 0.0,
        }

    thresh = (svd_tol**2) * float(eigvals[0])
    valid = int(np.sum(eigvals > thresh))
    cum_energy = np.cumsum(eigvals[:valid]) / total_energy
    reached = np.flatnonzero(cum_energy >= energy_threshold)
    r_energy = int(reached[0]) + 1 if reached.size > 0 else valid
    max_r = max(1, math.floor(d_in * max_rank_ratio)) if max_rank_ratio < 1.0 else d_in
    rank = min(valid, r_energy, max_r)
    u_basis = np.ascontiguousarray(eigvecs[:, :rank], dtype=np.float64)
    captured = float(eigvals[:rank].sum() / total_energy)
    return u_basis, {
        "d_in": d_in,
        "effective_valid_rank": valid,
        "rank": rank,
        "null_dim": d_in - rank,
        "energy_captured": round(captured, 6),
    }


def compute_grouped_anchor_bases(
    activations_by_module: Mapping[str, np.ndarray],
    *,
    energy_threshold: float = 0.92,
    max_rank_ratio: float = 0.55,
    svd_tol: float = 1e-6,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Compute grouped orthonormal float64 anchor bases `U_g [d_in, r]` via `C_g = A^T A`.

    Modules sharing input tensors (`q/k/v -> __attn_in`, `gate/up -> __mlp_in`) share one
    accumulated covariance and one orthonormal basis `U_g`, cutting disk/RAM 2-3x.

    Returns:
        `(bases_by_module, group_bases, summary_stats)`
    """
    group_covs: dict[str, np.ndarray] = {}
    group_tokens: dict[str, int] = {}
    alias_to_group: dict[str, str] = {}

    for mod_name, act in activations_by_module.items():
        gkey = canonical_input_group_key(mod_name)
        alias_to_group[mod_name] = gkey
        if gkey in group_covs:
            # Shared-input sibling already accumulated exact identical input activations
            continue
        a_f64 = np.asarray(act, dtype=np.float64)
        if a_f64.ndim != 2:
            a_f64 = a_f64.reshape(-1, a_f64.shape[-1])
        group_covs[gkey] = a_f64.T @ a_f64
        group_tokens[gkey] = int(a_f64.shape[0])

    group_bases: dict[str, np.ndarray] = {}
    group_stats: dict[str, dict[str, Any]] = {}
    for gkey, cov in group_covs.items():
        u_basis, info = compute_subspace_basis_from_covariance_f64(
            cov,
            energy_threshold=energy_threshold,
            max_rank_ratio=max_rank_ratio,
            svd_tol=svd_tol,
        )
        info["n_tokens"] = group_tokens[gkey]
        group_bases[gkey] = u_basis
        group_stats[gkey] = info

    bases_by_module = {mod_name: group_bases[gkey] for mod_name, gkey in alias_to_group.items()}
    ranks = [s["rank"] for s in group_stats.values()]
    nulls = [s["null_dim"] for s in group_stats.values()]
    energies = [s["energy_captured"] for s in group_stats.values()]
    summary = {
        "num_modules": len(bases_by_module),
        "num_unique_groups": len(group_bases),
        "mean_anchor_rank": round(sum(ranks) / max(1, len(ranks)), 2),
        "mean_null_dim": round(sum(nulls) / max(1, len(nulls)), 2),
        "mean_energy_captured": round(sum(energies) / max(1, len(energies)), 6),
        "groups": group_stats,
    }
    return bases_by_module, group_bases, summary


def project_null_space(x: Any, u_basis: Any) -> Any:
    """Apply exact orthogonal null-space projector `X <- X - (X @ U_g) @ U_g.T`.

    Supports both NumPy arrays (computed in `float64`) and MLX arrays (re-orthogonalized
    in `float32` / `float64` so `||X_proj @ U_g||_F / ||X_proj||_F <= 1e-6`).
    """
    if isinstance(x, np.ndarray):
        u_f64 = np.asarray(u_basis, dtype=np.float64)
        if u_f64.shape[1] == 0:
            return x.copy()
        orig_dtype = x.dtype
        x_f64 = x.astype(np.float64, copy=False)
        proj = x_f64 - (x_f64 @ u_f64) @ u_f64.T
        # Second classical Gram-Schmidt refinement guarantees machine-epsilon orthogonality
        proj = proj - (proj @ u_f64) @ u_f64.T
        return proj.astype(orig_dtype, copy=False)

    # MLX array path (with exact double-pass projection keeping leak << 1e-6 in float32)
    import mlx.core as mx

    u_mx = u_basis if isinstance(u_basis, mx.array) else mx.array(np.asarray(u_basis, dtype=np.float32))
    if u_mx.shape[1] == 0:
        return x
    orig_dtype = x.dtype
    x_f32 = x.astype(mx.float32)
    u_f32 = u_mx.astype(mx.float32)
    proj = x_f32 - (x_f32 @ u_f32) @ u_f32.T
    proj = proj - (proj @ u_f32) @ u_f32.T
    return proj.astype(orig_dtype)


def measure_anchor_leak(
    lora_a_by_module: Mapping[str, Any],
    bases_by_module: Mapping[str, np.ndarray],
) -> float:
    """Measure algebraic orthogonality leak `max_g ||A_g @ U_g||_F / ||A_g||_F` in float64."""
    max_leak = 0.0
    for mod_name, a_mat in lora_a_by_module.items():
        if mod_name not in bases_by_module:
            continue
        u_f64 = np.asarray(bases_by_module[mod_name], dtype=np.float64)
        if u_f64.shape[1] == 0:
            continue
        a_f64 = np.asarray(a_mat, dtype=np.float64)
        a_norm = float(np.linalg.norm(a_f64))
        if a_norm <= 1e-15:
            continue
        leak = float(np.linalg.norm(a_f64 @ u_f64)) / a_norm
        max_leak = max(max_leak, leak)
    return max_leak


def build_swr_replay_schedule(
    episodes: Sequence[WakeEpisode],
    *,
    num_draws: int,
    temperature: float = 1.5,
    anchor_replay_ratio: float = 0.20,
    seed: int = 20261221,
) -> list[WakeEpisode]:
    """Sharp-Wave Ripple (SWR) surprise-prioritized replay schedule (`T_swr = 1.5`)."""
    if not episodes:
        raise ValueError("Cannot build SWR replay schedule from empty episode sequence")
    rng = random.Random(seed)
    novel = [e for e in episodes if not e.solved_greedy]
    anchors = [e for e in episodes if e.solved_greedy]

    if not novel:
        novel = list(episodes)
    if not anchors:
        anchor_replay_ratio = 0.0

    t_eff = max(0.1, float(temperature))
    novel_weights = [math.exp(min(5.0, max(0.0, float(e.surprise_nll))) / t_eff) for e in novel]
    anchor_weights = [1.0 for _ in anchors]

    schedule: list[WakeEpisode] = []
    for _ in range(max(0, int(num_draws))):
        if anchors and rng.random() < anchor_replay_ratio:
            chosen = rng.choices(anchors, weights=anchor_weights, k=1)[0]
        else:
            chosen = rng.choices(novel, weights=novel_weights, k=1)[0]
        schedule.append(chosen)
    return schedule


# ---------------------------------------------------------------------------
# Phase C.3 & Phase D: Verification Gate, Rollback Canary Gate & 3-Slot Ring
# ---------------------------------------------------------------------------

MUTABLE_FACT_DOMAINS: frozenset[str] = frozenset(
    {
        "user_fact",
        "user_facts",
        "mutable_fact",
        "mutable_facts",
        "mutable_user_fact",
        "mutable_user_facts",
        "personal_fact",
        "personal_facts",
        "episodic_fact",
        "episodic_facts",
        "l1_fact",
        "l2_fact",
    }
)


def is_l3_procedural_episode(episode: WakeEpisode) -> bool:
    """Return True iff `episode` is eligible for L3 procedural/tool/format consolidation.

    Overnight `SLEEP_DELTA` consolidation must ONLY target L3 procedural skills,
    tool habits, and formatting — NEVER mutable user facts (which stay external).
    """
    dom = episode.domain.strip().lower()
    return dom not in MUTABLE_FACT_DOMAINS


def compute_brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    """Compute multiclass (or binary) Brier calibration score in `[0, 2]` (lower is better)."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    if p.ndim == 1:
        p = np.clip(p, 0.0, 1.0)
        return float(np.mean((p - y.astype(np.float64)) ** 2))
    if p.ndim != 2 or p.shape[0] != y.shape[0]:
        raise ValueError(f"Incompatible shapes for Brier score: probs={p.shape}, labels={y.shape}")
    n_samples, n_classes = p.shape
    one_hot = np.zeros((n_samples, n_classes), dtype=np.float64)
    one_hot[np.arange(n_samples), y] = 1.0
    return float(np.mean(np.sum((p - one_hot) ** 2, axis=-1)))


def verify_tool_syntax_canary_outputs(
    outputs: Sequence[str],
    *,
    expected_dialects: Sequence[str] | None = None,
) -> float:
    """Compute native tool-calling syntax pass rate over canary generations (`[0.0, 1.0]`).

    Uses the universal 6-dialect parser (`extract_universal_tool_calls`) to verify that
    native tool-call blocks (e.g., Qwen `<tool_call>{...}</tool_call>` and Gemma-4
    `<|tool_call>call:fn{...}<tool_call|>`) parse cleanly without syntax corruption.
    """
    if not outputs:
        return 1.0
    from sg_infer.harness.tool_protocol import extract_universal_tool_calls

    allowed = {d.strip().lower() for d in expected_dialects} if expected_dialects else None
    passed = 0
    for text in outputs:
        _, calls = extract_universal_tool_calls(str(text))
        if not calls:
            continue
        if allowed is not None and not any(c.dialect.lower() in allowed for c in calls):
            continue
        passed += 1
    return float(passed) / float(len(outputs))


@dataclass(frozen=True)
class SleepCanaryConfig:
    """Phase D Rollback Canary Gate thresholds (`posttrain-v1` + `context-memory-v1`).

    Prevents silent calibration collapse (`Brier 0.145 -> 0.45`), general reasoning
    forgetting, and Gemma-4/Qwen native tool-syntax breakage (`100% -> 40.9%`).
    """

    max_anchor_leak: float = 1e-6
    max_anchor_kl: float = 0.02
    max_smoke_regressions: int = 0
    max_brier_score_delta: float = 0.03
    max_brier_score: float = 0.22
    min_general_retention_delta: float = -0.02
    min_tool_syntax_pass_rate: float = 0.95


@dataclass(frozen=True)
class SleepCanaryMetrics:
    """Measured Phase D canary metrics for a candidate `SLEEP_DELTA` adapter."""

    anchor_leak: float
    anchor_kl: float
    smoke_regressions: int = 0
    brier_score: float = 0.145
    baseline_brier_score: float | None = None
    brier_score_delta: float | None = None
    general_retention_delta: float = 0.0
    tool_syntax_pass_rate: float = 1.0

    def resolved_brier_score_delta(self) -> float:
        if self.brier_score_delta is not None:
            return float(self.brier_score_delta)
        if self.baseline_brier_score is not None:
            return float(self.brier_score) - float(self.baseline_brier_score)
        return 0.0


@dataclass(frozen=True)
class SleepCanaryResult:
    """Phase D Rollback Canary Gate verdict."""

    passed: bool
    should_rollback: bool
    metrics: SleepCanaryMetrics
    brier_score_delta: float
    checks: dict[str, bool]
    failure_reasons: list[str]


def evaluate_sleep_canary(
    metrics: SleepCanaryMetrics,
    *,
    config: SleepCanaryConfig | None = None,
) -> SleepCanaryResult:
    """Evaluate all Phase D rollback canary predicates on a candidate sleep delta.

    Mandatory checks:
      - `anchor_leak <= 1e-6`
      - `anchor_kl <= 0.02`
      - `smoke_regressions <= 0`
      - `brier_score_delta <= 0.03` AND `brier_score <= 0.22`
      - `general_retention_delta >= -0.02`
      - `tool_syntax_pass_rate >= 0.95`
    """
    cfg = config or SleepCanaryConfig()
    brier_delta = metrics.resolved_brier_score_delta()

    c_leak = math.isfinite(metrics.anchor_leak) and metrics.anchor_leak <= cfg.max_anchor_leak
    c_kl = math.isfinite(metrics.anchor_kl) and metrics.anchor_kl <= cfg.max_anchor_kl
    c_smoke = int(metrics.smoke_regressions) <= cfg.max_smoke_regressions
    c_brier_abs = math.isfinite(metrics.brier_score) and metrics.brier_score <= cfg.max_brier_score
    c_brier_delta = math.isfinite(brier_delta) and brier_delta <= cfg.max_brier_score_delta
    c_retention = (
        math.isfinite(metrics.general_retention_delta)
        and metrics.general_retention_delta >= cfg.min_general_retention_delta
    )
    c_tool_syntax = (
        math.isfinite(metrics.tool_syntax_pass_rate)
        and metrics.tool_syntax_pass_rate >= cfg.min_tool_syntax_pass_rate
    )

    checks = {
        "anchor_leak": c_leak,
        "anchor_kl": c_kl,
        "smoke_regressions": c_smoke,
        "brier_score": c_brier_abs,
        "brier_score_delta": c_brier_delta,
        "general_retention_delta": c_retention,
        "tool_syntax_pass_rate": c_tool_syntax,
    }
    failures: list[str] = []
    if not c_leak:
        failures.append(f"anchor_leak {metrics.anchor_leak:.3e} > {cfg.max_anchor_leak:.3e}")
    if not c_kl:
        failures.append(f"anchor_kl {metrics.anchor_kl:.6f} > {cfg.max_anchor_kl:.6f}")
    if not c_smoke:
        failures.append(f"smoke_regressions {metrics.smoke_regressions} > {cfg.max_smoke_regressions}")
    if not c_brier_abs:
        failures.append(f"brier_score {metrics.brier_score:.4f} > {cfg.max_brier_score:.4f}")
    if not c_brier_delta:
        failures.append(f"brier_score_delta {brier_delta:+.4f} > {cfg.max_brier_score_delta:+.4f}")
    if not c_retention:
        failures.append(
            f"general_retention_delta {metrics.general_retention_delta:+.4f} "
            f"< {cfg.min_general_retention_delta:+.4f}"
        )
    if not c_tool_syntax:
        failures.append(
            f"tool_syntax_pass_rate {metrics.tool_syntax_pass_rate:.4f} "
            f"< {cfg.min_tool_syntax_pass_rate:.4f}"
        )

    passed = not failures
    return SleepCanaryResult(
        passed=passed,
        should_rollback=not passed,
        metrics=metrics,
        brier_score_delta=float(brier_delta),
        checks=checks,
        failure_reasons=failures,
    )


@dataclass(frozen=True)
class VerificationGateConfig:
    """Hard promotion criteria before atomic symlink flip (`ENGINE_HARNESS_SPEC.md`)."""

    max_anchor_leak: float = 1e-6
    max_anchor_kl: float = 0.005
    max_smoke_regressions: int = 0
    max_brier_score_delta: float = 0.03
    max_brier_score: float = 0.22
    min_general_retention_delta: float = -0.02
    min_tool_syntax_pass_rate: float = 0.95


@dataclass(frozen=True)
class VerificationGateResult:
    passed: bool
    anchor_leak: float
    anchor_kl: float
    smoke_regressions: int
    failure_reasons: list[str]
    brier_score: float | None = None
    brier_score_delta: float | None = None
    general_retention_delta: float | None = None
    tool_syntax_pass_rate: float | None = None


def evaluate_verification_gate(
    *,
    anchor_leak: float,
    anchor_kl: float,
    smoke_regressions: int,
    config: VerificationGateConfig | None = None,
    brier_score: float | None = None,
    brier_score_delta: float | None = None,
    general_retention_delta: float | None = None,
    tool_syntax_pass_rate: float | None = None,
) -> VerificationGateResult:
    cfg = config or VerificationGateConfig()
    failures: list[str] = []
    if anchor_leak > cfg.max_anchor_leak:
        failures.append(f"anchor_leak {anchor_leak:.3e} > {cfg.max_anchor_leak:.3e}")
    if anchor_kl > cfg.max_anchor_kl:
        failures.append(f"anchor_kl {anchor_kl:.6f} > {cfg.max_anchor_kl:.6f}")
    if smoke_regressions > cfg.max_smoke_regressions:
        failures.append(f"smoke_regressions {smoke_regressions} > {cfg.max_smoke_regressions}")
    if brier_score is not None and brier_score > cfg.max_brier_score:
        failures.append(f"brier_score {brier_score:.4f} > {cfg.max_brier_score:.4f}")
    if brier_score_delta is not None and brier_score_delta > cfg.max_brier_score_delta:
        failures.append(f"brier_score_delta {brier_score_delta:+.4f} > {cfg.max_brier_score_delta:+.4f}")
    if general_retention_delta is not None and general_retention_delta < cfg.min_general_retention_delta:
        failures.append(
            f"general_retention_delta {general_retention_delta:+.4f} < {cfg.min_general_retention_delta:+.4f}"
        )
    if tool_syntax_pass_rate is not None and tool_syntax_pass_rate < cfg.min_tool_syntax_pass_rate:
        failures.append(
            f"tool_syntax_pass_rate {tool_syntax_pass_rate:.4f} < {cfg.min_tool_syntax_pass_rate:.4f}"
        )
    return VerificationGateResult(
        passed=not failures,
        anchor_leak=float(anchor_leak),
        anchor_kl=float(anchor_kl),
        smoke_regressions=int(smoke_regressions),
        failure_reasons=failures,
        brier_score=float(brier_score) if brier_score is not None else None,
        brier_score_delta=float(brier_score_delta) if brier_score_delta is not None else None,
        general_retention_delta=(
            float(general_retention_delta) if general_retention_delta is not None else None
        ),
        tool_syntax_pass_rate=(
            float(tool_syntax_pass_rate) if tool_syntax_pass_rate is not None else None
        ),
    )


class RollbackRingStore:
    """Atomic 3-slot checkpoint ring for `sleep/checkpoints/sleep_<n>.safetensors` and
    atomic `sleep/active_delta.safetensors` symlink switching."""

    _CKPT_RE = re.compile(r"^sleep_(\d+)\.safetensors$")

    def __init__(
        self,
        sleep_dir: str | Path,
        *,
        max_slots: int = 3,
        gate_config: VerificationGateConfig | None = None,
    ) -> None:
        self.sleep_dir = Path(sleep_dir)
        self.checkpoints_dir = self.sleep_dir / "checkpoints"
        self.active_link = self.sleep_dir / "active_delta.safetensors"
        self.max_slots = max(1, int(max_slots))
        self.gate_config = gate_config or VerificationGateConfig()
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)

    def list_checkpoints(self) -> list[Path]:
        items: list[tuple[int, Path]] = []
        for p in self.checkpoints_dir.iterdir():
            m = self._CKPT_RE.match(p.name)
            if m and p.is_file():
                items.append((int(m.group(1)), p))
        items.sort(key=lambda pair: pair[0])
        return [p for _, p in items]

    def next_cycle_number(self) -> int:
        existing = self.list_checkpoints()
        if not existing:
            return 1
        m = self._CKPT_RE.match(existing[-1].name)
        return (int(m.group(1)) + 1) if m else len(existing) + 1

    def active_checkpoint(self) -> Path | None:
        if not self.active_link.is_symlink():
            return None
        resolved = self.active_link.resolve()
        return resolved if resolved.exists() else None

    def _atomic_flip_symlink(self, target_ckpt: Path) -> None:
        rel_target = os.path.relpath(target_ckpt, start=self.sleep_dir)
        tmp_link = self.sleep_dir / f".active_delta.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
        try:
            os.symlink(rel_target, tmp_link)
            os.replace(tmp_link, self.active_link)
        except Exception:
            if tmp_link.is_symlink() or tmp_link.exists():
                tmp_link.unlink(missing_ok=True)
            raise

    def _prune_old_slots(self, *, keep_path: Path | None = None) -> list[Path]:
        ckpts = self.list_checkpoints()
        if len(ckpts) <= self.max_slots:
            return []
        active = keep_path.resolve() if keep_path is not None else self.active_checkpoint()
        to_remove: list[Path] = []
        # Always retain the newest `max_slots` checkpoints, never removing `active`
        excess = len(ckpts) - self.max_slots
        for p in ckpts:
            if excess <= 0:
                break
            if active is not None and p.resolve() == active:
                continue
            p.unlink(missing_ok=True)
            meta_p = p.with_suffix(".json")
            meta_p.unlink(missing_ok=True)
            to_remove.append(p)
            excess -= 1
        return to_remove

    def commit_delta(
        self,
        tensors: Mapping[str, np.ndarray],
        *,
        gate_result: VerificationGateResult,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[bool, Path | None]:
        """Atomically persist and promote a LoRA delta ONLY if ALL verification gates pass.

        On gate failure, discards the candidate without modifying `active_delta.safetensors`.
        """
        if not gate_result.passed:
            return False, None

        cycle_num = self.next_cycle_number()
        final_path = self.checkpoints_dir / f"sleep_{cycle_num:04d}.safetensors"
        tmp_path = self.checkpoints_dir / f".sleep_{cycle_num:04d}.{uuid.uuid4().hex[:8]}.tmp.safetensors"

        clean_tensors = {k: np.ascontiguousarray(np.asarray(v)) for k, v in tensors.items()}
        try:
            save_safetensors_np(clean_tensors, str(tmp_path))
            os.replace(tmp_path, final_path)
            if metadata is not None:
                meta_out = dict(metadata)
                meta_out["cycle_number"] = cycle_num
                meta_out["gate"] = {
                    "passed": gate_result.passed,
                    "anchor_leak": gate_result.anchor_leak,
                    "anchor_kl": gate_result.anchor_kl,
                    "smoke_regressions": gate_result.smoke_regressions,
                }
                final_path.with_suffix(".json").write_text(
                    json.dumps(meta_out, indent=2) + "\n", encoding="utf-8"
                )
            self._atomic_flip_symlink(final_path)
            self._prune_old_slots(keep_path=final_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        return True, final_path

    def rollback(self) -> Path | None:
        """Atomically roll back `active_delta.safetensors` to the previous verified ring slot."""
        ckpts = self.list_checkpoints()
        if len(ckpts) < 2:
            return None
        current = self.active_checkpoint()
        if current is None:
            self._atomic_flip_symlink(ckpts[-1])
            return ckpts[-1]
        for idx, p in enumerate(ckpts):
            if p.resolve() == current and idx > 0:
                prev = ckpts[idx - 1]
                self._atomic_flip_symlink(prev)
                return prev
        return None

    def load_active_delta(self) -> dict[str, np.ndarray] | None:
        active = self.active_checkpoint()
        if active is None:
            return None
        return load_safetensors_np(str(active))


# ---------------------------------------------------------------------------
# Phase C.4: On-Policy KL-Anchored MLX Null-Space Consolidation
# ---------------------------------------------------------------------------

_ON_POLICY_OBJECTIVES: frozenset[str] = frozenset({"on_policy_kl_dapo", "on_policy_isdpo"})
_LEGACY_OFF_POLICY_OBJECTIVES: frozenset[str] = frozenset({"off_policy_sft", "sft", "legacy_sft"})


def _validate_consolidation_policy(
    *,
    consolidation_objective: str,
    scope: str,
    kl_coef: float,
    clip_low: float,
    clip_high: float,
    allow_legacy_off_policy_sft: bool,
) -> str:
    """Enforce on-policy KL-anchored consolidation and L3 procedural-only scope invariants."""
    obj = str(consolidation_objective).strip().lower()
    if obj in _LEGACY_OFF_POLICY_OBJECTIVES:
        if not allow_legacy_off_policy_sft:
            raise ValueError(
                f"consolidation_objective={consolidation_objective!r} is REJECTED by default: "
                "empirical posttrain-v1 + context-memory-v1 findings prove off-policy SFT in "
                "overnight sleep consolidation wrecks calibration (Brier 0.145 -> 0.45) and breaks "
                "native Gemma-4 tool syntax (100% -> 40.9%) even with B11 null-space projection. "
                "Use 'on_policy_kl_dapo' or 'on_policy_isdpo' (or set "
                "allow_legacy_off_policy_sft=True explicitly for legacy ablations only)."
            )
        warnings.warn(
            "Running legacy off-policy SFT in overnight sleep consolidation "
            "(allow_legacy_off_policy_sft=True). This is unsafe for production due to Brier "
            "calibration collapse and tool-syntax degradation; prefer 'on_policy_kl_dapo' or "
            "'on_policy_isdpo'.",
            UserWarning,
            stacklevel=3,
        )
        obj = "off_policy_sft"
    elif obj not in _ON_POLICY_OBJECTIVES:
        raise ValueError(
            f"Unsupported consolidation_objective={consolidation_objective!r}; expected one of "
            f"{sorted(_ON_POLICY_OBJECTIVES)}"
        )

    sc = str(scope).strip().lower()
    if sc != "l3_procedural_only":
        raise ValueError(
            f"Unsupported consolidation scope={scope!r}; overnight SLEEP_DELTA consolidation "
            "MUST be 'l3_procedural_only' (procedural skills, tool habits, and formatting only; "
            "mutable user facts must remain in external memory)."
        )

    if not math.isfinite(kl_coef) or kl_coef < 0.0:
        raise ValueError(f"kl_coef must be finite and >= 0.0, got {kl_coef}")
    if not math.isfinite(clip_low) or not (0.0 < clip_low < 1.0):
        raise ValueError(f"clip_low must be in (0, 1), got {clip_low}")
    if not math.isfinite(clip_high) or clip_high <= 0.0:
        raise ValueError(f"clip_high must be > 0.0, got {clip_high}")
    return obj


@dataclass
class SleepConsolidationConfig:
    """Hyperparameters for overnight 4-stage B14 + B11 on-policy consolidation."""

    energy_threshold: float = 0.92
    max_rank_ratio: float = 0.55
    svd_tol: float = 1e-6
    max_frontier_seeds: int = 32
    mdl_alpha_len: float = 0.15
    lora_r: int = 8
    lora_alpha: float = 16.0
    swr_temperature: float = 1.5
    anchor_replay_ratio: float = 0.20
    steps: int = 60
    lr: float = 5e-3
    weight_decay: float = 0.0
    seed: int = 20261221
    consolidation_objective: Literal["on_policy_kl_dapo", "on_policy_isdpo"] = "on_policy_kl_dapo"
    kl_coef: float = 0.03
    clip_low: float = 0.20
    clip_high: float = 0.28
    scope: Literal["l3_procedural_only"] = "l3_procedural_only"
    allow_legacy_off_policy_sft: bool = False
    on_policy_refresh_every: int = 4
    dpo_beta: float = 1.0
    grad_checkpoint: bool = False
    max_retention_drop: float = 0.01
    max_brier_increase: float = 0.02
    use_isdpo_bridge: bool = False
    model_path: str | None = None
    gate: VerificationGateConfig = field(default_factory=VerificationGateConfig)
    canary: SleepCanaryConfig = field(default_factory=SleepCanaryConfig)

    def __post_init__(self) -> None:
        _validate_consolidation_policy(
            consolidation_objective=self.consolidation_objective,
            scope=self.scope,
            kl_coef=self.kl_coef,
            clip_low=self.clip_low,
            clip_high=self.clip_high,
            allow_legacy_off_policy_sft=self.allow_legacy_off_policy_sft,
        )
        if not math.isfinite(self.max_retention_drop) or self.max_retention_drop < 0.0:
            raise ValueError(f"max_retention_drop must be finite and >= 0, got {self.max_retention_drop}")
        if not math.isfinite(self.max_brier_increase) or self.max_brier_increase < 0.0:
            raise ValueError(f"max_brier_increase must be finite and >= 0, got {self.max_brier_increase}")


@dataclass
class SleepCycleReport:
    promoted: bool
    active_checkpoint: str | None
    selected_episode_ids: list[str]
    best_mdl_rule: MDLRuleCandidate | None
    anchor_leak: float
    anchor_kl: float
    smoke_regressions: int
    initial_loss: float
    final_loss: float
    gate_result: VerificationGateResult
    basis_summary: dict[str, Any]
    consolidation_objective: str = "on_policy_kl_dapo"
    scope: str = "l3_procedural_only"
    excluded_non_l3_episode_ids: list[str] = field(default_factory=list)
    canary_result: SleepCanaryResult | None = None
    bridge_result: dict[str, Any] | None = None
    grad_checkpoint: bool = False


def _load_b11_isdpo_bridge() -> Any:
    """Lazily import `sg_infer.harness.b11_isdpo_bridge` to avoid module import cycles."""
    from sg_infer.harness import b11_isdpo_bridge

    return b11_isdpo_bridge


def is_isdpo_bridge_available() -> bool:
    """Return True when the drop-in `b11_isdpo_bridge` module is importable."""
    try:
        _load_b11_isdpo_bridge()
        return True
    except Exception:  # noqa: BLE001
        return False


def _softmax_kl_f64(logits_base: np.ndarray, logits_adapted: np.ndarray) -> float:
    """Compute mean KL(p_base || p_adapted) in float64 across rows."""
    lb = np.asarray(logits_base, dtype=np.float64)
    la = np.asarray(logits_adapted, dtype=np.float64)
    lb = lb - np.max(lb, axis=-1, keepdims=True)
    la = la - np.max(la, axis=-1, keepdims=True)
    log_pb = lb - np.log(np.sum(np.exp(lb), axis=-1, keepdims=True))
    log_pa = la - np.log(np.sum(np.exp(la), axis=-1, keepdims=True))
    pb = np.exp(log_pb)
    kl_rows = np.sum(pb * (log_pb - log_pa), axis=-1)
    return float(np.mean(np.maximum(kl_rows, 0.0)))


def _softmax_probs_f64(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=-1, keepdims=True)


def run_mlx_lora_consolidation(
    *,
    base_weights: Mapping[str, np.ndarray],
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_anchor: np.ndarray,
    bases_by_module: Mapping[str, np.ndarray] | None,
    episode_weights: np.ndarray | None = None,
    lora_r: int = 8,
    lora_alpha: float = 16.0,
    steps: int = 60,
    lr: float = 5e-3,
    anchor_replay_weight: float = 0.0,
    use_null_space: bool = True,
    device: str = "cpu",
    seed: int = 20261221,
    consolidation_objective: str = "on_policy_kl_dapo",
    kl_coef: float = 0.03,
    clip_low: float = 0.20,
    clip_high: float = 0.28,
    scope: str = "l3_procedural_only",
    allow_legacy_off_policy_sft: bool = False,
    on_policy_refresh_every: int = 4,
    dpo_beta: float = 1.0,
) -> dict[str, Any]:
    """Run real MLX LoRA consolidation with Adam + exact B11 null-space projection.

    Defaults to **on-policy KL-anchored Cascade DAPO (`on_policy_kl_dapo`)** with asymmetric
    ratio clipping `[1 - clip_low, 1 + clip_high]` (`[0.80, 1.28]`), KL anchor `kl_coef = 0.03`,
    and L3 procedural-only scope (`scope = "l3_procedural_only"`). Also supports on-policy
    self-distilled preference optimization (`on_policy_isdpo`). Rejects `"off_policy_sft"`
    unless `allow_legacy_off_policy_sft=True` is explicitly passed.

    Projects:
    1. Initial `lora_A` at step 0,
    2. `grad(lora_A)` BEFORE every Adam optimizer update, and
    3. Post-step `lora_A` AFTER every Adam optimizer update (eliminating momentum drift).
    """
    import mlx.core as mx

    resolved_obj = _validate_consolidation_policy(
        consolidation_objective=consolidation_objective,
        scope=scope,
        kl_coef=kl_coef,
        clip_low=clip_low,
        clip_high=clip_high,
        allow_legacy_off_policy_sft=allow_legacy_off_policy_sft,
    )

    rng = np.random.default_rng(seed)
    scale = float(lora_alpha) / max(1, int(lora_r))
    stream = mx.cpu if device.lower() == "cpu" else mx.gpu
    refresh_every = max(1, int(on_policy_refresh_every))

    mod_names = list(base_weights.keys())
    if not mod_names:
        raise ValueError("base_weights must contain at least one projection matrix")

    with mx.stream(stream):
        w_base_mx = {k: mx.array(np.asarray(v, dtype=np.float32)) for k, v in base_weights.items()}
        u_mx_map: dict[str, Any] = {}
        if use_null_space and bases_by_module is not None:
            for k in mod_names:
                if k in bases_by_module:
                    u_mx_map[k] = mx.array(np.asarray(bases_by_module[k], dtype=np.float32))

        lora_a: dict[str, Any] = {}
        lora_b: dict[str, Any] = {}
        for k in mod_names:
            d_out, d_in = base_weights[k].shape
            a_init = rng.normal(0.0, 1.0 / math.sqrt(d_in), size=(lora_r, d_in)).astype(np.float32)
            b_init = np.zeros((d_out, lora_r), dtype=np.float32)
            a_arr = mx.array(a_init, dtype=mx.float32)
            if use_null_space and k in u_mx_map:
                a_arr = project_null_space(a_arr, u_mx_map[k])
            lora_a[k] = a_arr
            lora_b[k] = mx.array(b_init, dtype=mx.float32)

        x_tr_mx = mx.array(np.asarray(x_train, dtype=np.float32))
        y_tr_np = np.asarray(y_train, dtype=np.int32).reshape(-1)
        y_tr_mx = mx.array(y_tr_np, dtype=mx.int32)
        x_anc_mx = mx.array(np.asarray(x_anchor, dtype=np.float32))
        if episode_weights is not None:
            w_np = np.asarray(episode_weights, dtype=np.float32)
            w_np = w_np / max(1e-12, float(w_np.mean()))
            sample_w_mx = mx.array(w_np, dtype=mx.float32)
        else:
            sample_w_mx = None

        def _forward(params: dict[str, Any], x_in: Any) -> Any:
            h = x_in
            for idx_m, k in enumerate(mod_names):
                w_eff = w_base_mx[k] + scale * (params[f"{k}.lora_B"] @ params[f"{k}.lora_A"])
                h = h @ w_eff.T
                if idx_m < len(mod_names) - 1:
                    h = mx.maximum(h, 0.0)
            return h

        def _base_forward(x_in: Any) -> Any:
            h = x_in
            for idx_m, k in enumerate(mod_names):
                h = h @ w_base_mx[k].T
                if idx_m < len(mod_names) - 1:
                    h = mx.maximum(h, 0.0)
            return h

        base_anc_logits = _base_forward(x_anc_mx)
        base_tr_logits = _base_forward(x_tr_mx)
        mx.eval(base_anc_logits, base_tr_logits)
        n_classes = int(base_tr_logits.shape[-1])
        base_anc_logp = base_anc_logits - mx.logsumexp(base_anc_logits, axis=-1, keepdims=True)
        base_anc_p = mx.exp(base_anc_logp)
        base_tr_logp = base_tr_logits - mx.logsumexp(base_tr_logits, axis=-1, keepdims=True)
        mx.eval(base_anc_logp, base_anc_p, base_tr_logp)

        one_hot_np = np.zeros((y_tr_np.shape[0], n_classes), dtype=np.float32)
        one_hot_np[np.arange(y_tr_np.shape[0]), y_tr_np] = 1.0
        one_hot_mx = mx.array(one_hot_np, dtype=mx.float32)
        neg_mask_mx = 1.0 - one_hot_mx
        row_idx_mx = mx.arange(y_tr_np.shape[0])

        anc_w = max(0.0, float(anchor_replay_weight))
        kl_w = max(0.0, float(kl_coef))
        lo_bound = 1.0 - float(clip_low)
        hi_bound = 1.0 + float(clip_high)
        beta_dpo = max(1e-3, float(dpo_beta))

        params: dict[str, Any] = {}
        for k in mod_names:
            params[f"{k}.lora_A"] = lora_a[k]
            params[f"{k}.lora_B"] = lora_b[k]

        m_state = {pk: mx.zeros_like(pv) for pk, pv in params.items()}
        v_state = {pk: mx.zeros_like(pv) for pk, pv in params.items()}
        beta1, beta2, eps_adam = 0.9, 0.999, 1e-8

        old_logp = base_tr_logp
        old_p = mx.exp(old_logp)
        mx.eval(old_p)

        def _weighted_mean(per_sample: Any) -> Any:
            return mx.mean(per_sample * sample_w_mx) if sample_w_mx is not None else mx.mean(per_sample)

        losses: list[float] = []
        clip_fractions: list[float] = []

        for step_idx in range(1, max(1, int(steps)) + 1):
            if resolved_obj in _ON_POLICY_OBJECTIVES and (step_idx - 1) % refresh_every == 0:
                cur_logits = _forward(params, x_tr_mx)
                old_logp = mx.stop_gradient(cur_logits - mx.logsumexp(cur_logits, axis=-1, keepdims=True))
                old_p = mx.stop_gradient(mx.exp(old_logp))
                mx.eval(old_logp, old_p)

            def _loss_fn(p_dict: dict[str, Any]) -> Any:
                logits = _forward(p_dict, x_tr_mx)
                log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
                probs = mx.exp(log_probs)
                kl_tr_rows = mx.maximum(mx.sum(probs * (log_probs - base_tr_logp), axis=-1), 0.0)
                kl_tr = _weighted_mean(kl_tr_rows)

                if resolved_obj == "on_policy_kl_dapo":
                    # On-policy exact group-centered advantages over action distribution pi_old
                    p_old_y = old_p[row_idx_mx, y_tr_mx]
                    adv = one_hot_mx - p_old_y[:, None]
                    ratio = mx.exp(mx.clip(log_probs - old_logp, -10.0, 10.0))
                    clipped_ratio = mx.clip(ratio, lo_bound, hi_bound)
                    surr = mx.minimum(ratio * adv, clipped_ratio * adv)
                    exp_surr = mx.sum(old_p * surr, axis=-1)
                    regret = (1.0 - p_old_y) - exp_surr
                    task_loss = _weighted_mean(regret) + kl_w * kl_tr
                elif resolved_obj == "on_policy_isdpo":
                    # On-policy Iterative Self-Distilled DPO against frozen reference policy
                    log_ratio = log_probs - base_tr_logp
                    delta_w = log_ratio[row_idx_mx, y_tr_mx]
                    neg_w = old_p * neg_mask_mx
                    neg_w = neg_w / mx.maximum(mx.sum(neg_w, axis=-1, keepdims=True), 1e-8)
                    delta_l = mx.sum(neg_w * log_ratio, axis=-1)
                    margin = beta_dpo * (delta_w - delta_l)
                    dpo_rows = mx.logaddexp(mx.array(0.0, dtype=mx.float32), -margin)
                    task_loss = _weighted_mean(dpo_rows) + kl_w * kl_tr
                else:
                    # Legacy off-policy SFT (only reachable with allow_legacy_off_policy_sft=True)
                    nll = -log_probs[row_idx_mx, y_tr_mx]
                    task_loss = _weighted_mean(nll)

                if anc_w > 0.0:
                    a_logits = _forward(p_dict, x_anc_mx)
                    a_logp = a_logits - mx.logsumexp(a_logits, axis=-1, keepdims=True)
                    kl_anc = mx.mean(mx.sum(base_anc_p * (base_anc_logp - a_logp), axis=-1))
                    return task_loss + anc_w * kl_anc
                return task_loss

            loss_val, grads = mx.value_and_grad(_loss_fn)(params)

            if resolved_obj == "on_policy_kl_dapo":
                cur_l_snap = _forward(params, x_tr_mx)
                cur_lp_snap = cur_l_snap - mx.logsumexp(cur_l_snap, axis=-1, keepdims=True)
                ratio_snap = mx.exp(mx.clip(cur_lp_snap - old_logp, -10.0, 10.0))
                clipped_mask = (ratio_snap < lo_bound) | (ratio_snap > hi_bound)
                clip_frac_val = mx.mean(clipped_mask.astype(mx.float32))
            else:
                clip_frac_val = mx.array(0.0, dtype=mx.float32)

            # 1. Pre-step exact null-space gradient projection on every lora_A
            if use_null_space:
                for k in mod_names:
                    if k in u_mx_map:
                        ak = f"{k}.lora_A"
                        grads[ak] = project_null_space(grads[ak], u_mx_map[k])

            # 2. Adam update
            bc1 = 1.0 - (beta1**step_idx)
            bc2 = 1.0 - (beta2**step_idx)
            for pk in params:
                g = grads[pk]
                m_state[pk] = beta1 * m_state[pk] + (1.0 - beta1) * g
                v_state[pk] = beta2 * v_state[pk] + (1.0 - beta2) * (g * g)
                m_hat = m_state[pk] / bc1
                v_hat = v_state[pk] / bc2
                params[pk] = params[pk] - lr * m_hat / (mx.sqrt(v_hat) + eps_adam)

            # 3. Post-step exact null-space weight projection on every lora_A (eliminates Adam drift)
            if use_null_space:
                for k in mod_names:
                    if k in u_mx_map:
                        ak = f"{k}.lora_A"
                        params[ak] = project_null_space(params[ak], u_mx_map[k])

            mx.eval(loss_val, clip_frac_val, *params.values(), *m_state.values(), *v_state.values())
            losses.append(float(loss_val.item()))
            clip_fractions.append(float(clip_frac_val.item()))

        adapt_anc_logits = _forward(params, x_anc_mx)
        train_logits = _forward(params, x_tr_mx)
        mx.eval(adapt_anc_logits, train_logits)
        base_anc_np = np.asarray(base_anc_logits)
        adapt_anc_np = np.asarray(adapt_anc_logits)
        base_tr_np = np.asarray(base_tr_logits)
        adapt_tr_np = np.asarray(train_logits)

        anchor_kl = _softmax_kl_f64(base_anc_np, adapt_anc_np)
        train_kl = _softmax_kl_f64(adapt_tr_np, base_tr_np)
        train_preds = np.argmax(adapt_tr_np, axis=-1)
        train_acc = float(np.mean(train_preds == y_tr_np))
        baseline_brier = compute_brier_score(_softmax_probs_f64(base_tr_np), y_tr_np)
        adapted_brier = compute_brier_score(_softmax_probs_f64(adapt_tr_np), y_tr_np)

        tensors_np: dict[str, np.ndarray] = {}
        lora_a_np: dict[str, np.ndarray] = {}
        for k in mod_names:
            a_np = np.asarray(params[f"{k}.lora_A"], dtype=np.float32)
            if use_null_space and bases_by_module is not None and k in bases_by_module:
                a_np = project_null_space(a_np.astype(np.float64), bases_by_module[k]).astype(np.float32)
            b_np = np.asarray(params[f"{k}.lora_B"], dtype=np.float32)
            tensors_np[f"{k}.lora_A"] = a_np
            tensors_np[f"{k}.lora_B"] = b_np
            lora_a_np[k] = a_np

    anchor_leak = (
        measure_anchor_leak(lora_a_np, bases_by_module)
        if (bases_by_module is not None)
        else 0.0
    )

    return {
        "tensors": tensors_np,
        "initial_loss": round(losses[0], 6),
        "final_loss": round(losses[-1], 6),
        "train_accuracy": round(train_acc, 4),
        "anchor_leak": anchor_leak,
        "anchor_kl": anchor_kl,
        "train_kl": train_kl,
        "clip_fraction": round(float(np.mean(clip_fractions)), 4) if clip_fractions else 0.0,
        "brier_score": round(adapted_brier, 6),
        "baseline_brier_score": round(baseline_brier, 6),
        "brier_score_delta": round(adapted_brier - baseline_brier, 6),
        "consolidation_objective": resolved_obj,
        "scope": str(scope),
        "kl_coef": float(kl_coef),
        "clip_low": float(clip_low),
        "clip_high": float(clip_high),
        "steps": len(losses),
    }


class LocalSleepConsolidator:
    """4-Stage Overnight B14 + B11 Sleep Consolidation orchestrator with atomic rollback ring."""

    def __init__(
        self,
        sleep_dir: str | Path,
        *,
        config: SleepConsolidationConfig | None = None,
        preconditions: SleepPreconditions | None = None,
        max_rollback_slots: int = 3,
    ) -> None:
        self.sleep_dir = Path(sleep_dir)
        self.sleep_dir.mkdir(parents=True, exist_ok=True)
        self.config = config or SleepConsolidationConfig()
        self.buffer = EpisodicWakeBuffer(self.sleep_dir / "episodic_buffer.sqlite")
        self.preconditions = preconditions or SleepPreconditions()
        self.ring = RollbackRingStore(
            self.sleep_dir,
            max_slots=max_rollback_slots,
            gate_config=self.config.gate,
        )
        self.anchor_bases_path = self.sleep_dir / "anchor_bases_U.safetensors"

    def close(self) -> None:
        self.buffer.close()

    def save_anchor_bases(self, group_bases: Mapping[str, np.ndarray]) -> Path:
        tensors = {k: np.ascontiguousarray(np.asarray(v, dtype=np.float32)) for k, v in group_bases.items()}
        save_safetensors_np(tensors, str(self.anchor_bases_path))
        return self.anchor_bases_path

    def load_anchor_bases(self) -> dict[str, np.ndarray]:
        if not self.anchor_bases_path.exists():
            return {}
        return load_safetensors_np(str(self.anchor_bases_path))

    def run_isdpo_bridge_cycle(
        self,
        *,
        model_path: str | Path,
        anchor_examples: Sequence[Any] = (),
        canary_fn: Callable[..., Any] | None = None,
        check_preconditions: bool = False,
        telemetry: HostTelemetry | None = None,
        warm_start_adapter: str | Path | None = None,
        model_and_tokenizer: tuple[Any, Any] | None = None,
        projector: Any | None = None,
        isdpo_runner: Callable[..., Any] | None = None,
        grad_checkpoint: bool | None = None,
        epochs: int = 1,
    ) -> SleepCycleReport:
        """Execute Phase C via posttrain's drop-in `b11_isdpo_bridge.py` on-policy KL-anchored
        I-SDPO / Cascade DAPO trainer + strict calibrated Brier gate (`ΔBrier <= +0.02`,
        `retention_drop <= 0.01`, optional MLX `--grad-checkpoint` for `5.15x` lower DeltaNet
        sleep RAM) and atomic 3-slot `RollbackRingStore` promotion.
        """
        cfg = self.config
        resolved_obj = _validate_consolidation_policy(
            consolidation_objective=cfg.consolidation_objective,
            scope=cfg.scope,
            kl_coef=cfg.kl_coef,
            clip_low=cfg.clip_low,
            clip_high=cfg.clip_high,
            allow_legacy_off_policy_sft=cfg.allow_legacy_off_policy_sft,
        )
        eff_grad_ckpt = cfg.grad_checkpoint if grad_checkpoint is None else bool(grad_checkpoint)

        bridge = _load_b11_isdpo_bridge()
        cal_gate_cfg = bridge.CalibratedVerificationGateConfig(
            max_anchor_leak=cfg.gate.max_anchor_leak,
            max_anchor_kl=cfg.gate.max_anchor_kl,
            max_smoke_regressions=cfg.gate.max_smoke_regressions,
            max_brier_score_delta=cfg.max_brier_increase,
            max_brier_score=cfg.gate.max_brier_score,
            min_general_retention_delta=-cfg.max_retention_drop,
            min_tool_syntax_pass_rate=cfg.gate.min_tool_syntax_pass_rate,
            max_retention_drop=cfg.max_retention_drop,
            max_brier_increase=cfg.max_brier_increase,
        )

        isdpo_cfg: Any | None = None
        try:
            _, isdpo_cfg_cls, _, _ = bridge._load_online_symbols()
            isdpo_cfg = isdpo_cfg_cls(
                rank=cfg.lora_r,
                alpha=cfg.lora_alpha,
                lr=cfg.lr,
                kl_coef=cfg.kl_coef,
                epochs=max(1, int(epochs)),
                seed=cfg.seed,
                use_nullspace=True,
                grad_checkpoint=eff_grad_ckpt,
                max_anchor_leak=cal_gate_cfg.max_anchor_leak,
                max_anchor_kl=cal_gate_cfg.max_anchor_kl,
                max_ret_drop=cal_gate_cfg.max_retention_drop,
                max_brier_increase=cal_gate_cfg.max_brier_increase,
                max_smoke_regressions=cal_gate_cfg.max_smoke_regressions,
            )
        except Exception:  # noqa: BLE001
            isdpo_cfg = None

        bridge_cfg = bridge.B11ISDPOBridgeConfig(
            gate=cal_gate_cfg,
            rank=cfg.lora_r,
            alpha=cfg.lora_alpha,
            lr=cfg.lr,
            kl_coef=cfg.kl_coef,
            epochs=max(1, int(epochs)),
            seed=cfg.seed,
            use_nullspace=True,
            max_frontier_seeds=cfg.max_frontier_seeds,
            isdpo_config=isdpo_cfg,
        )

        res = bridge.run_b11_isdpo_sleep_cycle(
            model_path=model_path,
            buffer=self.buffer,
            ring_store=self.ring,
            anchor_examples=anchor_examples,
            config=bridge_cfg,
            preconditions=self.preconditions if check_preconditions else None,
            canary_fn=canary_fn,
            telemetry=telemetry,
            warm_start_adapter=warm_start_adapter,
            model_and_tokenizer=model_and_tokenizer,
            projector=projector,
            isdpo_runner=isdpo_runner,
        )

        anchor_leak = float(res.get("anchor_leak", 0.0))
        anchor_kl = float(res.get("anchor_kl", 0.0))
        smoke_reg = int(res.get("smoke_regressions", 0))
        ret_drop = res.get("retention_drop")
        brier_inc = res.get("brier_increase")
        brier_abs = res.get("brier_score")
        failure_reasons = list(res.get("gate_failure_reasons") or res.get("failure_reasons") or [])
        gate_passed = bool(res.get("gate_passed", res.get("promoted", False)))

        gate_res = VerificationGateResult(
            passed=gate_passed,
            anchor_leak=anchor_leak,
            anchor_kl=anchor_kl,
            smoke_regressions=smoke_reg,
            failure_reasons=failure_reasons,
            brier_score=float(brier_abs) if brier_abs is not None else None,
            brier_score_delta=float(brier_inc) if brier_inc is not None else None,
            general_retention_delta=(-float(ret_drop)) if ret_drop is not None else None,
        )

        canary_metrics_map = res.get("canary_metrics") or {}
        canary_res: SleepCanaryResult | None = None
        if not res.get("skipped", False):
            cm = SleepCanaryMetrics(
                anchor_leak=anchor_leak,
                anchor_kl=anchor_kl,
                smoke_regressions=smoke_reg,
                brier_score=float(brier_abs) if brier_abs is not None else 0.145,
                brier_score_delta=float(brier_inc) if brier_inc is not None else 0.0,
                general_retention_delta=(-float(ret_drop)) if ret_drop is not None else 0.0,
                tool_syntax_pass_rate=(
                    float(canary_metrics_map["tool_syntax_pass_rate"])
                    if canary_metrics_map.get("tool_syntax_pass_rate") is not None
                    else 1.0
                ),
            )
            canary_res = evaluate_sleep_canary(
                cm,
                config=SleepCanaryConfig(
                    max_anchor_leak=cal_gate_cfg.max_anchor_leak,
                    max_anchor_kl=cal_gate_cfg.max_anchor_kl,
                    max_smoke_regressions=cal_gate_cfg.max_smoke_regressions,
                    max_brier_score_delta=cal_gate_cfg.max_brier_increase,
                    max_brier_score=cal_gate_cfg.max_brier_score,
                    min_general_retention_delta=-cal_gate_cfg.max_retention_drop,
                    min_tool_syntax_pass_rate=cal_gate_cfg.min_tool_syntax_pass_rate,
                ),
            )

        train_meta = res.get("train_result") or {}
        return SleepCycleReport(
            promoted=bool(res.get("promoted", False)),
            active_checkpoint=res.get("active_checkpoint"),
            selected_episode_ids=list(res.get("selected_episode_ids", ())),
            best_mdl_rule=None,
            anchor_leak=anchor_leak,
            anchor_kl=anchor_kl,
            smoke_regressions=smoke_reg,
            initial_loss=float(train_meta.get("initial_loss", 0.0)),
            final_loss=float(train_meta.get("final_loss", 0.0)),
            gate_result=gate_res,
            basis_summary={
                "bridge": "b11_isdpo_bridge",
                "grad_checkpoint": eff_grad_ckpt,
                "max_brier_increase": cal_gate_cfg.max_brier_increase,
                "max_retention_drop": cal_gate_cfg.max_retention_drop,
            },
            consolidation_objective=resolved_obj,
            scope=cfg.scope,
            excluded_non_l3_episode_ids=list(res.get("rejected_episode_ids", ())),
            canary_result=canary_res,
            bridge_result=dict(res),
            grad_checkpoint=eff_grad_ckpt,
        )

    def run_consolidation_cycle(
        self,
        *,
        base_weights: Mapping[str, np.ndarray] | None = None,
        anchor_activations: Mapping[str, np.ndarray] | None = None,
        x_train: np.ndarray | None = None,
        y_train: np.ndarray | None = None,
        x_anchor: np.ndarray | None = None,
        framing_probs: Mapping[str, np.ndarray] | None = None,
        candidate_mdl_rules: Sequence[tuple[str, int, float]] | None = None,
        smoke_evaluator: Callable[[Mapping[str, np.ndarray]], int] | None = None,
        canary_evaluator: Callable[[Mapping[str, np.ndarray]], SleepCanaryMetrics] | None = None,
        canary_metrics: SleepCanaryMetrics | None = None,
        canary_config: SleepCanaryConfig | None = None,
        check_preconditions: bool = False,
        telemetry: HostTelemetry | None = None,
        model_path: str | Path | None = None,
        anchor_examples: Sequence[Any] | None = None,
        canary_fn: Callable[..., Any] | None = None,
        warm_start_adapter: str | Path | None = None,
        model_and_tokenizer: tuple[Any, Any] | None = None,
        projector: Any | None = None,
        isdpo_runner: Callable[..., Any] | None = None,
        use_isdpo_bridge: bool | None = None,
        use_calibrated_brier_gate: bool = False,
        grad_checkpoint: bool | None = None,
    ) -> SleepCycleReport:
        """Execute all 4 stages of Control Loop 3.3 and atomically promote or reject.

        When `model_path` is supplied (or `use_isdpo_bridge=True`), routes Phase C directly
        through posttrain's drop-in `b11_isdpo_bridge.py` (`on_policy_isdpo` /
        `on_policy_kl_dapo` + calibrated Brier gate `ΔBrier <= +0.02` + optional MLX
        `--grad-checkpoint` for `5.15x` lower DeltaNet sleep RAM).
        """
        cfg = self.config
        resolved_model_path = model_path if model_path is not None else cfg.model_path
        want_bridge = (
            bool(use_isdpo_bridge)
            if use_isdpo_bridge is not None
            else (
                (resolved_model_path is not None and base_weights is None)
                or (cfg.use_isdpo_bridge and base_weights is None)
            )
        )
        if want_bridge:
            if resolved_model_path is None:
                raise ValueError("model_path is required when running b11_isdpo_bridge Phase C.")
            if check_preconditions:
                pre = self.preconditions.evaluate(telemetry)
                if not pre.ready:
                    raise RuntimeError(f"Sleep preconditions not met: {'; '.join(pre.reasons)}")
            return self.run_isdpo_bridge_cycle(
                model_path=resolved_model_path,
                anchor_examples=anchor_examples or (),
                canary_fn=canary_fn,
                check_preconditions=False,
                telemetry=telemetry,
                warm_start_adapter=warm_start_adapter,
                model_and_tokenizer=model_and_tokenizer,
                projector=projector,
                isdpo_runner=isdpo_runner,
                grad_checkpoint=grad_checkpoint,
            )

        if (
            base_weights is None
            or anchor_activations is None
            or x_train is None
            or y_train is None
            or x_anchor is None
        ):
            raise ValueError(
                "Provide either (base_weights, anchor_activations, x_train, y_train, x_anchor) "
                "or model_path for b11_isdpo_bridge Phase C."
            )

        if check_preconditions:
            pre = self.preconditions.evaluate(telemetry)
            if not pre.ready:
                raise RuntimeError(f"Sleep preconditions not met: {'; '.join(pre.reasons)}")

        # Stage 1: L3 procedural-only filter + B14 Epistemic Frontier Selection (<= 32 seeds) + MDL
        all_episodes = self.buffer.list_episodes(unconsolidated_only=True, exclude_rejected=True)
        episodes = [ep for ep in all_episodes if is_l3_procedural_episode(ep)]
        excluded_non_l3_ids = [ep.episode_id for ep in all_episodes if not is_l3_procedural_episode(ep)]
        selected_frontier = select_epistemic_frontier(
            episodes,
            framing_probs=framing_probs,
            max_seeds=cfg.max_frontier_seeds,
        )
        selected_eps = [f.episode for f in selected_frontier]
        selected_ids = [e.episode_id for e in selected_eps]

        best_rule: MDLRuleCandidate | None = None
        if candidate_mdl_rules:
            best_rule = select_best_mdl_rule(candidate_mdl_rules, alpha_len=cfg.mdl_alpha_len)

        # Stage 2: B11 Exact Float64 SVD Null-Space Basis (`C_g = A^T A`)
        bases_by_module, group_bases, basis_summary = compute_grouped_anchor_bases(
            anchor_activations,
            energy_threshold=cfg.energy_threshold,
            max_rank_ratio=cfg.max_rank_ratio,
            svd_tol=cfg.svd_tol,
        )
        self.save_anchor_bases(group_bases)

        # Build SWR surprise-weighted sample importance (`T_swr = 1.5`)
        n_samples = int(x_train.shape[0])
        ep_weights: np.ndarray | None = None
        if selected_eps:
            swr_sched = build_swr_replay_schedule(
                selected_eps,
                num_draws=max(n_samples, len(selected_eps) * 4),
                temperature=cfg.swr_temperature,
                anchor_replay_ratio=cfg.anchor_replay_ratio,
                seed=cfg.seed,
            )
            counts = Counter(e.episode_id for e in swr_sched)
            ep_weights = np.array(
                [
                    float(counts.get(selected_eps[i % len(selected_eps)].episode_id, 1))
                    for i in range(n_samples)
                ],
                dtype=np.float32,
            )

        # Stage 3: On-Policy KL-Anchored Null-Space Projected MLX LoRA Consolidation
        train_out = run_mlx_lora_consolidation(
            base_weights=base_weights,
            x_train=x_train,
            y_train=y_train,
            x_anchor=x_anchor,
            bases_by_module=bases_by_module,
            episode_weights=ep_weights,
            lora_r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            steps=cfg.steps,
            lr=cfg.lr,
            anchor_replay_weight=cfg.anchor_replay_ratio,
            use_null_space=True,
            seed=cfg.seed,
            consolidation_objective=cfg.consolidation_objective,
            kl_coef=cfg.kl_coef,
            clip_low=cfg.clip_low,
            clip_high=cfg.clip_high,
            scope=cfg.scope,
            allow_legacy_off_policy_sft=cfg.allow_legacy_off_policy_sft,
            on_policy_refresh_every=cfg.on_policy_refresh_every,
            dpo_beta=cfg.dpo_beta,
        )

        # Stage 4 + Phase D: Hard Verification Gate + Rollback Canary Gate + 3-Slot Ring
        smoke_regressions = int(smoke_evaluator(train_out["tensors"])) if smoke_evaluator is not None else 0
        canary_res: SleepCanaryResult | None = None
        resolved_canary = (
            canary_evaluator(train_out["tensors"])
            if canary_evaluator is not None
            else canary_metrics
        )
        if resolved_canary is not None:
            canary_res = evaluate_sleep_canary(resolved_canary, config=canary_config or cfg.canary)

        if use_calibrated_brier_gate and is_isdpo_bridge_available():
            bridge = _load_b11_isdpo_bridge()
            cal_cfg = bridge.CalibratedVerificationGateConfig(
                max_anchor_leak=cfg.gate.max_anchor_leak,
                max_anchor_kl=cfg.gate.max_anchor_kl,
                max_smoke_regressions=cfg.gate.max_smoke_regressions,
                max_brier_score_delta=cfg.max_brier_increase,
                max_brier_score=cfg.gate.max_brier_score,
                min_general_retention_delta=-cfg.max_retention_drop,
                min_tool_syntax_pass_rate=cfg.gate.min_tool_syntax_pass_rate,
                max_retention_drop=cfg.max_retention_drop,
                max_brier_increase=cfg.max_brier_increase,
            )
            gate_res = bridge.evaluate_calibrated_verification_gate(
                anchor_leak=float(train_out["anchor_leak"]),
                anchor_kl=float(train_out["anchor_kl"]),
                smoke_regressions=smoke_regressions,
                config=cal_cfg,
                retention_drop=(
                    -float(resolved_canary.general_retention_delta)
                    if resolved_canary is not None
                    else None
                ),
                brier_increase=(
                    float(resolved_canary.resolved_brier_score_delta())
                    if resolved_canary is not None
                    else None
                ),
                brier_score=resolved_canary.brier_score if resolved_canary is not None else None,
                tool_syntax_pass_rate=(
                    resolved_canary.tool_syntax_pass_rate if resolved_canary is not None else None
                ),
            )
        else:
            gate_res = evaluate_verification_gate(
                anchor_leak=float(train_out["anchor_leak"]),
                anchor_kl=float(train_out["anchor_kl"]),
                smoke_regressions=smoke_regressions,
                config=cfg.gate,
                brier_score=resolved_canary.brier_score if resolved_canary is not None else None,
                brier_score_delta=(
                    resolved_canary.resolved_brier_score_delta()
                    if resolved_canary is not None
                    else None
                ),
                general_retention_delta=(
                    resolved_canary.general_retention_delta if resolved_canary is not None else None
                ),
                tool_syntax_pass_rate=(
                    resolved_canary.tool_syntax_pass_rate if resolved_canary is not None else None
                ),
            )
        if canary_res is not None and not canary_res.passed:
            merged_failures = list(dict.fromkeys([*gate_res.failure_reasons, *canary_res.failure_reasons]))
            gate_res = VerificationGateResult(
                passed=False,
                anchor_leak=gate_res.anchor_leak,
                anchor_kl=gate_res.anchor_kl,
                smoke_regressions=gate_res.smoke_regressions,
                failure_reasons=merged_failures,
                brier_score=gate_res.brier_score,
                brier_score_delta=gate_res.brier_score_delta,
                general_retention_delta=gate_res.general_retention_delta,
                tool_syntax_pass_rate=gate_res.tool_syntax_pass_rate,
            )

        promoted, ckpt_path = self.ring.commit_delta(
            train_out["tensors"],
            gate_result=gate_res,
            metadata={
                "selected_episode_ids": selected_ids,
                "excluded_non_l3_episode_ids": excluded_non_l3_ids,
                "consolidation_objective": train_out["consolidation_objective"],
                "scope": train_out["scope"],
                "kl_coef": cfg.kl_coef,
                "clip_low": cfg.clip_low,
                "clip_high": cfg.clip_high,
                "grad_checkpoint": bool(
                    cfg.grad_checkpoint if grad_checkpoint is None else grad_checkpoint
                ),
                "best_mdl_rule": best_rule.rule_text if best_rule else None,
                "best_mdl_score": best_rule.mdl_score if best_rule else None,
                "initial_loss": train_out["initial_loss"],
                "final_loss": train_out["final_loss"],
                "train_accuracy": train_out["train_accuracy"],
                "canary_passed": canary_res.passed if canary_res is not None else None,
            },
        )

        if promoted:
            self.buffer.mark_consolidated(selected_ids)
        else:
            self.buffer.mark_non_consolidatable(selected_ids)

        return SleepCycleReport(
            promoted=promoted,
            active_checkpoint=str(ckpt_path) if ckpt_path is not None else None,
            selected_episode_ids=selected_ids,
            best_mdl_rule=best_rule,
            anchor_leak=float(train_out["anchor_leak"]),
            anchor_kl=float(train_out["anchor_kl"]),
            smoke_regressions=smoke_regressions,
            initial_loss=float(train_out["initial_loss"]),
            final_loss=float(train_out["final_loss"]),
            gate_result=gate_res,
            basis_summary=basis_summary,
            consolidation_objective=str(train_out["consolidation_objective"]),
            scope=str(train_out["scope"]),
            excluded_non_l3_episode_ids=excluded_non_l3_ids,
            canary_result=canary_res,
            grad_checkpoint=bool(
                cfg.grad_checkpoint if grad_checkpoint is None else grad_checkpoint
            ),
        )


__all__ = [
    "MUTABLE_FACT_DOMAINS",
    "EpisodicWakeBuffer",
    "FrontierSelection",
    "HostTelemetry",
    "LocalSleepConsolidator",
    "MDLRuleCandidate",
    "RollbackRingStore",
    "SleepCanaryConfig",
    "SleepCanaryMetrics",
    "SleepCanaryResult",
    "SleepConsolidationConfig",
    "SleepCycleReport",
    "SleepPreconditionConfig",
    "SleepPreconditionReport",
    "SleepPreconditions",
    "VerificationGateConfig",
    "VerificationGateResult",
    "WakeEpisode",
    "build_swr_replay_schedule",
    "canonical_input_group_key",
    "compute_brier_score",
    "compute_grouped_anchor_bases",
    "compute_jsd",
    "compute_mdl_score",
    "compute_subspace_basis_from_covariance_f64",
    "evaluate_sleep_canary",
    "evaluate_verification_gate",
    "is_isdpo_bridge_available",
    "is_l3_procedural_episode",
    "measure_anchor_leak",
    "project_null_space",
    "read_macos_host_telemetry",
    "run_mlx_lora_consolidation",
    "scrub_secrets_and_pii",
    "select_best_mdl_rule",
    "select_epistemic_frontier",
    "verify_tool_syntax_canary_outputs",
]
