"""Non-sudo macOS Apple Silicon hardware power & energy telemetry sampler.

Combines two zero-privilege macOS hardware telemetry sources:
1. `ioreg -rn AppleSmartBattery` (`PowerTelemetryData`):
   - `SystemPowerIn` (mW), `SystemLoad` (mW), `SystemEnergyConsumed` (uWh -> J),
     `AccumulatedSystemEnergyConsumed` (uWh -> J), `AccumulatedSystemLoad` (mW*s -> J),
     `SystemVoltageIn` (mV), `SystemCurrentIn` (mA), `WallEnergyEstimate` (uWh -> J).
   - Verified on Apple M5 Pro: `1 uWh = 3.6e-3 J` and `AccumulatedSystemLoad` increments
     in `mW*s` (`1e-3 J`) matching `AccumulatedSystemEnergyConsumed * 3.6e-3` within <0.1%.
2. `libIOReport.dylib` (`Energy Model` channel group via `ctypes`):
   - Sub-second, nanojoule-resolution SoC rail breakdown without `sudo`:
     - `GPU Energy` (nJ) / `GPU` (mJ)
     - `CPU Energy` (mJ)
     - `ANE` (mJ)
     - Unified Memory Subsystem: `DRAM` + `AMCC` (memory controller) + `DCS` (DRAM channel)
     - Fabric: `AFR` (Apple Fabric Rail) + `FAB` (SoC Fabric)
     - Peripheral/Display/Media: `ISP`, `AVE`, `MSR`, `DISP`, `DISPEXT`

Exposes `EnergySampler`, `measure_energy(...)`, and pure parsers for deterministic unit tests.
"""

from __future__ import annotations

import ctypes
import re
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator

# 1 micro-watt-hour = 1e-6 W * 3600 s = 3.6e-3 Joules
UWH_TO_JOULES = 3.6e-3
MW_TO_WATTS = 1e-3

_POWER_TELEMETRY_RE = re.compile(r'"PowerTelemetryData"\s*=\s*\{([^}]+)\}')
_KV_RE = re.compile(r'"([^"]+)"\s*=\s*(-?\d+)')
_EXTERNAL_CONNECTED_RE = re.compile(r'"ExternalConnected"\s*=\s*(Yes|No)')


@dataclass
class BatteryPowerTelemetry:
    """Parsed snapshot from `ioreg -rn AppleSmartBattery` `PowerTelemetryData`."""

    timestamp_s: float
    system_power_in_mw: int = 0
    system_load_mw: int = 0
    system_energy_consumed_uwh: int = 0
    accumulated_system_energy_uwh: int = 0
    accumulated_system_load_mws: int = 0
    system_load_acc_count: int = 0
    accumulated_system_power_in_mws: int = 0
    system_power_in_acc_count: int = 0
    wall_energy_estimate_uwh: int = 0
    accumulated_wall_energy_uwh: int = 0
    adapter_efficiency_loss_mw: int = 0
    battery_power_mw: int = 0
    system_voltage_in_mv: int = 0
    system_current_in_ma: int = 0
    external_connected: bool | None = None
    raw_fields: dict[str, int] = field(default_factory=dict)

    @property
    def system_power_in_w(self) -> float:
        return self.system_power_in_mw * MW_TO_WATTS

    @property
    def system_load_w(self) -> float:
        return self.system_load_mw * MW_TO_WATTS

    @property
    def system_energy_consumed_j(self) -> float:
        return self.system_energy_consumed_uwh * UWH_TO_JOULES

    @property
    def accumulated_system_energy_j(self) -> float:
        return self.accumulated_system_energy_uwh * UWH_TO_JOULES

    @property
    def accumulated_system_load_j(self) -> float:
        return self.accumulated_system_load_mws * MW_TO_WATTS

    @property
    def accumulated_wall_energy_j(self) -> float:
        return self.accumulated_wall_energy_uwh * UWH_TO_JOULES

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp_s": round(self.timestamp_s, 6),
            "system_power_in_w": round(self.system_power_in_w, 3),
            "system_load_w": round(self.system_load_w, 3),
            "system_energy_consumed_j": round(self.system_energy_consumed_j, 4),
            "accumulated_system_energy_j": round(self.accumulated_system_energy_j, 4),
            "accumulated_system_load_j": round(self.accumulated_system_load_j, 4),
            "system_load_acc_count": self.system_load_acc_count,
            "system_voltage_in_v": round(self.system_voltage_in_mv * 1e-3, 3),
            "system_current_in_a": round(self.system_current_in_ma * 1e-3, 3),
            "external_connected": self.external_connected,
        }


def parse_apple_smart_battery_ioreg(
    raw_text: str,
    *,
    timestamp_s: float | None = None,
) -> BatteryPowerTelemetry | None:
    """Parse `PowerTelemetryData` from raw `ioreg -rn AppleSmartBattery` output."""
    match = _POWER_TELEMETRY_RE.search(raw_text)
    if not match:
        return None
    fields: dict[str, int] = {}
    for k, v in _KV_RE.findall(match.group(1)):
        fields[k] = int(v)
    if not fields:
        return None

    ext_match = _EXTERNAL_CONNECTED_RE.search(raw_text)
    ext_conn = (ext_match.group(1) == "Yes") if ext_match else None

    ts = time.monotonic() if timestamp_s is None else float(timestamp_s)
    return BatteryPowerTelemetry(
        timestamp_s=ts,
        system_power_in_mw=fields.get("SystemPowerIn", 0),
        system_load_mw=fields.get("SystemLoad", 0),
        system_energy_consumed_uwh=fields.get("SystemEnergyConsumed", 0),
        accumulated_system_energy_uwh=fields.get("AccumulatedSystemEnergyConsumed", 0),
        accumulated_system_load_mws=fields.get("AccumulatedSystemLoad", 0),
        system_load_acc_count=fields.get("SystemLoadAccumulatorCount", 0),
        accumulated_system_power_in_mws=fields.get("AccumulatedSystemPowerIn", 0),
        system_power_in_acc_count=fields.get("SystemPowerInAccumulatorCount", 0),
        wall_energy_estimate_uwh=fields.get("WallEnergyEstimate", 0),
        accumulated_wall_energy_uwh=fields.get("AccumulatedWallEnergyEstimate", 0),
        adapter_efficiency_loss_mw=fields.get("AdapterEfficiencyLoss", 0),
        battery_power_mw=fields.get("BatteryPower", 0),
        system_voltage_in_mv=fields.get("SystemVoltageIn", 0),
        system_current_in_ma=fields.get("SystemCurrentIn", 0),
        external_connected=ext_conn,
        raw_fields=fields,
    )


def read_apple_smart_battery() -> BatteryPowerTelemetry | None:
    """Query `ioreg -rn AppleSmartBattery` without sudo and parse `PowerTelemetryData`."""
    try:
        out = subprocess.check_output(
            ["ioreg", "-rn", "AppleSmartBattery"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        )
    except Exception:
        return None
    return parse_apple_smart_battery_ioreg(out, timestamp_s=time.monotonic())


def compute_battery_delta(
    start: BatteryPowerTelemetry | None,
    end: BatteryPowerTelemetry | None,
) -> dict[str, Any]:
    """Compute system-level power and energy delta between two `AppleSmartBattery` snapshots."""
    if start is None or end is None:
        return {
            "available": False,
            "smc_updated": False,
            "avg_system_w": 0.0,
            "total_system_joules": 0.0,
            "avg_wall_w": 0.0,
        }
    dt = max(end.timestamp_s - start.timestamp_s, 1e-6)
    d_cnt = end.system_load_acc_count - start.system_load_acc_count
    d_energy_j = (end.accumulated_system_energy_uwh - start.accumulated_system_energy_uwh) * UWH_TO_JOULES
    d_load_j = (end.accumulated_system_load_mws - start.accumulated_system_load_mws) * MW_TO_WATTS
    d_wall_j = (end.accumulated_wall_energy_uwh - start.accumulated_wall_energy_uwh) * UWH_TO_JOULES

    if d_cnt > 0 and (d_energy_j > 0.0 or d_load_j > 0.0):
        # Exact SMC hardware counter delta over `d_cnt` 1-second hardware ticks
        avg_sys_w = (d_load_j / float(d_cnt)) if d_load_j > 0.0 else (d_energy_j / float(d_cnt))
        total_j = avg_sys_w * dt
        avg_wall_w = (d_wall_j / float(d_cnt)) if d_wall_j > 0.0 else avg_sys_w
        smc_updated = True
    else:
        # Window shorter than SMC IOKit flush cadence: trapezoidal average of instantaneous rails
        avg_sys_w = 0.5 * (start.system_load_w + end.system_load_w)
        if avg_sys_w <= 0.0:
            avg_sys_w = 0.5 * (start.system_power_in_w + end.system_power_in_w)
        total_j = avg_sys_w * dt
        avg_wall_w = 0.5 * (start.system_power_in_w + end.system_power_in_w)
        smc_updated = False

    return {
        "available": True,
        "smc_updated": smc_updated,
        "smc_tick_delta": int(d_cnt),
        "avg_system_w": round(avg_sys_w, 3),
        "total_system_joules": round(total_j, 4),
        "avg_wall_w": round(avg_wall_w, 3),
        "start_load_w": round(start.system_load_w, 3),
        "end_load_w": round(end.system_load_w, 3),
    }


# ---------------------------------------------------------------------------
# Non-sudo `libIOReport.dylib` Sub-Second SoC Energy Model Probe
# ---------------------------------------------------------------------------


def unit_scale_to_joules(unit_label: str) -> float:
    """Convert an IOReport energy unit label (`nJ`, `uJ`, `mJ`, `J`) to Joules multiplier."""
    u = unit_label.strip().lower()
    if u == "nj":
        return 1e-9
    if u in ("uj", "µj"):
        return 1e-6
    if u == "mj":
        return 1e-3
    if u == "j":
        return 1.0
    return 0.0


@dataclass
class IOReportRailDelta:
    """Non-overlapping SoC energy rail breakdown from `IOReport` `Energy Model`."""

    duration_s: float
    gpu_j: float = 0.0
    cpu_j: float = 0.0
    ane_j: float = 0.0
    dram_j: float = 0.0
    mem_ctrl_j: float = 0.0  # AMCC + DCS
    fabric_j: float = 0.0  # AFR + FAB
    other_soc_j: float = 0.0  # ISP + AVE + MSR + DISP + DISPEXT
    raw_rails_j: dict[str, float] = field(default_factory=dict)

    @property
    def memory_subsystem_j(self) -> float:
        return self.dram_j + self.mem_ctrl_j

    @property
    def soc_total_j(self) -> float:
        return (
            self.gpu_j
            + self.cpu_j
            + self.ane_j
            + self.dram_j
            + self.mem_ctrl_j
            + self.fabric_j
            + self.other_soc_j
        )

    @property
    def soc_total_w(self) -> float:
        return self.soc_total_j / max(self.duration_s, 1e-6)

    @property
    def gpu_w(self) -> float:
        return self.gpu_j / max(self.duration_s, 1e-6)

    @property
    def cpu_w(self) -> float:
        return self.cpu_j / max(self.duration_s, 1e-6)

    @property
    def memory_subsystem_w(self) -> float:
        return self.memory_subsystem_j / max(self.duration_s, 1e-6)

    @property
    def fabric_w(self) -> float:
        return self.fabric_j / max(self.duration_s, 1e-6)

    def to_dict(self) -> dict[str, Any]:
        return {
            "duration_s": round(self.duration_s, 4),
            "soc_total_j": round(self.soc_total_j, 4),
            "soc_total_w": round(self.soc_total_w, 3),
            "gpu_j": round(self.gpu_j, 4),
            "gpu_w": round(self.gpu_w, 3),
            "cpu_j": round(self.cpu_j, 4),
            "cpu_w": round(self.cpu_w, 3),
            "ane_j": round(self.ane_j, 4),
            "dram_j": round(self.dram_j, 4),
            "mem_ctrl_j": round(self.mem_ctrl_j, 4),
            "memory_subsystem_j": round(self.memory_subsystem_j, 4),
            "memory_subsystem_w": round(self.memory_subsystem_w, 3),
            "fabric_j": round(self.fabric_j, 4),
            "fabric_w": round(self.fabric_w, 3),
            "other_soc_j": round(self.other_soc_j, 4),
        }


def aggregate_ioreport_channels(
    channels: dict[str, tuple[int, str]],
    duration_s: float,
) -> IOReportRailDelta:
    """Aggregate raw `{channel_name: (integer_value, unit_label)}` into non-overlapping SoC rails."""
    rails_j: dict[str, float] = {}
    for name, (val, unit) in channels.items():
        scale = unit_scale_to_joules(unit)
        if scale > 0.0 and val >= 0:
            rails_j[name] = float(val) * scale

    # Prefer nanojoule `GPU Energy` over millisecond `GPU` when both exist (never double-count!)
    gpu_j = rails_j.get("GPU Energy", rails_j.get("GPU", 0.0))
    cpu_j = rails_j.get("CPU Energy", 0.0)
    if cpu_j == 0.0:
        cpu_j = sum(
            rails_j.get(k, 0.0) for k in ("MCPU0", "MCPU1", "ECPU", "PCPU", "ECPU0", "PCPU0", "PCPU1")
        )
    ane_j = rails_j.get("ANE", rails_j.get("ANE0", 0.0))
    dram_j = rails_j.get("DRAM", 0.0)
    mem_ctrl_j = rails_j.get("AMCC", 0.0) + rails_j.get("DCS", 0.0)
    fabric_j = rails_j.get("AFR", 0.0) + rails_j.get("FAB", 0.0)
    other_j = sum(rails_j.get(k, 0.0) for k in ("ISP", "AVE", "MSR", "DISP", "DISPEXT"))

    return IOReportRailDelta(
        duration_s=max(duration_s, 1e-6),
        gpu_j=gpu_j,
        cpu_j=cpu_j,
        ane_j=ane_j,
        dram_j=dram_j,
        mem_ctrl_j=mem_ctrl_j,
        fabric_j=fabric_j,
        other_soc_j=other_j,
        raw_rails_j={
            k: round(v, 6)
            for k, v in rails_j.items()
            if k in (
                "CPU Energy",
                "GPU Energy",
                "GPU",
                "ANE",
                "DRAM",
                "AMCC",
                "DCS",
                "AFR",
                "FAB",
                "ISP",
                "AVE",
                "MSR",
                "DISP",
                "DISPEXT",
            )
        },
    )


class IOReportEnergyProbe:
    """Zero-privilege macOS `libIOReport.dylib` Energy Model probe (sub-second, nJ GPU precision)."""

    _K_UTF8 = 0x08000100

    def __init__(self) -> None:
        self.available = False
        self._cf: Any = None
        self._ior: Any = None
        self._sub: Any = None
        self._sub_chans: Any = None
        self._arr_key: Any = None
        self._init_native()

    def _init_native(self) -> None:
        try:
            cf = ctypes.CDLL(
                "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
            )
            ior = ctypes.CDLL("/usr/lib/libIOReport.dylib")

            cf.CFStringCreateWithCString.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_uint32,
            ]
            cf.CFStringCreateWithCString.restype = ctypes.c_void_p
            cf.CFStringGetCString.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_long,
                ctypes.c_uint32,
            ]
            cf.CFStringGetCString.restype = ctypes.c_bool
            cf.CFDictionaryGetValue.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            cf.CFDictionaryGetValue.restype = ctypes.c_void_p
            cf.CFArrayGetCount.argtypes = [ctypes.c_void_p]
            cf.CFArrayGetCount.restype = ctypes.c_long
            cf.CFArrayGetValueAtIndex.argtypes = [ctypes.c_void_p, ctypes.c_long]
            cf.CFArrayGetValueAtIndex.restype = ctypes.c_void_p
            cf.CFRelease.argtypes = [ctypes.c_void_p]

            ior.IOReportCopyChannelsInGroup.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_uint64,
            ]
            ior.IOReportCopyChannelsInGroup.restype = ctypes.c_void_p
            ior.IOReportCreateSubscription.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_uint64,
                ctypes.c_void_p,
            ]
            ior.IOReportCreateSubscription.restype = ctypes.c_void_p
            ior.IOReportCreateSamples.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            ior.IOReportCreateSamples.restype = ctypes.c_void_p
            ior.IOReportCreateSamplesDelta.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            ior.IOReportCreateSamplesDelta.restype = ctypes.c_void_p
            ior.IOReportChannelGetChannelName.argtypes = [ctypes.c_void_p]
            ior.IOReportChannelGetChannelName.restype = ctypes.c_void_p
            ior.IOReportChannelGetUnitLabel.argtypes = [ctypes.c_void_p]
            ior.IOReportChannelGetUnitLabel.restype = ctypes.c_void_p
            ior.IOReportSimpleGetIntegerValue.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            ior.IOReportSimpleGetIntegerValue.restype = ctypes.c_int64

            grp = cf.CFStringCreateWithCString(None, b"Energy Model", self._K_UTF8)
            chans = ior.IOReportCopyChannelsInGroup(grp, None, 0, 0, 0)
            cf.CFRelease(grp)
            if not chans:
                return

            sub_c = ctypes.c_void_p()
            sub = ior.IOReportCreateSubscription(None, chans, ctypes.byref(sub_c), 0, None)
            cf.CFRelease(chans)
            if not sub or not sub_c.value:
                if sub:
                    cf.CFRelease(sub)
                if sub_c.value:
                    cf.CFRelease(sub_c.value)
                return

            self._cf = cf
            self._ior = ior
            self._sub = sub
            self._sub_chans = sub_c.value
            self._arr_key = cf.CFStringCreateWithCString(
                None, b"IOReportChannels", self._K_UTF8
            )
            self.available = True
        except Exception:
            self.available = False

    def _pystr(self, ref: Any) -> str:
        if not ref:
            return ""
        buf = ctypes.create_string_buffer(256)
        if self._cf.CFStringGetCString(ref, buf, 256, self._K_UTF8):
            return buf.value.decode("utf-8", errors="replace")
        return ""

    def snapshot(self) -> tuple[float, Any] | None:
        if not self.available:
            return None
        s = self._ior.IOReportCreateSamples(self._sub, self._sub_chans, None)
        if not s:
            return None
        return time.perf_counter(), s

    def release_snapshot(self, snap: tuple[float, Any] | None) -> None:
        if snap is not None and snap[1] and self._cf is not None:
            self._cf.CFRelease(snap[1])

    def delta(
        self,
        start_snap: tuple[float, Any] | None,
        end_snap: tuple[float, Any] | None,
    ) -> IOReportRailDelta | None:
        if not self.available or start_snap is None or end_snap is None:
            return None
        t0, s0 = start_snap
        t1, s1 = end_snap
        dt = max(t1 - t0, 1e-6)
        d_ref = self._ior.IOReportCreateSamplesDelta(s0, s1, None)
        if not d_ref:
            return None
        try:
            arr = self._cf.CFDictionaryGetValue(d_ref, self._arr_key)
            n = self._cf.CFArrayGetCount(arr) if arr else 0
            channels: dict[str, tuple[int, str]] = {}
            for i in range(n):
                item = self._cf.CFArrayGetValueAtIndex(arr, i)
                name = self._pystr(self._ior.IOReportChannelGetChannelName(item))
                if not name or "DTL" in name or "_SRAM" in name:
                    continue
                unit = self._pystr(self._ior.IOReportChannelGetUnitLabel(item))
                val = int(self._ior.IOReportSimpleGetIntegerValue(item, 0))
                channels[name] = (val, unit)
            return aggregate_ioreport_channels(channels, dt)
        finally:
            self._cf.CFRelease(d_ref)

    def close(self) -> None:
        if self._cf is not None:
            if self._arr_key:
                self._cf.CFRelease(self._arr_key)
                self._arr_key = None
            if self._sub_chans:
                self._cf.CFRelease(self._sub_chans)
                self._sub_chans = None
            if self._sub:
                self._cf.CFRelease(self._sub)
                self._sub = None
        self.available = False


# ---------------------------------------------------------------------------
# Unified Energy Baseline, Measurement Result & Context Manager
# ---------------------------------------------------------------------------


@dataclass
class EnergyBaseline:
    """Measured idle baseline power before benchmarking."""

    duration_s: float
    idle_soc_w: float
    idle_gpu_w: float
    idle_memory_w: float
    idle_cpu_w: float
    idle_system_w: float
    source: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "duration_s": round(self.duration_s, 3),
            "idle_soc_w": round(self.idle_soc_w, 3),
            "idle_gpu_w": round(self.idle_gpu_w, 3),
            "idle_memory_w": round(self.idle_memory_w, 3),
            "idle_cpu_w": round(self.idle_cpu_w, 3),
            "idle_system_w": round(self.idle_system_w, 3),
            "source": self.source,
        }


@dataclass
class EnergyReport:
    """Complete power & energy-efficiency report for a benchmark window."""

    duration_s: float
    tokens: int
    primary_source: str
    baseline_idle_w: float
    active_w: float
    net_delta_w: float
    total_joules: float
    net_joules: float
    joules_per_token: float
    net_joules_per_token: float
    tokens_per_joule: float
    net_tokens_per_joule: float
    gpu_w: float = 0.0
    memory_subsystem_w: float = 0.0
    dram_w: float = 0.0
    cpu_w: float = 0.0
    fabric_w: float = 0.0
    gpu_joules_per_token: float = 0.0
    memory_joules_per_token: float = 0.0
    battery_telemetry: dict[str, Any] = field(default_factory=dict)
    ioreport_rails: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "duration_s": round(self.duration_s, 4),
            "tokens": self.tokens,
            "primary_source": self.primary_source,
            "baseline_idle_w": round(self.baseline_idle_w, 3),
            "active_w": round(self.active_w, 3),
            "net_delta_w": round(self.net_delta_w, 3),
            "total_joules": round(self.total_joules, 4),
            "net_joules": round(self.net_joules, 4),
            "joules_per_token": round(self.joules_per_token, 5),
            "net_joules_per_token": round(self.net_joules_per_token, 5),
            "tokens_per_joule": round(self.tokens_per_joule, 3),
            "net_tokens_per_joule": round(self.net_tokens_per_joule, 3),
            "gpu_w": round(self.gpu_w, 3),
            "memory_subsystem_w": round(self.memory_subsystem_w, 3),
            "dram_w": round(self.dram_w, 3),
            "cpu_w": round(self.cpu_w, 3),
            "fabric_w": round(self.fabric_w, 3),
            "gpu_joules_per_token": round(self.gpu_joules_per_token, 5),
            "memory_joules_per_token": round(self.memory_joules_per_token, 5),
            "battery_telemetry": self.battery_telemetry,
            "ioreport_rails": self.ioreport_rails,
        }


class EnergySampler:
    """Reusable macOS energy sampler combining `IOReport` (sub-second SoC) and `AppleSmartBattery`."""

    def __init__(self, *, use_ioreport: bool = True, use_battery: bool = True) -> None:
        self.use_battery = bool(use_battery)
        self._ioreport = IOReportEnergyProbe() if use_ioreport else None
        self.baseline: EnergyBaseline | None = None

    @property
    def ioreport_available(self) -> bool:
        return bool(self._ioreport is not None and self._ioreport.available)

    def calibrate_idle(self, duration_s: float = 1.5) -> EnergyBaseline:
        """Sample quiescent baseline power across both `IOReport` and `AppleSmartBattery`."""
        b0 = read_apple_smart_battery() if self.use_battery else None
        s0 = self._ioreport.snapshot() if self.ioreport_available else None
        t0 = time.perf_counter()
        time.sleep(max(0.1, float(duration_s)))
        dt = max(time.perf_counter() - t0, 1e-6)
        s1 = self._ioreport.snapshot() if self.ioreport_available else None
        b1 = read_apple_smart_battery() if self.use_battery else None

        rail = self._ioreport.delta(s0, s1) if (self._ioreport and s0 and s1) else None
        if self._ioreport:
            self._ioreport.release_snapshot(s0)
            self._ioreport.release_snapshot(s1)

        batt_delta = compute_battery_delta(b0, b1)
        idle_sys_w = float(batt_delta.get("avg_system_w", 0.0))

        if rail is not None and rail.soc_total_w > 0.0:
            base = EnergyBaseline(
                duration_s=dt,
                idle_soc_w=rail.soc_total_w,
                idle_gpu_w=rail.gpu_w,
                idle_memory_w=rail.memory_subsystem_w,
                idle_cpu_w=rail.cpu_w,
                idle_system_w=idle_sys_w,
                source="ioreport+applesmartbattery" if batt_delta["available"] else "ioreport",
            )
        else:
            base = EnergyBaseline(
                duration_s=dt,
                idle_soc_w=idle_sys_w,
                idle_gpu_w=0.0,
                idle_memory_w=0.0,
                idle_cpu_w=0.0,
                idle_system_w=idle_sys_w,
                source="applesmartbattery" if batt_delta["available"] else "unavailable",
            )
        self.baseline = base
        return base

    @contextmanager
    def measure(
        self,
        *,
        tokens: int = 0,
        baseline: EnergyBaseline | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Context manager that populates `result["report"]` (`EnergyReport`) on exit.

        Callers can update `result["tokens"]` inside the `with` block if token count is
        determined dynamically during generation.
        """
        ctx: dict[str, Any] = {"tokens": int(tokens), "report": None}
        eff_base = baseline if baseline is not None else self.baseline

        b0 = read_apple_smart_battery() if self.use_battery else None
        s0 = self._ioreport.snapshot() if self.ioreport_available else None
        t0 = time.perf_counter()
        try:
            yield ctx
        finally:
            dt = max(time.perf_counter() - t0, 1e-6)
            s1 = self._ioreport.snapshot() if self.ioreport_available else None
            b1 = read_apple_smart_battery() if self.use_battery else None

            rail = self._ioreport.delta(s0, s1) if (self._ioreport and s0 and s1) else None
            if self._ioreport:
                self._ioreport.release_snapshot(s0)
                self._ioreport.release_snapshot(s1)

            batt_delta = compute_battery_delta(b0, b1)
            toks = max(0, int(ctx.get("tokens", 0)))

            if rail is not None and rail.soc_total_j > 0.0:
                source = "ioreport_soc"
                active_w = rail.soc_total_w
                total_j = rail.soc_total_j
                idle_w = eff_base.idle_soc_w if eff_base is not None else 0.0
                gpu_w = rail.gpu_w
                mem_w = rail.memory_subsystem_w
                dram_w = rail.dram_j / max(rail.duration_s, 1e-6)
                cpu_w = rail.cpu_w
                fab_w = rail.fabric_w
                gpu_j = rail.gpu_j
                mem_j = rail.memory_subsystem_j
                rail_dict = rail.to_dict()
            elif batt_delta["available"]:
                source = "applesmartbattery"
                active_w = float(batt_delta["avg_system_w"])
                total_j = float(batt_delta["total_system_joules"])
                idle_w = eff_base.idle_system_w if eff_base is not None else 0.0
                gpu_w = mem_w = dram_w = cpu_w = fab_w = 0.0
                gpu_j = mem_j = 0.0
                rail_dict = None
            else:
                source = "unavailable"
                active_w = total_j = idle_w = 0.0
                gpu_w = mem_w = dram_w = cpu_w = fab_w = 0.0
                gpu_j = mem_j = 0.0
                rail_dict = None

            net_w = max(0.0, active_w - idle_w)
            net_j = net_w * dt
            j_per_tok = (total_j / toks) if toks > 0 else 0.0
            net_j_per_tok = (net_j / toks) if toks > 0 else 0.0
            tok_per_j = (toks / total_j) if total_j > 1e-9 else 0.0
            net_tok_per_j = (toks / net_j) if net_j > 1e-9 else 0.0
            gpu_j_per_tok = (gpu_j / toks) if toks > 0 else 0.0
            mem_j_per_tok = (mem_j / toks) if toks > 0 else 0.0

            ctx["report"] = EnergyReport(
                duration_s=dt,
                tokens=toks,
                primary_source=source,
                baseline_idle_w=idle_w,
                active_w=active_w,
                net_delta_w=net_w,
                total_joules=total_j,
                net_joules=net_j,
                joules_per_token=j_per_tok,
                net_joules_per_token=net_j_per_tok,
                tokens_per_joule=tok_per_j,
                net_tokens_per_joule=net_tok_per_j,
                gpu_w=gpu_w,
                memory_subsystem_w=mem_w,
                dram_w=dram_w,
                cpu_w=cpu_w,
                fabric_w=fab_w,
                gpu_joules_per_token=gpu_j_per_tok,
                memory_joules_per_token=mem_j_per_tok,
                battery_telemetry=batt_delta,
                ioreport_rails=rail_dict,
            )

    def close(self) -> None:
        if self._ioreport is not None:
            self._ioreport.close()


__all__ = [
    "BatteryPowerTelemetry",
    "EnergyBaseline",
    "EnergyReport",
    "EnergySampler",
    "IOReportEnergyProbe",
    "IOReportRailDelta",
    "UWH_TO_JOULES",
    "aggregate_ioreport_channels",
    "compute_battery_delta",
    "parse_apple_smart_battery_ioreg",
    "read_apple_smart_battery",
    "unit_scale_to_joules",
]
