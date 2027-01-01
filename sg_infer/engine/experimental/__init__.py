"""Experimental heterogeneous Apple Silicon accelerators (ANE micro-drafter, etc.)."""

from __future__ import annotations

from sg_infer.engine.experimental.ane_drafter import (
    ANE_TOTAL_SRAM_BYTES,
    MAX_ANE_SRAM_BYTES,
    ANEMicroDrafter,
    ANEMicroDrafterConfig,
    ANEProbeResult,
    ANESRAMBudgetError,
    DraftHandle,
    probe_ane_availability,
)

__all__ = [
    "ANE_TOTAL_SRAM_BYTES",
    "MAX_ANE_SRAM_BYTES",
    "ANEMicroDrafter",
    "ANEMicroDrafterConfig",
    "ANEProbeResult",
    "ANESRAMBudgetError",
    "DraftHandle",
    "probe_ane_availability",
]
