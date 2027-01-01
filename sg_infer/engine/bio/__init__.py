"""Bio-inspired first-principles inference & harness breakthroughs for Apple Silicon M5 Pro.

Implements three neuroscience- and classic-CS-grounded mechanisms:
1. V1 Lateral-Inhibition Predict-Before-Fetch + Lossless Self-Speculative Decoding
   (`lateral_inhibition.py`):
   - Custom row-sparse and column-sparse 4-bit Metal 4 GEMV kernels (`metal_row_sparse_q4_gemv`,
     `metal_row_sparse_q4_swiglu`, `metal_col_sparse_q4_gemv`).
   - Zero-backprop L2-resident low-rank gate (`LateralInhibitionGate`) via closed-form
     reduced-rank ridge regression.
   - Zero-extra-RAM lossless self-speculative decoder (`LateralInhibitionSelfSpeculator`).
2. Cerebellar Motor Chunking (Sequitur / LZ78) + Predictive-Surprise System-1/System-2 Router
   (`predictive_surprise.py`):
   - Persistent online hierarchical macro-token drafter (`CerebellarChunkDrafter`, JSON < 1 MB,
     < 50 us CPU lookup, Turn-1 ready).
   - GPU token-level Shannon entropy & probability margin router (`SurpriseSystem12Controller`)
     and fork-only System-2 escalation (`ForkOnlySystem2Escalator`).
3. Hippocampal Sharp-Wave Engram KV Compaction (`hippocampal_engram.py`):
   - Three-zone KV cache (`HippocampalEngramKVCache`: perceptual BOS anchors, prefrontal exact
     working memory window, bounded hippocampal episodic engram store scored by attention mass,
     key/value novelty, and predictive-surprise spike with local synaptic-tagging pooling).
"""

from __future__ import annotations

from sg_infer.engine.bio.hippocampal_engram import (
    EngramStats,
    HippocampalEngramKVCache,
    RandomEvictionKVCache,
    RecencyOnlyKVCache,
    engram_attention_observer,
    make_hippocampal_cache,
)
from sg_infer.engine.bio.lateral_inhibition import (
    LateralInhibitionCalibrationResult,
    LateralInhibitionGate,
    LateralInhibitionMLP,
    LateralInhibitionSelfSpeculator,
    SelfSpecResult,
    calibrate_lateral_inhibition_gate,
    calibrate_model_lateral_inhibition,
    install_lateral_inhibition,
    metal_col_sparse_q4_gemv,
    metal_row_sparse_q4_gemv,
    metal_row_sparse_q4_swiglu,
    metal_sparse_q4_mlp,
    metal_wta_topk_select,
    repack_down_proj_col_major,
    set_lateral_inhibition_mode,
)
from sg_infer.engine.bio.predictive_surprise import (
    CerebellarChunkDrafter,
    ForkEscalationResult,
    ForkOnlySystem2Escalator,
    LZ78PhraseTree,
    SequiturGrammar,
    SurpriseMetrics,
    SurpriseSystem12Controller,
)

__all__ = [
    # Mechanism 1: V1 Lateral Inhibition
    "LateralInhibitionCalibrationResult",
    "LateralInhibitionGate",
    "LateralInhibitionMLP",
    "LateralInhibitionSelfSpeculator",
    "SelfSpecResult",
    "calibrate_lateral_inhibition_gate",
    "calibrate_model_lateral_inhibition",
    "install_lateral_inhibition",
    "metal_col_sparse_q4_gemv",
    "metal_row_sparse_q4_gemv",
    "metal_row_sparse_q4_swiglu",
    "metal_sparse_q4_mlp",
    "metal_wta_topk_select",
    "repack_down_proj_col_major",
    "set_lateral_inhibition_mode",
    # Mechanism 2: Cerebellar Motor Chunking + Predictive Surprise System-1/2
    "CerebellarChunkDrafter",
    "ForkEscalationResult",
    "ForkOnlySystem2Escalator",
    "LZ78PhraseTree",
    "SequiturGrammar",
    "SurpriseMetrics",
    "SurpriseSystem12Controller",
    # Mechanism 3: Hippocampal Sharp-Wave Engram KV Compaction
    "EngramStats",
    "HippocampalEngramKVCache",
    "RandomEvictionKVCache",
    "RecencyOnlyKVCache",
    "engram_attention_observer",
    "make_hippocampal_cache",
]
