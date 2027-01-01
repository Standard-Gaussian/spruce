"""Apple Silicon M5 Pro MLX-native Speculative Decoding suite.

Provides:
- Exact greedy & Leviathan stochastic verification (`SpeculativeVerifier`, `RidgeAdaptiveController`)
- Zero-weight sub-millisecond CPU suffix drafting (`SuffixPromptDrafter`)
- 1-layer shortlisted on-policy MTP / EAGLE-3 drafting (`MLXShortlistMTPDrafter`, `fit_on_policy_mtp`)
- Single-pass DFlash-2 / DSpark block-diffusion drafting (`DFlashBlockDrafter`, `DSparkMarkovHead`)
- Cascade orchestrator with optional Grammar Jump-Forward (`SpeculativeOrchestrator`)
"""

from __future__ import annotations

from sg_infer.engine.speculative.dflash import (
    DFlashBlockDrafter,
    DFlashConfig,
    DSparkMarkovHead,
    default_tap_layers,
)
from sg_infer.engine.speculative.dflash2_mlx import (
    DFlash2Config,
    DFlash2ContextKVCache,
    DFlash2DecodeResult,
    DFlash2MLX,
    DFlash2NativeSpecDecoder,
    load_dflash2_mlx,
)
from sg_infer.engine.speculative.dflash_tree_v2_mlx import (
    DFlashTreeV2Config,
    DFlashTreeV2MLX,
    DFlashTreeV2NativeSpecDecoder,
    DFlashTreeV2Result,
    DraftTree,
    ScoredCandidateNode,
    build_priority_hybrid_tree,
    load_dflash_tree_v2_mlx,
)
from sg_infer.engine.speculative.mtp_adapter import (
    MLXShortlistMTPDrafter,
    MTPConfig,
    build_vocab_shortlist,
    fit_on_policy_mtp,
)
from sg_infer.engine.speculative.orchestrator import (
    GenerationResult,
    GrammarControllerProtocol,
    SmallModelDrafter,
    SpeculativeOrchestrator,
    autoregressive_generate,
)
from sg_infer.engine.speculative.suffix_drafter import SuffixPromptDrafter
from sg_infer.engine.speculative.verifier import (
    RidgeAdaptiveController,
    SpeculativeVerifier,
    VerificationResult,
    cache_offset,
    logits_to_probs,
    make_cache_for_model,
    sample_from_probs,
    trim_cache,
)

__all__ = [
    "DFlash2Config",
    "DFlash2ContextKVCache",
    "DFlash2DecodeResult",
    "DFlash2MLX",
    "DFlash2NativeSpecDecoder",
    "DFlashBlockDrafter",
    "DFlashConfig",
    "DFlashTreeV2Config",
    "DFlashTreeV2MLX",
    "DFlashTreeV2NativeSpecDecoder",
    "DFlashTreeV2Result",
    "DSparkMarkovHead",
    "DraftTree",
    "GenerationResult",
    "GrammarControllerProtocol",
    "MLXShortlistMTPDrafter",
    "MTPConfig",
    "RidgeAdaptiveController",
    "ScoredCandidateNode",
    "SmallModelDrafter",
    "SpeculativeOrchestrator",
    "SpeculativeVerifier",
    "SuffixPromptDrafter",
    "VerificationResult",
    "autoregressive_generate",
    "build_priority_hybrid_tree",
    "build_vocab_shortlist",
    "cache_offset",
    "default_tap_layers",
    "fit_on_policy_mtp",
    "load_dflash2_mlx",
    "load_dflash_tree_v2_mlx",
    "logits_to_probs",
    "make_cache_for_model",
    "sample_from_probs",
    "trim_cache",
]
