"""Workload-aware model optimizers, fused decoders, and hidden-state capture wrappers."""

from sg_infer.engine.models.dual_path import (
    DualPathQuantLinear,
    can_fuse_linears,
    concat_linear_layers,
    upgrade_model_dual_path,
)
from sg_infer.engine.models.generic_fast import (
    FusedGeGLUMLP,
    FusedQKVAttention,
    FusedSwiGLUMLP,
    HiddenStateTapModel,
    optimize_generic_decoder,
)
from sg_infer.engine.models.muse_glimmer_fast import (
    FastMuseGlimmerAttention,
    FastMuseGlimmerDecoderLayer,
    FastMuseGlimmerMLP,
    FastMuseGlimmerModel,
    optimize_muse_glimmer,
)

__all__ = [
    "DualPathQuantLinear",
    "FastMuseGlimmerAttention",
    "FastMuseGlimmerDecoderLayer",
    "FastMuseGlimmerMLP",
    "FastMuseGlimmerModel",
    "FusedGeGLUMLP",
    "FusedQKVAttention",
    "FusedSwiGLUMLP",
    "HiddenStateTapModel",
    "can_fuse_linears",
    "concat_linear_layers",
    "optimize_generic_decoder",
    "optimize_muse_glimmer",
    "upgrade_model_dual_path",
]
