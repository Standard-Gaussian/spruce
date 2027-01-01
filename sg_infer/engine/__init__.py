"""Apple Silicon M5-native MLX/Metal inference engine components."""

from sg_infer.engine.kernels import (
    ColumnBlockSparseQuantLinear,
    calibrate_teal_thresholds,
    fused_norm_add_norm,
    fused_qk_norm_scale,
    fused_sigmoid_mul,
    fused_swiglu,
    fwht_128,
    measure_block_sparsity,
    repack_weights_column_blocks,
    teal_sparse_qgemv_4bit,
)
from sg_infer.engine.models import (
    DualPathQuantLinear,
    FastMuseGlimmerModel,
    HiddenStateTapModel,
    optimize_generic_decoder,
    optimize_muse_glimmer,
    upgrade_model_dual_path,
)

__all__ = [
    "ColumnBlockSparseQuantLinear",
    "DualPathQuantLinear",
    "FastMuseGlimmerModel",
    "HiddenStateTapModel",
    "calibrate_teal_thresholds",
    "fused_norm_add_norm",
    "fused_qk_norm_scale",
    "fused_sigmoid_mul",
    "fused_swiglu",
    "fwht_128",
    "measure_block_sparsity",
    "optimize_generic_decoder",
    "optimize_muse_glimmer",
    "repack_weights_column_blocks",
    "teal_sparse_qgemv_4bit",
    "upgrade_model_dual_path",
]
