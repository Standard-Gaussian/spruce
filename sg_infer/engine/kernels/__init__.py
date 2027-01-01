"""JIT-compiled Apple Silicon Metal kernels for MLX 0.33+."""

from sg_infer.engine.kernels.metal_ops import (
    fused_norm_add_norm,
    fused_qk_norm_scale,
    fused_sigmoid_mul,
    fused_swiglu,
    fwht_128,
)
from sg_infer.engine.kernels.sparse_qgemv import (
    ColumnBlockSparseQuantLinear,
    calibrate_teal_thresholds,
    measure_block_sparsity,
    repack_weights_column_blocks,
    teal_sparse_qgemv_4bit,
)

__all__ = [
    "ColumnBlockSparseQuantLinear",
    "calibrate_teal_thresholds",
    "fused_norm_add_norm",
    "fused_qk_norm_scale",
    "fused_sigmoid_mul",
    "fused_swiglu",
    "fwht_128",
    "measure_block_sparsity",
    "repack_weights_column_blocks",
    "teal_sparse_qgemv_4bit",
]
