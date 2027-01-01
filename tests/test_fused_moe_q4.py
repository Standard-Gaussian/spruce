"""Comprehensive unit & parity tests for Fused 4-Bit MoE Metal 4 kernels (`fused_moe_q4.py`)."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx_lm.models.switch_layers import SwiGLU, SwitchGLU

from sg_infer.engine.kernels.fused_moe_q4 import (
    FusedMoEBlock,
    convert_switch_glu_to_fused_moe,
    metal_fused_topk_router,
    metal_moe_build_expert_buckets,
    metal_moe_gather_qmm_down_reduce,
    metal_moe_gather_qmm_glu,
    metal_moe_grouped_down_reduce,
    metal_moe_grouped_qmm_glu,
)


def _geglu_act(up: mx.array, gate: mx.array) -> mx.array:
    return nn.gelu_approx(gate) * up


def _reference_router(
    x: mx.array,
    w_router: mx.array,
    top_k: int,
    *,
    softmax_mode: str = "post_topk",
    norm_topk_prob: bool = True,
    norm_w: mx.array | None = None,
    norm_eps: float = 1e-6,
    per_expert_scale: mx.array | None = None,
) -> tuple[mx.array, mx.array]:
    xf = x.astype(mx.float32)
    if norm_w is not None:
        rms = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + norm_eps)
        xf = xf * rms * norm_w.astype(mx.float32)
    logits = xf @ w_router.astype(mx.float32).T
    order = mx.argsort(-logits, axis=-1)[..., :top_k]
    top_logits = mx.take_along_axis(logits, order, axis=-1)
    if softmax_mode == "post_topk":
        wts = mx.softmax(top_logits, axis=-1)
    else:
        all_probs = mx.softmax(logits, axis=-1)
        wts = mx.take_along_axis(all_probs, order, axis=-1)
        if norm_topk_prob:
            wts = wts / mx.sum(wts, axis=-1, keepdims=True)
    if per_expert_scale is not None:
        wts = wts * per_expert_scale.astype(mx.float32)[order]
    return order.astype(mx.uint32), wts.astype(x.dtype)


def _make_q4_switch_glu(
    in_dims: int,
    hidden_dims: int,
    num_experts: int,
    *,
    group_size: int = 64,
    activation: str = "swiglu",
    dtype: mx.Dtype = mx.float16,
) -> SwitchGLU:
    act = _geglu_act if activation == "geglu" else SwiGLU()
    sm = SwitchGLU(in_dims, hidden_dims, num_experts, activation=act, bias=False)
    for proj in (sm.gate_proj, sm.up_proj, sm.down_proj):
        proj.weight = (mx.random.normal(proj.weight.shape) * 0.04).astype(dtype)
    mx.eval(sm.parameters())
    nn.quantize(sm, group_size=group_size, bits=4, mode="affine")
    mx.eval(sm.parameters())
    return sm


def _reference_moe_full(
    x: mx.array,
    switch_mlp: SwitchGLU,
    expert_ids: mx.array,
    expert_weights: mx.array,
    shared_residual: mx.array | None = None,
) -> mx.array:
    y_unred = switch_mlp(x, expert_ids)  # [..., K, D]
    y = mx.sum(y_unred.astype(mx.float32) * expert_weights.astype(mx.float32)[..., None], axis=-2).astype(
        x.dtype
    )
    if shared_residual is not None:
        y = y + shared_residual
    return y


@pytest.mark.parametrize("softmax_mode", ["post_topk", "pre_topk"])
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("m_toks", [1, 4, 16])
def test_metal_fused_topk_router_exact_parity(softmax_mode: str, dtype: mx.Dtype, m_toks: int) -> None:
    mx.random.seed(17 + m_toks)
    E, D, K = 128, 256, 8
    x = (mx.random.normal((1, m_toks, D)) * 0.5).astype(dtype)
    w_r = (mx.random.normal((E, D)) * 0.2).astype(dtype)
    norm_w = (mx.ones((D,)) + 0.05 * mx.random.normal((D,))).astype(dtype)
    escale = (mx.ones((E,)) + 0.1 * mx.random.normal((E,))).astype(dtype)
    mx.eval(x, w_r, norm_w, escale)

    ids, wts = metal_fused_topk_router(
        x,
        w_r,
        top_k=K,
        softmax_mode=softmax_mode,
        norm_topk_prob=True,
        norm_w=norm_w,
        per_expert_scale=escale,
    )
    ref_ids, ref_wts = _reference_router(
        x,
        w_r,
        K,
        softmax_mode=softmax_mode,
        norm_topk_prob=True,
        norm_w=norm_w,
        per_expert_scale=escale,
    )
    mx.eval(ids, wts, ref_ids, ref_wts)

    assert ids.shape == (1, m_toks, K)
    assert wts.shape == (1, m_toks, K)
    assert mx.array_equal(ids, ref_ids).item()
    max_err = float(mx.max(mx.abs(wts.astype(mx.float32) - ref_wts.astype(mx.float32))).item())
    assert max_err < (3e-3 if dtype == mx.float16 else 1.5e-2), f"Router weight diff={max_err}"


@pytest.mark.parametrize("activation", ["swiglu", "geglu"])
@pytest.mark.parametrize("group_size", [64, 128])
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("m_toks", [1, 4, 8, 16])
def test_fused_moe_block_matches_switch_glu(
    activation: str,
    group_size: int,
    dtype: mx.Dtype,
    m_toks: int,
) -> None:
    mx.random.seed(42 + m_toks)
    E, K, D, H = 32, 4, 256, 256
    sm = _make_q4_switch_glu(D, H, E, group_size=group_size, activation=activation, dtype=dtype)
    w_r = (mx.random.normal((E, D)) * 0.25).astype(dtype)
    x = (mx.random.normal((1, m_toks, D)) * 0.5).astype(dtype)
    shared = (mx.random.normal((1, m_toks, D)) * 0.2).astype(dtype)
    mx.eval(w_r, x, shared)

    fused = convert_switch_glu_to_fused_moe(
        sm,
        activation=activation,
        top_k=K,
        router_weight=w_r,
        dispatch_mode="auto",
    )
    assert isinstance(fused, FusedMoEBlock)

    ids, wts = fused.route(x)
    y_ref = _reference_moe_full(x, sm, ids, wts, shared_residual=shared)
    y_auto = fused(x, ids, wts, shared_residual=shared)
    y_ungrp = fused(x, ids, wts, shared_residual=shared, dispatch_mode="ungrouped")
    y_grp = fused(x, ids, wts, shared_residual=shared, dispatch_mode="grouped")
    y_end2end = fused(x, shared_residual=shared)
    mx.eval(y_ref, y_auto, y_ungrp, y_grp, y_end2end)

    tol = 2.5e-2 if dtype == mx.float16 else 8e-2
    for name, out in [("auto", y_auto), ("ungrouped", y_ungrp), ("grouped", y_grp), ("e2e", y_end2end)]:
        assert out.shape == x.shape
        assert out.dtype == dtype
        err = float(mx.max(mx.abs(out.astype(mx.float32) - y_ref.astype(mx.float32))).item())
        assert err < tol, f"{name} ({activation}, gs={group_size}, {dtype}, M={m_toks}) max_err={err:.5f}"


def test_expert_bucket_index_and_grouped_primitives() -> None:
    mx.random.seed(99)
    E, K, M, D, H = 64, 8, 6, 256, 256
    sm = _make_q4_switch_glu(D, H, E, group_size=64, activation="geglu", dtype=mx.float16)
    x = (mx.random.normal((1, M, D)) * 0.4).astype(mx.float16)
    # Deliberately create overlapping expert assignments across tokens to test coalescing
    ids = mx.array([[[0, 1, 2, 3, 4, 5, 6, 7],
                     [0, 1, 8, 9, 2, 3, 10, 11],
                     [0, 2, 4, 6, 8, 10, 12, 14],
                     [1, 3, 5, 7, 9, 11, 13, 15],
                     [0, 1, 2, 3, 12, 13, 14, 15],
                     [0, 1, 2, 3, 4, 5, 6, 7]]], dtype=mx.uint32)
    wts = mx.full((1, M, K), 1.0 / K, dtype=mx.float16)
    mx.eval(x, ids, wts)

    buckets = metal_moe_build_expert_buckets(ids, wts, num_experts=E)
    mx.eval(buckets.bucket_expert, buckets.bucket_start, buckets.bucket_count, buckets.sorted_tokens, buckets.sorted_weights)
    # Only experts 0..15 were used -> exactly 16 active expert buckets instead of 48 uncoalesced slots!
    assert int(mx.sum((buckets.bucket_count > 0).astype(mx.int32)).item()) == 16

    h_grp = metal_moe_grouped_qmm_glu(
        x, buckets,
        sm.gate_proj.weight, sm.gate_proj.scales, sm.gate_proj.biases,
        sm.up_proj.weight, sm.up_proj.scales, sm.up_proj.biases,
        group_size=64, activation="geglu",
    )
    y_grp = metal_moe_grouped_down_reduce(
        h_grp, buckets,
        sm.down_proj.weight, sm.down_proj.scales, sm.down_proj.biases,
        group_size=64,
    )
    h_un = metal_moe_gather_qmm_glu(
        x, ids,
        sm.gate_proj.weight, sm.gate_proj.scales, sm.gate_proj.biases,
        sm.up_proj.weight, sm.up_proj.scales, sm.up_proj.biases,
        group_size=64, activation="geglu",
    )
    y_un = metal_moe_gather_qmm_down_reduce(
        h_un, ids, wts,
        sm.down_proj.weight, sm.down_proj.scales, sm.down_proj.biases,
        group_size=64,
    )
    y_ref = _reference_moe_full(x, sm, ids, wts)
    mx.eval(y_grp, y_un, y_ref)

    err_grp = float(mx.max(mx.abs(y_grp.astype(mx.float32) - y_ref.astype(mx.float32))).item())
    err_un = float(mx.max(mx.abs(y_un.astype(mx.float32) - y_ref.astype(mx.float32))).item())
    assert err_grp < 2.5e-2
    assert err_un < 2.5e-2


def test_switch_glu_unreduced_compat_and_validation() -> None:
    mx.random.seed(7)
    sm = _make_q4_switch_glu(128, 128, 16, group_size=64, activation="swiglu", dtype=mx.float16)
    fused = convert_switch_glu_to_fused_moe(sm, top_k=4)
    x = mx.random.normal((1, 2, 128)).astype(mx.float16)
    ids = mx.array([[[0, 1, 2, 3], [4, 5, 6, 7]]], dtype=mx.uint32)
    y_unred = fused(x, ids)
    y_ref = sm(x, ids)
    mx.eval(y_unred, y_ref)
    assert y_unred.shape == y_ref.shape == (1, 2, 4, 128)
    assert float(mx.max(mx.abs(y_unred.astype(mx.float32) - y_ref.astype(mx.float32))).item()) < 2e-2
