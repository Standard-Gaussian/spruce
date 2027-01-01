"""Comprehensive unit & end-to-end parity tests for Native Metal 4 Sparse MoE (`libsg_metal.dylib`).

Covers:
  1. `moe_router_topk_dec` GPU top-k router across `post_topk`, `pre_topk` (`norm_topk_prob=True|False`),
     optional pre-RMSNorm (`router_norm_w`, `eps`), optional `per_expert_scale`, `E in {16, 64, 128}`,
     `top_k in {2, 4, 8}`, and `M in {1, 4, 6}` vs exact FP32 MLX reference (100% ID match, weight err < 2e-3).
  2. Full single-layer Sparse MoE (`moe_router_topk_dec` -> `moe_qgemv_gate_up_act` -> `moe_qgemv_down_reduce`
     and `M>=2` expert-coalesced grouped kernels) across `SwiGLU` & `GeGLU`, `group_size=64` & `128`,
     with & without parallel shared dense MLP (ungated Gemma-4 & sigmoid-gated Qwen-MoE),
     `M=1, 4, 6` vs exact MLX `SwitchGLU` reference (`max_err < 2.5e-2`).
  3. `is_native_metal_moe_layer_supported` & `is_native_metal_supported` topology gating checks
     (Gemma-4 layer, Qwen-MoE layer, `FusedMoEBlock`, negative guards).
  4. Complete 4-layer mini Sparse MoE transformer (`E=16, top_k=4`, 3:1 sliding/global hybrid
     attention + MoE + parallel shared MLP) end-to-end inside `NativeMetalEngine`:
     prefill, `decode_step`, 2-deep pipelined `generate()`, causal & tree `verify_block`,
     and O(1) `rollback_kv` — verifying 100% bit-exact greedy token parity against pure MLX!
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_lm.models import qwen3
from mlx_lm.models.base import create_causal_mask
from mlx_lm.models.gemma4_text import GeGLU
from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwiGLU, SwitchGLU

from sg_infer.engine.kernels.fused_moe_q4 import convert_switch_glu_to_fused_moe
from sg_infer.engine.native_metal import (
    NativeMetalEngine,
    is_native_metal_moe_layer_supported,
    is_native_metal_supported,
)


def _ram_safety() -> None:
    mx.set_cache_limit(512 * 1024**2)
    mx.clear_cache()


# ---------------------------------------------------------------------------
# Helpers: Exact FP32 MLX Router & SwitchGLU Reference Implementations
# ---------------------------------------------------------------------------


def _ref_router_fp32(
    x: mx.array,
    w_router: mx.array,
    *,
    top_k: int,
    softmax_mode: str,
    norm_topk_prob: bool,
    router_norm_w: mx.array | None = None,
    router_norm_eps: float = 1e-6,
    per_expert_scale: mx.array | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    xf = x.astype(mx.float16).astype(mx.float32)
    if router_norm_w is not None:
        rms = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + float(router_norm_eps))
        xf = xf * rms * router_norm_w.astype(mx.float32)
    wf = w_router.astype(mx.float16).astype(mx.float32)
    logits = np.asarray(xf @ wf.T, dtype=np.float32)  # [M, E]

    m, _ = logits.shape
    out_ids = np.empty((m, top_k), dtype=np.uint32)
    out_wts = np.empty((m, top_k), dtype=np.float32)
    pes_np = (
        np.asarray(per_expert_scale.astype(mx.float32), dtype=np.float32)
        if per_expert_scale is not None
        else None
    )

    for row in range(m):
        lg = logits[row]
        # Descending value, deterministic smaller-index tie-breaker
        order = np.lexsort((np.arange(lg.shape[0]), -lg))[:top_k]
        out_ids[row] = order.astype(np.uint32)
        max_v = float(np.max(lg))
        if softmax_mode == "pre_topk":
            exps = np.exp(lg - max_v)
            probs = exps / float(np.sum(exps))
            wts = probs[order]
            if norm_topk_prob:
                wts = wts / float(np.sum(wts))
        else:
            top_lg = lg[order]
            exps = np.exp(top_lg - float(np.max(top_lg)))
            wts = exps / float(np.sum(exps))
        if pes_np is not None:
            wts = wts * pes_np[order]
        out_wts[row] = wts.astype(np.float32)
    return out_ids, out_wts


def _make_q4_switch_glu(
    *,
    hidden_size: int,
    moe_inter: int,
    num_experts: int,
    group_size: int = 64,
    activation: str = "swiglu",
    seed: int = 42,
) -> SwitchGLU:
    mx.random.seed(seed)
    act_mod = GeGLU() if activation == "geglu" else SwiGLU()
    sw = SwitchGLU(hidden_size, moe_inter, num_experts, activation=act_mod, bias=False)
    # Replace SwitchLinear with exact 4-bit affine QuantizedSwitchLinear
    for proj_name, d_in, d_out in (
        ("gate_proj", hidden_size, moe_inter),
        ("up_proj", hidden_size, moe_inter),
        ("down_proj", moe_inter, hidden_size),
    ):
        qsl = QuantizedSwitchLinear(
            d_in, d_out, num_experts, bias=False, group_size=group_size, bits=4, mode="affine"
        )
        # Re-initialize with well-scaled random weights so outputs are O(1)
        scale = 1.0 / math.sqrt(d_in)
        w = mx.random.normal((num_experts, d_out, d_in), dtype=mx.float16) * scale
        qsl._quantize(w)
        setattr(sw, proj_name, qsl)
    mx.eval(sw.parameters())
    return sw


class _DenseMLP(nn.Module):
    def __init__(self, hidden_size: int, inter_size: int, activation: str = "swiglu") -> None:
        super().__init__()
        self.activation = activation
        self.gate_proj = nn.Linear(hidden_size, inter_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, inter_size, bias=False)
        self.down_proj = nn.Linear(inter_size, hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        g = self.gate_proj(x)
        u = self.up_proj(x)
        mid = (nn.gelu_approx(g) * u) if self.activation == "geglu" else (nn.silu(g) * u)
        return self.down_proj(mid)


class _SyntheticSparseMoEBlock(nn.Module):
    """Reference MLX Sparse MoE block matching Qwen-MoE & Gemma-4 routing + optional shared MLP."""

    def __init__(
        self,
        *,
        hidden_size: int,
        moe_inter: int,
        num_experts: int,
        top_k: int,
        group_size: int = 64,
        activation: str = "swiglu",
        softmax_mode: str = "pre_topk",
        norm_topk_prob: bool = True,
        use_router_norm: bool = False,
        use_expert_scale: bool = False,
        shared_inter: int = 0,
        gated_shared: bool = False,
        seed: int = 42,
    ) -> None:
        super().__init__()
        mx.random.seed(seed)
        self.num_experts = num_experts
        self.top_k = top_k
        self.softmax_mode = softmax_mode
        self.norm_topk_prob = norm_topk_prob
        self.router_norm_eps = 1e-6

        self.gate = nn.Linear(hidden_size, num_experts, bias=False)
        # Keep router logits O(1) (matching trained routers; avoids random 1e-4 top-k ties)
        w_scale = 2.0 if use_router_norm else (1.5 / math.sqrt(hidden_size))
        self.gate.weight = (
            mx.random.normal((num_experts, hidden_size), dtype=mx.float16) * w_scale
        )
        self.switch_mlp = _make_q4_switch_glu(
            hidden_size=hidden_size,
            moe_inter=moe_inter,
            num_experts=num_experts,
            group_size=group_size,
            activation=activation,
            seed=seed + 1,
        )
        if use_router_norm:
            self.router_norm_w = (
                (mx.ones((hidden_size,), dtype=mx.float32) + mx.random.normal((hidden_size,)) * 0.1)
                * (hidden_size**-0.5)
            )
        else:
            self.router_norm_w = None
        if use_expert_scale:
            self.per_expert_scale = mx.array(
                np.random.default_rng(seed + 7).uniform(0.7, 1.3, size=(num_experts,)),
                dtype=mx.float32,
            )
        else:
            self.per_expert_scale = None

        if shared_inter > 0:
            sh = _DenseMLP(hidden_size, shared_inter, activation=activation)
            sh.set_dtype(mx.float16)
            nn.quantize(sh, group_size=64, bits=4)
            self.shared_expert = sh
            if gated_shared:
                sg = nn.Linear(hidden_size, 1, bias=False)
                sg.weight = mx.random.normal((1, hidden_size), dtype=mx.float16) * (
                    1.0 / math.sqrt(hidden_size)
                )
                self.shared_expert_gate = sg
            else:
                self.shared_expert_gate = None
        else:
            self.shared_expert = None
            self.shared_expert_gate = None

        mx.eval(self.parameters())

    def __call__(self, x: mx.array) -> mx.array:
        x_in = x.astype(mx.float16)
        xf = x_in.astype(mx.float32)
        if self.router_norm_w is not None:
            rms = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + self.router_norm_eps)
            xf = xf * rms * self.router_norm_w
        logits = xf @ self.gate.weight.astype(mx.float32).T

        if self.softmax_mode == "pre_topk":
            probs = mx.softmax(logits, axis=-1, precise=True)
            inds = mx.argpartition(probs, kth=-self.top_k, axis=-1)[..., -self.top_k :]
            scores = mx.take_along_axis(probs, inds, axis=-1)
            if self.norm_topk_prob:
                scores = scores / mx.sum(scores, axis=-1, keepdims=True)
        else:
            inds = mx.argpartition(logits, kth=-self.top_k, axis=-1)[..., -self.top_k :]
            top_lg = mx.take_along_axis(logits, inds, axis=-1)
            scores = mx.softmax(top_lg, axis=-1, precise=True)

        if self.per_expert_scale is not None:
            scores = scores * self.per_expert_scale[inds]

        y = self.switch_mlp(x_in, inds).astype(mx.float32)
        out = mx.sum(y * scores[..., None], axis=-2)

        if self.shared_expert is not None:
            sy = self.shared_expert(x_in).astype(mx.float32)
            if self.shared_expert_gate is not None:
                g = mx.sigmoid(x_in.astype(mx.float32) @ self.shared_expert_gate.weight.astype(mx.float32).T)
                sy = sy * g
            out = out + sy
        return out.astype(x.dtype)


# ---------------------------------------------------------------------------
# 1. `moe_router_topk_dec` GPU Router Tests vs Exact FP32 MLX Reference
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "num_experts,top_k,softmax_mode,norm_topk_prob,use_norm,use_scale,m_toks",
    [
        (16, 2, "post_topk", True, False, False, 1),
        (16, 4, "pre_topk", True, False, False, 4),
        (16, 4, "pre_topk", False, False, False, 6),
        (64, 8, "pre_topk", True, False, False, 1),
        (64, 8, "pre_topk", False, False, False, 4),
        (128, 8, "post_topk", True, True, True, 1),   # Exact Gemma-4-26B-A4B router config!
        (128, 8, "post_topk", True, True, True, 6),   # Gemma-4 speculative verify M=6!
        (128, 4, "pre_topk", False, True, True, 4),
    ],
)
def test_moe_router_topk_dec_exact_fp32_parity(
    num_experts: int,
    top_k: int,
    softmax_mode: str,
    norm_topk_prob: bool,
    use_norm: bool,
    use_scale: bool,
    m_toks: int,
) -> None:
    _ram_safety()
    hidden_size = 256
    moe_inter = 128
    seed = 1000 + num_experts * 7 + top_k * 13 + m_toks
    block = _SyntheticSparseMoEBlock(
        hidden_size=hidden_size,
        moe_inter=moe_inter,
        num_experts=num_experts,
        top_k=top_k,
        group_size=64,
        activation="geglu" if use_norm else "swiglu",
        softmax_mode=softmax_mode,
        norm_topk_prob=norm_topk_prob,
        use_router_norm=use_norm,
        use_expert_scale=use_scale,
        seed=seed,
    )
    mx.random.seed(seed + 99)
    x = mx.random.normal((m_toks, hidden_size), dtype=mx.float16)
    mx.eval(x)

    ref_ids, ref_wts = _ref_router_fp32(
        x,
        block.gate.weight,
        top_k=top_k,
        softmax_mode=softmax_mode,
        norm_topk_prob=norm_topk_prob,
        router_norm_w=block.router_norm_w,
        router_norm_eps=block.router_norm_eps,
        per_expert_scale=block.per_expert_scale,
    )

    with NativeMetalEngine.from_moe_layer(block, zero_copy=True) as eng:
        nat_ids, nat_wts, gpu_ms = eng.moe_router_test(0, x)
        assert gpu_ms >= 0.0
        assert nat_ids.shape == (m_toks, top_k)
        assert nat_wts.shape == (m_toks, top_k)
        # 100% exact expert ID match (in descending logit order!)
        np.testing.assert_array_equal(nat_ids, ref_ids)
        max_wt_err = float(np.max(np.abs(nat_wts - ref_wts)))
        assert max_wt_err < 2e-3, f"Router weight err {max_wt_err} >= 2e-3"
    _ram_safety()


# ---------------------------------------------------------------------------
# 2. Full Single-Layer Sparse MoE Parity vs Exact MLX SwitchGLU Reference
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "activation,group_size,shared_inter,gated_shared,m_toks",
    [
        ("swiglu", 64, 0, False, 1),
        ("swiglu", 64, 0, False, 4),
        ("swiglu", 64, 0, False, 6),
        ("geglu", 64, 0, False, 1),
        ("geglu", 64, 0, False, 6),
        ("swiglu", 128, 0, False, 1),
        ("swiglu", 128, 0, False, 4),
        ("geglu", 128, 0, False, 1),
        ("geglu", 128, 0, False, 6),
        ("geglu", 64, 256, False, 1),    # Gemma-4 parallel shared dense MLP, M=1
        ("geglu", 64, 256, False, 4),    # Gemma-4 parallel shared dense MLP, M=4
        ("swiglu", 64, 256, True, 1),    # Qwen3-Next / Qwen4 gated shared expert, M=1
        ("swiglu", 64, 256, True, 6),    # Qwen3-Next / Qwen4 gated shared expert, M=6
    ],
)
def test_full_moe_layer_vs_mlx_switch_glu_parity(
    activation: str,
    group_size: int,
    shared_inter: int,
    gated_shared: bool,
    m_toks: int,
) -> None:
    _ram_safety()
    hidden_size = 256
    moe_inter = 256
    num_experts = 32
    top_k = 4
    seed = 2000 + group_size + shared_inter + m_toks + (100 if activation == "geglu" else 0)

    block = _SyntheticSparseMoEBlock(
        hidden_size=hidden_size,
        moe_inter=moe_inter,
        num_experts=num_experts,
        top_k=top_k,
        group_size=group_size,
        activation=activation,
        softmax_mode="post_topk" if activation == "geglu" else "pre_topk",
        norm_topk_prob=True,
        use_router_norm=(activation == "geglu"),
        use_expert_scale=(activation == "geglu"),
        shared_inter=shared_inter,
        gated_shared=gated_shared,
        seed=seed,
    )
    assert is_native_metal_moe_layer_supported(block) is True

    mx.random.seed(seed + 55)
    x = mx.random.normal((m_toks, hidden_size), dtype=mx.float16) * 0.5
    residual = mx.random.normal((m_toks, hidden_size), dtype=mx.float32) * 0.5
    mx.eval(x, residual)

    ref_out = block(x).astype(mx.float32)
    ref_with_res = ref_out + residual
    mx.eval(ref_out, ref_with_res)
    ref_np = np.asarray(ref_out, dtype=np.float32)
    ref_res_np = np.asarray(ref_with_res, dtype=np.float32)

    with NativeMetalEngine.from_moe_layer(block, zero_copy=True) as eng:
        nat_out, wall_ms, gpu_ms = eng.moe_layer_forward_test(0, x)
        assert wall_ms > 0.0 and gpu_ms >= 0.0
        max_err = float(np.max(np.abs(nat_out - ref_np)))
        assert max_err < 2.5e-2, (
            f"MoE layer mismatch (act={activation}, gs={group_size}, sh={shared_inter}, "
            f"gated={gated_shared}, M={m_toks}): max_err={max_err:.5f}"
        )

        # Also verify fused residual add path (`residual != None`)
        nat_res_out, _, _ = eng.moe_layer_forward_test(0, x, residual=residual)
        res_err = float(np.max(np.abs(nat_res_out - ref_res_np)))
        assert res_err < 2.5e-2, f"MoE residual-add mismatch: max_err={res_err:.5f}"
    _ram_safety()


# ---------------------------------------------------------------------------
# 3. Topology Support Checks (Gemma-4, Qwen-MoE, FusedMoEBlock, Safety Gates)
# ---------------------------------------------------------------------------


def test_moe_topology_detection_gemma4_qwen_fused_and_safety_gates() -> None:
    _ram_safety()

    # 1. Gemma-4 style layer (`router` + `experts.switch_glu` + parallel `mlp`)
    class _Gemma4Router(nn.Module):
        def __init__(self, hidden_size: int, num_experts: int, top_k: int) -> None:
            super().__init__()
            self.eps = 1e-6
            self.top_k = top_k
            self.proj = nn.Linear(hidden_size, num_experts, bias=False)
            self.scale = mx.ones((hidden_size,), dtype=mx.float32)
            self.per_expert_scale = mx.ones((num_experts,), dtype=mx.float32)
            self._root_size = hidden_size**-0.5

    class _Gemma4Experts(nn.Module):
        def __init__(self, hidden_size: int, moe_inter: int, num_experts: int) -> None:
            super().__init__()
            self.switch_glu = _make_q4_switch_glu(
                hidden_size=hidden_size,
                moe_inter=moe_inter,
                num_experts=num_experts,
                group_size=64,
                activation="geglu",
                seed=301,
            )

    class _Gemma4Layer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.router = _Gemma4Router(256, 32, 4)
            self.experts = _Gemma4Experts(256, 128, 32)
            self.mlp = _DenseMLP(256, 256, activation="geglu")
            self.mlp.set_dtype(mx.float16)
            nn.quantize(self.mlp, group_size=64, bits=4)

    g4_layer = _Gemma4Layer()
    mx.eval(g4_layer.parameters())
    assert is_native_metal_moe_layer_supported(g4_layer) is True

    # Execute Gemma-4 layer directly via NativeMetalEngine.from_moe_layer and check parity!
    mx.random.seed(302)
    x = mx.random.normal((2, 256), dtype=mx.float16) * 0.5
    mx.eval(x)
    # Reference Gemma-4 MoE + parallel shared MLP
    x_norm = mx.fast.rms_norm(
        x.astype(mx.float32), g4_layer.router.scale * g4_layer.router._root_size, g4_layer.router.eps
    )
    scores = x_norm @ g4_layer.router.proj.weight.astype(mx.float32).T
    inds = mx.argpartition(scores, kth=-4, axis=-1)[..., -4:]
    top_w = mx.softmax(mx.take_along_axis(scores, inds, axis=-1), axis=-1, precise=True)
    top_w = top_w * g4_layer.router.per_expert_scale[inds]
    ref_g4 = mx.sum(
        g4_layer.experts.switch_glu(x, inds).astype(mx.float32) * top_w[..., None], axis=-2
    ) + g4_layer.mlp(x).astype(mx.float32)
    mx.eval(ref_g4)

    with NativeMetalEngine.from_moe_layer(g4_layer, zero_copy=True) as eng:
        nat_g4, _, _ = eng.moe_layer_forward_test(0, x)
        assert float(np.max(np.abs(nat_g4 - np.asarray(ref_g4, dtype=np.float32)))) < 2.5e-2

    # 2. FusedMoEBlock conversion + support check
    qwen_block = _SyntheticSparseMoEBlock(
        hidden_size=256, moe_inter=128, num_experts=16, top_k=4, group_size=64, seed=303
    )
    fused_block = convert_switch_glu_to_fused_moe(
        qwen_block.switch_mlp,
        activation="swiglu",
        top_k=4,
        router_weight=qwen_block.gate.weight,
        softmax_mode="pre_topk",
        norm_topk_prob=True,
    )
    assert is_native_metal_moe_layer_supported(fused_block) is True
    with NativeMetalEngine.from_moe_layer(fused_block, zero_copy=True) as eng:
        nat_f, _, _ = eng.moe_layer_forward_test(0, x)
        ref_f = np.asarray(fused_block(x).astype(mx.float32), dtype=np.float32)
        assert float(np.max(np.abs(nat_f - ref_f))) < 2.5e-2

    # 3. Negative guards: dense MLP rejected by is_native_metal_moe_layer_supported
    dense = _DenseMLP(256, 512)
    assert is_native_metal_moe_layer_supported(dense) is False
    _ram_safety()


# ---------------------------------------------------------------------------
# 4. Complete Multi-Layer Mini Sparse MoE Transformer End-to-End Parity!
#    4 layers, E=16, top_k=4, 3:1 sliding (W=12) + global hybrid attention + MoE
# ---------------------------------------------------------------------------


@dataclass
class _MiniMoEArgs:
    model_type: str = "qwen3_moe"
    hidden_size: int = 256
    num_hidden_layers: int = 4
    intermediate_size: int = 256
    moe_intermediate_size: int = 128
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    head_dim: int = 128
    num_experts: int = 16
    num_experts_per_tok: int = 4
    rms_norm_eps: float = 1e-6
    vocab_size: int = 256
    max_position_embeddings: int = 512
    tie_word_embeddings: bool = True
    rope_theta: float = 1000000.0
    sliding_window: int = 12
    layer_types: tuple[str, ...] = (
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "full_attention",
    )


class _MiniMoEDecoderLayer(nn.Module):
    def __init__(
        self,
        args: _MiniMoEArgs,
        layer_idx: int,
        *,
        activation: str,
        shared_inter: int,
        seed: int,
    ) -> None:
        super().__init__()
        q_args = qwen3.ModelArgs(
            model_type="qwen3",
            hidden_size=args.hidden_size,
            num_hidden_layers=args.num_hidden_layers,
            intermediate_size=args.intermediate_size,
            num_attention_heads=args.num_attention_heads,
            num_key_value_heads=args.num_key_value_heads,
            head_dim=args.head_dim,
            rms_norm_eps=args.rms_norm_eps,
            vocab_size=args.vocab_size,
            max_position_embeddings=args.max_position_embeddings,
            tie_word_embeddings=args.tie_word_embeddings,
            rope_theta=args.rope_theta,
        )
        self.self_attn = qwen3.Attention(q_args)
        self.self_attn.set_dtype(mx.float16)
        nn.quantize(self.self_attn, group_size=64, bits=4)

        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.input_layernorm.set_dtype(mx.float16)
        self.post_attention_layernorm.set_dtype(mx.float16)

        self.window_size = args.sliding_window if "sliding" in args.layer_types[layer_idx] else 0
        self.mlp = _SyntheticSparseMoEBlock(
            hidden_size=args.hidden_size,
            moe_inter=args.moe_intermediate_size,
            num_experts=args.num_experts,
            top_k=args.num_experts_per_tok,
            group_size=64,
            activation=activation,
            softmax_mode="post_topk" if activation == "geglu" else "pre_topk",
            norm_topk_prob=True,
            use_router_norm=(activation == "geglu"),
            use_expert_scale=(activation == "geglu"),
            shared_inter=shared_inter,
            seed=seed + layer_idx * 37,
        )


class _MiniMoEInner(nn.Module):
    def __init__(self, args: _MiniMoEArgs, *, activation: str, shared_inter: int, seed: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.embed_tokens.set_dtype(mx.float16)
        self.embed_tokens = self.embed_tokens.to_quantized(group_size=64, bits=4)
        self.layers = [
            _MiniMoEDecoderLayer(args, i, activation=activation, shared_inter=shared_inter, seed=seed)
            for i in range(args.num_hidden_layers)
        ]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.norm.set_dtype(mx.float16)


class _MiniSparseMoEModel(nn.Module):
    """Complete 4-layer hybrid sliding/global Sparse MoE Transformer for end-to-end parity tests."""

    def __init__(self, args: _MiniMoEArgs, *, activation: str = "swiglu", shared_inter: int = 0, seed: int = 500) -> None:
        super().__init__()
        mx.random.seed(seed)
        self.args = args
        self.model_type = args.model_type
        self.model = _MiniMoEInner(args, activation=activation, shared_inter=shared_inter, seed=seed)
        mx.eval(self.parameters())

    def forward_full(self, token_ids: list[int]) -> np.ndarray:
        """Exact pure-MLX full-sequence forward returning float32 logits `[S, V]`."""
        s = len(token_ids)
        toks = mx.array([token_ids], dtype=mx.int32)
        h = self.model.embed_tokens(toks).astype(mx.float32)  # [1, S, H]
        for layer in self.model.layers:
            win = layer.window_size if layer.window_size > 0 else None
            mask = create_causal_mask(s, offset=0, window_size=win)
            attn_in = layer.input_layernorm(h.astype(mx.float16))
            h = h + layer.self_attn(attn_in, mask=mask, cache=None).astype(mx.float32)
            mlp_in = layer.post_attention_layernorm(h.astype(mx.float16))
            h = h + layer.mlp(mlp_in).astype(mx.float32)
        h_final = self.model.norm(h.astype(mx.float16))
        logits = self.model.embed_tokens.as_linear(h_final).astype(mx.float32)
        mx.eval(logits)
        return np.asarray(logits[0], dtype=np.float32)


@pytest.mark.parametrize(
    "activation,shared_inter,seed",
    [
        ("swiglu", 0, 501),    # Qwen-MoE hybrid 3:1 sliding/global + Sparse MoE
        ("geglu", 128, 601),   # Gemma-4 hybrid 3:1 sliding/global + GeGLU MoE + parallel shared MLP
    ],
)
def test_end_to_end_multilayer_sparse_moe_transformer_bit_exact_generation(
    activation: str,
    shared_inter: int,
    seed: int,
) -> None:
    """Complete 4-layer hybrid sliding/global Sparse MoE Transformer: 100% bit-exact greedy parity!"""
    _ram_safety()
    args = _MiniMoEArgs()
    model = _MiniSparseMoEModel(args, activation=activation, shared_inter=shared_inter, seed=seed)

    # Safety gate: `is_native_metal_supported(model)` must NOT auto-route untested MoE checkpoints
    assert is_native_metal_supported(model, allow_unquantized=True) is False
    # Each MoE layer IS supported by `is_native_metal_moe_layer_supported`
    assert all(is_native_metal_moe_layer_supported(ly) for ly in model.model.layers)

    # 20-token prompt (> sliding_window=12 so both sliding & global attention paths execute!)
    prompt = [int((i * 23 + 7) % args.vocab_size) for i in range(20)]
    n_gen = 10

    # Pure MLX greedy generation reference
    seq = list(prompt)
    ref_toks: list[int] = []
    ref_logits: list[np.ndarray] = []
    for _ in range(n_gen):
        lg = model.forward_full(seq)[-1]
        ref_logits.append(lg)
        nxt = int(np.argmax(lg))
        ref_toks.append(nxt)
        seq.append(nxt)

    with NativeMetalEngine.from_mlx_model(
        model,
        quant_mode="q4_affine",
        head_mode="q4_argmax",
        use_q4_embed=True,
        activation_type=activation,
        max_seq_len=256,
        max_batch_tokens=64,
    ) as eng:
        # 1. Prefill + step-by-step decode logit & token parity
        t0, lg0 = eng.prefill(prompt, return_logits=True)
        assert lg0 is not None
        assert float(np.max(np.abs(lg0 - ref_logits[0]))) < 3e-2
        assert t0 == ref_toks[0]

        cur = t0
        for step in range(1, n_gen):
            nxt, lg = eng.decode_step(cur, return_logits=True)
            assert lg is not None
            assert float(np.max(np.abs(lg - ref_logits[step]))) < 3e-2
            assert nxt == ref_toks[step]
            cur = nxt

        # 2. 2-deep pipelined C++ generate() -> 100% bit-exact token sequence!
        gen = eng.generate(prompt, max_new_tokens=n_gen, ignore_eos=True)
        assert gen.token_ids == ref_toks

        # 3. Speculative verify_block (M=6 causal + branching tree) + O(1) KV rollback!
        eng.reset_kv()
        eng.prefill(prompt, return_logits=False)
        vblock = ref_toks[:6]
        ver_toks, ver_lg, _ = eng.verify_block(vblock, return_logits=True)
        assert ver_lg is not None
        ref_ver_lg = model.forward_full(prompt + vblock)[len(prompt) :]
        assert float(np.max(np.abs(ver_lg - ref_ver_lg))) < 3e-2
        assert ver_toks == [int(np.argmax(ref_ver_lg[i])) for i in range(6)]

        # Branching tree verify_block + rollback parity
        eng.rollback_kv(len(prompt))
        tree_toks = [11, 22, 33, 44]
        tree_parent = [-1, 0, 0, 2]
        tree_depth = [0, 1, 1, 2]
        tree_anc = [0b0001, 0b0011, 0b0101, 0b1101]
        v_tree, lg_tree, _ = eng.verify_block(
            tree_toks,
            tree_parent=tree_parent,
            tree_depth=tree_depth,
            tree_anc=tree_anc,
            return_logits=True,
        )
        assert lg_tree is not None

        # Branch B [11, 33, 44] must match sequential decode bit-for-bit!
        eng.rollback_kv(len(prompt))
        t_b0, lg_b0 = eng.decode_step(11, return_logits=True)
        t_b2, lg_b2 = eng.decode_step(33, return_logits=True)
        t_b3, lg_b3 = eng.decode_step(44, return_logits=True)
        assert v_tree[0] == t_b0 and v_tree[2] == t_b2 and v_tree[3] == t_b3
        assert float(np.max(np.abs(lg_tree[0] - lg_b0))) < 3e-2
        assert float(np.max(np.abs(lg_tree[2] - lg_b2))) < 3e-2
        assert float(np.max(np.abs(lg_tree[3] - lg_b3))) < 3e-2
    _ram_safety()
