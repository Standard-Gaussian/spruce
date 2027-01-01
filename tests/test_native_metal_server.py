"""Comprehensive tests for libsg_metal extensions (GeGLU, sliding-window, prefix reuse, B8 LoRA)
and default auto-selection in `sg-infer serve` (`--engine auto|metal|mlx`).
"""

from __future__ import annotations

import gc
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from fastapi.testclient import TestClient
from mlx_lm.models import qwen3
from mlx_lm.models.base import create_causal_mask
from typer.testing import CliRunner

from sg_infer import cli as cli_mod
from sg_infer.config import resolve_local_model
from sg_infer.engine.models.generic_fast import optimize_generic_decoder
from sg_infer.engine.native_metal import (
    SG_ADAPTER_NONE,
    SG_ADAPTER_THINK_PRM,
    SG_PROJ_DOWN,
    SG_PROJ_O,
    SG_PROJ_Q,
    NativeMetalEngine,
    is_native_metal_supported,
)
from sg_infer.server import app as server_app_mod
from sg_infer.server.app import MLXLocalBackend, create_app
from sg_infer.server.prefix_cache import RadixPrefixCache

_NATIVE_DIR = Path(__file__).resolve().parent.parent / "sg_infer" / "native" / "sg_metal"
_QWEN_06B_PATH = resolve_local_model("Qwen/Qwen3-0.6B")


def _set_ram_safety() -> None:
    mx.set_cache_limit(1024**3)
    mx.clear_cache()


def _make_synthetic_qwen3(
    *,
    hidden_size: int = 256,
    num_layers: int = 2,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    intermediate_size: int = 512,
    vocab_size: int = 512,
    seed: int = 42,
    quantize_bits: int | None = 4,
    group_size: int = 64,
) -> qwen3.Model:
    mx.random.seed(seed)
    args = qwen3.ModelArgs(
        model_type="qwen3",
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        intermediate_size=intermediate_size,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=128,
        rms_norm_eps=1e-6,
        vocab_size=vocab_size,
        max_position_embeddings=2048,
        tie_word_embeddings=True,
        rope_theta=1000000.0,
    )
    model = qwen3.Model(args)
    model.set_dtype(mx.float16)
    if quantize_bits is not None:
        nn.quantize(model, group_size=group_size, bits=quantize_bits)
    mx.eval(model.parameters())
    return model


def _dequant_fp32(mod: nn.Module) -> mx.array:
    if isinstance(mod, (nn.QuantizedLinear, nn.QuantizedEmbedding)):
        return mx.dequantize(
            mod.weight,
            mod.scales,
            mod.biases,
            group_size=int(mod.group_size),
            bits=int(mod.bits),
        ).astype(mx.float32)
    return mod.weight.astype(mx.float32)


def _rmsnorm_fp32(x: mx.array, w: mx.array, eps: float) -> mx.array:
    var = mx.mean(x * x, axis=-1, keepdims=True)
    return x * mx.rsqrt(var + eps) * w.astype(mx.float32)


def _neox_rope_fp32(x: mx.array, positions: mx.array, theta: float) -> mx.array:
    """Apply exact NeoX rotate-half RoPE in FP32 to x [B, H, S, D]."""
    d = int(x.shape[-1])
    half = d // 2
    idx = mx.arange(half, dtype=mx.float32)
    inv_freq = 1.0 / (theta ** (2.0 * idx / float(d)))
    angles = positions.astype(mx.float32)[:, None] * inv_freq[None, :]  # [S, D/2]
    cos = mx.cos(angles)[None, None, :, :]
    sin = mx.sin(angles)[None, None, :, :]
    x1 = x[..., :half]
    x2 = x[..., half:]
    return mx.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def _fp32_mlx_reference_forward(
    model: qwen3.Model,
    token_ids: list[int],
    *,
    activation: str = "swiglu",
    layer_windows: list[int] | None = None,
    lora_deltas: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, float]] | None = None,
    tree_depth: list[int] | None = None,
    tree_anc: list[int] | None = None,
    prefix_len: int | None = None,
) -> np.ndarray:
    """Exact FP32 MLX reference forward supporting GeGLU, per-layer sliding windows, LoRA & tree masks."""
    args = model.args
    eps = float(args.rms_norm_eps)
    theta = float(args.rope_theta)
    hq = int(args.num_attention_heads)
    hkv = int(args.num_key_value_heads)
    d = int(args.head_dim)
    gqa = hq // hkv
    scale = 1.0 / math.sqrt(d)

    emb_w = _dequant_fp32(model.model.embed_tokens)  # [V, H]
    toks = mx.array(token_ids, dtype=mx.int32)
    h = emb_w[toks][None, :, :]  # [1, S, H]
    s_len = len(token_ids)

    if tree_depth is not None and prefix_len is not None:
        m = len(tree_depth)
        pos_list = list(range(prefix_len)) + [prefix_len + int(dp) for dp in tree_depth]
        positions = mx.array(pos_list, dtype=mx.int32)
    else:
        positions = mx.arange(s_len, dtype=mx.int32)

    lora_map = lora_deltas or {}

    for l_idx, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        mlp = layer.mlp
        win = layer_windows[l_idx] if layer_windows is not None else 0

        xn = _rmsnorm_fp32(h, layer.input_layernorm.weight, eps)
        q = xn @ _dequant_fp32(attn.q_proj).T
        k = xn @ _dequant_fp32(attn.k_proj).T
        v = xn @ _dequant_fp32(attn.v_proj).T

        if (l_idx, SG_PROJ_Q) in lora_map:
            la, lb, sc = lora_map[(l_idx, SG_PROJ_Q)]
            q = q + sc * ((xn @ mx.array(la, dtype=mx.float32).T) @ mx.array(lb, dtype=mx.float32).T)

        q = _rmsnorm_fp32(q.reshape(1, s_len, hq, d), attn.q_norm.weight, eps).transpose(0, 2, 1, 3)
        k = _rmsnorm_fp32(k.reshape(1, s_len, hkv, d), attn.k_norm.weight, eps).transpose(0, 2, 1, 3)
        v = v.reshape(1, s_len, hkv, d).transpose(0, 2, 1, 3)

        q = _neox_rope_fp32(q, positions, theta)
        k = _neox_rope_fp32(k, positions, theta)

        k_rep = mx.repeat(k, gqa, axis=1)
        v_rep = mx.repeat(v, gqa, axis=1)
        scores = (q @ k_rep.transpose(0, 1, 3, 2)) * scale  # [1, Hq, S, S]

        if tree_depth is not None and tree_anc is not None and prefix_len is not None:
            m = len(tree_depth)
            mask_np = np.zeros((s_len, s_len), dtype=bool)
            for qi in range(s_len):
                qpos = int(pos_list[qi])
                kmin = (qpos + 1 - win) if (win > 0 and qpos + 1 > win) else 0
                if qi < prefix_len:
                    for ki in range(qi + 1):
                        if ki >= kmin:
                            mask_np[qi, ki] = True
                else:
                    ti = qi - prefix_len
                    anc = int(tree_anc[ti])
                    for ki in range(prefix_len):
                        if ki >= kmin:
                            mask_np[qi, ki] = True
                    for kj in range(m):
                        if ((anc >> kj) & 1) and int(pos_list[prefix_len + kj]) >= kmin:
                            mask_np[qi, prefix_len + kj] = True
            mask = mx.array(mask_np)[None, None, :, :]
        else:
            mask = create_causal_mask(s_len, offset=0, window_size=(win if win > 0 else None))
            mask = mask[None, None, :, :]

        scores = mx.where(mask, scores, mx.array(-1e9, dtype=mx.float32))
        probs = mx.softmax(scores, axis=-1)
        att = (probs @ v_rep).transpose(0, 2, 1, 3).reshape(1, s_len, hq * d)

        o = att @ _dequant_fp32(attn.o_proj).T
        if (l_idx, SG_PROJ_O) in lora_map:
            la, lb, sc = lora_map[(l_idx, SG_PROJ_O)]
            o = o + sc * ((att @ mx.array(la, dtype=mx.float32).T) @ mx.array(lb, dtype=mx.float32).T)
        h = h + o

        xn2 = _rmsnorm_fp32(h, layer.post_attention_layernorm.weight, eps)
        gate = xn2 @ _dequant_fp32(mlp.gate_proj).T
        up = xn2 @ _dequant_fp32(mlp.up_proj).T
        if activation == "geglu":
            ff = nn.gelu_approx(gate) * up
        else:
            ff = nn.silu(gate) * up

        down = ff @ _dequant_fp32(mlp.down_proj).T
        if (l_idx, SG_PROJ_DOWN) in lora_map:
            la, lb, sc = lora_map[(l_idx, SG_PROJ_DOWN)]
            down = down + sc * (
                (ff @ mx.array(la, dtype=mx.float32).T) @ mx.array(lb, dtype=mx.float32).T
            )
        h = h + down

    hf = _rmsnorm_fp32(h, model.model.norm.weight, eps)
    logits = hf @ emb_w.T  # [1, S, V]
    mx.eval(logits)
    return np.asarray(logits[0], dtype=np.float32)


# =============================================================================
# 1. Clean 0-Warning Rebuild + GeGLU & Sliding-Window Exact FP32 MLX Parity
# =============================================================================


def test_libsg_metal_rebuilds_with_zero_warnings() -> None:
    res = subprocess.run(
        ["make", "-C", str(_NATIVE_DIR), "clean", "all"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0
    assert res.stderr.strip() == "", f"Unexpected compiler warnings/errors:\n{res.stderr}"
    assert "warning:" not in res.stdout.lower()
    assert (_NATIVE_DIR / "libsg_metal.dylib").exists()


@pytest.mark.parametrize(
    "hidden_size,num_heads,num_kv_heads,prompt_len",
    [
        (256, 4, 2, 12),   # qgemm_vk + qgemv
        (512, 8, 2, 140),  # qgemm_r (M>128) + qgemv16 (ng=16) + qgemv_k
    ],
)
def test_geglu_activation_exact_fp32_mlx_parity(
    hidden_size: int,
    num_heads: int,
    num_kv_heads: int,
    prompt_len: int,
) -> None:
    _set_ram_safety()
    model = _make_synthetic_qwen3(
        hidden_size=hidden_size,
        num_layers=2,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        intermediate_size=hidden_size * 2,
        vocab_size=512,
        seed=700 + hidden_size,
    )
    prompt = [int((i * 29 + 7) % 512) for i in range(prompt_len)]

    # Reference FP32 MLX GeGLU across prefill + 4 decode steps
    ref_pf = _fp32_mlx_reference_forward(model, prompt, activation="geglu")[-1]
    ref_tok0 = int(np.argmax(ref_pf))

    with NativeMetalEngine.from_mlx_model(
        model,
        quant_mode="q4_affine",
        head_mode="q4_argmax",
        use_q4_embed=True,
        activation_type="geglu",
        max_seq_len=512,
        max_batch_tokens=256,
    ) as eng:
        assert eng.activation_type == "geglu"
        nat_tok0, nat_pf = eng.prefill(prompt, return_logits=True)
        assert nat_pf is not None
        pf_err = float(np.max(np.abs(ref_pf - nat_pf)))
        assert pf_err < 2e-2, f"GeGLU prefill max_err={pf_err} >= 2e-2"
        assert nat_tok0 == ref_tok0

        seq = list(prompt) + [nat_tok0]
        cur = nat_tok0
        for _ in range(4):
            ref_dec = _fp32_mlx_reference_forward(model, seq, activation="geglu")[-1]
            nat_nxt, nat_dec = eng.decode_step(cur, return_logits=True)
            assert nat_dec is not None
            dec_err = float(np.max(np.abs(ref_dec - nat_dec)))
            assert dec_err < 2e-2, f"GeGLU decode max_err={dec_err} >= 2e-2"
            assert nat_nxt == int(np.argmax(ref_dec))
            seq.append(nat_nxt)
            cur = nat_nxt

        # Verify GeGLU inside M=8 verify_block as well
        eng.rollback_kv(len(prompt))
        vblock = [int((i * 13 + 3) % 512) for i in range(8)]
        ref_ver = _fp32_mlx_reference_forward(model, prompt + vblock, activation="geglu")[
            len(prompt) :
        ]
        _, nat_ver, _ = eng.verify_block(vblock, return_logits=True)
        assert nat_ver is not None
        ver_err = float(np.max(np.abs(ref_ver - nat_ver)))
        assert ver_err < 2e-2, f"GeGLU verify_block max_err={ver_err} >= 2e-2"
    _set_ram_safety()


def test_sliding_window_and_5to1_hybrid_exact_fp32_mlx_parity() -> None:
    """Verify Gemma-4 / Muse 5:1 sliding/global hybrid + split-K + causal & tree verify past window."""
    _set_ram_safety()
    # 6-layer 5:1 hybrid (layers 0..4 sliding W=16, layer 5 global W=0) + GeGLU!
    model = _make_synthetic_qwen3(
        hidden_size=256,
        num_layers=6,
        num_heads=8,
        num_kv_heads=2,
        intermediate_size=512,
        vocab_size=512,
        seed=811,
    )
    hybrid_windows = [16, 16, 16, 16, 16, 0]
    prompt = [int((i * 31 + 5) % 512) for i in range(48)]  # 48 > W=16!

    ref_pf = _fp32_mlx_reference_forward(
        model, prompt, activation="geglu", layer_windows=hybrid_windows
    )[-1]

    with NativeMetalEngine.from_mlx_model(
        model,
        quant_mode="q4_affine",
        head_mode="q4_argmax",
        use_q4_embed=True,
        activation_type="geglu",
        layer_window_sizes=hybrid_windows,
        max_seq_len=512,
        max_batch_tokens=128,
    ) as eng:
        # 1. Prefill past sliding window (48 > 16)
        nat_t0, nat_pf = eng.prefill(prompt, return_logits=True)
        assert nat_pf is not None
        assert float(np.max(np.abs(ref_pf - nat_pf))) < 2e-2
        assert nat_t0 == int(np.argmax(ref_pf))

        # 2. Decode steps past sliding window (exercises fused_qk_rope_attn_dec with window_size=16)
        seq = list(prompt) + [nat_t0]
        cur = nat_t0
        for _ in range(4):
            ref_d = _fp32_mlx_reference_forward(
                model, seq, activation="geglu", layer_windows=hybrid_windows
            )[-1]
            nat_nxt, nat_d = eng.decode_step(cur, return_logits=True)
            assert nat_d is not None
            assert float(np.max(np.abs(ref_d - nat_d))) < 2e-2
            assert nat_nxt == int(np.argmax(ref_d))
            seq.append(nat_nxt)
            cur = nat_nxt

        # 3. Causal verify_block (M=12) past sliding window (exercises attn_verify_sg window bound)
        eng.rollback_kv(len(prompt))
        vblock = [int((i * 17 + 9) % 512) for i in range(12)]
        ref_ver = _fp32_mlx_reference_forward(
            model, prompt + vblock, activation="geglu", layer_windows=hybrid_windows
        )[len(prompt) :]
        _, nat_ver, _ = eng.verify_block(vblock, return_logits=True)
        assert nat_ver is not None
        assert float(np.max(np.abs(ref_ver - nat_ver))) < 2e-2

        # 4. Branching tree verify_block past sliding window
        tree_toks = [11, 22, 33, 44]
        tree_parent = [-1, 0, 0, 2]
        tree_depth = [0, 1, 1, 2]
        tree_anc = [0b0001, 0b0011, 0b0101, 0b1101]
        ref_tree = _fp32_mlx_reference_forward(
            model,
            prompt + tree_toks,
            activation="geglu",
            layer_windows=hybrid_windows,
            tree_depth=tree_depth,
            tree_anc=tree_anc,
            prefix_len=len(prompt),
        )[len(prompt) :]
        eng.rollback_kv(len(prompt))
        _, nat_tree, _ = eng.verify_block(
            tree_toks,
            tree_parent=tree_parent,
            tree_depth=tree_depth,
            tree_anc=tree_anc,
            return_logits=True,
        )
        assert nat_tree is not None
        assert float(np.max(np.abs(ref_tree - nat_tree))) < 2e-2

    # 5. Split-K long-context sliding window (T=300, layer 0 W=280 > 256 -> split-K attn_dec;
    #    layer 1 W=32 <= 256 -> fused decode even at T=300!)
    small_model = _make_synthetic_qwen3(
        hidden_size=256, num_layers=2, num_heads=8, num_kv_heads=2, seed=822
    )
    long_prompt = [int((i * 41 + 3) % 512) for i in range(300)]
    split_windows = [280, 32]
    ref_long = _fp32_mlx_reference_forward(
        small_model, long_prompt, activation="swiglu", layer_windows=split_windows
    )[-1]
    ref_long_tok = int(np.argmax(ref_long))
    ref_long_dec = _fp32_mlx_reference_forward(
        small_model, long_prompt + [ref_long_tok], activation="swiglu", layer_windows=split_windows
    )[-1]

    with NativeMetalEngine.from_mlx_model(
        small_model,
        quant_mode="q4_affine",
        head_mode="q4_argmax",
        use_q4_embed=True,
        layer_window_sizes=split_windows,
        max_seq_len=512,
        max_batch_tokens=128,
    ) as eng:
        t0, lg0 = eng.prefill(long_prompt, return_logits=True)
        assert lg0 is not None
        assert float(np.max(np.abs(ref_long - lg0))) < 2e-2
        assert t0 == ref_long_tok
        t1, lg1 = eng.decode_step(t0, return_logits=True)
        assert lg1 is not None
        assert float(np.max(np.abs(ref_long_dec - lg1))) < 2e-2
        assert t1 == int(np.argmax(ref_long_dec))

    # 6. Prove tokens strictly outside sliding window have ZERO influence on logits
    win_model = _make_synthetic_qwen3(hidden_size=256, num_layers=1, num_heads=4, num_kv_heads=2, seed=833)
    tail = [10, 20, 30, 40, 50, 60, 70, 80]  # 8 tokens = exact window size W=8
    p_a = [1, 2, 3, 4, 5, 6, 7, 8] + tail
    p_b = [99, 98, 97, 96, 95, 94, 93, 92] + tail  # completely different prefix outside window!
    with NativeMetalEngine.from_mlx_model(
        win_model,
        quant_mode="q4_affine",
        head_mode="q4_argmax",
        use_q4_embed=True,
        sliding_window=8,
        max_seq_len=128,
    ) as eng:
        _, lg_a = eng.prefill(p_a, return_logits=True)
        eng.reset_kv()
        _, lg_b = eng.prefill(p_b, return_logits=True)
        assert lg_a is not None and lg_b is not None
        assert float(np.max(np.abs(lg_a - lg_b))) < 1e-3
    _set_ram_safety()


# =============================================================================
# 2. Prefix KV Reuse, Snapshot/Restore & Zero-Copy B8 LoRA Hot-Swap
# =============================================================================


def test_prefix_kv_reuse_and_snapshot_restore_bit_exact() -> None:
    _set_ram_safety()
    model = _make_synthetic_qwen3(hidden_size=256, num_layers=2, num_heads=4, num_kv_heads=2, seed=901)
    shared = [int((i * 19 + 3) % 512) for i in range(40)]
    turn1_prompt = shared + [100, 101, 102, 103]
    turn2_prompt = shared + [100, 101, 102, 103, 200, 201, 202]
    branch_b_prompt = shared + [300, 301, 302, 303]

    with NativeMetalEngine.from_mlx_model(
        model, quant_mode="q4_affine", head_mode="q4_argmax", use_q4_embed=True, max_seq_len=256
    ) as eng:
        # Cold reference for turn 2
        cold_t2 = eng.generate(turn2_prompt, max_new_tokens=10, ignore_eos=True, reuse_prefix=False)
        assert cold_t2.cached_tokens == 0

        # Run turn 1 -> KV holds turn1_prompt + reply[:-1]
        eng.reset_kv()
        t1_res = eng.generate(turn1_prompt, max_new_tokens=6, ignore_eos=True, reuse_prefix=True)
        assert t1_res.cached_tokens == 0

        # Now run turn 2 with reuse_prefix=True -> skips all 44 tokens of turn1_prompt in O(1)!
        warm_t2 = eng.generate(turn2_prompt, max_new_tokens=10, ignore_eos=True, reuse_prefix=True)
        assert warm_t2.cached_tokens == len(turn1_prompt)
        assert warm_t2.token_ids == cold_t2.token_ids

        # Also test snapshot_kv() & restore_kv() across branching conversations!
        eng.reset_kv()
        _, _ = eng.prefill(shared, return_logits=False)
        snap = eng.snapshot_kv()
        assert snap.num_tokens == len(shared)
        assert snap.nbytes > 0

        # Run branch B uninterrupted after shared prefix
        tok_b_orig, lg_b_orig = eng.prefill([300, 301, 302, 303], return_logits=True)

        # Clobber KV cache completely with unrelated prompt
        eng.reset_kv()
        eng.prefill([500, 501, 502, 503, 504, 505], return_logits=False)

        # Restore snapshot and verify 0.0 bit-exact continuation for branch B!
        restored_n = eng.restore_kv(snap)
        assert restored_n == len(shared)
        assert eng.kv_len == len(shared)
        tok_b_rest, lg_b_rest, cached_b = eng.prefill_with_prefix_reuse(
            branch_b_prompt, return_logits=True
        )
        assert cached_b == len(shared)
        assert tok_b_rest == tok_b_orig
        assert lg_b_orig is not None and lg_b_rest is not None
        assert float(np.max(np.abs(lg_b_orig - lg_b_rest))) == 0.0
    _set_ram_safety()


def test_b8_lora_hotswap_set_and_clear_exact_parity_and_latency() -> None:
    _set_ram_safety()
    model = _make_synthetic_qwen3(
        hidden_size=256, num_layers=1, num_heads=4, num_kv_heads=2, intermediate_size=512, seed=919
    )
    prompt = [7, 13, 29, 43, 61, 83]
    rng = np.random.default_rng(777)

    # PEFT-style LoRA weights (rank=8, alpha=12.0 -> scale=1.5)
    a_q = rng.normal(0.0, 0.15, size=(8, 256)).astype(np.float16)
    b_q = rng.normal(0.0, 0.15, size=(512, 8)).astype(np.float16)
    a_o = rng.normal(0.0, 0.15, size=(8, 512)).astype(np.float16)
    b_o = rng.normal(0.0, 0.15, size=(256, 8)).astype(np.float16)
    a_d = rng.normal(0.0, 0.15, size=(8, 512)).astype(np.float16)
    b_d = rng.normal(0.0, 0.15, size=(256, 8)).astype(np.float16)

    peft_weights = {
        "model.layers.0.self_attn.q_proj.lora_A.weight": a_q,
        "model.layers.0.self_attn.q_proj.lora_B.weight": b_q,
        "model.layers.0.self_attn.o_proj.lora_A.weight": a_o,
        "model.layers.0.self_attn.o_proj.lora_B.weight": b_o,
        "model.layers.0.mlp.down_proj.lora_A.weight": a_d,
        "model.layers.0.mlp.down_proj.lora_B.weight": b_d,
    }
    lora_ref = {
        (0, SG_PROJ_Q): (a_q, b_q, 1.5),
        (0, SG_PROJ_O): (a_o, b_o, 1.5),
        (0, SG_PROJ_DOWN): (a_d, b_d, 1.5),
    }
    ref_base = _fp32_mlx_reference_forward(model, prompt)[-1]
    ref_lora = _fp32_mlx_reference_forward(model, prompt, lora_deltas=lora_ref)[-1]

    with NativeMetalEngine.from_mlx_model(
        model, quant_mode="q4_affine", head_mode="q4_argmax", use_q4_embed=True, max_seq_len=128
    ) as eng:
        _, base_lg = eng.prefill(prompt, return_logits=True)
        assert base_lg is not None
        assert float(np.max(np.abs(ref_base - base_lg))) < 2e-2

        # Register + activate THINK_PRM slot via ergonomic `set_lora_adapter`
        active_slot = eng.set_lora_adapter("think_prm", peft_weights, alpha=12.0)
        assert active_slot == SG_ADAPTER_THINK_PRM
        assert eng.active_lora_slot == SG_ADAPTER_THINK_PRM
        # Switching adapter slot MUST invalidate cached prefix tokens (zero stale-KV bleed!)
        assert eng.kv_tokens == ()

        eng.reset_kv()
        _, lora_lg = eng.prefill(prompt, return_logits=True)
        assert lora_lg is not None
        assert float(np.max(np.abs(ref_lora - lora_lg))) < 2e-2
        assert float(np.max(np.abs(base_lg - lora_lg))) > 0.1

        # Verify O(1) hot-swap toggle latency SLA (< 1.0 ms over 100 toggles!)
        t0 = time.perf_counter()
        for _ in range(50):
            eng.clear_lora_adapter()
            eng.set_lora_adapter(SG_ADAPTER_THINK_PRM)
        avg_toggle_ms = ((time.perf_counter() - t0) * 1e3) / 100.0
        assert avg_toggle_ms < 1.0, f"B8 LoRA hot-swap toggle too slow: {avg_toggle_ms:.4f} ms"

        # Clear restores bit-exact base logits
        eng.clear_lora_adapter()
        assert eng.active_lora_slot == SG_ADAPTER_NONE
        eng.reset_kv()
        _, restored_lg = eng.prefill(prompt, return_logits=True)
        assert restored_lg is not None
        assert float(np.max(np.abs(base_lg - restored_lg))) == 0.0
    _set_ram_safety()


# =============================================================================
# 3. `is_native_metal_supported` & CLI `--engine` Option Tests
# =============================================================================


def test_is_native_metal_supported_matrix_and_cli_engine_option() -> None:
    _set_ram_safety()
    # 1. Qwen3 4-bit affine (unfused & optimize_generic_decoder-fused) -> supported!
    m_q4 = _make_synthetic_qwen3(quantize_bits=4)
    assert is_native_metal_supported(m_q4) is True
    m_q4_fused = optimize_generic_decoder(m_q4, use_dual_path=True, use_teal=False)
    assert is_native_metal_supported(m_q4_fused) is True

    # 2. Qwen3 8-bit affine -> supported!
    m_q8 = _make_synthetic_qwen3(quantize_bits=8)
    assert is_native_metal_supported(m_q8) is True

    # 3. Unquantized FP16/BF16 Qwen3 -> False for auto, True for explicit allow_unquantized!
    m_fp16 = _make_synthetic_qwen3(quantize_bits=None)
    assert is_native_metal_supported(m_fp16, allow_unquantized=False) is False
    assert is_native_metal_supported(m_fp16, allow_unquantized=True) is True

    # 4. MoE layer marker -> rejected!
    m_moe = _make_synthetic_qwen3(quantize_bits=4)
    m_moe.model.layers[0].mlp.switch_mlp = nn.Linear(4, 4, bias=False)
    assert is_native_metal_supported(m_moe, allow_unquantized=True) is False

    # 5. CLI `sg-infer serve --engine auto|metal|mlx`
    runner = CliRunner()
    help_res = runner.invoke(cli_mod.app, ["serve", "--help"])
    assert help_res.exit_code == 0
    assert "--engine" in help_res.output

    captured: dict[str, Any] = {}

    class _StubBackend:
        model_id = "qwen3-test"
        active_engine = "libsg_metal"
        prefix_cache = RadixPrefixCache(block_size=16, cold_dir=None, max_ssd_bytes=0)
        telemetry = server_app_mod.TelemetryRegistry()
        prefetcher = server_app_mod.SpeculativeToolPrefetcher()

        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

        def list_models(self) -> list[dict[str, Any]]:
            return [{"id": self.model_id}]

    with (
        patch.object(server_app_mod, "MLXLocalBackend", _StubBackend),
        patch.object(cli_mod.uvicorn, "run") as mock_run,
    ):
        res = runner.invoke(
            cli_mod.app,
            ["serve", "--model", "Qwen/Qwen3-0.6B", "--engine", "metal", "--port", "9098"],
        )
        assert res.exit_code == 0, res.output
        mock_run.assert_called_once()
        assert captured["engine_backend"] == "metal"

    bad = runner.invoke(cli_mod.app, ["serve", "--engine", "invalid-engine"])
    assert bad.exit_code != 0
    _set_ram_safety()


# =============================================================================
# 4. Live FastAPI / ASGI Serving on Real Cached Qwen3-0.6B (`auto` vs `mlx`)
# =============================================================================


def test_live_fastapi_qwen3_0_6b_auto_vs_mlx_parity_streaming_tools_and_telemetry() -> None:
    """Real Qwen3-0.6B Q4: bit-exact greedy parity (`auto` vs `mlx`), SSE streaming,
    multi-turn prefix KV reuse, tool-call extraction, B8 LoRA slot & `/v1/telemetry`."""
    import mlx_lm

    if _QWEN_06B_PATH is None:
        pytest.skip("Local cached Qwen/Qwen3-0.6B not found")

    _set_ram_safety()
    model, tok = mlx_lm.load(str(_QWEN_06B_PATH))
    model.set_dtype(mx.float16)
    nn.quantize(model, group_size=64, bits=4)
    mx.eval(model.parameters())
    mx.clear_cache()

    backend_auto = MLXLocalBackend(
        model_path="qwen3-0.6b-q4",
        model=model,
        tokenizer=tok,
        engine_backend="auto",
        enable_speculative=True,
        enable_grammar=True,
        optimize_model=True,
        batch_coalesce_ms=0.0,
        native_max_seq_len=2048,
        prefix_cache=RadixPrefixCache(block_size=128, cold_dir=None, max_ssd_bytes=0),
    )
    backend_mlx = MLXLocalBackend(
        model_path="qwen3-0.6b-q4",
        model=backend_auto.model,
        tokenizer=tok,
        engine_backend="mlx",
        enable_speculative=True,
        enable_grammar=True,
        optimize_model=False,
        batch_coalesce_ms=0.0,
        prefix_cache=RadixPrefixCache(block_size=128, cold_dir=None, max_ssd_bytes=0),
    )

    try:
        client_auto = TestClient(create_app(backend=backend_auto))
        client_mlx = TestClient(create_app(backend=backend_mlx))

        # 1. Verify /health & /v1/telemetry advertise active_engine accurately!
        h_auto = client_auto.get("/health").json()
        h_mlx = client_mlx.get("/health").json()
        assert h_auto["active_engine"] == "libsg_metal"
        assert h_mlx["active_engine"] == "mlx"

        t_auto0 = client_auto.get("/v1/telemetry").json()
        t_mlx0 = client_mlx.get("/v1/telemetry").json()
        assert t_auto0["active_engine"] == "libsg_metal"
        assert t_auto0["engine"]["active_engine"] == "libsg_metal"
        assert t_auto0["engine"]["native_metal_available"] is True
        assert t_mlx0["active_engine"] == "mlx"
        assert t_mlx0["engine"]["native_metal_available"] is False

        # 2. Non-streaming /v1/chat/completions: bit-exact greedy parity (`auto` vs `mlx`)!
        prompt_msgs = [
            {
                "role": "user",
                "content": "Explain in one sentence why batch-1 LLM decoding is memory-bandwidth bound.",
            }
        ]
        r_auto = client_auto.post(
            "/v1/chat/completions",
            json={
                "model": "qwen3-0.6b-q4",
                "messages": prompt_msgs,
                "max_tokens": 32,
                "temperature": 0.0,
            },
        )
        r_mlx = client_mlx.post(
            "/v1/chat/completions",
            json={
                "model": "qwen3-0.6b-q4",
                "messages": prompt_msgs,
                "max_tokens": 32,
                "temperature": 0.0,
            },
        )
        assert r_auto.status_code == 200 and r_mlx.status_code == 200
        d_auto = r_auto.json()
        d_mlx = r_mlx.json()
        msg_auto = d_auto["choices"][0]["message"]
        msg_mlx = d_mlx["choices"][0]["message"]
        assert msg_auto.get("content") == msg_mlx.get("content")
        assert msg_auto.get("reasoning_content") == msg_mlx.get("reasoning_content")
        assert d_auto["usage"]["completion_tokens"] == d_mlx["usage"]["completion_tokens"]

        # 3. SSE streaming /v1/chat/completions (`stream=True`) bit-exact parity!
        def _collect_sse(client: TestClient, payload: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
            text_parts: list[str] = []
            reason_parts: list[str] = []
            usage: dict[str, Any] = {}
            with client.stream("POST", "/v1/chat/completions", json=payload) as resp:
                assert resp.status_code == 200
                assert "text/event-stream" in resp.headers["content-type"]
                lines = [ln for ln in resp.iter_lines() if ln.startswith("data:")]
            assert lines[-1].strip() == "data: [DONE]"
            for ln in lines[:-1]:
                ev = json.loads(ln[len("data:") :].strip())
                if ev.get("usage"):
                    usage = ev["usage"]
                delta = ev["choices"][0]["delta"]
                if delta.get("content"):
                    text_parts.append(delta["content"])
                if delta.get("reasoning_content"):
                    reason_parts.append(delta["reasoning_content"])
            return "".join(text_parts), "".join(reason_parts), usage

        stream_payload = {
            "model": "qwen3-0.6b-q4",
            "messages": [
                {"role": "system", "content": "You are a concise Apple Silicon systems engineer. " * 12},
                {"role": "user", "content": "What does unified memory avoid?"},
            ],
            "max_tokens": 24,
            "temperature": 0.0,
            "stream": True,
        }
        s_txt_auto, s_rsn_auto, u1 = _collect_sse(client_auto, stream_payload)
        s_txt_mlx, s_rsn_mlx, _ = _collect_sse(client_mlx, stream_payload)
        assert s_txt_auto == s_txt_mlx
        assert s_rsn_auto == s_rsn_mlx

        # 4. Multi-turn prefix KV reuse on `libsg_metal` via SSE streaming!
        turn2_payload = {
            "model": "qwen3-0.6b-q4",
            "messages": [
                {"role": "system", "content": "You are a concise Apple Silicon systems engineer. " * 12},
                {"role": "user", "content": "What does unified memory avoid?"},
                {"role": "assistant", "content": s_txt_auto or "It avoids PCIe copies."},
                {"role": "user", "content": "Name one advantage for local LLMs."},
            ],
            "max_tokens": 20,
            "temperature": 0.0,
            "stream": True,
        }
        _, _, u2 = _collect_sse(client_auto, turn2_payload)
        cached2 = int(u2["prompt_tokens_details"]["cached_tokens"])
        prompt2 = int(u2["prompt_tokens"])
        assert cached2 > 0
        assert cached2 / prompt2 > 0.70, f"Expected >70% native prefix reuse, got {cached2}/{prompt2}"

        # 5. Tool-call extraction on `engine_backend='auto'`:
        #    (a) Native Metal tool-call extraction directly via libsg_metal (zero MLX fallback!)
        backend_auto.enable_grammar = False
        tool_defs = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file from disk.",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                },
            }
        ]
        r_native_tc = client_auto.post(
            "/v1/chat/completions",
            json={
                "model": "qwen3-0.6b-q4",
                "messages": [
                    {"role": "user", "content": "/no_think Call read_file on /tmp/a.txt right now."}
                ],
                "tools": tool_defs,
                "max_tokens": 64,
                "temperature": 0.0,
            },
        )
        assert r_native_tc.status_code == 200
        d_ntc = r_native_tc.json()
        assert d_ntc["choices"][0]["finish_reason"] == "tool_calls"
        tcs = d_ntc["choices"][0]["message"]["tool_calls"]
        assert len(tcs) >= 1
        assert tcs[0]["function"]["name"] == "read_file"
        assert json.loads(tcs[0]["function"]["arguments"])["path"] == "/tmp/a.txt"
        tel_pre_gram = client_auto.get("/v1/telemetry").json()["engine"]["native_metal"]
        assert tel_pre_gram["mlx_fallback_requests"] == 0

        #    (b) Grammar-constrained tool calling falls back cleanly from libsg_metal -> MLX!
        backend_auto.enable_grammar = True
        r_gram_tc = client_auto.post(
            "/v1/chat/completions",
            json={
                "model": "qwen3-0.6b-q4",
                "messages": [
                    {"role": "user", "content": "Call read_file on /tmp/demo.py right now."}
                ],
                "tools": tool_defs,
                "tool_choice": "required",
                "max_tokens": 64,
                "temperature": 0.0,
            },
        )
        assert r_gram_tc.status_code == 200
        d_gtc = r_gram_tc.json()
        assert d_gtc["choices"][0]["finish_reason"] == "tool_calls"
        assert d_gtc["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "read_file"

        # 6. Zero-copy B8 LoRA hot-swap via server backend + telemetry verification!
        rng = np.random.default_rng(42)
        tiny_lora = {
            "model.layers.0.self_attn.q_proj.lora_A.weight": rng.normal(0, 0.05, (4, 1024)).astype(np.float16),
            "model.layers.0.self_attn.q_proj.lora_B.weight": rng.normal(0, 0.05, (2048, 4)).astype(np.float16),
        }
        assert backend_auto.set_lora_adapter("think_prm", tiny_lora, alpha=4.0) == SG_ADAPTER_THINK_PRM
        tel_lora = client_auto.get("/v1/telemetry").json()
        assert tel_lora["engine"]["native_metal"]["active_adapter_slot"] == SG_ADAPTER_THINK_PRM
        backend_auto.clear_lora_adapter()

        tel_final = client_auto.get("/v1/telemetry").json()
        nm = tel_final["engine"]["native_metal"]
        assert tel_final["active_engine"] == "libsg_metal"
        assert nm["active_adapter_slot"] == SG_ADAPTER_NONE
        assert nm["requests_served"] >= 3
        assert nm["prefix_reuse_hits"] >= 1
        assert nm["prefix_cached_tokens"] >= cached2
        assert nm["mlx_fallback_requests"] >= 1
    finally:
        backend_auto.close()
        backend_mlx.close()
        del model
        gc.collect()
        _set_ram_safety()
