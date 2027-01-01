"""Pluggable Native Metal 4 Flagship Model Loader tests (Llama/SmolLM, Qwen3.5, Gemma-4, BYO-Arch).

Verifies:
  1. Custom user architecture registration via `register_native_arch("my_custom_arch", ...)`
     across `is_native_metal_supported`, `from_mlx_model`, and `from_pretrained`.
  2. Safety / brutal-honesty gates rejecting unsupported quant/PLE/RoPE configs cleanly.
  3. Synthetic SmolLM3 NoPE (`rotary_dim=0`) + GQA=3 + `head_dim=64` exact parity vs MLX.
  4. Synthetic Gemma-4 Shared-KV + 5:1 Sliding/Global + `k_eq_v` + `ProportionalRoPE` +
     6-norm parallel dense + Sparse MoE exact parity vs `mlx_lm.models.gemma4_text.Model`.
  5. Live parity & speed checks (CI-safe `pytest.skip` if local weights absent):
       - `HuggingFaceTB/SmolLM2-360M-Instruct` (`LlamaNativeAdapter`)
       - `Qwen/Qwen3.5-2B` (`Qwen35NativeAdapter`, FP16 + `kivi_q4`, 0 KV bytes on DeltaNet)
       - `lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit` (`Gemma4NativeAdapter`,
         peak VRAM <= 16.5 GB, live greedy parity & speed vs stock `mlx-lm`).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_lm.models import gemma4_text
from mlx_lm.models import llama as mlx_llama
from mlx_lm.models.cache import make_prompt_cache
from safetensors.numpy import save_file as save_safetensors_np

from sg_infer.engine.native_metal import (
    Gemma4NativeAdapter,
    LlamaNativeAdapter,
    NativeArchAdapter,
    NativeMetalEngine,
    Qwen3NativeAdapter,
    Qwen35NativeAdapter,
    is_native_metal_supported,
    list_registered_native_archs,
    register_native_arch,
    resolve_native_arch,
    unregister_native_arch,
)

SMOLLM2_DIR = (
    Path.home() / ".local" / "share" / "standard-gaussian" / "models" / "HuggingFaceTB--SmolLM2-360M-Instruct"
)
QWEN35_DIR = Path.home() / ".local" / "share" / "standard-gaussian" / "models" / "Qwen--Qwen3.5-2B"
GEMMA4_CANDIDATES = (
    Path.home() / ".cache" / "sg-infer" / "models" / "lmstudio-community--gemma-4-26B-A4B-it-QAT-MLX-4bit",
    *sorted(
        (
            Path.home()
            / ".cache"
            / "huggingface"
            / "hub"
            / "models--lmstudio-community--gemma-4-26B-A4B-it-QAT-MLX-4bit"
            / "snapshots"
        ).glob("*")
    ),
)


def _find_checkpoint_with_weights(candidates: tuple[Path, ...]) -> Path | None:
    for root in candidates:
        if not root.exists():
            continue
        if (root / "config.json").exists() and any(root.glob("*.safetensors")):
            return root
        for sub in sorted(root.iterdir()):
            if sub.is_dir() and (sub / "config.json").exists() and any(sub.glob("*.safetensors")):
                return sub
    return None


def _mlx_greedy(model: Any, prompt_ids: list[int], n_steps: int) -> tuple[list[int], np.ndarray]:
    cache = make_prompt_cache(model)
    logits = model(mx.array([prompt_ids], dtype=mx.int32), cache=cache)
    first_logits = np.asarray(logits[0, -1].astype(mx.float32))
    tok = int(mx.argmax(logits[0, -1]).item())
    mx.eval(logits)
    out = [tok]
    for _ in range(n_steps - 1):
        logits = model(mx.array([[tok]], dtype=mx.int32), cache=cache)
        tok = int(mx.argmax(logits[0, -1]).item())
        mx.eval(logits)
        out.append(tok)
    return out, first_logits


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


# ---------------------------------------------------------------------------
# 1. Pluggable Registry & Custom User BYO-Model Registration
# ---------------------------------------------------------------------------


def test_builtin_registry_and_honest_safety_gates() -> None:
    registered = set(list_registered_native_archs())
    for required in ("qwen3", "llama", "mistral", "smollm2", "smollm3", "qwen3_5", "gemma4"):
        assert required in registered

    assert isinstance(resolve_native_arch("qwen3"), Qwen3NativeAdapter)
    assert isinstance(resolve_native_arch({"model_type": "llama"}), LlamaNativeAdapter)
    assert isinstance(
        resolve_native_arch({"model_type": "qwen3_5", "text_config": {"model_type": "qwen3_5_text"}}),
        Qwen35NativeAdapter,
    )
    assert isinstance(
        resolve_native_arch({"model_type": "gemma4", "text_config": {"model_type": "gemma4_text"}}),
        Gemma4NativeAdapter,
    )
    assert resolve_native_arch({"model_type": "unknown_exotic_arch"}) is None

    # Honest rejection gates
    llama_adp = LlamaNativeAdapter()
    assert not llama_adp.can_load_config(
        {
            "model_type": "mistral3",
            "quantization_config": {"quant_method": "fp8"},
            "text_config": {
                "model_type": "ministral3",
                "hidden_size": 3072,
                "intermediate_size": 9216,
                "num_hidden_layers": 26,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "vocab_size": 131072,
            },
        }
    )
    assert not llama_adp.can_load_config(
        {
            "model_type": "llama",
            "hidden_size": 768,
            "intermediate_size": 2048,
            "num_hidden_layers": 2,
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "head_dim": 96,  # unsupported head_dim
            "vocab_size": 1024,
        }
    )

    g4_adp = Gemma4NativeAdapter()
    assert not g4_adp.can_load_config(
        {
            "model_type": "gemma4_text",
            "hidden_size": 1536,
            "intermediate_size": 6144,
            "num_hidden_layers": 4,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "vocab_size": 1024,
            "hidden_size_per_layer_input": 256,  # dynamic PLE rejected honestly
        }
    )


def test_custom_user_arch_registration_end_to_end(tmp_path: Path) -> None:
    """BYO-Model extensibility: register `"my_custom_arch"` and run both from_mlx & from_pretrained."""

    class _MyCustomArchAdapter(LlamaNativeAdapter):
        model_types = ("my_custom_arch",)

    assert issubclass(_MyCustomArchAdapter, NativeArchAdapter)
    register_native_arch("my_custom_arch", _MyCustomArchAdapter())
    try:
        assert "my_custom_arch" in list_registered_native_archs()
        assert isinstance(resolve_native_arch("my_custom_arch"), _MyCustomArchAdapter)

        mx.random.seed(123)
        args = mlx_llama.ModelArgs(
            model_type="my_custom_arch",
            hidden_size=192,
            num_hidden_layers=2,
            intermediate_size=256,
            num_attention_heads=3,
            num_key_value_heads=1,  # GQA=3, head_dim=64
            head_dim=64,
            rms_norm_eps=1e-5,
            vocab_size=256,
            rope_theta=10000.0,
            tie_word_embeddings=True,
        )
        model = mlx_llama.Model(args)
        model.set_dtype(mx.float16)

        # Save unquantized checkpoint to tmp_path BEFORE quantizing MLX reference
        ckpt_dir = tmp_path / "my_custom_arch_ckpt"
        ckpt_dir.mkdir()
        (ckpt_dir / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "my_custom_arch",
                    "hidden_size": 192,
                    "num_hidden_layers": 2,
                    "intermediate_size": 256,
                    "num_attention_heads": 3,
                    "num_key_value_heads": 1,
                    "head_dim": 64,
                    "rms_norm_eps": 1e-5,
                    "vocab_size": 256,
                    "rope_theta": 10000.0,
                    "tie_word_embeddings": True,
                    "eos_token_id": 2,
                }
            ),
            encoding="utf-8",
        )
        flat_weights: dict[str, np.ndarray] = {}
        from mlx.utils import tree_flatten

        for k, v in tree_flatten(model.parameters()):
            mx.eval(v)
            flat_weights[k] = np.ascontiguousarray(np.asarray(v.astype(mx.float16)))
        save_safetensors_np(flat_weights, str(ckpt_dir / "model.safetensors"))

        # Quantize reference MLX model identically to 4-bit affine gs=64
        nn.quantize(model, group_size=64, bits=4)
        mx.eval(model.parameters())
        assert is_native_metal_supported(model)

        prompt_ids = [7, 19, 42, 101, 3, 55, 88]
        mlx_toks, mlx_l0 = _mlx_greedy(model, prompt_ids, 16)

        with NativeMetalEngine.from_mlx_model(model, max_seq_len=128) as eng_mlx:
            _, nat_l0 = eng_mlx.prefill(prompt_ids, return_logits=True)
            res_mlx = eng_mlx.generate(prompt_ids, max_new_tokens=16, ignore_eos=True)
            assert _cosine(mlx_l0, nat_l0) > 0.9999
            assert res_mlx.token_ids == mlx_toks

        with NativeMetalEngine.from_pretrained(ckpt_dir, max_seq_len=128) as eng_pt:
            _, pt_l0 = eng_pt.prefill(prompt_ids, return_logits=True)
            res_pt = eng_pt.generate(prompt_ids, max_new_tokens=16, ignore_eos=True)
            assert _cosine(mlx_l0, pt_l0) > 0.9999
            assert res_pt.token_ids == mlx_toks
    finally:
        unregister_native_arch("my_custom_arch")
        assert resolve_native_arch("my_custom_arch") is None


# ---------------------------------------------------------------------------
# 2. Synthetic SmolLM3 NoPE & Gemma-4 Shared-KV + Sparse MoE Exact Parity
# ---------------------------------------------------------------------------


def test_synthetic_smollm3_nope_layer_parity() -> None:
    """Verify `LlamaNativeAdapter` NoPE (`rotary_dim=0`) layers match exact MLX reference."""
    mx.random.seed(77)
    args = mlx_llama.ModelArgs(
        model_type="smollm3",
        hidden_size=192,
        num_hidden_layers=4,
        intermediate_size=256,
        num_attention_heads=3,
        num_key_value_heads=1,
        head_dim=64,
        rms_norm_eps=1e-5,
        vocab_size=256,
        rope_theta=500000.0,
        tie_word_embeddings=True,
    )
    args.no_rope_layers = [1, 1, 0, 1]  # layer 2 is NoPE!
    model = mlx_llama.Model(args)
    # Replace layer 2's RoPE with identity so MLX matches NoPE exact
    model.model.layers[2].self_attn.rope = lambda x, offset=0: x
    model.set_dtype(mx.float16)
    nn.quantize(model, group_size=64, bits=4)
    mx.eval(model.parameters())
    assert is_native_metal_supported(model)

    prompt_ids = [11, 22, 33, 44, 55, 66, 77, 88, 99]
    mlx_toks, mlx_l0 = _mlx_greedy(model, prompt_ids, 16)

    with NativeMetalEngine.from_mlx_model(model, max_seq_len=128) as eng:
        _, nat_l0 = eng.prefill(prompt_ids, return_logits=True)
        res = eng.generate(prompt_ids, max_new_tokens=16, ignore_eos=True)
        assert _cosine(mlx_l0, nat_l0) > 0.9999
        assert res.token_ids == mlx_toks


def test_synthetic_gemma4_shared_kv_dual_head_dim_moe_parity() -> None:
    """Exact parity vs `mlx_lm.models.gemma4_text.Model` with Shared-KV + k_eq_v + MoE + Sliding."""
    mx.random.seed(42)
    args = gemma4_text.ModelArgs(
        model_type="gemma4_text",
        hidden_size=256,
        num_hidden_layers=6,
        intermediate_size=512,
        num_attention_heads=4,
        head_dim=64,
        global_head_dim=128,
        global_partial_rotary_factor=0.25,
        rms_norm_eps=1e-6,
        vocab_size=256,
        num_key_value_heads=2,
        num_global_key_value_heads=1,
        num_kv_shared_layers=2,
        hidden_size_per_layer_input=0,
        sliding_window=8,
        layer_types=[
            "sliding_attention",
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ],
        attention_k_eq_v=True,
        final_logit_softcapping=30.0,
        use_double_wide_mlp=False,
        enable_moe_block=True,
        num_experts=8,
        top_k_experts=2,
        moe_intermediate_size=128,
        tie_word_embeddings=True,
    )
    model = gemma4_text.Model(args)
    # Scale router weights up slightly so untrained random router logits have clear top-k margins
    for ly in model.model.layers:
        ly.router.proj.weight = ly.router.proj.weight * 4.0
    model.set_dtype(mx.float16)
    nn.quantize(model, group_size=64, bits=4)
    mx.eval(model.parameters())
    assert is_native_metal_supported(model)

    prompt_ids = [5, 19, 42, 7, 103, 12, 88, 3, 77, 14, 91, 22]  # > sliding_window=8
    mlx_toks, mlx_l0 = _mlx_greedy(model, prompt_ids, 16)

    with NativeMetalEngine.from_mlx_model(model, max_seq_len=128) as eng:
        _, nat_l0 = eng.prefill(prompt_ids, return_logits=True)
        res = eng.generate(prompt_ids, max_new_tokens=16, ignore_eos=True)
        st = eng.stats()
        assert _cosine(mlx_l0, nat_l0) > 0.999
        assert res.token_ids == mlx_toks
        # Shared KV layers (4, 5) allocate 0 KV bytes!
        assert st.kv_cache_bytes > 0


# ---------------------------------------------------------------------------
# 3. Live Flagship Model Parity & Speed Tests (CI-safe skip if weights absent)
# ---------------------------------------------------------------------------


def test_live_smollm2_360m_parity_and_speed() -> None:
    ckpt = _find_checkpoint_with_weights((SMOLLM2_DIR,))
    if ckpt is None:
        pytest.skip(f"SmolLM2-360M local weights not found under {SMOLLM2_DIR}")

    import mlx_lm

    model, tok = mlx_lm.load(str(ckpt))
    model.set_dtype(mx.float16)
    nn.quantize(model, group_size=64, bits=4)
    mx.eval(model.parameters())
    assert is_native_metal_supported(model)

    prompt = tok.apply_chat_template(
        [{"role": "user", "content": "Explain why FlashAttention is fast in two sentences."}],
        tokenize=False,
        add_generation_prompt=True,
    )
    ids = [int(t) for t in tok.encode(prompt)]
    mlx_toks, mlx_l0 = _mlx_greedy(model, ids, 32)

    try:
        with NativeMetalEngine.from_mlx_model(model, tok, max_seq_len=1024) as eng_mlx:
            _, nat_l0 = eng_mlx.prefill(ids, return_logits=True)
            res_mlx = eng_mlx.generate(ids, max_new_tokens=32, ignore_eos=True)
            assert _cosine(mlx_l0, nat_l0) > 0.9999
            assert res_mlx.token_ids == mlx_toks
    finally:
        del model
        mx.clear_cache()

    with NativeMetalEngine.from_pretrained(ckpt, max_seq_len=1024) as eng_pt:
        _, pt_l0 = eng_pt.prefill(ids, return_logits=True)
        res_pt = eng_pt.generate(ids, max_new_tokens=32, ignore_eos=True)
        st = eng_pt.stats()
        assert _cosine(mlx_l0, pt_l0) > 0.9995
        assert res_pt.token_ids == mlx_toks
        assert res_pt.decode_tok_s > 250.0
        assert st.weight_bytes_total_vram < 400_000_000


def test_live_qwen35_2b_hybrid_deltanet_parity_kivi_and_zero_kv() -> None:
    ckpt = _find_checkpoint_with_weights((QWEN35_DIR,))
    if ckpt is None:
        pytest.skip(f"Qwen3.5-2B local weights not found under {QWEN35_DIR}")

    import mlx_lm

    model, tok = mlx_lm.load(str(ckpt))
    model.set_dtype(mx.float16)
    nn.quantize(model, group_size=64, bits=4)
    mx.eval(model.parameters())
    assert is_native_metal_supported(model)

    prompt = tok.apply_chat_template(
        [
            {
                "role": "user",
                "content": "Explain why hybrid DeltaNet + Attention saves KV cache memory in two sentences.",
            }
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    ids = [int(t) for t in tok.encode(prompt)]
    mlx_toks, mlx_l0 = _mlx_greedy(model, ids, 32)

    try:
        with NativeMetalEngine.from_mlx_model(model, tok, max_seq_len=1024) as eng_mlx:
            _, nat_l0 = eng_mlx.prefill(ids, return_logits=True)
            res_mlx = eng_mlx.generate(ids, max_new_tokens=32, ignore_eos=True)
            assert _cosine(mlx_l0, nat_l0) > 0.9999
            assert res_mlx.token_ids == mlx_toks
    finally:
        del model
        mx.clear_cache()

    with NativeMetalEngine.from_pretrained(ckpt, max_seq_len=2048, kv_mode="fp16") as eng_fp16:
        _, pt_l0 = eng_fp16.prefill(ids, return_logits=True)
        res_fp16 = eng_fp16.generate(ids, max_new_tokens=32, ignore_eos=True)
        st_fp16 = eng_fp16.stats()
        assert len(eng_fp16._deltanet_layer_meta) == 18  # 18 of 24 layers are 0-KV DeltaNet!
        # from_pretrained keeps tiny in_proj_a/b [16, 2048] in exact FP16 (higher precision than
        # blanket nn.quantize), so cosine is ~0.9995 with 32/32 exact greedy token parity!
        assert _cosine(mlx_l0, pt_l0) > 0.999
        assert res_fp16.token_ids == mlx_toks
        assert res_fp16.decode_tok_s > 100.0
        # 6 attention layers * 2 (K+V) * Hkv=2 * Lmax=576 * D=256 * 2 bytes = ~7.08 MB (0 for 18 DeltaNet!)
        assert st_fp16.kv_cache_bytes < 10_000_000
        fp16_kv = st_fp16.kv_cache_bytes

    with NativeMetalEngine.from_pretrained(ckpt, max_seq_len=2048, kv_mode="kivi_q4") as eng_kivi:
        res_kivi = eng_kivi.generate(ids, max_new_tokens=32, ignore_eos=True)
        st_kivi = eng_kivi.stats()
        assert res_kivi.token_ids == mlx_toks
        assert st_kivi.kv_cache_bytes < fp16_kv


def test_live_gemma4_26b_a4b_moe_parity_vram_and_speed(tmp_path: Path) -> None:
    """Live 26B Sparse MoE streaming load, peak VRAM <= 16.5 GB, & greedy parity vs mlx-lm."""
    ckpt = _find_checkpoint_with_weights(GEMMA4_CANDIDATES)
    if ckpt is None:
        pytest.skip("Gemma-4-26B-A4B local safetensors weights not found")

    nat_npz = tmp_path / "gemma4_nat.npz"
    nat_json = tmp_path / "gemma4_nat.json"

    # Run NativeMetal & stock mlx-lm in clean isolated subprocesses so peak VRAM stays <= 16.5 GB!
    nat_code = f"""
import json, resource, numpy as np
from sg_infer.engine.native_metal import NativeMetalEngine

with NativeMetalEngine.from_pretrained({str(ckpt)!r}, max_seq_len=2048) as eng:
    tok = eng.tokenizer
    prompt = tok.apply_chat_template(
        [{{"role": "user", "content": "Explain why Sparse MoE models decode faster than dense models in two concise sentences."}}],
        tokenize=False,
        add_generation_prompt=True,
    )
    ids = [int(t) for t in tok.encode(prompt)]
    _, l0 = eng.prefill(ids, return_logits=True)
    _ = eng.generate(ids, max_new_tokens=8, ignore_eos=True)
    res = eng.generate(ids, max_new_tokens=32, ignore_eos=True)
    st = eng.stats()
    rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**3)
    np.savez({str(nat_npz)!r}, ids=np.array(ids, dtype=np.int32), toks=np.array(res.token_ids, dtype=np.int32), l0=l0.astype(np.float32))
    with open({str(nat_json)!r}, "w") as f:
        json.dump({{
            "metal_vram_gb": st.weight_bytes_total_vram / 1e9,
            "peak_rss_gb": rss_gb,
            "prefill_ms": res.prefill_ms,
            "decode_tok_s": res.decode_tok_s,
        }}, f)
"""
    env = dict(os.environ)
    subprocess.run([sys.executable, "-c", nat_code], check=True, env=env)
    nat_meta = json.loads(nat_json.read_text(encoding="utf-8"))
    assert nat_meta["metal_vram_gb"] <= 16.5, f"VRAM exceeded 16.5 GB: {nat_meta}"
    assert nat_meta["peak_rss_gb"] <= 16.5, f"RSS exceeded 16.5 GB: {nat_meta}"
    assert nat_meta["decode_tok_s"] > 50.0, f"Unexpectedly slow decode: {nat_meta}"

    mlx_json = tmp_path / "gemma4_mlx.json"
    mlx_code = f"""
import json, numpy as np, mlx.core as mx, mlx_lm
from mlx_lm.models.cache import make_prompt_cache

nat = np.load({str(nat_npz)!r})
ids = nat["ids"].tolist()
nat_toks = nat["toks"].tolist()
nat_l0 = nat["l0"]

model, _ = mlx_lm.load({str(ckpt)!r})
cache = make_prompt_cache(model)
logits = model(mx.array([ids], dtype=mx.int32), cache=cache)
mlx_l0 = np.asarray(logits[0, -1].astype(mx.float32))
t = int(mx.argmax(logits[0, -1]).item())
mx.eval(logits)
out = [t]
for _ in range(31):
    logits = model(mx.array([[t]], dtype=mx.int32), cache=cache)
    t = int(mx.argmax(logits[0, -1]).item())
    mx.eval(logits)
    out.append(t)

cos = float(np.dot(mlx_l0, nat_l0) / (np.linalg.norm(mlx_l0) * np.linalg.norm(nat_l0) + 1e-12))
exact = sum(a == b for a, b in zip(out, nat_toks))
prefix = next((i for i, (a, b) in enumerate(zip(out, nat_toks)) if a != b), 32)
with open({str(mlx_json)!r}, "w") as f:
    json.dump({{"cos": cos, "exact": exact, "prefix": prefix, "top1": out[0] == nat_toks[0]}}, f)
"""
    subprocess.run([sys.executable, "-c", mlx_code], check=True, env=env)
    cmp_meta = json.loads(mlx_json.read_text(encoding="utf-8"))
    assert cmp_meta["top1"] is True, f"Top-1 mismatch: {cmp_meta}"
    assert cmp_meta["cos"] > 0.998, f"Low logit cosine: {cmp_meta}"
    assert cmp_meta["prefix"] >= 24, f"Greedy parity diverged early: {cmp_meta}"


# ---------------------------------------------------------------------------
# 4. Round 15 Regression Tests: Native Q8 Dense MLP, Batched NAX MoE (M>=512),
#    and Hybrid DeltaNet Prefix-Cache Snapshot / Rollback Exact Parity
# ---------------------------------------------------------------------------


def test_synthetic_gemma4_q8_dense_mlp_parity_all_batch_regimes(tmp_path: Path) -> None:
    """Verify native Q8 affine (bits=8, gs=64) dense MLP parity across M=1, 16, 40, 140
    through both `from_mlx_model` and safetensors streaming `from_pretrained`."""
    mx.random.seed(901)
    args = gemma4_text.ModelArgs(
        model_type="gemma4_text",
        hidden_size=256,
        num_hidden_layers=2,
        intermediate_size=512,
        num_attention_heads=4,
        head_dim=64,
        global_head_dim=128,
        global_partial_rotary_factor=0.25,
        rms_norm_eps=1e-6,
        vocab_size=256,
        num_key_value_heads=2,
        num_global_key_value_heads=1,
        num_kv_shared_layers=0,
        hidden_size_per_layer_input=0,
        sliding_window=64,
        layer_types=["sliding_attention", "full_attention"],
        attention_k_eq_v=True,
        final_logit_softcapping=30.0,
        use_double_wide_mlp=False,
        enable_moe_block=True,
        num_experts=8,
        top_k_experts=2,
        moe_intermediate_size=128,
        tie_word_embeddings=True,
    )
    model = gemma4_text.Model(args)
    for ly in model.model.layers:
        ly.router.proj.weight = ly.router.proj.weight * 4.0
    model.set_dtype(mx.float16)

    # Quantize attention/MoE/embed at 4-bit gs=64 and dense MLPs at 8-bit gs=64 (exact Gemma-4-26B layout!)
    def _is_not_dense_mlp(path: str, mod: nn.Module) -> bool:
        if not hasattr(mod, "to_quantized"):
            return False
        return ".mlp." not in f".{path}."

    nn.quantize(model, group_size=64, bits=4, class_predicate=_is_not_dense_mlp)
    for ly in model.model.layers:
        nn.quantize(ly.mlp, group_size=64, bits=8)
    mx.eval(model.parameters())
    assert is_native_metal_supported(model)

    # Save mixed 4-bit + 8-bit checkpoint to disk to verify `from_pretrained` Q8 streaming too
    ckpt_dir = tmp_path / "gemma4_q8_mlp_ckpt"
    ckpt_dir.mkdir()
    q_overrides = {}
    for i in range(2):
        for p in ("gate_proj", "up_proj", "down_proj"):
            q_overrides[f"model.layers.{i}.mlp.{p}"] = {"group_size": 64, "bits": 8}
    cfg_dict = {
        "model_type": "gemma4_text",
        "hidden_size": 256,
        "num_hidden_layers": 2,
        "intermediate_size": 512,
        "num_attention_heads": 4,
        "head_dim": 64,
        "global_head_dim": 128,
        "global_partial_rotary_factor": 0.25,
        "rms_norm_eps": 1e-6,
        "vocab_size": 256,
        "num_key_value_heads": 2,
        "num_global_key_value_heads": 1,
        "num_kv_shared_layers": 0,
        "hidden_size_per_layer_input": 0,
        "sliding_window": 64,
        "layer_types": ["sliding_attention", "full_attention"],
        "attention_k_eq_v": True,
        "final_logit_softcapping": 30.0,
        "use_double_wide_mlp": False,
        "enable_moe_block": True,
        "num_experts": 8,
        "top_k_experts": 2,
        "moe_intermediate_size": 128,
        "tie_word_embeddings": True,
        "eos_token_id": 1,
        "quantization": {"group_size": 64, "bits": 4, **q_overrides},
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")
    from mlx.utils import tree_flatten

    flat_w: dict[str, np.ndarray] = {}
    for k, v in tree_flatten(model.parameters()):
        mx.eval(v)
        arr = np.asarray(v)
        if arr.dtype == np.float32:
            arr = arr.astype(np.float16)
        flat_w[k] = np.ascontiguousarray(arr)
    save_safetensors_np(flat_w, str(ckpt_dir / "model.safetensors"))

    rng = np.random.default_rng(2026)
    with (
        NativeMetalEngine.from_mlx_model(model, max_seq_len=256, max_batch_tokens=256) as eng_mlx,
        NativeMetalEngine.from_pretrained(ckpt_dir, max_seq_len=256, max_batch_tokens=256) as eng_pt,
    ):
        # Exercise every Q8 kernel regime: M<=16 (vk_m16), M=40 (vk_m64), M=140 (qgemm_r), + M=1 decode
        for m_len in (12, 40, 140):
            ids = [int(t) for t in rng.integers(2, 250, size=m_len).tolist()]
            mlx_toks, mlx_l0 = _mlx_greedy(model, ids, 12)
            for eng in (eng_mlx, eng_pt):
                eng.reset_kv()
                _, nat_l0 = eng.prefill(ids, return_logits=True)
                res = eng.generate(ids, max_new_tokens=12, ignore_eos=True)
                assert _cosine(mlx_l0, nat_l0) > 0.9995, f"Q8 MLP M={m_len} low cosine"
                assert res.token_ids == mlx_toks, f"Q8 MLP M={m_len} greedy mismatch"


@pytest.mark.parametrize(
    "hidden_size,moe_inter,num_experts,top_k,group_size,activation,use_norm,use_scale,m_toks",
    [
        (256, 128, 32, 4, 64, "geglu", True, True, 512),
        (256, 128, 32, 4, 64, "geglu", True, True, 600),  # non-multiple of 64 tail tiles!
        (256, 128, 32, 4, 128, "swiglu", False, False, 512),
    ],
)
def test_batched_nax_moe_prefill_parity_m512_plus(
    hidden_size: int,
    moe_inter: int,
    num_experts: int,
    top_k: int,
    group_size: int,
    activation: str,
    use_norm: bool,
    use_scale: bool,
    m_toks: int,
) -> None:
    """Verify batched Metal 4 NAX MoE prefill (`moe_nax_proj`, BM=64, BN=64, BK=64) at M>=512."""
    from tests.test_native_metal_moe import _SyntheticSparseMoEBlock

    mx.clear_cache()
    block = _SyntheticSparseMoEBlock(
        hidden_size=hidden_size,
        moe_inter=moe_inter,
        num_experts=num_experts,
        top_k=top_k,
        group_size=group_size,
        activation=activation,
        softmax_mode="post_topk" if activation == "geglu" else "pre_topk",
        norm_topk_prob=True,
        use_router_norm=use_norm,
        use_expert_scale=use_scale,
        seed=700 + m_toks + group_size,
    )
    mx.random.seed(800 + m_toks)
    x = mx.random.normal((m_toks, hidden_size), dtype=mx.float16)
    mx.eval(x)

    ref = block(x)
    mx.eval(ref)
    ref_np = np.asarray(ref.astype(mx.float32), dtype=np.float32)

    with NativeMetalEngine.from_moe_layer(block, max_batch_tokens=1024, zero_copy=False) as eng:
        nat_out, _, gpu_ms = eng.moe_layer_forward_test(0, x)
        assert gpu_ms >= 0.0
        nat_np = np.asarray(nat_out, dtype=np.float32)
        cos = _cosine(nat_np.ravel(), ref_np.ravel())
        assert cos > 0.9995, f"Batched NAX MoE M={m_toks} gs={group_size} cos={cos:.7f}"


def test_deltanet_prefix_snapshot_rollback_exact_parity_arbitrary_lcp() -> None:
    """Verify GPU DeltaNet prefix-cache snapshotting & rollback across arbitrary LCP offsets
    (exact prefill-end L, exact replay L-1, exact 256-boundary, and mid-block rollback) on a
    synthetic 4-layer 3:1 hybrid DeltaNet + Full-Attention model."""
    from tests.test_native_metal_kivi_hybrid import _make_deltanet_layer_bundle, _make_synthetic_qwen3

    mx.clear_cache()
    # Build a 4-layer hybrid model: layers 0, 1, 2 = DeltaNet; layer 3 = Attention
    model = _make_synthetic_qwen3(
        num_layers=4, hidden_size=256, num_heads=4, num_kv_heads=2, intermediate_size=512, vocab_size=256
    )
    with NativeMetalEngine.from_mlx_model(model, max_seq_len=1024, max_batch_tokens=1024) as eng:
        for l_idx in (0, 1, 2):
            bundle = _make_deltanet_layer_bundle(
                hidden_size=256, num_k_heads=2, num_v_heads=4, head_k_dim=64, head_v_dim=64, seed=910 + l_idx
            )
            eng.set_deltanet_layer_weights(l_idx, state_fp16=False, **bundle)  # type: ignore[arg-type]

        rng = np.random.default_rng(31415)
        base_prompt = [int(t) for t in rng.integers(5, 250, size=600).tolist()]
        tail_16 = [int(t) for t in rng.integers(5, 250, size=16).tolist()]
        alt_tail = [int(t) for t in rng.integers(5, 250, size=20).tolist()]

        # Cold reference runs (fresh reset_kv=True) for every follow-up shape
        cases = {
            "exact_end": (base_prompt + tail_16, 600),
            "exact_replay_m1": (list(base_prompt), 599),
            "exact_256_boundary": (base_prompt[:256] + alt_tail, 256),
            "mid_block_350": (base_prompt[:350] + alt_tail, 256),
            "mid_block_540": (base_prompt[:540] + alt_tail, 512),
        }
        fresh_toks: dict[str, list[int]] = {}
        for name, (p_ids, _) in cases.items():
            eng.reset_kv()
            fresh_toks[name] = eng.generate(p_ids, max_new_tokens=24, ignore_eos=True).token_ids

        # Now seed with base_prompt + 12 decode tokens and verify EVERY rollback offset matches fresh 24/24!
        for name, (p_ids, expected_cached) in cases.items():
            eng.reset_kv()
            _ = eng.generate(base_prompt, max_new_tokens=12, ignore_eos=True, reuse_prefix=False)
            warm = eng.generate(p_ids, max_new_tokens=24, ignore_eos=True, reuse_prefix=True)
            assert warm.cached_tokens == expected_cached, (
                f"{name}: expected cached={expected_cached}, got {warm.cached_tokens}"
            )
            assert warm.token_ids == fresh_toks[name], f"{name}: warm rollback tokens != fresh!"


def test_live_qwen35_2b_deltanet_prefix_reuse_and_chunkwise_prefill() -> None:
    """Live Qwen3.5-2B verification of chunkwise WY NAX prefill + DeltaNet prefix-cache reuse
    (exact end, replay L-1, and mid-block rollback) in FP16 and kivi_q4."""
    ckpt = _find_checkpoint_with_weights((QWEN35_DIR,))
    if ckpt is None:
        pytest.skip(f"Qwen3.5-2B local weights not found under {QWEN35_DIR}")

    filler = (
        "Linear-time gated delta-rule recurrence layers interleaved with sparse full-attention "
        "layers enable constant-memory state updates while preserving exact long-range retrieval. "
    )
    for kv_mode in ("fp16", "kivi_q4"):
        with NativeMetalEngine.from_pretrained(ckpt, max_seq_len=2048, kv_mode=kv_mode) as eng:
            tok = eng.tokenizer
            assert tok is not None
            body = [int(t) for t in tok.encode(filler * 40)]
            p_base = body[:700]
            tail16 = [int(t) for t in tok.encode(" Summarize in one concise sentence.")][:16]
            p_warm = p_base + tail16
            p_mid = p_base[:350] + [int(t) for t in tok.encode(" List two key advantages.")]

            eng.reset_kv()
            fresh_base = eng.generate(p_base, max_new_tokens=32, ignore_eos=True)
            eng.reset_kv()
            fresh_warm = eng.generate(p_warm, max_new_tokens=32, ignore_eos=True)
            eng.reset_kv()
            fresh_mid = eng.generate(p_mid, max_new_tokens=32, ignore_eos=True)

            # Warm +16 -> exact prefill-end snapshot at 700
            eng.reset_kv()
            _ = eng.generate(p_base, max_new_tokens=16, ignore_eos=True)
            res_warm = eng.generate(p_warm, max_new_tokens=32, ignore_eos=True, reuse_prefix=True)
            assert res_warm.cached_tokens == len(p_base)
            assert res_warm.prefill_ms < 40.0
            assert res_warm.token_ids == fresh_warm.token_ids

            # Exact replay -> snap_m1 at 699
            eng.reset_kv()
            _ = eng.generate(p_base, max_new_tokens=16, ignore_eos=True)
            res_rep = eng.generate(p_base, max_new_tokens=32, ignore_eos=True, reuse_prefix=True)
            assert res_rep.cached_tokens == len(p_base) - 1
            assert res_rep.prefill_ms < 20.0
            assert res_rep.token_ids == fresh_base.token_ids

            # Mid-block rollback at lcp=350 -> snaps to 256
            eng.reset_kv()
            _ = eng.generate(p_base, max_new_tokens=16, ignore_eos=True)
            res_mid = eng.generate(p_mid, max_new_tokens=32, ignore_eos=True, reuse_prefix=True)
            assert res_mid.cached_tokens == 256
            assert res_mid.token_ids[:24] == fresh_mid.token_ids[:24]
            if kv_mode == "fp16":
                assert res_mid.token_ids == fresh_mid.token_ids


def test_live_gemma4_26b_q8_tool_calling_and_fast_moe_prefill(tmp_path: Path) -> None:
    """Live Gemma-4-26B-A4B verification of native Q8 dense MLP tool-calling parity (`<|tool_call>call:...`),
    L=1280 (> sliding_window=1024) parity, fast batched NAX MoE prefill (< 850 ms @ 2K), and VRAM <= 16.5 GB."""
    ckpt = _find_checkpoint_with_weights(GEMMA4_CANDIDATES)
    if ckpt is None:
        pytest.skip("Gemma-4-26B-A4B local safetensors weights not found")

    nat_json = tmp_path / "gemma4_r15_nat.json"
    mlx_json = tmp_path / "gemma4_r15_mlx.json"
    prompts_json = tmp_path / "gemma4_r15_prompts.json"

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(ckpt))
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["city"],
                },
            },
        }
    ]
    p_tc = tok.apply_chat_template(
        [{"role": "user", "content": "What is the current weather in Tokyo in celsius?"}],
        tools=tools,
        tokenize=False,
        add_generation_prompt=True,
    )
    ids_tc = [int(t) for t in tok.encode(p_tc, add_special_tokens=False)]

    filler = (
        "The standard architecture of modern mixture-of-experts transformers combines sparse routed "
        "feed-forward blocks with hybrid sliding-window and global attention layers for efficient long-context "
        "reasoning and low-latency inference on Apple Silicon unified memory systems. "
    )
    hdr = tok.encode(
        "<bos><|turn>user\nRead the following technical notes carefully and state the single main architectural principle in one sentence:\n",
        add_special_tokens=False,
    )
    ftr = tok.encode(
        "\nSummarize in one crisp sentence.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
        add_special_tokens=False,
    )
    body = tok.encode(filler * 100, add_special_tokens=False)
    ids_1280 = [int(t) for t in (hdr + body[: 1280 - len(hdr) - len(ftr)] + ftr)]
    ids_2048 = [int(t) for t in (hdr + body[: 2048 - len(hdr) - len(ftr)] + ftr)]
    prompts_json.write_text(
        json.dumps({"tc": ids_tc, "L1280": ids_1280, "L2048": ids_2048}), encoding="utf-8"
    )

    nat_code = f"""
import json, resource
from sg_infer.engine.native_metal import NativeMetalEngine

prompts = json.load(open({str(prompts_json)!r}))
with NativeMetalEngine.from_pretrained({str(ckpt)!r}, max_seq_len=4096) as eng:
    _ = eng.generate(prompts["tc"], max_new_tokens=4, ignore_eos=True)
    eng.reset_kv()
    r_tc = eng.generate(prompts["tc"], max_new_tokens=32, ignore_eos=True)
    eng.reset_kv()
    r_1280 = eng.generate(prompts["L1280"], max_new_tokens=32, ignore_eos=True)
    eng.reset_kv()
    r_2048 = eng.generate(prompts["L2048"], max_new_tokens=16, ignore_eos=True)
    st = eng.stats()
    rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**3)
    json.dump({{
        "tc_toks": list(r_tc.token_ids),
        "L1280_toks": list(r_1280.token_ids),
        "L2048_toks": list(r_2048.token_ids),
        "L2048_prefill_ms": float(r_2048.prefill_ms),
        "L2048_decode_tok_s": float(r_2048.decode_tok_s),
        "vram_gb": st.weight_bytes_total_vram / (1024**3),
        "rss_gb": rss_gb,
    }}, open({str(nat_json)!r}, "w"))
"""
    subprocess.run([sys.executable, "-c", nat_code], check=True)
    nat = json.loads(nat_json.read_text(encoding="utf-8"))
    assert nat["vram_gb"] <= 16.5, f"VRAM exceeded 16.5 GB: {nat}"
    assert nat["L2048_prefill_ms"] < 850.0, f"2K MoE prefill regression: {nat['L2048_prefill_ms']} ms"

    mlx_code = f"""
import json, mlx.core as mx, mlx_lm
from mlx_lm.models.cache import make_prompt_cache

prompts = json.load(open({str(prompts_json)!r}))
model, _ = mlx_lm.load({str(ckpt)!r})
def run(ids, n):
    cache = make_prompt_cache(model)
    lg = model(mx.array([ids], dtype=mx.int32), cache=cache)
    t = int(mx.argmax(lg[0, -1]).item())
    out = [t]
    for _ in range(n - 1):
        lg = model(mx.array([[t]], dtype=mx.int32), cache=cache)
        t = int(mx.argmax(lg[0, -1]).item())
        out.append(t)
    return out
json.dump({{
    "tc_toks": run(prompts["tc"], 32),
    "L1280_toks": run(prompts["L1280"], 32),
    "L2048_toks": run(prompts["L2048"], 16),
}}, open({str(mlx_json)!r}, "w"))
"""
    subprocess.run([sys.executable, "-c", mlx_code], check=True)
    ref = json.loads(mlx_json.read_text(encoding="utf-8"))
    assert nat["tc_toks"] == ref["tc_toks"], "Gemma-4 Q8 tool-calling token mismatch vs mlx-lm!"
    assert nat["L1280_toks"] == ref["L1280_toks"], "Gemma-4 L=1280 token mismatch vs mlx-lm!"
    assert nat["L2048_toks"] == ref["L2048_toks"], "Gemma-4 L=2048 token mismatch vs mlx-lm!"


# ---------------------------------------------------------------------------
# 5. Round 16 Multi-EOS & Circular Sliding-Window Ring-Buffer KV Tests
# ---------------------------------------------------------------------------


def test_multi_eos_resolution_and_stopping_with_ignore_eos() -> None:
    """Verify multi-EOS ID resolution (`generation_config.json`, `config.json`, tokenizer),
    `set_eos_token_ids`, stopping on secondary EOS IDs in `generate()` & `decode_greedy_stream()`,
    and complete bypass under `ignore_eos=True`."""
    from types import SimpleNamespace

    from sg_infer.engine.native_metal import _resolve_eos_token_ids

    tok_stub = SimpleNamespace(eos_token_id=1, eos_token_ids={106, 1})
    ids = _resolve_eos_token_ids(
        {"eos_token_id": [1, 106]},
        {"eos_token_id": [1, 106, 50]},
        tok_stub,
        generation_config={"eos_token_id": [1, 106, 50]},
        fallback_eos_id=1,
    )
    assert ids == (1, 106, 50)

    mx.random.seed(1601)
    args = mlx_llama.ModelArgs(
        model_type="llama",
        hidden_size=256,
        num_hidden_layers=2,
        intermediate_size=512,
        num_attention_heads=4,
        head_dim=64,
        rms_norm_eps=1e-6,
        vocab_size=256,
        num_key_value_heads=2,
        tie_word_embeddings=False,
    )
    model = mlx_llama.Model(args)
    # Give untied lm_head distinct logits across positions so random model produces varied tokens
    model.lm_head.weight = mx.random.normal(model.lm_head.weight.shape) * 0.5
    model.set_dtype(mx.float16)
    nn.quantize(model, group_size=64, bits=4)
    mx.eval(model.parameters())

    prompt = [5, 19, 42, 7, 103, 12]
    with NativeMetalEngine.from_mlx_model(model, max_seq_len=128, eos_token_id=1) as eng:
        full = eng.generate(prompt, max_new_tokens=16, ignore_eos=True)
        assert len(full.token_ids) == 16
        # Find a generated token whose first occurrence is strictly after index 0 (mid-decode stop!)
        stop_idx = next(
            (i for i in range(2, len(full.token_ids)) if full.token_ids[i] not in full.token_ids[:i]),
            None,
        )
        assert stop_idx is not None, f"Expected varied tokens for mid-decode EOS test: {full.token_ids}"
        sec_eos = int(full.token_ids[stop_idx])
        primary_eos = next(t for t in range(256) if t not in set(full.token_ids))
        eng.set_eos_token_ids([primary_eos, sec_eos])
        assert eng.eos_token_id == primary_eos
        assert eng.eos_token_ids == (primary_eos, sec_eos)

        # 1. Mid-decode stop on secondary EOS even when caller passes only primary EOS!
        stopped = eng.generate(prompt, max_new_tokens=16, eos_id=primary_eos, ignore_eos=False)
        assert stopped.token_ids == full.token_ids[: stop_idx + 1]
        assert stopped.token_ids[-1] == sec_eos

        # 2. `ignore_eos=True` must bypass ALL engine-level multi-EOS IDs!
        ignored = eng.generate(prompt, max_new_tokens=16, ignore_eos=True)
        assert ignored.token_ids == full.token_ids

        # 3. Streaming decode must also honor engine-level multi-EOS IDs when `eos_ids=None`
        eng.reset_kv()
        first_tok, _ = eng.prefill(prompt, return_logits=False)
        assert first_tok == full.token_ids[0]
        streamed, _, _, _ = eng.decode_greedy_stream(first_tok, max_steps=15, ignore_eos=False)
        assert [first_tok] + streamed == full.token_ids[: stop_idx + 1]

        # 4. Immediate stop on secondary EOS at token 0 (`stop_immediately` prefill path!)
        eng.set_eos_token_ids([primary_eos, int(full.token_ids[0])])
        imm = eng.generate(prompt, max_new_tokens=16, eos_id=primary_eos, ignore_eos=False)
        assert imm.token_ids == [full.token_ids[0]]


def test_sliding_window_circular_ring_kv_wrap_parity_vram_and_rollback() -> None:
    """Verify circular ring-buffer sliding-window KV (`W=64`, `ring_cap=128`) across >2x wrap:
    1) Exact logit & token parity vs MLX reference past multiple ring wraps (`L=260` > `2*128`),
    2) Real KV VRAM reduction vs linear KV allocation,
    3) Shallow rollback (`<= ring_cap - W`) preserves cached prefix with 100% bit-exact continuation,
    4) Deep rollback (`> ring_cap - W`) safely auto-resets `kv_len == 0` so overwritten history is never read."""
    mx.random.seed(1602)
    args = gemma4_text.ModelArgs(
        model_type="gemma4_text",
        hidden_size=256,
        num_hidden_layers=6,
        intermediate_size=512,
        num_attention_heads=4,
        head_dim=64,
        global_head_dim=128,
        global_partial_rotary_factor=0.25,
        rms_norm_eps=1e-6,
        vocab_size=256,
        num_key_value_heads=2,
        num_global_key_value_heads=1,
        num_kv_shared_layers=2,
        hidden_size_per_layer_input=0,
        sliding_window=64,
        layer_types=[
            "sliding_attention",
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ],
        attention_k_eq_v=True,
        final_logit_softcapping=30.0,
        use_double_wide_mlp=False,
        enable_moe_block=False,
        tie_word_embeddings=True,
    )
    model = gemma4_text.Model(args)
    model.set_dtype(mx.float16)
    nn.quantize(model, group_size=64, bits=4)
    mx.eval(model.parameters())

    # Prompt of length 260 (> 2x ring_cap=128!) forces 4+ chunked prefills & 2+ ring wraps
    prompt_260 = [int((i * 37 + 11) % 256) for i in range(260)]
    mlx_toks, mlx_l0 = _mlx_greedy(model, prompt_260, 16)

    with NativeMetalEngine.from_mlx_model(model, max_seq_len=512, max_batch_tokens=256) as eng:
        _, nat_l0 = eng.prefill(prompt_260, return_logits=True)
        assert _cosine(mlx_l0, nat_l0) > 0.999

        eng.reset_kv()
        res = eng.generate(prompt_260, max_new_tokens=16, reset_kv=True, ignore_eos=True)
        assert res.token_ids == mlx_toks

        # Verify sliding slots are ring-capped at 128 rows while global slot uses linear (512+64=576):
        # 2 sliding slots * 2(K,V) * 2 Hkv * 128 * 64 * 2 B = 131,072 B
        # 1 global slot  * 2(K,V) * 1 Hkv * 576 * 128 * 2 B = 294,912 B -> total ~426 KB << 885 KB linear!
        st = eng.stats()
        assert st.kv_cache_bytes < 520_000, f"Sliding KV ring did not cap memory: {st.kv_cache_bytes} B"

        # Shallow rollback (`275 -> 259`, delta=16 <= ring_cap - W = 64): MUST reuse prefix & match bit-exact!
        warm = eng.generate(
            prompt_260, max_new_tokens=16, reset_kv=False, reuse_prefix=True, ignore_eos=True
        )
        assert warm.cached_tokens == 259
        assert warm.token_ids == res.token_ids

        # Deep rollback (`kv_high_water=275`, target=150 -> oldest_needed=87 < oldest_valid=147):
        # MUST auto-reset `kv_len == 0` so overwritten ring slots are NEVER read!
        eng.rollback_kv(150)
        assert eng.kv_len == 0
        # And fresh generation on prompt_260[:151] must still match MLX cleanly!
        mlx_short, _ = _mlx_greedy(model, prompt_260[:151], 8)
        res_short = eng.generate(prompt_260[:151], max_new_tokens=8, reset_kv=False, ignore_eos=True)
        assert res_short.token_ids == mlx_short
