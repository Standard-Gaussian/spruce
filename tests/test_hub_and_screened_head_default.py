"""Pure-CPU tests for `sg_infer/hub.py`, screened Q8 `head_mode="auto"`, and `server/app.py` wiring."""

from __future__ import annotations

import inspect
import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import huggingface_hub
import numpy as np
import pytest
from safetensors.numpy import save_file as save_safetensors_np

from sg_infer import hub as hub_mod
from sg_infer.engine import native_metal as nm_mod
from sg_infer.engine.native_metal import (
    SG_HEAD_Q4_ARGMAX,
    SG_HEAD_Q8_ARGMAX,
    SG_HEAD_SCREEN_FP16,
    SG_HEAD_SCREEN_Q8,
    SG_QUANT_Q4_0,
    SG_QUANT_Q4_AFFINE,
    NativeMetalEngine,
    _coerce_head_mode,
    resolve_auto_head_mode,
)
from sg_infer.server import app as server_app_mod


def _populate_fake_model_dir(root: Path, *, with_drafter: bool = False) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps({"model_type": "gemma4"}), encoding="utf-8")
    (root / "model-00001-of-00001.safetensors").write_bytes(b"stub-weights")
    if with_drafter:
        drafter = root / "drafter"
        drafter.mkdir(parents=True, exist_ok=True)
        (drafter / "model.safetensors").write_bytes(b"stub-drafter")
    return root


def _populate_fake_drafter_dir(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps({"d_model": 2816}), encoding="utf-8")
    (root / "model.safetensors").write_bytes(b"stub-drafter")
    return root


def _gemma4_cfg(
    *,
    embed_bits: int | None = 8,
    embed_gs: int = 64,
    top_bits: int = 4,
    top_gs: int = 64,
    tie_word_embeddings: bool = True,
    hidden_size: int = 256,
    vocab_size: int = 64,
    quant_mode: str = "affine",
) -> dict[str, Any]:
    quant: dict[str, Any] = {"bits": top_bits, "group_size": top_gs, "mode": quant_mode}
    if embed_bits is not None:
        quant["language_model.model.embed_tokens"] = {
            "bits": embed_bits,
            "group_size": embed_gs,
            "mode": quant_mode,
        }
    return {
        "architectures": ["Gemma4ForConditionalGeneration"],
        "model_type": "gemma4",
        "tie_word_embeddings": tie_word_embeddings,
        "text_config": {
            "model_type": "gemma4_text",
            "hidden_size": hidden_size,
            "num_hidden_layers": 2,
            "intermediate_size": 512,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_global_key_value_heads": 1,
            "head_dim": 64,
            "global_head_dim": 128,
            "vocab_size": vocab_size,
            "rms_norm_eps": 1e-6,
            "sliding_window": 64,
            "layer_types": ["sliding_attention", "full_attention"],
            "attention_k_eq_v": True,
            "final_logit_softcapping": 30.0,
            "enable_moe_block": True,
            "num_experts": 8,
            "top_k_experts": 2,
            "moe_intermediate_size": 128,
            "tie_word_embeddings": tie_word_embeddings,
        },
        "quantization": quant,
    }


def _llama_cfg(
    *,
    embed_bits: int = 8,
    embed_gs: int = 64,
    tie_word_embeddings: bool = True,
    hidden_size: int = 256,
) -> dict[str, Any]:
    return {
        "model_type": "llama",
        "hidden_size": hidden_size,
        "intermediate_size": 512,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "vocab_size": 64,
        "tie_word_embeddings": tie_word_embeddings,
        "quantization": {
            "bits": 4,
            "group_size": 64,
            "mode": "affine",
            "model.embed_tokens": {"bits": embed_bits, "group_size": embed_gs},
        },
    }


def _qwen3_cfg(*, embed_bits: int = 8, embed_gs: int = 64) -> dict[str, Any]:
    return {
        "model_type": "qwen3",
        "hidden_size": 512,
        "intermediate_size": 1024,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "vocab_size": 64,
        "tie_word_embeddings": True,
        "quantization": {
            "bits": 4,
            "group_size": 64,
            "mode": "affine",
            "model.embed_tokens": {"bits": embed_bits, "group_size": embed_gs},
        },
    }


def _qwen35_cfg(*, embed_bits: int = 8, embed_gs: int = 64) -> dict[str, Any]:
    return {
        "model_type": "qwen3_5_text",
        "hidden_size": 512,
        "intermediate_size": 1024,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "linear_num_key_heads": 4,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 64,
        "linear_value_head_dim": 64,
        "vocab_size": 64,
        "tie_word_embeddings": True,
        "quantization": {
            "bits": 4,
            "group_size": 64,
            "mode": "affine",
            "model.embed_tokens": {"bits": embed_bits, "group_size": embed_gs},
        },
    }


def _write_q_embed_safetensors(
    sf_path: Path,
    *,
    prefix: str = "language_model.model.embed_tokens",
    vocab_size: int = 64,
    hidden_size: int = 256,
    bits: int = 8,
    group_size: int = 64,
    quantized: bool = True,
) -> None:
    if quantized:
        packed_cols = hidden_size // (32 // bits)
        n_groups = hidden_size // group_size
        tensors = {
            f"{prefix}.weight": np.zeros((vocab_size, packed_cols), dtype=np.uint32),
            f"{prefix}.scales": np.ones((vocab_size, n_groups), dtype=np.float16),
            f"{prefix}.biases": np.zeros((vocab_size, n_groups), dtype=np.float16),
        }
    else:
        tensors = {
            f"{prefix}.weight": np.zeros((vocab_size, hidden_size), dtype=np.float16),
        }
    save_safetensors_np(tensors, str(sf_path))


# ---------------------------------------------------------------------------
# 1. Hub Resolution, Aliases, Bundled Drafter, Local Caches & Error Formatting
# ---------------------------------------------------------------------------


def test_hub_aliases_and_spruce_env_dirs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("SPRUCE_MODEL_DIR", raising=False)
    monkeypatch.delenv("SPRUCE_LIB_DIR", raising=False)

    assert hub_mod.DEFAULT_MAPLE_REPO_ID == "standardgaussian/maple-26b-mlx"
    assert hub_mod.get_spruce_cache_dir() == tmp_path / ".cache" / "spruce"
    assert hub_mod.get_default_maple_dir() == (
        tmp_path / ".cache" / "spruce" / "models" / "maple-26b-mlx"
    )
    assert hub_mod.get_spruce_lib_dir() == tmp_path / ".cache" / "spruce" / "lib"

    for alias in (
        None,
        "",
        "   ",
        "maple",
        "Maple",
        "maple-26b",
        "maple-26b-mlx",
        "standardgaussian/maple-26b-mlx",
    ):
        assert hub_mod.is_default_maple_ref(alias) is True

    for explicit in ("/tmp/my-model", "Qwen/Qwen3-4B", "gemma-4-26b-custom"):
        assert hub_mod.is_default_maple_ref(explicit) is False

    custom_model_dir = tmp_path / "custom_models" / "maple"
    custom_lib_dir = tmp_path / "custom_lib"
    monkeypatch.setenv("SPRUCE_MODEL_DIR", str(custom_model_dir))
    monkeypatch.setenv("SPRUCE_LIB_DIR", str(custom_lib_dir))
    assert hub_mod.get_default_maple_dir() == custom_model_dir
    assert hub_mod.get_spruce_lib_dir() == custom_lib_dir

    # Sidecar-only directory is NOT treated as a populated model directory
    sidecar_only = tmp_path / "sidecar_only"
    sidecar_only.mkdir()
    (sidecar_only / "config.json").write_text("{}", encoding="utf-8")
    (sidecar_only / "screened_lm_head.safetensors").write_bytes(b"sidecar")
    assert hub_mod.is_valid_model_dir(sidecar_only) is False


def test_hub_spruce_model_dir_cache_hit_and_bundled_drafter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("SG_DEFAULT_MODEL", raising=False)
    monkeypatch.delenv("SG_DEFAULT_DRAFTER", raising=False)

    cache_dir = _populate_fake_model_dir(tmp_path / "spruce_maple", with_drafter=True)
    monkeypatch.setenv("SPRUCE_MODEL_DIR", str(cache_dir))

    with patch.object(huggingface_hub, "snapshot_download") as mock_dl:
        for ref in (None, "maple", "standardgaussian/maple-26b-mlx"):
            model_path, drafter_path = hub_mod.resolve_maple_model(model=ref)
            assert model_path == str(cache_dir)
            assert drafter_path == str(cache_dir / "drafter")
        mock_dl.assert_not_called()

        # Explicit empty string disables bundled drafter
        _, disabled_drafter = hub_mod.resolve_maple_model(model="maple", drafter_path="")
        assert disabled_drafter is None

        # Explicit custom drafter overrides bundled drafter
        custom_drafter = _populate_fake_drafter_dir(tmp_path / "custom_drafter")
        _, chosen_drafter = hub_mod.resolve_maple_model(
            model="maple", drafter_path=str(custom_drafter)
        )
        assert chosen_drafter == str(custom_drafter)

    # Hermetic SPRUCE_MODEL_DIR without bundled drafter ignores $SG_DEFAULT_DRAFTER
    fallback_drafter = _populate_fake_drafter_dir(tmp_path / "fallback_drafter")
    monkeypatch.setenv("SG_DEFAULT_DRAFTER", str(fallback_drafter))
    no_drafter_dir = _populate_fake_model_dir(tmp_path / "spruce_no_drafter", with_drafter=False)
    monkeypatch.setenv("SPRUCE_MODEL_DIR", str(no_drafter_dir))
    with patch.object(huggingface_hub, "snapshot_download") as mock_dl:
        model_path, drafter_path = hub_mod.resolve_maple_model(model="maple")
        assert model_path == str(no_drafter_dir)
        assert drafter_path is None
        mock_dl.assert_not_called()


def test_hub_local_sg_infer_cache_and_sg_default_env_fallbacks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("SPRUCE_MODEL_DIR", raising=False)
    monkeypatch.delenv("SG_DEFAULT_MODEL", raising=False)
    monkeypatch.delenv("SG_DEFAULT_DRAFTER", raising=False)

    legacy_dir = _populate_fake_model_dir(
        tmp_path / ".cache" / "sg-infer" / "models" / "maple-26b-mlx",
        with_drafter=True,
    )

    with patch.object(huggingface_hub, "snapshot_download") as mock_dl:
        model_path, drafter_path = hub_mod.resolve_maple_model(model=None)
        assert model_path == str(legacy_dir)
        assert drafter_path == str(legacy_dir / "drafter")
        mock_dl.assert_not_called()

        # $SG_DEFAULT_MODEL and $SG_DEFAULT_DRAFTER take precedence when SPRUCE_MODEL_DIR is unset
        env_model = _populate_fake_model_dir(tmp_path / "env_maple", with_drafter=False)
        env_drafter = _populate_fake_drafter_dir(tmp_path / "env_drafter")
        monkeypatch.setenv("SG_DEFAULT_MODEL", str(env_model))
        monkeypatch.setenv("SG_DEFAULT_DRAFTER", str(env_drafter))
        m2, d2 = hub_mod.resolve_maple_model(model="maple")
        assert m2 == str(env_model)
        assert d2 == str(env_drafter)
        mock_dl.assert_not_called()

        # Explicit non-default local model does NOT inherit Maple's fallback drafter unless bundled
        other_model = _populate_fake_model_dir(tmp_path / "other_qwen", with_drafter=False)
        m3, d3 = hub_mod.resolve_maple_model(model=str(other_model))
        assert m3 == str(other_model)
        assert d3 is None
        mock_dl.assert_not_called()


def test_hub_cache_miss_download_and_error_formatting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("SG_DEFAULT_MODEL", raising=False)
    monkeypatch.delenv("SG_DEFAULT_DRAFTER", raising=False)

    cache_dir = tmp_path / "missing_maple"
    monkeypatch.setenv("SPRUCE_MODEL_DIR", str(cache_dir))
    monkeypatch.setenv("HF_TOKEN", "hf_test_tok")

    # auto_download=False returns target path without touching Hub
    with patch.object(huggingface_hub, "snapshot_download") as mock_dl:
        m_no_dl, d_no_dl = hub_mod.resolve_maple_model(model=None, auto_download=False)
        assert m_no_dl == str(cache_dir)
        assert d_no_dl is None
        mock_dl.assert_not_called()

    # auto_download=True invokes snapshot_download, logs status, and detects bundled drafter
    calls: list[dict[str, Any]] = []

    def _fake_download(*, repo_id: str, local_dir: str, token: Any = None, **kw: Any) -> str:
        calls.append({"repo_id": repo_id, "local_dir": local_dir, "token": token, **kw})
        _populate_fake_model_dir(Path(local_dir), with_drafter=True)
        return local_dir

    buf = io.StringIO()
    with patch.object(huggingface_hub, "snapshot_download", side_effect=_fake_download):
        m_dl, d_dl = hub_mod.resolve_maple_model(model="maple", auto_download=True, status_stream=buf)

    assert len(calls) == 1
    assert calls[0]["repo_id"] == hub_mod.DEFAULT_MAPLE_REPO_ID
    assert calls[0]["local_dir"] == str(cache_dir)
    assert calls[0]["token"] == "hf_test_tok"
    assert m_dl == str(cache_dir)
    assert d_dl == str(cache_dir / "drafter")
    assert "Downloading Maple 26B MLX (~15.5 GB)" in buf.getvalue()

    # Error formatting checks
    class GatedRepoError(RuntimeError):
        pass

    class RepositoryNotFoundError(RuntimeError):
        pass

    cases: list[tuple[Exception, tuple[str, ...]]] = [
        (GatedRepoError("401 Unauthorized"), ("authentication", "HF_TOKEN", "--model")),
        (RepositoryNotFoundError("404 Not Found"), ("HTTP 404", "not found", "--model")),
        (ConnectionError("Temporary failure in name resolution"), ("network error", "--model")),
        (TimeoutError("Read timed out"), ("network error", "--model")),
        (RuntimeError("unexpected disk quota failure"), ("unexpected disk quota failure", "--model")),
    ]
    missing_dir = tmp_path / "still_missing"
    monkeypatch.setenv("SPRUCE_MODEL_DIR", str(missing_dir))
    for exc, expected_fragments in cases:
        with (
            patch.object(huggingface_hub, "snapshot_download", side_effect=exc),
            pytest.raises(hub_mod.ModelDownloadError) as exc_info,
        ):
            hub_mod.resolve_maple_model(model="maple", status_stream=io.StringIO())
        msg = str(exc_info.value)
        for frag in expected_fragments:
            assert frag in msg


# ---------------------------------------------------------------------------
# 2. Pure-CPU `resolve_auto_head_mode` & `from_pretrained` Default `"auto"`
# ---------------------------------------------------------------------------


def test_resolve_auto_head_mode_gemma4_q8_with_and_without_sidecar(tmp_path: Path) -> None:
    # 1. Config-only Q8-embed Gemma-4 (no safetensors files on disk yet) -> "screen_q8"
    cfg_q8 = _gemma4_cfg(embed_bits=8, embed_gs=64)
    cfg_only_dir = tmp_path / "gemma4_cfg_only"
    cfg_only_dir.mkdir()
    (cfg_only_dir / "config.json").write_text(json.dumps(cfg_q8), encoding="utf-8")
    assert resolve_auto_head_mode(cfg_only_dir) == "screen_q8"
    assert resolve_auto_head_mode(cfg_only_dir, cfg_dict=cfg_q8) == "screen_q8"

    # 2. Real safetensors Q8-embed Gemma-4 WITHOUT screened_lm_head.safetensors -> "screen_q8"
    weights_dir = tmp_path / "gemma4_q8_weights"
    weights_dir.mkdir()
    (weights_dir / "config.json").write_text(json.dumps(cfg_q8), encoding="utf-8")
    _write_q_embed_safetensors(
        weights_dir / "model.safetensors",
        prefix="language_model.model.embed_tokens",
        vocab_size=64,
        hidden_size=256,
        bits=8,
        group_size=64,
    )
    assert resolve_auto_head_mode(weights_dir) == "screen_q8"

    # 3. Same Q8-embed Gemma-4 WITH screened_lm_head.safetensors present -> "screen_q8"
    (weights_dir / "screened_lm_head.safetensors").write_bytes(b"stub-sidecar")
    assert resolve_auto_head_mode(weights_dir) == "screen_q8"

    # 4. Sharded Q8-embed Gemma-4 via model.safetensors.index.json -> "screen_q8"
    sharded_dir = tmp_path / "gemma4_q8_sharded"
    sharded_dir.mkdir()
    (sharded_dir / "config.json").write_text(json.dumps(cfg_q8), encoding="utf-8")
    shard_name = "model-00001-of-00006.safetensors"
    _write_q_embed_safetensors(
        sharded_dir / shard_name,
        prefix="language_model.model.embed_tokens",
        vocab_size=64,
        hidden_size=256,
        bits=8,
        group_size=64,
    )
    (sharded_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "language_model.model.embed_tokens.weight": shard_name,
                    "language_model.model.embed_tokens.scales": shard_name,
                    "language_model.model.embed_tokens.biases": shard_name,
                }
            }
        ),
        encoding="utf-8",
    )
    assert resolve_auto_head_mode(sharded_dir) == "screen_q8"


def test_resolve_auto_head_mode_q4_unquantized_and_adapter_guards(tmp_path: Path) -> None:
    # 1. Q4-embed Gemma-4 (config-only and real Q4 safetensors) -> "q4_argmax"
    cfg_q4 = _gemma4_cfg(embed_bits=None, top_bits=4, top_gs=64)
    q4_dir = tmp_path / "gemma4_q4"
    q4_dir.mkdir()
    (q4_dir / "config.json").write_text(json.dumps(cfg_q4), encoding="utf-8")
    assert resolve_auto_head_mode(q4_dir) == "q4_argmax"
    _write_q_embed_safetensors(
        q4_dir / "model.safetensors",
        prefix="language_model.model.embed_tokens",
        vocab_size=64,
        hidden_size=256,
        bits=4,
        group_size=64,
    )
    assert resolve_auto_head_mode(q4_dir) == "q4_argmax"

    # 2. Unquantized FP16/BF16 embed_tokens (no scales/biases) -> "q4_argmax"
    unq_dir = tmp_path / "gemma4_unquant"
    unq_dir.mkdir()
    cfg_q8 = _gemma4_cfg(embed_bits=8, embed_gs=64)
    (unq_dir / "config.json").write_text(json.dumps(cfg_q8), encoding="utf-8")
    _write_q_embed_safetensors(
        unq_dir / "model.safetensors",
        prefix="language_model.model.embed_tokens",
        vocab_size=64,
        hidden_size=256,
        quantized=False,
    )
    assert resolve_auto_head_mode(unq_dir) == "q4_argmax"

    # 3. Wrong group_size (128), non-affine quant_mode (SG_QUANT_Q4_0), untied head -> "q4_argmax"
    cfg_gs128 = _gemma4_cfg(embed_bits=8, embed_gs=128)
    assert resolve_auto_head_mode(tmp_path / "gs128", cfg_dict=cfg_gs128) == "q4_argmax"
    assert (
        resolve_auto_head_mode(tmp_path / "q40", cfg_dict=cfg_q8, quant_mode=SG_QUANT_Q4_0)
        == "q4_argmax"
    )
    cfg_untied = _gemma4_cfg(embed_bits=8, embed_gs=64, tie_word_embeddings=False)
    assert resolve_auto_head_mode(tmp_path / "untied", cfg_dict=cfg_untied) == "q4_argmax"

    # 4. Llama adapter supports SG_HEAD_SCREEN_Q8: Q8 -> "screen_q8", Q4 -> "q4_argmax"
    assert resolve_auto_head_mode(tmp_path / "llama_q8", cfg_dict=_llama_cfg(embed_bits=8)) == "screen_q8"
    assert resolve_auto_head_mode(tmp_path / "llama_q4", cfg_dict=_llama_cfg(embed_bits=4)) == "q4_argmax"

    # 5. Qwen3 & Qwen3.5 adapters do NOT implement SG_HEAD_SCREEN_Q8 -> always "q4_argmax"
    assert resolve_auto_head_mode(tmp_path / "qwen3_q8", cfg_dict=_qwen3_cfg(embed_bits=8)) == "q4_argmax"
    assert resolve_auto_head_mode(tmp_path / "qwen35_q8", cfg_dict=_qwen35_cfg(embed_bits=8)) == "q4_argmax"


def test_from_pretrained_default_auto_and_explicit_head_modes(tmp_path: Path) -> None:
    # Default signature is head_mode="auto"
    sig = inspect.signature(NativeMetalEngine.from_pretrained)
    assert sig.parameters["head_mode"].default == "auto"

    # Explicit _coerce_head_mode codes & strings remain unchanged
    assert _coerce_head_mode("q4_argmax") == SG_HEAD_Q4_ARGMAX
    assert _coerce_head_mode("screen_fp16") == SG_HEAD_SCREEN_FP16
    assert _coerce_head_mode("screen_q8") == SG_HEAD_SCREEN_Q8
    assert _coerce_head_mode("q8_argmax") == SG_HEAD_Q8_ARGMAX
    for code in (SG_HEAD_Q4_ARGMAX, SG_HEAD_SCREEN_FP16, SG_HEAD_SCREEN_Q8, SG_HEAD_Q8_ARGMAX):
        assert _coerce_head_mode(code) == code
    with pytest.raises(ValueError, match="Unsupported head_mode"):
        _coerce_head_mode("auto")
    with pytest.raises(ValueError, match="Unsupported head_mode"):
        _coerce_head_mode("bogus")
    with pytest.raises(ValueError, match="Unsupported head_mode"):
        NativeMetalEngine.from_pretrained(tmp_path / "does_not_exist", head_mode="bogus")

    q8_dir = tmp_path / "gemma4_q8_fp"
    q8_dir.mkdir()
    (q8_dir / "config.json").write_text(json.dumps(_gemma4_cfg(embed_bits=8)), encoding="utf-8")

    q4_dir = tmp_path / "gemma4_q4_fp"
    q4_dir.mkdir()
    (q4_dir / "config.json").write_text(json.dumps(_gemma4_cfg(embed_bits=None)), encoding="utf-8")

    recorded: list[dict[str, Any]] = []

    class _FakeStreamer:
        def __init__(self, model_dir: Path) -> None:
            self.model_dir = model_dir

    def _fake_load_from_pretrained(self: Any, engine_cls: Any, **kwargs: Any) -> Any:
        recorded.append(
            {
                "head_mode": kwargs["head_mode"],
                "quant_mode": kwargs["quant_mode"],
                "certify_margin": getattr(kwargs["streamer"], "_screen_q8_certify_margin", None),
                "model_dir": kwargs["model_dir"],
            }
        )
        return SimpleNamespace(
            eos_token_id=1,
            eos_token_ids=[1],
            set_eos_token_ids=lambda ids: None,
        )

    with (
        patch.object(nm_mod, "_SafetensorsStreamer", _FakeStreamer),
        patch.object(nm_mod, "_load_tokenizer", return_value=SimpleNamespace(eos_token_id=1)),
        patch.object(nm_mod.Gemma4NativeAdapter, "load_from_pretrained", _fake_load_from_pretrained),
    ):
        # Default "auto" selects SG_HEAD_SCREEN_Q8 on Q8-embed Gemma-4 and SG_HEAD_Q4_ARGMAX on Q4
        NativeMetalEngine.from_pretrained(q8_dir, screen_q8_certify_margin=1.05)
        NativeMetalEngine.from_pretrained(q4_dir)
        # Explicit overrides remain 100% honored
        NativeMetalEngine.from_pretrained(q8_dir, head_mode="q4_argmax")
        NativeMetalEngine.from_pretrained(q8_dir, head_mode="q8_argmax")
        NativeMetalEngine.from_pretrained(q4_dir, head_mode=SG_HEAD_SCREEN_Q8)

    assert [r["head_mode"] for r in recorded] == [
        SG_HEAD_SCREEN_Q8,
        SG_HEAD_Q4_ARGMAX,
        SG_HEAD_Q4_ARGMAX,
        SG_HEAD_Q8_ARGMAX,
        SG_HEAD_SCREEN_Q8,
    ]
    assert recorded[0]["certify_margin"] == pytest.approx(1.05)
    assert recorded[0]["quant_mode"] == SG_QUANT_Q4_AFFINE


# ---------------------------------------------------------------------------
# 3. `server/app.py` (`MLXLocalBackend`) Head Mode & Certify Margin Wiring
# ---------------------------------------------------------------------------


def test_server_app_passes_auto_head_mode_and_certify_margin(tmp_path: Path) -> None:
    model_dir = _populate_fake_model_dir(tmp_path / "maple_server_mock", with_drafter=False)
    drafter_dir = _populate_fake_drafter_dir(tmp_path / "tree_drafter_mock")

    fp_calls: list[dict[str, Any]] = []

    def _fake_from_pretrained(target: str, **kwargs: Any) -> Any:
        fp_calls.append({"target": target, **kwargs})
        return SimpleNamespace(
            tokenizer=SimpleNamespace(eos_token_id=1, eos_token_ids=[1]),
            eos_token_id=1,
            eos_token_ids=[1],
            stats=lambda: SimpleNamespace(weight_bytes_total_vram=1024),
            reset_kv=lambda: None,
            close=lambda: None,
        )

    import sg_infer.engine.speculative.dflash_tree_v2_mlx as drafter_mod

    with (
        patch.object(
            server_app_mod,
            "_can_load_native_metal_pretrained_dir",
            return_value=(True, "gemma4"),
        ),
        patch.object(
            server_app_mod.NativeMetalEngine,
            "from_pretrained",
            side_effect=_fake_from_pretrained,
        ),
        patch.object(drafter_mod, "load_dflash_tree_v2_mlx", return_value="fake_drafter"),
        patch.object(drafter_mod, "DFlashTreeV2NativeSpecDecoder", lambda eng, dr, **kw: SimpleNamespace(**kw)),
    ):
        # 1. With tree drafter active -> head_mode="auto", screen_q8_certify_margin=1.05
        backend_spec = server_app_mod.MLXLocalBackend(
            model_path=str(model_dir),
            engine_backend="metal",
            drafter_path=drafter_dir,
            enable_grammar=False,
        )
        backend_spec.close()

        # 2. AR-only (no drafter) -> head_mode="auto", screen_q8_certify_margin=0.0
        backend_ar = server_app_mod.MLXLocalBackend(
            model_path=str(model_dir),
            engine_backend="metal",
            drafter_path=None,
            enable_grammar=False,
        )
        backend_ar.close()

    assert len(fp_calls) == 2
    assert fp_calls[0]["head_mode"] == "auto"
    assert fp_calls[0]["screen_q8_certify_margin"] == pytest.approx(1.05)
    assert fp_calls[1]["head_mode"] == "auto"
    assert fp_calls[1]["screen_q8_certify_margin"] == pytest.approx(0.0)


def test_server_app_from_mlx_model_keeps_safe_q4_argmax_default() -> None:
    mlx_calls: list[dict[str, Any]] = []

    def _fake_from_mlx_model(model: Any, tokenizer: Any, **kwargs: Any) -> Any:
        mlx_calls.append(dict(kwargs))
        return SimpleNamespace(
            reset_kv=lambda: None,
            close=lambda: None,
        )

    fake_model = SimpleNamespace(parameters=lambda: {})
    fake_tok = SimpleNamespace(eos_token_id=2, eos_token_ids=[2])

    with (
        patch.object(server_app_mod, "is_native_metal_supported", return_value=True),
        patch.object(
            server_app_mod.NativeMetalEngine,
            "from_mlx_model",
            side_effect=_fake_from_mlx_model,
        ),
    ):
        backend = server_app_mod.MLXLocalBackend(
            model=fake_model,
            tokenizer=fake_tok,
            model_path="fake-mlx-model",
            engine_backend="auto",
            enable_grammar=False,
            optimize_model=False,
        )
        backend.close()

    assert len(mlx_calls) == 1
    assert mlx_calls[0]["head_mode"] == "q4_argmax"
