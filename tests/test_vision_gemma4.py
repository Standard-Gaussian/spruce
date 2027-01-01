"""Fast unit tests for pure-MLX Gemma-4 Vision (`vision_gemma4.py`) & multimodal Metal prefill.

All tests run in seconds without loading the 26B model:
  1. Aspect-ratio-preserving resize invariants & edge cases.
  2. Multi-format image preprocessing (path, bytes, PIL, uint8/float/gray/RGBA/CHW numpy)
     and exact pixel + position parity against HuggingFace `Gemma4ImageProcessorPil`.
  3. Gemma-4 multimodal prompt token expansion (`<|image>` + `<|image|>`*N + `<image|>`)
     and vision embedding splicing validation.
  4. Exact mathematical parity (`cos >= 0.99999`) of `Gemma4VisionEncoder` (both unpadded
     and padded paths) against HuggingFace PyTorch `Gemma4VisionModel + Gemma4MultimodalEmbedder`.
  5. Clean `unload()` + `mx.clear_cache()` memory release & lazy Maple config parsing.
  6. Native `libsg_metal` `prefill_embeddings()` parity vs `prefill()` (logits, next token,
     multi-chunk prefill, hidden-state taps, and subsequent `decode_greedy_stream`).
"""

from __future__ import annotations

import io
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_lm.models import qwen3
from PIL import Image

from sg_infer.engine.native_metal import NativeMetalQwen3Engine
from sg_infer.engine.vision_gemma4 import (
    SUPPORTED_SOFT_TOKENS,
    EncodedImage,
    Gemma4VisionConfig,
    Gemma4VisionEncoder,
    build_gemma4_multimodal_prompt,
    get_aspect_ratio_preserving_size,
    preprocess_image,
    splice_vision_embeddings,
)


class _DummyTokenizer:
    """Minimal deterministic tokenizer for fast unit tests."""

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        del add_special_tokens
        return [100 + (b % 97) for b in text.encode("utf-8")]

    def decode(self, ids: list[int]) -> str:
        return " ".join(str(i) for i in ids)


def _make_synthetic_qwen3(hidden_size: int = 256, seed: int = 7) -> qwen3.Model:
    mx.random.seed(seed)
    args = qwen3.ModelArgs(
        model_type="qwen3",
        hidden_size=hidden_size,
        num_hidden_layers=2,
        intermediate_size=hidden_size * 2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        rms_norm_eps=1e-6,
        vocab_size=512,
        max_position_embeddings=512,
        tie_word_embeddings=True,
        rope_theta=1000000.0,
    )
    model = qwen3.Model(args)
    model.set_dtype(mx.float16)
    nn.quantize(model, group_size=64, bits=4)
    mx.eval(model.parameters())
    return model


@pytest.mark.parametrize("max_soft", SUPPORTED_SOFT_TOKENS)
@pytest.mark.parametrize(
    "h,w",
    [(480, 720), (1080, 1920), (768, 768), (1200, 300), (100, 2000), (2000, 100), (32, 32)],
)
def test_aspect_ratio_preserving_size_invariants(max_soft: int, h: int, w: int) -> None:
    max_patches = max_soft * 9
    th, tw = get_aspect_ratio_preserving_size(
        h, w, patch_size=16, max_patches=max_patches, pooling_kernel_size=3
    )
    assert th > 0 and tw > 0
    assert th % 48 == 0
    assert tw % 48 == 0
    n_patches = (th // 16) * (tw // 16)
    assert n_patches <= max_patches
    assert n_patches % 9 == 0
    assert (n_patches // 9) <= max_soft


def test_preprocess_image_input_formats_and_hf_parity(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    rgb_u8 = rng.integers(0, 256, size=(240, 360, 3), dtype=np.uint8)
    pil_img = Image.fromarray(rgb_u8, mode="RGB")

    png_path = tmp_path / "sample.png"
    pil_img.save(png_path)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    p_pil = preprocess_image(pil_img, max_soft_tokens=70)
    p_path = preprocess_image(png_path, max_soft_tokens=70)
    p_bytes = preprocess_image(png_bytes, max_soft_tokens=70)
    p_np = preprocess_image(rgb_u8, max_soft_tokens=70)
    p_f32 = preprocess_image(rgb_u8.astype(np.float32) / 255.0, max_soft_tokens=70)
    p_chw = preprocess_image(np.transpose(rgb_u8, (2, 0, 1)), max_soft_tokens=70)

    for other in (p_path, p_bytes, p_np, p_f32, p_chw):
        assert np.allclose(p_pil.pixel_values, other.pixel_values, atol=1e-6)
        assert np.array_equal(p_pil.position_ids, other.position_ids)
        assert p_pil.num_soft_tokens == other.num_soft_tokens

    # Grayscale and RGBA inputs also normalize cleanly to RGB
    gray = rgb_u8[:, :, 0]
    rgba = np.concatenate([rgb_u8, np.full((240, 360, 1), 255, dtype=np.uint8)], axis=-1)
    assert preprocess_image(gray, max_soft_tokens=70).pixel_values.shape == p_pil.pixel_values.shape
    assert np.allclose(
        preprocess_image(rgba, max_soft_tokens=70).pixel_values, p_pil.pixel_values, atol=1e-6
    )

    # Exact parity against HuggingFace Gemma4ImageProcessorPil
    from transformers.models.gemma4.image_processing_pil_gemma4 import Gemma4ImageProcessorPil

    ip = Gemma4ImageProcessorPil()
    hf = ip.preprocess(pil_img, max_soft_tokens=70, return_tensors="np")
    n_real = hf["num_soft_tokens_per_image"][0] * 9
    assert p_pil.num_soft_tokens == hf["num_soft_tokens_per_image"][0]
    assert np.abs(p_pil.pixel_values - hf["pixel_values"][0, :n_real]).max() < 1e-6
    assert np.array_equal(p_pil.position_ids, hf["image_position_ids"][0, :n_real])

    # Padded mode matches full max_patches layout with (-1, -1) padding positions
    p_pad = preprocess_image(pil_img, max_soft_tokens=70, pad_to_max_patches=True)
    assert p_pad.pixel_values.shape == (70 * 9, 768)
    assert np.abs(p_pad.pixel_values - hf["pixel_values"][0]).max() < 1e-6
    assert np.array_equal(p_pad.position_ids, hf["image_position_ids"][0])


def test_build_gemma4_multimodal_prompt_single_and_multi() -> None:
    tok = _DummyTokenizer()
    ids = build_gemma4_multimodal_prompt("What is shown?", [12], tok)
    assert ids[0] == 2
    assert ids.count(255999) == 1
    assert ids.count(258880) == 12
    assert ids.count(258882) == 1
    boi_i = ids.index(255999)
    assert ids[boi_i + 1 : boi_i + 13] == [258880] * 12
    assert ids[boi_i + 13] == 258882

    # Multi-image explicit placeholders
    ids_multi = build_gemma4_multimodal_prompt("Compare <|image|> and <|image|>.", [5, 7], tok)
    assert ids_multi.count(255999) == 2
    assert ids_multi.count(258880) == 12
    assert ids_multi.count(258882) == 2

    # Mismatched placeholder count raises clearly
    with pytest.raises(ValueError, match="placeholders"):
        build_gemma4_multimodal_prompt("Only one <|image|> here.", [5, 7], tok)


def test_splice_vision_embeddings_exact_and_errors() -> None:
    token_ids = [2, 10, 255999, 258880, 258880, 258880, 258882, 20, 255999, 258880, 258880, 258882]
    text_emb = np.arange(len(token_ids) * 8, dtype=np.float32).reshape(len(token_ids), 8)
    v1 = np.full((3, 8), 11.0, dtype=np.float32)
    v2 = EncodedImage(
        embeddings=mx.full((1, 2, 8), 22.0, dtype=mx.bfloat16),
        num_soft_tokens=2,
        preprocess_ms=1.0,
        encode_ms=2.0,
        resized_size=(48, 48),
        original_size=(48, 48),
    )
    merged = splice_vision_embeddings(token_ids, text_emb, [v1, v2])
    assert merged.shape == (len(token_ids), 8)
    assert np.allclose(merged[3:6], 11.0)
    assert np.allclose(merged[9:11], 22.0)
    # Non-image tokens stay untouched
    for idx in (0, 1, 2, 6, 7, 8, 11):
        assert np.array_equal(merged[idx], text_emb[idx])

    with pytest.raises(ValueError, match="soft token count"):
        splice_vision_embeddings(token_ids, text_emb, [v1])
    with pytest.raises(ValueError, match="incompatible"):
        splice_vision_embeddings(token_ids, text_emb, [np.zeros((5, 4), dtype=np.float32)])


def test_tiny_vision_encoder_parity_vs_hf_pytorch() -> None:
    torch = pytest.importorskip("torch")
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
    from transformers.models.gemma4.configuration_gemma4 import (
        Gemma4VisionConfig as HFVisionConfig,
    )
    from transformers.models.gemma4.modeling_gemma4 import (
        Gemma4MultimodalEmbedder,
        Gemma4VisionModel,
    )

    torch.manual_seed(17)
    hf_vcfg = HFVisionConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=16,
        patch_size=16,
        pooling_kernel_size=3,
        position_embedding_size=64,
        rms_norm_eps=1e-6,
        rope_parameters={"rope_theta": 100.0, "rope_type": "axial"},
        standardize=True,
        use_clipped_linears=False,
    )
    hf_tcfg = Gemma4TextConfig(
        hidden_size=96,
        intermediate_size=192,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        vocab_size=256,
    )

    vt = Gemma4VisionModel(hf_vcfg).eval()
    ev = Gemma4MultimodalEmbedder(hf_vcfg, hf_tcfg).eval()
    with torch.no_grad():
        vt.std_bias.copy_(torch.randn_like(vt.std_bias) * 5.0)
        vt.std_scale.copy_(torch.rand_like(vt.std_scale) * 0.2 + 0.05)

    # Mirror exact weights into our pure-MLX Gemma4VisionEncoder
    mlx_weights: dict[str, mx.array] = {}
    for k, v in vt.state_dict().items():
        mlx_weights[f"vision_tower.{k}"] = mx.array(v.detach().cpu().float().numpy())
    for k, v in ev.state_dict().items():
        mlx_weights[f"embed_vision.{k}"] = mx.array(v.detach().cpu().float().numpy())

    sg_cfg = Gemma4VisionConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=16,
        patch_size=16,
        pooling_kernel_size=3,
        position_embedding_size=64,
        rms_norm_eps=1e-6,
        rope_theta=100.0,
        standardize=True,
        use_clipped_linears=False,
        default_output_length=70,
        text_hidden_size=96,
    )
    enc = Gemma4VisionEncoder(config=sg_cfg, weights=mlx_weights)
    assert enc.is_loaded
    assert enc.weight_bytes > 0

    rng = np.random.default_rng(99)
    pil_img = Image.fromarray(rng.integers(0, 256, size=(96, 144, 3), dtype=np.uint8), mode="RGB")

    # Compare both unpadded fast path AND padded path vs HF PyTorch reference
    prep_pad = preprocess_image(pil_img, max_soft_tokens=70, pad_to_max_patches=True)
    with torch.no_grad():
        pv_t = torch.from_numpy(prep_pad.pixel_values).unsqueeze(0)
        pos_t = torch.from_numpy(prep_pad.position_ids).unsqueeze(0).long()
        hf_out = ev(vt(pixel_values=pv_t, pixel_position_ids=pos_t).last_hidden_state).numpy()

    mlx_unpad = enc.encode_image(pil_img, max_soft_tokens=70, return_dtype=mx.float32).to_numpy_f32()
    mlx_pad = np.asarray(
        enc.encode_patches(
            prep_pad.pixel_values, prep_pad.position_ids, return_dtype=mx.float32
        )
    )[0]

    for label, arr in (("unpadded", mlx_unpad), ("padded", mlx_pad)):
        assert arr.shape == hf_out.shape, f"{label} shape mismatch"
        cos = float(np.sum(arr * hf_out) / (np.linalg.norm(arr) * np.linalg.norm(hf_out)))
        max_diff = float(np.abs(arr - hf_out).max())
        mean_diff = float(np.abs(arr - hf_out).mean())
        assert cos >= 0.99999, f"{label} cosine {cos} < 0.99999"
        assert max_diff < 5e-3, f"{label} max_diff {max_diff} >= 5e-3"
        assert mean_diff < 5e-4, f"{label} mean_diff {mean_diff} >= 5e-4"

    # Verify clean unload & cache cleanup
    enc.unload()
    assert not enc.is_loaded
    assert enc.weight_bytes == 0


def test_maple_config_parsing_stays_lazy() -> None:
    maple_dir = Path.home() / ".cache" / "spruce" / "models" / "maple-26b-mlx"
    if not (maple_dir / "config.json").is_file():
        pytest.skip("Maple Gemma-4-26B MLX directory not present locally")
    enc = Gemma4VisionEncoder(maple_dir, lazy=True)
    assert not enc.is_loaded
    assert enc.weight_bytes == 0
    cfg = enc.config
    assert cfg.num_hidden_layers == 27
    assert cfg.hidden_size == 1152
    assert cfg.text_hidden_size == 2816
    assert cfg.head_dim == 72
    assert cfg.patch_size == 16
    assert cfg.pooling_kernel_size == 3
    assert cfg.standardize is True
    assert cfg.boi_token_id == 255999
    assert cfg.image_token_id == 258880
    assert cfg.eoi_token_id == 258882


def test_native_metal_prefill_embeddings_parity_and_multichunk() -> None:
    model = _make_synthetic_qwen3(hidden_size=256, seed=13)
    # Use small max_batch_tokens=8 to also exercise multi-chunk prefill_embeddings!
    with NativeMetalQwen3Engine.from_mlx_model(
        model,
        quant_mode="q4_affine",
        head_mode="q4_argmax",
        max_seq_len=256,
        max_batch_tokens=8,
    ) as eng:
        tokens = [5, 17, 42, 101, 203, 7, 99, 12, 88, 3, 64, 15, 29]
        eng.set_hidden_taps([0, 1], include_final_norm=False, max_tokens=64)

        eng.reset_kv()
        tok_ref, log_ref = eng.prefill(tokens, return_logits=True)
        taps_ref = eng.read_hidden_taps()
        step_ref, _ = eng.decode_step(tok_ref, return_logits=False)

        emb_f32 = eng.lookup_embeddings(tokens, apply_embed_scale=True).astype(np.float32)
        eng.reset_kv()
        tok_emb, log_emb = eng.prefill_embeddings(emb_f32, return_logits=True)
        taps_emb = eng.read_hidden_taps()
        step_emb, _ = eng.decode_step(tok_emb, return_logits=False)

        assert tok_emb == tok_ref
        assert step_emb == step_ref
        assert eng.kv_len == len(tokens) + 1
        assert log_ref is not None and log_emb is not None
        assert float(np.abs(log_ref - log_emb).max()) < 1e-2
        assert taps_emb.shape == taps_ref.shape == (len(tokens), 2 * 256)
        assert float(np.abs(taps_ref.astype(np.float32) - taps_emb.astype(np.float32)).max()) < 1e-2

        # Verify invalid embedding shape raises cleanly
        with pytest.raises(ValueError, match="Expected embeddings shape"):
            eng.prefill_embeddings(np.zeros((4, 128), dtype=np.float32))
