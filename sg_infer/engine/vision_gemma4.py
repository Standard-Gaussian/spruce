"""Pure-MLX native Gemma-4 Vision Encoder (`Gemma4VisionModel` + `Gemma4MultimodalEmbedder`).

Loads ONLY the 356 BF16 `vision_tower.*` + `embed_vision.*` tensors lazily on demand directly
from any Gemma-4 MLX directory (zero extra disk downloads, ~1.07 GiB BF16
VRAM, clean `unload()` + `mx.clear_cache()`).

Mathematical parity with HuggingFace `transformers.models.gemma4`:
  - Aspect-ratio-preserving bicubic resize to multiples of `pooling_kernel_size * patch_size` (48)
  - Patchification `(ph, pw, 16, 16, 3) -> (L, 768)` in `[0, 1]`, mapped to `[-1, 1]` inside
    `patch_embedder` + learned 2D `(x, y)` additive position embeddings
  - 27-layer bidirectional ViT encoder with axial 2D RoPE (`rope_theta=100`, `H-H-W-W` layout),
    `q_norm`, `k_norm`, scale-free `v_norm`, `attn_scale=1.0`, 4-norm residual blocks, and GeGLU
  - 3x3 2D spatial average pooling, FP32 `sqrt(1152)` scaling + `(x - std_bias) * std_scale`
    standardization, followed by scale-free RMSNorm + `embed_vision.embedding_projection` ->
    `[1, n_soft_tokens, text_hidden_size]` (<= 280 soft tokens in LM hidden space).
"""

from __future__ import annotations

import gc
import io
import json
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

SUPPORTED_SOFT_TOKENS: tuple[int, ...] = (70, 140, 280, 560, 1120)

ImageLike = str | Path | bytes | bytearray | memoryview | np.ndarray | Any


@dataclass(frozen=True)
class Gemma4VisionConfig:
    """Configuration for Gemma-4 Vision Tower + Multimodal Embedder."""

    hidden_size: int = 1152
    intermediate_size: int = 4304
    num_hidden_layers: int = 27
    num_attention_heads: int = 16
    num_key_value_heads: int = 16
    head_dim: int = 72
    patch_size: int = 16
    pooling_kernel_size: int = 3
    position_embedding_size: int = 10240
    rms_norm_eps: float = 1e-6
    rope_theta: float = 100.0
    standardize: bool = True
    use_clipped_linears: bool = False
    default_output_length: int = 280
    text_hidden_size: int = 2816
    boi_token_id: int = 255999
    image_token_id: int = 258880
    eoi_token_id: int = 258882
    pad_token_id: int = 0

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> Gemma4VisionConfig:
        vc = cfg.get("vision_config")
        if not isinstance(vc, dict):
            raise ValueError("config.json does not contain a `vision_config` dict")
        tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
        rp = vc.get("rope_parameters") if isinstance(vc.get("rope_parameters"), dict) else {}
        default_out = int(
            vc.get("default_output_length")
            or cfg.get("vision_soft_tokens_per_image")
            or 280
        )
        return cls(
            hidden_size=int(vc.get("hidden_size", 1152)),
            intermediate_size=int(vc.get("intermediate_size", 4304)),
            num_hidden_layers=int(vc.get("num_hidden_layers", 27)),
            num_attention_heads=int(vc.get("num_attention_heads", 16)),
            num_key_value_heads=int(
                vc.get("num_key_value_heads", vc.get("num_attention_heads", 16))
            ),
            head_dim=int(
                vc.get("head_dim")
                or (int(vc.get("hidden_size", 1152)) // int(vc.get("num_attention_heads", 16)))
            ),
            patch_size=int(vc.get("patch_size", 16)),
            pooling_kernel_size=int(vc.get("pooling_kernel_size", 3)),
            position_embedding_size=int(vc.get("position_embedding_size", 10240)),
            rms_norm_eps=float(vc.get("rms_norm_eps", 1e-6)),
            rope_theta=float(rp.get("rope_theta", 100.0)),
            standardize=bool(vc.get("standardize", False)),
            use_clipped_linears=bool(vc.get("use_clipped_linears", False)),
            default_output_length=default_out,
            text_hidden_size=int(tc.get("hidden_size", 2816)),
            boi_token_id=int(cfg.get("boi_token_id", 255999)),
            image_token_id=int(cfg.get("image_token_id", 258880)),
            eoi_token_id=int(cfg.get("eoi_token_id", 258882)),
            pad_token_id=int(tc.get("pad_token_id", 0)),
        )

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> Gemma4VisionConfig:
        cfg_path = Path(model_dir) / "config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"config.json not found in {model_dir}")
        return cls.from_dict(json.loads(cfg_path.read_text(encoding="utf-8")))


@dataclass
class PreprocessedImage:
    """Patched image ready for `Gemma4VisionEncoder.encode_patches`."""

    pixel_values: np.ndarray  # [L, patch_size * patch_size * 3] float32 in [0, 1]
    position_ids: np.ndarray  # [L, 2] int32 (x, y) coords, (-1, -1) for padding
    num_soft_tokens: int
    patch_height: int
    patch_width: int
    resized_size: tuple[int, int]  # (H, W)
    original_size: tuple[int, int]  # (H, W)


@dataclass
class EncodedImage:
    """Soft vision embeddings in Gemma-4 language-model hidden space."""

    embeddings: mx.array  # [1, n_soft_tokens, text_hidden_size]
    num_soft_tokens: int
    preprocess_ms: float
    encode_ms: float
    resized_size: tuple[int, int]
    original_size: tuple[int, int]

    def to_numpy_f32(self) -> np.ndarray:
        """Return contiguous `[n_soft_tokens, text_hidden_size]` FP32 numpy array."""
        arr = np.asarray(self.embeddings.astype(mx.float32))
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        return np.ascontiguousarray(arr, dtype=np.float32)


def get_aspect_ratio_preserving_size(
    height: int,
    width: int,
    *,
    patch_size: int = 16,
    max_patches: int = 2520,
    pooling_kernel_size: int = 3,
) -> tuple[int, int]:
    """Compute exact Gemma-4 aspect-ratio-preserving `(target_height, target_width)`."""
    if height <= 0 or width <= 0:
        raise ValueError(f"Image dimensions must be positive, got ({height}, {width})")
    total_px = height * width
    target_px = max_patches * (patch_size**2)
    factor = math.sqrt(target_px / total_px)
    side_mult = pooling_kernel_size * patch_size

    target_height = int(math.floor((factor * height) / side_mult)) * side_mult
    target_width = int(math.floor((factor * width) / side_mult)) * side_mult

    if target_height == 0 and target_width == 0:
        raise ValueError(
            "Attempting to resize to 0x0; height/width must be divisible by "
            f"`pooling_kernel_size * patch_size`={side_mult}."
        )

    max_side_length = (max_patches // (pooling_kernel_size**2)) * side_mult
    if target_height == 0:
        target_height = side_mult
        target_width = min(int(math.floor(width / height)) * side_mult, max_side_length)
    elif target_width == 0:
        target_width = side_mult
        target_height = min(int(math.floor(height / width)) * side_mult, max_side_length)

    if target_height * target_width > target_px:
        raise ValueError(
            f"Resized [{height}x{width}] -> [{target_height}x{target_width}] exceeds "
            f"{max_patches} patches at patch_size={patch_size}"
        )
    return target_height, target_width


def load_pil_image(image: ImageLike) -> Any:
    """Convert path, bytes, numpy RGB array, or PIL Image to an RGB `PIL.Image.Image`."""
    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Pillow (`PIL`) is required for Gemma-4 vision preprocessing. "
            "Install it via `uv pip install pillow`."
        ) from exc

    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, (str, Path)):
        p = Path(image)
        if not p.is_file():
            raise FileNotFoundError(f"Image file not found: {p}")
        with Image.open(p) as im:
            return im.convert("RGB")
    if isinstance(image, (bytes, bytearray, memoryview)):
        with Image.open(io.BytesIO(bytes(image))) as im:
            return im.convert("RGB")
    if isinstance(image, np.ndarray):
        arr = image
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, None], 3, axis=-1)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        elif arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[2] not in (1, 3, 4):
            arr = np.transpose(arr, (1, 2, 0))
            if arr.shape[2] == 4:
                arr = arr[:, :, :3]
            elif arr.shape[2] == 1:
                arr = np.repeat(arr, 3, axis=-1)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected RGB image array (H, W, 3), got shape {image.shape}")
        if np.issubdtype(arr.dtype, np.floating):
            scale = 255.0 if float(np.max(arr)) <= 1.0 + 1e-6 else 1.0
            arr = np.clip(np.rint(arr * scale), 0.0, 255.0).astype(np.uint8)
        elif arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return Image.fromarray(np.ascontiguousarray(arr), mode="RGB")
    raise TypeError(f"Unsupported image input type: {type(image)!r}")


def preprocess_image(
    image: ImageLike,
    *,
    max_soft_tokens: int = 280,
    patch_size: int = 16,
    pooling_kernel_size: int = 3,
    pad_to_max_patches: bool = False,
) -> PreprocessedImage:
    """Preprocess an image with bit-exact parity to HuggingFace `Gemma4ImageProcessorPil`."""
    if max_soft_tokens not in SUPPORTED_SOFT_TOKENS:
        raise ValueError(
            f"`max_soft_tokens` must be one of {SUPPORTED_SOFT_TOKENS}, got {max_soft_tokens}."
        )
    from PIL import Image

    pil_img = load_pil_image(image)
    orig_w, orig_h = pil_img.size
    max_patches = max_soft_tokens * (pooling_kernel_size**2)
    target_h, target_w = get_aspect_ratio_preserving_size(
        orig_h,
        orig_w,
        patch_size=patch_size,
        max_patches=max_patches,
        pooling_kernel_size=pooling_kernel_size,
    )
    if (target_h, target_w) != (orig_h, orig_w):
        pil_img = pil_img.resize((target_w, target_h), resample=Image.Resampling.BICUBIC)

    arr = np.asarray(pil_img, dtype=np.float32) * np.float32(1.0 / 255.0)
    ph = target_h // patch_size
    pw = target_w // patch_size
    patches = (
        arr.reshape(ph, patch_size, pw, patch_size, 3)
        .transpose(0, 2, 1, 3, 4)
        .reshape(ph * pw, patch_size * patch_size * 3)
    )
    grid_x, grid_y = np.meshgrid(
        np.arange(pw, dtype=np.int32),
        np.arange(ph, dtype=np.int32),
        indexing="xy",
    )
    positions = np.stack([grid_x, grid_y], axis=-1).reshape(ph * pw, 2)
    num_soft_tokens = (ph * pw) // (pooling_kernel_size**2)

    if pad_to_max_patches and patches.shape[0] < max_patches:
        pad_len = max_patches - patches.shape[0]
        patches = np.pad(patches, ((0, pad_len), (0, 0)), mode="constant", constant_values=0.0)
        positions = np.pad(positions, ((0, pad_len), (0, 0)), mode="constant", constant_values=-1)

    return PreprocessedImage(
        pixel_values=np.ascontiguousarray(patches, dtype=np.float32),
        position_ids=np.ascontiguousarray(positions, dtype=np.int32),
        num_soft_tokens=num_soft_tokens,
        patch_height=ph,
        patch_width=pw,
        resized_size=(target_h, target_w),
        original_size=(orig_h, orig_w),
    )


def _encode_text_no_special(tokenizer: Any, text: str) -> list[int]:
    """Encode raw text without injecting extra BOS/EOS special tokens."""
    if not text:
        return []
    try:
        out = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        out = tokenizer.encode(text)
    ids = out.ids if hasattr(out, "ids") else out
    return [int(t) for t in ids]


def build_gemma4_multimodal_prompt(
    prompt: str,
    num_soft_tokens_per_image: Sequence[int],
    tokenizer: Any,
    *,
    enable_thinking: bool = False,
    system_prompt: str | None = None,
    raw_prompt: bool = False,
    boi_token_id: int = 255999,
    image_token_id: int = 258880,
    eoi_token_id: int = 258882,
    bos_token_id: int = 2,
) -> list[int]:
    """Build the exact Gemma-4 multimodal token sequence with expanded image soft slots.

    Each image expands to `[boi_token_id] + [image_token_id] * n_soft + [eoi_token_id]`
    (`255999`, `258880 * n_soft`, `258882`).

    If `raw_prompt=True` or `prompt` already contains `<|turn>`, the prompt text is kept as-is
    (only expanding `<|image|>` placeholders if present, or prepending image blocks).
    Otherwise wraps the turn in the canonical Gemma-4 chat template.
    """
    n_imgs = len(num_soft_tokens_per_image)
    placeholder = "<|image|>"

    if raw_prompt or "<|turn>" in prompt:
        rendered = prompt
        if n_imgs > 0 and placeholder not in rendered:
            rendered = (placeholder * n_imgs) + rendered
    else:
        parts: list[str] = ["<bos>"]
        if enable_thinking or system_prompt:
            parts.append("<|turn>system\n")
            if enable_thinking:
                parts.append("<|think|>\n")
            if system_prompt:
                parts.append(system_prompt.strip())
            parts.append("<turn|>\n")
        parts.append("<|turn>user\n")
        if n_imgs > 0 and placeholder not in prompt:
            parts.append(placeholder * n_imgs)
            parts.append(prompt.strip())
        else:
            parts.append(prompt.strip())
        parts.append("<turn|>\n<|turn>model\n")
        if not enable_thinking:
            parts.append("<|channel>thought\n<channel|>")
        rendered = "".join(parts)

    segments = rendered.split(placeholder)
    n_found = len(segments) - 1
    if n_found != n_imgs:
        raise ValueError(
            f"Prompt contains {n_found} `{placeholder}` placeholders but {n_imgs} images were provided."
        )

    token_ids: list[int] = []
    for idx, seg in enumerate(segments):
        if seg:
            if idx == 0 and seg.startswith("<bos>"):
                token_ids.append(int(bos_token_id))
                seg = seg[len("<bos>") :]
            if seg:
                token_ids.extend(_encode_text_no_special(tokenizer, seg))
        if idx < n_imgs:
            n_soft = int(num_soft_tokens_per_image[idx])
            if n_soft <= 0:
                raise ValueError(f"num_soft_tokens must be positive, got {n_soft}")
            token_ids.append(int(boi_token_id))
            token_ids.extend([int(image_token_id)] * n_soft)
            token_ids.append(int(eoi_token_id))
    return token_ids


def splice_vision_embeddings(
    token_ids: Sequence[int],
    text_embeddings: np.ndarray,
    vision_embeddings: Sequence[np.ndarray | mx.array | EncodedImage],
    *,
    image_token_id: int = 258880,
) -> np.ndarray:
    """Splice soft vision embeddings into scaled text embeddings at `image_token_id` slots.

    Returns a contiguous `[seq_len, hidden_size]` FP32 numpy array ready for
    `NativeMetalEngine.prefill_embeddings()`.
    """
    ids = np.asarray(token_ids, dtype=np.int32).reshape(-1)
    merged = np.array(text_embeddings, dtype=np.float32, copy=True)
    if merged.ndim != 2 or merged.shape[0] != ids.size:
        raise ValueError(
            f"text_embeddings shape {merged.shape} does not match token_ids length {ids.size}"
        )

    mask = ids == int(image_token_id)
    n_slots = int(mask.sum())
    if not vision_embeddings:
        if n_slots != 0:
            raise ValueError(f"Found {n_slots} image placeholder tokens but no vision_embeddings")
        return np.ascontiguousarray(merged, dtype=np.float32)

    chunks: list[np.ndarray] = []
    for ve in vision_embeddings:
        if isinstance(ve, EncodedImage):
            arr = ve.to_numpy_f32()
        elif isinstance(ve, mx.array):
            arr = np.asarray(ve.astype(mx.float32))
            if arr.ndim == 3 and arr.shape[0] == 1:
                arr = arr[0]
        else:
            arr = np.asarray(ve, dtype=np.float32)
            if arr.ndim == 3 and arr.shape[0] == 1:
                arr = arr[0]
        if arr.ndim != 2 or arr.shape[1] != merged.shape[1]:
            raise ValueError(
                f"Vision embedding shape {arr.shape} incompatible with hidden_size={merged.shape[1]}"
            )
        chunks.append(arr)

    flat_vis = np.concatenate(chunks, axis=0)
    if flat_vis.shape[0] != n_slots:
        raise ValueError(
            f"Vision soft token count ({flat_vis.shape[0]}) != image placeholder slots ({n_slots})"
        )
    merged[mask] = flat_vis
    return np.ascontiguousarray(merged, dtype=np.float32)


def _rotate_half(x: mx.array) -> mx.array:
    half = x.shape[-1] // 2
    return mx.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def _apply_2d_rope(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """Apply Gemma-4 axial 2D RoPE to `x` of shape `[B, L, H, D]`."""
    half = x.shape[-1] // 2
    cos_u = mx.expand_dims(cos, axis=2)  # [B, L, 1, D]
    sin_u = mx.expand_dims(sin, axis=2)
    x0, x1 = x[..., :half], x[..., half:]
    c0, c1 = cos_u[..., :half], cos_u[..., half:]
    s0, s1 = sin_u[..., :half], sin_u[..., half:]
    y0 = x0 * c0 + _rotate_half(x0) * s0
    y1 = x1 * c1 + _rotate_half(x1) * s1
    return mx.concatenate([y0, y1], axis=-1)


def _normalize_vision_key(raw_key: str) -> str:
    if raw_key.startswith("model.vision_tower.") or raw_key.startswith("model.embed_vision."):
        return raw_key[len("model.") :]
    return raw_key


class Gemma4VisionEncoder:
    """Lazy-loading pure-MLX Gemma-4 Vision Encoder (`vision_tower` + `embed_vision`)."""

    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        config: Gemma4VisionConfig | None = None,
        weights: dict[str, mx.array] | None = None,
        lazy: bool = True,
    ) -> None:
        self.model_dir: Path | None = Path(model_dir) if model_dir is not None else None
        if config is None:
            if self.model_dir is None:
                raise ValueError("Provide either `model_dir` or `config`")
            config = Gemma4VisionConfig.from_model_dir(self.model_dir)
        self.config = config
        self._weights: dict[str, mx.array] | None = None
        self.load_time_ms: float = 0.0
        self.weight_bytes: int = 0

        spatial_dim = self.config.head_dim // 2
        self._inv_freq = 1.0 / (
            self.config.rope_theta
            ** (mx.arange(0, spatial_dim, 2, dtype=mx.float32) / float(spatial_dim))
        )
        mx.eval(self._inv_freq)

        if weights is not None:
            self._set_weights(weights)
        elif not lazy and self.model_dir is not None:
            self.load()

    @property
    def is_loaded(self) -> bool:
        return self._weights is not None

    def _set_weights(self, raw_weights: dict[str, mx.array]) -> None:
        ws = {_normalize_vision_key(k): v for k, v in raw_weights.items()}
        mx.eval(*ws.values())
        self._weights = ws
        self.weight_bytes = sum(int(v.nbytes) for v in ws.values())

    def load(self) -> None:
        """Lazily load ONLY the `vision_tower.*` and `embed_vision.*` tensors from disk."""
        if self._weights is not None:
            return
        if self.model_dir is None:
            raise RuntimeError("Cannot load weights: `model_dir` was not provided")

        t0 = time.perf_counter()
        index_path = self.model_dir / "model.safetensors.index.json"
        shards_to_keys: dict[Path, list[str]] = {}
        if index_path.is_file():
            wmap = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})
            for raw_key, shard_name in wmap.items():
                norm = _normalize_vision_key(raw_key)
                if norm.startswith(("vision_tower.", "embed_vision.")):
                    shards_to_keys.setdefault(self.model_dir / shard_name, []).append(raw_key)
        else:
            single = self.model_dir / "model.safetensors"
            if not single.is_file():
                raise FileNotFoundError(f"No safetensors weights found in {self.model_dir}")
            shards_to_keys[single] = []

        if not shards_to_keys:
            raise ValueError(f"No `vision_tower.*` or `embed_vision.*` keys in {self.model_dir}")

        loaded: dict[str, mx.array] = {}
        for shard_path, keys in sorted(shards_to_keys.items()):
            shard_map = mx.load(str(shard_path))
            if keys:
                for raw_key in keys:
                    loaded[_normalize_vision_key(raw_key)] = shard_map[raw_key]
            else:
                for raw_key, tensor in shard_map.items():
                    norm = _normalize_vision_key(raw_key)
                    if norm.startswith(("vision_tower.", "embed_vision.")):
                        loaded[norm] = tensor
            del shard_map

        self._set_weights(loaded)
        mx.clear_cache()
        self.load_time_ms = (time.perf_counter() - t0) * 1e3

    def unload(self) -> None:
        """Release all vision tower tensors from unified memory cleanly."""
        if self._weights is not None:
            self._weights.clear()
            self._weights = None
        self.weight_bytes = 0
        gc.collect()
        mx.clear_cache()

    def _w(self, key: str) -> mx.array:
        if self._weights is None:
            self.load()
        assert self._weights is not None
        return self._weights[key]

    def _linear(self, x: mx.array, prefix: str) -> mx.array:
        assert self._weights is not None
        if self.config.use_clipped_linears:
            in_min = self._weights.get(f"{prefix}.input_min")
            in_max = self._weights.get(f"{prefix}.input_max")
            if in_min is not None and in_max is not None:
                x = mx.clip(x, in_min, in_max)
        w = self._weights.get(f"{prefix}.linear.weight")
        if w is None:
            w = self._weights[f"{prefix}.weight"]
        out = mx.matmul(x, w.T)
        if self.config.use_clipped_linears:
            out_min = self._weights.get(f"{prefix}.output_min")
            out_max = self._weights.get(f"{prefix}.output_max")
            if out_min is not None and out_max is not None:
                out = mx.clip(out, out_min, out_max)
        return out

    def _compute_2d_rope(
        self, position_ids: mx.array, dtype: mx.Dtype
    ) -> tuple[mx.array, mx.array]:
        freqs = mx.expand_dims(position_ids.astype(mx.float32), axis=-1) * self._inv_freq
        cos_f = mx.cos(freqs)
        sin_f = mx.sin(freqs)
        cos = mx.concatenate(
            [cos_f[:, :, 0, :], cos_f[:, :, 0, :], cos_f[:, :, 1, :], cos_f[:, :, 1, :]],
            axis=-1,
        ).astype(dtype)
        sin = mx.concatenate(
            [sin_f[:, :, 0, :], sin_f[:, :, 0, :], sin_f[:, :, 1, :], sin_f[:, :, 1, :]],
            axis=-1,
        ).astype(dtype)
        return cos, sin

    def _patch_embed(
        self,
        pixel_values: mx.array,
        position_ids: mx.array,
        padding_mask: mx.array | None,
    ) -> mx.array:
        in_w = self._w("vision_tower.patch_embedder.input_proj.weight")
        pos_table = self._w("vision_tower.patch_embedder.position_embedding_table")
        dtype = in_w.dtype

        px = (2.0 * (pixel_values.astype(mx.float32) - 0.5)).astype(dtype)
        h = mx.matmul(px, in_w.T)

        clamped = mx.maximum(position_ids, 0)
        x_emb = mx.take(pos_table[0], clamped[..., 0], axis=0)
        y_emb = mx.take(pos_table[1], clamped[..., 1], axis=0)
        pos_emb = x_emb + y_emb
        if padding_mask is not None:
            pos_emb = mx.where(mx.expand_dims(padding_mask, -1), mx.zeros((), dtype=dtype), pos_emb)
        return h + pos_emb

    def _encoder_layer(
        self,
        x: mx.array,
        layer_idx: int,
        cos: mx.array,
        sin: mx.array,
        attn_mask: mx.array | None,
    ) -> mx.array:
        cfg = self.config
        eps = cfg.rms_norm_eps
        lp = f"vision_tower.encoder.layers.{layer_idx}"
        bsz, seq_len, _ = x.shape

        residual = x
        h = mx.fast.rms_norm(x, self._w(f"{lp}.input_layernorm.weight"), eps)

        q = self._linear(h, f"{lp}.self_attn.q_proj").reshape(
            bsz, seq_len, cfg.num_attention_heads, cfg.head_dim
        )
        q = mx.fast.rms_norm(q, self._w(f"{lp}.self_attn.q_norm.weight"), eps)
        q = _apply_2d_rope(q, cos, sin).transpose(0, 2, 1, 3)

        k = self._linear(h, f"{lp}.self_attn.k_proj").reshape(
            bsz, seq_len, cfg.num_key_value_heads, cfg.head_dim
        )
        k = mx.fast.rms_norm(k, self._w(f"{lp}.self_attn.k_norm.weight"), eps)
        k = _apply_2d_rope(k, cos, sin).transpose(0, 2, 1, 3)

        v = self._linear(h, f"{lp}.self_attn.v_proj").reshape(
            bsz, seq_len, cfg.num_key_value_heads, cfg.head_dim
        )
        v = mx.fast.rms_norm(v, None, eps).transpose(0, 2, 1, 3)

        att = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0, mask=attn_mask)
        att = att.transpose(0, 2, 1, 3).reshape(bsz, seq_len, cfg.num_attention_heads * cfg.head_dim)
        att = self._linear(att, f"{lp}.self_attn.o_proj")
        x = residual + mx.fast.rms_norm(att, self._w(f"{lp}.post_attention_layernorm.weight"), eps)

        residual = x
        h = mx.fast.rms_norm(x, self._w(f"{lp}.pre_feedforward_layernorm.weight"), eps)
        gate = nn.gelu_approx(self._linear(h, f"{lp}.mlp.gate_proj"))
        up = self._linear(h, f"{lp}.mlp.up_proj")
        mlp_out = self._linear(gate * up, f"{lp}.mlp.down_proj")
        return residual + mx.fast.rms_norm(
            mlp_out, self._w(f"{lp}.post_feedforward_layernorm.weight"), eps
        )


    def _pool_and_standardize(
        self,
        hidden_states: mx.array,
        position_ids: mx.array,
        padding_mask: mx.array | None,
        output_length: int,
        patch_hw: tuple[int, int] | None = None,
    ) -> mx.array:
        cfg = self.config
        k = cfg.pooling_kernel_size
        bsz, seq_len, dim = hidden_states.shape
        work_dtype = hidden_states.dtype

        if padding_mask is None and patch_hw is not None and bsz == 1:
            ph, pw = patch_hw
            if ph * pw == seq_len and (ph % k) == 0 and (pw % k) == 0:
                pooled = (
                    hidden_states.astype(mx.float32)
                    .reshape(1, ph // k, k, pw // k, k, dim)
                    .mean(axis=(2, 4))
                    .reshape(1, (ph // k) * (pw // k), dim)
                    .astype(work_dtype)
                )
            else:
                padding_mask = mx.zeros((bsz, seq_len), dtype=mx.bool_)

        if padding_mask is not None or patch_hw is None or bsz != 1:
            if padding_mask is not None:
                h = mx.where(
                    mx.expand_dims(padding_mask, -1),
                    mx.zeros((), dtype=work_dtype),
                    hidden_states,
                )
            else:
                h = hidden_states
            if seq_len != output_length:
                pool_k = int(round((seq_len // output_length) ** 0.5))
                if pool_k * pool_k * output_length != seq_len:
                    raise ValueError(
                        f"Cannot pool seq_len={seq_len} to output_length={output_length}"
                    )
                clamped = mx.maximum(position_ids, 0)
                max_x = mx.max(clamped[..., 0], axis=-1, keepdims=True) + 1
                kidx = (clamped[..., 0] // pool_k) + (max_x // pool_k) * (clamped[..., 1] // pool_k)
                eye = mx.eye(output_length, dtype=mx.float32)
                weights = mx.take(eye, kidx, axis=0) / float(pool_k * pool_k)
                pooled = mx.matmul(weights.transpose(0, 2, 1), h.astype(mx.float32)).astype(
                    work_dtype
                )
                valid_mask = mx.any(weights != 0, axis=1)
                if bsz == 1:
                    n_valid = int(mx.sum(valid_mask[0]).item())
                    pooled = pooled[:, :n_valid, :]
            else:
                pooled = h

        scaled = pooled.astype(mx.float32) * math.sqrt(float(dim))
        if cfg.standardize:
            std_bias = self._w("vision_tower.std_bias").astype(mx.float32)
            std_scale = self._w("vision_tower.std_scale").astype(mx.float32)
            scaled = (scaled - std_bias) * std_scale
        return scaled.astype(work_dtype)

    def _project_multimodal(self, vision_hidden: mx.array) -> mx.array:
        normed = mx.fast.rms_norm(vision_hidden, None, self.config.rms_norm_eps)
        proj_w = self._w("embed_vision.embedding_projection.weight")
        return mx.matmul(normed, proj_w.T)

    def encode_patches(
        self,
        pixel_values: np.ndarray | mx.array,
        position_ids: np.ndarray | mx.array,
        *,
        output_length: int | None = None,
        patch_hw: tuple[int, int] | None = None,
        return_dtype: mx.Dtype | None = None,
        project_to_text: bool = True,
    ) -> mx.array:
        """Encode `[L, 768]` or `[1, L, 768]` patches + `(x, y)` positions into soft embeddings."""
        if self._weights is None:
            self.load()

        pv = pixel_values if isinstance(pixel_values, mx.array) else mx.array(pixel_values)
        pos = (
            position_ids
            if isinstance(position_ids, mx.array)
            else mx.array(position_ids, dtype=mx.int32)
        )
        if pv.ndim == 2:
            pv = mx.expand_dims(pv, axis=0)
        if pos.ndim == 2:
            pos = mx.expand_dims(pos, axis=0)
        if pv.shape[0] != 1:
            raise ValueError(f"encode_patches currently expects batch_size=1, got {pv.shape[0]}")

        k2 = self.config.pooling_kernel_size**2
        out_len = int(output_length) if output_length is not None else int(pv.shape[1] // k2)
        raw_pad = mx.all(pos == -1, axis=-1)
        has_pad = bool(mx.any(raw_pad).item())
        padding_mask: mx.array | None = raw_pad if has_pad else None

        x = self._patch_embed(pv, pos, padding_mask)
        cos, sin = self._compute_2d_rope(pos, x.dtype)

        attn_mask: mx.array | None = None
        if padding_mask is not None:
            valid = mx.logical_not(padding_mask)  # [1, L]
            attn_mask = mx.expand_dims(mx.expand_dims(valid, axis=1), axis=1)  # [1, 1, 1, L]

        for layer_idx in range(self.config.num_hidden_layers):
            x = self._encoder_layer(x, layer_idx, cos, sin, attn_mask)

        x = self._pool_and_standardize(
            x, pos, padding_mask, output_length=out_len, patch_hw=patch_hw
        )
        if project_to_text:
            x = self._project_multimodal(x)
        if return_dtype is not None and x.dtype != return_dtype:
            x = x.astype(return_dtype)
        mx.eval(x)
        return x

    def encode_image(
        self,
        image: ImageLike,
        *,
        max_soft_tokens: int | None = None,
        return_dtype: mx.Dtype | None = mx.bfloat16,
        clear_cache: bool = True,
    ) -> EncodedImage:
        """Preprocess and encode a single image into `[1, n_soft_tokens, text_hidden_size]`."""
        if self._weights is None:
            self.load()
        soft_cap = (
            self.config.default_output_length if max_soft_tokens is None else int(max_soft_tokens)
        )
        t_pre0 = time.perf_counter()
        prep = preprocess_image(
            image,
            max_soft_tokens=soft_cap,
            patch_size=self.config.patch_size,
            pooling_kernel_size=self.config.pooling_kernel_size,
            pad_to_max_patches=False,
        )
        preprocess_ms = (time.perf_counter() - t_pre0) * 1e3

        t_enc0 = time.perf_counter()
        emb = self.encode_patches(
            prep.pixel_values,
            prep.position_ids,
            output_length=prep.num_soft_tokens,
            patch_hw=(prep.patch_height, prep.patch_width),
            return_dtype=return_dtype,
            project_to_text=True,
        )
        encode_ms = (time.perf_counter() - t_enc0) * 1e3
        if clear_cache:
            mx.clear_cache()

        return EncodedImage(
            embeddings=emb,
            num_soft_tokens=int(emb.shape[1]),
            preprocess_ms=preprocess_ms,
            encode_ms=encode_ms,
            resized_size=prep.resized_size,
            original_size=prep.original_size,
        )

    def encode_images(
        self,
        images: Sequence[ImageLike],
        *,
        max_soft_tokens: int | None = None,
        return_dtype: mx.Dtype | None = mx.bfloat16,
        clear_cache: bool = True,
    ) -> list[EncodedImage]:
        """Encode a sequence of images cleanly (calling `mx.clear_cache()` once at the end)."""
        out = [
            self.encode_image(
                img,
                max_soft_tokens=max_soft_tokens,
                return_dtype=return_dtype,
                clear_cache=False,
            )
            for img in images
        ]
        if clear_cache:
            mx.clear_cache()
        return out


__all__ = [
    "SUPPORTED_SOFT_TOKENS",
    "EncodedImage",
    "Gemma4VisionConfig",
    "Gemma4VisionEncoder",
    "PreprocessedImage",
    "build_gemma4_multimodal_prompt",
    "get_aspect_ratio_preserving_size",
    "load_pil_image",
    "preprocess_image",
    "splice_vision_embeddings",
]
