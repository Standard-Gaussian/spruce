"""Clipboard image capture helper for Maple multimodal sessions.

Reads an image from the system clipboard via ``PIL.ImageGrab.grabclipboard()`` (supporting
both direct bitmap images and Finder-copied image file paths), falling back on macOS to
``osascript`` (``the clipboard as «class PNGf»`` / ``«class TIFF»``) with guaranteed temp
file cleanup.
"""

from __future__ import annotations

import base64
import io
import os
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from PIL import Image, ImageGrab
except ImportError:  # pragma: no cover - optional runtime fallback
    Image = None  # type: ignore[assignment]
    ImageGrab = None  # type: ignore[assignment]

_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".gif",
        ".bmp",
        ".tif",
        ".tiff",
        ".heic",
        ".heif",
    }
)

_PNG_SIGNATURE: bytes = b"\x89PNG\r\n\x1a\n"


@dataclass(frozen=True)
class ClipboardImageResult:
    """Base64 data URL and metadata for a captured clipboard image."""

    data_url: str
    width: int
    height: int
    mime: str
    byte_size: int


def _parse_png_dimensions(data: bytes) -> tuple[int, int] | None:
    """Parse ``(width, height)`` directly from a PNG IHDR chunk without requiring PIL."""
    if len(data) >= 24 and data[:8] == _PNG_SIGNATURE and data[12:16] == b"IHDR":
        w, h = struct.unpack(">II", data[16:24])
        if w > 0 and h > 0:
            return int(w), int(h)
    return None


def _pil_image_to_result(img: Any, *, max_bytes: int) -> ClipboardImageResult:
    """Encode a PIL Image as PNG and return a ``ClipboardImageResult``."""
    width, height = int(img.size[0]), int(img.size[1])
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()
    if len(png_bytes) > max_bytes:
        raise ValueError(
            f"Clipboard image exceeds max_bytes limit ({len(png_bytes)} > {max_bytes})."
        )
    b64 = base64.b64encode(png_bytes).decode("ascii")
    return ClipboardImageResult(
        data_url=f"data:image/png;base64,{b64}",
        width=width,
        height=height,
        mime="image/png",
        byte_size=len(png_bytes),
    )


def _load_image_file_to_result(path: Path, *, max_bytes: int) -> ClipboardImageResult | None:
    """Load a Finder-copied image file from disk as PNG ``ClipboardImageResult``."""
    if not path.is_file():
        return None
    if path.suffix.lower() not in _IMAGE_EXTENSIONS:
        return None
    try:
        file_size = path.stat().st_size
    except OSError:
        return None
    if file_size <= 0:
        return None

    # Fast path for PNG files within max_bytes even without PIL
    if path.suffix.lower() == ".png":
        raw = path.read_bytes()
        dims = _parse_png_dimensions(raw)
        if dims is not None:
            if len(raw) > max_bytes:
                raise ValueError(
                    f"Clipboard image exceeds max_bytes limit ({len(raw)} > {max_bytes})."
                )
            b64 = base64.b64encode(raw).decode("ascii")
            return ClipboardImageResult(
                data_url=f"data:image/png;base64,{b64}",
                width=dims[0],
                height=dims[1],
                mime="image/png",
                byte_size=len(raw),
            )

    if Image is None:
        return None
    try:
        with Image.open(path) as opened:
            opened.load()
            return _pil_image_to_result(opened, max_bytes=max_bytes)
    except ValueError:
        raise
    except Exception:  # noqa: BLE001
        return None


def _grab_via_macos_osascript(*, max_bytes: int) -> ClipboardImageResult | None:
    """Fallback macOS clipboard image capture via ``osascript`` into a cleaned temp PNG."""
    if sys.platform != "darwin":
        return None

    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix="maple_clip_", suffix=".png", delete=False
        ) as handle:
            tmp_path = handle.name

        script = (
            "on run argv\n"
            "  set outPath to item 1 of argv\n"
            "  set theData to the clipboard as «class PNGf»\n"
            "  set fRef to open for access POSIX file outPath with write permission\n"
            "  try\n"
            "    set eof fRef to 0\n"
            "    write theData to fRef\n"
            "    close access fRef\n"
            "  on error errMsg\n"
            "    try\n"
            "      close access fRef\n"
            "    end try\n"
            "    error errMsg\n"
            "  end try\n"
            "end run\n"
        )
        proc = subprocess.run(
            ["osascript", "-e", script, tmp_path],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if proc.returncode != 0:
            return None

        png_path = Path(tmp_path)
        if not png_path.is_file() or png_path.stat().st_size == 0:
            return None

        raw = png_path.read_bytes()
        if len(raw) > max_bytes:
            raise ValueError(
                f"Clipboard image exceeds max_bytes limit ({len(raw)} > {max_bytes})."
            )

        dims = _parse_png_dimensions(raw)
        if dims is not None:
            width, height = dims
        elif Image is not None:
            with Image.open(io.BytesIO(raw)) as img:
                width, height = int(img.size[0]), int(img.size[1])
        else:
            return None

        b64 = base64.b64encode(raw).decode("ascii")
        return ClipboardImageResult(
            data_url=f"data:image/png;base64,{b64}",
            width=width,
            height=height,
            mime="image/png",
            byte_size=len(raw),
        )
    except ValueError:
        raise
    except Exception:  # noqa: BLE001
        return None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def grab_clipboard_image(*, max_bytes: int = 16 * 1024 * 1024) -> ClipboardImageResult | None:
    """Capture an image from the system clipboard as a base64 PNG data URL.

    Tries ``PIL.ImageGrab.grabclipboard()`` first (handling both PIL ``Image`` instances
    and Finder-copied image file path lists), then falls back on macOS to ``osascript``
    reading ``«class PNGf»``. Returns ``None`` cleanly when no image is on the clipboard.
    """
    if max_bytes <= 0:
        raise ValueError(f"max_bytes must be > 0, got {max_bytes}.")

    if ImageGrab is not None:
        try:
            clip = ImageGrab.grabclipboard()
        except Exception:  # noqa: BLE001
            clip = None

        if clip is not None:
            if Image is not None and isinstance(clip, Image.Image):
                return _pil_image_to_result(clip, max_bytes=max_bytes)
            if isinstance(clip, (list, tuple)):
                for item in clip:
                    if isinstance(item, (str, Path)):
                        res = _load_image_file_to_result(Path(item), max_bytes=max_bytes)
                        if res is not None:
                            return res

    return _grab_via_macos_osascript(max_bytes=max_bytes)


__all__ = [
    "ClipboardImageResult",
    "grab_clipboard_image",
]
