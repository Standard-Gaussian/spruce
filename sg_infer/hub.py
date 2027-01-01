"""Hugging Face Hub resolution and first-run auto-download for Maple 26B MLX."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import TextIO

DEFAULT_MAPLE_REPO_ID = "standardgaussian/maple-26b-mlx"
DEFAULT_MAPLE_ALIASES: frozenset[str] = frozenset(
    {
        "maple",
        "maple-26b",
        "maple-26b-mlx",
        "standardgaussian/maple-26b-mlx",
    }
)
MAPLE_APPROX_SIZE_LABEL = "~15.5 GB"
SPRUCE_MODEL_DIR_ENV = "SPRUCE_MODEL_DIR"
SPRUCE_LIB_DIR_ENV = "SPRUCE_LIB_DIR"
SG_DEFAULT_MODEL_ENV = "SG_DEFAULT_MODEL"
SG_DEFAULT_DRAFTER_ENV = "SG_DEFAULT_DRAFTER"

_SCREENED_HEAD_SIDECAR_FILENAME = "screened_lm_head.safetensors"


class ModelDownloadError(RuntimeError):
    """Raised with an actionable message when automatic model download fails."""


def get_spruce_cache_dir() -> Path:
    """Return the user cache root for Spruce (`~/.cache/spruce`)."""
    return Path.home() / ".cache" / "spruce"


def get_default_maple_dir() -> Path:
    """Resolve the default local cache directory for Maple 26B MLX.

    Honors `$SPRUCE_MODEL_DIR` when set; otherwise defaults to
    `~/.cache/spruce/models/maple-26b-mlx`.
    """
    override = os.environ.get(SPRUCE_MODEL_DIR_ENV, "").strip()
    if override:
        return Path(override).expanduser()
    return get_spruce_cache_dir() / "models" / "maple-26b-mlx"


def get_spruce_lib_dir() -> Path:
    """Resolve the local cache directory for compiled native libraries (`~/.cache/spruce/lib`)."""
    override = os.environ.get(SPRUCE_LIB_DIR_ENV, "").strip()
    if override:
        return Path(override).expanduser()
    return get_spruce_cache_dir() / "lib"


def is_default_maple_ref(model: str | None) -> bool:
    """Return True when `model` is omitted or refers to the default Maple 26B MLX release."""
    if model is None:
        return True
    norm = model.strip().lower()
    return not norm or norm in DEFAULT_MAPLE_ALIASES


def is_valid_model_dir(path: Path) -> bool:
    """Return True iff `path` is a populated MLX model directory (`config.json` + `.safetensors`)."""
    if not path.is_dir():
        return False
    if not (path / "config.json").is_file():
        return False
    return any(
        p.name != _SCREENED_HEAD_SIDECAR_FILENAME for p in path.glob("*.safetensors")
    )


def is_valid_drafter_dir(path: Path) -> bool:
    """Return True iff `path` is a populated speculative drafter directory (`.safetensors`)."""
    if not path.is_dir():
        return False
    return (path / "model.safetensors").is_file() or any(path.glob("*.safetensors"))


def detect_bundled_drafter(model_dir: str | Path) -> Path | None:
    """Detect a bundled speculative `drafter/` directory inside `model_dir`."""
    drafter_dir = Path(model_dir).expanduser() / "drafter"
    if is_valid_drafter_dir(drafter_dir):
        return drafter_dir
    return None


def _display_path(path: Path) -> str:
    """Format paths under the user's home directory with `~` for clean CLI messages."""
    try:
        rel = path.resolve().relative_to(Path.home().resolve())
        return f"~/{rel.as_posix()}"
    except ValueError:
        return str(path)


def _extract_http_status(exc: Exception) -> int | None:
    resp = getattr(exc, "response", None)
    status = getattr(resp, "status_code", None)
    if isinstance(status, int):
        return status
    msg = str(exc)
    for code in (401, 403, 404):
        if f"{code} " in msg or f"HTTP {code}" in msg or f"status {code}" in msg:
            return code
    return None


def _format_download_error(exc: Exception, *, repo_id: str, local_dir: Path) -> str:
    """Convert raw Hugging Face / HTTP / network errors into a clear, actionable message."""
    status = _extract_http_status(exc)
    cls_name = type(exc).__name__
    msg = str(exc).strip()
    low = msg.lower()

    if status in (401, 403) or cls_name in ("GatedRepoError", "LocalTokenNotFoundError"):
        return (
            f"Cannot download {repo_id}: authentication or repository access is required "
            f"(HTTP {status or 401}). Verify your access to https://huggingface.co/{repo_id}, "
            "set HF_TOKEN=<your_token> (or run 'huggingface-cli login'), "
            "or pass a local model directory via --model /path/to/local/model."
        )

    if status == 404 or cls_name in ("RepositoryNotFoundError", "RevisionNotFoundError"):
        return (
            f"Cannot download {repo_id}: repository not found or private (HTTP 404). "
            f"Check access to https://huggingface.co/{repo_id} and HF_TOKEN, "
            "or pass a local model directory via --model /path/to/local/model."
        )

    is_network = (
        isinstance(exc, (ConnectionError, TimeoutError))
        or cls_name in ("LocalEntryNotFoundError", "ConnectError", "ConnectTimeout", "ReadTimeout")
        or any(
            kw in low
            for kw in (
                "connection",
                "offline",
                "timed out",
                "timeout",
                "name resolution",
                "temporary failure in name resolution",
                "nodename nor servname",
                "network is unreachable",
                "failed to resolve",
            )
        )
    )
    if is_network:
        return (
            f"Could not download {repo_id} to {_display_path(local_dir)} "
            "(network error or offline). Check your internet connection, set HF_TOKEN if needed, "
            "or pass an already-downloaded directory via --model /path/to/local/model."
        )

    detail = msg.splitlines()[0] if msg else cls_name
    return (
        f"Failed to download {repo_id} to {_display_path(local_dir)}: {detail}. "
        "Check repository access / HF_TOKEN, or pass a local model directory via "
        "--model /path/to/local/model."
    )


def download_maple_model(
    *,
    local_dir: Path | None = None,
    repo_id: str = DEFAULT_MAPLE_REPO_ID,
    token: str | None = None,
    status_stream: TextIO | None = None,
) -> Path:
    """Download `standardgaussian/maple-26b-mlx` (including bundled `drafter/`) to `local_dir`."""
    import huggingface_hub

    target = (local_dir or get_default_maple_dir()).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    stream = status_stream if status_stream is not None else sys.stdout
    print(
        f"Downloading Maple 26B MLX ({MAPLE_APPROX_SIZE_LABEL}) from {repo_id} "
        f"to {_display_path(target)}...",
        file=stream,
        flush=True,
    )

    eff_token = token if token is not None else (os.environ.get("HF_TOKEN") or None)
    try:
        huggingface_hub.snapshot_download(
            repo_id=repo_id,
            local_dir=str(target),
            token=eff_token,
        )
    except Exception as exc:  # noqa: BLE001
        raise ModelDownloadError(
            _format_download_error(exc, repo_id=repo_id, local_dir=target)
        ) from exc

    return target


def _find_legacy_local_maple_dir() -> Path | None:
    """Check legacy local Maple download paths when `$SPRUCE_MODEL_DIR` is not explicitly set."""
    for cand in (
        Path.home() / ".cache" / "sg-infer" / "models" / "maple-26b-mlx",
        Path.home() / "models" / "maple-26b-mlx",
    ):
        if is_valid_model_dir(cand):
            return cand
    return None


def _find_local_drafter_fallback() -> Path | None:
    """Check `$SG_DEFAULT_DRAFTER` override when `$SPRUCE_MODEL_DIR` is not set."""
    override = os.environ.get(SG_DEFAULT_DRAFTER_ENV, "").strip()
    if override:
        cand = Path(override).expanduser()
        if is_valid_drafter_dir(cand):
            return cand
    return None


def resolve_maple_model(
    *,
    model: str | None = None,
    drafter_path: str | None = None,
    auto_download: bool = True,
    status_stream: TextIO | None = None,
) -> tuple[str, str | None]:
    """Resolve model path and optional bundled/cached speculative drafter path.

    - When `model` is omitted or set to `"maple"` / `"standardgaussian/maple-26b-mlx"`:
      1. Honors `$SPRUCE_MODEL_DIR` when explicitly set (auto-downloading there on cache miss
         if `auto_download=True`).
      2. Otherwise checks `$SG_DEFAULT_MODEL`, `~/.cache/spruce/models/maple-26b-mlx`, and
         existing local Maple caches before triggering a Hugging Face Hub download.
    - When `model` is an explicit local directory or model identifier:
      preserves it unchanged without triggering a Hub download.
    - When `drafter_path` is omitted (`None`), auto-detects a bundled `drafter/` inside
      the resolved model directory, falling back to `$SG_DEFAULT_DRAFTER` for default Maple
      refs when `$SPRUCE_MODEL_DIR` is not explicitly overridden. Passing `drafter_path=""`
      explicitly disables speculative drafting.
    """
    spruce_override = os.environ.get(SPRUCE_MODEL_DIR_ENV, "").strip()
    sg_model_override = os.environ.get(SG_DEFAULT_MODEL_ENV, "").strip()
    is_default_ref = is_default_maple_ref(model)

    if is_default_ref:
        default_dir = get_default_maple_dir()
        if spruce_override:
            if is_valid_model_dir(default_dir):
                resolved_model = str(default_dir)
            elif auto_download:
                downloaded = download_maple_model(
                    local_dir=default_dir,
                    repo_id=DEFAULT_MAPLE_REPO_ID,
                    status_stream=status_stream,
                )
                resolved_model = str(downloaded)
            else:
                resolved_model = str(default_dir)
        elif sg_model_override and is_valid_model_dir(Path(sg_model_override).expanduser()):
            resolved_model = str(Path(sg_model_override).expanduser())
        elif is_valid_model_dir(default_dir):
            resolved_model = str(default_dir)
        elif (legacy_dir := _find_legacy_local_maple_dir()) is not None:
            resolved_model = str(legacy_dir)
        elif auto_download:
            downloaded = download_maple_model(
                local_dir=default_dir,
                repo_id=DEFAULT_MAPLE_REPO_ID,
                status_stream=status_stream,
            )
            resolved_model = str(downloaded)
        else:
            resolved_model = str(default_dir)
    else:
        assert model is not None
        expanded = Path(model).expanduser()
        resolved_model = str(expanded) if expanded.exists() else model

    if drafter_path is not None:
        resolved_drafter: str | None = (
            str(Path(drafter_path).expanduser()) if drafter_path else None
        )
    else:
        bundled = detect_bundled_drafter(resolved_model)
        if bundled is not None:
            resolved_drafter = str(bundled)
        elif is_default_ref and not spruce_override:
            fallback_drafter = _find_local_drafter_fallback()
            resolved_drafter = str(fallback_drafter) if fallback_drafter is not None else None
        else:
            resolved_drafter = None

    return resolved_model, resolved_drafter


__all__ = [
    "DEFAULT_MAPLE_ALIASES",
    "DEFAULT_MAPLE_REPO_ID",
    "MAPLE_APPROX_SIZE_LABEL",
    "SG_DEFAULT_DRAFTER_ENV",
    "SG_DEFAULT_MODEL_ENV",
    "SPRUCE_LIB_DIR_ENV",
    "SPRUCE_MODEL_DIR_ENV",
    "ModelDownloadError",
    "detect_bundled_drafter",
    "download_maple_model",
    "get_default_maple_dir",
    "get_spruce_cache_dir",
    "get_spruce_lib_dir",
    "is_default_maple_ref",
    "is_valid_drafter_dir",
    "is_valid_model_dir",
    "resolve_maple_model",
]
