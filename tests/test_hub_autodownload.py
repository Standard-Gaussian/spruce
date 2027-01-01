"""Unit tests for Hugging Face Hub auto-download (`sg_infer/hub.py`) and native Metal wheel UX."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import huggingface_hub
import pytest
from typer.testing import CliRunner

from sg_infer import cli as cli_mod
from sg_infer import hub as hub_mod
from sg_infer.engine import native_metal as native_metal_mod
from sg_infer.server import app as server_app_mod
from sg_infer.server.prefix_cache import RadixPrefixCache

runner = CliRunner()


def _populate_fake_maple_dir(root: Path, *, with_drafter: bool = True) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps({"model_type": "gemma4"}), encoding="utf-8")
    (root / "model-00001-of-00001.safetensors").write_bytes(b"stub-weights")
    if with_drafter:
        drafter = root / "drafter"
        drafter.mkdir(parents=True, exist_ok=True)
        (drafter / "model.safetensors").write_bytes(b"stub-drafter")
    return root


def test_default_model_resolution_and_spruce_model_dir_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("SPRUCE_MODEL_DIR", raising=False)

    expected_default = tmp_path / ".cache" / "spruce" / "models" / "maple-26b-mlx"
    assert hub_mod.get_default_maple_dir() == expected_default
    assert hub_mod.is_default_maple_ref(None) is True
    assert hub_mod.is_default_maple_ref("") is True
    assert hub_mod.is_default_maple_ref("maple") is True
    assert hub_mod.is_default_maple_ref("standardgaussian/maple-26b-mlx") is True
    assert hub_mod.is_default_maple_ref("/tmp/custom-model") is False
    assert hub_mod.is_default_maple_ref("Qwen/Qwen3-0.6B") is False

    custom_cache = tmp_path / "custom_spruce_models" / "maple"
    monkeypatch.setenv("SPRUCE_MODEL_DIR", str(custom_cache))
    assert hub_mod.get_default_maple_dir() == custom_cache


def test_cache_hit_skips_download_and_autodetects_bundled_drafter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = _populate_fake_maple_dir(tmp_path / "cached_maple", with_drafter=True)
    monkeypatch.setenv("SPRUCE_MODEL_DIR", str(cache_dir))

    with patch.object(huggingface_hub, "snapshot_download") as mock_dl:
        for ref in (None, "maple", "standardgaussian/maple-26b-mlx"):
            model_path, drafter_path = hub_mod.resolve_maple_model(model=ref)
            assert model_path == str(cache_dir)
            assert drafter_path == str(cache_dir / "drafter")
        mock_dl.assert_not_called()

        # Explicit empty string disables bundled drafter
        model_path_no_draft, no_draft = hub_mod.resolve_maple_model(model="maple", drafter_path="")
        assert model_path_no_draft == str(cache_dir)
        assert no_draft is None


def test_cache_miss_invokes_snapshot_download_with_status_and_token(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "missing_maple"
    monkeypatch.setenv("SPRUCE_MODEL_DIR", str(cache_dir))
    monkeypatch.setenv("HF_TOKEN", "test_token_value")

    calls: list[dict[str, Any]] = []

    def _fake_snapshot_download(*, repo_id: str, local_dir: str, token: Any = None, **kwargs: Any) -> str:
        calls.append({"repo_id": repo_id, "local_dir": local_dir, "token": token, **kwargs})
        _populate_fake_maple_dir(Path(local_dir), with_drafter=True)
        return local_dir

    status_buf = io.StringIO()
    with patch.object(huggingface_hub, "snapshot_download", side_effect=_fake_snapshot_download):
        model_path, drafter_path = hub_mod.resolve_maple_model(
            model=None,
            auto_download=True,
            status_stream=status_buf,
        )

    assert len(calls) == 1
    assert calls[0]["repo_id"] == "standardgaussian/maple-26b-mlx"
    assert calls[0]["local_dir"] == str(cache_dir)
    assert calls[0]["token"] == "test_token_value"
    assert model_path == str(cache_dir)
    assert drafter_path == str(cache_dir / "drafter")

    status_line = status_buf.getvalue().strip()
    assert "Downloading Maple 26B MLX (~15.5 GB)" in status_line
    assert "standardgaussian/maple-26b-mlx" in status_line
    assert "\n" not in status_line


def test_explicit_local_model_path_bypasses_hub_download(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SPRUCE_MODEL_DIR", str(tmp_path / "empty_default"))
    local_dir = _populate_fake_maple_dir(tmp_path / "my_local_model", with_drafter=True)

    with patch.object(huggingface_hub, "snapshot_download") as mock_dl:
        model_path, drafter_path = hub_mod.resolve_maple_model(model=str(local_dir))
        assert model_path == str(local_dir)
        assert drafter_path == str(local_dir / "drafter")
        mock_dl.assert_not_called()


class _FakeHTTPError(Exception):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.response = SimpleNamespace(status_code=status_code)


@pytest.mark.parametrize(
    ("exc", "expected_fragments"),
    [
        (_FakeHTTPError(401, "401 Unauthorized"), ("401", "HF_TOKEN", "--model")),
        (_FakeHTTPError(404, "404 Not Found"), ("404", "HF_TOKEN", "--model")),
        (ConnectionError("Failed to establish a new connection: offline"), ("network", "--model")),
    ],
)
def test_friendly_error_handling_on_auth_not_found_and_offline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exc: Exception,
    expected_fragments: tuple[str, ...],
) -> None:
    monkeypatch.setenv("SPRUCE_MODEL_DIR", str(tmp_path / "unpopulated_cache"))

    with (
        patch.object(huggingface_hub, "snapshot_download", side_effect=exc),
        pytest.raises(hub_mod.ModelDownloadError) as exc_info,
    ):
        hub_mod.resolve_maple_model(model="standardgaussian/maple-26b-mlx", status_stream=io.StringIO())

    msg = str(exc_info.value)
    for fragment in expected_fragments:
        assert fragment in msg

    # CLI commands surface the friendly error with exit code 1 and no Python traceback
    with patch.object(huggingface_hub, "snapshot_download", side_effect=exc):
        for argv in ([], ["chat"], ["serve"]):
            res = runner.invoke(cli_mod.app, argv)
            assert res.exit_code == 1
            assert "ERROR:" in res.output
            assert "--model" in res.output
            assert "Traceback" not in res.output


def test_serve_defaults_to_maple_cache_and_bundled_drafter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = _populate_fake_maple_dir(tmp_path / "maple-26b-mlx", with_drafter=True)
    monkeypatch.setenv("SPRUCE_MODEL_DIR", str(cache_dir))

    captured: dict[str, Any] = {}

    class _StubBackend:
        model_id = "maple-26b-mlx"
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
        res = runner.invoke(cli_mod.app, ["serve", "--port", "9134"])
        assert res.exit_code == 0, res.output
        mock_run.assert_called_once()
        assert captured["model_path"] == str(cache_dir)
        assert captured["drafter_path"] == cache_dir / "drafter"


def test_native_metal_cache_build_unavailable_and_pure_mlx_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. When no in-tree dylib exists and no compiler is installed, raise clean NativeMetalUnavailableError
    lib_dir = tmp_path / "spruce_lib_cache"
    monkeypatch.setenv("SPRUCE_LIB_DIR", str(lib_dir))
    monkeypatch.setattr(native_metal_mod, "_DYLIB_PATH", tmp_path / "missing_in_tree" / "libsg_metal.dylib")

    with (
        patch.object(native_metal_mod, "_find_metal_compiler", return_value=None),
        pytest.raises(native_metal_mod.NativeMetalUnavailableError, match="xcode-select"),
    ):
        native_metal_mod.ensure_native_dylib()

    # 2. When a cached dylib with matching source hash exists under $SPRUCE_LIB_DIR, reuse without compiling
    mm_src = native_metal_mod._NATIVE_DIR / "sg_metal.mm"
    h_src = native_metal_mod._NATIVE_DIR / "sg_metal.h"
    src_hash = native_metal_mod._native_source_hash((mm_src, h_src))
    lib_dir.mkdir(parents=True, exist_ok=True)
    cached_lib = lib_dir / "libsg_metal.dylib"
    cached_lib.write_bytes(b"fake-dylib")
    (lib_dir / "libsg_metal.sha256").write_text(src_hash + "\n", encoding="utf-8")

    with patch.object(native_metal_mod, "_find_metal_compiler") as mock_find:
        resolved = native_metal_mod.ensure_native_dylib()
        assert resolved == cached_lib
        mock_find.assert_not_called()

    # 3. MLXLocalBackend falls back cleanly to pure MLX when NativeMetalEngine.from_pretrained fails
    model_dir = _populate_fake_maple_dir(tmp_path / "maple_fallback", with_drafter=False)

    class _FakeMLXModel:
        def parameters(self) -> dict[str, Any]:
            return {}

    class _FakeTok:
        eos_token_id = 2
        eos_token_ids = {2}

    mlx_load_calls: list[str] = []

    def _fake_mlx_load(target: str) -> tuple[Any, Any]:
        mlx_load_calls.append(target)
        return _FakeMLXModel(), _FakeTok()

    with (
        patch.object(
            server_app_mod,
            "_can_load_native_metal_pretrained_dir",
            return_value=(True, "gemma4"),
        ),
        patch.object(
            server_app_mod.NativeMetalEngine,
            "from_pretrained",
            side_effect=native_metal_mod.NativeMetalUnavailableError("clang++ unavailable"),
        ),
        patch("mlx_lm.load", side_effect=_fake_mlx_load),
    ):
        backend = server_app_mod.MLXLocalBackend(
            model_path=str(model_dir),
            engine_backend="metal",
            enable_grammar=False,
        )
        try:
            assert backend.native_metal_engine is None
            assert backend.active_engine == "mlx"
            assert mlx_load_calls == [str(model_dir)]
        finally:
            backend.close()
