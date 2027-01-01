"""Fast pure-CPU / mocked unit tests for Maple daily-driver CLI & server wiring.

Covers:
  (a) `sg-infer assistant --help` & `--dry-run` with `--drafter-path`, `--enable-web-tools`, `--image`
  (b) `sg-infer serve --help` & CLI forwarding of `--drafter-path`
  (c) `AssistantStackConfig`, `LocalAutoEngineProvider`, `OpenAIHTTPEngineProvider`,
      `UnifiedAssistant`, and `MLXLocalBackend` wiring for Tree drafter (R20 defaults),
      web tools, and multimodal `images` routing
  (d) `/v1/chat/completions` OpenAI `image_url` parsing (base64, local path, SSRF guard)
      forwarding extracted image bytes cleanly to `NativeMetalEngine.generate_multimodal()`.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient
from PIL import Image
from typer.testing import CliRunner

from sg_infer import cli as cli_mod
from sg_infer.runtime.protocols import CompletionResponse, ModelCapabilities
from sg_infer.runtime.unified_assistant import (
    AssistantStackConfig,
    LocalAutoEngineProvider,
    OpenAIHTTPEngineProvider,
    UnifiedAssistant,
)
from sg_infer.server import app as server_app_mod
from sg_infer.server.app import (
    GenerationOutput,
    GenerationRequest,
    MLXLocalBackend,
    MockBackend,
    _build_gemma4_multimodal_prompt_inputs,
    _extract_images_from_messages,
    create_app,
)
from sg_infer.server.prefix_cache import RadixPrefixCache

runner = CliRunner()


def _make_tiny_png_bytes(color: tuple[int, int, int] = (20, 140, 220)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color=color).save(buf, format="PNG")
    return buf.getvalue()


def _png_data_uri(raw: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


class _TinyTokenizer:
    eos_token_id = 2
    eos_token_ids = {2}

    def encode(self, text: str) -> list[int]:
        return [10 + (b % 50) for b in text.encode("utf-8")] or [10]

    def decode(self, ids: list[int]) -> str:
        mapping = {101: "Vision", 102: " OK", 103: "!", 201: "Fast", 202: " Tree"}
        return "".join(mapping.get(int(i), f"t{i}") for i in ids)


class _RecordingModelProvider:
    """Minimal ModelProvider recording every call's kwargs (including `images`)."""

    def __init__(self, responses: list[CompletionResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self._caps = ModelCapabilities(
            params_b=25.23,
            supports_native_metal=True,
            default_tool_dialect="gemma4",
            architecture="moe",
        )

    @property
    def model_id(self) -> str:
        return "gemma-4-26b-mock"

    @property
    def backend_name(self) -> str:
        return "sg_metal"

    @property
    def capabilities(self) -> ModelCapabilities:
        return self._caps

    def complete(
        self,
        messages: Any,
        *,
        tools: Any = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        effort: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        self.calls.append(
            {
                "messages": messages,
                "tools": tools,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "effort": effort,
                "kwargs": dict(kwargs),
            }
        )
        return self._responses.pop(0)

    def health(self) -> dict[str, Any]:
        return {"ok": True}

    def close(self) -> None:
        pass


# =============================================================================
# (a) `sg-infer assistant --help` & `--dry-run`
# =============================================================================


def test_assistant_help_and_dry_run_daily_superpowers(tmp_path: Path) -> None:
    help_res = runner.invoke(cli_mod.app, ["assistant", "--help"], env={"COLUMNS": "180"})
    assert help_res.exit_code == 0, help_res.output
    for flag in ("--drafter-path", "--enable-web-tools", "--no-enable-web-tools", "--image"):
        assert flag in help_res.output

    img1 = tmp_path / "shot1.png"
    img2 = tmp_path / "shot2.png"
    img1.write_bytes(_make_tiny_png_bytes((255, 0, 0)))
    img2.write_bytes(_make_tiny_png_bytes((0, 255, 0)))
    drafter_dir = tmp_path / "tree_drafter_drafter"
    drafter_dir.mkdir()

    # JSON dry-run with all 3 superpowers enabled (pure CPU, zero GPU weight load)
    dry_json = runner.invoke(
        cli_mod.app,
        [
            "assistant",
            "--model",
            "Qwen/Qwen3-4B-Instruct-2507",
            "--engine",
            "sg_metal",
            "--drafter-path",
            str(drafter_dir),
            "--enable-web-tools",
            "--image",
            str(img1),
            "--image",
            str(img2),
            "--workspace",
            str(tmp_path),
            "--dry-run",
            "--json",
        ],
    )
    assert dry_json.exit_code == 0, dry_json.output
    payload = json.loads(dry_json.output)
    assert payload["dry_run"] is True
    assert payload["images"] == [str(img1), str(img2)]
    stack = payload["stack"]
    assert stack["components"]["engine"]["drafter_path"] == str(drafter_dir)
    assert stack["components"]["tools"]["web_tools_enabled"] is True

    # Human dry-run shows Spec Drafter, Web Tools, and Images clearly
    dry_human = runner.invoke(
        cli_mod.app,
        [
            "assistant",
            "--model",
            "Qwen/Qwen3-4B-Instruct-2507",
            "--drafter-path",
            str(drafter_dir),
            "--enable-web-tools",
            "--image",
            str(img1),
            "--workspace",
            str(tmp_path),
            "--dry-run",
        ],
    )
    assert dry_human.exit_code == 0, dry_human.output
    assert "Spec Drafter" in dry_human.output
    assert str(drafter_dir) in dry_human.output
    assert "enabled (web_search, web_fetch)" in dry_human.output
    assert str(img1) in dry_human.output

    # Default offline safety: web tools disabled unless --enable-web-tools is passed
    dry_default = runner.invoke(
        cli_mod.app,
        [
            "assistant",
            "--model",
            "Qwen/Qwen3-4B-Instruct-2507",
            "--workspace",
            str(tmp_path),
            "--dry-run",
            "--json",
        ],
    )
    assert dry_default.exit_code == 0, dry_default.output
    default_payload = json.loads(dry_default.output)
    assert default_payload["stack"]["components"]["tools"]["web_tools_enabled"] is False
    assert default_payload["stack"]["components"]["engine"]["drafter_path"] is None
    assert default_payload["images"] == []

    # Missing image fails cleanly before loading model weights when not --dry-run
    missing_res = runner.invoke(
        cli_mod.app,
        [
            "assistant",
            "--model",
            "Qwen/Qwen3-4B-Instruct-2507",
            "--image",
            str(tmp_path / "does_not_exist.png"),
            "--prompt",
            "describe",
        ],
    )
    assert missing_res.exit_code != 0
    assert "Image file not found" in missing_res.output


# =============================================================================
# (b) `sg-infer serve --help` & `--drafter-path` forwarding
# =============================================================================


def test_serve_help_and_drafter_path_cli_forwarding(tmp_path: Path) -> None:
    help_res = runner.invoke(cli_mod.app, ["serve", "--help"], env={"COLUMNS": "180"})
    assert help_res.exit_code == 0, help_res.output
    assert "--drafter-path" in help_res.output

    drafter_dir = tmp_path / "tree_drafter_v21_everyday_drafter"
    drafter_dir.mkdir()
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
        res = runner.invoke(
            cli_mod.app,
            [
                "serve",
                "--model",
                str(tmp_path),
                "--engine",
                "metal",
                "--drafter-path",
                str(drafter_dir),
                "--port",
                "9123",
            ],
        )
        assert res.exit_code == 0, res.output
        mock_run.assert_called_once()
        assert captured["engine_backend"] == "metal"
        assert captured["drafter_path"] == drafter_dir


# =============================================================================
# (c) `AssistantStackConfig`, `UnifiedAssistant`, `LocalAutoEngineProvider`,
#     `OpenAIHTTPEngineProvider`, and Tree R20 wiring
# =============================================================================


def test_assistant_config_web_tools_drafter_and_images_routing(tmp_path: Path) -> None:
    # 1. Config defaults & JSON round-trip
    cfg_default = AssistantStackConfig(workspace_root=str(tmp_path))
    assert cfg_default.drafter_path is None
    assert cfg_default.enable_web_tools is False

    cfg = AssistantStackConfig(
        model="maple-26b-mlx",
        engine_backend="sg_metal",
        drafter_path=str(tmp_path / "tree_drafter"),
        enable_web_tools=True,
        workspace_root=str(tmp_path),
        memory_backend="none",
    )
    reloaded = AssistantStackConfig.from_dict(cfg.to_dict())
    assert reloaded.drafter_path == str(tmp_path / "tree_drafter")
    assert reloaded.enable_web_tools is True

    # Blank drafter_path normalizes cleanly to None
    assert AssistantStackConfig(drafter_path="   ").drafter_path is None

    # 2. LocalAutoEngineProvider passes drafter_path & images cleanly to MLXLocalBackend (mocked!)
    loaded_kwargs: dict[str, Any] = {}
    generated_reqs: list[GenerationRequest] = []

    class _FakeLocalBackend:
        native_metal_engine = object()
        tree_drafter_decoder = object()
        model = None

        def __init__(self, **kwargs: Any) -> None:
            loaded_kwargs.update(kwargs)

        def generate(self, req: GenerationRequest) -> GenerationOutput:
            generated_reqs.append(req)
            return GenerationOutput(
                request_id=req.request_id,
                model=req.model,
                content="Looked at screenshot!",
                prompt_tokens=20,
                completion_tokens=4,
            )

        def close(self) -> None:
            pass

    img_file = tmp_path / "screen.png"
    img_file.write_bytes(_make_tiny_png_bytes())

    with patch.object(server_app_mod, "MLXLocalBackend", _FakeLocalBackend):
        prov = LocalAutoEngineProvider(
            "maple-26b-mlx",
            preferred_backend="sg_metal",
            drafter_path=str(tmp_path / "tree_drafter"),
            workspace_root=tmp_path,
        )
        assert prov.is_loaded is False
        assert prov.health()["drafter_path"] == str(tmp_path / "tree_drafter")
        resp = prov.complete(
            [{"role": "user", "content": "What error is shown?"}],
            images=[img_file],
        )
        assert resp.content == "Looked at screenshot!"
        assert loaded_kwargs["engine_backend"] == "metal"
        assert loaded_kwargs["drafter_path"] == str(tmp_path / "tree_drafter")
        assert generated_reqs[0].images == [img_file]
        assert prov.health()["tree_drafter_active"] is True
        prov.close()

    # 3. UnifiedAssistant registers web_search + web_fetch when enabled, routes images on Turn 1 ONLY
    rec_provider = _RecordingModelProvider(
        [
            CompletionResponse(content="Screenshot shows a blue square.", model="gemma-4-26b-mock"),
            CompletionResponse(content="Plain text follow-up.", model="gemma-4-26b-mock"),
        ]
    )
    with UnifiedAssistant(cfg, engine=rec_provider) as asst:
        assert asst.tool_registry.get("web_search") is not None
        assert asst.tool_registry.get("web_fetch") is not None
        desc = asst.describe_stack()
        assert desc["components"]["tools"]["web_tools_enabled"] is True
        assert desc["components"]["engine"]["drafter_path"] == str(tmp_path / "tree_drafter")

        r1 = asst.chat_turn("Describe this image", images=[img_file])
        assert r1.answer == "Screenshot shows a blue square."
        assert r1.telemetry["image_count"] == 1
        assert rec_provider.calls[0]["kwargs"].get("images") == [img_file]

        r2 = asst.chat_turn("Now answer without images")
        assert r2.answer == "Plain text follow-up."
        assert r2.telemetry["image_count"] == 0
        assert "images" not in rec_provider.calls[1]["kwargs"]

    # 4. OpenAIHTTPEngineProvider encodes images as standard OpenAI data:image/png;base64,... URLs
    sent_payloads: list[dict[str, Any]] = []

    def _mock_transport(request: httpx.Request) -> httpx.Response:
        sent_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "model": "gemma-4-26b",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "HTTP OK"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2},
            },
        )

    http_client = httpx.Client(
        base_url="http://127.0.0.1:8080/v1",
        transport=httpx.MockTransport(_mock_transport),
    )
    http_prov = OpenAIHTTPEngineProvider("gemma-4-26b", client=http_client)
    http_res = http_prov.complete(
        [{"role": "user", "content": "Inspect image"}],
        images=[img_file],
    )
    assert http_res.content == "HTTP OK"
    user_content = sent_payloads[0]["messages"][-1]["content"]
    assert isinstance(user_content, list)
    assert user_content[0] == {"type": "text", "text": "Inspect image"}
    assert user_content[1]["type"] == "image_url"
    assert user_content[1]["image_url"]["url"].startswith("data:image/png;base64,")
    http_client.close()


# =============================================================================
# (d) `/v1/chat/completions` OpenAI Multimodal `image_url` + Tree R20 Wiring
# =============================================================================


class _MockNativeMetalEngine:
    """Pure-CPU mock of NativeMetalEngine verifying generate_multimodal & Tree calls."""

    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer
        self.max_seq_len = 8192
        self.activation_type = "geglu"
        self.eos_token_id = 2
        self.eos_token_ids = (2,)
        self.multimodal_calls: list[dict[str, Any]] = []
        self.closed = False

    def stats(self) -> Any:
        return SimpleNamespace(
            device_name="Apple M5 Pro (Mock)",
            supports_metal4_nax=True,
            weight_bytes_active_decode=1_000_000,
            weight_bytes_total_vram=2_000_000,
            kv_cache_bytes=128_000,
            kv_len=16,
            active_adapter_slot=0,
            last_prefill_ms=12.0,
            last_decode_ms=8.0,
            last_gpu_decode_ms=7.5,
        )

    def reset_kv(self) -> None:
        pass

    def prepare_prefix(self, prompt_ids: list[int]) -> int:
        del prompt_ids
        return 0

    def generate_multimodal(
        self,
        prompt: str,
        images: Any = None,
        **kwargs: Any,
    ) -> Any:
        self.multimodal_calls.append({"prompt": prompt, "images": list(images or []), "kwargs": kwargs})
        return SimpleNamespace(
            token_ids=[101, 102, 103],
            text="Vision OK!",
            prompt_tokens=300,
            generated_tokens=3,
            prefill_ms=14.0,
            decode_ms=9.0,
            proposed_tokens=6,
            accepted_tokens=5,
            vision_encode_ms=11.0,
            vision_soft_tokens=70,
        )

    def close(self) -> None:
        self.closed = True


def test_server_tree_drafter_r20_wiring_and_openai_multimodal_chat_completions(tmp_path: Path) -> None:
    tok = _TinyTokenizer()
    mock_native = _MockNativeMetalEngine(tok)
    drafter_dir = tmp_path / "tree_drafter_v21_everyday_drafter"
    drafter_dir.mkdir()
    model_dir = tmp_path / "maple_mock"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({"model_type": "gemma4"}), encoding="utf-8")

    tree_drafter_init_args: dict[str, Any] = {}
    tree_drafter_gen_calls: list[dict[str, Any]] = []

    class _FakeTreeDrafterDecoder:
        def __init__(self, engine: Any, drafter: Any, **kwargs: Any) -> None:
            tree_drafter_init_args["engine"] = engine
            tree_drafter_init_args["drafter"] = drafter
            tree_drafter_init_args["kwargs"] = kwargs

        def generate(self, prompt_ids: list[int], **kwargs: Any) -> Any:
            tree_drafter_gen_calls.append({"prompt_ids": list(prompt_ids), "kwargs": kwargs})
            return SimpleNamespace(
                token_ids=[201, 202],
                text="Fast Tree",
                prompt_tokens=len(prompt_ids),
                generated_tokens=2,
                prefill_ms=5.0,
                decode_ms=4.0,
                verify_calls=1,
                proposed_tokens=4,
                accepted_tokens=2,
                cached_tokens=0,
            )

    import sg_infer.engine.speculative.dflash_tree_v2_mlx as tree_drafter_mod

    with (
        patch.object(
            server_app_mod,
            "_can_load_native_metal_pretrained_dir",
            return_value=(True, "gemma4"),
        ),
        patch.object(
            server_app_mod.NativeMetalEngine,
            "from_pretrained",
            return_value=mock_native,
        ),
        patch.object(tree_drafter_mod, "load_dflash_tree_v2_mlx", return_value="fake_tree_drafter_weights"),
        patch.object(tree_drafter_mod, "DFlashTreeV2NativeSpecDecoder", _FakeTreeDrafterDecoder),
    ):
        backend = MLXLocalBackend(
            model_path=str(model_dir),
            engine_backend="metal",
            drafter_path=drafter_dir,
            enable_grammar=False,
        )

    try:
        # 1. Verify Tree R20 defaults (`tie_margin=1.00, ultra_tie_margin=0.0`)
        assert tree_drafter_init_args["engine"] is mock_native
        assert tree_drafter_init_args["drafter"] == "fake_tree_drafter_weights"
        assert tree_drafter_init_args["kwargs"]["tie_margin"] == 1.00
        assert tree_drafter_init_args["kwargs"]["ultra_tie_margin"] == 0.0
        assert backend.tree_drafter_decoder is not None

        client = TestClient(create_app(backend=backend))

        # 2. Telemetry advertises Tree drafter cleanly
        tel = client.get("/v1/telemetry").json()
        assert tel["active_engine"] == "libsg_metal"
        assert tel["engine"]["tree_drafter_active"] is True
        assert tel["engine"]["drafter_path"] == str(drafter_dir)

        # 3. Text-only turn goes straight through Tree decoder & NEVER calls generate_multimodal
        txt_resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "gemma-4-26b",
                "messages": [{"role": "user", "content": "Hello fast world"}],
                "max_tokens": 16,
                "temperature": 0.0,
            },
        )
        assert txt_resp.status_code == 200, txt_resp.text
        assert txt_resp.json()["choices"][0]["message"]["content"] == "Fast Tree"
        assert len(tree_drafter_gen_calls) == 1
        assert len(mock_native.multimodal_calls) == 0

        # 4. OpenAI multimodal `image_url` (base64 data URI) forwards exact bytes + tree_drafter_decoder!
        png_bytes = _make_tiny_png_bytes((12, 34, 56))
        mm_resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "gemma-4-26b",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "What color is this image?"},
                            {"type": "image_url", "image_url": {"url": _png_data_uri(png_bytes)}},
                        ],
                    }
                ],
                "max_tokens": 32,
                "temperature": 0.0,
            },
        )
        assert mm_resp.status_code == 200, mm_resp.text
        assert mm_resp.json()["choices"][0]["message"]["content"] == "Vision OK!"
        assert len(mock_native.multimodal_calls) == 1
        mm_call = mock_native.multimodal_calls[0]
        assert mm_call["images"] == [png_bytes]
        assert "<|image|>" in mm_call["prompt"]
        assert "What color is this image?" in mm_call["prompt"]
        assert mm_call["kwargs"]["tree_drafter_decoder"] is backend.tree_drafter_decoder

        # 5. Local file path + SSE streaming multimodal request works cleanly too!
        local_img = tmp_path / "local.png"
        local_png = _make_tiny_png_bytes((200, 100, 50))
        local_img.write_bytes(local_png)
        sse_resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "gemma-4-26b",
                "stream": True,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Stream this image"},
                            {"type": "image_url", "image_url": {"url": str(local_img)}},
                        ],
                    }
                ],
                "max_tokens": 16,
            },
        )
        assert sse_resp.status_code == 200
        assert "Vision" in sse_resp.text and "[DONE]" in sse_resp.text
        assert mock_native.multimodal_calls[-1]["images"] == [local_png]

        # 6. Strict SSRF & malformed image_url rejection (HTTP 400, zero outbound network fetch!)
        for bad_url in (
            "http://127.0.0.1:8080/secret.png",
            "http://169.254.169.254/latest/meta-data/",
            "http://localhost/admin.png",
            "ftp://example.com/img.png",
            "data:image/png;base64,!!!not-valid-base64!!!",
            "https://93.184.216.34/public.png",
        ):
            bad_resp = client.post(
                "/v1/chat/completions",
                json={
                    "model": "gemma-4-26b",
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "Check"},
                                {"type": "image_url", "image_url": {"url": bad_url}},
                            ],
                        }
                    ],
                },
            )
            assert bad_resp.status_code == 400, f"Expected 400 for {bad_url!r}, got {bad_resp.status_code}"
    finally:
        backend.close()


def test_multimodal_prompt_builder_and_text_only_mock_backend() -> None:
    raw = _make_tiny_png_bytes()
    msgs = [
        {"role": "system", "content": "Be concise."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Inspect"},
                {"type": "image_url", "image_url": {"url": _png_data_uri(raw)}},
            ],
        },
    ]
    extracted = _extract_images_from_messages(msgs)
    assert extracted == [raw]
    prompt, sys_p, raw_flag = _build_gemma4_multimodal_prompt_inputs(
        GenerationRequest(request_id="r1", model="gemma4", messages=msgs, images=extracted)
    )
    assert sys_p == "Be concise."
    assert raw_flag is False
    assert "<|image|>" in prompt and "Inspect" in prompt

    # Text-only requests through MockBackend remain 100% untouched
    client = TestClient(create_app(backend=MockBackend()))
    ok = client.post(
        "/v1/chat/completions",
        json={"model": "mock", "messages": [{"role": "user", "content": "Hi"}]},
    )
    assert ok.status_code == 200
