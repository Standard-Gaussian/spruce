"""Fast pure-CPU tests for the zero-knob daily terminal chat runtime."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from sg_infer.cli import app
from sg_infer.runtime.daily_chat import (
    DailyChatSession,
    _clean_display_answer,
    build_safe_tool_registry,
    resolve_default_daily_paths,
)
from sg_infer.runtime.protocols import CompletionResponse, ModelCapabilities
from sg_infer.runtime.unified_assistant import AssistantStackConfig, UnifiedAssistant

# 1x1 transparent PNG
_TINY_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
)


class _FakeModelProvider:
    def __init__(self) -> None:
        self._model_id = "maple-26b-mlx"
        self.last_images: list[Any] | None = None
        self.last_tools: list[dict[str, Any]] | None = None

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def backend_name(self) -> str:
        return "sg_metal"

    @property
    def capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            params_b=26.0,
            supports_native_metal=True,
            architecture="moe",
            weights_gib=15.44,
        )

    def complete(
        self,
        messages: Any,
        *,
        tools: Any = None,
        images: Any = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        self.last_images = list(images) if images else None
        self.last_tools = list(tools) if tools else []
        tag = f"[imgs={len(self.last_images)}]" if self.last_images else "[text]"
        return CompletionResponse(
            content=f"Mock reply {tag} (tools={len(self.last_tools)})",
            model=self._model_id,
        )

    def health(self) -> dict[str, Any]:
        return {"ok": True, "model_id": self.model_id}

    def close(self) -> None:
        return None


def _make_mock_session(tmp_path: Path) -> tuple[DailyChatSession, _FakeModelProvider]:
    fake = _FakeModelProvider()
    web_cfg = AssistantStackConfig(
        profile="byo",
        model="maple-26b-mlx",
        engine_backend="sg_metal",
        drafter_path="/tmp/fake_drafter",
        memory_backend="builtin",
        workspace_root=str(tmp_path),
        enable_web_tools=True,
    )
    off_cfg = AssistantStackConfig(
        profile="byo",
        model="maple-26b-mlx",
        engine_backend="sg_metal",
        drafter_path="/tmp/fake_drafter",
        memory_backend="builtin",
        workspace_root=str(tmp_path),
        enable_web_tools=False,
    )
    web_asst = UnifiedAssistant(web_cfg, engine=fake, tool_registry=build_safe_tool_registry(None))
    off_asst = UnifiedAssistant(
        off_cfg,
        engine=fake,
        memory=web_asst.memory,
        tool_registry=build_safe_tool_registry(None),
    )
    return DailyChatSession(web_assistant=web_asst, offline_assistant=off_asst), fake


def test_safe_tool_registry_disables_shell_and_file_mutations() -> None:
    reg = build_safe_tool_registry(None)
    assert reg.to_openai_tools() == []
    assert reg.policy.allow_mutations is False


def test_daily_chat_session_text_image_web_toggle_stream_and_reset(tmp_path: Path) -> None:
    session, fake = _make_mock_session(tmp_path)
    try:
        # Status reports Maple + fast drafter + memory + safe chat mode
        st = session.status()
        assert st["ready"] is True
        assert st["drafter_active"] is True
        assert st["workspace_tools"] is False

        # Warm load runs cleanly
        assert session.warm_load() >= 0.0

        # Web ON registers only web_search + web_fetch (no shell/file write!)
        r1 = session.chat("Hello!", web_search=True)
        assert "Mock reply [text]" in r1["answer"]
        web_tool_names = {t["function"]["name"] for t in (fake.last_tools or [])}
        assert web_tool_names == {"web_search", "web_fetch"}

        # Web OFF strips all tools completely AND supports local image path (preserving original file!)
        local_img = tmp_path / "shot.png"
        local_img.write_bytes(base64.b64decode(_TINY_PNG_B64))
        r2 = session.chat("What is this?", images=[local_img], web_search=False)
        assert "Mock reply [imgs=1]" in r2["answer"]
        assert fake.last_tools == []
        assert fake.last_images == [local_img]
        assert local_img.exists()

        # Also supports base64 data URLs and cleans up decoded temp file
        img_url = f"data:image/png;base64,{_TINY_PNG_B64}"
        events = list(
            session.stream_chat("Stream image test", images=[img_url], web_search=False, thinking=True)
        )
        types = [e["type"] for e in events]
        assert "text" in types
        assert types[-1] == "done"
        done = events[-1]
        assert "Mock reply [imgs=1]" in done["answer"]
        assert done["tok_s"] > 0
        assert done["thinking_enabled"] is True
        assert fake.last_images is not None
        assert not Path(fake.last_images[0]).exists()

        # Remote HTTP image URL rejected cleanly
        with pytest.raises(ValueError, match="local file path"):
            session.chat("hi", images=["http://127.0.0.1/x.png"])

        # Remember + Reset work cleanly
        rem = session.remember("style", "be concise")
        assert rem["accepted"] is True
        session.reset()
        assert session.web_assistant.session._messages == []
    finally:
        session.close()


def test_cli_bare_spruce_and_chat_dry_run_and_no_ui_command(tmp_path: Path) -> None:
    model_dir = tmp_path / "maple-26b-mlx"
    bundled = model_dir / "drafter"
    bundled.mkdir(parents=True)
    (bundled / "model.safetensors").write_bytes(b"stub")

    runner = CliRunner()

    # Bare `spruce` (no subcommand) launches terminal chat cleanly
    res_bare = runner.invoke(app, ["--model", str(model_dir), "--dry-run"])
    assert res_bare.exit_code == 0, res_bare.output
    assert "Maple" in res_bare.output
    assert '"drafter_active": true' in res_bare.output

    # `spruce chat` launches terminal chat cleanly
    res_chat = runner.invoke(app, ["chat", "--model", str(model_dir), "--dry-run"])
    assert res_chat.exit_code == 0, res_chat.output
    assert "Maple" in res_chat.output
    assert '"drafter_active": true' in res_chat.output

    # `spruce --help` lists `chat` and `serve`, and NO `ui` command
    res_help = runner.invoke(app, ["--help"], env={"COLUMNS": "180"})
    assert res_help.exit_code == 0, res_help.output
    assert "chat" in res_help.output
    assert "serve" in res_help.output
    for line in res_help.output.splitlines():
        tokens = line.split()
        assert not (tokens and tokens[0] == "ui"), f"Unexpected `ui` command in help: {line!r}"

    # Unknown subcommand 'ui' is rejected
    res_ui = runner.invoke(app, ["ui"])
    assert res_ui.exit_code != 0


def test_cli_interactive_terminal_chat_commands(tmp_path: Path) -> None:
    session, fake = _make_mock_session(tmp_path)
    img_path = tmp_path / "sample.png"
    img_path.write_bytes(base64.b64decode(_TINY_PNG_B64))

    runner = CliRunner()
    scripted_stdin = "\n".join(
        [
            "/web off",
            "/think off",
            f"/image {img_path}",
            "Describe this image",
            "/web on",
            "/new",
            "exit",
        ]
    ) + "\n"

    with patch.object(DailyChatSession, "from_defaults", return_value=session):
        res = runner.invoke(app, [], input=scripted_stdin)

    assert res.exit_code == 0, res.output
    assert "Web search: off" in res.output
    assert "Thinking mode: off" in res.output
    assert f"Attached {img_path.name}" in res.output
    assert "Mock reply [imgs=1]" in res.output
    assert "tok/s" in res.output
    assert "Web search: on" in res.output
    assert "Started a fresh chat" in res.output
    assert fake.last_images == [img_path]
    assert img_path.exists()


def test_clean_display_answer_strips_channel_and_turn_tags() -> None:
    messy = "<|im_start|>thought\n<|channel>thought\nsecret reasoning<channel|>Hello there!<turn|>"
    assert _clean_display_answer(messy) == "thought\nHello there!" or "Hello there!" in _clean_display_answer(messy)
    assert "<|channel>" not in _clean_display_answer(messy)
    assert "<turn|>" not in _clean_display_answer(messy)
    assert "<|im_start|>" not in _clean_display_answer(messy)


def test_sg_context_sqlite_cross_thread_safety(tmp_path: Path) -> None:
    """Regression test: cross-thread calls into DailyChatSession never hit SQLite thread errors."""
    from concurrent.futures import ThreadPoolExecutor

    fake = _FakeModelProvider()
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="spruce-test-sqlite")

    def _build() -> tuple[UnifiedAssistant, UnifiedAssistant]:
        cfg = AssistantStackConfig(
            profile="byo",
            model="maple-26b-mlx",
            engine_backend="sg_metal",
            memory_backend="auto",
            memory_dir=str(tmp_path / "mem"),
            workspace_root=str(tmp_path),
            enable_web_tools=True,
        )
        web = UnifiedAssistant(cfg, engine=fake, tool_registry=build_safe_tool_registry(None))
        off_cfg = AssistantStackConfig(
            profile="byo",
            model="maple-26b-mlx",
            engine_backend="sg_metal",
            memory_backend="auto",
            memory_dir=str(tmp_path / "mem"),
            workspace_root=str(tmp_path),
            enable_web_tools=False,
        )
        off = UnifiedAssistant(
            off_cfg,
            engine=fake,
            memory=web.memory,
            tool_registry=build_safe_tool_registry(None),
        )
        return web, off

    web_asst, off_asst = executor.submit(_build).result()
    session = DailyChatSession(
        web_assistant=web_asst,
        offline_assistant=off_asst,
        executor=executor,
    )
    try:
        resp = session.chat("hello cross-thread sqlite", web_search=True)
        assert "Mock reply [text]" in resp["answer"]
    finally:
        session.close()


def test_incremental_parser_streams_gemma4_thought_channel_and_tool_calls() -> None:
    from sg_infer.server.app import _IncrementalOutputParser

    parser = _IncrementalOutputParser()
    tokens = ["<|channel>", "thought", "\n", "Count ", "the r's.", "<channel|>", "There are ", "3."]
    reasoning: list[str] = []
    answer: list[str] = []
    for tok in tokens:
        for ch in parser.feed(tok):
            if ch.reasoning_delta:
                reasoning.append(ch.reasoning_delta)
            if ch.text_delta:
                answer.append(ch.text_delta)
    for ch in parser.flush():
        if ch.reasoning_delta:
            reasoning.append(ch.reasoning_delta)
        if ch.text_delta:
            answer.append(ch.text_delta)

    assert "".join(reasoning) == "Count the r's."
    assert "".join(answer) == "There are 3."

    # Gemma-4 native <|tool_call>call:fn{...}<tool_call|> streaming separation
    p2 = _IncrementalOutputParser()
    t_tokens = [
        "<|channel>",
        "thought",
        "\n",
        "Need web.",
        "<channel|>",
        "<|tool_call>",
        'call:web_search{query:<|"|>ai news<|"|>}',
        "<tool_call|>",
    ]
    r2: list[str] = []
    a2: list[str] = []
    for tok in t_tokens:
        for ch in p2.feed(tok):
            if ch.reasoning_delta:
                r2.append(ch.reasoning_delta)
            if ch.text_delta:
                a2.append(ch.text_delta)
    for ch in p2.flush():
        if ch.text_delta:
            a2.append(ch.text_delta)
    assert "".join(r2) == "Need web."
    assert "".join(a2) == ""
    assert len(p2.completed_tool_calls) == 1
    assert p2.completed_tool_calls[0].name == "web_search"
    assert p2.completed_tool_calls[0].arguments == {"query": "ai news"}


def test_resolve_default_daily_paths_autodetects_bundled_drafter(tmp_path: Path) -> None:
    model_dir = tmp_path / "maple-26b-mlx"
    bundled = model_dir / "drafter"
    bundled.mkdir(parents=True)
    (bundled / "model.safetensors").write_bytes(b"stub")

    resolved_model, resolved_drafter = resolve_default_daily_paths(model=str(model_dir))
    assert resolved_model == str(model_dir)
    assert resolved_drafter == str(bundled)

    # Explicit empty string disables drafter even when bundled drafter exists
    _, disabled_drafter = resolve_default_daily_paths(model=str(model_dir), drafter_path="")
    assert disabled_drafter is None
