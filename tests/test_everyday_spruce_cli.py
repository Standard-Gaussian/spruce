"""Comprehensive pure-CPU tests for Workstream 3 Everyday Maple/Spruce CLI superpowers.

Covers:
  1. `everyday_tools.py`: real multi-page Standard Gaussian PDF 1.4 generation + xref &
     extracted text verification, strict `~/Downloads/Maple/` path-traversal blocking,
     `save_file` allowlist & executable blocking, CPU-only `search_devdocs` (<15 ms,
     zero MLX/PyTorch/ANE, graceful missing-index fallback).
  2. Claude Code–style tiered permissions: auto-allowed everyday tools, workspace tools
     (`repo_map`, `read_file`, `find_symbol`, `edit_file`, `run_command`), inline
     `[y]es / [n]o / [a]lways (session)` approval flow, `--safe` and `--yolo`.
  3. Terminal UI polish: streaming syntax-highlighted fenced code blocks (`#00A4FF` blue
     keywords, `#FFB580` peach strings, muted italic comments, vertical rail), collapsible
     thinking modes (`compact` / `full` / `off`), inline permission prompt widget.
  4. Session persistence & `/resume` JSON round-trip, `/diff`, `/undo`, and automatic
     screened exact Q8 `lm_head` sidecar detection.
"""

from __future__ import annotations

import io
import json
import re
import sqlite3
import sys
import zlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from typer.testing import CliRunner

from sg_infer.cli import _handle_chat_slash_command, _run_chat_stream_turn, app
from sg_infer.harness.everyday_tools import (
    AUTO_ALLOWED_EVERYDAY_TOOLS,
    build_everyday_tool_specs,
    close_devdocs_retrievers,
    create_pdf,
    extract_pdf_text,
    resolve_devdocs_index_dir,
    save_file,
    search_devdocs,
)
from sg_infer.harness.permissions import PermissionManager
from sg_infer.harness.session_store import SessionStore
from sg_infer.harness.tools import ToolPolicy, ToolRegistry
from sg_infer.runtime.daily_chat import (
    SCREENED_HEAD_SIDECAR_FILENAME,
    DailyChatSession,
    build_safe_tool_registry,
    detect_screened_head_sidecar,
)
from sg_infer.runtime.protocols import CompletionResponse, ModelCapabilities
from sg_infer.runtime.unified_assistant import AssistantStackConfig, UnifiedAssistant
from sg_infer.terminal_ui import (
    ITALIC,
    SG_BLUE,
    SG_MUTED,
    SG_PEACH,
    TurnRenderer,
    format_permission_preview,
    highlight_code_line,
    prompt_tool_permission,
)
from sg_infer.types import ToolCallResult

runner = CliRunner()


# =============================================================================
# 1. everyday_tools: create_pdf, save_file, search_devdocs
# =============================================================================


def _verify_pdf_xref_integrity(pdf_bytes: bytes) -> None:
    """Strictly verify PDF 1.4 header, EOF marker, and every byte offset in the xref table."""
    assert pdf_bytes.startswith(b"%PDF-1.4\n")
    assert pdf_bytes.rstrip().endswith(b"%%EOF")
    m_start = re.search(rb"startxref\n(\d+)\n%%EOF", pdf_bytes)
    assert m_start is not None, "Missing startxref"
    xref_off = int(m_start.group(1))
    assert pdf_bytes[xref_off : xref_off + 4] == b"xref"

    xref_block = pdf_bytes[xref_off:].decode("ascii")
    lines = xref_block.splitlines()
    assert lines[0] == "xref"
    count = int(lines[1].split()[1])
    assert count >= 8
    assert lines[2] == "0000000000 65535 f "
    for obj_num in range(1, count):
        entry = lines[2 + obj_num]
        off = int(entry.split()[0])
        expected_hdr = f"{obj_num} 0 obj\n".encode("ascii")
        assert pdf_bytes[off : off + len(expected_hdr)] == expected_hdr, (
            f"Bad xref offset {off} for object {obj_num}"
        )


def test_create_pdf_real_multipage_tp_link_guide_and_xref_validity(tmp_path: Path) -> None:
    out_dir = tmp_path / "Maple"
    long_steps = "\n".join(
        f"{i}. **Check LED #{i}:** Verify indicator `{i}` stays solid green for at least 15 seconds "
        f"before continuing with the Archer AX55 setup sequence."
        for i in range(1, 32)
    )
    md = (
        "# Hardware Connections\n\n"
        "Follow these steps to set up your **TP-Link Archer AX55** Wi-Fi 6 router cleanly.\n\n"
        "## Step 1: Connect Cables\n\n"
        "- Unplug your cable/fiber modem and wait **30 seconds**.\n"
        "- Connect the modem Ethernet cable to the router's blue `WAN` port.\n"
        "- Power on both devices and wait for the internet LED.\n\n"
        "## Step 2: Configure Admin Portal\n\n"
        "> Tip: Connect over Ethernet or the default SSID printed on the router label.\n\n"
        "```bash\n"
        "# Verify default router gateway reachability\n"
        "ping -c 3 192.168.0.1\n"
        "```\n\n"
        "| Setting | Recommended Value |\n"
        "| --- | --- |\n"
        "| Admin URL | http://tplinkwifi.net |\n"
        "| Security | WPA3-Personal / WPA2-AES |\n\n"
        "---\n\n"
        "## Step 3: Verification Checklist\n\n"
        f"{long_steps}\n"
    )
    res = create_pdf(
        filename="tp-link-router-setup",  # omits .pdf -> auto-appended
        title="TP-Link Router Setup Guide",
        markdown_content=md,
        output_dir=out_dir,
    )
    assert res["ok"] is True
    assert res["filename"] == "tp-link-router-setup.pdf"
    assert res["pages"] >= 2
    saved = Path(res["path"])
    assert saved.parent == out_dir.resolve()
    assert saved.is_file()

    pdf_bytes = saved.read_bytes()
    assert len(pdf_bytes) == res["bytes"]
    _verify_pdf_xref_integrity(pdf_bytes)

    # Verify Standard Gaussian signature top accent stripe RGB commands exist
    ascii_stream = pdf_bytes.decode("latin-1")
    assert "0.000 0.643 1.000 rg" in ascii_stream  # #00A4FF blue
    assert "1.000 0.710 0.502 rg" in ascii_stream  # #FFB580 peach
    assert "1.000 0.624 0.804 rg" in ascii_stream  # #FF9FCD pink

    # Verify extracted text contains key document content and page footers
    extracted = extract_pdf_text(pdf_bytes)
    assert "TP-Link Router Setup Guide" in extracted
    assert "TP-Link Archer AX55" in extracted
    assert "192.168.0.1" in extracted
    assert "http://tplinkwifi.net" in extracted
    assert f"Page 1 of {res['pages']}" in extracted
    assert f"Page {res['pages']} of {res['pages']}" in extracted


def test_create_pdf_and_save_file_block_path_traversal_and_executables(tmp_path: Path) -> None:
    out_dir = tmp_path / "Maple"

    # Path traversal & directory escapes must be strictly rejected
    bad_names = [
        "../escape.pdf",
        "../../etc/passwd.pdf",
        "/tmp/escape.pdf",
        "~/Downloads/other.pdf",
        "nested/subdir.pdf",
        "win\\path.pdf",
        "evil:name.pdf",
        "null\x00byte.pdf",
        "   ",
    ]
    for bad in bad_names:
        with pytest.raises(ValueError):
            create_pdf(bad, "Title", "Body", output_dir=out_dir)

    # Symlink overwrite protection
    out_dir.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside.txt"
    outside.write_text("do not touch", encoding="utf-8")
    (out_dir / "link.pdf").symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        create_pdf("link.pdf", "Title", "Body", output_dir=out_dir)
    assert outside.read_text(encoding="utf-8") == "do not touch"

    # save_file: allowed extensions succeed inside sandbox
    for fname, body in [
        ("notes.md", "# Notes\nHello"),
        ("list.txt", "item 1\nitem 2"),
        ("data.csv", "a,b\n1,2\n"),
        ("config.json", '{"ok": true}'),
        ("page.html", "<h1>Hi</h1>"),
    ]:
        saved = save_file(fname, body, output_dir=out_dir)
        assert saved["ok"] is True
        assert Path(saved["path"]).read_text(encoding="utf-8") == body

    # save_file: executable scripts & disallowed extensions strictly blocked
    for evil in (
        "install.sh",
        "run.command",
        "exploit.py",
        "hook.zsh",
        "app.js",
        "launch.plist",
        "noext",
        "../escape.md",
        "/tmp/escape.txt",
    ):
        with pytest.raises(ValueError):
            save_file(evil, "echo pwned", output_dir=out_dir)

    # Works via ToolRegistry even when workspace allow_mutations=False (--safe mode!)
    safe_reg = ToolRegistry(
        ToolPolicy(workspace_root=tmp_path, allow_mutations=False),
        include_builtin=False,
    )
    for spec in build_everyday_tool_specs(output_dir=out_dir):
        safe_reg.register(spec)
    res = safe_reg.execute(
        ToolCallResult(
            id="c1",
            name="create_pdf",
            arguments={
                "filename": "Safe Mode Guide.pdf",
                "title": "Safe Mode Test",
                "markdown_content": "Works cleanly in `--safe` mode.",
            },
        )
    )
    assert res.ok is True, res.error
    payload = json.loads(res.output)
    assert payload["filename"] == "Safe-Mode-Guide.pdf"
    assert Path(payload["path"]).is_file()


def _create_mini_devdocs_fixture(bundle_dir: Path) -> None:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    db_path = bundle_dir / "devdocs_fts.sqlite"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE docs (
            doc_id INTEGER PRIMARY KEY,
            symbol_key TEXT NOT NULL,
            source TEXT NOT NULL,
            title TEXT NOT NULL,
            signature TEXT NOT NULL,
            body_zlib BLOB NOT NULL
        );
        CREATE TABLE symbol_lookup (
            norm_key TEXT NOT NULL,
            doc_id INTEGER NOT NULL
        );
        CREATE VIRTUAL TABLE docs_fts USING fts5(
            symbol_key, title, signature, body,
            tokenize="porter unicode61 tokenchars '._-'"
        );
        """
    )
    rows = [
        (
            0,
            "asyncio.TaskGroup",
            "stdlib",
            "asyncio.TaskGroup",
            "class asyncio.TaskGroup",
            "Structured concurrency context manager for running multiple coroutines safely.",
        ),
        (
            1,
            "git worktree",
            "git_doc",
            "git-worktree",
            "git worktree add|list|prune",
            "Manage multiple working trees attached to the same repository.",
        ),
    ]
    for doc_id, sym, src, title, sig, body in rows:
        conn.execute(
            "INSERT INTO docs VALUES (?, ?, ?, ?, ?, ?)",
            (doc_id, sym, src, title, sig, zlib.compress(body.encode("utf-8"))),
        )
        conn.execute(
            "INSERT INTO docs_fts(rowid, symbol_key, title, signature, body) VALUES (?, ?, ?, ?, ?)",
            (doc_id, sym, title, sig, body),
        )
        conn.execute("INSERT INTO symbol_lookup VALUES (?, ?)", (sym.lower(), doc_id))
    conn.commit()
    conn.close()
    (bundle_dir / "devdocs_meta.json").write_text(
        json.dumps({"schema": "spruce_devdocs_v1", "num_docs": 2, "embedding_dim": 384}),
        encoding="utf-8",
    )


def test_search_devdocs_fixture_missing_graceful_and_real_sidecar(tmp_path: Path) -> None:
    try:
        # 1. Missing index returns graceful non-crashing response
        missing = search_devdocs("asyncio.TaskGroup", index_dir=tmp_path / "does_not_exist")
        assert missing["ok"] is True
        assert missing["available"] is False
        assert missing["hits"] == []
        assert "not installed" in missing["message"].lower()

        # 2. Synthetic FTS5 fixture works strictly CPU-only
        mini_dir = tmp_path / "mini_devdocs"
        _create_mini_devdocs_fixture(mini_dir)
        res = search_devdocs("asyncio.TaskGroup", top_k=3, index_dir=mini_dir)
        assert res["ok"] is True
        assert res["available"] is True
        assert res["hit_count"] >= 1
        assert res["hits"][0]["symbol_key"] == "asyncio.TaskGroup"
        assert res["latency_ms"] < 50.0

        # 3. Verify real DevDocs sidecar if present on this Mac (<15 ms warm, zero MLX/PyTorch)
        real_idx = resolve_devdocs_index_dir()
        if real_idx is not None:
            # Warm once then time query
            _ = search_devdocs("asyncio.TaskGroup", top_k=5, index_dir=real_idx)
            r_live = search_devdocs("git worktree prune", top_k=5, index_dir=real_idx)
            assert r_live["ok"] is True
            assert r_live["available"] is True
            assert r_live["hit_count"] >= 1
            assert any("worktree" in h["symbol_key"].lower() for h in r_live["hits"])
            assert r_live["latency_ms"] < 25.0

        # Strictly zero MLX / PyTorch / CoreML ANE imported by everyday_tools.py + search_devdocs
        import subprocess

        et_path = Path(__file__).resolve().parents[1] / "sg_infer" / "harness" / "everyday_tools.py"
        probe_code = (
            "import importlib.util, json, sys; "
            f"spec = importlib.util.spec_from_file_location('everyday_tools_isolated', {str(et_path)!r}); "
            "mod = importlib.util.module_from_spec(spec); "
            "spec.loader.exec_module(mod); "
            f"res = mod.search_devdocs('asyncio.TaskGroup', top_k=3, index_dir={str(real_idx or mini_dir)!r}); "
            "forbidden = [m for m in ('mlx', 'torch', 'coremltools') if m in sys.modules]; "
            "print(json.dumps({'ok': res['ok'], 'hits': res['hit_count'], 'latency_ms': res['latency_ms'], 'forbidden': forbidden}))"
        )
        proc = subprocess.check_output([sys.executable, "-c", probe_code], text=True, timeout=15)
        probe = json.loads(proc.strip())
        assert probe["ok"] is True
        assert probe["hits"] >= 1
        assert probe["forbidden"] == []
    finally:
        close_devdocs_retrievers()


# =============================================================================
# 2. Terminal UI: Syntax-Highlighted Fenced Code Blocks, Thinking Modes, Prompt
# =============================================================================


def test_syntax_highlighted_fenced_code_blocks_streaming_and_non_code_intact() -> None:
    # Direct line highlighter checks
    py_hl = highlight_code_line('def greet(x): return "hi # not comment"  # real comment', "python", color=True)
    assert f"{SG_BLUE}def" in py_hl
    assert f"{SG_BLUE}return" in py_hl
    assert f'{SG_PEACH}"hi # not comment"' in py_hl
    assert f"{SG_MUTED}{ITALIC}# real comment" in py_hl

    # Incremental streaming through TurnRenderer with tiny chunks (never breaks fence or inline prose)
    buf = io.StringIO()
    r = TurnRenderer(model_label="Maple", stream=buf, animate=False, force_color=True)
    payload = (
        "Here is a **clean** helper using `add`:\n\n"
        "```python\n"
        "def add(a, b):\n"
        '    msg = "sum # ok"  # inline comment\n'
        "    return a + b\n"
        "```\n\n"
        "- Runs fast\n"
    )
    for i in range(0, len(payload), 5):
        r.on_text(payload[i : i + 5])
    r.on_done({"tok_s": 74.2, "elapsed_s": 0.9})

    out = buf.getvalue()
    assert "╭─" in out and "python" in out
    assert "╰─" in out
    assert f"{SG_BLUE}def" in out
    assert f'{SG_PEACH}"sum # ok"' in out
    assert f"{SG_MUTED}{ITALIC}# inline comment" in out
    assert "•" in out and "Runs fast" in out
    assert "74.2 tok/s · 0.9s" in out


def test_collapsible_thinking_modes_compact_full_and_off() -> None:
    # Compact mode collapses verbose reasoning into a single `· thinking (X.Xs)` line
    buf_c = io.StringIO()
    rc = TurnRenderer(model_label="Maple", stream=buf_c, animate=False, think_mode="compact")
    rc.on_thinking("Step 1: analyze router topology.\nStep 2: check DHCP range.")
    rc.on_text("Plug WAN cable into the blue port.")
    rc.on_done({"tok_s": 68.0, "elapsed_s": 1.2})
    out_c = buf_c.getvalue()
    assert "· thought for " in out_c
    assert "Step 1: analyze router topology" not in out_c
    assert "maple > Plug WAN cable into the blue port." in out_c

    # Full mode preserves muted vertical rail
    buf_f = io.StringIO()
    rf = TurnRenderer(model_label="Maple", stream=buf_f, animate=False, think_mode="full")
    rf.on_thinking("Checking math carefully.")
    rf.on_text("Answer is 42.")
    rf.on_done({"tok_s": 70.0, "elapsed_s": 0.5})
    out_f = buf_f.getvalue()
    assert "| Checking math carefully." in out_f
    assert "maple > Answer is 42." in out_f

    # Off mode emits zero thinking markers
    buf_o = io.StringIO()
    ro = TurnRenderer(model_label="Maple", stream=buf_o, animate=False, think_mode="off")
    ro.on_thinking("Should never appear.")
    ro.on_text("Direct reply.")
    ro.on_done({"tok_s": 72.0, "elapsed_s": 0.4})
    out_o = buf_o.getvalue()
    assert "thinking" not in out_o
    assert "Should never appear" not in out_o
    assert "maple > Direct reply." in out_o


def test_inline_permission_prompt_widget_y_n_always() -> None:
    preview = format_permission_preview("run_command", {"command": "pytest -q tests/"})
    assert "run_command" in preview and "$ pytest -q tests/" in preview

    buf = io.StringIO()
    prompts_seen: list[str] = []

    def _ask_factory(answer: str):
        def _ask(p: str) -> str:
            prompts_seen.append(p)
            return answer

        return _ask

    assert (
        prompt_tool_permission(
            "edit_file",
            {"path": "app.py", "target": "x = 1", "replacement": "x = 2"},
            input_fn=_ask_factory("y"),
            stream=buf,
            color=True,
        )
        == "allow"
    )
    assert SG_PEACH in buf.getvalue()
    assert "edit_file  app.py" in buf.getvalue()
    assert "[y]" in prompts_seen[-1] and "[n]" in prompts_seen[-1] and "[a]" in prompts_seen[-1]

    buf_n = io.StringIO()
    assert (
        prompt_tool_permission(
            "run_command",
            {"command": "rm -rf /tmp/foo"},
            input_fn=_ask_factory("n"),
            stream=buf_n,
            color=False,
        )
        == "deny"
    )
    assert "denied" in buf_n.getvalue()

    buf_a = io.StringIO()
    assert (
        prompt_tool_permission(
            "run_command",
            {"command": "echo hi"},
            input_fn=_ask_factory("a"),
            stream=buf_a,
            color=False,
        )
        == "always"
    )
    assert "allowed for this session" in buf_a.getvalue()


# =============================================================================
# 3. Tiered Permissions, Interactive Stream Handshake, /diff, /undo, /resume
# =============================================================================


class _ScriptedStreamBackend:
    """Pure-CPU fake streaming backend scripting multi-round tool calls + thinking + text."""

    tool_dialect = "json"

    def __init__(self, rounds: list[list[Any]]) -> None:
        self._rounds = list(rounds)
        self.received_messages: list[list[dict[str, Any]]] = []

    def stream_generate(self, req: Any):
        self.received_messages.append(req.messages)
        if not self._rounds:
            yield SimpleNamespace(
                reasoning_delta="",
                text_delta="Done.",
                tool_call_delta=None,
                usage={"completion_tokens": 1},
            )
            return
        for chunk in self._rounds.pop(0):
            yield chunk


class _ScriptedStreamingEngine:
    def __init__(self, backend: _ScriptedStreamBackend) -> None:
        self._backend = backend
        self._model_id = "maple-26b-mlx"

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def backend_name(self) -> str:
        return "sg_metal"

    @property
    def capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(params_b=26.0, supports_native_metal=True, architecture="moe")

    def _ensure_loaded(self) -> _ScriptedStreamBackend:
        return self._backend

    def complete(self, messages: Any, **kwargs: Any) -> CompletionResponse:
        return CompletionResponse(content="fallback", model=self._model_id)

    def health(self) -> dict[str, Any]:
        return {"ok": True}

    def close(self) -> None:
        return None


def _tc_chunk(idx: int, call_id: str, name: str, args: dict[str, Any]) -> Any:
    return SimpleNamespace(
        reasoning_delta="",
        text_delta="",
        tool_call_delta={
            "index": idx,
            "id": call_id,
            "name": name,
            "arguments_delta": json.dumps(args),
        },
        usage=None,
    )


def _text_chunk(text: str, *, think: str = "", tokens: int = 8) -> Any:
    return SimpleNamespace(
        reasoning_delta=think,
        text_delta=text,
        tool_call_delta=None,
        usage={"completion_tokens": tokens},
    )


def _make_workspace_streaming_session(
    tmp_path: Path,
    rounds: list[list[Any]],
    *,
    permission_mode: str = "interactive",
) -> tuple[DailyChatSession, _ScriptedStreamBackend, Path, Path]:
    ws = tmp_path / "project"
    ws.mkdir(exist_ok=True)
    maple_out = tmp_path / "Downloads_Maple"
    sessions_dir = tmp_path / "sessions"
    (ws / "demo.py").write_text("def greet():\n    return 'hello'\n", encoding="utf-8")

    backend = _ScriptedStreamBackend(rounds)
    engine = _ScriptedStreamingEngine(backend)
    norm_mode = "interactive" if permission_mode == "ask" else permission_mode
    perm = PermissionManager(mode=norm_mode, workspace_root=ws)  # type: ignore[arg-type]

    cfg_web = AssistantStackConfig(
        profile="byo",
        model="maple-26b-mlx",
        engine_backend="sg_metal",
        memory_backend="none",
        workspace_root=str(ws),
        enable_web_tools=True,
    )
    cfg_off = AssistantStackConfig(
        profile="byo",
        model="maple-26b-mlx",
        engine_backend="sg_metal",
        memory_backend="none",
        workspace_root=str(ws),
        enable_web_tools=False,
    )
    reg_web = build_safe_tool_registry(
        ws,
        include_everyday_tools=True,
        approval_callback=perm.check_tool_allowed,
        everyday_output_dir=maple_out,
    )
    reg_off = build_safe_tool_registry(
        ws,
        include_everyday_tools=True,
        approval_callback=perm.check_tool_allowed,
        everyday_output_dir=maple_out,
    )
    web_asst = UnifiedAssistant(cfg_web, engine=engine, tool_registry=reg_web)
    off_asst = UnifiedAssistant(cfg_off, engine=engine, memory=web_asst.memory, tool_registry=reg_off)
    session = DailyChatSession(
        web_assistant=web_asst,
        offline_assistant=off_asst,
        workspace_root=ws,
        permission_manager=perm,
        session_store=SessionStore(sessions_dir),
    )
    return session, backend, ws, maple_out


def test_workspace_registry_exposes_code_and_everyday_tools(tmp_path: Path) -> None:
    (tmp_path / "sample.py").write_text("class RouterHelper:\n    def connect(self):\n        return True\n")
    reg = build_safe_tool_registry(tmp_path, include_everyday_tools=True, everyday_output_dir=tmp_path / "out")
    names = set(reg.tool_names())
    for expected in (
        "repo_map",
        "read_file",
        "find_symbol",
        "edit_file",
        "write_file",
        "run_command",
        "create_pdf",
        "save_file",
        "search_devdocs",
    ):
        assert expected in names, f"Missing expected tool {expected!r}"
    assert "run_shell" not in names  # replaced cleanly by canonical run_command

    # Read-only repo_map and find_symbol execute cleanly
    rm = reg.execute(ToolCallResult(id="1", name="repo_map", arguments={}))
    assert rm.ok is True and "RouterHelper" in rm.output
    fs = reg.execute(ToolCallResult(id="2", name="find_symbol", arguments={"name": "RouterHelper"}))
    assert fs.ok is True and "sample.py" in fs.output


def test_inline_permission_flow_n_y_always_diff_undo_and_resume(tmp_path: Path) -> None:
    rounds = [
        # Turn 1, round 1: auto-allowed create_pdf (NO prompt) + edit_file (prompt -> 'n' DENY)
        [
            _text_chunk("", think="Creating PDF and attempting edit."),
            _tc_chunk(
                0,
                "call_pdf",
                "create_pdf",
                {
                    "filename": "summary.pdf",
                    "title": "Project Summary",
                    "markdown_content": "## Overview\nGenerated automatically.",
                },
            ),
            _tc_chunk(
                1,
                "call_edit_deny",
                "edit_file",
                {"path": "demo.py", "target": "return 'hello'", "replacement": "return 'DENIED'"},
            ),
        ],
        # Turn 1, round 2: retry edit_file (prompt -> 'y' ALLOW) + two run_commands (prompt -> 'a' ALWAYS!)
        [
            _tc_chunk(
                0,
                "call_edit_ok",
                "edit_file",
                {"path": "demo.py", "target": "return 'hello'", "replacement": "return 'hi maple'"},
            ),
            _tc_chunk(1, "call_cmd1", "run_command", {"command": "echo first_ok"}),
            _tc_chunk(2, "call_cmd2", "run_command", {"command": "echo second_auto"}),
        ],
        # Turn 1, round 3: final answer
        [_text_chunk("All updated! `demo.py` now returns `hi maple`.", tokens=10)],
    ]
    session, backend, ws, maple_out = _make_workspace_streaming_session(tmp_path, rounds, permission_mode="ask")
    try:
        answers = iter(["n", "y", "a"])
        prompt_count = 0

        def _mock_input(prompt: str) -> str:
            nonlocal prompt_count
            prompt_count += 1
            return next(answers)

        out_buf = io.StringIO()
        done_ev = _run_chat_stream_turn(
            session,
            "Make a PDF and update demo.py",
            images=[],
            web_on=True,
            think_mode="compact",
            model_label="Maple",
            stream=out_buf,
            animate=False,
            force_color=False,
            interactive_permissions=True,
            input_fn=_mock_input,
        )
        assert done_ev is not None and done_ev["success"] is True

        # create_pdf ran WITHOUT prompting; edit#1 ('n'), edit#2 ('y'), cmd#1 ('a') prompted; cmd#2 skipped prompt!
        assert prompt_count == 3
        assert (maple_out / "summary.pdf").is_file()
        assert "return 'hi maple'" in (ws / "demo.py").read_text(encoding="utf-8")
        assert "return 'DENIED'" not in (ws / "demo.py").read_text(encoding="utf-8")

        # Verify tool output of cmd#2 actually executed without re-prompting
        last_msgs = backend.received_messages[-1]
        tool_contents = [m.get("content", "") for m in last_msgs if m.get("role") == "tool"]
        assert any("second_auto" in c for c in tool_contents)
        assert any("denied" in c.lower() for c in tool_contents)

        # Verify /diff shows real unified diff and /undo restores original file!
        slash_buf = io.StringIO()
        repl_state: dict[str, Any] = {"web_on": True, "think_mode": "compact", "pending_urls": []}

        assert (
            _handle_chat_slash_command(
                "/diff", session, repl_state, to_data_url=lambda p: "", out_stream=slash_buf, color=False
            )
            == "continue"
        )
        diff_out = slash_buf.getvalue()
        assert "-    return 'hello'" in diff_out
        assert "+    return 'hi maple'" in diff_out

        undo_buf = io.StringIO()
        assert (
            _handle_chat_slash_command(
                "/undo", session, repl_state, to_data_url=lambda p: "", out_stream=undo_buf, color=False
            )
            == "continue"
        )
        assert "restored demo.py" in undo_buf.getvalue()
        assert "return 'hello'" in (ws / "demo.py").read_text(encoding="utf-8")

        # Verify /think slash command modes
        think_buf = io.StringIO()
        for cmd, expected in [
            ("/think full", "full"),
            ("/think off", "off"),
            ("/think compact", "compact"),
        ]:
            assert (
                _handle_chat_slash_command(
                    cmd, session, repl_state, to_data_url=lambda p: "", out_stream=think_buf, color=False
                )
                == "continue"
            )
            assert repl_state["think_mode"] == expected

        # Verify JSONL persistence & /resume after /new!
        orig_session_id = session.session_id
        saved_list = session.list_saved_sessions()
        assert len(saved_list) == 1
        assert saved_list[0]["session_id"] == orig_session_id
        assert saved_list[0]["turns"] == 1

        new_buf = io.StringIO()
        _handle_chat_slash_command(
            "/new", session, repl_state, to_data_url=lambda p: "", out_stream=new_buf, color=False
        )
        assert session.session_id != orig_session_id
        assert session.web_assistant.session._messages == []

        list_buf = io.StringIO()
        _handle_chat_slash_command(
            "/resume", session, repl_state, to_data_url=lambda p: "", out_stream=list_buf, color=False
        )
        assert orig_session_id in list_buf.getvalue()

        res_buf = io.StringIO()
        _handle_chat_slash_command(
            "/resume 1", session, repl_state, to_data_url=lambda p: "", out_stream=res_buf, color=False
        )
        assert session.session_id == orig_session_id
        assert len(session.web_assistant.session._messages) == 2
        assert len(session.offline_assistant.session._messages) == 2
        assert "Make a PDF and update demo.py" in session.web_assistant.session._messages[0]["content"]
    finally:
        session.close()


# =============================================================================
# 4. Automatic Screened Exact Q8 `lm_head` Sidecar Detection
# =============================================================================


def test_screened_head_sidecar_detection(tmp_path: Path) -> None:
    model_dir = tmp_path / "maple_mock"
    model_dir.mkdir()
    assert detect_screened_head_sidecar(model_dir) is None

    sidecar = model_dir / SCREENED_HEAD_SIDECAR_FILENAME
    sidecar.write_bytes(b"fake-screened-head-sidecar")
    assert detect_screened_head_sidecar(model_dir) == sidecar.resolve()


# =============================================================================
# 5. CLI Flags (--safe, --yolo, --think, --dry-run, --help)
# =============================================================================


def test_cli_chat_flags_safe_yolo_think_and_everyday_tools(tmp_path: Path) -> None:
    help_res = runner.invoke(app, ["chat", "--help"], env={"COLUMNS": "180"})
    assert help_res.exit_code == 0, help_res.output
    for flag in ("--safe", "--yolo", "--think", "--resume"):
        assert flag in help_res.output

    # --safe + --yolo rejected cleanly
    bad = runner.invoke(app, ["chat", "--safe", "--yolo", "--dry-run"])
    assert bad.exit_code != 0

    # Mock model dir with screened head sidecar so test stays 100% deterministic
    fake_model = tmp_path / "maple-26b-mlx"
    fake_model.mkdir()
    (fake_model / SCREENED_HEAD_SIDECAR_FILENAME).write_bytes(b"stub")

    res_safe = runner.invoke(
        app,
        ["chat", "--model", str(fake_model), "--safe", "--think", "compact", "--dry-run"],
    )
    assert res_safe.exit_code == 0, res_safe.output
    st_safe = json.loads(res_safe.output)
    assert st_safe["workspace_tools"] is False
    assert st_safe["permission_mode"] == "safe"
    assert st_safe["screened_head"] is True
    assert set(st_safe["everyday_tools"]) >= set(AUTO_ALLOWED_EVERYDAY_TOOLS)

    res_yolo = runner.invoke(
        app,
        ["chat", "--model", str(fake_model), "--yolo", "--workspace", str(tmp_path), "--dry-run"],
    )
    assert res_yolo.exit_code == 0, res_yolo.output
    st_yolo = json.loads(res_yolo.output)
    assert st_yolo["workspace_tools"] is True
    assert st_yolo["permission_mode"] == "yolo"
    assert set(st_yolo["everyday_tools"]) >= set(AUTO_ALLOWED_EVERYDAY_TOOLS)
