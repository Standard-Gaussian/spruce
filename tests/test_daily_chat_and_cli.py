"""End-to-end tests for terminal-only `runtime/daily_chat.py`, bare `maple`/`spruce` CLI, `/paste`, `/search`, `/sessions`."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from typer.testing import CliRunner

from sg_infer.cli import _handle_chat_slash_command, app
from sg_infer.harness.clipboard import ClipboardImageResult
from sg_infer.harness.swe_search import BranchOutcome, SWESearchResult
from sg_infer.runtime.daily_chat import (
    TerminalDailySession,
    build_tiered_tool_registry,
)
from sg_infer.types import ToolCallResult

runner = CliRunner()


def test_daily_chat_module_is_strictly_terminal_only_no_browser_or_html() -> None:
    import ast

    sg_root = Path(__file__).resolve().parents[1] / "sg_infer"
    dc_path = sg_root / "runtime" / "daily_chat.py"
    src = dc_path.read_text(encoding="utf-8")
    assert list(sg_root.rglob("*.html")) == []
    assert "HTMLResponse" not in src
    assert "webbrowser" not in src

    tree = ast.parse(src)
    imported_modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_modules.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.add(node.module)
    assert "fastapi" not in imported_modules
    assert "webbrowser" not in imported_modules

    # Clean isolated subprocess confirms browser/HTML UI modules are never imported
    code = (
        "import sys; import sg_infer.runtime.daily_chat; "
        "assert 'webbrowser' not in sys.modules; "
        "assert 'starlette.templating' not in sys.modules; "
        "print('OK')"
    )
    out = subprocess.check_output([sys.executable, "-c", code], text=True, timeout=15)
    assert out.strip() == "OK"


def test_bare_spruce_and_maple_dry_run_callback_and_tiered_registry(tmp_path: Path) -> None:
    fake_model = tmp_path / "maple-26b-mlx"
    fake_model.mkdir()
    (fake_model / "screened_lm_head.safetensors").write_bytes(b"stub")

    # Bare invocation (`spruce --safe --dry-run` without `chat` subcommand)
    res = runner.invoke(app, ["--model", str(fake_model), "--safe", "--dry-run"])
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert payload["ready"] is True
    assert payload["workspace_tools"] is False
    assert payload["permission_mode"] == "safe"
    assert payload["screened_head"] is True

    # Tiered registry exposes both Tier-0 everyday tools and Tier-1 code_tools
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    reg = build_tiered_tool_registry(tmp_path, output_root=tmp_path / "downloads")
    names = set(reg.tool_names())
    for expected in (
        "create_pdf",
        "save_file",
        "search_devdocs",
        "build_repo_map",
        "find_symbol",
        "read_symbol",
        "edit_hunk",
        "run_scoped_tests",
        "run_command",
    ):
        assert expected in names, f"Missing tool {expected!r}"

    # Tier-0 PDF export writes strictly into configured output_root without prompting
    pdf_res = reg.execute(
        ToolCallResult(
            id="pdf1",
            name="create_pdf",
            arguments={
                "filename": "router-guide.pdf",
                "title": "TP-Link Router Setup",
                "markdown_content": "## Step 1\nConnect WAN cable.",
            },
        )
    )
    assert pdf_res.ok is True
    assert (tmp_path / "downloads" / "router-guide.pdf").is_file()


def test_slash_paste_sessions_and_search_with_patch_apply(tmp_path: Path) -> None:
    out_buf = io.StringIO()
    state: dict[str, object] = {"web_on": True, "think_mode": "compact", "pending_urls": []}

    fake_clip = ClipboardImageResult(
        data_url="data:image/png;base64,iVBORw0KGgo=",
        width=640,
        height=480,
        mime="image/png",
        byte_size=4096,
    )
    applied_diffs: list[str] = []

    class _FakeSession:
        def list_saved_sessions(self, *, limit: int = 12) -> list[dict[str, object]]:
            return [
                {
                    "index": 1,
                    "session_id": "abc12345",
                    "title": "Fix parser bug",
                    "turns": 3,
                    "updated_at": "2026-12-31T16:00:00",
                }
            ]

        def run_swe_search(self, issue: str) -> SWESearchResult:
            branch = BranchOutcome(
                branch_id="b1_t00",
                temperature=0.0,
                turns_used=3,
                format_nudges=0,
                auto_captured=False,
                submitted=True,
                repro_passed=True,
                regression_passed=True,
                git_diff_clean=True,
                diff_lines=2,
                diff="--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n",
                changed_files=("app.py",),
                diff_sha256="deadbeef",
                consensus_votes=4,
            )
            return SWESearchResult(
                solved=True,
                winning_diff=branch.diff,
                winning_branch=branch,
                branches=[branch],
                baseline_repro=SimpleNamespace(passed=False),  # type: ignore[arg-type]
                elapsed_s=1.4,
                total_format_nudges=0,
                worktrees_leaked=0,
            )

        def apply_patch_diff(self, diff_text: str) -> dict[str, object]:
            applied_diffs.append(diff_text)
            return {"ok": True, "message": "Applied winning patch cleanly."}

    sess = _FakeSession()

    # /paste attaches clipboard image
    with patch("sg_infer.harness.clipboard.grab_clipboard_image", return_value=fake_clip):
        act = _handle_chat_slash_command(
            "/paste", sess, state, to_data_url=lambda p: "", out_stream=out_buf, color=False
        )
    assert act == "continue"
    assert state["pending_urls"] == [fake_clip.data_url]
    assert "640x480" in out_buf.getvalue()

    # /sessions lists saved sessions
    sess_buf = io.StringIO()
    act_s = _handle_chat_slash_command(
        "/sessions", sess, state, to_data_url=lambda p: "", out_stream=sess_buf, color=False
    )
    assert act_s == "continue"
    assert "abc12345" in sess_buf.getvalue()
    assert "Fix parser bug" in sess_buf.getvalue()

    # /search runs TreeSearchSWEAgent and applies patch on 'y'
    search_buf = io.StringIO()
    state["input_fn"] = lambda _prompt: "y"
    act_q = _handle_chat_slash_command(
        "/search Fix off-by-one in app.py",
        sess,
        state,
        to_data_url=lambda p: "",
        out_stream=search_buf,
        color=False,
    )
    assert act_q == "continue"
    assert "SOLVED" in search_buf.getvalue()
    assert "+x = 2" in search_buf.getvalue()
    assert len(applied_diffs) == 1


def test_terminal_daily_session_status_and_edit_hunk_undo(tmp_path: Path) -> None:
    fake_model = tmp_path / "maple-26b-mlx"
    fake_model.mkdir()
    (fake_model / "config.json").write_text(
        json.dumps(
            {
                "model_type": "gemma4",
                "quantization": {"group_size": 64, "bits": 4},
                "text_config": {
                    "model_type": "gemma4_text",
                    "tie_word_embeddings": True,
                    "quantization": {"group_size": 64, "bits": 4},
                },
            }
        ),
        encoding="utf-8",
    )
    (fake_model / "screened_lm_head.safetensors").write_bytes(b"stub")

    ws = tmp_path / "repo"
    ws.mkdir()
    target = ws / "mod.py"
    target.write_text("def val():\n    return 1\n", encoding="utf-8")

    sess = TerminalDailySession.from_defaults(
        model=str(fake_model),
        workspace=ws,
        permission_mode="yolo",
        output_root=tmp_path / "downloads",
        sessions_dir=tmp_path / "sessions",
        auto_download=False,
    )
    try:
        st = sess.status()
        assert st["screened_head"] is True
        assert st["workspace_tools"] is True
        assert st["permission_mode"] == "yolo"
        assert "create_pdf" in st["everyday_tools"]
        assert "search_devdocs" in st["everyday_tools"]

        # Record + apply edit_hunk and verify /diff and /undo work cleanly
        snap = sess.session_store.record_pre_edit(sess.session_record, ws, "mod.py", tool_name="edit_hunk")
        res = sess.web_assistant.tool_registry.execute(
            ToolCallResult(
                id="e1",
                name="edit_hunk",
                arguments={"path": "mod.py", "old_str": "return 1", "new_str": "return 42"},
            )
        )
        assert res.ok is True
        sess.session_store.finalize_edit(sess.session_record, snap, "mod.py")
        assert "return 42" in target.read_text(encoding="utf-8")

        diff_txt = sess.get_workspace_diff()
        assert "-    return 1" in diff_txt
        assert "+    return 42" in diff_txt

        undo_res = sess.undo_last_edit()
        assert undo_res["ok"] is True
        assert "return 1" in target.read_text(encoding="utf-8")
    finally:
        sess.close()
