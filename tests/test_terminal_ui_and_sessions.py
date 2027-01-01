"""Comprehensive tests for Standard Gaussian Terminal UI streaming & SessionStore."""

from __future__ import annotations

import io
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest

import sg_infer.terminal_ui as terminal_ui
from sg_infer.harness.session_store import (
    EditSnapshot,
    SessionRecord,
    SessionStore,
    default_sessions_dir,
)
from sg_infer.terminal_ui import (
    BOLD,
    ITALIC,
    RESET,
    SG_BLUE,
    SG_CYAN,
    SG_GREEN,
    SG_MUTED,
    SG_PEACH,
    SG_PINK,
    TurnRenderer,
    fg_rgb,
    highlight_code_line,
    render_approval_preview,
    render_unified_diff,
)

_ANSI_RE = re.compile(r"\033\[[0-9;]*[A-Za-z]")


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _stream_in_chunks(renderer: TurnRenderer, payload: str, chunk_size: int) -> None:
    for idx in range(0, len(payload), chunk_size):
        renderer.on_text(payload[idx : idx + chunk_size])


class _FakeTTYStringIO(io.StringIO):
    """StringIO pretending to be an interactive TTY for color & live-loader tests."""

    def isatty(self) -> bool:
        return True


# =============================================================================
# 1. Syntax Highlighting (Pygments + Zero-Dependency Regex Fallback)
# =============================================================================


def test_highlight_code_line_pygments_and_regex_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    py_line = 'def compute(n: int) -> str: return "ok # literal"  # real comment'
    dec_line = "@dataclass"
    num_line = "total = len([1, 2, 3.14])"
    bash_line = 'echo "hello $USER" && ls -la # list files'

    # 1. Pygments path (installed in .venv)
    assert terminal_ui._PYGMENTS_AVAILABLE is True
    hl_py = highlight_code_line(py_line, "python", color=True)
    assert f"{SG_BLUE}def{RESET}" in hl_py
    assert f"{SG_BLUE}compute{RESET}" in hl_py
    assert f"{SG_CYAN}int{RESET}" in hl_py
    assert f"{SG_CYAN}str{RESET}" in hl_py
    assert f"{SG_BLUE}return{RESET}" in hl_py
    assert f'{SG_PEACH}"ok # literal"{RESET}' in hl_py
    assert f"{SG_MUTED}{ITALIC}# real comment{RESET}" in hl_py
    assert _strip_ansi(hl_py) == py_line

    hl_dec = highlight_code_line(dec_line, "python", color=True)
    assert f"{SG_PINK}@dataclass{RESET}" in hl_dec
    assert _strip_ansi(hl_dec) == dec_line

    hl_num = highlight_code_line(num_line, "python", color=True)
    assert f"{SG_CYAN}len{RESET}" in hl_num
    assert f"{SG_PINK}3.14{RESET}" in hl_num
    assert _strip_ansi(hl_num) == num_line

    hl_bash = highlight_code_line(bash_line, "bash", color=True)
    assert f"{SG_CYAN}echo{RESET}" in hl_bash
    assert SG_PEACH in hl_bash
    assert f"{SG_MUTED}{ITALIC}# list files{RESET}" in hl_bash
    assert _strip_ansi(hl_bash) == bash_line

    # Color disabled returns untouched line
    assert highlight_code_line(py_line, "python", color=False) == py_line
    assert highlight_code_line("", "python", color=True) == ""

    # 2. Zero-dependency regex fallback when Pygments is unavailable
    monkeypatch.setattr(terminal_ui, "_PYGMENTS_AVAILABLE", False)
    fb_py = highlight_code_line(py_line, "python", color=True)
    assert f"{SG_BLUE}def{RESET}" in fb_py
    assert f"{SG_CYAN}int{RESET}" in fb_py
    assert f'{SG_PEACH}"ok # literal"{RESET}' in fb_py
    assert f"{SG_MUTED}{ITALIC}# real comment{RESET}" in fb_py
    assert _strip_ansi(fb_py) == py_line

    fb_dec = highlight_code_line(dec_line, "python", color=True)
    assert f"{SG_PINK}@dataclass{RESET}" in fb_dec
    assert _strip_ansi(fb_dec) == dec_line

    fb_num = highlight_code_line(num_line, "python", color=True)
    assert f"{SG_PINK}3.14{RESET}" in fb_num
    assert _strip_ansi(fb_num) == num_line


# =============================================================================
# 2. Streaming Fenced Code Blocks (1-char, 2-char, 5-char chunks)
# =============================================================================


@pytest.mark.parametrize("chunk_size", [1, 2, 5])
def test_streaming_fenced_code_blocks_python_bash_and_untyped(chunk_size: int) -> None:
    payload = (
        "Intro with **bold** and `inline`.\n\n"
        "```python\n"
        "@staticmethod\n"
        "def add(a: int, b: int) -> int:\n"
        '    msg = "sum"  # compute sum\n'
        "    return a + b + 42\n"
        "```\n\n"
        "Next run this command:\n\n"
        "```bash\n"
        "# run unit tests\n"
        'echo "running" && pytest -q\n'
        "```\n\n"
        "And an untyped snippet:\n\n"
        "```\n"
        "return 123  # generic\n"
        "```\n\n"
        "- Prose **resumes** cleanly with `ok`!\n"
    )

    buf = io.StringIO()
    renderer = TurnRenderer(model_label="Maple", stream=buf, animate=False, force_color=True)
    _stream_in_chunks(renderer, payload, chunk_size)
    renderer.on_done({"tok_s": 81.5, "elapsed_s": 1.1})

    raw = buf.getvalue()
    plain = _strip_ansi(raw)

    # Zero raw fence backticks may leak
    assert "```" not in plain

    # Calm rounded rails for python, bash, and untyped ("code") blocks
    assert "  ╭─ python\n" in plain
    assert "  ╭─ bash\n" in plain
    assert "  ╭─ code\n" in plain
    assert plain.count("  ╰─\n") == 3
    assert "  │ @staticmethod\n" in plain
    assert "  │ def add(a: int, b: int) -> int:\n" in plain
    assert '  │ echo "running" && pytest -q\n' in plain
    assert "  │ return 123  # generic\n" in plain

    # ANSI 24-bit Standard Gaussian syntax highlighting applied inside fences
    assert f"{SG_PINK}@staticmethod{RESET}" in raw
    assert f"{SG_BLUE}def{RESET}" in raw
    assert f"{SG_PEACH}\"sum\"{RESET}" in raw
    assert f"{SG_PINK}42{RESET}" in raw
    assert f"{SG_MUTED}{ITALIC}# compute sum{RESET}" in raw
    assert f"{SG_MUTED}{ITALIC}# run unit tests{RESET}" in raw

    # Clean prose resumption before and after fences
    assert "Intro with bold and inline." in plain
    assert "Next run this command:" in plain
    assert "And an untyped snippet:" in plain
    assert "  • Prose resumes cleanly with ok!" in plain
    assert "81.5 tok/s · 1.1s" in plain


@pytest.mark.parametrize("chunk_size", [1, 2, 3])
def test_streaming_fence_at_very_start_of_answer_and_line_by_line_live_output(
    chunk_size: int,
) -> None:
    # Answer beginning immediately with a fenced code block (split across 1/2/3-char chunks)
    buf = io.StringIO()
    r = TurnRenderer(model_label="Maple", stream=buf, animate=False, force_color=False)
    part1 = "```python\nx = 1\n"
    _stream_in_chunks(r, part1, chunk_size)

    # Line 1 MUST already be emitted live before line 2 or closing fence arrives!
    so_far = buf.getvalue()
    assert "  ╭─ python\n" in so_far
    assert "  │ x = 1\n" in so_far
    assert "╰─" not in so_far
    assert "```" not in so_far

    # Stream second line + closing fence + trailing prose
    part2 = "y = 2\n```\nDone."
    _stream_in_chunks(r, part2, chunk_size)
    r.on_done({})

    final = buf.getvalue()
    assert "```" not in final
    assert "  │ y = 2\n" in final
    assert "  ╰─\n" in final
    assert "Done." in final


def test_inline_code_at_start_of_answer_and_unclosed_fence_flush() -> None:
    # Single-backtick inline code right at answer start must NOT become a code fence
    buf1 = io.StringIO()
    r1 = TurnRenderer(model_label="Maple", stream=buf1, animate=False, force_color=True)
    _stream_in_chunks(r1, "`foo` is inline.\n`bar` starts line 2.", 1)
    r1.on_done({})
    plain1 = _strip_ansi(buf1.getvalue())
    assert "╭─" not in plain1
    assert "maple › foo is inline." in plain1
    assert "\nbar starts line 2." in plain1

    # Unclosed code fence flushes last line and emits closing rail cleanly on_done
    buf2 = io.StringIO()
    r2 = TurnRenderer(model_label="Maple", stream=buf2, animate=False, force_color=False)
    _stream_in_chunks(r2, "Code:\n```python\nprint('hi')", 2)
    r2.on_done({})
    out2 = buf2.getvalue()
    assert "  ╭─ python\n" in out2
    assert "  │ print('hi')\n" in out2
    assert "  ╰─\n" in out2
    assert "```" not in out2


# =============================================================================
# 3. Collapsible / Toggleable Thinking Modes (compact / full / off)
# =============================================================================


def test_think_mode_compact_collapses_and_captures_full_thought() -> None:
    buf = io.StringIO()
    r = TurnRenderer(model_label="Maple", stream=buf, animate=False, think_mode="compact")
    r.on_thinking("Step 1: inspect traceback.\n")
    r.on_thinking("Step 2: locate off-by-one bug.")
    r.on_text("Fixed the index bug.")
    r.on_done({"tok_s": 70.0, "elapsed_s": 0.6})

    out = buf.getvalue()
    assert re.search(r"  · thought for \d+\.\ds\n", out) is not None
    assert "Step 1: inspect traceback." not in out
    assert "Step 2: locate off-by-one bug." not in out
    assert "│" not in out
    assert "| " not in out
    assert r.captured_thinking == "Step 1: inspect traceback.\nStep 2: locate off-by-one bug."
    assert "maple > Fixed the index bug." in out


def test_think_mode_compact_tty_live_indicator_and_multi_round() -> None:
    tty = _FakeTTYStringIO()
    r = TurnRenderer(model_label="Maple", stream=tty, animate=True, think_mode="compact")
    r.on_thinking("Analyzing repository layout carefully...")
    time.sleep(0.08)
    r.on_tool("read_file", {"path": "app.py"})
    r.on_tool_done(ok=True)
    r.on_thinking("Verifying patch.")
    r.on_error("simulated abort")

    raw = tty.getvalue()
    plain = _strip_ansi(raw)
    assert "thinking (" in plain  # live TTY indicator rendered elapsed seconds
    assert len(re.findall(r"· thought for \d+\.\ds", plain)) == 2
    assert "Analyzing repository layout" not in plain
    assert "Verifying patch." not in plain
    assert r.captured_thinking == "Analyzing repository layout carefully...Verifying patch."
    assert "simulated abort" in plain


def test_think_mode_full_and_off() -> None:
    # Full mode preserves muted vertical rail and captures thinking
    buf_full = io.StringIO()
    rf = TurnRenderer(
        model_label="Maple",
        stream=buf_full,
        animate=False,
        think_mode="full",
        force_color=True,
    )
    rf.on_thinking("Line A\nLine B")
    rf.on_text("Result.")
    rf.on_done({})
    plain_full = _strip_ansi(buf_full.getvalue())
    assert "  thinking\n" in plain_full
    assert "  │ Line A\n" in plain_full
    assert "  │ Line B\n" in plain_full
    assert rf.captured_thinking == "Line A\nLine B"
    assert "maple › Result." in plain_full

    # Off mode silently ignores all thinking deltas
    buf_off = io.StringIO()
    ro = TurnRenderer(model_label="Maple", stream=buf_off, animate=False, think_mode="off")
    ro.on_thinking("Secret internal chain of thought")
    ro.on_text("Direct answer.")
    ro.on_done({})
    out_off = buf_off.getvalue()
    assert "Secret internal" not in out_off
    assert "thinking" not in out_off
    assert "thought for" not in out_off
    assert ro.captured_thinking == ""
    assert "maple > Direct answer." in out_off


# =============================================================================
# 4. Unified Diff & Approval Preview Helpers
# =============================================================================


def test_render_unified_diff_colors_and_truncation() -> None:
    sample_diff = (
        "--- a/app.py\n"
        "+++ b/app.py\n"
        "@@ -1,3 +1,3 @@\n"
        " def greet():\n"
        "-    return 'old'\n"
        "+    return 'new'\n"
    )
    colored = render_unified_diff(sample_diff, color=True, max_lines=40)
    assert f"{BOLD}{SG_MUTED}--- a/app.py{RESET}" in colored
    assert f"{BOLD}{SG_MUTED}+++ b/app.py{RESET}" in colored
    assert f"{SG_BLUE}@@ -1,3 +1,3 @@{RESET}" in colored
    assert f"{SG_MUTED} def greet():{RESET}" in colored
    assert f"{SG_PINK}-    return 'old'{RESET}" in colored
    assert f"{fg_rgb(106, 212, 134)}+    return 'new'{RESET}" in colored
    assert SG_GREEN == fg_rgb(106, 212, 134)

    # Truncation beyond max_lines
    long_diff = "\n".join(f"+line {i}" for i in range(50))
    truncated = render_unified_diff(long_diff, color=False, max_lines=10)
    lines = truncated.splitlines()
    assert len(lines) == 11
    assert lines[0] == "  +line 0"
    assert lines[9] == "  +line 9"
    assert lines[10] == "  … (+40 more lines)"

    assert render_unified_diff("", color=True) == ""


def test_render_approval_preview_minimal_left_rail() -> None:
    diff_body = render_unified_diff(
        "--- a/x.py\n+++ b/x.py\n-a = 1\n+a = 2\n",
        color=True,
    )
    preview = render_approval_preview("edit_hunk  x.py", diff_body, color=True)
    plain = _strip_ansi(preview)
    assert "  ▸ edit_hunk  x.py" in plain
    assert "  │" in plain
    assert "-a = 1" in plain
    assert "+a = 2" in plain
    # Pre-colored diff ANSI codes preserved inside rail
    assert SG_GREEN in preview and SG_PINK in preview
    # Minimalist: no heavy ASCII boxes
    for box_tok in ("+---", "╔", "╗", "╚", "╝", "===="):
        assert box_tok not in plain

    plain_nocolor = render_approval_preview("run_command", "pytest -q\necho done", color=False)
    assert plain_nocolor == "  ▸ run_command\n  │ pytest -q\n  │ echo done"


# =============================================================================
# 5. SessionStore: Persistence, Listing, Prefix/Last Load, Diff & Undo
# =============================================================================


def test_session_store_default_dir_uses_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake_home = tmp_path / "home_dir"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    assert default_sessions_dir() == fake_home / ".cache" / "spruce" / "sessions"
    store = SessionStore()
    assert store.sessions_dir == fake_home / ".cache" / "spruce" / "sessions"


def test_session_store_create_save_load_last_prefix_and_list(tmp_path: Path) -> None:
    sessions_dir = tmp_path / "sessions"
    ws = tmp_path / "workspace"
    ws.mkdir()
    store = SessionStore(sessions_dir=sessions_dir)

    assert store.list_sessions() == []
    with pytest.raises(FileNotFoundError):
        store.load("last")

    # Session 1
    s1 = store.new_session(ws, model_name="Maple", think_mode="compact")
    s1.messages.extend(
        [
            {"role": "user", "content": "Refactor the router parser\nwith clean tests"},
            {"role": "assistant", "content": "Sure, inspecting router.py."},
            {"role": "user", "content": "Also add type annotations."},
        ]
    )
    p1 = store.save(s1)
    assert p1.is_file()
    # Atomic write leaves no leftover .tmp files
    assert not list(sessions_dir.glob("*.tmp"))

    time.sleep(0.01)

    # Session 2 (multimodal list content for first user message)
    s2 = store.new_session(ws, model_name="Maple", think_mode="full")
    s2.messages.append(
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Explain this architecture screenshot in detail"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
            ],
        }
    )
    store.save(s2)

    # Load exact, prefix, and "last"
    loaded_exact = store.load(s1.session_id)
    assert isinstance(loaded_exact, SessionRecord)
    assert loaded_exact.session_id == s1.session_id
    assert loaded_exact.think_mode == "compact"
    assert len(loaded_exact.messages) == 3

    loaded_prefix = store.load(s1.session_id[:6])
    assert loaded_prefix.session_id == s1.session_id

    loaded_last = store.load("last")
    assert loaded_last.session_id == s2.session_id

    # Re-saving s1 makes s1 the most-recently-updated ("last")
    time.sleep(0.01)
    s1.messages.append({"role": "assistant", "content": "Annotations added."})
    store.save(s1)
    assert store.load("last").session_id == s1.session_id

    # list_sessions returns newest-first summaries with expected keys
    listed = store.list_sessions(limit=10)
    assert len(listed) == 2
    assert listed[0]["id"] == s1.session_id
    assert listed[0]["turn_count"] == 2
    assert listed[0]["workspace"] == str(ws.resolve())
    assert listed[0]["preview"] == "Refactor the router parser with clean tests"
    assert listed[1]["id"] == s2.session_id
    assert listed[1]["turn_count"] == 1
    assert listed[1]["preview"] == "Explain this architecture screenshot in detail"

    assert len(store.list_sessions(limit=1)) == 1

    # Missing & traversal lookups rejected cleanly
    with pytest.raises(FileNotFoundError):
        store.load("nonexistent-id")
    with pytest.raises(ValueError):
        store.load("../escape")


def _init_temp_git_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Test User",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test User",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }

    def _git(*args: str) -> None:
        subprocess.run(
            ["git", *args],
            cwd=str(repo_dir),
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )

    _git("init")
    (repo_dir / "app.py").write_text("def greet():\n    return 'v0'\n", encoding="utf-8")
    _git("add", "app.py")
    _git("commit", "-m", "initial commit")


def test_session_store_git_repo_diff_and_multistep_undo(tmp_path: Path) -> None:
    repo = tmp_path / "git_proj"
    _init_temp_git_repo(repo)
    store = SessionStore(sessions_dir=tmp_path / "sessions")
    rec = store.new_session(repo)

    # Edit 1: modify tracked file app.py (v0 -> v1)
    app_file = repo / "app.py"
    snap1 = store.record_pre_edit(rec, repo, "app.py", tool_name="edit_hunk")
    assert isinstance(snap1, EditSnapshot)
    assert snap1.existed_before is True
    assert snap1.content_before == "def greet():\n    return 'v0'\n"
    assert snap1.sha256_before != ""
    app_file.write_text("def greet():\n    return 'v1'\n", encoding="utf-8")
    store.finalize_edit(rec, snap1, app_file)
    assert snap1.sha256_after != "" and snap1.sha256_after != snap1.sha256_before

    # Edit 2: modify tracked file app.py again (v1 -> v2)
    snap2 = store.record_pre_edit(rec, repo, app_file, tool_name="edit_hunk")
    app_file.write_text("def greet():\n    return 'v2'\n", encoding="utf-8")
    store.finalize_edit(rec, snap2, "app.py")

    # Edit 3: create brand-new untracked file helper.py
    helper_file = repo / "sub" / "helper.py"
    snap3 = store.record_pre_edit(rec, repo, "sub/helper.py", tool_name="write_file")
    assert snap3.existed_before is False
    assert snap3.content_before is None
    helper_file.parent.mkdir(parents=True, exist_ok=True)
    helper_file.write_text("VALUE = 99\n", encoding="utf-8")
    store.finalize_edit(rec, snap3, helper_file)

    # git diff HEAD picks up tracked app.py diff AND synthesized diff covers untracked helper.py
    diff_txt = store.get_workspace_diff(rec, repo)
    assert "diff --git a/app.py b/app.py" in diff_txt
    assert "-    return 'v0'" in diff_txt
    assert "+    return 'v2'" in diff_txt
    assert "+++ b/sub/helper.py" in diff_txt
    assert "+VALUE = 99" in diff_txt

    # Save & reload session — edit_stack must round-trip cleanly!
    store.save(rec)
    reloaded = store.load(rec.session_id)
    assert len(reloaded.edit_stack) == 3

    # Multi-step undo #1: unlinks newly-created sub/helper.py
    u1: dict[str, Any] = store.undo_last_edit(reloaded, repo)
    assert u1["ok"] is True and u1["action"] == "deleted" and u1["path"] == "sub/helper.py"
    assert not helper_file.exists()
    assert app_file.read_text(encoding="utf-8") == "def greet():\n    return 'v2'\n"

    # Multi-step undo #2: restores app.py from v2 -> v1
    u2 = store.undo_last_edit(reloaded, repo)
    assert u2["ok"] is True and u2["action"] == "restored" and u2["path"] == "app.py"
    assert app_file.read_text(encoding="utf-8") == "def greet():\n    return 'v1'\n"

    # Multi-step undo #3: restores app.py from v1 -> v0
    u3 = store.undo_last_edit(reloaded, repo)
    assert u3["ok"] is True and u3["action"] == "restored"
    assert app_file.read_text(encoding="utf-8") == "def greet():\n    return 'v0'\n"
    assert store.get_workspace_diff(reloaded, repo).strip() == ""

    # Empty stack: safe predictable noop by default
    u4 = store.undo_last_edit(reloaded, repo)
    assert u4["ok"] is False
    assert "Nothing to undo in this session" in u4["message"]

    # Explicit git_checkout_fallback=True rolls back dirty tracked edits when requested
    app_file.write_text("dirty edit\n", encoding="utf-8")
    u5 = store.undo_last_edit(reloaded, repo, git_checkout_fallback=True)
    assert u5["ok"] is True and u5["action"] == "git_checkout"
    assert app_file.read_text(encoding="utf-8") == "def greet():\n    return 'v0'\n"


def test_session_store_non_git_folder_diff_undo_and_path_guard(tmp_path: Path) -> None:
    ws = tmp_path / "plain_dir"
    ws.mkdir()
    notes = ws / "notes.txt"
    notes.write_text("alpha\nbeta\n", encoding="utf-8")

    store = SessionStore(sessions_dir=tmp_path / "sessions")
    rec = store.new_session(ws)

    # Path traversal outside workspace strictly rejected
    with pytest.raises(ValueError, match="escapes workspace"):
        store.record_pre_edit(rec, ws, "../outside.txt")

    # Edit 1: modify notes.txt
    s1 = store.record_pre_edit(rec, ws, "notes.txt", tool_name="edit_hunk")
    notes.write_text("alpha\ngamma\n", encoding="utf-8")
    store.finalize_edit(rec, s1, notes)

    # Edit 2: modify notes.txt again
    s2 = store.record_pre_edit(rec, ws, "notes.txt", tool_name="edit_hunk")
    notes.write_text("alpha\ndelta\n", encoding="utf-8")
    store.finalize_edit(rec, s2, notes)

    # Edit 3: create brand-new file created.md
    created = ws / "created.md"
    s3 = store.record_pre_edit(rec, ws, "created.md", tool_name="write_file")
    created.write_text("# New Doc\nHello\n", encoding="utf-8")
    store.finalize_edit(rec, s3, created)

    # Synthesized unified diff compares earliest baseline ("beta") vs current ("delta") + new file
    diff = store.get_workspace_diff(rec, ws)
    assert "--- a/notes.txt" in diff
    assert "+++ b/notes.txt" in diff
    assert "-beta" in diff
    assert "+delta" in diff
    assert "--- /dev/null" in diff
    assert "+++ b/created.md" in diff
    assert "+# New Doc" in diff

    # Undo #1 removes created.md
    r1 = store.undo_last_edit(rec, ws)
    assert r1["ok"] is True and r1["action"] == "deleted"
    assert not created.exists()

    # Undo #2 restores intermediate state ("gamma")
    r2 = store.undo_last_edit(rec, ws)
    assert r2["ok"] is True and r2["action"] == "restored"
    assert notes.read_text(encoding="utf-8") == "alpha\ngamma\n"

    # Undo #3 restores original state ("beta")
    r3 = store.undo_last_edit(rec, ws)
    assert r3["ok"] is True and r3["action"] == "restored"
    assert notes.read_text(encoding="utf-8") == "alpha\nbeta\n"
    assert store.get_workspace_diff(rec, ws) == ""

    # Undo #4 safely reports nothing to undo
    r4 = store.undo_last_edit(rec, ws)
    assert r4["ok"] is False
    assert "Nothing to undo in this session" in r4["message"]
