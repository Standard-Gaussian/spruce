"""Comprehensive tests for Tier-0 exports, offline DevDocs sidecar, clipboard, permissions, and code tools."""

from __future__ import annotations

import ast
import base64
import io
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from PIL import Image

from sg_infer.harness import clipboard as clipboard_mod
from sg_infer.harness.code_tools import TraceLogStore
from sg_infer.harness.devdocs_tool import (
    DevDocsSidecar,
    build_devdocs_tool_spec,
)
from sg_infer.harness.export_tools import (
    DEFAULT_MAPLE_DOWNLOADS_DIR,
    _resolve_confined_output,
    build_export_tool_specs,
    create_pdf,
    save_file,
)
from sg_infer.harness.permissions import (
    EDIT_TOOLS,
    READ_TOOLS,
    SHELL_TOOLS,
    TIER0_SAFE_TOOLS,
    ActionPreview,
    PermissionManager,
    build_action_preview,
    classify_tool,
    prompt_inline_approval,
)
from sg_infer.harness.tools import (
    ToolPolicy,
    ToolRegistry,
    register_code_tools,
)
from sg_infer.server.spec_tool_prefetch import SpeculativeToolPrefetcher
from sg_infer.types import ToolCallResult

# Default Spruce cache DevDocs artifact path
_REPO_DEVDOCS_DIR: Path = Path.home() / ".cache" / "spruce" / "devdocs_index"


def _make_call(name: str, arguments: dict[str, Any], call_id: str = "c1") -> ToolCallResult:
    return ToolCallResult(id=call_id, name=name, arguments=arguments, dialect="json")


def _verify_pdf_xref(pdf_bytes: bytes) -> int:
    """Parse PDF 1.4 xref table and verify every active object offset matches ``<id> 0 obj``."""
    assert pdf_bytes.startswith(b"%PDF-1.4\n")
    assert pdf_bytes.rstrip().endswith(b"%%EOF")

    m_start = re.search(rb"startxref\n(\d+)\n%%EOF", pdf_bytes)
    assert m_start is not None, "Missing startxref pointer before %%EOF"
    xref_off = int(m_start.group(1))
    assert pdf_bytes[xref_off : xref_off + 5] == b"xref\n"

    xref_block = pdf_bytes[xref_off : m_start.start()].decode("ascii")
    lines = xref_block.splitlines()
    assert lines[0] == "xref"
    first_id, count = (int(x) for x in lines[1].split())
    assert first_id == 0
    assert count >= 6
    assert lines[2] == "0000000000 65535 f "

    for obj_id in range(1, count):
        entry = lines[2 + obj_id]
        off_str, gen_str, flag = entry.split()
        assert gen_str == "00000" and flag == "n"
        offset = int(off_str)
        expected_hdr = f"{obj_id} 0 obj\n".encode("ascii")
        assert pdf_bytes[offset : offset + len(expected_hdr)] == expected_hdr
    return count - 1


# ---------------------------------------------------------------------------
# 1. Tier-0 Export Tools: create_pdf & save_file
# ---------------------------------------------------------------------------


def test_create_pdf_valid_multipage_markdown_and_styling(tmp_path: Path) -> None:
    out_dir = tmp_path / "maple_exports"
    long_markdown = "\n\n".join(
        [
            "# Executive Summary",
            "Maple exports **clean, publication-grade** PDFs with `inline_code`, "
            "smart quotes \u201cHello\u201d, em-dashes\u2014like this\u2014arrows \u2192, "
            "and temperature 22\u00b0C.",
            "## Key Highlights",
            "- First bullet point with **bold lead** and wrapped description text.\n"
            "- Second bullet point referencing `functools.lru_cache`.\n"
            "  - Nested detail item under second bullet.",
            "### Steps to Reproduce",
            "1. Run local inference on Apple Silicon.\n"
            "2. Export the report with `create_pdf`.\n"
            "3. Inspect the generated multi-page layout.",
            "> Standard Gaussian local-first note: zero external PDF binaries required.",
            "---",
            "```python\ndef compute_norm(xs: list[float]) -> float:\n"
            "    return sum(x * x for x in xs) ** 0.5\n```",
            "| Metric | Value |\n| --- | --- |\n| Latency | 12.4 ms |\n| RSS | 84 MB |",
        ]
        + [
            f"## Section {idx}\n"
            + (
                f"Paragraph {idx}: This repeated analytical prose validates automatic word "
                f"wrapping and clean multi-page pagination across US Letter boundaries. "
                * 8
            )
            for idx in range(1, 14)
        ]
    )

    res = create_pdf(
        filename="quarterly_report",
        title="Standard Gaussian \u2014 Q4 Report",
        subtitle="Generated locally by Maple on Apple Silicon",
        markdown_content=long_markdown,
        output_root=out_dir,
    )

    # Exact return schema
    assert set(res.keys()) == {"ok", "path", "display_path", "file_url", "pages", "bytes"}
    assert res["ok"] is True
    target = Path(res["path"])
    assert target.parent == out_dir.resolve()
    assert target.name == "quarterly_report.pdf"
    assert res["file_url"] == target.as_uri()
    assert res["file_url"].startswith("file:///")
    assert res["pages"] >= 2
    assert res["bytes"] == target.stat().st_size
    assert res["bytes"] > 2000

    pdf_bytes = target.read_bytes()
    _verify_pdf_xref(pdf_bytes)

    # Verify Type1 fonts, US Letter MediaBox, SG accent colors, and page footers
    assert b"/BaseFont /Helvetica" in pdf_bytes
    assert b"/BaseFont /Helvetica-Bold" in pdf_bytes
    assert b"/BaseFont /Courier" in pdf_bytes
    assert b"/MediaBox [0 0 612 792]" in pdf_bytes
    assert b"0.000 0.643 1.000 rg" in pdf_bytes  # #00A4FF
    assert b"1.000 0.710 0.502 rg" in pdf_bytes  # #FFB580
    assert b"1.000 0.624 0.804 rg" in pdf_bytes  # #FF9FCD
    assert f"(Page 1 of {res['pages']})".encode("ascii") in pdf_bytes
    assert f"(Page {res['pages']} of {res['pages']})".encode("ascii") in pdf_bytes
    assert b"Standard Gaussian" in pdf_bytes
    assert b"compute_norm" in pdf_bytes


def test_create_pdf_display_path_uses_tilde_under_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_home = tmp_path / "home"
    out_dir = fake_home / "Downloads" / "Maple"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    res = create_pdf(
        filename="brief.pdf",
        title="Brief",
        markdown_content="Hello world.",
        output_root=out_dir,
    )
    assert res["ok"] is True
    assert res["display_path"] == "~/Downloads/Maple/brief.pdf"
    assert DEFAULT_MAPLE_DOWNLOADS_DIR.parts[-2:] == ("Downloads", "Maple")


def test_export_confinement_rejects_traversal_and_symlink_escapes(tmp_path: Path) -> None:
    out_dir = tmp_path / "confined"
    out_dir.mkdir()
    outside = tmp_path / "outside_secret.pdf"
    outside.write_text("UNTOUCHED_SECRET", encoding="utf-8")

    # Symlink inside output_root pointing outside
    evil_pdf_link = out_dir / "evil_link.pdf"
    os.symlink(outside, evil_pdf_link)
    evil_txt_link = out_dir / "evil_link.txt"
    os.symlink(tmp_path / "outside_new.txt", evil_txt_link)

    for bad_name in (
        "../evil.pdf",
        "../../etc/passwd.pdf",
        str(tmp_path / "abs.pdf"),
        "~/escape.pdf",
        "sub/nested.pdf",
        "evil_link.pdf",
    ):
        with pytest.raises((PermissionError, ValueError)):
            create_pdf(bad_name, "Title", "Body", output_root=out_dir)

    for bad_name in (
        "../evil.txt",
        str(tmp_path / "abs.txt"),
        "~/escape.md",
        "sub/nested.md",
        "evil_link.txt",
        "malicious.sh",
        "launcher.command",
    ):
        with pytest.raises((PermissionError, ValueError)):
            save_file(bad_name, "payload", output_root=out_dir)

    assert outside.read_text(encoding="utf-8") == "UNTOUCHED_SECRET"
    assert not (tmp_path / "evil.pdf").exists()
    assert not (tmp_path / "evil.txt").exists()
    assert not (tmp_path / "outside_new.txt").exists()

    # Valid save_file writes atomically and returns exact fields
    saved = save_file("notes 2026?.md", "# Notes\nLine 1\n", output_root=out_dir)
    assert set(saved.keys()) == {"ok", "path", "display_path", "file_url", "bytes"}
    assert saved["ok"] is True
    saved_path = Path(saved["path"])
    assert saved_path.parent == out_dir.resolve()
    assert saved_path.read_text(encoding="utf-8") == "# Notes\nLine 1\n"
    assert saved["bytes"] == len("# Notes\nLine 1\n".encode("utf-8"))

    # Confined helper rejects empty filenames cleanly
    with pytest.raises(ValueError):
        _resolve_confined_output(out_dir, "   ", default_ext=".txt")


def test_build_export_tool_specs_registered_as_tier0(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    out_dir = tmp_path / "exports"
    specs = build_export_tool_specs(output_root=out_dir)
    assert [s.name for s in specs] == ["create_pdf", "save_file"]
    for s in specs:
        assert s.read_only is True
        assert s.source == "tier0_export"

    reg = ToolRegistry(ToolPolicy(workspace_root=ws, allow_mutations=False))
    for s in specs:
        reg.register(s, overwrite=True)

    r_pdf = reg.execute(
        _make_call(
            "create_pdf",
            {
                "filename": "deck.pdf",
                "title": "Deck",
                "markdown_content": "## Intro\n- Item A",
                "subtitle": "Sub",
            },
        )
    )
    assert r_pdf.ok
    pdf_info = json.loads(r_pdf.output)
    assert pdf_info["ok"] is True
    assert Path(pdf_info["path"]).is_file()

    r_save = reg.execute(_make_call("save_file", {"filename": "data.json", "content": '{"k": 1}\n'}))
    assert r_save.ok
    save_info = json.loads(r_save.output)
    assert Path(save_info["path"]).read_text(encoding="utf-8") == '{"k": 1}\n'


# ---------------------------------------------------------------------------
# 2. Offline CPU-Only DevDocs Sidecar (`devdocs_tool.py`)
# ---------------------------------------------------------------------------


def test_devdocs_tool_has_zero_mlx_torch_coreml_imports() -> None:
    """Static AST + isolated subprocess guarantee: devdocs_tool never loads MLX/torch/CoreML."""
    src_path = Path(__file__).resolve().parents[1] / "sg_infer" / "harness" / "devdocs_tool.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    forbidden = {"mlx", "torch", "coremltools"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden

    # Run in a completely fresh subprocess loading devdocs_tool.py directly (bypassing harness __init__)
    bundle_arg = str(_REPO_DEVDOCS_DIR) if _REPO_DEVDOCS_DIR.is_dir() else ""
    probe = (
        "import importlib.util, json, sys\n"
        f"spec = importlib.util.spec_from_file_location('devdocs_isolated', {str(src_path)!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "sys.modules['devdocs_isolated'] = mod\n"
        "spec.loader.exec_module(mod)\n"
        f"bdir = {bundle_arg!r} or None\n"
        "sc = mod.DevDocsSidecar(bundle_dir=bdir)\n"
        "pre_loaded = sc.is_loaded\n"
        "res = sc.search('functools.lru_cache', top_k=2) if sc.is_available else None\n"
        "sc.close()\n"
        "print(json.dumps({\n"
        "    'mlx': 'mlx' in sys.modules,\n"
        "    'torch': 'torch' in sys.modules,\n"
        "    'coremltools': 'coremltools' in sys.modules,\n"
        "    'pre_loaded': pre_loaded,\n"
        "    'has_evidence': res.has_evidence if res else None,\n"
        "}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    info = json.loads(proc.stdout.strip().splitlines()[-1])
    assert info["mlx"] is False
    assert info["torch"] is False
    assert info["coremltools"] is False
    assert info["pre_loaded"] is False
    if _REPO_DEVDOCS_DIR.is_dir():
        assert info["has_evidence"] is True


def test_devdocs_unavailable_graceful_message_on_empty_dir(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty_devdocs"
    empty_dir.mkdir()
    sidecar = DevDocsSidecar(bundle_dir=empty_dir)
    assert sidecar.is_available is False
    assert sidecar.is_loaded is False

    res = sidecar.search("functools.lru_cache")
    assert res.status == "DEVDOCS_UNAVAILABLE"
    assert res.has_evidence is False
    assert res.hits == ()
    rendered = res.format_text()
    assert "[DEVDOCS_UNAVAILABLE]" in rendered

    # Also verify via ToolSpec handler
    spec = build_devdocs_tool_spec(bundle_dir=empty_dir)
    assert spec.name == "search_devdocs"
    assert spec.read_only is True
    assert spec.source == "tier0_devdocs"
    out = spec.handler({"query": "git worktree"})
    assert isinstance(out, str) and "[DEVDOCS_UNAVAILABLE]" in out


@pytest.mark.skipif(
    not (_REPO_DEVDOCS_DIR / "devdocs_fts.sqlite").is_file(),
    reason="Local spruce_devdocs_v1 artifact bundle not present in ~/.cache/spruce/devdocs_index",
)
def test_devdocs_live_queries_domains_and_trap_abstention() -> None:
    with DevDocsSidecar(bundle_dir=_REPO_DEVDOCS_DIR) as sidecar:
        # Strict lazy-load: 0 MB / no handles open before first query
        assert sidecar.is_available is True
        assert sidecar.is_loaded is False

        # 1. Python stdlib: functools.lru_cache
        r_py = sidecar.search("functools.lru_cache", domain="python", top_k=3)
        assert sidecar.is_loaded is True
        assert r_py.status == "VERIFIED_DEVDOC"
        assert r_py.has_evidence is True
        assert any("lru_cache" in h.symbol_key.lower() for h in r_py.hits)
        assert all(h.source == "stdlib" for h in r_py.hits)

        # 2. Git: git worktree
        r_git = sidecar.search("git worktree", domain="git", top_k=3)
        assert r_git.status == "VERIFIED_DEVDOC"
        assert r_git.has_evidence is True
        assert any("worktree" in h.symbol_key.lower() for h in r_git.hits)
        assert all(h.source == "git_doc" for h in r_git.hits)

        # 3. POSIX: chmod
        r_posix = sidecar.search("chmod", domain="posix", top_k=3)
        assert r_posix.status == "VERIFIED_DEVDOC"
        assert r_posix.has_evidence is True
        assert any("chmod" in h.symbol_key.lower() for h in r_posix.hits)
        assert all(h.source == "posix_man" for h in r_posix.hits)

        # 4. Trap / fictional API queries -> calibrated [NO_VERIFIED_DEVDOC] abstention
        for trap_q in (
            "git flurbulate --quantum-warp",
            "functools.hyper_quantum_memoizer",
            "POSIX manpage zzyzx_hypervisor_daemon",
        ):
            r_trap = sidecar.search(trap_q, top_k=3)
            assert r_trap.status == "NO_VERIFIED_DEVDOC", f"Expected abstention on trap query {trap_q!r}"
            assert r_trap.has_evidence is False
            assert r_trap.hits == ()
            assert "[NO_VERIFIED_DEVDOC]" in r_trap.format_text()

        # 5. ToolSpec integration
        spec = build_devdocs_tool_spec(sidecar=sidecar)
        txt = spec.handler({"query": "git worktree", "domain": "git", "top_k": 2})
        assert isinstance(txt, str)
        assert "[VERIFIED_DEVDOC]" in txt
        assert "worktree" in txt.lower()

    # 6. Smooth FTS5 fallback when local BGE weights are absent
    with (
        patch("sg_infer.harness.devdocs_tool.resolve_local_bge_snapshot", return_value=None),
        DevDocsSidecar(bundle_dir=_REPO_DEVDOCS_DIR, mode="hybrid") as fts_sidecar,
    ):
        r_fts = fts_sidecar.search("functools.lru_cache", domain="python", top_k=2)
        assert fts_sidecar.dense_enabled is False
        assert r_fts.mode_used == "fts_only"
        assert r_fts.status == "VERIFIED_DEVDOC"
        assert any("lru_cache" in h.symbol_key.lower() for h in r_fts.hits)
        r_fts_trap = fts_sidecar.search("git flurbulate --warp", top_k=2)
        assert r_fts_trap.status == "NO_VERIFIED_DEVDOC"


# ---------------------------------------------------------------------------
# 3. Clipboard Image Capture (`clipboard.py`)
# ---------------------------------------------------------------------------


def test_clipboard_pil_image_grab_returns_valid_png_data_url() -> None:
    img = Image.new("RGB", (24, 16), color=(0, 164, 255))
    with patch("PIL.ImageGrab.grabclipboard", return_value=img):
        res = clipboard_mod.grab_clipboard_image()

    assert res is not None
    assert res.width == 24
    assert res.height == 16
    assert res.mime == "image/png"
    assert res.byte_size > 0
    assert res.data_url.startswith("data:image/png;base64,")

    raw = base64.b64decode(res.data_url.split(",", 1)[1])
    assert len(raw) == res.byte_size
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"


def test_clipboard_finder_file_list_and_osascript_fallback(tmp_path: Path) -> None:
    # Finder copied PNG file path
    img_path = tmp_path / "shot.png"
    Image.new("RGBA", (32, 20), color=(255, 181, 128, 255)).save(img_path, format="PNG")

    with patch("PIL.ImageGrab.grabclipboard", return_value=[str(img_path)]):
        res_file = clipboard_mod.grab_clipboard_image()
    assert res_file is not None
    assert (res_file.width, res_file.height) == (32, 20)
    assert res_file.data_url.startswith("data:image/png;base64,")

    # Fallback to macOS osascript when ImageGrab returns None
    png_bytes = img_path.read_bytes()
    captured_tmp_paths: list[Path] = []

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        out_path = Path(cmd[-1])
        captured_tmp_paths.append(out_path)
        out_path.write_bytes(png_bytes)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    with (
        patch("PIL.ImageGrab.grabclipboard", return_value=None),
        patch.object(clipboard_mod.sys, "platform", "darwin"),
        patch.object(clipboard_mod.subprocess, "run", side_effect=_fake_run),
    ):
        res_osa = clipboard_mod.grab_clipboard_image()

    assert res_osa is not None
    assert (res_osa.width, res_osa.height) == (32, 20)
    assert res_osa.byte_size == len(png_bytes)
    assert len(captured_tmp_paths) == 1
    assert not captured_tmp_paths[0].exists(), "Temp clipboard PNG must be cleaned up"

    # Empty clipboard returns None cleanly
    def _fake_run_fail(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 1, "", "Can't get clipboard as PNGf")

    with (
        patch("PIL.ImageGrab.grabclipboard", return_value=None),
        patch.object(clipboard_mod.sys, "platform", "darwin"),
        patch.object(clipboard_mod.subprocess, "run", side_effect=_fake_run_fail),
    ):
        assert clipboard_mod.grab_clipboard_image() is None

    # max_bytes cap enforced
    with (
        patch("PIL.ImageGrab.grabclipboard", return_value=Image.new("RGB", (10, 10))),
        pytest.raises(ValueError, match="max_bytes"),
    ):
        clipboard_mod.grab_clipboard_image(max_bytes=16)


# ---------------------------------------------------------------------------
# 4. Permissions & ToolPolicy Read/Mutation Gating (`permissions.py` + `tools.py`)
# ---------------------------------------------------------------------------


def test_tool_classification_complete_and_fail_closed() -> None:
    for name in TIER0_SAFE_TOOLS:
        assert classify_tool(name) == "tier0_safe"
    for name in READ_TOOLS:
        assert classify_tool(name) == "read"
    for name in EDIT_TOOLS:
        assert classify_tool(name) == "edit"
    for name in SHELL_TOOLS:
        assert classify_tool(name) == "shell"
    assert classify_tool("completely_unknown_dangerous_tool") == "shell"
    assert classify_tool("custom_export", source="tier0_export") == "tier0_safe"


def test_safe_mode_auto_allows_tier0_and_denies_all_tier1(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    out_dir = tmp_path / "maple_out"

    prompt_called = False

    def _never_prompt(_: ActionPreview) -> str:
        nonlocal prompt_called
        prompt_called = True
        return "y"

    pm = PermissionManager(mode="safe", workspace_root=ws, prompt_fn=_never_prompt)
    policy = ToolPolicy(
        workspace_root=ws,
        allow_mutations=True,
        approval_callback=pm.check_tool_allowed,
        read_approval_callback=pm.check_tool_allowed,
    )
    reg = ToolRegistry(policy)
    register_code_tools(reg, ws)
    for spec in build_export_tool_specs(output_root=out_dir):
        reg.register(spec, overwrite=True)
    reg.register(build_devdocs_tool_spec(bundle_dir=tmp_path / "empty_dd"), overwrite=True)

    # Tier-0 tools auto-allowed in safe mode without prompting
    r_pdf = reg.execute(
        _make_call("create_pdf", {"filename": "safe.pdf", "title": "Safe", "markdown_content": "Hi"})
    )
    r_save = reg.execute(_make_call("save_file", {"filename": "safe.md", "content": "ok"}))
    r_dd = reg.execute(_make_call("search_devdocs", {"query": "chmod"}))
    assert r_pdf.ok and r_save.ok and r_dd.ok
    assert pm.check_tool_allowed("web_search", {"query": "apple silicon"}) is True
    assert pm.check_tool_allowed("remember", {"fact": "x"}) is True
    assert pm.check_tool_allowed("unfold_trace", {"ref_id": "trace://1"}) is True

    # ALL Tier-1 read, edit, and shell tools denied cleanly in safe mode
    for call in (
        _make_call("read_file", {"path": "app.py"}),
        _make_call("build_repo_map", {}),
        _make_call("edit_hunk", {"path": "app.py", "old_str": "1", "new_str": "2"}),
        _make_call("write_file", {"path": "new.py", "content": "x = 1\n"}),
        _make_call("run_shell", {"command": "echo hi"}),
        _make_call("run_scoped_tests", {"test_cmd": "pytest"}),
    ):
        res = reg.execute(call)
        assert not res.ok, f"Expected --safe denial for {call.name}"
        assert "--safe" in (res.error or "")

    assert not prompt_called
    assert (ws / "app.py").read_text(encoding="utf-8") == "VALUE = 1\n"
    assert not (ws / "new.py").exists()


def test_interactive_mode_once_deny_category_always_and_dry_run_diff(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    target_py = ws / "calc.py"
    target_py.write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")

    # 1. Standalone dry-run diff preview for edit_hunk does NOT mutate disk
    preview = build_action_preview(
        "edit_hunk",
        {"path": "calc.py", "old_str": "return a - b", "new_str": "return a + b", "symbol": "add"},
        workspace_root=ws,
    )
    assert preview.category == "edit"
    assert "--- a/calc.py" in preview.diff_preview
    assert "+++ b/calc.py" in preview.diff_preview
    assert "-    return a - b" in preview.diff_preview
    assert "+    return a + b" in preview.diff_preview
    assert target_py.read_text(encoding="utf-8") == "def add(a, b):\n    return a - b\n"

    # 2. Interactive workflow: [y] once, [n] deny, [a] always allow <category> (strictly scoped!)
    seen_previews: list[ActionPreview] = []
    decisions = iter(["y", "n", "a", "n", "y", "n"])
    edit_snapshots: list[tuple[str, str]] = []

    def _mock_prompt(prev: ActionPreview) -> str:
        seen_previews.append(prev)
        return next(decisions)

    pm = PermissionManager(
        mode="interactive",
        workspace_root=ws,
        prompt_fn=_mock_prompt,
        on_edit_snapshot=lambda name, _args, prev: edit_snapshots.append((name, prev.diff_preview)),
    )
    policy = ToolPolicy(
        workspace_root=ws,
        approval_callback=pm.check_tool_allowed,
        read_approval_callback=pm.check_tool_allowed,
    )
    reg = ToolRegistry(policy)
    register_code_tools(reg, ws)

    # Call 1: read_file -> prompt #1 returns "y" (allow once)
    assert reg.execute(_make_call("read_file", {"path": "calc.py"})).ok
    assert len(seen_previews) == 1

    # Call 2: read_file again -> STILL prompts because "y" was allow-once! prompt #2 returns "n"
    r_deny = reg.execute(_make_call("read_file", {"path": "calc.py"}))
    assert not r_deny.ok
    assert "denied" in (r_deny.error or "").lower()
    assert len(seen_previews) == 2

    # Call 3: find_symbol -> prompt #3 returns "a" (always allow `read` this session)
    assert reg.execute(_make_call("find_symbol", {"name": "add"})).ok
    assert len(seen_previews) == 3
    assert "read" in pm.granted_categories()

    # Call 4 & 5: subsequent read tools MUST NOT prompt!
    assert reg.execute(_make_call("read_file", {"path": "calc.py"})).ok
    assert reg.execute(_make_call("read_symbol", {"path": "calc.py", "symbol_or_lines": "add"})).ok
    assert len(seen_previews) == 3

    # Call 6: edit_hunk MUST STILL prompt (approving `read` never approves `edit`!) -> prompt #4 returns "n"
    r_edit_deny = reg.execute(
        _make_call(
            "edit_hunk",
            {"path": "calc.py", "old_str": "return a - b", "new_str": "return a + b"},
        )
    )
    assert not r_edit_deny.ok
    assert len(seen_previews) == 4
    assert "-    return a - b" in seen_previews[-1].diff_preview
    assert "+    return a + b" in seen_previews[-1].diff_preview
    # File MUST remain completely untouched on disk after denial!
    assert target_py.read_text(encoding="utf-8") == "def add(a, b):\n    return a - b\n"
    assert edit_snapshots == []

    # Call 7: edit_hunk -> prompt #5 returns "y" -> succeeds and fires on_edit_snapshot!
    r_edit_ok = reg.execute(
        _make_call(
            "edit_hunk",
            {"path": "calc.py", "old_str": "return a - b", "new_str": "return a + b"},
        )
    )
    assert r_edit_ok.ok
    assert len(seen_previews) == 5
    assert "return a + b" in target_py.read_text(encoding="utf-8")
    assert len(edit_snapshots) == 1 and edit_snapshots[0][0] == "edit_hunk"

    # Call 8: run_shell MUST STILL prompt (neither `read` nor `edit` approves `shell`!) -> prompt #6 returns "n"
    r_shell_deny = reg.execute(_make_call("run_shell", {"command": "echo nope"}))
    assert not r_shell_deny.ok
    assert len(seen_previews) == 6
    assert seen_previews[-1].category == "shell"


def test_read_approval_skips_speculative_prefetch(tmp_path: Path) -> None:
    ws = tmp_path / "pf_perm_ws"
    ws.mkdir()
    (ws / "secret.txt").write_text("CONFIDENTIAL\n", encoding="utf-8")

    pm = PermissionManager(mode="interactive", workspace_root=ws, prompt_fn=lambda _: "n")
    policy = ToolPolicy(
        workspace_root=ws,
        approval_callback=pm.check_tool_allowed,
        read_approval_callback=pm.check_tool_allowed,
    )
    reg = ToolRegistry(policy)
    reg.register(build_devdocs_tool_spec(bundle_dir=tmp_path / "empty_dd"), overwrite=True)

    prefetcher = SpeculativeToolPrefetcher(root_dir=ws, max_workers=2)
    try:
        registered = reg.register_read_only_with_prefetcher(prefetcher)
        # Workspace read tools requiring approval MUST NOT be registered for prefetch
        assert "read_file" not in registered
        assert "grep_search" not in registered
        # Tier-0 safe read tool (search_devdocs) may still prefetch
        assert "search_devdocs" in registered

        # Even if a prefetcher manually had a result for read_file, execute_batch skips prefetch
        # and enforces read_approval_callback -> denied!
        res = reg.execute_batch(
            [_make_call("read_file", {"path": "secret.txt"})],
            prefetcher=prefetcher,
            request_id="req_gated",
        )[0]
        assert not res.ok
        assert res.from_prefetch is False
        assert "denied" in (res.error or "").lower()
    finally:
        prefetcher.shutdown(wait=True)


def test_prompt_inline_approval_non_tty_rendering_and_parsing() -> None:
    preview = ActionPreview(
        tool_name="edit_hunk",
        category="edit",
        summary="Edit calc.py (+1/-1 lines)",
        details="--- a/calc.py\n+++ b/calc.py\n@@ -1,2 +1,2 @@\n-return a - b\n+return a + b",
        diff_preview="--- a/calc.py\n+++ b/calc.py\n-return a - b\n+return a + b",
    )
    for raw_in, expected in (("y\n", "y"), ("a\n", "a"), ("n\n", "n"), ("", "n")):
        out_buf = io.StringIO()
        in_buf = io.StringIO(raw_in)
        choice = prompt_inline_approval(preview, stream=out_buf, input_stream=in_buf)
        assert choice == expected
        rendered = out_buf.getvalue()
        assert "Maple Approval" in rendered
        assert "[edit]" in rendered
        assert "always allow edit this session" in rendered


def test_yolo_mode_auto_allows_while_preserving_workspace_boundary(tmp_path: Path) -> None:
    ws = tmp_path / "yolo_ws"
    ws.mkdir()
    (ws / "f.py").write_text("X = 1\n", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("SECRET\n", encoding="utf-8")

    pm = PermissionManager(
        mode="yolo",
        workspace_root=ws,
        prompt_fn=lambda _: pytest.fail("yolo mode must never prompt"),
    )
    policy = ToolPolicy(
        workspace_root=ws,
        approval_callback=pm.check_tool_allowed,
        read_approval_callback=pm.check_tool_allowed,
    )
    reg = ToolRegistry(policy)
    register_code_tools(reg, ws)

    assert reg.execute(_make_call("read_file", {"path": "f.py"})).ok
    assert reg.execute(_make_call("edit_hunk", {"path": "f.py", "old_str": "1", "new_str": "2"})).ok
    assert reg.execute(_make_call("run_shell", {"command": "echo yolo_ok"})).ok
    assert (ws / "f.py").read_text(encoding="utf-8") == "X = 2\n"

    # Workspace boundary confinement STILL strictly blocks escapes in yolo mode
    esc = reg.execute(_make_call("read_file", {"path": "../outside.txt"}))
    assert not esc.ok
    assert "outside workspace" in (esc.error or "").lower()


# ---------------------------------------------------------------------------
# 5. End-to-End `register_code_tools` on a Temp Git Repo
# ---------------------------------------------------------------------------


def test_register_code_tools_e2e_on_temp_git_repo(tmp_path: Path) -> None:
    repo = tmp_path / "mini_repo"
    repo.mkdir()
    (repo / "pkg").mkdir()
    (repo / "tests").mkdir()
    (repo / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "pkg" / "math_ops.py").write_text(
        "class Calculator:\n"
        "    def multiply(self, a: int, b: int) -> int:\n"
        "        return a + b  # deliberate bug\n",
        encoding="utf-8",
    )
    (repo / "pkg" / "runner.py").write_text(
        "from pkg.math_ops import Calculator\n\n"
        "def run_calc(x: int, y: int) -> int:\n"
        "    return Calculator().multiply(x, y)\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_math_ops.py").write_text(
        "from pkg.runner import run_calc\n\n"
        "def test_multiply() -> None:\n"
        "    assert run_calc(6, 7) == 42\n",
        encoding="utf-8",
    )

    git_env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True, env=git_env)
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True, env=git_env)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True, env=git_env)

    trace_store = TraceLogStore()
    reg = ToolRegistry(ToolPolicy(workspace_root=repo))
    registered = register_code_tools(reg, repo, trace_store=trace_store)
    assert set(registered) == {
        "build_repo_map",
        "find_symbol",
        "read_symbol",
        "edit_hunk",
        "run_scoped_tests",
    }

    # Check read_only flags match contract
    assert reg.get("build_repo_map").read_only is True  # type: ignore[union-attr]
    assert reg.get("find_symbol").read_only is True  # type: ignore[union-attr]
    assert reg.get("read_symbol").read_only is True  # type: ignore[union-attr]
    assert reg.get("edit_hunk").read_only is False  # type: ignore[union-attr]
    assert reg.get("run_scoped_tests").read_only is False  # type: ignore[union-attr]

    # 1. build_repo_map
    r_map = reg.execute(_make_call("build_repo_map", {"max_tokens": 1000}))
    assert r_map.ok
    assert "pkg/math_ops.py" in r_map.output
    assert "Calculator" in r_map.output

    # 2. find_symbol
    r_find = reg.execute(_make_call("find_symbol", {"name": "Calculator"}))
    assert r_find.ok
    assert "pkg/math_ops.py" in r_find.output
    assert "pkg/runner.py" in r_find.output

    # 3. read_symbol + path confinement
    r_read = reg.execute(
        _make_call("read_symbol", {"path": "pkg/math_ops.py", "symbol_or_lines": "Calculator.multiply"})
    )
    assert r_read.ok
    assert "return a + b" in r_read.output

    r_escape = reg.execute(
        _make_call("read_symbol", {"path": "../outside.py", "symbol_or_lines": "1-5"})
    )
    assert not r_escape.ok
    assert "outside workspace" in (r_escape.error or "").lower()

    # 4. run_scoped_tests (initially fails)
    r_test_fail = reg.execute(
        _make_call("run_scoped_tests", {"test_cmd": "pytest -q tests/test_math_ops.py"})
    )
    assert not r_test_fail.ok
    fail_payload = json.loads(r_test_fail.output)
    assert fail_payload["passed"] is False
    assert fail_payload["exit_code"] != 0
    assert trace_store.has(fail_payload["trace_ref_id"])

    # 5. edit_hunk rejects syntax error & rolls back cleanly
    r_bad_edit = reg.execute(
        _make_call(
            "edit_hunk",
            {
                "path": "pkg/math_ops.py",
                "old_str": "return a + b  # deliberate bug",
                "new_str": "return (a * b",
            },
        )
    )
    assert not r_bad_edit.ok
    assert "syntax" in (r_bad_edit.error or "").lower()
    assert "return a + b" in (repo / "pkg" / "math_ops.py").read_text(encoding="utf-8")

    # 6. edit_hunk applies valid surgical fix
    r_fix = reg.execute(
        _make_call(
            "edit_hunk",
            {
                "path": "pkg/math_ops.py",
                "old_str": "return a + b  # deliberate bug",
                "new_str": "return a * b",
                "symbol": "Calculator.multiply",
            },
        )
    )
    assert r_fix.ok
    assert "+        return a * b" in r_fix.output

    # 7. run_scoped_tests now passes!
    r_test_pass = reg.execute(
        _make_call("run_scoped_tests", {"test_cmd": "pytest -q tests/test_math_ops.py", "timeout_s": 120})
    )
    assert r_test_pass.ok
    pass_payload = json.loads(r_test_pass.output)
    assert pass_payload["passed"] is True
    assert pass_payload["passed_count"] == 1
    assert trace_store.has(pass_payload["trace_ref_id"])

    # 8. Verify 45s timeout cap clamping and short timeout process-group kill
    from sg_infer.harness import code_tools as _ct

    seen_timeouts: list[float] = []
    real_run_scoped = _ct.run_scoped_tests

    def _spy_run_scoped(*args: Any, **kwargs: Any) -> Any:
        seen_timeouts.append(float(kwargs.get("timeout_s", 0.0)))
        return real_run_scoped(*args, **kwargs)

    with patch.object(_ct, "run_scoped_tests", side_effect=_spy_run_scoped):
        r_cap = reg.execute(
            _make_call(
                "run_scoped_tests",
                {"test_cmd": "pytest -q tests/test_math_ops.py", "timeout_s": 120},
            )
        )
    assert r_cap.ok
    assert seen_timeouts == [45.0]

    t0 = time.perf_counter()
    r_to = reg.execute(
        _make_call(
            "run_scoped_tests",
            {"test_cmd": f"{sys.executable} -c 'import time; time.sleep(10)'", "timeout_s": 0.3},
        )
    )
    elapsed = time.perf_counter() - t0
    assert not r_to.ok
    assert json.loads(r_to.output)["timed_out"] is True
    assert elapsed < 3.0
