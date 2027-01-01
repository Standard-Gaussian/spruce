"""Comprehensive test suite for sg-harness tool execution, workspace sandbox, prefetch, and local MCP.

Covers:
  1. Strict workspace escape protection (../, absolute out-of-workspace, escaping symlinks).
  2. All 6 read-only and 3 mutating built-in developer tools in ``tmp_path``, including unified diff
     output, KV-cache truncation bounds, read-only subagent mutation blocking, and approval callback.
  3. Deterministic OpenAI schema export & verified ``llguidance`` ``ToolGrammarCompiler`` compilation
     + ``LLMatcher`` / ``JumpForwardController`` acceptance in BOTH ``xml_atem`` and ``json`` dialects.
  4. Live ``SpeculativeToolPrefetcher`` overlap (``from_prefetch=True``, ``saved_ms > 0``), parallel
     read-only ``ThreadPoolExecutor`` execution, and strict sequential causal barriers for mutations.
  5. Real inline Python MCP stdio JSON-RPC 2.0 server subprocess:
     ``initialize -> notifications/initialized -> tools/list (paginated) -> tools/call``,
     ``discover_openai_tools()``, ``register_into_registry()``, ``ToolGrammarCompiler`` compilation
     of discovered MCP schemas in BOTH dialects, and live round-trip execution via ``ToolRegistry``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from sg_infer.config import LOCAL_CACHED_MODELS_DIR, resolve_local_model
from sg_infer.engine.grammar import JumpForwardController, ToolGrammarCompiler
from sg_infer.harness import tools as tools_mod
from sg_infer.harness.mcp_client import MCPError, MCPStdioClient
from sg_infer.harness.tools import (
    DEFAULT_SANDBOX_READ_DENY_HOME_SUBPATHS,
    ToolPolicy,
    ToolRegistry,
    ToolSpec,
    build_macos_seatbelt_profile,
)
from sg_infer.server.spec_tool_prefetch import SpeculativeToolPrefetcher
from sg_infer.types import ToolCallResult

# ---------------------------------------------------------------------------
# Tokenizer & ToolGrammarCompiler Fixtures
# ---------------------------------------------------------------------------


def _build_synthetic_bpe_tokenizer() -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=640,
        special_tokens=["<|endoftext|>", "<think>", "</think>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    corpus = [
        '<atem:function_calls>\n<atem:invoke name="read_file">\n'
        '<atem:parameter name="path">"src/app.py"</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls>",
        '<tool_call>\n{"name":"mcp_calc_add_numbers","arguments":{"a":7,"b":5}}\n</tool_call>',
        '<tool_call>\n{"name":"edit_file","arguments":{"path":"a.py","replacement":"y","target":"x"}}\n</tool_call>',
    ]
    tok.train_from_iterator(corpus, trainer=trainer)
    return tok


@pytest.fixture(scope="module")
def grammar_compiler() -> ToolGrammarCompiler:
    """Use real local Qwen3-0.6B tokenizer when cached, else fast synthetic ByteLevel BPE."""
    qwen_path = resolve_local_model(str(LOCAL_CACHED_MODELS_DIR / "Qwen--Qwen3-0.6B"))
    if qwen_path is None:
        qwen_path = resolve_local_model("Qwen/Qwen3-0.6B")
    if qwen_path is not None and list(qwen_path.rglob("tokenizer.json")):
        tok_dir = list(qwen_path.rglob("tokenizer.json"))[0].parent
        return ToolGrammarCompiler(tok_dir, tokenizer_id="harness-test:Qwen3-0.6B")
    syn = _build_synthetic_bpe_tokenizer()
    return ToolGrammarCompiler(
        syn,
        tokenizer_id="harness-test:synthetic-bpe",
        eos_token=syn.token_to_id("<|endoftext|>"),
    )


def _feed_text_to_matcher(compiler: ToolGrammarCompiler, grammar: Any, text: str) -> tuple[bool, bool]:
    """Consume ``text`` token-by-token through ``LLMatcher`` and return ``(all_accepted, is_accepting)``."""
    matcher = compiler.create_matcher(grammar)
    toks = compiler.ll_tokenizer.tokenize_str(text, parse_special=True)
    for tok_id in toks:
        if not matcher.consume_token(tok_id):
            return False, False
    return True, matcher.is_accepting()


def _make_call(name: str, arguments: dict[str, Any], call_id: str = "call_1") -> ToolCallResult:
    return ToolCallResult(id=call_id, name=name, arguments=arguments, dialect="json")


# ---------------------------------------------------------------------------
# 1. Workspace Escape Protection
# ---------------------------------------------------------------------------


def test_workspace_escape_protection(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside_secret.txt"
    outside.write_text("TOP_SECRET_DATA\n", encoding="utf-8")

    # Symlink inside workspace pointing outside workspace
    escape_link = workspace / "evil_link.txt"
    os.symlink(outside, escape_link)

    registry = ToolRegistry(ToolPolicy(workspace_root=workspace))

    escape_cases = [
        _make_call("read_file", {"path": "../outside_secret.txt"}, "c1"),
        _make_call("read_file", {"path": str(outside)}, "c2"),
        _make_call("read_file", {"path": "evil_link.txt"}, "c3"),
        _make_call("write_file", {"path": "../pwned.txt", "content": "bad"}, "c4"),
        _make_call("write_file", {"path": str(tmp_path / "pwned2.txt"), "content": "bad"}, "c5"),
        _make_call("write_file", {"path": "evil_link.txt", "content": "bad"}, "c6"),
        _make_call("edit_file", {"path": "../outside_secret.txt", "target": "TOP", "replacement": "NO"}, "c7"),
        _make_call("edit_file", {"path": "evil_link.txt", "target": "TOP", "replacement": "NO"}, "c8"),
        _make_call("list_dir", {"path": ".."}, "c9"),
        _make_call("stat_path", {"path": "../outside_secret.txt"}, "c10"),
        _make_call("glob_files", {"pattern": "../*.txt"}, "c11"),
        _make_call("glob_files", {"pattern": "/etc/*"}, "c12"),
        _make_call("grep_search", {"pattern": "TOP_SECRET", "path": ".."}, "c13"),
    ]

    results = registry.execute_batch(escape_cases)
    assert len(results) == len(escape_cases)
    for res in results:
        assert not res.ok, f"Expected escape rejection for {res.name} ({res.tool_call_id})"
        assert res.error is not None
        assert "outside workspace" in res.error.lower() or "access denied" in res.error.lower()

    # Outside file remained untouched and no pwned files were created
    assert outside.read_text(encoding="utf-8") == "TOP_SECRET_DATA\n"
    assert not (tmp_path / "pwned.txt").exists()
    assert not (tmp_path / "pwned2.txt").exists()

    # glob_files & grep_search inside workspace must silently skip escaping symlinks
    (workspace / "legit.txt").write_text("TOP_SECRET_INSIDE\n", encoding="utf-8")
    glob_res = registry.execute(_make_call("glob_files", {"pattern": "*.txt"}))
    assert glob_res.ok
    assert "legit.txt" in glob_res.output
    assert "evil_link.txt" not in glob_res.output
    assert "outside_secret.txt" not in glob_res.output

    grep_res = registry.execute(_make_call("grep_search", {"pattern": "TOP_SECRET"}))
    assert grep_res.ok
    assert "legit.txt:1:" in grep_res.output
    assert "outside_secret" not in grep_res.output
    assert "evil_link" not in grep_res.output


# ---------------------------------------------------------------------------
# 2. All Built-In Read-Only & Mutating Tools + Policy Enforcement
# ---------------------------------------------------------------------------


def test_builtin_read_only_tools_and_skips(tmp_path: Path) -> None:
    ws = tmp_path / "repo"
    ws.mkdir()
    (ws / "src").mkdir()
    (ws / "src" / "main.py").write_text(
        "\n".join(f"line_{i} = {i}" for i in range(1, 260)) + "\n",
        encoding="utf-8",
    )
    (ws / "src" / "util.py").write_text("def compute_sum(a, b):\n    return a + b\n", encoding="utf-8")
    (ws / "binary.dat").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")

    # Noisy directories that grep_search & glob_files must skip
    for noisy in (".git", ".venv", "__pycache__", "node_modules"):
        d = ws / noisy
        d.mkdir()
        (d / "ignored.py").write_text("def compute_sum(a, b):\n    return 999\n", encoding="utf-8")

    registry = ToolRegistry(ToolPolicy(workspace_root=ws))

    # read_file default range (1-200) + line numbers + truncation metadata
    r1 = registry.execute(_make_call("read_file", {"path": "src/main.py"}))
    assert r1.ok
    assert r1.truncated is True
    assert "lines 1-200 of 259" in r1.output
    assert "next_start_line=201" in r1.output
    assert "  1: line_1 = 1" in r1.output
    assert "200: line_200 = 200" in r1.output
    assert "201: line_201" not in r1.output

    # read_file follow-up with only start_line=201 (auto window 201..400)
    r2 = registry.execute(_make_call("read_file", {"path": "src/main.py", "start_line": 201}))
    assert r2.ok
    assert r2.truncated is False
    assert "lines 201-259 of 259" in r2.output
    assert "259: line_259 = 259" in r2.output

    # read_file rejects binary file cleanly
    r_bin = registry.execute(_make_call("read_file", {"path": "binary.dat"}))
    assert not r_bin.ok
    assert "binary" in (r_bin.error or "").lower()

    # list_dir deterministic & max_entries truncation
    ld = registry.execute(_make_call("list_dir", {"path": ".", "max_entries": 2}))
    assert ld.ok
    assert ld.truncated is True
    assert "showing 2 of" in ld.output

    # glob_files skips noisy dirs
    gf = registry.execute(_make_call("glob_files", {"pattern": "**/*.py"}))
    assert gf.ok
    assert "src/main.py" in gf.output
    assert "src/util.py" in gf.output
    for noisy in (".git", ".venv", "__pycache__", "node_modules"):
        assert noisy not in gf.output

    # grep_search finds src/util.py and skips noisy dirs & binary files
    gs = registry.execute(_make_call("grep_search", {"pattern": r"def compute_sum\("}))
    assert gs.ok
    assert "src/util.py:1: def compute_sum(a, b):" in gs.output
    assert "ignored.py" not in gs.output

    # grep_search crisp self-healing error on invalid regex
    gs_bad = registry.execute(_make_call("grep_search", {"pattern": "[unclosed"}))
    assert not gs_bad.ok
    assert "invalid regex" in (gs_bad.error or "").lower()

    # stat_path on file, dir, and missing path
    st_file = registry.execute(_make_call("stat_path", {"path": "src/util.py"}))
    assert st_file.ok
    st_data = json.loads(st_file.output)
    assert st_data["exists"] is True
    assert st_data["is_file"] is True
    assert st_data["size_bytes"] > 0

    st_missing = registry.execute(_make_call("stat_path", {"path": "does_not_exist.py"}))
    assert st_missing.ok
    assert json.loads(st_missing.output)["exists"] is False


def test_git_status_diff_tool(tmp_path: Path) -> None:
    # Non-git directory fails cleanly
    non_git = tmp_path / "plain"
    non_git.mkdir()
    reg_plain = ToolRegistry(ToolPolicy(workspace_root=non_git))
    res_plain = reg_plain.execute(_make_call("git_status_diff", {}))
    assert not res_plain.ok
    assert "git" in (res_plain.error or "").lower()

    # Real git repository
    repo = tmp_path / "git_repo"
    repo.mkdir()
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True, env=env)
    (repo / "hello.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "hello.py"], cwd=repo, check=True, capture_output=True, env=env)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True, env=env)

    # Modify tracked file & add untracked file
    (repo / "hello.py").write_text("x = 42\ny = 99\n", encoding="utf-8")
    (repo / "notes.txt").write_text("draft\n", encoding="utf-8")

    reg = ToolRegistry(ToolPolicy(workspace_root=repo))
    res_status = reg.execute(_make_call("git_status_diff", {"include_diff": False}))
    assert res_status.ok
    assert "hello.py" in res_status.output
    assert "notes.txt" in res_status.output
    assert "=== git diff" not in res_status.output

    res_diff = reg.execute(_make_call("git_status_diff", {"include_diff": True, "max_chars": 2000}))
    assert res_diff.ok
    assert "=== git diff (unstaged) ===" in res_diff.output
    assert "-x = 1" in res_diff.output
    assert "+x = 42" in res_diff.output

    # Strict max_chars truncation
    res_tiny = reg.execute(_make_call("git_status_diff", {"include_diff": True, "max_chars": 120}))
    assert res_tiny.ok
    assert len(res_tiny.output) <= 120
    assert res_tiny.truncated is True


def test_mutating_tools_diff_shell_and_truncation(tmp_path: Path) -> None:
    ws = tmp_path / "mut_ws"
    ws.mkdir()
    policy = ToolPolicy(workspace_root=ws, max_output_chars=240, shell_timeout_s=5.0)
    registry = ToolRegistry(policy)

    # write_file creates nested directories
    w1 = registry.execute(
        _make_call("write_file", {"path": "pkg/mod.py", "content": "ALPHA = 1\nBETA = 2\n"})
    )
    assert w1.ok
    assert (ws / "pkg" / "mod.py").read_text(encoding="utf-8") == "ALPHA = 1\nBETA = 2\n"

    # write_file overwrite=False refuses overwrite cleanly
    w_no = registry.execute(
        _make_call("write_file", {"path": "pkg/mod.py", "content": "OTHER\n", "overwrite": False})
    )
    assert not w_no.ok
    assert "overwrite=false" in (w_no.error or "").lower()

    # edit_file surgical replacement + unified diff
    e1 = registry.execute(
        _make_call("edit_file", {"path": "pkg/mod.py", "target": "BETA = 2", "replacement": "BETA = 200"})
    )
    assert e1.ok
    assert "--- a/pkg/mod.py" in e1.output
    assert "+++ b/pkg/mod.py" in e1.output
    assert "-BETA = 2" in e1.output
    assert "+BETA = 200" in e1.output
    assert (ws / "pkg" / "mod.py").read_text(encoding="utf-8") == "ALPHA = 1\nBETA = 200\n"

    # edit_file rejects missing target and ambiguous target cleanly
    e_miss = registry.execute(
        _make_call("edit_file", {"path": "pkg/mod.py", "target": "NO_SUCH_LINE", "replacement": "X"})
    )
    assert not e_miss.ok
    assert "not found" in (e_miss.error or "").lower()

    (ws / "dup.txt").write_text("foo\nbar\nfoo\n", encoding="utf-8")
    e_dup = registry.execute(
        _make_call("edit_file", {"path": "dup.txt", "target": "foo", "replacement": "baz"})
    )
    assert not e_dup.ok
    assert "matched 2 locations" in (e_dup.error or "").lower()

    # run_shell executes inside workspace root
    sh_ok = registry.execute(_make_call("run_shell", {"command": "pwd && ls pkg"}))
    assert sh_ok.ok
    assert str(ws.resolve()) in sh_ok.output
    assert "mod.py" in sh_ok.output

    # run_shell non-zero exit preserves output + reports error
    sh_err = registry.execute(_make_call("run_shell", {"command": "echo fail_diag && exit 3"}))
    assert not sh_err.ok
    assert "fail_diag" in sh_err.output
    assert "status 3" in (sh_err.error or "").lower()
    msg = sh_err.to_openai_tool_message()
    assert msg["role"] == "tool"
    assert "fail_diag" in msg["content"]

    # run_shell timeout kills child quickly
    t0 = time.perf_counter()
    sh_to = registry.execute(_make_call("run_shell", {"command": "sleep 10", "timeout_s": 0.2}))
    elapsed = time.perf_counter() - t0
    assert not sh_to.ok
    assert "timed out" in (sh_to.error or "").lower()
    assert elapsed < 3.0

    # KV cache output truncation strictly enforced (<= 240 chars)
    sh_big = registry.execute(
        _make_call(
            "run_shell",
            {"command": f"{sys.executable} -c \"print('Z' * 5000)\""},
        )
    )
    assert sh_big.ok
    assert sh_big.truncated is True
    assert len(sh_big.output) <= 240
    assert "truncated" in sh_big.output


def test_read_only_subagent_and_approval_callback(tmp_path: Path) -> None:
    ws = tmp_path / "ro_ws"
    ws.mkdir()
    (ws / "readme.txt").write_text("hello\n", encoding="utf-8")

    # Read-only subagent policy (allow_mutations=False)
    ro_registry = ToolRegistry(ToolPolicy(workspace_root=ws, allow_mutations=False))
    ro_schemas = ro_registry.to_openai_tools(read_only_only=True)
    ro_names = [t["function"]["name"] for t in ro_schemas]
    assert ro_names == [
        "git_status_diff",
        "glob_files",
        "grep_search",
        "list_dir",
        "read_file",
        "search_docs",
        "stat_path",
    ]

    # Read-only calls succeed
    assert ro_registry.execute(_make_call("read_file", {"path": "readme.txt"})).ok

    # All mutating calls are strictly blocked
    for call in (
        _make_call("write_file", {"path": "new.txt", "content": "nope"}),
        _make_call("edit_file", {"path": "readme.txt", "target": "hello", "replacement": "bye"}),
        _make_call("run_shell", {"command": "echo hi"}),
    ):
        res = ro_registry.execute(call)
        assert not res.ok
        assert "allow_mutations=false" in (res.error or "").lower()
    assert not (ws / "new.txt").exists()
    assert (ws / "readme.txt").read_text(encoding="utf-8") == "hello\n"

    # Approval callback gating
    seen_approvals: list[str] = []

    def _gate(name: str, args: dict[str, Any]) -> bool:
        seen_approvals.append(name)
        return name == "write_file"

    gated_reg = ToolRegistry(ToolPolicy(workspace_root=ws, allow_mutations=True, approval_callback=_gate))
    assert gated_reg.execute(_make_call("write_file", {"path": "ok.txt", "content": "allowed\n"})).ok
    denied = gated_reg.execute(_make_call("run_shell", {"command": "echo denied"}))
    assert not denied.ok
    assert "denied" in (denied.error or "").lower()
    assert seen_approvals == ["write_file", "run_shell"]


# ---------------------------------------------------------------------------
# 3. Deterministic OpenAI Schemas + ToolGrammarCompiler (XML_ATEM & JSON)
# ---------------------------------------------------------------------------


def test_deterministic_schema_and_grammar_compiler_both_dialects(
    tmp_path: Path,
    grammar_compiler: ToolGrammarCompiler,
) -> None:
    ws = tmp_path / "gram_ws"
    ws.mkdir()

    reg_a = ToolRegistry(ToolPolicy(workspace_root=ws))
    reg_b = ToolRegistry(ToolPolicy(workspace_root=ws))

    # Register custom tools in opposite orders with unsorted property dicts
    spec_z = ToolSpec(
        name="zeta_tool",
        description="Zeta test tool.",
        parameters={
            "type": "object",
            "properties": {
                "z_flag": {"type": "boolean"},
                "a_name": {"type": "string"},
            },
            "required": ["z_flag", "a_name"],
        },
        handler=lambda a: "ok",
        read_only=True,
    )
    spec_a = ToolSpec(
        name="alpha_tool",
        description="Alpha test tool.",
        parameters={
            "type": "object",
            "properties": {
                "m_val": {"type": "integer"},
                "b_key": {"type": "string"},
            },
            "required": ["m_val", "b_key"],
        },
        handler=lambda a: "ok",
        read_only=True,
    )
    reg_a.register(spec_z)
    reg_a.register(spec_a)
    reg_b.register(spec_a)
    reg_b.register(spec_z)

    tools_a = reg_a.to_openai_tools()
    tools_b = reg_b.to_openai_tools()

    # Byte-for-byte identical JSON serialization (critical for RadixPrefixCache!)
    assert json.dumps(tools_a) == json.dumps(tools_b)

    # Sorted by tool name and property keys
    names = [t["function"]["name"] for t in tools_a]
    assert names == sorted(names)
    for t in tools_a:
        props = list(t["function"]["parameters"]["properties"].keys())
        assert props == sorted(props)
        req = t["function"]["parameters"]["required"]
        assert req == sorted(req)

    # Compile full built-in + custom tool menu in BOTH xml_atem and json dialects
    builtin_only = ToolRegistry(ToolPolicy(workspace_root=ws)).to_openai_tools()
    ro_only = ToolRegistry(ToolPolicy(workspace_root=ws)).to_openai_tools(read_only_only=True)

    for menu in (builtin_only, ro_only, tools_a):
        compiled_xml = grammar_compiler.compile(menu, dialect="xml_atem", allow_parallel=True)
        compiled_json = grammar_compiler.compile(menu, dialect="json", allow_parallel=True)
        assert compiled_xml.dialect == "xml_atem"
        assert compiled_json.dialect == "json"
        assert len(compiled_xml.tools) == len(menu)
        assert len(compiled_json.tools) == len(menu)

        # Verify JumpForwardController initializes cleanly for both
        ctrl_xml = JumpForwardController(
            grammar_compiler.create_matcher(compiled_xml), grammar_compiler.ll_tokenizer
        )
        ctrl_json = JumpForwardController(
            grammar_compiler.create_matcher(compiled_json), grammar_compiler.ll_tokenizer
        )
        assert len(ctrl_xml.get_forced_jump_tokens(consume=False)) > 0
        assert len(ctrl_json.get_forced_jump_tokens(consume=False)) > 0

    # Verify LLMatcher accepts real valid XML_ATEM and JSON tool calls and rejects invalid ones
    compiled_xml = grammar_compiler.compile(builtin_only, dialect="xml_atem")
    compiled_json = grammar_compiler.compile(builtin_only, dialect="json")

    valid_xml = (
        "<atem:function_calls>\n"
        '<atem:invoke name="read_file">\n'
        '<atem:parameter name="path">"src/app.py"</atem:parameter>\n'
        '<atem:parameter name="end_line">50</atem:parameter>\n'
        '<atem:parameter name="start_line">1</atem:parameter>\n'
        "</atem:invoke>\n"
        "</atem:function_calls>"
    )
    ok_xml, acc_xml = _feed_text_to_matcher(grammar_compiler, compiled_xml, valid_xml)
    assert ok_xml and acc_xml

    valid_json = (
        "<tool_call>\n"
        '{"name":"edit_file","arguments":{"path":"src/app.py","replacement":"x = 2","target":"x = 1"}}\n'
        "</tool_call>"
    )
    ok_json, acc_json = _feed_text_to_matcher(grammar_compiler, compiled_json, valid_json)
    assert ok_json and acc_json

    invalid_json = (
        "<tool_call>\n"
        '{"name":"nonexistent_tool","arguments":{"path":"a.py"}}\n'
        "</tool_call>"
    )
    ok_bad, _ = _feed_text_to_matcher(grammar_compiler, compiled_json, invalid_json)
    assert not ok_bad


# ---------------------------------------------------------------------------
# 4. Live Speculative Prefetch + Parallel Batch + Causal Mutation Barriers
# ---------------------------------------------------------------------------


def test_live_speculative_prefetch_and_parallel_batch(tmp_path: Path) -> None:
    ws = tmp_path / "pf_ws"
    ws.mkdir()
    (ws / "target.py").write_text("VALUE = 123\n", encoding="utf-8")

    registry = ToolRegistry(ToolPolicy(workspace_root=ws))

    # Add a simulated slow read-only I/O tool to prove real overlap & saved_ms > 0
    slow_calls = 0
    slow_lock = threading.Lock()

    def _slow_lookup(args: dict[str, Any]) -> str:
        nonlocal slow_calls
        with slow_lock:
            slow_calls += 1
        time.sleep(0.08)
        return f"lookup:{args['key']}"

    registry.register(
        ToolSpec(
            name="slow_lookup",
            description="Simulated slow read-only lookup.",
            parameters={
                "type": "object",
                "properties": {"key": {"type": "string"}},
                "required": ["key"],
            },
            handler=_slow_lookup,
            read_only=True,
        )
    )

    prefetcher = SpeculativeToolPrefetcher(root_dir=ws, max_workers=4)
    try:
        registered = registry.register_read_only_with_prefetcher(prefetcher)
        assert "read_file" in registered
        assert "list_dir" in registered
        assert "git_status_diff" in registered
        assert "slow_lookup" in registered
        # Mutating tools MUST NEVER be registered for prefetch
        assert "write_file" not in registered
        assert "edit_file" not in registered
        assert "run_shell" not in registered

        # Simulate mid-stream SSE chunks emitting read-only + mutating calls
        req_id = "req_stream_42"
        ev1 = prefetcher.feed(
            req_id,
            '<atem:function_calls>\n'
            '<atem:invoke name="slow_lookup">\n'
            '<atem:parameter name="key">"alpha"</atem:parameter>\n'
            "</atem:invoke>\n",
        )
        assert len(ev1) == 1 and ev1[0].status == "dispatched"

        ev2 = prefetcher.feed(
            req_id,
            '<atem:invoke name="read_file">\n'
            '<atem:parameter name="path">"target.py"</atem:parameter>\n'
            "</atem:invoke>\n",
        )
        assert len(ev2) == 1 and ev2[0].status == "dispatched"

        # Mutating call mid-stream must be strictly BLOCKED by prefetcher!
        ev3 = prefetcher.feed(
            req_id,
            '<atem:invoke name="write_file">\n'
            '<atem:parameter name="path">"mutated.txt"</atem:parameter>\n'
            '<atem:parameter name="content">"hi"</atem:parameter>\n'
            "</atem:invoke>\n</atem:function_calls>",
        )
        assert len(ev3) == 1 and ev3[0].status == "blocked"
        assert not (ws / "mutated.txt").exists()

        # Simulate remaining LLM tokens streaming while I/O completes concurrently
        time.sleep(0.11)

        batch_calls = [
            _make_call("slow_lookup", {"key": "alpha"}, "c_slow"),
            _make_call("read_file", {"path": "target.py"}, "c_read"),
            _make_call("write_file", {"path": "mutated.txt", "content": "hi"}, "c_write"),
        ]
        t0 = time.perf_counter()
        results = registry.execute_batch(batch_calls, prefetcher=prefetcher, request_id=req_id)
        batch_wall_ms = (time.perf_counter() - t0) * 1000.0

        assert len(results) == 3
        r_slow, r_read, r_write = results

        # Both read-only calls hit speculative prefetch (zero re-execution!)
        assert r_slow.ok and r_slow.output == "lookup:alpha"
        assert r_slow.from_prefetch is True
        assert r_slow.prefetch_hit is True
        assert r_slow.saved_ms >= 40.0
        assert slow_calls == 1  # Executed ONLY once (during prefetch)

        assert r_read.ok and "VALUE = 123" in r_read.output
        assert r_read.from_prefetch is True

        # Mutating tool executed sequentially during execute_batch (never prefetched)
        assert r_write.ok
        assert r_write.from_prefetch is False
        assert (ws / "mutated.txt").read_text(encoding="utf-8") == "hi"

        # Batch returned far faster than the 80ms slow_lookup duration!
        assert batch_wall_ms < 60.0

        # Also verify unquoted XML_ATEM prefetch works seamlessly
        req_id_unq = "req_unquoted_atem"
        prefetcher.feed(
            req_id_unq,
            '<atem:invoke name="slow_lookup"><atem:parameter name="key">gamma</atem:parameter></atem:invoke>',
        )
        time.sleep(0.10)
        unq_res = registry.execute_batch(
            [_make_call("slow_lookup", {"key": "gamma"}, "c_gamma")],
            prefetcher=prefetcher,
            request_id=req_id_unq,
        )[0]
        assert unq_res.ok and unq_res.output == "lookup:gamma"
        assert unq_res.from_prefetch is True
        assert unq_res.saved_ms >= 40.0

        # Also verify automatic request_id resolution when request_id is omitted
        req_id_2 = "req_auto_lookup"
        prefetcher.feed(
            req_id_2,
            '<tool_call>{"name":"slow_lookup","arguments":{"key":"beta"}}</tool_call>',
        )
        time.sleep(0.10)
        auto_res = registry.execute_batch(
            [_make_call("slow_lookup", {"key": "beta"}, "c_beta")],
            prefetcher=prefetcher,
        )[0]
        assert auto_res.ok and auto_res.output == "lookup:beta"
        assert auto_res.from_prefetch is True
        assert auto_res.saved_ms >= 40.0

        # Verify registry stats recorded exact prefetch hits & saved latency
        reg_stats = registry.stats()
        assert reg_stats["prefetch_hits"] >= 4
        assert reg_stats["total_saved_ms"] >= 120.0
    finally:
        prefetcher.shutdown(wait=True)


def test_self_healing_argument_and_unknown_tool_errors(tmp_path: Path) -> None:
    ws = tmp_path / "err_ws"
    ws.mkdir()
    (ws / "sample.py").write_text("x = 1\n", encoding="utf-8")

    registry = ToolRegistry(ToolPolicy(workspace_root=ws))
    batch = [
        _make_call("unknown_magic_tool", {"x": 1}, "e1"),
        _make_call("read_file", {}, "e2"),
        _make_call("read_file", {"path": "sample.py", "extra_bogus": 1}, "e3"),
        _make_call("read_file", {"path": "sample.py", "start_line": True}, "e4"),
        _make_call("read_file", {"path": "sample.py", "start_line": 5, "end_line": 2}, "e5"),
    ]
    results = registry.execute_batch(batch)
    assert all(not r.ok for r in results)
    assert "unknown tool" in (results[0].error or "").lower()
    assert "missing required" in (results[1].error or "").lower()
    assert "unknown argument" in (results[2].error or "").lower()
    assert "integer" in (results[3].error or "").lower()
    assert "end_line" in (results[4].error or "").lower()
    assert registry.stats()["error_count"] == 5


def test_parallel_read_only_and_causal_mutation_barriers(tmp_path: Path) -> None:
    ws = tmp_path / "par_ws"
    ws.mkdir()
    (ws / "state.txt").write_text("v1\n", encoding="utf-8")

    registry = ToolRegistry(ToolPolicy(workspace_root=ws))

    def _sleepy_ro(args: dict[str, Any]) -> str:
        time.sleep(0.08)
        return f"done:{args['tag']}"

    registry.register(
        ToolSpec(
            name="sleepy_ro",
            description="Parallel read-only timing probe.",
            parameters={
                "type": "object",
                "properties": {"tag": {"type": "string"}},
                "required": ["tag"],
            },
            handler=_sleepy_ro,
            read_only=True,
        )
    )

    # 3 independent 80ms read-only calls should execute in parallel (~80-120ms, well below 240ms)
    par_calls = [
        _make_call("sleepy_ro", {"tag": "t1"}, "p1"),
        _make_call("sleepy_ro", {"tag": "t2"}, "p2"),
        _make_call("sleepy_ro", {"tag": "t3"}, "p3"),
    ]
    t0 = time.perf_counter()
    par_res = registry.execute_batch(par_calls)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert [r.output for r in par_res] == ["done:t1", "done:t2", "done:t3"]
    assert elapsed_ms < 200.0, f"Expected parallel execution < 200ms, got {elapsed_ms:.1f}ms"

    # Mixed causal batch: read(v1) -> write(v2) -> read(v2) -> edit(v2->v3) -> read(v3)
    causal_calls = [
        _make_call("read_file", {"path": "state.txt"}, "m1"),
        _make_call("write_file", {"path": "state.txt", "content": "v2\n"}, "m2"),
        _make_call("read_file", {"path": "state.txt"}, "m3"),
        _make_call("edit_file", {"path": "state.txt", "target": "v2", "replacement": "v3"}, "m4"),
        _make_call("read_file", {"path": "state.txt"}, "m5"),
    ]
    causal_res = registry.execute_batch(causal_calls)
    assert all(r.ok for r in causal_res)
    assert "v1" in causal_res[0].output
    assert "v2" in causal_res[2].output
    assert "v3" in causal_res[4].output


# ---------------------------------------------------------------------------
# 5. Real MCP Local Stdio JSON-RPC 2.0 Subprocess End-to-End Test
# ---------------------------------------------------------------------------

_INLINE_MCP_SERVER_PY = r'''
import json
import sys

initialized_seen = False

TOOLS_PAGE_1 = [
    {
        "name": "add_numbers",
        "description": "Add two integers and return the exact sum.",
        "inputSchema": {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                "b": {"type": "integer", "description": "Second addend"},
                "a": {"type": "integer", "description": "First addend"},
            },
            "required": ["b", "a"],
            "examples": [{"a": 2, "b": 3}],
        },
    }
]

TOOLS_PAGE_2 = [
    {
        "name": "format.greeting",
        "description": "Format a greeting in the chosen tone.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tone": {"type": "string", "enum": ["formal", "casual"]},
                "user": {"type": "string"},
            },
            "required": ["user"],
        },
    }
]


def send(obj):
    sys.stdout.write(json.dumps(obj, separators=(",", ":")) + "\n")
    sys.stdout.flush()


for raw_line in sys.stdin:
    line = raw_line.strip()
    if not line:
        continue
    req = json.loads(line)
    method = req.get("method")
    req_id = req.get("id")
    params = req.get("params") or {}

    if method == "initialize":
        send(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": params.get("protocolVersion", "2024-11-05"),
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "inline-test-mcp", "version": "1.0.0"},
                },
            }
        )
    elif method == "notifications/initialized":
        initialized_seen = True
        send(
            {
                "jsonrpc": "2.0",
                "method": "notifications/message",
                "params": {"level": "info", "data": "server-ready"},
            }
        )
    elif method == "tools/list":
        cursor = params.get("cursor")
        if not cursor:
            send({"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS_PAGE_1, "nextCursor": "p2"}})
        else:
            send({"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS_PAGE_2}})
    elif method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        if name == "add_numbers":
            a = int(args["a"])
            b = int(args["b"])
            if a == -999:
                send(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{"type": "text", "text": "sentinel error triggered"}],
                            "isError": True,
                        },
                    }
                )
            else:
                send(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [
                                {
                                    "type": "text",
                                    "text": json.dumps(
                                        {"sum": a + b, "initialized": initialized_seen},
                                        sort_keys=True,
                                    ),
                                }
                            ],
                            "isError": False,
                        },
                    }
                )
        elif name == "format.greeting":
            tone = args.get("tone", "casual")
            user = args["user"]
            greeting = f"Good day, {user}." if tone == "formal" else f"Hey {user}!"
            send(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": greeting}], "isError": False},
                }
            )
        else:
            send(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Unknown tool: {name}"},
                }
            )
    else:
        if req_id is not None:
            send(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            )
'''


def test_real_mcp_stdio_roundtrip_and_grammar_compilation(
    tmp_path: Path,
    grammar_compiler: ToolGrammarCompiler,
) -> None:
    ws = tmp_path / "mcp_ws"
    ws.mkdir()
    server_script = tmp_path / "inline_mcp_server.py"
    server_script.write_text(_INLINE_MCP_SERVER_PY, encoding="utf-8")

    registry = ToolRegistry(ToolPolicy(workspace_root=ws))

    with MCPStdioClient(
        [sys.executable, "-u", str(server_script)],
        server_name="calc",
        cwd=ws,
        timeout_s=10.0,
    ) as client:
        assert client.is_running
        assert client.server_info == {"name": "inline-test-mcp", "version": "1.0.0"}

        # Discover OpenAI schemas (tests pagination across page 1 & page 2 + canonical sorting)
        mcp_openai_tools = client.discover_openai_tools()
        mcp_names = [t["function"]["name"] for t in mcp_openai_tools]
        assert mcp_names == ["mcp_calc_add_numbers", "mcp_calc_format_greeting"]

        # Verify canonical schema cleanup ($schema / examples stripped, properties & required sorted)
        add_params = mcp_openai_tools[0]["function"]["parameters"]
        assert "$schema" not in add_params
        assert "examples" not in add_params
        assert list(add_params["properties"].keys()) == ["a", "b"]
        assert add_params["required"] == ["a", "b"]
        assert add_params["additionalProperties"] is False

        # Register live MCP tools into ToolRegistry (add_numbers marked read-only)
        registered = client.register_into_registry(registry, read_only_tools={"add_numbers"})
        assert registered == ["mcp_calc_add_numbers", "mcp_calc_format_greeting"]

        add_spec = registry.get("mcp_calc_add_numbers")
        greet_spec = registry.get("mcp_calc_format_greeting")
        assert add_spec is not None and add_spec.read_only is True
        assert greet_spec is not None and greet_spec.read_only is False

        # Compile FULL merged tool menu (built-in + discovered MCP tools) in BOTH dialects!
        full_tools = registry.to_openai_tools()
        compiled_xml = grammar_compiler.compile(full_tools, dialect="xml_atem", allow_parallel=True)
        compiled_json = grammar_compiler.compile(full_tools, dialect="json", allow_parallel=True)

        # Verify LLMatcher accepts grammar-constrained MCP tool calls in BOTH dialects
        mcp_xml_call = (
            "<atem:function_calls>\n"
            '<atem:invoke name="mcp_calc_add_numbers">\n'
            '<atem:parameter name="a">19</atem:parameter>\n'
            '<atem:parameter name="b">23</atem:parameter>\n'
            "</atem:invoke>\n"
            "</atem:function_calls>"
        )
        ok_x, acc_x = _feed_text_to_matcher(grammar_compiler, compiled_xml, mcp_xml_call)
        assert ok_x and acc_x

        mcp_json_call = (
            "<tool_call>\n"
            '{"name":"mcp_calc_format_greeting","arguments":{"tone":"formal","user":"Ada"}}\n'
            "</tool_call>"
        )
        ok_j, acc_j = _feed_text_to_matcher(grammar_compiler, compiled_json, mcp_json_call)
        assert ok_j and acc_j

        # Execute real round-trip MCP tool calls through ToolRegistry.execute_batch!
        results = registry.execute_batch(
            [
                _make_call("mcp_calc_add_numbers", {"a": 19, "b": 23}, "mcp_1"),
                _make_call("mcp_calc_format_greeting", {"user": "Ada", "tone": "formal"}, "mcp_2"),
                _make_call("mcp_calc_add_numbers", {"a": -999, "b": 1}, "mcp_err"),
            ]
        )
        assert len(results) == 3

        assert results[0].ok
        payload = json.loads(results[0].output)
        assert payload == {"initialized": True, "sum": 42}

        assert results[1].ok
        assert results[1].output == "Good day, Ada."

        # MCP isError=true surfaces cleanly as ok=False
        assert not results[2].ok
        assert "sentinel error triggered" in (results[2].error or "")

        # Verify read-only MCP tool also works with SpeculativeToolPrefetcher!
        prefetcher = SpeculativeToolPrefetcher(root_dir=ws, max_workers=2)
        try:
            pf_registered = registry.register_read_only_with_prefetcher(prefetcher)
            assert "mcp_calc_add_numbers" in pf_registered
            assert "mcp_calc_format_greeting" not in pf_registered

            events = prefetcher.feed(
                "mcp_req",
                '<tool_call>{"name":"mcp_calc_add_numbers","arguments":{"a":100,"b":23}}</tool_call>',
            )
            assert len(events) == 1 and events[0].status == "dispatched"

            pf_res = registry.execute_batch(
                [_make_call("mcp_calc_add_numbers", {"a": 100, "b": 23}, "mcp_pf")],
                prefetcher=prefetcher,
                request_id="mcp_req",
            )[0]
            assert pf_res.ok
            assert pf_res.from_prefetch is True
            assert json.loads(pf_res.output)["sum"] == 123
        finally:
            prefetcher.shutdown(wait=True)

        # Direct JSON-RPC error raises MCPError cleanly
        with pytest.raises(MCPError):
            client.call_tool("no_such_mcp_tool", {})

    # Context manager exited cleanly
    assert not client.is_running


def test_mcp_stdio_handles_server_crash_cleanly(tmp_path: Path) -> None:
    crash_script = tmp_path / "crash_mcp.py"
    crash_script.write_text(
        "import sys\nsys.stderr.write('boom on startup\\n')\nsys.stderr.flush()\nsys.exit(2)\n",
        encoding="utf-8",
    )
    client = MCPStdioClient(
        [sys.executable, "-u", str(crash_script)],
        server_name="crashy",
        timeout_s=3.0,
    )
    with pytest.raises(MCPError) as exc_info:
        client.start()
    assert "boom on startup" in str(exc_info.value) or "closed stdout" in str(exc_info.value).lower()
    assert not client.is_running


# ---------------------------------------------------------------------------
# 6. Zero-Docker macOS sandbox-exec (Seatbelt) Kernel Sandbox for run_shell
# ---------------------------------------------------------------------------


def test_macos_seatbelt_profile_builder_and_policy_defaults(tmp_path: Path) -> None:
    """Verify ToolPolicy sandbox defaults, as_read_only() propagation, and Seatbelt profile syntax."""
    ws = tmp_path / "sb_ws"
    ws.mkdir()

    default_pol = ToolPolicy(workspace_root=ws)
    assert default_pol.sandbox_shell is False
    assert default_pol.sandbox_allow_network is False
    assert default_pol.sandbox_extra_read_deny == DEFAULT_SANDBOX_READ_DENY_HOME_SUBPATHS
    assert default_pol.sandbox_strict is True

    sb_pol = ToolPolicy(
        workspace_root=ws,
        sandbox_shell=True,
        sandbox_allow_network=True,
        sandbox_extra_read_deny=(".ssh", ".secret_custom"),
        sandbox_strict=True,
    )
    ro_pol = sb_pol.as_read_only()
    assert ro_pol.allow_mutations is False
    assert ro_pol.sandbox_shell is True
    assert ro_pol.sandbox_allow_network is True
    assert ro_pol.sandbox_extra_read_deny == (".ssh", ".secret_custom")
    assert ro_pol.sandbox_strict is True

    profile_no_net = build_macos_seatbelt_profile(
        ws,
        allow_network=False,
        deny_home_subpaths=DEFAULT_SANDBOX_READ_DENY_HOME_SUBPATHS,
    )
    assert "(version 1)" in profile_no_net
    assert "(allow default)" in profile_no_net
    assert "(deny file-write*)" in profile_no_net
    assert f'(subpath "{ws.resolve()}")' in profile_no_net
    assert '(subpath "/tmp")' in profile_no_net
    assert '(subpath "/private/tmp")' in profile_no_net
    assert '(subpath "/private/var/folders")' in profile_no_net
    assert '(literal "/dev/null")' in profile_no_net
    assert "(deny file-read*" in profile_no_net
    home_resolved = Path.home().resolve()
    for secret_sub in (".ssh", ".aws", ".gnupg", ".kube", "Library/Keychains"):
        assert f'(subpath "{home_resolved / secret_sub}")' in profile_no_net
    assert "(deny network-outbound)" in profile_no_net

    profile_with_net = build_macos_seatbelt_profile(ws, allow_network=True)
    assert "(deny network-outbound)" not in profile_with_net

    # Escaping & injection rejection
    quoted_ws = tmp_path / 'weird_"dir"'
    quoted_ws.mkdir()
    escaped_profile = build_macos_seatbelt_profile(quoted_ws)
    assert 'weird_\\"dir\\"' in escaped_profile

    with pytest.raises(ValueError, match="control character"):
        build_macos_seatbelt_profile(ws, deny_home_subpaths=("bad\n(allow default)",))


def test_sandbox_shell_fails_closed_when_seatbelt_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When sandbox_shell=True and Seatbelt is unavailable, run_shell MUST fail closed (never run unsandboxed)."""
    ws = tmp_path / "fail_closed_ws"
    ws.mkdir()
    policy = ToolPolicy(workspace_root=ws, sandbox_shell=True, sandbox_strict=True)
    registry = ToolRegistry(policy)

    # Case 1: Non-macOS platform (Linux/CI)
    monkeypatch.setattr(tools_mod.sys, "platform", "linux")
    res_linux = registry.execute(_make_call("run_shell", {"command": "touch should_not_exist.txt"}))
    assert not res_linux.ok
    assert "sandbox-exec" in (res_linux.error or "").lower()
    assert "sandbox_strict=true" in (res_linux.error or "").lower()
    assert not (ws / "should_not_exist.txt").exists()

    # Case 2: macOS platform but missing /usr/bin/sandbox-exec binary
    monkeypatch.setattr(tools_mod.sys, "platform", "darwin")
    monkeypatch.setattr(tools_mod, "_MACOS_SANDBOX_EXEC_BIN", "/nonexistent/sandbox-exec")
    res_missing = registry.execute(_make_call("run_shell", {"command": "touch should_not_exist2.txt"}))
    assert not res_missing.ok
    assert "sandbox-exec" in (res_missing.error or "").lower()
    assert not (ws / "should_not_exist2.txt").exists()


@pytest.mark.skipif(
    sys.platform != "darwin" or not Path("/usr/bin/sandbox-exec").exists(),
    reason="Live macOS Seatbelt kernel sandbox test requires Darwin /usr/bin/sandbox-exec",
)
def test_live_macos_seatbelt_sandbox_enforces_workspace_secrets_and_network() -> None:
    """LIVE macOS Seatbelt test: allows workspace writes, kernel-blocks out-of-workspace writes, secrets & network."""
    home = Path.home().resolve()
    if str(home).startswith(("/tmp", "/private/tmp")):
        pytest.skip("HOME is inside /tmp where macOS Seatbelt permits temporary writes")
    # Create an isolated workspace and an out-of-workspace sibling directory directly under $HOME
    # (outside /tmp and /private/var/folders) plus a synthetic secret directory under $HOME.
    sandbox_test_root = Path(tempfile.mkdtemp(prefix=".sg_seatbelt_test_", dir=str(home)))
    try:
        ws = sandbox_test_root / "workspace"
        outside_dir = sandbox_test_root / "outside"
        secret_rel = f"{sandbox_test_root.name}/synthetic_secrets"
        secret_dir = home / secret_rel
        ws.mkdir()
        outside_dir.mkdir()
        secret_dir.mkdir()

        protected_outside = outside_dir / "protected.txt"
        protected_outside.write_text("DO_NOT_DELETE\n", encoding="utf-8")
        secret_file = secret_dir / "id_rsa_fake"
        secret_file.write_text("SUPER_SECRET_PRIVATE_KEY_TOKEN_98765\n", encoding="utf-8")

        policy = ToolPolicy(
            workspace_root=ws,
            sandbox_shell=True,
            sandbox_allow_network=False,
            sandbox_extra_read_deny=(*DEFAULT_SANDBOX_READ_DENY_HOME_SUBPATHS, secret_rel),
            shell_timeout_s=10.0,
        )
        registry = ToolRegistry(policy)

        # 1. Normal commands inside workspace_root MUST SUCCEED (exit 0, ok.txt created inside workspace)!
        res_write = registry.execute(
            _make_call(
                "run_shell",
                {"command": f'{sys.executable} -c "open(\'ok.txt\', \'w\').write(\'hi\')" && ls'},
            )
        )
        assert res_write.ok, f"Expected workspace write to succeed: {res_write.error}\n{res_write.output}"
        assert "exit_code: 0" in res_write.output
        assert "ok.txt" in res_write.output
        assert (ws / "ok.txt").read_text(encoding="utf-8") == "hi"

        # 2. Writing OR deleting outside workspace_root MUST BE KERNEL-DENIED (Operation not permitted)!
        escaped_path = outside_dir / "escaped.txt"
        res_escape_write = registry.execute(
            _make_call("run_shell", {"command": f'touch "{escaped_path}"'})
        )
        assert not res_escape_write.ok
        assert "operation not permitted" in res_escape_write.output.lower()
        assert not escaped_path.exists()

        res_escape_rm = registry.execute(
            _make_call("run_shell", {"command": f'rm "{protected_outside}"'})
        )
        assert not res_escape_rm.ok
        assert "operation not permitted" in res_escape_rm.output.lower()
        assert protected_outside.exists()
        assert protected_outside.read_text(encoding="utf-8") == "DO_NOT_DELETE\n"

        # 3. Reading denied secret subpath under $HOME MUST BE KERNEL-DENIED (Operation not permitted)!
        res_secret = registry.execute(
            _make_call("run_shell", {"command": f'cat "{secret_file}"'})
        )
        assert not res_secret.ok
        assert "operation not permitted" in res_secret.output.lower()
        assert "SUPER_SECRET_PRIVATE_KEY_TOKEN_98765" not in res_secret.output

        # Also test real ~/.ssh if it exists on the host MacBook (read-only probe; never modifies ~/.ssh!)
        host_ssh = home / ".ssh"
        if host_ssh.exists():
            res_ssh = registry.execute(_make_call("run_shell", {"command": f'ls -la "{host_ssh}"'}))
            assert not res_ssh.ok
            assert "operation not permitted" in res_ssh.output.lower()

        # 4. Outbound network MUST BE KERNEL-DENIED when sandbox_allow_network=False!
        net_probe = (
            f"{sys.executable} -c \""
            "import socket; s = socket.socket(); s.settimeout(1.0); s.connect(('127.0.0.1', 1))"
            "\""
        )
        res_net = registry.execute(_make_call("run_shell", {"command": net_probe}))
        assert not res_net.ok
        assert (
            "operation not permitted" in res_net.output.lower()
            or "permissionerror" in res_net.output.lower()
        )

        # 5. Timeout termination still works cleanly under sandbox-exec!
        t0 = time.perf_counter()
        res_to = registry.execute(_make_call("run_shell", {"command": "sleep 10", "timeout_s": 0.25}))
        elapsed = time.perf_counter() - t0
        assert not res_to.ok
        assert "timed out" in (res_to.error or "").lower()
        assert elapsed < 3.0
    finally:
        shutil.rmtree(sandbox_test_root, ignore_errors=True)
