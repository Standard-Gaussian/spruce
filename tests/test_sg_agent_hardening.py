"""Pure-CPU hardening tests for production SGAgent & ToolRegistry.

Covers (strictly 100% CPU, zero GPU / zero MLX model loading, < 5s total):
1. Direct in-process ``completion_fn`` hook on ``SGAgent``:
   - Sync callable returning OpenAI-style dicts.
   - Async callable returning duck-typed ``ModelResponse`` / flat ``ToolCall`` dataclasses
     (including ``parse_valid=False`` + repairable ``raw_arguments`` and unrepairable empty args).
   - Minimal-signature callables and ``spawn_read_only_subagents`` with zero HTTP/ASGI spin-up.
2. Deterministic, zero-``eval()`` ``repair_tool_call_json`` & ``_salvage_inline_tool_calls``:
   - Trailing commas (without corrupting commas inside strings), Python ``True``/``False``/``None``,
     single-quoted dicts, markdown ```` ```json ```` fences, raw newlines in strings, double-encoded
     JSON, Qwen ``<tool_call>{...}</tool_call>``, Gemma-4 ``<|tool_call>call:fn{...}<tool_call|>``
     (both bare keys and ``<|"|>`` string quotes), XML ATEM ``<atem:invoke>``.
   - Strict rejection of unsafe code-injection and non-dict payloads.
   - Accurate ``repaired_tool_calls`` telemetry on ``TurnTelemetry`` and ``AgentRunResult``.
3. Append-only read-only duplicate tool deduplication (``deduplicate_readonly_tools``):
   - Repeated identical ``read_file`` returns crisp 1-line cached pointer without re-executing.
   - Any successful mutating tool (``write_file`` / ``edit_file``) invalidates the cache so
     subsequent reads execute fresh (including causal barriers within the same turn).
   - Failed read-only calls are never cached; ``deduplicate_readonly_tools=False`` disables dedup.
4. Smart recovery pacing:
   - Missing-path recovery hint (once per unique missing path — never spammed).
   - End-to-end fault-recovery simulation (missing path -> broad glob -> read -> write -> pass).
   - Turn-budget cue at ``remaining_turns <= 2`` when still issuing read-only calls.
   - Consecutive discovery-loop guard at ``consecutive_discovery_turns >= 3``.
5. Strict append-only prefix invariant (``messages[:k]`` never mutated across turns).
6. Unsaved-file final-turn self-check (``_prompt_requests_file_output``, ``enforce_requested_file_writes``),
   stray closing tool-call tag stripping, general-purpose system prompt, and non-mutating planning
   turn effort baseline.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from sg_infer.harness.agent_loop import (
    _SHELL_QUOTING_HINT,
    _TRUNCATED_TOOL_CALL_RECOVERY_MESSAGE,
    _UNSAVED_FILE_NUDGE_MESSAGE,
    DEFAULT_AGENT_SYSTEM_PROMPT,
    SGAgent,
    _build_unsaved_file_nudge_message,
    _extract_requested_output_files,
    _has_truncated_tool_call,
    _prompt_requests_file_output,
    _salvage_inline_tool_calls,
    _should_nudge_unsaved_file,
    _should_recover_truncated_tool_call,
    _strip_stray_tool_call_artifacts,
    repair_tool_call_json,
)
from sg_infer.harness.tools import (
    ToolPolicy,
    ToolRegistry,
    ToolSpec,
)
from sg_infer.harness.tools import repair_tool_call_json as tools_repair_tool_call_json
from sg_infer.types import ToolCallResult

# ---------------------------------------------------------------------------
# Duck-Typed sg_eval-Compatible Response Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class _MockToolCall:
    id: str = ""
    name: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)
    raw_arguments: str = ""
    parse_valid: bool = True


@dataclass
class _MockModelResponse:
    text: str = ""
    thinking_text: str = ""
    tool_calls: list[_MockToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    cached_prefix_tokens: int = 0
    completion_tokens: int = 0
    ttft_ms: float = 0.0
    total_ms: float = 0.0
    decode_tok_s: float = 0.0
    finish_reason: str = "stop"


# ---------------------------------------------------------------------------
# 1. Direct In-Process completion_fn Hook (Sync, Async, Dict, Duck-Typed)
# ---------------------------------------------------------------------------


def test_completion_fn_sync_dict_and_kwargs_contract(tmp_path: Path) -> None:
    """Verify sync dict completion_fn receives all expected kwargs and runs with zero HTTP."""
    sample = tmp_path / "notes.txt"
    sample.write_text("ALPHA=100\nBETA=200\n", encoding="utf-8")

    seen_calls: list[dict[str, Any]] = []

    def sync_completion_fn(
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        max_tokens: int,
        temperature: float,
        reasoning_effort: str,
        turn_index: int,
    ) -> dict[str, Any]:
        seen_calls.append(
            {
                "messages": messages,
                "tools": tools,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "reasoning_effort": reasoning_effort,
                "turn_index": turn_index,
            }
        )
        if turn_index == 1:
            return {
                "content": "",
                "reasoning_content": "Reading notes.txt first.",
                "tool_calls": [
                    {
                        "id": "call_sync_1",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": json.dumps({"path": "notes.txt"}),
                        },
                    }
                ],
                "prompt_tokens": 300,
                "cached_tokens": 0,
                "completion_tokens": 24,
                "ttft_ms": 12.5,
                "total_ms": 38.0,
                "decode_tok_s": 110.0,
                "finish_reason": "tool_calls",
            }
        return {
            "content": "ALPHA is 100 and BETA is 200.",
            "reasoning_content": "Done.",
            "tool_calls": [],
            "prompt_tokens": 420,
            "cached_prefix_tokens": 360,
            "completion_tokens": 18,
            "ttft_ms": 9.0,
            "total_ms": 25.0,
            "decode_tok_s": 125.0,
            "finish_reason": "stop",
        }

    registry = ToolRegistry(ToolPolicy(workspace_root=tmp_path))

    async def _run() -> Any:
        async with SGAgent(
            completion_fn=sync_completion_fn,
            model="qwen3-4b-local",
            tool_registry=registry,
            workspace_root=tmp_path,
            max_tokens=512,
            temperature=0.1,
            max_turns=6,
        ) as agent:
            assert agent.fetch_server_telemetry is False
            return await agent.run("Read notes.txt and summarize constants.")

    result = asyncio.run(_run())

    assert result.success is True
    assert result.stop_reason == "completed"
    assert "ALPHA is 100" in result.final_answer
    assert len(result.turns) == 2
    assert len(seen_calls) == 2

    # Verify full kwargs contract on Turn 1 & Turn 2
    assert seen_calls[0]["turn_index"] == 1
    assert seen_calls[0]["max_tokens"] == 512
    assert seen_calls[0]["temperature"] == pytest.approx(0.1)
    assert seen_calls[0]["reasoning_effort"] == "low"
    assert isinstance(seen_calls[0]["tools"], list) and len(seen_calls[0]["tools"]) >= 6
    assert seen_calls[1]["turn_index"] == 2

    # Verify telemetry aggregation from completion_fn
    assert result.total_prompt_tokens == 720
    assert result.total_completion_tokens == 42
    assert result.total_cached_tokens == 360
    assert result.turns[0].ttft_ms == pytest.approx(12.5)
    assert result.turns[1].prefix_hit_rate == pytest.approx(360 / 420, rel=1e-3)
    assert result.turns[0].reasoning_content == "Reading notes.txt first."
    assert result.server_telemetry is None


def test_completion_fn_async_duck_typed_model_response_and_flat_tool_calls(tmp_path: Path) -> None:
    """Verify async completion_fn returning duck-typed ModelResponse & flat ToolCall objects."""
    data_file = tmp_path / "metrics.json"
    data_file.write_text('{"score": 99}\n', encoding="utf-8")

    observed_efforts: list[str] = []

    async def async_completion_fn(
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        max_tokens: int,
        temperature: float,
        reasoning_effort: str,
        turn_index: int,
    ) -> _MockModelResponse:
        del messages, tools, max_tokens, temperature
        observed_efforts.append(reasoning_effort)
        await asyncio.sleep(0)

        if turn_index == 1:
            # Flat ToolCall with parse_valid=False but repairable trailing-comma raw_arguments!
            return _MockModelResponse(
                text="",
                thinking_text="Fetching metrics.json.",
                tool_calls=[
                    _MockToolCall(
                        id="flat_1",
                        name="read_file",
                        arguments={},
                        raw_arguments='{"path": "metrics.json",}',
                        parse_valid=False,
                    )
                ],
                prompt_tokens=200,
                cached_prefix_tokens=0,
                completion_tokens=20,
                ttft_ms=8.0,
                total_ms=22.0,
                decode_tok_s=95.0,
                finish_reason="tool_calls",
            )
        if turn_index == 2:
            # Flat ToolCall with parse_valid=False and empty raw_arguments -> clean parse error!
            return _MockModelResponse(
                text="",
                tool_calls=[
                    _MockToolCall(
                        id="flat_bad",
                        name="read_file",
                        arguments={},
                        raw_arguments="",
                        parse_valid=False,
                    )
                ],
                prompt_tokens=260,
                cached_prefix_tokens=190,
                completion_tokens=10,
                ttft_ms=6.0,
                total_ms=15.0,
                decode_tok_s=90.0,
                finish_reason="tool_calls",
            )
        return _MockModelResponse(
            text="The score in metrics.json is 99.",
            thinking_text="Recovered and answering.",
            tool_calls=[],
            prompt_tokens=320,
            cached_prefix_tokens=250,
            completion_tokens=12,
            ttft_ms=5.0,
            total_ms=14.0,
            decode_tok_s=105.0,
            finish_reason="stop",
        )

    registry = ToolRegistry(ToolPolicy(workspace_root=tmp_path))

    async def _run() -> Any:
        async with SGAgent(
            completion_fn=async_completion_fn,
            tool_registry=registry,
            workspace_root=tmp_path,
            max_turns=6,
        ) as agent:
            return await agent.run("Inspect metrics.json and report score.")

    result = asyncio.run(_run())

    assert result.success is True
    assert "99" in result.final_answer
    assert len(result.turns) == 3

    # Turn 1 repaired the trailing comma and executed cleanly!
    assert result.turns[0].tool_errors == 0
    assert result.turns[0].repaired_tool_calls == 1
    assert result.turns[0].tool_records[0].repaired_args is True
    assert '"score": 99' in result.turns[0].tool_records[0].output
    assert result.repaired_tool_calls == 1

    # Turn 2 saw parse_valid=False with empty args -> clean error + Turn 3 escalated to high!
    assert result.turns[1].tool_errors == 1
    assert result.turns[1].tool_records[0].is_error is True
    assert "Malformed JSON" in (result.turns[1].tool_records[0].error or "")
    assert observed_efforts[2] == "high"


def test_completion_fn_minimal_signature_and_subagents(tmp_path: Path) -> None:
    """Verify completion_fn supports minimal parameter lists and read-only subagent forking."""
    (tmp_path / "a.txt").write_text("file_a_ok\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("file_b_ok\n", encoding="utf-8")

    def minimal_fn(messages: list[dict[str, Any]], tools: Any) -> dict[str, Any]:
        del tools
        last = messages[-1]
        if last["role"] == "tool":
            return {"text": f"Summary: {last['content'].splitlines()[-1]}"}
        content = str(last["content"])
        if "a.txt" in content:
            return {"tool_calls": [{"name": "read_file", "arguments": {"path": "a.txt"}}]}
        if "b.txt" in content:
            return {"tool_calls": [{"name": "read_file", "arguments": {"path": "b.txt"}}]}
        return {"text": "Parent ready."}

    registry = ToolRegistry(ToolPolicy(workspace_root=tmp_path))

    async def _run() -> tuple[Any, list[Any]]:
        async with SGAgent(
            completion_fn=minimal_fn,
            tool_registry=registry,
            workspace_root=tmp_path,
        ) as parent:
            parent_res = await parent.run("Warm up.")
            sub_res = await parent.spawn_read_only_subagents(
                ["Inspect a.txt", "Inspect b.txt"],
                max_concurrency=2,
            )
            return parent_res, sub_res

    parent_res, sub_res = asyncio.run(_run())
    assert parent_res.success is True
    assert len(sub_res) == 2
    assert "file_a_ok" in sub_res[0].final_answer
    assert "file_b_ok" in sub_res[1].final_answer


# ---------------------------------------------------------------------------
# 2. repair_tool_call_json & _salvage_inline_tool_calls
# ---------------------------------------------------------------------------


def test_repair_tool_call_json_valid_and_repaired_formats() -> None:
    """Verify deterministic repair across all common local-model malformed JSON patterns."""
    assert repair_tool_call_json is tools_repair_tool_call_json

    # 1. Already-valid JSON -> was_repaired=False
    obj, rep = repair_tool_call_json('{"path": "src/app.py", "start_line": 1}')
    assert obj == {"path": "src/app.py", "start_line": 1}
    assert rep is False

    # 2. Trailing commas (outer & nested), while preserving commas inside string values!
    obj, rep = repair_tool_call_json(
        '{"path": "a.py", "items": [1, 2,], "content": "x = [1, 2,]",}'
    )
    assert obj == {"path": "a.py", "items": [1, 2], "content": "x = [1, 2,]"}
    assert rep is True

    # 3. Python True / False / None literals (without mutating string contents)
    obj, rep = repair_tool_call_json(
        '{"path": "a.py", "overwrite": True, "dry_run": False, "end_line": None, '
        '"note": "True False None"}'
    )
    assert obj == {
        "path": "a.py",
        "overwrite": True,
        "dry_run": False,
        "end_line": None,
        "note": "True False None",
    }
    assert rep is True

    # 4. Single-quoted keys and strings (including mixed JSON literals + trailing comma)
    obj, rep = repair_tool_call_json(
        "{'path': 'src/main.py', 'start_line': 5, 'overwrite': True, 'opt': null, 'delta': -3,}"
    )
    assert obj == {
        "path": "src/main.py",
        "start_line": 5,
        "overwrite": True,
        "opt": None,
        "delta": -3,
    }
    assert rep is True

    # 5. Markdown fenced JSON
    obj, rep = repair_tool_call_json('```json\n{"path": "README.md", "start_line": 1,}\n```')
    assert obj == {"path": "README.md", "start_line": 1}
    assert rep is True

    # 6. Raw unescaped newline inside double-quoted string
    obj, rep = repair_tool_call_json('{"path": "a.py", "content": "line1\nline2"}')
    assert obj == {"path": "a.py", "content": "line1\nline2"}
    assert rep is True

    # 7. Double-encoded JSON string
    obj, rep = repair_tool_call_json('"{\\"path\\": \\"nested.py\\"}"')
    assert obj == {"path": "nested.py"}
    assert rep is True

    # 8. Qwen <tool_call>{...}</tool_call> wrapper (with malformed trailing comma inside)
    obj, rep = repair_tool_call_json(
        '<tool_call>\n{"name": "read_file", "arguments": {"path": "qwen.py",}}\n</tool_call>'
    )
    assert obj == {"name": "read_file", "arguments": {"path": "qwen.py"}}
    assert rep is True

    # 9. Gemma-4 <|tool_call>call:fn{...}<tool_call|> (bare keys & <|"|> string quotes)
    obj, rep = repair_tool_call_json(
        '<|tool_call>call:read_file{path:"src/gemma.py",start_line:10,end_line:40}<tool_call|>'
    )
    assert obj == {
        "name": "read_file",
        "arguments": {"path": "src/gemma.py", "start_line": 10, "end_line": 40},
    }
    assert rep is True

    obj, rep = repair_tool_call_json(
        '<|tool_call>call:write_file{path:<|"|>out.py<|"|>,content:<|"|>x = "ok"\ny = 2<|"|>,overwrite:true}<tool_call|>'
    )
    assert obj == {
        "name": "write_file",
        "arguments": {"path": "out.py", "content": 'x = "ok"\ny = 2', "overwrite": True},
    }
    assert rep is True

    # 10. Gemma-4 <|"|> string containing colons, braces, and nested quotes
    obj, rep = repair_tool_call_json(
        '<|tool_call>call:write_file{path:<|"|>cfg.py<|"|>,content:<|"|>CFG = {"k": 1, "v": [1, 2,]}<|"|>}<tool_call|>'
    )
    assert obj == {
        "name": "write_file",
        "arguments": {"path": "cfg.py", "content": 'CFG = {"k": 1, "v": [1, 2,]}'},
    }
    assert rep is True


def test_salvage_stop_token_stripped_inline_tool_calls() -> None:
    """Verify stop-token-stripped trailing <tool_call> and Gemma-4 <|tool_call> blocks salvage cleanly."""
    qwen_unclosed = 'Inspecting file:\n<tool_call>{"name": "read_file", "arguments": {"path": "a.py",}}'
    salvaged_q = _salvage_inline_tool_calls(qwen_unclosed, turn_index=1)
    assert len(salvaged_q) == 1
    assert salvaged_q[0]["function"]["name"] == "read_file"
    assert json.loads(salvaged_q[0]["function"]["arguments"]) == {"path": "a.py"}

    gemma_unclosed = 'Thinking...\n<|tool_call>call:read_file{path:<|"|>b.py<|"|>,start_line:2}'
    salvaged_g = _salvage_inline_tool_calls(gemma_unclosed, turn_index=2)
    assert len(salvaged_g) == 1
    assert salvaged_g[0]["function"]["name"] == "read_file"
    assert json.loads(salvaged_g[0]["function"]["arguments"]) == {"path": "b.py", "start_line": 2}


@pytest.mark.parametrize(
    "bad_payload",
    [
        "",
        "   ",
        "[1, 2, 3]",
        '"just a string"',
        "42",
        "true",
        "null",
        '__import__("os").system("echo pwned")',
        '{"path": __import__("os").system("echo pwned")}',
        '{"path": open("/etc/passwd").read()}',
        '{"x": (lambda: 1)()}',
        '{"x": 1 + 2}',
        '{1: "non_string_key"}',
        '{"bad_set": {1, 2, 3}}',
        '{"bad_bytes": b"hello"}',
        '{"path": bad_json}',
        "{bad json}",
        '<tool_call>{"name": "read_file", "arguments": {bad json}}</tool_call>',
        "<|tool_call>call:read_file{bad json}<tool_call|>",
    ],
)
def test_repair_tool_call_json_rejects_unsafe_and_non_dict_payloads(bad_payload: str) -> None:
    """Strictly reject code execution, non-dict JSON, and genuinely malformed payloads."""
    obj, rep = repair_tool_call_json(bad_payload)
    assert obj is None
    assert rep is False


def test_salvage_inline_tool_calls_and_agent_turn1_execution(tmp_path: Path) -> None:
    """Verify leaked Qwen, Gemma-4, and XML_ATEM tool blocks execute cleanly on Turn 1."""
    f_qwen = tmp_path / "qwen.txt"
    f_gemma = tmp_path / "gemma.txt"
    f_atem = tmp_path / "atem.txt"
    f_qwen.write_text("QWEN_OK\n", encoding="utf-8")
    f_gemma.write_text("GEMMA_OK\n", encoding="utf-8")
    f_atem.write_text("ATEM_OK\n", encoding="utf-8")

    # Direct unit test of _salvage_inline_tool_calls across mixed dialects
    mixed = (
        'Let me inspect all three files.\n'
        '<tool_call>{"name": "read_file", "arguments": {"path": "qwen.txt",}}</tool_call>\n'
        '<|tool_call>call:read_file{path:<|"|>gemma.txt<|"|>,start_line:1}<tool_call|>\n'
        '<atem:invoke name="read_file"><atem:parameter name="path">atem.txt</atem:parameter></atem:invoke>'
    )
    salvaged = _salvage_inline_tool_calls(mixed, turn_index=1)
    assert len(salvaged) == 3
    assert [json.loads(c["function"]["arguments"])["path"] for c in salvaged] == [
        "qwen.txt",
        "gemma.txt",
        "atem.txt",
    ]

    # End-to-end SGAgent execution via completion_fn leaking raw Gemma-4 + Qwen blocks in content
    def leaky_completion_fn(
        *,
        messages: list[dict[str, Any]],
        tools: Any,
        max_tokens: int,
        temperature: float,
        reasoning_effort: str,
        turn_index: int,
    ) -> dict[str, Any]:
        del messages, tools, max_tokens, temperature, reasoning_effort
        if turn_index == 1:
            return {"content": mixed, "tool_calls": [], "prompt_tokens": 120, "completion_tokens": 45}
        return {"content": "Verified QWEN_OK, GEMMA_OK, and ATEM_OK.", "tool_calls": []}

    registry = ToolRegistry(ToolPolicy(workspace_root=tmp_path))

    # Also verify ToolRegistry directly repairs string arguments on ToolCallResult
    reg_repaired = registry.execute(
        ToolCallResult(id="reg_1", name="read_file", arguments="{'path': 'qwen.txt',}")  # type: ignore[arg-type]
    )
    assert reg_repaired.ok and "QWEN_OK" in reg_repaired.output

    async def _run() -> Any:
        async with SGAgent(
            completion_fn=leaky_completion_fn,
            tool_registry=registry,
            workspace_root=tmp_path,
            max_turns=4,
        ) as agent:
            return await agent.run("Read all three files.")

    res = asyncio.run(_run())
    assert res.success is True
    assert len(res.turns) == 2
    assert res.turns[0].tool_calls_executed == 3
    assert res.turns[0].tool_errors == 0
    assert res.turns[0].repaired_tool_calls == 3
    assert res.repaired_tool_calls == 3
    outputs = " ".join(r.output for r in res.turns[0].tool_records)
    assert "QWEN_OK" in outputs and "GEMMA_OK" in outputs and "ATEM_OK" in outputs


# ---------------------------------------------------------------------------
# 3. Read-Only Deduplication & Mutation Invalidation
# ---------------------------------------------------------------------------


def test_readonly_deduplication_and_mutation_invalidation(tmp_path: Path) -> None:
    """Identical read_file on Turn 2 returns short cached pointer; write/edit on Turn 3 resets it."""
    big_file = tmp_path / "large.py"
    initial_body = "\n".join(f"VAR_{i} = {i}  # padding text for realistic multi-KB read" for i in range(120))
    big_file.write_text(initial_body + "\n", encoding="utf-8")

    read_exec_count = {"n": 0}
    registry = ToolRegistry(ToolPolicy(workspace_root=tmp_path))
    orig_read_spec = registry.get("read_file")
    assert orig_read_spec is not None

    def counting_read(args: dict[str, Any]) -> Any:
        read_exec_count["n"] += 1
        return orig_read_spec.handler(args)

    registry.register(
        ToolSpec(
            name="read_file",
            description=orig_read_spec.description,
            parameters=orig_read_spec.parameters,
            handler=counting_read,
            read_only=True,
        ),
        overwrite=True,
    )

    def completion_fn(
        *,
        messages: list[dict[str, Any]],
        tools: Any,
        max_tokens: int,
        temperature: float,
        reasoning_effort: str,
        turn_index: int,
    ) -> dict[str, Any]:
        del messages, tools, max_tokens, temperature, reasoning_effort
        if turn_index == 1:
            return {"tool_calls": [{"name": "read_file", "arguments": {"path": "large.py"}}]}
        if turn_index == 2:
            # Exact duplicate read_file without any intervening edits -> MUST deduplicate!
            return {"tool_calls": [{"name": "read_file", "arguments": {"path": "large.py"}}]}
        if turn_index == 3:
            # Mutating edit_file succeeds -> MUST clear read-only dedup cache!
            return {
                "tool_calls": [
                    {
                        "name": "edit_file",
                        "arguments": {
                            "path": "large.py",
                            "target": "VAR_0 = 0",
                            "replacement": "VAR_0 = 9999",
                        },
                    }
                ]
            }
        if turn_index == 4:
            # Re-read after mutation -> MUST execute fresh and see VAR_0 = 9999!
            return {"tool_calls": [{"name": "read_file", "arguments": {"path": "large.py"}}]}
        if turn_index == 5:
            # Repeat again with no edits since Turn 4 -> MUST point to turn 4!
            return {"tool_calls": [{"name": "read_file", "arguments": {"path": "large.py"}}]}
        return {"content": "Updated VAR_0 to 9999 and verified."}

    async def _run() -> Any:
        async with SGAgent(
            completion_fn=completion_fn,
            tool_registry=registry,
            workspace_root=tmp_path,
            deduplicate_readonly_tools=True,
            max_turns=8,
        ) as agent:
            return await agent.run("Inspect and update large.py.")

    res = asyncio.run(_run())
    assert res.success is True
    assert len(res.turns) == 6

    # Physical read_file ran ONLY twice (Turn 1 & Turn 4), NOT 4 times!
    assert read_exec_count["n"] == 2
    assert res.deduplicated_readonly_calls == 2
    assert res.to_dict()["deduplicated_readonly_calls"] == 2

    # Turn 1: fresh multi-KB output
    t1_out = res.turns[0].tool_records[0].output
    assert "VAR_0 = 0" in t1_out
    assert len(t1_out) > 2000
    assert res.turns[0].deduplicated_readonly_calls == 0

    # Turn 2: crisp 1-line cached pointer referencing turn 1!
    t2_rec = res.turns[1].tool_records[0]
    assert t2_rec.deduplicated is True
    assert t2_rec.output == (
        "[Cached from turn 1 — unchanged since no edits occurred. "
        "Use the earlier output above and proceed directly to your next action.]"
    )
    assert len(t2_rec.output) < 200
    assert res.turns[1].deduplicated_readonly_calls == 1

    # Turn 4: fresh read after Turn 3 edit sees VAR_0 = 9999!
    t4_rec = res.turns[3].tool_records[0]
    assert t4_rec.deduplicated is False
    assert "VAR_0 = 9999" in t4_rec.output

    # Turn 5: deduplicated referencing turn 4!
    t5_rec = res.turns[4].tool_records[0]
    assert t5_rec.deduplicated is True
    assert t5_rec.output == (
        "[Cached from turn 4 — unchanged since no edits occurred. "
        "Use the earlier output above and proceed directly to your next action.]"
    )

    # Also verify deduplicate_readonly_tools=False executes every read fresh
    read_exec_count["n"] = 0

    def repeat_fn(turn_index: int, **_: Any) -> dict[str, Any]:
        if turn_index in (1, 2):
            return {"tool_calls": [{"name": "read_file", "arguments": {"path": "large.py"}}]}
        return {"content": "Done."}

    async def _run_no_dedup() -> Any:
        async with SGAgent(
            completion_fn=repeat_fn,
            tool_registry=registry,
            workspace_root=tmp_path,
            deduplicate_readonly_tools=False,
            max_turns=5,
        ) as agent:
            return await agent.run("Read twice without dedup.")

    res_no_dedup = asyncio.run(_run_no_dedup())
    assert read_exec_count["n"] == 2
    assert res_no_dedup.deduplicated_readonly_calls == 0


def test_readonly_dedup_skips_failed_calls_and_respects_same_turn_mutation_barrier(
    tmp_path: Path,
) -> None:
    """Failed reads are never cached, and [write_file, read_file] in one turn invalidates cache mid-turn."""
    target = tmp_path / "state.txt"
    target.write_text("v1\n", encoding="utf-8")

    attempts = {"transient": 0}

    def flaky_read(args: dict[str, Any]) -> dict[str, Any]:
        path = str(args["path"])
        if path == "flaky.txt":
            attempts["transient"] += 1
            if attempts["transient"] == 1:
                return {"ok": False, "error": "TRANSIENT_IO_ERROR"}
            return {"ok": True, "content": "RECOVERED_FLAKY"}
        return {"ok": True, "content": (tmp_path / path).read_text(encoding="utf-8")}

    def write_file(args: dict[str, Any]) -> dict[str, Any]:
        (tmp_path / str(args["path"])).write_text(str(args["content"]), encoding="utf-8")
        return {"ok": True}

    def completion_fn(turn_index: int, **_: Any) -> dict[str, Any]:
        if turn_index == 1:
            return {
                "tool_calls": [
                    {"name": "read_file", "arguments": {"path": "flaky.txt"}},
                    {"name": "read_file", "arguments": {"path": "state.txt"}},
                ]
            }
        if turn_index == 2:
            # flaky.txt failed on Turn 1 -> MUST retry fresh;
            # write_file("state.txt", "v2") -> invalidates state.txt cache mid-turn -> read_file sees v2!
            return {
                "tool_calls": [
                    {"name": "read_file", "arguments": {"path": "flaky.txt"}},
                    {"name": "write_file", "arguments": {"path": "state.txt", "content": "v2\n"}},
                    {"name": "read_file", "arguments": {"path": "state.txt"}},
                ]
            }
        return {"content": "All verified."}

    async def _run() -> Any:
        async with SGAgent(
            completion_fn=completion_fn,
            executors={"read_file": flaky_read, "write_file": write_file},
            workspace_root=tmp_path,
            max_turns=5,
        ) as agent:
            return await agent.run("Test transient retry and same-turn barrier.")

    res = asyncio.run(_run())
    assert res.success is True
    assert attempts["transient"] == 2
    assert "RECOVERED_FLAKY" in res.turns[1].tool_records[0].output
    assert res.turns[1].tool_records[2].deduplicated is False
    assert "v2" in res.turns[1].tool_records[2].output


# ---------------------------------------------------------------------------
# 4. Fault Recovery, Turn-Budget Warning, Discovery Guard & Prefix Invariant
# ---------------------------------------------------------------------------


def test_fault_recovery_missing_path_hint_once_per_path_and_strict_prefix_invariant(
    tmp_path: Path,
) -> None:
    """Verify missing-path hint fires once per unique path, recovers via glob->read->write, and preserves append-only prefix."""
    nested_dir = tmp_path / "archive" / "2026"
    nested_dir.mkdir(parents=True)
    secret_file = nested_dir / "ledger.txt"
    secret_file.write_text("TOTAL=4250\n", encoding="utf-8")

    captured_prefixes: list[list[dict[str, Any]]] = []
    hint_text = (
        "[Hint: Path not found. Run a single broad glob_files(pattern='**/*') if needed, "
        "then immediately read the matched file and complete the task.]"
    )

    def completion_fn(
        *,
        messages: list[dict[str, Any]],
        turn_index: int,
        **_: Any,
    ) -> dict[str, Any]:
        captured_prefixes.append(messages)
        if turn_index == 1:
            # Missing path #1 -> should receive hint!
            return {"tool_calls": [{"name": "read_file", "arguments": {"path": "ledger.txt"}}]}
        if turn_index == 2:
            # Repeat SAME missing path #1 -> MUST NOT spam hint again!
            return {"tool_calls": [{"name": "read_file", "arguments": {"path": "ledger.txt"}}]}
        if turn_index == 3:
            # Single broad glob finds archive/2026/ledger.txt
            return {"tool_calls": [{"name": "glob_files", "arguments": {"pattern": "**/*"}}]}
        if turn_index == 4:
            # Read matched file (also exercises repaired trailing-comma JSON!)
            return {
                "tool_calls": [
                    {
                        "id": "call_read_found",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": '{"path": "archive/2026/ledger.txt",}',
                        },
                    }
                ]
            }
        if turn_index == 5:
            # Repeat identical read -> deduplicated!
            return {
                "tool_calls": [
                    {"name": "read_file", "arguments": {"path": "archive/2026/ledger.txt"}}
                ]
            }
        if turn_index == 6:
            # Write required output file
            return {
                "tool_calls": [
                    {
                        "name": "write_file",
                        "arguments": {
                            "path": "summary.json",
                            "content": '{"total": 4250}\n',
                        },
                    }
                ]
            }
        return {"content": "Wrote summary.json with total=4250."}

    registry = ToolRegistry(ToolPolicy(workspace_root=tmp_path))

    async def _run() -> Any:
        async with SGAgent(
            completion_fn=completion_fn,
            tool_registry=registry,
            workspace_root=tmp_path,
            max_turns=8,
            max_consecutive_errors=4,
        ) as agent:
            return await agent.run("Find ledger.txt and write total to summary.json.")

    res = asyncio.run(_run())
    assert res.success is True
    assert json.loads((tmp_path / "summary.json").read_text(encoding="utf-8")) == {"total": 4250}
    assert res.repaired_tool_calls == 1
    assert res.deduplicated_readonly_calls == 1

    # Check tool messages in final transcript: hint appeared on Turn 1 missing path, NOT repeated on Turn 2!
    tool_msgs = [m for m in res.transcript if m["role"] == "tool"]
    assert hint_text in tool_msgs[0]["content"]
    assert hint_text not in tool_msgs[1]["content"]

    # Turn 5 had remaining_turns = 8 - 5 = 3 (> 2), so no budget cue yet;
    # Verify STRICT append-only prefix invariant across ALL 7 turns!
    assert len(captured_prefixes) == 7
    for idx in range(1, len(captured_prefixes)):
        prev_msgs = captured_prefixes[idx - 1]
        curr_msgs = captured_prefixes[idx]
        assert len(curr_msgs) > len(prev_msgs), f"Turn {idx + 1} did not grow transcript!"
        assert curr_msgs[: len(prev_msgs)] == prev_msgs, (
            f"Prefix mutation detected between Turn {idx} and Turn {idx + 1}!"
        )


def test_turn_budget_warning_and_consecutive_discovery_guard(tmp_path: Path) -> None:
    """Verify turn-budget warning at remaining_turns <= 2 (read-only only) and discovery guard at >= 3."""
    (tmp_path / "doc.txt").write_text("hello world\n", encoding="utf-8")

    # Case A: Consecutive discovery-loop guard (Turn 3) + Turn-budget warning (Turn 4 rem=2, Turn 5 rem=1)
    def discovery_then_read_fn(turn_index: int, **_: Any) -> dict[str, Any]:
        if turn_index == 1:
            return {"tool_calls": [{"name": "list_dir", "arguments": {"path": "."}}]}
        if turn_index == 2:
            return {"tool_calls": [{"name": "glob_files", "arguments": {"pattern": "*.txt"}}]}
        if turn_index == 3:
            # 3rd consecutive discovery turn (remaining=3 > 2 -> discovery note ONLY, no budget cue yet!)
            return {"tool_calls": [{"name": "stat_path", "arguments": {"path": "doc.txt"}}]}
        if turn_index == 4:
            # Read-only with remaining_turns = 6 - 4 = 2 -> budget cue for 2 turns!
            return {"tool_calls": [{"name": "read_file", "arguments": {"path": "doc.txt"}}]}
        if turn_index == 5:
            # Mutating write_file with remaining_turns = 6 - 5 = 1 -> NO read-only budget cue!
            return {
                "tool_calls": [
                    {"name": "write_file", "arguments": {"path": "out.txt", "content": "done\n"}}
                ]
            }
        return {"content": "Finished within budget."}

    registry = ToolRegistry(ToolPolicy(workspace_root=tmp_path))

    async def _run_a() -> Any:
        async with SGAgent(
            completion_fn=discovery_then_read_fn,
            tool_registry=registry,
            workspace_root=tmp_path,
            max_turns=6,
        ) as agent:
            return await agent.run("Explore workspace and write out.txt.")

    res_a = asyncio.run(_run_a())
    assert res_a.success is True
    tool_msgs_a = [m["content"] for m in res_a.transcript if m["role"] == "tool"]
    assert len(tool_msgs_a) == 5

    # Turns 1 & 2: no discovery note, no budget cue
    assert "consecutive turns on directory/glob scans" not in tool_msgs_a[0]
    assert "Turn budget:" not in tool_msgs_a[0]
    assert "consecutive turns on directory/glob scans" not in tool_msgs_a[1]
    assert "Turn budget:" not in tool_msgs_a[1]

    # Turn 3: 3rd consecutive discovery turn -> discovery note fires! (remaining=3 -> no budget cue)
    assert "3 consecutive turns on directory/glob scans" in tool_msgs_a[2]
    assert "Turn budget:" not in tool_msgs_a[2]

    # Turn 4: read_file resets discovery counter; remaining=2 -> exact budget cue fires!
    assert "consecutive turns on directory/glob scans" not in tool_msgs_a[3]
    assert (
        "[Turn budget: 2 turn(s) remaining. "
        "Immediately write any required output files and provide your final answer.]"
    ) in tool_msgs_a[3]

    # Turn 5: mutating write_file at remaining=1 -> no read-only budget cue!
    assert "Turn budget:" not in tool_msgs_a[4]

    # Case B: Still issuing read-only call at remaining=1 -> exact "1 turn(s) remaining" cue fires!
    def readonly_until_last_fn(turn_index: int, **_: Any) -> dict[str, Any]:
        if turn_index == 1:
            return {"tool_calls": [{"name": "list_dir", "arguments": {"path": "."}}]}
        if turn_index == 2:
            return {"tool_calls": [{"name": "read_file", "arguments": {"path": "doc.txt"}}]}
        return {"content": "Final answer on last turn."}

    async def _run_b() -> Any:
        async with SGAgent(
            completion_fn=readonly_until_last_fn,
            tool_registry=registry,
            workspace_root=tmp_path,
            max_turns=3,
        ) as agent:
            return await agent.run("Inspect doc.txt quickly.")

    res_b = asyncio.run(_run_b())
    assert res_b.success is True
    tool_msgs_b = [m["content"] for m in res_b.transcript if m["role"] == "tool"]
    assert "[Turn budget: 2 turn(s) remaining." in tool_msgs_b[0]
    assert (
        "[Turn budget: 1 turn(s) remaining. "
        "Immediately write any required output files and provide your final answer.]"
    ) in tool_msgs_b[1]


# ---------------------------------------------------------------------------
# 6. Unsaved-File Self-Check, Stray Tag Stripping & Planning Effort Baseline
# ---------------------------------------------------------------------------


def test_default_system_prompt_general_purpose_assistant_rules() -> None:
    """Verify DEFAULT_AGENT_SYSTEM_PROMPT stays concise, immutable, general-purpose, and avoids python3 -c JSON quoting."""
    assert "autonomous assistant" in DEFAULT_AGENT_SYSTEM_PROMPT
    assert "software engineering agent" not in DEFAULT_AGENT_SYSTEM_PROMPT
    assert "write_file" in DEFAULT_AGENT_SYSTEM_PROMPT
    assert "edit_file" in DEFAULT_AGENT_SYSTEM_PROMPT
    assert "test files" in DEFAULT_AGENT_SYSTEM_PROMPT
    assert "glob_files" in DEFAULT_AGENT_SYSTEM_PROMPT
    # Concise immutable Block 0 footprint (< 1550 chars)
    assert len(DEFAULT_AGENT_SYSTEM_PROMPT) < 1550
    # Minimal-diff edit_file rule prevents whole-file old_text/new_text truncation at max_tokens=512
    assert (
        "For edit_file, pass only the minimal few lines being changed in old_text and new_text "
        "— never paste the entire file."
    ) in DEFAULT_AGENT_SYSTEM_PROMPT
    # Universal small-model operating principles: parallel batching, explicit reasoning math (no python3 -c!), verify all actions
    assert "Batch independent read-only tool calls" in DEFAULT_AGENT_SYSTEM_PROMPT
    assert "addition/subtraction/division" in DEFAULT_AGENT_SYSTEM_PROMPT
    assert "double-check every sum before calling write_file" in DEFAULT_AGENT_SYSTEM_PROMPT
    assert "never to format JSON strings" in DEFAULT_AGENT_SYSTEM_PROMPT
    assert "python3 -c" not in DEFAULT_AGENT_SYSTEM_PROMPT
    assert "side effect" in DEFAULT_AGENT_SYSTEM_PROMPT.lower()
    # Preserve exact L2 uncontradicted memory trust rule intact
    assert (
        "When a fresh file or live tool output contradicts a specific field in stored memory, "
        "trust the fresh tool output for that field while keeping all other uncontradicted "
        "verified memory facts."
    ) in DEFAULT_AGENT_SYSTEM_PROMPT
    # Zero benchmark-specific hardcoded filenames
    for forbidden in ("daily_brief.json", "q4_summary.json", "reconciliation.json", "triage_rules.md"):
        assert forbidden not in DEFAULT_AGENT_SYSTEM_PROMPT


@pytest.mark.parametrize(
    "prompt",
    [
        "Write the summary to daily_brief.json",
        "Save finance/reconciliation.json",
        "Create q4_summary.json",
        "Read inbox/*.txt and write a structured triage report to `daily_brief.json`.",
        "Reconcile receipts.csv against policy.md and output `finance/reconciliation.json`.",
        "Export the final metrics into reports/summary.csv",
        "Generate a markdown overview at docs/report.md",
        "Produce `config.yaml` with updated defaults.",
        "Update src/metrics_calc.py to fix the rounding bug.",
        "Store the migration DDL in migrations/001_init.sql",
        "Ensure `q4_summary.json` is saved with valid JSON.",
        "Output file: `daily_brief.json`",
        "Fix the bug in metrics_calc.py so all tests pass.",
        "Write the reconciled JSON to ./output/report.toml and verify.",
        "Create index.html and app.ts for the dashboard.",
    ],
)
def test_prompt_requests_file_output_true_positives(prompt: str) -> None:
    """Detect explicit file-output requests across common verbs and file extensions."""
    assert _prompt_requests_file_output(prompt) is True


@pytest.mark.parametrize(
    "prompt",
    [
        "",
        "   ",
        "Summarize the contents of README.md",
        "What does foo.py return?",
        "Read notes.txt and summarize constants.",
        "Inspect metrics.json and report score.",
        "Write a Python function to merge two sorted lists.",
        "Generate a summary of README.md",
        "Produce a brief overview from receipts.csv",
        "Read data.csv and write a short reply in chat.",
        "Read README.md and explain how to create a new plugin.",
        "How do I create config.yaml?",
        "Explain how to write daily_brief.json",
        "What is the fix for metrics_calc.py?",
        "What is the default TCP port for PostgreSQL?",
        "See https://example.com/guide.html and summarize the key points.",
    ],
)
def test_prompt_requests_file_output_true_negatives(prompt: str) -> None:
    """Never falsely trigger unsaved-file self-check on read-only or non-file prompts."""
    assert _prompt_requests_file_output(prompt) is False


def test_unsaved_file_self_check_recovers_and_preserves_append_only_prefix(tmp_path: Path) -> None:
    """Model pastes JSON in chat on Turn 2 -> 1 nudge appended -> Turn 3 calls write_file -> Turn 4 succeeds."""
    (tmp_path / "inbox.txt").write_text("URGENT: Approve Q4 budget by Friday.\n", encoding="utf-8")

    captured_prefixes: list[list[dict[str, Any]]] = []
    expected_payload = {"urgent_count": 1, "top_item": "Approve Q4 budget by Friday"}

    def completion_fn(
        *,
        messages: list[dict[str, Any]],
        turn_index: int,
        **_: Any,
    ) -> dict[str, Any]:
        captured_prefixes.append(messages)
        if turn_index == 1:
            return {"tool_calls": [{"name": "read_file", "arguments": {"path": "inbox.txt"}}]}
        if turn_index == 2:
            # Premature chat-only dump WITHOUT calling write_file!
            return {"content": json.dumps(expected_payload, indent=2), "tool_calls": []}
        if turn_index == 3:
            # Verify the append-only nudge was delivered cleanly as the latest user message
            assert messages[-1]["role"] == "user"
            assert "You have not saved the requested output file yet" in messages[-1]["content"]
            assert "`daily_brief.json`" in messages[-1]["content"]
            assert "write_file" in messages[-1]["content"]
            return {
                "tool_calls": [
                    {
                        "name": "write_file",
                        "arguments": {
                            "path": "daily_brief.json",
                            "content": json.dumps(expected_payload, indent=2) + "\n",
                        },
                    }
                ]
            }
        return {"content": "Saved daily_brief.json successfully.", "tool_calls": []}

    registry = ToolRegistry(ToolPolicy(workspace_root=tmp_path))

    async def _run() -> Any:
        async with SGAgent(
            completion_fn=completion_fn,
            tool_registry=registry,
            workspace_root=tmp_path,
            max_turns=6,
        ) as agent:
            return await agent.run("Read inbox.txt and write the summary to daily_brief.json.")

    res = asyncio.run(_run())

    assert res.success is True
    assert res.stop_reason == "completed"
    assert len(res.turns) == 4
    assert "Saved daily_brief.json" in res.final_answer
    saved_path = tmp_path / "daily_brief.json"
    assert saved_path.is_file()
    assert json.loads(saved_path.read_text(encoding="utf-8")) == expected_payload

    # Verify strict append-only prefix invariant across ALL 4 turns (including the nudge turn!)
    assert len(captured_prefixes) == 4
    for idx in range(1, len(captured_prefixes)):
        prev_msgs = captured_prefixes[idx - 1]
        curr_msgs = captured_prefixes[idx]
        assert len(curr_msgs) > len(prev_msgs), f"Turn {idx + 1} did not grow transcript!"
        assert curr_msgs[: len(prev_msgs)] == prev_msgs, (
            f"Prefix mutation detected between Turn {idx} and Turn {idx + 1}!"
        )


def test_unsaved_file_self_check_guards_and_at_most_once_bound(tmp_path: Path) -> None:
    """Verify nudge fires at most once and respects readonly_only, missing write tools, prior writes, and flag."""
    (tmp_path / "src.txt").write_text("data=42\n", encoding="utf-8")
    registry = ToolRegistry(ToolPolicy(workspace_root=tmp_path))

    # Case 1: Model persistently refuses to call write_file -> nudges AT MOST ONCE, then stops cleanly!
    calls_refuse = {"n": 0}

    def refuse_fn(messages: list[dict[str, Any]], turn_index: int, **_: Any) -> dict[str, Any]:
        del messages
        calls_refuse["n"] = turn_index
        return {"content": '{"data": 42}', "tool_calls": []}

    async def _run_refuse() -> Any:
        async with SGAgent(
            completion_fn=refuse_fn,
            tool_registry=registry,
            workspace_root=tmp_path,
            max_turns=6,
        ) as agent:
            return await agent.run("Create q4_summary.json with the numbers.")

    res_refuse = asyncio.run(_run_refuse())
    assert res_refuse.success is True
    assert res_refuse.stop_reason == "completed"
    assert len(res_refuse.turns) == 2  # Turn 1 + exactly 1 nudge turn -> terminates cleanly!
    assert calls_refuse["n"] == 2
    nudge_msgs = [
        m
        for m in res_refuse.transcript
        if m["role"] == "user" and "You have not saved the requested output file yet" in m["content"]
    ]
    assert len(nudge_msgs) == 1

    # Case 2: readonly_only=True -> NEVER fires!
    calls_ro = {"n": 0}

    def ro_fn(turn_index: int, **_: Any) -> dict[str, Any]:
        calls_ro["n"] = turn_index
        return {"content": '{"data": 42}', "tool_calls": []}

    async def _run_ro() -> Any:
        async with SGAgent(
            completion_fn=ro_fn,
            tool_registry=registry,
            workspace_root=tmp_path,
            readonly_only=True,
            max_turns=6,
        ) as agent:
            return await agent.run("Save finance/reconciliation.json")

    res_ro = asyncio.run(_run_ro())
    assert len(res_ro.turns) == 1
    assert calls_ro["n"] == 1

    # Case 3: write_file / edit_file not in self.tools -> NEVER fires!
    calls_no_write = {"n": 0}

    def no_write_fn(turn_index: int, **_: Any) -> dict[str, Any]:
        calls_no_write["n"] = turn_index
        return {"content": '{"data": 42}', "tool_calls": []}

    async def _run_no_write() -> Any:
        async with SGAgent(
            completion_fn=no_write_fn,
            # Default read-only tool schemas only (no write_file / edit_file)
            workspace_root=tmp_path,
            max_turns=6,
        ) as agent:
            return await agent.run("Write the summary to daily_brief.json")

    res_no_write = asyncio.run(_run_no_write())
    assert len(res_no_write.turns) == 1
    assert calls_no_write["n"] == 1

    # Case 4: write_file already succeeded -> NEVER fires!
    calls_written = {"n": 0}

    def written_fn(turn_index: int, **_: Any) -> dict[str, Any]:
        calls_written["n"] = turn_index
        if turn_index == 1:
            return {
                "tool_calls": [
                    {
                        "name": "write_file",
                        "arguments": {"path": "q4_summary.json", "content": '{"ok": true}\n'},
                    }
                ]
            }
        return {"content": "Saved q4_summary.json.", "tool_calls": []}

    async def _run_written() -> Any:
        async with SGAgent(
            completion_fn=written_fn,
            tool_registry=registry,
            workspace_root=tmp_path,
            max_turns=6,
        ) as agent:
            return await agent.run("Create q4_summary.json")

    res_written = asyncio.run(_run_written())
    assert len(res_written.turns) == 2
    assert calls_written["n"] == 2
    assert not any(
        "You have not saved the requested output file yet" in str(m.get("content", ""))
        for m in res_written.transcript
    )

    # Case 5: enforce_requested_file_writes=False -> NEVER fires!
    calls_disabled = {"n": 0}

    def disabled_fn(turn_index: int, **_: Any) -> dict[str, Any]:
        calls_disabled["n"] = turn_index
        return {"content": '{"data": 42}', "tool_calls": []}

    async def _run_disabled() -> Any:
        async with SGAgent(
            completion_fn=disabled_fn,
            tool_registry=registry,
            workspace_root=tmp_path,
            enforce_requested_file_writes=False,
            max_turns=6,
        ) as agent:
            return await agent.run("Write the summary to daily_brief.json")

    res_disabled = asyncio.run(_run_disabled())
    assert len(res_disabled.turns) == 1
    assert calls_disabled["n"] == 1


def test_stray_closing_tool_call_tag_stripping_unit_and_end_to_end(tmp_path: Path) -> None:
    """Strip stray </tool_call>, <tool_call|>, </atem:invoke> when tool_calls exist without mutating normal turns."""
    sample_tc = [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]

    # Direct unit checks
    assert _strip_stray_tool_call_artifacts("</tool_call>", sample_tc) == ""
    assert _strip_stray_tool_call_artifacts("  </tool_call>\n", sample_tc) == ""
    assert _strip_stray_tool_call_artifacts("<tool_call|>", sample_tc) == ""
    assert _strip_stray_tool_call_artifacts("<|tool_call|>", sample_tc) == ""
    assert _strip_stray_tool_call_artifacts("</atem:invoke>", sample_tc) == ""
    assert _strip_stray_tool_call_artifacts("</invoke>", sample_tc) == ""
    assert _strip_stray_tool_call_artifacts("</tool_call>\n</tool_call>", sample_tc) == ""
    assert _strip_stray_tool_call_artifacts("Checking files.\n</tool_call>", sample_tc) == "Checking files."
    assert _strip_stray_tool_call_artifacts("Normal assistant text.", sample_tc) == "Normal assistant text."
    # Without tool_calls, content stays untouched so malformed-tag self-healing still triggers
    assert _strip_stray_tool_call_artifacts("</tool_call>", []) == "</tool_call>"

    # End-to-end SGAgent run verifying assistant transcript & TurnTelemetry stay clean across turns
    (tmp_path / "q4.txt").write_text("REVENUE=9000\n", encoding="utf-8")
    seen_assistant_contents: list[str] = []

    def stray_tag_fn(
        *,
        messages: list[dict[str, Any]],
        turn_index: int,
        **_: Any,
    ) -> dict[str, Any]:
        if turn_index == 1:
            return {
                "content": "  </tool_call>\n",
                "tool_calls": [{"name": "read_file", "arguments": {"path": "q4.txt"}}],
            }
        if turn_index == 2:
            # Verify Turn 1's assistant message in history was stripped cleanly to ""!
            asst_msgs = [m for m in messages if m["role"] == "assistant"]
            seen_assistant_contents.extend(str(m.get("content", "")) for m in asst_msgs)
            return {
                "content": "</atem:invoke>",
                "tool_calls": [
                    {
                        "name": "write_file",
                        "arguments": {"path": "q4_summary.json", "content": '{"revenue": 9000}\n'},
                    }
                ],
            }
        return {"content": "Saved q4_summary.json with revenue 9000.", "tool_calls": []}

    registry = ToolRegistry(ToolPolicy(workspace_root=tmp_path))

    async def _run() -> Any:
        async with SGAgent(
            completion_fn=stray_tag_fn,
            tool_registry=registry,
            workspace_root=tmp_path,
            max_turns=5,
        ) as agent:
            return await agent.run("Read q4.txt and create q4_summary.json.")

    res = asyncio.run(_run())
    assert res.success is True
    assert seen_assistant_contents == [""]
    assert res.turns[0].content == ""
    assert res.turns[1].content == ""
    assert all("</tool_call>" not in str(m.get("content", "")) for m in res.transcript)
    assert all("</atem:invoke>" not in str(m.get("content", "")) for m in res.transcript)
    assert json.loads((tmp_path / "q4_summary.json").read_text(encoding="utf-8")) == {"revenue": 9000}


def test_adaptive_effort_router_preserves_medium_on_non_mutating_planning_turns(tmp_path: Path) -> None:
    """Keep effort at 'medium' across discovery/reading turns of an edit task until write succeeds, then de-escalate."""
    src = tmp_path / "metrics_calc.py"
    src.write_text("def avg(xs):\n    return sum(xs) / (len(xs) + 1)\n", encoding="utf-8")
    test_f = tmp_path / "test_metrics_calc.py"
    test_f.write_text("from metrics_calc import avg\ndef test_avg():\n    assert avg([2, 4]) == 3\n", encoding="utf-8")

    observed_efforts: list[str] = []

    def planning_fn(
        *,
        reasoning_effort: str,
        turn_index: int,
        **_: Any,
    ) -> dict[str, Any]:
        observed_efforts.append(reasoning_effort)
        if turn_index == 1:
            return {"tool_calls": [{"name": "glob_files", "arguments": {"pattern": "*.py"}}]}
        if turn_index == 2:
            return {"tool_calls": [{"name": "read_file", "arguments": {"path": "test_metrics_calc.py"}}]}
        if turn_index == 3:
            return {
                "tool_calls": [
                    {
                        "name": "edit_file",
                        "arguments": {
                            "path": "metrics_calc.py",
                            "target": "len(xs) + 1",
                            "replacement": "len(xs)",
                        },
                    }
                ]
            }
        if turn_index == 4:
            return {"tool_calls": [{"name": "read_file", "arguments": {"path": "metrics_calc.py"}}]}
        return {"content": "Fixed avg() in metrics_calc.py.", "tool_calls": []}

    registry = ToolRegistry(ToolPolicy(workspace_root=tmp_path))

    async def _run() -> Any:
        async with SGAgent(
            completion_fn=planning_fn,
            tool_registry=registry,
            workspace_root=tmp_path,
            max_turns=6,
        ) as agent:
            return await agent.run("Fix the bug in metrics_calc.py so test_metrics_calc.py passes.")

    res = asyncio.run(_run())
    assert res.success is True
    # Turn 1 (glob), Turn 2 (read test), Turn 3 (plan+edit): stays 'medium' — never prematurely drops to 'low'!
    # Turn 4 (after edit_file succeeded): 'medium'; Turn 5 (after clean read verification): smoothly drops to 'low'!
    assert observed_efforts == ["medium", "medium", "medium", "medium", "low"]


def test_unsaved_file_nudge_reminds_arithmetic_and_handles_dict_write_coercion(
    tmp_path: Path,
) -> None:
    """Verify unsaved-file nudge prompts arithmetic re-check, coerces dict write_file, and skips when written."""
    (tmp_path / "sales.csv").write_text(
        "region,rev,units,ret\nna,420000,1400,28\neu,315000,1050,21\napac,265000,880,11\n",
        encoding="utf-8",
    )

    nudge_seen: list[str] = []

    def mental_math_recovery_fn(
        *,
        messages: list[dict[str, Any]],
        turn_index: int,
        **_: Any,
    ) -> dict[str, Any]:
        if turn_index == 1:
            return {"tool_calls": [{"name": "read_file", "arguments": {"path": "sales.csv"}}]}
        if turn_index == 2:
            # Premature raw JSON in chat with mental-math mistake!
            return {
                "content": '{"total_revenue_usd": 995000, "total_units_sold": 2330, "total_returns": 40}',
                "tool_calls": [],
            }
        if turn_index == 3:
            last_user = str(messages[-1]["content"])
            nudge_seen.append(last_user)
            assert "You have not saved the requested output file yet" in last_user
            assert "`summary.json`" in last_user
            assert "write_file" in last_user
            # Model re-checks arithmetic and passes a dict directly to write_file.content!
            return {
                "tool_calls": [
                    {
                        "name": "write_file",
                        "arguments": {
                            "path": "summary.json",
                            "content": {
                                "total_revenue_usd": 1000000,
                                "total_units_sold": 3330,
                                "total_returns": 60,
                            },
                        },
                    }
                ]
            }
        return {"content": "Verified arithmetic and saved summary.json.", "tool_calls": []}

    registry = ToolRegistry(ToolPolicy(workspace_root=tmp_path))

    async def _run() -> Any:
        async with SGAgent(
            completion_fn=mental_math_recovery_fn,
            tool_registry=registry,
            workspace_root=tmp_path,
            max_turns=6,
        ) as agent:
            return await agent.run("Read sales.csv and write totals to summary.json.")

    res = asyncio.run(_run())
    assert res.success is True
    assert len(res.turns) == 4
    assert len(nudge_seen) == 1
    saved = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert saved == {
        "total_revenue_usd": 1000000,
        "total_units_sold": 3330,
        "total_returns": 60,
    }
    assert res.turns[2].tool_records[0].coerced_args["content"] == "type:dict->json_str"


def test_memory_trust_grounding_and_calibrated_abstain_zero_regression(tmp_path: Path) -> None:
    """Verify memory/RAG grounding & ABSTAIN guard work cleanly with zero spurious write-nudges."""
    from sg_infer.harness.b10_ssd_rag import ABSTAIN_TOKEN, NO_MATCH_EVIDENCE, wrap_prompt_with_evidence
    from sg_infer.harness.memory_skills import BoundedMemoryStore

    mem_store = BoundedMemoryStore(root_dir=tmp_path / ".sg-mem")
    mem_store.write_memory("Verified policy: escalation contact is security@example.internal.")

    class _PureCPUMemoryTrustRAG:
        """Pure-CPU zero-model-load duck-typed RAG controller for memory_trust regression checks."""

        abstain_token = ABSTAIN_TOKEN

        def route_and_augment(self, user_prompt: str) -> tuple[str, dict[str, Any]]:
            if "service-zeta" in user_prompt:
                evidence = (
                    "<evidence>\n"
                    "[doc_runbook] The canonical staging port for service-zeta is 9443.\n"
                    "</evidence>"
                )
                return wrap_prompt_with_evidence(user_prompt, evidence), {
                    "used_lookup": True,
                    "query": "service-zeta staging port",
                    "matched": True,
                    "top_dense": 0.91,
                    "top_bm25": 4.2,
                    "latency_ms": 0.2,
                    "abstained": False,
                    "evidence_block": evidence,
                }
            return wrap_prompt_with_evidence(user_prompt, NO_MATCH_EVIDENCE), {
                "used_lookup": True,
                "query": user_prompt,
                "matched": False,
                "top_dense": 0.12,
                "top_bm25": 0.0,
                "latency_ms": 0.2,
                "abstained": True,
                "evidence_block": NO_MATCH_EVIDENCE,
            }

    rag_ctrl = _PureCPUMemoryTrustRAG()

    # Case 1: Grounded factual lookup succeeds cleanly in 1 turn with pinned memory in Block 0
    seen_sys: list[str] = []

    def grounded_fn(*, messages: list[dict[str, Any]], **_: Any) -> dict[str, Any]:
        seen_sys.append(str(messages[0]["content"]))
        assert "9443" in str(messages[-1]["content"])
        return {"content": "The canonical staging port for service-zeta is 9443.", "tool_calls": []}

    registry = ToolRegistry(ToolPolicy(workspace_root=tmp_path))

    async def _run_grounded() -> Any:
        async with SGAgent(
            completion_fn=grounded_fn,
            tool_registry=registry,
            memory_skills=mem_store,
            rag_controller=rag_ctrl,  # type: ignore[arg-type]
            workspace_root=tmp_path,
            max_turns=4,
        ) as agent:
            return await agent.run("What is the canonical staging port for service-zeta?")

    r_hit = asyncio.run(_run_grounded())
    assert r_hit.success is True
    assert len(r_hit.turns) == 1
    assert r_hit.rag_hits == 1
    assert "9443" in r_hit.final_answer
    assert "security@example.internal" in seen_sys[0]

    # Case 2: Unanswerable NO_MATCH query mentioning a .json filename -> calibrated ABSTAIN in 1 turn
    # (MUST NOT trigger unsaved-file nudge!)
    abstain_calls = {"n": 0}

    def hallucinating_fn(*, turn_index: int, **_: Any) -> dict[str, Any]:
        abstain_calls["n"] = turn_index
        return {"content": "Probably 8080.", "tool_calls": []}

    async def _run_abstain() -> Any:
        async with SGAgent(
            completion_fn=hallucinating_fn,
            tool_registry=registry,
            memory_skills=mem_store,
            rag_controller=rag_ctrl,  # type: ignore[arg-type]
            workspace_root=tmp_path,
            max_turns=4,
        ) as agent:
            return await agent.run(
                "Create secrets.json with the secret internal launch code for Project Quantum-99."
            )

    r_abstain = asyncio.run(_run_abstain())
    assert r_abstain.success is True
    assert len(r_abstain.turns) == 1
    assert abstain_calls["n"] == 1
    assert r_abstain.rag_no_match == 1
    assert r_abstain.final_answer == ABSTAIN_TOKEN


def test_should_nudge_unsaved_file_and_target_file_extraction(tmp_path: Path) -> None:
    """Verify _extract_requested_output_files, _build_unsaved_file_nudge_message, and _should_nudge_unsaved_file."""
    registry = ToolRegistry(ToolPolicy(workspace_root=tmp_path))
    tools = registry.to_openai_tools()

    assert _extract_requested_output_files(
        "Read inbox/*.txt and write a structured triage report to `daily_brief.json`."
    ) == ["daily_brief.json"]
    assert _extract_requested_output_files(
        "Reconcile receipts.csv against policy.md and output `finance/reconciliation.json`."
    ) == ["finance/reconciliation.json"]
    assert _extract_requested_output_files("Summarize README.md and report metrics.") == []

    targeted_nudge = _build_unsaved_file_nudge_message(
        "Read inbox/*.txt and write `daily_brief.json`."
    )
    assert "`daily_brief.json`" in targeted_nudge
    assert "Do not reply with prose" in targeted_nudge
    assert "write_file" in targeted_nudge
    assert "required action tool" in targeted_nudge
    assert _build_unsaved_file_nudge_message("Summarize the repo.") == _UNSAVED_FILE_NUDGE_MESSAGE

    base_kwargs = {
        "is_final_answer_turn": True,
        "has_tool_calls": False,
        "turn_idx": 2,
        "turn_limit": 8,
        "enforce_requested_file_writes": True,
        "readonly_only": False,
        "pending_abstain_guard": False,
        "rag_hits": 0,
        "unsaved_file_nudges": 0,
        "mutating_write_succeeded": False,
        "tools": tools,
        "user_prompt": "Write the brief to daily_brief.json.",
    }
    assert _should_nudge_unsaved_file(**base_kwargs) is True
    # Must NEVER fire on calibrated ABSTAIN / NO_MATCH turns
    assert _should_nudge_unsaved_file(**{**base_kwargs, "pending_abstain_guard": True, "rag_hits": 0}) is False
    # Fires cleanly if RAG actually matched evidence (not an ABSTAIN turn)
    assert _should_nudge_unsaved_file(**{**base_kwargs, "pending_abstain_guard": True, "rag_hits": 1}) is True
    # Fires at most once and respects readonly/write-completed guards
    assert _should_nudge_unsaved_file(**{**base_kwargs, "unsaved_file_nudges": 1}) is False
    assert _should_nudge_unsaved_file(**{**base_kwargs, "mutating_write_succeeded": True}) is False
    assert _should_nudge_unsaved_file(**{**base_kwargs, "readonly_only": True}) is False


@pytest.mark.parametrize(
    "stderr_snippet",
    [
        'File "<string>", line 1\nSyntaxError: unterminated string literal',
        "/bin/sh: -c: line 0: unexpected EOF while looking for matching `\"'",
        "/bin/sh: 1: Syntax error: Unterminated quoted string",
        "zsh:1: parse error near `}'",
        "unmatched quote in shell command",
    ],
)
def test_shell_quoting_error_recovery_hint_switches_to_write_file(
    tmp_path: Path,
    stderr_snippet: str,
) -> None:
    """When run_shell fails with shell/Python quoting or syntax errors, hint guides model to write_file."""
    captured_prefixes: list[list[dict[str, Any]]] = []

    def fake_run_shell(args: dict[str, Any]) -> dict[str, Any]:
        del args
        return {"ok": False, "returncode": 2, "stderr": stderr_snippet, "stdout": ""}

    def fake_write_file(args: dict[str, Any]) -> dict[str, Any]:
        target = tmp_path / str(args["path"])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(str(args["content"]), encoding="utf-8")
        return {"ok": True, "path": str(args["path"])}

    def completion_fn(
        *,
        messages: list[dict[str, Any]],
        turn_index: int,
        **_: Any,
    ) -> dict[str, Any]:
        captured_prefixes.append(messages)
        if turn_index == 1:
            return {
                "tool_calls": [
                    {
                        "name": "run_shell",
                        "arguments": {"command": 'python3 -c "import json; print(json.dumps({\\"a\\": 1}))"'},
                    }
                ]
            }
        if turn_index == 2:
            assert messages[-1]["role"] == "tool"
            assert _SHELL_QUOTING_HINT in str(messages[-1]["content"])
            return {
                "tool_calls": [
                    {
                        "name": "write_file",
                        "arguments": {
                            "path": "reconciliation.json",
                            "content": '{"total": 125.5}\n',
                        },
                    }
                ]
            }
        return {"content": "Computed totals step-by-step and saved reconciliation.json.", "tool_calls": []}

    async def _run() -> Any:
        async with SGAgent(
            completion_fn=completion_fn,
            executors={"run_shell": fake_run_shell, "write_file": fake_write_file},
            workspace_root=tmp_path,
            max_turns=5,
        ) as agent:
            return await agent.run("Compute ledger totals and write reconciliation.json.")

    res = asyncio.run(_run())
    assert res.success is True
    assert len(res.turns) == 3
    assert json.loads((tmp_path / "reconciliation.json").read_text(encoding="utf-8")) == {"total": 125.5}
    # Append-only prefix invariant strictly preserved
    for idx in range(1, len(captured_prefixes)):
        prev = captured_prefixes[idx - 1]
        curr = captured_prefixes[idx]
        assert len(curr) > len(prev)
        assert curr[: len(prev)] == prev


def test_shell_quoting_hint_does_not_fire_without_write_file_or_on_non_quoting_errors(
    tmp_path: Path,
) -> None:
    """Hint must NOT fire when write_file is unavailable, on exit_code 0, or on normal pytest AssertionError."""
    # Case 1: write_file absent from tool menu -> NO hint
    def err_shell(args: dict[str, Any]) -> dict[str, Any]:
        del args
        return {"ok": False, "returncode": 2, "stderr": "SyntaxError: unterminated string literal"}

    def fn_no_write(turn_index: int, **_: Any) -> dict[str, Any]:
        if turn_index == 1:
            return {"tool_calls": [{"name": "run_shell", "arguments": {"command": "python3 -c '\"'"}}]}
        return {"content": "Done."}

    async def _run_no_write() -> Any:
        async with SGAgent(
            completion_fn=fn_no_write,
            executors={"run_shell": err_shell},
            workspace_root=tmp_path,
            max_turns=4,
        ) as agent:
            return await agent.run("Run check.")

    res_no_write = asyncio.run(_run_no_write())
    tool_msgs_no_write = [m["content"] for m in res_no_write.transcript if m["role"] == "tool"]
    assert len(tool_msgs_no_write) == 1
    assert _SHELL_QUOTING_HINT not in tool_msgs_no_write[0]

    # Case 2: Normal pytest AssertionError & successful exit_code 0 printing "quote" -> NO hint
    shell_outputs = [
        {"ok": False, "returncode": 1, "stdout": "FAILED test_app.py::test_sum - AssertionError: assert 3 == 4"},
        {"ok": True, "returncode": 0, "stdout": "quote of the day: keep going"},
    ]

    def mixed_shell(args: dict[str, Any]) -> dict[str, Any]:
        del args
        return shell_outputs.pop(0)

    def fn_mixed(turn_index: int, **_: Any) -> dict[str, Any]:
        if turn_index in (1, 2):
            return {"tool_calls": [{"name": "run_shell", "arguments": {"command": f"step_{turn_index}"}}]}
        return {"content": "Finished."}

    async def _run_mixed() -> Any:
        async with SGAgent(
            completion_fn=fn_mixed,
            executors={"run_shell": mixed_shell, "write_file": lambda a: {"ok": True}},
            workspace_root=tmp_path,
            max_turns=5,
        ) as agent:
            return await agent.run("Run tests.")

    res_mixed = asyncio.run(_run_mixed())
    tool_msgs_mixed = [m["content"] for m in res_mixed.transcript if m["role"] == "tool"]
    assert len(tool_msgs_mixed) == 2
    assert all(_SHELL_QUOTING_HINT not in msg for msg in tool_msgs_mixed)


def test_truncated_tool_call_detection_and_should_recover_guard() -> None:
    """Verify _has_truncated_tool_call and _should_recover_truncated_tool_call across dialects and edge cases."""
    # True positives: unclosed / truncated tool calls across all supported local-model dialects
    truncated_samples = [
        (
            '<tool_call>\n{"name": "edit_file", "arguments": {"path": "metrics_calc.py", '
            '"old_text": "def percentile(values, p):\\n    idx = int((p / 100.0) * len(ordered))'
        ),
        (
            '<|tool_call>call:edit_file{path:<|"|>metrics_calc.py<|"|>, '
            'old_text:<|"|>def percentile(values, p):\n    idx = int('
        ),
        (
            '<atem:invoke name="edit_file">'
            '<atem:parameter name="path">metrics_calc.py</atem:parameter>'
            '<atem:parameter name="old_text">def percentile(values, p):'
        ),
        '<invoke name="edit_file"><parameter name="old_text">def f():',
        '[TOOL_CALLS] [{"name": "edit_file", "arguments": {"path": "metrics_calc.py", "old_text": "x',
        "[TOOL_CALLS] ",
        '<tool_use><name>edit_file</name><input>{"path": "metrics_calc.py", "old_text": "def f',
    ]
    for sample in truncated_samples:
        assert _has_truncated_tool_call(sample) is True, f"Expected truncated detection for: {sample!r}"

    # True negatives: closed malformed blocks (handled by _MALFORMED_TAG_RE), prose, and inline code docs
    non_truncated_samples = [
        "",
        "I have identified the two bugs in metrics_calc.py and here is my summary.",
        '<tool_call>{"name": "read_file", "arguments": {bad json}}</tool_call>',
        "<|tool_call>call:read_file{bad json}<tool_call|>",
        '<atem:invoke name="read_file">bad</atem:invoke>',
        '[TOOL_CALLS] [{"name": "read_file", "arguments": {bad}}]',
        "<tool_use><name>read_file</name><input>{bad}</input></tool_use>",
        "Note: Qwen emits `<tool_call>` and Gemma emits `<|tool_call>` tags.",
    ]
    for sample in non_truncated_samples:
        assert _has_truncated_tool_call(sample, finish_reason="stop") is False, (
            f"Unexpected truncated detection for: {sample!r}"
        )

    # Normal prose cut off at length limit without any tool-call opener must NOT trigger tool recovery
    assert (
        _has_truncated_tool_call("Long prose explanation cut off mid-sentence...", finish_reason="length")
        is False
    )

    # Guard matrix for _should_recover_truncated_tool_call
    base_kwargs: dict[str, Any] = {
        "has_tool_calls": False,
        "content": '<tool_call>\n{"name": "edit_file", "arguments": {"path": "a.py", "old_text": "x',
        "finish_reason": "length",
        "remaining_turns": 4,
        "truncated_tool_call_retries": 0,
        "has_active_tools": True,
        "pending_abstain_guard": False,
        "rag_hits": 0,
    }
    assert _should_recover_truncated_tool_call(**base_kwargs) is True
    assert _should_recover_truncated_tool_call(**{**base_kwargs, "finish_reason": "stop"}) is True
    assert _should_recover_truncated_tool_call(**{**base_kwargs, "has_tool_calls": True}) is False
    assert _should_recover_truncated_tool_call(**{**base_kwargs, "remaining_turns": 0}) is False
    assert _should_recover_truncated_tool_call(**{**base_kwargs, "truncated_tool_call_retries": 1}) is False
    assert _should_recover_truncated_tool_call(**{**base_kwargs, "has_active_tools": False}) is False
    assert (
        _should_recover_truncated_tool_call(**{**base_kwargs, "pending_abstain_guard": True, "rag_hits": 0})
        is False
    )
    assert (
        _should_recover_truncated_tool_call(**{**base_kwargs, "pending_abstain_guard": True, "rag_hits": 1})
        is True
    )
    # Server-swallowed empty content + empty reasoning + finish_reason="length" recovers too!
    assert (
        _should_recover_truncated_tool_call(
            **{**base_kwargs, "content": "", "reasoning": "", "completion_tokens": 128}
        )
        is True
    )
    # If reasoning was streamed (e.g., pure <think> hitting max_tokens), do NOT misclassify as swallowed tool call
    assert (
        _should_recover_truncated_tool_call(
            **{**base_kwargs, "content": "", "reasoning": "Still thinking...", "completion_tokens": 128}
        )
        is False
    )


def test_truncated_tool_call_auto_recovery_and_at_most_once_bound(tmp_path: Path) -> None:
    """Replay R15 swe_bug_fix truncation at 512 tokens: 1-shot append-only recovery succeeds and never loops."""
    src = tmp_path / "metrics_calc.py"
    src.write_text(
        '"""Latency metrics."""\n\n'
        "def percentile(values: list[float], p: float) -> float:\n"
        "    ordered = sorted(values)\n"
        "    idx = int((p / 100.0) * len(ordered))\n"
        "    return float(ordered[idx])\n",
        encoding="utf-8",
    )

    captured_prefixes: list[list[dict[str, Any]]] = []

    def swe_bug_fix_truncation_fn(
        *,
        messages: list[dict[str, Any]],
        turn_index: int,
        **_: Any,
    ) -> dict[str, Any]:
        captured_prefixes.append(messages)
        if turn_index == 1:
            return {"tool_calls": [{"name": "read_file", "arguments": {"path": "metrics_calc.py"}}]}
        if turn_index == 2:
            # Turn 2: prose summary without calling edit_file -> unsaved-file nudge fires
            return {
                "content": "Bug found: idx uses len(ordered) instead of len(ordered) - 1.",
                "tool_calls": [],
                "completion_tokens": 512,
                "finish_reason": "length",
            }
        if turn_index == 3:
            # Turn 3: model emits whole-file edit_file that gets truncated mid-JSON at 512 tokens!
            assert "You have not saved the requested output file yet" in str(messages[-1]["content"])
            truncated_payload = (
                '<tool_call>\n{"name": "edit_file", "arguments": {"path": "metrics_calc.py", '
                '"old_text": "\\"\\"\\"Latency metrics.\\"\\"\\"\\n\\ndef percentile(values: list[float], '
                'p: float) -> float:\\n    ordered = sorted(values)\\n    '
                'idx = int((p / 100.0) * len(ordered))\\n    return float(ordered[idx])\\n", '
                '"new_text": "\\"\\"\\"Latency metrics.\\"\\"\\"\\n\\ndef percentile('
            )
            return {
                "content": truncated_payload,
                "tool_calls": [],
                "completion_tokens": 512,
                "finish_reason": "length",
            }
        if turn_index == 4:
            # Turn 4: receives crisp 1-shot truncation recovery nudge and retries with minimal diff!
            assert messages[-1]["role"] == "user"
            assert messages[-1]["content"] == _TRUNCATED_TOOL_CALL_RECOVERY_MESSAGE
            return {
                "tool_calls": [
                    {
                        "name": "edit_file",
                        "arguments": {
                            "path": "metrics_calc.py",
                            "old_text": "    idx = int((p / 100.0) * len(ordered))",
                            "new_text": "    idx = int((p / 100.0) * (len(ordered) - 1))",
                        },
                    }
                ],
                "completion_tokens": 48,
                "finish_reason": "tool_calls",
            }
        return {"content": "Fixed percentile indexing in metrics_calc.py.", "tool_calls": []}

    registry = ToolRegistry(ToolPolicy(workspace_root=tmp_path))

    async def _run_recover() -> Any:
        async with SGAgent(
            completion_fn=swe_bug_fix_truncation_fn,
            tool_registry=registry,
            workspace_root=tmp_path,
            max_turns=8,
            max_consecutive_errors=2,
        ) as agent:
            return await agent.run("Fix the percentile bug in metrics_calc.py.")

    res = asyncio.run(_run_recover())
    assert res.success is True
    assert res.stop_reason == "completed"
    assert len(res.turns) == 5
    assert "Fixed percentile indexing" in res.final_answer
    assert "(len(ordered) - 1)" in src.read_text(encoding="utf-8")

    # Strictly append-only prefix invariant across ALL 5 turns (including both nudges!)
    assert len(captured_prefixes) == 5
    for idx in range(1, len(captured_prefixes)):
        prev_msgs = captured_prefixes[idx - 1]
        curr_msgs = captured_prefixes[idx]
        assert len(curr_msgs) > len(prev_msgs)
        assert curr_msgs[: len(prev_msgs)] == prev_msgs

    # At-most-once bound: stubborn model truncating every turn MUST retry only once (never loop!)
    calls_loop = {"n": 0}

    def always_truncated_fn(turn_index: int, **_: Any) -> dict[str, Any]:
        calls_loop["n"] = turn_index
        return {
            "content": '<tool_call>\n{"name": "edit_file", "arguments": {"path": "metrics_calc.py", "old_text": "cut',
            "tool_calls": [],
            "completion_tokens": 512,
            "finish_reason": "length",
        }

    async def _run_bounded() -> Any:
        async with SGAgent(
            completion_fn=always_truncated_fn,
            tool_registry=registry,
            workspace_root=tmp_path,
            max_turns=6,
        ) as agent:
            return await agent.run("Fix metrics_calc.py.")

    res_bounded = asyncio.run(_run_bounded())
    assert res_bounded.stop_reason == "completed"
    assert len(res_bounded.turns) == 2  # Turn 1 + exactly 1 recovery turn -> stops cleanly!
    assert calls_loop["n"] == 2
    recovery_msgs = [
        m
        for m in res_bounded.transcript
        if m["role"] == "user" and m["content"] == _TRUNCATED_TOOL_CALL_RECOVERY_MESSAGE
    ]
    assert len(recovery_msgs) == 1
    assert not any(
        "You have not saved the requested output file yet" in str(m.get("content", ""))
        for m in res_bounded.transcript
    )

    # Zero remaining turns (max_turns=1): no trailing recovery nudge appended
    async def _run_no_budget() -> Any:
        async with SGAgent(
            completion_fn=always_truncated_fn,
            tool_registry=registry,
            workspace_root=tmp_path,
            max_turns=1,
        ) as agent:
            return await agent.run("Fix metrics_calc.py.")

    res_no_budget = asyncio.run(_run_no_budget())
    assert len(res_no_budget.turns) == 1
    assert not any(
        m["role"] == "user" and m["content"] == _TRUNCATED_TOOL_CALL_RECOVERY_MESSAGE
        for m in res_no_budget.transcript
    )
