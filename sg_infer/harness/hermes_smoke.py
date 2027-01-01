"""Nous Research Hermes Agent drop-in config generator and 3-turn agentic smoke test.

Verifies end-to-end against our local Apple Silicon FastAPI server:
1. Drop-in Hermes Agent configuration pointing at loopback ``http://127.0.0.1:8080/v1``.
2. Multi-turn (3-turn) streaming tool-calling loop with local read-only tool execution.
3. >80% ``RadixPrefixCache`` hit rate on turns 2 and 3.
4. Proper OpenAI SSE streaming ``tool_calls`` deltas and live ``/v1/telemetry`` updates.
"""

from __future__ import annotations

import json
import socket
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import uvicorn
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient

from sg_infer.config import resolve_local_model
from sg_infer.engine.grammar.evaluator import validate_tool_call_schema
from sg_infer.server.app import MLXLocalBackend, MockBackend, create_app
from sg_infer.server.prefix_cache import RadixPrefixCache
from sg_infer.server.spec_tool_prefetch import SpeculativeToolPrefetcher
from sg_infer.types import ToolCallResult

DEFAULT_HERMES_SYSTEM_PROMPT: str = (
    "You are Hermes Agent, an autonomous local Apple Silicon software engineering agent "
    "operating inside a macOS workspace via OpenAI-compatible tool calling.\n\n"
    "Core operating principles:\n"
    + "\n".join(
        f"- Rule {i:02d}: Inspect local workspace files thoroughly using read-only tools "
        "(read_file, grep_search, glob_files, stat_path) before proposing any code changes; "
        "cite exact file paths, line numbers, symbol names, and quantitative hardware metrics "
        "collected from Apple M5 Pro Metal / MLX unified memory execution."
        for i in range(1, 36)
    )
)

DEFAULT_HERMES_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read UTF-8 contents of a local file in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Absolute path to file."},
                    "start_line": {"type": "integer", "description": "Optional 1-indexed start line."},
                    "end_line": {"type": "integer", "description": "Optional 1-indexed end line."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "stat_path",
            "description": "Inspect file/directory existence and byte size metadata.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Absolute path to inspect."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_search",
            "description": "Search for a regular expression inside a local file or directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex pattern to match."},
                    "path": {"type": "string", "description": "File or directory to search."},
                },
                "required": ["pattern", "path"],
            },
        },
    },
]


def generate_hermes_config(
    base_url: str = "http://127.0.0.1:8080/v1",
    model: str = "muse-glimmer-1.5-30b",
    *,
    api_key: str = "sg-infer-local",
    reasoning_effort: str = "medium",
    context_length: int = 32768,
    max_tokens: int = 2048,
    temperature: float = 0.0,
) -> dict[str, Any]:
    """Generate drop-in Nous Research Hermes Agent configuration for local ``sg-infer`` serving."""
    clean_url = base_url.rstrip("/")
    return {
        "model": {
            "provider": "custom",
            "default": model,
            "base_url": clean_url,
            "api_key": api_key,
            "context_length": context_length,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "reasoning_effort": reasoning_effort,
            "streaming": True,
            "supports_tools": True,
            "supports_prefix_cache": True,
        },
        "openai": {
            "base_url": clean_url,
            "api_key": api_key,
            "model": model,
        },
        "tool_calling": {
            "enabled": True,
            "parallel_tool_calls": True,
            "streaming_deltas": True,
            "read_only_prefetch_allowlist": [
                "read_file",
                "glob_files",
                "grep_search",
                "stat_path",
            ],
        },
        "telemetry": {
            "endpoint": f"{clean_url}/telemetry",
            "health_endpoint": clean_url.removesuffix("/v1") + "/health",
        },
    }


def format_hermes_config_yaml(
    base_url: str = "http://127.0.0.1:8080/v1",
    model: str = "muse-glimmer-1.5-30b",
    **kwargs: Any,
) -> str:
    """Render drop-in Hermes Agent configuration as YAML ready for ``~/.hermes/config.yaml``."""
    cfg = generate_hermes_config(base_url=base_url, model=model, **kwargs)
    return yaml.safe_dump(cfg, sort_keys=False)


@dataclass
class TurnSmokeResult:
    turn: int
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    prefix_hit_rate: float
    finish_reason: str
    content: str
    reasoning_content: str
    streamed_tool_calls: list[dict[str, Any]] = field(default_factory=list)
    sse_chunk_count: int = 0


@dataclass
class HermesSmokeReport:
    passed: bool
    model: str
    base_url: str
    turns: list[TurnSmokeResult]
    streaming_tool_calls_count: int
    telemetry: dict[str, Any]
    hermes_config: dict[str, Any]
    failure_reasons: list[str] = field(default_factory=list)

    @property
    def turn_hit_rates(self) -> list[float]:
        return [t.prefix_hit_rate for t in self.turns]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "model": self.model,
            "base_url": self.base_url,
            "turn_hit_rates": [round(r, 4) for r in self.turn_hit_rates],
            "streaming_tool_calls_count": self.streaming_tool_calls_count,
            "failure_reasons": self.failure_reasons,
            "turns": [
                {
                    "turn": t.turn,
                    "prompt_tokens": t.prompt_tokens,
                    "cached_tokens": t.cached_tokens,
                    "completion_tokens": t.completion_tokens,
                    "prefix_hit_rate": round(t.prefix_hit_rate, 4),
                    "finish_reason": t.finish_reason,
                    "streamed_tool_calls": t.streamed_tool_calls,
                    "sse_chunk_count": t.sse_chunk_count,
                }
                for t in self.turns
            ],
            "telemetry": self.telemetry,
        }


def _consume_openai_sse_stream(resp: httpx.Response) -> dict[str, Any]:
    """Parse an OpenAI SSE ``text/event-stream`` response into message content, tool_calls, and usage."""
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tc_acc: dict[int, dict[str, Any]] = {}
    finish_reason = "stop"
    usage: dict[str, Any] = {}
    chunk_count = 0

    for line in resp.iter_lines():
        if not line or not line.startswith("data:"):
            continue
        raw = line[len("data:") :].strip()
        if raw == "[DONE]":
            break
        chunk_count += 1
        data = json.loads(raw)
        if data.get("usage"):
            usage = data["usage"]
        choices = data.get("choices") or []
        if not choices:
            continue
        choice = choices[0]
        if choice.get("finish_reason"):
            finish_reason = choice["finish_reason"]
        delta = choice.get("delta") or {}
        if delta.get("reasoning_content"):
            reasoning_parts.append(delta["reasoning_content"])
        if delta.get("content"):
            content_parts.append(delta["content"])
        for tc in delta.get("tool_calls") or []:
            idx = int(tc.get("index", 0))
            slot = tc_acc.setdefault(
                idx,
                {
                    "id": tc.get("id", f"call_{idx}"),
                    "type": "function",
                    "function": {"name": "", "arguments": ""},
                },
            )
            if tc.get("id"):
                slot["id"] = tc["id"]
            fn = tc.get("function") or {}
            if fn.get("name"):
                slot["function"]["name"] += fn["name"]
            if fn.get("arguments"):
                slot["function"]["arguments"] += fn["arguments"]

    tool_calls = [tc_acc[i] for i in sorted(tc_acc)]
    return {
        "content": "".join(content_parts),
        "reasoning_content": "".join(reasoning_parts),
        "tool_calls": tool_calls,
        "finish_reason": finish_reason,
        "usage": usage,
        "chunk_count": chunk_count,
    }


def _execute_local_readonly_tool(name: str, args_json: str) -> str:
    try:
        args = json.loads(args_json) if args_json else {}
    except json.JSONDecodeError:
        args = {}
    path_str = str(args.get("path", ""))
    p = Path(path_str).expanduser() if path_str else None

    if name == "read_file" and p is not None and p.exists() and p.is_file():
        content = p.read_text(encoding="utf-8", errors="replace")[:400]
        return json.dumps({"path": str(p), "snippet": content})
    if name == "stat_path" and p is not None and p.exists():
        st = p.stat()
        return json.dumps({"path": str(p), "exists": True, "size_bytes": st.st_size})
    if name == "grep_search" and p is not None and p.exists() and p.is_file():
        pat = str(args.get("pattern", ""))
        lines = [ln for ln in p.read_text(encoding="utf-8", errors="replace").splitlines() if pat in ln]
        return json.dumps({"path": str(p), "pattern": pat, "matches": lines[:5]})
    return json.dumps({"tool": name, "args": args, "status": "ok"})


def run_multi_turn_agent_smoke(
    app: FastAPI | None = None,
    *,
    base_url: str | None = None,
    model: str = "muse-glimmer-1.5-30b",
    target_file: str | Path | None = None,
    block_size: int = 256,
    min_prefix_hit_rate: float = 0.80,
    reasoning_effort: str = "medium",
) -> HermesSmokeReport:
    """Execute a 3-turn streaming Hermes Agent tool-calling loop verifying >80% prefix hit rate."""
    resolved_target = (
        Path(target_file).expanduser().resolve()
        if target_file is not None
        else Path(__file__).resolve().parent.parent.parent / "pyproject.toml"
    )
    effective_base_url = (base_url or "http://127.0.0.1:8080/v1").rstrip("/")
    hermes_cfg = generate_hermes_config(
        base_url=effective_base_url,
        model=model,
        reasoning_effort=reasoning_effort,
    )

    if app is None and base_url is None:
        backend = MockBackend(
            model_id=model,
            prefix_cache=RadixPrefixCache(block_size=block_size, cold_dir=None, max_ssd_bytes=0),
            prefetcher=SpeculativeToolPrefetcher(),
        )
        app = create_app(backend=backend)

    if app is not None:
        client_cm: Any = TestClient(app)
        api_prefix = "/v1"
    else:
        assert base_url is not None
        client_cm = httpx.Client(base_url=base_url.rstrip("/"), timeout=30.0)
        api_prefix = "" if base_url.rstrip("/").endswith("/v1") else "/v1"

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": DEFAULT_HERMES_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Inspect {resolved_target} and verify project metadata using available read-only tools."
            ),
        },
    ]

    turns: list[TurnSmokeResult] = []
    total_streamed_tool_calls = 0

    with client_cm as client:
        for turn_idx in range(1, 4):
            req_payload = {
                "model": model,
                "messages": messages,
                "tools": DEFAULT_HERMES_TOOLS,
                "stream": True,
                "temperature": 0.0,
                "max_tokens": 256,
                "reasoning_effort": reasoning_effort,
            }
            with client.stream("POST", f"{api_prefix}/chat/completions", json=req_payload) as resp:
                resp.raise_for_status()
                parsed = _consume_openai_sse_stream(resp)

            usage = parsed["usage"]
            p_tok = int(usage.get("prompt_tokens", 0))
            c_tok = int(usage.get("completion_tokens", 0))
            cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
            hit_rate = cached / p_tok if p_tok > 0 else 0.0

            tcs = parsed["tool_calls"]
            total_streamed_tool_calls += len(tcs)
            turns.append(
                TurnSmokeResult(
                    turn=turn_idx,
                    prompt_tokens=p_tok,
                    cached_tokens=cached,
                    completion_tokens=c_tok,
                    prefix_hit_rate=hit_rate,
                    finish_reason=parsed["finish_reason"],
                    content=parsed["content"],
                    reasoning_content=parsed["reasoning_content"],
                    streamed_tool_calls=tcs,
                    sse_chunk_count=parsed["chunk_count"],
                )
            )

            # Append assistant message and execute any tool calls for the next turn
            assistant_msg: dict[str, Any] = {"role": "assistant", "content": parsed["content"]}
            if tcs:
                assistant_msg["tool_calls"] = tcs
            messages.append(assistant_msg)

            if tcs:
                for tc in tcs:
                    fn = tc["function"]
                    result_str = _execute_local_readonly_tool(fn["name"], fn["arguments"])
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "name": fn["name"],
                            "content": result_str,
                        }
                    )
            elif turn_idx < 3:
                messages.append(
                    {
                        "role": "user",
                        "content": f"Please double-check {resolved_target} size and summarize.",
                    }
                )

        tel_resp = client.get(f"{api_prefix}/telemetry")
        tel_resp.raise_for_status()
        telemetry = tel_resp.json()

    failures: list[str] = []
    if len(turns) != 3:
        failures.append(f"Expected 3 turns, got {len(turns)}")
    if total_streamed_tool_calls < 1:
        failures.append("Expected at least 1 streamed tool call across turns")
    for t in turns[1:]:
        if t.prefix_hit_rate <= min_prefix_hit_rate:
            failures.append(
                f"Turn {t.turn} prefix_hit_rate {t.prefix_hit_rate:.3f} <= {min_prefix_hit_rate:.2f} "
                f"(cached={t.cached_tokens}, prompt={t.prompt_tokens})"
            )
    if int(telemetry.get("requests_recorded", 0)) < 3:
        failures.append(
            f"Telemetry recorded only {telemetry.get('requests_recorded')} requests (expected >= 3)"
        )

    return HermesSmokeReport(
        passed=not failures,
        model=model,
        base_url=effective_base_url,
        turns=turns,
        streaming_tool_calls_count=total_streamed_tool_calls,
        telemetry=telemetry,
        hermes_config=hermes_cfg,
        failure_reasons=failures,
    )


# ---------------------------------------------------------------------------
# Live Apple Silicon MLX Multi-Turn Agent & Concurrent Throughput Benchmark
# ---------------------------------------------------------------------------


@dataclass
class LiveTurnMetrics:
    """Measured HTTP streaming metrics for a single turn of the live 5-turn agent benchmark."""

    turn: int
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    prefix_hit_rate: float
    ttft_ms: float
    total_latency_ms: float
    decode_tok_s: float
    finish_reason: str
    content: str
    reasoning_content: str
    streamed_tool_calls: list[dict[str, Any]] = field(default_factory=list)
    parse_valid_calls: int = 0
    schema_valid_calls: int = 0
    sse_chunk_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn": self.turn,
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "completion_tokens": self.completion_tokens,
            "prefix_hit_rate": round(self.prefix_hit_rate, 4),
            "ttft_ms": round(self.ttft_ms, 2),
            "total_latency_ms": round(self.total_latency_ms, 2),
            "decode_tok_s": round(self.decode_tok_s, 2),
            "finish_reason": self.finish_reason,
            "streamed_tool_calls": self.streamed_tool_calls,
            "parse_valid_calls": self.parse_valid_calls,
            "schema_valid_calls": self.schema_valid_calls,
            "sse_chunk_count": self.sse_chunk_count,
        }


@dataclass
class ConcurrencyLevelMetrics:
    """Measured aggregate throughput and latency for a given parallel concurrency level C."""

    concurrency: int
    num_requests: int
    total_completion_tokens: int
    wall_time_s: float
    aggregate_tok_s: float
    mean_latency_ms: float
    p95_latency_ms: float
    per_request_latencies_ms: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "concurrency": self.concurrency,
            "num_requests": self.num_requests,
            "total_completion_tokens": self.total_completion_tokens,
            "wall_time_s": round(self.wall_time_s, 4),
            "aggregate_tok_s": round(self.aggregate_tok_s, 2),
            "mean_latency_ms": round(self.mean_latency_ms, 2),
            "p95_latency_ms": round(self.p95_latency_ms, 2),
            "per_request_latencies_ms": [round(x, 2) for x in self.per_request_latencies_ms],
        }


@dataclass
class LiveAgentBenchmarkReport:
    """Full end-to-end live Apple Silicon HTTP benchmark report (5-turn agent + C=1,2,4)."""

    passed: bool
    model_path: str
    base_url: str
    turns: list[LiveTurnMetrics]
    cold_turn1_ttft_ms: float
    warm_avg_ttft_ms: float
    ttft_speedup: float
    warm_avg_prefix_hit_rate: float
    total_agent_wall_time_s: float
    total_streamed_tool_calls: int
    tool_parse_valid_rate: float
    tool_schema_valid_rate: float
    concurrency_results: list[ConcurrencyLevelMetrics]
    telemetry: dict[str, Any]
    failure_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "model_path": self.model_path,
            "base_url": self.base_url,
            "cold_turn1_ttft_ms": round(self.cold_turn1_ttft_ms, 2),
            "warm_avg_ttft_ms": round(self.warm_avg_ttft_ms, 2),
            "ttft_speedup": round(self.ttft_speedup, 2),
            "warm_avg_prefix_hit_rate": round(self.warm_avg_prefix_hit_rate, 4),
            "total_agent_wall_time_s": round(self.total_agent_wall_time_s, 3),
            "total_streamed_tool_calls": self.total_streamed_tool_calls,
            "tool_parse_valid_rate": round(self.tool_parse_valid_rate, 4),
            "tool_schema_valid_rate": round(self.tool_schema_valid_rate, 4),
            "turns": [t.to_dict() for t in self.turns],
            "concurrency_results": [c.to_dict() for c in self.concurrency_results],
            "telemetry": self.telemetry,
            "failure_reasons": self.failure_reasons,
        }


def _find_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def _consume_openai_sse_stream_timed(
    resp: httpx.Response, t_req_start: float
) -> dict[str, Any]:
    """Parse an OpenAI SSE stream while measuring exact client-side TTFT and total latency."""
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tc_acc: dict[int, dict[str, Any]] = {}
    finish_reason = "stop"
    usage: dict[str, Any] = {}
    chunk_count = 0
    first_token_ts: float | None = None

    for line in resp.iter_lines():
        if not line or not line.startswith("data:"):
            continue
        raw = line[len("data:") :].strip()
        if raw == "[DONE]":
            break
        chunk_count += 1
        data = json.loads(raw)
        if data.get("usage"):
            usage = data["usage"]
        choices = data.get("choices") or []
        if not choices:
            continue
        choice = choices[0]
        if choice.get("finish_reason"):
            finish_reason = choice["finish_reason"]
        delta = choice.get("delta") or {}

        has_token_payload = False
        if delta.get("reasoning_content"):
            reasoning_parts.append(delta["reasoning_content"])
            has_token_payload = True
        if delta.get("content"):
            content_parts.append(delta["content"])
            has_token_payload = True
        for tc in delta.get("tool_calls") or []:
            has_token_payload = True
            idx = int(tc.get("index", 0))
            slot = tc_acc.setdefault(
                idx,
                {
                    "id": tc.get("id", f"call_{idx}"),
                    "type": "function",
                    "function": {"name": "", "arguments": ""},
                },
            )
            if tc.get("id"):
                slot["id"] = tc["id"]
            fn = tc.get("function") or {}
            if fn.get("name"):
                slot["function"]["name"] += fn["name"]
            if fn.get("arguments"):
                slot["function"]["arguments"] += fn["arguments"]

        if has_token_payload and first_token_ts is None:
            first_token_ts = time.perf_counter()

    t_end = time.perf_counter()
    if first_token_ts is None:
        first_token_ts = t_end

    tool_calls = [tc_acc[i] for i in sorted(tc_acc)]
    return {
        "content": "".join(content_parts),
        "reasoning_content": "".join(reasoning_parts),
        "tool_calls": tool_calls,
        "finish_reason": finish_reason,
        "usage": usage,
        "chunk_count": chunk_count,
        "ttft_ms": (first_token_ts - t_req_start) * 1000.0,
        "total_latency_ms": (t_end - t_req_start) * 1000.0,
        "decode_window_s": max(t_end - first_token_ts, 1e-4),
    }


def _validate_streamed_tool_calls_01_calls(
    streamed_calls: Sequence[dict[str, Any]],
    tools: Sequence[dict[str, Any]],
) -> tuple[int, int]:
    """Validate streamed OpenAI tool calls using ``01-calls`` strict parse + JSON Schema checks."""
    parse_valid = 0
    schema_valid = 0
    for idx, tc in enumerate(streamed_calls):
        fn = tc.get("function") or {}
        name = str(fn.get("name", "")).strip()
        raw_args = fn.get("arguments", "")
        if not name:
            continue
        try:
            parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except json.JSONDecodeError:
            continue
        if not isinstance(parsed_args, dict):
            continue
        parse_valid += 1
        tc_res = ToolCallResult(
            id=str(tc.get("id", f"call_{idx}")),
            name=name,
            arguments=parsed_args,
            dialect="json",
        )
        ok, _ = validate_tool_call_schema(tc_res, tools)
        if ok:
            schema_valid += 1
    return parse_valid, schema_valid


def _build_live_agent_system_prompt(repo_root: Path) -> str:
    """Build a realistic Hermes coding-agent system prompt embedding a real repo snippet."""
    snippet_file = repo_root / "sg_infer" / "config.py"
    if snippet_file.exists():
        repo_snippet = snippet_file.read_text(encoding="utf-8", errors="replace")[:1800]
    else:
        repo_snippet = "# sg-infer Apple Silicon MLX serving engine workspace"
    return (
        f"{DEFAULT_HERMES_SYSTEM_PROMPT}\n\n"
        "Workspace Reference Snippet (sg_infer/config.py):\n"
        "```python\n"
        f"{repo_snippet}\n"
        "```\n"
        "When the user asks you to call a specific read-only tool, call it immediately with "
        "exact JSON arguments matching the tool schema."
    )


def run_live_model_agent_benchmark(
    model_path: str | Path,
    host: str = "127.0.0.1",
    port: int = 0,
    num_turns: int = 5,
    concurrency_levels: Sequence[int] = (1, 2, 4),
    *,
    block_size: int = 256,
    max_tokens_per_turn: int = 160,
    concurrent_max_tokens: int = 48,
    target_file: str | Path | None = None,
    backend: MLXLocalBackend | None = None,
) -> LiveAgentBenchmarkReport:
    """Spin up a live loopback ``MLXLocalBackend`` FastAPI/Uvicorn server and benchmark:

    1. A realistic multi-turn (default 5-turn) agentic coding & streaming tool-calling loop
       measuring Cold Turn-1 TTFT vs Warm Turn-2..N TTFT, prefix KV cache hit rate, end-to-end
       wall-clock time-to-action, and ``01-calls`` streaming tool-call parse & schema validity.
    2. Concurrent continuous batching throughput across ``concurrency_levels`` (default C=1,2,4)
       measuring aggregate tok/s and per-request latencies over live loopback HTTP.
    """
    repo_root = Path(__file__).resolve().parent.parent.parent
    resolved_target = (
        Path(target_file).expanduser().resolve()
        if target_file is not None
        else (repo_root / "pyproject.toml").resolve()
    )
    resolved_model = resolve_local_model(str(model_path))
    model_str = str(resolved_model) if resolved_model is not None else str(model_path)

    max_c = max((int(c) for c in concurrency_levels), default=4)
    owns_backend = backend is None
    active_backend = backend
    if active_backend is None:
        active_backend = MLXLocalBackend(
            model_path=model_str,
            prefix_cache=RadixPrefixCache(
                block_size=block_size,
                cold_dir=None,
                max_ssd_bytes=0,
            ),
            prefetcher=SpeculativeToolPrefetcher(root_dir=repo_root),
            max_batch_size=max(4, max_c),
        )

    actual_port = int(port) if port and port > 0 else _find_free_port(host)
    base_url = f"http://{host}:{actual_port}"
    app = create_app(backend=active_backend)

    uv_config = uvicorn.Config(
        app,
        host=host,
        port=actual_port,
        log_level="error",
        access_log=False,
    )
    server = uvicorn.Server(uv_config)
    server_thread = threading.Thread(
        target=server.run,
        name="sg-live-bench-uvicorn",
        daemon=True,
    )
    server_thread.start()

    try:
        # Wait until live Uvicorn HTTP server accepts /health
        deadline = time.perf_counter() + 20.0
        ready = False
        with httpx.Client(base_url=base_url, timeout=5.0) as probe_client:
            while time.perf_counter() < deadline:
                if not server_thread.is_alive():
                    raise RuntimeError("Live Uvicorn server thread exited unexpectedly during startup")
                try:
                    r = probe_client.get("/health")
                    if r.status_code == 200:
                        ready = True
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(0.05)
        if not ready:
            raise TimeoutError(f"Live Uvicorn server failed to start on {base_url}")

        # Clean tiny Metal shader JIT warmup (single + 2-way batch), then clear prefix cache so Turn 1 is cold!
        def _warm_req(tag: str) -> None:
            with httpx.Client(base_url=base_url, timeout=120.0) as wc:
                r = wc.post(
                    "/v1/chat/completions",
                    json={
                        "model": active_backend.model_id,
                        "messages": [{"role": "user", "content": tag}],
                        "max_tokens": 2,
                        "temperature": 0.0,
                    },
                )
                r.raise_for_status()

        _warm_req("ok")
        if max_c >= 2:
            warm_bar = threading.Barrier(2)

            def _warm_batch(tag: str) -> None:
                warm_bar.wait()
                _warm_req(tag)

            with ThreadPoolExecutor(max_workers=2) as wp:
                futs = [wp.submit(_warm_batch, f"w{i}") for i in range(2)]
                for f in futs:
                    f.result()
        active_backend.prefix_cache.clear()

        # ------------------------------------------------------------------
        # Part 1: Realistic 5-Turn Agentic Coding & Tool-Calling Loop
        # ------------------------------------------------------------------
        system_prompt = _build_live_agent_system_prompt(repo_root)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    f"Call read_file on {resolved_target} to inspect the project configuration."
                ),
            },
        ]

        followup_prompts = [
            f"Now call stat_path on {resolved_target} to verify its exact byte size.",
            f"Now call grep_search with pattern 'sg-infer' on {resolved_target}.",
            "Analyze the tool results concisely.",
            "Give a concise 2-sentence engineering summary of what you found.",
        ]
        followup_idx = 0

        turns: list[LiveTurnMetrics] = []
        total_streamed_calls = 0
        total_parse_valid = 0
        total_schema_valid = 0

        t_agent_start = time.perf_counter()
        with httpx.Client(base_url=base_url, timeout=120.0) as client:
            for turn_idx in range(1, max(1, int(num_turns)) + 1):
                is_final_turn = turn_idx == num_turns
                last_role = messages[-1].get("role", "user")
                req_payload: dict[str, Any] = {
                    "model": active_backend.model_id,
                    "messages": messages,
                    "tools": DEFAULT_HERMES_TOOLS,
                    "stream": True,
                    "temperature": 0.0,
                    "max_tokens": int(max_tokens_per_turn),
                }
                if is_final_turn:
                    req_payload["tool_choice"] = "none"
                elif turn_idx == 1:
                    # Exercise forced JumpForwardController on Turn 1 read_file inspection
                    req_payload["tool_choice"] = {
                        "type": "function",
                        "function": {"name": "read_file"},
                    }
                elif turn_idx == 3 and last_role == "user":
                    # Exercise forced JumpForwardController across multi-tool menu on Turn 3
                    req_payload["tool_choice"] = "required"
                else:
                    # Exercise zero-overhead LazyToolGrammarController on reasoning/analysis turns
                    req_payload["tool_choice"] = "auto"

                t_req0 = time.perf_counter()
                with client.stream("POST", "/v1/chat/completions", json=req_payload) as resp:
                    resp.raise_for_status()
                    parsed = _consume_openai_sse_stream_timed(resp, t_req0)

                usage = parsed["usage"]
                p_tok = int(usage.get("prompt_tokens", 0))
                c_tok = int(usage.get("completion_tokens", 0))
                cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
                hit_rate = (cached / p_tok) if p_tok > 0 else 0.0
                dec_tok_s = (c_tok / parsed["decode_window_s"]) if c_tok > 0 else 0.0

                tcs = parsed["tool_calls"]
                pv, sv = _validate_streamed_tool_calls_01_calls(tcs, DEFAULT_HERMES_TOOLS)
                total_streamed_calls += len(tcs)
                total_parse_valid += pv
                total_schema_valid += sv

                turns.append(
                    LiveTurnMetrics(
                        turn=turn_idx,
                        prompt_tokens=p_tok,
                        cached_tokens=cached,
                        completion_tokens=c_tok,
                        prefix_hit_rate=hit_rate,
                        ttft_ms=parsed["ttft_ms"],
                        total_latency_ms=parsed["total_latency_ms"],
                        decode_tok_s=dec_tok_s,
                        finish_reason=parsed["finish_reason"],
                        content=parsed["content"],
                        reasoning_content=parsed["reasoning_content"],
                        streamed_tool_calls=tcs,
                        parse_valid_calls=pv,
                        schema_valid_calls=sv,
                        sse_chunk_count=parsed["chunk_count"],
                    )
                )

                assistant_msg: dict[str, Any] = {"role": "assistant", "content": parsed["content"]}
                if tcs:
                    assistant_msg["tool_calls"] = tcs
                messages.append(assistant_msg)

                if turn_idx < num_turns:
                    if tcs:
                        for tc in tcs:
                            fn = tc["function"]
                            res_str = _execute_local_readonly_tool(fn["name"], fn["arguments"])
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": tc["id"],
                                    "name": fn["name"],
                                    "content": res_str,
                                }
                            )
                    else:
                        prompt_text = (
                            followup_prompts[followup_idx]
                            if followup_idx < len(followup_prompts)
                            else "Summarize the workspace findings concisely."
                        )
                        followup_idx += 1
                        messages.append({"role": "user", "content": prompt_text})

        total_agent_wall_s = time.perf_counter() - t_agent_start

        # ------------------------------------------------------------------
        # Part 2: Concurrent Continuous Batching Benchmark (C = 1, 2, 4)
        # ------------------------------------------------------------------
        concurrency_results: list[ConcurrencyLevelMetrics] = []
        for c_level in concurrency_levels:
            c = max(1, int(c_level))
            barrier = threading.Barrier(c)

            def _run_concurrent_req(req_idx: int, c_val: int = c, b: threading.Barrier = barrier) -> tuple[int, float]:
                prompt = (
                    f"Concisely explain Apple Silicon Metal unified memory optimization topic "
                    f"#{req_idx + 1} for batch concurrency C={c_val}."
                )
                with httpx.Client(base_url=base_url, timeout=120.0) as local_client:
                    b.wait()
                    t0 = time.perf_counter()
                    r = local_client.post(
                        "/v1/chat/completions",
                        json={
                            "model": active_backend.model_id,
                            "messages": [{"role": "user", "content": prompt}],
                            "max_tokens": int(concurrent_max_tokens),
                            "temperature": 0.0,
                            "stream": False,
                        },
                    )
                    r.raise_for_status()
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    body = r.json()
                    comp_toks = int((body.get("usage") or {}).get("completion_tokens", 0))
                    return comp_toks, dt_ms

            with ThreadPoolExecutor(max_workers=c) as pool:
                t_batch0 = time.perf_counter()
                futs = [pool.submit(_run_concurrent_req, i) for i in range(c)]
                pairs = [f.result() for f in futs]
                wall_s = max(time.perf_counter() - t_batch0, 1e-4)

            tot_toks = sum(p[0] for p in pairs)
            lats = [p[1] for p in pairs]
            sorted_lats = sorted(lats)
            mean_lat = sum(lats) / len(lats) if lats else 0.0
            p95_lat = sorted_lats[min(int(0.95 * len(sorted_lats)), len(sorted_lats) - 1)] if sorted_lats else 0.0
            concurrency_results.append(
                ConcurrencyLevelMetrics(
                    concurrency=c,
                    num_requests=c,
                    total_completion_tokens=tot_toks,
                    wall_time_s=wall_s,
                    aggregate_tok_s=tot_toks / wall_s,
                    mean_latency_ms=mean_lat,
                    p95_latency_ms=p95_lat,
                    per_request_latencies_ms=lats,
                )
            )

        with httpx.Client(base_url=base_url, timeout=10.0) as client:
            tel_resp = client.get("/v1/telemetry")
            tel_resp.raise_for_status()
            telemetry = tel_resp.json()

    finally:
        server.should_exit = True
        server_thread.join(timeout=5.0)
        if owns_backend:
            active_backend.close()

    cold_ttft = turns[0].ttft_ms if turns else 0.0
    warm_turns = turns[1:] if len(turns) > 1 else []
    warm_avg_ttft = (
        sum(t.ttft_ms for t in warm_turns) / len(warm_turns) if warm_turns else cold_ttft
    )
    ttft_speedup = (cold_ttft / warm_avg_ttft) if warm_avg_ttft > 0.0 else 1.0
    warm_avg_hit = (
        sum(t.prefix_hit_rate for t in warm_turns) / len(warm_turns) if warm_turns else 0.0
    )
    parse_rate = (total_parse_valid / total_streamed_calls) if total_streamed_calls > 0 else 1.0
    schema_rate = (total_schema_valid / total_streamed_calls) if total_streamed_calls > 0 else 1.0

    failures: list[str] = []
    if len(turns) != int(num_turns):
        failures.append(f"Expected {num_turns} turns, got {len(turns)}")
    if warm_turns and warm_avg_hit < 0.75:
        failures.append(f"Warm average prefix hit rate {warm_avg_hit:.3f} < 0.75")
    if total_streamed_calls < 1:
        failures.append("Expected at least 1 streamed tool call across agent turns")
    if total_streamed_calls > 0 and schema_rate < 1.0:
        failures.append(
            f"Streaming tool-call schema validity {schema_rate:.3f} < 1.0 "
            f"({total_schema_valid}/{total_streamed_calls})"
        )
    if any(c.total_completion_tokens <= 0 for c in concurrency_results):
        failures.append("One or more concurrency levels produced 0 completion tokens")

    return LiveAgentBenchmarkReport(
        passed=not failures,
        model_path=model_str,
        base_url=base_url,
        turns=turns,
        cold_turn1_ttft_ms=cold_ttft,
        warm_avg_ttft_ms=warm_avg_ttft,
        ttft_speedup=ttft_speedup,
        warm_avg_prefix_hit_rate=warm_avg_hit,
        total_agent_wall_time_s=total_agent_wall_s,
        total_streamed_tool_calls=total_streamed_calls,
        tool_parse_valid_rate=parse_rate,
        tool_schema_valid_rate=schema_rate,
        concurrency_results=concurrency_results,
        telemetry=telemetry,
        failure_reasons=failures,
    )
