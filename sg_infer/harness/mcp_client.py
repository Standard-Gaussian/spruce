"""Zero-dependency Model Context Protocol (MCP) local stdio client (JSON-RPC 2.0).

Speaks newline-delimited JSON-RPC 2.0 over a local subprocess's ``stdin``/``stdout``:
  * ``initialize`` -> ``notifications/initialized``
  * ``tools/list`` (with ``nextCursor`` pagination)
  * ``tools/call``

Converts discovered MCP ``inputSchema`` definitions into deterministic, ``llguidance``-compatible
OpenAI function-calling tool schemas prefixed cleanly as ``mcp_<server>_<tool>`` and binds them
directly into ``ToolRegistry`` so ``SGAgent`` executes local MCP tools identically to built-in
tools with full grammar-constrained jump-forward decoding.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
from collections import deque
from collections.abc import Sequence
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sg_infer.harness.tools import (
    ToolHandlerOutput,
    ToolRegistry,
    ToolSpec,
    canonicalize_json_schema,
)

DEFAULT_MCP_PROTOCOL_VERSION = "2024-11-05"
_INVALID_IDENT_RE = re.compile(r"[^A-Za-z0-9_-]+")
_MULTI_UNDERSCORE_RE = re.compile(r"_+")


# ---------------------------------------------------------------------------
# Exceptions & Dataclasses
# ---------------------------------------------------------------------------


class MCPError(RuntimeError):
    """Base error raised for MCP transport, lifecycle, or JSON-RPC failures."""

    def __init__(self, message: str, *, code: int | None = None, data: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.data = data


class MCPProtocolError(MCPError):
    """Raised when an MCP server returns an invalid or unexpected JSON-RPC payload."""


class MCPTimeoutError(MCPError, TimeoutError):
    """Raised when an MCP JSON-RPC request exceeds its timeout."""


@dataclass(frozen=True)
class MCPToolDefinition:
    """Normalized representation of a tool returned by ``tools/list``."""

    name: str
    description: str
    input_schema: dict[str, Any]
    annotations: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MCPToolCallResult:
    """Structured result returned by ``tools/call``."""

    tool_name: str
    ok: bool
    output: str
    is_error: bool = False
    content: list[dict[str, Any]] = field(default_factory=list)
    structured_content: Any = None


# ---------------------------------------------------------------------------
# Naming & Formatting Helpers
# ---------------------------------------------------------------------------


def _sanitize_ident(raw: str, *, fallback: str) -> str:
    cleaned = _INVALID_IDENT_RE.sub("_", raw.strip().lower())
    cleaned = _MULTI_UNDERSCORE_RE.sub("_", cleaned).strip("_-")
    return cleaned or fallback


def _format_mcp_content(result: dict[str, Any]) -> tuple[str, list[dict[str, Any]], Any]:
    """Extract clean deterministic text output from an MCP ``tools/call`` result payload."""
    raw_content = result.get("content")
    structured = result.get("structuredContent")
    blocks: list[dict[str, Any]] = []
    text_parts: list[str] = []

    if isinstance(raw_content, list):
        for item in raw_content:
            if not isinstance(item, dict):
                text_parts.append(str(item))
                continue
            blocks.append(item)
            ctype = item.get("type")
            if ctype == "text" and isinstance(item.get("text"), str):
                text_parts.append(item["text"])
            elif ctype == "resource" and isinstance(item.get("resource"), dict):
                res = item["resource"]
                if isinstance(res.get("text"), str):
                    text_parts.append(res["text"])
                else:
                    text_parts.append(json.dumps(res, sort_keys=True, default=str))
            else:
                text_parts.append(json.dumps(item, sort_keys=True, default=str))

    if text_parts:
        return "\n".join(text_parts), blocks, structured
    if structured is not None:
        return json.dumps(structured, sort_keys=True, default=str), blocks, structured
    return json.dumps(result, sort_keys=True, default=str), blocks, structured


# ---------------------------------------------------------------------------
# Local Stdio MCP Client
# ---------------------------------------------------------------------------


class MCPStdioClient:
    """Thread-safe local stdio MCP client speaking newline-delimited JSON-RPC 2.0."""

    def __init__(
        self,
        command: Sequence[str],
        *,
        server_name: str = "default",
        cwd: str | Path | None = None,
        env: dict[str, str] | None = None,
        timeout_s: float = 30.0,
        protocol_version: str = DEFAULT_MCP_PROTOCOL_VERSION,
        client_name: str = "sg-harness",
        client_version: str = "0.1.0",
    ) -> None:
        cmd_list = [str(part) for part in command]
        if not cmd_list:
            raise ValueError("MCPStdioClient command must be a non-empty sequence.")
        if timeout_s <= 0:
            raise ValueError("timeout_s must be > 0")

        self.command: tuple[str, ...] = tuple(cmd_list)
        self.server_name: str = _sanitize_ident(server_name, fallback="server")
        self.cwd: Path | None = Path(cwd).expanduser().resolve() if cwd is not None else None
        self.env: dict[str, str] | None = dict(env) if env is not None else None
        self.timeout_s: float = float(timeout_s)
        self.protocol_version: str = protocol_version
        self.client_name: str = client_name
        self.client_version: str = client_version

        self._lifecycle_lock = threading.RLock()
        self._write_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._next_id = 0
        self._pending: dict[int, Future[Any]] = {}

        self._proc: subprocess.Popen[bytes] | None = None
        self._stdout_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._stderr_lines: deque[str] = deque(maxlen=200)
        self._notifications: deque[dict[str, Any]] = deque(maxlen=200)

        self._init_result: dict[str, Any] = {}
        self._cached_tools: list[MCPToolDefinition] = []
        self._prefixed_to_raw: dict[str, str] = {}

    @property
    def is_running(self) -> bool:
        proc = self._proc
        return proc is not None and proc.poll() is None

    @property
    def server_info(self) -> dict[str, Any]:
        info = self._init_result.get("serverInfo")
        return dict(info) if isinstance(info, dict) else {}

    @property
    def server_capabilities(self) -> dict[str, Any]:
        caps = self._init_result.get("capabilities")
        return dict(caps) if isinstance(caps, dict) else {}

    @property
    def recent_stderr(self) -> list[str]:
        return list(self._stderr_lines)

    @property
    def notifications(self) -> list[dict[str, Any]]:
        return list(self._notifications)

    def __enter__(self) -> MCPStdioClient:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def start(self) -> dict[str, Any]:
        """Launch the MCP server subprocess and complete the JSON-RPC 2.0 handshake."""
        with self._lifecycle_lock:
            if self.is_running and self._init_result:
                return dict(self._init_result)

            # Clean up any prior exited process state.
            if self._proc is not None:
                self.close()

            proc_env = os.environ.copy()
            if self.env:
                proc_env.update(self.env)

            self._stderr_lines.clear()
            self._notifications.clear()
            self._cached_tools = []
            self._prefixed_to_raw = {}

            self._proc = subprocess.Popen(
                list(self.command),
                cwd=str(self.cwd) if self.cwd is not None else None,
                env=proc_env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )

            self._stdout_thread = threading.Thread(
                target=self._stdout_reader_loop,
                args=(self._proc,),
                name=f"sg-mcp-stdout-{self.server_name}",
                daemon=True,
            )
            self._stderr_thread = threading.Thread(
                target=self._stderr_reader_loop,
                args=(self._proc,),
                name=f"sg-mcp-stderr-{self.server_name}",
                daemon=True,
            )
            self._stdout_thread.start()
            self._stderr_thread.start()

            try:
                init_result = self.request(
                    "initialize",
                    {
                        "protocolVersion": self.protocol_version,
                        "capabilities": {},
                        "clientInfo": {
                            "name": self.client_name,
                            "version": self.client_version,
                        },
                    },
                )
                if not isinstance(init_result, dict):
                    raise MCPProtocolError(
                        f"MCP server {self.server_name!r} returned non-object initialize result."
                    )
                self._init_result = init_result
                self.notify("notifications/initialized", {})
                return dict(self._init_result)
            except Exception:
                self.close()
                raise

    def close(self) -> None:
        """Gracefully shut down the MCP server subprocess and fail any pending requests."""
        with self._lifecycle_lock:
            proc = self._proc
            self._proc = None
            stdout_thread = self._stdout_thread
            stderr_thread = self._stderr_thread
            self._stdout_thread = None
            self._stderr_thread = None

        self._fail_all_pending(MCPError(f"MCP client {self.server_name!r} closed."))

        if proc is not None:
            try:
                if proc.stdin is not None and not proc.stdin.closed:
                    proc.stdin.close()
            except OSError:
                pass

            if proc.poll() is None:
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        proc.wait(timeout=1.5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        try:
                            proc.wait(timeout=1.0)
                        except subprocess.TimeoutExpired:
                            pass

            for pipe in (proc.stdout, proc.stderr):
                try:
                    if pipe is not None and not pipe.closed:
                        pipe.close()
                except OSError:
                    pass

        for thread in (stdout_thread, stderr_thread):
            if thread is not None and thread.is_alive() and thread is not threading.current_thread():
                thread.join(timeout=1.0)

    def _fail_all_pending(self, exc: Exception) -> None:
        with self._pending_lock:
            pending = list(self._pending.values())
            self._pending.clear()
        for fut in pending:
            if not fut.done():
                fut.set_exception(exc)

    def _stderr_reader_loop(self, proc: subprocess.Popen[bytes]) -> None:
        pipe = proc.stderr
        if pipe is None:
            return
        try:
            for raw in pipe:
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                if line:
                    self._stderr_lines.append(line)
        except OSError:
            pass

    def _stdout_reader_loop(self, proc: subprocess.Popen[bytes]) -> None:
        pipe = proc.stdout
        if pipe is None:
            return
        try:
            for raw in pipe:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    # Ignore stray non-JSON diagnostic output on stdout.
                    continue
                if not isinstance(msg, dict):
                    continue

                if "id" in msg and msg["id"] is not None:
                    req_id = msg["id"]
                    with self._pending_lock:
                        fut = self._pending.pop(req_id, None)
                    if fut is None or fut.done():
                        continue
                    err = msg.get("error")
                    if isinstance(err, dict):
                        fut.set_exception(
                            MCPError(
                                str(err.get("message", "Unknown MCP JSON-RPC error")),
                                code=err.get("code") if isinstance(err.get("code"), int) else None,
                                data=err.get("data"),
                            )
                        )
                    elif err is not None:
                        fut.set_exception(MCPError(str(err)))
                    else:
                        fut.set_result(msg.get("result"))
                elif "method" in msg:
                    self._notifications.append(msg)
        except OSError:
            pass
        finally:
            rc = proc.poll()
            tail = " | ".join(list(self._stderr_lines)[-5:])
            detail = f" stderr: {tail}" if tail else ""
            self._fail_all_pending(
                MCPError(
                    f"MCP server {self.server_name!r} closed stdout unexpectedly "
                    f"(exit_code={rc}).{detail}"
                )
            )

    def _send_message(self, payload: dict[str, Any]) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.poll() is not None:
            raise MCPError(f"MCP server {self.server_name!r} is not running.")
        encoded = (json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")
        with self._write_lock:
            try:
                proc.stdin.write(encoded)
                proc.stdin.flush()
            except OSError as exc:
                raise MCPError(
                    f"Failed writing to MCP server {self.server_name!r} stdin: {exc}"
                ) from exc

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        """Send a JSON-RPC 2.0 notification (no response expected)."""
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self._send_message(msg)

    def request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
    ) -> Any:
        """Send a JSON-RPC 2.0 request and await its matched response."""
        wait_timeout = self.timeout_s if timeout_s is None else float(timeout_s)
        fut: Future[Any] = Future()
        with self._pending_lock:
            self._next_id += 1
            req_id = self._next_id
            self._pending[req_id] = fut

        msg: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
        }
        if params is not None:
            msg["params"] = params

        try:
            self._send_message(msg)
        except Exception:
            with self._pending_lock:
                self._pending.pop(req_id, None)
            raise

        try:
            return fut.result(timeout=wait_timeout)
        except FutureTimeoutError as exc:
            with self._pending_lock:
                self._pending.pop(req_id, None)
            raise MCPTimeoutError(
                f"MCP request {method!r} on server {self.server_name!r} "
                f"timed out after {wait_timeout:.1f}s."
            ) from exc

    def list_tools(self) -> list[MCPToolDefinition]:
        """Call ``tools/list`` (following pagination) and return sorted tool definitions."""
        if not self.is_running:
            raise MCPError(f"MCP server {self.server_name!r} is not started. Call start() first.")

        collected: list[MCPToolDefinition] = []
        cursor: str | None = None
        seen_cursors: set[str] = set()

        for _ in range(100):  # Guard against buggy infinite pagination loops
            params: dict[str, Any] = {"cursor": cursor} if cursor is not None else {}
            result = self.request("tools/list", params)
            if not isinstance(result, dict):
                raise MCPProtocolError(
                    f"MCP server {self.server_name!r} returned invalid tools/list payload."
                )

            raw_tools = result.get("tools", [])
            if not isinstance(raw_tools, list):
                raise MCPProtocolError(
                    f"MCP server {self.server_name!r} tools/list 'tools' field must be a list."
                )

            for item in raw_tools:
                if not isinstance(item, dict):
                    continue
                name = item.get("name")
                if not isinstance(name, str) or not name.strip():
                    continue
                desc = str(item.get("description") or "")
                raw_schema = item.get("inputSchema") or item.get("input_schema") or {}
                schema = canonicalize_json_schema(raw_schema if isinstance(raw_schema, dict) else {})
                annotations = item.get("annotations")
                collected.append(
                    MCPToolDefinition(
                        name=name.strip(),
                        description=desc,
                        input_schema=schema,
                        annotations=dict(annotations) if isinstance(annotations, dict) else {},
                    )
                )

            next_cursor = result.get("nextCursor")
            if isinstance(next_cursor, str) and next_cursor and next_cursor not in seen_cursors:
                seen_cursors.add(next_cursor)
                cursor = next_cursor
            else:
                break

        collected.sort(key=lambda t: t.name)
        self._cached_tools = collected
        return list(collected)

    def _build_prefixed_mapping(
        self,
        tools: Sequence[MCPToolDefinition],
    ) -> list[tuple[str, MCPToolDefinition]]:
        """Assign deterministic, collision-free ``mcp_<server>_<tool>`` names."""
        used: set[str] = set()
        paired: list[tuple[str, MCPToolDefinition]] = []

        for tool in sorted(tools, key=lambda t: t.name):
            tool_slug = _sanitize_ident(tool.name, fallback="tool")
            base_name = f"mcp_{self.server_name}_{tool_slug}"
            candidate = base_name
            suffix = 2
            while candidate in used:
                candidate = f"{base_name}_{suffix}"
                suffix += 1
            used.add(candidate)
            paired.append((candidate, tool))

        paired.sort(key=lambda item: item[0])
        self._prefixed_to_raw = {prefixed: tool.name for prefixed, tool in paired}
        return paired

    def prefixed_tool_name(self, raw_tool_name: str) -> str:
        """Compute the canonical ``mcp_<server>_<tool>`` name for an MCP tool."""
        for prefixed, raw in self._prefixed_to_raw.items():
            if raw == raw_tool_name:
                return prefixed
        tool_slug = _sanitize_ident(raw_tool_name, fallback="tool")
        return f"mcp_{self.server_name}_{tool_slug}"

    def discover_openai_tools(self, *, refresh: bool = True) -> list[dict[str, Any]]:
        """Convert MCP ``inputSchema`` definitions into deterministic OpenAI tool schemas.

        Output is sorted deterministically by prefixed tool name and property keys for
        ``RadixPrefixCache`` stability and 100% ``llguidance`` ``ToolGrammarCompiler``
        compatibility.
        """
        tools = self.list_tools() if (refresh or not self._cached_tools) else list(self._cached_tools)
        paired = self._build_prefixed_mapping(tools)

        openai_tools: list[dict[str, Any]] = []
        for prefixed_name, tool in paired:
            description = (
                tool.description
                if tool.description
                else f"MCP tool '{tool.name}' provided by server '{self.server_name}'."
            )
            openai_tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": prefixed_name,
                        "description": description,
                        "parameters": canonicalize_json_schema(tool.input_schema),
                    },
                }
            )
        return openai_tools

    def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
    ) -> MCPToolCallResult:
        """Execute a tool on the MCP server via ``tools/call``."""
        if not self.is_running:
            raise MCPError(f"MCP server {self.server_name!r} is not started. Call start() first.")

        raw_name = self._prefixed_to_raw.get(tool_name, tool_name)
        result = self.request(
            "tools/call",
            {
                "name": raw_name,
                "arguments": dict(arguments) if arguments is not None else {},
            },
            timeout_s=timeout_s,
        )
        if not isinstance(result, dict):
            raise MCPProtocolError(
                f"MCP server {self.server_name!r} returned non-object tools/call result."
            )

        is_error = bool(result.get("isError", False))
        text, content_blocks, structured = _format_mcp_content(result)
        return MCPToolCallResult(
            tool_name=raw_name,
            ok=not is_error,
            output=text,
            is_error=is_error,
            content=content_blocks,
            structured_content=structured,
        )

    def register_into_registry(
        self,
        registry: ToolRegistry,
        read_only_tools: set[str] | None = None,
        *,
        overwrite: bool = False,
    ) -> list[str]:
        """Bind all discovered MCP tools directly into ``registry`` as first-class ``ToolSpec``s.

        Tools are classified as mutating by default unless their raw MCP name or prefixed
        ``mcp_<server>_<tool>`` name is explicitly included in ``read_only_tools``.
        """
        tools = self.list_tools()
        paired = self._build_prefixed_mapping(tools)
        ro_set = set(read_only_tools) if read_only_tools is not None else set()

        registered_names: list[str] = []
        for prefixed_name, tool in paired:
            is_read_only = (tool.name in ro_set) or (prefixed_name in ro_set)
            description = (
                tool.description
                if tool.description
                else f"MCP tool '{tool.name}' provided by server '{self.server_name}'."
            )

            def _make_handler(bound_raw_name: str) -> Any:
                def _handler(args: dict[str, Any]) -> ToolHandlerOutput:
                    res = self.call_tool(bound_raw_name, args)
                    if res.ok:
                        return ToolHandlerOutput(output=res.output, ok=True)
                    return ToolHandlerOutput(
                        output=res.output,
                        ok=False,
                        error=res.output or f"MCP tool {bound_raw_name!r} returned isError=true.",
                    )

                return _handler

            spec = ToolSpec(
                name=prefixed_name,
                description=description,
                parameters=canonicalize_json_schema(tool.input_schema),
                handler=_make_handler(tool.name),
                read_only=is_read_only,
                source=f"mcp:{self.server_name}",
            )
            registry.register(spec, overwrite=overwrite)
            registered_names.append(prefixed_name)

        return registered_names


__all__ = [
    "DEFAULT_MCP_PROTOCOL_VERSION",
    "MCPError",
    "MCPProtocolError",
    "MCPStdioClient",
    "MCPTimeoutError",
    "MCPToolCallResult",
    "MCPToolDefinition",
]
