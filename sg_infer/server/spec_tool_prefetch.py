"""Speculative Read-Only Tool Pre-Execution (``SpeculativeToolPrefetcher``).

During streaming generation, detects completed ``<atem:invoke ...>...</atem:invoke>`` (XML_ATEM)
and ``<tool_call>...</tool_call>`` (Hermes/Qwen JSON) blocks *before* the assistant turn ends
and asynchronously dispatches strictly allowlisted pure read-only local tools on a bounded
``ThreadPoolExecutor``. Disk/search I/O overlaps with remaining LLM token generation, shaving
real wall-clock latency off multi-turn agentic loops while strictly refusing mutating tools.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sg_infer.types import ToolCallResult

DEFAULT_READONLY_ALLOWLIST: frozenset[str] = frozenset(
    {
        "read_file",
        "glob_files",
        "grep_search",
        "stat_path",
    }
)

# Explicit hard denylist of mutating / side-effecting tool names that must NEVER be prefetched
MUTATING_TOOL_DENYLIST: frozenset[str] = frozenset(
    {
        "write_file",
        "edit_file",
        "create_file",
        "patch_file",
        "delete",
        "delete_file",
        "remove_file",
        "unlink",
        "move_file",
        "rename_file",
        "run_command",
        "execute_command",
        "bash",
        "shell",
        "exec",
        "terminal",
        "git_commit",
        "git_push",
        "http_post",
        "http_put",
        "http_delete",
    }
)

_ATEM_INVOKE_RE = re.compile(
    r"<(?:atem:)?invoke\s+name=[\"']([^\"']+)[\"'][^>]*>(.*?)</(?:atem:)?invoke>",
    re.DOTALL,
)
_ATEM_PARAM_RE = re.compile(
    r"<(?:atem:)?parameter\s+name=[\"']([^\"']+)[\"'][^>]*>(.*?)</(?:atem:)?parameter>",
    re.DOTALL,
)
_JSON_TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*(\{.*?\})\s*</tool_call>",
    re.DOTALL,
)


def _canonical_args_key(name: str, arguments: dict[str, Any]) -> str:
    return f"{name}:{json.dumps(arguments, sort_keys=True, separators=(',', ':'), default=str)}"


def _parse_atem_value(raw: str) -> Any:
    stripped = raw.strip()
    if not stripped:
        return ""
    if stripped in ("true", "false", "null") or stripped[0] in ("{", "["):
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return stripped
    # Parse integers / floats cleanly without corrupting file paths or leading-zero codes
    if re.fullmatch(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?", stripped):
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return stripped
    return stripped


def extract_completed_tool_calls(
    text: str,
    start_offset: int = 0,
    call_counter_start: int = 0,
) -> tuple[list[ToolCallResult], int]:
    """Scan ``text[start_offset:]`` for completed XML_ATEM and JSON ``<tool_call>`` blocks.

    Returns ``(calls, new_offset)`` where ``new_offset`` points immediately after the last
    completed tool call block (or stays at ``start_offset`` if none completed yet).
    """
    window = text[start_offset:]
    if not window:
        return [], start_offset

    matches: list[tuple[int, int, str, re.Match[str]]] = []
    for m in _ATEM_INVOKE_RE.finditer(window):
        matches.append((m.start(), m.end(), "xml_atem", m))
    for m in _JSON_TOOL_CALL_RE.finditer(window):
        matches.append((m.start(), m.end(), "json", m))

    if not matches:
        return [], start_offset

    matches.sort(key=lambda item: item[0])
    results: list[ToolCallResult] = []
    max_end = 0
    counter = call_counter_start

    for start, end, dialect, match in matches:
        if start < max_end:
            continue  # Skip overlapping nested match
        if dialect == "xml_atem":
            tool_name = match.group(1).strip()
            body = match.group(2)
            args: dict[str, Any] = {}
            params = list(_ATEM_PARAM_RE.finditer(body))
            if params:
                for pm in params:
                    args[pm.group(1).strip()] = _parse_atem_value(pm.group(2))
            else:
                stripped = body.strip()
                if stripped.startswith("{") and stripped.endswith("}"):
                    try:
                        parsed = json.loads(stripped)
                        if isinstance(parsed, dict):
                            args = parsed
                    except json.JSONDecodeError:
                        pass
            counter += 1
            results.append(
                ToolCallResult(
                    id=f"call_atem_{counter}",
                    name=tool_name,
                    arguments=args,
                    raw_text=match.group(0),
                    dialect="xml_atem",
                )
            )
            max_end = max(max_end, end)
        else:
            raw_json = match.group(1)
            try:
                payload = json.loads(raw_json)
            except json.JSONDecodeError:
                continue
            if not isinstance(payload, dict) or "name" not in payload:
                continue
            tool_name = str(payload["name"]).strip()
            raw_args = payload.get("arguments", payload.get("parameters", {}))
            if isinstance(raw_args, str):
                try:
                    raw_args = json.loads(raw_args)
                except json.JSONDecodeError:
                    raw_args = {"raw": raw_args}
            args = raw_args if isinstance(raw_args, dict) else {}
            counter += 1
            results.append(
                ToolCallResult(
                    id=str(payload.get("id") or f"call_json_{counter}"),
                    name=tool_name,
                    arguments=args,
                    raw_text=match.group(0),
                    dialect="json",
                )
            )
            max_end = max(max_end, end)

    return results, start_offset + max_end


# --- Built-in pure read-only local tool handlers ---


_FORBIDDEN_WALK_ROOTS: frozenset[str] = frozenset(
    {"/", "/System", "/Volumes", "/usr", "/Library", "/Applications", "/private"}
)


def _check_confined_path(p: Path, root_dir: Path | None, *, disallow_fs_root: bool = False) -> str | None:
    if root_dir is not None and not p.is_relative_to(root_dir):
        return f"path escapes prefetch root_dir ({root_dir}): {p}"
    if disallow_fs_root and str(p) in _FORBIDDEN_WALK_ROOTS:
        return f"refusing to walk filesystem root: {p}"
    return None


def _builtin_read_file(args: dict[str, Any], root_dir: Path | None = None) -> dict[str, Any]:
    raw_path = args.get("path") or args.get("file_path") or args.get("filepath")
    if not raw_path:
        return {"error": "missing path"}
    p = Path(str(raw_path)).expanduser()
    if root_dir is not None and not p.is_absolute():
        p = root_dir / p
    p = p.resolve()
    err = _check_confined_path(p, root_dir)
    if err is not None:
        return {"error": err, "exists": False}
    if not p.exists() or not p.is_file():
        return {"error": f"file not found: {p}", "exists": False}
    max_bytes = int(args.get("max_bytes", 128 * 1024))
    start_line = args.get("start_line")
    end_line = args.get("end_line")
    data = p.read_bytes()[:max_bytes]
    text = data.decode("utf-8", errors="replace")
    if start_line is not None or end_line is not None:
        lines = text.splitlines(keepends=True)
        s = max(int(start_line or 1) - 1, 0)
        e = int(end_line) if end_line is not None else len(lines)
        text = "".join(lines[s:e])
    return {"path": str(p), "content": text, "bytes": len(data)}


def _builtin_glob_files(args: dict[str, Any], root_dir: Path | None = None) -> dict[str, Any]:
    pattern = str(args.get("pattern") or "*")
    base = args.get("path") or args.get("root") or args.get("directory")
    base_path = Path(str(base)).expanduser() if base else (root_dir or Path.cwd())
    if root_dir is not None and not base_path.is_absolute():
        base_path = root_dir / base_path
    base_path = base_path.resolve()
    err = _check_confined_path(base_path, root_dir, disallow_fs_root=True)
    if err is not None:
        return {"error": err, "matches": []}
    limit = int(args.get("max_results", 200))
    if not base_path.exists():
        return {"error": f"directory not found: {base_path}", "matches": []}
    matches: list[str] = []
    for p in base_path.glob(pattern):
        matches.append(str(p))
        if len(matches) >= limit:
            break
    return {"root": str(base_path), "pattern": pattern, "matches": sorted(matches)}


def _builtin_grep_search(args: dict[str, Any], root_dir: Path | None = None) -> dict[str, Any]:
    query = str(args.get("pattern") or args.get("query") or "")
    if not query:
        return {"error": "missing pattern/query", "matches": []}
    target = args.get("path") or args.get("root") or args.get("directory")
    target_path = Path(str(target)).expanduser() if target else (root_dir or Path.cwd())
    if root_dir is not None and not target_path.is_absolute():
        target_path = root_dir / target_path
    target_path = target_path.resolve()
    err = _check_confined_path(target_path, root_dir, disallow_fs_root=True)
    if err is not None:
        return {"error": err, "matches": []}
    max_matches = int(args.get("max_matches", 50))
    regex = re.compile(query)
    hits: list[dict[str, Any]] = []

    def _scan_file(fp: Path) -> None:
        if len(hits) >= max_matches:
            return
        try:
            content = fp.read_bytes()[: 512 * 1024].decode("utf-8", errors="ignore")
        except OSError:
            return
        for lineno, line in enumerate(content.splitlines(), start=1):
            if regex.search(line):
                hits.append({"path": str(fp), "line": lineno, "text": line[:300]})
                if len(hits) >= max_matches:
                    return

    if target_path.is_file():
        _scan_file(target_path)
    elif target_path.is_dir():
        for dirpath, dirnames, filenames in os.walk(target_path):
            dirnames[:] = [d for d in dirnames if not d.startswith(".") and d != "__pycache__"]
            for fn in filenames:
                _scan_file(Path(dirpath) / fn)
                if len(hits) >= max_matches:
                    break
            if len(hits) >= max_matches:
                break
    return {"query": query, "path": str(target_path), "matches": hits}


def _builtin_stat_path(args: dict[str, Any], root_dir: Path | None = None) -> dict[str, Any]:
    raw_path = args.get("path") or args.get("file_path")
    if not raw_path:
        return {"error": "missing path"}
    p = Path(str(raw_path)).expanduser()
    if root_dir is not None and not p.is_absolute():
        p = root_dir / p
    p = p.resolve()
    err = _check_confined_path(p, root_dir)
    if err is not None:
        return {"error": err, "exists": False}
    if not p.exists():
        return {"path": str(p), "exists": False}
    st = p.stat()
    return {
        "path": str(p),
        "exists": True,
        "is_file": p.is_file(),
        "is_dir": p.is_dir(),
        "size_bytes": st.st_size,
        "mtime": st.st_mtime,
    }


@dataclass
class PrefetchEvent:
    """Notification returned by ``feed()`` for each detected tool call block."""

    tool_call: ToolCallResult
    status: str  # "dispatched" | "deduplicated" | "blocked" | "no_handler"
    reason: str = ""


@dataclass
class PrefetchResult:
    """Result returned when consuming a speculatively prefetched read-only tool execution."""

    name: str
    arguments: dict[str, Any]
    value: Any = None
    error: str | None = None
    exec_ms: float = 0.0
    wait_ms: float = 0.0
    latency_saved_ms: float = 0.0
    from_prefetch: bool = True


@dataclass
class _InflightPrefetch:
    tool_call: ToolCallResult
    future: Future[Any]
    submitted_at: float
    started_at: float = 0.0
    completed_at: float = 0.0
    exec_ms: float = 0.0
    error: str | None = None
    consumed: bool = False


@dataclass
class _StreamState:
    buffer: str = ""
    scan_offset: int = 0
    call_counter: int = 0
    entries: dict[str, _InflightPrefetch] = field(default_factory=dict)


class SpeculativeToolPrefetcher:
    """Incrementally detects completed tool calls mid-stream and prefetches allowlisted read-only tools."""

    def __init__(
        self,
        allowlist: set[str] | frozenset[str] | None = None,
        handlers: dict[str, Callable[[dict[str, Any]], Any]] | None = None,
        root_dir: str | Path | None = None,
        max_workers: int = 4,
    ) -> None:
        base_allow = frozenset(allowlist) if allowlist is not None else DEFAULT_READONLY_ALLOWLIST
        forbidden = base_allow & MUTATING_TOOL_DENYLIST
        if forbidden:
            raise ValueError(f"Refusing to allowlist mutating tools: {sorted(forbidden)}")
        self.allowlist: frozenset[str] = base_allow
        self.root_dir: Path | None = Path(root_dir).expanduser().resolve() if root_dir else None

        self._lock = threading.RLock()
        self._handlers: dict[str, Callable[[dict[str, Any]], Any]] = {
            "read_file": lambda a: _builtin_read_file(a, self.root_dir),
            "glob_files": lambda a: _builtin_glob_files(a, self.root_dir),
            "grep_search": lambda a: _builtin_grep_search(a, self.root_dir),
            "stat_path": lambda a: _builtin_stat_path(a, self.root_dir),
        }
        if handlers:
            for name, fn in handlers.items():
                self.register_handler(name, fn)

        self._executor = ThreadPoolExecutor(
            max_workers=max(1, int(max_workers)),
            thread_name_prefix="sg-tool-prefetch",
        )
        self._streams: dict[str, _StreamState] = {}

        # Telemetry metrics
        self._dispatched = 0
        self._prefetch_hits = 0
        self._prefetch_misses = 0
        self._safety_blocks = 0
        self._blocked_tool_counts: dict[str, int] = {}
        self._total_latency_saved_ms = 0.0
        self._total_exec_ms = 0.0

    def is_safe_readonly(self, tool_name: str) -> bool:
        """Return True iff ``tool_name`` is strictly in the read-only allowlist and not denylisted."""
        norm = tool_name.strip()
        return (norm in self.allowlist) and (norm not in MUTATING_TOOL_DENYLIST)

    def register_handler(self, tool_name: str, handler: Callable[[dict[str, Any]], Any]) -> None:
        """Register or override a read-only tool handler (rejects mutating tools)."""
        if not self.is_safe_readonly(tool_name):
            raise ValueError(
                f"Cannot register speculative prefetch handler for non-read-only tool {tool_name!r}"
            )
        with self._lock:
            self._handlers[tool_name] = handler

    def _run_entry(
        self,
        entry: _InflightPrefetch,
        handler: Callable[[dict[str, Any]], Any],
        args: dict[str, Any],
    ) -> Any:
        t0 = time.perf_counter()
        entry.started_at = t0
        try:
            return handler(dict(args))
        except Exception as exc:  # noqa: BLE001 - capture arbitrary user tool handler exceptions
            entry.error = f"{type(exc).__name__}: {exc}"
            return None
        finally:
            t1 = time.perf_counter()
            entry.completed_at = t1
            entry.exec_ms = (t1 - t0) * 1000.0
            with self._lock:
                self._total_exec_ms += entry.exec_ms

    def feed(self, request_id: str, delta_text: str) -> list[PrefetchEvent]:
        """Feed newly streamed token text for ``request_id`` and trigger safe read-only prefetches."""
        if not delta_text:
            return []
        events: list[PrefetchEvent] = []
        with self._lock:
            st = self._streams.setdefault(request_id, _StreamState())
            st.buffer += delta_text
            calls, new_offset = extract_completed_tool_calls(
                st.buffer,
                start_offset=st.scan_offset,
                call_counter_start=st.call_counter,
            )
            st.scan_offset = new_offset
            st.call_counter += len(calls)

            for call in calls:
                if not self.is_safe_readonly(call.name):
                    self._safety_blocks += 1
                    self._blocked_tool_counts[call.name] = (
                        self._blocked_tool_counts.get(call.name, 0) + 1
                    )
                    events.append(
                        PrefetchEvent(
                            tool_call=call,
                            status="blocked",
                            reason=f"tool {call.name!r} is not in read-only allowlist",
                        )
                    )
                    continue

                handler = self._handlers.get(call.name)
                if handler is None:
                    events.append(
                        PrefetchEvent(
                            tool_call=call,
                            status="no_handler",
                            reason=f"no handler registered for {call.name!r}",
                        )
                    )
                    continue

                key = _canonical_args_key(call.name, call.arguments)
                if key in st.entries:
                    events.append(PrefetchEvent(tool_call=call, status="deduplicated"))
                    continue

                placeholder = _InflightPrefetch(
                    tool_call=call,
                    future=Future(),  # replaced immediately below
                    submitted_at=time.perf_counter(),
                )
                placeholder.future = self._executor.submit(
                    self._run_entry,
                    placeholder,
                    handler,
                    call.arguments,
                )
                st.entries[key] = placeholder
                self._dispatched += 1
                events.append(PrefetchEvent(tool_call=call, status="dispatched"))

        return events

    def consume_result(
        self,
        request_id: str,
        name: str,
        arguments: dict[str, Any],
        timeout_s: float = 5.0,
    ) -> PrefetchResult | None:
        """Retrieve a previously prefetched read-only tool result and record saved wall-clock latency."""
        key = _canonical_args_key(name, arguments)
        with self._lock:
            st = self._streams.get(request_id)
            entry = st.entries.get(key) if st is not None else None
            if entry is None:
                self._prefetch_misses += 1
                return None

        t_wait_start = time.perf_counter()
        value = entry.future.result(timeout=timeout_s)
        t_wait_end = time.perf_counter()

        wait_ms = (t_wait_end - t_wait_start) * 1000.0
        exec_ms = entry.exec_ms
        # Exact wall-clock latency saved compared to running synchronously at t_wait_start
        saved_ms = max(0.0, exec_ms - wait_ms)

        with self._lock:
            if not entry.consumed:
                entry.consumed = True
                self._prefetch_hits += 1
                self._total_latency_saved_ms += saved_ms

        return PrefetchResult(
            name=name,
            arguments=dict(arguments),
            value=value,
            error=entry.error,
            exec_ms=round(exec_ms, 3),
            wait_ms=round(wait_ms, 3),
            latency_saved_ms=round(saved_ms, 3),
            from_prefetch=True,
        )

    def clear_request(self, request_id: str) -> None:
        """Release stream parsing buffers and entries associated with ``request_id``."""
        with self._lock:
            self._streams.pop(request_id, None)

    def stats(self) -> dict[str, Any]:
        """Return speculative tool prefetcher metrics for ``/v1/telemetry``."""
        with self._lock:
            in_flight = sum(
                1
                for st in self._streams.values()
                for entry in st.entries.values()
                if not entry.future.done()
            )
            avg_saved = (
                self._total_latency_saved_ms / self._prefetch_hits
                if self._prefetch_hits > 0
                else 0.0
            )
            return {
                "allowlist": sorted(self.allowlist),
                "dispatched": self._dispatched,
                "prefetch_hits": self._prefetch_hits,
                "prefetch_misses": self._prefetch_misses,
                "safety_blocks": self._safety_blocks,
                "blocked_tools": dict(self._blocked_tool_counts),
                "in_flight": in_flight,
                "total_latency_saved_ms": round(self._total_latency_saved_ms, 2),
                "avg_latency_saved_ms": round(avg_saved, 2),
                "total_exec_ms": round(self._total_exec_ms, 2),
            }

    def shutdown(self, wait: bool = False) -> None:
        self._executor.shutdown(wait=wait)
