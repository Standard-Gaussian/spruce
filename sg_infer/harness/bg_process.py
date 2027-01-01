"""Non-blocking background process & local server manager for Maple / Spruce.

Allows Maple to launch local dev servers (e.g. ``python3 -m http.server 8000``,
``npx vite``, ``uvicorn``) detached in their own process group, wait until the
TCP port actually responds (or fail fast with stderr on early crash), return a
live ``http://localhost:<port>`` URL + PID, and guarantee complete process-group
cleanup on ``session.close()`` and interpreter ``atexit``.
"""

from __future__ import annotations

import atexit
import os
import re
import signal
import socket
import subprocess
import tempfile
import threading
import time
import weakref
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_MANAGED_INSTANCES: weakref.WeakSet[BackgroundProcessManager] = weakref.WeakSet()
_ATEXIT_REGISTERED = False
_ATEXIT_LOCK = threading.Lock()

# Patterns for auto-detecting a port number from a server command or startup logs
_CMD_PORT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"http\.server\s+(?:--bind\s+\S+\s+)?(\d{2,5})\b"),
    re.compile(r"(?:--port|-p)\s*[=\s]\s*(\d{2,5})\b"),
    re.compile(r"\bPORT\s*=\s*(\d{2,5})\b"),
    re.compile(r"(?:127\.0\.0\.1|localhost|0\.0\.0\.0):(\d{2,5})\b"),
)
_LOG_PORT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"https?://(?:localhost|127\.0\.0\.1|0\.0\.0\.0|\[::1?\]):(\d{2,5})\b"),
    re.compile(r"port\s+(\d{2,5})\b", re.IGNORECASE),
)


def _cleanup_all_managers_on_exit() -> None:
    for mgr in list(_MANAGED_INSTANCES):
        try:
            mgr.stop_all()
        except Exception:  # noqa: BLE001
            pass


def _ensure_atexit_hook() -> None:
    global _ATEXIT_REGISTERED
    with _ATEXIT_LOCK:
        if not _ATEXIT_REGISTERED:
            atexit.register(_cleanup_all_managers_on_exit)
            _ATEXIT_REGISTERED = True


def infer_port_from_command(command: str) -> int | None:
    """Best-effort extraction of an integer TCP port from a server command string."""
    cmd = str(command or "")
    for pat in _CMD_PORT_PATTERNS:
        m = pat.search(cmd)
        if m:
            port = int(m.group(1))
            if 1 <= port <= 65535:
                return port
    # `python3 -m http.server` defaults to port 8000 when no port argument is given
    if re.search(r"\bhttp\.server\b", cmd):
        return 8000
    return None


def infer_port_from_log(log_text: str) -> int | None:
    """Best-effort extraction of a listening TCP port from server startup logs."""
    for pat in _LOG_PORT_PATTERNS:
        m = pat.search(log_text)
        if m:
            port = int(m.group(1))
            if 1 <= port <= 65535:
                return port
    return None


def is_tcp_port_open(host: str, port: int, *, timeout_s: float = 0.25) -> bool:
    """Return True if a TCP connection succeeds to ``(host, port)``."""
    for target_host in (host, "127.0.0.1", "::1"):
        family = socket.AF_INET6 if ":" in target_host else socket.AF_INET
        try:
            with socket.socket(family, socket.SOCK_STREAM) as sock:
                sock.settimeout(timeout_s)
                if sock.connect_ex((target_host, int(port))) == 0:
                    return True
        except OSError:
            continue
    return False


def pick_free_port(host: str = "127.0.0.1") -> int:
    """Allocate an available ephemeral localhost TCP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


@dataclass
class ManagedProcess:
    """Metadata and handles for one detached background process group."""

    pid: int
    pgid: int
    command: str
    cwd: str
    port: int | None
    url: str | None
    started_at: float
    log_path: str
    proc: subprocess.Popen[Any]

    def is_alive(self) -> bool:
        return self.proc.poll() is None

    def read_log_tail(self, max_chars: int = 1500) -> str:
        p = Path(self.log_path)
        if not p.is_file():
            return ""
        try:
            data = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        if len(data) <= max_chars:
            return data.strip()
        return data[-max_chars:].strip()

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "pid": self.pid,
            "pgid": self.pgid,
            "command": self.command,
            "cwd": self.cwd,
            "port": self.port,
            "url": self.url,
            "alive": self.is_alive(),
            "started_at": round(self.started_at, 3),
        }


@dataclass(frozen=True)
class StartProcessResult:
    """Structured result returned by ``BackgroundProcessManager.start``."""

    ok: bool
    pid: int | None
    pgid: int | None
    port: int | None
    url: str | None
    ready: bool
    command: str
    cwd: str
    log_tail: str = ""
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _terminate_process_group(proc: subprocess.Popen[Any], pgid: int, *, grace_s: float = 2.0) -> None:
    """Cleanly terminate an entire POSIX process group (SIGTERM -> SIGKILL)."""
    if proc.poll() is not None:
        return
    try:
        os.killpg(pgid, signal.SIGTERM)
    except OSError:
        try:
            proc.terminate()
        except OSError:
            pass
    deadline = time.monotonic() + max(0.1, grace_s)
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return
        time.sleep(0.05)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except OSError:
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=2.0)
    except Exception:  # noqa: BLE001
        pass


class BackgroundProcessManager:
    """Tracks detached local servers/background processes and cleans them up reliably on exit."""

    def __init__(self, *, log_dir: Path | None = None) -> None:
        self._lock = threading.Lock()
        self._processes: dict[int, ManagedProcess] = {}
        self._log_dir = (
            Path(log_dir).expanduser().resolve()
            if log_dir is not None
            else Path(tempfile.mkdtemp(prefix="spruce_bg_logs_"))
        )
        self._owns_log_dir = log_dir is None
        _ensure_atexit_hook()
        _MANAGED_INSTANCES.add(self)

    def start(
        self,
        command: str,
        *,
        cwd: Path | str,
        port: int | None = None,
        host: str = "127.0.0.1",
        startup_timeout_s: float = 15.0,
        env: dict[str, str] | None = None,
    ) -> StartProcessResult:
        """Start ``command`` detached, wait until ``port`` responds (or fail fast), and return URL + PID."""
        cmd_str = str(command or "").strip()
        if not cmd_str:
            return StartProcessResult(
                ok=False,
                pid=None,
                pgid=None,
                port=port,
                url=None,
                ready=False,
                command="",
                cwd=str(cwd),
                error="command must be non-empty.",
            )

        work_dir = Path(cwd).expanduser().resolve()
        if not work_dir.is_dir():
            return StartProcessResult(
                ok=False,
                pid=None,
                pgid=None,
                port=port,
                url=None,
                ready=False,
                command=cmd_str,
                cwd=str(work_dir),
                error=f"Working directory does not exist: {work_dir}",
            )

        target_port: int | None = int(port) if port is not None else infer_port_from_command(cmd_str)
        if target_port is not None and not (1 <= target_port <= 65535):
            return StartProcessResult(
                ok=False,
                pid=None,
                pgid=None,
                port=target_port,
                url=None,
                ready=False,
                command=cmd_str,
                cwd=str(work_dir),
                error=f"Invalid port {target_port}; expected 1..65535.",
            )

        self._log_dir.mkdir(parents=True, exist_ok=True)
        log_file = self._log_dir / f"bg_{int(time.time() * 1000)}_{os.getpid()}.log"
        run_env = os.environ.copy()
        run_env.setdefault("PYTHONUNBUFFERED", "1")
        if target_port is not None:
            run_env.setdefault("PORT", str(target_port))
        if env:
            run_env.update({str(k): str(v) for k, v in env.items()})

        handle = log_file.open("wb")
        try:
            proc = subprocess.Popen(
                ["/bin/sh", "-c", cmd_str],
                cwd=str(work_dir),
                stdin=subprocess.DEVNULL,
                stdout=handle,
                stderr=subprocess.STDOUT,
                env=run_env,
                start_new_session=True,
                close_fds=True,
            )
        except Exception as exc:  # noqa: BLE001
            handle.close()
            return StartProcessResult(
                ok=False,
                pid=None,
                pgid=None,
                port=target_port,
                url=None,
                ready=False,
                command=cmd_str,
                cwd=str(work_dir),
                error=f"Failed to spawn background process: {exc}",
            )
        finally:
            # Child inherited the file descriptor; parent does not need it open.
            handle.close()

        try:
            pgid = os.getpgid(proc.pid)
        except OSError:
            pgid = proc.pid

        managed = ManagedProcess(
            pid=int(proc.pid),
            pgid=int(pgid),
            command=cmd_str,
            cwd=str(work_dir),
            port=target_port,
            url=f"http://localhost:{target_port}" if target_port is not None else None,
            started_at=time.time(),
            log_path=str(log_file),
            proc=proc,
        )

        # Wait until port responds, or confirm process survived initial startup if portless
        timeout_clamped = max(0.5, min(60.0, float(startup_timeout_s)))
        deadline = time.monotonic() + timeout_clamped
        ready = False

        while time.monotonic() < deadline:
            rc = proc.poll()
            if rc is not None:
                tail = managed.read_log_tail(1500)
                return StartProcessResult(
                    ok=False,
                    pid=managed.pid,
                    pgid=managed.pgid,
                    port=managed.port,
                    url=None,
                    ready=False,
                    command=cmd_str,
                    cwd=str(work_dir),
                    log_tail=tail,
                    error=f"Process exited immediately with code {rc}."
                    + (f"\n{tail}" if tail else ""),
                )

            if managed.port is None:
                inferred = infer_port_from_log(managed.read_log_tail(2000))
                if inferred is not None:
                    managed.port = inferred
                    managed.url = f"http://localhost:{inferred}"

            if managed.port is not None:
                if is_tcp_port_open(host, managed.port, timeout_s=0.2):
                    ready = True
                    break
            else:
                # Portless background process: wait briefly (~0.6s) to confirm it doesn't crash immediately
                if (time.time() - managed.started_at) >= 0.6:
                    ready = True
                    break
            time.sleep(0.08)

        if not ready and managed.port is not None:
            tail = managed.read_log_tail(1500)
            _terminate_process_group(proc, managed.pgid)
            return StartProcessResult(
                ok=False,
                pid=managed.pid,
                pgid=managed.pgid,
                port=managed.port,
                url=None,
                ready=False,
                command=cmd_str,
                cwd=str(work_dir),
                log_tail=tail,
                error=(
                    f"Server did not open port {managed.port} within {timeout_clamped:.1f}s "
                    "(process terminated cleanly)."
                )
                + (f"\n{tail}" if tail else ""),
            )

        with self._lock:
            self._processes[managed.pid] = managed

        return StartProcessResult(
            ok=True,
            pid=managed.pid,
            pgid=managed.pgid,
            port=managed.port,
            url=managed.url,
            ready=ready,
            command=cmd_str,
            cwd=str(work_dir),
            log_tail=managed.read_log_tail(800),
            error=None,
        )

    def stop(self, *, pid: int | None = None, port: int | None = None) -> dict[str, Any]:
        """Stop a managed background process by PID or port (or all if both omitted)."""
        if pid is None and port is None:
            stopped = self.stop_all()
            return {"ok": True, "stopped_pids": stopped, "count": len(stopped)}

        target: ManagedProcess | None = None
        with self._lock:
            if pid is not None:
                target = self._processes.pop(int(pid), None)
            elif port is not None:
                for p_id, mp in list(self._processes.items()):
                    if mp.port == int(port):
                        target = self._processes.pop(p_id)
                        break

        if target is None:
            return {"ok": False, "error": f"No managed background process found (pid={pid}, port={port})."}

        _terminate_process_group(target.proc, target.pgid)
        try:
            Path(target.log_path).unlink(missing_ok=True)
        except OSError:
            pass
        return {"ok": True, "stopped_pid": target.pid, "port": target.port}

    def list_running(self) -> list[dict[str, Any]]:
        """List all tracked background processes and prune already-exited ones."""
        with self._lock:
            alive_list: list[dict[str, Any]] = []
            for p_id in list(self._processes):
                mp = self._processes[p_id]
                if mp.is_alive():
                    alive_list.append(mp.to_public_dict())
                else:
                    self._processes.pop(p_id, None)
            return alive_list

    def stop_all(self) -> list[int]:
        """Cleanly terminate every tracked background process group and remove temp logs."""
        with self._lock:
            items = list(self._processes.values())
            self._processes.clear()

        stopped: list[int] = []
        for mp in items:
            try:
                _terminate_process_group(mp.proc, mp.pgid)
                stopped.append(mp.pid)
            finally:
                try:
                    Path(mp.log_path).unlink(missing_ok=True)
                except OSError:
                    pass

        if self._owns_log_dir and self._log_dir.is_dir():
            try:
                for leftover in self._log_dir.iterdir():
                    leftover.unlink(missing_ok=True)
                self._log_dir.rmdir()
            except OSError:
                pass
        return stopped


__all__ = [
    "BackgroundProcessManager",
    "ManagedProcess",
    "StartProcessResult",
    "infer_port_from_command",
    "infer_port_from_log",
    "is_tcp_port_open",
    "pick_free_port",
]
