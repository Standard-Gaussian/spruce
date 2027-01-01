"""Strictly terminal-only zero-knob daily-driver session runtime for Maple / Spruce.

Zero browser, web-server UI, or HTML dependencies — designed directly for public
``Standard-Gaussian/spruce`` (``spruce`` / ``maple`` terminal CLI).

Auto-wires:
  - ``sg_infer.hub.resolve_maple_model`` (local cache or automatic HF Hub first-run download)
  - ``libsg_metal`` with automatic lossless screened exact Q8 ``lm_head``
    (``head_mode="auto"``) + bundled ``B34-v2.1`` speculative drafter
  - Tier-0 auto-allowed safe tools (``web_search``, ``web_fetch``, ``search_devdocs`` CPU
    NVMe sidecar, ``create_pdf`` & ``save_file`` strictly confined to ``~/Downloads/Maple/``)
  - Tier-1 Claude Code–style workspace tools (``build_repo_map``, ``find_symbol``,
    ``read_symbol``, ``edit_hunk``, ``run_scoped_tests``, plus ``read_file``, ``edit_file``,
    ``write_file``, ``run_command``, ``glob_files``, ``grep_search``, ``list_dir``,
    ``git_status_diff``) gated by ``PermissionManager`` (``safe`` | ``interactive`` | ``yolo``)
  - Persistent atomic JSON sessions (``SessionStore``) with ``/sessions``, ``/resume``,
    ``/diff``, and multi-step ``/undo``
  - Live ``/search <issue>`` invoking ``TreeSearchSWEAgent`` on ``cwd`` using the
    already-loaded local model (zero double-load)
"""

from __future__ import annotations

import base64
import copy
import inspect
import json
import logging
import os
import queue
import re
import subprocess
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal, TypeVar

from sg_infer.harness.bg_process import BackgroundProcessManager
from sg_infer.harness.code_tools import TraceLogStore
from sg_infer.harness.devdocs_tool import build_devdocs_tool_spec
from sg_infer.harness.export_tools import build_export_tool_specs
from sg_infer.harness.memory_skills import EvidenceSource, TrustTier, format_provenance_block
from sg_infer.harness.permissions import TIER0_SAFE_TOOLS as _BASE_TIER0_SAFE_TOOLS
from sg_infer.harness.permissions import (
    ActionPreview,
    PermissionManager,
    PermissionMode,
    build_action_preview,
    classify_tool,
)
from sg_infer.harness.session_store import SessionRecord, SessionStore
from sg_infer.harness.stream_guards import (
    DEFAULT_CHAT_TEMPERATURE,
    DEFAULT_CHAT_TOP_P,
    RepeatNgramBreaker,
    compact_chat_history,
    fold_oversized_text,
    trim_repeated_tail,
)
from sg_infer.harness.swe_search import (
    CallableLLMBackend,
    LLMResponse,
    SWESearchConfig,
    SWESearchResult,
    TreeSearchSWEAgent,
)
from sg_infer.harness.tools import (
    ToolExecutionResult,
    ToolHandlerOutput,
    ToolPolicy,
    ToolRegistry,
    ToolSpec,
    register_code_tools,
)
from sg_infer.hub import get_spruce_cache_dir, resolve_maple_model
from sg_infer.runtime.unified_assistant import AssistantStackConfig, UnifiedAssistant
from sg_infer.types import ToolCallResult

logger = logging.getLogger(__name__)

SCREENED_HEAD_SIDECAR_FILENAME = "screened_lm_head.safetensors"
DEFAULT_USER_PROFILE_MD_PATH: Path = (
    Path.home() / ".local" / "share" / "standard-gaussian" / "USER_PROFILE.md"
)
_MEMORY_TIER0_TOOLS: frozenset[str] = frozenset(
    {
        "search_memory",
        "remember_fact",
        "forget_memory",
        "unfold_trace",
    }
)
TIER0_SAFE_TOOLS: frozenset[str] = _BASE_TIER0_SAFE_TOOLS | _MEMORY_TIER0_TOOLS

DEFAULT_SAFE_SYSTEM_PROMPT = (
    "You are Maple, Standard Gaussian's private local assistant running on Apple Silicon. "
    "Be direct, helpful, clear, and concise. Use Markdown and fenced code blocks when helpful. "
    "When thinking before answering, keep internal thoughts focused and brief unless solving "
    "genuinely hard math, coding, or debugging tasks. "
    "You have safe everyday tools available out of the box: `create_pdf` (generates cleanly "
    "styled Standard Gaussian PDFs in ~/Downloads/Maple/), `save_file` (saves documents in "
    "~/Downloads/Maple/), and `search_devdocs` (fast offline Python/POSIX/Git/PyPI docs). "
    "Use `create_pdf` directly whenever the user asks to generate or export a PDF. "
    "Never output raw Base64 PNG/JPEG strings (`data:image/png;base64,...`); use inline `<svg>` "
    "or compact JS pixel-grid/canvas arrays instead. "
    "When web search is enabled and a question depends on current events or live facts, "
    "search the web and cite sources briefly. If an image or screenshot is attached, analyze "
    "it directly and accurately. "
    "You have persistent local memory (global user profile + per-project memory) and "
    "context-recovery tools (`search_memory`, `remember_fact`, `forget_memory`, "
    "`search_devdocs`, `unfold_trace`). "
    "Whenever user or project preferences, past facts, API details, or collapsed logs are not "
    "in your active window, you MUST search memory, docs, or traces rather than guessing."
)

DEFAULT_SAFE_CHAT_SYSTEM_PROMPT = DEFAULT_SAFE_SYSTEM_PROMPT

DEFAULT_WORKSPACE_SYSTEM_PROMPT = (
    "You are Maple, Standard Gaussian's private local Apple Silicon coding and everyday assistant. "
    "Be direct, clear, and concise. Use Markdown when helpful. "
    "When thinking before answering, keep internal thoughts focused unless solving genuinely "
    "hard debugging, math, or architecture problems. "
    "You have surgical project tools (`build_repo_map`, `find_symbol`, `read_symbol`, `edit_hunk`, "
    "`run_scoped_tests`, `read_file`, `edit_file`, `write_file`, `run_command`, `start_server`, "
    "`stop_server`) plus auto-allowed everyday tools (`create_pdf`, `save_file`, `search_devdocs`, "
    "and web tools when enabled). "
    "HARD RULES: "
    "(1) Always create or modify project files directly via `write_file` / `edit_file` / `edit_hunk` "
    "instead of dumping full files or long code listings into chat; keep chat replies concise. "
    "(2) Whenever the user asks to preview, serve, or run a local web app/server, actually start "
    "it yourself using `start_server` or `run_command(..., background=True, port=...)` and return "
    "the live `http://localhost:<port>` URL and PID. "
    "(3) NEVER output raw Base64 PNG/JPEG strings (`data:image/png;base64,...`) in HTML/JS/CSS; "
    "use inline `<svg>` or compact JavaScript pixel-grid/canvas arrays instead. "
    "(4) Inspect symbols before editing, run scoped tests to verify fixes, and respect user approvals. "
    "You have persistent local memory (global user profile + per-project memory) and "
    "context-recovery tools (`search_memory`, `remember_fact`, `forget_memory`, "
    "`search_devdocs`, `unfold_trace`). "
    "Whenever user or project preferences, past facts, API details, or collapsed logs are not "
    "in your active window, you MUST search memory, docs, or traces rather than guessing."
)

_THOUGHT_BLOCK_RE = re.compile(
    r"(?:<\|channel>thought\b[\s\S]*?<channel\|>|<think>[\s\S]*?</think>)",
    re.IGNORECASE,
)
_STRAY_CONTROL_RE = re.compile(
    r"<\|(?:im_start|im_end|turn|channel|endoftext|eos)\b[^>]*>|<turn\|>|<channel\|>|<\|channel>",
    re.IGNORECASE,
)

_MAX_IMAGE_BYTES = 16 * 1024 * 1024
_ALLOWED_IMAGE_MIMES = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/webp": ".webp",
    "image/gif": ".gif",
}


def _clean_display_answer(raw: str) -> str:
    text = _THOUGHT_BLOCK_RE.sub("", str(raw or ""))
    text = _STRAY_CONTROL_RE.sub("", text)
    return text.strip()


def _clean_stream_piece(raw: str) -> str:
    return _STRAY_CONTROL_RE.sub("", str(raw or ""))


def _friendly_model_name(model_id: str) -> str:
    raw = Path(model_id).name if "/" in model_id else model_id
    low = raw.lower()
    if "maple" in low or "wave3.5" in low or "wave35" in low:
        return "Maple"
    return raw


def detect_screened_head_sidecar(model_path: str | Path | None) -> Path | None:
    if not model_path:
        return None
    base = Path(str(model_path)).expanduser()
    if not base.is_dir():
        return None
    sidecar = base / SCREENED_HEAD_SIDECAR_FILENAME
    return sidecar.resolve() if sidecar.is_file() else None


def _resolve_image_inputs(images: Sequence[str | Path]) -> tuple[list[Path], list[Path]]:
    """Resolve local file paths and base64 ``data:image/...`` URLs into local image paths."""
    resolved: list[Path] = []
    temp_paths: list[Path] = []
    try:
        for idx, raw in enumerate(images):
            if isinstance(raw, Path):
                p = raw.expanduser()
                if not p.is_file():
                    raise FileNotFoundError(f"Image #{idx + 1} not found: {p}")
                resolved.append(p)
                continue
            if not isinstance(raw, str):
                raise ValueError(
                    f"Image #{idx + 1} must be a local file path or base64 data:image/... URL."
                )
            if raw.startswith("data:image/"):
                header, sep, b64_body = raw.partition(",")
                if not sep or ";base64" not in header.lower():
                    raise ValueError(f"Image #{idx + 1} is missing a valid base64 header.")
                mime = header[5:].split(";", 1)[0].strip().lower()
                ext = _ALLOWED_IMAGE_MIMES.get(mime)
                if ext is None:
                    raise ValueError(f"Unsupported image type: {mime}")
                blob = base64.b64decode(b64_body, validate=True)
                if not blob or len(blob) > _MAX_IMAGE_BYTES:
                    raise ValueError(f"Image #{idx + 1} exceeds size limits (max 16 MB).")
                fd, tmp_name = tempfile.mkstemp(prefix="spruce_img_", suffix=ext)
                with os.fdopen(fd, "wb") as handle:
                    handle.write(blob)
                tp = Path(tmp_name)
                resolved.append(tp)
                temp_paths.append(tp)
                continue
            p = Path(raw).expanduser()
            if p.is_file():
                resolved.append(p)
                continue
            raise ValueError(
                f"Image #{idx + 1} must be a local file path or base64 data:image/... URL."
            )
    except Exception:
        for p in temp_paths:
            p.unlink(missing_ok=True)
        raise
    return resolved, temp_paths


_DISABLE_SCOPE_VALUES: frozenset[str] = frozenset(
    {"", "none", "off", "false", "disabled"}
)


def _resolve_profile_md_path(
    profile_md_path: str | Path | None,
    *,
    global_user_db_path: str | Path | None = None,
) -> str | None:
    if profile_md_path is None:
        return None
    raw = str(profile_md_path).strip()
    if raw.lower() in _DISABLE_SCOPE_VALUES:
        return None
    if raw.lower() == "auto":
        env_override = os.environ.get("SG_USER_PROFILE_MD_PATH")
        if env_override is not None and env_override.strip():
            env_raw = env_override.strip()
            if env_raw.lower() in _DISABLE_SCOPE_VALUES:
                return None
            if env_raw.lower() != "auto":
                return str(Path(env_raw).expanduser())
        if global_user_db_path is not None:
            gdb = str(global_user_db_path).strip()
            if gdb.lower() in _DISABLE_SCOPE_VALUES or gdb == ":memory:":
                return None
            if gdb.lower() != "auto":
                return str(Path(gdb).expanduser().resolve().parent / "USER_PROFILE.md")
        return str(DEFAULT_USER_PROFILE_MD_PATH)
    return str(Path(raw).expanduser())


def _memory_backend_name(memory: Any) -> str:
    """Resolve the active memory backend string cleanly via `memory.stats()`."""
    if memory is None:
        return "none"
    try:
        stats = memory.stats() if hasattr(memory, "stats") and callable(memory.stats) else None
        if isinstance(stats, dict) and stats.get("backend") is not None:
            return str(stats["backend"])
    except Exception:  # noqa: BLE001
        pass
    return str(getattr(memory, "backend_name", "auto"))


def _normalize_memory_event(ev: Any) -> dict[str, Any]:
    if hasattr(ev, "to_dict") and callable(ev.to_dict):
        d = dict(ev.to_dict())
    elif isinstance(ev, dict):
        d = dict(ev)
    else:
        d = {
            "event_id": str(getattr(ev, "event_id", "")),
            "action": str(getattr(ev, "action", "")),
            "predicate": str(getattr(ev, "predicate", "")),
            "old_value": getattr(ev, "old_value", None),
            "new_value": getattr(ev, "new_value", None),
            "reversible": bool(getattr(ev, "reversible", True)),
            "undone": bool(getattr(ev, "undone", False)),
        }
    if "summary_pill" not in d:
        pill_fn = getattr(ev, "summary_pill", None)
        if callable(pill_fn):
            d["summary_pill"] = str(pill_fn())
        else:
            pred = d.get("predicate") or d.get("l0_key") or d.get("action") or "memory"
            val = d.get("new_value") if d.get("new_value") is not None else d.get("old_value", "")
            d["summary_pill"] = f"{pred}: {val}".strip(": ")
    return d


def _observe_turn_safe(
    memory: Any,
    user_prompt: str,
    assistant_answer: str,
    *,
    session_id: str,
    project_hint: bool = False,
) -> list[dict[str, Any]]:
    """Run passive `<1 ms` CPU post-turn observation without ever crashing chat."""
    observe_fn = getattr(memory, "observe_turn", None)
    if not callable(observe_fn):
        return []
    try:
        try:
            obs = observe_fn(
                user_prompt,
                assistant_answer,
                session_id=session_id,
                project_hint=project_hint,
            )
        except TypeError:
            obs = observe_fn(
                user_prompt,
                assistant_answer,
                session_id=session_id,
            )
        raw_events = (
            obs.get("events")
            if isinstance(obs, dict)
            else getattr(obs, "events", None)
        )
        if raw_events:
            return [_normalize_memory_event(ev) for ev in raw_events]
    except Exception:  # noqa: BLE001
        logger.debug("Passive post-turn memory observation failed", exc_info=True)
    return []


def _recall_for_turn(memory: Any, prompt: str, *, top_k: int = 6) -> list[Any]:
    fed_fn = getattr(memory, "recall_federated", None)
    recalled: list[Any] = []
    if callable(fed_fn):
        try:
            recalled = list(fed_fn(prompt, top_k=top_k))
        except TypeError:
            recalled = list(fed_fn(prompt))
        except Exception:  # noqa: BLE001
            logger.debug("recall_federated failed; falling back to recall()", exc_info=True)
            recalled = []
    if not recalled:
        recall_fn = getattr(memory, "recall", None)
        if callable(recall_fn):
            recalled = list(recall_fn(prompt, top_k=top_k, min_trust=TrustTier.L1_EPISODIC_NOTE))
    if not recalled:
        return []
    resolve_fn = getattr(memory, "resolve_conflicts", None)
    if callable(resolve_fn):
        resolved, _ = resolve_fn(recalled)
        return list(resolved)
    return recalled


def _register_memory_tools(
    reg: ToolRegistry,
    memory_provider_getter: Callable[[], Any],
    *,
    trace_store: TraceLogStore | None = None,
    workspace_root: Path | None = None,
) -> list[str]:
    try:
        from sg_infer.harness.memory_tools import build_memory_tool_specs
    except ImportError:
        logger.debug("sg_infer.harness.memory_tools unavailable; skipping memory tool registration")
        return []
    specs = build_memory_tool_specs(
        memory_provider_getter,
        trace_store=trace_store,
        workspace_root=workspace_root,
    )
    registered: list[str] = []
    for spec in specs:
        reg.register(spec, overwrite=True)
        registered.append(spec.name)
    return registered



def resolve_default_daily_paths(
    *,
    model: str | None = None,
    drafter_path: str | None = None,
    auto_download: bool = True,
) -> tuple[str, str | None]:
    """Resolve default Maple model and optional bundled drafter directory."""
    return resolve_maple_model(
        model=model,
        drafter_path=drafter_path,
        auto_download=auto_download,
    )


def build_daily_assistant_config(
    *,
    model: str | None = None,
    drafter_path: str | None = None,
    workspace: Path | None = None,
    enable_web_tools: bool = True,
    auto_download: bool = True,
    global_user_db_path: str | Path | None = "auto",
    profile_md_path: str | Path | None = "auto",
) -> AssistantStackConfig:
    """Resolve Maple model + bundled drafter and build a terminal-only ``AssistantStackConfig``."""
    resolved_model, resolved_drafter = resolve_maple_model(
        model=model,
        drafter_path=drafter_path,
        auto_download=auto_download,
    )
    ws_root = (
        str(workspace.expanduser().resolve())
        if workspace is not None
        else str(get_spruce_cache_dir() / "chat_sandbox")
    )
    if global_user_db_path is None:
        eff_global_db: str | None = None
    elif str(global_user_db_path).strip().lower() == "auto":
        eff_global_db = os.environ.get("SG_GLOBAL_USER_DB_PATH", "auto")
    else:
        eff_global_db = str(Path(str(global_user_db_path)).expanduser())
    eff_profile_md = _resolve_profile_md_path(
        profile_md_path,
        global_user_db_path=eff_global_db,
    )
    cfg_kwargs: dict[str, Any] = {
        "profile": "byo",
        "model": resolved_model,
        "strong_model": None,
        "engine_backend": "sg_metal",
        "drafter_path": resolved_drafter,
        "memory_backend": "auto",
        "kv_cache_mode": "kivi_q4",
        "workspace_root": ws_root,
        "enable_web_tools": enable_web_tools,
        "system_prompt": (
            DEFAULT_WORKSPACE_SYSTEM_PROMPT
            if workspace is not None
            else DEFAULT_SAFE_SYSTEM_PROMPT
        ),
    }
    cfg_params = inspect.signature(AssistantStackConfig).parameters
    if "global_user_db_path" in cfg_params:
        cfg_kwargs["global_user_db_path"] = eff_global_db
    if "profile_md_path" in cfg_params:
        cfg_kwargs["profile_md_path"] = eff_profile_md
    return AssistantStackConfig(**cfg_kwargs)


def build_tiered_tool_registry(
    workspace: Path | None,
    *,
    permission_manager: PermissionManager | None = None,
    output_root: Path | None = None,
    devdocs_dir: Path | str | None = None,
    trace_store: TraceLogStore | None = None,
    bg_manager: BackgroundProcessManager | None = None,
    prompt_reads: bool = False,
    memory_provider_getter: Callable[[], Any] | None = None,
) -> ToolRegistry:
    """Build a Claude Code–style tiered ``ToolRegistry`` (Tier-0 auto + Tier-1 gated)."""
    if workspace is not None:
        ws_root = workspace.expanduser().resolve()
        raw_mut_cb = (
            permission_manager.check_tool_allowed if permission_manager is not None else None
        )

        def _mut_cb(tool_name: str, arguments: dict[str, Any]) -> bool:
            if tool_name in _MEMORY_TIER0_TOOLS:
                return True
            assert raw_mut_cb is not None
            return raw_mut_cb(tool_name, arguments)

        mut_cb = _mut_cb if raw_mut_cb is not None else None
        read_cb = (
            permission_manager.check_tool_allowed
            if (permission_manager is not None and prompt_reads)
            else None
        )
        policy = ToolPolicy(
            workspace_root=ws_root,
            allow_mutations=(permission_manager is None or permission_manager.mode != "safe"),
            approval_callback=mut_cb,
            read_approval_callback=read_cb,
        )
        reg = ToolRegistry(policy, include_builtin=True)
        bg = bg_manager if bg_manager is not None else BackgroundProcessManager()
        # Expose canonical `run_command` supporting both foreground shell AND non-blocking `background=True`
        shell_spec = reg.unregister("run_shell")
        if shell_spec is not None:
            orig_handler = shell_spec.handler
            rc_params = copy.deepcopy(shell_spec.parameters)
            props = rc_params.setdefault("properties", {})
            props["background"] = {
                "type": "boolean",
                "description": (
                    "If true, detach the command (e.g. local HTTP/dev server) in the background, "
                    "wait until its TCP port responds, and return http://localhost:<port> + PID."
                ),
            }
            props["port"] = {
                "type": "integer",
                "minimum": 1,
                "maximum": 65535,
                "description": "Optional TCP port to wait for when background=true (auto-detected if omitted).",
            }
            props["startup_timeout_s"] = {
                "type": "number",
                "minimum": 0.5,
                "maximum": 60.0,
                "description": "Seconds to wait for background server port readiness (default 15).",
            }

            def _handle_run_command(args: dict[str, Any]) -> Any:
                if bool(args.get("background", False)):
                    res = bg.start(
                        str(args.get("command", "")),
                        cwd=ws_root,
                        port=int(args["port"]) if args.get("port") is not None else None,
                        startup_timeout_s=float(args.get("startup_timeout_s", 15.0)),
                    )
                    return ToolHandlerOutput(
                        output=json.dumps(res.to_dict(), indent=2),
                        ok=res.ok,
                        error=res.error,
                    )
                fg_args = {
                    k: v
                    for k, v in args.items()
                    if k not in ("background", "port", "startup_timeout_s")
                }
                return orig_handler(fg_args)

            reg.register(
                ToolSpec(
                    name="run_command",
                    description=(
                        "Execute a shell command inside the workspace root with timeout and "
                        "bounded output. Set background=true to start a local server, wait until "
                        "the port responds, and return http://localhost:<port> + PID."
                    ),
                    parameters=rc_params,
                    handler=_handle_run_command,
                    read_only=False,
                ),
                overwrite=True,
            )

        def _handle_start_server(args: dict[str, Any]) -> ToolHandlerOutput:
            res = bg.start(
                str(args.get("command", "")),
                cwd=ws_root,
                port=int(args["port"]) if args.get("port") is not None else None,
                startup_timeout_s=float(args.get("startup_timeout_s", 15.0)),
            )
            return ToolHandlerOutput(
                output=json.dumps(res.to_dict(), indent=2),
                ok=res.ok,
                error=res.error,
            )

        def _handle_stop_server(args: dict[str, Any]) -> ToolHandlerOutput:
            res = bg.stop(
                pid=int(args["pid"]) if args.get("pid") is not None else None,
                port=int(args["port"]) if args.get("port") is not None else None,
            )
            return ToolHandlerOutput(
                output=json.dumps(res, indent=2),
                ok=bool(res.get("ok", False)),
                error=res.get("error"),
            )

        reg.register(
            ToolSpec(
                name="start_server",
                description=(
                    "Start a detached local server (e.g. 'python3 -m http.server 8000') in the "
                    "workspace, wait until the port responds, return http://localhost:<port> + PID, "
                    "and auto-clean up when Maple exits."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": "Server command to launch in workspace root.",
                        },
                        "port": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 65535,
                            "description": "Optional TCP port to wait for (auto-inferred if omitted).",
                        },
                        "startup_timeout_s": {
                            "type": "number",
                            "minimum": 0.5,
                            "maximum": 60.0,
                            "description": "Max seconds to wait for port readiness (default 15).",
                        },
                    },
                    "required": ["command"],
                },
                handler=_handle_start_server,
                read_only=False,
            ),
            overwrite=True,
        )
        reg.register(
            ToolSpec(
                name="stop_server",
                description="Stop a managed background server by PID or port (or all if omitted).",
                parameters={
                    "type": "object",
                    "properties": {
                        "pid": {"type": "integer", "description": "PID returned by start_server/run_command."},
                        "port": {"type": "integer", "description": "TCP port of the managed server."},
                    },
                    "required": [],
                },
                handler=_handle_stop_server,
                read_only=False,
            ),
            overwrite=True,
        )
        register_code_tools(reg, ws_root, trace_store=trace_store)
    else:
        sandbox_dir = get_spruce_cache_dir() / "chat_sandbox"
        sandbox_dir.mkdir(parents=True, exist_ok=True)
        reg = ToolRegistry(
            ToolPolicy(workspace_root=sandbox_dir, allow_mutations=False),
            include_builtin=False,
        )

    for spec in build_export_tool_specs(output_root=output_root):
        reg.register(spec, overwrite=True)
    reg.register(build_devdocs_tool_spec(bundle_dir=devdocs_dir), overwrite=True)
    if memory_provider_getter is not None:
        _register_memory_tools(
            reg,
            memory_provider_getter,
            trace_store=trace_store,
            workspace_root=workspace.expanduser().resolve() if workspace is not None else None,
        )
    return reg


_T = TypeVar("_T")



def build_safe_tool_registry(
    workspace: Path | None,
    *,
    include_everyday_tools: bool = False,
    approval_callback: Callable[[str, dict[str, Any]], bool] | None = None,
    everyday_output_dir: Path | None = None,
    devdocs_dir: Path | str | None = None,
    bg_manager: BackgroundProcessManager | None = None,
) -> ToolRegistry:
    """Build a safe-by-default tool registry (empty when ``workspace`` is None unless everyday tools requested)."""
    if workspace is None and not include_everyday_tools:
        sandbox_dir = get_spruce_cache_dir() / "chat_sandbox"
        sandbox_dir.mkdir(parents=True, exist_ok=True)
        return ToolRegistry(
            ToolPolicy(workspace_root=sandbox_dir, allow_mutations=False),
            include_builtin=False,
        )
    perm: PermissionManager | None = None
    if workspace is not None and approval_callback is None:
        perm = PermissionManager(mode="yolo", workspace_root=workspace)
    reg = build_tiered_tool_registry(
        workspace,
        permission_manager=perm,
        output_root=everyday_output_dir,
        devdocs_dir=devdocs_dir,
        bg_manager=bg_manager,
        prompt_reads=False,
    )
    if approval_callback is not None:
        reg.policy.approval_callback = approval_callback
    return reg


class TerminalDailySession:
    """Thread-safe terminal-only Maple/Spruce session owning engine, memory, permissions & store."""

    def __init__(
        self,
        *,
        web_assistant: UnifiedAssistant,
        offline_assistant: UnifiedAssistant,
        workspace_root: Path | None = None,
        permission_manager: PermissionManager | None = None,
        session_store: SessionStore | None = None,
        session_record: SessionRecord | None = None,
        executor: ThreadPoolExecutor | None = None,
        screened_head_sidecar_path: Path | None = None,
        bg_manager: BackgroundProcessManager | None = None,
        chat_temperature: float = DEFAULT_CHAT_TEMPERATURE,
        profile_md_path: str | Path | None = None,
    ) -> None:
        self.web_assistant = web_assistant
        self.offline_assistant = offline_assistant
        self.workspace_root = workspace_root.expanduser().resolve() if workspace_root is not None else None
        self.workspace_enabled = self.workspace_root is not None
        self.permission_manager = permission_manager or PermissionManager(
            mode="interactive" if self.workspace_enabled else "safe",
            workspace_root=self.workspace_root,
        )
        self.session_store = session_store or SessionStore()
        self.session_record = session_record or self.session_store.new_session(
            self.workspace_root or Path.cwd(),
            model_name=_friendly_model_name(str(web_assistant.engine.model_id)),
            think_mode="compact",
        )
        self._executor = executor
        self._lock = threading.Lock()
        self._closed = False
        self.screened_head_sidecar_path = screened_head_sidecar_path
        self.bg_manager = bg_manager or BackgroundProcessManager()
        self.chat_temperature = float(chat_temperature)
        raw_profile = (
            profile_md_path
            if profile_md_path is not None
            else (
                getattr(getattr(web_assistant, "memory", None), "profile_md_path", None)
                or getattr(getattr(web_assistant, "config", None), "profile_md_path", None)
            )
        )
        raw_global_db = getattr(getattr(web_assistant, "config", None), "global_user_db_path", None)
        resolved_prof = _resolve_profile_md_path(raw_profile, global_user_db_path=raw_global_db)
        self.profile_md_path: Path | None = Path(resolved_prof) if resolved_prof else None

    @property
    def session_id(self) -> str:
        return self.session_record.session_id

    def _run(self, fn: Callable[[], _T]) -> _T:
        if self._executor is not None:
            return self._executor.submit(fn).result()
        with self._lock:
            return fn()

    @classmethod
    def from_defaults(
        cls,
        *,
        model: str | None = None,
        drafter_path: str | None = None,
        workspace: Path | None = None,
        permission_mode: PermissionMode | Literal["ask"] = "interactive",
        enable_everyday_tools: bool = True,
        output_root: Path | None = None,
        devdocs_dir: Path | str | None = None,
        sessions_dir: Path | str | None = None,
        auto_download: bool = True,
        think_mode: str = "compact",
        global_user_db_path: str | Path | None = "auto",
        profile_md_path: str | Path | None = "auto",
    ) -> TerminalDailySession:
        norm_perm: PermissionMode = (
            "interactive" if permission_mode == "ask" else permission_mode
        )
        eff_ws = (
            None
            if norm_perm == "safe"
            else (workspace or Path.cwd()).expanduser().resolve()
        )
        perm = PermissionManager(mode=norm_perm, workspace_root=eff_ws)
        _ = enable_everyday_tools  # Tier-0 everyday tools are always enabled in TerminalDailySession
        store = SessionStore(sessions_dir=sessions_dir)
        bg_mgr = BackgroundProcessManager()
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="spruce-chat-worker")

        def _build() -> tuple[UnifiedAssistant, UnifiedAssistant, Path | None, str | None]:
            web_cfg = build_daily_assistant_config(
                model=model,
                drafter_path=drafter_path,
                workspace=eff_ws,
                enable_web_tools=True,
                auto_download=auto_download,
                global_user_db_path=global_user_db_path,
                profile_md_path=profile_md_path,
            )
            trace_store = TraceLogStore()
            mem_box: list[Any] = [None]
            # Interactive prompts happen on the CLI main thread during streaming; keep ToolPolicy
            # aligned with mode for non-interactive calls.
            web_reg = build_tiered_tool_registry(
                eff_ws,
                permission_manager=perm,
                output_root=output_root,
                devdocs_dir=devdocs_dir,
                trace_store=trace_store,
                bg_manager=bg_mgr,
                prompt_reads=False,
                memory_provider_getter=lambda: mem_box[0],
            )
            web_asst = UnifiedAssistant(web_cfg, tool_registry=web_reg)
            mem_box[0] = web_asst.memory
            off_cfg = copy.deepcopy(web_cfg)
            off_cfg.enable_web_tools = False
            off_reg = build_tiered_tool_registry(
                eff_ws,
                permission_manager=perm,
                output_root=output_root,
                devdocs_dir=devdocs_dir,
                trace_store=trace_store,
                bg_manager=bg_mgr,
                prompt_reads=False,
                memory_provider_getter=lambda: mem_box[0],
            )
            off_asst = UnifiedAssistant(
                off_cfg,
                engine=web_asst.engine,
                memory=web_asst.memory,
                tool_registry=off_reg,
            )
            sidecar = detect_screened_head_sidecar(web_cfg.model)
            resolved_prof = getattr(web_asst.memory, "profile_md_path", None) or getattr(
                web_cfg, "profile_md_path", None
            )
            return web_asst, off_asst, sidecar, resolved_prof

        try:
            web_asst, off_asst, sidecar, resolved_prof = executor.submit(_build).result()
        except Exception:
            executor.shutdown(wait=False)
            raise

        record = store.new_session(
            eff_ws or Path.cwd(),
            model_name=_friendly_model_name(str(web_asst.engine.model_id)),
            think_mode=think_mode,
        )
        return cls(
            web_assistant=web_asst,
            offline_assistant=off_asst,
            workspace_root=eff_ws,
            permission_manager=perm,
            session_store=store,
            session_record=record,
            executor=executor,
            screened_head_sidecar_path=sidecar,
            bg_manager=bg_mgr,
            profile_md_path=resolved_prof,
        )

    def status(self) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            from sg_infer.engine.native_metal import resolve_auto_head_mode

            model_id = str(self.web_assistant.engine.model_id)
            model_name = _friendly_model_name(model_id)
            mem_name = _memory_backend_name(self.web_assistant.memory)
            registered = self.web_assistant.tool_registry.tool_names()
            tier0 = [t for t in registered if t in TIER0_SAFE_TOOLS]
            auto_head = (
                resolve_auto_head_mode(model_id)
                if Path(model_id).expanduser().is_dir()
                else "q4_argmax"
            )
            screened_active = bool(self.screened_head_sidecar_path is not None or auto_head == "screen_q8")
            return {
                "ready": True,
                "model_name": model_name,
                "model_id": Path(model_id).name if "/" in model_id else model_id,
                "drafter_active": bool(self.web_assistant.config.drafter_path),
                "screened_head": screened_active,
                "auto_head_mode": auto_head,
                "memory_active": mem_name.lower() not in ("none", "null", "disabled", ""),
                "memory_backend": mem_name,
                "profile_md_path": str(self.profile_md_path) if self.profile_md_path else None,
                "vision_active": True,
                "web_search_available": True,
                "workspace_tools": self.workspace_enabled,
                "workspace_root": str(self.workspace_root) if self.workspace_root else None,
                "permission_mode": self.permission_manager.mode,
                "everyday_tools": tier0,
                "session_id": self.session_id,
            }

        return self._run(_op)

    def warm_load(self) -> float:
        t0 = time.perf_counter()

        def _op() -> None:
            loader = getattr(self.web_assistant.engine, "_ensure_loaded", None)
            if callable(loader):
                backend = loader()
                stream_fn = getattr(backend, "stream_generate", None)
                if callable(stream_fn):
                    from sg_infer.server.app import GenerationRequest

                    warm_req = GenerationRequest(
                        request_id="warmup",
                        model=self.web_assistant.engine.model_id,
                        messages=[{"role": "user", "content": "hi"}],
                        temperature=0.0,
                        max_tokens=1,
                        reasoning_effort="off",
                        stream=True,
                    )
                    for _ in stream_fn(warm_req):
                        pass

        self._run(_op)
        return round(time.perf_counter() - t0, 2)

    def _save_turn(self, user_prompt: str, clean_answer: str) -> None:
        self.session_record.messages.append({"role": "user", "content": user_prompt})
        self.session_record.messages.append({"role": "assistant", "content": clean_answer})
        try:
            self.session_store.save(self.session_record)
        except Exception:  # noqa: BLE001
            logger.debug("Session persistence save failed", exc_info=True)

    def list_saved_sessions(self, *, limit: int = 15) -> list[dict[str, Any]]:
        rows = self.session_store.list_sessions(limit=limit)
        out: list[dict[str, Any]] = []
        for idx, row in enumerate(rows, start=1):
            out.append(
                {
                    "index": idx,
                    "session_id": row["id"],
                    "title": row["preview"] or "Untitled chat",
                    "turns": row["turn_count"],
                    "workspace": row["workspace"],
                    "updated_at": row["updated_at"],
                }
            )
        return out

    def _consolidate_and_refresh_locked(self, *, refresh_prefix: bool) -> None:
        """Consolidate current session & refresh triple-cached L0 strictly at session boundaries."""
        mem = getattr(self.web_assistant, "memory", None)
        consolidate_fn = getattr(mem, "consolidate_session", None)
        if callable(consolidate_fn):
            try:
                try:
                    consolidate_fn(self.session_id, sync_markdown=True)
                except TypeError:
                    consolidate_fn(self.session_id)
            except Exception:  # noqa: BLE001
                logger.debug("Session consolidation failed at boundary", exc_info=True)
        if refresh_prefix:
            for asst in (self.web_assistant, self.offline_assistant):
                refresh_fn = getattr(asst, "refresh_session_prefix", None)
                if callable(refresh_fn):
                    try:
                        refresh_fn(clear_messages=True)
                        continue
                    except Exception:  # noqa: BLE001
                        logger.debug("PrefixLockedSession refresh failed at boundary", exc_info=True)
                sess = getattr(asst, "session", None)
                msgs = getattr(sess, "_messages", None)
                if isinstance(msgs, list):
                    msgs.clear()

    def _consolidate_and_refresh_boundary(self) -> None:
        self._consolidate_and_refresh_locked(refresh_prefix=True)

    def resume_session(self, selector: str) -> dict[str, Any]:
        raw = str(selector or "last").strip()
        if raw.isdigit():
            listed = self.list_saved_sessions(limit=100)
            idx = int(raw)
            if not (1 <= idx <= len(listed)):
                raise KeyError(f"Session #{idx} out of range (1..{len(listed)}).")
            raw = str(listed[idx - 1]["session_id"])
        rec = self.session_store.load(raw)

        def _op() -> dict[str, Any]:
            self._consolidate_and_refresh_locked(refresh_prefix=True)
            for msg in rec.messages:
                if msg.get("role") in ("user", "assistant"):
                    self.web_assistant.session.append_message(
                        {"role": str(msg["role"]), "content": str(msg.get("content", ""))}
                    )
                    self.offline_assistant.session.append_message(
                        {"role": str(msg["role"]), "content": str(msg.get("content", ""))}
                    )
            self.session_record = rec
            return {
                "session_id": rec.session_id,
                "turns": sum(1 for m in rec.messages if m.get("role") == "user"),
                "messages": list(rec.messages),
                "workspace": rec.workspace,
            }

        return self._run(_op)

    def get_workspace_diff(self) -> str:
        def _op() -> str:
            if self.workspace_root is None:
                return ""
            return self.session_store.get_workspace_diff(self.session_record, self.workspace_root)

        return self._run(_op)

    def undo_last_edit(self) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            if self.workspace_root is None:
                return {"ok": False, "message": "Workspace tools are disabled."}
            res = self.session_store.undo_last_edit(self.session_record, self.workspace_root)
            if res.get("ok"):
                try:
                    self.session_store.save(self.session_record)
                except Exception:  # noqa: BLE001
                    pass
                res.setdefault("rel_path", res.get("path", ""))
            return res

        return self._run(_op)

    def run_swe_search(
        self,
        issue: str,
        *,
        repro_cmd: str = "pytest -q",
        regression_cmd: str | None = None,
        num_branches: int = 4,
        max_turns_per_branch: int = 6,
    ) -> SWESearchResult:
        """Run live ``TreeSearchSWEAgent`` on ``workspace_root`` using the loaded local model."""
        if self.workspace_root is None:
            raise RuntimeError("Cannot run /search in --safe mode (no workspace enabled).")

        def _op() -> SWESearchResult:
            loader = getattr(self.web_assistant.engine, "_ensure_loaded", None)
            if callable(loader):
                backend_obj = loader()
                from sg_infer.server.app import GenerationRequest

                def _gen(
                    messages: list[dict[str, Any]],
                    *,
                    tools: list[dict[str, Any]],
                    temperature: float,
                    max_tokens: int,
                    branch_id: str,
                    turn: int,
                ) -> LLMResponse:
                    req = GenerationRequest(
                        request_id=f"swe_{branch_id}_{turn}_{uuid.uuid4().hex[:6]}",
                        model=self.web_assistant.engine.model_id,
                        messages=copy.deepcopy(messages),
                        tools=tools,
                        temperature=float(temperature),
                        max_tokens=int(max_tokens),
                        reasoning_effort="off",
                        stream=True,
                    )
                    text_parts: list[str] = []
                    tool_slots: dict[int, dict[str, Any]] = {}
                    comp_tok = 0
                    for ch in backend_obj.stream_generate(req):
                        if ch.text_delta:
                            text_parts.append(_clean_stream_piece(ch.text_delta))
                        if ch.tool_call_delta is not None:
                            d = ch.tool_call_delta
                            idx = int(d["index"])
                            slot = tool_slots.setdefault(
                                idx,
                                {"id": d.get("id", f"call_{idx}"), "name": d.get("name", ""), "args": ""},
                            )
                            if d.get("arguments_delta"):
                                slot["args"] += d["arguments_delta"]
                        if ch.usage:
                            comp_tok = int(ch.usage.get("completion_tokens", 0) or 0)
                    tcs = tuple(
                        {
                            "id": tool_slots[i]["id"],
                            "type": "function",
                            "function": {
                                "name": tool_slots[i]["name"],
                                "arguments": tool_slots[i]["args"] or "{}",
                            },
                        }
                        for i in sorted(tool_slots)
                    )
                    return LLMResponse(
                        content="".join(text_parts),
                        tool_calls=tcs,
                        completion_tokens=comp_tok,
                    )

                llm_backend = CallableLLMBackend(_gen)
            else:
                def _fallback_gen(
                    messages: list[dict[str, Any]],
                    *,
                    tools: list[dict[str, Any]],
                    temperature: float,
                    max_tokens: int,
                    branch_id: str,
                    turn: int,
                ) -> LLMResponse:
                    resp = self.web_assistant.engine.complete(
                        messages,
                        tools=tools,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                    return LLMResponse(
                        content=str(getattr(resp, "content", "") or ""),
                        tool_calls=tuple(getattr(resp, "tool_calls", ()) or ()),
                    )

                llm_backend = CallableLLMBackend(_fallback_gen)

            cfg = SWESearchConfig(
                num_branches=max(1, int(num_branches)),
                max_turns_per_branch=max(1, int(max_turns_per_branch)),
                max_tokens_per_turn=1536,
            )
            agent = TreeSearchSWEAgent(llm_backend, cfg)
            return agent.solve(
                self.workspace_root,
                issue,
                repro_cmd=repro_cmd,
                regression_cmd=regression_cmd,
            )

        return self._run(_op)

    def apply_patch_diff(self, diff_text: str) -> dict[str, Any]:
        """Apply a clean unified diff returned by ``/search`` to ``workspace_root`` via ``git apply``."""
        if self.workspace_root is None:
            return {"ok": False, "error": "No workspace configured."}
        if not diff_text.strip():
            return {"ok": False, "error": "Empty diff."}

        def _op() -> dict[str, Any]:
            proc = subprocess.run(
                ["git", "apply", "--whitespace=nowarn", "-"],
                input=diff_text,
                cwd=str(self.workspace_root),
                capture_output=True,
                text=True,
                timeout=15.0,
                check=False,
            )
            if proc.returncode != 0:
                return {"ok": False, "error": (proc.stderr or proc.stdout or "git apply failed").strip()}
            return {"ok": True, "message": "Applied winning patch cleanly to working tree."}

        return self._run(_op)

    def chat(
        self,
        message: str,
        *,
        images: Sequence[str | Path] | None = None,
        web_search: bool = True,
        thinking: bool = False,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        """Run one synchronous chat turn and return the completed turn payload."""
        done_ev: dict[str, Any] | None = None
        for ev in self.stream_chat(
            message,
            images=images,
            web_search=web_search,
            thinking=thinking,
            interactive_permissions=False,
            temperature=temperature,
        ):
            if ev.get("type") == "done":
                done_ev = ev
            elif ev.get("type") == "error":
                raise RuntimeError(str(ev.get("detail") or "chat turn failed"))
        if done_ev is None:
            raise RuntimeError("chat turn ended without a completion event")
        return done_ev

    def stream_chat(
        self,
        message: str,
        *,
        images: Sequence[str | Path] | None = None,
        web_search: bool = True,
        thinking: bool = True,
        interactive_permissions: bool = False,
        prompt_reads: bool = True,
        temperature: float | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Stream thinking, inline permission handshakes, tool execution, answer text, and tok/s."""
        text = message.strip()
        if not text and not images:
            raise ValueError("Message cannot be empty.")
        prompt = text or "Describe what is shown in the attached image(s)."
        resolved_images, tmp_paths = _resolve_image_inputs(images or [])
        ev_q: queue.Queue[dict[str, Any] | None] = queue.Queue()

        def _worker() -> None:
            t0 = time.perf_counter()
            try:
                active = self.web_assistant if web_search else self.offline_assistant
                other = self.offline_assistant if web_search else self.web_assistant
                loader = getattr(active.engine, "_ensure_loaded", None)

                if not callable(loader):
                    try:
                        res = active.chat_turn(
                            prompt,
                            images=resolved_images or None,
                            is_reasoning=bool(thinking),
                            observe_memory=False,
                        )
                    except TypeError:
                        res = active.chat_turn(
                            prompt,
                            images=resolved_images or None,
                            is_reasoning=bool(thinking),
                        )
                    other.session.append_message({"role": "user", "content": prompt})
                    other.session.append_message({"role": "assistant", "content": res.answer})
                    clean_ans = _clean_display_answer(res.answer)
                    elapsed_s = max(1e-3, time.perf_counter() - t0)
                    used_tools = [str(tc.get("name", "")) for tc in (res.tool_calls or []) if tc.get("name")]
                    tok_count = int(res.telemetry.get("completion_tokens", 0) or 0) or max(
                        1, len(clean_ans.split())
                    )
                    self._save_turn(prompt, clean_ans)
                    memory_events = _observe_turn_safe(
                        active.memory,
                        prompt,
                        clean_ans,
                        session_id=self.session_id,
                        project_hint=self.workspace_enabled,
                    )
                    if clean_ans:
                        ev_q.put({"type": "text", "delta": clean_ans})
                    ev_q.put(
                        {
                            "type": "done",
                            "answer": clean_ans,
                            "thinking": "",
                            "elapsed_s": round(elapsed_s, 2),
                            "tok_s": round(tok_count / elapsed_s, 1),
                            "tokens": tok_count,
                            "tools_used": used_tools,
                            "memory_used": len(res.memory_hits),
                            "memory_events": memory_events,
                            "web_search": bool(web_search),
                            "thinking_enabled": bool(thinking),
                            "success": bool(res.success),
                        }
                    )
                    return

                from sg_infer.server.app import GenerationRequest

                backend = loader()
                resolved_blocks = _recall_for_turn(active.memory, prompt, top_k=6)
                if resolved_blocks:
                    rendered_mem = "\n".join(format_provenance_block(blk) for blk in resolved_blocks)
                    effective_prompt = f"{prompt}\n\n<recalled_memory>\n{rendered_mem}\n</recalled_memory>"
                else:
                    effective_prompt = prompt

                messages = compact_chat_history(active.session.build_messages())
                messages.append({"role": "user", "content": effective_prompt})
                openai_tools = active.tool_registry.to_openai_tools()
                eff_temp = (
                    float(temperature)
                    if temperature is not None
                    else float(self.chat_temperature)
                )

                all_thinking_parts: list[str] = []
                final_answer_parts: list[str] = []
                used_tools: list[str] = []
                total_tokens = 0
                decode_window_s = 0.0
                decode_window_tokens = 0
                loop_broken = False
                loop_reason = ""

                for round_idx in range(8):
                    req = GenerationRequest(
                        request_id=f"spruce_{uuid.uuid4().hex[:12]}",
                        model=active.engine.model_id,
                        messages=copy.deepcopy(messages),
                        tools=openai_tools or None,
                        temperature=eff_temp,
                        top_p=DEFAULT_CHAT_TOP_P,
                        max_tokens=4096 if thinking else 1536,
                        reasoning_effort="high" if thinking else "off",
                        stream=True,
                        images=list(resolved_images) if (round_idx == 0 and resolved_images) else None,
                    )
                    round_text: list[str] = []
                    round_think: list[str] = []
                    tool_slots: dict[int, dict[str, Any]] = {}
                    round_tokens = 0
                    t_round_start = time.perf_counter()
                    t_first_tok: float | None = None
                    text_breaker = RepeatNgramBreaker()
                    think_breaker = RepeatNgramBreaker()

                    for chunk in backend.stream_generate(req):
                        if chunk.reasoning_delta:
                            piece = _clean_stream_piece(chunk.reasoning_delta)
                            if piece:
                                if t_first_tok is None:
                                    t_first_tok = time.perf_counter()
                                trip_th = think_breaker.feed(piece)
                                if trip_th.tripped:
                                    loop_broken = True
                                    loop_reason = f"thinking:{trip_th.reason}"
                                    break
                                round_think.append(piece)
                                all_thinking_parts.append(piece)
                                if thinking:
                                    ev_q.put({"type": "thinking", "delta": piece})
                        if chunk.text_delta:
                            piece = _clean_stream_piece(chunk.text_delta)
                            if piece:
                                if t_first_tok is None:
                                    t_first_tok = time.perf_counter()
                                trip_tx = text_breaker.feed(piece)
                                if trip_tx.tripped:
                                    loop_broken = True
                                    loop_reason = f"text:{trip_tx.reason}"
                                    notice = "\n\n[stopped repeated output loop]"
                                    ev_q.put({"type": "text", "delta": notice})
                                    break
                                round_text.append(piece)
                                ev_q.put({"type": "text", "delta": piece})
                        if chunk.tool_call_delta is not None:
                            d = chunk.tool_call_delta
                            idx = int(d["index"])
                            slot = tool_slots.setdefault(
                                idx,
                                {"id": d.get("id", f"call_{idx}"), "name": d.get("name", ""), "args": ""},
                            )
                            if d.get("arguments_delta"):
                                slot["args"] += d["arguments_delta"]
                        if chunk.usage:
                            round_tokens = int(chunk.usage.get("completion_tokens", 0) or 0)

                    if text_breaker.tripped:
                        trimmed = trim_repeated_tail("".join(round_text), text_breaker.trip_result)
                        round_text = [trimmed] if trimmed else []
                    if think_breaker.tripped:
                        trimmed_th = trim_repeated_tail("".join(round_think), think_breaker.trip_result)
                        round_think = [trimmed_th] if trimmed_th else []

                    t_round_end = time.perf_counter()
                    if round_tokens <= 0:
                        round_tokens = max(0, len(("".join(round_think) + "".join(round_text)).split()))
                    total_tokens += round_tokens
                    if t_first_tok is not None and round_tokens >= 2:
                        decode_window_s += max(1e-4, t_round_end - t_first_tok)
                        decode_window_tokens += round_tokens - 1
                    elif round_tokens > 0:
                        decode_window_s += max(1e-4, t_round_end - t_round_start)
                        decode_window_tokens += round_tokens

                    if tool_slots and openai_tools:
                        oai_calls: list[dict[str, Any]] = []
                        parsed_calls: list[ToolCallResult] = []
                        for idx in sorted(tool_slots):
                            slot = tool_slots[idx]
                            try:
                                args_obj = json.loads(slot["args"]) if slot["args"] else {}
                            except json.JSONDecodeError:
                                args_obj = {}
                            if not isinstance(args_obj, dict):
                                args_obj = {}
                            fn_name = str(slot["name"])
                            call_id = str(slot["id"])
                            used_tools.append(fn_name)
                            oai_calls.append(
                                {
                                    "id": call_id,
                                    "type": "function",
                                    "function": {
                                        "name": fn_name,
                                        "arguments": json.dumps(args_obj, separators=(",", ":")),
                                    },
                                }
                            )
                            parsed_calls.append(
                                ToolCallResult(
                                    id=call_id,
                                    name=fn_name,
                                    arguments=args_obj,
                                    dialect=getattr(backend, "tool_dialect", "json"),
                                )
                            )
                        asst_msg: dict[str, Any] = {
                            "role": "assistant",
                            "content": "".join(round_text),
                            "tool_calls": oai_calls,
                        }
                        if round_think:
                            asst_msg["reasoning_content"] = "".join(round_think)
                        messages.append(asst_msg)

                        for tc in parsed_calls:
                            category = (
                                "tier0_safe"
                                if tc.name in _MEMORY_TIER0_TOOLS
                                else classify_tool(tc.name)
                            )
                            needs_interactive_prompt = (
                                interactive_permissions
                                and self.permission_manager.mode == "interactive"
                                and category != "tier0_safe"
                                and (prompt_reads or category != "read")
                                and not self.permission_manager.is_category_granted(category)
                            )
                            approved_via_prompt = False
                            if needs_interactive_prompt:
                                preview: ActionPreview = build_action_preview(
                                    tc.name, tc.arguments, self.workspace_root
                                )
                                reply_ev = threading.Event()
                                decision_box: list[str] = ["n"]

                                def _reply(
                                    dec: str | bool,
                                    _ev: threading.Event = reply_ev,
                                    _box: list[str] = decision_box,
                                ) -> None:
                                    if isinstance(dec, bool):
                                        _box[0] = "y" if dec else "n"
                                    else:
                                        _box[0] = str(dec).strip().lower()
                                    _ev.set()

                                ev_q.put(
                                    {
                                        "type": "permission_request",
                                        "name": tc.name,
                                        "category": category,
                                        "arguments": copy.deepcopy(tc.arguments),
                                        "preview": preview,
                                        "reply": _reply,
                                    }
                                )
                                reply_ev.wait()
                                choice = decision_box[0]
                                if choice in ("a", "always"):
                                    self.permission_manager.grant_category(category)
                                    approved_via_prompt = True
                                elif choice in ("y", "yes", "allow"):
                                    approved_via_prompt = True
                                else:
                                    denied_res = ToolExecutionResult(
                                        tool_call_id=tc.id,
                                        name=tc.name,
                                        ok=False,
                                        output="",
                                        error=(
                                            f"User denied permission to run {tc.name!r} "
                                            f"(category={category}). Respect this decision."
                                        ),
                                    )
                                    ev_q.put(
                                        {
                                            "type": "tool_denied",
                                            "name": tc.name,
                                            "category": category,
                                        }
                                    )
                                    messages.append(denied_res.to_openai_tool_message())
                                    continue

                            ev_q.put({"type": "tool", "name": tc.name, "arguments": copy.deepcopy(tc.arguments)})
                            pre_snap = None
                            if (
                                self.workspace_root is not None
                                and tc.name in ("edit_hunk", "edit_file", "write_file")
                                and isinstance(tc.arguments.get("path"), str)
                            ):
                                try:
                                    pre_snap = self.session_store.record_pre_edit(
                                        self.session_record,
                                        self.workspace_root,
                                        str(tc.arguments["path"]),
                                        tool_name=tc.name,
                                    )
                                except Exception:  # noqa: BLE001
                                    pre_snap = None

                            # Temporarily bypass redundant prompt inside ToolPolicy if already approved
                            prev_cb = active.tool_registry.policy.approval_callback
                            prev_rcb = active.tool_registry.policy.read_approval_callback
                            try:
                                if approved_via_prompt or (
                                    interactive_permissions
                                    and (category == "tier0_safe" or self.permission_manager.is_category_granted(category))
                                ):
                                    active.tool_registry.policy.approval_callback = None
                                    active.tool_registry.policy.read_approval_callback = None
                                exec_res = active.tool_registry.execute(tc)
                            finally:
                                active.tool_registry.policy.approval_callback = prev_cb
                                active.tool_registry.policy.read_approval_callback = prev_rcb

                            if pre_snap is not None and self.workspace_root is not None:
                                if exec_res.ok:
                                    try:
                                        self.session_store.finalize_edit(
                                            self.session_record,
                                            pre_snap,
                                            str(tc.arguments["path"]),
                                        )
                                    except Exception:  # noqa: BLE001
                                        pass
                                elif self.session_record.edit_stack and self.session_record.edit_stack[-1] is pre_snap:
                                    self.session_record.edit_stack.pop()

                            ev_q.put({"type": "tool_done", "name": tc.name, "ok": bool(exec_res.ok)})
                            messages.append(exec_res.to_openai_tool_message())
                        continue

                    final_answer_parts = round_text
                    break

                clean_answer = _clean_display_answer("".join(final_answer_parts))
                clean_thinking = _clean_display_answer("".join(all_thinking_parts))
                # Bound stored session KV message size so one giant turn never fills the 8K KV cache
                kv_user = fold_oversized_text(prompt, max_chars=3600, label="user message")
                kv_answer = fold_oversized_text(clean_answer, max_chars=3600, label="assistant reply")
                active.session.append_message({"role": "user", "content": kv_user})
                active.session.append_message({"role": "assistant", "content": kv_answer})
                other.session.append_message({"role": "user", "content": kv_user})
                other.session.append_message({"role": "assistant", "content": kv_answer})
                self._save_turn(prompt, clean_answer)
                memory_events = _observe_turn_safe(
                    active.memory,
                    prompt,
                    clean_answer,
                    session_id=self.session_id,
                    project_hint=self.workspace_enabled,
                )

                elapsed_s = max(1e-3, time.perf_counter() - t0)
                tok_s = (
                    decode_window_tokens / decode_window_s
                    if decode_window_s > 0 and decode_window_tokens > 0
                    else (total_tokens / elapsed_s if total_tokens > 0 else 0.0)
                )
                ev_q.put(
                    {
                        "type": "done",
                        "answer": clean_answer,
                        "thinking": clean_thinking,
                        "elapsed_s": round(elapsed_s, 2),
                        "tok_s": round(tok_s, 1),
                        "tokens": int(total_tokens),
                        "tools_used": used_tools,
                        "memory_used": len(resolved_blocks),
                        "memory_events": memory_events,
                        "web_search": bool(web_search),
                        "thinking_enabled": bool(thinking),
                        "loop_broken": loop_broken,
                        "loop_reason": loop_reason,
                        "success": True,
                    }
                )
            except Exception as exc:  # noqa: BLE001
                logger.exception("Terminal daily chat turn failed")
                ev_q.put({"type": "error", "detail": str(exc)})
            finally:
                for p in tmp_paths:
                    p.unlink(missing_ok=True)
                ev_q.put(None)

        if self._executor is not None:
            self._executor.submit(_worker)
        else:
            def _locked_worker() -> None:
                with self._lock:
                    _worker()

            threading.Thread(target=_locked_worker, daemon=True).start()

        while True:
            item = ev_q.get()
            if item is None:
                break
            yield item

    def _export_profile_locked(self, path: Path | None) -> str:
        mem = getattr(self.web_assistant, "memory", None)
        export_fn = getattr(mem, "export_profile_markdown", None)
        md = ""
        if callable(export_fn):
            try:
                md = str(export_fn(path=path) if path is not None else export_fn())
            except TypeError:
                md = str(export_fn(path) if path is not None else export_fn())
            except Exception:  # noqa: BLE001
                logger.debug("export_profile_markdown failed", exc_info=True)
        if not md and path is not None and path.is_file():
            md = path.read_text(encoding="utf-8", errors="replace")
        return md

    def _profile_summary_locked(self) -> dict[str, Any]:
        mem = getattr(self.web_assistant, "memory", None)
        fn = getattr(mem, "profile_summary", None)
        if not callable(fn):
            return {}
        try:
            res = fn()
            return dict(res) if isinstance(res, dict) else {}
        except Exception:  # noqa: BLE001
            logger.debug("profile_summary failed", exc_info=True)
            return {}

    def _recent_memory_events_locked(self, limit: int = 10) -> list[dict[str, Any]]:
        mem = getattr(self.web_assistant, "memory", None)
        fn = getattr(mem, "recent_memory_events", None)
        if not callable(fn):
            return []
        try:
            raw = fn(limit=max(1, int(limit)))
        except TypeError:
            raw = fn(max(1, int(limit)))
        except Exception:  # noqa: BLE001
            logger.debug("recent_memory_events failed", exc_info=True)
            return []
        return [_normalize_memory_event(e) for e in (raw or [])]

    def get_profile(self) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            path = self.profile_md_path
            md = self._export_profile_locked(path)
            summary = self._profile_summary_locked()
            events = self._recent_memory_events_locked(limit=10)
            return {
                "markdown": md,
                "path": str(path) if path is not None else "",
                "summary": summary,
                "recent_events": events,
            }

        return self._run(_op)

    def sync_profile_markdown(self, md_text_or_path: str | Path | None = None) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            mem = getattr(self.web_assistant, "memory", None)
            sync_fn = getattr(mem, "sync_from_markdown", None)
            path = self.profile_md_path
            if not callable(sync_fn):
                return {
                    "ok": False,
                    "path": str(path) if path is not None else "",
                    "counts": {},
                    "summary": self._profile_summary_locked(),
                    "error": "Memory backend does not support USER_PROFILE.md sync.",
                }
            if md_text_or_path is None:
                if path is None:
                    return {
                        "ok": False,
                        "path": "",
                        "counts": {},
                        "summary": self._profile_summary_locked(),
                        "error": "No USER_PROFILE.md path configured.",
                    }
                if not path.is_file():
                    return {
                        "ok": False,
                        "path": str(path),
                        "counts": {},
                        "summary": self._profile_summary_locked(),
                        "error": f"Profile file not found: {path}",
                    }
                target: str | Path = path
            elif isinstance(md_text_or_path, Path):
                target = md_text_or_path.expanduser()
                if not target.is_file():
                    return {
                        "ok": False,
                        "path": str(target),
                        "counts": {},
                        "summary": self._profile_summary_locked(),
                        "error": f"Profile file not found: {target}",
                    }
            else:
                target = str(md_text_or_path)

            counts = dict(sync_fn(target) or {})
            if path is not None:
                self._export_profile_locked(path)
            summary = self._profile_summary_locked()
            return {
                "ok": True,
                "path": str(path) if path is not None else "",
                "counts": counts,
                "summary": summary,
            }

        return self._run(_op)

    def forget_memory(self, topic: str) -> dict[str, Any]:
        clean_topic = str(topic or "").strip()
        if not clean_topic:
            return {"ok": False, "topic": "", "deleted": {}, "error": "Topic cannot be empty."}

        def _op() -> dict[str, Any]:
            mem = getattr(self.web_assistant, "memory", None)
            forget_fn = getattr(mem, "forget_entity", None)
            if not callable(forget_fn):
                return {
                    "ok": False,
                    "topic": clean_topic,
                    "deleted": {},
                    "error": "Memory backend does not support forget_entity.",
                }
            try:
                deleted = dict(forget_fn(clean_topic, reason="cli_forget") or {})
            except TypeError:
                deleted = dict(forget_fn(clean_topic) or {})
            if self.profile_md_path is not None:
                self._export_profile_locked(self.profile_md_path)
            return {
                "ok": True,
                "topic": clean_topic,
                "deleted": deleted,
            }

        return self._run(_op)

    def undo_memory_event(self, event_id: str | None = None) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            mem = getattr(self.web_assistant, "memory", None)
            undo_fn = getattr(mem, "undo_event", None)
            if not callable(undo_fn):
                return {
                    "ok": False,
                    "event_id": "",
                    "pill": "",
                    "message": "Memory backend does not support undo.",
                }
            events = self._recent_memory_events_locked(limit=20)
            raw_eid = str(event_id or "").strip()
            target_ev: dict[str, Any] | None = None
            eid = ""
            if not raw_eid:
                for ev in events:
                    if bool(ev.get("reversible", True)) and not bool(ev.get("undone", False)):
                        target_ev = ev
                        eid = str(ev.get("event_id") or "")
                        break
                if not eid:
                    return {
                        "ok": False,
                        "event_id": "",
                        "pill": "",
                        "message": "No reversible memory updates to undo.",
                    }
            else:
                exact = [ev for ev in events if str(ev.get("event_id") or "") == raw_eid]
                if exact:
                    target_ev = exact[0]
                    eid = raw_eid
                else:
                    pref = [
                        ev
                        for ev in events
                        if str(ev.get("event_id") or "").startswith(raw_eid)
                    ]
                    if len(pref) == 1:
                        target_ev = pref[0]
                        eid = str(pref[0].get("event_id") or "")
                    elif len(pref) > 1:
                        return {
                            "ok": False,
                            "event_id": raw_eid,
                            "pill": "",
                            "message": f"Ambiguous memory event ID prefix {raw_eid!r}.",
                        }
                    else:
                        eid = raw_eid

            pill = str(target_ev.get("summary_pill") or "") if target_ev is not None else ""
            ok = bool(undo_fn(eid))
            if ok and self.profile_md_path is not None:
                self._export_profile_locked(self.profile_md_path)
            msg = (
                (f"Undid {pill}" if pill else f"Undid memory event {eid}")
                if ok
                else f"Could not undo memory event {eid} (not found, already undone, or irreversible)."
            )
            return {
                "ok": ok,
                "event_id": eid,
                "pill": pill,
                "message": msg,
            }

        return self._run(_op)

    def recent_memory_events(self, limit: int = 10) -> list[dict[str, Any]]:
        return self._run(lambda: self._recent_memory_events_locked(limit=limit))

    def reset(self) -> None:
        def _op() -> None:
            self._consolidate_and_refresh_locked(refresh_prefix=True)
            self.session_record = self.session_store.new_session(
                self.workspace_root or Path.cwd(),
                model_name=self.session_record.model_name,
                think_mode=self.session_record.think_mode,
            )

        self._run(_op)

    def remember(self, key: str, value: str) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            dec = self.web_assistant.remember(
                key.strip(),
                value.strip(),
                evidence_source=EvidenceSource.EXPLICIT_USER_STATEMENT,
                evidence_ref="spruce_cli",
            )
            return {"accepted": bool(dec.allowed), "reason": str(dec.reason)}

        return self._run(_op)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                self.bg_manager.stop_all()
            except Exception:  # noqa: BLE001
                pass

            def _shutdown_op() -> None:
                try:
                    self._consolidate_and_refresh_locked(refresh_prefix=False)
                finally:
                    self.web_assistant.close()

            try:
                self._run(_shutdown_op)
            finally:
                if self._executor is not None:
                    self._executor.shutdown(wait=True)


# Public alias matching Standard-Gaussian/spruce conventions
DailyChatSession = TerminalDailySession

__all__ = [
    "SCREENED_HEAD_SIDECAR_FILENAME",
    "DEFAULT_SAFE_CHAT_SYSTEM_PROMPT",
    "DEFAULT_SAFE_SYSTEM_PROMPT",
    "DEFAULT_USER_PROFILE_MD_PATH",
    "DEFAULT_WORKSPACE_SYSTEM_PROMPT",
    "DailyChatSession",
    "TerminalDailySession",
    "build_daily_assistant_config",
    "build_safe_tool_registry",
    "build_tiered_tool_registry",
    "detect_screened_head_sidecar",
    "resolve_default_daily_paths",
]
