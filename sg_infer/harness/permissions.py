"""Tiered permission management and inline approval prompts for Maple / Spruce tools.

Enforces clear, fail-closed permission boundaries across three operating modes:
  * ``safe``: Auto-allows only ``tier0_safe`` tools; denies all workspace ``read``, ``edit``,
    and ``shell`` tools with a clear explanation referencing ``--safe``.
  * ``interactive``: Auto-allows ``tier0_safe`` tools; prompts the user inline for ``read``,
    ``edit``, and ``shell`` tools with a concise action preview (including an actual dry-run
    unified diff preview for ``edit_hunk``, ``edit_file``, and ``write_file`` without touching
    disk), supporting ``[y]`` allow once, ``[n]`` deny, and ``[a]`` always allow ``<category>``
    for the current session (strictly category-scoped).
  * ``yolo``: Auto-allows all Tier-0 and Tier-1 tools while preserving workspace path
    confinement and process-group execution timeouts.
"""

from __future__ import annotations

import copy
import difflib
import json
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TextIO

try:
    import termios
    import tty
except ImportError:  # pragma: no cover - non-POSIX fallback
    termios = None  # type: ignore[assignment]
    tty = None  # type: ignore[assignment]

PermissionMode = Literal["interactive", "safe", "yolo"]
ToolCategory = Literal["tier0_safe", "read", "edit", "shell"]

TIER0_SAFE_TOOLS: frozenset[str] = frozenset(
    {
        "web_search",
        "web_fetch",
        "search_devdocs",
        "create_pdf",
        "save_file",
        "remember",
        "recall",
        "memory_save",
        "memory_search",
        "search_memory",
        "remember_fact",
        "forget_memory",
        "unfold_trace",
    }
)

READ_TOOLS: frozenset[str] = frozenset(
    {
        "build_repo_map",
        "find_symbol",
        "read_symbol",
        "read_file",
        "glob_files",
        "grep_files",
        "grep_search",
        "list_directory",
        "list_dir",
        "stat_file",
        "stat_path",
        "search_docs",
        "git_status_diff",
    }
)

EDIT_TOOLS: frozenset[str] = frozenset(
    {
        "edit_hunk",
        "edit_file",
        "write_file",
        "apply_patch",
    }
)

SHELL_TOOLS: frozenset[str] = frozenset(
    {
        "run_scoped_tests",
        "run_shell",
        "run_command",
        "start_server",
        "stop_server",
    }
)

_VALID_MODES: frozenset[str] = frozenset({"interactive", "safe", "yolo"})

# ANSI styling matching Standard Gaussian palette (#00A4FF blue, #FFB580 peach, #FF9FCD pink)
_ANSI_RESET = "\x1b[0m"
_ANSI_BOLD = "\x1b[1m"
_ANSI_DIM = "\x1b[2m"
_ANSI_SG_BLUE = "\x1b[38;2;0;164;255m"
_ANSI_SG_PEACH = "\x1b[38;2;255;181;128m"
_ANSI_SG_PINK = "\x1b[38;2;255;159;205m"
_ANSI_GREEN = "\x1b[38;2;74;222;128m"
_ANSI_RED = "\x1b[38;2;248;113;113m"
_ANSI_CYAN = "\x1b[38;2;56;189;248m"


def classify_tool(tool_name: str, *, source: str | None = None) -> ToolCategory:
    """Classify a tool name into ``tier0_safe``, ``read``, ``edit``, or ``shell``.

    Unknown tools fail closed to ``shell``.
    """
    name = str(tool_name).strip()
    if name in TIER0_SAFE_TOOLS or (source is not None and source.startswith("tier0_")):
        return "tier0_safe"
    if name in READ_TOOLS:
        return "read"
    if name in EDIT_TOOLS:
        return "edit"
    if name in SHELL_TOOLS:
        return "shell"
    return "shell"


@dataclass(frozen=True)
class ActionPreview:
    """Concise human-readable preview of a pending tool call for user approval."""

    tool_name: str
    category: ToolCategory
    summary: str
    details: str = ""
    diff_preview: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)


def _safe_resolve_workspace_file(workspace_root: Path | None, raw_path: Any) -> tuple[Path | None, str]:
    """Confine ``raw_path`` inside ``workspace_root`` for read-only dry-run previews."""
    if not isinstance(raw_path, str) or not raw_path.strip():
        return None, ""
    text = raw_path.strip()
    if workspace_root is None:
        return None, text
    root = Path(workspace_root).expanduser().resolve()
    cand = Path(text).expanduser()
    resolved = cand.resolve() if cand.is_absolute() else (root / cand).resolve()
    if not resolved.is_relative_to(root):
        return None, f"{text} [OUTSIDE WORKSPACE]"
    rel = resolved.relative_to(root).as_posix() or "."
    return resolved, rel


def _compute_dry_run_edit_diff(
    tool_name: str,
    arguments: dict[str, Any],
    workspace_root: Path | None,
    *,
    max_diff_lines: int = 80,
) -> tuple[str, str]:
    """Compute a dry-run unified diff for ``edit_hunk``/``edit_file``/``write_file`` without mutating disk.

    Returns ``(diff_text, note)``.
    """
    raw_path = arguments.get("path")
    target, rel = _safe_resolve_workspace_file(workspace_root, raw_path)
    if target is None:
        return "", f"Target path: {rel or raw_path!r}"

    if tool_name == "write_file":
        new_content = str(arguments.get("content", ""))
        if target.is_file():
            try:
                old_content = target.read_text(encoding="utf-8", errors="replace")
            except OSError as exc:
                return "", f"Could not read existing file {rel}: {exc}"
            diff_lines = list(
                difflib.unified_diff(
                    old_content.splitlines(keepends=True),
                    new_content.splitlines(keepends=True),
                    fromfile=f"a/{rel}",
                    tofile=f"b/{rel}",
                    n=3,
                )
            )
            note = f"Overwrite {rel} ({len(new_content.encode('utf-8'))} bytes)"
        else:
            diff_lines = list(
                difflib.unified_diff(
                    [],
                    new_content.splitlines(keepends=True),
                    fromfile="/dev/null",
                    tofile=f"b/{rel}",
                    n=3,
                )
            )
            note = f"Create new file {rel} ({len(new_content.encode('utf-8'))} bytes)"
    else:
        # edit_hunk (old_str/new_str + optional symbol) or edit_file (target/replacement)
        if not target.is_file():
            return "", f"File not found: {rel}"
        try:
            original = target.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            return "", f"Could not read {rel}: {exc}"

        if tool_name == "edit_hunk":
            old_str = str(arguments.get("old_str", ""))
            new_str = str(arguments.get("new_str", ""))
            symbol = arguments.get("symbol")
        else:
            old_str = str(arguments.get("target", ""))
            new_str = str(arguments.get("replacement", ""))
            symbol = None

        if not old_str:
            return "", f"Empty target substring for {rel}"

        region_start = 0
        region_end = len(original)
        if symbol and isinstance(symbol, str) and symbol.strip():
            from sg_infer.harness.code_tools import _locate_symbol_in_file

            sym_info = _locate_symbol_in_file(rel, original, symbol.strip())
            if sym_info is None:
                return "", f"Symbol {symbol!r} not found in {rel}"
            lines_ke = original.splitlines(keepends=True)
            region_start = sum(len(ln) for ln in lines_ke[: max(0, sym_info.start_line - 1)])
            region_end = sum(len(ln) for ln in lines_ke[: min(len(lines_ke), sym_info.end_line)])

        from sg_infer.harness.code_tools import (
            _find_exact_occurrences,
            _find_trailing_ws_occurrences,
        )

        search_region = original[region_start:region_end]
        spans = _find_exact_occurrences(search_region, old_str)
        if not spans:
            spans = _find_trailing_ws_occurrences(search_region, old_str)

        if len(spans) == 0:
            return "", f"Match not found in {rel} (edit will fail safely without modifying disk)."
        if len(spans) > 1:
            return "", f"Ambiguous match ({len(spans)} occurrences) in {rel} (edit will fail safely)."

        abs_start = region_start + spans[0][0]
        abs_end = region_start + spans[0][1]
        candidate = original[:abs_start] + new_str + original[abs_end:]
        diff_lines = list(
            difflib.unified_diff(
                original.splitlines(keepends=True),
                candidate.splitlines(keepends=True),
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
                n=3,
            )
        )
        added = sum(1 for ln in diff_lines if ln.startswith("+") and not ln.startswith("+++"))
        removed = sum(1 for ln in diff_lines if ln.startswith("-") and not ln.startswith("---"))
        sym_tag = f" [symbol={symbol}]" if symbol else ""
        note = f"Edit {rel}{sym_tag} (+{added}/-{removed} lines)"

    if len(diff_lines) > max_diff_lines:
        omitted = len(diff_lines) - max_diff_lines
        diff_lines = diff_lines[:max_diff_lines] + [f"... [{omitted} more diff lines omitted]\n"]
    return "".join(diff_lines), note


def build_action_preview(
    tool_name: str,
    arguments: dict[str, Any],
    workspace_root: Path | None = None,
) -> ActionPreview:
    """Build a concise preview (including dry-run unified diff for edit tools) without side effects."""
    args = dict(arguments) if isinstance(arguments, dict) else {}
    category = classify_tool(tool_name)

    if tool_name in ("edit_hunk", "edit_file", "write_file"):
        diff_text, note = _compute_dry_run_edit_diff(tool_name, args, workspace_root)
        return ActionPreview(
            tool_name=tool_name,
            category=category,
            summary=note or f"{tool_name}({args.get('path', '')})",
            details=diff_text or note,
            diff_preview=diff_text,
            arguments=copy.deepcopy(args),
        )

    if tool_name == "apply_patch":
        patch_text = str(args.get("patch", args.get("diff", "")))
        lines = patch_text.splitlines()
        clipped = "\n".join(lines[:60]) + (f"\n... [{len(lines) - 60} more lines]" if len(lines) > 60 else "")
        return ActionPreview(
            tool_name=tool_name,
            category=category,
            summary=f"Apply patch ({len(lines)} lines)",
            details=clipped,
            diff_preview=clipped,
            arguments=copy.deepcopy(args),
        )

    if tool_name in ("run_shell", "run_command", "start_server"):
        cmd = str(args.get("command", ""))
        is_bg = bool(args.get("background", False)) or tool_name == "start_server"
        port = args.get("port")
        timeout = args.get("timeout_s", args.get("startup_timeout_s"))
        tags: list[str] = []
        if is_bg:
            tags.append("background")
        if port is not None:
            tags.append(f"port={port}")
        if timeout is not None:
            tags.append(f"timeout={timeout}s")
        t_note = f" ({', '.join(tags)})" if tags else ""
        cwd_note = f"cwd: {workspace_root}" if workspace_root is not None else ""
        details = f"$ {cmd}" + (f"\n{cwd_note}" if cwd_note else "")
        verb = "Start local server" if is_bg else "Run shell command"
        return ActionPreview(
            tool_name=tool_name,
            category=category,
            summary=f"{verb}{t_note}: {cmd[:90]}",
            details=details,
            arguments=copy.deepcopy(args),
        )

    if tool_name == "stop_server":
        pid = args.get("pid")
        port = args.get("port")
        return ActionPreview(
            tool_name=tool_name,
            category=category,
            summary=f"Stop background server (pid={pid}, port={port})",
            details=f"pid={pid} port={port}",
            arguments=copy.deepcopy(args),
        )

    if tool_name == "run_scoped_tests":
        cmd = str(args.get("test_cmd", ""))
        timeout = args.get("timeout_s", 45)
        return ActionPreview(
            tool_name=tool_name,
            category=category,
            summary=f"Run scoped tests (timeout={timeout}s): {cmd[:90]}",
            details=f"$ {cmd}",
            arguments=copy.deepcopy(args),
        )

    # Read-only workspace inspection tools
    if tool_name == "read_file":
        path = args.get("path", "")
        s_ln = args.get("start_line")
        e_ln = args.get("end_line")
        span = f":{s_ln}-{e_ln}" if (s_ln is not None or e_ln is not None) else ""
        return ActionPreview(
            tool_name=tool_name,
            category=category,
            summary=f"Read file {path}{span}",
            details=f"path={path}{span}",
            arguments=copy.deepcopy(args),
        )

    if tool_name == "read_symbol":
        path = args.get("path", "")
        sym = args.get("symbol_or_lines", "")
        return ActionPreview(
            tool_name=tool_name,
            category=category,
            summary=f"Read symbol {sym!r} in {path}",
            details=f"path={path} target={sym}",
            arguments=copy.deepcopy(args),
        )

    if tool_name == "find_symbol":
        name = args.get("name", "")
        return ActionPreview(
            tool_name=tool_name,
            category=category,
            summary=f"Find symbol {name!r}",
            details=f"name={name}",
            arguments=copy.deepcopy(args),
        )

    if tool_name == "build_repo_map":
        focus = args.get("focus_paths") or args.get("focus_symbols") or []
        return ActionPreview(
            tool_name=tool_name,
            category=category,
            summary=f"Build repository map (max_tokens={args.get('max_tokens', 1500)})",
            details=f"focus={focus}" if focus else "scope=workspace",
            arguments=copy.deepcopy(args),
        )

    if tool_name in ("grep_search", "grep_files", "glob_files", "search_docs"):
        pat = args.get("pattern", args.get("query", ""))
        path = args.get("path", ".")
        return ActionPreview(
            tool_name=tool_name,
            category=category,
            summary=f"{tool_name} {pat!r} in {path}",
            details=f"query={pat!r} path={path}",
            arguments=copy.deepcopy(args),
        )

    # Tier-0 local memory & trace unfolding tools
    if tool_name == "search_memory":
        query = args.get("query", "")
        top_k = args.get("top_k", 6)
        return ActionPreview(
            tool_name=tool_name,
            category=category,
            summary=f"Search local memory for {query!r} (top_k={top_k})",
            details=f"query={query!r} top_k={top_k}",
            arguments=copy.deepcopy(args),
        )

    if tool_name == "remember_fact":
        key = args.get("key", "")
        val = str(args.get("value", ""))
        scope = args.get("scope", "global")
        val_short = val if len(val) <= 80 else val[:77] + "..."
        return ActionPreview(
            tool_name=tool_name,
            category=category,
            summary=f"Remember {scope} fact {key!r} = {val_short!r}",
            details=f"scope={scope} key={key!r} value={val!r}",
            arguments=copy.deepcopy(args),
        )

    if tool_name == "forget_memory":
        topic = args.get("topic", "")
        reason = args.get("reason", "user_requested_forget")
        return ActionPreview(
            tool_name=tool_name,
            category=category,
            summary=f"Forget memory matching {topic!r}",
            details=f"topic={topic!r} reason={reason!r}",
            arguments=copy.deepcopy(args),
        )

    if tool_name == "unfold_trace":
        handle = args.get("handle", args.get("ref_id", ""))
        line_query = args.get("line_query")
        max_tokens = args.get("max_tokens", 1024)
        q_tag = f" query={line_query!r}" if line_query else ""
        return ActionPreview(
            tool_name=tool_name,
            category=category,
            summary=f"Unfold trace {handle!r}{q_tag} (max_tokens={max_tokens})",
            details=f"handle={handle!r}{q_tag} max_tokens={max_tokens}",
            arguments=copy.deepcopy(args),
        )

    compact_args = json.dumps(args, sort_keys=True, default=str)
    if len(compact_args) > 200:
        compact_args = compact_args[:197] + "..."
    return ActionPreview(
        tool_name=tool_name,
        category=category,
        summary=f"{tool_name}({compact_args})",
        details=compact_args,
        arguments=copy.deepcopy(args),
    )


def _format_preview_box(preview: ActionPreview, *, use_color: bool) -> str:
    """Render a clean Standard Gaussian approval box for terminal display."""
    cat_colors = {
        "read": _ANSI_SG_BLUE,
        "edit": _ANSI_SG_PEACH,
        "shell": _ANSI_SG_PINK,
        "tier0_safe": _ANSI_GREEN,
    }
    if use_color:
        accent = cat_colors.get(preview.category, _ANSI_SG_BLUE)
        border = f"{accent}│{_ANSI_RESET}"
        header = (
            f"{accent}╭─{_ANSI_RESET} {_ANSI_BOLD}Maple Approval{_ANSI_RESET} "
            f"{accent}[{preview.category}]{_ANSI_RESET} {_ANSI_DIM}· {preview.tool_name}{_ANSI_RESET}"
        )
        lines = [header, f"{border} {_ANSI_BOLD}{preview.summary}{_ANSI_RESET}"]
        if preview.details and preview.details != preview.summary:
            for raw_ln in preview.details.splitlines()[:45]:
                if raw_ln.startswith("+") and not raw_ln.startswith("+++"):
                    lines.append(f"{border} {_ANSI_GREEN}{raw_ln}{_ANSI_RESET}")
                elif raw_ln.startswith("-") and not raw_ln.startswith("---"):
                    lines.append(f"{border} {_ANSI_RED}{raw_ln}{_ANSI_RESET}")
                elif raw_ln.startswith("@@"):
                    lines.append(f"{border} {_ANSI_CYAN}{raw_ln}{_ANSI_RESET}")
                else:
                    lines.append(f"{border} {_ANSI_DIM}{raw_ln}{_ANSI_RESET}")
        lines.append(
            f"{accent}╰─{_ANSI_RESET} "
            f"{_ANSI_BOLD}[y]{_ANSI_RESET} allow once  "
            f"{_ANSI_BOLD}[n]{_ANSI_RESET} deny  "
            f"{_ANSI_BOLD}[a]{_ANSI_RESET} always allow {accent}{preview.category}{_ANSI_RESET} this session: "
        )
        return "\n".join(lines)

    lines = [
        f"+-- Maple Approval [{preview.category}] - {preview.tool_name}",
        f"| {preview.summary}",
    ]
    if preview.details and preview.details != preview.summary:
        for raw_ln in preview.details.splitlines()[:45]:
            lines.append(f"| {raw_ln}")
    lines.append(
        f"+-- [y] allow once  [n] deny  [a] always allow {preview.category} this session: "
    )
    return "\n".join(lines)


def _read_single_key_tty(input_stream: TextIO) -> str:
    """Read a single keypress from a TTY using ``termios``/``tty`` cleanly."""
    if termios is None or tty is None:
        return input_stream.readline().strip().lower()[:1]
    fd = input_stream.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = input_stream.read(1)
        if ch in ("\x03", "\x04", "\x1b"):  # Ctrl-C, Ctrl-D, ESC
            return "n"
        return ch.strip().lower()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


def prompt_inline_approval(
    preview: ActionPreview,
    *,
    stream: TextIO | None = None,
    input_stream: TextIO | None = None,
) -> Literal["y", "n", "a"]:
    """Render the approval box and read ``y``, ``n``, or ``a`` (1-key on TTY, line on non-TTY)."""
    out = stream if stream is not None else sys.stderr
    inp = input_stream if input_stream is not None else sys.stdin
    out_is_tty = bool(getattr(out, "isatty", lambda: False)())
    inp_is_tty = bool(getattr(inp, "isatty", lambda: False)())

    box = _format_preview_box(preview, use_color=out_is_tty)
    out.write("\n" + box)
    out.flush()

    choice = ""
    if inp_is_tty:
        try:
            choice = _read_single_key_tty(inp)
            out.write(f"{choice or 'n'}\n")
            out.flush()
        except Exception:  # noqa: BLE001
            choice = "n"
    else:
        try:
            if input_stream is None:
                raw = input()
            else:
                raw = inp.readline()
            choice = raw.strip().lower()[:1]
        except EOFError:
            choice = "n"

    if choice == "y":
        return "y"
    if choice == "a":
        return "a"
    return "n"


def _normalize_decision(raw: Any) -> Literal["allow_once", "allow_always", "deny"]:
    if isinstance(raw, bool):
        return "allow_once" if raw else "deny"
    if isinstance(raw, str):
        tok = raw.strip().lower()
        if tok in ("y", "yes", "allow", "once", "allow_once"):
            return "allow_once"
        if tok in ("a", "always", "allow_always", "session"):
            return "allow_always"
        return "deny"
    return "deny"


class PermissionManager:
    """Session-scoped tiered permission manager pluggable into ``ToolPolicy`` callbacks."""

    def __init__(
        self,
        mode: PermissionMode = "interactive",
        workspace_root: Path | str | None = None,
        *,
        prompt_fn: Callable[[ActionPreview], Any] | None = None,
        on_edit_snapshot: Callable[[str, dict[str, Any], ActionPreview], None] | None = None,
    ) -> None:
        if mode not in _VALID_MODES:
            raise ValueError(f"Invalid permission mode {mode!r}; expected one of {sorted(_VALID_MODES)}.")
        self.mode: PermissionMode = mode
        self.workspace_root: Path | None = (
            Path(workspace_root).expanduser().resolve() if workspace_root is not None else None
        )
        self.prompt_fn = prompt_fn
        self.on_edit_snapshot = on_edit_snapshot
        self._lock = threading.RLock()
        self._session_grants: set[ToolCategory] = set()
        self._last_denial_reason: str | None = None
        self.history: list[dict[str, Any]] = []

    @property
    def last_denial_reason(self) -> str | None:
        with self._lock:
            return self._last_denial_reason

    def classify(self, tool_name: str, *, source: str | None = None) -> ToolCategory:
        return classify_tool(tool_name, source=source)

    def grant_category(self, category: ToolCategory) -> None:
        with self._lock:
            self._session_grants.add(category)

    def revoke_category(self, category: ToolCategory) -> None:
        with self._lock:
            self._session_grants.discard(category)

    def granted_categories(self) -> frozenset[ToolCategory]:
        with self._lock:
            return frozenset(self._session_grants)

    def is_category_granted(self, category: ToolCategory) -> bool:
        with self._lock:
            return category in self._session_grants

    def requires_approval(self, tool_name: str, *, source: str | None = None) -> bool:
        """Return True if executing ``tool_name`` currently requires an interactive check or denial."""
        category = classify_tool(tool_name, source=source)
        if category == "tier0_safe":
            return False
        if self.mode == "yolo":
            return False
        if self.mode == "safe":
            return True
        with self._lock:
            return category not in self._session_grants

    def _emit_edit_snapshot(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        preview: ActionPreview | None = None,
    ) -> None:
        if self.on_edit_snapshot is None:
            return
        eff_preview = (
            preview
            if preview is not None
            else build_action_preview(tool_name, arguments, self.workspace_root)
        )
        self.on_edit_snapshot(tool_name, copy.deepcopy(arguments), eff_preview)

    def check_tool_allowed(self, tool_name: str, arguments: dict[str, Any]) -> bool:
        """Evaluate whether ``tool_name`` with ``arguments`` is allowed.

        Directly pluggable into BOTH ``ToolPolicy.approval_callback`` and
        ``ToolPolicy.read_approval_callback``.
        """
        category = classify_tool(tool_name)

        # Tier-0 safe tools are ALWAYS auto-allowed across safe, interactive, and yolo modes
        if category == "tier0_safe":
            with self._lock:
                self._last_denial_reason = None
                self.history.append(
                    {"tool": tool_name, "category": category, "allowed": True, "reason": "tier0_auto"}
                )
            return True

        if self.mode == "safe":
            msg = (
                f"Tool {tool_name!r} ({category}) denied: workspace tools are disabled in --safe mode. "
                "Only Tier-0 safe tools are allowed; relaunch without --safe to enable workspace tools."
            )
            with self._lock:
                self._last_denial_reason = msg
                self.history.append(
                    {"tool": tool_name, "category": category, "allowed": False, "reason": "safe_mode"}
                )
            return False

        if self.mode == "yolo":
            if category == "edit":
                self._emit_edit_snapshot(tool_name, arguments)
            with self._lock:
                self._last_denial_reason = None
                self.history.append(
                    {"tool": tool_name, "category": category, "allowed": True, "reason": "yolo_auto"}
                )
            return True

        # Interactive mode: serialize prompts so concurrent batches never interleave UI
        with self._lock:
            if category in self._session_grants:
                self._last_denial_reason = None
                if category == "edit":
                    self._emit_edit_snapshot(tool_name, arguments)
                self.history.append(
                    {
                        "tool": tool_name,
                        "category": category,
                        "allowed": True,
                        "reason": f"session_grant:{category}",
                    }
                )
                return True

            preview = build_action_preview(tool_name, arguments, self.workspace_root)
            prompter = self.prompt_fn if self.prompt_fn is not None else prompt_inline_approval
            decision = _normalize_decision(prompter(preview))

            if decision == "allow_always":
                self._session_grants.add(category)
                self._last_denial_reason = None
                if category == "edit":
                    self._emit_edit_snapshot(tool_name, arguments, preview)
                self.history.append(
                    {
                        "tool": tool_name,
                        "category": category,
                        "allowed": True,
                        "reason": f"user_always:{category}",
                    }
                )
                return True

            if decision == "allow_once":
                self._last_denial_reason = None
                if category == "edit":
                    self._emit_edit_snapshot(tool_name, arguments, preview)
                self.history.append(
                    {"tool": tool_name, "category": category, "allowed": True, "reason": "user_once"}
                )
                return True

            msg = f"Tool {tool_name!r} ({category}) was denied by the user."
            self._last_denial_reason = msg
            self.history.append(
                {"tool": tool_name, "category": category, "allowed": False, "reason": "user_denied"}
            )
            return False


__all__ = [
    "EDIT_TOOLS",
    "READ_TOOLS",
    "SHELL_TOOLS",
    "TIER0_SAFE_TOOLS",
    "ActionPreview",
    "PermissionManager",
    "PermissionMode",
    "ToolCategory",
    "build_action_preview",
    "classify_tool",
    "prompt_inline_approval",
]
