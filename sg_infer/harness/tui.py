"""Rich-based interactive Apple Silicon terminal HUD & CLI runner for ``sg-harness``.

Provides:
- ``HarnessTUI``: streams dimmed ``<think>`` reasoning, crisp assistant text, tool call panels
  (with unified diff syntax highlighting on ``edit_file`` and ``[PREFETCH HIT -XXms]`` badges),
  concurrent subagent fan-out summaries, and a live Apple M5 Pro hardware HUD status bar.
- ``render_hud_bar``: renders the live status bar
  ``model | effort | tok/s | TTFT ms | Prefix Hit % | Prefetch Saved | Turns`` in both Rich
  styled mode and clean non-TTY ``plain=True`` mode.
- ``run_interactive_session``: interactive REPL & scripted non-TTY runner wired cleanly to
  ``SGAgent`` event callbacks.
"""

from __future__ import annotations

import asyncio
import difflib
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from sg_infer.harness.agent_loop import (
    EFFORT_LEVELS,
    AgentRunResult,
    SGAgent,
)

_EFFORT_STYLES: dict[str, str] = {
    "low": "bold green",
    "medium": "bold cyan",
    "high": "bold yellow",
    "xhigh": "bold magenta",
}

_EDIT_TOOL_NAMES: frozenset[str] = frozenset(
    {"edit_file", "patch_file", "apply_patch", "replace_in_file"}
)


def _detect_chip_label() -> str:
    """Detect Apple Silicon device name cleanly with safe fallback."""
    try:
        from sg_infer.config import detect_hardware

        hw = detect_hardware()
        if hw.device_name:
            return hw.device_name
    except Exception:  # noqa: BLE001
        pass
    return "Apple M5 Pro"


@dataclass
class HUDMetrics:
    """Live hardware and agentic loop metrics shown in the terminal HUD status bar."""

    model: str = "muse-glimmer-1.5-30b"
    effort: str = "low"
    decode_tok_s: float = 0.0
    ttft_ms: float = 0.0
    prefix_hit_rate: float = 0.0
    prefetch_saved_ms: float = 0.0
    prefetch_hits: int = 0
    turns: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    hardware_label: str = ""
    ram_utilization_pct: float | None = None
    rag_lookups: int = 0
    rag_hits: int = 0
    rag_no_match: int = 0
    b8_escalations: int = 0
    b8_revisions: int = 0
    b8_short_circuits: int = 0
    sleep_episodes: int = 0

    def __post_init__(self) -> None:
        if not self.hardware_label:
            self.hardware_label = _detect_chip_label()


def _extract_ram_utilization_pct(payload: Any) -> float | None:
    """Extract MemoryGovernor RAM utilization percentage (0-100) from telemetry payloads."""
    if not isinstance(payload, dict):
        return None

    for key in ("ram_utilization_pct", "ram_pct", "memory_utilization_pct"):
        val = payload.get(key)
        if isinstance(val, (int, float)):
            return round(float(val), 1)

    mg = payload.get("memory_governor")
    if isinstance(mg, dict):
        for key in ("utilization_pct", "ram_utilization_pct", "ram_pct"):
            val = mg.get(key)
            if isinstance(val, (int, float)):
                return round(float(val), 1)
        rec_gib = mg.get("recommended_ws_gib")
        if isinstance(rec_gib, (int, float)) and rec_gib > 0:
            active_gib = float(mg.get("active_metal_gib", 0.0) or 0.0)
            cache_gib = float(mg.get("cache_metal_gib", 0.0) or 0.0)
            return round(100.0 * (active_gib + cache_gib) / float(rec_gib), 1)
        rec_bytes = mg.get("recommended_ws_bytes")
        if isinstance(rec_bytes, (int, float)) and rec_bytes > 0:
            active_b = float(mg.get("active_bytes", 0.0) or 0.0)
            cache_b = float(mg.get("cache_bytes", 0.0) or 0.0)
            return round(100.0 * (active_b + cache_b) / float(rec_bytes), 1)

    for nested_key in ("server_telemetry", "telemetry", "result"):
        nested = payload.get(nested_key)
        if isinstance(nested, dict):
            found = _extract_ram_utilization_pct(nested)
            if found is not None:
                return found

    return None


def render_hud_bar(
    metrics: HUDMetrics | None = None,
    *,
    model: str | None = None,
    effort: str | None = None,
    tok_s: float | None = None,
    ttft_ms: float | None = None,
    prefix_hit_rate: float | None = None,
    prefetch_saved_ms: float | None = None,
    turns: int | None = None,
    hardware_label: str | None = None,
    ram_utilization_pct: float | None = None,
    plain: bool = False,
) -> Panel | str:
    """Render the live Apple M5 Pro HUD status bar.

    Format:
    ``<chip> | <model> | effort:<effort> | <tok/s> tok/s | TTFT <ms>ms | Prefix <pct>% | Prefetch -<ms>ms | Turns <n>[ | RAM <pct>%]``

    Returns a clean ASCII/UTF-8 string when ``plain=True`` and a styled Rich ``Panel`` otherwise.
    """
    m = metrics or HUDMetrics()
    chip = hardware_label if hardware_label is not None else m.hardware_label
    mdl = model if model is not None else m.model
    eff = effort if effort is not None else m.effort
    tps = tok_s if tok_s is not None else m.decode_tok_s
    ttft = ttft_ms if ttft_ms is not None else m.ttft_ms
    hit_pct = (prefix_hit_rate if prefix_hit_rate is not None else m.prefix_hit_rate) * 100.0
    pf_ms = prefetch_saved_ms if prefetch_saved_ms is not None else m.prefetch_saved_ms
    n_turns = turns if turns is not None else m.turns
    ram_pct = ram_utilization_pct if ram_utilization_pct is not None else m.ram_utilization_pct

    if plain:
        ram_segment = f" | RAM {ram_pct:.1f}%" if ram_pct is not None else ""
        return (
            f"[{chip}] {mdl} | effort={eff} | {tps:.1f} tok/s | "
            f"TTFT {ttft:.1f}ms | Prefix Hit {hit_pct:.1f}% | "
            f"Prefetch Saved -{pf_ms:.1f}ms | Turns {n_turns}{ram_segment}"
        )

    bar = Text()
    bar.append(f" {chip} ", style="bold black on bright_cyan")
    bar.append(" │ ", style="dim")
    bar.append(mdl, style="bold white")
    bar.append(" │ ", style="dim")
    bar.append("effort: ", style="dim")
    bar.append(eff, style=_EFFORT_STYLES.get(eff, "bold white"))
    bar.append(" │ ", style="dim")
    bar.append(f"{tps:.1f} tok/s", style="bold green")
    bar.append(" │ ", style="dim")
    bar.append(f"TTFT {ttft:.1f}ms", style="cyan")
    bar.append(" │ ", style="dim")
    hit_style = "bold green" if hit_pct >= 80.0 else ("yellow" if hit_pct >= 40.0 else "dim")
    bar.append(f"Prefix Hit {hit_pct:.1f}%", style=hit_style)
    bar.append(" │ ", style="dim")
    pf_style = "bold bright_green" if pf_ms > 0 else "dim"
    bar.append(f"Prefetch Saved -{pf_ms:.1f}ms", style=pf_style)
    bar.append(" │ ", style="dim")
    bar.append(f"Turns {n_turns}", style="bold white")
    if ram_pct is not None:
        bar.append(" │ ", style="dim")
        ram_style = (
            "bold red"
            if ram_pct >= 90.0
            else ("bold yellow" if ram_pct >= 80.0 else "bold green")
        )
        bar.append(f"RAM {ram_pct:.1f}%", style=ram_style)

    return Panel(
        bar,
        border_style="bright_blue",
        padding=(0, 1),
        title="[bold cyan]sg-harness HUD[/bold cyan]",
        title_align="left",
    )


def _extract_diff_lines(arguments: dict[str, Any], output: str = "") -> list[str]:
    """Build unified diff lines for ``edit_file`` tool calls from arguments or output."""
    if not isinstance(arguments, dict):
        return []

    # Direct unified diff passed in arguments or returned in JSON output
    if isinstance(arguments.get("diff"), str) and arguments["diff"].strip():
        return arguments["diff"].splitlines()

    if output:
        try:
            parsed = json.loads(output)
            if isinstance(parsed, dict) and isinstance(parsed.get("diff"), str) and parsed["diff"].strip():
                return parsed["diff"].splitlines()
        except json.JSONDecodeError:
            pass

    # Pairwise target/replacement conventions used by edit_file tools
    pairs = (
        ("old_text", "new_text"),
        ("old_string", "new_string"),
        ("target", "replacement"),
        ("search", "replace"),
        ("old", "new"),
        ("before", "after"),
    )
    path_label = str(
        arguments.get("path") or arguments.get("file_path") or arguments.get("filepath") or "file"
    )
    for old_k, new_k in pairs:
        if old_k in arguments and new_k in arguments:
            old_val = str(arguments[old_k] or "")
            new_val = str(arguments[new_k] or "")
            diff = list(
                difflib.unified_diff(
                    old_val.splitlines(),
                    new_val.splitlines(),
                    fromfile=f"a/{path_label}",
                    tofile=f"b/{path_label}",
                    lineterm="",
                )
            )
            if diff:
                return diff
            return [f"--- a/{path_label}", f"+++ b/{path_label}", "(no textual changes)"]

    return []


def format_diff_rich(diff_lines: Sequence[str], *, max_lines: int = 40) -> Text:
    """Format unified diff lines with crisp green/red/cyan Rich syntax highlighting."""
    text = Text()
    shown = list(diff_lines[:max_lines])
    for idx, line in enumerate(shown):
        if line.startswith("+++") or line.startswith("---"):
            text.append(line, style="bold cyan")
        elif line.startswith("@@"):
            text.append(line, style="bold magenta")
        elif line.startswith("+"):
            text.append(line, style="bold green")
        elif line.startswith("-"):
            text.append(line, style="bold red")
        else:
            text.append(line, style="dim")
        if idx < len(shown) - 1:
            text.append("\n")
    if len(diff_lines) > max_lines:
        text.append(f"\n... ({len(diff_lines) - max_lines} more diff lines)", style="dim italic")
    return text


class HarnessTUI:
    """Crisp Rich-based streaming terminal UI & non-TTY plain fallback renderer for ``SGAgent``."""

    def __init__(
        self,
        *,
        model: str = "muse-glimmer-1.5-30b",
        plain: bool | None = None,
        console: Console | None = None,
        stream: TextIO | None = None,
        hardware_label: str | None = None,
        show_reasoning: bool = True,
    ) -> None:
        self.stream: TextIO = stream or sys.stdout
        if plain is None:
            if console is not None:
                self.plain = False
            else:
                isatty = getattr(self.stream, "isatty", None)
                self.plain = not (callable(isatty) and bool(isatty()))
        else:
            self.plain = bool(plain)

        if console is not None:
            self.console = console
        else:
            self.console = Console(
                file=self.stream,
                force_terminal=not self.plain,
                no_color=self.plain,
                highlight=not self.plain,
            )

        self.show_reasoning = bool(show_reasoning)
        self.metrics = HUDMetrics(
            model=model,
            hardware_label=hardware_label or _detect_chip_label(),
        )

        # Streaming formatting state
        self._in_reasoning: bool = False
        self._in_content: bool = False
        self._event_count: int = 0

    def _write_plain(self, text: str, *, end: str = "\n") -> None:
        self.stream.write(text + end)
        flush = getattr(self.stream, "flush", None)
        if callable(flush):
            flush()

    def _close_open_streams(self) -> None:
        if self._in_reasoning:
            if self.plain:
                self._write_plain("\n</think>")
            else:
                self.console.print(" </think>", style="dim italic", markup=False)
            self._in_reasoning = False
        if self._in_content:
            if self.plain:
                self._write_plain("")
            else:
                self.console.print()
            self._in_content = False

    def print_banner(self) -> None:
        """Render startup banner with Apple Silicon hardware HUD."""
        if self.plain:
            self._write_plain(
                f"=== sg-harness ({self.metrics.hardware_label}) | model={self.metrics.model} ==="
            )
            self._write_plain(str(render_hud_bar(self.metrics, plain=True)))
            return

        self.console.print(
            Panel(
                Text.assemble(
                    ("sg-harness", "bold bright_cyan"),
                    (" — Apple Silicon Native Autonomous Coding Agent\n", "white"),
                    ("Hardware: ", "dim"),
                    (self.metrics.hardware_label, "bold green"),
                    ("  │  Model: ", "dim"),
                    (self.metrics.model, "bold white"),
                    ("\nCommands: ", "dim"),
                    ("/help  /stats  /effort <level>  /fork <t1> ; <t2>  /clear  /quit", "cyan"),
                ),
                border_style="cyan",
                padding=(0, 1),
            )
        )

    def render_hud(self) -> None:
        """Render the current HUD status bar to the active console or plain stream."""
        bar = render_hud_bar(self.metrics, plain=self.plain)
        if self.plain:
            self._write_plain(str(bar))
        else:
            self.console.print(bar)

    def render_tool_panel(self, payload: dict[str, Any]) -> None:
        """Render a tool call result panel with optional ``edit_file`` diff highlighting & prefetch badge."""
        name = str(payload.get("name", "tool"))
        arguments = payload.get("arguments") or {}
        output = str(payload.get("output", ""))
        is_error = bool(payload.get("is_error", False))
        from_prefetch = bool(payload.get("from_prefetch", False))
        saved_ms = float(payload.get("prefetch_saved_ms", 0.0))
        exec_ms = float(payload.get("exec_ms", 0.0))

        badge = f"[PREFETCH HIT -{saved_ms:.1f}ms]" if from_prefetch else f"[EXEC {exec_ms:.1f}ms]"
        if is_error:
            badge += " [ERROR]"

        diff_lines = _extract_diff_lines(arguments, output) if name in _EDIT_TOOL_NAMES else []
        args_str = json.dumps(arguments, ensure_ascii=False, sort_keys=True, default=str)
        if len(args_str) > 220:
            args_str = args_str[:217] + "..."
        out_preview = output.strip()
        if len(out_preview) > 400:
            out_preview = out_preview[:397] + "..."

        if self.plain:
            self._write_plain(f"[TOOL] {name} {badge}")
            self._write_plain(f"  args: {args_str}")
            if diff_lines:
                self._write_plain("  diff:")
                for ln in diff_lines[:30]:
                    self._write_plain(f"    {ln}")
            if out_preview:
                self._write_plain(f"  out: {out_preview}")
            return

        body = Text()
        body.append("args: ", style="dim")
        body.append(args_str + "\n", style="white")
        if diff_lines:
            body.append("diff:\n", style="bold cyan")
            body.append_text(format_diff_rich(diff_lines))
            body.append("\n")
        if out_preview:
            body.append("output: ", style="dim")
            body.append(out_preview, style="red" if is_error else "dim white")

        title_parts = [f"[bold white]{name}[/bold white] "]
        if from_prefetch:
            title_parts.append(f"[bold black on bright_green] PREFETCH HIT -{saved_ms:.1f}ms [/bold black on bright_green]")
        else:
            title_parts.append(f"[dim]EXEC {exec_ms:.1f}ms[/dim]")
        if is_error:
            title_parts.append(" [bold white on red] ERROR [/bold white on red]")

        border = "red" if is_error else ("bright_green" if from_prefetch else "blue")
        self.console.print(
            Panel(
                body,
                title="".join(title_parts),
                title_align="left",
                border_style=border,
                padding=(0, 1),
            )
        )

    def handle_event(self, event_type: str, payload: dict[str, Any]) -> None:
        """Event callback wired directly into ``SGAgent(on_event=tui.handle_event)``."""
        self._event_count += 1

        if event_type == "session_start":
            if payload.get("model"):
                self.metrics.model = str(payload["model"])
            return

        if event_type == "turn_start":
            self._close_open_streams()
            turn = int(payload.get("turn", 0))
            effort = str(payload.get("effort", "low"))
            reason = str(payload.get("effort_reason", ""))
            self.metrics.effort = effort
            if self.plain:
                self._write_plain(f"\n--- Turn {turn} [effort={effort} ({reason})] ---")
            else:
                eff_style = _EFFORT_STYLES.get(effort, "bold white")
                self.console.print(
                    Text.assemble(
                        (f"\n▸ Turn {turn} ", "bold cyan"),
                        ("[effort=", "dim"),
                        (effort, eff_style),
                        (f" · {reason}]", "dim"),
                    )
                )
            return

        if event_type == "reasoning_delta":
            if not self.show_reasoning:
                return
            delta = str(payload.get("delta", ""))
            if not delta:
                return
            if self._in_content:
                self._close_open_streams()
            if not self._in_reasoning:
                self._in_reasoning = True
                if self.plain:
                    self._write_plain("<think>", end="\n")
                else:
                    self.console.print("💭 <think> ", style="dim italic", end="", markup=False)
            if self.plain:
                self._write_plain(delta, end="")
            else:
                self.console.print(delta, style="dim italic", end="", markup=False)
            return

        if event_type == "content_delta":
            delta = str(payload.get("delta", ""))
            if not delta:
                return
            if self._in_reasoning:
                self._close_open_streams()
            if not self._in_content:
                self._in_content = True
            if self.plain:
                self._write_plain(delta, end="")
            else:
                self.console.print(delta, end="", markup=False)
            return

        if event_type == "tool_result":
            self._close_open_streams()
            self.render_tool_panel(payload)
            return

        if event_type == "rag_lookup":
            self._close_open_streams()
            query = str(payload.get("query", ""))
            matched = bool(payload.get("matched", False))
            top_dense = float(payload.get("top_dense", 0.0))
            top_bm25 = float(payload.get("top_bm25", 0.0))
            latency_ms = float(payload.get("latency_ms", 0.0))
            abstained = bool(payload.get("abstained", not matched))

            self.metrics.rag_lookups += 1
            if matched:
                self.metrics.rag_hits += 1
                badge = f"[RAG HIT {latency_ms:.1f}ms]"
                badge_style = "bold black on bright_green"
            else:
                self.metrics.rag_no_match += 1
                badge = (
                    "[RAG NO_MATCH -> ABSTAIN]"
                    if abstained
                    else f"[RAG NO_MATCH {latency_ms:.1f}ms]"
                )
                badge_style = "bold black on yellow"

            q_preview = query if len(query) <= 80 else query[:77] + "..."
            detail = f"query={q_preview!r} dense={top_dense:.2f} bm25={top_bm25:.1f}"
            if self.plain:
                self._write_plain(f"{badge} {detail}")
            else:
                self.console.print(
                    Text.assemble(
                        (badge, badge_style),
                        (" ", ""),
                        (detail, "dim"),
                    )
                )
            return

        if event_type == "b8_escalation":
            self._close_open_streams()
            escalated = bool(payload.get("escalated", False))
            revised = bool(payload.get("revised", False))
            candidates = int(payload.get("candidates", 1))
            prm_prob = float(payload.get("prm_prob", 0.0))
            short_circuited = bool(payload.get("short_circuited", False))

            if short_circuited:
                self.metrics.b8_short_circuits += 1
                badge = "[B8 SHORT-CIRCUIT ✓]"
                badge_style = "bold black on bright_green"
                suffix = f" N={candidates} · PRM={prm_prob:.2f}"
            elif escalated:
                self.metrics.b8_escalations += 1
                if revised:
                    self.metrics.b8_revisions += 1
                badge = f"[B8 ESCALATED N={candidates} · PRM={prm_prob:.2f}]"
                badge_style = "bold black on bright_magenta" if revised else "bold black on yellow"
                suffix = " [REVISED]" if revised else ""
            else:
                badge = f"[B8 ACCEPT N={candidates} · PRM={prm_prob:.2f}]"
                badge_style = "bold cyan"
                suffix = ""

            if self.plain:
                self._write_plain(f"{badge}{suffix}")
            else:
                self.console.print(
                    Text.assemble(
                        (badge, badge_style),
                        (suffix, "bold cyan" if revised else "dim"),
                    )
                )
            return

        if event_type == "sleep_episode_recorded":
            self._close_open_streams()
            self.metrics.sleep_episodes += 1
            verifier_kind = str(payload.get("verifier_kind", "verified"))
            surprise_nll = float(payload.get("surprise_nll", 0.0))
            redactions = payload.get("redactions_applied") or []
            badge = "[SLEEP BUFFER +1 (scrubbed)]"
            red_str = (
                f" · redacted={','.join(str(r) for r in redactions)}"
                if redactions
                else ""
            )
            detail = f"verifier={verifier_kind} · surprise_nll={surprise_nll:.2f}{red_str}"
            if self.plain:
                self._write_plain(f"{badge} {detail}")
            else:
                self.console.print(
                    Text.assemble(
                        (badge, "bold black on bright_cyan"),
                        (" ", ""),
                        (detail, "dim"),
                    )
                )
            return

        if event_type == "turn_end":
            self._close_open_streams()
            self.metrics.turns += 1
            self.metrics.effort = str(payload.get("effort", self.metrics.effort))
            self.metrics.decode_tok_s = float(payload.get("decode_tok_s", 0.0))
            self.metrics.ttft_ms = float(payload.get("ttft_ms", 0.0))
            self.metrics.prefix_hit_rate = float(payload.get("prefix_hit_rate", 0.0))
            self.metrics.prefetch_hits += int(payload.get("prefetch_hits", 0))
            self.metrics.prefetch_saved_ms += float(payload.get("prefetch_saved_ms", 0.0))
            self.metrics.tool_calls += int(payload.get("tool_calls_executed", 0))
            self.metrics.tool_errors += int(payload.get("tool_errors", 0))
            ram_pct = _extract_ram_utilization_pct(payload)
            if ram_pct is not None:
                self.metrics.ram_utilization_pct = ram_pct
            self.render_hud()
            return

        if event_type == "session_end":
            ram_pct = _extract_ram_utilization_pct(payload)
            if ram_pct is not None:
                self.metrics.ram_utilization_pct = ram_pct
            return

        if event_type == "subagents_started":
            self._close_open_streams()
            count = int(payload.get("count", 0))
            max_c = int(payload.get("max_concurrency", 4))
            if self.plain:
                self._write_plain(f"[SUBAGENTS] Forking {count} read-only children (max_concurrency={max_c})")
            else:
                self.console.print(
                    f"[bold cyan]⑂ Forking {count} read-only subagents[/bold cyan] "
                    f"[dim](shared RadixPrefixCache, max_concurrency={max_c})[/dim]"
                )
            return

        if event_type == "subagent_completed":
            aid = str(payload.get("agent_id", "sub"))
            ok = bool(payload.get("success", False))
            hit = float(payload.get("prefix_hit_rate", 0.0)) * 100.0
            ms = float(payload.get("wall_clock_ms", 0.0))
            if self.plain:
                self._write_plain(
                    f"  [SUBAGENT DONE] {aid} ok={ok} prefix_hit={hit:.1f}% wall={ms:.1f}ms"
                )
            else:
                status = "[bold green]OK[/bold green]" if ok else "[bold red]FAIL[/bold red]"
                self.console.print(
                    f"  • [bold]{aid}[/bold] {status}  "
                    f"[dim]prefix_hit={hit:.1f}%  wall={ms:.1f}ms[/dim]"
                )
            return

        if event_type == "subagents_finished":
            count = int(payload.get("count", 0))
            succ = int(payload.get("succeeded", 0))
            ms = float(payload.get("wall_clock_ms", 0.0))
            if self.plain:
                self._write_plain(f"[SUBAGENTS FINISHED] {succ}/{count} succeeded in {ms:.1f}ms")
            else:
                self.console.print(
                    f"[bold green]✓ Subagents complete:[/bold green] {succ}/{count} succeeded in {ms:.1f}ms"
                )
            return

    def render_session_summary(self, result: AgentRunResult) -> None:
        """Render a concise summary table for a completed ``AgentRunResult``."""
        ram_pct = _extract_ram_utilization_pct(result.server_telemetry)
        if ram_pct is not None:
            self.metrics.ram_utilization_pct = ram_pct

        if self.plain:
            extras: list[str] = []
            if result.rag_lookups > 0:
                extras.append(
                    f"rag={result.rag_hits}/{result.rag_lookups} ({result.rag_latency_ms:.1f}ms)"
                )
            if result.b8_escalations > 0 or result.b8_short_circuits > 0:
                extras.append(
                    f"b8_esc={result.b8_escalations} b8_rev={result.b8_revisions} "
                    f"b8_sc={result.b8_short_circuits}"
                )
            if result.sleep_episodes_recorded > 0:
                extras.append(f"sleep_buf=+{result.sleep_episodes_recorded}")
            if self.metrics.ram_utilization_pct is not None:
                extras.append(f"RAM={self.metrics.ram_utilization_pct:.1f}%")
            extra_str = (" " + " ".join(extras)) if extras else ""
            self._write_plain(
                f"[SUMMARY] success={result.success} stop={result.stop_reason} "
                f"turns={len(result.turns)} tools={result.total_tool_calls_executed} "
                f"prefetch_hits={result.total_prefetch_hits} (-{result.total_prefetch_saved_ms:.1f}ms) "
                f"prefix_hit={result.warm_prefix_hit_rate * 100:.1f}% "
                f"wall={result.total_wall_clock_ms:.1f}ms{extra_str}"
            )
            return

        tbl = Table(title="Session Telemetry", show_header=False, box=None, padding=(0, 2))
        tbl.add_column("Metric", style="dim")
        tbl.add_column("Value", style="bold white")
        tbl.add_row("Status", "[green]completed[/green]" if result.success else f"[red]{result.stop_reason}[/red]")
        tbl.add_row("Turns", str(len(result.turns)))
        tbl.add_row("Mean TTFT", f"{result.mean_ttft_ms:.1f} ms")
        tbl.add_row("Mean Decode", f"{result.mean_decode_tok_s:.1f} tok/s")
        tbl.add_row("Warm Prefix Hit", f"{result.warm_prefix_hit_rate * 100:.1f}%")
        tbl.add_row(
            "Tools / Prefetch",
            f"{result.total_tool_calls_executed} calls ({result.total_prefetch_hits} prefetch hits, "
            f"-{result.total_prefetch_saved_ms:.1f} ms)",
        )
        if result.rag_lookups > 0:
            tbl.add_row(
                "SSD RAG (B10)",
                f"{result.rag_hits} hits / {result.rag_no_match} no_match ({result.rag_latency_ms:.1f} ms)",
            )
        if result.b8_escalations > 0 or result.b8_short_circuits > 0:
            tbl.add_row(
                "ThinkPRM (B8)",
                f"escalated={result.b8_escalations}, revised={result.b8_revisions}, "
                f"short_circuit={result.b8_short_circuits}",
            )
        if result.sleep_episodes_recorded > 0:
            tbl.add_row("Sleep Buffer (B11)", f"+{result.sleep_episodes_recorded} scrubbed episode(s)")
        if self.metrics.ram_utilization_pct is not None:
            tbl.add_row("RAM Utilization", f"{self.metrics.ram_utilization_pct:.1f}%")
        tbl.add_row("Wall Clock", f"{result.total_wall_clock_ms:.1f} ms")
        self.console.print(Panel(tbl, border_style="cyan", padding=(0, 1)))


async def run_interactive_session_async(
    *,
    agent: SGAgent | None = None,
    tui: HarnessTUI | None = None,
    base_url: str = "http://127.0.0.1:8080/v1",
    app: Any | None = None,
    model: str = "muse-glimmer-1.5-30b",
    workspace_root: str | Path | None = None,
    plain: bool | None = None,
    prompts: Sequence[str] | None = None,
    input_fn: Callable[[str], str] | None = None,
    show_banner: bool = True,
) -> list[AgentRunResult]:
    """Run an interactive or scripted ``sg-harness`` terminal session asynchronously."""
    owns_agent = agent is None
    active_tui = tui or HarnessTUI(model=agent.model if agent is not None else model, plain=plain)

    if agent is None:
        active_agent = SGAgent(
            base_url=base_url,
            app=app,
            model=model,
            workspace_root=workspace_root,
            on_event=active_tui.handle_event,
        )
    else:
        active_agent = agent
        if active_agent.on_event is None:
            active_agent.on_event = active_tui.handle_event

    if show_banner:
        active_tui.print_banner()

    results: list[AgentRunResult] = []
    scripted_iter = iter(prompts) if prompts is not None else None

    def _next_user_input() -> str | None:
        if scripted_iter is not None:
            return next(scripted_iter, None)
        reader = input_fn or input
        try:
            return reader("sg> ")
        except (EOFError, KeyboardInterrupt):
            return None

    try:
        while True:
            raw = _next_user_input()
            if raw is None:
                break
            line = raw.strip()
            if not line:
                continue

            if line in ("/quit", "/exit", "quit", "exit"):
                break
            if line == "/help":
                msg = (
                    "Commands: /help | /stats | /effort <auto|low|medium|high|xhigh> | "
                    "/fork <task1> ; <task2> | /clear | /quit"
                )
                if active_tui.plain:
                    active_tui._write_plain(msg)
                else:
                    active_tui.console.print(f"[cyan]{msg}[/cyan]")
                continue
            if line == "/stats":
                active_tui.render_hud()
                continue
            if line == "/clear":
                active_agent.reset()
                if active_tui.plain:
                    active_tui._write_plain("[CLEARED] Conversation reset to system prefix.")
                else:
                    active_tui.console.print("[yellow]Conversation reset to static system prefix.[/yellow]")
                continue
            if line.startswith("/effort"):
                parts = line.split(maxsplit=1)
                arg = parts[1].strip().lower() if len(parts) > 1 else "auto"
                if arg == "auto":
                    active_agent.effort_router.fixed_effort = None
                    active_tui.metrics.effort = active_agent.effort_router.current_effort
                elif arg in EFFORT_LEVELS:
                    active_agent.effort_router.fixed_effort = arg  # type: ignore[assignment]
                    active_tui.metrics.effort = arg
                if active_tui.plain:
                    active_tui._write_plain(f"[EFFORT] mode={arg}")
                else:
                    active_tui.console.print(f"[cyan]Effort mode set to:[/cyan] [bold]{arg}[/bold]")
                continue
            if line.startswith("/fork"):
                payload = line[len("/fork") :].strip()
                subtasks = [t.strip() for t in payload.split(";") if t.strip()]
                if subtasks:
                    sub_results = await active_agent.spawn_read_only_subagents(subtasks)
                    results.extend(sub_results)
                continue

            res = await active_agent.run(line)
            results.append(res)
            active_tui.render_session_summary(res)
    finally:
        if owns_agent:
            await active_agent.aclose()

    return results


def run_interactive_session(**kwargs: Any) -> list[AgentRunResult]:
    """Synchronous entry point for ``sg-harness`` interactive / scripted terminal sessions."""
    return asyncio.run(run_interactive_session_async(**kwargs))


__all__ = [
    "HUDMetrics",
    "HarnessTUI",
    "format_diff_rich",
    "render_hud_bar",
    "run_interactive_session",
    "run_interactive_session_async",
]
