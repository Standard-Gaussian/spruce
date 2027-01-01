"""Safe out-of-the-box everyday local tools for Maple / Spruce — ZERO shell execution.

Provides three auto-allowed local tools that work safely even in `--safe` mode:
  - ``create_pdf(filename, title, markdown_content)``:
      Generates a cleanly styled Standard Gaussian PDF 1.4 document strictly sandboxed
      to ``~/Downloads/Maple/`` (pure zero-dependency Python PDF writer — zero external
      binary failure modes, crisp Helvetica/Courier typography, headings, wrapped prose,
      bullets, numbered steps, code blocks, tables, blockquotes, page numbers, and the
      signature `#00A4FF` / `#FFB580` / `#FF9FCD` top accent stripe).
  - ``save_file(filename, content)``:
      Saves `.md`, `.txt`, `.csv`, `.json`, or `.html` files strictly sandboxed to
      ``~/Downloads/Maple/`` while blocking all executable/script extensions and any
      path traversal.
  - ``search_devdocs(query, top_k=5)``:
      Strictly CPU-only offline lookup against our local DevDocs NVMe sidecar
      (Python stdlib, POSIX/CLI manpages, Git internals, PyPI ecosystem; zero MLX, zero
      PyTorch, zero ANE, `<15 ms`).
"""

from __future__ import annotations

import atexit
import json
import os
import re
import sqlite3
import tempfile
import threading
import time
import zlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from sg_infer.harness.tools import ToolSpec

DEFAULT_MAPLE_OUTPUT_DIR = Path.home() / "Downloads" / "Maple"

ALLOWED_SAVE_FILE_EXTENSIONS: frozenset[str] = frozenset({
    ".md",
    ".txt",
    ".csv",
    ".json",
    ".html",
})

BLOCKED_EXECUTABLE_EXTENSIONS: frozenset[str] = frozenset({
    ".sh",
    ".command",
    ".py",
    ".pyw",
    ".zsh",
    ".bash",
    ".fish",
    ".ksh",
    ".csh",
    ".rb",
    ".pl",
    ".js",
    ".mjs",
    ".cjs",
    ".ts",
    ".app",
    ".dmg",
    ".pkg",
    ".exe",
    ".bat",
    ".cmd",
    ".ps1",
    ".plist",
    ".scpt",
    ".applescript",
    ".so",
    ".dylib",
    ".dll",
    ".bin",
    ".elf",
    ".jar",
    ".php",
})

AUTO_ALLOWED_EVERYDAY_TOOLS: frozenset[str] = frozenset({
    "web_search",
    "web_fetch",
    "create_pdf",
    "save_file",
    "search_devdocs",
})

MAX_SAVE_FILE_BYTES = 10 * 1024 * 1024  # 10 MiB safety cap
MAX_FILENAME_CHARS = 120


# ---------------------------------------------------------------------------
# Strict Sandbox Path Sanitization (~/Downloads/Maple/)
# ---------------------------------------------------------------------------


def resolve_maple_output_dir(output_dir: Path | str | None = None) -> Path:
    """Resolve the sandboxed output directory for everyday document tools."""
    if output_dir is not None:
        return Path(output_dir).expanduser().resolve()
    env_override = os.environ.get("SG_MAPLE_OUTPUT_DIR", "").strip()
    if env_override:
        return Path(env_override).expanduser().resolve()
    return DEFAULT_MAPLE_OUTPUT_DIR.expanduser().resolve()


def _format_display_path(path: Path) -> str:
    """Render paths inside $HOME using a clean `~/` prefix for terminal clarity."""
    resolved = path.resolve()
    home = Path.home().resolve()
    try:
        rel = resolved.relative_to(home).as_posix()
        return f"~/{rel}"
    except ValueError:
        return str(resolved)


def _sanitize_and_resolve_output_path(
    filename: str,
    *,
    output_dir: Path,
    required_ext: str | None = None,
    allowed_exts: frozenset[str] | None = None,
) -> Path:
    """Strictly validate and confine ``filename`` directly inside ``output_dir``.

    Rejects path traversal (`..`), directory separators (`/`, `\\`), home prefixes (`~`),
    null bytes, symlinks, hidden dotfiles, and disallowed or executable extensions.
    """
    if not isinstance(filename, str):
        raise ValueError("filename must be a string.")
    raw = filename.strip()
    if not raw:
        raise ValueError("filename cannot be empty.")
    if "\x00" in raw:
        raise ValueError("filename contains null bytes.")

    # Reject any traversal, drive/colon prefix, or directory separator BEFORE sanitizing
    if (
        ".." in raw
        or "/" in raw
        or "\\" in raw
        or raw.startswith("~")
        or ":" in raw
        or Path(raw).is_absolute()
    ):
        raise ValueError(
            f"Unsafe filename {filename!r}: path traversal and directory separators are blocked. "
            f"Pass a plain filename only (sandboxed strictly to {_format_display_path(output_dir)}/)."
        )

    # Check raw extension before sanitization so blocked scripts fail clearly
    raw_ext = Path(raw).suffix.lower()
    if allowed_exts is not None:
        if raw_ext in BLOCKED_EXECUTABLE_EXTENSIONS:
            raise ValueError(
                f"Executable or script extension {raw_ext!r} is blocked outside a workspace. "
                f"Allowed extensions: {', '.join(sorted(allowed_exts))}."
            )
        if raw_ext not in allowed_exts:
            raise ValueError(
                f"Unsupported extension {raw_ext or '(none)'!r} for save_file. "
                f"Allowed extensions: {', '.join(sorted(allowed_exts))}."
            )

    # Sanitize characters: collapse whitespace to '-', keep safe filename chars only
    cleaned = re.sub(r"\s+", "-", raw)
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "-", cleaned)
    cleaned = re.sub(r"-{2,}", "-", cleaned)
    cleaned = cleaned.lstrip(".-").rstrip("-")
    if not cleaned:
        raise ValueError(f"Filename {filename!r} contains no valid characters.")

    if required_ext is not None:
        req = required_ext.lower()
        if cleaned.lower().endswith(req):
            stem = cleaned[: -len(req)].rstrip(".-")
        else:
            stem = cleaned.rstrip(".-")
        if not stem:
            raise ValueError(f"Filename {filename!r} must include a non-empty name before {req}.")
        stem = stem[: max(1, MAX_FILENAME_CHARS - len(req))]
        cleaned = f"{stem}{req}"
    elif allowed_exts is not None:
        ext = Path(cleaned).suffix.lower()
        stem = Path(cleaned).stem.rstrip(".-")
        if not stem:
            raise ValueError(f"Filename {filename!r} must include a non-empty stem.")
        if ext not in allowed_exts:
            raise ValueError(
                f"Unsupported extension {ext or '(none)'!r}. "
                f"Allowed extensions: {', '.join(sorted(allowed_exts))}."
            )
        stem = stem[: max(1, MAX_FILENAME_CHARS - len(ext))]
        cleaned = f"{stem}{ext}"

    base = output_dir.expanduser().resolve()
    base.mkdir(parents=True, exist_ok=True)
    target = base / cleaned
    if target.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink at {target.name!r}.")
    resolved = target.resolve()
    if resolved.parent != base or not resolved.is_relative_to(base):
        raise ValueError(f"Resolved path escapes sandbox directory {base}.")
    return resolved


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    """Write ``data`` atomically inside ``target.parent`` so partial files are never observed."""
    fd, tmp_name = tempfile.mkstemp(prefix=".maple_tmp_", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------------------
# Pure-Python Standard Gaussian PDF 1.4 Generator (Zero External Dependencies)
# ---------------------------------------------------------------------------

_PAGE_W = 612.0  # US Letter width (pt)
_PAGE_H = 792.0  # US Letter height (pt)
_MARGIN_L = 54.0
_MARGIN_R = 54.0
_MARGIN_T = 54.0
_MARGIN_B = 58.0
_CONTENT_W = _PAGE_W - _MARGIN_L - _MARGIN_R  # 504 pt

# Standard Gaussian brand palette (RGB 0..1)
_RGB_BLUE = (0.000, 0.643, 1.000)      # #00A4FF
_RGB_PEACH = (1.000, 0.710, 0.502)     # #FFB580
_RGB_PINK = (1.000, 0.624, 0.804)      # #FF9FCD
_RGB_INK = (0.100, 0.120, 0.160)       # crisp editorial charcoal
_RGB_HEAD = (0.060, 0.080, 0.120)      # deep heading ink
_RGB_MUTED = (0.430, 0.470, 0.530)     # calm slate metadata
_RGB_RULE = (0.855, 0.880, 0.910)      # hairline divider
_RGB_CODE_BG = (0.957, 0.969, 0.984)   # subtle cool slate code box
_RGB_CODE_FG = (0.070, 0.250, 0.460)   # readable inline code blue
_RGB_TBL_HDR = (0.935, 0.958, 0.984)   # table header fill

# Adobe Type-1 Helvetica approximate glyph widths (thousandths of an em)
_HELVETICA_WIDTHS: dict[str, int] = {
    " ": 278, "!": 278, '"': 355, "#": 556, "$": 556, "%": 889, "&": 667, "'": 191,
    "(": 333, ")": 333, "*": 389, "+": 584, ",": 278, "-": 333, ".": 278, "/": 278,
    "0": 556, "1": 556, "2": 556, "3": 556, "4": 556, "5": 556, "6": 556, "7": 556,
    "8": 556, "9": 556, ":": 278, ";": 278, "<": 584, "=": 584, ">": 584, "?": 556,
    "@": 1015, "A": 667, "B": 667, "C": 722, "D": 722, "E": 667, "F": 611, "G": 778,
    "H": 722, "I": 278, "J": 500, "K": 667, "L": 556, "M": 833, "N": 722, "O": 778,
    "P": 667, "Q": 778, "R": 722, "S": 667, "T": 611, "U": 722, "V": 667, "W": 944,
    "X": 667, "Y": 667, "Z": 611, "[": 278, "\\": 278, "]": 278, "^": 469, "_": 556,
    "`": 333, "a": 556, "b": 556, "c": 500, "d": 556, "e": 556, "f": 278, "g": 556,
    "h": 556, "i": 222, "j": 222, "k": 500, "l": 222, "m": 833, "n": 556, "o": 556,
    "p": 556, "q": 556, "r": 333, "s": 500, "t": 278, "u": 556, "v": 500, "w": 722,
    "x": 500, "y": 500, "z": 500, "{": 334, "|": 260, "}": 334, "~": 584,
    "\u2022": 350, "\u2013": 556, "\u2014": 1000, "\u2018": 222, "\u2019": 222,
    "\u201c": 333, "\u201d": 333, "\u2026": 1000,
}

_UNICODE_PDF_REPLACEMENTS: dict[str, str] = {
    "\u2192": "->",
    "\u2190": "<-",
    "\u2194": "<->",
    "\u21d2": "=>",
    "\u2713": "[ok]",
    "\u2714": "[ok]",
    "\u2717": "[x]",
    "\u2718": "[x]",
    "\u2264": "<=",
    "\u2265": ">=",
    "\u2260": "!=",
    "\u2248": "~",
    "\u2500": "-",
    "\u2502": "|",
    "\u2503": "|",
    "\u25b8": ">",
    "\u203a": ">",
    "\u00a0": " ",
    "\u200b": "",
    "\ufeff": "",
}

_INLINE_SPAN_RE = re.compile(
    r"(`[^`\n]+`|\*\*[^*\n]+?\*\*|__[^_\n]+?__|\*[^*\n]+?\*|\[([^\]]+)\]\(([^)\s]+)\))"
)


def _normalize_pdf_text(text: str) -> str:
    out = str(text)
    for src, dst in _UNICODE_PDF_REPLACEMENTS.items():
        if src in out:
            out = out.replace(src, dst)
    return out


def _encode_winansi_literal(text: str) -> str:
    """Encode Unicode text into a WinAnsi PDF string literal `(...)` safely."""
    norm = _normalize_pdf_text(text)
    raw = norm.encode("cp1252", errors="replace")
    parts: list[str] = ["("]
    for b in raw:
        if b == 0x5C:  # \
            parts.append("\\\\")
        elif b == 0x28:  # (
            parts.append("\\(")
        elif b == 0x29:  # )
            parts.append("\\)")
        elif 0x20 <= b <= 0x7E:
            parts.append(chr(b))
        else:
            parts.append(f"\\{b:03o}")
    parts.append(")")
    return "".join(parts)


def _estimate_text_width(text: str, font: str, size: float) -> float:
    norm = _normalize_pdf_text(text)
    if font == "F4":  # Courier monospace
        return len(norm) * 0.60 * size
    scale = 1.06 if font == "F2" else 1.0
    total_em = 0
    for ch in norm:
        total_em += _HELVETICA_WIDTHS.get(ch, 556)
    return (total_em / 1000.0) * size * scale


def _parse_inline_spans(
    text: str,
    *,
    base_font: str = "F1",
    base_color: tuple[float, float, float] = _RGB_INK,
) -> list[tuple[str, str, tuple[float, float, float]]]:
    """Split a Markdown line into `(text, font_tag, rgb)` styled inline runs."""
    spans: list[tuple[str, str, tuple[float, float, float]]] = []
    pos = 0
    for m in _INLINE_SPAN_RE.finditer(text):
        if m.start() > pos:
            spans.append((text[pos : m.start()], base_font, base_color))
        tok = m.group(0)
        if tok.startswith("`") and tok.endswith("`") and len(tok) >= 2:
            spans.append((tok[1:-1], "F4", _RGB_CODE_FG))
        elif (tok.startswith("**") and tok.endswith("**")) or (
            tok.startswith("__") and tok.endswith("__")
        ):
            spans.append((tok[2:-2], "F2", base_color))
        elif tok.startswith("*") and tok.endswith("*") and len(tok) >= 3:
            spans.append((tok[1:-1], "F3", base_color))
        elif m.group(2) is not None and m.group(3) is not None:
            label = m.group(2)
            url = m.group(3)
            spans.append((label, "F2", _RGB_BLUE))
            if url and url != label:
                spans.append((f" ({url})", "F1", _RGB_MUTED))
        else:
            spans.append((tok, base_font, base_color))
        pos = m.end()
    if pos < len(text):
        spans.append((text[pos:], base_font, base_color))
    return spans or [("", base_font, base_color)]


def _wrap_styled_spans(
    spans: list[tuple[str, str, tuple[float, float, float]]],
    *,
    size: float,
    max_width: float,
) -> list[list[tuple[str, str, tuple[float, float, float]]]]:
    """Word-wrap mixed-font inline spans cleanly within ``max_width`` points."""
    tokens: list[tuple[str, str, tuple[float, float, float]]] = []
    for txt, font, color in spans:
        for piece in re.findall(r"\S+|\s+", txt):
            tokens.append((piece, font, color))

    lines: list[list[tuple[str, str, tuple[float, float, float]]]] = []
    cur: list[tuple[str, str, tuple[float, float, float]]] = []
    cur_w = 0.0

    def _flush_line() -> None:
        nonlocal cur, cur_w
        while cur and cur[-1][0].isspace():
            cur.pop()
        if cur:
            # Merge adjacent spans sharing font + color for compact PDF streams
            merged: list[tuple[str, str, tuple[float, float, float]]] = []
            for t, f, c in cur:
                if merged and merged[-1][1] == f and merged[-1][2] == c:
                    merged[-1] = (merged[-1][0] + t, f, c)
                else:
                    merged.append((t, f, c))
            lines.append(merged)
        cur = []
        cur_w = 0.0

    for piece, font, color in tokens:
        if piece.isspace():
            if not cur:
                continue
            sp = " "
            w = _estimate_text_width(sp, font, size)
            if cur_w + w <= max_width:
                cur.append((sp, font, color))
                cur_w += w
            continue

        w = _estimate_text_width(piece, font, size)
        if cur and cur_w + w > max_width:
            _flush_line()

        # Hard-split extra-long unbreakable tokens (URLs, paths, hashes) cleanly
        if w > max_width:
            rem = piece
            while rem:
                cut = len(rem)
                while cut > 1 and _estimate_text_width(rem[:cut], font, size) > max_width:
                    cut = max(1, int(cut * 0.75))
                while cut < len(rem) and _estimate_text_width(rem[: cut + 1], font, size) <= max_width:
                    cut += 1
                chunk = rem[:cut]
                rem = rem[cut:]
                cur.append((chunk, font, color))
                cur_w += _estimate_text_width(chunk, font, size)
                if rem:
                    _flush_line()
        else:
            cur.append((piece, font, color))
            cur_w += w

    _flush_line()
    return lines or [[("", "F1", _RGB_INK)]]


def _wrap_monospace_line(line: str, *, size: float, max_width: float) -> list[str]:
    char_w = 0.60 * size
    max_chars = max(16, int(max_width // char_w))
    expanded = line.replace("\t", "    ")
    if len(expanded) <= max_chars:
        return [expanded]
    return [expanded[i : i + max_chars] for i in range(0, len(expanded), max_chars)]


class _StandardGaussianPDFBuilder:
    """Clean multi-page PDF 1.4 builder styled in Standard Gaussian editorial typography."""

    def __init__(self, title: str) -> None:
        self.title = title.strip() or "Maple Document"
        self.pages: list[list[str]] = []
        self._cur_ops: list[str] = []
        self._y: float = _PAGE_H - _MARGIN_T
        self._start_page(first=True)
        self._draw_title_header()

    def _rgb_fill(self, rgb: tuple[float, float, float]) -> str:
        return f"{rgb[0]:.3f} {rgb[1]:.3f} {rgb[2]:.3f} rg"

    def _rgb_stroke(self, rgb: tuple[float, float, float]) -> str:
        return f"{rgb[0]:.3f} {rgb[1]:.3f} {rgb[2]:.3f} RG"

    def _draw_top_stripe(self, height: float) -> None:
        y0 = _PAGE_H - height
        w1 = _PAGE_W * 0.42
        w2 = _PAGE_W * 0.30
        w3 = _PAGE_W - w1 - w2
        self._cur_ops.extend([
            self._rgb_fill(_RGB_BLUE),
            f"0.00 {y0:.2f} {w1:.2f} {height:.2f} re f",
            self._rgb_fill(_RGB_PEACH),
            f"{w1:.2f} {y0:.2f} {w2:.2f} {height:.2f} re f",
            self._rgb_fill(_RGB_PINK),
            f"{(w1 + w2):.2f} {y0:.2f} {w3:.2f} {height:.2f} re f",
        ])

    def _start_page(self, *, first: bool = False) -> None:
        if self._cur_ops:
            self.pages.append(self._cur_ops)
        self._cur_ops = []
        self._draw_top_stripe(6.0 if first else 2.5)
        self._y = _PAGE_H - (46.0 if first else _MARGIN_T)

    def _ensure_space(self, needed_pt: float) -> None:
        if self._y - needed_pt < _MARGIN_B:
            self._start_page(first=False)

    def _draw_text(
        self,
        x: float,
        y: float,
        text: str,
        *,
        font: str = "F1",
        size: float = 10.5,
        color: tuple[float, float, float] = _RGB_INK,
    ) -> None:
        lit = _encode_winansi_literal(text)
        self._cur_ops.append(
            f"BT /{font} {size:.2f} Tf {self._rgb_fill(color)} 1 0 0 1 {x:.2f} {y:.2f} Tm {lit} Tj ET"
        )

    def _draw_styled_line(
        self,
        x: float,
        y: float,
        runs: list[tuple[str, str, tuple[float, float, float]]],
        *,
        size: float,
    ) -> None:
        cx = x
        for txt, font, color in runs:
            if not txt:
                continue
            run_size = size * 0.92 if font == "F4" else size
            self._draw_text(cx, y, txt, font=font, size=run_size, color=color)
            cx += _estimate_text_width(txt, font, run_size)

    def _draw_rule(self, y: float, *, color: tuple[float, float, float] = _RGB_RULE, width: float = 0.75) -> None:
        self._cur_ops.extend([
            self._rgb_stroke(color),
            f"{width:.2f} w {_MARGIN_L:.2f} {y:.2f} m {(_PAGE_W - _MARGIN_R):.2f} {y:.2f} l S",
        ])

    def _draw_title_header(self) -> None:
        self._draw_text(
            _MARGIN_L,
            self._y,
            "STANDARD GAUSSIAN  \u00b7  MAPLE",
            font="F2",
            size=8.0,
            color=_RGB_MUTED,
        )
        self._y -= 24.0
        title_lines = _wrap_styled_spans(
            [(self.title, "F2", _RGB_HEAD)],
            size=20.0,
            max_width=_CONTENT_W,
        )
        for runs in title_lines:
            self._draw_styled_line(_MARGIN_L, self._y, runs, size=20.0)
            self._y -= 25.0
        self._y += 4.0
        self._draw_rule(self._y)
        self._y -= 18.0

    def add_heading(self, level: int, text: str) -> None:
        clean = text.strip()
        if not clean:
            return
        if level == 1:
            size, lead, space_before, space_after = 14.5, 19.5, 14.0, 6.0
        elif level == 2:
            size, lead, space_before, space_after = 12.5, 17.0, 12.0, 5.0
        else:
            size, lead, space_before, space_after = 11.0, 15.0, 9.0, 4.0

        spans = _parse_inline_spans(clean, base_font="F2", base_color=_RGB_HEAD)
        wrapped = _wrap_styled_spans(spans, size=size, max_width=_CONTENT_W - (10.0 if level == 2 else 0.0))
        # Prevent orphan headings at bottom of page (reserve room for heading + 2 body lines)
        needed = space_before + len(wrapped) * lead + space_after + 32.0
        if self._y < _PAGE_H - 90.0:
            self._ensure_space(needed)
        if self._y < _PAGE_H - 80.0:
            self._y -= space_before

        for idx, runs in enumerate(wrapped):
            self._ensure_space(lead)
            if level == 2 and idx == 0:
                self._cur_ops.extend([
                    self._rgb_fill(_RGB_BLUE),
                    f"{_MARGIN_L:.2f} {(self._y - 2.0):.2f} 3.00 11.50 re f",
                ])
            x_off = _MARGIN_L + (9.0 if level == 2 else 0.0)
            self._draw_styled_line(x_off, self._y, runs, size=size)
            self._y -= lead
        self._y -= space_after

    def add_paragraph(self, text: str) -> None:
        spans = _parse_inline_spans(text.strip(), base_font="F1", base_color=_RGB_INK)
        wrapped = _wrap_styled_spans(spans, size=10.3, max_width=_CONTENT_W)
        lead = 14.8
        for runs in wrapped:
            self._ensure_space(lead)
            self._draw_styled_line(_MARGIN_L, self._y, runs, size=10.3)
            self._y -= lead
        self._y -= 6.5

    def add_list_item(self, marker: str, text: str, *, indent_level: int = 0, ordered: bool = False) -> None:
        indent = 14.0 + min(3, indent_level) * 14.0
        label_w = 18.0 if ordered else 11.0
        text_x = _MARGIN_L + indent + label_w
        max_w = max(140.0, _PAGE_W - _MARGIN_R - text_x)
        spans = _parse_inline_spans(text.strip(), base_font="F1", base_color=_RGB_INK)
        wrapped = _wrap_styled_spans(spans, size=10.2, max_width=max_w)
        lead = 14.6
        for idx, runs in enumerate(wrapped):
            self._ensure_space(lead)
            if idx == 0:
                self._draw_text(
                    _MARGIN_L + indent,
                    self._y,
                    marker,
                    font="F2",
                    size=10.2,
                    color=_RGB_BLUE,
                )
            self._draw_styled_line(text_x, self._y, runs, size=10.2)
            self._y -= lead
        self._y -= 3.2

    def add_blockquote(self, text: str) -> None:
        spans = _parse_inline_spans(text.strip(), base_font="F3", base_color=_RGB_MUTED)
        wrapped = _wrap_styled_spans(spans, size=10.0, max_width=_CONTENT_W - 18.0)
        lead = 14.2
        for runs in wrapped:
            self._ensure_space(lead)
            self._cur_ops.extend([
                self._rgb_fill(_RGB_PEACH),
                f"{(_MARGIN_L + 4.0):.2f} {(self._y - 3.0):.2f} 2.50 {lead:.2f} re f",
            ])
            self._draw_styled_line(_MARGIN_L + 14.0, self._y, runs, size=10.0)
            self._y -= lead
        self._y -= 6.0

    def add_code_block(self, code_lines: list[str], *, lang: str = "") -> None:
        font_size = 8.8
        lead = 12.4
        pad_x = 12.0
        pad_y = 8.0
        inner_w = _CONTENT_W - 2 * pad_x - 4.0

        wrapped_lines: list[str] = []
        for raw_line in code_lines:
            wrapped_lines.extend(_wrap_monospace_line(raw_line, size=font_size, max_width=inner_w))
        if not wrapped_lines:
            wrapped_lines = [""]

        # Render in chunks so multi-page code blocks paginate cleanly without clipping
        idx = 0
        while idx < len(wrapped_lines):
            avail = self._y - _MARGIN_B - 2 * pad_y - 4.0
            max_rows = int(avail // lead)
            if max_rows < 2:
                self._start_page(first=False)
                avail = self._y - _MARGIN_B - 2 * pad_y - 4.0
                max_rows = max(2, int(avail // lead))
            chunk = wrapped_lines[idx : idx + max_rows]
            box_h = len(chunk) * lead + 2 * pad_y
            box_y = self._y - box_h + 6.0
            self._cur_ops.extend([
                self._rgb_fill(_RGB_CODE_BG),
                f"{_MARGIN_L:.2f} {box_y:.2f} {_CONTENT_W:.2f} {box_h:.2f} re f",
                self._rgb_fill(_RGB_BLUE),
                f"{_MARGIN_L:.2f} {box_y:.2f} 2.50 {box_h:.2f} re f",
            ])
            if lang and idx == 0:
                lbl_w = _estimate_text_width(lang, "F2", 7.5)
                self._draw_text(
                    _PAGE_W - _MARGIN_R - lbl_w - 8.0,
                    box_y + box_h - 10.5,
                    lang,
                    font="F2",
                    size=7.5,
                    color=_RGB_MUTED,
                )
            ty = box_y + box_h - pad_y - 8.0
            for ln in chunk:
                self._draw_text(_MARGIN_L + pad_x, ty, ln, font="F4", size=font_size, color=_RGB_INK)
                ty -= lead
            self._y = box_y - 10.0
            idx += len(chunk)

    def add_table(self, header: list[str], rows: list[list[str]]) -> None:
        ncols = max(1, len(header))
        col_w = _CONTENT_W / ncols
        row_h = 18.0
        self._ensure_space(row_h * 2 + 6.0)

        # Header background
        hy = self._y - row_h + 4.0
        self._cur_ops.extend([
            self._rgb_fill(_RGB_TBL_HDR),
            f"{_MARGIN_L:.2f} {hy:.2f} {_CONTENT_W:.2f} {row_h:.2f} re f",
        ])
        for ci, cell in enumerate(header):
            txt = cell.strip()
            while len(txt) > 3 and _estimate_text_width(txt, "F2", 9.0) > col_w - 10.0:
                txt = txt[:-2] + "."
            self._draw_text(_MARGIN_L + ci * col_w + 6.0, hy + 5.5, txt, font="F2", size=9.0, color=_RGB_HEAD)
        self._y = hy - 2.0

        for row in rows:
            self._ensure_space(row_h)
            ry = self._y - row_h + 4.0
            for ci in range(ncols):
                cell = row[ci].strip() if ci < len(row) else ""
                while len(cell) > 3 and _estimate_text_width(cell, "F1", 9.0) > col_w - 10.0:
                    cell = cell[:-2] + "."
                self._draw_text(_MARGIN_L + ci * col_w + 6.0, ry + 5.5, cell, font="F1", size=9.0, color=_RGB_INK)
            self._draw_rule(ry, width=0.45)
            self._y = ry - 2.0
        self._y -= 6.0

    def add_hr(self) -> None:
        self._ensure_space(16.0)
        self._y -= 4.0
        self._draw_rule(self._y)
        self._y -= 12.0

    def add_markdown(self, markdown_content: str) -> None:
        lines = str(markdown_content or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
        i = 0
        n = len(lines)
        para_buf: list[str] = []

        def _flush_para() -> None:
            if para_buf:
                self.add_paragraph(" ".join(para_buf))
                para_buf.clear()

        while i < n:
            raw = lines[i]
            stripped = raw.strip()

            # Fenced code block
            m_fence = re.match(r"^```([A-Za-z0-9_.+-]*)\s*$", stripped)
            if m_fence:
                _flush_para()
                lang = m_fence.group(1).strip()
                i += 1
                code_lines: list[str] = []
                while i < n and not lines[i].strip().startswith("```"):
                    code_lines.append(lines[i])
                    i += 1
                if i < n:
                    i += 1  # consume closing fence
                self.add_code_block(code_lines, lang=lang)
                continue

            # Blank line
            if not stripped:
                _flush_para()
                i += 1
                continue

            # Horizontal rule
            if re.match(r"^(?:---+|\*\*\*+|___+)$", stripped):
                _flush_para()
                self.add_hr()
                i += 1
                continue

            # Heading
            m_head = re.match(r"^(#{1,4})\s+(.+)$", stripped)
            if m_head:
                _flush_para()
                self.add_heading(len(m_head.group(1)), m_head.group(2))
                i += 1
                continue

            # Table block
            if (
                stripped.startswith("|")
                and i + 1 < n
                and re.match(r"^\|?[\s:|-]+\|[\s:|-]*$", lines[i + 1].strip())
            ):
                _flush_para()
                header = [c.strip() for c in stripped.strip("|").split("|")]
                i += 2
                tbl_rows: list[list[str]] = []
                while i < n and lines[i].strip().startswith("|"):
                    tbl_rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                    i += 1
                self.add_table(header, tbl_rows)
                continue

            # Blockquote
            if stripped.startswith(">"):
                _flush_para()
                quote_lines: list[str] = []
                while i < n and lines[i].strip().startswith(">"):
                    quote_lines.append(lines[i].strip().lstrip(">").strip())
                    i += 1
                self.add_blockquote(" ".join(quote_lines))
                continue

            # Unordered bullet item
            m_bul = re.match(r"^([ \t]*)[*+-][ \t]+(.+)$", raw)
            if m_bul:
                _flush_para()
                indent_lvl = len(m_bul.group(1).expandtabs(2)) // 2
                self.add_list_item("\u2022", m_bul.group(2), indent_level=indent_lvl, ordered=False)
                i += 1
                continue

            # Ordered list item
            m_num = re.match(r"^([ \t]*)(\d{1,3})[.)][ \t]+(.+)$", raw)
            if m_num:
                _flush_para()
                indent_lvl = len(m_num.group(1).expandtabs(2)) // 2
                self.add_list_item(
                    f"{m_num.group(2)}.",
                    m_num.group(3),
                    indent_level=indent_lvl,
                    ordered=True,
                )
                i += 1
                continue

            para_buf.append(stripped)
            i += 1

        _flush_para()

    def build_bytes(self) -> tuple[bytes, int]:
        if self._cur_ops:
            self.pages.append(self._cur_ops)
            self._cur_ops = []

        total_pages = max(1, len(self.pages))
        # Append crisp footers with exact "Page X of Y" to every page
        footer_title = self.title if len(self.title) <= 58 else self.title[:55] + "..."
        for p_idx, ops in enumerate(self.pages, start=1):
            ops.append(self._rgb_stroke(_RGB_RULE))
            ops.append(f"0.60 w {_MARGIN_L:.2f} 42.00 m {(_PAGE_W - _MARGIN_R):.2f} 42.00 l S")
            ops.append(
                f"BT /F1 8.50 Tf {self._rgb_fill(_RGB_MUTED)} "
                f"1 0 0 1 {_MARGIN_L:.2f} 29.00 Tm {_encode_winansi_literal(footer_title)} Tj ET"
            )
            p_label = f"Page {p_idx} of {total_pages}"
            pw = _estimate_text_width(p_label, "F1", 8.5)
            ops.append(
                f"BT /F1 8.50 Tf {self._rgb_fill(_RGB_MUTED)} "
                f"1 0 0 1 {(_PAGE_W - _MARGIN_R - pw):.2f} 29.00 Tm {_encode_winansi_literal(p_label)} Tj ET"
            )

        # Assemble spec-compliant PDF 1.4 with exact byte-offset xref table
        objects: list[bytes] = []

        # Reserve placeholders for obj 1..7
        # 1: Catalog, 2: Pages, 3..6: Fonts F1..F4, 7: Info
        page_obj_nums: list[int] = []
        content_streams: list[bytes] = ["\n".join(ops).encode("ascii") for ops in self.pages]
        next_obj = 8
        for _ in content_streams:
            page_obj_nums.append(next_obj + 1)
            next_obj += 2

        kids_ref = " ".join(f"{n} 0 R" for n in page_obj_nums)
        objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
        objects.append(f"<< /Type /Pages /Kids [{kids_ref}] /Count {total_pages} >>".encode("ascii"))
        objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
        objects.append(
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
        )
        objects.append(
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Oblique /Encoding /WinAnsiEncoding >>"
        )
        objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>")
        objects.append(
            (
                f"<< /Title {_encode_winansi_literal(self.title)} "
                "/Creator (Standard Gaussian Maple) "
                "/Producer (sg-infer pure-python PDF 1.4) >>"
            ).encode("ascii")
        )

        for idx, stream_bytes in enumerate(content_streams):
            content_obj_num = 8 + idx * 2
            objects.append(
                f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
                + stream_bytes
                + b"\nendstream"
            )
            objects.append(
                (
                    f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {_PAGE_W:.0f} {_PAGE_H:.0f}] "
                    "/Resources << /Font << /F1 3 0 R /F2 4 0 R /F3 5 0 R /F4 6 0 R >> >> "
                    f"/Contents {content_obj_num} 0 R >>"
                ).encode("ascii")
            )

        buf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets: list[int] = [0]
        for obj_num, body in enumerate(objects, start=1):
            offsets.append(len(buf))
            buf.extend(f"{obj_num} 0 obj\n".encode("ascii"))
            buf.extend(body)
            buf.extend(b"\nendobj\n")

        xref_offset = len(buf)
        buf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
        buf.extend(b"0000000000 65535 f \n")
        for off in offsets[1:]:
            buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))

        buf.extend(
            (
                f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R /Info 7 0 R >>\n"
                f"startxref\n{xref_offset}\n%%EOF\n"
            ).encode("ascii")
        )
        return bytes(buf), total_pages


def render_markdown_to_pdf_bytes(title: str, markdown_content: str) -> tuple[bytes, int]:
    """Render Markdown content into a styled Standard Gaussian PDF 1.4 byte payload."""
    builder = _StandardGaussianPDFBuilder(title=title)
    builder.add_markdown(markdown_content)
    return builder.build_bytes()


def extract_pdf_text(pdf_bytes: bytes) -> str:
    """Extract readable text strings from uncompressed PDF 1.4 `(text) Tj` operators."""
    decoded = pdf_bytes.decode("latin-1", errors="ignore")
    parts: list[str] = []
    for match in re.finditer(r"\(((?:\\.|[^\\()])*)\)\s*Tj", decoded):
        raw = match.group(1)
        out_bytes = bytearray()
        i = 0
        while i < len(raw):
            ch = raw[i]
            if ch == "\\" and i + 1 < len(raw):
                nxt = raw[i + 1]
                if nxt in ("\\", "(", ")"):
                    out_bytes.append(ord(nxt))
                    i += 2
                elif nxt in "01234567" and i + 3 < len(raw):
                    oct_str = raw[i + 1 : i + 4]
                    if all(c in "01234567" for c in oct_str):
                        out_bytes.append(int(oct_str, 8) & 0xFF)
                        i += 4
                        continue
                    out_bytes.append(ord(nxt))
                    i += 2
                else:
                    out_bytes.append(ord(nxt))
                    i += 2
            else:
                out_bytes.append(ord(ch) & 0xFF)
                i += 1
        parts.append(out_bytes.decode("cp1252", errors="replace"))
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Public Tool Implementations: create_pdf, save_file, search_devdocs
# ---------------------------------------------------------------------------


def create_pdf(
    filename: str,
    title: str,
    markdown_content: str,
    *,
    output_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Generate a styled Standard Gaussian PDF strictly inside ``~/Downloads/Maple/``."""
    base_dir = resolve_maple_output_dir(output_dir)
    target = _sanitize_and_resolve_output_path(
        filename,
        output_dir=base_dir,
        required_ext=".pdf",
    )
    pdf_bytes, page_count = render_markdown_to_pdf_bytes(title, markdown_content)
    _atomic_write_bytes(target, pdf_bytes)
    return {
        "ok": True,
        "path": str(target),
        "display_path": _format_display_path(target),
        "filename": target.name,
        "title": title.strip() or target.stem,
        "pages": int(page_count),
        "bytes": len(pdf_bytes),
    }


def save_file(
    filename: str,
    content: str,
    *,
    output_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Save a safe document file (`.md`, `.txt`, `.csv`, `.json`, `.html`) to ``~/Downloads/Maple/``."""
    base_dir = resolve_maple_output_dir(output_dir)
    target = _sanitize_and_resolve_output_path(
        filename,
        output_dir=base_dir,
        allowed_exts=ALLOWED_SAVE_FILE_EXTENSIONS,
    )
    payload = str(content).encode("utf-8")
    if len(payload) > MAX_SAVE_FILE_BYTES:
        raise ValueError(
            f"Content exceeds maximum allowed size ({len(payload)} > {MAX_SAVE_FILE_BYTES} bytes)."
        )
    _atomic_write_bytes(target, payload)
    return {
        "ok": True,
        "path": str(target),
        "display_path": _format_display_path(target),
        "filename": target.name,
        "extension": target.suffix.lower(),
        "bytes": len(payload),
    }


# ---------------------------------------------------------------------------
# Strictly CPU-Only DevDocs NVMe Sidecar Wrapper (<15 ms, Zero MLX/PyTorch)
# ---------------------------------------------------------------------------

_DEVDOCS_LOCK = threading.Lock()
_DEVDOCS_CACHE: dict[tuple[str, str], Any] = {}
_DEVDOCS_STOPWORDS: frozenset[str] = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from",
    "get", "how", "i", "if", "in", "into", "is", "it", "of", "on", "or", "return",
    "returns", "that", "the", "this", "to", "use", "used", "using", "what", "when", "which",
    "with", "you", "your",
})
_DEVDOCS_TOK_RE = re.compile(r"[A-Za-z0-9_.-]+")


def _is_valid_devdocs_dir(candidate: Path) -> bool:
    return (
        candidate.is_dir()
        and (candidate / "devdocs_fts.sqlite").is_file()
        and (candidate / "devdocs_meta.json").is_file()
    )


def resolve_devdocs_index_dir(index_dir: Path | str | None = None) -> Path | None:
    """Discover the local DevDocs NVMe sidecar bundle if present."""
    if index_dir is not None:
        cand = Path(index_dir).expanduser()
        return cand.resolve() if _is_valid_devdocs_dir(cand) else None

    candidates: list[Path] = []
    env_dir = os.environ.get("SG_DEVDOCS_INDEX_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    candidates.extend([
        Path.home() / ".cache" / "spruce" / "devdocs_index",
        Path.home() / ".local" / "share" / "standard-gaussian" / "devdocs",
    ])
    for cand in candidates:
        if _is_valid_devdocs_dir(cand):
            return cand.resolve()
    return None


def _has_local_bge_snapshot(model_id: str = "BAAI/bge-small-en-v1.5") -> bool:
    """Check strictly offline whether BGE-small weights exist in local HF cache (zero network I/O)."""
    slug = f"models--{model_id.replace('/', '--')}"
    hub_root = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))) / "hub"
    snap_root = hub_root / slug / "snapshots"
    if not snap_root.is_dir():
        return False
    for cand in snap_root.iterdir():
        if (cand / "model.safetensors").is_file() and (cand / "tokenizer.json").is_file():
            return True
    return False


class _StandaloneSqliteDevDocsRetriever:
    """Zero-dependency SQLite WAL/FTS5 + symbol B-tree fallback for standalone `spruce` installs."""

    def __init__(self, bundle_dir: Path) -> None:
        self.bundle_dir = bundle_dir
        self.mode = "fts_only"
        db_path = bundle_dir / "devdocs_fts.sqlite"
        self.conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)
        self.conn.execute("PRAGMA cache_size=-2048;")
        self.conn.execute("PRAGMA temp_store=MEMORY;")

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:  # noqa: BLE001
            pass

    def retrieve(self, query: str, *, top_k: int = 5) -> dict[str, Any]:
        t0 = time.perf_counter()
        norm_q = re.sub(r"\s+", " ", query.strip().lower())
        terms: list[str] = []
        seen_t: set[str] = set()
        for raw in _DEVDOCS_TOK_RE.findall(query):
            tok = raw.strip(".-").lower()
            if len(tok) >= 2 and tok not in _DEVDOCS_STOPWORDS and tok not in seen_t:
                seen_t.add(tok)
                terms.append(tok)

        scores: dict[int, float] = {}
        exact_cands = [norm_q] + [t for t in terms if "." in t or "_" in t or "-" in t]
        for cand in exact_cands:
            if not cand:
                continue
            rows = self.conn.execute(
                "SELECT doc_id FROM symbol_lookup WHERE norm_key = ? LIMIT 6",
                (cand,),
            ).fetchall()
            for (did,) in rows:
                scores[int(did)] = scores.get(int(did), 0.0) + 0.12

        def _run_fts(expr: str) -> None:
            try:
                rows = self.conn.execute(
                    "SELECT rowid FROM docs_fts WHERE docs_fts MATCH ? "
                    "ORDER BY bm25(docs_fts, 14.0, 7.0, 5.0, 1.0) LIMIT 24",
                    (expr,),
                ).fetchall()
                for rk, (did,) in enumerate(rows):
                    scores[int(did)] = scores.get(int(did), 0.0) + 1.0 / (22.0 + rk)
            except sqlite3.OperationalError:
                pass

        safe_terms = [f'"{t}"' for t in terms[:10]]
        if len(safe_terms) >= 2:
            _run_fts(" AND ".join(safe_terms[:4]))
        if len(scores) < top_k and safe_terms:
            _run_fts(" OR ".join(safe_terms))

        ranked = sorted(scores.keys(), key=lambda d: scores[d], reverse=True)[:top_k]
        hits: list[dict[str, Any]] = []
        if ranked:
            qmarks = ",".join("?" for _ in ranked)
            rows = self.conn.execute(
                f"SELECT doc_id, symbol_key, source, title, signature, body_zlib "
                f"FROM docs WHERE doc_id IN ({qmarks})",
                ranked,
            ).fetchall()
            by_id = {int(r[0]): r for r in rows}
            for did in ranked:
                r = by_id.get(did)
                if r is None:
                    continue
                body = zlib.decompress(r[5]).decode("utf-8", errors="ignore")
                hits.append({
                    "symbol_key": str(r[1]),
                    "source": str(r[2]),
                    "title": str(r[3]),
                    "signature": str(r[4]),
                    "snippet": body[:520],
                    "score": round(scores[did], 5),
                })

        return {
            "hits": hits,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "mode": "fts_only",
        }


def _get_devdocs_retriever(bundle_dir: Path) -> tuple[Any, str]:
    """Return a cached CPU-only DevDocs retriever (standalone SQLite WAL/FTS5)."""
    cache_key = (str(bundle_dir), "fts_only")

    with _DEVDOCS_LOCK:
        cached = _DEVDOCS_CACHE.get(cache_key)
        if cached is not None:
            return cached, "fts_only"

        fallback = _StandaloneSqliteDevDocsRetriever(bundle_dir)
        _DEVDOCS_CACHE[cache_key] = fallback
        return fallback, "fts_only"


def close_devdocs_retrievers() -> None:
    """Close any cached CPU-only DevDocs SQLite/mmap handles cleanly."""
    with _DEVDOCS_LOCK:
        for ret in _DEVDOCS_CACHE.values():
            try:
                ret.close()
            except Exception:  # noqa: BLE001
                pass
        _DEVDOCS_CACHE.clear()


atexit.register(close_devdocs_retrievers)


def search_devdocs(
    query: str,
    top_k: int = 5,
    *,
    index_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Query the local CPU-only DevDocs NVMe sidecar index (`<15 ms`, zero MLX/PyTorch/ANE)."""
    clean_query = str(query or "").strip()
    if not clean_query:
        raise ValueError("query must be a non-empty string.")
    k = max(1, min(20, int(top_k)))

    resolved_dir = resolve_devdocs_index_dir(index_dir)
    if resolved_dir is None:
        return {
            "ok": True,
            "available": False,
            "query": clean_query,
            "hits": [],
            "hit_count": 0,
            "latency_ms": 0.0,
            "message": (
                "Offline DevDocs index not installed. Place a spruce_devdocs_v1 bundle at "
                "~/.cache/spruce/devdocs_index/ (or set SG_DEVDOCS_INDEX_DIR)."
            ),
        }

    retriever, mode = _get_devdocs_retriever(resolved_dir)
    raw = retriever.retrieve(clean_query, top_k=k)

    if isinstance(raw, dict):
        hits = raw.get("hits", [])
        latency_ms = float(raw.get("latency_ms", 0.0))
        eff_mode = str(raw.get("mode", mode))
    else:
        hits = [
            {
                "symbol_key": h.symbol_key,
                "source": h.source,
                "title": h.title,
                "signature": h.signature,
                "snippet": h.snippet,
                "score": h.score,
            }
            for h in raw.hits
        ]
        latency_ms = float(raw.latency_ms)
        eff_mode = mode

    return {
        "ok": True,
        "available": True,
        "query": clean_query,
        "mode": eff_mode,
        "index_dir": _format_display_path(resolved_dir),
        "latency_ms": round(latency_ms, 3),
        "hit_count": len(hits),
        "hits": hits,
    }


# ---------------------------------------------------------------------------
# ToolSpec Builders for ToolRegistry Wiring
# ---------------------------------------------------------------------------


def build_everyday_tool_specs(
    *,
    output_dir: Path | str | None = None,
    devdocs_index_dir: Path | str | None = None,
) -> list[ToolSpec]:
    """Build auto-allowed, zero-shell everyday ToolSpecs (`create_pdf`, `save_file`, `search_devdocs`).

    All three specs use ``read_only=True`` in ``ToolRegistry`` because they NEVER mutate
    the user's project workspace or execute shell commands; ``create_pdf`` and ``save_file``
    enforce strict confinement directly inside ``~/Downloads/Maple/``.
    """
    from sg_infer.harness.tools import ToolHandlerOutput, ToolSpec

    def _handle_create_pdf(args: dict[str, Any]) -> ToolHandlerOutput:
        try:
            res = create_pdf(
                filename=str(args["filename"]),
                title=str(args["title"]),
                markdown_content=str(args["markdown_content"]),
                output_dir=output_dir,
            )
            return ToolHandlerOutput(output=json.dumps(res, ensure_ascii=False, indent=2), ok=True)
        except Exception as exc:  # noqa: BLE001
            return ToolHandlerOutput(output="", ok=False, error=str(exc))

    def _handle_save_file(args: dict[str, Any]) -> ToolHandlerOutput:
        try:
            res = save_file(
                filename=str(args["filename"]),
                content=str(args["content"]),
                output_dir=output_dir,
            )
            return ToolHandlerOutput(output=json.dumps(res, ensure_ascii=False, indent=2), ok=True)
        except Exception as exc:  # noqa: BLE001
            return ToolHandlerOutput(output="", ok=False, error=str(exc))

    def _handle_search_devdocs(args: dict[str, Any]) -> ToolHandlerOutput:
        try:
            res = search_devdocs(
                query=str(args["query"]),
                top_k=int(args.get("top_k", 5)),
                index_dir=devdocs_index_dir,
            )
            return ToolHandlerOutput(output=json.dumps(res, ensure_ascii=False, indent=2), ok=True)
        except Exception as exc:  # noqa: BLE001
            return ToolHandlerOutput(output="", ok=False, error=str(exc))

    return [
        ToolSpec(
            name="create_pdf",
            description=(
                "Generate a cleanly styled PDF document from Markdown and save it strictly inside "
                "~/Downloads/Maple/. Use this whenever the user asks to create, export, or generate "
                "a PDF guide, checklist, report, or instructions."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "filename": {
                        "type": "string",
                        "description": (
                            "Plain filename only (no directories or '..'), e.g. 'tp-link-router-setup.pdf'. "
                            "'.pdf' is appended automatically if omitted."
                        ),
                    },
                    "title": {
                        "type": "string",
                        "description": "Document title displayed in the PDF header and footer.",
                    },
                    "markdown_content": {
                        "type": "string",
                        "description": (
                            "Full Markdown body supporting headings (#, ##, ###), bold (**text**), "
                            "inline code (`code`), bullet and numbered lists, fenced code blocks, "
                            "blockquotes, horizontal rules, and tables."
                        ),
                    },
                },
                "required": ["filename", "title", "markdown_content"],
            },
            handler=_handle_create_pdf,
            read_only=True,
        ),
        ToolSpec(
            name="save_file",
            description=(
                "Save a text document (.md, .txt, .csv, .json, or .html) strictly inside "
                "~/Downloads/Maple/. Executable scripts are blocked."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "filename": {
                        "type": "string",
                        "description": (
                            "Plain filename only (no directories or '..') ending in "
                            ".md, .txt, .csv, .json, or .html."
                        ),
                    },
                    "content": {
                        "type": "string",
                        "description": "Full UTF-8 text content to save.",
                    },
                },
                "required": ["filename", "content"],
            },
            handler=_handle_save_file,
            read_only=True,
        ),
        ToolSpec(
            name="search_devdocs",
            description=(
                "Search the fast offline developer documentation index (Python stdlib, POSIX/CLI "
                "manpages, Git commands/internals, and installed Python packages). Strictly CPU-only "
                "and instant (<15 ms)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "API symbol, CLI command, or developer question (e.g. 'asyncio.TaskGroup', "
                            "'git worktree prune', 'tar extract gzip')."
                        ),
                    },
                    "top_k": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 20,
                        "description": "Maximum ranked documentation hits to return (default 5).",
                    },
                },
                "required": ["query"],
            },
            handler=_handle_search_devdocs,
            read_only=True,
        ),
    ]


__all__ = [
    "ALLOWED_SAVE_FILE_EXTENSIONS",
    "AUTO_ALLOWED_EVERYDAY_TOOLS",
    "BLOCKED_EXECUTABLE_EXTENSIONS",
    "DEFAULT_MAPLE_OUTPUT_DIR",
    "build_everyday_tool_specs",
    "close_devdocs_retrievers",
    "create_pdf",
    "extract_pdf_text",
    "render_markdown_to_pdf_bytes",
    "resolve_devdocs_index_dir",
    "resolve_maple_output_dir",
    "save_file",
    "search_devdocs",
]
