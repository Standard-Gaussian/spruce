"""Zero-dependency pure-Python Tier-0 export tools (`create_pdf`, `save_file`) for Maple.

Provides strictly confined document export tools writing exclusively into
``~/Downloads/Maple`` (or an explicit ``output_root`` override for tests):
  * ``create_pdf``: Pure-Python PDF 1.4 writer with valid xref table, built-in Type1
    Helvetica / Helvetica-Bold / Helvetica-Oblique / Courier fonts, US Letter layout
    (612x792pt), Standard Gaussian brand accent stripe (`#00A4FF`, `#FFB580`, `#FF9FCD`),
    Markdown heading/list/code-block/blockquote/rule/inline-style rendering, WinAnsi-safe
    character sanitization, automatic word wrapping & multi-page pagination, and page footers.
  * ``save_file``: Atomic UTF-8 writer for text, Markdown, JSON, CSV, and HTML exports.
  * ``build_export_tool_specs``: Returns ``ToolSpec`` entries tagged ``source="tier0_export"``
    and ``read_only=True`` so ``permissions.py`` auto-allows them as Tier-0 safe tools.
"""

from __future__ import annotations

import os
import re
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from sg_infer.harness.tools import ToolSpec

DEFAULT_MAPLE_DOWNLOADS_DIR: Path = Path.home() / "Downloads" / "Maple"

# Standard Gaussian brand colors (RGB in [0, 1])
_SG_BLUE: tuple[float, float, float] = (0.0, 164.0 / 255.0, 1.0)  # #00A4FF
_SG_PEACH: tuple[float, float, float] = (1.0, 181.0 / 255.0, 128.0 / 255.0)  # #FFB580
_SG_PINK: tuple[float, float, float] = (1.0, 159.0 / 255.0, 205.0 / 255.0)  # #FF9FCD

_COLOR_INK: tuple[float, float, float] = (0.075, 0.098, 0.149)  # #131926
_COLOR_BODY: tuple[float, float, float] = (0.145, 0.184, 0.247)  # #252F3F
_COLOR_MUTED: tuple[float, float, float] = (0.376, 0.431, 0.514)  # #606E83
_COLOR_RULE: tuple[float, float, float] = (0.855, 0.886, 0.925)  # #DAE2EC
_COLOR_CODE_BG: tuple[float, float, float] = (0.957, 0.965, 0.976)  # #F4F6F9
_COLOR_CODE_BORDER: tuple[float, float, float] = (0.847, 0.878, 0.922)  # #D8E0EB
_COLOR_CODE_TEXT: tuple[float, float, float] = (0.118, 0.161, 0.231)  # #1E293B
_COLOR_QUOTE_BG: tuple[float, float, float] = (0.973, 0.980, 0.988)  # #F8FAFC

# US Letter geometry (points)
_PAGE_W: float = 612.0
_PAGE_H: float = 792.0
_MARGIN_X: float = 54.0
_CONTENT_W: float = _PAGE_W - 2.0 * _MARGIN_X
_TOP_START_Y: float = 744.0
_BOTTOM_GUARD_Y: float = 68.0
_FOOTER_RULE_Y: float = 52.0
_FOOTER_TEXT_Y: float = 36.0

_BLOCKED_EXECUTABLE_EXTS: frozenset[str] = frozenset(
    {
        ".app",
        ".applescript",
        ".bat",
        ".bin",
        ".cmd",
        ".command",
        ".csh",
        ".dll",
        ".dmg",
        ".dylib",
        ".elf",
        ".exe",
        ".fish",
        ".jar",
        ".ksh",
        ".pkg",
        ".plist",
        ".ps1",
        ".scpt",
        ".sh",
        ".so",
        ".zsh",
        ".bash",
    }
)

_MAX_FILENAME_LEN: int = 128
_MAX_SAVE_BYTES: int = 16 * 1024 * 1024  # 16 MiB


# ---------------------------------------------------------------------------
# Strict Output Path Confinement
# ---------------------------------------------------------------------------


def _format_display_path(path: Path) -> str:
    """Format a path under ``$HOME`` as ``~/...`` when applicable."""
    resolved = path.resolve()
    home = Path.home().resolve()
    try:
        rel = resolved.relative_to(home).as_posix()
        return f"~/{rel}"
    except ValueError:
        return str(resolved)


def _resolve_confined_output(
    output_root: Path | str | None,
    filename: str,
    *,
    default_ext: str | None = None,
    force_ext: bool = False,
    reject_executables: bool = True,
) -> Path:
    """Strictly confine ``filename`` inside ``output_root``, blocking escapes & symlinks.

    * Creates ``output_root`` if missing.
    * Rejects ``..``, absolute paths, ``~`` prefixes, drive prefixes, path separators,
      null bytes, and any symlink target (especially symlinks escaping ``output_root``)
      with ``PermissionError`` or ``ValueError``.
    * Sanitizes invalid filename characters cleanly.
    """
    if not isinstance(filename, str):
        raise ValueError(f"filename must be a string, got {type(filename).__name__}.")

    raw = filename.strip()
    if not raw:
        raise ValueError("filename must be non-empty.")
    if "\x00" in raw:
        raise ValueError("filename must not contain null bytes.")

    root = (
        Path(output_root).expanduser().resolve()
        if output_root is not None
        else DEFAULT_MAPLE_DOWNLOADS_DIR.expanduser().resolve()
    )

    # Reject absolute paths, home prefixes, drive letters, traversal, and nested directory escapes
    if Path(raw).is_absolute() or raw.startswith(("/", "\\", "~")):
        raise PermissionError(
            f"Access denied: absolute or home-relative filename {filename!r} is not allowed. "
            f"Provide a plain filename inside {_format_display_path(root)}."
        )
    if ".." in raw or "/" in raw or "\\" in raw:
        raise PermissionError(
            f"Access denied: filename {filename!r} contains disallowed path traversal or "
            f"directory separator characters. Files are confined to {_format_display_path(root)}."
        )
    if ":" in raw:
        raise ValueError(f"Invalid filename {filename!r}: ':' is not allowed.")

    # Check raw extension before sanitization
    raw_ext = Path(raw).suffix.lower()
    if reject_executables and raw_ext in _BLOCKED_EXECUTABLE_EXTS:
        raise PermissionError(
            f"Disallowed executable extension {raw_ext!r} for export tool."
        )

    # Sanitize invalid characters while preserving safe alphanumerics, dots, hyphens, underscores
    sanitized = re.sub(r"\s+", "-", raw)
    sanitized = re.sub(r"[^A-Za-z0-9._-]", "-", sanitized)
    sanitized = re.sub(r"-{2,}", "-", sanitized)
    sanitized = sanitized.lstrip(".-").rstrip("-")
    if not sanitized or sanitized in (".", ".."):
        raise ValueError(f"Filename {filename!r} contains no valid filename characters.")

    if default_ext:
        ext = default_ext if default_ext.startswith(".") else f".{default_ext}"
        ext_low = ext.lower()
        if force_ext:
            if not sanitized.lower().endswith(ext_low):
                sanitized = f"{sanitized.rstrip('.')}{ext_low}"
        else:
            if not Path(sanitized).suffix:
                sanitized = f"{sanitized}{ext_low}"

    # Re-check final extension against executable denylist
    final_ext = Path(sanitized).suffix.lower()
    if reject_executables and final_ext in _BLOCKED_EXECUTABLE_EXTS:
        raise PermissionError(
            f"Disallowed executable extension {final_ext!r} for export tool."
        )

    # Cap filename length while keeping extension intact
    if len(sanitized) > _MAX_FILENAME_LEN:
        suffix = Path(sanitized).suffix
        stem = sanitized[: len(sanitized) - len(suffix)] if suffix else sanitized
        stem = stem[: max(1, _MAX_FILENAME_LEN - len(suffix))].rstrip(".-")
        if not stem:
            stem = "document"
        sanitized = f"{stem}{suffix}"

    root.mkdir(parents=True, exist_ok=True)
    candidate = root / sanitized

    # Reject symlinks (even dangling ones whose resolved path escapes root)
    if candidate.is_symlink():
        raise PermissionError(
            f"Access denied: target {filename!r} is a symlink; refusing to write through symlinks."
        )

    resolved = candidate.resolve()
    if not resolved.is_relative_to(root) or resolved == root:
        raise PermissionError(
            f"Access denied: resolved target {str(resolved)!r} escapes output root {str(root)!r}."
        )

    return resolved


def _atomic_write_bytes(target: Path, payload: bytes) -> None:
    """Atomically write bytes to ``target`` via sibling temporary file + ``os.replace``."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = handle.name
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


# ---------------------------------------------------------------------------
# WinAnsi Character Sanitization & PDF String Escaping
# ---------------------------------------------------------------------------

_UNICODE_REPLACEMENTS: dict[str, str] = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201a": ",",
    "\u201c": '"',
    "\u201d": '"',
    "\u201e": '"',
    "\u2013": "-",
    "\u2014": "--",
    "\u2015": "--",
    "\u2212": "-",
    "\u2026": "...",
    "\u2022": "\u2022",  # bullet (0x95 in cp1252 / WinAnsi)
    "\u00b7": "\u00b7",  # middle dot (0xB7 in cp1252 / WinAnsi)
    "\u00b0": "\u00b0",  # degree (0xB0 in cp1252 / WinAnsi)
    "\u00b1": "\u00b1",  # plus-minus (0xB1 in cp1252)
    "\u00d7": "\u00d7",  # multiplication (0xD7 in cp1252)
    "\u00f7": "\u00f7",  # division (0xF7 in cp1252)
    "\u2192": "->",
    "\u2190": "<-",
    "\u2194": "<->",
    "\u21d2": "=>",
    "\u21d0": "<=",
    "\u2191": "^",
    "\u2193": "v",
    "\u2264": "<=",
    "\u2265": ">=",
    "\u2260": "!=",
    "\u2248": "~=",
    "\u221e": "inf",
    "\u2713": "[x]",
    "\u2714": "[x]",
    "\u2705": "[x]",
    "\u2717": "[ ]",
    "\u2718": "[ ]",
    "\u274c": "[x]",
    "\u26a0": "[!]",
    "\u00a0": " ",
    "\u2002": " ",
    "\u2003": " ",
    "\u2009": " ",
    "\u200b": "",
    "\u200c": "",
    "\u200d": "",
    "\ufeff": "",
    "\u2500": "-",
    "\u2502": "|",
    "\u250c": "+",
    "\u2510": "+",
    "\u2514": "+",
    "\u2518": "+",
    "\u251c": "+",
    "\u2524": "+",
    "\u252c": "+",
    "\u2534": "+",
    "\u253c": "+",
    "\u2550": "=",
    "\u2551": "|",
}


def _sanitize_winansi(text: str) -> bytes:
    """Convert arbitrary Unicode text cleanly into valid WinAnsi (``cp1252``) bytes."""
    pieces: list[str] = []
    for ch in text:
        if ch in _UNICODE_REPLACEMENTS:
            pieces.append(_UNICODE_REPLACEMENTS[ch])
            continue
        code = ord(ch)
        if code == 9:
            pieces.append("    ")
            continue
        if code < 32:
            if ch in ("\n", "\r"):
                pieces.append(" ")
            continue
        if code < 127:
            pieces.append(ch)
            continue
        # Test direct cp1252 encoding first (covers accented Latin, EUR, bullets, degrees, etc.)
        try:
            ch.encode("cp1252")
            pieces.append(ch)
            continue
        except UnicodeEncodeError:
            pass
        # Decompose via NFKD and keep ASCII base characters
        decomposed = unicodedata.normalize("NFKD", ch)
        ascii_only = "".join(c for c in decomposed if 32 <= ord(c) < 127)
        if ascii_only:
            pieces.append(ascii_only)
        else:
            pieces.append("?")
    joined = "".join(pieces)
    return joined.encode("cp1252", errors="replace")


def _pdf_literal(text: str) -> str:
    """Encode ``text`` into a 7-bit-safe WinAnsi PDF string literal ``(...)``."""
    raw = _sanitize_winansi(text)
    out: list[str] = ["("]
    for byte in raw:
        if byte == 0x28:  # '('
            out.append(r"\(")
        elif byte == 0x29:  # ')'
            out.append(r"\)")
        elif byte == 0x5C:  # '\'
            out.append(r"\\")
        elif 0x20 <= byte <= 0x7E:
            out.append(chr(byte))
        else:
            out.append(f"\\{byte:03o}")
    out.append(")")
    return "".join(out)


# ---------------------------------------------------------------------------
# Font Metrics & Word Wrapping (Helvetica / Helvetica-Bold / Courier)
# ---------------------------------------------------------------------------

_NARROW_CHARS: frozenset[str] = frozenset("iIlj1!|.,;:'`()[] ")
_WIDE_CHARS: frozenset[str] = frozenset("mwMW@#%&QOGD")


def _char_width_em(ch: str, font_key: str) -> float:
    """Approximate glyph advance width in em units for built-in Type1 PDF fonts."""
    if font_key == "F3":  # Courier is strictly monospace (600 / 1000 em)
        return 0.60
    bold_boost = 1.06 if font_key == "F2" else 1.0
    if ch == " ":
        return 0.28 * bold_boost
    if ch in _NARROW_CHARS:
        return 0.29 * bold_boost
    if ch in _WIDE_CHARS:
        return 0.80 * bold_boost
    if ch.isupper():
        return 0.67 * bold_boost
    if ch.isdigit():
        return 0.56 * bold_boost
    return 0.52 * bold_boost


def _measure_text(text: str, font_key: str, font_size: float) -> float:
    """Estimate rendered PDF text width in points."""
    cleaned = _sanitize_winansi(text).decode("cp1252", errors="replace")
    return sum(_char_width_em(ch, font_key) for ch in cleaned) * font_size


@dataclass(frozen=True)
class _StyledSpan:
    font: str  # "F1" | "F2" | "F3" | "F4"
    text: str


_INLINE_TOKEN_RE = re.compile(
    r"(`[^`]+`"
    r"|\*\*[^*]+\*\*"
    r"|__[^_]+__"
    r"|\*[^*\s][^*]*\*"
    r"|\[[^\]]+\]\([^)]+\))"
)


def _parse_inline_spans(text: str, *, base_font: str = "F1") -> list[_StyledSpan]:
    """Parse Markdown inline bold/italic/code/links into styled PDF font spans."""
    spans: list[_StyledSpan] = []
    pos = 0
    for match in _INLINE_TOKEN_RE.finditer(text):
        if match.start() > pos:
            spans.append(_StyledSpan(base_font, text[pos : match.start()]))
        tok = match.group(0)
        if tok.startswith("`") and tok.endswith("`") and len(tok) >= 2:
            spans.append(_StyledSpan("F3", tok[1:-1]))
        elif (tok.startswith("**") and tok.endswith("**")) or (
            tok.startswith("__") and tok.endswith("__")
        ):
            spans.append(_StyledSpan("F2", tok[2:-2]))
        elif tok.startswith("*") and tok.endswith("*") and len(tok) >= 3:
            spans.append(_StyledSpan("F4", tok[1:-1]))
        elif tok.startswith("["):
            m_link = re.match(r"^\[([^\]]+)\]\(([^)]+)\)$", tok)
            if m_link:
                label, url = m_link.group(1), m_link.group(2)
                if url and url != label:
                    spans.append(_StyledSpan("F2", label))
                    spans.append(_StyledSpan(base_font, f" ({url})"))
                else:
                    spans.append(_StyledSpan("F2", label))
            else:
                spans.append(_StyledSpan(base_font, tok))
        else:
            spans.append(_StyledSpan(base_font, tok))
        pos = match.end()
    if pos < len(text):
        spans.append(_StyledSpan(base_font, text[pos:]))
    return spans or [_StyledSpan(base_font, "")]


def _wrap_styled_spans(
    spans: list[_StyledSpan],
    font_size: float,
    max_width: float,
) -> list[list[_StyledSpan]]:
    """Word-wrap styled spans into PDF lines strictly within ``max_width`` points."""
    # Split spans into atomic word/space tokens keeping font style
    words: list[_StyledSpan] = []
    for sp in spans:
        parts = re.split(r"(\s+)", sp.text)
        for part in parts:
            if not part:
                continue
            words.append(_StyledSpan(sp.font, " " if part.isspace() else part))

    lines: list[list[_StyledSpan]] = []
    cur_line: list[_StyledSpan] = []
    cur_w = 0.0

    def _flush() -> None:
        nonlocal cur_line, cur_w
        # Trim trailing whitespace spans
        while cur_line and cur_line[-1].text == " ":
            cur_line.pop()
        if cur_line:
            # Merge adjacent spans sharing the same font
            merged: list[_StyledSpan] = []
            for item in cur_line:
                if merged and merged[-1].font == item.font:
                    merged[-1] = _StyledSpan(item.font, merged[-1].text + item.text)
                else:
                    merged.append(item)
            lines.append(merged)
        cur_line = []
        cur_w = 0.0

    for tok in words:
        if tok.text == " " and not cur_line:
            continue
        tok_size = font_size * (0.93 if tok.font == "F3" else 1.0)
        tok_w = _measure_text(tok.text, tok.font, tok_size)

        if cur_w + tok_w <= max_width or not cur_line:
            if tok_w > max_width and not cur_line:
                # Hard-break an overlong single token (e.g., long URL or identifier)
                chunk = ""
                for ch in tok.text:
                    if chunk and _measure_text(chunk + ch, tok.font, tok_size) > max_width:
                        cur_line.append(_StyledSpan(tok.font, chunk))
                        _flush()
                        chunk = ch
                    else:
                        chunk += ch
                if chunk:
                    cur_line.append(_StyledSpan(tok.font, chunk))
                    cur_w = _measure_text(chunk, tok.font, tok_size)
            else:
                cur_line.append(tok)
                cur_w += tok_w
        else:
            _flush()
            if tok.text != " ":
                if tok_w > max_width:
                    chunk = ""
                    for ch in tok.text:
                        if chunk and _measure_text(chunk + ch, tok.font, tok_size) > max_width:
                            cur_line.append(_StyledSpan(tok.font, chunk))
                            _flush()
                            chunk = ch
                        else:
                            chunk += ch
                    if chunk:
                        cur_line.append(_StyledSpan(tok.font, chunk))
                        cur_w = _measure_text(chunk, tok.font, tok_size)
                else:
                    cur_line.append(tok)
                    cur_w = tok_w

    _flush()
    return lines or [[_StyledSpan("F1", "")]]


def _wrap_monospace_line(line: str, font_size: float, max_width: float) -> list[str]:
    """Wrap a single monospace code line cleanly to fit inside a code box."""
    expanded = line.expandtabs(4)
    if not expanded:
        return [""]
    char_w = 0.60 * font_size
    max_chars = max(12, int(max_width / max(char_w, 1.0)))
    if len(expanded) <= max_chars:
        return [expanded]
    out: list[str] = []
    remaining = expanded
    while len(remaining) > max_chars:
        split_at = remaining.rfind(" ", 0, max_chars + 1)
        if split_at < max_chars // 3:
            split_at = max_chars
        out.append(remaining[:split_at].rstrip())
        remaining = remaining[split_at:].lstrip() if split_at < len(remaining) and remaining[split_at] == " " else remaining[split_at:]
    if remaining:
        out.append(remaining)
    return out


# ---------------------------------------------------------------------------
# Pure-Python PDF 1.4 Layout Engine & Writer
# ---------------------------------------------------------------------------


def _rgb_fill(color: tuple[float, float, float]) -> str:
    return f"{color[0]:.3f} {color[1]:.3f} {color[2]:.3f} rg"


def _rgb_stroke(color: tuple[float, float, float]) -> str:
    return f"{color[0]:.3f} {color[1]:.3f} {color[2]:.3f} RG"


class _MaplePDFBuilder:
    """Zero-dependency PDF 1.4 document builder with Standard Gaussian visual styling."""

    def __init__(self, *, title: str, subtitle: str = "") -> None:
        self.title = title.strip() or "Maple Document"
        self.subtitle = subtitle.strip()
        self._pages: list[list[str]] = []
        self._cursor_y: float = _TOP_START_Y
        self._start_new_page()
        self._render_document_header()

    def _start_new_page(self) -> None:
        cmds: list[str] = []
        # Subtle top Standard Gaussian 3-color brand stripe bar (full width, 5pt high)
        stripe_h = 5.0
        stripe_y = _PAGE_H - stripe_h
        seg_w = _PAGE_W / 3.0
        for idx, color in enumerate((_SG_BLUE, _SG_PEACH, _SG_PINK)):
            x0 = idx * seg_w
            cmds.append(f"{_rgb_fill(color)} {x0:.2f} {stripe_y:.2f} {seg_w + 0.5:.2f} {stripe_h:.2f} re f")
        self._pages.append(cmds)
        self._cursor_y = _TOP_START_Y

    @property
    def _cmds(self) -> list[str]:
        return self._pages[-1]

    def _ensure_space(self, needed_pt: float) -> None:
        if self._cursor_y - needed_pt < _BOTTOM_GUARD_Y:
            self._start_new_page()

    def _draw_styled_line(
        self,
        spans: list[_StyledSpan],
        x: float,
        y: float,
        font_size: float,
        color: tuple[float, float, float],
    ) -> None:
        cur_x = x
        self._cmds.append(_rgb_fill(color))
        for sp in spans:
            if not sp.text:
                continue
            sp_size = font_size * (0.93 if sp.font == "F3" else 1.0)
            self._cmds.append(
                f"BT /{sp.font} {sp_size:.2f} Tf 1 0 0 1 {cur_x:.2f} {y:.2f} Tm {_pdf_literal(sp.text)} Tj ET"
            )
            cur_x += _measure_text(sp.text, sp.font, sp_size)

    def _draw_plain_text(
        self,
        text: str,
        x: float,
        y: float,
        font: str,
        font_size: float,
        color: tuple[float, float, float],
    ) -> None:
        self._cmds.append(
            f"{_rgb_fill(color)} BT /{font} {font_size:.2f} Tf 1 0 0 1 {x:.2f} {y:.2f} Tm "
            f"{_pdf_literal(text)} Tj ET"
        )

    def _draw_rule(
        self,
        x0: float,
        x1: float,
        y: float,
        color: tuple[float, float, float],
        width: float = 0.6,
    ) -> None:
        self._cmds.append(
            f"q {_rgb_stroke(color)} {width:.2f} w {x0:.2f} {y:.2f} m {x1:.2f} {y:.2f} l S Q"
        )

    def _render_document_header(self) -> None:
        # Title (20pt Bold)
        title_lines = _wrap_styled_spans([_StyledSpan("F2", self.title)], 20.0, _CONTENT_W)
        for line in title_lines:
            self._ensure_space(26.0)
            self._draw_styled_line(line, _MARGIN_X, self._cursor_y, 20.0, _COLOR_INK)
            self._cursor_y -= 25.0

        # Muted subtitle (10.5pt)
        if self.subtitle:
            self._cursor_y -= 1.0
            sub_lines = _wrap_styled_spans([_StyledSpan("F1", self.subtitle)], 10.5, _CONTENT_W)
            for line in sub_lines:
                self._ensure_space(16.0)
                self._draw_styled_line(line, _MARGIN_X, self._cursor_y, 10.5, _COLOR_MUTED)
                self._cursor_y -= 15.0

        # Clean header divider with SG blue lead accent
        self._cursor_y -= 4.0
        self._draw_rule(_MARGIN_X, _PAGE_W - _MARGIN_X, self._cursor_y, _COLOR_RULE, width=0.75)
        self._draw_rule(_MARGIN_X, _MARGIN_X + 72.0, self._cursor_y, _SG_BLUE, width=1.8)
        self._cursor_y -= 18.0

    def render_markdown(self, markdown_content: str) -> None:
        """Parse and render Markdown blocks onto one or more US Letter PDF pages."""
        lines = markdown_content.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        n = len(lines)
        i = 0

        while i < n:
            raw_line = lines[i]
            stripped = raw_line.strip()

            if not stripped:
                i += 1
                continue

            # 1. Fenced code block (``` or ~~~)
            if stripped.startswith("```") or stripped.startswith("~~~"):
                fence = stripped[:3]
                lang = stripped[3:].strip()
                i += 1
                code_lines: list[str] = []
                while i < n and not lines[i].strip().startswith(fence):
                    code_lines.append(lines[i])
                    i += 1
                if i < n:
                    i += 1
                self._add_code_block(code_lines, lang=lang)
                continue

            # 2. Horizontal rule
            if re.match(r"^(?:---+|\*\*\*+|___+)\s*$", stripped):
                self._ensure_space(18.0)
                self._cursor_y -= 6.0
                self._draw_rule(_MARGIN_X, _PAGE_W - _MARGIN_X, self._cursor_y, _COLOR_RULE, width=0.7)
                self._cursor_y -= 12.0
                i += 1
                continue

            # 3. Headings (# / ## / ### / ####)
            m_head = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", stripped)
            if m_head:
                level = len(m_head.group(1))
                self._add_heading(m_head.group(2), level=level)
                i += 1
                continue

            # 4. Blockquote (> ...)
            if stripped.startswith(">"):
                quote_lines: list[str] = []
                while i < n and lines[i].strip().startswith(">"):
                    quote_lines.append(re.sub(r"^\s*>\s?", "", lines[i]))
                    i += 1
                self._add_blockquote(" ".join(ln.strip() for ln in quote_lines if ln.strip()))
                continue

            # 5. Pipe table
            if "|" in stripped and i + 1 < n and re.match(r"^\|?[\s:|-]+\|[\s:|-]*$", lines[i + 1].strip()):
                table_lines: list[str] = [stripped]
                i += 2  # skip separator row
                while i < n and "|" in lines[i].strip() and lines[i].strip():
                    table_lines.append(lines[i].strip())
                    i += 1
                self._add_table(table_lines)
                continue

            # 6. Bullet list item
            m_bullet = re.match(r"^(\s*)([-*+])\s+(.+)$", raw_line)
            if m_bullet:
                indent_level = min(3, len(m_bullet.group(1).expandtabs(2)) // 2)
                item_text = m_bullet.group(3).strip()
                i += 1
                while (
                    i < n
                    and lines[i].strip()
                    and not re.match(r"^\s*([-*+]|\d+[.)])\s+", lines[i])
                    and not lines[i].strip().startswith(("#", "```", "~~~", ">"))
                ):
                    item_text += " " + lines[i].strip()
                    i += 1
                self._add_list_item(item_text, marker="\u2022", indent_level=indent_level, is_numbered=False)
                continue

            # 7. Numbered list item
            m_num = re.match(r"^(\s*)(\d+)[.)]\s+(.+)$", raw_line)
            if m_num:
                indent_level = min(3, len(m_num.group(1).expandtabs(2)) // 2)
                marker = f"{m_num.group(2)}."
                item_text = m_num.group(3).strip()
                i += 1
                while (
                    i < n
                    and lines[i].strip()
                    and not re.match(r"^\s*([-*+]|\d+[.)])\s+", lines[i])
                    and not lines[i].strip().startswith(("#", "```", "~~~", ">"))
                ):
                    item_text += " " + lines[i].strip()
                    i += 1
                self._add_list_item(item_text, marker=marker, indent_level=indent_level, is_numbered=True)
                continue

            # 8. Regular paragraph
            para_parts: list[str] = [stripped]
            i += 1
            while i < n:
                nxt = lines[i]
                nxt_s = nxt.strip()
                if (
                    not nxt_s
                    or nxt_s.startswith(("#", "```", "~~~", ">"))
                    or re.match(r"^(?:---+|\*\*\*+|___+)\s*$", nxt_s)
                    or re.match(r"^\s*([-*+]|\d+[.)])\s+", nxt)
                ):
                    break
                para_parts.append(nxt_s)
                i += 1
            self._add_paragraph(" ".join(para_parts))

    def _add_heading(self, text: str, *, level: int) -> None:
        if level == 1:
            font_size, leading, top_pad, bot_pad = 15.5, 20.0, 14.0, 6.0
        elif level == 2:
            font_size, leading, top_pad, bot_pad = 13.0, 17.5, 11.0, 5.0
        else:
            font_size, leading, top_pad, bot_pad = 11.0, 15.0, 8.0, 4.0

        wrapped = _wrap_styled_spans(_parse_inline_spans(text, base_font="F2"), font_size, _CONTENT_W)
        # Keep heading together with at least 2 lines of following body text (orphan protection)
        needed = top_pad + len(wrapped) * leading + bot_pad + 26.0
        self._ensure_space(needed)

        if self._cursor_y < _TOP_START_Y - 1.0:
            self._cursor_y -= top_pad

        for line in wrapped:
            self._draw_styled_line(line, _MARGIN_X, self._cursor_y, font_size, _COLOR_INK)
            self._cursor_y -= leading

        if level == 1:
            self._draw_rule(_MARGIN_X, _PAGE_W - _MARGIN_X, self._cursor_y + 4.0, _COLOR_RULE, width=0.5)
        self._cursor_y -= bot_pad

    def _add_paragraph(self, text: str) -> None:
        font_size, leading = 10.5, 15.0
        wrapped = _wrap_styled_spans(_parse_inline_spans(text, base_font="F1"), font_size, _CONTENT_W)
        for line in wrapped:
            self._ensure_space(leading)
            self._draw_styled_line(line, _MARGIN_X, self._cursor_y, font_size, _COLOR_BODY)
            self._cursor_y -= leading
        self._cursor_y -= 6.0

    def _add_list_item(
        self,
        text: str,
        *,
        marker: str,
        indent_level: int,
        is_numbered: bool,
    ) -> None:
        font_size, leading = 10.5, 15.0
        base_x = _MARGIN_X + 10.0 + indent_level * 14.0
        marker_w = max(14.0, _measure_text(marker + " ", "F2", font_size) + 2.0) if is_numbered else 12.0
        text_x = base_x + marker_w
        avail_w = max(120.0, (_PAGE_W - _MARGIN_X) - text_x)

        wrapped = _wrap_styled_spans(_parse_inline_spans(text, base_font="F1"), font_size, avail_w)
        for idx, line in enumerate(wrapped):
            self._ensure_space(leading)
            if idx == 0:
                marker_color = _COLOR_INK if is_numbered else _SG_BLUE
                marker_font = "F2" if is_numbered else "F2"
                self._draw_plain_text(marker, base_x, self._cursor_y, marker_font, font_size, marker_color)
            self._draw_styled_line(line, text_x, self._cursor_y, font_size, _COLOR_BODY)
            self._cursor_y -= leading
        self._cursor_y -= 3.0

    def _add_blockquote(self, text: str) -> None:
        font_size, leading = 10.0, 14.5
        pad_x = 12.0
        avail_w = _CONTENT_W - pad_x - 8.0
        wrapped = _wrap_styled_spans(_parse_inline_spans(text, base_font="F4"), font_size, avail_w)
        box_h = len(wrapped) * leading + 10.0
        self._ensure_space(min(box_h + 6.0, 120.0))

        # Render line by line so multi-page blockquotes paginate cleanly
        y_top = self._cursor_y + 9.0
        chunk_start_y = y_top
        for line in wrapped:
            if self._cursor_y - leading < _BOTTOM_GUARD_Y:
                # Close bar on previous page
                bar_bottom = self._cursor_y + 5.0
                self._cmds.append(
                    f"{_rgb_fill(_SG_BLUE)} {_MARGIN_X:.2f} {bar_bottom:.2f} 2.50 {max(4.0, chunk_start_y - bar_bottom):.2f} re f"
                )
                self._start_new_page()
                chunk_start_y = self._cursor_y + 9.0
            # Light background tint behind each line
            self._cmds.append(
                f"{_rgb_fill(_COLOR_QUOTE_BG)} {_MARGIN_X + 2.5:.2f} {self._cursor_y - 3.5:.2f} "
                f"{_CONTENT_W - 2.5:.2f} {leading:.2f} re f"
            )
            self._draw_styled_line(line, _MARGIN_X + pad_x, self._cursor_y, font_size, _COLOR_MUTED)
            self._cursor_y -= leading

        bar_bottom = self._cursor_y + 8.0
        self._cmds.append(
            f"{_rgb_fill(_SG_BLUE)} {_MARGIN_X:.2f} {bar_bottom:.2f} 2.50 {max(6.0, chunk_start_y - bar_bottom):.2f} re f"
        )
        self._cursor_y -= 8.0

    def _add_code_block(self, raw_lines: list[str], *, lang: str = "") -> None:
        font_size = 8.8
        leading = 12.2
        pad_x = 10.0
        pad_y = 7.0
        inner_w = _CONTENT_W - 2.0 * pad_x

        wrapped_lines: list[str] = []
        for rl in raw_lines:
            wrapped_lines.extend(_wrap_monospace_line(rl, font_size, inner_w))
        if not wrapped_lines:
            wrapped_lines = [""]

        # Split across pages cleanly if a code block is taller than remaining vertical space
        idx = 0
        first_chunk = True
        while idx < len(wrapped_lines):
            header_h = 12.0 if (first_chunk and lang) else 0.0
            avail_h = self._cursor_y - _BOTTOM_GUARD_Y - 2.0 * pad_y - header_h
            max_fit = int(avail_h // leading)
            if max_fit < 2:
                self._start_new_page()
                avail_h = self._cursor_y - _BOTTOM_GUARD_Y - 2.0 * pad_y - header_h
                max_fit = max(2, int(avail_h // leading))

            chunk = wrapped_lines[idx : idx + max_fit]
            idx += len(chunk)

            box_h = len(chunk) * leading + 2.0 * pad_y + header_h
            box_top = self._cursor_y + 6.0
            box_bottom = box_top - box_h

            # Fill + crisp border
            self._cmds.append(
                f"q {_rgb_fill(_COLOR_CODE_BG)} {_rgb_stroke(_COLOR_CODE_BORDER)} 0.60 w "
                f"{_MARGIN_X:.2f} {box_bottom:.2f} {_CONTENT_W:.2f} {box_h:.2f} re B Q"
            )
            # Subtle left accent bar on code block
            self._cmds.append(
                f"{_rgb_fill(_SG_BLUE)} {_MARGIN_X:.2f} {box_bottom:.2f} 2.00 {box_h:.2f} re f"
            )

            text_y = box_top - pad_y - 8.0
            if first_chunk and lang:
                self._draw_plain_text(lang.lower(), _MARGIN_X + pad_x, text_y, "F2", 7.5, _COLOR_MUTED)
                text_y -= header_h

            for code_ln in chunk:
                if code_ln:
                    self._draw_plain_text(
                        code_ln,
                        _MARGIN_X + pad_x,
                        text_y,
                        "F3",
                        font_size,
                        _COLOR_CODE_TEXT,
                    )
                text_y -= leading

            self._cursor_y = box_bottom - 10.0
            first_chunk = False

    def _add_table(self, raw_rows: list[str]) -> None:
        parsed_rows: list[list[str]] = []
        for r in raw_rows:
            cells = [c.strip() for c in r.strip("|").split("|")]
            parsed_rows.append(cells)
        if not parsed_rows:
            return
        num_cols = max(len(r) for r in parsed_rows)
        if num_cols <= 0:
            return
        col_w = _CONTENT_W / float(num_cols)
        font_size, leading = 9.2, 13.5

        for row_idx, cells in enumerate(parsed_rows):
            padded = cells + [""] * (num_cols - len(cells))
            is_header = row_idx == 0
            base_font = "F2" if is_header else "F1"
            col_lines = [
                _wrap_styled_spans(_parse_inline_spans(c, base_font=base_font), font_size, max(30.0, col_w - 8.0))
                for c in padded
            ]
            max_lines = max(len(cl) for cl in col_lines)
            row_h = max_lines * leading + 6.0
            self._ensure_space(row_h + 4.0)

            row_top = self._cursor_y + 9.0
            row_bottom = row_top - row_h
            if is_header:
                self._cmds.append(
                    f"{_rgb_fill(_COLOR_CODE_BG)} {_MARGIN_X:.2f} {row_bottom:.2f} {_CONTENT_W:.2f} {row_h:.2f} re f"
                )
            for c_idx, lines_in_cell in enumerate(col_lines):
                cx = _MARGIN_X + c_idx * col_w + 4.0
                cy = self._cursor_y
                for ln in lines_in_cell:
                    self._draw_styled_line(ln, cx, cy, font_size, _COLOR_INK if is_header else _COLOR_BODY)
                    cy -= leading
            self._draw_rule(_MARGIN_X, _PAGE_W - _MARGIN_X, row_bottom, _COLOR_RULE, width=0.5)
            self._cursor_y = row_bottom - 9.0
        self._cursor_y -= 4.0

    def build_bytes(self) -> tuple[bytes, int]:
        """Finalize footers across all pages and serialize a valid PDF 1.4 byte stream."""
        total_pages = len(self._pages)
        footer_left = "Standard Gaussian \u00b7 Maple"
        for page_num, cmds in enumerate(self._pages, start=1):
            cmds.append(
                f"q {_rgb_stroke(_COLOR_RULE)} 0.50 w "
                f"{_MARGIN_X:.2f} {_FOOTER_RULE_Y:.2f} m {_PAGE_W - _MARGIN_X:.2f} {_FOOTER_RULE_Y:.2f} l S Q"
            )
            cmds.append(
                f"{_rgb_fill(_COLOR_MUTED)} BT /F1 8.50 Tf 1 0 0 1 {_MARGIN_X:.2f} {_FOOTER_TEXT_Y:.2f} Tm "
                f"{_pdf_literal(footer_left)} Tj ET"
            )
            page_label = f"Page {page_num} of {total_pages}"
            label_w = _measure_text(page_label, "F1", 8.5)
            right_x = max(_MARGIN_X + 120.0, _PAGE_W - _MARGIN_X - label_w)
            cmds.append(
                f"{_rgb_fill(_COLOR_MUTED)} BT /F1 8.50 Tf 1 0 0 1 {right_x:.2f} {_FOOTER_TEXT_Y:.2f} Tm "
                f"{_pdf_literal(page_label)} Tj ET"
            )

        # Assign PDF object numbers deterministically
        # 1 = Catalog, 2 = Pages
        # 3 .. 2+N = Page dicts
        # 3+N .. 2+2N = Page content streams
        # 3+2N .. 6+2N = Fonts F1..F4
        # 7+2N = Info dict
        n = total_pages
        first_page_id = 3
        first_stream_id = 3 + n
        f1_id = 3 + 2 * n
        f2_id = f1_id + 1
        f3_id = f1_id + 2
        f4_id = f1_id + 3
        info_id = f1_id + 4

        objects: dict[int, bytes] = {}
        kids_ref = " ".join(f"{first_page_id + idx} 0 R" for idx in range(n))
        objects[1] = b"<< /Type /Catalog /Pages 2 0 R >>"
        objects[2] = f"<< /Type /Pages /Kids [{kids_ref}] /Count {n} >>".encode("ascii")

        font_res = (
            f"<< /F1 {f1_id} 0 R /F2 {f2_id} 0 R /F3 {f3_id} 0 R /F4 {f4_id} 0 R >>"
        )
        for idx, cmds in enumerate(self._pages):
            page_id = first_page_id + idx
            stream_id = first_stream_id + idx
            stream_bytes = ("\n".join(cmds) + "\n").encode("ascii")
            objects[page_id] = (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {_PAGE_W:.0f} {_PAGE_H:.0f}] "
                f"/Resources << /Font {font_res} >> /Contents {stream_id} 0 R >>"
            ).encode("ascii")
            objects[stream_id] = (
                f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
                + stream_bytes
                + b"endstream"
            )

        objects[f1_id] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
        objects[f2_id] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
        objects[f3_id] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>"
        objects[f4_id] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Oblique /Encoding /WinAnsiEncoding >>"
        objects[info_id] = (
            f"<< /Title {_pdf_literal(self.title)} "
            f"/Creator (Standard Gaussian Maple) "
            f"/Producer (Standard Gaussian Maple PDF 1.4 Writer) >>"
        ).encode("ascii")

        buf = bytearray()
        buf.extend(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")

        offsets: dict[int, int] = {}
        max_id = info_id
        for obj_id in range(1, max_id + 1):
            offsets[obj_id] = len(buf)
            buf.extend(f"{obj_id} 0 obj\n".encode("ascii"))
            buf.extend(objects[obj_id])
            buf.extend(b"\nendobj\n")

        xref_offset = len(buf)
        buf.extend(f"xref\n0 {max_id + 1}\n".encode("ascii"))
        buf.extend(b"0000000000 65535 f \n")
        for obj_id in range(1, max_id + 1):
            buf.extend(f"{offsets[obj_id]:010d} 00000 n \n".encode("ascii"))

        buf.extend(
            (
                f"trailer\n<< /Size {max_id + 1} /Root 1 0 R /Info {info_id} 0 R >>\n"
                f"startxref\n{xref_offset}\n%%EOF\n"
            ).encode("ascii")
        )
        return bytes(buf), total_pages


# ---------------------------------------------------------------------------
# Public Tier-0 Export Functions & ToolSpec Builder
# ---------------------------------------------------------------------------


def create_pdf(
    filename: str,
    title: str,
    markdown_content: str,
    subtitle: str = "",
    *,
    output_root: Path | None = None,
) -> dict[str, Any]:
    """Render Markdown content into a styled PDF 1.4 file strictly inside ``output_root``."""
    target = _resolve_confined_output(
        output_root,
        filename,
        default_ext=".pdf",
        force_ext=True,
    )
    builder = _MaplePDFBuilder(title=str(title), subtitle=str(subtitle or ""))
    builder.render_markdown(str(markdown_content or ""))
    pdf_bytes, num_pages = builder.build_bytes()
    _atomic_write_bytes(target, pdf_bytes)
    return {
        "ok": True,
        "path": str(target),
        "display_path": _format_display_path(target),
        "file_url": target.as_uri(),
        "pages": num_pages,
        "bytes": len(pdf_bytes),
    }


def save_file(
    filename: str,
    content: str,
    *,
    output_root: Path | None = None,
) -> dict[str, Any]:
    """Atomically write UTF-8 text/Markdown/JSON/CSV/HTML strictly inside ``output_root``."""
    if not isinstance(content, str):
        raise ValueError(f"content must be a string, got {type(content).__name__}.")
    payload = content.encode("utf-8")
    if len(payload) > _MAX_SAVE_BYTES:
        raise ValueError(
            f"content size ({len(payload)} bytes) exceeds safety cap ({_MAX_SAVE_BYTES} bytes)."
        )
    target = _resolve_confined_output(
        output_root,
        filename,
        default_ext=".txt",
        force_ext=False,
    )
    _atomic_write_bytes(target, payload)
    return {
        "ok": True,
        "path": str(target),
        "display_path": _format_display_path(target),
        "file_url": target.as_uri(),
        "bytes": len(payload),
    }


def build_export_tool_specs(output_root: Path | None = None) -> list[ToolSpec]:
    """Build Tier-0 auto-allowed ``ToolSpec`` entries for ``create_pdf`` and ``save_file``.

    Tagged with ``read_only=True`` and ``source="tier0_export"`` so both ``ToolPolicy``
    (including ``allow_mutations=False``) and ``permissions.PermissionManager`` recognize
    them as Tier-0 safe exports confined strictly to ``~/Downloads/Maple``.
    """
    from sg_infer.harness.tools import ToolSpec

    resolved_root = (
        Path(output_root).expanduser().resolve() if output_root is not None else None
    )

    def _handle_create_pdf(args: dict[str, Any]) -> dict[str, Any]:
        return create_pdf(
            filename=str(args["filename"]),
            title=str(args["title"]),
            markdown_content=str(args["markdown_content"]),
            subtitle=str(args.get("subtitle", "") or ""),
            output_root=resolved_root,
        )

    def _handle_save_file(args: dict[str, Any]) -> dict[str, Any]:
        return save_file(
            filename=str(args["filename"]),
            content=str(args["content"]),
            output_root=resolved_root,
        )

    return [
        ToolSpec(
            name="create_pdf",
            description=(
                "Create a cleanly formatted PDF document from Markdown inside ~/Downloads/Maple "
                "(Standard Gaussian layout, headings, lists, code blocks, multi-page pagination)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "filename": {
                        "type": "string",
                        "description": "Output PDF filename (e.g. 'summary.pdf'); confined to ~/Downloads/Maple.",
                    },
                    "markdown_content": {
                        "type": "string",
                        "description": "Markdown body text supporting headings, bullets, numbered lists, and code blocks.",
                    },
                    "subtitle": {
                        "type": "string",
                        "description": "Optional muted subtitle displayed below the title.",
                    },
                    "title": {
                        "type": "string",
                        "description": "Document title displayed prominently at the top of page 1.",
                    },
                },
                "required": ["filename", "markdown_content", "title"],
            },
            handler=_handle_create_pdf,
            read_only=True,
            source="tier0_export",
        ),
        ToolSpec(
            name="save_file",
            description=(
                "Save a UTF-8 text, Markdown, JSON, CSV, or HTML file safely inside ~/Downloads/Maple."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "description": "Full UTF-8 file contents to write.",
                    },
                    "filename": {
                        "type": "string",
                        "description": "Plain filename (e.g. 'notes.md', 'data.json', 'report.csv'); confined to ~/Downloads/Maple.",
                    },
                },
                "required": ["content", "filename"],
            },
            handler=_handle_save_file,
            read_only=True,
            source="tier0_export",
        ),
    ]


__all__ = [
    "DEFAULT_MAPLE_DOWNLOADS_DIR",
    "_resolve_confined_output",
    "build_export_tool_specs",
    "create_pdf",
    "save_file",
]
