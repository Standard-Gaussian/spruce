"""Standard Gaussian terminal UI primitives — exact StripeIntro artwork, colors & clean streaming."""

from __future__ import annotations

import math
import re
import sys
import threading
import time
from collections.abc import Callable
from typing import Any, Literal, TextIO
from urllib.parse import urlparse

# Exact Standard Gaussian website palette (app/stripe-artwork.json)
STRIPE_PALETTE: dict[str, tuple[int, int, int]] = {
    "blue": (0, 164, 255),      # #00a4ff
    "cyan": (0, 245, 255),      # #00f5ff
    "green": (0, 255, 77),      # #00ff4d
    "yellow": (255, 232, 0),    # #ffe800
    "magenta": (255, 0, 224),   # #ff00e0
    "peach": (255, 181, 128),   # #ffb580
    "pink": (255, 159, 205),    # #ff9fcd
    "white": (255, 255, 255),   # #ffffff
}

_COLOR_KEYS: tuple[str, ...] = tuple(k for k in STRIPE_PALETTE if k != "white")
_ALTERNATE: dict[str, tuple[int, int, int]] = {
    "blue": STRIPE_PALETTE["magenta"],
    "magenta": STRIPE_PALETTE["blue"],
    "green": STRIPE_PALETTE["peach"],
    "peach": STRIPE_PALETTE["cyan"],
    "cyan": STRIPE_PALETTE["pink"],
    "pink": STRIPE_PALETTE["yellow"],
    "yellow": STRIPE_PALETTE["green"],
    "white": STRIPE_PALETTE["white"],
}

# Exact stripe sequence from website/app/stripe-artwork.json
STRIPE_ARTWORK: tuple[str, ...] = (
    "blue", "yellow", "blue", "yellow", "blue", "cyan", "blue", "yellow",
    "blue", "cyan", "blue", "yellow", "blue", "yellow", "blue", "yellow",
    "blue", "cyan", "blue", "yellow", "blue", "green", "blue", "yellow",
    "blue", "cyan", "white", "white", "blue", "yellow", "blue", "cyan",
    "blue", "cyan", "blue", "yellow", "cyan", "blue", "cyan", "green",
    "cyan", "yellow", "white", "white", "cyan", "blue", "cyan", "green",
    "cyan", "green", "cyan", "white", "white", "cyan", "green", "blue",
    "yellow", "cyan", "white", "white", "green", "cyan", "green", "cyan",
    "white", "white", "green", "cyan", "white", "white", "green", "cyan",
    "green", "white", "white", "green", "magenta", "white", "white", "green",
    "cyan", "white", "white", "green", "white", "white", "green", "magenta",
    "white", "white", "green", "white", "white", "green", "white", "white",
    "green", "white", "white", "green", "magenta", "white", "white", "magenta",
    "white", "white", "magenta", "white", "white", "magenta", "white", "white",
    "green", "magenta", "white", "white", "magenta", "white", "white", "peach",
    "magenta", "white", "white", "green", "magenta", "white", "white", "magenta",
    "peach", "magenta", "white", "white", "peach", "magenta", "white", "white",
    "peach", "magenta", "peach", "magenta", "white", "white", "peach", "yellow",
    "pink", "magenta", "peach", "white", "white", "peach", "magenta", "peach",
    "magenta", "peach", "pink", "peach", "white", "white", "yellow", "peach",
    "magenta", "peach", "pink", "peach", "yellow", "pink", "peach", "pink",
    "peach", "pink", "yellow", "pink", "white", "white", "peach", "pink",
    "yellow", "pink", "magenta", "pink", "yellow", "pink", "peach", "pink",
    "yellow", "pink", "yellow", "pink", "yellow", "pink", "peach", "pink",
    "yellow", "pink", "peach", "pink", "yellow", "pink", "yellow", "pink",
)

INTRO_DURATION_MS = 1140.0

# ANSI 24-bit truecolor tokens (Standard Gaussian palette)
RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
ITALIC = "\033[3m"


def fg_rgb(r: int, g: int, b: int) -> str:
    return f"\033[38;2;{r};{g};{b}m"


SG_BLUE = fg_rgb(0, 164, 255)      # #00a4ff
SG_PEACH = fg_rgb(255, 181, 128)   # #ffb580
SG_PINK = fg_rgb(255, 159, 205)    # #ff9fcd
SG_CYAN = fg_rgb(0, 220, 240)      # #00dcf0
SG_GREEN = fg_rgb(106, 212, 134)   # calm editorial green for diff additions
SG_MUTED = fg_rgb(132, 140, 150)   # #848c96 calm editorial gray (readable on dark & light terminals)
SG_FAINT = fg_rgb(98, 106, 116)
SG_RAIL = fg_rgb(86, 94, 104)


def _blend(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return (
        int(round(a[0] + (b[0] - a[0]) * t)),
        int(round(a[1] + (b[1] - a[1]) * t)),
        int(round(a[2] + (b[2] - a[2]) * t)),
    )


def render_stripe_bar(
    width: int = 56,
    elapsed_ms: float = INTRO_DURATION_MS,
    *,
    intro: bool = False,
    pointer: float | None = None,
    strength: float = 0.0,
    char: str = "┃",
) -> str:
    """Render the exact Standard Gaussian StripeIntro artwork as a 24-bit ANSI line."""
    n = max(6, int(width))
    art_len = len(STRIPE_ARTWORK)
    sigma = max(2.2, min(8.0, n / 6.0))
    parts: list[str] = []
    for cell in range(n):
        pos = (cell + 0.5) / n
        src_idx = int(pos * art_len) % art_len
        name = STRIPE_ARTWORK[src_idx]
        if name == "white":
            parts.append(" ")
            continue
        if intro:
            arrival = 80.0 + pos * 460.0 + ((cell * 47) % 140)
            if elapsed_ms < arrival:
                parts.append(" ")
                continue
            if elapsed_ms < arrival + 300.0:
                c_idx = (_COLOR_KEYS.index(name) + 1 + (cell % 2)) % len(_COLOR_KEYS)
                name = _COLOR_KEYS[c_idx]
        rgb = STRIPE_PALETTE[name]
        if pointer is not None and strength > 0.001:
            dist = cell - pointer
            bell = math.exp(-0.5 * (dist / sigma) ** 2)
            tint = strength * min(1.0, bell * 1.65)
            if tint > 0.01:
                rgb = _blend(rgb, _ALTERNATE[name], tint)
        parts.append(f"{fg_rgb(*rgb)}{char}")
    parts.append(RESET)
    return "".join(parts)


class AnimatedStripeLoader:
    """Non-blocking Standard Gaussian stripe animation while loading model or running tools."""

    def __init__(
        self,
        label: str,
        *,
        width: int = 48,
        intro: bool = False,
        stream: TextIO | None = None,
        prefix: str = "  ",
        label_fn: Callable[[], str] | None = None,
    ) -> None:
        self._label = label
        self._label_fn = label_fn
        self._width = width
        self._intro = intro
        self._stream = stream or sys.stdout
        self._prefix = prefix
        self._stop_ev = threading.Event()
        self._thread: threading.Thread | None = None
        self._is_tty = bool(getattr(self._stream, "isatty", lambda: False)())

    def start(self) -> None:
        if not self._is_tty:
            cur_label = self._label_fn() if self._label_fn is not None else self._label
            self._stream.write(f"{self._prefix}{cur_label}…\n")
            self._stream.flush()
            return
        self._stop_ev.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="sg-stripe-anim")
        self._thread.start()

    def _run(self) -> None:
        t0 = time.perf_counter()
        while not self._stop_ev.is_set():
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if self._intro and elapsed_ms < INTRO_DURATION_MS:
                bar = render_stripe_bar(self._width, elapsed_ms, intro=True)
            else:
                # Smooth Gaussian bell wave sweeping back and forth (matches website pointer wave)
                phase = (elapsed_ms - (INTRO_DURATION_MS if self._intro else 0.0)) / 900.0
                ptr = (0.5 - 0.5 * math.cos(phase * math.pi)) * (self._width - 1)
                bar = render_stripe_bar(
                    self._width,
                    INTRO_DURATION_MS,
                    intro=False,
                    pointer=ptr,
                    strength=0.88,
                )
            cur_label = self._label_fn() if self._label_fn is not None else self._label
            self._stream.write(
                f"\r\033[K{self._prefix}{bar}  {SG_MUTED}{cur_label}{RESET}"
            )
            self._stream.flush()
            self._stop_ev.wait(0.045)

    def stop(self, final_line: str | None = None) -> None:
        self._stop_ev.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)
            self._thread = None
        if self._is_tty:
            self._stream.write("\r\033[K")
            if final_line is not None:
                self._stream.write(final_line)
                if not final_line.endswith("\n"):
                    self._stream.write("\n")
            self._stream.flush()
        elif final_line is not None:
            self._stream.write(final_line)
            if not final_line.endswith("\n"):
                self._stream.write("\n")
            self._stream.flush()


_RE_BOLD = re.compile(r"\*\*(.+?)\*\*")
_RE_CODE = re.compile(r"`([^`\n]+)`")
_RE_BULLET = re.compile(r"^([ \t]*)[*-][ \t]+")
_RE_HEADING = re.compile(r"^#{1,4}[ \t]+(.+)$")
_RE_HR = re.compile(r"^[ \t]*(?:---+|\*\*\*+|___+)[ \t]*$")
_RE_FENCE_OPEN = re.compile(r"^[ \t]*`{3,}([A-Za-z0-9_.+#-]*)[ \t]*(?:\r?\n|$)")
_RE_FENCE_CLOSE = re.compile(r"^[ \t]*`{3,}[ \t]*$")
_RE_SOL_HOLDBACK = re.compile(
    r"^[ \t]*(?:[*-][ \t]*|#{1,4}[ \t]*|\*{1,3}|-{1,3}|_{1,3}|`{1,2}|`{3,}[A-Za-z0-9_.+#-]*[ \t]*)?$"
)

# Optional Pygments support for crisp multi-language syntax highlighting
try:
    from pygments.lexers import get_lexer_by_name as _pygments_get_lexer_by_name
    from pygments.token import Token as _PygmentsToken
    from pygments.util import ClassNotFound as _PygmentsClassNotFound

    _PYGMENTS_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised via fallback tests
    _pygments_get_lexer_by_name = None  # type: ignore[assignment]
    _PygmentsToken = None  # type: ignore[assignment]
    _PygmentsClassNotFound = Exception  # type: ignore[assignment,misc]
    _PYGMENTS_AVAILABLE = False

_PYGMENTS_LEXER_CACHE: dict[str, Any] = {}
_PYGMENTS_LANG_ALIASES: dict[str, str] = {
    "metal": "cpp",
    "objc": "objective-c",
    "objcpp": "objective-c++",
    "sh": "bash",
    "zsh": "bash",
    "shell": "bash",
    "yml": "yaml",
    "py": "python",
    "ts": "typescript",
    "js": "javascript",
    "rs": "rust",
    "c++": "cpp",
    "c#": "csharp",
    "cs": "csharp",
}

# Language keyword & builtin tables for zero-dependency regex fallback highlighting
_COMMON_KEYWORDS: frozenset[str] = frozenset({
    "and", "as", "assert", "async", "await", "break", "case", "catch", "class",
    "const", "continue", "def", "default", "del", "delete", "do", "elif", "else",
    "enum", "except", "export", "extends", "extern", "false", "False", "finally",
    "fn", "for", "from", "func", "function", "global", "go", "goto", "if", "impl",
    "import", "in", "interface", "is", "lambda", "let", "local", "loop", "match",
    "mod", "mut", "new", "nil", "None", "nonlocal", "not", "null", "or", "package",
    "pass", "private", "protected", "pub", "public", "raise", "return", "self",
    "sizeof", "static", "struct", "super", "switch", "template", "then", "this",
    "throw", "trait", "true", "True", "try", "type", "typedef", "typename",
    "typeof", "undefined", "use", "using", "var", "virtual", "void", "volatile",
    "where", "while", "with", "yield",
    # Shell / SQL / Metal keywords
    "echo", "fi", "done", "esac", "unset", "source", "set", "shift", "exit",
    "SELECT", "FROM", "WHERE", "JOIN", "LEFT", "RIGHT", "INNER", "OUTER", "GROUP",
    "ORDER", "BY", "HAVING", "LIMIT", "INSERT", "INTO", "VALUES", "UPDATE", "SET",
    "DELETE", "CREATE", "TABLE", "INDEX", "DROP", "ALTER", "AS", "ON", "AND", "OR", "NOT",
    "kernel", "device", "constant", "thread", "threadgroup",
})

_COMMON_BUILTINS_AND_TYPES: frozenset[str] = frozenset({
    "bool", "bytes", "char", "dict", "double", "enumerate", "float", "half", "int",
    "isinstance", "len", "list", "long", "map", "max", "min", "object", "open",
    "print", "range", "set", "short", "signed", "sorted", "str", "sum", "tuple",
    "uint", "unsigned", "ushort", "zip", "i8", "i16", "i32", "i64", "u8", "u16",
    "u32", "u64", "f32", "f64", "usize", "isize", "string", "number", "boolean",
    "any", "unknown", "never", "Path", "Any", "Optional", "Literal",
})

_HASH_COMMENT_LANGS: frozenset[str] = frozenset({
    "py", "python", "sh", "bash", "zsh", "shell", "yaml", "yml", "toml", "rb", "ruby",
    "perl", "pl", "r", "makefile", "make", "dockerfile", "ini", "conf", "cfg", "",
})
_SLASH_COMMENT_LANGS: frozenset[str] = frozenset({
    "js", "javascript", "ts", "typescript", "jsx", "tsx", "c", "cpp", "c++", "cc", "h",
    "hpp", "objc", "objcpp", "mm", "metal", "rs", "rust", "go", "java", "kt", "kotlin",
    "swift", "cs", "csharp", "php", "jsonc", "dart", "scala", "zig", "",
})
_SQL_COMMENT_LANGS: frozenset[str] = frozenset({"sql", "sqlite", "postgres", "postgresql", "mysql"})

_CODE_TOKEN_RE = re.compile(
    r"""
    (?P<dq>"(?:\\.|[^"\\])*")
    | (?P<sq>'(?:\\.|[^'\\])*')
    | (?P<bt>`(?:\\.|[^`\\])*`)
    | (?P<slash_cmt>//[^\n]*)
    | (?P<hash_cmt>\#[^\n]*)
    | (?P<sql_cmt>--[^\n]*)
    | (?P<decorator>@[A-Za-z_][A-Za-z0-9_.]*)
    | (?P<number>\b(?:0x[0-9a-fA-F]+|\d+(?:\.\d+)?)\b)
    | (?P<ident>\b[A-Za-z_][A-Za-z0-9_]*\b)
    """,
    re.VERBOSE,
)

ThinkMode = Literal["full", "compact", "off"]
PermissionDecision = Literal["allow", "deny", "always"]


def _get_pygments_lexer(norm_lang: str) -> Any | None:
    if not _PYGMENTS_AVAILABLE or not norm_lang or _pygments_get_lexer_by_name is None:
        return None
    alias = _PYGMENTS_LANG_ALIASES.get(norm_lang, norm_lang)
    if alias in _PYGMENTS_LEXER_CACHE:
        return _PYGMENTS_LEXER_CACHE[alias]
    try:
        lexer = _pygments_get_lexer_by_name(alias, stripnl=False, ensurenl=False)
    except _PygmentsClassNotFound:
        lexer = None
    _PYGMENTS_LEXER_CACHE[alias] = lexer
    return lexer


def _pygments_token_style(ttype: Any) -> str:
    tok = _PygmentsToken
    if tok is None:
        return ""
    if ttype in tok.Comment.Preproc:
        return SG_CYAN
    if ttype in tok.Comment:
        return f"{SG_MUTED}{ITALIC}"
    if ttype in tok.Literal.String:
        return SG_PEACH
    if ttype in tok.Literal.Number:
        return SG_PINK
    if ttype in tok.Name.Decorator:
        return SG_PINK
    if ttype in tok.Keyword.Type or ttype in tok.Name.Builtin:
        return SG_CYAN
    if ttype in tok.Keyword or ttype in tok.Operator.Word:
        return SG_BLUE
    if ttype in tok.Name.Function or ttype in tok.Name.Class or ttype in tok.Name.Tag:
        return SG_BLUE
    if ttype in tok.Name.Variable:
        return SG_CYAN
    return ""


def _highlight_code_line_pygments(line: str, norm_lang: str) -> str | None:
    lexer = _get_pygments_lexer(norm_lang)
    if lexer is None:
        return None
    raw_tokens = list(lexer.get_tokens(line + "\n"))
    # Strip the single synthetic trailing newline appended so single-line comments tokenize properly
    for idx in range(len(raw_tokens) - 1, -1, -1):
        ttype, val = raw_tokens[idx]
        if val:
            if val.endswith("\n"):
                raw_tokens[idx] = (ttype, val[:-1])
            break

    out: list[str] = []
    cur_style = ""
    cur_buf: list[str] = []
    for ttype, val in raw_tokens:
        if not val:
            continue
        style = _pygments_token_style(ttype)
        if style == cur_style:
            cur_buf.append(val)
        else:
            if cur_buf:
                chunk = "".join(cur_buf)
                out.append(f"{cur_style}{chunk}{RESET}" if cur_style else chunk)
            cur_style = style
            cur_buf = [val]
    if cur_buf:
        chunk = "".join(cur_buf)
        out.append(f"{cur_style}{chunk}{RESET}" if cur_style else chunk)
    return "".join(out)


def _highlight_code_line_regex(line: str, norm_lang: str) -> str:
    """Zero-dependency regex syntax highlighter fallback using Standard Gaussian palette."""
    use_hash = norm_lang in _HASH_COMMENT_LANGS
    use_slash = norm_lang in _SLASH_COMMENT_LANGS
    use_sql = norm_lang in _SQL_COMMENT_LANGS

    out: list[str] = []
    pos = 0
    for m in _CODE_TOKEN_RE.finditer(line):
        if m.start() > pos:
            out.append(line[pos : m.start()])
        kind = m.lastgroup
        tok = m.group(0)

        if kind in ("dq", "sq", "bt"):
            out.append(f"{SG_PEACH}{tok}{RESET}")
            pos = m.end()
        elif kind == "slash_cmt":
            if use_slash:
                out.append(f"{SG_MUTED}{ITALIC}{tok}{RESET}")
                pos = len(line)
                break
            out.append(tok)
            pos = m.end()
        elif kind == "hash_cmt":
            if use_hash or norm_lang in ("c", "cpp", "c++", "cc", "h", "hpp", "mm", "metal"):
                if norm_lang in ("c", "cpp", "c++", "cc", "h", "hpp", "mm", "metal"):
                    out.append(f"{SG_CYAN}{tok}{RESET}")
                else:
                    out.append(f"{SG_MUTED}{ITALIC}{tok}{RESET}")
                pos = len(line)
                break
            out.append(tok)
            pos = m.end()
        elif kind == "sql_cmt":
            if use_sql:
                out.append(f"{SG_MUTED}{ITALIC}{tok}{RESET}")
                pos = len(line)
                break
            out.append(tok)
            pos = m.end()
        elif kind == "decorator":
            out.append(f"{SG_PINK}{tok}{RESET}")
            pos = m.end()
        elif kind == "number":
            out.append(f"{SG_PINK}{tok}{RESET}")
            pos = m.end()
        elif kind == "ident":
            if tok in _COMMON_KEYWORDS or (use_sql and tok.upper() in _COMMON_KEYWORDS):
                out.append(f"{SG_BLUE}{tok}{RESET}")
            elif tok in _COMMON_BUILTINS_AND_TYPES:
                out.append(f"{SG_CYAN}{tok}{RESET}")
            else:
                out.append(tok)
            pos = m.end()
        else:
            out.append(tok)
            pos = m.end()

    if pos < len(line):
        out.append(line[pos:])
    return "".join(out)


def highlight_code_line(line: str, lang: str = "", *, color: bool = True) -> str:
    """Apply calm Standard Gaussian 24-bit ANSI syntax highlighting to a single line of code.

    Uses Pygments when installed with a zero-dependency regex fallback.
    Palette:
      - keywords & functions: `#00A4FF` (SG_BLUE)
      - strings:              `#FFB580` (SG_PEACH)
      - numbers & decorators: `#FF9FCD` (SG_PINK)
      - builtins & types:     `#00DCF0` (SG_CYAN)
      - comments:             `#848C96` italic (SG_MUTED)
    """
    if not color or not line:
        return line

    norm_lang = lang.strip().lower()
    pyg = _highlight_code_line_pygments(line, norm_lang)
    if pyg is not None:
        return pyg
    return _highlight_code_line_regex(line, norm_lang)


def render_unified_diff(diff_text: str, *, color: bool = True, max_lines: int = 40) -> str:
    """Render a unified diff in calm Standard Gaussian colors with clean truncation."""
    if not diff_text:
        return ""
    raw_lines = diff_text.splitlines()
    remaining = 0
    if max_lines > 0 and len(raw_lines) > max_lines:
        visible = raw_lines[:max_lines]
        remaining = len(raw_lines) - max_lines
    else:
        visible = raw_lines

    lines: list[str] = []
    for raw in visible:
        if not color:
            lines.append(f"  {raw}")
        elif raw.startswith("+++") or raw.startswith("---"):
            lines.append(f"  {BOLD}{SG_MUTED}{raw}{RESET}")
        elif raw.startswith("@@"):
            lines.append(f"  {SG_BLUE}{raw}{RESET}")
        elif raw.startswith("+"):
            lines.append(f"  {SG_GREEN}{raw}{RESET}")
        elif raw.startswith("-"):
            lines.append(f"  {SG_PINK}{raw}{RESET}")
        else:
            lines.append(f"  {SG_MUTED}{raw}{RESET}")

    if remaining > 0:
        trunc = f"… (+{remaining} more lines)"
        lines.append(f"  {SG_FAINT}{trunc}{RESET}" if color else f"  {trunc}")
    return "\n".join(lines)


def render_approval_preview(title: str, body: str, *, color: bool = True) -> str:
    """Render a minimal Standard Gaussian left-rail approval preview (no heavy boxes, zero emojis)."""
    header = f"  {SG_PEACH}▸{RESET} {BOLD}{title}{RESET}" if color else f"  ▸ {title}"
    out: list[str] = [header]
    if body:
        for ln in body.splitlines():
            if color:
                if not ln:
                    out.append(f"  {SG_RAIL}│{RESET}")
                elif "\033[" in ln:
                    out.append(f"  {SG_RAIL}│{RESET} {ln}")
                else:
                    out.append(f"  {SG_RAIL}│{RESET} {SG_MUTED}{ln}{RESET}")
            else:
                out.append(f"  │ {ln}" if ln else "  │")
    return "\n".join(out)


def format_diff_output(diff_text: str, *, color: bool = True) -> str:
    """Format unified diff output cleanly in calm Standard Gaussian colors."""
    if not color or not diff_text:
        return diff_text
    return render_unified_diff(diff_text, color=True, max_lines=0)


def format_terminal_markdown_line(line: str, *, color: bool = True) -> str:
    """Cleanly render a single line of Markdown into calm Standard Gaussian ANSI."""
    if not color:
        return line
    m_head = _RE_HEADING.match(line)
    if m_head:
        return f"{BOLD}{m_head.group(1)}{RESET}"
    m_bul = _RE_BULLET.match(line)
    if m_bul:
        indent = "  " + m_bul.group(1)
        body = line[m_bul.end() :]
        body = _RE_CODE.sub(lambda m: f"{SG_BLUE}{m.group(1)}{RESET}", body)
        body = _RE_BOLD.sub(lambda m: f"{BOLD}{m.group(1)}{RESET}", body)
        return f"{indent}{SG_BLUE}•{RESET} {body}"
    out = _RE_CODE.sub(lambda m: f"{SG_BLUE}{m.group(1)}{RESET}", line)
    out = _RE_BOLD.sub(lambda m: f"{BOLD}{m.group(1)}{RESET}", out)
    return out


def format_tool_summary(name: str, arguments: dict[str, Any] | None) -> str:
    """Format a compact, human-readable tool argument hint."""
    args = arguments or {}
    if name in ("web_search", "search_devdocs") and args.get("query"):
        return f'"{args["query"]}"'
    if name == "web_fetch" and args.get("url"):
        url = str(args["url"])
        host = urlparse(url).netloc or url
        return host
    if name in ("create_pdf", "save_file") and args.get("filename"):
        return str(args["filename"])
    if name == "find_symbol" and args.get("name"):
        return str(args["name"])
    if name == "repo_map":
        focus = args.get("focus_paths")
        if isinstance(focus, list) and focus:
            return ", ".join(str(x) for x in focus[:3])
        return "."
    for key in ("path", "filename", "file", "command", "query", "url", "name"):
        if args.get(key):
            val = " ".join(str(args[key]).splitlines()).strip()
            if len(val) > 56:
                val = val[:53] + "…"
            return val
    return ""


def format_permission_preview(tool_name: str, arguments: dict[str, Any] | None) -> str:
    """Render a concise 1-line preview of a pending file edit or shell command."""
    args = arguments or {}
    if tool_name in ("run_command", "run_shell"):
        cmd = " ; ".join(line.strip() for line in str(args.get("command", "")).splitlines() if line.strip())
        if len(cmd) > 84:
            cmd = cmd[:81] + "…"
        return f"{tool_name}  $ {cmd}"
    if tool_name == "edit_file":
        path = str(args.get("path", "<file>"))
        old_s = str(args.get("target", ""))
        new_s = str(args.get("replacement", ""))
        old_n = old_s.count("\n") + (1 if old_s else 0)
        new_n = new_s.count("\n") + (1 if new_s else 0)
        return f"edit_file  {path}  (-{old_n}L / +{new_n}L)"
    if tool_name == "write_file":
        path = str(args.get("path", "<file>"))
        size = len(str(args.get("content", "")).encode("utf-8"))
        return f"write_file  {path}  ({size} bytes)"
    hint = format_tool_summary(tool_name, args)
    return f"{tool_name}  {hint}" if hint else tool_name


def prompt_tool_permission(
    tool_name: str,
    arguments: dict[str, Any] | None = None,
    *,
    input_fn: Callable[[str], str] | None = None,
    stream: TextIO | None = None,
    color: bool | None = None,
) -> PermissionDecision:
    """Prompt inline cleanly for workspace edit/shell approval (`allow? [y]es / [n]o / [a]lways`)."""
    out_stream = stream or sys.stdout
    use_color = bool(getattr(out_stream, "isatty", lambda: False)()) if color is None else bool(color)
    preview = format_permission_preview(tool_name, arguments)

    if use_color:
        out_stream.write(f"  {SG_PEACH}▸ {preview}{RESET}\n")
        prompt_str = (
            f"  {SG_MUTED}allow? {RESET}"
            f"{BOLD}[y]{RESET}{SG_MUTED}es / {RESET}"
            f"{BOLD}[n]{RESET}{SG_MUTED}o / {RESET}"
            f"{BOLD}[a]{RESET}{SG_MUTED}lways (session): {RESET}"
        )
    else:
        out_stream.write(f"  ▸ {preview}\n")
        prompt_str = "  allow? [y]es / [n]o / [a]lways (session): "
    out_stream.flush()

    reader = input_fn or input
    try:
        raw = str(reader(prompt_str)).strip().lower()
    except (EOFError, KeyboardInterrupt):
        raw = "n"

    if raw in ("y", "yes"):
        return "allow"
    if raw in ("a", "always"):
        if use_color:
            out_stream.write(f"  {SG_PEACH}✓{RESET} {SG_FAINT}allowed for this session{RESET}\n")
        else:
            out_stream.write("  ✓ allowed for this session\n")
        out_stream.flush()
        return "always"

    if use_color:
        out_stream.write(f"  {SG_PINK}×{RESET} {SG_FAINT}denied{RESET}\n")
    else:
        out_stream.write("  × denied\n")
    out_stream.flush()
    return "deny"


class TurnRenderer:
    """Clean 3-phase terminal renderer: thinking (full|compact|off) -> peach tool step -> highlighted answer."""

    def __init__(
        self,
        model_label: str = "Maple",
        *,
        stream: TextIO | None = None,
        animate: bool = True,
        think_mode: ThinkMode = "full",
        force_color: bool | None = None,
    ) -> None:
        self._label = model_label.lower()
        self._stream = stream or sys.stdout
        self._is_tty = bool(getattr(self._stream, "isatty", lambda: False)())
        self._color = self._is_tty if force_color is None else bool(force_color)
        self._animate = bool(animate and self._is_tty)
        self._think_mode: ThinkMode = (
            think_mode if think_mode in ("full", "compact", "off") else "full"
        )

        self._phase: str = "idle"  # idle | thinking | tool | answer
        self._think_at_sol = True
        self._think_started_at: float | None = None
        self._think_char_count: int = 0
        self._think_loader: AnimatedStripeLoader | None = None
        self.captured_thinking: str = ""
        self._answer_line_buf = ""
        self._answer_at_start = False
        self._answer_at_sol = True
        self._answer_in_bold = False
        self._answer_in_code = False
        self._in_code_fence = False
        self._fence_lang = ""
        self._fence_buf = ""
        self._answer_started = False
        self._had_prior_block = False
        self._tool_loader: AnimatedStripeLoader | None = None
        self._active_tool_desc: str = ""

    def _stop_tool_loader(self, *, ok: bool = True) -> None:
        if self._tool_loader is not None:
            mark = f"{SG_PEACH}✓{RESET}" if ok else f"{SG_PINK}×{RESET}"
            self._tool_loader.stop(f"  {mark} {SG_MUTED}{self._active_tool_desc}{RESET}\n")
            self._tool_loader = None
            self._active_tool_desc = ""

    def _close_thinking(self) -> None:
        if self._phase == "thinking":
            if self._think_mode == "compact":
                dt = max(
                    0.0,
                    time.perf_counter() - (self._think_started_at or time.perf_counter()),
                )
                summary = (
                    f"  {SG_FAINT}· thought for {dt:.1f}s{RESET}\n"
                    if self._color
                    else f"  · thought for {dt:.1f}s\n"
                )
                if self._think_loader is not None:
                    self._think_loader.stop(summary)
                    self._think_loader = None
                else:
                    self._stream.write(summary)
                    self._stream.flush()
            else:
                if not self._think_at_sol:
                    self._stream.write(f"{RESET}\n" if self._color else "\n")
                elif self._color:
                    self._stream.write(RESET)
            self._think_at_sol = True
            self._think_started_at = None
            self._think_char_count = 0
            self._phase = "idle"

    def pause_for_prompt(self) -> None:
        """Stop any running animated stripe loader cleanly before displaying an inline prompt."""
        self._close_thinking()
        self._stop_tool_loader(ok=True)
        if self._phase == "answer":
            self._flush_answer_buf(final=True)
            self._stream.write("\n")
            self._phase = "idle"
        self._stream.flush()

    def _emit_code_fence_open(self, lang: str) -> str:
        label = lang or "code"
        if self._color:
            return f"  {SG_RAIL}╭─{RESET} {SG_FAINT}{label}{RESET}\n"
        return f"  ╭─ {label}\n"

    def _emit_code_fence_line(self, code_line: str) -> str:
        if self._color:
            if not code_line:
                return f"  {SG_RAIL}│{RESET}\n"
            highlighted = highlight_code_line(code_line, self._fence_lang, color=True)
            return f"  {SG_RAIL}│{RESET} {highlighted}\n"
        return f"  │ {code_line}\n" if code_line else "  │\n"

    def _emit_code_fence_close(self) -> str:
        if self._color:
            return f"  {SG_RAIL}╰─{RESET}\n"
        return "  ╰─\n"

    def _emit_answer_stream(self, *, flush_all: bool = False) -> None:
        """Stream Markdown incrementally with syntax-highlighted fenced code blocks."""
        out: list[str] = []
        buf = self._answer_line_buf
        while buf or (flush_all and self._in_code_fence and self._fence_buf):
            # Inside a fenced code block: highlight line-by-line cleanly with a subtle vertical rail
            if self._in_code_fence:
                if "\n" in buf:
                    piece, buf = buf.split("\n", 1)
                    full_line = (self._fence_buf + piece).rstrip("\r")
                    self._fence_buf = ""
                    if _RE_FENCE_CLOSE.match(full_line):
                        self._in_code_fence = False
                        self._fence_lang = ""
                        self._answer_at_sol = True
                        out.append(self._emit_code_fence_close())
                    else:
                        out.append(self._emit_code_fence_line(full_line))
                    continue
                self._fence_buf += buf
                buf = ""
                if flush_all and self._fence_buf:
                    full_line = self._fence_buf.rstrip("\r")
                    self._fence_buf = ""
                    if _RE_FENCE_CLOSE.match(full_line):
                        self._in_code_fence = False
                        self._fence_lang = ""
                        self._answer_at_sol = True
                        out.append(self._emit_code_fence_close())
                    else:
                        out.append(self._emit_code_fence_line(full_line))
                break

            # If the answer starts immediately with a fenced code block (even split across 1-char chunks),
            # hold back leading ` / `` so we can place the fence cleanly on its own line.
            if self._answer_at_start:
                if not flush_all and buf in ("`", "``"):
                    break
                if buf.startswith("```"):
                    out.append("\n")
                    self._answer_at_sol = True
                    self._answer_at_start = False
                    continue
                self._answer_at_start = False

            # Handle start-of-line fenced code block / bullet / heading / horizontal rule cleanly
            if self._answer_at_sol:
                if buf.startswith("\n"):
                    out.append("\n")
                    buf = buf[1:]
                    continue
                if not flush_all and len(buf) < 40 and _RE_SOL_HOLDBACK.match(buf):
                    break
                m_fence = _RE_FENCE_OPEN.match(buf)
                if m_fence:
                    if "\n" not in buf and not flush_all:
                        break
                    self._in_code_fence = True
                    self._fence_lang = m_fence.group(1).strip().lower()
                    self._fence_buf = ""
                    out.append(self._emit_code_fence_open(self._fence_lang))
                    buf = buf[m_fence.end() :]
                    self._answer_at_sol = False
                    continue
                if "\n" in buf:
                    line_head, rest = buf.split("\n", 1)
                    if _RE_HR.match(line_head):
                        rule = (
                            f"  {SG_FAINT}{'─' * 40}{RESET}\n"
                            if self._color
                            else f"  {'─' * 40}\n"
                        )
                        out.append(rule)
                        buf = rest
                        continue
                elif flush_all and _RE_HR.match(buf):
                    rule = f"  {SG_FAINT}{'─' * 40}{RESET}" if self._color else f"  {'─' * 40}"
                    out.append(rule)
                    buf = ""
                    self._answer_at_sol = False
                    continue
                m_bul = _RE_BULLET.match(buf)
                if m_bul:
                    indent = "  " + m_bul.group(1)
                    out.append(f"{indent}{SG_BLUE}•{RESET} " if self._color else f"{indent}• ")
                    buf = buf[m_bul.end() :]
                    self._answer_at_sol = False
                    continue
                m_hd = re.match(r"^#{1,4}\s+", buf)
                if m_hd:
                    if self._color:
                        out.append(BOLD)
                        self._answer_in_bold = True
                    buf = buf[m_hd.end() :]
                    self._answer_at_sol = False
                    continue
                self._answer_at_sol = False

            # Hold back single trailing '*' so '**' bold delimiter is never split mid-token
            if not flush_all and buf == "*":
                break
            if buf.startswith("**") and not self._answer_in_code:
                self._answer_in_bold = not self._answer_in_bold
                if self._color:
                    out.append(BOLD if self._answer_in_bold else RESET)
                buf = buf[2:]
                continue
            if buf.startswith("`"):
                self._answer_in_code = not self._answer_in_code
                if self._color:
                    if self._answer_in_code:
                        out.append(SG_BLUE)
                    else:
                        out.append(RESET + (BOLD if self._answer_in_bold else ""))
                buf = buf[1:]
                continue

            ch = buf[0]
            buf = buf[1:]
            if ch == "\n":
                if self._color and (self._answer_in_bold or self._answer_in_code):
                    out.append(RESET)
                self._answer_in_bold = False
                self._answer_in_code = False
                self._answer_at_sol = True
            out.append(ch)

        if flush_all and self._in_code_fence:
            self._in_code_fence = False
            self._fence_lang = ""
            out.append(self._emit_code_fence_close())

        if flush_all and self._color and (self._answer_in_bold or self._answer_in_code):
            out.append(RESET)
            self._answer_in_bold = False
            self._answer_in_code = False
        self._answer_line_buf = buf
        if out:
            self._stream.write("".join(out))
            self._stream.flush()

    def _flush_answer_buf(self, *, final: bool = False) -> None:
        self._emit_answer_stream(flush_all=final)

    def on_thinking(self, delta: str) -> None:
        if not delta or self._think_mode == "off":
            return
        self._stop_tool_loader(ok=True)
        if self._phase == "answer":
            self._flush_answer_buf(final=True)
            self._stream.write("\n\n")
            self._phase = "idle"

        self.captured_thinking += delta
        self._think_char_count += len(delta)

        if self._think_mode == "compact":
            if self._phase != "thinking":
                self._had_prior_block = True
                self._phase = "thinking"
                t_start = time.perf_counter()
                self._think_started_at = t_start
                if self._animate:
                    def _compact_label() -> str:
                        dt = max(0.0, time.perf_counter() - t_start)
                        est_toks = max(1, self._think_char_count // 4)
                        return f"thinking ({dt:.1f}s · ~{est_toks} tok)"

                    self._think_loader = AnimatedStripeLoader(
                        "thinking",
                        width=12,
                        intro=False,
                        stream=self._stream,
                        prefix="  ",
                        label_fn=_compact_label,
                    )
                    self._think_loader.start()
            return

        if self._phase != "thinking":
            if self._had_prior_block or self._answer_started:
                self._stream.write("\n")
            self._had_prior_block = True
            self._think_started_at = time.perf_counter()
            if self._color:
                self._stream.write(f"  {SG_FAINT}thinking{RESET}\n")
            else:
                self._stream.write("  thinking\n")
            self._phase = "thinking"
            self._think_at_sol = True

        # Cleanly prefix every line with a quiet muted vertical rail
        rail = f"  {SG_RAIL}│{RESET} {SG_MUTED}{ITALIC}" if self._color else "  | "
        out_parts: list[str] = []
        for ch in delta:
            if self._think_at_sol:
                if ch == "\n":
                    # Avoid double blank rails at start of block
                    out_parts.append(f"  {SG_RAIL}│{RESET}\n" if self._color else "  |\n")
                    continue
                out_parts.append(rail)
                self._think_at_sol = False
            if ch == "\n":
                out_parts.append(f"{RESET}\n" if self._color else "\n")
                self._think_at_sol = True
            else:
                out_parts.append(ch)
        self._stream.write("".join(out_parts))
        self._stream.flush()

    def on_tool(self, name: str, arguments: dict[str, Any] | None = None) -> None:
        self._close_thinking()
        self._stop_tool_loader(ok=True)
        if self._phase == "answer":
            self._flush_answer_buf(final=True)
            self._stream.write("\n")
        hint = format_tool_summary(name, arguments)
        desc = f"{name}  {hint}" if hint else name
        self._active_tool_desc = desc
        self._had_prior_block = True
        self._phase = "tool"
        if self._animate:
            self._tool_loader = AnimatedStripeLoader(
                desc,
                width=12,
                intro=False,
                stream=self._stream,
                prefix="  ",
            )
            self._tool_loader.start()
        else:
            self._stream.write(f"  ▸ {desc}\n")
            self._stream.flush()

    def on_tool_done(self, *, ok: bool = True) -> None:
        self._stop_tool_loader(ok=ok)
        if self._phase == "tool":
            self._phase = "idle"

    def on_text(self, delta: str) -> None:
        if not delta:
            return
        self._stop_tool_loader(ok=True)
        if self._phase == "thinking":
            self._close_thinking()
            if self._think_mode != "compact":
                self._stream.write("\n")
        elif self._had_prior_block and not self._answer_started:
            self._stream.write("\n")

        if not self._answer_started:
            self._answer_started = True
            self._answer_at_sol = False
            self._answer_at_start = True
            if self._color:
                self._stream.write(f"{BOLD}{SG_BLUE}{self._label}{RESET} {SG_MUTED}›{RESET} ")
            else:
                self._stream.write(f"{self._label} > ")
            # Trim leading newlines immediately after tool/thought transition
            delta = delta.lstrip("\n")
            if not delta:
                self._phase = "answer"
                self._stream.flush()
                return
        self._phase = "answer"

        # Incremental token-by-token Markdown + fenced code block rendering
        self._answer_line_buf += delta
        self._emit_answer_stream(flush_all=False)

    def on_done(self, ev: dict[str, Any]) -> None:
        self._stop_tool_loader(ok=True)
        self._close_thinking()
        if not self._answer_started and ev.get("answer"):
            self.on_text(str(ev["answer"]))
        self._flush_answer_buf(final=True)
        self._stream.write("\n")

        meta_bits: list[str] = []
        if ev.get("tok_s"):
            meta_bits.append(f"{ev['tok_s']} tok/s")
        if ev.get("elapsed_s") is not None:
            meta_bits.append(f"{ev['elapsed_s']}s")
        if ev.get("tools_used"):
            meta_bits.append(", ".join(dict.fromkeys(ev["tools_used"])))
        if ev.get("memory_used"):
            meta_bits.append(f"memory {ev['memory_used']}")
        if meta_bits:
            meta = " · ".join(meta_bits)
            if self._color:
                self._stream.write(f"  {SG_FAINT}{meta}{RESET}\n")
            else:
                self._stream.write(f"  {meta}\n")
        self._stream.flush()

    def on_error(self, detail: str) -> None:
        self._stop_tool_loader(ok=False)
        self._close_thinking()
        self._flush_answer_buf(final=True)
        if self._color:
            self._stream.write(f"\n  {SG_PINK}error{RESET} {SG_MUTED}{detail}{RESET}\n")
        else:
            self._stream.write(f"\n  ERROR: {detail}\n")
        self._stream.flush()
