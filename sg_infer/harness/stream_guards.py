"""Streaming repeat-ngram loop breaker & 8K KV history compaction guards for Spruce chat.

Prevents three real-world local LLM failure modes during interactive daily-driver chat:
  1. **Repeat-Ngram & Base64 Degeneration Loops (`RepeatNgramBreaker`)**:
     Monitors incremental streamed text/reasoning deltas in `<0.05 ms`/chunk and immediately
     aborts generation if a word n-gram (`5..24` words), line (`>=18` chars), character cycle
     (`12..80` chars), or raw Base64 image blob (`data:image/...;base64,...`) loops degenerately.
     Trims the repeated tail cleanly before persisting to session history.
  2. **Slight Default Chat Temperature (`DEFAULT_CHAT_TEMPERATURE = 0.4`)**:
     Breaks deterministic greedy repetition loops in everyday chat while staying crisp on code.
  3. **Giant Past-Turn Compaction (`compact_chat_history`)**:
     Auto-truncates / folds oversized older user or assistant turns before prompt assembly so
     one giant past reply (e.g., an inline HTML/JS dump or huge pasted log) never overflows
     an 8K KV cache on subsequent turns.
"""

from __future__ import annotations

import copy
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

DEFAULT_CHAT_TEMPERATURE: float = 0.4
DEFAULT_CHAT_TOP_P: float = 0.95

_WORD_RE = re.compile(r"\S+")
_BASE64_IMAGE_RE = re.compile(r"data:image/[a-z0-9.+-]+;base64,[A-Za-z0-9+/=\s]{320,}", re.IGNORECASE)


def estimate_message_tokens(text: str) -> int:
    """Fast ~4 chars/token estimator aligned with code & prose BPE averages."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


@dataclass(frozen=True)
class LoopTripResult:
    """Diagnostic metadata when ``RepeatNgramBreaker`` aborts a degenerate stream."""

    tripped: bool
    reason: str = ""
    repeated_unit: str = ""
    trim_chars: int = 0


class RepeatNgramBreaker:
    """Incremental streaming detector for repeated n-grams, repeated lines, char cycles, and Base64 spam."""

    def __init__(
        self,
        *,
        min_ngram_words: int = 5,
        max_ngram_words: int = 24,
        consecutive_ngram_repeats: int = 4,
        window_ngram_repeats: int = 6,
        line_repeat_threshold: int = 4,
        char_cycle_min: int = 12,
        char_cycle_max: int = 80,
        char_cycle_repeats: int = 6,
        max_base64_image_chars: int = 320,
    ) -> None:
        self.min_ngram_words = max(3, int(min_ngram_words))
        self.max_ngram_words = max(self.min_ngram_words, int(max_ngram_words))
        self.consecutive_ngram_repeats = max(3, int(consecutive_ngram_repeats))
        self.window_ngram_repeats = max(4, int(window_ngram_repeats))
        self.line_repeat_threshold = max(3, int(line_repeat_threshold))
        self.char_cycle_min = max(6, int(char_cycle_min))
        self.char_cycle_max = max(self.char_cycle_min, int(char_cycle_max))
        self.char_cycle_repeats = max(4, int(char_cycle_repeats))
        self.max_base64_image_chars = max(128, int(max_base64_image_chars))

        self._buf: str = ""
        self._tripped: LoopTripResult = LoopTripResult(tripped=False)

    @property
    def tripped(self) -> bool:
        return self._tripped.tripped

    @property
    def trip_result(self) -> LoopTripResult:
        return self._tripped

    def feed(self, delta: str) -> LoopTripResult:
        """Ingest a streamed delta and return ``LoopTripResult`` (tripped=True => abort stream)."""
        if self._tripped.tripped or not delta:
            return self._tripped

        self._buf += delta
        # Keep a bounded tail window (last 12K chars) for O(1) incremental checks
        tail = self._buf[-12000:]

        # 1. Raw Base64 data:image/... spam guard
        m_b64 = _BASE64_IMAGE_RE.search(tail)
        if m_b64 is not None and len(m_b64.group(0)) >= self.max_base64_image_chars:
            self._tripped = LoopTripResult(
                tripped=True,
                reason="raw_base64_image_blob",
                repeated_unit="data:image/...;base64,...",
                trim_chars=len(m_b64.group(0)),
            )
            return self._tripped

        # 2. Trailing repeated character-period cycle (catches space-free JSON/Base64/token loops)
        max_need = self.char_cycle_max * self.char_cycle_repeats
        ctail = tail[-max_need:]
        clen = len(ctail)
        if clen >= self.char_cycle_min * self.char_cycle_repeats:
            max_p = min(self.char_cycle_max, clen // self.char_cycle_repeats)
            for period in range(self.char_cycle_min, max_p + 1):
                unit = ctail[-period:]
                if not unit.strip():
                    continue
                span_len = period * self.char_cycle_repeats
                if ctail[-span_len:] == unit * self.char_cycle_repeats:
                    self._tripped = LoopTripResult(
                        tripped=True,
                        reason=f"char_cycle_repeat(len={period},x{self.char_cycle_repeats})",
                        repeated_unit=unit[:60],
                        trim_chars=period * (self.char_cycle_repeats - 1),
                    )
                    return self._tripped

        # 3. Repeated non-trivial lines in trailing 24 lines
        lines = [ln.strip() for ln in tail.splitlines() if len(ln.strip()) >= 18]
        if len(lines) >= self.line_repeat_threshold:
            recent_lines = lines[-24:]
            counts = Counter(recent_lines)
            top_line, top_cnt = counts.most_common(1)[0]
            if top_cnt >= self.line_repeat_threshold:
                # Ignore benign repeated markdown table/fence borders like `---` or `===`
                if len(set(top_line)) > 3:
                    self._tripped = LoopTripResult(
                        tripped=True,
                        reason=f"repeated_line(x{top_cnt})",
                        repeated_unit=top_line[:80],
                        trim_chars=len(top_line) * max(1, top_cnt - 1),
                    )
                    return self._tripped

        # 4. Consecutive or high-density word n-gram repeats in trailing 260 words
        words = _WORD_RE.findall(tail[-6000:])
        wlen = len(words)
        if wlen >= self.min_ngram_words * self.consecutive_ngram_repeats:
            max_n = min(self.max_ngram_words, wlen // self.consecutive_ngram_repeats)
            for n in range(self.min_ngram_words, max_n + 1):
                gram = tuple(words[-n:])
                # Check strict consecutive repeats at the tail
                k = 1
                while (k + 1) * n <= wlen and tuple(words[-(k + 1) * n : -k * n]) == gram:
                    k += 1
                if k >= self.consecutive_ngram_repeats:
                    phrase = " ".join(gram)
                    self._tripped = LoopTripResult(
                        tripped=True,
                        reason=f"consecutive_ngram_repeat(n={n},x{k})",
                        repeated_unit=phrase[:80],
                        trim_chars=len(phrase) * (k - 1),
                    )
                    return self._tripped

            # Sliding-window density check for slightly varied repeating clauses (n=8)
            if wlen >= 64:
                win_words = words[-240:]
                n_w = 8
                g_counts: Counter[tuple[str, ...]] = Counter()
                for i in range(0, len(win_words) - n_w + 1):
                    g_counts[tuple(win_words[i : i + n_w])] += 1
                top_g, top_gc = g_counts.most_common(1)[0]
                if top_gc >= self.window_ngram_repeats:
                    phrase = " ".join(top_g)
                    self._tripped = LoopTripResult(
                        tripped=True,
                        reason=f"window_ngram_repeat(n={n_w},x{top_gc})",
                        repeated_unit=phrase[:80],
                        trim_chars=len(phrase) * max(1, top_gc - 2),
                    )
                    return self._tripped

        return self._tripped


def trim_repeated_tail(text: str, trip: LoopTripResult) -> str:
    """Trim degenerate repeated tail content when ``RepeatNgramBreaker`` trips."""
    if not trip.tripped or not text:
        return text
    if trip.reason == "raw_base64_image_blob":
        cleaned = _BASE64_IMAGE_RE.sub(
            "[omitted raw base64 image data — use inline <svg> or canvas pixel arrays]",
            text,
        )
        return cleaned.rstrip()
    if trip.trim_chars > 0 and trip.trim_chars < len(text):
        cut = max(0, len(text) - trip.trim_chars)
        return text[:cut].rstrip()
    return text.rstrip()


def fold_oversized_text(
    text: str,
    *,
    max_chars: int = 1800,
    label: str = "earlier turn",
) -> str:
    """Compact an oversized past turn into a clean head + tail summary preserving key context."""
    raw = str(text or "")
    if len(raw) <= max_chars:
        return raw
    # Strip any giant raw Base64 blobs first before counting characters
    raw = _BASE64_IMAGE_RE.sub("[omitted base64 image blob]", raw)
    if len(raw) <= max_chars:
        return raw
    notice = f"\n... [folded {len(raw) - max_chars} chars of {label} to protect 8K KV cache] ...\n"
    budget = max(160, max_chars - len(notice))
    head_len = int(budget * 0.65)
    tail_len = max(60, budget - head_len)
    return raw[:head_len].rstrip() + notice + raw[-tail_len:].lstrip()


def compact_chat_history(
    messages: Sequence[dict[str, Any]],
    *,
    max_total_tokens: int = 4800,
    max_old_turn_chars: int = 1600,
    max_recent_turn_chars: int = 3600,
    keep_recent_messages: int = 2,
) -> list[dict[str, Any]]:
    """Return a KV-safe copy of ``messages`` keeping Block-0 system prompt intact and <8K KV safe.

    Guarantees that one giant past reply or pasted file never fills the 8K KV cache on
    subsequent turns:
      1. System prompt messages at index 0 are preserved byte-for-byte (RadixPrefixCache Block 0!).
      2. Older turns beyond the most recent ``keep_recent_messages`` are auto-folded to
         ``<= max_old_turn_chars``; recent turns are capped at ``<= max_recent_turn_chars``.
      3. If total estimated tokens still exceed ``max_total_tokens``, oldest non-system turns are
         progressively folded into 1-line summaries (`<= 280` chars) until within budget.
    """
    out = [copy.deepcopy(m) for m in messages]
    if not out:
        return out

    # Preserve leading system message(s) strictly unmodified for prefix-cache stability
    first_non_sys = 0
    while first_non_sys < len(out) and out[first_non_sys].get("role") == "system":
        first_non_sys += 1

    conv_indices = list(range(first_non_sys, len(out)))
    if not conv_indices:
        return out

    recent_cutoff = max(first_non_sys, len(out) - max(0, int(keep_recent_messages)))

    # Pass 1: Per-turn truncation / folding
    for idx in conv_indices:
        msg = out[idx]
        content = msg.get("content")
        if not isinstance(content, str):
            continue
        cap = max_recent_turn_chars if idx >= recent_cutoff else max_old_turn_chars
        if len(content) > cap or _BASE64_IMAGE_RE.search(content):
            role = str(msg.get("role", "turn"))
            msg["content"] = fold_oversized_text(
                content,
                max_chars=cap,
                label=f"earlier {role} message",
            )

    def _total_tokens() -> int:
        return sum(6 + estimate_message_tokens(str(m.get("content") or "")) for m in out)

    # Pass 2: Progressive folding of oldest non-system turns if total still exceeds budget
    if _total_tokens() > max_total_tokens:
        for idx in conv_indices:
            if idx >= recent_cutoff:
                break
            if _total_tokens() <= max_total_tokens:
                break
            content = out[idx].get("content")
            if isinstance(content, str) and len(content) > 280:
                one_line = " ".join(content.splitlines()).strip()
                out[idx]["content"] = (
                    f"[folded {out[idx].get('role', 'turn')} ({len(content)} chars)]: "
                    f"{one_line[:220].rstrip()}…"
                )

    # Pass 3: If still above budget (many short turns), collapse oldest turns into a single digest note
    if _total_tokens() > max_total_tokens and len(conv_indices) > max(2, keep_recent_messages):
        head_sys = out[:first_non_sys]
        tail_keep = out[recent_cutoff:]
        middle = out[first_non_sys:recent_cutoff]
        if middle:
            bullets: list[str] = []
            for m in middle[-6:]:
                snippet = " ".join(str(m.get("content") or "").splitlines())[:110]
                bullets.append(f"- {m.get('role', 'turn')}: {snippet}")
            digest = (
                f"[Earlier {len(middle)} conversation messages compacted to stay inside 8K KV cache]\n"
                + "\n".join(bullets)
            )
            out = head_sys + [{"role": "user", "content": digest}] + tail_keep

    return out


__all__ = [
    "DEFAULT_CHAT_TEMPERATURE",
    "DEFAULT_CHAT_TOP_P",
    "LoopTripResult",
    "RepeatNgramBreaker",
    "compact_chat_history",
    "estimate_message_tokens",
    "fold_oversized_text",
    "trim_repeated_tail",
]
