"""Zero-weight, zero-VRAM Suffix / Prompt-Lookup Speculative Drafter (Snowflake SuffixDecoding-inspired).

Maintains an incremental inverted n-gram / suffix index across BOTH prompt tokens (repo files,
tool schemas, prior tool outputs) AND generated tokens so far, returning up to `max_draft`
continuation tokens in < 0.1 ms on CPU.
"""

from __future__ import annotations

import time
from collections import Counter, deque
from typing import Sequence

from sg_infer.types import DraftProposal

_BOUNDARY_SENTINEL = -1


class SuffixPromptDrafter:
    """Sub-millisecond CPU suffix-match drafter with recency & frequency ranking.

    Indexes every n-gram of length `n in [min_n, max_n]` over the prompt and incremental
    generation history. On `propose(context_tokens, max_draft)`, finds the longest matching
    suffix (extending beyond `max_n` when context matches further back), then selects the
    best continuation prioritizing:
        1. Longest exact suffix match length
        2. Continuation frequency across matching occurrences
        3. Recency in the prompt/generation stream
    """

    def __init__(
        self,
        *,
        min_n: int = 2,
        max_n: int = 12,
        max_match_len: int | None = None,
        max_positions_per_ngram: int = 32,
    ) -> None:
        if max_match_len is not None:
            max_n = int(max_match_len)
        if min_n < 1 or max_n < min_n:
            raise ValueError(f"Invalid n-gram bounds: min_n={min_n}, max_n={max_n}")
        self.min_n = int(min_n)
        self.max_n = int(max_n)
        self.max_positions_per_ngram = int(max_positions_per_ngram)

        self._tokens: list[int] = []
        self._index: dict[int, dict[tuple[int, ...], deque[int]]] = {
            n: {} for n in range(self.min_n, self.max_n + 1)
        }

    @property
    def num_indexed_tokens(self) -> int:
        return len(self._tokens)

    def reset(self) -> None:
        """Clear all indexed tokens and n-gram tables."""
        self._tokens.clear()
        for table in self._index.values():
            table.clear()

    def _index_range(self, start_pos: int, end_pos: int) -> None:
        """Index all n-grams whose exclusive end position `pos` lies in `[start_pos, end_pos)`."""
        tokens = self._tokens
        min_n = self.min_n
        max_n = self.max_n
        max_pos = self.max_positions_per_ngram
        index = self._index

        for pos in range(max(min_n, start_pos), end_pos + 1):
            # Stop extending n-gram backward across a document boundary sentinel
            max_span = min(max_n, pos)
            for n in range(min_n, max_span + 1):
                if tokens[pos - n] == _BOUNDARY_SENTINEL:
                    break
                key = tuple(tokens[pos - n : pos])
                if _BOUNDARY_SENTINEL in key:
                    break
                table = index[n]
                dq = table.get(key)
                if dq is None:
                    dq = deque(maxlen=max_pos)
                    table[key] = dq
                dq.append(pos)

    def seed(self, prompt_tokens: Sequence[int]) -> None:
        """Reset and index a fresh prompt sequence (code files, tool schemas, chat history)."""
        self.reset()
        if not prompt_tokens:
            return
        self._tokens.extend(int(t) for t in prompt_tokens)
        self._index_range(self.min_n, len(self._tokens))

    def index_reference(self, reference_tokens: Sequence[int]) -> None:
        """Index an auxiliary reference corpus (e.g. repo files / tool schemas) without resetting."""
        if not reference_tokens:
            return
        if self._tokens and self._tokens[-1] != _BOUNDARY_SENTINEL:
            self._tokens.append(_BOUNDARY_SENTINEL)
        start = len(self._tokens)
        self._tokens.extend(int(t) for t in reference_tokens)
        self._index_range(start + self.min_n, len(self._tokens))

    def update(self, new_tokens: Sequence[int]) -> None:
        """Incrementally append newly generated/accepted tokens to the live suffix index."""
        if not new_tokens:
            return
        old_len = len(self._tokens)
        self._tokens.extend(int(t) for t in new_tokens)
        new_len = len(self._tokens)
        # Every new token at index i creates n-grams ending at exclusive position i + 1
        self._index_range(old_len + 1, new_len)

    def _extended_match_len(self, context: Sequence[int], end_pos: int, base_n: int) -> int:
        """Extend an already-matched suffix of length `base_n` further left when possible."""
        tokens = self._tokens
        ctx_len = len(context)
        matched = base_n
        while matched < ctx_len and end_pos - matched - 1 >= 0:
            tok = tokens[end_pos - matched - 1]
            if tok == _BOUNDARY_SENTINEL or tok != context[ctx_len - matched - 1]:
                break
            matched += 1
        return matched

    def propose(self, context_tokens: Sequence[int], max_draft: int = 16) -> DraftProposal:
        """Propose up to `max_draft` deterministic continuation tokens from longest suffix match."""
        t0 = time.perf_counter()
        if max_draft <= 0 or len(context_tokens) < self.min_n or not self._tokens:
            return DraftProposal(
                tokens=[],
                draft_probs=None,
                tier="suffix",
                draft_time_ms=(time.perf_counter() - t0) * 1000.0,
            )

        tokens = self._tokens
        total_len = len(tokens)
        ctx_len = len(context_tokens)
        hi_n = min(self.max_n, ctx_len)

        best_end: int | None = None
        for n in range(hi_n, self.min_n - 1, -1):
            key = tuple(int(t) for t in context_tokens[ctx_len - n :])
            positions = self._index[n].get(key)
            if not positions:
                continue

            # Filter to occurrences that actually have at least 1 valid continuation token
            valid_ends = [
                pos for pos in positions if pos < total_len and tokens[pos] != _BOUNDARY_SENTINEL
            ]
            if not valid_ends:
                continue

            # Compute extended match length (breaks ties past max_n)
            if n == self.max_n and ctx_len > self.max_n:
                ext_lens = {pos: self._extended_match_len(context_tokens, pos, n) for pos in valid_ends}
                top_len = max(ext_lens.values())
                candidates = [pos for pos in valid_ends if ext_lens[pos] == top_len]
            else:
                candidates = valid_ends

            # Prioritize continuation frequency, then recency (larger `pos` = more recent)
            next_counts = Counter(tokens[pos] for pos in candidates)
            best_end = max(candidates, key=lambda pos: (next_counts[tokens[pos]], pos))
            break

        if best_end is None:
            return DraftProposal(
                tokens=[],
                draft_probs=None,
                tier="suffix",
                draft_time_ms=(time.perf_counter() - t0) * 1000.0,
            )

        draft: list[int] = []
        limit = min(total_len, best_end + int(max_draft))
        for idx in range(best_end, limit):
            tok = tokens[idx]
            if tok == _BOUNDARY_SENTINEL:
                break
            draft.append(tok)

        return DraftProposal(
            tokens=draft,
            draft_probs=None,
            tier="suffix",
            draft_time_ms=(time.perf_counter() - t0) * 1000.0,
        )
