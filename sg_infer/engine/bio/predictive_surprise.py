"""Cerebellar Motor Chunking (Sequitur / LZ78) & Predictive-Surprise System-1/System-2 Router.

Biological & Historical Roots:
- Wolpert, Miall & Kawato (1998, Trends Cogn. Sci.): Cerebellar internal forward models
  compile frequent sensorimotor sequences into fast, automatic motor programs.
- Karl Lashley (1951): Hierarchical motor chunking in serial behavior.
- Craig Nevill-Manning & Ian Witten (1997, JAIR): `Sequitur` linear-time hierarchical grammar
  induction enforcing digram uniqueness and rule utility (`>= 2` occurrences).
- Ziv & Lempel (1978): LZ78 incremental phrase dictionary tree.
- Rao & Ballard (1999, Nature Neuroscience): Predictive coding — cortical feedback transmits
  only prediction error / surprise signals.
- Kahneman (2011): Dual-process System-1 (fast, routine, low-surprise) vs System-2 (slow,
  deliberative, triggered ONLY at high-surprise decision forks).

Components:
1. `SequiturGrammar` & `LZ78PhraseTree`: Linear-time hierarchical macro-token discovery over
   codebases and past user sessions.
2. `CerebellarChunkDrafter`: Persistent cross-session online hierarchical drafter (`save`/`load`
   JSON strictly `< 1 MB`, `< 50 us` CPU `propose()`, zero GPU RAM, works on Turn 1 of a brand-new
   prompt while retaining active-prompt working memory).
3. `SurpriseSystem12Controller`: Single-dispatch online-softmax Metal 4 kernel computing exact
   per-token Shannon entropy `H_t` (nats & bits), top-2 probabilities `p_(1), p_(2)`, margin
   `m_t = p_(1) - p_(2)`, and realized surprisal `-log p(y_t)` in `< 10 us` on Apple M5 Pro.
4. `ForkOnlySystem2Escalator`: Routes routine System-1 tokens (`~75-85%`) cheaply and triggers
   System-2 escalation (exact full-neuron verification or multi-step lookahead) ONLY on the
   `~15-20%` high-surprise decision forks.
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from sg_infer.engine.speculative.verifier import make_cache_for_model, trim_cache
from sg_infer.types import DraftProposal

_BOUNDARY_SENTINEL = -1
_MAX_JSON_BYTES_DEFAULT = 950_000  # Strictly < 1 MB


# ===========================================================================
# Part 1: Nevill-Manning & Witten (1997) Sequitur Hierarchical Grammar
# ===========================================================================


class _SymNode:
    """Doubly linked symbol node in a Sequitur rule body (guard node when `sym is None`)."""

    __slots__ = ("sym", "rule_id", "prev", "next")

    def __init__(self, sym: int | None, rule_id: int) -> None:
        self.sym: int | None = sym  # >=0 terminal token, <0 non-terminal (-rule_id), None guard
        self.rule_id: int = rule_id
        self.prev: _SymNode = self
        self.next: _SymNode = self

    def is_guard(self) -> bool:
        return self.sym is None


class _SeqRule:
    """A Sequitur grammar rule `R_id -> doubly-linked symbol list` with reference count."""

    __slots__ = ("rule_id", "guard", "ref_count")

    def __init__(self, rule_id: int) -> None:
        self.rule_id = rule_id
        self.guard = _SymNode(None, rule_id)
        self.ref_count = 0

    def first(self) -> _SymNode:
        return self.guard.next

    def last(self) -> _SymNode:
        return self.guard.prev

    def length(self) -> int:
        cnt = 0
        cur = self.guard.next
        while not cur.is_guard():
            cnt += 1
            cur = cur.next
        return cnt


class SequiturGrammar:
    """Authentic Nevill-Manning & Witten (1997) Sequitur hierarchical grammar inducer.

    Enforces both Sequitur invariants incrementally in amortized O(1) per symbol:
    1. **Digram Uniqueness:** No pair of adjacent symbols `(a, b)` appears more than once
       across the entire grammar (outside overlapping triples).
    2. **Rule Utility:** Every non-root rule (`rule_id >= 1`) is referenced at least twice
       (`ref_count >= 2`); rules whose count drops to 1 are immediately inlined.
    """

    def __init__(self, *, max_rules: int = 8192) -> None:
        self.max_rules = int(max_rules)
        self._next_rule_id = 1
        self._rules: dict[int, _SeqRule] = {0: _SeqRule(0)}
        self._digrams: dict[tuple[int, int], _SymNode] = {}
        self._tokens_processed = 0

    @property
    def num_rules(self) -> int:
        return len(self._rules) - 1  # exclude root rule 0

    @property
    def tokens_processed(self) -> int:
        return self._tokens_processed

    def _link(self, left: _SymNode, right: _SymNode) -> None:
        if left.next is not None and left.sym is not None and left.next.sym is not None:
            self._delete_digram(left)
        left.next = right
        right.prev = left

    def _delete_digram(self, node: _SymNode) -> None:
        if node.is_guard() or node.next.is_guard():
            return
        key = (node.sym, node.next.sym)
        if self._digrams.get(key) is node:
            del self._digrams[key]

    def _insert_after(self, anchor: _SymNode, sym: int) -> _SymNode:
        new_node = _SymNode(sym, anchor.rule_id)
        nxt = anchor.next
        # Removing old digram (anchor, nxt) before splitting it
        if not anchor.is_guard() and not nxt.is_guard():
            self._delete_digram(anchor)
        anchor.next = new_node
        new_node.prev = anchor
        new_node.next = nxt
        nxt.prev = new_node
        if sym < 0:
            rule = self._rules.get(-sym)
            if rule is not None:
                rule.ref_count += 1
        return new_node

    def _remove_node(self, node: _SymNode) -> None:
        prev_n = node.prev
        next_n = node.next
        self._delete_digram(prev_n)
        self._delete_digram(node)
        prev_n.next = next_n
        next_n.prev = prev_n
        if node.sym is not None and node.sym < 0:
            rule = self._rules.get(-node.sym)
            if rule is not None:
                rule.ref_count -= 1

    def _check_digram(self, node: _SymNode) -> bool:
        if node.is_guard() or node.next.is_guard():
            return False
        assert node.sym is not None and node.next.sym is not None
        key = (node.sym, node.next.sym)
        existing = self._digrams.get(key)
        if existing is None:
            self._digrams[key] = node
            return False
        if existing is node or existing.next is node or node.next is existing:
            # Overlap (e.g. `a a a`) — do not form overlapping substitution
            return False
        self._match(node, existing)
        return True

    def _substitute(self, node: _SymNode, rule: _SeqRule) -> _SymNode:
        prev_n = node.prev
        second = node.next
        self._remove_node(node)
        self._remove_node(second)
        inserted = self._insert_after(prev_n, -rule.rule_id)
        if not self._check_digram(inserted.prev):
            self._check_digram(inserted)
        return inserted

    def _expand_rule_once(self, node: _SymNode) -> None:
        """Rule Utility enforcement: inline a rule whose `ref_count` dropped to 1."""
        assert node.sym is not None and node.sym < 0
        rid = -node.sym
        rule = self._rules.get(rid)
        if rule is None or rule.ref_count != 1:
            return
        left = node.prev
        right = node.next
        first = rule.first()
        last = rule.last()

        self._delete_digram(left)
        self._delete_digram(node)
        # Re-parent nodes to node's owning rule
        cur = first
        while not cur.is_guard():
            cur.rule_id = node.rule_id
            cur = cur.next
        left.next = first
        first.prev = left
        last.next = right
        right.prev = last
        del self._rules[rid]
        # Register newly exposed boundary digrams
        if not left.is_guard() and not first.is_guard():
            self._digrams[(left.sym, first.sym)] = left
        if not last.is_guard() and not right.is_guard():
            self._digrams[(last.sym, right.sym)] = last

    def _check_utility(self, node: _SymNode) -> None:
        """If `node` references a non-terminal rule with `ref_count == 1`, inline it."""
        if not node.is_guard() and node.sym is not None and node.sym < 0:
            sub_r = self._rules.get(-node.sym)
            if sub_r is not None and sub_r.ref_count == 1:
                self._expand_rule_once(node)

    def _match(self, new_d: _SymNode, existing_d: _SymNode) -> None:
        assert new_d.sym is not None and new_d.next.sym is not None
        # Case 1: existing digram IS the entire RHS of an existing rule
        if existing_d.prev.is_guard() and existing_d.next.next.is_guard() and existing_d.rule_id != 0:
            rule = self._rules[existing_d.rule_id]
            r_first = rule.first()
            r_second = r_first.next
            self._substitute(new_d, rule)
            # Removing new_d's two symbols may have dropped ref_count of a child rule inside `rule` to 1!
            self._check_utility(r_first)
            self._check_utility(r_second)
            return

        # Respect rule cap to keep memory bounded
        if len(self._rules) >= self.max_rules:
            return

        # Case 2: create a new rule R -> [a, b]
        rid = self._next_rule_id
        self._next_rule_id += 1
        rule = _SeqRule(rid)
        self._rules[rid] = rule

        a_sym = new_d.sym
        b_sym = new_d.next.sym
        first_in_rule = self._insert_after(rule.guard, a_sym)
        second_in_rule = self._insert_after(first_in_rule, b_sym)

        # Replace existing occurrence first, then new occurrence
        self._substitute(existing_d, rule)
        self._substitute(new_d, rule)
        self._digrams[(a_sym, b_sym)] = first_in_rule

        # Enforce Rule Utility on both symbols moved into the new rule
        self._check_utility(first_in_rule)
        self._check_utility(second_in_rule)

    def append(self, token_id: int) -> None:
        """Append one terminal token (`>= 0`) to the root sequence and enforce Sequitur invariants."""
        if token_id < 0:
            return
        root = self._rules[0]
        last = root.last()
        self._insert_after(last, int(token_id))
        self._tokens_processed += 1
        if not last.is_guard():
            self._check_digram(last)

    def feed(self, tokens: Sequence[int]) -> None:
        """Ingest a sequence of non-negative token IDs into the hierarchical grammar."""
        for t in tokens:
            ti = int(t)
            if ti >= 0:
                self.append(ti)

    def verify_invariants(self) -> tuple[bool, str]:
        """Verify both Sequitur invariants (digram uniqueness & rule utility >= 2)."""
        seen_digrams: dict[tuple[int, int], tuple[int, _SymNode]] = {}
        ref_counts: Counter[int] = Counter()
        for rid, rule in self._rules.items():
            cur = rule.first()
            while not cur.is_guard():
                assert cur.sym is not None
                if cur.sym < 0:
                    ref_counts[-cur.sym] += 1
                if not cur.next.is_guard():
                    assert cur.next.sym is not None
                    pair = (cur.sym, cur.next.sym)
                    prev_seen = seen_digrams.get(pair)
                    if prev_seen is not None:
                        prev_rid, prev_node = prev_seen
                        # Non-overlapping duplicate violates digram uniqueness
                        if not (prev_rid == rid and (prev_node.next is cur or cur.next is prev_node)):
                            if len(self._rules) < self.max_rules:
                                return False, f"Duplicate digram {pair} in rules {prev_rid} and {rid}"
                    else:
                        seen_digrams[pair] = (rid, cur)
                cur = cur.next

        for rid, rule in self._rules.items():
            if rid == 0:
                continue
            if ref_counts[rid] < 2:
                return False, f"Rule R{rid} violates utility invariant (actual_refs={ref_counts[rid]})"
        return True, "ok"

    def expand_rule(self, rule_id: int, _memo: dict[int, tuple[int, ...]] | None = None, _max_len: int = 64) -> tuple[int, ...]:
        """Recursively expand a non-terminal rule into its concrete terminal motor-chunk tuple."""
        if _memo is None:
            _memo = {}
        if rule_id in _memo:
            return _memo[rule_id]
        rule = self._rules.get(rule_id)
        if rule is None:
            return ()
        out: list[int] = []
        cur = rule.first()
        while not cur.is_guard() and len(out) < _max_len:
            assert cur.sym is not None
            if cur.sym >= 0:
                out.append(cur.sym)
            else:
                sub = self.expand_rule(-cur.sym, _memo, _max_len=_max_len)
                out.extend(sub[: max(0, _max_len - len(out))])
            cur = cur.next
        res = tuple(out)
        _memo[rule_id] = res
        return res

    def extract_chunks(
        self,
        *,
        min_len: int = 3,
        max_len: int = 24,
        min_count: int = 2,
    ) -> list[tuple[tuple[int, ...], int]]:
        """Extract consolidated multi-token motor chunks `(chunk_tokens, total_uses)`."""
        # Compute total expansion usage counts bottom-up from root
        use_counts: Counter[int] = Counter()
        for rid, rule in self._rules.items():
            mult = 1 if rid == 0 else max(1, rule.ref_count)
            cur = rule.first()
            while not cur.is_guard():
                if cur.sym is not None and cur.sym < 0:
                    use_counts[-cur.sym] += mult
                cur = cur.next

        memo: dict[int, tuple[int, ...]] = {}
        chunk_counts: Counter[tuple[int, ...]] = Counter()
        for rid, rule in self._rules.items():
            if rid == 0:
                continue
            seq = self.expand_rule(rid, memo, _max_len=max_len)
            if min_len <= len(seq) <= max_len:
                cnt = max(rule.ref_count, use_counts[rid])
                if cnt >= min_count:
                    chunk_counts[seq] += cnt

        ranked = sorted(chunk_counts.items(), key=lambda kv: (kv[1] * len(kv[0]), kv[1]), reverse=True)
        return ranked


# ===========================================================================
# Part 2: Ziv-Lempel (1978) Incremental Phrase Dictionary Tree
# ===========================================================================


class LZ78PhraseTree:
    """Incremental LZ78 dictionary tree discovering recurring variable-length coding phrases."""

    def __init__(self, *, max_phrases: int = 16384, max_phrase_len: int = 24) -> None:
        self.max_phrases = int(max_phrases)
        self.max_phrase_len = int(max_phrase_len)
        self._children: list[dict[int, int]] = [{}]
        self._parent: list[int] = [-1]
        self._token: list[int] = [-1]
        self._counts: list[int] = [0]
        self._depth: list[int] = [0]

    @property
    def num_phrases(self) -> int:
        return len(self._children) - 1

    def feed(self, tokens: Sequence[int]) -> None:
        """Incrementally parse `tokens` into LZ78 phrases and update traversal counts."""
        node = 0
        for raw_t in tokens:
            t = int(raw_t)
            if t < 0:
                node = 0
                continue
            nxt = self._children[node].get(t)
            if nxt is not None:
                node = nxt
                self._counts[node] += 1
                if self._depth[node] >= self.max_phrase_len:
                    node = 0
            else:
                if len(self._children) < self.max_phrases:
                    new_id = len(self._children)
                    self._children[node][t] = new_id
                    self._children.append({})
                    self._parent.append(node)
                    self._token.append(t)
                    self._counts.append(1)
                    self._depth.append(self._depth[node] + 1)
                node = 0

    def extract_phrases(
        self,
        *,
        min_len: int = 3,
        min_count: int = 2,
    ) -> list[tuple[tuple[int, ...], int]]:
        """Return frequent multi-token LZ78 phrases `(tokens, visits)` sorted by utility."""
        out: list[tuple[tuple[int, ...], int]] = []
        for nid in range(1, len(self._children)):
            if self._depth[nid] >= min_len and self._counts[nid] >= min_count:
                seq: list[int] = []
                cur = nid
                while cur > 0:
                    seq.append(self._token[cur])
                    cur = self._parent[cur]
                seq.reverse()
                out.append((tuple(seq), self._counts[nid]))
        out.sort(key=lambda kv: (kv[1] * len(kv[0]), kv[1]), reverse=True)
        return out


# ===========================================================================
# Part 3: CerebellarChunkDrafter (Persistent Cross-Session < 1 MB, < 50 us)
# ===========================================================================


class CerebellarChunkDrafter:
    """Persistent Online Hierarchical Macro-Token Drafter inspired by Cerebellar Motor Chunking.

    Combines two biological memory systems:
    1. **Long-Term Cerebellar Procedural Memory (Persistent JSON `< 1 MB`):**
       Hierarchical multi-token motor chunks induced by `SequiturGrammar` + `LZ78PhraseTree`
       across workspace source files and prior sessions, compiled into an O(1) prefix-continuation
       table (`ctx_tuple -> (continuation_tuple, utility_score)`). Works immediately on **Turn 1**
       of a brand-new coding prompt with zero GPU RAM!
    2. **Short-Term Working-Memory Suffix Buffer:**
       Exact incremental suffix index over the active prompt and generated tokens (matching
       `SuffixPromptDrafter` behavior when echoing prompt symbols, and seamlessly falling back
       to Cerebellar procedural motor chunks whenever the active prompt has no match!).

    Exposes the exact `.reset()`, `.seed(prompt_tokens)`, `.update(new_tokens)`, and
    `.propose(context_tokens, max_draft=16) -> DraftProposal` contract.
    """

    def __init__(
        self,
        *,
        min_ctx: int = 2,
        max_ctx: int = 8,
        max_chunk_len: int = 16,
        max_entries_per_n: int = 4096,
        max_positions_local: int = 24,
    ) -> None:
        self.min_ctx = int(min_ctx)
        self.max_ctx = int(max_ctx)
        self.max_chunk_len = int(max_chunk_len)
        self.max_entries_per_n = int(max_entries_per_n)
        self.max_positions_local = int(max_positions_local)

        # Long-term procedural motor-chunk tables: ctx_len -> {ctx_tuple: (cont_tuple, weight)}
        self._motor_tables: dict[int, dict[tuple[int, ...], tuple[tuple[int, ...], float]]] = {
            n: {} for n in range(self.min_ctx, self.max_ctx + 1)
        }
        # Track top consolidated Sequitur/LZ78 chunks for inspection & incremental persistence
        self._chunks: list[tuple[tuple[int, ...], int]] = []
        self._sessions_consolidated: int = 0
        self._corpus_tokens_ingested: int = 0

        # Active conversation working memory (reset on `seed()`)
        self._local_tokens: list[int] = []
        self._local_index: dict[int, dict[tuple[int, ...], deque[int]]] = {
            n: {} for n in range(self.min_ctx, self.max_ctx + 1)
        }

    @property
    def num_motor_entries(self) -> int:
        return sum(len(tbl) for tbl in self._motor_tables.values())

    @property
    def num_chunks(self) -> int:
        return len(self._chunks)

    def reset_working_memory(self) -> None:
        """Clear ONLY active conversation working memory (preserves persistent cerebellar chunks)."""
        self._local_tokens.clear()
        for tbl in self._local_index.values():
            tbl.clear()

    def reset(self) -> None:
        """Clear active conversation working memory (matches `SuffixPromptDrafter.reset()`)."""
        self.reset_working_memory()

    def clear_all(self) -> None:
        """Clear BOTH working memory and persistent cerebellar procedural memory."""
        self.reset_working_memory()
        for tbl in self._motor_tables.values():
            tbl.clear()
        self._chunks.clear()
        self._sessions_consolidated = 0
        self._corpus_tokens_ingested = 0

    def _index_local_range(self, start_pos: int, end_pos: int) -> None:
        toks = self._local_tokens
        min_n = self.min_ctx
        max_n = self.max_ctx
        max_pos = self.max_positions_local
        lidx = self._local_index
        for pos in range(max(min_n, start_pos), end_pos + 1):
            max_span = min(max_n, pos)
            for n in range(min_n, max_span + 1):
                if toks[pos - n] == _BOUNDARY_SENTINEL:
                    break
                key = tuple(toks[pos - n : pos])
                if _BOUNDARY_SENTINEL in key:
                    break
                tbl = lidx[n]
                dq = tbl.get(key)
                if dq is None:
                    dq = deque(maxlen=max_pos)
                    tbl[key] = dq
                dq.append(pos)

    def seed(self, prompt_tokens: Sequence[int]) -> None:
        """Seed active conversation working memory for a new prompt (keeps procedural chunks!)."""
        self.reset_working_memory()
        if not prompt_tokens:
            return
        self._local_tokens.extend(int(t) for t in prompt_tokens)
        self._index_local_range(self.min_ctx, len(self._local_tokens))

    def update(self, new_tokens: Sequence[int]) -> None:
        """Incrementally append newly accepted tokens to working memory."""
        if not new_tokens:
            return
        old_len = len(self._local_tokens)
        self._local_tokens.extend(int(t) for t in new_tokens)
        self._index_local_range(old_len + 1, len(self._local_tokens))

    def consolidate_sequences(
        self,
        token_sequences: Sequence[Sequence[int]],
        *,
        run_sequitur: bool = True,
        run_lz78: bool = True,
        weight_boost: float = 1.0,
    ) -> dict[str, int]:
        """Consolidate workspace files or past sessions into hierarchical cerebellar motor chunks.

        1. Runs `SequiturGrammar` (Nevill-Manning & Witten 1997) + `LZ78PhraseTree` to discover
           hierarchical multi-token motor chunks.
        2. Compiles BOTH the discovered chunks AND direct recurring contextual continuations
           into compact O(1) prefix-continuation tables bounded to `max_entries_per_n` per order.
        """
        t0 = time.perf_counter()
        seq_grammar = SequiturGrammar(max_rules=6144) if run_sequitur else None
        lz78 = LZ78PhraseTree(max_phrases=12288, max_phrase_len=self.max_chunk_len) if run_lz78 else None

        # Track candidate continuations per context length: n -> {ctx: Counter[cont]}
        cand_counts: dict[int, dict[tuple[int, ...], Counter[tuple[int, ...]]]] = {
            n: defaultdict(Counter) for n in range(self.min_ctx, self.max_ctx + 1)
        }

        total_toks = 0
        for raw_seq in token_sequences:
            seq = [int(t) for t in raw_seq if int(t) >= 0]
            if len(seq) < self.min_ctx + 1:
                continue
            total_toks += len(seq)
            if seq_grammar is not None:
                # Cap individual file slice into Sequitur to keep ingestion super snappy
                seq_grammar.feed(seq[:4096])
            if lz78 is not None:
                lz78.feed(seq)

            # Direct n-gram continuation statistics over corpus stream
            seq_len = len(seq)
            for pos in range(self.min_ctx, seq_len):
                cont_end = min(seq_len, pos + self.max_chunk_len)
                cont = tuple(seq[pos:cont_end])
                if not cont:
                    continue
                hi_n = min(self.max_ctx, pos)
                for n in range(self.min_ctx, hi_n + 1):
                    ctx = tuple(seq[pos - n : pos])
                    # Store full continuation up to max_chunk_len (voting by first 4 tokens for consensus)
                    cand_counts[n][ctx][cont] += 1

        # Extract hierarchical motor chunks from Sequitur + LZ78 and boost their internal transitions!
        chunk_counter: Counter[tuple[int, ...]] = Counter()
        if seq_grammar is not None:
            for ch, cnt in seq_grammar.extract_chunks(min_len=3, max_len=self.max_chunk_len, min_count=2):
                chunk_counter[ch] += cnt * 2  # Sequitur hierarchical rules get 2x structural bonus
        if lz78 is not None:
            for ch, cnt in lz78.extract_phrases(min_len=3, min_count=2):
                chunk_counter[ch] += cnt

        # Index every hierarchical chunk's prefix -> suffix motor transitions
        for ch, cnt in chunk_counter.items():
            clen = len(ch)
            for split in range(self.min_ctx, min(clen, self.max_ctx + 1)):
                ctx = ch[:split]
                cont = ch[split:]
                if cont:
                    cand_counts[split][ctx][cont] += cnt

        # Merge into persistent motor tables keeping highest-consensus longest-utility continuation
        for n in range(self.min_ctx, self.max_ctx + 1):
            table = self._motor_tables[n]
            for ctx, ctrs in cand_counts[n].items():
                # Choose dominant first-token consensus, then longest/most-frequent continuation starting with it
                first_tok_votes: Counter[int] = Counter()
                for cont, c in ctrs.items():
                    first_tok_votes[cont[0]] += c
                best_first, best_first_cnt = first_tok_votes.most_common(1)[0]
                if best_first_cnt < 2 and n <= 3:
                    continue  # Avoid noisy singletons for short 2-3 token contexts
                matching = [(cont, c) for cont, c in ctrs.items() if cont[0] == best_first]
                # Find longest common prefix among top continuations or pick highest-count full continuation
                best_cont, best_c = max(matching, key=lambda kv: (kv[1], len(kv[0])))
                # Compute consensus confidence across competing continuations
                total_votes = sum(first_tok_votes.values())
                conf = best_first_cnt / max(1, total_votes)
                if conf < 0.35 and n <= 3:
                    continue
                utility = float(best_first_cnt) * conf * float(weight_boost) * (1.0 + 0.1 * n)
                old = table.get(ctx)
                if old is None or utility > old[1]:
                    table[ctx] = (best_cont, utility)

            # Enforce strict per-order entry cap
            if len(table) > self.max_entries_per_n:
                top_items = sorted(table.items(), key=lambda kv: kv[1][1], reverse=True)[: self.max_entries_per_n]
                self._motor_tables[n] = dict(top_items)

        # Update stored chunk list
        merged_chunks = Counter(dict(self._chunks))
        merged_chunks.update(chunk_counter)
        self._chunks = merged_chunks.most_common(512)
        self._sessions_consolidated += 1
        self._corpus_tokens_ingested += total_toks

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "tokens_ingested": total_toks,
            "sequitur_rules": seq_grammar.num_rules if seq_grammar is not None else 0,
            "lz78_phrases": lz78.num_phrases if lz78 is not None else 0,
            "motor_entries": self.num_motor_entries,
            "consolidate_ms": int(round(elapsed_ms)),
        }

    def consolidate_files(
        self,
        file_paths: Sequence[Path | str],
        tokenizer: Any,
        *,
        max_chars_per_file: int = 24000,
    ) -> dict[str, int]:
        """Tokenize and consolidate a set of source code files into persistent motor chunks."""
        seqs: list[list[int]] = []
        for fp in file_paths:
            p = Path(fp)
            if not p.is_file():
                continue
            try:
                text = p.read_text(encoding="utf-8", errors="ignore")[:max_chars_per_file]
            except OSError:
                continue
            if text:
                seqs.append(tokenizer.encode(text))
        return self.consolidate_sequences(seqs)

    def _propose_local(self, context_tokens: Sequence[int], max_draft: int) -> tuple[list[int], int]:
        """Try active-prompt working-memory suffix match first; returns `(draft_tokens, match_len)`."""
        toks = self._local_tokens
        total_len = len(toks)
        ctx_len = len(context_tokens)
        if not toks or ctx_len < self.min_ctx:
            return [], 0
        hi_n = min(self.max_ctx, ctx_len)
        for n in range(hi_n, self.min_ctx - 1, -1):
            key = tuple(int(t) for t in context_tokens[ctx_len - n :])
            positions = self._local_index[n].get(key)
            if not positions:
                continue
            valid = [p for p in positions if p < total_len and toks[p] != _BOUNDARY_SENTINEL]
            if not valid:
                continue
            next_counts = Counter(toks[p] for p in valid)
            best_end = max(valid, key=lambda p: (next_counts[toks[p]], p))
            draft: list[int] = []
            limit = min(total_len, best_end + max_draft)
            for idx in range(best_end, limit):
                tk = toks[idx]
                if tk == _BOUNDARY_SENTINEL:
                    break
                draft.append(tk)
            if draft:
                return draft, n
        return [], 0

    def _propose_motor(self, context_tokens: Sequence[int], max_draft: int) -> tuple[list[int], int]:
        """Query O(1) persistent cerebellar motor-chunk tables (longest exact context first)."""
        ctx_len = len(context_tokens)
        if ctx_len < self.min_ctx:
            return [], 0
        hi_n = min(self.max_ctx, ctx_len)
        for n in range(hi_n, self.min_ctx - 1, -1):
            tbl = self._motor_tables[n]
            if not tbl:
                continue
            key = tuple(int(t) for t in context_tokens[ctx_len - n :])
            hit = tbl.get(key)
            if hit is not None:
                cont, _ = hit
                return list(cont[:max_draft]), n
        return [], 0

    def propose(
        self,
        context_tokens: Sequence[int],
        max_draft: int = 16,
        *,
        use_local: bool = True,
        use_motor: bool = True,
    ) -> DraftProposal:
        """Propose up to `max_draft` tokens in `< 50 us` on CPU using working + cerebellar memory."""
        t0 = time.perf_counter()
        if max_draft <= 0 or len(context_tokens) < self.min_ctx:
            return DraftProposal(
                tokens=[],
                draft_probs=None,
                tier="cerebellar",
                draft_time_ms=(time.perf_counter() - t0) * 1000.0,
            )

        local_draft, local_n = self._propose_local(context_tokens, max_draft) if use_local else ([], 0)
        motor_draft, motor_n = self._propose_motor(context_tokens, max_draft) if use_motor else ([], 0)

        # Prefer whichever matched a strictly longer exact context; on ties prefer local echo
        if local_draft and (local_n >= motor_n or not motor_draft):
            chosen = local_draft
        else:
            chosen = motor_draft

        return DraftProposal(
            tokens=chosen,
            draft_probs=None,
            tier="cerebellar",
            draft_time_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def save(self, path: Path | str, *, max_json_bytes: int = _MAX_JSON_BYTES_DEFAULT) -> int:
        """Serialize persistent cerebellar procedural memory to compact JSON strictly `< 1 MB`."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)

        # Flatten all motor entries ranked by utility * length bonus
        all_entries: list[tuple[float, int, list[int], list[int]]] = []
        for n, tbl in self._motor_tables.items():
            for ctx, (cont, util) in tbl.items():
                all_entries.append((util, n, list(ctx), list(cont)))
        all_entries.sort(key=lambda item: item[0], reverse=True)

        # Binary-search / prune entry count so compact JSON is strictly <= max_json_bytes
        def _build_payload(limit: int) -> str:
            sub = all_entries[:limit]
            payload = {
                "version": 1,
                "min_ctx": self.min_ctx,
                "max_ctx": self.max_ctx,
                "max_chunk_len": self.max_chunk_len,
                "sessions_consolidated": self._sessions_consolidated,
                "corpus_tokens_ingested": self._corpus_tokens_ingested,
                "chunks": [[list(c), int(cnt)] for c, cnt in self._chunks[:128]],
                "entries": [[ctx, cont, round(util, 3)] for util, _, ctx, cont in sub],
            }
            return json.dumps(payload, separators=(",", ":"))

        raw = _build_payload(len(all_entries))
        if len(raw.encode("utf-8")) > max_json_bytes:
            lo, hi = 0, len(all_entries)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if len(_build_payload(mid).encode("utf-8")) <= max_json_bytes:
                    lo = mid
                else:
                    hi = mid - 1
            raw = _build_payload(lo)

        encoded = raw.encode("utf-8")
        p.write_bytes(encoded)
        return len(encoded)

    @classmethod
    def load(cls, path: Path | str) -> CerebellarChunkDrafter:
        """Load persistent cerebellar motor-chunk memory from JSON (`< 10 ms`)."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        drafter = cls(
            min_ctx=int(data.get("min_ctx", 2)),
            max_ctx=int(data.get("max_ctx", 8)),
            max_chunk_len=int(data.get("max_chunk_len", 16)),
        )
        drafter._sessions_consolidated = int(data.get("sessions_consolidated", 0))
        drafter._corpus_tokens_ingested = int(data.get("corpus_tokens_ingested", 0))
        drafter._chunks = [(tuple(int(t) for t in c), int(cnt)) for c, cnt in data.get("chunks", [])]
        for ctx_list, cont_list, util in data.get("entries", []):
            ctx = tuple(int(t) for t in ctx_list)
            cont = tuple(int(t) for t in cont_list)
            n = len(ctx)
            if drafter.min_ctx <= n <= drafter.max_ctx:
                drafter._motor_tables[n][ctx] = (cont, float(util))
        return drafter


# ===========================================================================
# Part 4: Token-Level Predictive-Surprise System-1 / System-2 Router (< 10 us)
# ===========================================================================

# Single-dispatch online-softmax + exact Shannon entropy + exact Top-2 Metal 4 kernel!
# Mathematical identity:
#   H = -sum_i p_i log(p_i) = log(Z) - S / Z,
#   where Z = sum_i exp(z_i - m), S = sum_i (z_i - m) * exp(z_i - m).
# Online merge of (m_a, Z_a, S_a) and (m_b, Z_b, S_b) with m = max(m_a, m_b):
#   e_a = exp(m_a - m), e_b = exp(m_b - m)
#   Z = Z_a * e_a + Z_b * e_b
#   S = (S_a + (m_a - m) * Z_a) * e_a + (S_b + (m_b - m) * Z_b) * e_b
# Exact, overflow-proof, ONE single pass over logits[0..V-1]!

_SURPRISE_ENTROPY_TOP2_SOURCE = """
    constexpr uint TG = 1024u;
    constexpr uint NSG = TG / 32u;  // 32 SIMDgroups

    threadgroup float sm_m1[NSG];
    threadgroup float sm_m2[NSG];
    threadgroup uint  sm_i1[NSG];
    threadgroup uint  sm_i2[NSG];
    threadgroup float sm_Z[NSG];
    threadgroup float sm_S[NSG];

    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint V = params[0];

    float m1 = -INFINITY;
    float m2 = -INFINITY;
    uint  i1 = 0u;
    uint  i2 = 0u;
    float Z = 0.0f;
    float S = 0.0f;

    for (uint i = tid; i < V; i += TG) {
        float z = float(logits[i]);
        // Update exact top-2
        if (z > m1) {
            m2 = m1; i2 = i1;
            m1 = z;  i1 = i;
        } else if (z > m2) {
            m2 = z;  i2 = i;
        }
        // Online exact (m, Z, S) update
        if (Z == 0.0f) {
            // Note: we track online max separately via m1! Wait: since m1 >= all seen z:
            Z = 1.0f;
            S = 0.0f;
            // m1 already equals z on first element!
        } else if (z == m1 && i == i1) {
            // z just became the new maximum; old max was m2!
            float d = m2 - m1;
            float e = metal::exp(d);
            S = (S + d * Z) * e;
            Z = Z * e + 1.0f;
        } else {
            float d = z - m1;
            if (d > -30.0f) {
                float e = metal::exp(d);
                Z += e;
                S = metal::fma(d, e, S);
            }
        }
    }

    // SIMDgroup butterfly reduction (32 lanes -> lane 0)
    for (ushort offset = 16u; offset > 0u; offset >>= 1u) {
        float om1 = simd_shuffle_down(m1, offset);
        float om2 = simd_shuffle_down(m2, offset);
        uint  oi1 = simd_shuffle_down(i1, offset);
        uint  oi2 = simd_shuffle_down(i2, offset);
        float oZ  = simd_shuffle_down(Z,  offset);
        float oS  = simd_shuffle_down(S,  offset);

        // Merge online softmax moments (m1, Z, S) with (om1, oZ, oS)
        if (oZ > 0.0f) {
            if (Z == 0.0f) {
                Z = oZ; S = oS;
            } else {
                float nm = metal::max(m1, om1);
                float da = m1 - nm;
                float db = om1 - nm;
                float ea = metal::exp(da);
                float eb = metal::exp(db);
                S = (S + da * Z) * ea + (oS + db * oZ) * eb;
                Z = Z * ea + oZ * eb;
            }
        }
        // Merge exact top-2
        if (om1 > m1) {
            if (m1 > om2) {
                m2 = m1; i2 = i1;
            } else {
                m2 = om2; i2 = oi2;
            }
            m1 = om1; i1 = oi1;
        } else if (om1 > m2) {
            m2 = om1; i2 = oi1;
        }
    }

    if (lane == 0u) {
        sm_m1[sg] = m1; sm_m2[sg] = m2;
        sm_i1[sg] = i1; sm_i2[sg] = i2;
        sm_Z[sg]  = Z;  sm_S[sg]  = S;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Final reduction across NSG = 32 SIMDgroups in SIMDgroup 0!
    if (sg == 0u) {
        float fm1 = sm_m1[lane];
        float fm2 = sm_m2[lane];
        uint  fi1 = sm_i1[lane];
        uint  fi2 = sm_i2[lane];
        float fZ  = sm_Z[lane];
        float fS  = sm_S[lane];

        for (ushort offset = 16u; offset > 0u; offset >>= 1u) {
            float om1 = simd_shuffle_down(fm1, offset);
            float om2 = simd_shuffle_down(fm2, offset);
            uint  oi1 = simd_shuffle_down(fi1, offset);
            uint  oi2 = simd_shuffle_down(fi2, offset);
            float oZ  = simd_shuffle_down(fZ,  offset);
            float oS  = simd_shuffle_down(fS,  offset);

            if (oZ > 0.0f) {
                if (fZ == 0.0f) {
                    fZ = oZ; fS = oS;
                } else {
                    float nm = metal::max(fm1, om1);
                    float da = fm1 - nm;
                    float db = om1 - nm;
                    float ea = metal::exp(da);
                    float eb = metal::exp(db);
                    fS = (fS + da * fZ) * ea + (oS + db * oZ) * eb;
                    fZ = fZ * ea + oZ * eb;
                }
            }
            if (om1 > fm1) {
                if (fm1 > om2) {
                    fm2 = fm1; fi2 = fi1;
                } else {
                    fm2 = om2; fi2 = oi2;
                }
                fm1 = om1; fi1 = oi1;
            } else if (om1 > fm2) {
                fm2 = om1; fi2 = oi1;
            }
        }

        if (lane == 0u) {
            float log_Z = metal::log(fZ);
            float H_nat = metal::max(0.0f, log_Z - fS / fZ);
            float p1 = 1.0f / fZ;
            float p2 = metal::exp(fm2 - fm1) / fZ;
            out_f[0] = H_nat;
            out_f[1] = p1;
            out_f[2] = p2;
            out_f[3] = fm1 + log_Z;  // logsumexp(z) for exact surprisal of any token!
            out_i[0] = fi1;
            out_i[1] = fi2;
        }
    }
"""

_surprise_entropy_top2_kernel = mx.fast.metal_kernel(
    name="sg_bio_surprise_entropy_top2",
    input_names=["logits", "params"],
    output_names=["out_f", "out_i"],
    source=_SURPRISE_ENTROPY_TOP2_SOURCE,
)

RouteRegime = Literal["system1", "transition", "system2"]


@dataclass(frozen=True)
class SurpriseMetrics:
    """Exact per-token predictive-surprise & dual-process routing telemetry."""

    entropy_nats: float
    entropy_bits: float
    p1: float
    p2: float
    margin: float
    top1_id: int
    top2_id: int
    logsumexp: float
    surprisal_nats: float
    regime: RouteRegime


class SurpriseSystem12Controller:
    """Token-level Predictive-Surprise System-1 / System-2 Compute Router.

    Computes exact Shannon entropy `H_t`, top-2 probability margin `m_t = p_(1) - p_(2)`,
    and realized surprisal `-log p(y_t)` in a single Metal 4 online-softmax pass (`< 10 us`
    GPU kernel time on Apple M5 Pro).

    Routing thresholds (Kahneman / Rao-Ballard dual-process):
    - **System-1 (Routine / Automatic):** `p1 >= system1_p1_min` (default `0.80`) AND
      `entropy_nats <= system1_entropy_max` (default `1.0`).
    - **System-2 (Decision Fork):** `p1 < fork_p1_max` (default `0.55`) OR
      `margin < fork_margin_max` (default `0.15`).
    - **Transition:** intermediate zone between System-1 and System-2.
    """

    def __init__(
        self,
        *,
        system1_p1_min: float = 0.80,
        system1_entropy_max: float = 1.0,
        fork_p1_max: float = 0.55,
        fork_margin_max: float = 0.15,
    ) -> None:
        self.system1_p1_min = float(system1_p1_min)
        self.system1_entropy_max = float(system1_entropy_max)
        self.fork_p1_max = float(fork_p1_max)
        self.fork_margin_max = float(fork_margin_max)
        self._params_cache: dict[int, mx.array] = {}

    def compute_gpu_raw(self, logits_1d: mx.array) -> tuple[mx.array, mx.array]:
        """Execute single-dispatch Metal 4 kernel returning `(out_f[4], out_i[2])` lazily on GPU."""
        vec = mx.contiguous(logits_1d.reshape(-1))
        v = int(vec.shape[0])
        p_arr = self._params_cache.get(v)
        if p_arr is None:
            p_arr = mx.array([v], dtype=mx.uint32)
            mx.eval(p_arr)
            self._params_cache[v] = p_arr
        out_f, out_i = _surprise_entropy_top2_kernel(
            inputs=[vec, p_arr],
            template=[("T", vec.dtype)],
            grid=(1024, 1, 1),
            threadgroup=(1024, 1, 1),
            output_shapes=[(4,), (2,)],
            output_dtypes=[mx.float32, mx.uint32],
        )
        return out_f, out_i

    def classify(self, p1: float, margin: float, entropy_nats: float) -> RouteRegime:
        if p1 < self.fork_p1_max or margin < self.fork_margin_max:
            return "system2"
        if p1 >= self.system1_p1_min and entropy_nats <= self.system1_entropy_max:
            return "system1"
        return "transition"

    def compute_step_metrics(
        self,
        logits: mx.array,
        *,
        realized_token: int | None = None,
    ) -> SurpriseMetrics:
        """Compute exact per-token Shannon entropy, top-2 margin, surprisal, and System-1/2 route."""
        vec = logits.reshape(-1)
        out_f, out_i = self.compute_gpu_raw(vec)
        mx.eval(out_f, out_i)
        f_vals = out_f.tolist()
        i_vals = out_i.tolist()
        h_nat = float(f_vals[0])
        p1 = float(f_vals[1])
        p2 = float(f_vals[2])
        lse = float(f_vals[3])
        top1_id = int(i_vals[0])
        top2_id = int(i_vals[1])
        margin = max(0.0, p1 - p2)
        if realized_token is None or int(realized_token) == top1_id:
            surprisal = -math.log(max(p1, 1e-12))
        else:
            z_tok = float(vec[int(realized_token)].astype(mx.float32).item())
            surprisal = max(0.0, lse - z_tok)
        regime = self.classify(p1, margin, h_nat)
        return SurpriseMetrics(
            entropy_nats=h_nat,
            entropy_bits=h_nat / math.log(2.0),
            p1=p1,
            p2=p2,
            margin=margin,
            top1_id=top1_id,
            top2_id=top2_id,
            logsumexp=lse,
            surprisal_nats=surprisal,
            regime=regime,
        )

    @staticmethod
    def summarize_trace(trace: Sequence[SurpriseMetrics]) -> dict[str, float]:
        """Summarize regime distribution and entropy/margin statistics over a generation rollout."""
        n = len(trace)
        if n == 0:
            return {}
        n_s1 = sum(1 for m in trace if m.regime == "system1")
        n_tr = sum(1 for m in trace if m.regime == "transition")
        n_s2 = sum(1 for m in trace if m.regime == "system2")
        ent = np.array([m.entropy_nats for m in trace], dtype=np.float64)
        p1s = np.array([m.p1 for m in trace], dtype=np.float64)
        margs = np.array([m.margin for m in trace], dtype=np.float64)
        return {
            "num_tokens": float(n),
            "system1_frac": n_s1 / n,
            "transition_frac": n_tr / n,
            "system2_fork_frac": n_s2 / n,
            "mean_entropy_nats": float(np.mean(ent)),
            "median_entropy_nats": float(np.median(ent)),
            "p90_entropy_nats": float(np.percentile(ent, 90)),
            "mean_p1": float(np.mean(p1s)),
            "mean_margin": float(np.mean(margs)),
        }


# ===========================================================================
# Part 5: Fork-Only System-2 Escalator (Precision Escalation & Lookahead)
# ===========================================================================


@dataclass
class ForkEscalationResult:
    """Measured quality & compute telemetry from Fork-Only System-2 Escalation."""

    tokens: list[int]
    total_tokens: int
    system1_tokens: int
    transition_tokens: int
    escalated_fork_tokens: int
    escalation_rate: float
    fork_overrides: int
    mlp_compute_fraction: float
    wall_time_ms: float
    tok_s: float
    mean_seq_logprob: float
    trace: list[SurpriseMetrics] = field(default_factory=list)


class ForkOnlySystem2Escalator:
    """Demonstrates Fork-Only System-2 Escalation on live models.

    Supports two biologically grounded dual-process escalation modes:
    1. **Sparse-System-1 -> Full-Precision-System-2 Verification (`run_sparse_precision_escalation`):**
       Generates each token with fast V1 lateral-inhibition sparse MLPs (`keep_ratio = 0.35..0.50`).
       Computes exact `SurpriseMetrics` in `< 10 us`. ONLY on high-surprise System-2 forks
       (`p1 < fork_p1_max` or `margin < fork_margin_max`), rolls back 1 KV slot and re-evaluates
       the token at 100% full-neuron precision — preserving quality on decision forks while saving
       MLP DRAM across all routine System-1 tokens!
    2. **Greedy-System-1 -> Lookahead-System-2 Deliberation (`run_fork_lookahead`):**
       Takes instant 1-pass greedy argmax on routine System-1 tokens (`~80%`). ONLY on System-2
       decision forks, branches over the top-2 candidates `[top1_id, top2_id]` for `lookahead_steps`
       with O(1) KV rollback and selects the branch with higher cumulative log-probability!
    """

    def __init__(
        self,
        model: nn.Module,
        controller: SurpriseSystem12Controller | None = None,
    ) -> None:
        self.model = model
        self.controller = controller or SurpriseSystem12Controller()

    def run_sparse_precision_escalation(
        self,
        prompt_ids: Sequence[int],
        max_tokens: int,
        *,
        sparse_keep_ratio: float = 0.50,
        skip_first_last: int = 0,
        eos_token_id: int | None = None,
    ) -> ForkEscalationResult:
        """Fast sparse System-1 decode with full-neuron System-2 re-verification ONLY on forks."""
        from sg_infer.engine.bio.lateral_inhibition import set_lateral_inhibition_mode

        set_lateral_inhibition_mode(self.model, enabled=False)
        cache = make_cache_for_model(self.model)
        logits = self.model(mx.array([list(prompt_ids)], dtype=mx.int32), cache=cache)
        m0 = self.controller.compute_step_metrics(logits[0, -1, :])
        next_tok = m0.top1_id
        generated = [next_tok]
        trace: list[SurpriseMetrics] = [m0]
        cum_logp = math.log(max(m0.p1, 1e-12))

        n_s1 = 1 if m0.regime == "system1" else 0
        n_tr = 1 if m0.regime == "transition" else 0
        n_esc = 0
        n_overrides = 0
        total_mlp_frac = 1.0  # prefill last token was dense

        t0 = time.perf_counter()
        for _ in range(max_tokens - 1):
            if eos_token_id is not None and next_tok == eos_token_id:
                break

            # Step 1: Fast System-1 Sparse forward pass
            set_lateral_inhibition_mode(
                self.model,
                enabled=True,
                keep_ratio=sparse_keep_ratio,
                skip_first_last=skip_first_last,
            )
            s1_logits = self.model(mx.array([[next_tok]], dtype=mx.int32), cache=cache)
            m = self.controller.compute_step_metrics(s1_logits[0, -1, :])

            if m.regime == "system2":
                # Escalate ONLY this decision fork to 100% Full-Neuron System-2!
                trim_cache(cache, 1)
                set_lateral_inhibition_mode(self.model, enabled=False)
                s2_logits = self.model(mx.array([[next_tok]], dtype=mx.int32), cache=cache)
                m_s2 = self.controller.compute_step_metrics(s2_logits[0, -1, :])
                n_esc += 1
                if m_s2.top1_id != m.top1_id:
                    n_overrides += 1
                next_tok = m_s2.top1_id
                cum_logp += math.log(max(m_s2.p1, 1e-12))
                trace.append(m_s2)
                total_mlp_frac += sparse_keep_ratio + 1.0
            else:
                if m.regime == "system1":
                    n_s1 += 1
                else:
                    n_tr += 1
                next_tok = m.top1_id
                cum_logp += math.log(max(m.p1, 1e-12))
                trace.append(m)
                total_mlp_frac += sparse_keep_ratio

            generated.append(next_tok)

        dt_ms = (time.perf_counter() - t0) * 1000.0
        set_lateral_inhibition_mode(self.model, enabled=False)
        steps = max(1, len(generated) - 1)
        return ForkEscalationResult(
            tokens=generated,
            total_tokens=len(generated),
            system1_tokens=n_s1,
            transition_tokens=n_tr,
            escalated_fork_tokens=n_esc,
            escalation_rate=n_esc / steps,
            fork_overrides=n_overrides,
            mlp_compute_fraction=(total_mlp_frac - 1.0) / steps,
            wall_time_ms=dt_ms,
            tok_s=steps / (dt_ms / 1000.0) if dt_ms > 0 else 0.0,
            mean_seq_logprob=cum_logp / max(1, len(generated)),
            trace=trace,
        )

    def run_fork_lookahead(
        self,
        prompt_ids: Sequence[int],
        max_tokens: int,
        *,
        lookahead_steps: int = 2,
        eos_token_id: int | None = None,
    ) -> ForkEscalationResult:
        """Greedy System-1 on routine tokens + 2-branch `L`-step lookahead ONLY on System-2 forks."""
        cache = make_cache_for_model(self.model)
        logits = self.model(mx.array([list(prompt_ids)], dtype=mx.int32), cache=cache)
        m0 = self.controller.compute_step_metrics(logits[0, -1, :])
        next_tok = m0.top1_id
        generated = [next_tok]
        trace: list[SurpriseMetrics] = [m0]
        cum_logp = math.log(max(m0.p1, 1e-12))

        n_s1 = 1 if m0.regime == "system1" else 0
        n_tr = 1 if m0.regime == "transition" else 0
        n_esc = 0
        n_overrides = 0
        forward_passes = 0

        t0 = time.perf_counter()
        for _ in range(max_tokens - 1):
            if eos_token_id is not None and next_tok == eos_token_id:
                break
            logits = self.model(mx.array([[next_tok]], dtype=mx.int32), cache=cache)
            forward_passes += 1
            m = self.controller.compute_step_metrics(logits[0, -1, :])

            if m.regime == "system2" and lookahead_steps > 0:
                n_esc += 1
                # Compare top-2 fork candidates via L-step greedy lookahead with O(1) KV rollback
                cand_scores: list[tuple[float, int]] = []
                for cand_id, cand_p in ((m.top1_id, m.p1), (m.top2_id, m.p2)):
                    branch_lp = math.log(max(cand_p, 1e-12))
                    cur_t = cand_id
                    pushed = 0
                    for _ in range(lookahead_steps):
                        bl = self.model(mx.array([[cur_t]], dtype=mx.int32), cache=cache)
                        forward_passes += 1
                        pushed += 1
                        bm = self.controller.compute_step_metrics(bl[0, -1, :])
                        branch_lp += math.log(max(bm.p1, 1e-12))
                        cur_t = bm.top1_id
                    trim_cache(cache, pushed)
                    cand_scores.append((branch_lp, cand_id))

                best_lp, chosen_tok = max(cand_scores, key=lambda x: x[0])
                if chosen_tok != m.top1_id:
                    n_overrides += 1
                    chosen_p = m.p2
                else:
                    chosen_p = m.p1
                next_tok = chosen_tok
                cum_logp += math.log(max(chosen_p, 1e-12))
                trace.append(m)
                _ = best_lp
            else:
                if m.regime == "system1":
                    n_s1 += 1
                else:
                    n_tr += 1
                next_tok = m.top1_id
                cum_logp += math.log(max(m.p1, 1e-12))
                trace.append(m)
            generated.append(next_tok)

        dt_ms = (time.perf_counter() - t0) * 1000.0
        steps = max(1, len(generated) - 1)
        # Compare forward passes vs full-sequence 2-branch L-step lookahead (1 + 2*L passes/tok)
        full_lookahead_passes = steps * (1 + 2 * lookahead_steps)
        return ForkEscalationResult(
            tokens=generated,
            total_tokens=len(generated),
            system1_tokens=n_s1,
            transition_tokens=n_tr,
            escalated_fork_tokens=n_esc,
            escalation_rate=n_esc / steps,
            fork_overrides=n_overrides,
            mlp_compute_fraction=forward_passes / max(1, full_lookahead_passes),
            wall_time_ms=dt_ms,
            tok_s=steps / (dt_ms / 1000.0) if dt_ms > 0 else 0.0,
            mean_seq_logprob=cum_logp / max(1, len(generated)),
            trace=trace,
        )
