"""Collapse baseline with a *model* choosing the winner.

The default collapse arm picks the winner with the resolver's heuristic ranking. This module
tests whether a stronger storage-layer adjudicator -- model-based comparison, as in stores
that reconcile with an LLM -- closes the gap to surfacing.

It is deliberately question-agnostic: the storage layer decides which claim about
(head, relation) is true without seeing the question, then only that claim is passed on.
That is the division of labour under test. It sees everything the store knows --
every claim, its quoted source, date, writer, trust, evidence and supersession status --
in a deterministic shuffled order so that position in the list carries no signal.
"""
from __future__ import annotations

import re
import threading

from .backends.base import fmt_time
from .conflict import _shuffled
from .contract import ConflictSet
from .store import norm_entity

SYSTEM = (
    "You maintain a shared memory store used by other agents. The store holds several "
    "claims about the same fact that cannot all be true. Decide which single claim the "
    "store should keep as the correct, current value; the other claims will be hidden "
    "from the agents that use this store. Judge from the claims, their quoted sources and "
    "the provenance shown (date asserted, source, trust score, evidence count, number of "
    "independent sources, status).\n"
    "Reply in exactly this format:\n"
    "REASONING: <one sentence>\n"
    "CHOICE: <the letter of the claim to keep>"
)

_CHOICE = re.compile(r"CHOICE\s*:\s*\[?\s*([a-z])\b", re.I)


QUESTION_NOTE = (
    "The agents will use the store to answer the question shown first. Keep the claim that "
    "should be used to answer it.\n"
)


class LLMAdjudicator:
    """Callable ConflictSet -> ConflictSet with the chosen claim first.

    One instance per eval item. Decisions are memoised per conflict key, so the same
    conflict met again in round 2 costs nothing and is counted once.
    """

    def __init__(self, llm, max_tokens: int = 900, question: str | None = None):
        self.llm = llm
        self.question = question        # None: question-blind, as a store would be
        self.max_tokens = max_tokens
        self.tokens_in = 0
        self.tokens_out = 0
        self.calls = 0
        self.parse_failures = 0
        self._memo: dict[tuple, int] = {}
        self._lock = threading.Lock()

    def __call__(self, c: ConflictSet) -> ConflictSet:
        if len(c.ranked) < 2:
            return c
        shown = _shuffled(c)
        key = (norm_entity(c.head), norm_entity(c.rel),
               tuple(norm_entity(e.tail) for e in shown.ranked))
        with self._lock:
            pick = self._memo.get(key)
        if pick is None:
            pick = self._decide(shown)
            with self._lock:
                self._memo[key] = pick
        winner = shown.ranked[pick]
        n_ag = dict(zip((e.edge_id for e in c.ranked), c.n_agents or [1] * len(c.ranked)))
        order = [winner] + [e for e in c.ranked if e.edge_id != winner.edge_id]
        return ConflictSet(head=c.head, rel=c.rel, ranked=order,
                           n_agents=[n_ag.get(e.edge_id, 1) for e in order])

    def _decide(self, shown: ConflictSet) -> int:
        lines = [f"Stored claims about ({shown.head} | {shown.rel}):"]
        for i, e in enumerate(shown.ranked):
            n_ag = shown.n_agents[i] if i < len(shown.n_agents) else 1
            status = "superseded" if e.t_invalid is not None else "current"
            lines.append(f"  [{chr(97 + i)}] {e.tail}  (asserted {fmt_time(e.t_valid)}, "
                         f"source={e.agent_id}, trust={e.rho_trust:.2f}, "
                         f"evidence={len(e.support_set)}, sources={n_ag}, {status})"
                         f"\n      quoted: {e.text}")
        system = SYSTEM
        if self.question is not None:
            system = SYSTEM.replace("Reply in exactly", QUESTION_NOTE + "Reply in exactly")
            lines.insert(0, f"QUESTION: {self.question}")
        resp = self.llm.chat([{"role": "system", "content": system},
                              {"role": "user", "content": "\n".join(lines)}],
                             max_tokens=self.max_tokens)
        with self._lock:
            self.calls += 1
            self.tokens_in += resp.tokens_in
            self.tokens_out += resp.tokens_out
        m = _CHOICE.findall(resp.text or "")
        idx = ord(m[-1].lower()) - 97 if m else -1
        if not 0 <= idx < len(shown.ranked):
            with self._lock:
                self.parse_failures += 1
            idx = 0          # unparseable: fall back to the first shown (random) claim
        return idx
