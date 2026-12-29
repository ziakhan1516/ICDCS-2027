"""Phase 0, step 4 -- full-context baseline memory.

Every episode in scope is dumped into the prompt in chronological order. No retrieval.
This fixes the accuracy ceiling and the cost ceiling that everything else is measured
against.
"""
from __future__ import annotations

import time

from ..contract import Budget, Context, Query, assemble_within_budget
from .base import BaseMemory, episode_block


class FullContextMemory(BaseMemory):
    name = "full_context"

    def read(self, query: Query, budget: Budget) -> Context:
        t0 = time.perf_counter()
        eps = sorted(self.store.episodes.values(), key=lambda e: (e.t_valid, e.episode_id))
        blocks = [episode_block(e) for e in eps]
        text, tokens, omitted = assemble_within_budget(
            blocks, budget, header="Conversation memory (complete):")
        kept = len(blocks) - omitted
        return Context(
            text=text, mode="full_context", tokens=tokens,
            episode_ids=[e.episode_id for e in eps[:kept]],
            n_omitted=omitted,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            features={"n_episodes": float(len(eps))},
        )
