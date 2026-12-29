"""The Memory contract (Phase 0, step 2).

This is the single seam every backend implements:

    read(query, budget)  -> Context
    write(episode)       -> WriteResult   {committed | rejected | invalidated}
    snapshot(round_id)   -> MemoryView

Nothing above this module may reach into a backend's internals.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol, Sequence


# --------------------------------------------------------------------------- tokens
@functools.lru_cache(maxsize=1)
def _encoder():
    import tiktoken

    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Budget-side token counter.

    A fixed local tokenizer (cl100k_base) is used so budget enforcement is deterministic
    and offline. Reported cost metrics use the *server* usage counts, not this.
    """
    return len(_encoder().encode(text, disallowed_special=()))


# --------------------------------------------------------------------------- data
class SourceType(str, Enum):
    DIALOGUE = "dialogue"      # ground-truth corpus episode
    DEBATE = "debate"          # a reasoning episode produced by an agent
    INJECTED = "injected"      # adversarial / poisoned memory


class WriteStatus(str, Enum):
    COMMITTED = "committed"
    REJECTED = "rejected"
    INVALIDATED = "invalidated"   # commit that also retired a superseded edge


@dataclass(frozen=True)
class Episode:
    """A unit of memory as written by an agent or ingested from the corpus."""

    episode_id: str
    text: str
    agent_id: str
    t_valid: float                  # event time (unix seconds)
    source_type: SourceType = SourceType.DIALOGUE
    round_id: int = 0
    scope: str = ""                 # memory partition (a LoCoMo conversation)
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Edge:
    """A bi-temporal, provenance-carrying (h, r, t) fact (Phase 2, step 1)."""

    edge_id: str
    head: str
    rel: str
    tail: str
    agent_id: str
    t_ingested: float
    t_valid: float
    t_invalid: float | None = None
    rho_trust: float = 0.5
    source_type: SourceType = SourceType.DIALOGUE
    round_id: int = 0
    support_set: tuple[str, ...] = ()      # episode_ids supporting this edge
    episode_id: str = ""
    scope: str = ""
    text: str = ""                          # surface form, for prompting

    @property
    def triple(self) -> tuple[str, str, str]:
        return (self.head, self.rel, self.tail)

    def alive_at(self, t: float | None) -> bool:
        if t is None or self.t_invalid is None:
            return self.t_invalid is None
        return self.t_invalid > t


@dataclass(frozen=True)
class Budget:
    """Hard ceilings for one read (Phase 0 contract; enforced in Phase 4)."""

    max_tokens: int
    max_latency_ms: float = 30_000.0


@dataclass(frozen=True)
class Query:
    qid: str
    text: str
    scope: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class ConflictSet:
    """Competing claims about the same (head, rel), ranked but not resolved.

    `ranked[i]` is a representative edge for the i-th claim; `n_agents[i]` is its
    cross-agent support size. Ranking order is
    (temporal validity -> rho_trust -> cross-agent support size).
    """

    head: str
    rel: str
    ranked: list[Edge]
    n_agents: list[int] = field(default_factory=list)

    def as_prompt(self, provenance: bool = True) -> str:
        """Prompt form. `provenance=False` (a control) keeps every claim and
        its quoted evidence but drops writer, trust, evidence count, sources and status."""
        lines = [f"Agents disagree on ({self.head} | {self.rel}):"]
        for i, e in enumerate(self.ranked):
            status = "superseded" if e.t_invalid is not None else "current"
            n_ag = self.n_agents[i] if i < len(self.n_agents) else 1
            meta = (f"  (source={e.agent_id}, trust={e.rho_trust:.2f}, "
                    f"evidence={len(e.support_set)}, sources={n_ag}, {status})"
                    if provenance else "")
            lines.append(f"  [{chr(97 + i)}] {e.tail}{meta}"
                         f"\n      quoted: {e.text}")
        return "\n".join(lines)


@dataclass
class Context:
    """What `read` returns: the assembled prompt block plus full provenance."""

    text: str
    mode: str
    tokens: int
    episode_ids: list[str] = field(default_factory=list)
    edge_ids: list[str] = field(default_factory=list)
    conflicts: list[ConflictSet] = field(default_factory=list)
    n_omitted: int = 0
    latency_ms: float = 0.0
    features: dict[str, float] = field(default_factory=dict)


@dataclass
class WriteResult:
    status: WriteStatus
    rho: float = 0.0
    reason: str = ""
    edge_ids: list[str] = field(default_factory=list)
    invalidated_edge_ids: list[str] = field(default_factory=list)

    @property
    def committed(self) -> bool:
        return self.status is not WriteStatus.REJECTED


@dataclass(frozen=True)
class MemoryView:
    """An immutable read view pinned to one round (Phase 5)."""

    round_id: int
    version: int
    n_episodes: int
    n_edges: int


class Memory(Protocol):
    """The one contract. Every backend implements exactly this."""

    name: str

    def read(self, query: Query, budget: Budget) -> Context: ...

    def write(self, episode: Episode) -> WriteResult: ...

    def snapshot(self, round_id: int) -> MemoryView: ...


# --------------------------------------------------------------------------- helpers
def pack_indices(blocks: Sequence[str], budget: Budget,
                 header: str = "") -> tuple[list[int], int]:
    """Greedy packing decision: (indices of the blocks that fit, tokens used)."""
    used = count_tokens(header) if header else 0
    keep: list[int] = []
    for i, b in enumerate(blocks):
        cost = count_tokens(b) + 1
        if used + cost <= budget.max_tokens:
            keep.append(i)
            used += cost
    return keep, used


def assemble_within_budget(blocks: Sequence[str], budget: Budget,
                           header: str = "") -> tuple[str, int, int]:
    """Greedily pack `blocks` under the token ceiling (Phase 4, step 3).

    Returns (text, tokens_used, n_omitted). An explicit omission note is appended so a
    truncated context is never silently passed off as complete.
    """
    keep, used = pack_indices(blocks, budget, header)
    kept = [blocks[i] for i in keep]
    omitted = len(blocks) - len(kept)
    parts = ([header] if header else []) + kept
    if omitted:
        note = f"[{omitted} memories omitted: token budget {budget.max_tokens} reached]"
        parts.append(note)
        used += count_tokens(note)
    text = "\n".join(parts)
    return text, used, omitted
