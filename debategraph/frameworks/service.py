"""Phase 6, step 4 -- the memory as a service an external debate framework can call.

This is the whole surface an outside framework needs: open a session for a memory scope,
ask for a context block before each round, hand back what the agents said. It is the same
Memory contract underneath (`read`/`write`/`snapshot`); nothing framework-specific leaks
into `debategraph/`, and the external framework runs unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..backends import make_memory
from ..config import Config
from ..contract import Budget, Context, Episode, Query, SourceType, WriteResult
from ..embeddings import Encoder
from ..router import Router
from ..store import MemoryStore
from ..trust import TrustGate


@dataclass
class Session:
    """One question against one memory scope."""

    scope: str
    qid: str
    memory: object
    clock: float
    round_id: int = 0
    contexts: list[Context] = field(default_factory=list)
    writes: list[WriteResult] = field(default_factory=list)


class MemoryService:
    def __init__(self, cfg: Config, stores: dict[str, MemoryStore],
                 encoder: Encoder | None = None):
        self.cfg = cfg
        self.stores = stores
        self.encoder = encoder
        self.gate = TrustGate(cfg.trust)
        self.router = Router(cfg.router)

    def open(self, scope: str, qid: str) -> Session:
        """A fresh, isolated memory for one question (clone -- no cross-item leakage)."""
        base = self.stores[scope]
        clock = max((e.t_valid for e in base.episodes.values()), default=0.0) + 86400.0
        memory = make_memory(self.cfg.backend, base.clone(), self.cfg, self.encoder,
                             self.gate, self.router)
        return Session(scope=scope, qid=qid, memory=memory, clock=clock)

    def begin_round(self, session: Session, question: str) -> str:
        """Advance to the next round and return the context block for the prompt."""
        session.round_id += 1
        session.memory.snapshot(session.round_id)
        ctx = session.memory.read(
            Query(qid=session.qid, text=question, scope=session.scope),
            Budget(self.cfg.budget.max_context_tokens, self.cfg.budget.max_latency_ms))
        session.contexts.append(ctx)
        return ctx.text

    def record(self, session: Session, agent_id: str, text: str) -> WriteResult:
        """Write one agent utterance back as a reasoning episode."""
        res = session.memory.write(Episode(
            episode_id=f"{session.qid}/r{session.round_id}/{agent_id}",
            text=f"{agent_id} (round {session.round_id}): {text}",
            agent_id=agent_id,
            t_valid=session.clock + session.round_id,
            source_type=SourceType.DEBATE,
            round_id=session.round_id,
            scope=session.scope,
        ))
        session.writes.append(res)
        return res

    def stats(self, session: Session) -> dict[str, float]:
        return {
            "context_tokens": sum(c.tokens for c in session.contexts),
            "retrieval_ms": sum(c.latency_ms for c in session.contexts),
            "modes": [c.mode for c in session.contexts],
            "n_conflicts": sum(len(c.conflicts) for c in session.contexts),
            "episode_ids": [e for c in session.contexts for e in c.episode_ids],
        }
