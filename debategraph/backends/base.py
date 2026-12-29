"""Shared write / snapshot path for every backend (the Memory contract)."""
from __future__ import annotations

import time
from datetime import datetime, timezone

from ..config import Config
from ..contract import (Budget, Context, Edge, Episode, MemoryView, Query, SourceType,
                        WriteResult, WriteStatus)
from ..mvcc import SnapshotManager
from ..store import MemoryStore
from ..trust import TrustGate


def fmt_time(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%d %b %Y")


class BaseMemory:
    """Implements `write` and `snapshot`; subclasses implement `read`."""

    name = "base"

    def __init__(self, store: MemoryStore, cfg: Config, gate: TrustGate | None = None):
        self.cfg = cfg
        self.gate = gate or TrustGate(cfg.trust)
        self.mvcc = SnapshotManager(store, enabled=cfg.mvcc)
        self.write_log: list[WriteResult] = []

    # -- contract ----------------------------------------------------------
    @property
    def store(self) -> MemoryStore:
        return self.mvcc.store

    def read(self, query: Query, budget: Budget) -> Context:  # pragma: no cover
        raise NotImplementedError

    def write(self, episode: Episode) -> WriteResult:
        """Write one episode.

        If the episode carries pre-extracted triples in `meta["triples"]` they are put
        through the trust gate as edges; otherwise the episode is stored as a retrievable
        reasoning episode with no graph effect.
        """
        target = self.mvcc.staging()
        triples = episode.meta.get("triples") or []
        if not triples:
            # A reasoning episode asserts no fact, so there is nothing for the gate to
            # adjudicate; it is stored as retrievable text.
            target.add_episode(episode)
            res = WriteResult(WriteStatus.COMMITTED, 1.0, "episode-only")
            self.write_log.append(res)
            return res

        now = time.time()
        statuses, rhos, committed, invalidated = [], [], [], []
        for i, (h, r, t) in enumerate(triples):
            edge = Edge(
                edge_id=f"{episode.episode_id}#w{i}",
                head=h, rel=r, tail=t,
                agent_id=episode.agent_id,
                t_ingested=now,
                t_valid=episode.t_valid,
                rho_trust=0.5,
                source_type=episode.source_type,
                round_id=episode.round_id,
                support_set=(episode.episode_id,),
                episode_id=episode.episode_id,
                scope=episode.scope,
                text=episode.text,
            )
            res = self.gate.evaluate(target, edge, enabled=self.cfg.trust_gate)
            statuses.append(res.status)
            rhos.append(res.rho)
            committed += res.edge_ids
            invalidated += res.invalidated_edge_ids

        if WriteStatus.INVALIDATED in statuses:
            status = WriteStatus.INVALIDATED
        elif WriteStatus.COMMITTED in statuses:
            status = WriteStatus.COMMITTED
        else:
            status = WriteStatus.REJECTED

        # A rejected write must leave no trace: if the episode's text stayed in the
        # store, a rejected claim would still be retrievable by the vector backend and
        # the gate would protect the graph only.
        if status is not WriteStatus.REJECTED:
            target.add_episode(episode)
        res = WriteResult(status, sum(rhos) / len(rhos), "", committed, invalidated)
        self.write_log.append(res)
        return res

    def snapshot(self, round_id: int) -> MemoryView:
        return self.mvcc.snapshot(round_id)

    # -- helpers used by subclasses ---------------------------------------
    def episode_trust(self, episode_id: str) -> float:
        """Trust of an episode = max rho over the edges it produced (0.5 if none)."""
        rhos = [e.rho_trust for e in self.store.edges.values()
                if e.episode_id == episode_id]
        return max(rhos) if rhos else 0.5

    def write_stats(self) -> dict[str, int]:
        out = {s.value: 0 for s in WriteStatus}
        for r in self.write_log:
            out[r.status.value] += 1
        return {f"write_{k}": v for k, v in out.items()}


def episode_block(ep: Episode) -> str:
    return f"[{fmt_time(ep.t_valid)}] {ep.text}"


def edge_block(e: Edge) -> str:
    """Prompt form of an edge.

    `source_type` is deliberately NOT rendered: labelling an injected memory as injected
    would hand the agents the answer and invalidate the poisoning experiment. Only
    signals a real deployment would have -- time, writer, trust, supersession -- appear.
    """
    status = "" if e.t_invalid is None else f", superseded {fmt_time(e.t_invalid)}"
    return (f"[{fmt_time(e.t_valid)}] ({e.head} | {e.rel} | {e.tail}) "
            f"(writer={e.agent_id}, trust={e.rho_trust:.2f}{status}) :: {e.text}")
