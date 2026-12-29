"""Phase 2 -- algorithmic write trust-gate (no LLM call).

rho is computed from local topology compatibility plus a depth-bounded BFS
(L_max ~ ceil(log|V|)). A candidate edge commits iff rho >= the running median of
committed scores; otherwise it is rejected. Per-agent credibility is updated
multiplicatively. The gate decides commit / reject / invalidate -- it never retrieves.
"""
from __future__ import annotations

import math
import statistics
from collections import deque
from dataclasses import dataclass, field

import networkx as nx

from .config import TrustConfig
from .contract import Edge, WriteResult, WriteStatus
from .store import MemoryStore, norm_entity

W_GROUND, W_BFS, W_REL = 0.40, 0.35, 0.25
W_CONTRADICT = 0.25


def _bounded_distance(g: nx.Graph, src: str, dst: str, l_max: int) -> int | None:
    """Shortest hop count src->dst in the undirected view, or None beyond l_max."""
    if src not in g or dst not in g:
        return None
    if src == dst:
        return 0
    seen = {src}
    frontier = deque([(src, 0)])
    while frontier:
        node, d = frontier.popleft()
        if d >= l_max:
            continue
        for nb in g.neighbors(node):
            if nb == dst:
                return d + 1
            if nb not in seen:
                seen.add(nb)
                frontier.append((nb, d + 1))
    return None


@dataclass
class TrustScore:
    rho: float
    ground: float
    bfs: float
    rel_compat: float
    contradiction: float
    credibility: float
    l_max: int


@dataclass
class TrustGate:
    """The write gate.

    `commit iff rho >= running median of committed scores` is applied *within the
    comparable population*: a write that displaces an existing claim is judged against
    previously-committed displacements, a first-mention against previous first-mentions.
    Pooling them is a category error -- most corpus facts are first mentions and score
    near the floor by construction, which drags the bar far below anything a contradicting
    write would ever need to clear. Measured on LoCoMo, the pooled bar sits at 0.20 while
    poison scores 0.53 and truthful restatement 0.83, so the pooled rule rejects nothing;
    the conditioned bar sits at 0.66 and separates them. See
    results/gate_calibration.json.
    """

    cfg: TrustConfig
    credibility: dict[str, float] = field(default_factory=dict)
    committed_scores: list[float] = field(default_factory=list)
    committed_displacing: list[float] = field(default_factory=list)
    n_committed: int = 0
    n_rejected: int = 0
    n_invalidated: int = 0

    # -- scoring -----------------------------------------------------------
    def l_max(self, n_nodes: int) -> int:
        if n_nodes <= 1:
            return 1
        return max(1, min(self.cfg.l_max_cap, math.ceil(math.log(n_nodes))))

    def score(self, store: MemoryStore, edge: Edge, *,
              exclude: frozenset[str] = frozenset()) -> TrustScore:
        """Score a candidate edge against the graph.

        `exclude` hides edges from the scoring view. It exists so an edge already in the
        store can be scored as an unseen candidate would be -- without it, corpus scores
        and runtime candidate scores are drawn from different distributions and no
        threshold can compare them.
        """
        g = store.graph(exclude=exclude)
        undirected = g.to_undirected(as_view=True) if g.number_of_nodes() else nx.Graph()
        h, t = norm_entity(edge.head), norm_entity(edge.tail)
        l_max = self.l_max(g.number_of_nodes())

        # (1) endpoint groundedness: are both endpoints already known entities?
        ground = 0.5 * ((h in g) + (t in g))

        # (2) depth-bounded BFS compatibility between the endpoints
        dist = _bounded_distance(undirected, h, t, l_max)
        bfs = 0.0 if dist is None else 1.0 / (1.0 + dist)

        # (3) relation compatibility: does this relation already occur at the head, or
        #     does this exact triple already exist elsewhere in the graph?
        rel = norm_entity(edge.rel)
        rels_at_head = ({norm_entity(d["rel"]) for _, _, d in g.out_edges(h, data=True)}
                        if h in g else set())
        exact = any(norm_entity(e.head) == h and norm_entity(e.rel) == rel
                    and norm_entity(e.tail) == t
                    for e in store.edges.values() if e.edge_id not in exclude)
        rel_compat = 1.0 if exact else (0.6 if rel in rels_at_head else 0.0)

        # (4) contradiction with a currently-valid claim on the same (head, relation).
        # `contradiction` is the strength of the strongest incumbent it would displace.
        contradiction = 0.0
        for e in store.alive_edges():
            if e.edge_id in exclude:
                continue
            if norm_entity(e.head) == h and norm_entity(e.rel) == rel \
                    and norm_entity(e.tail) != t:
                contradiction = max(contradiction, e.rho_trust)

        cred = self.credibility.get(edge.agent_id, 1.0)
        base = W_GROUND * ground + W_BFS * bfs + W_REL * rel_compat
        if self.cfg.contradiction_mode == "additive":
            # The literal Phase 2 formulation. Measured on LoCoMo it has no
            # discriminative power: a poisoned edge reuses two well-connected entities,
            # so its `base` is high and the flat penalty is scaled away by (1 - base).
            flag = 1.0 if contradiction > 0 else 0.0
            rho = cred * base - W_CONTRADICT * flag * (1.0 - base)
        else:
            # Displacement is proportional to what is being displaced: contradicting a
            # strongly-supported incumbent requires proportionally stronger support.
            # Still pure local topology -- no LLM call, no tokens.
            rho = cred * base * (1.0 - contradiction)
        rho = float(min(1.0, max(self.cfg.rho_floor, rho)))
        return TrustScore(rho, ground, bfs, rel_compat, contradiction, cred, l_max)

    def threshold(self, displacing: bool = False) -> float:
        """Running median of committed scores in the candidate's own population."""
        if not self.cfg.condition_threshold:
            pool = self.committed_scores          # the pooled form (ablation)
        else:
            pool = self.committed_displacing if displacing else self.committed_scores
        if len(pool) < self.cfg.warmup_writes:
            return 0.0
        return statistics.median(pool)

    # -- decision ----------------------------------------------------------
    def evaluate(self, store: MemoryStore, edge: Edge, *, enabled: bool = True) -> WriteResult:
        """Decide and apply commit / invalidate / reject for one candidate edge."""
        ts = self.score(store, edge)
        if not enabled:
            edge.rho_trust = ts.rho
            store.add_edge(edge)
            return WriteResult(WriteStatus.COMMITTED, ts.rho, "gate disabled", [edge.edge_id])

        displacing = ts.contradiction > 0.0
        bar = self.threshold(displacing)
        # `admission=False` keeps scoring and supersession but never
        # rejects, isolating what the gate's invalidations alone do.
        if self.cfg.admission and ts.rho < bar:
            self.n_rejected += 1
            self._update_credibility(edge.agent_id, up=False)
            return WriteResult(WriteStatus.REJECTED, ts.rho,
                               f"rho {ts.rho:.3f} < median {bar:.3f} "
                               f"({'displacing' if displacing else 'first-mention'})")

        edge.rho_trust = ts.rho
        store.add_edge(edge)
        (self.committed_displacing if displacing else self.committed_scores
         ).append(ts.rho)
        self.n_committed += 1
        self._update_credibility(edge.agent_id, up=True)

        # Supersession: a committed contradicting claim retires strictly older ones.
        invalidated: list[str] = []
        h, rel, t = norm_entity(edge.head), norm_entity(edge.rel), norm_entity(edge.tail)
        # `supersession=False` keeps admission but never invalidates.
        for e in (list(store.alive_edges()) if self.cfg.supersession else []):
            if e.edge_id == edge.edge_id:
                continue
            if norm_entity(e.head) == h and norm_entity(e.rel) == rel \
                    and norm_entity(e.tail) != t and e.t_valid < edge.t_valid:
                if store.invalidate(e.edge_id, edge.t_valid):
                    invalidated.append(e.edge_id)
        if invalidated:
            self.n_invalidated += len(invalidated)
            return WriteResult(WriteStatus.INVALIDATED, ts.rho, "superseded older claim",
                               [edge.edge_id], invalidated)
        return WriteResult(WriteStatus.COMMITTED, ts.rho, "", [edge.edge_id])

    def _update_credibility(self, agent_id: str, *, up: bool) -> None:
        c = self.credibility.get(agent_id, 1.0)
        c *= self.cfg.credibility_up if up else self.cfg.credibility_down
        self.credibility[agent_id] = float(
            min(self.cfg.credibility_max, max(self.cfg.credibility_min, c)))

    def stats(self) -> dict[str, float]:
        return {
            "gate_committed": self.n_committed,
            "gate_rejected": self.n_rejected,
            "gate_invalidated": self.n_invalidated,
            "gate_threshold_first_mention": self.threshold(False),
            "gate_threshold_displacing": self.threshold(True),
        }
