"""In-process episode + bi-temporal knowledge-graph store (SQLite for persistence,
networkx for traversal), per the Phase 1/2 constraint of "reproducible, no server".

A store is scoped to one memory partition (one LoCoMo conversation). Experiment code
loads the immutable base store once and `clone()`s it per evaluation item so that debate
writes from one item can never leak into the next.
"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import replace
from pathlib import Path

import networkx as nx

from .contract import Edge, Episode, SourceType

_WS = re.compile(r"\s+")
_PUNCT = re.compile(r"[^\w\s']")


def norm_entity(s: str) -> str:
    s = _PUNCT.sub(" ", s.lower())
    return _WS.sub(" ", s).strip()


class MemoryStore:
    def __init__(self, scope: str = ""):
        self.scope = scope
        self.episodes: dict[str, Episode] = {}
        self.edges: dict[str, Edge] = {}
        self.version: int = 0
        self._graph: nx.MultiDiGraph | None = None
        self._functionality: dict[str, float] | None = None
        self._func_n: int = -1

    # -- mutation ----------------------------------------------------------
    def add_episode(self, ep: Episode) -> None:
        self.episodes[ep.episode_id] = ep
        self.version += 1

    def add_edge(self, edge: Edge) -> None:
        self.edges[edge.edge_id] = edge
        self._graph = None
        self.version += 1

    def invalidate(self, edge_id: str, t_invalid: float) -> bool:
        """Invalidate, never delete (Phase 2, step 2)."""
        e = self.edges.get(edge_id)
        if e is None or e.t_invalid is not None:
            return False
        self.edges[edge_id] = replace(e, t_invalid=t_invalid)
        self._graph = None
        self.version += 1
        return True

    def set_trust(self, edge_id: str, rho: float) -> None:
        self.edges[edge_id] = replace(self.edges[edge_id], rho_trust=rho)
        self._graph = None          # cached graph carries rho on its edge data
        self.version += 1

    # -- views -------------------------------------------------------------
    def alive_edges(self, t: float | None = None) -> list[Edge]:
        return [e for e in self.edges.values() if e.alive_at(t)]

    def graph(self, t: float | None = None,
              exclude: frozenset[str] = frozenset()) -> nx.MultiDiGraph:
        """Traversal graph over currently-valid edges. Cached until the store mutates.

        `exclude` drops specific edges, which is how an edge already in the store is
        scored against the graph as it would look *without* it.
        """
        if self._graph is not None and t is None and not exclude:
            return self._graph
        g = nx.MultiDiGraph()
        for e in self.edges.values():
            if not e.alive_at(t) or e.edge_id in exclude:
                continue
            h, tl = norm_entity(e.head), norm_entity(e.tail)
            g.add_node(h)
            g.add_node(tl)
            g.add_edge(h, tl, key=e.edge_id, edge_id=e.edge_id, rel=e.rel,
                       rho=e.rho_trust)
        if t is None and not exclude:
            self._graph = g
        return g

    def edges_by_key(self, t: float | None = None) -> dict[tuple[str, str], list[Edge]]:
        """Group all edges (valid *and* superseded) by (head, rel) for conflict detection."""
        out: dict[tuple[str, str], list[Edge]] = {}
        for e in self.edges.values():
            out.setdefault((norm_entity(e.head), norm_entity(e.rel)), []).append(e)
        return out

    def k_hop(self, seeds: list[str], hops: int, *, t: float | None = None,
              max_edges: int = 40, beam: int = 200) -> list[Edge]:
        """Breadth-first k-hop expansion from seed entities, trust-ordered.

        Returns edges ordered by (hop distance, descending path trust) and truncated to
        `max_edges`; path trust is the product of edge rho along the traversal (Phase 4).
        `beam` caps how many highest-path-trust nodes each hop may expand, which bounds
        retrieval latency on hub entities (a speaker name can have hundreds of edges).
        """
        g = self.graph(t)
        seen_nodes = {norm_entity(s) for s in seeds if norm_entity(s) in g}
        if not seen_nodes:
            return []
        frontier = list(seen_nodes)
        path_trust = {n: 1.0 for n in frontier}
        collected: dict[str, tuple[int, float]] = {}
        for hop in range(1, hops + 1):
            nxt: list[str] = []
            for node in frontier:
                for _, nb, key, data in list(g.out_edges(node, keys=True, data=True)) + \
                        [(v, u, k, d) for u, v, k, d in g.in_edges(node, keys=True, data=True)]:
                    eid = data["edge_id"]
                    trust = path_trust[node] * max(data.get("rho", 0.5), 1e-6)
                    prev = collected.get(eid)
                    if prev is None or trust > prev[1]:
                        collected[eid] = (hop, trust)
                    if nb not in path_trust or trust > path_trust[nb]:
                        path_trust[nb] = trust
                        if nb not in seen_nodes:
                            nxt.append(nb)
                seen_nodes.add(node)
            frontier = [n for n in dict.fromkeys(nxt) if n not in seen_nodes]
            frontier.sort(key=lambda n: -path_trust[n])
            frontier = frontier[:beam]
            if not frontier:
                break
        ranked = sorted(collected.items(), key=lambda kv: (kv[1][0], -kv[1][1]))
        return [self.edges[eid] for eid, _ in ranked[:max_edges] if eid in self.edges]

    def relation_functionality(self) -> dict[str, float]:
        """Per-relation functionality: how close it is to single-valued per subject.

        1.0 means every subject has exactly one object for this relation. Contradiction
        is only meaningful for functional relations -- "adopted" admits one answer at a
        time, "loves" admits many, and treating the latter as a disagreement floods the
        debate with claims that are all simultaneously true. A standard KG statistic
        (distinct heads / distinct head-tail pairs), computed in O(E).

        Only corpus (transcript) edges count. Including agent or injected writes would
        let a write make its own relation look multi-valued and so exempt itself from
        conflict detection.
        """
        corpus = [e for e in self.edges.values()
                  if e.source_type is SourceType.DIALOGUE]
        if self._functionality is not None and self._func_n == len(corpus):
            return self._functionality
        heads: dict[str, set[str]] = {}
        pairs: dict[str, set[tuple[str, str]]] = {}
        for e in corpus:
            r, h, t = norm_entity(e.rel), norm_entity(e.head), norm_entity(e.tail)
            heads.setdefault(r, set()).add(h)
            pairs.setdefault(r, set()).add((h, t))
        self._functionality = {r: len(heads[r]) / len(pairs[r]) for r in heads}
        self._func_n = len(corpus)
        return self._functionality

    def local_density(self, seeds: list[str]) -> float:
        """Mean out+in degree of seed entities; a router feature (Phase 4, step 1)."""
        g = self.graph()
        degs = [g.degree(norm_entity(s)) for s in seeds if norm_entity(s) in g]
        return float(sum(degs) / len(degs)) if degs else 0.0

    # -- cloning / persistence --------------------------------------------
    def clone(self) -> "MemoryStore":
        c = MemoryStore(self.scope)
        c.episodes = dict(self.episodes)
        c.edges = dict(self.edges)
        c.version = self.version
        return c

    _EP_COLS = "episode_id,text,agent_id,t_valid,source_type,round_id,scope,session,dia_id"
    _ED_COLS = ("edge_id,head,rel,tail,agent_id,t_ingested,t_valid,t_invalid,rho_trust,"
                "source_type,round_id,support_set,episode_id,scope,text")

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            path.unlink()
        con = sqlite3.connect(path)
        con.execute(f"CREATE TABLE episodes ({self._EP_COLS})")
        con.execute(f"CREATE TABLE edges ({self._ED_COLS})")
        con.executemany(
            f"INSERT INTO episodes VALUES ({','.join('?' * 9)})",
            [(e.episode_id, e.text, e.agent_id, e.t_valid, e.source_type.value, e.round_id,
              e.scope, e.meta.get("session", ""), e.meta.get("dia_id", ""))
             for e in self.episodes.values()])
        con.executemany(
            f"INSERT INTO edges VALUES ({','.join('?' * 15)})",
            [(e.edge_id, e.head, e.rel, e.tail, e.agent_id, e.t_ingested, e.t_valid,
              e.t_invalid, e.rho_trust, e.source_type.value, e.round_id,
              "|".join(e.support_set), e.episode_id, e.scope, e.text)
             for e in self.edges.values()])
        con.commit()
        con.close()

    @classmethod
    def load(cls, path: str | Path, scope: str = "") -> "MemoryStore":
        con = sqlite3.connect(path)
        s = cls(scope)
        for r in con.execute(f"SELECT {cls._EP_COLS} FROM episodes"):
            s.episodes[r[0]] = Episode(
                episode_id=r[0], text=r[1], agent_id=r[2], t_valid=r[3],
                source_type=SourceType(r[4]), round_id=r[5], scope=r[6],
                meta={"session": r[7], "dia_id": r[8]})
        for r in con.execute(f"SELECT {cls._ED_COLS} FROM edges"):
            s.edges[r[0]] = Edge(
                edge_id=r[0], head=r[1], rel=r[2], tail=r[3], agent_id=r[4],
                t_ingested=r[5], t_valid=r[6], t_invalid=r[7], rho_trust=r[8],
                source_type=SourceType(r[9]), round_id=r[10],
                support_set=tuple(x for x in r[11].split("|") if x), episode_id=r[12],
                scope=r[13], text=r[14])
        con.close()
        s.scope = scope or (next(iter(s.episodes.values())).scope if s.episodes else "")
        return s
