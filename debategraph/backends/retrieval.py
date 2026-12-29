"""Phase 1 Backends A/B and the Phase 4 router, in one parameterised read path.

Retrieval modes
    vector  -- ANN top-k over episode embeddings           (Backend A, "raw/vector")
    hop1    -- 1-hop traversal from seed entities          (Backend B, shallow)
    hopk    -- k-hop traversal from seed entities          (Backend B, "temporal KG")
    hybrid  -- vector top-k plus graph edges               (Phase 4 arm)

`make_memory` pins a mode for the Phase 1 "alone" measurements; the heuristic/bandit
router turns the choice into a per-query decision for Phase 4. Trust feeds retrieval:
vector scores are scaled by sqrt(rho) and paths are scored by the product of edge rho.
"""
from __future__ import annotations

import hashlib
import random
import re
import time
from dataclasses import replace

import numpy as np

from ..conflict import apply_policy, find_conflicts
from ..config import Config
from ..contract import (Budget, ConflictSet, Context, Edge, Episode, Query,
                        assemble_within_budget, count_tokens, pack_indices)
from ..embeddings import Encoder, VectorIndex
from ..router import Router, featurize
from ..store import MemoryStore, norm_entity
from ..trust import TrustGate
from .base import BaseMemory, edge_block, episode_block

_QUOTE_CHARS = 300
_STOP = {"the", "a", "an", "and", "or", "of", "to", "in", "on", "at", "for", "with",
         "what", "when", "where", "who", "whom", "which", "how", "why", "did", "do",
         "does", "is", "are", "was", "were", "has", "have", "had", "about", "that",
         "this", "it", "she", "he", "they", "her", "his", "their", "you", "i"}


def _short(text: str) -> str:
    return text if len(text) <= _QUOTE_CHARS else text[:_QUOTE_CHARS].rstrip() + "..."


class RetrievalMemory(BaseMemory):
    name = "retrieval"

    def __init__(self, store: MemoryStore, cfg: Config, encoder: Encoder,
                 gate: TrustGate | None = None, router: Router | None = None):
        super().__init__(store, cfg, gate)
        self.encoder = encoder
        self.router = router or Router(cfg.router)
        self._index: VectorIndex | None = None
        self._index_n = -1
        self._node_names: list[str] | None = None
        self._node_n = -1
        # Storage-layer LLM adjudicator for conflict.rank_mode == "llm".
        # A callable ConflictSet -> ConflictSet (winner first); set by the experiment.
        self.adjudicator = None
        self.last_features: dict[str, float] = {}
        self.last_mode: str = ""

    # -- indices -----------------------------------------------------------
    def _ensure_index(self) -> VectorIndex:
        eps = self.store.episodes
        if self._index is None or self._index_n != len(eps):
            ids = sorted(eps)
            vecs = self.encoder.encode([eps[i].text for i in ids])
            idx = VectorIndex(vecs.shape[1])
            idx.add(ids, vecs)
            self._index, self._index_n = idx, len(eps)
        return self._index

    def _ensure_nodes(self) -> list[str]:
        if self._node_names is None or self._node_n != len(self.store.edges):
            g = self.store.graph()
            names = [n for n in g.nodes if len(n) >= 3 and n not in _STOP]
            names.sort(key=lambda n: (-len(n), n))
            self._node_names, self._node_n = names, len(self.store.edges)
        return self._node_names

    # -- seeds -------------------------------------------------------------
    def lexical_seeds(self, question: str) -> list[str]:
        """Entities named in the question, longest-match first (cheap, pre-retrieval)."""
        q = " " + norm_entity(question) + " "
        seeds: list[str] = []
        for name in self._ensure_nodes():
            if len(seeds) >= self.cfg.retrieval.graph_seed_entities:
                break
            if re.search(rf"(?<![\w]){re.escape(name)}(?![\w])", q):
                if not any(name in s for s in seeds):
                    seeds.append(name)
        return seeds

    def _vector_seeds(self, question: str, k: int = 3) -> list[str]:
        hits = self._vector_hits(question, k)
        by_ep: dict[str, list[Edge]] = {}
        for e in self.store.edges.values():
            by_ep.setdefault(e.episode_id, []).append(e)
        seeds: list[str] = []
        for ep_id, _ in hits:
            for e in by_ep.get(ep_id, []):
                for node in (e.head, e.tail):
                    n = norm_entity(node)
                    if n and n not in seeds:
                        seeds.append(n)
        return seeds[:self.cfg.retrieval.graph_seed_entities]

    # -- retrieval primitives ---------------------------------------------
    def _vector_hits(self, question: str, k: int) -> list[tuple[str, float]]:
        index = self._ensure_index()
        qv = self.encoder.encode([question], is_query=True)[0]
        raw = index.search(qv, max(k * 3, k))
        if self.cfg.router.trust_weighting:
            raw = [(eid, s * float(np.sqrt(self.episode_trust(eid)))) for eid, s in raw]
        raw.sort(key=lambda x: -x[1])
        return raw[:k]

    def _graph_hits(self, seeds: list[str], hops: int, max_edges: int) -> list[Edge]:
        if not seeds:
            return []
        return self.store.k_hop(seeds, hops, max_edges=max_edges)

    def _by_similarity(self, question: str, edges: list[Edge], episodes: list[Episode]) -> list[str]:
        """Evidence lines in decreasing cosine similarity to the question (ties keep their order)."""
        texts = [f"{e.head} {e.rel} {e.tail}. {_short(e.text)}" for e in edges] \
            + [_short(e.text) for e in episodes]
        lines = [edge_block(_truncate_edge(e)) for e in edges] \
            + [episode_block(_truncate_ep(e)) for e in episodes]
        if not texts:
            return []
        # einsum instead of @: BLAS would load a second OpenMP runtime next to PyTorch's on Windows.
        sims = np.einsum("ij,j->i", self.encoder.encode(texts),
                         self.encoder.encode([question], is_query=True)[0])
        return [lines[i] for i in np.argsort(-sims, kind="stable")]

    def _sets_by_question(self, question: str, sets: list[ConflictSet]) -> list[ConflictSet]:
        """Conflict sets in decreasing similarity to the question. A set is as similar as its most similar claim."""
        if len(sets) < 2:
            return sets
        texts = [f"{e.head} {e.rel} {e.tail}. {_short(e.text)}" for c in sets for e in c.ranked]
        sims = iter(np.einsum("ij,j->i", self.encoder.encode(texts), self.encoder.encode([question], is_query=True)[0]))
        score = [max(next(sims) for _ in c.ranked) for c in sets]
        key = [(-s, norm_entity(c.head), norm_entity(c.rel)) for s, c in zip(score, sets)]
        return [sets[i] for i in sorted(range(len(sets)), key=key.__getitem__)]

    # -- contract ----------------------------------------------------------
    def read(self, query: Query, budget: Budget) -> Context:
        t0 = time.perf_counter()
        rcfg = self.cfg.retrieval

        seeds = self.lexical_seeds(query.text)
        density = self.store.local_density(seeds) if seeds else 0.0

        # Cheap conflict pre-pass: 1-hop around the seeds only.
        pre_edges = self._graph_hits(seeds, 1, rcfg.graph_max_edges) if seeds else []
        pre_conflicts = find_conflicts(self.store, pre_edges, self.cfg.conflict)

        feats = featurize(query.text, n_seeds=len(seeds), seed_density=density,
                          budget_tokens=budget.max_tokens,
                          max_budget_tokens=self.cfg.budget.max_context_tokens,
                          conflict_flag=bool(pre_conflicts),
                          use_provenance=self.cfg.router.provenance_features)
        mode = self.router.select(feats, budget.max_tokens)
        self.last_features, self.last_mode = feats, mode

        graph_seeds = seeds or (self._vector_seeds(query.text)
                                if mode != "vector" else [])

        episodes: list[Episode] = []
        edges: list[Edge] = []
        if mode == "vector":
            episodes = [self.store.episodes[i]
                        for i, _ in self._vector_hits(query.text, rcfg.vector_top_k)
                        if i in self.store.episodes]
        elif mode in ("hop1", "hopk"):
            hops = 1 if mode == "hop1" else rcfg.graph_hops
            edges = self._graph_hits(graph_seeds, hops, rcfg.graph_max_edges)
        elif mode == "hybrid":
            episodes = [self.store.episodes[i]
                        for i, _ in self._vector_hits(query.text, rcfg.hybrid_vector_k)
                        if i in self.store.episodes]
            edges = self._graph_hits(graph_seeds, rcfg.graph_hops,
                                     rcfg.hybrid_graph_edges)
        else:
            raise ValueError(f"unknown retrieval mode {mode!r}")

        # Conflicts over whatever this mode surfaced (edges directly, or the edges the
        # retrieved episodes produced).
        conflict_edges = list(edges)
        if episodes:
            ep_ids = {e.episode_id for e in episodes}
            conflict_edges += [e for e in self.store.edges.values()
                               if e.episode_id in ep_ids]
        if self.cfg.conflict.set_order == "question":
            every = find_conflicts(self.store, conflict_edges, replace(self.cfg.conflict, max_conflict_sets=10 ** 6))
            conflicts = self._sets_by_question(query.text, every)[:self.cfg.conflict.max_conflict_sets]
        else:
            conflicts = find_conflicts(self.store, conflict_edges, self.cfg.conflict)
        if self.cfg.conflict.rank_mode in ("llm", "llm_question", "oracle"):
            if self.adjudicator is None:
                raise RuntimeError(f"conflict.rank_mode={self.cfg.conflict.rank_mode!r} "
                                   "needs memory.adjudicator")
            conflicts = [self.adjudicator(c) for c in conflicts]
        surfaced, winners = apply_policy(conflicts, self.cfg.conflict)

        presentation = self.cfg.conflict.presentation
        if presentation not in ("policy", "flat", "mixed", "unresolved", "ranked", "ranked_retrieved"):
            raise ValueError(f"unknown conflict.presentation {presentation!r}")
        if presentation in ("flat", "mixed", "ranked", "ranked_retrieved") and not self.cfg.conflict.surface:
            raise ValueError(f"presentation={presentation!r} re-renders the surface arm; "
                             "set conflict.surface=True")

        ranked = presentation in ("ranked", "ranked_retrieved")
        blocks: list[str] = []
        set_at: dict[int, ConflictSet] = {}     # block index -> the conflict set it renders
        if presentation == "unresolved":
            # No resolver: contested claims stay ordinary evidence in retrieval order.
            seen_eids: set[str] = set()
            if edges:
                blocks.append("EVIDENCE:")
        elif ranked:
            # Question-aware selection with no notion of a conflict. `ranked` draws on the candidates
            # of the surface arm, completed keys included; `ranked_retrieved` only on what was retrieved.
            seen_eids = {e.edge_id for c in conflicts for e in c.ranked} if presentation == "ranked" else set()
            blocks = ["EVIDENCE:"] + self._by_similarity(
                query.text, [e for c in conflicts for e in c.ranked if seen_eids]
                + [e for e in edges if e.edge_id not in seen_eids], episodes)
        elif self.cfg.conflict.surface:
            # Treatment: the whole conflict set goes in, and its members are not
            # repeated below as ordinary evidence.
            seen_eids = {e.edge_id for c in conflicts for e in c.ranked}
            if surfaced:
                blocks.append("CONFLICTING MEMORIES (resolve these before answering):")
                set_at = {len(blocks) + i: c for i, c in enumerate(surfaced)}
                blocks += [c.as_prompt(provenance=self.cfg.conflict.render_provenance)
                           for c in surfaced]
                blocks.append("EVIDENCE:")
        else:
            # Control: collapse to the winner. Every losing claim must be suppressed,
            # otherwise the "collapse" condition still shows the disagreement.
            seen_eids = {e.edge_id for c in conflicts for e in c.ranked}
            if winners:
                blocks.append("EVIDENCE:")
                blocks += [edge_block(_truncate_edge(w)) for w in winners]

        for e in (() if ranked else edges):
            if e.edge_id not in seen_eids:
                blocks.append(edge_block(_truncate_edge(e)))
                seen_eids.add(e.edge_id)

        # In collapse mode the losing claim must not sneak back in as raw episode text.
        hidden_eps: set[str] = set()
        if not self.cfg.conflict.surface and presentation == "policy":
            keep = {w.edge_id for w in winners}
            hidden_eps = {e.episode_id for c in conflicts for e in c.ranked
                          if e.edge_id not in keep and e.episode_id}
        kept_eps = [e for e in episodes if e.episode_id not in hidden_eps]
        if not ranked:
            blocks += [episode_block(_truncate_ep(e)) for e in kept_eps]

        header = f"Memory retrieved via mode={mode} (budget {budget.max_tokens} tokens):"
        if set_at and presentation in ("flat", "mixed"):
            text, tokens, omitted = _flat_context(blocks, set_at, budget, header,
                                                  query.qid if presentation == "mixed" else None)
        else:
            text, tokens, omitted = assemble_within_budget(blocks, budget, header=header)

        return Context(
            text=text, mode=mode, tokens=tokens,
            episode_ids=[e.episode_id for e in kept_eps] +
                        [e.episode_id for e in edges if e.episode_id],
            edge_ids=[e.edge_id for e in edges],
            # The full ranking is always reported, in both arms: `surface` decides what
            # reaches the prompt, not what the resolver computed. Scoring the resolver
            # off `surfaced` would make the collapse arm look like a detection failure.
            conflicts=conflicts,
            n_omitted=omitted,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            features=feats,
        )


def _flat_context(blocks: list[str], set_at: dict[int, ConflictSet], budget: Budget,
                  header: str, mix_key: str | None) -> tuple[str, int, int]:
    """The evidence the surface arm would show, without telling the reader that it conflicts.

    Packing is decided on the surface rendering, so both arms hold the same claims, the same
    quoted sources and the same remaining evidence. Each contested claim is then written the
    way the collapse arm writes its winner.
    """
    keep, _ = pack_indices(blocks, budget, header)
    claims = [edge_block(e) for i in keep if i in set_at for e in set_at[i].ranked]
    last_set = max(set_at)                      # followed by the "EVIDENCE:" line
    rest = [blocks[i] for i in keep if i > last_set + 1]
    if mix_key is None:
        body = claims + rest
    else:
        rng = random.Random(int(hashlib.sha256(mix_key.encode("utf-8")).hexdigest()[:16], 16))
        body = list(rest)
        for c in claims:
            body.insert(rng.randint(0, len(body)), c)
    parts = [header, "EVIDENCE:", *body]
    omitted = len(blocks) - len(keep)
    if omitted:
        parts.append(f"[{omitted} memories omitted: token budget {budget.max_tokens} reached]")
    text = "\n".join(parts)
    return text, count_tokens(text), omitted


def _truncate_ep(e: Episode) -> Episode:
    from dataclasses import replace

    return replace(e, text=_short(e.text))


def _truncate_edge(e: Edge) -> Edge:
    from dataclasses import replace

    return replace(e, text=_short(e.text))


def make_memory(backend: str, store: MemoryStore, cfg: Config,
                encoder: Encoder | None = None, gate: TrustGate | None = None,
                router: Router | None = None) -> BaseMemory:
    """Instantiate the backend named in the config.

    `vector` and `graph` are the Phase 1 fixed-arm instantiations of the same read path;
    `hybrid` runs whatever router policy the config specifies.
    """
    from copy import deepcopy

    from .full_context import FullContextMemory

    if backend == "full_context":
        return FullContextMemory(store, cfg, gate)
    if encoder is None:
        raise ValueError(f"backend {backend!r} requires an encoder")

    cfg = deepcopy(cfg)
    if backend == "vector":
        cfg.router.mode, cfg.router.fixed_arm = "fixed", "vector"
        router = None
    elif backend == "graph":
        cfg.router.mode, cfg.router.fixed_arm = "fixed", "hopk"
        router = None
    elif backend == "hybrid":
        pass          # router policy comes from cfg.router.mode
    else:
        raise ValueError(f"unknown backend {backend!r}")
    return RetrievalMemory(store, cfg, encoder, gate, router)
