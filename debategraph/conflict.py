"""Phase 3 -- query-time conflict resolver.

The resolver ranks co-existing contradictory claims by
    (temporal validity -> rho_trust -> cross-agent support size)
and *surfaces the whole conflict set* instead of collapsing to the winner. It never
decides truth; the debating agents do.
"""
from __future__ import annotations

from dataclasses import replace

from .config import ConflictConfig
from .contract import ConflictSet, Edge
from .metrics import token_f1
from .store import MemoryStore, norm_entity


def _merge_near_duplicates(by_tail: dict[str, list[Edge]]) -> dict[str, list[Edge]]:
    """Fold restatements of the same claim together.

    Extraction phrases the same fact differently across sessions ("Pepper" vs "a dog
    called Pepper"); those are one claim, not a disagreement. Tails with token-F1 >= 0.5
    are merged into the lexically shortest form.
    """
    merged: dict[str, list[Edge]] = {}
    for tail in sorted(by_tail, key=lambda t: (len(t), t)):
        for key in merged:
            if token_f1(tail, key) >= 0.5:
                merged[key].extend(by_tail[tail])
                break
        else:
            merged[tail] = list(by_tail[tail])
    return merged


def _rank_key(claim: tuple[Edge, int], *, temporal: bool, mode: str = "default"):
    edge, n_agents = claim
    valid = 1 if edge.t_invalid is None else 0
    recency = edge.t_valid
    evidence = len(edge.support_set or ())
    # Alternative collapse baselines. Each is a complete lexicographic order, so the
    # winner never depends on input order.
    if mode == "trust":
        return (edge.rho_trust, n_agents, evidence, valid, recency)
    if mode == "support":                 # corroboration: independent writers, then evidence
        return (n_agents, evidence, edge.rho_trust, valid, recency)
    if not temporal:                      # ablation: drop temporal validity
        valid, recency = 0, 0.0
    return (valid, recency, edge.rho_trust, n_agents)


def find_conflicts(store: MemoryStore, edges: list[Edge], cfg: ConflictConfig,
                   *, include_history: bool = True) -> list[ConflictSet]:
    """Detect (head, rel) keys among `edges` that carry more than one distinct claim.

    When `include_history`, superseded edges from the store are pulled into the set so
    the debate sees the full lifecycle rather than only the surviving claim.
    """
    keys = {(norm_entity(e.head), norm_entity(e.rel)) for e in edges}
    if not keys:
        return []

    pool: dict[tuple[str, str], list[Edge]] = {k: [] for k in keys}
    source = store.edges.values() if include_history else edges
    for e in source:
        k = (norm_entity(e.head), norm_entity(e.rel))
        if k in pool:
            pool[k].append(e)

    functionality = store.relation_functionality()

    conflicts: list[ConflictSet] = []
    for (h, rel), group in pool.items():
        # Only single-valued relations can be contradicted. Without this, "loves" or
        # "faces" produce huge sets of claims that are all simultaneously true, which
        # consume the whole token budget and crowd out real evidence.
        if functionality.get(rel, 1.0) < cfg.min_functionality:
            continue
        by_tail: dict[str, list[Edge]] = {}
        for e in group:
            by_tail.setdefault(norm_entity(e.tail), []).append(e)
        by_tail = _merge_near_duplicates(by_tail)
        if len(by_tail) < 2:
            continue

        # Two objects asserted at the same moment are an elaboration of one statement
        # ("keen on counseling" and "keen on mental health" from a single turn), not a
        # disagreement. Only temporally competing claims are contradictions.
        if cfg.require_distinct_time:
            times = {min(e.t_valid for e in edges) for edges in by_tail.values()}
            if len(times) < 2:
                continue

        claims: list[tuple[Edge, int]] = []
        for tail_edges in by_tail.values():
            rep = max(tail_edges, key=lambda e: (e.t_invalid is None, e.rho_trust))
            support = tuple(dict.fromkeys(
                s for e in tail_edges for s in (e.support_set or (e.episode_id,)) if s))
            n_agents = len({e.agent_id for e in tail_edges})
            claims.append((replace(rep, support_set=support), n_agents))

        claims.sort(key=lambda c: _rank_key(c, temporal=cfg.temporal_validity,
                                            mode=cfg.rank_mode),
                    reverse=True)
        head_surface = next((e.head for e, _ in claims), h)
        rel_surface = next((e.rel for e, _ in claims), rel)
        conflicts.append(ConflictSet(head=head_surface, rel=rel_surface,
                                     ranked=[c[0] for c in claims],
                                     n_agents=[c[1] for c in claims]))

    conflicts.sort(key=lambda c: -len(c.ranked))
    return conflicts[:cfg.max_conflict_sets]


def apply_policy(conflicts: list[ConflictSet], cfg: ConflictConfig
                 ) -> tuple[list[ConflictSet], list[Edge]]:
    """Return (surfaced_conflicts, winner_edges).

    surface=True  -> the full conflict set goes to the prompt (Phase 3 treatment).
    surface=False -> collapse to the top-ranked claim only (Phase 3 control).
    """
    winners = [c.ranked[0] for c in conflicts if c.ranked]
    if cfg.surface:
        if cfg.shuffle_claims:
            # Control: same claims, ranking signal removed. Copies only,
            # so the resolver's own ranking (scored as conflict F1) is untouched.
            return [_shuffled(c) for c in conflicts], winners
        return conflicts, winners
    return [], winners


def _shuffled(c: ConflictSet) -> ConflictSet:
    """Deterministic per-key permutation of a conflict set's claims."""
    import hashlib
    import random

    seed = "|".join([norm_entity(c.head), norm_entity(c.rel)]
                    + sorted(norm_entity(e.tail) for e in c.ranked))
    rng = random.Random(int(hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16], 16))
    pairs = list(zip(c.ranked, c.n_agents or [1] * len(c.ranked)))
    rng.shuffle(pairs)
    return ConflictSet(head=c.head, rel=c.rel, ranked=[p[0] for p in pairs],
                       n_agents=[p[1] for p in pairs])
