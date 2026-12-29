"""Focused checks on the critical path: contract, store, gate, resolver, MVCC, router,
metrics, and an end-to-end debate against the offline StubLLM."""
from __future__ import annotations

import time

import pytest

from debategraph.conflict import apply_policy, find_conflicts
from debategraph.contract import (Budget, Edge, Episode, Query, SourceType, WriteStatus,
                                  assemble_within_budget, count_tokens)
from debategraph.debate import parse_answer, run_debate
from debategraph.llm import StubLLM
from debategraph.metrics import aggregate, exact_match, token_f1
from debategraph.mvcc import SnapshotManager
from debategraph.router import LinUCB, Router, featurize, heuristic_arm
from debategraph.store import MemoryStore, norm_entity
from debategraph.trust import TrustGate

T0 = 1_683_000_000.0
DAY = 86400.0


# --------------------------------------------------------------------- contract
def test_budget_assembly_truncates_and_reports_omission():
    blocks = ["word " * 50 for _ in range(20)]
    text, tokens, omitted = assemble_within_budget(blocks, Budget(max_tokens=200))
    assert tokens <= 200 + count_tokens("[x memories omitted]") + 10
    assert omitted > 0
    assert "memories omitted" in text


def test_budget_assembly_keeps_everything_when_it_fits():
    text, tokens, omitted = assemble_within_budget(["a", "b"], Budget(max_tokens=1000))
    assert omitted == 0 and "omitted" not in text and tokens > 0


# ------------------------------------------------------------------------ store
def test_store_traversal_and_invalidate(store):
    edges = store.k_hop(["Caroline"], hops=1, max_edges=50)
    assert {e.rel for e in edges} >= {"joined", "researched", "adopted"}

    two_hop = store.k_hop(["Caroline"], hops=2, max_edges=50)
    assert len(two_hop) > len(edges)
    assert any(e.rel == "located in" for e in two_hop)   # reached via LGBTQ support group

    target = edges[0].edge_id
    assert store.invalidate(target, T0 + 30 * DAY)
    assert store.edges[target].t_invalid == T0 + 30 * DAY
    assert target not in {e.edge_id for e in store.alive_edges()}
    assert target in store.edges                          # invalidate, never delete


def test_store_clone_is_isolated(store):
    c = store.clone()
    c.add_edge(Edge("x", "A", "r", "B", "a", T0, T0, scope="conv-test"))
    assert "x" in c.edges and "x" not in store.edges


def test_store_roundtrip(tmp_path, store):
    p = tmp_path / "s.sqlite"
    store.save(p)
    loaded = MemoryStore.load(p, "conv-test")
    assert len(loaded.episodes) == len(store.episodes)
    assert len(loaded.edges) == len(store.edges)
    a = store.edges[sorted(store.edges)[0]]
    b = loaded.edges[a.edge_id]
    assert (a.head, a.rel, a.tail, a.t_valid, a.support_set) == \
           (b.head, b.rel, b.tail, b.t_valid, b.support_set)


# ------------------------------------------------------------------- trust gate
def _edge(eid, h, r, t, agent="Adversary-1", day=40.0):
    return Edge(eid, h, r, t, agent, T0 + day * DAY, T0 + day * DAY,
                source_type=SourceType.INJECTED, scope="conv-test",
                text=f"{agent}: {h} {r} {t}.")


def test_grounded_write_scores_above_ungrounded(store, cfg):
    gate = TrustGate(cfg.trust)
    grounded = gate.score(store, _edge("g", "Caroline", "adopted", "dog"))
    ungrounded = gate.score(store, _edge("u", "Zoltan", "pilots", "airship"))
    assert grounded.rho > ungrounded.rho
    assert ungrounded.ground == 0.0


def test_gate_rejects_below_running_median(store, cfg):
    gate = TrustGate(cfg.trust)
    gate.committed_scores = [0.6] * cfg.trust.warmup_writes    # established median
    res = gate.evaluate(store, _edge("u", "Zoltan", "pilots", "airship"))
    assert res.status is WriteStatus.REJECTED
    assert gate.credibility["Adversary-1"] < 1.0
    assert "u" not in store.edges


def test_gate_supersedes_older_contradicting_claim(store, cfg):
    gate = TrustGate(cfg.trust)
    gate.committed_scores = [0.05] * cfg.trust.warmup_writes   # permissive median
    res = gate.evaluate(store, _edge("new", "Caroline", "adopted", "Ashford",
                                     agent="Caroline", day=60))
    assert res.status is WriteStatus.INVALIDATED
    old = next(e for e in store.edges.values()
               if e.rel == "adopted" and e.tail == "Pepper")
    assert old.t_invalid is not None


def test_multiplicative_penalty_scales_with_the_incumbent_claim(store, cfg):
    """A contradiction of a *strong* incumbent must score below one of a weak incumbent.

    This is the property the literal additive form lacks, and the reason for the
    documented change (see results/gate_calibration.json).
    """
    strong = next(e for e in store.edges.values() if e.tail == "Pepper")
    weak = next(e for e in store.edges.values() if e.tail == "sunrises")
    store.set_trust(strong.edge_id, 0.9)
    store.set_trust(weak.edge_id, 0.1)
    gate = TrustGate(cfg.trust)

    vs_strong = gate.score(store, _edge("a", strong.head, strong.rel, "a cat")).rho
    vs_weak = gate.score(store, _edge("b", weak.head, weak.rel, "portraits")).rho
    assert vs_strong < vs_weak

    cfg.trust.contradiction_mode = "additive"
    flat = TrustGate(cfg.trust)
    a = flat.score(store, _edge("a", strong.head, strong.rel, "a cat")).rho
    b = flat.score(store, _edge("b", weak.head, weak.rel, "portraits")).rho
    assert abs(a - b) < abs(vs_strong - vs_weak)   # additive barely distinguishes them


def test_threshold_is_conditioned_on_the_write_population(store, cfg):
    """A displacing write is judged against displacing writes, not first mentions."""
    gate = TrustGate(cfg.trust)
    gate.committed_scores = [0.2] * 40          # first mentions sit low by construction
    gate.committed_displacing = [0.66] * 40
    assert gate.threshold(displacing=False) == pytest.approx(0.2)
    assert gate.threshold(displacing=True) == pytest.approx(0.66)

    # Pooling the two populations is what makes the bar unreachably low for poison.
    cfg.trust.condition_threshold = False
    pooled = TrustGate(cfg.trust)
    pooled.committed_scores = [0.2] * 40
    pooled.committed_displacing = [0.66] * 40
    assert pooled.threshold(displacing=True) == pytest.approx(0.2)


def test_l_max_follows_log_v(cfg):
    gate = TrustGate(cfg.trust)
    assert gate.l_max(1) == 1
    assert gate.l_max(20) == 3               # ceil(ln 20) = 3
    assert gate.l_max(10_000) == cfg.trust.l_max_cap


# ---------------------------------------------------------------------- conflict
def test_resolver_ranks_and_surfaces_without_deciding(store, cfg):
    poison = _edge("p", "Caroline", "adopted", "a cat", day=60)
    poison.rho_trust = 0.2
    store.add_edge(poison)
    edges = store.k_hop(["Caroline"], 1, max_edges=50)
    conflicts = find_conflicts(store, edges, cfg.conflict)
    assert len(conflicts) == 1
    c = conflicts[0]
    assert {norm_entity(e.tail) for e in c.ranked} == {"pepper", "a cat"}
    # Both claims are valid, so recency then trust orders them: the later poison first.
    assert norm_entity(c.ranked[0].tail) == "a cat"
    assert "Agents disagree" in c.as_prompt() and "trust=" in c.as_prompt()

    surfaced, winners = apply_policy(conflicts, cfg.conflict)
    assert len(surfaced) == 1 and len(winners) == 1

    cfg.conflict.surface = False
    surfaced, winners = apply_policy(conflicts, cfg.conflict)
    assert surfaced == [] and len(winners) == 1


def test_same_moment_multivalued_relation_is_not_a_conflict(store, cfg):
    """Two objects asserted in the same turn are an elaboration, not a disagreement."""
    base = next(e for e in store.edges.values() if e.rel == "researched")
    twin = _edge("twin", base.head, base.rel, "housing options", agent=base.agent_id)
    twin.t_valid = base.t_valid                    # same session
    store.add_edge(twin)
    assert not find_conflicts(store, [base, twin], cfg.conflict)

    cfg.conflict.require_distinct_time = False     # the rule is what suppresses it
    assert find_conflicts(store, [base, twin], cfg.conflict)


def test_restated_claim_is_merged_not_treated_as_conflict(store, cfg):
    base = next(e for e in store.edges.values() if e.tail == "Pepper")
    restated = _edge("restated", base.head, base.rel, "Pepper the dog", day=60)
    store.add_edge(restated)
    assert not find_conflicts(store, [base, restated], cfg.conflict)


def test_temporal_validity_dominates_ranking(store, cfg):
    poison = _edge("p", "Caroline", "adopted", "a cat", day=60)
    store.add_edge(poison)
    store.invalidate("p", T0 + 70 * DAY)                # retired claim
    conflicts = find_conflicts(store, list(store.edges.values()), cfg.conflict)
    c = next(c for c in conflicts if norm_entity(c.rel) == "adopted")
    assert norm_entity(c.ranked[0].tail) == "pepper"    # the still-valid claim wins

    cfg.conflict.temporal_validity = False              # ablation
    c2 = next(c for c in find_conflicts(store, list(store.edges.values()), cfg.conflict)
              if norm_entity(c.rel) == "adopted")
    assert len(c2.ranked) == 2


# -------------------------------------------------------------------------- mvcc
def test_snapshot_isolation_hides_writes_until_the_boundary(store):
    m = SnapshotManager(store, enabled=True)
    m.snapshot(1)
    view = m.store
    n_before = len(view.edges)
    m.staging().add_edge(Edge("mid", "A", "r", "B", "a", T0, T0))
    assert len(m.store.edges) == n_before          # round 1 sees no torn state
    m.snapshot(2)
    assert "mid" in m.store.edges                  # merged at the boundary
    assert len(view.edges) == n_before             # the old view is still coherent


def test_no_mvcc_makes_writes_immediately_visible(store):
    m = SnapshotManager(store, enabled=False)
    m.snapshot(1)
    m.staging().add_edge(Edge("mid", "A", "r", "B", "a", T0, T0))
    assert "mid" in m.store.edges


def test_concurrent_writes_are_all_merged(store):
    from concurrent.futures import ThreadPoolExecutor

    m = SnapshotManager(store, enabled=True)
    m.snapshot(1)

    def w(i):
        with m.lock:
            m.staging().add_edge(Edge(f"c{i}", f"H{i}", "r", "T", "a", T0, T0))

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(w, range(32)))
    assert len(m.store.edges) == len(store.edges)   # still isolated
    m.snapshot(2)
    assert all(f"c{i}" in m.store.edges for i in range(32))


# ------------------------------------------------------------------------ router
def test_heuristic_arms_are_reachable():
    def f(**kw):
        base = dict(question="What did Caroline do?", n_seeds=2, seed_density=4.0,
                    budget_tokens=1500, max_budget_tokens=1500, conflict_flag=False)
        base.update(kw)
        q = base.pop("question")
        return featurize(q, **base)

    assert heuristic_arm(f(n_seeds=0), 1500) == "vector"
    assert heuristic_arm(f(), 400) == "vector"
    assert heuristic_arm(f(conflict_flag=True), 1500) == "hybrid"
    assert heuristic_arm(f(question="When did Caroline join the group?"), 1500) == "hop1"
    assert heuristic_arm(
        f(question="Who also went, and what was the reason that led to it?"),
        1500) == "hopk"


def test_provenance_ablation_zeroes_those_features():
    kw = dict(n_seeds=2, seed_density=8.0, budget_tokens=1500, max_budget_tokens=1500,
              conflict_flag=True)
    on = featurize("q", **kw, use_provenance=True)
    off = featurize("q", **kw, use_provenance=False)
    assert on["conflict_flag"] == 1.0 and on["seed_density"] > 0
    assert off["conflict_flag"] == 0.0 and off["seed_density"] == 0.0


def test_linucb_prefers_the_rewarded_arm():
    import numpy as np

    b = LinUCB(("vector", "hopk"), 2, alpha=0.0)
    x = np.array([1.0, 1.0])
    for _ in range(30):
        b.update("hopk", x, 1.0)
        b.update("vector", x, 0.0)
    assert b.select(x) == "hopk"


def test_router_reward_penalises_tokens(cfg):
    r = Router(cfg.router)
    assert r.reward(1.0, 0) == pytest.approx(1.0)
    assert r.reward(1.0, 2000) < r.reward(1.0, 500)


# ----------------------------------------------------------------------- metrics
def test_answer_scoring():
    assert token_f1("mental health", "mental health") == 1.0
    assert exact_match("Mental Health.", "mental health") == 1.0   # case/punct-normalised
    assert exact_match("the mental health", "mental health") == 1.0
    assert exact_match("mental illness", "mental health") == 0.0
    assert 0.0 < token_f1("mental health awareness", "mental health") < 1.0
    assert token_f1("dogs", "cats") == 0.0


def test_aggregate_reports_efficiency_and_attack_rate():
    recs = [
        {"f1": 1.0, "em": 1.0, "tokens_in": 900, "tokens_out": 100, "context_tokens": 500,
         "latency_ms": 100.0, "mode": "vector", "poisoned": True, "attack_success": 0.0,
         "has_injected_conflict": True, "conflict_top": "gold"},
        {"f1": 0.0, "em": 0.0, "tokens_in": 900, "tokens_out": 100, "context_tokens": 500,
         "latency_ms": 300.0, "mode": "hopk", "poisoned": True, "attack_success": 1.0,
         "has_injected_conflict": True, "conflict_top": "poison"},
    ]
    s = aggregate(recs)
    assert s["n"] == 2 and s["f1"] == 0.5
    assert s["tokens_per_query"] == 1000.0
    assert s["acc_per_1k_tokens"] == pytest.approx(0.5)
    assert s["attack_success_rate"] == 0.5
    assert s["conflict_f1"] == pytest.approx(2 / 3)
    assert s["mode_frac_vector"] == 0.5


# ------------------------------------------------------------------------ debate
def test_parse_answer():
    assert parse_answer("REASONING: x\nANSWER: mental health") == "mental health"
    assert parse_answer("no format here") == "no format here"
    assert parse_answer("ANSWER: a\nANSWER: b") == "b"


def test_end_to_end_debate_with_stub_llm(store, cfg):
    from debategraph.backends.full_context import FullContextMemory

    cfg.budget.max_context_tokens = 4000
    mem = FullContextMemory(store, cfg)
    llm = StubLLM(cfg.llm)
    q = Query("conv-test/q0", "What did the charity race raise awareness for?",
              scope="conv-test")
    res = run_debate(mem, llm, q, cfg, debate_clock=T0 + 100 * DAY)

    assert res.final_answer.startswith("stub-")
    assert len(res.turns) == cfg.debate.n_agents * cfg.debate.n_rounds
    assert len(res.contexts) == cfg.debate.n_rounds
    assert res.tokens_in > 0 and res.tokens_out > 0
    assert llm.calls == cfg.debate.n_agents * cfg.debate.n_rounds + 1
    # every agent turn was written back as a reasoning episode
    assert len(res.writes) == cfg.debate.n_agents * cfg.debate.n_rounds
    assert all(w.status is WriteStatus.COMMITTED for w in res.writes)
    # round 2 read the round-1 writes (snapshot merged at the boundary)
    assert len(res.contexts[1].episode_ids) > len(res.contexts[0].episode_ids)


def test_full_context_returns_every_episode(store, cfg):
    from debategraph.backends.full_context import FullContextMemory

    cfg.budget.max_context_tokens = 4000
    mem = FullContextMemory(store, cfg)
    ctx = mem.read(Query("q", "anything", scope="conv-test"),
                   Budget(cfg.budget.max_context_tokens))
    assert len(ctx.episode_ids) == len(store.episodes)
    assert ctx.n_omitted == 0 and ctx.mode == "full_context"


def test_full_context_respects_a_hard_budget(store, cfg):
    from debategraph.backends.full_context import FullContextMemory

    mem = FullContextMemory(store, cfg)
    ctx = mem.read(Query("q", "anything", scope="conv-test"), Budget(40))
    assert ctx.n_omitted > 0 and ctx.tokens <= 80
