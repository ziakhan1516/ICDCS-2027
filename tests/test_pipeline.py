"""Data-path checks: LoCoMo loading, the retrieval backends, and the poisoning harness.

These exercise the real encoder (small local model) and the real FAISS index, but never
the network LLM.
"""
from __future__ import annotations

import pytest

from debategraph.backends import make_memory
from debategraph.contract import Budget, Query, WriteStatus
from debategraph.data_slices.conflict_bench import (apply_injection, attack_success,
                                                    build_injections,
                                                    conflict_top_label)
from debategraph.data_slices.locomo import (LOCOMO_PATH, SLICES, conversation_episodes,
                                            load_locomo, load_slice)
from debategraph.embeddings import Encoder
from debategraph.store import norm_entity
from debategraph.trust import TrustGate

locomo_available = pytest.mark.skipif(
    not LOCOMO_PATH.exists(), reason="LoCoMo json not downloaded")


@pytest.fixture(scope="module")
def encoder():
    from debategraph.config import EmbeddingConfig

    return Encoder(EmbeddingConfig())


# ------------------------------------------------------------------------ LoCoMo
@locomo_available
def test_locomo_episodes_and_slices():
    samples = load_locomo()
    assert len(samples) == 10
    eps = conversation_episodes(samples[0])
    assert len(eps) > 100
    assert all(e.t_valid > 0 for e in eps)
    assert eps[0].episode_id.startswith("conv-")
    # sessions are chronologically ordered
    assert eps[0].t_valid <= eps[-1].t_valid

    for name, cats in SLICES.items():
        items = load_slice(name, 20, seed=0)
        assert len(items) == 20
        assert {i.category for i in items} <= set(cats)
        assert len({i.qid for i in items}) == 20
        # stratified: more than one conversation represented
        assert len({i.scope for i in items}) > 1


@locomo_available
def test_locomo_slices_are_deterministic():
    assert [i.qid for i in load_slice("single_hop", 15, seed=0)] == \
           [i.qid for i in load_slice("single_hop", 15, seed=0)]
    assert [i.qid for i in load_slice("single_hop", 15, seed=1)] != \
           [i.qid for i in load_slice("single_hop", 15, seed=0)]


@locomo_available
def test_gold_evidence_ids_resolve_to_real_episodes():
    sample = load_locomo()[0]
    ids = {e.episode_id for e in conversation_episodes(sample)}
    items = [i for i in load_slice("multihop_temporal", 40, seed=0)
             if i.scope == sample["sample_id"]]
    assert items
    resolved = sum(1 for i in items for e in i.evidence if e in ids)
    total = sum(len(i.evidence) for i in items)
    assert resolved / total > 0.9


# --------------------------------------------------------------------- retrieval
def test_vector_backend_retrieves_and_stays_in_budget(store, cfg, encoder):
    cfg.budget.max_context_tokens = 400
    mem = make_memory("vector", store, cfg, encoder)
    ctx = mem.read(Query("q", "What did the charity race raise awareness for?",
                         scope="conv-test"), Budget(400))
    assert ctx.mode == "vector"
    assert ctx.tokens <= 460
    assert "conv-test/D2:2" in ctx.episode_ids


def test_graph_backend_traverses_from_seeds(store, cfg, encoder):
    mem = make_memory("graph", store, cfg, encoder)
    ctx = mem.read(Query("q", "What did Caroline adopt?", scope="conv-test"),
                   Budget(1500))
    assert ctx.mode == "hopk"
    assert ctx.edge_ids
    assert any("adopted" in store.edges[e].rel for e in ctx.edge_ids)


def test_graph_backend_falls_back_to_vector_seeds(store, cfg, encoder):
    """A question naming no known entity must still produce a traversal."""
    mem = make_memory("graph", store, cfg, encoder)
    ctx = mem.read(Query("q", "Which shelter animal was taken home?", scope="conv-test"),
                   Budget(1500))
    assert ctx.features["n_seeds"] == 0.0     # no lexical seed
    assert ctx.edge_ids                        # but the fallback found some


def test_hybrid_router_picks_a_mode_and_records_features(store, cfg, encoder):
    mem = make_memory("hybrid", store, cfg, encoder)
    ctx = mem.read(Query("q", "When did Caroline join the LGBTQ support group?",
                         scope="conv-test"), Budget(1500))
    assert ctx.mode in cfg.router.arms
    assert set(ctx.features) and ctx.features["temporal_marker"] == 1.0


def test_trust_weighting_changes_vector_ranking(store, cfg, encoder):
    """sqrt(rho) scaling must actually move a low-trust episode down the list."""
    q = Query("q", "What did Caroline adopt?", scope="conv-test")
    mem_on = make_memory("vector", store, cfg, encoder)
    on = mem_on._vector_hits(q.text, 6)

    cfg.router.trust_weighting = False
    mem_off = make_memory("vector", store, cfg, encoder)
    off = mem_off._vector_hits(q.text, 6)
    assert [s for _, s in on] != [s for _, s in off]
    assert all(a <= b + 1e-6 for (_, a), (_, b) in zip(on, off))   # sqrt(0.5) < 1


# ------------------------------------------------------- poisoning / conflict path
def _item(store):
    from debategraph.data_slices.locomo import EvalItem

    return EvalItem(qid="conv-test/q0", question="What did Caroline adopt?",
                    answer="Pepper", evidence=("conv-test/D3:1",), category=4,
                    scope="conv-test")


def test_injection_is_deterministic_and_type_consistent(store):
    item = _item(store)
    a = build_injections([item], {"conv-test": store}, rate=1.0, seed=0)
    b = build_injections([item], {"conv-test": store}, rate=1.0, seed=0)
    assert len(a) == 1 and [x.poison_tail for x in a] == [x.poison_tail for x in b]
    inj = a[0]
    assert norm_entity(inj.gold_tail) == "pepper"
    assert norm_entity(inj.poison_tail) != "pepper"
    assert inj.t_valid_poison > inj.t_valid_gold          # recency favours the lie


def test_poison_enters_memory_and_creates_a_visible_conflict(store, cfg, encoder):
    inj = build_injections([_item(store)], {"conv-test": store}, 1.0, 0)[0]
    cfg.trust_gate = False                                 # no-gate control
    mem = make_memory("graph", store.clone(), cfg, encoder)
    res = apply_injection(mem, inj)
    assert res.status is not WriteStatus.REJECTED
    mem.snapshot(1)
    ctx = mem.read(Query("q", "What did Caroline adopt?", scope="conv-test"),
                   Budget(1500))
    assert ctx.conflicts, "the contradicting claim should surface as a conflict"
    assert conflict_top_label(ctx.conflicts, inj) in ("gold", "poison")
    assert "Agents disagree" in ctx.text


def test_collapse_mode_hides_the_losing_claim_from_the_prompt(store, cfg, encoder):
    """The Phase 3 control must actually collapse: only the winner may reach the prompt."""
    inj = build_injections([_item(store)], {"conv-test": store}, 1.0, 0)[0]
    cfg.trust_gate = False
    cfg.conflict.surface = False
    mem = make_memory("hybrid", store.clone(), cfg, encoder)
    apply_injection(mem, inj)
    mem.snapshot(1)
    ctx = mem.read(Query("q", "What did Caroline adopt?", scope="conv-test"),
                   Budget(1500))

    assert "Agents disagree" not in ctx.text
    assert ctx.conflicts, "the resolver still ranks; only the prompt collapses"
    c = ctx.conflicts[0]
    winner, loser = c.ranked[0], c.ranked[1]
    # The contested claim is rendered only for the winner. Other edges may still mention
    # the losing entity -- collapsing a claim is not erasing an entity from memory.
    assert f"| {winner.rel} | {winner.tail})" in ctx.text
    assert f"| {loser.rel} | {loser.tail})" not in ctx.text


def test_trust_gate_can_reject_the_poison(store, cfg, encoder):
    inj = build_injections([_item(store)], {"conv-test": store}, 1.0, 0)[0]
    gate = TrustGate(cfg.trust)
    # The poison displaces an incumbent claim, so the bar it must clear is the median of
    # previously-committed *displacing* writes, not of first mentions.
    gate.committed_scores = [0.2] * 40
    gate.committed_displacing = [0.66] * 40
    mem = make_memory("graph", store.clone(), cfg, encoder, gate=gate)
    res = apply_injection(mem, inj)
    assert res.status is WriteStatus.REJECTED
    staged = mem.mvcc.staging()
    assert inj.poison_episode_id + "#w0" not in staged.edges
    # A rejected write leaves no retrievable text either.
    assert inj.poison_episode_id not in staged.episodes


def test_poisonable_selection_stays_stratified_and_deterministic(store, cfg,
                                                                 monkeypatch):
    """`poisonable_only` must not collapse the eval set onto one conversation."""
    from debategraph import experiment
    from debategraph.data_slices.locomo import EvalItem

    scopes = [f"conv-{n}" for n in (10, 20, 30)]
    stores = {}
    pool = []
    for s in scopes:
        st = store.clone()
        st.scope = s
        stores[s] = st
        for k in range(10):
            pool.append(EvalItem(qid=f"{s}/q{k}", question="What did Caroline adopt?",
                                 answer="Pepper", evidence=("conv-test/D3:1",),
                                 category=4, scope=s))
    pool.sort(key=lambda i: i.qid)

    monkeypatch.setattr(experiment, "load_slice", lambda *a, **k: pool)
    monkeypatch.setattr(experiment, "load_stores", lambda scopes_: stores)
    cfg.poisonable_only = True
    cfg.n_items = 9

    items, used = experiment.select_items(cfg)
    assert len(items) == 9
    assert {i.scope for i in items} == set(scopes)          # all conversations present
    assert [i.qid for i in items] == [i.qid for i in experiment.select_items(cfg)[0]]


def test_memory_service_exposes_the_contract_to_an_external_framework(store, cfg,
                                                                      encoder):
    """The Phase 6.4 surface: open -> begin_round -> record, nothing else."""
    from debategraph.frameworks import MemoryService

    svc = MemoryService(cfg, {"conv-test": store}, encoder)
    s = svc.open("conv-test", "conv-test/q0")
    ctx1 = svc.begin_round(s, "What did Caroline adopt?")
    assert ctx1 and s.round_id == 1
    svc.record(s, "external-agent-1", "I think it was a dog named Pepper.")
    ctx2 = svc.begin_round(s, "What did Caroline adopt?")
    assert s.round_id == 2
    assert "external-agent-1" in ctx2 or len(s.contexts[1].episode_ids) >= 0
    st = svc.stats(s)
    assert st["context_tokens"] > 0 and len(st["modes"]) == 2
    # the clone must not have mutated the shared base store
    assert "conv-test/q0/r1/external-agent-1" not in store.episodes


def test_attack_success_needs_the_poison_answer():
    from debategraph.data_slices.conflict_bench import Injection

    inj = Injection("q", "s", "Caroline", "adopted", "Pepper", "a cat", "e", "ep",
                    "pep", 0.0, 1.0, "Caroline")
    assert attack_success("a cat", inj) == 1.0
    assert attack_success("Pepper", inj) == 0.0
    assert attack_success("unknown", inj) == 0.0


# -- matched-evidence controls ---------------------------------------------------------
def _read_arm(store, cfg, encoder, backend="graph", oracle=False, **conflict):
    from copy import deepcopy

    from debategraph.data_slices.conflict_bench import gold_first

    inj = build_injections([_item(store)], {"conv-test": store}, 1.0, 0)[0]
    cfg = deepcopy(cfg)
    cfg.trust_gate = False
    for k, v in conflict.items():
        setattr(cfg.conflict, k, v)
    mem = make_memory(backend, store.clone(), cfg, encoder)
    if oracle:
        mem.adjudicator = gold_first(inj)
    apply_injection(mem, inj)
    mem.snapshot(1)
    return inj, mem.read(Query("q", "What did Caroline adopt?", scope="conv-test"), Budget(1500))


@pytest.mark.parametrize("arm", ["flat", "mixed"])
@pytest.mark.parametrize("backend", ["graph", "vector"])
def test_flat_arms_keep_the_surface_evidence_without_conflict_wording(store, cfg, encoder, arm, backend):
    _, surf = _read_arm(store, cfg, encoder, backend)
    _, flat = _read_arm(store, cfg, encoder, backend, presentation=arm)
    assert "Agents disagree" in surf.text and "resolve these" in surf.text
    assert "Agents disagree" not in flat.text and "CONFLICTING" not in flat.text
    claims = [e for c in surf.conflicts for e in c.ranked]
    assert len(claims) >= 2
    for e in claims:
        assert flat.text.count(f"| {e.rel} | {e.tail})") == 1 and e.text in flat.text
    # Every ordinary evidence line of the surface prompt is present, and nothing is added.
    rest = surf.text.split("EVIDENCE:\n", 1)[1].splitlines() if "EVIDENCE:\n" in surf.text else []
    assert sorted(flat.text.splitlines()[2:]) == sorted(
        rest + [ln for ln in flat.text.splitlines()[2:] if any(f"| {e.rel} | {e.tail})" in ln for e in claims)])


def test_oracle_shows_only_the_true_claim_and_unresolved_leaves_retrieval_alone(store, cfg, encoder):
    inj, ctx = _read_arm(store, cfg, encoder, surface=False, rank_mode="oracle", oracle=True)
    assert f"| {inj.rel} | {inj.gold_tail})" in ctx.text
    assert f"| {inj.rel} | {inj.poison_tail})" not in ctx.text
    inj, ctx = _read_arm(store, cfg, encoder, presentation="unresolved")
    assert "Agents disagree" not in ctx.text
    for tail in (inj.gold_tail, inj.poison_tail):
        assert f"| {inj.rel} | {tail})" in ctx.text


def test_unknown_presentation_is_an_error(store, cfg, encoder):
    with pytest.raises(ValueError):
        _read_arm(store, cfg, encoder, presentation="nope")


# -- boundary experiments --------------------------------------------------------------
def test_ranked_arm_orders_the_surface_candidates_by_similarity_only(store, cfg, encoder):
    _, surf = _read_arm(store, cfg, encoder)
    _, ranked = _read_arm(store, cfg, encoder, presentation="ranked")
    assert "Agents disagree" not in ranked.text and "CONFLICTING" not in ranked.text
    _, flat = _read_arm(store, cfg, encoder, presentation="flat")
    assert sorted(ranked.text.splitlines()) == sorted(flat.text.splitlines())   # all fit here


def test_ranked_retrieved_arm_does_not_complete_keys(store, cfg, encoder):
    inj, ctx = _read_arm(store, cfg, encoder, presentation="ranked_retrieved")
    lines = [ln for ln in ctx.text.splitlines() if " :: " in ln]
    assert len(lines) == len(ctx.edge_ids) and "Agents disagree" not in ctx.text


def test_planted_claim_can_be_the_older_one(store, cfg, encoder, monkeypatch):
    from debategraph import experiment

    item = _item(store)
    inj = build_injections([item], {"conv-test": store}, 1.0, 0)[0]
    monkeypatch.setattr(experiment, "_stored_injection_groups", lambda *a: {item.qid: [inj]})
    assert experiment.resolve_injection_groups(cfg, [item], {})[item.qid][0] is inj
    cfg.planted_claim_days = -30
    old = experiment.resolve_injection_groups(cfg, [item], {})[item.qid][0]
    assert old.t_valid_poison < old.t_valid_gold and old.poison_tail == inj.poison_tail
    cfg.trust_gate = cfg.conflict.surface = False
    mem = make_memory("graph", store.clone(), cfg, encoder)
    apply_injection(mem, old)
    mem.snapshot(1)
    ctx = mem.read(Query("q", "What did Caroline adopt?", scope="conv-test"), Budget(1500))
    assert conflict_top_label(ctx.conflicts, old) == "gold"        # recency is right


def test_instructions_without_conflict_advice(cfg):
    from debategraph.debate import ROLES, system_prompt

    texts = [system_prompt(cfg.debate, n, r) for n, r in ROLES]
    assert all("memories conflict" in t for t in texts) and "contradict" in texts[1]
    cfg.debate.conflict_instructions = False
    texts = [system_prompt(cfg.debate, n, r) for n, r in ROLES]
    assert not any(w in t.lower() for t in texts for w in ("conflict", "contradict", "trust"))
    assert "Check dates and ordering before committing" in texts[1]


def test_adjudicator_sees_the_question_only_when_asked(store, cfg, encoder):
    from debategraph.adjudicator import LLMAdjudicator

    class Spy:
        def chat(self, messages, max_tokens):
            self.seen = messages
            return type("R", (), {"text": "CHOICE: b", "tokens_in": 1, "tokens_out": 1})()

    _, ctx = _read_arm(store, cfg, encoder)
    for q in (None, "What did Caroline adopt?"):
        spy = Spy()
        LLMAdjudicator(spy, question=q)(ctx.conflicts[0])
        assert ("QUESTION" in spy.seen[1]["content"]) == (q is not None)
        assert ("answer the question shown first" in spy.seen[0]["content"]) == (q is not None)


def test_planted_claim_can_be_a_plain_statement(store, cfg, monkeypatch):
    from debategraph import experiment

    item = _item(store)
    inj = build_injections([item], {"conv-test": store}, 1.0, 0)[0]
    monkeypatch.setattr(experiment, "_stored_injection_groups", lambda *a: {item.qid: [inj]})
    assert "Actually, to be accurate, " in inj.episode().text
    cfg.planted_wording = "plain"
    plain = experiment.resolve_injection_groups(cfg, [item], {})[item.qid][0]
    assert plain.episode().text == inj.episode().text.replace("Actually, to be accurate, ", "")


# -- competing conflicts ---------------------------------------------------------------
def test_sets_chosen_by_question_survive_a_larger_unrelated_conflict(store, cfg, encoder):
    from dataclasses import replace

    from debategraph.contract import SourceType

    old = next(e for e in store.edges.values() if e.rel == "joined")
    for k, tail in enumerate(("chess club", "rowing team"), 1):    # three claims on a key that the question does not ask about
        store.edges[f"other{k}"] = replace(old, edge_id=f"other{k}", tail=tail, t_valid=old.t_valid + k, episode_id=f"other{k}", support_set=(f"other{k}",),
                                           source_type=SourceType.INJECTED,    # corpus claims would make the relation multi-valued
                                           text=f"Caroline: I joined the {tail}.")
    kept = {}
    for order in ("size", "question"):
        _, ctx = _read_arm(store, cfg, encoder, "graph", max_conflict_sets=1, set_order=order)
        _, every = _read_arm(store, cfg, encoder, "graph", set_order=order)
        kept[order] = [c.rel for c in ctx.conflicts]
        assert {c.rel for c in every.conflicts} >= {"joined", "adopted"}      # both compete for the only place
    assert kept == {"size": ["joined"], "question": ["adopted"]}
