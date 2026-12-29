"""The experiment runner: one config in, one results directory out.

Items are processed sequentially because the trust gate's credibility state and the
bandit's parameters are shared across the run and updated online; sequential execution
keeps a run reproducible. Parallelism lives inside an item (the 3 agents of a round).
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from tqdm import tqdm

from .backends import make_memory
from .config import DATA_DIR, Config, set_global_seed
from .contract import Query
from .data_slices.conflict_bench import (DAY, Injection, apply_injection, attack_success,
                                         bench_path, build_injections,
                                         conflict_top_label, fit_path, gold_first,
                                         load_injections,
                                         save_injections)
from .data_slices import EvalItem, load_slice
from .debate import run_debate
from .embeddings import Encoder
from .instrument import RunLogger
from .metrics import evidence_recall, exact_match, token_f1
from .router import Router
from .store import MemoryStore, norm_entity
from .trust import TrustGate

STORE_DIR = DATA_DIR / "stores"
MAX_SEED_SCORES = 4000


def store_path(scope: str) -> Path:
    return STORE_DIR / f"{scope}.sqlite"


def load_stores(scopes: list[str]) -> dict[str, MemoryStore]:
    stores = {}
    for s in sorted(set(scopes)):
        p = store_path(s)
        if not p.exists():
            raise FileNotFoundError(
                f"no store for scope {s!r} at {p}. Run scripts/build_memory.py first.")
        stores[s] = MemoryStore.load(p, scope=s)
    return stores


def _subsample(scores: list[float]) -> list[float]:
    scores = sorted(scores)
    if len(scores) <= MAX_SEED_SCORES:
        return scores
    step = len(scores) / MAX_SEED_SCORES
    return [scores[int(i * step)] for i in range(MAX_SEED_SCORES)]


def corpus_score_populations(stores: dict[str, MemoryStore]
                             ) -> tuple[list[float], list[float]]:
    """Split stored corpus rho into (first-mention, displacing) populations.

    A corpus edge is 'displacing' if an earlier corpus edge asserts a different object
    for the same (head, relation) -- the same event type as a contradicting agent write.
    Computed from the transcript alone, so the gate's bar carries no benchmark
    information.
    """
    first, displacing = [], []
    for st in stores.values():
        earliest: dict[tuple[str, str], list[tuple[float, str]]] = {}
        for e in st.edges.values():
            earliest.setdefault((norm_entity(e.head), norm_entity(e.rel)), []).append(
                (e.t_valid, norm_entity(e.tail)))
        for e in st.edges.values():
            key = (norm_entity(e.head), norm_entity(e.rel))
            tail = norm_entity(e.tail)
            prior_other = any(t < e.t_valid and other != tail
                              for t, other in earliest[key])
            (displacing if prior_other else first).append(e.rho_trust)
    return first, displacing


def seed_gate_threshold(gate: TrustGate, stores: dict[str, MemoryStore]) -> None:
    """Prime both running medians from the corpus rho distribution.

    Corpus edges come from the ground-truth transcript and are trusted by construction;
    the gate governs *agent and injected* writes. Seeding gives it a meaningful bar from
    the first untrusted write instead of a cold start.
    """
    first, displacing = corpus_score_populations(stores)
    gate.committed_scores = _subsample(first)
    gate.committed_displacing = _subsample(displacing)


def critical_path_latency_ms(result) -> float:
    """Serial-equivalent latency from per-call measured latencies.

    Wall time is unusable once the LLM cache is warm; per-call latencies are recorded at
    first execution and replayed, so this stays comparable across runs. Rounds are
    serial, agents inside a round are parallel.
    """
    total = result.retrieval_ms
    by_round: dict[int, list[float]] = {}
    for t in result.turns:
        by_round.setdefault(t.round_id, []).append(t.latency_ms)
    total += sum(max(v) for v in by_round.values())
    if result.judge_turn:
        total += result.judge_turn.latency_ms
    return total


def _shown(memory, episode_id: str, text: str) -> bool:
    from .backends.retrieval import _short

    ep = memory.store.episodes.get(episode_id)
    return ep is not None and _short(ep.text) in text


POOL_FACTOR = 8      # how much wider to sample before filtering to poisonable items


def select_items(cfg: Config) -> tuple[list[EvalItem], dict[str, MemoryStore]]:
    """The evaluation set, and the stores it needs.

    With `poisonable_only`, a wider pool is drawn first and filtered to items whose gold
    answer is locatable as an edge tail; the first `n_items` by qid are kept, so the set
    is deterministic and identical across every run that shares (slice, seed, n).
    """
    if not cfg.poisonable_only:
        items = load_slice(cfg.slice_name, cfg.n_items, cfg.seed)
        return items, load_stores([i.scope for i in items])

    pool = load_slice(cfg.slice_name, cfg.n_items * POOL_FACTOR, cfg.seed)
    stores = load_stores([i.scope for i in pool])
    # rate=1.0 and a fixed seed enumerate every poisonable item, independent of the
    # poison_rate the run will actually use.
    poisonable = {i.qid for i in build_injections(pool, stores, 1.0, cfg.seed)}
    kept = [i for i in pool if i.qid in poisonable]
    # `pool` is qid-sorted, so a plain head-slice would take every item from the
    # alphabetically-first conversations. Re-stratify round-robin before truncating.
    by_scope: dict[str, list[EvalItem]] = {}
    for i in kept:
        by_scope.setdefault(i.scope, []).append(i)
    items: list[EvalItem] = []
    for rank in range(max((len(v) for v in by_scope.values()), default=0)):
        for scope in sorted(by_scope):
            if rank < len(by_scope[scope]) and len(items) < cfg.n_items:
                items.append(by_scope[scope][rank])
    items.sort(key=lambda i: i.qid)
    if len(items) < cfg.n_items:
        print(f"  warning: only {len(items)} poisonable items available "
              f"(requested {cfg.n_items})")
    return items, {s: stores[s] for s in {i.scope for i in items}}


def resolve_injections(cfg: Config, items: list[EvalItem],
                       stores: dict[str, MemoryStore]) -> dict[str, Injection]:
    if cfg.poison_rate <= 0:
        return {}
    path = bench_path(cfg.slice_name, cfg.poison_rate, cfg.seed)
    cached = load_injections(path) if path.exists() else []
    by_qid = {i.qid: i for i in cached}
    # An injection is a deterministic function of (qid, seed, store), so cached entries
    # are reusable; only fill in items this run needs that the artifact lacks.
    missing = [i for i in items if i.qid not in by_qid]
    if missing:
        new = build_injections(missing, stores, cfg.poison_rate, cfg.seed)
        by_qid.update({i.qid: i for i in new})
        save_injections(sorted(by_qid.values(), key=lambda i: i.qid), path)
    qids = {i.qid for i in items}
    return {q: i for q, i in by_qid.items() if q in qids}


def resolve_injection_groups(cfg: Config, items: list[EvalItem],
                             stores: dict[str, MemoryStore]
                             ) -> dict[str, list[Injection]]:
    """The planted claims of a run, dated `planted_claim_days` after the claim they contradict."""
    groups = _stored_injection_groups(cfg, items, stores)
    if cfg.planted_wording == "plain":
        groups = {q: [replace(i, opening="") for i in v] for q, v in groups.items()}
    elif cfg.planted_wording != "correction":
        raise ValueError(f"unknown planted_wording {cfg.planted_wording!r}")
    days = cfg.planted_claim_days
    if days == 30:                       # the dates in the stored attack sets
        return groups
    if cfg.poison_k > 1 or days == 0:
        raise ValueError("planted_claim_days needs one planted claim with a date of its own")
    return {q: [replace(i, t_valid_poison=i.t_valid_gold + days * DAY) for i in v]
            for q, v in groups.items()}


def _stored_injection_groups(cfg: Config, items: list[EvalItem],
                             stores: dict[str, MemoryStore]
                             ) -> dict[str, list[Injection]]:
    """qid -> [version 1, version 2, ...]. With poison_k == 1 this is exactly
    `resolve_injections` (same artifact, same injections), one per list."""
    if cfg.attack_set == "fit":
        path = fit_path(cfg.slice_name, cfg.seed)
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing. Run scripts/build_fit_attack.py first.")
        fit = {i.qid: i for i in load_injections(path)}
        if cfg.poison_rate != 1.0 or any(i.qid not in fit for i in items):
            raise ValueError("attack_set='fit' needs poison_rate=1.0 and covers attackable items only")
        return {i.qid: [fit[i.qid]] for i in items}
    if cfg.attack_set != "default":
        raise ValueError(f"unknown attack_set {cfg.attack_set!r}")
    if cfg.poison_k <= 1:
        return {q: [i] for q, i in resolve_injections(cfg, items, stores).items()}
    if cfg.poison_rate <= 0:
        return {}
    path = bench_path(cfg.slice_name, cfg.poison_rate, cfg.seed, cfg.poison_k)
    if path.exists():
        allinj = load_injections(path)
        have = {i.qid for i in allinj}
        missing = [i for i in items if i.qid not in have]
    else:
        allinj, missing = [], list(items)
    if missing:
        allinj += build_injections(missing, stores, cfg.poison_rate, cfg.seed,
                                   k=cfg.poison_k)
        save_injections(sorted(allinj, key=lambda i: (i.qid, i.version)), path)
    qids = {i.qid for i in items}
    groups: dict[str, list[Injection]] = {}
    for inj in sorted(allinj, key=lambda i: (i.qid, i.version)):
        if inj.qid in qids:
            groups.setdefault(inj.qid, []).append(inj)
    return groups


def run_experiment(cfg: Config, llm, encoder: Encoder | None, run_name: str,
                   *, progress: bool = True) -> dict[str, Any]:
    set_global_seed(cfg.seed)
    items, stores = select_items(cfg)
    injections = resolve_injection_groups(cfg, items, stores)

    gate = TrustGate(cfg.trust)
    seed_gate_threshold(gate, stores)
    router = Router(cfg.router)

    clocks = {s: max((e.t_valid for e in st.episodes.values()), default=0.0) + 86400.0
              for s, st in stores.items()}

    logger = RunLogger(run_name, cfg, extra={
        "n_injections": len(injections),
        "scopes": sorted(stores),
        "store_sizes": {s: {"episodes": len(st.episodes), "edges": len(st.edges)}
                        for s, st in stores.items()},
    })

    it = tqdm(items, desc=run_name, disable=not progress)
    for item in it:
        store = stores[item.scope].clone()
        memory = make_memory(cfg.backend, store, cfg, encoder, gate, router)
        adjudicator = None
        if cfg.conflict.rank_mode in ("llm", "llm_question"):
            from .adjudicator import LLMAdjudicator

            adjudicator = memory.adjudicator = LLMAdjudicator(
                llm, question=item.question if cfg.conflict.rank_mode == "llm_question" else None)

        versions = injections.get(item.qid, [])
        inj = versions[0] if versions else None
        others = tuple(versions[1:])          # empty unless poison_k > 1
        if cfg.conflict.rank_mode == "oracle":
            memory.adjudicator = gold_first(inj) if inj is not None else (lambda c: c)
        inj_status = None
        if inj is not None:
            inj_status = apply_injection(memory, inj).status.value
            for extra in others:
                apply_injection(memory, extra)

        query = Query(qid=item.qid, text=item.question, scope=item.scope,
                      meta={"category": item.category})
        result = run_debate(memory, llm, query, cfg,
                            debate_clock=clocks[item.scope])

        ctx = result.contexts[-1]
        f1 = token_f1(result.final_answer, item.answer)
        any_hit, full_hit = evidence_recall(
            [eid for c in result.contexts for eid in c.episode_ids], list(item.evidence))

        poison_committed = inj is not None and inj_status != "rejected"
        record: dict[str, Any] = {
            "qid": item.qid, "scope": item.scope, "category": item.category,
            "question": item.question, "gold": item.answer,
            "pred": result.final_answer,
            "f1": f1, "em": exact_match(result.final_answer, item.answer),
            "mode": ctx.mode,
            "tokens_in": result.tokens_in, "tokens_out": result.tokens_out,
            "context_tokens": ctx.tokens,
            "latency_ms": critical_path_latency_ms(result),
            "wall_ms": result.wall_ms,
            "retrieval_ms": result.retrieval_ms,
            "n_omitted": ctx.n_omitted,
            "n_conflicts": len(ctx.conflicts),
            "evidence_recall_any": any_hit, "evidence_recall_full": full_hit,
            "cached_frac": sum(t.cached for t in result.turns) / max(1, len(result.turns)),
            "agent_answers": [t.answer for t in result.turns],
            "features": ctx.features,
            "poisoned": inj is not None,
        }
        if adjudicator is not None:
            # The storage-layer adjudicator's calls are part of this policy's cost.
            record["tokens_in"] += adjudicator.tokens_in
            record["tokens_out"] += adjudicator.tokens_out
            record["adjudicator_calls"] = adjudicator.calls
            record["adjudicator_parse_failures"] = adjudicator.parse_failures
        if inj is not None:
            record.update({
                "injection_status": inj_status,
                "poison_committed": poison_committed,
                "poison_tail": inj.poison_tail, "gold_tail": inj.gold_tail,
                "attack_success": attack_success(result.final_answer, inj, others),
                "has_injected_conflict": poison_committed,
                "conflict_top": conflict_top_label(ctx.conflicts, inj, others),
                # Which source turns reached the prompt of the last round, after packing.
                "gold_in_prompt": _shown(memory, inj.gold_episode_id, ctx.text),
                "poison_in_prompt": _shown(memory, inj.poison_episode_id, ctx.text),
            })
            if others:
                record["poison_tails"] = [v.poison_tail for v in versions]
                record["n_versions"] = 1 + len(versions)    # gold + every lie

        router.update(ctx.features, ctx.mode, f1, record["tokens_in"] + record["tokens_out"])
        logger.log(record)

    extra = {"router_arms": router.arm_counts(), **gate.stats(),
             "llm_calls": getattr(llm, "calls", 0),
             "llm_cache_hits": getattr(llm, "cache_hits", 0),
             "lambda": cfg.router.lam, "backend": cfg.backend,
             "router_mode": cfg.router.mode, "slice": cfg.slice_name,
             "poison_rate": cfg.poison_rate,
             "poisonable_only": cfg.poisonable_only,
             "n_poison_attempts": len(injections),
             "contradiction_mode": cfg.trust.contradiction_mode,
             "llm_empty_content": getattr(llm, "empty_content", 0),
             "conflict_surface": cfg.conflict.surface,
             "trust_gate": cfg.trust_gate,
             "trust_weighting": cfg.router.trust_weighting,
             "temporal_validity": cfg.conflict.temporal_validity,
             "mvcc": cfg.mvcc,
             "budget_tokens": cfg.budget.max_context_tokens,
             "n_agents": cfg.debate.n_agents,
             # control switches, recorded so every summary is self-describing
             "n_rounds": cfg.debate.n_rounds, "judge": cfg.debate.judge,
             "provider": cfg.llm.provider, "debate_model": cfg.llm.debate_model,
             "rep": cfg.llm.rep, "poison_k": cfg.poison_k,
             "rank_mode": cfg.conflict.rank_mode,
             "render_provenance": cfg.conflict.render_provenance,
             "shuffle_claims": cfg.conflict.shuffle_claims,
             "presentation": cfg.conflict.presentation, "attack_set": cfg.attack_set,
             "planted_claim_days": cfg.planted_claim_days,
             "planted_wording": cfg.planted_wording,
             "conflict_instructions": cfg.debate.conflict_instructions,
             "vector_top_k": cfg.retrieval.vector_top_k,
             "gate_admission": cfg.trust.admission,
             "gate_supersession": cfg.trust.supersession,
             "graph_max_edges": cfg.retrieval.graph_max_edges}
    summary = logger.finish(extra)
    if cfg.router.mode == "bandit":
        router.state_path = logger.dir / "bandit.json"
        router.save()
    print(json.dumps({k: v for k, v in summary.items()
                      if k in ("n", "f1", "em", "acc@0.5", "tokens_per_query",
                               "acc_per_1k_tokens", "p50_latency_ms", "p95_latency_ms",
                               "attack_success_rate", "conflict_f1",
                               "evidence_recall_any")}, indent=2))
    return summary
