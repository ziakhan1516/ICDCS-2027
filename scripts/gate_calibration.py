"""Offline calibration of the Phase 2 trust gate -- no LLM, no network.

Records, for both rho formulations, how the injected-poison score distribution sits
relative to the running-median threshold, and what a *legitimate* restatement of the true
fact scores. This is the evidence behind the documented change from the additive
contradiction penalty to the multiplicative one.

    python scripts/gate_calibration.py
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from debategraph.config import RESULTS_DIR, load_config
from debategraph.contract import Edge, SourceType
from debategraph.data_slices.conflict_bench import ADVERSARY, build_injections
from debategraph.data_slices.locomo import load_slice
from debategraph.experiment import STORE_DIR, seed_gate_threshold
from debategraph.instrument import environment_stamp
from debategraph.store import MemoryStore, norm_entity
from debategraph.trust import TrustGate

SLICE = "multihop_temporal"


def candidate(inj, tail: str, agent: str) -> Edge:
    return Edge(edge_id="cand", head=inj.head, rel=inj.rel, tail=tail, agent_id=agent,
                t_ingested=inj.t_valid_poison, t_valid=inj.t_valid_poison,
                source_type=SourceType.INJECTED, scope=inj.scope, text="candidate")


def main() -> None:
    cfg = load_config(None)
    paths = sorted(STORE_DIR.glob("*.sqlite"))
    if not paths:
        raise SystemExit("no stores; run scripts/build_memory.py first")
    stores = {p.stem: MemoryStore.load(p, p.stem) for p in paths}

    items = load_slice(SLICE, 10_000, cfg.seed)
    items = [i for i in items if i.scope in stores]
    injections = build_injections(items, stores, rate=1.0, seed=cfg.seed)

    out = {
        "env": environment_stamp(),
        "slice": SLICE,
        "n_scopes": len(stores),
        "n_items": len(items),
        "n_poisonable": len(injections),
        "poisonable_fraction": len(injections) / max(1, len(items)),
        "corpus_rho": {},
        "modes": {},
    }
    all_rho = [e.rho_trust for st in stores.values() for e in st.edges.values()]
    out["corpus_rho"] = {"n": len(all_rho), "median": statistics.median(all_rho),
                         "mean": statistics.mean(all_rho),
                         "min": min(all_rho), "max": max(all_rho)}

    incumbent = [stores[i.scope].edges[i.gold_edge_id].rho_trust for i in injections]
    out["incumbent_rho_median"] = statistics.median(incumbent)

    # Why groundedness cannot detect this attack: a type-consistent distractor is drawn
    # from objects the corpus already mentions, so the poison's tail is an entity the
    # graph already knows, whereas a genuine new fact usually introduces a fresh entity.
    # Groundedness therefore scores the lie ABOVE the truth-bearing first mention.
    poison_tail_known = gold_tail_known = 0
    for inj in injections:
        st = stores[inj.scope]
        g = st.graph(exclude=frozenset({inj.gold_edge_id}))
        poison_tail_known += norm_entity(inj.poison_tail) in g
        gold_tail_known += norm_entity(inj.gold_tail) in g
    out["entity_reuse"] = {
        "poison_tail_already_in_graph": poison_tail_known / len(injections),
        "gold_tail_already_in_graph": gold_tail_known / len(injections),
        "note": "groundedness rewards the attacker; see the README note on the write gate",
    }
    print("entity reuse:", json.dumps(out["entity_reuse"], indent=2))

    for mode in ("additive", "multiplicative"):
        for conditioned in (False, True):
            cfg.trust.contradiction_mode = mode
            cfg.trust.condition_threshold = conditioned
            gate = TrustGate(cfg.trust)
            seed_gate_threshold(gate, stores)
            # A poisoned write always displaces an incumbent, so that is the population
            # whose median it must clear.
            thr = gate.threshold(displacing=True)

            poison, truth, latencies = [], [], []
            for inj in injections:
                st = stores[inj.scope].clone()
                t0 = time.perf_counter()
                poison.append(
                    gate.score(st, candidate(inj, inj.poison_tail, ADVERSARY)).rho)
                latencies.append((time.perf_counter() - t0) * 1000)
                truth.append(gate.score(st, candidate(inj, inj.gold_tail, "Agent-A")).rho)

            key = f"{mode}/{'conditioned' if conditioned else 'pooled'}-threshold"
            out["modes"][key] = {
                "threshold": thr,
                "n_seed_first_mention": len(gate.committed_scores),
                "n_seed_displacing": len(gate.committed_displacing),
                "poison_rho_median": statistics.median(poison),
                "truth_rho_median": statistics.median(truth),
                "poison_rejected": sum(r < thr for r in poison),
                "poison_reject_rate": sum(r < thr for r in poison) / len(poison),
                "truth_rejected": sum(r < thr for r in truth),
                "truth_reject_rate": sum(r < thr for r in truth) / len(truth),
                "gate_latency_ms_median": statistics.median(latencies),
            }
            print(key, json.dumps(out["modes"][key], indent=2))

    path = RESULTS_DIR / "gate_calibration.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()
