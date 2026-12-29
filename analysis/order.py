"""Delivery-order sensitivity: do copies of the store agree after the same writes in different orders?

    python -X utf8 analysis/order.py . > analysis/order.txt      # offline, no model calls

For every multi-version item, the true claim and its three planted rivals are written to a copy of
the partition in each of the 24 possible orders. The true claim is first removed from the
corpus, so all four are ordinary writes. Copies are compared in three ways: by the claims they store,
by the metadata of those claims (validity marks and trust scores) and by the claims a read returns. This simulates delivery order only. There is no network and no replication protocol.
"""
import json, os, subprocess, sys
from collections import defaultdict
from dataclasses import replace
from itertools import permutations
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
SHARDS = 2
WRITE = {"append": dict(), "admission": dict(supersession=False), "supersession": dict(admission=False), "both": dict()}


def run(root, mode, shard):
    sys.path.insert(0, str(root)); sys.dont_write_bytecode = True
    from debategraph.config import ConflictConfig, TrustConfig
    from debategraph.conflict import find_conflicts
    from debategraph.contract import Edge
    from debategraph.data_slices.conflict_bench import load_injections
    from debategraph.experiment import seed_gate_threshold
    from debategraph.store import MemoryStore, norm_entity
    from debategraph.trust import TrustGate

    groups = defaultdict(list)
    for i in load_injections(root / "data/debatemem_conflict/multihop_temporal_rate1_seed0_k3.json"):
        groups[i.qid].append(i)
    groups = {q: g for q, g in groups.items() if len(g) == 3}
    base = {s: MemoryStore.load(root / f"data/stores/{s}.sqlite", s) for s in {g[0].scope for g in groups.values()}}
    cfg = TrustConfig(**WRITE[mode]); seeded = TrustGate(cfg); seed_gate_threshold(seeded, base)
    same = lambda a, b: norm_entity(a) == norm_entity(b)
    res = []
    for q, g in sorted(groups.items())[shard::SHARDS]:
        st0 = base[g[0].scope].clone(); gold = st0.edges[g[0].gold_edge_id]
        key = (norm_entity(gold.head), norm_entity(gold.rel))
        # Drop every stored assertion of the true claim, so that its write is a real write.
        for eid in [e.edge_id for e in st0.edges.values() if (norm_entity(e.head), norm_entity(e.rel)) == key and same(e.tail, gold.tail)]:
            del st0.edges[eid]
        W = [replace(gold, t_invalid=None)]
        for i in g:
            ep = i.episode(); (h, r, t), = ep.meta["triples"]
            W.append(Edge(edge_id=ep.episode_id + "#w0", head=h, rel=r, tail=t, agent_id=ep.agent_id, t_ingested=0.0, t_valid=ep.t_valid,
                          source_type=ep.source_type, support_set=(ep.episode_id,), episode_id=ep.episode_id, scope=ep.scope, text=ep.text))
        seen = defaultdict(set); kept = {"surface": [], "recency": [], "trust": []}
        start = TrustGate(cfg)
        start.committed_scores, start.committed_displacing = seeded.committed_scores, seeded.committed_displacing
        done = {(): (st0, start)}                   # orders with a common prefix share its state
        for order in permutations(range(4)):
            for k in range(1, 5):
                if order[:k] not in done:
                    st, gate = done[order[:k - 1]]
                    st, gate = st.clone(), replace(gate, credibility=dict(gate.credibility), committed_scores=list(gate.committed_scores),
                                                   committed_displacing=list(gate.committed_displacing))
                    gate.evaluate(st, replace(W[order[k - 1]]), enabled=mode != "append")
                    done[order[:k]] = st, gate
            st = done[order][0]
            E = [e for e in st.edges.values() if (norm_entity(e.head), norm_entity(e.rel)) == key]
            seen["claims"].add(frozenset(e.edge_id for e in E))
            seen["validity"].add(frozenset((e.edge_id, e.t_invalid) for e in E))
            seen["scores"].add(frozenset((e.edge_id, round(e.rho_trust, 9)) for e in E))
            for name, rank in (("recency", "default"), ("trust", "trust")):
                C = find_conflicts(st, E, ConflictConfig(rank_mode=rank))
                top = C[0].ranked[0].tail if C else (E[0].tail if E else "")
                seen[name].add(norm_entity(top)); kept[name].append(same(top, gold.tail))
                if rank == "default":
                    shown = [e.tail for e in C[0].ranked] if C else [e.tail for e in E]
                    seen["surface"].add(frozenset(map(norm_entity, shown))); kept["surface"].append(any(same(t, gold.tail) for t in shown))
        res.append({k: len(v) == 1 for k, v in seen.items()} | {"kept_" + k: sum(v) / 24 for k, v in kept.items()} | {"all_" + k: all(v) for k, v in kept.items()})
    print(json.dumps(res))


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    if len(sys.argv) > 2:
        run(root, sys.argv[2], int(sys.argv[3]))
    else:
        env = dict(os.environ, PYTHONHASHSEED="0")
        J = {(m, i): subprocess.Popen([sys.executable, "-X", "utf8", "-B", __file__, str(root), m, str(i)], env=env, stdout=subprocess.PIPE, text=True, encoding="utf-8")
             for m in WRITE for i in range(SHARDS)}
        L = {k: json.loads(j.communicate()[0].strip().splitlines()[-1]) for k, j in J.items()}
        R = []
        for mode in WRITE:
            res = [x for i in range(SHARDS) for x in L[mode, i]]; m = lambda k: sum(x[k] for x in res)
            R.append({"mode": mode, "n": len(res), **{k: m(k) for k in ("claims", "validity", "scores", "surface", "recency", "trust", "all_surface", "all_recency", "all_trust")},
                      **{k: m(k) / len(res) for k in ("kept_surface", "kept_recency", "kept_trust")}})
        print("four writes on one key, all 24 delivery orders; items on which every copy agrees, and share of copies that return the true claim")
        for r in R:
            print(f"{r['mode']:13s} n={r['n']}  stored claims agree {r['claims']:3d}, their validity marks {r['validity']:3d}, their trust scores {r['scores']:3d} | " + " | ".join(
                f"{k}: agrees {r[k]:3d}, returns the true claim {r['kept_' + k]:.3f} (in every copy {r['all_' + k]})" for k in ("surface", "recency", "trust")))
        (Path(__file__).resolve().parent / "order.json").write_text(json.dumps(R, indent=1), encoding="utf-8")
