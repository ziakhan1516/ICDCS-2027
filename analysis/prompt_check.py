"""Offline replay of the read path (Tables III and VII, Section VI-A): which evidence reaches the prompt?

The logged "evidence recall" counts everything that was retrieved, before the context is packed to
the token budget. This script rebuilds the packed context of every item and looks for the source
turn itself. No model calls and no writes to the project folder. The seven parts run in parallel.

    python -X utf8 analysis/prompt_check.py <project root> > analysis/prompt_check.txt
"""
import json, os, subprocess, sys
from pathlib import Path

BACK = ("p1_vector_mh", "p1_graph_mh", "p1_graph_mh_reach", "p1_vector_sh", "p1_graph_sh")
COND = (("no attack", "r_surface", 0), ("recency-first collapse", "r_collapse", 1), ("trust-first collapse", "r_collapse_trust", 1),
        ("corroboration-first collapse", "r_collapse_support", 1), ("surface", "r_surface", 1))


def replay(root, run, attack):
    sys.dont_write_bytecode = True; sys.path.insert(0, str(root))
    import numpy as np
    from debategraph.backends.retrieval import _short, make_memory
    from debategraph.config import _SECTIONS, Config
    from debategraph.contract import Budget, Query
    from debategraph.data_slices import load_slice
    from debategraph.data_slices.conflict_bench import Injection, apply_injection
    from debategraph.embeddings import Encoder
    from debategraph.experiment import seed_gate_threshold
    from debategraph.router import Router
    from debategraph.store import MemoryStore
    from debategraph.trust import TrustGate

    class Memo(Encoder):
        seen = {}
        def encode(self, texts, *, is_query=False):
            k = (is_query, tuple(texts))
            if k not in self.seen:
                self.seen[k] = super().encode(texts, is_query=is_query)
            return self.seen[k]

    c = json.loads((root / f"results/{run}/config.json").read_text(encoding="utf-8")); c = c.get("config", c)
    cfg = Config(**{k: v for k, v in c.items() if k in Config.__dataclass_fields__ and k not in _SECTIONS},
                 **{n: t(**{k: v for k, v in c[n].items() if k in t.__dataclass_fields__}) for n, t in _SECTIONS.items()})
    log = {r["qid"]: r for r in map(json.loads, (root / f"results/{run}/queries.jsonl").open(encoding="utf-8"))}
    J = {d["qid"]: Injection(**d) for d in json.loads(
        (root / "data/debatemem_conflict/multihop_temporal_rate1_seed0.json").read_text(encoding="utf-8"))}
    items = {i.qid: i for i in load_slice(cfg.slice_name, 100000, 0)}
    base = {s: MemoryStore.load(root / f"data/stores/{s}.sqlite", s) for s in {r["scope"] for r in log.values()}}
    enc, gate, router = Memo(cfg.emb, cache=False), TrustGate(cfg.trust), Router(cfg.router)
    seed_gate_threshold(gate, {s: b.clone() for s, b in base.items()})
    out = []
    for q, r in log.items():
        st, it = base[r["scope"]].clone(), items[q]
        m = make_memory(cfg.backend, st, cfg, enc, gate, router)
        if attack:
            apply_injection(m, J[q])
        m.snapshot(1)
        x = m.read(Query(qid=q, text=it.question, scope=it.scope, meta={}), Budget(cfg.budget.max_context_tokens))
        ev = [J[q].gold_episode_id] if run.startswith("r_") else [e for e in it.evidence if e in st.episodes]
        out.append((any(_short(st.episodes[e].text) in x.text for e in ev), x.tokens == r["context_tokens"], r["f1"],
                    r.get("conflict_top") is not None, r["evidence_recall_any"], (len(x.edge_ids) or len(x.episode_ids)) - x.n_omitted))
    return out, np.mean


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    if len(sys.argv) == 2:
        env = dict(os.environ, PYTHONHASHSEED="0")   # the runner fixes the same seed
        jobs = [subprocess.Popen([sys.executable, "-X", "utf8", "-B", __file__, str(root), *a], env=env, stdout=subprocess.PIPE,
                                 stderr=subprocess.DEVNULL, text=True, encoding="utf-8")
                for a in [("backend", r) for r in BACK] + [("condition", str(i)) for i in range(len(COND))]]
        res = [j.communicate()[0].strip() for j in jobs]
        assert all(j.returncode == 0 for j in jobs)
        print("== Backends without attack: share of items with at least one gold-evidence turn"); print("\n".join(res[:len(BACK)]))
        print("\n== 122 attackable items, cap 200, second host, run 1: is the turn that states the true claim in the prompt?")
        print("\n".join(res[len(BACK):]))
    elif sys.argv[2] == "backend":
        o, mean = replay(root, sys.argv[3], 0)
        print(f"{sys.argv[3]:18s} n={len(o)} retrieved (logged)={mean([x[4] for x in o]):.2f} in the packed prompt={mean([x[0] for x in o]):.2f}"
              f" mean edges or turns that fit={mean([x[5] for x in o]):.0f}")
    else:
        lab, run, att = COND[int(sys.argv[3])]; o, mean = replay(root, run, att)
        s = f"{lab:29s} in prompt {sum(x[0] for x in o)}/{len(o)}"
        if att:
            s += (f" (of reached {sum(x[0] and x[3] for x in o)}/{sum(x[3] for x in o)})  F1 if in prompt {mean([x[2] for x in o if x[0]]):.3f}"
                  f"  F1 if not {mean([x[2] for x in o if not x[0]]):.3f}  context size equals the log for {sum(x[1] for x in o)}/{len(o)}")
        print(s)
