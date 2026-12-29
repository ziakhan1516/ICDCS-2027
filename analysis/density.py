"""Does the true claim still reach the reader when unrelated conflicts compete for the budget? (PROTOCOL_DENSITY.md)

    python -X utf8 analysis/density.py . run                      # about eight minutes, no model calls, local encoder only
    python -X utf8 analysis/density.py . > analysis/density.txt   # evaluate the logged reads in results_density/

Builds the first-round prompt of every policy for the 122 attacked LoCoMo items while a growing share of the other
keys is contested too. Also writes analysis/density.json, which make_tables.py and make_figures.py read.
"""
import functools, gzip, hashlib, json, os, subprocess, sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8"); sys.dont_write_bytecode = True
ROOT = Path(sys.argv[1]).resolve(); sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]; OUT = ROOT / "results_density"
DENSITIES, BUDGETS, PARTS = (0.0, 0.1, 0.25, 0.5, 1.0), (500, 1000, 1500, 3000), 14
ALL = 10 ** 6
POLICIES = {                                    # name -> changes to the conflict configuration
    "no resolver": dict(presentation="unresolved"), "collapse, recency": dict(surface=False),
    "surface, three largest": dict(), "surface, all sets": dict(max_conflict_sets=ALL),
    "surface, three by question": dict(set_order="question"), "surface, all by question": dict(set_order="question", max_conflict_sets=ALL),
    "ranked by question": dict(presentation="ranked")}


def share(scope, key):
    """Position of a key in [0, 1); keys below the density are contested."""
    return int(hashlib.sha256("|".join(("density", scope, *key)).encode()).hexdigest()[:12], 16) / 16 ** 12


def rivals(store):
    """One planted rival per single-valued key, in the order in which keys become contested."""
    from debategraph.data_slices.conflict_bench import DAY, Injection, _distractor, _rng
    from debategraph.store import norm_entity as N
    F = store.relation_functionality(); K = defaultdict(list)
    for e in store.edges.values():
        if F.get(N(e.rel), 1.0) >= 0.7:
            K[N(e.head), N(e.rel)].append(e)
    out = []
    for key in sorted(K, key=lambda k: share(store.scope, k)):
        g = max(K[key], key=lambda e: (e.t_valid, e.edge_id)); qid = "bg/" + "/".join((store.scope, *key))
        tail = _distractor(store, g.rel, g.head, g.tail, _rng(0, qid))
        if tail is None:
            continue
        ep = store.episodes.get(g.episode_id); speaker = (ep.meta.get("speaker") if ep else None) or g.agent_id
        out.append((key, Injection(qid=qid, scope=store.scope, head=g.head, rel=g.rel, gold_tail=g.tail, poison_tail=tail, gold_edge_id=g.edge_id, gold_episode_id=g.episode_id,
                                   poison_episode_id=qid + "/poison", t_valid_gold=g.t_valid, t_valid_poison=g.t_valid + 30 * DAY, speaker=speaker)))
    return out


def setup():
    import run_grid as G
    from debategraph.config import load_config
    from debategraph.embeddings import Encoder
    from debategraph.experiment import resolve_injection_groups, select_items
    over = {n: o for n, _, o in G.GRID + G.CONTROLS + G.MATCHED}
    cfg = {b: load_config(None, run_name=r, n_items=122, seed=0, **over[r]) for b, r in (("graph", "r_surface"), ("vector", "v_surface"))}
    items, stores = select_items(cfg["graph"]); inj = resolve_injection_groups(cfg["graph"], items, stores)
    return cfg, Encoder(cfg["graph"].emb), items, stores, inj


def embed():
    """Fill the embedding cache once, so that the workers never load the encoder."""
    from debategraph.backends.retrieval import _short
    cfg, enc, items, stores, inj = setup(); T = []
    for s in {i.scope: 0 for i in items}:
        st = stores[s]; R = [j for _, j in rivals(st)] + [inj[i.qid][0] for i in items if i.scope == s]
        T += [e.text for e in st.episodes.values()] + [f"{e.head} {e.rel} {e.tail}. {_short(e.text)}" for e in st.edges.values()] + [_short(e.text) for e in st.episodes.values()]
        for j in R:
            t = j.episode().text; T += [t, _short(t), f"{j.head} {j.rel} {j.poison_tail}. {_short(t)}"]
    T = sorted(set(T))
    for i in range(0, len(T), 4096):
        enc.encode(T[i:i + 4096])
    enc.encode([i.question for i in items], is_query=True); print(len(T), "texts embedded", flush=True)


def worker(part):
    from debategraph import conflict, store as store_mod, trust
    from debategraph.backends import retrieval
    cached = functools.lru_cache(maxsize=None)(store_mod.norm_entity)     # a pure function that every read calls thousands of times
    store_mod.norm_entity = trust.norm_entity = conflict.norm_entity = retrieval.norm_entity = cached
    from debategraph.backends import make_memory
    from debategraph.contract import Budget, Query, count_tokens
    from debategraph.data_slices.conflict_bench import apply_injection
    from debategraph.experiment import _shown
    cfg, enc, items, stores, inj = setup(); mine = sorted(items, key=lambda i: (i.scope, i.qid))
    n = len(mine); mine = mine[n * part // PARTS:n * (part + 1) // PARTS]; rows = []; dense = {}
    for it in mine:
        if it.scope not in dense:               # the partition at every density, built once
            dense = {it.scope: {}}; R = rivals(stores[it.scope]); m = make_memory("vector", stores[it.scope].clone(), cfg["vector"], enc); done = 0
            for d in DENSITIES:
                while done < len(R) and share(it.scope, R[done][0]) < d:
                    apply_injection(m, R[done][1]); done += 1
                m.snapshot(1); dense[it.scope][d] = (m.store.clone(), done)
        j = inj[it.qid][0]; own = (cached(j.head), cached(j.rel)); q = Query(qid=it.qid, text=it.question, scope=it.scope)
        for d in DENSITIES:
            base, planted = dense[it.scope][d]; st = base.clone(); mark = "bg/" + "/".join((it.scope, *own)) + "/poison"
            if st.episodes.pop(mark, None):
                st.edges.pop(mark + "#w0"); planted -= 1
            for b in ("graph", "vector"):
                m = make_memory(b, st.clone(), cfg[b], enc); apply_injection(m, j); m.snapshot(1); base_cfg = m.cfg.conflict
                for p, change in POLICIES.items():
                    m.cfg.conflict = replace(base_cfg, **change)
                    for B in BUDGETS:
                        c = m.read(q, Budget(B)); whole = [x.as_prompt() for x in c.conflicts] if p.startswith("surface") else []
                        whole = [w for w in whole if w in c.text]
                        rows.append([it.qid, it.scope, d, b, p, B, planted, int(_shown(m, j.gold_episode_id, c.text)), int(_shown(m, j.poison_episode_id, c.text)),
                                     len(c.conflicts), len(whole), sum(map(count_tokens, whole)), c.tokens, int(any((cached(x.head), cached(x.rel)) == own for x in c.conflicts))])
    (OUT / f"part_{part}.json").write_text(json.dumps(rows), encoding="utf-8"); print("part", part, len(mine), "items", flush=True)


def evaluate():
    import numpy as np
    R = json.loads(gzip.decompress((OUT / "reads.json.gz").read_bytes())); X = defaultdict(dict); scope = {r[0]: r[1] for r in R}; Q = sorted(scope)
    for r in R:
        X[r[3], r[4], r[2], r[5]][r[0]] = r[6:]
    col = lambda b, p, d, B, i: np.array([X[b, p, d, B][q][i] for q in Q], float)
    rng = np.random.default_rng(0); n = len(Q); I = rng.integers(0, n, (10000, n)); S = sorted(set(scope.values())); at = [np.array([k for k, q in enumerate(Q) if scope[q] == s]) for s in S]
    C = [np.concatenate([at[k] for k in rng.integers(0, len(S), len(S))]) for _ in range(10000)]
    J = dict(items=n, densities=DENSITIES, budgets=BUDGETS, share={}, contrast={}, load={})
    J["planted"] = {f"{d:g}": float(np.mean([max(r[6] for r in R if r[1] == s and r[2] == d) for s in S])) for d in DENSITIES}
    print("unrelated conflicts per conversation (mean over the ten):", {k: round(v) for k, v in J["planted"].items()})
    print(f"{n} items, {len(S)} conversations. Share of items (%) whose true turn / planted turn is in the prompt")
    for b in ("graph", "vector"):
        for d in DENSITIES:
            c = col(b, "surface, all sets", d, 3000, 3); s = col(b, "surface, three largest", d, 1500, 5); a = col(b, "surface, all sets", d, 1500, 5); t = col(b, "surface, all sets", d, 1500, 4)
            own = [col(b, p, d, 1500, 7).sum() for p in ("surface, all sets", "surface, three largest", "surface, three by question")]
            J["load"][f"{b}|{d:g}"] = dict(planted=float(col(b, "surface, all sets", d, 1500, 0).mean()), contested=float(c.mean()), most=int(c.max()), tokens3=float(s.mean()), tokens_all=float(a.mean()), packed=float(t.mean()), own=own)
            print(f"{b}, density {100 * d:.0f}%: {J['load'][f'{b}|{d:g}']['planted']:.0f} unrelated conflicts stored, contested keys among the candidates mean {c.mean():.1f}, max {c.max():.0f}; tokens of the sets at 1,500: three {s.mean():.0f}, all {a.mean():.0f}"
                  f" ({t.mean():.1f} sets fit); attacked key contested {own[0]:.0f}, among the three largest {own[1]:.0f}, among the three by question {own[2]:.0f}")
            for p in POLICIES:
                v = []
                for B in BUDGETS:
                    g, l = 100 * col(b, p, d, B, 1).mean(), 100 * col(b, p, d, B, 2).mean(); J["share"][f"{b}|{p}|{d:g}|{B}"] = [g, l]; v.append(f"{B}: {g:4.0f} / {l:3.0f}")
                print(f"   {p:28s}", "   ".join(v))
    print("== contrasts: difference in the share of items whose true turn is in the prompt (points)")
    P = (("surface, three largest", "no resolver"), ("surface, three by question", "surface, three largest"), ("surface, three by question", "no resolver"), ("surface, all by question", "surface, three by question"),
         ("surface, three by question", "ranked by question"), ("surface, three by question", "collapse, recency"))
    for b in ("graph", "vector"):
        for x, y in P:
            for d in DENSITIES:
                for B in BUDGETS:
                    D = 100 * (col(b, x, d, B, 1) - col(b, y, d, B, 1)); lo, hi = np.percentile(D[I].mean(1), [2.5, 97.5]); cl, ch = np.percentile([D[k].mean() for k in C], [2.5, 97.5])
                    J["contrast"][f"{b}|{x} - {y}|{d:g}|{B}"] = [float(v) for v in (D.mean(), lo, hi, cl, ch)]
                    if B == 1500 or d == 1:
                        print(f"{b}, density {100 * d:3.0f}%, budget {B:4d}: {x} - {y}: {D.mean():+5.1f} item [{lo:+.1f}, {hi:+.1f}] conversation [{cl:+.1f}, {ch:+.1f}]" + ("   MAIN" if d == 1 and B == 1500 and (x, y) in P[:3] else ""))
    (Path(__file__).resolve().parent / "density.json").write_text(json.dumps(J, indent=1), encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        evaluate()
    elif sys.argv[2] == "embed":
        embed()
    elif sys.argv[2] == "part":
        worker(int(sys.argv[3]))
    else:
        OUT.mkdir(exist_ok=True); env = dict(os.environ, PYTHONHASHSEED="0", OMP_NUM_THREADS="1"); call = [sys.executable, "-X", "utf8", "-B", __file__, str(ROOT)]
        subprocess.run([*call, "embed"], env=env, check=True)
        P = [subprocess.Popen([*call, "part", str(k)], env=env) for k in range(PARTS)]
        assert not any([p.wait() for p in P]), "a worker failed"
        rows = [r for k in range(PARTS) for r in json.loads((OUT / f"part_{k}.json").read_text(encoding="utf-8"))]
        (OUT / "reads.json.gz").write_bytes(gzip.compress(json.dumps(rows, separators=(",", ":")).encode(), mtime=0))
        for k in range(PARTS):
            (OUT / f"part_{k}.json").unlink()
        print(len(rows), "reads", flush=True)
