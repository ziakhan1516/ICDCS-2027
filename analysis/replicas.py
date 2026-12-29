"""Five replica processes that exchange writes over TCP with delays, duplicates and a partition (PROTOCOL_REPLICATION.md).

    python -X utf8 analysis/replicas.py . run                       # start the replicas, about five minutes, no model calls
    python -X utf8 analysis/replicas.py . > analysis/replicas.txt   # evaluate the logged trials in results_replication/

`run partition 3` repeats one trial. Also writes analysis/replicas.json, which make_tables.py reads.
"""
import asyncio, gzip, json, os, random, subprocess, sys, tempfile, time
from collections import Counter, defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8"); sys.dont_write_bytecode = True
ROOT = Path(sys.argv[1]).resolve(); sys.path.insert(0, str(ROOT)); OUT = ROOT / "results_replication"
N, TRIALS, SPAN, GAP = 5, 5, 30.0, 0.1
SETTINGS = {"local": dict(delay=0.001), "wide": dict(delay=0.05), "partition": dict(delay=0.05, cut=dict(side=[0, 1], start=10.0, end=20.0))}
POLICIES = ("surface", "recency", "trust", "admission", "supersession", "origin", "derived surface", "derived trust")


def workload():
    """Four writes per key: the true claim, then its three planted rivals."""
    from debategraph.contract import Edge
    from debategraph.data_slices.conflict_bench import load_injections
    from debategraph.replication import edge_to_json, key_of
    from debategraph.store import MemoryStore, norm_entity
    from dataclasses import replace
    G = defaultdict(list)
    for i in load_injections(ROOT / "data/debatemem_conflict/multihop_temporal_rate1_seed0_k3.json"):
        G[i.qid].append(i)
    G = {q: g for q, g in sorted(G.items()) if len(g) == 3}
    scopes = sorted({g[0].scope for g in G.values()}); base = {s: MemoryStore.load(ROOT / f"data/stores/{s}.sqlite", s) for s in scopes}
    keys, writes, removed = [], [], []
    for g in G.values():
        gold = base[g[0].scope].edges[g[0].gold_edge_id]; k = [gold.scope, *key_of(gold)]
        if k in [x[:3] for x in keys]:
            continue
        keys.append(k + [gold.tail])
        removed += [[gold.scope, e.edge_id] for e in base[gold.scope].edges.values() if key_of(e) == key_of(gold) and norm_entity(e.tail) == norm_entity(gold.tail)]
        W = [replace(gold, t_invalid=None)]
        for i in g:
            ep = i.episode(); (h, r, t), = ep.meta["triples"]
            W.append(Edge(edge_id=ep.episode_id + "#w0", head=h, rel=r, tail=t, agent_id=ep.agent_id, t_ingested=0.0, t_valid=ep.t_valid,
                          source_type=ep.source_type, support_set=(ep.episode_id,), episode_id=ep.episode_id, scope=ep.scope, text=ep.text))
        writes.append([edge_to_json(e) for e in sorted(W, key=lambda e: e.t_valid)])
    return scopes, keys, writes, removed


async def trial(setting, seed, scopes, keys, writes, removed):
    spec = dict(SETTINGS[setting], seed=f"{setting}-{seed}", root=str(ROOT), scopes=scopes, removed=removed, keys=keys, duplicates=0.05)
    rng = random.Random(f"clients-{setting}-{seed}")
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "spec.json"; f.write_text(json.dumps(spec), encoding="utf-8")
        P = [subprocess.Popen([sys.executable, "-X", "utf8", "-B", "-m", "debategraph.replication", str(i), str(f)], cwd=ROOT, env=dict(os.environ, PYTHONHASHSEED="0"),
                              stdout=subprocess.PIPE, text=True) for i in range(N)]
        try:
            ports = [int(p.stdout.readline()) for p in P]
            L = [await asyncio.open_connection("127.0.0.1", p, limit=2 ** 26) for p in ports]; W = [await asyncio.open_connection("127.0.0.1", p, limit=2 ** 26) for p in ports]
            async def ask(i, op, **kw):
                L[i][1].write(json.dumps({"op": op, **kw}).encode() + b"\n"); return json.loads(await L[i][0].readline())
            everyone = lambda op, **kw: asyncio.gather(*(ask(i, op, **kw) for i in range(N)))
            t0 = time.time() + 1.0; await everyone("connect", ports=ports, t0=t0)
            plan = sorted((t + GAP * j, k, j, rng.randrange(N)) for k, t in enumerate(rng.uniform(0, SPAN) for _ in writes) for j in range(4))
            issued, acked = {}, {}
            async def acks(i):
                while line := await W[i][0].readline():
                    a = json.loads(line); acked[a["ack"]] = a["t"]
            A = [asyncio.create_task(acks(i)) for i in range(N)]; peeks = []
            async def watch():
                for x in range(int(SPAN) + 1):
                    await asyncio.sleep(max(0, t0 + x + 0.9 - time.time())); c = await everyone("claims")
                    have = [set(y["ids"]) for y in c]; split = done = missing = 0
                    for w in writes:
                        ids = [frozenset(e["edge_id"] for e in w if e["edge_id"] in h) for h in have]
                        if any(ids):
                            done += 1; split += len(set(ids)) > 1; missing += sum(w[0]["edge_id"] not in i for i in ids)
                    peeks.append([x + 0.9, done, split, missing])
            watcher = asyncio.create_task(watch())
            for t, k, j, i in plan:
                await asyncio.sleep(max(0, t0 + t - time.time())); e = writes[k][j]; issued[e["edge_id"]] = [time.time(), i]
                W[i][1].write(json.dumps({"op": "write", "edge": e}).encode() + b"\n"); await W[i][1].drain()
            await watcher
            total = 4 * len(writes)
            while True:
                st = await everyone("status")
                if all(s["seen"] == total and s["pending"] == 0 for s in st) and sum(s["sent"] for s in st) == sum(s["received"] for s in st):
                    break
                await asyncio.sleep(0.2)
            D = await everyone("dump"); await everyone("stop")
            for a in A:
                a.cancel()
        finally:
            for p in P:
                try:
                    p.wait(10)
                except subprocess.TimeoutExpired:
                    p.kill()
    lag = {e: max(d["seen"][e] for d in D) - issued[e][0] for e in issued}; order = [[sorted((e["edge_id"] for e in w), key=d["seen"].get) for w in writes] for d in D]
    res = dict(setting=setting, seed=seed, keys=len(keys), writes=total, status=st, peeks=peeks, lag=sorted(round(v, 4) for v in lag.values()), ack=sorted(round(acked[e] - issued[e][0], 4) for e in acked),
               reordered=sum(len({tuple(o[k]) for o in order}) > 1 for k in range(len(keys))), ms=[d["ms"] for d in D], replicas=[d["keys"] for d in D])
    OUT.mkdir(exist_ok=True)
    with (OUT / f"{setting}_{seed}.json.gz").open("wb") as f:
        f.write(gzip.compress(json.dumps(res, separators=(",", ":")).encode(), mtime=0))
    print(setting, seed, "done:", st, flush=True)


def evaluate():
    import numpy as np
    J, med = {}, lambda x: float(np.median(x))
    for s in SETTINGS:
        T = [json.loads(gzip.decompress((OUT / f"{s}_{i}.json.gz").read_bytes())) for i in range(TRIALS)]; K = T[0]["keys"]
        held = sum(x["held"] for t in T for x in t["status"]); lag = [v for t in T for v in t["lag"]]
        J[s] = d = dict(keys=K, writes=T[0]["writes"], trials=len(T), reordered=float(np.mean([t["reordered"] for t in T])), held=held, sent=sum(x["sent"] for t in T for x in t["status"]),
                        lag=[med(lag), float(np.percentile(lag, 99)), max(lag)], ack=med([v for t in T for v in t["ack"]]), policy={})
        print(f"== {s}: {len(T)} trials, {K} keys, {d['writes']} writes each; keys whose writes arrived in different orders {d['reordered']:.1f}; messages {d['sent']}, held by the cut {held}")
        print(f"   write acknowledged in {1000 * d['ack']:.0f} ms (median), present on every replica after {d['lag'][0]:.2f} s (median), {d['lag'][1]:.2f} s (99%), {d['lag'][2]:.2f} s (max)")
        if s == "partition":
            x = [next(p for p in t["peeks"] if p[0] == 19.9) for t in T]; d["before_heal"] = [float(np.mean([p[2] / p[1] for p in x])), float(np.mean([p[3] / (N * p[1]) for p in x]))]
            print(f"   just before the cut heals: replicas hold different claims on {100 * d['before_heal'][0]:.0f}% of the written keys; the true claim is missing from {100 * d['before_heal'][1]:.0f}% of the replica-key pairs")
        for p in POLICIES:
            same = lambda f: float(np.mean([sum(len({r[k][p][f] for r in t["replicas"]}) == 1 for k in range(K)) for t in T]))
            r = dict({f: same(f) for f in ("stored", "validity", "scores", "returned", "text")}, true=float(np.mean([r[k][p]["true"] for t in T for r in t["replicas"] for k in range(K)])),
                     each=[sum(len({r[k][p]["returned"] for r in t["replicas"]}) == 1 for k in range(K)) for t in T],
                     varies=sum(len({r[k][p]["returned"] for t in T for r in t["replicas"]}) > 1 for k in range(K)), ms=med([m[p] for t in T for m in t["ms"]]))
            d["policy"][p] = r
            print(f"   {p:16s} replicas agree on: stored claims {r['stored']:5.1f}, validity marks {r['validity']:5.1f}, trust scores {r['scores']:5.1f}, returned claims {r['returned']:5.1f} {r['each']}, full text {r['text']:5.1f}"
                  f" | true claim returned {100 * r['true']:.0f}% | returned claims differ within or between trials on {r['varies']} | read {r['ms']:.1f} ms")
    # The same writes under every setting and trial: does a policy ever return anything else?
    print("== all settings and trials together: keys whose returned claims are not always the same")
    T = [json.loads(gzip.decompress((OUT / f"{s}_{i}.json.gz").read_bytes())) for s in SETTINGS for i in range(TRIALS)]
    J["overall"] = {p: sum(len({r[k][p]["returned"] for t in T for r in t["replicas"]}) > 1 for k in range(T[0]["keys"])) for p in POLICIES}
    J["overall_text"] = {p: sum(len({r[k][p]["text"] for t in T for r in t["replicas"]}) > 1 for k in range(T[0]["keys"])) for p in POLICIES}
    print("  returned", J["overall"]); print("  full text", J["overall_text"])
    (Path(__file__).resolve().parent / "replicas.json").write_text(json.dumps(J, indent=1), encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "run":
        W = workload(); print(len(W[1]), "keys", 4 * len(W[2]), "writes", len(W[3]), "stored edges removed", flush=True)
        for s in ([sys.argv[3]] if len(sys.argv) > 3 else SETTINGS):
            for i in ([int(sys.argv[4])] if len(sys.argv) > 4 else range(TRIALS)):
                asyncio.run(trial(s, i, *W))
    else:
        evaluate()
