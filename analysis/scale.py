"""Agreement and cost with more replicas, more load and larger memories (PROTOCOL_SCALE.md).

    python -X utf8 analysis/scale.py . replicas      # part A, about 15 minutes, no model calls
    python -X utf8 analysis/scale.py . arrival       # trust computed on arrival, replayed from the logged orders of part A
    python -X utf8 analysis/scale.py . load          # part B
    python -X utf8 analysis/scale.py . reads         # part C
    python -X utf8 analysis/scale.py . > analysis/scale.txt   # evaluate the logs in results_scale/

Also writes analysis/scale.json, which make_tables.py reads.
"""
import asyncio, gzip, json, multiprocessing, os, random, statistics, subprocess, sys, tempfile, time
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8"); sys.dont_write_bytecode = True
ROOT = Path(sys.argv[1]).resolve(); sys.path[:0] = [str(ROOT), str(ROOT / "analysis")]; OUT = ROOT / "results_scale"
SIZES, TRIALS, SPAN, GAP = (5, 10, 20, 40), 3, 30.0, 0.1
RATES, SECONDS = (50, 200, 800), 10.0
CLAIMS, EDGES = (2, 4, 8, 16, 32, 64), (1000, 4000, 16000, 64000)
now = time.perf_counter                                    # one clock for all processes of the computer


def cuts(n, kind):
    if kind == "none":
        return []
    if kind == "one":
        return [dict(side=list(range(2 * n // 5)), start=10.0, end=20.0)]
    return [dict(side=s, start=a, end=a + 4.0) for a, s in ((6.0, list(range(2 * n // 5))), (13.0, list(range(0, n, 2))), (20.0, list(range(n // 4, 3 * n // 4))))]


def save(name, res):
    OUT.mkdir(exist_ok=True); (OUT / f"{name}.json.gz").write_bytes(gzip.compress(json.dumps(res, separators=(",", ":")).encode(), mtime=0))


def load(name):
    return json.loads(gzip.decompress((OUT / f"{name}.json.gz").read_bytes()))


async def trial(n, seed, kind, W, plan, delay, duplicates, read):
    """Start n replicas, send the planned writes and return the logs. `plan` holds (time, edge) pairs in order of time."""
    scopes, keys, _, removed = W; C = cuts(n, kind); rng = random.Random(f"scale-clients-{n}-{kind}-{seed}")
    spec = dict(seed=f"scale-{n}-{kind}-{seed}", root=str(ROOT), scopes=scopes, removed=removed, keys=keys, delay=delay, duplicates=duplicates, cuts=C)
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "spec.json"; f.write_text(json.dumps(spec), encoding="utf-8")
        P = [subprocess.Popen([sys.executable, "-X", "utf8", "-B", "-m", "debategraph.scale", str(i), str(f)], cwd=ROOT, env=dict(os.environ, PYTHONHASHSEED="0", OMP_NUM_THREADS="1"),
                              stdout=subprocess.PIPE, text=True) for i in range(n)]
        try:
            ports = [int(p.stdout.readline()) for p in P]; lim = dict(limit=2 ** 26)
            L = [await asyncio.open_connection("127.0.0.1", p, **lim) for p in ports]; V = [await asyncio.open_connection("127.0.0.1", p, **lim) for p in ports]
            async def ask(i, op, **kw):
                L[i][1].write(json.dumps({"op": op, **kw}).encode() + b"\n"); return json.loads(await L[i][0].readline())
            everyone = lambda op, **kw: asyncio.gather(*(ask(i, op, **kw) for i in range(n)))
            await everyone("connect", ports=ports); t0 = now() + 1.0; await everyone("start", t0=t0)
            issued, acked = {}, {}
            async def acks(i):
                while line := await V[i][0].readline():
                    acked[json.loads(line)["ack"]] = now()
            A = [asyncio.create_task(acks(i)) for i in range(n)]
            for t, e in plan:
                if (w := t0 + t - now()) > 0:
                    await asyncio.sleep(w)
                i = rng.randrange(n); issued[e["edge_id"]] = (now(), i); V[i][1].write(json.dumps({"op": "write", "edge": e}).encode() + b"\n")
            while True:
                await asyncio.sleep(0.5); st = await everyone("status")
                if all(s["seen"] == len(plan) and not s["pending"] for s in st) and sum(s["sent"] for s in st) == sum(s["received"] for s in st):
                    break
            D = [d["arrived"] for d in await everyone("arrivals")]; K = [d["keys"] for d in await everyone("read")] if read else None
            await everyone("stop")
            for a in A:
                a.cancel()
        finally:
            for p in P:
                try:
                    p.wait(20)
                except subprocess.TimeoutExpired:
                    p.kill()
    ids = [e["edge_id"] for _, e in plan]; at = [dict(d) for d in D]
    res = dict(replicas=n, kind=kind, seed=seed, cuts=C, writes=len(plan), status=st, ack=[round(1000 * (acked[e] - issued[e][0]), 3) for e in ids],
               lag=[round(1000 * (max(a[e] for a in at) - issued[e][0]), 3) for e in ids], late=round(1000 * max(issued[e][0] - t0 - t for (t, _), e in zip(plan, ids)), 1), keys=K)
    if read:                                       # the arrival order of every replica, as positions in the plan, with times in ms
        pos = {e: k for k, e in enumerate(ids)}; res |= dict(ids=ids, arrived=[[[pos[e], round(1000 * (t - t0), 1)] for e, t in d] for d in D])
    return res


def part_a(W):
    for n, kind in [(n, "one") for n in SIZES] + [(20, "three")]:
        for seed in range(TRIALS):
            rng = random.Random(f"scale-plan-{n}-{kind}-{seed}"); X = W[2]
            plan = sorted(((t + GAP * j, X[k][j]) for k, t in enumerate(rng.uniform(0, SPAN) for _ in X) for j in range(4)), key=lambda x: x[0])
            r = asyncio.run(trial(n, seed, kind, W, plan, 0.05, 0.05, True)); save(f"replicas_{n}_{kind}_{seed}", r)
            print(n, kind, seed, "same text on", sum(len({x[k][0] for x in r["keys"]}) == 1 for k in range(len(W[1]))), "of", len(W[1]), "keys; worst lateness of the client", r["late"], "ms", flush=True)


def part_b(W):
    tails = [e["tail"] for w in W[2] for e in w]
    for n in SIZES:
        for rate in RATES:
            for seed in range(TRIALS):
                rng = random.Random(f"scale-load-{n}-{rate}-{seed}"); m = int(rate * SECONDS); times = sorted(rng.uniform(0, SECONDS) for _ in range(m)); plan = []
                for k, t in enumerate(times):
                    e = dict(rng.choice(W[2])[1]); e.update(edge_id=f"load-{k}", tail=f"{rng.choice(tails)} {k}", t_valid=e["t_valid"] + k); plan.append((t, e))
                r = asyncio.run(trial(n, seed, "none", W, plan, 0.001, 0.0, False)); save(f"load_{n}_{rate}_{seed}", r)
                print(n, rate, seed, "ack ms", statistics.median(r["ack"]), "all replicas ms", statistics.median(r["lag"]), "late", r["late"], flush=True)


def on_arrival(name):
    """Winner by trust on every replica when scores are fixed on arrival, with the code of the first test."""
    from debategraph.config import TrustConfig
    from debategraph.replication import ARRIVAL, digest, edge_from_json, fresh_gate, read_key
    from debategraph.scale import cache_names
    from debategraph.store import MemoryStore, norm_entity
    from debategraph.trust import TrustGate
    from debategraph.experiment import seed_gate_threshold
    import replicas
    cache_names(); name, i = name; r = load(name); scopes, keys, writes, removed = replicas.workload()
    base = {s: MemoryStore.load(ROOT / f"data/stores/{s}.sqlite", s) for s in scopes}; seeded = TrustGate(TrustConfig()); seed_gate_threshold(seeded, base)
    for s, e in removed:
        base[s].edges.pop(e, None)
    E = {e["edge_id"]: e for w in writes for e in w}; cfg, on = ARRIVAL["append"]; gate = fresh_gate(seeded, cfg)
    for k, _ in r["arrived"][i]:
        e = edge_from_json(E[r["ids"][k]]); gate.evaluate(base[e.scope], e, enabled=on)
    out = []
    for s, h, rel, true in keys:
        c, X = read_key(base[s], (h, rel), "trust"); out.append([digest(norm_entity(c.ranked[0].tail) if c else sorted(e.tail for e in X)), int(bool(c) and norm_entity(c.ranked[0].tail) == norm_entity(true))])
    return name, i, out


def arrival():
    jobs = [(p.name[:-8], i) for p in sorted(OUT.glob("replicas_*.json.gz")) for i in range(load(p.name[:-8])["replicas"])]; T = defaultdict(dict)
    with multiprocessing.Pool(13) as pool:
        for name, i, out in pool.imap_unordered(on_arrival, jobs, chunksize=4):
            T[name][i] = out
    save("arrival", {k: [v[i] for i in range(len(v))] for k, v in sorted(T.items())}); print(len(jobs), "replicas replayed", flush=True)


def part_c(W):
    from debategraph.config import TrustConfig
    from debategraph.replication import derived, edge_from_json, key_of, read_key
    from debategraph.scale import KeyReader, cache_names
    from debategraph.store import MemoryStore, norm_entity
    from debategraph.trust import TrustGate
    from debategraph.experiment import seed_gate_threshold
    cache_names(); scopes, keys, writes, removed = W
    base = {s: MemoryStore.load(ROOT / f"data/stores/{s}.sqlite", s) for s in scopes}; seeded = TrustGate(TrustConfig()); seed_gate_threshold(seeded, base)
    for s, e in removed:
        base[s].edges.pop(e, None)
    show = lambda c, E: c.as_prompt() if c else "\n".join(sorted(e.text for e in E)); res = dict(same=0, same_trust=0, keys=len(keys), slow=[], fast=[], grid=[])
    R = {s: KeyReader(b, seeded) for s, b in base.items()}
    for (s, h, r, _), w in zip(keys, writes):              # is the new implementation exactly the first one?
        C = [edge_from_json(e) for e in w]; t = now(); slow = show(*read_key(derived(base[s], C, seeded), (h, r))); res["slow"].append(1000 * (now() - t))
        t = now(); (c, E), = R[s].replay((h, r), C); fast = show(c, E); res["fast"].append(1000 * (now() - t)); res["same"] += slow == fast
        a, b = read_key(derived(base[s], C, seeded), (h, r), "trust"), R[s].replay((h, r), C, ("trust",))[0]; res["same_trust"] += show(*a) == show(*b)
    print("same text on", res["same"], "and under a trust ranking on", res["same_trust"], "of", len(keys), "keys", flush=True)
    assert res["same"] == res["same_trust"] == len(keys)
    everything = [e for s in scopes for e in base[s].edges.values()]; tails = sorted({e.tail for e in everything})
    for size in EDGES:
        for s in scopes:                                    # the partition, then other partitions, then copies with renamed entities
            rng = random.Random(f"scale-read-{size}-{s}"); own = [(k, w) for k, w in zip(keys, writes) if k[0] == s]; K = {(k[1], k[2]) for k, _ in own}; st = MemoryStore(s)
            mine = list(base[s].edges.values()); mine.sort(key=lambda e: key_of(e) not in K)
            pool = mine + [e for e in everything if e.scope != s]; copy = 0
            while len(st.edges) < size:
                for e in pool[:size - len(st.edges)]:
                    f = replace(e, edge_id=f"{e.edge_id}~{copy}", head=f"{e.head} c{copy}", tail=f"{e.tail} c{copy}") if copy else e; st.edges[f.edge_id] = f
                copy += 1
            t = now(); r = KeyReader(st, seeded); build = 1000 * (now() - t)
            for (_, h, rel, _), w in own:
                C = [edge_from_json(e) for e in w]; seen = {norm_entity(e.tail) for e in C}; pick = iter(rng.sample(tails, 200))
                while len(C) < max(CLAIMS):                 # more rivals with objects of the corpus, one per writer and week
                    x = next(pick)
                    if norm_entity(x) not in seen:
                        seen.add(norm_entity(x)); m = len(C); C.append(replace(C[1], edge_id=f"{C[1].edge_id}-{m}", tail=x, agent_id=f"writer {m}", t_valid=C[3].t_valid + 7 * 86400 * m, text=f"{C[1].head} {C[1].rel} {x}."))
                for n in CLAIMS:
                    some = C[:n]; T = []
                    for _ in range(3):
                        t = now(); r.replay((h, rel), some); T.append(1000 * (now() - t))
                    d = {e.edge_id: e for e in some}; r.text((h, rel), d); t = now(); r.text((h, rel), d); res["grid"].append([size, s, n, round(statistics.median(T), 4), round(1000 * (now() - t), 5), round(build, 1)])
        print(size, "edges done", flush=True)
    save("reads", res)


def pairs(rows, keys):
    """Share of pairs of replicas with the same value, mean over the keys. `rows` holds one list of values per replica."""
    n = len(rows); return sum(sum(c * (c - 1) for c in Counter(r[k] for r in rows).values()) for k in range(keys)) / (keys * n * (n - 1))


def backdated(W):
    """Does the trust ranking pick the true claim when a rival chooses an earlier event time? Marks are derived at read time."""
    from debategraph.config import TrustConfig
    from debategraph.experiment import seed_gate_threshold
    from debategraph.replication import edge_from_json
    from debategraph.scale import KeyReader
    from debategraph.store import MemoryStore, norm_entity
    from debategraph.trust import TrustGate
    scopes, keys, writes, removed = W; DAY = 86400; base = {s: MemoryStore.load(ROOT / f"data/stores/{s}.sqlite", s) for s in scopes}; seeded = TrustGate(TrustConfig()); seed_gate_threshold(seeded, base); won = defaultdict(int)
    for s, e in removed:
        base[s].edges.pop(e, None)
    R = {s: KeyReader(b, seeded) for s, b in base.items()}
    for (s, h, r, true), w in zip(keys, writes):
        C = [edge_from_json(e) for e in w]; T = next(e for e in C if norm_entity(e.tail) == norm_entity(true)); L = [e for e in C if e is not T]
        for name, D in (("three rivals, later", C), ("three rivals, earlier", [T] + [replace(e, t_valid=T.t_valid - 30 * DAY * (j + 1)) for j, e in enumerate(L)]),
                        ("one rival, later", [T, L[0]]), ("one rival, earlier", [T, replace(L[0], t_valid=T.t_valid - 30 * DAY)])):
            (c, _), = R[s].replay((h, r), D, ("trust",)); won[name] += bool(c) and norm_entity(c.ranked[0].tail) == norm_entity(true)
    return dict(won)


def evaluate():
    import numpy as np
    J = dict(replicas={}, load={}, reads={}); q = lambda x, p: float(np.percentile(x, p)); A = load("arrival")
    print("== A. replicas (means over three trials; 106 keys, 424 writes)")
    for n, kind in [(n, "one") for n in SIZES] + [(20, "three")]:
        T = [load(f"replicas_{n}_{kind}_{i}") for i in range(TRIALS)]; K = len(T[0]["keys"][0]); same = lambda t, f: sum(len({r[k][f] for r in t["keys"]}) == 1 for k in range(K))
        arr = [sum(len({r[k][0] for r in A[f"replicas_{n}_{kind}_{i}"]}) == 1 for k in range(K)) for i in range(TRIALS)]; split, missing = [], []
        for t in T:
            for c in t["cuts"]:                                # 0.1 s before each cut heals
                end = 1000 * (c["end"] - 0.1); key = {}; have = [{t["ids"][p] for p, x in r if x <= end} for r in t["arrived"]]
                for k, w in enumerate(WORK[2]):
                    ids = [frozenset(e["edge_id"] for e in w if e["edge_id"] in h) for h in have]
                    if any(ids):
                        key[k] = (len(set(ids)) > 1, np.mean([w[0]["edge_id"] not in x for x in ids]))
                split.append(np.mean([a for a, _ in key.values()])); missing.append(np.mean([b for _, b in key.values()]))
        lag = [v for t in T for v in t["lag"]]; ack = [v for t in T for v in t["ack"]]; ms = sum(s["sent"] for t in T for s in t["status"]) / sum(t["writes"] for t in T); by = sum(s["bytes"] for t in T for s in t["status"]) / sum(t["writes"] for t in T)
        J["replicas"][f"{n}|{kind}"] = d = dict(text=[same(t, 0) for t in T], trust=[same(t, 1) for t in T], arrival=arr, keys=K, ack=[q(ack, 50), q(ack, 99)], lag=[q(lag, 50), q(lag, 99), max(lag)], messages=ms, bytes=by, split=float(np.mean(split)), missing=float(np.mean(missing)),
                                                held=float(np.mean([sum(s["held"] for s in t["status"]) for t in T])), late=max(t["late"] for t in T),
                                                always=sum(len({r[k][0] for t in T for r in t["keys"]}) == 1 for k in range(K)), pairs=float(np.mean([pairs([[x[0] for x in r] for r in A[f"replicas_{n}_{kind}_{i}"]], K) for i in range(TRIALS)])))
        print(f"{n:2d} replicas, {kind:5s} cut(s): same text {d['text']}, the same in all trials {d['always']}; same winner by trust, derived {d['trust']}, on arrival {arr} ({100 * np.mean(arr) / K:.0f}%); ack {d['ack'][0]:.1f} ms (99% {d['ack'][1]:.1f}); on all replicas after {d['lag'][0]:.0f} ms (99% {d['lag'][1]:.0f}, max {d['lag'][2]:.0f});"
              f" {ms:.1f} messages and {by / 1000:.1f} kB per write; before healing {100 * d['split']:.0f}% of the keys differ, true claim missing {100 * d['missing']:.0f}%; client late by at most {d['late']} ms")
    T = [load(p.name[:-8]) for p in sorted(OUT.glob("replicas_*.json.gz"))]
    print("keys whose text is the same on every replica of every trial and size:", sum(len({r[k][0] for t in T for r in t["keys"]}) == 1 for k in range(106)), "replicas read:", sum(t["replicas"] for t in T)); J["everywhere"] = sum(len({r[k][0] for t in T for r in t["keys"]}) == 1 for k in range(106)); J["reads_total"] = sum(t["replicas"] for t in T) * 106
    print("== added after the runs: agreement of two replicas, and rivals that backdate their claims")
    print("same winner by trust on arrival, mean over all pairs of replicas:", ", ".join(f"{k.replace('|', ' replicas, ')} cut(s) {100 * v['pairs']:.0f}%" for k, v in J["replicas"].items()))
    P = {s: float(np.mean([pairs([[x["trust"]["returned"] for x in r] for r in json.loads(gzip.decompress((ROOT / f"results_replication/{s}_{i}.json.gz").read_bytes()))["replicas"]], 106) for i in range(5)])) for s in ("local", "wide", "partition")}
    J["pairs_first_test"] = P; print("the same in the first test (five replicas):", ", ".join(f"{k} {100 * v:.0f}%" for k, v in P.items()))
    J["backdated"] = backdated(WORK); print("trust derived at read time picks the true claim on (of 106 keys):", J["backdated"])
    print("== B. load (three trials of 10 s)")
    for n in SIZES:
        for rate in RATES:
            T = [load(f"load_{n}_{rate}_{i}") for i in range(TRIALS)]; lag = [v for t in T for v in t["lag"]]; ack = [v for t in T for v in t["ack"]]
            J["load"][f"{n}|{rate}"] = d = dict(ack=[q(ack, 50), q(ack, 99)], lag=[q(lag, 50), q(lag, 99)], late=max(t["late"] for t in T), writes=len(ack), messages=rate * (n - 1))
            print(f"{n:2d} replicas, {rate:3d} writes/s ({d['messages']:,} messages/s): ack {d['ack'][0]:.2f} ms (99% {d['ack'][1]:.1f}), on all replicas after {d['lag'][0]:.1f} ms (99% {d['lag'][1]:.1f}); client late by at most {d['late']} ms")
    r = load("reads"); m = lambda x: float(np.median(x)); J["reads"] = dict(same=r["same"], same_trust=r["same_trust"], slow=m(r["slow"]), fast=m(r["fast"]), grid={})
    print(f"== C. reads: same text as the first implementation on {r['same']} of {r['keys']} keys ({r['same_trust']} under a trust ranking); median {m(r['slow']):.1f} ms before, {m(r['fast']):.2f} ms now")
    for size in EDGES:
        for n in CLAIMS:
            v = [x for x in r["grid"] if x[0] == size and x[2] == n]; J["reads"]["grid"][f"{size}|{n}"] = d = [m([x[3] for x in v]), q([x[3] for x in v], 99), 1000 * m([x[4] for x in v])]
            print(f"{size:6,d} edges, {n:2d} claims: derive {d[0]:7.2f} ms (99% {d[1]:7.2f}), cached {d[2]:.1f} us")
        print(f"        building the graph and the indexes once: {m([x[5] for x in r['grid'] if x[0] == size]):.0f} ms")
    (Path(__file__).resolve().parent / "scale.json").write_text(json.dumps(J, indent=1), encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "arrival":
        arrival()
    else:
        import replicas
        WORK = replicas.workload(); {"replicas": part_a, "load": part_b, "reads": part_c}[sys.argv[2]](WORK) if len(sys.argv) > 2 else evaluate()
