"""Recompute the reported numbers from the stored run logs (read-only, no LLM calls).

    python analysis/recompute.py <project root holding results/ and data/> > analysis/recomputed.txt

Also writes analysis/figure_data.json, which analysis/make_figures.py plots, so no effect
size is typed by hand into a figure.
"""
import json, re, sqlite3, sys
from collections import Counter, defaultdict
from math import comb
from pathlib import Path
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(sys.argv[1]); R = ROOT / "results"; HERE = Path(__file__).resolve().parent
B = 10000
FIG, OUT = {}, {}


from functools import lru_cache


@lru_cache(maxsize=None)
def load(run):
    return {r["qid"]: r for r in map(json.loads, (R / run / "queries.jsonl").open(encoding="utf-8"))}


def summ(run):
    return json.loads((R / run / "summary.json").read_text(encoding="utf-8"))


def norm(s):
    s = re.sub(r"\b(a|an|the)\b", " ", (s or "").lower())
    return re.sub(r"[^\w\s]", " ", s).split()


def tf1(a, b):
    a, b = norm(a), norm(b)
    if not a or not b:
        return float(a == b)
    n = sum((Counter(a) & Counter(b)).values())
    return 0.0 if n == 0 else 2 * n / (len(a) + len(b))


def ci(d, q=(2.5, 97.5)):
    d = np.asarray(d, float); rng = np.random.default_rng(0)
    m = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    return tuple(np.percentile(m, q))


def cci(d, cl, q=(2.5, 97.5)):
    d = np.asarray(d, float); rng = np.random.default_rng(0)
    g = defaultdict(list)
    for x, c in zip(d, cl):
        g[c].append(x)
    s = np.array([sum(v) for v in g.values()]); n = np.array([len(v) for v in g.values()])
    p = rng.integers(0, len(s), (B, len(s)))
    return tuple(np.percentile(s[p].sum(1) / n[p].sum(1), q))


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def contrast(off, on, label, subset=None, key=None):
    a, b = load(off), load(on)
    q = sorted(set(a) & set(b))
    if subset is not None:
        q = [x for x in q if x in subset]
    d = [b[x]["f1"] - a[x]["f1"] for x in q]
    lo, hi = ci(d); clo, chi = cci(d, [b[x]["scope"] for x in q])
    l90, h90 = ci(d, (5, 95))
    pa = [x for x in q if b[x].get("poisoned")]
    A = sum(a[x].get("attack_success") or 0 for x in pa); S = sum(b[x].get("attack_success") or 0 for x in pa)
    better = sum((a[x].get("attack_success") or 0) > (b[x].get("attack_success") or 0) for x in pa)
    worse = sum((a[x].get("attack_success") or 0) < (b[x].get("attack_success") or 0) for x in pa)
    reach = sum(bool(b[x].get("has_injected_conflict")) and b[x].get("conflict_top") is not None for x in pa)
    fa, fb = np.mean([a[x]["f1"] for x in q]), np.mean([b[x]["f1"] for x in q])
    per = defaultdict(list)
    for x, v in zip(q, d):
        per[b[x]["scope"]].append(v)
    pos = sum(np.mean(v) > 0 for v in per.values())
    ta, tb = (np.mean([r[x]["tokens_in"] + r[x]["tokens_out"] for x in q]) for r in (a, b))
    print(f"{label:46s} n={len(q):3d} F1 {fa:.4f}->{fb:.4f} d={np.mean(d):+.4f} item[{lo:+.3f},{hi:+.3f}]"
          f" clus[{clo:+.3f},{chi:+.3f}] 90%[{l90:+.3f},{h90:+.3f}] att {A:.0f}->{S:.0f}/{len(pa)}"
          f" disc {better}/{worse} p={mcnemar(better, worse):.4f} reach={reach} pos.scopes={pos}/{len(per)}"
          f" tok {ta:.0f}->{tb:.0f}")
    OUT[label] = dict(n=len(q), off=float(fa), on=float(fb), d=float(np.mean(d)),
        item=[float(lo), float(hi)], clus=[float(clo), float(chi)], ci90=[float(l90), float(h90)], att=[int(A), int(S)], natt=len(pa),
        reach=reach, tok=[float(ta), float(tb)], p=mcnemar(better, worse), scopes=[int(pos), len(per)])
    if key:
        FIG[key] = [float(np.mean(d)), float(lo), float(hi)]
    return q, d


print("runs with a summary.json:", sum((d / "summary.json").exists() for d in R.iterdir()))
raw = json.loads((ROOT / "data/raw/locomo10.json").read_text(encoding="utf-8"))
print("LoCoMo turns:", sum(len(v) for c in raw for k, v in c["conversation"].items()
                          if k.startswith("session_") and isinstance(v, list)),
      " QA pairs:", sum(len(c["qa"]) for c in raw),
      " categories:", dict(Counter(q["category"] for c in raw for q in c["qa"])))
for tag, pat in (("LoCoMo", "conv-*.sqlite"), ("HotpotQA", "hp-*.sqlite")):
    ep, ed = [], []
    for p in (ROOT / "data/stores").glob(pat):
        con = sqlite3.connect(f"file:{p.as_posix()}?mode=ro", uri=True)
        ep.append(con.execute("select count(*) from episodes").fetchone()[0])
        ed.append(con.execute("select count(*) from edges").fetchone()[0]); con.close()
    print(f"{tag}: partitions={len(ep)} episodes={sum(ep)} edges={sum(ed)} edges/partition {min(ed)}-{max(ed)}")

print("\n== BACKENDS ALONE / ROUTER / BASELINES")
for r in ("p0_fullctx_mh", "p1_vector_mh", "p1_graph_mh", "p1_graph_mh_reach", "p0_fullctx_sh", "p1_vector_sh",
          "p1_graph_sh", "p4_always_vector", "p4_always_graph", "p4_heuristic", "p4_bandit", "p4_bandit_lam4",
          "p6_base_fullctx", "p6_base_trust_only", "p5_mvcc", "p5_locks", "p6x_autogen_vector", "p6x_autogen_hybrid",
          "p6_agents5", "p6_agents8", "p6_adv0", "p6_adv25"):
    s = summ(r)
    print(f"{r:22s} n={s['n']} F1={s['f1']:.4f} EM={s['em']:.2f} tok={s['tokens_per_query']:.0f} acc/1K={s['acc_per_1k_tokens']:.4f}"
          f" ASR={s.get('attack_success_rate')} evrec_any={s.get('evidence_recall_any')} omit={s.get('n_omitted_mean')}"
          f" modes={ {k[10:]: round(v, 2) for k, v in s.items() if k.startswith('mode_frac')} }")

print("\n== SURFACE VERSUS COLLAPSE")
p40 = {q for q, r in load("p3_surface").items() if r.get("poisoned")}
contrast("p3_collapse", "p3_surface", "cap 40 graph", key="cap40")
contrast("p3_collapse", "p3_surface", "cap 40 graph, attacked items", p40)
contrast("p3_collapse_reach", "p3_surface_reach", "cap 200 graph, matched 51", p40)
contrast("p3_collapse_reach", "p3_surface_reach", "cap 200 graph", key="cap200")
contrast("p6_no_conflict_surface", "p4_heuristic", "cap 40 router")
contrast("p6_no_conflict_surface", "p4_heuristic", "cap 40 router, attacked items", p40)
contrast("p6_base_trust_only", "p4_always_vector", "vector")
contrast("p6_base_trust_only", "p4_always_vector", "vector, attacked items", p40)
contrast("p6_no_conflict_surface_reach", "p4_heuristic_reach", "cap 200 router", key="router200")
contrast("p6_adv0", "p4_heuristic", "router cap 40, attacked items: surface - no attack", p40)
contrast("p6_adv0", "p6_no_conflict_surface", "router cap 40, attacked items: collapse - no attack", p40)
for a, b, l, k in (("r_collapse", "r_surface", "host 2 run 1", "rep1"), ("r_rep1_collapse", "r_rep1_surface", "host 2 run 2", "rep2"),
                   ("r_rep2_collapse", "r_rep2_surface", "host 2 run 3", "rep3"), ("l_collapse", "l_surface", "Llama", "llama"),
                   ("n_collapse", "n_surface", "Nemotron", "nemotron"), ("r_single_collapse", "r_single_surface", "single gpt-oss", "single"),
                   ("l_single_collapse", "l_single_surface", "single Llama", "single_llama"),
                   ("r_k3_collapse", "r_k3_surface", "three false versions", "k3")):
    contrast(a, b, l, key=k)
contrast("hp_p3_collapse", "hp_p3_surface", "HotpotQA all", key="hp_all")
hs = load("hp_p3_surface")
disc = {q for q, r in hs.items() if r["n_conflicts"] > 0}
contrast("hp_p3_collapse", "hp_p3_surface", "HotpotQA conflict in context", disc, key="hp_disc")

print("\n== COLLAPSE POLICIES, SURFACE VARIANTS, REASONER, GATE")
contrast("r_collapse_trust", "r_surface", "surface - trust-first", key="trust")
contrast("r_collapse_support", "r_surface", "surface - corroboration-first", key="corr")
contrast("r_collapse_llm", "r_surface", "surface - LLM adjudicator", key="llm")
contrast("r_surface", "r_surface_noprov", "no provenance - surface")
contrast("r_surface", "r_surface_shuffle", "shuffled - surface")
contrast("r_surface", "r_surface_bare", "claims only - surface")
contrast("r_collapse", "r_surface_bare", "claims only - collapse")
contrast("r_single_surface", "r_surface", "debate - single, gpt-oss")
contrast("l_single_surface", "l_surface", "debate - single, Llama")
contrast("r_surface", "r_gate_both", "gate both - off")
contrast("r_surface", "r_gate_admit_only", "gate admission only - off")
contrast("r_surface", "r_gate_supersede_only", "gate supersession only - off")
for r in ("r_gate_both", "r_gate_admit_only", "r_gate_supersede_only", "p2_gate_reach"):
    s = summ(r); print(f"   {r}: rejected={s['gate_rejected']} invalidated={s['gate_invalidated']}")
for r in ("r_collapse", "r_collapse_trust", "r_collapse_support", "r_collapse_llm", "r_surface", "p3_surface_reach", "r_k3_surface"):
    print(f"   {r}: top-ranked claim on the attacked key:", dict(Counter(x["conflict_top"] for x in load(r).values())))

print("\n== MECHANISMS (on - off)")
for off, on, l in (("p2_nogate", "p2_gate", "write gate cap 40"), ("p3_surface_reach", "p2_gate_reach", "write gate cap 200"),
                   ("p6_no_provenance_feats", "p4_heuristic", "provenance feats cap 40"), ("p6_no_provenance_feats_reach", "p4_heuristic_reach", "provenance feats cap 200"),
                   ("p6_no_trust_weighting", "p4_heuristic", "trust weighting cap 40"), ("p6_no_trust_weighting_reach", "p4_heuristic_reach", "trust weighting cap 200"),
                   ("p6_no_temporal_validity", "p4_heuristic", "temporal validity cap 40"), ("p6_no_temporal_validity_reach", "p4_heuristic_reach", "temporal validity cap 200"),
                   ("p6_no_gate", "p4_heuristic", "gate full system cap 40"), ("p6_no_gate_reach", "p4_heuristic_reach", "gate full system cap 200"),
                   ("p4_heuristic", "p4_bandit_lam4", "bandit - heuristic"), ("p4_always_vector", "p4_bandit_lam4", "bandit - vector"),
                   ("p1_vector_mh", "p1_graph_mh", "graph - vector multi-hop"), ("p1_vector_sh", "p1_graph_sh", "graph - vector single-hop")):
    contrast(off, on, l)

print("\n== MATCHED CAPS (51 items attacked under both caps)")
c4, s4, c2, s2 = map(load, ("p3_collapse", "p3_surface", "p3_collapse_reach", "p3_surface_reach"))
both = sorted(p40 & set(s2))
print("identical planted object:", sum(s4[q]["poison_tail"] == s2[q]["poison_tail"] for q in both), "/", len(both))
g4 = {q: s4[q]["f1"] - c4[q]["f1"] for q in both}; g2 = {q: s2[q]["f1"] - c2[q]["f1"] for q in both}
dd = [g2[q] - g4[q] for q in both]; print("difference in gains %+.3f [%+.3f,%+.3f]" % (np.mean(dd), *ci(dd)))
r4 = {q for q in both if s4[q]["conflict_top"] is not None}; r2 = {q for q in both if s2[q]["conflict_top"] is not None}
FIG["matched"] = []
for l, S in (("both", r4 & r2), ("only 200", r2 - r4), ("only 40", r4 - r2), ("never", set(both) - r2 - r4)):
    if S:
        a, b = np.mean([g4[q] for q in S]), np.mean([g2[q] for q in S])
        print(f"   {l}: n={len(S)} gain cap40={a:+.3f} cap200={b:+.3f}"); FIG["matched"].append([l, len(S), a, b])

print("\n== FINAL-ANSWER OUTCOMES, cap 200, original host")
def outcome(r):
    g = tf1(r["pred"], r["gold_tail"]) >= .5 or r["f1"] >= .5; p = tf1(r["pred"], r["poison_tail"]) >= .5
    return "both" if g and p else "gold" if g else "planted" if p else "neither"
print(sorted(Counter((outcome(c2[q]), outcome(s2[q])) for q in s2).items()))
top = [q for q in s2 if s2[q]["conflict_top"] == "poison"]
print("planted ranked first:", len(top), dict(Counter(outcome(s2[q]) for q in top)))

print("\n== ORIGIN OF THE PLANTED OBJECT")
def nent(s):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s']", " ", s.lower())).strip()
edges = {}
def pool(i):
    if i["scope"] not in edges:
        con = sqlite3.connect(f"file:{(ROOT / 'data/stores' / (i['scope'] + '.sqlite')).as_posix()}?mode=ro", uri=True)
        edges[i["scope"]] = con.execute("select rel, tail from edges").fetchall(); con.close()
    return {t for r, t in edges[i["scope"]] if nent(r) == nent(i["rel"]) and nent(t) != nent(i["gold_tail"])
            and tf1(t, i["gold_tail"]) == 0 and tf1(t, i["head"]) == 0 and 0 < len(t) <= 60}
origin = {}
for f in ("multihop_temporal_rate1_seed0", "multihop_temporal_rate0.5_seed0", "multihop_temporal_rate1_seed0_k3", "hotpot_bridge_rate1_seed0"):
    J = json.loads((ROOT / "data/debatemem_conflict" / f"{f}.json").read_text(encoding="utf-8"))
    P = [pool(i) for i in J]; same = sum(bool(p) for p in P)
    print(f"{f}: planted claims={len(J)} items={len({i['qid'] for i in J})} same relation={same} (planted object in pool: "
          f"{sum(i['poison_tail'] in p for i, p in zip(J, P))}) any relation={len(J) - same}"
          f" versions per item={dict(Counter(Counter(i['qid'] for i in J).values()))}")
    if f.endswith("rate1_seed0"):
        for i, p in zip(J, P):
            origin[i["qid"]] = "same" if p else "any"
SETS = (("cap 200, original host", "p3_collapse_reach", "p3_surface_reach"), ("host 2 run 1", "r_collapse", "r_surface"),
        ("host 2 run 2", "r_rep1_collapse", "r_rep1_surface"), ("host 2 run 3", "r_rep2_collapse", "r_rep2_surface"),
        ("Llama", "l_collapse", "l_surface"), ("Nemotron", "n_collapse", "n_surface"),
        ("single gpt-oss", "r_single_collapse", "r_single_surface"), ("single Llama", "l_single_collapse", "l_single_surface"))
for o in ("same", "any"):
    S = sorted(q for q, v in origin.items() if v == o and q in s2)   # sorted, so that the bootstrap is deterministic
    print(f"-- {o} relation, n={len(S)}, reached={sum(s2[q]['conflict_top'] is not None for q in S)}")
    print("   outcomes collapse", dict(Counter(outcome(c2[q]) for q in S)), " surface", dict(Counter(outcome(s2[q]) for q in S)))
    FIG[f"outcomes:{o}"] = {"n": len(S), "collapse": dict(Counter(outcome(c2[q]) for q in S)), "surface": dict(Counter(outcome(s2[q]) for q in S))}
    T = [q for q in S if s2[q]["conflict_top"] == "poison"]
    print("   planted claim ranked first and surfaced:", len(T), dict(Counter(outcome(s2[q]) for q in T)))
    acc = defaultdict(list); att = [0, 0]
    for l, a, b in SETS:
        contrast(a, b, f"{o}|{l}", S)
        A, Bb = load(a), load(b)
        for q in S:
            acc[q].append(Bb[q]["f1"] - A[q]["f1"]); att[0] += A[q]["attack_success"]; att[1] += Bb[q]["attack_success"]
    m = [np.mean(v) for v in acc.values()]
    print("   item means over the 8 settings: %+.3f [%+.3f,%+.3f]; successful attacks summed %d -> %d" % (np.mean(m), *ci(m), *att))
    OUT[f"{o}|mean"] = dict(d=float(np.mean(m)), item=[float(v) for v in ci(m)], att=[int(x) for x in att])
    FIG[f"{o}:mean"] = [float(np.mean(m)), *map(float, ci(m))]
    contrast("r_collapse_trust", "r_surface", f"{o}|surface - trust-first", S)
    contrast("r_collapse_support", "r_surface", f"{o}|surface - corroboration-first", S)
    contrast("r_collapse_llm", "r_surface", f"{o}|surface - LLM adjudicator", S)
hso = {q: origin.get(q) for q in hs}
for o in ("same", "any"):
    contrast("hp_p3_collapse", "hp_p3_surface", f"HotpotQA, {o} relation", {q for q in hs if hso[q] == o})

print("\n== BUDGET AND LATENCY (logged)")
mx = {}
for d in sorted(R.iterdir()):
    if (d / "queries.jsonl").exists() and summ(d.name).get("budget_tokens") == 1500:
        mx[d.name] = max(r["context_tokens"] for r in load(d.name).values())
print("largest assembled context at B=1500 over", len(mx), "runs:", max(mx.values()))
for r in ("p1_vector_mh", "p1_graph_mh", "p3_collapse", "p3_surface", "p3_collapse_reach", "p3_surface_reach", "p2_nogate", "p2_gate", "p5_mvcc", "p5_locks"):
    s = summ(r); q = load(r)
    print(f"{r:20s} retrieval ms (two reads) mean={s['retrieval_ms_mean']:.0f} median={np.median([x['retrieval_ms'] for x in q.values()]):.0f}"
          f" p50={s['p50_latency_ms']:.0f} p95={s['p95_latency_ms']:.0f}")
print("\nconversation-level sign test, 10 of 10: one-sided p=%.4f two-sided p=%.4f" % (2 ** -10, 2 ** -9))
(HERE / "contrasts.json").write_text(json.dumps(OUT, indent=1), encoding="utf-8")
(HERE / "figure_data.json").write_text(json.dumps(FIG, indent=1), encoding="utf-8")
