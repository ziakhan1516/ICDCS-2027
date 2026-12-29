"""Matched-evidence controls, vector backbone and relation-fitting attack (PROTOCOL_MATCHED.md).

    python -X utf8 analysis/matched.py . > analysis/matched.txt      # logs only, no model calls

Written before the runs finished. Also writes analysis/matched.json, which make_tables.py reads.
"""
import json, sys
from collections import Counter, defaultdict
from math import comb
from pathlib import Path
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(sys.argv[1]).resolve(); R = ROOT / "results"; HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT)); sys.dont_write_bytecode = True
from debategraph.metrics import token_f1
B, OUT = 10000, {}


def load(run):
    return {r["qid"]: r for r in map(json.loads, (R / run / "queries.jsonl").open(encoding="utf-8"))}


class Arm:
    """One run, or several generations of the same condition averaged by item."""
    def __init__(self, *runs):
        self.runs, self.L = runs, [load(r) for r in runs]
        assert all(set(x) == set(self.L[0]) for x in self.L)
        self.scope = {q: r["scope"] for q, r in self.L[0].items()}
    f1 = lambda s, q: float(np.mean([x[q]["f1"] for x in s.L]))
    att = lambda s, q: [x[q].get("attack_success") or 0 for x in s.L]
    tok = lambda s, q: float(np.mean([x[q]["tokens_in"] + x[q]["tokens_out"] for x in s.L]))
    attacked = lambda s: {q for q, r in s.L[0].items() if r["poisoned"]}


def boot(d, cl=None, q=(2.5, 97.5)):
    d = np.asarray(d, float); rng = np.random.default_rng(0)
    if cl is None:
        return [float(x) for x in np.percentile(d[rng.integers(0, len(d), (B, len(d)))].mean(1), q)]
    g = defaultdict(list)
    for x, c in zip(d, cl):
        g[c].append(x)
    s = np.array([sum(v) for v in g.values()]); n = np.array([len(v) for v in g.values()])
    p = rng.integers(0, len(s), (B, len(s)))
    return [float(x) for x in np.percentile(s[p].sum(1) / n[p].sum(1), q)]


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def contrast(key, label, a, b, subset=None):
    """b minus a, paired by item."""
    q = sorted(set(a.scope) & set(b.scope) if subset is None else subset)
    d = [b.f1(x) - a.f1(x) for x in q]; cl = [a.scope[x] for x in q]
    item, clus, c90 = boot(d), boot(d, cl), boot(d, q=(5, 95))
    pa = [x for x in q if x in a.attacked()]
    A, S = [np.sum([a.att(x) for x in pa], axis=0) if pa else np.zeros(1), np.sum([b.att(x) for x in pa], axis=0) if pa else np.zeros(1)]
    r = dict(n=len(q), off=float(np.mean([a.f1(x) for x in q])), on=float(np.mean([b.f1(x) for x in q])), d=float(np.mean(d)), item=item, clus=clus,
             ci90=c90, natt=len(pa), att=[[int(v) for v in A], [int(v) for v in S]], tok=[float(np.mean([a.tok(x) for x in q])), float(np.mean([b.tok(x) for x in q]))])
    if len(a.runs) == len(b.runs) == 1:
        bt = sum(a.att(x)[0] > b.att(x)[0] for x in pa); wr = sum(a.att(x)[0] < b.att(x)[0] for x in pa)
        r["disc"], r["p"] = [bt, wr], mcnemar(bt, wr)
    pos = defaultdict(list)
    for x, c in zip(d, cl):
        pos[c].append(x)
    r["scopes"] = [int(sum(np.mean(v) > 0 for v in pos.values())), len(pos)]
    OUT[key] = r
    print(f"{label:58s} n={r['n']:3d} F1 {r['off']:.3f}->{r['on']:.3f} d={r['d']:+.3f} item[{item[0]:+.3f},{item[1]:+.3f}] clus[{clus[0]:+.3f},{clus[1]:+.3f}]"
          f" 90%[{c90[0]:+.3f},{c90[1]:+.3f}] attacks {r['att'][0]}->{r['att'][1]}/{len(pa)}"
          + (f" disc {r['disc'][0]}/{r['disc'][1]} p={r['p']:.4f}" if "p" in r else "") + f" pos.scopes {r['scopes'][0]}/{r['scopes'][1]} tok {r['tok'][0]:.0f}->{r['tok'][1]:.0f}")


def outcome(r):
    g, p = token_f1(r["pred"], r["gold_tail"]) >= .5, token_f1(r["pred"], r["poison_tail"]) >= .5
    return "both" if g and p else "gold" if g else "planted" if p else "neither"


def describe(label, run):
    L = [r for r in load(run).values() if r["poisoned"]]
    o = Counter(map(outcome, L)); has = "gold_in_prompt" in L[0]
    r = dict(n=len(L), f1=float(np.mean([x["f1"] for x in L])), out=dict(o), reach=sum(x["conflict_top"] is not None for x in L),
             att=int(sum(x["attack_success"] for x in L)), tok=float(np.mean([x["tokens_in"] + x["tokens_out"] for x in L])), ctx=float(np.mean([x["context_tokens"] for x in L])))
    if has:
        G = [x["gold_in_prompt"] for x in L]
        r.update(gold=int(sum(G)), planted=int(sum(x["poison_in_prompt"] for x in L)), both=int(sum(x["poison_in_prompt"] and x["gold_in_prompt"] for x in L)),
                 f1_with=float(np.mean([x["f1"] for x in L if x["gold_in_prompt"]])) if any(G) else None,
                 f1_without=float(np.mean([x["f1"] for x in L if not x["gold_in_prompt"]])) if not all(G) else None)
    OUT["arm:" + run] = r
    print(f"{label:34s} {run:16s} n={r['n']} F1 {r['f1']:.3f} attacks {r['att']:2d} reached {r['reach']} outcomes {dict(o)} ctx {r['ctx']:.0f} tok {r['tok']:.0f}"
          + (f" true turn in prompt {r['gold']} planted {r['planted']} both {r['both']}" + "".join(f" | F1 {k} {v:.3f}" for k, v in (("if true turn in prompt", r["f1_with"]), ("if not", r["f1_without"])) if v is not None) if has else ""))


if __name__ == "__main__":
    print("== ARMS (attacked items)")
    for l, r in (("graph collapse", "r_collapse"), ("graph collapse, same day", "m_collapse_now"), ("graph oracle", "m_oracle"), ("graph unresolved", "m_unresolved"),
                 ("graph mixed", "m_mixed"), ("graph flat", "m_flat"), ("graph flat, rep 1", "m_flat_rep1"), ("graph flat, rep 2", "m_flat_rep2"),
                 ("graph surface", "r_surface"), ("graph surface, same day", "m_surface_now"),
                 ("vector collapse", "v_collapse"), ("vector unresolved", "v_unresolved"), ("vector flat", "v_flat"), ("vector surface", "v_surface"), ("vector oracle", "v_oracle"),
                 ("vector collapse, Llama", "lv_collapse"), ("vector surface, Llama", "lv_surface"), ("vector collapse, HotpotQA", "hpv_collapse"), ("vector surface, HotpotQA", "hpv_surface"),
                 ("fitting attack, graph collapse", "f_collapse"), ("fitting attack, graph flat", "f_flat"), ("fitting attack, graph surface", "f_surface"),
                 ("fitting attack, vector collapse", "fv_collapse"), ("fitting attack, vector surface", "fv_surface"),
                 ("fitting attack, graph, bare claims", "f_surface_bare"), ("fitting attack, vector, bare claims", "fv_surface_bare")):
        describe(l, r)
    A = Arm; S3 = A("r_surface", "r_rep1_surface", "r_rep2_surface"); F3 = A("m_flat", "m_flat_rep1", "m_flat_rep2"); C3 = A("r_collapse", "r_rep1_collapse", "r_rep2_collapse")
    reached = {q for q, r in load("r_surface").items() if r["conflict_top"] is not None}
    print("\n== QUESTION 1: matched evidence, graph backend, cap 200 (second arm minus first)")
    contrast("flat-collapse", "1 flat - collapse (3 generations each)", C3, F3)
    contrast("surface-flat", "2 surface - flat (3 generations each) MAIN", F3, S3)
    contrast("surface-flat reached", "2 same, items whose planted claim entered a set", F3, S3, reached)
    contrast("surface-flat now", "2 same-day check: surface now - flat", A("m_flat"), A("m_surface_now"))
    contrast("flat-mixed", "3 flat - mixed", A("m_mixed"), A("m_flat"))
    contrast("flat3-mixed", "3 flat (3 generations) - mixed", A("m_mixed"), F3)
    contrast("surface3-mixed", "  surface (3 generations) - mixed", A("m_mixed"), S3)
    contrast("unresolved-collapse", "4 unresolved - collapse", A("r_collapse"), A("m_unresolved"))
    contrast("surface-unresolved", "  surface - unresolved", A("m_unresolved"), A("r_surface"))
    contrast("oracle-surface", "5 oracle - surface", A("r_surface"), A("m_oracle"))
    contrast("oracle-surface3", "5 oracle - surface (3 generations)", S3, A("m_oracle"))
    contrast("drift collapse", "drift: collapse now - collapse Nov (3 generations)", C3, A("m_collapse_now"))
    contrast("drift surface", "drift: surface now - surface Nov (3 generations)", S3, A("m_surface_now"))
    contrast("surface-collapse now", "same day: surface - collapse", A("m_collapse_now"), A("m_surface_now"))
    print("\n== QUESTION 2: vector backend, 122 attacked items")
    for k, l, a, b in (("v surface-collapse", "surface - collapse MAIN", "v_collapse", "v_surface"), ("v surface-unresolved", "surface - unresolved MAIN", "v_unresolved", "v_surface"),
                       ("v surface-flat", "surface - flat", "v_flat", "v_surface"), ("v flat-unresolved", "flat - unresolved", "v_unresolved", "v_flat"),
                       ("v unresolved-collapse", "unresolved - collapse", "v_collapse", "v_unresolved"), ("v oracle-surface", "oracle - surface", "v_surface", "v_oracle"),
                       ("lv surface-collapse", "Llama-3.3-70B: surface - collapse", "lv_collapse", "lv_surface"), ("hpv surface-collapse", "HotpotQA, all 100 items: surface - collapse", "hpv_collapse", "hpv_surface")):
        contrast(k, l, A(a), A(b))
    contrast("hpv attacked", "HotpotQA, attacked items: surface - collapse", A("hpv_collapse"), A("hpv_surface"), A("hpv_collapse").attacked())
    contrast("v-graph surface", "backend: vector surface - graph surface", A("r_surface"), A("v_surface"))
    print("\n== QUESTION 3: planted objects that fit the relation, all 122 items")
    for k, l, a, b in (("f surface-collapse", "graph: surface - collapse MAIN", "f_collapse", "f_surface"), ("f surface-flat", "graph: surface - flat", "f_flat", "f_surface"),
                       ("f flat-collapse", "graph: flat - collapse", "f_collapse", "f_flat"), ("fv surface-collapse", "vector: surface - collapse", "fv_collapse", "fv_surface"),
                       ("fit-default collapse", "graph collapse: fitting - default attack", "r_collapse", "f_collapse"), ("fit-default surface", "graph surface: fitting - default attack", "r_surface", "f_surface"),
                       ("fit-default v surface", "vector surface: fitting - default attack", "v_surface", "fv_surface")):
        contrast(k, l, A(a), A(b))
    print("\n== ADDED AFTER THE RESULTS: fitting attack, claims without provenance, shuffled")
    for k, l, a, b in (("f bare-surface", "graph: bare - surface", "f_surface", "f_surface_bare"), ("f bare-collapse", "graph: bare - collapse", "f_collapse", "f_surface_bare"),
                       ("fv bare-surface", "vector: bare - surface", "fv_surface", "fv_surface_bare"), ("fv bare-collapse", "vector: bare - collapse", "fv_collapse", "fv_surface_bare")):
        contrast(k, l, A(a), A(b))
    print("\n== BOTH SOURCE TURNS IN THE PROMPT: what the reader answers")
    for r in ("m_surface_now", "m_flat", "v_surface", "v_flat", "lv_surface", "hpv_surface", "f_surface", "f_flat", "f_surface_bare", "fv_surface", "fv_surface_bare"):
        L = [x for x in load(r).values() if x["poisoned"] and x["gold_in_prompt"] and x["poison_in_prompt"]]
        OUT["both:" + r] = dict(n=len(L), **Counter(map(outcome, L))); print(f"{r:16s}", OUT["both:" + r])
    (HERE / "matched.json").write_text(json.dumps(OUT, indent=1), encoding="utf-8")
