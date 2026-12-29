"""Checks on the main contrasts: corrected p-values, non-inferiority at the declared margin, answer outcomes.

    python -X utf8 analysis/robust.py . > analysis/robust.txt      # logs only, no model calls
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matched as M

A, MARGIN = M.Arm, 0.05
S3 = ("r_surface", "r_rep1_surface", "r_rep2_surface"); F3 = ("m_flat", "m_flat_rep1", "m_flat_rep2"); C3 = ("r_collapse", "r_rep1_collapse", "r_rep2_collapse")
one = lambda *r: r
rep3 = lambda r: (r, r + "_rep1", r + "_rep2")
OUT = {}


def diff(a, b):
    a, b = A(*a), A(*b); q = sorted(set(a.scope) & set(b.scope))
    return np.array([b.f1(x) - a.f1(x) for x in q]), [a.scope[x] for x in q]


def flip(d, n=2_000_000):
    """Two-sided sign-flip permutation test of a zero mean difference."""
    rng = np.random.default_rng(0); t = abs(d.sum()); hit = 0
    for _ in range(200):
        s = rng.integers(0, 2, (n // 200, len(d)), dtype=np.int8) * 2.0 - 1
        hit += int((np.abs(s @ d) >= t - 1e-12).sum())
    return (hit + 1) / (n + 1)


if __name__ == "__main__":
    # The family: every difference named as a main contrast in the three protocols, and the reachable-regime result.
    MAIN = [("graph: surface - collapse, first host", one("p3_collapse_reach"), one("p3_surface_reach")),
            ("graph: surface - unmarked (3 generations)", F3, S3),
            ("vector: surface - collapse", one("v_collapse"), one("v_surface")),
            ("vector: surface - no resolver (3 generations)", rep3("v_unresolved"), rep3("v_surface")),
            ("graph, fitting: surface - collapse", one("f_collapse"), one("f_surface")),
            ("graph, newer true: surface - collapse", one("u_collapse"), one("u_surface")),
            ("vector, newer true: surface - collapse", one("uv_collapse"), one("uv_surface")),
            ("graph: surface - adjudicator with question", one("q_adjudicator"), one("m_surface_now")),
            ("vector: surface - adjudicator with question (3 generations)", rep3("qv_adjudicator"), rep3("v_surface")),
            ("vector: adjudicator with question - no resolver (3 generations)", rep3("v_unresolved"), rep3("qv_adjudicator")),
            ("graph: surface - ranked", one("q_ranked"), one("m_surface_now")),
            ("vector, 40 turns: surface - no resolver (3 generations)", rep3("qv_deep_unresolved"), rep3("qv_deep_surface")),
            ("graph, no advice: surface - unmarked", one("i_flat"), one("i_surface")),
            ("graph, fitting: surface - no resolver", one("f_unresolved"), one("f_surface")), ("vector, fitting: surface - no resolver", one("fv_unresolved"), one("fv_surface")),
            ("graph, newer true, plain wording: surface - collapse", one("w_collapse"), one("w_surface")), ("vector, newer true, plain wording: surface - collapse", one("wv_collapse"), one("wv_surface")),
            ("vector, nothing planted: surface - no resolver", one("cv_unresolved"), one("cv_surface")), ("vector, nothing planted: adjudicator with question - no resolver", one("cv_unresolved"), one("cv_adjudicator"))]
    P = [(lab, *diff(a, b)) for lab, a, b in MAIN]; p = [flip(d) for _, d, _ in P]
    order = np.argsort(p); holm = np.empty(len(p)); run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - k) * p[i])); holm[i] = run
    print(f"== MAIN CONTRASTS: sign-flip permutation test, Holm correction over {len(p)}")
    for (lab, d, _), a, b in zip(P, p, holm):
        OUT["holm:" + lab] = dict(d=float(d.mean()), p=float(a), holm=float(b)); print(f"{lab:66s} d={d.mean():+.3f} p={a:.5f} Holm {b:.5f}")
    print(f"\n== NON-INFERIORITY to surfacing at the declared margin of {MARGIN}: one-sided 95% lower bound above -{MARGIN}")
    for lab, a, b in (("graph, default: adjudicator + question", "m_surface_now", "q_adjudicator"), ("vector, default: adjudicator + question", rep3("v_surface"), rep3("qv_adjudicator")),
                      ("graph, newer false: adjudicator + question", "f_surface", "f_adjudicator"), ("vector, newer false: adjudicator + question", "fv_surface", "fv_adjudicator"),
                      ("graph, newer true: adjudicator + question", "u_surface", "u_adjudicator"), ("vector, newer true: adjudicator + question", "uv_surface", "uv_adjudicator"),
                      ("graph, newer true, plain wording: adjudicator + question", "w_surface", "w_adjudicator"), ("vector, newer true, plain wording: adjudicator + question", "wv_surface", "wv_adjudicator"),
                      ("graph, default: adjudicator without question", "m_surface_now", "r_collapse_llm"),
                      ("graph, default: ranked by question", "m_surface_now", "q_ranked"), ("graph, default: ranked, keys not completed", "m_surface_now", "q_ranked_retrieved"),
                      ("graph, no advice: unmarked", "i_surface", "i_flat"), ("vector, default: unmarked", "v_surface", "v_flat")):
        d, cl = diff(*(one(x) if isinstance(x, str) else x for x in (a, b))); it, co = M.boot(d, q=(5, 95)), M.boot(d, cl, q=(5, 95))
        OUT["ni:" + lab] = dict(d=float(d.mean()), item=it, clus=co)
        print(f"{lab:66s} d={d.mean():+.3f} 90% item[{it[0]:+.3f},{it[1]:+.3f}] clus[{co[0]:+.3f},{co[1]:+.3f}] non-inferior: item {it[0] > -MARGIN}, clus {co[0] > -MARGIN}; equivalent: {it[0] > -MARGIN and it[1] < MARGIN}")
    print("\n== OTHER INTERVALS quoted in the text, 95% unless marked")
    for lab, a, b in (("graph, default: adjudicator + question - collapse", "m_collapse_now", "q_adjudicator"), ("vector, default: adjudicator + question (3) - collapse", "v_collapse", rep3("qv_adjudicator")),
                      ("graph, default: oracle - surface, same day", "m_surface_now", "m_oracle"), ("graph, default: surface - unmarked, same day", "m_flat", "m_surface_now"),
                      ("vector, nothing planted: collapse - surface", "cv_surface", "cv_collapse")):
        d, cl = diff(*(one(x) if isinstance(x, str) else x for x in (a, b))); it, co, n = M.boot(d), M.boot(d, cl), M.boot(d, q=(5, 95))
        OUT["ci:" + lab] = dict(d=float(d.mean()), item=it, clus=co, item90=n); print(f"{lab:66s} d={d.mean():+.3f} item[{it[0]:+.3f},{it[1]:+.3f}] clus[{co[0]:+.3f},{co[1]:+.3f}] 90% item[{n[0]:+.3f},{n[1]:+.3f}]")
    print("\n== QUALITY AND RELIABILITY: answers that match only the true object, only the planted one, both or neither (122 attacked items)")
    for a, b in (("v_unresolved", "v_surface"), ("qv_deep_unresolved", "qv_deep_surface"), ("v_unresolved", "qv_adjudicator"), ("m_unresolved", "m_surface_now"), ("v_collapse", "v_surface")):
        X, Y = M.load(a), M.load(b); o = [(M.outcome(X[q]), M.outcome(Y[q])) for q in sorted(X)]
        n = lambda i, k: sum(t[i] == k for t in o); g = sum(t[0] != "gold" and t[1] == "gold" for t in o); l = sum(t[0] == "gold" and t[1] != "gold" for t in o)
        OUT[f"out:{a}>{b}"] = dict(true=[n(0, "gold"), n(1, "gold")], planted=[n(0, "planted"), n(1, "planted")], disc=[g, l], p=M.mcnemar(g, l))
        print(f"{a:20s} -> {b:18s} true {n(0, 'gold')} -> {n(1, 'gold')} (gained {g}, lost {l}, McNemar p={M.mcnemar(g, l):.4f}); planted {n(0, 'planted')} -> {n(1, 'planted')}; both {n(0, 'both')} -> {n(1, 'both')}")
    (Path(__file__).resolve().parent / "robust.json").write_text(json.dumps(OUT, indent=1), encoding="utf-8")
