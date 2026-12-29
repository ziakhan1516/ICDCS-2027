"""Where keeping every claim stops paying (PROTOCOL_BOUNDARY.md).

    python -X utf8 analysis/boundary.py . > analysis/boundary.txt      # logs only, no model calls

Written before the runs finished. Also writes analysis/boundary.json, which make_tables.py and
make_figures.py read.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matched as M                      # same loading, pairing and statistics

A, OUT = M.Arm, M.OUT


def break_even(key, label, false_collapse, false_keep, true_collapse, true_keep):
    """Share of conflicts whose newer claim must be false for `keep` to have the higher expected F1."""
    a, b, c, d = (A(r) for r in (false_collapse, false_keep, true_collapse, true_keep))
    q = sorted(a.scope); assert set(q) == set(d.scope)
    gain = np.array([b.f1(x) - a.f1(x) for x in q]); loss = np.array([c.f1(x) - d.f1(x) for x in q])
    share = lambda G, L: np.where(L <= 0, 0.0, np.where(G <= 0, 1.0, L / np.maximum(L + G, 1e-12)))
    rng = np.random.default_rng(0); i = rng.integers(0, len(q), (M.B, len(q)))
    item = np.percentile(share(gain[i].mean(1), loss[i].mean(1)), (2.5, 97.5))
    g = defaultdict(list)
    for k, x in enumerate(q):
        g[a.scope[x]].append(k)
    s = np.array([[gain[v].sum(), loss[v].sum()] for v in g.values()]); p = rng.integers(0, len(s), (M.B, len(s)))
    clus = np.percentile(share(s[p, 0].sum(1), s[p, 1].sum(1)), (2.5, 97.5))
    r = dict(gain=float(gain.mean()), loss=float(loss.mean()), share=float(share(gain.mean(), loss.mean())), item=item.tolist(), clus=clus.tolist())
    OUT["even:" + key] = r
    print(f"{label:34s} gain {r['gain']:+.3f} loss {r['loss']:+.3f} break-even share of false newer claims {r['share']:.3f} item[{item[0]:.3f},{item[1]:.3f}] clus[{clus[0]:.3f},{clus[1]:.3f}]")


if __name__ == "__main__":
    OUT.clear()
    print("== ARMS (122 items; 'attacks' counts answers that match the planted claim, 'reached' items whose key entered a set)")
    for l, r in (("newer true, graph collapse", "u_collapse"), ("newer true, graph surface", "u_surface"), ("newer true, graph unmarked", "u_flat"),
                 ("newer true, vector collapse", "uv_collapse"), ("newer true, vector surface", "uv_surface"),
                 ("graph, adjudicator", "r_collapse_llm"), ("graph, adjudicator + question", "q_adjudicator"), ("vector, adjudicator + question", "qv_adjudicator"),
                 ("graph, ranked by question", "q_ranked"), ("same, keys not completed", "q_ranked_retrieved"), ("vector 40, no resolver", "qv_deep_unresolved"), ("vector 40, surface", "qv_deep_surface"),
                 ("no advice, collapse", "i_collapse"), ("no advice, unmarked", "i_flat"), ("no advice, surface", "i_surface"),
                 ("newer false, graph adj + question", "f_adjudicator"), ("newer true, graph adj + question", "u_adjudicator"),
                 ("newer false, vector adj + question", "fv_adjudicator"), ("newer true, vector adj + question", "uv_adjudicator")):
        M.describe(l, r)
    C = lambda k, l, a, b: M.contrast(k, l, A(a), A(b))
    print("\n== QUESTION 4: the newer claim is true (second arm minus first)")
    C("u surface-collapse", "graph: surface - collapse MAIN", "u_collapse", "u_surface")
    C("uv surface-collapse", "vector: surface - collapse MAIN", "uv_collapse", "uv_surface")
    C("u flat-collapse", "graph: unmarked - collapse", "u_collapse", "u_flat")
    C("u surface-flat", "graph: surface - unmarked", "u_flat", "u_surface")
    break_even("graph surface", "graph, surface", "f_collapse", "f_surface", "u_collapse", "u_surface")
    break_even("graph flat", "graph, unmarked", "f_collapse", "f_flat", "u_collapse", "u_flat")
    break_even("vector surface", "vector, surface", "fv_collapse", "fv_surface", "uv_collapse", "uv_surface")
    print("\n== QUESTION 5: selection that knows the question")
    C("surface-qadj", "graph: surface - adjudicator with question MAIN", "q_adjudicator", "m_surface_now")
    C("v surface-qadj", "vector: surface - adjudicator with question MAIN", "qv_adjudicator", "v_surface")
    C("qadj-adj", "graph: adjudicator with - without question", "r_collapse_llm", "q_adjudicator")
    C("surface-ranked", "graph: surface - ranked by question MAIN", "q_ranked", "m_surface_now")
    C("ranked-unresolved", "graph: ranked by question - no resolver", "m_unresolved", "q_ranked")
    C("oracle-qadj", "graph: oracle - adjudicator with question", "q_adjudicator", "m_oracle")
    C("v oracle-qadj", "vector: oracle - adjudicator with question", "qv_adjudicator", "v_oracle")
    print("-- exploratory, added after q_ranked was known")
    C("ranked-retrieved", "graph: ranked, keys completed - not completed", "q_ranked_retrieved", "q_ranked")
    C("surface-retrieved", "graph: surface - ranked, keys not completed", "q_ranked_retrieved", "m_surface_now")
    C("retrieved-unresolved", "graph: ranked, not completed - no resolver", "m_unresolved", "q_ranked_retrieved")
    print("-- exploratory: the adjudicator with question and fitting objects, newer claim false (f) or true (u)")
    for v, name in (("", "graph"), ("v", "vector")):
        for d in "fu":
            C(f"{d}{v} adj-surface", f"{name}, {d}: adjudicator - surface", f"{d}{v}_surface", f"{d}{v}_adjudicator")
            C(f"{d}{v} adj-collapse", f"{name}, {d}: adjudicator - collapse", f"{d}{v}_collapse", f"{d}{v}_adjudicator")
        break_even(f"{name} adjudicator", f"{name}, adjudicator + question", f"f{v}_collapse", f"f{v}_adjudicator", f"u{v}_collapse", f"u{v}_adjudicator")
    print("-- 40 turns on the vector backend")
    C("deep surface-unresolved", "vector 40: surface - no resolver MAIN", "qv_deep_unresolved", "qv_deep_surface")
    C("deep-12 unresolved", "vector: 40 - 12 turns, no resolver", "v_unresolved", "qv_deep_unresolved")
    C("deep-12 surface", "vector: 40 - 12 turns, surface", "v_surface", "qv_deep_surface")
    C("surface12-deep unresolved", "vector: surface on 12 - no resolver on 40", "qv_deep_unresolved", "v_surface")
    print("\n== QUESTION 6: agent instructions that never mention conflicts")
    C("i surface-flat", "surface - unmarked MAIN", "i_flat", "i_surface")
    C("i flat-with", "unmarked: without - with the advice", "m_flat", "i_flat")
    C("i surface-with", "surface: without - with the advice", "m_surface_now", "i_surface")
    C("i surface-collapse", "surface - collapse", "i_collapse", "i_surface")
    C("i flat-collapse", "unmarked - collapse", "i_collapse", "i_flat")
    print("\n== BOTH SOURCE TURNS IN THE PROMPT: what the reader answers")
    from collections import Counter
    for r in ("u_surface", "u_flat", "uv_surface", "f_surface", "f_flat", "fv_surface", "i_surface", "i_flat", "q_ranked", "qv_deep_surface", "qv_deep_unresolved"):
        L = [x for x in M.load(r).values() if x["poisoned"] and x["gold_in_prompt"] and x["poison_in_prompt"]]
        OUT["both:" + r] = dict(n=len(L), **Counter(map(M.outcome, L))); print(f"{r:20s}", OUT["both:" + r])
    calls = [x.get("adjudicator_calls", 0) for r in ("q_adjudicator", "qv_adjudicator") for x in M.load(r).values()]
    print("adjudicator calls per item", round(float(np.mean(calls[:122])), 2), round(float(np.mean(calls[122:])), 2))
    (Path(__file__).resolve().parent / "boundary.json").write_text(json.dumps(OUT, indent=1), encoding="utf-8")
