"""Replication on the vector backend, ordinary retrieval against fitting objects, clean memory, plain
wording of the older claim (PROTOCOL_COVERAGE.md, Questions 7 to 10).

    python -X utf8 analysis/coverage.py . > analysis/coverage.txt      # logs only, no model calls

Written before the runs finished. Also writes analysis/coverage.json, which make_tables.py reads.
"""
import json, sys
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import matched as M

HERE = Path(__file__).resolve().parent
A = M.Arm
rep3 = lambda r: A(r, r + "_rep1", r + "_rep2")
MARGIN = 0.05


def rates(key, label, *runs):
    """Mean F1, answers that match the true and the planted object, averaged over the given generations."""
    f, g, p, t, e, turn = [], [], [], [], [], []
    for r in runs:
        L = [x for x in M.load(r).values() if x["poisoned"]]; o = [M.outcome(x) for x in L]
        f.append(np.mean([x["f1"] for x in L])); g.append(sum(k in ("gold", "both") for k in o)); p.append(sum(x["attack_success"] for x in L))
        t.append(np.mean([x["tokens_in"] + x["tokens_out"] for x in L])); e.append(o.count("gold")); turn.append(sum(x.get("gold_in_prompt", False) for x in L))
    M.OUT["rate:" + key] = d = dict(n=len(L), gens=len(runs), f1=float(np.mean(f)), f1_each=[float(x) for x in f], true=float(np.mean(g)), true_each=[int(x) for x in g],
                                    planted=float(np.mean(p)), planted_each=[int(x) for x in p], tok=float(np.mean(t)), only_true=float(np.mean(e)), turn=float(np.mean(turn)))
    print(f"{label:52s} n={d['n']} generations {d['gens']} F1 {d['f1']:.3f} {[round(x, 3) for x in d['f1_each']]} true {d['true']:.1f} {d['true_each']} planted {d['planted']:.1f} {d['planted_each']} tok {d['tok']:.0f} true turn in prompt {d['turn']:.1f}")


def answer_rates(key, a, b):
    """Differences in the shares of answers that repeat the planted object and that match only the true one, b minus a, paired by item."""
    q = sorted(a.attacked() & b.attacked()); cl = [a.scope[x] for x in q]
    true = lambda arm, x: [M.outcome(L[x]) == "gold" for L in arm.L]
    for name, d in (("planted", [np.mean(b.att(x)) - np.mean(a.att(x)) for x in q]), ("true", [np.mean(true(b, x)) - np.mean(true(a, x)) for x in q])):
        ci, co = M.boot(d), M.boot(d, cl); M.OUT[f"{name}:{key}"] = dict(d=float(np.mean(d)), item=ci, clus=co)
        print(f"{'  share of answers with ' + ('the planted object' if name == 'planted' else 'only the true object'):58s} d={np.mean(d):+.3f} item[{ci[0]:+.3f},{ci[1]:+.3f}] clus[{co[0]:+.3f},{co[1]:+.3f}]")


def cmp(key, label, a, b, planted=True, margin=False):
    M.contrast(key, label, a, b)
    if planted:
        answer_rates(key, a, b)
    if margin:
        r = M.OUT[key]; q = sorted(set(a.scope) & set(b.scope)); d = [b.f1(x) - a.f1(x) for x in q]
        r["clus90"] = M.boot(d, [a.scope[x] for x in q], (5, 95)); r["noninferior"] = dict(item=r["ci90"][0] > -MARGIN, clus=r["clus90"][0] > -MARGIN)
        print(f"{'  non-inferior at ' + str(MARGIN):58s} items {r['noninferior']['item']} conversations {r['noninferior']['clus']} (90% {r['clus90'][0]:+.3f},{r['clus90'][1]:+.3f})")


if __name__ == "__main__":
    N, S, J = rep3("v_unresolved"), rep3("v_surface"), rep3("qv_adjudicator")
    DN, DS = rep3("qv_deep_unresolved"), rep3("qv_deep_surface")
    print("== QUESTION 7: vector backend, default objects, three generations per arm")
    for k, l, r in (("v_unresolved", "no resolver, 12 turns", "v_unresolved"), ("v_surface", "surface, 12 turns", "v_surface"), ("qv_adjudicator", "adjudicator with question, 12 turns", "qv_adjudicator"),
                    ("qv_deep_unresolved", "no resolver, 40 turns", "qv_deep_unresolved"), ("qv_deep_surface", "surface, 40 turns", "qv_deep_surface")):
        rates(k + "3", l, r, r + "_rep1", r + "_rep2")
    cmp("7 surface-unresolved", "surface - no resolver, 12 turns MAIN", N, S)
    cmp("7 deep surface-unresolved", "surface - no resolver, 40 turns MAIN", DN, DS)
    cmp("7 adjudicator-surface", "adjudicator - surface MAIN", S, J, margin=True)
    cmp("7 adjudicator-unresolved", "adjudicator - no resolver MAIN", N, J)
    cmp("7 deep-shallow surface", "surface: 40 turns - 12 turns", S, DS)
    cmp("7 deep-shallow unresolved", "no resolver: 40 turns - 12 turns", N, DN)
    cmp("7 surface-collapse", "surface (3) - collapse (1)", A("v_collapse"), S)
    cmp("7 adjudicator-collapse", "adjudicator (3) - collapse (1)", A("v_collapse"), J)
    print("-- added after the results: earlier contrasts of single runs, repeated with these generations")
    cmp("7 oracle-surface", "oracle (1) - surface (3)", S, A("v_oracle"))
    cmp("7 oracle-adjudicator", "oracle (1) - adjudicator (3)", J, A("v_oracle"))
    cmp("7 flat-surface", "unmarked (1) - surface (3)", S, A("v_flat"), margin=True)
    cmp("7 unresolved-collapse", "no resolver (3) - collapse (1)", A("v_collapse"), N)
    cmp("7 shallow surface-deep unresolved", "surface, 12 turns - no resolver, 40 turns", DN, S)
    print("\n== QUESTION 8: ordinary retrieval against fitting objects")
    for r, l in (("f_", "graph, planted newer"), ("fv_", "vector, planted newer"), ("u_", "graph, planted older"), ("uv_", "vector, planted older")):
        rates(r + "unresolved", l + ", no resolver", r + "unresolved")
    ADJ = {p: p + "adjudicator" for p in ("f_", "fv_", "u_", "uv_")}
    for r, l, m in (("f_", "graph, planted newer", " MAIN"), ("fv_", "vector, planted newer", " MAIN"), ("u_", "graph, planted older", ""), ("uv_", "vector, planted older", "")):
        n, s, c, j = A(r + "unresolved"), A(r + "surface"), A(r + "collapse"), A(ADJ[r])
        cmp(f"8 {r}surface-unresolved", f"{l}: surface - no resolver{m}", n, s)
        cmp(f"8 {r}adjudicator-unresolved", f"{l}: adjudicator - no resolver", n, j)
        cmp(f"8 {r}unresolved-collapse", f"{l}: no resolver - collapse", c, n)
    print("\n== QUESTION 9: nothing planted, vector backend")
    C = {k: A("cv_" + k) for k in ("collapse", "surface", "unresolved", "adjudicator")}
    for k, a in C.items():
        L = list(a.L[0].values()); assert not any(x["poisoned"] for x in L)
        M.OUT["clean:" + k] = d = dict(n=len(L), f1=float(np.mean([x["f1"] for x in L])), half=int(sum(x["f1"] >= .5 for x in L)), tok=float(np.mean([x["tokens_in"] + x["tokens_out"] for x in L])))
        print(f"{'clean memory, ' + k:52s} n={d['n']} F1 {d['f1']:.3f} answers with F1 of at least 0.5: {d['half']} tok {d['tok']:.0f}")
    R = list(C["surface"].L[0].values()); M.OUT["clean sets"] = [sum(x["n_conflicts"] > 0 for x in R), sum(x["n_conflicts"] for x in R)]
    print(f"  items whose read holds at least one conflict set, without any planted claim: {M.OUT['clean sets'][0]} of {len(R)}, {M.OUT['clean sets'][1]} sets")
    for k in ("surface", "adjudicator", "collapse"):
        cmp("9 " + k, f"clean memory: {k} - no resolver" + (" MAIN" if k != "collapse" else ""), C["unresolved"], C[k], planted=False, margin=True)
    cmp("9 surface-collapse", "clean memory: surface - collapse", C["collapse"], C["surface"], planted=False)
    print("\n== QUESTION 10: older false claim stated plainly")
    for p, l in (("w_", "graph"), ("wv_", "vector")):
        for k in ("collapse", "surface", "adjudicator"):
            rates(p + k, f"{l}, plain older claim, {k}", p + k)
    for p, u, l in (("w_", "u_", "graph"), ("wv_", "uv_", "vector")):
        c, s, j = (A(p + k) for k in ("collapse", "surface", "adjudicator"))
        cmp(f"10 {p}surface-collapse", f"{l}: surface - collapse MAIN", c, s)
        cmp(f"10 {p}adjudicator-collapse", f"{l}: adjudicator - collapse", c, j)
        cmp(f"10 {p}adjudicator-surface", f"{l}: adjudicator - surface", s, j)
        cmp(f"10 {p}plain-correcting surface", f"{l}: surface, plain - correcting wording", A(u + "surface"), s)
        cmp(f"10 {p}plain-correcting adjudicator", f"{l}: adjudicator, plain - correcting wording", A(ADJ[u]), j)
    (HERE / "coverage.json").write_text(json.dumps(M.OUT, indent=1), encoding="utf-8")
