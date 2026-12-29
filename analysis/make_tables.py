"""Write the result tables (tables/*.tex) from analysis/contrasts.json, so no value is typed by hand."""
import json
from pathlib import Path
H = Path(__file__).resolve().parent; T = H.parent / "tables"; T.mkdir(exist_ok=True)
C = json.loads((H / "contrasts.json").read_text(encoding="utf-8"))
M = json.loads((H / "matched.json").read_text(encoding="utf-8"))
M = {**M, **json.loads((H / "boundary.json").read_text(encoding="utf-8")), **json.loads((H / "coverage.json").read_text(encoding="utf-8"))}
f = lambda x: f"{x:.3f}"
s = lambda x: f"{x:+.3f}"
ci = lambda v: f"\\ci{{{s(v[0])}}}{{{s(v[1])}}}"
star = lambda v: "^\\ast" if v[0] > 0 or v[1] < 0 else ""
dl = lambda c, neg=False: f"${s(c['d'])}{star(c['item'])}$"
k = lambda t: f"{t / 1000:.1f}K"
pct = lambda x: "100" if x == 1 else str(min(99, round(100 * x)))      # 100 only if it holds without exception


def main():
    R = [("G", "Initial runs, first host, gpt-oss-120b"),
         ("cap 40 graph", "cap 40, all items", "debate"), ("cap 40 graph, attacked items", "cap 40, attacked items", "debate"),
         ("cap 200 graph", "cap 200, all attacked", "debate"),
         ("cap 200 router", "cap 200, router backend", "debate"),
         ("vector, attacked items", "vector, attacked items", "debate"),
         ("G", "Later runs, cap 200, all items attacked (second host; Nemotron on the first; three false versions with gpt-oss-120b)"),
         ("host 2 run 1", "gpt-oss-120b, run 1", "debate"), ("host 2 run 2", "gpt-oss-120b, run 2", "debate"),
         ("host 2 run 3", "gpt-oss-120b, run 3", "debate"), ("Llama", "Llama-3.3-70B", "debate"), ("Nemotron", "Nemotron-3-Ultra", "debate"),
         ("single gpt-oss", "gpt-oss-120b", "single agent"), ("single Llama", "Llama-3.3-70B", "single agent"),
         ("three false versions", "three false versions", "debate"),
         ("G", "HotpotQA, graph backend, cap 40, first host, gpt-oss-120b"),
         ("HotpotQA all", "all items", "debate"), ("HotpotQA conflict in context", "conflict in context", "debate"),
         ("G", "Vector backend, all attackable items attacked, second host"),
         ("v surface-collapse", "LoCoMo, gpt-oss-120b", "debate", "v_surface"), ("lv surface-collapse", "LoCoMo, Llama-3.3-70B", "debate", "lv_surface"),
         ("hpv surface-collapse", "HotpotQA, all items", "debate", "hpv_surface"),
         ("G", "Planted objects that fit the relation, all attacked, second host, gpt-oss-120b"),
         ("f surface-collapse", "graph backend, cap 200", "debate", "f_surface"), ("fv surface-collapse", "vector backend", "debate", "fv_surface")]
    L = []
    for r in R:
        if r[0] == "G":
            L.append(("\\midrule\n" if L else "") + f"\\multicolumn{{11}}{{@{{}}l}}{{\\emph{{{r[1]}}}}}\\\\"); continue
        if len(r) == 4:      # from matched.json
            c = dict(M[r[0]], reach=M["arm:" + r[3]]["reach"]); c["att"] = [a[0] for a in c["att"]]
        else:
            c = C[r[0]]
        hp = "otpot" in r[0] or r[0].startswith("hpv")
        L.append(f"{r[1]} & {r[2]} & {c['n']} & {c['reach']}/{c['natt']} & {f(c['off'])} & {f(c['on'])} & {dl(c)} {ci(c['item'])} & "
                 f"{'same as item' if hp else ci(c['clus'])} & {c['att'][0]} & {c['att'][1]} & {k(c['tok'][1])} \\\\")
    (T / "rows_main.tex").write_text("\n".join(L) + "\n", encoding="utf-8")


def matched():
    """What each arm puts into the prompt, and what the reader makes of it (LoCoMo, 122 attacked items)."""
    L = []
    for lab, g, v in (("collapse, recency", "m_collapse_now", "v_collapse"), ("collapse, adjudicator$^{a}$", "r_collapse_llm", None),
                      ("collapse, adjudicator + question", "q_adjudicator", "qv_adjudicator"), ("collapse, oracle", "m_oracle", "v_oracle"),
                      ("surface", "m_surface_now", "v_surface"), ("unmarked", "m_flat", "v_flat"), ("mixed", "m_mixed", None),
                      ("ranked", "q_ranked", None), ("ranked, keys not completed", "q_ranked_retrieved", None),
                      ("no resolver", "m_unresolved", "v_unresolved"),
                      ("surface, 40 turns", None, "qv_deep_surface"), ("no resolver, 40 turns", None, "qv_deep_unresolved")):
        def cell(r):
            if r is None:
                return " & ".join(["--"] * 5)
            if "rate:" + r + "3" in M:                 # mean of three generations
                a = M["rate:" + r + "3"]; return f"{a['turn']:.0f} & {f(a['f1'])} & {a['only_true']:.0f} & {a['planted']:.0f} & {k(a['tok'])}"
            a = M["arm:" + r]
            return f"{a.get('gold', '--')} & {f(a['f1'])} & {a['out']['gold']} & {a['out'].get('planted', 0)} & {k(a['tok'])}"
        L.append(("\\midrule\n" if lab in ("surface", "surface, 40 turns") else "") + f"{lab} & {cell(g)} & {cell(v)} \\\\")
    (T / "rows_matched.tex").write_text("\n".join(L) + "\n", encoding="utf-8")


def fitting():
    """Fitting objects, with the planted claim newer (f) or older (u) than the true one: F1 and attacks per arm."""
    L = []
    for name, v in (("Graph, cap 200", ""), ("Vector", "v")):
        L.append(("\\midrule\n" if L else "") + f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{name}}}}}\\\\")
        for lab, arm in (("collapse, recency", "collapse"), ("surface", "surface"), ("unmarked", "flat"), ("adjudicator + question", "adjudicator"), ("no resolver", "unresolved")):
            cell = lambda r: (M["arm:" + r]["f1"], M["arm:" + r]["att"]) if "arm:" + r in M else (M["rate:" + r]["f1"], round(M["rate:" + r]["planted"]))
            if f"arm:f{v}_{arm}" in M or arm == "unresolved":
                L.append(f"{lab} & " + " & ".join("%s & %d" % (f(cell(r)[0]), cell(r)[1]) for r in (f"f{v}_{arm}", f"u{v}_{arm}")) + " \\\\")
    (T / "rows_fitting.tex").write_text("\n".join(L) + "\n", encoding="utf-8")


def replicas():
    """Five replica processes: keys on which all of them agree, mean over the trials (PROTOCOL_REPLICATION.md)."""
    R = json.loads((H / "replicas.json").read_text(encoding="utf-8")); K = R["partition"]["keys"]; L = []
    for head, rows in (("Metadata decided on arrival, by each replica", (("surface", "surface"), ("collapse, recency", "recency"), ("collapse, trust", "trust"), ("admission gate, surface", "admission"), ("supersession, surface", "supersession"))),
                       ("Metadata decided on arrival, by one replica", (("both decisions, surface", "origin"),)),
                       ("Metadata derived at read time", (("surface", "derived surface"), ("collapse, trust", "derived trust")))):
        L.append(("\\midrule\n" if L else "") + f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{head}}}}}\\\\")
        for lab, p in rows:
            v = [R[x]["policy"][p] for x in ("local", "wide", "partition")]
            L.append(f"{lab} & " + " & ".join(pct(x["returned"] / K) for x in v) + f" & {pct(v[2]['text'] / K)} & {pct(v[2]['true'])} \\\\")
    (T / "rows_order.tex").write_text("\n".join(L) + "\n", encoding="utf-8")


def parts():
    L = ["\\multicolumn{4}{@{}l}{\\emph{Collapse policy (surface minus policy)}}\\\\"]
    for key, lab in (("surface - trust-first", "trust"), ("surface - corroboration-first", "corroboration"), ("surface - LLM adjudicator", "LLM adjudicator$^{a}$")):
        c = C[key]; L.append(f"{lab} & {f(c['off'])} & {dl(c)} {ci(c['item'])} & {c['att'][0]} \\\\")
    L.append("\\midrule\n\\multicolumn{4}{@{}l}{\\emph{Surface variant (variant minus full surface)}}\\\\")
    for key, lab in (("no provenance - surface", "no provenance"), ("shuffled - surface", "shuffled order"), ("claims only - surface", "both (bare claims)")):
        c = C[key]; L.append(f"{lab} & {f(c['on'])} & {dl(c)} {ci(c['item'])} & {c['att'][1]} \\\\")
    L.append("\\midrule\n\\multicolumn{4}{@{}l}{\\emph{Reader under surface (debate minus single agent)}}\\\\")
    for key, lab in (("debate - single, gpt-oss", "gpt-oss-120b"), ("debate - single, Llama", "Llama-3.3-70B")):
        c = C[key]; L.append(f"{lab} & {f(c['on'])} & {dl(c)} {ci(c['item'])} & {c['att'][1]} \\\\")
    L.append("\\midrule\n\\multicolumn{4}{@{}l}{\\emph{Write gate under surface (gate minus no gate)}}\\\\")
    for key, lab in (("gate both - off", "admission and supersession"), ("gate admission only - off", "admission only"), ("gate supersession only - off", "supersession only")):
        c = C[key]; L.append(f"{lab} & {f(c['on'])} & {dl(c)} {ci(c['item'])} & {c['att'][1]} \\\\")
    (T / "rows_parts.tex").write_text("\n".join(L) + "\n", encoding="utf-8")


def gates():
    """Declared criteria, with the change in F1 (mechanism on minus off) at both edge caps where it was measured."""
    v = lambda k: f"${s(C[k]['d'])}{star(C[k]['item'])}$"
    for k, lim in (("temporal validity cap 200", 0.03),):          # stated in the text as equivalent to zero
        assert -lim < C[k]["ci90"][0] and C[k]["ci90"][1] < lim
    R = (("full harness", "logs all metrics", "met", None, None),
         ("graph as default", "F1 $+0.03$ at $2\\times$ tokens", "not met$^{a}$", None, None),
         ("write gate", "fewer attacks, time $+5$\\%", "not met", "write gate cap 40", "write gate cap 200"),
         ("surfacing", "F1 above collapse", "met", "cap 40 graph", "cap 200 graph"),
         ("router", "best F1 per token", "not met", None, None),
         ("round snapshots", "F1 of a serial store", "met", None, None),
         ("ablations:", "each moves its metric", "not met", None, None),
         ("\\enspace trust weighting", "", "", "trust weighting cap 40", "trust weighting cap 200"),
         ("\\enspace temporal validity", "", "", "temporal validity cap 40", "temporal validity cap 200"),
         ("\\enspace provenance", "", "", "provenance feats cap 40", "provenance feats cap 200"))
    L = [f"{a} & {b} & {c} & {v(x) if x else ('' if not b else '--')} & {v(y) if y else ('' if not b else '--')} \\\\" for a, b, c, x, y in R]
    (T / "rows_gates.tex").write_text("\n".join(L) + "\n", encoding="utf-8")


main(); matched(); fitting(); replicas(); parts(); gates(); print("wrote", *sorted(p.name for p in T.glob("rows_*.tex")))
