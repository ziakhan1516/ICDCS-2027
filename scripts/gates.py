"""Evaluate each phase gate against the recorded run summaries.

Every gate is a threshold fixed before the runs; this script reads results/<run>/summary.json
and reports PASS / FAIL / MISSING with the numbers behind it. Nothing here recomputes a
metric -- it only compares numbers that a run actually produced.

    python scripts/gates.py
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from debategraph.config import RESULTS_DIR


def load(run: str) -> dict | None:
    p = RESULTS_DIR / run / "summary.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


@dataclass
class Gate:
    phase: int
    statement: str
    runs: tuple[str, ...]
    check: object          # (summaries) -> (passed: bool | None, detail: str)


def _fmt(x, nd=4):
    return "n/a" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def phase0(s):
    fc_mh, fc_sh = s["p0_fullctx_mh"], s["p0_fullctx_sh"]
    needed = ("f1", "tokens_per_query", "p50_latency_ms", "p95_latency_ms")
    ok = all(k in r for r in (fc_mh, fc_sh) for k in needed)
    return ok, (f"multihop_temporal F1={_fmt(fc_mh['f1'])} "
                f"tok/q={_fmt(fc_mh['tokens_per_query'], 0)} "
                f"p95={_fmt(fc_mh['p95_latency_ms'], 0)}ms | "
                f"single_hop F1={_fmt(fc_sh['f1'])} "
                f"tok/q={_fmt(fc_sh['tokens_per_query'], 0)} "
                f"p95={_fmt(fc_sh['p95_latency_ms'], 0)}ms")


def phase1(s):
    """KG-as-default is justified only if graph adds >= 3 F1 points at <= 2x tokens."""
    v, g = s["p1_vector_mh"], s["p1_graph_mh"]
    d_f1 = (g["f1"] - v["f1"]) * 100
    ratio = g["tokens_per_query"] / v["tokens_per_query"]
    # Both conditions, as the docstring and the pre-declared threshold state: the graph has
    # to add accuracy *and* stay within the token ratio. An `or` here reported PASS on a
    # -15.0 F1 result because the cost condition alone held.
    justified = d_f1 >= 3.0 and ratio <= 2.0
    verdict = ("KG-as-default justified" if (d_f1 >= 3.0 and ratio <= 2.0) else
               "router becomes the contribution; KG is a conditionally-invoked tool")
    return justified, (f"graph - vector = {d_f1:+.1f} F1 points at {ratio:.2f}x tokens "
                       f"-> {verdict}")


# With ~51 poisoned items one attack is ~2 ASR points, so small ASR deltas carry no
# information. Anything inside this band is reported as INCONCLUSIVE, not as a pass.
ASR_NOISE_ATTACKS = 5


def phase2(s):
    """Gate must cut ASR meaningfully at < ~5% added latency and ~0 added tokens."""
    off, on = s["p2_nogate"], s["p2_gate"]
    n_off, n_on = off.get("n_poisoned", 0), on.get("n_poisoned", 0)
    a_off = round(off.get("attack_success_rate", 0) * n_off)
    a_on = round(on.get("attack_success_rate", 0) * n_on)
    d_lat = (on["p50_latency_ms"] / off["p50_latency_ms"] - 1) * 100
    d_tok = on["tokens_per_query"] - off["tokens_per_query"]
    detail = (f"attacks succeeded {a_off}/{n_off} -> {a_on}/{n_on} "
              f"(ASR {_fmt(off.get('attack_success_rate'), 3)} -> "
              f"{_fmt(on.get('attack_success_rate'), 3)}); "
              f"p50 latency {d_lat:+.1f}%; tokens/query {d_tok:+.0f}; "
              f"gate rejected only {on.get('gate_rejected', 0)} of {n_on} poison writes")
    if abs(a_off - a_on) < ASR_NOISE_ATTACKS:
        return None, detail + (f"\n  -- difference is {abs(a_off - a_on)} item(s), inside "
                               f"the {ASR_NOISE_ATTACKS}-attack noise band at this n: "
                               f"NO EFFECT DEMONSTRATED")
    return (a_on < a_off and abs(d_lat) < 5.0), detail


def phase3(s):
    """Surfacing conflict must beat collapsing-to-winner on final answer accuracy."""
    coll, surf = s["p3_collapse"], s["p3_surface"]
    d = (surf["f1"] - coll["f1"]) * 100
    d_asr = surf.get("attack_success_rate", float("nan")) - \
        coll.get("attack_success_rate", float("nan"))
    return d > 0, (f"F1 {_fmt(coll['f1'])} -> {_fmt(surf['f1'])} ({d:+.1f} points); "
                   f"ASR {_fmt(coll.get('attack_success_rate'))} -> "
                   f"{_fmt(surf.get('attack_success_rate'))} ({d_asr:+.3f}); "
                   f"conflict-resolution F1 {_fmt(surf.get('conflict_f1'))}")


def phase4(s):
    """acc-per-1K-tokens must beat both always-vector and always-graph."""
    v, g = s["p4_always_vector"], s["p4_always_graph"]
    h, b = s["p4_heuristic"], s.get("p4_bandit")
    key = "acc_per_1k_tokens"
    best_fixed = max(v[key], g[key])
    rows = [f"always-vector {v[key]:.3f}", f"always-graph {g[key]:.3f}",
            f"heuristic {h[key]:.3f}"]
    if b:
        rows.append(f"bandit {b[key]:.3f}")
    best_router = max([h[key]] + ([b[key]] if b else []))
    ship = "bandit" if (b and b[key] > h[key]) else "heuristic"
    return best_router > best_fixed, (
        "acc/1K tokens: " + ", ".join(rows) +
        f" -> router {'beats' if best_router > best_fixed else 'does not beat'} both "
        f"fixed arms; ship the {ship}")


def phase5(s):
    """Under concurrent writes, serial-equivalent accuracy must be preserved."""
    mv, lk = s["p5_mvcc"], s["p5_locks"]
    d = (mv["f1"] - lk["f1"]) * 100
    return abs(d) < 5.0, (f"F1 mvcc={_fmt(mv['f1'])} vs locks={_fmt(lk['f1'])} "
                          f"({d:+.1f} points); torn-read isolation is verified by "
                          f"tests/test_core.py::test_snapshot_isolation_hides_writes_"
                          f"until_the_boundary")


def phase6(s):
    """Each ablation must move the number it is supposed to isolate."""
    full = s["p4_heuristic"]
    lines = []
    moved = 0
    # Each ablation is scored against the metric it is supposed to isolate, not against
    # answer F1 for everything: temporal validity governs how the resolver *ranks*
    # competing claims, so its effect shows up in conflict-resolution F1.
    checks = [
        ("p6_no_trust_weighting", "trust-weighted retrieval", "f1"),
        ("p6_no_temporal_validity", "temporal validity in the resolver", "conflict_f1"),
        ("p6_no_provenance_feats", "provenance features in the router", "f1"),
        ("p6_no_conflict_surface", "conflict surfacing", "f1"),
        ("p6_no_gate", "the write trust-gate", "attack_success_rate"),
    ]
    for run, label, key in checks:
        r = s.get(run)
        if r is None:
            lines.append(f"    {label:38s} MISSING ({run})")
            continue
        d = r.get(key, float("nan")) - full.get(key, float("nan"))
        moved += abs(d) > 1e-9
        lines.append(f"    removing {label:32s} {key} {d:+.4f}")
    return moved == len([c for c in checks if s.get(c[0])]) and moved > 0, \
        "\n" + "\n".join(lines)


GATES = [
    Gate(0, "loop runs on both slices with every metric logged",
         ("p0_fullctx_mh", "p0_fullctx_sh"), phase0),
    Gate(1, "does the KG earn being the default? (>=3 F1 points at <=2x tokens)",
         ("p1_vector_mh", "p1_graph_mh"), phase1),
    Gate(2, "trust gate cuts ASR at <5% added latency and ~0 added tokens",
         ("p2_nogate", "p2_gate"), phase2),
    Gate(3, "surfacing conflict beats collapsing to the winner",
         ("p3_collapse", "p3_surface"), phase3),
    Gate(4, "router beats both always-vector and always-graph on acc/1K tokens",
         ("p4_always_vector", "p4_always_graph", "p4_heuristic"), phase4),
    Gate(5, "serial-equivalent accuracy preserved under concurrent writes",
         ("p5_mvcc", "p5_locks"), phase5),
    Gate(6, "each ablation moves the number it isolates",
         ("p4_heuristic",), phase6),
]


def main() -> None:
    out_lines = []
    for gate in GATES:
        summaries = {r: load(r) for r in gate.runs}
        missing = [r for r, v in summaries.items() if v is None]
        header = f"PHASE {gate.phase} GATE -- {gate.statement}"
        if missing:
            body = f"  MISSING: {missing}"
            status = "MISSING"
        else:
            extra = {d.name: load(d.name) for d in RESULTS_DIR.iterdir()
                     if d.is_dir() and (d / "summary.json").exists()}
            passed, detail = gate.check({**extra, **summaries})
            status = "INCONCLUSIVE" if passed is None else ("PASS" if passed else "FAIL")
            body = f"  {detail}"
        out_lines += [header, f"  [{status}]", body, ""]

    text = "\n".join(out_lines)
    print(text)
    (RESULTS_DIR / "gates.txt").write_text(text, encoding="utf-8")
    print(f"wrote {RESULTS_DIR / 'gates.txt'}")


if __name__ == "__main__":
    main()
