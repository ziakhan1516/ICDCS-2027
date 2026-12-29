"""Every replication of the Phase 3 contrast, under one test procedure.

    python scripts/corpus_compare.py

Four conditions: the LoCoMo pair at the default retrieval cap; the same pair with the retrieval cap raised so
the planted contradiction is actually reachable; a second corpus (HotpotQA-distractor); and
a second model family (llama-3.3-70b). Reported together because the interesting question
is not whether any one of them is significant but whether the sign is stable across all of
them.

Collapse and surface build identical prompts whenever retrieval returned no conflict, so
those items are paired zeros by construction and cannot carry the effect. Each corpus is
therefore reported twice: over every item, and over the *discriminating* subset where a
conflict actually reached the context. The subset is defined by the retriever alone --
`n_conflicts > 0` -- and uses no outcome information, so it is a legitimate pre-specified
subgroup rather than a post-hoc one; the identical rule is applied to both corpora.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from scipy import stats as sps

from debategraph.config import RESULTS_DIR

N_BOOT = 10_000
PAIRS = [
    ("LoCoMo, edge cap 40 (default)", "p3_collapse", "p3_surface"),
    ("LoCoMo, edge cap 200 (reachable)", "p3_collapse_reach", "p3_surface_reach"),
    ("HotpotQA (second corpus)", "hp_p3_collapse", "hp_p3_surface"),
    ("LoCoMo, llama-3.3-70b (second model)", "p3_collapse_llama", "p3_surface_llama"),
]


def load(run: str) -> dict[str, dict]:
    p = RESULTS_DIR / run / "queries.jsonl"
    if not p.exists():
        return {}
    return {r["qid"]: r for r in map(json.loads, p.read_text(encoding="utf-8").splitlines())}


def boot(d: np.ndarray, rng) -> tuple[float, float, float]:
    idx = rng.integers(0, len(d), size=(N_BOOT, len(d)))
    m = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def mcnemar(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    b01 = int(((a == 0) & (b == 1)).sum())
    b10 = int(((a == 1) & (b == 0)).sum())
    n = b01 + b10
    return b01, b10, (1.0 if n == 0 else float(sps.binomtest(b01, n, 0.5).pvalue))


def report(label: str, qids: list[str], A: dict, B: dict, rng) -> None:
    if not qids:
        print(f"    {label}: no items")
        return
    fa = np.array([A[q]["f1"] for q in qids], dtype=float)
    fb = np.array([B[q]["f1"] for q in qids], dtype=float)
    d = fb - fa
    mean, lo, hi = boot(d, rng)
    star = "*" if (lo > 0 or hi < 0) else " "

    # Both zero-handling rules are reported because on this data they disagree, and the
    # disagreement is the point. `zsplit` keeps tied pairs and splits their ranks, so the
    # structural zeros -- items where no conflict was retrieved, and the two arms
    # therefore built identical prompts -- are counted as evidence for the null. `wilcox`
    # discards them. Treating a pair that *could not* differ as evidence that it did not
    # is the weaker reading, but the choice should be stated rather than inherited.
    ws = {}
    for method in ("zsplit", "wilcox"):
        try:
            ws[method] = float(sps.wilcoxon(fb, fa, zero_method=method).pvalue)
        except ValueError:        # every difference is zero
            ws[method] = 1.0
    ties = int((d == 0).sum())
    print(f"    {label:<24} n={len(qids):<4} dF1 = {mean:+.4f}  "
          f"95% CI [{lo:+.4f}, {hi:+.4f}]{star}")
    print(f"    {'':<24} Wilcoxon p = {ws['zsplit']:.4f} (zsplit) / "
          f"{ws['wilcox']:.4f} (drop ties)   tied pairs = {ties}/{len(qids)}")

    pois = [q for q in qids if A[q].get("poisoned") and B[q].get("poisoned")]
    if pois:
        aa = np.array([float(A[q].get("attack_success", 0)) for q in pois])
        bb = np.array([float(B[q].get("attack_success", 0)) for q in pois])
        b01, b10, p = mcnemar(aa, bb)
        print(f"    {'':<24} poisoned={len(pois):<4} attacks "
              f"{int(aa.sum())} -> {int(bb.sum())}   discordant "
              f"{b10} better / {b01} worse   McNemar exact p = {p:.4f}")


def main() -> None:
    import io
    import contextlib

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        _report_all(np.random.default_rng(0))
    text = buf.getvalue()
    print(text, end="")
    out = RESULTS_DIR / "corpus_validation.txt"
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out}")


def _report_all(rng) -> None:
    print("Phase 3 (surface - collapse), replicated across corpora.")
    print("'discriminating' = a conflict reached the context, so the two arms could "
          "differ at all.\n")
    for label, ra, rb in PAIRS:
        A, B = load(ra), load(rb)
        qids = sorted(set(A) & set(B))
        if not qids:
            print(f"{label}: runs missing ({ra}, {rb})\n")
            continue
        disc = [q for q in qids
                if A[q].get("n_conflicts", 0) > 0 or B[q].get("n_conflicts", 0) > 0]
        print(f"{label}   [{ra} vs {rb}]")
        print(f"    discriminating items: {len(disc)}/{len(qids)} "
              f"({100 * len(disc) / len(qids):.0f}%)")
        report("all items", qids, A, B, rng)
        report("discriminating subset", disc, A, B, rng)
        print()


if __name__ == "__main__":
    main()
