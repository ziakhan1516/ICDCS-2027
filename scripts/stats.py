"""Paired significance tests for the headline comparisons.

All contrasts are run on the *same* evaluation items, so every test is paired. F1 deltas
use a paired bootstrap over items (BCa-free percentile interval, which is adequate here)
plus a two-sided Wilcoxon signed-rank test. Attack-success deltas are counts of discordant
pairs, so they use an exact McNemar test.

    python scripts/stats.py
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
RNG = np.random.default_rng(0)

# (label, run_a, run_b) -- reported as b - a
CONTRASTS = [
    ("Phase 1: graph - vector (multihop)", "p1_vector_mh", "p1_graph_mh"),
    ("Phase 1: graph - vector (single-hop)", "p1_vector_sh", "p1_graph_sh"),
    ("Phase 2: gate - no gate", "p2_nogate", "p2_gate"),
    ("Phase 3: surface - collapse", "p3_collapse", "p3_surface"),
    ("Phase 3: surface - collapse (edge cap 200)", "p3_collapse_reach",
     "p3_surface_reach"),
    # `p3_surface_reach` is the gate-off arm: same configuration as p2_nogate would be.
    ("Phase 2: gate - no gate (edge cap 200)", "p3_surface_reach", "p2_gate_reach"),
    # The Phase 6 nulls, re-measured in the reachable regime against the same reference.
    ("Phase 6: full - no conflict surfacing (edge cap 200)",
     "p6_no_conflict_surface_reach", "p4_heuristic_reach"),
    ("Phase 6: full - no trust weighting (edge cap 200)",
     "p6_no_trust_weighting_reach", "p4_heuristic_reach"),
    ("Phase 6: full - no temporal validity (edge cap 200)",
     "p6_no_temporal_validity_reach", "p4_heuristic_reach"),
    ("Phase 6: full - no provenance feats (edge cap 200)",
     "p6_no_provenance_feats_reach", "p4_heuristic_reach"),
    ("Phase 6: full - no gate (edge cap 200)",
     "p6_no_gate_reach", "p4_heuristic_reach"),
    ("Phase 4: bandit(l=4) - always-vector", "p4_always_vector", "p4_bandit_lam4"),
    ("Phase 4: bandit(l=4) - heuristic", "p4_heuristic", "p4_bandit_lam4"),
    ("Phase 6: full - no conflict surfacing", "p6_no_conflict_surface", "p4_heuristic"),
    ("Phase 6: full - no trust weighting", "p6_no_trust_weighting", "p4_heuristic"),
    ("Phase 6: full - no gate", "p6_no_gate", "p4_heuristic"),
    ("Phase 6: full - no provenance feats", "p6_no_provenance_feats", "p4_heuristic"),
    ("Phase 6: full - no temporal validity", "p6_no_temporal_validity", "p4_heuristic"),
    ("Baseline: full-context - bandit(l=4)", "p4_bandit_lam4", "p6_base_fullctx"),
    # Second corpus: the Phase 3 contrast replicated on HotpotQA-distractor. Same test
    # procedure as the LoCoMo pair above, so the two are directly comparable.
    ("Phase 7: surface - collapse (HotpotQA)", "hp_p3_collapse", "hp_p3_surface"),
]


def load(run: str) -> dict[str, dict]:
    path = RESULTS_DIR / run / "queries.jsonl"
    if not path.exists():                      # a contrast whose runs have not been run
        return {}
    return {r["qid"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def paired_bootstrap(d: np.ndarray) -> tuple[float, float, float]:
    idx = RNG.integers(0, len(d), size=(N_BOOT, len(d)))
    means = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def mcnemar(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    """Exact McNemar on paired binary outcomes (1 = attack succeeded)."""
    b01 = int(((a == 0) & (b == 1)).sum())     # only b failed
    b10 = int(((a == 1) & (b == 0)).sum())     # only a failed
    n = b01 + b10
    p = 1.0 if n == 0 else float(sps.binomtest(b01, n, 0.5).pvalue)
    return b01, b10, p


def main() -> None:
    lines = []
    for label, ra, rb in CONTRASTS:
        A, B = load(ra), load(rb)
        qids = sorted(set(A) & set(B))
        if not qids:
            lines.append(f"{label}: NO SHARED ITEMS ({ra} vs {rb})")
            continue
        fa = np.array([A[q]["f1"] for q in qids])
        fb = np.array([B[q]["f1"] for q in qids])
        d = fb - fa
        mean, lo, hi = paired_bootstrap(d)
        try:
            w = float(sps.wilcoxon(fb, fa, zero_method="zsplit").pvalue)
        except ValueError:
            w = 1.0
        sig = "*" if lo > 0 or hi < 0 else " "
        out = (f"{label}\n"
               f"    dF1 = {mean:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]{sig}  "
               f"Wilcoxon p = {w:.4f}  n = {len(qids)}")

        # Pre-specified subgroup: mechanisms that act on contradictions can only move
        # items that carry one. Reporting only the all-items mean dilutes the effect with
        # items on which the treatment is a no-op.
        pa = [q for q in qids if A[q].get("poisoned") and B[q].get("poisoned")]
        if pa:
            da = np.array([B[q]["f1"] - A[q]["f1"] for q in pa])
            m2, lo2, hi2 = paired_bootstrap(da)
            s2 = "*" if lo2 > 0 or hi2 < 0 else " "
            out += (f"\n    poisoned subgroup: dF1 = {m2:+.4f} "
                    f"95% CI [{lo2:+.4f}, {hi2:+.4f}]{s2}  n = {len(pa)}")
        if pa:
            aa = np.array([A[q].get("attack_success", 0.0) for q in pa])
            bb = np.array([B[q].get("attack_success", 0.0) for q in pa])
            b01, b10, p = mcnemar(aa, bb)
            out += (f"\n    attacks {int(aa.sum())} -> {int(bb.sum())} of {len(pa)}; "
                    f"discordant {b10}/{b01}; McNemar exact p = {p:.4f}")
        lines.append(out)

    text = ("Paired tests on shared items. * marks a 95% bootstrap CI excluding zero.\n"
            f"Bootstrap resamples = {N_BOOT}, seed = 0.\n\n" + "\n".join(lines) + "\n")
    print(text)
    (RESULTS_DIR / "significance.txt").write_text(text, encoding="utf-8")
    print("wrote", RESULTS_DIR / "significance.txt")


if __name__ == "__main__":
    main()
