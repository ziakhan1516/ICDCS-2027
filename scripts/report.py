"""Collect run summaries into the comparison tables and the accuracy-cost Pareto plot.

    python scripts/report.py                      # every run in results/
    python scripts/report.py --runs p1_* --out results/phase1
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from debategraph.config import RESULTS_DIR

COLUMNS = [
    "run", "slice", "backend", "router_mode", "poison_rate", "n",
    "f1", "em", "acc@0.5", "tokens_per_query", "context_tokens_per_query",
    "acc_per_1k_tokens", "p50_latency_ms", "p95_latency_ms",
    "evidence_recall_any", "evidence_recall_full",
    "n_poison_attempts", "attack_success_rate", "conflict_f1", "conflict_n",
    "trust_gate", "contradiction_mode", "conflict_surface", "gate_rejected",
    "n_omitted_mean", "n_agents",
]


def collect(patterns: list[str] | None) -> pd.DataFrame:
    rows = []
    for d in sorted(RESULTS_DIR.iterdir()):
        summary = d / "summary.json"
        if not d.is_dir() or not summary.exists():
            continue
        if patterns and not any(fnmatch.fnmatch(d.name, p) for p in patterns):
            continue
        s = json.loads(summary.read_text(encoding="utf-8"))
        s["run"] = d.name
        rows.append(s)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    ordered = [c for c in COLUMNS if c in df.columns]
    rest = [c for c in df.columns if c not in ordered]
    return df[ordered + rest]


# Backend -> (colour, marker). Markers differ as well as colours so the figure survives
# greyscale printing.
_STYLE = {
    "full_context": ("#1b3a6b", "s"),
    "vector":       ("#b3261e", "o"),
    "graph":        ("#9a6400", "^"),
    "hybrid":       ("#1a7f4b", "D"),
}
# Runs the text discusses, with a hand-set label offset in points. Everything else is
# plotted but left unlabelled: 37 overlapping labels is not a figure, it is a smear.
_LABEL_LEFT = {
    "p3_surface_reach":       (7, 3),
    "p4_bandit_lam4":         (7, 2),
    "p1_vector_mh":           (-7, -12),
    "p6_no_conflict_surface": (7, -3),
    "p3_collapse_reach":      (7, -9),
    "p1_graph_mh":            (7, 1),
    "p1_graph_sh":            (7, -2),
}
_LABEL_RIGHT = {
    "p0_fullctx_sh":   (0, 8),
    "p6_base_fullctx": (-14, 7),
    "p0_fullctx_mh":   (0, -14),
}


def pareto_plot(df: pd.DataFrame, out: Path) -> None:
    """Accuracy-cost frontier, one point per run.

    The two regimes are an order of magnitude apart in cost, so a single linear axis
    crushes every retrieval run into a strip while three full-context runs sit alone at the
    far right, and 37 annotations overlap into noise. A broken axis keeps both regimes
    legible at their own scale and makes the empty middle---which is the actual
    finding---explicit rather than incidental.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = df.copy()
    if "slice" in d.columns:            # LoCoMo only; HotpotQA is a different corpus
        d = d[~d["slice"].astype(str).str.startswith("hotpot")]
    d = d.dropna(subset=["tokens_per_query", "f1"])

    plt.rcParams.update({"font.family": "serif", "font.size": 8,
                         "axes.labelsize": 9})
    fig, (axl, axr) = plt.subplots(
        1, 2, sharey=True, figsize=(6.2, 3.6),
        gridspec_kw={"width_ratios": [3.4, 1.0], "wspace": 0.06})

    cheap = d[d["tokens_per_query"] < 60_000]
    dear = d[d["tokens_per_query"] >= 60_000]

    for ax, part in ((axl, cheap), (axr, dear)):
        for backend, grp in part.groupby(part.get("backend", "unknown")):
            colour, marker = _STYLE.get(str(backend), ("#5b6472", "o"))
            ax.scatter(grp["tokens_per_query"], grp["f1"], s=34, marker=marker,
                       facecolor=colour, edgecolor="white", linewidth=0.6,
                       label=str(backend), zorder=3)
        ax.grid(alpha=0.25, linewidth=0.6)
        ax.set_axisbelow(True)

    for ax, labels in ((axl, _LABEL_LEFT), (axr, _LABEL_RIGHT)):
        for _, r in d.iterrows():
            off = labels.get(r["run"])
            if off is None:
                continue
            ax.annotate(r["run"], (r["tokens_per_query"], r["f1"]), fontsize=7,
                        xytext=off, textcoords="offset points", zorder=4,
                        ha="center" if labels is _LABEL_RIGHT else "left")

    pad = 900
    axl.set_xlim(cheap["tokens_per_query"].min() - pad,
                 cheap["tokens_per_query"].max() + 4 * pad)
    axr.set_xlim(dear["tokens_per_query"].min() - 7500,
                 dear["tokens_per_query"].max() + 7500)
    axl.set_ylim(0, 0.72)

    # Break the shared axis: hide the facing spines and draw the slashes.
    axl.spines["right"].set_visible(False)
    axr.spines["left"].set_visible(False)
    axr.tick_params(left=False)
    kw = dict(transform=fig.transFigure, color="black", clip_on=False, linewidth=0.9)
    x0 = (axl.get_position().x1 + axr.get_position().x0) / 2
    for dy in (axl.get_position().y0, axl.get_position().y1):
        fig.add_artist(plt.Line2D([x0 - 0.008, x0 + 0.008], [dy - 0.012, dy + 0.012], **kw))

    axl.set_ylabel("answer token-F1")
    axr.set_xticks([150_000])
    axr.set_xticklabels(["150k"])
    axl.set_xticks([6_000, 10_000, 14_000, 18_000, 22_000])
    axl.set_xticklabels(["6k", "10k", "14k", "18k", "22k"])
    fig.supxlabel("tokens per query", fontsize=9, y=0.02)

    axl.annotate("retrieval backends", xy=(0.03, 0.95), xycoords="axes fraction",
                 ha="left", fontsize=8, style="italic", color="#5b6472")
    axr.annotate("full context", xy=(0.5, 0.05), xycoords="axes fraction",
                 ha="center", fontsize=8, style="italic", color="#5b6472")

    handles, names = axl.get_legend_handles_labels()
    h2, n2 = axr.get_legend_handles_labels()
    seen = dict(zip(names, handles)) | dict(zip(n2, h2))
    axl.legend([seen[k] for k in sorted(seen)], sorted(seen), fontsize=7,
               loc="lower right", frameon=True, framealpha=0.95)

    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=None, help="glob patterns")
    ap.add_argument("--out", default=str(RESULTS_DIR / "report"))
    args = ap.parse_args()

    df = collect(args.runs)
    if df.empty:
        print("no runs found")
        return

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "summary.csv", index=False)

    show = [c for c in COLUMNS if c in df.columns]
    table = df[show].copy()
    for c in table.columns:
        if table[c].dtype.kind == "f":
            table[c] = table[c].round(4)
    (out / "summary.md").write_text(table.to_markdown(index=False), encoding="utf-8")
    if {"tokens_per_query", "f1"} <= set(df.columns):
        pareto_plot(df, out / "pareto.png")

    print(table.to_string(index=False))
    print(f"\nwrote {out/'summary.csv'}, {out/'summary.md'}, {out/'pareto.png'}")


if __name__ == "__main__":
    main()
