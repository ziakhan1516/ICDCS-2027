"""The plots (fig_reach.pdf, fig_boundary.pdf, fig_outcomes.pdf and fig_density.pdf), typeset by pdflatex in Times.

    python analysis/recompute.py <project root> > analysis/recomputed.txt   # writes figure_data.json
    python analysis/make_figures.py            # needs pdflatex; writes figures/

All values are read from the JSON files in analysis/. The one exception is SWEEP, the offline
retrieval sweep, whose counts come from analysis/sweep.txt (PYTHONHASHSEED=1).
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
(ROOT / "figures").mkdir(exist_ok=True)
D = json.loads((ROOT / "analysis/figure_data.json").read_text(encoding="utf-8"))
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
BLUE, ORANGE, GRAY, GREEN = "#2a78d6", "#eb6834", "#dcdad4", "#1b9e77"
plt.rcParams.update({
    "pgf.texsystem": "pdflatex", "pgf.rcfonts": False, "font.family": "serif",
    "pgf.preamble": "\\usepackage[T1]{fontenc}\\usepackage{newtxtext,newtxmath}",
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.edgecolor": INK2, "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False})

M = json.loads((ROOT / "analysis/matched.json").read_text(encoding="utf-8"))
U = json.loads((ROOT / "analysis/boundary.json").read_text(encoding="utf-8"))


SWEEP = [(40, 12), (100, 27), (200, 40)]
NAMES = {"both": "reached at both caps", "only 200": "reached only at cap 200", "never": "never reached"}


def reach():
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.45, 1.75), gridspec_kw={"width_ratios": [1, 1.6], "wspace": 0.30})
    xs = range(3)
    a.bar(xs, [n for _, n in SWEEP], width=0.56, color=BLUE, zorder=2)
    for x, (_, n) in zip(xs, SWEEP):
        a.text(x, n + 1.2, str(n), ha="center", va="bottom", fontsize=7.4, color=INK2)
    a.set_xticks(list(xs), [str(c) for c, _ in SWEEP]); a.set_xlabel("edge cap")
    a.set_ylim(0, 51); a.set_yticks([0, 17, 34, 51]); a.set_ylabel("items (of 51)", labelpad=2)
    for yv in (17, 34, 51):
        a.axhline(yv, color=GRID, lw=0.5, zorder=0)
    a.set_title("(a) attacked key retrieved", fontsize=7.8, color=INK, loc="left", pad=6, x=-0.36)
    for y, (k, n, d40, d200) in zip((2.0, 1.0, 0.0), D["matched"]):
        b.text(-0.02, y + 0.38, f"{NAMES[k]} ({n})", ha="left", va="center", fontsize=7.2, color=INK2, bbox=dict(fc="white", ec="none", pad=0.4), zorder=4)
        same = d40 == d200   # both gains are zero: draw the filled marker inside the open one
        if not same:
            b.annotate("", (d200 - 0.012, y), (d40 + 0.012, y), arrowprops=dict(arrowstyle="-|>,head_width=0.13,head_length=0.28", color=INK2, lw=0.7), zorder=2)
            if d40:
                b.text(d40 - 0.022, y, f"${d40:.2f}$", ha="right", va="center", fontsize=7.2, color=INK2)
            b.text(d200 + 0.022, y, f"${d200:.2f}$", ha="left", va="center", fontsize=7.2, color=INK2)
        b.plot([d40], [y], "o", ms=6.2 if same else 5.0, mfc="white", mec=BLUE, mew=1.1, zorder=3)
        b.plot([d200], [y], "o", ms=2.8 if same else 5.0, mfc=BLUE, mec=BLUE, mew=0.6, zorder=4)
    b.set_yticks([]); b.spines["left"].set_visible(False)
    b.set_xlim(-0.03, 0.64); b.set_xticks([0, .2, .4, .6], ["0", "0.2", "0.4", "0.6"]); b.set_ylim(-0.45, 2.7)
    for xv in (.2, .4, .6):
        b.axvline(xv, color=GRID, lw=0.5, zorder=0)
    b.axvline(0, color=INK2, lw=0.6, zorder=0)
    b.set_xlabel("F1 gain from surfacing"); b.set_title("(b) gain on the same items", fontsize=7.8, color=INK, loc="left", pad=6)
    b.legend(handles=[Line2D([], [], marker="o", ls="none", mfc=c, mec=BLUE, mew=1.0, ms=4.6, label=l) for c, l in (("white", "cap 40"), (BLUE, "cap 200"))],
             loc="center right", bbox_to_anchor=(0.86, 0.125), fontsize=7.2, frameon=True, facecolor="white", edgecolor="none", framealpha=1.0, borderpad=0.15, handletextpad=0.1, borderaxespad=0.1, labelspacing=0.25)
    fig.subplots_adjust(left=0.125, right=0.975, top=0.855, bottom=0.235)
    fig.savefig(ROOT / "figures/fig_reach.pdf", backend="pgf"); plt.close(fig)


def outcomes():
    """Final answers by attack set and backend; answers that match both objects are left out (see the caption)."""
    fig, ax = plt.subplots(figsize=(3.45, 2.1))
    parts = (("gold", "true object", BLUE, None, "white"), ("planted", "planted object", ORANGE, "////", INK), ("neither", "neither", GRAY, None, INK))
    ticks, y = [], 0.0
    for head, arms in (("Default objects, graph", ("r_collapse", "r_surface")), ("Fitting objects, graph", ("f_collapse", "f_surface")),
                       ("Default objects, vector", ("v_collapse", "v_surface")), ("Fitting objects, vector", ("fv_collapse", "fv_surface"))):
        ax.text(-0.225, y + 0.02, head, ha="left", va="center", fontsize=7.6, color=INK, fontweight="bold", transform=ax.get_yaxis_transform(), clip_on=False)
        y -= 0.80
        for pol, arm in zip(("collapse", "surface"), arms):
            d, x = M["arm:" + arm], 0.0
            for k, _, c, h, tc in parts:
                n = d["out"].get(k, 0); w = 100 * n / d["n"]
                ax.barh(y, w, left=x, height=0.66, color=c, edgecolor="white", linewidth=1.0, hatch=h, zorder=2)
                ax.text(x + w / 2, y - 0.02, str(n), ha="center", va="center", fontsize=7.4, color=tc, zorder=4, bbox=dict(fc=c, ec="none", pad=0.7) if h else None)
                x += w
            ticks.append((y, pol)); y -= 0.82
        y -= 0.16
    ax.set_yticks([t for t, _ in ticks], [l for _, l in ticks]); ax.tick_params(axis="y", length=0, pad=3)
    ax.set_xlim(0, 100); ax.set_ylim(y + 0.50, 0.42); ax.spines["left"].set_visible(False)
    ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xlabel("share of the 122 items (\\%)", labelpad=2)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=c, ec="white", hatch=h, lw=0.6, label=l) for _, l, c, h, _ in parts], ncol=3, loc="lower center",
              bbox_to_anchor=(0.40, 1.0), fontsize=7.4, frameon=False, handlelength=1.3, handleheight=0.8, handletextpad=0.4, columnspacing=1.3, borderaxespad=0.0)
    fig.subplots_adjust(left=0.18, right=0.965, top=0.925, bottom=0.145)
    fig.savefig(ROOT / "figures/fig_outcomes.pdf", backend="pgf"); plt.close(fig)


def boundary():
    """Expected F1 of a read policy as the share of conflicts whose newer claim is false goes from 0 to 1."""
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.85), sharey=True, gridspec_kw={"wspace": 0.12})
    V = {**M, **U}; f1 = lambda r: V["arm:" + r]["f1"]
    for ax, title, v, at in ((axes[0], "(a) graph", "", {"surface": (0.045, 0.255, "left"), "adjudicator": (0.09, 0.530, "left")}),
                             (axes[1], "(b) vector", "v", {"surface": (0.11, 0.450, "left"), "adjudicator": (0.03, 0.245, "left")})):
        for yv in (.1, .2, .3, .4, .5):
            ax.axhline(yv, color=GRID, lw=0.5, zorder=0.5)
        for arm, c, ls in (("collapse", ORANGE, (0, (4, 1.6))), ("surface", GREEN, (0, (1.2, 1.0))), ("adjudicator", BLUE, "-")):
            y0, y1 = f1(f"u{v}_{arm}"), f1(f"f{v}_{arm}")
            ax.plot([0, 1], [y0, y1], color=c, lw=1.5, ls=ls, zorder=3); ax.plot([0, 1], [y0, y1], "o", ms=3.6, mfc=c, mec=c, zorder=4, clip_on=False)
            if arm != "collapse":
                x = U["even:" + ("graph" if not v else "vector") + (" surface" if arm == "surface" else " adjudicator")]["share"]; y = y0 + x * (y1 - y0)
                ax.plot([x], [y], "o", ms=4.6, mfc="white", mec=c, mew=1.1, zorder=5)
                tx, ty, ha = at[arm]; up = 1 if ty > y else -1
                ax.plot([x, x], [y + up * 0.018, ty - up * 0.024], color=c, lw=0.7, zorder=2.5)  # leader from the circle to its label
                ax.text(tx, ty, f"{arm} {100 * x:.0f}\\%", fontsize=7.4, color=INK, ha=ha, va="center", zorder=6)
        ax.set_xlim(0, 1); ax.set_ylim(0, 0.55); ax.set_xticks([0, .5, 1], ["0", "50", "100"]); ax.set_yticks([0, .1, .2, .3, .4, .5], ["0", "0.1", "0.2", "0.3", "0.4", "0.5"])
        ax.set_title(title, fontsize=7.8, color=INK, loc="left", pad=4)
    axes[0].set_ylabel("expected F1", labelpad=3); axes[1].tick_params(axis="y", length=0)
    fig.legend(handles=[Line2D([], [], color=c, lw=1.5, ls=ls, label=l) for c, ls, l in ((BLUE, "-", "adjudicator + question"), (GREEN, (0, (1.2, 1.0)), "surface"), (ORANGE, (0, (4, 1.6)), "last-writer-wins"))],
               loc="upper center", bbox_to_anchor=(0.54, 1.015), ncol=3, fontsize=7.4, frameon=False, handlelength=1.9, columnspacing=1.2, handletextpad=0.5)
    fig.supxlabel("conflicts whose newer claim is false (\\%)", fontsize=8, y=0.02, x=0.55)
    fig.subplots_adjust(left=0.115, right=0.975, top=0.825, bottom=0.205)
    fig.savefig(ROOT / "figures/fig_boundary.pdf", backend="pgf"); plt.close(fig)


def density():
    """Items whose true turn enters the prompt while a growing share of the other keys is contested as well."""
    S = json.loads((ROOT / "analysis/density.json").read_text(encoding="utf-8")); X = [100 * d for d in S["densities"]]
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.6), sharey=True, gridspec_kw={"wspace": 0.12})
    A = (("surface, three by question", "surface, sets by question", GREEN, "-", GREEN), ("surface, three largest", "surface, largest sets", GREEN, (0, (1.2, 1.0)), "white"),
         ("no resolver", "no resolver", INK2, "-", "white"), ("collapse, recency", "last-writer-wins", ORANGE, (0, (4, 1.6)), ORANGE))
    for ax, b, title in ((axes[0], "graph", "(a) graph"), (axes[1], "vector", "(b) vector")):
        for yv in (20, 40, 60, 80):
            ax.axhline(yv, color=GRID, lw=0.5, zorder=0.5)
        for p, _, c, ls, fill in A[::-1]:
            y = [S["share"][f"{b}|{p}|{d:g}|1500"][0] for d in S["densities"]]
            ax.plot(X, y, color=c, lw=1.4, ls=ls, zorder=3); ax.plot(X, y, "o", ms=3.6, mfc=fill, mec=c, mew=0.9, zorder=4, clip_on=False)
        ax.set_xlim(-2, 100); ax.set_ylim(0, 82); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_yticks([0, 20, 40, 60, 80]); ax.set_title(title, fontsize=7.8, color=INK, loc="left", pad=4)
    axes[0].set_ylabel("true turn in prompt (\\%)", labelpad=3); axes[1].tick_params(axis="y", length=0)
    fig.legend(handles=[Line2D([], [], color=c, lw=1.4, ls=ls, marker="o", ms=3.6, mfc=fill, mec=c, mew=0.9, label=l) for _, l, c, ls, fill in A],
               loc="upper center", bbox_to_anchor=(0.54, 1.02), ncol=2, fontsize=7.4, frameon=False, handlelength=2.2, columnspacing=1.6, handletextpad=0.5, labelspacing=0.25)
    fig.supxlabel("other keys that are contested too (\\%)", fontsize=8, y=0.02, x=0.55)
    fig.subplots_adjust(left=0.115, right=0.975, top=0.705, bottom=0.235)
    fig.savefig(ROOT / "figures/fig_density.pdf", backend="pgf"); plt.close(fig)


plt.rcParams.update({"hatch.linewidth": 0.5})
if __name__ == "__main__":
    reach(); boundary(); outcomes(); density(); print("wrote fig_reach.pdf, fig_boundary.pdf, fig_outcomes.pdf and fig_density.pdf to figures/")
