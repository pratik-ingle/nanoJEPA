"""A second figure: Grid9 planning success by level as columns, beside the three models of CleanJepa's first figure.

    python scripts/plot_columns.py [results]

Reads <results>/summary.json (scripts/make_table.py) for Small JEPA: the mean over training seeds, with a whisker of
one sample standard deviation each way. The other columns are LeWM, LpWM, DINO-WM and random moves from
results/cleanjepa_published.json, one seed each: the models CleanJepa's results figure showed until 2026-12-06. The
five models it added that day are in scripts/plot.py's figure and in results/comparison.md.
Writes <results>/grid9_columns_{light,dark}.{png,svg}; `--theme light --accent '#2d5bff' --out FILE` writes one PNG.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import BoxStyle, FancyBboxPatch  # noqa: E402

PUBLISHED = Path(__file__).resolve().parents[1] / "results" / "cleanjepa_published.json"
LEVELS = ("l0", "l1", "l2", "l3", "l4", "l5")
NAMES = {"l0": "Empty", "l1": "Maze", "l2": "Distractor", "l3": "Push", "l4": "Stochastic", "l5": "Wind"}
SHOWN = ("LeWM", "LpWM", "DINO-WM")
THEMES = {
    "light": {"surface": "#ffffff", "ink": "#191919", "ink2": "#666666", "grid": "#e7e7e7", "base": "#c2c2c2", "band": "#eef2ff",
              "ours": "#2d5bff", "LeWM": "#00b894", "LpWM": "#f2a600", "DINO-WM": "#ee7fac", "random": "#b9b9b9"},
    "dark": {"surface": "#191919", "ink": "#efefef", "ink2": "#9c9c9c", "grid": "#303030", "base": "#474747", "band": "#262b3d",
             "ours": "#6a8bff", "LeWM": "#00a888", "LpWM": "#d28e05", "DINO-WM": "#e24d8b", "random": "#6e6e6e"},
}
OURS_LABEL = "Small JEPA: CNN + MLP world model with SIGReg, 4.0M parameters"
BAR, GAP, ROUND, GROUP_GAP, BAND_PAD = 0.25, 0.021, 0.042, 0.17, 0.075      # inches
YMAX = 126.0


def draw(summary: dict, published: dict, t: dict, out_png: Path, svg: bool = True) -> None:
    n_seeds = len(summary["seeds"])
    bars = [{"label": OURS_LABEL, "short": "Small JEPA", "colour": t["ours"], "ours": True,
             "mean": {lv: summary["levels"][lv]["mean"] for lv in LEVELS}, "sd": {lv: summary["levels"][lv]["sd"] for lv in LEVELS},
             "six": summary["six_level_mean"]["mean"]}]
    for name in SHOWN:
        v = published["models"][name]
        bars.append({"label": f"{name}, published", "short": name, "colour": t[name], "ours": False,
                     "mean": {lv: float(v[lv]) for lv in LEVELS}, "six": statistics.mean(v[lv] for lv in LEVELS)})
    r = published["random"]
    bars.append({"label": "Random moves", "short": "Random moves", "colour": t["random"], "ours": False,
                 "mean": {lv: float(r[lv]) for lv in LEVELS}, "six": statistics.mean(r[lv] for lv in LEVELS)})

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
                         "svg.fonttype": "none"})
    fig = plt.figure(figsize=(11.6, 6.8), facecolor=t["surface"])
    gs = fig.add_gridspec(2, 3, left=0.055, right=0.985, top=0.795, bottom=0.115, wspace=0.10, hspace=0.34)
    fig.text(0.055, 0.955, "Grid9: planning success by level", color=t["ink"], fontsize=15, fontweight="bold", va="center")
    fig.text(0.055, 0.915, f"Success in % of the 50 test tasks per level. Small JEPA: mean of {n_seeds} training seeds "
             "(whisker: ± 1 standard deviation); the published bars are CleanJepa's, 1 seed each.", color=t["ink2"], fontsize=9, va="center")
    x = 0.055
    for b in bars:                                   # the legend: one row, a swatch and a name
        fig.patches.append(FancyBboxPatch((x, 0.862), 0.011, 0.018, boxstyle=BoxStyle.Round(pad=0, rounding_size=0.003),
                                          mutation_aspect=11.6 / 6.8, transform=fig.transFigure, facecolor=b["colour"], edgecolor="none"))
        txt = fig.text(x + 0.016, 0.871, b["label"], color=t["ink"] if b["ours"] else t["ink2"], fontsize=9, va="center",
                       fontweight="bold" if b["ours"] else "normal")
        fig.canvas.draw()
        x = txt.get_window_extent().x1 / fig.bbox.width + 0.020

    group = len(bars) * BAR + (len(bars) - 1) * GAP + (GROUP_GAP - GAP)
    for i, lv in enumerate(LEVELS):
        ax = fig.add_subplot(gs[i // 3, i % 3])
        ax.set_facecolor(t["surface"])
        w_in = ax.get_position().width * fig.get_figwidth()
        y_per_in = YMAX / (ax.get_position().height * fig.get_figheight())
        ax.set_xlim(0, w_in)                         # x in inches, so widths and gaps are the same in every panel
        ax.set_ylim(0, YMAX)
        for y in (25, 50, 75, 100):
            ax.axhline(y, color=t["grid"], lw=0.8, zorder=0)
        ax.axhline(0, color=t["base"], lw=1.0, zorder=3)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.tick_params(axis="y", length=0, labelsize=8, labelcolor=t["ink2"], pad=4)
        if i % 3:
            ax.set_yticklabels([])
        ax.text(0, 1.045, lv.upper(), transform=ax.transAxes, color=t["ink"], fontsize=11, fontweight="bold", va="bottom")
        ax.text(0.085, 1.045, NAMES[lv], transform=ax.transAxes, color=t["ink"], fontsize=11, va="bottom")
        x0 = (w_in - group) / 2
        ax.add_patch(FancyBboxPatch((x0 - BAND_PAD, -3 * ROUND * y_per_in), BAR + 2 * BAND_PAD, YMAX - 2 + 3 * ROUND * y_per_in,
                                    boxstyle=BoxStyle.Round(pad=0, rounding_size=1.5 * ROUND), mutation_aspect=y_per_in,
                                    facecolor=t["band"], edgecolor="none", zorder=-1, clip_on=True))
        ax.text(x0 + BAR / 2, YMAX - 8.5, "Ours", ha="center", va="center", fontsize=8.2, fontweight="bold", color=t["ink"], zorder=5)
        ax.text((x0 + BAR + GROUP_GAP + x0 + group) / 2, YMAX - 8.5, "CleanJepa, published", ha="center", va="center", fontsize=7.8,
                color=t["ink2"], zorder=5)
        for j, b in enumerate(bars):
            v = b["mean"][lv]
            left = x0 + j * (BAR + GAP) + ((GROUP_GAP - GAP) if j else 0.0)
            # rounded at the top, square at the baseline: the box reaches below 0 and the axes clip it
            ax.add_patch(FancyBboxPatch((left, -2 * ROUND * y_per_in), BAR, v + 2 * ROUND * y_per_in,
                                        boxstyle=BoxStyle.Round(pad=0, rounding_size=ROUND), mutation_aspect=y_per_in,
                                        facecolor=b["colour"], edgecolor="none", zorder=2, clip_on=True))
            top = v
            if b["ours"]:
                ax.plot([left + BAR / 2] * 2, [v - b["sd"][lv], v + b["sd"][lv]], color=t["ink"], lw=1.0, solid_capstyle="butt", zorder=4)
                top = v + b["sd"][lv]
            ax.text(left + BAR / 2, top + 1.8, f"{v:.1f}" if b["ours"] else f"{v:.0f}", ha="center", va="bottom",
                    fontsize=8.0 if b["ours"] else 7.0, color=t["ink"] if b["ours"] else t["ink2"],
                    fontweight="bold" if b["ours"] else "normal", zorder=5)
    six = " · ".join(f"{b['short']} {b['six']:.1f}" for b in bars)
    fig.text(0.055, 0.058, f"Six-level mean:  {six}", color=t["ink"], fontsize=8.6, va="center")
    fig.text(0.055, 0.028, "The five models CleanJepa added on 2026-12-06 (VICReg WM, Token WM, SADL, INTACT with CEM and with "
             "its direct planner) are in the repository's main figure and table.", color=t["ink2"], fontsize=7.8, va="center")
    fig.savefig(out_png, dpi=200, facecolor=t["surface"])
    if svg:
        fig.savefig(out_png.with_suffix(".svg"), facecolor=t["surface"])
    plt.close(fig)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results", nargs="?", default="results")
    p.add_argument("--theme", choices=sorted(THEMES), default=None, help="one theme only (with --out)")
    p.add_argument("--accent", default=None, help="Small JEPA's colour, e.g. a site's own accent")
    p.add_argument("--out", default=None, help="a single PNG to write (with --theme)")
    a = p.parse_args()
    folder = Path(a.results)
    summary = json.loads((folder / "summary.json").read_text())
    published = json.loads(PUBLISHED.read_text())
    for theme in ([a.theme] if a.theme else THEMES):
        t = dict(THEMES[theme])
        if a.accent:
            t["ours"] = a.accent
        out = Path(a.out) if a.out else folder / f"grid9_columns_{theme}.png"
        draw(summary, published, t, out, svg=not a.out)
        print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
