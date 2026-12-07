"""A second figure: Grid9 planning success by level as columns, beside every model CleanJepa publishes.

    python scripts/plot_columns.py [results]

Reads <results>/summary.json (scripts/make_table.py) for Small JEPA: the mean over training seeds, with a whisker of
one sample standard deviation each way. The other columns are the eight rows of
results/cleanjepa_published.json (seven models, INTACT scored with two planners) and random moves, one seed each.
The two INTACT columns share a colour; the one with its direct planner is hatched. The colours and their order pass
the colour-vision checks for adjacent bars in both themes.
Writes <results>/grid9_columns_{light,dark}.{png,svg}; `--theme light --accent '#2d5bff' --out FILE` writes one PNG.

Several Small JEPA settings side by side, e.g. 10 and 30 epochs at one SIGReg weight:

    python scripts/plot_columns.py results_weight00791 --ours "results_weight00791/10=10 epochs" \
        --ours "results_weight00791/30=30 epochs" --title "SIGReg weight 0.00791" --name grid9_columns_weight00791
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
THEMES = {
    "light": {"surface": "#ffffff", "ink": "#191919", "ink2": "#666666", "grid": "#e7e7e7", "base": "#c2c2c2", "band": "#eef2ff",
              "ours": "#2d5bff", "ours2": "#9db2ff", "LeWM": "#008a17", "LpWM": "#ee7fac", "DINO-WM": "#f2a600", "VICReg WM": "#00b894",
              "Token WM": "#f47230", "SADL": "#6a4ce2", "INTACT (CEM)": "#ec4647", "INTACT (direct)": "#ec4647", "random": "#b9b9b9"},
    "dark": {"surface": "#191919", "ink": "#efefef", "ink2": "#9c9c9c", "grid": "#303030", "base": "#474747", "band": "#262b3d",
             "ours": "#6a8bff", "ours2": "#3d55b0", "LeWM": "#0aac23", "LpWM": "#e24d8b", "DINO-WM": "#d28e05", "VICReg WM": "#00a888",
             "Token WM": "#e76624", "SADL": "#9887ef", "INTACT (CEM)": "#eb6263", "INTACT (direct)": "#eb6263", "random": "#6e6e6e"},
}
OURS_LABEL = "Small JEPA: CNN + MLP world model with SIGReg, 4.0M parameters"
BAR, GAP, ROUND, GROUP_GAP, BAND_PAD = 0.205, 0.016, 0.036, 0.12, 0.06      # inches
YMAX = 128.0
HATCHED = {"INTACT (direct)"}


def draw(ours: list[tuple[dict, str, str]], published: dict, t: dict, out_png: Path, svg: bool = True, title: str | None = None,
         note: str = "") -> None:
    """`ours`: (summary, legend label, short label) for each Small JEPA setting; the last one is drawn in the full accent."""
    n_seeds = len(ours[-1][0]["seeds"])
    colours = [t["ours2"]] * (len(ours) - 1) + [t["ours"]]
    bars = [{"label": label, "short": short, "colour": c, "ours": True,
             "mean": {lv: s["levels"][lv]["mean"] for lv in LEVELS}, "sd": {lv: s["levels"][lv]["sd"] for lv in LEVELS},
             "six": s["six_level_mean"]["mean"]} for (s, label, short), c in zip(ours, colours)]
    n_ours = len(bars)
    for name, v in published["models"].items():
        bars.append({"label": name, "short": name, "colour": t[name], "ours": False, "hatch": name in HATCHED,
                     "mean": {lv: float(v[lv]) for lv in LEVELS}, "six": statistics.mean(v[lv] for lv in LEVELS)})
    r = published["random"]
    bars.append({"label": "Random moves", "short": "Random moves", "colour": t["random"], "ours": False,
                 "mean": {lv: float(r[lv]) for lv in LEVELS}, "six": statistics.mean(r[lv] for lv in LEVELS)})

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
                         "svg.fonttype": "none"})
    fig = plt.figure(figsize=(11.6, 7.2), facecolor=t["surface"])
    gs = fig.add_gridspec(2, 3, left=0.055, right=0.985, top=0.765, bottom=0.125, wspace=0.10, hspace=0.32)
    fig.text(0.055, 0.958, "Grid9: planning success by level" + (f", {title}" if title else ""), color=t["ink"], fontsize=15,
             fontweight="bold", va="center")
    fig.text(0.055, 0.920, f"Success in % of the 50 test tasks per level. Small JEPA: mean of {n_seeds} training seeds "
             "(whisker: ± 1 standard deviation); the published bars are CleanJepa's, 1 seed each." + (f" {note}" if note else ""),
             color=t["ink2"], fontsize=9, va="center")
    rows = [bars[:n_ours], bars[n_ours:]]           # the legend: Small JEPA on its own row, then every other column
    for r_i, row in enumerate(rows):
        x, y = 0.055, 0.878 - r_i * 0.036
        for b in row:
            fig.patches.append(FancyBboxPatch((x, y - 0.009), 0.011, 0.018, boxstyle=BoxStyle.Round(pad=0, rounding_size=0.003),
                                              mutation_aspect=11.6 / 7.2, transform=fig.transFigure, facecolor=b["colour"],
                                              edgecolor=t["surface"] if b.get("hatch") else "none", lw=0,
                                              hatch="////" if b.get("hatch") else None))
            txt = fig.text(x + 0.016, y, b["label"], color=t["ink"] if b["ours"] else t["ink2"], fontsize=9, va="center",
                           fontweight="bold" if b["ours"] else "normal")
            fig.canvas.draw()
            x = txt.get_window_extent().x1 / fig.bbox.width + 0.018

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
        ours_w = n_ours * BAR + (n_ours - 1) * GAP
        ax.add_patch(FancyBboxPatch((x0 - BAND_PAD, -3 * ROUND * y_per_in), ours_w + 2 * BAND_PAD, YMAX - 2 + 3 * ROUND * y_per_in,
                                    boxstyle=BoxStyle.Round(pad=0, rounding_size=1.5 * ROUND), mutation_aspect=y_per_in,
                                    facecolor=t["band"], edgecolor="none", zorder=-1, clip_on=True))
        ax.text(x0 + ours_w / 2, YMAX - 8.5, "Ours", ha="center", va="center", fontsize=8.2, fontweight="bold", color=t["ink"], zorder=5)
        ax.text((x0 + ours_w + GROUP_GAP + x0 + group) / 2, YMAX - 8.5, "CleanJepa, published", ha="center", va="center", fontsize=7.8,
                color=t["ink2"], zorder=5)
        for j, b in enumerate(bars):
            v = b["mean"][lv]
            left = x0 + j * (BAR + GAP) + ((GROUP_GAP - GAP) if j >= n_ours else 0.0)
            # rounded at the top, square at the baseline: the box reaches below 0 and the axes clip it
            ax.add_patch(FancyBboxPatch((left, -2 * ROUND * y_per_in), BAR, v + 2 * ROUND * y_per_in,
                                        boxstyle=BoxStyle.Round(pad=0, rounding_size=ROUND), mutation_aspect=y_per_in,
                                        facecolor=b["colour"], edgecolor=t["surface"] if b.get("hatch") else "none", lw=0,
                                        hatch="////" if b.get("hatch") else None, zorder=2, clip_on=True))
            top = v
            if b["ours"]:
                ax.plot([left + BAR / 2] * 2, [v - b["sd"][lv], v + b["sd"][lv]], color=t["ink"], lw=1.0, solid_capstyle="butt", zorder=4)
                top = v + b["sd"][lv]
            ax.text(left + BAR / 2, top + 1.8, f"{v:.1f}" if b["ours"] else f"{v:.0f}", ha="center", va="bottom",
                    fontsize=(7.6 if n_ours == 1 else 6.5) if b["ours"] else 6.4, color=t["ink"] if b["ours"] else t["ink2"],
                    fontweight="bold" if b["ours"] else "normal", zorder=5)
    six = [f"{b['short']} {b['six']:.1f}" for b in bars]
    k = 4 + n_ours
    fig.text(0.055, 0.060, "Six-level mean:  " + " · ".join(six[:k]), color=t["ink"], fontsize=8.6, va="center")
    fig.text(0.055, 0.030, " · ".join(six[k:]), color=t["ink"], fontsize=8.6, va="center")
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
    p.add_argument("--ours", action="append", default=[], metavar="DIR=LABEL", help="a Small JEPA setting to show (repeatable)")
    p.add_argument("--title", default=None, help="added to the figure's title")
    p.add_argument("--note", default="", help="added to the subtitle, e.g. the GPU")
    p.add_argument("--name", default="grid9_columns", help="output file name, without theme and extension")
    a = p.parse_args()
    folder = Path(a.results)
    if a.ours:
        ours = []
        for spec in a.ours:
            d, label = spec.split("=", 1)
            ours.append((json.loads((Path(d) / "summary.json").read_text()), f"Small JEPA, {label}", f"Small JEPA {label}"))
    else:
        ours = [(json.loads((folder / "summary.json").read_text()), OURS_LABEL, "Small JEPA")]
    published = json.loads(PUBLISHED.read_text())
    for theme in ([a.theme] if a.theme else THEMES):
        t = dict(THEMES[theme])
        if a.accent:
            t["ours"] = a.accent
        out = Path(a.out) if a.out else folder / f"{a.name}_{theme}.png"
        draw(ours, published, t, out, svg=not a.out, title=a.title, note=a.note)
        print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
