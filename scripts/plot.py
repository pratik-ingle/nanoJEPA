"""The figure: Grid9 planning success by level, Small JEPA (this repo's model) beside CleanJepa's published models.

    python scripts/plot.py [results]

Reads <results>/summary.json (scripts/make_table.py) for Small JEPA: the mean over training seeds, with a
whisker of one sample standard deviation each way. The other rows are CleanJepa's published numbers, one seed
each, from results/cleanjepa_published.json (which names their source).
One panel per level and one for the six-level mean; Small JEPA's row is in colour, every other row in grey.
Writes <results>/grid9_{light,dark}.{png,svg}.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import BoxStyle, FancyBboxPatch  # noqa: E402

PUBLISHED = Path(__file__).resolve().parents[1] / "results" / "cleanjepa_published.json"
LEVELS = ("l0", "l1", "l2", "l3", "l4", "l5")
NAMES = {"l0": "Empty", "l1": "Maze", "l2": "Distractor", "l3": "Push", "l4": "Stochastic", "l5": "Wind"}
THEMES = {
    "light": {"surface": "#ffffff", "ink": "#191919", "ink2": "#666666", "grid": "#e7e7e7", "base": "#c2c2c2",
              "band": "#eef1f6", "ours": "#f47230", "other": "#b9b9b9"},
    "dark": {"surface": "#191919", "ink": "#efefef", "ink2": "#9c9c9c", "grid": "#303030", "base": "#474747",
             "band": "#2a2d33", "ours": "#e76624", "other": "#6e6e6e"},
}
OURS = "Small JEPA"
BAR, PITCH, OURS_GAP, ROUND = 0.150, 0.228, 0.075, 0.042          # inches
XMAX = 124.0                                                       # room right of 100 for the value labels
FIG_W, FIG_H = 12.0, 7.5
LEFT, RIGHT, TOP, BOTTOM, WGAP, HGAP = 1.42, 0.22, 1.42, 0.42, 0.26, 0.86   # inches


def rows_for(summary: dict, published: dict) -> list[dict]:
    """Small JEPA's row, CleanJepa's models in its figure's order, random moves; each with a value per level and a six-level mean."""
    rows = [{"name": OURS, "ours": True, "value": {lv: summary["levels"][lv]["mean"] for lv in LEVELS},
             "sd": {**{lv: summary["levels"][lv]["sd"] for lv in LEVELS}, "six": summary["six_level_mean"]["sd"]}}]
    for name, v in published["models"].items():
        rows.append({"name": name, "ours": False, "value": {lv: float(v[lv]) for lv in LEVELS}})
    rows.append({"name": "Random moves", "ours": False, "value": {lv: float(published["random"][lv]) for lv in LEVELS}})
    for r in rows:
        r["value"]["six"] = summary["six_level_mean"]["mean"] if r["ours"] else statistics.mean(r["value"][lv] for lv in LEVELS)
    return rows


def draw(summary: dict, published: dict, theme: str, out: Path) -> None:
    t = THEMES[theme]
    rows = rows_for(summary, published)
    n_seeds = len(summary["seeds"])
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
                         "svg.fonttype": "none"})
    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor=t["surface"])
    fig.text(LEFT / FIG_W - 0.098, 1 - 0.36 / FIG_H, "Grid9: planning success by level", color=t["ink"], fontsize=15,
             fontweight="bold", va="center")
    fig.text(LEFT / FIG_W - 0.098, 1 - 0.72 / FIG_H,
             f"Success in % of the 50 test tasks per level. {OURS}: a small CNN + MLP world model with SIGReg, mean of {n_seeds} training "
             "seeds (whisker: ± 1 standard deviation).", color=t["ink2"], fontsize=9, va="center")
    fig.text(LEFT / FIG_W - 0.098, 1 - 0.93 / FIG_H, "Every other row: CleanJepa's published numbers, 1 seed each.",
             color=t["ink2"], fontsize=9, va="center")

    pw = (FIG_W - LEFT - RIGHT - 3 * WGAP) / 4
    ph = (FIG_H - TOP - BOTTOM - HGAP) / 2
    height = len(rows) * PITCH + OURS_GAP                          # of the rows, in inches
    x_per_in = XMAX / pw
    panels = [*LEVELS, "six"]
    for i, key in enumerate(panels):
        r_, c_ = divmod(i, 4)
        ax = fig.add_axes([(LEFT + c_ * (pw + WGAP)) / FIG_W, (BOTTOM + (1 - r_) * (ph + HGAP)) / FIG_H, pw / FIG_W, ph / FIG_H])
        ax.set_facecolor(t["surface"])
        ax.set_xlim(0, XMAX)
        ax.set_ylim(ph, 0)                                         # y in inches from the top, so every panel has the same rows
        for x in (25, 50, 75, 100):
            ax.axvline(x, color=t["grid"], lw=0.8, zorder=0)
        ax.axvline(0, color=t["base"], lw=1.0, zorder=3)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_yticks([])
        ax.set_xticks([0, 50, 100])
        ax.tick_params(axis="x", length=0, labelsize=7.5, labelcolor=t["ink2"], pad=3)
        title = "Six-level mean" if key == "six" else f"{key.upper()}  {NAMES[key]}"
        ax.text(0, -0.10, title, color=t["ink"], fontsize=11, fontweight="bold", va="bottom", transform=ax.transData)
        top = (ph - height) / 2
        ax.add_patch(FancyBboxPatch((0, top - 0.035), XMAX, PITCH + 0.07, boxstyle=BoxStyle.Round(pad=0, rounding_size=1.5 * ROUND * x_per_in),
                                    mutation_aspect=1 / x_per_in, facecolor=t["band"], edgecolor="none", zorder=-1, clip_on=False))
        for j, row in enumerate(rows):
            y = top + j * PITCH + (OURS_GAP if j else 0.0) + PITCH / 2
            v = row["value"][key]
            ours = row["ours"]
            # rounded at the data end, square at the baseline: the box starts left of 0 and the axes clip it
            ax.add_patch(FancyBboxPatch((-2 * ROUND * x_per_in, y - BAR / 2), v + 2 * ROUND * x_per_in, BAR,
                                        boxstyle=BoxStyle.Round(pad=0, rounding_size=ROUND * x_per_in), mutation_aspect=1 / x_per_in,
                                        facecolor=t["ours"] if ours else t["other"], edgecolor="none", zorder=2, clip_on=True))
            end = v
            if ours:
                sd = row["sd"][key]
                ax.plot([v - sd, v + sd], [y, y], color=t["ink"], lw=1.0, solid_capstyle="butt", zorder=4)
                end = v + sd
            decimals = 1 if (ours or key == "six") else 0
            ax.text(end + 2.2, y, f"{v:.{decimals}f}", ha="left", va="center_baseline", fontsize=8.2 if ours else 7.4,
                    color=t["ink"] if ours else t["ink2"], fontweight="bold" if ours else "normal", zorder=5)
            if c_ == 0:                                             # the row names, once for each row of panels
                ax.text(-0.09 * x_per_in, y, row["name"], ha="right", va="center_baseline", fontsize=8.6 if ours else 8.2,
                        color=t["ink"] if ours else t["ink2"], fontweight="bold" if ours else "normal", clip_on=False)

    # the key, in the empty eighth cell
    kx, ky = (LEFT + 3 * (pw + WGAP) + 0.10) / FIG_W, (BOTTOM + ph - 0.35) / FIG_H
    for k, (colour, lines, bold) in enumerate([
            (t["ours"], [OURS, "CNN + MLP world model with SIGReg,", "4.0M parameters"], True),
            (t["other"], ["Published by CleanJepa,", "1 seed each, and random moves"], False)]):
        y0 = ky - k * 0.62 / FIG_H
        fig.patches.append(FancyBboxPatch((kx, y0 - 0.008), 0.011, 0.011 * FIG_W / FIG_H, boxstyle=BoxStyle.Round(pad=0, rounding_size=0.003),
                                          mutation_aspect=FIG_W / FIG_H, transform=fig.transFigure, facecolor=colour, edgecolor="none"))
        for m, line in enumerate(lines):
            fig.text(kx + 0.017, y0 - m * 0.19 / FIG_H, line, color=t["ink"] if bold else t["ink2"], fontsize=8.6, va="center",
                     fontweight="bold" if bold and m == 0 else "normal")
    for ext in ("png", "svg"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200, facecolor=t["surface"])
    plt.close(fig)


def main(folder: str = "results") -> int:
    folder = Path(folder)
    summary = json.loads((folder / "summary.json").read_text())
    published = json.loads(PUBLISHED.read_text())
    for theme in THEMES:
        draw(summary, published, theme, folder / f"grid9_{theme}")
        print(folder / f"grid9_{theme}.png")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
