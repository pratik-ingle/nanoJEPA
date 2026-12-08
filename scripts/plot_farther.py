"""The farther-goals figure: success against goal distance, on each Grid9 level and on Push-T.

    python scripts/plot_farther.py

Reads results_long_goals/summary.json (scripts/long_goals_table.py: only the tasks as far as asked count),
results_long_goals_baselines/summary.json (scripts/long_goals_compare.py: our LeWM and LpWM reruns on the same tasks),
results_pusht/summary.json (scripts/pusht_table.py) and results_pusht/published.json (the LeWM paper's Push-T numbers at
25-step goals). NanoJEPA: mean over training seeds, whisker ± 1 sample standard deviation. Grid9's x axis is the counted
tasks' mean exact distance from start to goal (moves; L3: the block's cells); grey: random moves on the same tasks.
Writes results/farther_goals_{light,dark}.{png,svg}.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LEVELS = ("l0", "l1", "l2", "l3", "l4", "l5")
NAMES = {"l0": "Empty", "l1": "Maze", "l2": "Distractor", "l3": "Push", "l4": "Stochastic", "l5": "Wind"}
THEMES = {
    "light": {"surface": "#ffffff", "ink": "#191919", "ink2": "#666666", "grid": "#e7e7e7", "base": "#c2c2c2",
              "ours": "#2d5bff", "other": "#a3a3a3", "band": "#eef2ff", "LeWM": "#008a17", "LpWM": "#ee7fac"},
    "dark": {"surface": "#191919", "ink": "#efefef", "ink2": "#9c9c9c", "grid": "#303030", "base": "#474747",
             "ours": "#6a8bff", "other": "#7a7a7a", "band": "#262b3d", "LeWM": "#0aac23", "LpWM": "#e24d8b"},
}


def style(ax, t, xmax, xlabel, ylabels):
    ax.set_facecolor(t["surface"])
    ax.set_ylim(-4, 108)
    ax.set_xlim(0, xmax)
    for y in (0, 25, 50, 75, 100):
        ax.axhline(y, color=t["base"] if y == 0 else t["grid"], lw=1.0 if y == 0 else 0.7, zorder=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="both", length=0, labelsize=7.5, labelcolor=t["ink2"], pad=3)
    if not ylabels:
        ax.set_yticklabels([])
    ax.set_xlabel(xlabel, fontsize=7.5, color=t["ink2"], labelpad=3)


def series(ax, t, xs, ys, sds, colour, bold, dashed=False, label_above=True, left=False, label_last=True):
    ax.plot(xs, ys, color=colour, lw=2.0, ls=(0, (3, 2)) if dashed else "-", zorder=3, solid_capstyle="round")
    ax.scatter(xs, ys, s=34 if bold else 20, color=colour, edgecolor=t["surface"], lw=1.6, zorder=4)
    for k, (x, y, sd) in enumerate(zip(xs, ys, sds)):
        if k == len(xs) - 1 and not label_last:
            if sd:
                ax.plot([x, x], [y - sd, y + sd], color=colour, lw=1.0, zorder=3)
            continue
        if sd:
            ax.plot([x, x], [y - sd, y + sd], color=colour, lw=1.0, zorder=3)
        if left:
            ax.text(x + 3.0, y + 1.5, f"{y:.1f}", ha="left", va="bottom", fontsize=7.4, color=t["ink"], fontweight="bold", zorder=5)
            continue
        ax.text(x, y + (sd or 0) + 3.2 if label_above else y - (sd or 0) - 3.2, f"{y:.1f}" if bold else f"{y:.0f}",
                ha="center", va="bottom" if label_above else "top", fontsize=7.4 if bold else 6.6,
                color=t["ink"] if bold else t["ink2"], fontweight="bold" if bold else "normal", zorder=5)


def draw(theme: str) -> None:
    t = THEMES[theme]
    lg = json.loads((ROOT / "results_long_goals" / "summary.json").read_text())
    base = json.loads((ROOT / "results_long_goals_baselines" / "summary.json").read_text())
    pt = json.loads((ROOT / "results_pusht" / "summary.json").read_text())
    pub = json.loads((ROOT / "results_pusht" / "published.json").read_text())
    walks = sorted(lg, key=lambda k: lg[k]["walk"])
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
                         "svg.fonttype": "none"})
    fig = plt.figure(figsize=(12.0, 6.6), facecolor=t["surface"])
    fig.text(0.045, 0.955, "NanoJEPA with farther goals", color=t["ink"], fontsize=15, fontweight="bold", va="center")
    six = " → ".join(f"{lg[k]['six_level_mean']['mean']:.1f}" for k in walks)
    fig.text(0.045, 0.912, "Success in % of the tasks, mean of 3 training seeds (whisker: NanoJEPA ± 1 standard deviation). Grid9: goals 12, 24 "
             "and 48 random moves away; LeWM and LpWM are our reruns, on the same tasks.", color=t["ink2"], fontsize=8.8, va="center")
    fig.text(0.045, 0.878, "Push-T: goals 25, 50 and 100 steps ahead, budget twice the distance (hollow: budget 125). Grey diamonds: "
             "published, the LeWM paper's numbers at 25 steps.", color=t["ink2"], fontsize=8.8, va="center")
    gs = fig.add_gridspec(2, 4, left=0.05, right=0.985, top=0.79, bottom=0.10, wspace=0.16, hspace=0.42, width_ratios=[1, 1, 1, 1.35])
    for i, lv in enumerate(LEVELS):
        ax = fig.add_subplot(gs[i // 3, i % 3])
        xs = [lg[k]["levels"][lv]["goal_distance"] for k in walks]
        style(ax, t, 15, "moves to the goal" if lv != "l3" else "block's cells to the goal", i % 3 == 0)
        ax.set_xticks([0, 5, 10, 15])
        if lv == "l3":
            ax.set_xlim(0, 8)
            ax.set_xticks([0, 2, 4, 6, 8])
        series(ax, t, xs, [lg[k]["levels"][lv]["random"] for k in walks], [0, 0, 0], t["other"], False, dashed=True, label_above=False)
        for name, key in (("LeWM", "LeWM (rerun)"), ("LpWM", "LpWM (rerun)")):
            ys = [base[key][k]["levels"][lv]["mean"] for k in walks]
            ax.plot(xs, ys, color=t[name], lw=1.4, zorder=2, alpha=0.95)
            ax.scatter(xs, ys, s=12, color=t[name], edgecolor=t["surface"], lw=0.8, zorder=2)
        series(ax, t, xs, [lg[k]["levels"][lv]["mean"] for k in walks], [lg[k]["levels"][lv]["sd"] for k in walks], t["ours"], True)
        ax.set_title(f"{lv.upper()}  {NAMES[lv]}", loc="left", fontsize=10.5, fontweight="bold", color=t["ink"], pad=6)
    ax = fig.add_subplot(gs[:, 3])
    style(ax, t, 112, "environment steps to the goal", True)
    ax.set_xlim(-22, 112)
    ax.add_patch(FancyBboxPatch((15, -4), 20, 112, boxstyle="round,pad=0,rounding_size=2", mutation_aspect=1.0,
                                facecolor=t["band"], edgecolor="none", zorder=-1))
    offs = sorted((r for r in pt.values() if r["budget"] == 2 * r["goal_offset"]), key=lambda r: r["goal_offset"])
    p25 = pub["goal25"]
    for name, v in p25["models"].items():
        ax.scatter([p25["goal_offset"]], [v["mean"]], s=22, marker="D", color=t["other"], edgecolor=t["surface"], lw=1.0, zorder=4)
        ax.text(p25["goal_offset"] - 3.0, v["mean"], f"{name} {v['mean']:.0f}", fontsize=6.8, color=t["ink2"], va="center", ha="right",
                zorder=5)
    # 100-step goals with a tighter, 125-step budget (hollow)
    tight = pt.get("goal100_budget125")
    if tight:
        ax.scatter([100], [tight["mean"]], s=30, facecolor=t["surface"], edgecolor=t["ours"], lw=1.6, zorder=5)
        line100 = next(r for r in offs if r["goal_offset"] == 100)
        x0, y0 = 58, 96
        ax.text(x0, y0, "At 100 steps:", fontsize=7.2, color=t["ink"], fontweight="bold", va="center", zorder=5)
        ax.scatter([x0 + 2], [y0 - 7], s=26, color=t["ours"], edgecolor=t["surface"], lw=1.2, zorder=5)
        ax.text(x0 + 6, y0 - 7, f"NanoJEPA {line100['mean']:.1f}, budget 200", fontsize=6.9, color=t["ink"], va="center", zorder=5,
                bbox=dict(facecolor=t["surface"], edgecolor="none", pad=1.0))
        ax.scatter([x0 + 2], [y0 - 14], s=26, facecolor=t["surface"], edgecolor=t["ours"], lw=1.5, zorder=5)
        ax.text(x0 + 6, y0 - 14, f"NanoJEPA {tight['mean']:.1f}, budget 125", fontsize=6.9, color=t["ink"], va="center", zorder=5,
                bbox=dict(facecolor=t["surface"], edgecolor="none", pad=1.0))
    series(ax, t, [r["goal_offset"] for r in offs], [r["mean"] for r in offs], [r["sd"] for r in offs], t["ours"], True, left=True,
           label_last=tight is None)
    ax.set_xticks([25, 50, 100])
    ax.set_title("Push-T", loc="left", fontsize=10.5, fontweight="bold", color=t["ink"], pad=6)
    ax.text(25, 103, "standard goals", ha="center", fontsize=6.8, color=t["ink2"])
    # key
    y = 0.035
    fig.lines.append(plt.Line2D([0.045, 0.07], [y, y], transform=fig.transFigure, color=t["ours"], lw=2.0))
    fig.text(0.076, y, "NanoJEPA", fontsize=8.4, color=t["ink"], fontweight="bold", va="center")
    x = 0.135
    for colour, label, dashed in ((t["LeWM"], "LeWM, rerun", False), (t["LpWM"], "LpWM, rerun", False), (t["other"], "random moves", True)):
        fig.lines.append(plt.Line2D([x, x + 0.022], [y, y], transform=fig.transFigure, color=colour, lw=1.6 if not dashed else 2.0,
                                    ls=(0, (3, 2)) if dashed else "-"))
        txt = fig.text(x + 0.027, y, label, fontsize=8.4, color=t["ink2"], va="center")
        fig.canvas.draw()
        x = txt.get_window_extent().x1 / fig.bbox.width + 0.02
    fig.lines.append(plt.Line2D([x + 0.005], [y], transform=fig.transFigure, marker="D", ms=5, color=t["other"], lw=0))
    fig.text(x + 0.015, y, "published Push-T numbers (LeWM paper, 25-step goals)", fontsize=8.4, color=t["ink2"],
             va="center")
    out = ROOT / "results" / f"farther_goals_{theme}"
    for ext in ("png", "svg"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200, facecolor=t["surface"])
    plt.close(fig)
    print(out.with_suffix(".png"))


if __name__ == "__main__":
    for th in THEMES:
        draw(th)
