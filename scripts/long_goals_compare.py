"""Farther goals, NanoJEPA beside CleanJepa's LeWM and LpWM recipes, on the same Grid9 tasks.

    python scripts/long_goals_compare.py > results_long_goals_baselines/table.md

NanoJEPA: results_long_goals/ (scripts/run_long_goals.py). LeWM and LpWM: results_long_goals_baselines/<method>/walk<N>/,
CleanJepa's own recipes/eval_plan.py with the same --walk, --min-dist and --budget, on our reruns of CleanJepa's recipes
(`train_wm.py --preset lewm` and `--preset lpwm`, 10 epochs, seeds 1-3, CleanJepa commit 2fe4e74, an A100; those runs
are not in this repo). As in scripts/long_goals_table.py, only the tasks as far as asked count (CleanJepa's sampler keeps
its last draw when no draw is far enough). Success in % of the counted tasks, mean ± sample standard deviation over
seeds; six-level: each seed's mean over the levels, then mean ± sd. Writes results_long_goals_baselines/summary.json.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
LEVELS = ("l0", "l1", "l2", "l3", "l4", "l5")
NAMES = {"l0": "L0 empty", "l1": "L1 maze", "l2": "L2 distractor", "l3": "L3 push", "l4": "L4 stochastic", "l5": "L5 wind"}
METHODS = {"NanoJEPA": ROOT / "results_long_goals", "LeWM (rerun)": ROOT / "results_long_goals_baselines" / "lewm",
           "LpWM (rerun)": ROOT / "results_long_goals_baselines" / "lpwm"}
WALKS = (12, 24, 48)


def far_mask(level: str, walk: int, min_dist: int) -> torch.Tensor:
    from cleanjepa.worlds import Grid9PlanningWorld
    world = Grid9PlanningWorld(level, 50, walk, min_dist, 0)
    return (world.start.target() - world.goal_cell).abs().sum(dim=1) >= min_dist


def main() -> int:
    summary = {}
    for name, folder in METHODS.items():
        summary[name] = {}
        for w in WALKS:
            per_seed, lvs = {1: [], 2: [], 3: []}, {}
            for lv in LEVELS:
                v = []
                for s in (1, 2, 3):
                    r = json.loads((folder / f"walk{w}" / f"{lv}_s{s}.json").read_text())
                    cfg = r["config"]
                    assert cfg["walk"] == w and cfg.get("level", cfg.get("model", {}).get("level")) == lv
                    mask = far_mask(lv, w, cfg["min_dist"])
                    x = 100 * torch.tensor(r["episode_successes"])[mask].float().mean().item()
                    v.append(x)
                    per_seed[s].append(x)
                lvs[lv] = {"mean": statistics.mean(v), "sd": statistics.stdev(v), "seeds": v, "tasks": int(mask.sum())}
            six = [statistics.mean(per_seed[s]) for s in (1, 2, 3)]
            summary[name][f"walk{w}"] = {"levels": lvs, "six_level_mean": {"mean": statistics.mean(six), "sd": statistics.stdev(six),
                                                                           "seeds": six}}
    print("| Level | Walk | " + " | ".join(METHODS) + " |")
    print("|---|---|" + "---|" * len(METHODS))
    for lv in (*LEVELS, "six"):
        for w in WALKS:
            cells = []
            vals = []
            for name in METHODS:
                s = summary[name][f"walk{w}"]
                r = s["six_level_mean"] if lv == "six" else s["levels"][lv]
                vals.append(r["mean"])
                cells.append(f"{r['mean']:.1f} ± {r['sd']:.1f}")
            best = max(vals)
            cells = [f"**{c}**" if v == best else c for c, v in zip(cells, vals)]
            label = "**Six-level mean**" if lv == "six" else NAMES[lv]
            print(f"| {label} | {w} moves | " + " | ".join(cells) + " |")
    print("\nOnly the tasks as far as asked count (48-move walk: 40 of 50 on L1 and L2, 49 on L3). Best of each row in bold.")
    (ROOT / "results_long_goals_baselines" / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
