"""The farther-goals table: success by level for each task set, counting only the tasks that are as far as asked.

    python scripts/long_goals_table.py [results_long_goals] > results_long_goals/table.md

Reads <folder>/walk<N>/<level>_s<seed>.json (scripts/run_long_goals.py) and rebuilds each task set exactly
(cleanjepa.worlds.Grid9PlanningWorld with the same walk, least distance and task seed). CleanJepa's task sampler
redraws a task whose goal is too close up to 1,000 times and then keeps the last draw, so with long walks a few tasks
can be nearer than the least distance asked for. Those tasks are left out here, for the model and for random moves
alike; the table says how many tasks count. Success in % of the tasks that count, mean ± sample standard deviation
over seeds; the six-level value is each seed's mean over the levels, then mean ± sd over seeds. Goal distance: the
counted tasks' mean exact distance from start to goal (shortest path in moves; L3: the block's distance in cells).
Random moves: CleanJepa's random-move baseline on the counted tasks. Also writes <folder>/summary.json.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import torch

LEVELS = ("l0", "l1", "l2", "l3", "l4", "l5")
NAMES = {"l0": "L0 empty", "l1": "L1 maze", "l2": "L2 distractor", "l3": "L3 push", "l4": "L4 stochastic", "l5": "L5 wind"}


def task_set(level: str, walk: int, min_dist: int, budget: int, recorded: dict) -> dict:
    """Which of the 50 tasks are as far as asked, their exact distances, and random moves' success on each."""
    from cleanjepa.worlds import Grid9PlanningWorld, RandomPolicy
    from cleanjepa.worlds.grid9 import shortest_paths

    world = Grid9PlanningWorld(level, 50, walk, min_dist, 0)
    start, goal = world.start.target(), world.goal_cell
    far = (start - goal).abs().sum(dim=1) >= min_dist                   # the sampler's own test
    if level == "l3":
        exact = (start - goal).abs().sum(dim=1).float()
    else:
        exact = shortest_paths(level)[start[:, 0] * 9 + start[:, 1], goal[:, 0] * 9 + goal[:, 1]]
    rnd = world.rollout(RandomPolicy(world, torch.Generator().manual_seed(2)), budget)["success"]
    # the rebuilt tasks must be the evaluated ones
    assert abs(exact.mean().item() - recorded["goal_distance"]) < 1e-4, (level, walk)
    assert abs(rnd.float().mean().item() - recorded["random/success_rate"]) < 1e-6, (level, walk)
    return {"far": far, "exact": exact, "random": rnd}


def main(folder: str = "results_long_goals") -> int:
    folder = Path(folder)
    sets = sorted((d for d in folder.glob("walk*") if d.is_dir()), key=lambda d: int(d.name[4:]))
    summary, cols = {}, []
    for d in sets:
        runs = {}
        for f in d.glob("l?_s*.json"):
            r = json.loads(f.read_text())
            runs[r["config"]["model"]["level"], r["config"]["model"]["seed"]] = r
        seeds = sorted({s for _, s in runs})
        lv_stats, per_seed = {}, {s: [] for s in seeds}
        for lv in LEVELS:
            first = runs[lv, seeds[0]]
            ts = task_set(lv, first["config"]["walk"], first["config"]["min_dist"], first["config"]["budget"], first["metrics"])
            far = ts["far"]
            v = []
            for s in seeds:
                succ = torch.tensor(runs[lv, s]["episode_successes"])
                x = 100 * succ[far].float().mean().item()
                v.append(x)
                per_seed[s].append(x)
            lv_stats[lv] = {"mean": statistics.mean(v), "sd": statistics.stdev(v) if len(v) > 1 else float("nan"), "seeds": v,
                            "tasks": int(far.sum()), "random": 100 * ts["random"][far].float().mean().item(),
                            "goal_distance": ts["exact"][far].mean().item(), "budget": first["config"]["budget"],
                            "min_dist": first["config"]["min_dist"], "all_tasks_mean": statistics.mean(
                                100 * runs[lv, s]["metrics"]["success_rate"] for s in seeds)}
        six = [statistics.mean(per_seed[s]) for s in seeds]
        summary[d.name] = {"walk": int(d.name[4:]), "seeds": seeds, "levels": lv_stats,
                           "six_level_mean": {"mean": statistics.mean(six), "sd": statistics.stdev(six) if len(six) > 1 else float("nan"),
                                              "seeds": six},
                           "random_six": statistics.mean(lv_stats[lv]["random"] for lv in LEVELS),
                           "goal_distance_six": statistics.mean(lv_stats[lv]["goal_distance"] for lv in LEVELS)}
        cols.append(d.name)
    print("| Level | " + " | ".join(f"{c[4:]}-move walk" for c in cols) + " |")
    print("|---|" + "---|" * len(cols))
    for lv in LEVELS:
        cells = []
        for c in cols:
            s = summary[c]["levels"][lv]
            note = f", {s['tasks']} tasks" if s["tasks"] < 50 else ""
            cells.append(f"{s['mean']:.1f} ± {s['sd']:.1f} ({s['goal_distance']:.1f}{note})")
        print(f"| {NAMES[lv]} | " + " | ".join(cells) + " |")
    print("| **Six-level mean** | " + " | ".join(
        f"**{summary[c]['six_level_mean']['mean']:.1f} ± {summary[c]['six_level_mean']['sd']:.1f}** ({summary[c]['goal_distance_six']:.1f})"
        for c in cols) + " |")
    print("| Random moves, six-level mean | " + " | ".join(f"{summary[c]['random_six']:.1f}" for c in cols) + " |")
    budgets = ", ".join(f"{c[4:]}-move walk: {summary[c]['levels']['l0']['budget']} moves" for c in cols)
    print(f"\nIn brackets: the mean exact distance from start to goal of the tasks that count, and how many count when "
          f"fewer than 50. Budget per task: {budgets}. Seeds: {summary[cols[0]]['seeds']}.")
    (folder / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
