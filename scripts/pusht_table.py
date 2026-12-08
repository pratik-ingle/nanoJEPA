"""The Push-T table: success at each goal offset, mean ± sample standard deviation over training seeds.

    python scripts/pusht_table.py [results_pusht] > results_pusht/table.md

Reads <folder>/goal*/pusht_s<seed>.json (scripts/run_pusht.py; goal100_budget125 is the 100-step goal with a tighter,
125-step budget) and writes <folder>/summary.json.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path


def main(folder: str = "results_pusht") -> int:
    folder = Path(folder)
    summary = {}
    found = []
    for d in (d for d in folder.glob("goal*") if d.is_dir()):
        res = {json.loads(f.read_text())["config"]["model"]["seed"]: json.loads(f.read_text()) for f in d.glob("pusht_s*.json")}
        cfg = next(iter(res.values()))["config"]
        found.append(((cfg["goal_offset"], -cfg["budget"]), d, res))
    for _, d, res in sorted(found, key=lambda x: x[0]):
        seeds = sorted(res)
        v = [100 * res[s]["metrics"]["success_rate"] for s in seeds]
        first = res[seeds[0]]
        summary[d.name] = {"goal_offset": first["config"]["goal_offset"], "budget": first["config"]["budget"],
                           "tasks": first["config"]["num_eval"], "seeds": dict(zip(seeds, v)), "mean": statistics.mean(v),
                           "sd": statistics.stdev(v) if len(v) > 1 else float("nan")}
    seeds = sorted({s for r in summary.values() for s in r["seeds"]})
    print("| Goal offset (environment steps) | Budget | Success, % (mean ± sd) | " + " | ".join(f"Seed {s}" for s in seeds) + " |")
    print("|---|---|---|" + "---|" * len(seeds))
    for r in summary.values():
        print(f"| {r['goal_offset']} | {r['budget']} | **{r['mean']:.1f} ± {r['sd']:.1f}** | "
              + " | ".join(f"{r['seeds'][s]:.0f}" for s in seeds) + " |")
    print(f"\n{next(iter(summary.values()))['tasks']} tasks per goal offset, drawn with seed 42; one task is "
          f"{100 / next(iter(summary.values()))['tasks']:.0f} points.")
    (folder / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
