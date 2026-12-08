"""Farther goals: evaluate trained models on Grid9 tasks whose goals are 2 and 4 times as many random moves away.

    python scripts/run_long_goals.py [--runs runs] [--out results_long_goals] [--seeds 1,2,3]

For every level and seed in --runs (<level>_s<seed>/model.pt), small_wm.evaluate runs three task sets, all with
task seed 0, the same CEM planner and its 8-step plans:

  walk12   CleanJepa's own tasks: 12 random moves, at least 4 cells away (L3's block: 2), 25 moves to reach the goal
  walk24   24 random moves, at least 8 cells away (L3: 4), 49 moves
  walk48   48 random moves, at least 12 cells away (L3: 6), 97 moves

Results go to <out>/walk<N>/<level>_s<seed>.json; a run whose result exists is skipped.
`python scripts/long_goals_table.py <out>` makes the table.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = {12: 4, 24: 8, 48: 12}                     # walk -> least distance in cells (L3: half)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default=str(ROOT / "runs"))
    p.add_argument("--out", default=str(ROOT / "results_long_goals"))
    p.add_argument("--levels", default="l0,l1,l2,l3,l4,l5")
    p.add_argument("--seeds", default="1,2,3")
    a = p.parse_args()
    for walk, dist in SETTINGS.items():
        for level in a.levels.split(","):
            for seed in a.seeds.split(","):
                out = Path(a.out) / f"walk{walk}" / f"{level}_s{seed}.json"
                if out.exists():
                    continue
                out.parent.mkdir(parents=True, exist_ok=True)
                cmd = [sys.executable, "-m", "small_wm.evaluate", "--ckpt", str(Path(a.runs) / f"{level}_s{seed}" / "model.pt"),
                       "--out", str(out), "--walk", str(walk), "--min-dist", str(dist // 2 if level == "l3" else dist)]
                print("+ " + " ".join(cmd), flush=True)
                if subprocess.call(cmd, cwd=ROOT) != 0:
                    return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
