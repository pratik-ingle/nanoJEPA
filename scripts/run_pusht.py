"""NanoJEPA on Push-T: train seeds 1-3 with the Grid9 recipe, then plan with CleanJepa's Push-T evaluation.

    python -m small_wm.pusht prepare --h5 /path/to/pusht_expert_train.h5 --out data/pusht64
    python scripts/run_pusht.py --prepared data/pusht64 --h5 /path/to/pusht_expert_train.h5

Training: `python -m small_wm.train --level pusht` with every other setting as on Grid9 (30 epochs, batch 256,
SIGReg weight 0.025, a predictor of 1,024 units). Evaluation: `python -m small_wm.evaluate_pusht` at goal offsets of
25 environment steps (CleanJepa's and LeWM's default), 50 and 100, each with a budget of twice the offset.
Weights go to <runs>/pusht_s<seed>/, results to <results>/goal<offset>/pusht_s<seed>.json; finished steps are skipped.
`python scripts/pusht_table.py <results>` makes the table.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OFFSETS = (25, 50, 100)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prepared", required=True)
    p.add_argument("--h5", required=True)
    p.add_argument("--runs", default=str(ROOT / "runs"))
    p.add_argument("--results", default=str(ROOT / "results_pusht"))
    p.add_argument("--seeds", default="1,2,3")
    a, extra = p.parse_known_args()
    extra = [e for e in extra if e != "--"]
    for seed in a.seeds.split(","):
        run = Path(a.runs) / f"pusht_s{seed}"
        cmds = []
        if not (run / "model.pt").exists():
            cmds.append([sys.executable, "-m", "small_wm.train", "--level", "pusht", "--data", a.prepared, "--seed", seed,
                         "--out", str(run), *extra])
        for off in OFFSETS:
            out = Path(a.results) / f"goal{off}" / f"pusht_s{seed}.json"
            if not out.exists():
                cmds.append([sys.executable, "-m", "small_wm.evaluate_pusht", "--ckpt", str(run / "model.pt"), "--data", a.h5,
                             "--goal-offset", str(off), "--out", str(out)])
        for cmd in cmds:
            print("+ " + " ".join(cmd), flush=True)
            if subprocess.call(cmd, cwd=ROOT) != 0:
                return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
