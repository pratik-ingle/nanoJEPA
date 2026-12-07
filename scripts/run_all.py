"""Train and evaluate every level and seed, one run after another.

    python scripts/run_all.py [--levels l0,l1,l2,l3,l4,l5] [--seeds 1,2,3] [--data-dir DIR] [-- extra flags for small_wm.train]

Each run is `python -m small_wm.train` then `python -m small_wm.evaluate`; weights go to runs/<level>_s<seed>/, the result to
results/<level>_s<seed>.json. A run whose result file exists is skipped. With --data-dir the levels are read from
DIR/grid_<level>.h5 instead of the Hugging Face Hub.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--levels", default="l0,l1,l2,l3,l4,l5")
    p.add_argument("--seeds", default="1,2,3")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--runs", default=str(ROOT / "runs"))
    p.add_argument("--results", default=str(ROOT / "results"))
    a, extra = p.parse_known_args()
    extra = [e for e in extra if e != "--"]
    for level in a.levels.split(","):
        for seed in a.seeds.split(","):
            run, result = Path(a.runs) / f"{level}_s{seed}", Path(a.results) / f"{level}_s{seed}.json"
            if result.exists():
                print(f"skip {level} seed {seed}: {result} exists", flush=True)
                continue
            train = [sys.executable, "-m", "small_wm.train", "--level", level, "--seed", seed, "--out", str(run), *extra]
            if a.data_dir:
                train += ["--data", str(Path(a.data_dir) / f"grid_{level}.h5")]
            for cmd in (train, [sys.executable, "-m", "small_wm.evaluate", "--ckpt", str(run / "model.pt"), "--out", str(result)]):
                print("+ " + " ".join(cmd), flush=True)
                if subprocess.call(cmd, cwd=ROOT) != 0:
                    return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
