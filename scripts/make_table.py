"""The results tables: success per level, mean ± sample standard deviation over the training seeds.

    python scripts/make_table.py [results] > results/table.md

Reads <results>/<level>_s<seed>.json (written by small_wm.evaluate) and prints a Markdown table of this repo's
runs. Also writes <results>/summary.json, which scripts/plot.py draws from, and <results>/comparison.md: Small
JEPA (this repo's model) beside CleanJepa's published numbers (results/cleanjepa_published.json), the best of each column
in bold and the second underlined.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

LEVELS = ("l0", "l1", "l2", "l3", "l4", "l5")
NAMES = {"l0": "L0 empty", "l1": "L1 maze", "l2": "L2 distractor", "l3": "L3 push", "l4": "L4 stochastic", "l5": "L5 wind"}
PUBLISHED = Path(__file__).resolve().parents[1] / "results" / "cleanjepa_published.json"
OURS = "Small JEPA (this repo)"
# A folder of runs made with other settings names them in its row: "Small JEPA (10 epochs)", "Small JEPA (512 units)".
DEFAULTS = {"epochs": (30, "{} epochs"), "pred_hidden": (1024, "{:,} units"), "sigreg_weight": (0.025, "SIGReg weight {}")}
DEFAULT_GPU = "NVIDIA A30"                                       # the GPU of the runs in results/


def row_name(model: dict, gpu: str = DEFAULT_GPU) -> str:
    """The name of this repo's row: OURS for the default settings on the default GPU, else what differs from them."""
    changed = [text.format(model[k]) for k, (default, text) in DEFAULTS.items() if model.get(k, default) != default]
    if gpu != DEFAULT_GPU:
        changed.append(gpu.replace("NVIDIA GeForce ", "").replace("NVIDIA ", ""))
    return f"Small JEPA ({', '.join(changed)})" if changed else OURS


def comparison(summary: dict, published: dict, name_ours: str = OURS) -> str:
    """One row per model, one column per level and one for the six-level mean; random moves last and unmarked."""
    cols = (*LEVELS, "six")
    ours = {lv: summary["levels"][lv]["mean"] for lv in LEVELS} | {"six": summary["six_level_mean"]["mean"]}
    sd = {lv: summary["levels"][lv]["sd"] for lv in LEVELS} | {"six": summary["six_level_mean"]["sd"]}
    rows = {name_ours: ours}
    for name, v in published["models"].items():
        rows[name] = {lv: float(v[lv]) for lv in LEVELS} | {"six": statistics.mean(v[lv] for lv in LEVELS)}
    rand = {lv: float(published["random"][lv]) for lv in LEVELS}
    rand["six"] = statistics.mean(rand.values())
    lines = ["| Model | " + " | ".join(NAMES[lv] for lv in LEVELS) + " | Six-level mean |", "|---|" + "---|" * len(cols)]
    for name, v in rows.items():
        cells = []
        for c in cols:
            ranked = sorted({round(r[c], 3) for r in rows.values()}, reverse=True)      # 3 decimals: the rates are 32-bit
            text = f"{v[c]:.1f} ± {sd[c]:.1f}" if name == name_ours else (f"{v[c]:.1f}" if c == "six" else f"{v[c]:.0f}")
            if round(v[c], 3) == ranked[0]:
                text = f"**{text}**"
            elif round(v[c], 3) == ranked[1]:
                text = f"<u>{text}</u>"
            cells.append(text)
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines.append("| Random moves | " + " | ".join(f"{rand[c]:.1f}" if c == "six" else f"{rand[c]:.0f}" for c in cols) + " |")
    return "\n".join(lines) + "\n"


def main(folder: str = "results") -> int:
    folder = Path(folder)
    runs: dict = {}
    for f in sorted(folder.glob("l?_s*.json")):
        r = json.loads(f.read_text())
        level, seed = r["config"]["model"]["level"], r["config"]["model"]["seed"]
        runs.setdefault(level, {})[seed] = r
    seeds = sorted({s for per in runs.values() for s in per})
    rows, summary = [], {"seeds": seeds, "levels": {}}
    for lv in LEVELS:
        per = runs.get(lv, {})
        if not per:
            continue
        succ = [100 * per[s]["metrics"]["success_rate"] for s in sorted(per)]
        rand = 100 * next(iter(per.values()))["metrics"]["random/success_rate"]
        sd = statistics.stdev(succ) if len(succ) > 1 else float("nan")
        summary["levels"][lv] = {"mean": statistics.mean(succ), "sd": sd, "seeds": dict(zip(sorted(per), succ)), "random": rand}
        rows.append(f"| {NAMES[lv]} | {statistics.mean(succ):.1f} ± {sd:.1f} | " + " | ".join(f"{x:.0f}" for x in succ) + f" | {rand:.0f} |")
    complete = [s for s in seeds if all(s in runs.get(lv, {}) for lv in LEVELS)]
    if complete:
        six = [statistics.mean(100 * runs[lv][s]["metrics"]["success_rate"] for lv in LEVELS) for s in complete]
        sd = statistics.stdev(six) if len(six) > 1 else float("nan")
        summary["six_level_mean"] = {"mean": statistics.mean(six), "sd": sd, "seeds": dict(zip(complete, six))}
        rows.append(f"| **Six-level mean** | **{statistics.mean(six):.1f} ± {sd:.1f}** | " + " | ".join(f"{x:.1f}" for x in six)
                    + f" | {statistics.mean(summary['levels'][lv]['random'] for lv in LEVELS):.1f} |")
    print("| Level | Success, % (mean ± sd) | " + " | ".join(f"Seed {s}" for s in seeds) + " | Random moves |")
    print("|---|---|" + "---|" * (len(seeds) + 1))
    print("\n".join(rows))
    (folder / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    if "six_level_mean" in summary and len(summary["levels"]) == len(LEVELS):
        settings = {json.dumps(r["config"]["model"] | {"level": None, "seed": None}, sort_keys=True) for per in runs.values() for r in per.values()}
        assert len(settings) == 1, "the runs of one folder must share their settings"
        gpus = {r["provenance"]["device"] for per in runs.values() for r in per.values()}
        name = row_name(json.loads(settings.pop()), gpus.pop() if len(gpus) == 1 else DEFAULT_GPU)
        (folder / "comparison.md").write_text(comparison(summary, json.loads(PUBLISHED.read_text()), name))
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
