"""Push-T data for NanoJEPA: the LeWM / CleanJepa Push-T file, prepared once at 64 x 64.

    python -m small_wm.pusht prepare --h5 /path/to/pusht_expert_train.h5 --out data/pusht64

Push-T (stable-worldmodel's `swm/PushT-v1`): a round agent pushes a T-shaped block to a goal pose. The data file is
LeWM's `pusht_expert_train.h5` (18,685 episodes, 2,336,736 rows of 224 x 224 frames, 2-number actions), the file
CleanJepa's Push-T recipes read.

As in CleanJepa's Push-T recipe, one model step is 5 environment steps (frameskip 5) and its action is the 5 raw
actions in a row (10 numbers). Preparing keeps, of every episode, the rows at steps 0, 5, 10, ...: a training pair is
such a row and the next one kept (5 steps later), with the 5 actions between them. That is a fifth of the possible
pairs: 455,813, of which 410,006 are for training and 45,807 held out. Enough for this model. Frames are resized to 64 x 64 exactly as CleanJepa's planner resizes them
(`cleanjepa.accel.gpu_normalize_pixels`: bilinear, no antialiasing) and stored as bytes.

Writes <out>/frames.npy (N, 3, 64, 64) uint8, actions.npy (N, 10) raw float32 (NaN where an action block leaves the
episode), episode.npy and step.npy (N,), and stats.json (the raw actions' mean and standard deviation over the
file's non-NaN rows, as CleanJepa's trajectory dataset computes them).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .data import Grid9Data

FRAMESKIP = 5
SIZE = 64


def prepare(h5: str, out: str, device: torch.device, chunk: int = 400) -> None:
    import h5py
    import hdf5plugin  # noqa: F401  (the frames are compressed with a plugin filter)
    from cleanjepa.accel import IMAGENET_MEAN, IMAGENET_STD, gpu_normalize_pixels

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with h5py.File(h5, "r") as f:
        episode, step = f["episode_idx"][:], f["step_idx"][:]
        action = f["action"][:]
        keep = np.flatnonzero(step % FRAMESKIP == 0)
        n = len(keep)
        frames = np.lib.format.open_memmap(out / "frames.npy", mode="w+", dtype=np.uint8, shape=(n, 3, SIZE, SIZE))
        mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
        t0 = time.time()
        for i in range(0, n, chunk):
            rows = keep[i:i + chunk]
            lo, hi = rows[0], rows[-1] + 1
            block = f["pixels"][lo:hi]                                       # contiguous read, then pick every 5th row
            px = torch.from_numpy(block[rows - lo]).to(device).permute(0, 3, 1, 2)
            x = gpu_normalize_pixels(px, img_size=SIZE)                      # the planner's own resize
            x = (x * std + mean).clamp(0, 1).mul(255).round().to(torch.uint8)
            frames[i:i + len(rows)] = x.cpu().numpy()
            if (i // chunk) % 50 == 0:
                print(f"{i + len(rows):,} / {n:,} frames, {time.time() - t0:.0f} s", flush=True)
        frames.flush()
    # the 5 raw actions from each kept row; NaN if the block leaves the episode
    ep, st = episode[keep], step[keep]
    acts = np.full((n, FRAMESKIP * action.shape[1]), np.nan, np.float32)
    for k in range(FRAMESKIP):
        src = keep + k
        ok = (src < len(episode))
        ok[ok] &= episode[src[ok]] == ep[ok]
        acts[ok, 2 * k:2 * k + 2] = action[src[ok]]
    valid = action[~np.isnan(action).any(axis=-1)]
    np.save(out / "actions.npy", acts)
    np.save(out / "episode.npy", ep)
    np.save(out / "step.npy", st)
    (out / "stats.json").write_text(json.dumps({"action_mean": valid.mean(0).tolist(), "action_std": (valid.std(0) + 1e-6).tolist(),
                                                "frameskip": FRAMESKIP, "size": SIZE, "rows": int(n), "source": Path(h5).name}, indent=1))
    print(f"done: {n:,} rows in {time.time() - t0:.0f} s -> {out}", flush=True)


def load_pusht(folder: str, device: torch.device, val_fraction: float = 0.1, split_seed: int = 0) -> Grid9Data:
    """The prepared folder as training pairs: row i and row i + 1 when both are in one episode, 5 steps apart, and the
    5 actions between them are known. Episodes are split as CleanJepa splits them (10% held out, split seed 0)."""
    from cleanjepa.data import split_episodes

    folder = Path(folder)
    stats = json.loads((folder / "stats.json").read_text())
    frames = np.load(folder / "frames.npy", mmap_mode="r")
    acts = np.load(folder / "actions.npy")
    ep, st = np.load(folder / "episode.npy"), np.load(folder / "step.npy")
    mean = np.array(stats["action_mean"], np.float32)
    std = np.array(stats["action_std"], np.float32)
    rows = np.arange(len(ep) - 1)
    has_next = (ep[rows + 1] == ep[rows]) & (st[rows + 1] == st[rows] + FRAMESKIP) & ~np.isnan(acts[rows]).any(axis=1)
    train_eps, _ = split_episodes(np.unique(ep), val_fraction, split_seed)
    in_train = np.isin(ep[rows], train_eps)
    norm = np.nan_to_num((acts - np.tile(mean, FRAMESKIP)) / np.tile(std, FRAMESKIP), nan=0.0).astype(np.float32)
    return Grid9Data(frames=torch.from_numpy(np.array(frames)).to(device),
                     actions=torch.from_numpy(norm).to(device),
                     train_rows=torch.from_numpy(rows[has_next & in_train]).to(device),
                     val_rows=torch.from_numpy(rows[has_next & ~in_train]).to(device),
                     action_mean=torch.from_numpy(mean), action_std=torch.from_numpy(std),
                     source={"prepared": folder.name, "from": Path(stats["source"]).name})


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("prepare")
    pr.add_argument("--h5", required=True)
    pr.add_argument("--out", required=True)
    a = p.parse_args(argv)
    prepare(a.h5, a.out, torch.device("cuda" if torch.cuda.is_available() else "cpu"))


if __name__ == "__main__":
    main()
