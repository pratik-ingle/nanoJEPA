"""Grid9 data: one HDF5 file per level, loaded whole onto the training device.

Grid9 (https://github.com/HappyFox001/CleanJepa) has six 9 x 9 grid worlds. Each file holds 1000 episodes of
60 frames, 72 x 72 RGB, with the move from frame t to t + 1 stored as (d_row, d_col). A level is 60,000 small
frames (0.9 GB as bytes), so the whole file sits on the GPU and a batch is an index lookup.

Two things follow CleanJepa's own training recipe, so that every method trains on the same data:
  * the split: `cleanjepa.data.split_episodes` holds out 10% of the episodes (split seed 0);
  * the actions: in units of the whole file's mean and standard deviation, which is also what its
    planner assumes when it maps planned actions back to moves.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

LEVELS = {
    "l0": "CleanJepa/grid9-l0-empty/grid_l0.h5",
    "l1": "CleanJepa/grid9-l1-maze/grid_l1.h5",
    "l2": "CleanJepa/grid9-l2-distractor/grid_l2.h5",
    "l3": "CleanJepa/grid9-l3-push/grid_l3.h5",
    "l4": "CleanJepa/grid9-l4-stochastic/grid_l4.h5",
    "l5": "CleanJepa/grid9-l5-wind/grid_l5.h5",
}


@dataclass
class Grid9Data:
    frames: Tensor          # (rows, 3, 72, 72) uint8, on the device
    actions: Tensor         # (rows, 2) float, normalised; row t holds the move from frame t to t + 1
    train_rows: Tensor      # rows t of the training episodes that have a next frame in their episode
    val_rows: Tensor        # the same for the held-out episodes
    action_mean: Tensor     # (2,) on the CPU
    action_std: Tensor      # (2,) on the CPU
    source: dict | None     # the Hub repository, file and revision, or None for a local file

    def pair(self, rows: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Frames at t and t + 1 in [-1, 1], and the move between them, for a batch of rows."""
        both = torch.cat([rows, rows + 1])
        x = self.frames[both].float().div_(127.5).sub_(1.0)
        return x[: len(rows)], x[len(rows):], self.actions[rows]


def load_level(data: str, device: torch.device, val_fraction: float = 0.1, split_seed: int = 0) -> Grid9Data:
    """`data` is a local .h5 file or `<owner>/<repo>/<file>` on the Hugging Face Hub (downloaded once)."""
    import h5py
    from cleanjepa.data import resolve_data, split_episodes

    path, source = resolve_data(data)
    with h5py.File(path, "r") as f:
        pixels, action = f["pixels"][:], f["action"][:]
        episode, step = f["ep_idx"][:], f["step_idx"][:]
    valid = action[~np.isnan(action).any(axis=-1)]
    mean = valid.mean(axis=0).astype("float32")
    std = (valid.std(axis=0) + 1e-6).astype("float32")

    rows = np.arange(len(episode) - 1)
    has_next = (episode[rows + 1] == episode[rows]) & (step[rows + 1] == step[rows] + 1)
    train_eps, val_eps = split_episodes(np.unique(episode), val_fraction, split_seed)
    in_train = np.isin(episode[rows], train_eps)
    return Grid9Data(
        frames=torch.from_numpy(pixels).permute(0, 3, 1, 2).contiguous().to(device),
        actions=torch.from_numpy(((action - mean) / std).astype("float32")).to(device),
        train_rows=torch.from_numpy(rows[has_next & in_train]).to(device),
        val_rows=torch.from_numpy(rows[has_next & ~in_train]).to(device),
        action_mean=torch.from_numpy(mean), action_std=torch.from_numpy(std), source=source)
