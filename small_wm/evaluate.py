"""Score a trained model with CleanJepa's own Grid9 planning evaluation.

    python -m small_wm.evaluate --ckpt runs/l1_s1/model.pt --out runs/l1_s1/result.json

Everything but the world model is CleanJepa's, unchanged, with the defaults of its `recipes/eval_plan.py`
for Grid9: the simulator and its 50 test tasks per level (task seed 0; a uniform start, the goal 12 random
moves later and at least 4 cells away, 2 for L3's block), the CEM planner (200 samples, the best 20 kept,
5 rounds, plans of 8 steps, one move executed before planning again), a budget of 25 moves, and success
when the agent (L3: the block) reaches the goal cell at any step. The random-move baseline on the same
tasks is reported next to it. The result file is CleanJepa's `cleanjepa.result/v1`.

`PlannerView` gives CleanJepa's planner the interface of its own world model. This model predicts from
the newest latent alone, so the planner is shown one frame (CleanJepa's own models see three).
"""

from __future__ import annotations

import argparse

import torch
from torch import nn

from .model import SmallWorldModel

# CleanJepa's recipes/eval_plan.py, WORLD_DEFAULTS["grid9"]
NUM_TASKS, HORIZON, BUDGET, SAMPLES, ROUNDS, WALK, TASK_SEED = 50, 8, 25, 200, 5, 12, 0
FRAME = 72


class PlannerView(nn.Module):
    history_size = 1

    def __init__(self, model: SmallWorldModel, amp: bool):
        super().__init__()
        self.model, self.amp = model, amp

    def encode_pixels(self, pixels: torch.Tensor) -> torch.Tensor:
        """(B, T, 3, 72, 72), normalised with ImageNet's statistics by CleanJepa's policy -> (B, T, latent)."""
        from cleanjepa.accel import IMAGENET_MEAN, IMAGENET_STD
        b, t = pixels.shape[:2]
        mean = torch.tensor(IMAGENET_MEAN, device=pixels.device).view(1, 1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=pixels.device).view(1, 1, 3, 1, 1)
        x = ((pixels * std + mean) * 2.0 - 1.0).reshape(b * t, *pixels.shape[2:])     # back to [0, 1], then to [-1, 1]
        with torch.autocast(device_type=pixels.device.type, dtype=torch.bfloat16, enabled=self.amp):
            z = self.model.encode(x.contiguous(memory_format=torch.channels_last))
        return z.float().reshape(b, t, -1)

    def encode_actions(self, actions: torch.Tensor) -> torch.Tensor:
        return torch.nan_to_num(actions, nan=0.0)

    def predict(self, emb: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=emb.device.type, dtype=torch.bfloat16, enabled=self.amp):
            nxt = self.model.predict(emb[:, -1], act[:, -1])
        return nxt.float()[:, None]

    @torch.no_grad()
    def rollout(self, init_emb: torch.Tensor, action_seq: torch.Tensor) -> torch.Tensor:
        from cleanjepa.models.jepa import autoregressive_rollout
        return autoregressive_rollout(self, init_emb, action_seq)

    def goal_cost(self, pred_emb: torch.Tensor, goal_emb: torch.Tensor) -> torch.Tensor:
        """The squared distance between the last predicted latent and the goal frame's latent."""
        return (pred_emb[:, :, -1] - goal_emb).pow(2).sum(dim=-1)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", default=None, help="where to write the cleanjepa.result/v1 file")
    a = p.parse_args(argv)

    from cleanjepa.planners import CEMSolver, MPCPolicy
    from cleanjepa.results import make_result, write_result
    from cleanjepa.worlds import Grid9PlanningWorld, RandomPolicy

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(a.ckpt, map_location=device, weights_only=False)
    args = ckpt["args"]
    model = SmallWorldModel(args["latent"], args["enc_hidden"], args["pred_hidden"]).to(device).to(memory_format=torch.channels_last)
    model.load_state_dict(ckpt["model"])
    model.eval()
    amp = device.type == "cuda" and ckpt["amp"]

    world = Grid9PlanningWorld(args["level"], NUM_TASKS, WALK, None, TASK_SEED)
    metrics = {"random/success_rate": world.rollout(RandomPolicy(world, torch.Generator().manual_seed(TASK_SEED + 2)),
                                                    BUDGET)["success"].float().mean().item()}
    torch.manual_seed(TASK_SEED)
    planner = CEMSolver(PlannerView(model, amp), horizon=HORIZON, num_samples=SAMPLES, topk=SAMPLES // 10, n_steps=ROUNDS)
    policy = MPCPolicy(planner, ckpt["action_mean"], ckpt["action_std"], FRAME, device, history_size=1,
                       action_block=world.action_block, receding_horizon=world.receding_horizon,
                       rest_action=world.rest_action, goal_steps=world.goal_steps)
    out = world.rollout(policy, BUDGET)
    metrics["success_rate"] = out["success"].float().mean().item()
    metrics["final_l1"] = out["final_l1"].float().mean().item()
    metrics["plan_ms"] = 1000 * sum(policy.plan_seconds) / max(len(policy.plan_seconds), 1)
    config = {"env": f"grid9-{args['level']}", "planner": "cem", "num_eval": NUM_TASKS, "horizon": HORIZON, "budget": BUDGET,
              "num_samples": SAMPLES, "n_steps": ROUNDS, "topk": SAMPLES // 10, "seed": TASK_SEED, **world.protocol,
              "model": {"name": "small_wm", **{k: args[k] for k in ("level", "seed", "epochs", "batch_size", "lr", "weight_decay",
                                                                   "sigreg_weight", "latent", "enc_hidden", "pred_hidden")}},
              "train": {"torch": ckpt.get("torch"), "device": ckpt.get("device"), "data_source": ckpt.get("data_source")}}
    result = make_result(world.kind, metrics, config, world.data, device=device)
    result["episode_successes"] = out["success"].tolist()
    for k, v in metrics.items():
        print(f"{k:22s} {v:.4f}")
    if a.out:
        write_result(a.out, result)
        print(f"written {a.out}")


if __name__ == "__main__":
    main()
