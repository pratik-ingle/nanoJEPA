"""Score a model trained on Push-T with CleanJepa's own Push-T planning evaluation (LeWM's protocol).

    python -m small_wm.evaluate_pusht --ckpt runs/pusht_s1/model.pt --data /path/to/pusht_expert_train.h5 \\
        --out results_pusht/goal25/pusht_s1.json [--goal-offset 25]

Everything but the world model is CleanJepa's, unchanged (`cleanjepa.worlds.SwmPlanningWorld` and the defaults of
its `recipes/eval_plan.py` for Push-T): 50 tasks drawn with seed 42 from the data file's rows; the goal is the row
`--goal-offset` steps later in the same episode (default 25); CEM with 300 samples, the best 30 kept, 30 rounds, plans
of 5 model steps (25 environment steps), all executed before planning again; a budget of 50 environment steps
(2 x the goal offset); success is the environment's own test (`swm/PushT-v1`: the block's pose at the goal's).
There is no random-move baseline for Push-T in CleanJepa's evaluation.

The planner sees one frame, rendered at 224 x 224 and resized to 64 x 64 by the planner (as in training).
"""

from __future__ import annotations

import argparse
import os

import torch

from .evaluate import PlannerView
from .model import SmallWorldModel

NUM_TASKS, HORIZON, SAMPLES, TOPK, ROUNDS, SEED, BLOCK, RENDER, FRAME = 50, 5, 300, 30, 30, 42, 5, 224, 64


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data", required=True, help="the Push-T HDF5 file the tasks are drawn from (pusht_expert_train.h5)")
    p.add_argument("--goal-offset", type=int, default=25)
    p.add_argument("--budget", type=int, default=None, help="environment steps per task (default: 2 x goal offset)")
    p.add_argument("--out", default=None)
    p.add_argument("--num-tasks", type=int, default=NUM_TASKS, help="tasks (default 50, CleanJepa's); fewer only for a quick check")
    a = p.parse_args(argv)
    budget = a.budget if a.budget is not None else 2 * a.goal_offset
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

    from cleanjepa import file_fingerprint
    from cleanjepa.planners import CEMSolver, MPCPolicy
    from cleanjepa.results import make_result, write_result
    from cleanjepa.worlds import SwmPlanningWorld

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(a.ckpt, map_location=device, weights_only=False)
    args = ckpt["args"]
    model = SmallWorldModel(args["latent"], args["enc_hidden"], args["pred_hidden"], action_dim=args["action_dim"])
    model = model.to(device).to(memory_format=torch.channels_last)
    model.load_state_dict(ckpt["model"])
    model.eval()
    amp = device.type == "cuda" and ckpt["amp"]

    world = SwmPlanningWorld("pusht", a.data, a.num_tasks, a.goal_offset, BLOCK, BLOCK, RENDER, SEED)
    assert args["action_dim"] == world.action_dim * world.action_block
    torch.manual_seed(SEED)
    planner = CEMSolver(PlannerView(model, amp), horizon=HORIZON, num_samples=SAMPLES, topk=TOPK, n_steps=ROUNDS)
    policy = MPCPolicy(planner, ckpt["action_mean"], ckpt["action_std"], FRAME, device, history_size=1,
                       action_block=world.action_block, receding_horizon=world.receding_horizon,
                       rest_action=world.rest_action, goal_steps=world.goal_steps)
    out = world.rollout(policy, budget)
    metrics = {"success_rate": out["success"].float().mean().item()}
    for k, v in out.items():
        if k not in ("success", "steps", "env_seeds"):
            metrics[k] = v.float().mean().item()
    metrics["plan_ms"] = 1000 * sum(policy.plan_seconds) / max(len(policy.plan_seconds), 1)
    config = {"env": "pusht", "planner": "cem", "num_eval": a.num_tasks, "horizon": HORIZON, "budget": budget,
              "num_samples": SAMPLES, "n_steps": ROUNDS, "topk": TOPK, "seed": SEED, **world.protocol,
              "model": {"name": "small_wm", "task": "pusht", **{k: args[k] for k in ("seed", "epochs", "batch_size", "lr", "weight_decay",
                                                                                  "sigreg_weight", "latent", "enc_hidden", "pred_hidden",
                                                                                  "action_dim")}},
              "train": {"torch": ckpt.get("torch"), "device": ckpt.get("device"), "data_source": ckpt.get("data_source")}}
    config.pop("tasks", None)
    result = make_result(world.kind, metrics, config, {"path": os.path.basename(a.data), "fingerprint": file_fingerprint(a.data)},
                         device=device)
    result["episode_successes"] = out["success"].tolist()
    for k, v in metrics.items():
        print(f"{k:22s} {v:.4f}")
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        write_result(a.out, result)
        print(f"written {a.out}")


if __name__ == "__main__":
    main()
