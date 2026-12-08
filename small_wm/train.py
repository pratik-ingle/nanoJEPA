"""Train the small world model on one Grid9 level.

    python -m small_wm.train --level l1 --seed 1 --out runs/l1_s1

The whole recipe is in this file:
  * a batch is 256 transitions (frame t, move, frame t + 1) of the training episodes;
  * both frames are encoded in one pass; the predictor maps (z_t, move) to z_{t+1};
  * loss = mean squared prediction error + 0.025 * SIGReg(z_t, z_{t+1}), with no stop-gradient and no EMA;
  * AdamW (lr 1e-3, weight decay 0.05 on weights only), one epoch of linear warm-up, cosine decay,
    30 epochs (6,210 updates on a Grid9 level), bf16 autocast for the network on a GPU.
SIGReg is CleanJepa's implementation (`cleanjepa.SIGReg`: 1,024 random projections, each tested against
N(0, 1) with the Epps-Pulley statistic), applied to the two time steps and averaged.

Writes <out>/model.pt (weights, settings, the data's action statistics) and <out>/metrics.jsonl (one line an epoch).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from .data import LEVELS, load_level
from .model import SmallWorldModel, count_parameters


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--level", choices=[*sorted(LEVELS), "pusht"], required=True,
                   help="a Grid9 level, or pusht (needs --data: a folder made by `python -m small_wm.pusht prepare`)")
    p.add_argument("--data", default=None, help="a local grid_<level>.h5; default: the level's file on the Hugging Face Hub")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup-epochs", type=int, default=1)
    p.add_argument("--sigreg-weight", type=float, default=0.025)
    p.add_argument("--sigreg-projections", type=int, default=1024)
    p.add_argument("--latent", type=int, default=64)
    p.add_argument("--enc-hidden", type=int, default=512)
    p.add_argument("--pred-hidden", type=int, default=1024)
    p.add_argument("--no-amp", action="store_true", help="full precision instead of bf16 autocast")
    return p.parse_args(argv)


def lr_at(step: int, total: int, warmup: int, base: float) -> float:
    """Linear warm-up to `base` over `warmup` steps, then cosine towards 0 at the last step."""
    if step < warmup:
        return base * (step + 1) / warmup
    return base * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(total - warmup, 1)))


@torch.no_grad()
def validate(model: SmallWorldModel, data, amp: bool, batch: int = 2048) -> dict:
    """One-step prediction error on the held-out episodes, as a share of the latent's total variance."""
    model.eval()
    err, zs = 0.0, []
    for i in range(0, len(data.val_rows), batch):
        x0, x1, a = data.pair(data.val_rows[i:i + batch])
        with torch.autocast(device_type=x0.device.type, dtype=torch.bfloat16, enabled=amp):
            z0, z1 = model.encode(x0), model.encode(x1)
            p = model.predict(z0, a)
        err += (p.float() - z1.float()).pow(2).sum().item()
        zs.append(z1.float())
    z = torch.cat(zs)
    model.train()
    return {"val_error": err / len(z) / z.var(0).sum().item(), "latent_std": z.std(0).mean().item()}


def main(argv=None) -> None:
    args = parse_args(argv)
    from cleanjepa import SIGReg

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and not args.no_amp
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    if args.level == "pusht":
        from .pusht import load_pusht
        if not args.data:
            raise SystemExit("--level pusht needs --data, a folder made by `python -m small_wm.pusht prepare`")
        data = load_pusht(args.data, device)
    else:
        data = load_level(args.data or LEVELS[args.level], device)
    args.action_dim = int(data.actions.shape[1])
    model = SmallWorldModel(args.latent, args.enc_hidden, args.pred_hidden, action_dim=args.action_dim)
    model = model.to(device).to(memory_format=torch.channels_last)
    sigreg = SIGReg(num_proj=args.sigreg_projections).to(device)
    decay = [p for p in model.parameters() if p.ndim > 1]           # weights
    no_decay = [p for p in model.parameters() if p.ndim <= 1]       # biases and batch-norm parameters
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.999))

    n, batch = len(data.train_rows), args.batch_size
    steps_per_epoch = n // batch
    total, warmup = args.epochs * steps_per_epoch, args.warmup_epochs * steps_per_epoch
    order = torch.Generator(device=device).manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"level {args.level}  seed {args.seed}  {count_parameters(model) / 1e6:.2f}M parameters  "
          f"{n} transitions  {total} updates  device {device}", flush=True)

    step, log = 0, open(out / "metrics.jsonl", "w")
    model.train()
    for epoch in range(1, args.epochs + 1):
        perm = torch.randperm(n, device=device, generator=order)
        sums, t0 = torch.zeros(2, device=device), time.perf_counter()
        for b in range(steps_per_epoch):
            for group in opt.param_groups:
                group["lr"] = lr_at(step, total, warmup, args.lr)
            x0, x1, action = data.pair(data.train_rows[perm[b * batch:(b + 1) * batch]])
            x = torch.cat([x0, x1]).contiguous(memory_format=torch.channels_last)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                z = model.encode(x)                                   # both time steps in one pass
                pred = model.predict(z[:batch], action)
            z0, z1 = z[:batch].float(), z[batch:].float()
            pred_loss = (pred.float() - z1).pow(2).mean()
            reg_loss = sigreg(torch.stack([z0, z1], dim=1))           # (B, 2, D): each time step tested, then averaged
            loss = pred_loss + args.sigreg_weight * reg_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sums += torch.stack([pred_loss.detach(), reg_loss.detach()])
            step += 1
        if device.type == "cuda":
            torch.cuda.synchronize()
        row = {"epoch": epoch, "pred_loss": (sums[0] / steps_per_epoch).item(), "sigreg": (sums[1] / steps_per_epoch).item(),
               "seconds": time.perf_counter() - t0, **validate(model, data, amp)}
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(f"epoch {epoch:2d}/{args.epochs}  pred {row['pred_loss']:.4f}  sigreg {row['sigreg']:.3f}  "
              f"val error {row['val_error']:.4f}  {row['seconds']:.1f}s", flush=True)
    log.close()
    torch.save({"model": model.state_dict(), "args": vars(args), "amp": amp, "data_source": data.source,
                "action_mean": data.action_mean, "action_std": data.action_std,
                "torch": torch.__version__, "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"},
               out / "model.pt")
    print(f"saved {out / 'model.pt'}", flush=True)


if __name__ == "__main__":
    main()
