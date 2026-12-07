"""Videos of the trained model planning on each Grid9 level.

    python scripts/make_videos.py --runs runs --seed 1 --out results/videos

Replaying and drawing can be split (replay on the GPU the results were made on, draw anywhere):

    python scripts/make_videos.py --runs runs --replays-only --out replays
    python scripts/make_videos.py --from-replays replays --out results/videos

For each level it loads runs/<level>_s<seed>/model.pt, runs CleanJepa's planning evaluation exactly as
small_wm/evaluate.py does (the 50 test tasks, CEM, a budget of 25 moves) and records every move. The videos
show the first tasks of the 50 in order, not chosen ones:

  grid9_<level>.mp4 / .gif   8 tasks of one level
  grid9_overview.mp4 / .gif  4 tasks of each of the six levels

Each panel is the frame the model sees, enlarged, with the goal cell outlined and a faint trail of where the
agent (L3: the block) has been. A task stops when it is reached, as in the evaluation. The success counts in the
videos are those of the replay. On the GPU the result files were made on (an NVIDIA A30), the replay of seed 1
reproduces every task's outcome in results/<level>_s1.json; on another GPU, or on the CPU, planning can change a
task's outcome, and the counts can differ by a few tasks.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from small_wm.evaluate import BUDGET, FRAME, HORIZON, NUM_TASKS, ROUNDS, SAMPLES, TASK_SEED, WALK, PlannerView
from small_wm.model import SmallWorldModel

LEVELS = ("l0", "l1", "l2", "l3", "l4", "l5")
NAMES = {"l0": "Empty", "l1": "Maze", "l2": "Distractor", "l3": "Push", "l4": "Stochastic", "l5": "Wind"}
TASK = {
    "l0": "Reach the goal cell on an empty board.",
    "l1": "Reach the goal cell; two walls force detours.",
    "l2": "The maze, with flickering cells and a drifting red square that the moves do not cause.",
    "l3": "Push the green block onto the goal cell.",
    "l4": "Half of the moves slip to the next direction clockwise.",
    "l5": "A hidden wind, different in each episode, pushes the agent after some moves.",
}
INK, INK2, RULE, GOOD, SURFACE = (25, 25, 25), (102, 102, 102), (215, 215, 215), (0, 138, 23), (255, 255, 255)
GOAL = (25, 25, 25)
FONT_DIR = Path("/usr/share/fonts/truetype/liberation")


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    for name in (("LiberationSans-Bold.ttf", "DejaVuSans-Bold.ttf") if bold else ("LiberationSans-Regular.ttf", "DejaVuSans.ttf")):
        for d in (FONT_DIR, Path("/usr/share/fonts/truetype/liberation2"), Path("/usr/share/fonts/truetype/dejavu")):
            if (d / name).exists():
                return ImageFont.truetype(str(d / name), size)
    return ImageFont.load_default(size)


# ----------------------------------------------------------------------------------------------- replay


@torch.no_grad()
def replay(ckpt_path: Path, device: torch.device) -> dict:
    """The evaluation of small_wm/evaluate.py, recording the frame and positions after every move."""
    from cleanjepa.planners import CEMSolver, MPCPolicy
    from cleanjepa.worlds import Grid9PlanningWorld

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    args = ckpt["args"]
    model = SmallWorldModel(args["latent"], args["enc_hidden"], args["pred_hidden"]).to(device).to(memory_format=torch.channels_last)
    model.load_state_dict(ckpt["model"])
    model.eval()
    amp = device.type == "cuda" and ckpt["amp"]
    level = args["level"]

    world = Grid9PlanningWorld(level, NUM_TASKS, WALK, None, TASK_SEED)
    torch.manual_seed(TASK_SEED)
    planner = CEMSolver(PlannerView(model, amp), horizon=HORIZON, num_samples=SAMPLES, topk=SAMPLES // 10, n_steps=ROUNDS)
    policy = MPCPolicy(planner, ckpt["action_mean"], ckpt["action_std"], FRAME, device, history_size=1,
                       action_block=world.action_block, receding_horizon=world.receding_horizon,
                       rest_action=world.rest_action, goal_steps=world.goal_steps)

    # PlanningWorld.rollout, with a record of every step
    world.reset()
    policy.set_goal(world.goal_frames())
    done = world.success()
    frames, agent, block, dones = [world.render().clone()], [world.world.agent.clone()], [world.world.block.clone()], [done.clone()]
    steps = torch.zeros(world.num_tasks, dtype=torch.long)
    for _ in range(BUDGET):
        if done.all():
            break
        active = ~done
        action = policy.act(world.render(), active)
        action = torch.where(active[:, None], action, torch.zeros_like(action))
        policy.record(world.step(action, active))
        steps += active.long()
        done |= world.success()
        frames.append(world.render().clone())
        agent.append(world.world.agent.clone())
        block.append(world.world.block.clone())
        dones.append(done.clone())
    return {"level": level, "seed": args["seed"], "frames": torch.stack(frames).numpy(),          # (T+1, B, 3, 72, 72)
            "agent": torch.stack(agent).numpy(), "block": torch.stack(block).numpy(), "done": torch.stack(dones).numpy(),
            "steps": steps.numpy(), "goal_cell": world.goal_cell.numpy(), "success": done.numpy()}


# ----------------------------------------------------------------------------------------------- drawing


def panel(rec: dict, task: int, t: int, scale: int) -> Image.Image:
    """Task `task` after move t (held at its last frame once the task has stopped), enlarged `scale` times."""
    T = len(rec["frames"]) - 1
    t = min(t, T)
    img = Image.fromarray(rec["frames"][t, task].transpose(1, 2, 0)).resize((72 * scale, 72 * scale), Image.NEAREST)
    d = ImageDraw.Draw(img, "RGBA")
    cell = 8 * scale
    track = rec["block"] if rec["level"] == "l3" else rec["agent"]
    pts = [(int(c) * cell + cell // 2, int(r) * cell + cell // 2) for r, c in track[: t + 1, task]]
    trail = (46, 175, 92, 110) if rec["level"] == "l3" else (38, 110, 235, 90)
    if len(pts) > 1:
        d.line(pts, fill=trail, width=max(2, scale), joint="curve")
    gr, gc = rec["goal_cell"][task]
    w = max(2, scale // 2 + 1)
    d.rectangle([gc * cell, gr * cell, (gc + 1) * cell - 1, (gr + 1) * cell - 1], outline=GOAL + (255,), width=w)
    return img


def status(rec: dict, task: int, t: int) -> tuple[str, tuple]:
    T = len(rec["frames"]) - 1
    t = min(t, T)
    if rec["done"][t, task]:
        moves = int(np.argmax(rec["done"][:, task]))
        return (f"reached in {moves} move{'s' if moves != 1 else ''}" if moves else "starts on the goal"), GOOD
    if t >= BUDGET or t == T:
        return "not reached", INK2
    return "planning", INK2


def frame_level(rec: dict, t: int, n_tasks: int = 8, cols: int = 4) -> Image.Image:
    scale, gap, margin, label = 4, 22, 36, 34
    pw = 72 * scale
    rows = (n_tasks + cols - 1) // cols
    W = 2 * margin + cols * pw + (cols - 1) * gap
    head, foot = 128, 62
    H = head + rows * (label + pw) + (rows - 1) * gap + foot
    W, H = W + W % 2, H + H % 2
    img = Image.new("RGB", (W, H), SURFACE)
    d = ImageDraw.Draw(img)
    lv = rec["level"]
    d.text((margin, 26), f"Small JEPA on Grid9  {lv.upper()} {NAMES[lv].lower()}", font=font(30, True), fill=INK)
    d.text((margin, 70), TASK[lv], font=font(17), fill=INK2)
    d.text((margin, 94), f"The first {n_tasks} of the 50 test tasks · training seed {rec['seed']} · CEM planning in the "
           "model's 64-number latent, one move at a time", font=font(15), fill=INK2)
    shown = min(t, len(rec["frames"]) - 1)
    reached = int(rec["done"][shown, :n_tasks].sum())
    right = W - margin
    big = f"{reached} / {n_tasks} reached"
    d.text((right - d.textlength(big, font=font(26, True)), 28), big, font=font(26, True), fill=INK)
    all50 = f"all 50 tasks in this replay: {int(rec['success'].sum())} reached ({100 * rec['success'].mean():.0f}%)"
    d.text((right - d.textlength(all50, font=font(15)), 70), all50, font=font(15), fill=INK2)
    for k in range(n_tasks):
        r, c = divmod(k, cols)
        x = margin + c * (pw + gap)
        y = head + r * (label + pw + gap)
        text, colour = status(rec, k, t)
        d.text((x, y + 6), f"Task {k + 1}", font=font(16, True), fill=INK)
        d.text((x + pw - d.textlength(text, font=font(15)), y + 7), text, font=font(15), fill=colour)
        img.paste(panel(rec, k, t, scale), (x, y + label))
        ok = rec["done"][shown, k]
        d.rectangle([x - 3, y + label - 3, x + pw + 2, y + label + pw + 2], outline=GOOD if ok else RULE, width=3 if ok else 1)
    move = f"Move {min(t, BUDGET)} of at most {BUDGET}"
    d.text((margin, H - foot + 20), move, font=font(17, True), fill=INK)
    legend(d, rec["level"], right, H - foot + 22)
    return img


def legend(d: ImageDraw.ImageDraw, level: str | None, right: int, y: int) -> None:
    """Right-aligned key: agent, goal cell, and the level's own objects."""
    items = [("disc", (38, 110, 235), "agent"), ("box", GOAL, "goal cell")]
    if level in (None, "l3"):
        items.append(("square", (46, 175, 92), "block (L3)" if level is None else "block"))
    if level in (None, "l2"):
        items.append(("square", (230, 75, 55), "distractor (L2)" if level is None else "distractor"))
    f = font(15)
    widths = [18 + 8 + d.textlength(lab, font=f) for _, _, lab in items]
    x = right - sum(widths) - 22 * (len(items) - 1)
    for (kind, colour, lab), w in zip(items, widths):
        if kind == "disc":
            d.ellipse([x, y, x + 16, y + 16], fill=colour)
        elif kind == "box":
            d.rectangle([x, y, x + 16, y + 16], outline=colour, width=3)
        else:
            d.rectangle([x + 1, y + 1, x + 15, y + 15], fill=colour)
        d.text((x + 26, y - 1), lab, font=f, fill=INK2)
        x += w + 22


def frame_overview(recs: list[dict], t: int, n_tasks: int = 4) -> Image.Image:
    scale, inner, gap, margin, label = 2, 10, 34, 34, 34
    pw = 72 * scale
    block = 2 * pw + inner
    W = 2 * margin + 3 * block + 2 * gap
    head, foot = 96, 58
    H = head + 2 * (label + block) + gap + foot
    W, H = W + W % 2, H + H % 2
    img = Image.new("RGB", (W, H), SURFACE)
    d = ImageDraw.Draw(img)
    d.text((margin, 24), "Small JEPA plans on the six Grid9 levels", font=font(26, True), fill=INK)
    d.text((margin, 62), f"The first {n_tasks} of the 50 test tasks per level · training seed {recs[0]['seed']} · a 4.0M-parameter "
           "CNN + MLP world model trained with SIGReg", font=font(14), fill=INK2)
    for i, rec in enumerate(recs):
        r, c = divmod(i, 3)
        x0 = margin + c * (block + gap)
        y0 = head + r * (label + block + gap)
        lv = rec["level"]
        shown = min(t, len(rec["frames"]) - 1)
        reached = int(rec["done"][shown, :n_tasks].sum())
        d.text((x0, y0 + 6), f"{lv.upper()} {NAMES[lv].lower()}", font=font(16, True), fill=INK)
        cnt = f"{reached}/{n_tasks} reached"
        d.text((x0 + block - d.textlength(cnt, font=font(14)), y0 + 8), cnt, font=font(14), fill=GOOD if reached else INK2)
        for k in range(n_tasks):
            rr, cc = divmod(k, 2)
            x = x0 + cc * (pw + inner)
            y = y0 + label + rr * (pw + inner)
            img.paste(panel(rec, k, t, scale), (x, y))
            ok = rec["done"][shown, k]
            d.rectangle([x - 2, y - 2, x + pw + 1, y + pw + 1], outline=GOOD if ok else RULE, width=3 if ok else 1)
    d.text((margin, H - foot + 20), f"Move {min(t, BUDGET)} of at most {BUDGET}", font=font(16, True), fill=INK)
    d.text((margin + 190, H - foot + 21), "green frame: goal reached", font=font(14), fill=INK2)
    legend(d, None, W - margin, H - foot + 21)
    return img


# ----------------------------------------------------------------------------------------------- writing


def write(frames: list[Image.Image], last_move: int, out: Path) -> None:
    """MP4 at 12 frames a second and a GIF with one frame per move: 1.5 s on the start, 0.45 s a move, 2.5 s on the end."""
    import imageio.v2 as imageio

    hold = [18] + [5] * (len(frames) - 2) + [30] if len(frames) > 1 else [30]
    with imageio.get_writer(out.with_suffix(".mp4"), fps=12, codec="libx264", quality=8, pixelformat="yuv420p",
                            macro_block_size=2, ffmpeg_log_level="error") as w:
        for f, n in zip(frames, hold):
            a = np.asarray(f)
            for _ in range(n):
                w.append_data(a)
    durations = [1500] + [450] * (len(frames) - 2) + [2500] if len(frames) > 1 else [2500]
    pal = [f.convert("P", palette=Image.ADAPTIVE, colors=128) for f in frames]
    pal[0].save(out.with_suffix(".gif"), save_all=True, append_images=pal[1:], duration=durations, loop=0, optimize=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default="runs", help="folder with <level>_s<seed>/model.pt")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", default="results/videos")
    p.add_argument("--tasks", type=int, default=8, help="tasks per level video")
    p.add_argument("--replays-only", action="store_true", help="only replay and save replay_<level>.npz in --out")
    p.add_argument("--from-replays", default=None, help="draw from the replay_<level>.npz files in this folder")
    a = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    recs = []
    for lv in LEVELS:
        if a.from_replays:
            z = np.load(Path(a.from_replays) / f"replay_{lv}.npz")
            rec = {k: z[k] for k in z.files}
            rec["level"], rec["seed"] = str(rec["level"]), int(rec["seed"])
        else:
            rec = replay(Path(a.runs) / f"{lv}_s{a.seed}" / "model.pt", device)
            np.savez_compressed(out / f"replay_{lv}.npz", **{k: v for k, v in rec.items() if k != "level"}, level=lv,
                                device=torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu")
        recs.append(rec)
        print(f"{lv}: {int(rec['success'].sum())}/50 reached in this replay; first {a.tasks}: "
              f"{''.join('Y' if s else '.' for s in rec['success'][:a.tasks])}", flush=True)
        if a.replays_only:
            continue
        last = int(min(rec["steps"][: a.tasks].max(), BUDGET))
        write([frame_level(rec, t, a.tasks) for t in range(last + 1)], last, out / f"grid9_{lv}")
    if a.replays_only:
        print("replays written to", out)
        return
    last = int(min(max(r["steps"][:4].max() for r in recs), BUDGET))
    write([frame_overview(recs, t) for t in range(last + 1)], last, out / "grid9_overview")
    print("written to", out)


if __name__ == "__main__":
    main()
