# Small JEPA

**Small JEPA** is a small latent world model on the six levels of
[CleanJepa](https://github.com/HappyFox001/CleanJepa)'s Grid9 benchmark: a four-layer CNN encoder and an MLP
predictor, 4.0M parameters, trained with a prediction loss and SIGReg for about 50 seconds per level, and scored
with CleanJepa's own planning evaluation. It is a JEPA with actions: the current and the next frame go through
one encoder, and the predictor works on the latents, with no decoder. The post about it:
[Small JEPA: A 4M-Parameter World Model on Grid9](https://pratik-ingle.github.io/writing/small-jepa/).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/grid9_dark.png">
  <img src="results/grid9_light.png" alt="Grid9 planning success by level: Small JEPA (mean of 3 seeds) beside CleanJepa's eight published rows and random moves">
</picture>

Averaged over the six levels it plans **74.4 ± 3.1%** of the test tasks (three training seeds). The eight
rows CleanJepa publishes (seven models, INTACT scored with two planners) reach 40.3 to 66.0 (one seed each). This is not a controlled comparison: read
[what it does and does not show](#what-the-comparison-does-and-does-not-show) before quoting it.

## Watch it plan

![Small JEPA planning on the six Grid9 levels: the first 4 of the 50 test tasks per level, move by move](results/videos/grid9_overview.gif)

The first 4 of the 50 test tasks of each level, move by move, with the weights of training seed 1. Each panel is
the 72 × 72 frame the model sees, the goal cell outlined, a faint trail of where the agent (L3: the block) has
been, and a green frame once the goal is reached. Videos of the first 8 tasks of each level:
[L0](results/videos/grid9_l0.mp4), [L1](results/videos/grid9_l1.mp4), [L2](results/videos/grid9_l2.mp4),
[L3](results/videos/grid9_l3.mp4), [L4](results/videos/grid9_l4.mp4), [L5](results/videos/grid9_l5.mp4)
(also as GIFs beside them). They replay CleanJepa's evaluation on the GPU the results were made on, and every
task's outcome equals the result files of seed 1 (`results/<level>_s1.json`); `scripts/make_videos.py` makes
them from trained weights.

## Results

Success in % of the 50 test tasks of each level. Small JEPA: mean ± sample standard deviation over training
seeds 1–3. Every other row: CleanJepa's published numbers of 2026-12-06, one seed each
([results/cleanjepa_published.json](results/cleanjepa_published.json) names the source). Best of each column
in **bold**, second <u>underlined</u>.

| Model | L0 empty | L1 maze | L2 distractor | L3 push | L4 stochastic | L5 wind | Six-level mean |
|---|---|---|---|---|---|---|---|
| Small JEPA (this repo) | 74.0 ± 10.0 | **84.7 ± 6.1** | 32.0 ± 2.0 | **94.7 ± 3.1** | **88.0 ± 2.0** | 73.3 ± 1.2 | **74.4 ± 3.1** |
| LeWM | 32 | 64 | <u>34</u> | 24 | 76 | 66 | 49.3 |
| LpWM | 22 | 50 | 26 | 26 | <u>86</u> | 68 | 46.3 |
| DINO-WM | **88** | 70 | **62** | 20 | 76 | <u>80</u> | <u>66.0</u> |
| VICReg WM | 42 | 50 | 24 | 20 | 64 | 60 | 43.3 |
| Token WM | <u>84</u> | 52 | 16 | 6 | 78 | 50 | 47.7 |
| SADL | 38 | 48 | 24 | 18 | 52 | 62 | 40.3 |
| INTACT (CEM) | 34 | <u>72</u> | 24 | <u>56</u> | 78 | 60 | 54.0 |
| INTACT (direct) | 30 | 36 | 2 | 8 | <u>86</u> | **100** | 43.7 |
| Random moves | 20 | 16 | 16 | 8 | 6 | 34 | 16.7 |

- **Highest on L1 maze and L3 push.** On L4 stochastic it ties the best published rows: 88.0 against the 86 of
  LpWM and of INTACT (direct), a difference of one task (2 points); one of the three seeds reads 86.
- **Third on L0 empty and L5 wind.** DINO-WM (88) and Token WM (84) are ahead on L0; INTACT (direct), which
  plans every task (100), and DINO-WM (80) on L5.
- **L2 distractor is this model's weak level:** 32% against 16% for random moves; LeWM is one task ahead (34)
  and DINO-WM far ahead (62).
- **The six-level mean of each seed** is 77.0, 75.3 and 71.0; the highest published mean is DINO-WM's 66.0.

Per-seed numbers are in [results/table.md](results/table.md), the table above in
[results/comparison.md](results/comparison.md). Every run's result file, in CleanJepa's `cleanjepa.result/v1`
format with the success of each of the 50 tasks, is in [results/](results/).

The same results as columns, beside every model CleanJepa publishes (the two INTACT columns share a colour; the
hatched one plans with its direct planner) and random moves:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/grid9_columns_dark.png">
  <img src="results/grid9_columns_light.png" alt="Grid9 planning success by level as columns: Small JEPA (mean of 3 seeds, with whiskers) beside the eight rows CleanJepa publishes, and random moves">
</picture>

## Other settings

The results above use 30 epochs, a predictor of 1,024 hidden units and a SIGReg weight of 0.025. Each of the
three was also changed on its own, and the epochs and the weight together, with seeds 1–3. Success in %, mean ±
sample standard deviation; best of each row in **bold**, and in the first table the second <u>underlined</u>.

**Epochs and SIGReg weight** (1,024 units; all four columns trained and evaluated on an RTX 4070 SUPER):

| Level | 10 epochs, weight 0.025 | 30 epochs, weight 0.025 | 10 epochs, weight 0.00791 | 30 epochs, weight 0.00791 |
|---|---|---|---|---|
| L0 empty | <u>80.0 ± 3.5</u> | 73.3 ± 6.1 | 77.3 ± 5.8 | **81.3 ± 4.2** |
| L1 maze | <u>89.3 ± 3.1</u> | **90.0 ± 4.0** | 80.0 ± 3.5 | 86.0 ± 3.5 |
| L2 distractor | <u>30.0 ± 5.3</u> | <u>30.0 ± 6.9</u> | 29.3 ± 6.1 | **31.3 ± 6.4** |
| L3 push | 64.7 ± 9.9 | <u>88.7 ± 1.2</u> | 60.0 ± 7.2 | **94.0 ± 2.0** |
| L4 stochastic | <u>83.3 ± 1.2</u> | **86.0 ± 5.3** | 82.0 ± 6.0 | 80.7 ± 5.0 |
| L5 wind | 68.7 ± 6.1 | 71.3 ± 4.2 | **75.3 ± 6.4** | <u>72.0 ± 2.0</u> |
| **Six-level mean** | 69.3 ± 3.2 | <u>73.2 ± 0.8</u> | 67.3 ± 1.5 | **74.2 ± 2.0** |

- **10 against 30 epochs** (weight 0.025): the six-level mean goes from 69.3 to 73.2, and nearly all of that is
  L3 push (64.7 to 88.7). CleanJepa's recipes train for 10 epochs; 10 epochs here are 2,070 updates.
- **Weight 0.00791 against 0.025:** 1.0 point ahead on the six-level mean at 30 epochs, 2.0 points behind at 10.
  0.00791 is the weight that a search picked in an earlier, private version of this code, which differed in a
  few details, a 512-unit predictor among them (14 weights, one seed, validation tasks that exclude the test
  tasks). That search is not in this repo; the runs at both weights are.
- **Folders:** [results_epochs/10](results_epochs/10), [results_epochs/30](results_epochs/30),
  [results_weight00791/10](results_weight00791/10) and [results_weight00791/30](results_weight00791/30).

The same runs as columns, one figure per SIGReg weight, 10 and 30 epochs side by side, beside every published model:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results_epochs/grid9_columns_weight0025_dark.png">
  <img src="results_epochs/grid9_columns_weight0025_light.png" alt="Grid9 planning success by level with SIGReg weight 0.025: Small JEPA at 10 and 30 epochs beside the eight rows CleanJepa publishes, and random moves">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results_weight00791/grid9_columns_weight00791_dark.png">
  <img src="results_weight00791/grid9_columns_weight00791_light.png" alt="Grid9 planning success by level with SIGReg weight 0.00791: Small JEPA at 10 and 30 epochs beside the eight rows CleanJepa publishes, and random moves">
</picture>

**Predictor width** (30 epochs, weight 0.025; both columns trained and evaluated on an NVIDIA A30; the 1,024
column is the result of the first table):

| Level | 512 units | 1,024 units |
|---|---|---|
| L0 empty | 73.3 ± 2.3 | **74.0 ± 10.0** |
| L1 maze | **86.7 ± 3.1** | 84.7 ± 6.1 |
| L2 distractor | 25.3 ± 7.0 | **32.0 ± 2.0** |
| L3 push | 79.3 ± 2.3 | **94.7 ± 3.1** |
| L4 stochastic | 85.3 ± 4.2 | **88.0 ± 2.0** |
| L5 wind | **76.7 ± 6.1** | 73.3 ± 1.2 |
| **Six-level mean** | 71.1 ± 0.7 | **74.4 ± 3.1** |

The 512-unit runs are in [results_pred512/](results_pred512/). The width is the one setting that was chosen with
the test tasks in view (see [below](#what-the-comparison-does-and-does-not-show)).

Every setting is a flag of the training script, passed after `--`:

```bash
python scripts/run_all.py --runs runs_e10 --results results_rerun_e10 -- --epochs 10
```

```bash
python scripts/run_all.py --runs runs_w00791 --results results_rerun_w00791 -- --sigreg-weight 0.00791
```

```bash
python scripts/run_all.py --runs runs_pred512 --results results_rerun_pred512 -- --pred-hidden 512
```

## The model and the recipe

```
frame (3, 72, 72) -> 4 convolutions of stride 2 -> MLP -> z (64 numbers)
(z, move)         -> MLP, 2 hidden layers of 1,024  -> the next z
```

- **Layers:** every convolution and every hidden layer is followed by batch normalisation and a ReLU; the two
  output layers are plain linear layers.
- **Loss:** mean squared error between the predicted and the encoded next latent, plus 0.025 × SIGReg on the
  latents of the two time steps. No stop-gradient, no EMA copy, no decoder.
- **SIGReg** is CleanJepa's implementation (`cleanjepa.SIGReg`), with 1,024 random projections.
- **Training:** batches of 256 transitions, AdamW (learning rate 1e-3, weight decay 0.05 on weights), one epoch
  of warm-up, cosine decay, 30 epochs (6,210 updates), bf16 autocast. The level's 60,000 frames sit on the GPU.
- **Size and time:** 4.01M parameters. On one NVIDIA A30, 1.6 s an epoch and 50 s of training per level; one
  planning step for all 50 tasks takes 33 to 39 ms. The 18 runs behind the table, training and evaluation,
  took about 19 minutes.
- **Size of the other models:** 17.2M to 20.8M parameters for the models CleanJepa trains from scratch (as its
  training logs print), and 48.11M for DINO-WM: 26.05M trained and 22.06M in its frozen, pre-trained encoder.
  CleanJepa publishes no training log for DINO-WM, so that size is computed from its recipe.
  [results/model_sizes.json](results/model_sizes.json) lists each size with its source, and
  `python scripts/count_parameters.py` counts Small JEPA and CleanJepa's LeWM, LpWM and DINO-WM part by part.
- **Evaluation:** CleanJepa's, unchanged, with the Grid9 defaults of its `recipes/eval_plan.py`: 50 test tasks
  per level (task seed 0), CEM with 200 samples, 5 rounds and plans of 8 steps, one move executed before
  planning again, a budget of 25 moves. The planner's cost is the squared distance between the last predicted
  latent and the goal frame's latent.

The whole model is [small_wm/model.py](small_wm/model.py) (under 60 lines) and the whole recipe is
[small_wm/train.py](small_wm/train.py).

## Run it

```bash
pip install -r requirements.txt
```

One level, one seed (the level's file is downloaded from the Hugging Face Hub on first use):

```bash
python -m small_wm.train --level l1 --seed 1 --out runs/l1_s1
```

```bash
python -m small_wm.evaluate --ckpt runs/l1_s1/model.pt --out runs/l1_s1/result.json
```

Everything behind the table and the figure: six levels, seeds 1–3. The shipped result files are in
`results/`, and a run whose result file exists is skipped, so a rerun goes to a folder of its own:

```bash
python scripts/run_all.py --runs runs --results results_rerun
```

```bash
python scripts/make_table.py results_rerun > results_rerun/table.md
```

```bash
python scripts/plot.py results_rerun
```

The results here were made with Python 3.12, torch 2.5.1 (CUDA 12.1) and CleanJepa at commit `2fe4e74`, which
`requirements.txt` pins. Training is not bit-reproducible (bf16 autocast, cuDNN autotuning), so a rerun gives
numbers near these, not these.

Two notes on the shipped result files. The runs read local copies of the six level files (`--data`), which is
why their `data_source` is empty; the copies hold the same frames and actions as the files on the Hub (checked
for all six levels). And the machine's absolute
paths in `provenance.argv` were made relative; nothing else in the files was changed.

## What the comparison does and does not show

It shows that a small, plain network trained for under a minute per level (on an A30) reaches these success
rates on Grid9. It does not show that small networks are better in general, and it does not show which difference
between the systems matters, because they differ in many things at once:

| | Small JEPA (this repo) | CleanJepa's LeWM recipe (`train_wm.py --preset lewm`) |
|---|---|---|
| Encoder | 4 convolutions and an MLP | ViT, patch size 14 |
| Predictor | MLP, 2 hidden layers of 1,024 | transformer, 6 layers |
| Parameters | 4.01M | 17.92M (as its trainer prints) |
| Input | the stored 72 × 72 frames | frames resized to 224 × 224 |
| Frames the model sees | 1 | 3 |
| Latent | 64 numbers | 192 numbers |
| Training | 30 epochs, batch 256, learning rate 1e-3 | 10 epochs, batch 128, learning rate 5e-5 |
| SIGReg weight | 0.025 | 0.09 |

LpWM and VICReg WM are that recipe with another regularizer (RDMReg, VICReg) and SADL adds a loss to it; Token
WM predicts patch tokens; DINO-WM uses a frozen DINOv2 encoder; INTACT adds an actor, and INTACT (direct) plans
with that actor instead of searching.

Other things to keep in mind:

- **One seed against three.** The published rows are one training seed each. Seeds differ by up to 20 points
  on one level here (L0: 84, 74, 64).
- **50 tasks per level,** so one task is 2 points.
- **The published numbers are CleanJepa's, not reruns.** LeWM, LpWM and DINO-WM were evaluated with an earlier
  version of its evaluation script (the same tasks and planner settings, with different random draws in the
  planner); the five rows added on 2026-12-06 with its current one, whose Grid9 settings this repo's
  evaluation follows.
- **Our own reruns of two of them differ from the published seeds.** We reran CleanJepa's LeWM and LpWM recipes
  for seeds 1–3 at the pinned commit on an A100. Six-level means: LeWM 42.2 ± 0.4 (published 49.3), LpWM
  49.2 ± 5.7 (published 46.3). In that rerun LpWM is above Small JEPA on L2 distractor (35.3 ± 7.0 against
  32.0) and one task above it on L5 wind (75.3 ± 5.0 against 73.3). Those runs are not in this repo.
- **The predictor was chosen with these test tasks in view.** Before fixing 2 hidden layers of 1,024 units we
  had tried four predictors on them, 512 units among them, and kept the one with the highest six-level mean.
  With 512 units (3.15M parameters) this repo's code reads 71.1 ± 0.7, 3.3 points below 1,024. The gap is
  mostly L3 push (79.3 against 94.7) and L2 distractor (25.3 against 32.0); 512 is ahead on L5 wind (76.7
  against 73.3). Each of its seeds (71.7, 71.3, 70.3) is still above the highest published mean, 66.0. Those
  18 runs, made on the same A30, are in [results_pred512/](results_pred512/).
- **The rest of the recipe was fixed before any Grid9 run.** The SIGReg weight (0.025), the 30 epochs and the
  other settings come from another task. [Other settings](#other-settings) shows 10 epochs and a second
  weight. Both weights were later also read on the test tasks in the private version of this code, and the
  weight was left where it was.
- **Grid9 is a small benchmark:** 9 × 9 grid worlds seen as 72 × 72 frames.
- **Two GPU types.** The runs in `results/` and `results_pred512/` were trained and evaluated on an NVIDIA A30,
  those in `results_epochs/` and `results_weight00791/` on an RTX 4070 SUPER. The default setting reads
  74.4 ± 3.1 on the first and 73.2 ± 0.8 on the second. Each comparison of two settings above is between runs
  of one card.

## Files

| Path | What it holds |
|---|---|
| `small_wm/model.py` | the encoder and the predictor |
| `small_wm/data.py` | loads a level onto the GPU, with CleanJepa's episode split and action scaling |
| `small_wm/train.py` | the training recipe |
| `small_wm/evaluate.py` | CleanJepa's planning evaluation around this model |
| `scripts/run_all.py` | trains and evaluates every level and seed |
| `scripts/make_table.py` | the tables and `summary.json` |
| `scripts/plot.py` | the figure |
| `scripts/plot_columns.py` | the same results as columns, beside every published model |
| `scripts/make_videos.py` | the videos: replays the evaluation with trained weights and draws every move |
| `scripts/count_parameters.py` | the parameters of Small JEPA and of CleanJepa's LeWM, LpWM and DINO-WM, part by part |
| `results/` | one result file per run, the tables, the figure, CleanJepa's published numbers, the model sizes |
| `results/videos/` | the videos, MP4 and GIF: the six levels together, and each level |
| `results_pred512/` | the same 18 runs with a predictor of 512 hidden units |
| `results_epochs/10`, `results_epochs/30` | the same 18 runs for 10 and for 30 epochs, on an RTX 4070 SUPER |
| `results_weight00791/10`, `results_weight00791/30` | those two with a SIGReg weight of 0.00791 |

## Credits

- **[CleanJepa](https://github.com/HappyFox001/CleanJepa)** (MIT): the Grid9 levels and data, the simulator,
  the CEM planner, the evaluation, the SIGReg implementation and the published numbers shown here.
- **SIGReg** is from [LeJEPA](https://arxiv.org/abs/2511.08544); training a world model end to end with a
  prediction loss and SIGReg is [LeWM](https://arxiv.org/abs/2603.19312). The loss here is that one, on a much
  smaller network. Nothing in this repo is a new method.
- The other models in the figure, as implemented and reported by CleanJepa:
  [LpWM](https://arxiv.org/abs/2608.22764), [DINO-WM](https://arxiv.org/abs/2411.04983),
  [VICReg](https://arxiv.org/abs/2105.04906), [SADL](https://arxiv.org/abs/2611.21596) and
  [INTACT](https://arxiv.org/abs/2607.26056).

## Citation

If you use this code or its results, please cite the post that describes them,
[Small JEPA: A 4M-Parameter World Model on Grid9](https://pratik-ingle.github.io/writing/small-jepa/):

```bibtex
@misc{ingle2026smalljepa,
  title  = {{Small JEPA: A 4M-Parameter World Model on Grid9}},
  author = {Ingle, Pratik},
  year   = {2026},
  url    = {https://pratik-ingle.github.io/writing/small-jepa/},
  note   = {Blog post}
}
```

The benchmark, the evaluation and the published numbers are CleanJepa's and the loss is LeWM's, so please cite
[CleanJepa](https://github.com/HappyFox001/CleanJepa#citation) and
[its post on Grid9](https://happyfox.dev/blog/the-first-exam-for-world-models/#citation),
[LeWM](https://arxiv.org/abs/2603.19312) and [LeJEPA](https://arxiv.org/abs/2511.08544) with it.

## License

[MIT](LICENSE)
