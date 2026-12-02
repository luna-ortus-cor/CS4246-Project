# Findings: five PPO setups on Push-T

Five ways of learning Push-T with PPO, each trained on five seeds: two hierarchies (a macro-command planner and a continuous-subgoal planner), each with its worker in the T's own frame or in the world frame, and one flat network. All 25 models are in [`models/`](../models), and every number below can be reproduced from this repository (see [Reproducing](#reproducing)).

**Bottom line.** The continuous-subgoal hierarchy with a T-frame worker is the best setup: 96.8% success on our 200-episode evaluation and 95.0% on the benchmark's 500 held-out test episodes. Macro-command with a T-frame worker matches it on our evaluation (95.9%) but drops to 82.7% on the benchmark, because it is slower and the benchmark allows half the time. Putting the worker in the T's frame is the most important single choice: it beats the world frame on every seed, in both hierarchies, on both evaluations. The flat network learns but depends heavily on the seed (45–98% on the benchmark).

## The five setups

| Setup | Models | What the planner decides | What acts every env step |
|---|---|---|---|
| Macro, T frame | `models/macro/macro-v2-s<seed>-ext` | One of 26 macro-commands (`commands-v1`), categorical policy | Worker, inputs and action in the T's frame |
| Macro, world frame | `models/macro/macro-v3-s<seed>-ext` | Same as above | Worker, inputs and action in the world frame |
| Continuous, T frame | `models/subgoal/subgoal-v2-s<seed>-ext` | A target pose up to ±40 px and ±30° away, Gaussian policy | Worker, inputs and action in the T's frame |
| Continuous, world frame | `models/subgoal/subgoal-v3-s<seed>-ext` | Same as above | Worker, inputs and action in the world frame |
| Flat, world frame | `models/flat/flat-v4-s<seed>-ext` | No planner | One network moves the pusher up to 50 px, world frame |

Within a hierarchy, the two frames differ only in the frame of the worker's inputs and action; planners, rewards and budgets are identical. A worker runs each command or target for up to 30 env steps.

**Training.** Every setup gets the same reward and the same budget of 81.6M env steps, counting every step simulated for training. A hierarchy spends 48.0M on its worker, then 33.6M on its planner over the frozen worker. All runs were first trained to 46.4M (24.0M worker, 22.4M planner) and then extended from there; the graphs mark where the extension starts. Networks are 256×256 actor and critic everywhere. Seeds 0–4 set every random draw of a run, and the same seed number gives the same seeds in every setup, so setups are compared seed by seed.

**Evaluation.** Each model was scored two ways, each with deterministic and with sampled actions:

- **Our evaluation**: 200 episodes with random goals and a 600-step limit (seeds 3000–3199). This is how the runs were compared during the project.
- **The benchmark**: the team's frozen `bench-v1` test split, 500 episodes (seeds 100,000–100,499) with a fixed goal and a 300-step limit, contained physics. No model was trained or tuned on these seeds. Results are in [`results/`](../results).

## Results at a glance

Success rate, deterministic actions, mean ± standard deviation over the five seeds:

| Setup | Our evaluation | (at 46.4M) | Benchmark test | Benchmark, sampled | Steps per episode | Worker's command success |
|---|---|---|---|---|---|---|
| Continuous, T frame | **96.8 ± 2.7** | 82.0 | **95.0 ± 5.2** | **94.3 ± 8.3** | **157** | 0.65–0.96 |
| Macro, T frame | 95.9 ± 2.8 | 94.5 | 82.7 ± 8.5 | 80.1 ± 8.0 | 208 | 0.90–0.92 |
| Continuous, world frame | 90.2 ± 2.5 | 80.6 | 81.9 ± 7.1 | 65.4 ± 9.2 | 288 | 0.25–0.33 |
| Flat, world frame | 82.4 ± 14.1 | 61.4 | 73.2 ± 23.3 | 73.7 ± 22.0 | 296 | – |
| Macro, world frame | 58.8 ± 4.9 | 61.4 | 35.4 ± 6.9 | 34.8 ± 6.7 | 430 | 0.49–0.54 |

Steps per episode are from our evaluation, failures included (limit 600). Command success is the share of commands or targets each worker completed over its last 20 training updates, one value per seed.

![Benchmark success per seed for the five setups, deterministic and sampled actions](benchmark_test.png)

*Benchmark success on the 500 test episodes: one dot per seed, the dash is the mean.*

![Success on our 200-episode evaluation at 46.4M and 81.6M env steps, one line per seed](success_46M_vs_82M.png)

*Our 200-episode evaluation (labelled "test success" in the image) at 46.4M (left of each pair) and 81.6M env steps (right), one line per seed.*

![Reward and total loss over training, one graph per role and model, seeds of each frame overlaid](training_curves.png)

*Reward (top) and total PPO loss (bottom) over training, against env steps. Blue is the T frame, orange the world frame, one line per seed, smoothed over 20 updates. The dotted line is where the extension from 46.4M starts. Rewards can only be compared within a graph, since each role has its own reward.*

## Macro-command hierarchy, T-frame worker

**How it works.** The planner picks one of 26 macro-commands: a move of the T in one of 8 directions, a clockwise or counterclockwise turn, or both, of up to 60 px and 30° and never past the goal. The worker pushes the T to carry out that command, seeing the error in the T's own frame.

**Training.** This setup learns fastest. Its worker's reward levels off at about 6.0–6.2 within ~20M env steps (graph 1), and its planner's reward reaches 17–18 early (graph 3). The extension changed little: the five workers finish at 0.90–0.92 command success, against 0.86–0.91 at 24M.

**Results.**
- Our evaluation: 95.9 ± 2.8% (seeds 0–4: 97.5, 91.0, 97.0, 96.0, 98.0), sampled 96.4%, in 208 steps per episode. At 46.4M it already had 94.5%, so the extra 35M env steps added nothing measurable (+1.4 points, better on 3 of 5 seeds, p = 0.58).
- Benchmark: 82.7 ± 8.5% (89.0, 88.4, 74.2, 72.6, 89.2), sampled 80.1%.

**Takeaways.** This is the most budget-efficient setup: it was near its best at half the budget, and its seeds agree closely. Its weakness is speed. It needs about 30% more steps than the continuous T-frame setup, so a 300-step limit costs it far more: recounting our own evaluation with only the successes inside 300 steps gives 80.7%, which matches its benchmark score.

**Run it:** `uv run cs5446-project --agent hierarchical --planner neural --worker neural --planner-checkpoint models/macro/macro-v2-s0-ext --worker-checkpoint models/macro/macro-v2-s0-ext`

## Macro-command hierarchy, world-frame worker

**How it works.** Identical to the setup above, except that the worker sees and acts in the world frame.

**Training.** The worker plateaus early at a reward of about 4.5 and completes only about half of its commands (0.49–0.54), on every seed. Its planner levels off at a reward of about 13–14, against 17–18 for the T-frame planners. Neither moved during the extension (0.51–0.52 command success at 24M).

**Results.**
- Our evaluation: 58.8 ± 4.9% (55.0, 59.0, 67.0, 58.0, 55.0), sampled 59.2%, in 430 steps per episode. At 46.4M it had 61.4% (−2.6, p = 0.46).
- Benchmark: 35.4 ± 6.9% (27.0, 31.4, 41.2, 43.6, 33.8), sampled 34.8%.

**Takeaways.** This is the weakest setup. A worker that fails half its commands leaves the planner re-issuing commands, which doubles the episode length and often runs out of time. The planner cannot make up for an unreliable worker, and more training does not fix the worker. The T frame beats it on every seed: by 37.1 points on our evaluation (p = 0.0002) and 47.3 on the benchmark (p = 0.002).

**Run it:** `uv run cs5446-project --agent hierarchical --planner neural --worker neural --planner-checkpoint models/macro/macro-v3-s0-ext --worker-checkpoint models/macro/macro-v3-s0-ext`

## Continuous-subgoal hierarchy, T-frame worker

**How it works.** The planner outputs a target pose for the T, up to ±40 px and ±30° from where it is, and the worker pushes the T to that pose within 30 env steps or until it is within 3 px and 2°, seeing the error in the T's frame.

**Training.** This worker learns more slowly than the macro worker, and was still improving at 24M (graph 2). Four seeds reach a reward of about 3.5–3.8 and 0.91–0.96 target success. Seed 2 lagged throughout and was still rising at 48M, finishing at 0.65 target success. The planners on the other four seeds reach a reward of about 18.2–18.6 (graph 4). Seed 2's planner jumped from 9.0 to 12.0 within three updates of switching to the extended worker, and finished at 16.5.

**Results.**
- Our evaluation: 96.8 ± 2.7% (97.0, 95.5, 93.0, 99.5, 99.0), sampled 98.4%, in 157 steps per episode, the fastest of the five. At 46.4M it had 82.0%, dragged down by seed 2 at 27%; all five seeds improved.
- Benchmark: 95.0 ± 5.2% (98.0, 96.4, 85.8, 98.6, 96.2), sampled 94.3%. Seed 2 is still the weakest.

**What fixed seed 2.** We swapped models between the 46.4M and 81.6M runs. With the old planner and old worker, seed 2 scored 27.0%. The new worker under the old planner gave 59.0%, the new planner over the old worker 25.5%, and both new 93.0%. It needed the better worker, and then a planner trained on that worker; neither alone was enough. (This swap test used the 46.4M models, which are no longer kept; the numbers above are as recorded.)

**Takeaways.** This is the best setup overall. It is level with macro T on our evaluation (0.9 points apart, p = 0.58), but on the benchmark it beats macro T on all five seeds by 12.3 points (p = 0.025), because it finishes in fewer steps. Its cost is budget: it needs the full 81.6M to get there, where macro T was near its best at 46.4M, and an unlucky seed can lag for a long time.

**Run it:** `uv run cs5446-project --agent subgoal_hier --checkpoint models/subgoal/subgoal-v2-s0-ext`

## Continuous-subgoal hierarchy, world-frame worker

**How it works.** Identical to the setup above, except that the worker sees and acts in the world frame.

**Training.** The worker reaches only 0.25–0.33 of its targets (reward about 1.3–1.7), yet its planner still learns to succeed by setting many small targets and re-planning. Three of the five planners were still clearly improving when the budget ended (reward gains of +0.62 to +0.86 over the last 15% of training), so this setup would probably gain from more planner training.

**Results.**
- Our evaluation: 90.2 ± 2.5% (91.5, 91.5, 86.0, 90.0, 92.0), sampled 91.6%, in 288 steps per episode. At 46.4M it had 80.6%; the biggest gain was with sampled actions, from 62.7% to 91.6% on all five seeds (p = 0.010).
- Benchmark: 81.9 ± 7.1% (75.4, 92.4, 79.4, 85.6, 76.6), sampled 65.4 ± 9.2%.

**What the extra training changed.** Swapping models between the 46.4M and 81.6M runs shows that its sampled-action gain came mostly from the planner: the new planner over the old worker went from 62.7% to 82.1% (+19.4, all five seeds, p = 0.018), the new worker under the old planner only to 70.5%.

**Takeaways.** Re-planning lets a weak worker reach a decent success rate, but slowly and with less margin. It falls further than any other setup when actions are sampled on the benchmark (81.9% to 65.4%); why is untested. The T frame beats it on every seed: by 6.6 points on our evaluation (p = 0.002) and 13.1 on the benchmark (p = 0.022).

**Run it:** `uv run cs5446-project --agent subgoal_hier --checkpoint models/subgoal/subgoal-v3-s0-ext`

## Flat network, world frame

**How it works.** One network moves the pusher every env step, by up to 50 px in the world frame, with no planner and no commands. Its inputs are the planners' (goal error, T pose, goal position, pusher offset from the T, coverage, best coverage, time left), plus the pusher's velocity, position and previous action.

**Training.** Reward rises on every seed but splits into two groups (graph 5): seeds 0, 2 and 4 finish at 16.7–18.0, seeds 1 and 3 at 13.9–14.9. Its loss is noisy and shows no trend, so it says little about progress.

**Results.**
- Our evaluation: 82.4 ± 14.1% (91.0, 75.5, 97.0, 61.5, 87.0), sampled 81.8%, in 296 steps per episode. It gained the most from the extension: from 61.4% at 46.4M, +21.0 points on all five seeds (p = 0.033).
- Benchmark: 73.2 ± 23.3% (87.6, 44.8, 98.4, 52.6, 82.8), sampled 73.7%.

**Takeaways.** Flat can do the task without any structure, and its best seed (98.4% on the benchmark) is as good as any model here. But it is the least reliable setup: two of five seeds stay near 50%, so its result depends on the seed far more than any hierarchy's. Against the T-frame hierarchies it trails by 9–22 points on the benchmark and 13–14 on our evaluation, but with this much spread between seeds five seeds cannot confirm the gap (p = 0.08–0.54).

**Run it:** `uv run cs5446-project --agent neural_flat --checkpoint models/flat/flat-v4-s0-ext/final_model.zip`

## Comparisons

All tests are paired over the five seeds (same seed number), on deterministic actions.

| Comparison | Our evaluation | Benchmark |
|---|---|---|
| Macro: T frame minus world frame | +37.1, 5/5 seeds, p = 0.0002 | +47.3, 5/5, p = 0.002 |
| Continuous: T frame minus world frame | +6.6, 5/5, p = 0.002 | +13.1, 5/5, p = 0.022 |
| T frame: continuous minus macro | +0.9, p = 0.58 | +12.3, 5/5, p = 0.025 |
| Macro T minus flat | +13.5, p ≈ 0.1 | +9.4, 4/5, p = 0.44 |
| Continuous T minus flat | +14.4, p ≈ 0.1 | +21.8, 4/5, p = 0.14 |

**Why the two evaluations differ.** The benchmark allows 300 steps instead of 600 and uses a fixed goal instead of random ones. Recounting our own 200 episodes with only the successes inside 300 steps:

| Setup | Our evaluation, 600 steps | Same episodes, success within 300 steps | Benchmark, 300 steps |
|---|---|---|---|
| Continuous, T frame | 96.8 | 91.7 | 95.0 |
| Macro, T frame | 95.9 | 80.7 | 82.7 |
| Continuous, world frame | 90.2 | 63.9 | 81.9 |
| Flat, world frame | 82.4 | 61.7 | 73.2 |
| Macro, world frame | 58.8 | 29.7 | 35.4 |

The time limit explains most of each drop, and the whole of the gap that opens between the two T-frame hierarchies. Every setup scores somewhat higher on the benchmark than this recount, by most for continuous world and flat, which suggests the fixed goal is easier for them; that part is untested.

## Caveats

- Five seeds per setup. p-values are from paired t-tests over seeds and are not corrected for the number of comparisons, so treat values near 0.05 with care.
- Our evaluation's seeds (3000–3199) lie in the benchmark's train range, and seed 3's training envs started from seeds 3000–3017, so each of those envs' first training episode matched one evaluation episode (16 of ~100k planner episodes); seed 3 did no better on those episodes than other seeds. The benchmark's test seeds were never used for training or tuning.
- The swap tests used the 46.4M models, which have since been deleted; their results are as recorded.
- Reward and loss curves are smoothed over 20 PPO updates. The total loss is from the last minibatch of each update, so it is noisy and does not track how good a policy is.

## Reproducing

Score any model on our 200 evaluation episodes; this reproduces the saved results exactly. Add `--stochastic` for sampled actions:

```bash
uv run cs5446-project --episodes 200 --seed 3000 --agent subgoal_hier --checkpoint models/subgoal/subgoal-v2-s0-ext
```

Score any model on the benchmark's test split; this writes `results/<name>__test__contained.json`:

```bash
uv run cs5446-project --benchmark test --name continuous-t-s0 --agent subgoal_hier --checkpoint models/subgoal/subgoal-v2-s0-ext
```

Redraw the benchmark chart from `results/`:

```bash
uv run --with matplotlib python scripts/plot_benchmark.py
```

The training curves and the 46.4M-to-81.6M chart need the training logs, which are not in git; `scripts/plot_e27.py` draws them once the runs are trained again (see "Final models" in the main [README](../README.md)).
