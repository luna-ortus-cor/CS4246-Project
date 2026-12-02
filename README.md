# CS5446 Group 5 — Hierarchical RL for Push-T

Push-T environment ([gym-pusht](https://github.com/huggingface/gym-pusht)) plus a plug-in structure for flat agents and hierarchical planner/worker agents. Implemented: random baselines, a scripted pushing controller that solves the task, a greedy oracle planner over the frozen macro-command interface, LLM planners (zero-shot, ReAct-style and conversation-history prompting), flat SB3 SAC/PPO baselines, and three learned (PPO) methods trained and scored under the same contract: a macro-command hierarchy, a continuous-subgoal hierarchy and a flat network.

## Setup

```bash
uv sync                 # Python 3.12; installs gym-pusht, pymunk<7, etc.
uv run pytest -q        # smoke tests
uv run pre-commit install   # once per clone: lint/format/test on every commit
```

Pre-commit runs ruff (lint and format), `uv lock` consistency, basic file
hygiene, and the test suite. To run
it manually: `uv run pre-commit run --all-files`.

### Don't have uv?

Installing it is the easiest route: follow the
[official installation guide](https://docs.astral.sh/uv/getting-started/installation/),
then the setup steps above. uv fetches Python 3.12 itself if you don't have it.

## Running

```bash
# Flat random agent
uv run cs5446-project --agent random

# Scripted controller: pushes the T to the goal (~99.6% success)
uv run cs5446-project --agent scripted --render

# Hierarchical: random planner issues macro-commands, random worker executes them
uv run cs5446-project --agent hierarchical --planner random --worker random

# Hierarchical oracle: greedy planner + scripted worker (upper bound for planners)
uv run cs5446-project --agent hierarchical --planner greedy --worker scripted --render

# The five trained setups, from models/ (seed 0 shown; s1 to s4 load the same way).
# Each model reads its frame from its config, so T- and world-frame runs need no extra flag.
# Macro-command hierarchy, T-frame worker
uv run cs5446-project --agent hierarchical --planner neural --worker neural \
  --planner-checkpoint models/macro/macro-v2-s0-ext --worker-checkpoint models/macro/macro-v2-s0-ext
# Macro-command hierarchy, world-frame worker
uv run cs5446-project --agent hierarchical --planner neural --worker neural \
  --planner-checkpoint models/macro/macro-v3-s0-ext --worker-checkpoint models/macro/macro-v3-s0-ext
# Continuous-subgoal hierarchy, T-frame worker
uv run cs5446-project --agent subgoal_hier --checkpoint models/subgoal/subgoal-v2-s0-ext
# Continuous-subgoal hierarchy, world-frame worker
uv run cs5446-project --agent subgoal_hier --checkpoint models/subgoal/subgoal-v3-s0-ext
# Flat network (world frame)
uv run cs5446-project --agent neural_flat --checkpoint models/flat/flat-v4-s0-ext/final_model.zip
# Any of them with sampled actions, on the benchmark's test split, or both
uv run cs5446-project --agent subgoal_hier --checkpoint models/subgoal/subgoal-v2-s0-ext --stochastic
uv run cs5446-project --agent subgoal_hier --checkpoint models/subgoal/subgoal-v2-s0-ext \
  --benchmark test --name continuous-t-s0

# Live window / GIFs / trajectory logging
uv run cs5446-project --render
uv run cs5446-project --render --fps 30    # 3x real time at the default 10 actions/s
uv run cs5446-project --video-dir videos
uv run cs5446-project --agent hierarchical --save-trajectories data/random.pkl
```

Each run prints per-episode results and a JSON summary (success rate, pose
success rate, steps, coverage, final pose error, per-step `act()` latency).

### Command-line arguments

The CLI picks the algorithm and the outputs. Episode and environment settings
live in `config.py` (next section).

| Argument | Default | Description |
|---|---|---|
| `--agent` | `random` | Agent to run: `random`, `scripted`, `hierarchical` (planner + worker), `subgoal_hier` (continuous-subgoal hierarchy) or `neural_flat`. |
| `--planner` | `random` | Planner that picks macro-commands: `random`, `greedy` or `neural`. Only used with `--agent hierarchical`. |
| `--worker` | `random` | Worker that executes each command: `random`, `scripted` or `neural`. Only used with `--agent hierarchical`. |
| `--steps-per-command` | `30` | Max env steps per command before the planner re-plans (frozen spec: 30). Hierarchical only. |
| `--planner-checkpoint` | newest run | Model `.zip`, run directory or directory of runs for `--planner neural` (default: newest under `checkpoints/macro/`), or the planner model for `--agent subgoal_hier`. |
| `--worker-checkpoint` | newest run | The same for `--worker neural`, or the worker model for `--agent subgoal_hier`. |
| `--checkpoint` | newest run | Model `.zip`, run directory or directory of runs for `--agent neural_flat` (default: newest under `checkpoints/flat/`) or `--agent subgoal_hier` (newest under `checkpoints/subgoal/`). |
| `--stochastic` | off | Sample the learned policies' actions instead of taking their means. |
| `--episodes`, `--seed` | `config.py` | Number of episodes and the first episode's seed. |
| `--render` | off | Show a live pygame window. |
| `--fps` | `100` | Playback speed for `--render` and GIFs, in env steps/s. |
| `--video-dir` | none | Save one GIF per episode into this folder. Ignored with `--render`. |
| `--save-trajectories` | none | Pickle every step (obs, action, poses, command, ...) to this file. |

### Configuration

Episode and environment settings are constants in
[src/cs5446_project/config.py](src/cs5446_project/config.py). Edit them there to
change what the CLI runs.

| Setting | Default | Description |
|---|---|---|
| `OBS_TYPE` | `"state"` | What the agent receives as `obs` (see Environment notes below). With `"pixels"`, the hierarchical agent reads the state off the RGB frame (see [Planning from pixels](#planning-from-pixels)). |
| `IMAGE_SIZE` | `512` | Side of the RGB frame in pixels for the `"pixels"` obs types. 512 is one image pixel per arena pixel; gym-pusht's default is 96. |
| `MAX_EPISODE_STEPS` | `600` | Time limit in env steps (actions), i.e. `MAX_EPISODE_STEPS / CONTROL_HZ` simulated seconds (60 s by default). Episodes also end early on success. |
| `CONTROL_HZ` | `10` | Actions per second. Must divide 100, the physics rate: 1, 2, 4, 5, 10, 20, 25, 50 or 100. Published Push-T results use 10. If you change it, scale `MAX_EPISODE_STEPS` to keep the same episode duration. |
| `CONTAIN_BLOCK` | `True` | Keep the T inside the arena walls (see Environment notes). `False` gives the original gym-pusht dynamics. |
| `RANDOM_GOAL` | `True` | Draw a random goal pose (position and rotation) each episode. `False` gives gym-pusht's fixed goal `(256, 256, π/4)`. |
| `EPISODES` | `20` | Number of episodes to run. |
| `SEED` | `22` | Seed of the first episode; episode *i* uses `SEED + i`. Sets both the T's start pose and the agent's randomness, so runs are reproducible. |

## Layout

```
src/cs5446_project/
  env.py              make_env(), Pose, PoseInfoWrapper (adds pose error / success to info)
  perception.py       PixelPerception: T pose, goal pose, pusher position from an RGB frame
  commands.py         frozen command interface: MacroCommand, subgoal_for, command_done
  agents/
    base.py           Agent, Planner, Worker interfaces
    hierarchical.py   HierarchicalAgent = Planner + Worker
    greedy_planner.py GreedyPlanner (oracle, one-step lookahead)
    random_agents.py  RandomAgent, RandomPlanner, RandomWorker
    scripted.py       PushController, ScriptedAgent, ScriptedWorker
    llm_planner.py    shared base class for LLM planners
    llm_zs_planner.py / llm_react_planner.py / llm_convo_hist_planner.py  LLM planners
    neural_worker.py  NeuralWorker: PPO worker for the macro-commands (+ checkpoint lookup)
    neural_planner.py NeuralPlanner: PPO planner over the 26 macro-commands
    subgoal_hier.py   SubgoalHierarchicalAgent: continuous-subgoal planner + worker
    neural_flat.py    NeuralFlatAgent: single PPO network, no planner
  worker_env.py       WorkerEnv: macro worker task, shaped reward, shared push helpers
  planner_env.py      PlannerEnv: macro planner task (one step = one command), task reward
  subgoal_env.py      continuous-subgoal worker and planner tasks
  flat_env.py         FlatEnv: flat task (one action per env step)
  train_common.py     shared PPO settings, budget accounting, evaluation
  train_macro.py      cs5446-train-macro: macro-command hierarchy
  train_subgoal.py    cs5446-train-subgoal: continuous-subgoal hierarchy
  train_flat.py       cs5446-train-flat: flat network
  train_callbacks.py  PPO callbacks (std floor, env-step budget, logging)
  registry.py         name -> class registries, build_agent()
  rollout.py          run_episode(), evaluate(), metrics
  benchmark.py        fixed seed splits + settings, run_benchmark(), results table
  config.py           run settings: episodes, seed, obs type, episode length
  cli.py              command-line entry point
tests/                one file per area (commands, macro, subgoal, flat, perception, resume, benchmark, smoke)
scripts/plot_e27.py   graphs, tables and paired tests of the final models
models/               final weights of the 25 runs, with the config each needs to load
scripts/plot_benchmark.py  benchmark chart of the final models, from results/
results/              benchmark result files, one JSON per run
findings/             write-up of the five trained setups, with its graphs
scripts/analysis/     LLM command-completion and movement analysis
scripts/ (baseline)   train_sac.py, eval_sac.py, eval_all.py: flat SB3 baselines
insights/             LLM decision logs (JSONL)
results/              benchmark result files, one JSON per run
```

## Environment notes

- **Action**: target position of the pusher, `[x, y]` in `[0, 512]^2` (PD-controlled).
  The physics runs at 100 Hz, and each action is held for `100 / CONTROL_HZ`
  physics steps (10 by default). The scripted controller succeeds at 5, 10, 20
  and 50 actions/s when given the same 30 s per episode.
- **Observation** (`OBS_TYPE` in `config.py`): `"state"` gives
  `[agent_x, agent_y, block_x, block_y, block_theta]`. `"pixels"` is an
  `IMAGE_SIZE`×`IMAGE_SIZE` RGB image, `"pixels_agent_pos"` is the image plus the pusher position, and
  `"environment_state_agent_pos"` is the T's keypoints plus the pusher position.
- **`info`** (all obs types) includes `block_pose`, `goal_pose`, `pose_error = goal − block` as `(dx, dy, dθ)`, `pos_error`, `angle_error`, `coverage`, `max_coverage` and `elapsed_steps`.
- **Goal**: with `RANDOM_GOAL` (`make_env(random_goal=True)`), `RandomGoalWrapper` draws the goal's x and y from 100–400 px and its angle from [−π, π) on every reset, using the env's seeded RNG, so a seed fixes both the T start and the goal. Goals that stick out of the arena or that the T already covers are redrawn. Coverage, success and the drawn green outline all follow it. `reset(options={"goal_pose": (x, y, θ)})` sets it explicitly. Without the flag, the goal is gym-pusht's fixed `(256, 256, π/4)`.
- **Success**: `is_success` is the env's criterion (coverage > 95%, ends the episode). `pose_success` is the proposal's criterion (within `POS_TOLERANCE`/`ANGLE_TOLERANCE` in `env.py`). Episodes time out after `MAX_EPISODE_STEPS`.
- **Walls**: in stock gym-pusht the pusher is a kinematic body, which contacts
  can't slow down. It passes through the walls, and it can force the T
  through them too. In random rollouts the T ended up past a wall in every
  hierarchical episode, by as much as 160 px. `ContainBlockWrapper` (on by
  default via `CONTAIN_BLOCK`) makes the pusher a dynamic body with mass
  `PUSHER_MASS = 5` (the T is 1). Both pusher and T now stay inside: the T
  overlaps a wall in under 1% of steps, by at most ~6 px, for at most ~0.2 s.
  The trade-off is that a pushed T moves ~77% as far per step as with the
  original pusher. Set `CONTAIN_BLOCK = False` (or `make_env(contain_block=False)`)
  for the original dynamics, e.g. when comparing against published Push-T
  numbers.
- **Frames**: +x is right, +y is **down** on screen, so +θ looks clockwise when rendered.
- `reset(options={"reset_to_state": [ax, ay, bx, by, θ]})` sets a start state,
  but gym-pusht applies the angle after the position (legacy behaviour), so the
  block's reported pose won't exactly match `bx, by`.
- **Macro-commands**: see [Command interface](#command-interface-frozen-commands-v1).

## Benchmark (frozen: `bench-v1`)

Every approach is scored on the same episodes under the same conditions with
`--benchmark`, so results are directly comparable.

```bash
# Tune on dev, report on test
uv run cs5446-project --agent hierarchical --planner greedy --worker scripted --benchmark dev
uv run cs5446-project --agent hierarchical --planner greedy --worker scripted --benchmark test --processes 4

# Original gym-pusht physics, for comparison with published Push-T numbers
uv run cs5446-project --agent scripted --benchmark test --physics original

# Record extra metadata, e.g. for an LLM planner
uv run cs5446-project --agent hierarchical --planner llm --worker scripted --benchmark test100 \
    --name llm-haiku-fewshot --meta model=<model-id> --meta prompt=v3

# Compare every run in results/
uv run python -m cs5446_project.benchmark table
```

| Split | Seeds | Use |
|---|---|---|
| `train` | 0 – 99,999 | Training and data collection. Can't be scored. |
| `dev` | 200,000 – 200,099 | Tuning: prompts, hyperparameters, checkpoint selection. |
| `test` | 100,000 – 100,499 | **Final numbers only.** Never tune against it. |
| `test100` | first 100 test seeds | Expensive arms (e.g. large LLMs). Always label it as such. |

- **Fixed conditions**: 300 env steps at 10 Hz (30 s) and the frozen command
  interface. `--physics contained` (default, primary) keeps the T inside the
  walls; `--physics original` is stock gym-pusht. `EPISODES`, `SEED` and the
  env settings in `config.py` are ignored; `OBS_TYPE` is used, since it
  doesn't change the task.
- **Output**: `results/<name>__<split>__<physics>.json` with the summary,
  per-episode metrics, and metadata: git commit (`*` in the table = uncommitted
  changes), command version, settings and `--meta` fields. Re-running the same
  name, split and physics overwrites the file. Commit final `test` results so
  everyone builds the same table.
- **Metrics**: success rate (coverage ≥ 95%), mean max coverage, steps to
  success, and for hierarchical agents decisions per episode and planner
  latency. Planners can add their own per-episode numbers (tokens, cost,
  fallbacks, ...) by implementing `Planner.episode_stats()`; they appear as
  `mean_planner_<key>`.
- **`--processes N`** splits episodes across processes, each with its own
  agent (this also parallelises API calls). Results match a single-process run.
- **Learned models**: `--benchmark` takes the same options as a normal run, plus a `--name` so runs don't overwrite each other, for example `uv run cs5446-project --agent subgoal_hier --checkpoint checkpoints/subgoal/subgoal-v2-s0-ext --benchmark dev --name subgoal-t-s0`. The checkpoints and `--stochastic` are recorded in the result's metadata. Benchmark episodes have a fixed goal and a 300-step limit, whereas a run's `eval.csv` uses random goals and 600 steps, so the two sets of numbers aren't comparable.
- **From training code** (e.g. a trained PPO policy):
  `benchmark.run_benchmark(make_agent, name="ppo-flat", split="test")`, where
  `make_agent(env)` returns your `Agent`. Use `benchmark.make_benchmark_env()`
  for an env with the fixed settings.
- **Seeds vs runs**: these seeds fix the evaluation episodes. Learned methods
  should also report several *training* runs (≥5), each scored on the same split.

Changing splits or conditions needs team agreement and a bump of
`benchmark.VERSION`; `tests/test_benchmark.py` pins them.

## Command interface (frozen: `commands-v1`)

Planners and workers communicate only through `commands.py`. **Changing any of
this needs team agreement and a bump of `commands.VERSION`**; `tests/test_commands.py`
pins it.

- **Commands**: a `Direction` (`right`, `down-right`, `down`, `down-left`,
  `left`, `up-left`, `up`, `up-right` or `none`) plus a `Rotation`
  (`clockwise`, `counterclockwise` or `none`), excluding none/none:
  26 `MacroCommand`s, e.g. `MacroCommand.DOWN_RIGHT_CW` = `"down-right/clockwise"`.
  `MacroCommand.from_fields(direction, rotation)` builds one from two strings
  (e.g. an LLM's JSON reply), `index` / `from_index` map to `[0, 26)`, and
  `vocabulary_text()` lists them all in plain English for prompts.
- **Size and capping**: up to 60 px along the direction (diagonals split it
  between x and y) and up to 30° of rotation. `subgoal_for(command, pose, goal)`
  caps each component at the remaining error to the goal, so a command never
  overshoots.
- **Frame**: translations move the T's body origin (`block_pose[:2]`) and
  rotations turn about it. Screen conventions: +y is down, +θ is clockwise.
- **Done**: `command_done` holds when the commanded components are within
  5 px / 3° and the others within 15 px / 10°.
- **Re-plan**: `HierarchicalAgent` asks the planner again when `command_done`
  holds or after 30 env steps. `Worker.is_done` is not consulted, so every
  worker is judged the same way.
- **Old names**: `TRANSLATE_POS_X`, `ROTATE_POS`, etc. remain as aliases of
  `RIGHT`, `CW`, etc., with the new sizes.

Why this design: we ran a greedy oracle planner with a scripted worker on
each candidate interface. On 100 held-out seeds (300 steps), this one reached 97% success in 133 steps with about 13
decisions per episode with Rui Feng's scripted worker (99% / 115 steps / 9
decisions with `CONTAIN_BLOCK = False`), versus about 10% for the provisional
six-command vocabulary. With `agents/scripted.py`'s worker it reaches 91% in
210 steps. Single-axis commands, uncapped steps and smaller vocabularies (no
diagonals, or no combined rotation) all did much worse.

`--planner greedy` (`agents/greedy_planner.py`) is that oracle: it picks the
command whose subgoal is closest to the goal. Use its score as the ceiling for
LLM, distilled and RL planners, and its rollouts as distillation data.

## Learned agents

Three PPO methods, one training command each:

| Method | Run it with | Train it with | What learns |
|---|---|---|---|
| Macro-command hierarchy | `--agent hierarchical --planner neural --worker neural` | `uv run cs5446-train-macro` | A planner with a categorical (stochastic) policy over the 26 commands of `commands-v1`, and one worker that executes any of them. |
| Continuous-subgoal hierarchy | `--agent subgoal_hier` | `uv run cs5446-train-subgoal` | A planner with a Gaussian policy over target poses (up to ±40 px, ±30° per decision), and one worker that reaches any such target. |
| Flat | `--agent neural_flat` | `uv run cs5446-train-flat` | One network that moves the pusher every env step, with no planner and no commands. |

All three are trained and scored under the same contract, so differences come from structure:

- **Task reward**: every method optimises the same episode reward: +10 on reaching the goal, −0.01 per env step, the progress toward the goal (`Φ(s') − Φ(s)` with `Φ = −(position error / 30 px + angle error / 20°)`, undiscounted), and +5 × best coverage if time runs out. Planners get it per decision, the flat network per env step (plus the workers' pusher-to-T approach shaping, as its stand-in for the workers' rewards).
- **Budget**: 46.4M env steps each, counting every env step simulated for training (worker and planner phases alike). The hierarchies split it evenly: 24.0M for the worker, then 22.4M for the planner over the frozen worker.
- **Networks and PPO**: 256×256 actor and critic everywhere. Workers and flat use lr 3e-4, 8 envs × 1024 steps, batch 2048, 10 epochs, no entropy bonus and an action-noise floor of 0.1 (γ 0.99 per step for workers, 0.999 for flat, since a planner decision spans ~30 steps). Planners use 16 envs × 128 decisions, batch 512, γ 0.99 per decision (macro: entropy bonus 0.01; continuous: noise floor 0.05).
- **Evaluation**: the final model on 200 random-goal episodes (seeds 3000–3199, 600-step limit), once with deterministic actions and once with sampled ones. `episodes.csv` keeps every episode, so methods can be compared pairwise (McNemar on success, Wilcoxon on task return).

```bash
uv run cs5446-train-macro   --seed 0 --run-name macro-s0     # ~3 h on a 10-core laptop
uv run cs5446-train-subgoal --seed 0 --run-name subgoal-s0   # ~3 h
uv run cs5446-train-macro   --seed 0 --run-name macro-world-s0 --worker-frame world   # world-frame worker
uv run cs5446-train-flat    --seed 0 --run-name flat-s0      # ~2 h
```

Runs go to `checkpoints/macro/`, `checkpoints/subgoal/` and `checkpoints/flat/` (git-ignored). A hierarchy run holds `worker/` and `planner/` (each with `config.json`, `progress.csv` and `final_model.zip`; the planner also has `ckpt_<decisions>_steps.zip` and `env_steps.txt`). Every run also has `phases.csv` (env steps and wall time per phase), `eval.csv` (one row per action mode) and `episodes.csv`. Training is deterministic per seed, so a run can be repeated exactly. `--seed` sets every random draw of a run, the networks' initialisation and the training envs' start states, goals and commands, spaced so that no two runs share a training env's seed; the 200 evaluation episodes are the same for every run on purpose, so runs can be compared episode by episode. With `--seed 3`, training env seeds 3000–3017 coincide with evaluation seeds, so each such env's first training episode starts like one evaluation episode (16 of ~100k planner episodes, 8 of ~80k flat ones); in E26 those runs did no better on these episodes than the other seeds.

**Interrupted runs resume.** Every phase saves `ckpt_<N>_steps.zip` and `resume.json` at a rollout boundary every ~1M env steps (100k decisions for planners), and again when it is stopped (Ctrl+C, or SIGTERM, which a reboot sends). Run the same command again and it skips finished phases (listed in `phases.csv`), continues the interrupted one from that point, and skips the evaluation if `eval.csv` exists; it refuses to resume with different arguments. The step budget, the planner's env-step count and the wall time carry over, and each attempt's PPO log is kept (`progress.until_<N>.csv`, joined by `train_common.read_progress`). A resumed run is not bit-identical to an uninterrupted one, since the training envs restart their episodes at the resume point. Seeds matter a lot here (the old macro hierarchy ranged from 9.5% to 82% success over five seeds), so compare methods over several seeds. Keep the laptop plugged in and awake (`caffeinate -i`): on battery, macOS can throttle training about 20×.

**Finished runs extend.** To give a finished run more steps, name a new run and pass `--extend-from` with the new total budget, for example `uv run cs5446-train-macro --seed 0 --extend-from checkpoints/macro/macro-v2-s0 --run-name macro-v2-s0-ext --worker-steps 48000000 --planner-env-steps 33600000`. The finished run is left as it was: its final models and logs are copied, the worker trains on first, then the planner continues over the extended worker, and the run is tested again. Settings that shape training, such as the seed and `--worker-frame`, must match the finished run.

**Final models.** The results come from five seeds of five setups, each trained to 46.4M env steps and then extended to 81.6M. `scripts/plot_e27.py` finds the runs by these names:

```bash
for s in 0 1 2 3 4; do
  for m in macro subgoal; do
    uv run cs5446-train-$m --seed $s --run-name $m-v2-s$s                        # T frame
    uv run cs5446-train-$m --seed $s --run-name $m-v3-s$s --worker-frame world   # world frame
    uv run cs5446-train-$m --seed $s --extend-from checkpoints/$m/$m-v2-s$s --run-name $m-v2-s$s-ext \
      --worker-steps 48000000 --planner-env-steps 33600000
    uv run cs5446-train-$m --seed $s --extend-from checkpoints/$m/$m-v3-s$s --run-name $m-v3-s$s-ext \
      --worker-steps 48000000 --planner-env-steps 33600000 --worker-frame world
  done
  uv run cs5446-train-flat --seed $s --run-name flat-v4-s$s
  uv run cs5446-train-flat --seed $s --extend-from checkpoints/flat/flat-v4-s$s --run-name flat-v4-s$s-ext --timesteps 81605120
done
```

The loop runs one at a time. Each command is independent apart from an extension needing its finished run, so several can run side by side: the 25 extensions took about 18 h, three at a time, on a 10-core laptop.

**Displaying the results.** Once the runs exist, this writes the reward and loss graphs (one per role and model, seeds overlaid, one colour per frame), the success chart, a summary table and the data behind them to `checkpoints/plots/`, and prints the paired tests between setups:

```bash
uv run --with matplotlib --with scipy python scripts/plot_e27.py
```

Checkpoints and plots are git-ignored, and the plots need the training logs, so a fresh clone has to train before it can plot.

Reward (top row) and total loss (bottom row) of the final runs over training, against env steps:

![Reward and total loss over training, one graph per role and model, with the seeds of each frame overlaid](findings/training_curves.png)

**Trained models.** `models/` holds the final weights of those 25 runs, each with the `config.json` its agent needs to load it. These commands score a run on the 200 comparison episodes without training, and match its saved results exactly. Add `--stochastic` for sampled actions:

```bash
uv run cs5446-project --episodes 200 --seed 3000 --agent hierarchical --planner neural --worker neural \
  --planner-checkpoint models/macro/macro-v2-s0-ext --worker-checkpoint models/macro/macro-v2-s0-ext
uv run cs5446-project --episodes 200 --seed 3000 --agent subgoal_hier --checkpoint models/subgoal/subgoal-v2-s0-ext
uv run cs5446-project --episodes 200 --seed 3000 --agent neural_flat --checkpoint models/flat/flat-v4-s0-ext/final_model.zip
```

The world-frame runs load the same way from `macro-v3-s<seed>-ext` and `subgoal-v3-s<seed>-ext`; "Running" above lists a command for each of the five setups.

**Benchmark of the trained models.** `results/` holds every one of the 25 models' scores on the benchmark's test split, in both action modes (50 files, from `cs5446-project --benchmark test` at commit `6d6c40b`). This draws them as `findings/benchmark_test.png` and prints the table:

```bash
uv run --with matplotlib python scripts/plot_benchmark.py
```

The write-up of the five setups, with their graphs, is [findings/README.md](findings/README.md).

### Macro-command hierarchy

The **worker** (`WorkerEnv`, `worker_env.py`) trains on one command per gym episode, run exactly as `HierarchicalAgent` runs it: subgoal from `subgoal_for`, success when `command_done` holds, at most 30 env steps. Physics carries over between commands, so the worker learns to start wherever the last command left the pusher. Commands are drawn the way a planner issues them: relative to a "virtual goal" placed near the T (so the capping that shrinks commands near the goal comes up often), half the time the greedy oracle's choice for that goal and half the time a random command. Its observation is pusher offset from the T and velocity, the subgoal error at two resolutions (divided by 60 px / 30°, one full command, and by 5 px / 3°, `command_done`'s tight tolerance; the continuous-subgoal worker uses the same divisors), the command's direction and rotation, and the T's pose and pusher position. Its action is 3 numbers in [−1, 1]: a push direction and length, and the push size, which the worker sets itself every step, log-spaced from 8 px to 50 px (20 px in the middle). Nothing ties the push size to the T's remaining error, so the worker can make a large move to reposition even when the T is almost at its subgoal. Offsets, velocity, error, command direction and push direction share one frame, set by `--worker-frame` (both hierarchies): `t`, the T's own frame (`worker-v2`, the default), in which a push looks the same at any T orientation, or `world`, the planners' frame (`worker-v3`), which learned much slower in E25. A saved worker records its version, and every loader runs it in its own frame. The reward:

| Term | Formula | Why |
|---|---|---|
| Progress | `1.0 × (cost_prev − cost)` | `cost` = position error / 10 px + angle error / 6°, capped at 12. Only the components the command asks for count in full; the error across a translation's direction, the angle of a pure translation and the position of a pure rotation count only beyond `command_done`'s loose tolerance (15 px / 10°). |
| Approach | `0.5 × (gap_prev − gap) / 300` | `gap` = pusher-to-T surface distance. Pays for getting into contact before any pushing reward is possible. |
| Time | `−0.01` per step | Finish quickly. |
| Success | `+2` when `command_done` holds (episode ends) | The sparse goal itself. |

`progress.csv` logs `rollout/success_<kind>` and `rollout/no_touch_<kind>` for translations, rotations and combined commands (`no_touch` is the share of commands that ended without the pusher touching the T, the sign of a worker that has learned to avoid it).

The **planner** (`PlannerEnv`, `planner_env.py`) takes one gym step per command: the frozen worker executes it on the full Push-T env until `command_done` holds or 30 env steps pass, and one gym episode is one Push-T episode (random goal, 600 steps). It sees the goal error in the world frame (commands are world-frame moves), the T pose, the goal position, the pusher's offset from the T, the current and best coverage, the time left, and its previous command with whether that command was done. The last two let it notice a command that keeps failing (e.g. the T pinned against a wall), which the memoryless greedy oracle repeats until time runs out.

### Continuous-subgoal hierarchy

`subgoal_env.py`. The planner's action is a target pose up to ±40 px and ±30° from the T's current pose; each decision runs the worker for up to 30 env steps, or until the T is within 3 px / 2° of the target. The worker is one goal-conditioned network trained on random targets around the T (offset fraction squared-uniform, so the small targets of the final alignment are common), with the macro worker's reward terms in the same 10 px / 6° cost units and the same start aids. It also has the macro worker's error inputs (same divisors) and action (it sets its own push size), so the two hierarchies' workers differ only in what the planner tells them. Planner, reward and schedule are E8's; the worker's inputs and action are not (E8 divided the error by 40 px / 30° and 3 px / 2°, and set the push size from the remaining error), so E8's results describe the earlier worker and its checkpoints no longer load.

### Flat

`flat_env.py`. One network maps the state and goal to a pusher offset (up to 50 px, in the world frame) every env step, for whole episodes, with the task reward, the workers' approach shaping and the workers' start aids (pusher near the T on 75% of resets, T near a wall on 25%). Its inputs follow the planners' (`flat-v4`): the first 15 are exactly the planners' (goal error, T pose, goal position, pusher offset from the T, coverage, best coverage, time left, all in the world frame), then the pusher's velocity and position (world frame) and its previous action, in place of a planner's memory of its last decision. Reward and PPO settings are flat-v2's; inputs and action are not (flat-v2 also saw the goal error in the T's frame and had the pusher's offset, velocity and action in the T's frame, with no previous action; flat-v3 had these inputs but the T-frame action, and failed to learn on all five seeds), so earlier checkpoints no longer load.

### What carried over from the earlier experiments

The full log is `checkpoints/EXPERIMENTS.md` (git-ignored); experiment ids below refer to it. Those runs used the earlier provisional command vocabulary (24 commands: ±x, ±y, ±θ at 30/10/3/1 px and 20/6/2/1°, four per-level workers, 60-step budget), so the old macro checkpoints no longer load (`NeuralWorker` and `NeuralPlanner` refuse models from another command interface). Since `worker-v2` (shared error divisors, worker-chosen push size), no earlier hierarchy checkpoint loads either, including E8's and the first `commands-v1` runs (`macro-v1-s5`, `subgoal-v1-s5`); both hierarchies need retraining. Since `flat-v3` (planner-style world-frame inputs plus the previous action), no earlier flat checkpoint loads either, so all three methods need retraining. Since `flat-v4` (world-frame action, matching its world-frame inputs), `flat-v3` checkpoints no longer load either. `worker-v2` (T frame) and `worker-v3` (world frame) both load.

- **At 46.4M env steps the continuous-subgoal hierarchy (E8) was best and most reliable**: 93.6% mean success over five seeds (all ≥ 92%), against 59.3% for flat (82, 39, 85.5, 89.5, 0.5%) and 47.3% for the old macro hierarchy (10.5, 9.5, 73, 61.5, 82%); Mann-Whitney p = 0.012 against each. It held on 500 fresh episodes, with sampled actions (97.1% vs 68.5%) and under 20 px actuation noise (64% vs 25%). Its advantage is sample efficiency and reliability: at half the budget it led 65% to 21%, while at twice the budget a good flat seed matched its success and was about twice as fast.
- **E8's variants are dropped**: looser intermediate targets (E11) widened the spread across seeds without raising the mean; separate coarse and fine workers were worse (E19, 83%) or, when the fine one started from the coarse one's weights, merely equal (E19b, 94.8%). One worker it is.
- **The old macro hierarchy lost for design reasons**. Its hand-written ceiling (greedy + scripted on the comparison episodes) was 70.5%. Its typical failure was ending close but unaligned, left to the weakest fine-level workers, and its outcome tracked whether its coarsest worker learned to push. On the same 200 episodes the `commands-v1` ceiling is **97.5%** (task return 17.3 vs 12.8). The new macro hierarchy therefore keeps the parts that worked and drops the levels: one shared worker (E19b showed the skill learned on large moves is what makes a worker good at small ones), the off-axis dead zone, the start aids and the noise floor.
- **Worker reward**: the off-axis dead zone was the single most important choice. Without it, almost any push turned the T enough to cancel a translation's progress, and workers learned to hover next to the T without touching it; in a single-level ablation it took translation success from 31% to 93% and never-touched commands from 38% to 0%. Starting the pusher near the T prevents the same trap at the start of training. A push-point approach target (73%), a lower learning rate with an entropy bonus and a KL limit (19%), and no noise floor (the noise collapsed and learning stalled) were all worse.
- **Planner reward**: the shaping must be undiscounted. With `γΦ(s') − Φ(s)` a planner learned to farm reward by issuing ~290 one-degree rotations per episode while the T stayed put (`tests/test_macro.py::test_do_nothing_decisions_are_never_rewarded` guards it).
- **Schedule and split**: training workers and planner in alternating rounds made no difference over training them in sequence (E3, p = 0.20), so training is sequential. An even worker/planner split beat a 12M worker (E20, 89.3%) and a 48M worker (E12, slower to start).
- **Flat**: removing the near-the-T starts changed nothing (E5, 84.5% vs 82%); its failed seeds stay failed with twice the budget (E13). A higher noise floor (0.2, E21) was not finished.
- **Evaluation**: pick the final model, not the best of a small periodic eval (a 50-episode eval picked a model at 88% that scored 72% on 200). Deterministic policies sometimes get stuck repeating a push; sampled actions free them, hence both modes in `eval.csv`. And one seed decides nothing: several conclusions drawn from seed 0 alone were reversed by later seeds.

### Planning from pixels

With `OBS_TYPE = "pixels"`, the hierarchical agent gets only the rendered frame. Each step, `PixelPerception` ([perception.py](src/cs5446_project/perception.py)) reads the T pose, goal pose and pusher position off the frame, and that estimate replaces the env's `info` for the planner, the worker and the subgoal, so no true state reaches them. The pusher velocity is the frame-to-frame change in its position.

gym-pusht draws each object in a flat colour (T grey-blue, goal green, pusher blue), so each is segmented by colour and then located by render-and-compare: it is redrawn with gym-pusht's own drawing code at a candidate pose, and the pose is searched until the drawing matches the pixels. Where objects overlap (the T or pusher over the goal, or the T and pusher over each other), the hidden pixels are ignored. The goal doesn't move during an episode, so it is estimated once and only redone when more of it comes into view.

Accuracy at 512 px over 6,000 steps of hierarchical rollouts: T median 0.13 px / 0.1°, worst 0.7 px / 0.4°; goal worst 0.5 px; pusher worst 0.7 px (gym-pusht rounds its drawn centre to a whole pixel). Moments of the pixels alone are off by up to ~2 px and ~2°, too coarse for the final alignment (95% coverage needs the T within about 2 px and 1–2°). At 96 px the estimate is still usable (median ~0.5 px) but coarser, with rare misreads of the T's orientation. Perception costs about 25 ms per step at 512 px, so a 600-step episode takes about 15 s. With the same seeds, the earlier greedy + neural-worker agent did as well from pixels as from the true state.

Workers are still trained on the true state; perception only feeds them at run time. Flat agents (`--agent random` / `scripted` / `neural_flat`) and `subgoal_hier` still read the true state from `info`. `--save-trajectories` also stores each frame, about 0.8 MB per step at 512 px, and records the perceived poses next to the true ones.

## Scripted controller

`agents/scripted.py` is a geometric pushing controller with no learning.
`PushController.act(info, target_pose)` moves the T toward any target pose,
and two wrappers use it:

- `--agent scripted` (`ScriptedAgent`) targets the goal pose directly.
- `--worker scripted` (`ScriptedWorker`) targets the current macro-command's subgoal, so it can serve as the proposal's fallback worker and as a demonstrator for behaviour cloning. With `--planner greedy` it reaches 97.5% on the comparison episodes (seeds 3000–3199, 600 steps).

How it works:

1. **Desired motion**: offset from the T's centre to the target's centre,
   plus the remaining rotation, in the T's frame.
2. **Contact choice**: candidate points along the T's edges are scored by how
   the T would move if pushed there. Contacts are frictionless, so a push
   acts along the edge's inward normal: it translates the T along it and
   rotates it by the torque about the centre of gravity. The best match wins,
   and the controller sticks with its current contact unless another is
   clearly better.
3. **Approach**: the pusher takes the shortest path around the T to a point
   just outside the chosen edge, then moves in. The path search uses the T's
   outline inflated by the pusher radius and skips points outside the arena.
   Contacts it can't reach, or that stall it for 10 steps, are skipped for a
   while.
4. **Push**: the push step shrinks as the remaining error shrinks, for
   fine-grained final positioning.

Results on held-out seeds, success = the env's criterion (coverage > 95%):

| Physics | Episodes | Success | Mean steps to success |
|---|---|---|---|
| `CONTAIN_BLOCK = True` | 500 | 99.6% | 168 |
| `CONTAIN_BLOCK = False` (original) | 100 | 100% | 140 |

Each decision takes ~0.1 ms. The controller reads the T's geometry and
physical constants from gym-pusht's definitions (hard-coded at the top of
`scripted.py`).

## LLM High-Level Planners

Three frozen-LLM prompting strategies are implemented for high-level macro-command selection in the hierarchical Push-T agent. All planners use the `commands-v1` vocabulary of 26 macro-commands and rely on the scripted worker for low-level execution.

### Prompting Strategies

| Planner | Registry Name | Description |
|---|---|---|
| Structured Zero-Shot | `zeroshotllm` | Selects commands independently using the current state, goal and task instructions. No previous decisions are retained. |
| ReAct-Style | `reactllm` | Uses up to three previous macro-command outcomes, including intended and actual pose changes, pose errors and coverage feedback. |
| Conversation-History | `convohistllm` | Includes the three most recent state–command interactions as conversation history. |

### Configuration

The LLM planners use the OpenAI-compatible API client.

Set the following environment variables before running:

- `OPENAI_BASE_URL`: API endpoint URL.
- `OPENROUTER_API_KEY`: API authentication key.
- `MODEL`: Model identifier.

API keys must not be committed to the repository.

### Running the Planners

```bash
# Structured zero-shot
uv run cs5446-project --agent hierarchical --planner zeroshotllm --worker scripted --benchmark dev

# ReAct-style
uv run cs5446-project --agent hierarchical --planner reactllm --worker scripted --benchmark dev

# Conversation-history
uv run cs5446-project --agent hierarchical --planner convohistllm --worker scripted --benchmark dev
```

### Benchmark Results

**Held-out test evaluations**

| Metric | Zero-Shot (500 seeds) | Conversation-History (100 seeds) |
|---|---:|---:|
| Coverage success rate | 81.4% | 83.0% |
| Pose success rate | 99.0% | 99.0% |
| Mean environment steps | 224.97 | 227.67 |
| Mean planner decisions | 31.51 | 27.00 |
| Mean planner latency | 3.28 s | 3.44 s |

The two evaluations have different sample sizes. On the common 100-seed test benchmark, Zero-Shot achieved 84% coverage success and Conversation-History achieved 83%.

**Development evaluation (30 seeds)**

| Metric | Zero-Shot | Conversation-History | ReAct |
|---|---:|---:|---:|
| Coverage success rate | 90% | 90% | 70% |
| Pose success rate | 100% | 100% | 100% |
| Mean environment steps | 214.87 | 216.93 | 237.63 |
| Mean planner decisions | 30.87 | 30.07 | 52.17 |
| Mean planner latency | 3.40 s | 3.59 s | 5.73 s |
| Mean planner time per episode | 104.82 s | 107.90 s | 298.72 s |

Results were obtained from separate evaluations on the same 30 development seeds. The Zero-Shot results correspond to the decision-logging evaluation.

### Decision-Level Analysis

To investigate repeated replanning and stagnation, Zero-Shot and ReAct were analysed using decision logs from the same 30 development seeds.

| Metric | Zero-Shot | ReAct |
|---|---:|---:|
| Commands with observed outcomes | 896 | 1,535 |
| Already-satisfied command rate | 75.9% | 86.0% |
| Zero net T-movement rate | 58.6% | 76.3% |
| Zero movement given already satisfied | 77.2% | 88.7% |
| Zero movement given not already satisfied | 0.0% | 0.0% |

An *already-satisfied command* is one for which `command_done()` returns true at issuance, before worker execution. A *zero-movement command* produces negligible net T-pose change between consecutive planner decisions.

Both planners exhibit this behaviour, but it is more frequent in the recorded ReAct decisions. The results suggest that goal-capped subgoals and fixed completion tolerances may contribute to rapid replanning and stagnation.

This is an association rather than proof of causation, and the results do not establish that ReAct's prompting strategy alone causes the additional replanning.

### Preliminary Findings

- Structured Zero-Shot achieved 81.4% coverage success over 500 held-out test episodes.
- Conversation-History achieved similar success to Zero-Shot on the common 100-seed test benchmark, without demonstrating a clear benefit from retaining recent decisions.
- ReAct achieved 70% coverage success on 30 development episodes and required more planner decisions and inference time.
- Decision-level analysis revealed a shared pattern of already-satisfied macro-commands and zero net T movement, consistent with a potential near-goal replanning limitation.

These findings are specific to the evaluated model, prompts, worker and command interface.

## Adding an algorithm

Pick the interface that matches what you're building:

| Building | Subclass | Implement | Register with |
|---|---|---|---|
| Flat policy (PPO, SAC, BC, …) | `Agent` | `act(obs, info) -> action` | `@register_agent("name")` |
| High-level planner (LLM, distilled net) | `Planner` | `plan(obs, info) -> MacroCommand` | `@register_planner("name")` |
| Low-level worker (scripted, RL) | `Worker` | `act(obs, info, command, subgoal) -> action` | `@register_worker("name")` |

All of them can override `reset(seed)` for per-episode state and RNG seeding.

For training code (e.g. SB3 PPO), use `make_env()` directly to get a standard
Gymnasium env, then wrap the trained model in an `Agent` so it shares the same
evaluation path.

Trajectories saved with `--save-trajectories` are a pickled list of
`{"metrics": ..., "transitions": [...]}`. With a hierarchical agent, each
transition also contains `command`, `command_index`, `direction`,
`rotation`, `new_command` and `subgoal`, which gives the (state, command) pairs needed for planner distillation.


## Simulator MPC and learned dynamics (`sim.py`, `agents/mpc.py`, `dynamics/`)

`sim.Simulator` owns a private copy of the env with exact `SimState` snapshot/restore
(replays reproduce to ~2e-3 px), fast rollouts and pusher-T contact counts. Two workers
use it through the same CEM planner (`agents/mpc.py`):

- `--worker cem`: rolls candidates out in the **true simulator** (privileged oracle).
- `model-cem` (Python API: `registry.build_agent(env, agent="hierarchical", planner="greedy",
  worker="model-cem", worker_kwargs={"model": "data/dynamics/ensemble.pt"})`): rolls them out
  through a **learned ensemble** and reads only `info` (no privileged access).

```bash
python -m cs5446_project.dynamics collect --out data/dynamics/train.npz --steps 300000
python -m cs5446_project.dynamics collect --out data/dynamics/val.npz --steps 20000 --seed 100000
python -m cs5446_project.dynamics collect --out data/dynamics/test.npz --steps 30000 --seed 200000
python -m cs5446_project.dynamics train --train data/dynamics/train.npz --val data/dynamics/val.npz
python -m cs5446_project.dynamics eval --model data/dynamics/ensemble.pt --test data/dynamics/test.npz
```

Measured (greedy planner, 40 held-out seeds, 300 steps):

| Worker | Success | Mean steps to success |
|---|---|---|
| scripted | 92.5% | 200 |
| `cem` (true simulator) | 95% | 96 |
| `model-cem` (learned ensemble) | 90% | 140 |

Ensemble (5 x MLP 256x3, 300k transitions): open-loop block-position error at H=10 is
0.60 px in free motion, 1.8 px at contact onset and 3.6 px in sustained contact (medians
0.5 / 0.8 / 1.2 px), vs 16-32 px for "the T never moves". Lessons: training the mean with
Gaussian NLL under-fit contact badly (R^2 0.02 on rotation); MSE on the mean plus a
separately trained variance head fixed it (R^2 0.85-0.92). Contact onset is not worse than
sustained contact, so there is no evidence yet for a dedicated jump/event model.

## Hierarchical RL: TD3 child, TD3 parent, HIRO and HAC (`rl/`)

The parent emits a continuous relative subgoal `(dx, dy, dtheta)` every `c = 20` env steps
(the box that contains the 26 `commands-v1` macro-commands, with the same no-overshoot
cap). The child is a goal-conditioned TD3 policy on egocentric features; its reward is
`-pose_cost(T, subgoal)`. The parent's reward is the decrease in pose cost to the goal plus
a success bonus. See `rl/hrl.py` for the relabeling modes (`none`, `hiro`, `hac`).

```bash
python -m cs5446_project.rl bc                                   # clone the scripted worker
python -m cs5446_project.rl train --out data/rl/child --init data/rl/child_bc.pt \
    --parent random --no-train-parent --p-her 0.5 --steps 200000  # child alone, TD3 + HER
python -m cs5446_project.rl train --out data/rl/hiro --init data/rl/child/last.pt \
    --relabel hiro --critic-warmup 0                              # joint (none | hiro | hac)
python -m cs5446_project.rl train ... --freeze-child              # parent over a frozen child
python -m cs5446_project.rl eval --ckpt data/rl/hiro/last.pt --episodes 100
uv run cs5446-project --agent hrl --checkpoint data/rl/hiro/last.pt --render
uv run cs5446-project --agent hierarchical --planner greedy --worker td3 --checkpoint ...
```

Preliminary results (one training seed, 150k env steps, 100 held-out episodes). They only
show where the pipeline stands; they do not rank the methods:

| Parent | Child | Success |
|---|---|---|
| hand-coded "step toward goal" | learned | 15% |
| TD3, frozen child | learned | 32% |
| TD3, joint, no relabeling | learned | 42% |
| TD3, joint, HIRO | learned | 44% |
| TD3, joint, HAC | learned | 24% |

The learned child is the bottleneck: it halves the distance to a random subgoal in 48% of
windows, but fine positioning is not precise enough for the 95% coverage criterion, so every
learned arm is far below the scripted-child bar (greedy planner + scripted worker: ~90%).


## Improving the child's fine positioning (`scripts/screen_child.sh`)

`python -m cs5446_project.rl eval-child` now also reports a fine-positioning benchmark:
windows with subgoals of up to 10 px / 5 deg, scored by whether the T ends within the
5 px / 3 deg done tolerance. New child-training flags: `--noise-anneal` (exploration noise
shrinks with distance to the subgoal), `--reach-bonus B` (reward bonus for ending a step
within tolerance), `--act-power P` (finer pushes for small actions; the BC step takes the
same flag), and `--bc-weight` with `--bc-data` (TD3+BC).

Diagnosis of the earlier child (200 small-subgoal windows): it touched the T in only 53% of
windows (scripted teacher: 99%; the cloned child: 72%), so RL had traded approach for pushing,
and after contact it ended 9 px away (teacher: 4 px).

One-seed screening, 200k steps each, same behaviour-cloned start (200 benchmark windows;
100 episodes for the hand-coded-parent success; expect about +-7 points of noise):

| Variant | Ends within 5 px / 3 deg | Median error | Hand-coded parent success |
|---|---|---|---|
| scripted teacher | 62% | 3.9 px | n/a |
| baseline | 24.5% | 6.3 px | 7% |
| noise annealing | 30.5% | 5.7 px | 10% |
| reach bonus (+2) | 50% | 4.1 px | 23% |
| TD3+BC (0.5) | 40% | 4.9 px | 15% |
| finer action curve (power 2) | 22% | 7.0 px | 16% |

Combining the reach bonus with TD3+BC (`--reach-bonus 2.0 --bc-weight 0.5`) gives 60% within
tolerance but still only 23-26% hand-coded-parent success. A coverage calibration explains
why: the 95% coverage success criterion needs roughly <= 2 px (position only) or
<= 1.5 deg (angle only), so a 5 px / 3 deg bonus stops paying before the task is finished.
`--reach-fine` adds a second bonus tier at 2 px / 1.5 deg (`HRLConfig.reach_tiers`), and
`eval-child` reports `within_success_tol` for that tighter tolerance.

| Variant (bonus + TD3+BC) | Within 5 px / 3 deg | Within 2 px / 1.5 deg | Hand-coded parent success |
|---|---|---|---|
| combined, one tier | 60% | n/a | 23% |
| combined + `--reach-fine` | 63.5% | 11.5% | 55% |
| combined + `--reach-fine` + noise annealing | 51.5% | 10.5% | 48% |

The fine tier more than doubles end-to-end success (one seed, 100 episodes). The scripted
controller with the same parent reaches 96%, so the child still has a gap, but the fine tier
is the recommended child recipe:

    train --out data/rl/child.pt --parent random --no-train-parent --steps 200000 \
      --start-steps 2000 --critic-warmup 5000 --p-her 0.5 --init <bc.pt> \
      --reach-bonus 2.0 --reach-fine --bc-weight 0.5 --bc-data <bc.npz>

## Parent arms on the fine child

`scripts/parent_arms.sh data/rl/child_fine.pt` trains a learned parent for 200k steps per arm
(one seed) and evaluates each on 100 episodes (seed 70000, `eval --ckpt .../last.pt`):

| Arm | Success | Mean steps to success | Final cost |
|---|---|---|---|
| frozen child | 69% | 156 | 0.45 |
| joint, no relabeling | 28% | 152 | 0.78 |
| joint, HIRO | 75% | 156 | 0.20 |
| joint, HAC | 55% | 169 | 0.67 |

One seed with about +-9 points of binomial noise at 100 episodes, so frozen vs HIRO is not a
ranking. Joint training without relabeling clearly hurts: the child drifts as the parent's
subgoal distribution changes. The hand-coded parent over the same child reaches 55% and the
scripted controller 96%, so the learned parents already beat the hand-coded one.

## GPU, reward tiers and the jump SDE

- `--device auto|cpu|cuda` on `rl bc`, `rl train` and `dynamics train`. Networks run on the
  GPU when available; simulation stays on the CPU. See RUNS.md.
- `--reach-tiers 5:3,2:1.5,1:0.75` sets the reach-bonus tolerances (`--reach-fine` is the
  `5:3,2:1.5` shortcut). `--dense-weight w` adds `w * (cost before - cost after)` to the
  child reward. `--hidden/--layers` size new networks.
- `dynamics/sde.py`: `NeuralJumpSDE`, a jump-diffusion version of the one-step model
  (`--model jump-sde`). It integrates drift, diffusion and a state-dependent Poisson jump
  term (contact events) over sub-steps of each control interval, trained by moment matching.
  It plugs into `dynamics eval` and the `model-cem` worker unchanged. Status: implemented
  and smoke-tested only; no result yet says it beats the ensemble.

### Scoring learned agents on `bench-v1`

`--checkpoint` selects an RL checkpoint for `--agent hrl` or `--worker td3`, and works with
`--benchmark`. See RUNS.md for the commands. Learned agents are trained on contained
physics; `--physics original` is out of distribution for them.
