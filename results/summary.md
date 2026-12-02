# Flat RL baseline (SAC / PPO) on Push-T

Flat SAC with the 5 normalized state features and Marcus's task reward reaches
**95% test success (±4% across 5 seeds) at 5M steps**. Mean success passes 50% at about 2.5M
steps. With gym-pusht's own reward, SAC gets about 80% coverage but almost never finishes (≈1%
success). Default SB3 PPO fails (0%) with either setup tried.

## Setup

| | |
|---|---|
| Env | `make_benchmark_env()`: contained physics, 10 Hz, 300-step limit, fixed goal pose |
| Observation | the 5 state features `[agent_x, agent_y, block_x, block_y, block_theta]`, scaled to [-1, 1] (positions `x/256 - 1`, angle `θ/π - 1`) |
| Action | absolute pusher target in [0, 512]². SAC rescales internally; PPO trains on [-1, 1] via `RescaleAction` and eval maps back |
| Network | SB3 default `MlpPolicy`, [256, 256] |
| Hyperparameters | SB3 defaults except γ (below). No tuning |
| Training reward | Marcus's task reward (`scripts/task_reward.py`, copied from `FEAT/Marcus_hierarchical_agent`), γ = 0.999 |
| Budget | SAC 5M env steps (also reported at 3M); PPO 10M |
| Seeds | 5 per main configuration (0–4) |
| Evaluation | `run_benchmark`, deterministic policy. Dev = 100 episodes (seeds 200,000–200,099), test = 500 episodes (seeds 100,000–100,499) |
| Model selection | **final model of every seed**, fixed in advance. Checkpoints were viewed on dev only; test was run once |

Task reward per step:

```
r = -0.01                               # time penalty
    + (φ(s') - φ(s))                    # T moved toward the goal pose, φ = -(pos err/30px + angle err/20°)
    + 0.5 * (gap - gap') / 300          # pusher moved toward the T
    + 10   if success (coverage > 95%, episode ends)
    + 5 * best coverage   if time runs out
```

gym-pusht's own reward ("env reward") is `clip(coverage / 0.95, 0, 1)` every step, with no success bonus.

## Results (test split, 500 episodes per seed)

Mean ± std across seeds (range in brackets).

| Config | Seeds | Success | Final coverage | Episode length |
|---|---|---|---|---|
| **SAC + task reward, 5M** | 5 | **0.95 ± 0.04** (0.88–0.98) | 0.961 | 40 |
| SAC + task reward, 3M | 5 | 0.74 ± 0.20 (0.39–0.86) | 0.942 | 103 |
| SAC + env reward (γ 0.99), 3M | 3 | 0.01 (0.00–0.02) | 0.777 | 297 |
| SAC + env reward (γ 0.999), 3M | 1 | 0.00 | 0.656 | 300 |
| PPO + task reward, 10M | 5 | 0.00 | 0.066 | 300 |
| PPO + task reward + `ent_coef 0.01`, 10M | 1 | 0.00 | 0.056 | 300 |

Per-seed test success, SAC + task reward 5M: 0.98, 0.97, 0.96, 0.88, 0.95 (seeds 0–4).
Dev success for the same models averaged 0.94, consistent with test.

### Learning curve (SAC + task reward, dev success, mean of 5 seeds)

| Steps | 1.5M | 2.0M | 2.5M | 3.0M | 3.5M | 4.0M | 4.5M | 5.0M |
|---|---|---|---|---|---|---|---|---|
| Success | 0.02 | 0.18 | 0.60 | 0.73 | 0.85 | 0.90 | 0.94 | 0.94 |


## Findings

Sac good, PPO bad. But also SAC default reward breaks stuff so i just stole marcus reward and it works. 

## Caveats

Env-reward runs were trained to 3M only; compare them with the 3M task-reward row (0.74 vs 0.01).

The γ 0.999 and `ent_coef` checks are one seed each.

## Reproduce

Run from the repo root after `uv sync`.

```bash
# train (one per seed; each uses one CPU core)
uv run python scripts/train_sac.py --algo sac --features norm --reward task --seed 0 --timesteps 5000000 --tag 5m
uv run python scripts/train_sac.py --algo sac --features norm --seed 0 --timesteps 3000000             # env reward
uv run python scripts/train_sac.py --algo ppo --features norm --reward task --seed 0 --timesteps 10000000 --save_freq 500000
uv run python scripts/train_sac.py --algo sac --features norm --reward task --seed 0 --timesteps 3000000   # 3M row

# evaluate every configuration listed in scripts/eval_all.py
uv run python scripts/eval_all.py                  # dev, final models
uv run python scripts/eval_all.py --checkpoints    # dev learning curves
uv run python scripts/eval_all.py --split test     # test, run once
```

Files: `train_sac.py` (SAC/PPO training), `task_reward.py` (reward wrapper), `obs_utils.py`
(feature normalization, run names), `eval_sac.py` / `eval_all.py` (benchmark evaluation),
`check_reward.py` (reward sanity check). Test result JSONs are in `results/*__test__contained.json`.