# Combined results (bench-v1, commands-v1)

All rows: `bench-v1` test split (seeds 100,000–100,499), contained physics, fixed goal,
300 steps at 10 Hz, deterministic policies. "test100" = the first 100 test seeds; for
500-episode runs it is computed from their per-episode results, so every row is on the
same episodes. Learned methods: mean ± sd over 5 training seeds [min–max].

## Head-to-head: planners over the 26 macro-commands

| Planner | Worker | Runs | Success (500) | Success (test100) | Steps to success | Decisions to success | Planner latency | Training |
|---|---|---|---|---|---|---|---|---|
| Greedy oracle (ceiling for this worker) | scripted (PushController) | 1 | 89.6 | 91.0 | 207 | 34.4 | ~0 ms | none |
| LLM zero-shot | scripted (PushController) | 1 | **81.4** | 84.0 | 208 | 32.3 | 3.3 s | none |
| LLM conversation-history | scripted (PushController) | 1 | – | 83.0 | 213 | 27.4 | 3.4 s | none |
| LLM ReAct | scripted (PushController) | 1 | – (dev, 30 eps: 70.0) | – | 211 | 40.4 | 5.7 s | none |
| PPO planner (macro, T frame) | PPO worker, T frame | 5 | **82.7 ± 8.5** [73–89] | 81.8 | 145 | 14.8 | ~0 ms | 81.6M env steps |
| Greedy oracle (reference for the PPO worker) | PPO worker, T frame | 5 | 84.8 ± 8.2 [74–94] | 84.0 | 126 | 20.7 | ~0 ms | none (worker: 48M env steps) |
| PPO planner (macro, world frame) | PPO worker, world frame | 5 | 35.4 ± 6.9 [27–44] | 37.2 | 184 | 12.4 | ~0 ms | 81.6M env steps |

LLM model: `openai/gpt-6-luna` for every LLM run (recorded in the PPO-worker run's metadata; confirmed by Li Hao for his scripted-worker runs).

## Planner vs reference planner on the same worker

The greedy oracle assumes the worker reaches every subgoal, so it is a reference planner, not
a strict ceiling: a learned planner can adapt to its worker and beat it (worker run 1 below).

| Planner | Worker | Success (500) | Share of greedy on the same worker |
|---|---|---|---|
| LLM zero-shot | scripted | 81.4 | 81.4 / 89.6 = 91% |
| PPO planner, T frame | PPO worker, T frame (5 runs) | 81.6 ± 8.1 (re-scored here) | 96% (per run: 93, 107, 99, 87, 96%) |

Per worker run (PPO planner / greedy): 87.2 / 93.6, 86.4 / 80.4, 73.2 / 74.2, 72.4 / 83.4,
88.8 / 92.2. Paired difference 3.2 points, p = 0.33 (5 runs). Decisions per successful
episode: 14.6 (PPO planner) vs 20.7 (greedy). With either planner, success depends mainly on
which worker run is underneath (74–94%), so the worker is the bottleneck.

**Re-scoring.** For these comparisons Marcus's macro T-frame models were re-scored on one
machine (`results/rescore/`, Linux aarch64, torch 2.15): 81.6 ± 8.1 vs 82.7 ± 8.5 as reported,
each run within 0.2–2.0 points. Runs are exactly repeatable on one machine; the gap comes from
hardware and library versions (tiny numeric differences change some contact-heavy episodes).
Score all arms of the final table on one machine.

## Head-to-head on the same worker (PPO worker, T frame, run 0)

Same worker, same 100 episodes (test100); the worker run was chosen before any LLM result.

| Planner | Success | Steps to success | Decisions to success | Time per decision |
|---|---|---|---|---|
| LLM zero-shot (`openai/gpt-6-luna`) | **91%** | 127 | 20.8 | 3.4 s |
| PPO planner | 84% | 125 | 13.1 | ~0 ms |
| Greedy oracle | 93% | 134 | 26.4 | ~0 ms |

- LLM vs PPO planner: the LLM solves 16 episodes the PPO planner fails, the PPO planner 9 the
  LLM fails (exact McNemar p = 0.23). A 7-point lead, not significant on 100 episodes and one
  worker run.
- LLM vs greedy: 7 vs 9 episodes, p = 0.80. The LLM plans about as well as the oracle.
- The same LLM did 84% on these episodes with the scripted worker (p = 0.19 vs 91% here).
- Cost: 2,384 LLM calls, 39 min wall time with 4 processes; the PPO planner needed 81.6M training
  env steps and no calls. The LLM uses ~60% more decisions than the PPO planner.
- 65.8% of the LLM's commands were already done when issued (75.9% with the scripted worker).

## Other arms

| Method | Runs | Success (500) | Success (test100) | Steps to success | Training |
|---|---|---|---|---|---|
| Scripted flat controller (reference) | 1 | 99.6 | 99.0 | 168 | none |
| SAC flat, task reward, 5M (Rui Feng) | 5 | 95.1 ± 4.0 [88–98] | 95.4 | 27 | 5M env steps |
| PPO continuous-subgoal hierarchy, T frame (Marcus) | 5 | 95.0 ± 5.2 [86–99] | 94.8 | 117 | 81.6M env steps |
| PPO continuous-subgoal hierarchy, world frame | 5 | 81.9 ± 7.1 [75–92] | 81.8 | 192 | 81.6M env steps |
| SAC flat, task reward, 3M | 5 | 74.2 ± 19.6 [39–86] | 74.6 | 35 | 3M env steps |
| PPO flat, world frame (Marcus) | 5 | 73.2 ± 23.3 [45–98] | 73.0 | 164 | 81.6M env steps |
| SAC flat, gym-pusht reward, 3M | 3 | 1.3 | 2.0 | – | 3M env steps |
| PPO flat, task reward, 10M (Rui Feng) | 5 | 0.0 | 0.0 | – | 10M env steps |

The continuous-subgoal hierarchy does not use the 26 commands (its planner outputs a target
pose), so it is not part of the same-interface head-to-head.

## Comparability notes

- **Same episodes and conditions everywhere.** Every file uses bench-v1 / commands-v1 and the
  same test seeds; the merged code produces identical start states and goal as `main`.
- **Different workers.** The LLM planners use the scripted worker; the PPO macro planner uses
  its own PPO worker. Planner-vs-planner differences are therefore confounded with the worker.
  Against its worker's ceiling (greedy oracle), LLM zero-shot reaches 81.4 / 89.6 = 91%.
- **Run counts.** LLM rows are single runs (no seed variance; LLM output is not fully
  deterministic). ConvoHist and ReAct were not run on the full test split. The LLM "dev" files
  are 30 episodes (seeds 200,000–200,029), not the 100-episode dev split.
- **Training conditions.** Marcus's models trained on random goals with 600-step episodes and
  are scored here on the fixed goal and 300 steps; Rui Feng's SAC trained on the benchmark env.
- **Already-done commands near the goal** (Li Hao's finding) are not LLM-specific: the greedy
  oracle with the scripted worker issues 75.0% already-done commands on the same 30 dev seeds
  (LLM zero-shot: 75.9%). It inflates decisions (and LLM calls) rather than causing failures.
- **Provenance.** LLM and SAC runs were made from uncommitted changes (`git_dirty`); the SAC
  models are not in the repo, so those rows cannot be re-run from the repo alone.

## Russell's TD3 hierarchies (`--agent hrl`, checkpoints in `models/russell_checkpoints/`)

TD3 parent issuing continuous subgoals every 20 steps over a TD3 child (behaviour-cloned from the
scripted worker, then fine-tuned); 200k env steps per arm; one training run each. Scored here on
the test split (500 episodes):

| Arm | Success | test100 | Steps to success | Russell's own eval (100 eps, seed 70,000) |
|---|---|---|---|---|
| Frozen child, trained parent | 69.4 | 71 | 156 | 69 |
| Joint, no relabelling | 25.4 | 20 | 164 | 28 |
| Joint + HIRO | 65.2 | 67 | 151 | 75 |
| Joint + HAC | 71.4 | 74 | 173 | 55 |

Paired by episode (exact McNemar): every fix beats joint-without-relabelling (p < 1e-6);
HIRO vs frozen p = 0.19; HAC vs HIRO p = 0.04. With one run per arm, the HIRO/HAC order is not a
reliable conclusion (it reversed from Russell's 100-episode evaluation).
