"""Algorithm-agnostic episode runner and evaluation metrics."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import gymnasium as gym
import numpy as np

from cs5446_project.agents.base import Agent


@dataclass
class EpisodeResult:
    """Outcome of one episode.

    Attributes:
        seed: Seed the episode was reset with.
        success: Env criterion, coverage > 95% at the end of the episode.
        pose_success: Proposal criterion, block within pose tolerance at any step.
        steps: Number of env steps taken.
        total_reward: Sum of env rewards.
        task_return: Return under the task reward both the neural planner and
            the flat agent are trained on (`planner_env.task_return`), so
            agents of either structure are scored on the same scale.
        final_coverage: Goal coverage at the last step.
        max_coverage: Highest goal coverage reached during the episode.
        final_pos_error: Block-to-goal distance (pixels) at the last step.
        final_angle_error: Block-to-goal angle difference (radians) at the last step.
        mean_act_latency_s: Mean wall time of `agent.act()` per step, e.g. to
            capture LLM call cost.
        transitions: Per-step records if requested, else None.
        frames: Rendered RGB frames if requested, else None.
    """

    seed: int | None
    success: bool
    pose_success: bool
    steps: int
    total_reward: float
    task_return: float
    final_coverage: float
    max_coverage: float
    final_pos_error: float
    final_angle_error: float
    mean_act_latency_s: float
    transitions: list[dict] | None = field(default=None, repr=False)
    frames: list[np.ndarray] | None = field(default=None, repr=False)

    def metrics(self) -> dict:
        """Returns the scalar metrics as a dict, without transitions or frames."""
        d = asdict(self)
        d.pop("transitions")
        d.pop("frames")
        return d


def run_episode(
    env: gym.Env,
    agent: Agent,
    seed: int | None = None,
    record_transitions: bool = False,
    record_frames: bool = False,
    render_fps: float | None = None,
) -> EpisodeResult:
    """Runs one episode until success or the env's time limit.

    Args:
        env: Environment created by `make_env`.
        agent: Agent to roll out.
        seed: Seed for both the env reset and the agent.
        record_transitions: Whether to keep per-step records (obs, action,
            reward, poses, plus anything from `agent.step_info()`).
        record_frames: Whether to keep rendered frames; requires
            `render_mode="rgb_array"`.
        render_fps: Playback rate for `render_mode="human"`, in env steps per
            second; defaults to the env's `render_fps`, i.e. real time.
            Ignored for other render modes.

    Returns:
        The episode's metrics and any recorded data.
    """
    from cs5446_project.planner_env import goal_potential, task_return

    obs, info = env.reset(seed=seed)
    agent.reset(seed)
    start_potential = goal_potential(info)
    transitions = [] if record_transitions else None
    frames = [env.render()] if record_frames else None
    # gym-pusht only draws the human window on reset, and its own frame clock
    # runs 10x too fast, so render and pace each step here instead.
    live = env.render_mode == "human"
    frame_period = 1.0 / (render_fps or env.metadata["render_fps"])
    next_frame = time.perf_counter() + frame_period

    total_reward, max_coverage, steps, act_time = 0.0, info["coverage"], 0, 0.0
    pose_success = info["pose_success"]
    done = False
    while not done:
        t0 = time.perf_counter()
        action = agent.act(obs, info)
        act_time += time.perf_counter() - t0

        next_obs, reward, terminated, truncated, next_info = env.step(action)
        done = terminated or truncated
        steps += 1
        total_reward += float(reward)
        max_coverage = max(max_coverage, next_info["coverage"])
        pose_success = pose_success or next_info["pose_success"]

        if transitions is not None:
            transitions.append(
                {
                    "obs": obs,
                    "action": np.asarray(action),
                    "reward": float(reward),
                    "terminated": terminated,
                    "truncated": truncated,
                    "block_pose": info["block_pose"],
                    "goal_pose": info["goal_pose"],
                    "pose_error": info["pose_error"],
                    "coverage": info["coverage"],
                    **agent.step_info(),
                }
            )
        if frames is not None:
            frames.append(env.render())
        if live:
            env.render()
            time.sleep(max(0.0, next_frame - time.perf_counter()))
            next_frame = max(next_frame, time.perf_counter()) + frame_period
        obs, info = next_obs, next_info

    return EpisodeResult(
        seed=seed,
        success=bool(info["is_success"]),
        pose_success=bool(pose_success),
        steps=steps,
        total_reward=total_reward,
        task_return=task_return(
            bool(info["is_success"]), max_coverage, steps, goal_potential(info) - start_potential
        ),
        final_coverage=float(info["coverage"]),
        max_coverage=float(max_coverage),
        final_pos_error=float(info["pos_error"]),
        final_angle_error=float(info["angle_error"]),
        mean_act_latency_s=act_time / max(steps, 1),
        transitions=transitions,
        frames=frames,
    )


def summarize(results: list[EpisodeResult]) -> dict:
    """Aggregates metrics across episodes.

    Args:
        results: Results from `run_episode`.

    Returns:
        Dict of rates and means. `mean_steps_to_success` is None when no
        episode succeeded.
    """
    successes = [r for r in results if r.success]
    return {
        "episodes": len(results),
        "success_rate": float(np.mean([r.success for r in results])),
        "pose_success_rate": float(np.mean([r.pose_success for r in results])),
        "mean_steps": float(np.mean([r.steps for r in results])),
        "mean_steps_to_success": (
            float(np.mean([r.steps for r in successes])) if successes else None
        ),
        "mean_task_return": float(np.mean([r.task_return for r in results])),
        "mean_final_coverage": float(np.mean([r.final_coverage for r in results])),
        "mean_max_coverage": float(np.mean([r.max_coverage for r in results])),
        "mean_final_pos_error": float(np.mean([r.final_pos_error for r in results])),
        "mean_final_angle_error_deg": float(
            np.rad2deg(np.mean([r.final_angle_error for r in results]))
        ),
        "mean_act_latency_ms": 1e3 * float(np.mean([r.mean_act_latency_s for r in results])),
    }


def evaluate(
    env: gym.Env,
    agent: Agent,
    n_episodes: int = 10,
    seed: int = 0,
    record_transitions: bool = False,
    record_frames: bool = False,
    render_fps: float | None = None,
) -> tuple[dict, list[EpisodeResult]]:
    """Runs several episodes with consecutive seeds.

    Args:
        env: Environment created by `make_env`.
        agent: Agent to evaluate.
        n_episodes: Number of episodes.
        seed: Seed of the first episode; episode `i` uses `seed + i`.
        record_transitions: Passed through to `run_episode`.
        record_frames: Passed through to `run_episode`.
        render_fps: Passed through to `run_episode`.

    Returns:
        A `(summary, results)` tuple from `summarize` and `run_episode`.
    """
    results = [
        run_episode(env, agent, seed + i, record_transitions, record_frames, render_fps)
        for i in range(n_episodes)
    ]
    return summarize(results), results
