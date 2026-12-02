"""Training task for the neural (PPO) high-level planner.

One gym step is one planner decision: the policy picks one of the 26
macro-commands of the frozen interface (`commands.py`), and a frozen worker
(by default the trained `NeuralWorker`) executes it on the full Push-T env
until `command_done` holds or `STEPS_PER_COMMAND` env steps pass, exactly as
`HierarchicalAgent` runs it. A gym episode is one full Push-T episode, ending
when the T covers the goal (success) or when the env's time limit runs out.

Reward per decision, with `k` the env steps the command took:

    r = -TIME_PENALTY * k                         # time spent
        + SHAPING * (phi(s') - phi(s))            # moved toward the goal
        + GOAL_REWARD * [goal reached]            # success (episode ends)
        + TIMEOUT_REWARD * best_coverage * [time ran out]

`phi = -(position error / 30 px + angle error / 20 deg)` (fixed units, the
same for every method and every experiment so far), so the shaping term is the progress a decision
made toward the goal: a signal at every decision, without which a policy that
starts out random would almost never see the goal reward. It is deliberately
undiscounted. The textbook form `gamma * phi(s') - phi(s)` pays
`(1 - gamma) * distance` (about +0.05 five units from the goal) for a decision
that changes nothing, and a 1 deg command that ends after a couple of steps
costs only ~0.02 in time; a planner trained from scratch learned to farm that,
issuing ~290 tiny rotations per episode while its reward rose and the T went
nowhere. With plain progress a decision that achieves nothing earns no
shaping and still pays for its time, and the shaping over an episode sums to
the total progress made. `best_coverage` is the highest goal coverage reached during the
episode, so an episode that got close before time ran out earns up to
`TIMEOUT_REWARD` (less than `GOAL_REWARD`, so reaching the goal always pays
more). The time penalty is per env step rather than per decision, so long
commands cost what they take.

The observation (`planner_features`) includes the time left and the best
coverage so far, since both affect the reward, and the last command with
whether it was done, so the policy can tell that a command keeps failing
(the greedy planner, which has no memory, can repeat the same failed command
until time runs out).

Attributes:
    OBS_DIM: Length of the feature vector built by `planner_features`.
    GOAL_REWARD: Reward for reaching the goal.
    TIMEOUT_REWARD: Reward per unit of best coverage when time runs out.
    TIME_PENALTY: Penalty per env step.
    SHAPING: Weight of the potential-based shaping term.
    POTENTIAL_POS, POTENTIAL_ANG: Units (pixels, radians) of `goal_potential`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, override

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from cs5446_project.commands import (
    STEPS_PER_COMMAND,
    VERSION,
    MacroCommand,
    command_done,
    subgoal_for,
)
from cs5446_project.env import Pose, make_env

if TYPE_CHECKING:
    from cs5446_project.agents.base import Worker

N_COMMANDS = len(MacroCommand)
OBS_DIM = 16 + N_COMMANDS
GOAL_REWARD = 10.0
TIMEOUT_REWARD = 5.0
TIME_PENALTY = 0.01
SHAPING = 1.0
POTENTIAL_POS = 30.0
POTENTIAL_ANG = float(np.deg2rad(20.0))

_ARENA_CENTRE = 256.0
_ERR_SCALE = 100.0  # pixels


@dataclass(frozen=True)
class PlannerRewardConfig:
    """Weights of the planner reward (see the module docstring).

    Attributes:
        goal: Reward for reaching the goal.
        timeout: Reward per unit of best coverage when time runs out.
        time: Penalty per env step.
        shaping: Weight of the potential-based shaping term.
    """

    goal: float = GOAL_REWARD
    timeout: float = TIMEOUT_REWARD
    time: float = TIME_PENALTY
    shaping: float = SHAPING


def goal_potential(info: dict) -> float:
    """Shaping potential: minus the T's distance to the goal.

    Args:
        info: Info dict from `make_env` (needs `block_pose`, `goal_pose`).

    Returns:
        `-(position error / 30 px + angle error / 20 deg)`.
    """
    err = Pose.from_array(info["block_pose"]).error_to(Pose.from_array(info["goal_pose"]))
    return -float(np.hypot(err[0], err[1]) / POTENTIAL_POS + abs(err[2]) / POTENTIAL_ANG)


def task_return(
    success: bool,
    max_coverage: float,
    steps: int,
    potential_gain: float,
    cfg: PlannerRewardConfig | None = None,
) -> float:
    """An episode's total task reward, from its outcome alone.

    The shaping term telescopes (it is undiscounted), so the return of any
    agent, hierarchical or flat, follows from the episode's outcome. This is
    the reward `PlannerEnv` pays, and `FlatEnv`'s minus its approach term.

    Args:
        success: Whether the episode reached the goal.
        max_coverage: Best goal coverage during the episode.
        steps: Env steps taken.
        potential_gain: `goal_potential` at the end minus at the start.
        cfg: Reward weights; defaults to `PlannerRewardConfig()`.

    Returns:
        The return.
    """
    cfg = cfg or PlannerRewardConfig()
    outcome = cfg.goal if success else cfg.timeout * max_coverage
    return outcome - cfg.time * steps + cfg.shaping * potential_gain


def planner_features(
    info: dict,
    last_command: MacroCommand | None,
    last_reached: bool,
    max_episode_steps: int,
) -> np.ndarray:
    """Builds the planner's observation from the env's `info` dict.

    Args:
        info: Info dict from `make_env` (needs `block_pose`, `goal_pose`,
            `pos_agent`, `coverage`, `max_coverage`, `elapsed_steps`).
        last_command: The previous decision, or None at the episode start.
        last_reached: Whether `last_command` was done (`command_done`).
        max_episode_steps: The env's time limit, for the time left.

    Returns:
        float32 array of length `OBS_DIM`: goal error (world frame, since
        commands are world-frame moves), T pose, goal position, pusher
        offset from the T, current and best coverage, time left, the last
        command's outcome and the last command one-hot.
    """
    block = Pose.from_array(info["block_pose"])
    goal = Pose.from_array(info["goal_pose"])
    err = block.error_to(goal)
    pusher = np.asarray(info["pos_agent"], dtype=np.float64)
    last = np.zeros(N_COMMANDS)
    if last_command is not None:
        last[last_command.index] = 1.0
    time_left = 1.0 - info["elapsed_steps"] / max_episode_steps
    return np.concatenate(
        [
            err[:2] / _ERR_SCALE,
            [np.sin(err[2]), np.cos(err[2])],
            (np.array([block.x, block.y]) - _ARENA_CENTRE) / _ARENA_CENTRE,
            [np.cos(block.theta), np.sin(block.theta)],
            (np.array([goal.x, goal.y]) - _ARENA_CENTRE) / _ARENA_CENTRE,
            (pusher - (block.x, block.y)) / _ERR_SCALE,
            [info["coverage"], info["max_coverage"], time_left],
            [float(last_reached)],
            last,
        ]
    ).astype(np.float32)


class PlannerEnv(gym.Env):
    """One gym step = one macro-command, executed by a frozen worker.

    Args:
        worker: Registered worker name that executes the commands, or a
            `Worker` instance.
        worker_kwargs: Extra keyword arguments for the worker.
        max_steps_per_command: Env-step budget per command.
        max_episode_steps: Push-T time limit, in env steps.
        random_goal: Draw a random goal each episode (see `make_env`).
        contain_block: Passed to `make_env`.
        reward: Planner reward weights.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        worker: str | Worker = "neural",
        worker_kwargs: dict | None = None,
        max_steps_per_command: int = STEPS_PER_COMMAND,
        max_episode_steps: int = 600,
        random_goal: bool = True,
        contain_block: bool = True,
        reward: PlannerRewardConfig | dict | None = None,
    ):
        from cs5446_project import agents  # noqa: F401  (populates the registries)
        from cs5446_project.registry import WORKERS

        self.max_episode_steps = max_episode_steps
        self.random_goal = random_goal
        self.env = make_env(
            obs_type="state",
            render_mode=None,
            max_episode_steps=max_episode_steps,
            contain_block=contain_block,
            random_goal=random_goal,
        )
        if isinstance(worker, str):
            self.worker_name = worker
            self.worker = WORKERS[worker](self.env.action_space, **(worker_kwargs or {}))
        else:
            self.worker_name, self.worker = type(worker).__name__, worker
        self.max_steps_per_command = max_steps_per_command
        if isinstance(reward, dict):
            reward = PlannerRewardConfig(**reward)
        self.reward_cfg = reward or PlannerRewardConfig()
        self.observation_space = spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
        self.action_space = spaces.Discrete(N_COMMANDS)

        self._obs: Any = None
        self._info: dict | None = None
        self._last: MacroCommand | None = None
        self._last_reached = False

    @override
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self._obs, self._info = self.env.reset(seed=seed, options=options)
        self.worker.reset(None if seed is None else seed + 1)
        self._last, self._last_reached = None, False
        return self._features(), {}

    @override
    def step(self, action):
        command = MacroCommand.from_index(int(action))
        goal = Pose.from_array(self._info["goal_pose"])
        subgoal = subgoal_for(command, Pose.from_array(self._info["block_pose"]), goal)
        phi = goal_potential(self._info)
        self.worker.start(command, subgoal, self._obs, self._info)

        steps, done, reached = 0, False, False
        while not done and not reached and steps < self.max_steps_per_command:
            target = self.worker.act(self._obs, self._info, command, subgoal)
            self._obs, _, terminated, truncated, self._info = self.env.step(target)
            steps += 1
            done = terminated or truncated
            reached = command_done(command, Pose.from_array(self._info["block_pose"]), subgoal)

        success = bool(self._info["is_success"])
        timeout = done and not success
        cfg = self.reward_cfg
        reward = -cfg.time * steps + cfg.shaping * (goal_potential(self._info) - phi)
        if success:
            reward += cfg.goal
        elif timeout:
            reward += cfg.timeout * self._info["max_coverage"]

        self._last = command
        self._last_reached = reached
        info = {
            "is_success": success,
            "command": command.value,
            "command_steps": steps,
            "reached": self._last_reached,
            "max_coverage": self._info["max_coverage"],
            "elapsed_steps": self._info["elapsed_steps"],
        }
        # The time left is part of the observation, so running out of time is
        # a true end of the episode, not a cut-off to bootstrap past.
        return self._features(), float(reward), done, False, info

    @override
    def close(self):
        self.env.close()

    def _features(self) -> np.ndarray:
        return planner_features(self._info, self._last, self._last_reached, self.max_episode_steps)

    def config(self) -> dict[str, Any]:
        """Returns the task settings, for saving next to a checkpoint."""
        worker_path = getattr(self.worker, "checkpoint_path", None)
        return {
            "commands_version": VERSION,
            "worker_version": getattr(self.worker, "worker_version", None),
            "worker": self.worker_name,
            "worker_checkpoint": None if worker_path is None else str(worker_path),
            "max_steps_per_command": self.max_steps_per_command,
            "max_episode_steps": self.max_episode_steps,
            "random_goal": self.random_goal,
            "reward": asdict(self.reward_cfg),
            "obs_dim": OBS_DIM,
            "commands": [c.value for c in MacroCommand],
        }
