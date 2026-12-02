"""Training task for the macro-command worker, plus helpers every learned agent shares.

The planner issues one of the 26 commands of the frozen interface
(`commands.py`, commands-v1); `subgoal_for` turns it into a target pose up to
60 px and 30 deg away (capped at the goal), and the worker pushes the T there
until `command_done` holds or `STEPS_PER_COMMAND` env steps pass. Push-T's
own reward is sparse, so `WorkerEnv` trains this sub-task with a dense,
shaped reward:

    r_t = W_PROGRESS * (cost_{t-1} - cost_t)        # T moved toward the subgoal
        + W_APPROACH * (gap_{t-1} - gap_t) / GAP_SCALE  # pusher moved toward the T
        - W_TIME                                     # finish quickly
        + SUCCESS_BONUS * [command_done]             # sparse terminal bonus

The design keeps what worked for the earlier workers (see the experiment
log in the README):

- `cost` (`command_cost`) counts position in units of `COST_POS` and angle
  in `COST_ANG`, the continuous-subgoal worker's units, capped at
  `cost_cap` so one wild shove doesn't drown the signal.
- Off-axis dead zone: the components a command doesn't ask for (the error
  across a translation's direction, the angle of a pure translation, the
  position of a pure rotation) only count beyond `command_done`'s loose
  tolerance. Without it almost any push turned the T enough to cancel a
  translation's progress, and workers learned to avoid the T (translation
  success 31% vs 93% with it, in a single-level ablation).
- `gap` is the pusher-to-T surface distance; progress and approach are
  differences of a potential, so they guide exploration without changing
  which policy is optimal.
- Start aids: on most hard resets the pusher starts 5-40 px from the T
  (`near_start_prob`; without it PPO learned to keep away from the T), and
  on some the T starts within 30 px of a wall (`wall_start_prob`), where the
  planner often works.
- One worker for every command: per-size specialists only matched a single
  shared worker when they shared its weights, and were worse otherwise.
- Observations and actions share one frame (`frame`): the T's own
  ("t", worker-v2, the default) or the world's ("world", worker-v3, like
  the planners'). In the T's frame a push looks the same at any T
  orientation; in the world frame the worker learned much slower (E25). The
  worker sees the subgoal error at two resolutions, with the same divisors as
  the continuous-subgoal worker (`target_error_features`), and sets its own
  push size every step (`decode_action`), so the same network can make
  50 px shoves and the last few pixels of alignment.

Commands are drawn the way a planner issues them: each one is relative to a
"virtual goal" placed near the T (`goal_offset_pos` / `goal_offset_ang`,
squared-uniform, so the capping that shrinks commands near the goal comes
up often), and is either the command the greedy oracle would pick for that
goal (`greedy_prob`) or a random one. Commands that are already done, or
whose subgoal would put the T into a wall, are redrawn.

Each gym episode is one command. The physics state carries over between
commands (the worker must start wherever the last command left the pusher,
as under a planner), and the env is hard-reset every `commands_per_reset`.

Attributes:
    WORKER_VERSIONS: Version of the workers' observation and action layout
        for each frame, saved with every run so a checkpoint is loaded in its
        own frame and incompatible ones are refused; bump on any change.
    DEFAULT_FRAME: The frame workers use unless told otherwise.
    OBS_DIM: Length of the feature vector built by `worker_features`.
    ACTION_DIM: Length of a worker action (see `decode_action`).
    ERR_COARSE, ERR_FINE: `(pixels, radians)` divisors of the subgoal error
        features, shared by both hierarchies' workers: one full command
        (`TRANSLATE_STEP`, `ROTATE_STEP`) and `command_done`'s tight
        tolerance (`DONE_TIGHT`).
    COST_POS, COST_ANG: Units (pixels, radians) of the subgoal cost.
    MIN_ACTION_SCALE, MAX_ACTION_SCALE: Range (pixels) of the push size the
        worker chooses.
    MIN_SUBGOAL_CLEARANCE: Least distance (pixels) between a training
        subgoal's T and the walls, so commands never ask for the impossible.
    PUSHER_RADIUS: Radius of the gym-pusht pusher, in pixels.
    CONTACT_GAP: Pusher-to-T gap (pixels) that counts as touching.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, override

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from cs5446_project.commands import (
    DONE_LOOSE,
    DONE_TIGHT,
    ROTATE_STEP,
    STEPS_PER_COMMAND,
    TRANSLATE_STEP,
    VERSION,
    Direction,
    MacroCommand,
    Rotation,
    command_done,
    subgoal_for,
)
from cs5446_project.env import WALL_HI, WALL_LO, Pose, make_env, wall_clearance

WORKER_VERSIONS = {"t": "worker-v2", "world": "worker-v3"}
DEFAULT_FRAME = "t"
OBS_DIM = 19
ACTION_DIM = 3
ERR_COARSE = (TRANSLATE_STEP, ROTATE_STEP)
ERR_FINE = DONE_TIGHT
COST_POS = 10.0
COST_ANG = float(np.deg2rad(6.0))
MIN_ACTION_SCALE = 8.0
MAX_ACTION_SCALE = 50.0
MIN_SUBGOAL_CLEARANCE = 3.0
PUSHER_RADIUS = 15.0
CONTACT_GAP = 1.0

_ARENA_CENTRE = 256.0
_POS_SCALE = 100.0  # pusher offset from the T, pixels
_VEL_SCALE = 200.0  # pusher speed, pixels/s


@dataclass(frozen=True)
class RewardConfig:
    """Weights of the shaped worker reward (see the module docstring).

    Attributes:
        progress: Weight of the decrease in subgoal cost.
        approach: Weight of the decrease in pusher-to-T gap.
        time: Penalty per step.
        success_bonus: Bonus when the command is done.
        gap_scale: Gap (pixels) at which the approach potential saturates.
        cost_cap: Subgoal cost at which the progress potential saturates (a
            full-size command, 60 px and 30 deg, starts at 11).
    """

    progress: float = 1.0
    approach: float = 0.5
    time: float = 0.01
    success_bonus: float = 2.0
    gap_scale: float = 300.0
    cost_cap: float = 12.0


def command_kind(command: MacroCommand) -> str:
    """ "translate", "rotate" or "both", for logging."""
    if command.direction is Direction.NONE:
        return "rotate"
    return "translate" if command.rotation is Rotation.NONE else "both"


def command_cost(block_pose, subgoal: Pose, command: MacroCommand) -> float:
    """Distance from the block to `command`'s subgoal, with off-axis dead zones.

    Mirrors `command_done`: the components the command asks for count in
    full, the others only beyond `DONE_LOOSE`.

    Args:
        block_pose: Current block pose `(x, y, theta)`.
        subgoal: The command's subgoal.
        command: The command being executed.

    Returns:
        Position error / `COST_POS` + angle error / `COST_ANG`, after the
        dead zones.
    """
    e = Pose.from_array(block_pose).error_to(subgoal)
    if command.direction is Direction.NONE:
        pos = max(0.0, float(np.hypot(e[0], e[1])) - DONE_LOOSE[0])
    else:
        u = command.direction.unit
        along, across = abs(e[0] * u[0] + e[1] * u[1]), abs(e[0] * u[1] - e[1] * u[0])
        pos = along + max(0.0, across - DONE_LOOSE[0])
    ang = abs(float(e[2]))
    if command.rotation is Rotation.NONE:
        ang = max(0.0, ang - DONE_LOOSE[1])
    return float(pos / COST_POS + ang / COST_ANG)


def to_frame(info: dict, frame: str) -> np.ndarray:
    """Rotation from world coordinates into `frame`.

    Args:
        info: Info dict from `make_env` (needs `block_pose`).
        frame: "t", the T's own frame (x along the T's top bar), or "world".

    Returns:
        2x2 rotation; the identity for "world".
    """
    if frame == "world":
        return np.eye(2)
    if frame != "t":
        raise ValueError(f"unknown worker frame {frame!r}; use one of {list(WORKER_VERSIONS)}")
    th = float(info["block_pose"][2])
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, s], [-s, c]])


def target_error_features(err, rotation: np.ndarray) -> np.ndarray:
    """The subgoal error as both hierarchies' workers see it.

    Position (in the worker's frame) and angle, each twice: per
    `ERR_COARSE` (clipped to +-3) and per `ERR_FINE` (clipped to +-1), so the
    worker can read both a full-size move and the last few pixels.

    Args:
        err: `(dx, dy, dtheta)` from the T to its target, world frame.
        rotation: World-to-worker-frame rotation (`to_frame`).

    Returns:
        6 values.
    """
    local = rotation @ np.asarray(err[:2], dtype=np.float64)
    return np.concatenate(
        [
            np.clip(local / ERR_COARSE[0], -3.0, 3.0),
            [np.clip(err[2] / ERR_COARSE[1], -3.0, 3.0)],
            np.clip(local / ERR_FINE[0], -1.0, 1.0),
            [np.clip(err[2] / ERR_FINE[1], -1.0, 1.0)],
        ]
    )


def worker_features(
    info: dict, subgoal: Pose, command: MacroCommand, frame: str = DEFAULT_FRAME
) -> np.ndarray:
    """Builds the worker's observation from the env's `info` dict.

    Pusher offset from the T and velocity, the subgoal error
    (`target_error_features`), and the command's direction, all in `frame`,
    and the rotation sign; direction and sign say which components must be
    tight. The T's pose (position and the cos/sin of its world angle) and the
    pusher's position are included so the worker can account for walls.
    Only `info` is used, so the worker works with any `OBS_TYPE`.

    Args:
        info: Info dict from `make_env` (needs `pos_agent`, `vel_agent`,
            `block_pose`).
        subgoal: Target block pose.
        command: The command being executed.
        frame: "t" or "world" (`to_frame`).

    Returns:
        float32 array of length `OBS_DIM`.
    """
    bx, by, bth = (float(v) for v in info["block_pose"][:3])
    rotation = to_frame(info, frame)
    pusher = np.asarray(info["pos_agent"], dtype=np.float64)
    vel = np.asarray(info["vel_agent"], dtype=np.float64)
    err = Pose(bx, by, bth).error_to(subgoal)
    return np.concatenate(
        [
            rotation @ (pusher - (bx, by)) / _POS_SCALE,
            rotation @ vel / _VEL_SCALE,
            target_error_features(err, rotation),
            rotation @ command.direction.unit,
            [command.rotation.sign],
            (np.array([bx, by]) - _ARENA_CENTRE) / _ARENA_CENTRE,
            [np.cos(bth), np.sin(bth)],
            (pusher - _ARENA_CENTRE) / _ARENA_CENTRE,
        ]
    ).astype(np.float32)


def decode_offset(action, info: dict, scale: float, frame: str) -> np.ndarray:
    """Maps a policy output in `[-1, 1]^2` (in `frame`) to an env action.

    Args:
        action: Policy output, a pusher offset in `frame`; clipped to
            `[-1, 1]` and multiplied by `scale`.
        info: Info dict from `make_env` (needs `pos_agent`, `block_pose`).
        scale: Largest offset (pixels) from the pusher's current position.
        frame: "t" or "world" (`to_frame`).

    Returns:
        Pusher target position, clipped to the 512x512 workspace.
    """
    to_world = to_frame(info, frame).T
    offset = to_world @ np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0) * scale
    return np.clip(np.asarray(info["pos_agent"], dtype=np.float64) + offset, 0.0, 512.0)


def action_scale(s: float) -> float:
    """The push size (pixels) for the worker's scale output `s` in `[-1, 1]`.

    Log-spaced from `MIN_ACTION_SCALE` at -1 to `MAX_ACTION_SCALE` at +1
    (20 px at 0), so a step of the output changes the push by the same
    factor whether it is a shove or a nudge.
    """
    frac = (float(np.clip(s, -1.0, 1.0)) + 1.0) / 2.0
    return MIN_ACTION_SCALE * (MAX_ACTION_SCALE / MIN_ACTION_SCALE) ** frac


def decode_action(action, info: dict, frame: str = DEFAULT_FRAME) -> np.ndarray:
    """Maps a worker's `[-1, 1]^3` output to an env action.

    The first two values are the push direction and length as a fraction of
    the push size, in `frame`; the third sets the push size
    (`action_scale`). The worker chooses all three: small sizes give fine
    control (a clean 1 px push needs the target only 3-5 px into the T) and
    keep the exploration noise small, large ones let it reposition quickly.

    Args:
        action: Policy output `(dx, dy, s)`.
        info: Info dict from `make_env` (needs `pos_agent`, `block_pose`).
        frame: "t" or "world" (`to_frame`).

    Returns:
        Pusher target position, clipped to the 512x512 workspace.
    """
    a = np.asarray(action, dtype=np.float64)
    return decode_offset(a[:2], info, action_scale(a[2]), frame)


def pusher_gap(unwrapped_env) -> float:
    """Distance (pixels) between the pusher's edge and the T's surface.

    Args:
        unwrapped_env: The raw gym-pusht env (`env.unwrapped`).

    Returns:
        Non-negative gap; 0 when touching.
    """
    p = unwrapped_env.agent.position
    dist = min(shape.point_query(p).distance for shape in unwrapped_env.block.shapes)
    return max(0.0, float(dist) - PUSHER_RADIUS)


def place_block_near_wall(unwrapped_env, rng: np.random.Generator, max_clearance: float = 30.0):
    """Moves the T to a random pose 2 to `max_clearance` px from a wall.

    Args:
        unwrapped_env: The raw gym-pusht env (`env.unwrapped`), after a reset.
        rng: Random generator.
        max_clearance: Largest gap (pixels) between the T and the nearest wall.
    """
    u = unwrapped_env
    lo, hi = WALL_LO + 20.0, WALL_HI - 20.0  # centre range that can reach every wall
    for _ in range(200):
        pose = (*rng.uniform(lo, hi, size=2), rng.uniform(-np.pi, np.pi))
        if 2.0 <= wall_clearance(u, pose) <= max_clearance:
            break
    set_block_pose(u, pose)


def set_block_pose(unwrapped_env, pose) -> None:
    """Teleports the T to `pose` `(x, y, theta)`, at rest.

    Args:
        unwrapped_env: The raw gym-pusht env (`env.unwrapped`), after a reset.
        pose: Target pose; `x, y` is the T's origin, as in `info["block_pose"]`.
    """
    u = unwrapped_env
    # Angle first: setting it turns the T about its centre of gravity, which
    # would move an already-set position (the T's origin).
    u.block.angle = float(pose[2])
    u.block.position = (float(pose[0]), float(pose[1]))
    u.block.velocity, u.block.angular_velocity = (0.0, 0.0), 0.0
    # Shape positions are cached; contact and ray queries need them current.
    u.space.reindex_shapes_for_body(u.block)


def place_pusher_near_block(
    unwrapped_env, rng: np.random.Generator, min_gap: float = 5.0, max_gap: float = 40.0
) -> None:
    """Moves the pusher to a random spot `min_gap` to `max_gap` px from the T, at rest.

    Args:
        unwrapped_env: The raw gym-pusht env (`env.unwrapped`), after a reset.
        rng: Random generator.
        min_gap, max_gap: Range of the pusher-to-T gap, in pixels.
    """
    u = unwrapped_env
    for _ in range(100):
        # Sample around the T's bounding box (local frame).
        local = rng.uniform((-120.0, -60.0), (120.0, 180.0))
        u.agent.position = u.block.local_to_world(tuple(local))
        inside = all(30.0 < c < 482.0 for c in u.agent.position)
        if inside and min_gap <= pusher_gap(u) <= max_gap:
            break
    u.agent.velocity = (0.0, 0.0)


class WorkerEnv(gym.Env):
    """One gym episode = executing one macro-command.

    The observation is `worker_features`, the action is a pusher offset and
    push size in `[-1, 1]^3` (see `decode_action`). An episode terminates when
    `command_done` holds and is truncated after `max_steps_per_command` steps.

    Args:
        max_steps_per_command: Step budget per command.
        commands_per_reset: Commands issued before the Push-T env is
            hard-reset to a random state.
        near_start_prob: Probability that a hard reset places the pusher
            next to the T instead of at gym-pusht's random position.
        wall_start_prob: Probability that a hard reset places the T within
            30 px of a wall instead of at gym-pusht's random position.
        greedy_prob: Probability that a command is the greedy oracle's choice
            for the virtual goal rather than a random one.
        goal_offset_pos, goal_offset_ang: Largest distance (pixels, radians)
            of the virtual goal from the T.
        reward: Shaped reward weights.
        contain_block: Passed to `make_env`.
        frame: The worker's observation and action frame, "t" or "world"
            (`to_frame`).
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        max_steps_per_command: int = STEPS_PER_COMMAND,
        commands_per_reset: int = 8,
        near_start_prob: float = 0.75,
        wall_start_prob: float = 0.25,
        greedy_prob: float = 0.5,
        goal_offset_pos: float = 1.5 * TRANSLATE_STEP,
        goal_offset_ang: float = 1.5 * ROTATE_STEP,
        reward: RewardConfig | dict | None = None,
        contain_block: bool = True,
        frame: str = DEFAULT_FRAME,
    ):
        if frame not in WORKER_VERSIONS:
            raise ValueError(f"unknown worker frame {frame!r}; use one of {list(WORKER_VERSIONS)}")
        self.frame = frame
        self.max_steps_per_command = max_steps_per_command
        self.commands_per_reset = commands_per_reset
        self.near_start_prob = near_start_prob
        self.wall_start_prob = wall_start_prob
        self.greedy_prob = greedy_prob
        self.goal_offset_pos = goal_offset_pos
        self.goal_offset_ang = goal_offset_ang
        if isinstance(reward, dict):
            reward = RewardConfig(**reward)
        self.reward_cfg = reward or RewardConfig()
        self.env = make_env(
            obs_type="state",
            render_mode=None,
            max_episode_steps=max_steps_per_command * commands_per_reset + 2,
            contain_block=contain_block,
        )
        self.observation_space = spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (ACTION_DIM,), np.float32)

        self.command: MacroCommand | None = None
        self.subgoal: Pose | None = None
        self._info: dict | None = None
        self._needs_hard_reset = True
        self._commands_since_reset = 0
        self._steps = 0
        self._cost = 0.0
        self._gap = 0.0
        self._touched = False

    @override
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if (
            seed is not None
            or self._needs_hard_reset
            or self._commands_since_reset >= self.commands_per_reset
        ):
            _, self._info = self.env.reset(seed=seed)
            u = self.env.unwrapped
            if self.np_random.random() < self.wall_start_prob:
                place_block_near_wall(u, self.np_random)
            # The T may have been moved onto gym-pusht's pusher position.
            if self.np_random.random() < self.near_start_prob or pusher_gap(u) <= 0.0:
                place_pusher_near_block(u, self.np_random)
            u.agent.velocity = (0.0, 0.0)
            # One control step holding still, so `info` reflects the new positions.
            _, _, _, _, self._info = self.env.step(np.array(u.agent.position))
            self._needs_hard_reset = False
            self._commands_since_reset = 0

        self.command, self.subgoal = self._sample_command()
        self._commands_since_reset += 1
        self._steps = 0
        self._cost = self._capped_cost()
        self._gap = self._capped_gap()
        self._touched = False
        return self._features(), {"command": self.command.value}

    @override
    def step(self, action):
        target = decode_action(action, self._info, self.frame)
        _, _, inner_term, inner_trunc, self._info = self.env.step(target)
        self._steps += 1

        cost = self._capped_cost()
        gap = self._capped_gap()
        self._touched |= pusher_gap(self.env.unwrapped) <= CONTACT_GAP
        done = command_done(self.command, Pose.from_array(self._info["block_pose"]), self.subgoal)
        cfg = self.reward_cfg
        reward = (
            cfg.progress * (self._cost - cost)
            + cfg.approach * (self._gap - gap) / cfg.gap_scale
            - cfg.time
            + (cfg.success_bonus if done else 0.0)
        )
        self._cost, self._gap = cost, gap

        # The Push-T episode itself ending (T at the global goal, or its time
        # limit) only forces a hard reset; it says nothing about this command.
        if inner_term or inner_trunc:
            self._needs_hard_reset = True
        truncated = not done and (
            self._steps >= self.max_steps_per_command or self._needs_hard_reset
        )
        info = {
            "is_success": done,
            "subgoal_cost": cost,
            "command": self.command.value,
            "kind": command_kind(self.command),
            "touched": self._touched,
        }
        return self._features(), float(reward), done, truncated, info

    @override
    def close(self):
        self.env.close()

    def _features(self) -> np.ndarray:
        return worker_features(self._info, self.subgoal, self.command, self.frame)

    def _capped_cost(self) -> float:
        cost = command_cost(self._info["block_pose"], self.subgoal, self.command)
        return min(cost, self.reward_cfg.cost_cap)

    def _capped_gap(self) -> float:
        return min(pusher_gap(self.env.unwrapped), self.reward_cfg.gap_scale)

    def _sample_command(self) -> tuple[MacroCommand, Pose]:
        # Imported here: the agents package imports this module.
        from cs5446_project.agents.greedy_planner import pose_cost

        u = self.env.unwrapped
        block = Pose.from_array(self._info["block_pose"])
        commands = list(MacroCommand)
        for _ in range(50):
            r = self.np_random.random() ** 2 * self.goal_offset_pos
            a = self.np_random.uniform(-np.pi, np.pi)
            turn = self.np_random.uniform(-1.0, 1.0) * self.np_random.random() ** 2
            goal = Pose(
                block.x + r * np.cos(a),
                block.y + r * np.sin(a),
                block.theta + turn * self.goal_offset_ang,
            )
            if self.np_random.random() < self.greedy_prob:
                command = min(commands, key=lambda c: pose_cost(subgoal_for(c, block, goal), goal))
            else:
                command = commands[int(self.np_random.integers(len(commands)))]
            subgoal = subgoal_for(command, block, goal)
            # Skip commands that are done already (free successes) and ones
            # that would put the T into a wall.
            if not command_done(command, block, subgoal) and (
                wall_clearance(u, subgoal.to_array()) >= MIN_SUBGOAL_CLEARANCE
            ):
                break
        return command, subgoal

    def config(self) -> dict[str, Any]:
        """Returns the task settings, for saving next to a checkpoint."""
        return {
            "commands_version": VERSION,
            "worker_version": WORKER_VERSIONS[self.frame],
            "max_steps_per_command": self.max_steps_per_command,
            "commands_per_reset": self.commands_per_reset,
            "near_start_prob": self.near_start_prob,
            "wall_start_prob": self.wall_start_prob,
            "greedy_prob": self.greedy_prob,
            "goal_offset_pos": self.goal_offset_pos,
            "goal_offset_ang": self.goal_offset_ang,
            "reward": asdict(self.reward_cfg),
            "obs_dim": OBS_DIM,
        }
