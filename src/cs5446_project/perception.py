"""Reads the Push-T state back from a rendered frame.

The planner and worker act on the T's pose, the goal pose and the pusher's
position and velocity. With an image observation (`OBS_TYPE = "pixels"`)
those are not given, so `PixelPerception` recovers them from the RGB frame
alone. gym-pusht draws every object in its own flat colour, so each is first
segmented by colour, then located by render-and-compare: the object is drawn
with gym-pusht's own drawing routines at a candidate pose, and the pose is
adjusted until the drawing matches the observed pixels. This is exact up to
the renderer itself, which rounds every corner and the pusher's centre to
whole pixels: at 512 px the T and goal come out within ~0.7 px and ~0.5 deg
(median ~0.15 px and ~0.1 deg) and the pusher within ~0.7 px. Moments of the
pixels alone are off by up to ~2 px and ~2 deg.

- **T** (grey-blue): the pixels' centroid, stem axis (largest spread) and
  third moment along it (positive towards the stem's free end) give the
  starting guess for the fit. pymunk draws the T and pusher in no fixed
  order, so where they touch either can hide the other, and each fit ignores
  the other's pixels.
- **Goal** (green T, drawn first): hidden wherever the T or pusher overlap
  it, so the fit ignores those pixels. When part of it is hidden, the fit
  starts from the best poses of a coarse grid, since the moments of the
  visible part can be far off. The goal doesn't move during an episode, so
  the estimate is kept and only redone when more of the goal comes into view.
- **Pusher** (blue disc of radius 15): its centre is drawn rounded to a
  whole pixel, so the fit searches whole-pixel centres.
- **Pusher velocity**: the change in pusher position since the previous
  frame, times the control rate.

Frames smaller than 512 px are upscaled to 512 before segmentation, so any
`observation_width` works, but detail lost in the downscale stays lost.

Attributes:
    ARENA_SIZE: Side of gym-pusht's drawing surface, in arena pixels; one
        pixel of a 512 px frame is one arena pixel.
    PUSHER_RADIUS: Radius gym-pusht draws the pusher with, in pixels.
"""

from __future__ import annotations

from collections.abc import Callable

import cv2
import gymnasium as gym
import numpy as np
import pygame
from gym_pusht.envs.pymunk_override import DrawOptions
from pymunk.space_debug_draw_options import SpaceDebugColor

from cs5446_project.env import DEFAULT_CONTROL_HZ, wrap_angle

ARENA_SIZE = 512
PUSHER_RADIUS = 15

# The T's two convex parts as gym-pusht builds it (`add_tee`, scale 30), in
# the T's local frame, origin at the middle of the bar's top edge.
_TEE_POLYGONS = (
    np.array([[-60.0, 0.0], [60.0, 0.0], [60.0, 30.0], [-60.0, 30.0]]),
    np.array([[-15.0, 30.0], [15.0, 30.0], [15.0, 120.0], [-15.0, 120.0]]),
)
_AREA_CENTROID_Y = (3600.0 * 15.0 + 2700.0 * 75.0) / 6300.0  # bar and stem areas
_TEE_REACH = 125  # px from the T's origin to its farthest drawn pixel, plus margin
_WHITE = SpaceDebugColor(255, 255, 255, 255)


def _masks(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Splits a frame into T, pusher and goal masks by colour.

    Downscaled frames blend each object's edge with what's behind it. Blending
    with the white background shrinks the channel differences but keeps their
    ratio, so the pusher (blue minus red about 4x green minus red) and the T
    (about 2x) are told apart by that ratio, and a pixel counts as an object
    if it is at least about half that object's colour.
    """
    rgb = frame.astype(np.int16)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    goal = (g - r > 47) & (g - b > 47)
    blue = (b - r > 2.9 * (g - r)) & ~goal
    pusher = blue & (b - r > 80)
    block = ~blue & ~goal & (b - r > 17)
    return block, pusher, goal


def _moment_pose(mask: np.ndarray) -> np.ndarray:
    """Rough T pose `[x, y, theta]` from a T-shaped mask's moments.

    Assumes the mask's centroid is the T's area centroid, which is off by
    ~1 px for the outlined block T; `_fit_pose` corrects that.
    """
    rows, cols = np.nonzero(mask)
    pts = np.stack([cols, rows], axis=1).astype(np.float64)
    centroid = pts.mean(axis=0)
    d = pts - centroid
    eigvals, eigvecs = np.linalg.eigh(d.T @ d / len(d))
    axis = eigvecs[:, np.argmax(eigvals)]
    if np.sum((d @ axis) ** 3) < 0:
        axis = -axis
    # The T's local +y (its stem) maps to world (-sin theta, cos theta).
    theta = np.arctan2(-axis[0], axis[1])
    origin = centroid - _AREA_CENTROID_Y * axis
    return np.array([origin[0], origin[1], theta])


class _Canvas:
    """Draws a T at a given pose into a crop, the way gym-pusht does.

    The loss weights each pixel where the drawing and the observation
    disagree by its distance to the observed shape's edge, so it shrinks
    steadily as the drawing slides into place instead of in flat steps. It
    is 0 only for a pixel-exact match.

    Args:
        observed: Observed mask of the object, cropped the same way.
        known: Pixels the loss counts (False where something covers the object).
        origin: Arena `(x, y)` of the crop's top-left pixel.
        outlined: Draw the 2 px outline gym-pusht adds to the block (the goal
            has none).
    """

    def __init__(
        self, observed: np.ndarray, known: np.ndarray, origin: tuple[int, int], outlined: bool
    ):
        self.origin = np.array(origin, dtype=np.float64)
        self.outlined = outlined
        h, w = observed.shape
        self.surface = pygame.Surface((w, h), depth=8)
        self.draw = DrawOptions(self.surface)
        # Cost of drawing a pixel: its distance to the object or its cover
        # (0 on either). Cost of leaving an observed pixel undrawn: its
        # distance to the object's edge.
        outside = cv2.distanceTransform((~(observed | ~known)).astype(np.uint8), cv2.DIST_L2, 3)
        inside = cv2.distanceTransform(observed.astype(np.uint8), cv2.DIST_L2, 3)
        self._drawn_cost = outside - inside
        self._base = float(inside.sum())

    def loss(self, pose: np.ndarray) -> float:
        """Distance-weighted disagreement between the T drawn at `pose` and the observation."""
        self.surface.fill(0)
        c, s = np.cos(pose[2]), np.sin(pose[2])
        rot = np.array([[c, -s], [s, c]])
        for poly in _TEE_POLYGONS:
            # Same float vertices as pymunk; gym-pusht's drawing rounds them.
            verts = [tuple(v) for v in poly @ rot.T + pose[:2] - self.origin]
            if self.outlined:
                self.draw.draw_polygon(verts, 0.0, _WHITE, _WHITE)
            else:
                pygame.draw.polygon(self.surface, 255, [(round(x), round(y)) for x, y in verts])
        drawn = pygame.surfarray.pixels2d(self.surface).T != 0
        return self._base + float(self._drawn_cost[drawn].sum())


def _crop(mask: np.ndarray, margin: int) -> tuple[slice, slice, tuple[int, int]]:
    rows, cols = np.nonzero(mask)
    h, w = mask.shape
    r0, c0 = max(rows.min() - margin, 0), max(cols.min() - margin, 0)
    r1, c1 = min(rows.max() + margin + 1, h), min(cols.max() + margin + 1, w)
    return slice(r0, r1), slice(c0, c1), (c0, r0)


def _centred(pose: np.ndarray, sign: float) -> np.ndarray:
    # Converts the T's origin pose to its area-centroid pose (sign +1) or
    # back (sign -1); both share theta.
    axis = np.array([-np.sin(pose[2]), np.cos(pose[2])])  # the T's local +y
    return np.array([*(pose[:2] + sign * _AREA_CENTROID_Y * axis), pose[2]])


def _fit_pose(
    loss: Callable[[np.ndarray], float],
    starts: list[np.ndarray],
    step: tuple[float, float],
    restarts: int = 8,
) -> tuple[np.ndarray, float]:
    """Pattern search over the T's pose from the best of `starts`.

    The search turns the T about its centroid rather than its origin (the
    middle of the bar's top edge), so position and angle steps don't
    interfere. Because gym-pusht rounds the T's corners to whole pixels, the
    loss is flat in places and the search can stop just short of the answer;
    it then restarts from nearby poses until the loss is 0 (a pixel-exact
    match) or `restarts` run out.

    Args:
        loss: Loss of an origin pose `(x, y, theta)`; 0 for an exact match.
        starts: Candidate origin poses; the search starts from the one with
            the lowest loss.
        step: Initial step in pixels and degrees; halved down to 1/50 px and deg.
        restarts: Most extra searches from jittered copies of the best pose.

    Returns:
        The best origin pose found and its loss.
    """
    rng = np.random.default_rng(0)  # deterministic: same frame, same estimate
    jitter = np.array([1.0, 1.0, np.deg2rad(1.0)])
    losses = [loss(s) for s in starts]
    best_loss = min(losses)
    best = _centred(np.asarray(starts[losses.index(best_loss)], dtype=np.float64), 1.0)
    for attempt in range(restarts + 1):
        if attempt == 0:
            pose, pose_loss, first = best, best_loss, np.array(step)
        elif best_loss == 0:
            break
        else:
            pose = best + rng.uniform(-jitter, jitter)
            pose_loss, first = loss(_centred(pose, -1.0)), np.array([1.0, 1.0])
        steps = np.array([first[0], first[0], np.deg2rad(first[1])])
        while steps[0] >= 0.02:
            improved = False
            for i in range(3):
                for sign in (1.0, -1.0):
                    cand = pose.copy()
                    cand[i] += sign * steps[i]
                    cand_loss = loss(_centred(cand, -1.0))
                    if cand_loss < pose_loss:
                        pose, pose_loss, improved = cand, cand_loss, True
            if not improved:
                steps /= 2
        if pose_loss < best_loss:
            best, best_loss = pose, pose_loss
    return _centred(best, -1.0), best_loss


def is_image_space(space: gym.Space) -> bool:
    """Whether observations from `space` are RGB frames (`pixels` obs types).

    Args:
        space: An env's observation space.

    Returns:
        True for an `(H, W, 3)` Box, or a Dict with a "pixels" entry.
    """
    if isinstance(space, gym.spaces.Dict):
        return "pixels" in space.spaces
    return isinstance(space, gym.spaces.Box) and len(space.shape) == 3


class PixelPerception:
    """Estimates `block_pose`, `goal_pose`, `pos_agent` and `vel_agent` from frames.

    Call `reset` at the start of every episode and `observe` once per frame,
    in order: velocity and the goal estimate carry over between frames.

    Args:
        control_hz: Env actions per second, to turn the per-frame pusher
            displacement into a velocity.
    """

    def __init__(self, control_hz: int = DEFAULT_CONTROL_HZ):
        self.control_hz = control_hz
        self.reset()

    def reset(self) -> None:
        """Forgets the previous episode's goal, T and pusher."""
        self._goal: np.ndarray | None = None
        self._goal_visible = 0
        self._goal_hidden = True
        self._block: np.ndarray | None = None
        self._pusher: np.ndarray | None = None

    def observe(self, obs) -> dict:
        """Estimates the state shown in one frame.

        Args:
            obs: An RGB frame `(H, W, 3)` of a gym-pusht scene, or a dict with
                a "pixels" frame (and optionally "agent_pos", which is then
                used as the pusher position instead of estimating it).

        Returns:
            Dict with `block_pose` and `goal_pose` (`[x, y, theta]`, theta
            wrapped) and `pos_agent` and `vel_agent` (`[x, y]`), in arena
            pixels: the same keys and units as the env's `info`.

        Raises:
            ValueError: If the first frame of an episode shows no T, goal or
                pusher.
        """
        agent_pos = None
        if isinstance(obs, dict):
            agent_pos = obs.get("agent_pos")
            obs = obs["pixels"]
        frame = np.asarray(obs)
        if frame.shape[:2] != (ARENA_SIZE, ARENA_SIZE):
            frame = cv2.resize(frame, (ARENA_SIZE, ARENA_SIZE), interpolation=cv2.INTER_LINEAR)
        block, pusher, goal = _masks(frame)

        # Anything not seen in this frame keeps its last estimate.
        if block.any():
            self._block = self._block_pose(block, pusher)
        if agent_pos is not None:
            pos = np.asarray(agent_pos, dtype=np.float64)
        elif pusher.any():
            pos = self._pusher_position(pusher, block)
        else:
            pos = self._pusher
        if goal.any():
            self._update_goal(goal, block | pusher)
        if self._block is None or self._goal is None or pos is None:
            raise ValueError("frame does not show the T, the goal and the pusher")

        vel = np.zeros(2) if self._pusher is None else (pos - self._pusher) * self.control_hz
        self._pusher = pos
        return {
            "block_pose": self._block.copy(),
            "goal_pose": self._goal.copy(),
            "pos_agent": pos.copy(),
            "vel_agent": vel,
        }

    def _block_pose(self, mask: np.ndarray, cover: np.ndarray) -> np.ndarray:
        # Room for a T tip hidden under the pusher.
        rows, cols, origin = _crop(mask, margin=2 * PUSHER_RADIUS)
        canvas = _Canvas(mask[rows, cols], ~cover[rows, cols], origin, outlined=True)
        # The T moves a few pixels per frame at most, so the last estimate is
        # usually the best start. The moments can mistake the stem end for
        # the bar end, so their flip is a candidate too.
        moments = _moment_pose(mask)
        starts = [moments, _centred(_centred(moments, 1.0) + (0.0, 0.0, np.pi), -1.0)]
        if self._block is not None:
            starts.append(self._block)
        pose, _ = _fit_pose(canvas.loss, starts, step=(2.0, 2.0))
        return np.array([pose[0], pose[1], wrap_angle(pose[2])])

    def _update_goal(self, goal: np.ndarray, cover: np.ndarray) -> None:
        visible = int(np.count_nonzero(goal))
        if self._goal is not None and (not self._goal_hidden or visible <= self._goal_visible):
            return  # the goal can't have moved, and no more of it is in view
        near = cv2.dilate(cover.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        hidden = bool((near & goal).any())
        if hidden:
            # Room for the parts of the T under the cover. The moments of a
            # partly hidden goal can be far off, so start from the best few
            # poses of a coarse grid over where the visible part could belong.
            rows, cols, origin = _crop(goal, margin=_TEE_REACH)
            canvas = _Canvas(goal[rows, cols], ~cover[rows, cols], origin, outlined=False)
            starts = sorted(_grid_starts(goal), key=canvas.loss)[:4]
            pose = min(
                (_fit_pose(canvas.loss, [s], step=(4.0, 4.0)) for s in starts), key=lambda r: r[1]
            )[0]
        else:
            rows, cols, origin = _crop(goal, margin=4)
            canvas = _Canvas(goal[rows, cols], np.ones_like(goal[rows, cols]), origin, False)
            moments = _moment_pose(goal)
            flipped = _centred(_centred(moments, 1.0) + (0.0, 0.0, np.pi), -1.0)
            pose, _ = _fit_pose(canvas.loss, [moments, flipped], step=(2.0, 2.0))
        self._goal = np.array([pose[0], pose[1], wrap_angle(pose[2])])
        self._goal_visible = visible
        self._goal_hidden = hidden

    def _pusher_position(self, mask: np.ndarray, cover: np.ndarray) -> np.ndarray:
        rows, cols = np.nonzero(mask)
        guess = np.round([cols.mean(), rows.mean()]).astype(int)
        # The disc is drawn at a whole-pixel centre, so try every centre near
        # the centroid (which the T can pull a few pixels off by hiding part
        # of the disc). Padding keeps the window inside the arrays.
        k = _PUSHER_STENCIL.shape[0] // 2
        pad = k + _PUSHER_SEARCH
        mask = np.pad(mask, pad)
        known = ~np.pad(cover, pad, constant_values=True)
        # Window of +-pad around the guess; in padded coords it starts at the guess.
        win = (slice(guess[1], guess[1] + 2 * pad + 1), slice(guess[0], guess[0] + 2 * pad + 1))
        observed, known = mask[win], known[win]
        drawn = np.zeros_like(observed)
        best, best_loss = guess, None
        for dy in range(-_PUSHER_SEARCH, _PUSHER_SEARCH + 1):
            for dx in range(-_PUSHER_SEARCH, _PUSHER_SEARCH + 1):
                drawn[:] = False
                r0, c0 = _PUSHER_SEARCH + dy, _PUSHER_SEARCH + dx
                drawn[r0 : r0 + 2 * k + 1, c0 : c0 + 2 * k + 1] = _PUSHER_STENCIL
                cand_loss = int(np.count_nonzero((drawn ^ observed) & known))
                if best_loss is None or cand_loss < best_loss:
                    best, best_loss = guess + (dx, dy), cand_loss
        return best.astype(np.float64)


def _grid_starts(goal: np.ndarray, spacing: int = 12) -> list[np.ndarray]:
    """Candidate origin poses for a partly hidden goal.

    Centroids every `spacing` px over the visible goal's bounding box (the
    hidden part extends it by up to the T's size), at 16 orientations.
    """
    rows, cols = np.nonzero(goal)
    span = int(_AREA_CENTROID_Y) + 40
    xs = np.arange(cols.min() - span, cols.max() + span + 1, spacing, dtype=np.float64)
    ys = np.arange(rows.min() - span, rows.max() + span + 1, spacing, dtype=np.float64)
    near = cv2.dilate(goal.astype(np.uint8), np.ones((2 * span + 1,) * 2, np.uint8)).astype(bool)
    starts = []
    for theta in np.arange(16) * np.pi / 8:
        for x in xs:
            for y in ys:
                xi, yi = int(x), int(y)
                if 0 <= yi < goal.shape[0] and 0 <= xi < goal.shape[1] and near[yi, xi]:
                    starts.append(_centred(np.array([x, y, theta]), -1.0))
    return starts


def _pusher_stencil() -> np.ndarray:
    # The pusher as gym-pusht draws it (`DrawOptions.draw_circle`), centred.
    k = PUSHER_RADIUS + 1
    surface = pygame.Surface((2 * k + 1, 2 * k + 1), depth=8)
    pygame.draw.circle(surface, 255, (k, k), PUSHER_RADIUS, 0)
    return pygame.surfarray.array2d(surface).T != 0


_PUSHER_STENCIL = _pusher_stencil()
_PUSHER_SEARCH = 5  # px the centre may be from the rounded centroid
