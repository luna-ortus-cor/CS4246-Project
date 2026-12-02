"""Pins the frozen command interface (commands-v1). A failure here means the
spec changed: agree it with the team and bump `commands.VERSION`."""

import json

import numpy as np
import pytest

from cs5446_project import registry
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
    vocabulary_text,
)
from cs5446_project.env import Pose, make_env
from cs5446_project.rollout import run_episode

FAR_GOAL = Pose(500.0, 500.0, 3.0)  # far in +x, +y and +theta, so no capping


def test_frozen_constants():
    assert VERSION == "commands-v1"
    assert TRANSLATE_STEP == 60.0 and ROTATE_STEP == pytest.approx(np.deg2rad(30))
    assert DONE_TIGHT == pytest.approx((5.0, np.deg2rad(3)))
    assert DONE_LOOSE == pytest.approx((15.0, np.deg2rad(10)))
    assert STEPS_PER_COMMAND == 30


def test_vocabulary_is_direction_times_rotation():
    cmds = list(MacroCommand)
    assert len(cmds) == 26 and len(set(cmds)) == 26
    pairs = {(c.direction, c.rotation) for c in cmds}
    assert (Direction.NONE, Rotation.NONE) not in pairs
    assert len(pairs) == len(Direction) * len(Rotation) - 1
    assert [MacroCommand.from_index(c.index) for c in cmds] == cmds
    assert MacroCommand.RIGHT_CCW.index == 0 and MacroCommand.CCW.index == 25


def test_legacy_aliases():
    assert MacroCommand.TRANSLATE_POS_X is MacroCommand.RIGHT
    assert MacroCommand.TRANSLATE_NEG_Y is MacroCommand.UP
    assert MacroCommand.ROTATE_POS is MacroCommand.CW


def test_from_fields_parses_llm_style_replies():
    reply = json.loads('{"direction": "down-right", "rotation": "clockwise"}')
    assert MacroCommand.from_fields(**reply) is MacroCommand.DOWN_RIGHT_CW
    with pytest.raises(ValueError):
        MacroCommand.from_fields("none", "none")
    with pytest.raises(ValueError):
        MacroCommand.from_fields("sideways", "none")


def test_screen_conventions():
    # +y is down and +theta is clockwise on screen.
    assert MacroCommand.DOWN.delta[1] > 0 and MacroCommand.CW.delta[2] > 0
    sub = subgoal_for(MacroCommand.UP_LEFT_CW, Pose(250, 250, 0.0), Pose(0, 0, 3.0))
    step = TRANSLATE_STEP / np.sqrt(2)
    assert (sub.x, sub.y, sub.theta) == pytest.approx((250 - step, 250 - step, ROTATE_STEP))


def test_uncapped_far_from_goal():
    sub = subgoal_for(MacroCommand.DOWN_RIGHT_CW, Pose(100, 100, 0.0), FAR_GOAL)
    step = TRANSLATE_STEP / np.sqrt(2)
    assert (sub.x, sub.y, sub.theta) == pytest.approx((100 + step, 100 + step, ROTATE_STEP))


def test_capped_near_goal_never_overshoots():
    goal = Pose(256.0, 256.0, np.pi / 4)
    pose = Pose(246.0, 300.0, np.pi / 4 - np.deg2rad(5))
    sub = subgoal_for(MacroCommand.UP_RIGHT_CW, pose, goal)
    assert (sub.x, sub.theta) == pytest.approx((256.0, np.pi / 4))  # capped at the goal
    assert sub.y == pytest.approx(300.0 - TRANSLATE_STEP / np.sqrt(2))  # 42 px < 44 px left
    # Components pointing away from the goal are not capped.
    away = subgoal_for(MacroCommand.LEFT, pose, goal)
    assert away.x == pytest.approx(246.0 - TRANSLATE_STEP)


def test_command_done_tolerances():
    sub = Pose(100.0, 100.0, 0.0)
    right = MacroCommand.RIGHT
    assert command_done(right, Pose(96.0, 88.0, np.deg2rad(8)), sub)  # along 4, across 12, 8 deg
    assert not command_done(right, Pose(94.0, 100.0, 0.0), sub)  # 6 px short along
    assert not command_done(right, Pose(100.0, 84.0, 0.0), sub)  # 16 px across
    assert not command_done(right, Pose(100.0, 100.0, np.deg2rad(11)), sub)
    assert not command_done(MacroCommand.RIGHT_CW, Pose(100.0, 100.0, np.deg2rad(4)), sub)
    assert command_done(MacroCommand.CW, Pose(110.0, 90.0, np.deg2rad(2)), sub)  # 14 px, 2 deg


def test_vocabulary_text_lists_every_command():
    lines = vocabulary_text().splitlines()
    assert len(lines) == 26 and lines[0].startswith("right/counterclockwise:")


def test_greedy_planner_picks_toward_goal():
    planner = registry.PLANNERS["greedy"]()
    info = {"block_pose": np.array([150.0, 150.0, 0.0]), "goal_pose": np.array([256, 256, 0.8])}
    assert planner.plan(None, info) is MacroCommand.DOWN_RIGHT_CW


def test_hierarchy_uses_frozen_budget_and_logs_fields():
    env = make_env(max_episode_steps=40)
    agent = registry.build_agent(env, agent="hierarchical", planner="greedy", worker="scripted")
    assert agent.max_steps_per_command == STEPS_PER_COMMAND
    r = run_episode(env, agent, seed=0, record_transitions=True)
    env.close()
    t = r.transitions[0]
    assert t["new_command"] and t["command"] == f"{t['direction']}/{t['rotation']}"
    starts = [i for i, x in enumerate(r.transitions) if x["new_command"]] + [len(r.transitions)]
    assert max(np.diff(starts)) <= STEPS_PER_COMMAND
