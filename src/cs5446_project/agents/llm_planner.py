import json
import os
from abc import abstractmethod

from openai import OpenAI

from cs5446_project.agents.base import Planner


class LLMPlanner(Planner):
    SHARED_INSTRUCTION = """
        You are a high-level planner for the Push-T manipulation task.

        Your objective is to move a T-shaped object from its current pose toward a specified target pose by selecting one macro-command at a time.

        The environment operates within a 512 × 512 pixel workspace, with the origin at the top-left corner.

        The coordinate conventions are:

        - Positive x corresponds to movement to the right.
        - Positive y corresponds to movement downward.
        - Positive theta corresponds to clockwise rotation.
        - All angles are expressed in radians.

        Each macro-command consists of two components:

        **1. Translation direction**

        Select one of the following:

        - `none`: No translation.
        - `right`: Translate right.
        - `down-right`: Translate diagonally down-right.
        - `down`: Translate downward.
        - `down-left`: Translate diagonally down-left.
        - `left`: Translate left.
        - `up-left`: Translate diagonally up-left.
        - `up`: Translate upward.
        - `up-right`: Translate diagonally up-right.

        A translation command moves the T-shaped object by up to 60 pixels along the selected direction. For diagonal movements, the translation is distributed equally between the horizontal and vertical axes, resulting in approximately 42.43 pixels along each axis before any goal-based capping.

        **2. Rotation direction**

        Select one of the following:

        - `none`: No rotation.
        - `clockwise`: Rotate clockwise by up to 30 degrees.
        - `counterclockwise`: Rotate counterclockwise by up to 30 degrees.

        Translation and rotation may be executed simultaneously.

        The combination `direction = none` and `rotation = none` is invalid. There are 26 valid macro-commands.

        For each command, the requested movement components pointing toward the goal are capped at the remaining error along those components, preventing overshooting of the target pose in the nominal subgoal. Components pointing away from the goal are not capped by this rule.

        Each macro-command specifies a desired change in the T-shaped object's pose. A low-level worker attempts to execute the command through physical pushing. Actual movement may differ from the intended movement because of contact dynamics and workspace boundaries.

        You are given:

        - The current T-shaped object's position and orientation.
        - The current pusher position.
        - The target T-shaped object's position and orientation.
        - The pose errors `dx`, `dy` and `dtheta`.
        - The current coverage of the T-shaped object

        The pose errors are defined as:

        - `dx = goal_x - block_x`
        - `dy = goal_y - block_y`
        - `dtheta = wrap(goal_theta - block_theta)`, with the angle wrapped to [-π, π).

        The environment's primary success criterion is achieving greater than 95% overlap between the T-shaped object and its target region. The pose-error thresholds are an additional evaluation criterion.
        """

    def __init__(self, model: str | None = None):
        self.client = OpenAI(
                    base_url = os.environ["OPENAI_BASE_URL"],
                    api_key = os.environ["OPENROUTER_API_KEY"],
                    timeout = 30.0,
                    max_retries = 1,
                )
        self.model = model or os.getenv("MODEL", "default")
        self.instruction = self.build_instruction()

    def save_decision(self, path, record:dict):
        path.parent.mkdir(parents=True, exist_ok=True)

        # Append the jsonl files
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def reset(self, seed: int | None = None) -> None:
        self.seed = seed
        self.decision_index = 0

    @abstractmethod
    def build_instruction(self):
        pass
