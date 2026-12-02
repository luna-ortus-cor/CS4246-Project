import json
from pathlib import Path

from cs5446_project.agents.llm_planner import LLMPlanner
from cs5446_project.commands import MacroCommand, subgoal_for
from cs5446_project.env import Pose
from cs5446_project.registry import register_planner

REACT_DECISIONS_PATH = Path("insights/llm_react_decisions.jsonl")


@register_planner("reactllm")
class ReactLLMPlanner(LLMPlanner):
    """Selects macro-commands using recent execution feedback.

    Maintains a sliding window of up to three previous commands
    and their intended and observed pose changes. This history
    is included in subsequent LLM requests.

    The history is cleared at the start of each episode.

    Args:
        model: Model identifier used by the configured API provider.
    """
    REACT_INSTRUCTION = """
        You are also provided with a history of up to three previously executed macro-commands. Histories go from least to most recent.

        Each history entry contains:
        - the selected command
        - its intended movement
        - its observed movement
        - coverage before the movement
        - coverage after the movement

        When reviewing previous command outcomes, consider the remaining pose error before deciding whether a command was ineffective.
        - Small observed movements are not necessarily failures when the T-shaped object is already close to its target pose.
        - Compare the actual movement against the intended, goal-capped movement rather than the maximum nominal command step.
        - When the remaining pose errors are small, prioritise commands that make small corrections toward the target rather than large movements away from it.
        - Do not select a command solely because it differs from previously unsuccessful commands. Any change in strategy should be justified by the current pose error and observed feedback.
        - If the T-shaped object is already within the pose-success tolerances but has not reached the coverage threshold, prioritise preserving its current alignment while attempting only necessary corrections.

        If no previous command history is available, select a command using the current state, target pose and coverage.

        Return only a JSON object in the following format:

        ```json
        {
        "direction": "down-right",
        "rotation": "clockwise"
        }
        ```

        Both values must belong to their respective allowed choices, and they must not both be `none`.
      """

    def __init__(self, model: str | None = None):
        super().__init__(model=model)
        self.latest_histories = []
        self.previous_pose = None
        self.previous_command = None
        self.previous_coverage = None
        self.previous_subgoal = None

    def reset(self, seed: int | None = None) -> None:
        super().reset(seed)
        self.latest_histories = []
        self.previous_pose = None
        self.previous_command = None
        self.previous_coverage = None
        self.previous_subgoal = None

    def update_history(self, current_pose: Pose, goal_pose: Pose, coverage: float):
        if self.previous_command is None:
            return

        actual_delta = self.previous_pose.error_to(current_pose)

        intended_delta = self.previous_pose.error_to(self.previous_subgoal)

        history_entry = {
            "command": self.previous_command.value,
            "intended_delta": intended_delta.tolist(),  # intended change
            "actual_delta": actual_delta.tolist(),  # actual change
            "coverage_before": self.previous_coverage,
            "coverage_after": coverage,
        }

        self.latest_histories.append(history_entry)

        # Keep only the three most recent commands.
        self.latest_histories = self.latest_histories[-3:]

    def build_instruction(self):
        return "\n\n".join([self.SHARED_INSTRUCTION, self.REACT_INSTRUCTION])

    def plan(self, obs, info) -> MacroCommand:
        current_pose = Pose.from_array(info["block_pose"])
        goal_pose = Pose.from_array(info["goal_pose"])
        coverage = info["coverage"]

        # Record outcome of the previous command
        self.update_history(current_pose, goal_pose, coverage)

        state = {
            "block_pose": [float(x) for x in info["block_pose"]],
            "pusher_position": [
                float(obs[0]),
                float(obs[1]),
            ],
            "goal_pose": [float(x) for x in info["goal_pose"]],
            "pose_error": [float(x) for x in info["pose_error"]],
            "coverage": coverage,
            "recent_history": self.latest_histories,
        }

        response = self.client.responses.create(
            model=self.model,
            instructions=self.instruction,
            input=json.dumps(state),
        )

        reply = json.loads(response.output_text)

        command = MacroCommand.from_fields(reply["direction"], reply["rotation"])

        self.decision_index += 1

        record = {"episode_seed": self.seed, "decision_index": self.decision_index} | state | {"command": command.value}

        # Store the input and response of the LLM
        self.save_decision(REACT_DECISIONS_PATH, record)

        # Store the information for the next planner call
        self.previous_pose = current_pose
        self.previous_command = command
        self.previous_coverage = coverage
        self.previous_subgoal = subgoal_for(
            command,
            current_pose,
            goal_pose,
        )

        return command
