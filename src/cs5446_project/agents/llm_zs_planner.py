"""Stateless zero-shot LLM planner for Push-T macro-command selection."""

import json
from pathlib import Path

from cs5446_project.agents.llm_planner import LLMPlanner
from cs5446_project.commands import MacroCommand
from cs5446_project.registry import register_planner

ZERO_SHOT_DECISIONS_PATH = Path("insights/llm_zeroshot_decisions.jsonl")


@register_planner("zeroshotllm")
class ZeroShotLLMPlanner(LLMPlanner):
    """Selects Push-T macro-commands using structured zero-shot prompting.

    The planner receives the current block pose, pusher position,
    goal pose, pose error, and coverage. It queries a frozen LLM
    to select one of the 26 macro-commands.

    Each planning decision is independent of previous decisions.
    No conversation history is retained.

    Args:
        model: Model identifier used by the configured API provider.
    """
    ZERO_SHOT_FRAGMENT = """
        Select the translation direction and rotation direction that you expect to make the most useful progress toward the target pose.

        Your response must be a single valid JSON object.

        It must contain exactly two keys:
        - "direction"
        - "rotation"

        Do not include Markdown code fences, explanations, or any text outside the JSON object.
        """

    def __init__(self, model: str | None = None):
        super().__init__(model=model)

    def build_instruction(self):
        return "\n\n".join([LLMPlanner.SHARED_INSTRUCTION, ZeroShotLLMPlanner.ZERO_SHOT_FRAGMENT])

    def plan(self, obs, info) -> MacroCommand:
        state = {
            "block_pose": [float(x) for x in info["block_pose"]],
            "pusher_position": [
                float(obs[0]),
                float(obs[1]),
            ],
            "goal_pose": [float(x) for x in info["goal_pose"]],
            "pose_error": [float(x) for x in info["pose_error"]],
            "coverage": info["coverage"],
        }

        for attempt in range(2):
            response = self.client.responses.create(
                model=self.model,
                instructions=self.instruction,
                input=json.dumps(state),
            )

            try:
                reply = json.loads(response.output_text)

                command = MacroCommand.from_fields(
                    reply["direction"],
                    reply["rotation"],
                )

                self.decision_index += 1

                record = {"episode_seed": self.seed, "decision_index": self.decision_index} | state | {"command": command.value}

                # Store the input and response of the LLM
                self.save_decision(ZERO_SHOT_DECISIONS_PATH, record)

                return command

            except (json.JSONDecodeError, KeyError, ValueError) as e:
                print(f"Invalid response on attempt {attempt + 1}: {e}")

        raise RuntimeError("LLM failed to return a valid macro-command")
