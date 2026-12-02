import json

from cs5446_project.agents.llm_planner import LLMPlanner
from cs5446_project.commands import MacroCommand
from cs5446_project.registry import register_planner


@register_planner("convohistllm")
class ConvoHistLLMPlanner(LLMPlanner):
    """Selects macro-commands using recent conversation history.

    Retains up to three previous state-command interactions
    and includes them as conversation messages in subsequent
    LLM requests.

    The history is cleared between episodes.

    Args:
        model: Model identifier used by the configured API provider.
    """
    CONVO_HIST_FRAGMENT = """
        The conversation history contains previous planning decisions and their corresponding environment states. Each previous macro-command has already been executed by the worker. The most recent state represents the current environment after those executions. Prioritise the current state and target pose over previous decisions, and do not assume that an earlier command remains appropriate.

        Select the translation direction and rotation direction that you expect to make the most useful progress toward the target pose.

        Your response must be a single valid JSON object.

        It must contain exactly two keys:
        - "direction"
        - "rotation"

        Do not include Markdown code fences, explanations, or any text outside the JSON object.
        """

    def __init__(self, model: str | None=None):
        super().__init__(model)
        self.history = []

    def build_instruction(self):
        return "\n\n".join([self.SHARED_INSTRUCTION, self.CONVO_HIST_FRAGMENT])

    def reset(self, seed: int | None = None) -> None:
        super().reset(seed)
        self.history = []

    def plan(self, obs, info) -> MacroCommand:

        messages = []

        # Include the last 3 interactions
        for interaction in self.history:
            messages.append({"role": "user", "content": json.dumps(interaction["state"])})
            messages.append({"role": "assistant", "content": json.dumps(interaction["command"])})

        current_state = {
            "block_pose": [float(x) for x in info["block_pose"]],
            "pusher_position": [
                float(obs[0]),
                float(obs[1]),
            ],
            "goal_pose": [float(x) for x in info["goal_pose"]],
            "pose_error": [float(x) for x in info["pose_error"]],
            "coverage": info["coverage"],
        }

        # Append the current state.
        messages.append(
            {
                "role": "user",
                "content": json.dumps(current_state),
            }
        )

        for attempt in range(2):
            response = self.client.responses.create(
                model=self.model,
                instructions=self.instruction,
                input=messages,
            )

            try:
                reply = json.loads(response.output_text)

                command = MacroCommand.from_fields(
                    reply["direction"],
                    reply["rotation"],
                )

                self.history.append(
                    {
                        "state": current_state,
                        "command": {
                            "direction": command.direction.value,
                            "rotation": command.rotation.value,
                        },
                    }
                )

                # Retain at most 3 latest histories
                self.history = self.history[-3:]

                return command

            except (json.JSONDecodeError, KeyError, ValueError) as e:
                print(f"Invalid response on attempt {attempt + 1}: {e}")

        raise RuntimeError("LLM failed to return a valid macro-command")
