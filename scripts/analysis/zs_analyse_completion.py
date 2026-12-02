
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from cs5446_project.commands import (
    MacroCommand,
    command_done,
    subgoal_for,
)
from cs5446_project.env import Pose

PATH = Path("insights/llm_zeroshot_decisions.jsonl")

# Numerical tolerance for detecting zero T movement
POS_EPS = 1e-6
ANGLE_EPS = 1e-6


def load_records(path):
    """Load ZeroShot decisions grouped by episode."""

    episodes = defaultdict(list)

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            record = json.loads(line)

            episode = record["episode_seed"]
            episodes[episode].append(record)

    return episodes


def analyse_episode(records):
    """Compare command completion at issuance with observed movement."""

    results = []

    # Final command has no subsequent planner decision,
    # so its execution outcome is unavailable.
    for i in range(len(records) - 1):

        current = records[i]
        next_record = records[i + 1]

        # Verify chronological order.
        if (
            next_record["decision_index"]
            != current["decision_index"] + 1
        ):
            raise ValueError(
                "Non-consecutive decisions found: "
                f"{current['decision_index']} -> "
                f"{next_record['decision_index']}"
            )

        # 1. Check whether the command was already satisfied.
        pose = Pose.from_array(current["block_pose"])
        goal = Pose.from_array(current["goal_pose"])

        command = MacroCommand(current["command"])
        subgoal = subgoal_for(command, pose, goal)

        already_done = command_done(command, pose, subgoal)

        # 2. Calculate actual T movement
        next_pose = Pose.from_array(next_record["block_pose"])

        actual_delta = pose.error_to(next_pose)

        zero_movement = (
            np.linalg.norm(actual_delta[:2]) < POS_EPS
            and abs(actual_delta[2]) < ANGLE_EPS
        )

        # 3. Calculate coverage change.
        delta_c = (
            next_record["coverage"] - current["coverage"]
        )

        results.append({
            "decision_index": current.get(
                "decision_index", i + 1
            ),
            "command": command.value,
            "already_done": already_done,
            "zero_movement": zero_movement,
            "both": already_done and zero_movement,
            "delta_c": delta_c,
        })

    return results


def main():
    episodes = load_records(PATH)

    all_results = []

    for episode, records in episodes.items():
        results = analyse_episode(records)

        for result in results:
            result["episode"] = episode

        all_results.extend(results)

    total = len(all_results)

    already_done = sum(
        r["already_done"] for r in all_results
    )

    zero_movement = sum(
        r["zero_movement"] for r in all_results
    )

    both = sum(
        r["both"] for r in all_results
    )

    print("=== OVERALL ===")
    print(f"Commands with observed outcomes: {total}")
    print(
        f"Already satisfied: "
        f"{already_done}/{total} ({already_done / total:.1%})"
    )
    print(
        f"Zero movement: "
        f"{zero_movement}/{total} ({zero_movement / total:.1%})"
    )
    print(
        f"Both conditions: "
        f"{both}/{total} ({both / total:.1%})"
    )

    if already_done:
        print(
            f"P(zero movement | already satisfied): "
            f"{both / already_done:.1%}"
        )

    not_done = total - already_done
    zero_not_done = zero_movement - both

    if not_done:
        print(
            "P(zero movement | not already satisfied): "
            f"{zero_not_done / not_done:.1%}"
        )

    print("\n=== ALREADY-SATISFIED & ZERO-MOVEMENT COMMANDS BY EPISODE ===")

    episode_results = defaultdict(list)

    for result in all_results:
        episode_results[result["episode"]].append(result)

    for episode, results in sorted(episode_results.items()):
        n = len(results)
        both_count = sum(r["both"] for r in results)

        print(
            f"Episode {episode}: "
            f"{both_count}/{n} commands "
            f"({both_count / n:.1%})"
        )


if __name__ == "__main__":
    main()
