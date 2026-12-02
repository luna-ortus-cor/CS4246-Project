# LLM Decision Logs and Analysis

This directory contains decision-level logs collected from the Zero-Shot and ReAct LLM planners during development evaluations.

## Files

| File | Description |
|---|---|
| `llm_zeroshot_decisions.jsonl` | Zero-Shot planner decisions across 30 development episodes. |
| `llm_react_decisions.jsonl` | ReAct planner decisions across 30 development episodes, including recent execution histories. |

## Data Format

Each JSONL line represents one LLM planning decision and includes the current block pose, goal pose, pose error, coverage and selected macro-command.

ReAct records additionally include the three most recent command outcomes.

## Analysis

The analysis scripts are located in `scripts/analysis/`.

They measure:

- **Already-satisfied commands:** Commands satisfying `command_done()` at issuance.
- **Zero-movement commands:** Commands producing negligible net T-pose change between consecutive planner decisions.
- **Overlap:** Commands satisfying both conditions.

The final command of each episode is excluded from outcome-based analysis because no subsequent planner decision is available.

## Notes

The logs were collected using development seeds `200000–200029` with the scripted worker and the frozen `commands-v1` interface.
