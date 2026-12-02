#!/usr/bin/env bash
# Runs Li Hao's zero-shot LLM planner on Marcus's PPO worker (T frame, run 0) on test100.
# Usage, from the repo root:  bash scripts/run_llm_ppo_worker.sh
set -euo pipefail
cd "$(dirname "$0")/.."

[ -f .env.llm ] || { echo "missing .env.llm"; exit 1; }
set -a; source .env.llm; set +a
for v in OPENAI_BASE_URL OPENROUTER_API_KEY MODEL; do
  [ -n "${!v:-}" ] || { echo "$v is empty in .env.llm"; exit 1; }
done

NAME=zeroshotllm-ppoworker-t-s0
echo "model: $MODEL  ->  results/${NAME}__test100__contained.json"

# Keep Li Hao's committed decision log unchanged: save this run's decisions separately.
LOG=insights/llm_zeroshot_decisions.jsonl
cp "$LOG" "$LOG.bak"
restore() { mv "$LOG.bak" "$LOG"; }
trap restore EXIT

uv sync -q
uv run cs5446-project --agent hierarchical --planner zeroshotllm \
  --worker neural --worker-checkpoint models/macro/macro-v2-s0-ext \
  --benchmark test100 --name "$NAME" --processes 4 --progress --meta "model=$MODEL"

# Decisions made by this run = lines appended to the log.
tail -n +"$(( $(wc -l < "$LOG.bak") + 1 ))" "$LOG" > "results/${NAME}__decisions.jsonl"
echo "decisions saved to results/${NAME}__decisions.jsonl"
