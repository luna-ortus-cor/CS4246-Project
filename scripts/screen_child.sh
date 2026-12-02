#!/bin/sh
# One-seed screening of child-training variants (see README, "Improving fine positioning").
# Every variant starts from a behaviour-cloned child, trains on random subgoals for the same
# number of env steps, and is judged by `eval-child` plus the hand-coded-parent success.
# Usage: scripts/screen_child.sh [steps] [seed]    (run from the repo root)
set -e
STEPS=${1:-200000}; SEED=${2:-0}; OUT=data/rl/screen; mkdir -p $OUT
export SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=1
PY=${PY:-"uv run python -u -I -m cs5446_project.rl"}

# Behaviour-cloned starting points (the subgoal mix includes small, fine-positioning windows).
[ -f $OUT/bc.pt ] || $PY bc --out $OUT/bc.pt --steps 150000
[ -f $OUT/bc_p2.npz ] || cp $OUT/bc.npz $OUT/bc_p2.npz
[ -f $OUT/bc_p2.pt ] || $PY bc --out $OUT/bc_p2.pt --act-power 2

COMMON="--parent random --no-train-parent --steps $STEPS --start-steps 2000 --eval-every 100000000 \
  --eval-episodes 1 --critic-warmup 5000 --p-her 0.5 --seed $SEED"
run() { name=$1; shift; $PY train --out $OUT/$name $COMMON "$@" > $OUT/$name.log 2>&1; }

# Pairs run in parallel (2 cores).
run base --init $OUT/bc.pt &
run anneal --init $OUT/bc.pt --noise-anneal &
wait
run bonus --init $OUT/bc.pt --reach-bonus 2.0 &
run tdbc --init $OUT/bc.pt --bc-weight 0.5 --bc-data $OUT/bc.npz &
wait
run power2 --init $OUT/bc_p2.pt --act-power 2 &
wait
for n in base anneal bonus tdbc power2; do
  echo "== $n"; $PY eval-child --ckpt $OUT/$n/last.pt --windows 200
  $PY eval --ckpt $OUT/$n/last.pt --parent heuristic --episodes 100 --seed 70000 | tr -d '\n '; echo
done | tee $OUT/summary.txt
