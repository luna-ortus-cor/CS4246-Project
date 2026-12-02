#!/bin/sh
# Parent arms over a trained child: frozen / none / hiro / hac (one seed each).
# Usage: scripts/parent_arms.sh <child.pt> [steps] [seed]    (run from the repo root)
# Output goes to data/rl/arms_seed<seed> (override with OUT=...).
set -e
CHILD=$1; STEPS=${2:-200000}; SEED=${3:-0}; OUT=${OUT:-data/rl/arms_seed$SEED}; mkdir -p $OUT
export SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=1
PY=${PY:-"uv run python -u -I -m cs5446_project.rl"}  # override PY on Colab: PY="python -u -m cs5446_project.rl"
COMMON="--init $CHILD --steps $STEPS --start-steps 5000 --eval-every 50000 --eval-episodes 20 --seed $SEED"
run() { name=$1; shift; $PY train --out $OUT/$name $COMMON "$@" > $OUT/$name.log 2>&1; }
run frozen --freeze-child --relabel none &
run none --relabel none &
wait
run hiro --relabel hiro &
run hac --relabel hac &
wait
for n in frozen none hiro hac; do
  echo "== $n"; $PY eval --ckpt $OUT/$n/last.pt --episodes 100 --seed 70000 | tr -d '\n '; echo
done | tee $OUT/summary.txt
