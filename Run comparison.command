#!/bin/zsh
set -eu
cd "${0:A:h}"
export PATH="$PWD/.venv/bin:$PATH"
mkdir -p .runs
for engine in Micro Meso; do
  .venv/bin/python batch.py --engine "$engine" --size 256 --test 64 --seeds 42 73 107
  cp ".runs/$engine-256-64-scores.csv" "results/$engine-256-64-scores.csv"
done
