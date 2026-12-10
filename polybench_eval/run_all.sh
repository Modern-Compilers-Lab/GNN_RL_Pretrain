#!/bin/bash
# Full evaluation of one checkpoint as in results/: 5 sizes x 5 sampling seeds x 2 nodes, then the CSV.
# Usage (from polybench_eval/): ./run_all.sh <checkpoint.pt> <tag>
#   SBATCH_ARGS='--partition=... --reservation=...'   site options passed to every sbatch
#   SIZES='MINI SMALL MEDIUM LARGE XLARGE'  SEEDS='0 1 2 3 4'
set -euo pipefail
CKPT=$(readlink -f "${1:?checkpoint}"); TAG=${2:?tag}
SIZES=${SIZES:-MINI SMALL MEDIUM LARGE XLARGE}; SEEDS=${SEEDS:-0 1 2 3 4}
PY=${PYTHON:-python}
jobs=()
for size in $SIZES; do
  runs=30; [ "$size" = XLARGE ] && runs=5
  for s in $SEEDS; do
    common=(--parsable --export=ALL,RUNS=$runs,BENCHMARKS=function_*_$size,PEARL_ARGS="--decode sample --seed $s")
    # shellcheck disable=SC2086
    j1=$(sbatch ${SBATCH_ARGS:-} "${common[@]}" eval.sbatch "$CKPT" "${TAG}_${size}_seed${s}_s1")
    # the second session of a seed runs on another node
    until n=$(squeue -j "$j1" -h -o %N) && [ -n "$n" ] || [ -z "$(squeue -j "$j1" -h)" ]; do sleep 10; done
    # shellcheck disable=SC2086
    j2=$(sbatch ${SBATCH_ARGS:-} --exclude="$n" "${common[@]}" eval.sbatch "$CKPT" "${TAG}_${size}_seed${s}_s2")
    jobs+=("$j1" "$j2")
  done
done
echo "jobs: ${jobs[*]}"
until [ -z "$(squeue -j "$(IFS=,; echo "${jobs[*]}")" -h)" ]; do sleep 60; done
args=()
for s in $SEEDS; do
  dirs=()
  for size in $SIZES; do
    $PY export_session.py --out "${TAG}_${size}_seed$s" "${TAG}_${size}_seed${s}_s1" "${TAG}_${size}_seed${s}_s2"
    dirs+=("results/seeds/${TAG}_${size}_seed$s")
  done
  args+=("$(IFS=,; echo "${dirs[*]}")")
done
$PY make_csv.py --setup ../results/c2_setup.yaml --weights "$CKPT" --out "results/pearl_polybench_${TAG}.csv" "${args[@]}"
