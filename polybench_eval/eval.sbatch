#!/bin/bash
# Evaluate one Pearl checkpoint on PolyBench on one exclusive node:
#   1. Pearl rollouts (benchmark mode, no execution)           -> results/<run>/pearl, schedules/
#   2. original PolyBench/C programs (reference)                -> results/<run>/reference
#   3. unoptimized Tiramisu programs and Pearl's schedules      -> results/<run>/measure, baseline/
# Steps 2 and 3 run one program at a time.
#
# Usage (from polybench_eval/, with the environment of README.md):
#   sbatch [site options] eval.sbatch <checkpoint.pt> <run_name>
# Environment knobs:
#   RUNS=30                       timed runs per program (5 at XLARGE in results/)
#   BENCHMARKS='function_*_MEDIUM'  fnmatch patterns (space separated)
#   PEARL_ARGS='--decode sample --seed 0'   arguments of run_pearl.py
#   WORKERS=28                    parallel rollout processes (step 1 only)
#SBATCH --exclusive
#SBATCH -N 1
#SBATCH -c 28
#SBATCH -t 08:00:00
#SBATCH -J pearl_polybench

set -euo pipefail
CKPT=$(readlink -f "${1:?checkpoint}")
RUN_NAME=${2:?run name}
RUNS=${RUNS:-30}
BENCHMARKS=${BENCHMARKS:-function_*_MEDIUM}
WORKERS=${WORKERS:-28}
PY=${PYTHON:-python}
cd "${SLURM_SUBMIT_DIR:-.}"
RES=results
export POLYEVAL_TMP=/dev/shm/${USER}_polyeval_${SLURM_JOB_ID:-local}
trap 'rm -rf "$POLYEVAL_TMP"' EXIT
mkdir -p "$POLYEVAL_TMP" "$RES/$RUN_NAME"
set -f  # BENCHMARKS holds fnmatch patterns

echo "host=$(hostname) job=${SLURM_JOB_ID:-} run=$RUN_NAME runs=$RUNS benchmarks=$BENCHMARKS"
sha256sum "$CKPT" | tee "$RES/$RUN_NAME/checkpoint.sha256"

# shellcheck disable=SC2086
$PY -W ignore run_pearl.py --model "$CKPT" --run-name "$RUN_NAME" --results-dir "$RES" \
    --benchmarks $BENCHMARKS --workers "$WORKERS" ${PEARL_ARGS:-}
# shellcheck disable=SC2086
$PY time_reference.py --run-name "$RUN_NAME" --results-dir "$RES" --runs "$RUNS" --benchmarks $BENCHMARKS
# shellcheck disable=SC2086
OMP_NUM_THREADS=${OMP_THREADS:-28} $PY -W ignore measure.py --run-name "$RUN_NAME" --results-dir "$RES" \
    --runs "$RUNS" --benchmarks $BENCHMARKS --baseline-dir "$RES/$RUN_NAME/baseline"
