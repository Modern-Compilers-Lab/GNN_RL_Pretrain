#!/bin/bash
# Pearl PPO training on a Slurm cluster: one Ray rollout worker per node (28 CPUs each).
# Usage, from the repository root (site options such as --partition go on the command line):
#   sbatch -N <nodes> scripts/slurm/train.sbatch <run_name> [train_ppo_gnn.py arguments, e.g. --config config/c2/train.yaml]
#   RESUME=1 sbatch ...   continue <run_name> from its latest checkpoint and latest saved measurements
# Needs the environment variables of config/config.yaml (TIRAMISU_ROOT, CONDA_ENV, PEARL_DATA, PEARL_WORKDIR).
#SBATCH --exclusive
#SBATCH --ntasks-per-node=1
#SBATCH -c 28
#SBATCH -t 3-00:00:00
#SBATCH -J pearl_train

set -euo pipefail
RUN_NAME=${1:?run name}
shift
PY=${PYTHON:-python}
RAY=${RAY:-ray}
cd "${SLURM_SUBMIT_DIR:-.}"

nodes=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
head=${nodes[0]}
head_ip=$(srun -N1 -n1 -w "$head" hostname -i | awk '{print $1}')
port=6379
export RAY_ADDRESS=$head_ip:$port

srun -N1 -n1 -w "$head" $RAY start --head --node-ip-address="$head_ip" --port=$port \
    --num-cpus=28 --num-gpus=0 --block &
sleep 30
for n in "${nodes[@]:1}"; do
    srun -N1 -n1 -w "$n" $RAY start --address="$RAY_ADDRESS" --num-cpus=28 --num-gpus=0 --block &
done
sleep 60
$RAY status || true

EXTRA=()
if [ "${RESUME:-0}" = "1" ]; then
    # latest checkpoint of RUN_NAME, and the latest saved dataset (it holds the measurements made so far)
    CKPT=$(ls -t "$PEARL_WORKDIR"/models/checkpoint_"${RUN_NAME}"_*.pt | head -1)
    DATA=""
    for f in $(ls -t "$PEARL_WORKDIR"/save/*_updated_*.pkl 2>/dev/null); do
        if $PY -c "import pickle,sys; pickle.load(open(sys.argv[1],'rb'))" "$f" 2>/dev/null; then DATA=$f; break; fi
    done
    CFG=$PEARL_WORKDIR/logs/config_resume_${SLURM_JOB_ID}.yaml
    mkdir -p "$PEARL_WORKDIR/logs"
    cp "${BASE_CFG:-./config/config.yaml}" "$CFG"
    if [ -n "$DATA" ]; then
        sed -i "s#^\(\s*\)dataset_path: .*#\1dataset_path: $DATA#" "$CFG"
    fi
    echo "Resuming $RUN_NAME from $CKPT with dataset ${DATA:-<from config>}"
    EXTRA=(--resume "$CKPT" --config "$CFG")
fi

$PY -u train_ppo_gnn.py --num-nodes "$SLURM_JOB_NUM_NODES" --name "$RUN_NAME" "$@" "${EXTRA[@]}"
