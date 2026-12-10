# Pearl: deep reinforcement learning autoscheduler for Tiramisu

Pearl schedules Tiramisu programs with a graph attention network policy trained with PPO: at each step it
picks a loop transformation (interchange, tiling, parallelization, unrolling, ...) for the program, until it
chooses to stop.

This repository contains the training code, the trained weights, and the evaluation on PolyBench with
its results:

| Path | Content |
|---|---|
| `train_ppo_gnn.py`, `agent/`, `env_api/`, `config/` | PPO training (Ray rollout workers) and the Tiramisu environment |
| `evaluate_ppo_gnn.py` | evaluation of a model on a dataset of programs |
| `weights/` | `pretrained_encoder.pt` (starting point of training) and `pearl_c2.pt` (trained policy), see `weights/README.md` |
| `polybench_eval/` | evaluation on PolyBench/C 4.2.1 (30 kernels x 5 sizes, written as Tiramisu programs) |
| `results/` | execution times of Pearl's schedules on PolyBench, with the full setup (`results/README.md`) |
| `scripts/slurm/train.sbatch` | multi-node training on a Slurm cluster |

## Install

1. Python 3.10 and the packages of `requirements.txt`:
   ```sh
   pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
   ```
2. The compilers: `conda create -p <dir> --file polybench_eval/conda/tiramisu.txt` (conda-forge gcc/g++ 13.3.0),
   then `export CONDA_ENV=<dir>`.
3. Tiramisu, built from source with these compilers (see Tiramisu's `README.md`, "Building Tiramisu from Sources"):
   - training: commit [`ef8659c6dbd7`](https://github.com/Tiramisu-Compiler/tiramisu/commit/ef8659c6dbd7b31e7d93e06df2a83d2b4bf31478);
   - evaluation (`results/`): commit [`ef179f825bdb`](https://github.com/Tiramisu-Compiler/tiramisu/commit/ef179f825bdb84c14ee2b6c2129f872586210a75), Halide 14.0.1, LLVM 13.0.1: `polybench_eval/tools/build_tiramisu.sh` builds all of it.

## Reproduce the PolyBench results

`polybench_eval/README.md` has the details. In short, with the environment variables of that file set:

```sh
cd polybench_eval
# one program, greedy decoding, one node:
python run_pearl.py --model ../weights/pearl_c2.pt --run-name try --benchmarks function_gemm_MEDIUM
python time_reference.py --run-name try --benchmarks function_gemm_MEDIUM
python measure.py --run-name try --benchmarks function_gemm_MEDIUM --runs 30
# everything in results/ (Slurm): 5 sizes x 5 seeds x 2 nodes, then the CSV
SBATCH_ARGS='--partition=<partition>' ./run_all.sh ../weights/pearl_c2.pt c2
```

## Train

The training programs and their measured execution times are read from the pickle files named in
`config/config.yaml` (`cpps_path`, `dataset_path`); they are not part of this repository.

```sh
export TIRAMISU_ROOT=<tiramisu source tree, built> CONDA_ENV=<conda env> PEARL_DATA=<dataset dir> PEARL_WORKDIR=<work dir>
python train_ppo_gnn.py --config config/config.yaml --name my_run          # one machine
sbatch -N 50 scripts/slurm/train.sbatch my_run --config config/c2/train.yaml  # Slurm, one Ray worker per node
RESUME=1 BASE_CFG=config/c2/train.yaml sbatch -N 50 scripts/slurm/train.sbatch my_run   # continue from the last checkpoint
```

Options of `train_ppo_gnn.py`: `--save-every N` (checkpoint with model, optimizer and update index every N
updates), `--resume CKPT`, `--tag` (dataset tag, default `2.5k`), `--log-ratio` (use the log-probability
difference itself as the PPO ratio, as earlier versions of this code did).
