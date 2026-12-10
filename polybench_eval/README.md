# Pearl on PolyBench

Evaluation of a Pearl model on PolyBench/C 4.2.1, written as Tiramisu programs (`polybench_tiramisu/`,
30 kernels x 5 sizes). For each program:

1. `run_pearl.py`: Pearl schedules the program (benchmark mode: legality checks only, no execution) and
   writes the scheduled Tiramisu generator.
2. `time_reference.py`: the original PolyBench/C program, compiled with gcc -O3 -march=native, is timed
   on one thread (reference of the speedups).
3. `measure.py`: the unoptimized Tiramisu program and Pearl's program are compiled and timed with TiraLib's
   PolybenchHarness (28 OpenMP threads); the output arrays of Pearl's program are compared with those of
   the unoptimized program.
4. `export_session.py` merges the 2 sessions (nodes) of a seed, `make_csv.py` writes the CSV of `../results/`.

Timing: 1 discarded warm-up run, then `--runs` runs; time = mean without the minimum and the maximum.
Steps 2 and 3 run one program at a time on an exclusive node, in the same job.

## Setup

| Variable | Content |
|---|---|
| `CONDA_ENV` | `conda create -p <dir> --file conda/tiramisu.txt` (gcc/g++ 13.3.0, the compilers Tiramisu is built with) |
| `RUNTIME_ENV` | `conda create -p <dir> --file conda/runtime.txt` (gcc 13.3.0 for the reference, libgomp 16.2.0 for every timed binary) |
| `TIRAMISU_INSTALL` | install prefix of Tiramisu [`ef179f825bdb`](https://github.com/Tiramisu-Compiler/tiramisu/commit/ef179f825bdb84c14ee2b6c2129f872586210a75) with Halide 14.0.1 (`release/14.x`, `3f7e8908b887`) and LLVM 13.0.1, built with `CONDA_ENV`'s compilers: `CONDA_ENV=... tools/build_tiramisu.sh <prefix> <build dir>` (about 20 minutes on 28 cores) |
| `TIRALIB` | checkout of [TiraLib](https://github.com/Tiramisu-Compiler/TiraLib) at `60b4a62eeeeced0e951980cf1658a402db36c5e5` |
| `POLYBENCH_C` | [PolyBench/C 4.2.1-beta](https://sourceforge.net/projects/polybench/files/polybench-c-4.2.1-beta.tar.gz) extracted (sha256 of the tarball: `426519ee8443a5f2175de6a3e9328cda8917a5e33053d0e8f59855ab56d689a4`) |
| `PYTHON` | Python 3.10 with `../requirements.txt` (default `python`) |

```sh
git clone https://github.com/Tiramisu-Compiler/TiraLib && git -C TiraLib checkout 60b4a62eeeeced0e951980cf1658a402db36c5e5
curl -LO https://sourceforge.net/projects/polybench/files/polybench-c-4.2.1-beta.tar.gz && tar xzf polybench-c-4.2.1-beta.tar.gz
export CONDA_ENV=... RUNTIME_ENV=... TIRAMISU_INSTALL=... TIRALIB=$PWD/TiraLib POLYBENCH_C=$PWD/polybench-c-4.2.1-beta
```

## Run

One job (one node, one seed, one size):

```sh
RUNS=30 BENCHMARKS='function_*_MEDIUM' PEARL_ARGS='--decode sample --seed 0' \
    sbatch --export=ALL [site options] eval.sbatch ../weights/pearl_c2.pt medium_seed0_s1
```

Everything in `../results/` (5 sizes x 5 seeds x 2 nodes = 50 jobs; 30 runs per program, 5 at XLARGE), then the CSV:

```sh
SBATCH_ARGS='--partition=<partition>' ./run_all.sh ../weights/pearl_c2.pt c2
```

Outputs of a job, in `results/<run>/`: `pearl/<program>.json` (schedule found, steps), `schedules/` (scheduled
generators), `reference/<job>.csv`, `baseline/` and `measure/<program>.json` (times of every run, OpenMP runtime
loaded, output check).
