#!/usr/bin/env python
"""Time the original PolyBench/C programs, the reference of the speedups.

For every benchmark of a run, the original PolyBench/C 4.2.1 kernel is compiled with

    $CC <kernel>.c utilities/polybench.c -I utilities -I <kernel dir> -O3 -march=native \
        -D<SIZE>_DATASET -DPOLYBENCH_TIME -lm

(-mcmodel=medium is added only if the link fails with the default code model, and recorded),
run once as a warm-up (discarded), then `--runs` times with OMP_NUM_THREADS=1. The time is the
mean of the runs without the minimum and the maximum. Programs run one at a time; run this on
an exclusive node, in the same job as measure.py.

Environment:
    POLYBENCH_C   PolyBench/C 4.2.1 source directory (utilities/, linear-algebra/, ...)
    RUNTIME_ENV   conda environment whose x86_64-conda-linux-gnu-cc is used (conda/runtime.txt; override with CC)

Writes results/<run>/reference/<job>.csv.

Usage:
    python time_reference.py --run-name NAME --benchmarks 'function_*_MEDIUM' [--runs 30]
"""

import argparse
import csv
import fnmatch
import os
import re
import socket
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
POLYBENCH_TIRAMISU = HERE / "polybench_tiramisu"
CATEGORIES = ("datamining", "linear-algebra", "medley", "stencils")
DATASET = {"MINI": "MINI", "SMALL": "SMALL", "MEDIUM": "MEDIUM", "LARGE": "LARGE", "XLARGE": "EXTRALARGE"}
TIMEOUT = 600  # seconds per execution


def key(name):
    """fdtd_2d, fdtd-2d -> fdtd2d"""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def polybench_kernels(root):
    """{key: (PolyBench name, source file, category)} for the 30 kernels."""
    kernels = {}
    for cat in CATEGORIES:
        for src in sorted((root / cat).rglob("*.c")):
            if src.stem == src.parent.name:
                kernels[key(src.stem)] = (src.stem, src, str(src.parent.parent.relative_to(root)))
    assert len(kernels) == 30, f"expected the 30 PolyBench kernels under {root}, found {len(kernels)}"
    return kernels


def split_name(name):
    """function_fdtd_2d_LARGE -> (fdtd_2d, LARGE)"""
    bench, size = name[len("function_"):].rsplit("_", 1)
    return bench, size


def trimmed(times):
    """Mean without the minimum and the maximum; deviation = max |t - mean| / mean of the kept runs (%)."""
    ts = sorted(times)
    kept = ts[1:-1] if len(ts) >= 5 else ts
    mean = sum(kept) / len(kept)
    return mean, 100.0 * max(abs(t - mean) for t in kept) / mean


def build(cc, src, utilities, size, out):
    flags = ["-O3", "-march=native", f"-D{DATASET[size]}_DATASET"]
    cmd = [cc, str(src), str(utilities / "polybench.c"), f"-I{utilities}", f"-I{src.parent}", *flags,
           "-DPOLYBENCH_TIME", "-o", str(out), "-lm"]
    if subprocess.run(cmd, capture_output=True).returncode == 0:
        return " ".join(flags)
    flags.append("-mcmodel=medium")
    cmd = cmd[:-4] + ["-mcmodel=medium", "-DPOLYBENCH_TIME", "-o", str(out), "-lm"]
    subprocess.run(cmd, capture_output=True, check=True)
    return " ".join(flags)


def run(binary, env):
    out = subprocess.run([str(binary)], capture_output=True, text=True, env=env, timeout=TIMEOUT, check=True)
    return float(out.stdout.split()[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--results-dir", type=Path, default=HERE / "results")
    ap.add_argument("--benchmarks", nargs="+", required=True, help="fnmatch patterns, e.g. 'function_*_MEDIUM'")
    ap.add_argument("--runs", type=int, default=30)
    a = ap.parse_args()

    a.results_dir = a.results_dir.resolve()
    root = Path(os.environ["POLYBENCH_C"]).resolve()
    cc = os.environ.get("CC") or f"{os.environ['RUNTIME_ENV']}/bin/x86_64-conda-linux-gnu-cc"
    compiler = subprocess.run([cc, "--version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]
    kernels = polybench_kernels(root)
    names = sorted(p.name for p in POLYBENCH_TIRAMISU.glob("function_*")
                   if any(fnmatch.fnmatch(p.name, pat) for pat in a.benchmarks))
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    job = os.environ.get("SLURM_JOB_ID", "local")
    node = socket.gethostname().split(".")[0]
    out_dir = a.results_dir / a.run_name / "reference"
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = ["kernel", "size", "category", "node", "job", "compiler", "cflags", "runs", "trimmed_mean_s",
            "deviation_pct", "times_s"]
    with tempfile.TemporaryDirectory() as tmp, open(out_dir / f"{job}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for i, name in enumerate(names):
            bench, size = split_name(name)
            kernel, src, category = kernels[key(bench)]
            binary = Path(tmp) / f"ref_{i}"
            cflags = build(cc, src, root / "utilities", size, binary)
            try:
                subprocess.run([str(binary)], capture_output=True, env=env, timeout=TIMEOUT)  # warm-up
                times = [run(binary, env) for _ in range(a.runs)]
            except subprocess.TimeoutExpired:
                print(f"{kernel} {size}: timeout", flush=True)
                continue
            mean, dev = trimmed(times)
            w.writerow(dict(kernel=kernel, size=size, category=category, node=node, job=job, compiler=compiler,
                            cflags=cflags, runs=a.runs, trimmed_mean_s=f"{mean:.9g}", deviation_pct=f"{dev:.2f}",
                            times_s=" ".join(f"{t:.6f}" for t in times)))
            f.flush()
            print(f"{kernel} {size}: {mean:.6g} s", flush=True)


if __name__ == "__main__":
    main()
