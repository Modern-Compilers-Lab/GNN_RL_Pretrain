#!/usr/bin/env python3
"""Quick portability check for TiraLib's PolyBench measurement policy.

Runs a small representative set of benchmarks (autoscheduler top-1
schedules, embedded below) through the *production* TiraLib path twice —
once with the historical Halide thread pool (``runtime="halide"``) and
once with the frozen OpenMP policy (``runtime="openmp"``,
``schedule(static,1)``, bound threads) — and reports the speedup of the
policy on THIS machine next to the reference machine's numbers.

Fully standalone: needs only a TiraLib checkout (with a valid
config.yaml) and this polybench_tiramisu repo. ~15 minutes.

Usage:
    python tools/quick_runtime_check.py --tiralib /path/to/TiraLib
        [--repo-root /path/to/polybench_tiramisu] [--runs 5]
        [--programs function_gemm_MEDIUM ...]

Run inside the environment where TiraLib's dependencies (tiramisu,
Halide, g++ with OpenMP) are available.
"""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
from pathlib import Path

# (program, top-1 schedule, reference-machine speedup of the openmp policy)
# Reference: 2x14-core Broadwell (E5-2680 v4), 2 NUMA nodes, no SMT.
TEST_SET = [
    ("function_gemm_MEDIUM",
     "P(L0,comps=['C_init','C_out'])|T2(L1,L2,64,64,comps=['C_out'])|U(L1,16,comps=['C_init'])",
     5.11),
    ("function_syrk_SMALL",
     "R(L1,comps=['C_beta'])|P(L0,comps=['C_beta','C_out'])",
     8.71),
    ("function_heat3d_LARGE",
     "P(L1,comps=['B_out'])|P(L1,comps=['A_out'])|U(L3,8,comps=['A_out'])",
     2.32),
    ("function_correlation_LARGE",
     "P(L0,comps=['mean_init','mean_sum','mean_div'])|P(L0,comps=['corr_init_diag','corr_init_upper','corr_prod','corr_transpose'])|U(L1,4,comps=['stddev_prod'])|U(L1,16,comps=['data_sub','data_div'])|U(L2,16,comps=['corr_prod'])",
     1.22),
    ("function_jacobi2d_LARGE",
     "P(L1,comps=['A_comp'])|T2(L1,L2,32,64,comps=['A_comp'])",
     1.02),
    ("function_gemm_LARGE",
     "P(L0,comps=['C_init','C_out'])|T2(L1,L2,128,128,comps=['C_out'])|U(L1,16,comps=['C_init'])",
     1.49),
]


def machine_info() -> str:
    try:
        out = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
        keep = ("Model name", "CPU(s)", "Thread(s) per core",
                "Core(s) per socket", "Socket(s)", "NUMA node(s)")
        return "\n".join(
            "  " + line.strip() for line in out.splitlines()
            if line.split(":")[0].strip() in keep
        )
    except Exception:  # noqa: BLE001
        return f"  nproc={os.cpu_count()}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiralib", type=Path, required=True,
                        help="Path to the (updated) TiraLib checkout")
    parser.add_argument("--repo-root", type=Path,
                        default=Path(__file__).resolve().parent.parent,
                        help="polybench_tiramisu root (default: this repo)")
    parser.add_argument("--config", type=Path, default=None,
                        help="TiraLib config.yaml (default: <tiralib>/config.yaml)")
    parser.add_argument("--runs", type=int, default=5,
                        help="Fresh-process measurements per config (default 5)")
    parser.add_argument("--programs", nargs="*", default=None,
                        help="Subset of the embedded test set to run")
    args = parser.parse_args()

    sys.path.insert(0, str(args.tiralib))
    os.chdir(args.tiralib)
    from tiralib.config import BaseConfig
    from tiralib.tiramisu.harness import PolybenchHarness, polybench_normalized_time
    from tiralib.tiramisu.schedule import Schedule
    from tiralib.tiramisu.tiramisu_program import TiramisuProgram

    BaseConfig.init(config_yaml=str(args.config or args.tiralib / "config.yaml"),
                    logging_level=logging.WARNING)

    print("Machine:")
    print(machine_info())
    print(f"\n{len(TEST_SET)} benchmarks x 2 runtimes x {args.runs} "
          "fresh-process measurements (middle-3 mean)\n")

    test_set = [t for t in TEST_SET
                if args.programs is None or t[0] in args.programs]
    header = (f"{'program':30s}{'halide-pool':>12s}{'openmp':>10s}"
              f"{'speedup':>9s}{'reference':>10s}")
    print(header)
    print("-" * len(header))

    ratios, ref_ratios = [], []
    openmp_verified = False
    for prog_name, sched_str, ref in test_set:
        gen = args.repo_root / prog_name / f"{prog_name}_generator.cpp"
        sidecar = args.repo_root / prog_name / f"{prog_name}_init.h"
        if not gen.exists() or not sidecar.exists():
            print(f"{prog_name:30s} SKIPPED (generator or init sidecar missing)")
            continue
        means = {}
        try:
            for label, opts in [("halide", {"runtime": "halide"}),
                                ("openmp", {})]:  # {} == frozen policy defaults
                harness = PolybenchHarness(sidecar, **opts)
                prog = TiramisuProgram.from_file(str(gen), load_annotations=True,
                                                 load_tree=True, harness=harness)
                sched = Schedule.from_sched_str(sched_str, prog)
                times = sched.execute(min_runs=args.runs,
                                      delete_files=(label != "openmp"))
                means[label], _ = polybench_normalized_time(times)

                if label == "openmp" and not openmp_verified:
                    # one-time sanity: the OpenMP runtime marker must appear
                    # (proves halide_set_custom_parallel_runtime works with
                    # this machine's toolchain)
                    from tiralib.tiramisu.compiling_service import CompilingService
                    cmd = " && ".join(
                        CompilingService.get_env_vars()
                        + [f"cd {BaseConfig.base_config.workspace}",
                           f"MIN_RUNS=1 ./{prog.temp_files_identifier}_wrapper"])
                    r = subprocess.run(cmd, shell=True, capture_output=True,
                                       text=True, check=True)
                    if "[tiralib openmp runtime" not in r.stderr:
                        print("\nWARNING: OpenMP runtime marker NOT observed — "
                              "the policy is not active on this machine!\n")
                    openmp_verified = True
                if label == "openmp":
                    CompilingService.delete_temporary_files(prog)
        except Exception as e:  # noqa: BLE001
            print(f"{prog_name:30s} FAILED: {e}")
            continue

        ratio = means["halide"] / means["openmp"]
        ratios.append(ratio)
        ref_ratios.append(ref)
        print(f"{prog_name:30s}{means['halide']:10.2f}ms{means['openmp']:8.2f}ms"
              f"{ratio:8.2f}x{ref:9.2f}x", flush=True)

    if ratios:
        import math
        gm = math.exp(sum(math.log(x) for x in ratios) / len(ratios))
        gm_ref = math.exp(sum(math.log(x) for x in ref_ratios) / len(ref_ratios))
        print("-" * len(header))
        print(f"{'GEO-MEAN':30s}{'':10s}{'':10s}{gm:8.2f}x{gm_ref:9.2f}x")
        print("\nInterpretation: speedups within ~2x of the reference column "
              "mean the policy translates; a geomean near 1.0x (or the "
              "WARNING above) means it does not — check gcc/OpenMP and the "
              "machine's NUMA topology.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
