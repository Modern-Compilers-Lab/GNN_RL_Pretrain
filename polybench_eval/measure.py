#!/usr/bin/env python
"""Time Pearl's schedules and the unoptimized programs with TiraLib's PolybenchHarness.

For each benchmark of a `run_pearl.py` run, both
  * the unoptimized Tiramisu program (polybench_tiramisu generator as is), and
  * the generator scheduled by Pearl (results/<run>/schedules/...)
go through the same TiraLib path: PolyBench init sidecar, cache flush, one
kernel invocation per fresh process, OpenMP with OMP_NUM_THREADS threads
(default 28), OMP_PROC_BIND=spread, OMP_PLACES=cores, OMP_DYNAMIC=FALSE.
Each program is run once as a warm-up (discarded), then `--runs` times; the
time is the mean of the runs without the minimum and the maximum
(`polybench_normalized_time`).

Outputs are checked: the live-out arrays of Pearl's schedule are dumped
(TIRALIB_DUMP_ARRAYS=1) and compared with those of the unoptimized program, with
the tolerances of polybench_tiramisu/tools/validate_against_polybench_c.py.

Environment:
    TIRALIB           TiraLib checkout
    TIRAMISU_INSTALL  install prefix of Tiramisu
    CONDA_ENV         conda environment with the compilers Tiramisu was built with
    RUNTIME_ENV       conda environment whose lib/libgomp.so.1 every timed binary loads (conda/runtime.txt);
                      checked with ldd for every program. OMP_LIB overrides the directory (default $RUNTIME_ENV/lib)

Measurements are strictly serial; run them on an exclusive node.

Usage:
    python measure.py --run-name NAME [--benchmarks PATTERN ...] [--runs 30]
"""

import argparse
import fnmatch
import gzip
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
TIRALIB = Path(os.environ["TIRALIB"]).resolve()
POLYBENCH = HERE / "polybench_tiramisu"
RESULTS = HERE / "results"  # overridden by --results-dir
BASELINE = None  # set in main(): <results>/_baseline_r<runs> (cache keyed by #runs)
CONDA_PREFIX = os.environ["CONDA_ENV"]
TIRAMISU_INSTALL = os.environ["TIRAMISU_INSTALL"]
TMP_ROOT = Path(os.environ.get("POLYEVAL_TMP", f"/dev/shm/{os.environ.get('USER', 'u')}_polyeval"))
CHILD_ENV = {"TMPDIR": str(TMP_ROOT / "tmp"), "CONDA_PREFIX": CONDA_PREFIX}
TIRALIB_CONFIG = TMP_ROOT / "tiralib_config.yaml"
ATOL, RTOL = 0.011, 1e-4  # validate_against_polybench_c.py defaults
# 28 threads, OMP_PROC_BIND=spread, OMP_PLACES=cores, one discarded warm-up run,
# then RUNS timed runs (drop min and max, mean of the rest).
OMP_BIND = os.environ.get("POLYEVAL_OMP_BIND", "spread")
WARMUP = int(os.environ.get("POLYEVAL_WARMUP", "1"))
# OpenMP runtime of every timed binary: first entry of LD_LIBRARY_PATH and rpath (tools/cxx_rpath.sh).
OMP_LIB = os.environ.get("OMP_LIB") or f"{os.environ['RUNTIME_ENV']}/lib"
os.environ["OMP_LIB"] = OMP_LIB  # read by tools/cxx_rpath.sh


def write_tiralib_config():
    """TiraLib configuration: the compilers Tiramisu was built with, Tiramisu's install
    prefix, and OMP_LIB first in the library path."""
    cfg = (
        "env_vars:\n"
        f"  CXX: {HERE / 'tools/cxx_rpath.sh'}\n"
        f"  CC: {CONDA_PREFIX}/bin/x86_64-conda-linux-gnu-gcc\n"
        f"  PATH: {CONDA_PREFIX}/bin:$PATH\n"
        # OMP_PROC_BIND/OMP_PLACES are set by the harness itself
        f"  OMP_NUM_THREADS: {os.environ.get('OMP_NUM_THREADS', '28')}\n"
        "  OMP_DYNAMIC: 'FALSE'\n"
        "dependencies:\n"
        "  includes:\n"
        f"    - \"{TIRAMISU_INSTALL}/include/\"\n"
        "  libs:\n"
        f"    - \"{OMP_LIB}:{TIRAMISU_INSTALL}/lib/:{TIRAMISU_INSTALL}/lib64/:{CONDA_PREFIX}/lib/\"\n"
        f"workspace: \"{TMP_ROOT / 'tiralib_ws'}\"\n"
    )
    TIRALIB_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    (TMP_ROOT / "tiralib_ws").mkdir(parents=True, exist_ok=True)
    TIRALIB_CONFIG.write_text(cfg)


def bench_of(name):
    """function_fdtd_2d_LARGE -> fdtd_2d"""
    return name[len("function_"):].rsplit("_", 1)[0]


def measure_one(generator, runs, out_json, dump_path):
    """Child-process entry point: time one generator, dump its live-out arrays."""
    sys.path.insert(0, str(TIRALIB))
    os.chdir(TIRALIB)
    import logging

    from tiralib.config import BaseConfig
    from tiralib.tiramisu import Schedule, TiramisuProgram
    from tiralib.tiramisu.compiling_service import CompilingService
    from tiralib.tiramisu.harness import PolybenchHarness, polybench_normalized_time

    BaseConfig.init(config_yaml=str(TIRALIB_CONFIG), logging_level=logging.WARNING)
    workspace = Path(BaseConfig.base_config.workspace)
    result = {"generator": str(generator), "loadavg_start": os.getloadavg(),
              "host": os.uname().nodename, "cpus_allowed": len(os.sched_getaffinity(0)),
              "slurm_job": os.environ.get("SLURM_JOB_ID")}
    program = None
    t0 = time.time()
    try:
        program = TiramisuProgram.from_file(str(generator))
        assert isinstance(program.harness, PolybenchHarness), "PolybenchHarness not detected"
        # The generator is executed as-is (Pearl's schedule, if any, is already
        # in its body), so no TiraLib actions and no loop tree are needed.
        program.tree = None
        program.harness.omp_proc_bind = OMP_BIND
        all_times = Schedule(program).execute(min_runs=runs + WARMUP, delete_files=False)
        times = all_times[WARMUP:]
        result.update(warmup_ms=all_times[:WARMUP], omp_proc_bind=OMP_BIND,
                      omp_num_threads=os.environ.get("OMP_NUM_THREADS"))
        normalized, deviation = polybench_normalized_time(times)
        t1 = time.time()
        env_lines = "; ".join(CompilingService.get_env_vars())
        dump = subprocess.run(
            ["bash", "-c", f"{env_lines}; MIN_RUNS=1 TIRALIB_DUMP_ARRAYS=1 "
                           f"./{program.temp_files_identifier}_wrapper; "
                           f"ldd ./{program.temp_files_identifier}_wrapper | grep libgomp >&2"],
            cwd=workspace, capture_output=True, text=True, check=True,
        )
        dump_err = dump.stderr.rstrip("\n").rsplit("\n", 1)
        result["libgomp"] = dump_err[-1].strip()
        if os.path.realpath(OMP_LIB) not in os.path.realpath(result["libgomp"].split("=>")[-1].split("(")[0].strip() or "/none"):
            raise RuntimeError(f"RUNTIME_REFUSED: timed binary loads {result['libgomp']}, expected {OMP_LIB}")
        with gzip.open(dump_path, "wt") as f:
            f.write(dump_err[0] + "\n" if len(dump_err) > 1 else "")
        result.update(status="ok", times_ms=times, normalized_ms=normalized,
                      max_deviation_pct=deviation, min_ms=min(times),
                      measure_seconds=t1 - t0, dump_seconds=time.time() - t1)
    except Exception as e:  # noqa: BLE001
        detail = getattr(e, "stderr", "") or ""
        result.update(status="failed", error=f"{type(e).__name__}: {e}"[:2000],
                      stderr=str(detail)[-2000:], traceback=traceback.format_exc()[-2000:])
    finally:
        if program is not None:
            for f in workspace.glob(f"{program.temp_files_identifier}*"):
                f.unlink(missing_ok=True)
    Path(out_json).write_text(json.dumps(result, indent=2))


def run_child(generator, runs, out_json, dump_path, timeout, log):
    cmd = [sys.executable, str(Path(__file__).resolve()), "--child", str(generator),
           "--runs", str(runs), "--out-json", str(out_json), "--dump", str(dump_path)]
    try:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=timeout,
                       env={**os.environ, **CHILD_ENV}, check=False)
    except subprocess.TimeoutExpired:
        Path(out_json).write_text(json.dumps(
            {"generator": str(generator), "status": "timeout",
             "error": f"measurement exceeded {timeout:.0f}s"}))
    if not Path(out_json).exists():
        Path(out_json).write_text(json.dumps(
            {"generator": str(generator), "status": "failed", "error": "child crashed"}))
    return json.loads(Path(out_json).read_text())


def compare_dumps(name, pearl_dump, base_dump):
    sys.path.insert(0, str(POLYBENCH / "tools"))
    from validate_against_polybench_c import compare

    with gzip.open(pearl_dump, "rt") as f:
        p = f.read()
    with gzip.open(base_dump, "rt") as f:
        b = f.read()
    err, note = compare(bench_of(name), p, b, ATOL, RTOL)
    return ("mismatch: " + err) if err else ("ok" + note)


def ensure_baseline(name, args):
    """Measure the unoptimized program once per (benchmark, #runs); cached."""
    base_json = BASELINE / f"{name}.json"
    base_dump = BASELINE / "dumps" / f"{name}.txt.gz"
    if not base_json.exists() or json.loads(base_json.read_text())["status"] != "ok":
        t = time.time()
        with open(BASELINE / f"{name}.log", "w") as log:
            base = run_child(POLYBENCH / name / f"{name}_generator.cpp", args.runs,
                             base_json, base_dump, args.baseline_timeout, log)
        base["wall_seconds"] = time.time() - t
        base_json.write_text(json.dumps(base, indent=2))
    return json.loads(base_json.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-name")
    parser.add_argument("--benchmarks", nargs="*", help="fnmatch patterns")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--baseline-timeout", type=float, default=4 * 3600)
    parser.add_argument("--slowdown-cap", type=float, default=20.0,
                        help="abort a Pearl measurement after this x the baseline wall time")
    parser.add_argument("--force", action="store_true", help="re-measure Pearl schedules")
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--baseline-dir", type=Path, default=None,
                        help="baseline cache (default <results-dir>/_baseline_r<runs>)")
    parser.add_argument("--baseline-only", action="store_true",
                        help="only (re)fill the baseline cache for --benchmarks patterns")
    parser.add_argument("--child", help=argparse.SUPPRESS)
    parser.add_argument("--out-json", help=argparse.SUPPRESS)
    parser.add_argument("--dump", help=argparse.SUPPRESS)
    args = parser.parse_args()

    args.results_dir = args.results_dir.resolve()  # the child processes change directory
    if args.baseline_dir:
        args.baseline_dir = args.baseline_dir.resolve()
    if args.child:
        measure_one(Path(args.child), args.runs, args.out_json, args.dump)
        return

    global BASELINE
    BASELINE = args.baseline_dir or (args.results_dir / f"_baseline_r{args.runs}_{OMP_BIND}_w{WARMUP}")
    write_tiralib_config()
    if args.baseline_only:
        (BASELINE / "dumps").mkdir(parents=True, exist_ok=True)
        Path(CHILD_ENV["TMPDIR"]).mkdir(parents=True, exist_ok=True)
        names = sorted(p.name for p in POLYBENCH.glob("function_*") if p.is_dir()
                       and any(fnmatch.fnmatch(p.name, pat) for pat in (args.benchmarks or ["*"])))
        for i, name in enumerate(names, 1):
            base = ensure_baseline(name, args)
            print(f"[{i}/{len(names)}] baseline {name:38s} {base['status']} "
                  f"{base.get('normalized_ms', base.get('error', ''))}", flush=True)
        return

    run_dir = args.results_dir / args.run_name
    (run_dir / "measure").mkdir(parents=True, exist_ok=True)
    (run_dir / "dumps").mkdir(parents=True, exist_ok=True)
    (BASELINE / "dumps").mkdir(parents=True, exist_ok=True)
    Path(CHILD_ENV["TMPDIR"]).mkdir(parents=True, exist_ok=True)

    pearl_results = sorted((run_dir / "pearl").glob("function_*.json"))
    names = [p.stem for p in pearl_results]
    if args.benchmarks:
        names = [n for n in names if any(fnmatch.fnmatch(n, pat) for pat in args.benchmarks)]
    print(f"{len(names)} benchmarks to measure ({args.runs} runs each)", flush=True)

    for i, name in enumerate(names, 1):
        pearl = json.loads((run_dir / "pearl" / f"{name}.json").read_text())
        out = run_dir / "measure" / f"{name}.json"
        if pearl["status"] != "ok":
            out.write_text(json.dumps({"name": name, "status": "pearl_failed",
                                       "error": pearl.get("error", "")}, indent=2))
            print(f"[{i}/{len(names)}] {name:38s} skipped (Pearl failed)", flush=True)
            continue
        if out.exists() and not args.force:
            print(f"[{i}/{len(names)}] {name:38s} already measured", flush=True)
            continue

        base_dump = BASELINE / "dumps" / f"{name}.txt.gz"
        base = ensure_baseline(name, args)
        if base["status"] != "ok":
            out.write_text(json.dumps({"name": name, "status": "baseline_failed",
                                       "error": base.get("error", "")}, indent=2))
            print(f"[{i}/{len(names)}] {name:38s} baseline failed: {base.get('error')}", flush=True)
            continue

        pearl_dump = run_dir / "dumps" / f"{name}.txt.gz"
        timeout = max(900.0, args.slowdown_cap * base["wall_seconds"])
        t = time.time()
        with open(run_dir / "measure" / f"{name}.log", "w") as log:
            meas = run_child(run_dir / "schedules" / name / f"{name}_generator.cpp", args.runs,
                             out, pearl_dump, timeout, log)
        meas.update(name=name, schedule_str=pearl["schedule_str"],
                    wall_seconds=time.time() - t,
                    baseline_normalized_ms=base["normalized_ms"],
                    baseline_min_ms=base["min_ms"],
                    baseline_times_ms=base["times_ms"])
        if meas["status"] == "ok":
            meas["speedup"] = base["normalized_ms"] / meas["normalized_ms"]
            meas["speedup_min"] = base["min_ms"] / meas["min_ms"]
            meas["output_check"] = compare_dumps(name, pearl_dump, base_dump)
            pearl_dump.unlink()  # keep only baseline dumps (large for XLARGE)
            info = (f"speedup {meas['speedup']:7.3f}x  ({base['normalized_ms']:.3f} -> "
                    f"{meas['normalized_ms']:.3f} ms)  output {meas['output_check'][:40]}")
        else:
            info = f"{meas['status']}: {meas.get('error', '')[:100]}"
        out.write_text(json.dumps(meas, indent=2))
        print(f"[{i}/{len(names)}] {name:38s} {info}", flush=True)


if __name__ == "__main__":
    main()
