#!/usr/bin/env python
"""Merge the evaluation sessions of one sampling seed into one table.

    python export_session.py --out NAME RUN [RUN ...]    # RUN = results/<run> of one eval.sbatch job (one node)

Per benchmark and session: speedup = reference_s / pearl_s, where reference_s is the original PolyBench/C
program (time_reference.py) and pearl_s the program scheduled by Pearl (measure.py), both timed in the
same job on the same exclusive node. A session counts for a benchmark when Pearl's schedule was timed,
its output matches the unoptimized program, and the reference was timed on the same node.
Across sessions (one per node), the reported value is the one of the latest valid session (highest job id);
pearl_node_spread_pct is the difference between the speedups of the valid sessions.

Writes results/seeds/<NAME>/pearl_speedups.csv.
"""
import argparse
import csv
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
POLYBENCH_KERNELS = (
    "2mm 3mm adi atax bicg cholesky correlation covariance deriche doitgen durbin fdtd-2d floyd-warshall gemm "
    "gemver gesummv gramschmidt heat-3d jacobi-1d jacobi-2d lu ludcmp mvt nussinov seidel-2d symm syr2k syrk "
    "trisolv trmm").split()
_KEY = {re.sub(r"[^a-z0-9]", "", k): k for k in POLYBENCH_KERNELS}


def kernel_of(bench):
    """fdtd_2d -> fdtd-2d (PolyBench name)"""
    return _KEY[re.sub(r"[^a-z0-9]", "", bench.lower())]


def session(run_dir):
    """{(kernel, size): cell} for one evaluation session."""
    ref = {}
    for f in sorted(run_dir.glob("reference/*.csv")):
        for r in csv.DictReader(open(f)):
            ref[(r["kernel"], r["size"])] = r
    cells = {}
    for p in sorted((run_dir / "pearl").glob("function_*.json")):
        pr = json.loads(p.read_text())
        name = pr["name"]
        bench, size = name[len("function_"):].rsplit("_", 1)
        k = kernel_of(bench)
        m = run_dir / "measure" / f"{name}.json"
        me = json.loads(m.read_text()) if m.exists() else {}
        r = ref.get((k, size))
        cell = dict(kernel=k, size=size, session=run_dir.name, job=me.get("slurm_job") or (r or {}).get("job"),
                    node=me.get("host", ""), pearl_status=pr.get("status"), pearl_error=(pr.get("error") or "")[:80],
                    schedule=me.get("schedule_str", pr.get("schedule_str", "")), output_check=me.get("output_check", ""),
                    omp_proc_bind=me.get("omp_proc_bind", ""),
                    pearl_s=me.get("normalized_ms", 0) / 1e3 if me.get("status") == "ok" else None,
                    pearl_times_ms=" ".join(f"{t:.6g}" for t in me.get("times_ms", [])),
                    pearl_noisy=int(me.get("max_deviation_pct", 0) >= 5),
                    tiramisu_unopt_s=(me.get("baseline_normalized_ms") or 0) / 1e3 or None,
                    reference_s=float(r["trimmed_mean_s"]) if r else None, reference_node=r["node"] if r else "",
                    reference_noisy=int(float(r["deviation_pct"]) >= 5) if r else "")
        cell["valid"] = int(bool(cell["pearl_s"] and cell["reference_s"] and cell["output_check"] == "ok"
                                 and cell["reference_node"] == cell["node"]))
        cell["speedup"] = cell["reference_s"] / cell["pearl_s"] if cell["valid"] else None
        cells[(k, size)] = cell
    return cells


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", required=True)
    ap.add_argument("--results-dir", type=Path, default=HERE / "results")
    a = ap.parse_args()
    runs = [r if r.is_absolute() else a.results_dir / r for r in a.runs]
    sessions = [session(r) for r in runs]

    rows = []
    for key in sorted(set().union(*sessions)):
        cs = [s[key] for s in sessions if key in s]
        valid = sorted([c for c in cs if c["valid"]], key=lambda c: int(c["job"] or 0))
        last = valid[-1] if valid else cs[-1]
        sp = [c["speedup"] for c in valid]
        rows.append(dict(
            size=key[1], kernel=key[0], pearl_status=last["pearl_status"], pearl_error=last["pearl_error"],
            reference_s=last["reference_s"], pearl_s=last["pearl_s"], speedup_pearl=last["speedup"],
            pearl_nodes=len(valid), pearl_node_spread_pct=(100 * (max(sp) / min(sp) - 1)) if len(sp) > 1 else None,
            pearl_noisy=last["pearl_noisy"], reference_noisy=last["reference_noisy"], output_check=last["output_check"],
            node=last["node"], job=last["job"], omp_proc_bind=last["omp_proc_bind"],
            tiramisu_unopt_s=last["tiramisu_unopt_s"], schedule=last["schedule"], pearl_times_ms=last["pearl_times_ms"]))

    out = a.results_dir / "seeds" / a.out
    out.mkdir(parents=True, exist_ok=True)
    fmt = lambda v: "" if v is None else (f"{v:.4g}" if isinstance(v, float) else v)
    with open(out / "pearl_speedups.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: fmt(v) for k, v in r.items()} for r in rows)
    print(f"{len(rows)} benchmarks -> {out / 'pearl_speedups.csv'}")


if __name__ == "__main__":
    main()
