#!/usr/bin/env python
"""Write the CSV of Pearl's results on PolyBench: one row per (size, kernel), the setup in the header.

    python make_csv.py --setup ../results/c2_setup.yaml --weights ../weights/pearl_c2.pt \
        --out ../results/pearl_polybench_c2.csv SEED0 [SEED1 ...]

Each SEED argument is one or more export_session.py outputs (results/seeds/<NAME>) of one sampling seed,
joined with commas (e.g. one per size).
"""
import argparse
import csv
import hashlib
import math
from pathlib import Path

import yaml

SIZES = ["MINI", "SMALL", "MEDIUM", "LARGE", "XLARGE"]
CATEGORY = {
    "correlation": "datamining", "covariance": "datamining",
    "gemm": "linear-algebra/blas", "gemver": "linear-algebra/blas", "gesummv": "linear-algebra/blas",
    "symm": "linear-algebra/blas", "syr2k": "linear-algebra/blas", "syrk": "linear-algebra/blas",
    "trmm": "linear-algebra/blas",
    "2mm": "linear-algebra/kernels", "3mm": "linear-algebra/kernels", "atax": "linear-algebra/kernels",
    "bicg": "linear-algebra/kernels", "doitgen": "linear-algebra/kernels", "mvt": "linear-algebra/kernels",
    "cholesky": "linear-algebra/solvers", "durbin": "linear-algebra/solvers", "gramschmidt": "linear-algebra/solvers",
    "lu": "linear-algebra/solvers", "ludcmp": "linear-algebra/solvers", "trisolv": "linear-algebra/solvers",
    "deriche": "medley", "floyd-warshall": "medley", "nussinov": "medley",
    "adi": "stencils", "fdtd-2d": "stencils", "heat-3d": "stencils", "jacobi-1d": "stencils",
    "jacobi-2d": "stencils", "seidel-2d": "stencils",
}
g = lambda x: "" if x is None else f"{x:.6g}"


def sha256(paths):
    h = hashlib.sha256()
    for p in paths:
        h.update(Path(p).read_bytes())
    return h.hexdigest()


def gmean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--setup", required=True, type=Path, help="YAML list of [field, text] header lines")
    ap.add_argument("--weights", required=True, type=Path)
    ap.add_argument("seeds", nargs="+")
    a = ap.parse_args()

    files = [[Path(d) / "pearl_speedups.csv" for d in arg.split(",")] for arg in a.seeds]
    seeds = [{(r["size"], r["kernel"]): r for f in fs for r in csv.DictReader(open(f))} for fs in files]
    keys = sorted(seeds[0], key=lambda k: (SIZES.index(k[0]), k[1]))
    assert all(set(s) == set(keys) for s in seeds), "the seeds cover different programs"
    n = len(seeds)

    cols = ["size", "kernel", "category", "supported", "pearl_s", "speedup", "reference_s", "tiramisu_unopt_s"]
    for i in range(n):
        cols += [f"seed{i}_s", f"seed{i}_speedup", f"seed{i}_correct", f"seed{i}_node_spread_pct", f"seed{i}_schedule"]
    cols += ["status"]

    rows, per_seed = [], [[] for _ in range(n)]
    for k in keys:
        per = [s[k] for s in seeds]
        sup = per[0]["pearl_status"] == "ok"
        assert all((p["pearl_status"] == "ok") == sup for p in per)
        row = dict(size=k[0], kernel=k[1], category=CATEGORY[k[1]], supported="yes" if sup else "no")
        times, speedups = [], []
        for i, p in enumerate(per):
            ok = sup and p["output_check"] == "ok" and bool(p["speedup_pearl"])
            t, sp = (float(p["pearl_s"]), float(p["speedup_pearl"])) if ok else (None, None)
            if ok:
                times.append(t)
                speedups.append(sp)
            per_seed[i].append(sp if ok else 1.0)
            row.update({f"seed{i}_s": g(t), f"seed{i}_speedup": g(sp),
                        f"seed{i}_correct": ("yes" if ok else "no") if sup else "",
                        f"seed{i}_node_spread_pct": p["pearl_node_spread_pct"] if ok else "",
                        f"seed{i}_schedule": p["schedule"] if sup else ""})
        ref = [float(p["reference_s"]) for p in per if p["reference_s"]]
        unopt = [float(p["tiramisu_unopt_s"]) for p in per if p["tiramisu_unopt_s"]]
        bad = (n - len(times)) if sup else 0
        row.update(pearl_s=g(sum(times) / len(times)) if times else "",
                   speedup=g(gmean(speedups)) if speedups else "",
                   reference_s=g(sum(ref) / len(ref)) if ref else "",
                   tiramisu_unopt_s=g(sum(unopt) / len(unopt)) if unopt else "",
                   status="NOT_SUPPORTED" if not sup else "OK" if not bad else f"WRONG_OUTPUT_{bad}_OF_{n}")
        rows.append(row)

    supported = [j for j, r in enumerate(rows) if r["supported"] == "yes"]
    gm_sup = [gmean([s[j] for j in supported]) for s in per_seed]
    gm_all = [gmean(s) for s in per_seed]
    summary = lambda v: f"{sum(v) / len(v):.2f}x (mean over the {n} seeds of the per-seed geometric mean; seeds {min(v):.2f}x-{max(v):.2f}x)"

    meta = [[f"# {field}", text] for field, text in yaml.safe_load(open(a.setup))]
    meta += [
        ["# Columns", "pearl_s = mean of seedI_s over the seeds with correct output; speedup = reference_s / Pearl time, "
                      "geometric mean over those seeds; seedI_speedup = reference / Pearl time of seed I (same job, same node); "
                      "empty = not supported or no correct output"],
        [f"# Geometric mean speedup, {len(supported)} supported programs", summary(gm_sup)],
        [f"# Geometric mean speedup, all {len(rows)} programs (1.0 when not supported)", summary(gm_all)],
        ["# Weights sha256", f"{a.weights.name} {sha256([a.weights])}"],
        ["# Per-seed tables sha256", "; ".join(f"seed{i} {sha256(fs)[:16]}" for i, fs in enumerate(files))],
        ["# Generator", "polybench_eval/make_csv.py"],
    ]
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerows(meta)
        w.writerow(cols)
        w.writerows([[r.get(c, "") for c in cols] for r in rows])
    print(f"{len(rows)} rows, {len(supported)} supported -> {a.out}")
    print(f"geomean supported {summary(gm_sup)}\ngeomean all {summary(gm_all)}")


if __name__ == "__main__":
    main()
