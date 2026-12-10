#!/usr/bin/env python
"""Run the Pearl agent on the PolyBench Tiramisu programs (polybench_tiramisu/).

For every benchmark this runs the evaluation rollout of `evaluate_ppo_gnn.py`
(`RolloutWorker.rollout` in benchmark mode: legality checks only, no execution,
at most 20 steps) with the Pearl code of this repository and the model

    GAT(input_size = 6 + get_embedding_size(pretrain.embedding_type) + 9,
        num_heads=4, hidden_size=128, num_outputs=56)

where pretrain.embed_access_matrices / embedding_type are read from the Pearl
config (config/config.yaml). The checkpoint is loaded as evaluate_ppo_gnn.py does
(plain state dict or {"model": ...}). Decoding is greedy (argmax of the masked
policy) or sampled (--decode sample --seed N).

The schedule found is written with Pearl's `CompilingService.get_schedule_code`
as a scheduled Tiramisu generator, next to a copy of the benchmark's PolyBench
init sidecar, for measure.py.

Environment:
    TIRAMISU_INSTALL  install prefix of Tiramisu (include/, lib/ with libtiramisu, libHalide, libisl)
    CONDA_ENV         conda environment with the C++ compiler Tiramisu was built with

Each benchmark runs in its own process (Ray is replaced by a small stub). Finished
benchmarks are skipped when the command is run again.

Usage:
    python run_pearl.py --model weights/pearl_c2.pt --run-name NAME --benchmarks 'function_*_MEDIUM'
"""

import argparse
import fnmatch
import json
import os
import pickle
import re
import shutil
import subprocess
import sys
import time
import traceback
import types
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
DEFAULT_PEARL = HERE.parent
POLYBENCH = HERE / "polybench_tiramisu"
CPPS_PKL = HERE / "data" / "polybench_cpps.pkl"
PYTHON = sys.executable
TMP_ROOT = Path(os.environ.get("POLYEVAL_TMP", f"/dev/shm/{os.environ.get('USER', 'u')}_polyeval"))
CHILD_ENV = {
    "TMPDIR": str(TMP_ROOT / "tmp"),
    "OMP_NUM_THREADS": "1",
}



def tiramisu_layout():
    """Pearl's CompilingService expects a Tiramisu source tree (build/, include/,
    3rdParty/{Halide,isl}/build/...). Point such a layout at the install prefix."""
    install = Path(os.environ["TIRAMISU_INSTALL"]).resolve()
    root = TMP_ROOT / "tiramisu_layout"
    links = {
        "include": install / "include",
        "build": install / "lib",
        "3rdParty/Halide/build/include": install / "include",
        "3rdParty/Halide/build/src": install / "lib",
        "3rdParty/isl/build/include": install / "include",
        "3rdParty/isl/build/lib": install / "lib",
    }
    for rel, target in links.items():
        link = root / rel
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.is_symlink():
            try:
                link.symlink_to(target)
            except FileExistsError:  # created by a concurrent worker
                pass
    conda = os.environ["CONDA_ENV"]
    return {
        "TIRAMISU_ROOT": str(root),
        "CXX": f"{conda}/bin/x86_64-conda-linux-gnu-g++",
        "CONDA_ENV": conda,
        "LD_LIBRARY_PATH": f"{conda}/lib:{install / 'lib'}",
    }


def list_benchmarks(patterns):
    names = sorted(p.name for p in POLYBENCH.glob("function_*") if p.is_dir())
    if not patterns:
        return names
    return [n for n in names if any(fnmatch.fnmatch(n, pat) for pat in patterns)]


def prepare_cpps():
    CPPS_PKL.parent.mkdir(parents=True, exist_ok=True)
    cpps = {}
    for name in list_benchmarks(None):
        cpps[name] = (POLYBENCH / name / f"{name}_generator.cpp").read_text()
    with open(CPPS_PKL, "wb") as f:
        pickle.dump(cpps, f)


_BOUND_EXPR = re.compile(r"^[\w\s()+\-*]+$")
_IDENT = re.compile(r"[A-Za-z_]\w*")


def normalize_bounds(iterators, rectangularize, rewritten):
    """Make loop bounds numeric, the only form Pearl's representation accepts.

    Recent Tiramisu prints some
    constant bounds as expressions, e.g. adi's "(0 - 1)+1"; these are always
    folded to integers (pure formatting). Bounds that depend on outer
    iterators (triangular loops) are left as is, unless `rectangularize` is
    set, in which case they are replaced by their rectangular hull.
    Tiramisu bounds are [lower, upper).
    """
    hull = {}

    def evaluate(expr, env):
        return int(eval(expr, {"__builtins__": {}}, env))  # sanitized by _BOUND_EXPR

    def resolve(name):
        if name in hull:
            return hull[name]
        it = iterators[name]
        new = {}
        for key, pick in (("lower_bound", min), ("upper_bound", max)):
            expr = str(it[key]).strip()
            if not _BOUND_EXPR.match(expr):
                raise ValueError(f"unsupported bound expression {expr!r}")
            names = sorted(set(_IDENT.findall(expr)))
            if not names:
                new[key] = evaluate(expr, {})
            elif rectangularize:
                corners = [{}]
                for n in names:
                    lo, hi = resolve(n)
                    corners = [{**c, n: v} for c in corners for v in (lo, hi - 1)]
                new[key] = pick(evaluate(expr, c) for c in corners)
            else:
                new[key] = None
            if new[key] is not None and str(new[key]) != expr:
                rewritten.setdefault(name, {})[key] = [expr, str(new[key])]
                it[key] = str(new[key])
        hull[name] = (new["lower_bound"], new["upper_bound"])
        return hull[name]

    for name in iterators:
        try:
            resolve(name)
        except TypeError:  # symbolic bound and not rectangularizing: leave it
            hull[name] = (None, None)


def install_ray_shim():
    ray = types.ModuleType("ray")

    def remote(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda cls: cls

    ray.remote = remote
    ray.get = lambda x: x
    sys.modules["ray"] = ray


def load_model(args, pretrain_cfg):
    """Model construction and checkpoint loading of evaluate_ppo_gnn.py."""
    import torch

    from agent.policy_value_nn import GAT
    from pretrain.embedding import get_embedding_size

    if pretrain_cfg.embed_access_matrices:
        input_size = 6 + get_embedding_size(pretrain_cfg.embedding_type) + 9
    else:
        input_size = 718
    model = GAT(input_size=input_size, num_heads=4, hidden_size=128, num_outputs=56)
    state = torch.load(args.model, map_location="cpu")
    if "model" in state:
        state = state["model"]
    state.pop("execution_time_head.weight", None)
    state.pop("execution_time_head.bias", None)
    # Checkpoints of networks with dropout layers inside the heads (no parameters)
    # use other Sequential indices: π.3/π.6 -> π.2/π.4.
    if any(k.startswith("π.3.") for k in state):
        remap = {"π.3.": "π.2.", "π.6.": "π.4.", "v.3.": "v.2.", "v.6.": "v.4."}
        state = {
            next((k.replace(a, b) for a, b in remap.items() if k.startswith(a)), k): v
            for k, v in state.items()
        }
    model.load_state_dict(state, strict=True)
    # greedy = GAT.forward with deterministic=True (argmax of the masked policy)
    model.deterministic = args.decode == "greedy"
    return model, input_size


def build_config(args):
    """The Pearl config, in benchmark mode, with the paths of this evaluation."""
    from config.config import Config

    base = yaml.safe_load(open(args.pearl_config))
    work = TMP_ROOT / args.run_name
    base["tiramisu"]["workspace"] = str(work / "ws") + "/"
    base["tiramisu"]["experiment_dir"] = str(work / "exp") + "/"
    base["tiramisu"]["logs_dir"] = str(work / "exp" / "logs") + "/"
    tc = tiramisu_layout()
    base["tiramisu"]["tiramisu_path"] = tc["TIRAMISU_ROOT"]
    base["env_vars"] = dict(tc)
    ds = base["dataset"]
    ds.update(cpps_path=str(CPPS_PKL), dataset_path=str(CPPS_PKL),
              benchmark_cpp_files=str(CPPS_PKL), benchmark_dataset_path=str(CPPS_PKL),
              shuffle=False, is_benchmark=True)
    for k in ("save_path", "models_save_path", "results_save_path", "evaluation_save_path"):
        ds[k] = str(work / "exp" / k) + "/"
    cfg_path = work / "config_polybench.yaml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cfg_path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(yaml.safe_dump(base, sort_keys=False))
    tmp.replace(cfg_path)
    Config.init(str(cfg_path))
    Path(Config.config.tiramisu.workspace).mkdir(parents=True, exist_ok=True)
    return Config, base


def run_one(name, args, out_dir):
    """Child-process entry point: one Pearl rollout on one benchmark."""
    pearl = args.pearl_dir
    os.chdir(pearl)  # Pearl loads ./models/*.pt (LSTM access-matrix encoder) by relative path
    sys.path.insert(0, str(pearl))
    install_ray_shim()

    import numpy as np
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    Config, base = build_config(args)

    from agent.rollout_worker import RolloutWorker
    from env_api.core.services.compiling_service import CompilingService

    n_compiles = {"n": 0}
    original_run_cpp_code = CompilingService.run_cpp_code.__func__

    def counting_run_cpp_code(cls, cpp_code, output_path):
        n_compiles["n"] += 1
        return original_run_cpp_code(cls, cpp_code, output_path)

    CompilingService.run_cpp_code = classmethod(counting_run_cpp_code)

    # Normalize loop bounds in the annotations Pearl builds its graph from
    # (see normalize_bounds). Legality is still checked on the real code.
    rewritten_bounds = {}
    original_compile_annotations = CompilingService.compile_annotations.__func__

    def normalized_compile_annotations(cls, tiramisu_program):
        out = original_compile_annotations(cls, tiramisu_program)
        if out == "0":
            return out
        annotations = json.loads(out)
        normalize_bounds(annotations["iterators"], args.rectangularize, rewritten_bounds)
        return json.dumps(annotations)

    CompilingService.compile_annotations = classmethod(normalized_compile_annotations)

    served = {"n": 0}

    def get_next_function():
        served["n"] += 1
        if served["n"] > 1:
            # RolloutWorker.reset() loops until set_program() succeeds; Pearl
            # returns None for programs it cannot represent.
            raise RuntimeError("set_program returned None (program rejected by Pearl)")
        return (name, None, None)

    dataset_stub = types.SimpleNamespace(
        get_next_function=types.SimpleNamespace(remote=get_next_function),
        update_dataset=types.SimpleNamespace(remote=lambda *a, **k: None),
    )

    result = {"name": name, "model": str(args.model), "pearl_dir": str(pearl),
              "tiramisu_install": os.environ["TIRAMISU_INSTALL"],
              "embed_access_matrices": base["pretrain"]["embed_access_matrices"],
              "embedding": base["pretrain"]["embedding_type"],
              "decode": args.decode, "seed": args.seed,
              "rectangularize": args.rectangularize, "rewritten_bounds": rewritten_bounds}
    t0 = time.time()
    try:
        model, input_size = load_model(args, Config.config.pretrain)
        result["input_size"] = input_size
        worker = RolloutWorker(dataset_stub, Config.config, worker_id=0)
        t1 = time.time()
        rollout = worker.rollout(model, "cpu")
        t2 = time.time()
        sched = rollout["schedule_object"]
        cpp = CompilingService.get_schedule_code(
            tiramisu_program=sched.prog, optims_list=sched.schedule_list
        )
        bench_dir = out_dir / "schedules" / name
        bench_dir.mkdir(parents=True, exist_ok=True)
        (bench_dir / f"{name}_generator.cpp").write_text(cpp)
        shutil.copy(POLYBENCH / name / f"{name}_init.h", bench_dir / f"{name}_init.h")
        result.update(
            status="ok",
            schedule_str=sched.schedule_str,
            actions=[
                {"name": a.name, "params": list(a.params), "comps": list(a.comps)}
                for a in sched.schedule_list
            ],
            num_steps=worker.steps,
            num_branches=len(worker.tiramisu_api.scheduler_service.branches),
            num_compiles=n_compiles["n"],
            setup_seconds=t1 - t0,
            rollout_seconds=t2 - t1,
            log_trajectory=rollout["log_trajectory"],
        )
    except Exception as e:  # noqa: BLE001 - record any failure as unsupported
        result.update(
            status="failed",
            error=f"{type(e).__name__}: {e}",
            traceback=traceback.format_exc()[-3000:],
            num_compiles=n_compiles["n"],
            seconds=time.time() - t0,
        )
    (out_dir / "pearl" / f"{name}.json").write_text(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, type=Path, help="Pearl checkpoint (.pt)")
    parser.add_argument("--pearl-dir", type=Path, default=DEFAULT_PEARL,
                        help="Pearl code tree (default: this repository)")
    parser.add_argument("--pearl-config", type=Path, default=None,
                        help="training config whose pretrain/* section defines the model input "
                             "(default: <pearl-dir>/config/config.yaml)")
    parser.add_argument("--decode", choices=["greedy", "sample"], default="greedy",
                        help="argmax actions (default) or sample")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rectangularize", action="store_true",
                        help="feed Pearl the rectangular hull of triangular loop bounds "
                             "(not part of Pearl; off by default)")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--results-dir", type=Path, default=HERE / "results")
    parser.add_argument("--benchmarks", nargs="*", help="fnmatch patterns, e.g. 'function_*_MEDIUM'")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--timeout", type=int, default=4 * 3600, help="seconds per benchmark")
    parser.add_argument("--force", action="store_true", help="rerun finished benchmarks")
    parser.add_argument("--one", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.model = args.model.resolve()
    args.results_dir = args.results_dir.resolve()  # the child processes change directory
    args.pearl_dir = args.pearl_dir.resolve()
    if args.pearl_config is None:
        args.pearl_config = args.pearl_dir / "config" / "config.yaml"
    args.pearl_config = args.pearl_config.resolve()

    out_dir = args.results_dir / args.run_name
    if args.one:
        run_one(args.one, args, out_dir)
        return

    (out_dir / "pearl").mkdir(parents=True, exist_ok=True)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    Path(CHILD_ENV["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    if not CPPS_PKL.exists():
        prepare_cpps()

    names = list_benchmarks(args.benchmarks)
    todo = [n for n in names if args.force or not (out_dir / "pearl" / f"{n}.json").exists()]
    print(f"{len(names)} benchmarks, {len(todo)} to run, {args.workers} workers", flush=True)

    child_args = [a for a in sys.argv[1:] if not a.startswith("--force")]
    env = {**os.environ, **CHILD_ENV}

    def launch(name):
        cmd = [PYTHON, str(Path(__file__).resolve()), *child_args, "--one", name]
        with open(out_dir / "logs" / f"{name}.log", "w") as log:
            try:
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                               timeout=args.timeout, check=False)
            except subprocess.TimeoutExpired:
                (out_dir / "pearl" / f"{name}.json").write_text(json.dumps(
                    {"name": name, "status": "failed",
                     "error": f"Timeout: rollout exceeded {args.timeout}s"}, indent=2))
        res_file = out_dir / "pearl" / f"{name}.json"
        if not res_file.exists():
            return name, "failed", "child process crashed (see log)"
        res = json.loads(res_file.read_text())
        return name, res["status"], res.get("schedule_str") or res.get("error", "")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(launch, n) for n in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            name, status, info = fut.result()
            print(f"[{i}/{len(todo)}] {name:38s} {status:6s} {info[:110]}", flush=True)


if __name__ == "__main__":
    main()
