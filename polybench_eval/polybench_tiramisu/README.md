# polybench_tiramisu

Tiramisu reimplementation of the [PolyBench/C 4.2.1](http://polybench.sourceforge.net)
benchmark suite, for applying and evaluating Tiramisu schedules with
[TiraLib](https://github.com/Tiramisu-Compiler/TiraLib).

## Layout

30 benchmarks × 5 dataset sizes = 150 variants, one directory each:

```
function_<bench>_<SIZE>/
├── function_<bench>_<SIZE>_generator.cpp   # Tiramisu program (Layers I–III)
└── function_<bench>_<SIZE>_init.h          # PolyBench init sidecar (generated)
```

- `<bench>`: 2mm, 3mm, adi, atax, bicg, cholesky, correlation, covariance,
  deriche, doitgen, durbin, fdtd_2d, floyd_warshall, gemm, gemver, gesummv,
  gramschmidt, heat3d, jacobi1d, jacobi2d, lu, ludcmp, mvt, nussinov,
  seidel2d, symm, syr2k, syrk, trisolv, trmm
- `<SIZE>`: MINI, SMALL, MEDIUM, LARGE, XLARGE — matching PolyBench's
  MINI/SMALL/MEDIUM/LARGE/EXTRALARGE datasets exactly.

Data types follow PolyBench: `p_float64` for most benchmarks, `p_float32`
for deriche, `p_int32` for floyd_warshall and nussinov.

## PolyBench-compatible measurement

Each variant ships an **init sidecar** (`*_init.h`) containing the
benchmark's `init_array` and `print_array` bodies extracted *verbatim* from
PolyBench/C 4.2.1, adapted to the flat buffers of the Tiramisu function
(exposed buffers that PolyBench leaves uninitialized are zero-filled
deterministically).

TiraLib auto-detects the sidecar and switches to its `PolybenchHarness`,
which measures with PolyBench's own methodology (vendored
`polybench.h`/`polybench.c`: aligned allocation, deterministic init, cache
flush, `gettimeofday` timer, one kernel invocation per fresh process):

```python
from tiralib.config import BaseConfig
from tiralib.tiramisu import TiramisuProgram, Schedule

BaseConfig.init()
program = TiramisuProgram.from_file(
    "function_gemm_MEDIUM/function_gemm_MEDIUM_generator.cpp",
    load_annotations=True, load_tree=True,
)  # -> PolybenchHarness (auto-detected)
times_ms = Schedule(program).execute(min_runs=5)
```

## Tools

All tools live in `tools/` and default to `../PolyBenchC-4.2.1` and
`../TiraLib` as sibling checkouts:

- `generate_polybench_init_sidecars.py` — (re)generates all 150 sidecars
  from the PolyBench/C sources. Hard-fails on any buffer↔array mapping,
  dimension, or type inconsistency. Re-run after changing a generator or
  updating PolyBench.

- `validate_init_parity.py` — proves each sidecar's init+dump is
  numerically identical to stock PolyBench's `init_array`+`print_array`
  (builds both against the real PolyBench sources and diffs the dumps).
  Runs MINI/SMALL/MEDIUM by default and compile-checks LARGE/XLARGE.

- `validate_against_polybench_c.py` — end-to-end check: runs each
  benchmark through TiraLib with the PolybenchHarness and compares the
  live-out arrays (dumped with `TIRALIB_DUMP_ARRAYS=1`) against the output
  of the stock PolyBench/C binary. Validates initialization, buffer
  layout/mapping, and the fidelity of the Tiramisu reimplementation in one
  shot. Requires the tiramisu conda environment.

```sh
python tools/generate_polybench_init_sidecars.py
python tools/validate_init_parity.py --keep-going
python tools/validate_against_polybench_c.py            # needs conda env
```

## Notes on fidelity

- Scalar parameters (e.g. gemm's `alpha`/`beta`) are baked into the
  generator expressions with PolyBench's values (1.5, 1.2, ...).
- Some Tiramisu variants rename or restructure arrays relative to stock
  PolyBench; the mapping is encoded in `tools/polybench_extract.py`
  (`BUFFER_ALIASES`), e.g. 3mm's `b_E` is stock `G`, doitgen's `b_x` is
  stock `C4`, fdtd_2d's `b_fict` is stock `_fict_`.
- nussinov's `seq` is `char` in stock PolyBench and `int32` here; the
  values (0..3) are preserved.

## Validation

`tools/validate_against_polybench_c.py` (MINI dataset): the live-out arrays of all 30 benchmarks
match those of the stock PolyBench/C binaries.

- gramschmidt accumulates the norm of column `k` directly into `R(k,k)`
  (computations `R_diag_init`, `R_diag_acc`, `R_diag`).
- PolyBench's gramschmidt input matrix is rank-deficient: from the first numerically zero pivot
  `R[k0][k0]` on (k0 = 13 at MINI, 37 at SMALL, 103 at MEDIUM), the outputs are rounding residue whose
  value depends on floating-point contraction, in stock PolyBench/C as well. The validator compares
  gramschmidt up to that pivot and reports the masked region.
