# Pearl on PolyBench: results

`pearl_polybench_c2.csv`: execution times of the programs scheduled by Pearl (`weights/pearl_c2.pt`) for the
150 PolyBench/C 4.2.1 programs (30 kernels x 5 sizes), on the c2 partition of the NYU Abu Dhabi Dalma cluster.
The header of the CSV gives the full setup (code commits, compilers, OpenMP runtime, machine, protocol);
`c2_setup.yaml` is the same text. The CSV is produced by `polybench_eval/run_all.sh`.

## Summary

Speedup = time of the original PolyBench/C program (gcc 13.3 -O3 -march=native, 1 thread) / time of Pearl's
program (28 threads), both timed in the same job on the same node. Geometric mean per seed, then mean over
the 5 sampling seeds.

| Size | Supported kernels | Supported kernels: geomean speedup | All 30 kernels (1.0 when not supported) |
|---|---:|---:|---:|
| MINI | 17 | 0.91x | 0.95x |
| SMALL | 17 | 1.38x | 1.20x |
| MEDIUM | 17 | 1.65x | 1.33x |
| LARGE | 17 | 2.70x | 1.75x |
| XLARGE | 17 | 2.52x | 1.69x |
| All sizes | 85 programs | 1.70x (seeds 1.66x-1.74x) | 1.35x (150 programs; seeds 1.33x-1.37x) |

The output of every program Pearl scheduled matches the unoptimized program, for every seed.

## Machine

| | |
|---|---|
| Cluster | NYU Abu Dhabi Dalma, c2 partition; nodes used exclusively (one job per node); 15 nodes used |
| Node | HPE ProLiant XL170r Gen9 |
| CPU | 2 x Intel Xeon E5-2680 v4 (Broadwell-EP), 14 cores each, 2.40 GHz nominal, stepping 1, microcode 0xb00003e |
| Cores | 28, 1 thread per core; AVX2 (no AVX-512) |
| Caches | L1d 32 KiB and L1i 32 KiB per core, L2 256 KiB per core, L3 35 MiB per socket |
| Memory | 128 GiB registered DDR4 (8 x 16 GiB, one DIMM per channel), 2 NUMA nodes |
| OS | CentOS Linux 8.2.2004, kernel 4.18.0-193.6.3.el8_2 |
| Frequency | cpufreq driver acpi-cpufreq, governor performance |
| Transparent huge pages | always |

## Columns of the CSV

| Column | Content |
|---|---|
| `size`, `kernel`, `category` | PolyBench size (XLARGE = EXTRALARGE_DATASET), kernel and directory |
| `supported` | `no`: Pearl's program representation does not cover the program (loop bounds that depend on outer loop iterators) |
| `pearl_s` | Pearl's program, seconds: mean of `seedI_s` over the seeds with correct output |
| `speedup` | `reference_s` / Pearl time, geometric mean over those seeds |
| `reference_s` | original PolyBench/C program, seconds (mean over the seeds) |
| `tiramisu_unopt_s` | the Tiramisu program without schedule, seconds |
| `seedI_s`, `seedI_speedup` | seed I: time of Pearl's program and speedup, from the later of the 2 jobs |
| `seedI_correct` | outputs match the unoptimized program |
| `seedI_node_spread_pct` | difference between the speedups measured on the 2 nodes, percent |
| `seedI_schedule` | the schedule Pearl chose |
| `status` | `OK`, `NOT_SUPPORTED`, or `WRONG_OUTPUT_<n>_OF_<seeds>` |
