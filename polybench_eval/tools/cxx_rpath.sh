#!/bin/bash
# C++ compiler for TiraLib: the conda g++ Tiramisu was built with. Every binary gets OMP_LIB as its first rpath
# (conda g++ adds its own lib/ as DT_RPATH, which would otherwise take precedence over LD_LIBRARY_PATH).
exec "$CONDA_ENV/bin/x86_64-conda-linux-gnu-g++" "$@" -Wl,--disable-new-dtags -Wl,-rpath,"${OMP_LIB:?}"
