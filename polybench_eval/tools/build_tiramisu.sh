#!/bin/bash
# Build the Tiramisu used for the evaluation (results/), with pinned dependencies, into one install prefix:
#   LLVM 13.0.1 (llvmorg-13.0.1, clang and lld; used to build Halide, linked statically into libHalide)
#   Halide 14.0.1 (branch release/14.x, 3f7e8908b887)
#   ISL (Tiramisu's 3rdParty/isl, --with-int=imath)
#   Tiramisu ef179f825bdb (with the auto-scheduler library, without Python bindings)
# All built with the compilers of conda/tiramisu.txt ($CONDA_ENV, activated: its default flags apply).
#
# Usage: CONDA_ENV=<env> tools/build_tiramisu.sh <install prefix> <build dir> [jobs]
#   -> <install prefix>/{include,lib}, the TIRAMISU_INSTALL of README.md. Takes a few hours on 28 cores.
set -euo pipefail
PREFIX=$(mkdir -p "${1:?install prefix}" && cd "$1" && pwd)
WORK=$(mkdir -p "${2:?build dir}" && cd "$2" && pwd)
JOBS=${3:-$(nproc)}
LLVM_TAG=llvmorg-13.0.1
HALIDE_COMMIT=3f7e8908b8871d1ce167037b5f877a664c044358
TIRAMISU_COMMIT=ef179f825bdb84c14ee2b6c2129f872586210a75

# conda activation: compilers (CC, CXX, ...) and their default flags
export CONDA_PREFIX=$CONDA_ENV PATH=$CONDA_ENV/bin:$PATH
set +u
for f in "$CONDA_ENV"/etc/conda/activate.d/*.sh; do . "$f"; done
set -u

fetch() {  # fetch <url> <commit or tag> <dir>
    [ -d "$3/.git" ] && return
    git init -q "$3"
    git -C "$3" fetch -q --depth 1 "$1" "$2"
    git -C "$3" checkout -q FETCH_HEAD
}

echo "### LLVM $LLVM_TAG"
fetch https://github.com/llvm/llvm-project "refs/tags/$LLVM_TAG" "$WORK/llvm-project"
# LLVM 13 sources rely on <cstdint> and <limits> being included indirectly, which gcc 13's headers no longer do
CXXFLAGS="${CXXFLAGS:-} -include cstdint -include limits" \
cmake -G Ninja -S "$WORK/llvm-project/llvm" -B "$WORK/llvm-build" \
    -DLLVM_ENABLE_PROJECTS='clang;lld' -DLLVM_TARGETS_TO_BUILD='X86;ARM;AArch64;Mips;NVPTX;PowerPC' \
    -DLLVM_ENABLE_EH=ON -DLLVM_ENABLE_RTTI=ON -DLLVM_ENABLE_ASSERTIONS=ON -DLLVM_ENABLE_TERMINFO=OFF \
    -DHAVE_LIBEDIT=0 -DLLVM_INCLUDE_TESTS=OFF -DLLVM_INCLUDE_BENCHMARKS=OFF -DLLVM_INCLUDE_EXAMPLES=OFF \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$WORK/llvm-prefix"
cmake --build "$WORK/llvm-build" -j "$JOBS"
cmake --install "$WORK/llvm-build"

echo "### Halide $HALIDE_COMMIT"
fetch https://github.com/halide/Halide "$HALIDE_COMMIT" "$WORK/Halide"
cmake -G Ninja -S "$WORK/Halide" -B "$WORK/halide-build" -DCMAKE_BUILD_TYPE=Release \
    -DLLVM_DIR="$WORK/llvm-prefix/lib/cmake/llvm" -DClang_DIR="$WORK/llvm-prefix/lib/cmake/clang" \
    -DCMAKE_CXX_FLAGS='-std=c++17' -DWITH_TESTS=OFF -DWITH_TUTORIALS=OFF -DWITH_PYTHON_BINDINGS=OFF \
    -DWITH_DOCS=OFF -DWITH_UTILS=OFF -DCMAKE_INSTALL_PREFIX="$PREFIX" -DCMAKE_INSTALL_LIBDIR=lib
cmake --build "$WORK/halide-build" -j "$JOBS"
cmake --install "$WORK/halide-build"

echo "### Tiramisu $TIRAMISU_COMMIT and ISL"
fetch https://github.com/Tiramisu-Compiler/tiramisu "$TIRAMISU_COMMIT" "$WORK/tiramisu"
(cd "$WORK/tiramisu/3rdParty/isl" && touch aclocal.m4 Makefile.am Makefile.in \
    && ./configure --prefix="$PREFIX" --with-int=imath && make -j "$JOBS" && make install)
cmake -G Ninja -S "$WORK/tiramisu" -B "$WORK/tiramisu-build" -DCMAKE_BUILD_TYPE=Release \
    -DHalide_DIR="$PREFIX/lib/cmake/Halide" -DISL_LIB_DIRECTORY="$PREFIX/lib" -DISL_INCLUDE_DIRECTORY="$PREFIX/include" \
    -DUSE_AUTO_SCHEDULER=TRUE -DWITH_PYTHON_BINDINGS=OFF -DCMAKE_INSTALL_PREFIX="$PREFIX" -DCMAKE_INSTALL_LIBDIR=lib
cmake --build "$WORK/tiramisu-build" -j "$JOBS"
cmake --install "$WORK/tiramisu-build"
mkdir -p "$PREFIX/include/tiramisu"
cp -r "$WORK/tiramisu/include/tiramisu/." "$PREFIX/include/tiramisu/"   # headers (not all installed by CMake)
ls "$PREFIX/lib"/libtiramisu.so "$PREFIX/lib"/libtiramisu_auto_scheduler.so "$PREFIX/lib"/libHalide.so "$PREFIX/lib"/libisl.so
echo "### done: TIRAMISU_INSTALL=$PREFIX"
