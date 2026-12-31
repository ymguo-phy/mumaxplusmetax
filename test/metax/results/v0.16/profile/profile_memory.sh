#!/usr/bin/env bash
# CUDA 12.8. Set CUDA_HOME and CUPTI_ROOT if needed. The first argument is
# a MuMax+ checkout, then the build root and a new output CSV path.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -f "$work/allocations.so"; rmdir "$work"' EXIT
cuda=${CUDA_HOME:-/usr/local/cuda}
cupti=${CUPTI_ROOT:-"$cuda/extras/CUPTI"}
lib="$cupti/lib"
if [[ ! -f "$lib/libcupti.so.12" ]]; then lib="$cupti/lib64"; fi
"${CXX:-g++}" -std=c++17 -Wall -Wextra -O2 -fPIC -shared -pthread \
  -I"$cupti/include" -I"$cuda/include" "$here/allocations.cpp" \
  -Wl,-z,defs -Wl,-rpath,"$lib" -L"$lib" -l:libcupti.so.12 -o "$work/allocations.so"
"${PYTHON:-python3}" -I -B "$here/profile_memory.py" "$work/allocations.so" "$@"
