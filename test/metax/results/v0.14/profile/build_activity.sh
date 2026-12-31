#!/usr/bin/env bash
# Run with CUDA_HOME and CUPTI_ROOT set for a CUDA 12.8 installation.
set -eu
cd "$(dirname "$0")"
cuda=${CUDA_HOME:-/usr/local/cuda}
cupti=${CUPTI_ROOT:-"$cuda/extras/CUPTI"}
lib="$cupti/lib"
if [[ ! -f "$lib/libcupti.so.12" ]]; then lib="$cupti/lib64"; fi
"${CXX:-g++}" -std=c++17 -Wall -Wextra -O2 -fPIC -shared -pthread \
  -I"$cupti/include" -I"$cuda/include" volume_activity.cpp \
  -Wl,-z,defs -Wl,-rpath,"$lib" -L"$lib" -l:libcupti.so.12 -o volume_activity.so
