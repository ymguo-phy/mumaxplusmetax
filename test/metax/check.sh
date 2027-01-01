#!/usr/bin/env bash
# Linux smoke test. Usage: bash test/metax/check.sh [host|probe|compile|full|compare|compare04|compare05]
set -euo pipefail
cd "$(dirname "$0")/../.."
stage=${1:-probe}
backend=${MUMAXPLUS_BACKEND:-METAX}
variant=${MUMAXPLUS_VARIANT:-BASELINE}
precision=${MUMAXPLUS_FP_PRECISION:-SINGLE}
root=${MUMAXPLUS_BUILD_ROOT:-"$PWD/build/check"}
jobs=${CMAKE_BUILD_PARALLEL_LEVEL:-4}
case "$stage" in
  host|probe|compile|full|compare|compare04|compare05) ;;
  *) echo "Expected host, probe, compile, full, compare, compare04 or compare05" >&2; exit 2 ;;
esac
case "$variant" in
  BASELINE|V03|V04|V05|V06|V07|V08|V09|V10|V11|V12|V13|V14|V15|V16|V17|V18|V19|V20|V21) ;;
  *) echo "Expected MUMAXPLUS_VARIANT=BASELINE, V03, V04, V05, V06, V07, V08, V09, V10, V11, V12, V13, V14, V15, V16, V17, V18, V19, V20 or V21" >&2; exit 2 ;;
esac
if [[ "$stage" == host ]]; then
  cmake -S . -B "$root/host" -DMUMAXPLUS_HOST_TESTS_ONLY=ON -DMUMAXPLUS_VARIANT="$variant" -DCMAKE_BUILD_TYPE=Release
  cmake --build "$root/host" --parallel "$jobs"
  ctest --test-dir "$root/host" -V
  exit 0
fi

case "$backend" in
  METAX)
    export MACA_PATH=${MACA_PATH:-/opt/maca}
    export PATH="$MACA_PATH/mxgpu_llvm/bin:$MACA_PATH/bin:$PATH"
    export LD_LIBRARY_PATH="$MACA_PATH/lib:$MACA_PATH/lib64:$MACA_PATH/mxgpu_llvm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    if ! command -v mxcc >/dev/null; then
      echo "Cannot find mxcc. Source the MXMACA SDK environment or set MACA_PATH." >&2
      exit 1
    fi
    mxcc --version
    ;;
  CUDA) ;;
  *) echo "Expected MUMAXPLUS_BACKEND=METAX or CUDA" >&2; exit 2 ;;
esac

if [[ "$stage" == compare05 ]]; then
  for mode in V04 V05; do
    MUMAXPLUS_VARIANT="$mode" bash test/metax/check.sh full
  done
  "${PYTHON:-python3}" test/metax/compare05.py --backend "$backend" --precision "$precision" \
    --v04 "$root/$backend/V04/$precision/src/bindings" \
    --v05 "$root/$backend/V05/$precision/src/bindings" \
    --repeats "${MUMAXPLUS_REPEATS:-11}" --rounds "${MUMAXPLUS_ROUNDS:-2}" \
    --output "$root/$backend/compare05-$precision.json"
  exit 0
fi
if [[ "$stage" == compare04 ]]; then
  for mode in V03 V04; do
    MUMAXPLUS_VARIANT="$mode" bash test/metax/check.sh full
  done
  "${PYTHON:-python3}" test/metax/compare04.py --backend "$backend" --precision "$precision" \
    --v03 "$root/$backend/V03/$precision/src/bindings" \
    --v04 "$root/$backend/V04/$precision/src/bindings" \
    --repeats "${MUMAXPLUS_REPEATS:-11}" --rounds "${MUMAXPLUS_ROUNDS:-2}" \
    --output "$root/$backend/compare04-$precision.json"
  exit 0
fi
if [[ "$stage" == compare ]]; then
  for mode in BASELINE V03; do
    MUMAXPLUS_VARIANT="$mode" bash test/metax/check.sh full
  done
  "${PYTHON:-python3}" test/metax/compare.py --backend "$backend" --precision "$precision" \
    --baseline "$root/$backend/BASELINE/$precision/src/bindings" \
    --optimized "$root/$backend/V03/$precision/src/bindings" \
    --repeats "${MUMAXPLUS_REPEATS:-7}" --output "$root/$backend/compare-$precision.json"
  exit 0
fi

common=(-DMUMAXPLUS_BACKEND="$backend" -DMUMAXPLUS_VARIANT="$variant"
        -DMUMAXPLUS_SYNC_LAUNCHES=OFF -DCMAKE_BUILD_TYPE=Release)
probe="$root/$backend/$variant/probe"
cmake -S . -B "$probe" "${common[@]}" -DMUMAXPLUS_PROBE_ONLY=ON
cmake --build "$probe" --parallel "$jobs"
if [[ "$stage" == compile ]]; then
  ctest --test-dir "$probe" -R '^spinops[.]host$' -V
else
  ctest --test-dir "$probe" -V
fi
if [[ "$stage" == probe ]]; then exit 0; fi

case "$precision" in
  SINGLE|DOUBLE) ;;
  *) echo "Expected MUMAXPLUS_FP_PRECISION=SINGLE or DOUBLE" >&2; exit 2 ;;
esac
py=${PYTHON:-python3}
"$py" -c 'import numpy, scipy, matplotlib, pyovf, tqdm, pytest'
if [[ ! -f src/bindings/pybind11/CMakeLists.txt ]]; then
  echo "Missing pybind11. Run git submodule update --init --recursive." >&2
  exit 1
fi
exe=$("$py" -c 'import sys; print(sys.executable)')
module="_mumaxpluscpp_${precision,,}"
build="$root/$backend/$variant/$precision"
cmake -S . -B "$build" "${common[@]}" -DFP_PRECISION="$precision" \
  -DMUMAX_MODULE_NAME="$module" -DPYTHON_EXECUTABLE="$exe"
cmake --build "$build" --target "$module" --parallel "$jobs"
export MUMAXPLUS_FP_PRECISION="$precision"
export PYTHONSAFEPATH=1
export PYTHONPATH="$build/src/bindings:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg
"$py" - "$backend" "$precision" "$build" "$variant" <<'PY'
from pathlib import Path
import sys
import mumaxplus as mx

backend, precision, build, variant = sys.argv[1:]
binary = Path(mx._cpp.__file__).resolve()
print(f"Loaded {mx.GPU_BACKEND} {mx.GPU_VARIANT} {mx.FP_PRECISION} from {binary}")
if mx.GPU_VARIANT != variant:
    raise SystemExit("Wrong optimization variant")
if (mx.GPU_BACKEND, mx.FP_PRECISION) != (backend, precision) or not binary.is_relative_to(
    Path(build).resolve()
):
    raise SystemExit("Wrong backend, precision or extension path")
assert tuple(mx.Grid((17, 2, 1)).shape) == (1, 2, 17)
PY
if [[ "$stage" == compile ]]; then
  echo "Compile and import checks passed. GPU execution was not tested."
  exit 0
fi
extra_tests=()
if [[ "$variant" == V11 || "$variant" == V12 || "$variant" == V13 || "$variant" == V14 || "$variant" == V15 || "$variant" == V16 || "$variant" == V17 || "$variant" == V18 || "$variant" == V19 || "$variant" == V20 || "$variant" == V21 ]]; then
  extra_tests+=(test/metax/test_fft11.py)
fi
if [[ "$variant" == V12 || "$variant" == V13 || "$variant" == V14 || "$variant" == V15 || "$variant" == V16 || "$variant" == V17 || "$variant" == V18 || "$variant" == V19 || "$variant" == V20 || "$variant" == V21 ]]; then
  extra_tests+=(test/metax/test_fft12.py)
fi
if [[ "$variant" == V13 || "$variant" == V14 || "$variant" == V15 || "$variant" == V16 || "$variant" == V17 || "$variant" == V18 || "$variant" == V19 || "$variant" == V20 || "$variant" == V21 ]]; then
  extra_tests+=(test/metax/test_fft13.py test/metax/test_llg13.py)
fi
if [[ "$variant" == V14 || "$variant" == V15 || "$variant" == V16 || "$variant" == V17 || "$variant" == V18 || "$variant" == V19 || "$variant" == V20 || "$variant" == V21 ]]; then
  extra_tests+=(test/metax/test_cache14.py test/metax/test_volume14.py)
fi
if [[ "$variant" == V15 || "$variant" == V16 || "$variant" == V17 || "$variant" == V18 || "$variant" == V19 || "$variant" == V20 || "$variant" == V21 ]]; then
  extra_tests+=(test/metax/test_integrator15.py test/metax/test_profile15.py test/metax/test_film15.py)
fi
if [[ "$variant" == V16 || "$variant" == V17 || "$variant" == V18 || "$variant" == V19 || "$variant" == V20 || "$variant" == V21 ]]; then
  extra_tests+=(test/metax/test_plan16.py test/metax/test_tune16.py)
fi
if [[ "$variant" == V17 || "$variant" == V18 || "$variant" == V19 || "$variant" == V20 || "$variant" == V21 ]]; then
  extra_tests+=(test/metax/test_split17.py)
fi
if [[ "$variant" == V18 || "$variant" == V19 || "$variant" == V20 || "$variant" == V21 ]]; then
  extra_tests+=(test/metax/test_fused18.py)
fi
if [[ "$variant" == V19 || "$variant" == V20 || "$variant" == V21 ]]; then
  extra_tests+=(test/metax/test_route19.py test/metax/test_eight19.py)
fi
if [[ "$variant" == V20 || "$variant" == V21 ]]; then
  extra_tests+=(test/metax/test_route20.py test/metax/test_film20.py)
fi
if [[ "$variant" == V21 ]]; then
  extra_tests+=(test/metax/test_step21.py)
fi
"$py" -m pytest -qs test/metax/test_physics.py test/metax/reduction_test.py test/metax/test_v03.py \
  test/test_gamma.py test/test_strayfield.py test/metax/test_fft04.py test/metax/test_rk04.py \
  test/metax/test_rk05.py test/metax/test_bias06.py \
  test/metax/test_fft07.py \
  test/metax/test_demag08.py \
  test/metax/test_reduce09.py \
  test/metax/test_exchange10.py "${extra_tests[@]}"
