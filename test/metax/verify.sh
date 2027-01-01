#!/usr/bin/env bash
# Build and test both variants on ONE device. Never starts or stops a cloud resource.
set -euo pipefail
cd "$(dirname "$0")/../.."
backend=${MUMAXPLUS_BACKEND:-METAX}
candidate=${MUMAXPLUS_VARIANT:-V10}
case "$backend" in METAX|CUDA) ;; *) echo "Expected METAX or CUDA" >&2; exit 2 ;; esac
rounds=2
repeats=7
case "$candidate" in
  V06|V07|V08|V09) baseline=V05 ;;
  V10) baseline=V09 ;;
  V11) baseline=V10 ;;
  V12) baseline=V11 ;;
  V13) baseline=V12; rounds=6; repeats=11 ;;
  V14) baseline=V13; rounds=6; repeats=11 ;;
  V15) baseline=V14; rounds=6; repeats=11 ;;
  V16) baseline=V15; rounds=6; repeats=11 ;;
  V17) baseline=V16; rounds=6; repeats=11 ;;
  V18) baseline=V17; rounds=6; repeats=11 ;;
  V19) baseline=V18; rounds=6; repeats=11 ;;
  V20) baseline=V19; rounds=6; repeats=11 ;;
  V21) baseline=V20; rounds=6; repeats=11 ;;
  *) echo "Expected V06 through V21" >&2; exit 2 ;;
esac
read -r -a precisions <<< "${MUMAXPLUS_VERIFY_PRECISIONS-SINGLE DOUBLE}"
if (( ${#precisions[@]} == 0 )); then
  echo "At least one precision is required" >&2
  exit 2
fi
for precision in "${precisions[@]}"; do
  case "$precision" in SINGLE|DOUBLE) ;; *) echo "Invalid precision: $precision" >&2; exit 2 ;; esac
done
if [[ ${#precisions[@]} -gt 2 || ${precisions[0]} == "${precisions[1]-}" ]]; then
  echo "Request each precision only once" >&2
  exit 2
fi
export MUMAXPLUS_BACKEND="$backend"
export MUMAXPLUS_BUILD_ROOT=${MUMAXPLUS_BUILD_ROOT:-"$PWD/build/check"}
export CMAKE_BUILD_PARALLEL_LEVEL=${CMAKE_BUILD_PARALLEL_LEVEL:-4}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
export PYTHONDONTWRITEBYTECODE=1
unset GPU_ABORT
mkdir -p "$MUMAXPLUS_BUILD_ROOT"
result=$(mktemp -d "$MUMAXPLUS_BUILD_ROOT/verify-$backend-XXXXXXXX")
echo "Results: $result"
exec > >(tee "$result/verify.log") 2>&1
if git rev-parse HEAD > "$result/revision.txt" 2>/dev/null; then cat "$result/revision.txt"; fi
if [[ "$backend" == METAX ]]; then
  export MACA_PATH=${MACA_PATH:-/opt/maca}
  export PATH="$MACA_PATH/mxgpu_llvm/bin:$MACA_PATH/bin:$PATH"
  export LD_LIBRARY_PATH="$MACA_PATH/lib:$MACA_PATH/lib64:$MACA_PATH/mxgpu_llvm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  if command -v mx-smi >/dev/null; then mx-smi -L || mx-smi || echo 'mx-smi unavailable'; fi
  mxcc --version
fi
py=${PYTHON:-python3}
MUMAXPLUS_VARIANT="$candidate" bash test/metax/check.sh probe
"$py" -I -c 'import numpy, scipy, matplotlib, pyovf, tqdm, pytest'
if [[ ! -f src/bindings/pybind11/CMakeLists.txt ]]; then
  echo "Missing pybind11. Run git submodule update --init --recursive." >&2
  exit 1
fi
for precision in "${precisions[@]}"; do
  export MUMAXPLUS_FP_PRECISION="$precision"
  if [[ "$backend" == METAX && "$candidate" == V11 ]]; then
    # V10 shares the FFT path that aborted on C550 in V09's 262144-cell
    # reduction test even with smooth padding. Run every regression on V11.
    echo "METAX V10: compile/import and paired benchmarks only. No V10 full regression."
    MUMAXPLUS_VARIANT="$baseline" MUMAXPLUS_FFT_PADDING="${MUMAXPLUS_FFT_PADDING-smooth}" \
      bash test/metax/check.sh compile
  elif [[ "$candidate" == V14 && "${MUMAXPLUS_FFT_TUNE-}" == full ]]; then
    # V13 automatic tuning uses the same budget and predates the full option.
    MUMAXPLUS_VARIANT="$baseline" MUMAXPLUS_FFT_TUNE=auto bash test/metax/check.sh full
  else
    MUMAXPLUS_VARIANT="$baseline" bash test/metax/check.sh full
  fi
  MUMAXPLUS_VARIANT="$candidate" bash test/metax/check.sh full
  if [[ "$candidate" == V16 || "$candidate" == V17 || "$candidate" == V18 || "$candidate" == V19 || "$candidate" == V20 || "$candidate" == V21 ]]; then
    "$py" "test/metax/compare_fft${candidate#V}.py" --backend "$backend" --build "$MUMAXPLUS_BUILD_ROOT" \
      --precision "$precision" --rounds "${MUMAXPLUS_ROUNDS:-$rounds}" \
      --repeats "${MUMAXPLUS_REPEATS:-$repeats}" --output "$result/$precision.json"
    continue
  fi
  if [[ "$candidate" == V15 ]]; then
    "$py" test/metax/compare_volume15.py --backend "$backend" --build "$MUMAXPLUS_BUILD_ROOT" \
      --precision "$precision" --rounds "${MUMAXPLUS_ROUNDS:-$rounds}" \
      --repeats "${MUMAXPLUS_REPEATS:-$repeats}" --output "$result/$precision.json"
    "$py" test/metax/compare_film15.py --backend "$backend" --build "$MUMAXPLUS_BUILD_ROOT" \
      --precision "$precision" --rounds "${MUMAXPLUS_ROUNDS:-$rounds}" \
      --repeats "${MUMAXPLUS_REPEATS:-$repeats}" --output "$result/film-$precision.json"
    continue
  fi
  "$py" test/metax/compare_device.py --backend "$backend" --build "$MUMAXPLUS_BUILD_ROOT" \
    --precision "$precision" --candidate "$candidate" --rounds "${MUMAXPLUS_ROUNDS:-$rounds}" \
    --repeats "${MUMAXPLUS_REPEATS:-$repeats}" --output "$result/$precision.json"
  if [[ "$candidate" == V14 ]]; then
    "$py" test/metax/compare_cache14.py --backend "$backend" --build "$MUMAXPLUS_BUILD_ROOT" \
      --precision "$precision" --output "$result/cache-$precision.json"
  fi
done
if [[ "$backend" == METAX && "$candidate" == V11 ]]; then
  echo "Passed METAX V11 regression and V10 vs V11 comparisons for ${precisions[*]} (V10 regression omitted)"
else
  echo "Verified $backend $baseline vs $candidate for ${precisions[*]}"
fi
echo "Results: $result"
