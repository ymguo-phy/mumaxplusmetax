"""Measure V04 and V05 integration in isolated processes, alternating run order.

python test/metax/compare05.py --v04 old/src/bindings --v05 new/src/bindings \
    --backend METAX --precision SINGLE --rounds 4 --repeats 21 --output timings05.json
"""

import argparse
from functools import partial
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile

import numpy as np

# The worker is started with -I, which removes the script directory from sys.path.
SCRIPT = Path(__file__).resolve()
sys.path.insert(0, str(SCRIPT.parent))
import compare04 as bench

VERSIONS = ("V04", "V05")
CASES = {
    # Preserve the trajectories and case identifiers of the V04 benchmark.
    "steps_128x64_demag_off": ((128, 64, 1), "DormandPrince", False, False),
    "steps_128x64_demag_on": ((128, 64, 1), "DormandPrince", True, False),
    "adaptive_65x65": ((65, 65, 1), "DormandPrince", False, True),
    "steps_512x256_demag_off": ((512, 256, 1), "DormandPrince", False, False),
    "steps_512x256_demag_on": ((512, 256, 1), "DormandPrince", True, False),
    "cashkarp_129x65_demag_off": ((129, 65, 1), "CashKarp", False, False),
}


def load_backend(args, variant, directory):
    target = Path(directory).resolve()
    os.environ["MUMAXPLUS_FP_PRECISION"] = args.precision
    sys.path[:0] = [str(target), str(bench.ROOT)]
    import mumaxplus as mx

    binary = Path(mx._cpp.__file__).resolve()
    expected = target / ("_mumaxpluscpp_" + args.precision.lower()
                         + sysconfig.get_config_var("EXT_SUFFIX"))
    build = mx.GPU_BACKEND, mx.GPU_VARIANT, mx.FP_PRECISION
    if binary != expected or build != (args.backend, variant, args.precision):
        raise RuntimeError(f"Unexpected {build} at {binary}, expected {variant} at {expected}")
    return mx


def run_case(mx, name, repeats, stream):
    shape, method, demag, adaptive = CASES[name]
    tol = bench.TOL[mx.FP_PRECISION]

    def save(frame):
        if frame.shape != (3, *reversed(shape)) or not np.isfinite(frame).all():
            raise ValueError(f"Invalid {name} magnetization with shape {frame.shape}")
        np.save(stream, frame, allow_pickle=False)

    if adaptive or shape == (128, 64, 1):
        # Includes independent analytical validation of damped precession.
        stats, frames, _ = bench.integrate(mx, repeats, tol, adaptive, demag)
        for frame in frames:
            save(frame)
    else:
        world, magnet, _ = bench.setup(mx, shape, demag)
        magnet.aex = 13e-12
        solver = world.timesolver
        solver.set_method(method)
        solver.adaptive_timestep = False
        solver.timestep = bench.DT
        # Stream each endpoint after the synchronized timing interval. Avoid
        # stacking a full second copy of the large grid trajectory in memory.
        stats, _ = bench.measure(mx._cpp.synchronize, partial(solver.steps, bench.STEPS),
                                 repeats, lambda: save(magnet.magnetization.get()))
        end = (bench.WARMUP + repeats) * bench.STEPS * bench.DT
        np.testing.assert_allclose(solver.time, end, rtol=tol, atol=0)
        stats["end_time_s"] = float(solver.time)
    stats.update(shape_xyz=shape, method=method, demag=demag, adaptive=adaptive)
    return stats


def worker(args):
    variant, directory, tmp = args.worker
    mx = load_backend(args, variant, directory)
    stem = Path(tmp) / variant
    with stem.with_suffix(".npy").open("wb") as stream:
        cases = {name: run_case(mx, name, args.repeats, stream) for name in CASES}
    result = dict(binary=str(mx._cpp.__file__), explicit_sync=True, cases=cases)
    stem.with_suffix(".json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


def compare_frames(old, new, count, tol):
    error = peak = 0.0
    passed = True
    for _ in range(count):
        a, b = (np.load(f, allow_pickle=False) for f in (old, new))
        if a.shape != b.shape or not a.any() or not b.any():
            raise ValueError("Mismatched or empty magnetization")
        peak = max(peak, float(np.max(np.abs(a))))
        error = max(error, float(np.max(np.abs(b - a))))
        passed &= bool(np.allclose(b, a, rtol=tol, atol=tol))
    return dict(max_abs=error, rel_linf=error / peak, passed=passed)


def pair(args, tmp, order):
    runs = {}
    for variant in order:
        directory = getattr(args, variant.lower()).resolve()
        subprocess.run(
            [sys.executable, "-I", "-B", str(SCRIPT), "--backend", args.backend,
             "--precision", args.precision, "--repeats", str(args.repeats),
             "--worker", variant, str(directory), str(tmp)],
            check=True,
        )
        runs[variant] = json.loads((tmp / f"{variant}.json").read_text(encoding="utf-8"))
    comparisons = {}
    with (tmp / "V04.npy").open("rb") as old, (tmp / "V05.npy").open("rb") as new:
        for name in CASES:
            row = compare_frames(old, new, args.repeats, bench.TOL[args.precision])
            a, b = (runs[v]["cases"][name]["median_ms"] for v in VERSIONS)
            comparisons[name] = dict(row, speedup=a / b)
    return dict(order=order, runs=runs, comparisons=comparisons)


def summarize(pairs):
    comparisons = {}
    for name in CASES:
        rows = [p["comparisons"][name] for p in pairs]
        medians = {
            v: float(np.median([p["runs"][v]["cases"][name]["samples_ms"] for p in pairs]))
            for v in VERSIONS
        }
        speedup = medians["V04"] / medians["V05"]
        error = max(r["max_abs"] for r in rows)
        faster = sum(r["speedup"] > 1 for r in rows)
        comparisons[name] = dict(
            median_ms=medians, speedup=speedup, faster_pairs=faster, max_abs=error,
            rel_linf=max(r["rel_linf"] for r in rows), passed=all(r["passed"] for r in rows)
        )
        print(f"{name:30} V04 {medians['V04']:8.4f} ms  V05 {medians['V05']:8.4f} ms  "
              f"{speedup:6.2f}x  faster {faster}/{len(rows)}  max abs {error:.3g}")
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for version in VERSIONS:
        parser.add_argument("--" + version.lower(), type=Path, help=f"{version} extension directory")
    parser.add_argument("--backend", choices=["METAX", "CUDA"], default="METAX")
    parser.add_argument("--precision", choices=bench.TOL, default="SINGLE")
    parser.add_argument("--output", type=Path, default=Path("comparison05.json"))
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeats < 3 or args.rounds < 1:
        parser.error("Require at least 3 repeats and 1 round")
    if args.worker:
        return worker(args)
    if not all(d and d.is_dir() for d in (args.v04, args.v05)) or args.v04.samefile(args.v05):
        parser.error("Supply different extension directories for --v04 and --v05")

    pairs = []
    with tempfile.TemporaryDirectory(prefix="mumaxplus-compare05-") as tmp:
        for index in range(args.rounds):
            order = VERSIONS if index % 2 == 0 else VERSIONS[::-1]
            print(f"Pair {index + 1}/{args.rounds}  {' '.join(order)}", flush=True)
            pairs.append(pair(args, Path(tmp), order))
    comparisons = summarize(pairs)
    tol = bench.TOL[args.precision]
    report = dict(
        backend=args.backend, precision=args.precision, warmup=bench.WARMUP,
        rounds=args.rounds, repeats=args.repeats, steps_per_sample=bench.STEPS,
        dt_s=bench.DT, adaptive_duration_s=bench.ADAPTIVE_DURATION,
        adaptive_max_error=bench.MAX_ERROR, atol=tol, rtol=tol, pairs=pairs,
        comparisons=comparisons,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    failed = [name for name, row in comparisons.items() if not row["passed"]]
    if failed:
        raise SystemExit(f"Numerical disagreement in {failed}, see {args.output}")


if __name__ == "__main__":
    main()
