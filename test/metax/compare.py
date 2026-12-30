"""Compare two MuMax+ builds on the same GPU, one isolated Python process each.

python test/metax/compare.py --baseline old/src/bindings --optimized new/src/bindings \
    --backend METAX --precision SINGLE --output timings.json
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
WARMUP = 2
STEPS = 4
DT = 1e-14
GAMMA = 1.7595e11
ALPHA = 0.05
BZ = 0.1


def setup(mx, nx, ny, demag=False):
    """Use the same nonuniform, normalized texture in both processes."""
    world = mx.World((3e-9, 3e-9, 3e-9))
    world.bias_magnetic_field = (0, 0, BZ)
    magnet = mx.Ferromagnet(world, mx.Grid((nx, ny, 1)))
    magnet.enable_demag = demag
    magnet.msat = 8e5
    magnet.alpha = ALPHA
    magnet.gamma = GAMMA
    y, x = np.ogrid[:ny, :nx]
    phase = 2 * np.pi * (x / nx + y / ny)
    m = np.array([0.3 + np.cos(phase), np.sin(phase), 0.25 + 0.2 * np.sin(3 * phase)])
    m /= np.linalg.norm(m, axis=0)
    magnet.magnetization = m[:, None, :, :]
    return world, magnet, m


def worker(args):
    variant, binary_dir, data_dir = args.worker
    target = Path(binary_dir).resolve()
    os.environ["MUMAXPLUS_FP_PRECISION"] = args.precision
    sys.path[:0] = [str(target), str(ROOT)]
    import mumaxplus as mx

    binary = Path(mx._cpp.__file__).resolve()
    actual = (mx.GPU_BACKEND, mx.FP_PRECISION, getattr(mx, "GPU_VARIANT", "BASELINE"))
    if binary.parent != target or actual != (args.backend, args.precision, variant):
        raise RuntimeError(
            f"Unexpected build {actual} from {binary}, expected {variant} in {target}"
        )
    sync = getattr(mx._cpp, "synchronize", None)
    if variant == "V03" and not callable(sync):
        raise RuntimeError("V03 needs _cpp.synchronize() to time asynchronous work")
    # The original port synchronizes after each kernel. For asynchronous builds
    # include the final wait in every sample, with the first wait outside it.
    results, values = {}, {}

    def measure(name, run, readback=None):
        samples, outputs = [], []
        for i in range(WARMUP + args.repeats):
            if sync:
                sync()
            start = time.perf_counter_ns()
            result = run()
            if sync:
                sync()
            elapsed = (time.perf_counter_ns() - start) / 1e6
            if i >= WARMUP:
                samples.append(elapsed)
                outputs.append(readback() if readback else result)
        data = np.array(outputs, dtype=np.float64)
        if not np.isfinite(data).all():
            raise ValueError(f"{variant} {name} produced nonfinite output")
        values[name] = data
        results[name] = {"median_ms": float(np.median(samples)), "samples_ms": samples}
        return data

    atol = 1e-5 if args.precision == "SINGLE" else 1e-11
    for nx, ny in [(31, 17), (1024, 1024)]:
        world, magnet, m = setup(mx, nx, ny)
        magnet.aex = 0
        avg = measure(f"average_{nx}x{ny}", magnet.magnetization.average)
        torque = measure(f"max_torque_{nx}x{ny}", magnet.max_torque)
        # Independent checks for a uniform external field with no interactions.
        ref = m.mean(axis=(1, 2))
        peak = GAMMA * BZ * np.sqrt((1 - m[2] ** 2).max() / (1 + ALPHA**2))
        np.testing.assert_allclose(
            avg, np.broadcast_to(ref, avg.shape), atol=atol, rtol=atol
        )
        np.testing.assert_allclose(torque, peak, atol=0, rtol=atol)

    for demag in (False, True):
        world, magnet, _ = setup(mx, 128, 64, demag)
        magnet.aex = 13e-12
        solver = world.timesolver
        solver.set_method("DormandPrince")
        solver.adaptive_timestep = False
        solver.timestep = DT
        # Each sample advances the same trajectory by another STEPS steps.
        # Compare all components at every cell, outside the timed interval.
        name = "steps_128x64_demag_" + ("on" if demag else "off")
        measure(name, lambda: solver.steps(STEPS), magnet.magnetization.get)
        np.testing.assert_allclose(
            solver.time, DT * STEPS * (WARMUP + args.repeats), atol=0, rtol=atol
        )

    stem = Path(data_dir) / variant
    np.savez(stem.with_suffix(".npz"), **values)
    info = {"binary": str(binary), "explicit_sync": bool(sync), "cases": results}
    stem.with_suffix(".json").write_text(json.dumps(info), encoding="utf-8")


def compare(args, data_dir):
    runs, fields = {}, {}
    for variant, path in (("BASELINE", args.baseline), ("V03", args.optimized)):
        subprocess.run(
            [
                sys.executable,
                "-I",
                str(Path(__file__).resolve()),
                "--backend",
                args.backend,
                "--precision",
                args.precision,
                "--repeats",
                str(args.repeats),
                "--worker",
                variant,
                str(path.resolve()),
                str(data_dir),
            ],
            check=True,
        )
        stem = data_dir / variant
        runs[variant] = json.loads(
            stem.with_suffix(".json").read_text(encoding="utf-8")
        )
        with np.load(stem.with_suffix(".npz")) as values:
            fields[variant] = dict(values)

    tol = 1e-5 if args.precision == "SINGLE" else 1e-11
    comparisons = {}
    print("Case                       baseline ms    V03 ms    speedup   max abs   rel L-inf")
    for name, reference in fields["BASELINE"].items():
        new = fields["V03"][name]
        if new.shape != reference.shape:
            raise ValueError(
                f"Shape mismatch for {name}: {new.shape} vs {reference.shape}"
            )
        old_ms = runs["BASELINE"]["cases"][name]["median_ms"]
        new_ms = runs["V03"]["cases"][name]["median_ms"]
        speedup = old_ms / new_ms
        error = float(np.max(np.abs(new - reference)))
        relative = error / max(float(np.max(np.abs(reference))), np.finfo(float).tiny)
        passed = bool(np.allclose(new, reference, rtol=tol, atol=tol))
        comparisons[name] = dict(
            speedup=speedup, max_abs=error, rel_linf=relative, passed=passed
        )
        print(
            f"{name:28} {old_ms:10.4f} {new_ms:10.4f} {speedup:8.2f}x "
            f"{error:10.3g} {relative:10.3g}"
        )
    report = dict(
        backend=args.backend,
        precision=args.precision,
        warmup=WARMUP,
        repeats=args.repeats,
        steps_per_sample=STEPS,
        dt_s=DT,
        atol=tol,
        rtol=tol,
        runs=runs,
        comparisons=comparisons,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    failed = [name for name, row in comparisons.items() if not row["passed"]]
    if failed:
        raise SystemExit(
            f"Numerical disagreement in {failed}, rtol=atol={tol}, see {args.output}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, help="Baseline extension directory")
    parser.add_argument("--optimized", type=Path, help="Directory with V03 extension")
    parser.add_argument("--backend", choices=["METAX", "CUDA"], default="METAX")
    parser.add_argument("--precision", choices=["SINGLE", "DOUBLE"], default="SINGLE")
    parser.add_argument("--output", type=Path, default=Path("comparison.json"))
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeats < 3:
        parser.error("Use at least three timed repeats")
    if args.worker:
        return worker(args)
    if not all(p and p.is_dir() for p in (args.baseline, args.optimized)):
        parser.error("Supply both --baseline and --optimized extension directories")
    if args.baseline.resolve() == args.optimized.resolve():
        parser.error("Use separate extension directories")
    with tempfile.TemporaryDirectory(prefix="mumaxplus-compare-") as tmp:
        compare(args, Path(tmp))


if __name__ == "__main__":
    main()
