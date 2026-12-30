"""Benchmark MuMax+ V03 and V04 in separate processes on the same GPU.

python test/metax/compare04.py --v03 old/src/bindings --v04 new/src/bindings \
    --backend METAX --precision SINGLE --output timings04.json --repeats 11
"""

import argparse
import ctypes
from functools import partial
from importlib.machinery import EXTENSION_SUFFIXES
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
WARMUP, STEPS = 2, 4
DT, ADAPTIVE_DURATION, MAX_ERROR = 1e-14, 4e-12, 1e-6
GAMMA, ALPHA, BZ = 1.7595e11, 0.05, 0.1
TOL = {"SINGLE": 1e-5, "DOUBLE": 1e-11}


def setup(mx, shape, demag=False):
    """Create the same deterministic, nonuniform source in both processes."""
    nx, ny, nz = shape
    world = mx.World((3e-9, 3e-9, 3e-9))
    world.bias_magnetic_field = (0, 0, BZ)
    grid = mx.Grid(shape)
    magnet = mx.Ferromagnet(world, grid)
    magnet.enable_demag = demag
    magnet.msat = 8e5
    magnet.alpha = ALPHA
    magnet.gamma = GAMMA
    z, y, x = np.ogrid[:nz, :ny, :nx]
    phase = 2 * np.pi * (x / nx + y / ny + 0.5 * z / nz)
    m = np.array([0.3 + np.cos(phase), np.sin(phase), 0.25 + 0.2 * np.sin(3 * phase)])
    magnet.magnetization = m / np.linalg.norm(m, axis=0)
    return world, magnet, grid


def measure(sync, run, repeats, readback=None):
    """Wait for device work, then copy validation data outside the timer."""
    samples, outputs = [], []
    for i in range(WARMUP + repeats):
        sync()
        start = time.perf_counter_ns()
        run()
        sync()
        elapsed = (time.perf_counter_ns() - start) / 1e6
        if i >= WARMUP:
            samples.append(elapsed)
            if readback:
                outputs.append(readback())
    return {"median_ms": float(np.median(samples)), "samples_ms": samples}, outputs


def integrate(mx, repeats, tol, adaptive=False, demag=False):
    shape = (65, 65, 1) if adaptive else (128, 64, 1)
    world, magnet, _ = setup(mx, shape, demag)
    magnet.aex = 0 if adaptive else 13e-12
    solver = world.timesolver
    solver.set_method("DormandPrince")
    solver.adaptive_timestep = adaptive
    if adaptive:
        magnet.magnetization = (1, 0, 0)
        solver.max_error = MAX_ERROR
        duration = ADAPTIVE_DURATION

        run = partial(solver.run, duration)
    else:
        solver.timestep = DT
        duration = DT * STEPS

        run = partial(solver.steps, STEPS)

    # Advance one continuous trajectory and retain every timed endpoint.
    stats, outputs = measure(
        mx._cpp.synchronize, run, repeats, magnet.magnetization.get
    )
    data = np.stack(outputs)
    times = duration * np.arange(WARMUP + 1, WARMUP + repeats + 1)
    np.testing.assert_allclose(solver.time, times[-1], atol=0, rtol=tol)
    stats["end_time_s"] = float(solver.time)
    if adaptive:
        # Independent analytical LLG solution for damped precession in +Bz.
        phi = GAMMA * BZ * times / (1 + ALPHA**2)
        xy = 1 / np.cosh(ALPHA * phi)
        exact = np.stack((xy * np.cos(phi), xy * np.sin(phi), np.tanh(ALPHA * phi)), 1)
        error = float(np.max(np.abs(data - exact[:, :, None, None, None])))
        stats["analytic_max_abs"] = error
        if not error <= 10 * MAX_ERROR:
            raise ValueError(f"Precession differs from analytical solution by {error}")
    return stats, data, (repeats, 3, *reversed(shape))


def free_bytes(backend):
    """Optional device-wide snapshot. A static runtime may have no shared library."""
    lib, symbol = (("libmcruntime.so", "mcMemGetInfo") if backend == "METAX"
                   else ("libcudart.so", "cudaMemGetInfo"))
    try:
        query = getattr(ctypes.CDLL(lib), symbol)
    except (OSError, AttributeError):
        return None
    query.argtypes = [ctypes.POINTER(ctypes.c_size_t)] * 2
    query.restype = ctypes.c_int
    free, total = ctypes.c_size_t(), ctypes.c_size_t()
    if query(ctypes.byref(free), ctypes.byref(total)) == 0:
        return free.value
    return None


def fft(mx, shape, repeats):
    world, magnet, grid = setup(mx, shape)
    mx._cpp.synchronize()
    before = free_bytes(mx.GPU_BACKEND)
    field = mx.StrayField(magnet, grid)
    field.set_method("fft")
    # exec() evaluates and discards the device field. The input stays constant,
    # so one untimed eval() suffices to compare every cell without timing D2H.
    stats, _ = measure(mx._cpp.synchronize, field._impl.exec, repeats)
    # Snapshot includes the library workspace, memory pool and other processes.
    # Separately count only the persistent spectra from the actual kernel shape.
    after = free_bytes(mx.GPU_BACKEND)
    if before is not None and after is not None:
        stats["device_free_delta_bytes"] = before - after
    kernel = field.kernel
    _, nz, ny, nx = kernel.shape
    planes = 12 if mx.GPU_VARIANT == "V03" else (7 if nz == 1 else 9)
    stats["kernel_shape_zyx"] = [nz, ny, nx]
    stats["owned_spectra_bytes"] = planes * nz * ny * (nx // 2 + 1) * 2 * kernel.itemsize
    return stats, field.eval(), (3, *reversed(shape))


def worker(args):
    variant, binary_dir, data_dir = args.worker
    target = Path(binary_dir).resolve()
    os.environ["MUMAXPLUS_FP_PRECISION"] = args.precision
    sys.path[:0] = [str(target), str(ROOT)]
    import mumaxplus as mx

    binary = Path(mx._cpp.__file__).resolve()
    actual = (mx.GPU_BACKEND, mx.GPU_VARIANT, mx.FP_PRECISION)
    expected = (args.backend, variant, args.precision)
    if (
        binary.parent != target
        or not binary.name.endswith(tuple(EXTENSION_SUFFIXES))
        or actual != expected
    ):
        raise RuntimeError(
            f"Unexpected build {actual} from {binary}, expected {expected} in {target}"
        )
    results, values = {}, {}

    def record(name, stats, data, shape):
        if data.shape != shape or not np.isfinite(data).all() or not data.any():
            raise ValueError(f"Invalid {variant} {name} output of shape {data.shape}")
        results[name] = stats
        values[name] = data

    tol = TOL[args.precision]
    for demag in (False, True):
        name = "steps_128x64_demag_" + ("on" if demag else "off")
        record(name, *integrate(mx, args.repeats, tol, demag=demag))
    record("adaptive_65x65", *integrate(mx, args.repeats, tol, adaptive=True))
    for shape in [(256, 128, 1), (1024, 512, 1), (64, 32, 8)]:
        name = "fft_" + "x".join(map(str, shape))
        record(name, *fft(mx, shape, args.repeats))

    stem = Path(data_dir) / variant
    np.savez(stem.with_suffix(".npz"), **values)
    info = dict(binary=str(binary), explicit_sync=True, cases=results)
    stem.with_suffix(".json").write_text(json.dumps(info), encoding="utf-8")


def run_pair(args, data_dir, reverse):
    runs = {}
    order = [("V03", args.v03), ("V04", args.v04)]
    if reverse:
        order.reverse()
    for variant, path in order:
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
        info = data_dir / f"{variant}.json"
        runs[variant] = json.loads(info.read_text(encoding="utf-8"))

    tol = TOL[args.precision]
    comparisons = {}
    with np.load(data_dir / "V03.npz") as old, np.load(data_dir / "V04.npz") as new:
        for name in old.files:
            reference, candidate = old[name], new[name]
            old_ms = runs["V03"]["cases"][name]["median_ms"]
            new_ms = runs["V04"]["cases"][name]["median_ms"]
            speedup = old_ms / new_ms
            error = float(np.max(np.abs(candidate - reference)))
            relative = error / float(np.max(np.abs(reference)))
            passed = bool(np.allclose(candidate, reference, rtol=tol, atol=tol))
            comparisons[name] = dict(
                speedup=speedup, max_abs=error, rel_linf=relative, passed=passed
            )
    return dict(order=list(runs), runs=runs, comparisons=comparisons)


def compare(args, data_dir):
    # Alternate process order to balance initialization and clock variation.
    pairs = []
    for index in range(args.rounds):
        print(f"Pair {index + 1}/{args.rounds}", flush=True)
        pairs.append(run_pair(args, data_dir, reverse=index % 2))
    comparisons = {}
    print("Case                        V03 ms     V04 ms   speedup    max abs   rel L-inf")
    for name in pairs[0]["comparisons"]:
        rows = [pair["comparisons"][name] for pair in pairs]
        medians = {}
        for version in ("V03", "V04"):
            samples = [pair["runs"][version]["cases"][name]["samples_ms"] for pair in pairs]
            medians[version] = float(np.median(samples))
        old_ms, new_ms = medians["V03"], medians["V04"]
        speedup = old_ms / new_ms
        error = max(row["max_abs"] for row in rows)
        relative = max(row["rel_linf"] for row in rows)
        comparisons[name] = dict(
            median_ms=medians, speedup=speedup, max_abs=error, rel_linf=relative,
            passed=all(row["passed"] for row in rows)
        )
        print(
            f"{name:26} {old_ms:10.4f} {new_ms:10.4f} {speedup:8.2f}x "
            f"{error:10.3g} {relative:10.3g}"
        )
    tol = TOL[args.precision]
    report = dict(
        backend=args.backend,
        precision=args.precision,
        warmup=WARMUP,
        repeats=args.repeats,
        steps_per_sample=STEPS,
        dt_s=DT,
        adaptive_duration_s=ADAPTIVE_DURATION,
        adaptive_max_error=MAX_ERROR,
        atol=tol,
        rtol=tol,
        rounds=args.rounds,
        pairs=pairs,
        comparisons=comparisons,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    failed = [name for name, row in comparisons.items() if not row["passed"]]
    if failed:
        raise SystemExit(f"Numerical disagreement in {failed}, see {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v03", type=Path, help="Directory with V03 extension")
    parser.add_argument("--v04", type=Path, help="Directory with V04 extension")
    parser.add_argument("--backend", choices=["METAX", "CUDA"], default="METAX")
    parser.add_argument("--precision", choices=["SINGLE", "DOUBLE"], default="SINGLE")
    parser.add_argument("--output", type=Path, default=Path("comparison04.json"))
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--rounds", type=int, default=2, help="Pairs, alternating run order")
    parser.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeats < 3:
        parser.error("Use at least three timed repeats")
    if args.rounds < 1:
        parser.error("Use at least one pair")
    if args.worker:
        return worker(args)
    if not all(p and p.is_dir() for p in (args.v03, args.v04)):
        parser.error("Supply both --v03 and --v04 extension directories")
    if args.v03.resolve() == args.v04.resolve():
        parser.error("Use separate extension directories")
    with tempfile.TemporaryDirectory(prefix="mumaxplus-compare04-") as tmp:
        compare(args, Path(tmp))


if __name__ == "__main__":
    main()
