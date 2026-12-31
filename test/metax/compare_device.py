"""Synchronized same-device comparisons in fresh baseline and candidate processes."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CASES = {
    "bias": (1, 128, 64, False),
    "film": (1, 512, 256, True),
    "odd_film": (1, 513, 257, True),
    "two_sublattices": (2, 128, 64, True),
    "three_sublattices": (3, 128, 64, True),
}


def initial(mx, case):
    n, nx, ny, demag = CASES[case]
    world = mx.World((3e-9,) * 3)
    world.bias_magnetic_field = (0.0, 0.0, 0.1)
    cls = (mx.Ferromagnet, mx.Antiferromagnet, mx.NcAfm)[n - 1]
    host = cls(world, mx.Grid((nx, ny, 1)))
    subs = [host] if n == 1 else list(host.sublattices)
    y, x = np.ogrid[:ny, :nx]
    for i, sub in enumerate(subs):
        sub.enable_demag = demag
        sub.msat = 8e5 - 1e5 * i
        sub.alpha = 0.05
        sub.gamma = 1.7595e11
        sub.aex = 13e-12
        phase = 2 * np.pi * (x / nx + y / ny + i / n)
        vec = np.stack((np.cos(phase) + (0.3 if n == 1 else 0.0),
                        np.sin(phase), 0.2 + 0.1 * np.sin(2 * phase)))[:, None]
        sub.magnetization = vec / np.linalg.norm(vec, axis=0)
    solver = world.timesolver
    solver.set_method("DormandPrince")
    solver.adaptive_timestep = False
    return world, host, subs


def reject(mx):
    # A late lane drives a Heun rejection. Compare the accepted time and state.
    w = mx.World((2e-9,) * 3)
    mag = mx.Ferromagnet(w, mx.Grid((4097, 1, 1)))
    mag.enable_demag = False
    mag.msat, mag.gamma, mag.alpha = 8e5, 1e11, 0
    mag.magnetization = (1, 0, 0)
    field = np.zeros((3, 1, 1, 4097))
    field[2, 0, 0, -1] = 0.1
    mag.bias_magnetic_field = field
    solver = w.timesolver
    solver.set_method("Heun")
    solver.adaptive_timestep = True
    solver.max_error = 0.0025
    solver.steps(1, initial_timestep=1e-11)
    if not 0 < solver.time < 1e-11:
        raise RuntimeError("Expected a rejected trial")
    return solver.time, mag.magnetization.eval()


FILM_BATCH = 32
BASELINES = {"V06": "V05", "V07": "V05", "V08": "V05", "V09": "V05", "V10": "V09", "V11": "V10"}


def film_operators(candidate):
    """Map each measured label to the physical case and field property."""
    operators = {}
    if candidate in ("V10", "V11"):
        operators["exchange_field"] = ("film_local", "exchange_field")
        operators["effective_field"] = ("film_local", "effective_field")
    if candidate == "V11":
        # Isolate FFT evaluation and also exercise the fused accumulation
        # used by the solver, which a stand-alone demag_field cannot cover.
        operators["demag_field"] = ("film", "demag_field")
        operators["film_effective_field"] = ("film", "effective_field")
        operators["odd_demag_field"] = ("odd_film", "demag_field")
        operators["odd_film_effective_field"] = ("odd_film", "effective_field")
    return operators


def time_film_operator(mx, field, data, target, repeats, label):
    """Synchronized wall time per evaluation, without timing host readbacks."""
    sync = mx._cpp.synchronize
    execute = field._impl.exec
    for _ in range(8):
        execute()
    samples = []
    for _ in range(repeats):
        sync()
        start = time.perf_counter_ns()
        for _ in range(FILM_BATCH):
            execute()
        sync()
        samples.append((time.perf_counter_ns() - start) / (1e6 * FILM_BATCH))
    data["ms"][label] = samples
    result = field.eval()
    if label in ("demag_field", "odd_demag_field"):
        if not np.any(result):
            raise ValueError(f"Unexpected zero demagnetizing field in {label}")
        # Snapshot the actual padded convolution grid outside the timed region.
        data["kernel_shape_zyx"][label] = field.kernel.shape[-3:]
    np.save(target + "." + label + ".npy", result, allow_pickle=False)


def fft_padding(args):
    default = "smooth" if args.candidate == "V11" and args.backend == "METAX" else "compact"
    return os.getenv("MUMAXPLUS_FFT_PADDING", default)


def worker(args):
    variant, target = args.worker
    bindings = (args.build / args.backend / variant / args.precision / "src/bindings").resolve()
    os.environ["MUMAXPLUS_FP_PRECISION"] = args.precision
    if args.candidate == "V11" and args.backend == "METAX" and variant == "V10":
        # Match V11's default in the V10 baseline process only. V11 must
        # exercise its native default when the caller supplied no override.
        os.environ.setdefault("MUMAXPLUS_FFT_PADDING", fft_padding(args))
    sys.path[:0] = [str(bindings), str(ROOT)]
    import mumaxplus as mx
    if (mx.GPU_BACKEND, mx.GPU_VARIANT, mx.FP_PRECISION) != (args.backend, variant, args.precision):
        raise RuntimeError("Unexpected extension configuration")
    if Path(mx._cpp.__file__).resolve().parent != bindings:
        raise RuntimeError("Loaded extension outside requested build")
    device = mx._cpp.runtime_device()
    if not device["name"] or device["multiprocessors"] <= 0:
        raise RuntimeError("Missing active device")
    expected = os.getenv("MUMAXPLUS_EXPECT_DEVICE", "").strip()
    if expected and expected.casefold() not in device["name"].casefold():
        raise RuntimeError(f"Expected {expected}, found {device['name']}")
    print(variant, args.precision, device, flush=True)
    data = {"device": device, "ms": {}, "energy_J": {}}
    if args.candidate == "V11":
        data["fft_padding_env"] = os.getenv("MUMAXPLUS_FFT_PADDING")
        data["kernel_shape_zyx"] = {}
    data["accepted_s"], state = reject(mx)
    sync = mx._cpp.synchronize
    with open(target + ".npy", "wb") as stream:
        np.save(stream, state, allow_pickle=False)
        for case in CASES:
            world, host, subs = initial(mx, case)
            for label, (test_case, prop) in film_operators(args.candidate).items():
                if case == test_case:
                    time_film_operator(mx, getattr(host, prop), data, target, args.repeats, label)
            solver = world.timesolver
            solver.steps(2, initial_timestep=1e-14)
            samples, energies = [], []
            for _ in range(args.repeats):
                sync()
                start = time.perf_counter_ns()
                solver.steps(1, initial_timestep=1e-14)
                sync()
                samples.append((time.perf_counter_ns() - start) / 1e6)
                # All readbacks, checks and energy evaluations are outside the timer.
                magnetization = np.stack([m.magnetization.eval() for m in subs])
                if not np.isfinite(magnetization).all():
                    raise ValueError(f"Nonfinite magnetization in {case}")
                tol = 2e-6 if args.precision == "SINGLE" else 1e-12
                np.testing.assert_allclose(np.linalg.norm(magnetization, axis=1), 1, atol=tol, rtol=0)
                np.save(stream, magnetization, allow_pickle=False)
                energies.append(float(host.total_energy()))
            data["ms"][case] = samples
            data["energy_J"][case] = energies
    Path(target + ".json").write_text(json.dumps(data, allow_nan=False))


def compare(args):
    variants = (BASELINES[args.candidate], args.candidate)
    field_errors = {name: 0.0 for name in film_operators(args.candidate)}
    tol = 2e-5 if args.precision == "SINGLE" else 1e-11
    runs, device = [], None
    maximum = {case: 0.0 for case in ("rejection", *CASES)}
    energy_error = {case: 0.0 for case in CASES}
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(args.rounds):
            pair = {}
            for variant in variants[::1 if i % 2 == 0 else -1]:
                prefix = str(Path(tmp) / variant)
                subprocess.run([sys.executable, "-I", "-B", str(Path(__file__).resolve()),
                                "--backend", args.backend, "--precision", args.precision,
                                "--build", str(args.build.resolve()), "--repeats", str(args.repeats),
                                "--candidate", args.candidate, "--worker", variant, prefix], check=True)
                run = json.loads(Path(prefix + ".json").read_text())
                device = device or run["device"]
                if device != run["device"]:
                    raise RuntimeError("Device changed across workers")
                pair[variant] = run
            a, b = (pair[v] for v in variants)
            if args.candidate == "V11" and a["kernel_shape_zyx"] != b["kernel_shape_zyx"]:
                raise ValueError(f"Different FFT grids: {a['kernel_shape_zyx']} vs {b['kernel_shape_zyx']}")
            np.testing.assert_allclose(a["accepted_s"], b["accepted_s"], atol=0, rtol=tol)
            for name in field_errors:
                x, y = (np.load(Path(tmp) / f"{v}.{name}.npy", allow_pickle=False) for v in variants)
                if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
                    raise ValueError(name)
                field_errors[name] = max(field_errors[name], float(np.max(np.abs(x - y))))
                np.testing.assert_allclose(x, y, atol=tol, rtol=tol, err_msg=name)
            with open(Path(tmp) / (variants[0] + ".npy"), "rb") as old, open(Path(tmp) / (args.candidate + ".npy"), "rb") as new:
                for case in maximum:
                    for _ in range(1 if case == "rejection" else args.repeats):
                        x, y = (np.load(stream, allow_pickle=False) for stream in (old, new))
                        if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
                            raise ValueError(case)
                        maximum[case] = max(maximum[case], float(np.max(np.abs(x - y))))
                        np.testing.assert_allclose(x, y, atol=tol, rtol=0, err_msg=case)
                    if case != "rejection":
                        x, y = (np.array(r["energy_J"][case]) for r in (a, b))
                        peak = float(np.max(np.abs(x)))
                        if not (peak > 0 and np.isfinite(peak)):
                            raise ValueError(f"Invalid reference energy for {case}")
                        err = float(np.max(np.abs(x - y))) / peak
                        if not np.isfinite(err) or err > tol:
                            raise ValueError(f"{case} relative energy error {err}")
                        energy_error[case] = max(energy_error[case], err)
            runs.append(pair)
    summary = {}
    for case in (*CASES, *field_errors):
        x, y = (float(np.median([r[v]["ms"][case] for r in runs])) for v in variants)
        summary[case] = {"baseline_ms": x, "candidate_ms": y, "ratio": x / y}
        print(f"{case:20} {x:8.4f} -> {y:8.4f} ms   {x/y:.3f}x")
    payload = dict(backend=args.backend, device=device, variants=variants, precision=args.precision,
                   fft_padding=fft_padding(args),
                   fft_rank=os.getenv("MUMAXPLUS_FFT_RANK", "auto"), tolerance=tol,
                   max_abs_m=maximum, max_relative_energy=energy_error, summary=summary,
                   rounds=runs, passed=True)
    if field_errors:
        payload.update(max_abs_field_T=field_errors, operator_batch=FILM_BATCH)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(payload, f, allow_nan=False, indent=2)
    print("PASS", args.backend, args.precision, args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("CUDA", "METAX"), default="METAX")
    parser.add_argument("--precision", choices=("SINGLE", "DOUBLE"), default="SINGLE")
    parser.add_argument("--build", default=ROOT / "build/check", type=Path)
    parser.add_argument("--candidate", choices=tuple(BASELINES), default="V10")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.candidate in ("V10", "V11"):
        CASES["film_local"] = (1, 1024, 512, False)
    if args.rounds < 1 or args.repeats < 1:
        parser.error("rounds and repeats must be positive")
    if args.worker:
        worker(args)
    elif not args.output or args.output.exists():
        parser.error("provide a new --output JSON path")
    else:
        compare(args)
