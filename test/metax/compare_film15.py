"""Matched V14/V15 thin-film DP and field timings with separate V15 FFT profiling."""
import argparse
from itertools import permutations
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from compare_device import FILM_BATCH, initial, time_film_operator


VARIANTS = ("V14", "V15")
CASES = {"film": (512, 256, 1), "odd_film": (513, 257, 1)}
FIELDS = ("demag_field", "effective_field")
DT = 1e-14
PROFILE_STEPS = 3
PROFILE_FIELDS = 8
ORDERS = tuple(permutations(("off", "packed", "auto")))
SWITCH = "MUMAXPLUS_FFT_FILM"


def profile(mx, name, grid):
    """Separate warmed execution. Exclude all host readbacks and energy queries."""
    world, host, _ = initial(mx, name)
    solver = world.timesolver
    solver.steps(2, initial_timestep=DT)
    cpp = mx._cpp

    def capture(action, count, mode):
        cpp.synchronize()
        cpp.fft_profile_start()
        try:
            action()
        finally:
            events = cpp.fft_profile_stop()
        if len(events) != count:
            raise RuntimeError(f"Expected {count} {mode} events, got {len(events)}")
        for row in events:
            if row["fused_exchange"] != (mode == "llg"):
                raise RuntimeError(f"Unexpected exchange dispatch {row}")
            if row["mode"] != mode or tuple(row["fft_xyz"]) != tuple(grid):
                raise RuntimeError(f"Unexpected FFT mode or grid {row}")
            if (any(not math.isfinite(row[s+"_us"]) or row[s+"_us"] < 0
                    for s in ("pad", "forward", "tensor", "inverse", "crop"))
                    or min(row["forward_us"], row["inverse_us"]) <= 0):
                raise RuntimeError(f"Invalid GPU timings {row}")
        return events

    step = capture(lambda: solver.steps(PROFILE_STEPS, initial_timestep=DT),
                   6 * PROFILE_STEPS, "llg")
    field = host.demag_field
    execute = field._impl.exec
    for _ in range(8):
        execute()

    def standalone():
        for _ in range(PROFILE_FIELDS):
            execute()

    return dict(step=step, field=capture(standalone, PROFILE_FIELDS, "field"))


def timed(mx, name, repeats, target, toggle=False):
    sync = mx._cpp.synchronize
    sync()
    start = time.perf_counter_ns()
    world, host, subs = initial(mx, name)
    raw = dict(ms={}, first_use_ms={}, kernel_shape_zyx={})
    us = {}
    if not toggle:
        for label in FIELDS:
            time_film_operator(mx, getattr(host, label), raw, str(target), repeats, label,
                               (name, start) if label == "demag_field" else None)
        us = {k: [t*1000 for t in raw["ms"][k]] for k in FIELDS}
    us["step"] = []
    solver = world.timesolver
    solver.steps(2, initial_timestep=DT)
    energies, times = [], []
    with target.open("xb") as out:
        for _ in range(repeats):
            sync()
            start = time.perf_counter_ns()
            solver.steps(1, initial_timestep=DT)
            sync()
            us["step"].append((time.perf_counter_ns()-start)/1000)
            m = np.stack([sub.magnetization.eval() for sub in subs])
            np.save(out, m, allow_pickle=False)
            energies.append(float(host.total_energy()))
            times.append(solver.time)
    grid = host.demag_field.kernel.shape[-3:][::-1]
    result = dict(us=us, fft_xyz=grid, energy_J=energies, time_s=times)
    if not toggle:
        result["first_use_ms"] = raw["first_use_ms"][name]
    return result


def worker(args):
    variant, work, cache, index = args.worker
    folder = Path(work)
    bindings = (args.build / args.backend / variant / args.precision / "src/bindings").resolve()
    for key in tuple(os.environ):
        if key.startswith(("MUMAXPLUS_FFT_", "MUMAXPLUS_FUSE_", "MUMAXPLUS_VOLUME_",
                           "MUMAXPLUS_FILM_")):
            os.environ.pop(key)
    os.environ["MUMAXPLUS_FP_PRECISION"] = args.precision
    os.environ["MUMAXPLUS_FFT_CACHE"] = cache
    sys.path[:0] = [str(bindings), str(HERE.parents[1])]
    import mumaxplus as mx

    if ((mx.GPU_BACKEND, mx.GPU_VARIANT, mx.FP_PRECISION) != (args.backend, variant, args.precision)
            or Path(mx._cpp.__file__).resolve().parent != bindings):
        raise RuntimeError("Unexpected extension")
    device = mx._cpp.runtime_device()
    if os.getenv("MUMAXPLUS_EXPECT_DEVICE", "").casefold() not in device["name"].casefold():
        raise RuntimeError("Unexpected device")
    data = dict(variant=variant, device=device, cases={})
    for name in CASES:
        data["cases"][name] = timed(mx, name, args.repeats, folder/f"{variant}-{name}")
    info, = mx._cpp.fft_tuning_info()
    if tuple(info["selected_xy"]) != tuple(data["cases"]["odd_film"]["fft_xyz"][:2]):
        raise RuntimeError("Unexpected grid fallback")
    data["cases"]["odd_film"]["tuning"] = {k: info[k] for k in
        ("source", "policy", "cache_status", "elapsed_ms", "selected_xy")}
    if variant == "V15":
        data["toggle_order"] = ORDERS[int(index) % len(ORDERS)]
        for name, record in data["cases"].items():
            record["toggle"] = {}
            for mode in data["toggle_order"]:
                os.environ[SWITCH] = mode
                sub = timed(mx, name, 5, folder/f"{mode}-{name}", toggle=True)
                if tuple(sub["fft_xyz"]) != tuple(record["fft_xyz"]):
                    raise RuntimeError("Unexpected grid change during ablation")
                record["toggle"][mode] = sub
            os.environ.pop(SWITCH)
        for name, record in data["cases"].items():
            record["profile"] = profile(mx, name, record["fft_xyz"])
    (folder/(variant+".json")).write_text(json.dumps(data, allow_nan=False), encoding="utf8")


def compare_pair(root, name, pair, repeats, precision, keys=VARIANTS):
    a, b = (pair[v] for v in keys)
    shape = (3, *reversed(CASES[name]))
    tol, normtol = (2e-5, 2e-6) if precision == "SINGLE" else (1e-11, 1e-12)
    states, norms = [], []
    with (root/f"{keys[0]}-{name}").open("rb") as left, (root/f"{keys[1]}-{name}").open("rb") as right:
        for j in range(repeats):
            x, y = (np.load(f, allow_pickle=False) for f in (left, right))
            if (x.shape != (1, *shape) or y.shape != x.shape or not np.isfinite(x).all()
                    or not np.isfinite(y).all()):
                raise RuntimeError("Invalid magnetization")
            if (a["time_s"][j] != b["time_s"][j]
                    or not math.isclose(a["time_s"][j], (3+j)*DT, rel_tol=tol)):
                raise RuntimeError("Mismatched integration times")
            states.append(float(np.max(np.abs(x-y))))
            norms.append(float(max(np.max(np.abs(np.linalg.norm(m, axis=1)-1)) for m in (x, y))))
    e, f = (np.array(v["energy_J"]) for v in (a, b))
    peak = np.max(np.abs(e))
    if not (0 < peak < math.inf and np.isfinite(f).all()):
        raise RuntimeError("Invalid energy")
    de = float(np.max(np.abs(e-f))/peak)
    if max(states) > tol or max(norms) > normtol or de > tol:
        raise RuntimeError(f"{name} trajectory mismatch {max(states)} {max(norms)} {de}")
    errors = dict(abs_m=states, norm=norms, relative_energy=de, abs_T={}, scaled={})
    if keys != VARIANTS:
        return errors
    for label in FIELDS:
        x, y = (np.load(root/f"{v}-{name}.{label}.npy", allow_pickle=False) for v in VARIANTS)
        if (x.shape != shape or x.shape != y.shape or not np.isfinite(x).all()
                or not np.isfinite(y).all()):
            raise RuntimeError("Invalid field")
        np.testing.assert_allclose(x, y, atol=tol, rtol=tol)
        errors["abs_T"][label] = float(np.max(np.abs(x-y)))
        errors["scaled"][label] = float(np.max(np.abs(x-y)/(1+np.abs(y))))
    return errors


def compare(args):
    data = dict(backend=args.backend, precision=args.precision, variants=VARIANTS,
                n_rounds=args.rounds, repeats=args.repeats, warmups=2, dt_s=DT,
                field_batch=FILM_BATCH, profile_steps=PROFILE_STEPS,
                profile_fields=PROFILE_FIELDS, rounds=[])
    device = None
    with tempfile.TemporaryDirectory() as tmp:
        # One empty cache shared by both variants throughout this precision.
        cache = Path(tmp).resolve()/"cache"
        cache.mkdir(mode=0o700)
        for n in range(args.rounds):
            with tempfile.TemporaryDirectory(dir=tmp) as folder:
                root = Path(folder).resolve()
                order = VARIANTS[::1 if n % 2 == 0 else -1]
                runs = {}
                for v in order:
                    subprocess.run([sys.executable, "-I", "-B", str(Path(__file__).resolve()),
                                    "--backend", args.backend, "--build", str(args.build.resolve()),
                                    "--precision", args.precision, "--repeats", str(args.repeats),
                                    "--worker", v, str(root), str(cache), str(n)], check=True)
                    runs[v] = json.loads((root/(v+".json")).read_text(encoding="utf8"))
                    if device is None:
                        device = runs[v]["device"]
                        data["device"] = {k: device[k] for k in ("name", "multiprocessors", "warp_size")}
                    if device != runs[v]["device"] or runs[v]["variant"] != v:
                        raise RuntimeError("Device or variant mismatch")
                pair = dict(order=order, toggle_order=runs["V15"]["toggle_order"], cases=[])
                for name, shape in CASES.items():
                    case = {v: runs[v]["cases"][name] for v in VARIANTS}
                    case.update(shape_xyz=shape, profile=case["V15"].pop("profile"))
                    case["errors"] = compare_pair(root, name, case, args.repeats, args.precision)
                    case["toggle"] = case["V15"].pop("toggle")
                    case["toggle_errors"] = {}
                    for a, b in (("off", "packed"), ("off", "auto"), ("packed", "auto")):
                        case["toggle_errors"][a+"_"+b] = compare_pair(
                            root, name, case["toggle"], 5, args.precision, (a, b))
                    pair["cases"].append(case)
                data["rounds"].append(pair)
                print("Film", args.backend, args.precision, n+1, *order, "passed", flush=True)
    data["passed"] = True
    with args.output.open("x", encoding="utf8") as out:
        json.dump(data, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("CUDA", "METAX"), required=True)
    p.add_argument("--precision", choices=("SINGLE", "DOUBLE"), required=True)
    p.add_argument("--build", type=Path, required=True)
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--repeats", type=int, default=11)
    choice = p.add_mutually_exclusive_group(required=True)
    choice.add_argument("--worker", nargs=4, help=argparse.SUPPRESS)
    choice.add_argument("--output", type=Path)
    args = p.parse_args()
    if min(args.rounds, args.repeats) < 1:
        p.error("Positive counts required")
    if args.worker:
        worker(args)
    elif args.output.exists():
        p.error("Output already exists")
    else:
        compare(args)
