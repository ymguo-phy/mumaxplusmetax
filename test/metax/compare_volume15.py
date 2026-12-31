"""Fresh-process V14/V15 3D integration comparison with separate FFT event passes.

For each precision alternate processes and in-process switch order. Only keep
timings, energies, numerical checks and non-identifying device properties.
"""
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
VARIANTS = ("V14", "V15")
SHAPES = ((128, 64, 8), (96, 48, 12))
SWITCH = "MUMAXPLUS_VOLUME_EXCHANGE"
RK = "MUMAXPLUS_VOLUME_RK"
ORDERS = tuple(permutations(("off", "exchange", "on")))
DT = 1e-14
WARMUPS = 2
TOGGLE_REPEATS = 5
PROFILE_STEPS = 3
PROFILE_FIELDS = 8
STAGES = ("pad_us", "forward_us", "tensor_us", "inverse_us", "crop_us")


TRAJECTORY = (0, 1, 8, 32, 64, 128, 256)
LONG_DT = 1e-13


def initial(mx, shape, warmups=WARMUPS):
    nx, ny, nz = shape
    w = mx.World((3e-9,) * 3)
    w.bias_magnetic_field = (0, 0, 0.1)
    m = mx.Ferromagnet(w, mx.Grid(shape))
    m.alpha, m.gamma, m.aex, m.msat = 0.05, 1.7595e11, 13e-12, 8e5
    z, y, x = np.ogrid[:nz, :ny, :nx]
    phase = 2*np.pi * (x/nx + y/ny + z/nz)
    u = np.stack((np.cos(phase)+0.3, np.sin(phase), 0.2 + 0.1*np.sin(2*phase)))
    m.magnetization = u / np.linalg.norm(u, axis=0)
    solver = w.timesolver
    solver.set_method("DormandPrince")
    solver.adaptive_timestep = False
    if warmups:
        solver.steps(warmups, initial_timestep=DT)
    return w, m, solver


def trajectory(mx, target):
    """Independent run without the two warmup steps, outside all timing windows."""
    w, m, solver = initial(mx, SHAPES[0], warmups=0)
    previous = 0
    with target.open("xb") as f:
        for step in TRAJECTORY:
            if step != previous:
                solver.steps(step - previous, initial_timestep=LONG_DT)
            previous = step
            np.save(f, [solver.time, m.total_energy()], allow_pickle=False)
            np.save(f, m.magnetization.eval(), allow_pickle=False)


def check_trajectory(folder, tol):
    rows = []
    with (folder/"long-V14").open("rb") as a, (folder/"long-V15").open("rb") as b:
        for step in TRAJECTORY:
            (ta, ea), (tb, eb) = (np.load(f, allow_pickle=False) for f in (a, b))
            x, y = (np.load(f, allow_pickle=False) for f in (a, b))
            if (x.shape != (3, *reversed(SHAPES[0])) or x.shape != y.shape or
                    not np.isfinite(x).all() or not np.isfinite(y).all() or
                    ta != tb or not math.isclose(ta, step * LONG_DT, rel_tol=tol)):
                raise RuntimeError("Invalid 3D trajectory")
            rows.append(dict(step=step, time_s=float(ta), v14_J=float(ea), v15_J=float(eb),
                             max_abs_m=float(np.max(np.abs(x-y))),
                             max_norm_error=float(np.max(abs(np.linalg.norm(y, axis=0)-1)))))
        if a.read(1) or b.read(1):
            raise RuntimeError("Trailing trajectory entries")
    peak = max(abs(r["v14_J"]) for r in rows)
    for r in rows:
        r["energy_error"] = abs(r["v14_J"] - r["v15_J"]) / peak
        if not all(0 <= r[k] <= tol for k in ("energy_error", "max_abs_m", "max_norm_error")):
            raise RuntimeError(f"Trajectory tolerance exceeded {r}")
    return rows


def timed(mx, shape, count, path):
    w, m, solver = initial(mx, shape)
    sync = mx._cpp.synchronize
    samples = []
    with path.open("xb") as f:
        for _ in range(count):
            sync()
            start = time.perf_counter_ns()
            solver.steps(1, initial_timestep=DT)
            sync()
            us = (time.perf_counter_ns() - start) / 1000
            samples.append(dict(us=us, energy_J=float(m.total_energy()), time_s=solver.time))
            np.save(f, m.magnetization.eval(), allow_pickle=False)
    return samples


def profile(mx, shape):
    # No profiling, field readbacks or energy queries inside the timed step loop.
    w, m, solver = initial(mx, shape)
    cpp = mx._cpp

    def capture(action, count, mode):
        cpp.synchronize()
        cpp.fft_profile_start()
        try:
            action()
        finally:
            rows = cpp.fft_profile_stop()
        if len(rows) != count:
            raise RuntimeError(f"Expected {count} {mode} events, got {len(rows)}")
        for row in rows:
            if row["fused_exchange"] != (mode == "llg"):
                raise RuntimeError(f"Unexpected exchange dispatch {row}")
            if row["mode"] != mode or tuple(row["fft_xyz"]) != tuple(2*n for n in shape):
                raise RuntimeError(f"Incorrect FFT path {row}")
            if (any(not math.isfinite(row[k]) or row[k] < 0 for k in STAGES)
                    or min(row["forward_us"], row["inverse_us"]) <= 0):
                raise RuntimeError(f"Invalid GPU event duration {row}")
        return rows

    step = capture(lambda: solver.steps(PROFILE_STEPS, initial_timestep=DT),
                   PROFILE_STEPS * 6, "llg")
    field = m.demag_field
    execute = field._impl.exec
    for _ in range(8):
        execute()

    def standalone():
        for _ in range(PROFILE_FIELDS):
            execute()

    return dict(step=step, field=capture(standalone, PROFILE_FIELDS, "field"))


def worker(args):
    variant, index, folder = args.worker
    folder = Path(folder)
    bindings = (args.build / args.backend / variant / args.precision / "src/bindings").resolve()
    for name in ("FFT_RANK", "FFT_TENSOR", "FFT_PADDING", "FFT_TUNE", "FFT_CACHE",
                 "FFT_VOLUME", "FUSE_LLG", "VOLUME_EXCHANGE", "VOLUME_RK"):
        os.environ.pop("MUMAXPLUS_" + name, None)
    os.environ["MUMAXPLUS_FP_PRECISION"] = args.precision
    sys.path[:0] = [str(bindings), str(HERE.parents[1])]
    import mumaxplus as mx

    if ((mx.GPU_BACKEND, mx.GPU_VARIANT, mx.FP_PRECISION) != (args.backend, variant, args.precision)
            or Path(mx._cpp.__file__).resolve().parent != bindings):
        raise RuntimeError("Unexpected extension")
    device = mx._cpp.runtime_device()
    if os.getenv("MUMAXPLUS_EXPECT_DEVICE", "").casefold() not in device["name"].casefold():
        raise RuntimeError("Unexpected device")
    data = dict(variant=variant, device=device, cases=[])
    # Both primary measurements finish before any diagnostic work.
    for i, shape in enumerate(SHAPES):
        rows = timed(mx, shape, args.repeats, folder/f"{variant}-{i}")
        data["cases"].append(dict(shape_xyz=shape, samples=rows))
    if variant == "V15":
        order = ORDERS[int(index) % len(ORDERS)]
        data["toggle_order"] = order
        for i, shape in enumerate(SHAPES):
            case = data["cases"][i]
            for name in order:
                os.environ[SWITCH] = "0" if name == "off" else "1"
                os.environ[RK] = "1" if name == "on" else "0"
                case[name] = timed(mx, shape, TOGGLE_REPEATS, folder/f"{name}-{i}")
            os.environ.pop(SWITCH)
            os.environ.pop(RK)
        for shape, case in zip(SHAPES, data["cases"]):
            case["profile"] = profile(mx, shape)
    if int(index) == 0:
        trajectory(mx, folder/("long-"+variant))
    if mx._cpp.fft_tuning_info():
        raise RuntimeError("Unexpected film grid tuning in a 3D run")
    (folder/(variant+".json")).write_text(json.dumps(data, allow_nan=False), encoding="utf8")


def check_pair(folder, i, names, samples, tol):
    shape = (3, *reversed(SHAPES[i]))
    rows = []
    with (folder/f"{names[0]}-{i}").open("rb") as a, (folder/f"{names[1]}-{i}").open("rb") as b:
        for j, (left, right) in enumerate(zip(*samples)):
            x, y = (np.load(f, allow_pickle=False) for f in (a, b))
            if (x.shape != shape or y.shape != shape or not np.isfinite(x).all()
                    or not np.isfinite(y).all() or not np.any(x)):
                raise RuntimeError("Invalid magnetization")
            if (left["time_s"] != right["time_s"]
                    or not math.isclose(left["time_s"], (WARMUPS+j+1)*DT, rel_tol=tol)):
                raise RuntimeError("Mismatched integration times")
            dm = float(np.max(np.abs(x-y)))
            de = abs((left["energy_J"]-right["energy_J"])/left["energy_J"])
            norm = float(max(np.max(np.abs(np.linalg.norm(m, axis=0)-1)) for m in (x, y)))
            if not (dm <= tol and de <= tol and norm <= tol):
                raise RuntimeError(f"{names} {shape} step {j+1} errors {dm}, {de}, {norm}")
            rows.append({names[0]: left, names[1]: right, "max_abs_m": dm,
                         "max_norm_error": norm, "relative_energy": de})
        if a.read(1) or b.read(1):
            raise RuntimeError("Unexpected extra trajectory samples")
    return rows


def compare(args):
    data = dict(backend=args.backend, precision=args.precision, variants=VARIANTS,
                n_rounds=args.rounds, repeats=args.repeats, warmups=WARMUPS, dt_s=DT,
                toggle_repeats=TOGGLE_REPEATS, profile_steps=PROFILE_STEPS,
                profile_fields=PROFILE_FIELDS, rounds=[])
    tol = 2e-5 if args.precision == "SINGLE" else 1e-11
    device = None
    for n in range(args.rounds):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            order = VARIANTS[::1 if n % 2 == 0 else -1]
            runs = {}
            for v in order:
                subprocess.run([sys.executable, "-I", "-B", str(Path(__file__).resolve()),
                                "--backend", args.backend, "--build", str(args.build.resolve()),
                                "--precision", args.precision, "--repeats", str(args.repeats),
                                "--worker", v, str(n), str(root)], check=True)
                runs[v] = json.loads((root/(v+".json")).read_text(encoding="utf8"))
                if device is None:
                    device = runs[v]["device"]
                    data["device"] = {k: device[k] for k in ("name", "multiprocessors", "warp_size")}
                if device != runs[v]["device"] or runs[v]["variant"] != v:
                    raise RuntimeError("Device or variant mismatch")
            if n == 0:
                data["trajectory"] = check_trajectory(root, tol)
            toggle_order = runs["V15"]["toggle_order"]
            pair = dict(order=order, toggle_order=toggle_order, cases=[])
            for i, shape in enumerate(SHAPES):
                a, b = (runs[v]["cases"][i] for v in VARIANTS)
                if not a["shape_xyz"] == b["shape_xyz"] == list(shape):
                    raise RuntimeError("Unexpected shape")
                main = check_pair(root, i, VARIANTS, (a["samples"], b["samples"]), tol)
                case = dict(shape_xyz=shape, main=main, profile=b["profile"])
                for label, left, right in (("toggle", "off", "on"),
                                           ("exchange", "off", "exchange"),
                                           ("rk", "exchange", "on")):
                    case[label] = check_pair(root, i, (left, right), (b[left], b[right]), tol)
                pair["cases"].append(case)
            data["rounds"].append(pair)
            print("3D", args.backend, args.precision, n+1, *order, "passed", flush=True)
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
    choice.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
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
