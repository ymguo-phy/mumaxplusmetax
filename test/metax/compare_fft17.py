"""Paired V16/V17 experiments and fixed-grid FFT decomposition controls.

Start each version in a fresh process per round, alternating their order.
Each version starts with its own empty disk cache. Timed field and solver
calls never include diagnostics, energy reads, copying to host or profiling.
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

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from compare_fft16 import (BATCH, CLOCK, DT, TRAJECTORY, WARMUPS, field_difference,
                           measure_field, prepare, trajectory, tuning)
from compare_volume15 import STAGES

VARIANTS = ("V16", "V17")
FIXED = ((128, 64, 8), (96, 48, 12), (512, 256, 1), (128, 64, 16))
SHAPES = FIXED + ((105, 63, 9),)
SPLIT = "MUMAXPLUS_FFT_SPLIT"
CONTROL = 9
EVENTS = 8


def profile(mx, field, grid):
    """Separate field-only pass with device timestamps between stages."""
    mx._cpp.synchronize()
    mx._cpp.fft_profile_start(EVENTS)
    try:
        for _ in range(EVENTS):
            field._impl.exec()
    finally:
        rows = mx._cpp.fft_profile_stop()
    if len(rows) != EVENTS or any(r["mode"] != "field" or
                                 tuple(r["fft_xyz"]) != grid for r in rows):
        raise RuntimeError("Unexpected FFT profile")
    return {k: [r[k] for r in rows] for k in STAGES}


def timed(mx, shape, repeats, path, tol, control=False):
    sync = mx._cpp.synchronize
    plan = {"before": mx._cpp.fft_plan_info()} if not control else {}
    model, result = prepare(mx, shape)
    world, magnet, solver, field = model
    if not control:
        plan["first"] = mx._cpp.fft_plan_info()
    if mx.GPU_VARIANT == "V17" and shape in FIXED:
        result["split"] = mx._cpp.fft_split_info()
    result["us"] = {"field": measure_field(mx, field, repeats), "step": []}
    reference = field.eval()
    result.update(energy_J=[], time_s=[])
    solver.steps(WARMUPS, initial_timestep=DT)
    with path.open("xb") as out:
        np.save(out, reference, allow_pickle=False)
        for _ in range(repeats):
            sync()
            start = CLOCK()
            solver.steps(1, initial_timestep=DT)
            sync()
            result["us"]["step"].append((CLOCK() - start)/1000)
            result["energy_J"].append(float(magnet.total_energy()))
            result["time_s"].append(solver.time)
            np.save(out, magnet.magnetization.eval(), allow_pickle=False)

    result["fft_xyz"] = field.kernel.shape[-3:][::-1]
    if "split" in result:
        info = result["split"]
        mode = os.getenv(SPLIT, "auto")
        if info["requested"] != mode or tuple(info["fft_xyz"]) != result["fft_xyz"]:
            raise RuntimeError("Unexpected FFT split record")
    if control:
        result["events"] = profile(mx, field, result["fft_xyz"])
        return result

    # Revisit the first model after the second has used (possibly shared)
    # FFT buffers. Neither check is part of the timed first-use total.
    final = field.eval()
    second, times = prepare(mx, shape)
    result["second_first_use_ms"] = times["first_use_ms"]
    plan["second"] = mx._cpp.fft_plan_info()
    result["plan"] = plan
    if "split" in result:
        result["second_split"] = mx._cpp.fft_split_info()
    result["tuning"] = tuning(mx, shape)
    result["second_abs_T"], result["second_scaled"] = field_difference(
        reference, second[3].eval(), shape, tol)
    result["revisit_abs_T"], result["revisit_scaled"] = field_difference(
        final, field.eval(), shape, tol)
    if result["fft_xyz"] != second[3].kernel.shape[-3:][::-1]:
        raise RuntimeError("FFT grid changed within a matched model pair")
    return result


def controls(mx, shape, index, grid, folder, tol):
    """Use a new model per policy, on the same device and identically sized FFTs."""
    modes = ("native", "tiled", "strided")
    if shape == FIXED[0]:
        # Keep each native/candidate order balanced over six rounds.
        order = (("native", "tiled", "fused", "strided"),
                 ("strided", "fused", "tiled", "native"),
                 ("tiled", "strided", "native", "fused"),
                 ("fused", "native", "strided", "tiled"),
                 ("strided", "native", "fused", "tiled"),
                 ("tiled", "fused", "native", "strided"))[index % 6]
    else:
        order = tuple(permutations(modes))[index % 6]
    runs = {}
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        try:
            for mode in order:
                os.environ[SPLIT] = mode
                run = timed(mx, shape, CONTROL, Path(tmp)/mode, tol, control=True)
                if run["fft_xyz"] != grid:
                    raise RuntimeError("Decomposition changed FFT grid")
                runs[mode] = run
        finally:
            os.environ.pop(SPLIT, None)
        for mode in order:
            if mode != "native":
                runs[mode]["errors"] = compare_samples(
                    Path(tmp)/"native", Path(tmp)/mode, shape, runs["native"], runs[mode],
                    CONTROL, tol)
    return dict(order=order, runs=runs)


def compare_trajectory(folder, i, shape, tol):
    rows = []
    with (folder/f"V16-long-{i}").open("rb") as a, (folder/f"V17-long-{i}").open("rb") as b:
        for step in TRAJECTORY:
            (ta, ea), (tb, eb) = (np.load(f, allow_pickle=False) for f in (a, b))
            x, y = (np.load(f, allow_pickle=False) for f in (a, b))
            if (x.shape != (3, *reversed(shape)) or y.shape != x.shape
                    or not np.isfinite(x).all() or not np.isfinite(y).all()
                    or not np.isfinite([ea, eb]).all() or ta != tb
                    or not math.isclose(ta, step * DT, rel_tol=tol)):
                raise RuntimeError("Invalid trajectory")
            rows.append(dict(step=step, time_s=float(ta), v16_J=float(ea), v17_J=float(eb),
                             abs_m=float(np.max(np.abs(x-y))),
                             norm=float(max(np.max(abs(np.linalg.norm(m, axis=0)-1))
                                            for m in (x, y)))))
        if a.read(1) or b.read(1):
            raise RuntimeError("Trailing trajectory samples")
    peak = max(abs(row["v16_J"]) for row in rows)
    for row in rows:
        row["relative_energy"] = abs(row["v16_J"]-row["v17_J"])/peak
        if max(row["relative_energy"], row["abs_m"], row["norm"]) > tol:
            raise RuntimeError(f"256-step check failed {shape}: {row}")
    return rows


def worker(args, tol):
    variant, index, folder, cache = args.worker
    folder = Path(folder)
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
    data = dict(variant=variant, device=device, cases=[])
    for i, shape in enumerate(SHAPES):
        result = timed(mx, shape, args.repeats, folder/f"{variant}-{i}", tol)
        data["cases"].append(result)
    if variant == "V17":
        for shape, result in zip(FIXED, data["cases"]):
            result["control"] = controls(mx, shape, int(index), result["fft_xyz"], folder, tol)
    if int(index) == args.rounds - 1:
        for i, shape in enumerate(SHAPES):
            if shape in FIXED[:3]:
                case = data["cases"][i]
                trajectory(mx, folder/f"{variant}-long-{i}", shape, case["fft_xyz"])
                if variant == "V17":
                    case["trajectory_split"] = mx._cpp.fft_split_info()
    (folder/(variant+".json")).write_text(json.dumps(data, allow_nan=False), encoding="utf8")


def compare_samples(left_path, right_path, shape, a, b, count, tol):
    states, norms = [], []
    with left_path.open("rb") as left, right_path.open("rb") as right:
        x, y = (np.load(f, allow_pickle=False) for f in (left, right))
        field_abs, scaled = field_difference(y, x, shape, tol)
        for j in range(count):
            x, y = (np.load(f, allow_pickle=False) for f in (left, right))
            if (x.shape != (3, *reversed(shape)) or y.shape != x.shape
                    or not np.isfinite(x).all() or not np.isfinite(y).all()):
                raise RuntimeError("Invalid magnetization")
            if (a["time_s"][j] != b["time_s"][j]
                    or not math.isclose(a["time_s"][j], (j+1+WARMUPS)*DT, rel_tol=tol)):
                raise RuntimeError("Mismatched integration times")
            states.append(float(np.max(np.abs(x-y))))
            norms.append(float(max(np.max(abs(np.linalg.norm(m, axis=0)-1)) for m in (x, y))))
        if left.read(1) or right.read(1):
            raise RuntimeError("Unexpected extra samples")
    e, f = (np.array(r["energy_J"]) for r in (a, b))
    peak = np.max(np.abs(e))
    if not (0 < peak < math.inf and np.isfinite(f).all()):
        raise RuntimeError("Invalid total energy")
    de = float(np.max(np.abs(e-f))/peak)
    if not max(max(states), max(norms), de) <= tol:
        raise RuntimeError(f"{shape} trajectory differs: {max(states)} {max(norms)} {de}")
    return dict(abs_m=states, norm=norms, relative_energy=de, max_abs_T=field_abs, scaled=scaled)


def compare(args, tol):
    data = dict(backend=args.backend, precision=args.precision, variants=VARIANTS,
                n_rounds=args.rounds, repeats=args.repeats, warmups=WARMUPS, dt_s=DT,
                field_batch=BATCH, control_repeats=CONTROL, event_count=EVENTS, rounds=[])
    device = None
    with tempfile.TemporaryDirectory() as tmp:
        cache = Path(tmp).resolve() / "cache"
        for n in range(args.rounds):
            with tempfile.TemporaryDirectory(dir=tmp) as folder:
                root = Path(folder).resolve()
                order = VARIANTS[::1 if n % 2 == 0 else -1]
                runs = {}
                for variant in order:
                    subprocess.run([sys.executable, "-I", "-B", str(Path(__file__).resolve()),
                                    "--backend", args.backend, "--build", str(args.build.resolve()),
                                    "--precision", args.precision, "--repeats", str(args.repeats),
                                    "--rounds", str(args.rounds),
                                    "--worker", variant, str(n), str(root), str(cache/variant)], check=True)
                    run = json.loads((root/(variant+".json")).read_text(encoding="utf8"))
                    if device is None:
                        device = run["device"]
                        data["device"] = {k: device[k] for k in ("name", "multiprocessors", "warp_size")}
                    if device != run["device"] or run["variant"] != variant:
                        raise RuntimeError("Device or variant mismatch")
                    runs[variant] = run["cases"]
                pair = dict(order=order, cases=[])
                for i, shape in enumerate(SHAPES):
                    a, b = (runs[v][i] for v in VARIANTS)
                    errors = compare_samples(root/f"V16-{i}", root/f"V17-{i}", shape,
                                             a, b, args.repeats, tol)
                    if n == args.rounds - 1 and shape in FIXED[:3]:
                        errors["trajectory"] = compare_trajectory(root, i, shape, tol)
                    pair["cases"].append(dict(shape_xyz=shape, V16=a, V17=b, errors=errors))
                data["rounds"].append(pair)
                print("FFT", args.backend, args.precision, n+1, *order, "passed", flush=True)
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
    if args.output and args.output.exists():
        p.error("Output already exists")
    (worker if args.worker else compare)(args, 2e-5 if args.precision == "SINGLE" else 1e-11)
