"""Paired V18/V19 experiments and fixed-grid FFT decomposition controls.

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
from compare_fft17 import CONTROL, EVENTS, compare_samples, profile

VARIANTS = ("V18", "V19")
SHAPES = ((96, 48, 12), (128, 64, 16), (128, 64, 8),
          (512, 256, 1), (128, 64, 12), (96, 48, 16))
SPLIT = "MUMAXPLUS_FFT_SPLIT"
FFT8 = "MUMAXPLUS_FFT8"


def split_info(mx):
    info = mx._cpp.fft_split_info()
    if mx.GPU_VARIANT == "V18":
        info.setdefault("cache_status", "unsupported")
        info.setdefault("validation_ms", 0.0)
    return info


def timed(mx, shape, repeats, path, tol, control=False):
    sync = mx._cpp.synchronize
    plan = {"before": mx._cpp.fft_plan_info()} if not control else {}
    model, result = prepare(mx, shape)
    world, magnet, solver, field = model
    if not control:
        plan["first"] = mx._cpp.fft_plan_info()
    result["split"] = split_info(mx)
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
    result["second_split"] = split_info(mx)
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
    modes = ("native", "tiled", "fused")
    orders = tuple(permutations(modes))
    order = orders[index % len(orders)]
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


def compare_fft8(mx, shape, index, grid, folder, tol):
    """Isolate the eight-layer implementation, always using fused plans."""
    order = ("legacy", "auto")[::1 if index % 2 == 0 else -1]
    runs = {}
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        try:
            os.environ[SPLIT] = "fused"
            for policy in order:
                os.environ[FFT8] = policy
                run = timed(mx, shape, CONTROL, Path(tmp)/policy, tol, control=True)
                if (run["fft_xyz"] != grid or run["split"]["selected"] != "fused"
                        or run["split"]["fft8"] != policy):
                    raise RuntimeError("Expected matched eight-layer fused plans")
                runs[policy] = run
        finally:
            os.environ.pop(FFT8, None)
            os.environ.pop(SPLIT, None)
        errors = compare_samples(Path(tmp)/"legacy", Path(tmp)/"auto", shape,
                                 runs["legacy"], runs["auto"], CONTROL, tol)
    return dict(order=order, runs=runs, errors=errors)


def compare_trajectory(folder, i, shape, tol):
    rows = []
    with (folder/f"V18-long-{i}").open("rb") as a, (folder/f"V19-long-{i}").open("rb") as b:
        for step in TRAJECTORY:
            (ta, ea), (tb, eb) = (np.load(f, allow_pickle=False) for f in (a, b))
            x, y = (np.load(f, allow_pickle=False) for f in (a, b))
            if (x.shape != (3, *reversed(shape)) or y.shape != x.shape
                    or not np.isfinite(x).all() or not np.isfinite(y).all()
                    or not np.isfinite([ea, eb]).all() or ta != tb
                    or not math.isclose(ta, step * DT, rel_tol=tol)):
                raise RuntimeError("Invalid trajectory")
            rows.append(dict(step=step, time_s=float(ta), v18_J=float(ea), v19_J=float(eb),
                             abs_m=float(np.max(np.abs(x-y))),
                             norm=float(max(np.max(abs(np.linalg.norm(m, axis=0)-1))
                                            for m in (x, y)))))
        if a.read(1) or b.read(1):
            raise RuntimeError("Trailing trajectory samples")
    peak = max(abs(row["v18_J"]) for row in rows)
    for row in rows:
        row["relative_energy"] = abs(row["v18_J"]-row["v19_J"])/peak
        if max(row["relative_energy"], row["abs_m"], row["norm"]) > tol:
            raise RuntimeError(f"256-step check failed {shape}: {row}")
    return rows


def worker(args, tol):
    variant, index, folder, cache = args.worker
    folder = Path(folder)
    bindings = (args.build / args.backend / variant / args.precision / "src/bindings").resolve()
    for key in tuple(os.environ):
        if key == FFT8 or key.startswith(("MUMAXPLUS_FFT_", "MUMAXPLUS_FUSE_",
                                         "MUMAXPLUS_VOLUME_", "MUMAXPLUS_FILM_")):
            os.environ.pop(key)
    os.environ["MUMAXPLUS_FP_PRECISION"] = args.precision
    Path(cache).mkdir(parents=True, exist_ok=True)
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
    # Run controls only after all steady-state samples, and restore automatic
    # mode before the independent long trajectories.
    for i, (shape, result) in enumerate(zip(SHAPES, data["cases"])):
        if i < 3 or (variant == "V19" and shape[2] != 1):
            result["control"] = controls(mx, shape, int(index), result["fft_xyz"], folder, tol)
    if variant == "V19":
        case = data["cases"][2]
        case["fft8"] = compare_fft8(mx, SHAPES[2], int(index), case["fft_xyz"], folder, tol)
    if int(index) == args.rounds - 1:
        for i, shape in enumerate(SHAPES[:3]):
            case = data["cases"][i]
            trajectory(mx, folder/f"{variant}-long-{i}", shape, case["fft_xyz"])
            case["trajectory_split"] = split_info(mx)
    (folder/(variant+".json")).write_text(json.dumps(data, allow_nan=False), encoding="utf8")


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
                    errors = compare_samples(root/f"V18-{i}", root/f"V19-{i}", shape,
                                             a, b, args.repeats, tol)
                    if n == args.rounds - 1 and shape in SHAPES[:3]:
                        errors["trajectory"] = compare_trajectory(root, i, shape, tol)
                    pair["cases"].append(dict(shape_xyz=shape, V18=a, V19=b, errors=errors))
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
