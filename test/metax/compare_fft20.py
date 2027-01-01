"""Paired V19/V20 experiments and fixed-grid FFT decomposition controls.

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
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from compare_fft16 import (BATCH, CLOCK, DT, TRAJECTORY, WARMUPS, field_difference,
                           measure_field, prepare, trajectory, tuning)
from compare_fft17 import CONTROL, EVENTS, compare_samples, profile
from compare_volume15 import STAGES

VARIANTS = ("V19", "V20")
SHAPES = ((96, 48, 12), (128, 64, 16), (128, 64, 8),
          (512, 256, 1), (128, 64, 12), (96, 48, 16))
SPLIT = "MUMAXPLUS_FFT_SPLIT"
FFT8 = "MUMAXPLUS_FFT8"
FILM_RK = "MUMAXPLUS_FILM_RK"
FILM_STEPS = 3
REPLAYS = ("fresh", "expired", "replay")
AGE_DAYS = 7


def film_step_events(mx, solver, grid):
    """Profile the six FFT calls per fixed DP step, outside the timed samples."""
    mx._cpp.synchronize()
    count = FILM_STEPS * 6
    mx._cpp.fft_profile_start(count)
    try:
        solver.steps(FILM_STEPS, initial_timestep=DT)
    finally:
        rows = mx._cpp.fft_profile_stop()
    if len(rows) != count or any(r["mode"] != "llg" or not r["fused_exchange"]
                                 or tuple(r["fft_xyz"]) != grid for r in rows):
        raise RuntimeError("Unexpected thin-film torque profile")
    return {k: [r[k] for r in rows] for k in STAGES}


def timed(mx, shape, repeats, path, tol, control=False):
    sync = mx._cpp.synchronize
    plan = {"before": mx._cpp.fft_plan_info()} if not control else {}
    model, result = prepare(mx, shape)
    world, magnet, solver, field = model
    if not control:
        plan["first"] = mx._cpp.fft_plan_info()
    result["split"] = mx._cpp.fft_split_info()
    result["us"] = {"field": measure_field(mx, field, repeats), "step": []}
    reference = field.eval()
    result.update(energy_J=[], time_s=[])
    if mx.GPU_VARIANT == "V20":
        before = mx._cpp.film_rk_steps()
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

    if mx.GPU_VARIANT == "V20":
        result["film_rk_steps"] = mx._cpp.film_rk_steps() - before
    result["fft_xyz"] = field.kernel.shape[-3:][::-1]
    info = result["split"]
    mode = os.getenv(SPLIT, "auto")
    if info["requested"] != mode or tuple(info["fft_xyz"]) != result["fft_xyz"]:
        raise RuntimeError("Unexpected FFT split record")
    if control:
        result["events"] = profile(mx, field, result["fft_xyz"])
        if FILM_RK in os.environ:
            result["film_rk"] = os.environ[FILM_RK]
            result["step_events"] = film_step_events(mx, solver, result["fft_xyz"])
        return result

    # Revisit the first model after the second has used (possibly shared)
    # FFT buffers. Neither check is part of the timed first-use total.
    final = field.eval()
    second, times = prepare(mx, shape)
    result["second_first_use_ms"] = times["first_use_ms"]
    plan["second"] = mx._cpp.fft_plan_info()
    result["plan"] = plan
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


def compare_film(mx, index, case, folder, tol):
    """Keep the automatic FFT decision fixed. Switch only the FP32 film RK policy."""
    order = ("0", "1")[::1 if index % 2 == 0 else -1]
    shape = SHAPES[3]
    runs = {}
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        try:
            for policy in order:
                os.environ[FILM_RK] = policy
                run = timed(mx, shape, CONTROL, Path(tmp)/policy, tol, control=True)
                if (run["fft_xyz"] != case["fft_xyz"]
                        or run["split"]["selected"] != case["split"]["selected"]
                        or run["split"]["source"] != "memory"):
                    raise RuntimeError("Different FFT decision in film RK comparison")
                runs[policy] = run
        finally:
            os.environ.pop(FILM_RK, None)
        errors = compare_samples(Path(tmp)/"0", Path(tmp)/"1", shape, runs["0"], runs["1"],
                                 CONTROL, tol)
    return dict(order=order, runs=runs, errors=errors)


def compare_trajectory(folder, i, shape, tol):
    rows = []
    with (folder/f"V19-long-{i}").open("rb") as a, (folder/f"V20-long-{i}").open("rb") as b:
        for step in TRAJECTORY:
            (ta, ea), (tb, eb) = (np.load(f, allow_pickle=False) for f in (a, b))
            x, y = (np.load(f, allow_pickle=False) for f in (a, b))
            if (x.shape != (3, *reversed(shape)) or y.shape != x.shape
                    or not np.isfinite(x).all() or not np.isfinite(y).all()
                    or not np.isfinite([ea, eb]).all() or ta != tb
                    or not math.isclose(ta, step * DT, rel_tol=tol)):
                raise RuntimeError("Invalid trajectory")
            rows.append(dict(step=step, time_s=float(ta), v19_J=float(ea), v20_J=float(eb),
                             abs_m=float(np.max(np.abs(x-y))),
                             norm=float(max(np.max(abs(np.linalg.norm(m, axis=0)-1))
                                            for m in (x, y)))))
        if a.read(1) or b.read(1):
            raise RuntimeError("Trailing trajectory samples")
    peak = max(abs(row["v19_J"]) for row in rows)
    for row in rows:
        row["relative_energy"] = abs(row["v19_J"]-row["v20_J"])/peak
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
    if index in REPLAYS:
        # No timing from these intentional cache interventions enters the main runs.
        for i, shape in enumerate(SHAPES):
            model, result = prepare(mx, shape)
            result["split"] = mx._cpp.fft_split_info()
            with (folder/f"V20-{i}").open("rb") as samples:
                ref = np.load(samples, allow_pickle=False)
            result["abs_T"], result["scaled"] = field_difference(model[3].eval(), ref, shape, tol)
            data["cases"].append(result)
            del model
        (folder/(index+".json")).write_text(json.dumps(data, allow_nan=False), encoding="utf8")
        return
    for i, shape in enumerate(SHAPES):
        result = timed(mx, shape, args.repeats, folder/f"{variant}-{i}", tol)
        data["cases"].append(result)
    # Run controls only after all steady-state samples, and restore automatic
    # mode before the independent long trajectories.
    for i, (shape, result) in enumerate(zip(SHAPES, data["cases"])):
        if i < 3 or (variant == "V20" and shape[2] != 1):
            result["control"] = controls(mx, shape, int(index), result["fft_xyz"], folder, tol)
    if variant == "V20":
        case = data["cases"][2]
        case["fft8"] = compare_fft8(mx, SHAPES[2], int(index), case["fft_xyz"], folder, tol)
        if args.precision == "SINGLE":
            case = data["cases"][3]
            case["film_rk"] = compare_film(mx, int(index), case, folder, tol)
    if int(index) == args.rounds - 1:
        for i, shape in enumerate(SHAPES[:4]):
            case = data["cases"][i]
            if variant == "V20":
                before = mx._cpp.film_rk_steps()
            trajectory(mx, folder/f"{variant}-long-{i}", shape, case["fft_xyz"])
            if variant == "V20":
                case["trajectory_hits"] = mx._cpp.film_rk_steps() - before
            case["trajectory_split"] = mx._cpp.fft_split_info()
    (folder/(variant+".json")).write_text(json.dumps(data, allow_nan=False), encoding="utf8")


def launch(args, variant, index, root, cache):
    subprocess.run([sys.executable, "-I", "-B", str(Path(__file__).resolve()),
                    "--backend", args.backend, "--build", str(args.build.resolve()),
                    "--precision", args.precision, "--repeats", str(args.repeats),
                    "--rounds", str(args.rounds), "--worker", variant, str(index),
                    str(root), str(cache)], check=True)
    stem = index if index in REPLAYS else variant
    return json.loads((root/(stem+".json")).read_text(encoding="utf8"))


def stale_strided(raw):
    """One synthetic decision for grid A. Never touch a user or benchmark cache."""
    lines = raw.split(b"\n", 1)[1].splitlines(keepends=True)
    lines[1] = b"strided none " + lines[1].split()[2] + b"\n"
    pos, = [i for i, line in enumerate(lines[2:], 2) if line.startswith(b"strided ")]
    lines[pos] = b"strided 0.001\n"
    payload = b"".join(lines)
    h = 14695981039346656037
    for byte in payload:
        h = (h ^ byte) * 1099511628211 % (1 << 64)
    return f"{h:x}\n".encode() + payload


def recheck(args, root, cache, device):
    """Exercise refresh in three new interpreters after the last timed sample."""
    original = {p.name: p.read_bytes() for p in cache.glob("route20-*.fft")}
    if len(original) != len(SHAPES):
        raise RuntimeError("Missing V20 route records for recheck")
    trial = root/"scratch-routes"
    trial.mkdir()
    for name, raw in original.items():
        if b"|pad=192x96x24|" in raw:
            raw = stale_strided(raw)
        (trial/name).write_bytes(raw)
    passes = {}
    for phase in REPLAYS:
        if phase == "expired":
            old = time.time() - AGE_DAYS*86400
            for name in original:
                os.utime(trial/name, (old, old))
        before = {name: (trial/name).read_bytes() for name in original}
        run = launch(args, "V20", phase, root, trial)
        if device != run["device"] or run["variant"] != "V20":
            raise RuntimeError("Device or variant mismatch during recheck")
        if phase != "expired" and any((trial/k).read_bytes() != v for k, v in before.items()):
            raise RuntimeError("Unexpected cache write on fresh replay")
        passes[phase] = run["cases"]
    if any((cache/name).read_bytes() != raw for name, raw in original.items()):
        raise RuntimeError("Original cache changed during recheck")
    return dict(age_days=AGE_DAYS, synthetic_grid=SHAPES[0], synthetic_strided_us=0.001,
                passes=passes)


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
                    run = launch(args, variant, n, root, cache/variant)
                    if device is None:
                        device = run["device"]
                        data["device"] = {k: device[k] for k in ("name", "multiprocessors", "warp_size")}
                    if device != run["device"] or run["variant"] != variant:
                        raise RuntimeError("Device or variant mismatch")
                    runs[variant] = run["cases"]
                pair = dict(order=order, cases=[])
                for i, shape in enumerate(SHAPES):
                    a, b = (runs[v][i] for v in VARIANTS)
                    errors = compare_samples(root/f"V19-{i}", root/f"V20-{i}", shape,
                                             a, b, args.repeats, tol)
                    if n == args.rounds - 1 and shape in SHAPES[:4]:
                        errors["trajectory"] = compare_trajectory(root, i, shape, tol)
                    pair["cases"].append(dict(shape_xyz=shape, V19=a, V20=b, errors=errors))
                data["rounds"].append(pair)
                print("FFT", args.backend, args.precision, n+1, *order, "passed", flush=True)
                if n == args.rounds - 1:
                    data["recheck"] = recheck(args, root, cache/"V20", device)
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
