"""Fresh-process V15/V16 FFT, first use, DP step and live plan reuse comparisons.

One empty disk cache per run is shared between successive V16 processes.
Plan diagnostics are captured outside timed intervals. Raw fields and states
are compared across processes before the temporary directory is removed.
"""
import argparse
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
from compare_volume15 import DT, TRAJECTORY, WARMUPS, initial


VARIANTS = ("V15", "V16")
FIXED = ((128, 64, 8), (96, 48, 12), (512, 256, 1))
TUNED = ((105, 63, 9), (98, 56, 12))
SHAPES = FIXED + TUNED
BATCH = 8
CONTROL = 5
PLAN = "MUMAXPLUS_FFT_PLAN"
CLOCK = time.perf_counter_ns


def prepare(mx, shape):
    """The first-use total includes construction, including any eager setup."""
    sync = mx._cpp.synchronize
    sync()
    start = CLOCK()
    world, magnet, solver = initial(mx, shape, warmups=0)
    field = magnet.demag_field
    sync()
    split = CLOCK()
    field._impl.exec()
    sync()
    end = CLOCK()
    times = dict(init_ms=(split-start)/1e6, first_field_ms=(end-split)/1e6,
                 first_use_ms=(end-start)/1e6)
    return (world, magnet, solver, field), times


def measure_field(mx, field, count):
    sync, execute = mx._cpp.synchronize, field._impl.exec
    for _ in range(BATCH):
        execute()
    times = []
    for _ in range(count):
        sync()
        start = CLOCK()
        for _ in range(BATCH):
            execute()
        sync()
        times.append((CLOCK() - start) / (1000 * BATCH))
    return times


def field_difference(left, right, shape, tol):
    for x in (left, right):
        if (x.shape != (3, *reversed(shape)) or not np.isfinite(x).all()
                or not np.any(x)):
            raise RuntimeError("Invalid demagnetizing field")
    np.testing.assert_allclose(left, right, rtol=tol, atol=tol)
    delta = np.abs(left-right)
    return float(delta.max()), float((delta / (1+np.abs(right))).max())


def tuning(mx, shape):
    rows = [r for r in mx._cpp.fft_tuning_info() if tuple(r.get("shape_xyz", ())) == shape]
    if not rows:
        return None
    row, = rows
    record = {k: row[k] for k in ("source", "policy", "cache_status", "elapsed_ms",
                                   "probe_ms", "hits", "memory_bypasses", "selected_xyz")}
    record["trials"] = [dict(grid_xyz=t["grid_xyz"], ms=t["ms"]) for t in row["trials"]]
    return record


def timed(mx, shape, repeats, path, tol):
    sync = mx._cpp.synchronize
    newer = mx.GPU_VARIANT == "V16"
    plan = {"before": mx._cpp.fft_plan_info()} if newer else {}
    model, result = prepare(mx, shape)
    world, magnet, solver, field = model
    if newer:
        plan["first"] = mx._cpp.fft_plan_info()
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

    # Retain both worlds. A different state in the first one exercises scratch
    # reuse without making its tensor or output an alias of the second model.
    final = field.eval()
    second, times = prepare(mx, shape)
    result["second_first_use_ms"] = times["first_use_ms"]
    if newer:
        plan["second"] = mx._cpp.fft_plan_info()
        result["plan"] = plan
        result["tuning"] = tuning(mx, shape)
    result["second_abs_T"], _ = field_difference(reference, second[3].eval(), shape, tol)
    result["revisit_abs_T"], _ = field_difference(final, field.eval(), shape, tol)
    result["fft_xyz"] = field.kernel.shape[-3:][::-1]
    if result["fft_xyz"] != second[3].kernel.shape[-3:][::-1]:
        raise RuntimeError("FFT grid changed within a matched model pair")
    return result


def control(mx, shape, index, grid, tol):
    """Alternate plan policies on identical grids, after all main measurements."""
    modes = ("off", "auto")[::1 if index % 2 == 0 else -1]
    record = dict(order=modes, field_us={})
    fields = {}
    try:
        for mode in modes:
            os.environ[PLAN] = mode
            model, _ = prepare(mx, shape)
            field = model[3]
            record["field_us"][mode] = measure_field(mx, field, CONTROL)
            fields[mode] = field.eval()
            if field.kernel.shape[-3:][::-1] != grid:
                raise RuntimeError("Plan control changed FFT grid")
            del field, model
    finally:
        os.environ.pop(PLAN, None)
    record["max_abs_T"], record["scaled"] = field_difference(
        fields["off"], fields["auto"], shape, tol)
    return record


def trajectory(mx, path, shape, grid):
    # Rebuild with the same FFT grid and run independently of the timed steps.
    w, m, solver = initial(mx, shape, warmups=0)
    previous = 0
    with path.open("xb") as out:
        for step in TRAJECTORY:
            if step > previous:
                solver.steps(step - previous, initial_timestep=DT)
            previous = step
            np.save(out, [solver.time, m.total_energy()], allow_pickle=False)
            np.save(out, m.magnetization.eval(), allow_pickle=False)
    if m.demag_field.kernel.shape[-3:][::-1] != grid:
        raise RuntimeError("FFT grid changed on the 256-step trajectory")


def compare_trajectory(folder, i, shape, tol):
    rows = []
    with (folder/f"V15-long-{i}").open("rb") as a, (folder/f"V16-long-{i}").open("rb") as b:
        for step in TRAJECTORY:
            (ta, ea), (tb, eb) = (np.load(f, allow_pickle=False) for f in (a, b))
            x, y = (np.load(f, allow_pickle=False) for f in (a, b))
            if (x.shape != (3, *reversed(shape)) or y.shape != x.shape
                    or not np.isfinite(x).all() or not np.isfinite(y).all()
                    or not np.isfinite([ea, eb]).all() or ta != tb
                    or not math.isclose(ta, step * DT, rel_tol=tol)):
                raise RuntimeError("Invalid trajectory")
            rows.append(dict(step=step, time_s=float(ta), v15_J=float(ea), v16_J=float(eb),
                             abs_m=float(np.max(np.abs(x-y))),
                             norm=float(max(np.max(abs(np.linalg.norm(m, axis=0)-1))
                                            for m in (x, y)))))
        if a.read(1) or b.read(1):
            raise RuntimeError("Trailing trajectory samples")
    peak = max(abs(row["v15_J"]) for row in rows)
    for row in rows:
        row["relative_energy"] = abs(row["v15_J"]-row["v16_J"])/peak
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
    os.environ["MUMAXPLUS_FFT_CACHE"] = cache if variant == "V16" else "off"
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
    if variant == "V16" and args.precision == "DOUBLE":
        for shape, result in zip(FIXED, data["cases"]):
            result["control"] = control(mx, shape, int(index), result["fft_xyz"], tol)
    if int(index) == args.rounds - 1:
        for i, shape in enumerate(SHAPES):
            if shape in TUNED:
                trajectory(mx, folder/f"{variant}-long-{i}", shape, data["cases"][i]["fft_xyz"])
    (folder/(variant+".json")).write_text(json.dumps(data, allow_nan=False), encoding="utf8")


def compare_samples(root, i, shape, a, b, count, tol):
    states, norms = [], []
    with (root/f"V15-{i}").open("rb") as left, (root/f"V16-{i}").open("rb") as right:
        x, y = (np.load(f, allow_pickle=False) for f in (left, right))
        field_abs, scaled = field_difference(x, y, shape, tol)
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
                field_batch=BATCH, control_repeats=CONTROL, rounds=[])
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
                                    "--worker", variant, str(n), str(root), str(cache)], check=True)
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
                    errors = compare_samples(root, i, shape, a, b, args.repeats, tol)
                    if n == args.rounds - 1 and shape in TUNED:
                        errors["trajectory"] = compare_trajectory(root, i, shape, tol)
                    pair["cases"].append(dict(shape_xyz=shape, V15=a, V16=b, errors=errors))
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
