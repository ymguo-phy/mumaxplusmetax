"""Synchronized same-device comparisons in fresh baseline and candidate processes."""
import argparse
from itertools import permutations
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
BASELINES = {"V06": "V05", "V07": "V05", "V08": "V05", "V09": "V05", "V10": "V09", "V11": "V10",
             "V12": "V11", "V13": "V12", "V14": "V13"}
# Extra operator-only cases. Do not add these to the step trajectories.
DEMAG_GRIDS = {"large_demag_field": (1024, 512, 1),
               "volume_demag_field": (128, 64, 8)}
VOLUME_GRIDS = {"volume_demag_field": DEMAG_GRIDS["volume_demag_field"],
                "volume_alt_demag_field": (96, 48, 12)}
ALL_GRIDS = {**DEMAG_GRIDS, **VOLUME_GRIDS}


def extra_grids(candidate):
    return ALL_GRIDS if candidate == "V14" else DEMAG_GRIDS


def film_operators(candidate):
    """Map each measured label to the physical case and field property."""
    operators = {}
    if candidate in ("V10", "V11", "V12", "V13", "V14"):
        operators["exchange_field"] = ("film_local", "exchange_field")
        operators["effective_field"] = ("film_local", "effective_field")
    if candidate in ("V11", "V12", "V13", "V14"):
        # Isolate FFT evaluation and also exercise the fused accumulation
        # used by the solver, which a stand-alone demag_field cannot cover.
        operators["demag_field"] = ("film", "demag_field")
        operators["film_effective_field"] = ("film", "effective_field")
        operators["odd_demag_field"] = ("odd_film", "demag_field")
        operators["odd_film_effective_field"] = ("odd_film", "effective_field")
    return operators


def time_film_operator(mx, field, data, target, repeats, label, first_use=None):
    """Synchronized wall time per evaluation, without timing host readbacks."""
    sync = mx._cpp.synchronize
    execute = field._impl.exec
    for i in range(8):
        execute()
        if first_use is not None and i == 0:
            case, start = first_use
            sync()
            data["first_use_ms"][case] = (time.perf_counter_ns() - start) / 1e6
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
    if label in ("demag_field", "odd_demag_field") or label in ALL_GRIDS:
        if not np.any(result):
            raise ValueError(f"Unexpected zero demagnetizing field in {label}")
        # Snapshot the actual padded convolution grid outside the timed region.
        data["kernel_shape_zyx"][label] = field.kernel.shape[-3:]
    if target is not None:
        np.save(target + "." + label + ".npy", result, allow_pickle=False)
    return result


def time_extra_demag(mx, data, target, repeats, label, first_use=None):
    nx, ny, nz = ALL_GRIDS[label]
    world = mx.World((3e-9,) * 3)
    magnet = mx.Ferromagnet(world, mx.Grid((nx, ny, nz)))
    magnet.msat = 8e5
    z, y, x = np.ogrid[:nz, :ny, :nx]
    # Vary all three components through the stack, including a z-dependent
    # contribution so that the xz and yz couplings are exercised.
    phase = 2 * np.pi * (x / nx + y / ny + z / nz)
    vec = np.stack((np.cos(phase) + 0.3, np.sin(phase), 0.2 + 0.1 * np.sin(2 * phase)))
    magnet.magnetization = vec / np.linalg.norm(vec, axis=0)
    return time_film_operator(mx, magnet.demag_field, data, target, repeats, label, first_use)


def time_setup(mx, host, data, target, repeats):
    """New StrayField after library warmup. Exclude destruction and readbacks."""
    grid = host.grid
    sync = mx._cpp.synchronize
    setup = {"construct": [], "first_eval": []}
    combined = []
    for i in range(2 + repeats):
        sync()
        start = time.perf_counter_ns()
        field = mx.StrayField(host, grid)
        sync()
        constructed = time.perf_counter_ns()
        field._impl.exec()
        sync()
        first = time.perf_counter_ns()
        if i >= 2:
            setup["construct"].append((constructed - start) / 1e6)
            setup["first_eval"].append((first - constructed) / 1e6)
            combined.append((first - start) / 1e6)
        if i == repeats + 1:
            reference = np.load(target + ".demag_field.npy", allow_pickle=False)
            actual = field.eval()
            tol = 2e-5 if mx.FP_PRECISION == "SINGLE" else 1e-11
            if actual.shape != reference.shape or not np.isfinite(actual).all():
                raise ValueError("Invalid demagnetizing field after setup")
            np.testing.assert_allclose(actual, reference, atol=tol, rtol=tol)
        del field
    data["setup_ms"] = setup
    data["ms"]["setup_first_field"] = combined


def fft_padding(args):
    default = "smooth" if args.candidate in ("V11", "V12", "V13", "V14") and args.backend == "METAX" else "compact"
    return os.getenv("MUMAXPLUS_FFT_PADDING", default)


DIAGNOSTIC_FILMS = ("film", "odd_film")
DIAGNOSTIC_REPEATS = 5
DIAGNOSTIC_ORDERS = tuple(permutations(("auto_fused", "auto_unfused", "off_fused")))
FFT_OVERRIDES = ("MUMAXPLUS_FFT_PADDING", "MUMAXPLUS_FFT_RANK", "MUMAXPLUS_FFT_TENSOR")


def odd_candidates(backend):
    sizes = {(x, y) for x in (1050, 1080, 1152) for y in (540, 576)}
    if backend == "CUDA":
        sizes.add((1026, 514))
    return sizes


def validate_tuning(backend, run):
    """Require evidence of a real search when defaults permit one."""
    records = run["fft_tuning"]
    if run["fft_tune_env"] == "off" or any(run[k] is not None for k in
                                           ("fft_padding_env", "fft_rank_env", "fft_tensor_env")):
        if records:
            raise ValueError(f"Explicit FFT override did not disable tuning: {records}")
        return
    if len(records) != 1 or tuple(records[0]["shape_xy"]) != (513, 257):
        raise ValueError(f"Expected a single search for the 513 x 257 film: {records}")
    entry = records[0]
    chosen = tuple(entry["selected_xy"])
    trials = entry["trials"]
    tested = {tuple(t["grid_xy"]) for t in trials if 0 < t["ms"] < float("inf")}
    actual = tuple(run["kernel_shape_zyx"]["odd_demag_field"])
    if (not 0 < entry["elapsed_ms"] < float("inf") or not tested or
            not tested <= odd_candidates(backend) or chosen not in tested or
            actual != (1, *reversed(chosen))):
        raise ValueError(f"Incomplete FFT search or wrong kernel grid {actual}: {entry}")


def compare_v13_grids(baseline, candidate):
    grids = dict(candidate["kernel_shape_zyx"])
    if candidate["fft_tuning"]:
        # validate_tuning already checked the selected grid against its trials.
        grids["odd_demag_field"] = baseline["kernel_shape_zyx"]["odd_demag_field"]
    if grids != baseline["kernel_shape_zyx"]:
        raise ValueError(f"Unexpected FFT grid change: {baseline['kernel_shape_zyx']} vs "
                         f"{candidate['kernel_shape_zyx']}")


def diagnostic_steps(mx, case, mode):
    os.environ["MUMAXPLUS_FFT_TUNE"] = "off" if mode == "off_fused" else "auto"
    os.environ["MUMAXPLUS_FUSE_LLG"] = "0" if mode == "auto_unfused" else "1"
    sync = mx._cpp.synchronize
    sync()
    start = time.perf_counter_ns()
    world, host, _ = initial(mx, case)
    field = host.demag_field
    field._impl.exec()
    sync()
    first = (time.perf_counter_ns() - start) / 1e6
    shape = field.kernel.shape[-3:]
    solver = world.timesolver
    solver.steps(2, initial_timestep=1e-14)
    samples = []
    for _ in range(DIAGNOSTIC_REPEATS):
        sync()
        start = time.perf_counter_ns()
        solver.steps(1, initial_timestep=1e-14)
        sync()
        samples.append((time.perf_counter_ns() - start) / 1e6)
    result = dict(kernel_shape_zyx=shape, first_use_ms=first, step_ms=samples)
    return result, host.magnetization.eval(), float(host.total_energy())


def diagnose_films(mx, round_index):
    """Within-worker ablations, using identical trajectories for all modes."""
    keys = (*FFT_OVERRIDES, "MUMAXPLUS_FFT_TUNE", "MUMAXPLUS_FUSE_LLG")
    saved = {k: os.getenv(k) for k in keys}
    order = DIAGNOSTIC_ORDERS[round_index % len(DIAGNOSTIC_ORDERS)]
    tol = 2e-5 if mx.FP_PRECISION == "SINGLE" else 1e-11
    result = {}
    try:
        for key in FFT_OVERRIDES:
            os.environ.pop(key, None)
        for case in DIAGNOSTIC_FILMS:
            measurements = {mode: diagnostic_steps(mx, case, mode) for mode in order}
            ref, m0, e0 = measurements["auto_fused"]
            if not np.isfinite(e0) or e0 == 0 or not np.isfinite(m0).all():
                raise ValueError(f"Invalid diagnostic reference in {case}")
            normal = (1024, 512) if case == "film" else (
                (1050, 540) if mx.GPU_BACKEND == "METAX" else (1026, 514))
            allowed = {normal} if case == "film" else odd_candidates(mx.GPU_BACKEND)
            shape = ref["kernel_shape_zyx"]
            if (shape[0] != 1 or shape[2:0:-1] not in allowed or
                    measurements["auto_unfused"][0]["kernel_shape_zyx"] != shape or
                    measurements["off_fused"][0]["kernel_shape_zyx"] != (1, *reversed(normal))):
                raise ValueError(f"Unexpected diagnostic FFT grids in {case}")
            result[case] = {}
            for mode, (record, m, energy) in measurements.items():
                np.testing.assert_allclose(m, m0, rtol=0, atol=tol, err_msg=f"{case}/{mode}")
                err = abs(energy - e0) / abs(e0)
                if not np.isfinite(err) or err > tol:
                    raise ValueError(f"{case}/{mode} relative energy error {err}")
                record.update(max_abs_m=float(np.max(np.abs(m - m0))), energy_J=energy,
                              relative_energy_error=err)
                result[case][mode] = record
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    return result


def diagnose_volumes(mx, round_index):
    """Toggle just the 3-D kernel in one worker, after the primary timings."""
    key = "MUMAXPLUS_FFT_VOLUME"
    saved = os.getenv(key)
    modes = ("off", "auto") if round_index % 2 == 0 else ("auto", "off")
    tol = 2e-5 if mx.FP_PRECISION == "SINGLE" else 1e-11
    results = {}
    try:
        for label, shape in VOLUME_GRIDS.items():
            results[label], fields = {}, {}
            for mode in modes:
                os.environ[key] = mode
                timings = {"ms": {}, "kernel_shape_zyx": {}, "first_use_ms": {}}
                mx._cpp.synchronize()
                start = time.perf_counter_ns()
                fields[mode] = time_extra_demag(mx, timings, None, DIAGNOSTIC_REPEATS,
                                               label, first_use=(label, start))
                grid = timings["kernel_shape_zyx"][label]
                if grid != tuple(2*n for n in reversed(shape)):
                    raise ValueError(f"Unexpected diagnostic grid in {label}/{mode}: {grid}")
                results[label][mode] = dict(kernel_shape_zyx=grid,
                                            first_use_ms=timings["first_use_ms"][label],
                                            field_ms=timings["ms"][label])
            ref = fields["off"]
            for mode, field in fields.items():
                if field.shape != (3, *reversed(shape)) or not np.isfinite(field).all():
                    raise ValueError(f"Invalid diagnostic field in {label}/{mode}")
                np.testing.assert_allclose(field, ref, rtol=tol, atol=tol, err_msg=f"{label}/{mode}")
                error = np.abs(field - ref)
                results[label][mode].update(max_abs_field_T=float(np.max(error)),
                                            max_scaled_error=float(np.max(error / (1 + np.abs(ref)))))
    finally:
        if saved is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = saved
    return results


def cache_mode():
    # Do not use or clean any cache location supplied by the user.
    return "off" if os.getenv("MUMAXPLUS_FFT_CACHE") == "off" else "temporary"


def worker_environment(variant, cache):
    env = os.environ.copy()
    if variant == "V14":
        env["MUMAXPLUS_FFT_CACHE"] = "off" if cache_mode() == "off" else str(cache)
    else:
        env.pop("MUMAXPLUS_FFT_CACHE", None)
        env.pop("MUMAXPLUS_FFT_VOLUME", None)
        if env.get("MUMAXPLUS_FFT_TUNE") == "full":
            env["MUMAXPLUS_FFT_TUNE"] = "auto"
    return env


def validate_v14_tuning(args, run):
    entries = run["fft_tuning"]
    if not entries:
        validate_tuning(args.backend, run)  # Allowed only for an explicit override.
        return
    if (len(entries) != 1 or tuple(entries[0]["shape_xy"]) != (513, 257)
            or run["fft_tune_env"] == "off" or any(os.getenv(k) is not None for k in FFT_OVERRIDES)):
        raise ValueError(f"Unexpected V14 tuning records: {entries}")
    entry = entries[0]
    if args.precision == "DOUBLE" or run["fft_tune_env"] == "full":
        policy = "full"
    elif (args.backend == "METAX" and run["device"]["name"] == "MetaX C550"
          and run["device"]["multiprocessors"] == 104 and run["device"]["warp_size"] == 64):
        policy = "c550-fp32"
    else:
        policy = "fast"
    if entry["policy"] != policy:
        raise ValueError(f"Expected {policy} policy: {entry}")
    if policy == "c550-fp32":
        if (entry["source"] != "policy" or entry["cache_status"] != "skipped"
                or entry["trials"] or entry["probe_ms"] != 0
                or tuple(entry["selected_xy"]) != (1050, 540)
                or tuple(run["kernel_shape_zyx"]["odd_demag_field"]) != (1, 540, 1050)):
            raise ValueError(f"Expected the regular C550 FP32 grid without probing: {entry}")
    else:
        source = "disk" if args.round_index and run["fft_cache_env"] == "temporary" else "probe"
        status = "off" if run["fft_cache_env"] == "off" else ("hit" if source == "disk" else "saved")
        if (entry["source"] != source or entry["cache_status"] != status
                or not 0 < entry["probe_ms"] < float("inf")):
            raise ValueError(f"Expected V14 tuning source {source}: {entry}")
        validate_tuning(args.backend, run)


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
    if args.candidate in ("V12", "V13", "V14"):
        data["fft_tensor_env"] = os.getenv("MUMAXPLUS_FFT_TENSOR")
    if args.candidate in ("V11", "V12", "V13", "V14"):
        data["fft_padding_env"] = os.getenv("MUMAXPLUS_FFT_PADDING")
        data["kernel_shape_zyx"] = {}
    if args.candidate in ("V13", "V14"):
        data.update(fft_tune_env=os.getenv("MUMAXPLUS_FFT_TUNE"),
                    fft_rank_env=os.getenv("MUMAXPLUS_FFT_RANK"),
                    fuse_llg_env=os.getenv("MUMAXPLUS_FUSE_LLG"), first_use_ms={})
    if args.candidate == "V14":
        data.update(fft_cache_env=cache_mode() if variant == "V14" else None,
                    fft_volume_env=os.getenv("MUMAXPLUS_FFT_VOLUME"))
    data["accepted_s"], state = reject(mx)
    sync = mx._cpp.synchronize
    with open(target + ".npy", "wb") as stream:
        np.save(stream, state, allow_pickle=False)
        for case in CASES:
            # Include initialization because solver configuration may already
            # request the RHS, constructing and tuning the lazy demag kernel.
            first_use = None
            if args.candidate in ("V13", "V14") and case in DIAGNOSTIC_FILMS:
                sync()
                first_use = case, time.perf_counter_ns()
            world, host, subs = initial(mx, case)
            for label, (test_case, prop) in film_operators(args.candidate).items():
                if case == test_case:
                    time_film_operator(mx, getattr(host, prop), data, target, args.repeats, label,
                                       first_use if prop == "demag_field" else None)
            if args.candidate in ("V12", "V13", "V14") and case == "film":
                time_setup(mx, host, data, target, args.repeats)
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
    if args.candidate in ("V12", "V13", "V14"):
        for label in extra_grids(args.candidate):
            time_extra_demag(mx, data, target, args.repeats, label)
    if variant in ("V13", "V14"):
        # Snapshot the normal benchmark before any ablations touch the cache.
        data["fft_tuning"] = mx._cpp.fft_tuning_info()
        if variant == "V14":
            validate_v14_tuning(args, data)
            data["volume_diagnostics"] = diagnose_volumes(mx, args.round_index)
        else:
            validate_tuning(args.backend, data)
            if args.candidate == "V13":
                data["diagnostics"] = diagnose_films(mx, args.round_index)
    Path(target + ".json").write_text(json.dumps(data, allow_nan=False))


def compare(args):
    variants = (BASELINES[args.candidate], args.candidate)
    field_errors = {name: 0.0 for name in film_operators(args.candidate)}
    setup_cases = ()
    if args.candidate in ("V12", "V13", "V14"):
        field_errors.update(dict.fromkeys(extra_grids(args.candidate), 0.0))
        setup_cases = ("setup_first_field",)
    tol = 2e-5 if args.precision == "SINGLE" else 1e-11
    runs, device = [], None
    maximum = {case: 0.0 for case in ("rejection", *CASES)}
    energy_error = {case: 0.0 for case in CASES}
    with tempfile.TemporaryDirectory() as tmp:
        cache = Path(tmp).resolve() / "fft-cache"
        if args.candidate == "V14" and cache_mode() == "temporary":
            cache.mkdir(mode=0o700)
        for i in range(args.rounds):
            pair = {}
            for variant in variants[::1 if i % 2 == 0 else -1]:
                prefix = str(Path(tmp) / variant)
                env = worker_environment(variant, cache) if args.candidate == "V14" else None
                subprocess.run([sys.executable, "-I", "-B", str(Path(__file__).resolve()),
                                "--backend", args.backend, "--precision", args.precision,
                                "--build", str(args.build.resolve()), "--repeats", str(args.repeats),
                                "--candidate", args.candidate, "--round-index", str(i),
                                "--worker", variant, prefix], env=env, check=True)
                run = json.loads(Path(prefix + ".json").read_text())
                device = device or run["device"]
                if device != run["device"]:
                    raise RuntimeError("Device changed across workers")
                pair[variant] = run
            a, b = (pair[v] for v in variants)
            if args.candidate in ("V11", "V12") and a["kernel_shape_zyx"] != b["kernel_shape_zyx"]:
                raise ValueError(f"Different FFT grids: {a['kernel_shape_zyx']} vs {b['kernel_shape_zyx']}")
            if args.candidate in ("V13", "V14"):
                compare_v13_grids(a, b)
            if args.candidate == "V14" and b["fft_tuning"] and b["fft_tuning"][0]["source"] == "disk":
                cold, hot = runs[0]["V14"]["fft_tuning"][0], b["fft_tuning"][0]
                if any(cold[k] != hot[k] for k in ("policy", "selected_xy", "trials", "probe_ms")):
                    raise ValueError("V14 cached choice differs from the initial search")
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
    for case in (*CASES, *field_errors, *setup_cases):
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
    if setup_cases:
        payload.update(setup_warmups=2, setup_batch=1, extra_grids_xyz=extra_grids(args.candidate))
    if args.candidate == "V13":
        payload.update(diagnostic_warmups=2, diagnostic_repeats=DIAGNOSTIC_REPEATS,
                       fft_tune=os.getenv("MUMAXPLUS_FFT_TUNE", "auto"),
                       fuse_llg=os.getenv("MUMAXPLUS_FUSE_LLG", "1"))
    if args.candidate == "V14":
        payload.update(volume_diagnostic_warmups=8, volume_diagnostic_repeats=DIAGNOSTIC_REPEATS,
                       fft_cache=cache_mode(), fft_volume=os.getenv("MUMAXPLUS_FFT_VOLUME", "auto"),
                       fft_tune=os.getenv("MUMAXPLUS_FFT_TUNE", "auto"),
                       fuse_llg=os.getenv("MUMAXPLUS_FUSE_LLG", "1"))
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
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--round-index", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.rounds is None:
        args.rounds = 6 if args.candidate in ("V13", "V14") else 2
    if args.repeats is None:
        args.repeats = 11 if args.candidate in ("V13", "V14") else 7
    if args.candidate in ("V10", "V11", "V12", "V13", "V14"):
        CASES["film_local"] = (1, 1024, 512, False)
    if args.rounds < 1 or args.repeats < 1:
        parser.error("rounds and repeats must be positive")
    if args.worker:
        worker(args)
    elif not args.output or args.output.exists():
        parser.error("provide a new --output JSON path")
    else:
        compare(args)
