"""Independent V21 complete-step selections and matched fused FFT controls.

Usage: python -I -B test/metax/compare_planes21.py METAX BUILD_ROOT NEW.json
Each fresh process owns one empty cache. All models use the same initial
state and clocks as the main comparison. Field samples precede integration.
Only worker() loads the GPU extension. validate() needs no external packages.
"""
import gc
from itertools import permutations
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
SHAPES = ((128, 64, 8), (128, 64, 16), (96, 48, 12))
PRECISIONS = ("SINGLE", "DOUBLE")
REPEATS, ROUNDS = 9, 6
CHUNKS = (1, 3, 6)
SPLIT, FFT8, PARTS = "MUMAXPLUS_FFT_SPLIT", "MUMAXPLUS_FFT8", "MUMAXPLUS_FFT_CHUNKS"


def modes(z):
    layouts = ("legacy", "auto") if z == 8 else ("none",)
    return tuple(f"{n}-{layout}" for n in CHUNKS for layout in layouts)


def order(z, turn):
    names = modes(z)
    if z != 8:
        return tuple(permutations(names))[turn-1]
    # Balanced Latin square: each mode occupies each slot once and follows
    # each other mode exactly once. No fixed early position for one layout.
    return tuple(names[(i+turn-1) % 6] for i in (0, 1, 5, 2, 4, 3))


def worker(backend, build, fp, turn, output):
    cache = output.parent/"cache"
    cache.mkdir()
    for key in tuple(os.environ):
        if key.startswith(("MUMAXPLUS_FFT", "MUMAXPLUS_FUSE_", "MUMAXPLUS_VOLUME_",
                           "MUMAXPLUS_FILM_")):
            os.environ.pop(key)
    os.environ.update(MUMAXPLUS_FP_PRECISION=fp, MUMAXPLUS_FFT_CACHE=str(cache),
                      OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    lib = (build/backend/"V21"/fp/"src/bindings").resolve()
    sys.path[:0] = [str(lib), str(HERE.parents[1]), str(HERE)]
    import numpy as np
    import mumaxplus as mx
    from compare_fft16 import BATCH, CLOCK, DT, WARMUPS, field_difference, measure_field, prepare
    from compare_fft17 import compare_samples

    assert (WARMUPS, BATCH, DT) == (2, 8, 1e-14)
    assert (mx.GPU_BACKEND, mx.GPU_VARIANT, mx.FP_PRECISION) == (backend, "V21", fp)
    assert Path(mx._cpp.__file__).resolve().parent == lib
    gpu = mx._cpp.runtime_device()
    assert os.getenv("MUMAXPLUS_EXPECT_DEVICE", "").casefold() in gpu["name"].casefold()
    if backend == "METAX":
        assert "C550" in gpu["name"]
    device = {k: gpu[k] for k in ("name", "warp_size", "multiprocessors")}
    tol = 2e-5 if fp == "SINGLE" else 1e-11
    sync = mx._cpp.synchronize

    def timed(shape, mode, path):
        for key in (SPLIT, FFT8, PARTS):
            os.environ.pop(key, None)
        if mode != "default":
            chunks, layout = mode.split("-")
            os.environ[SPLIT] = "fused"
            os.environ[PARTS] = chunks
            if layout != "none":
                os.environ[FFT8] = layout
        gc.collect()
        (world, magnet, solver, field), run = prepare(mx, shape)
        run["split"] = mx._cpp.fft_split_info()
        run["us"] = {"field": measure_field(mx, field, REPEATS), "step": []}
        run.update(energy_J=[], time_s=[])
        with path.open("xb") as f:
            np.save(f, field.eval(), allow_pickle=False)
            sync()
            start = CLOCK()
            solver.steps(WARMUPS, initial_timestep=DT)
            sync()
            run["warmup_ms"] = (CLOCK()-start)/1e6
            run["warm"] = mx._cpp.fft_step_info()
            warm_field = field.eval()
            for _ in range(REPEATS):
                sync()
                start = CLOCK()
                solver.steps(1, initial_timestep=DT)
                sync()
                run["us"]["step"].append((CLOCK()-start)/1000)
                run["energy_J"].append(float(magnet.total_energy()))
                run["time_s"].append(solver.time)
                np.save(f, magnet.magnetization.eval(), allow_pickle=False)
        run["end"] = mx._cpp.fft_step_info()
        run["fft_xyz"] = field.kernel.shape[-3:][::-1]
        return run, (warm_field, field.eval())

    records = []
    for pos, shape in enumerate(tuple(permutations(SHAPES))[turn-1], 1):
        # Snapshots are streamed through two temporary files. Only one live
        # model is needed. Both arrays retained across models are host fields.
        with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
            refpath, path = Path(tmp)/"ref", Path(tmp)/"trial"
            ref, fields = timed(shape, "default", refpath)
            runs = {"default": ref}
            seq = order(shape[2], turn)
            for mode in seq:
                trial, other = timed(shape, mode, path)
                errors = compare_samples(refpath, path, shape, ref, trial, REPEATS, tol)
                for stage, x, y in zip(("warm", "end"), fields, other):
                    absolute, scaled = field_difference(y, x, shape, tol)
                    errors[stage+"_abs_T"], errors[stage+"_scaled"] = absolute, scaled
                trial["errors"] = errors
                runs[mode] = trial
                path.unlink()
                del other
            del fields
            records.append(dict(precision=fp, turn=turn, position=pos,
                                shape_xyz=shape, order=seq, runs=runs))
    output.write_text(json.dumps(dict(records=records, device=device), allow_nan=False),
                      encoding="utf8")


def pos(x):
    return type(x) in (float, int) and math.isfinite(x) and x > 0


def check_step(run, mode, z, fp, tol):
    info = run["warm"]
    assert info == run["end"]
    assert info["stage_fused"] is (run["split"]["selected"] == "fused")
    assert math.isfinite(info["tune_ms"]) and info["tune_ms"] >= 0
    if run["split"]["selected"] != "fused":
        assert mode == "default" and info["source"] == "skip"
        return
    assert info["selected"] in modes(z)
    chunks = info["chunks"]
    assert chunks in CHUNKS and info["inner_batch"] == 3*z//chunks
    assert info["selected"] == f'{chunks}-{info["fft8"]}'
    assert 0 <= info["max_abs_m"] <= tol
    trials = info["trials_us"]
    if mode != "default":
        assert info["source"] == "forced" and info["selected"] == info["baseline"] == mode
        assert info["rounds"] == 0 and not trials
        return
    assert info["source"] == "probe" and info["cache_status"] == "saved"
    assert pos(info["tune_ms"]) and info["rounds"] == ROUNDS
    base = "1-none" if z != 8 else ("1-legacy" if fp == "SINGLE" else "1-auto")
    assert info["baseline"] == base and set(trials) == set(modes(z))
    assert all(len(a) == ROUNDS and all(map(pos, a)) for a in trials.values())
    eligible = [(median(a), k) for k, a in trials.items()
                if median(a) < 0.98*median(trials[base])
                and sum(x < y for x, y in zip(a, trials[base])) >= 4]
    assert info["selected"] == (min(eligible)[1] if eligible else base)


def check_split(split, z, fp):
    """Recompute the separate field selection, including the FP32 guard."""
    assert split["requested"] == "auto" and split["source"] == "probe"
    assert split["cache_status"] == "saved" and pos(split["probe_ms"])
    trials = split["trials_us"]
    assert set(trials) == {"native", "tiled", "strided", "fused"} and all(map(pos, trials.values()))
    layout = "none"
    if z == 8:
        values = split["fft8_trials_us"]
        assert split["fft8_rounds"] in (6, 10)
        assert set(values) == {"legacy", "auto"} and all(map(pos, values.values()))
        bound = (0.98 if fp == "SINGLE" else 1.0) * values["legacy"]
        layout = "auto" if values["auto"] < bound else "legacy"
        assert trials["fused"] == values[layout]
    best, bound = "native", 0.95*trials["native"]
    for name, t in sorted(trials.items()):
        if t < bound:
            best, bound = name, t
    assert split["selected"] == best
    assert split["fft8"] == (layout if best == "fused" else "none")
    if best == "fused":
        assert split["inner_batch"] == 3*z


def check_model(run, mode, shape, fp, tol):
    split = run["split"]
    assert split["fft_xyz"] == run["fft_xyz"] == [2*n for n in shape]
    assert all(pos(run[k]) for k in ("init_ms", "first_field_ms", "first_use_ms", "warmup_ms"))
    assert math.isclose(run["first_use_ms"], run["init_ms"] + run["first_field_ms"])
    assert set(run["us"]) == {"step", "field"}
    assert all(len(v) == REPEATS and all(map(pos, v)) for v in run["us"].values())
    assert len(run["time_s"]) == len(run["energy_J"]) == REPEATS
    assert all(math.isclose(t, (3+i)*1e-14, rel_tol=tol) for i, t in enumerate(run["time_s"]))
    assert all(math.isfinite(e) for e in run["energy_J"])
    if mode == "default":
        check_split(split, shape[2], fp)
    else:
        assert split["requested"] == split["selected"] == "fused"
        assert split["source"] == "forced" and split["fft8"] == mode.split("-")[1]
        assert split["inner_batch"] == 3*shape[2]//int(mode.split("-")[0])
    check_step(run, mode, shape[2], fp, tol)


def check_errors(ref, trial, tol):
    errors = trial["errors"]
    assert trial["time_s"] == ref["time_s"]
    for k in ("abs_m", "norm"):
        assert len(errors[k]) == REPEATS and all(0 <= e <= tol for e in errors[k])
    for a, b in (("max_abs_T", "scaled"), ("warm_abs_T", "warm_scaled"), ("end_abs_T", "end_scaled")):
        assert math.isfinite(errors[a]) and 0 <= errors[b] <= min(tol, errors[a])
    peak = max(map(abs, ref["energy_J"]))
    delta = max(abs(a-b) for a, b in zip(ref["energy_J"], trial["energy_J"]))
    assert peak > 0 and errors["relative_energy"] == delta/peak <= tol


def validate(data):
    """Check 12 processes, 36 default decisions and 144 forced controls."""
    if not __debug__:
        raise RuntimeError("Enable assertions")
    assert data["backend"] in ("CUDA", "METAX") and data["variant"] == "V21"
    assert data["rounds"] == ROUNDS and data["repeats"] == REPEATS
    devices, records = data["devices"], data["records"]
    assert len(records) == 3*len(devices) == 3*ROUNDS*len(PRECISIONS)
    dev = devices[0]
    assert set(dev) == {"name", "warp_size", "multiprocessors"} and dev["name"]
    assert pos(dev["multiprocessors"]) and pos(dev["warp_size"]) and all(d == dev for d in devices)
    if data["backend"] == "METAX":
        assert "C550" in dev["name"]
    it = iter(records)
    for fp in PRECISIONS:
        tol = 2e-5 if fp == "SINGLE" else 1e-11
        for turn, shapes in enumerate(permutations(SHAPES), 1):
            for position, shape in enumerate(shapes, 1):
                row = next(it)
                assert (row["precision"], row["turn"], row["position"]) == (fp, turn, position)
                assert tuple(row["shape_xyz"]) == shape
                assert row["order"] == list(order(shape[2], turn))
                runs = row["runs"]
                assert set(runs) == {"default", *row["order"]}
                for mode, run in runs.items():
                    check_model(run, mode, shape, fp, tol)
                    if mode != "default":
                        check_errors(runs["default"], run, tol)
    return len(records)


def collect(backend, build, output):
    if output.exists():
        raise FileExistsError(output)
    data = dict(backend=backend, variant="V21", rounds=ROUNDS, repeats=REPEATS, devices=[], records=[])
    for fp in PRECISIONS:
        for turn in range(1, ROUNDS+1):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp).resolve()/"run.json"
                args = [sys.executable, "-I", "-B", str(Path(__file__).resolve()),
                        backend, str(build), str(path), fp, str(turn)]
                subprocess.run(args, timeout=240, check=True)
                result = json.loads(path.read_text(encoding="utf8"))
                data["devices"].append(result["device"])
                data["records"].extend(result["records"])
                print("V21 planes", backend, fp, turn, flush=True)
    with output.open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
    n = validate(data)
    print("PLANES21_PASS", backend, n, flush=True)


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) not in (4, 6):
        sys.exit(__doc__)
    backend, build, output = sys.argv[1], Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve()
    if backend not in ("METAX", "CUDA"):
        sys.exit(__doc__)
    if len(sys.argv) == 6:
        worker(backend, build, sys.argv[4], int(sys.argv[5]), output)
    else:
        collect(backend, build, output)
