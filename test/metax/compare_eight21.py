"""Three-version FP32 eight-layer cold starts, with all six launch orders.

python -I -B test/metax/compare_eight21.py METAX BUILD_ROOT NEW.json
The collector launches 18 independent workers. Only live measurement
requires NumPy and GPU bindings. validate(blob) uses the standard library.
"""
from itertools import combinations, permutations
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
VERSIONS = ("V19", "V20", "V21")
SHAPE = (128, 64, 8)
N = 11
TOL = 2e-5


def worker(backend, build, version, folder):
    cache = folder/(version+"-cache")
    cache.mkdir()
    for key in tuple(os.environ):
        if key.startswith("MUMAXPLUS_"):
            os.environ.pop(key)
    os.environ.update(MUMAXPLUS_FP_PRECISION="SINGLE", MUMAXPLUS_FFT_CACHE=str(cache),
                      OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    lib = (build/backend/version/"SINGLE/src/bindings").resolve()
    sys.path[:0] = [str(lib), str(HERE.parents[1]), str(HERE)]
    import numpy as np
    import mumaxplus as mx
    from compare_fft16 import prepare, measure_field, CLOCK, WARMUPS, DT, BATCH

    assert (mx.GPU_BACKEND, mx.GPU_VARIANT, mx.FP_PRECISION) == (backend, version, "SINGLE")
    assert Path(mx._cpp.__file__).resolve().parent == lib
    assert (WARMUPS, DT, BATCH) == (2, 1e-14, 8)
    gpu = mx._cpp.runtime_device()
    if backend == "METAX":
        assert "C550" in gpu["name"]
    sync = mx._cpp.synchronize
    (world, magnet, solver, field), row = prepare(mx, SHAPE)
    row["device"] = {k: gpu[k] for k in ("name", "multiprocessors", "warp_size")}
    row["split"] = mx._cpp.fft_split_info()
    row.update(field_us=measure_field(mx, field, N), step_us=[], time_s=[], energy_J=[])
    reference = field.eval()
    sync()
    start = CLOCK()
    solver.steps(WARMUPS, initial_timestep=DT)
    sync()
    row["warmup_ms"] = (CLOCK()-start)/1e6
    if version == "V21":
        row["warm"] = mx._cpp.fft_step_info()
    with (folder/version).open("xb") as f:
        np.save(f, reference, allow_pickle=False)
        for _ in range(N):
            sync()
            start = CLOCK()
            solver.steps(1, initial_timestep=DT)
            sync()
            row["step_us"].append((CLOCK()-start)/1000)
            row["energy_J"].append(float(magnet.total_energy()))
            row["time_s"].append(solver.time)
            np.save(f, magnet.magnetization.eval(), allow_pickle=False)
    if version == "V21":
        row["end"] = mx._cpp.fft_step_info()
    row["fft_xyz"] = field.kernel.shape[-3:][::-1]
    (folder/(version+".json")).write_text(json.dumps(row, allow_nan=False), encoding="utf8")


def positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def check_run(version, run):
    assert all(positive(run[k]) for k in ("first_use_ms", "init_ms", "first_field_ms", "warmup_ms"))
    assert math.isclose(run["init_ms"]+run["first_field_ms"], run["first_use_ms"])
    for key in ("field_us", "step_us"):
        assert len(run[key]) == N and all(map(positive, run[key]))
    assert len(run["time_s"]) == len(run["energy_J"]) == N
    assert all(math.isfinite(e) for e in run["energy_J"])
    assert all(math.isclose(t, (i+3)*1e-14, rel_tol=TOL) for i, t in enumerate(run["time_s"]))
    info = run["split"]
    assert info["fft_xyz"] == run["fft_xyz"] == [256, 128, 16]
    assert (info["requested"], info["source"], info["cache_status"]) == ("auto", "probe", "saved")
    trials = info["trials_us"]
    assert positive(info["probe_ms"]) and all(map(positive, trials.values()))
    assert set(trials) == {"native", "strided", "tiled", "fused"}
    best, bound = "native", 0.95*trials["native"]
    for name, t in sorted(trials.items()):
        if t < bound:
            best, bound = name, t
    assert info["selected"] == best
    if version != "V19":
        layouts = info["fft8_trials_us"]
        assert set(layouts) == {"legacy", "auto"} and all(map(positive, layouts.values()))
        bound = (0.98 if version == "V21" else 1.0)*layouts["legacy"]
        choice = "auto" if layouts["auto"] < bound else "legacy"
        assert trials["fused"] == layouts[choice]
        assert info["fft8"] == (choice if best == "fused" else "none")
    if best == "fused":
        assert info["fft8"] in ("legacy", "auto") and info["inner_batch"] == 24
    if version != "V21":
        return
    step = run["warm"]
    assert step == run["end"] and 0 <= step["tune_ms"] <= run["warmup_ms"]
    if best != "fused":
        assert step["source"] == "skip"
        return
    assert (step["source"], step["cache_status"]) == ("probe", "saved")
    assert step["rounds"] == 6 and step["baseline"] == "1-legacy"
    assert 0 <= step["max_abs_m"] <= TOL
    times = step["trials_us"]
    assert set(times) == {f"{n}-{v}" for n in (1, 3, 6) for v in ("auto", "legacy")}
    assert all(len(ts) == 6 and all(map(positive, ts)) for ts in times.values())
    base = times["1-legacy"]
    eligible = [(median(ts), k) for k, ts in times.items() if median(ts) < 0.98*median(base)
                and sum(x < y for x, y in zip(ts, base)) >= 4]
    assert step["selected"] == (min(eligible)[1] if eligible else "1-legacy")
    assert step["selected"] == f'{step["chunks"]}-{step["fft8"]}'
    assert step["inner_batch"]*step["chunks"] == 24


def validate(blob):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    assert blob["backend"] in ("CUDA", "METAX") and blob["precision"] == "SINGLE"
    assert blob["shape_xyz"] == list(SHAPE) and blob["samples"] == N
    assert blob["variants"] == list(VERSIONS) and len(blob["rounds"]) == 6
    device = blob["rounds"][0]["models"]["V19"]["device"]
    assert device["name"] and positive(device["multiprocessors"]) and positive(device["warp_size"])
    if blob["backend"] == "METAX":
        assert "C550" in device["name"]
    for row, order in zip(blob["rounds"], permutations(VERSIONS)):
        assert row["order"] == list(order) and set(row["models"]) == set(VERSIONS)
        for v, run in row["models"].items():
            assert run["device"] == device
            check_run(v, run)
        assert set(row["errors"]) == {x+"-"+y for x, y in combinations(VERSIONS, 2)}
        for x, y in combinations(VERSIONS, 2):
            a, b = row["models"][x], row["models"][y]
            assert a["time_s"] == b["time_s"]
            err = row["errors"][x+"-"+y]
            assert math.isfinite(err["max_abs_T"]) and 0 <= err["scaled"] <= min(TOL, err["max_abs_T"])
            for k in ("abs_m", "norm"):
                assert len(err[k]) == N and all(0 <= z <= TOL for z in err[k])
            peak = max(map(abs, a["energy_J"]))
            delta = max(abs(i-j) for i, j in zip(a["energy_J"], b["energy_J"]))
            assert peak > 0 and err["relative_energy"] == delta/peak <= TOL
    return len(blob["rounds"])


def collect(backend, build, target):
    if target.exists():
        raise FileExistsError(target)
    sys.path.insert(0, str(HERE))
    from compare_fft17 import compare_samples
    data = dict(backend=backend, precision="SINGLE", variants=list(VERSIONS),
                shape_xyz=list(SHAPE), samples=N, rounds=[])
    for order in permutations(VERSIONS):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            runs, errors = {}, {}
            for v in order:
                subprocess.run([sys.executable, "-I", "-B", str(Path(__file__).resolve()),
                                backend, str(build), str(folder), v], check=True, timeout=150)
                runs[v] = json.loads((folder/(v+".json")).read_text(encoding="utf8"))
            for x, y in combinations(VERSIONS, 2):
                errors[x+"-"+y] = compare_samples(folder/x, folder/y, SHAPE, runs[x], runs[y], N, TOL)
            data["rounds"].append(dict(order=list(order), models=runs, errors=errors))
            print("FP32 eight", *order, "passed", flush=True)
    with target.open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
    print("EIGHT21_PASS", backend, validate(data), flush=True)


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) not in (4, 5):
        sys.exit(__doc__)
    backend, build, path = sys.argv[1], Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve()
    if backend not in ("METAX", "CUDA"):
        sys.exit(__doc__)
    if len(sys.argv) == 5:
        assert sys.argv[4] in VERSIONS
        worker(backend, build, sys.argv[4], path)
    else:
        collect(backend, build, path)
