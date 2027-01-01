"""Independent V20 cold starts and matched eight-layer controls.

Run with: python -I -B test/metax/compare_cold20.py METAX BUILD_ROOT NEW.json
Use validate(data) for a standard-library-only replay. No GPU is required
to read or audit a saved report. Each cold process owns a new cache and
times both automatic models before switching layouts for the control.
"""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
SHAPES = ((96, 48, 12), (128, 64, 8))
PRECISIONS = ("SINGLE", "DOUBLE")
REPEATS = 9
ROUNDS = 6


def shapes(turn):
    return SHAPES[::1 if turn % 2 else -1]


def policies(turn):
    # Three turns per order, with both orders at each position of grid C.
    return ("legacy", "auto")[::1 if turn in (1, 4, 5) else -1]


def worker(backend, build, fp, turn, output):
    """One precision in a fresh interpreter. Only this path imports GPU code."""
    cache = output.parent / "cache"
    cache.mkdir(exist_ok=False)
    for key in tuple(os.environ):
        if key.startswith(("MUMAXPLUS_FFT", "MUMAXPLUS_FUSE_", "MUMAXPLUS_VOLUME_",
                           "MUMAXPLUS_FILM_")):
            os.environ.pop(key)
    os.environ.update(MUMAXPLUS_FP_PRECISION=fp, MUMAXPLUS_FFT_CACHE=str(cache),
                      OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    lib = (build/backend/"V20"/fp/"src/bindings").resolve()
    sys.path[:0] = [str(lib), str(HERE.parents[1]), str(HERE)]
    import mumaxplus as mx
    from compare_fft20 import SPLIT, FFT8, timed, compare_samples

    if ((mx.GPU_BACKEND, mx.GPU_VARIANT, mx.FP_PRECISION) != (backend, "V20", fp)
            or Path(mx._cpp.__file__).resolve().parent != lib):
        raise RuntimeError("Unexpected V20 extension")
    gpu = mx._cpp.runtime_device()
    default = "C550" if backend == "METAX" else ""
    if os.getenv("MUMAXPLUS_EXPECT_DEVICE", default).casefold() not in gpu["name"].casefold():
        raise RuntimeError("Unexpected device")
    tol = 2e-5 if fp == "SINGLE" else 1e-11
    records = []
    for position, shape in enumerate(shapes(turn), 1):
        label = "A" if shape == SHAPES[0] else "C"
        # Use exactly the main comparison's preparations, warm-ups and timers.
        run = timed(mx, shape, REPEATS, output.parent/label, tol)
        run.update(turn=turn, position=position, precision=fp, grid=label, shape_xyz=shape)
        records.append(run)
    if len(list(cache.glob("route20-*.fft"))) != 2:
        raise RuntimeError("Expected two independently measured cache records")
    c, = [r for r in records if r["grid"] == "C"]
    forced = {}
    try:
        os.environ[SPLIT] = "fused"
        for layout in policies(turn):
            os.environ[FFT8] = layout
            path = output.parent/layout
            run = timed(mx, SHAPES[1], REPEATS, path, tol, control=True)
            run["errors"] = compare_samples(output.parent/"C", path, SHAPES[1],
                                            c, run, REPEATS, tol)
            forced[layout] = run
    finally:
        os.environ.pop(SPLIT, None)
        os.environ.pop(FFT8, None)
    c["controls"] = dict(order=policies(turn), runs=forced)
    device = {k: gpu[k] for k in ("name", "warp_size", "multiprocessors")}
    output.write_text(json.dumps(dict(records=records, device=device), allow_nan=False),
                      encoding="utf-8")


def positive(v):
    return type(v) in (int, float) and math.isfinite(v) and v > 0


def check_timing(run, shape, tol):
    assert run["fft_xyz"] == [2*n for n in shape] == run["split"]["fft_xyz"]
    assert all(positive(run[k]) for k in ("init_ms", "first_field_ms", "first_use_ms"))
    assert math.isclose(run["init_ms"] + run["first_field_ms"], run["first_use_ms"])
    assert set(run["us"]) == {"field", "step"}
    for samples in run["us"].values():
        assert len(samples) == REPEATS and all(positive(t) for t in samples)
    assert len(run["time_s"]) == len(run["energy_J"]) == REPEATS
    assert all(math.isfinite(t) for t in run["energy_J"])
    assert all(math.isclose(t, (3+i)*1e-14, rel_tol=tol) for i, t in enumerate(run["time_s"]))
    assert run["film_rk_steps"] == 0


def check_decision(run, shape):
    first = run["split"]
    assert first["requested"] == "auto" and (first["source"], first["cache_status"]) == ("probe", "saved")
    assert positive(first["probe_ms"]) and first["recheck"] == "none" and not first["corrected"]
    trials = first["trials_us"]
    assert set(trials) == {"native", "tiled", "strided", "fused"}
    assert all(positive(v) for v in trials.values())
    winner, threshold = "native", 0.95 * trials["native"]
    for name, value in sorted(trials.items()):
        if value < threshold:
            winner, threshold = name, value
    assert winner == first["selected"]
    layouts, expected = first["fft8_trials_us"], "none"
    if shape == SHAPES[1]:
        assert first["fft8_rounds"] in (6, 10)
        assert set(layouts) == {"legacy", "auto"} and all(positive(v) for v in layouts.values())
        assert trials["fused"] == min(layouts.values())
        if winner == "fused":
            expected = "auto" if layouts["auto"] < layouts["legacy"] else "legacy"
    else:
        assert layouts == {} and first["fft8_rounds"] == 0
    assert first["fft8"] == expected
    second = run["second_split"]
    assert second["source"] == "memory" and second["requested"] == "auto"
    for field in ("selected", "fft8", "probe_ms", "trials_us", "fft8_trials_us", "fft8_rounds", "fft_xyz"):
        assert first[field] == second[field]


def check_controls(run, turn, tol):
    ctrl = run["controls"]
    assert ctrl["order"] == list(policies(turn)) and set(ctrl["runs"]) == set(ctrl["order"])
    for policy in ctrl["order"]:
        trial = ctrl["runs"][policy]
        check_timing(trial, SHAPES[1], tol)
        info = trial["split"]
        assert info["requested"] == info["selected"] == "fused"
        assert info["source"] == "forced" and info["fft8"] == policy
        err = trial["errors"]
        assert run["time_s"] == trial["time_s"]
        assert math.isfinite(err["max_abs_T"]) and 0 <= err["scaled"] <= min(tol, err["max_abs_T"])
        assert len(err["abs_m"]) == len(err["norm"]) == REPEATS
        assert all(0 <= x <= tol for x in err["abs_m"]+err["norm"])
        peak = max(map(abs, run["energy_J"]))
        delta = max(abs(a-b) for a,b in zip(run["energy_J"], trial["energy_J"]))
        assert peak > 0 and err["relative_energy"] == delta/peak <= tol
        assert set(trial["events"]) == {"pad_us", "forward_us", "tensor_us", "inverse_us", "crop_us"}
        for values in trial["events"].values():
            assert len(values) == 8 and all(math.isfinite(v) and v >= 0 for v in values)


def validate(data):
    """Verify 12 fresh workers, 24 auto runs and 24 matched forced-layout runs."""
    if not __debug__:
        raise RuntimeError("Enable assertions")
    assert data["backend"] in ("METAX", "CUDA") and data["variant"] == "V20"
    assert data["rounds"] == ROUNDS and data["repeats"] == REPEATS
    devices, records = data["devices"], data["records"]
    assert len(records) == 2*len(devices) == 2*ROUNDS*len(PRECISIONS)
    dev = devices[0]
    assert set(dev) == {"name", "warp_size", "multiprocessors"} and dev["name"]
    assert positive(dev["warp_size"]) and positive(dev["multiprocessors"])
    if data["backend"] == "METAX":
        assert "C550" in dev["name"]
    assert all(d == dev for d in devices)
    it = iter(records)
    for fp in PRECISIONS:
        tol = 2e-5 if fp == "SINGLE" else 1e-11
        for turn in range(1, ROUNDS+1):
            for position, shape in enumerate(shapes(turn), 1):
                r = next(it)
                assert (r["precision"], r["turn"], r["position"]) == (fp, turn, position)
                assert tuple(r["shape_xyz"]) == shape
                assert r["grid"] == ("A" if shape == SHAPES[0] else "C")
                check_timing(r, shape, tol)
                check_decision(r, shape)
                for prefix in ("second", "revisit"):
                    absolute = r[prefix+"_abs_T"]
                    assert math.isfinite(absolute) and 0 <= r[prefix+"_scaled"] <= min(tol, absolute)
                if shape == SHAPES[1]:
                    check_controls(r, turn, tol)
                else:
                    assert "controls" not in r
    return len(records)


def collect(backend, build, output):
    if output.exists():
        raise FileExistsError(output)
    data = dict(backend=backend, variant="V20", rounds=ROUNDS, repeats=REPEATS, devices=[], records=[])
    for fp in PRECISIONS:
        for turn in range(1, ROUNDS+1):
            with tempfile.TemporaryDirectory() as folder:
                result = Path(folder).resolve()/"cold.json"
                cmd = [sys.executable, "-I", "-B", str(Path(__file__).resolve()),
                       backend, str(build), str(result), fp, str(turn)]
                subprocess.run(cmd, check=True, timeout=120)
                report = json.loads(result.read_text(encoding="utf-8"))
                data["devices"].append(report["device"])
                data["records"].extend(report["records"])
                print("Cold V20", backend, fp, turn, flush=True)
    n = validate(data)
    with output.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
    print("COLD20_PASS", backend, n, flush=True)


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
