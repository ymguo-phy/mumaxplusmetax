"""Diagnose CUDA V19 FP32 route stability without changing the user's cache.

Run python -I -B refresh.py SOURCE BUILD NEW.json. Each model is measured
in its own process. The reference uses a separate native plan in the same
process after timing. All cache files, including the confirmation copy, are
temporary. Only the numerical and timing summaries are exported. audit(path)
requires only the Python standard library.
"""
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter_ns


SHAPES = [(96, 48, 12), (128, 64, 8)]
PAIRS, STEPS, TOL = 5, 11, 2e-5


def worker(src, build, case, cache):
    for k in tuple(os.environ):
        if k.startswith("MUMAXPLUS_"):
            del os.environ[k]
    os.environ.update(MUMAXPLUS_FP_PRECISION="SINGLE", MUMAXPLUS_FFT_CACHE=str(cache),
                      OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MPLBACKEND="Agg")
    lib = build / "CUDA/V19/SINGLE/src/bindings"
    sys.path[:0] = [str(lib), str(src), str(src / "test/metax")]
    import mumaxplus as mx
    import numpy as np
    from compare_volume15 import initial, DT, WARMUPS
    assert (mx.GPU_BACKEND, mx.GPU_VARIANT, mx.FP_PRECISION) == ("CUDA", "V19", "SINGLE")
    assert Path(mx._cpp.__file__).resolve().parent == lib and (DT, WARMUPS) == (1e-14, 2)
    shape = SHAPES[case]
    sync = mx._cpp.synchronize

    def evaluate():
        sync()
        start = perf_counter_ns()
        world, m, solver = initial(mx, shape, warmups=0)
        field = m.demag_field
        field._impl.exec()
        sync()
        first_ms = (perf_counter_ns() - start) / 1e6
        split = mx._cpp.fft_split_info()
        fields, states, times = [field.eval().copy()], [], []
        solver.steps(WARMUPS, initial_timestep=DT)
        for i in range(STEPS):
            sync()
            start = perf_counter_ns()
            solver.steps(1, initial_timestep=DT)
            sync()
            times.append((perf_counter_ns() - start) / 1000)
            assert math.isclose(solver.time, (WARMUPS+i+1)*DT, rel_tol=TOL)
            states.append(m.magnetization.eval().copy())
            fields.append(field.eval().copy())
        return dict(split=split, first_use_ms=first_ms, step_us=times), fields, states

    result, fields, states = evaluate()
    gc.collect()
    os.environ.update(MUMAXPLUS_FFT_CACHE="off", MUMAXPLUS_FFT_PLAN="off",
                      MUMAXPLUS_FFT_SPLIT="native")
    ref, native_fields, native_states = evaluate()
    assert ref["split"]["selected"] == "native" and ref["split"]["source"] == "forced"

    def compare(a, b):
        assert a.shape == b.shape == (3, *shape[::-1])
        assert np.isfinite(a).all() and np.isfinite(b).all() and np.any(b)
        delta = float(np.max(np.abs(a-b)))
        assert delta <= TOL
        return delta

    result.update(device=mx._cpp.runtime_device()["name"],
                  abs_T=[compare(a, b) for a, b in zip(fields, native_fields)],
                  abs_m=[compare(a, b) for a, b in zip(states, native_states)])
    print(json.dumps(result, allow_nan=False))


def recommend(pairs):
    """Rank repeatable routes by pooled warm step median. Ignore cold timings."""
    by_route = {}
    for index, pair in enumerate(pairs, 1):
        s = pair["warm"]["split"]
        by_route.setdefault((s["selected"], s["fft8"]), []).append(index)
    groups = []
    for (mode, layout), ids in sorted(by_route.items()):
        times = {i: pairs[i-1]["warm"]["step_us"] for i in ids}
        center = median(t for row in times.values() for t in row)
        nearest = min(ids, key=lambda i: (abs(median(times[i])-center), i))
        groups.append(dict(selected=mode, fft8=layout, pairs=ids,
                           warm_step_us=center, nearest_pair=nearest))
    eligible = [g for g in groups if len(g["pairs"]) >= 2]
    winner = min(eligible, key=lambda g: g["warm_step_us"]) if eligible else None
    return groups, winner


def check_sample(sample, shape, device, cold=None):
    assert sample["device"] == device
    s = sample["split"]
    assert s["requested"] == "auto" and s["fft_xyz"] == [2*n for n in shape]
    expected = ("probe", "saved") if cold is None else ("disk", "hit")
    assert (s["source"], s["cache_status"]) == expected
    assert math.isfinite(s["validation_ms"]) and s["validation_ms"] >= 0
    trials = s["trials_us"]
    assert set(trials) == {"native", "fused", "strided", "tiled"}
    assert all(math.isfinite(t) and t > 0 for t in
               [s["probe_ms"], sample["first_use_ms"], *trials.values(), *sample["step_us"]])
    best = min(sorted(trials), key=trials.get)
    assert s["selected"] == (best if trials[best] < .95*trials["native"] else "native")
    layout = shape[2] == 8 and s["selected"] == "fused"
    assert s["fft8"] in (("auto", "legacy") if layout else ("none",))
    assert len(sample["step_us"]) == len(sample["abs_m"]) == STEPS
    assert len(sample["abs_T"]) == STEPS+1
    assert all(0 <= t <= TOL for t in sample["abs_T"] + sample["abs_m"])
    assert re.fullmatch("[0-9a-f]{64}", sample["record_sha256"])
    if cold is not None:
        assert sample["record_sha256"] == cold["record_sha256"]
        for k in ("selected", "fft8", "probe_ms", "trials_us"):
            assert s[k] == cold["split"][k]


def validate(data):
    assert (data["backend"], data["precision"], data["variant"]) == ("CUDA", "SINGLE", "V19")
    assert (data["dt_s"], data["warmups"], data["repeats"]) == (1e-14, 2, STEPS)
    assert len(data["cases"]) == len(SHAPES) and data["device"]
    confirmations = 0
    for shape, row in zip(SHAPES, data["cases"]):
        pairs = row["pairs"]
        assert tuple(row["shape_xyz"]) == shape and len(pairs) == PAIRS
        for p in pairs:
            check_sample(p["cold"], shape, data["device"])
            check_sample(p["warm"], shape, data["device"], p["cold"])
        groups, winner = recommend(pairs)
        assert row["groups"] == groups and row["recommendation"] == winner
        if winner is None:
            assert row["confirm"] is None
        else:
            check_sample(row["confirm"], shape, data["device"], pairs[winner["nearest_pair"]-1]["cold"])
            confirmations += 1
    return dict(cold=PAIRS*len(SHAPES), warm=PAIRS*len(SHAPES), confirm=confirmations)


def audit(path):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    return validate(json.loads(Path(path).read_text(encoding="utf8")))


def run(src, build, output):
    if output.exists():
        raise FileExistsError(output)
    data = dict(backend="CUDA", precision="SINGLE", variant="V19",
                dt_s=1e-14, warmups=2, repeats=STEPS, cases=[])

    def measure(directory, cold=None):
        cmd = [sys.executable, "-I", "-B", __file__, str(src), str(build),
               "--worker", str(case), str(directory)]
        result = json.loads(subprocess.check_output(cmd, text=True).splitlines()[-1])
        path, = directory.glob("route19-*.fft")
        assert path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= 8192
        result["record_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        check_sample(result, shape, data.setdefault("device", result["device"]), cold)
        return result, path

    for case, shape in enumerate(SHAPES):
        pairs, records = [], []
        with tempfile.TemporaryDirectory() as tmp:
            for i in range(PAIRS):
                folder = Path(tmp) / str(i+1)
                folder.mkdir()
                cold, record = measure(folder)
                warm, _ = measure(folder, cold)
                pairs.append(dict(cold=cold, warm=warm))
                records.append(record)
            groups, winner = recommend(pairs)
            confirmation = None
            if winner is not None:
                idx = winner["nearest_pair"]-1
                folder = Path(tmp) / "confirm"
                folder.mkdir()
                original = records[idx]
                (folder / original.name).write_bytes(original.read_bytes())
                confirmation, _ = measure(folder, pairs[idx]["cold"])
            data["cases"].append(dict(shape_xyz=list(shape), pairs=pairs, groups=groups,
                                      recommendation=winner, confirm=confirmation))
    validate(data)
    with output.open("x", encoding="utf8", newline="\n") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
    print("Verified CUDA route refresh", audit(output))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    source, build = [Path(p).resolve() for p in sys.argv[1:3]]
    if len(sys.argv) == 6 and sys.argv[3] == "--worker":
        worker(source, build, int(sys.argv[4]), Path(sys.argv[5]))
    elif len(sys.argv) == 4:
        run(source, build, Path(sys.argv[3]))
    else:
        sys.exit(__doc__)
