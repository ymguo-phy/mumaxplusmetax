"""Recompute V15/V16 timings, numerical summaries, plan and tuning tables.

Use validate(data) during capture. For release CSVs put revision.txt and
*-fft-*.json in one directory. Use --root DIR --write once, then omit
--write to verify the tables byte for byte. No GPU or NumPy is needed.
"""
import argparse
import csv
import io
import json
import math
from pathlib import Path
import re
from statistics import median


FIXED = ([128, 64, 8], [96, 48, 12], [512, 256, 1])
TUNED = ([105, 63, 9], [98, 56, 12])
SHAPES = FIXED + TUNED
VARIANTS = ["V15", "V16"]
WORK = ("step", "field", "first_use", "second_first_use")
COUNTERS = ("created hits fallbacks live users explicit_live requested_bytes "
            "workspace_bytes spectrum_bytes saved_bytes")
PREFIX = "revision backend precision x y z"
ERRORS = "max_abs_T max_abs_m max_norm_error relative_energy"
RATIOS = "speedup rounds_faster r1 r2 r3 r4 r5 r6"
COLS = {
    "fft-trajectory": "step time_s v15_J v16_J abs_m norm relative_energy",
    "fft-summary": "workload samples v15_us v16_us " + RATIOS + " " + ERRORS,
    "fft-steps": "round sample v15_step_us v16_step_us v15_field_us v16_field_us "
                 "time_s v15_energy_J v16_energy_J abs_m norm_error",
    "fft-rounds": "round first_variant v15_fft_x v15_fft_y v15_fft_z v16_fft_x v16_fft_y "
                  "v16_fft_z source policy cache_status hits elapsed_ms probe_ms "
                  "v15_init_ms v16_init_ms v15_first_field_ms v16_first_field_ms "
                  "v15_first_use_ms v16_first_use_ms v15_second_first_use_ms v16_second_first_use_ms "
                  "v15_step_us v16_step_us v15_field_us v16_field_us v15_second_abs_T "
                  "v16_second_abs_T v15_revisit_abs_T v16_revisit_abs_T " + ERRORS,
    "fft-trials": "round source candidate fft_x fft_y fft_z ms selected",
    "fft-plans": "round phase " + COUNTERS,
    "fft-control": "samples off_us auto_us " + RATIOS + " max_abs_T",
}


def finite(v):
    return type(v) in (int, float) and math.isfinite(v)


def positive(v):
    return finite(v) and v > 0


def nonnegative(v):
    return finite(v) and v >= 0


def ratios(groups):
    a, b = [median(t for pair in groups for t in pair[i]) for i in (0, 1)]
    runs = [median(x)/median(y) for x, y in groups]
    return [sum(len(pair[0]) for pair in groups), a, b, a/b, sum(t > 1 for t in runs), *runs]


def check_tuning(row, shape, grid, fp, history):
    """Recompute the grid-selection rule from recorded candidate timings."""
    base = [2*n if n > 1 else n for n in shape]
    if shape in FIXED:
        assert row is None and grid == base
        return []
    assert row is not None, f"Missing 3D tuning record for {shape}"
    assert row["policy"] == ("volume-fast" if fp == "SINGLE" else "volume-full")
    assert row["source"] in ("disk", "probe")
    assert positive(row["elapsed_ms"]) and positive(row["probe_ms"])
    assert type(row["hits"]) is int and row["hits"] >= 0
    assert row["memory_bypasses"] == 0 and row["selected_xyz"] == grid
    trials = row["trials"]
    assert trials and len({tuple(t["grid_xyz"]) for t in trials}) == len(trials)
    assert trials[0]["grid_xyz"] == base
    if history is None:
        assert row["source"] == "probe"
    if row["source"] == "disk":
        assert row["cache_status"] == "hit" and (trials, row["probe_ms"]) == history
    else:
        assert row["probe_ms"] <= row["elapsed_ms"]
    for t in trials:
        assert positive(t["ms"]) and len(t["grid_xyz"]) == 3
        assert 4*math.prod(t["grid_xyz"]) <= 5*math.prod(base)
        for n, lower in zip(t["grid_xyz"], base):
            assert type(n) is int and n >= lower and n % 2 == 0
            for p in (2, 3, 5, 7):
                while n % p == 0:
                    n //= p
            assert n == 1
    best = min(trials, key=lambda t: t["ms"])
    threshold = 0.95 if fp == "SINGLE" else 0.97
    pick = best if best["ms"] < threshold * trials[0]["ms"] else trials[0]
    assert grid == pick["grid_xyz"]
    return trials


def check_plans(plans, fp):
    assert set(plans) == {"before", "first", "second"}
    prev = None
    for phase in ("before", "first", "second"):
        p = plans[phase]
        assert all(type(p[k]) is int and p[k] >= 0 for k in COUNTERS.split())
        assert p["users"] >= p["live"] >= p["explicit_live"]
        assert p["workspace_bytes"] <= p["requested_bytes"]
        if p["live"] == 1:
            expected = ((p["users"]-1)*p["spectrum_bytes"]
                        + p["users"]*p["requested_bytes"] - p["workspace_bytes"])
            assert p["saved_bytes"] == expected
        if fp == "SINGLE":
            assert not any(p[k] for k in COUNTERS.split())
        if prev is not None:
            assert all(p[k] >= prev[k] for k in ("created", "hits", "fallbacks"))
        prev = p


def check_run(run, count, tol):
    for key in ("init_ms", "first_field_ms", "first_use_ms", "second_first_use_ms"):
        assert positive(run[key])
    assert math.isclose(run["init_ms"] + run["first_field_ms"], run["first_use_ms"])
    assert set(run["us"]) == {"field", "step"}
    for values in run["us"].values():
        assert len(values) == count and all(positive(t) for t in values)
    assert len(run["energy_J"]) == len(run["time_s"]) == count
    assert all(finite(v) for v in run["energy_J"])
    for j, t in enumerate(run["time_s"]):
        assert positive(t) and math.isclose(t, (3+j)*1e-14, rel_tol=tol)
    for k in ("second_abs_T", "revisit_abs_T"):
        assert nonnegative(run[k])


def validate(data):
    """The full fields and magnetization arrays are compared during collection."""
    if not __debug__:
        raise RuntimeError("Enable assertions")
    assert data["passed"] is True and data["variants"] == VARIANTS
    backend, fp, device = (data[k] for k in ("backend", "precision", "device"))
    assert backend in ("CUDA", "METAX") and fp in ("SINGLE", "DOUBLE")
    assert set(device) == {"name", "warp_size", "multiprocessors"}
    assert device["name"] and min(device["warp_size"], device["multiprocessors"]) > 0
    assert data["dt_s"] == 1e-14 and data["warmups"] == 2
    assert data["field_batch"] == 8 and data["control_repeats"] == 5
    count = data["repeats"]
    assert len(data["rounds"]) == data["n_rounds"] > 0 and count > 0
    tol = 2e-5 if fp == "SINGLE" else 1e-11
    tables = {k: [] for k in COLS}
    for i, shape in enumerate(SHAPES):
        head = [backend, fp, *shape]
        groups = {k: [] for k in WORK}
        peaks, controls, ctrl_errors = [], [], []
        history = None
        for r, pair in enumerate(data["rounds"]):
            key = [*head, r+1]
            assert pair["order"] == VARIANTS[::1 if r % 2 == 0 else -1]
            assert len(pair["cases"]) == len(SHAPES)
            case = pair["cases"][i]
            assert case["shape_xyz"] == shape
            a, b, e = case["V15"], case["V16"], case["errors"]
            for run in (a, b):
                check_run(run, count, tol)
            assert a["fft_xyz"] == [2*n if n > 1 else n for n in shape]
            assert a["time_s"] == b["time_s"]
            assert len(e["abs_m"]) == len(e["norm"]) == count
            assert all(nonnegative(t) and t <= tol for t in e["abs_m"] + e["norm"])
            assert nonnegative(e["max_abs_T"]) and nonnegative(e["scaled"])
            assert e["scaled"] <= min(tol, e["max_abs_T"])
            peak = max(map(abs, a["energy_J"]))
            delta = max(abs(l-h) for l, h in zip(a["energy_J"], b["energy_J"]))
            assert peak > 0 and e["relative_energy"] == delta / peak <= tol
            errors = [e["max_abs_T"], max(e["abs_m"]), max(e["norm"]), e["relative_energy"]]
            peaks.append(errors)

            if r+1 == data["n_rounds"] and shape in TUNED:
                rows = e["trajectory"]
                assert [t["step"] for t in rows] == [0, 1, 8, 32, 64, 128, 256]
                peak = max(abs(t["v15_J"]) for t in rows)
                assert finite(peak) and peak > 0
                for t in rows:
                    assert math.isclose(t["time_s"], t["step"]*data["dt_s"], rel_tol=tol)
                    assert t["relative_energy"] == abs(t["v15_J"]-t["v16_J"])/peak
                    assert all(nonnegative(t[k]) and t[k] <= tol
                               for k in ("relative_energy", "abs_m", "norm"))
                    tables["fft-trajectory"].append(
                        [*head, *(t[k] for k in COLS["fft-trajectory"].split())])
            else:
                assert "trajectory" not in e
            row = b["tuning"]
            trials = check_tuning(row, shape, b["fft_xyz"], fp, history)
            if trials:
                history = (trials, row["probe_ms"])
                for j, trial in enumerate(trials):
                    grid = trial["grid_xyz"]
                    tables["fft-trials"].append(
                        [*key, row["source"], j+1, *grid, trial["ms"], int(grid == b["fft_xyz"])])
            check_plans(b["plan"], fp)
            for phase in ("before", "first", "second"):
                values = b["plan"][phase]
                tables["fft-plans"].append([*key, phase, *(values[k] for k in COUNTERS.split())])
            for j in range(count):
                tables["fft-steps"].append([
                    *key, j+1, a["us"]["step"][j], b["us"]["step"][j],
                    a["us"]["field"][j], b["us"]["field"][j], a["time_s"][j],
                    a["energy_J"][j], b["energy_J"][j], e["abs_m"][j], e["norm"][j]])
            for k in WORK:
                groups[k].append([run["us"][k] if k in ("field", "step") else
                                  [1000*run[k+"_ms"]] for run in (a, b)])
            info = ([row[k] for k in ("source", "policy", "cache_status", "hits",
                                      "elapsed_ms", "probe_ms")] if row else ["fixed", "", "", 0, 0, 0])
            tables["fft-rounds"].append([
                *key, pair["order"][0], *a["fft_xyz"], *b["fft_xyz"], *info,
                *(run[k] for k in ("init_ms", "first_field_ms", "first_use_ms",
                                   "second_first_use_ms") for run in (a, b)),
                *(median(run["us"][k]) for k in ("step", "field") for run in (a, b)),
                *(run[k] for k in ("second_abs_T", "revisit_abs_T") for run in (a, b)), *errors])

            if shape in FIXED and fp == "DOUBLE":
                c = b["control"]
                assert c["order"] == ["off", "auto"][::1 if r % 2 == 0 else -1]
                x, y = (c["field_us"][mode] for mode in ("off", "auto"))
                assert len(x) == len(y) == 5 and all(positive(t) for t in x + y)
                assert nonnegative(c["scaled"]) and nonnegative(c["max_abs_T"])
                assert c["scaled"] <= min(tol, c["max_abs_T"])
                controls.append((x, y))
                ctrl_errors.append(c["max_abs_T"])
            else:
                assert "control" not in b
        for label, times in groups.items():
            tables["fft-summary"].append([*head, label, *ratios(times), *map(max, zip(*peaks))])
        if controls:
            tables["fft-control"].append([*head, *ratios(controls), max(ctrl_errors)])
    return tables


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--write", action="store_true")
    p.add_argument("--revision")
    args = p.parse_args()
    revision = args.revision or (args.root / "revision.txt").read_text().strip()
    assert re.fullmatch("[0-9a-f]{40}", revision)
    files = sorted(args.root.glob("*-fft-*.json"))
    assert files, "Missing *-fft-*.json"
    tables = {key: [] for key in COLS}
    devices, seen = {}, set()
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        assert data["n_rounds"] == 6 and data["repeats"] == 11
        key = (data["backend"], data["precision"])
        assert key not in seen and data["device"] == devices.setdefault(key[0], data["device"])
        seen.add(key)
        for k, rows in validate(data).items():
            tables[k].extend(rows)
    for key, rows in tables.items():
        buf = io.StringIO(newline="")
        out = csv.writer(buf, lineterminator="\n")
        columns = (PREFIX + " " + COLS[key]).split()
        out.writerow(columns)
        for row in rows:
            assert len(row)+1 == len(columns)
            out.writerow([revision, *row])
        path = args.root/(key+".csv")
        expected = buf.getvalue().encode()
        if args.write:
            path.write_bytes(expected)
        assert path.read_bytes() == expected, f"Stale {path.name}"
        print(path.name, len(rows), "rows")
    print("Verified", len(files), "V15/V16 comparisons")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main()
