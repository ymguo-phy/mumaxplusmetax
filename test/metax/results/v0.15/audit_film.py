"""Recompute V14/V15 film steps and V15 event statistics without a GPU.

Provide revision.txt and *film*.json in the results folder. Use --write once
to create the CSVs and run without it to check for changes byte for byte.
"""
import argparse
import csv
import io
from itertools import permutations
import json
import math
from pathlib import Path
import re
from statistics import median


SHAPES = ([512, 256, 1], [513, 257, 1])
ORDERS = list(permutations(("off", "packed", "auto")))
TOGGLES = (("off", "packed"), ("off", "auto"), ("packed", "auto"))
WORK = ("step", "demag_field", "effective_field")
STAGES = ["pad_us", "forward_us", "tensor_us", "inverse_us", "crop_us"]
PREFIX = "revision backend precision x y z"
RATIOS = "samples left_us right_us speedup rounds_faster"
ERRORS = "max_abs_m max_norm_error relative_energy"
RANGE = "r1 r2 r3 r4 r5 r6"
COLS = {
    "film-rounds": "round order v14_fft_x v14_fft_y v15_fft_x v15_fft_y v14_first_ms v15_first_ms "
                   "v14_source v15_source " + ERRORS + " demag_abs_T effective_abs_T",
    "film-summary": "workload " + RATIOS + " matched_rounds " + ERRORS + " max_abs_T " + RANGE,
    "film-toggle-summary": "left right " + RATIOS + " " + ERRORS + " " + RANGE,
    "film-stages": "workload round call mode " + " ".join(STAGES) + " fft_us total_us",
    "film-stage-summary": "workload events " + " ".join(STAGES) +
                          " fft_us total_us median_fft_fraction zero_durations",
}


def finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def paired(groups):
    a, b = [median(t for g in groups for t in g[k]) for k in (0, 1)]
    ratios = [median(x)/median(y) for x, y in groups]
    return [sum(len(g[0]) for g in groups), a, b, a/b, sum(v > 1 for v in ratios)], ratios


def check(left, right, errors, count, fp):
    tol, normtol = (2e-5, 2e-6) if fp == "SINGLE" else (1e-11, 1e-12)
    for d in (left, right):
        assert len(d["energy_J"]) == len(d["time_s"]) == count
        assert all(map(finite, d["energy_J"]))
        for values in d["us"].values():
            assert len(values) == count and all(finite(t) and t > 0 for t in values)
    assert left["time_s"] == right["time_s"]
    assert all(math.isclose(t, (3+i)*1e-14, rel_tol=tol) for i, t in enumerate(left["time_s"]))
    peak = max(map(abs, left["energy_J"]))
    diff = max(abs(a-b) for a, b in zip(left["energy_J"], right["energy_J"]))
    assert peak > 0 and diff/peak == errors["relative_energy"] <= tol
    assert len(errors["abs_m"]) == len(errors["norm"]) == count
    assert all(finite(x) and 0 <= x <= tol for x in errors["abs_m"])
    assert all(finite(x) and 0 <= x <= normtol for x in errors["norm"])
    for k in errors["abs_T"]:
        assert finite(errors["abs_T"][k]) and 0 <= errors["scaled"][k] <= tol
        assert errors["abs_T"][k] >= errors["scaled"][k]
    return [max(errors["abs_m"]), max(errors["norm"]), errors["relative_energy"]]


def validate(data):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    assert data["passed"] is True and data["variants"] == ["V14", "V15"]
    backend, fp, device = (data[k] for k in ("backend", "precision", "device"))
    assert backend in ("CUDA", "METAX") and fp in ("SINGLE", "DOUBLE")
    assert set(device) == {"name", "warp_size", "multiprocessors"}
    assert device["name"] and min(device["warp_size"], device["multiprocessors"]) > 0
    assert data["dt_s"] == 1e-14 and data["warmups"] == 2 and data["field_batch"] == 32
    assert data["profile_steps"] == 3 and data["profile_fields"] == 8
    assert len(data["rounds"]) == data["n_rounds"] > 0 and data["repeats"] > 0
    tables = {k: [] for k in COLS}
    for i, shape in enumerate(SHAPES):
        prefix = [backend, fp, *shape]
        groups = {key: [] for key in (*WORK, *TOGGLES)}
        errors = {key: [] for key in TOGGLES}
        events = {"step": [], "field": []}
        peaks, fields = [], []
        matches = 0
        for r, pair in enumerate(data["rounds"]):
            assert pair["order"] == ["V14", "V15"][::1 if r % 2 == 0 else -1]
            assert tuple(pair["toggle_order"]) == ORDERS[r % len(ORDERS)]
            assert len(pair["cases"]) == 2
            case = pair["cases"][i]
            assert case["shape_xyz"] == shape
            a, b, e = case["V14"], case["V15"], case["errors"]
            for run in (a, b):
                assert set(run["us"]) == set(WORK)
                assert 0 < run["first_use_ms"] < math.inf
                x, y, z = run["fft_xyz"]
                if i == 0:
                    assert [x, y, z] == [1024, 512, 1] and "tuning" not in run
                else:
                    t = run["tuning"]
                    assert t["selected_xy"] == [x, y] and z == 1
                    assert ((x in (1050, 1080, 1152) and y in (540, 576))
                            or (backend == "CUDA" and (x, y) == (1026, 514)))
                    assert t["source"] in ("policy", "disk", "probe")
                    assert 0 <= t["elapsed_ms"] <= run["first_use_ms"]
            matches += a["fft_xyz"] == b["fft_xyz"]
            peaks.append(check(a, b, e, data["repeats"], fp))
            assert set(e["abs_T"]) == set(WORK[1:])
            fields.append(e["abs_T"])
            origins = [v.get("tuning", {}).get("source", "none") for v in (a, b)]
            tables["film-rounds"].append([*prefix, r+1, ",".join(pair["order"]),
                *a["fft_xyz"][:2], *b["fft_xyz"][:2], a["first_use_ms"], b["first_use_ms"],
                *origins, *peaks[-1], *(e["abs_T"][k] for k in WORK[1:])])
            for key in WORK:
                groups[key].append((a["us"][key], b["us"][key]))
            for left, right in TOGGLES:
                u, v = (case["toggle"][mode] for mode in (left, right))
                assert u["fft_xyz"] == v["fft_xyz"] == b["fft_xyz"]
                diag = case["toggle_errors"][left+"_"+right]
                errors[left, right].append(check(u, v, diag, 5, fp))
                groups[left, right].append((u["us"]["step"], v["us"]["step"]))
            for workload, count, mode in (("step", 18, "llg"), ("field", 8, "field")):
                group = case["profile"][workload]
                assert len(group) == count
                for j, event in enumerate(group):
                    assert event["fused_exchange"] is (mode == "llg")
                    assert event["fft_xyz"] == b["fft_xyz"] and event["mode"] == mode
                    t = [event[k] for k in STAGES]
                    assert all(finite(k) and k >= 0 for k in t) and min(t[1], t[3]) > 0
                    row = [*t, t[1]+t[3], sum(t)]
                    events[workload].append(row)
                    tables["film-stages"].append([*prefix, workload, r+1, j+1, mode, *row])
        for key in WORK:
            stats, ratios = paired(groups[key])
            maximum = max(x.get(key, 0) for x in fields)
            tables["film-summary"].append([*prefix, key, *stats, matches,
                                           *map(max, zip(*peaks)), maximum, *ratios])
        for key in TOGGLES:
            stats, ratios = paired(groups[key])
            tables["film-toggle-summary"].append([*prefix, *key, *stats,
                                                  *map(max, zip(*errors[key])), *ratios])
        for name, rows in events.items():
            # Each total, FFT pair and fraction is formed within one call first.
            medians = [median(col) for col in zip(*rows)]
            fraction = median(row[-2]/row[-1] for row in rows)
            zeros = sum(row[:5].count(0) for row in rows)
            tables["film-stage-summary"].append([*prefix, name, len(rows), *medians, fraction, zeros])
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--revision")
    args = parser.parse_args()
    revision = args.revision or (args.root / "revision.txt").read_text().strip()
    assert re.fullmatch("[0-9a-f]{40}", revision)
    files = sorted(args.root.glob("*film*.json"))
    assert files, "Missing *film*.json"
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
    print("Verified", len(files), "V14/V15 film comparisons")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main()
