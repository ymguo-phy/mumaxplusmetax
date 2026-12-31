"""Recompute V14/V15 3-D steps and V15 event statistics without a GPU.

Provide revision.txt and *volume*.json in the results folder. Use --write once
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


SHAPES = ([128, 64, 8], [96, 48, 12])
ORDERS = list(permutations(("off", "exchange", "on")))
LABELS = {"main": ("V14", "V15"), "toggle": ("off", "on"),
          "exchange": ("off", "exchange"), "rk": ("exchange", "on")}
STAGES = ["pad_us", "forward_us", "tensor_us", "inverse_us", "crop_us"]
PREFIX = "revision backend precision x y z"
COLS = {
    "trajectory": "step time_s v14_J v15_J max_abs_m max_norm_error energy_error",
    "steps": "comparison round order sample left right left_us right_us time_s "
             "left_energy_J right_energy_J max_abs_m max_norm_error relative_energy",
    "step-summary": "comparison left right samples left_us right_us speedup rounds_faster "
                    "max_abs_m max_norm_error max_relative_energy r1 r2 r3 r4 r5 r6",
    "stages": "workload round call mode " + " ".join(STAGES) + " fft_us total_us",
    "stage-summary": "workload events " + " ".join(STAGES) +
                     " fft_us total_us median_fft_fraction zero_durations",
}


def finite(v):
    return type(v) in (int, float) and math.isfinite(v)


def validate(data):
    """Return rows for one JSON. Numerical arrays were checked at collection."""
    if not __debug__:
        raise RuntimeError("Enable assertions")
    assert data["passed"] is True and data["variants"] == ["V14", "V15"]
    backend, fp, device = (data[k] for k in ("backend", "precision", "device"))
    assert backend in ("CUDA", "METAX") and fp in ("SINGLE", "DOUBLE")
    assert set(device) == {"name", "warp_size", "multiprocessors"}
    assert device["name"] and min(device["warp_size"], device["multiprocessors"]) > 0
    assert data["dt_s"] == 1e-14 and data["warmups"] == 2 and data["toggle_repeats"] == 5
    assert data["profile_steps"] == 3 and data["profile_fields"] == 8
    assert len(data["rounds"]) == data["n_rounds"] > 0 and data["repeats"] > 0
    tol = 2e-5 if fp == "SINGLE" else 1e-11
    tables = {k: [] for k in COLS}
    trajectory = data["trajectory"]
    assert [r["step"] for r in trajectory] == [0, 1, 8, 32, 64, 128, 256]
    peak = max(abs(r["v14_J"]) for r in trajectory)
    assert 0 < peak < math.inf
    for row in trajectory:
        assert all(finite(v) for v in row.values())
        assert math.isclose(row["time_s"], row["step"] * 1e-13, rel_tol=tol)
        assert row["energy_error"] == abs(row["v14_J"]-row["v15_J"])/peak
        assert all(0 <= row[k] <= tol for k in ("max_abs_m", "max_norm_error", "energy_error"))
        tables["trajectory"].append([backend, fp, *SHAPES[0], *(row[k] for k in COLS["trajectory"].split())])
    for i, shape in enumerate(SHAPES):
        prefix = [backend, fp, *shape]
        times = {key: [] for key in LABELS}
        errors = {key: [] for key in LABELS}
        events = {"step": [], "field": []}
        for r, pair in enumerate(data["rounds"]):
            assert pair["order"] == ["V14", "V15"][::1 if r % 2 == 0 else -1]
            assert tuple(pair["toggle_order"]) == ORDERS[r % len(ORDERS)]
            assert len(pair["cases"]) == len(SHAPES)
            case = pair["cases"][i]
            assert case["shape_xyz"] == shape
            seen = {}
            for label, (left, right) in LABELS.items():
                order = pair["order" if label == "main" else "toggle_order"]
                rows = case[label]
                assert len(rows) == (data["repeats"] if label == "main" else 5)
                for j, sample in enumerate(rows):
                    a, b = sample[left], sample[right]
                    for key in (left, right):
                        v = sample[key]
                        assert finite(v["us"]) and v["us"] > 0
                        assert finite(v["energy_J"]) and v["energy_J"] != 0
                        assert v == seen.setdefault((key, j), v)
                    assert a["time_s"] == b["time_s"]
                    assert math.isclose(a["time_s"], (j+3)*1e-14, rel_tol=tol)
                    de = abs((a["energy_J"]-b["energy_J"])/a["energy_J"])
                    assert de == sample["relative_energy"]
                    checks = [sample["max_abs_m"], sample["max_norm_error"], de]
                    assert all(finite(x) and 0 <= x <= tol for x in checks)
                    errors[label].append(checks)
                    tables["steps"].append([*prefix, label, r+1, ",".join(order), j+1, left, right,
                                            a["us"], b["us"], a["time_s"], a["energy_J"],
                                            b["energy_J"], *checks])
                times[label].append([[s[k]["us"] for s in rows] for k in (left, right)])
            for workload, count, mode in (("step", 18, "llg"), ("field", 8, "field")):
                group = case["profile"][workload]
                assert len(group) == count
                for j, event in enumerate(group):
                    assert event["fused_exchange"] is (mode == "llg")
                    assert event["fft_xyz"] == [2*k for k in shape] and event["mode"] == mode
                    t = [event[k] for k in STAGES]
                    assert all(finite(k) and k >= 0 for k in t) and min(t[1], t[3]) > 0
                    row = [*t, t[1]+t[3], sum(t)]
                    events[workload].append(row)
                    tables["stages"].append([*prefix, workload, r+1, j+1, mode, *row])
        for label, groups in times.items():
            a, b = [median(t for g in groups for t in g[k]) for k in (0, 1)]
            ratios = [median(x)/median(y) for x, y in groups]
            peak = [max(col) for col in zip(*errors[label])]
            tables["step-summary"].append([*prefix, label, *LABELS[label], len(errors[label]),
                                           a, b, a/b, sum(v > 1 for v in ratios), *peak, *ratios])
        for name, rows in events.items():
            # Each total, FFT pair and fraction is formed within one call first.
            medians = [median(col) for col in zip(*rows)]
            fraction = median(row[-2]/row[-1] for row in rows)
            zeros = sum(row[:5].count(0) for row in rows)
            tables["stage-summary"].append([*prefix, name, len(rows), *medians, fraction, zeros])
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--revision")
    args = parser.parse_args()
    revision = args.revision or (args.root / "revision.txt").read_text().strip()
    assert re.fullmatch("[0-9a-f]{40}", revision)
    files = sorted(args.root.glob("*volume*.json"))
    assert files, "Missing *volume*.json"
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
    print("Verified", len(files), "V14/V15 volume comparisons")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main()
