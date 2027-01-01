"""Read-only V21 verification with Python 3.10+ and no GPU.

Run from a release containing the four paired, two independent plane and two cold-start
JSONs and corresponding CSV exports.
Use --root DIR for a separate data directory. --receipt PATH additionally
checks a private cloud receipt against the public provenance and settlement.
The recorded samples, errors and FFT decisions are checked offline.
This cannot remeasure timings, reconstruct discarded fields or query a live GPU.
"""
import argparse
import csv
from hashlib import sha256
from datetime import datetime
from decimal import Decimal
from itertools import product
import json
import math
from pathlib import Path
from statistics import median
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
DEVICES = ("CUDA", "METAX")
PRECISIONS = ("SINGLE", "DOUBLE")
FULL_V21 = 543
FOCUSED_V21 = 409
TESTS = {"V20": 487, "V21": FULL_V21}
PAYMENTS = ("metax_coupon_cny", "cash_cny", "balance_cny", "credit_cny", "other_voucher_cny")
GRIDS = ((96, 48, 12), (128, 64, 16), (128, 64, 8),
         (512, 256, 1), (128, 64, 12), (96, 48, 16))


def rows(root, name):
    with (root / (name+".csv")).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames), name
        result = list(reader)
        assert all(None not in r and None not in r.values() for r in result), name
        return result


def unique_object(pairs):
    data = dict(pairs)
    assert len(data) == len(pairs), "Duplicate field in JSON"
    return data


def receipt(root, path, rev):
    records = rows(root, "c550-provenance")
    meta = {r["key"]: r["value"] for r in records}
    assert len(meta) == len(records)
    assert meta["revision"] == rev and meta["device"] == "MetaX C550"
    for key, length in (("source_sha256", 64), ("archive_sha256", 64), ("pybind11", 40)):
        assert re.fullmatch("[0-9a-f]{%d}" % length, meta[key]), key
    assert int(meta["archive_bytes"]) > 0 and int(meta["focused_single_passed"]) == FOCUSED_V21
    assert int(meta["gpu_count"]) == 1 and int(meta["rented_gpu_memory_GB"]) > 0
    if "notebook_sha256" in meta:
        assert re.fullmatch("[0-9a-f]{64}", meta["notebook_sha256"])
    if path is None:
        return meta

    run = json.loads(path.read_text(encoding="utf-8-sig"), parse_float=Decimal,
                     object_pairs_hook=unique_object)
    keys = ("revision", "source_sha256", "archive_sha256", "archive_bytes", "device",
            "pybind11", "gpu_count", "rented_gpu_memory_GB")
    assert all(meta[k] == str(run[k]) for k in keys)
    if "notebook_sha256" in meta and "notebook_sha256" in run:
        assert meta["notebook_sha256"] == run["notebook_sha256"]
    if "archive_crc_checked" in run:
        assert run["archive_crc_checked"] is True
    bench = run["benchmark"]
    assert bench["complete"] is True
    if "stages" in bench:
        assert bench["stages"] and all(v == "passed" for v in bench["stages"].values())
    assert int(meta["focused_single_passed"]) == bench["focused_single_passed"]
    for fp in PRECISIONS:
        assert bench["regression"][fp] == TESTS and bench["fft_rounds"][fp] == 6
    assert run["running_instances_after_shutdown"] == 0
    stopped = datetime.fromisoformat(run["stopped_observed"])
    if "shutdown_requested" in run:
        assert datetime.fromisoformat(run["shutdown_requested"]) <= stopped
    if "stopped_after_refresh" in run:
        assert stopped <= datetime.fromisoformat(run["stopped_after_refresh"])
    bill = run["billing"]
    assert bill["settled"] is True and bill["settlements"]
    for k in PAYMENTS:
        debits = [Decimal(str(item[k])) for item in bill["settlements"]]
        assert all(v.is_finite() and v >= 0 for v in debits)
        assert sum(debits) == Decimal(str(bill[k])), f"Settlement mismatch: {k}"
    if "metax_coupon_before_cny" in bill and "metax_coupon_after_cny" in bill:
        delta = Decimal(str(bill["metax_coupon_before_cny"])) - Decimal(str(bill["metax_coupon_after_cny"]))
        assert delta == Decimal(str(bill["metax_coupon_cny"]))
    print("Verified private receipt, regression totals, shutdown and settlements")
    return meta


def check_tests(root):
    checks, pulses = rows(root, "checks"), rows(root, "long-line")
    groups = set(product(DEVICES, PRECISIONS, TESTS))
    for table in (checks, pulses):
        assert {(r["backend"], r["precision"], r["variant"]) for r in table} == groups
    for backend, fp, var in groups:
        def matching(table):
            return [r for r in table if (r["backend"], r["precision"], r["variant"])
                    == (backend, fp, var)]
        subset = matching(checks)
        suites = {r["suite"]: int(r["passed"]) for r in subset}
        assert len(suites) == len(subset) and suites.pop("metax_tests") == TESTS[var]
        if suites:
            assert backend == "CUDA" and suites == {"demag_pbc_interface_and_discrete": 81}
        for r in subset:
            elapsed = float(r["pytest_time_s"])
            assert math.isfinite(elapsed) and elapsed > 0
        pair = matching(pulses)
        assert sorted(int(r["position"]) for r in pair) == [0, 262143]
        for r in pair:
            assert (int(r["cells"]), int(r["fft_length"])) == (262144, 524288)
            assert 0 <= float(r["max_abs_T"]) <= (2e-5 if fp == "SINGLE" else 1e-11)


def check_route(row, version, fp, shape):
    """Recompute the executable's 5% gate and exact layout tie-break."""
    trials = row["trials_us"]
    assert row["requested"] == "auto" and row["fft_xyz"] == [2*n if n > 1 else 1 for n in shape]
    names = {"native", "tiled", "strided"}
    if shape[2] in (8, 12, 16):
        names.add("fused")
    assert set(trials) == names
    assert 0 < row["probe_ms"] < 3600000
    # Only a disk lookup records validation time, even when it picks native.
    assert (row["validation_ms"] > 0) == (row["source"] == "disk")
    winner, cutoff = "native", 0.95 * trials["native"]
    for label, us in sorted(trials.items()):
        assert type(us) in (int, float) and 0 < us < 3600000000
        if us < cutoff:
            winner, cutoff = label, us
    assert row["selected"] == winner
    times = row["fft8_trials_us"]
    if shape[2] == 8:
        assert set(times) == {"legacy", "auto"} and row["fft8_rounds"] in (6, 10)
        assert all(0 < t < 3600000000 for t in times.values())
        # A close first vote requires four more samples. Its original
        # medians cannot be recovered from the ten-round final result.
        if row["fft8_rounds"] == 6:
            assert min(times.values()) < 0.95 * max(times.values())
        threshold = 0.98 if version == "V21" and fp == "SINGLE" else 1.
        layout = "auto" if times["auto"] < threshold * times["legacy"] else "legacy"
        assert trials["fused"] == times[layout]
        assert row["fft8"] == (layout if winner == "fused" else "none")
    else:
        assert not times and row["fft8_rounds"] == 0 and row["fft8"] == "none"


def check_models(case, version, fp, shape):
    v = case[version]
    a, b = v["plan"]["first"], v["plan"]["second"]
    first, second = v["split"], v["second_split"]
    for info, stats in ((first, a), (second, b)):
        check_route(info, version, fp, shape)
        assert info["shared_workspace"] is (info["inner_workspace_bytes"] > 0)
        if info["shared_workspace"]:
            assert stats["explicit_live"] and info["inner_workspace_bytes"] <= stats["workspace_bytes"]
    assert second["source"] == "memory" and second["validation_ms"] == 0
    if second["reused"]:
        assert b["hits"] > a["hits"]
        for key in ("selected", "fft8", "shared_workspace", "inner_workspace_bytes"):
            assert first[key] == second[key]
    if a["live"] == b["live"] == 1 and b["hits"] > a["hits"]:
        x, y, z = v["fft_xyz"]
        assert a["users"] == 1 and b["users"] == 2
        size = (24 if fp == "SINGLE" else 48) * (x//2 + 1) * y * z
        assert a["spectrum_bytes"] == b["spectrum_bytes"] == size
    if "trajectory_split" in v:
        check_route(v["trajectory_split"], version, fp, shape)


def check_steps(data):
    """Independently reconstruct the complete-step choices and cache hits.

    First model measurements count once. A successful cross-process replay
    must retain the six measurements of each original candidate exactly.
    """
    fp = data["precision"]
    counts = {"probe": 0, "disk": 0, "skip": 0, "candidates": 0, "switched": 0}
    for i, shape in enumerate(GRIDS):
        layers = shape[2]
        decisions = []
        for turn, pair in enumerate(data["rounds"]):
            model = pair["cases"][i]["V21"]
            info = model["step_after"]
            assert info == model["step_final"]
            if layers == 1 or model["split"]["selected"] != "fused":
                assert info["source"] == "skip" and not info["trials_us"]
                counts["skip"] += 1
                continue
            source = "probe" if turn == 0 else "disk"
            assert info["source"] == source and info["rounds"] == 6
            counts[source] += 1
            layouts = ("auto", "legacy") if layers == 8 else ("none",)
            base = "1-" + (("legacy" if fp == "SINGLE" else "auto") if layers == 8 else "none")
            trials = info["trials_us"]
            assert info["baseline"] == base
            assert set(trials) == {f"{c}-{l}" for c in (1, 3, 6) for l in layouts}
            assert all(len(series) == 6 and all(math.isfinite(t) and t > 0 for t in series)
                       for series in trials.values())
            limit = 0.98 * median(trials[base])
            winner = base
            for k in sorted(trials, key=lambda k: (median(trials[k]), k)):
                if median(trials[k]) >= limit:
                    break
                if sum(t < b for t, b in zip(trials[k], trials[base], strict=True)) >= 4:
                    winner = k
                    break
            assert info["selected"] == winner == f'{info["chunks"]}-{info["fft8"]}'
            assert info["chunks"] * info["inner_batch"] == 3 * layers
            if turn == 0:
                counts["candidates"] += len(trials)
                counts["switched"] += int(winner != base)
            decisions.append((winner, trials))
        assert not decisions or (len(decisions) == 6 and all(d == decisions[0] for d in decisions))
    assert counts["disk"] == 5 * counts["probe"]
    assert counts["disk"] + counts["probe"] + counts["skip"] == 36
    return counts


def check_counts(root, rev, decisions):
    # Six paired rounds, two devices and two precisions. The three
    # plane tables aggregate separate runs with fresh caches.
    counts = {"fft-summary": 96, "fft-sensitivity": 48, "fft-steps": 1584,
              "fft-trajectory": 112, "fft-control": 128, "fft-control-rounds": 576,
              "fft-rounds": 144, "fft-plans": 864, "fft-split": 1184,
              "fft-events": 4608, "fft-trials": 1104, "fft-cache": 144,
              "film-rk-steps": 24, "operator-pairs": 80, "workloads": 24,
              "planes-summary": 120, "planes-selection": 24, "planes-rounds": 144,
              "step-route": 144,
              "step-trials": sum(r["candidates"] for r in decisions.values())}
    for name, count in counts.items():
        table = rows(root, name)
        assert len(table) == count and all(r["revision"] == rev for r in table), name
        for k, stats in decisions.items():
            expected = stats["candidates"] if name == "step-trials" else count // len(decisions)
            assert sum((r["backend"], r["precision"]) == k for r in table) == expected, (name, k)
    cache = rows(root, "fft-cache")
    for v in ("", "v20_"):
        assert sum(r[v+"source"] == "disk" and r[v+"cache_status"] == "hit" for r in cache) == 120
    steps = rows(root, "step-route")
    for k, stats in decisions.items():
        subset = [r for r in steps if (r["backend"], r["precision"]) == k]
        for source in ("probe", "disk", "skip"):
            assert sum(r["source"] == source for r in subset) == stats[source]


def main():
    if not __debug__:
        raise RuntimeError("Re-run without disabling assertions")
    assert FULL_V21 > TESTS["V20"] and 0 < FOCUSED_V21 <= FULL_V21
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    rev = (root/"revision.txt").read_text().strip()
    assert re.fullmatch("[0-9a-f]{40}", rev)
    for name in ("audit.py", "operators.py", "workloads.py", "planes.py"):
        subprocess.run([sys.executable, "-I", "-B", str(ROOT/name), "--root", str(root)], check=True)
    cloud = receipt(root, args.receipt, rev)
    check_tests(root)
    plane_devices = {}
    for backend in DEVICES:
        extra = root / f"{backend}-planes.json".lower()
        raw = json.loads(extra.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_object)
        assert (raw["backend"], raw["variant"]) == (backend, "V21")
        assert raw["rounds"] == 6 and raw["repeats"] == 9
        assert len(raw["records"]) == 36 and len(raw["devices"]) == 12
        plane_devices[backend] = raw["devices"][0]
        assert all(device == plane_devices[backend] for device in raw["devices"])
    if (root/"eight-provenance.csv").is_file():
        extra_meta = {r["key"]:r["value"] for r in rows(root,"eight-provenance")}
        assert extra_meta["revision"] == rev
        bench = ROOT.parents[1]/"compare_eight21.py"
        digest = sha256(bench.read_text(encoding="utf8").encode()).hexdigest()
        assert extra_meta["script_sha256"] == digest
        subprocess.run([sys.executable,"-I","-B",str(ROOT/"eight.py"),"--root",str(root)],check=True)
        for backend in DEVICES:
            path = root / f"{backend}-eight.json".lower()
            raw = json.loads(path.read_text(encoding="utf8"),object_pairs_hook=unique_object)
            assert raw["backend"] == backend and len(raw["rounds"]) == 6
            assert all(m["device"] == plane_devices[backend]
                       for rnd in raw["rounds"] for m in rnd["models"].values())
        for name, count in (("eight-summary",12), ("eight-rounds",72)):
            data = rows(root,name)
            assert len(data) == count and all(row["revision"]==rev for row in data)
        print("Verified six cold launch orders per device, including V19")
    elif any(root.glob("*-eight.json")):
        raise ValueError("Missing cold-start provenance")
    if (ROOT/"pilot"/"verify_pilot.py").exists():
        subprocess.run([sys.executable,"-I","-B",str(ROOT/"pilot"/"verify_pilot.py")],check=True)
    decisions = {}
    for backend, fp in product(DEVICES, PRECISIONS):
        path = root/f"{backend}-fft-{fp}.json".lower()
        data = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_object)
        assert (data["backend"], data["precision"]) == (backend, fp)
        assert data["device"] == plane_devices[backend]
        assert data["variants"] == list(TESTS) and data["n_rounds"] == 6 and data["repeats"] == 11
        if backend == "METAX":
            assert data["device"]["name"] == cloud["device"]
        for pair in data["rounds"]:
            for case, shape in zip(pair["cases"], GRIDS, strict=True):
                assert tuple(case["shape_xyz"]) == shape
                for version in TESTS:
                    check_models(case, version, fp, shape)
        stats = decisions[backend, fp] = check_steps(data)
        print(backend, fp, "full-step routing", stats)
    check_counts(root, rev, decisions)
    print("Verified V21 release, both devices and precisions", rev)


if __name__ == "__main__":
    main()
