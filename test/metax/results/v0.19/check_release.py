"""Read-only V19 release verification, Python 3.10+, standard library only.

Run after audit.py, operators.py, workloads.py and profile/audit_memory.py with --write. Public
verification uses c550-provenance.csv. Supply --receipt PATH locally for
additional shutdown and settlement checks without publishing the receipt.
This verifies recorded evidence, not live cloud state.
"""
import argparse
import csv
import hashlib
from datetime import datetime
from decimal import Decimal
from itertools import product
import json
import math
from pathlib import Path
import re
import runpy
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
DEVICES = ("CUDA", "METAX")
PRECISIONS = ("SINGLE", "DOUBLE")
TESTS = {"V18": 408, "V19": 439}
PAYMENTS = ("metax_coupon_cny", "cash_cny", "balance_cny", "credit_cny", "other_voucher_cny")


def rows(root, name):
    with (root / (name+".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def receipt(root, path, rev):
    records = rows(root, "c550-provenance")
    meta = {r["key"]: r["value"] for r in records}
    assert len(meta) == len(records)
    assert meta["revision"] == rev and meta["device"] == "MetaX C550"
    for key, length in (("source_sha256", 64), ("archive_sha256", 64), ("pybind11", 40)):
        assert re.fullmatch("[0-9a-f]{%d}" % length, meta[key])
    assert int(meta["archive_bytes"]) > 0 and int(meta["focused_single_passed"]) > 0
    assert int(meta["gpu_count"]) > 0 and int(meta["rented_gpu_memory_GB"]) > 0
    assert re.fullmatch("[0-9a-f]{40}", meta["memory_revision"])
    assert re.fullmatch("[0-9a-f]{64}", meta["memory_notebook_sha256"])
    profile = root / "profile"
    data = (profile / "free-metax.json").read_bytes()
    assert len(data) == int(meta["memory_bytes"])
    assert hashlib.sha256(data).hexdigest() == meta["memory_sha256"]
    script = (profile / "device_memory.py").read_bytes()
    assert hashlib.sha256(script).hexdigest() == meta["memory_script_sha256"]
    if path is None:
        return meta

    run = json.loads(path.read_text(encoding="utf-8-sig"), parse_float=Decimal)
    keys = ("revision", "source_sha256", "archive_sha256", "archive_bytes", "device",
            "pybind11", "gpu_count", "rented_gpu_memory_GB")
    assert all(meta[k] == str(run[k]) for k in keys)
    if "archive_crc_checked" in run:
        assert run["archive_crc_checked"] is True
    if "focused_single_passed" in run.get("benchmark", {}):
        assert int(meta["focused_single_passed"]) == run["benchmark"]["focused_single_passed"]
    for field in ("bytes", "sha256", "script_sha256", "notebook_sha256"):
        assert str(run["fp32_memory"][field]) == meta["memory_" + field]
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
    print("Verified private receipt against provenance, shutdown and settlements")
    return meta


def check_workspaces(v, version, fp):
    records = [(v["split"], v["plan"]["first"]), (v["second_split"], v["plan"]["second"])]
    if "trajectory_split" in v:
        records.append((v["trajectory_split"], None))
    for key in ("control", "fft8"):
        if key in v:
            records.extend((run["split"], None) for run in v[key]["runs"].values())
    for info, plan in records:
        shared = info.get("shared_workspace", False)
        size = info.get("inner_workspace_bytes", 0)
        assert shared is (size > 0)
        if (version == "V18" and fp == "SINGLE") or info["selected"] == "native":
            assert not shared
        if shared and plan is not None:
            assert plan["explicit_live"] and size <= plan["workspace_bytes"]
    a, b = v["plan"]["first"], v["plan"]["second"]
    if v["second_split"]["reused"]:
        assert b["hits"] > a["hits"]
        for field in ("selected", "shared_workspace", "inner_workspace_bytes"):
            assert v["split"].get(field, 0) == v["second_split"].get(field, 0)
    if a["live"] == b["live"] == 1 and b["hits"] > a["hits"]:
        x, y, z = v["fft_xyz"]
        assert a["users"] == 1 and b["users"] == 2
        size = (24 if fp == "SINGLE" else 48) * (x//2 + 1) * y * z
        assert a["spectrum_bytes"] == b["spectrum_bytes"] == size
    if version == "V19":
        first = v["split"]
        # Reconstruct the cold decision independently of the CSV exporter.
        trials = first["trials_us"]
        selected, cutoff = "native", 0.95 * trials["native"]
        for label, value in sorted(trials.items()):
            if value < cutoff:
                selected, cutoff = label, value
        assert first["selected"] == selected
        assert v["second_split"]["validation_ms"] == 0


def check_tests(root):
    checks, pulses = rows(root, "checks"), rows(root, "long-line")
    assert len(checks) == 12 and len(pulses) == 16
    for backend, fp, var in product(DEVICES, PRECISIONS, TESTS):
        def matching(table):
            return [r for r in table if (r["backend"], r["precision"], r["variant"])
                    == (backend, fp, var)]
        counts = {"metax_tests": TESTS[var]}
        if backend == "CUDA":
            counts["demag_pbc_interface_and_discrete"] = 81
        subset = matching(checks)
        assert {r["suite"]: int(r["passed"]) for r in subset} == counts
        for r in subset:
            elapsed = float(r["pytest_time_s"])
            assert math.isfinite(elapsed) and elapsed > 0
        pair = matching(pulses)
        assert sorted(int(r["position"]) for r in pair) == [0, 262143]
        for r in pair:
            assert (int(r["cells"]), int(r["fft_length"])) == (262144, 524288)
            assert 0 <= float(r["max_abs_T"]) <= (2e-5 if fp == "SINGLE" else 1e-11)


def main():
    if not __debug__:
        raise RuntimeError("Re-run without disabling assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    rev = (root/"revision.txt").read_text().strip()
    assert re.fullmatch("[0-9a-f]{40}", rev)
    for name, folder in (("audit.py", root), ("operators.py", root), ("workloads.py", root),
                         ("profile/audit_memory.py", root/"profile")):
        subprocess.run([sys.executable, "-I", "-B", str(ROOT/name), "--root", str(folder)], check=True)
    cloud = receipt(root, args.receipt, rev)
    check_tests(root)
    trials = 0
    for backend, fp in product(DEVICES, PRECISIONS):
        path = root/f"{backend}-fft-{fp}.json".lower()
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        assert (data["backend"], data["precision"]) == (backend, fp)
        if backend == "METAX":
            assert data["device"]["name"] == cloud["device"]
        else:
            cuda = data["device"]["name"]
        for pair in data["rounds"]:
            for case in pair["cases"]:
                for version in TESTS:
                    v = case[version]
                    trials += len(v["split"]["trials_us"])
                    check_workspaces(v, version, fp)
    # The control set spans three V18 grids and five V19 grids.
    # The two dedicated FFT8 runs have their own events and split records.
    counts = {"fft-summary": 96, "fft-sensitivity": 48, "fft-steps": 1584,
              "fft-trajectory": 84, "fft-control": 128, "fft-control-rounds": 576,
              "fft-rounds": 144, "fft-plans": 864, "fft-split": 1224,
              "fft-events": 4608, "fft-trials": trials, "fft-cache": 144,
              "fft8-summary": 8, "fft8-rounds": 24, "fft8-events": 384,
              "operator-pairs": 80, "workloads": 24}
    for name, count in counts.items():
        report = rows(root, name)
        assert len(report) == count and all(r["revision"] == rev for r in report), name
    cache = rows(root, "fft-cache")
    assert sum(r["source"] == "disk" and r["cache_status"] == "hit" for r in cache) == 120
    profile = root / "profile"
    read = runpy.run_path(str(ROOT/"profile/device_memory.py"))["validate"]
    for gpu in ("cuda", "metax"):
        snap = json.loads((profile/("free-"+gpu+".json")).read_text(encoding="utf-8"))
        assert snap["backend"] == gpu.upper() and read(snap) == 24
    assert runpy.run_path(str(ROOT/"profile/contention.py"))["audit"](profile/"contention.json") == 8
    refresh = runpy.run_path(str(ROOT/"profile/refresh.py"))["audit"](profile/"refresh.json")
    assert refresh == {"cold": 10, "warm": 10, "confirm": 2}
    mixed = runpy.run_path(str(ROOT/"profile/mixed.py"))
    assert mixed["audit"](root/"profile/mixed.csv") == 168
    summary = rows(root, "profile/summary")
    assert len(summary) == 576 and len(rows(root, "profile/memory")) == 1872
    assert all(r["revision"] == rev and r["device"] == cuda for r in summary)
    print("Verified V19 release, both devices and precisions", rev)


if __name__ == "__main__":
    main()
