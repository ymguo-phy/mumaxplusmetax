"""Read-only V18 release verification, Python 3.10+, standard library only.

Run after audit.py, operators.py and profile/audit_memory.py with --write. Public
verification uses c550-provenance.csv. Supply --receipt PATH locally for
additional shutdown and settlement checks without publishing the receipt.
This verifies recorded evidence, not live cloud state.
"""
import argparse
import csv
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
TESTS = {"V17": 372, "V18": 408}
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
    if "control" in v:
        records.extend((run["split"], None) for run in v["control"]["runs"].values())
    for info, plan in records:
        shared = info.get("shared_workspace", False)
        size = info.get("inner_workspace_bytes", 0)
        assert shared is (size > 0)
        if version == "V17" or fp == "SINGLE" or info["selected"] == "native":
            assert not shared
        if shared and plan is not None:
            assert plan["explicit_live"] and size <= plan["workspace_bytes"]
    a, b = v["plan"]["first"], v["plan"]["second"]
    if v["second_split"]["reused"]:
        assert b["hits"] > a["hits"]
        for field in ("selected", "shared_workspace", "inner_workspace_bytes"):
            assert v["split"].get(field, 0) == v["second_split"].get(field, 0)
    if fp == "DOUBLE" and a["live"] == b["live"] == 1 and b["hits"] > a["hits"]:
        x, y, z = v["fft_xyz"]
        assert a["users"] == 1 and b["users"] == 2
        assert a["spectrum_bytes"] == b["spectrum_bytes"] == 48*(x//2+1)*y*z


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
    for name, folder in (("audit.py", root), ("operators.py", root),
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
    # Probe failures and operator selection may vary across devices.
    counts = {"summary": 96, "sensitivity": 48, "steps": 1584, "trajectory": 84,
              "control": 96, "control-rounds": 456, "rounds": 144, "plans": 864,
              "split": 1056, "events": 3648, "trials": trials}
    for name, count in counts.items():
        report = rows(root, "fft-"+name)
        assert len(report) == count and all(r["revision"] == rev for r in report), name
    assert len(rows(root, "operator-pairs")) == 80
    mixed = runpy.run_path(str(ROOT/"profile/mixed.py"))
    assert mixed["audit"](root/"profile/mixed.csv") == 168
    summary = rows(root, "profile/summary")
    assert len(summary) == 504 and len(rows(root, "profile/memory")) == 1638
    assert all(r["revision"] == rev and r["device"] == cuda for r in summary)
    print("Verified V18 release, both devices and precisions", rev)


if __name__ == "__main__":
    main()
