"""Read-only V20 verification with Python 3.10+ and no GPU.

Run from a release containing the four raw comparison JSONs and CSV exports.
Use --root DIR for a separate data directory. --receipt PATH additionally
checks a private cloud receipt against the public provenance and settlement.
The recorded samples, errors and synthetic intervention are checked offline.
This cannot remeasure timings, reconstruct discarded fields or query a live GPU.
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
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
DEVICES = ("CUDA", "METAX")
PRECISIONS = ("SINGLE", "DOUBLE")
TESTS = {"V19": 439, "V20": 487}
PAYMENTS = ("metax_coupon_cny", "cash_cny", "balance_cny", "credit_cny", "other_voucher_cny")
GRIDS = ((96, 48, 12), (128, 64, 16), (128, 64, 8),
         (512, 256, 1), (128, 64, 12), (96, 48, 16))
INJECTED_US = 0.001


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
    assert int(meta["archive_bytes"]) > 0 and int(meta["focused_single_passed"]) == 353
    assert int(meta["gpu_count"]) == 1 and int(meta["rented_gpu_memory_GB"]) > 0
    if path is None:
        return meta

    run = json.loads(path.read_text(encoding="utf-8-sig"), parse_float=Decimal,
                     object_pairs_hook=unique_object)
    keys = ("revision", "source_sha256", "archive_sha256", "archive_bytes", "device",
            "pybind11", "gpu_count", "rented_gpu_memory_GB")
    assert all(meta[k] == str(run[k]) for k in keys)
    if "archive_crc_checked" in run:
        assert run["archive_crc_checked"] is True
    bench = run["benchmark"]
    assert bench["complete"] is True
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


def check_route(row, version, shape, *, injected=False):
    """Recompute the executable's 5% gate and exact layout tie-break."""
    trials = row["trials_us"]
    assert row["requested"] == "auto" and row["fft_xyz"] == [2*n if n > 1 else 1 for n in shape]
    names = {"native", "tiled", "strided"}
    if shape[2] in (8, 12, 16):
        names.add("fused")
    assert set(trials) == names
    assert (trials["strided"] == INJECTED_US) == injected
    assert 0 < row["probe_ms"] < 3600000
    # Only a disk lookup records validation time, even when it picks native.
    assert (row["validation_ms"] > 0) == (row["source"] == "disk")
    winner, cutoff = "native", 0.95 * trials["native"]
    for label, us in sorted(trials.items()):
        assert type(us) in (int, float) and 0 < us < 3600000000
        if us < cutoff:
            winner, cutoff = label, us
    assert row["selected"] == winner
    if version == "V20":
        times = row["fft8_trials_us"]
        if shape[2] == 8:
            assert set(times) == {"legacy", "auto"} and row["fft8_rounds"] in (6, 10)
            assert all(0 < t < 3600000000 for t in times.values())
            # A close first vote requires four more samples. Its original
            # medians cannot be recovered from the ten-round final result.
            if row["fft8_rounds"] == 6:
                assert min(times.values()) < 0.95 * max(times.values())
            layout = "auto" if times["auto"] < times["legacy"] else "legacy"
            assert trials["fused"] == times[layout]
            assert row["fft8"] == (layout if winner == "fused" else "none")
        else:
            assert not times and row["fft8_rounds"] == 0 and row["fft8"] == "none"


def check_models(case, version, fp, shape):
    v = case[version]
    a, b = v["plan"]["first"], v["plan"]["second"]
    first, second = v["split"], v["second_split"]
    for info, stats in ((first, a), (second, b)):
        check_route(info, version, shape)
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
        check_route(v["trajectory_split"], version, shape)


def check_rechecks(data):
    # A changed decision and a new probe are different facts. Grid A
    # deliberately advertises a fabricated strided cost on a scratch copy.
    # On every grid the refreshed record must be replayable without probing.
    sample = data["recheck"]
    assert tuple(sample["synthetic_grid"]) == GRIDS[0] and sample["age_days"] == 7
    assert sample["synthetic_strided_us"] == INJECTED_US
    phases = sample["passes"]
    corrected = []
    for i, shape in enumerate(GRIDS):
        original = data["rounds"][0]["cases"][i]["V20"]["split"]
        old, new, replay = [phases[p][i]["split"] for p in ("fresh", "expired", "replay")]
        check_route(old, "V20", shape, injected=i == 0)
        check_route(new, "V20", shape)
        check_route(replay, "V20", shape)
        trials = dict(original["trials_us"])
        if i == 0:
            trials["strided"] = INJECTED_US
            assert old["selected"] == "strided" and old["fft8"] == "none"
        assert old["trials_us"] == trials and old["probe_ms"] == original["probe_ms"]
        for cached in (old, replay):
            assert not cached["corrected"]
            assert cached["recheck"] == cached["previous_selected"] == cached["previous_fft8"] == "none"
        assert old["source"] == replay["source"] == "disk"
        assert old["cache_status"] == replay["cache_status"] == "hit"
        assert (new["source"], new["cache_status"], new["recheck"]) == ("probe", "saved", "expired")
        assert (new["previous_selected"], new["previous_fft8"]) == (old["selected"], old["fft8"])
        assert new["trials_us"] != old["trials_us"] or new["probe_ms"] != old["probe_ms"]
        changed = (old["selected"], old["fft8"]) != (new["selected"], new["fft8"])
        assert new["corrected"] is changed
        corrected.append(changed)
        for k in ("selected", "fft8", "probe_ms", "trials_us", "fft8_trials_us", "fft8_rounds"):
            assert replay[k] == new[k]
    return int(corrected[0]), sum(corrected[1:])


def check_counts(root, rev):
    # 6 paired rounds, two devices and two precisions. Only FP32 has
    # film toggles. 4 grids have long trajectories and 5 have FFT controls.
    counts = {"fft-summary": 96, "fft-sensitivity": 48, "fft-steps": 1584,
              "fft-trajectory": 112, "fft-control": 128, "fft-control-rounds": 576,
              "fft-rounds": 144, "fft-plans": 864, "fft-split": 1256,
              "fft-events": 4608, "fft-trials": 1104, "fft-cache": 144,
              "fft-recheck": 24, "fft8-summary": 8, "fft8-rounds": 24,
              "fft8-events": 384, "film-rk-steps": 24, "film-rk-summary": 4,
              "film-rk-rounds": 12, "film-rk-events": 624,
              "operator-pairs": 80, "workloads": 24, "film-baseline": 24,
              "cold-rounds": 48, "cold-summary": 16, "layout-cost": 8}
    for name, count in counts.items():
        table = rows(root, name)
        assert len(table) == count and all(r["revision"] == rev for r in table), name
        expected = set(product(DEVICES, ("SINGLE",) if name in
                               ("film-rk-summary", "film-rk-rounds", "film-rk-events", "film-baseline") else PRECISIONS))
        assert {(r["backend"], r["precision"]) for r in table} == expected, name
    cache = rows(root, "fft-cache")
    for v in ("", "v19_"):
        assert sum(r[v+"source"] == "disk" and r[v+"cache_status"] == "hit" for r in cache) == 120
    assert sum(int(r["injected"]) for r in rows(root, "fft-recheck")) == 4
    assert all(float(r["us"]) != INJECTED_US for r in rows(root, "fft-trials"))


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
    for name in ("audit.py", "operators.py", "workloads.py", "extras.py", "layout_cost.py"):
        subprocess.run([sys.executable, "-I", "-B", str(ROOT/name), "--root", str(root)], check=True)
    cloud = receipt(root, args.receipt, rev)
    check_tests(root)
    check_counts(root, rev)
    cold_devices = {}
    for backend in DEVICES:
        for kind in ("cold", "film"):
            extra = root / f"{backend}-{kind}.json".lower()
            raw = json.loads(extra.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_object)
            assert raw["backend"] == backend
            if kind == "cold":
                cold_devices[backend] = raw["devices"][0]
    for backend, fp in product(DEVICES, PRECISIONS):
        path = root/f"{backend}-fft-{fp}.json".lower()
        data = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_object)
        assert (data["backend"], data["precision"]) == (backend, fp)
        assert data["device"] == cold_devices[backend]
        assert data["variants"] == list(TESTS) and data["n_rounds"] == 6 and data["repeats"] == 11
        if backend == "METAX":
            assert data["device"]["name"] == cloud["device"]
        for pair in data["rounds"]:
            for case, shape in zip(pair["cases"], GRIDS, strict=True):
                assert tuple(case["shape_xyz"]) == shape
                for version in TESTS:
                    check_models(case, version, fp, shape)
        injected, other = check_rechecks(data)
        print(backend, fp, "changed decisions after recheck (synthetic, other)", injected, other)
    print("Verified V20 release, both devices and precisions", rev)


if __name__ == "__main__":
    main()
