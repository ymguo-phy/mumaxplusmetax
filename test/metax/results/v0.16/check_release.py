"""Verify a V16 report bundle with Python 3.10+ and no GPU."""
import csv
from itertools import product
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
DEVICES = ("CUDA", "METAX")
PRECISIONS = ("SINGLE", "DOUBLE")
VARIANTS = ("V15", "V16")


def rows(name):
    with (ROOT / (name+".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    if not __debug__:
        raise RuntimeError("Re-run without disabling assertions")
    rev = (ROOT/"revision.txt").read_text().strip()
    assert rev == "5c8af05be729a9544658ac506e0483aaccdf7190"
    for script in ("audit.py", "analyze.py", "profile/audit_memory.py"):
        subprocess.run([sys.executable, "-B", str(ROOT/script)], check=True)
    # The package has one run per backend/precision, alternating processes.
    meta = {r["key"]: r["value"] for r in rows("c550-provenance")}
    assert meta["revision"] == rev and meta["device"] == "MetaX C550"
    assert meta["gpu_count"] == "1" and meta["rented_gpu_memory_GB"] == "16"
    assert meta["focused_single_passed"] == "205"
    assert meta["source_sha256"] == "fae5d0b18b3b2d5b89dc4229adbe6bf6f561d4173189287506df4b9aaf51da47"
    assert meta["pybind11"] == "a2e59f0e7065404b44dfe92a28aca47ba1378dc4"
    assert int(meta["archive_bytes"]) > 0 and re.fullmatch("[0-9a-f]{64}", meta["archive_sha256"])
    for backend, fp in product(DEVICES, PRECISIONS):
        path = ROOT/f"{backend}-fft-{fp}.json".lower()
        data = json.loads(path.read_text(encoding="utf8"))
        assert (data["backend"], data["precision"]) == (backend, fp)
        if backend == "CUDA":
            assert "5070 Ti" in data["device"]["name"]
        else:
            assert data["device"] == dict(name="MetaX C550", multiprocessors=104, warp_size=64)
        for i, pair in enumerate(data["rounds"]):
            for case in pair["cases"]:
                a = case["V16"]
                if a["tuning"]:
                    assert a["tuning"]["source"] == ("probe" if not i else "disk")
                    assert a["tuning"]["hits"] >= 1
                if fp != "DOUBLE":
                    continue
                first, second = a["plan"]["first"], a["plan"]["second"]
                assert first["users"] == first["live"] == second["live"] == 1
                assert second["users"] == 2
                assert second["created"] == first["created"]
                assert second["hits"] == first["hits"] + 1
                nx, ny, nz = a["fft_xyz"]
                assert first["spectrum_bytes"] == second["spectrum_bytes"] == 48*(nx//2+1)*ny*nz
                assert first["saved_bytes"] == first["requested_bytes"]-first["workspace_bytes"]
                assert second["saved_bytes"] == (first["saved_bytes"] + first["requested_bytes"]
                                                 + first["spectrum_bytes"])
    for k, count in (("summary", 80), ("sensitivity", 40), ("steps", 1320), ("trajectory", 56),
                     ("control", 6), ("rounds", 120), ("plans", 360), ("trials", 312)):
        report = rows("fft-"+k)
        assert len(report) == count and all(r["revision"] == rev for r in report)
    checks = rows("checks")
    pulses = rows("long-line")
    assert len(checks) == 12 and len(pulses) == 16
    for backend, fp, var in product(DEVICES, PRECISIONS, VARIANTS):
        def matching(table):
            return [r for r in table if (r["backend"], r["precision"], r["variant"])
                    == (backend, fp, var)]
        counts = {"metax_tests": 310 if var == "V15" else 339}
        if backend == "CUDA":
            counts["demag_pbc_interface_and_discrete"] = 81
        assert {r["suite"]: int(r["passed"]) for r in matching(checks)} == counts
        pair = matching(pulses)
        assert sorted(int(r["position"]) for r in pair) == [0, 262143]
        for r in pair:
            assert (int(r["cells"]), int(r["fft_length"])) == (262144, 524288)
            assert 0 <= float(r["max_abs_T"]) <= (2e-5 if fp == "SINGLE" else 1e-11)
    print("Verified V16 release, both devices and precisions", rev)


if __name__ == "__main__":
    main()
