"""Verify a V17 report bundle with Python 3.10+ and no GPU."""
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
VARIANTS = ("V16", "V17")


def rows(name):
    with (ROOT / (name+".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    if not __debug__:
        raise RuntimeError("Re-run without disabling assertions")
    rev = (ROOT/"revision.txt").read_text().strip()
    assert rev == "30a473aec75c28f7a19a6c53d812eecf64840246"
    for script in ("audit.py", "decisions.py", "profile/audit_memory.py"):
        subprocess.run([sys.executable, "-B", str(ROOT/script)], check=True)
    # The package has one run per backend/precision, alternating processes.
    meta = {r["key"]: r["value"] for r in rows("c550-provenance")}
    assert meta["revision"] == rev and meta["device"] == "MetaX C550"
    assert meta["gpu_count"] == "1" and meta["rented_gpu_memory_GB"] == "16"
    assert int(meta["focused_single_passed"]) >= 33
    assert meta["source_sha256"] == "a9372fd323a6840038b0aa1f2cf7388b2fefc5ab2e8602c8f2b4a9888d589828"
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
                for version in VARIANTS:
                    v = case[version]
                    if v["tuning"]:
                        assert v["tuning"]["source"] == ("probe" if not i else "disk")
                    if "split" in v:
                        f, g = v["split"], v["second_split"]
                        assert f["source"] == "probe" and g["source"] == "memory"
                        assert f["trials_us"] == g["trials_us"]
                        costs = f["trials_us"]
                        best = min(costs, key=costs.get)
                        selected = best if costs[best] < .95*costs["native"] else "native"
                        assert f["selected"] == g["selected"] == selected
                        assert not f["reused"]
                        assert g["reused"] == (fp == "DOUBLE" and selected != "native")
                        assert f["pool_extra_bytes"] == 6*f["fft_xyz"][1]*f["fft_xyz"][2]*(
                            4 if fp == "SINGLE" else 8)
                    if fp != "DOUBLE":
                        continue
                    a, b = v["plan"]["first"], v["plan"]["second"]
                    assert a["users"] == a["live"] == b["live"] == b["explicit_live"] == 1
                    assert b["users"] == 2 and b["created"] == a["created"]
                    assert b["hits"] == a["hits"] + 1 and b["fallbacks"] == 0
                    x, y, z = v["fft_xyz"]
                    assert a["spectrum_bytes"] == b["spectrum_bytes"] == 48*(x//2+1)*y*z
    for k, count in (("summary", 80), ("sensitivity", 40), ("steps", 1320), ("trajectory", 84),
                     ("control", 72), ("control-rounds", 312), ("rounds", 120), ("plans", 720),
                     ("split", 516), ("events", 2496), ("trials", 384)):
        report = rows("fft-"+k)
        assert len(report) == count and all(r["revision"] == rev for r in report)
    assert len(rows("decision-analysis")) == 192
    edge = rows("cuda-edges")
    assert len(edge) == 126
    for fp in PRECISIONS:
        subset = [r for r in edge if r["precision"] == fp]
        assert len({(r["x"], r["y"], r["z"], r["request"]) for r in subset}) == 63
        for r in subset:
            x,y,z = (int(r[k]) for k in ("x","y","z"))
            assert min(x,y,z) > 0
            valid = (x <= 2048 and y <= 1024 and x*y*z <= 262144 and (z == 1 or 4 <= z <= 32))
            for n in (x,y,z):
                for factor in (2,3,5):
                    while n % factor == 0:
                        n //= factor
                valid &= n == 1
            valid &= r["request"] != "fused" or z == 8
            assert (r["selected"],r["source"]) == (
                (r["request"],"forced") if valid else ("native","fallback"))
            assert 0 <= float(r["max_abs_T"]) <= (2e-5 if fp == "SINGLE" else 1e-11)
            assert "5070 Ti" in r["device"] and float(r["field_abs_T"]) > 0
    checks = rows("checks")
    pulses = rows("long-line")
    assert len(checks) == 12 and len(pulses) == 16
    for backend, fp, var in product(DEVICES, PRECISIONS, VARIANTS):
        def matching(table):
            return [r for r in table if (r["backend"], r["precision"], r["variant"])
                    == (backend, fp, var)]
        counts = {"metax_tests": 339 if var == "V16" else 372}
        if backend == "CUDA":
            counts["demag_pbc_interface_and_discrete"] = 81
        assert {r["suite"]: int(r["passed"]) for r in matching(checks)} == counts
        pair = matching(pulses)
        assert sorted(int(r["position"]) for r in pair) == [0, 262143]
        for r in pair:
            assert (int(r["cells"]), int(r["fft_length"])) == (262144, 524288)
            assert 0 <= float(r["max_abs_T"]) <= (2e-5 if fp == "SINGLE" else 1e-11)
    print("Verified V17 release, both devices and precisions", rev)


if __name__ == "__main__":
    main()
