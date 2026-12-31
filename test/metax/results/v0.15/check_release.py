"""Offline cross-check of V15 release evidence. Python standard library only."""
import csv
import json
import math
from pathlib import Path
from itertools import product
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
KINDS = ("volume", "film")
FP = ("SINGLE", "DOUBLE")
BACKENDS = ("METAX", "CUDA")
VARIANTS = ("V14", "V15")


def table(name):
    with (ROOT / (name+".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    rev = (ROOT / "revision.txt").read_text().strip()
    assert re.fullmatch("[0-9a-f]{40}", rev)
    for script in ("audit.py", "audit_film.py", "analyze_stages.py", "sensitivity.py"):
        subprocess.run([sys.executable, "-B", str(ROOT/script)], check=True)
    devices = {}
    for backend, precision, kind in product(BACKENDS, FP, KINDS):
        path = ROOT / f"{backend}-{kind}-{precision}.json".lower()
        data = json.loads(path.read_text(encoding="utf-8"))
        assert (backend, precision) == (data["backend"], data["precision"])
        assert devices.setdefault(backend, data["device"]) == data["device"]
    assert devices["METAX"] == dict(name="MetaX C550", multiprocessors=104, warp_size=64)
    assert "5070 Ti" in devices["CUDA"]["name"]
    info = {r["key"]: r["value"] for r in table("c550-provenance")}
    assert info["revision"] == rev and info["device"] == devices["METAX"]["name"]
    assert info["gpu_count"] == "1" and info["rented_gpu_memory_GB"] == "16"
    assert info["focused_single_passed"] == "176"
    for name, n in [("pybind11", 40), ("archive_sha256", 64), ("source_sha256", 64)]:
        assert re.fullmatch("[0-9a-f]{%d}" % n, info[name])
    counts = table("checks")
    pulses = table("long-line")
    assert len(counts) == 12 and len(pulses) == 16
    for backend, fp, var in product(BACKENDS, FP, VARIANTS):
        def subset(rows):
            return [r for r in rows if (r["backend"], r["precision"], r["variant"])
                    == (backend, fp, var)]
        expected = {"metax_tests": 233 if var == "V14" else 310}
        if backend == "CUDA":
            expected["demag_pbc_interface_and_discrete"] = 81
        assert {r["suite"]: int(r["passed"]) for r in subset(counts)} == expected
        pair = subset(pulses)
        assert sorted(int(r["position"]) for r in pair) == [0, 262143]
        for r in pair:
            assert (int(r["cells"]), int(r["fft_length"])) == (262144, 524288)
            assert 0 <= float(r["max_abs_T"]) <= (2e-5 if fp == "SINGLE" else 1e-11)
    film = table("film-trajectory")
    assert len(film) == 32
    for fp, nx in product(FP, [512, 513]):
        rows = [r for r in film if int(r["nx"]) == nx and r["precision"] == fp]
        assert [int(r["step"]) for r in rows] == [0,1,8,32,64,128,192,256]
        for r in rows:
            tol = 2e-5 if fp == "SINGLE" else 1e-11
            assert r["gpu"] == devices["CUDA"]["name"]
            assert int(r["ny"]) == nx-256
            assert (int(r["fft_nx"]), int(r["fft_ny"])) == (
                (1024, 512) if nx == 512 else (1050, 540))
            assert math.isclose(float(r["time_s"]), int(r["step"])*1e-13, rel_tol=tol)
            assert all(0 <= float(r[k]) <= tol for k in
                       ("max_abs_m", "max_abs_demag_T", "peak_scaled_energy_error", "max_norm_error"))
    for name, n in [("steps",1248), ("stages",1248), ("film-stages",1248),
                    ("sensitivity",16), ("phase-steps",288), ("phase-rhs",96), ("trajectory",28)]:
        rows = table(name)
        assert len(rows) == n and all(r["revision"] == rev for r in rows)
    print("Verified V15 release, both devices and precisions", rev)


if __name__ == "__main__":
    main()
