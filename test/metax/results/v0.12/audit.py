"""Recompute the paired timings, energy checks and CUDA kernel medians."""
import csv
import io
import json
import math
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parent
REV = "ffb046a41f6e8e5348b713f1d0df484b9b4362ae"
VERSIONS = ("V11", "V12")
STEPS = ("film", "odd_film", "bias", "two_sublattices", "three_sublattices", "film_local")
FIELDS = ("demag_field", "odd_demag_field", "film_effective_field",
          "odd_film_effective_field", "large_demag_field", "volume_demag_field",
          "exchange_field", "effective_field")
SETUP = "setup_first_field"
CASES = STEPS + FIELDS + (SETUP,)
MATRIX = ("demag_field", "odd_demag_field", "large_demag_field", "volume_demag_field")


def audit(d):
    backend, fp, pad = d["backend"], d["precision"], d["fft_padding"]
    assert tuple(d["variants"]) == VERSIONS and d["passed"] is True
    assert backend in ("CUDA", "METAX") and fp in ("SINGLE", "DOUBLE")
    assert ("C550" if backend == "METAX" else "5070 Ti") in d["device"]["name"]
    assert d["device"]["multiprocessors"] > 0
    assert d["fft_rank"] == "auto" and pad in ("smooth", "compact")
    assert d["operator_batch"] == 32 and len(d["rounds"]) == 6
    assert (d["setup_warmups"], d["setup_batch"]) == (2, 1)
    assert d["extra_grids_xyz"] == {"large_demag_field": [1024, 512, 1],
                                    "volume_demag_field": [128, 64, 8]}
    assert set(d["summary"]) == set(CASES)
    tol = 2e-5 if fp == "SINGLE" else 1e-11
    assert d["tolerance"] == tol
    assert set(d["max_abs_m"]) == set(STEPS) | {"rejection"}
    assert set(d["max_abs_field_T"]) == set(FIELDS)
    assert set(d["max_relative_energy"]) == set(STEPS)
    # The componentwise mixed tolerance on the field is checked at runtime.
    # Only maxima of field and m differences survive in the archive.
    for key in ("max_abs_m", "max_abs_field_T", "max_relative_energy"):
        assert all(math.isfinite(x) and x >= 0 for x in d[key].values())
    assert max(d["max_abs_m"].values()) <= tol
    energies = {case: 0.0 for case in STEPS}
    for i, pair in enumerate(d["rounds"]):
        assert tuple(pair) == VERSIONS[::1 if i % 2 == 0 else -1]
        for run in pair.values():
            assert run["device"] == d["device"] and run["fft_tensor_env"] is None
            env = run["fft_padding_env"]
            assert env == ("smooth" if backend == "CUDA" and pad == "smooth" else None)
            assert run["kernel_shape_zyx"] == {
                "demag_field": [1, 512, 1024],
                "odd_demag_field": [1, 540, 1050] if pad == "smooth" else [1, 514, 1026],
                "large_demag_field": [1, 1024, 2048], "volume_demag_field": [16, 128, 256]}
            assert set(run["ms"]) == set(CASES)
            assert all(len(a) == 11 and all(math.isfinite(t) and t > 0 for t in a)
                       for a in run["ms"].values())
            assert 0 < run["accepted_s"] < 1e-11
            a, b = (run["setup_ms"][key] for key in ("construct", "first_eval"))
            assert len(a) == len(b) == 11
            assert all(x > 0 and y > 0 and math.isclose(x + y, t)
                       for x, y, t in zip(a, b, run["ms"][SETUP]))
        assert math.isclose(pair["V11"]["accepted_s"], pair["V12"]["accepted_s"], rel_tol=tol)
        for case in STEPS:
            a, b = (pair[v]["energy_J"][case] for v in VERSIONS)
            assert len(a) == len(b) == 11 and all(map(math.isfinite, a+b))
            diff = max(abs(x-y) for x, y in zip(a, b)) / max(map(abs, a))
            energies[case] = max(energies[case], diff)
            assert diff <= tol
    for k, value in energies.items():
        assert math.isclose(d["max_relative_energy"][k], value, abs_tol=1e-20)
    for case in CASES:
        pairs = [[pair[v]["ms"][case] for v in VERSIONS] for pair in d["rounds"]]
        old, new = (median(t for row in pairs for t in row[i]) for i in (0, 1))
        rounds = [median(a)/median(b) for a, b in pairs]
        for key, value in zip(("baseline_ms", "candidate_ms", "ratio"), (old, new, old/new)):
            assert math.isclose(d["summary"][case][key], value, rel_tol=1e-12)
        scope = "setup" if case == SETUP else "step" if case in STEPS else "operator"
        yield [REV, backend, fp, pad, case, scope, 66, round(old*1000, 6),
               round(new*1000, 6), round(old/new, 8), sum(r > 1 for r in rounds),
               *(round(r, 8) for r in rounds)]


def read_rows(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def profile():
    rows = read_rows("profile/matrix-smooth.csv")
    assert len(rows) == 4096
    for fp in ("SINGLE", "DOUBLE"):
        for case in MATRIX:
            times = []
            for v in VERSIONS:
                group = [r for r in rows if (r["precision"], r["case"], r["variant"]) ==
                         (fp, case, v)]
                assert len(group) == 256
                assert {(int(r["round"]), int(r["sample"])) for r in group} == {
                    (i, j) for i in range(1, 5) for j in range(1, 65)}
                name = "k_apply_kernel_3d" if case == MATRIX[-1] else "k_apply_kernel_2d"
                if v == "V12":
                    name = "k_apply_tensor"
                assert all(r["kernel"] == name and r["padding"] == "smooth" and
                           "5070 Ti" in r["device"] and int(r["duration_ns"]) > 0
                           for r in group)
                times.append(median(int(r["duration_ns"]) for r in group))
            yield [fp, case, 256, *times, round(times[0]/times[1], 8)]


def output(name, header, rows):
    s = io.StringIO(newline="")
    writer = csv.writer(s, lineterminator="\n")
    writer.writerow(header.split())
    writer.writerows(rows)
    path = ROOT / name
    if sys.argv[1:] == ["--write"]:
        path.write_bytes(s.getvalue().encode("utf-8"))
    assert path.read_text(encoding="utf-8") == s.getvalue()


def extra_checks():
    rows = read_rows("cuda-first.csv")
    assert len(rows) == 528
    for fp in ("SINGLE", "DOUBLE"):
        for shape in ("512x256x1", "128x64x8"):
            times = []
            for mode in ("complex", "auto"):
                group = [r for r in rows if (r["precision"], r["size_xyz"], r["mode"])
                         == (fp, shape, mode)]
                assert sorted(int(r["sample"]) for r in group) == list(range(1, 67))
                values = [int(r["first_after_kernel_ns"]) for r in group]
                assert min(values) > 0
                times.append(median(values))
            print("First field after spatial kernel", fp, shape, "ns", *times)
    rows = read_rows("cuda-spatial.csv")
    assert len(rows) == 48 and sum(int(r["count"]) for r in rows) == 25678368
    assert all(int(r["unequal"]) == 0 and float(r["max_abs_diff"]) == 0 for r in rows)
    assert {(r["precision"], r["size_xyz"], r["component"]) for r in rows} == {
        (fp, shape, c) for fp in ("SINGLE", "DOUBLE")
        for shape in ("512x256x1", "513x257x1", "128x64x8", "262144x1x1")
        for c in ("xx", "yy", "zz", "xy", "xz", "yz")}
    rows = read_rows("cuda-trajectory.csv")
    assert len(rows) == 14
    for fp in ("SINGLE", "DOUBLE"):
        group = [r for r in rows if r["precision"] == fp]
        tol = 2e-5 if fp == "SINGLE" else 1e-11
        assert [int(r["step"]) for r in group] == [0, 1, 8, 32, 64, 128, 256]
        peak = max(abs(float(r["energy_v11_J"])) for r in group)
        for r in group:
            assert math.isclose(float(r["time_s"]), int(r["step"])*1e-13, rel_tol=tol)
            err = abs(float(r["energy_v11_J"]) - float(r["energy_v12_J"])) / peak
            assert math.isclose(float(r["peak_scaled_energy_error"]), err, abs_tol=1e-20)
            assert err < tol and 0 <= float(r["max_abs_m"]) <= tol
            assert 0 <= float(r["max_norm_error"]) <= tol
    print("Verified 528 first-field samples, 48 tensor comparisons and 14 trajectory samples")


def regressions():
    rows = read_rows("checks.csv")
    assert len(rows) == 16
    assert len({(r["backend"], r["precision"], r["variant"], r["suite"]) for r in rows}) == 16
    for r in rows:
        assert r["variant"] in VERSIONS and r["backend"] in ("CUDA", "METAX")
        assert r["precision"] in ("SINGLE", "DOUBLE")
        sizes = {"metax_tests": 171 if r["variant"] == "V11" else 186}
        if r["backend"] == "CUDA":
            sizes.update(demag_pbc_interface=78, discrete_pbc=3)
        assert int(r["passed"]) == sizes[r["suite"]] and float(r["pytest_time_s"]) > 0
    rows = read_rows("long-line.csv")
    assert len(rows) == 16
    for fp in ("SINGLE", "DOUBLE"):
        for backend in ("CUDA", "METAX"):
            for v in VERSIONS:
                group = [r for r in rows if (r["backend"], r["precision"], r["variant"])
                         == (backend, fp, v)]
                assert {int(r["position"]) for r in group} == {0, 262143}
                assert all(int(r["cells"]) == 262144 and int(r["fft_length"]) == 524288
                           and 0 <= float(r["max_abs_T"]) < (3e-5 if fp == "SINGLE" else 2e-11)
                           for r in group)
    print("Verified regression counts and long-line records")


def main():
    if not __debug__:
        raise RuntimeError("Assertions are required")
    extra_checks()
    regressions()
    output("matrix.csv", "precision case samples_per_variant v11_ns v12_ns speedup", profile())
    files = sorted(ROOT.glob("*.json"))
    assert {p.stem for p in files} == {
        f"{config}-{fp}" for fp in ("single", "double")
        for config in ("cuda-compact", "cuda-smooth", "metax-smooth")}
    rows = []
    for path in files:
        d = json.loads(path.read_text(encoding="utf-8"))
        assert path.stem == "-".join(d[x].lower() for x in ("backend", "fft_padding", "precision"))
        rows.extend(audit(d))
        print(path.name, "max_m", max(d["max_abs_m"].values()),
              "max_field_T", max(d["max_abs_field_T"].values()),
              "max_rel_E", max(d["max_relative_energy"].values()))
    output("timings.csv", "revision backend precision padding case scope samples_per_variant "
           "v11_us v12_us speedup rounds_faster r1 r2 r3 r4 r5 r6", rows)
    assert len(rows) == 90
    print("Verified 6 paired runs, 90 medians per variant and 4096 CUPTI events")


if __name__ == "__main__":
    main()
