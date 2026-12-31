"""Recompute the release medians and errors from the paired V10/V11 runs."""
import csv
import io
import json
import math
from pathlib import Path
from statistics import median
import sys


ROOT = Path(__file__).resolve().parent
REV = "211f3ef3c99c2877ddb01b709bad5abe68f36aff"
STEPS = ("film", "odd_film", "bias", "two_sublattices", "three_sublattices", "film_local")
FIELDS = ("demag_field", "odd_demag_field", "film_effective_field",
          "odd_film_effective_field", "exchange_field", "effective_field")


def audit(data):
    assert data["variants"] == ["V10", "V11"] and data["passed"] is True
    backend, fp = data["backend"], data["precision"]
    assert backend in ("METAX", "CUDA") and fp in ("SINGLE", "DOUBLE")
    assert ("C550" if backend == "METAX" else "5070 Ti") in data["device"]["name"]
    assert data["device"]["multiprocessors"] > 0
    pad = data["fft_padding"]
    assert pad in ("compact", "smooth") and data["fft_rank"] == "auto"
    assert data["operator_batch"] == 32 and len(data["rounds"]) == 6
    assert set(data["summary"]) == set(STEPS + FIELDS)
    tol = 2e-5 if fp == "SINGLE" else 1e-11
    assert data["tolerance"] == tol
    assert set(data["max_abs_m"]) == set(STEPS) | {"rejection"}
    assert set(data["max_abs_field_T"]) == set(FIELDS)
    assert set(data["max_relative_energy"]) == set(STEPS)
    for key in ("max_abs_m", "max_abs_field_T", "max_relative_energy"):
        assert all(math.isfinite(x) and x >= 0 for x in data[key].values())
    assert max(data["max_abs_m"].values()) <= tol
    # Raw field arrays are compared by compare_device.py before its temporary
    # directory is removed. Reconstruct energy differences from saved samples.
    peak_errors = {case: 0.0 for case in STEPS}
    for i, pair in enumerate(data["rounds"]):
        assert list(pair) == data["variants"][::1 if i % 2 == 0 else -1]
        for v, run in pair.items():
            assert run["device"] == data["device"]
            if backend == "METAX":
                assert pad == "smooth"
                assert run["fft_padding_env"] == ("smooth" if v == "V10" else None)
            assert run["kernel_shape_zyx"] == {
                "demag_field": [1, 512, 1024],
                "odd_demag_field": [1, 540, 1050] if pad == "smooth" else [1, 514, 1026],
            }
            assert set(run["ms"]) == set(STEPS + FIELDS)
            assert all(len(a) == 11 and all(math.isfinite(t) and t > 0 for t in a)
                       for a in run["ms"].values())
            assert 0 < run["accepted_s"] < 1e-11
        assert math.isclose(pair["V10"]["accepted_s"], pair["V11"]["accepted_s"], rel_tol=tol)
        for case in STEPS:
            a, b = (pair[v]["energy_J"][case] for v in data["variants"])
            assert len(a) == len(b) == 11 and all(map(math.isfinite, a+b))
            diff = max(abs(x-y) for x, y in zip(a, b)) / max(map(abs, a))
            peak_errors[case] = max(peak_errors[case], diff)
            assert diff <= tol
    for k, value in peak_errors.items():
        assert math.isclose(data["max_relative_energy"][k], value, abs_tol=1e-20)
    for case in STEPS + FIELDS:
        pairs = [[pair[v]["ms"][case] for v in data["variants"]] for pair in data["rounds"]]
        old, new = (median(t for row in pairs for t in row[i]) for i in (0, 1))
        rounds = [median(a)/median(b) for a, b in pairs]
        for key, value in zip(("baseline_ms", "candidate_ms", "ratio"), (old, new, old/new)):
            assert math.isclose(data["summary"][case][key], value, rel_tol=1e-12)
        yield [REV, backend, fp, pad, case, "step" if case in STEPS else "operator",
               66, round(old*1000, 6), round(new*1000, 6), round(old/new, 8),
               sum(r > 1 for r in rounds), *(round(r, 8) for r in rounds)]


def check_setup():
    with (ROOT / "cuda-setup.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 264
    for fp in ("SINGLE", "DOUBLE"):
        for variant in ("V10", "V11"):
            group = [r for r in rows if r["precision"] == fp and r["variant"] == variant]
            assert {(int(r["round"]), int(r["sample"])) for r in group} == {
                (i, j) for i in range(1, 7) for j in range(1, 12)}
            for row in group:
                assert "5070 Ti" in row["device"]
                start, first, total = (float(row[k]) for k in
                                       ("construct_ms", "first_eval_ms", "combined_ms"))
                assert start > 0 and first > 0 and math.isclose(start + first, total)
            print("CUDA setup + first field", fp, variant,
                  median(float(row["combined_ms"]) for row in group), "ms")


def check_line():
    with (ROOT / "long-line.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 8
    for backend in ("CUDA", "METAX"):
        for fp in ("SINGLE", "DOUBLE"):
            subset = [r for r in rows if r["backend"] == backend and r["precision"] == fp]
            assert {int(r["position"]) for r in subset} == {0, 262143}
            assert all(int(r["cells"]) == 262144 and int(r["fft_length"]) == 524288
                       for r in subset)
            errors = [float(r["max_abs_T"]) for r in subset]
            assert all(math.isfinite(x) and x >= 0 for x in errors)
            print(backend, fp, "max long-line error (T)", max(errors))


def main():
    if not __debug__:
        raise RuntimeError("Assertions are required")
    check_setup()
    check_line()
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(("revision backend precision padding case scope samples_per_variant "
                     "v10_us v11_us speedup rounds_faster r1 r2 r3 r4 r5 r6").split())
    files = sorted(ROOT.glob("*.json"))
    assert {p.stem for p in files} == {
        f"{config}-{fp}" for fp in ("single", "double")
        for config in ("cuda-compact", "cuda-smooth", "metax-smooth")}
    for path in files:
        d = json.loads(path.read_text(encoding="utf-8"))
        assert path.stem == "-".join(d[x].lower() for x in ("backend", "fft_padding", "precision"))
        writer.writerows(audit(d))
        print(path.name, "max_m", max(d["max_abs_m"].values()),
              "max_field_T", max(d["max_abs_field_T"].values()),
              "max_rel_E", max(d["max_relative_energy"].values()))
    csv_path = ROOT / "timings.csv"
    if sys.argv[1:] == ["--write"]:
        csv_path.write_bytes(output.getvalue().encode("utf-8"))
    else:
        assert csv_path.read_text(encoding="utf-8") == output.getvalue()
        print("Verified", len(files), "paired runs")


if __name__ == "__main__":
    main()
