"""Independently audit V12/V13 paired timings, FFT trials and ablations.

Run with --write to materialize CSVs, then without it for a bytewise check.
A revision.txt beside the raw JSON files must identify the tested commit.
Uses only Python's standard library and never imports a GPU extension.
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

ROOT = Path(__file__).resolve().parent
VERSIONS = ("V12", "V13")
FILMS = ("film", "odd_film")
STEPS = FILMS + ("bias", "two_sublattices", "three_sublattices", "film_local")
FIELDS = ("demag_field", "odd_demag_field", "film_effective_field",
          "odd_film_effective_field", "large_demag_field", "volume_demag_field",
          "exchange_field", "effective_field")
SETUP = "setup_first_field"
CASES = STEPS + FIELDS + (SETUP,)
ORDERS = tuple(permutations(("auto_fused", "auto_unfused", "off_fused")))
PREFIX = "revision backend precision padding source"
RATIOS = "speedup rounds_faster r1 r2 r3 r4 r5 r6"
HEADERS = {
    "timings": f"case scope samples_per_variant v12_us v13_us {RATIOS}",
    "diagnostics": f"case factor samples_per_mode disabled_us enabled_us {RATIOS} "
                   "max_abs_m max_relative_energy",
    "diagnostic-rounds": "case factor round order disabled_mode disabled_x disabled_y "
                         "enabled_x enabled_y disabled_us enabled_us delta_us speedup "
                         "max_abs_m relative_energy_error",
    "tuning": "round device hits elapsed_ms selected_x selected_y trial_x trial_y trial_ms",
    "first-use": "case round v12_ms v13_ms v12_x v12_y v13_x v13_y",
}


def positive(value):
    return math.isfinite(value) and value > 0


def paired(pairs, summary=None):
    """Pool samples per variant. Separately count wins using round medians."""
    old, new = (median(t for row in pairs for t in row[i]) for i in (0, 1))
    ratios = [median(a)/median(b) for a, b in pairs]
    if summary is not None:
        for key, value in zip(("baseline_ms", "candidate_ms", "ratio"), (old, new, old/new)):
            assert math.isclose(summary[key], value, rel_tol=1e-12)
    return [sum(len(a) for a, _ in pairs), round(old*1000, 6), round(new*1000, 6),
            round(old/new, 8), sum(r > 1 for r in ratios), *(round(r, 8) for r in ratios)]


def tuning(run, backend, round_no, rows, prefix):
    records = run["fft_tuning"]
    if run["fft_tune_env"] == "off" or any(run[k] is not None for k in
                                           ("fft_padding_env", "fft_tensor_env", "fft_rank_env")):
        assert records == []
        return None
    assert len(records) == 1
    info = records[0]
    assert info["shape_xy"] == [513, 257]
    assert info["device"] >= 0 and info["hits"] >= 0 and positive(info["elapsed_ms"])
    assert info["device"] == run["device"].get("ordinal", info["device"])
    assert info["elapsed_ms"] <= run["first_use_ms"]["odd_film"]
    selected = tuple(info["selected_xy"])
    allowed = {(x, y) for x in (1050, 1080, 1152) for y in (540, 576)}
    if backend == "CUDA":
        allowed.add((1026, 514))
    seen = set()
    for trial in info["trials"]:
        shape = tuple(trial["grid_xy"])
        assert shape in allowed and shape not in seen
        seen.add(shape)
        assert positive(trial["ms"])
        rows["tuning"].append([*prefix, round_no, info["device"], info["hits"],
                               info["elapsed_ms"], *selected, *shape, trial["ms"]])
    assert selected in seen
    # Recompute the 3% hysteresis against the backend default. OOM or
    # unsupported plans are not included among the successful trials.
    default = (1050, 540) if backend == "METAX" else (1026, 514)
    first = info["trials"][0]
    best = min(info["trials"], key=lambda t: t["ms"])
    keep = tuple(first["grid_xy"]) == default and best["ms"] >= 0.97 * first["ms"]
    assert selected == (default if keep else tuple(best["grid_xy"]))
    return [1, *reversed(selected)]


def diagnostics(run, backend, index, tol, selected):
    assert set(run["diagnostics"]) == set(FILMS)
    for case, modes in run["diagnostics"].items():
        assert tuple(modes) == ORDERS[index]
        ref = modes["auto_fused"]
        assert ref["max_abs_m"] == 0 and ref["relative_energy_error"] == 0
        assert ref["energy_J"] != 0
        assert ref["kernel_shape_zyx"] == modes["auto_unfused"]["kernel_shape_zyx"]
        regular = [1, 512, 1024]
        default = [1, 540, 1050] if backend == "METAX" else [1, 514, 1026]
        if case == "film":
            assert ref["kernel_shape_zyx"] == regular
            assert modes["off_fused"]["kernel_shape_zyx"] == regular
        else:
            assert modes["off_fused"]["kernel_shape_zyx"] == default
            if selected:
                assert ref["kernel_shape_zyx"] == selected
            else:
                allowed = [[1, y, x] for x in (1050, 1080, 1152) for y in (540, 576)]
                assert ref["kernel_shape_zyx"] in [default, *allowed]
        for row in modes.values():
            assert len(row["step_ms"]) == 5 and all(map(positive, row["step_ms"]))
            assert positive(row["first_use_ms"]) and 0 <= row["max_abs_m"] <= tol
            error = abs(row["energy_J"] - ref["energy_J"]) / abs(ref["energy_J"])
            assert math.isclose(row["relative_energy_error"], error, abs_tol=1e-20)
            assert error <= tol


def audit(d, prefix, rows):
    backend, fp, pad = d["backend"], d["precision"], d["fft_padding"]
    assert tuple(d["variants"]) == VERSIONS and d["passed"] is True
    assert backend in ("CUDA", "METAX") and fp in ("SINGLE", "DOUBLE")
    assert ("C550" if backend == "METAX" else "5070 Ti") in d["device"]["name"]
    assert d["device"]["multiprocessors"] > 0
    assert d["fft_rank"] == "auto" and pad in ("smooth", "compact")
    assert d["fft_tune"] in ("auto", "off") and d["fuse_llg"] in ("0", "1")
    assert (d["diagnostic_warmups"], d["diagnostic_repeats"]) == (2, 5)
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
    # Raw fields and states are temporary. The per-cell mixed field tolerance
    # was checked during the comparison, not reconstructed from peak errors.
    for key in ("max_abs_m", "max_abs_field_T", "max_relative_energy"):
        assert all(math.isfinite(x) and x >= 0 for x in d[key].values())
    assert max(d["max_abs_m"].values()) <= tol
    energies = {case: 0.0 for case in STEPS}
    for i, pair in enumerate(d["rounds"]):
        assert tuple(pair) == VERSIONS[::1 if i % 2 == 0 else -1]
        selected = tuning(pair["V13"], backend, i+1, rows, prefix)
        diagnostics(pair["V13"], backend, i, tol, selected)
        for variant, run in pair.items():
            assert run["device"] == d["device"]
            for key in ("fft_padding_env", "fft_rank_env", "fft_tensor_env",
                        "fft_tune_env", "fuse_llg_env"):
                assert run[key] == d["rounds"][0]["V12"][key]
            assert (run["fft_tune_env"] or "auto") == d["fft_tune"]
            assert (run["fuse_llg_env"] or "1") == d["fuse_llg"]
            assert (run["fft_rank_env"] or "auto") == d["fft_rank"]
            assert (run["fft_padding_env"] or ("smooth" if backend == "METAX" else "compact")) == pad
            assert set(run["first_use_ms"]) == set(FILMS)
            assert all(map(positive, run["first_use_ms"].values()))
            odd = [1, 540, 1050] if pad == "smooth" else [1, 514, 1026]
            assert run["kernel_shape_zyx"] == {
                "demag_field": [1, 512, 1024],
                "odd_demag_field": selected if variant == "V13" and selected else odd,
                "large_demag_field": [1, 1024, 2048], "volume_demag_field": [16, 128, 256]}
            assert set(run["ms"]) == set(CASES)
            assert all(len(a) == 11 and all(map(positive, a)) for a in run["ms"].values())
            assert 0 < run["accepted_s"] < 1e-11
            a, b = (run["setup_ms"][key] for key in ("construct", "first_eval"))
            assert len(a) == len(b) == 11
            assert all(x > 0 and y > 0 and math.isclose(x + y, t)
                       for x, y, t in zip(a, b, run["ms"][SETUP]))
        for case, label in zip(FILMS, ("demag_field", "odd_demag_field")):
            rows["first-use"].append([*prefix, case, i+1,
                *(pair[v]["first_use_ms"][case] for v in VERSIONS),
                *(n for v in VERSIONS for n in pair[v]["kernel_shape_zyx"][label][2:0:-1])])
        assert math.isclose(pair["V12"]["accepted_s"], pair["V13"]["accepted_s"], rel_tol=tol)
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
        scope = "setup" if case == SETUP else "step" if case in STEPS else "operator"
        rows["timings"].append([*prefix, case, scope, *paired(pairs, d["summary"][case])])
    for case in FILMS:
        groups = [p["V13"]["diagnostics"][case] for p in d["rounds"]]
        for factor, control in (("llg", "auto_unfused"), ("tune", "off_fused")):
            pairs = [(g[control]["step_ms"], g["auto_fused"]["step_ms"]) for g in groups]
            rows["diagnostics"].append([*prefix, case, factor, *paired(pairs),
                                        max(g[control]["max_abs_m"] for g in groups),
                                        max(g[control]["relative_energy_error"] for g in groups)])
            for i, group in enumerate(groups, 1):
                a, b = (group[m] for m in (control, "auto_fused"))
                x, y = (median(r["step_ms"]) for r in (a, b))
                rows["diagnostic-rounds"].append([
                    *prefix, case, factor, i, ",".join(group), control,
                    *a["kernel_shape_zyx"][2:0:-1], *b["kernel_shape_zyx"][2:0:-1],
                    x*1000, y*1000, (x-y)*1000, x/y, a["max_abs_m"], a["relative_energy_error"]])


def main():
    if not __debug__:
        raise RuntimeError("Assertions are required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate the derived CSV files")
    parser.add_argument("--root", type=Path, default=ROOT, help="Input and output directory")
    parser.add_argument("--revision", help="Tested commit if revision.txt is not available")
    args = parser.parse_args()
    revision_path = args.root / "revision.txt"
    revision = args.revision
    if revision_path.exists():
        actual = revision_path.read_text(encoding="utf-8-sig").strip()
        assert revision in (None, actual)
        revision = actual
    if not revision or not re.fullmatch("[0-9a-f]{40}", revision):
        parser.error("Provide the tested commit via revision.txt or --revision")
    files = sorted(args.root.glob("*.json"))
    assert files, "No raw device comparisons found"
    rows = {name: [] for name in HEADERS}
    for path in files:
        d = json.loads(path.read_text(encoding="utf-8-sig"))
        prefix = [revision, d["backend"], d["precision"], d["fft_padding"], path.name]
        audit(d, prefix, rows)
        print(path.name, d["device"]["name"], "max_m", max(d["max_abs_m"].values()),
              "max_field_T", max(d["max_abs_field_T"].values()),
              "max_rel_E", max(d["max_relative_energy"].values()))
    for key, records in rows.items():
        path = args.root / (key + ".csv")
        stream = io.StringIO(newline="")
        writer = csv.writer(stream, lineterminator="\n")
        columns = (PREFIX + " " + HEADERS[key]).split()
        writer.writerow(columns)
        assert all(len(r) == len(columns) for r in records)
        writer.writerows(records)
        expected = stream.getvalue().encode("utf-8")
        if args.write:
            path.write_bytes(expected)
        assert path.read_bytes() == expected, f"Stale or modified output: {path.name}"
        print(path.name, len(records), "rows")
    print("Verified", len(files), "paired JSON files")


if __name__ == "__main__":
    main()
