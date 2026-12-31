"""Audit V13/V14 timings, cross-process choices and 3-D volume ablations.

Use --write to regenerate the CSVs, then run without it for a bytewise check.
Provide the tested commit via revision.txt or --revision. No GPU is required.
"""
import argparse
import csv
import io
import json
import math
from pathlib import Path
import re
from statistics import median

ROOT = Path(__file__).resolve().parent
VERSIONS = ("V13", "V14")
FILMS = ("film", "odd_film")
VOLUMES = {"volume_demag_field": [128, 64, 8], "volume_alt_demag_field": [96, 48, 12]}
GRIDS = {"large_demag_field": [1024, 512, 1], **VOLUMES}
STEPS = FILMS + ("bias", "two_sublattices", "three_sublattices", "film_local")
FIELDS = ("demag_field", "odd_demag_field", "film_effective_field",
          "odd_film_effective_field", *GRIDS, "exchange_field", "effective_field")
SETUP = "setup_first_field"
CASES = STEPS + FIELDS + (SETUP,)
PREFIX = "revision backend precision padding source"
RATIOS = "speedup rounds_faster r1 r2 r3 r4 r5 r6"
HEADERS = {
    "timings": f"case scope samples_per_variant v13_us v14_us {RATIOS}",
    "diagnostics": f"case samples_per_mode off_us auto_us {RATIOS} max_abs_field_T max_scaled_error",
    "diagnostic-rounds": "case round order fft_x fft_y fft_z off_us auto_us delta_us speedup "
                         "off_first_ms auto_first_ms max_abs_field_T max_scaled_error",
    "tuning": "variant round device hits policy origin cache_status elapsed_ms probe_ms selected_x selected_y trials",
    "trials": "variant round origin trial_x trial_y trial_ms",
    "first-use": "case round v13_ms v14_ms v13_x v13_y v14_x v14_y origin",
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


def tuning(d, variant, index, rows, prefix):
    run = d["rounds"][index][variant]
    records = run["fft_tuning"]
    if run["fft_tune_env"] == "off" or any(run[k] is not None for k in
                                           ("fft_padding_env", "fft_tensor_env", "fft_rank_env")):
        assert records == []
        return [1, 540, 1050] if d["fft_padding"] == "smooth" else [1, 514, 1026]
    assert len(records) == 1
    info = records[0]
    assert info["shape_xy"] == [513, 257]
    assert info["device"] == run["device"].get("ordinal", info["device"]) >= 0 and info["hits"] >= 0
    assert 0 <= info["elapsed_ms"] <= run["first_use_ms"]["odd_film"]
    selected = tuple(info["selected_xy"])
    policy, origin, probe_ms = "full", "probe", info["elapsed_ms"]
    backend = d["backend"]
    if variant == "V14":
        if d["precision"] == "SINGLE" and d["fft_tune"] != "full":
            device = d["device"]
            c550 = (backend == "METAX" and device["name"] == "MetaX C550"
                    and device["multiprocessors"] == 104 and device["warp_size"] == 64)
            policy = "c550-fp32" if c550 else "fast"
        if policy == "c550-fp32":
            origin = "policy"
        elif d["fft_cache"] == "temporary" and index > 0:
            origin = "disk"
            first = d["rounds"][0]["V14"]["fft_tuning"][0]
            for key in ("policy", "selected_xy", "trials", "probe_ms", "device"):
                assert info[key] == first[key]
        assert info["policy"] == policy and info["source"] == origin
        status = {"policy": "skipped", "disk": "hit",
                  "probe": "off" if d["fft_cache"] == "off" else "saved"}[origin]
        assert info["cache_status"] == status
        probe_ms = info["probe_ms"]
        if origin == "probe":
            assert probe_ms <= info["elapsed_ms"]
    rows["tuning"].append([*prefix, variant, index+1, info["device"], info["hits"],
                           policy, origin, info.get("cache_status", "memory"), info["elapsed_ms"],
                           probe_ms, *selected, len(info["trials"])])
    if origin == "policy":
        assert selected == (1050, 540) and info["trials"] == [] and probe_ms == 0
        return [1, 540, 1050]
    assert positive(info["elapsed_ms"]) and positive(probe_ms)
    default = (1050, 540) if backend == "METAX" else (1026, 514)
    allowed = {(x, y) for x in (1050, 1080, 1152) for y in (540, 576)} | {default}
    times = {}
    for trial in info["trials"]:
        shape = tuple(trial["grid_xy"])
        assert shape in allowed and shape not in times and positive(trial["ms"])
        times[shape] = trial["ms"]
        rows["trials"].append([*prefix, variant, index+1, origin, *shape, trial["ms"]])
    assert selected in times
    # A cached record keeps the trials of the initial selection. They are
    # verified here, but must not count as additional independent searches.
    best = min(times, key=times.get)
    threshold = 0.95 if policy == "fast" else 0.97
    keep = default in times and times[best] >= threshold*times[default]
    assert selected == (default if keep else best)
    return [1, *reversed(selected)]


def diagnostics(d, tol, rows, prefix):
    for case, shape in VOLUMES.items():
        pairs, absolute, scaled = [], [], []
        for i, pair in enumerate(d["rounds"]):
            group = pair["V14"]["volume_diagnostics"]
            assert set(group) == set(VOLUMES)
            modes = group[case]
            assert tuple(modes) == (("auto", "off") if i % 2 else ("off", "auto"))
            a, b = modes["off"], modes["auto"]
            assert a["max_abs_field_T"] == a["max_scaled_error"] == 0
            grid = [2*n for n in reversed(shape)]
            for record in modes.values():
                assert record["kernel_shape_zyx"] == grid
                assert len(record["field_ms"]) == 5 and all(map(positive, record["field_ms"]))
                assert positive(record["first_use_ms"])
                assert 0 <= record["max_scaled_error"] <= tol
                assert record["max_scaled_error"] <= record["max_abs_field_T"] < math.inf
            pairs.append((a["field_ms"], b["field_ms"]))
            absolute.append(b["max_abs_field_T"])
            scaled.append(b["max_scaled_error"])
            x, y = map(median, pairs[-1])
            rows["diagnostic-rounds"].append([
                *prefix, case, i+1, ",".join(modes), *reversed(grid),
                x*1000, y*1000, (x-y)*1000, x/y, a["first_use_ms"], b["first_use_ms"],
                absolute[-1], scaled[-1]])
        rows["diagnostics"].append([*prefix, case, *paired(pairs), max(absolute), max(scaled)])


def audit(d, prefix, rows):
    backend, fp, pad = d["backend"], d["precision"], d["fft_padding"]
    assert tuple(d["variants"]) == VERSIONS and d["passed"] is True
    assert backend in ("CUDA", "METAX") and fp in ("SINGLE", "DOUBLE")
    assert d["device"]["name"] and d["device"]["multiprocessors"] > 0
    assert d["fft_rank"] == "auto" and pad in ("smooth", "compact")
    assert d["fft_tune"] in ("auto", "off", "full") and d["fuse_llg"] in ("0", "1")
    assert d["fft_cache"] in ("temporary", "off") and d["fft_volume"] in ("auto", "off")
    assert (d["volume_diagnostic_warmups"], d["volume_diagnostic_repeats"]) == (8, 5)
    assert d["operator_batch"] == 32 and len(d["rounds"]) == 6
    assert (d["setup_warmups"], d["setup_batch"]) == (2, 1)
    assert d["extra_grids_xyz"] == GRIDS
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
        for variant, run in pair.items():
            assert run["device"] == d["device"]
            for key in ("fft_padding_env", "fft_rank_env", "fft_tensor_env", "fuse_llg_env"):
                assert run[key] == d["rounds"][0]["V13"][key]
            if variant == "V13":
                assert run["fft_cache_env"] is None and run["fft_volume_env"] is None
                assert (run["fft_tune_env"] or "auto") == ("off" if d["fft_tune"] == "off" else "auto")
            else:
                assert run["fft_cache_env"] == d["fft_cache"]
                assert (run["fft_volume_env"] or "auto") == d["fft_volume"]
                assert (run["fft_tune_env"] or "auto") == d["fft_tune"]
            assert (run["fuse_llg_env"] or "1") == d["fuse_llg"]
            assert (run["fft_rank_env"] or "auto") == d["fft_rank"]
            assert (run["fft_padding_env"] or ("smooth" if backend == "METAX" else "compact")) == pad
            assert set(run["first_use_ms"]) == set(FILMS)
            assert all(map(positive, run["first_use_ms"].values()))
            odd = tuning(d, variant, i, rows, prefix)
            grids = {label: [2*n if n != 1 else 1 for n in reversed(shape)]
                     for label, shape in GRIDS.items()}
            grids.update(demag_field=[1, 512, 1024], odd_demag_field=odd)
            assert run["kernel_shape_zyx"] == grids
            assert set(run["ms"]) == set(CASES)
            assert all(len(a) == 11 and all(map(positive, a)) for a in run["ms"].values())
            assert 0 < run["accepted_s"] < 1e-11
            a, b = (run["setup_ms"][key] for key in ("construct", "first_eval"))
            assert len(a) == len(b) == 11
            assert all(x > 0 and y > 0 and math.isclose(x + y, t)
                       for x, y, t in zip(a, b, run["ms"][SETUP]))
        for case, label in zip(FILMS, ("demag_field", "odd_demag_field")):
            records = pair["V14"]["fft_tuning"]
            origin = records[0]["source"] if case == "odd_film" and records else "none"
            rows["first-use"].append([*prefix, case, i+1,
                *(pair[v]["first_use_ms"][case] for v in VERSIONS),
                *(n for v in VERSIONS for n in pair[v]["kernel_shape_zyx"][label][2:0:-1]), origin])
        assert math.isclose(pair["V13"]["accepted_s"], pair["V14"]["accepted_s"], rel_tol=tol)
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
    diagnostics(d, tol, rows, prefix)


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
    files = sorted(p for p in args.root.glob("*.json") if not p.name.startswith("cache-"))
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
