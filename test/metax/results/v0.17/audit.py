"""Recompute paired V16/V17, decomposition, timing and error tables offline.

During collection, validate(data) accepts shortened runs. For a release,
place revision.txt and *-fft-*.json in one directory, run with --root DIR
--write once, then omit --write to verify all CSVs byte for byte. Uses the
Python standard library only. Absolute device times and speedups vary.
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


FIXED = ([128, 64, 8], [96, 48, 12], [512, 256, 1], [128, 64, 16])
SHAPES = FIXED + ([105, 63, 9],)
VARIANTS = ["V16", "V17"]
MODES = ["native", "tiled", "strided", "fused"]
STAGES = "pad_us forward_us tensor_us inverse_us crop_us"
WORK = ("step", "field", "first_use", "second_first_use")
COUNTERS = ("created hits fallbacks live users explicit_live requested_bytes "
            "workspace_bytes spectrum_bytes saved_bytes")
PREFIX = "revision backend precision x y z"
ERRORS = "max_abs_T max_abs_m max_norm_error relative_energy"
RATIOS = "speedup rounds_faster r1 r2 r3 r4 r5 r6"
COLS = {
    "fft-trajectory": "step time_s v16_J v17_J abs_m norm relative_energy",
    "fft-summary": "workload samples v16_us v17_us " + RATIOS + " " + ERRORS,
    "fft-steps": "round sample v16_step_us v17_step_us v16_field_us v17_field_us "
                 "time_s v16_energy_J v17_energy_J abs_m norm_error",
    "fft-rounds": "round first_variant v16_fft_x v16_fft_y v16_fft_z v17_fft_x v17_fft_y "
                  "v17_fft_z v16_grid_source v17_grid_source selected "
                  "v16_init_ms v17_init_ms v16_first_field_ms v17_first_field_ms "
                  "v16_first_use_ms v17_first_use_ms v16_second_first_use_ms v17_second_first_use_ms "
                  "v16_step_us v17_step_us v16_field_us v17_field_us v16_second_abs_T "
                  "v17_second_abs_T v16_revisit_abs_T v17_revisit_abs_T " + ERRORS,
    "fft-trials": "round variant source candidate fft_x fft_y fft_z ms selected",
    "fft-plans": "round variant phase " + COUNTERS,
    "fft-split": "round phase requested selected source fft_x fft_y fft_z inner_batch "
                 "outer_batch extra_bytes probe_ms native_us tiled_us strided_us fused_us",
    "fft-control": "requested workload valid_rounds samples native_us mode_us " + RATIOS + " " + ERRORS,
    "fft-control-rounds": "round order requested selected source first_use_ms field_us step_us " + ERRORS,
    "fft-events": "round requested selected sample " + STAGES + " total_us",
    "fft-sensitivity": "workload speedup v16_first v17_first drop_min drop_max "
                       "first_delta_us later_delta_us saving_us first_calls later_calls",
}


def finite(v):
    return type(v) in (int, float) and math.isfinite(v)


def positive(v):
    return finite(v) and v > 0


def nonnegative(v):
    return finite(v) and v >= 0


def ratios(groups):
    a, b = [median(t for pair in groups for t in pair[i]) for i in (0, 1)]
    runs = [median(x)/median(y) for x, y in groups]
    return [sum(len(pair[0]) for pair in groups), a, b, a/b, sum(t > 1 for t in runs), *runs]


def check_tuning(row, shape, grid, fp, history):
    """Recompute the grid-selection rule from recorded candidate timings."""
    base = [2*n if n > 1 else n for n in shape]
    if shape in FIXED:
        assert row is None and grid == base
        return []
    assert row is not None, f"Missing 3D tuning record for {shape}"
    assert row["policy"] == ("volume-fast" if fp == "SINGLE" else "volume-full")
    assert row["source"] in ("disk", "probe")
    assert positive(row["elapsed_ms"]) and positive(row["probe_ms"])
    assert type(row["hits"]) is int and row["hits"] >= 0
    assert row["memory_bypasses"] == 0 and row["selected_xyz"] == grid
    trials = row["trials"]
    assert trials and len({tuple(t["grid_xyz"]) for t in trials}) == len(trials)
    assert trials[0]["grid_xyz"] == base
    if history is None:
        assert row["source"] == "probe"
    if row["source"] == "disk":
        assert row["cache_status"] == "hit" and (trials, row["probe_ms"]) == history
    else:
        assert row["probe_ms"] <= row["elapsed_ms"]
    for t in trials:
        assert positive(t["ms"]) and len(t["grid_xyz"]) == 3
        assert 4*math.prod(t["grid_xyz"]) <= 5*math.prod(base)
        for n, lower in zip(t["grid_xyz"], base):
            assert type(n) is int and n >= lower and n % 2 == 0
            for p in (2, 3, 5, 7):
                while n % p == 0:
                    n //= p
            assert n == 1
    best = min(trials, key=lambda t: t["ms"])
    threshold = 0.95 if fp == "SINGLE" else 0.97
    pick = best if best["ms"] < threshold * trials[0]["ms"] else trials[0]
    assert grid == pick["grid_xyz"]
    return trials


def check_plans(plans, fp):
    assert set(plans) == {"before", "first", "second"}
    prev = None
    for phase in ("before", "first", "second"):
        p = plans[phase]
        assert all(type(p[k]) is int and p[k] >= 0 for k in COUNTERS.split())
        assert p["users"] >= p["live"] >= p["explicit_live"]
        assert p["workspace_bytes"] <= p["requested_bytes"]
        if p["live"] == 1:
            expected = ((p["users"]-1)*p["spectrum_bytes"]
                        + p["users"]*p["requested_bytes"] - p["workspace_bytes"])
            assert p["saved_bytes"] == expected
        if fp == "SINGLE":
            assert not any(p[k] for k in COUNTERS.split())
        if prev is not None:
            assert all(p[k] >= prev[k] for k in ("created", "hits", "fallbacks"))
        prev = p


def check_run(run, count, tol, control=False):
    for key in ("init_ms", "first_field_ms", "first_use_ms"):
        assert positive(run[key])
    assert math.isclose(run["init_ms"] + run["first_field_ms"], run["first_use_ms"])
    assert set(run["us"]) == {"field", "step"}
    for values in run["us"].values():
        assert len(values) == count and all(positive(t) for t in values)
    assert len(run["energy_J"]) == len(run["time_s"]) == count
    assert all(finite(v) for v in run["energy_J"])
    for j, t in enumerate(run["time_s"]):
        assert positive(t) and math.isclose(t, (3+j)*1e-14, rel_tol=tol)
    if not control:
        assert positive(run["second_first_use_ms"])
        for k in ("second", "revisit"):
            assert nonnegative(run[k+"_abs_T"])
            assert 0 <= run[k+"_scaled"] <= min(tol, run[k+"_abs_T"])


def check_errors(a, b, e, count, tol):
    assert a["time_s"] == b["time_s"]
    assert len(e["abs_m"]) == len(e["norm"]) == count
    assert all(nonnegative(t) and t <= tol for t in e["abs_m"] + e["norm"])
    assert nonnegative(e["max_abs_T"]) and nonnegative(e["scaled"])
    assert e["scaled"] <= min(tol, e["max_abs_T"])
    peak = max(map(abs, a["energy_J"]))
    delta = max(abs(l-h) for l, h in zip(a["energy_J"], b["energy_J"]))
    assert peak > 0 and e["relative_energy"] == delta / peak <= tol
    return [e["max_abs_T"], max(e["abs_m"]), max(e["norm"]), e["relative_energy"]]


def check_split(tables, key, phase, info, requested, grid):
    fp = key[1]
    shape = key[2:5]
    outer = shape[2] if shape[2] > 1 else shape[1]
    nxy = (grid[0]//2+1) * (grid[1] if shape[2] > 1 else 1)
    modes = MODES if shape == FIXED[0] else MODES[:3]
    assert info["fft_xyz"] == grid and info["requested"] == requested
    selected, source = info["selected"], info["source"]
    assert selected in modes and source in ("skip", "forced", "probe", "memory", "fallback")
    if requested != "auto" and selected != requested:
        assert source == "fallback"
    if source == "fallback":
        assert selected == "native"
    assert info["inner_batch"] == {"native": 3, "strided": outer,
                                   "tiled": 3*outer, "fused": 3*outer}[selected]
    assert info["outer_batch"] == {"native": 0, "strided": nxy,
                                    "tiled": 3*nxy, "fused": 0}[selected]
    extra = 6*grid[1]*grid[2]*(8 if fp == "DOUBLE" else 4)
    assert info["extra_bytes"] == (extra if selected == "tiled" else 0)
    assert info["pool_extra_bytes"] == (extra if requested in ("auto","tiled") and shape in FIXED else 0)
    assert type(info["reused"]) is bool
    if fp == "SINGLE" or selected == "native":
        assert not info["reused"]
    trials = info["trials_us"]
    assert set(trials).issubset(modes) and all(positive(v) for v in trials.values())
    assert nonnegative(info["probe_ms"])
    if requested == "auto" and source in ("memory", "probe") and trials:
        assert "native" in trials and selected in trials
        if selected != "native":
            assert trials[selected] <= 0.95*trials["native"]
            assert trials[selected] == min(trials.values())
    tables["fft-split"].append([*key, phase, requested, selected, source, *grid,
                                info["inner_batch"], info["outer_batch"], info["extra_bytes"],
                                info["probe_ms"], *(trials.get(k, "") for k in MODES)])
    return selected


def control_round(tables, key, case, groups, tol):
    shape, r = key[2:5], key[-1]
    grid, ctrl = case["fft_xyz"], case["control"]
    modes = MODES[:3]
    if shape == FIXED[0]:
        orders = (["native", "tiled", "fused", "strided"],
                  ["tiled", "strided", "native", "fused"],
                  ["strided", "native", "fused", "tiled"])
        order = orders[((r-1)//2) % 3][::1 if r % 2 else -1]
    else:
        order = list(tuple(permutations(modes))[(r-1) % 6])
    runs = ctrl["runs"]
    assert ctrl["order"] == order and set(runs) == set(order)
    ref = runs["native"]
    for pos, mode in enumerate(order):
        run = runs[mode]
        check_run(run, 9, tol, control=True)
        assert run["fft_xyz"] == grid
        info = run["split"]
        selected = check_split(tables, key, "control", info, mode, grid)
        events = run["events"]
        assert set(events) == set(STAGES.split())
        for values in events.values():
            assert len(values) == 8 and all(nonnegative(t) for t in values)
        for j in range(8):
            values = [events[k][j] for k in STAGES.split()]
            tables["fft-events"].append([*key, mode, selected, j+1, *values, sum(values)])
        errors = [""]*4
        if mode != "native":
            errors = check_errors(ref, run, run["errors"], 9, tol)
            groups.setdefault(mode, []).append((ref, run, errors, selected == mode))
        tables["fft-control-rounds"].append([
            *key, pos+1, mode, selected, info["source"], run["first_use_ms"],
            median(run["us"]["field"]), median(run["us"]["step"]), *errors])


def controls(tables, head, groups):
    # Exclude fallback observations from both sides of every forced/native
    # timing comparison. Preserve the actual round positions, including gaps.
    for mode in MODES[1:]:
        if mode not in groups:
            continue
        rows = groups[mode]
        accepted = [(a, b, err) for a, b, err, ok in rows if ok]
        for kind in ("field", "step"):
            values = ["" for _ in rows]
            stats, errors = [0, "", "", "", 0], [""]*4
            if accepted:
                raw = [[a["us"][kind], b["us"][kind]] for a, b, _ in accepted]
                stats = ratios(raw)[:5]
                values = [median(a["us"][kind])/median(b["us"][kind]) if ok else ""
                          for a, b, _, ok in rows]
                errors = list(map(max, zip(*(v[2] for v in accepted))))
            tables["fft-control"].append([*head, mode, kind, len(accepted), *stats, *values, *errors])


def sensitivity(tables, head, groups):
    def ratio(rows):
        return ratios(rows)[3] if rows else ""

    def calls(delta, saved):
        if not saved > 0 or delta == "":
            return ""
        return max(0, math.ceil(delta / saved))

    starts = groups["first_use"]
    delta = starts[0][1][0] - starts[0][0][0]
    later = "" if len(starts) == 1 else median(b[0] for a, b in starts[1:]) - median(
        a[0] for a, b in starts[1:])
    for kind in ("step", "field"):
        rows = groups[kind]
        _, v16, v17, total = ratios(rows)[:4]
        saved = v16 - v17
        drops = [ratio(rows[:i] + rows[i+1:]) for i in range(len(rows))]
        tables["fft-sensitivity"].append([
            *head, kind, total, ratio(rows[::2]), ratio(rows[1::2]), min(drops), max(drops),
            delta, later, saved, calls(delta, saved), calls(later, saved)])


def validate(data):
    """The full fields and magnetization arrays are compared during collection."""
    if not __debug__:
        raise RuntimeError("Enable assertions")
    assert data["passed"] is True and data["variants"] == VARIANTS
    backend, fp, device = (data[k] for k in ("backend", "precision", "device"))
    assert backend in ("CUDA", "METAX") and fp in ("SINGLE", "DOUBLE")
    assert set(device) == {"name", "warp_size", "multiprocessors"}
    assert device["name"] and min(device["warp_size"], device["multiprocessors"]) > 0
    assert data["dt_s"] == 1e-14 and data["warmups"] == 2
    assert data["field_batch"] == 8 and data["control_repeats"] == 9 and data["event_count"] == 8
    count = data["repeats"]
    assert len(data["rounds"]) == data["n_rounds"] > 0 and count > 0
    tol = 2e-5 if fp == "SINGLE" else 1e-11
    tables = {k: [] for k in COLS}
    for i, shape in enumerate(SHAPES):
        head = [backend, fp, *shape]
        groups = {k: [] for k in WORK}
        peaks, forced, history = [], {}, {}
        for r, pair in enumerate(data["rounds"]):
            key = [*head, r+1]
            assert pair["order"] == VARIANTS[::1 if r % 2 == 0 else -1]
            assert len(pair["cases"]) == len(SHAPES)
            case = pair["cases"][i]
            assert case["shape_xyz"] == shape
            a, b, e = case["V16"], case["V17"], case["errors"]
            for run in (a, b):
                check_run(run, count, tol)
            errors = check_errors(a, b, e, count, tol)
            peaks.append(errors)

            selected = "native"
            if shape in FIXED:
                selected = check_split(tables, key, "first", b["split"], "auto", b["fft_xyz"])
                check_split(tables, key, "second", b["second_split"], "auto", b["fft_xyz"])
                control_round(tables, key, b, forced, tol)
            else:
                assert all(k not in b for k in ("split", "second_split", "control"))
            if r+1 == data["n_rounds"] and shape in FIXED[:3]:
                check_split(tables, key, "trajectory", b["trajectory_split"], "auto", b["fft_xyz"])
                rows = e["trajectory"]
                assert [t["step"] for t in rows] == [0, 1, 8, 32, 64, 128, 256]
                peak = max(abs(t["v16_J"]) for t in rows)
                assert finite(peak) and peak > 0
                for t in rows:
                    assert math.isclose(t["time_s"], t["step"]*data["dt_s"], rel_tol=tol)
                    assert t["relative_energy"] == abs(t["v16_J"]-t["v17_J"])/peak
                    assert all(nonnegative(t[k]) and t[k] <= tol
                               for k in ("relative_energy", "abs_m", "norm"))
                    tables["fft-trajectory"].append(
                        [*head, *(t[k] for k in COLS["fft-trajectory"].split())])
            else:
                assert "trajectory" not in e
                assert "trajectory_split" not in b
            for variant, run in zip(VARIANTS, (a, b)):
                grid, row = run["fft_xyz"], run["tuning"]
                trials = check_tuning(row, shape, grid, fp, history.get(variant))
                if trials:
                    history[variant] = (trials, row["probe_ms"])
                    for j, trial in enumerate(trials):
                        candidate = trial["grid_xyz"]
                        tables["fft-trials"].append([
                            *key, variant, row["source"], j+1, *candidate, trial["ms"],
                            int(candidate == grid)])
                check_plans(run["plan"], fp)
                for phase in ("before", "first", "second"):
                    values = run["plan"][phase]
                    tables["fft-plans"].append([
                        *key, variant, phase, *(values[k] for k in COUNTERS.split())])
            for j in range(count):
                tables["fft-steps"].append([
                    *key, j+1, a["us"]["step"][j], b["us"]["step"][j],
                    a["us"]["field"][j], b["us"]["field"][j], a["time_s"][j],
                    a["energy_J"][j], b["energy_J"][j], e["abs_m"][j], e["norm"][j]])
            for k in WORK:
                groups[k].append([run["us"][k] if k in ("field", "step") else
                                  [1000*run[k+"_ms"]] for run in (a, b)])
            sources = [run["tuning"]["source"] if run["tuning"] else "fixed" for run in (a, b)]
            tables["fft-rounds"].append([
                *key, pair["order"][0], *a["fft_xyz"], *b["fft_xyz"], *sources, selected,
                *(run[k] for k in ("init_ms", "first_field_ms", "first_use_ms",
                                   "second_first_use_ms") for run in (a, b)),
                *(median(run["us"][k]) for k in ("step", "field") for run in (a, b)),
                *(run[k] for k in ("second_abs_T", "revisit_abs_T") for run in (a, b)), *errors])

        for label, times in groups.items():
            tables["fft-summary"].append([*head, label, *ratios(times), *map(max, zip(*peaks))])
        controls(tables, head, forced)
        sensitivity(tables, head, groups)
    return tables


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--write", action="store_true")
    p.add_argument("--revision")
    args = p.parse_args()
    revision = args.revision or (args.root / "revision.txt").read_text().strip()
    assert re.fullmatch("[0-9a-f]{40}", revision)
    files = sorted(args.root.glob("*-fft-*.json"))
    assert files, "Missing *-fft-*.json"
    tables = {key: [] for key in COLS}
    devices, seen = {}, set()
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        assert data["n_rounds"] == 6 and data["repeats"] == 11
        key = (data["backend"], data["precision"])
        assert key not in seen and data["device"] == devices.setdefault(key[0], data["device"])
        seen.add(key)
        for k, rows in validate(data).items():
            tables[k].extend(rows)
    for key, rows in tables.items():
        buf = io.StringIO(newline="")
        out = csv.writer(buf, lineterminator="\n")
        columns = (PREFIX + " " + COLS[key]).split()
        out.writerow(columns)
        for row in rows:
            assert len(row)+1 == len(columns)
            out.writerow([revision, *row])
        path = args.root/(key+".csv")
        expected = buf.getvalue().encode()
        if args.write:
            path.write_bytes(expected)
        assert path.read_bytes() == expected, f"Stale {path.name}"
        print(path.name, len(rows), "rows")
    print("Verified", len(files), "V16/V17 comparisons")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main()
