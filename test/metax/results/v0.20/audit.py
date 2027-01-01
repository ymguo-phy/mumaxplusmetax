"""Recompute paired V19/V20, cache, FFT8 and numerical checks offline.

Both variants start cold. Later workers must reload the original
decision, including historical probe times. Only validation_ms describes
the new validation, never add a recalled probe_ms to wall-clock totals.
A separate three-process test refreshes copies of the V20 decision files.
The synthetic stale selection on grid A is excluded from measured speedups.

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


SHAPES = ([96, 48, 12], [128, 64, 16], [128, 64, 8],
          [512, 256, 1], [128, 64, 12], [96, 48, 16])
VARIANTS = ["V19", "V20"]
MODES = ["native", "tiled", "strided", "fused"]
STAGES = "pad_us forward_us tensor_us inverse_us crop_us"
WORK = ("step", "field", "first_use", "second_first_use")
COUNTERS = ("created hits fallbacks live users explicit_live requested_bytes "
            "workspace_bytes spectrum_bytes saved_bytes")
PREFIX = "revision backend precision x y z"
ERRORS = "max_abs_T max_abs_m max_norm_error relative_energy"
RATIOS = "speedup rounds_faster r1 r2 r3 r4 r5 r6"
COLS = {
    "fft-trajectory": "step time_s v19_J v20_J abs_m norm relative_energy",
    "fft-summary": "workload samples v19_us v20_us " + RATIOS + " " + ERRORS,
    "fft-steps": "round sample v19_step_us v20_step_us v19_field_us v20_field_us "
                 "time_s v19_energy_J v20_energy_J abs_m norm_error",
    "fft-rounds": "round first_variant v19_fft_x v19_fft_y v19_fft_z v20_fft_x v20_fft_y "
                  "v20_fft_z v19_grid_source v20_grid_source v19_selected v20_selected "
                  "v19_init_ms v20_init_ms v19_first_field_ms v20_first_field_ms "
                  "v19_first_use_ms v20_first_use_ms v19_second_first_use_ms v20_second_first_use_ms "
                  "v19_step_us v20_step_us v19_field_us v20_field_us v19_second_abs_T "
                  "v20_second_abs_T v19_revisit_abs_T v20_revisit_abs_T " + ERRORS,
    "fft-trials": "round variant source candidate fft_x fft_y fft_z us selected",
    "fft-plans": "round variant phase " + COUNTERS,
    "fft-split": "round variant phase requested selected source fft_x fft_y fft_z inner_batch "
                 "outer_batch extra_bytes pool_extra_bytes reused shared_workspace inner_workspace_bytes "
                 "probe_ms native_us tiled_us strided_us fused_us cache_status validation_ms fft8",
    "fft-cache": "round source cache_status selected fft8 probe_ms validation_ms "
                 "second_source v19_first_use_ms v20_first_use_ms delta_ms "
                 "v19_source v19_cache_status v19_selected v19_fft8 v19_probe_ms "
                 "v19_validation_ms v19_second_source legacy_us auto_us fft8_rounds",
    "fft-recheck": "age_days injected original_selected original_fft8 previous_selected "
                   "previous_fft8 recheck corrected selected fft8 replay_selected replay_fft8 "
                   "fresh_source expired_source replay_source probe_ms legacy_us auto_us "
                   "fft8_rounds max_abs_T",
    "film-rk-steps": "round sampled_hits trajectory_hits",
    "film-rk-summary": "workload samples off_us on_us " + RATIOS + " " + ERRORS,
    "film-rk-rounds": "round first_policy selected off_hits on_hits off_field_us on_field_us off_step_us "
                      "on_step_us field_speedup step_speedup " + ERRORS,
    "film-rk-events": "round policy workload sample " + STAGES + " total_us",
    "fft8-summary": "workload samples legacy_us auto_us " + RATIOS + " " + ERRORS,
    "fft8-rounds": "round first_policy legacy_field_us auto_field_us legacy_step_us auto_step_us "
                   "field_speedup step_speedup " + ERRORS,
    "fft8-events": "round policy sample " + STAGES + " total_us",
    "fft-control": "variant requested workload valid_rounds samples native_us mode_us " + RATIOS + " " + ERRORS,
    "fft-control-rounds": "round variant order requested selected source first_use_ms field_us step_us " + ERRORS,
    "fft-events": "round variant requested selected sample " + STAGES + " total_us",
    "fft-sensitivity": "workload speedup v19_first v20_first drop_min drop_max "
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


def check_plans(plans):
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


def check_split(tables, key, variant, phase, info, requested, grid):
    fp = key[1]
    shape = key[2:5]
    outer = shape[2] if shape[2] > 1 else shape[1]
    nxy = (grid[0]//2+1) * (grid[1] if shape[2] > 1 else 1)
    fused = shape[2] in (8, 12, 16)
    modes = MODES if fused else MODES[:3]
    assert info["fft_xyz"] == grid and info["requested"] == requested
    selected, source = info["selected"], info["source"]
    assert selected in modes and source in ("skip", "forced", "probe", "memory", "disk", "fallback")
    if requested == "auto":
        assert source != "forced"
    else:
        assert source in ("forced", "fallback")
        if source == "forced":
            assert selected == requested
    if source == "fallback":
        assert selected == "native"
    assert info["inner_batch"] == {"native": 3, "strided": outer,
                                   "tiled": 3*outer, "fused": 3*outer}[selected]
    assert info["outer_batch"] == {"native": 0, "strided": nxy,
                                    "tiled": 3*nxy, "fused": 0}[selected]
    extra = 6*grid[1]*grid[2]*(8 if fp == "DOUBLE" else 4)
    assert info["extra_bytes"] == (extra if selected == "tiled" else 0)
    pool = info["pool_extra_bytes"]
    assert pool in (0, extra) and pool >= info["extra_bytes"]
    if requested not in ("auto", "tiled"):
        assert pool == 0
    assert type(info["reused"]) is bool
    shared, workspace = info["shared_workspace"], info["inner_workspace_bytes"]
    assert type(shared) is bool and type(workspace) is int and workspace >= 0
    assert shared == (workspace > 0)
    if selected == "native":
        assert not info["reused"] and not shared
    status, validation, fft8 = info["cache_status"], info["validation_ms"], info["fft8"]
    assert type(status) is str and status and nonnegative(validation)
    if shape[2] == 8 and selected == "fused":
        if requested == "auto":
            assert fft8 in ("legacy", "auto")
        else:
            assert fft8 == ("legacy" if phase == "fft8-legacy" else "auto")
    else:
        assert fft8 == "none"
    if source == "memory":
        assert validation == 0
    if variant == "V20":
        layouts = info["fft8_trials_us"]
        assert type(layouts) is dict and type(info["fft8_rounds"]) is int
        if requested == "auto" and shape[2] == 8:
            assert set(layouts) == {"legacy", "auto"} and all(positive(t) for t in layouts.values())
            assert info["fft8_rounds"] in (6, 10)
            assert info["trials_us"]["fused"] == min(layouts.values())
            if selected == "fused":
                assert layouts[fft8] == info["trials_us"]["fused"]
        else:
            assert layouts == {} and info["fft8_rounds"] == 0
        assert type(info["corrected"]) is bool
        if phase != "expired":
            assert info["recheck"] == info["previous_selected"] == info["previous_fft8"] == "none"
            assert not info["corrected"]
    trials = info["trials_us"]
    assert set(trials).issubset(modes) and all(positive(v) for v in trials.values())
    assert nonnegative(info["probe_ms"])
    if source in ("memory", "probe", "disk"):
        assert "native" in trials and selected in trials
        assert set(trials) == set(modes) and positive(info["probe_ms"])
        winner, cutoff = "native", 0.95*trials["native"]
        for mode, us in sorted(trials.items()):
            if us < cutoff:
                winner, cutoff = mode, us
        assert winner == selected
    if phase == "first":
        # A disk hit contains historical measurements. The source column
        # distinguishes these records from new timing samples.
        for mode in MODES:
            if mode in trials:
                tables["fft-trials"].append([
                    *key, variant, source, mode, *grid, trials[mode], int(mode == selected)])
    tables["fft-split"].append([*key, variant, phase, requested, selected, source, *grid,
                                info["inner_batch"], info["outer_batch"], info["extra_bytes"],
                                pool, int(info["reused"]), int(shared), workspace, info["probe_ms"],
                                *(trials.get(k, "") for k in MODES), status, validation, fft8])
    return selected


def same_decision(a, b):
    for k in ("selected", "fft8", "trials_us", "probe_ms", "fft8_trials_us", "fft8_rounds"):
        assert a.get(k) == b.get(k), k


def layout_times(info):
    layouts = info["fft8_trials_us"]
    return [layouts.get("legacy", ""), layouts.get("auto", ""), info["fft8_rounds"]]


def check_cache(tables, key, a, b, initial):
    """Require actual warm hits in both builds, not merely matching choices."""
    expected = ("probe", "saved") if key[-1] == 1 else ("disk", "hit")
    for variant, run in zip(VARIANTS, (a, b)):
        first, second = run["split"], run["second_split"]
        assert (first["source"], first["cache_status"]) == expected, (key, first)
        assert second["source"] == "memory"
        for info in (first, second):
            same_decision(info, initial[variant]["split"])
    old, first = a["split"], b["split"]
    tables["fft-cache"].append([
        *key, first["source"], first["cache_status"], first["selected"], first["fft8"],
        first["probe_ms"], first["validation_ms"], b["second_split"]["source"],
        a["first_use_ms"], b["first_use_ms"], b["first_use_ms"]-a["first_use_ms"],
        old["source"], old["cache_status"], old["selected"], old["fft8"], old["probe_ms"],
        old["validation_ms"], a["second_split"]["source"], *layout_times(first)])


def check_recheck(tables, data, tol):
    """The deliberate low cost on grid A never enters fft-trials or the speedup tables."""
    trial = data["recheck"]
    assert trial["age_days"] == 7 and trial["synthetic_grid"] == SHAPES[0]
    assert trial["synthetic_strided_us"] == 0.001
    phases = {"fresh": ("disk", "hit"), "expired": ("probe", "saved"), "replay": ("disk", "hit")}
    assert set(trial["passes"]) == set(phases)
    assert all(len(items) == len(SHAPES) for items in trial["passes"].values())
    for i, shape in enumerate(SHAPES):
        original = data["rounds"][0]["cases"][i]["V20"]
        init = original["split"]
        key = [data["backend"], data["precision"], *shape]
        results = [trial["passes"][k][i] for k in phases]
        first, renewed, replay = [r["split"] for r in results]
        for (phase, expected), run in zip(phases.items(), results):
            info = run["split"]
            check_split({"fft-split": []}, [*key, 0], "V20", phase, info, "auto", original["fft_xyz"])
            assert (info["source"], info["cache_status"]) == expected
            assert nonnegative(run["abs_T"]) and nonnegative(run["scaled"])
            assert run["scaled"] <= min(tol, run["abs_T"])
            assert all(positive(run[k]) for k in ("init_ms", "first_field_ms", "first_use_ms"))
            assert math.isclose(run["init_ms"]+run["first_field_ms"], run["first_use_ms"])
        if i == 0:
            altered = dict(init, selected="strided", fft8="none",
                           trials_us=dict(init["trials_us"], strided=trial["synthetic_strided_us"]))
            same_decision(first, altered)
        else:
            same_decision(first, init)
        assert renewed["recheck"] == "expired"
        assert renewed["previous_selected"] == first["selected"]
        assert renewed["previous_fft8"] == first["fft8"]
        changed = any(first[k] != renewed[k] for k in ("selected", "fft8"))
        assert renewed["corrected"] == changed
        same_decision(renewed, replay)
        tables["fft-recheck"].append([
            *key, trial["age_days"], int(i == 0), init["selected"], init["fft8"],
            first["selected"], first["fft8"], renewed["recheck"], int(changed),
            renewed["selected"], renewed["fft8"], replay["selected"], replay["fft8"],
            first["source"], renewed["source"], replay["source"], renewed["probe_ms"],
            *layout_times(renewed), max(r["abs_T"] for r in results)])


def event_rows(tables, name, key, events, count=8):
    assert set(events) == set(STAGES.split())
    for values in events.values():
        assert len(values) == count and all(nonnegative(t) for t in values)
    for j in range(count):
        values = [events[k][j] for k in STAGES.split()]
        tables[name].append([*key, j+1, *values, sum(values)])


def check_toggle(tables, key, case, groups, tol, film=False):
    grid = case["fft_xyz"]
    name, labels = ("film-rk", ["0", "1"]) if film else ("fft8", ["legacy", "auto"])
    ctrl = case["film_rk" if film else "fft8"]
    runs = ctrl["runs"]
    order = labels[::1 if key[-1] % 2 else -1]
    assert ctrl["order"] == order and set(runs) == set(order)
    row = [*key, order[0]]
    for policy in order:
        run = runs[policy]
        check_run(run, 9, tol, control=True)
        assert run["fft_xyz"] == grid
        info = run["split"]
        check_split(tables, key, "V20", name+"-"+policy, info, "auto" if film else "fused", grid)
        if film:
            assert run["film_rk"] == policy and info["source"] == "memory"
            assert run["film_rk_steps"] == (11 if policy == "1" else 0)
            same_decision(info, case["split"])
            event_rows(tables, "film-rk-events", [*key, policy, "field"], run["events"])
            event_rows(tables, "film-rk-events", [*key, policy, "step"], run["step_events"], 18)
        else:
            assert info["selected"] == "fused" and info["fft8"] == policy
            event_rows(tables, "fft8-events", [*key, policy], run["events"])
    a, b = (runs[k] for k in labels)
    if film:
        row.extend([case["split"]["selected"], a["film_rk_steps"], b["film_rk_steps"]])
    errors = check_errors(a, b, ctrl["errors"], 9, tol)
    speedups = []
    for kind in ("field", "step"):
        x, y = a["us"][kind], b["us"][kind]
        groups[kind].append((x, y, errors))
        row.extend((median(x), median(y)))
        speedups.append(median(x)/median(y))
    tables[name+"-rounds"].append([*row, *speedups, *errors])


def control_round(tables, key, variant, case, groups, tol):
    grid, ctrl = case["fft_xyz"], case["control"]
    modes = ("native", "tiled", "fused")
    orders = tuple(permutations(modes))
    order = list(orders[(key[-1]-1) % len(orders)])
    runs = ctrl["runs"]
    assert ctrl["order"] == order and set(runs) == set(order)
    ref = runs["native"]
    for pos, mode in enumerate(order):
        run = runs[mode]
        check_run(run, 9, tol, control=True)
        assert run["fft_xyz"] == grid
        info = run["split"]
        selected = check_split(tables, key, variant, "control", info, mode, grid)
        event_rows(tables, "fft-events", [*key, variant, mode, selected], run["events"])
        errors = [""]*4
        if mode != "native":
            errors = check_errors(ref, run, run["errors"], 9, tol)
            groups.setdefault(mode, []).append((ref, run, errors, selected == mode))
        tables["fft-control-rounds"].append([
            *key, variant, pos+1, mode, selected, info["source"], run["first_use_ms"],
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
        _, v19, v20, total = ratios(rows)[:4]
        saved = v19 - v20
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
        peaks, forced = [], {v: {} for v in VARIANTS}
        toggles = {"field": [], "step": []}
        for r, pair in enumerate(data["rounds"]):
            key = [*head, r+1]
            assert pair["order"] == VARIANTS[::1 if r % 2 == 0 else -1]
            assert len(pair["cases"]) == len(SHAPES)
            case = pair["cases"][i]
            assert case["shape_xyz"] == shape
            a, b, e = case["V19"], case["V20"], case["errors"]
            for run in (a, b):
                check_run(run, count, tol)
            errors = check_errors(a, b, e, count, tol)
            peaks.append(errors)

            selected = []
            long_run = r+1 == data["n_rounds"] and i < 4
            film = i == 3 and fp == "SINGLE"
            assert b["film_rk_steps"] == (count+data["warmups"] if film else 0)
            assert b.get("trajectory_hits") == ((256 if film else 0) if long_run else None)
            if i == 3:
                tables["film-rk-steps"].append([*key, b["film_rk_steps"], b.get("trajectory_hits", "")])
            grid = [2*n if n > 1 else n for n in shape]
            check_cache(tables, key, a, b, data["rounds"][0]["cases"][i])
            for variant, run in zip(VARIANTS, (a, b)):
                assert run["fft_xyz"] == grid and run["tuning"] is None
                first, second = run["split"], run["second_split"]
                selected.append(check_split(tables, key, variant, "first", first, "auto", grid))
                check_split(tables, key, variant, "second", second, "auto", grid)
                if variant == "V20" and (i == 2 or film):
                    check_toggle(tables, key, run, toggles, tol, film)
                assert ("fft8" in run) == (variant == "V20" and i == 2)
                assert ("film_rk" in run) == (variant == "V20" and film)
                if i < 3 or (variant == "V20" and shape[2] != 1):
                    control_round(tables, key, variant, run, forced[variant], tol)
                else:
                    assert "control" not in run
                if long_run:
                    info = run["trajectory_split"]
                    check_split(tables, key, variant, "trajectory", info, "auto", grid)
                    assert info["source"] == "memory"
                    same_decision(first, info)
                else:
                    assert "trajectory_split" not in run
            if long_run:
                rows = e["trajectory"]
                assert [t["step"] for t in rows] == [0, 1, 8, 32, 64, 128, 256]
                peak = max(abs(t["v19_J"]) for t in rows)
                assert finite(peak) and peak > 0
                for t in rows:
                    assert math.isclose(t["time_s"], t["step"]*data["dt_s"], rel_tol=tol)
                    assert t["relative_energy"] == abs(t["v19_J"]-t["v20_J"])/peak
                    assert all(nonnegative(t[k]) and t[k] <= tol
                               for k in ("relative_energy", "abs_m", "norm"))
                    tables["fft-trajectory"].append(
                        [*head, *(t[k] for k in COLS["fft-trajectory"].split())])
            else:
                assert "trajectory" not in e
            for variant, run in zip(VARIANTS, (a, b)):
                check_plans(run["plan"])
                for field, state in (("split", "first"), ("second_split", "second")):
                    info, plan = run[field], run["plan"][state]
                    if info["shared_workspace"]:
                        assert plan["explicit_live"] and info["inner_workspace_bytes"] <= plan["workspace_bytes"]
                if run["second_split"]["reused"]:
                    assert run["plan"]["second"]["hits"] > run["plan"]["first"]["hits"]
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
                *key, pair["order"][0], *a["fft_xyz"], *b["fft_xyz"], *sources, *selected,
                *(run[k] for k in ("init_ms", "first_field_ms", "first_use_ms",
                                   "second_first_use_ms") for run in (a, b)),
                *(median(run["us"][k]) for k in ("step", "field") for run in (a, b)),
                *(run[k] for k in ("second_abs_T", "revisit_abs_T") for run in (a, b)), *errors])

        for label, times in groups.items():
            tables["fft-summary"].append([*head, label, *ratios(times), *map(max, zip(*peaks))])
        for variant in VARIANTS:
            controls(tables, [*head, variant], forced[variant])
        sensitivity(tables, head, groups)
        if i == 2 or film:
            name = "film-rk-summary" if film else "fft8-summary"
            for kind, runs in toggles.items():
                errors = list(map(max, zip(*(v[2] for v in runs))))
                pairs = [(a, b) for a, b, e in runs]
                tables[name].append([*head, kind, *ratios(pairs), *errors])
    check_recheck(tables, data, tol)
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
    print("Verified", len(files), "V19/V20 comparisons")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main()
