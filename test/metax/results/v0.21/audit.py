"""Recompute paired V20/V21, field and step selection, cache and numerical checks offline.

Both variants start cold. Later workers must reload the original
decision, including historical probe times. Only validation_ms describes
the new validation, never add a recalled probe_ms to wall-clock totals.
Step route trials from warm processes are checked against the corresponding
cold decision. The candidate table contains only new measurements.
First-use ends at the first field evaluation, before the two timed warmups.
Fixed-step amortization uses the nonnegative warmup cost above two steady
steps. This is an estimate, not a synchronized first-step measurement.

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
VARIANTS = ["V20", "V21"]
MODES = ["native", "tiled", "strided", "fused"]
STAGES = "pad_us forward_us tensor_us inverse_us crop_us"
WORK = ("step", "field", "first_use", "second_first_use")
COUNTERS = ("created hits fallbacks live users explicit_live requested_bytes "
            "workspace_bytes spectrum_bytes saved_bytes")
PREFIX = "revision backend precision x y z"
ERRORS = "max_abs_T max_abs_m max_norm_error relative_energy"
RATIOS = "speedup rounds_faster r1 r2 r3 r4 r5 r6"
COLS = {
    "fft-trajectory": "step time_s v20_J v21_J abs_m norm relative_energy",
    "fft-summary": "workload samples v20_us v21_us " + RATIOS + " " + ERRORS,
    "fft-steps": "round sample v20_step_us v21_step_us v20_field_us v21_field_us "
                 "time_s v20_energy_J v21_energy_J abs_m norm_error",
    "fft-rounds": "round first_variant v20_fft_x v20_fft_y v20_fft_z v21_fft_x v21_fft_y "
                  "v21_fft_z v20_grid_source v21_grid_source v20_selected v21_selected "
                  "v20_init_ms v21_init_ms v20_first_field_ms v21_first_field_ms "
                  "v20_first_use_ms v21_first_use_ms v20_second_first_use_ms v21_second_first_use_ms "
                  "v20_step_us v21_step_us v20_field_us v21_field_us v20_second_abs_T "
                  "v21_second_abs_T v20_revisit_abs_T v21_revisit_abs_T v20_warmup_ms v21_warmup_ms "
                  "v20_setup_ms v21_setup_ms v20_field_after_step_us v21_field_after_step_us " + ERRORS,
    "fft-trials": "round variant source candidate fft_x fft_y fft_z us selected",
    "fft-plans": "round variant phase " + COUNTERS,
    "fft-split": "round variant phase requested selected source fft_x fft_y fft_z inner_batch "
                 "outer_batch extra_bytes pool_extra_bytes reused shared_workspace inner_workspace_bytes "
                 "probe_ms native_us tiled_us strided_us fused_us cache_status validation_ms fft8",
    "fft-cache": "round source cache_status selected fft8 probe_ms validation_ms "
                 "second_source v20_first_use_ms v21_first_use_ms delta_ms "
                 "v20_source v20_cache_status v20_selected v20_fft8 v20_probe_ms "
                 "v20_validation_ms v20_second_source legacy_us auto_us fft8_rounds",
    "film-rk-steps": "round sampled_hits trajectory_hits v20_sampled_hits v20_trajectory_hits",
    "step-route": "round first_variant split field_fft8 source cache_status baseline selected "
                  "chunks fft8 inner_batch rounds tune_ms stage_fused max_abs_m v20_warmup_ms v21_warmup_ms "
                  "v20_setup_ms v21_setup_ms v20_field_after_step_us v21_field_after_step_us "
                  "v20_step_us v21_step_us",
    "step-trials": "round candidate chunks fft8 inner_batch baseline selected median_us "
                   "r1_us r2_us r3_us r4_us r5_us r6_us",
    "fft-control": "variant requested workload valid_rounds samples native_us mode_us " + RATIOS + " " + ERRORS,
    "fft-control-rounds": "round variant order requested selected source first_use_ms field_us step_us " + ERRORS,
    "fft-events": "round variant requested selected sample " + STAGES + " total_us",
    "fft-sensitivity": "workload speedup v20_first v21_first drop_min drop_max "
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
    for key in ("init_ms", "first_field_ms", "first_use_ms", "warmup_ms"):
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
        samples = run["field_after_step_us"]
        assert len(samples) == count and all(positive(t) for t in samples)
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
            assert fft8 == "auto"
    else:
        assert fft8 == "none"
    if source == "memory":
        assert validation == 0
    layouts = info["fft8_trials_us"]
    assert type(layouts) is dict and type(info["fft8_rounds"]) is int
    if requested == "auto" and shape[2] == 8:
        assert set(layouts) == {"legacy", "auto"} and all(positive(t) for t in layouts.values())
        assert info["fft8_rounds"] in (6, 10)
        if info["fft8_rounds"] == 6:
            assert min(layouts.values()) < 0.95 * max(layouts.values())
        guard = 0.98 if variant == "V21" and fp == "SINGLE" else 1.0
        best = "auto" if layouts["auto"] < guard * layouts["legacy"] else "legacy"
        assert info["trials_us"]["fused"] == layouts[best]
        if selected == "fused":
            assert fft8 == best
    else:
        assert layouts == {} and info["fft8_rounds"] == 0
    assert info["recheck"] == info["previous_selected"] == info["previous_fft8"] == "none"
    assert info["corrected"] is False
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


def event_rows(tables, name, key, events, count=8):
    assert set(events) == set(STAGES.split())
    for values in events.values():
        assert len(values) == count and all(nonnegative(t) for t in values)
    for j in range(count):
        values = [events[k][j] for k in STAGES.split()]
        tables[name].append([*key, j+1, *values, sum(values)])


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
        assert run["film_rk_steps"] == 0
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

    for kind in ("step", "field"):
        starts = groups["setup" if kind == "step" else "first_use"]
        delta = starts[0][1][0] - starts[0][0][0]
        later = "" if len(starts) == 1 else median(b[0] for a, b in starts[1:]) - median(
            a[0] for a, b in starts[1:])
        rows = groups[kind]
        _, v20, v21, total = ratios(rows)[:4]
        saved = v20 - v21
        drops = [ratio(rows[:i] + rows[i+1:]) for i in range(len(rows))]
        tables["fft-sensitivity"].append([
            *head, kind, total, ratio(rows[::2]), ratio(rows[1::2]), min(drops), max(drops),
            delta, later, saved, calls(delta, saved), calls(later, saved)])


def check_step(info, key, split, tol, warmup_ms):
    fp, layers, rnd = key[1], key[4], key[-1]
    assert info["stage_fused"] is (layers != 1 and split == "fused")
    assert type(info["chunks"]) is int and type(info["inner_batch"]) is int
    assert type(info["rounds"]) is int and type(info["trials_us"]) is dict
    assert nonnegative(info["tune_ms"]) and info["tune_ms"] <= warmup_ms
    assert nonnegative(info["max_abs_m"]) and info["max_abs_m"] <= tol
    if layers == 1 or split != "fused":
        assert info["source"] == "skip" and info["cache_status"] == "off"
        assert info["baseline"] == info["selected"] == info["fft8"] == "none"
        assert info["chunks"] == info["inner_batch"] == info["rounds"] == 0
        assert not info["trials_us"] and info["tune_ms"] == info["max_abs_m"] == 0
        return {}
    expected = ("probe", "saved") if rnd == 1 else ("disk", "hit")
    assert (info["source"], info["cache_status"]) == expected, (key, info)
    assert info["rounds"] == 6
    layout = ("legacy" if fp == "SINGLE" else "auto") if layers == 8 else "none"
    baseline = "1-" + layout
    assert info["baseline"] == baseline
    options = ("legacy", "auto") if layers == 8 else ("none",)
    trials = info["trials_us"]
    assert set(trials) == {f"{n}-{mode}" for n in (1, 3, 6) for mode in options}
    assert all(isinstance(v, list) and len(v) == 6 and all(positive(t) for t in v)
               for v in trials.values())
    initial = trials[baseline]
    ceiling = 0.98 * median(initial)
    qualified = [(median(ts), name) for name, ts in trials.items()
                 if median(ts) < ceiling and sum(x < y for x, y in zip(ts, initial)) >= 4]
    best = min(qualified)[1] if qualified else baseline
    assert info["selected"] == best == f'{info["chunks"]}-{info["fft8"]}'
    assert info["inner_batch"] * info["chunks"] == 3 * layers
    return trials


def step_route(tables, key, first, a, b, initial, tol):
    info = b["step_after"]
    assert b["step_final"] == info and not any(k in a for k in ("step_after", "step_final"))
    split = b["split"]
    trials = check_step(info, key, split["selected"], tol, b["warmup_ms"])
    if info["source"] == "disk":
        for field in ("baseline", "selected", "chunks", "inner_batch", "fft8", "trials_us"):
            assert info[field] == initial["step_after"][field], (key, field)
    if info["source"] == "probe":
        for name, times in sorted(trials.items()):
            chunks, mode = name.split("-")
            tables["step-trials"].append([
                *key, name, int(chunks), mode, 3*key[4]//int(chunks), int(info["baseline"] == name),
                int(info["selected"] == name), median(times), *times])
    warm = [v["warmup_ms"] for v in (a, b)]
    step = [median(v["us"]["step"]) for v in (a, b)]
    overhead = [max(0.0, w-2*t/1000) for w, t in zip(warm, step)]
    after = [median(v["field_after_step_us"]) for v in (a, b)]
    tables["step-route"].append([
        *key, first, split["selected"], split["fft8"], info["source"], info["cache_status"],
        info["baseline"], info["selected"], info["chunks"], info["fft8"], info["inner_batch"],
        info["rounds"], info["tune_ms"], int(info["stage_fused"]), info["max_abs_m"], *warm, *overhead, *after, *step])
    return [*warm, *overhead, *after]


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
        setup = []
        peaks, forced = [], {v: {} for v in VARIANTS}
        for r, pair in enumerate(data["rounds"]):
            key = [*head, r+1]
            assert pair["order"] == VARIANTS[::1 if r % 2 == 0 else -1]
            assert len(pair["cases"]) == len(SHAPES)
            case = pair["cases"][i]
            assert case["shape_xyz"] == shape
            a, b, e = case["V20"], case["V21"], case["errors"]
            for run in (a, b):
                check_run(run, count, tol)
            errors = check_errors(a, b, e, count, tol)
            peaks.append(errors)

            selected = []
            long_run = r+1 == data["n_rounds"] and i < 4
            film = i == 3 and fp == "SINGLE"
            for run in (a, b):
                assert run["film_rk_steps"] == (count+data["warmups"] if film else 0)
                assert run.get("trajectory_hits") == ((256 if film else 0) if long_run else None)
            if i == 3:
                tables["film-rk-steps"].append([*key, b["film_rk_steps"], b.get("trajectory_hits", ""),
                                               a["film_rk_steps"], a.get("trajectory_hits", "")])
            grid = [2*n if n > 1 else n for n in shape]
            check_cache(tables, key, a, b, data["rounds"][0]["cases"][i])
            for variant, run in zip(VARIANTS, (a, b)):
                assert run["fft_xyz"] == grid and run["tuning"] is None
                first, second = run["split"], run["second_split"]
                selected.append(check_split(tables, key, variant, "first", first, "auto", grid))
                check_split(tables, key, variant, "second", second, "auto", grid)
                assert "fft8" not in run and "film_rk" not in run
                if i < 3 or (variant == "V21" and shape[2] != 1):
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
                peak = max(abs(t["v20_J"]) for t in rows)
                assert finite(peak) and peak > 0
                for t in rows:
                    assert math.isclose(t["time_s"], t["step"]*data["dt_s"], rel_tol=tol)
                    assert t["relative_energy"] == abs(t["v20_J"]-t["v21_J"])/peak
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
            extra = step_route(tables, key, pair["order"][0], a, b,
                               data["rounds"][0]["cases"][i]["V21"], tol)
            setup.append([[1000*(run["first_use_ms"]+ms)] for run, ms in zip((a, b), extra[2:4])])
            sources = [run["tuning"]["source"] if run["tuning"] else "fixed" for run in (a, b)]
            tables["fft-rounds"].append([
                *key, pair["order"][0], *a["fft_xyz"], *b["fft_xyz"], *sources, *selected,
                *(run[k] for k in ("init_ms", "first_field_ms", "first_use_ms",
                                   "second_first_use_ms") for run in (a, b)),
                *(median(run["us"][k]) for k in ("step", "field") for run in (a, b)),
                *(run[k] for k in ("second_abs_T", "revisit_abs_T") for run in (a, b)), *extra, *errors])

        for label, times in groups.items():
            tables["fft-summary"].append([*head, label, *ratios(times), *map(max, zip(*peaks))])
        for variant in VARIANTS:
            controls(tables, [*head, variant], forced[variant])
        sensitivity(tables, head, dict(groups, setup=setup))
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
    print("Verified", len(files), "V20/V21 comparisons")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main()
