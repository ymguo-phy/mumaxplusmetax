"""Recompute V21 plane controls with Python 3.10+, no GPU.

Run with --root DIR --write once, then omit --write for byte checks.
Read revision.txt and {cuda,metax}-planes.json. Either backend may be
replayed alone. Reference = forced 1-legacy for eight layers, 1-none
otherwise. Control labels are chunk count and layout (auto = compact).
Speedup and reduction_pct use pooled medians. r1..r6 use per-round
medians in microseconds. wins count strictly faster rounds.

Defaults run before controls. The selected policy cost is estimated from
its forced control, comparing the sum of its round medians with the sum
of the fastest control median per round. This retrospective denominator
is optimistic. Non-fused defaults have no matching forced policy. Tied
winners contribute to costs but are excluded from comparable_rounds.
Field decisions precede step tuning and use the original single batch.
"""
import argparse
import csv
import io
import json
import math
from pathlib import Path
import re
import runpy
from statistics import median


HERE = Path(__file__).resolve().parent
BENCH = runpy.run_path(str(HERE.parents[1]/"compare_planes21.py"))
PREFIX = "revision backend precision x y z workload "
COLUMNS = {
    "planes-summary": "mode samples median_us baseline_us speedup reduction_pct wins "
                      "selected_rounds fastest_rounds r1_us r2_us r3_us r4_us r5_us r6_us",
    "planes-rounds": "round position order selected fastest baseline_us default_us "
                     "chosen_us best_us loss_pct first_use_ms warmup_ms tune_ms max_abs_T "
                     "max_abs_m max_norm_error max_relative_energy",
    "planes-selection": "fused_rounds comparable_rounds matched_rounds chosen_cost_pct "
                        "baseline_cost_pct default_us baseline_us speedup reduction_pct "
                        "wins first_use_ms warmup_ms tune_ms",
}


def penalty(a, b):
    return 100*(a/b-1)


def pooled(rows, mode, work):
    return median(t for row in rows for t in row["runs"][mode]["us"][work])


def selected(run, work):
    if run["split"]["selected"] != "fused":
        return run["split"]["selected"]
    if work == "field":
        return "1-"+run["split"]["fft8"]
    return run["warm"]["selected"]


def timing(run):
    return [run["first_use_ms"], run["warmup_ms"], run["warm"]["tune_ms"]]


def summarize(rows, key, out):
    work = key[-1]
    forced = BENCH["modes"](key[-2])
    defaults = [row["runs"]["default"] for row in rows]
    choices = [selected(r, work) for r in defaults]
    times = {mode: [median(r["runs"][mode]["us"][work]) for r in rows]
             for mode in (*forced, "default")}
    baseline = times[forced[0]]
    best = [min(times[m][i] for m in forced) for i in range(len(rows))]
    base_us = pooled(rows, forced[0], work)
    auto_us = pooled(rows, "default", work)
    for mode, samples in times.items():
        value = pooled(rows, mode, work)
        wins = sum(t < b for t, b in zip(samples, baseline))
        counts = [choices.count(mode), sum(t == b for t, b in zip(samples, best))]
        out["planes-summary"].append([*key, mode, len(rows)*BENCH["REPEATS"], value,
                                      base_us, base_us/value, -penalty(value, base_us), wins,
                                      *(counts if mode != "default" else ["", ""]), *samples])

    comparable = matches = 0
    costs = []
    for i, (row, choice) in enumerate(zip(rows, choices)):
        winners = [m for m in forced if times[m][i] == best[i]]
        value = loss = ""
        if choice in forced:
            value = times[choice][i]
            loss = penalty(value, best[i])
            costs.append((value, baseline[i], best[i]))
            if len(winners) == 1:
                comparable += 1
                matches += choice == winners[0]
        errors = [row["runs"][m]["errors"] for m in forced]
        peaks = [max(e[k] for e in errors for k in ("max_abs_T", "warm_abs_T", "end_abs_T")),
                 max(max(e["abs_m"]) for e in errors), max(max(e["norm"]) for e in errors),
                 max(e["relative_energy"] for e in errors)]
        out["planes-rounds"].append([*key, row["turn"], row["position"], "/".join(row["order"]),
                                     choice, "/".join(winners), baseline[i], times["default"][i],
                                     value, best[i], loss, *timing(defaults[i]), *peaks])
    chosen_cost = base_cost = ""
    if costs:
        a, b, c = map(math.fsum, zip(*costs))
        chosen_cost, base_cost = penalty(a, c), penalty(b, c)
    wins = sum(a < b for a, b in zip(times["default"], baseline))
    out["planes-selection"].append([*key, len(costs), comparable, matches, chosen_cost,
                                    base_cost, auto_us, base_us, base_us/auto_us,
                                    -penalty(auto_us, base_us), wins,
                                    *map(median, zip(*map(timing, defaults)))])


def tables(root):
    out = {k: [] for k in COLUMNS}
    paths = sorted(root.glob("*-planes.json"))
    assert paths
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        assert BENCH["validate"](data) == 36
        assert path.name == data["backend"].lower()+"-planes.json"
        for fp in BENCH["PRECISIONS"]:
            for shape in BENCH["SHAPES"]:
                rows = [r for r in data["records"] if r["precision"] == fp
                        and tuple(r["shape_xyz"]) == shape]
                assert [r["turn"] for r in rows] == list(range(1, 7))
                for work in ("step", "field"):
                    summarize(rows, [data["backend"], fp, *shape, work], out)
    return out


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    revision = (args.root/"revision.txt").read_text().strip()
    assert re.fullmatch("[0-9a-f]{40}", revision)
    for name, rows in tables(args.root).items():
        buf = io.StringIO(newline="")
        writer = csv.writer(buf, lineterminator="\n")
        columns = (PREFIX+COLUMNS[name]).split()
        writer.writerow(columns)
        for row in rows:
            assert len(row)+1 == len(columns)
            writer.writerow([revision, *row])
        path = args.root/(name+".csv")
        expected = buf.getvalue().encode()
        if args.write:
            path.write_bytes(expected)
        assert expected == path.read_bytes(), path
        print(path.name, len(rows), "rows")


if __name__ == "__main__":
    main()
