"""Recompute the matched FP32 eight-layer V19/V20/V21 cold comparisons.

Run with --root DIR --write to generate CSV, omit --write to replay.
Inputs are revision.txt (or --revision) and {cuda,metax}-eight.json.
All 18 processes per device start cold. Speedup is the pooled median
of base / candidate, reduction_pct is 100*(1-candidate/base). Wins are
strict paired median improvements. The two launch-order groups each
have three complete rounds. "auto" within a layout means compact.
"""
import argparse
import csv
import io
from itertools import combinations
import json
from pathlib import Path
import re
import runpy
from statistics import median


HERE = Path(__file__).resolve().parent
BENCH = runpy.run_path(str(HERE.parents[1]/"compare_eight21.py"))
PREFIX = "revision backend precision x y z workload base candidate "
HEADERS = {
    "eight-summary": "samples base_us candidate_us speedup reduction_pct wins "
                     "base_first_speedup candidate_first_speedup drop_min drop_max "
                     "base_choices candidate_choices r1 r2 r3 r4 r5 r6 "
                     "max_abs_T max_abs_m max_norm_error max_relative_energy",
    "eight-rounds": "round order base_first base_choice candidate_choice base_us candidate_us "
                    "speedup reduction_pct win base_first_use_ms candidate_first_use_ms "
                    "base_warmup_ms candidate_warmup_ms candidate_tune_ms "
                    "max_abs_T max_abs_m max_norm_error relative_energy",
}


def choice(run, work):
    split = run["split"]
    if split["selected"] != "fused":
        return split["selected"]
    if work == "step" and "warm" in run:
        return run["warm"]["selected"]
    return "1-"+split["fft8"]


def compare(data, x, y, work, out):
    rounds = data["rounds"]
    key = [data["backend"], data["precision"], *data["shape_xyz"], work, x, y]
    sample = work+"_us"

    def pooled(v, subset):
        return median(t for i in subset for t in rounds[i]["models"][v][sample])

    def ratio(subset):
        return pooled(x, subset)/pooled(y, subset)

    first, second, speeds, errors = [], [], [], []
    for i, row in enumerate(rounds):
        a, b = row["models"][x], row["models"][y]
        ta, tb = median(a[sample]), median(b[sample])
        err = row["errors"][x+"-"+y]
        peaks = [err["max_abs_T"], max(err["abs_m"]), max(err["norm"]), err["relative_energy"]]
        errors.append(peaks)
        earlier = row["order"].index(x) < row["order"].index(y)
        (first if earlier else second).append(i)
        speeds.append(ta/tb)
        tune = b["warm"]["tune_ms"] if "warm" in b else ""
        out["eight-rounds"].append([*key, i+1, "/".join(row["order"]), int(earlier),
                                    choice(a, work), choice(b, work), ta, tb, ta/tb,
                                    100*(1-tb/ta), int(tb < ta), a["first_use_ms"],
                                    b["first_use_ms"], a["warmup_ms"], b["warmup_ms"], tune, *peaks])
    assert len(first) == len(second) == 3
    all_rounds = range(len(rounds))
    drop = [ratio([j for j in all_rounds if j != i]) for i in all_rounds]
    a, b = pooled(x, all_rounds), pooled(y, all_rounds)
    routes = ["/".join(choice(r["models"][v], work) for r in rounds) for v in (x, y)]
    out["eight-summary"].append([*key, len(rounds)*data["samples"], a, b, a/b, 100*(1-b/a),
                                 sum(s > 1 for s in speeds), ratio(first), ratio(second),
                                 min(drop), max(drop), *routes, *speeds, *map(max, zip(*errors))])


def tables(root):
    paths = sorted(root.glob("*-eight.json"))
    assert paths, "No *-eight.json"
    out = {name: [] for name in HEADERS}
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        assert BENCH["validate"](data) == 6
        assert path.name == data["backend"].lower()+"-eight.json"
        for x, y in combinations(BENCH["VERSIONS"], 2):
            for work in ("step", "field"):
                compare(data, x, y, work, out)
    return out


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--revision")
    args = parser.parse_args()
    rev = args.revision or (args.root/"revision.txt").read_text().strip()
    assert re.fullmatch("[0-9a-f]{40}", rev)
    for name, rows in tables(args.root).items():
        buf = io.StringIO(newline="")
        writer = csv.writer(buf, lineterminator="\n")
        header = (PREFIX+HEADERS[name]).split()
        writer.writerow(header)
        for row in rows:
            assert len(row)+1 == len(header)
            writer.writerow([rev, *row])
        path = args.root/(name+".csv")
        expected = buf.getvalue().encode()
        if args.write:
            path.write_bytes(expected)
        assert path.read_bytes() == expected, path
        print(path.name, len(rows), "rows")
