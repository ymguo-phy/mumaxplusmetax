"""Estimate eight-layer decision costs from matched forced-layout timings.

Each cold process has an independent choice and a pair of forced controls.
Use only rounds selecting fused, with equal weight for each process. The
retrospective minimum uses the faster layout in each round and is optimistic.
Percent excess = 100 * (sum of chosen round medians / sum of minima - 1).
This is a diagnostic estimate, not a second timed execution of the policy.
"""
import argparse
import csv
import io
import math
from pathlib import Path


def estimate(root):
    with (root/"cold-rounds.csv").open(encoding="utf8", newline="") as f:
        groups = {}
        for row in csv.DictReader(f):
            if row["grid"] == "C":
                key = tuple(row[k] for k in ("revision", "backend", "precision", "x", "y", "z"))
                groups.setdefault(key, []).append(row)
    assert groups
    buf = io.StringIO(newline="")
    out = csv.writer(buf, lineterminator="\n")
    out.writerow(("revision backend precision x y z workload rounds wins ten_round_probes "
                  "best_sum_us chosen_sum_us legacy_sum_us compact_sum_us "
                  "chosen_cost_percent legacy_cost_percent compact_cost_percent").split())
    for key, runs in sorted(groups.items()):
        assert [int(r["round"]) for r in runs] == list(range(1, 7))
        assert tuple(map(int, key[3:])) == (128, 64, 8)
        assert all(int(r["fft8_rounds"]) in (6, 10) for r in runs)
        selected = [r for r in runs if r["selected"] == "fused"]
        extra = sum(int(r["fft8_rounds"]) == 10 for r in runs)
        for task in ("step", "field"):
            times = []
            wins = 0
            for r in selected:
                a, b = (float(r[k+"_"+task+"_us"]) for k in ("legacy", "auto"))
                assert all(math.isfinite(v) and v > 0 for v in (a, b))
                assert r["fft8"] in ("legacy", "auto")
                choice = b if r["fft8"] == "auto" else a
                times.append((min(a, b), choice, a, b))
                wins += choice < max(a, b)
            values = [""]*7
            if times:
                best, *options = map(math.fsum, zip(*times))
                assert all(x >= best for x in options)
                values = [best, *options, *(100*(x/best-1) for x in options)]
            out.writerow([*key, task, len(times), wins, extra, *values])
    return buf.getvalue().encode()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    expected = estimate(args.root)
    path = args.root/"layout-cost.csv"
    if args.write:
        path.write_bytes(expected)
    assert expected == path.read_bytes()
    print(path.name, len(expected.splitlines())-1, "rows")
