"""Reconstruct complete sets of six instrumented DP convolutions.

These are device event intervals from a separate profiling pass. They cannot
be subtracted from the uninstrumented wall clock. Use Python 3.10 or newer.
"""
import argparse
import csv
import io
import math
from collections import defaultdict
from pathlib import Path
from statistics import median


KEYS = "revision backend precision x y z".split()
TIMINGS = "pad_us forward_us tensor_us inverse_us crop_us".split()
COLS = TIMINGS + ["fft_us", "profiled_us", "fft_fraction"]
HERE = Path(__file__).resolve().parent


def vector(stage):
    total = sum(stage)
    fft = stage[1] + stage[3]
    return [*stage, fft, total, fft/total]


def percentile(samples, p):
    rank = (len(samples)-1)*p
    i = math.floor(rank)
    return samples[i]+(rank-i)*(samples[i+1]-samples[i])


def save(root, name, fields, rows, write):
    s = io.StringIO(newline="")
    writer = csv.writer(s, lineterminator="\n")
    writer.writerow(KEYS + fields)
    for row in rows:
        assert len(row) == len(KEYS) + len(fields)
        writer.writerow(row)
    b = s.getvalue().encode("utf8")
    path = root/(name+".csv")
    if write:
        path.write_bytes(b)
    assert path.read_bytes() == b, name


def analyze(root, write):
    revision = (root/"revision.txt").read_text().strip()
    groups = defaultdict(dict)
    for file in ("stages.csv", "film-stages.csv"):
        with (root/file).open(newline="") as f:
            for r in csv.DictReader(f):
                assert r["revision"] == revision
                if r["workload"] != "step":
                    continue
                assert r["mode"] == "llg"
                key = tuple(r[k] for k in KEYS)
                idx = (int(r["round"]), int(r["call"]))
                assert idx not in groups[key]
                v = [float(r[k]) for k in TIMINGS]
                assert all(math.isfinite(t) and t >= 0 for t in v) and min(v[1], v[3]) > 0
                groups[key][idx] = v
    sums, summaries, rhs = [], [], []
    assert groups
    for key, by_call in sorted(groups.items()):
        assert set(by_call) == {(r,c) for r in range(1,7) for c in range(1,19)}
        samples = []
        for r in range(1,7):
            for step in range(3):
                calls = [by_call[r, 6*step+c] for c in range(1,7)]
                summed = vector([sum(t) for t in zip(*calls)])
                samples.append(summed)
                sums.append([*key, r, step+1, *summed])
        cols = [sorted(col) for col in zip(*samples)]
        quantiles = [percentile(cols[j], p) for j in (-2, -1) for p in (.1, .9)]
        summaries.append([*key, len(samples), *map(median, cols), *quantiles])
        for k in range(6):
            rows = [vector(v) for (_, i), v in by_call.items() if (i-1)%6 == k]
            assert len(rows) == 18
            rhs.append([*key, k+1, len(rows), *map(median, zip(*rows))])
    # The median of sums need not equal the sum of the per-stage medians.
    save(root, "phase-steps", ["round", "step"] + COLS, sums, write)
    save(root, "phase-summary", ["samples"] + COLS + [
        "profiled_p10_us", "profiled_p90_us", "fraction_p10", "fraction_p90"], summaries, write)
    save(root, "phase-rhs", ["rhs", "samples"] + COLS, rhs, write)
    print("Verified", len(sums), "instrumented six-evaluation DP steps")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=HERE)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    analyze(args.root, args.write)
