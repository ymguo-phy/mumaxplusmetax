"""Paired-round sensitivity and cold-start cost for the V16 benchmarks.

All costs are in microseconds unless the column name specifies another unit.
An empty step estimate means no positive steady-state saving was measured.
"""
import argparse
from collections import defaultdict
import csv
import io
from math import ceil, isclose
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
KEY = "revision backend precision x y z".split()


def groups(name):
    values = defaultdict(list)
    with (ROOT / ("fft-" + name + ".csv")).open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            values[tuple(row[k] for k in KEY)].append(row)
    return values


def paired(rows, label, indices):
    a, b = [median(float(r[version+"_"+label+"_us"]) for r in rows
                   if int(r["round"]) in indices) for version in ("v15", "v16")]
    return a / b


def steps(cost, saving):
    if saving <= 0:
        return ""
    return max(0, ceil(cost / saving))


def main(write):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    batches = groups("steps")
    timings = groups("summary")
    rounds = groups("rounds")
    assert batches and batches.keys() == timings.keys() == rounds.keys()
    sink = io.StringIO(newline="")
    out = csv.writer(sink, lineterminator="\n")
    out.writerow(KEY + ("workload speedup v15_first v16_first drop_min drop_max "
                        "cold_delta_us warm_delta_us saving_us cold_calls warm_calls "
                        "drop_1 drop_2 drop_3 drop_4 drop_5 drop_6").split())
    all_rounds = set(range(1, 7))
    for key in sorted(batches):
        sample, r = batches[key], rounds[key]
        assert len(sample) == 66 and [int(t["round"]) for t in r] == list(range(1, 7))
        assert [a["first_variant"] for a in r] == ["V15", "V16"] * 3
        # The cold penalty uses the very first V15 and V16 measurements.
        # Subsequent starts are compared by medians across the five fresh
        # processes for each version, using the same disk directory for V16.
        cold = 1000*(float(r[0]["v16_first_use_ms"]) - float(r[0]["v15_first_use_ms"]))
        warm = 1000*(median(float(t["v16_first_use_ms"]) for t in r[1:]) -
                     median(float(t["v15_first_use_ms"]) for t in r[1:]))
        for label in ("step", "field"):
            total = paired(sample, label, all_rounds)
            row, = [t for t in timings[key] if t["workload"] == label]
            assert isclose(total, float(row["speedup"]), rel_tol=1e-12)
            saving = float(row["v15_us"]) - float(row["v16_us"])
            drops = [paired(sample, label, all_rounds - {i}) for i in range(1, 7)]
            out.writerow([*key, label, total, paired(sample, label, {1, 3, 5}),
                          paired(sample, label, {2, 4, 6}), min(drops), max(drops),
                          cold, warm, saving, steps(cold, saving), steps(warm, saving), *drops])
    path = ROOT / "fft-sensitivity.csv"
    body = sink.getvalue().encode("utf8")
    if write:
        path.write_bytes(body)
    assert path.read_bytes() == body, path
    print("Verified sensitivity and startup cost of", 2*len(batches), "comparisons")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    main(parser.parse_args().write)
