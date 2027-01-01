"""Compare forced native, tiled and fused V20 operators on matching rounds.

Run with --root DIR --write to generate operator-pairs.csv. Omit --write
to check it byte for byte. Inputs are the same as for the adjacent audit.py.
Only rounds where all three requests were honored contribute. Empty r1..r6
cells preserve gaps. Samples are counted per mode. Each speedup is the tiled
median divided by the fused median over the indicated set of rounds. Values
above one favor fusion. Order groups use the relative positions of tiled and
fused within each round. The drop range omits one complete valid round at a
time. It measures sensitivity to individual rounds, not sampling uncertainty.

For events, sum stages of the same invocation before pooling. event_total
includes all five stages. event_inner combines forward, tensor and inverse
because fusion moves work across stage boundaries. Both are instrumented
timings, distinct from the uninstrumented field and step measurements.
"""
import argparse
import csv
import io
import json
from pathlib import Path
import re
import runpy
from statistics import median


HERE = Path(__file__).resolve().parent
AUDIT = runpy.run_path(str(HERE / "audit.py"))
MODES = ("native", "tiled", "fused")
STAGES = AUDIT["STAGES"].split()
COLUMNS = (
    "revision backend precision x y z workload valid_rounds samples_per_round samples "
    "native_us tiled_us fused_us native_over_tiled native_over_fused speedup "
    "rounds_faster r1 r2 r3 r4 r5 r6 tiled_first_rounds fused_first_rounds "
    "tiled_first fused_first drop_min drop_max"
).split()


def samples(run, workload):
    if workload in ("field", "step"):
        return run["us"][workload]
    stages = STAGES if workload == "event_total" else STAGES[1:-1]
    return [sum(parts) for parts in zip(*(run["events"][k] for k in stages))]


def ratio(a, b):
    # A zero-duration event at timer resolution has no useful speedup.
    return a / b if a and b else ""


def summarize(controls, workload, n):
    accepted = []
    by_round = [""] * len(controls)
    for i, ctrl in enumerate(controls):
        runs = ctrl["runs"]
        if any(runs[m]["split"]["selected"] != m or
               runs[m]["split"]["source"] != "forced" for m in MODES):
            continue
        order = ctrl["order"]
        first = order.index("tiled") < order.index("fused")
        values = {m: samples(runs[m], workload) for m in MODES}
        assert all(len(v) == n for v in values.values())
        by_round[i] = ratio(median(values["tiled"]), median(values["fused"]))
        accepted.append((first, values))

    def pooled(rows, mode):
        return median(t for _, v in rows for t in v[mode]) if rows else ""

    def speedup(rows):
        return ratio(pooled(rows, "tiled"), pooled(rows, "fused"))

    native, tiled, fused = (pooled(accepted, m) for m in MODES)
    wins = sum(x > 1 for x in by_round if x != "")
    earlier = [row for row in accepted if row[0]]
    later = [row for row in accepted if not row[0]]
    drops = [speedup(accepted[:i] + accepted[i+1:]) for i in range(len(accepted))]
    drops = [t for t in drops if t != ""]
    return [workload, len(accepted), n, n * len(accepted), native, tiled, fused,
            ratio(native, tiled), ratio(native, fused), ratio(tiled, fused),
            wins, *by_round, len(earlier), len(later), speedup(earlier), speedup(later),
            min(drops, default=""), max(drops, default="")]


def rows(data):
    AUDIT["validate"](data)
    assert data["n_rounds"] == 6 and data["repeats"] == 11
    for i, shape in enumerate(AUDIT["SHAPES"]):
        if shape[2] == 1:
            continue  # No three-way fused FFT control for the film.
        controls = [r["cases"][i]["V20"]["control"] for r in data["rounds"]]
        for work in ("field", "step", "event_total", "event_inner"):
            count = data["event_count" if work.startswith("event_") else "control_repeats"]
            yield [*shape, *summarize(controls, work, count)]


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    root = args.root
    revision = (root / "revision.txt").read_text().strip()
    assert re.fullmatch("[0-9a-f]{40}", revision)
    buf = io.StringIO(newline="")
    out = csv.writer(buf, lineterminator="\n")
    out.writerow(COLUMNS)
    devices, seen = {}, set()
    count = 0
    for path in sorted(root.glob("*-fft-*.json")):
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        key = (data["backend"], data["precision"])
        assert key not in seen and data["device"] == devices.setdefault(key[0], data["device"])
        seen.add(key)
        for values in rows(data):
            row = [revision, *key, *values]
            assert len(row) == len(COLUMNS)
            out.writerow(row)
            count += 1
    assert seen, "Missing *-fft-*.json"
    path = root / "operator-pairs.csv"
    expected = buf.getvalue().encode()
    if args.write:
        path.write_bytes(expected)
    assert path.read_bytes() == expected, f"Stale {path.name}"
    print(path.name, count, "rows")


if __name__ == "__main__":
    main()
