"""Verify CUPTI stage samples and recalculate the per-operation medians."""
import argparse
import csv
import io
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def main(write):
    if not __debug__:
        raise RuntimeError("Assertions required")
    with (ROOT / "volume.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 * 2 * 6 * 2 * 32
    out = io.StringIO(newline="")
    w = csv.writer(out, lineterminator="\n")
    w.writerow("precision x y z operation samples_per_mode off_ns auto_ns speedup rounds_faster".split())
    keys = ("pad_ns", "tensor_ns", "crop_ns")
    for fp in ("SINGLE", "DOUBLE"):
        for shape in ((128, 64, 8), (96, 48, 12)):
            group = [r for r in rows if r["precision"] == fp and
                     tuple(int(r[k]) for k in "xyz") == shape]
            assert all("5070 Ti" in r["device"] for r in group)
            turns = []
            for turn in range(1, 7):
                events = [r for r in group if int(r["turn"]) == turn]
                order = ("off", "auto")[::1 if turn % 2 else -1]
                assert [r["mode"] for r in events] == [m for m in order for _ in range(32)]
                pair = []
                for mode in ("off", "auto"):
                    batch = [r for r in events if r["mode"] == mode]
                    assert [int(r["sample"]) for r in batch] == list(range(1, 33))
                    times = []
                    end = 0
                    for event in batch:
                        start = int(event["start_ns"])
                        durations = [int(event[k]) for k in keys]
                        assert min(durations) > 0 and start >= end
                        end = start + sum(durations)
                        times.append(durations + [sum(durations)])
                    pair.append(times)
                turns.append(pair)
            for j, name in enumerate(("pad", "tensor", "crop", "sum")):
                med = [median(t[j] for p in turns for t in p[i]) for i in (0, 1)]
                wins = sum(median(t[j] for t in a) > median(t[j] for t in b)
                           for a, b in turns)
                w.writerow([fp, *shape, name, 192, *med, round(med[0]/med[1], 8), wins])
    path = ROOT / "summary.csv"
    if write:
        path.write_bytes(out.getvalue().encode())
    assert path.read_bytes() == out.getvalue().encode()
    print("Verified", 3*len(rows), "CUDA kernel activities")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    main(p.parse_args().write)
