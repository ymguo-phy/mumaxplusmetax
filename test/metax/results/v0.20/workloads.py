"""Recompute cold and warm first-use costs, and estimate fixed-step job time.

These estimates use the median synchronized steady step time in the same
round. No output files, rejected steps, or warm-up iterations are modeled.
"""
import argparse
import csv
import io
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def table(root):
    keys = "revision backend precision x y z".split()
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\n")
    header = "cold_v19_ms cold_v20_ms cold_delta_ms warm_v19_ms warm_v20_ms warm_speedup warm_wins validation_ms original_probe_ms"
    steps = (1, 10, 50, 256)
    writer.writerow(keys + header.split() + [f"estimate_{n}_speedup" for n in steps])
    data = {}
    with (root / "fft-rounds.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            k = tuple(row[x] for x in keys)
            assert int(row["round"]) == len(data.setdefault(k, [])) + 1
            data[k].append(row)
    cache = {}
    with (root / "fft-cache.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            k = tuple(row[x] for x in keys)
            assert int(row["round"]) == len(cache.setdefault(k, [])) + 1
            cache[k].append(row)
    assert data.keys() == cache.keys()
    for k, runs in data.items():
        assert len(runs) == len(cache[k]) == 6
        assert cache[k][0]["source"] == "probe"
        assert all(r["source"] == "disk" for r in cache[k][1:])
        for a, b in zip(runs, cache[k]):
            assert b["v19_source"] == ("probe" if b["round"] == "1" else "disk")
            for v in ("v19", "v20"):
                assert a[v+"_first_use_ms"] == b[v+"_first_use_ms"]
        first = [float(runs[0][v+"_first_use_ms"]) for v in ("v19", "v20")]
        warm = runs[1:]

        def cost(v, count):
            return median(float(r[v+"_first_use_ms"])+count*float(r[v+"_step_us"])/1000
                          for r in warm)

        wins = sum(float(r["v19_first_use_ms"]) > float(r["v20_first_use_ms"]) for r in warm)
        a, b = cost("v19", 0), cost("v20", 0)
        writer.writerow([*k, *first, first[1]-first[0], a, b, a/b, wins,
                         median(float(r["validation_ms"]) for r in cache[k][1:]),
                         cache[k][0]["probe_ms"], *(cost("v19", n)/cost("v20", n) for n in steps)])
    return out.getvalue().encode()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    raw = table(args.root)
    target = args.root / "workloads.csv"
    if args.write:
        target.write_bytes(raw)
    assert raw == target.read_bytes()
    print("Verified first use and modeled fixed-step jobs", len(raw.splitlines())-1)
