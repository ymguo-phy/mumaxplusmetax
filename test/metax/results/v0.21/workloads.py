"""Recompute cold and warm first-use costs, and estimate fixed-step job time.

Use the median synchronized step time in each round. To estimate a run of
N steps, add the first field use, the cost of the two-step warmup above two
steady steps (clamped at zero), and N steady steps. The warmup residual
includes first-step tuning, startup overhead and noise. ''steady'' omits
the residual. Both estimates exclude process startup, output and rejected
steps. ''warm'' uses rounds 2 to 6, while ''cold'' only uses round 1.
''tune_ms'' is measured inside the warmup and must not be added again.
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
    header = "cold_v20_ms cold_v21_ms cold_delta_ms warm_v20_ms warm_v21_ms warm_speedup warm_wins validation_ms original_probe_ms"
    steps = (1, 10, 50, 256)
    setup_cols = ("cold_v20_setup_ms cold_v21_setup_ms warm_v20_setup_ms warm_v21_setup_ms "
                  "cold_tune_ms warm_tune_ms").split()
    estimates = [f"{prefix}_{n}_speedup" for prefix in ("estimate", "steady", "cold") for n in steps]
    writer.writerow(keys + header.split() + setup_cols + estimates)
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
    routes = {}
    with (root / "step-route.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            k = tuple(row[x] for x in keys)
            assert int(row["round"]) == len(routes.setdefault(k, [])) + 1
            routes[k].append(row)
    assert data and data.keys() == cache.keys() == routes.keys()
    for k, runs in data.items():
        assert len(runs) == len(cache[k]) == len(routes[k]) == 6
        assert cache[k][0]["source"] == "probe"
        assert all(r["source"] == "disk" for r in cache[k][1:])
        for a, b, route in zip(runs, cache[k], routes[k]):
            assert b["v20_source"] == ("probe" if b["round"] == "1" else "disk")
            for v in ("v20", "v21"):
                assert a[v+"_first_use_ms"] == b[v+"_first_use_ms"]
                for field in ("_setup_ms", "_warmup_ms", "_step_us", "_field_after_step_us"):
                    assert a[v+field] == route[v+field]
                t = float(a[v+"_step_us"])
                w = float(a[v+"_warmup_ms"])
                assert float(a[v+"_setup_ms"]) == max(0, w - 2*t/1000)
        first = [float(runs[0][v+"_first_use_ms"]) for v in ("v20", "v21")]
        warm = runs[1:]

        def cost(v, count, which="estimate"):
            def estimate(row):
                extra = float(row[v+"_setup_ms"]) if count and which != "steady" else 0
                return float(row[v+"_first_use_ms"]) + extra + count*float(row[v+"_step_us"])/1000
            return median(estimate(r) for r in (runs[:1] if which == "cold" else warm))

        wins = sum(float(r["v20_first_use_ms"]) > float(r["v21_first_use_ms"]) for r in warm)
        a, b = cost("v20", 0), cost("v21", 0)
        writer.writerow([*k, *first, first[1]-first[0], a, b, a/b, wins,
                         median(float(r["validation_ms"]) for r in cache[k][1:]),
                         cache[k][0]["probe_ms"],
                         *(median(float(r[v+"_setup_ms"]) for r in group)
                           for group in (runs[:1], warm) for v in ("v20", "v21")),
                         float(routes[k][0]["tune_ms"]), median(float(r["tune_ms"]) for r in routes[k][1:]),
                         *(cost("v20", n, which)/cost("v21", n, which)
                           for which in ("estimate", "steady", "cold") for n in steps)])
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
