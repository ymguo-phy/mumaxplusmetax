"""Audit and summarize V20 cold starts and the FP32 film baseline.

Place revision.txt and {cuda,metax}-{cold,film}.json in a directory (a
single backend is fine). Run with --root DIR --write to generate the tables,
then omit --write for a byte-for-byte replay. Only the Python standard
library and the adjacent version's compare_cold20.py are needed.

A film speedup is the pooled median of base divided by that of candidate.
base_first and candidate_first restrict this ratio to the three rounds in
each relative order. Both error series use V18 as the reference even in
the V19/V20 timing comparison. The hit count includes two warm-up steps
per round. Route columns list the six decisions in permutation order.

In the cold tables default_us describes a fresh process after warm-up.
legacy_us and auto_us are separate forced-fusion controls on grid C.
Their speedup is legacy/auto. matched_rounds counts actual fused selections
whose layout produced the lower control median for the specified workload.
Ties and non-fused selections are excluded from comparable_rounds. Probe
timings describe internal candidates, not complete field or step calls.
"""
import argparse
import csv
import io
from itertools import combinations, permutations
import json
import math
from pathlib import Path
import re
import runpy
from statistics import median


HERE = Path(__file__).resolve().parent
COLD = runpy.run_path(str(HERE.parents[1] / "compare_cold20.py"))
FILMS = ([512, 256, 1], [513, 257, 1])
VERSIONS = ("V18", "V19", "V20")
MODES = ("native", "tiled", "strided", "fused")
LAYOUTS = ("legacy", "auto")
WORK = ("step", "field")
TOL = 2e-5
N = 11
PREFIX = "revision backend precision x y z "
HEADERS = {
    "film-baseline": "workload base candidate samples base_us candidate_us speedup "
                     "rounds_faster r1 r2 r3 r4 r5 r6 base_first candidate_first "
                     "base_routes candidate_routes v20_fused_steps "
                     "max_abs_T_vs_v18 max_abs_m_vs_v18 max_norm_error relative_energy_vs_v18",
    "cold-rounds": "grid round position selected fft8 probe_ms first_use_ms "
                   "probe_native_us probe_tiled_us probe_strided_us probe_fused_us "
                   "probe_legacy_us probe_auto_us fft8_rounds default_step_us default_field_us "
                   "first_policy legacy_step_us auto_step_us step_winner "
                   "legacy_field_us auto_field_us field_winner",
    "cold-summary": "grid workload samples default_us min_round_us max_round_us "
                    "native_rounds tiled_rounds strided_rounds fused_rounds "
                    "legacy_selected auto_selected probe_ms first_use_ms "
                    "legacy_us auto_us speedup auto_faster legacy_first auto_first "
                    "comparable_rounds matched_rounds",
}


def finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def check_samples(run, shape, reference, device):
    assert run["device"] == device and run["shape"] == shape
    assert run["selected"] in ("native", "strided", "tiled")
    for key in ("step_us", "field_us", "time_s", "energy_J"):
        values = run[key]
        assert len(values) == N and all(finite(x) for x in values)
        if key.endswith("_us"):
            assert min(values) > 0
    assert all(math.isclose(t, (3+i)*1e-14, rel_tol=TOL)
               for i, t in enumerate(run["time_s"]))
    if run is reference:
        assert "errors" not in run
        return
    assert run["time_s"] == reference["time_s"]
    err = run["errors"]
    assert finite(err["max_abs_T"]) and finite(err["scaled"])
    assert 0 <= err["scaled"] <= min(TOL, err["max_abs_T"])
    for key in ("abs_m", "norm"):
        assert len(err[key]) == N and all(finite(x) and 0 <= x <= TOL for x in err[key])
    peak = max(map(abs, reference["energy_J"]))
    delta = max(abs(a-b) for a, b in zip(reference["energy_J"], run["energy_J"]))
    assert finite(err["relative_energy"]) and peak > 0 and err["relative_energy"] == delta/peak <= TOL


def validate_film(data, device):
    assert data["backend"] in ("CUDA", "METAX") and device
    if data["backend"] == "METAX":
        assert "C550" in device
    assert data["samples"] == N and len(data["rounds"]) == 6
    for turn, order in zip(data["rounds"], permutations(VERSIONS)):
        assert turn["order"] == list(order)
        records = turn["models"]
        assert set(records) == set(VERSIONS)
        for version in VERSIONS:
            assert len(records[version]) == len(FILMS)
            for i, shape in enumerate(FILMS):
                run = records[version][i]
                check_samples(run, shape, records["V18"][i], device)
                if version == "V20":
                    assert run["fused_steps"] in ((0, N+2) if i else (N+2,))
                else:
                    assert "fused_steps" not in run


def pooled(vectors):
    return median(t for samples in vectors for t in samples)


def paired(a, b, order):
    """Pooled medians, pooled ratio, wins, per-round and order-specific ratios."""
    def subset(first):
        def measure(vectors):
            return pooled(v for v, earlier in zip(vectors, order) if earlier == first)
        return measure(a) / measure(b)
    assert len(a) == len(b) == len(order) == 6 and sum(order) == 3
    ma, mb = pooled(a), pooled(b)
    ratios = [median(x)/median(y) for x, y in zip(a, b)]
    return ma, mb, ma/mb, sum(r > 1 for r in ratios), ratios, subset(True), subset(False)


def film_rows(data):
    for i, shape in enumerate(FILMS):
        runs = {v: [row["models"][v][i] for row in data["rounds"]] for v in VERSIONS}
        routes = {v: "/".join(run["selected"] for run in series) for v, series in runs.items()}
        hits = sum(run["fused_steps"] for run in runs["V20"])
        for base, candidate in combinations(VERSIONS, 2):
            orders = [row["order"] for row in data["rounds"]]
            order = [o.index(base) < o.index(candidate) for o in orders]
            errors = [run["errors"] for v in (base, candidate) if v != "V18" for run in runs[v]]
            peaks = [max(e["max_abs_T"] for e in errors), max(max(e["abs_m"]) for e in errors),
                     max(max(e["norm"]) for e in errors), max(e["relative_energy"] for e in errors)]
            for work in WORK:
                a, b = ([run[work+"_us"] for run in runs[v]] for v in (base, candidate))
                ma, mb, ratio, wins, rounds, earlier, later = paired(a, b, order)
                yield ["SINGLE", *shape, work, base, candidate, len(a)*N, ma, mb, ratio, wins,
                       *rounds, earlier, later, routes[base], routes[candidate], hits, *peaks]


def controls(run, work):
    policies = run["controls"]["runs"]
    return [policies[k]["us"][work] for k in LAYOUTS]


def winner(legacy, auto):
    a, b = median(legacy), median(auto)
    return "tie" if a == b else "legacy" if a < b else "auto"


def cold_rounds(data):
    for r in data["records"]:
        s = r["split"]
        detail = [""] * 7
        if r["grid"] == "C":
            detail = [r["controls"]["order"][0]]
            for work in WORK:
                a, b = controls(r, work)
                detail.extend([median(a), median(b), winner(a, b)])
        yield [r["precision"], *r["shape_xyz"], r["grid"], r["turn"], r["position"],
               s["selected"], s["fft8"], s["probe_ms"], r["first_use_ms"],
               *(s["trials_us"][mode] for mode in MODES),
               *(s["fft8_trials_us"].get(k, "") for k in LAYOUTS), s["fft8_rounds"],
               *(median(r["us"][work]) for work in WORK), *detail]


def layout_stats(rows, work):
    samples = [controls(r, work) for r in rows]
    a, b = zip(*samples)
    order = [r["controls"]["order"][0] == "legacy" for r in rows]
    ma, mb, ratio, wins, _, earlier, later = paired(a, b, order)
    comparisons = [(r["split"]["fft8"], winner(*pair)) for r, pair in zip(rows, samples)]
    compared = [(s, w) for s, w in comparisons if s in LAYOUTS and w != "tie"]
    return [ma, mb, ratio, wins, earlier, later, len(compared), sum(s == w for s, w in compared)]


def cold_summary(data):
    for precision in COLD["PRECISIONS"]:
        for grid in ("A", "C"):
            rows = [r for r in data["records"] if r["precision"] == precision and r["grid"] == grid]
            assert len(rows) == 6
            modes = [r["split"]["selected"] for r in rows]
            layouts = [r["split"]["fft8"] for r in rows]
            for work in WORK:
                samples = [r["us"][work] for r in rows]
                medians = list(map(median, samples))
                stats = layout_stats(rows, work) if grid == "C" else [""] * 8
                yield [precision, *rows[0]["shape_xyz"], grid, work, sum(map(len, samples)),
                       pooled(samples), min(medians), max(medians), *(modes.count(m) for m in MODES),
                       *(layouts.count(k) for k in LAYOUTS), median(r["split"]["probe_ms"] for r in rows),
                       median(r["first_use_ms"] for r in rows), *stats]


def tables(root):
    out = {name: [] for name in HEADERS}
    paths = sorted(set(root.glob("*-cold.json")) | set(root.glob("*-film.json")))
    backends = sorted({path.stem.rsplit("-", 1)[0] for path in paths})
    assert backends and set(backends) <= {"cuda", "metax"}, "Expected {cuda,metax}-{film,cold}.json"
    for name in backends:
        def read(suffix):
            data = json.loads((root/f"{name}-{suffix}.json").read_text(encoding="utf-8-sig"))
            assert data["backend"] == name.upper()
            return data
        cold, film = read("cold"), read("film")
        assert COLD["validate"](cold) == 24
        validate_film(film, cold["devices"][0]["name"])
        for key, rows in (("film-baseline", film_rows(film)), ("cold-rounds", cold_rounds(cold)),
                          ("cold-summary", cold_summary(cold))):
            out[key].extend([name.upper(), *row] for row in rows)
    return out


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--revision")
    args = parser.parse_args()
    revision = args.revision or (args.root/"revision.txt").read_text().strip()
    assert re.fullmatch("[0-9a-f]{40}", revision)
    for key, rows in tables(args.root).items():
        buf = io.StringIO(newline="")
        out = csv.writer(buf, lineterminator="\n")
        columns = (PREFIX + HEADERS[key]).split()
        out.writerow(columns)
        for values in rows:
            assert len(values)+1 == len(columns)
            out.writerow([revision, *values])
        path = args.root / (key+".csv")
        expected = buf.getvalue().encode()
        if args.write:
            path.write_bytes(expected)
        assert path.read_bytes() == expected, f"Stale {path.name}"
        print(path.name, len(rows), "rows")


if __name__ == "__main__":
    main()
