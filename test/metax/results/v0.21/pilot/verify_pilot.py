"""Reproduce the first C550 V21 run with Python 3.10+ and no GPU.

Run verify_pilot.py to check every stored CSV row, --write to export.
The paired benchmark alternates version order and excludes the two warmups.
Planes compares default with a forced V21 path in independent fresh processes.
Optional three-version cold runs have their own CSV. Never pool experiments.
Positive time_change_pct means slower. Each ratio uses pooled medians except
r1..r6, which use medians of the corresponding paired round.
"""
import argparse
import csv
import hashlib
import io
from itertools import combinations, permutations
import json
import math
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parent
REV = "0efa3a4adddd6cf6e86d1dd589ec23695cae2cb7"
SHA256 = {
    "metax-fft-single.json": "a76defa490e2886c43e98c32a85848bd2699ed80828adce8022902d951f89a8d",
    "metax-fft-double.json": "b678c3c586970e684362648ae740393c89ed01dd2d2d5d5b7cc5f627761376c6",
    "metax-planes.json": "66f336ad141a8720fcbbac6dd91c8e778293c7878b000dc74f992faa461d1cbd",
    "c550-provenance.csv": "44c68d6e2cf808202f413b3e8321cc2ee0f6ff5c11a9a1144aeed071ab365f83",
}
DEVICE = {"name": "MetaX C550", "multiprocessors": 104, "warp_size": 64}
GRIDS = [(96, 48, 12), (128, 64, 16), (128, 64, 8), (512, 256, 1), (128, 64, 12), (96, 48, 16)]
HEADER = ("revision experiment precision x y z workload base candidate samples base_us "
          "candidate_us speedup time_change_pct wins r1 r2 r3 r4 r5 r6").split()


def row(label, fp, grid, work, base, candidate, pairs, n):
    assert len(pairs) == 6
    assert all(len(v) == n and all(t > 0 and math.isfinite(t) for t in v) for p in pairs for v in p)
    a, b = [median(t for p in pairs for t in p[i]) for i in (0, 1)]
    ratios = [median(x)/median(y) for x, y in pairs]
    return [REV, label, fp, *grid, work, base, candidate, n*6, a, b, a/b, 100*(b/a-1),
            sum(k > 1 for k in ratios), *ratios]


def primary():
    planes = json.loads((ROOT/"metax-planes.json").read_bytes())
    assert planes["backend"] == "METAX" and planes["variant"] == "V21"
    assert planes["devices"] == [DEVICE]*12 and len(planes["records"]) == 36
    for fp in ("SINGLE", "DOUBLE"):
        data = json.loads((ROOT/f"metax-fft-{fp.lower()}.json").read_bytes())
        assert data["passed"] is True and data["backend"] == "METAX" and data["device"] == DEVICE
        versions = ["V20", "V21"]
        assert data["variants"] == versions and data["precision"] == fp
        assert data["n_rounds"] == len(data["rounds"]) == 6 and data["repeats"] == 11
        for turn, rec in enumerate(data["rounds"]):
            assert rec["order"] == versions[::(-1 if turn % 2 else 1)]
            assert [tuple(x["shape_xyz"]) for x in rec["cases"]] == GRIDS
            if fp == "SINGLE":
                case = rec["cases"][2]
                assert all(case[v]["split"]["fft8"] == "legacy" for v in versions)
                route = case["V21"]["step_after"]
                assert route == case["V21"]["step_final"] and route["selected"] == "1-legacy"
                assert route["source"] == ("disk" if turn else "probe")
        for i, grid in enumerate(GRIDS):
            for work in ("step", "field"):
                pairs = [[r["cases"][i][v]["us"][work] for v in versions] for r in data["rounds"]]
                yield row("paired", fp, grid, work, *versions, pairs, 11)
        for grid in GRIDS[:3]:
            records = [r for r in planes["records"] if r["precision"] == fp and tuple(r["shape_xyz"]) == grid]
            assert [r["turn"] for r in records] == list(range(1, 7))
            forced = "1-legacy" if grid[2] == 8 else "1-none"
            for work in ("step", "field"):
                pairs = [[r["runs"][k]["us"][work] for k in (forced, "default")] for r in records]
                yield row("planes", fp, grid, work, forced, "default", pairs, 9)


def cold(path):
    data = json.loads(path.read_bytes())
    variants = ["V19", "V20", "V21"]
    assert data["backend"] == "METAX" and data["precision"] == "SINGLE" and data["variants"] == variants
    assert data["samples"] == 11 and tuple(data["shape_xyz"]) == GRIDS[2]
    runs = data["rounds"]
    assert [tuple(r["order"]) for r in runs] == list(permutations(variants))
    assert all(r["models"][v]["device"] == DEVICE for r in runs for v in variants)
    for x, y in combinations(variants, 2):
        for work in ("step", "field"):
            pairs = [[r["models"][v][work+"_us"] for v in (x, y)] for r in runs]
            yield row("cold", "SINGLE", GRIDS[2], work, x, y, pairs, 11)


def verify(name, rows, write):
    out = ROOT/name
    buf = io.StringIO(newline="")
    expected = [HEADER, *rows]
    csv.writer(buf, lineterminator="\n").writerows(expected)
    if write:
        out.write_bytes(buf.getvalue().encode())
    with out.open(encoding="utf8", newline="") as f:
        for number, (actual, wanted) in enumerate(zip(csv.reader(f), expected, strict=True), 1):
            assert actual == list(map(str, wanted)), (name, number)
    print(name, len(expected)-1, "rows verified")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    assert (ROOT/"revision.txt").read_text().strip() == REV
    for key, digest in SHA256.items():
        assert hashlib.sha256((ROOT/key).read_bytes()).hexdigest() == digest, key
    with (ROOT/"c550-provenance.csv").open(encoding="utf8") as f:
        meta = dict(csv.reader(f))
    assert meta["revision"] == REV and meta["device"] == DEVICE["name"]
    rows = list(primary())
    pilot, = [dict(zip(HEADER, r, strict=True)) for r in rows
              if r[1:7] == ["paired", "SINGLE", 128, 64, 8, "step"]]
    assert round(pilot["time_change_pct"], 2) == 2.42 and pilot["wins"] == 1
    verify("pilot-summary.csv", rows, args.write)
    extra = ROOT/"metax-eight.json"
    if extra.exists() or (ROOT/"pilot-eight.csv").exists():
        verify("pilot-eight.csv", cold(extra), args.write)
    print("FP32 128x64x8 step {base_us:.4f} -> {candidate_us:.4f} us, "
          "{time_change_pct:+.4f}%, {wins}/6 wins".format(**pilot))
