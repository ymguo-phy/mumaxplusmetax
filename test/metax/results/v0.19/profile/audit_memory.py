"""Audit the aggregated CUDA CUPTI MEMORY2 ledger with no SDK or GPU.

Each median uses three independent processes with the same requested
policy. Also report the actual choices and individual extrema. A phase's
peak is the maximum of live allocation sizes over just that phase,
including its opening balance. Each comparison uses the identical requested
policy on V18 and V19, even when auto selects different kernels. Positive deltas indicate more live
allocation bytes. Workspace fields describe individual plan diagnostics at
construction. Counts sum flags over three processes and byte columns give
medians; they must not be added to the CUPTI totals.
"""
import argparse
import csv
import io
from pathlib import Path
import re
from statistics import median


HERE = Path(__file__).resolve().parent
GRIDS = [(96, 48, 12), (128, 64, 16), (128, 64, 8)]
POLICIES = [(version, mode) for version in ("V18", "V19")
            for mode in ("auto", "native", "tiled", "fused")]
LAYOUT = ("inner_batch", "outer_batch", "extra_bytes", "pool_extra_bytes",
          "reused", "shared_workspace", "inner_workspace_bytes")
STAGES = ("one", "two", "pair_step", "survivor", "survivor_step", "released")
PHASES = ["context"] + [f"{part}_{stage}" for part in ("cold", "warm") for stage in STAGES]
MODELS = [0] + [1, 2, 2, 1, 1, 0]*2
TURNS = (1, 2, 3)


def check_layout(row, grid, fp, mode):
    selected, source = row["selected"], row["source"]
    assert selected in ("native", "strided", "tiled", "fused")
    assert source in ("probe", "memory", "skip", "forced", "fallback")
    if selected == "fused" and grid[2] == 8:
        assert row["fft8"] in ("legacy", "auto")
        if row["variant"] == "V18":
            assert row["fft8"] == "legacy"
        elif mode == "fused":
            assert row["fft8"] == "auto"
    else:
        assert row["fft8"] == "none"
    if source == "fallback":
        assert selected == "native"
    elif mode != "auto":
        assert source == "forced" and selected == mode
    else:
        assert source != "forced"
    nx, ny, nz = grid
    length = nz
    bins = (nx+1) * 2*ny
    size = 6*(2*ny)*(2*nz)*(8 if fp == "DOUBLE" else 4)
    expected = {"native": (3, 0, 0), "strided": (length, bins, 0),
                "tiled": (3*length, 3*bins, size), "fused": (3*length, 0, 0)}
    assert tuple(int(row[k]) for k in LAYOUT[:3]) == expected[selected]
    pool = int(row["pool_extra_bytes"])
    assert pool in (0, size) and pool >= int(row["extra_bytes"])
    if mode not in ("auto", "tiled"):
        assert pool == 0
    assert row["reused"] in ("0", "1")
    pooled = fp == "DOUBLE" or row["variant"] == "V19"
    if selected == "native" or not pooled or row["phase"].endswith("_one"):
        assert not int(row["reused"])
    shared, workspace = int(row["shared_workspace"]), int(row["inner_workspace_bytes"])
    assert shared == int(workspace > 0)
    if selected == "native" or not pooled:
        assert not shared


def ledger(path):
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    device, = {r["device"] for r in rows}
    assert device
    runs = {}
    for r in rows:
        fp, policy = r["precision"], r["policy"]
        grid = tuple(int(r[k]) for k in "xyz")
        turn = int(r["turn"])
        variant = r["variant"]
        assert grid in GRIDS and (variant, policy) in POLICIES
        assert fp in ("SINGLE", "DOUBLE") and turn in TURNS
        group = runs.setdefault((fp, grid, variant, policy, turn), {})
        idx = len(group)
        assert idx < len(PHASES) and r["phase"] == PHASES[idx]
        if r["phase"].endswith(("_one", "_two")):
            check_layout(r, grid, fp, policy)
        else:
            assert not (r["selected"] or r["source"] or r["fft8"])
            assert all(int(r[k]) == 0 for k in LAYOUT)
        values = {k: int(v) for k, v in r.items() if k.endswith("_bytes")
                  or k in ("allocs", "frees", "users", "shared_workspace", "reused")}
        assert min(values.values()) >= 0
        start = group[PHASES[idx-1]]["current_bytes"] if group else 0
        current = values["current_bytes"]
        assert start + values["allocated_bytes"] - values["freed_bytes"] == current
        assert max(current, start) <= values["peak_bytes"] <= start + values["allocated_bytes"]
        assert bool(values["allocated_bytes"]) == bool(values["allocs"])
        assert bool(values["freed_bytes"]) == bool(values["frees"])
        pooled = fp == "DOUBLE" or variant == "V19"
        assert values["users"] == (MODELS[idx] if pooled else 0)
        if not values["users"]:
            assert not values["saved_bytes"]
        if r["phase"] == "cold_one":
            assert values["allocs"] and current > 0
        if r["phase"].endswith("_two") and values["reused"]:
            first = group[r["phase"].replace("_two", "_one")]
            assert r["selected"] == first["selected"] and r["fft8"] == first["fft8"]
            for key in ("shared_workspace", "inner_workspace_bytes"):
                assert values[key] == first[key]
        group[r["phase"]] = dict(values, selected=r["selected"], source=r["source"], fft8=r["fft8"])
    expected = {(fp, g, v, p, turn) for fp in ("SINGLE", "DOUBLE")
                for g in GRIDS for v, p in POLICIES for turn in TURNS}
    assert set(runs) == expected and all(list(v) == PHASES for v in runs.values())
    return device, runs


def summarize(root=HERE, revision=None):
    rev = revision or (root.parent / "revision.txt").read_text().strip()
    assert re.fullmatch("[0-9a-f]{40}", rev)
    device, runs = ledger(root / "memory.csv")
    result = io.StringIO(newline="")
    out = csv.writer(result, lineterminator="\n")
    out.writerow(("revision device precision x y z variant policy repeats phase models "
                  "first_choices second_choices fallback_models v18_policy first_fft8 second_fft8 "
                  "first_shared_count first_reused_count first_inner_workspace_bytes first_pool_extra_bytes "
                  "second_shared_count second_reused_count second_inner_workspace_bytes second_pool_extra_bytes "
                  "current_bytes min_current_bytes "
                  "max_current_bytes v18_current_bytes delta_current_bytes peak_bytes "
                  "min_peak_bytes max_peak_bytes v18_peak_bytes delta_peak_bytes").split())
    for fp in ("SINGLE", "DOUBLE"):
        for grid in GRIDS:
            for variant, policy in POLICIES:
                group = [runs[fp, grid, variant, policy, t] for t in TURNS]
                ref = [runs[fp, grid, "V18", policy, t] for t in TURNS]
                for i, phase in enumerate(PHASES[1:], 1):
                    cycle = phase.split("_")[0]
                    decisions = [[g[cycle + "_" + s] for g in group] for s in ("one", "two")]
                    if phase.endswith("_one"):
                        decisions[1] = []
                    labels = ["|".join(r["selected"] for r in rows) for rows in decisions]
                    fallbacks = sum(r["source"] == "fallback" for rows in decisions for r in rows)
                    row = [rev, device, fp, *grid, variant, policy, len(group), phase, MODELS[i],
                           *labels, fallbacks, policy,
                           *("|".join(r["fft8"] for r in rows) for rows in decisions)]
                    for rows in decisions:
                        if rows:
                            row.extend([sum(r["shared_workspace"] for r in rows),
                                        sum(r["reused"] for r in rows),
                                        median(r["inner_workspace_bytes"] for r in rows),
                                        median(r["pool_extra_bytes"] for r in rows)])
                        else:
                            row.extend([""]*4)
                    for field in ("current_bytes", "peak_bytes"):
                        values = [g[phase][field] for g in group]
                        base = median(g[phase][field] for g in ref)
                        row.extend([median(values), min(values), max(values), base, median(values)-base])
                    out.writerow(row)
    return result.getvalue().encode("utf-8")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--root", type=Path, default=HERE)
    parser.add_argument("--revision")
    args = parser.parse_args()
    data = summarize(args.root, args.revision)
    target = args.root / "summary.csv"
    if args.write:
        target.write_bytes(data)
    assert target.read_bytes() == data
    print("Verified 144 CUDA processes, 1872 memory checkpoints and 576 policy/phase comparisons")
