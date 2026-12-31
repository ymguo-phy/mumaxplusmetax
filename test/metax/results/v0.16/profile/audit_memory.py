"""Reconcile the CUDA 12.8 CUPTI allocation ledger and V16 plan counters."""
import argparse
import csv
import io
from pathlib import Path

HERE = Path(__file__).resolve().parent
GRIDS = [(128, 64, 8), (96, 48, 12)]
MODES = {"legacy": "V15", "off": "V16", "shared": "V16", "auto": "V16"}
PHASES = ["context"] + [f"{part}_{stage}" for part in ("cold", "warm")
                        for stage in ("one", "two", "survivor", "released")]


def load(file):
    with file.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def shape(row):
    return tuple(int(row[k]) for k in "xyz")


def summarize():
    records = load(HERE / "memory.csv")
    assert len(records) == 3*len(MODES)*len(GRIDS)*len(PHASES)
    device = records[0]["device"]
    assert device == "NVIDIA GeForce RTX 5070 Ti"
    ledgers = {}
    for row in records:
        assert row["device"] == device and row["precision"] == "DOUBLE"
        policy = row["policy"]
        assert row["variant"] == MODES[policy]
        key = (shape(row), policy, int(row["turn"]))
        group = ledgers.setdefault(key, {})
        phase = row["phase"]
        assert phase == PHASES[len(group)]
        item = {k: int(v) for k, v in row.items() if k.endswith("_bytes")
                or k in ("allocs", "frees", "users")}
        assert min(item.values()) >= 0
        prev = group[PHASES[len(group)-1]]["current_bytes"] if group else 0
        assert prev + item["allocated_bytes"] - item["freed_bytes"] == item["current_bytes"]
        assert max(prev, item["current_bytes"]) <= item["peak_bytes"] <= prev + item["allocated_bytes"]
        expected = [0, 1, 2, 1, 0, 1, 2, 1, 0][len(group)] if policy in ("shared", "auto") else 0
        assert item["users"] == expected
        group[phase] = item

    rev = (HERE.parent / "revision.txt").read_text().strip()
    plans = load(HERE.parent / "fft-plans.csv")
    result = io.StringIO(newline="")
    out = csv.writer(result, lineterminator="\n")
    out.writerow(("revision device precision x y z repeat phase models retained_pool_bytes "
                  "v15_bytes v16_off_bytes v16_shared_bytes v16_auto_bytes "
                  "delta_bytes pct_saved").split())
    for grid in GRIDS:
        batch = {p: ledgers[grid, p, 1] for p in MODES}
        for p, group in batch.items():
            assert list(group) == PHASES
            assert group == ledgers[grid, p, 2] == ledgers[grid, p, 3]
            assert group["context"]["current_bytes"] == 0
            assert group["cold_released"]["current_bytes"] == group["warm_released"]["current_bytes"]
            assert group["warm_survivor"]["current_bytes"] == group["warm_one"]["current_bytes"]
        assert batch["legacy"] == batch["off"]
        retained, = {g["warm_released"]["current_bytes"] for g in batch.values()}
        for count, state in enumerate(("one", "two"), 1):
            timed = [r for r in plans if r["backend"] == "CUDA" and r["precision"] == "DOUBLE"
                     and shape(r) == grid and r["phase"] == ("first" if count == 1 else "second")]
            assert len(timed) == 6 and all(r["revision"] == rev for r in timed)
            for phase in ("cold", "warm"):
                key = f"{phase}_{state}"
                values = [batch[p][key]["current_bytes"] for p in MODES]
                delta = values[0] - values[-1]
                # The shared-only mode cannot see vendor-managed allocations.
                assert delta == batch["auto"][key]["saved_bytes"] > 0
                assert all(int(r["saved_bytes"]) == delta for r in timed)
                assert values[0] == values[1] >= values[2] > values[3]
                out.writerow([rev, device, "DOUBLE", *grid, 3, phase, count, retained,
                              *values, delta, f"{100*delta/values[0]:.6f}"])
    return result.getvalue().encode("utf-8")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    data = summarize()
    target = HERE / "summary.csv"
    if parser.parse_args().write:
        target.write_bytes(data)
    assert target.read_bytes() == data
    print("Verified 24 CUDA FP64 processes, 216 memory checkpoints and 8 deltas")
