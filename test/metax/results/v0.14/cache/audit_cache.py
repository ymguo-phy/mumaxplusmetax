"""Recheck full cold, cross-process warm and precision-aware auto records."""
import argparse
import csv
import io
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def audit(path, table, summary):
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["passed"] is True and data["variant"] == "V14"
    backend, fp = data["backend"], data["precision"]
    assert fp in ("SINGLE", "DOUBLE") and backend in ("CUDA", "METAX")
    reference = ROOT.parent / (backend.lower() + "-auto-" + fp.lower() + ".json")
    assert data["device"] == json.loads(reference.read_text(encoding="utf-8"))["device"]
    c550 = (backend == "METAX" and data["device"]["name"] == "MetaX C550"
            and data["device"]["warp_size"] == 64 and data["device"]["multiprocessors"] == 104)
    policy = "full" if fp == "DOUBLE" else "c550-fp32" if c550 else "fast"
    default = (1050, 540) if backend == "METAX" else (1026, 514)
    grids = {(x, y) for x in (1050, 1080, 1152) for y in (540, 576)} | {default}
    assert len(data["rounds"]) == 3
    samples = []
    for i, group in enumerate(data["rounds"]):
        order = ["cold", "warm"]
        order.insert(i, "auto")
        assert list(group) == order
        a, b = (group[k]["fft"] for k in ("cold", "warm"))
        for key in ("policy", "selected_xy", "trials", "probe_ms", "device"):
            assert a[key] == b[key]
        for mode in order:
            run = group[mode]
            info = run["fft"]
            assert info["shape_xy"] == [513, 257] and info["memory_bypasses"] == 0
            assert info["policy"] == (policy if mode == "auto" else "full")
            expected = ("disk", "hit") if mode == "warm" else ("probe", "saved")
            if info["policy"] == "c550-fp32":
                expected = ("policy", "skipped")
                assert not info["trials"] and info["probe_ms"] == 0
                grid = default
            else:
                trials = {tuple(t["grid_xy"]): t["ms"] for t in info["trials"]}
                assert set(trials) == grids and len(trials) == len(info["trials"])
                assert all(math.isfinite(v) and v > 0 for v in trials.values())
                assert 0 < info["probe_ms"] < float("inf")
                best = min(trials, key=trials.get)
                factor = 0.95 if info["policy"] == "fast" else 0.97
                grid = best if trials[best] < factor * trials[default] else default
            assert (info["source"], info["cache_status"]) == expected
            assert tuple(info["selected_xy"]) == grid
            assert 0 <= info["elapsed_ms"] <= run["first_use_ms"] < float("inf")
            # Arrays were checked online elementwise with a mixed tolerance.
            assert 0 <= run["max_abs_field_T"] < float("inf")
            table.writerow([backend, fp, i+1, mode, info["policy"], info["source"],
                            *grid, len(info["trials"]), info["elapsed_ms"],
                            run["first_use_ms"], run["max_abs_field_T"]])
        samples.append([group[k]["first_use_ms"] for k in ("cold", "warm", "auto")] +
                       [group[k]["fft"]["elapsed_ms"] for k in ("cold", "warm", "auto")])
    medians = list(map(median, zip(*samples)))
    summary.writerow([backend, fp, *medians, medians[0]/medians[1],
                      sum(r[0] > r[1] for r in samples)])


def main(write):
    if not __debug__:
        raise RuntimeError("Assertions required")
    files = sorted(ROOT.glob("*.json"))
    assert files
    outputs = [io.StringIO(newline=""), io.StringIO(newline="")]
    table, summary = (csv.writer(f, lineterminator="\n") for f in outputs)
    table.writerow("backend precision round mode policy source x y trials lookup_ms first_ms max_abs_field_T".split())
    summary.writerow(("backend precision cold_ms warm_ms auto_ms cold_lookup_ms warm_lookup_ms "
                      "auto_lookup_ms cold_over_warm rounds_warm_faster").split())
    for path in files:
        audit(path, table, summary)
    for name, f in zip(("runs", "summary"), outputs):
        path = ROOT / (name + ".csv")
        if write:
            path.write_bytes(f.getvalue().encode())
        assert path.read_bytes() == f.getvalue().encode(), name
    print("Verified", len(files), "cross-process cache comparisons")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    main(parser.parse_args().write)
