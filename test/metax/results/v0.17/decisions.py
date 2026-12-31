"""Compare the automatic pick with *later*, independently timed controls.

For every eligible case, replay the actual five-percent selection rule.
For each workload compare control medians within the same round, discarding
unavailable modes. These comparisons include order effects and run-to-run
variation. They are not estimates of guaranteed future savings.
"""
import argparse
import csv
import io
import json
from pathlib import Path
from statistics import median


def decisions(root):
    revision = (root / "revision.txt").read_text().strip()
    for path in sorted(root.glob("*-fft-*.json")):
        data = json.loads(path.read_text(encoding="utf8"))
        for r, pair in enumerate(data["rounds"], 1):
            for case in pair["cases"][:4]:
                model = case["V17"]
                shape = case["shape_xyz"]
                info, second = model["split"], model["second_split"]
                runs = model["control"]["runs"]
                costs = info["trials_us"]
                winner = min(costs, key=costs.get)
                chosen = info["selected"]
                assert chosen == (winner if costs[winner] < .95*costs["native"] else "native")
                for job in ("field", "step"):
                    measured = {m: median(v["us"][job]) for m, v in runs.items()
                                if m == v["split"]["selected"]}
                    assert "native" in measured
                    best = min(measured, key=measured.get)
                    elapsed = measured.get(chosen)
                    gap = elapsed / measured[best] - 1 if elapsed is not None else None
                    yield [revision, data["backend"], data["precision"], *shape, r,
                           job, info["probe_ms"], winner, chosen, info["extra_bytes"],
                           info["pool_extra_bytes"], int(second["reused"]), len(measured),
                           measured["native"], best, measured[best], elapsed, gap]


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    root = Path(__file__).resolve().parent
    table = list(decisions(root))
    assert table
    buf = io.StringIO(newline="")
    out = csv.writer(buf, lineterminator="\n")
    out.writerow(("revision backend precision x y z round workload probe_ms fastest_trial "
                  "selected extra_bytes pool_extra_bytes second_reused valid_modes native_us "
                  "fastest_control best_us selected_control_us relative_gap").split())
    out.writerows(table)
    path = root/"decision-analysis.csv"
    expected = buf.getvalue().encode()
    if args.write:
        path.write_bytes(expected)
    assert path.read_bytes() == expected
    print("Verified", len(table), "automatic choices against later controls")


if __name__ == "__main__":
    main()
