"""Verify each CUDA dispatch and report paired tail durations."""
import argparse
import csv
import io
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def main(write):
    if not __debug__:
        raise RuntimeError("Assertions required")
    with (ROOT / "llg.csv").open(encoding="utf8") as f:
        events = list(csv.DictReader(f))
    assert len(events) == 3456
    stream = io.StringIO(newline="")
    w = csv.writer(stream, lineterminator="\n")
    w.writerow("precision case x y per_mode_rhs crop_plus_llg_ns fused_ns ratio turns_faster".split())
    for fp in ("SINGLE", "DOUBLE"):
        for case in ("film", "odd_film"):
            sub = [r for r in events if r["case"] == case and r["precision"] == fp]
            shape, = {(r["x"], r["y"]) for r in sub}
            assert all("5070 Ti" in r["device"] for r in sub)
            if case == "film":
                assert shape == ("1024", "512")
            all_times = [[], []]
            faster = 0
            for turn in range(1, 7):
                samples = []
                for flag in (0, 1):
                    rows = [r for r in sub if r["turn"] == str(turn) and r["fused"] == str(flag)]
                    order = ["k_crop_llg"] if flag else ["k_crop_field", "k_llgtorque"]
                    assert [r["kernel"] for r in rows] == order * 48
                    assert [int(r["rhs"]) for r in rows] == [i for i in range(1, 49) for _ in order]
                    end = 0
                    for r in rows:
                        start, ns = int(r["relative_start_ns"]), int(r["duration_ns"])
                        assert start >= end and ns > 0
                        end = start + ns
                    # Sum device durations only, ignoring gaps between launches.
                    times = [sum(int(r["duration_ns"]) for r in rows if int(r["rhs"]) == i)
                             for i in range(1, 49)]
                    all_times[flag].extend(times)
                    samples.append(median(times))
                faster += int(samples[0] > samples[1])
            separate, fused = map(median, all_times)
            w.writerow([fp, case, *shape, len(all_times[0]), separate, fused,
                        round(separate / fused, 8), faster])
    path = ROOT / "summary.csv"
    if write:
        path.write_bytes(stream.getvalue().encode())
    assert path.read_bytes() == stream.getvalue().encode()
    print(stream.getvalue(), end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    main(parser.parse_args().write)
