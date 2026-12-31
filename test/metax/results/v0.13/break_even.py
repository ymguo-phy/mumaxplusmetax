"""Cost of switching versions for one 513 x 257 film in a fresh worker.

Read the audited worker records. Estimate a crossover only for a positive
steady-state saving. Per-round estimates expose sensitivity to timing noise.
"""
import argparse
import csv
from collections import Counter
import io
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def crossover(overhead_ms, saving_ms):
    if saving_ms <= 0:
        return ""
    return math.ceil(max(0, overhead_ms) / saving_ms)


def summarize(path, writer):
    data = json.loads(path.read_text(encoding="utf8"))
    assert data["passed"] and data["variants"] == ["V12", "V13"]
    case = "odd_film"
    prefix = [path.name, data["backend"], data["precision"]]
    old, new, steps_old, steps_new, tuning = [], [], [], [], []
    choices = Counter()
    for i, pair in enumerate(data["rounds"], 1):
        a, b = pair["V12"], pair["V13"]
        old.append(a["first_use_ms"][case])
        new.append(b["first_use_ms"][case])
        ta, tb = a["ms"][case], b["ms"][case]
        steps_old.extend(ta)
        steps_new.extend(tb)
        info, = b["fft_tuning"]
        tuning.append(info["elapsed_ms"])
        shape = "%dx%d" % tuple(info["selected_xy"])
        choices[shape] += 1
        saving = median(ta) - median(tb)
        extra = new[-1] - old[-1]
        writer.writerow([*prefix, i, shape, tuning[-1], old[-1], new[-1], extra,
                         saving, crossover(extra, saving)])
    assert len(old) == 6 and len(steps_old) == len(steps_new) == 66
    saving = median(steps_old) - median(steps_new)
    extra = median(new) - median(old)
    allocation = " ".join(f"{k}({v})" for k, v in sorted(choices.items()))
    writer.writerow([*prefix, "pooled", allocation, median(tuning), median(old),
                     median(new), extra, saving, crossover(extra, saving)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    stream = io.StringIO(newline="")
    w = csv.writer(stream, lineterminator="\n")
    w.writerow("source backend precision round choice probe_ms first_v12_ms first_v13_ms "
               "extra_ms step_saving_ms break_even_steps".split())
    paths = sorted(ROOT.glob("*-auto-*.json"))
    assert paths and __debug__
    for path in paths:
        summarize(path, w)
    dest = ROOT / "break-even.csv"
    if args.write:
        dest.write_bytes(stream.getvalue().encode())
    if dest.read_bytes() != stream.getvalue().encode():
        raise ValueError(f"Mismatch in {dest.name}")
    print("Verified one-film cost estimates for", len(paths), "device/precision pairs")


if __name__ == "__main__":
    main()
