"""Test how six paired step comparisons depend on order and individual rounds."""
import argparse
import csv
import io
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
HEADER = ("revision backend precision x y z speedup v14_first v15_first "
          "drop_min drop_max drop_1 drop_2 drop_3 drop_4 drop_5 drop_6").split()


def compare(pairs):
    def ratio(indices):
        left, right = (median(t for i in indices for t in pairs[i][v]) for v in (0, 1))
        return left / right

    assert len(pairs) == 6
    omit = [ratio([i for i in range(6) if i != skip]) for skip in range(6)]
    return [ratio(range(6)), ratio(range(0, 6, 2)), ratio(range(1, 6, 2)),
            min(omit), max(omit), *omit]


def main(write):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    expected = {}
    for name in ("film-summary", "step-summary"):
        with (ROOT / (name + ".csv")).open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("workload", "step") == "step" and row.get("comparison", "main") == "main":
                    key = tuple(row[k] for k in HEADER[:6])
                    assert key not in expected
                    expected[key] = float(row["speedup"])
    revision = (ROOT / "revision.txt").read_text().strip()
    samples = defaultdict(list)
    for kind in ("volume", "film"):
        for path in sorted(ROOT.glob("*-" + kind + "-*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            for i, group in enumerate(data["rounds"]):
                assert group["order"] == ["V14", "V15"][::1 if i % 2 == 0 else -1]
                for case in group["cases"]:
                    key = (revision, data["backend"], data["precision"], *map(str, case["shape_xyz"]))
                    pair = []
                    for variant in ("V14", "V15"):
                        if kind == "film":
                            times = case[variant]["us"]["step"]
                        else:
                            times = [s[variant]["us"] for s in case["main"]]
                        assert len(times) == 11
                        pair.append(times)
                    samples[key].append(pair)
    assert samples and samples.keys() == expected.keys()
    buf = io.StringIO(newline="")
    out = csv.writer(buf, lineterminator="\n")
    out.writerow(HEADER)
    for key, pairs in sorted(samples.items()):
        result = compare(pairs)
        assert result[0] == expected[key]
        out.writerow([*key, *result])
    path = ROOT / "sensitivity.csv"
    raw = buf.getvalue().encode("utf-8")
    if write:
        path.write_bytes(raw)
    else:
        assert path.read_bytes() == raw, path
    print("Verified paired step sensitivity for", len(samples), "comparisons")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    main(p.parse_args().write)
