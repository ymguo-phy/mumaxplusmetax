"""Optional V14 CUDA cache checks on one RTX 5070 Ti.

Use nine short-lived compare_cache14 workers, at most two at a time. The
concurrent cold start checks publication and recovery, not GPU performance.
Raw fields, device information and cache keys stay in the temporary tree.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def snapshot(folder, count):
    files = list(folder.iterdir())
    if len(files) != count or any(
        f.is_symlink() or not f.is_file() or f.suffix != ".fft"
        or not 0 < f.stat().st_size <= 8192 for f in files
    ):
        raise RuntimeError("Missing cache record or residual temporary file")
    return {f: f.read_bytes() for f in files}


def ranking(row):
    return tuple(row[k] for k in ("policy", "trials", "selected_xy", "probe_ms"))


def stress(args, root):
    worker = args.source.resolve() / "test/metax/compare_cache14.py"
    cache = root / "shared"
    cache.mkdir()
    rows = []
    device = None

    def launch(case, precision="SINGLE", policy="full"):
        marker = root / (case + ".json")
        env = os.environ.copy()
        for key in ("FFT_RANK", "FFT_PADDING", "FFT_TENSOR", "FFT_VOLUME", "FUSE_LLG"):
            env.pop("MUMAXPLUS_" + key, None)
        env.update(MUMAXPLUS_FFT_CACHE=str(cache), MUMAXPLUS_EXPECT_DEVICE="RTX 5070 Ti",
                   MUMAXPLUS_FFT_TUNE="auto" if policy == "fast" else "full",
                   OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        subprocess.run([sys.executable, "-I", "-B", str(worker),
                        "--build", str(args.build.resolve()), "--backend", "CUDA",
                        "--precision", precision, "--worker", str(marker)],
                       env=env, timeout=90, check=True)
        result = json.loads(marker.read_text())
        info = result["fft"]
        if info["shape_xy"] != [513, 257] or info["policy"] != policy:
            raise RuntimeError(f"Unexpected FFT configuration in {case}")
        return case, precision, result["device"], info

    def record(run, count, expected=None, references=()):
        nonlocal device
        case, precision, current, info = run
        if device is None:
            device = current
        if device != current:
            raise RuntimeError("Device changed across workers")
        state = (info["source"], info["cache_status"])
        # Both writers can probe, or one can see the other's completed file.
        # A lost publication race is harmless if a complete record survives.
        if state not in (("probe", "saved"), ("probe", "unavailable"), ("disk", "hit")):
            raise RuntimeError(f"Unexpected cache state in {case}")
        if expected and state != expected:
            raise RuntimeError(f"Unexpected cache transition in {case}")
        if references and not any(ranking(info) == ranking(r) for r in references):
            raise RuntimeError(f"Incomplete or mixed ranking in {case}")
        trials = info["trials"]
        if (info["selected_xy"] not in [t["grid_xy"] for t in trials]
                or any(not math.isfinite(t["ms"]) or t["ms"] <= 0 for t in trials)):
            raise RuntimeError(f"Invalid grid or timing in {case}")
        rows.append([case, precision, info["policy"], *state, len(trials), count, 0, "pass"])
        return info

    with ThreadPoolExecutor(max_workers=2) as pool:
        pair = list(pool.map(launch, ("concurrent_a", "concurrent_b")))
    original = snapshot(cache, 1)
    first, = original
    candidates = [record(run, 1) for run in pair]
    hit, saved = ("disk", "hit"), ("probe", "saved")
    record(launch("read_after_race"), 1, hit, candidates)
    if snapshot(cache, 1) != original:
        raise RuntimeError("Reader rewrote the winning record")

    # Add one key at a time, checking that all existing files stay byte-identical.
    previous = original
    isolated = []
    for label, precision, policy in (("fp64", "DOUBLE", "full"), ("fast", "SINGLE", "fast")):
        run = launch(label + "_cold", precision, policy)
        current = snapshot(cache, len(previous) + 1)
        if any(current.get(f) != content for f, content in previous.items()):
            raise RuntimeError("Cache entry overwritten by another precision or policy")
        isolated.append((label, precision, policy, record(run, len(current), saved)))
        previous = current
    for label, precision, policy, ref in isolated:
        record(launch(label + "_warm", precision, policy), 3, hit, [ref])
        if snapshot(cache, 3) != previous:
            raise RuntimeError("Warm lookup modified a cache entry")

    # Damage only the FP32 full record produced in this temporary directory.
    first.write_bytes(original[first][:len(original[first]) // 2])
    repair = record(launch("replace_truncated"), 3, saved)
    repaired = snapshot(cache, 3)
    if first not in repaired or any(repaired.get(f) != data for f, data in previous.items()
                                    if f != first):
        raise RuntimeError("Repair modified a different cache key")
    record(launch("read_repaired"), 3, hit, [repair])
    if snapshot(cache, 3) != repaired:
        raise RuntimeError("Repaired cache changed after reading")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("build", "source", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    with tempfile.TemporaryDirectory() as tmp:
        rows = stress(args, Path(tmp).resolve())
    with args.output.open("x", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["case", "precision", "policy", "source", "cache_status",
                         "trials", "cache_files", "residual_files", "result"])
        writer.writerows(rows)
    print(f"V14 CUDA cache stress passed with {len(rows)} worker runs")
