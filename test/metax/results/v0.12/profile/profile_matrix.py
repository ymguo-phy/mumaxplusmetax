"""Measure GPU matrix-kernel activities separately from end-to-end timings.

With matrix_activity.so built, run:
    python profile_matrix.py /path/to/root measurements.csv
The root contains src/ (checkout) and out/ (build). Each worker receives a
fresh CUDA context. No raw GPU identifiers or absolute timestamps are saved.
"""
import argparse
import csv
import ctypes as ct
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

GRIDS = {
    "demag_field": (512, 256, 1),
    "odd_demag_field": (513, 257, 1),
    "large_demag_field": (1024, 512, 1),
    "volume_demag_field": (128, 64, 8),
}
KERNELS = {1: "k_apply_kernel_2d", 2: "k_apply_kernel_3d", 3: "k_apply_tensor"}
HEADER = ("device", "precision", "variant", "round", "case", "padding", "kernel",
          "sample", "relative_start_ns", "duration_ns")


class Event(ct.Structure):
    _fields_ = [("start", ct.c_uint64), ("end", ct.c_uint64), ("kind", ct.c_uint32)]


def measure(mx, lib, label, n):
    import numpy as np
    nx, ny, nz = GRIDS[label]
    world = mx.World((3e-9,) * 3)
    magnet = mx.Ferromagnet(world, mx.Grid((nx, ny, nz)))
    magnet.msat = 8e5
    z, y, x = np.ogrid[:nz, :ny, :nx]
    phase = 2 * np.pi * (x / nx + y / ny + z / nz)
    vec = np.stack((np.cos(phase) + 0.3, np.sin(phase), 0.2 + 0.1 * np.sin(2 * phase)))
    magnet.magnetization = vec / np.linalg.norm(vec, axis=0)
    field = magnet.demag_field
    execute, sync = field._impl.exec, mx._cpp.synchronize
    for _ in range(8):
        execute()
    sync()
    status = lib.activity_read(None, 0)
    if status < 0:
        raise RuntimeError(f"CUPTI warmup read error {status}")
    records = (Event * n)()
    for _ in range(n):
        execute()
    sync()
    count = lib.activity_read(records, n)
    if count != n:
        raise RuntimeError(f"{label}: expected {n} matrix activities, got {count}")
    events = sorted(records, key=lambda r: r.start)
    kinds = {e.kind for e in events}
    expected = 1 if nz == 1 else 2
    if kinds != {expected} and not (mx.GPU_VARIANT == "V12" and kinds == {3}):
        raise RuntimeError(f"{label}: inconsistent matrix dispatch {kinds}")
    if any(a.end > b.start for a, b in zip(events, events[1:])):
        raise RuntimeError(f"{label}: overlapping matrix activities on one stream")
    return [[label, os.getenv("MUMAXPLUS_FFT_PADDING", "compact"), KERNELS[e.kind],
             i, e.start - events[0].start, e.end - e.start]
            for i, e in enumerate(events, 1)]


def worker(args):
    fp, variant = args.worker
    src = (args.root / "src").resolve()
    bindings = (args.root / "out/CUDA" / variant / fp / "src/bindings").resolve()
    sys.path[:0] = [str(bindings), str(src)]
    os.environ["MUMAXPLUS_FP_PRECISION"] = fp
    lib = ct.CDLL(str(Path(__file__).resolve().with_name("matrix_activity.so")))
    lib.activity_read.argtypes = (ct.POINTER(Event), ct.c_int)
    status = lib.activity_open()
    if status:
        raise RuntimeError(f"CUPTI activity registration failed {status}")
    import mumaxplus as mx
    if ((mx.GPU_BACKEND, mx.GPU_VARIANT, mx.FP_PRECISION) != ("CUDA", variant, fp)
            or Path(mx._cpp.__file__).resolve().parent != bindings
            or Path(mx.__file__).resolve().parent != src / "mumaxplus"):
        raise RuntimeError("Unexpected source or extension")
    device = mx._cpp.runtime_device()["name"]
    if not device or os.getenv("MUMAXPLUS_EXPECT_DEVICE", "").casefold() not in device.casefold():
        raise RuntimeError(f"Unexpected GPU {device}")
    rows = [row for label in GRIDS for row in measure(mx, lib, label, args.samples)]
    if lib.activity_close():
        raise RuntimeError("CUPTI activity shutdown failed")
    print(json.dumps((device, rows)))


def run(args):
    previous = None
    with args.output.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(HEADER)
        for fp in ("SINGLE", "DOUBLE"):
            for i in range(args.rounds):
                for variant in ("V11", "V12")[::1 if i % 2 == 0 else -1]:
                    out = subprocess.check_output([
                        sys.executable, "-I", "-B", str(Path(__file__).resolve()), str(args.root),
                        "--samples", str(args.samples), "--worker", fp, variant], text=True)
                    device, rows = json.loads(out.strip().splitlines()[-1])
                    if previous and previous != device:
                        raise RuntimeError("GPU changed")
                    previous = device
                    for row in rows:
                        writer.writerow((device, fp, variant, i + 1, *row))
                    f.flush()
                    for case in GRIDS:
                        subset = [r for r in rows if r[0] == case]
                        t = median(r[-1] for r in subset)
                        print(fp, variant, i + 1, case, subset[0][2], t, "ns", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.rounds < 1 or not 1 <= args.samples <= 4096:
        parser.error("require positive rounds and 1..4096 samples")
    if args.worker:
        worker(args)
    elif not args.output:
        parser.error("provide a new CSV path")
    else:
        run(args)
