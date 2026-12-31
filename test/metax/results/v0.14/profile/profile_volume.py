"""CUPTI timings of volume padding, multiplication and cropping on CUDA."""
import csv
import ctypes as ct
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

SIZES = ((128, 64, 8), (96, 48, 12))
SAMPLES = 32


class Event(ct.Structure):
    _fields_ = [("start", ct.c_uint64), ("end", ct.c_uint64), ("kind", ct.c_uint32)]


def capture(mx, lib, size, mode, turn):
    os.environ["MUMAXPLUS_FFT_VOLUME"] = mode
    world = mx.World((3e-9,) * 3)
    magnet = mx.Ferromagnet(world, mx.Grid(size))
    magnet.msat = 8e5
    nx, ny, nz = size
    z, y, x = np.ogrid[:nz, :ny, :nx]
    phase = 2 * np.pi * (x / nx + y / ny + z / nz)
    vec = np.stack((np.cos(phase) + 0.3, np.sin(phase), 0.2 + 0.1*np.sin(2*phase)))
    magnet.magnetization = vec / np.linalg.norm(vec, axis=0)
    field = magnet.demag_field
    execute, sync = field._impl.exec, mx._cpp.synchronize
    for _ in range(8):
        execute()
    sync()
    if lib.activity_read(None, 0) < 0:
        raise RuntimeError("Failed to flush warmup activities")
    batch = (Event * (3*SAMPLES))()
    for _ in range(SAMPLES):
        execute()
    sync()
    n = lib.activity_read(batch, len(batch))
    if n != len(batch):
        raise RuntimeError(f"Unexpected activity count {n}")
    events = sorted(batch, key=lambda e: e.start)
    expect = [4, 5, 6] if mode == "auto" else [1, 2, 3]
    if [r.kind for r in events] != expect * SAMPLES:
        raise RuntimeError(f"Unexpected padding/multiply/crop dispatch {mode} {size}")
    if any(a.end > b.start for a, b in zip(events, events[1:])):
        raise RuntimeError("Overlapping kernels")
    return [[turn, *size, mode, i//3+1, events[i].start - events[0].start,
             *(r.end-r.start for r in events[i:i+3])] for i in range(0, len(events), 3)]


def worker(root, fp):
    bindings = root / "out/CUDA/V14" / fp / "src/bindings"
    sys.path[:0] = [str(bindings), str(root / "src")]
    for name in ("FFT_RANK", "FFT_PADDING", "FFT_TENSOR", "FFT_TUNE", "FUSE_LLG"):
        os.environ.pop("MUMAXPLUS_" + name, None)
    os.environ["MUMAXPLUS_FP_PRECISION"] = fp
    lib = ct.CDLL(str(Path(__file__).resolve().with_name("volume_activity.so")))
    lib.activity_read.argtypes = (ct.POINTER(Event), ct.c_int)
    if lib.activity_open():
        raise RuntimeError("CUPTI registration failed")
    import mumaxplus as mx
    device = mx._cpp.runtime_device()["name"]
    assert "5070 Ti" in device and Path(mx._cpp.__file__).resolve().parent == bindings
    assert (mx.GPU_BACKEND, mx.GPU_VARIANT, mx.FP_PRECISION) == ("CUDA", "V14", fp)
    rows = []
    for turn in range(1, 7):
        for size in SIZES:
            for mode in ("off", "auto")[::1 if turn % 2 else -1]:
                rows.extend(capture(mx, lib, size, mode, turn))
    if lib.activity_close():
        raise RuntimeError("CUPTI shutdown failed")
    print(json.dumps((device, rows)))


def collect(root, output):
    with output.open("x", newline="", encoding="utf-8") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow("device precision turn x y z mode sample start_ns pad_ns tensor_ns crop_ns".split())
        for fp in ("SINGLE", "DOUBLE"):
            line = subprocess.check_output([sys.executable, "-I", "-B", __file__,
                                            str(root), "--worker", fp], text=True)
            device, rows = json.loads(line.strip().splitlines()[-1])
            out.writerows([device, fp, *r] for r in rows)
            print(fp, device, 3*len(rows), "CUDA activities")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[2] == "--worker":
        worker(Path(sys.argv[1]).resolve(), sys.argv[3])
    elif len(sys.argv) == 3:
        collect(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))
    else:
        sys.exit("Usage: python profile_volume.py ROOT NEW_OUTPUT.csv")
