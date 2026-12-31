"""Count actual CUDA tail kernels in fixed-step Dormand-Prince runs.

Build llg_activity.so first. ROOT contains the checkout in src and builds
in out/CUDA/V13/{SINGLE,DOUBLE}. Timing here excludes the FFT and host.
"""
import csv
import ctypes as ct
import json
import os
from pathlib import Path
import subprocess
import sys

NAMES = {1: "k_crop_field", 2: "k_llgtorque", 3: "k_crop_llg"}
STEPS = 8


class Event(ct.Structure):
    _fields_ = [("start", ct.c_uint64), ("end", ct.c_uint64), ("kind", ct.c_uint32)]


def capture(mx, lib, case, turn):
    from compare_device import initial
    world, magnet, _ = initial(mx, case)
    solver = world.timesolver
    sync = mx._cpp.synchronize
    spin = magnet.magnetization.eval()
    raw = []
    for enabled in ("0", "1")[::1 if turn % 2 else -1]:
        os.environ["MUMAXPLUS_FUSE_LLG"] = enabled
        magnet.magnetization = spin
        solver.steps(2, initial_timestep=1e-14)
        sync()
        if lib.activity_read(None, 0) < 0:
            raise RuntimeError("CUPTI warmup flush failed")
        events = (Event * 512)()
        solver.steps(STEPS, initial_timestep=1e-14)
        sync()
        n = lib.activity_read(events, len(events))
        if not 0 < n <= len(events):
            raise RuntimeError(f"Invalid event count {n}")
        events = sorted(events[:n], key=lambda e: e.start)
        kinds = [e.kind for e in events]
        expected = [3] if enabled == "1" else [1, 2]
        if kinds != expected * (6 * STEPS):
            raise RuntimeError(f"Unexpected tail sequence {case} {enabled} {kinds}")
        if any(a.end > b.start for a, b in zip(events, events[1:])):
            raise RuntimeError("Unexpected concurrent tails")
        _, y, x = magnet.demag_field.kernel.shape[-3:]
        for i, e in enumerate(events):
            raw.append([turn, case, x, y, enabled, 1 + i // len(expected),
                        NAMES[e.kind], e.start - events[0].start, e.end - e.start])
    return raw


def worker(root, fp):
    bindings = root / "out/CUDA/V13" / fp / "src/bindings"
    sys.path[:0] = [str(bindings), str(root / "src"), str(root / "src/test/metax")]
    for name in ("FFT_RANK", "FFT_PADDING", "FFT_TENSOR", "FFT_TUNE", "FUSE_LLG"):
        os.environ.pop("MUMAXPLUS_" + name, None)
    os.environ["MUMAXPLUS_FP_PRECISION"] = fp
    lib = ct.CDLL(str(Path(__file__).resolve().with_name("llg_activity.so")))
    lib.activity_read.argtypes = (ct.POINTER(Event), ct.c_int)
    if lib.activity_open():
        raise RuntimeError("CUPTI activity registration failed")
    import mumaxplus as mx
    device = mx._cpp.runtime_device()["name"]
    assert "5070 Ti" in device and Path(mx._cpp.__file__).resolve().parent == bindings
    assert (mx.GPU_BACKEND, mx.GPU_VARIANT, mx.FP_PRECISION) == ("CUDA", "V13", fp)
    rows = []
    for turn in range(1, 7):
        for case in ("film", "odd_film"):
            rows.extend(capture(mx, lib, case, turn))
    if lib.activity_close():
        raise RuntimeError("CUPTI shutdown failed")
    print(json.dumps((device, rows)))


def collect(root, output):
    with output.open("x", newline="", encoding="utf-8") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow("device precision turn case x y fused rhs kernel relative_start_ns duration_ns".split())
        for fp in ("SINGLE", "DOUBLE"):
            line = subprocess.check_output([sys.executable, "-I", "-B", __file__,
                                            str(root), "--worker", fp], text=True)
            device, rows = json.loads(line.strip().splitlines()[-1])
            out.writerows([device, fp, *r] for r in rows)
            print(fp, device, len(rows), "CUDA tail activities")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[2] == "--worker":
        worker(Path(sys.argv[1]).resolve(), sys.argv[3])
    elif len(sys.argv) == 3:
        collect(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))
    else:
        sys.exit("Usage: python profile_llg.py ROOT NEW_OUTPUT.csv")
