"""CUDA FP64 device allocations from CUPTI MEMORY2, in isolated processes.

Run bash profile_memory.sh SOURCE_DIR BUILD_ROOT NEW_CSV with the same
V15 and V16 builds used for compare_fft16.py. A row records one phase ending
at a synchronized checkpoint. Current and peak count device allocation
requests, not physical residency. The peak refers to the current phase.
"""
import csv
import ctypes as ct
import gc
import json
import os
from pathlib import Path
import subprocess
import sys


GRIDS = [(128, 64, 8), (96, 48, 12)]
MODES = [("V15", "legacy"), ("V16", "off"), ("V16", "shared"), ("V16", "auto")]
N = 3


class Event(ct.Structure):
    _fields_ = [("time", ct.c_uint64), ("address", ct.c_uint64), ("bytes", ct.c_uint64),
                ("context", ct.c_uint32), ("op", ct.c_uint32)]


class Meter:
    def __init__(self, so):
        self.lib = ct.CDLL(str(so))
        self.lib.memory_read.argtypes = (ct.POINTER(Event), ct.c_int)
        status = self.lib.memory_open()
        if status:
            raise RuntimeError(f"CUPTI MEMORY2 unavailable: {status}")
        self.live = {}

    def flush(self):
        data = (Event * 4096)()
        n = self.lib.memory_read(data, len(data))
        if n < 0:
            raise RuntimeError(f"Invalid or dropped MEMORY2 records: {n}")
        na, nf, alloc, free = 0, 0, 0, 0
        peak = sum(self.live.values())
        for e in sorted(data[:n], key=lambda v: v.time):
            key = e.context, e.address
            if e.op == 1:
                assert key not in self.live and e.bytes
                self.live[key] = e.bytes
                na += 1
                alloc += e.bytes
                peak = max(peak, sum(self.live.values()))
            else:
                assert e.op == 2 and key in self.live
                size = self.live.pop(key)
                assert e.bytes in (0, size)
                nf += 1
                free += size
        return [na, nf, alloc, free, sum(self.live.values()), peak]


def worker(so, src, build, variant, mode, shape):
    for key in tuple(os.environ):
        if key.startswith("MUMAXPLUS_"):
            del os.environ[key]
    os.environ.update(MUMAXPLUS_FP_PRECISION="DOUBLE", MUMAXPLUS_FFT_TUNE="off",
                      MUMAXPLUS_FFT_CACHE="off")
    if mode not in ("legacy", "auto"):
        os.environ["MUMAXPLUS_FFT_PLAN"] = mode
    binding = build / "CUDA" / variant / "DOUBLE/src/bindings"
    sys.path[:0] = [str(binding), str(src), str(src / "test/metax")]
    meter = Meter(so)
    import mumaxplus as mx
    from compare_volume15 import initial
    assert Path(mx._cpp.__file__).resolve().parent == binding
    assert (mx.GPU_BACKEND, mx.GPU_VARIANT, mx.FP_PRECISION) == ("CUDA", variant, "DOUBLE")
    device = mx._cpp.runtime_device()["name"]
    rows = []

    def checkpoint(phase):
        gc.collect()
        mx._cpp.synchronize()
        stats = mx._cpp.fft_plan_info() if variant == "V16" else {}
        rows.append([phase, *meter.flush(), stats.get("users", 0), stats.get("saved_bytes", 0)])

    def create():
        world, magnet, _ = initial(mx, shape, warmups=0)
        magnet.demag_field._impl.exec()
        return world, magnet

    checkpoint("context")
    for phase in ("cold", "warm"):
        first = create()
        checkpoint(phase+"_one")
        second = create()
        checkpoint(phase+"_two")
        del first
        second[1].demag_field._impl.exec()
        checkpoint(phase+"_survivor")
        del second
        checkpoint(phase+"_released")
    if meter.lib.memory_close():
        raise RuntimeError("CUPTI MEMORY2 disable failed")
    assert rows[1][1] > 0
    print(json.dumps([device, rows]))


def collect(so, src, build, output):
    with output.open("x", newline="", encoding="utf-8") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(("device precision turn x y z variant policy phase allocs frees "
                      "allocated_bytes freed_bytes current_bytes peak_bytes users saved_bytes").split())
        for turn in range(1, N+1):
            for shape in GRIDS:
                for variant, mode in MODES[::1 if turn%2 else -1]:
                    line = subprocess.check_output([sys.executable, "-I", "-B", __file__, so,
                                                    src, build, variant, mode, *map(str, shape)],
                                                   text=True)
                    device, rows = json.loads(line.strip().splitlines()[-1])
                    out.writerows([device, "DOUBLE", turn, *shape, variant, mode, *r] for r in rows)
                    print(turn, *shape, variant, mode, rows[1][5], rows[2][5], flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    paths = [Path(arg).resolve() for arg in sys.argv[1:4]]
    if len(sys.argv) == 9:
        worker(*paths, *sys.argv[4:6], tuple(map(int, sys.argv[6:])))
    elif len(sys.argv) == 5:
        collect(*paths, Path(sys.argv[4]))
    else:
        sys.exit("Run bash profile_memory.sh SOURCE_DIR BUILD_ROOT NEW_CSV")
