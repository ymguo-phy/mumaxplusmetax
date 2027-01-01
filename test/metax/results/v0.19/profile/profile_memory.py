"""CUDA FP32 and FP64 device allocations from CUPTI MEMORY2, in isolated processes.

Run bash profile_memory.sh SOURCE_DIR BUILD_ROOT NEW_CSV with the same
V18 and V19 builds used for compare_fft19.py. A row records one phase ending
at a synchronized checkpoint. Current and peak count device allocation
requests. Physical residency is not measured. Each phase includes its
opening balance in the peak. Split diagnostics describe the newest model
at the two construction checkpoints in each cold/warm cycle. Disk caching
is disabled. Capture the first process-local probe and subsequent reuse.
"""
import csv
import ctypes as ct
import gc
import json
import os
from pathlib import Path
import subprocess
import sys


GRIDS = [(96, 48, 12), (128, 64, 16), (128, 64, 8)]
POLICIES = [(version, mode) for version in ("V18", "V19")
            for mode in ("auto", "native", "tiled", "fused")]
DECISION = ("selected", "source", "inner_batch", "outer_batch", "extra_bytes",
            "pool_extra_bytes", "reused", "shared_workspace", "inner_workspace_bytes", "fft8")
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


def worker(so, src, build, fp, variant, mode, shape):
    for key in tuple(os.environ):
        if key.startswith("MUMAXPLUS_"):
            del os.environ[key]
    assert (variant, mode) in POLICIES and shape in GRIDS
    os.environ.update(MUMAXPLUS_FP_PRECISION=fp, MUMAXPLUS_FFT_CACHE="off")
    if mode != "auto":
        os.environ["MUMAXPLUS_FFT_SPLIT"] = mode
    binding = build / "CUDA" / variant / fp / "src/bindings"
    sys.path[:0] = [str(binding), str(src), str(src / "test/metax")]
    meter = Meter(so)
    import mumaxplus as mx
    from compare_volume15 import initial, DT
    assert Path(mx._cpp.__file__).resolve().parent == binding
    assert (mx.GPU_BACKEND, mx.GPU_VARIANT, mx.FP_PRECISION) == ("CUDA", variant, fp)
    device = mx._cpp.runtime_device()["name"]
    rows = []

    def checkpoint(phase, model=None):
        gc.collect()
        mx._cpp.synchronize()
        stats = mx._cpp.fft_plan_info()
        decision = ["", ""] + [0]*(len(DECISION)-3) + [""]
        if model is not None:
            info = mx._cpp.fft_split_info()
            assert info["requested"] == mode
            assert list(info["fft_xyz"]) == [2*i for i in shape]
            if variant == "V18":
                info["fft8"] = "legacy" if shape[2] == 8 and info["selected"] == "fused" else "none"
            decision = [int(info[k]) if k in ("reused", "shared_workspace") else info[k]
                        for k in DECISION]
        rows.append([phase, *meter.flush(), stats["users"], stats["saved_bytes"], *decision])

    def create():
        model = initial(mx, shape, warmups=0)
        model[1].demag_field._impl.exec()
        return model

    def step(model):
        model[2].steps(1, initial_timestep=DT)

    checkpoint("context")
    for phase in ("cold", "warm"):
        first = create()
        checkpoint(phase+"_one", first)
        second = create()
        checkpoint(phase+"_two", second)
        # Step both models sequentially, then release one and exercise
        # the survivor independently. No solver scratch enters _one or
        # _two until the second (pool-warm) pass.
        step(first)
        step(second)
        checkpoint(phase+"_pair_step")
        del first
        second[1].demag_field._impl.exec()
        checkpoint(phase+"_survivor")
        step(second)
        checkpoint(phase+"_survivor_step")
        del second
        checkpoint(phase+"_released")
    if meter.lib.memory_close():
        raise RuntimeError("CUPTI MEMORY2 disable failed")
    assert rows[1][1] > 0
    print(json.dumps([device, variant, rows]))


def collect(so, src, build, output):
    with output.open("x", newline="", encoding="utf-8") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(("device precision turn x y z variant policy phase allocs frees "
                      "allocated_bytes freed_bytes current_bytes peak_bytes users saved_bytes").split() + list(DECISION))
        for turn in range(1, N+1):
            for fp in ("SINGLE", "DOUBLE"):
                for shape in GRIDS:
                    for variant, mode in POLICIES[::1 if turn%2 else -1]:
                        line = subprocess.check_output([
                            sys.executable, "-I", "-B", __file__, so, src, build, fp, variant,
                            mode, *map(str, shape)], text=True)
                        device, actual, rows = json.loads(line.strip().splitlines()[-1])
                        assert actual == variant
                        out.writerows([device, fp, turn, *shape, variant, mode, *r] for r in rows)
                        f.flush()
                        print(turn, fp, *shape, variant, mode, rows[1][9], rows[1][5],
                              rows[2][5], flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    paths = [Path(arg).resolve() for arg in sys.argv[1:4]]
    if len(sys.argv) == 10:
        worker(*paths, *sys.argv[4:7], tuple(map(int, sys.argv[7:])))
    elif len(sys.argv) == 5:
        collect(*paths, Path(sys.argv[4]))
    else:
        sys.exit("Run bash profile_memory.sh SOURCE_DIR BUILD_ROOT NEW_CSV")
