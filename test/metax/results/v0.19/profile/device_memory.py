"""FP32 free-device-memory snapshots on V18/V19. Use Python -I -B.

Run device_memory.py SOURCE BUILD METAX NEW.json after verify.sh. The
measurements are whole-device free-memory differences at synchronization
points. Do not infer process allocation peaks from this experiment.
"""
import ctypes as ct
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys

CASES = [(96, 48, 12, "auto"), (128, 64, 16, "auto"),
         (128, 64, 8, "auto"), (128, 64, 16, "fused")]
PHASES = ["baseline", "one", "two", "pair_step", "survivor", "released"]
REPEATS = 3


def order(turn):
    return ("V18", "V19") if turn % 2 else ("V19", "V18")


def worker(src, build, backend, variant, case):
    for k in tuple(os.environ):
        if k.startswith("MUMAXPLUS_"):
            del os.environ[k]
    *shape, policy = CASES[case]
    os.environ.update(MUMAXPLUS_FP_PRECISION="SINGLE", MUMAXPLUS_FFT_CACHE="off",
                      MUMAXPLUS_FFT_SPLIT=policy, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    lib = build / backend / variant / "SINGLE/src/bindings"
    sys.path[:0] = [str(lib), str(src), str(src / "test/metax")]
    import mumaxplus as mx
    import numpy as np
    from compare_volume15 import initial, DT
    assert (mx.GPU_BACKEND, mx.GPU_VARIANT, mx.FP_PRECISION) == (backend, variant, "SINGLE")
    assert Path(mx._cpp.__file__).resolve().parent == lib
    name = mx._cpp.runtime_device()["name"]
    metax = backend == "METAX"
    if metax:
        assert "C550" in name
        query = ct.CDLL("libmcruntime.so").mcMemGetInfo
    else:
        query = ct.CDLL("libcudart.so.12").cudaMemGetInfo
    query.restype = ct.c_int
    query.argtypes = [ct.POINTER(ct.c_size_t)] * 2
    points = []

    def sample():
        mx._cpp.synchronize()
        free, total = ct.c_size_t(), ct.c_size_t()
        if query(ct.byref(free), ct.byref(total)) != 0:
            raise RuntimeError("Memory query failed")
        points.append([free.value, total.value])

    def create(grid):
        model = initial(mx, tuple(grid), warmups=0)
        a = model[1].demag_field.eval()
        assert np.isfinite(a).all()
        return model

    warm = create((16, 8, 4))
    del warm
    gc.collect()
    sample()
    first = create(shape)
    choice = mx._cpp.fft_split_info()
    sample()
    second = create(shape)
    other = mx._cpp.fft_split_info()
    sample()
    for model in (first, second):
        model[2].steps(1, initial_timestep=DT)
    del model
    sample()
    a, b = first[1].magnetization.eval(), second[1].magnetization.eval()
    delta = float(np.max(np.abs(a-b)))
    del first
    gc.collect()
    second[1].demag_field._impl.exec()
    sample()
    del second
    gc.collect()
    sample()
    print(json.dumps(dict(device=name, variant=variant, case=case, points=points,
                          selected=choice["selected"], reused=other["reused"],
                          shared=choice["shared_workspace"], error=delta), allow_nan=False))


def validate(data):
    assert data["cases"] == [list(x) for x in CASES] and data["phases"] == PHASES
    assert data["backend"] in ("METAX", "CUDA") and data["precision"] == "SINGLE"
    records = data["records"]
    assert len(records) == 2*REPEATS*len(CASES)
    it = iter(records)
    for t in range(1, REPEATS+1):
        for i, case in enumerate(CASES):
            for variant in order(t):
                x = next(it)
                assert (x["turn"], x["case"], x["variant"]) == (t, i, variant)
                assert x["device"] == records[0]["device"]
                if data["backend"] == "METAX":
                    assert "C550" in x["device"]
                assert math.isfinite(x["error"]) and 0 <= x["error"] <= 2e-5
                assert len(x["points"]) == len(PHASES)
                assert all(0 < free <= total == x["points"][0][1] for free, total in x["points"])
                assert x["selected"] in ("native", "tiled", "strided", "fused")
                if case[-1] == "fused":
                    assert x["selected"] == "fused"
                if variant == "V18" or x["selected"] == "native":
                    assert not x["reused"] and not x["shared"]
    return len(records)


def collect(src, build, backend, output):
    rows = []
    for turn in range(1, REPEATS+1):
        for case in range(len(CASES)):
            for variant in order(turn):
                cmd = [sys.executable, "-I", "-B", __file__, src, build, backend, variant, str(case)]
                row = json.loads(subprocess.check_output(cmd, text=True, timeout=75).splitlines()[-1])
                rows.append(dict(turn=turn, **row))
    data = dict(backend=backend, precision="SINGLE", cases=list(map(list, CASES)),
                phases=PHASES, records=rows)
    print("FP32_MEMORY_PASS", validate(data))
    with output.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) not in (5, 6):
        sys.exit(__doc__)
    src, build = [Path(p).resolve() for p in sys.argv[1:3]]
    backend = sys.argv[3]
    assert backend in ("METAX", "CUDA")
    if len(sys.argv) == 6:
        worker(src, build, backend, sys.argv[4], int(sys.argv[5]))
    else:
        collect(src, build, backend, Path(sys.argv[4]))
