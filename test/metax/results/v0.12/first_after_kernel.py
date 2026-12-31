"""Isolate the first field after computing the spatial kernel (CUDA V12)."""
import csv
import gc
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter_ns


def worker(root, fp):
    bindings = root / "out/CUDA/V12" / fp / "src/bindings"
    sys.path[:0] = [str(bindings), str(root / "src")]
    os.environ.update(MUMAXPLUS_FP_PRECISION=fp, MUMAXPLUS_FFT_PADDING="smooth",
                      MUMAXPLUS_FFT_RANK="auto")
    import numpy as np
    import mumaxplus as mx
    assert (mx.GPU_BACKEND, mx.GPU_VARIANT, mx.FP_PRECISION) == ("CUDA", "V12", fp)
    assert Path(mx._cpp.__file__).resolve().parent == bindings
    assert "5070 Ti" in mx._cpp.runtime_device()["name"]
    sync = mx._cpp.synchronize
    rows = []
    for shape in ((512, 256, 1), (128, 64, 8)):
        world = mx.World((3e-9,) * 3)
        grid = mx.Grid(shape)
        magnet = mx.Ferromagnet(world, grid)
        magnet.msat = 8e5
        magnet.magnetization = (0.6, 0, 0.8)
        reference = None
        tol = 2e-5 if fp == "SINGLE" else 1e-11
        for i in range(4 + 66):
            for mode in ("complex", "auto")[::1 if i % 2 == 0 else -1]:
                os.environ["MUMAXPLUS_FFT_TENSOR"] = mode
                gc.collect()
                field = mx.StrayField(magnet, grid)
                # Force the kernel and its CPU copy outside the timed region.
                assert np.isfinite(field.kernel).all()
                sync()
                start = perf_counter_ns()
                field._impl.exec()
                sync()
                elapsed = perf_counter_ns() - start
                result = field.eval()
                if reference is None:
                    reference = result.copy()
                np.testing.assert_allclose(result, reference, atol=tol, rtol=tol)
                if i >= 4:
                    rows.append([fp, "x".join(map(str, shape)), mode, i-3, elapsed])
                del field
    print(json.dumps(rows))


def run(root, path):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["precision", "size_xyz", "mode", "sample", "first_after_kernel_ns"])
        for fp in ("SINGLE", "DOUBLE"):
            data = subprocess.check_output(
                [sys.executable, "-I", "-B", __file__, str(root), "--worker", fp], text=True)
            rows = json.loads(data)
            writer.writerows(rows)
            for shape in ("512x256x1", "128x64x8"):
                old, new = (median(t for _, grid, m, _, t in rows if grid == shape and m == mode)
                            for mode in ("complex", "auto"))
                print(fp, shape, old, new, old / new, flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[2] == "--worker":
        worker(Path(sys.argv[1]).resolve(), sys.argv[3])
    elif len(sys.argv) == 3:
        run(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))
    else:
        sys.exit("Usage: python first_after_kernel.py ROOT NEW_OUTPUT.csv")
