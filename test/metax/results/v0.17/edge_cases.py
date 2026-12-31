"""Additional CUDA checks of V17 decomposition boundaries, outside timed runs.

Set PYTHONPATH to the V17 extension directory and source root. Redirect stdout
to a fresh CSV, once per precision. Deliberately use nonuniform magnetization.
"""
import csv
import os
import sys

import numpy as np

for key in list(os.environ):
    if key.startswith("MUMAXPLUS_FFT_"):
        del os.environ[key]
os.environ["MUMAXPLUS_FFT_CACHE"] = os.environ["MUMAXPLUS_FFT_TUNE"] = "off"
import mumaxplus as mx

assert (mx.GPU_VARIANT, mx.GPU_BACKEND) == ("V17", "CUDA")
device = mx._cpp.runtime_device()["name"]
rng = np.random.default_rng(1701)
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow("device precision x y z request selected source field_abs_T max_abs_T".split())
tol = 2e-5 if mx.FP_PRECISION == "SINGLE" else 1e-11


def solve(shape, state, mode):
    os.environ["MUMAXPLUS_FFT_SPLIT"] = mode
    w = mx.World((2.5e-9, 3.5e-9, 4e-9))
    m = mx.Ferromagnet(w, mx.Grid(shape, origin=(-4, 6, 2)))
    m.msat, m.magnetization = 8e5, state
    field = m.demag_field.eval()
    info = mx._cpp.fft_split_info()
    assert info["requested"] == mode
    assert tuple(info["fft_xyz"]) == tuple(2*i if i > 3 else 2*i-1 for i in shape)
    assert np.isfinite(field).all() and np.any(field)
    return field, info


def run(shape, valid):
    state = rng.normal(size=(3, *shape[::-1]))
    state /= np.linalg.norm(state, axis=0)
    ref, check = solve(shape, state, "native")
    assert check["selected"] == "native"
    for key in ("tiled", "strided", "fused"):
        field, info = solve(shape, state, key)
        ok = valid and (key != "fused" or shape[2] == 8)
        assert (info["selected"], info["source"]) == (
            (key, "forced") if ok else ("native", "fallback"))
        diff = np.max(np.abs(ref-field))
        assert diff <= tol
        out.writerow([device, mx.FP_PRECISION, *shape, key, info["selected"],
                      info["source"], np.max(np.abs(ref)), diff])


for grid in [(4,4,1), (30,15,1), (32,9,1), (45,25,1), (2048,128,1),
             (256,1024,1), (4,4,4), (8,9,5), (9,5,8), (15,6,8),
             (25,27,8), (30,15,9), (81,45,10), (20,15,25), (128,64,32)]:
    run(grid, True)

# Smooth dimensions, but too few or too many layers, a long lateral axis,
# too many cells, or an axis containing factor 7.
for grid in [(32,32,3), (8,4,36), (2160,4,1), (4,1080,1),
             (144,64,32), (42,25,8)]:
    run(grid, False)
