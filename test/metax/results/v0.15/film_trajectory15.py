"""Independent CUDA trajectory check for V14 and V15 using matched FFT shapes.

Run with Python 3.12, the project's Python dependencies and both built variants:
    python film_trajectory15.py SOURCE_ROOT BUILD_ROOT NEW_OUTPUT.csv
"""
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

SAMPLES = (0, 1, 8, 32, 64, 128, 192, 256)
DT = 1.0e-13
GRIDS = [(512, 256), (513, 257)]


def simulate(src, build, variant, precision, dest):
    for key in list(os.environ):
        if key.startswith(("MUMAXPLUS_FFT_", "MUMAXPLUS_FUSE_", "MUMAXPLUS_VOLUME_")):
            del os.environ[key]
    os.environ.update(MUMAXPLUS_FP_PRECISION=precision, MUMAXPLUS_FFT_PADDING="smooth",
                      MUMAXPLUS_FFT_CACHE="off", MUMAXPLUS_FFT_TUNE="off")
    bindings = Path(build)/"CUDA"/variant/precision/"src/bindings"
    sys.path[:0] = [str(bindings), src]
    import mumaxplus as mx
    assert mx.GPU_BACKEND == "CUDA" and mx.GPU_VARIANT == variant and mx.FP_PRECISION == precision
    assert Path(mx._cpp.__file__).resolve().parent == bindings
    for nx, ny in GRIDS:
        world = mx.World((3e-9,)*3)
        world.bias_magnetic_field = (0, 0, 0.1)
        m = mx.Ferromagnet(world, mx.Grid((nx, ny, 1)))
        m.enable_demag = True
        m.msat, m.aex, m.alpha, m.gamma = 8e5, 13e-12, 0.05, 1.7595e11
        y, x = np.ogrid[:ny, :nx]
        phase = 2*np.pi*(x/nx + y/ny)
        u = np.stack((np.cos(phase)+0.3, np.sin(phase), 0.2+0.1*np.sin(2*phase)))[:, None]
        m.magnetization = u/np.linalg.norm(u, axis=0)
        solver = world.timesolver
        solver.set_method("DormandPrince")
        solver.adaptive_timestep = False
        old = 0
        for step in SAMPLES:
            if step:
                solver.steps(step-old, initial_timestep=DT)
            old = step
            np.savez(Path(dest)/f"{variant}-{nx}-{step}.npz",
                     time_s=solver.time, m=m.magnetization.eval(), demag=m.demag_field.eval(),
                     energy=m.total_energy(), grid=m.demag_field.kernel.shape[-3:][::-1],
                     gpu=mx._cpp.runtime_device()["name"])


def check(src, build, out):
    records = []
    with tempfile.TemporaryDirectory() as dest:
        for precision, tol in (("SINGLE", 2e-5), ("DOUBLE", 1e-11)):
            for variant in ("V14", "V15"):
                subprocess.run([sys.executable, "-I", "-B", __file__, str(Path(src).resolve()),
                                str(Path(build).resolve()), variant, precision, dest], check=True)
            for nx, ny in GRIDS:
                peak = max(abs(float(np.load(Path(dest)/f"V14-{nx}-{step}.npz")["energy"]))
                           for step in SAMPLES)
                assert peak > 0 and np.isfinite(peak)
                for step in SAMPLES:
                    with np.load(Path(dest)/f"V14-{nx}-{step}.npz") as a, np.load(Path(dest)/f"V15-{nx}-{step}.npz") as b:
                        np.testing.assert_array_equal(a["grid"], b["grid"])
                        assert str(a["gpu"]) == str(b["gpu"])
                        assert a["time_s"] == b["time_s"]
                        np.testing.assert_allclose(a["time_s"], step*DT, rtol=tol, atol=0)
                        dm = float(np.max(abs(a["m"] - b["m"])))
                        db = float(np.max(abs(a["demag"] - b["demag"])))
                        de = abs(float(a["energy"]) - float(b["energy"]))/peak
                        norm = max(float(np.max(abs(np.linalg.norm(c["m"],axis=0)-1))) for c in (a,b))
                        assert all(np.isfinite(x) and x <= tol for x in (dm, db, de, norm)), (dm,db,de,norm)
                        records.append((str(a["gpu"]), precision, nx, ny, *a["grid"][:2],
                                        step, float(a["time_s"]), dm, db, de, norm))
    with Path(out).open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("gpu","precision","nx","ny","fft_nx","fft_ny","step","time_s",
                         "max_abs_m","max_abs_demag_T","peak_scaled_energy_error","max_norm_error"))
        writer.writerows(records)
    print(len(records), "matched checkpoints")


if __name__ == "__main__":
    if len(sys.argv) == 6:
        simulate(*sys.argv[1:])
    elif len(sys.argv) == 4:
        check(*sys.argv[1:])
    else:
        sys.exit(__doc__)
