"""Compare two identical short trajectories at a physically meaningful time."""
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

SAMPLES = (0, 1, 8, 32, 64, 128, 256)
DT = 1e-13


def simulate(root, variant, fp, out):
    bindings = root / "out/CUDA" / variant / fp / "src/bindings"
    sys.path[:0] = [str(bindings), str(root / "src")]
    os.environ["MUMAXPLUS_FP_PRECISION"] = fp
    for var in ("FFT_TENSOR", "FFT_RANK", "FFT_PADDING", "FFT_TUNE", "FUSE_LLG"):
        os.environ.pop("MUMAXPLUS_" + var, None)
    import mumaxplus as mx
    assert (mx.GPU_BACKEND, mx.GPU_VARIANT, mx.FP_PRECISION) == ("CUDA", variant, fp)
    assert Path(mx._cpp.__file__).resolve().parent == bindings
    assert "5070 Ti" in mx._cpp.runtime_device()["name"]
    w = mx.World((3e-9, 3e-9, 1e-9))
    w.bias_magnetic_field = (0.0, 0.0, 0.1)
    m = mx.Ferromagnet(w, mx.Grid((513, 257, 1)))
    m.alpha, m.gamma, m.aex, m.msat = 0.05, 1.7595e11, 13e-12, 8e5
    y, x = np.ogrid[:257, :513]
    phase = 2 * np.pi * (x / 513 + y / 257)
    u = np.stack((np.cos(phase) + 0.3, np.sin(phase), 0.2 + 0.1*np.sin(2*phase)))[:, None]
    m.magnetization = u / np.linalg.norm(u, axis=0)
    s = w.timesolver
    s.set_method("DormandPrince")
    s.adaptive_timestep = False
    states, energies, times = [], [], []
    n = 0
    for target in SAMPLES:
        if target > n:
            s.steps(target - n, initial_timestep=DT)
        n = target
        times.append(s.time)
        states.append(m.magnetization.eval())
        energies.append(m.total_energy())
    if variant == "V13":
        chosen, = mx._cpp.fft_tuning_info()
        assert chosen["shape_xy"] == (513, 257)
        print(fp, chosen)
    np.savez(out, m=states, e=energies, t=times)


def compare(root, output):
    with tempfile.TemporaryDirectory() as tmp, output.open("x", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["precision", "step", "time_s", "energy_v12_J", "energy_v13_J",
                      "peak_scaled_energy_error", "max_abs_m", "max_norm_error"])
        for fp, tol in (("SINGLE", 2e-5), ("DOUBLE", 1e-11)):
            for v in ("V12", "V13"):
                subprocess.run([sys.executable, "-I", "-B", __file__, str(root),
                                v, fp, str(Path(tmp)/(v+".npz"))], check=True)
            with np.load(Path(tmp)/"V12.npz") as a, np.load(Path(tmp)/"V13.npz") as b:
                for d in (a, b):
                    assert all(np.isfinite(d[k]).all() for k in ("m", "e", "t"))
                    np.testing.assert_allclose(d["t"], np.array(SAMPLES)*DT, atol=0, rtol=tol)
                np.testing.assert_array_equal(a["t"], b["t"])
                peak = np.max(abs(a["e"]))
                for i, step in enumerate(SAMPLES):
                    dm = np.max(abs(a["m"][i] - b["m"][i]))
                    de = abs(a["e"][i] - b["e"][i]) / peak
                    norm = np.max(abs(np.linalg.norm(b["m"][i], axis=0)-1))
                    assert max(dm, de, norm) <= tol, (fp, step, dm, de, norm)
                    out.writerow([fp, step, a["t"][i], a["e"][i], b["e"][i], de, dm, norm])


if __name__ == "__main__":
    if len(sys.argv) == 5:
        simulate(Path(sys.argv[1]).resolve(), *sys.argv[2:])
    elif len(sys.argv) == 3:
        compare(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))
    else:
        sys.exit("Usage: python trajectory.py ROOT NEW_OUTPUT.csv")
