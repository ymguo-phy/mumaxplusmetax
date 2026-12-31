"""CUDA-only end-to-end V13/V14 3-D fixed-step comparison and CSV check."""
import argparse
import csv
import io
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
SHAPES = ((128, 64, 8), (96, 48, 12))
VARIANTS = ("V13", "V14")
PRECISIONS = ("SINGLE", "DOUBLE")


def worker(root, variant, fp, target):
    import numpy as np
    bindings = root / "out/CUDA" / variant / fp / "src/bindings"
    sys.path[:0] = [str(bindings), str(root / "src")]
    for var in ("FFT_TENSOR", "FFT_RANK", "FFT_PADDING", "FFT_TUNE", "FUSE_LLG",
                "FFT_VOLUME", "FFT_CACHE"):
        os.environ.pop("MUMAXPLUS_" + var, None)
    os.environ["MUMAXPLUS_FP_PRECISION"] = fp
    import mumaxplus as mx
    assert (mx.GPU_BACKEND, mx.GPU_VARIANT, mx.FP_PRECISION) == ("CUDA", variant, fp)
    assert Path(mx._cpp.__file__).resolve().parent == bindings
    assert "5070 Ti" in mx._cpp.runtime_device()["name"]
    sync = mx._cpp.synchronize
    with target.open("wb") as f:
        for nx, ny, nz in SHAPES:
            w = mx.World((3e-9,) * 3)
            w.bias_magnetic_field = (0, 0, 0.1)
            m = mx.Ferromagnet(w, mx.Grid((nx, ny, nz)))
            m.alpha, m.gamma, m.aex, m.msat = 0.05, 1.7595e11, 13e-12, 8e5
            z, y, x = np.ogrid[:nz, :ny, :nx]
            phase = 2*np.pi * (x/nx + y/ny + z/nz)
            u = np.stack((np.cos(phase)+0.3, np.sin(phase), 0.2 + 0.1*np.sin(2*phase)))
            m.magnetization = u / np.linalg.norm(u, axis=0)
            s = w.timesolver
            s.set_method("DormandPrince")
            s.adaptive_timestep = False
            s.steps(2, initial_timestep=1e-14)
            for sample in range(11):
                sync()
                start = time.perf_counter_ns()
                s.steps(1, initial_timestep=1e-14)
                sync()
                us = (time.perf_counter_ns()-start) / 1000
                np.save(f, [us, float(m.total_energy()), s.time], allow_pickle=False)
                np.save(f, m.magnetization.eval(), allow_pickle=False)


def compare(root, path):
    import numpy as np
    with tempfile.TemporaryDirectory() as work, path.open("x", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow("precision round first x y z sample v13_us v14_us max_abs_m relative_energy".split())
        for fp in PRECISIONS:
            tol = 2e-5 if fp == "SINGLE" else 1e-11
            for i in range(6):
                order = VARIANTS[::1 if i % 2 == 0 else -1]
                for v in order:
                    subprocess.run([sys.executable, "-I", "-B", __file__, "--root", str(root),
                                    "--worker", v, fp, str(Path(work)/v)], check=True)
                with (Path(work)/"V13").open("rb") as a, (Path(work)/"V14").open("rb") as b:
                    for shape in SHAPES:
                        for j in range(11):
                            ta, tb = [np.load(p, allow_pickle=False) for p in (a, b)]
                            x, y = [np.load(p, allow_pickle=False) for p in (a, b)]
                            assert x.shape == y.shape == (3, *reversed(shape))
                            assert np.isfinite(x).all() and np.isfinite(y).all()
                            assert ta[2] == tb[2] and ta[1] != 0
                            dm, de = np.max(abs(x-y)), abs((ta[1]-tb[1])/ta[1])
                            assert dm <= tol and de <= tol
                            out.writerow([fp, i+1, order[0], *shape, j+1, ta[0], tb[0], dm, de])
                f.flush()
                print(fp, i+1, flush=True)


def audit(path, write):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 264
    stream = io.StringIO(newline="")
    out = csv.writer(stream, lineterminator="\n")
    out.writerow("precision x y z v13_us v14_us speedup wins max_abs_m max_relative_energy".split())
    for fp in PRECISIONS:
        for shape in SHAPES:
            sub = [r for r in rows if r["precision"] == fp
                   and tuple(int(r[k]) for k in "xyz") == shape]
            assert len(sub) == 66
            wins = 0
            for i in range(6):
                g = [r for r in sub if int(r["round"]) == i+1]
                assert [int(r["sample"]) for r in g] == list(range(1, 12))
                assert all(r["first"] == VARIANTS[i % 2] for r in g)
                wins += median(float(r["v13_us"]) for r in g) > median(float(r["v14_us"]) for r in g)
            for r in sub:
                for key in ("v13_us", "v14_us"):
                    assert 0 < float(r[key]) < math.inf
                for key in ("max_abs_m", "relative_energy"):
                    assert 0 <= float(r[key]) <= (2e-5 if fp == "SINGLE" else 1e-11)
            a, b = [median(float(r[k]) for r in sub) for k in ("v13_us", "v14_us")]
            out.writerow([fp, *shape, a, b, a/b, wins, max(float(r["max_abs_m"]) for r in sub),
                          max(float(r["relative_energy"]) for r in sub)])
    summary = path.with_name("step-summary.csv")
    if write:
        summary.write_bytes(stream.getvalue().encode())
    assert summary.read_bytes() == stream.getvalue().encode()
    print("Verified 264 pairs of CUDA 3-D steps")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path)
    p.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    if args.worker:
        variant, fp, target = args.worker
        worker(args.root.resolve(), variant, fp, Path(target))
    elif args.root and args.output:
        compare(args.root.resolve(), args.output)
        audit(args.output, True)
    elif not args.root and not args.output:
        audit(HERE / "steps.csv", False)
    else:
        p.error("Use --root with --output, or no arguments for an offline check")
