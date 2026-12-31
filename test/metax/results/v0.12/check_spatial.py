"""Compare all six spatial tensor components in two isolated CUDA builds."""
import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

SHAPES = ((512, 256, 1), (513, 257, 1), (128, 64, 8), (262144, 1, 1))
COMPONENTS = ("xx", "yy", "zz", "xy", "xz", "yz")


def run(root, precision, variant, folder):
    src = root / "src"
    bindings = root / "out/CUDA" / variant / precision / "src/bindings"
    sys.path[:0] = [str(bindings), str(src)]
    os.environ.update(MUMAXPLUS_FP_PRECISION=precision, MUMAXPLUS_FFT_PADDING="smooth")
    import mumaxplus as mx
    assert (mx.GPU_BACKEND, mx.GPU_VARIANT, mx.FP_PRECISION) == ("CUDA", variant, precision)
    assert Path(mx._cpp.__file__).resolve().parent == bindings
    assert "5070 Ti" in mx._cpp.runtime_device()["name"]
    for index, size in enumerate(SHAPES):
        w = mx.World((2e-9, 2.3e-9, 1.5e-9))
        m = mx.Ferromagnet(w, mx.Grid(size))
        kernel = mx.StrayField(m, m.grid).kernel
        assert np.isfinite(kernel).all()
        np.save(folder / f"{variant}-{index}.npy", kernel, allow_pickle=False)


def compare(args):
    with tempfile.TemporaryDirectory() as tmp, args.output.open("x", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["precision", "size_xyz", "fft_xyz", "component",
                      "count", "unequal", "max_abs_diff"])
        for fp in ("SINGLE", "DOUBLE"):
            for v in ("V11", "V12"):
                subprocess.run([sys.executable, "-I", "-B", str(Path(__file__).resolve()),
                                str(args.root), "--worker", fp, v, tmp], check=True)
            for i, shape in enumerate(SHAPES):
                a, b = [np.load(Path(tmp) / f"{v}-{i}.npy", allow_pickle=False)
                        for v in ("V11", "V12")]
                assert a.shape == b.shape and len(a) == 6 and a.dtype == b.dtype
                for label, old, new in zip(COMPONENTS, a, b):
                    err = np.max(np.abs(old-new))
                    limit = (2e-5 if fp == "SINGLE" else 1e-11) * np.max(np.abs(old))
                    assert err <= limit, (fp, shape, label, err, limit)
                    out.writerow([fp, "x".join(map(str, shape)),
                                  "x".join(map(str, old.shape[::-1])), label,
                                  old.size, np.count_nonzero(old != new), float(err)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=lambda p: Path(p).resolve())
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        fp, variant, folder = args.worker
        run(args.root, fp, variant, Path(folder))
    elif args.output:
        compare(args)
    else:
        parser.error("provide a new results CSV")
