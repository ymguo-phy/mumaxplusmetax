"""Independent-process V14 cold, warm and automatic-policy measurements.

Each round uses a fresh directory. The two full-budget processes share
one disk entry. The auto process starts with a separate empty directory.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = Path(__file__).resolve().parent


def worker(args):
    bindings = (args.build / args.backend / "V14" / args.precision / "src/bindings").resolve()
    sys.path[:0] = [str(bindings), str(HERE.parents[1]), str(HERE)]
    os.environ["MUMAXPLUS_FP_PRECISION"] = args.precision
    import mumaxplus as mx
    from compare_device import initial
    if ((mx.GPU_BACKEND, mx.GPU_VARIANT, mx.FP_PRECISION) != (args.backend, "V14", args.precision)
            or Path(mx._cpp.__file__).resolve().parent != bindings):
        raise RuntimeError("Unexpected extension")
    device = mx._cpp.runtime_device()
    if os.getenv("MUMAXPLUS_EXPECT_DEVICE", "").casefold() not in device["name"].casefold():
        raise RuntimeError("Unexpected device")
    # Warm up the runtime on a regular grid, without searching the target.
    w, m, _ = initial(mx, "film")
    m.demag_field._impl.exec()
    mx._cpp.synchronize()
    if mx._cpp.fft_tuning_info():
        raise RuntimeError("Unexpected entry before the first irregular film")
    t0 = time.perf_counter_ns()
    world, film, _ = initial(mx, "odd_film")
    field = film.demag_field
    field._impl.exec()
    mx._cpp.synchronize()
    first = (time.perf_counter_ns() - t0) / 1e6
    info, = mx._cpp.fft_tuning_info()
    if info["selected_xy"] != field.kernel.shape[-2:][::-1] or first < info["elapsed_ms"]:
        raise RuntimeError("Inconsistent grid or timing")
    result = field.eval()
    if not np.isfinite(result).all() or not np.any(result):
        raise RuntimeError("Invalid output field")
    np.save(args.worker.with_suffix(".npy"), result, allow_pickle=False)
    payload = dict(device=device, first_use_ms=first, fft=info)
    args.worker.write_text(json.dumps(payload, allow_nan=False))


def compare(args):
    data = dict(variant="V14", backend=args.backend, precision=args.precision, rounds=[])
    tol = 2e-5 if args.precision == "SINGLE" else 1e-11
    for i in range(3):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            runs, fields = {}, {}
            # A warm test must follow its cold writer. Rotate the independent
            # auto trial to avoid always measuring it at the end.
            order = ["cold", "warm"]
            order.insert(i, "auto")
            for name in order:
                marker = root / (name + ".json")
                env = os.environ.copy()
                for key in ("FFT_RANK", "FFT_PADDING", "FFT_TENSOR", "FFT_VOLUME", "FUSE_LLG"):
                    env.pop("MUMAXPLUS_" + key, None)
                env["MUMAXPLUS_FFT_TUNE"] = "auto" if name == "auto" else "full"
                env["MUMAXPLUS_FFT_CACHE"] = str(root / ("auto" if name == "auto" else "shared"))
                subprocess.run([sys.executable, "-I", "-B", str(Path(__file__).resolve()),
                                "--backend", args.backend, "--precision", args.precision,
                                "--build", str(args.build.resolve()), "--worker", str(marker)],
                               env=env, check=True)
                run = json.loads(marker.read_text())
                device = run.pop("device")
                if data.setdefault("device", device) != device:
                    raise RuntimeError("Device changed across workers")
                runs[name] = run
                fields[name] = np.load(marker.with_suffix(".npy"), allow_pickle=False)
            a, b, c = (runs[k]["fft"] for k in ("cold", "warm", "auto"))
            if (a["source"] != "probe" or a["cache_status"] != "saved" or b["source"] != "disk"
                    or b["cache_status"] != "hit" or a["policy"] != "full" or not a["trials"]
                    or any(a[k] != b[k] for k in ("policy", "selected_xy", "trials", "probe_ms"))):
                raise RuntimeError(f"Cross-process cache mismatch {a} {b}")
            c550 = (args.backend == "METAX" and device["name"] == "MetaX C550"
                    and device["warp_size"] == 64 and device["multiprocessors"] == 104)
            expect = ("full" if args.precision == "DOUBLE" else
                      "c550-fp32" if c550 else "fast")
            if c["policy"] != expect or c["source"] != ("policy" if expect == "c550-fp32" else "probe"):
                raise RuntimeError(f"Invalid precision policy {c}")
            for name in order:
                np.testing.assert_allclose(fields[name], fields["cold"], rtol=tol, atol=tol)
                runs[name]["max_abs_field_T"] = float(np.max(np.abs(fields[name]-fields["cold"])))
            data["rounds"].append(runs)
            print("Cache", args.precision, i+1, a["selected_xy"], a["elapsed_ms"],
                  b["elapsed_ms"], c["policy"], flush=True)
    data["passed"] = True
    with args.output.open("x") as f:
        json.dump(data, f, allow_nan=False, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("CUDA", "METAX"), required=True)
    p.add_argument("--precision", choices=("SINGLE", "DOUBLE"), required=True)
    p.add_argument("--build", type=Path, required=True)
    choice = p.add_mutually_exclusive_group(required=True)
    choice.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    choice.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.worker:
        worker(args)
    else:
        compare(args)
