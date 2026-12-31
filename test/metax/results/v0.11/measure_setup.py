"""Measure a new independent StrayField, after library warmup. CUDA reference."""
import csv
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns


def sample(build, variant, prec):
    root = Path(__file__).resolve().parents[4]
    binding = build / "CUDA" / variant / prec / "src/bindings"
    sys.path[:0] = [str(binding), str(root)]
    os.environ["MUMAXPLUS_FP_PRECISION"] = prec
    os.environ["MUMAXPLUS_FFT_PADDING"] = "compact"
    os.environ["MUMAXPLUS_FFT_RANK"] = "auto"
    import mumaxplus as mx
    assert (mx.GPU_BACKEND, mx.GPU_VARIANT, mx.FP_PRECISION) == ("CUDA", variant, prec)
    assert Path(mx._cpp.__file__).resolve().parent == binding
    world = mx.World((3e-9,) * 3)
    grid = mx.Grid((512, 256, 1))
    magnet = mx.Ferromagnet(world, grid)
    magnet.msat = 8e5
    magnet.magnetization = (0, 0, 1)
    sync = mx._cpp.synchronize
    rows = []
    for i in range(13):
        gc.collect()
        sync()
        start = perf_counter_ns()
        field = mx.StrayField(magnet, grid)
        sync()
        constructed = perf_counter_ns()
        field._impl.exec()
        sync()
        first = perf_counter_ns()
        if i >= 2:
            rows.append([(constructed-start)/1e6, (first-constructed)/1e6, (first-start)/1e6])
        del field
    print(json.dumps([mx._cpp.runtime_device()["name"], rows]))


def run(build, path):
    gpu = None
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["device", "precision", "variant", "round", "sample",
                         "construct_ms", "first_eval_ms", "combined_ms"])
        for prec in ("SINGLE", "DOUBLE"):
            for i in range(6):
                for v in ("V10", "V11")[::1 if i % 2 == 0 else -1]:
                    stdout = subprocess.check_output(
                        [sys.executable, "-I", "-B", __file__, str(build), v, prec], text=True)
                    device, rows = json.loads(stdout)
                    gpu = gpu or device
                    assert gpu == device and len(rows) == 11
                    for j, times in enumerate(rows):
                        writer.writerow([device, prec, v, i+1, j+1, *times])
                    f.flush()


if __name__ == "__main__":
    if len(sys.argv) == 4:
        sample(Path(sys.argv[1]).resolve(), *sys.argv[2:])
    elif len(sys.argv) == 3:
        run(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))
    else:
        sys.exit("Usage: python measure_setup.py BUILD_ROOT NEW_OUTPUT.csv")
