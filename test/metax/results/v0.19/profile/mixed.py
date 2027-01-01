"""CUDA V19 mixed FFT lifetime check. Run python -I -B mixed.py SOURCE BUILD NEW.csv."""
import csv
import gc
from itertools import product
import json
import math
import os
from pathlib import Path
import subprocess
import sys


FPS, DEPTHS, PLANS = ("SINGLE", "DOUBLE"), (12, 16), ("off", "shared", "auto")
MODES = ("native", "fused", "tiled", "fused")
ORDERS = ((0, 1, 2, 3), (3, 2, 1, 0), (0, 3, 2), (2, 3), (3,))
HEADER = ("precision x y z plan phase model selected users live hits explicit_live "
          "workspace_bytes reused shared_workspace inner_workspace_bytes max_abs_T peak_T").split()


def audit(csv_path):
    """Check every measurement in order. Split flags describe each model at first use."""
    if not __debug__:
        raise RuntimeError("Enable assertions")
    with Path(csv_path).open(encoding="utf-8", newline="") as f:
        header, *rows = csv.reader(f)
    assert header == HEADER and len(rows) == 12 * sum(map(len, ORDERS))
    it = iter(rows)
    for fp, z, plan in product(FPS, DEPTHS, PLANS):
        pooled = plan != "off"
        manual = pooled and plan == "auto"
        flags = {}
        for phase, order in enumerate(ORDERS):
            for i in order:
                row = next(it)
                assert len(row) == len(HEADER)
                assert row[:8] == list(map(str, (fp, 48, 24, z, plan, phase, i, MODES[i])))
                users, live, hits, explicit, area, reused, shared, inner = map(int, row[8:16])
                n = i+1 if not phase else len(order)
                assert (users, live, hits, explicit) == (pooled*n, pooled, pooled*(i if not phase else 3), manual)
                assert reused == (pooled and i == 3)
                assert 0 <= inner <= area and shared == (inner > 0)
                assert shared in (0, 1)
                assert (manual or not area) and (i != 0 or not shared)
                assert flags.setdefault(MODES[i], (area, inner)) == (area, inner)
                error, peak = map(float, row[-2:])
                assert math.isfinite(peak) and peak > 0
                assert 0 <= error <= peak * (1e-11 if fp == "DOUBLE" else 2e-5)
    return len(rows)


def worker(src, build, fp):
    for key in list(os.environ):
        if key.startswith("MUMAXPLUS_"):
            del os.environ[key]
    os.environ.update(MUMAXPLUS_FP_PRECISION=fp, MUMAXPLUS_FFT_CACHE="off", MUMAXPLUS_FFT_TUNE="off")
    binding = build / "CUDA" / "V19" / fp / "src/bindings"
    sys.path[:0] = [str(binding), str(src)]
    import mumaxplus as mx
    import numpy as np
    assert Path(mx._cpp.__file__).resolve().parent == binding
    assert (mx.GPU_BACKEND, mx.GPU_VARIANT, mx.FP_PRECISION) == ("CUDA", "V19", fp)

    def model(i, plan="off", mode="native"):
        os.environ.update(MUMAXPLUS_FFT_PLAN=plan, MUMAXPLUS_FFT_SPLIT=mode)
        world = mx.World((2e-9, 3e-9, (1.5+i)*1e-9))
        m = mx.Ferromagnet(world, mx.Grid(shape))
        z, y, x = np.indices(shape[::-1])
        m.msat = (710000 + 20000*i + 800*x + 500*z)[None]
        m.magnetization = np.stack((np.cos(x+y+i), 0.3+np.sin(y-z), 1.2+np.sin(x+z+i)))
        return world, m, m.demag_field

    def reference(model):
        return model[2].eval()

    rows = []
    for nz, plan in product(DEPTHS, PLANS):
        shape = (48, 24, nz)
        refs = [reference(model(i)) for i in range(4)]
        live, flags = {}, {}
        base = mx._cpp.fft_plan_info()["hits"]
        for phase, order in enumerate(ORDERS):
            for i in set(live) - set(order):
                del live[i]
            gc.collect()
            # Submit without intervening host reads, then check in the opposite order.
            for i in reversed(order) if phase else ():
                live[i][2]._impl.exec()
            for i in order:
                if not phase:
                    live[i] = model(i, plan, MODES[i])
                field = live[i][2].eval()
                assert field.shape == refs[i].shape == (3, *shape[::-1])
                if not phase:
                    d = mx._cpp.fft_split_info()
                    assert d["requested"] == d["selected"] == MODES[i] and d["source"] == "forced"
                    flags[i] = [int(d[k]) for k in ("reused", "shared_workspace", "inner_workspace_bytes")]
                p = mx._cpp.fft_plan_info()
                rows.append([fp, *shape, plan, phase, i, MODES[i], p["users"], p["live"], p["hits"]-base,
                             p["explicit_live"], p["workspace_bytes"], *flags[i],
                             float(np.max(np.abs(field-refs[i]))), float(np.max(np.abs(refs[i])))])
        live.clear()
        gc.collect()
        assert mx._cpp.fft_plan_info()["users"] == 0
    print(json.dumps(rows, allow_nan=False))


if __name__ == "__main__":
    source, build = map(lambda p: Path(p).resolve(), sys.argv[1:3])
    if len(sys.argv) == 5 and sys.argv[3] == "--worker" and sys.argv[4] in FPS:
        worker(source, build, sys.argv[4])
    elif len(sys.argv) == 4:
        output = Path(sys.argv[3])
        with output.open("x", encoding="utf8", newline="") as f:
            out = csv.writer(f, lineterminator="\n")
            out.writerow(HEADER)
            for fp in FPS:
                cmd = [sys.executable, "-I", "-B", __file__, source, build, "--worker", fp]
                out.writerows(json.loads(subprocess.check_output(cmd, text=True).splitlines()[-1]))
        print("Verified", audit(output), "mixed V19 field comparisons")
    else:
        sys.exit(__doc__)
