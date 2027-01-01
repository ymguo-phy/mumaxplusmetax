"""Same-session three-version FP32 film check. Use Python -I -B.

Run compare_film20_baseline.py METAX BUILD_ROOT NEW.json after building all
three single-precision variants. The final pass order covers six permutations.
"""
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
SHAPES = ((512, 256, 1), (513, 257, 1))
VARIANTS = ("V18", "V19", "V20")
N = 11


def worker(backend, build, version, folder, cache):
    for key in tuple(os.environ):
        if key.startswith("MUMAXPLUS_"):
            del os.environ[key]
    os.environ.update(MUMAXPLUS_FP_PRECISION="SINGLE", MUMAXPLUS_FFT_CACHE=str(cache),
                      OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    binding = build/backend/version/"SINGLE/src/bindings"
    sys.path[:0] = [str(binding), str(HERE.parents[1]), str(HERE)]
    import numpy as np
    import mumaxplus as mx
    from compare_fft16 import prepare, measure_field, CLOCK, WARMUPS, DT
    assert (mx.GPU_BACKEND, mx.GPU_VARIANT, mx.FP_PRECISION) == (backend, version, "SINGLE")
    assert Path(mx._cpp.__file__).resolve().parent == binding
    gpu = mx._cpp.runtime_device()["name"]
    if backend == "METAX":
        assert "C550" in gpu
    sync = mx._cpp.synchronize
    results = []
    for i, shape in enumerate(SHAPES):
        model, _ = prepare(mx, shape)
        world, mag, solver, field = model
        info = mx._cpp.fft_split_info()
        record = dict(device=gpu, selected=info["selected"], shape=shape,
                      field_us=measure_field(mx, field, N), step_us=[], energy_J=[], time_s=[])
        before = mx._cpp.film_rk_steps() if version == "V20" else 0
        with (folder/f"{version}-{i}").open("xb") as f:
            np.save(f, field.eval(), allow_pickle=False)
            solver.steps(WARMUPS, initial_timestep=DT)
            for _ in range(N):
                sync()
                start = CLOCK()
                solver.steps(1, initial_timestep=DT)
                sync()
                record["step_us"].append((CLOCK()-start)/1000)
                record["energy_J"].append(float(mag.total_energy()))
                record["time_s"].append(solver.time)
                np.save(f, mag.magnetization.eval(), allow_pickle=False)
        if version == "V20":
            record["fused_steps"] = mx._cpp.film_rk_steps() - before
            assert i or record["fused_steps"] == WARMUPS+N
        assert all(math.isfinite(t) and t>0 for t in record["field_us"]+record["step_us"])
        results.append(record)
        del field, solver, mag, world, model
    (folder/(version+".json")).write_text(json.dumps(results, allow_nan=False))


def main(backend, build, target):
    sys.path.insert(0, str(HERE))
    from compare_fft17 import compare_samples
    rows = []
    with tempfile.TemporaryDirectory() as root:
        for order in itertools.permutations(VARIANTS):
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                folder = Path(tmp)
                records = {}
                for v in order:
                    subprocess.run([sys.executable, "-I", "-B", __file__, backend, build, v, folder,
                                    Path(root)/v], check=True, timeout=150)
                    records[v] = json.loads((folder/(v+".json")).read_text())
                for i, shape in enumerate(SHAPES):
                    for v in VARIANTS[1:]:
                        assert records["V18"][i]["device"] == records[v][i]["device"]
                        records[v][i]["errors"] = compare_samples(
                            folder/f"V18-{i}", folder/f"{v}-{i}", shape,
                            records["V18"][i], records[v][i], N, 2e-5)
                rows.append(dict(order=order, models=records))
                print("FP32 films", *order, "passed", flush=True)
    with target.open("x") as f:
        json.dump(dict(backend=backend, samples=N, rounds=rows), f, allow_nan=False, indent=2)
    print("FILM20_BASELINE_PASS", backend, 6, 2, N)


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) not in (4, 6):
        sys.exit(__doc__)
    args = sys.argv
    assert args[1] in ("METAX", "CUDA")
    if len(args)==6:
        worker(args[1], Path(args[2]).resolve(), args[3], Path(args[4]), Path(args[5]))
    else:
        main(args[1], Path(args[2]).resolve(), Path(args[3]))
