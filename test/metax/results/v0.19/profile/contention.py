"""CUDA V19 cache race. python -I -B contention.py SOURCE BUILD NEW.json (180 s limit)."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

FPS = ("SINGLE", "DOUBLE")
GRID = (96, 48, 12)

def audit(path):
    """Three simultaneous contenders per precision, then one new reader each."""
    if not __debug__:
        raise RuntimeError("Enable assertions")
    data = json.loads(Path(path).read_text(encoding="utf8"))
    assert data["grid"] == list(GRID) and len(data["rows"]) == 8
    assert data["file_counts"] == [0, 2, 2] and set(data["records"]) == set(FPS)
    for i, fp in enumerate(FPS):
        rows = data["rows"][i::2]
        writers = [r["decision"] for r in rows[:3] if r["source"] == "probe"]
        assert data["records"][fp] in writers and rows[-1]["source"] == "disk"
        assert rows[-1]["decision"] == data["records"][fp]
        for r in rows:
            assert r["precision"] == fp and r["native"] == "native"
            assert (r["source"], r["status"]) in (("probe", "saved"), ("disk", "hit"))
            decision = r["decision"]
            assert decision in writers
            selected, ms, trials = decision
            assert set(trials) == {"native", "strided", "tiled", "fused"}
            assert all(math.isfinite(v) and v > 0 for v in [ms, *trials.values()])
            best = min(sorted(trials), key=trials.get)
            assert selected == (best if trials[best] < 0.95 * trials["native"] else "native")
            assert math.isfinite(r["peak_T"]) and r["peak_T"] > 0
            assert 0 <= r["max_abs_T"] <= r["peak_T"] * (2e-5 if i == 0 else 1e-11)
    return len(data["rows"])

def worker(src, build, root, i):
    fp = FPS[i % 2]
    for k in tuple(os.environ):
        if k.startswith("MUMAXPLUS_"):
            del os.environ[k]
    os.environ.update(MUMAXPLUS_FP_PRECISION=fp, MUMAXPLUS_FFT_CACHE=str(root/"cache"),
                      MUMAXPLUS_FFT_TUNE="off", CUDA_CACHE_PATH=str(root/"jit"),
                      MPLCONFIGDIR=str(root/f"mpl{i}"), XDG_CACHE_HOME=str(root/f"xdg{i}"),
                      OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    binding = build/"CUDA"/"V19"/fp/"src/bindings"
    sys.path[:0] = [str(binding), str(src)]
    import mumaxplus as mx
    import numpy as np
    assert Path(mx._cpp.__file__).resolve().parent == binding
    assert (mx.GPU_BACKEND, mx.GPU_VARIANT, mx.FP_PRECISION) == ("CUDA", "V19", fp)

    def field(mode):
        os.environ["MUMAXPLUS_FFT_SPLIT"] = mode
        w = mx.World((2e-9, 2.5e-9, 3e-9))
        m = mx.Ferromagnet(w, mx.Grid(GRID))
        z, y, x = np.indices(GRID[::-1])
        m.msat = 8e5
        m.magnetization = np.stack((np.cos(x+y+i), np.sin(y-z), 1.2+np.sin(x+z+i)))
        return m.demag_field.eval(), mx._cpp.fft_split_info()

    ref, native = field("native")
    assert native["source"] == "forced"
    if i < 6:
        (root/f"ready{i}").touch()
        while not (root/"start").exists():
            time.sleep(0.005)
    v, d = field("auto")
    assert v.shape == ref.shape == (3, *GRID[::-1])
    row = dict(precision=fp, native=native["selected"], source=d["source"], status=d["cache_status"],
               decision=[d["selected"], d["probe_ms"], d["trials_us"]],
               max_abs_T=float(np.max(np.abs(v-ref))), peak_T=float(np.max(np.abs(ref))))
    (root/f"out{i}").write_text(json.dumps(row, allow_nan=False), encoding="utf8")

def collect(src, build, root):
    cache = root/"cache"
    cache.mkdir()
    (root/"jit").mkdir()
    stop = time.monotonic()+180
    jobs = []
    cmd = [sys.executable, "-I", "-B", __file__, str(src), str(build), str(root)]
    try:
        for i in range(6):
            jobs.append(subprocess.Popen([*cmd, str(i)]))
        while len(list(root.glob("ready*"))) != 6:
            if time.monotonic() >= stop or any(p.poll() is not None for p in jobs):
                raise RuntimeError("Writer failed to reach the barrier")
            time.sleep(0.02)
        assert not list(cache.iterdir())
        (root/"start").touch()
        for p in jobs:
            if p.wait(timeout=stop-time.monotonic()):
                raise RuntimeError("Cache writer failed")
    finally:
        for p in jobs:
            if p.poll() is None:
                p.kill()
            p.wait()
    snapshot = {p.name: p.read_bytes() for p in cache.iterdir()}
    assert len(snapshot) == 2 and len(list(cache.glob("route19-*.fft"))) == 2
    records = {}
    for raw in snapshot.values():
        _, key, result, *trials = raw.decode().splitlines()
        fp, = [name for name, bits in zip(FPS, ("fp32", "fp64")) if bits in key.split("|")]
        choice, fft8, ms = result.split()
        assert fft8 == "none" and fp not in records
        records[fp] = [choice, float(ms), {k: float(v) for k, v in map(str.split, trials)}]
    for i in (6, 7):
        subprocess.run([*cmd, str(i)], timeout=stop-time.monotonic(), check=True)
    assert snapshot == {p.name: p.read_bytes() for p in cache.iterdir()}
    rows = [json.loads((root/f"out{i}").read_text(encoding="utf8")) for i in range(8)]
    return dict(grid=GRID, file_counts=[0, len(snapshot), len(list(cache.iterdir()))], records=records, rows=rows)

if __name__ == "__main__":
    if len(sys.argv) not in (4, 5) or not __debug__:
        sys.exit(__doc__)
    src, build, path = [Path(x).resolve() for x in sys.argv[1:4]]
    if len(sys.argv) == 5:
        worker(src, build, path, int(sys.argv[4]))
    else:
        with TemporaryDirectory() as temp:
            report = collect(src, build, Path(temp).resolve())
            check = Path(temp)/"check.json"
            check.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
            count = audit(check)
            with path.open("xb") as f:
                f.write(check.read_bytes())
            print("Verified", count, "CUDA fields, two independent precision records")
