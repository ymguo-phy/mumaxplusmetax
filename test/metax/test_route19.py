"""V19 split-plan decisions must survive a fresh interpreter, never a bad record."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

if __name__ == "__main__":
    sys.path[:0] = sys.argv[1:3]

import mumaxplus as mx


pytestmark = pytest.mark.skipif(mx.GPU_VARIANT not in ("V19", "V20"), reason="V19 FFT route cache")
CACHE = "MUMAXPLUS_FFT_CACHE"
ROUTE_FILES = "route20-*.fft" if mx.GPU_VARIANT == "V20" else "route19-*.fft"
SHAPE = (96, 48, 12)
TOL = 2e-5 if mx.FP_PRECISION == "SINGLE" else 1e-11


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    for key in tuple(os.environ):
        if key.startswith("MUMAXPLUS_FFT"):
            monkeypatch.delenv(key)
    monkeypatch.setenv(CACHE, str(tmp_path / "cold"))
    monkeypatch.setenv("MUMAXPLUS_FFT_TUNE", "off")


def evaluate(shape=SHAPE):
    w = mx.World((2e-9, 2.5e-9, 3e-9))
    m = mx.Ferromagnet(w, mx.Grid(tuple(shape)))
    z, y, x = np.ogrid[:shape[2], :shape[1], :shape[0]]
    m.msat = 8e5
    m.magnetization = np.stack(np.broadcast_arrays(np.cos(y + x), np.sin(x + z),
                                                   1.1 + np.cos(y + z)))
    field = m.demag_field.eval()
    assert np.isfinite(field).all() and np.any(field)
    return mx._cpp.fft_split_info(), field


def saved(info):
    assert (info["source"], info["cache_status"]) == ("probe", "saved")
    assert info["probe_ms"] > 0 and info["validation_ms"] >= 0
    assert set(info["trials_us"]) == {"native", "strided", "tiled", "fused"}


def record():
    path, = Path(os.environ[CACHE]).glob(ROUTE_FILES)
    assert 0 < path.stat().st_size <= 8192
    return path


def test_fresh_process(tmp_path, monkeypatch):
    # Pass the exact extension and package paths explicitly, including in a
    # cloud notebook that invokes the parent pytest with PYTHONSAFEPATH.
    first, reference = evaluate((128, 64, 8))
    saved(first)
    original = record().read_bytes()
    result = tmp_path / "second"
    env = dict(os.environ, MUMAXPLUS_FP_PRECISION=mx.FP_PRECISION)
    cmd = [sys.executable, "-I", "-B", str(Path(__file__).resolve()),
           str(Path(mx._cpp.__file__).resolve().parent),
           str(Path(mx.__file__).resolve().parent.parent), str(result)]
    subprocess.run(cmd, env=env, check=True, timeout=90)
    second = json.loads(result.with_suffix(".json").read_text())
    assert (second["source"], second["cache_status"]) == ("disk", "hit")
    assert second["validation_ms"] >= 0
    for name in ("selected", "trials_us", "probe_ms", "fft8"):
        assert second[name] == first[name]
    assert record().read_bytes() == original
    np.testing.assert_allclose(np.load(result.with_suffix(".npy")), reference, atol=TOL, rtol=0)
    monkeypatch.setenv("MUMAXPLUS_FFT_SPLIT", "native")
    np.testing.assert_allclose(evaluate((128, 64, 8))[1], reference, atol=TOL, rtol=0)


def test_memory_scope(monkeypatch, tmp_path):
    first, ref = evaluate()
    saved(first)
    again, actual = evaluate()
    assert again["source"] == "memory" and again["selected"] == first["selected"]
    np.testing.assert_allclose(actual, ref, atol=TOL, rtol=0)
    monkeypatch.setenv(CACHE, str(tmp_path / "new"))
    saved(evaluate()[0])


@pytest.mark.parametrize("key,value", [("MUMAXPLUS_FFT8", "legacy"), ("MUMAXPLUS_FFT_PLAN", "off")])
def test_policy_key(monkeypatch, key, value):
    first, ref = evaluate((128, 64, 8))
    saved(first)
    old = record()
    monkeypatch.setenv(key, value)
    second, actual = evaluate((128, 64, 8))
    saved(second)
    assert len(list(old.parent.glob(ROUTE_FILES))) == 2
    np.testing.assert_allclose(actual, ref, atol=TOL, rtol=0)


def checked(data):
    # Use a fresh checksum to exercise semantic checks beyond file damage.
    h = 14695981039346656037
    for byte in data:
        h = (h ^ byte) * 1099511628211 % (1 << 64)
    return f"{h:x}\n".encode() + data


@pytest.mark.parametrize("fault", ["truncated", "checksum", "oversize", "wrong_key", "winner",
                                   "duplicate", "incomplete", "negative", "fft8"])
def test_cold_repair(monkeypatch, tmp_path, fault):
    first, ref = evaluate()
    saved(first)
    src = record()
    raw = src.read_bytes()
    lines = raw.split(b"\n", 1)[1].splitlines(keepends=True)
    assert checked(b"".join(lines)) == raw
    if fault == "truncated":
        bad = raw[:len(raw)//2]
    elif fault == "checksum":
        bad = b"wrong" + raw
    elif fault == "oversize":
        bad = b"x"*8193
    else:
        if fault == "wrong_key":
            lines[0] = b"old|" + lines[0]
        elif fault == "winner":
            alt = b"native" if first["selected"] != "native" else b"tiled"
            lines[1] = alt + b" " + lines[1].split(b" ", 1)[1]
        elif fault == "duplicate":
            lines.append(lines[-1])
        elif fault == "incomplete":
            lines.pop()
        elif fault == "negative":
            lines[-1] = lines[-1].split()[0] + b" -1\n"
        elif fault == "fft8":
            lines[1] = lines[1].replace(b" none ", b" legacy ")
        bad = checked(b"".join(lines))
    assert bad != raw
    target = tmp_path / "restore" / src.name
    target.parent.mkdir()
    target.write_bytes(bad)
    monkeypatch.setenv(CACHE, str(target.parent))
    repaired, actual = evaluate()
    saved(repaired)
    assert record() == target and target.read_bytes() != bad
    assert not list(target.parent.glob("*.tmp"))
    np.testing.assert_allclose(actual, ref, atol=TOL, rtol=0)


def test_disabled(monkeypatch):
    monkeypatch.setenv(CACHE, "off")
    row, _ = evaluate()
    assert row["cache_status"] == "off" and row["source"] in ("probe", "memory")


def test_unavailable(monkeypatch, tmp_path):
    path = tmp_path / "file"
    path.write_bytes(b"unchanged")
    monkeypatch.setenv(CACHE, str(path))
    row, _ = evaluate()
    assert (row["source"], row["cache_status"]) == ("probe", "unavailable")
    assert path.read_bytes() == b"unchanged"


def test_forced_path(monkeypatch):
    monkeypatch.setenv("MUMAXPLUS_FFT_SPLIT", "fused")
    row, _ = evaluate()
    assert row["selected"] == "fused" and row["source"] == "forced"
    assert not list(Path(os.environ[CACHE]).glob(ROUTE_FILES))


if __name__ == "__main__":
    data, field = evaluate((128, 64, 8))
    out = Path(sys.argv[3])
    out.with_suffix(".json").write_text(json.dumps(data, allow_nan=False))
    np.save(out.with_suffix(".npy"), field)
