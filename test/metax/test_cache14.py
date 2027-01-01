"""Persistence, precision budgets and validation of V14 FFT rankings."""
import os
from pathlib import Path
import shutil

import numpy as np
import pytest

import mumaxplus as mx

pytestmark = pytest.mark.skipif(mx.GPU_VARIANT not in ("V14", "V15", "V16", "V17", "V18", "V19", "V20", "V21"), reason="V14 FFT cache")


@pytest.fixture(autouse=True)
def clean(monkeypatch, tmp_path):
    for key in ("RANK", "TENSOR", "PADDING", "TUNE", "CACHE"):
        monkeypatch.delenv("MUMAXPLUS_FFT_" + key, raising=False)
    monkeypatch.setenv("MUMAXPLUS_FFT_CACHE", str(tmp_path / "store"))


def evaluate():
    world = mx.World((2e-9,) * 3)
    m = mx.Ferromagnet(world, mx.Grid((513, 257, 1)))
    m.msat = 8e5
    m.magnetization = (0.6, 0, 0.8)
    field = m.demag_field
    values = field.eval()
    assert np.isfinite(values).all() and np.any(values)
    return values, field.kernel.shape[-2:][::-1]


def last():
    entry = mx._cpp.fft_tuning_info()[-1]
    assert entry["shape_xy"] == (513, 257)
    return entry


def test_default_precision_policy():
    _, grid = evaluate()
    info = last()
    assert info["selected_xy"] == grid
    device = mx._cpp.runtime_device()
    c550 = (mx.GPU_BACKEND == "METAX" and device["name"] == "MetaX C550"
            and device["warp_size"] == 64 and device["multiprocessors"] == 104)
    if c550 and mx.FP_PRECISION == "SINGLE":
        assert info["policy"] == "c550-fp32" and grid == (1050, 540)
        assert info["source"] == "policy" and info["trials"] == []
        assert info["probe_ms"] == 0 and info["cache_status"] == "skipped"
        assert not Path(os.environ["MUMAXPLUS_FFT_CACHE"]).exists()
    else:
        fast = mx.FP_PRECISION == "SINGLE"
        assert info["policy"] == ("fast" if fast else "full")
        assert info["source"] == "probe" and info["cache_status"] == "saved"
        trials = info["trials"]
        best = min(trials, key=lambda r: r["ms"])
        chosen = best if best["ms"] < (0.95 if fast else 0.97)*trials[0]["ms"] else trials[0]
        assert grid == chosen["grid_xy"]


def test_disk_and_in_process(monkeypatch, tmp_path):
    monkeypatch.setenv("MUMAXPLUS_FFT_TUNE", "full")
    original, grid = evaluate()
    row = last()
    assert row["source"] == "probe" and row["cache_status"] == "saved"
    assert 0 < row["probe_ms"] <= row["elapsed_ms"]
    file, = (tmp_path / "store").iterdir()
    assert file.suffix == ".fft" and 0 < file.stat().st_size <= 8192
    evaluate()
    assert last()["hits"] > row["hits"]
    # A new cache directory bypasses process-local results. A portable
    # record still needs to match all device and configuration fields.
    folder = tmp_path / "restored"
    folder.mkdir()
    shutil.copyfile(file, folder / file.name)
    monkeypatch.setenv("MUMAXPLUS_FFT_CACHE", str(folder))
    saved, shape = evaluate()
    restored = last()
    assert restored["source"] == "disk" and restored["cache_status"] == "hit"
    assert restored["trials"] == row["trials"] and restored["probe_ms"] == row["probe_ms"]
    assert shape == grid
    np.testing.assert_allclose(saved, original, rtol=0,
                               atol=2e-5 if mx.FP_PRECISION == "SINGLE" else 1e-11)


@pytest.mark.parametrize("damage", ["truncated", "edited", "oversize"])
def test_invalid_record_is_replaced(monkeypatch, tmp_path, damage):
    monkeypatch.setenv("MUMAXPLUS_FFT_TUNE", "full")
    evaluate()
    file, = (tmp_path / "store").iterdir()
    data = file.read_bytes()
    folder = tmp_path / "damaged"
    folder.mkdir()
    bad = folder / file.name
    if damage == "truncated":
        bad.write_bytes(data[:len(data)//2])
    elif damage == "edited":
        bad.write_bytes(data.replace(b"513x257", b"513x258"))
        assert bad.read_bytes() != data
    else:
        bad.write_bytes(b"X"*8193)
    monkeypatch.setenv("MUMAXPLUS_FFT_CACHE", str(folder))
    evaluate()
    assert last()["source"] == "probe" and last()["cache_status"] == "saved"
    assert 0 < bad.stat().st_size < 8192 and b"513x257" in bad.read_bytes()
    assert list(folder.iterdir()) == [bad]


def test_unavailable_path(monkeypatch, tmp_path):
    path = tmp_path / "regular-file"
    path.write_bytes(b"untouched")
    monkeypatch.setenv("MUMAXPLUS_FFT_TUNE", "full")
    monkeypatch.setenv("MUMAXPLUS_FFT_CACHE", str(path))
    evaluate()
    assert last()["source"] == "probe" and last()["cache_status"] == "unavailable"
    assert path.read_bytes() == b"untouched"


def test_tune_off_skips_cache(monkeypatch, tmp_path):
    before = mx._cpp.fft_tuning_info()
    monkeypatch.setenv("MUMAXPLUS_FFT_TUNE", "off")
    _, shape = evaluate()
    assert shape == ((1050, 540) if mx.GPU_BACKEND == "METAX" else (1026, 514))
    assert mx._cpp.fft_tuning_info() == before and not (tmp_path / "store").exists()


def test_default_cache_root(monkeypatch, tmp_path):
    monkeypatch.delenv("MUMAXPLUS_FFT_CACHE")
    monkeypatch.setenv("LOCALAPPDATA" if os.name == "nt" else "XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setenv("MUMAXPLUS_FFT_TUNE", "full")
    evaluate()
    assert last()["cache_status"] == "saved"
    file, = (tmp_path / "mumaxplus/fft-v14").iterdir()
    assert file.suffix == ".fft"
