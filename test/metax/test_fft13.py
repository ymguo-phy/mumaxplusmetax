"""Measure-on-use FFT selection, physical displacement and bypass checks."""
import numpy as np
import pytest

import mumaxplus as mx
from mumaxplus.util.constants import MU0

pytestmark = pytest.mark.skipif(mx.GPU_VARIANT not in ("V13", "V14", "V15", "V16", "V17", "V18", "V19", "V20", "V21"), reason="V13 tuning")
SIZE = (513, 257, 1)
TOL = 2e-5 if mx.FP_PRECISION == "SINGLE" else 1e-11
BASE = (1050, 540) if mx.GPU_BACKEND == "METAX" else (1026, 514)


@pytest.fixture(autouse=True)
def reset_options(monkeypatch):
    for key in ("PADDING", "RANK", "TENSOR", "TUNE"):
        monkeypatch.delenv("MUMAXPLUS_FFT_" + key, raising=False)
    if mx.GPU_VARIANT in ("V14", "V15", "V16", "V17", "V18", "V19", "V20", "V21"):
        # Reproduce V13's in-process, full-budget probe and 3% threshold.
        monkeypatch.setenv("MUMAXPLUS_FFT_TUNE", "full")
        monkeypatch.setenv("MUMAXPLUS_FFT_CACHE", "off")


def film(size=SIZE):
    world = mx.World((2e-9, 1.7e-9, 2.2e-9))
    grid = mx.Grid(size, origin=(-7, 2, -1))
    m = mx.Ferromagnet(world, grid)
    m.msat = 8e5
    m.magnetization = (0, 0, 1)
    return world, grid, m


def record():
    matches = [e for e in mx._cpp.fft_tuning_info()
               if tuple(e["shape_xy"]) == SIZE[:2]
               and e["device"] == mx._cpp.runtime_device()["ordinal"]
               and (mx.GPU_VARIANT == "V13" or
                    (e["policy"] == "full" and e["cache_status"] == "off"))]
    assert len(matches) == 1
    return matches[0]


def test_tuned_kernel_and_reuse(monkeypatch):
    world, grid, m = film()
    nx, ny, _ = SIZE
    ms = np.zeros((1, *grid.shape))
    spin = np.zeros((3, *grid.shape))
    spin[0] = 1
    sources = [(0, 0, 0), (nx-1, ny-1, 1), (0, ny-1, 2), (258, 111, 1)]
    for x, y, axis in sources:
        ms[0, 0, y, x] = 8e5
        spin[:, 0, y, x] = np.eye(3)[axis]
    m.msat = ms
    m.magnetization = spin
    sf = mx.StrayField(m, grid)
    actual = sf.eval()
    row = record()
    assert row["elapsed_ms"] > 0
    times = {tuple(t["grid_xy"]): t["ms"] for t in row["trials"]}
    choices = {(x, y) for x in (1050, 1080, 1152) for y in (540, 576)} | {BASE}
    assert set(times) <= choices and times
    assert all(np.isfinite(t) and t > 0 for t in times.values())
    best = min(times, key=times.get)
    chosen = best if BASE not in times or times[best] < 0.97 * times[BASE] else BASE
    assert tuple(row["selected_xy"]) == chosen
    k = sf.kernel
    ky, kx = k.shape[-2:]
    assert (kx, ky) == chosen
    # Independent direct sum. Each sparse impulse selects one tensor column.
    expected = np.zeros_like(spin)
    columns = ([0, 3, 4], [3, 1, 5], [4, 5, 2])
    for x, y, axis in sources:
        expected -= MU0 * 8e5 * k[columns[axis], :, ky-ny-y:ky-y, kx-nx-x:kx-x]
    atol = TOL * np.max(np.abs(expected))
    assert atol > 0 and np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=0)
    other = mx.StrayField(m, grid)
    np.testing.assert_allclose(other.eval(), actual, atol=atol, rtol=0)
    assert record() == dict(row, hits=row["hits"] + 1)
    monkeypatch.setenv("MUMAXPLUS_FFT_TUNE", "off")
    ref = mx.StrayField(m, grid)
    np.testing.assert_allclose(ref.eval(), actual, atol=atol, rtol=0)
    assert ref.kernel.shape[-2:] == BASE[::-1]
    assert record()["hits"] == row["hits"] + 1


@pytest.mark.parametrize("key,value", [
    ("TUNE", "off"), ("PADDING", "smooth"), ("RANK", "auto"), ("TENSOR", "complex")
])
def test_explicit_policy(monkeypatch, key, value):
    before = mx._cpp.fft_tuning_info()
    monkeypatch.setenv("MUMAXPLUS_FFT_" + key, value)
    world, grid, m = film()
    field = mx.StrayField(m, grid)
    assert np.isfinite(field.eval()).all()
    expected = (1050, 540) if key == "PADDING" else BASE
    assert field.kernel.shape[-2:] == expected[::-1]
    assert mx._cpp.fft_tuning_info() == before


def test_inspection_does_not_plan():
    world, grid, m = film()
    # Constructing the magnet may evaluate its own RHS for the initial dt.
    before = mx._cpp.fft_tuning_info()
    sf = mx.StrayField(m, grid)
    m.msat = 0
    assert not sf.eval().any()
    kernel = sf.kernel.copy()
    assert kernel.shape[-2:] == BASE[::-1]
    m.msat = 8e5
    assert np.isfinite(sf.eval()).all()
    np.testing.assert_array_equal(sf.kernel, kernel)
    assert mx._cpp.fft_tuning_info() == before


@pytest.mark.parametrize("case", ["small", "regular", "pbc", "offset", "order"])
def test_excluded_grids(case):
    size = {"small": (13, 17, 1), "regular": (512, 256, 1)}.get(case, SIZE)
    world, grid, m = film(size)
    if case == "pbc":
        world.set_pbc((1, 0, 0))
    if case == "offset":
        grid = mx.Grid(size, origin=(-7, 2, 0))
    before = mx._cpp.fft_tuning_info()
    sf = mx.StrayField(m, grid)
    if case == "order":
        sf.order = 9
    assert np.isfinite(sf.eval()).all()
    assert mx._cpp.fft_tuning_info() == before


def test_invalid_tune(monkeypatch):
    world, grid, m = film((8, 8, 1))
    monkeypatch.setenv("MUMAXPLUS_FFT_TUNE", "invalid")
    with pytest.raises(ValueError, match="MUMAXPLUS_FFT_TUNE"):
        mx.StrayField(m, grid)
