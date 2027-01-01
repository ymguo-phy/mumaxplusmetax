"""Rank-three plan probing, padded displacement, cache isolation and fallbacks."""
import math
import shutil

import numpy as np
import pytest

import mumaxplus as mx
from mumaxplus.util.constants import MU0

pytestmark = pytest.mark.skipif(mx.GPU_VARIANT not in ("V16", "V17", "V18", "V19", "V20", "V21"), reason="V16 volume tuning")
SIZE = (105, 63, 9)
TOL = 2e-5 if mx.FP_PRECISION == "SINGLE" else 1e-11
CELL = (3e-9, 1.7e-9, 2.2e-9)


@pytest.fixture(autouse=True)
def policy(monkeypatch, tmp_path):
    for option in ("PADDING", "RANK", "TENSOR", "TUNE", "VOLUME", "PLAN"):
        monkeypatch.delenv("MUMAXPLUS_FFT_" + option, raising=False)
    monkeypatch.setenv("MUMAXPLUS_FFT_CACHE", str(tmp_path / "cache"))


def volume(size=SIZE):
    w = mx.World(CELL)
    g = mx.Grid(size, origin=(-9, 3, 7))
    m = mx.Ferromagnet(w, g)
    m.msat = 8e5
    m.magnetization = (0.6, 0, 0.8)
    return w, g, m


def check_row(shape, grid, full=False):
    row = mx._cpp.fft_tuning_info()[-1]
    assert row["shape_xyz"] == shape and row["selected_xyz"] == grid
    fast = mx.FP_PRECISION == "SINGLE" and not full
    assert row["policy"] == ("volume-fast" if fast else "volume-full")
    trials = row["trials"]
    assert 2 <= len(trials) <= 9 and row["probe_ms"] > 0
    for t in trials:
        xyz = t["grid_xyz"]
        assert all(2*n <= length <= 2.5*n and length % 2 == 0 for length, n in zip(xyz, shape))
        assert math.prod(xyz) <= 10 * math.prod(shape)
        assert 0 < t["ms"] < math.inf
        if mx.GPU_BACKEND == "METAX":
            for n in xyz:
                for factor in (2, 3, 5, 7):
                    while n % factor == 0:
                        n //= factor
                assert n == 1
    best = min(trials, key=lambda r: r["ms"])
    expected = best if best["ms"] < trials[0]["ms"] * (0.95 if fast else 0.97) else trials[0]
    assert grid == expected["grid_xyz"]
    return row


@pytest.mark.parametrize("size", [SIZE, (98, 56, 12), (127, 61, 9)])
def test_volume_impulses(size):
    w, grid, m = volume(size)
    nx, ny, nz = size
    ms = np.zeros((1, *grid.shape))
    spin = np.zeros((3, *grid.shape))
    spin[0] = 1
    impulses = [(0, 0, 0, 0), (nx-1, ny-1, nz-1, 1), (0, ny-1, nz-1, 2),
                (nx-1, 0, 0, 2), (nx//2, ny//2, nz//2, 1)]
    for x, y, z, axis in impulses:
        ms[0, z, y, x] = 8e5
        spin[:, z, y, x] = np.eye(3)[axis]
    m.msat, m.magnetization = ms, spin
    sf = mx.StrayField(m, grid)
    actual = sf.eval()
    k = sf.kernel
    kx, ky, kz = k.shape[-3:][::-1]
    row = check_row(size, (kx, ky, kz))
    # Independent direct sum, including all three off-diagonal terms.
    expected = np.zeros_like(spin)
    columns = ([0, 3, 4], [3, 1, 5], [4, 5, 2])
    for x, y, z, axis in impulses:
        expected -= MU0 * 8e5 * k[columns[axis], kz-nz-z:kz-z, ky-ny-y:ky-y, kx-nx-x:kx-x]
    assert np.isfinite(actual).all() and np.max(abs(expected)) > 0
    np.testing.assert_allclose(actual, expected, atol=TOL*np.max(abs(expected)), rtol=0)
    other = mx.StrayField(m, grid)
    np.testing.assert_allclose(other.eval(), actual, atol=TOL*np.max(abs(expected)), rtol=0)
    assert mx._cpp.fft_tuning_info()[-1] == dict(row, hits=row["hits"] + 1)


@pytest.mark.parametrize("opt", ["TUNE", "VOLUME", "RANK", "PADDING", "TENSOR",
                                 "order", "offset", "inspect", "pbc", "regular", "small"])
def test_bypass(opt, monkeypatch):
    size = {"regular": (96, 48, 12), "small": (14, 10, 4)}.get(opt, SIZE)
    value = {"TUNE": "off", "VOLUME": "off", "RANK": "3", "PADDING": "compact", "TENSOR": "complex"}
    monkeypatch.setenv("MUMAXPLUS_FFT_TUNE", "off")
    w, grid, m = volume(size)
    if opt == "pbc":
        w.set_pbc((1, 0, 0))
    if opt == "offset":
        grid = mx.Grid(size, origin=(-9, 3, 8))
    monkeypatch.delenv("MUMAXPLUS_FFT_TUNE")
    if opt in value:
        monkeypatch.setenv("MUMAXPLUS_FFT_" + opt, value[opt])
    before = mx._cpp.fft_tuning_info()
    sf = mx.StrayField(m, grid)
    if opt == "order":
        sf.order = 9
    if opt == "inspect":
        _ = sf.kernel
    assert np.isfinite(sf.eval()).all()
    assert sf.kernel.shape[-3:][::-1] == tuple(2*n for n in size)
    assert mx._cpp.fft_tuning_info() == before


def evaluate(shape=SIZE):
    w, g, m = volume(shape)
    sf = mx.StrayField(m, g)
    assert np.isfinite(sf.eval()).all()
    return sf.kernel.shape[-3:][::-1]


def test_full_regular(monkeypatch):
    monkeypatch.setenv("MUMAXPLUS_FFT_TUNE", "full")
    shape = (96, 48, 12)
    check_row(shape, evaluate(shape), full=True)


def test_record_and_plan_mode(monkeypatch, tmp_path):
    first = check_row(SIZE, evaluate())
    assert first["source"] == "probe"
    assert first["cache_status"] in ("saved", "version-unavailable")
    if first["cache_status"] == "saved":
        shutil.copytree(tmp_path/"cache", tmp_path/"warm")
        monkeypatch.setenv("MUMAXPLUS_FFT_CACHE", str(tmp_path/"warm"))
        warm = check_row(SIZE, evaluate())
        assert warm["source"] == "disk" and warm["trials"] == first["trials"]
    monkeypatch.setenv("MUMAXPLUS_FFT_PLAN", "off")
    assert check_row(SIZE, evaluate())["source"] == "probe"


def test_depth_isolation():
    a = check_row(SIZE, evaluate())
    shape = (*SIZE[:2], 10)
    b = check_row(shape, evaluate(shape))
    assert a["shape_xyz"] != b["shape_xyz"] and b["source"] == "probe"


def test_joint_padding_above_budget():
    # An additional smooth trial cannot fit the 25% budget. On mcFFT
    # keep a safe sole fallback instead of probing 11, 37 or 13 radices.
    shape = (22, 37, 65)
    expected = (48, 80, 140) if mx.GPU_BACKEND == "METAX" else (44, 74, 130)
    before = mx._cpp.fft_tuning_info()
    assert evaluate(shape) == expected
    assert mx._cpp.fft_tuning_info() == before
