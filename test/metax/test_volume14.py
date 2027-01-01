"""Exercise both real layouts and the complex control on true 3-D grids."""

import numpy as np
import pytest

import mumaxplus as mx


pytestmark = pytest.mark.skipif(mx.GPU_VARIANT not in ("V14", "V15", "V16", "V17", "V18", "V19", "V20", "V21"), reason="V14 3-D FFT path")
CELL = (1.3e-9, 2.1e-9, 2.7e-9)
TOL = 3e-5 if mx.FP_PRECISION == "SINGLE" else 2e-11


def check(actual, expected):
    peak = np.max(np.abs(expected))
    assert actual.shape == expected.shape
    assert peak > 0 and np.isfinite(actual).all() and np.isfinite(expected).all()
    np.testing.assert_allclose(actual, expected, rtol=0, atol=peak * TOL)


@pytest.mark.parametrize("size", [
    (1, 1, 7), (1, 5, 2), (4, 3, 2), (3, 2, 3), (7, 5, 3), (11, 4, 7),
])
def test_packed_columns(size, monkeypatch):
    # (4,3,2) has 5*5*3=75 packed bins. A vector offset by a scalar plane
    # would be misaligned. Singleton x/y exercise exact division by one.
    monkeypatch.setenv("MUMAXPLUS_FFT_TENSOR", "auto")
    monkeypatch.setenv("MUMAXPLUS_FFT_VOLUME", "auto")
    world = mx.World(CELL)
    grid = mx.Grid(size, origin=(-5, 3, -7))
    m = mx.Ferromagnet(world, grid)
    fft = mx.StrayField(m, grid)
    brute = mx.StrayField(m, grid)
    brute.set_method("brute")
    kernel = fft.kernel.copy()
    z, y, x = np.indices(grid.shape)
    m.msat = (7e5 + 1200*x + 3100*y + 4200*z)[None]
    for axis, parity in enumerate((x + y, y + z, x + z)):
        # Reuse one plan with changing signs and components. In particular
        # zz and yz come from different batched FFTs into the same pair.
        spin = np.zeros((3, *grid.shape))
        spin[axis] = (-1.)**parity
        m.magnetization = spin
        check(fft.eval(), brute.eval())
    np.testing.assert_array_equal(fft.kernel, kernel)


@pytest.mark.parametrize("size", [(4, 3, 2), (9, 5, 4), (16, 8, 7)])
def test_masked_volume_and_llg(size, monkeypatch):
    def run(volume, tensor):
        # Each plan retains its layout. Construct a new world for each mode.
        monkeypatch.setenv("MUMAXPLUS_FFT_TENSOR", tensor)
        monkeypatch.setenv("MUMAXPLUS_FFT_VOLUME", volume)
        world = mx.World(CELL)
        world.bias_magnetic_field = (0.031, 0.017, -0.04)
        grid = mx.Grid(size, origin=(-4, 2, -1))
        z, y, x = np.indices(grid.shape)
        mask = (x + 3*y + 2*z) % 7 != 1
        frozen = (x + y + 4*z) % 5 == 0
        m = mx.Ferromagnet(world, grid, geometry=mask)
        m.msat = (6e5 + 2100*x + 1700*z)[None]
        m.alpha = (0.02 + 0.01*y)[None]
        m.frozen_spins = frozen[None].astype(float)
        m.magnetization = np.stack((np.cos(x + y), np.sin(y - z), 0.5 + np.sin(x + z)))
        demag, heff = m.demag_field.eval(), m.effective_field.eval()
        monkeypatch.setenv("MUMAXPLUS_FUSE_LLG", "0")
        unfused = m.llg_torque.eval()
        monkeypatch.setenv("MUMAXPLUS_FUSE_LLG", "1")
        fused = m.llg_torque.eval()
        check(fused, unfused)
        assert not np.any(fused[:, frozen | ~mask])
        assert not np.any(demag[:, ~mask])
        return m.demag_field.kernel.copy(), demag, heff, fused

    legacy = run("off", "auto")
    for mode in ("auto", "complex"):
        current = run("auto", mode)
        np.testing.assert_array_equal(current[0], legacy[0])
        for actual, expected in zip(current[1:], legacy[1:]):
            check(actual, expected)


@pytest.mark.parametrize("mode", ["offset", "periodic", "complex", "film"])
def test_ineligible_layouts(mode, monkeypatch):
    monkeypatch.delenv("MUMAXPLUS_FFT_VOLUME", raising=False)
    monkeypatch.setenv("MUMAXPLUS_FFT_TENSOR", "complex" if mode == "complex" else "auto")
    world = mx.World(CELL)
    grid = mx.Grid((7, 5, 1 if mode == "film" else 3))
    target = mx.Grid(grid.size, origin=(1, -1, 2)) if mode == "offset" else grid
    m = mx.Ferromagnet(world, grid)
    if mode == "periodic":
        world.set_pbc((1, 0, 1))
    m.msat, m.magnetization = 8e5, (0.2, -0.7, 0.5)
    brute = mx.StrayField(m, target)
    brute.set_method("brute")
    expected = brute.eval()
    # Restrict the invalid setting to the specific ineligible FFT executor.
    monkeypatch.setenv("MUMAXPLUS_FFT_VOLUME", "invalid")
    check(mx.StrayField(m, target).eval(), expected)


def test_layout_pinned_at_first_plan(monkeypatch):
    monkeypatch.setenv("MUMAXPLUS_FFT_TENSOR", "auto")
    monkeypatch.delenv("MUMAXPLUS_FFT_VOLUME", raising=False)
    world = mx.World(CELL)
    grid = mx.Grid((6, 5, 3))
    m = mx.Ferromagnet(world, grid)
    m.msat, m.magnetization = 8e5, (1, 1, -1)
    fft = mx.StrayField(m, grid)
    expected = fft.eval()
    lazy = mx.StrayField(m, grid)
    monkeypatch.setenv("MUMAXPLUS_FFT_VOLUME", "invalid")
    check(fft.eval(), expected)
    with pytest.raises(ValueError, match="MUMAXPLUS_FFT_VOLUME"):
        lazy.eval()
