"""V11 lazy planning, linear transforms and the fused demag accumulation."""
import os

import numpy as np
import pytest

import mumaxplus as mx
from mumaxplus.util.constants import MU0


pytestmark = pytest.mark.skipif(mx.GPU_VARIANT not in ("V11", "V12", "V13", "V14", "V15", "V16", "V17", "V18", "V19", "V20", "V21"), reason="V11 demag path")
TOL = 3e-5 if mx.FP_PRECISION == "SINGLE" else 2e-11


def check(actual, expected):
    peak = float(np.max(np.abs(expected)))
    assert peak > 0 and np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, rtol=0, atol=peak * TOL)


@pytest.mark.parametrize("n", [1, 3, 13, 64, 257])
@pytest.mark.parametrize("dz", [0, 1])
def test_line_against_sum(n, dz, monkeypatch):
    monkeypatch.setenv("MUMAXPLUS_FFT_RANK", "auto")
    world = mx.World((1.1e-9, 1.2e-9, 2.1e-9))
    grid = mx.Grid((n, 1, 1), origin=(-4, 3, 0))
    target = mx.Grid((n, 1, 1), origin=(-4, 3, dz))
    magnet = mx.Ferromagnet(world, grid)
    magnet.msat = 8e5
    fft = mx.StrayField(magnet, target)
    direct = mx.StrayField(magnet, target)
    direct.set_method("brute")
    for m in ((1, 0, 0), (0, 0, 1)):
        magnet.magnetization = m
        check(fft.eval(), direct.eval())


def test_deferred_policy_and_invalidation(monkeypatch):
    world = mx.World((2e-9,) * 3)
    grid = mx.Grid((13, 17, 1))
    magnet = mx.Ferromagnet(world, grid)
    magnet.msat = 0
    magnet.magnetization = (0, 0, 1)
    monkeypatch.setenv("MUMAXPLUS_FFT_PADDING", "smooth")
    sf = mx.StrayField(magnet, grid)
    assert not np.any(sf.eval())
    with pytest.raises(ValueError, match="order"):
        sf.order = 2
    assert sf.order == 11
    monkeypatch.setenv("MUMAXPLUS_FFT_PADDING", "compact")
    # Creation freezes options. Materializing the kernel does not change them.
    assert sf.kernel.shape == (6, 1, 36, 28)
    magnet.msat = 8e5
    before = sf.eval()
    sf.order = 9
    assert sf.kernel.shape == (6, 1, 34, 26)
    assert sf.order == 9
    after = sf.eval()
    sf.set_method("brute")
    check(after, sf.eval())
    sf.set_method("fft")
    sf.order = 11
    check(sf.eval(), before)


def test_backend_default_padding(monkeypatch):
    monkeypatch.delenv("MUMAXPLUS_FFT_PADDING", raising=False)
    world = mx.World((1e-9,) * 3)
    grid = mx.Grid((13, 17, 1))
    magnet = mx.Ferromagnet(world, grid)
    sf = mx.StrayField(magnet, grid)
    shape = (36, 28) if mx.GPU_BACKEND == "METAX" else (34, 26)
    assert sf.kernel.shape[-2:] == shape


@pytest.mark.parametrize("size", [(13, 1, 1), (17, 9, 1), (7, 5, 2)])
@pytest.mark.parametrize("masked", [True, False])
def test_fused_demag_accumulation(size, masked):
    world = mx.World((2e-9, 1.7e-9, 3e-9))
    world.bias_magnetic_field = (0.1, -0.3, 0.4)
    grid = mx.Grid(size, origin=(-7, 3, 1))
    z, y, x = np.indices(grid.shape)
    mask = (x + 2 * y + z) % 7 != 2 if masked else np.ones(grid.shape, bool)
    mag = mx.Ferromagnet(world, grid, geometry=mask)
    mag.msat = (6e5 + 2500 * (x + y + 2 * z))[None, ...]
    mag.aex = 1.3e-11
    for sign in (1, -1):
        mag.magnetization = (sign, 2, 3)
        mag.enable_demag = False
        base = mag.effective_field.eval()
        mag.enable_demag = True
        h = mag.demag_field.eval()
        actual = mag.effective_field.eval()
        check(actual, base + h)
        assert np.all(actual[:, ~mask] == 0)
        check(mag.demag_field.eval(), h)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_far_dipole_limit(axis):
    # A one-cell source and target at large separation avoid allocating a
    # large grid. For a cube the axial far field tends to (-2,1,1)/(4 pi r^3).
    world = mx.World((2e-9,) * 3)
    mag = mx.Ferromagnet(world, mx.Grid((1, 1, 1)))
    for distance in (46341, 65536, -262144):
        offset = [0, 0, 0]
        offset[axis] = distance
        sf = mx.StrayField(mag, mx.Grid((1, 1, 1), origin=tuple(offset)))
        diag = sf.kernel[:3, 0, 0, 0]
        expected = np.ones(3)
        expected[axis] = -2
        np.testing.assert_allclose(diag * (4 * np.pi * abs(distance)**3),
                                   expected, rtol=2e-6, atol=0)


@pytest.mark.parametrize("materialized", ["none", "kernel", "eval", "brute"])
def test_external_field_tracks_pbc(materialized):
    world = mx.World((2e-9,) * 3)
    grid = mx.Grid((8, 3, 1))
    mag = mx.Ferromagnet(world, grid)
    mag.msat = 8e5
    mag.magnetization = (1, 0, 0)
    field = mx.StrayField(mag, grid)
    if materialized == "kernel":
        _ = field.kernel
    if materialized == "brute":
        field.set_method("brute")
    if materialized in ("brute", "eval"):
        field.eval()
    for period, repetitions in ((8, 1), (12, 1), (12, 2), (0, 0)):
        if period:
            world.set_pbc((repetitions, 0, 0), mx.Grid((period, 0, 0)))
        else:
            world.unset_pbc()
        direct = mx.StrayField(mag, grid)
        direct.set_method("brute")
        check(field.eval(), direct.eval())
        check(field.kernel, direct.kernel)


# Invoke explicitly in a separate Python process. A native assert in a broken
# vendor library cannot be caught as a Python exception in the main test suite.
def long_line():
    if mx.GPU_VARIANT not in ("V11", "V12", "V13", "V14", "V15", "V16", "V17", "V18", "V19", "V20", "V21"):
        raise RuntimeError("Run this isolated probe with the V11, V12, V13, V14, V15, V16, V17, V18, V19 or V20 extension")
    n = 262144
    world = mx.World((2e-9,) * 3)
    grid = mx.Grid((n, 1, 1))
    mag = mx.Ferromagnet(world, grid)
    mag.magnetization = (1, 0, 0)
    sf = mx.StrayField(mag, grid)
    kernel = sf.kernel
    length = kernel.shape[-1]
    print(mx._cpp.runtime_device()["name"], mx.FP_PRECISION, "line", n,
          "fft", length, "rank", os.getenv("MUMAXPLUS_FFT_RANK", "auto"), flush=True)
    assert length == 2 * n and np.isfinite(kernel).all()
    for i in (0, n - 1):
        ms = np.zeros((1, 1, 1, n))
        ms.flat[i] = 8e5
        mag.msat = ms
        expected = -MU0 * 8e5 * kernel[[0, 3, 4], :, :, length-n-i:length-i]
        field = sf.eval()
        check(field, expected)
        print("impulse", i, "max_abs_T", float(np.max(np.abs(field-expected))))
    print("PASS", mx.GPU_VARIANT, "long line")


if __name__ == "__main__":
    long_line()
