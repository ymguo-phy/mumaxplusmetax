"""V12 tensor spectra and batched FFTs checked against real-space fields."""

import numpy as np
import pytest

import mumaxplus as mx
from mumaxplus.util.constants import MU0


pytestmark = pytest.mark.skipif(mx.GPU_VARIANT not in ("V12", "V13", "V14", "V15", "V16", "V17", "V18", "V19", "V20", "V21"), reason="V12 spectral path")
TOL = 2e-5 if mx.FP_PRECISION == "SINGLE" else 1e-11


def check(actual, expected):
    assert actual.shape == expected.shape
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    peak = np.max(np.abs(expected))
    assert peak > 0
    np.testing.assert_allclose(actual, expected, rtol=0, atol=peak * TOL)


@pytest.mark.parametrize(
    "size,shift",
    [
        pytest.param((3, 2, 1), (0, 0, 0), id="odd-5-by-3"),
        pytest.param((8, 6, 1), (0, 0, 0), id="even-film"),
        pytest.param((7, 4, 2), (0, 0, 0), id="odd-depth"),
        pytest.param((4, 5, 4), (0, 0, 0), id="even-volume"),
        pytest.param((8, 6, 1), (-1, 2, 0), id="shifted-film"),
        pytest.param((8, 6, 1), (0, 0, -1), id="other-layer"),
        pytest.param((4, 5, 4), (1, 0, -1), id="shifted-volume"),
    ],
)
def test_tensor_columns(size, shift):
    # Equal dimensions alone do not imply a symmetric self-interaction.
    world = mx.World((1e-9, 1.3e-9, 2.7e-9))
    source = mx.Grid(size, origin=(-5, 3, -2))
    target = mx.Grid(size, origin=tuple(a + b for a, b in zip(source.origin, shift)))
    magnet = mx.Ferromagnet(world, source)
    fft = mx.StrayField(magnet, target)
    brute = mx.StrayField(magnet, target)
    brute.set_method("brute")
    kernel = fft.kernel.copy()
    for corner in (0, -1):
        ms = np.zeros((1, *source.shape))
        ms.flat[corner] = 8e5
        magnet.msat = ms
        # Each orientation isolates one column. Reuse the same spectra so a
        # misplaced batch or an in-place write into the tensor is observable.
        for axis in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
            magnet.magnetization = axis
            check(fft.eval(), brute.eval())
    np.testing.assert_array_equal(fft.kernel, kernel)


@pytest.mark.parametrize("size", [(12, 8, 1), (8, 6, 4)])
@pytest.mark.parametrize("periodic", [False, True])
def test_alternating_components(size, periodic):
    # Distinct high frequencies in each channel stress Nyquist planes and
    # real/imaginary cross terms. Nonuniform Ms also excites interior bins.
    world = mx.World((2e-9, 1.6e-9, 2.3e-9))
    grid = mx.Grid(size)
    magnet = mx.Ferromagnet(world, grid)
    if periodic:
        world.set_pbc((1, 1, int(size[2] > 1)))
    z, y, x = np.indices(grid.shape)
    magnet.msat = (5e5 + 1200 * (x + 2*y + 3*z))[None, ...]
    spin = np.stack(((-1.)**x, 2 * (-1.)**(y + z), 3 * (-1.)**(x + y + z)))
    magnet.magnetization = spin / np.linalg.norm(spin, axis=0)
    direct = mx.StrayField(magnet, grid)
    direct.set_method("brute")
    check(magnet.demag_field.eval(), direct.eval())


@pytest.mark.parametrize("size", [(512, 256, 1), (513, 257, 1)])
def test_sparse_large_film(size, monkeypatch):
    # Sparse sources let us compare every output against a direct sum in
    # linear time, including the extra leading margin of the 1050 x 540 FFT.
    monkeypatch.setenv("MUMAXPLUS_FFT_PADDING", "smooth")
    world = mx.World((1.8e-9, 1.6e-9, 2.5e-9))
    grid = mx.Grid(size)
    magnet = mx.Ferromagnet(world, grid)
    field = mx.StrayField(magnet, grid)
    kernel = field.kernel
    nx, ny, _ = size
    ky, kx = kernel.shape[-2:]
    assert (kx, ky) == ((1024, 512) if nx == 512 else (1050, 540))
    ms = np.zeros((1, *grid.shape))
    m = np.zeros((3, *grid.shape))
    m[0] = 1
    expected = np.zeros_like(m)
    columns = ([0, 3, 4], [3, 1, 5], [4, 5, 2])
    for x, y, axis, value in (
        (0, 0, 0, 8e5),
        (nx - 1, ny - 1, 1, 7e5),
        (0, ny - 1, 2, 5e5),
        (nx // 2, ny // 2, 0, 6e5),
    ):
        ms[0, 0, y, x] = value
        m[:, 0, y, x] = np.eye(3)[axis]
        expected -= MU0 * value * kernel[
            columns[axis], :, ky-ny-y:ky-y, kx-nx-x:kx-x
        ]
    magnet.msat = ms
    magnet.magnetization = m
    check(field.eval(), expected)


def test_far_reflections():
    # A fixed switching radius uses the independent per-cell implementation.
    # At distance >= 16 all cells are in the asymptotic branch for both rules.
    world = mx.World((2e-9,) * 3)
    grid = mx.Grid((23, 17, 4))
    magnet = mx.Ferromagnet(world, grid)
    k = mx.StrayField(magnet, grid).kernel
    direct = mx.StrayField(magnet, grid)
    direct.switch_radius = 10e-9
    ref = direct.kernel
    nz, ny, nx = k.shape[1:]
    z, y, x = np.ogrid[:nz, :ny, :nx]
    far = (x-nx+23)**2 + (y-ny+17)**2 + (z-nz+4)**2 >= 16**2
    assert np.isfinite(k).all()
    for actual, expected in zip(k, ref):
        check(actual[far], expected[far])


def test_complex_control(monkeypatch):
    # Force the old complex multiplication on the identical padded geometry.
    world = mx.World((1.1e-9, 1.5e-9, 2.0e-9))
    grid = mx.Grid((41, 23, 4))
    magnet = mx.Ferromagnet(world, grid)
    magnet.msat = 8e5
    z, y, x = np.indices(grid.shape)
    m = np.stack((np.sin(x + z), np.cos(y - z), 1.0 + np.cos(x + y)**2))
    magnet.magnetization = m / np.linalg.norm(m, axis=0)
    monkeypatch.setenv("MUMAXPLUS_FFT_TENSOR", "complex")
    ref = mx.StrayField(magnet, grid).eval()
    monkeypatch.setenv("MUMAXPLUS_FFT_TENSOR", "auto")
    check(mx.StrayField(magnet, grid).eval(), ref)
    monkeypatch.setenv("MUMAXPLUS_FFT_TENSOR", "invalid")
    with pytest.raises(ValueError, match="MUMAXPLUS_FFT_TENSOR"):
        mx.StrayField(magnet, grid).eval()
