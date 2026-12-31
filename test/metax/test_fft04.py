"""Compare repeated FFT convolutions with direct real-space summation."""

import numpy as np
import pytest

import mumaxplus as mx


def checked_field(fft, brute, target):
    actual = fft.eval()
    expected = brute.eval()
    assert actual.shape == expected.shape == (3, *target.shape)
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    # A field component can vanish by symmetry. Normalize absolute errors by
    # the peak over the entire field instead of dividing by a near-zero cell.
    peak = np.abs(expected).max()
    assert peak > 0
    tol = 2e-5 if mx.FP_PRECISION == "SINGLE" else 1e-11
    np.testing.assert_allclose(actual, expected, rtol=0, atol=tol * peak)
    return actual


def executors(magnet, target):
    # Retain both executors: changing the method on a single object would
    # recreate its plans and hide stale padding or overwritten kernel spectra.
    fft = mx.StrayField(magnet, target)
    brute = mx.StrayField(magnet, target)
    fft.set_method("fft")
    brute.set_method("brute")
    return fft, brute


@pytest.mark.parametrize(
    "source_size,target_size,offset",
    [
        # 3 + 3 - 1 = 5 remains odd, testing the R2C row stride.
        pytest.param((3, 4, 1), (3, 4, 1), (0, 0, 0), id="odd-transform"),
        pytest.param((8, 5, 1), (8, 5, 1), (0, 0, 0), id="padded-even"),
        pytest.param((15, 9, 1), (16, 10, 1), (-2, 1, 0), id="offset-tail"),
        pytest.param((5, 4, 2), (4, 3, 3), (1, -1, -1), id="volume"),
    ],
)
def test_reused_fft_matches_direct_sum(source_size, target_size, offset):
    world = mx.World((1e-9, 1.7e-9, 2.3e-9))
    origin = (-3, 2, -1)
    source = mx.Grid(source_size, origin=origin)
    target = mx.Grid(target_size, origin=tuple(a + b for a, b in zip(origin, offset)))
    z, y, x = np.indices(source.shape)
    mask = (3 * x + 2 * y + z) % 7 != 4
    mask.flat[0] = mask.flat[-1] = True
    magnet = mx.Ferromagnet(world, source, geometry=mask)
    magnet.msat = (6e5 + 1e4 * (x + 2 * y + 3 * z))[None, ...]
    fft, brute = executors(magnet, target)
    phase = 0.37 * x - 0.61 * y + 0.8 * z
    texture = np.stack((np.cos(phase), np.sin(phase), 0.5 + 0.2 * np.cos(2 * phase)))
    texture /= np.linalg.norm(texture, axis=0)
    # Vary all components, including the first and last source cells.
    for state in (texture, (0, 1, 0), -texture):
        magnet.magnetization = state
        checked_field(fft, brute, target)


@pytest.mark.parametrize("dz", [-1, 1])
def test_out_of_plane_impulse_at_edge(dz):
    """A single-layer source and target can still require both xz and yz."""
    world = mx.World((1e-9, 1.7e-9, 2.3e-9))
    source = mx.Grid((6, 3, 1))
    target = mx.Grid((7, 4, 1), origin=(-1, 0, dz))
    magnet = mx.Ferromagnet(world, source)
    magnet.magnetization = (0, 0, 1)
    fft, brute = executors(magnet, target)
    for corner in (0, -1):
        msat = np.zeros((1, *source.shape))
        msat.flat[corner] = 8e5
        magnet.msat = msat
        field = checked_field(fft, brute, target)
        for component in field[:2]:
            assert np.max(np.abs(component)) > 1e-6


@pytest.mark.skipif(mx.GPU_VARIANT not in ("V04", "V05", "V06", "V07", "V08", "V09", "V10", "V11"), reason="Requires the FFT grid overflow guard")
def test_padded_grid_limit():
    # Both grids fit in int individually. 46340 * 46341 also fits, but
    # rounding the second axis to 46342 must fail before allocating the kernel.
    world = mx.World((1e-9, 1e-9, 1e-9))
    magnet = mx.Ferromagnet(world, mx.Grid((1, 2, 1)))
    with pytest.raises(OverflowError, match="FFT index range"):
        mx.StrayField(magnet, mx.Grid((46340, 46340, 1)))
