"""V07 single-layer batched transforms and opt-in smooth padding."""

import numpy as np
import pytest

import mumaxplus as mx


pytestmark = pytest.mark.skipif(
    mx.GPU_VARIANT in ("BASELINE", "V03", "V04", "V05", "V06"),
    reason="Requires the V07 FFT plan controls",
)


@pytest.mark.parametrize("rank", ["auto", "3"])
@pytest.mark.parametrize("padding", ["compact", "smooth"])
@pytest.mark.parametrize(
    "nz,dz,pbc", [(1, 0, False), (1, -1, False), (1, 0, True), (2, 0, False)]
)
def test_plan_against_direct_sum(monkeypatch, rank, padding, nz, dz, pbc):
    monkeypatch.setenv("MUMAXPLUS_FFT_RANK", rank)
    monkeypatch.setenv("MUMAXPLUS_FFT_PADDING", padding)
    world = mx.World(
        (1e-9, 1.3e-9, 2.4e-9),
        pbc_repetitions=(1, 0, 0) if pbc else (0, 0, 0),
        mastergrid=mx.Grid((16, 0, 0)) if pbc else mx.Grid((0, 0, 0)),
    )
    source = mx.Grid((13, 17, nz), origin=(1, -3, 0))
    target = mx.Grid((13, 17, nz), origin=(2, -4, dz))
    z, y, x = np.indices(source.shape)
    mask = (x + 2 * y + 3 * z) % 7 != 1
    magnet = mx.Ferromagnet(world, source, geometry=mask)
    magnet.msat = (7e5 + 1e4 * (x + 2 * y))[None, ...]
    fft = mx.StrayField(magnet, target)
    direct = mx.StrayField(magnet, target)
    direct.set_method("brute")
    # Check that the FFT really grew and the independent reference did not.
    compact = (6, 2 * nz - 1, 34, 26)
    padded = (6, 1, 36, 28) if nz == 1 and padding == "smooth" else compact
    assert fft.kernel.shape == padded
    assert direct.kernel.shape == compact

    phase = 0.3 * x - 0.2 * y + 0.4 * z
    texture = np.stack((np.cos(phase), np.sin(phase), 0.4 + 0.2 * np.cos(phase)))
    texture /= np.linalg.norm(texture, axis=0)
    tol = 2e-5 if mx.FP_PRECISION == "SINGLE" else 1e-11
    for state in (texture, (0, 0, 1), -texture):
        magnet.magnetization = state
        actual, expected = fft.eval(), direct.eval()
        peak = np.abs(expected).max()
        assert peak > 0 and np.isfinite(peak) and np.isfinite(actual).all()
        np.testing.assert_allclose(actual, expected, rtol=0, atol=peak * tol)
        if dz:
            # A rank-two transform for displaced sheets still needs xz and yz.
            assert all(np.abs(component).max() > 1e-6 for component in actual[:2])


@pytest.mark.parametrize("option", ["MUMAXPLUS_FFT_PADDING", "MUMAXPLUS_FFT_RANK"])
def test_reject_unknown_policy(monkeypatch, option):
    world = mx.World((1e-9,) * 3)
    grid = mx.Grid((2, 3, 1))
    magnet = mx.Ferromagnet(world, grid)
    monkeypatch.setenv(option, "invalid")
    with pytest.raises(ValueError, match=option):
        mx.StrayField(magnet, grid)


def test_checked_displacement(monkeypatch):
    monkeypatch.setenv("MUMAXPLUS_FFT_PADDING", "smooth")
    world = mx.World((1e-9,) * 3)
    source = mx.Grid((2, 1, 1), origin=(4, 0, 0))
    magnet = mx.Ferromagnet(world, source)
    target = mx.Grid((2, 1, 1), origin=(-(2**31), 0, 0))
    with pytest.raises(OverflowError, match="FFT index range"):
        mx.StrayField(magnet, target)
