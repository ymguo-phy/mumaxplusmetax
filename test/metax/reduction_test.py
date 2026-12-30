"""Exercise real GPU reductions through the public MuMax+ API."""

import numpy as np
import pytest

from mumaxplus import Ferromagnet, Grid, NcAfm, World


@pytest.mark.parametrize(
    "n", [1, 31, 32, 33, 63, 64, 65, 255, 256, 257, 513,
          4095, 4096, 4097, 262145, 262401]
)
def test_masked_average_and_max_torque(n):
    """Only the last active cell tilts out of the applied field direction."""
    world = World((1e-9, 1e-9, 1e-9))
    grid = Grid((n, 1, 1))
    mask = (np.arange(n) % 3 != 1).reshape(grid.shape)
    mask.flat[-1] = True
    magnet = Ferromagnet(world, grid, geometry=mask)
    magnet.enable_demag = False
    magnet.alpha = 0.0
    magnet.gamma = 1.0

    m = np.zeros((3, *grid.shape))
    m[0] = 1.0
    # Alternate the last vector and the field to catch stale scalar readbacks.
    for sign, field in [(1, 2.0), (-1, 0.5), (1, 0.0)]:
        m[:, 0, 0, -1] = (0, sign, 0)
        magnet.magnetization = m
        world.bias_magnetic_field = (field, 0, 0)
        np.testing.assert_allclose(
            magnet.magnetization.average(), m[:, mask].mean(axis=1), rtol=1e-6, atol=1e-8
        )
        assert magnet.max_torque() == pytest.approx(field, rel=1e-6, abs=1e-8)


def test_boolean_reductions_last_entry():
    grid = Grid((257, 1, 1))
    regions = np.arange(257, dtype=np.uint32).reshape(grid.shape)
    world = World((1e-9, 1e-9, 1e-9))
    magnet = Ferromagnet(world, grid, regions=regions)
    alpha = np.full((1, *grid.shape), 0.125)
    for value in (0.125, 0.25, 0.125):
        alpha.flat[-1] = value
        magnet.alpha = alpha
        assert magnet.alpha.is_uniform == (value == 0.125)

    magnet.ku1.set_in_region(256, 2.0)
    np.testing.assert_array_equal(magnet.ku1()[0], 2.0 * (regions == 256))
    with pytest.raises(ValueError):
        magnet.ku1.set_in_region(257, 3.0)


def test_max_intracell_angle_last_entry():
    world = World((1e-9, 1e-9, 1e-9))
    grid = Grid((257, 1, 1))
    magnet = NcAfm(world, grid)
    magnet.sub1.magnetization = (1, 0, 0)
    m2 = np.zeros((3, *grid.shape))
    m2[1] = 1.0
    for last, expected in [((1, 0, 0), 2 * np.pi / 3), ((0, 1, 0), np.pi / 6)]:
        m2[:, 0, 0, -1] = last
        magnet.sub2.magnetization = m2
        angle = magnet.max_intracell_angle_between(magnet.sub1, magnet.sub2)
        assert angle == pytest.approx(expected, rel=1e-6)
