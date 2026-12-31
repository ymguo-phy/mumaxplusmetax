"""Wave and block boundaries for the public maximum reductions."""

import numpy as np
import pytest

import mumaxplus as mx


@pytest.mark.parametrize(
    "n,winner",
    [
        (257, 31), (257, 63), (257, 127), (257, 191), (257, 255),
        (4096, 3 * 256 + 63),       # last of four partials
        (65537, 64 * 256 + 63),     # second MACA wave in the final pass
        (262144, 255 * 256 + 255),  # last of 256 partials
    ],
)
def test_nonuniform_maximum(n, winner):
    world = mx.World((2e-9,) * 3)
    grid = mx.Grid((n, 1, 1))
    mask = np.ones(grid.shape, dtype=bool)
    mask.flat[5] = False
    mag = mx.Ferromagnet(world, grid, geometry=mask)
    mag.enable_demag = False
    mag.magnetization = (1, 0, 0)
    mag.gamma = 1
    mag.alpha = 0
    field = np.zeros((3, *grid.shape))
    field[2].flat[0] = np.nan  # Existing per-thread comparison ignores NaNs.
    field[2].flat[5] = 99      # Outside the geometry.
    field[2].flat[1] = 1
    field[1].flat[winner] = -3
    field[2].flat[winner] = 4
    mag.bias_magnetic_field = field
    assert mag.max_torque() == pytest.approx(5, rel=1e-6)


@pytest.mark.parametrize("n,winner", [(256, 191), (65537, 64 * 256 + 63)])
def test_scalar_maximum_in_late_wave(n, winner):
    world = mx.World((2e-9,) * 3)
    grid = mx.Grid((n, 1, 1))
    mag = mx.Antiferromagnet(world, grid)
    mag.enable_demag = False
    mag.msat = 8e5
    mag.afmex_cell = -1e-11
    mag.sub1.magnetization = (1, 0, 0)
    m = np.zeros((3, *grid.shape))
    m[0] = -1
    m[0].flat[winner] = 0
    m[1].flat[winner] = 1
    mag.sub2.magnetization = m
    assert mag.max_intracell_angle() == pytest.approx(np.pi / 2, rel=1e-6)


@pytest.mark.parametrize("n,winner", [(256, 191), (65537, 64 * 256 + 63)])
def test_embedded_error_in_late_wave(n, winner):
    """The only precessing cell must trigger rejection and rollback."""
    world = mx.World((2e-9,) * 3)
    grid = mx.Grid((n, 1, 1))
    mag = mx.Ferromagnet(world, grid)
    mag.enable_demag = False
    mag.magnetization = (1, 0, 0)
    mag.gamma = 1e11
    mag.alpha = 0
    field = np.zeros((3, *grid.shape))
    field[2].flat[winner] = 0.1
    mag.bias_magnetic_field = field
    solver = world.timesolver
    solver.set_method("Heun")
    solver.adaptive_timestep = True
    solver.max_error = 0.0025
    trial = 1e-11
    solver.steps(1, initial_timestep=trial)
    angle = 1e10 * trial
    scale = np.hypot(1, angle)
    error = 0.5 * angle * np.hypot(angle / scale, 1 / scale - 1)
    accepted = trial * solver.headroom * (solver.max_error / error) ** (1 / 3)
    np.testing.assert_allclose(solver.time, accepted, rtol=3e-6, atol=0)
