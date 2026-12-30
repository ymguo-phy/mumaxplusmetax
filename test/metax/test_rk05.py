"""Stage assembly, normalization and embedded errors shared by V04 and V05."""

import numpy as np
import pytest

import mumaxplus as mx


def make_system(grid, method, geometry=None):
    world = mx.World((2e-9, 2e-9, 2e-9))
    magnet = mx.Ferromagnet(world, grid, geometry=geometry)
    magnet.enable_demag = False
    magnet.msat = 8e5
    magnet.gamma = 1e11
    magnet.alpha = 0
    magnet.magnetization = (1, 0, 0)
    solver = world.timesolver
    solver.set_method(method)
    solver.adaptive_timestep = False
    return world, magnet, solver


@pytest.mark.parametrize(
    "method", ["Heun", "BogackiShampine", "CashKarp", "Fehlberg", "DormandPrince"]
)
def test_masked_damped_precession(method):
    """The field varies in sign, with active cells on both sides of a block boundary."""
    grid = mx.Grid((17, 17, 1), origin=(-8, -8, 0))
    i = np.arange(289).reshape(grid.shape)
    mask = i % 7 != 3
    frozen = i % 13 == 1
    world, magnet, solver = make_system(grid, method, mask)
    alpha = 0.15
    magnet.alpha = alpha
    magnet.frozen_spins = frozen[None].astype(float)
    phase0 = 0.17 * i
    magnet.magnetization = np.stack((np.cos(phase0), np.sin(phase0), 0.0 * i))
    bz = np.linspace(-0.1, 0.1, i.size).reshape(grid.shape)
    magnet.bias_magnetic_field = np.stack((0.0 * i, 0.0 * i, bz))
    solver.steps(5, initial_timestep=1e-12)

    # Independent LLG solution for spins starting in the xy plane.
    angle = 1e11 * bz * 5e-12 / (1 + alpha**2)
    angle[frozen] = 0
    transverse = 1 / np.cosh(alpha * angle)
    exact = np.stack((transverse * np.cos(phase0 + angle),
                      transverse * np.sin(phase0 + angle), np.tanh(alpha * angle)))
    m = magnet.magnetization.get()
    np.testing.assert_array_equal(m[:, ~mask], 0)
    np.testing.assert_allclose(np.linalg.norm(m[:, mask], axis=0), 1, rtol=0, atol=5e-7)
    np.testing.assert_allclose(m[:, mask], exact[:, mask], rtol=0, atol=3e-6)


def test_heun_tail_error_and_rollback():
    """Only the last cell has nonzero error. One trial must be rejected."""
    grid = mx.Grid((4097, 1, 1))
    world, magnet, solver = make_system(grid, "Heun")
    field = np.zeros((3, *grid.shape))
    field[2, 0, 0, -1] = 0.1
    magnet.bias_magnetic_field = field
    solver.adaptive_timestep = True
    solver.max_error = 0.0025
    trial = 1e-11
    solver.steps(1, initial_timestep=trial)

    # Heun's embedded error is half the difference between the two stage
    # increments. The predictor must be normalized before the second torque.
    theta = 1e10 * trial
    scale = np.hypot(1, theta)
    error = 0.5 * theta * np.hypot(theta / scale, 1 / scale - 1)
    dt = trial * solver.headroom * (solver.max_error / error) ** (1 / 3)
    np.testing.assert_allclose(solver.time, dt, rtol=3e-6, atol=0)
    theta = 1e10 * dt
    scale = np.hypot(1, theta)
    accepted = np.array([1 - 0.5 * theta**2 / scale, 0.5 * theta * (1 + 1 / scale), 0])
    m = magnet.magnetization.get().reshape(3, -1)
    np.testing.assert_allclose(m[:, -1], accepted / np.linalg.norm(accepted), atol=1e-6)
    np.testing.assert_array_equal(m[0, :-1], 1)
    np.testing.assert_array_equal(m[1:, :-1], 0)


def test_spin_and_elastic_variables():
    """Advance a normalized spin together with displacement and velocity."""
    grid = mx.Grid((19, 1, 1))
    world, magnet, solver = make_system(grid, "DormandPrince")
    world.bias_magnetic_field = (0, 0, 0.1)
    magnet.enable_elastodynamics = True
    magnet.rho = 5000
    velocity = np.linspace(-3, 5, 3 * 19).reshape(3, *grid.shape)
    acceleration = np.array([2e11, -3e11, 7e11])[:, None, None, None]
    magnet.elastic_velocity = velocity
    magnet.external_body_force = (1e15, -1.5e15, 3.5e15)
    solver.steps(4, initial_timestep=1e-12)
    t = 4e-12
    np.testing.assert_allclose(
        magnet.elastic_velocity.get(), velocity + acceleration * t, rtol=2e-6, atol=2e-6
    )
    np.testing.assert_allclose(
        magnet.elastic_displacement.get(), velocity * t + 0.5 * acceleration * t**2,
        rtol=2e-6, atol=2e-17,
    )
    np.testing.assert_allclose(
        magnet.magnetization.average(), (np.cos(0.04), np.sin(0.04), 0), atol=1e-6
    )
