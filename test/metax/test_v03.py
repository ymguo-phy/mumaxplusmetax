"""Numerical checks shared by the baseline and optimized builds."""

import numpy as np
import pytest

import mumaxplus as mx


def make_film(n=4097):
    world = mx.World((2e-9, 2e-9, 2e-9))
    magnet = mx.Ferromagnet(world, mx.Grid((n, 1, 1)))
    magnet.enable_demag = False
    magnet.msat = 8e5
    return world, magnet


def test_last_angle_and_fresh_readback():
    """Exercise maxAbsValue, including tails after the block-count cap."""
    world, magnet = make_film(262401)
    magnet.aex = 1e-11
    v = np.zeros((3, 1, 1, 262401))
    v[0] = 1
    for last, angle in [((0, 1, 0), np.pi / 2), ((-1, 0, 0), np.pi), ((1, 0, 0), 0)]:
        v[:, 0, 0, -1] = last
        magnet.magnetization = v
        assert magnet.max_angle() == pytest.approx(angle, abs=2e-6)
        np.testing.assert_array_equal(magnet.magnetization.get(), v)


def test_adaptive_precession_with_tail():
    """Only the final cell moves. A missing partial gives a false zero error."""
    world, magnet = make_film()
    m = np.zeros((3, 1, 1, 4097))
    m[2] = 1
    m[:, 0, 0, -1] = (1, 0, 0)
    magnet.magnetization = m
    magnet.alpha = 0
    magnet.gamma = 1e11
    world.bias_magnetic_field = (0, 0, 0.1)
    solver = world.timesolver
    solver.set_method("DormandPrince")
    solver.adaptive_timestep = True
    solver.max_error = 1e-6
    solver.run(np.pi / 2e10)
    out = magnet.magnetization.get()
    np.testing.assert_allclose(out[:, 0, 0, -1], (0, 1, 0), atol=1e-5)
    np.testing.assert_array_equal(out[..., :-1], m[..., :-1])


def test_relaxation_in_constant_field():
    """Include self-dot reductions in the torque-controlled phase of relax()."""
    world, magnet = make_film()
    magnet.magnetization = (1, 0, 0)
    world.bias_magnetic_field = (0, 0, 0.1)
    solver = world.timesolver
    initial_time = solver.time
    was_adaptive = solver.adaptive_timestep
    magnet.relax(tol=1e-6)
    assert solver.time == initial_time
    assert solver.adaptive_timestep == was_adaptive
    final = magnet.magnetization.get()
    assert np.isfinite(final).all()
    np.testing.assert_allclose(final[2], 1, rtol=0, atol=2e-5)
    assert np.max(np.abs(final[:2])) < 1e-3


@pytest.mark.parametrize("n", [127, 4097])
def test_tensor_average(n):
    """Keep the six-component pointer table and all six batched outputs distinct."""
    world, magnet = make_film(n)
    magnet.enable_elastodynamics = True
    displacement = np.zeros((3, 1, 1, n))
    x = np.arange(n, dtype=float)
    for comp, scale in enumerate([1.0, -2.0, 3.0]):
        displacement[comp, 0, 0] = scale * 1e-12 * (x + np.sin(x / 13.0))
    magnet.elastic_displacement = displacement
    field = magnet.strain_tensor
    values = field.eval()
    assert values.shape == (6, 1, 1, n)
    reference = values.astype(np.float64).mean(axis=(1, 2, 3))
    assert np.count_nonzero(np.abs(reference) > 1e-5) == 3
    np.testing.assert_allclose(field.average(), reference, rtol=2e-5, atol=1e-9)


def test_stream_order_for_repeated_copies():
    """Read back data after a sequence of temporaries and host writes."""
    world, magnet = make_film(4096)
    magnet.magnetization = (1, 0, 0)
    magnet.gamma = 1e11
    magnet.alpha = 0
    for index in range(1, 9):
        scale = (-1) ** index * index / 16
        world.bias_magnetic_field = (0, 0, scale)
        # Read a scalar as well as a full field; neither may see old data.
        assert magnet.max_torque() == pytest.approx(1e11 * abs(scale), rel=2e-6)
        torque = magnet.torque()
        np.testing.assert_allclose(torque[1], 1e11 * scale, rtol=2e-6)
        np.testing.assert_array_equal(torque[[0, 2]], 0)
