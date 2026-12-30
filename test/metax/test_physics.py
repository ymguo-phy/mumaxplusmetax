"""Small, deterministic checks through the public Python interface."""

import numpy as np

import mumaxplus as mx


def test_damped_precession():
    """Sample a spin at four quarter-turns, with damping and no demagnetization."""
    world = mx.World((1e-9, 1e-9, 1e-9))
    magnet = mx.Ferromagnet(world, mx.Grid((1, 1, 1)))
    magnet.enable_demag = False
    magnet.msat = 8e5
    magnet.magnetization = (1, 0, 0)
    alpha, gamma, field = 0.05, 1.7595e11, 0.1
    magnet.alpha = alpha
    magnet.gamma = gamma
    world.bias_magnetic_field = (0, 0, field)

    omega = gamma * field / (1 + alpha**2)
    solver = world.timesolver
    solver.set_method("DormandPrince")
    solver.adaptive_timestep = False
    solver.timestep = 2 * np.pi / (omega * 128)
    errors = []
    for quarter in range(1, 5):
        solver.steps(32)
        phi = quarter * np.pi / 2
        xy = 1 / np.cosh(alpha * phi)
        exact = [xy * np.cos(phi), xy * np.sin(phi), np.tanh(alpha * phi)]
        observed = np.asarray(magnet.magnetization.average())
        errors.append(np.linalg.norm(observed - exact))
        np.testing.assert_allclose(solver.time, phi / omega, rtol=1e-5, atol=0)
        np.testing.assert_allclose(observed, exact, rtol=0, atol=1e-5)
    print(
        f"{mx.GPU_BACKEND} {mx.FP_PRECISION} precession: t={solver.time * 1e12:.5f} ps "
        f"m={observed} max_error={max(errors):.3g}"
    )


def test_weighted_neel():
    """Exercise the production two-sublattice kernel beyond a block boundary."""
    world = mx.World((1e-9, 1e-9, 1e-9))
    grid = mx.Grid((257, 1, 1))
    mask = np.ones(grid.shape, dtype=bool)
    mask.flat[1] = False
    magnet = mx.Antiferromagnet(world, grid, geometry=mask)
    magnet.sub1.msat = 6e5
    magnet.sub2.msat = 2e5
    magnet.sub1.magnetization = (1, 0, 0)
    magnet.sub2.magnetization = (0, 0, 1)
    expected = np.zeros((3, *grid.shape))
    expected[0, mask] = 0.75
    expected[2, mask] = -0.25
    np.testing.assert_allclose(magnet.neel_vector.eval(), expected, atol=1e-7)


def test_neel_local_zero_saturation():
    """Cover two, one and no magnetic sublattices in a single field."""
    world = mx.World((1e-9, 1e-9, 1e-9))
    grid = mx.Grid((4, 1, 1))
    magnet = mx.Antiferromagnet(world, grid)
    magnet.sub1.msat = np.array([0, 6e5, 0, 6e5]).reshape(1, *grid.shape)
    magnet.sub2.msat = np.array([0, 0, 2e5, 2e5]).reshape(1, *grid.shape)
    magnet.sub1.magnetization = (1, 0, 0)
    magnet.sub2.magnetization = (0, 0, 1)
    observed = magnet.neel_vector.eval().reshape(3, 4)
    expected = [[0, 1, 0, 0.75], [0, 0, 0, 0], [0, 0, -1, -0.25]]
    np.testing.assert_array_equal(observed, expected)


def test_noise_local_zero_saturation():
    """Nonmagnetic cells must discard the raw normal sample, including the tail."""
    world = mx.World((1e-9, 1e-9, 1e-9))
    grid = mx.Grid((257, 1, 1))
    magnet = mx.Ferromagnet(world, grid)
    msat = np.full((1, *grid.shape), 8e5)
    msat[..., ::2] = 0
    magnet.msat = msat
    magnet.alpha = 0.05
    magnet.temperature = 300
    magnet.thermal_seed = 103
    noise = magnet.thermal_noise.eval()
    assert np.isfinite(noise).all()
    np.testing.assert_array_equal(noise[..., ::2], 0)
    assert np.any(noise[..., 1::2] != 0)


def test_odd_noise():
    """Odd cell counts require an even-sized scratch allocation for normal RNG."""
    def sample(seed):
        world = mx.World((1e-9, 1e-9, 1e-9))
        magnet = mx.Ferromagnet(world, mx.Grid((257, 1, 1)))
        magnet.msat = 8e5
        magnet.alpha = 0.05
        magnet.temperature = 300
        magnet.thermal_seed = seed
        return magnet.thermal_noise.eval()

    noise = sample(103)
    assert np.isfinite(noise).all()
    assert np.all(noise.reshape(3, -1).std(axis=1) > 0)
    np.testing.assert_array_equal(noise, sample(103))
    assert not np.array_equal(noise, sample(104))


if __name__ == "__main__":
    test_damped_precession()
