"""Dormand-Prince regressions shared by the reference and V0.4 builds."""

import numpy as np

import mumaxplus as mx


def make_spin():
    world = mx.World((2e-9, 2e-9, 2e-9))
    magnet = mx.Ferromagnet(world, mx.Grid((17, 1, 1)))
    magnet.enable_demag = False
    magnet.msat = 8e5
    magnet.magnetization = (1, 0, 0)
    magnet.gamma = 1e11
    magnet.alpha = 0
    world.bias_magnetic_field = (0, 0, 0.1)
    solver = world.timesolver
    solver.adaptive_timestep = False
    solver.set_method("DormandPrince")
    return world, magnet, solver


def test_fixed_step_field_reversal():
    """Changing the field between calls must immediately affect the first stage."""
    world, magnet, solver = make_spin()
    solver.steps(10, initial_timestep=1e-11)
    np.testing.assert_allclose(
        magnet.magnetization.average(), (np.cos(1), np.sin(1), 0), atol=3e-6
    )
    world.bias_magnetic_field = (0, 0, -0.1)
    solver.steps(10)
    np.testing.assert_allclose(magnet.magnetization.average(), (1, 0, 0), atol=3e-6)


def test_fixed_step_dynamic_callback_order():
    """Stateful time terms must still see both evaluations at the endpoint."""
    world, magnet, solver = make_spin()
    calls = []

    def record(t):
        calls.append(t)
        return (0, 0, 0)

    magnet.bias_magnetic_field.add_time_term(record)
    calls.clear()
    dt = 1e-12
    solver.steps(1, initial_timestep=dt)
    np.testing.assert_allclose(
        np.array(calls) / dt, [0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1, 1], atol=1e-6
    )


def test_adaptive_rejection_restores_initial_state():
    """Force a rejected trial and check the accepted phase against elapsed time."""
    world, magnet, solver = make_spin()
    solver.adaptive_timestep = True
    solver.max_error = 1e-6
    trial = 3e-10
    solver.steps(1, initial_timestep=trial)
    assert 0 < solver.time < trial
    phase = 1e10 * solver.time
    np.testing.assert_allclose(
        magnet.magnetization.average(), (np.cos(phase), np.sin(phase), 0), atol=1e-5
    )


def test_fixed_step_seeded_noise_matches_full_stages():
    """A zero time term forces all stages without changing the applied field."""
    def trajectory(with_callback):
        world, magnet, solver = make_spin()
        magnet.alpha = 0.05
        magnet.temperature = 100
        magnet.thermal_seed = 12345
        if with_callback:
            magnet.bias_magnetic_field.add_time_term(lambda t: (0, 0, 0))
        solver.steps(4, initial_timestep=1e-14)
        return magnet.magnetization.get()

    reference = trajectory(True)
    assert np.std(reference[2]) > 1e-6
    np.testing.assert_allclose(trajectory(False), reference, rtol=0, atol=2e-6)
