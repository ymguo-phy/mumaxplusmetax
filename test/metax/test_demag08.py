"""Compare RK-stage demag sharing with independent, uncached RHS evaluations."""

import numpy as np
import pytest

import mumaxplus as mx


def make_hosts(kinds, uncached):
    world = mx.World((3e-9, 2e-9, 1e-9))
    world.bias_magnetic_field = (0.01, 0.06, 0.03)
    hosts = []
    for j, kind in enumerate(kinds):
        grid = mx.Grid((11, 5, 1), origin=(15 * j, 0, 0))
        z, y, x = np.indices(grid.shape)
        host = kind(world, grid, geometry=(x + y) % 7 != 2)
        for i, sub in enumerate(host.sublattices):
            sub.msat = 8e5 - 1.5e5 * i
            sub.alpha = 0.06
            sub.enable_demag = True
            phase = 0.2 * x - 0.13 * y + 2.4 * i + 0.7 * j
            sub.magnetization = np.stack((np.cos(phase), np.sin(phase), 0.2 + 0.03 * y))
        hosts.append(host)
    if uncached:
        # A time term runs before the first demag evaluation. The solver must
        # bypass the cache for the rest of the step, including rejected trials.
        hosts[0].sub1.bias_magnetic_field.add_time_term(lambda t: (0, 0, 0))
    return world, hosts


@pytest.mark.parametrize("kinds", [
    (mx.Antiferromagnet,), (mx.NcAfm,), (mx.Antiferromagnet, mx.NcAfm),
])
@pytest.mark.parametrize("adaptive", [False, True])
def test_sublattice_trajectories(kinds, adaptive):
    def run(uncached):
        world, hosts = make_hosts(kinds, uncached)
        solver = world.timesolver
        solver.set_method("Heun" if adaptive else "DormandPrince")
        solver.adaptive_timestep = adaptive
        solver.max_error = 1e-4
        trial = 1e-11 if adaptive else 3e-13
        solver.steps(1, initial_timestep=trial)
        if adaptive:
            assert 0 < solver.time < trial
        # The disabled receiver still contributes to the host magnetization.
        hosts[-1].sub2.enable_demag = False
        hosts[0].sub1.msat = 5e5
        solver.steps(3, initial_timestep=solver.timestep)
        return solver.time, np.stack([
            sub.magnetization.get() for host in hosts for sub in host.sublattices
        ])

    expected_time, expected = run(True)
    actual_time, actual = run(False)
    tol = 3e-6 if mx.FP_PRECISION == "SINGLE" else 1e-12
    np.testing.assert_allclose(actual_time, expected_time, rtol=tol, atol=0)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=tol)


def test_dynamic_ms_evaluated_for_each_receiver():
    """A time-dependent host magnetization must never lose a callback."""
    def calls(second_receiver):
        world, (host,) = make_hosts((mx.Antiferromagnet,), False)
        host.sub2.enable_demag = second_receiver
        visits = []

        def ms_term(t):
            visits.append(t)
            return 1e3 * len(visits)

        host.sub1.msat.add_time_term(ms_term)
        solver = world.timesolver
        solver.set_method("Heun")
        solver.adaptive_timestep = False
        visits.clear()
        solver.steps(1, initial_timestep=1e-13)
        return len(visits)

    # Two Heun stages, each reading the source once per active destination.
    assert calls(True) - calls(False) == 2
