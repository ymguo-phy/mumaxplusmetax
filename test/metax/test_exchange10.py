"""Check exchange and bias fusion against a CPU sum over undirected bonds."""

import numpy as np
import pytest

import mumaxplus as mx


CELL = (2.3e-9, 3.7e-9, 1.6e-9)
A, MS = 13e-12, 8e5
TOL = 4e-6 if mx.FP_PRECISION == "SINGLE" else 2e-13


def bonds(m, mask, aex, msat, periodic_x):
    """Count each forward bond once and scatter its field to both endpoints."""
    field = np.zeros_like(m)
    energy = 0.0
    for axis, length in zip((-1, -2, -3), CELL):
        active = mask & np.roll(mask, -1, axis)
        if not (periodic_x and axis == -1):
            np.moveaxis(active, axis, 0)[-1] = False
        delta = (np.roll(m, -1, axis) - m) * active
        field += 2 * aex / (msat * length**2) * (delta - np.roll(delta, 1, axis))
        energy += aex / length**2 * np.sum(delta**2)
    return field, energy * np.prod(CELL)


@pytest.mark.parametrize("size,mode", [
    ((1, 1, 1), "film"),
    ((1, 67, 1), "film"),
    ((259, 1, 1), "film"),
    ((37, 13, 1), "film"),
    ((19, 7, 1), "open"),
    ((19, 7, 1), "mask"),
    ((19, 7, 1), "periodic"),
    ((19, 7, 1), "time_aex"),
    ((19, 7, 1), "time_msat"),
    ((19, 7, 1), "local"),
    ((19, 7, 1), "anisotropy"),
    ((19, 7, 3), "volume"),
])
def test_exchange_and_world_bias(size, mode):
    periodic = mode == "periodic"
    grid = mx.Grid(size, origin=(0, 0, 0) if periodic else (-8, 5, -2))
    world = mx.World(CELL, pbc_repetitions=(int(periodic), 0, 0),
                     mastergrid=mx.Grid((size[0] if periodic else 0, 0, 0)))
    z, y, x = np.indices(grid.shape)
    mask = np.ones(grid.shape, dtype=bool)
    if mode == "mask":
        mask[(2 * x + y) % 7 == 1] = False
    magnet = mx.Ferromagnet(world, grid, geometry=mask if mode == "mask" else None)
    magnet.enable_demag = False
    magnet.enable_openbc = mode == "open"
    magnet.aex, magnet.msat = A, MS
    phase = 0.61 * x - 0.43 * y + 0.91 * z
    magnet.magnetization = np.stack((np.cos(phase), np.sin(phase), 0.2 * np.cos(2 * phase)))
    m = magnet.magnetization.eval().astype(np.float64)
    extra = np.zeros_like(m)
    if mode == "time_aex":
        magnet.aex.add_time_term(lambda t: A * 0.25 * t * 1e12)
    elif mode == "time_msat":
        magnet.msat.add_time_term(lambda t: MS * 0.5 * t * 1e12)
    elif mode == "local":
        extra[1] = 0.015 * np.cos(phase)
        magnet.bias_magnetic_field = extra
    elif mode == "anisotropy":
        magnet.ku1, magnet.anisU = 4e5, (0, 0, 1)
        extra[2] = 2 * 4e5 * m[2] / MS

    for i, bias in enumerate(((0.11, -0.05, 0.17), (0, 0, 0), (-0.08, 0.02, 0.03))):
        world.timesolver.time = i * 1e-12
        world.bias_magnetic_field = bias
        aex = A * (1 + 0.25 * i) if mode == "time_aex" else A
        msat = MS * (1 + 0.5 * i) if mode == "time_msat" else MS
        exchange, energy = bonds(m, mask, aex, msat, periodic)
        effective = exchange + extra + np.asarray(bias)[:, None, None, None] * mask
        np.testing.assert_allclose(magnet.effective_field.eval(), effective, rtol=TOL, atol=TOL)
        np.testing.assert_allclose(magnet.exchange_field.eval(), exchange, rtol=TOL, atol=TOL)
        np.testing.assert_allclose(magnet.exchange_energy(), energy, rtol=TOL, atol=0)


@pytest.mark.skipif(mx.GPU_VARIANT in ("BASELINE", "V03", "V04", "V05", "V06",
                                       "V07", "V08", "V09"),
                    reason="Earlier variants retain the last evaluated time term")
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("parameter", ["msat", "aex", "anisU"])
def test_remove_time_terms(masked, parameter):
    grid = mx.Grid((11, 5, 1))
    world = mx.World(CELL)
    mask = np.ones(grid.shape, dtype=bool)
    mask[0, 1, 1] = False
    m = mx.Ferromagnet(world, grid, geometry=mask if masked else None)
    m.aex, m.msat, m.ku1, m.anisU = A, MS, 4e5, (0, 0, 1)
    m.enable_demag = False
    m.magnetization = np.random.default_rng(9).normal(size=(3, *grid.shape))
    field = m.anisotropy_field if parameter == "anisU" else m.exchange_field
    original, energy = field.eval(), m.exchange_energy()
    delta = {"aex": A / 2, "msat": MS / 2, "anisU": (1, 0, 0)}[parameter]
    param = getattr(m, parameter)
    param.add_time_term(lambda t: delta)
    assert not np.allclose(field.eval(), original)
    param.remove_time_terms()
    np.testing.assert_allclose(field.eval(), original, rtol=TOL, atol=TOL)
    np.testing.assert_allclose(m.exchange_energy(), energy, rtol=TOL, atol=0)


def test_rejected_uniform_film_step():
    # Same Heun trial, once with a world field and once with a local field.
    def advance(uniform_world):
        world = mx.World(CELL)
        m = mx.Ferromagnet(world, mx.Grid((257, 3, 1)))
        m.enable_demag = False
        m.aex, m.msat, m.alpha, m.gamma = A, MS, 0.0, 1e11
        m.magnetization = (1, 0, 0)
        if uniform_world:
            world.bias_magnetic_field = (0, 0, 0.1)
        else:
            m.bias_magnetic_field = (0, 0, 0.1)
        solver = world.timesolver
        solver.set_method("Heun")
        solver.adaptive_timestep = True
        solver.max_error = 0.0025
        solver.steps(1, initial_timestep=1e-11)
        assert 0 < solver.time < 1e-11
        return solver.time, m.magnetization.eval()

    t, state = advance(True)
    other_t, other_state = advance(False)
    np.testing.assert_allclose(t, other_t, rtol=TOL, atol=0)
    np.testing.assert_allclose(state, other_state, rtol=0, atol=TOL)


@pytest.mark.parametrize("parameter", ["aex", "msat", "inter_exchange", "scale_exchange"])
def test_material_change(parameter):
    """Re-evaluate dispatch after changing a material on a two-cell film."""
    world = mx.World(CELL)
    world.bias_magnetic_field = (0.0, 0.0, 0.1)
    m = mx.Ferromagnet(world, mx.Grid((2, 1, 1)))
    m.enable_demag = False
    m.aex, m.msat = A, MS
    m.magnetization = np.array([[1, 0], [0, 1], [0, 0]], dtype=float)[:, None, None, :]
    msat = np.array([MS, MS])

    def check(stiffness):
        delta = np.array([[-1, 1], [1, -1], [0, 0]])
        field = 2 * stiffness / CELL[0]**2 * delta / msat
        field[2] += 0.1
        np.testing.assert_allclose(m.effective_field.eval()[:, 0, 0], field, rtol=TOL, atol=TOL)

    check(A)
    if parameter == "aex":
        m.aex = np.array([A, 2 * A]).reshape(1, 1, 1, 2)
        check(4 * A / 3)  # harmonic mean
    elif parameter == "msat":
        msat[1] = 0.5 * MS
        m.msat = msat.reshape(1, 1, 1, 2)
        check(A)
    elif parameter == "inter_exchange":
        m.inter_exchange = 0.6 * A
        check(0.6 * A)
    else:
        m.scale_exchange = 0.75
        check(0.75 * A)
