"""V20 fixed-step film fusion, numerical agreement and eligibility changes."""
import numpy as np
import pytest

import mumaxplus as mx


pytestmark = pytest.mark.skipif(mx.GPU_VARIANT not in ("V20", "V21"), reason="V20 film step")
SINGLE = mx.FP_PRECISION == "SINGLE"
OPTION = "MUMAXPLUS_FILM_RK"
DT = 1e-14
TOL = 2e-5 if SINGLE else 1e-11


def model(size=(19, 11, 1), *, mask=False):
    world = mx.World((2.3e-9, 3.1e-9, 1.6e-9))
    world.bias_magnetic_field = (0.013, -0.022, 0.09)
    grid = mx.Grid(size, origin=(-2, 5, -1))
    z, y, x = np.indices(grid.shape)
    geometry = (x + y) % 5 != 1 if mask else None
    m = mx.Ferromagnet(world, grid, geometry=geometry)
    m.alpha, m.gamma, m.aex, m.msat = 0.05, 1.7595e11, 13e-12, 8e5
    m.magnetization = np.stack((np.cos(x/5 + y/7), np.sin(x/7 - y/6), 0.7 + 0.1*z))
    solver = world.timesolver
    solver.set_method("DormandPrince")
    solver.adaptive_timestep = False
    return world, m, solver


def advance(solver, n, *, eligible):
    before = mx._cpp.film_rk_steps()
    solver.steps(n, initial_timestep=DT)
    assert mx._cpp.film_rk_steps() - before == (n if eligible and SINGLE else 0)


@pytest.mark.parametrize("size,mode", [
    ((2, 2, 1), "native"), ((17, 9, 1), "native"), ((31, 13, 1), "auto"),
    ((128, 64, 1), "native"), ((256, 128, 1), "tiled"), ((512, 256, 1), "auto"),
])
def test_film_dp(size, mode, monkeypatch):
    monkeypatch.setenv("MUMAXPLUS_FFT_SPLIT", mode)
    monkeypatch.setenv("MUMAXPLUS_FFT_TUNE", "off")
    monkeypatch.setenv("MUMAXPLUS_FFT_CACHE", "off")

    def run(enabled):
        if enabled:
            monkeypatch.delenv(OPTION, raising=False)
        else:
            monkeypatch.setenv(OPTION, "0")
        world, m, solver = model(size)
        positions = []
        for n in (1, 3, 4):
            advance(solver, n, eligible=enabled)
            positions.append((solver.time, m.magnetization.eval(), float(m.total_energy())))
            world.bias_magnetic_field = (-0.03, 0.01, 0.11)
            m.alpha, m.msat = 0.08, 6.5e5
        return positions

    for (ta, a, ea), (tb, b, eb) in zip(run(True), run(False)):
        assert ta == tb and np.isfinite(a).all() and np.isfinite(ea)
        np.testing.assert_allclose(a, b, rtol=0, atol=TOL)
        np.testing.assert_allclose(np.linalg.norm(a, axis=0), 1, rtol=0, atol=TOL)
        np.testing.assert_allclose(ea, eb, rtol=TOL, atol=0)


def test_toggle_same_solver_and_profile(monkeypatch):
    world, m, solver = model()
    for enabled in (False, True, False, True):
        monkeypatch.setenv(OPTION, "1" if enabled else "0")
        mx._cpp.fft_profile_start(6)
        try:
            advance(solver, 1, eligible=enabled)
        finally:
            rows = mx._cpp.fft_profile_stop()
        assert len(rows) == 6
        assert all(r["mode"] == "llg" and r["fused_exchange"] for r in rows)
    before = mx._cpp.film_rk_steps()
    m.llg_torque.eval()
    m.demag_field.eval()
    assert mx._cpp.film_rk_steps() == before


@pytest.mark.parametrize("change", [
    "adaptive", "method", "brute", "disable", "frozen", "local", "alpha", "other",
    "temperature", "current", "anisotropy", "dmi", "mask", "volume", "line",
    "callback", "no_fusion", "complex", "packed",
])
def test_fallback(change, monkeypatch):
    if change == "packed":
        monkeypatch.setenv("MUMAXPLUS_FFT_FILM", "packed")
    if change == "complex":
        monkeypatch.setenv("MUMAXPLUS_FFT_TENSOR", "complex")
    monkeypatch.setenv(OPTION, "1")
    size = {"volume": (9, 7, 3), "line": (13, 1, 1)}.get(change, (9, 7, 1))
    world, m, solver = model(size, mask=change == "mask")
    advance(solver, 1, eligible=change not in ("packed", "complex", "mask", "volume", "line"))
    calls = []
    if change == "adaptive":
        solver.adaptive_timestep = True
    elif change == "method":
        solver.set_method("Heun")
    elif change == "brute":
        m.demag_field.set_method("brute")
    elif change == "disable":
        m.enable_demag = False
    elif change == "frozen":
        m.frozen_spins = 1
    elif change == "local":
        m.bias_magnetic_field = (0.01, 0.01, 0)
    elif change == "alpha":
        m.alpha = (0.02 + 0.001*np.indices(m.grid.shape)[2])[None]
    elif change == "other":
        other = mx.Ferromagnet(world, mx.Grid(size, origin=(0, 0, 3)))
        other.msat, other.magnetization = 5e5, (1, 0, 0)
    elif change == "temperature":
        m.temperature, m.thermal_seed = 25, 12345
    elif change == "current":
        m.jcur, m.pol = (1e10, 0, 0), 0.3
    elif change == "anisotropy":
        m.ku1, m.anisU = 3e4, (0, 0, 1)
    elif change == "dmi":
        m.dmi_tensor.set_interfacial_dmi(0.7e-3)
    elif change == "callback":
        def term(t):
            calls.append(t)
            return (0, 0, 0)
        m.bias_magnetic_field.add_time_term(term)
        calls.clear()
    elif change == "no_fusion":
        monkeypatch.setenv("MUMAXPLUS_FUSE_LLG", "0")
    start = solver.time
    advance(solver, 1, eligible=False)
    assert solver.time > start and np.isfinite(m.magnetization.eval()).all()
    if change == "callback":
        np.testing.assert_allclose((np.asarray(calls)-start)/DT,
                                   [0, 1/5, 3/10, 4/5, 8/9, 1, 1], atol=2e-6)


def test_bad_option_keeps_state(monkeypatch):
    world, m, solver = model()
    monkeypatch.setenv(OPTION, "invalid")
    if SINGLE:
        initial, t = m.magnetization.eval(), solver.time
        with pytest.raises(ValueError, match=OPTION):
            solver.steps(1, initial_timestep=DT)
        np.testing.assert_array_equal(initial, m.magnetization.eval())
        assert solver.time == t
    else:
        advance(solver, 1, eligible=False)


def test_failed_method_change_keeps_tableau(monkeypatch):
    ref_world, ref_m, ref_solver = model()
    advance(ref_solver, 1, eligible=True)
    world, m, solver = model()
    solver.adaptive_timestep = True
    with monkeypatch.context() as patch:
        patch.setenv("MUMAXPLUS_FUSE_LLG", "invalid")
        with pytest.raises(ValueError, match="MUMAXPLUS_FUSE_LLG"):
            solver.set_method("Heun")
    solver.adaptive_timestep = False
    advance(solver, 1, eligible=True)
    np.testing.assert_allclose(m.magnetization.eval(), ref_m.magnetization.eval(),
                               rtol=0, atol=TOL)
    assert solver.time == ref_solver.time
