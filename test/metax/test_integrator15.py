"""V15 homogeneous volume stencil, integrated steps and fallback comparisons."""
import numpy as np
import pytest

import mumaxplus as mx

pytestmark = pytest.mark.skipif(mx.GPU_VARIANT not in ("V15", "V16", "V17", "V18", "V19", "V20", "V21"), reason="V15 volume integrator")
CELL = (2.3e-9, 3.7e-9, 1.6e-9)
A, MS = 13e-12, 8e5
TOL = 5e-6 if mx.FP_PRECISION == "SINGLE" else 3e-13
EX = "MUMAXPLUS_VOLUME_EXCHANGE"
RK = "MUMAXPLUS_VOLUME_RK"


def create(size, mask=None, periodic=False):
    grid = mx.Grid(size, origin=(0, 0, 0) if periodic else (-7, 4, -1))
    w = mx.World(CELL, pbc_repetitions=(int(periodic), 0, 0),
                 mastergrid=mx.Grid((size[0] if periodic else 0, 0, 0)))
    m = mx.Ferromagnet(w, grid, geometry=mask)
    m.enable_demag = False
    m.aex, m.msat, m.alpha, m.gamma = A, MS, 0.05, 1.7595e11
    m.magnetization = np.random.default_rng(15).normal(size=(3, *grid.shape))
    w.bias_magnetic_field = (0.015, -0.08, 0.1)
    return w, m


@pytest.mark.parametrize("size", [(1, 1, 17), (7, 1, 3), (1, 13, 4), (3, 5, 7),
                                  (257, 2, 2), (63, 17, 5), (128, 64, 8)])
def test_volume_bonds(size, monkeypatch):
    w, m = create(size)
    u = m.magnetization.eval().astype(np.float64)
    expected = np.zeros_like(u)
    # Sum forward bonds once, scatter to the two ends. No periodic wrap.
    for axis, c in enumerate(CELL):
        view = np.moveaxis(expected, -1-axis, 0)
        delta = np.diff(np.moveaxis(u, -1-axis, 0), axis=0) * (2*A/(MS*c*c))
        view[:-1] += delta
        view[1:] -= delta
    monkeypatch.setenv(EX, "1")
    m.enable_openbc = size[0] % 2 == 1
    h = m.exchange_field.eval()
    full = m.effective_field.eval()
    bias = np.array(w.bias_magnetic_field).reshape(3, 1, 1, 1)
    np.testing.assert_allclose(h, expected, rtol=TOL, atol=TOL)
    np.testing.assert_allclose(full, expected+bias, rtol=TOL, atol=TOL)
    monkeypatch.setenv(EX, "0")
    np.testing.assert_allclose(full, m.effective_field.eval(), rtol=TOL, atol=TOL)


@pytest.mark.parametrize("kind", ["mask", "periodic", "dynamic", "varying", "local",
                                  "anisotropy", "dmi", "inter", "scale", "zero_ms"])
def test_exchange_dispatch_rechecked(kind, monkeypatch):
    shape = (3, 5, 7)
    mask = np.indices(shape).sum(axis=0) % 4 != 0 if kind == "mask" else None
    w, m = create(shape[::-1], mask, kind == "periodic")
    m.effective_field.eval()
    calls = []
    if kind == "dynamic":
        def term(t):
            calls.append(t)
            return A/2
        m.aex.add_time_term(term)
    elif kind == "varying":
        m.aex = A * (1 + np.indices(shape)[0][None])
    elif kind == "local":
        m.bias_magnetic_field = (0.07, 0.15, -0.02)
    elif kind == "anisotropy":
        m.ku1, m.anisU = 4e5, (0, 0, 1)
    elif kind == "dmi":
        m.dmi_tensor.set_interfacial_dmi(1.5e-3)
    elif kind == "inter":
        m.inter_exchange = 2*A
    elif kind == "scale":
        m.scale_exchange = 0.5
    elif kind == "zero_ms":
        m.msat = 0
    def evaluate(flag):
        calls.clear()
        monkeypatch.setenv(EX, flag)
        result = m.effective_field.eval()
        if kind == "dynamic":
            assert calls
        assert np.isfinite(result).all()
        return result
    np.testing.assert_allclose(evaluate("1"), evaluate("0"), rtol=TOL, atol=TOL)


@pytest.mark.parametrize("method", ["Heun", "BogackiShampine", "CashKarp",
                                    "Fehlberg", "DormandPrince"])
@pytest.mark.parametrize("masked", [False, True])
def test_volume_rk(method, masked, monkeypatch):
    size = (11, 7, 4)
    z, y, x = np.indices(size[::-1])
    mask = ((x + 2*y + z) % 5 != 1) if masked else None

    def run(flag):
        monkeypatch.setenv(RK, flag)
        monkeypatch.setenv(EX, flag)
        w, m = create(size, mask)
        m.enable_demag = True
        m.frozen_spins = ((2*x+y+z) % 9 == 1)[None].astype(float)
        solver = w.timesolver
        solver.set_method(method)
        solver.adaptive_timestep = False
        solver.steps(7, initial_timestep=1e-15)
        data = m.magnetization.eval()
        assert np.isfinite(data).all()
        if masked:
            assert not np.any(data[:, ~mask])
        return data, float(m.total_energy())

    a, ea = run("0")
    b, eb = run("1")
    np.testing.assert_allclose(a, b, rtol=0, atol=TOL)
    np.testing.assert_allclose(ea, eb, rtol=TOL, atol=0)


def test_rollback(monkeypatch):
    def run(flag):
        monkeypatch.setenv(RK, flag)
        w, m = create((7, 5, 9))
        m.magnetization = (1, 0, 0)
        m.alpha, m.gamma = 0, 1e11
        w.bias_magnetic_field = (0, 0, 0.1)
        solver = w.timesolver
        solver.set_method("Heun")
        solver.adaptive_timestep = True
        solver.max_error = 0.0025
        solver.steps(1, initial_timestep=1e-11)
        assert 0 < solver.time < 1e-11
        return solver.time, m.magnetization.eval()

    t, state = run("1")
    other_t, other = run("0")
    np.testing.assert_equal(t, other_t)
    np.testing.assert_array_equal(state, other)


@pytest.mark.parametrize("option", [RK, EX])
def test_volume_switch_is_active(option, monkeypatch):
    w, m = create((9, 5, 3))
    w.timesolver.adaptive_timestep = False
    monkeypatch.setenv(option, "bad")
    with pytest.raises(ValueError, match=option):
        w.timesolver.steps(1, initial_timestep=1e-14)


@pytest.mark.parametrize("size", [(1, 1, 11), (9, 1, 7), (1, 9, 7), (4, 3, 2),
                                  (5, 7, 3), (65, 9, 8)])
def test_fused_volume_torque(size, monkeypatch):
    w, m = create(size)
    m.enable_demag = True
    monkeypatch.setenv("MUMAXPLUS_FUSE_LLG", "1")
    monkeypatch.setenv(EX, "1")
    m.llg_torque.eval()

    def read(fused):
        mx._cpp.fft_profile_start(1)
        try:
            tau = m.llg_torque.eval()
        finally:
            rows = mx._cpp.fft_profile_stop()
        assert len(rows) == 1 and rows[0]["fused_exchange"] == fused
        return tau

    def check(actual, reference):
        assert np.isfinite(actual).all()
        peak = np.max(np.abs(reference))
        np.testing.assert_allclose(actual, reference, rtol=0, atol=peak*TOL)

    fast = read(True)
    monkeypatch.setenv(EX, "0")
    check(fast, read(False))
    # Change parameters in place. The FFT plan must remain usable.
    monkeypatch.setenv(EX, "1")
    m.aex, m.msat = A/2, MS*0.9
    w.bias_magnetic_field = (0.02, -0.04, -0.05)
    changed = read(True)
    monkeypatch.setenv("MUMAXPLUS_FUSE_LLG", "0")
    check(changed, read(False))
    monkeypatch.setenv("MUMAXPLUS_FUSE_LLG", "1")
    m.ku1, m.anisU = 1.5e5, (0, 0, 1)
    anis = read(False)
    monkeypatch.setenv("MUMAXPLUS_FUSE_LLG", "0")
    check(anis, read(False))
