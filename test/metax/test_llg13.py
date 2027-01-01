"""Compare the V13 FFT crop + LLG kernel with separate fields and NumPy."""

import numpy as np
import pytest

import mumaxplus as mx


pytestmark = pytest.mark.skipif(mx.GPU_VARIANT not in ("V13", "V14", "V15", "V16", "V17", "V18", "V19", "V20", "V21"), reason="V13 LLG fusion")
TOL = 4e-6 if mx.FP_PRECISION == "SINGLE" else 2e-13
CELL = (2.1e-9, 1.7e-9, 2.4e-9)


def check(actual, expected):
    peak = np.max(np.abs(expected))
    assert peak > 0 and np.isfinite(actual).all() and np.isfinite(expected).all()
    np.testing.assert_allclose(actual, expected, rtol=0, atol=peak * TOL)


@pytest.mark.parametrize("size,mode", [
    ((19, 1, 1), "line"),
    ((37, 13, 1), "film"),
    ((7, 4, 3), "volume"),
    ((37, 13, 1), "complex"),
    ((7, 4, 3), "periodic"),
])
def test_fused_llg(size, mode, monkeypatch):
    # Both output conventions: leading block for the real tensor, trailing
    # block for a forced complex spectrum or periodic image sums.
    monkeypatch.setenv("MUMAXPLUS_FFT_TENSOR", "complex" if mode == "complex" else "auto")
    monkeypatch.setenv("MUMAXPLUS_FFT_PADDING", "smooth")
    world = mx.World(CELL)
    grid = mx.Grid(size, origin=(0, 0, 0) if mode == "periodic" else (-3, 2, -1))
    z, y, x = np.indices(grid.shape)
    mask = (x + 2*y + z) % 7 != 3
    frozen = (3*x + y + z) % 11 == 0
    m = mx.Ferromagnet(world, grid, geometry=mask)
    if mode == "periodic":
        world.set_pbc((1, 0, 0))
    m.enable_demag = True
    m.msat = (7e5 + x * 1200)[None]
    m.aex, m.ku1, m.anisU = 8e-12, 2.5e4, (0, 0, 1)
    m.alpha = (0.02 + 0.003*x)[None]
    m.gamma = (1.6e11 + 1e9*(x + y))[None]
    m.frozen_spins = frozen[None].astype(float)
    world.bias_magnetic_field = (0.011, -0.03, 0.015)
    m.magnetization = np.stack((np.cos(x - y), np.sin(x + z), 0.3 + 0.1*y))

    monkeypatch.setenv("MUMAXPLUS_FUSE_LLG", "0")
    reference = m.llg_torque.eval()
    heff, demag = m.effective_field.eval(), m.demag_field.eval()
    damping, energy = m.damping_torque.eval(), m.demag_energy()
    spin = m.magnetization.get().astype(float)
    alpha = m.alpha.eval().astype(float)
    gamma = m.gamma.eval().astype(float)
    mxh = np.cross(spin, heff, axis=0)
    cpu = -gamma / (1 + alpha**2) * (mxh + alpha*np.cross(spin, mxh, axis=0))
    cpu[:, frozen | ~mask] = 0

    monkeypatch.delenv("MUMAXPLUS_FUSE_LLG")
    check(m.llg_torque.eval(), cpu)
    monkeypatch.setenv("MUMAXPLUS_FUSE_LLG", "1")
    actual = m.llg_torque.eval()
    check(actual, reference)
    assert not np.any(actual[:, frozen | ~mask])
    check(m.effective_field.eval(), heff)
    check(m.demag_field.eval(), demag)
    check(m.damping_torque.eval(), damping)
    np.testing.assert_allclose(m.demag_energy(), energy, rtol=TOL, atol=0)
    np.testing.assert_array_equal(m.magnetization.get(), spin)


@pytest.mark.parametrize("case", ["brute", "disabled", "strain", "afm", "external", "stt"])
def test_other_contributions(case, monkeypatch):
    world = mx.World(CELL)
    world.bias_magnetic_field = (0.011, -0.03, 0.015)
    grid = mx.Grid((7, 5, 1))
    if case == "afm":
        host = mx.Antiferromagnet(world, grid)
        host.sub2.msat, host.sub2.magnetization = 4e5, (-1, 0, 0)
        m = host.sub1
    else:
        m = mx.Ferromagnet(world, grid)
    m.enable_demag = case != "disabled"
    m.msat, m.alpha = 8e5, 0.08
    m.magnetization = np.random.default_rng(13).normal(size=(3, *grid.shape))
    if case == "brute":
        m.demag_field.set_method("brute")
    elif case == "strain":
        m.B1, m.rigid_norm_strain = -2e6, (0.01, -0.02, 0.0)
        assert np.any(m.magnetoelastic_field.eval())
    elif case == "external":
        other = mx.Ferromagnet(world, mx.Grid(grid.size, origin=(0, 0, 2)))
        other.msat, other.magnetization = 6e5, (1, 0, 0)
        assert np.any(m.stray_field_from_magnet(other).eval())
    elif case == "stt":
        m.enable_zhang_li_torque = True
        m.enable_slonczewski_torque = False
        m.jcur, m.pol, m.xi = (1e12, 0, 0), 0.6, 0.05
        assert np.any(m.spin_transfer_torque.eval())
    monkeypatch.setenv("MUMAXPLUS_FUSE_LLG", "0")
    reference = m.torque.eval()
    monkeypatch.setenv("MUMAXPLUS_FUSE_LLG", "1")
    check(m.torque.eval(), reference)


def test_dynamic_order(monkeypatch):
    world = mx.World(CELL)
    m = mx.Ferromagnet(world, mx.Grid((9, 5, 1)))
    m.msat, m.alpha, m.magnetization = 8e5, 0.1, (1, 0, 0)
    m.enable_demag = True
    visits = []

    def record(name, value):
        def term(t):
            visits.append(name)
            return value
        return term

    m.bias_magnetic_field.add_time_term(record("bias", (0, 0, 0.025)))
    m.msat.add_time_term(record("ms", 1e3))
    m.alpha.add_time_term(record("alpha", 0.1))
    m.gamma.add_time_term(record("gamma", 1e8))
    m.frozen_spins.add_time_term(record("frozen", 0.0))
    visits.clear()
    monkeypatch.setenv("MUMAXPLUS_FUSE_LLG", "0")
    reference = m.llg_torque.eval()
    ordered = visits.copy()
    assert "bias" in ordered and "ms" in ordered
    assert ordered[-3:] == ["alpha", "gamma", "frozen"]
    visits.clear()
    monkeypatch.setenv("MUMAXPLUS_FUSE_LLG", "1")
    check(m.llg_torque.eval(), reference)
    assert visits == ordered


def test_policy_is_llg_only(monkeypatch):
    world = mx.World(CELL)
    m = mx.Ferromagnet(world, mx.Grid((5, 3, 1)))
    m.msat, m.magnetization = 8e5, (1, 0, 0)
    monkeypatch.setenv("MUMAXPLUS_FUSE_LLG", "invalid")
    assert np.isfinite(m.effective_field.eval()).all()
    with pytest.raises(ValueError, match="MUMAXPLUS_FUSE_LLG"):
        m.llg_torque.eval()
