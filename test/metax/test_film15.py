"""Real sheet spectra and the uniform exchange + demag + LLG path."""

import numpy as np
import pytest

import mumaxplus as mx

pytestmark = pytest.mark.skipif(mx.GPU_VARIANT not in ("V15", "V16", "V17", "V18", "V19", "V20", "V21"), reason="V15 film path")
CELL = (2.3e-9, 2.8e-9, 1.2e-9)
TOL = 2e-5 if mx.FP_PRECISION == "SINGLE" else 2e-11


def check(a, b):
    scale = np.max(np.abs(b))
    assert scale > 0 and np.isfinite(a).all() and np.isfinite(b).all()
    np.testing.assert_allclose(a, b, rtol=0, atol=TOL * scale)


def make(size, mode, patch, masked=False):
    patch.setenv("MUMAXPLUS_FFT_FILM", mode)
    patch.setenv("MUMAXPLUS_FFT_TUNE", "off")
    patch.setenv("MUMAXPLUS_FFT_PADDING", "smooth")
    patch.setenv("MUMAXPLUS_FFT_TENSOR", "auto")
    patch.setenv("MUMAXPLUS_FFT_RANK", "auto")
    patch.setenv("MUMAXPLUS_FUSE_LLG", "1")
    world = mx.World(CELL)
    world.bias_magnetic_field = (0.003, -0.016, 0.05)
    grid = mx.Grid((*size, 1), origin=(-3, 4, -2))
    _, y, x = np.indices(grid.shape)
    mask = (x + 3*y) % 7 != 2
    m = mx.Ferromagnet(world, grid, geometry=mask if masked else None)
    m.enable_demag = True
    m.msat, m.aex = 8e5, 13e-12
    m.alpha, m.gamma = 0.05, 1.7595e11
    m.magnetization = np.stack((np.cos(x/4 + y/7), np.sin(x/3 - y/6), 0.4 + np.cos(y)))
    if masked:
        m.msat = (7e5 + x*1400 + y*200)[None]
        m.frozen_spins = ((x+y) % 5 == 1)[None].astype(float)
    return world, m


@pytest.mark.parametrize("size", [(2, 2), (4, 3), (9, 5), (31, 8), (37, 13), (128, 61)])
@pytest.mark.parametrize("masked", [False, True])
def test_sheet(size, masked, monkeypatch):
    def result(mode):
        world, m = make(size, mode, monkeypatch, masked)
        b = m.demag_field.eval()
        if max(size) <= 9 and not masked:
            direct = mx.StrayField(m, m.grid)
            direct.set_method("brute")
            check(b, direct.eval())
        h = m.effective_field.eval()
        torque = m.llg_torque.eval()
        monkeypatch.setenv("MUMAXPLUS_FUSE_LLG", "0")
        check(torque, m.llg_torque.eval())
        monkeypatch.setenv("MUMAXPLUS_FUSE_LLG", "1")
        solver = world.timesolver
        solver.set_method("DormandPrince")
        solver.adaptive_timestep = False
        solver.steps(3, initial_timestep=3e-15)
        return b, h, torque, m.magnetization.eval(), m.demag_field.eval()

    ref = result("off")
    for mode in ("packed", "auto"):
        for actual, expected in zip(result(mode), ref):
            check(actual, expected)


@pytest.mark.parametrize("change", [
    "anisotropy", "freeze", "alpha", "msat", "bias", "aex", "gamma",
    "disabled", "brute", "other", "dmi", "world_bias", "time_term",
])
def test_recheck_after_plan(change, monkeypatch):
    world, m = make((19, 11), "auto", monkeypatch)
    m.llg_torque.eval()
    _, y, x = np.indices(m.grid.shape)
    if change == "anisotropy":
        m.ku1, m.anisU = 3e4, (0, 0, 1)
    elif change == "freeze":
        m.frozen_spins = (x % 4 == 2)[None].astype(float)
    elif change == "alpha":
        m.alpha = (0.03 + 0.01*x)[None]
    elif change == "msat":
        m.msat = (6e5 + 4000*y)[None]
    elif change == "bias":
        m.bias_magnetic_field = (0.01, -0.03, 0.007)
    elif change == "aex":
        m.aex = (5e-12 + x*1e-13)[None]
    elif change == "gamma":
        m.gamma = (1.65e11 + 1e9*(x+y))[None]
    elif change == "disabled":
        m.enable_demag = False
    elif change == "brute":
        m.demag_field.set_method("brute")
    elif change == "other":
        other = mx.Ferromagnet(world, mx.Grid(m.grid.size, origin=(-3, 4, 1)))
        other.msat, other.magnetization = 7e5, (1, 0, 0)
    elif change == "dmi":
        m.dmi_tensor.set_interfacial_dmi(0.7e-3)
    elif change == "world_bias":
        world.bias_magnetic_field = (0, 0, 0)
        m.aex, m.msat = 8e-12, 5e5
    elif change == "time_term":
        m.alpha.add_time_term(lambda t: 0.09)
    actual = m.llg_torque.eval()
    monkeypatch.setenv("MUMAXPLUS_FUSE_LLG", "0")
    check(actual, m.llg_torque.eval())


@pytest.mark.parametrize("mode", ["complex", "rank3", "line", "column", "volume"])
def test_non_sheet_layout(mode, monkeypatch):
    size = {"line": (17, 1), "column": (1, 11)}.get(mode, (9, 7))
    world, m = make(size, "auto", monkeypatch)
    # An FM can already have its own demag plan. Test a new, independent
    # StrayField below, with all controls set before its construction.
    monkeypatch.setenv("MUMAXPLUS_FFT_FILM", "invalid")
    if mode == "complex":
        monkeypatch.setenv("MUMAXPLUS_FFT_TENSOR", "complex")
    elif mode == "rank3":
        monkeypatch.setenv("MUMAXPLUS_FFT_RANK", "3")
    elif mode == "volume":
        world = mx.World(CELL)
        m = mx.Ferromagnet(world, mx.Grid((5, 4, 3)))
        m.msat, m.magnetization = 8e5, (1, 0, 0)
    fft = mx.StrayField(m, m.grid)
    brute = mx.StrayField(m, m.grid)
    brute.set_method("brute")
    check(fft.eval(), brute.eval())


def test_plan_keeps_film_layout(monkeypatch):
    world, m = make((11, 7), "auto", monkeypatch)
    reference = m.demag_field.eval()
    monkeypatch.setenv("MUMAXPLUS_FFT_FILM", "invalid")
    check(m.demag_field.eval(), reference)
    with pytest.raises(ValueError, match="MUMAXPLUS_FFT_FILM"):
        mx.StrayField(m, m.grid).eval()
