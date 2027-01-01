"""Eight-layer short FFTs. Exercise the two layouts on new executors."""

import numpy as np
import pytest

import mumaxplus as mx
from mumaxplus.util.constants import MU0


pytestmark = pytest.mark.skipif(mx.GPU_VARIANT not in ("V19", "V20", "V21"), reason="V19 eight-layer FFT")
TOL = 2e-5 if mx.FP_PRECISION == "SINGLE" else 1e-11
LAYOUTS = ("legacy", "auto")


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    for key in ("TENSOR", "FILM", "VOLUME", "PLAN", "RANK", "PADDING"):
        monkeypatch.delenv("MUMAXPLUS_FFT_" + key, raising=False)
    monkeypatch.setenv("MUMAXPLUS_FFT_CACHE", "off")
    monkeypatch.setenv("MUMAXPLUS_FFT_TUNE", "off")
    monkeypatch.setenv("MUMAXPLUS_FUSE_LLG", "1")


def model(patch, xy, layout, holes=False):
    patch.setenv("MUMAXPLUS_FFT8", layout or "auto")
    patch.setenv("MUMAXPLUS_FFT_SPLIT", "fused" if layout else "native")
    world = mx.World((2e-9, 3e-9, 1.5e-9))
    world.bias_magnetic_field = (0.01, 0.04, 0.07)
    grid = mx.Grid((*xy, 8), origin=(5, -4, 1))
    z, y, x = np.indices(grid.shape)
    mask = (x + 5*y + 3*z) % 13 != 1 if holes else None
    m = mx.Ferromagnet(world, grid, geometry=mask)
    m.msat = (750000 + 800*x + 500*y + 1200*z)[None] if holes else 8e5
    m.alpha, m.aex, m.gamma = 0.05, 13e-12, 1.7595e11
    m.magnetization = np.stack((np.sin(x-z), 0.2+np.cos(y+x), 1.2+np.sin(z-y)))
    return world, m, mask


def selected(layout):
    row = mx._cpp.fft_split_info()
    expected = "fused" if layout else "native"
    assert row["requested"] == row["selected"] == expected and row["source"] == "forced"
    assert row["fft8"] == (layout or "none")
    assert row["fft_xyz"][2] == 16


def close(value, ref):
    assert np.isfinite(value).all() and np.isfinite(ref).all()
    scale = np.max(np.abs(ref))
    assert scale > 0
    np.testing.assert_allclose(value, ref, rtol=0, atol=TOL*scale)


@pytest.mark.parametrize("xy", [(8, 9), (15, 8), (128, 64)])
@pytest.mark.parametrize("holes", [False, True])
def test_eight_fields(monkeypatch, xy, holes):
    # Respectively 162 (two valid tail lanes), 256 and 16512 XY frequencies.
    def fields(layout):
        w, m, mask = model(monkeypatch, xy, layout, holes)
        b = m.demag_field.eval()
        selected(layout)
        torque = m.llg_torque.eval()
        if holes:
            assert not np.any(b[:, ~mask]) and not np.any(torque[:, ~mask])
        return b, m.effective_field.eval(), torque

    native = fields(None)
    for layout in LAYOUTS:
        for value, ref in zip(fields(layout), native):
            close(value, ref)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("phase", range(3))
def test_eight_impulses(monkeypatch, layout, phase):
    # One signed source per layer. Shift the input component to exercise
    # all six independent entries of the real-space kernel at both edges.
    nx, ny = 10, 5
    w, m, _ = model(monkeypatch, (nx, ny), layout)
    spin = np.zeros((3, 8, ny, nx))
    spin[0] = 1
    ms = np.zeros((1, 8, ny, nx))
    sites = []
    for z in range(8):
        x, y = 9*z//7, 4*(7-z)//7
        axis = (phase + z) % 3
        amplitude = (490000 + 13000*z)*(-1 if z % 2 else 1)
        spin[:, z, y, x] = np.eye(3)[axis] * np.sign(amplitude)
        ms[0, z, y, x] = abs(amplitude)
        sites.append((x, y, z, axis, amplitude))
    m.msat, m.magnetization = ms, spin
    field = mx.StrayField(m, m.grid)
    actual = field.eval()
    selected(layout)
    kernel = np.asarray(field.kernel, dtype=np.float64)
    kz, ky, kx = kernel.shape[-3:]
    columns = ([0, 3, 4], [3, 1, 5], [4, 5, 2])
    expected = np.zeros_like(spin)
    for x, y, z, axis, amplitude in sites:
        expected -= MU0 * amplitude * kernel[columns[axis], kz-8-z:kz-z,
                                             ky-ny-y:ky-y, kx-nx-x:kx-x]
    close(actual, expected)


@pytest.mark.parametrize("xy", [(12, 9), (16, 8), (128, 64)])
def test_eight_steps(monkeypatch, xy):
    def evolve(layout):
        w, m, _ = model(monkeypatch, xy, layout)
        solver = w.timesolver
        solver.set_method("DormandPrince")
        solver.adaptive_timestep = False
        solver.steps(8, initial_timestep=1e-14)
        selected(layout)
        return m.magnetization.eval(), m.demag_field.eval(), m.llg_torque.eval(), float(m.total_energy())

    native = evolve(None)
    for layout in LAYOUTS:
        for value, ref in zip(evolve(layout), native):
            close(value, ref)
