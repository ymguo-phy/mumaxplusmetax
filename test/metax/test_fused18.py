"""Exercise the fused 16-, 24- and 32-point outer transforms on actual fields."""

import gc

import numpy as np
import pytest

import mumaxplus as mx
from mumaxplus.util.constants import MU0


pytestmark = pytest.mark.skipif(mx.GPU_VARIANT not in ("V18", "V19", "V20", "V21"), reason="V18 outer-axis FFT")
SPLIT = "MUMAXPLUS_FFT_SPLIT"
THICKNESSES = (8, 12, 16)
DOUBLE = mx.FP_PRECISION == "DOUBLE"
TOL = 1e-11 if DOUBLE else 2e-5


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    for key in ("TENSOR", "FILM", "VOLUME", "PLAN", "RANK", "PADDING"):
        monkeypatch.delenv("MUMAXPLUS_FFT_" + key, raising=False)
    # Keep convolution sizing independent of the split policy under test.
    monkeypatch.setenv("MUMAXPLUS_FFT_CACHE", "off")
    monkeypatch.setenv("MUMAXPLUS_FFT_TUNE", "off")
    monkeypatch.setenv("MUMAXPLUS_FUSE_LLG", "1")


def model(patch, shape, mode, material="uniform", index=0):
    # Set this before the world is constructed: the solver can plan early.
    patch.setenv(SPLIT, mode)
    w = mx.World((2.5e-9, 3e-9, (1.5 + index)*1e-9))
    w.bias_magnetic_field = (0.03, -0.02, 0.08)
    grid = mx.Grid(shape, origin=(6, -3, -8))
    z, y, x = np.indices(grid.shape)
    mask = (x + 4*y + 7*z) % 11 != 3 if material == "holes" else None
    m = mx.Ferromagnet(w, grid, geometry=mask)
    m.aex, m.alpha, m.gamma = 13e-12, 0.05, 1.7595e11
    m.msat = 8e5 if material == "uniform" else (710000 + 1700*x + 2700*y + 3700*z)[None]
    m.magnetization = np.stack((np.cos(0.8*x + y + index), 0.3 + np.sin(y - 0.7*z),
                                1.1 + np.cos(x - y + 0.4*z)))
    return w, m, mask


def close(actual, expected):
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    peak = np.max(np.abs(expected))
    assert peak > 0
    np.testing.assert_allclose(actual, expected, atol=TOL*peak, rtol=0)


def chosen(shape, mode):
    row = mx._cpp.fft_split_info()
    assert row["requested"] == mode
    assert row["shared_workspace"] == (row["inner_workspace_bytes"] > 0)
    if mode == "native" or (not DOUBLE and mx.GPU_VARIANT not in ("V19", "V20", "V21")):
        assert not row["shared_workspace"] and row["inner_workspace_bytes"] == 0
    assert tuple(row["fft_xyz"]) == tuple(2*n if n > 3 else 2*n-1 for n in shape)
    if mode == "fused":
        assert (row["selected"], row["source"]) == ("fused", "forced")
        assert row["inner_batch"] == 3*shape[2] and row["outer_batch"] == 0
        assert row["extra_bytes"] == 0
    if mode == "native":
        assert row["selected"] == "native"
    return row


@pytest.mark.parametrize("nz", THICKNESSES)
@pytest.mark.parametrize("material", ["uniform", "varying", "holes"])
def test_fused_field_and_torque(monkeypatch, nz, material):
    # (8+1)*18 = 162 half-spectrum bins leaves a two-bin tail at width 32.
    shape = (8, 9, nz)

    def run(policy):
        w, m, mask = model(monkeypatch, shape, policy, material)
        field = m.demag_field.eval()
        chosen(shape, policy)
        torque = m.llg_torque.eval()
        if mask is not None:
            assert not np.any(field[:, ~mask]) and not np.any(torque[:, ~mask])
        return field, m.effective_field.eval(), torque

    reference = run("native")
    for result, expected in zip(run("fused"), reference):
        close(result, expected)


@pytest.mark.parametrize("nz", THICKNESSES)
@pytest.mark.parametrize("phase", range(3))
def test_fused_layer_impulses(monkeypatch, nz, phase):
    # Probe one displaced, signed impulse in every layer. Rotating the input
    # axis exercises all tensor columns at the first and last physical layer.
    shape = (9, 5, nz)
    nx, ny, _ = shape
    w, m, _ = model(monkeypatch, shape, "fused")
    sites = []
    ms = np.zeros((1, *m.grid.shape))
    spin = np.zeros((3, *m.grid.shape))
    spin[0] = 1
    for z in range(nz):
        x, y = (2*z+1) % nx, (3*z+2) % ny
        if z == 0:
            x, y = 0, ny-1
        elif z == nz-1:
            x, y = nx-1, 0
        axis = (z+phase) % 3
        amplitude = (500000 + 11000*z) * (-1 if z % 2 else 1)
        ms[0, z, y, x] = abs(amplitude)
        spin[:, z, y, x] = np.eye(3)[axis] * np.sign(amplitude)
        sites.append((x, y, z, axis, amplitude))
    m.msat, m.magnetization = ms, spin
    field = mx.StrayField(m, m.grid)
    actual = field.eval()
    chosen(shape, "fused")

    # Convolve directly on the public real-space tensor, without either FFT.
    kernel = np.asarray(field.kernel, dtype=np.float64)
    kx, ky, kz = kernel.shape[-3:][::-1]
    columns = ([0, 3, 4], [3, 1, 5], [4, 5, 2])
    expected = np.zeros_like(spin)
    for x, y, z, axis, amplitude in sites:
        expected -= MU0 * amplitude * kernel[columns[axis], kz-nz-z:kz-z,
                                             ky-ny-y:ky-y, kx-nx-x:kx-x]
    close(actual, expected)


@pytest.mark.parametrize("nz", THICKNESSES)
def test_fused_plan_lifetime(monkeypatch, nz):
    # The two grids have the same FFT layout, but different physical tensors.
    shape = (15, 6, nz)

    def create(policy, index):
        w, m, _ = model(monkeypatch, shape, policy, index=index)
        f = m.demag_field
        values = f.eval()
        chosen(shape, policy)
        return w, m, f, values

    refs = [create("native", i)[3] for i in range(2)]
    assert not np.allclose(*refs)
    first, second = (create("fused", i) for i in range(2))
    assert mx._cpp.fft_split_info()["reused"] == (DOUBLE or mx.GPU_VARIANT in ("V19", "V20", "V21"))
    close(first[3], refs[0])
    close(second[3], refs[1])
    for _ in range(2):
        first[2]._impl.exec()
        second[2]._impl.exec()
        close(first[2].eval(), refs[0])
        close(second[2].eval(), refs[1])
    del first
    gc.collect()
    close(second[2].eval(), refs[1])


@pytest.mark.parametrize("nz", THICKNESSES)
def test_fused_dormand_prince(monkeypatch, nz):
    shape = (12, 10, nz)

    def evolve(policy):
        w, m, _ = model(monkeypatch, shape, policy)
        solver = w.timesolver
        solver.set_method("DormandPrince")
        solver.adaptive_timestep = False
        solver.steps(7, initial_timestep=1e-14)
        chosen(shape, policy)
        return m.magnetization.eval(), m.demag_field.eval(), float(m.total_energy())

    reference = evolve("native")
    for result, expected in zip(evolve("fused"), reference):
        close(result, expected)


@pytest.mark.parametrize("nz", THICKNESSES)
@pytest.mark.parametrize("large", [False, True])
def test_fused_auto_policy(monkeypatch, nz, large):
    shape = (64, 64, nz) if large else (16, 12, nz)
    w, m, _ = model(monkeypatch, shape, "native")
    ref = m.demag_field.eval()
    for repeat in range(2):
        world, other, _ = model(monkeypatch, shape, "auto")
        close(other.demag_field.eval(), ref)
        info = chosen(shape, "auto")
        if large:
            assert info["source"] in ("probe", "memory")
            trials = info["trials_us"]
            assert "fused" in trials and "native" in trials
            assert all(0 < value < np.inf for value in trials.values())
            if repeat:
                assert info["source"] == "memory" and info["selected"] == previous
            previous = info["selected"]
        else:
            assert (info["source"], info["selected"]) == ("skip", "native")
            assert not info["trials_us"]


@pytest.mark.parametrize("shape", [
    (16, 12, 1), (12, 10, 6), (12, 10, 15), (3, 8, 12),
    (14, 8, 16), (144, 160, 12),
])
def test_fused_explicit_fallback(monkeypatch, shape):
    w, m, _ = model(monkeypatch, shape, "native")
    ref = m.demag_field.eval()
    world, other, _ = model(monkeypatch, shape, "fused")
    close(other.demag_field.eval(), ref)
    info = mx._cpp.fft_split_info()
    assert (info["requested"], info["selected"], info["source"]) == (
        "fused", "native", "fallback")
    assert not info["trials_us"]
