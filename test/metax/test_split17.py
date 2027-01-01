"""V17 split transforms, edge bins, explicit fallback and model isolation."""

import numpy as np
import pytest

import mumaxplus as mx
from mumaxplus.util.constants import MU0


pytestmark = pytest.mark.skipif(mx.GPU_VARIANT not in ("V17", "V18", "V19", "V20", "V21"), reason="V17 split FFT")
SPLIT = "MUMAXPLUS_FFT_SPLIT"
TOL = 2e-5 if mx.FP_PRECISION == "SINGLE" else 1e-11
# 13 complex bins per row, 260 per plane. These leave partial tiles and
# exercise the final, incomplete block of the fused 16-point transform.
CASES = [(policy, (12, 10, z)) for policy in ("tiled", "strided") for z in (1, 6)]
CASES.append(("fused", (12, 10, 8)))


@pytest.fixture(autouse=True)
def defaults(monkeypatch):
    for name in ("TENSOR", "FILM", "VOLUME", "PLAN", "RANK", "PADDING", "TUNE"):
        monkeypatch.delenv("MUMAXPLUS_FFT_" + name, raising=False)
    monkeypatch.setenv("MUMAXPLUS_FFT_CACHE", "off")
    monkeypatch.setenv("MUMAXPLUS_FUSE_LLG", "1")


def make(patch, policy, size, kind="uniform", index=0):
    # Construct the whole model under this policy, including any implicit
    # first use by the integrator. The two worlds share no physics state.
    patch.setenv(SPLIT, policy)
    w = mx.World((2.3e-9, 3.1e-9, (1.7 + index) * 1e-9))
    w.bias_magnetic_field = (0.013, -0.025, 0.08)
    grid = mx.Grid(size, origin=(-7, 4, -2))
    z, y, x = np.indices(grid.shape)
    mask = (3*x + y + 2*z) % 7 != 1 if kind == "holes" else None
    m = mx.Ferromagnet(w, grid, geometry=mask)
    m.aex, m.gamma, m.alpha = 13e-12, 1.7595e11, 0.05
    m.msat = (7e5 + 1200*x + 3300*y + 2100*z)[None] if kind != "uniform" else 8e5
    m.magnetization = np.stack((0.3 + np.cos(x + y + index),
                                np.sin(y - z), 0.5 + np.cos(x + z)))
    return w, m, mask


def decision(mode, size):
    row = mx._cpp.fft_split_info()
    assert row["requested"] == mode
    assert tuple(row["fft_xyz"]) == tuple(2*n if n > 1 else 1 for n in size)
    chosen = row["selected"]
    if mode == "auto":
        assert chosen in ("native", "tiled", "strided", "fused")
    elif chosen != mode:
        # An unsupported strided mcFFT plan must be reported explicitly.
        assert (mx.GPU_BACKEND, mode, chosen, row["source"]) == (
            "METAX", "strided", "native", "fallback")
    else:
        assert row["source"] == "forced"
    assert row["extra_bytes"] >= 0 and row["probe_ms"] >= 0
    fx, fy, fz = row["fft_xyz"]
    planes = size[1] if fz == 1 else size[2]
    nxy = (fx//2 + 1) * (fy if fz > 1 else 1)
    real_bytes = 4 if mx.FP_PRECISION == "SINGLE" else 8
    expected = {
        "native": (3, 0, 0),
        "strided": (planes, nxy, 0),
        "tiled": (3*planes, 3*nxy, 3*2*fy*fz*real_bytes),
        "fused": (3*planes, 0, 0),
    }
    if chosen == "fused":
        assert fz in ((16, 24, 32) if mx.GPU_VARIANT in ('V18', 'V19', 'V20', 'V21') else (16,))
    assert (row["inner_batch"], row["outer_batch"], row["extra_bytes"]) == expected[chosen]
    capacity = 3*2*fy*fz*real_bytes if mode == "tiled" else 0
    if mode == "auto" and int(np.prod(size)) >= 32768:
        capacity = 3*2*fy*fz*real_bytes
    assert row["pool_extra_bytes"] == capacity
    return row


def check(actual, reference):
    assert np.isfinite(actual).all() and np.isfinite(reference).all()
    peak = np.max(np.abs(reference))
    assert peak > 0
    np.testing.assert_allclose(actual, reference, atol=TOL * peak, rtol=0)


@pytest.mark.parametrize("mode,size", CASES)
@pytest.mark.parametrize("kind", ["uniform", "varying", "holes"])
def test_field_and_llg(monkeypatch, mode, size, kind):
    def run(policy):
        w, m, mask = make(monkeypatch, policy, size, kind)
        field = m.demag_field.eval()
        decision(policy, size)
        torque = m.llg_torque.eval()
        if mask is not None:
            assert not np.any(field[:, ~mask]) and not np.any(torque[:, ~mask])
        return field, m.effective_field.eval(), torque

    ref = run("native")
    for actual, expected in zip(run(mode), ref):
        check(actual, expected)


@pytest.mark.parametrize("mode,size", CASES)
def test_impulse_sum(monkeypatch, mode, size):
    w, m, _ = make(monkeypatch, mode, size)
    nx, ny, nz = size
    sites = [(0, 0, 0, 0), (nx-1, ny-1, nz-1, 1), (0, ny-1, nz-1, 2),
             (nx//2, ny//2, nz//2, 1), (nx-1, 0, 0, 2)]
    ms = np.zeros((1, *m.grid.shape))
    spin = np.zeros((3, *m.grid.shape))
    spin[0] = 1
    for x, y, z, axis in sites:
        ms[0, z, y, x] = 8e5
        spin[:, z, y, x] = np.eye(3)[axis]
    m.msat, m.magnetization = ms, spin
    field = mx.StrayField(m, m.grid)
    actual = field.eval()
    decision(mode, size)
    # Direct real-space superposition on the public, unshifted kernel.
    kernel = field.kernel
    kx, ky, kz = kernel.shape[-3:][::-1]
    cols = ([0, 3, 4], [3, 1, 5], [4, 5, 2])
    expected = np.zeros_like(spin)
    for x, y, z, axis in sites:
        expected -= MU0*8e5*kernel[cols[axis], kz-nz-z:kz-z, ky-ny-y:ky-y, kx-nx-x:kx-x]
    check(actual, expected)


@pytest.mark.parametrize("mode,size", CASES)
def test_live_models(monkeypatch, mode, size):
    def new(policy, index):
        w, m, _ = make(monkeypatch, policy, size, index=index)
        field = m.demag_field
        value = field.eval()
        decision(policy, size)
        return w, m, field, value

    refs = [new("native", i)[3] for i in (0, 1)]
    assert not np.allclose(*refs)
    first, second = (new(mode, i) for i in (0, 1))
    info = mx._cpp.fft_split_info()
    assert info["reused"] == (info["selected"] != "native" and (mx.FP_PRECISION == "DOUBLE" or mx.GPU_VARIANT in ("V19", "V20", "V21")))
    # Queue both on the same stream without an intervening host read.
    for _ in range(2):
        first[2]._impl.exec()
        second[2]._impl.exec()
        check(first[2].eval(), refs[0])
        check(second[2].eval(), refs[1])
    del first
    check(second[2].eval(), refs[1])


@pytest.mark.parametrize("mode,size", CASES)
def test_integrated_steps(monkeypatch, mode, size):
    def run(policy):
        w, m, _ = make(monkeypatch, policy, size)
        solver = w.timesolver
        solver.set_method("DormandPrince")
        solver.adaptive_timestep = False
        solver.steps(5, initial_timestep=1e-14)
        decision(policy, size)
        return m.magnetization.eval(), m.demag_field.eval(), float(m.total_energy())

    ref = run("native")
    for actual, expected in zip(run(mode), ref):
        check(actual, expected)


def test_small_auto(monkeypatch):
    shape = (12, 10, 8)
    w, m, _ = make(monkeypatch, "auto", shape)
    assert np.isfinite(m.demag_field.eval()).all()
    row = decision("auto", shape)
    assert row["selected"] == "native" and row["source"] == "skip"
    assert not row["trials_us"] and row["probe_ms"] == 0


def test_auto_reuses_choice(monkeypatch):
    shape = (64, 40, 16)
    w, m, _ = make(monkeypatch, "native", shape)
    ref = m.demag_field.eval()
    records = []
    for _ in range(2):
        world, other, _ = make(monkeypatch, "auto", shape)
        check(other.demag_field.eval(), ref)
        records.append(decision("auto", shape))
    first, repeat = records
    assert first["source"] in ("probe", "memory")
    assert repeat["source"] == "memory" and first["selected"] == repeat["selected"]
    assert "native" in first["trials_us"] and "tiled" in first["trials_us"]
    assert all(0 < t < np.inf for t in first["trials_us"].values())


def test_invalid_policy_does_not_replan(monkeypatch):
    shape = (12, 10, 8)
    w, m, _ = make(monkeypatch, "tiled", shape)
    reference = m.demag_field.eval()
    decision("tiled", shape)
    monkeypatch.setenv(SPLIT, "bad")
    check(m.demag_field.eval(), reference)
    with pytest.raises(ValueError, match=SPLIT):
        mx.StrayField(m, m.grid).eval()
    monkeypatch.setenv(SPLIT, "native")
    check(mx.StrayField(m, m.grid).eval(), reference)
    decision("native", shape)
