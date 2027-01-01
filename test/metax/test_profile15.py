"""Check per-convolution FFT events independently of wall-clock benchmarks."""

import numpy as np
import pytest

import mumaxplus as mx


pytestmark = pytest.mark.skipif(mx.GPU_VARIANT not in ("V15", "V16", "V17", "V18", "V19", "V20", "V21"), reason="V15 FFT profiling")
STAGES = ("pad_us", "forward_us", "tensor_us", "inverse_us", "crop_us")
TOL = 2e-5 if mx.FP_PRECISION == "SINGLE" else 1e-11
DT = 1e-14


def make_magnet(size):
    world = mx.World((3e-9,) * 3)
    world.bias_magnetic_field = (0, 0, 0.1)
    m = mx.Ferromagnet(world, mx.Grid(size))
    m.alpha, m.gamma, m.aex, m.msat = 0.05, 1.7595e11, 13e-12, 8e5
    z, y, x = np.indices(size[::-1])
    m.magnetization = np.stack((np.cos(x + y), np.sin(z - y), 0.5 + np.sin(x + z)))
    return world, m


def check_records(rows, modes, grid):
    assert [r["mode"] for r in rows] == modes
    for row in rows:
        assert row["fft_xyz"] == grid
        # Short kernels may fall below the resolution of the device clock.
        assert all(np.isfinite(row[key]) and row[key] >= 0 for key in STAGES)


def check_field(actual, expected):
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    peak = np.max(np.abs(expected))
    assert peak > 0
    np.testing.assert_allclose(actual, expected, atol=peak * TOL, rtol=0)


@pytest.mark.parametrize("limit", [-1, 0, 1025])
def test_capacity(limit):
    with pytest.raises(ValueError, match="max_calls"):
        mx._cpp.fft_profile_start(max_calls=limit)
    with pytest.raises(RuntimeError, match="not active"):
        mx._cpp.fft_profile_stop()


def test_session_lifetime():
    mx._cpp.fft_profile_start()
    try:
        with pytest.raises(RuntimeError, match="already active"):
            mx._cpp.fft_profile_start()
    finally:
        rows = mx._cpp.fft_profile_stop()
    assert rows == []
    with pytest.raises(RuntimeError, match="not active"):
        mx._cpp.fft_profile_stop()


def test_overflow_reports_at_stop_and_releases_events():
    world, m = make_magnet((4, 3, 2))
    field = m.demag_field
    expected = field.eval()
    grid = tuple(field.kernel.shape[-3:][::-1])
    mx._cpp.fft_profile_start(1)
    try:
        field._impl.exec()
        actual = field.eval()
    finally:
        with pytest.raises(RuntimeError, match="exceeded max_calls"):
            mx._cpp.fft_profile_stop()
    check_field(actual, expected)
    mx._cpp.fft_profile_start(1)
    try:
        field._impl.exec()
    finally:
        rows = mx._cpp.fft_profile_stop()
    check_records(rows, ["field"], grid)


@pytest.mark.parametrize("size,tensor", [
    ((4, 3, 2), "auto"), ((8, 4, 3), "complex"), ((64, 32, 8), "auto"),
])
def test_mixed_modes(size, tensor, monkeypatch):
    monkeypatch.setenv("MUMAXPLUS_FFT_TENSOR", tensor)
    monkeypatch.setenv("MUMAXPLUS_FUSE_LLG", "1")
    world, m = make_magnet(size)
    fields = (m.demag_field, m.effective_field, m.llg_torque)
    expected = [field.eval() for field in fields]
    grid = tuple(fields[0].kernel.shape[-3:][::-1])
    mx._cpp.fft_profile_start(3)
    try:
        actual = [field.eval() for field in fields]
    finally:
        rows = mx._cpp.fft_profile_stop()
    check_records(rows, ["field", "add", "llg"], grid)
    for a, b in zip(actual, expected):
        check_field(a, b)


@pytest.mark.parametrize("fused", [False, True])
def test_fixed_dormand_prince(fused, monkeypatch):
    monkeypatch.setenv("MUMAXPLUS_FUSE_LLG", "1" if fused else "0")

    def run(profile):
        world, m = make_magnet((64, 32, 8))
        solver = world.timesolver
        solver.set_method("DormandPrince")
        solver.adaptive_timestep = False
        solver.steps(1, initial_timestep=DT)
        if profile:
            mx._cpp.fft_profile_start(12)
        try:
            solver.steps(2, initial_timestep=DT)
        finally:
            if profile:
                rows = mx._cpp.fft_profile_stop()
        if profile:
            # Fixed DP uses six RHS evaluations per accepted step. The last
            # derivative is only required for the adaptive error estimate.
            check_records(rows, ["llg" if fused else "add"] * 12, (128, 64, 16))
            assert sum(row["forward_us"] + row["inverse_us"] for row in rows) > 0
        return m.magnetization.eval(), m.total_energy(), solver.time

    m0, e0, t0 = run(False)
    m1, e1, t1 = run(True)
    check_field(m1, m0)
    assert np.isfinite(e0) and np.isfinite(e1) and e0 != 0
    assert abs((e1 - e0) / e0) <= TOL
    assert t0 == t1 and np.isclose(t1, 3 * DT, atol=0, rtol=TOL)
