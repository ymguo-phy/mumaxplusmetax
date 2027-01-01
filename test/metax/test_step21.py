"""V21 complete-step FFT selection, state restoration and plane batching."""
import os
from statistics import median
import time

import numpy as np
import pytest

import mumaxplus as mx


pytestmark = pytest.mark.skipif(mx.GPU_VARIANT != "V21", reason="V21 volume FFT steps")
SINGLE = mx.FP_PRECISION == "SINGLE"
TOL = 2e-5 if SINGLE else 1e-11
DT = 1e-14
CACHE, SPLIT = "MUMAXPLUS_FFT_CACHE", "MUMAXPLUS_FFT_SPLIT"
CHUNKS, FFT8, STEP = "MUMAXPLUS_FFT_CHUNKS", "MUMAXPLUS_FFT8", "MUMAXPLUS_FFT_STEP"


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    for key in tuple(os.environ):
        if key.startswith(("MUMAXPLUS_FFT", "MUMAXPLUS_FUSE_", "MUMAXPLUS_VOLUME_")):
            monkeypatch.delenv(key)
    monkeypatch.setenv(CACHE, str(tmp_path))
    monkeypatch.setenv("MUMAXPLUS_FFT_TUNE", "off")


def model(nz=8):
    world = mx.World((3e-9,) * 3)
    world.bias_magnetic_field = (0, 0, 0.1)
    solver = world.timesolver
    solver.adaptive_timestep = False
    solver.set_method("DormandPrince")
    m = mx.Ferromagnet(world, mx.Grid((128, 64, nz)))
    m.alpha, m.gamma, m.aex, m.msat = 0.05, 1.7595e11, 13e-12, 8e5
    z, y, x = np.ogrid[:nz, :64, :128]
    p = 2*np.pi*(x/128 + y/64 + z/nz)
    m.magnetization = np.stack((np.cos(p)+0.3, np.sin(p), 0.2+0.1*np.sin(2*p)))
    return world, m, solver


def advance(solver):
    start = solver.time
    solver.steps(1, initial_timestep=DT)
    np.testing.assert_allclose((solver.time-start)/DT, 1, rtol=TOL, atol=0)
    return mx._cpp.fft_step_info()


def sample(nz):
    world, m, solver = model(nz)
    before = m.demag_field.eval()
    split = mx._cpp.fft_split_info()
    info = advance(solver)
    data = before, m.magnetization.eval(), m.demag_field.eval(), float(m.total_energy())
    assert all(np.isfinite(v).all() for v in data)
    np.testing.assert_allclose(np.linalg.norm(data[1], axis=0), 1, rtol=0, atol=TOL)
    return split, info, data


def agree(actual, expected):
    for a, b in zip(actual[:3], expected[:3]):
        np.testing.assert_allclose(a, b, rtol=TOL, atol=TOL)
    np.testing.assert_allclose(actual[3], expected[3], rtol=TOL, atol=0)


@pytest.mark.parametrize("nz,layout", [(8, "legacy"), (8, "auto"), (12, "none"), (16, "none")])
@pytest.mark.parametrize("chunks", [1, 3, 6])
def test_forced_plane_batches(monkeypatch, tmp_path, nz, layout, chunks):
    monkeypatch.setenv(SPLIT, "native")
    _, _, reference = sample(nz)
    monkeypatch.setenv(SPLIT, "fused")
    monkeypatch.setenv(CHUNKS, str(chunks))
    if nz == 8:
        monkeypatch.setenv(FFT8, layout)
    split, info, actual = sample(nz)
    assert split["selected"] == "fused" and split["fft8"] == layout
    assert split["inner_batch"] == info["inner_batch"] == 3*nz//chunks
    assert info["selected"] == info["baseline"] == f"{chunks}-{layout}"
    assert info["source"] == "forced" and not info["trials_us"] and info["rounds"] == 0
    assert not list(tmp_path.glob("step21-*.fft"))
    agree(actual, reference)


@pytest.mark.parametrize("nz,legacy", [(8, False), (8, True), (12, False), (16, False)])
def test_auto_replay_and_forced_reference(monkeypatch, nz, legacy):
    if legacy:
        monkeypatch.setenv(FFT8, "legacy")
    split, first, actual = sample(nz)
    second, replay, again = sample(nz)
    assert second["selected"] == split["selected"]
    agree(again, actual)
    if split["selected"] == "fused":
        assert (first["source"], replay["source"]) == ("probe", "disk")
        assert (first["cache_status"], replay["cache_status"]) == ("saved", "hit")
        for key in ("selected", "baseline", "trials_us", "chunks", "inner_batch", "fft8"):
            assert first[key] == replay[key]
        trials = first["trials_us"]
        layouts = (("legacy",) if legacy else ("legacy", "auto")) if nz == 8 else ("none",)
        assert set(trials) == {f"{c}-{l}" for c in (1, 3, 6) for l in layouts}
        assert all(len(a) == 6 and np.isfinite(a).all() and min(a) > 0 for a in trials.values())
        base = "1-none" if nz != 8 else ("1-legacy" if legacy or SINGLE else "1-auto")
        assert first["baseline"] == base
        wins = [(median(a), k) for k, a in trials.items()
                if median(a) < 0.98*median(trials[base])
                and sum(x < y for x, y in zip(a, trials[base])) >= 4]
        assert first["selected"] == (min(wins)[1] if wins else base)
        monkeypatch.setenv(SPLIT, "fused")
        monkeypatch.setenv(CHUNKS, str(first["chunks"]))
        if nz == 8:
            monkeypatch.setenv(FFT8, first["fft8"])
    else:
        assert first["source"] == replay["source"] == "skip"
        monkeypatch.setenv(SPLIT, "native")
    _, _, forced = sample(nz)
    agree(actual, forced)


@pytest.fixture
def fused_auto(tmp_path, monkeypatch):
    """Exercise tuning even if native usually wins on this GPU.

    Keep a real device key. Supply synthetic field timings in a fresh cache
    scope. The library still validates the fused impulse before disk replay.
    All complete-step measurements and numerical comparisons are real.
    """
    world, m, solver = model()
    m.demag_field.eval()
    path, = tmp_path.glob("route21-*.fft")
    key = path.read_bytes().splitlines()[1]
    body = key + (b"\nfused legacy 1\nfused 10\nnative 20\nstrided 21\ntiled 22\n"
                  b"layout_auto 15\nlayout_legacy 10\nlayout_rounds 6\n")
    checksum = 14695981039346656037
    for byte in body:
        checksum = (checksum ^ byte)*1099511628211 % (1 << 64)
    dest = tmp_path/"seeded"
    dest.mkdir()
    (dest/path.name).write_bytes(f"{checksum:x}\n".encode() + body)
    monkeypatch.setenv(CACHE, str(dest))
    return dest


def fused_model():
    world, m, solver = model()
    m.demag_field.eval()
    split = mx._cpp.fft_split_info()
    assert split["source"] in ("disk", "memory") and split["selected"] == "fused"
    return world, m, solver


@pytest.mark.parametrize("change", ["corrupt", "expired", "keep", "always", "off", "replay"])
def test_step_cache(fused_auto, monkeypatch, change):
    world, m, solver = fused_model()
    first = advance(solver)
    assert (first["source"], first["cache_status"]) == ("probe", "saved")
    path, = fused_auto.glob("step21-*.fft")
    raw = path.read_bytes()
    if change == "corrupt":
        path.write_bytes(raw[:-11])
    if change in ("expired", "keep"):
        os.utime(path, (time.time()-172800,)*2)
    if change == "keep":
        monkeypatch.setenv("MUMAXPLUS_FFT_RECHECK", "off")
    if change in ("always", "off"):
        monkeypatch.setenv(STEP, change)
    other_world, other, next_solver = fused_model()
    again = advance(next_solver)
    expected = {"off": "off", "keep": "disk", "replay": "disk"}.get(change, "probe")
    assert again["source"] == expected
    if expected == "disk":
        assert first["trials_us"] == again["trials_us"] and again["cache_status"] == "hit"
    if expected == "probe":
        assert again["cache_status"] == "saved"
    else:
        assert path.read_bytes() == raw
    np.testing.assert_allclose(m.magnetization.eval(), other.magnetization.eval(), rtol=0, atol=TOL)
    # Interleave two live executors that may borrow the same native pair.
    assert advance(solver) == first
    assert advance(next_solver) == again
    np.testing.assert_allclose(m.magnetization.eval(), other.magnetization.eval(), rtol=0, atol=TOL)


@pytest.mark.parametrize("mode,key,value", [
    ("fused", CHUNKS, "2"), ("fused", CHUNKS, "0"), ("fused", CHUNKS, "-1"),
    ("fused", CHUNKS, "6x"), ("auto", CHUNKS, "3"), ("tiled", CHUNKS, "6"),
    ("fused", FFT8, "unknown"), ("unknown", SPLIT, "unknown"),
])
def test_invalid_plan(monkeypatch, mode, key, value):
    monkeypatch.setenv(SPLIT, mode)
    monkeypatch.setenv(key, value)
    with pytest.raises(ValueError, match=key):
        sample(8)


def test_invalid_step_keeps_state(fused_auto, monkeypatch):
    monkeypatch.setenv(STEP, "invalid")
    world, m, solver = fused_model()
    state, start = m.magnetization.eval(), solver.time
    with pytest.raises(ValueError, match=STEP):
        solver.steps(1, initial_timestep=DT)
    np.testing.assert_array_equal(state, m.magnetization.eval())
    assert solver.time == start and not list(fused_auto.glob("step21-*.fft"))


def test_profile_defers_probe(fused_auto, monkeypatch):
    world, m, solver = fused_model()
    mx._cpp.fft_profile_start(6)
    try:
        info = advance(solver)
    finally:
        rows = mx._cpp.fft_profile_stop()
    assert len(rows) == 6 and all(r["mode"] == "llg" and r["fused_exchange"] for r in rows)
    assert info["source"] == "skip" and not list(fused_auto.glob("step21-*.fft"))
    # A late environment edit must not reclassify the field's plan or
    # publish fresh measurements under another model's cache key.
    monkeypatch.setenv(FFT8, "legacy")
    monkeypatch.setenv(CACHE, str(fused_auto/"late"))
    monkeypatch.setenv("MUMAXPLUS_FFT_PLAN", "off")
    probed = advance(solver)
    assert probed["source"] == "probe" and len(probed["trials_us"]) == 6
    path, = fused_auto.glob("step21-*.fft")
    assert b"|plan=auto|fft8=auto" in path.read_bytes().splitlines()[1]
    assert not list((fused_auto/"late").glob("step21-*.fft"))


@pytest.mark.parametrize("change", ["Heun", "adaptive", "callback", "frozen", "anisotropy",
                                    "temperature", "current", "no_fusion"])
def test_ineligible_after_calibration(fused_auto, monkeypatch, change):
    world, m, solver = fused_model()
    assert advance(solver)["source"] == "probe"
    calls = []
    if change == "Heun":
        solver.set_method("Heun")
    elif change == "adaptive":
        solver.adaptive_timestep = True
    elif change == "callback":
        def bias(t):
            calls.append(t)
            return (0, 0, 0)
        m.bias_magnetic_field.add_time_term(bias)
        calls.clear()
    elif change == "frozen":
        m.frozen_spins = 1
    elif change == "anisotropy":
        m.ku1, m.anisU = 3e4, (0, 0, 1)
    elif change == "temperature":
        m.temperature, m.thermal_seed = 25, 12345
    elif change == "current":
        m.jcur, m.pol = (1e10, 0, 0), 0.3
    elif change == "no_fusion":
        monkeypatch.setenv("MUMAXPLUS_FUSE_LLG", "0")
    start = solver.time
    solver.steps(1, initial_timestep=DT)
    assert mx._cpp.fft_step_info()["source"] == "skip"
    assert solver.time > start and np.isfinite(m.magnetization.eval()).all()
    if change == "callback":
        np.testing.assert_allclose((np.asarray(calls)-start)/DT,
                                   [0, 1/5, 3/10, 4/5, 8/9, 1, 1], atol=2e-6)


def test_callback_before_first_step(fused_auto):
    world, m, solver = fused_model()
    calls = []

    def bias(t):
        calls.append(t)
        return (0, 0, 0)

    m.bias_magnetic_field.add_time_term(bias)
    calls.clear()
    assert advance(solver)["source"] == "skip"
    assert not list(fused_auto.glob("step21-*.fft"))
    np.testing.assert_allclose(np.asarray(calls)/DT,
                               [0, 1/5, 3/10, 4/5, 8/9, 1, 1], atol=2e-6)


STAGE = "MUMAXPLUS_FFT_STAGE"


def stage_policy(monkeypatch, enabled):
    if enabled:
        monkeypatch.delenv(STAGE, raising=False)
    else:
        monkeypatch.setenv(STAGE, "off")


def stage_trajectory(monkeypatch, nz, enabled):
    """Create a fresh executor per policy and sample 16 accepted DP steps."""
    stage_policy(monkeypatch, enabled)
    world, m, solver = model(nz)
    field = m.demag_field
    initial = field.eval()
    assert mx._cpp.fft_split_info()["selected"] == "fused"
    samples = []
    for n in range(1, 17):
        info = advance(solver)
        assert info["stage_fused"] is enabled
        if n == 1:
            route = info
        assert info == route
        if n in (1, 4, 8, 16):
            spin = m.magnetization.eval()
            np.testing.assert_allclose(np.linalg.norm(spin, axis=0), 1, rtol=0, atol=TOL)
            snapshot = initial, spin, field.eval(), float(m.total_energy())
            assert all(np.isfinite(v).all() for v in snapshot)
            samples.append((solver.time, snapshot))
    return route, samples


def agree_trajectory(left, right):
    for n, (t, x), (u, y) in zip((1, 4, 8, 16), left, right, strict=True):
        assert t == u
        np.testing.assert_allclose(t, n*DT, rtol=TOL, atol=0)
        agree(x, y)


@pytest.mark.parametrize("nz,layout", [(8, "legacy"), (8, "auto"), (12, "none"), (16, "none")])
@pytest.mark.parametrize("chunks", [1, 3, 6])
def test_forced_volume_stage(monkeypatch, nz, layout, chunks):
    monkeypatch.setenv(SPLIT, "fused")
    monkeypatch.setenv(CHUNKS, str(chunks))
    if nz == 8:
        monkeypatch.setenv(FFT8, layout)
    unfused, reference = stage_trajectory(monkeypatch, nz, False)
    fused, actual = stage_trajectory(monkeypatch, nz, True)
    for info in (unfused, fused):
        assert info["source"] == "forced" and info["selected"] == f"{chunks}-{layout}"
        assert not info["trials_us"]
    agree_trajectory(actual, reference)


def test_auto_volume_stage_cache_isolated(fused_auto, monkeypatch):
    # Vary only RK stage fusion. Each mode must calibrate once and replay
    # its own trials even after the other one populated the same directory.
    cold = {}
    for enabled in (False, True):
        info, samples = stage_trajectory(monkeypatch, 8, enabled)
        assert (info["source"], info["cache_status"]) == ("probe", "saved")
        assert info["rounds"] == 6 and len(info["trials_us"]) == 6
        cold[enabled] = info, samples
    agree_trajectory(cold[True][1], cold[False][1])
    records = {p: p.read_bytes() for p in fused_auto.glob("step21-*.fft")}
    assert len(records) == 2
    for enabled in (False, True):
        before, reference = cold[enabled]
        info, samples = stage_trajectory(monkeypatch, 8, enabled)
        assert (info["source"], info["cache_status"]) == ("disk", "hit")
        for key in ("trials_us", "selected", "baseline", "stage_fused"):
            assert info[key] == before[key]
        agree_trajectory(samples, reference)
    # Reusing a single executor must also invalidate the previous step
    # plan on each toggle and restore the matching disk decision.
    world, m, solver = fused_model()
    for enabled in (True, False, True):
        stage_policy(monkeypatch, enabled)
        info = advance(solver)
        assert info["source"] == "disk" and info["stage_fused"] is enabled
        assert info["trials_us"] == cold[enabled][0]["trials_us"]
    assert records == {p: p.read_bytes() for p in fused_auto.glob("step21-*.fft")}


@pytest.mark.parametrize("enabled", [False, True])
def test_volume_stage_profile_defers_search(fused_auto, monkeypatch, enabled):
    stage_policy(monkeypatch, enabled)
    world, m, solver = fused_model()
    mx._cpp.fft_profile_start(6)
    try:
        deferred = advance(solver)
    finally:
        events = mx._cpp.fft_profile_stop()
    assert deferred["source"] == "skip" and not deferred["trials_us"]
    assert len(events) == 6 and all(e["mode"] == "llg" for e in events)
    assert not list(fused_auto.glob("step21-*.fft"))
    measured = advance(solver)
    assert measured["source"] == "probe" and measured["stage_fused"] is enabled
    assert measured["rounds"] == 6
