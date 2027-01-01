"""V16 plan ownership, scratch isolation and fallback controls."""

import gc

import numpy as np
import pytest

import mumaxplus as mx


pytestmark = pytest.mark.skipif(mx.GPU_VARIANT not in ("V16", "V17", "V18", "V19", "V20", "V21"), reason="V16 FFT plans")
PLAN = "MUMAXPLUS_FFT_PLAN"
DOUBLE = mx.FP_PRECISION == "DOUBLE"
TOL = 1e-11 if DOUBLE else 2e-5
CURRENT = ("users", "live", "explicit_live", "workspace_bytes", "requested_bytes",
           "spectrum_bytes", "saved_bytes")


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    gc.collect()
    for key in ("RANK", "TENSOR", "PADDING", "PLAN", "FILM", "VOLUME"):
        monkeypatch.delenv("MUMAXPLUS_FFT_" + key, raising=False)
    monkeypatch.setenv("MUMAXPLUS_FFT_TUNE", "off")


def info():
    s = mx._cpp.fft_plan_info()
    assert s["users"] >= s["live"] >= s["explicit_live"] >= 0
    assert s["requested_bytes"] >= s["workspace_bytes"] >= 0
    return s


def model(shape, index=0):
    # Equal FFT geometry does not imply equal demagnetizing tensors.
    # Creating the magnet may evaluate its internal demag field to
    # estimate the initial timestep. Keep that unrelated plan private.
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(PLAN, "off")
        w = mx.World((3e-9, 2e-9, (1+index)*1e-9))
        grid = mx.Grid(shape)
        m = mx.Ferromagnet(w, grid)
    m.msat = (8-index)*1e5
    z, y, x = np.indices(shape[::-1])
    m.magnetization = np.stack((np.cos(x-y), 0.3+np.sin(z+x), 1+index+np.sin(y)))
    return w, m, mx.StrayField(m, grid)


def field(pair):
    result = pair[2].eval()
    assert np.isfinite(result).all() and np.any(result)
    return result


def check(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0,
                               atol=TOL*np.max(np.abs(expected)))


@pytest.mark.parametrize("shape", [(24, 8, 1), (12, 8, 4)])
@pytest.mark.parametrize("mode", ["auto", "shared", "off"])
def test_live_pair(monkeypatch, shape, mode):
    monkeypatch.setenv(PLAN, "off")
    refs = [field(model(shape, index)) for index in range(2)]
    assert not np.allclose(*refs)
    monkeypatch.setenv(PLAN, mode)
    base = info()
    first = model(shape)
    second = model(shape, 1)
    assert info() == base
    check(field(first), refs[0])
    one = info()
    check(field(second), refs[1])
    two = info()
    if (DOUBLE or mx.GPU_VARIANT in ("V19", "V20", "V21")) and mode != "off":
        nx, ny, nz = first[2].kernel.shape[-3:][::-1]
        spectrum = 3*(nx//2+1)*ny*nz*(16 if DOUBLE else 8)
        assert two["created"] == one["created"] == base["created"] + 1
        assert two["hits"] == one["hits"] + 1
        assert two["users"] == one["users"] + 1 == base["users"] + 2
        assert two["live"] == one["live"] == base["live"] + 1
        assert two["spectrum_bytes"] == one["spectrum_bytes"] == base["spectrum_bytes"] + spectrum
        requested = one["requested_bytes"] - base["requested_bytes"]
        actual = one["workspace_bytes"] - base["workspace_bytes"]
        assert one["saved_bytes"] - base["saved_bytes"] == requested - actual
        assert two["saved_bytes"] - one["saved_bytes"] == requested + spectrum
        if mode == "shared":
            assert one["explicit_live"] == base["explicit_live"]
            assert actual == requested == 0
        else:
            assert ((one["explicit_live"] == base["explicit_live"]+1)
                    or (one["fallbacks"] == base["fallbacks"]+1))
    else:
        assert two == one == base
    for _ in range(3):
        # Enqueue without a host read between users.
        first[2]._impl.exec()
        second[2]._impl.exec()
        check(field(first), refs[0])
        check(field(second), refs[1])
    assert info() == two
    del first
    gc.collect()
    check(field(second), refs[1])
    assert all(info()[k] == one[k] for k in CURRENT)
    del second
    gc.collect()
    assert all(info()[k] == base[k] for k in CURRENT)


def test_distinct_layouts_and_policies(monkeypatch):
    start = info()
    a = model((16, 6, 4))
    expected = field(a)
    b = model((16, 4, 6))  # Same plane and batch sizes, different strides.
    field(b)
    monkeypatch.setenv(PLAN, "shared")
    c = model((16, 6, 4))
    check(field(c), expected)
    check(field(a), expected)
    end = info()
    assert end["live"] - start["live"] == (3 if DOUBLE or mx.GPU_VARIANT in ("V19", "V20", "V21") else 0)
    assert end["hits"] == start["hits"]


@pytest.mark.parametrize("key,value,shape", [
    ("TENSOR", "complex", (16, 8, 4)),
    ("PLAN", "auto", (64, 1, 1)),
])
def test_no_shared_complex_or_rank_one(monkeypatch, key, value, shape):
    monkeypatch.setenv("MUMAXPLUS_FFT_" + key, value)
    start = info()
    magnet = model(shape)
    field(magnet)
    assert info() == start


def test_invalid_policy_is_lazy_and_recoverable(monkeypatch):
    monkeypatch.setenv(PLAN, "invalid")
    before = info()
    magnet = model((16, 6, 2))
    assert magnet[2].kernel.size > 0
    assert info() == before
    with pytest.raises(ValueError, match="MUMAXPLUS_FFT_PLAN"):
        field(magnet)
    assert info() == before
    monkeypatch.setenv(PLAN, "off")
    field(magnet)
    assert info() == before


def test_nested_material_callback():
    shape = (16, 8, 4)
    outer, inner = model(shape), model(shape, 1)
    target, reference = field(outer), field(inner)
    nested = []

    def term(t):
        nested.append(field(inner))
        return 0.0

    outer[1].msat.add_time_term(term)
    check(field(outer), target)
    assert nested
    for actual in nested:
        check(actual, reference)
