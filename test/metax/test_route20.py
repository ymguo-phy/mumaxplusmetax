"""V20 timing, disk replay, expiry and repair tests on the active GPU."""
import math
import os
from pathlib import Path
import time

import numpy as np
import pytest

import mumaxplus as mx

pytestmark = pytest.mark.skipif(mx.GPU_VARIANT not in ("V20", "V21"), reason="V20 FFT route refresh")
CACHE = "MUMAXPLUS_FFT_CACHE"
RECHECK = "MUMAXPLUS_FFT_RECHECK"
LAYOUT = "MUMAXPLUS_FFT8"
SPLIT = "MUMAXPLUS_FFT_SPLIT"
EIGHT = (128, 64, 8)
VOLUME = (96, 48, 12)
TOL = 2e-5 if mx.FP_PRECISION == "SINGLE" else 1e-11


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    for name in tuple(os.environ):
        if name.startswith("MUMAXPLUS_FFT"):
            monkeypatch.delenv(name)
    monkeypatch.setenv(CACHE, str(tmp_path / "initial"))
    monkeypatch.setenv("MUMAXPLUS_FFT_TUNE", "off")


def evaluate(shape=EIGHT):
    w = mx.World((2.5e-9, 3e-9, 2e-9))
    magnet = mx.Ferromagnet(w, mx.Grid(shape))
    z, y, x = np.ogrid[:shape[2], :shape[1], :shape[0]]
    magnet.msat = 8e5
    magnet.magnetization = np.stack(np.broadcast_arrays(
        np.cos(x/5 + z), np.sin(y/4 + x/5), 0.6 + np.cos(y/3 + z)))
    field = magnet.demag_field.eval()
    assert np.isfinite(field).all() and np.any(field)
    return mx._cpp.fft_split_info(), field


def disk():
    p, = Path(os.environ[CACHE]).glob(f"route{mx.GPU_VARIANT[1:]}-*.fft")
    assert 0 < p.stat().st_size <= 8192
    assert not list(p.parent.glob("*.tmp"))
    return p


def copy_to(patch, path, dest, raw=None):
    # A new directory bypasses the process-local decision cache.
    dest.mkdir()
    p = dest / path.name
    p.write_bytes(path.read_bytes() if raw is None else raw)
    patch.setenv(CACHE, str(dest))
    return p


def checked(lines):
    payload = b"".join(lines)
    h = 14695981039346656037
    for byte in payload:
        h = (h ^ byte) * 1099511628211 % (1 << 64)
    return f"{h:x}\n".encode() + payload


def contents(path):
    raw = path.read_bytes()
    rows = raw.split(b"\n", 1)[1].splitlines(keepends=True)
    assert checked(rows) == raw
    assert rows[0].startswith(f"split{mx.GPU_VARIANT[1:]}.1|".encode())
    return rows


def saved(row, reason="none"):
    assert (row["source"], row["cache_status"]) == ("probe", "saved")
    assert row["recheck"] == reason
    assert row["probe_ms"] > 0
    if reason == "none":
        assert row["previous_selected"] == row["previous_fft8"] == "none"
        assert not row["corrected"]
    else:
        assert row["corrected"] == (
            (row["previous_selected"], row["previous_fft8"]) != (row["selected"], row["fft8"]))
    winner = "native"
    cutoff = 0.95 * row["trials_us"][winner]
    for name, us in sorted(row["trials_us"].items()):
        assert math.isfinite(us) and us > 0
        if us < cutoff:
            winner, cutoff = name, us
    assert winner == row["selected"]


def replayed(row, source):
    assert row["source"] == source and not row["corrected"]
    assert row["previous_selected"] == row["previous_fft8"] == row["recheck"] == "none"
    if source == "disk":
        assert row["cache_status"] == "hit"


@pytest.mark.parametrize("shape,layout", [(EIGHT, "auto"), (EIGHT, "legacy"),
                                          (VOLUME, "auto"), ((128, 64, 16), "auto"),
                                          ((512, 256, 1), "auto")])
def test_balanced_probe(monkeypatch, tmp_path, shape, layout):
    monkeypatch.setenv(LAYOUT, layout)
    first, field = evaluate(shape)
    saved(first)
    trials = first["fft8_trials_us"]
    if shape == EIGHT:
        assert set(trials) == ({"legacy", "auto"} if layout == "auto" else {"legacy"})
        assert all(math.isfinite(t) and t > 0 for t in trials.values())
        assert first["fft8_rounds"] in ((6, 10) if layout == "auto" else (0,))
        gate = 0.98 if mx.GPU_VARIANT == "V21" and mx.FP_PRECISION == "SINGLE" else 1.0
        best = "auto" if trials.get("auto", math.inf) < gate * trials["legacy"] else "legacy"
        assert first["trials_us"]["fused"] == trials[best]
        assert first["fft8"] == (best if first["selected"] == "fused" else "none")
    else:
        assert not trials and first["fft8_rounds"] == 0 and first["fft8"] == "none"
    path = copy_to(monkeypatch, disk(), tmp_path / "fresh")
    initial = path.read_bytes()
    second, actual = evaluate(shape)
    replayed(second, "disk")
    for name in ("selected", "fft8", "fft8_trials_us", "fft8_rounds", "trials_us", "probe_ms"):
        assert first[name] == second[name]
    assert path.read_bytes() == initial
    np.testing.assert_allclose(actual, field, rtol=0, atol=TOL)


@pytest.mark.parametrize("policy,age,expected", [
    ("auto", 7*86400, "expired"), ("auto", -86400, "expired"),
    ("auto", 23*3600, "none"), ("always", 0, "always"), ("off", 7*86400, "none"),
])
def test_lifetime(monkeypatch, tmp_path, policy, age, expected):
    first, field = evaluate()
    saved(first)
    path = copy_to(monkeypatch, disk(), tmp_path / "old")
    raw = path.read_bytes()
    stamp = time.time() - age
    os.utime(path, (stamp, stamp))
    mtime = path.stat().st_mtime_ns
    monkeypatch.setenv(RECHECK, policy)
    fresh, same = evaluate()
    np.testing.assert_allclose(same, field, rtol=0, atol=TOL)
    assert path == disk()
    if expected == "none":
        replayed(fresh, "disk")
        assert raw == path.read_bytes() and path.stat().st_mtime_ns == mtime
    else:
        saved(fresh, expected)
        assert (fresh["previous_selected"], fresh["previous_fft8"]) == (first["selected"], first["fft8"])
        assert raw != path.read_bytes()
        assert abs(path.stat().st_mtime - time.time()) < 60
    again, repeat = evaluate()
    replayed(again, "memory")
    assert again["trials_us"] == fresh["trials_us"]
    np.testing.assert_allclose(repeat, same, rtol=0, atol=TOL)


@pytest.mark.parametrize("shape", [VOLUME, EIGHT])
def test_refresh_overwrites_plausible_wrong_choice(monkeypatch, tmp_path, shape):
    initial, reference = evaluate(shape)
    saved(initial)
    rows = contents(disk())
    # Preserve the key, checksum, complete set of candidates, layout costs and
    # selection rule. Only the reported strided cost is grossly optimistic.
    rows[1] = b"strided none " + rows[1].split()[2] + b"\n"
    i, = [i for i, line in enumerate(rows[2:], 2) if line.startswith(b"strided ")]
    rows[i] = b"strided 0.001\n"
    fake = checked(rows)
    p = copy_to(monkeypatch, disk(), tmp_path / "perturbed", fake)
    os.utime(p, (time.time()-604800,)*2)
    current, actual = evaluate(shape)
    saved(current, "expired")
    assert current["previous_selected"] == "strided" and current["previous_fft8"] == "none"
    assert current["trials_us"]["strided"] != 0.001 and disk().read_bytes() != fake
    np.testing.assert_allclose(actual, reference, atol=TOL, rtol=0)
    copy_to(monkeypatch, p, tmp_path / "confirmed")
    confirmed, check = evaluate(shape)
    replayed(confirmed, "disk")
    assert current["trials_us"] == confirmed["trials_us"]
    np.testing.assert_allclose(check, reference, atol=TOL, rtol=0)


@pytest.mark.parametrize("fault", ["duplicate", "missing", "rounds", "negative", "inconsistent", "unknown"])
def test_invalid_layout_records(monkeypatch, tmp_path, fault):
    row, expected = evaluate()
    saved(row)
    rows = contents(disk())
    i, = [i for i, line in enumerate(rows) if line.startswith(b"layout_auto ")]
    if fault == "duplicate":
        rows.append(rows[i])
    elif fault == "missing":
        rows.pop(i)
    elif fault == "rounds":
        j, = [j for j, line in enumerate(rows) if line.startswith(b"layout_rounds ")]
        rows[j] = b"layout_rounds 9\n"
    elif fault == "negative":
        rows[i] = b"layout_auto -1\n"
    elif fault == "inconsistent":
        rows[i] = b"layout_auto 0.001\n"
    else:
        rows.append(b"layout_extra 1\n")
    bad = checked(rows)
    copy_to(monkeypatch, disk(), tmp_path / "bad", bad)
    fresh, actual = evaluate()
    saved(fresh)
    assert disk().read_bytes() != bad
    np.testing.assert_allclose(actual, expected, atol=TOL, rtol=0)


def test_bad_refresh_policy(monkeypatch):
    monkeypatch.setenv(RECHECK, "unknown")
    with pytest.raises(ValueError, match=RECHECK):
        evaluate()


def test_explicit_layout_does_not_overwrite(monkeypatch):
    original, expected = evaluate()
    saved(original)
    p = disk()
    raw = p.read_bytes()
    monkeypatch.setenv(RECHECK, "always")
    monkeypatch.setenv(SPLIT, "fused")
    for layout in ("legacy", "auto"):
        monkeypatch.setenv(LAYOUT, layout)
        row, actual = evaluate()
        assert row["source"] == "forced" and row["fft8"] == layout
        assert row["recheck"] == "none" and not row["fft8_trials_us"]
        np.testing.assert_allclose(actual, expected, atol=TOL, rtol=0)
        assert disk().read_bytes() == raw
