"""Uniform field accumulation, including paths with time and stray contributions."""
import numpy as np
import pytest
import mumaxplus as mx


def make_film():
    w = mx.World((3e-9, 3e-9, 2e-9))
    grid = mx.Grid((65, 5, 1))
    _, y, x = np.indices(grid.shape)
    mask = (x + y * 3) % 11 != 2
    m = mx.Ferromagnet(w, grid, geometry=mask)
    m.msat = 8e5
    m.enable_demag = False
    m.aex = 13e-12
    m.magnetization = np.stack((np.cos(0.1 * x), np.sin(0.1 * x), 0.3 + 0.02 * y))
    return w, m, mask


@pytest.mark.parametrize("local", ["none", "static", "dynamic"])
def test_bias_sum(local):
    w, m, mask = make_film()
    offset = np.array([0.005, -0.037, 0.018])
    if local == "static":
        m.bias_magnetic_field = tuple(offset)
    elif local == "dynamic":
        m.bias_magnetic_field.add_time_term(lambda t: tuple(offset * (1 + t * 1e12)))
    for i, field in enumerate([(0.02, 0.03, -0.01), (0, 0, 0), (-0.2, 0, 0.06)]):
        w.timesolver.time = i * 1e-12
        w.bias_magnetic_field = field
        scale = {"none": 0, "static": 1, "dynamic": 1 + i}[local]
        external = (np.array(field) + offset * scale)[:, None, None, None] * mask
        tol = 2e-6 if mx.FP_PRECISION == "SINGLE" else 2e-13
        np.testing.assert_allclose(m.external_field.eval(), external, atol=tol, rtol=tol)
        expected = m.exchange_field.eval() + external
        np.testing.assert_allclose(m.effective_field.eval(), expected, atol=tol, rtol=tol)


def test_other_magnet_contribution():
    w, dst, mask = make_film()
    src = mx.Ferromagnet(w, mx.Grid((3, 3, 1), origin=(65, 0, 0)))
    src.msat = 8e5
    src.magnetization = (0, 0, 1)
    w.bias_magnetic_field = (0.02, -0.03, 0.01)
    external = dst.external_field.eval()
    assert np.max(np.abs(external[2, mask] - 0.01)) > 1e-5
    np.testing.assert_allclose(dst.effective_field.eval(), dst.exchange_field.eval() + external,
                               rtol=2e-6, atol=2e-6)
