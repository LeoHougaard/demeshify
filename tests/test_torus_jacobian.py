import numpy as np
import pytest

from app.surface_graph import _torus_errors, _torus_jacobian


@pytest.mark.parametrize("raw_axis", [[0.2, -0.7, 1.1], [1e-16, -2e-16, 0]])
def test_torus_jacobian_matches_centered_differences(raw_axis):
    points = np.random.default_rng(143).normal(size=(24, 3))
    parameters = np.array([1.0, -0.4, 0.8, *raw_axis, 0.7, -1.1])
    tolerance = 0.03

    def residual(x):
        length = max(np.linalg.norm(x[3:6]), 1e-15)
        errors = _torus_errors(points, x[:3], x[3:6] / length, *np.exp(x[6:]))
        return np.r_[errors, (length - 1) * tolerance]

    jac = _torus_jacobian(parameters, points, tolerance)
    for i in range(8):
        step = np.zeros(8)
        step[i] = 1e-21 if 3 <= i < 6 and np.linalg.norm(raw_axis) < 1e-15 else 1e-6
        numeric = (residual(parameters + step) - residual(parameters - step)) / (2 * step[i])
        np.testing.assert_allclose(jac[:, i], numeric, rtol=2e-6, atol=1e-8)


def test_torus_jacobian_finite_at_singular_points():
    points = np.array([[0, 0, 1], [1, 0, 0], [0, 0, 0]])
    jac = _torus_jacobian(np.array([0, 0, 0, 0, 0, 1, 0, 0]), points, 0.01)
    assert np.isfinite(jac).all()
