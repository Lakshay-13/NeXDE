"""Check that compact field clouds preserve nonlocal residuals and their pullbacks."""

import numpy as np
import pytest

from nexde import (FeatureMap, HardConstraint, MLP, Term, Trainer, caputo, coefficient, coordinate,
                   device_info, field, residual_values, select)


@pytest.mark.parametrize("device", ["cpu", "cpu-xla", "metal", "mps", "cuda", "cuda-mlx", "cuda-xla"])
def test_quadrature_and_overlapping_selections_match_full_cloud(device):
    dtype = "float64" if device == "cpu" else "float32"
    if not device_info(device, dtype=dtype)["available"]:
        pytest.skip(f"{device} unavailable")
    x, u, v = coordinate(0), field(0), field(1)
    locations = np.linspace(.15, .9, 7)[:, None]
    grid = caputo(locations, axis=0, order=.6, lower=0, nodes=4)
    a = coefficient("a")
    model = MLP((2, 6, 2), seed=51213, dtype=dtype, device=device, coefficients={"a": .4},
                feature_map=FeatureMap(1, (x, x*x)),
                hard_constraints=(HardConstraint(1, 2*x, 1-x*x),))
    rows = len(locations)
    loads = select(a*x, rows+2, 2*rows+2)
    expr = (grid.integral(v) - grid.local(x)**2, select(u, rows+2, 2*rows+2) - loads)
    # An expression before each selection forces evaluation on the entire cloud.
    full = (grid.integral(v + 0.) - grid.local(x)**2, select(u + 0., rows+2, 2*rows+2) - loads)
    actual = Trainer(model, [Term(grid.points, expr, weight=.65, sample_weights=np.arange(1, rows+1))])
    expected = Trainer(model, [Term(grid.points, full, weight=.65, sample_weights=np.arange(1, rows+1))])
    assert actual.groups[0].stack.shape[-2] == len(grid.points) - rows
    assert expected.groups[0].stack.shape[-2] == len(grid.points)

    rtol, atol = (2e-12, 2e-12) if dtype == "float64" else (2e-5, 2e-6)
    for lhs, rhs in zip(residual_values(model, grid.points, expr), residual_values(model, grid.points, full)):
        np.testing.assert_allclose(lhs, rhs, rtol=rtol, atol=atol)
    loss, gradient = actual.loss_and_gradient()
    expected_loss, expected_gradient = expected.loss_and_gradient()
    assert loss == pytest.approx(expected_loss, rel=rtol, abs=atol)
    for lhs, rhs in zip(gradient, expected_gradient):
        np.testing.assert_allclose(lhs, rhs, rtol=rtol, atol=atol)
    actual.fit(2)
    assert actual.iteration == 2


def test_single_selected_row_preserves_coefficient_shape_and_invalid_bounds():
    points = np.linspace(-.5, .5, 9)[:, None]
    model = MLP((1, 1), parameters=(np.array([[1.]]), np.array([0.])), coefficients={"a": 1.5})
    u = field()
    residual = select(u, 4, 5) - select(coefficient("a"), 4, 5)
    trainer = Trainer(model, [Term(points, residual)])
    assert trainer.groups[0].stack.shape == (1, 1)
    np.testing.assert_array_equal(residual_values(model, points, residual)[0], [-1.5])
    loss, gradient = trainer.loss_and_gradient()
    assert loss == 2.25
    np.testing.assert_array_equal(gradient[-1], [3.])
    with pytest.raises(ValueError, match=r"selection \[4, 10\) exceeds its 9 input rows"):
        residual_values(model, points, select(u, 4, 10))
