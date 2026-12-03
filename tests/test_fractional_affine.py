"""Exercise the affine Grünwald projection through the public term and fit API."""

from dataclasses import replace
from functools import cache

import numpy as np
import pytest

from nexde import (Ellipsoid, FeatureMap, HardConstraint, MLP, Term, Trainer, coefficient, coordinate,
                   device_info, exp, field, fractional_laplacian, residual_values)
from nexde._checkpoint import objective_signature
from nexde.solver import _AffineFractionalTerm


def _problem(dimensions, mode, device, dtype, weights=None, p=.27, offset=.14):
    points = np.random.default_rng(92931).uniform(-.38, .38, (13, dimensions)).astype(np.float32)
    x, y = coordinate(0), coordinate(dimensions - 1)
    order = 1.0 + 1/(1 + exp(-(coefficient("p") + .2 * coefficient("offset"))))
    region = Ellipsoid([0.] * dimensions, [1.] * dimensions)
    grid = fractional_laplacian(points, region, order=order, directions=6, resolution=61, reduction=mode)
    # Use a second channel, a differentiated field, and a nonzero lift with a crossed feature.
    model = MLP((3, 2), seed=92929, device=device, dtype=dtype, parameters=weights,
                feature_map=FeatureMap(dimensions, (x, x*y, y*y)),
                hard_constraints=(HardConstraint(1, .35*x - .1*y, 1 - .4*x*x - .2*y*y),),
                coefficients={"p": p, "offset": offset})
    u, v = field(0), field(1)
    local = grid.local(u + coefficient("offset") * v)
    residual = (grid.integral(v.d(dimensions - 1)) + .15 * local**2 - grid.local(x + .3*y),
                grid.integral(u) / 2 - grid.local(v - .4))
    term = Term(grid.points.astype(np.float32), residual, weight=.7, sample_weights=np.linspace(.1, 1, grid.count))
    return model, term


def _target(term):
    @cache
    def ordinary(node):
        return replace(node, args=tuple(ordinary(arg) for arg in node.args), _fractional_stencil=None)

    return replace(term, residual=tuple(ordinary(node) for node in term.residual))


@pytest.mark.parametrize("dimensions,mode", [(1, "centered"), (2, "direct"), (2, "centered"), (3, "centered")])
def test_projection_matches_full_row_loss_and_pullback(dimensions, mode):
    model, term = _problem(dimensions, mode, "cpu", "float64")
    full = _target(term)
    assert objective_signature((term,)) == objective_signature((full,))
    projected = Trainer(model, [term])
    ordinary = Trainer(model, [full])
    assert isinstance(projected.groups[0], _AffineFractionalTerm)
    assert projected.groups[0].term.stack.shape[0] == 13
    assert ordinary.groups[0].stack.shape[-2] == len(term.points) > 13
    actual, expected = projected.loss_and_gradient(), ordinary.loss_and_gradient()
    assert actual[0] == pytest.approx(expected[0], rel=2e-11, abs=2e-12)
    for lhs, rhs in zip(actual[1], expected[1]):
        np.testing.assert_allclose(lhs, rhs, rtol=2e-10, atol=2e-11)
    for lhs, rhs in zip(residual_values(model, term.points, term.residual), residual_values(model, full.points, full.residual)):
        np.testing.assert_allclose(lhs, rhs, rtol=2e-10, atol=2e-11)


@pytest.mark.parametrize("device", ["cpu", "cpu-xla", "metal", "mps", "cuda", "cuda-mlx", "cuda-xla"])
def test_projection_matches_float64_and_resumes(device, tmp_path):
    if not device_info(device, dtype="float32")["available"]:
        pytest.skip(f"{device} unavailable")
    oracle, term = _problem(2, "centered", "cpu", "float64")
    target = Trainer(oracle, [_target(term)]).loss_and_gradient()
    model, term = _problem(2, "centered", device, "float32", weights=oracle.host_parameters())
    trainer = Trainer(model, [term], lr=.002, compile=True if device == "cuda" else None)
    loss, grad = trainer.loss_and_gradient()
    assert isinstance(trainer.groups[0], _AffineFractionalTerm)
    assert loss == pytest.approx(target[0], rel=2e-5)
    actual = np.concatenate([g.ravel() for g in grad])
    expected = np.concatenate([g.ravel() for g in target[1]])
    assert np.linalg.norm(actual - expected) < 3e-5*np.linalg.norm(expected)
    trainer.fit(3)
    checkpoint = tmp_path / "fractional.npz"
    trainer.save(checkpoint)
    resume = Trainer.load(checkpoint, [term], device=device, compile=True if device == "cuda" else None)
    trainer.fit(4)
    resume.fit(4)
    assert resume.iteration == trainer.iteration == 7
    for lhs, rhs in zip(resume.model.host_parameters(), model.host_parameters()):
        np.testing.assert_array_equal(lhs, rhs)
    assert resume.model.coefficients == model.coefficients


def test_modified_grid_and_nonaffine_query_expression_use_the_original_operator():
    x = np.linspace(-.6, .6, 7)[:, None]
    grid = fractional_laplacian(x, Ellipsoid([0.], [1.]), order=1.5 + coefficient("shift"), resolution=27)
    model = MLP((1, 1), coefficients={"shift": -.1})
    modified = replace(grid, weights=grid.weights * 2)
    assert modified.integral(field())._fractional_stencil is None
    assert grid.integral(field()**2)._fractional_stencil is None
    for g, value in ((modified, field()), (grid, field()**2)):
        trainer = Trainer(model, [Term(g.points, g.integral(value) - 1.)])
        assert not isinstance(trainer.groups[0], _AffineFractionalTerm)
        assert np.isfinite(trainer.loss_and_gradient()[0])
