import numpy as np
import pytest

from nexde import HardConstraint, MLP, Term, Trainer, coefficient, coordinate, field


@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_cpu_affine_mse_matches_weighted_system_and_resumes(dtype, tmp_path, monkeypatch):
    x, y = coordinate(0), coordinate(1)
    u, v = field(0), field(1)
    points = np.random.default_rng(392).uniform(.05, .95, (129, 2)).astype(dtype)
    constraints = (HardConstraint(0, 1 + x, x * (1 - x)), HardConstraint(1, y, 1 - y))
    equations = (u.d(1) + .2 * u.d(0, 0) - 2 * v.d(0, 1) / 3 - x + y,
                 v + u.d(0) - y * v.d(1) - .8)
    terms = (
        Term(points, equations, weight=1.7, sample_weights=np.linspace(0, 1.2, len(points))),
        Term(points[::2], equations, weight=.6),
        Term(points[:17], (u - y, v - x), weight=2.4),
        Term(points[-19:], (u + x, 3 * v - x), weight=.9),
    )

    def model():
        return MLP((2, 12, 12, 2), dtype=dtype, seed=321, hard_constraints=constraints)

    # Exercise the affine tables independently of the fused dense executor.
    with monkeypatch.context() as ordinary:
        ordinary.setattr("nexde.solver.bind_numpy_affine_mse", lambda *a: None)
        reference = Trainer(model(), terms, compile=False)
    candidate = Trainer(model(), terms, compile=False)
    assert all(group.affine_mse is not None for group in candidate.groups)
    tol = 40 * np.finfo(dtype).eps
    loss, gradient = candidate.loss_and_gradient()
    expected_loss, expected_gradient = reference.loss_and_gradient()
    np.testing.assert_allclose(loss, expected_loss, rtol=tol, atol=tol)
    np.testing.assert_allclose(loss, candidate.loss(), rtol=tol, atol=tol)
    for actual, expected in zip(gradient, expected_gradient):
        np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol)
    for trainer in (reference, candidate):
        trainer.fit(8)
    assert reference.iteration == candidate.iteration == 8
    np.testing.assert_allclose(candidate.model.predict(points), reference.model.predict(points), rtol=tol, atol=tol)

    saved = tmp_path / "affine-checkpoint.npz"
    candidate.save(saved)
    resumed = Trainer.load(saved, terms, compile=False)
    assert resumed.iteration == 8
    for trainer in (candidate, resumed):
        trainer.fit(4)
    np.testing.assert_array_equal(resumed.model.predict(points), candidate.model.predict(points))


def test_cpu_affine_mse_rebinds_and_preserves_general_objectives():
    u, v, x = field(0), field(1), coordinate(0)
    points = np.linspace(.1, .9)[:, None]
    trainer = Trainer(MLP((1, 8, 2), seed=93), [Term(points, u - x)])
    assert trainer.groups[0].affine_mse is not None

    for terms in ((Term(points, u * u.d(0)),),
                  (Term(points, u - x, loss="mae"),),
                  (Term(points, u.d(0)), Term(points, v.d(0)))):
        trainer.replace_terms(terms)
        assert trainer.groups[0].affine_mse is None
        assert trainer.loss_and_gradient()[0] == pytest.approx(trainer.loss())
    trainer.replace_terms([Term(points, u - 2 * x)])
    assert trainer.groups[0].affine_mse is not None
    assert trainer.loss_and_gradient()[0] == pytest.approx(trainer.loss())

    inverse = Trainer(MLP((1, 8, 1), seed=93, coefficients={"a": .4}),
                      [Term(points, u.d(0) - coefficient("a") * u)])
    assert inverse.groups[0].affine_mse is None
    assert inverse.loss_and_gradient()[0] == pytest.approx(inverse.loss())


def test_cpu_affine_mse_preserves_numpy_weight_promotion(monkeypatch):
    weight = np.float64(.78)
    points = np.linspace(.1, .9)[:, None]
    terms = [Term(points, field() - coordinate(0), weight=weight)]

    def trainer():
        return Trainer(MLP((1, 8, 1), dtype="float32", seed=93), terms)

    candidate = trainer()
    if np.result_type(np.dtype("float32"), weight) == np.dtype("float64"):
        assert candidate.groups[0].affine_mse is None
    with monkeypatch.context() as ordinary:
        ordinary.setattr("nexde.solver.bind_numpy_affine_mse", lambda *a: None)
        reference = trainer()
    found, expected = candidate.loss_and_gradient(), reference.loss_and_gradient()
    np.testing.assert_allclose(found[0], expected[0], rtol=5e-7)
    for actual, target in zip(found[1], expected[1]):
        assert actual.dtype == target.dtype
        np.testing.assert_allclose(actual, target, rtol=5e-7, atol=2e-7)
