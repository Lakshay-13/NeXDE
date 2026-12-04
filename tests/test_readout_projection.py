"""Exercise projected Adam objectives through the installed Metal trainer."""

import numpy as np
import pytest

from nexde import HardConstraint, MLP, Term, Trainer, caputo, coordinate, device_info, field


def _objective(case):
    x, u = coordinate(0), field()
    query = np.linspace(.07, .93, 41, dtype=np.float32)[:, None]
    if case == "beam":
        points = query
        residual = u.d(0, 0, 0, 0) / 24 - 1
        boundary = HardConstraint(0, 0, x*x*(1-x)*(1-x))
    else:
        grid = caputo(query, axis=0, order=.5, lower=0, nodes=8)
        points = grid.points
        residual = grid.integral(u) - grid.local(x)**1.5
        boundary = HardConstraint(0, 0, x*x)
    term = Term(points, residual, weight=1.7, sample_weights=np.linspace(.6, 1.4, len(query)))
    return (term,), boundary, query


@pytest.mark.parametrize("case", ("beam", "caputo"))
def test_metal_projection_matches_affine_objective_and_resumes(case, monkeypatch, tmp_path):
    if not device_info("metal")["available"]:
        pytest.skip("requires Apple Metal")
    terms, boundary, query = _objective(case)

    def trainer():
        model = MLP((1, 9, 9, 1), device="metal", seed=237, hard_constraints=(boundary,))
        return Trainer(model, terms, lr=.003)

    with monkeypatch.context() as ordinary:
        ordinary.setattr("nexde.solver.bind_readout_projection", lambda *_: None)
        reference = trainer()
    candidate = trainer()
    assert candidate.compiled and candidate.groups[0].readout_projection is not None
    original_loss, original_gradient = reference.loss_and_gradient()
    loss, gradient = candidate.loss_and_gradient()
    np.testing.assert_allclose(loss, original_loss, rtol=6e-6, atol=2e-7)
    for actual, expected in zip(gradient, original_gradient, strict=True):
        np.testing.assert_allclose(actual, expected, rtol=5e-5, atol=4e-7)

    reference.fit(9, record_every=9)
    candidate.fit(4, record_every=4)
    checkpoint = tmp_path / "projected.npz"
    candidate.save(checkpoint)
    resumed = Trainer.load(checkpoint, terms, device="metal")
    assert resumed.iteration == 4 and resumed.groups[0].readout_projection is not None
    for fit in (candidate, resumed):
        fit.fit(5, record_every=5)
        assert fit.iteration == reference.iteration == 9
        np.testing.assert_allclose(fit.model.predict(query), reference.model.predict(query), rtol=5e-5, atol=4e-7)
    np.testing.assert_array_equal(resumed.model.predict(query), candidate.model.predict(query))

    nonlinear = (Term(query, field() * field() - 1),)
    candidate.replace_terms(nonlinear)
    assert candidate.groups[0].readout_projection is None
    assert np.isfinite(candidate.loss_and_gradient()[0])


def test_metal_eager_and_multiple_scalar_terms_keep_the_existing_path():
    if not device_info("metal")["available"]:
        pytest.skip("requires Apple Metal")
    terms, boundary, query = _objective("beam")
    model = MLP((1, 8, 1), device="metal", hard_constraints=(boundary,))
    eager = Trainer(model, terms, compile=False)
    assert eager.groups[0].readout_projection is None
    multiple = Trainer(model, (*terms, Term(query[:2], field())))
    assert all(group.readout_projection is None for group in multiple.groups)
