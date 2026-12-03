"""Check the installed CUDA affine MSE route against the ordinary residual graph."""

import numpy as np
import pytest

from nexde import HardConstraint, MLP, Term, Trainer, coordinate, device_info, field


def test_cuda_affine_mse_matches_weighted_mixed_jet_pullback():
    if not device_info("cuda-mlx")["available"]:
        pytest.skip("requires the MLX CUDA runtime and GPU")

    x, t = coordinate(0), coordinate(1)
    u, v = field(0), field(1)
    points = np.random.default_rng(145).uniform(.05, .95, (129, 2)).astype(np.float32)
    constraints = (HardConstraint(0, 1 + x, x * (1 - x)),
                   HardConstraint(1, t, 1 - t))
    terms = (
        Term(points, (u.d(1) + .2 * u.d(0, 0) - 2 * v.d(0, 1) / 3 - x + t,
                      v + u.d(0) - t * v.d(1) - .8),
             weight=1.7, sample_weights=np.linspace(.3, 1.2, len(points))),
        Term(points[:17], (u - t, v - x), weight=2.4),
    )
    def model():
        return MLP((2, 12, 12, 2), device="cuda-mlx", dtype="float32", seed=321,
                   hard_constraints=constraints)

    reference = Trainer(model(), terms, compile=False)
    candidate = Trainer(model(), terms, compile=True)
    assert all(group.affine_mse is not None for group in candidate.groups)
    expected_loss, expected_gradients = reference.loss_and_gradient()
    loss, gradients = candidate.loss_and_gradient()
    np.testing.assert_allclose(loss, expected_loss, rtol=5e-6, atol=2e-7)
    for actual, expected in zip(gradients, expected_gradients):
        np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=3e-7)
    np.testing.assert_allclose(loss, candidate.loss(), rtol=5e-6, atol=2e-7)

    for trainer in (reference, candidate):
        trainer.fit(3, record_every=3)
    np.testing.assert_allclose(candidate.model.predict(points[::11]), reference.model.predict(points[::11]),
                               rtol=2e-5, atol=5e-7)

    nonlinear = (Term(points, u.d(1) + u * u.d(0) - .3),)
    candidate.replace_terms(nonlinear)
    assert all(group.affine_mse is None for group in candidate.groups)
    assert np.isfinite(candidate.loss_and_gradient()[0])
