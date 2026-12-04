"""Check the installed CUDA affine MSE route against the ordinary residual graph."""

import numpy as np
import pytest

from nexde import HardConstraint, MLP, Term, Trainer, coordinate, device_info, example, field, solve
from nexde._gpu_jets import eager_cuda_activation


@pytest.mark.parametrize("compiled", [True, False])
def test_cuda_affine_mse_matches_weighted_mixed_jet_pullback(compiled, monkeypatch):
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

    with monkeypatch.context() as ordinary:
        ordinary.setattr("nexde._cuda_affine_mse.bind_affine_mse", lambda *a: None)
        reference = Trainer(model(), terms, compile=False)
    candidate = Trainer(model(), terms, compile=compiled)
    assert candidate.compiled is compiled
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


def test_cuda_eager_affine_residual_reuses_packaged_kernel_and_resumes(tmp_path, monkeypatch):
    if not device_info("cuda-mlx")["available"]:
        pytest.skip("requires the MLX CUDA runtime and GPU")

    u = field()
    points = np.random.default_rng(54).uniform(.05, .95, (25, 3)).astype(np.float32)
    terms = (Term(points, u.d(0, 0) - u + .3),
             Term(points[:13], u.d(0, 1) + u.d(0, 2) + u.d(1, 1) - u))
    model = MLP((3, 8, 8, 1), device="cuda-mlx", seed=451)

    def unexpected_compile(*args, **kwargs):
        pytest.fail("the eager CUDA solve tried to compile a NeXDE graph or generated kernel")

    monkeypatch.setattr(model.backend.xp.fast, "cuda_kernel", unexpected_compile)
    monkeypatch.setattr(model.backend.xp, "compile", unexpected_compile)
    trainer = Trainer(model, terms, compile=False)
    assert trainer.groups[0].accelerator is not None
    assert all(group.accelerator is eager_cuda_activation(model.backend.xp, group.plan)
               for group in trainer.groups)
    assert all(group.affine_mse is not None for group in trainer.groups)
    trainer.fit(9, record_every=9)
    checkpoint = tmp_path / "cuda-eager.npz"
    trainer.save(checkpoint)
    resumed = Trainer.load(checkpoint, terms, device="cuda-mlx", compile=False)
    assert resumed.iteration == 9
    assert not resumed.compiled
    for fit in (trainer, resumed):
        fit.fit(11, record_every=11)
    np.testing.assert_allclose(trainer.model.predict(points), resumed.model.predict(points), rtol=1e-6, atol=2e-7)


def test_cuda_eager_poisson_retains_accuracy_at_the_public_budget(monkeypatch):
    if not device_info("cuda-mlx")["available"]:
        pytest.skip("requires the MLX CUDA runtime and GPU")

    options = {"device": "cuda-mlx", "compile": False, "seed": 27}
    with monkeypatch.context() as ordinary:
        ordinary.setattr("nexde._cuda_affine_mse.bind_affine_mse", lambda *a: None)
        reference = solve(example("poisson"), **options)
    result = solve(example("poisson"), **options)
    assert result.report["validation"]["target_met"]
    np.testing.assert_allclose(result.report["validation"]["relative_l2_error"],
                               reference.report["validation"]["relative_l2_error"], rtol=.05, atol=2e-4)


def test_cuda_eager_ordered_beam_reproduces_the_array_adam_state(monkeypatch):
    if not device_info("cuda-mlx")["available"]:
        pytest.skip("requires the MLX CUDA runtime and GPU")

    options = {"device": "cuda-mlx", "compile": False, "seed": 81, "steps": 30, "optimizer": "adam"}
    problem = example("beam")
    with monkeypatch.context() as ordinary:
        ordinary.setattr("nexde.solver.eager_cuda_activation", lambda *_: None)
        reference = solve(problem, **options)
    actual = solve(problem, **options)
    assert actual.report["device"] == "cuda-mlx"
    assert actual.report["iterations"] == reference.report["iterations"] == options["steps"]
    assert any(group.accelerator is not None and len(group.plan.keys[-1]) == 4 for group in actual.trainer.groups)
    assert actual.report["final_training_loss"] == reference.report["final_training_loss"]
    assert actual.report["validation"] == reference.report["validation"]
    with actual.model.backend.scope():
        for name in ("m", "v"):
            for left, right in zip(getattr(actual.trainer, name), getattr(reference.trainer, name), strict=True):
                np.testing.assert_array_equal(actual.model.backend.host(left), reference.model.backend.host(right))
    for left, right in zip(actual.model.host_parameters(), reference.model.host_parameters(), strict=True):
        np.testing.assert_array_equal(left, right)
