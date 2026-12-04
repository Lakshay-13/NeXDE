"""Test Hamiltonian sampling from an independent linear Gaussian posterior."""

import json
import math
from pathlib import Path
import runpy
import subprocess
import sys

import numpy as np
import pytest

from nexde import (FeatureMap, HardConstraint, InverseGammaNoise, MLP, Posterior, Term, Trainer, coefficient, coordinate,
                   device_info, field, sample_and_predict, sample_posterior, sample_predict_schema, tensor)
from nexde._nuts import make_nuts_transition
from nexde.backend import Backend
from nexde.posterior import _conditional_noise_statistics, _likelihood


@pytest.mark.parametrize("device", ["cpu", "cpu-xla", "metal", "mps", "cuda", "cuda-mlx", "cuda-xla"])
@pytest.mark.parametrize("method", ["hmc", "nuts"])
def test_normal_posterior_with_hard_constraint_and_unchanged_fit(device, method):
    if not device_info(device)["available"]:
        pytest.skip(f"{device} unavailable")
    points = np.zeros((5, 1))
    u = field()
    # The hard output is u(x) = 1 + x*(a*x+b), and the data directly
    # observe the slope at x=0. An additional noisy measurement fits k.
    model = MLP((1, 1), device=device, coefficients={"k": .25},
                hard_constraints=(HardConstraint(0, 1, coordinate(0)),),
                parameters=(np.array([[.2]]), np.array([.3])))
    trainer = Trainer(model, [
        Term(points, u.d(0) - .8, name="slope"),
        Term(points, coefficient("k") + 2*u.d(0) - 3.2, name="physics"),
    ])
    original = model.host_parameters()
    starting = model.coefficients
    options = ({"draws": 230, "warmup": 50, "leapfrog_steps": 7} if method == "hmc"
               else {"draws": 420, "warmup": 120, "max_tree_depth": 7})
    result = sample_posterior(trainer, chains=2, step_size=.12, method=method,
                              coefficient_priors={"k": (.3, 1.4)}, seed=41467, noise={"slope": .5, "physics": .9},
                              **options)
    design = np.array([[1., 0.], [2., 1.]]) * (np.sqrt(len(points)) / np.array([[.5], [.9]]))
    target = np.sqrt(len(points)) * np.array([.8 / .5, 3.2 / .9])
    precision = design.T @ design + np.diag([1., 1/1.4**2])
    covariance = np.linalg.inv(precision)
    mean = covariance @ (design.T @ target + [0., .3/1.4**2])
    joint = np.stack((result.samples[1][..., 0], result.coefficient_samples["k"]), axis=-1).reshape(-1, 2)
    np.testing.assert_allclose(joint.mean(axis=0), mean, atol=.12, rtol=0)
    np.testing.assert_allclose(np.cov(joint, rowvar=False), covariance, rtol=.3, atol=.02)
    assert result.method == method
    if method == "nuts":
        assert min(result.acceptance_rate) > .5
        assert result.trajectory_steps.shape == (2, options["draws"])
        assert len(np.unique(result.trajectory_steps)) > 2
        assert result.trajectory_steps.max() < 2**7
        assert result.divergences.sum() < 12
        assert not result.trajectory_steps.flags.writeable
    else:
        assert min(result.acceptance_rate) > .8
        assert result.trajectory_steps is None
    assert result.predict([[0.], [.75]]).shape == (2, options["draws"], 2, 1)
    np.testing.assert_array_equal(result.predict([[0.]])[..., 0, 0], 1.)
    assert not result.coefficient_samples["k"].flags.writeable
    assert trainer.iteration == 0
    assert model.coefficients == starting
    for before, after in zip(original, model.host_parameters()):
        np.testing.assert_array_equal(before, after)


@pytest.mark.parametrize("device", ("cpu-xla", "metal", "cuda-mlx", "cuda-xla"))
@pytest.mark.parametrize("compiled", (False, True))
def test_dense_posterior_predictions_preserve_chain_draw_and_field_order(device, compiled):
    info = device_info(device)
    if not info["available"]:
        pytest.skip(f"{device} unavailable")
    x = coordinate(0)
    model = MLP((2, 3, 2), device=device, feature_map=FeatureMap(1, (x, x*x)),
                hard_constraints=(HardConstraint(0, 1, x),), coefficients={"k": .2})
    rng = np.random.default_rng(722)
    sizes = ((2, 3), (3,), (3, 2), (2,), (1,))
    samples = tuple(rng.normal(0, .4, (2, 129, *shape)).astype(info["dtype"]) for shape in sizes)
    posterior = Posterior(samples, (1., 1.), (0., 0.), model, compiled)
    w1, b1, w2, b2, _ = samples
    for values in ([0, .17, .59, 1], [0, .82, .24, .53]):
        points = np.array(values, dtype=info["dtype"])
        inputs = np.column_stack((points, points*points))
        hidden = np.tanh(np.einsum("ni,cdif->cdnf", inputs, w1) + b1[:, :, None, :])
        expected = np.einsum("cdnf,cdfo->cdno", hidden, w2) + b2[:, :, None, :]
        expected[..., 0] = 1 + points * expected[..., 0]
        actual = posterior.predict(points[:, None])
        assert actual.shape == (2, 129, 4, 2)
        np.testing.assert_array_equal(actual[:, :, 0, 0], 1.)
        np.testing.assert_allclose(actual, expected, rtol=4e-6, atol=4e-7)
    np.testing.assert_array_equal(posterior.coefficient_samples["k"], samples[-1][..., 0])


def test_sampling_validation_and_reproducibility():
    u = field()
    model = MLP((1, 1), parameters=(np.array([[.1]]), np.array([.1])))
    trainer = Trainer(model, [Term([[0.], [1.]], u)])
    for settings, text in [({"draws": 0}, "draws"), ({"chains": 0}, "chains"), ({"warmup": -1}, "warmup"),
                           ({"step_size": 0}, "step_size"), ({"network_prior": [0., 0.]}, "network prior"),
                           ({"method": "unknown"}, "method"), ({"method": "nuts", "max_tree_depth": 0}, "max_tree_depth"),
                           ({"method": "nuts", "leapfrog_steps": 3}, "leapfrog_steps"),
                           ({"max_tree_depth": 2}, "max_tree_depth"),
                           ({"target_acceptance": 1.2}, "target_acceptance"),
                           ({"target_acceptance": .8, "warmup": 0}, "target_acceptance"),
                           ({"adapt_mass": "yes"}, "adapt_mass must be a boolean"),
                           ({"adapt_mass": True, "warmup": 19}, "at least 20 warmup"),
                           ({"adapt_mass": "dense", "warmup": 19}, "at least 20 warmup"),
                           ({"coefficient_priors": {"unknown": (0., 1.)}}, "fitted coefficient names"),
                           ({"noise": {"unknown": 1}}, "each term name"), ({"noise": {"residual": 0}}, "noise")]:
        with pytest.raises(ValueError, match=text):
            sample_posterior(trainer, **settings)
    with pytest.raises(ValueError, match="requires MSE"):
        sample_posterior(Trainer(model, [Term([[0.]], u, loss="mae")]))
    with pytest.raises(TypeError, match="Trainer"):
        sample_posterior(model)
    options = {"chains": 1, "draws": 3, "warmup": 0, "leapfrog_steps": 1, "seed": 7}
    first = sample_posterior(trainer, **options)
    second = sample_posterior(trainer, **options)
    assert first.warmup_acceptance_rate == (0.,)
    assert first.step_sizes == (.02,)
    assert first.coefficient_samples == {}
    assert first.inverse_mass_diagonal is None
    for x, y in zip(first.samples, second.samples):
        np.testing.assert_array_equal(x, y)


def test_correlated_residual_loss_and_gradient_match_dense_precision():
    points = np.array([[0.], [.3], [.6], [1.]])
    weight, bias = np.array([[.8, -.3]]), np.array([.1, .7])
    target = np.array([[.2, .1], [.4, .8], [.5, .2], [.9, .5]])
    model = MLP((1, 2), parameters=(weight, bias))
    expr = tensor([field(i) - target[:, i] for i in range(2)])
    sample_weights = np.array([1., 3., 0., 2.])
    trainer = Trainer(model, [Term(points, expr, name="data", weight=9., sample_weights=sample_weights)])
    original_terms, original_groups = trainer.terms, trainer.groups
    covariance = .1 * np.exp(-np.abs(points - points.T))
    whitened, likelihood_weights, inferred = _likelihood(trainer, {"data": covariance})
    assert not inferred
    loss, (dw, db) = whitened._loss_and_gradient(model._state(), *likelihood_weights)
    raw = points @ weight + bias - target
    scale = np.sqrt(len(points) * sample_weights / sample_weights.sum())[:, None]
    residual = scale * raw
    adjoint = np.linalg.solve(covariance, residual)
    np.testing.assert_allclose(loss, np.sum(residual * adjoint), rtol=1e-13)
    np.testing.assert_allclose(dw, 2 * points.T @ (scale * adjoint), rtol=1e-13)
    np.testing.assert_allclose(db, 2 * np.sum(scale * adjoint, axis=0), rtol=1e-13)

    diagonal, matrix_weights, _ = _likelihood(trainer, {"data": np.eye(len(points)) * .25})
    _, scalar_weights, _ = _likelihood(trainer, {"data": .5})
    value, gradient = diagonal._loss_and_gradient(model._state(), *matrix_weights)
    scalar_value, scalar_gradient = trainer._loss_and_gradient(model._state(), *scalar_weights)
    np.testing.assert_allclose(value, scalar_value, rtol=1e-13)
    for actual, expected in zip(gradient, scalar_gradient, strict=True):
        np.testing.assert_allclose(actual, expected, rtol=1e-13)
    assert trainer.terms is original_terms and trainer.groups is original_groups
    assert trainer.iteration == 0


@pytest.mark.parametrize(("noise", "message"), [
    ([[1.]], "shape"),
    ([[1., .3], [.2, 1.]], "symmetric"),
    ([[1., 1.], [1., 1.]], "positive definite"),
    ([[1., 0.], [0., float("inf")]], "finite"),
    ([[1., 0.], [0.]], "rectangular"),
    ([[1., 0.], [0., 1j]], "real"),
])
def test_invalid_correlated_noise_has_term_specific_error(noise, message):
    trainer = Trainer(MLP((1, 1), seed=321), [Term([[0.], [1.]], field(), name="measurements")])
    with pytest.raises(ValueError, match=f"measurements.*{message}"):
        sample_posterior(trainer, noise={"measurements": noise}, warmup=0, draws=1, chains=1)


def test_inferred_noise_shares_one_variance_across_weighted_tensor_and_scalar_residuals():
    points = np.array([[.05], [.3], [.55], [.85]])
    weight, bias = np.array([[.4, -.2]]), np.array([.5, -.1])
    model = MLP((1, 2), parameters=(weight, bias))
    u, v = field(0), field(1)
    precision = np.asarray([2., 0., 1., 3.])
    trainer = Trainer(model, [Term(points, [u - .1, tensor([v + .3, u + v - .2])],
                                  name="observations", sample_weights=precision)])
    prior = InverseGammaNoise(2., .6)
    likelihood, weights, inferred = _likelihood(trainer, {"observations": prior})
    spec, shape, scale = inferred["observations"]
    assert shape == prior.shape + 9/2 and scale == prior.scale
    expected_fields = points @ weight + bias
    one, two = expected_fields.T
    residual = np.column_stack((one - .1, two + .3, one + two - .2))
    weighted = (len(points) * precision / precision.sum())[:, None] * residual
    squared = float(np.sum(residual * weighted))
    denominator = prior.scale + .5 * squared
    direction = 2 * shape * weighted / denominator
    field_direction = direction[:, :2] + direction[:, 2:]
    actual, (dw, db) = likelihood._loss_and_gradient(model._state(), *weights)
    np.testing.assert_allclose(actual, 2 * shape * np.log1p(.5 * squared / prior.scale), rtol=1e-14)
    np.testing.assert_allclose(dw, points.T @ field_direction, rtol=1e-14)
    np.testing.assert_allclose(db, field_direction.sum(axis=0), rtol=1e-14)
    np.testing.assert_allclose(_conditional_noise_statistics(likelihood, (spec,))(model._state()), [squared],
                               rtol=1e-14)


def test_inferred_noise_draws_exact_conditional_scales_from_multiple_terms():
    points = np.zeros((4, 1))
    u = field()
    model = MLP((1, 1), hard_constraints=(HardConstraint(0, 0, coordinate(0)),), seed=3)
    a, b = np.array([-.5, .8, -.2, .6]), np.array([.05, -.1, -.2, .15])
    trainer = Trainer(model, [Term(points, u-a, name="a"), Term(points, u-b, name="b"),
                              Term(points, u, name="known")])
    priors = {"a": InverseGammaNoise(3., .4), "b": InverseGammaNoise(1.7, .09)}
    options = dict(draws=480, chains=2, warmup=0, leapfrog_steps=3, seed=91883,
                   noise={**priors, "known": np.eye(len(points)) * .04})
    result = sample_posterior(trainer, **options)
    again = sample_posterior(trainer, **options)
    assert set(result.noise_samples) == {"a", "b"}
    for name, residual in (("a", a), ("b", b)):
        prior = priors[name]
        shape = prior.shape + .5 * len(points)
        scale = prior.scale + .5 * (residual @ residual)
        exact_mean = math.sqrt(scale) * math.exp(math.lgamma(shape - .5) - math.lgamma(shape))
        exact_std = math.sqrt(scale / (shape - 1) - exact_mean**2)
        draws = result.noise_samples[name]
        assert draws.shape == (2, 480) and not draws.flags.writeable
        np.testing.assert_array_equal(draws, again.noise_samples[name])
        assert draws.mean() == pytest.approx(exact_mean, rel=.04)
        assert draws.std() == pytest.approx(exact_std, rel=.11)


def test_inferred_noise_validation():
    for shape, scale in ((0, 1), (True, 1), (1, np.nan), (float("inf"), 2), (1, "value")):
        with pytest.raises(ValueError, match="finite positive"):
            InverseGammaNoise(shape, scale)
    term = Term([[0.], [1.]], field(), name="data")
    trainer = Trainer(MLP((1, 1), dtype="float32"), [term])
    with pytest.raises(ValueError, match="data noise prior is outside"):
        sample_posterior(trainer, noise={"data": InverseGammaNoise(1, 1e-300)}, draws=1, warmup=0)
    with pytest.raises(ValueError, match="data noise prior must give inverse_gamma shape and scale"):
        sample_posterior(trainer, noise={"data": {"inverse_gamma": {"shape": 2}}}, draws=1, warmup=0)
    repeated = Trainer(trainer.model, [term, term])
    with pytest.raises(ValueError, match="unique name"):
        sample_posterior(repeated, noise={"data": InverseGammaNoise(1, 1)}, draws=1, warmup=0)
    zero_model = MLP((1, 1), dtype="float32", parameters=(np.zeros((1, 1)), np.zeros(1)))
    zero = Trainer(zero_model, [term])
    prior = InverseGammaNoise(1, np.finfo(np.float32).tiny)
    likelihood, weights, _ = _likelihood(zero, {"data": prior})
    with np.errstate(over="raise", invalid="raise"):
        value, gradient = likelihood._loss_and_gradient(zero_model._state(), *weights)
    assert value == 0
    for block in gradient:
        np.testing.assert_array_equal(block, 0)


def test_inferred_noise_cli_and_schema():
    from jsonschema import Draft202012Validator

    path = Path(__file__).resolve().parents[1] / "examples" / "bayesian_noise.json"
    request = json.loads(path.read_text(encoding="utf-8"))
    validator = Draft202012Validator(sample_predict_schema())
    validator.validate(request)
    bad = {**request["sampling"]["noise"], "measurements": {"inverse_gamma": {"shape": 0, "scale": .08}}}
    assert not validator.is_valid({**request, "sampling": {**request["sampling"], "noise": bad}})
    result = subprocess.run([sys.executable, "-m", "nexde", "sample-predict", str(path)], check=True,
                            capture_output=True, text=True, timeout=50)
    estimate = json.loads(result.stdout)["posterior"]
    assert estimate == sample_and_predict(**request)["posterior"]
    reference = runpy.run_path(str(path.with_suffix(".py")))["reference"]
    mean, std = reference(request)
    assert estimate["noise"]["measurements"]["mean"] == pytest.approx(mean[0], abs=.26*std[0])
    assert estimate["noise"]["measurements"]["std"] == pytest.approx(std[0], rel=.21)
    assert estimate["coefficients"]["k"]["mean"] == pytest.approx(mean[1], abs=.26*std[1])
    np.testing.assert_allclose(np.ravel(estimate["field"]["mean"]), mean[2:], atol=.26*max(std[2:]), rtol=0)


def test_nuts_depth_diagnostics_divergence_and_repeatability():
    u = field()
    model = MLP((1, 1), parameters=(np.array([[.1]]), np.array([.1])))
    trainer = Trainer(model, [Term([[0.], [1.]], u, weight=1.e4)])
    options = {"method": "nuts", "draws": 5, "warmup": 0, "chains": 1, "max_tree_depth": 1, "seed": 41}
    first = sample_posterior(trainer, step_size=1.e-4, **options)
    second = sample_posterior(trainer, step_size=1.e-4, **options)
    np.testing.assert_array_equal(first.trajectory_steps, 1)
    np.testing.assert_array_equal(first.depth_limit_hits, True)
    np.testing.assert_array_equal(first.divergences, False)
    for a, b in zip(first.samples, second.samples):
        np.testing.assert_array_equal(a, b)
    divergent = sample_posterior(trainer, step_size=50., **options)
    assert divergent.acceptance_rate == (0.,)
    np.testing.assert_array_equal(divergent.divergences, True)
    np.testing.assert_array_equal(divergent.depth_limit_hits, False)
    for block, original in zip(divergent.samples, model.host_parameters()):
        np.testing.assert_array_equal(block, np.broadcast_to(original, block.shape))


def test_warmup_adapts_an_initially_unstable_step_size_to_the_analytic_posterior():
    model = MLP((1, 1), coefficients={"k": .2}, seed=9)
    points = np.zeros((5, 1))
    trainer = Trainer(model, [Term(points, coefficient("k") - .7, weight=len(points) / .14**2)])
    result = sample_posterior(trainer, draws=450, warmup=175, chains=2, step_size=.8,
                              leapfrog_steps=9, target_acceptance=.8, seed=47229)
    assert all(0 < step < .14 for step in result.step_sizes)
    assert min(result.acceptance_rate) > .6
    fitted = result.coefficient_samples["k"]
    variance = 1 / (len(points) / .14**2 + 1)
    mean = variance * len(points) * .7 / .14**2
    assert fitted.mean() == pytest.approx(mean, abs=.025)
    assert fitted.std() == pytest.approx(np.sqrt(variance), rel=.25)


def test_diagonal_nuts_agrees_with_whitened_unit_dynamics():
    backend = Backend("cpu")
    scales = np.array([.125, 8.])

    def standard(state):
        z, = state
        return .5 * np.dot(z, z), (z,)

    def anisotropic(state):
        z = state[0] / scales
        return .5 * np.dot(z, z), (z / scales,)

    standard_step = make_nuts_transition(backend, standard, False)
    anisotropic_step = make_nuts_transition(backend, anisotropic, False)
    position = (np.array([1.8, -.35]),)
    physical = (position[0] * scales,)
    for seed in (4, 12, 19, 62, 74, 112):
        rng = np.random.default_rng(seed)
        momentum = rng.standard_normal(2)
        white, *white_info = standard_step(position, (momentum,), *standard(position), .45, 5,
                                           np.random.default_rng(seed), ())
        transformed, *metric_info = anisotropic_step(physical, (momentum / scales,), *anisotropic(physical),
                                                     .45, 5, np.random.default_rng(seed), (), (scales**2,))
        np.testing.assert_allclose(transformed[0][0] / scales, white[0][0], rtol=1e-13)
        np.testing.assert_allclose(transformed[1], white[1], rtol=1e-13)
        assert metric_info == white_info


def test_dense_nuts_agrees_with_whitened_unit_dynamics():
    backend = Backend("cpu")
    lower = np.array([[.45, 0.], [.8, 1.3]])
    inverse = np.linalg.inv(lower)

    def standard(state):
        z, = state
        return .5 * np.dot(z, z), (z,)

    def correlated(state):
        z = inverse @ state[0]
        return .5 * np.dot(z, z), (inverse.T @ z,)

    standard_step = make_nuts_transition(backend, standard, False)
    dense_step = make_nuts_transition(backend, correlated, False, dense=True)
    position = (np.array([1.8, -.35]),)
    physical = (lower @ position[0],)
    for seed in (4, 12, 19, 62, 74, 112):
        momentum = np.random.default_rng(seed).standard_normal(2)
        white, *white_info = standard_step(position, (momentum,), *standard(position), .45, 5,
                                           np.random.default_rng(seed), ())
        transformed, *metric_info = dense_step(physical, (inverse.T @ momentum,), *correlated(physical), .45, 5,
                                               np.random.default_rng(seed), (), lower @ lower.T)
        np.testing.assert_allclose(inverse @ transformed[0][0], white[0][0], atol=1e-13)
        np.testing.assert_allclose(transformed[1], white[1], atol=1e-13)
        assert metric_info[0] == white_info[0] and metric_info[2:] == white_info[2:]
        assert metric_info[1] == pytest.approx(white_info[1], abs=1e-13)


@pytest.mark.parametrize(("device", "method"), [
    ("cpu", "hmc"), ("cpu", "nuts"), ("cpu-xla", "hmc"), ("metal", "nuts"), ("mps", "hmc"),
    ("cuda", "nuts"), ("cuda-mlx", "nuts"), ("cuda-xla", "hmc"),
])
def test_dense_mass_samples_a_correlated_posterior(device, method):
    if not device_info(device)["available"]:
        pytest.skip(f"{device} unavailable")
    points = np.zeros((5, 1))
    u = field()
    model = MLP((1, 1), device=device, seed=9, coefficients={"k": .2})
    trainer = Trainer(model, [
        Term(points, u.d(0) + coefficient("k") - 1.2, name="physics"),
        Term(points, u - .25, name="observation"),
    ])
    method_options = {"leapfrog_steps": 9} if method == "hmc" else {"max_tree_depth": 7}
    result = sample_posterior(trainer, draws=650, warmup=260, chains=2, step_size=.055, method=method,
                              adapt_mass="dense", noise={"physics": .15, "observation": .4},
                              seed=71893, **method_options)
    metric = result.inverse_mass_dense
    assert result.inverse_mass_diagonal is None and result.inverse_mass_block_indices == (0, 1, 2)
    assert metric.shape == (2, 3, 3) and not metric.flags.writeable
    np.testing.assert_array_equal(metric, metric.swapaxes(1, 2))
    assert np.linalg.eigvalsh(metric).min() > 0
    assert np.all(metric[:, 0, 2] / np.sqrt(metric[:, 0, 0] * metric[:, 2, 2]) < -.8)

    design = np.array([[1., 0., 1.], [0., 1., 0.]]) * (np.sqrt(len(points)) / np.array([[.15], [.4]]))
    target = np.sqrt(len(points)) * np.array([1.2 / .15, .25 / .4])
    covariance = np.linalg.inv(design.T @ design + np.eye(3))
    mean = covariance @ (design.T @ target)
    sigma = np.sqrt(covariance.diagonal())
    joint = np.stack([block.reshape(-1) for block in result.samples], axis=1)
    np.testing.assert_array_less(np.abs(joint.mean(axis=0) - mean) / sigma, .22)
    np.testing.assert_allclose(np.cov(joint, rowvar=False) / np.outer(sigma, sigma),
                               covariance / np.outer(sigma, sigma), atol=.24, rtol=0)
    assert min(result.acceptance_rate) > .55


@pytest.mark.parametrize(("device", "method"), [
    ("cpu", "hmc"), ("cpu", "nuts"), ("cpu-xla", "hmc"), ("metal", "nuts"), ("mps", "hmc"),
    ("cuda", "nuts"), ("cuda-mlx", "nuts"), ("cuda-xla", "hmc"),
])
def test_diagonal_mass_samples_an_anisotropic_posterior(device, method):
    if not device_info(device)["available"]:
        pytest.skip(f"{device} unavailable")
    model = MLP((1, 1), device=device, seed=9, coefficients={"k": .2})
    points = np.zeros((5, 1))
    trainer = Trainer(model, [Term(points, coefficient("k") - .7, weight=len(points) / .08**2)])
    method_options = {"leapfrog_steps": 9} if method == "hmc" else {"max_tree_depth": 7}
    result = sample_posterior(trainer, draws=480, warmup=225, chains=2, step_size=.022, method=method,
                              adapt_mass=True, seed=61723, **method_options)
    inverse_mass = result.inverse_mass_diagonal
    assert inverse_mass is not None and len(inverse_mass) == len(result.samples)
    for diagonal, samples in zip(inverse_mass, result.samples, strict=True):
        assert diagonal.shape == samples.shape[:1] + samples.shape[2:]
        assert not diagonal.flags.writeable
        assert np.all(np.isfinite(diagonal) & (diagonal > 0))
    assert inverse_mass[-1].max() < .05 * inverse_mass[1].min()

    precision = len(points) / .08**2
    expected_mean = np.array([0., 0., .7 * precision / (1. + precision)])
    expected_std = np.array([1., 1., 1. / np.sqrt(1. + precision)])
    samples = np.stack([block.reshape(-1) for block in result.samples], axis=1)
    np.testing.assert_array_less(np.abs(samples.mean(axis=0) - expected_mean) / expected_std, .22)
    np.testing.assert_allclose(samples.std(axis=0), expected_std, rtol=.22)
    assert min(result.acceptance_rate) > .60


def test_posterior_json_contract():
    from jsonschema import Draft202012Validator

    schema = sample_predict_schema()
    Draft202012Validator.check_schema(schema)
    request = Path(__file__).resolve().parents[1] / "examples" / "bayesian_inverse.json"
    raw = json.loads(request.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(raw)
    response = sample_and_predict(**raw)
    assert response["posterior"]["quantile_levels"] == [.05, .5, .95]
    k = response["posterior"]["coefficients"]["k"]
    assert k["mean"] == pytest.approx(1.8071, abs=.08)
    assert k["std"] == pytest.approx(.3085, rel=.2)
    np.testing.assert_allclose(response["posterior"]["field"]["std"], [[.1502], [.1194]], rtol=.2)
    adaptive = {**raw, "sampling": {**raw["sampling"], "step_size": .5, "target_acceptance": .8}}
    Draft202012Validator(schema).validate(adaptive)
    tuned = sample_and_predict(**adaptive)["posterior"]
    assert max(tuned["step_sizes"]) < .2
    assert min(tuned["acceptance_rate"]) > .6
    assert tuned["coefficients"]["k"]["mean"] == pytest.approx(1.8071, abs=.1)

    command = [sys.executable, "-m", "nexde"]
    schema_response = subprocess.run([*command, "sample-predict-schema"], check=True, text=True,
                                     capture_output=True, timeout=30)
    assert json.loads(schema_response.stdout) == schema
    completed = subprocess.run([*command, "sample-predict", str(request)], check=True, text=True,
                               capture_output=True, timeout=30)
    assert json.loads(completed.stdout)["posterior"] == response["posterior"]


def test_nuts_schema_and_json_cli():
    from jsonschema import Draft202012Validator

    request = Path(__file__).resolve().parents[1] / "examples" / "bayesian_nuts.json"
    raw = json.loads(request.read_text(encoding="utf-8"))
    validator = Draft202012Validator(sample_predict_schema())
    validator.validate(raw)
    assert not validator.is_valid({**raw, "sampling": {**raw["sampling"], "leapfrog_steps": 10}})
    result = subprocess.run([sys.executable, "-m", "nexde", "sample-predict", "-"], input=json.dumps(raw),
                            check=True, text=True, capture_output=True, timeout=50)
    approximation = json.loads(result.stdout)["posterior"]
    assert approximation["method"] == "nuts"
    assert len(approximation["mean_trajectory_steps"]) == len(approximation["divergences"]) == 2
    assert approximation["coefficients"]["k"]["mean"] == pytest.approx(1.8071, abs=.10)


def test_diagonal_mass_schema_and_json_cli():
    from jsonschema import Draft202012Validator

    request = Path(__file__).resolve().parents[1] / "examples" / "bayesian_diagonal.json"
    raw = json.loads(request.read_text(encoding="utf-8"))
    validator = Draft202012Validator(sample_predict_schema())
    validator.validate(raw)
    assert not validator.is_valid({**raw, "sampling": {**raw["sampling"], "warmup": 19}})
    result = subprocess.run([sys.executable, "-m", "nexde", "sample-predict", str(request)],
                            check=True, text=True, capture_output=True, timeout=50)
    approximation = json.loads(result.stdout)["posterior"]
    assert approximation["mass_matrix"]["kind"] == "diagonal"
    assert np.all(np.array(approximation["mass_matrix"]["inverse_mass_max"]) >
                  np.array(approximation["mass_matrix"]["inverse_mass_min"]))
    assert approximation["coefficients"]["k"]["mean"] == pytest.approx(1.342, abs=.14)


@pytest.mark.parametrize("example_name", ("bayesian_correlated.json", "bayesian_dense.json"))
def test_correlated_noise_schema_and_json_cli(example_name):
    from jsonschema import Draft202012Validator

    request = Path(__file__).resolve().parents[1] / "examples" / example_name
    raw = json.loads(request.read_text(encoding="utf-8"))
    validator = Draft202012Validator(sample_predict_schema())
    validator.validate(raw)
    result = subprocess.run([sys.executable, "-m", "nexde", "sample-predict", str(request)],
                            check=True, text=True, capture_output=True, timeout=50)
    estimate = json.loads(result.stdout)["posterior"]
    assert estimate == sample_and_predict(**raw)["posterior"]
    if raw["sampling"].get("adapt_mass") == "dense":
        assert not validator.is_valid({**raw, "sampling": {**raw["sampling"], "warmup": 19}})
        metric = estimate["mass_matrix"]
        assert metric["kind"] == "dense" and metric["dimension"] == 3
        assert metric["active_block_indices"] == [0, 1, 2]
        assert min(metric["inverse_mass_diagonal_min"]) > 0
    rows = raw["problem"]["observations"][0]
    x = np.ravel(rows["points"])
    design = np.column_stack((x, np.ones(len(x)), np.zeros(len(x))))
    physics = np.broadcast_to([1., 0., -1.], design.shape) / raw["sampling"]["noise"]["residual"]
    means = np.array([0., 0., .2])
    prior = np.diag([.25, .25, 1 / 1.5**2])
    weighted = np.linalg.solve(raw["sampling"]["noise"]["measurements"], design)
    covariance = np.linalg.inv(physics.T @ physics + design.T @ weighted + prior)
    mean = covariance @ (weighted.T @ rows["values"]["u"] + prior @ means)
    assert estimate["coefficients"]["k"]["mean"] == pytest.approx(mean[2], abs=.08)
    assert estimate["coefficients"]["k"]["std"] == pytest.approx(np.sqrt(covariance[2, 2]), rel=.2)
