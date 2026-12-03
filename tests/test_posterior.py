"""Test Hamiltonian sampling from an independent linear Gaussian posterior."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from nexde import (FeatureMap, HardConstraint, MLP, Posterior, Term, Trainer, coefficient, coordinate, device_info, field,
                   sample_and_predict, sample_posterior, sample_predict_schema)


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
    for x, y in zip(first.samples, second.samples):
        np.testing.assert_array_equal(x, y)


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
