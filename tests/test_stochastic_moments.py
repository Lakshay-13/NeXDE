"""Fit and inspect stochastic moment observations through the public entry points."""

import json
import math
import subprocess
import sys

import numpy as np
import pytest
from jsonschema import Draft202012Validator

from nexde import (MLP, SDESolver, Term, Trainer, device_info, example, fit_and_predict, fit_predict_schema,
                   problem_schema, sde_solver, validate_problem)


@pytest.mark.parametrize("device", ("cpu", "cpu-xla", "metal", "mps", "cuda", "cuda-mlx", "cuda-xla"))
def test_inverse_sde_from_unlabeled_moments_on_independent_times(device):
    info = device_info(device)
    if not info["available"]:
        pytest.skip(f"{device} is unavailable")
    solver = SDESolver(example("stochastic-moments"))
    fit = solver.fit(device=device)
    coeffs = fit.report["coefficients"]
    assert coeffs["mu"] == pytest.approx(.27, abs=3e-4)
    assert math.exp(coeffs["log_sigma"]) == pytest.approx(.18, abs=3e-4)
    assert fit.report["device"] == device and fit.report["dtype"] == info["dtype"]
    assert fit.report["validation"]["target_met"]
    times = np.linspace(.041, .947, 19)
    mean, variance = solver.moments(fit, times, quadrature_order=7)
    true_mean = 1. + .27*times
    true_variance = (2*np.sqrt(2)/np.pi*.18*np.sin(np.pi*times/2))**2
    np.testing.assert_allclose(mean[:, 0], true_mean, atol=3e-4)
    np.testing.assert_allclose(variance[:, 0], true_variance, rtol=.002)


def test_weighted_variance_only_is_stable_with_a_large_mean_and_has_the_correct_gradient():
    points, weights = [[-1.], [0.], [2.]], [2., 3., 1.]
    solver = sde_solver(
        (0., 1.), (0, 0), ((.2,), (0.,)), initial=(1, 2), fields=("u", "v"), modes=1,
        parameters={"scale": (0., 2.)},
        moments=({"field": "v", "times": [.2, .7], "variance": [1., 1.], "parameters": {"scale": 1.3},
                  "noise_rule": {"points": points, "weights": weights}},),
    )
    model = MLP((3, 2), parameters=(np.array([[0., 0.], [0., 0.], [2., 3.]]), np.array([1e8, 1e8])))
    data, = solver.problem.conditions
    np.testing.assert_allclose(data.locations[:, 1], 1.3)
    trainer = Trainer(model, [Term(data.locations, data.residual, data.weight)])
    loss, (weight_grad, bias_grad) = trainer.loss_and_gradient()
    assert loss == pytest.approx(10.*(9. - 1.)**2)
    np.testing.assert_allclose(weight_grad, [[0., 0.], [0., 0.], [0., 960.]], atol=1e-10)
    np.testing.assert_allclose(bias_grad, [0., 0.], atol=1e-10)
    mean, variance = solver.moments(model, [.33, .81], points, weights=weights, parameters={"scale": 1.3})
    np.testing.assert_allclose(mean, np.full((2, 2), 1e8))
    np.testing.assert_allclose(variance, [[4., 9.], [4., 9.]])


def test_stochastic_moments_use_the_same_json_cli_tool_and_checkpoints(tmp_path):
    problem = example("stochastic-moments")
    request = {"problem": problem, "points": [{"t": .34, "w0_0": -.4}, {"t": .77, "w0_0": .8}]}
    Draft202012Validator(problem_schema()).validate(problem)
    Draft202012Validator(fit_predict_schema()).validate(request)
    assert validate_problem(problem)["sample_counts"]["conditions"]["unlabeled-moments"] == {
        "train": 60, "validation": 60}
    result = subprocess.run([sys.executable, "-m", "nexde", "fit-predict", "-"], input=json.dumps(request),
                            text=True, capture_output=True, check=True, timeout=45)
    actual = json.loads(result.stdout)
    expected = fit_and_predict(**request)
    assert actual["values"] == expected["values"]
    assert actual["report"]["validation"]["fixed_conditions"] == ["unlabeled-moments"]

    solver = SDESolver(problem)
    checkpoint = tmp_path/"moments.npz"
    solver.fit(4, optimizer="adam").save(checkpoint)
    continued = solver.fit(6, optimizer="adam", resume=checkpoint)
    direct = solver.fit(10, optimizer="adam")
    np.testing.assert_array_equal(continued([[.31, .1], [.52, -.5]]), direct([[.31, .1], [.52, -.5]]))
    repeats = solver.fit(4, optimizer="adam", seeds=[7, 13], executor="serial")
    repeat_mean, repeat_variance = solver.moments(repeats, [.23, .71])
    assert repeat_mean.shape == repeat_variance.shape == (2, 2, 1)
    assert np.all(repeat_variance >= 0.)


@pytest.mark.parametrize(("override", "message"), [
    ({"times": [.1, 1.1]}, "outside the SDE time interval"),
    ({"mean": [1.]}, "needs 2 values"),
    ({"field": "v"}, "declared field"),
    ({"variance": [.01, -.001]}, "nonnegative"),
    ({"quadrature_order": 101}, "at most 100"),
    ({"quadrature_order": 14}, "noise nodes exceed noise_limit"),
    ({"noise_rule": {"points": [[0.]], "weights": [1.]}}, "distinct nodes"),
    ({"noise_rule": {"points": [[-1.], [1.]], "weights": [0., 0.]}}, "positive total mass"),
    ({"noise_rule": {"points": [[-1.], [1.]], "weights": [1., 1.]}, "quadrature_order": 3}, "noise_rule or"),
])
def test_moment_observations_reject_malformed_inputs(override, message):
    problem = example("stochastic-moments")
    problem["sde"]["moments"] = [{"times": [.2, .4], "mean": [1., 1.], "variance": [.01, .01], **override}]
    with pytest.raises(ValueError, match=message):
        validate_problem(problem)


def test_mean_only_and_high_dimensional_explicit_rule():
    kwargs = {"time_bounds": (0., 1.), "drift": 0., "diffusion": .2, "initial": 1., "modes": 6}
    record = {"times": [.2, .7], "mean": [1., 1.]}
    with pytest.raises(ValueError, match="exceeds 4096 nodes"):
        sde_solver(**kwargs, moments=(record,))
    points = [[0.]*6]
    solver = sde_solver(**kwargs, moments=({**record, "noise_rule": {"points": points, "weights": [1.]}},))
    assert solver.describe()["sample_counts"]["conditions"]["moment_1"]["train"] == 2
    with pytest.raises(ValueError, match="requires variance observations"):
        sde_solver(**kwargs, moments=({**record, "variance_weight": 2., "noise_rule": {
            "points": points, "weights": [1.]}},))
