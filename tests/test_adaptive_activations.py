import json
from pathlib import Path
import runpy
import subprocess
import sys

import numpy as np
import pytest
from jsonschema import Draft202012Validator

from nexde import (MLP, Term, Trainer, bundle_solver, capabilities, coefficient, coordinate, device_info, example,
                   field, fit_and_predict, fit_predict_schema, load_model, problem_schema, solve, validate_problem)


@pytest.mark.parametrize("mode, scales", [("shared", [.8]), ("layerwise", [.7, 1.2])])
def test_scaled_mixed_derivatives_and_pullback_against_autograd(mode, scales):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(710)
    points = rng.uniform(-.8, .8, (13, 2))
    observations = rng.uniform(-.8, .8, (9, 2))
    x, y = coordinate(0), coordinate(1)
    u, v = field(), field(1)
    terms = (Term(points, (u.d(0, 0, 1, 1) + coefficient("rate") * v, v.d(0, 1) - .4 * y)),
             Term(observations, u - .2 * x, weight=1.7))
    base = MLP((2, 6, 5, 2), seed=712).host_parameters()
    model = MLP((2, 6, 5, 2), parameters=(*base, scales), activation=("sin", "gelu"),
                adaptive_activation=mode, coefficients={"rate": .61})
    loss, gradient = Trainer(model, terms).loss_and_gradient()

    arrays = tuple(torch.tensor(item, dtype=torch.float64, requires_grad=True) for item in (*base, scales, [.61]))
    w0, b0, w1, b1, w2, b2, slopes, rate = arrays

    def network(rows):
        hidden0 = torch.sin(slopes[0] * (rows @ w0 + b0))
        hidden1 = torch.nn.functional.gelu(slopes[-1] * (hidden0 @ w1 + b1))
        return hidden1 @ w2 + b2

    inputs = torch.tensor(points, requires_grad=True)
    output = network(inputs)

    def partial(field_values, axes):
        for axis in axes:
            field_values = torch.autograd.grad(field_values.sum(), inputs, create_graph=True)[0][:, axis]
        return field_values

    mixed = partial(output[:, 0], (0, 0, 1, 1))
    second = partial(output[:, 1], (0, 1))
    probes = torch.tensor(observations)
    expected = (((mixed + rate[0] * output[:, 1]) ** 2).mean()
                + ((second - .4 * inputs[:, 1]) ** 2).mean()
                + 1.7 * ((network(probes)[:, 0] - .2 * probes[:, 0]) ** 2).mean())
    actual = model.derivatives(points, [(), (0, 0, 1, 1)])
    np.testing.assert_allclose(actual[()], output.detach(), atol=2e-13, rtol=2e-12)
    np.testing.assert_allclose(actual[0, 0, 1, 1][:, 0], mixed.detach(), atol=2e-12, rtol=2e-11)
    assert loss == pytest.approx(float(expected.detach()), rel=2e-11)
    for native, reference in zip(gradient, torch.autograd.grad(expected, arrays), strict=True):
        np.testing.assert_allclose(native, reference.detach(), atol=2e-11, rtol=5e-11)


@pytest.mark.parametrize("device", ["cpu", "cpu-xla", "metal", "mps", "cuda", "cuda-mlx", "cuda-xla"])
def test_scaled_periodic_pde_runs_through_public_solver(device):
    info = device_info(device)
    if not info["available"]:
        pytest.skip(info["message"])
    demo = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples" / "activation_system.py"))
    fit = demo["build_solver"](adaptive_activation="layerwise").fit(device=device)
    assert (fit.report["device"], fit.report["dtype"]) == (device, info["dtype"])
    assert fit.report["adaptive_activation"] == "layerwise"
    assert fit.report["validation"]["target_met"]
    assert len(fit.model.activation_scales) == 2
    assert np.max(np.abs(np.asarray(fit.model.activation_scales) - 1)) > .01
    assert np.max(demo["independent_errors"](fit)) < .03


@pytest.mark.parametrize("mode", ["shared", "layerwise"])
def test_scaled_bundle_at_unseen_initial_values_and_rates(mode):
    solver = bundle_solver(
        {"t": (0, 1)}, {"initial": (.7, 2.), "rate": (.3, 1.5)}, "D(u,t) + rate*u",
        hard_constraints={"u": {"lift": "initial", "factor": "t"}},
        reference="initial*exp(-rate*t)", train_generator="halton", adaptive_activation=mode,
        training={"hidden": [24, 24], "interior": 512, "validation": 250, "optimizer": "lbfgs",
                  "steps": 1200, "accuracy_target": .003, "seed": 712},
    )
    solution = solver.fit()
    assert solution.report["validation"]["target_met"]
    times = np.array([0., .17, .41, .78, .93])
    for initial, rate in ((1.12, .49), (1.38, .78), (1.62, 1.24)):
        exact = initial * np.exp(-rate*times)
        actual = solution.bind(initial=initial, rate=rate)(times[:, None]).ravel()
        assert actual[0] == initial
        assert np.linalg.norm(actual-exact) / np.linalg.norm(exact) < .003


def test_scaling_resumes_and_restores_learned_parameters(tmp_path):
    settings = {"optimizer": "adam", "hidden": [6, 5], "interior": 15,
                "accuracy_target": None, "adaptive_every": 2, "adaptive_weights": "gradient",
                "adaptive_sampling": False, "adaptive_activation": "shared"}
    problem = example("coupled-heat")
    first = solve(problem, steps=4, **settings)
    path = tmp_path / "scaled.npz"
    first.save(path)
    restored = load_model(path)
    assert restored.adaptive_activation == "shared"
    assert restored.activation_scales == first.model.activation_scales
    np.testing.assert_array_equal(restored.predict([[.3, .4]]), first([[.3, .4]]))
    continued = solve(problem, steps=4, resume=path, **settings)
    uninterrupted = solve(problem, steps=8, **settings)
    assert continued.report["adaptation"] == uninterrupted.report["adaptation"]
    for actual, expected in zip(continued.model.host_parameters(), uninterrupted.model.host_parameters(), strict=True):
        np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError, match="model architecture"):
        solve(problem, steps=1, resume=path, **{**settings, "adaptive_activation": "layerwise"})


def test_scaled_solver_schema_and_cli():
    problem = example("activation-system")
    problem["training"] = {**problem["training"], "adaptive_activation": "layerwise", "steps": 4,
                           "accuracy_target": None}
    request = {"problem": problem, "points": [{"x": .3, "y": -.2}]}
    Draft202012Validator(fit_predict_schema()).validate(request)
    assert validate_problem(problem)["adaptive_activation"] == "layerwise"
    assert capabilities()["adaptive_activations"] == ["shared", "layerwise"]
    expected = fit_and_predict(**request)
    actual = subprocess.run([sys.executable, "-m", "nexde", "fit-predict", "-"], input=json.dumps(request),
                            text=True, capture_output=True, timeout=30, check=True)
    result = json.loads(actual.stdout)
    assert result["report"]["activation_scales"] == list(expected["report"]["activation_scales"])
    np.testing.assert_array_equal(result["values"], expected["values"])
    demo = subprocess.run([sys.executable, "-m", "nexde", "solve", "-", "--steps", "3",
                           "--adaptive-activation", "shared"], input=json.dumps(problem),
                          text=True, capture_output=True, timeout=30, check=True)
    assert json.loads(demo.stdout)["adaptive_activation"] == "shared"

    operator = example("operator")
    operator["training"] = {**operator["training"], "hidden": [3], "adaptive_activation": "layerwise"}
    schema = Draft202012Validator(problem_schema())
    assert not schema.is_valid(operator)
    with pytest.raises(ValueError, match="requires a dense MLP"):
        solve(operator)
    no_hidden = {**problem, "training": {"hidden": [], "adaptive_activation": "shared"}}
    assert not schema.is_valid(no_hidden)
    with pytest.raises(ValueError, match="requires at least one hidden layer"):
        solve(no_hidden)
    with pytest.raises(ValueError, match="must be 'shared', 'layerwise', or None"):
        MLP((1, 3, 1), adaptive_activation="individual")
