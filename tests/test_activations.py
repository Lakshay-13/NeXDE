import json
from pathlib import Path
import runpy
import subprocess
import sys

import numpy as np
import pytest
from jsonschema import Draft202012Validator

from nexde import (FeatureMap, MLP, Term, Trainer, capabilities, coordinate, device_info, example, field,
                   fit_and_predict, fit_predict_schema, load_model, problem_schema, solve)


@pytest.mark.parametrize("name", ["sin", "sigmoid", "softplus", "silu", "swish", "gelu", "relu", "elu", "selu",
                                  "identity", "linear", "expr:sin(z) + 0.05*z**3"])
@pytest.mark.parametrize("axes", [(0,), (0, 1), (0, 0, 1, 1)])
def test_mixed_jets_and_parameter_gradients_match_autograd(name, axes):
    torch = pytest.importorskip("torch")
    functions = {"sin": torch.sin, "sigmoid": torch.sigmoid, "softplus": torch.nn.functional.softplus,
                 "silu": torch.nn.functional.silu, "swish": torch.nn.functional.silu,
                 "gelu": torch.nn.functional.gelu, "relu": torch.relu, "elu": torch.nn.functional.elu,
                 "selu": torch.nn.functional.selu, "identity": lambda value: value, "linear": lambda value: value,
                 "expr:sin(z) + 0.05*z**3": lambda value: torch.sin(value) + 0.05*value**3}
    points = np.random.default_rng(604).uniform(-.75, .75, (11, 2))
    x, y, u = coordinate(0), coordinate(1), field()
    model = MLP((2, 4, 3, 1), activation=(name, "tanh"), seed=602,
                feature_map=FeatureMap(2, (x+.25*x*y, y-.2*x*x)))
    secondary_axes = (1,) if len(axes) == 1 else (1, 1)
    terms = (Term(points, (u.d(*axes) - .31*y, .5*u.d(*secondary_axes) + u - x)),)
    value, gradient = Trainer(model, terms).loss_and_gradient()

    inputs = torch.tensor(points, requires_grad=True)
    tx, ty = inputs.T
    parameters = [torch.tensor(item, requires_grad=True) for item in model.host_parameters()]
    features = torch.stack((tx+.25*tx*ty, ty-.2*tx*tx), dim=1)
    hidden = functions[name](features @ parameters[0] + parameters[1])
    hidden = torch.tanh(hidden @ parameters[2] + parameters[3])
    output = (hidden @ parameters[4] + parameters[5])[:, 0]

    def diff(axes):
        result = output
        for axis in axes:
            result = torch.autograd.grad(result.sum(), inputs, create_graph=True)[0][:, axis]
        return result

    requested = [(), axes, secondary_axes]
    if len(axes) == 4:
        requested.extend([(0, 1), (0, 1, 1)])
    derivatives = model.derivatives(points, requested)
    for partial, result in derivatives.items():
        np.testing.assert_allclose(result[:, 0], diff(partial).detach(), rtol=2e-11, atol=3e-12)
    expected = torch.mean((diff(axes) - .31*ty)**2 + (.5*diff(secondary_axes) + output - tx)**2)
    assert value == pytest.approx(expected.detach().item(), rel=2e-11, abs=3e-13)
    for actual, control in zip(gradient, torch.autograd.grad(expected, parameters)):
        np.testing.assert_allclose(actual, control.detach(), rtol=5e-11, atol=2e-11)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_native_activation_stencil_matches_numpy_fallback(dtype, monkeypatch):
    from nexde import jets

    native = jets._CPU_ACTIVATION_STENCIL
    if native is None:
        pytest.skip("optional CPU activation extension unavailable")
    calls = []

    def record(stack, planes, adjoint, result, first_count, pairs):
        calls.append((adjoint is not None, pairs))
        return native(stack, planes, adjoint, result, first_count, pairs)

    monkeypatch.setattr(jets, "_CPU_ACTIVATION_STENCIL", record)
    points = np.random.default_rng(704).normal(size=(13, 3)).astype(dtype)
    u = field()
    model = MLP((3, 6, 5, 1), activation=("sin", "gelu"), dtype=dtype, seed=702)
    trainer = Trainer(model, [Term(points, (u.d(0, 2) + u.d(1), u.d(1, 1) - u))])
    actual_loss, actual_gradients = trainer.loss_and_gradient()
    expected_pairs = ((1, 3), (2, 2))
    assert calls.count((False, expected_pairs)) == calls.count((True, expected_pairs)) == 2

    monkeypatch.setattr(jets, "_CPU_ACTIVATION_STENCIL", None)
    expected_loss, expected_gradients = trainer.loss_and_gradient()
    assert actual_loss == pytest.approx(expected_loss, rel=1e-6 if dtype == "float32" else 1e-13)
    for actual, expected in zip(actual_gradients, expected_gradients):
        np.testing.assert_allclose(actual, expected, rtol=2e-6 if dtype == "float32" else 2e-13,
                                   atol=1e-8 if dtype == "float32" else 1e-15)


@pytest.mark.parametrize("device", ["cpu", "cpu-xla", "metal", "mps", "cuda", "cuda-mlx", "cuda-xla"])
def test_periodic_system_public_solver_on_available_devices(device):
    info = device_info(device)
    if not info["available"]:
        pytest.skip(info["message"])
    tool = Path(__file__).resolve().parents[1] / "examples" / "activation_system.py"
    demo = runpy.run_path(str(tool))
    solution = demo["build_solver"]().fit(device=device)
    assert solution.report["device"] == device
    assert solution.report["dtype"] == info["dtype"]
    assert solution.report["activation"] == ("sin", "gelu")
    assert solution.report["validation"]["target_met"]
    assert np.max(demo["independent_errors"](solution)) < .03
    queries = np.array([[.3, -.2], [.7, .61]])
    np.testing.assert_allclose(solution(queries), solution(queries + [2*np.pi, 0]), atol=3e-6)
    # Check a fourth-order mixed partial against an analytic result on hardware.
    analytic = MLP((2, 1, 1), activation="sin", device=device,
                   parameters=(np.array([[2.], [-.7]]), np.array([.1]), np.array([[.8]]), np.array([0.])))
    measured = analytic.derivatives(queries, [(0, 0, 1, 1)])[(0, 0, 1, 1)][:, 0]
    exact = .8*4*.49*np.sin(queries @ [2., -.7] + .1)
    np.testing.assert_allclose(measured, exact, rtol=1e-6, atol=1e-7)


def test_activation_configuration_schema_cli_and_checkpoint(tmp_path):
    problem = example("activation-system")
    names = problem_schema()["$defs"]["activation"]["enum"]
    assert capabilities()["activations"] == names
    validator = Draft202012Validator(fit_predict_schema())
    request = {"problem": problem, "points": [{"x": .35, "y": -.2}]}
    validator.validate(request)
    response = fit_and_predict(**request)
    result = subprocess.run([sys.executable, "-m", "nexde", "fit-predict", "-"], input=json.dumps(request),
                            text=True, capture_output=True, timeout=30, check=True)
    cli = json.loads(result.stdout)
    assert cli["report"]["activation"] == ["sin", "gelu"]
    assert response["report"]["validation"]["target_met"] and cli["report"]["validation"]["target_met"]
    np.testing.assert_array_equal(response["values"], cli["values"])

    options = {"optimizer": "adam", "interior": 13, "validation": 14, "accuracy_target": None}
    initial = solve(problem, steps=3, **options)
    path = tmp_path / "mixed-activations.npz"
    initial.save(path)
    restored = load_model(path)
    assert restored.activations == ("sin", "gelu")
    np.testing.assert_array_equal(restored.predict([[.1, .3]]), initial([[.1, .3]]))
    continued = solve(problem, steps=4, resume=path, **options)
    uninterrupted = solve(problem, steps=7, **options)
    for actual, expected in zip(continued.model.host_parameters(), uninterrupted.model.host_parameters()):
        np.testing.assert_array_equal(actual, expected)
    for mode, match in [("resume", "model architecture"), ("warm_start", "warm-start architecture")]:
        with pytest.raises(ValueError, match=match):
            solve(problem, steps=1, activation="tanh", **options, **{mode: path})

    wrong = {**problem, "training": {**problem["training"], "activation": ["sin"]}}
    with pytest.raises(ValueError, match="training.activation needs one name or exactly 2 names"):
        solve(wrong)
    wrong["training"]["activation"] = ["sin", "anything"]
    assert not validator.is_valid({"problem": wrong, "points": request["points"]})
    with pytest.raises(ValueError, match="training.activation must be one of"):
        solve(wrong)


def test_shared_activation_can_be_reused_with_changed_widths():
    problem = {"coordinates": {"x": [0, 1]}, "equations": "u-x", "training": {"activation": "swish"}}
    solver = solve(problem, hidden=[3], steps=1)
    assert solver.model.activations == ("silu",)
    assert solve(example("poisson"), hidden=[], steps=1).model.activations == ()


def test_expression_activation_round_trips_and_matches_independent_field(tmp_path):
    from nexde import Problem

    problem = example("expression-activation")
    activation = problem["training"]["activation"]
    validator = Draft202012Validator(fit_predict_schema())
    x = np.linspace(.023, .989, 37)
    expected = (np.sin(x) + .05*x**3)[:, None]
    request = {"problem": problem, "points": x[:, None].tolist()}
    validator.validate(request)
    response = fit_and_predict(**request)
    assert response["report"]["activation"] == (activation,)
    assert response["report"]["validation"]["target_met"]
    np.testing.assert_allclose(response["values"], expected, rtol=8e-5, atol=8e-7)
    options = {"optimizer": "adam", "accuracy_target": None}
    initial = solve(problem, steps=3, **options)
    path = tmp_path / "expression-activation.npz"
    initial.save(path)
    assert load_model(path).activations == (activation,)
    resumed = solve(problem, resume=path, steps=4, **options)
    continuous = solve(problem, steps=7, **options)
    np.testing.assert_array_equal(resumed(x[:, None]), continuous(x[:, None]))
    with pytest.raises(ValueError, match="model architecture"):
        solve(problem, activation="expr:cos(z)", resume=path, steps=1, **options)

    for invalid in ("expr:", "expr:y + 1", "expr:z.reshape(3)", "expr:log(0)", "expr:sin(z"):
        data = {**problem, "training": {**problem["training"], "activation": invalid}}
        with pytest.raises(ValueError, match="invalid activation expression"):
            Problem.from_dict(data)


def test_expression_activation_handles_constant_slopes():
    model = MLP((1, 1, 1), activation="expr:exp(0) + 2*z", seed=18,
                parameters=(np.array([[3.]]), np.array([.1]), np.array([[.5]]), np.array([0.])))
    x = np.array([[-.7], [.2], [.9]])
    values = model.derivatives(x, [(), (0,), (0, 0, 0, 0)])
    np.testing.assert_allclose(values[()], .6 + 3*x)
    np.testing.assert_array_equal(values[(0,)], np.full_like(x, 3.))
    np.testing.assert_array_equal(values[(0, 0, 0, 0)], np.zeros_like(x))


def test_expression_activation_fullgraph_cuda_matches_eager():
    info = device_info("cuda")
    if not info["available"]:
        pytest.skip(info["message"])
    expression = "expr:sin(z) + .05*z**3"
    points = np.linspace(.01, .99, 19)[:, None]
    x, u = coordinate(0), field()
    terms = [Term(points, u.d(0, 0) + u - .3*x)]
    trainers = [Trainer(MLP((1, 4, 1), seed=601, activation=expression, device="cuda"),
                        terms, compile=compiled) for compiled in (False, True)]
    eager, compiled = trainers
    for trainer in trainers:
        trainer.fit(3)
        assert trainer.iteration == 3
    loss, gradients = compiled.loss_and_gradient()
    expected_loss, expected_gradients = eager.loss_and_gradient()
    assert loss == pytest.approx(expected_loss, rel=2e-6)
    for value, expected in zip(gradients, expected_gradients, strict=True):
        np.testing.assert_allclose(value, expected, rtol=3e-6, atol=2e-7)


@pytest.mark.parametrize("name, options, model_attr, expected", [
    ("operator", {"branch_hidden": [4, 4], "branch_activation": ["sin", "expr:tanh(z) + .1*z"]},
     "branch_activations", ("sin", "expr:tanh(z) + .1*z")),
    ("multifidelity", {"correction_hidden": [[4, 4]], "correction_activation": [["gelu", "expr:sin(z)"]]},
     "correction_activations", (("gelu", "expr:sin(z)"),)),
    ("dgm", {"gate_activation": "expr:sin(z)", "candidate_activation": "sigmoid", "output_activation": "gelu"},
     "gate_activation", "expr:sin(z)"),
])
def test_json_selects_model_specific_activations_and_restores_them(name, options, model_attr, expected, tmp_path):
    problem = example(name)
    problem[name] = {**problem[name], **options}
    Draft202012Validator(problem_schema()).validate(problem)
    fit = solve(problem, steps=2, optimizer="adam", accuracy_target=None)
    path = tmp_path / "model.npz"
    fit.save(path)
    assert getattr(fit.model, model_attr) == expected
    restored = load_model(path)
    assert getattr(restored, model_attr) == expected
    probes = [[.3] * fit.model.input_dimensions]
    np.testing.assert_array_equal(restored.predict(probes), fit(probes))
