"""Check joint readout and physical coefficient refinement."""

import json
import math
from copy import deepcopy
from pathlib import Path
import runpy

import numpy as np
import pytest
from jsonschema import Draft202012Validator

from nexde import (HardConstraint, MLP, Term, Trainer, capabilities, coefficient, coordinate,
                   device_info, example, field, left, linear, operation, quadrature, right, select, solve, volterra)
from nexde.cli import main
from nexde.tooling import fit_and_predict, fit_predict_schema


@pytest.mark.parametrize("device", ("cpu", "cpu-xla", "metal", "mps", "cuda", "cuda-mlx", "cuda-xla"))
def test_readout_fits_coupled_inverse_fields(device):
    info = device_info(device)
    if not info["available"]:
        pytest.skip(info["message"])
    result = solve(example("inverse-field"), optimizer="readout", steps=12, device=device)
    x = np.linspace(.047, .971, 41)[:, None]
    expected = np.concatenate((x + x*x, 1 + 2*x), axis=1)
    assert result.report["device"] == device
    assert result.report["validation"]["target_met"] is True
    assert result.model.coefficients["slope"] == pytest.approx(2., abs=2e-5)
    np.testing.assert_allclose(result(x), expected, atol=3e-5, rtol=3e-5)


def test_readout_linearizes_weighted_residuals_with_nonlinear_coefficients():
    points = np.linspace(.07, .94, 23)[:, None]
    u = field()
    rate_square = coefficient("rate") * coefficient("rate")
    terms = (Term(points, u.d(0) + field().d(0) - 2*rate_square),
             Term(points, u - (1 + 2.25*points[:, 0]), weight=3.,
                  sample_weights=np.arange(1., 24.)))
    model = MLP((1, 1), coefficients={"rate": .8}, seed=7)
    trainer = Trainer(model, terms, optimizer="readout")
    probe = trainer._readout
    probe._prepare(model.parameters)
    parameters = np.concatenate([array.reshape(-1) for array in model._state()])
    residual, jacobian = probe._residual_system(parameters, True)
    loss, native = trainer.loss_and_gradient()
    assert residual @ residual == pytest.approx(loss)
    np.testing.assert_allclose(2*jacobian.T @ residual, np.concatenate([a.ravel() for a in native]),
                               atol=2e-13, rtol=2e-13)
    trainer.fit(12)
    assert trainer._readout._scaled_jacobian is None
    assert trainer.loss() < 1e-18
    assert model.coefficients["rate"] == pytest.approx(1.5, abs=1e-9)
    np.testing.assert_allclose(model.predict(points), 1 + 2.25*points, atol=1e-9)


def test_readout_linearizes_mapped_residual_rows_with_hard_constraints():
    points = np.linspace(.04, .91, 8)[:, None]
    x, u, v = coordinate(0), field(), field(1)
    model = MLP((1, 2), seed=5, coefficients={"rate": .8},
                hard_constraints=(HardConstraint(0, 1 - x, x*(1 - x)),))
    squared = operation("square", lambda xp, arg: arg**2, lambda xp, index, args, result: 2*args[0], v)
    a = quadrature(left(u.d(0)*squared + coefficient("rate")*u), [[1., -.3], [.1, 1.7]])
    b = select(linear(right(u + v), [[1., 1., -1., .5]]) + left(x), 1, 3)
    terms = (Term(points, a - b, paired=True, sample_weights=[1., 4.], weight=2.),)
    trainer = Trainer(model, terms, optimizer="readout")
    probe = trainer._readout
    probe._prepare(model.parameters)
    parameters = np.concatenate([array.reshape(-1) for array in model._state()])
    residual, jacobian = probe._residual_system(parameters, True)
    epsilon = 1e-5 * np.eye(len(parameters))
    centered = [(probe._residual_system(parameters + delta, False)[0]
                 - probe._residual_system(parameters - delta, False)[0]) / 2e-5 for delta in epsilon]
    np.testing.assert_allclose(jacobian, np.column_stack(centered), atol=2e-10, rtol=2e-10)
    loss, native = trainer.loss_and_gradient()
    assert residual @ residual == pytest.approx(loss)
    np.testing.assert_allclose(2*jacobian.T @ residual, np.concatenate([a.ravel() for a in native]),
                               atol=2e-13, rtol=2e-13)


def test_readout_reuses_affine_columns_until_hidden_weights_change():
    points = np.linspace(.04, .96, 32)[:, None]
    terms = (Term(points, field() - np.cos(6*points[:, 0])),)
    model = MLP((1, 4, 1), seed=13)
    trainer = Trainer(model, terms, optimizer="readout")
    trainer.fit(1)
    original = trainer._readout._scaled_jacobian
    assert original is not None
    trainer.fit(2)
    assert trainer._readout._scaled_jacobian is original

    hidden, *_ = model.host_parameters()
    Trainer(model, terms, optimizer="adam").fit(1)
    assert not np.array_equal(model.host_parameters()[0], hidden)
    trainer.fit(1)
    replaced = trainer._readout._scaled_jacobian
    assert replaced is not original
    assert not np.array_equal(replaced[0], original[0])


@pytest.mark.parametrize("device", ("cpu", "cpu-xla", "metal", "mps", "cuda", "cuda-mlx", "cuda-xla"))
def test_readout_fits_weak_integral_and_fractional_equations(device):
    info = device_info(device)
    if not info["available"]:
        pytest.skip(info["message"])
    examples = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples" / "nonlocal_equations.py"))
    errors = examples["fit_examples"](device, optimizer="readout")
    for name, value in errors.items():
        assert value < (.012 if name == "fractional_laplacian" else 1e-5), (name, value)
    inverse = examples["fit_inverse_order"](device, optimizer="readout")
    assert inverse["order"] == pytest.approx(1.5, abs=.02)
    assert inverse["field_relative_l2"] < .015
    assert inverse["residual_rms"] < .06


def test_readout_resume_with_volterra_residual(tmp_path):
    points = np.linspace(.03, .96, 14)[:, None]
    u, x = field(), coordinate(0)
    grid = volterra(points, axis=0, lower=0)
    terms = (Term(grid.points, grid.local(u) + grid.integral(u) - grid.local(x + x*x/2)),)

    def trainer():
        return Trainer(MLP((1, 1), seed=19), terms, optimizer="readout")

    first = trainer()
    first.fit(1)
    assert first._readout._scaled_jacobian is not None
    path = tmp_path / "volterra.npz"
    first.save(path)
    resumed = Trainer.load(path, terms)
    resumed.fit(4)
    direct = trainer()
    direct.fit(5)
    assert resumed.iteration == direct.iteration
    np.testing.assert_array_equal(resumed.model.predict(points), direct.model.predict(points))
    testing = np.linspace(.02, .95, 11)[:, None]
    np.testing.assert_allclose(resumed.model.predict(testing), testing, atol=1e-8)


def test_readout_resume_preserves_damping_and_accepted_step_count(tmp_path):
    problem = example("inverse-field")
    first = solve(problem, optimizer="readout", steps=2)
    checkpoint = tmp_path / "refinement.npz"
    first.save(checkpoint)
    resumed = solve(problem, optimizer="readout", steps=9, resume=checkpoint)
    direct = solve(problem, optimizer="readout", steps=11)
    assert resumed.report["iterations"] == 11
    assert resumed.report["readout"] == direct.report["readout"]
    assert resumed.model.coefficients == direct.model.coefficients
    for actual, expected in zip(resumed.model.host_parameters(), direct.model.host_parameters(), strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_rejected_readout_step_leaves_the_model_unchanged():
    points = np.linspace(.05, .95, 15)[:, None]
    model = MLP((1, 3, 1), coefficients={"k": .2}, seed=51)
    trainer = Trainer(model, (Term(points, field() - coefficient("k") - 1),
                             Term(points, coefficient("k") - 2)), optimizer="readout", lr=1e8)
    saved = tuple(np.array(p, copy=True) for p in model._state())
    original_damping = trainer._readout.damping
    trainer.step()
    assert trainer._readout.accepted == 0
    assert trainer._readout.damping > original_damping
    for actual, expected in zip(model._state(), saved, strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_readout_handles_rank_deficient_features_and_keeps_hidden_scales():
    points = np.linspace(.06, .93, 19)[:, None]
    expected = 1 + 3*np.tanh(1.2*(.5*points[:, 0] + .2))
    parameters = (np.array([[.5, .5]]), np.array([.2, .2]), np.zeros((2, 1)), np.zeros(1), np.array([1.2]))
    model = MLP((1, 2, 1), parameters=parameters, adaptive_activation="shared")
    trainer = Trainer(model, (Term(points, field()-expected),), optimizer="readout")
    trainer.fit(8)
    np.testing.assert_allclose(model.predict(points)[:, 0], expected, atol=1e-10)
    hidden_weights, hidden_bias, _, _, scales = model.host_parameters()
    np.testing.assert_array_equal(hidden_weights, parameters[0])
    np.testing.assert_array_equal(hidden_bias, parameters[1])
    np.testing.assert_array_equal(scales, parameters[-1])


def test_readout_is_available_in_json_and_cli(tmp_path, capsys):
    problem = example("inverse")
    problem["training"].update(optimizer="readout", lr=1, steps=8, adaptive_every=2)
    request = {"problem": problem, "points": [{"x": .2}, {"x": .8}]}
    schema = Draft202012Validator(fit_predict_schema())
    schema.validate(request)
    assert "readout" in capabilities()["optimizers"]
    result = fit_and_predict(**request)
    np.testing.assert_allclose(result["values"], [[.4], [1.6]], atol=1e-8)
    assert result["report"]["readout"]["accepted_steps"] > 0
    assert result["report"]["adaptation"]["resampling"]
    path = tmp_path / "inverse.json"
    path.write_text(json.dumps(problem))
    assert main(["solve", str(path), "--optimizer", "readout"]) == 0
    assert json.loads(capsys.readouterr().out)["optimizer"] == "readout"
    problem["training"]["loss"] = "mae"
    assert not schema.is_valid(request)
    with pytest.raises(ValueError, match="requires MSE"):
        solve(problem)
    with pytest.raises(ValueError, match="requires MSE"):
        Trainer(MLP((1, 1)), (Term([[0]], field(), loss="mae"),), optimizer="readout")


def test_readout_rebuilds_weighted_objective_and_resumes(tmp_path):
    one_dimensional = {
        "version": 1, "coordinates": {"x": [0, 1]}, "features": ["0"], "equations": "u",
        "conditions": [{"name": "left", "at": {"x": "low"}, "residual": "u-2"}],
        "training": {"hidden": [], "optimizer": "readout", "adaptive_every": 1, "adaptive_weights": "gradient",
                     "adaptive_sampling": False, "steps": 2, "interior": 13, "validation": 17, "seed": 281},
    }
    first = solve(one_dimensional, steps=1)
    weight = first.report["adaptation"]["final_weights"]["left"]
    assert weight > 1.05 and first.report["readout"]["accepted_steps"] == 1
    checkpoint = tmp_path/"readout-weighted.npz"
    first.save(checkpoint)
    second = solve(one_dimensional, steps=1, resume=checkpoint)
    full = solve(one_dimensional)
    x = [[.2], [.8]]
    # Column scaling makes this constant-field update a damped move to the weighted minimum.
    initial = first(x[:1]).item()
    minimum = 2*weight/(1+weight)
    expected = initial + (minimum-initial)/(1+1e-4)
    np.testing.assert_allclose(second(x), expected, atol=1e-12, rtol=0.)
    np.testing.assert_array_equal(second(x), full(x))
    assert second.report["adaptation"] == full.report["adaptation"]
    assert second.report["readout"] == full.report["readout"] == {"accepted_steps": 2}


@pytest.mark.parametrize("device", ("cpu", "cpu-xla", "metal", "mps", "cuda", "cuda-mlx", "cuda-xla"))
def test_readout_refines_curved_quadrature_on_the_selected_device(device):
    info = device_info(device)
    if not info["available"]:
        pytest.skip(info["message"])
    script = Path(__file__).resolve().parents[1] / "examples" / "adaptive_readout.py"
    result = runpy.run_path(str(script))["run"](device)
    assert result["device"] == device
    assert result["accepted_steps"] >= 2
    assert 100 < result["nodes"] <= 600


def test_readout_resumes_after_a_quadrature_refresh(tmp_path):
    problem = example("adaptive-readout")
    full = solve(problem)
    first = solve(problem, steps=1)
    checkpoint = tmp_path/"readout-quadrature.npz"
    first.save(checkpoint)
    resumed = solve(problem, steps=3, resume=checkpoint)
    points = [[.8, .1], [-.25, -.7], [.2, .65]]
    np.testing.assert_array_equal(full(points), resumed(points))
    np.testing.assert_array_equal(full.trainer.terms[0].points, resumed.trainer.terms[0].points)
    np.testing.assert_array_equal(full.trainer.terms[0].sample_weights, resumed.trainer.terms[0].sample_weights)
    assert full.report["readout"] == resumed.report["readout"]
    expected, actual = (deepcopy(fit.report["adaptation"]) for fit in (full, resumed))
    expected_region, actual_region = (
        report["quadrature"]["last_refresh"]["regions"]["residual"] for report in (expected, actual)
    )
    expected_error = expected_region.pop("estimated_absolute_error")
    actual_error = actual_region.pop("estimated_absolute_error")
    assert expected == actual
    assert actual_region["target_met"] and actual["quadrature"]["last_refresh"]["iteration"] == 4
    # The error estimate subtracts two quadrature sums. Compare it at the
    # roundoff scale of the underlying mean, where those sums are evaluated.
    roundoff = 8 * math.ulp(expected_region["mean_squared_residual"][0])
    np.testing.assert_allclose(actual_error, expected_error, atol=roundoff, rtol=0.)


def test_readout_fits_periodic_pde_from_json(tmp_path, capsys):
    problem = example("periodic")
    problem["features"] = ["cos(2*pi*x)", "sin(2*pi*x)"]
    problem["training"].update(optimizer="readout", steps=8, hidden=[])
    points = [{"x": .23}, {"x": .64}]
    request = {"problem": problem, "points": points}
    Draft202012Validator(fit_predict_schema()).validate(request)
    path = tmp_path / "periodic.json"
    path.write_text(json.dumps(request))
    assert main(["fit-predict", str(path)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["values"] == fit_and_predict(**request)["values"]
    assert result["report"]["validation"]["target_met"]
    np.testing.assert_allclose(result["values"], [[math.cos(2*math.pi*p["x"])] for p in points], atol=1e-8)


def test_readout_refines_stochastic_moments_from_a_warm_start(tmp_path, capsys):
    problem = example("stochastic-moments")
    warm = solve(problem, optimizer="adam", lr=.015, steps=100)
    assert warm.report["validation"]["target_met"] is False
    problem["training"].update(optimizer="readout", steps=18)
    problem["coefficients"] = warm.model.coefficients
    warm_path = tmp_path / "warm.npz"
    warm.save(warm_path)
    path = tmp_path / "moments.json"
    path.write_text(json.dumps(problem))
    assert main(["solve", str(path), "--warm-start", str(warm_path)]) == 0
    report = json.loads(capsys.readouterr().out)
    fit = solve(problem, warm_start=warm)
    coefficients = report["coefficients"]
    assert coefficients == fit.model.coefficients
    assert coefficients["mu"] == pytest.approx(.27, abs=4e-4)
    assert math.exp(coefficients["log_sigma"]) == pytest.approx(.18, abs=4e-4)
    t, w = .34, -.4
    expected = 1 + .27*t + (.36*math.sqrt(2)/math.pi)*w*math.sin(math.pi*t/2)
    assert fit([[t, w]])[0, 0] == pytest.approx(expected, abs=3e-4)
