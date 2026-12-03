"""Exercise adaptive weighted residuals through public solver and tool entry points."""

import math

from jsonschema import Draft202012Validator
import numpy as np
import pytest

from nexde import (AdaptiveQuadrature, device_info, example, field, fit_and_predict, fit_predict_schema,
                   problem_schema, select, solve, validate_problem)


@pytest.mark.parametrize("device", ("cpu", "cpu-xla", "metal", "mps", "cuda", "cuda-mlx", "cuda-xla"))
def test_cubature_finds_localized_field_on_each_available_device(device):
    if not device_info(device)["available"]:
        pytest.skip(f"{device} unavailable")
    fit = solve(example("cubature"), device=device)
    assert fit.report["device"] == device
    assert fit.report["validation"]["target_met"]
    term = fit.trainer.terms[0]
    result = fit.report["adaptation"]["quadrature"]["last_refresh"]["regions"]["residual"]
    assert result["target_met"] and result["cells"] > 1
    assert result["points"] == len(term.points) <= 1400
    assert sum(term.sample_weights) == pytest.approx(1.)
    # Integral of the squared projection error. This uses a different rule
    # and a grid not used in training or by the error estimator.
    coords, weights = np.polynomial.legendre.leggauss(45)
    points = np.stack(np.meshgrid(*[(coords + 1)/2]*2, indexing="ij"), axis=-1).reshape(-1, 2)
    gaussian = np.exp(-150*np.square(points - [.31, .68]).sum(axis=1))
    residual = fit.predict(points)[:, 0] - gaussian
    reference = float((np.outer(weights, weights).ravel()/4) @ (residual*residual))
    assert result["mean_squared_residual"][0] == pytest.approx(reference, rel=.001)
    assert fit.report["final_training_loss"] == pytest.approx(reference, rel=.001)


def test_cubature_checkpoint_preserves_weights_partition_and_last_report(tmp_path):
    case = example("cubature")
    full = solve(case)
    part = solve(case, steps=25)
    save = tmp_path/"quadrature.npz"
    part.save(save)
    resumed = solve(case, resume=save, steps=25)
    points = np.random.default_rng(927).uniform(size=(27, 2))
    np.testing.assert_array_equal(full.predict(points), resumed.predict(points))
    np.testing.assert_array_equal(full.trainer.terms[0].points, resumed.trainer.terms[0].points)
    np.testing.assert_array_equal(full.trainer.terms[0].sample_weights, resumed.trainer.terms[0].sample_weights)
    assert resumed.report["adaptation"]["quadrature"] == full.report["adaptation"]["quadrature"]
    after = solve(case, resume=save, steps=1)
    assert after.report["adaptation"]["quadrature"]["last_refresh"]["iteration"] == 20
    with np.load(save, allow_pickle=False) as archive:
        payload = dict(archive)
    payload["sample_weights_0"][0] *= 2
    corrupt = tmp_path/"corrupt-weights.npz"
    np.savez(corrupt, **payload)
    with pytest.raises(ValueError, match="checkpoint objective differs"):
        solve(case, resume=corrupt, steps=1)


def test_cubature_initial_partition_detects_peak_between_parent_nodes():
    center, rate = .37, 850.
    scale = math.sqrt(rate)
    area = .5*math.sqrt(math.pi/rate)*(math.erf(scale*(1-center)) + math.erf(scale*center))
    moment = center*area + (math.exp(-rate*center**2) - math.exp(-rate*(1-center)**2))/(2*rate)
    slope = 12*(moment - .5*area)
    case = {"version": 1, "coordinates": {"x": [0, 1]}, "equations": "u-exp(-850*(x-.37)**2)",
            "reference": f"{area}+({slope})*(x-.5)",
            "train_generator": {"type": "gauss_legendre", "shape": [5]},
            "training": {"hidden": [], "optimizer": "lbfgs", "steps": 50, "adaptive_every": 10,
                         "adaptive_quadrature": {"max_points": 300}, "accuracy_target": .008}}
    Draft202012Validator(problem_schema()).validate(case)
    points = np.random.default_rng(1119).uniform(size=(179, 1))
    expected = area + slope*(points-.5)
    result = fit_and_predict(case, points)
    quad = result["report"]["adaptation"]["quadrature"]["last_refresh"]["regions"]["residual"]
    assert quad["initial_cells"] == 4 and quad["cells"] > 4 and quad["target_met"]
    assert np.linalg.norm(np.array(result["values"])-expected) / np.linalg.norm(expected) < .008
    legacy = solve(case, adaptive_quadrature=AdaptiveQuadrature(max_points=300, min_cells=1))
    assert not legacy.report["validation"]["target_met"]


def test_cubature_budget_exhaustion_is_reported_and_json_schemas_agree():
    case = example("cubature")
    Draft202012Validator(problem_schema()).validate(case)
    config = case["training"]["adaptive_quadrature"]
    config.update(max_points=25, rtol=0., atol=1e-15)
    request = {"problem": case, "points": [{"x": .23, "y": .64}]}
    Draft202012Validator(fit_predict_schema()).validate(request)
    assert validate_problem(case)["adaptive_quadrature"]["max_points"] == 25
    answer = fit_and_predict(**request)
    region = answer["report"]["adaptation"]["quadrature"]["last_refresh"]["regions"]["residual"]
    assert region["points"] == 25 and region["cells"] == 1
    assert region["target_met"] is False and math.isfinite(region["estimated_absolute_error"][0])
    case["training"].pop("adaptive_every")
    assert not Draft202012Validator(problem_schema()).is_valid(case)
    with pytest.raises(ValueError, match="requires adaptive_every"):
        validate_problem(case)


def test_adaptive_quadrature_validates_geometry_budget_loss_and_pointwise_equations():
    case = example("cubature")
    with pytest.raises(ValueError, match="adaptive quadrature requires a box"):
        validate_problem({**case, "geometry": {"type": "ellipsoid", "center": [.5, .5], "radii": [.5, .5]}})
    with pytest.raises(ValueError, match="at least 25 points"):
        solve(case, adaptive_quadrature=AdaptiveQuadrature(max_points=20))
    with pytest.raises(ValueError, match="at least 50 points"):
        solve(case, adaptive_quadrature=AdaptiveQuadrature(max_points=25, min_cells=2))
    with pytest.raises(ValueError, match="an mse equation loss"):
        solve(case, loss="huber")
    with pytest.raises(ValueError, match="pointwise equations"):
        validate_problem({**case, "equations": select(field(), 0, 2)})
    with pytest.raises(ValueError, match="scalar constants"):
        validate_problem({**case, "equations": field() - [2., 1.]})
