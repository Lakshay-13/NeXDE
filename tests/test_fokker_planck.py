"""Check derived conservation residuals and the public probability-density fit."""

import json
import subprocess
import sys

from jsonschema import Draft202012Validator
import numpy as np
import pytest

from nexde import (MLP, capabilities, device_info, example, fit_and_predict, fit_predict_schema, fokker_planck_solver,
                   problem_schema, residual_values, solve, validate_problem)


def _reference(x, t):
    return (1 + .35*np.exp(-.12*np.pi**2*t)*np.cos(np.pi*x))/2


@pytest.mark.parametrize("device", ("cpu", "cpu-xla", "metal", "mps", "cuda", "cuda-mlx", "cuda-xla"))
def test_public_density_fit_preserves_initial_shape_mass_and_flux(device):
    info = device_info(device)
    if not info["available"]:
        pytest.skip(f"{device} is unavailable")
    fit = solve(example("fokker-planck"), device=device)
    assert fit.report["device"] == device and fit.report["dtype"] == info["dtype"]
    assert fit.report["validation"]["target_met"]
    sample = np.random.default_rng(377).uniform((-1., 0.), (1., 1.), (61, 2))
    np.testing.assert_allclose(fit.predict(sample)[:, 0], _reference(*sample.T), atol=.00025)
    xs = np.linspace(-.95, .93, 17)
    np.testing.assert_allclose(fit.predict(np.column_stack((xs, np.zeros_like(xs))))[:, 0],
                               _reference(xs, 0), atol=1e-7)
    nodes, weights = np.polynomial.legendre.leggauss(23)
    for time in (.13, .48, .84):
        prediction = fit.predict(np.column_stack((nodes, np.full_like(nodes, time))))[:, 0]
        assert np.dot(prediction, weights) == pytest.approx(1, abs=4e-6)
    assert set(fit.report["validation"]["condition_rms"]) == {"reflecting-x-low", "reflecting-x-high"}
    assert max(r[0] for r in fit.report["validation"]["condition_rms"].values()) < 1e-6


@pytest.mark.parametrize("calculus,constant,linear", (("ito", 1, 3), ("stratonovich", .5, 2)))
def test_state_dependent_diffusion_has_the_correct_drift_correction(calculus, constant, linear):
    definition = fokker_planck_solver(
        {"s": (0., 1.), "x": (0., 1.)}, 0., lambda v: v["x"], initial=1, time="s",
        calculus=calculus, reflecting=False, features="x",
    ).problem
    model = MLP((1, 1), parameters=(np.ones((1, 1)), np.zeros(1)), feature_map=definition.feature_map,
                hard_constraints=definition.hard_constraints)
    points = np.array([[.12, .18], [.21, .47], [.41, .67]])
    s, x = points.T
    values, = residual_values(model, points, definition.equations)
    np.testing.assert_allclose(values, x - constant - linear*s*x, atol=1e-12)


def test_correlated_drivers_keep_mixed_derivatives_and_signed_curved_flux():
    density = fokker_planck_solver(
        {"t": (0., 1.), "x": (-1., 1.), "y": (-1., 1.)},
        ("x", "-y"), ((1., 0.), ("correlation", .5)), initial=1., features="x*y",
        coefficients={"correlation": .4}, geometry={"type": "ball", "center": [0, 0], "radius": 1},
    ).problem
    model = MLP((1, 1), parameters=(np.ones((1, 1)), np.zeros(1)), feature_map=density.feature_map,
                coefficients=dict(density.coefficients), hard_constraints=density.hard_constraints)
    points = np.array([[.31, .1, .35], [.7, -.45, .22], [.59, .36, -.24]])
    t, x, y = points.T
    values, = residual_values(model, points, density.equations)
    np.testing.assert_allclose(values, x*y - .4*t, atol=1e-12)
    condition, = density.conditions
    boundary, normals = density.geometry.boundary(31, np.random.default_rng(91))
    t, x, y = boundary.T
    density_values = 1 + t*x*y
    fx = x*density_values - .5*t*(y+.4*x)
    fy = -y*density_values - .5*t*(.4*y+.41*x)
    flux, = residual_values(model, boundary, condition.residual, normals=normals)
    np.testing.assert_allclose(normals[:, 0], 0)
    np.testing.assert_allclose(flux, normals[:, 1]*fx+normals[:, 2]*fy, atol=1e-12)


def test_density_json_schema_and_cli_predict_with_named_columns():
    problem = example("fokker-planck")
    request = {"problem": problem, "points": [{"x": -.25, "t": .26}, {"t": .71, "x": .4}]}
    Draft202012Validator(problem_schema()).validate(problem)
    Draft202012Validator(fit_predict_schema()).validate(request)
    assert "fokker_planck_solver" in capabilities()["python_builders"]
    response = fit_and_predict(**request)
    cli = subprocess.run([sys.executable, "-m", "nexde", "fit-predict", "-"],
                         input=json.dumps(request), text=True, capture_output=True, timeout=30, check=True)
    cli = json.loads(cli.stdout)
    np.testing.assert_array_equal(response["values"], cli["values"])
    np.testing.assert_allclose(np.ravel(cli["values"]), _reference(np.array([-.25, .4]), np.array([.26, .71])),
                               atol=.00025)


def test_density_fit_can_resume_exactly(tmp_path):
    problem = example("fokker-planck")
    problem["training"]["optimizer"] = "adam"
    checkpoint = tmp_path/"density.npz"
    solve(problem, steps=4).save(checkpoint)
    resumed = solve(problem, steps=4, resume=checkpoint)
    full = solve(problem, steps=8)
    points = [[-.59, 0.], [.17, .29], [.61, .94]]
    assert resumed.trainer.iteration == full.trainer.iteration == 8
    np.testing.assert_array_equal(resumed(points), full(points))
    assert resumed.report["validation"]["condition_rms"] == full.report["validation"]["condition_rms"]


@pytest.mark.parametrize("changes,message", (
    ({"initial": "x+t"}, "only on space"),
    ({"diffusion": [[1.], [1., 2.]]}, "rectangular"),
    ({"time": "missing"}, "one time coordinate"),
    ({"reflecting": False}, "require reflecting=True"),
))
def test_invalid_density_dynamics_are_rejected(changes, message):
    problem = example("fokker-planck")
    problem["fokker_planck"].update(changes)
    with pytest.raises(ValueError, match=message):
        validate_problem(problem)
