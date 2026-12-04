"""Exercise automatic constraint reduction, consistent starts, and public DAE entry points."""

import json
from pathlib import Path
import runpy
import subprocess
import sys

from jsonschema import Draft202012Validator
import numpy as np
import pytest

from nexde import (MLP, Observation, Problem, capabilities, dae_solver, device_info, example, fit_and_predict,
                   fit_predict_schema, problem_schema, residual_values, solve, validate_problem)


def test_hidden_constraints_have_the_correct_total_derivatives():
    problem = Problem.from_dict(example("dae-index3"))
    slope = np.array([[.2, -.7, .4, -.6, .3]])
    offset = np.array([1, .2, .3, .9, .8])
    model = MLP((1, 5), parameters=(slope, offset))
    points = np.array([[.13], [.36], [.71]])
    x, y, vx, vy, lam = (points @ slope + offset).T
    actual = residual_values(model, points, problem.equations)
    expected = [.2-vx, -.7-vy, .4+lam*x, -.6+lam*y, x*x+y*y-1, 2*(x*vx+y*vy),
                2*(vx*vx+vy*vy)-2*lam*(x*x+y*y)]
    np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=0)


@pytest.mark.parametrize("device", ("cpu", "cpu-xla", "metal", "mps", "cuda", "cuda-mlx", "cuda-xla"))
def test_index_three_builder_matches_held_out_solution(device):
    info = device_info(device)
    if not info["available"]:
        pytest.skip(f"{device} is unavailable")
    workflow = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/index_reduced_dae.py"))
    solution = workflow["build_solver"]().fit(device=device)
    assert solution.report["device"] == device and solution.report["dtype"] == info["dtype"]
    assert solution.report["steps"] == solution.report["iterations"] == 400
    assert solution.report["dae"]["constraint_differentiations"] == (2,)
    assert solution.report["dae"]["index"] == 3
    assert solution.report["validation"]["target_met"]
    assert max(solution.report["validation"]["interior_rms"]) < .003
    assert max(workflow["independent_error"](solution).values()) < .002
    np.testing.assert_array_equal(solution([[0.]]), [[1., 0., 0., 1., 1.]])
    backend = solution.model.backend
    if device == "cuda-xla":
        assert backend.jax_device.platform == "gpu"
        assert all(value.devices() == {backend.jax_device} for value in solution.model.parameters)
    if device in ("cuda", "mps"):
        assert all(value.device.type == device for value in solution.model.parameters)
    if device in ("cuda-mlx", "metal"):
        assert backend.gpu_kernel == ("cuda" if device == "cuda-mlx" else "metal")


def test_mixed_index_two_system_with_two_algebraic_fields_and_a_named_time_axis():
    solver = dae_solver((2., 3.), {"q": lambda values: values["z"] + values["source"]},
                        ("q-1-(s-2)**2", "source-1"), initial={"q": 1.}, algebraic=("z", "source"),
                        coordinate="s", fields=("z", "q", "source"), features="s-2",
                        algebraic_guess={"source": .5}, training={"hidden": [], "optimizer": "lbfgs", "steps": 90})
    report = solver.describe()
    assert report["fields"] == ("z", "q", "source")
    assert report["dae"]["constraint_differentiations"] == (1, 0)
    assert report["dae"]["initial_values"] == {"z": -1., "q": 1., "source": 1.}
    s = np.array([0., .037, .171, .567, .923])
    fit = solver.fit()
    expected = np.column_stack((2*s-1, 1+s*s, np.ones_like(s)))
    np.testing.assert_allclose(fit((2+s)[:, None]), expected, atol=1e-5, rtol=0)


def test_index_one_uses_selected_algebraic_branch_and_supports_a_constant_rate():
    solver = dae_solver((0., 1.), {"q": 0}, "z*z-q", initial={"q": 4.}, algebraic=("z",),
                        algebraic_guess={"z": -1.}, max_differentiations=0,
                        training={"hidden": [], "optimizer": "lbfgs", "steps": 60})
    dae = solver.describe()["dae"]
    assert dae["index"] == 1 and dae["initial_values"]["z"] == pytest.approx(-2.)
    np.testing.assert_allclose(solver.fit()([[0.], [.37], [.91]]), [[4., -2.]]*3, atol=1e-5, rtol=0)


def test_inverse_dae_recomputes_consistency_in_training():
    solver = dae_solver((0., 1.), {"q": "rate*z"}, "q-rate-t", initial={"q": 2.}, algebraic=("z",),
                        coefficients={"rate": 1.},
                        observations=[Observation(points=[[.21], [.79]], values={"z": [.5, .5]})],
                        training={"optimizer": "lbfgs", "hidden": [], "steps": 120})
    report = solver.describe()
    assert report["dae"]["estimated_algebraic_initial"]
    assert report["dae"]["hard_initial_fields"] == ("q",)
    assert report["dae"]["initial_values"]["z"] == pytest.approx(1.)
    fit = solver.fit()
    assert fit.report["coefficients"]["rate"] == pytest.approx(2., abs=1e-5)
    assert max(fit.report["validation"]["condition_rms"]["dae-initial-consistency"]) < 1e-5
    np.testing.assert_allclose(fit([[0.], [.37], [.91]]), [[2., .5], [2.37, .5], [2.91, .5]], atol=1e-5, rtol=0)


def test_dae_tools_use_packaged_schema_and_named_predictions():
    problem = example("dae-index3")
    points = [{"t": .14}, {"t": .62}]
    request = {"problem": problem, "points": points}
    Draft202012Validator(problem_schema()).validate(problem)
    Draft202012Validator(fit_predict_schema()).validate(request)
    assert capabilities()["dae"]["example"] == "dae-index3"
    result = fit_and_predict(**request)
    cli = subprocess.run([sys.executable, "-m", "nexde", "fit-predict", "-"], input=json.dumps(request),
                         text=True, capture_output=True, timeout=30, check=True)
    response = json.loads(cli.stdout)
    assert response["report"]["dae"]["constraint_differentiations"] == [2]
    np.testing.assert_array_equal(result["values"], response["values"])
    t = np.array([point["t"] for point in points])
    expected = np.column_stack((np.cos(t), np.sin(t), -np.sin(t), np.cos(t), np.ones_like(t)))
    np.testing.assert_allclose(response["values"], expected, atol=.002, rtol=0)


def test_dae_resume_counts_and_predictions_match_uninterrupted_fit(tmp_path):
    problem = example("dae-index3")
    problem["training"]["optimizer"] = "adam"
    checkpoint = tmp_path/"dae.npz"
    solve(problem, steps=17).save(checkpoint)
    resumed = solve(problem, steps=14, resume=checkpoint)
    reference = solve(problem, steps=31)
    assert resumed.report["steps"] == 14 and resumed.report["iterations"] == 31
    np.testing.assert_array_equal(resumed([[.03], [.23], [.73]]), reference([[.03], [.23], [.73]]))
    assert resumed.report["final_training_loss"] == reference.report["final_training_loss"]


@pytest.mark.parametrize("update,message", (
    ({"initial": {"x": 1.1, "y": 0, "vx": 0, "vy": 1}}, "derivative order 0"),
    ({"initial": {"x": 1, "y": 0, "vx": .1, "vy": 1}}, "derivative order 1"),
    ({"initial": {"x": 0, "y": 0, "vx": 0, "vy": 1}}, "Jacobian is singular"),
    ({"constraints": ["x*x+y*y-1", "lam"]}, "one scalar residual"),
    ({"constraints": "D(x,t)-lam"}, "undifferentiated"),
    ({"algebraic_guess": {"vx": 1.}}, "only the algebraic fields"),
    ({"max_differentiations": 1}, "after 1 differentiations"),
))
def test_invalid_dae_inputs_come_with_specific_diagnostics(update, message):
    problem = example("dae-index3")
    problem["dae"].update(update)
    with pytest.raises(ValueError, match=message):
        validate_problem(problem)
