import json
from importlib.metadata import metadata as distribution_metadata, version
from pathlib import Path
import runpy
import subprocess
import sys

from jsonschema import Draft202012Validator
import numpy as np
import pytest

import nexde
from nexde import MLP, device_info, example, problem_schema, solve
from nexde.problem import EXAMPLES as PACKAGED_EXAMPLES


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_packaged_examples_conform_to_the_documented_schema():
    schema = problem_schema()
    assert schema["title"] == "NeXDE problem, version 1"
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    for name in PACKAGED_EXAMPLES:
        problem = example(name)
        validator.validate(problem)
        if "reference" in problem:
            assert problem["training"].get("accuracy_target", 0) > 0, name


def test_python_tool_example_returns_serializable_report_and_predictions():
    example_tool = runpy.run_path(str(EXAMPLES / "tool.py"))
    output = example_tool["fit_and_predict"](example("inverse"), [[.25], [.5]])
    assert output["report"]["validation"]["target_met"]
    assert "problem" in example_tool["input_schema"]()["properties"]
    recovered = json.loads(json.dumps(output, allow_nan=False))
    np.testing.assert_allclose(recovered["values"], [[.5], [1.]], atol=1e-5)


@pytest.mark.parametrize("device", ["cpu", "cpu-xla", "metal", "mps", "cuda", "cuda-mlx", "cuda-xla"])
def test_coupled_heat_public_builder_against_independent_solution(device):
    if not device_info(device)["available"]:
        pytest.skip(f"{device} unavailable")
    workflow = runpy.run_path(str(EXAMPLES / "coupled_heat.py"))
    fitted = workflow["build_solver"]().fit(device=device)
    assert fitted.report["device"] == device
    assert tuple(fitted.report["fields"]) == ("u", "v")
    assert fitted.report["validation"]["target_met"]
    assert np.all(workflow["independent_error"](fitted) < .025)
    np.testing.assert_array_equal(fitted([[0., .3], [1., .3]]), np.zeros((2, 2)))


def test_coupled_heat_cli_uses_packaged_system_and_named_columns():
    packaged = subprocess.run([sys.executable, "-m", "nexde", "example", "coupled-heat"],
                              text=True, capture_output=True, timeout=20, check=True)
    problem = json.loads(packaged.stdout)
    assert problem == example("coupled-heat")
    request = {"problem": problem, "points": [{"x": .5, "t": .5}, {"x": 1., "t": .5}]}
    cli = subprocess.run([sys.executable, "-m", "nexde", "fit-predict", "-"], input=json.dumps(request),
                         text=True, capture_output=True, timeout=30, check=True)
    result = json.loads(cli.stdout)
    assert result["fields"] == ["u", "v"]
    assert result["coordinate_order"] == ["x", "t"]
    assert result["report"]["validation"]["target_met"]
    expected = np.exp(-.5) + np.array([1, -1])*np.exp(-1)
    np.testing.assert_allclose(result["values"], [expected/2, [0., 0.]], atol=.002)


def test_nonlocal_examples_return_independent_field_errors():
    labs = runpy.run_path(str(EXAMPLES / "nonlocal_equations.py"))
    metrics = labs["fit_examples"]()
    assert max(metrics[k] for k in ("weak_poisson", "volterra", "caputo")) < 1e-5
    assert metrics["fractional_laplacian"] < .012


def test_first_order_wave_recovers_physical_and_derivative_fields():
    workflow = runpy.run_path(str(EXAMPLES / "derivative_system.py"))
    measured = workflow["run_example"]()
    assert list(measured["heldout_relative_l2"]) == ["u", "v", "forcing", "ux", "ut", "vx", "vt"]
    assert max(measured["heldout_relative_l2"].values()) < 1e-5
    assert max(measured["second_order_residual_relative_l2"].values()) < 1e-5
    assert measured["report"]["stopped_on_target"]
    points = [[.19, .32], [.82, .74]]
    request = {"problem": example("first-order-wave"), "points": [dict(zip(("x", "t"), row)) for row in points]}
    cli = subprocess.run([sys.executable, "-m", "nexde", "fit-predict", "-"], input=json.dumps(request),
                         text=True, capture_output=True, timeout=30, check=True)
    result = json.loads(cli.stdout)
    assert result["report"]["validation"]["target_met"]
    np.testing.assert_allclose(result["values"], workflow["exact_fields"](points), rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("device", ["cpu", "cpu-xla", "metal", "mps", "cuda", "cuda-mlx"])
def test_fractional_inverse_example_recovers_order_and_field(device):
    if not device_info(device)["available"]:
        pytest.skip(f"{device} unavailable")
    labs = runpy.run_path(str(EXAMPLES / "nonlocal_equations.py"))
    result = labs["fit_inverse_order"](device)
    assert result["order"] == pytest.approx(1.5, abs=.02)
    assert result["field_relative_l2"] < .015
    assert result["residual_rms"] < .06


def test_hard_periodic_feature_map_keeps_derivatives_periodic_and_round_trips(tmp_path):
    run = solve(example("hard-periodic"))
    assert run.report["validation"]["target_met"]
    derivatives = run.model.derivatives([[0.], [1.]], [(), (0,), (0, 0)])
    for array in derivatives.values():
        np.testing.assert_allclose(array[0], array[1], atol=1e-11, rtol=0)
    path = tmp_path / "periodic.npz"
    run.save(path)
    np.testing.assert_array_equal(MLP.load(path).predict([[.24], [.51]]), run([[.24], [.51]]))


def test_cli_metadata_resume_and_argument_errors(tmp_path):
    def call(*arguments):
        result = subprocess.run([sys.executable, "-m", "nexde", *arguments], text=True,
                                capture_output=True, timeout=20)
        return result.returncode, json.loads(result.stdout)

    code, metadata = call("--version")
    assert code == 0
    assert metadata == {"name": "nexde", "version": nexde.__version__}
    assert metadata["version"] == version("nexde")
    package = distribution_metadata("nexde")
    assert package["Summary"].startswith("NeXDE ")
    assert package["License-Expression"] == "MIT"
    code, failure = call("solve")
    assert code == 2 and failure["error_type"] == "ArgumentError"
    partial = str(tmp_path / "partial.npz")
    code, unfinished = call("demo", "inverse", "--steps", "3", "--checkpoint", partial)
    assert code == 3 and unfinished["iterations"] == 3
    completed = str(tmp_path / "finished.npz")
    code, fit = call("demo", "inverse", "--steps", "347", "--resume", partial, "--checkpoint", completed)
    assert code == 0 and fit["iterations"] == 350
    query = tmp_path / "points.json"
    query.write_text("[[0.25],[0.5]]")
    code, forecast = call("predict", completed, str(query))
    assert code == 0
    np.testing.assert_allclose(forecast["values"], [[.5], [1.]], atol=1e-5)
