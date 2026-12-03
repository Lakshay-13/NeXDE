import json
import subprocess
import sys

import numpy as np
import pytest
from jsonschema import Draft202012Validator

from nexde import (Observation, SDESolver, device_info, example, fit_and_predict, fit_predict_schema,
                   problem_schema, sde_solver, validate_problem)


@pytest.mark.parametrize("device", ("cpu", "cpu-xla", "metal", "mps", "cuda", "cuda-mlx", "cuda-xla"))
def test_geometric_ito_paths_on_independent_inputs(device):
    if not device_info(device)["available"]:
        pytest.skip(f"{device} is unavailable")
    solver = SDESolver(example("stochastic"))
    fit = solver.fit(device=device)
    times = np.linspace(0., 1., 17)
    noise = np.random.default_rng(92).normal(size=(11, 1))
    brownian = (2 * np.sqrt(2) / np.pi) * noise * np.sin(np.pi * times / 2)
    expected = np.exp((.18 - .15**2 / 2) * times + .15 * brownian)
    predicted = solver.predict_paths(fit, times, noise)
    assert predicted.shape == (*expected.shape, 1)
    np.testing.assert_array_equal(predicted[:, 0, 0], 1.)
    np.testing.assert_allclose(solver.brownian_paths(times, noise)[:, :, 0], brownian, atol=1e-14)
    assert np.linalg.norm(predicted[:, :, 0] - expected) / np.linalg.norm(expected) < .005
    assert fit.report["validation"]["target_met"]
    assert fit.report["stochastic"]["noise_order"] == ("w0_0",)


@pytest.mark.parametrize("calculus", ("ito", "stratonovich"))
def test_coupled_diffusion_calculus_and_parameter_family(calculus):
    solver = sde_solver(
        (.25, 1.25), (0., 0.), lambda s: ((.2, 0.), (.15 * s["u"], .1)),
        initial=("u0", .5), fields=("u", "v"), parameters={"u0": (.8, 1.2)},
        calculus=calculus, modes=1, train_generator="halton",
        training={"optimizer": "lbfgs", "hidden": [20, 20], "steps": 320, "interior": 300, "seed": 23},
    )
    fit = solver.fit()
    noise = solver.sample_noise(8, seed=44)
    times = np.linspace(.25, 1.25, 17)
    elapsed = times - .25
    w, z = np.moveaxis((2 * np.sqrt(2) / np.pi) *
                       np.sin(np.pi * elapsed[None, :, None] / 2) * noise[:, None, :], -1, 0)
    variance_correction = elapsed if calculus == "ito" else 0.
    expected = np.stack((1.1 + .2*w, .5 + .165*w + .015*(w*w - variance_correction) + .1*z), axis=-1)
    predicted = solver.predict_paths(fit, times, noise, parameters={"u0": 1.1})
    assert np.linalg.norm(predicted - expected) / np.linalg.norm(expected) < .012
    np.testing.assert_allclose(predicted[:, 0, :], expected[:, 0, :], atol=1e-14)
    mean, variance = solver.moments(fit, times, noise, parameters={"u0": 1.1})
    np.testing.assert_allclose(mean, predicted.mean(axis=0))
    np.testing.assert_allclose(variance, predicted.var(axis=0))
    with pytest.raises(ValueError, match="physical parameters"):
        solver.predict_paths(fit, times, noise)


def test_inverse_stochastic_drift_and_checkpoint(tmp_path):
    t = np.linspace(.1, 1., 21)
    z = np.sin(np.arange(len(t)) * np.pi / 7.)
    observed = 1. + .35*t + .17*(2*np.sqrt(2)/np.pi)*np.sin(np.pi*t/2)*z
    solver = sde_solver(
        (0., 1.), "mu", .17, initial=1., modes=1, noise_limit=2., coefficients={"mu": .1},
        observations=(Observation(points=np.column_stack((t, z)), values={"u": observed}),),
        training={"optimizer": "lbfgs", "hidden": [14, 14], "steps": 300,
                  "interior": 180, "validation": 180, "seed": 8},
    )
    full = solver.fit()
    checkpoint = tmp_path / "inverse.npz"
    solver.fit(175).save(checkpoint)
    loaded = solver.fit(125, resume=checkpoint)
    assert loaded.report["coefficients"]["mu"] == pytest.approx(.35, abs=.002)
    noise = solver.sample_noise(7, seed=214)
    np.testing.assert_array_equal(solver.predict_paths(full, t, noise), solver.predict_paths(loaded, t, noise))


def test_json_cli_and_repeat_solution_use_same_sde():
    problem = example("stochastic")
    request = {"problem": problem, "points": [[0., .1], [.5, -.4]]}
    Draft202012Validator(problem_schema()).validate(problem)
    Draft202012Validator(fit_predict_schema()).validate(request)
    answer = fit_and_predict(**request)
    result = subprocess.run([sys.executable, "-m", "nexde", "fit-predict", "-"],
                            input=json.dumps(request), text=True, check=True, capture_output=True)
    tool_answer = json.loads(result.stdout)
    assert tool_answer["values"] == answer["values"]
    assert tool_answer["report"]["stochastic"]["noise_order"] == ["w0_0"]
    solver = SDESolver(problem)
    fits = solver.fit(35, seeds=[51, 57], workers=2, executor="process")
    paths = solver.predict_paths(fits, [.0, .4], [[.3], [-.8]])
    assert paths.shape == (2, 2, 2, 1)
    np.testing.assert_array_equal(paths[:, :, 0, 0], 1.)
    assert tuple(fits.report["stochastic"]["noise_order"]) == solver.noise_order


def test_sde_validation_rejects_incompatible_formulations():
    valid = example("stochastic")
    for changes, message in (
        ({"coordinates": {"t": [0, 1], "x": [0, 1]}}, "one physical time"),
        ({"equations": "D(u,t)"}, "supplies the equations"),
        ({"parameters": {"w0_0": [-1, 1]}}, "noise coordinate names conflict"),
        ({"sde": {**valid["sde"], "diffusion": "D(u,t)"}}, "pointwise"),
        ({"sde": {**valid["sde"], "calculus": "stratonovich", "ito_correction": 0}}, "requires calculus"),
    ):
        with pytest.raises(ValueError, match=message):
            validate_problem({**valid, **changes})
