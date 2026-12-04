"""Check synchronous training in a clean JAX process with multiple XLA devices."""

import asyncio
from importlib.util import find_spec
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

from jsonschema import Draft202012Validator
import numpy as np
import pytest

from nexde import (HardConstraint, MLP, Term, Trainer, coordinate, example, field, fit_and_predict,
                   fit_predict_schema, linear, problem_schema, sample_posterior, solve)


DEVICES = [2, 0, 1]
EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _close(one, many, *, dtype="float64"):
    tolerance = (2e-10, 2e-12) if dtype == "float64" else (3e-5, 2e-6)
    np.testing.assert_allclose(many, one, rtol=tolerance[0], atol=tolerance[1])


def _check_sharded_derivatives(dtype):
    import jax

    x, y = coordinate(0), coordinate(1)
    u, v = field(0), field(1)
    cloud = np.random.default_rng(21).uniform(.1, .9, size=(19, 2))
    mass = np.arange(1., len(cloud)+1)
    model = MLP([2, 7, 6, 2], seed=271, device="cpu-xla", dtype=dtype,
                adaptive_activation="layerwise",
                hard_constraints=(HardConstraint(0, x*y, x*(1-x)),))
    eqs = (u.d(0, 0, 1)+v.d(1)-x, v.d(0, 1)-u+.2*y)
    term = Term(cloud, eqs, sample_weights=mass)
    pointwise = Trainer(model, (term,), devices=DEVICES)

    def ir(trainer):
        mesh = trainer._data_parallel
        with model.backend.scope():
            state = jax.device_put(model._state(), mesh.replicated)
            return jax.jit(trainer._loss_and_gradient, out_shardings=mesh.replicated).lower(state).as_text()

    code = ir(pointwise)
    assert "all_reduce" in code and "all_gather" not in code
    assert set(pointwise._data_parallel.mesh.devices.flat) == set(jax.local_devices(backend="cpu"))
    nonlocal_term = Term(cloud, linear(v, np.ones(len(cloud)) / len(cloud))-.15, weight=.6)
    both = (term, nonlocal_term)
    serial = Trainer(model, both)
    parallel = Trainer(model, both, devices=DEVICES)
    assert "all_gather" in ir(parallel)
    expected, expected_grad = serial.loss_and_gradient()
    actual, actual_grad = parallel.loss_and_gradient()
    _close(expected, actual, dtype=dtype)
    for reference, value in zip(expected_grad, actual_grad, strict=True):
        _close(reference, value, dtype=dtype)


def _check_fixed_updates_and_resume(tmp_path):
    problem = example("inverse")
    common = dict(device="cpu-xla", steps=50, seed=2417, interior=85, hidden=[10, 10], record_every=25,
                  adaptive_every=25, adaptive_sampling=False, adaptive_weights="residual")
    serial = solve(problem, **{**common, "steps": 100})
    parallel = solve(problem, devices=DEVICES, **{**common, "steps": 100})
    first = solve(problem, devices=DEVICES, **common)
    checkpoint = tmp_path / "rebound.npz"
    first.save(checkpoint)
    resumed = solve(problem, resume=checkpoint, **common)
    assert serial.report["iterations"] == parallel.report["iterations"] == resumed.report["iterations"] == 100
    assert parallel.report["devices"] == DEVICES
    rows = [[.1], [.4], [.7]]
    for fit in (parallel, resumed):
        _close(serial(rows), fit(rows))
        _close(serial.report["final_training_loss"], fit.report["final_training_loss"])
        _close(serial.report["coefficients"]["rate"], fit.report["coefficients"]["rate"])
    sample = sample_posterior(parallel, draws=2, chains=1, warmup=0, leapfrog_steps=2, step_size=.001)
    assert sample.predict(rows).shape == (1, 2, 3, 1)


def _check_public_operators_and_heat():
    scaled_operator = example("adaptive-operator")
    scaled_operator["training"].update(interior=27, validation=13)
    problems = [*(example(name) for name in ("operator", "multifidelity", "dgm", "periodic")), scaled_operator]
    for problem in problems:
        options = dict(device="cpu-xla", steps=4, seed=7, record_every=2)
        serial = solve(problem, **options)
        parallel = solve(problem, devices=DEVICES, **options)
        _close(serial.report["final_training_loss"], parallel.report["final_training_loss"])
        for expected, actual in zip(serial.model.host_parameters(), parallel.model.host_parameters(), strict=True):
            _close(expected, actual)
    heat = runpy.run_path(str(EXAMPLES / "coupled_heat.py"))
    fit = heat["build_solver"]().fit(device="cpu-xla", devices=DEVICES)
    assert fit.report["iterations"] == 200 and fit.report["validation"]["target_met"]
    assert max(heat["independent_error"](fit)) < .025


def _check_tools():
    spec = example("poisson")
    spec["training"].update(device="cpu-xla", devices=[0, 2], steps=3)
    request = {"problem": spec, "points": [[.2]], "devices": DEVICES}
    Draft202012Validator(problem_schema()).validate(spec)
    Draft202012Validator(fit_predict_schema()).validate(request)
    expected = fit_and_predict(**request)
    cli = subprocess.run([sys.executable, "-m", "nexde", "fit-predict", "-"], input=json.dumps(request),
                         capture_output=True, text=True, timeout=30)
    assert cli.returncode in (0, 3), cli.stdout + cli.stderr
    report = json.loads(cli.stdout)
    assert report["report"]["devices"] == DEVICES
    _close(expected["values"], report["values"])
    repeats = solve(spec, seeds=[19, 7])
    assert repeats.report["executor"] == "serial" and repeats.report["workers"] == 1
    assert all(run["devices"] == [0, 2] for run in repeats.report["runs"])

    async def check_mcp():
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        members = ("XLA_FLAGS", "JAX_PLATFORMS", "OPENBLAS_NUM_THREADS", "PYTHONPATH")
        env = {name: os.environ[name] for name in members if name in os.environ}
        params = StdioServerParameters(command=sys.executable, args=["-m", "nexde.mcp_server"], env=env)
        async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool("fit_and_predict", request)
            assert not result.isError, result.structuredContent
            assert result.structuredContent["report"]["devices"] == DEVICES
            _close(expected["values"], result.structuredContent["values"])

    if find_spec("mcp") is not None:
        asyncio.run(check_mcp())


@pytest.mark.parametrize(("settings", "message"), [
    ({"devices": [0, 0]}, "at least two distinct"),
    ({"device": "cuda-xla:2", "devices": [0, 1]}, "include the primary"),
    ({"device": "metal", "devices": [0, 1]}, "requires device"),
    ({"device": "cpu-xla", "devices": [0, 1], "compile": False}, "requires compiled"),
    ({"device": "cpu-xla", "devices": [0, 1], "workers": 2}, "serial repeats"),
])
def test_device_arguments_fail_before_initializing_runtime(settings, message):
    with pytest.raises(ValueError, match=message):
        solve(example("poisson"), **settings)


def test_training_across_three_local_xla_devices(tmp_path):
    pytest.importorskip("jax")
    env = {**os.environ, "XLA_FLAGS": "--xla_force_host_platform_device_count=3",
           "JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1"}
    result = subprocess.run([sys.executable, __file__, str(tmp_path)], env=env,
                            capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    for dtype in ("float64", "float32"):
        _check_sharded_derivatives(dtype)
    _check_fixed_updates_and_resume(Path(sys.argv[1]))
    _check_public_operators_and_heat()
    _check_tools()
