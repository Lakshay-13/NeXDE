"""Check whole-grid Fourier training across local XLA devices."""

import asyncio
from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys

from jsonschema import Draft202012Validator
import numpy as np
import pytest

from nexde import (FourierOperator, HardConstraint, Term, Trainer, coefficient, coordinate, field,
                   fit_grid_and_predict, fit_grid_predict_schema, fourier_operator_solver, linear)
from nexde._fourier import FourierJets, _ProjectedModes, _SpectralLayer

from test_fourier_operator import grid_request


DEVICES = [2, 0, 1]


def _fixture(dtype, differentiation, weights, parameters=None):
    x, y, u, f, k = coordinate(0), coordinate(1), field(0), field(1), coefficient("k")
    model = FourierOperator({"x": (0, 2*np.pi), "y": (0, 1)}, (12, 11), ("f",), width=6, layers=2,
                            modes=(2, 1), periodic=(True, False), coefficients={"k": .14},
                            hard_constraints=(HardConstraint(0, .3*y, 1-y*y),), decoder_width=4,
                            differentiation=differentiation, seed=73, device="cpu-xla", dtype=dtype,
                            parameters=parameters)
    q, t = model.grid.coordinates().reshape(12, 11, 2).transpose(2, 0, 1)
    samples = np.array([(1+.05*i)*np.sin((i%2+1)*q)*(1+t*t) + .2*i*t for i in range(4)])
    cloud = model.training_points({"f": samples})
    physics = Term(cloud, (u.d(0,0)*k + u.d(1) - f + .3*f.d(0,1), u.d(0,1)-f.d(1)),
                   sample_weights=weights)
    observation = Term(cloud, u-.25*f, sample_weights=np.where(cloud[:,1]>.3, weights, 0), weight=.3)
    moment = Term(cloud, linear(u, weights/weights.sum())-k)
    return model, (physics, observation), moment


def _autodiff(model, terms):
    trainer = Trainer(model, terms)
    backend = model.backend
    with backend.scope():
        objective = lambda state: trainer.groups[0].loss(state[:-1], state[-1])
        loss, gradient = backend.jax.jit(backend.jax.value_and_grad(objective))(model._state())
        return float(loss), tuple(np.asarray(block) for block in gradient)


def _check_gradient():
    rng = np.random.default_rng(728)
    for dtype, differentiation in (("float64", "grid"), ("float32", "decoder")):
        weights = rng.uniform(.1, 1.4, 528)
        model, terms, moment = _fixture(dtype, differentiation, weights)
        if dtype == "float32":
            exact, exact_terms, exact_moment = _fixture("float64", differentiation, weights, model.host_parameters())
        else:
            exact, exact_terms, exact_moment = model, terms, moment
        for coupled in (False, True):
            objective = (*terms, moment) if coupled else terms
            one = Trainer(model, objective)
            shared = Trainer(model, objective, devices=DEVICES)
            single_loss, single_gradient = one.loss_and_gradient()
            loss, gradient = shared.loss_and_gradient()
            rtol, atol = (5e-5, 5e-6) if dtype == "float32" else (3e-10, 4e-12)
            np.testing.assert_allclose(loss, single_loss, rtol=rtol, atol=atol)
            for a, b in zip(gradient, single_gradient, strict=True):
                np.testing.assert_allclose(a, b, rtol=rtol, atol=atol)

            reference_loss, reference = _autodiff(exact, (*exact_terms, exact_moment) if coupled else exact_terms)
            flat_reference = np.concatenate([block.ravel() for block in reference])
            flat_shared = np.concatenate([block.ravel() for block in gradient])
            assert abs(loss / reference_loss - 1) < (2e-6 if dtype == "float32" else 3e-10)
            assert np.linalg.norm(flat_shared - flat_reference) / np.linalg.norm(flat_reference) < (
                2e-6 if dtype == "float32" else 3e-10)

            mesh = shared._data_parallel
            jax = model.backend.jax
            with model.backend.scope():
                state = jax.device_put(model._state(), mesh.replicated)
                hlo = jax.jit(shared._loss_and_gradient, out_shardings=mesh.replicated).lower(state).as_text()
            assert "all_reduce" in hlo and ("all_gather" in hlo) == coupled


def _check_linear_periodic_gradient():
    u, v, f, g = (field(index) for index in range(4))
    y = coordinate(1)
    rng = np.random.default_rng(729)
    for dtype in ("float64", "float32"):
        model = FourierOperator({"x": (-1, 2), "y": (-2, 3)}, (12, 11), ("f", "g"), ("u", "v"),
                                width=6, layers=1, modes=(2, 1), periodic=True, activation="identity",
                                positional_encoding=False, decoder_width=4, differentiation="decoder",
                                hard_constraints=(HardConstraint(0, .3*y, 1-.1*y*y),),
                                coefficients={"k": .2}, device="cpu-xla", dtype=dtype, seed=93)
        parameters = model.host_parameters()
        parameters[1][:] = rng.uniform(-.2, .2, model.width)
        parameters[3][:] = rng.uniform(-.2, .2, model.width)
        backend = model.backend
        with backend.scope():
            model._set_state((*map(backend.array, parameters), model._state()[-1]))
        cloud = model.training_points(rng.normal(size=(4, 12, 11, 2)))
        weights = rng.uniform(.1, 2, len(cloud))
        terms = (Term(cloud, (.07*u.d(0, 1, 1) - .1*g.d(0, 1), .1*v.d(0, 0) + coefficient("k")*u - f),
                      sample_weights=weights),
                 Term(cloud, v-.2*g, weight=.3))
        single = Trainer(model, terms)
        shared = Trainer(model, terms, devices=DEVICES)
        group = single.groups[0]
        assert isinstance(group.operator.spectral, _ProjectedModes)
        assert group.operator.linear_inputs is not None
        loss, gradient = single.loss_and_gradient()
        shared_loss, shared_gradient = shared.loss_and_gradient()

        # Autodiff through the original grid-space graph, including every input partial.
        with backend.scope():
            fft = FourierJets(model, model.grid, group.stack, group.plan)
            fft.spectral = _SpectralLayer(model.grid, model.modes, backend)
            fft.input_modes = fft.linear_inputs = fft.linear_factors = None
            group.operator = fft
            objective = lambda state: group.loss(state[:-1], state[-1])
            expected_loss, expected_gradient = backend.jax.jit(backend.jax.value_and_grad(objective))(model._state())
        rtol, atol = (3e-11, 3e-11) if dtype == "float64" else (5e-5, 2e-5)
        np.testing.assert_allclose((loss, shared_loss), float(expected_loss), rtol=rtol, atol=atol)
        for reference, unsharded, sharded in zip(expected_gradient, gradient, shared_gradient, strict=True):
            np.testing.assert_allclose(unsharded, reference, rtol=rtol, atol=atol)
            np.testing.assert_allclose(sharded, reference, rtol=rtol, atol=atol)
        exact = np.concatenate([np.asarray(block).ravel() for block in expected_gradient])
        for result in (gradient, shared_gradient):
            flat = np.concatenate([block.ravel() for block in result])
            assert np.linalg.norm(flat - exact) / np.linalg.norm(exact) < (2e-6 if dtype == "float32" else 3e-11)


def _screened_problem():
    x = np.arange(12) * (2*np.pi / 12)
    train = {"f": np.array([np.sin(x), np.cos(x), .7*np.sin(x+.3), .8*np.sin(x-.9)])}
    query = {"f": np.sin(x+.6)[None]}
    solver = fourier_operator_solver({"x": (0, 2*np.pi)}, ("f",), "u - D(u,x,x) - 2*f",
                                     periodic=True, modes=1, width=4, layers=1)
    return solver, train, query


def _check_symmetric_adam():
    # At zero biases the half-period symmetry cancels their gradients. Adam
    # can amplify different summation roundoff, so measure the learned field
    # against the analytic solution and compare final loss at the same budget.
    solver, train, query = _screened_problem()
    for dtype in ("float64", "float32"):
        options = {"device": "cpu-xla", "seed": 28, "dtype": dtype}
        single = solver.fit(train, 900, **options)
        shared = solver.fit(train, 900, devices=[1, 0], **options)
        reference = query["f"]
        for fit in (single, shared):
            assert fit.report["steps"] == 900
            assert np.linalg.norm(fit(query)[..., 0] - reference) / np.linalg.norm(reference) < .065
        np.testing.assert_allclose(shared.report["final_training_loss"], single.report["final_training_loss"],
                                   rtol=.01, atol=1e-8)


def _assert_fit_state(result, expected, query):
    np.testing.assert_allclose(result(query), expected(query), rtol=1e-9, atol=1e-11)
    _, parameters, optimizer = result.trainer._checkpoint_contents()
    _, expected_parameters, expected_optimizer = expected.trainer._checkpoint_contents()
    for value, reference in zip(parameters, expected_parameters, strict=True):
        np.testing.assert_allclose(value, reference, rtol=1e-9, atol=1e-11)
    assert optimizer and optimizer.keys() == expected_optimizer.keys()
    for name, value in optimizer.items():
        np.testing.assert_allclose(value, expected_optimizer[name], rtol=1e-9, atol=1e-11)


def _check_resume(tmp_path):
    solver, train, query = _screened_problem()
    train["f"] += np.array([.25, -.13, .42, .18])[:, None]
    query["f"] += .31
    common = {"device": "cpu-xla", "dtype": "float64", "seed": 28}
    for optimizer, updates in (("adam", 13), ("lbfgs", 6)):
        options = {**common, "optimizer": optimizer}
        one = solver.fit(train, updates, **options)
        many = solver.fit(train, updates, devices=[1, 0], **options)
        assert many.report["devices"] == [1, 0]
        assert many.report["steps"] == updates == one.report["steps"]
        _assert_fit_state(many, one, query)
        first = solver.fit(train, updates-3, **options)
        path = tmp_path / f"{optimizer}-one.npz"
        first.save(path)
        resumed = solver.fit(train, 3, devices=[1, 0], resume=path, **options)
        assert resumed.report["steps"] == updates
        _assert_fit_state(resumed, one, query)
        path = tmp_path / f"{optimizer}-shared.npz"
        resumed.save(path)
        continued = solver.fit(train, 2, resume=path, **options)
        expected = solver.fit(train, updates+2, **options)
        assert continued.report["steps"] == updates+2
        _assert_fit_state(continued, expected, query)
    with pytest.raises(ValueError, match="at least 3 complete input grids"):
        solver.fit({"f": train["f"][:2]}, 2, devices=DEVICES, **common)
    with pytest.raises(ValueError, match="requires compiled Adam or L-BFGS"):
        solver.fit(train, 2, devices=DEVICES, compile=False, **common)


def _check_tools():
    request = grid_request()
    train = request["train"]["inputs"]["f"]
    train.append([.5*a-.1*b for a, b in zip(*train)])
    request["problem"]["training"].update(device="cpu-xla", devices=[0, 2])
    request["training"]["devices"] = DEVICES
    schema = fit_grid_predict_schema()
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(request)
    expected = fit_grid_and_predict(**request)
    assert expected["report"]["devices"] == DEVICES
    assert expected["report"]["validation"]["target_met"]
    assert expected["report"]["stopped_on_target"]
    cli = subprocess.run([sys.executable, "-m", "nexde", "fit-grid-predict", "-"], input=json.dumps(request),
                         capture_output=True, text=True, check=True, timeout=30)
    assert json.loads(cli.stdout)["values"] == expected["values"]
    repeats = fit_grid_and_predict(**{**request, "training": {**request["training"], "seeds": [312, 313]}})
    assert repeats["report"]["executor"] == "serial"
    assert all(report["devices"] == DEVICES for report in repeats["report"]["runs"])

    async def check_mcp():
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        members = ("XLA_FLAGS", "JAX_PLATFORMS", "OPENBLAS_NUM_THREADS", "PYTHONPATH")
        env = {name: os.environ[name] for name in members if name in os.environ}
        server = StdioServerParameters(command=sys.executable, args=["-m", "nexde.mcp_server"], env=env)
        async with stdio_client(server) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool("fit_grid_and_predict", request)
            assert not result.isError, result.structuredContent
            assert result.structuredContent["report"]["devices"] == DEVICES
            assert result.structuredContent["values"] == expected["values"]

    if find_spec("mcp") is not None:
        asyncio.run(check_mcp())


def test_training_across_local_xla_devices(tmp_path):
    pytest.importorskip("jax")
    env = {**os.environ, "XLA_FLAGS": "--xla_force_host_platform_device_count=3 --xla_cpu_multi_thread_eigen=false",
           "JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1"}
    result = subprocess.run([sys.executable, __file__, str(tmp_path)], env=env,
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    _check_gradient()
    _check_linear_periodic_gradient()
    _check_symmetric_adam()
    _check_resume(Path(sys.argv[1]))
    _check_tools()
