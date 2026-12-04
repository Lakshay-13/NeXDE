"""Compare shared mesh fits against the same model on one XLA device."""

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

from nexde import (Loss, MeshCondition, MeshData, MeshOperator, Term, Trainer, coefficient, field,
                   fit_mesh_and_predict, fit_mesh_predict_schema, linear, mesh_operator_solver)
from nexde.mesh_operator import _mesh_terms

from test_mesh_operator import triangles
from test_moving_mesh import motion


DEVICES = [2, 0, 1]


def _close(reference, actual, dtype="float64"):
    rtol, atol = (3e-5, 3e-6) if dtype == "float32" else (2e-10, 3e-12)
    np.testing.assert_allclose(actual, reference, rtol=rtol, atol=atol)


def _moving_data():
    for size, clock, seed in ((4, [0., .23, .71, 1.], 5), (5, [0., .18, .45, .83, 1.], 7),
                              (3, [0., .41, 1.], 9), (4, [0., .39, .77, 1.], 13)):
        times = np.asarray(clock)
        mesh = triangles(size, size+1, seed)
        vertices = motion(mesh, times)
        force = vertices[..., 0]*vertices[..., 1]
        # Some shards have no observations and must retain zero global mass for that term.
        observations = {"u": .4 + .2*force} if seed == 7 else None
        yield MeshData(mesh, {"f": force}, observations, times=times, frame_vertices=vertices)


def _check_mesh_gradients(dtype):
    from jax import jit

    builder = mesh_operator_solver(("x", "y"), ("f",), ("D(u,t) - k*D(u,x,x) - f", "D(u,x,t) - k*f"),
                                   conditions=(MeshCondition.initial("u - f"), MeshCondition("u + .07*N(u) - f")),
                                   hard_constraints={"u": {"lift": ".4", "factor": "1+x*y"}},
                                   coefficients={"k": .08}, time_axis="t", temporal_modes=2,
                                   width=5, layers=1, graph_levels=2)
    model = MeshOperator(builder.coordinates, builder.input_fields, **builder.architecture,
                         coefficients=builder.coefficients, hard_constraints=builder.constraints,
                         device="cpu-xla", dtype=dtype)
    data = tuple(_moving_data())
    batch = model.training_points(data)
    terms = _mesh_terms(builder, model, batch)
    weights = np.linspace(.1, 1., len(batch))
    u = field(0)
    nonlocal_term = Term(batch, linear(u, weights/weights.sum())-coefficient("k"), weight=.4)

    def loss_with_global_residual(residual, xp):
        mean = xp.mean(residual)
        return xp.mean(residual**2) + mean**2, 2*(residual+mean)/len(residual)

    custom_term = Term(batch, u-field(1), weight=.2, loss=Loss("mean coupled", loss_with_global_residual))
    for objectives, gathers in ((terms, False), ((*terms, nonlocal_term, custom_term), True)):
        one = Trainer(model, objectives)
        many = Trainer(model, objectives, devices=DEVICES)
        shards = many.groups[0].operator.shards
        assigned = np.concatenate([rows for rows, _ in shards])
        np.testing.assert_array_equal(np.sort(assigned), np.arange(len(batch)))
        assert len(shards) == len(DEVICES) and not np.array_equal(assigned, np.sort(assigned))
        actual, gradient = many.loss_and_gradient()
        expected, reference = one.loss_and_gradient()
        _close(expected, actual, dtype)
        for left, right in zip(reference, gradient, strict=True):
            _close(left, right, dtype)
        with model.backend.scope():
            replica = many._data_parallel.replicated
            state = model.backend.jax.device_put(model._state(), replica)
            code = jit(many._loss_and_gradient, out_shardings=replica).lower(state).as_text()
            assert "all_reduce" in code and ("all_gather" in code) == gathers
            loss_on_primary, gradient_on_primary = model.backend.compile(
                lambda p: many._loss_and_gradient(p, distributed=False), True)(model._state())
        _close(expected, loss_on_primary, dtype)
        for left, right in zip(reference, gradient_on_primary, strict=True):
            _close(left, right, dtype)


def _static_samples():
    data = []
    for size, seed in ((3, 21), (4, 22), (5, 23), (3, 24)):
        mesh = triangles(size, size+1, seed)
        coords = mesh.vertices
        force = coords[:, 0] * coords[:, 1]
        data.append(MeshData(mesh, {"f": force}, {"u": .25 + .4*force}))
    return tuple(data)


def _check_updates_and_resume(tmp_path):
    data = _static_samples()
    builder = mesh_operator_solver(("x", "y"), ("f",), "u - .25 - .4*f", width=5, layers=1)
    common = {"device": "cpu-xla", "seed": 319, "validation": data[-1], "record_every": 75}
    for optimizer, steps in (("adam", 75), ("lbfgs", 10)):
        expected = builder.fit(data, steps, optimizer=optimizer, **common)
        actual = builder.fit(data, steps, optimizer=optimizer, devices=DEVICES, **common)
        assert actual.report["devices"] == DEVICES
        for result in (expected, actual):
            assert result.report["steps"] == steps
        _close(expected.report["final_training_loss"], actual.report["final_training_loss"])
        _close(expected(data[-1]), actual(data[-1]))

    first = builder.fit(data, 41, devices=DEVICES, **common)
    path = tmp_path / "mesh.npz"
    first.save(path)
    restored = builder.fit(data, 34, resume=path, **common)
    local = builder.fit(data, 75, **common)
    assert restored.report["steps"] == local.report["steps"] == 75
    _close(local(data[-1]), restored(data[-1]))
    path = tmp_path / "mesh-primary.npz"
    restored.save(path)
    resume_many = builder.fit(data, 3, devices=DEVICES, resume=path, **common)
    resumed_local = builder.fit(data, 3, resume=path, **common)
    assert resume_many.report["steps"] == 78
    _close(resumed_local(data[-1]), resume_many(data[-1]))
    with pytest.raises(ValueError, match="at least 3 independent meshes or complete trajectories"):
        builder.fit(data[:2], 3, devices=DEVICES, **common)
    with pytest.raises(ValueError, match="only 3 local CPU"):
        builder.fit(data, 3, devices=[0, 4], **common)


def _check_tools():
    def sample(row):
        return {"mesh": {"vertices": row.mesh.vertices.tolist(), "cells": row.mesh.cells.tolist()},
                "inputs": {name: column.tolist() for name, column in row.inputs.items()}}

    rows = [sample(row) for row in _static_samples()]
    problem = {"coordinates": ["x", "y"], "input_fields": ["f"], "equations": "u - .25 - .4*f",
               "width": 4, "layers": 1, "training": {"device": "cpu-xla", "devices": [0, 2]}}
    request = {"problem": problem, "train": rows, "inputs": rows[0],
               "training": {"devices": DEVICES, "steps": 3}}
    schema = fit_mesh_predict_schema()
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(request)
    expected = fit_mesh_and_predict(**request)
    cli = subprocess.run([sys.executable, "-m", "nexde", "fit-mesh-predict", "-"], input=json.dumps(request),
                         capture_output=True, text=True, timeout=30)
    assert cli.returncode == 0, cli.stdout + cli.stderr
    report = json.loads(cli.stdout)
    assert report["report"]["devices"] == DEVICES
    _close(expected["values"], report["values"])
    builder = mesh_operator_solver(**problem)
    repeats = builder.fit(_static_samples(), 3, seeds=[17, 42])
    assert repeats.report["executor"] == "serial" and repeats.report["workers"] == 1
    assert all(run["devices"] == [0, 2] for run in repeats.report["runs"])

    async def check_mcp():
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        members = ("XLA_FLAGS", "JAX_PLATFORMS", "OPENBLAS_NUM_THREADS", "PYTHONPATH")
        env = {name: os.environ[name] for name in members if name in os.environ}
        server = StdioServerParameters(command=sys.executable, args=["-m", "nexde.mcp_server"], env=env)
        async with stdio_client(server) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool("fit_mesh_and_predict", request)
            assert not result.isError, result.structuredContent
            assert result.structuredContent["report"]["devices"] == DEVICES
            _close(expected["values"], result.structuredContent["values"])

    if find_spec("mcp") is not None:
        asyncio.run(check_mcp())


def test_training_across_three_local_xla_devices(tmp_path):
    pytest.importorskip("jax")
    env = {**os.environ, "XLA_FLAGS": "--xla_force_host_platform_device_count=3 --xla_cpu_multi_thread_eigen=false",
           "JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1"}
    result = subprocess.run([sys.executable, __file__, str(tmp_path)], env=env,
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    for dtype in ("float64", "float32"):
        _check_mesh_gradients(dtype)
    _check_updates_and_resume(Path(sys.argv[1]))
    _check_tools()
