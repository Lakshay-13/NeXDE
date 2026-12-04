from dataclasses import replace
import json
import subprocess
import sys

import numpy as np
import pytest

from nexde import MeshCondition, MeshData, MeshOperator, SimplexMesh, Term, Trainer, field, fit_mesh_and_predict
from nexde import device_info, fit_mesh_predict_schema, load_model, mesh_operator_solver
from nexde._fourier import grid_plan
from nexde._meshgraph import _SpaceTimeDerivatives

from test_mesh_equivariance import frame
from test_mesh_operator import tetrahedra, triangles


def test_nonuniform_time_and_mixed_spatial_derivatives_have_exact_discrete_adjoint():
    left = MeshData(triangles(4, 5, 71), times=[0., .11, .32, .55, .87, 1.01])
    right = MeshData(triangles(5, 5, 47), times=[.26, .41, .67, .98, 1.23])
    model = MeshOperator(("x", "y"), (), time_axis="t", width=4)
    batch = model.training_points((left, right))
    x, y, t = batch.points.T
    polynomial = 1 + t + t**2 + t**3
    values = (polynomial*x*y + t*t*y + x*x)[:, None]
    expected = {(): values[:, 0], (2,): (1 + 2*t + 3*t*t)*x*y + 2*t*y,
                (2, 2): (2 + 6*t)*x*y + 2*y, (2, 2, 2): 6*x*y,
                (0, 1, 2): 1 + 2*t + 3*t*t, (0, 0): 2 + np.zeros_like(x), (1, 2, 2): (2 + 6*t)*x + 2}
    plan = grid_plan(expected, 3)
    operator = _SpaceTimeDerivatives(batch, plan, model.backend, 2, None, 4, prescribed=values)
    jet = operator.forward(values)
    np.testing.assert_allclose(jet[..., 0], np.stack([expected[key] for key in plan.keys]), atol=3e-12, rtol=1e-12)
    np.testing.assert_array_equal(operator.fixed, jet)
    rng = np.random.default_rng(80)
    test_field = rng.normal(size=(len(batch), 3))
    cotangent = rng.normal(size=(*jet.shape[:2], 3))
    actual = float(np.vdot(operator.forward(test_field), cotangent))
    reference = float(np.vdot(test_field, operator.pullback(cotangent)))
    assert actual == pytest.approx(reference, abs=1e-10, rel=3e-13)
    assert left.times[0] == 0. and list(map(len, batch.unpack(test_field))) == [6, 5]


@pytest.mark.parametrize("dimensions", [2, 3])
@pytest.mark.parametrize("levels", [1, 3])
def test_temporal_messages_preserve_frame_symmetry_and_neighbor_dependence(dimensions, levels):
    axes = tuple("xyz"[:dimensions])
    force, velocity = tuple("f"+axis for axis in axes), tuple("u"+axis for axis in axes)
    rng = np.random.default_rng(193)
    mesh = triangles(5, 5, 71) if dimensions == 2 else tetrahedra(3)
    times = [0., .2, .56, .83, 1.]
    size = len(mesh.vertices)
    scalar = rng.normal(0., .2, (len(times), size))
    vectors = rng.normal(0., .2, (len(times), size, dimensions))
    matrix = frame(dimensions, reflection=dimensions == 2)
    moved = SimplexMesh(mesh.vertices @ matrix.T + 1, mesh.cells)
    forcing = dict(zip(force, vectors.transpose(2, 0, 1)))
    rotated = dict(zip(force, (vectors @ matrix.T).transpose(2, 0, 1)))
    model = MeshOperator(axes, ("g", *force), ("p", *velocity), time_axis="t", width=6, layers=1,
                         graph_levels=levels, seed=117,
                         equivariance={"vector_inputs": (force,), "vector_outputs": (velocity,)})
    sample = MeshData(mesh, {"g": scalar, **forcing}, times=times)
    check = MeshData(moved, {"g": scalar, **rotated}, times=times)
    a, b = model.predict((sample, check))
    np.testing.assert_allclose(b[..., 0], a[..., 0], atol=3e-12)
    np.testing.assert_allclose(b[..., 1:], a[..., 1:] @ matrix.T, atol=3e-12)

    altered = scalar.copy()
    altered[0] += .7
    c = model.predict(replace(sample, inputs={"g": altered, **forcing}))
    assert np.max(np.abs(c[1] - a[1])) > 1e-5
    np.testing.assert_allclose(c[2:], a[2:], atol=3e-12)


def test_gradient_of_space_time_physics_reaches_graph_weights():
    mesh = triangles(5, 5, 67)
    x, y = mesh.vertices.T
    t = np.array([0., .2, .48, .74, 1.03])
    data = MeshData(mesh, {"fx": x*y+t[:, None], "fy": x+.1*y*t[:, None]}, times=t)
    model = MeshOperator(("x", "y"), ("fx", "fy"), ("p", "u", "v"), width=6, time_axis="t", graph_levels=3,
                         equivariance={"vector_inputs": (("fx", "fy"),), "vector_outputs": (("u", "v"),)})
    p, u, v, fx, fy = map(field, range(5))
    term = Term(model.training_points(data), (p.d(2) - u.d(0), u.d(1, 2) + p - fx.d(2),
                                             v.d(2, 2) - fy.d(0), p*u))
    trainer = Trainer(model, (term,))
    _, gradient = trainer.loss_and_gradient()
    orig = model._state()
    rng = np.random.default_rng(897)
    direction = tuple(rng.normal(size=weight.shape) for weight in orig)
    epsilon = 1e-6
    model._set_state(tuple(w + epsilon*d for w, d in zip(orig, direction)))
    hi = trainer.loss()
    model._set_state(tuple(w - epsilon*d for w, d in zip(orig, direction)))
    lo = trainer.loss()
    model._set_state(orig)
    actual = sum(float(np.vdot(g, d)) for g, d in zip(gradient, direction))
    assert actual == pytest.approx((hi-lo)/(2*epsilon), rel=3e-7, abs=3e-9)


def temporal_request(steps=100, *, moving=False):
    mesh = {"vertices": [[0., 0.], [.92, .05], [1., 1.], [.04, 1.08], [.49, .56]],
            "cells": [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]}
    times = [0., .25, .63, 1.]
    vertices = np.asarray(mesh["vertices"])
    if moving:
        vertices = np.stack([vertices*(1+.11*t) + [t*.21, -t*.13] for t in times])
    node_values = vertices[..., 0] * .3 + .2
    observed = node_values + np.asarray(times)[:, None]
    train = {"mesh": mesh, "times": times, "inputs": {"f": node_values.tolist()}}
    if moving:
        train["frame_vertices"] = vertices.tolist()
    query = {**train, "observations": {"u": observed.tolist()}}
    problem = {"coordinates": ["x", "y"], "time_axis": "t", "input_fields": ["f"], "equations": "D(u,t)-1",
               "conditions": [{"time":"initial", "boundary":None, "residual":"u-f"},
                              {"time":"final", "boundary":None, "residual":"u-f-1"}],
               "width": 5, "layers": 1, "activation": "identity"}
    return {"problem": problem, "train": train, "validation": query, "inputs": query,
            "training": {"optimizer": "lbfgs", "steps": steps, "seed": 86, "accuracy_target": .015}}


@pytest.mark.parametrize("moving", [False, True])
def test_python_schema_and_cli_share_time_conditions_and_trajectory_order(moving):
    from jsonschema import Draft202012Validator
    request = temporal_request(moving=moving)
    Draft202012Validator(fit_mesh_predict_schema()).validate(request)
    result = fit_mesh_and_predict(**request)
    assert result["coordinate_order"] == ["x", "y", "t"]
    assert result["report"]["mesh_time_counts"] == (4,)
    assert result["report"].get("moving_meshes", 0) == int(moving)
    assert result["report"]["validation"]["target_met"]
    assert np.asarray(result["values"]).shape == (4, 5, 1)
    result_cli = subprocess.run([sys.executable, "-m", "nexde", "fit-mesh-predict", "-"],
                                input=json.dumps(request), capture_output=True, text=True, check=True)
    np.testing.assert_array_equal(json.loads(result_cli.stdout)["values"], result["values"])
    np.testing.assert_allclose(np.asarray(result["values"])[..., 0], request["validation"]["observations"]["u"],
                               atol=.02)


def test_temporal_mesh_checkpoint_resume_preserves_prediction_and_optimizer(tmp_path):
    square = triangles(4, 4, 745)
    f = square.vertices[:, 0] + .3*square.vertices[:, 1]
    times = [0., .18, .47, .6, 1.]
    data = MeshData(square, f[:, None], times=times)
    solver = mesh_operator_solver(("x", "y"), ("f",), "D(u,t)-1", time_axis="t", width=5, graph_levels=2,
                                  conditions=[MeshCondition.initial("u-f"), MeshCondition.final("u-f-1")])
    first = solver.fit(data, 8, seed=3)
    saved = tmp_path / "trajectory.npz"
    first.save(saved)
    restored = load_model(saved)
    assert restored.coordinate_names == ("x", "y", "t") and restored.time_axis == "t"
    np.testing.assert_array_equal(restored.predict(data), first.predict(data))
    resumed = solver.fit(data, 7, resume=saved)
    complete = solver.fit(data, 15, seed=3)
    assert resumed.report["steps"] == complete.report["steps"] == 15
    np.testing.assert_array_equal(resumed.predict(data), complete.predict(data))
    with pytest.raises(ValueError, match="objective"):
        solver.fit(replace(data, times=[0., .18, .5, .6, 1.]), 2, resume=saved)


def test_insufficient_or_invalid_times_have_specific_errors():
    mesh = triangles(4, 4, 56)
    model = MeshOperator(("x", "y"), (), time_axis="t")
    with pytest.raises(ValueError, match="needs times"):
        model.predict(MeshData(mesh))
    with pytest.raises(ValueError, match="strictly increasing"):
        model.predict(MeshData(mesh, times=[0., .3, .2]))
    with pytest.raises(ValueError, match="at least 3 frames"):
        model.derivatives(MeshData(mesh, times=[.1, .5]), [(2, 2)])
    with pytest.raises(ValueError, match="without a declared time axis"):
        MeshOperator(("x", "y"), ()).predict(MeshData(mesh, times=[0., .1]))
    with pytest.raises(ValueError, match="exterior boundary condition"):
        mesh_operator_solver(("x", "y"), (), time_axis="t", conditions=[MeshCondition.initial("N(u)")])


def test_ordinary_temporal_fields_on_metal():
    if not device_info("metal")["available"]:
        pytest.skip("Metal is unavailable")
    mesh = triangles(4, 4, 56)
    data = MeshData(mesh, {"f": mesh.vertices[:, 0]}, times=[0., .26, .53, 1.])
    axes = ((), (2,), (0, 2))
    options = {"time_axis": "t", "width": 4, "seed": 135, "dtype": "float32"}
    cpu = MeshOperator(("x", "y"), ("f",), device="cpu", **options)
    metal = MeshOperator(("x", "y"), ("f",), device="metal", **options)
    expected, actual = cpu.derivatives(data, axes), metal.derivatives(data, axes)
    for key in axes:
        np.testing.assert_allclose(actual[key], expected[key], rtol=3e-4, atol=1e-5)
