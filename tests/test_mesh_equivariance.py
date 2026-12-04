from dataclasses import replace
import json
import subprocess
import sys

import numpy as np
import pytest

from nexde import MeshData, MeshOperator, SimplexMesh, Term, Trainer, field, fit_mesh_and_predict, fit_mesh_predict_schema
from nexde import load_model, mesh_operator_solver
from nexde._meshgraph import _coarse_levels
from nexde.mesh import _mesh_edges

from test_mesh_operator import tetrahedra, triangles


def frame(dimensions, reflection):
    matrix, _ = np.linalg.qr(np.random.default_rng(813).normal(size=(dimensions, dimensions)))
    if (np.linalg.det(matrix) < 0) != reflection:
        matrix[:, 0] *= -1
    return matrix


@pytest.mark.parametrize("dimensions", [2, 3])
@pytest.mark.parametrize("levels", [1, 4])
def test_rigid_motion_permutations_and_batching(dimensions, levels):
    axes = tuple("xyz"[:dimensions])
    inputs, outputs = tuple("f"+axis for axis in axes), tuple("u"+axis for axis in axes)
    model = MeshOperator(axes, ("g", *inputs), (outputs[0], "p", *outputs[1:]),
                         width=7, graph_levels=levels, seed=326,
                         equivariance={"vector_inputs": (inputs,), "vector_outputs": (outputs,)})
    rng = np.random.default_rng(217)
    meshes = (triangles(5, 6, 74), triangles(6, 7, 76)) if dimensions == 2 else (tetrahedra(3), tetrahedra(4))
    # Jitter the geometry without changing connectivity, so the hierarchy actually contracts short edges.
    meshes = [SimplexMesh(mesh.vertices + rng.uniform(-.018, .018, mesh.vertices.shape), mesh.cells) for mesh in meshes]
    before, after, transforms, orders = [], [], [], []
    for mesh, reflection in zip(meshes, (False, True)):
        count = len(mesh.vertices)
        matrix = frame(dimensions, reflection)
        order = rng.permutation(count)
        vectors = rng.normal(0., .35, (count, dimensions))
        scalar = rng.normal(0., .35, count)
        rotated = mesh.vertices[order] @ matrix.T + np.arange(1, dimensions+1)*.8
        cells = np.argsort(order)[mesh.cells[::-1, ::-1]]
        before.append(MeshData(mesh, {"g": scalar, **dict(zip(inputs, vectors.T))}))
        after.append(MeshData(SimplexMesh(rotated, cells), {"g": scalar[order], **dict(zip(inputs, (vectors[order] @ matrix.T).T))}))
        transforms.append(matrix)
        orders.append(order)
    for original, actual, rotated, matrix, order in zip(model.predict(before), model.predict(after), after, transforms, orders):
        indices = [model.fields.index(name) for name in outputs]
        assert np.linalg.norm(original[:, indices]) > .1
        np.testing.assert_allclose(actual[:, indices], original[order][:, indices] @ matrix.T, atol=3e-12)
        np.testing.assert_allclose(actual[:, 1], original[order, 1], atol=3e-12)
        np.testing.assert_allclose(actual, model.predict(rotated), atol=3e-12)
    if levels > 1:
        edges, _ = _mesh_edges(meshes[0])
        mass = np.ones(len(meshes[0].vertices))
        assert _coarse_levels(meshes[0].vertices, edges, mass, levels, equivariant=True)


@pytest.mark.parametrize("geometry_dtype", ["float64", "float32"])
def test_symmetric_nearest_ties_and_scalar_or_geometry_vectors(geometry_dtype):
    vertices = np.asarray([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=geometry_dtype)
    mesh = SimplexMesh(vertices, [[0, 1, 2], [0, 2, 3]])
    sine, cosine = np.sin(.73), np.cos(.73)
    matrix = np.asarray(((cosine, -sine), (sine, cosine)))
    rotated = SimplexMesh((mesh.vertices @ matrix.T + [2.37, -1.91]).astype(geometry_dtype), mesh.cells)
    edges, _ = _mesh_edges(mesh)
    for geometry in (mesh, rotated):
        assert not _coarse_levels(geometry.vertices, edges, np.ones(4), 4, equivariant=True)
    data = MeshData(mesh)
    moved = MeshData(rotated)
    scalar = MeshOperator(("x","y"), (), graph_levels=4, seed=6, equivariance={})
    tolerance = 2e-13 if geometry_dtype == "float64" else 5e-7
    np.testing.assert_allclose(scalar.predict(moved), scalar.predict(data), atol=tolerance)
    vector = MeshOperator(("x","y"), (), ("u","v"), graph_levels=4, seed=6,
                          equivariance={"vector_outputs": (("u","v"),)})
    values = vector.predict(data)
    assert np.linalg.norm(values) > .1
    np.testing.assert_allclose(vector.predict(moved), values @ matrix.T, atol=tolerance)


def test_covariant_readout_adjoint_with_two_vector_groups_and_mixed_derivatives():
    rng = np.random.default_rng(654)
    mesh = triangles(5, 6, 227)
    x, y = mesh.vertices.T
    data = MeshData(mesh, {"fx": x*y, "fy": .5*x+.3*y, "gx": y**2+.2, "gy": x**2-.4*y})
    model = MeshOperator(("x","y"), ("fx","fy","gx","gy"), ("u","p","v","s","t"), width=6, layers=2,
                         graph_levels=4, seed=661, equivariance={"vector_inputs": (("fx","fy"), ("gx","gy")),
                                                               "vector_outputs": (("u","v"), ("s","t"))})
    u, p, v, s, t, fx, fy, gx, gy = map(field, range(9))
    term = Term(model.training_points(data), (u.d(0, 1) + s - fx.d(1), p + v.d(0) - fy,
                                               s*t + gx - gy, t.d(1, 1) - s), sample_weights=np.linspace(.2, 1., len(x)))
    trainer = Trainer(model, (term,))
    loss, gradient = trainer.loss_and_gradient()
    assert loss == pytest.approx(trainer.loss(), rel=2e-14)
    state = model._state()
    directions = tuple(rng.normal(size=parameter.shape) for parameter in state)
    epsilon = 1e-6
    model._set_state(tuple(p0 + epsilon*d for p0, d in zip(state, directions)))
    high = trainer.loss()
    model._set_state(tuple(p0 - epsilon*d for p0, d in zip(state, directions)))
    low = trainer.loss()
    model._set_state(state)
    exact = sum(float(np.sum(g*d)) for g, d in zip(gradient, directions))
    assert exact == pytest.approx((high-low)/(2*epsilon), abs=3e-9, rel=2e-7)
    assert all(np.linalg.norm(g) > 1e-6 for g in gradient[-4:])


@pytest.mark.parametrize("symmetry,match", [
    ({"vector_inputs": [("fx",)]}, "name 2 fields"),
    ({"vector_outputs": [("u","missing")]}, "name 2 fields"),
    ({"vector_outputs": [("u","v"), ("v","u")]}, "distinct across"),
    ({"scalars": ["s"]}, "only vector_inputs and vector_outputs"),
    ({"vector_inputs": "fx"}, "array of vector groups"),
])
def test_validate_vector_groups_while_building_solver(symmetry, match):
    with pytest.raises(ValueError, match=match):
        mesh_operator_solver(("x","y"), ("fx","fy"), fields=("u","v"), equivariance=symmetry)


def test_absolute_position_encoding_conflicts_with_equivariance():
    with pytest.raises(ValueError, match="require positional_encoding=False"):
        MeshOperator(("x","y"), (), equivariance={}, positional_encoding=True)
    assert MeshOperator(("x","y"), ()).positional_encoding


def equivariant_request():
    mesh = {"vertices": [[0.,0.],[.92,.05],[1.,1.],[.04,1.08],[.49,.56]],
            "cells": [[0,1,4],[1,2,4],[2,3,4],[3,0,4]]}
    vertices = np.asarray(mesh["vertices"])

    def sample(matrix, offset, amplitude):
        geometry = {"vertices": (vertices @ matrix.T + offset).tolist(), "cells": mesh["cells"]}
        scalar = .25 + .1*amplitude*vertices[:, 0]
        values = ((vertices-.2)*amplitude) @ matrix.T
        return {"mesh": geometry, "inputs": {"fx":values[:,0].tolist(), "g":scalar.tolist(), "fy":values[:,1].tolist()},
                "observations": {"u":(.7*values[:,0]).tolist(), "p":(.35*scalar).tolist(), "v":(.7*values[:,1]).tolist()}}

    train = [sample(np.eye(2), [0.,0.], a) for a in (.4,.9,-.3)]
    target = sample(frame(2, False), [2.,-1.], .55)
    return {"problem": {"coordinates":["x","y"], "input_fields":["fx","g","fy"], "fields":["u","p","v"],
                        "equations":["u - .7*fx","v - .7*fy","p - .35*g"], "width":5, "layers":1,
                        "equivariance":{"vector_inputs":[["fx","fy"]],"vector_outputs":[["u","v"]]},
                        "activation":"identity", "graph_levels":3},
            "train":train, "inputs":target, "validation":target,
            "training":{"optimizer":"lbfgs","steps":1800,"seed":882,"accuracy_target":.002}}


def test_equivariant_python_and_cli_share_a_vector_request(tmp_path):
    from jsonschema import validate

    request = equivariant_request()
    validate(request, fit_mesh_predict_schema())
    direct = json.loads(json.dumps(fit_mesh_and_predict(**request)))
    assert direct["report"]["validation"]["target_met"]
    assert direct["report"]["equivariance"] == request["problem"]["equivariance"]
    path = tmp_path / "equivariant.json"
    path.write_text(json.dumps(request))
    command = [sys.executable, "-m", "nexde", "fit-mesh-predict", str(path)]
    cli = json.loads(subprocess.check_output(command))
    np.testing.assert_array_equal(cli["values"], direct["values"])


def test_equivariant_checkpoint_preserves_optimizer_and_rejects_different_vector_layout(tmp_path):
    request = equivariant_request()

    def data(payload):
        return MeshData(SimplexMesh(**payload["mesh"]), payload["inputs"], payload["observations"])

    train = list(map(data, request["train"]))
    validation = data(request["validation"])
    solver = mesh_operator_solver(**request["problem"])
    settings = {"validation": validation, "seed": 307, "optimizer": "adam", "lr": .003}
    fit = solver.fit(train, 10, **settings)
    path = tmp_path / "equivariant.npz"
    fit.save(path)
    restored = load_model(path)
    assert restored.equivariance == fit.model.equivariance
    np.testing.assert_array_equal(restored.predict(validation), fit.predict(validation))
    resumed = solver.fit(train, 7, resume=path, **settings)
    uninterrupted = solver.fit(train, 17, **settings)
    assert resumed.report["steps"] == uninterrupted.report["steps"] == 17
    np.testing.assert_array_equal(resumed.predict(validation), uninterrupted.predict(validation))
    wrong = mesh_operator_solver(**{**request["problem"], "equivariance": {"vector_inputs": [["fy","fx"]],
                                                                            "vector_outputs": [["u","v"]]}})
    with pytest.raises(ValueError, match="checkpoint mesh architecture differs"):
        wrong.fit(train, 1, resume=path, **settings)
