from dataclasses import replace

import numpy as np
import pytest

from nexde import MeshCondition, MeshData, MeshOperator, SimplexMesh, device_info, load_model, mesh_operator_solver
from nexde._fourier import grid_plan
from nexde._meshgraph import _MeshDerivatives, _moving_space_time_stencils
from nexde.mesh_operator import _condition_data

from test_mesh_equivariance import frame
from test_mesh_operator import tetrahedra, triangles


def motion(mesh, times):
    points = mesh.vertices
    dims = points.shape[1]
    shear = np.roll(points, 1, axis=1) * points
    return np.stack([points * (1 + .16*t) + .19*t*t*np.arange(1, dims+1) + .08*np.sin(2*t)*shear
                     for t in times])


def passthrough(axes, device="cpu", dtype=None):
    options = {"time_axis": "t", "width": 1, "layers": 1, "activation": "identity",
               "positional_encoding": False, "device": device, "dtype": dtype}
    shape = MeshOperator(axes, ("f",), **options)
    parameters = [np.zeros_like(value) for value in shape.host_parameters()]
    parameters[0][0, 0] = parameters[-2][0, 0] = 1.
    return MeshOperator(axes, ("f",), parameters=parameters, **options)


@pytest.mark.parametrize("dims", [2, 3])
def test_moving_mesh_physical_time_partials_and_transpose(dims):
    axes = tuple("xyz"[:dims])
    mesh = triangles(5, 6, 71) if dims == 2 else tetrahedra(4)
    other = triangles(4, 5, 32) if dims == 2 else tetrahedra(3)
    times, other_times = np.array([0., .11, .32, .55, .87, 1.01]), np.array([0., .20, .41, .65, .94])
    vertices = motion(mesh, times)

    def values(points, t):
        x, y = points[..., 0], points[..., 1]
        t = t[:, None]
        return (1+t+t*t+t**3)*x*y+t*t*y+x*x

    moving = MeshData(mesh, {"f": values(vertices, times)}, times=times, frame_vertices=vertices)
    fixed = MeshData(other, {"f": values(other.vertices, other_times)}, times=other_times)
    model = passthrough(axes)
    batch = model.training_points((moving, fixed))
    x, y, time, data = batch.points[:, [0, 1, dims, dims+1]].T
    expected = {(): data, (dims,): (1+2*time+3*time*time)*x*y+2*time*y,
                (dims, dims): (2+6*time)*x*y+2*y, (dims, dims, dims): 6*x*y,
                (0, 1, dims): 1+2*time+3*time*time, (0, 0): 2+np.zeros_like(x),
                (1, dims, dims): (2+6*time)*x+2}
    actual = model.derivatives((moving, fixed), expected)
    for key, known in expected.items():
        row = np.concatenate([item.reshape(-1) for item in actual[key]])
        np.testing.assert_allclose(row, known, atol=3e-9, rtol=1e-10)
    # A finite difference along the moving vertices would report a different time derivative.
    assert np.linalg.norm(vertices[-1] - vertices[0]) > .5
    assert np.max(np.abs((moving.inputs["f"][1]-moving.inputs["f"][0])/times[1]
                         - expected[(dims,)][:len(mesh.vertices)])) > .2

    plan = grid_plan(expected, dims+1)
    stencil = _moving_space_time_stencils(batch, plan, dims, None, 4)
    op = _MeshDerivatives(batch, plan, model.backend, None, 4, prescribed=data[:, None], stencils=stencil)
    np.testing.assert_array_equal(op.fixed, op.forward(data[:, None]))
    rng = np.random.default_rng(219)
    field = rng.normal(size=(len(batch), 2))
    cotangent = rng.normal(size=(len(plan.keys), len(batch), 2))
    assert np.vdot(op.forward(field), cotangent) == pytest.approx(np.vdot(field, op.pullback(cotangent)), rel=4e-12)


@pytest.mark.parametrize("route", ["metal", "cuda-xla"])
def test_moving_mesh_partials_use_accelerator(route):
    if not device_info(route)["available"]:
        pytest.skip(f"{route} is unavailable")
    points = triangles(4, 5, 58)
    times = np.array([0., .2, .5, .74, 1.])
    vertices = motion(points, times)
    x, y = vertices.transpose(2, 0, 1)
    data = MeshData(points, {"f": x*y*(1+times[:, None])}, times=times, frame_vertices=vertices)
    model = passthrough(("x", "y"), route, "float32")
    assert model.backend.device == route
    actual = model.derivatives(data, [(), (2,), (0, 2)])
    for key, expected in {(): data.inputs["f"], (2,): x*y, (0, 2): y}.items():
        np.testing.assert_allclose(actual[key][..., 0], expected, atol=3e-4, rtol=4e-4)


@pytest.mark.parametrize("dims", [2, 3])
@pytest.mark.parametrize("levels", [1, 3])
def test_moving_graph_equivariance_and_temporal_displacement(dims, levels):
    axes = tuple("xyz"[:dims])
    force = tuple("f"+axis for axis in axes)
    velocity = tuple("u"+axis for axis in axes)
    mesh = triangles(5, 5, 91) if dims == 2 else tetrahedra(3)
    times = np.array([0., .22, .58, 1.])
    vertices = mesh.vertices[None, ...] + times[:, None, None]*np.linspace(.2, .5, dims)
    vectors = np.random.default_rng(319).normal(size=(len(times), len(mesh.vertices), dims))
    inputs = dict(zip(force, vectors.transpose(2, 0, 1)))
    transform = frame(dims, reflection=True)
    shift = np.arange(1, dims+1)*1.43
    moved = SimplexMesh(mesh.vertices @ transform.T + shift, mesh.cells)
    turned = dict(zip(force, (vectors @ transform.T).transpose(2, 0, 1)))
    data = MeshData(mesh, inputs, times=times, frame_vertices=vertices)
    rotated = MeshData(moved, turned, times=times, frame_vertices=vertices @ transform.T + shift)
    model = MeshOperator(axes, force, ("p", *velocity), time_axis="t", width=5, graph_levels=levels,
                         equivariance={"vector_inputs": (force,), "vector_outputs": (velocity,)})
    first, second, stationary = model.predict((data, rotated, replace(data, frame_vertices=None)))
    np.testing.assert_allclose(second[..., 0], first[..., 0], atol=3e-11)
    np.testing.assert_allclose(second[..., 1:], first[..., 1:] @ transform.T, atol=3e-11)
    assert np.max(abs(first-stationary)) > 1e-4


def test_moving_mesh_updates_volume_boundary_and_normals():
    mesh = SimplexMesh([[0., 0.], [1., 0.], [0., 1.]], [[0, 1, 2]])
    times = [0., .25, 1.]
    vertices = np.array([mesh.vertices, [[0., 0.], [2., 0.], [0., 2.]], [[0., 0.], [3., 3.], [0., 3.]]])
    selected = int(np.flatnonzero(np.all(np.sort(mesh.boundary_facets, axis=1) == [0, 1], axis=1))[0])
    data = MeshData(mesh, times=times, frame_vertices=vertices, boundary_tags={"side": [selected]})
    model = MeshOperator(("x", "y"), (), time_axis="t")
    batch = model.training_points(data)
    trapezoids = np.array([.125, .5, .375])
    measures = trapezoids * [1., 4., 9.]
    np.testing.assert_allclose(batch.frame_weights, measures/measures.sum())
    weights, normals = zip(*_condition_data(batch, "side", True, None))
    surface = trapezoids * [1., 2., 3*np.sqrt(2.)]
    np.testing.assert_allclose([row.sum() for row in weights], surface/surface.sum())
    np.testing.assert_allclose(np.asarray(normals)[:, 0], [[0., -1.], [0., -1.], [2**-.5, -2**-.5]])
    start = _condition_data(batch, "side", True, "initial")
    final = _condition_data(batch, "side", True, "final")
    np.testing.assert_array_equal([row.sum() for row, _ in start], [1., 0., 0.])
    np.testing.assert_array_equal([row.sum() for row, _ in final], [0., 0., 1.])


def test_moving_mesh_rejects_invalid_frames_and_checkpoint_changes(tmp_path):
    mesh = triangles(4, 5, 63)
    times = np.array([0., .19, .58, 1.])
    vertices = motion(mesh, times)
    f = .2+.3*vertices[..., 0]
    data = MeshData(mesh, {"f": f}, times=times, frame_vertices=vertices)
    solver = mesh_operator_solver(("x", "y"), ("f",), "D(u,t)-1", time_axis="t", width=5, graph_levels=3,
                                  conditions=[MeshCondition.initial("u-f")])
    first = solver.fit(data, 5, seed=185)
    path = tmp_path / "moving.npz"
    first.save(path)
    np.testing.assert_array_equal(load_model(path).predict(data), first.predict(data))
    resumed = solver.fit(data, 4, resume=path)
    full = solver.fit(data, 9, seed=185)
    assert resumed.report["steps"] == 9 and resumed.report["moving_meshes"] == 1
    np.testing.assert_array_equal(resumed.predict(data), full.predict(data))
    changed = vertices.copy()
    changed[-1, :, 0] += .015
    with pytest.raises(ValueError, match="objective"):
        solver.fit(replace(data, frame_vertices=changed), 2, resume=path)
    with pytest.raises(ValueError, match="frame_vertices needs shape"):
        first.predict(replace(data, frame_vertices=vertices[:-1]))
    with pytest.raises(ValueError, match="stencil_degree 1.*order 2"):
        small = MeshOperator(("x", "y"), ("f",), time_axis="t", stencil_degree=1)
        small.derivatives(data, [(0, 2)])
    with pytest.raises(ValueError, match="declared time axis"):
        MeshOperator(("x", "y"), ("f",)).predict(replace(data, times=None))
    inverted = vertices.copy()
    inverted[-1, :, 0] *= -1
    with pytest.raises(ValueError, match="frame 3 changes the orientation"):
        first.predict(replace(data, frame_vertices=inverted))
