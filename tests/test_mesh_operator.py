from array import array
from itertools import permutations
import json
import subprocess
import sys

import numpy as np
import pytest

from nexde import (Loss, MeshCondition, MeshData, MeshOperator, SimplexMesh, Term, Trainer, coefficient, field,
                   device_info, fit_mesh_and_predict, fit_mesh_predict_schema, load_model, mesh_operator_solver,
                   residual_values)
from nexde import _meshgraph
from nexde.backend import Backend


def triangles(nx, ny, seed):
    rng = np.random.default_rng(seed)
    points = np.moveaxis(np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 1, ny), indexing="ij"), 0, -1)
    points[1:-1, 1:-1] += rng.uniform(-.16, .16, (nx-2, ny-2, 2)) / [nx-1, ny-1]
    cells = []
    for i in range(nx-1):
        for j in range(ny-1):
            a, b = i*ny+j, (i+1)*ny+j
            if rng.random() < .5:
                cells.extend(((a, b, b+1), (a, b+1, a+1)))
            else:
                cells.extend(((a, b, a+1), (b, b+1, a+1)))
    return SimplexMesh(points.reshape(-1, 2), cells)


def tetrahedra(size):
    points = np.column_stack([x.reshape(-1) for x in np.meshgrid(*([np.linspace(0, 1, size)]*3), indexing="ij")])
    cells = []
    for origin in np.ndindex(*(size-1,)*3):
        for axes in permutations(np.eye(3, dtype=int)):
            corners = np.vstack((origin, origin + np.cumsum(axes, axis=0)))
            cells.append(np.ravel_multi_index(corners.T, (size,)*3))
    return SimplexMesh(points, cells)


def identity(axes, graph_levels=1):
    options = {"width": 1, "layers": 1, "activation": "identity", "positional_encoding": False,
               "graph_levels": graph_levels}
    shape = MeshOperator(axes, ("f",), **options)
    parameters = [np.zeros_like(p) for p in shape.host_parameters()]
    parameters[0][0, 0] = parameters[-2][0, 0] = 1.
    return MeshOperator(axes, ("f",), parameters=parameters, **options)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_cuda_mesh_loss_reuses_adam_without_advancing_state(dtype, monkeypatch):
    if not device_info("cuda-xla", dtype=dtype)["available"]:
        pytest.skip("CUDA XLA is unavailable")
    model = MeshOperator(("x", "y"), ("f",), width=4, layers=1, device="cuda-xla", dtype=dtype)
    mesh = triangles(4, 4, 52)
    batch = model.training_points(MeshData(mesh, {"f": mesh.vertices[:, 0]}))
    equation = field(0).d(0) - field(1)
    trainer = Trainer(model, (Term(batch, equation),), optimizer="adam")
    expected, _ = trainer.loss_and_gradient()
    with model.backend.scope():
        eager = trainer.groups[0].loss(model.parameters)
        eager = float(model.backend.host(eager))
    assert expected == pytest.approx(eager, rel=2e-6, abs=1e-9)

    def state():
        blocks = (*model._state(), *trainer.m, *trainer.v)
        return tuple(model.backend.host(value) for value in blocks)

    def unexpected(*args):
        pytest.fail("loss used the wrong evaluation path")

    before = state()
    with monkeypatch.context() as patch:
        patch.setattr(trainer.groups[0], "loss", unexpected)
        assert trainer.loss() == expected
    assert trainer.iteration == 0
    for old, current in zip(before, state(), strict=True):
        np.testing.assert_array_equal(old, current)

    trainer.fit(3, record_every=3)
    expected = trainer.loss()
    trainer.replace_terms((Term(batch, equation, weight=2.),))
    assert trainer.loss() == pytest.approx(2*expected, rel=2e-6, abs=1e-9)
    assert trainer.iteration == 3

    custom = Loss("scaled-square", lambda r, xp: (xp.mean(r*r), 2*r/r.shape[0]))
    trainer.replace_terms((Term(batch, equation, loss=custom),))
    monkeypatch.setattr(trainer, "_gradient_arrays", unexpected)
    assert trainer.loss() == pytest.approx(expected, rel=2e-6, abs=1e-9)


def test_mesh_derivatives_are_polynomial_exact_on_ragged_batches():
    model = identity(("x", "y"))
    meshes = (triangles(5, 7, 13), triangles(6, 5, 42))
    data = []
    for mesh in meshes:
        x, y = mesh.vertices.T
        data.append(MeshData(mesh, {"f": 1 + x + 2*x*x + 3*x*y - 5*y*y}))
    jets = model.derivatives(data, ((), (0,), (1,), (0, 0), (1, 0), (1, 1)))
    for i, mesh in enumerate(meshes):
        x, y = mesh.vertices.T
        assert jets[()][i].shape == (len(x), 1)
        np.testing.assert_array_equal(jets[()][i][:, 0], data[i].inputs["f"])
        np.testing.assert_allclose(jets[(0,)][i][:, 0], 1 + 4*x + 3*y, atol=5e-12)
        np.testing.assert_allclose(jets[(1,)][i][:, 0], 3*x - 10*y, atol=5e-12)
        for key, expected in { (0, 0): 4, (0, 1): 3, (1, 1): -10 }.items():
            np.testing.assert_allclose(jets[key][i][:, 0], expected, atol=5e-12)
    residual, = residual_values(model, data, field().d(0, 1) - 3.)
    np.testing.assert_allclose(residual, 0, atol=5e-12)


@pytest.mark.parametrize("graph_levels", [1, 4])
def test_tetrahedral_mesh_mixed_derivatives_and_stencil_errors(graph_levels):
    model = identity(("x", "y", "z"), graph_levels)
    mesh = tetrahedra(4)
    x, y, z = mesh.vertices.T
    data = MeshData(mesh, {"f": 1 + x*y - 2*x*z + 4*y*z + 3*z*z})
    for key, expected in { (0, 1): 1., (0, 2): -2., (1, 2): 4., (2, 2): 6. }.items():
        np.testing.assert_allclose(model.derivatives(data, [key])[key], expected, atol=2e-12)
    small = MeshData(tetrahedra(2), {"f": np.ones(8)})
    with pytest.raises(ValueError, match="degree-2 derivative stencil needs more vertices"):
        model.derivatives(small, [(0, 1)])


def test_mesh_cubic_stencils_expand_through_unequal_neighborhoods():
    mesh = triangles(22, 19, 721)
    x, y = mesh.vertices.T
    data = MeshData(mesh, {"f": x**3 + x*x*y - 4*x*y*y + 3*y**3})
    jets = identity(("x", "y")).derivatives(data, ((0, 0, 1), (0, 1, 1), (1, 1, 1)))
    for key, value in (((0, 0, 1), 2), ((0, 1, 1), -8), ((1, 1, 1), 18)):
        np.testing.assert_allclose(jets[key][:, 0], value, rtol=0., atol=1e-9)


def test_mesh_operator_accepts_unsigned_cell_indices():
    mesh = triangles(5, 6, 704)
    values = mesh.vertices @ [.5, -.2]
    model = MeshOperator(("x", "y"), ("f",), width=6, layers=2, seed=14)
    signed = MeshData(mesh, {"f": values})
    unsigned = MeshData(SimplexMesh(mesh.vertices, mesh.cells.astype(np.uint64)), {"f": values})
    np.testing.assert_array_equal(model.predict(signed), model.predict(unsigned))


@pytest.mark.parametrize("graph_levels", [1, 3])
def test_message_blocks_preserve_shared_residual_loss_and_gradient(monkeypatch, graph_levels):
    model = MeshOperator(("x", "y"), ("f",), ("u", "v"), width=7, layers=2, seed=571,
                         coefficients={"k": .42}, graph_levels=graph_levels)
    data = [MeshData(mesh, {"f": mesh.vertices @ [.35, -.22]})
            for mesh in (triangles(7, 6, 81), triangles(8, 8, 83), triangles(8, 6, 87))]
    batch = model.training_points(data)
    u, v, f = map(field, range(3))
    physics = (u.d(0, 1) + coefficient("k")*v - f, v.d(1) + u*v)
    weighted = Term(batch, physics, sample_weights=np.arange(1, len(batch)+1.))
    observations = Term(batch, u - f, weight=.4)
    monkeypatch.setattr(_meshgraph, "_cpu_edge_block", lambda model: None)
    whole = Trainer(model, (weighted, observations))
    prediction = model.predict(data)
    loss, gradients = whole.loss_and_gradient()

    monkeypatch.setattr(_meshgraph, "_cpu_edge_block", lambda model: 290)
    blocked = Trainer(model, (weighted, observations))
    assert [b for _, b, _ in blocked.groups[0].operator.messages] == list(batch.offsets[1:])
    for expected, actual in zip(prediction, model.predict(data)):
        np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)
    blocked_loss, blocked_gradients = blocked.loss_and_gradient()
    assert blocked_loss == pytest.approx(loss, rel=1e-12)
    for expected, actual in zip(gradients, blocked_gradients):
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("graph_levels", [1, 4])
def test_message_passing_is_permutation_equivariant_and_batch_independent(graph_levels):
    mesh = triangles(7, 5, 63)
    expected = mesh.vertices @ [-.5, .4]
    data = MeshData(mesh, {"f": expected})
    rng = np.random.default_rng(92)
    order = rng.permutation(len(expected))
    permuted = SimplexMesh(mesh.vertices[order], np.argsort(order)[mesh.cells[::-1]])
    model = MeshOperator(("x", "y"), ("f",), ("u", "v"), width=6, layers=2, seed=55, graph_levels=graph_levels)
    alone = model.predict(data)
    first, second = model.predict([data, MeshData(permuted, {"f": expected[order]})])
    np.testing.assert_allclose(first, alone, atol=1e-14)
    np.testing.assert_allclose(second, alone[order], atol=1e-14)
    uniform = model.predict(MeshData(mesh, {"f": np.zeros(len(expected))}))
    assert np.linalg.norm(first - uniform) > .05
    changed = expected.copy()
    changed[0] += .6
    influenced = np.max(np.abs(model.predict(MeshData(mesh, {"f": changed})) - alone), axis=1)
    assert np.any(influenced[1:] > 1e-6)


@pytest.mark.parametrize("device", ["cpu-xla", "cuda-xla"])
def test_xla_multiscale_mesh_matches_host_predictions_and_gradients(device, monkeypatch):
    dtype = "float64" if device == "cpu-xla" else "float32"
    if not device_info(device, dtype=dtype)["available"]:
        pytest.skip(f"{device} is unavailable")
    axes = ("x", "y")
    options = dict(fields=("u", "v"), width=12, layers=2, graph_levels=3, dtype=dtype, coefficients={"k": .42})
    parameters = list(MeshOperator(axes, ("f",), seed=573, **options).host_parameters())
    parameters[3][:] = np.linspace(-.13, .21, options["width"])
    data = [MeshData(mesh, {"f": mesh.vertices @ [.35, -.22] + .19 * np.prod(mesh.vertices, axis=1)})
            for mesh in (triangles(7, 6, 81), triangles(8, 8, 83), triangles(8, 6, 87))]
    u, v, f = map(field, range(3))
    physics = (u.d(0, 1) + coefficient("k")*v - f.d(0, 1), v.d(1) + u*v - f.d(0))

    def build(route):
        model = MeshOperator(axes, ("f",), parameters=parameters, device=route, **options)
        batch = model.training_points(data)
        terms = (Term(batch, physics, sample_weights=np.arange(1, len(batch)+1.)),
                 Term(batch, u - f, weight=.4))
        return Trainer(model, terms, compile=route != "cpu")

    host = build("cpu")
    expected_predictions = host.model.predict(data)
    expected_loss, expected_gradients = host.loss_and_gradient()
    # Exercise the tiled XLA path and the prescribed-field fallback without a C extension.
    monkeypatch.setattr(_meshgraph, "_XLA_CPU_EDGE_BLOCK_BYTES", 16 * 1024)
    monkeypatch.setattr(_meshgraph, "_mesh_stencil_forward", None)
    candidate = build(device)
    graphs = candidate.groups[0].operator.messages
    if device == "cpu-xla":
        assert len(graphs) > 1
    else:
        assert graphs[0][2].fold_edge_input
    tolerance = {"rtol": 2e-12, "atol": 2e-12} if dtype == "float64" else {"rtol": 6e-5, "atol": 1e-5}
    for actual, expected in zip(candidate.model.predict(data), expected_predictions):
        np.testing.assert_allclose(actual, expected, **tolerance)
    loss, gradients = candidate.loss_and_gradient()
    np.testing.assert_allclose(loss, expected_loss, **tolerance)
    for actual, expected in zip(gradients, expected_gradients):
        np.testing.assert_allclose(actual, expected, **tolerance)


def test_cuda_mesh_row_sum_handles_empty_and_unbalanced_rows():
    if not device_info("cuda-xla")["available"]:
        pytest.skip("CUDA XLA is unavailable")
    backend = Backend("cuda-xla", "float32")
    with backend.scope():
        for groups, padded in (([1, 0, 0, 1, 1, 3, 3, 3, 4, 4, 4], True), ([0] * 16 + [2], False)):
            indices = np.array(groups)
            sum_rows = _meshgraph._RowSum(indices, 5, backend)
            assert (sum_rows.gather is not None) is padded
            values = np.arange(len(groups)*2, dtype=np.float32).reshape(-1, 2)
            result = backend.compile(sum_rows, True)(backend.array(values))
            expected = np.zeros((5, 2), dtype=values.dtype)
            np.add.at(expected, indices, values)
            np.testing.assert_array_equal(backend.host(result), expected)


def test_hierarchy_extends_the_receptive_field_within_each_connected_mesh():
    left = triangles(20, 4, 886)
    right = triangles(6, 4, 887)
    vertices = np.vstack((left.vertices, right.vertices + [2., 0.]))
    cells = np.vstack((left.cells, right.cells + len(left.vertices)))
    mesh = SimplexMesh(vertices, cells)
    unchanged = MeshData(mesh, {"f": np.zeros(len(vertices))})
    forcing = np.zeros_like(unchanged.inputs["f"])
    forcing[0] = 1.
    perturbed = MeshData(mesh, {"f": forcing})

    def influence(levels):
        options = {"width": 1, "layers": 2, "activation": "identity", "positional_encoding": False,
                   "graph_levels": levels}
        prototype = MeshOperator(("x", "y"), ("f",), **options)
        parameters = [np.zeros_like(part) for part in prototype.host_parameters()]
        parameters[0][0, 0] = parameters[-2][0, 0] = 1.
        for layer in range(2):
            parameters[4+6*layer][0, 0] = parameters[8+6*layer][0, 0] = 1.
        operator = MeshOperator(("x", "y"), ("f",), **options, parameters=parameters)
        return (operator.predict(perturbed) - operator.predict(unchanged))[:, 0]

    fine = influence(1)
    coarse = influence(4)
    assert np.count_nonzero(coarse) > np.count_nonzero(fine)
    assert np.all(coarse[len(left.vertices):] == 0)


@pytest.mark.parametrize("invalid", [0, True, 1.5])
def test_graph_levels_requires_a_positive_integer(invalid):
    import jsonschema

    with pytest.raises(ValueError, match="graph_levels must be a positive integer"):
        MeshOperator(("x", "y"), ("f",), graph_levels=invalid)
    request = _mesh_request()
    request["problem"]["graph_levels"] = invalid
    with pytest.raises(jsonschema.ValidationError, match="minimum|integer"):
        jsonschema.validate(request, fit_mesh_predict_schema())


@pytest.mark.parametrize("activation", ["tanh", "sigmoid"])
@pytest.mark.parametrize("graph_levels", [1, 3])
def test_native_graph_adjoint_matches_a_finite_difference(activation, graph_levels):
    rng = np.random.default_rng(845)
    mesh = triangles(5, 6, 94)
    x, y = mesh.vertices.T
    data = MeshData(mesh, {"f": x*y + .3*x})
    model = MeshOperator(("x", "y"), ("f",), width=5, layers=2, seed=591, coefficients={"k": .42},
                         activation=activation, graph_levels=graph_levels)
    batch = model.training_points(data)
    u, f, k = field(), field(1), coefficient("k")
    trainer = Trainer(model, [Term(batch, (k*u.d(0,1)-f.d(0), u.d(1)+u*u), weight=.6),
                              Term(batch, u-x, sample_weights=np.linspace(.01, 1., len(x)))])
    loss, gradient = trainer.loss_and_gradient()
    assert loss == pytest.approx(trainer.loss(), rel=2e-14)
    state = model._state()
    directions = tuple(rng.normal(size=p.shape) for p in state)
    expected = sum(float(np.sum(g*d)) for g, d in zip(gradient, directions))
    delta = 1e-6
    model._set_state(tuple(p+delta*d for p, d in zip(state, directions)))
    hi = trainer.loss()
    model._set_state(tuple(p-delta*d for p, d in zip(state, directions)))
    lo = trainer.loss()
    model._set_state(state)
    assert expected == pytest.approx((hi-lo)/(2*delta), rel=2e-7, abs=2e-9)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_cpu_graph_reduction_matches_the_array_fallback(dtype, monkeypatch):
    backend = Backend("cpu", dtype)
    groups = np.array([2, 1, 1, 4, 1, 2])
    values = np.arange(36, dtype=dtype).reshape(6, 6)[:, ::2]
    expected = np.zeros((6, 3), dtype=dtype)
    np.add.at(expected, groups, values)
    actual = _meshgraph._RowSum(groups, 6, backend)(values)
    monkeypatch.setattr(_meshgraph, "_scatter_rows", None)
    fallback = _meshgraph._RowSum(groups, 6, backend)(values)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(fallback, expected)


@pytest.mark.parametrize("format", ["i", "l", "I", "q"])
def test_cpu_mesh_index_buffers(format):
    if _meshgraph._mesh_stencil_forward is None:
        pytest.skip("optional CPU mesh kernels are unavailable")
    send, receive, offsets = (array(format, values) for values in ([0, 1], [1, 0], [0, 1, 2]))
    field = np.array([[5.], [8.]])
    output = np.empty_like(field)
    vertices = np.array([[1., 2.], [3., 4.]])
    edges = np.zeros_like(field)
    weights = np.array([[2.], [-2.]])
    jets = np.empty((2, 2, 1))
    scratch = np.empty_like(field)
    if format in ("I", "q") or send.itemsize != 4:
        for kernel, args in (
            (_meshgraph._scatter_rows, (field, receive, output)),
            (_meshgraph._add_edge_endpoints, (vertices, edges, send, receive)),
            (_meshgraph._mesh_stencil_forward, (field, weights, offsets, receive, jets)),
        ):
            with pytest.raises(TypeError, match="int32 indices"):
                kernel(*args)
        return

    _meshgraph._scatter_rows(field, receive, output)
    np.testing.assert_array_equal(output, [[8.], [5.]])
    _meshgraph._add_edge_endpoints(vertices, edges, send, receive)
    np.testing.assert_array_equal(edges, [[5.], [5.]])
    _meshgraph._sum_edge_endpoints(vertices, edges, send, receive)
    np.testing.assert_array_equal(vertices, [[5., 5.], [5., 5.]])
    _meshgraph._mesh_stencil_forward(field, weights, offsets, receive, jets)
    np.testing.assert_array_equal(jets, [[[5.], [8.]], [[6.], [6.]]])
    _meshgraph._mesh_stencil_pullback(jets, weights, offsets, receive, output, scratch)
    np.testing.assert_array_equal(output, [[-19.], [32.]])
    receive[1] = -1
    with pytest.raises(ValueError, match="outside"):
        _meshgraph._add_edge_endpoints(vertices, edges, send, receive)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_cpu_graph_endpoint_passes_match_array_operations(dtype, monkeypatch):
    device_kernels = ("_add_edge_endpoints", "_sum_edge_endpoints", "_scale_tanh_gradient")
    if any(getattr(_meshgraph, name, None) is None for name in device_kernels):
        pytest.skip("optional CPU mesh kernels are unavailable")
    mesh = triangles(6, 8, 264)
    x, y = mesh.vertices.T
    data = MeshData(mesh, {"f": x*y + .1*x})
    model = MeshOperator(("x", "y"), ("f",), width=5, layers=2, seed=183, dtype=dtype)
    batch = model.training_points(data)
    u = field()
    trainer = Trainer(model, [Term(batch, u.d(0, 1) + .6*u.d(1) + u - field(1))])
    native = model.predict(data)
    native_loss, native_gradient = trainer.loss_and_gradient()
    for name in device_kernels:
        monkeypatch.setattr(_meshgraph, name, None)
    portable_loss, portable_gradient = trainer.loss_and_gradient()
    np.testing.assert_array_equal(native, model.predict(data))
    assert native_loss == portable_loss
    for fast, portable in zip(native_gradient, portable_gradient):
        np.testing.assert_array_equal(fast, portable)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_cpu_mesh_stencil_and_transpose_match_array_path(dtype, monkeypatch):
    if _meshgraph._mesh_stencil_forward is None:
        pytest.skip("optional CPU mesh stencil is unavailable")
    mesh = triangles(9, 8, 254)
    x, y = mesh.vertices.T
    data = MeshData(mesh, {"f": x*y, "g": x*x+y*y})
    model = MeshOperator(("x", "y"), ("f", "g"), ("u", "v"), width=7, layers=2, seed=183, dtype=dtype)
    batch = model.training_points(data)
    u, v, f, g = map(field, range(4))
    problem = [Term(batch, (u.d(0, 1) + v.d(1) + u - f.d(0),
                           v.d(1, 1) + u.d(0, 0) - g))]
    keys = ((), (1,), (0, 1), (1, 1), (0, 0))
    primal = model.derivatives(data, keys)
    loss, gradient = Trainer(model, problem).loss_and_gradient()
    monkeypatch.setattr(_meshgraph, "_mesh_stencil_forward", None)
    portable = model.derivatives(data, keys)
    portable_loss, portable_gradient = Trainer(model, problem).loss_and_gradient()
    tol = 2e-6 if dtype == "float32" else 1e-13
    for key in keys:
        np.testing.assert_allclose(primal[key], portable[key], rtol=tol, atol=tol)
    assert loss == pytest.approx(portable_loss, rel=tol, abs=tol)
    for actual, expected in zip(gradient, portable_gradient):
        np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol)


def test_large_metal_mesh_stencil_and_transpose(monkeypatch):
    if not device_info("metal")["available"]:
        pytest.skip("Apple Metal device required")
    mesh = triangles(64, 64, 756)
    x, y = mesh.vertices.T
    data = MeshData(mesh, {"f": x*y + .25*x*x})
    reference = identity(("x", "y"))
    analytic = MeshOperator(("x", "y"), ("f",), width=1, layers=1, activation="identity",
                            positional_encoding=False, parameters=reference.host_parameters(), device="metal")
    mixed = analytic.derivatives(data, ((0, 1),))[(0, 1)]
    np.testing.assert_allclose(mixed, 1., rtol=0., atol=2e-3)

    fitted = MeshOperator(("x", "y"), ("f",), width=6, layers=2, seed=481, device="metal")
    batch = fitted.training_points(data)
    u = field()
    objective = (Term(batch, .2*u.d(0, 1) + u - field(1)),)
    compiled = Trainer(fitted, objective, optimizer="lbfgs")
    expected_loss, expected_gradient = compiled.loss_and_gradient()
    monkeypatch.setattr(_meshgraph, "_METAL_SEGMENTED_MIN_VERTICES", len(x)+1)
    portable = Trainer(fitted, objective, optimizer="lbfgs")
    actual_loss, actual_gradient = portable.loss_and_gradient()
    assert actual_loss == pytest.approx(expected_loss, rel=5e-5, abs=1e-6)
    for actual, expected in zip(actual_gradient, expected_gradient):
        np.testing.assert_allclose(actual, expected, rtol=8e-4, atol=1e-5)


def _linear_sample(mesh, a=.4, b=-.18):
    x, y = mesh.vertices.T
    exact = a*x + b*y + .12
    exterior = mesh.vertices[mesh.boundary_facets]
    left = np.flatnonzero(np.all(exterior[:, :, 0] == 0, axis=1))
    return MeshData(mesh, {"f":2*exact, "g":np.full(len(exact), -a)}, {"u": exact},
                    boundary_tags={"inlet": left})


@pytest.mark.parametrize("graph_levels", [1, 3])
def test_mesh_solver_roi_normals_held_out_and_checkpoint(tmp_path, graph_levels):
    training = [_linear_sample(triangles(5,6,50)), _linear_sample(triangles(6,5,51), -.18, .43)]
    validation = [_linear_sample(triangles(7,5,56), .25, .37), _linear_sample(triangles(7,6,57), .61, -.38)]
    solver = mesh_operator_solver(("x", "y"), ("f", "g"), "u - .1*(D(u,x,x)+D(u,y,y)) - .5*f",
                                  width=4, layers=1, activation="identity", graph_levels=graph_levels,
                                  conditions=[MeshCondition("N(u)-g", boundary="inlet", weight=1)],
                                  training={"optimizer": "lbfgs", "seed": 5, "accuracy_target": .001})
    schedule = [(201, .5)]
    fit = solver.fit(training, 200, validation=validation, lr_schedule=schedule)
    assert fit.report["validation"]["target_met"]
    prediction = fit.predict(validation)
    assert [a.shape for a in prediction] == [(35, 1), (42, 1)]
    path = tmp_path / "operator.npz"
    fit.save(path)
    restored = load_model(path)
    assert isinstance(restored, MeshOperator) and restored.graph_levels == graph_levels
    for a, b in zip(restored.predict(validation), prediction):
        np.testing.assert_array_equal(a, b)
    next_fit = solver.fit(training, 7, validation=validation, resume=path)
    direct = solver.fit(training, 207, validation=validation, lr_schedule=schedule)
    assert next_fit.report["steps"] == 207
    assert next_fit.report["lr_schedule"] == [[201, .5]]
    assert next_fit.report["next_lr"] == .5
    for a, b in zip(next_fit.predict(validation), direct.predict(validation)):
        np.testing.assert_array_equal(a, b)
    altered = list(training)
    old = training[0].mesh
    cells = old.cells.copy()
    cells[[0, 1]] = cells[[1, 0]]
    altered[0] = MeshData(SimplexMesh(old.vertices, cells), training[0].inputs, training[0].observations,
                          boundary_tags=training[0].boundary_tags)
    with pytest.raises(ValueError, match="objective differs"):
        solver.fit(altered, 3, validation=validation, resume=path)


def _mesh_request():
    mesh = {"vertices": [[0,0],[1,0],[0,1]], "cells": [[0,1,2]]}
    refined = {"vertices": [[0,0],[1,0],[0,1],[.5,.5]], "cells": [[0,1,3],[0,3,2]]}
    square = {"vertices": [[0,0],[1,0],[1,1],[0,1],[.46,.57]], "cells": [[0,1,4],[1,2,4],[2,3,4],[3,0,4]]}
    def sample(geometry, values):
        return {"mesh": geometry, "inputs": {"f": values}, "observations": {"u": values}}
    train = [sample(mesh, row) for row in ([.1,.6,-.2], [-.75,.2,.59], [.91,.12,-.6])]
    train.extend(sample(square, row) for row in ([.23,-.52,.94,.72,.34], [.58,.43,-.39,-.59,.11],
                                                    [-.51,.37,-.41,.84,.83], [.77,-.23,.49,.21,-.1]))
    new = sample(refined, [.34,.21,.49,.18])
    other = sample(mesh, [.21,-.83,.71])
    return {"problem": {"coordinates": ["x","y"], "input_fields": ["f"], "equations": "u-f", "width": 4,
                        "layers":1, "activation":"identity", "positional_encoding": False},
            "train": train, "inputs": [new, other], "validation": [new, other],
            "training": {"optimizer":"lbfgs", "steps":100, "accuracy_target":1e-4, "seed": 882,
                         "stop_on_target": True, "record_every": 5}}


@pytest.mark.parametrize("graph_levels", [1, 3])
def test_mesh_python_cli_schema_and_process_repeats(tmp_path, graph_levels):
    import jsonschema

    request = _mesh_request()
    request["problem"]["graph_levels"] = graph_levels
    request["training"]["lr_schedule"] = [[0, 1], [100, .5]]
    schema = fit_mesh_predict_schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    jsonschema.validate(request, schema)
    path = tmp_path / "mesh.json"
    path.write_text(json.dumps(request))
    direct = fit_mesh_and_predict(**request)
    assert direct["report"]["validation"]["target_met"]
    assert direct["report"]["stopped_on_target"] is True
    assert direct["report"]["lr_schedule"] == [[0, 1], [100, .5]]
    result = subprocess.run([sys.executable, "-m", "nexde", "fit-mesh-predict", str(path)],
                            capture_output=True, text=True, check=True)
    assert json.loads(result.stdout)["values"] == direct["values"]
    result = subprocess.run([sys.executable, "-m", "nexde", "fit-mesh-predict-schema"],
                            capture_output=True, text=True, check=True)
    assert json.loads(result.stdout) == schema
    repeated = fit_mesh_and_predict(**{**request,"training":{**request["training"],"seeds":[882,883],
                                                            "workers":2,"executor":"process"}})
    assert repeated["report"]["workers"] == 2
    assert [np.shape(v) for v in repeated["values"]] == [(2,4,1),(2,3,1)]
    assert repeated["report"]["validation"]["target_met"]
    assert all(run["stopped_on_target"] for run in repeated["report"]["runs"])


def test_mesh_weights_and_boundary_tag_validation():
    mesh = triangles(5,5,5)
    data = _linear_sample(mesh)
    erroneous = MeshData(mesh, data.inputs, data.observations, boundary_tags={"inlet":[100]})
    solver = mesh_operator_solver(("x","y"),("f","g"),"u-.5*f",
                                  conditions=[MeshCondition("u", boundary="inlet")])
    with pytest.raises(ValueError, match="distinct exterior facet indices"):
        solver.fit(erroneous,1)
    with pytest.raises(ValueError, match="corresponding values"):
        solver.fit(MeshData(mesh, data.inputs, observation_weights={"u": np.ones(25)},
                            boundary_tags=data.boundary_tags),1)
