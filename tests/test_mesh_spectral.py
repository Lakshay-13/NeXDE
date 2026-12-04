from dataclasses import replace
import json
import subprocess
import sys

import numpy as np
import pytest

from nexde import MeshData, MeshOperator, SimplexMesh, Term, Trainer, device_info, field, fit_mesh_and_predict
from nexde import fit_mesh_predict_schema, load_model, mesh_operator_solver
from nexde._mesh_spectral import _TemporalBlock, _fourier_basis
from nexde.backend import Backend

from test_mesh_equivariance import frame
from test_mesh_operator import tetrahedra, triangles
from test_mesh_time import temporal_request
from test_moving_mesh import motion


@pytest.mark.parametrize("times", [tuple(np.arange(7.)), (0., .07, .26, .31, .55, .79, 1.2)])
def test_temporal_filter_rotates_fourier_coefficients_and_has_a_true_adjoint(times):
    rng = np.random.default_rng(893)
    count = len(times)
    phase = 2*np.pi*(np.asarray(times)-times[0])/(times[-1]-times[0]) * (count-1)/count
    zero, a, b = rng.normal(size=(3, 4, 2))
    p, q = np.cos(phase)[:, None, None], np.sin(phase)[:, None, None]
    values = (zero + p*a + q*b).reshape(-1, 2)
    block = _TemporalBlock(times, np.arange(len(values)).reshape(count, 4), 2, Backend("cpu", "float64"))
    weights = rng.normal(size=(5, 2, 2))
    dc, real, imag = weights[:3]
    known = zero@dc + p*(a@real+b@imag) + q*(b@real-a@imag)
    actual, coefficients = block.forward(values, weights)
    np.testing.assert_allclose(actual.reshape(known.shape), known, atol=3e-13, rtol=1e-13)
    direction = rng.normal(size=actual.shape)
    input_bar, weight_bar = block.pullback(direction, weights, coefficients)
    assert np.vdot(direction, actual) == pytest.approx(np.vdot(input_bar, values), rel=2e-13, abs=1e-12)
    assert np.vdot(direction, actual) == pytest.approx(np.vdot(weight_bar, weights), rel=2e-13, abs=1e-12)


def test_temporal_basis_clips_unresolved_modes():
    for times, kept in [((7.,), 1), ((0., .4), 1), ((0., .1, .28, .5, 1.), 5),
                        ((0., 1e-13, 2e-13, 3e-13, 1.), 1)]:
        analysis, synthesis = _fourier_basis(times, 6)
        assert analysis.shape == (kept, len(times))
        np.testing.assert_allclose(analysis @ synthesis, np.eye(kept), atol=1e-12)


def test_temporal_modes_reach_distant_frames_and_keep_ragged_meshes_independent():
    mesh, other = triangles(4, 4, 81), triangles(3, 4, 98)
    opts = dict(time_axis="t", temporal_modes=1, layers=1, width=1, graph_levels=3,
                activation="identity", positional_encoding=False)
    shape = MeshOperator(("x", "y"), ("f",), **opts)
    params = [np.zeros_like(value) for value in shape.host_parameters()]
    params[0][0, 0] = params[-3][0, 0, 0] = params[-2][0, 0] = 1.
    model = MeshOperator(("x", "y"), ("f",), parameters=params, **opts)
    times = np.arange(5., dtype=float)
    values = np.zeros((5, len(mesh.vertices)))
    values[-1] = 3.
    data = MeshData(mesh, {"f": values}, times=times, frame_vertices=motion(mesh, times/5.))
    short = MeshData(other, {"f": np.ones(len(other.vertices))}, times=[0., .2])
    together, seconds = model.predict((data, short))
    np.testing.assert_allclose(together[..., 0], values+.6, atol=1e-14)
    np.testing.assert_allclose(seconds, 2., atol=1e-14)
    np.testing.assert_array_equal(model.predict(data), together)


@pytest.mark.parametrize("dims", [2, 3])
def test_temporal_modes_preserve_rotations_and_reflections_on_moving_meshes(dims):
    axes = tuple("xyz"[:dims])
    force, answer = tuple("f"+a for a in axes), tuple("u"+a for a in axes)
    mesh = triangles(4, 5, 69) if dims == 2 else tetrahedra(3)
    times = np.array([0., .18, .34, .57, .76, 1.])
    rng = np.random.default_rng(239)
    vertices = motion(mesh, times)
    vectors = rng.normal(size=vertices.shape)
    matrix = frame(dims, reflection=True)
    shift = np.arange(dims)/2
    moved = SimplexMesh(mesh.vertices @ matrix.T + shift, mesh.cells)
    a = MeshData(mesh, dict(zip(force, vectors.transpose(2, 0, 1))), times=times, frame_vertices=vertices)
    b = MeshData(moved, dict(zip(force, (vectors @ matrix.T).transpose(2, 0, 1))),
                 times=times, frame_vertices=vertices @ matrix.T + shift)
    options = dict(time_axis="t", temporal_modes=2, width=5, graph_levels=3,
                   equivariance={"vector_inputs": (force,), "vector_outputs": (answer,)})
    shape = MeshOperator(axes, force, ("p", *answer), **options)
    weights = list(shape.host_parameters())
    for index in (16, 17):
        weights[index] = rng.normal(0., .2, weights[index].shape)
    model = MeshOperator(axes, force, ("p", *answer), parameters=weights, **options)
    left, right = model.predict((a, b))
    np.testing.assert_allclose(right[..., 0], left[..., 0], atol=5e-12)
    np.testing.assert_allclose(right[..., 1:], left[..., 1:] @ matrix.T, atol=5e-12)


@pytest.mark.parametrize("route,dtype", [("cpu", "float64"), ("metal", "float32"), ("cuda-xla", "float32")])
def test_spectral_mixed_pde_loss_gradient(route, dtype):
    if not device_info(route, dtype=dtype)["available"]:
        pytest.skip(f"{route} is unavailable")
    mesh = triangles(4, 5, 77)
    times = np.array([0., .25, .48, .79, 1.])
    vertices = motion(mesh, times)
    data = MeshData(mesh, {"f": vertices[..., 0]*vertices[..., 1]},
                    times=times, frame_vertices=vertices)
    options = dict(time_axis="t", temporal_modes=2, width=5, graph_levels=3, device=route, dtype=dtype)
    shape = MeshOperator(("x", "y"), ("f",), **options)
    rng = np.random.default_rng(187)
    weights = list(shape.host_parameters())
    for index in (16, 17):
        weights[index] = rng.normal(0., .1, weights[index].shape)
    model = MeshOperator(("x", "y"), ("f",), parameters=weights, **options)
    assert model.backend.device == route
    u, f = field(0), field(1)
    term = Term(model.training_points(data), (u.d(2)-f, u.d(0, 2)-.2*u.d(1)))
    trainer = Trainer(model, (term,), compile=route != "cpu")
    value, gradient = trainer.loss_and_gradient()
    assert all(np.linalg.norm(gradient[index]) > 1e-6 for index in (16, 17))
    direction = tuple(rng.normal(size=weight.shape) for weight in weights)
    step = 1e-6 if dtype == "float64" else 2e-3
    measured = []
    with model.backend.scope():
        for sign in (1, -1, 0):
            model._set_state(tuple(model.backend.array(weight + sign*step*d)
                                   for weight, d in zip(weights, direction)))
            measured.append(trainer.loss())
    expected = sum(float(np.vdot(g, d)) for g, d in zip(gradient, direction))
    assert measured[-1] == pytest.approx(value, rel=2e-6, abs=2e-7)
    assert (measured[0]-measured[1])/(2*step) == pytest.approx(
        expected, rel=3e-7 if dtype == "float64" else 4e-3, abs=3e-7)


def test_spectral_mesh_checkpoint_and_legacy_time_format(tmp_path):
    axes, inputs = ("x", "y"), ("f",)
    mesh = triangles(4, 4, 27)
    times = np.array([0., .27, .53, 1.])
    vertices = motion(mesh, times)
    data = MeshData(mesh, {"f": vertices[..., 0]}, times=times, frame_vertices=vertices)
    geometry = dict(time_axis="t", width=5, graph_levels=2)
    original = mesh_operator_solver(axes, inputs, "D(u,t)-f", **geometry)
    spectral = mesh_operator_solver(axes, inputs, "D(u,t)-f", temporal_modes=2, **geometry)
    seed = 36
    no_modes = MeshOperator(axes, inputs, seed=seed, **geometry)
    modes = MeshOperator(axes, inputs, seed=seed, temporal_modes=2, **geometry)
    np.testing.assert_array_equal(no_modes.predict(data), modes.predict(data))
    old_path, path = tmp_path / "local.npz", tmp_path / "spectral.npz"
    old = original.fit(data, 3, seed=seed)
    old.save(old_path)
    restored = load_model(old_path)
    assert restored.temporal_modes == 0 and restored._checkpoint_spec()["format"] == "nexde-mesh-4"
    np.testing.assert_array_equal(restored.predict(data), old.predict(data))
    with pytest.raises(ValueError, match="architecture"):
        spectral.fit(data, 2, resume=old_path)

    first = spectral.fit(data, 3, seed=seed)
    first.save(path)
    restored = load_model(path)
    assert restored.temporal_modes == 2 and restored._checkpoint_spec()["format"] == "nexde-mesh-5"
    np.testing.assert_array_equal(restored.predict(data), first.predict(data))
    short = replace(data, times=times[:2], frame_vertices=vertices[:2], inputs={"f": vertices[:2, :, 0]})
    assert restored.predict(short).shape == (2, len(mesh.vertices), 1)
    resumed = spectral.fit(data, 4, resume=path)
    uninterrupted = spectral.fit(data, 7, seed=seed)
    assert resumed.report["steps"] == 7 and resumed.report["temporal_modes"] == 2
    np.testing.assert_array_equal(resumed.predict(data), uninterrupted.predict(data))


def test_spectral_mesh_public_schema_cli_and_predicted_shape():
    from jsonschema import Draft202012Validator
    request = temporal_request(moving=True)
    request["problem"]["temporal_modes"] = 2
    Draft202012Validator(fit_mesh_predict_schema()).validate(request)
    result = fit_mesh_and_predict(**request)
    assert result["report"]["temporal_modes"] == 2 and result["report"]["validation"]["target_met"]
    payload = subprocess.run([sys.executable, "-m", "nexde", "fit-mesh-predict", "-"],
                             input=json.dumps(request), capture_output=True, text=True, check=True)
    external = json.loads(payload.stdout)
    assert external["report"]["temporal_modes"] == 2
    np.testing.assert_array_equal(external["values"], result["values"])


def test_validate_spectral_modes():
    for modes in (-1, True, 1.5):
        with pytest.raises(ValueError, match="nonnegative integer"):
            MeshOperator(("x", "y"), (), time_axis="t", temporal_modes=modes)
    with pytest.raises(ValueError, match="requires a time_axis"):
        mesh_operator_solver(("x", "y"), (), temporal_modes=2)
