"""Compare the live trainer at the first resumed step with the entire original state."""

import json
import os
from pathlib import Path
import runpy

import numpy as np
import pytest

from nexde import (FourierData, MeshData, SimplexMesh, Trainer, capabilities, checkpoint_info, example,
                   fourier_operator_solver, mesh_operator_solver, solve, solver_1d)


def _fit_case(name):
    if name == "structured":
        example_path = Path(__file__).resolve().parents[1] / "examples" / "structured_matrix_ode.py"
        return runpy.run_path(str(example_path))["build_solver"]().fit
    if name.startswith("fourier-"):
        decoder = name.endswith("decoder")
        solver = fourier_operator_solver({"x": (0, 2*np.pi)}, ["f"], "u-D(u,x,x)-f",
                                         periodic=True, modes=1, width=3, layers=1,
                                         differentiation="decoder" if decoder else "grid",
                                         decoder_width=3 if decoder else None)
        data = FourierData({"f": np.sin(np.arange(12)[None, :] * np.pi / 6)})
        return lambda **args: solver.fit(data, **args)
    if name == "mesh-operator":
        mesh = SimplexMesh([[0., 0.], [1., 0.], [0., 1.], [1., 1.]], [[0, 1, 2], [1, 3, 2]])
        data = MeshData(mesh, {"f": np.arange(4.)})
        solver = mesh_operator_solver(("x", "y"), ("f",), "u-f", width=4, layers=1)
        return lambda **args: solver.fit(data, **args)
    problem = example(name)
    return lambda **args: solve(problem, **args)


def _snapshot(trainer):
    spec, parameters, slots = trainer._checkpoint_contents()
    return (json.loads(json.dumps(spec, allow_nan=False)),
            {**{f"arr_{i}": p.copy() for i, p in enumerate(parameters)},
             **{key: value.copy() for key, value in slots.items()}})


def _verify_resume(fit, first, tmp_path, monkeypatch, *, device="cpu", direct=None):
    path = tmp_path / "state.npz"
    first.save(path)
    metadata, arrays = _snapshot(first.trainer)
    info = checkpoint_info(path)
    assert info["resumable"] and info["trainer"] == metadata["trainer"]
    assert set(info["arrays"]) == set(arrays)
    with np.load(path, allow_pickle=False) as archive:
        for name, value in arrays.items():
            np.testing.assert_array_equal(archive[name], value)
    entered = []
    original = Trainer.fit

    def reject_initialization(*args, **kwargs):
        pytest.fail("an operator resume must not initialize a random model")

    def inspect_before_update(trainer, *args, **kwargs):
        if not entered:
            restored, live = _snapshot(trainer)
            assert restored == metadata
            assert arrays.keys() == live.keys()
            for key in live:
                assert live[key].dtype == arrays[key].dtype
                np.testing.assert_array_equal(live[key], arrays[key], err_msg=key)
        entered.append(trainer.iteration)
        return original(trainer, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Trainer, "fit", inspect_before_update)
        if "grid_shape" in first.report or "mesh_vertex_counts" in first.report:
            patch.setattr(np.random, "default_rng", reject_initialization)
        continued = fit(steps=2, resume=path, device=device)
    assert entered and entered[0] == first.trainer.iteration
    assert continued.report["resumed_from_iteration"] == entered[0]
    assert continued.report["initialization"] == "checkpoint"
    assert continued.report["iterations"] == entered[0] + 2
    full = fit(steps=entered[0]+2, device=device) if direct is None else direct
    tolerance = 1e-12 if continued.report["dtype"] == "float64" else 5e-5
    assert continued.trainer.iteration == full.trainer.iteration
    assert continued.model.coefficients == pytest.approx(full.model.coefficients, abs=tolerance, rel=tolerance)
    for expected, actual in zip(full.model.host_parameters(), continued.model.host_parameters(), strict=True):
        np.testing.assert_allclose(actual, expected, rtol=tolerance, atol=tolerance)
    return continued


@pytest.mark.parametrize("name", [*capabilities()["examples"], "fourier-grid", "fourier-decoder", "mesh-operator",
                                  "structured"])
def test_resume_before_first_update(name, tmp_path, monkeypatch):
    device = os.environ.get("NEXDE_RESUME_DEVICE", "cpu")
    fit = _fit_case(name)
    first = fit(steps=3, device=device)
    assert first.report["device"] == device
    restored = _verify_resume(fit, first, tmp_path, monkeypatch, device=device)
    if name.startswith("fourier-"):
        inputs = {"f": np.cos(np.arange(12)[None, :] * np.pi / 6)}
        jets = restored.model.derivatives(inputs, [(), (0, 0)])
        expected = (jets[()] - jets[(0, 0)]).reshape(1, 12, 1) - inputs["f"][..., None]
        np.testing.assert_allclose(restored.residual_map(inputs), expected, rtol=1e-5, atol=1e-5)
    if name == "mesh-operator":
        mesh = SimplexMesh([[0., 0.], [1., 0.], [0., 1.], [1., 1.]], [[0, 1, 2], [1, 3, 2]])
        forcing = np.arange(4.) + .75
        data = MeshData(mesh, {"f": forcing})
        np.testing.assert_allclose(restored.residual_map(data), restored(data)-forcing[:, None],
                                   rtol=1e-5, atol=1e-5)


def test_resume_recovers_overrides_and_does_not_accept_a_weights_file(tmp_path, monkeypatch):
    solver = solver_1d((0, 1), "D(u,x)-2*x")
    options = dict(optimizer="lbfgs", line_search="strong-wolfe", hidden=[6], history_size=3, seed=89,
                   interior=35, sampling="latin", activation="sin", lr=.6)
    first = solver.fit(4, **options)
    direct = solver.fit(6, **options)
    _verify_resume(solver.fit, first, tmp_path, monkeypatch, direct=direct)
    weights = tmp_path / "weights.npz"
    first.model.save(weights)
    assert not checkpoint_info(weights)["resumable"]
    with pytest.raises(ValueError, match="weights only"):
        solver.fit(1, resume=weights)
    with pytest.raises(ValueError, match="optimizer|line_search"):
        solver.fit(1, resume=tmp_path / "state.npz", optimizer="adam")


def test_resume_directory_infers_original_seed_order(tmp_path):
    data = example("inverse")
    seeds = [31, 7]
    solve(data, seeds=seeds, steps=4, workers=1).save(tmp_path / "runs")
    restored = solve(data, steps=3, resume=tmp_path / "runs", workers=1)
    full = solve(data, seeds=seeds, steps=7, workers=1)
    assert list(restored.seeds) == seeds
    assert [r.report["resumed_from_iteration"] for r in restored.runs] == [4, 4]
    np.testing.assert_array_equal(restored([[.2], [.8]]), full([[.2], [.8]]))


@pytest.mark.parametrize("name", ["weak", "volterra", "caputo", "fractional-laplacian"])
def test_nonlocal_before_first_update(name, tmp_path):
    from nexde import Box, MLP, Term, caputo, field, fractional_laplacian, linear, volterra

    device = os.environ.get("NEXDE_RESUME_DEVICE", "cpu")
    points, u = np.linspace(.1, .8, 8)[:, None], field()
    if name == "weak":
        term = Term(points, linear(u.d(0), np.linspace(-1., 1., 8)) - 1.)
    elif name == "fractional-laplacian":
        grid = fractional_laplacian(points, Box([[0., 1.]]), order=1.5, resolution=24)
        term = Term(grid.points, grid.integral(u)-1.)
    else:
        grid = volterra(points, axis=0, lower=0) if name == "volterra" else caputo(points, axis=0, order=.5, lower=0)
        term = Term(grid.points, grid.integral(u)-1.)

    def build():
        return Trainer(MLP((1, 4, 1), seed=123, device=device), [term])

    original = build()
    original.fit(3)
    path = tmp_path / "state.npz"
    original.save(path)
    continued = Trainer.load(path, [term], device=device)
    spec, before = _snapshot(original)
    restored, after = _snapshot(continued)
    assert restored == spec and before.keys() == after.keys() and continued.iteration == 3
    for key in before:
        np.testing.assert_array_equal(before[key], after[key])
    continued.fit(2)
    full = build()
    full.fit(5)
    tol = 1e-12 if continued.backend.dtype_name == "float64" else 5e-5
    for actual, expected in zip(continued.model.host_parameters(), full.model.host_parameters(), strict=True):
        np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol)


@pytest.mark.parametrize("broken", ["arr_0", "m_0", "v_0"])
def test_resume_rejects_corruption_instead_of_restarting(broken, tmp_path):
    solver = solver_1d((0, 1), "D(u,x)-u")
    saved = tmp_path / "valid.npz"
    solver.fit(3).save(saved)
    with np.load(saved, allow_pickle=False) as checkpoint:
        contents = dict(checkpoint)
    if broken == "v_0":
        del contents[broken]
    else:
        contents[broken].flat[0] = np.nan
    invalid = tmp_path / "invalid.npz"
    np.savez(invalid, **contents)
    with pytest.raises(ValueError, match="finite|incomplete optimizer state"):
        solver.fit(1, resume=invalid)
