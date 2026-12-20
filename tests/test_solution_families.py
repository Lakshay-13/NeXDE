"""Independent analytic controls for transfer, bundle constraints and residual bounds."""

import json
from pathlib import Path
import runpy

from jsonschema import Draft202012Validator
import numpy as np
import pytest

from nexde import (MLP, Observation, bundle_solver, example, fit_and_predict, fit_predict_schema, load_model,
                   poisson_error_bound, residual_error_bound, solve, solver_1d)
from nexde.cli import main


demo = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples" / "solution_families.py"))


def test_runnable_example():
    assert demo["run"]()["bundle_shape"] == [3, 101, 1]


def test_parameterized_ivp_slope_grid_and_checkpoint(tmp_path):
    solver = demo["family"]()
    fit = solver.fit(3)
    coords = [[.17, .17, .41, -.7, 1.9]]
    jets = fit.model.derivatives(coords, ((), (0,)))
    np.testing.assert_allclose(jets[()], [[.41]], atol=1e-15)
    np.testing.assert_allclose(jets[0,], [[-.7]], atol=1e-15)
    path = tmp_path / "bundle.npz"
    fit.save(path)
    resumed = solver.fit(4, resume=path)
    kwargs = dict(start=.12, a=np.array([[.3], [.5]]), b=.2, rate=[1.3, 1.5, 1.9])
    points = [[.2], [.35], [.7]]
    grid = resumed.predict_bundle(points, **kwargs)
    assert grid.shape == (2, 3, 3, 1)
    repeated = solver.fit(3, seeds=[3, 9], workers=1)
    batch = repeated.predict_bundle([.2, .35, .7], **kwargs)
    assert batch.shape == (2, 2, 3, 3, 1)
    np.testing.assert_array_equal(batch[1], repeated[1].predict_bundle(points, **kwargs))
    with pytest.raises(ValueError, match="finite rows"):
        fit.predict_bundle([[0., .5]], **kwargs)
    np.testing.assert_allclose(grid, solver.fit(7).predict_bundle(points, **kwargs), atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(grid[1, 0], resumed.bind(start=.12, a=.5, b=.2, rate=1.3)(points))
    with pytest.raises(ValueError, match="exactly"):
        fit.predict_bundle(points, rate=1)
    with pytest.raises(ValueError, match="finite"):
        fit.predict_bundle(points, **{**kwargs, "b": np.nan})


def test_bundle_boundary_and_condition_errors():
    args = ({"x": (2, 4)}, {"a": (-1, 1), "b": (0, 1)}, "D(u,x,x)")
    fit = bundle_solver(*args, boundary_values={"u": ("a", "b")}).fit(2)
    np.testing.assert_array_equal(fit.bind(a=-.5, b=.75)([[2], [4]]), [[-.5], [.75]])
    with pytest.raises(ValueError, match="depend on parameters"):
        bundle_solver(*args, initial={"u": "x"})
    with pytest.raises(ValueError, match="initial value"):
        bundle_solver(*args, initial_derivatives={"u": "a"})
    with pytest.raises(ValueError, match="duplicate"):
        bundle_solver(*args, initial={"u": 0}, boundary_values={"u": (0, 1)})


def test_transfer_reuses_only_the_hidden_basis_and_resumes(tmp_path):
    source = demo["source_solver"]().fit()
    before = source.model.host_parameters()
    source.save(tmp_path / "source.npz")
    target = demo["target_solver"]()
    fit = target.transfer(tmp_path / "source.npz")
    assert fit.report["transfer"]["rows"] == 64 and fit.report["iterations"] == 1
    assert fit.report["initialization"] == "one-shot-transfer"
    assert fit.model.widths == (1, 12, 1) and source.model.widths == (1, 12, 2)
    for old, new in zip(before[:2], fit.model.host_parameters()[:2], strict=True):
        np.testing.assert_array_equal(old, new)
    for old, new in zip(before, source.model.host_parameters(), strict=True):
        np.testing.assert_array_equal(old, new)
    x = np.linspace(.013, .99, 55)[:, None]
    np.testing.assert_allclose(fit(x), np.exp(-x), atol=2e-7, rtol=0.)
    fit.save(tmp_path / "target.npz")
    np.testing.assert_array_equal(load_model(tmp_path / "target.npz").predict(x), fit(x))
    restored = target.fit(2, resume=tmp_path / "target.npz")
    assert restored.report["resumed_from_iteration"] == 1 and restored.report["iterations"] == 3
    assert restored.trainer.optimizer == "readout"
    fit.trainer.fit(2)
    np.testing.assert_allclose(restored(x), fit(x), atol=1e-12, rtol=1e-12)
    with pytest.raises(ValueError, match="affine"):
        solver_1d((0, 1), "D(u,x)+u*u").transfer(source)
    with pytest.raises(ValueError, match="only one"):
        target.fit(transfer=source, resume=tmp_path / "target.npz")


def test_new_forcing_and_output_columns_match_independent_weighted_lstsq():
    x = np.array([.03, .2, .57, .89])
    # Both outputs share the same basis. The test uses an analytic feature map
    # to independently reconstruct the least-squares problem with no hidden units.
    args = {"coordinates": {"x": [0, 1]}, "features": ["x", "x**2"], "training": {"hidden": [], "interior": 4},
            "train_generator": {"type": "point_cloud", "points": x[:, None].tolist()}}
    source = solve({**args, "equations": "u-x"}, steps=1)
    target = {**args, "fields": ["u", "v"], "equations": ["D(u,x)+v-x**3", "D(v,x)-u-1"],
              "conditions": [{"name": "left", "at": {"x": "low"}, "residual": "u-2", "weight": 3}]}
    result = solve(target, transfer=source)
    phi = np.column_stack([x, x**2, np.ones_like(x)])
    deriv = np.column_stack([np.ones_like(x), 2*x, np.zeros_like(x)])
    matrix = np.block([[deriv, phi], [-phi, deriv]]) / np.sqrt(len(x))
    design = np.vstack([matrix, np.sqrt(3)*np.array([0, 0, 1, 0, 0, 0])])
    rhs = np.r_[x**3/2, np.ones(4)/2, np.sqrt(3)*2]
    expected = np.linalg.lstsq(design, rhs, rcond=None)[0].reshape(2, 3)
    np.testing.assert_allclose(result(x[:, None]), phi @ expected.T, rtol=1e-11, atol=1e-11)


def test_source_to_different_domain_and_checkpoint(tmp_path):
    teacher = MLP((1, 1), parameters=[np.array([[2.]]), np.array([1.])])
    teacher.save(tmp_path / "teacher.npz")
    points = np.linspace(0., 2., 41)[:, None]
    obs = Observation.from_solution(load_model(tmp_path / "teacher.npz"), points, source_points=points/2)
    np.testing.assert_array_equal(obs.values["u"], points[:, 0]+1)
    with pytest.raises(ValueError, match="target field"):
        Observation.from_solution(teacher, points, fields=["u", "v"])
    student = solver_1d((0, 2), "D(u,x)-1", observations=[obs], training={"hidden": [4]})
    student.fit(4).save(tmp_path / "student.npz")
    continued = student.fit(3, resume=tmp_path / "student.npz")
    np.testing.assert_allclose(continued(points), student.fit(7)(points), rtol=1e-12, atol=1e-12)


def test_signed_defect_and_nonuniform_exponential_bound():
    times = np.array([0., .03, .6, .7, 1.])
    raw = np.tile([3., 4.], (len(times), 1))
    for growth in [-2., 0., 1e-13, 2.]:
        result = residual_error_bound(times, raw, initial_error=.7, growth=growth, residual_lipschitz=0.)
        integral = np.expm1(growth*times)/growth if growth else times
        np.testing.assert_allclose(result.bound, .7*np.exp(growth*times) + 5*integral, rtol=2e-15)
    sampled = residual_error_bound(times, raw, growth=0.)
    assert sampled.bound is None and "estimate" in sampled.to_dict()
    with pytest.raises(ValueError, match="increasing"):
        residual_error_bound(times[::-1], raw, growth=1.)
    with pytest.raises(ValueError, match="nonnegative"):
        residual_error_bound(times, raw, growth=1., residual_lipschitz=-1.)


def test_interior_spike_is_not_certified_by_zero_samples():
    # Exact solution is t - sin(2*pi*t)/(2*pi). A zero predictor has zero
    # residual at both ends of the interval, but an error of one at the end.
    solver = solver_1d((0, 1), "D(u,x)-1+cos(2*pi*x)", training={"hidden": []})
    fit = solver.fit(1)
    for p in fit.model.parameters:
        p.fill(0.)
    sampled = fit.error_bound([0., 1.], initial=0., sampled=True)
    assert sampled.bound is None and sampled.envelope[-1] < 1e-12
    automatic = fit.error_bound([0., 1.], initial=0.)
    assert automatic.bound[-1] >= 1.
    assert automatic.source == "analytic-derivative"


def test_coupled_system_log_norm_bundle_and_nonlinear_bounds():
    x = np.linspace(0., 1., 115)
    coupled = solver_1d((0, 1), ["2*D(u,x)-2*v", "D(v,x)+u"], fields=["u", "v"]).fit(3)
    est = coupled.error_bound(x, initial=[1., 0.])
    assert est.growth == 0.
    actual = coupled(x[:, None]) - np.column_stack([np.cos(x), -np.sin(x)])
    assert np.all(np.linalg.norm(actual, axis=1) <= est.bound + 1e-12)
    bundle = solve(example("bundle"), steps=2)
    e = bundle.error_bound(x, initial=.7, bind={"start": .2, "rate": 1.5, "initial": .7})
    y = bundle.bind(start=.2, rate=1.5, initial=.7)(x[:, None])[:, 0]
    assert np.all(np.abs(y - (.7+1.5*(1.2*x+.5*x*x))) <= e.bound+1e-12)
    nonlinear = solver_1d((0, 1), "D(u,x)+u**3").fit(2)
    with pytest.raises(ValueError, match="growth"):
        nonlinear.error_bound(x, initial=1.)
    estimate = nonlinear.error_bound(x, initial=1., growth=0.)
    assert np.all(np.abs(nonlinear(x[:, None])[:, 0] - (1+2*x)**-.5) <= estimate.bound+1e-12)
    with pytest.raises(ValueError, match="logarithmic"):
        coupled.error_bound(x, initial=[1., 0.], growth=-.5)
    with pytest.raises(ValueError, match="physical"):
        solve(example("heat"), steps=1).error_bound(x, initial=0.)


def test_poisson_green_and_cartesian_barrier():
    fit = solver_1d((0, 1), "-D(u,x,x)-2", training={"hidden": []}).fit(1)
    x = np.array([0., .1, .2, .45, .8, 1.])
    result = fit.error_bound(x, boundary=[0., 0.])
    ends = np.abs(fit([[0.], [1.]])[:, 0])
    np.testing.assert_allclose(result.bound, x*(1-x)+(1-x)*ends[0]+x*ends[1], atol=1e-12)
    mesh = np.meshgrid(x, x, indexing="ij")
    data = np.stack(mesh, axis=-1).reshape(-1, 2)
    approx = solve({"coordinates": {"x": [0, 1], "y": [0, 1]},
                    "equations": "-D(u,x,x)-D(u,y,y)-4", "training": {"hidden": []}}, steps=2)
    defect = approx.residual_map(data).reshape(len(x), len(x))
    np.testing.assert_array_equal(defect, -4.)
    bound = poisson_error_bound([x, x], defect, boundary_error=.2, residual_lipschitz=0.)
    np.testing.assert_allclose(bound.bound.reshape(defect.shape),
                               .2+2*np.minimum(mesh[0]*(1-mesh[0]), mesh[1]*(1-mesh[1])))


def test_tool_and_cli_share_transfer_and_map_schema(tmp_path, capsys):
    source = {"coordinates": {"x": [0, 1]}, "equations": "u-2*x", "training": {"hidden": [], "steps": 3}}
    target = {"coordinates": {"x": [0, 1]}, "equations": "D(u,x)-3",
              "conditions": [{"name": "start", "at": {"x": "low"}, "residual": "u-2"}]}
    request = {"transfer_from": source, "problem": target, "points": [[0.], [.5], [1.]],
               "residuals": True, "error_bound": {"initial": 2.}}
    Draft202012Validator(fit_predict_schema()).validate(request)
    result = fit_and_predict(**request)
    np.testing.assert_allclose(result["residuals"], 0., atol=1e-12)
    np.testing.assert_allclose(result["values"], [[2], [3.5], [5]], atol=1e-12)
    assert max(result["error_map"]["bound"]) < 1e-12
    description = tmp_path / "target.json"
    description.write_text(json.dumps(target))
    path = tmp_path / "source.npz"
    solve(source).save(path)
    assert main(["checkpoint-info", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["trainer"]["iteration"] == 3
    assert main(["solve", str(description), "--transfer", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["initialization"] == "one-shot-transfer"
