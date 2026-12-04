import json
from pathlib import Path
import runpy
import subprocess
import sys

from jsonschema import Draft202012Validator
import numpy as np
import pytest

from nexde import (DeepONet, FeatureMap, HardConstraint, MLP, Observation, Term, Trainer, coefficient,
                   coordinate, device_info, example, field, fit_and_predict, fit_predict_schema, load_model,
                   operator_solver, problem_schema, solve, validate_problem)


def _grid(coordinates, sensors):
    return np.column_stack((np.tile(coordinates, (len(sensors), 1)), np.repeat(sensors, len(coordinates), axis=0)))


def test_linear_factors_have_exact_sparse_mixed_partials():
    # u(x,y,a,b,c) = (2x-y+.1)(3c-5a+.4)(7b-.2)+.3.
    model = DeepONet(2, 3, rank=1, branches=((2, 0), (1,)), trunk_hidden=(), branch_hidden=(),
                     parameters=([[2.], [-1.]], [.1], [[3.], [-5.]], [.4], [[7.]], [-.2], [.3]))
    coordinates = np.array([[.1, .2], [.4, -.3]])
    sensors = np.array([[.1, -.4, .7], [-.4, .5, .2], [.1, .6, -.3]])
    points = _grid(coordinates, sensors)
    x, y, a, b, c = points.T
    trunk, first, second = 2*x-y+.1, 3*c-5*a+.4, 7*b-.2
    derivatives = model.derivatives(points, ((), (0, 4), (2, 3, 1), (0, 1), (2, 4, 3)))
    expected = {(): trunk*first*second+.3, (0, 4): 6*second, (1, 2, 3): np.full(len(points), 35.),
                (0, 1): np.zeros(len(points)), (2, 3, 4): np.zeros(len(points))}
    assert derivatives.keys() == expected.keys()
    for axes, value in expected.items():
        np.testing.assert_allclose(derivatives[axes][:, 0], value, atol=2e-14)
    np.testing.assert_allclose(model.predict_grid(coordinates, sensors), expected[()].reshape(3, 2, 1))


@pytest.mark.parametrize("balanced", [False, True])
@pytest.mark.parametrize("custom", [False, True])
@pytest.mark.parametrize("scaled", [False, True])
def test_factor_pullback_matches_independent_autograd(balanced, custom, scaled):
    torch = pytest.importorskip("torch")
    coordinates = np.array([[.11], [.28], [-.61], [.73]])
    sensors = np.random.default_rng(611).uniform(-1., 1., (5, 3))
    queries = _grid(coordinates, sensors)
    if not balanced:
        queries = queries[:-1]
    queries = np.random.default_rng(867).permutation(queries)
    x, a, b, c = (coordinate(i) for i in range(4))
    u, v = field(), field(1)
    model = DeepONet(1, 3, outputs=2, rank=2, trunk_hidden=(4, 5) if scaled else (4,),
                     branch_hidden=(3,), branches=((2, 0), (1,)),
                     trunk_activation="sin" if custom else "tanh", branch_activation="gelu" if custom else "tanh",
                     trunk_adaptive_activation="layerwise" if scaled else None,
                     branch_adaptive_activation="shared" if scaled else None,
                     seed=11, coefficients={"k": .74}, trunk_features=FeatureMap(1, (x, x*x)),
                     hard_constraints=(HardConstraint(0, x+.2*c, 1.+.1*a*b),))
    if scaled:
        weights = list(model.host_parameters())
        weights[-4:-1] = (np.array([.72, 1.23]), np.array([.91]), np.array([1.37]))
        model._set_state((*weights, model._coefficients))
    mass = np.arange(1., len(queries)+1.)
    expressions = (u.d(0, 0) + coefficient("k")*v.d(0, 1, 3) - .2*c, v.d(0, 3, 2)-u+.16*b)
    trainer = Trainer(model, [Term(queries, expressions, weight=1.7, sample_weights=mass)])
    loss, gradient = trainer.loss_and_gradient()
    assert [factor.index is not None for factor in trainer.groups[0].operator.factors] == [balanced]*3
    assert (trainer.groups[0].operator.cartesian is not None) == balanced

    parameters = tuple(torch.tensor(p, requires_grad=True) for p in model.host_parameters())
    inputs = torch.tensor(queries, requires_grad=True)
    k = torch.tensor(.74, dtype=inputs.dtype, requires_grad=True)

    def factor(value, weights, activation, scales):
        for index in range(0, len(weights) - 2, 2):
            preactivation = value @ weights[index] + weights[index+1]
            if scales is not None:
                preactivation = preactivation * scales[index//2 if len(scales) > 1 else 0]
            value = activation(preactivation)
        return (value @ weights[-2] + weights[-1]).reshape(-1, 2, 2)

    tx, ta, tb, tc = inputs.T
    branch = torch.nn.functional.gelu if custom else torch.tanh
    trunk_stop = 6 if scaled else 4
    trunk = factor(torch.stack((tx, tx*tx), dim=1), parameters[:trunk_stop], torch.sin if custom else torch.tanh,
                   parameters[-4] if scaled else None)
    first = factor(inputs[:, (3, 1)], parameters[trunk_stop:trunk_stop+4], branch, parameters[-3] if scaled else None)
    second = factor(inputs[:, 2:3], parameters[trunk_stop+4:trunk_stop+8], branch, parameters[-2] if scaled else None)
    tu, tv = ((trunk*first*second).sum(dim=-1) + parameters[-1]).T
    tu = tx+.2*tc+(1.+.1*ta*tb)*tu

    def d(output, *axes):
        for axis in axes:
            output = torch.autograd.grad(output.sum(), inputs, create_graph=True)[0][:, axis]
        return output

    first_residual = d(tu, 0, 0) + k*d(tv, 0, 1, 3) - .2*tc
    second_residual = d(tv, 0, 2, 3) - tu + .16*tb
    expected_loss = 1.7*torch.dot(torch.tensor(mass/mass.sum()), first_residual**2+second_residual**2)
    expected_gradient = torch.autograd.grad(expected_loss, (*parameters, k))
    np.testing.assert_allclose(loss, expected_loss.detach().numpy(), atol=2e-13, rtol=2e-13)
    for part, expected in zip(gradient, expected_gradient):
        np.testing.assert_allclose(part, expected.detach().numpy().reshape(part.shape), atol=3e-13, rtol=2e-13)
    ordered = _grid(coordinates, sensors)
    np.testing.assert_allclose(model.predict_grid(coordinates, sensors).reshape(-1, 2), model.predict(ordered),
                               atol=5e-15, rtol=1e-12)


def test_operator_learns_from_observations_without_an_equation():
    def exact(rows):
        x, a = rows.T
        return .7+.3*x-1.4*a+1.5*x*a

    samples = _grid(np.linspace(-1., 1., 5)[:, None], np.linspace(-1., 1., 6)[:, None])
    solver = operator_solver({"x": [-1., 1.]}, {"a": [-1., 1.]}, rank=2, branch_hidden=(),
                             observations=[Observation(points=samples, values={"u": exact(samples)})],
                             reference=".7+.3*x-1.4*a+1.5*x*a",
                             training={"hidden": [], "optimizer": "lbfgs", "accuracy_target": 1e-5, "seed": 611})
    result = solver.fit(100)
    queries = [[.17, .28], [-.36, .85], [.11, -.29]]
    assert result.report["validation"]["target_met"]
    np.testing.assert_allclose(result(queries)[:, 0], exact(np.asarray(queries)), atol=2e-8)
    Draft202012Validator(problem_schema()).validate({"coordinates": {"x": [0, 1]}, "parameters": {"a": [0, 1]},
                                                     "operator": {}, "observations": [{"points": [[.2, .6]],
                                                                                      "values": {"u": [1.]}}]})


@pytest.mark.parametrize("row_order", ["ordered", "shuffled", "repeated"])
@pytest.mark.parametrize("scaled", [False, True])
@pytest.mark.parametrize("layout", ["joint", "separate", "shared_values"])
def test_cartesian_contraction_matches_unfactored_mixed_loss_and_gradient(monkeypatch, row_order, scaled, layout):
    from nexde._operator import OperatorJets

    x = np.array([[.14], [.26], [.51], [.81]])
    sensors = (np.array([[-.62, -.28], [-.62, .23], [.71, -.28], [.71, .23]]) if layout == "shared_values"
               else np.array([[-.62, .23], [.17, .46], [.71, -.28]]))
    rows = _grid(x, sensors)
    if row_order == "shuffled":
        rows = np.random.default_rng(819).permutation(rows)
    elif row_order == "repeated":
        # Each individual factor still has uniform counts, but two pairings are missing.
        rows[[0, 5]] = rows[[1, 4]]
    u, v = field(), field(1)
    term = Term(rows, (u.d(0, 0) + v.d(0, 1), v.d(2, 2) - u + coordinate(0)))
    model = DeepONet(1, 2, outputs=2, rank=4, trunk_hidden=(5,), branch_hidden=(6,), seed=619,
                     branches=None if layout == "joint" else ((0,), (1,)),
                     trunk_adaptive_activation="layerwise" if scaled else None,
                     branch_adaptive_activation="shared" if scaled else None)
    if scaled:
        weights = list(model.host_parameters())
        scale_count = 1+len(model.branches)
        weights[-scale_count-1:-1] = tuple(np.array([scale]) for scale in (.83, 1.12, .76)[:scale_count])
        model._set_state(tuple(weights))
    candidate = Trainer(model, [term])
    cartesian = candidate.groups[0].operator.cartesian
    assert (cartesian is None) == (row_order == "repeated")
    if cartesian is not None:
        assert (cartesian.rows is None) == (row_order == "ordered")
        if layout == "shared_values":
            assert all(branch.copies == 2 for branch in cartesian.branches)
    loss, gradient = candidate.loss_and_gradient()

    original = OperatorJets.__init__

    def dense(self, model, points, plan, *args, **kwargs):
        original(self, model, points, plan, reuse_rows=False)

    monkeypatch.setattr(OperatorJets, "__init__", dense)
    baseline_loss, baseline_grad = Trainer(model, [term]).loss_and_gradient()
    np.testing.assert_allclose(loss, baseline_loss, atol=5e-14, rtol=1e-13)
    for actual, reference in zip(gradient, baseline_grad):
        np.testing.assert_allclose(actual, reference, atol=5e-14, rtol=1e-13)


@pytest.mark.parametrize(("count", "branches", "dtype", "cartesian"), [
    (32, ((0,), (1,)), "float32", False),
    (128, ((0,), (1,)), "float32", True),
    (32, None, "float32", True),
    (32, ((0,), (1,)), "float64", True),
])
def test_cartesian_route_for_grid_size_and_precision(count, branches, dtype, cartesian):
    x = np.linspace(.015, .985, count)[:, None]
    sensors = np.random.default_rng(241).uniform(-1., 1., size=(8, 2))
    model = DeepONet(1, 2, rank=4, trunk_hidden=(5,), branch_hidden=(6,), branches=branches, dtype=dtype)
    operator = Trainer(model, [Term(_grid(x, sensors), field().d(0, 0))]).groups[0].operator
    assert (operator.cartesian is not None) == cartesian


@pytest.mark.parametrize(("rank", "outputs", "dtype", "cartesian"), [
    (4, 1, "float32", False),
    (8, 1, "float32", True),
    (4, 2, "float32", True),
    (4, 1, "float64", True),
])
def test_cartesian_route_for_thin_cuda_xla_grid(rank, outputs, dtype, cartesian):
    info = device_info("cuda-xla")
    if not info["available"]:
        pytest.skip(info["message"])
    rows = _grid(np.linspace(.015, .985, 128)[:, None], np.random.default_rng(241).uniform(-1., 1., (8, 2)))
    model = DeepONet(1, 2, rank=rank, outputs=outputs, trunk_hidden=(5,), branch_hidden=(6,),
                     branches=((0,), (1,)), device="cuda-xla", dtype=dtype)
    operator = Trainer(model, [Term(rows, field().d(0, 0))]).groups[0].operator
    assert (operator.cartesian is not None) == cartesian


@pytest.mark.parametrize("device", ["cpu", "cpu-xla", "metal", "mps", "cuda", "cuda-mlx", "cuda-xla"])
def test_operator_public_example_checks_unseen_forcing_on_available_device(device):
    info = device_info(device)
    if not info["available"]:
        pytest.skip(info["message"])
    example_file = Path(__file__).resolve().parents[1] / "examples" / "neural_operator.py"
    result = runpy.run_path(str(example_file))["fit_neural_operator"](device=device, dtype=info["dtype"])
    assert result["device"] == device and result["dtype"] == info["dtype"]
    assert max(result["held_out_relative_l2"]) < 8e-4


@pytest.mark.parametrize("scaled", [False, True])
def test_operator_checkpoint_cli_mcp_schema_and_process_repeats(tmp_path, scaled):
    problem = example("operator")
    problem["training"].update(optimizer="adam", hidden=[5], interior=20, validation=13)
    problem["operator"]["branch_hidden"] = [7]
    if scaled:
        problem["training"].update(hidden=[5, 4], adaptive_activation="layerwise")
        problem["operator"].update(branch_hidden=[7, 6], branch_adaptive_activation="shared")
        report = validate_problem(problem)["operator"]
        assert report["trunk_adaptive_activation"] == "layerwise"
        assert report["branch_adaptive_activation"] == "shared"
    points = [[.26, .5, -.1, .2], [.77, -.4, .8, .9]]
    first = solve(problem, steps=8)
    if scaled:
        scales = first.report["operator"]["activation_scales"]
        assert scales == first.model.activation_scales
        assert len(scales["trunk"]) == 2 and len(scales["branches"][0]) == 1
        assert scales != {"trunk": (1., 1.), "branches": ((1.,),)}
    path = tmp_path/"op.npz"
    first.save(path)
    assert isinstance(load_model(path), DeepONet)
    with pytest.raises(ValueError, match="operator checkpoint"):
        MLP.load(path)
    np.testing.assert_array_equal(DeepONet.load(path).predict(points), first(points))
    assert DeepONet.load(path).activation_scales == first.model.activation_scales
    np.testing.assert_array_equal(solve(problem, resume=path, steps=9)(points), solve(problem, steps=17)(points))
    cli = subprocess.run([sys.executable, "-m", "nexde", "predict", str(path), "-"],
                         input=json.dumps(points), text=True, capture_output=True, timeout=30, check=True)
    np.testing.assert_array_equal(json.loads(cli.stdout)["values"], first(points))

    bound = dict(zip(("f0", "f1", "f2"), points[0][1:]))
    request = {"problem": problem, "points": [{"x": points[0][0]}], "bind": bound,
               "seeds": [19, 27], "workers": 2, "executor": "process", "steps": 8}
    Draft202012Validator(fit_predict_schema()).validate(request)
    result = fit_and_predict(**request)
    assert result["report"]["workers"] == 2 and result["report"]["seeds"] == (19, 27)
    serial = fit_and_predict(**{**request, "executor": "serial"})
    np.testing.assert_array_equal(result["values"], serial["values"])


def test_operator_rejects_unknown_repeated_or_missing_sensor_groups():
    problem = example("operator")
    for branches in ((["f0", "f0"], ["f1", "f2"]), (["f0", "f1"],), (["f0", "f1", "unknown"],)):
        with pytest.raises(ValueError, match="every declared sensor parameter exactly once"):
            validate_problem({**problem, "operator": {"branches": branches}})
    with pytest.raises(ValueError, match="unsupported syntax 'f1'"):
        validate_problem({**problem, "features": ["x*f1"]})


def test_branch_scales_require_hidden_layers():
    problem = example("operator")
    problem["operator"].update(branch_hidden=[], branch_adaptive_activation="shared")
    assert not Draft202012Validator(problem_schema()).is_valid(problem)
    with pytest.raises(ValueError, match="branch_adaptive_activation requires at least one hidden layer"):
        validate_problem(problem)
    with pytest.raises(ValueError, match="branch_adaptive_activation requires at least one hidden layer"):
        DeepONet(1, 2, branch_hidden=(), branch_adaptive_activation="shared")


@pytest.mark.parametrize("device", ["cpu", "cpu-xla", "metal", "mps", "cuda", "cuda-mlx", "cuda-xla"])
def test_adaptive_operator_recovers_unseen_sensor_pairs(device):
    info = device_info(device)
    if not info["available"]:
        pytest.skip(info["message"])
    demo = Path(__file__).resolve().parents[1] / "examples" / "adaptive_operator.py"
    result = runpy.run_path(str(demo))["fit_operator"](device=device, dtype=info["dtype"])
    assert result["device"] == device and result["dtype"] == info["dtype"]
    assert result["iterations"] == 1500
    assert max(result["heldout_relative_l2"]) < .02
