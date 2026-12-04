import json
from pathlib import Path
import runpy
import subprocess
import sys

from jsonschema import Draft202012Validator
import numpy as np
import pytest

from nexde import (FeatureMap, HardConstraint, MultiFidelity, Term, Trainer, capabilities, coefficient,
                   coordinate, device_info, example, field, fit_and_predict, fit_predict_schema, load_model,
                   problem_schema, sample_posterior, solve, validate_problem)


@pytest.mark.parametrize("residual", [False, True])
@pytest.mark.parametrize("custom", [False, True])
def test_stacked_mixed_jet_and_parameter_gradient_match_autograd(residual, custom):
    torch = pytest.importorskip("torch")
    x, y = coordinate(0), coordinate(1)
    model = MultiFidelity(2, fields_per_level=2, low_hidden=(4,), correction_hidden=((3,), (5,)), seed=19,
                          low_activation="sin" if custom else "tanh",
                          correction_activation=("gelu", ["sigmoid"]) if custom else "tanh",
                          residual=residual, coefficients={"k": .73}, feature_map=FeatureMap(2, (x+.2*y, x*y)),
                          hard_constraints=(HardConstraint(0, x+.2*y, 1.+.1*x*y),
                                            HardConstraint(3, .3*y, 1.+.1*x),
                                            HardConstraint(4, -.2*x, 1.+.2*y)))
    weights = list(model.host_parameters())
    gates = [.31, -.53] if residual else [.31]
    weights[-2] = np.array(gates)
    weights[-1] = -np.array(gates)
    model._set_state((*weights, model._coefficients))
    points = np.random.default_rng(519).uniform(-.8, .8, (13, 2))
    mass = np.arange(1., 14.)
    a, b, c, d = (field(i) for i in (0, 1, 4, 5))
    trainer = Trainer(model, [Term(points, (c.d(0, 1, 1)+coefficient("k")*a.d(0)-.37*y,
                                            d.d(0, 1)-b+.12*x), weight=1.7, sample_weights=mass)])
    loss, gradient = trainer.loss_and_gradient()
    assert np.linalg.norm(gradient[0]) > 1e-3

    p = tuple(torch.tensor(item, requires_grad=True) for item in weights)
    inputs = torch.tensor(points, requires_grad=True)
    k = torch.tensor(.73, dtype=inputs.dtype, requires_grad=True)
    tx, ty = inputs.T
    features = torch.stack((tx+.2*ty, tx*ty), dim=-1)
    coarse = (torch.sin if custom else torch.tanh)(features@p[0]+p[1])@p[2]+p[3]
    coarse = torch.stack((tx+.2*ty+(1.+.1*tx*ty)*coarse[:, 0], coarse[:, 1]), dim=-1)

    def higher(previous, weights, gate, activation):
        linear, bias, hidden, offset, output = weights
        joined = torch.cat((features, previous), dim=-1)
        affine = joined@linear+bias
        nonlinear = activation(joined@hidden+offset)@output
        gain = torch.tanh(gate)
        return previous+.1*(gain[0]*affine+gain[1]*nonlinear) if residual else affine+gain[0]*nonlinear

    middle = higher(coarse, p[4:9], p[-2], torch.nn.functional.gelu if custom else torch.tanh)
    middle = torch.stack((middle[:, 0], .3*ty+(1.+.1*tx)*middle[:, 1]), dim=-1)
    fine = higher(middle, p[9:14], p[-1], torch.sigmoid if custom else torch.tanh)
    fine = torch.stack((-.2*tx+(1.+.2*ty)*fine[:, 0], fine[:, 1]), dim=-1)
    fields = torch.cat((coarse, middle, fine), dim=-1)

    def diff(value, axes):
        for axis in axes:
            value = torch.autograd.grad(value.sum(), inputs, create_graph=True)[0][:, axis]
        return value

    wanted = ((), (0, 1), (0, 1, 1))
    actual = model.derivatives(points, wanted)
    for axes in wanted:
        expected = torch.stack([diff(value, axes) for value in fields.T], dim=-1)
        np.testing.assert_allclose(actual[axes], expected.detach().numpy(), rtol=2e-12, atol=2e-13)
    eq0 = diff(fine[:, 0], (0, 1, 1)) + k*diff(coarse[:, 0], (0,)) - .37*ty
    eq1 = diff(fine[:, 1], (0, 1)) - coarse[:, 1] + .12*tx
    expected_loss = 1.7*torch.dot(torch.tensor(mass/mass.sum()), eq0**2+eq1**2)
    expected_gradient = torch.autograd.grad(expected_loss, (*p, k), materialize_grads=True)
    np.testing.assert_allclose(loss, expected_loss.detach().numpy(), rtol=1e-12, atol=2e-13)
    for actual_block, expected in zip(gradient, expected_gradient):
        np.testing.assert_allclose(actual_block, expected.detach().numpy().reshape(actual_block.shape),
                                   rtol=2e-12, atol=2e-13)


@pytest.mark.parametrize("device", ["cpu", "cpu-xla", "metal", "mps", "cuda", "cuda-mlx", "cuda-xla"])
def test_multifidelity_example_on_available_device(device):
    info = device_info(device)
    if not info["available"]:
        pytest.skip(info["message"])
    file = Path(__file__).resolve().parents[1] / "examples" / "multifidelity.py"
    report = runpy.run_path(str(file))["fit_multifidelity"](device=device, dtype=info["dtype"])
    assert (report["device"], report["dtype"]) == (device, info["dtype"])
    assert report["fields"] == ["coarse", "fine"] and max(report["max_absolute_held_out_error"]) < 1e-4


def test_checkpoint_resume_freeze_warm_start_and_conditional_posterior(tmp_path):
    problem = example("multifidelity")
    fit = solve(problem, steps=8, optimizer="adam")
    saved = tmp_path / "stack.npz"
    fit.save(saved)
    coordinates = [[.125], [.375], [.625]]
    restored = load_model(saved)
    assert isinstance(restored, MultiFidelity)
    np.testing.assert_array_equal(restored.predict(coordinates), fit(coordinates))
    continued = solve(problem, steps=12, optimizer="adam", resume=saved)
    ordinary = solve(problem, steps=20, optimizer="adam")
    for first, second in zip(continued.model.host_parameters(), ordinary.model.host_parameters()):
        np.testing.assert_array_equal(first, second)

    changed = {**problem, "multifidelity": {**problem["multifidelity"], "trainable": [False, True]}}
    with pytest.raises(ValueError, match="checkpoint model architecture"):
        solve(changed, steps=1, optimizer="adam", resume=saved)
    tuned = solve(changed, steps=15, optimizer="lbfgs", warm_start=saved)
    np.testing.assert_array_equal(tuned(coordinates)[:, 0], fit(coordinates)[:, 0])
    assert not np.array_equal(tuned(coordinates)[:, 1], fit(coordinates)[:, 1])
    check = sample_posterior(tuned, draws=6, warmup=2, method="hmc", leapfrog_steps=3, step_size=.008)
    assert max(check.acceptance_rate) > 0
    draws = check.predict(coordinates)
    np.testing.assert_array_equal(draws[0, ..., 0], np.broadcast_to(tuned(coordinates)[:, 0], (6, 3)))
    assert np.std(draws[0, :, 1, 1]) > 0

    adapted = sample_posterior(tuned, draws=6, warmup=30, method="hmc", leapfrog_steps=3, step_size=.008,
                               adapt_mass=True)
    for before, block, inverse_mass in zip(tuned.model.host_parameters()[:2], adapted.samples[:2],
                                           adapted.inverse_mass_diagonal[:2], strict=True):
        np.testing.assert_array_equal(block, np.broadcast_to(before, block.shape))
        np.testing.assert_array_equal(inverse_mass, np.ones_like(inverse_mass))
    assert all(np.any(block != 1.) for block in adapted.inverse_mass_diagonal[2:])

    dense = sample_posterior(tuned, draws=6, warmup=30, method="hmc", leapfrog_steps=3, step_size=.008,
                             adapt_mass="dense")
    assert dense.inverse_mass_block_indices == tuple(range(2, len(dense.samples)))
    active_size = sum(np.prod(block.shape[2:]) for block in dense.samples[2:])
    assert dense.inverse_mass_dense.shape == (2, active_size, active_size)
    for before, block in zip(tuned.model.host_parameters()[:2], dense.samples[:2], strict=True):
        np.testing.assert_array_equal(block, np.broadcast_to(before, block.shape))
    assert np.std(dense.predict(coordinates)[0, :, 1, 1]) > 0


def test_distinct_level_objectives_and_json_tools():
    x = np.linspace(.1, .9, 7)[:, None]
    coarse_model = MultiFidelity(1, correction_hidden=((),), low_hidden=(), seed=107)
    objective = Trainer(coarse_model, [Term(x, field() - .7*coordinate(0))])
    _, gradient = objective.loss_and_gradient()
    assert len(objective.groups[0].operator.stages) == 0
    assert all(not np.any(block) for block in gradient[2:])

    request = {"problem": example("multifidelity"), "points": [{"x": .25}, {"x": .5}]}
    schema = fit_predict_schema()
    Draft202012Validator(schema).validate(request)
    assert "multifidelity_solver" in capabilities()["python_builders"]
    assert validate_problem(request["problem"])["fields"] == ("coarse", "fine")
    actual = fit_and_predict(**request)
    completed = subprocess.run([sys.executable, "-m", "nexde", "fit-predict", "-"], input=json.dumps(request),
                               text=True, capture_output=True, timeout=30, check=True)
    assert actual["fields"] == ["coarse", "fine"]
    assert actual["report"]["validation"]["target_met"]
    assert actual["values"] == json.loads(completed.stdout)["values"]
    np.testing.assert_allclose(actual["values"], [[.1875, .5], [.375, .8]], atol=1e-5)

    wrong = {**request["problem"], "multifidelity": {"levels": [["u", "v"], ["fine"]]}}
    with pytest.raises(ValueError, match="equal-sized"):
        validate_problem(wrong)
    mixed = {**request["problem"], "operator": {}}
    assert not Draft202012Validator(problem_schema()).is_valid(mixed)
    with pytest.raises(ValueError, match="own model architecture"):
        validate_problem(mixed)


@pytest.mark.parametrize("device", ["metal", "cuda-mlx"])
def test_shared_stages_match_independent_weighted_terms(device):
    info = device_info(device)
    if not info["available"]:
        pytest.skip(info["message"])
    x, y = coordinate(0), coordinate(1)
    constraints = (HardConstraint(0, .2*x, 1.+x*y), HardConstraint(1, .4*y, 1.+.1*x))
    model = MultiFidelity(2, low_hidden=(5,), correction_hidden=((4,), (7,)), residual=True, seed=12,
                          device=device, dtype=info["dtype"], hard_constraints=constraints, coefficients={"k": .7})
    params = list(model.host_parameters())
    params[-1][:] = [.3, .5]
    params[-2][:] = [-.3, .4]
    with model.backend.scope():
        model._set_state((*map(model.backend.array, params), model._coefficients))
    rng = np.random.default_rng(313)
    terms = [Term(rng.uniform(-.8, .8, (n, 2)), field(i).d(0, 1, 1)+coefficient("k")*x-y,
                  weight=w, sample_weights=np.arange(1., n+1))
             for i, n, w in ((0, 29, .8), (2, 13, 1.2), (1, 19, 2.3))]
    grouped = Trainer(model, terms)
    assert [g.operator.counts for g in grouped.groups] == [(61, 32, 13)]
    total, gradient = grouped.loss_and_gradient()
    losses, gradients = zip(*(Trainer(model, [term]).loss_and_gradient() for term in terms))
    assert total == pytest.approx(sum(losses), rel=2e-6)
    for actual, expected in zip(gradient, zip(*gradients)):
        np.testing.assert_allclose(actual, sum(expected), rtol=2e-5, atol=4e-6)


def test_tiled_observation_preserves_weights_and_partial_last_tile():
    from nexde.solver import _PreparedTerm, _TermGroup, _TiledObservation, _tile_observation

    x = np.linspace(-1., 1., 4209)[:, None]
    c = coordinate(0)
    model = MultiFidelity(1, low_hidden=(6,), correction_hidden=((5,),), seed=617,
                          hard_constraints=(HardConstraint(0, c+.1, 1-c*c),))
    term = Term(x, (field(0)-.8*x[:, 0], field(1)-x[:, 0]**2), weight=1.7)
    prepared = _PreparedTerm(term, model)
    separate = _TermGroup(prepared.plan, (prepared,), model.backend, operator=model)
    tiled = _tile_observation(term, model, 0)
    assert [len(group.stack) for group in tiled.groups] == [512]*8 + [113]
    trainer = Trainer(model, [term], _dynamic_weights=True)
    if sys.platform == "linux":
        assert isinstance(trainer.groups[0], _TiledObservation)
    for weights in (None, np.array([.61])):
        original, original_grad = separate.loss_and_gradient(model.parameters, weights=weights)
        candidate, candidate_grad = tiled.loss_and_gradient(model.parameters, weights=weights)
        assert candidate == pytest.approx(original, rel=5e-15)
        assert tiled.loss(model.parameters, weights=weights) == pytest.approx(original, rel=5e-15)
        for actual, expected in zip(candidate_grad, original_grad):
            np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=5e-14)
    assert _tile_observation(Term(x, field().d(0)-x[:, 0]), model, 0) is None
