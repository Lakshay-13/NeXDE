import subprocess
import sys

import numpy as np
import pytest

import nexde
from nexde import MLP, Problem, Term, Trainer, device_info, example, field, solve
from nexde.jets import JetPlan, forward, initial_jet, pullback


def test_legacy_imports_share_the_same_runtime():
    import pinnfit
    import pinnrun
    from pinnfit.solver import Trainer as PinnfitTrainer
    from pinnrun.solver import Trainer as LegacyTrainer

    assert pinnrun.solve is pinnfit.solve is nexde.solve
    assert LegacyTrainer is PinnfitTrainer is Trainer


def test_fresh_public_import_loads_solver_on_demand():
    script = """
import sys
import nexde

assert "nexde.solver" not in sys.modules
assert "nexde.posterior" not in sys.modules
assert "Trainer" in dir(nexde)
from nexde import Trainer
from nexde.solver import Trainer as NativeTrainer
assert Trainer is NativeTrainer
assert "nexde.posterior" not in sys.modules
import pinnfit
import pinnrun
from nexde import *
for name in nexde.__all__:
    assert getattr(nexde, name) is getattr(pinnfit, name) is getattr(pinnrun, name) is globals()[name]
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr


def test_fourth_mixed_partial_matches_closed_form():
    w = np.array([[.6], [-.8]])
    model = MLP((2, 1, 1), parameters=(w, [.1], [[1.3]], [-.2]))
    points = np.array([[.2, .3], [-.5, .7], [.8, -.4]])
    activation = np.tanh(points @ w + .1)
    expected = 1.3 * w[0]**2 * w[1]**2 * (16*activation - 24*activation**3) * (1 - activation**2)
    found = model.derivatives(points, [(1, 0, 1, 0)])[(0, 0, 1, 1)]
    np.testing.assert_allclose(found, expected, atol=1e-13, rtol=1e-13)


def test_implicit_coordinate_affine_matches_explicit_jets_and_transpose():
    rng = np.random.default_rng(43)
    points = rng.uniform(size=(17, 3))
    plan = JetPlan.from_derivatives([(), (0,), (2, 2), (0, 0, 2, 2)], 3)
    parameters = MLP((3, 12, 8, 2), seed=11).host_parameters()
    exact_jet, exact_tape = forward(parameters, initial_jet(points, plan, np), plan, np)
    compact_jet, compact_tape = forward(parameters, points, plan, np)
    np.testing.assert_allclose(compact_jet, exact_jet, rtol=2e-14, atol=2e-14)
    start = rng.normal(size=compact_jet.shape)
    for actual, expected in zip(pullback(start, compact_tape, plan, np), pullback(start, exact_tape, plan, np)):
        np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=2e-14)
    keep = plan.keys.index((0, 0, 2, 2)), plan.keys.index((2, 2))
    start[[k for k in range(len(plan.keys)) if k not in keep]] = 0
    sparse = pullback(start, compact_tape, plan, np, output_slots=keep)
    for actual, expected in zip(sparse, pullback(start, exact_tape, plan, np)):
        np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=2e-14)


@pytest.mark.parametrize("device", ["cpu", "cpu-xla", "metal", "cuda", "cuda-mlx"])
def test_higher_and_mixed_residual_gradients_match_finite_differences(device):
    if not device_info(device)["available"]:
        pytest.skip(f"{device} unavailable")
    rng = np.random.default_rng(13)
    model = MLP((2, 3, 4, 2), seed=17)
    params = model.host_parameters()
    points = rng.uniform(size=(9, 2))
    u, v = field(0), field(1)
    terms = [Term(points, (u.d(0, 1, 1, 1) - v*u.d(0), v.d(1, 0, 0) + u*v))]
    directions = [rng.normal(size=p.shape) for p in params]

    def objective(sign):
        perturbed = [p + sign * 1e-5 * d for p, d in zip(params, directions)]
        return Trainer(MLP(model.widths, parameters=perturbed), terms).loss()

    expected = (objective(1) - objective(-1)) / 2e-5
    device_model = MLP(model.widths, device=device, parameters=params)
    trainer = Trainer(device_model, terms)
    before, gradients = trainer.loss_and_gradient()
    actual = sum((grad * direction).sum() for grad, direction in zip(gradients, directions))
    assert actual == pytest.approx(expected, rel=5e-5, abs=1e-5)
    trainer.fit(2)
    assert trainer.loss() < before


def test_inverse_problem_and_observation_report(tmp_path):
    result = solve(example("inverse"))
    assert result.report["validation"]["target_met"]
    assert result.model.coefficients["rate"] == pytest.approx(2, rel=.002)
    assert result.report["observation_training_rms"]["calibration"][0] < .001
    path = tmp_path / "inverse.npz"
    result.model.save(path)
    restored = MLP.load(path)
    assert restored.coefficients == result.model.coefficients
    np.testing.assert_array_equal(restored.predict([[.5]]), result([[.5]]))


def test_observation_shape_and_coefficient_names_are_checked_before_training():
    spec = example("inverse")
    spec["observations"][0]["values"]["u"].pop()
    with pytest.raises(ValueError, match="value per point"):
        Problem.from_dict(spec)
    spec = example("inverse")
    spec["coefficients"]["x"] = 1
    with pytest.raises(ValueError, match="distinct from fields and coordinates"):
        Problem.from_dict(spec)


@pytest.mark.parametrize(("optimizer", "steps"), [("adam", 350), ("lbfgs", 20)])
def test_resume_restores_optimizer_and_matches_continuous_fit(tmp_path, optimizer, steps):
    spec = example("inverse")
    spec["training"].pop("lr")
    if optimizer == "adam":
        spec["training"]["lr"] = .03
    complete = solve(spec, optimizer=optimizer, steps=steps)
    partial = solve(spec, optimizer=optimizer, steps=steps//2)
    path = tmp_path / "training.npz"
    partial.save(path)
    resumed = solve(spec, optimizer=optimizer, steps=steps - steps//2, resume=path)
    assert resumed.report["iterations"] == steps
    assert resumed.model.coefficients == complete.model.coefficients
    for actual, expected in zip(resumed.model.host_parameters(), complete.model.host_parameters()):
        np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError, match="checkpoint objective differs"):
        solve(spec, optimizer=optimizer, steps=1, resume=path, seed=18)
    with pytest.raises(FileExistsError):
        resumed.save(path)


def test_clamped_beam_with_exact_value_and_derivative_conditions(tmp_path):
    result = solve(example("beam"))
    assert result.report["validation"]["target_met"]
    derivatives = result.model.derivatives([[0.], [1.]], [(), (0,)])
    for value in derivatives.values():
        np.testing.assert_array_equal(value, 0.)
    path = tmp_path / "beam.npz"
    result.save(path)
    np.testing.assert_array_equal(MLP.load(path).predict([[0.3], [.7]]), result([[.3], [.7]]))


def test_compound_residual_has_native_coordinate_derivatives():
    problem = {"coordinates": {"x": [0, 1]},
               "equations": ["D(x*D(u,x),x) - 4*x", "D(D(u,x)-2*x,x)"],
               "hard_constraints": {"u": {"factor": "x*x"}},
               "reference": ["x*x"],
               "training": {"hidden": [], "optimizer": "lbfgs", "steps": 20, "accuracy_target": 1e-5}}
    run = solve(problem)
    assert run.report["validation"]["target_met"]
