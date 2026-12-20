"""Verify loss balancing, checkpoints and tool validation through the public interface."""

import json
import subprocess
import sys

import numpy as np
import pytest

from nexde import MLP, Term, Trainer, device_info, field, fit_and_predict, fit_predict_schema, solve, validate_problem


def _problem():
    return {
        "version": 1, "coordinates": {"x": [0, 1]}, "equations": ["5*(D(u,x)-2)"],
        "conditions": [{"name": "left", "at": {"x": "low"}, "residual": "u-1", "weight": 2}],
        "reference": ["1+2*x"],
        "training": {"hidden": [], "interior": 17, "validation": 23, "steps": 1, "seed": 6407,
                     "adaptive_every": 1, "adaptive_weights": "gradient", "adaptive_sampling": False},
    }


@pytest.mark.parametrize("device", ["cpu", "cpu-xla", "metal", "mps", "cuda", "cuda-mlx", "cuda-xla"])
def test_gradient_weights_match_analytic_step_and_resume(tmp_path, device):
    dtype = "float64" if device == "cpu" else "float32"
    if not device_info(device, dtype=dtype)["available"]:
        pytest.skip(f"{device} unavailable")
    definition = _problem()
    options = {"device": device, "dtype": dtype}
    one = solve(definition, **options)
    w, b = (float(p.item()) for p in one.model.host_parameters())
    ratio = np.clip(abs(50 * (w - 2)) / abs(b - 1), 1e-3, 1e3)
    assert one.report["adaptation"]["final_weights"] == pytest.approx({"residual": 1., "left": 1.8 + .2*ratio},
                                                                     rel=2e-5)

    settings = {**options, "adaptive_every": 3}
    whole = solve(definition, steps=9, **settings)
    first = solve(definition, steps=4, **settings)
    checkpoint = tmp_path/"checkpoint.npz"
    first.save(checkpoint)
    remaining = solve(definition, steps=5, resume=checkpoint, **settings)
    assert remaining.report["adaptation"] == whole.report["adaptation"]
    for expected, actual in zip(whole.trainer.terms, remaining.trainer.terms):
        np.testing.assert_array_equal(expected.points, actual.points)
    np.testing.assert_array_equal(whole([[.13], [.97]]), remaining([[.13], [.97]]))
    with pytest.raises(ValueError, match="adaptation settings"):
        solve(definition, steps=2, resume=checkpoint, adaptive_sampling=True, **settings)


def test_gradient_weighting_schema_cli_and_invalid_topology(tmp_path):
    import jsonschema

    definition = _problem()
    request = {"problem": definition, "points": [{"x": .23}], "steps": 2}
    jsonschema.validate(request, fit_predict_schema())
    report = fit_and_predict(**request)["report"]
    assert report["adaptation"]["weighting"] == "gradient"
    assert not report["adaptation"]["resampling"]
    raw = _problem()
    raw.pop("training")
    path = tmp_path/"problem.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    cmd = [sys.executable, "-m", "nexde", "solve", str(path), "--steps", "2", "--adaptive-every", "1",
           "--adaptive-weights", "gradient", "--no-adaptive-sampling"]
    output = subprocess.run(cmd, check=True, capture_output=True, text=True)
    assert json.loads(output.stdout)["adaptation"]["weighting"] == "gradient"
    with pytest.raises(ValueError, match="conditions or observations"):
        validate_problem({**definition, "conditions": []})
    with pytest.raises(ValueError, match="requires adaptive_every"):
        solve(definition, adaptive_every=None)


@pytest.mark.parametrize("optimizer", ["adam", "lbfgs"])
def test_minimax_weights_and_resume(tmp_path, optimizer):
    settings = {"adaptive_weights": "minimax", "adaptive_rate": .4, "optimizer": optimizer}
    definition = _problem()
    one = solve(definition, **settings)
    w, b = (float(p.item()) for p in one.model.host_parameters())
    losses = np.array([25 * (w - 2)**2, (b - 1)**2])
    base = np.array([1., 2.])
    mass = base * np.exp(.4 * losses / losses.max())
    expected = .001 * base + .999 * base.sum() * mass / mass.sum()
    actual = one.report["adaptation"]
    assert actual["rate"] == .4
    assert actual["final_weights"] == pytest.approx(dict(zip(("residual", "left"), expected)))
    assert sum(actual["final_weights"].values()) == pytest.approx(3.)

    settings["adaptive_every"] = 3
    continuous = solve(definition, steps=11, **settings)
    first = solve(definition, steps=5, **settings)
    checkpoint = tmp_path / "minimax.npz"
    first.save(checkpoint)
    resumed = solve(definition, steps=6, resume=checkpoint, **settings)
    np.testing.assert_array_equal(continuous([[.11], [.57], [.91]]), resumed([[.11], [.57], [.91]]))
    assert resumed.report["adaptation"] == continuous.report["adaptation"]
    with pytest.raises(ValueError, match="adaptation settings"):
        solve(definition, steps=1, resume=checkpoint, **{**settings, "adaptive_rate": .9})


def test_fixed_reweighting_keeps_original_term_order_across_jet_plans():
    points = [[.1], [.7]]
    u = field()
    terms = (Term(points, u.d(0)-2), Term(points, u), Term(points, u.d(0)+1))
    model = MLP((1, 1), parameters=(np.array([[.5]]), np.array([.2])))
    trainer = Trainer(model, terms, _dynamic_weights=True)
    with pytest.raises(ValueError, match="one adaptive weight"):
        trainer._update_fixed_weights([1, 2])
    trainer._update_fixed_weights([2, 3, 5])
    expected = Trainer(model, trainer.terms)
    actual_loss, actual_grad = trainer.loss_and_gradient()
    expected_loss, expected_grad = expected.loss_and_gradient()
    assert actual_loss == expected_loss == trainer.loss()
    np.testing.assert_array_equal(actual_grad[0], expected_grad[0])
    np.testing.assert_array_equal(actual_grad[1], expected_grad[1])


@pytest.mark.parametrize("device", ["cpu-xla", "metal", "cuda-xla", "cuda-mlx"])
def test_fixed_adaptation_uses_one_training_graph(monkeypatch, device):
    if not device_info(device)["available"]:
        pytest.skip(f"{device} unavailable")
    graphs = []
    compiled = Trainer._compile_steps

    def track(self):
        graphs.append(self)
        return compiled(self)

    monkeypatch.setattr(Trainer, "_compile_steps", track)
    result = solve(_problem(), steps=10, device=device, adaptive_every=2, adaptive_weights="minimax")
    assert graphs == [result.trainer]
    assert result.report["adaptation"]["final_weights"]["residual"] > 1.


def test_minimax_tool_schema_and_cli_rate(tmp_path):
    import jsonschema

    definition = _problem()
    definition["training"].update(adaptive_weights="minimax", adaptive_rate=.4)
    request = {"problem": definition, "points": [[.2]]}
    jsonschema.validate(request, fit_predict_schema())
    assert fit_and_predict(**request)["report"]["adaptation"]["rate"] == .4
    path = tmp_path / "minimax.json"
    path.write_text(json.dumps(definition), encoding="utf-8")
    output = subprocess.run([sys.executable, "-m", "nexde", "solve", str(path), "--adaptive-rate", ".3"],
                            check=True, capture_output=True, text=True)
    assert json.loads(output.stdout)["adaptation"]["rate"] == .3
    with pytest.raises(ValueError, match="adaptive_rate requires minimax"):
        solve(definition, adaptive_weights="residual")
    with pytest.raises(ValueError, match="adaptive_rate must be positive"):
        solve(definition, adaptive_rate=0)


@pytest.mark.parametrize("mode", ["softadapt", "relobralo"])
def test_relative_progress_matches_hand_computation_and_resume(mode, tmp_path):
    data = _problem()
    data["training"]["adaptive_weights"] = mode
    first = solve(data)
    weight, bias = (p.item() for p in first.model.host_parameters())
    base = MLP((1, 1), seed=data["training"]["seed"])
    w0, b0 = (p.item() for p in base.host_parameters())
    initial = np.array([25*(w0-2)**2, (b0-1)**2])
    current = np.array([25*(weight-2)**2, (bias-1)**2])
    scores = current / (initial + 1e-12)
    expected = 2*np.exp(scores-scores.max())
    expected *= np.array([1., 2.]) / np.exp(scores-scores.max()).sum()
    np.testing.assert_allclose([t.weight for t in first.trainer.terms], expected, rtol=1e-12, atol=1e-12)
    settings = {"adaptive_sampling": True, "adaptive_every": 2, "seed": 981}
    partial = solve(data, steps=5, **settings)
    path = tmp_path/"progress.npz"
    partial.save(path)
    resumed = solve(data, resume=path, steps=6)
    full = solve(data, steps=11, **settings)
    assert resumed.report["adaptation"] == full.report["adaptation"]
    assert resumed.trainer._balance_state == full.trainer._balance_state
    np.testing.assert_array_equal(resumed([[.22], [.77]]), full([[.22], [.77]]))
