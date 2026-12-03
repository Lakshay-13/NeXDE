"""Check joint readout and physical coefficient refinement."""

import json

import numpy as np
import pytest
from jsonschema import Draft202012Validator

from nexde import MLP, Term, Trainer, capabilities, coefficient, device_info, example, field, solve
from nexde.cli import main
from nexde.tooling import fit_and_predict, fit_predict_schema


@pytest.mark.parametrize("device", ("cpu", "cpu-xla", "metal", "mps", "cuda", "cuda-mlx", "cuda-xla"))
def test_readout_fits_coupled_inverse_fields(device):
    info = device_info(device)
    if not info["available"]:
        pytest.skip(info["message"])
    result = solve(example("inverse-field"), optimizer="readout", steps=12, device=device)
    x = np.linspace(.047, .971, 41)[:, None]
    expected = np.concatenate((x + x*x, 1 + 2*x), axis=1)
    assert result.report["device"] == device
    assert result.report["validation"]["target_met"] is True
    assert result.model.coefficients["slope"] == pytest.approx(2., abs=2e-5)
    np.testing.assert_allclose(result(x), expected, atol=3e-5, rtol=3e-5)


def test_readout_linearizes_weighted_residuals_with_nonlinear_coefficients():
    points = np.linspace(.07, .94, 23)[:, None]
    u = field()
    terms = (Term(points, u.d(0) - coefficient("rate")**2),
             Term(points, u - (1 + 2.25*points[:, 0]), weight=3.,
                  sample_weights=np.arange(1., 24.)))
    model = MLP((1, 1), coefficients={"rate": .8}, seed=7)
    trainer = Trainer(model, terms, optimizer="readout")
    probe = trainer._readout
    probe._prepare(model.parameters)
    parameters = np.concatenate([array.reshape(-1) for array in model._state()])
    residual, jacobian = probe._residual_system(parameters, True)
    loss, native = trainer.loss_and_gradient()
    assert residual @ residual == pytest.approx(loss)
    np.testing.assert_allclose(2*jacobian.T @ residual, np.concatenate([a.ravel() for a in native]),
                               atol=2e-13, rtol=2e-13)
    trainer.fit(12)
    assert trainer.loss() < 1e-18
    assert model.coefficients["rate"] == pytest.approx(1.5, abs=1e-9)
    np.testing.assert_allclose(model.predict(points), 1 + 2.25*points, atol=1e-9)


def test_readout_resume_preserves_damping_and_accepted_step_count(tmp_path):
    problem = example("inverse-field")
    first = solve(problem, optimizer="readout", steps=2)
    checkpoint = tmp_path / "refinement.npz"
    first.save(checkpoint)
    resumed = solve(problem, optimizer="readout", steps=9, resume=checkpoint)
    direct = solve(problem, optimizer="readout", steps=11)
    assert resumed.report["iterations"] == 11
    assert resumed.report["readout"] == direct.report["readout"]
    assert resumed.model.coefficients == direct.model.coefficients
    for actual, expected in zip(resumed.model.host_parameters(), direct.model.host_parameters(), strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_rejected_readout_step_leaves_the_model_unchanged():
    points = np.linspace(.05, .95, 15)[:, None]
    model = MLP((1, 3, 1), coefficients={"k": .2}, seed=51)
    trainer = Trainer(model, (Term(points, field() - coefficient("k") - 1),
                             Term(points, coefficient("k") - 2)), optimizer="readout", lr=1e8)
    saved = tuple(np.array(p, copy=True) for p in model._state())
    original_damping = trainer._readout.damping
    trainer.step()
    assert trainer._readout.accepted == 0
    assert trainer._readout.damping > original_damping
    for actual, expected in zip(model._state(), saved, strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_readout_handles_rank_deficient_features_and_keeps_hidden_scales():
    points = np.linspace(.06, .93, 19)[:, None]
    expected = 1 + 3*np.tanh(1.2*(.5*points[:, 0] + .2))
    parameters = (np.array([[.5, .5]]), np.array([.2, .2]), np.zeros((2, 1)), np.zeros(1), np.array([1.2]))
    model = MLP((1, 2, 1), parameters=parameters, adaptive_activation="shared")
    trainer = Trainer(model, (Term(points, field()-expected),), optimizer="readout")
    trainer.fit(8)
    np.testing.assert_allclose(model.predict(points)[:, 0], expected, atol=1e-10)
    hidden_weights, hidden_bias, _, _, scales = model.host_parameters()
    np.testing.assert_array_equal(hidden_weights, parameters[0])
    np.testing.assert_array_equal(hidden_bias, parameters[1])
    np.testing.assert_array_equal(scales, parameters[-1])


def test_readout_is_available_in_json_and_cli(tmp_path, capsys):
    problem = example("inverse")
    problem["training"].update(optimizer="readout", lr=1, steps=8)
    request = {"problem": problem, "points": [{"x": .2}, {"x": .8}]}
    schema = Draft202012Validator(fit_predict_schema())
    schema.validate(request)
    assert "readout" in capabilities()["optimizers"]
    result = fit_and_predict(**request)
    np.testing.assert_allclose(result["values"], [[.4], [1.6]], atol=1e-8)
    assert result["report"]["readout"]["accepted_steps"] > 0
    path = tmp_path / "inverse.json"
    path.write_text(json.dumps(problem))
    assert main(["solve", str(path), "--optimizer", "readout"]) == 0
    assert json.loads(capsys.readouterr().out)["optimizer"] == "readout"
    problem["training"]["adaptive_every"] = 2
    assert not schema.is_valid(request)
    with pytest.raises(ValueError, match="fixed MSE"):
        solve(problem)
    with pytest.raises(ValueError, match="pointwise MSE"):
        Trainer(MLP((1, 1)), (Term([[0]], field(), loss="mae"),), optimizer="readout")
