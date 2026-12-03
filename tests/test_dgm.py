import json
from pathlib import Path
import runpy
import subprocess
import sys

from jsonschema import Draft202012Validator
import numpy as np
import pytest

from nexde import (DeepGalerkin, FeatureMap, HardConstraint, Term, Trainer, capabilities, coefficient,
                   coordinate, device_info, example, field, fit_and_predict, fit_predict_schema, load_model,
                   problem_schema, sample_posterior, solve, validate_problem)


@pytest.mark.parametrize("custom", [False, True])
def test_dgm_gates_and_mixed_derivatives_match_torch(custom):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(391)
    sample = rng.uniform(-.7, .7, (9, 2))
    x, y = coordinate(0), coordinate(1)
    a, b = field(0), field(1)
    model = DeepGalerkin(2, outputs=2, width=4, layers=2, coefficients={"k": .57}, seed=15,
                         gate_activation="sigmoid" if custom else "tanh",
                         candidate_activation="sin" if custom else "tanh",
                         output_activation="gelu" if custom else "identity",
                         feature_map=FeatureMap(2, (x-.1*y, x*y, y+.3*x*x)),
                         hard_constraints=(HardConstraint(0, .3*x*y, 1+.17*x*x),))
    mass = np.arange(1., len(sample)+1)
    terms = (Term(sample, (a.d(0, 0, 1)+coefficient("k")*b.d(0)-x, b.d(0, 1)+a-.5*y),
                  weight=1.7, sample_weights=mass),)
    loss, grads = Trainer(model, terms).loss_and_gradient()
    values = model.derivatives(sample, ((), (0, 1), (0, 0, 1), (0, 1, 1, 1)))

    source = torch.tensor(sample, requires_grad=True)
    tx, ty = source.T
    inputs = torch.stack((tx-.1*ty, tx*ty, ty+.3*tx*tx), dim=1)
    params = tuple(torch.tensor(v, requires_grad=True) for v in model.host_parameters())
    k = torch.tensor(.57, dtype=source.dtype, requires_grad=True)
    gate = torch.sigmoid if custom else torch.tanh
    candidate_function = torch.sin if custom else torch.tanh
    state = gate(inputs@params[0]+params[1])
    for i in (2, 6):
        joined = torch.cat((inputs, state), dim=1)
        update, forget, reset = (gate(joined@w+off) for w, off in zip(params[i].split(4, dim=1), params[i+1].split(4)))
        candidate = candidate_function(torch.cat((inputs, state*reset), dim=1)@params[i+2]+params[i+3])
        state = (1-forget)*candidate + update*state
    output = state@params[-2]+params[-1]
    out0, out1 = (torch.nn.functional.gelu(output) if custom else output).T
    out0 = .3*tx*ty + (1.+.17*tx*tx)*out0

    def derivative(value, axes):
        for axis in axes:
            value = torch.autograd.grad(value.sum(), source, create_graph=True)[0][:, axis]
        return value

    for axes, value in values.items():
        expected = torch.stack((derivative(out0, axes), derivative(out1, axes)), dim=1)
        np.testing.assert_allclose(value, expected.detach(), rtol=4e-12, atol=5e-13)
    eq1 = derivative(out0, (0, 0, 1)) + k*derivative(out1, (0,)) - tx
    eq2 = derivative(out1, (0, 1)) + out0 - .5*ty
    expected = 1.7*torch.dot(torch.tensor(mass/mass.sum()), eq1**2+eq2**2)
    expected_grads = torch.autograd.grad(expected, (*params, k))
    assert all(np.linalg.norm(g) > 1e-6 for g in grads)
    np.testing.assert_allclose(loss, expected.detach(), rtol=2e-13)
    for value, control in zip(grads, expected_grads):
        np.testing.assert_allclose(value, control.detach().numpy().reshape(value.shape), rtol=4e-12, atol=5e-13)


@pytest.mark.parametrize("device", ["cpu", "cpu-xla", "metal", "mps", "cuda", "cuda-mlx", "cuda-xla"])
def test_independent_burgers_example(device):
    info = device_info(device)
    if not info["available"]:
        pytest.skip(info["message"])
    file = Path(__file__).resolve().parents[1]/"examples"/"deep_galerkin.py"
    measured = runpy.run_path(str(file))["fit_burgers"](device=device, dtype=info["dtype"])
    assert (measured["device"], measured["dtype"]) == (device, info["dtype"])
    assert measured["held_out_relative_l2"] < .015 and measured["max_boundary"] < 1e-6


def test_dgm_checkpoint_resume_and_posterior_predictions(tmp_path):
    problem = {**example("dgm"), "dgm": {"width": 5, "layers": 1}}
    settings = {"interior": 21, "validation": 19, "accuracy_target": None, "optimizer": "adam"}
    fit = solve(problem, steps=4, **settings)
    path = tmp_path/"dgm.npz"
    fit.save(path)
    probes = [[.2, .4], [.45, .8]]
    restored = load_model(path)
    assert isinstance(restored, DeepGalerkin)
    np.testing.assert_array_equal(restored.predict(probes), fit(probes))
    active = solve(problem, steps=6, resume=path, **settings)
    complete = solve(problem, steps=10, **settings)
    for first, second in zip(active.model.host_parameters(), complete.model.host_parameters()):
        np.testing.assert_array_equal(first, second)
    changed = {**problem, "dgm": {"width": 5, "layers": 2}}
    with pytest.raises(ValueError, match="model architecture"):
        solve(changed, steps=1, resume=path, **settings)
    posterior = sample_posterior(active, draws=3, warmup=0, chains=1, leapfrog_steps=2, step_size=.004)
    prediction = posterior.predict(probes)
    assert prediction.shape == (1, 3, 2, 1)
    assert np.isfinite(prediction).all() and np.std(prediction[0, :, 0, 0]) > 0


def test_dgm_schema_and_cli_use_the_same_field():
    request = {"problem": example("dgm"), "points": [{"t": 0., "x": .3}, {"t": 0., "x": -.4}]}
    Draft202012Validator(fit_predict_schema()).validate(request)
    assert "dgm_solver" in capabilities()["python_builders"]
    out = fit_and_predict(**request)
    completed = subprocess.run([sys.executable, "-m", "nexde", "fit-predict", "-"], input=json.dumps(request),
                               text=True, capture_output=True, timeout=35, check=True)
    assert out["report"]["validation"]["target_met"]
    assert out["report"]["dgm"] == json.loads(completed.stdout)["report"]["dgm"] == {"width": 12, "layers": 2}
    np.testing.assert_allclose(out["values"], json.loads(completed.stdout)["values"], atol=5e-15)
    wrong = {**request["problem"], "dgm": {"width": False}}
    assert not Draft202012Validator(problem_schema()).is_valid(wrong)
    with pytest.raises(ValueError, match="dgm width"):
        validate_problem(wrong)
