"""End-to-end nonlinear residual kernels on available MLX devices."""

import numpy as np
import pytest

import nexde as nx


@pytest.mark.parametrize("device", ("metal", "cuda-mlx"))
@pytest.mark.parametrize("optimizer", ("adam", "lbfgs"))
def test_nonlinear_residual_gradient_and_resume(device, optimizer, tmp_path):
    if not nx.device_info(device, dtype="float32")["available"]:
        pytest.skip(f"{device} is unavailable")
    points = np.random.default_rng(7023).uniform(.1, .9, (153, 2))
    u, v, rate = nx.field(), nx.field(1), nx.coefficient("rate")
    x = nx.coordinate(0)
    terms = [
        nx.Term(points, (u.d(0, 1) + nx.sin(u) * v.d(1) - rate * (v**3 + u),
                         nx.exp(-u**2) / (1 + v**2) - nx.tanh(rate * v.d(0))),
                1.125, sample_weights=np.linspace(0., 1., len(points))),
        nx.Term(points[:17], (u.d(0, 1) - v.d(1)) ** 2 + nx.cos(u) * rate, .5),
        nx.Term(points[:7], u - v + .07),
    ]

    def make(route):
        model = nx.MLP((2, 11, 9, 2), dtype="float32", device=route, seed=904,
                       coefficients={"rate": .45}, hard_constraints=(nx.HardConstraint(0, x, 1-x*x),))
        return nx.Trainer(model, terms, optimizer=optimizer)

    trainer = make(device)
    assert trainer.execution_engine == ("cuda" if device == "cuda-mlx" else "metal")
    loss, gradients = trainer.loss_and_gradient()
    ref, expected = make("cpu").loss_and_gradient()
    np.testing.assert_allclose(loss, ref, rtol=3e-5, atol=3e-6)
    for value, target in zip(gradients, expected, strict=True):
        np.testing.assert_allclose(np.array(value), target, rtol=3e-5, atol=3e-6)
    trainer.fit(3)
    path = tmp_path / "saved.npz"
    trainer.save(path)
    loaded = nx.Trainer.load(path, terms, device=device)
    assert loaded.iteration == 3 and loaded.execution_engine == trainer.execution_engine
    for a, b in zip(trainer.model._state(), loaded.model._state(), strict=True):
        np.testing.assert_array_equal(np.array(a), np.array(b))
    trainer.fit(3)
    loaded.fit(3)
    for a, b in zip(trainer.model._state(), loaded.model._state(), strict=True):
        np.testing.assert_allclose(np.array(a), np.array(b), rtol=3e-6, atol=3e-6)


@pytest.mark.parametrize("device", ("metal", "cuda-mlx"))
def test_non_integer_power_uses_array_path(device):
    if not nx.device_info(device, dtype="float32")["available"]:
        pytest.skip(f"{device} is unavailable")
    model = nx.MLP((1, 8, 1), dtype="float32", device=device)
    trainer = nx.Trainer(model, [nx.Term([[.1], [.2]], (1 + nx.field()**2)**.5)])
    assert trainer.execution_engine == "mlx"
    assert np.isfinite(trainer.step())
