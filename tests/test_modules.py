"""Custom field programs, independent analytic jets and portable optimizer state."""
import json

import numpy as np
import pytest

import nexde as nx


class Skip(nx.Module):
    def __init__(self):
        self.body = nx.Sequential(nx.Linear(2, 3), nx.Tanh(), nx.Linear(3, 1))
        self.gain = nx.Parameter(.5)

    def forward(self, x):
        return self.body(x) + self.gain*x[:, :1]*x[:, 1:]**2


def test_registration_shared_parameters_and_state():
    layer = nx.Linear(2, 2, seed=1)
    module = nx.nn.Sequential(layer, nx.Sin(), layer)
    state = module.state_dict()
    assert list(state) == ["layers.0.weight", "layers.0.bias"]
    module(nx.Tensor([[.2, .1]])).sum().backward()
    assert all(p.grad is not None for p in module.parameters())
    module.zero_grad()
    assert all(p.grad is None for p in module.parameters())
    with pytest.raises(ValueError, match="finite"):
        module.load_state_dict({"layers.0.weight": np.zeros((2, 2)), "layers.0.bias": [np.nan, 0.]})
    np.testing.assert_array_equal(module.state_dict()["layers.0.weight"], state["layers.0.weight"])


def test_mixed_partials_and_parameter_gradients():
    solver = nx.solver_2d((0, 1), (0, 1), "D(u,x,y)+D(u,x)-u", model=Skip,
                          additional_loss=lambda c: c.fields["u"].square().mean())
    fit = solver.fit(2, seed=33, interior=8)
    loss, gradient = fit.trainer.loss_and_gradient()
    assert np.isfinite(loss)
    fit.model.parameters = tuple(np.asarray(p) for p in fit.model.parameters)
    for param, g in zip(fit.model.parameters, gradient, strict=True):
        for idx in np.ndindex(param.shape):
            old = param[idx]
            param[idx] = old + 1e-5
            high = fit.trainer.loss()
            param[idx] = old - 1e-5
            low = fit.trainer.loss()
            param[idx] = old
            assert g[idx] == pytest.approx((high-low)/2e-5, abs=1e-8)
    points = np.array([[.1, .3], [.4, .9]])
    u = fit.model.derivatives(points, [(0, 1), (0, 1, 1)])
    w, b, out, _, gain = fit.model.host_parameters()
    h = np.tanh(points@w+b)
    np.testing.assert_allclose(u[0, 1], (-2*h*(1-h*h)*w[0]*w[1])@out + 2*gain*points[:, 1:])
    np.testing.assert_allclose(u[0, 1, 1], ((6*h*h-2)*(1-h*h)*w[0]*w[1]**2)@out + 2*gain)


@pytest.mark.parametrize("optimizer", ["adam", "lbfgs"])
def test_independent_fields_roundtrip_and_exact_continuation(tmp_path, optimizer):
    def one():
        return nx.Sequential(nx.Linear(1, 4), nx.Sigmoid(), nx.Linear(4, 1))

    solver = nx.solver_1d((0, 1), ["D(u,x)-v", "D(v,x)+u"], fields=["u", "v"],
                          models={"v": one, "u": one}, training={"optimizer": optimizer, "seed": 22})
    points = [[.1], [.7]]
    partial = solver.fit(3)
    path = tmp_path/"model.npz"
    partial.save(path)
    np.testing.assert_array_equal(nx.load_model(path).predict(points), partial(points))
    continued = solver.fit(4, resume=path)
    full = solver.fit(7)
    for a, b in zip(full.model.parameters, continued.model.parameters, strict=True):
        np.testing.assert_array_equal(a, b)
    assert continued.report["resumed_from_iteration"] == 3
    assert not np.allclose(partial(points), continued(points))
    with pytest.raises(ValueError, match="architecture"):
        solver.fit(1, resume=path, model=nx.Linear(1, 2))
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    spec = json.loads(arrays["spec"].item())
    spec["graph"][0][0] = "load"
    arrays["spec"] = json.dumps(spec)
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="module checkpoint"):
        nx.load_model(path)


def test_feature_derivatives_and_template_ownership():
    model = nx.Linear(2, 1, seed=1)
    state = model.state_dict()
    solver = nx.solver_1d((0, 1), "D(u,x,x)+u", features=["x", "sin(x)"])
    fit = solver.fit(2, model=model)
    points = np.array([[.2], [.8]])
    np.testing.assert_array_equal(model.state_dict()["weight"], state["weight"])
    model.load_state_dict(fit.model.state_dict())
    jets = fit.model.derivatives(points, [(), (0,), (0, 0)])
    np.testing.assert_allclose(jets[()], model(nx.Tensor(np.hstack([points, np.sin(points)]))).numpy())
    np.testing.assert_allclose(jets[0, 0], -np.sin(points)*model.weight.numpy()[1, 0])


def test_reject_batch_dependence_and_wrong_fields():
    class Batch(nx.Module):
        def __init__(self):
            self.k = nx.Parameter(.5)

        def forward(self, x):
            return self.k*(x-x.mean(axis=0))

    solver = nx.solver_1d((0, 1), "D(u,x)")
    with pytest.raises(ValueError, match="independently"):
        solver.fit(1, model=Batch())
    with pytest.raises(ValueError, match="exactly"):
        solver.fit(1, models={"v": Batch()})
    with pytest.raises(ValueError, match="shape"):
        solver.fit(1, model=nx.Linear(1, 2))
    with pytest.raises(ValueError, match="both"):
        solver.fit(1, model=Batch(), models={"u": Batch()})
