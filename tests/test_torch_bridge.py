"""Optional Torch integration measured against analytic jets and the native runtime."""
import numpy as np
import pytest

import nexde as nx

torch = pytest.importorskip("torch")


class External(torch.nn.Module):
    def __init__(self, factor=2.):
        super().__init__()
        self.a = torch.nn.Parameter(torch.tensor(.25))
        self.register_buffer("factor", torch.tensor(factor))

    def forward(self, x):
        return self.factor*self.a*x[:, :1]**3 * x[:, 1:].sin()


@pytest.mark.parametrize("optimizer", ["adam", "lbfgs"])
def test_external_module_mixed_derivatives_and_resume(tmp_path, optimizer):
    m = External()
    solver = nx.solver_2d((0, 1), (0, 1), "D(u,x,y)+u-1", model=m,
                          training={"optimizer": optimizer, "seed": 1, "interior": 32})
    partial = solver.fit(2)
    assert partial.report["backend"] == "torch"
    points = np.array([[.1, .3], [.7, .4]])
    x, y = points.T
    a = partial.model.state_dict()["a"].item()
    assert a != .25 and m.a.item() == .25 and m.training
    jets = partial.model.derivatives(points, [(0, 0, 1), (1, 1)])
    np.testing.assert_allclose(jets[0, 0, 1][:, 0], 12*a*x*np.cos(y))
    np.testing.assert_allclose(jets[1, 1][:, 0], -2*a*x**3*np.sin(y))
    path = tmp_path/"torch.npz"
    partial.save(path)
    with pytest.raises(ValueError, match="original PyTorch"):
        nx.load_model(path)
    with pytest.raises(ValueError, match="frozen"):
        nx.load_model(path, model=External(3.))
    np.testing.assert_array_equal(nx.load_model(path, model=m).predict(points), partial(points))
    np.testing.assert_array_equal(solver.fit(2, resume=path)(points), solver.fit(4)(points))


@pytest.mark.parametrize("custom", [False, True])
def test_equal_network_extra_loss_and_updates(tmp_path, custom):
    module = nx.Sequential(nx.Linear(2, 5, seed=1), nx.Tanh(), nx.Linear(5, 1, seed=2)) if custom else None
    solver = nx.solver_1d((0, 1), "D(u,x,x)+k*u", model=module,
                          additional_loss=lambda c: (c.derivative("u", "x")**2).mean(),
                          features=["sin(x)", "x"], coefficients={"k": .7},
                          conditions=[nx.Condition.initial({"x": 0}, "u-1")],
                          training={"interior": 32, "hidden": [5], "seed": 6})
    native = solver.fit(4, backend="native")
    foreign = solver.fit(4, backend="torch")
    for a, b in zip(native.model.host_parameters(), foreign.model.host_parameters(), strict=True):
        np.testing.assert_allclose(a, b, atol=1e-12, rtol=1e-12)
    assert native.model.coefficients == pytest.approx(foreign.model.coefficients, abs=1e-12)
    loss, bars = native.trainer.loss_and_gradient()
    ref_loss, ref_bars = foreign.trainer.loss_and_gradient()
    assert loss == pytest.approx(ref_loss, abs=1e-12)
    for a, b in zip(bars, ref_bars, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-12, rtol=1e-12)
    path = tmp_path/"state.npz"
    foreign.save(path)
    np.testing.assert_array_equal(nx.load_model(path).predict([[.1]]), foreign([[.1]]))
    np.testing.assert_array_equal(solver.fit(2, resume=path, backend="torch")([[.1]]),
                                  solver.fit(6, backend="torch")([[.1]]))


def test_torch_field_dict_and_errors(tmp_path):
    fields = {"u": torch.nn.Linear(1, 1), "v": torch.nn.Linear(1, 1)}
    solver = nx.solver_1d((0, 1), ["D(u,x)-v", "D(v,x)+u"], fields=["u", "v"])
    fit = solver.fit(3, models=fields)
    path = tmp_path/"both.npz"
    fit.save(path)
    np.testing.assert_array_equal(nx.load_model(path, model=fields).predict([[.4]]), fit([[.4]]))
    with pytest.raises(TypeError, match="NeXDE"):
        solver.fit(1, models=fields, backend="native")
    with pytest.raises(ValueError, match="backend"):
        solver.fit(1, backend="unknown")
    with pytest.raises(ValueError, match="shape"):
        solver.fit(1, model=torch.nn.Linear(1, 1))
    with pytest.raises(ValueError, match="requires cpu"):
        solver.fit(1, models=fields, device="cpu-xla")


def test_seeded_external_factory_repeats_and_rng_state():
    def make():
        return torch.nn.Sequential(torch.nn.Linear(1, 3), torch.nn.Tanh(), torch.nn.Linear(3, 1))

    solver = nx.solver_1d((0, 1), "D(u,x)+u", model=make)
    before = torch.get_rng_state()
    fits = solver.fit(3, seeds=[8, 12], repeats=2, workers=1)
    assert torch.equal(before, torch.get_rng_state())
    for row in fits:
        np.testing.assert_array_equal(row([[.1]]), solver.fit(3, seed=row.seed)([[.1]]))
    assert not np.allclose(fits[0]([[.1]]), fits[1]([[.1]]))


def test_neural_skip_with_joint_physics_and_data_on_same_points():
    class Skip(nx.Module):
        def __init__(self):
            self.layers = nx.Sequential(nx.Linear(1, 8), nx.Tanh(), nx.Linear(8, 1))

        def forward(self, x):
            return self.layers(x) + x.sin()*.25

    solver = nx.solver_1d((0, 1), "D(u,x,x)+sin(x)", model=Skip,
                          additional_loss=lambda c: (c.fields["u"]-c.coords["x"].sin()).square().mean())
    options = dict(seed=9, interior=1024, adaptive_every=2)
    native, other = (solver.fit(4, **options, backend=b) for b in ("native", "torch"))
    for a, b in zip(native.model.host_parameters(), other.model.host_parameters(), strict=True):
        np.testing.assert_allclose(a, b, atol=1e-12)
    assert native.trainer.loss() == pytest.approx(other.trainer.loss(), abs=1e-12)


def test_lazy_torch_import_in_spawned_factory_matches_serial_resume(tmp_path):
    def make():
        import torch as local_torch
        return local_torch.nn.Sequential(local_torch.nn.Linear(1, 6), local_torch.nn.Tanh(),
                                         local_torch.nn.Linear(6, 1))

    solver = nx.solver_1d((0, 1), "D(u,x,x)+u", model=make,
                          training={"interior": 24, "validation": 12})
    points = [[.1], [.7]]
    opts = dict(seeds=[2, 5], workers=2, executor="process")
    partial = solver.fit(3, **opts)
    folder = tmp_path/"split"
    partial.save(folder)
    split = solver.fit(3, resume=folder, **opts)
    serial = solver.fit(6, seeds=opts["seeds"], workers=1)
    assert not np.allclose(partial(points), split(points))
    np.testing.assert_allclose(split(points), serial(points), atol=1e-12, rtol=1e-12)
