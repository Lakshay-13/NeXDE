"""Independent finite differences, closed forms, PyTorch and resume checks."""

import numpy as np
import pytest

import nexde as nx


def test_mixed_hessian_directional_and_repeated_leaf():
    x = nx.Tensor([.3, -.4])
    a, b = x[0], x[1]
    y = a*a*b + nx.sin(b)
    g = nx.grad(y, x, create_graph=True)
    np.testing.assert_allclose(g.numpy(), [-.24, .09+np.cos(.4)])
    expected = [[-.8, .6], [.6, np.sin(.4)]]
    np.testing.assert_allclose(nx.hessian(y, x).numpy(), expected)
    np.testing.assert_allclose(nx.jvp(g, x, [1., 2.]).numpy(), np.array(expected) @ [1., 2.])
    y.backward()
    y.backward()
    np.testing.assert_allclose(x.grad, 2*g.numpy())
    x.zero_grad()
    assert x.grad is None
    np.testing.assert_array_equal(nx.hessian(x.sum(), x).numpy(), np.zeros((2, 2)))


def objective(a, b, c):
    y = (a @ b + c).tanh()
    z = nx.cat((y[..., :1], y[..., 1:].sin()), axis=-1)
    return (z**2).mean() + (z.mean(axis=(0, 1)).exp()).sum()


def test_broadcast_matmul_replay_and_finite_differences():
    rng = np.random.default_rng(29)
    args = [rng.normal(size=shape) for shape in ((2, 4, 3), (3, 2), (2,))]
    run = nx.compile_value_and_grad(objective, *args)
    for count in range(2):
        args[2] += count
        value, gradients = run(*args)
        np.testing.assert_allclose(value, objective(*map(nx.Tensor, args)).item())
        for arg, derivative in zip(args, gradients, strict=True):
            for idx in np.ndindex(arg.shape):
                old = arg[idx]
                arg[idx] = old+1e-5
                plus = run(*args)[0]
                arg[idx] = old-1e-5
                minus = run(*args)[0]
                arg[idx] = old
                assert derivative[idx] == pytest.approx((plus-minus)/2e-5, abs=3e-9)
    with pytest.raises(ValueError, match="shapes"):
        run(*args[:2])


def test_tensor_program_against_torch():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(73)
    args = [rng.normal(size=shape) for shape in ((3, 2, 5), (5, 3), (3,))]
    value, gradients = nx.compile_value_and_grad(objective, *args)(*args)
    tensors = [torch.tensor(x, requires_grad=True) for x in args]
    a, b, c = tensors
    y = (a @ b + c).tanh()
    z = torch.cat([y[..., :1], y[..., 1:].sin()], dim=-1)
    target = (z**2).mean() + z.mean(dim=(0, 1)).exp().sum()
    target.backward()
    assert value == pytest.approx(target.item(), abs=1e-12)
    for g, t in zip(gradients, tensors, strict=True):
        np.testing.assert_allclose(g, t.grad.numpy(), rtol=1e-12, atol=1e-12)


def test_ufunc_where_and_failure_paths():
    x = nx.Tensor([-.3, .5])
    y = np.mean(np.where(x > 0, x**3, np.sin(x)))
    np.testing.assert_allclose(nx.grad(y, x).numpy(), [.5*np.cos(.3), .375])
    np.testing.assert_array_equal(nx.grad(x**0, x, [1., 1.]).numpy(), [0., 0.])
    with pytest.raises(ValueError, match="non-scalar"):
        nx.grad(x, x)
    with pytest.raises(TypeError, match="detach"):
        nx.compile_value_and_grad(lambda a: a.sum().item(), [1.])
    with pytest.raises(TypeError, match="branches"):
        bool(x)
    with pytest.raises(TypeError, match="detach"):
        np.asarray(x)


def coupling(ctx):
    u, v = ctx.fields["u"], ctx.fields["v"]
    return (.4*((u*v - ctx.coords["x"])**2).mean() + .15*ctx.derivative("u", "x").square().mean()
            + .25*ctx.residuals.square().mean() + .3*ctx.coefficients["k"]**2)


def coupled_solver(**kwargs):
    return nx.solver_1d((0, 1), ["D(u,x)-k*v", "D(v,x)+u"], fields=["u", "v"], coefficients={"k": .3},
                        training={"hidden": [3], "interior": 12, "seed": 61}, **kwargs)


def test_additional_loss_matches_independent_formula_and_parameter_gradient(tmp_path):
    fit = coupled_solver(additional_loss=coupling).fit(2)
    points = fit.trainer.terms[0].points
    jets = fit.model.derivatives(points, [(), (0,)])
    u, v = jets[()].T
    ux, vx = jets[(0,)].T
    k = fit.model.coefficients["k"]
    physics = np.mean((ux-k*v)**2 + (vx+u)**2)
    extra = .4*np.mean((u*v-points[:, 0])**2) + .15*np.mean(ux**2) + .125*physics + .3*k**2
    loss, directions = fit.trainer.loss_and_gradient()
    assert loss == pytest.approx(physics+extra, abs=1e-12)
    for array, g in zip(fit.model._state(), directions, strict=True):
        for index in np.ndindex(array.shape):
            original = array[index]
            array[index] = original + 1e-5
            high = fit.trainer.loss()
            array[index] = original - 1e-5
            low = fit.trainer.loss()
            array[index] = original
            assert g[index] == pytest.approx((high-low)/2e-5, abs=1e-8)
    path = tmp_path / "state.npz"
    fit.save(path)
    restored = coupled_solver().fit(3, resume=path, additional_loss=coupling)
    full = coupled_solver(additional_loss=coupling).fit(5)
    np.testing.assert_allclose(restored(points), full(points), atol=1e-12, rtol=1e-12)
    with pytest.raises(ValueError, match="objective"):
        coupled_solver().fit(3, resume=path, additional_loss=lambda ctx: 2*coupling(ctx))


@pytest.mark.parametrize("optimizer", ["adam", "lbfgs"])
def test_named_terms_survive_resampling_and_resume(tmp_path, optimizer):
    penalties = {"slope": lambda c: .1*c.derivative("v", "x").square().mean(), "joint": coupling}
    solver = coupled_solver(additional_loss=penalties)
    first = solver.fit(3, optimizer=optimizer, adaptive_every=2)
    assert [t.name for t in first.trainer.terms] == ["residual", "slope", "joint"]
    path = tmp_path / "state.npz"
    first.save(path)
    split = solver.fit(2, resume=path)
    full = solver.fit(5, optimizer=optimizer, adaptive_every=2)
    for term in split.trainer.terms[1:]:
        np.testing.assert_array_equal(split.trainer.terms[0].points, term.points)
    np.testing.assert_allclose(split([[.2], [.8]]), full([[.2], [.8]]), rtol=1e-12, atol=1e-12)


def test_extra_loss_rejects_vector_and_disconnected_objectives():
    for bad in (lambda c: c.fields["u"], lambda c: c.coords["x"].mean(), lambda c: 2.):
        with pytest.raises(ValueError, match="additional_loss"):
            coupled_solver(additional_loss=bad).fit(1)
