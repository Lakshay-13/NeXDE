"""Higher derivatives, dynamic signatures and optional whole-function fallback."""
import numpy as np
import pytest

import nexde as nx


def _objective(x):
    y = (np.arcsin(x) + np.arccos(.3*x) + x.atan() + x.atan2(x+1)
         + x.sinh() + x.cosh() + x.tan() + x.asinh() + (x+2).acosh() + x.atanh()
         + x.expm1() + x.erf() + (x+1).log2() + (x+1).log10() + (x+1).rsqrt()
         + x.silu() + x.gelu() + x.softplus() + np.logaddexp(x, .5*x))
    return (y.square().mean() + x.var(1, ddof=1).sum() + np.std(x, axis=1).sum()
            + np.linalg.norm(x, axis=1).sum() + x.logsumexp(1).sum() + x.log_softmax(0).sum()
            + x.softmax(1).square().sum())


def test_higher_derivatives():
    a = np.random.default_rng(2).uniform(-.7, .7, (4, 3))
    v = np.random.default_rng(5).normal(size=a.shape)
    x = nx.Tensor(a)
    loss = _objective(x)
    evaluate = nx.compile_value_and_grad(_objective, a, backend="native")
    val, (derivative,) = evaluate(a)
    np.testing.assert_allclose(val, loss.item())
    np.testing.assert_allclose(derivative, nx.grad(loss, x).numpy())
    high, (g1,) = evaluate(a + 1e-5*v)
    low, (g0,) = evaluate(a - 1e-5*v)
    np.testing.assert_allclose(nx.jvp(loss, x, v).numpy(), (high-low)/2e-5, rtol=1e-7)
    np.testing.assert_allclose(nx.hvp(loss, x, v).numpy(), (g1-g0)/2e-5, rtol=1e-7, atol=1e-8)
    assert nx.Tensor(0.).erf().shape == ()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_softmax_native_and_strided(dtype):
    a = np.random.default_rng(1).normal(size=(259, 9)).astype(dtype)
    a[0, :2] = [-1000, 1000]
    for data in (a, a[:, ::2], a.T):
        z = data - data.max(1, keepdims=True)
        p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
        fn = lambda x: x.softmax().square().sum()
        for value, (grad,) in (nx.value_and_grad(fn, data), nx.compile_value_and_grad(fn, data)(data)):
            assert grad.dtype == dtype
            np.testing.assert_allclose(value, (p*p).sum(), rtol=2e-6)
            np.testing.assert_allclose(grad, 2*p*(p-(p*p).sum(1, keepdims=True)), atol=3e-7)
    x = nx.Tensor(a)
    assert np.isfinite(x.log_softmax().numpy()).all()
    np.testing.assert_allclose(x.logsumexp().numpy(), np.logaddexp.reduce(a, axis=1), rtol=1e-6)


def test_native_buffer_validation():
    kernel = pytest.importorskip("nexde._cpu_jets").softmax
    a = np.ones((4, 8))
    with pytest.raises(ValueError):
        kernel(a, a)
    with pytest.raises(ValueError):
        kernel(a, a.copy(), a[:, :2].copy())
    with pytest.raises(TypeError):
        kernel(a, a.astype(np.float32))


def test_zero_and_tied_gradients():
    x = nx.Tensor([[1., 1., -2.], [2., 2., 2.]])
    np.testing.assert_allclose(nx.grad(np.max(x, axis=1).sum(), x).numpy(),
                               [[.5, .5, 0], [1/3]*3])
    np.testing.assert_allclose(nx.grad(np.minimum(x, 1.).sum(), x).numpy(), [[.5, .5, 1], [0]*3])
    np.testing.assert_allclose(nx.grad(np.clip(x, -1, 1.5).sum(), x).numpy(), [[1, 1, 0], [0]*3])
    z = nx.Tensor(np.zeros((3, 2)))
    np.testing.assert_array_equal(nx.grad(z.std() + z.norm(), z).numpy(), np.zeros(z.shape))
    np.testing.assert_array_equal(nx.grad((x.floor()+x.ceil()+x.sign()+np.round(x)).sum(), x).numpy(), 0)
    with pytest.raises(ValueError, match="ddof"):
        x.var(1, ddof=3)


def test_views_and_scans():
    a = np.arange(24.).reshape(2, 3, 4)
    x = nx.Tensor(a)
    y = np.squeeze(np.expand_dims(np.moveaxis(x, 2, 1), 0), 0).permute(0, 2, 1)
    z = nx.stack(nx.cat(y.flatten(1).split(5, 1), 1).unbind()).reshape(a.shape)
    f = np.diff(np.cumsum(np.flip(z, axis=1), axis=2), axis=2)
    np.testing.assert_array_equal(f.numpy(), a[:, ::-1, 1:])
    np.testing.assert_array_equal(nx.grad(f.square().sum(), x).numpy(), 2*a*([0, 1, 1, 1]))
    np.testing.assert_allclose(z.min((0, 2)).numpy(), a.min((0, 2)))
    assert (x >= 0).min().item() == (x <= 23).min().item() == 1


def test_graph_cache_reuse_and_eviction():
    def repeated(x):
        return (x.sin().cos()+x.sin().cos()).sum()

    a = np.arange(6.)
    fn = nx.compile_value_and_grad(repeated, a, dynamic=True, max_graphs=2)
    distinct = nx.compile_value_and_grad(lambda x: (x.sin().cos()+x.cos().sin()).sum(), a)
    assert fn.backend == "native" and 0 < fn.operation_count < distinct.operation_count
    for value in (a, a[:3], a, a.astype(np.float32), a[:3]):
        actual, (g,) = fn(value)
        assert g.dtype == value.dtype
        value_tensor = nx.Tensor(value)
        np.testing.assert_allclose(actual, repeated(value_tensor).item())
        np.testing.assert_allclose(g, nx.grad(repeated(value_tensor), value_tensor).numpy())
    assert fn.cache_info().currsize == 2 and fn.cache_info().misses == 4
    fn.clear_cache()
    assert fn.cache_info().currsize == fn.operation_count == 0
    fn(a)
    assert fn.cache_info().misses == 1
    with pytest.raises(ValueError, match="positive"):
        nx.compile_value_and_grad(repeated, a, max_graphs=0)


def test_conditional_graph_never_freezes_input_values():
    def branch(x):
        return x.square().sum() if x.sum() > 0 else x.sum()

    a = np.ones(3)
    with pytest.raises(TypeError, match="dynamic"):
        nx.compile_value_and_grad(branch, a)
    fn = nx.compile_value_and_grad(branch, a, dynamic=True)
    assert fn.backend == "eager"
    np.testing.assert_array_equal(fn(a)[1][0], 2*a)
    np.testing.assert_array_equal(fn(-a)[1][0], a)
    with pytest.raises(ValueError, match="axis"):
        nx.compile_value_and_grad(lambda x: x.softmax(5).sum(), a)
    with pytest.raises(AttributeError):
        nx.compile_value_and_grad(lambda x: x.lgamma().sum(), a, backend="native")


def test_named_products_and_powers_stay_native():
    def loss(x, w):
        y = x.matmul(w)
        return y.dot(y) + x.pow(3).mean()

    x = np.array([[.1, -.3], [.2, .5], [.8, -.4]])
    w = np.array([.4, -.6])
    expected = np.dot(x @ w, x @ w) + np.mean(x**3)
    dx = 2*np.outer(x @ w, w) + 3*x**2/x.size
    dw = 2*x.T @ (x @ w)
    run = nx.compile_value_and_grad(loss, x, w)
    assert run.backend == "native"
    for value, (gx, gw) in (run(x, w), nx.value_and_grad(loss, x, w, backend="native")):
        np.testing.assert_allclose(value, expected)
        np.testing.assert_allclose(gx, dx)
        np.testing.assert_allclose(gw, dw)
    t = nx.Tensor(w)
    np.testing.assert_allclose(nx.hessian(t.dot(t), t).numpy(), 2*np.eye(2))
    with pytest.raises(ValueError, match="vectors"):
        nx.Tensor(x).dot(t)
    with pytest.raises(ValueError, match="vectors"):
        t.dot(nx.Tensor([.1]))


def test_dynamic_branch_reports_backend_for_each_call():
    torch = pytest.importorskip("torch")

    def branch(x):
        return x.lgamma().sum() if x.sum() > 0 else x.square().sum()

    a = np.array([.2, .5])
    f = nx.compile_value_and_grad(branch, a, dynamic=True)
    for values, route in ((a, "torch"), (-a, "eager"), (a, "torch")):
        _, (grad,) = f(values)
        assert f.backend == route
        expected = torch.from_numpy(a).digamma().numpy() if route == "torch" else 2*values
        np.testing.assert_allclose(grad, expected)
    assert f.cache_info().currsize == 1
    with pytest.raises(AttributeError):
        nx.compile_value_and_grad(branch, a, dynamic=True, backend="native")(a)


def test_torch_reference_and_explicit_fallback():
    torch = pytest.importorskip("torch")
    a = np.random.default_rng(5).uniform(.1, .9, (4, 3))
    v = np.random.default_rng(6).normal(size=a.shape)
    fn = lambda x: (x.softmax(1).square() + x.log_softmax(0) + x.erf() + x.asinh()).mean()
    ref = torch.tensor(a, requires_grad=True)
    g, = torch.autograd.grad(fn(ref), ref, create_graph=True)
    h, = torch.autograd.grad(g, ref, torch.tensor(v))
    x = nx.Tensor(a)
    np.testing.assert_allclose(nx.hvp(fn(x), x, v).numpy(), h.numpy(), atol=1e-12)
    fallback = nx.compile_value_and_grad(lambda t: t.lgamma().sum(), a)
    assert fallback.backend == "torch"
    for value, (grad,) in (fallback(a), nx.value_and_grad(lambda t: t.lgamma().sum(), a)):
        np.testing.assert_allclose(value, ref.lgamma().sum().item())
        np.testing.assert_allclose(grad, ref.digamma().detach().numpy())

    def unsupported(x):
        raise NotImplementedError

    svd = lambda t: torch.linalg.svdvals(t).sum()
    op = nx.compile_value_and_grad(unsupported, a, torch_fn=svd)
    assert op.backend == "torch"
    np.testing.assert_allclose(op(a)[1][0], nx.value_and_grad(svd, a, backend="torch")[1][0])
    with pytest.raises(ValueError, match="scalar"):
        nx.value_and_grad(lambda x: x, a, backend="torch")



class Head(nx.Module):
    def __init__(self):
        self.net = nx.Sequential(nx.Linear(2, 4), nx.SiLU(), nx.Softplus(), nx.GELU(), nx.Softmax())
        self.head = nx.Linear(4, 1)

    def forward(self, x):
        p = self.net(x)
        return self.head(p.flip(1).cumsum(1).log_softmax(1).atan())


def test_new_layers_and_derivatives_resume(tmp_path):
    solver = nx.solver_2d((0, 1), (0, 1), "D(u,x,y)+u-1", model=Head,
                          additional_loss=lambda c: c.derivative("u", "x").softplus().mean(),
                          training={"interior": 12, "seed": 31})
    partial = solver.fit(1)
    path = tmp_path/"head.npz"
    partial.save(path)
    points = [[.2, .7], [.4, .1]]
    np.testing.assert_array_equal(nx.load_model(path).predict(points), partial(points))
    resumed = solver.fit(1, resume=path)
    np.testing.assert_array_equal(resumed(points), solver.fit(2)(points))
    assert not np.array_equal(partial(points), resumed(points))


@pytest.mark.parametrize("op", ["softmax", "logsumexp", "cumsum", "flip", "max"])
def test_no_mixing_independent_coordinates(op):
    class Invalid(nx.Module):
        def __init__(self):
            self.weight = nx.Parameter(.3)

        def forward(self, x):
            if op in ("max", "logsumexp"):
                return self.weight*x + getattr(x, op)(axis=0, keepdims=True)
            return self.weight*getattr(x, op)(axis=0)

    with pytest.raises(ValueError, match="batch axis"):
        nx.solver_1d((0, 1), "u", model=Invalid).fit(1)


def test_contraction_and_broadcast_repeat():
    a = np.arange(24.).reshape(2, 3, 4)
    b = np.arange(60.).reshape(3, 5, 4)

    def fn(x, y):
        z = np.tensordot(x, y, axes=([2, 1], [2, 0]))
        return np.repeat(z, 3, axis=1).sum() + np.outer(x, y).mean()

    value, (da, db) = nx.compile_value_and_grad(fn, a, b)(a, b)
    np.testing.assert_allclose(value, fn(a, b))
    np.testing.assert_allclose(da, np.broadcast_to(3*b.sum(1) + b.mean()/a.size, a.shape))
    np.testing.assert_allclose(db, np.broadcast_to(3*a.sum(0)[:, None, :] + a.mean()/b.size, b.shape))
    with pytest.raises(ValueError, match="matching"):
        nx.Tensor(a).tensordot(b, 2)


def test_vector_math_and_reused_slots_preserve_inputs_and_outputs():
    a = np.linspace(-3.2, 4.3, 1027)
    original = a.copy()
    x = nx.Tensor(a)
    np.testing.assert_allclose(x.sin().numpy(), np.sin(a), rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(x.cos().numpy(), np.cos(a), rtol=1e-13, atol=1e-14)
    f = nx.compile_value_and_grad(lambda t: (t**3 + t**4 + t.cos()).sum(), a)
    value, (grad,) = f(a)
    f(a+1)
    np.testing.assert_array_equal(a, original)
    np.testing.assert_allclose(value, (a**3 + a**4 + np.cos(a)).sum())
    np.testing.assert_allclose(grad, 3*a**2 + 4*a**3 - np.sin(a), atol=1e-12)


def test_equality_branches_and_identity_of_equal_leaves():
    a = np.array([1., -1.])
    f = nx.compile_value_and_grad(lambda x: x.sum()*2 if x.sum() == 0 else x.sum(), a, dynamic=True)
    assert f.backend == "eager"
    np.testing.assert_array_equal(f(a)[1][0], [2., 2.])
    np.testing.assert_array_equal(f(a+1)[1][0], [1., 1.])
    x, y = nx.Tensor(a), nx.Tensor(a)
    gx, gy = nx.grad(nx.where(np.equal(x, y), x, y).sum(), (x, y))
    np.testing.assert_array_equal(gx.numpy(), np.ones_like(a))
    np.testing.assert_array_equal(gy.numpy(), np.zeros_like(a))
    np.testing.assert_array_equal((x != 1.).numpy(), [0., 1.])
