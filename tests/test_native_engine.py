"""Native dense executor against analytic, array and checkpoint references."""

import numpy as np
import pytest

import nexde as nx
from nexde import jets

extension = pytest.importorskip("nexde._cpu_jets")


def assert_parity(trainer, other, atol):
    loss, gradients = trainer.loss_and_gradient()
    expected, reference = other.loss_and_gradient()
    np.testing.assert_allclose(loss, expected, atol=atol, rtol=atol)
    for a, b in zip(gradients, reference, strict=True):
        np.testing.assert_allclose(a, b, atol=atol, rtol=atol)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("widths", [(3, 5, 2), (3, 7, 11, 2), (3, 11, 8, 6, 2)])
def test_mixed_jets_inverse_graph_and_normalization(dtype, widths):
    x = np.random.default_rng(41).uniform(-.5, .5, (1087, 3))
    u, v, a = nx.field(), nx.field(1), nx.coefficient("a")
    shared = nx.tanh(u + v.d(2)) * a
    constraint = nx.HardConstraint(0, .25, 1 + nx.coordinate(0)**2)
    terms = [
        nx.Term(x, (u.d(0, 1) - a*v.d(2, 2) + shared**2, v.d(1) - shared*v),
                1.3, sample_weights=np.linspace(0., 1., len(x))),
        nx.Term(x[:41], nx.sin(u) - np.cos(x[:41, 0]) + v, 4),
        nx.Term(x[:6], v - nx.cos(u) + nx.exp(-a) / (1 + v**2)),
    ]

    def make(compile):
        model = nx.MLP(widths, seed=1, dtype=dtype, coefficients={"a": .7}, hard_constraints=(constraint,))
        return nx.Trainer(model, terms, compile=compile, betas=(.85, .99), lr_schedule=((3, .002),))

    native, reference = make(None), make(False)
    assert (native.execution_engine, reference.execution_engine) == ("cpp", "numpy")
    tol = 3e-5 if dtype == "float32" else 3e-12
    assert_parity(native, reference, tol)
    for trainer in (native, reference):
        trainer.fit(9, record_every=4)
    for a, b in zip((*native.model._state(), *native.m, *native.v),
                    (*reference.model._state(), *reference.m, *reference.v), strict=True):
        np.testing.assert_allclose(a, b, rtol=tol, atol=tol)


@pytest.mark.parametrize("optimizer", ["adam", "lbfgs"])
@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_resume_block_and_public_state(tmp_path, order, optimizer):
    x = np.linspace(.1, .9, 137)[:, None]
    u = nx.field()
    terms = [nx.Term(x, u.d(*([0]*order)) + u**2), nx.Term(x[:3], u-1)]
    model = nx.MLP((1, 11, 6, 1), seed=23)
    fit = nx.Trainer(model, terms, optimizer=optimizer)
    reference = nx.Trainer(model, terms, optimizer=optimizer, compile=False)
    assert fit.execution_engine == "cpp"
    assert_parity(fit, reference, 5e-12)
    initial = model.host_parameters()
    assert fit.fit(6, record_every=3, callback=lambda i, _: i == 3)[-1][0] == 3
    path = tmp_path / "trained.npz"
    fit.save(path)
    loaded = nx.Trainer.load(path, terms)
    assert loaded.execution_engine == "cpp" and loaded.iteration == 3
    assert any(np.any(a != b) for a, b in zip(initial, loaded.model.parameters))
    for a, b in zip(fit.model.parameters, loaded.model.parameters):
        np.testing.assert_array_equal(a, b)
    assert fit.fit(7) == loaded.fit(7)
    for a, b in zip(fit.model.parameters, loaded.model.parameters):
        np.testing.assert_array_equal(a, b)


def test_rebind_changes_execution_and_preserves_existing_state():
    x = np.linspace(0, 1, 25)[:, None]
    u = nx.field()
    fit = nx.Trainer(nx.MLP((1, 4, 1)), [nx.Term(x, u)])
    fit.step()
    before = fit.model.host_parameters()
    fit.replace_terms([nx.Term(x, u - 2, loss="mae")])
    assert fit.execution_engine == "numpy"
    fit.replace_terms([nx.Term(x, u + .75)])
    assert fit.execution_engine == "cpp" and fit.iteration == 1
    for a, b in zip(before, fit.model.parameters):
        np.testing.assert_array_equal(a, b)
    assert_parity(fit, nx.Trainer(fit.model, fit.terms, compile=False), 1e-12)


def test_optional_extension_unavailable(monkeypatch):
    monkeypatch.setattr(jets, "_cpu_jets", None)
    fit = nx.Trainer(nx.MLP((1, 3, 1)), [nx.Term([[0.]], nx.field())])
    assert fit.execution_engine == "numpy"
    assert np.isfinite(fit.step())


def test_unsafe_operands_are_rejected():
    trainer = nx.Trainer(nx.MLP((1, 2, 1)), [nx.Term([[.3]], nx.field())])
    program = trainer._native
    state = np.zeros((2, program.ends[-1]))
    points, axes, pairs, order, objectives = program.groups[0]
    a, b, w, flag, nodes, data = objectives[0]
    for invalid in (((1, 1, 0, 0.),), ((3, 0, 0, 0.),), ((-1, 1, 0, 0.),)):
        group = (points, axes, pairs, order, ((a, b, w, flag, invalid, data),))
        with pytest.raises(ValueError):
            extension.execute(program.widths, 0, (group,), state, program.empty, .9, .999, 1e-8)
    with pytest.raises(ValueError):
        extension.execute(program.widths, 0, program.groups, state[:, :1].copy(), program.empty, .9, .999, 1e-8)
    with pytest.raises(ValueError):
        extension.lbfgs_direction(state[0], ((state[0], state[1], 1.),))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("length", [3, 32, 411, 8199, 25837])
def test_lbfgs_correction_pairs_match_reduction_order(dtype, length):
    rng = np.random.default_rng(12)
    vec = rng.normal(size=length).astype(dtype)
    opt = nx.Trainer(nx.MLP((1, 2, 1), dtype=dtype), [nx.Term([[.1]], nx.field())], optimizer="lbfgs")._lbfgs
    opt.history = [(rng.normal(size=length).astype(dtype), rng.normal(size=length).astype(dtype), .1/length)
                   for _ in range(5)]
    result = opt._direction(vec)
    opt._native_direction = None
    np.testing.assert_array_equal(result, opt._direction(vec))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_blocked_direction_uses_the_requested_reduction_order(dtype):
    rng = np.random.default_rng(2026)
    gradient, delta, change = rng.standard_normal((3, 2049)).astype(dtype)
    rho = dtype(.0001)
    block = 256

    def product(a, b):
        total = dtype(0.)
        for i in range(0, len(a), block):
            total += np.sum(a[i:i+block] * b[i:i+block])
        return total

    alpha = rho * product(delta, gradient)
    reference = (gradient - alpha * change) / (rho * product(change, change))
    reference += delta * (alpha - rho * product(change, reference))
    actual = gradient.copy()
    history = ((delta, change, float(rho)),)
    extension.lbfgs_direction(actual, history, block)
    np.testing.assert_array_equal(actual, -reference)
    with pytest.raises(ValueError, match="positive"):
        extension.lbfgs_direction(actual, history, 0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_compiled_primal_reverse_and_second_derivative(dtype):
    rng = np.random.default_rng(420)
    x, w, b, y = (rng.normal(size=s).astype(dtype) for s in ((187, 3), (3, 7), (7,), (187, 7)))

    def loss(x, w, b, y):
        a = ((x @ w + b).tanh() - y).square().mean()
        slope = nx.grad(a, x, create_graph=True)
        return a + (slope.sin() * x.cos()).sum(axis=1).square().mean()

    compiled = nx.compile_value_and_grad(loss, x, w, b, y)
    assert compiled.execution_engine == "cpp"
    tol = 5e-6 if dtype == np.float32 else 1e-12
    for first in (x, x[::-1], x*.5):
        result, bars = compiled(first, w, b, y)
        expected, derivatives = nx.value_and_grad(loss, first, w, b, y)
        np.testing.assert_allclose(result, expected, atol=tol, rtol=tol)
        for value, target in zip(bars, derivatives, strict=True):
            np.testing.assert_allclose(value, target, atol=tol, rtol=tol)
        bars[0].fill(3)
        assert not np.all(first == 3)


def test_compiled_fallback_and_checked_plan():
    x = np.ones((17, 4))
    run = nx.compile_value_and_grad(lambda a: a[:, 0].square().sum(), x)
    assert run.execution_engine == "numpy"
    np.testing.assert_array_equal(run(x)[1][0][:, 0], 2.)
    with pytest.raises(ValueError):
        extension.tensor_plan(((1, 8, -1, 0, 0), (1, 7, 4, 0, 0)), (1,), 1)
    plan, n, _ = extension.tensor_plan(((1, 8, -1, 0, 0), (1, 8, 4, 0, 0)), (1,), 1)
    memory = np.zeros(n)
    with pytest.raises(ValueError):
        extension.tensor_run(plan, (memory,), memory)
    with pytest.raises(ValueError):
        extension.tensor_run(plan, (np.zeros(n, dtype=np.float32),), memory)


def test_concurrent_objectives_cannot_share_scratch():
    from concurrent.futures import ThreadPoolExecutor

    u = nx.field()
    tr = nx.Trainer(nx.MLP((1, 12, 9, 1)), [nx.Term(np.linspace(0., 1., 1025)[:, None], u.d(0) - u**2)])
    states = [tuple(a + i*.03 for a in tr.model._state()) for i in range(9)]
    reference = [tr._native.evaluate(s) for s in states]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for (a, g), (b, h) in zip(pool.map(tr._native.evaluate, states*3), reference*3, strict=True):
            assert a == b
            for value, target in zip(g, h, strict=True):
                np.testing.assert_array_equal(value, target)


def test_ordered_primitive_failure_is_recoverable():
    u = nx.field()
    trainer = nx.Trainer(nx.MLP((1, 6, 1)), [nx.Term([[.1], [.7]], u.d(0) + u)])
    program = trainer._native
    state = np.zeros((2, program.ends[-1]))
    args = (program.widths, 0, program.groups, state, program.empty, .9, .999, 1e-8, program.scratch)

    def fail(data):
        raise ArithmeticError("primitive failed")

    with pytest.raises(ArithmeticError, match="primitive failed"):
        extension.execute(*args, fail)
    with pytest.raises(ValueError):
        extension.execute(*args, lambda data: np.empty(1))
    loss, steps = extension.execute(*args, program._numpy_tanh)
    assert (loss, steps) == (0., 0)
    assert np.isfinite(trainer.step())
