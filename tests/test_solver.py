import json
from itertools import combinations_with_replacement
import math
import re
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from nexde import (MLP, Problem, Term, Trainer, coordinate, device_info, example,
                     field, log, problem_schema, residual_values, solve)
from nexde import jets


def test_lbfgs_retries_failed_quasi_newton_direction(monkeypatch):
    from nexde._lbfgs import LBFGS
    from nexde.backend import Backend

    def objective(state):
        x, = state
        return 0.5 * (x[0]**2 + 1000 * x[1]**2), (x * np.array([1., 1000.]),)

    initial = (np.array([1., 0.]),)
    optimizer = LBFGS(Backend("cpu"), objective, initial, 4)
    optimizer.history = [(np.array([0., 1.]), np.array([0., 1.]), 1.)]
    monkeypatch.setattr(optimizer, "_direction", lambda _: np.array([-1., 1e16]))
    fitted, old_loss = optimizer.step(initial, 1.)
    assert old_loss == .5
    np.testing.assert_array_equal(fitted[0], [0., 0.])
    assert len(optimizer.history) == 1
    np.testing.assert_array_equal(optimizer.history[0][0], [-1., 0.])


@pytest.mark.parametrize(("initial", "curvature", "rate"), [(1., 1., .01), (.1, 100., 1.)])
def test_lbfgs_strong_wolfe_brackets_a_curvature_step(initial, curvature, rate):
    from nexde._lbfgs import LBFGS
    from nexde.backend import Backend

    def objective(state):
        x, = state
        return .5 * curvature * x[0]**2, (curvature * x,)

    state = (np.array([initial]),)
    solver = LBFGS(Backend("cpu"), objective, state, 4, line_search="strong-wolfe")
    fitted, initial_loss = solver.step(state, rate)
    x = fitted[0][0]
    direction = -curvature * initial
    step = (x - initial) / direction
    slope = direction * curvature * initial
    assert step > 0
    assert objective(fitted)[0] <= initial_loss + 1e-4 * step * slope
    assert abs(direction * curvature * x) <= -.9 * slope
    if rate == .01:
        assert step > rate


def test_lbfgs_rejects_a_trial_that_rounds_to_the_current_weights():
    from nexde._lbfgs import LBFGS
    from nexde.backend import Backend

    calls = []

    def objective(state):
        calls.append(state)
        return state[0][0], (np.ones_like(state[0]),)

    initial = (np.array([1e20]),)
    solver = LBFGS(Backend("cpu"), objective, initial, 4)
    fitted, loss, evaluation = solver.advance(initial, 1.)
    assert fitted is initial
    assert loss == 1e20 and evaluation.stationary_rate == 1.
    assert len(calls) == 1 and calls[0] is initial and not solver.history


def test_lbfgs_xla_direction_matches_eager_with_partial_history():
    pytest.importorskip("jax")
    from nexde._lbfgs import LBFGS
    from nexde.backend import Backend

    rng = np.random.default_rng(82)
    backend = Backend("cpu-xla", "float64")
    with backend.scope():
        gradient = backend.array(rng.normal(size=87))
        states = (gradient,)
        eager, compiled = (LBFGS(backend, None, states, 4, compiled=flag, line_search="strong-wolfe")
                           for flag in (False, True))
        for _ in range(4):
            delta = rng.normal(size=87)
            change = delta * np.linspace(.3, 2., delta.size)
            pair = backend.array(delta), backend.array(change), 1 / float(delta @ change)
            eager.history.append(pair)
            compiled.history.append(pair)
            direction, slope = compiled._search_direction(gradient)
            expected, expected_slope = eager._search_direction(gradient)
            np.testing.assert_allclose(backend.host(direction), backend.host(expected), rtol=2e-14, atol=2e-14)
            assert slope == pytest.approx(expected_slope, rel=2e-14)


def test_lbfgs_xla_rebinds_same_shape_objective_while_old_trace_is_live():
    pytest.importorskip("jax")
    points = np.array([[0.], [.5], [1.]])
    model = MLP((1, 1), device="cpu-xla", dtype="float64", parameters=([[0.]], [0.]))
    trainer = Trainer(model, [Term(points, field() - .5)], optimizer="lbfgs")
    prior_objective = trainer._evaluate_loss_gradient
    assert trainer.loss_and_gradient()[0] == pytest.approx(.25)
    trainer.replace_terms([Term(points, field() - 2.)])
    loss, gradients = trainer.loss_and_gradient()
    assert loss == pytest.approx(4.)
    assert gradients[-1][0] == pytest.approx(-4.)
    assert trainer._evaluate_loss_gradient is not prior_objective


def _linear_lbfgs(*, residual=None, loss="mse", line_search=None):
    points = np.linspace(-1., 1., 9)[:, None]
    model = MLP((1, 1), parameters=(np.array([[.8]]), np.array([.25])))
    residual = field() - .3*coordinate(0) + .2 if residual is None else residual
    return Trainer(model, [Term(points, residual, loss=loss)], optimizer="lbfgs", lr=.3, line_search=line_search)


def test_lbfgs_checkpoint_preserves_line_search_and_reads_older_checkpoints(tmp_path):
    from nexde._checkpoint import save_npz

    uninterrupted = _linear_lbfgs(line_search="strong-wolfe")
    split = _linear_lbfgs(line_search="strong-wolfe")
    uninterrupted.fit(8)
    split.fit(3)
    path = tmp_path / "strong.npz"
    split.save(path)
    resumed = Trainer.load(path, split.terms)
    assert resumed.line_search == "strong-wolfe"
    resumed.fit(5)
    for actual, expected in zip(resumed.model.host_parameters(), uninterrupted.model.host_parameters()):
        np.testing.assert_array_equal(actual, expected)

    original = _linear_lbfgs()
    original.fit(3)
    spec, weights, arrays = original._checkpoint_contents()
    del spec["trainer"]["line_search"]
    legacy = tmp_path / "legacy.npz"
    save_npz(legacy, spec, *weights, **arrays)
    restored = Trainer.load(legacy, original.terms)
    assert restored.line_search == "armijo"
    assert restored.step() == original.step()


def test_lbfgs_fit_reuses_accepted_evaluations(monkeypatch):
    fitted, stepped = _linear_lbfgs(), _linear_lbfgs()
    calls = []
    evaluate = fitted._lbfgs.evaluate

    def counted(state):
        calls.append(state)
        return evaluate(state)

    monkeypatch.setattr(fitted._lbfgs, "evaluate", counted)
    history = fitted.fit(6, record_every=2)
    expected = [stepped.step() for _ in range(6)]
    assert history == list(zip((2, 4, 6), expected[1::2]))
    assert len(calls) == 7
    for actual, desired in zip(fitted.model.host_parameters(), stepped.model.host_parameters()):
        np.testing.assert_array_equal(actual, desired)
    fitted.model.parameters[1][:] += .4
    current = fitted.loss()
    calls.clear()
    assert fitted.fit(1) == [(7, current)]
    assert len(calls) == 2


@pytest.mark.parametrize("callback", ["loss", "residual"])
def test_lbfgs_retains_custom_evaluation_schedule(callback):
    from nexde import Loss, operation

    calls = []

    def residual_call(xp, value):
        calls.append(1)
        return value

    def custom_loss(residual, xp):
        calls.append(1)
        return xp.mean(residual*residual), 2*residual/residual.shape[0]

    residual = field() - .3*coordinate(0) + .2
    if callback == "residual":
        residual = operation("count", residual_call, lambda xp, index, args, value: xp.ones_like(value), residual)
    loss = Loss("count", custom_loss) if callback == "loss" else "mse"
    fitted, stepped = (_linear_lbfgs(residual=residual, loss=loss) for _ in range(2))
    fitted.fit(4)
    fit_calls = len(calls)
    calls.clear()
    for _ in range(4):
        stepped.step()
    assert len(calls) == fit_calls == 8


def test_lbfgs_fit_preserves_committed_steps_on_error(monkeypatch):
    fitted, stepped = _linear_lbfgs(), _linear_lbfgs()
    stepped.step()
    evaluate = fitted._lbfgs.evaluate
    count = 0

    def fails_on_second_step(state):
        nonlocal count
        count += 1
        if count == 3:
            raise FloatingPointError("test evaluation interrupted")
        return evaluate(state)

    monkeypatch.setattr(fitted._lbfgs, "evaluate", fails_on_second_step)
    with pytest.raises(FloatingPointError, match="test evaluation interrupted"):
        fitted.fit(3)
    assert fitted.iteration == 1
    for actual, desired in zip(fitted.model.host_parameters(), stepped.model.host_parameters()):
        np.testing.assert_array_equal(actual, desired)


def test_lbfgs_stationary_fit_does_not_repeat_an_exhausted_search(monkeypatch):
    trainer = _linear_lbfgs()
    calls = []
    optimizer = trainer._lbfgs

    def nearly_stationary(state):
        return np.float64(1.), tuple(np.full_like(array, 1e-9) for array in state)

    def exhausted(*args):
        calls.append(1)
        return None

    monkeypatch.setattr(optimizer, "evaluate", nearly_stationary)
    monkeypatch.setattr(optimizer, "_search", exhausted)
    parameters = trainer.model.host_parameters()
    assert trainer.fit(5, record_every=2) == [(2, 1.), (4, 1.), (5, 1.)]
    assert len(calls) == 1
    for previous, current in zip(parameters, trainer.model.host_parameters()):
        np.testing.assert_array_equal(previous, current)
    trainer.lr = .5
    assert trainer.fit(2) == [(7, 1.)]
    assert len(calls) == 2
    assert trainer.step() == 1.
    assert len(calls) == 3


def test_single_tanh_jets_match_closed_form():
    w = np.array([[.6], [-.8]])
    b = np.array([.1])
    model = MLP((2, 1, 1), parameters=(w, b, [[1.3]], [-.2]))
    points = np.array([[.2, .3], [-.5, .7], [.8, -.4]])
    h = np.tanh(points @ w + b)
    sec = 1 - h*h
    got = model.derivatives(points, ((), (0,), (1,), (1, 0), (0, 0)))
    expected = {(): 1.3*h-.2, (0,): 1.3*w[0]*sec, (1,): 1.3*w[1]*sec,
                (0, 1): -2.6*h*sec*w[0]*w[1], (0, 0): -2.6*h*sec*w[0]**2}
    for axes, value in expected.items():
        np.testing.assert_allclose(got[axes], value, atol=3e-16, rtol=3e-15)


def test_full_parameter_pullback_for_coupled_equations():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(24)
    points = rng.normal(size=(17, 2))
    model = MLP((2, 6, 5, 2), seed=754)
    u, v = field(0), field(1)
    term = Term(points, (u.d(0, 1) + u*u.d(0) + (v + 2)**2, v.d(1, 1) + u/(v*v+2)), 2.)
    loss, gradients = Trainer(model, [term]).loss_and_gradient()

    p = [torch.tensor(x, device="cpu", dtype=torch.float64, requires_grad=True) for x in model.host_parameters()]
    x = torch.tensor(points, device="cpu", dtype=torch.float64, requires_grad=True)
    activ = x
    for i in range(0, len(p), 2):
        activ = activ @ p[i] + p[i+1]
        if i+2 < len(p):
            activ = activ.tanh()
    tu, tv = activ.unbind(dim=-1)
    def grad(v):
        return torch.autograd.grad(v.sum(), x, create_graph=True)[0]
    ux = grad(tu)[:, 0]
    vy = grad(tv)[:, 1]
    r1 = grad(ux)[:, 1] + tu*ux + (tv+2)**2
    r2 = grad(vy)[:, 1] + tu/(tv*tv+2)
    expected_loss = 2*(r1.square().mean() + r2.square().mean())
    expected_grad = torch.autograd.grad(expected_loss, p)
    np.testing.assert_allclose(loss, expected_loss.item(), atol=2e-13, rtol=3e-14)
    for actual, expected in zip(gradients, expected_grad):
        np.testing.assert_allclose(actual, expected.detach().numpy(), atol=2e-13, rtol=3e-13)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_native_cpu_matches_numpy_training(monkeypatch, dtype):
    # Isolate the array backend so the fused trainer cannot bypass these individual kernels.
    native_module = pytest.importorskip("nexde._cpu_jets")
    monkeypatch.setattr(jets, "_CPU_TANH", None)
    assert device_info("cpu", dtype=dtype)["native_derivatives"] == "cpu"
    points = np.random.default_rng(785).uniform(-1, 1, size=(19, 3))
    u, v = field(0), field(1)
    terms = [
        Term(points, (u.d(0, 2) + u.d(0, 0) * v, v.d(1, 1) + u.d(2)), 2.),
        Term(points[:7], v.d(1), 3.),
        Term(points[7:14], u + v),
    ]

    def train(module):
        monkeypatch.setattr(jets, "_cpu_jets", module)
        trainer = Trainer(MLP((3, 9, 7, 2), dtype=dtype, seed=51), terms, compile=False)
        loss, gradients = trainer.loss_and_gradient()
        history = trainer.fit(9, record_every=4)
        derivatives = trainer.model.derivatives(points, ((), (2, 0), (2,), (1, 1)))
        return (loss, *gradients, history, *trainer.model.host_parameters(),
                *trainer.m, *trainer.v, *derivatives.values())

    for actual, expected in zip(train(native_module), train(None)):
        np.testing.assert_array_equal(actual, expected)
    assert device_info("cpu", dtype=dtype)["native_derivatives"] is None


def test_native_cpu_rejects_unsafe_buffers_and_plans():
    native_module = pytest.importorskip("nexde._cpu_jets")
    stack = np.empty((3, 2, 4))
    layer, first, output = np.ones((2, 4)), np.empty((2, 4)), np.empty_like(stack)
    with pytest.raises(ValueError, match="coordinate derivative plan"):
        native_module.push(stack, layer, first, output, 1, ((1, 2),))
    with pytest.raises(ValueError, match="disjoint"):
        native_module.push(stack, layer, first, stack, 1, ((1, 1),))
    with pytest.raises(TypeError, match="float32 or float64"):
        native_module.pull(stack, layer, first, stack.astype("float32"), output, 1, ((1, 1),))
    with pytest.raises(ValueError, match="match the coordinate derivative plan"):
        native_module.pull(stack, layer, first, stack[:2], output, 1, ((1, 1),))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_native_scalar_readout_matches_expanded_pullback(monkeypatch, dtype):
    # Isolate the array backend so the fused trainer cannot bypass these individual kernels.
    native = pytest.importorskip("nexde._cpu_jets")
    original = native.readout_pull
    points = np.random.default_rng(211).uniform(-1, 1, size=(2053, 2))
    u = field()
    terms = [
        Term(points, u.d(0, 0) + 0.2*u.d(0, 1) - u.d(1, 1) + u),
        Term(points[:31], u - 0.4, weight=2),
    ]
    masks = []

    def record(*args):
        masks.append(args[-1])
        return original(*args)

    def train(kernel):
        monkeypatch.setattr(jets, "_CPU_READOUT_PULL", kernel)
        trainer = Trainer(MLP((2, 29, 33, 1), seed=125, dtype=dtype), terms, compile=False)
        loss, gradients = trainer.loss_and_gradient()
        history = trainer.fit(3, record_every=2)
        return (loss, *gradients, history, *trainer.model.host_parameters(), *trainer.m, *trainer.v)

    actual = train(record)
    expected = train(None)
    assert masks == [0b111001]*4
    for found, reference in zip(actual, expected):
        np.testing.assert_array_equal(found, reference)


def test_native_scalar_readout_rejects_invalid_mask_and_aliasing():
    native = pytest.importorskip("nexde._cpu_jets")
    linear = np.ones((3, 2, 4))
    value, first = np.ones((2, 4)), np.ones((2, 4))
    adjoint = np.ones((3, 2, 1))
    weight = np.ones((4, 1))
    with pytest.raises(ValueError, match="match the coordinate derivative plan"):
        native.readout_pull(linear, value, first, adjoint, weight, np.empty_like(linear), 1, ((1, 1),), 8)
    with pytest.raises(ValueError, match="disjoint"):
        native.readout_pull(linear, value, first, adjoint, weight, linear, 1, ((1, 1),), 4)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("derivatives", [((2,), (2, 2)), ((0, 0), (0, 2), (2, 2))])
def test_large_coordinate_layer_matches_explicit_jet_and_pullback(dtype, derivatives):
    if jets._CPU_COORDINATE_PUSH is None:
        pytest.skip("native affine coordinate stencil unavailable")
    rng = np.random.default_rng(912)
    points = rng.uniform(-1, 1, size=(2053, 3)).astype(dtype)
    plan = jets.JetPlan.from_derivatives(derivatives, points.shape[1])
    parameters = MLP((3, 32, 11, 2), seed=123, dtype=dtype).host_parameters()
    output, tape = jets.forward(parameters, points, plan, np)
    assert isinstance(tape[0][2], jets._CoordinateActivation)
    expected, reference = jets.forward(parameters, jets.initial_jet(points, plan, np), plan, np)
    tolerance = 15 * np.finfo(dtype).eps
    np.testing.assert_allclose(output, expected, atol=tolerance, rtol=tolerance)
    used = tuple(plan.keys.index(axes) for axes in derivatives)
    source = np.zeros_like(output)
    for k in used:
        source[k] = rng.normal(size=source[k].shape) / len(points)
    found = jets.pullback(source, tape, plan, np, output_slots=used)
    target = jets.pullback(source, reference, plan, np)
    for value, expected in zip(found, target):
        np.testing.assert_allclose(value, expected, atol=tolerance, rtol=tolerance)


def test_native_coordinate_stencil_rejects_alias_and_unordered_pairs():
    cpu = pytest.importorskip("nexde._cpu_jets")
    slopes = np.ones((2, 4))
    field_jet = np.ones((5, 2, 4))
    with pytest.raises(ValueError, match="unique and ordered"):
        cpu.coordinate_push(slopes, field_jet, ((2, 2), (1, 1)))
    with pytest.raises(ValueError, match="disjoint"):
        cpu.coordinate_pull(slopes, field_jet, field_jet.copy(), field_jet[0], slopes.copy(), ((1, 1), (2, 2)))


@pytest.mark.parametrize("device", ("cpu-xla", "cuda-xla"))
def test_xla_value_prediction_reuses_shapes_and_reads_current_parameters(device):
    if not device_info(device)["available"]:
        pytest.skip(f"{device} unavailable")
    first = MLP((2, 9, 2), device=device, seed=1248)
    second = MLP((2, 9, 2), device=device, seed=1249)
    sites = np.random.default_rng(612).uniform(size=(37, 2))

    def verify(model, points):
        a, b, final, shift = model.host_parameters()
        expected = np.tanh(points.astype(a.dtype) @ a + b) @ final + shift
        values = model.predict(points)
        assert values.dtype == a.dtype
        tolerance = 8*np.finfo(values.dtype).eps
        np.testing.assert_allclose(values, expected, atol=tolerance, rtol=tolerance)
        np.testing.assert_array_equal(model.derivatives(points, ((),))[()], values)
        return values

    before = verify(first, sites)
    verify(second, sites[::-1])
    verify(first, sites[:12])
    trainer = Trainer(first, [Term(sites, (field(), field(1)-1))])
    trainer.fit(3)
    assert np.linalg.norm(verify(first, sites)-before) > 0.001


@pytest.mark.parametrize("device,dtype", [("cpu-xla", "float64"), ("cuda-xla", "float32"), ("cuda-xla", "float64")])
def test_xla_adam_full_block_and_short_tail_match_stepwise_state(device, dtype):
    info = device_info(device, dtype=dtype)
    if not info["available"]:
        pytest.skip(info["message"])
    points = np.random.default_rng(17).uniform(-.8, .8, size=(19, 2))
    x, y = coordinate(0), coordinate(1)
    u = field()
    terms = [Term(points, u.d(0, 1) + u - x*y)]
    settings = {"lr": .018, "lr_schedule": [(7, .012), (49, .009)]}
    first = Trainer(MLP((2, 6, 1), seed=32, device=device, dtype=dtype), terms, compile=True, **settings)
    second = Trainer(MLP((2, 6, 1), seed=32, device=device, dtype=dtype), terms, compile=True, **settings)
    initial, gradients = first.loss_and_gradient()
    assert first.iteration == 0 and gradients
    assert initial == pytest.approx(second.loss(), rel=2e-6)
    assert first.fit(53)[-1][0] == 53
    for _ in range(53):
        second.step(report=False)
    assert first.iteration == second.iteration == 53
    tolerance = 2e-12 if dtype == "float64" else 3e-6
    for batched, individual in zip((first.model._state(), first.m, first.v),
                                   (second.model._state(), second.m, second.v), strict=True):
        for actual, expected in zip(batched, individual, strict=True):
            np.testing.assert_allclose(first.backend.host(actual), second.backend.host(expected),
                                       rtol=tolerance, atol=tolerance)


def test_xla_diagnostics_rebind_replaced_term_arrays():
    if not device_info("cpu-xla")["available"]:
        pytest.skip("CPU XLA unavailable")
    rng = np.random.default_rng(839)
    points = rng.uniform(.02, .98, size=(18, 1))
    x, u = coordinate(0), field()
    initial = Term(points, u.d(0, 0) - x*x)
    current = Term(points, u.d(0, 0) - 4*x*x + rng.normal(size=len(points)))
    cpu = MLP((1, 6, 5, 1), seed=19)
    xla = MLP(cpu.widths, parameters=cpu.host_parameters(), device="cpu-xla")
    trainer = Trainer(xla, [initial])
    old, _ = trainer.loss_and_gradient()
    trainer.replace_terms([current])
    found = trainer.loss_and_gradient()
    expected = Trainer(cpu, [current]).loss_and_gradient()
    assert abs(found[0] - old) > .01
    np.testing.assert_allclose(found[0], expected[0], rtol=1e-12)
    for value, reference in zip(found[1], expected[1]):
        np.testing.assert_allclose(value, reference, atol=1e-13, rtol=1e-12)


@pytest.mark.parametrize("flags, expected", [
    ("", True),
    ("--xla_gpu_deterministic_ops", False),
    ("--xla_gpu_deterministic_ops=true", False),
    ("--xla_gpu_deterministic_ops=false", True),
    ("--xla_gpu_autotune_level=0", False),
    ("--xla_gpu_autotune_level=2", True),
])
def test_cuda_xla_grouping_respects_kernel_selection(monkeypatch, flags, expected):
    from nexde.backend import _cuda_xla_combines_affines

    monkeypatch.setenv("XLA_FLAGS", flags)
    assert _cuda_xla_combines_affines("cuda-xla:1") is expected
    assert not _cuda_xla_combines_affines("cpu-xla")


@pytest.mark.parametrize("device,dtype", (("cpu-xla", "float64"), ("cuda-xla", "float32"), ("cuda-xla", "float64")))
@pytest.mark.parametrize("feature_map", (False, True))
def test_grouped_xla_gradients_and_resume_match_separate_groups(device, dtype, feature_map, tmp_path):
    from nexde import FeatureMap, HardConstraint, coefficient
    from nexde.backend import _cuda_xla_combines_affines

    if not device_info(device, dtype=dtype)["available"]:
        pytest.skip(f"{device}/{dtype} unavailable")
    points = np.random.default_rng(383).uniform(.05, .95, (46, 2))
    x, y, u, v = coordinate(0), coordinate(1), field(0), field(1)
    terms = [
        Term(points[:19], (u.d(0, 1) + .4*v - x, v.d(1) - y + u), weight=1.3),
        Term(points[19:32], u.d(0, 0, 0) - .4*x + y, weight=.7),
        Term(points[32:], v - x + y, weight=.4, sample_weights=np.linspace(1., 3., 14)),
    ]
    features = FeatureMap(2, (x, y, x*y)) if feature_map else None
    constraints = (HardConstraint(1, .2*x, y),) if feature_map else ()

    def new_model(coefficients=None):
        return MLP((3 if feature_map else 2, 9, 7, 2), seed=384, device=device, dtype=dtype,
                   coefficients=coefficients, feature_map=features, hard_constraints=constraints)

    grouped, separate = (Trainer(new_model(), terms, _dynamic_weights=True) for _ in range(2))
    eligible = _cuda_xla_combines_affines(device)
    tolerance = 128*np.finfo(dtype).eps
    assert grouped._grouped_affines == eligible and len(grouped.groups) == 3
    assert grouped.groups[1].output_slots == (3,)
    inverse = Trainer(new_model({"alpha": .4}), [*terms, Term(points[:9], coefficient("alpha")*u - x)])
    assert len(inverse.groups) == 3 and not inverse._grouped_affines
    values = inverse.model.predict(points[:9])[:, 0]
    _, inverse_gradients = inverse.loss_and_gradient()
    expected = 2*np.mean((.4*values - points[:9, 0])*values)
    np.testing.assert_allclose(inverse_gradients[-1], [expected], atol=tolerance, rtol=tolerance)
    # Exercise the arithmetic on CPU XLA when an NVIDIA device is unavailable.
    grouped._grouped_affines = True
    separate._grouped_affines = False
    for trainer in (grouped, separate):
        trainer._update_fixed_weights((.8, 1.2, .3))
    got_loss, got_gradients = grouped.loss_and_gradient()
    want_loss, want_gradients = separate.loss_and_gradient()
    np.testing.assert_allclose(got_loss, want_loss, atol=tolerance, rtol=tolerance)
    for got, want in zip(got_gradients, want_gradients):
        np.testing.assert_allclose(got, want, atol=tolerance, rtol=tolerance)

    grouped.fit(4, record_every=2)
    checkpoint = tmp_path/"grouped.npz"
    grouped.save(checkpoint)
    resumed = Trainer.load(checkpoint, grouped.terms, device=device, dtype=dtype, _dynamic_weights=True)
    assert resumed._grouped_affines == eligible and resumed.iteration == 4
    resumed._grouped_affines = True
    grouped.fit(3)
    resumed.fit(3)
    separate.fit(7)
    assert resumed.iteration == grouped.iteration == separate.iteration == 7
    for actual, expected in zip(resumed.model.host_parameters(), grouped.model.host_parameters()):
        np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=tolerance)
    for actual, expected in zip(resumed.model.host_parameters(), separate.model.host_parameters()):
        np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=tolerance)
    np.testing.assert_allclose(resumed.model.predict(points[::-1]), separate.model.predict(points[::-1]),
                               atol=tolerance, rtol=tolerance)
    resumed.replace_terms((Term(points[:19], u.d(0) + u), Term(points[19:], v)))
    assert len(resumed.groups) == 2 and not resumed._grouped_affines


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_native_cpu_tanh_matches_numpy_across_scales(dtype):
    kernel = jets._CPU_TANH
    if kernel is None:
        pytest.skip("Apple vector tanh unavailable")
    rng = np.random.default_rng(511)
    machine = np.finfo(dtype)
    values = np.concatenate((rng.uniform(-20, 20, 1024),
                             rng.normal(scale=machine.eps, size=256),
                             [-np.inf, -machine.smallest_subnormal, -0.0, 0.0,
                              machine.smallest_subnormal, np.inf, np.nan])).astype(dtype)
    result = np.empty_like(values)
    kernel(values, result)
    np.testing.assert_allclose(result, np.tanh(values), rtol=2 * machine.eps, atol=0)
    np.testing.assert_array_equal(np.signbit(result[-7:-1]), np.signbit(values[-7:-1]))


def test_native_cpu_tanh_rejects_incompatible_buffers():
    kernel = jets._CPU_TANH
    if kernel is None:
        pytest.skip("Apple vector tanh unavailable")
    array = np.arange(12, dtype=np.float64)
    with pytest.raises(ValueError, match="disjoint"):
        kernel(array[1:], array[:-1])
    with pytest.raises(ValueError, match="shape"):
        kernel(array, np.empty((3, 4)))
    with pytest.raises(TypeError, match="float32 or float64"):
        kernel(array, np.empty(12, dtype=np.float32))
    with pytest.raises(ValueError, match="contiguous"):
        kernel(array[::2], np.empty(6))


@pytest.mark.parametrize(("device", "compiled"), [
    ("cpu-xla", None), ("metal", None), ("mps", None), ("cuda", False),
    ("cuda", True), ("cuda-mlx:0", True),
])
def test_live_device_gradient_and_steps_match_cpu(device, compiled):
    try:
        model = MLP((2, 8, 7, 1), seed=89, device=device, dtype="float32")
    except RuntimeError as error:
        if "cannot access" in str(error) or "Install" in str(error):
            pytest.skip(str(error))
        raise
    info = device_info(device, dtype="float32")
    assert info["available"] and info["runtime"] == model.backend.kind
    assert info["native_derivatives"] == model.backend.gpu_kernel
    cpu = MLP((2, 8, 7, 1), seed=89, dtype="float32")
    points = np.random.default_rng(94).random((32, 2))
    u = field()
    terms = [Term(points, u.d(0, 0) + u.d(0, 1) + u*u.d(1) + coordinate(0)),
             Term(points[:5], u - coordinate(1), 3)]
    accelerator, reference = Trainer(model, terms, compile=compiled), Trainer(cpu, terms)
    l_gpu, g_gpu = accelerator.loss_and_gradient()
    l_cpu, g_cpu = reference.loss_and_gradient()
    np.testing.assert_allclose(l_gpu, l_cpu, rtol=4e-6)
    for a, b in zip(g_gpu, g_cpu):
        np.testing.assert_allclose(a, b, atol=2e-6, rtol=2e-5)
    accelerator.fit(8)
    reference.fit(8)
    np.testing.assert_allclose(model.predict(points), cpu.predict(points), atol=4e-6, rtol=3e-5)


def test_metal_fit_preserves_steps_reports_and_adam_state():
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("no live Apple Metal device")
    points = np.linspace(0.05, 0.95, 32)[:, None]
    u = field()
    terms = [Term(points, u.d(0, 0) + u * u - coordinate(0))]
    grouped = Trainer(MLP((1, 8, 7, 1), seed=89, device="metal"), terms)
    single = Trainer(MLP((1, 8, 7, 1), seed=89, device="metal"), terms)

    for steps, every in ((25, 10), (13, 6), (3, 100)):
        grouped_history = grouped.fit(steps, record_every=every)
        single_history = []
        for update in range(1, steps + 1):
            report = update % every == 0 or update == steps
            loss = single.step(report=report)
            if report:
                single_history.append((single.iteration, loss))
        assert grouped.iteration == single.iteration
        np.testing.assert_array_equal(grouped_history, single_history)
        for actual, expected in zip(grouped.model.host_parameters(), single.model.host_parameters()):
            np.testing.assert_array_equal(actual, expected)
        for actual, expected in zip((*grouped.m, *grouped.v), (*single.m, *single.v)):
            np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


def test_metal_fit_reports_nonfinite_loss_at_requested_iteration():
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("no live Apple Metal device")
    model = MLP((1, 4, 1), seed=12, device="metal")
    term = Term([[0.25], [0.5]], log(field() - 10))
    trainer = Trainer(model, [term])
    with pytest.raises(FloatingPointError, match="nonfinite loss at iteration 6"):
        trainer.fit(9, record_every=6)
    assert trainer.iteration == 5


@pytest.mark.parametrize("device", ["metal", "cuda-mlx"])
def test_gpu_kernel_fusion_matches_eager_for_distinct_stencils(device, monkeypatch):
    mx = pytest.importorskip("mlx.core")
    if device == "metal" and not mx.metal.is_available():
        pytest.skip("no live Apple Metal device")
    if device == "cuda-mlx" and (not hasattr(mx, "cuda") or not mx.cuda.is_available()):
        pytest.skip("no live NVIDIA CUDA device through MLX")
    x = np.random.default_rng(701).uniform(-1, 1, size=(19, 3))
    u, v = field(0), field(1)
    terms = [
        Term(x, u.d(0, 2) + v*v.d(0), 2.),
        Term(x, v.d(0, 0) + u.d(2)*v, 3.),
        Term(x[:7], v.d(0) + u.d(2), 1.5),
        Term(x[:3], u + v),
    ]
    model = MLP((3, 7, 5, 2), seed=914, device=device)
    fused = Trainer(model, terms)
    with monkeypatch.context() as unfused:
        unfused.setattr("nexde._cuda_affine_mse.bind_affine_mse", lambda *args: None)
        unfused.setattr("nexde.solver.eager_metal_activation", lambda *args: None)
        unfused.setattr("nexde.solver.eager_cuda_activation", lambda *args: None)
        eager = Trainer(model, terms, compile=False)
    assert [g.accelerator is not None for g in fused.groups] == [True, True, True, False]
    assert all(g.accelerator is None for g in eager.groups)
    assert fused.groups[0].accelerator is not fused.groups[1].accelerator
    loss, grad = fused.loss_and_gradient()
    expected, reference_grad = eager.loss_and_gradient()
    np.testing.assert_allclose(loss, expected, rtol=5e-6)
    np.testing.assert_allclose(fused.loss(), loss, rtol=5e-6)
    for a, b in zip(grad, reference_grad):
        np.testing.assert_allclose(a, b, atol=2e-6, rtol=2e-5)


def test_compiled_metal_uses_general_graph_for_wide_stencil():
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("no live Apple Metal device")
    u = field()
    points = np.random.default_rng(702).uniform(-1, 1, size=(5, 5))
    residual = sum(u.d(i, j) for i, j in combinations_with_replacement(range(5), 2))
    model = MLP((5, 3, 1), seed=17, device="metal")
    trainer = Trainer(model, [Term(points, residual)])
    assert trainer.groups[0].accelerator is None
    assert np.isfinite(trainer.fit(2)[0][1])


def test_grouping_preserves_individual_weights_and_point_counts():
    rng = np.random.default_rng(76)
    points = rng.uniform(-1, 1, size=(23, 1))
    model = MLP((1, 4, 6, 1), seed=95)
    u = field()
    terms = [Term(points[:4], u - .5, weight=3), Term(points[4:], 2*u, weight=7)]
    grouped = Trainer(model, terms)
    total, grad = grouped.loss_and_gradient()
    first, b1 = Trainer(model, terms[:1]).loss_and_gradient()
    second, b2 = Trainer(model, terms[1:]).loss_and_gradient()
    np.testing.assert_allclose([total, grouped.loss()], [first+second,first+second], rtol=5e-14)
    for got, a, b in zip(grad,b1,b2):
        np.testing.assert_allclose(got, a+b, atol=1e-13, rtol=1e-13)


def test_problem_validation_rejects_general_python_and_invalid_shapes():
    base = example()
    for unsafe in ("__import__('os')", "(1).__class__", "D(u, q)", "42"):
        with pytest.raises(ValueError):
            Problem.from_dict({**base, "equations": [unsafe]})
    with pytest.raises(ValueError, match="lower < upper"):
        Problem.from_dict({**base, "coordinates": {"x": [1, 0]}})
    with pytest.raises(ValueError, match="Metal requires float32"):
        solve(base, device="metal", dtype="float64")
    with pytest.raises(ValueError, match="unsupported input derivative"):
        MLP((1, 4, 1)).derivatives([[0.]], [(0, 1, 0)])


def test_cuda_mlx_settings_validate_without_a_device(monkeypatch):
    data = example()
    data["training"]["device"] = "CUDA-MLX:2"
    assert Problem.from_dict(data).training["device"] == "cuda-mlx:2"
    for invalid in ("cuda-mlx:-1", "cuda-mlx:", "cuda-mlx:0:1", "cuda-mlx:²"):
        data["training"]["device"] = invalid
        with pytest.raises(ValueError, match="device must be"):
            Problem.from_dict(data)
    with pytest.raises(ValueError, match="cuda-mlx requires float32"):
        solve(example(), device="cuda-mlx", dtype="float64")
    monkeypatch.setitem(sys.modules, "mlx.core", None)
    with pytest.raises(RuntimeError, match=r"Install nexde\[cuda12\]"):
        MLP((1, 4, 1), device="cuda-mlx")
    info = device_info("CUDA-MLX:02")
    assert info["device"] == "cuda-mlx:2"
    assert info["supported_dtypes"] == ("float32",)
    assert not info["available"] and "Install nexde[cuda12]" in info["message"]


@pytest.mark.parametrize("device", ["metal", "cuda-mlx"])
def test_mlx_model_uses_full_float32_inside_callers_precision_scope(device):
    if not device_info(device)["available"]:
        pytest.skip(f"{device} unavailable")
    from mlx import core as mx
    if not hasattr(mx, "config"):
        pytest.skip("MLX lacks scoped configuration")

    rng = np.random.default_rng(78079)
    coordinates, weight = rng.normal(size=(2, 128, 128)).astype(np.float32)
    bias = np.zeros(128, dtype=np.float32)
    expected = coordinates.astype(np.float64) @ weight.astype(np.float64)
    with mx.config.scoped_update(MLX_ENABLE_TF32=1):
        model = MLP((128, 128), parameters=(weight, bias), device=device)
        actual = model.predict(coordinates)
        assert mx.config.get("MLX_ENABLE_TF32", 0) == 1

    assert actual.dtype == np.float32
    error = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
    assert error < 5e-7


def test_device_info_checks_settings_and_reports_missing_cuda_ordinal(monkeypatch):
    monkeypatch.setattr(jets, "_cpu_jets", None)
    assert device_info("CPU") == {
        "device": "cpu", "dtype": "float64", "supported_dtypes": ("float32", "float64"),
        "available": True, "runtime": "numpy", "native_derivatives": None, "message": None,
    }
    assert device_info(dtype="float32")["dtype"] == "float32"
    with pytest.raises(ValueError, match="device must be"):
        device_info("cuda:-1")
    with pytest.raises(ValueError, match="dtype must be"):
        device_info(dtype="")
    with pytest.raises(ValueError, match="Metal requires float32"):
        device_info("metal", dtype="float64")
    cuda = SimpleNamespace(is_available=lambda: True, device_count=lambda: 1)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda, float64=object()))
    assert device_info("CUDA:00", dtype="float64")["available"]
    info = device_info("CUDA:01", dtype="float64")
    assert info["device"] == "cuda:1" and info["dtype"] == "float64"
    assert not info["available"] and info["message"] == "CUDA device 1 does not exist"


def test_poisson_python_and_checkpoint(tmp_path):
    result = solve(example(), steps=900)
    assert result.report["coordinate_order"] == ("x",)
    assert result.report["fields"] == ("u",)
    x = np.linspace(0., 1., 151)[:, None]
    exact = np.sin(math.pi*x)
    assert np.linalg.norm(result(x)-exact) / np.linalg.norm(exact) < .02
    assert result.report["validation"]["target_met"]
    rho = residual_values(result.model, x, field().d(0, 0))
    assert rho[0].shape == (len(x),)
    destination = tmp_path / "model.npz"
    result.model.save(destination)
    np.testing.assert_array_equal(MLP.load(destination).predict(x), result(x))
    with pytest.raises(FileExistsError):
        result.model.save(destination)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_large_cpu_tiles_match_the_array_derivative_path(monkeypatch, dtype):
    # Isolate the array backend so the fused trainer cannot bypass these individual kernels.
    if not jets.cpu_acceleration_available():
        pytest.skip("optional CPU extension unavailable")
    rng = np.random.default_rng(521)
    points = rng.uniform(size=(1057, 2))
    u = field()
    model = MLP((2, 32, 16, 1), dtype=dtype, seed=229)
    terms = [Term(points, u.d(0, 0) + u.d(1, 1) + u.d(0, 1))]
    native_loss, native_gradient = Trainer(model, terms, compile=False).loss_and_gradient()
    monkeypatch.setattr(jets, "_cpu_jets", None)
    loss, gradient = Trainer(model, terms, compile=False).loss_and_gradient()
    assert loss == native_loss
    for actual, expected in zip(gradient, native_gradient):
        np.testing.assert_array_equal(actual, expected)


def test_cli_json_and_exit_codes(tmp_path):
    cli = [sys.executable, "-m", "nexde.cli"]
    def run(args, text=None):
        out = subprocess.run(cli+args, text=True, input=text, capture_output=True, timeout=30)
        return out.returncode, json.loads(out.stdout)
    status, schema = run(["schema"])
    assert status == 0 and schema["properties"]["version"]["const"] == 1
    assert schema == problem_schema()
    schema_copy = problem_schema()
    schema_copy["properties"].clear()
    assert problem_schema() == schema
    pattern = schema["properties"]["training"]["properties"]["device"]["pattern"]
    assert re.fullmatch(pattern, "cuda-mlx:1")
    status, info = run(["device-info", "--dtype", "float32"])
    assert status == 0 and info["available"] and info["runtime"] == "numpy"
    assert info["dtype"] == "float32" and info["supported_dtypes"] == ["float32", "float64"]
    status, info = run(["device-info", "--device", "metal", "--dtype", "float64"])
    assert status == 2 and info["status"] == "error"
    status, report = run(["validate", "-"], json.dumps(example("heat")))
    assert status == 0 and report["coordinate_order"] == ["x", "t"]
    status, report = run(["validate", "-"], '{"equations":[1]}')
    assert status == 2 and report["status"] == "error"
    path = tmp_path / "sample.npz"
    status, report = run(["demo", "poisson", "--steps", "2", "--checkpoint", str(path)])
    assert status == 3 and report["validation"]["target_met"] is False and path.is_file()
    assert report["coordinate_order"] == ["x"] and report["fields"] == ["u"]
    status, report = run(["predict", str(path), "-"], "[[0.1],[0.2]]")
    assert status == 0 and len(report["values"]) == 2
    line = {"coordinates": {"x": [0, 1]}, "equations": "u-x", "reference": "x",
            "training": {"hidden": [], "accuracy_target": 1e-5}}
    status, report = run(["solve", "-", "--optimizer", "lbfgs", "--line-search", "strong-wolfe", "--steps", "30"],
                         json.dumps(line))
    assert status == 0 and report["line_search"] == "strong-wolfe" and report["validation"]["target_met"]
