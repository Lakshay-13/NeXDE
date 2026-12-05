import json
import math
import subprocess
import sys

import numpy as np
import pytest

from nexde import (Condition, FourierData, FourierOperator, HardConstraint, Term, Trainer, coefficient, coordinate, field,
                   fit_grid_and_predict, fit_grid_predict_schema, fourier_operator_solver, load_model, select)
from nexde._fourier import GridDerivatives, GridLayout, _AffineFourierBasis
from nexde.backend import Backend, device_info


def test_fft_and_one_sided_mixed_partials_and_exact_discrete_transpose():
    grid = GridLayout(((0., 2 * math.pi), (-1., 1.)), (16, 11), (True, False))
    x, y = np.meshgrid(*grid.axes(), indexing="ij")
    value = (np.sin(3*x) * y**4)[None, ..., None]
    keys = ((), (0, 1, 1), (0, 0, 0, 0), (1, 1, 1, 1))
    compiled = GridDerivatives(grid, keys, Backend())
    base, cross, fourth_x, fourth_y = compiled.forward(value)
    np.testing.assert_array_equal(base, value)
    np.testing.assert_allclose(cross[0, ..., 0], 36 * np.cos(3*x) * y**2, atol=3e-12)
    np.testing.assert_allclose(fourth_x[0, ..., 0], 81 * np.sin(3*x) * y**4, atol=5e-10)
    np.testing.assert_allclose(fourth_y[0, ..., 0], 24 * np.sin(3*x), atol=5e-9)
    rng = np.random.default_rng(315)
    bars = tuple(rng.normal(size=value.shape) for _ in keys)
    lhs = sum(np.sum(bar * term) for bar, term in zip(bars, (base, cross, fourth_x, fourth_y)))
    assert np.sum(value * compiled.pullback(bars)) == pytest.approx(lhs, abs=1e-9)
    nyquist = (np.cos(8*x) + np.sin(x))[None, ..., None]
    first, second = GridDerivatives(grid, ((0,), (0, 0)), Backend()).forward(nyquist)
    np.testing.assert_allclose(first[0, ..., 0], np.cos(x), atol=3e-14)
    np.testing.assert_allclose(second[0, ..., 0], -64 * np.cos(8*x) - np.sin(x), atol=1e-12)


@pytest.mark.parametrize("shared_spectrum", [False, True])
def test_mixed_derivative_on_two_periodic_axes_and_its_transpose(shared_spectrum):
    grid = GridLayout(((0., 2*math.pi), (0., 4*math.pi)), (12, 13), (True, True))
    x, y = np.meshgrid(*grid.axes(), indexing="ij")
    phase = 2*x + 1.5*y
    values = np.sin(phase)[None, ..., None]
    derivative = GridDerivatives(grid, ((0,), (1, 1), (0, 1), (0, 0, 1, 1)), Backend(),
                                 shared_spectrum=shared_spectrum)
    first, pure, second, fourth = derivative.forward(values)
    np.testing.assert_allclose(first[0, ..., 0], 2*np.cos(phase), atol=7e-14)
    np.testing.assert_allclose(pure, -2.25*values, atol=7e-14)
    np.testing.assert_allclose(second, -3*values, atol=7e-14)
    np.testing.assert_allclose(fourth, 9*values, atol=3e-12)
    rng = np.random.default_rng(506)
    bars = tuple(rng.standard_normal(values.shape) for _ in range(4))
    expected = sum(np.sum(value*bar) for value, bar in zip((first, pure, second, fourth), bars))
    assert np.sum(values*derivative.pullback(bars)) == pytest.approx(expected, abs=5e-12)


@pytest.mark.parametrize("activation", ["tanh", "identity"])
def test_trainable_fourier_mode_has_true_nonlocal_effect_and_new_resolution(activation, tmp_path):
    model = FourierOperator({"x": (0, 2*math.pi)}, (11,), ("f",), modes=1, width=1, layers=1,
                            periodic=True, positional_encoding=False, activation=activation)
    weights = [np.zeros_like(value) for value in model.parameters]
    weights[0][0, 0] = 1
    weights[5][0, 0, 0] = 1
    weights[-2][0, 0] = 1
    model.parameters = tuple(weights)
    x = GridLayout(((0., 2 * math.pi),), (16,), (True,)).axes()[0]
    clean = .3*np.sin(x)
    inputs = {"f": np.vstack((clean, clean + .4*np.cos(6*x)))}
    actual = model.predict_grid(inputs)[..., 0]
    expected = np.tanh(clean) if activation == "tanh" else clean
    np.testing.assert_allclose(actual, np.broadcast_to(expected, actual.shape), atol=1e-14)
    checkpoint = tmp_path / "fno.npz"
    model.save(checkpoint)
    np.testing.assert_array_equal(load_model(checkpoint).predict_grid(inputs)[..., 0], actual)
    # An impulse away from x=0 changes prediction at x=0 via the learned mode.
    pulse = np.zeros((1, len(x)))
    pulse[0, 1] = 1.
    assert abs(model.predict_grid({"f": pulse})[0, 0, 0]) > .10


@pytest.mark.parametrize("activation", ["tanh", ("gelu", "softplus")])
@pytest.mark.parametrize("differentiation,decoder_width", [("grid", None), ("grid", 4), ("decoder", 4)])
def test_fourier_native_all_weight_and_physical_parameter_gradient(activation, differentiation, decoder_width):
    rng = np.random.default_rng(291)
    x = coordinate(0)
    model = FourierOperator({"x": (0, 1), "y": (0, 2 * math.pi)}, (8, 9), ("f", "k"), ("u", "v"),
                            modes=(1, 2), layers=2, width=3, periodic=(False, True), seed=78, activation=activation,
                            hard_constraints=(HardConstraint(0, 1-x, x*(1-x)),), coefficients={"alpha": .3},
                            differentiation=differentiation, decoder_width=decoder_width)
    points = model.training_points(rng.normal(size=(2, 8, 9, 2)))
    u, v, f, k = (field(i) for i in range(4))
    equation = k.d(0) * u.d(1) + coefficient("alpha") * u.d(0, 1) - f + v
    term = Term(points, (equation, v.d(1, 1) + f.d(1)), weight=.4)
    observed = Term(points, select(u, 36, 42), sample_weights=np.arange(6) + 1)
    trainer = Trainer(model, (term, observed))
    value, gradient = trainer.loss_and_gradient()
    assert value == pytest.approx(trainer.loss(), abs=5e-14)
    assert len(trainer.groups) == 1
    assert (0, 0) not in trainer.groups[0].plan.keys
    saved = model._state()
    variations = tuple(rng.normal(size=array.shape) for array in saved)
    step = 3e-6
    model._set_state(tuple(theta + step*d for theta, d in zip(saved, variations)))
    positive = trainer.loss()
    model._set_state(tuple(theta - step*d for theta, d in zip(saved, variations)))
    negative = trainer.loss()
    model._set_state(saved)
    calculated = sum(np.sum(g*d) for g, d in zip(gradient, variations))
    assert calculated == pytest.approx((positive-negative)/(2*step), rel=2e-7, abs=1e-8)


@pytest.mark.parametrize("device", ["cpu", "metal"])
def test_fixed_affine_fourier_basis_matches_the_periodic_fft_adjoint(device):
    if not device_info(device)["available"]:
        pytest.skip(f"{device} unavailable")
    rng = np.random.default_rng(4219)
    dtype = "float32" if device == "metal" else "float64"
    shape = (10, 9)
    x = coordinate(0)
    model = FourierOperator({"x": (0., 2*math.pi), "y": (-1., 3.)}, shape, ("f", "k"), ("u", "v"),
                            modes=(1, 2), periodic=True, width=4, layers=1, activation="identity",
                            positional_encoding=False, decoder_width=4, differentiation="decoder",
                            coefficients={"alpha": .3}, hard_constraints=(HardConstraint(0, x, 1 + x*x),),
                            seed=71, device=device)
    with model.backend.scope():
        model.parameters = tuple(model.backend.array(rng.normal(0, .15, size=p.shape)) for p in model.parameters)
    points = model.training_points(rng.normal(size=(2, *shape, 2)))
    u, v, f, k = (field(i) for i in range(4))
    terms = (Term(points, (coefficient("alpha") * u.d(0, 1) - k + v, v.d(1, 1) + f.d(1)), weight=.3),
             Term(points, u + .2*v - f))
    trainer = Trainer(model, terms)
    fft = trainer.groups[0].operator
    if device == "cpu":
        with model.backend.scope():
            fft.input_modes = fft.spectral._read(fft.inputs)
            fft._prepare_linear_trunk(model, model.grid, fft.decoder_plan.keys)
            fft.affine_basis = _AffineFourierBasis(model.grid, model.modes, model.backend, fft.input_modes,
                                                   fft.linear_factors, fft.linear_inputs)
    assert fft.affine_basis is not None
    value, gradients = trainer.loss_and_gradient()
    fft.affine_basis = None
    reference, exact = trainer.loss_and_gradient()
    rtol, atol = (7e-5, 4e-6) if dtype == "float32" else (5e-12, 2e-12)
    np.testing.assert_allclose(value, reference, rtol=rtol, atol=atol)
    for actual, expected in zip(gradients, exact, strict=True):
        np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol)


def test_decoder_mixed_partials_and_hard_constraints_at_a_new_resolution(tmp_path):
    bounds = ((0., 2*math.pi), (-1., 1.))
    x, y = np.meshgrid(*GridLayout(bounds, (11, 10), (True, False)).axes(), indexing="ij")
    y_coordinate = coordinate(1)
    model = FourierOperator(dict(zip(("x", "y"), bounds)), (9, 7), ("f",), modes=1, width=1, layers=1,
                            periodic=(True, False), positional_encoding=False, activation="identity",
                            decoder_width=1, differentiation="decoder",
                            hard_constraints=(HardConstraint(0, .15*y_coordinate, 1-y_coordinate**2),))
    weights = [np.zeros_like(value) for value in model.parameters]
    weights[0][0, 0] = weights[2][0, 0] = 1
    weights[-4][0, 0], weights[-3][0] = 1.6, .13
    weights[-2][0, 0], weights[-1][0] = .87, .05
    model.parameters = tuple(weights)
    source = .3*np.sin(2*x)*y**2
    z = 1.6*source + .13
    zx = .96*np.cos(2*x)*y**2
    zy = .96*np.sin(2*x)*y
    zxy = 1.92*np.cos(2*x)*y
    zxx = -1.92*np.sin(2*x)*y**2
    t = np.tanh(z)
    slope = .87*(1-t*t)
    values = .15*y + (1-y*y)*(.87*t + .05)
    mixed = (1-y*y)*slope*(zxy-2*t*zx*zy) - 2*y*slope*zx
    pure = (1-y*y)*slope*(zxx-2*t*zx*zx)
    inputs = {"f": source[None]}
    requested = ((), (0, 1), (0, 0))
    result = model.derivatives(inputs, requested)
    for key, expected in zip(requested, (values, mixed, pure)):
        np.testing.assert_allclose(result[key][0, ..., 0], expected, atol=2e-13, rtol=0)
    grid_model = FourierOperator(dict(zip(("x", "y"), bounds)), (9, 7), ("f",), modes=1, width=1, layers=1,
                                 periodic=(True, False), positional_encoding=False, activation="identity",
                                 decoder_width=1, parameters=weights, hard_constraints=model.hard_constraints)
    np.testing.assert_array_equal(grid_model.predict_grid(inputs), model.predict_grid(inputs))
    assert np.max(np.abs(grid_model.derivatives(inputs, ((0, 0),))[(0, 0)][0, ..., 0] - pure)) > 1e-3
    path = tmp_path / "decoder.npz"
    model.save(path)
    restored = load_model(path)
    assert restored.decoder_width == 1 and restored.differentiation == "decoder"
    np.testing.assert_array_equal(restored.derivatives(inputs, requested)[(0, 1)], result[(0, 1)])


def _periodic(**options):
    x = 2*math.pi * np.arange(12) / 12
    force = np.array([.6, .91, -1.1])[:, None] * np.sin(x)
    solver = fourier_operator_solver({"x": (0, 2*math.pi)}, ("f",), lambda v: -v["u"].d(0, 0)-v["f"],
                                     periodic=True, modes=1, width=3, layers=1, positional_encoding=False,
                                     training={"lr": .02}, **options)
    return solver, force


@pytest.mark.parametrize("differentiation,decoder_width", [("grid", None), ("decoder", 3)])
def test_fourier_public_repeats_resume_portable_model_and_objective(tmp_path, differentiation, decoder_width):
    solver, force = _periodic(differentiation=differentiation, decoder_width=decoder_width)
    data = FourierData({"f": force[:2]}, {"u": force[:2]},
                       {"u": np.where(np.arange(12) % 2 == 0, 1., 0.)})
    holdout = FourierData({"f": force[-1:]}, {"u": force[-1:]})
    repeat = {"seeds": [7, 21], "workers": 2, "executor": "process"}
    schedule = [(30, .0008)]
    short = solver.fit(data, 24, validation=holdout, lr_schedule=schedule, **repeat)
    path = tmp_path / "repeat"
    short.save(path)
    resumed = solver.fit(data, 36, validation=holdout, resume=path, **repeat)
    direct = solver.fit(data, 60, validation=holdout, lr_schedule=schedule, seeds=[7, 21], workers=1)
    assert short.report["workers"] == 2
    assert resumed[0].report["steps"] == 60
    assert resumed[0].report["lr_schedule"] == [[30, .0008]]
    assert resumed[0].report["next_lr"] == .0008
    assert resumed[0].report["differentiation"] == differentiation
    assert resumed[0].report["decoder_width"] == decoder_width
    assert resumed.report["grid_shape"] == (12,)
    assert resumed.predict(holdout.inputs).shape == (2, 1, 12, 1)
    np.testing.assert_array_equal(resumed.predict(holdout.inputs), direct.predict(holdout.inputs))
    model = load_model(path / "seed-7.npz")
    assert isinstance(model, FourierOperator)
    np.testing.assert_array_equal(model.predict_grid(holdout.inputs), short[0](holdout.inputs))
    with pytest.raises(ValueError, match="objective differs"):
        solver.fit(FourierData(data.inputs, {"u": force[:2] + 1}), 1, resume=path / "seed-7.npz")


def test_fourier_face_condition_and_actionable_input_errors():
    s = fourier_operator_solver({"x": (0, 1)}, ("f",), "D(u,x,x) - f", modes=1, width=2, layers=1,
                                 conditions=[Condition.on_boundary("N(u)+u", at={"x": "low"})])
    source = np.ones((2, 5))
    fit = s.fit({"f": source}, 8)
    assert np.isfinite(fit.report["final_training_loss"])
    with pytest.raises(ValueError, match="exactly"):
        s.fit({"unknown": source}, 1)
    with pytest.raises(ValueError, match="Fourier mode"):
        s.fit({"f": source[:, :2]}, 1)
    with pytest.raises(ValueError, match="on axis"):
        fourier_operator_solver({"x": (0, 1)}, ("f",), "u - f", modes=1,
                                conditions=[Condition.initial({"x": .3}, "u")]).fit({"f": source}, 1)
    with pytest.raises(ValueError, match="observation_weights"):
        s.fit({"f": source}, 1, observation_weights={"u": source})
    with pytest.raises(ValueError, match="activation"):
        FourierOperator({"x": (0, 1)}, (5,), ("f",), modes=1, activation=["tanh"])
    with pytest.raises(ValueError, match="differentiation"):
        FourierOperator({"x": (0, 1)}, (5,), ("f",), modes=1, differentiation="autodiff")
    with pytest.raises(ValueError, match="decoder_width"):
        FourierOperator({"x": (0, 1)}, (5,), ("f",), modes=1, decoder_width=True)


def grid_request():
    x = 2*math.pi * np.arange(8) / 8
    train = [[float(v) for v in np.sin(x)], [float(v) for v in .6*np.cos(x)]]
    predict = [[float(v) for v in -.8*np.sin(x+.2)]]
    return {"problem": {"coordinates": {"x": [0, 2*math.pi]}, "input_fields": ["f"],
                        "periodic": True, "equations": "u - D(u,x,x) - 2*f", "modes": 1, "width": 4, "layers": 1,
                        "positional_encoding": False, "activation": "identity",
                        "training": {"accuracy_target": .12}},
            "train": {"inputs": {"f": train}}, "inputs": {"f": predict},
            "validation": {"inputs": {"f": predict}, "observations": {"u": predict}},
            "training": {"steps": 100, "lr": .01, "stop_on_target": True, "record_every": 5, "seed": 312}}


@pytest.mark.parametrize("differentiation,decoder_width", [("grid", None), ("decoder", 4)])
def test_fourier_json_schema_cli_and_python_tool(differentiation, decoder_width):
    import jsonschema

    request = grid_request()
    request["problem"].update(differentiation=differentiation, decoder_width=decoder_width)
    request["training"]["lr_schedule"] = [[0, .01], [100, .004]]
    schema = fit_grid_predict_schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    jsonschema.validate(request, schema)
    result = fit_grid_and_predict(**request)
    assert result["report"]["validation"]["target_met"] is True
    assert result["report"]["stopped_on_target"] is True
    assert result["report"]["differentiation"] == differentiation
    assert result["report"]["lr_schedule"] == [[0, .01], [100, .004]]
    process = subprocess.run([sys.executable, "-m", "nexde", "fit-grid-predict", "-"],
                             input=json.dumps(request), text=True, check=True, capture_output=True)
    assert json.loads(process.stdout)["values"] == result["values"]
    process = subprocess.run([sys.executable, "-m", "nexde", "fit-grid-predict-schema"],
                             text=True, check=True, capture_output=True)
    assert json.loads(process.stdout) == schema
