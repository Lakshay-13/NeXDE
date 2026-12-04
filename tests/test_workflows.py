import math

import numpy as np
import pytest

from nexde import (Condition, Ellipsoid, FeatureMap, GaussLegendre, HardConstraint, MLP, Problem, Solver, Term,
                   Trainer, coefficient, coordinate, device_info, example, exp, field, fractional_laplacian,
                   residual_values, solve, spherical_laplacian, spherical_to_cartesian)


def test_bundle_conditions_and_bound_solution(tmp_path):
    problem = example("bundle")
    solution = solve(problem)
    assert solution.report["parameter_order"] == ("start", "initial", "rate")
    assert solution.report["coordinate_order"] == ("t", "start", "initial", "rate")
    family = solution.bind(rate=1.6, start=.27, initial=.8)
    assert family.coordinates == ("t",)
    t = np.linspace(0., 1., 13)[:, None]
    np.testing.assert_allclose(family(t), .8+1.6*(1.27*t+.5*t*t), rtol=2e-6)
    checkpoint = tmp_path/"bundle.npz"
    solution.save(checkpoint)
    resumed = solve(problem, resume=checkpoint, steps=3)
    np.testing.assert_allclose(resumed.bind(rate=1.6, start=.27, initial=.8)(t), family(t), rtol=2e-6)
    with pytest.raises(ValueError, match="proper subset"):
        solution.bind(missing=1.)
    with pytest.raises(ValueError, match="finite real"):
        solution.bind(initial=float("nan"))
    with pytest.raises(ValueError, match="slice points"):
        family([[.2, .3]])
    with pytest.raises(ValueError, match="distinct from coordinates"):
        Problem.from_dict({**problem, "parameters": {"t": [0., 1.]}})


def test_family_boundary_has_no_parameter_faces():
    def sample(request):
        batch = request.draw()
        assert request.boundary and (batch.normals[:, 1] == 0).all()
        assert np.all((batch.points[:, 1] > .4) & (batch.points[:, 1] < 1.4))
        return batch

    solver = Solver(coordinates={"x": [0., 1.]}, parameters={"a": [.4, 1.4]}, equations="D(u,x)",
                    conditions=[Condition.on_boundary("u-a", train_generator=sample, validation_generator=sample)],
                    reference="a", training={"hidden": [], "optimizer": "lbfgs", "steps": 20, "seed": 48})
    actual = solver.fit().bind(a=.85)([[.14], [.41], [.91]])
    np.testing.assert_allclose(actual, .85, atol=1e-8)


def test_spherical_operator_accepts_explicit_axis_order():
    polar, phi, r = (coordinate(i) for i in range(3))
    x, y, z = spherical_to_cartesian(r, polar, phi)
    laplacian = spherical_laplacian(x+y+z+r**2, 2, 0, 1)
    model = MLP((3, 1))
    points = [[.25, -.5, .51], [1.91, 2.5, 1.25], [2.7, .2, .81]]
    output, = residual_values(model, points, laplacian + 0*field())
    np.testing.assert_allclose(output, 6., atol=1e-12)
    with pytest.raises(ValueError, match="distinct"):
        spherical_laplacian(field(), 0, 1, 0)


def test_quadrature_normalization_and_parameter_gradient(tmp_path):
    u = field()
    model = MLP((1, 1), parameters=([[1.]], [0.]))
    samples = [[.1], [.3], [.7]]
    residual = u-coordinate(0)**2
    trainer = Trainer(model, [Term(samples, residual, 3., sample_weights=[1., 3., 8.])])
    loss, grad = trainer.loss_and_gradient()
    x = np.asarray(samples)[:, 0]
    residue = x-x*x
    mass = np.array([1., 3., 8.])/12
    assert loss == pytest.approx(3 * np.dot(mass, residue**2))
    assert trainer.loss() == pytest.approx(loss)
    np.testing.assert_allclose(grad[0], [[6*np.dot(mass, residue*x)]])
    np.testing.assert_allclose(grad[1], [6*np.dot(mass, residue)])
    path = tmp_path/"quadrature.npz"
    trainer.save(path)
    with pytest.raises(ValueError, match="objective differs"):
        Trainer.load(path, [Term(samples, residual, 3., sample_weights=[1., 8., 3.])])
    with pytest.raises(ValueError, match="nonnegative"):
        Trainer(model, [Term(samples, residual, sample_weights=[1, -2, 3])])


def test_gauss_legendre_weighted_residual_and_validation():
    fitter = Solver(coordinates={"x": [0., 1.]}, equations="u-x**2", features="x**3", reference="x**2",
                    train_generator=GaussLegendre(4), validation_generator=GaussLegendre(5),
                    training={"hidden": [], "interior": 4, "validation": 5, "optimizer": "lbfgs", "steps": 24})
    result = fitter.fit()
    # Integral normal equations for the best a*x³ + b approximation to x².
    a, b = np.linalg.solve([[1/7, 1/4], [1/4, 1.]], [1/6, 1/3])
    error = (a*a/7 + 2*a*b/4 + b*b - 2*a/6 - 2*b/3 + 1/5)
    np.testing.assert_allclose(result.model.host_parameters()[0], [[a]], atol=1e-9)
    assert result.report["final_training_loss"] == pytest.approx(error)
    assert result.report["validation"]["interior_rms"] == pytest.approx([math.sqrt(error)])
    assert result.report["validation"]["relative_l2_error"] == pytest.approx(math.sqrt(5*error))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("order", [3, 4])
def test_univariate_native_activation_matches_general_chain(dtype, order):
    from nexde import jets

    if jets._CPU_UNIVARIATE_PUSH is None:
        pytest.skip("C++ derivative extension is unavailable")
    plan = jets.JetPlan.from_derivatives(((1,)*order,), 2)
    assert plan.keys == tuple((1,)*k for k in range(order+1))
    assert plan.univariate_order == order
    assert not jets.JetPlan.from_derivatives(((0, 1, 1),), 2).univariate_order
    rng = np.random.default_rng(84212)
    stack, target = (rng.normal(size=(order+1, 79, 13)).astype(dtype) for _ in range(2))
    reference, cotangent = stack.astype(np.float64), target.astype(np.float64)
    expected, tape = jets._higher_hidden(reference, np.tanh(reference[0]), plan, np)
    actual, recorded = jets.hidden(stack, plan, np)
    assert isinstance(recorded, np.ndarray)
    tolerance = 3e-5 if dtype == "float32" else 2e-13
    np.testing.assert_allclose(actual, expected, rtol=tolerance, atol=tolerance)
    actual_gradient = jets.hidden_pullback(stack, recorded, target, plan, np)
    expected_gradient = jets._higher_pullback(reference, tape, cotangent, plan, np)
    np.testing.assert_allclose(actual_gradient, expected_gradient, rtol=tolerance, atol=tolerance)
    assert np.linalg.norm(actual_gradient-expected_gradient)/np.linalg.norm(expected_gradient) < tolerance*.02


@pytest.mark.parametrize("device", ["metal", "cuda-mlx"])
def test_compiled_high_derivative_kernel_matches_cpu(device):
    info = device_info(device)
    if not info["available"]:
        pytest.skip(info["message"])
    u = field()
    terms = [Term(np.linspace(.05, .95, 141)[:, None], (u.d(0, 0, 0) + u, u.d(0, 0, 0, 0) - 1.))]
    expected_model = MLP((1, 9, 7, 1), seed=9)
    model = MLP(expected_model.widths, parameters=expected_model.host_parameters(), device=device)
    expected = Trainer(expected_model, terms)
    candidate = Trainer(model, terms, compile=True)
    assert candidate.groups[0].accelerator is not None
    loss, gradients = candidate.loss_and_gradient()
    ref_loss, ref_gradients = expected.loss_and_gradient()
    assert loss == pytest.approx(ref_loss, rel=2e-5)
    for first, second in zip(gradients, ref_gradients):
        np.testing.assert_allclose(first, second, atol=1e-5, rtol=3e-5)
    candidate.fit(4)
    expected.fit(4)
    np.testing.assert_allclose(model.predict([[.22], [.74]]), expected_model.predict([[.22], [.74]]), atol=2e-6)


@pytest.mark.parametrize("axes", [(0, 1), (0, 0, 1, 1)])
def test_eager_metal_derivatives_preserve_array_fit_and_resume(tmp_path, monkeypatch, axes):
    if not device_info("metal")["available"]:
        pytest.skip("Apple Metal unavailable")
    u, v = field(), field(1)
    x, y = coordinate(0), coordinate(1)
    scale = coefficient("scale")
    points = np.random.default_rng(621).uniform(-.8, .8, (17, 2))
    terms = [Term(points, (u.d(*axes) - scale * v + y, v.d(1) + .3*u),
                  weight=1.2, sample_weights=np.linspace(.3, 1.3, len(points)))]
    options = {"device": "metal", "seed": 17, "coefficients": {"scale": .8},
               "activation": ("tanh", "sin"), "feature_map": FeatureMap(2, (x+.2*x*y, y)),
               "hard_constraints": (HardConstraint(0, y, 1-x*x),)}
    candidate = Trainer(MLP((2, 9, 7, 2), **options), terms, compile=False)
    assert candidate.groups[0].accelerator is not None
    with monkeypatch.context() as control:
        control.setattr("nexde.solver.eager_metal_activation", lambda xp, plan: None)
        array = Trainer(MLP(candidate.model.widths, **options), terms, compile=False)
    measured, gradients = candidate.loss_and_gradient()
    reference, reference_gradients = array.loss_and_gradient()
    assert measured == reference
    for gradient, expected in zip(gradients, reference_gradients, strict=True):
        np.testing.assert_array_equal(gradient.view(np.uint32), expected.view(np.uint32))

    candidate.fit(4, record_every=2)
    checkpoint = tmp_path / "ordered-metal.npz"
    candidate.save(checkpoint)
    restored = Trainer.load(checkpoint, terms, device="metal", compile=False)
    assert restored.groups[0].accelerator is not None
    restored.fit(3)
    array.fit(7)
    assert restored.iteration == array.iteration == 7
    assert restored.model.coefficients == array.model.coefficients
    for a, b in zip(restored.model.host_parameters(), array.model.host_parameters(), strict=True):
        np.testing.assert_array_equal(a.view(np.uint32), b.view(np.uint32))
    for state in ("m", "v"):
        for a, b in zip(getattr(restored, state), getattr(array, state), strict=True):
            np.testing.assert_array_equal(restored.backend.host(a).view(np.uint32), array.backend.host(b).view(np.uint32))
    queries = np.random.default_rng(622).uniform(-1., 1., (11, 2))
    np.testing.assert_array_equal(restored.model.predict(queries), array.model.predict(queries))


@pytest.mark.parametrize("order", [1, 5])
def test_eager_metal_array_route_handles_other_derivative_orders(order):
    if not device_info("metal")["available"]:
        pytest.skip("Apple Metal unavailable")
    term = Term(np.linspace(-.8, .8, 9)[:, None], field().d(*(0,) * order) - .7)
    trainer = Trainer(MLP((1, 5, 1), device="metal", seed=27), [term], compile=False)
    assert trainer.groups[0].accelerator is None
    assert math.isfinite(trainer.fit(3)[-1][1])


def test_wide_metal_first_layer_preserves_sparse_coordinate_derivatives(monkeypatch):
    if not device_info("metal")["available"]:
        pytest.skip("Apple Metal unavailable")
    from nexde._gpu_jets import _CoordinateMetal

    launches = []
    forward, reverse = _CoordinateMetal.forward, _CoordinateMetal.pullback

    def push(self, linear, weight, bias):
        assert linear.ndim == 2
        launches.append("push")
        return forward(self, linear, weight, bias)

    def pull(self, weight, activation, adjoint):
        value = reverse(self, weight, activation, adjoint)
        assert value.shape[0] == 3  # Value and two first partials of the affine input.
        launches.append("pull")
        return value

    monkeypatch.setattr(_CoordinateMetal, "forward", push)
    monkeypatch.setattr(_CoordinateMetal, "pullback", pull)
    points = np.random.default_rng(7843).uniform(-.7, .8, (2056, 3))
    u = field()
    terms = [Term(points, (u.d(0) + u.d(0, 2) + .5*u, u.d(2, 2) - coordinate(2)))]
    host = MLP((3, 32, 8, 1), seed=511)
    model = MLP(host.widths, device="metal", parameters=host.host_parameters())
    expected, candidate = Trainer(host, terms), Trainer(model, terms, compile=True)
    loss, gradient = candidate.loss_and_gradient()
    reference, target = expected.loss_and_gradient()
    assert launches == ["push", "pull"]
    np.testing.assert_allclose(loss, reference, rtol=5e-6)
    for value, answer in zip(gradient, target):
        np.testing.assert_allclose(value, answer, rtol=3e-5, atol=3e-6)
    candidate.fit(11)
    expected.fit(11)
    np.testing.assert_allclose(model.predict(points[::40]), host.predict(points[::40]), atol=3e-6)


@pytest.mark.parametrize(("dimensions", "derivatives"), [(1, ((0,),)), (1, ((0, 0, 0, 0),)),
                         (2, ((0, 0), (0, 1), (1, 1))), (3, ((0, 0), (1, 1), (2, 2)))])
def test_cuda_shipped_kernels_match_host_loss_and_pullback(monkeypatch, dimensions, derivatives):
    if not device_info("cuda-mlx")["available"]:
        pytest.skip("CUDA MLX unavailable")
    import mlx.core as mx

    from nexde._gpu_jets import gpu_activation

    launch = getattr(mx.fast, "precompiled_cuda_kernel", None)
    if launch is None:
        pytest.skip("MLX precompiled CUDA kernels unavailable")
    observed = set()

    def capture(**arguments):
        name = arguments["name"]
        if name.startswith(("nexde_cuda_forward_", "nexde_cuda_pullback_")):
            observed.add(name)
        return launch(**arguments)

    monkeypatch.setattr(mx.fast, "precompiled_cuda_kernel", capture)
    gpu_activation.cache_clear()
    try:
        points = np.random.default_rng(83621).uniform(-1., 1., (173, dimensions))
        u = field()
        residuals = tuple(u.d(*axes) + .3*u - coordinate(0) for axes in derivatives)
        terms = [Term(points, residuals)]
        host = MLP((dimensions, 13, 9, 1), seed=68)
        expected = Trainer(host, terms)
        candidate = Trainer(MLP(host.widths, device="cuda-mlx", parameters=host.host_parameters()), terms)
        reference, pullback = expected.loss_and_gradient()
        loss, gradient = candidate.loss_and_gradient()
        assert len(observed) == 2
        assert {name.split("_", 3)[2] for name in observed} == {"forward", "pullback"}
        assert len({name.split("_", 3)[3] for name in observed}) == 1
        assert loss == pytest.approx(reference, rel=5e-6)
        for actual, answer in zip(gradient, pullback):
            np.testing.assert_allclose(actual, answer, atol=3e-6, rtol=3e-5)
        candidate.fit(11)
        expected.fit(11)
        np.testing.assert_allclose(candidate.model.predict(points), host.predict(points), atol=4e-6)
    finally:
        gpu_activation.cache_clear()


@pytest.mark.parametrize("device", ["cuda", "cuda-xla"])
def test_compiled_cuda_solver_trains_with_multiple_residual_fields(device):
    if not device_info(device)["available"]:
        pytest.skip(f"{device} unavailable")
    solution = solve(example("interface"), device=device, compile=True, dtype="float32")
    assert solution.report["device"] == device and solution.report["compile"]
    assert solution.report["validation"]["target_met"]
    if device == "cuda-xla":
        backend = solution.model.backend
        assert backend.jax_device.platform == "gpu"
        assert all(parameter.devices() == {backend.jax_device} for parameter in solution.model.parameters)


def test_cuda_xla_float32_periodic_fit_reaches_target():
    if not device_info("cuda-xla")["available"]:
        pytest.skip("cuda-xla unavailable")
    solution = solve(example("periodic"), device="cuda-xla")
    assert solution.report["validation"]["target_met"]


def test_compiled_cuda_reuses_solver_across_distinct_collocation_shapes(monkeypatch):
    if not device_info("cuda")["available"]:
        pytest.skip("cuda unavailable")
    import torch

    compile = torch.compile
    monkeypatch.setattr(torch, "compile", lambda function, **settings: compile(function, backend="eager", **settings))
    problem = {"coordinates": {"x": [0, 1]}, "equations": "D(u,x)-1",
               "conditions": [{"at": {"x": "low"}, "residual": "u"}], "reference": "x",
               "training": {"hidden": [], "optimizer": "lbfgs", "accuracy_target": 1e-4}}
    for points in range(8, 18):
        result = solve(problem, device="cuda", compile=True, interior=points, steps=12)
        assert result.report["compile"] and result.report["validation"]["target_met"]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_xla_inspection_does_not_change_training_or_optimizer_state(dtype):
    info = device_info("cpu-xla", dtype=dtype)
    if not info["available"]:
        pytest.skip(info["message"])
    terms = [Term(np.linspace(0., 1., 30)[:, None], (field().d(0, 0) - 2., field()-coordinate(0)**2))]
    first, second = (Trainer(MLP((1, 6, 1), seed=421, device="cpu-xla", dtype=dtype), terms) for _ in range(2))
    before = first.model.host_parameters()
    loss, _ = first.loss_and_gradient()
    assert loss == pytest.approx(first.loss(), rel=2e-6)
    assert first.iteration == 0
    for start, end in zip(before, first.model.host_parameters()):
        np.testing.assert_array_equal(start, end)
    first.fit(56, record_every=25)
    second.fit(56, record_every=100)
    for a, b in zip(first.model.host_parameters(), second.model.host_parameters()):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("trainable", [False, True])
def test_centered_fractional_operator_preserves_double_precision_loss_and_pullback(trainable):
    disk = Ellipsoid([0, 0], [1, 1])
    rng = np.random.default_rng(331)
    points = rng.uniform(-.49, .49, (16, 2))
    order = 1. + 1/(1 + exp(-coefficient("raw"))) if trainable else 1.5
    model = MLP((2, 7, 1), coefficients={"raw": .14} if trainable else None)
    results = []
    for reduction in ("direct", "centered"):
        grid = fractional_laplacian(points, disk, order=order, directions=6, resolution=95, reduction=reduction)
        trainer = Trainer(model, [Term(grid.points, grid.integral(field()) - 1.)])
        results.append(trainer.loss_and_gradient())
    assert results[0][0] == pytest.approx(results[1][0], abs=1e-12)
    for a, b in zip(results[0][1], results[1][1]):
        np.testing.assert_allclose(a, b, atol=9e-12, rtol=9e-12)
