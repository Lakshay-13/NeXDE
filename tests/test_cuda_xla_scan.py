"""Check all CUDA-XLA block lengths and resume through the normal trainer API."""

import numpy as np
import pytest

from nexde import HardConstraint, MLP, Term, Trainer, coefficient, coordinate, device_info, field
from nexde import solver


@pytest.mark.parametrize("derivative", ((0,), (0, 0)))
def test_cuda_xla_scan_matches_inspection_full_blocks_and_resume(derivative, tmp_path):
    device = "cuda-xla"
    dtype = "float32"
    if not device_info(device, dtype=dtype)["available"]:
        pytest.skip("CUDA XLA is unavailable")
    x, u = coordinate(0), field()
    points = np.linspace(.11, .92, 12)[:, None]
    terms = (Term(points, u.d(*derivative) + coefficient("rate")*u - x),
             Term([[.2], [.83]], u-[.1, .8], weight=3.))
    args = {"seed": 903513, "dtype": dtype, "coefficients": {"rate": .32}}
    model = MLP((1, 6, 1), device=device, **args)
    schedule = ((11, .002), (35, .001), (60, .0005))
    trainer = Trainer(model, terms, lr_schedule=schedule)
    assert trainer._full_training_block is not None
    reference = Trainer(MLP((1, 6, 1), device="cpu", **args), terms, lr_schedule=schedule)
    for steps in (3, 50, 4):
        before = [model.backend.host(value).copy() for value in (*trainer.m, *trainer.v)]
        initial_loss, initial_grad = trainer.loss_and_gradient()
        for actual, expected in zip((*trainer.m, *trainer.v), before):
            np.testing.assert_array_equal(model.backend.host(actual), expected)
        expected_loss, expected_grad = reference.loss_and_gradient()
        assert initial_loss == pytest.approx(expected_loss, rel=2e-5)
        for actual, expected in zip(initial_grad, expected_grad):
            np.testing.assert_allclose(actual, expected, rtol=5e-5, atol=1e-7)
        assert trainer.fit(steps)[-1][0] == reference.fit(steps)[-1][0]
    path = tmp_path/"scan.npz"
    trainer.save(path)
    resumed = Trainer.load(path, terms, device=device)
    for candidate in (trainer, resumed, reference):
        candidate.fit(53)
    assert resumed.iteration == trainer.iteration == reference.iteration == 110
    np.testing.assert_array_equal(resumed.model.predict(points), model.predict(points))
    np.testing.assert_allclose(reference.model.predict(points), model.predict(points), atol=4e-7)
    assert model.coefficients["rate"] == pytest.approx(reference.model.coefficients["rate"], rel=2e-6)


def test_large_cuda_xla_jet_batches_keep_the_dynamic_schedule():
    if not device_info("cuda-xla")["available"]:
        pytest.skip("CUDA XLA is unavailable")
    points = np.linspace(.01, .99, 3072)[:, None]
    u = field()
    model = MLP((1, 8, 1), device="cuda-xla", seed=70291)
    trainer = Trainer(model, (Term(points, u.d(0, 0) + u - 1.),))
    assert trainer._training_block is not None
    assert trainer._full_training_block is None
    assert trainer.fit(51)[-1][0] == trainer.iteration == 51
    assert np.isfinite(model.predict([[.17], [.52], [.79]])).all()


@pytest.mark.parametrize(("device", "dtype", "tolerance"), (
    ("cpu-xla", "float64", 1e-12),
    ("cuda-xla", "float32", 2e-6),
))
def test_xla_value_prediction_matches_hard_constraints_and_mixed_derivatives(device, dtype, tolerance, monkeypatch):
    if not device_info(device, dtype=dtype)["available"]:
        pytest.skip(f"{device} is unavailable")
    x, t = coordinate(0), coordinate(1)
    conditions = (HardConstraint(0, 1 + t, x * (1 - x)), HardConstraint(2, -.5, t))
    model = MLP((2, 12, 3), device=device, dtype=dtype, seed=206, hard_constraints=conditions,
                coefficients={"rate": .31})
    points = np.array([[0., .25], [1., .75], [.35, 0.], [.39, .64], [.75, .4]])
    reference = MLP((2, 12, 3), device="cpu", dtype=dtype, parameters=model.host_parameters())
    expected = reference.predict(points)
    expected[:, 0] = 1 + points[:, 1] + points[:, 0] * (1 - points[:, 0]) * expected[:, 0]
    expected[:, 2] = -.5 + points[:, 1] * expected[:, 2]
    compiler_policies = []
    compile_prediction = solver._jax_value_prediction

    def record_policy(*args, **kwargs):
        compiler_policies.append(kwargs["cuda_vendor_gemm"])
        return compile_prediction(*args, **kwargs)

    monkeypatch.setattr(solver, "_jax_value_prediction", record_policy)
    values = model.predict(points)
    assert compiler_policies == [model.backend._cuda_vendor_gemm]
    np.testing.assert_allclose(values, expected, atol=tolerance, rtol=tolerance)
    derivatives = model.derivatives(points, ((), (0,), (0, 1)))
    np.testing.assert_allclose(values, derivatives[()], atol=tolerance, rtol=tolerance)
    np.testing.assert_array_equal(values[:2, 0], [1.25, 1.75])
    assert values[2, 2] == -.5


def test_captured_cuda_optimizer_shares_inspection_and_preserves_resume(tmp_path):
    if not device_info("cuda-xla")["available"]:
        pytest.skip("CUDA XLA is unavailable")
    x, u = coordinate(0), field()
    points = np.linspace(.02, .98, 79)[:, None]
    terms = (Term(points, u.d(0, 0) + u - x),)
    kwargs = {"dtype": "float32", "seed": 312, "hard_constraints": (HardConstraint(0, 1., x * (1 - x)),)}
    model = MLP((1, 12, 1), device="cuda-xla", **kwargs)
    if not model.backend._cuda_vendor_gemm:
        pytest.skip("The captured vendor GEMM policy requires an eligible CUDA XLA device")
    schedule = ((19, .002), (51, .001), (61, .0007))
    trainer = Trainer(model, terms, lr_schedule=schedule)
    reference = Trainer(MLP((1, 12, 1), device="cpu", **kwargs), terms, lr_schedule=schedule)
    assert trainer._training_block is not None and trainer._full_training_block is None
    for steps in (50, 11):
        before = [model.backend.host(value).copy() for value in (*trainer.m, *trainer.v)]
        actual_loss, actual_gradient = trainer.loss_and_gradient()
        expected_loss, expected_gradient = reference.loss_and_gradient()
        assert actual_loss == pytest.approx(expected_loss, rel=2e-5)
        for actual, expected in zip(actual_gradient, expected_gradient):
            np.testing.assert_allclose(actual, expected, rtol=5e-5, atol=1e-7)
        for actual, expected in zip((*trainer.m, *trainer.v), before):
            np.testing.assert_array_equal(model.backend.host(actual), expected)
        assert trainer.fit(steps)[-1][0] == reference.fit(steps)[-1][0]
    path = tmp_path / "vendor-adam.npz"
    trainer.save(path)
    loaded = Trainer.load(path, terms, device="cuda-xla")
    for arm in (trainer, loaded, reference):
        arm.fit(50)
    assert trainer.iteration == loaded.iteration == reference.iteration == 111
    np.testing.assert_array_equal(loaded.model.predict(points), model.predict(points))
    np.testing.assert_allclose(reference.model.predict(points), model.predict(points), atol=2e-6, rtol=1e-6)


@pytest.mark.parametrize("device", ("cpu-xla", "cuda-xla"))
def test_grouped_narrow_products_match_dense_gradients_and_resume(device, tmp_path, monkeypatch):
    dtype = "float32"
    if not device_info(device, dtype=dtype)["available"]:
        pytest.skip(f"{device} unavailable")
    if device == "cpu-xla":
        monkeypatch.setattr(solver, "_cuda_xla_combines_affines", lambda _: True)
        monkeypatch.setattr(MLP, "_prefers_cuda_vendor_gemm", lambda _: True)

    def model():
        return MLP((2, 12, 9, 1), seed=31007, device=device, dtype=dtype)

    points = np.random.default_rng(31007).uniform(.05, .95, (4096, 2)).astype(dtype)
    x, u = coordinate(0), field()
    residual = u.d(0, 1) + .41*u.d(0, 0) + u.d(1) - x
    boundary = Term([[0., .12], [0., .43], [1., .27], [1., .63]], u - [.2, .4, .7, .3], weight=1.7)
    terms = (Term(points, residual), boundary)
    trainer = Trainer(model(), terms)
    if device == "cuda-xla" and (not trainer._grouped_affines or not trainer.model._prefers_cuda_vendor_gemm()):
        pytest.skip("Narrow reductions require the CUDA vendor GEMM policy")
    assert trainer._narrow_grouped_products
    assert not Trainer(model(), (Term(points[:4095], residual), boundary))._narrow_grouped_products

    reference = Trainer(model(), terms)
    reference._narrow_grouped_products = False
    loss, gradient = trainer.loss_and_gradient()
    expected, expected_gradient = reference.loss_and_gradient()
    assert loss == pytest.approx(expected, rel=3e-6)
    for observed, wanted in zip(gradient, expected_gradient, strict=True):
        np.testing.assert_allclose(observed, wanted, rtol=3e-5, atol=4e-7)

    for arm in (trainer, reference):
        arm.fit(51)
    path = tmp_path / "grouped-narrow.npz"
    trainer.save(path)
    resumed = Trainer.load(path, terms, device=device)
    assert resumed._narrow_grouped_products
    for arm in (trainer, resumed, reference):
        arm.fit(12)
        assert arm.iteration == 63

    held_out = [[.13, .24], [.55, .65], [.72, .87]]
    assert trainer.loss() == pytest.approx(reference.loss(), rel=1e-4)
    np.testing.assert_allclose(resumed.model.predict(held_out), trainer.model.predict(held_out), atol=1e-7)
    np.testing.assert_allclose(reference.model.predict(held_out), trainer.model.predict(held_out), atol=5e-6)
