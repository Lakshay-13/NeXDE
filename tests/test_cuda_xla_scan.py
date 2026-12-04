"""Check all CUDA-XLA block lengths and resume through the normal trainer API."""

import numpy as np
import pytest

from nexde import MLP, Term, Trainer, coefficient, coordinate, device_info, field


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
