"""Exercise GPU L-BFGS fitting and checkpoint resume on an analytic system."""

import numpy as np
import pytest

from nexde import MLP, Term, Trainer, coefficient, device_info, field


@pytest.mark.parametrize(("device", "dtype"), (
    ("cuda-xla", "float64"), ("cuda", "float64"), ("cuda-mlx", "float32"),
))
@pytest.mark.parametrize("line_search", ("armijo", "strong-wolfe"))
def test_cuda_lbfgs_resumes_coupled_inverse_fit(device, dtype, line_search, tmp_path):
    if not device_info(device, dtype=dtype)["available"]:
        pytest.skip(f"{device} is unavailable")

    u, v = field(0), field(1)
    points = np.linspace(.05, .95, 19)[:, None]
    terms = (
        Term(points, (u.d(0) - coefficient("rate") / 2., v.d(0) - 2. * u.d(0))),
        Term([[0.]], (u, v)),
        Term([[1.]], u - 1.),
    )
    model = MLP((1, 2), device=device, dtype=dtype, coefficients={"rate": .7},
                parameters=([[.27, -.3]], [.12, -.38]))
    trainer = Trainer(model, terms, optimizer="lbfgs", line_search=line_search)
    initial = trainer.loss()
    trainer.fit(7)
    checkpoint = tmp_path / "cuda-lbfgs.npz"
    trainer.save(checkpoint)
    resumed = Trainer.load(checkpoint, terms, device=device)
    assert resumed.line_search == line_search
    for fit in (trainer, resumed):
        fit.fit(23)
        assert fit.iteration == 30
        assert fit.model.backend.device == device
        assert fit.loss() < min(1e-8, initial * 1e-6)
        assert fit.model.coefficients["rate"] == pytest.approx(2., abs=2e-4)

    queries = np.linspace(.08, .92, 13)[:, None]
    np.testing.assert_allclose(model.predict(queries), np.hstack((queries, 2. * queries)), atol=1e-4)
    np.testing.assert_allclose(resumed.model.predict(queries), model.predict(queries), atol=2e-7, rtol=1e-6)
