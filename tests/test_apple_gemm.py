import itertools

import numpy as np
import pytest

from nexde import HardConstraint, MLP, Term, Trainer, coordinate, field
from nexde import jets


apple_gemm = getattr(jets._cpu_jets, "apple_gemm", None)
pytestmark = pytest.mark.skipif(apple_gemm is None, reason="Apple system GEMM requires arm64 macOS 13.3 or newer")


@pytest.mark.parametrize("dtype", ("float32", "float64"))
@pytest.mark.parametrize(("left_order", "right_order"), list(itertools.product("CF", repeat=2)))
def test_apple_gemm_preserves_matrix_layout(monkeypatch, dtype, left_order, right_order):
    rng = np.random.default_rng(382)
    left = np.array(rng.normal(size=(129, 29)), dtype=dtype, order=left_order)
    right = np.array(rng.normal(size=(29, 31)), dtype=dtype, order=right_order)
    calls = []

    def gemm(a, b, out):
        calls.append((a.shape, b.shape, out.shape))
        apple_gemm(a, b, out)

    monkeypatch.setattr(jets, "_APPLE_GEMM", gemm)
    result = jets._matrix_product(left, right)
    tolerance = 2e-5 if dtype == "float32" else 2e-13
    np.testing.assert_allclose(result, left @ right, rtol=tolerance, atol=tolerance)
    assert calls == [((129, 29), (29, 31), (129, 31))]
    np.testing.assert_array_equal(jets._matrix_product(left[::2], right), left[::2] @ right)
    assert len(calls) == 1


def test_apple_gemm_rejects_an_overlapping_output():
    left = np.ones((16, 16))
    right = np.ones((16, 16))
    with pytest.raises(ValueError, match="disjoint"):
        apple_gemm(left, right, left)
    with pytest.raises(TypeError, match="matching"):
        apple_gemm(left, right, left.astype(np.float32))


# Directly exercise the array backend. A fused native step bypasses these hooks.
def test_apple_gemm_preserves_cpu_forward_and_parameter_pullback(monkeypatch):
    x, u = coordinate(0), field()
    points = np.linspace(.01, .99, 521)[:, None]
    terms = (Term(points, u.d(0, 0) + 2.),)
    options = {"seed": 7317, "hard_constraints": (HardConstraint(0, 0., x*(1-x)),)}

    monkeypatch.setattr(jets, "_APPLE_GEMM", None)
    reference = Trainer(MLP((1, 16, 17, 1), **options), terms, compile=False)
    expected_loss, expected_gradient = reference.loss_and_gradient()
    reference.fit(23)

    monkeypatch.setattr(jets, "_APPLE_GEMM", apple_gemm)
    candidate = Trainer(MLP((1, 16, 17, 1), **options), terms, compile=False)
    actual_loss, actual_gradient = candidate.loss_and_gradient()
    assert actual_loss == pytest.approx(expected_loss, rel=3e-13)
    for actual, expected in zip(actual_gradient, expected_gradient):
        np.testing.assert_allclose(actual, expected, rtol=2e-11, atol=2e-12)
    assert candidate.fit(23)[-1][0] == reference.iteration == 23
    np.testing.assert_allclose(candidate.model.predict(points), reference.model.predict(points),
                               rtol=2e-11, atol=2e-12)


@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_apple_fusion_for_small_batches_preserves_mixed_derivatives_and_updates(monkeypatch, dtype):
    x, y, u = coordinate(0), coordinate(1), field()
    coords = np.linspace(.025, .975, 513)
    points = np.column_stack((coords, coords[::-1]))
    terms = (Term(points, u.d(0, 1) + x - y),)
    options = {"seed": 91281, "dtype": dtype}
    assert jets._CPU_FUSION_MIN_ELEMENTS == 8192

    with monkeypatch.context() as stock:
        stock.setattr(jets, "_CPU_FUSION_MIN_ELEMENTS", 65536)
        reference = Trainer(MLP((2, 16, 17, 1), **options), terms, compile=False)
        initial_loss, initial_gradient = reference.loss_and_gradient()
        reference.fit(19)
        expected = reference.model.derivatives(points, ((), (0, 1)))

    called = set()
    coordinate_push, readout_pull = jets._CPU_COORDINATE_PUSH, jets._CPU_READOUT_PULL

    def push(*args):
        called.add("coordinate")
        return coordinate_push(*args)

    def pull(*args):
        called.add("readout")
        return readout_pull(*args)

    monkeypatch.setattr(jets, "_CPU_COORDINATE_PUSH", push)
    monkeypatch.setattr(jets, "_CPU_READOUT_PULL", pull)
    candidate = Trainer(MLP((2, 16, 17, 1), **options), terms, compile=False)
    loss, gradients = candidate.loss_and_gradient()
    tolerance = 2e-5 if dtype == "float32" else 2e-12
    assert loss == pytest.approx(initial_loss, rel=tolerance)
    for gradient, wanted in zip(gradients, initial_gradient):
        np.testing.assert_allclose(gradient, wanted, rtol=tolerance, atol=tolerance)
    assert candidate.fit(19)[-1][0] == reference.iteration == 19
    assert called == {"coordinate", "readout"}
    actual = candidate.model.derivatives(points, ((), (0, 1)))
    for order in actual:
        np.testing.assert_allclose(actual[order], expected[order], rtol=tolerance, atol=tolerance)
