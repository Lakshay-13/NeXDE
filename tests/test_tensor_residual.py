"""Verify shaped residuals through the public equations and optimizers."""

import numpy as np
import pytest

from nexde import (MLP, Term, Trainer, coefficient, coordinate, device_info, field, residual_values,
                   sample_posterior, solver_1d, tensor, tensor_operation)


def _mix(xp, a, b):
    return a * b[:, None, None]


def _mix_reverse(xp, args, value, bar):
    a, b = args
    return b[:, None, None] * bar, xp.sum(a * bar, axis=(1, 2))


def _mix_pushforward(xp, args, value, tangents):
    a, b = args
    da, db = tangents
    return _mix(xp, da, b) + _mix(xp, a, db)


def _mix_derivative(args, tangents):
    a, b = args
    da, db = tangents
    return tensor([[da[i, j]*b + a[i, j]*db for j in range(2)] for i in range(2)])


def _multiply(name, entries, scale, *, derivative=True, pushforward=True):
    return tensor_operation(name, _mix, _mix_reverse, entries, scale, shape=(2, 2),
                            derivative=_mix_derivative if derivative else None,
                            pushforward=_mix_pushforward if pushforward else None)


def _model(device="cpu"):
    return MLP((1, 2), device=device, parameters=(np.array([[.6, -.7]]), np.array([1.2, .3])),
               coefficients={"gain": .5})


def _matrix():
    u, v, x = field(), field(1), coordinate(0)
    return tensor([[u*v, u.d(0)], [v+x, u-2*v]])


@pytest.mark.parametrize("device", ("cpu", "cpu-xla", "metal", "mps", "cuda", "cuda-mlx", "cuda-xla"))
def test_batched_value_and_weighted_adjoint_match_scalar_equations(device):
    info = device_info(device)
    if not info["available"]:
        pytest.skip(info["message"])
    points = np.linspace(.12, .88, 13)[:, None]
    weights = np.arange(1., 14.)
    matrix = _matrix()
    gain = coefficient("gain")
    shaped = _multiply("weighted-coupled-matrix", matrix, gain)
    shaped_trainer = Trainer(_model(device), [Term(points, shaped, weight=2., sample_weights=weights)])
    flat = tuple(matrix[i, j]*gain for i in range(2) for j in range(2))
    flat_trainer = Trainer(_model(device), [Term(points, flat, weight=2., sample_weights=weights)])
    shaped_loss, shaped_grad = shaped_trainer.loss_and_gradient()
    flat_loss, flat_grad = flat_trainer.loss_and_gradient()
    tolerance = 2e-12 if info["dtype"] == "float64" else 4e-6
    assert shaped_loss == pytest.approx(flat_loss, rel=tolerance, abs=tolerance)
    for a, b in zip(shaped_grad, flat_grad, strict=True):
        np.testing.assert_allclose(a, b, atol=tolerance, rtol=tolerance)
    for _ in range(3):
        shaped_trainer.step()
        flat_trainer.step()
    np.testing.assert_allclose(shaped_trainer.model.predict(points), flat_trainer.model.predict(points),
                               atol=tolerance, rtol=tolerance)
    assert shaped_trainer.model.coefficients["gain"] == pytest.approx(flat_trainer.model.coefficients["gain"],
                                                                     abs=tolerance)


def test_tensor_entry_and_coordinate_derivative_have_the_correct_values_and_gradients():
    u, v, x = field(), field(1), coordinate(0)
    points = np.linspace(.11, .93, 11)[:, None]
    shape = _multiply("time-scaling", _matrix(), x*x)
    assert shape.shape == (2, 2)
    assert shape.evaluate(_model(), points).shape == (len(points), 2, 2)
    scalar = (u*v*x*x).d(0, 0) + ((u-2*v)*x*x).d(0)
    derivative = shape.d(0, 0)[0, 0] + shape[-1, -1].d(0)
    want, = residual_values(_model(), points, scalar)
    got, = residual_values(_model(), points, derivative)
    np.testing.assert_allclose(got, want, atol=1e-13, rtol=1e-13)
    for a, b in zip(Trainer(_model(), [Term(points, derivative)]).loss_and_gradient()[1],
                    Trainer(_model(), [Term(points, scalar)]).loss_and_gradient()[1], strict=True):
        np.testing.assert_allclose(a, b, atol=1e-13, rtol=1e-13)
    with pytest.raises(IndexError, match="scalar entry"):
        shape[0]


def test_readout_and_posterior_use_per_point_normalization():
    points = np.linspace(.11, .93, 10)[:, None]
    u, v, x = field(), field(1), coordinate(0)
    flat = (u-1-x, v+x, u.d(0)-1, v.d(0)+1)
    packed = tensor([flat[:2], flat[2:]])
    scaled = _multiply("linear-tensor-readout", packed, 1.)
    weights = np.arange(1., 11.)
    a, b = (Trainer(_model(), [Term(points, eqs, sample_weights=weights)], optimizer="readout") for eqs in (scaled, flat))
    a.fit(5)
    b.fit(5)
    np.testing.assert_allclose(a.model.predict(points), b.model.predict(points), atol=2e-12, rtol=2e-12)
    np.testing.assert_allclose(a.model.predict(points), np.column_stack((1+points[:, 0], -points[:, 0])), atol=2e-6)

    start = [Trainer(_model(), [Term(points, eqs)]) for eqs in (scaled, flat)]
    draws = [sample_posterior(trainer, noise={"residual": .4}, warmup=4, draws=5, leapfrog_steps=3, seed=31)
             for trainer in start]
    np.testing.assert_allclose(draws[0].predict(points), draws[1].predict(points), atol=2e-12, rtol=2e-12)


def test_public_matrix_residual_resume_preserves_named_callback(tmp_path):
    def problem(name):
        def equations(symbols):
            u, v, x = (symbols[key] for key in ("u", "v", "x"))
            matrix = tensor([[u-1-x, v+x], [u.d(0)-1, v.d(0)+1]])
            return _multiply(name, matrix, .5+x)

        return solver_1d((0, 1), equations, fields=("u", "v"), train_generator="halton",
                         reference=("1+x", "-x"), training={"hidden": [], "interior": 15, "validation": 8,
                                                           "seed": 9, "lr": .02})

    solver = problem("matrix-residual-v1")
    first = solver.fit(9)
    saved = tmp_path / "matrix.npz"
    first.save(saved)
    resumed = solver.fit(21, resume=saved)
    direct = solver.fit(30)
    np.testing.assert_array_equal(resumed([[.17], [.63]]), direct([[.17], [.63]]))
    assert len(resumed.report["validation"]["interior_rms"]) == 4
    with pytest.raises(ValueError, match="objective differs"):
        problem("matrix-residual-v2").fit(21, resume=saved)


def test_tensor_callback_reports_malformed_outputs_and_missing_rules():
    matrix = _matrix()
    points = [[.1], [.6]]
    no_rules = _multiply("no-rules", matrix, 1., derivative=False, pushforward=False)
    with pytest.raises(ValueError, match="no-rules.*derivative rule"):
        no_rules.d(0)
    with pytest.raises(ValueError, match="pushforward.*no-rules"):
        Trainer(_model(), [Term(points, no_rules)], optimizer="readout")

    bad_layout = tensor_operation("bad-layout", lambda xp, a: a[:, 0], lambda xp, args, value, bar: (),
                                  matrix, shape=(2, 2))
    with pytest.raises(ValueError, match="bad-layout.*array of shape"):
        bad_layout.evaluate(_model(), points)
    bad_adjoint = tensor_operation("bad-adjoint", lambda xp, a: a, lambda xp, args, value, bar: (),
                                   matrix, shape=(2, 2))
    with pytest.raises(ValueError, match="bad-adjoint.*one array per argument"):
        Trainer(_model(), [Term(points, bad_adjoint)]).loss_and_gradient()
    bad_rule = tensor_operation("bad-rule", lambda xp, a: a, lambda xp, args, value, bar: (bar,),
                                matrix, shape=(2, 2), derivative=lambda args, tangents: field())
    with pytest.raises(ValueError, match="bad-rule.*derivative.*shape"):
        bad_rule.d(0)
    with pytest.raises(ValueError, match="rectangular array"):
        tensor([[field(), 1], [2]])
    with pytest.raises(ValueError, match="positive integer"):
        tensor_operation("neg-shape", lambda xp, a: a, lambda xp, args, value, bar: (bar,),
                         matrix, shape=(-1, 2))
