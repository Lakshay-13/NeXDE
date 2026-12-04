"""Check the projected loss and tanh jet transpose against JAX autodiff."""

import json

import numpy as np

from compare_nexde import HERE
from matched_adapters import PublicFit
from nexde import jets
from nexde.backend import Backend
from projection import bind_projection, projected_loss_and_gradient, transposed_tanh
from target_cases import target_case


def check_projection(spec, dtype):
    case = target_case(spec, 146197, "cuda")
    arm = PublicFit(case, "cpu", "pinnfit-xla", dtype)
    group, = arm.trainer.groups
    backend = arm.backend
    with backend.scope():
        projection = bind_projection(group, backend)
        if projection is None:
            raise RuntimeError(f"{spec['name']} did not bind its established fixed residual")
        state = arm.model.parameters
        loss, gradient = backend.jax.jit(
            lambda values: projected_loss_and_gradient(group, values, projection))(state)
        expected, reference = backend.jax.jit(backend.jax.value_and_grad(group.loss))(state)
    tolerance = 1e-5 if dtype == "float32" else 5e-13
    np.testing.assert_allclose(loss, expected, rtol=tolerance, atol=tolerance * 1e-2)
    differences, expected_norm = [], []
    for value, target in zip(gradient, reference, strict=True):
        assert value.dtype == target.dtype
        differences.append(np.asarray(value - target).ravel())
        expected_norm.append(np.asarray(target).ravel())
    relative_error = np.linalg.norm(np.concatenate(differences)) / np.linalg.norm(np.concatenate(expected_norm))
    assert relative_error < tolerance, (spec["name"], dtype, relative_error)
    print(spec["name"], dtype, "projection relative gradient error", f"{relative_error:.3g}")


def check_transpose(dtype):
    backend = Backend("cpu-xla", dtype)
    xp, jax = backend.xp, backend.jax
    rng = np.random.default_rng(43)
    with backend.scope():
        for order in (3, 4):
            plan = jets.JetPlan.from_derivatives(((0,) * order,), 1)
            stack = backend.array(rng.normal(0, .5, (order + 1, 11, 7)))
            adjoint = backend.array(rng.normal(0, .5, stack.shape))
            _, activation = jets.hidden(stack, plan, xp)
            np.testing.assert_allclose(
                transposed_tanh(activation, adjoint, plan.keys, xp),
                jax.vjp(lambda value: jets.hidden(value, plan, xp)[0], stack)[1](adjoint)[0],
                rtol=3e-5 if dtype == "float32" else 1e-12,
                atol=3e-6 if dtype == "float32" else 1e-13)
            print(dtype, "tanh transpose order", order)


def main():
    specs = {row["name"]: row for row in json.loads((HERE / "target_suite.json").read_text())["cases"]}
    for dtype in ("float32", "float64"):
        for case in ("clamped-beam", "caputo", "condition-bundle"):
            check_projection(specs[case], dtype)
        check_transpose(dtype)


if __name__ == "__main__":
    main()
