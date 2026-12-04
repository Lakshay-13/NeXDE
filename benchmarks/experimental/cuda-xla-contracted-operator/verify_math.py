"""Independently check the contracted mixed derivative chain rule and transpose."""

from contextlib import ExitStack
from dataclasses import replace
import json
from unittest.mock import patch

import numpy as np

from compare_nexde import HERE
from matched_adapters import ArrayAD, PublicFit
from nexde import Term, Trainer, field, jets
from operator_contraction import install_contraction
from target_cases import target_case


def gradient_error(observed, reference):
    a = np.concatenate([np.ravel(leaf) for leaf in observed]).astype("float64")
    b = np.concatenate([np.ravel(leaf) for leaf in reference]).astype("float64")
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-15))


def verify(case, dtype):
    updates = 57
    autodiff = ArrayAD(case, "cpu", "jax-jvp", dtype)
    reference = PublicFit(case, "cpu", "pinnfit-xla", dtype)
    base_loss, base_gradient = reference.initial()
    exact_loss, exact_gradient = autodiff.initial()
    marks = []
    with ExitStack() as stack:
        for namespace, names in ((jets, ("_coordinate_jet", "hidden", "hidden_pullback", "_add_coordinate_slopes")),
                                 (Trainer, ("_bind_terms", "_loss_and_gradient"))):
            for name in names:
                stack.enter_context(patch.object(namespace, name, getattr(namespace, name)))
        install_contraction(lambda old, new: marks.append((len(old.plan.keys), len(new.plan.keys))))
        candidate = PublicFit(case, "cpu", "pinnfit-xla", dtype)
        loss, gradient = candidate.initial()
        candidate.fit(updates, .003)
        assert candidate.completed_updates == updates
        fitted_loss, fitted_gradient = candidate.initial()
        native_loss = candidate.trainer.loss()
        with autodiff.backend.scope():
            autodiff.params = candidate.model._state()
        exact_fitted_loss, exact_fitted_gradient = autodiff.initial()
    assert len(marks) == 1 and marks[0][1] < marks[0][0], marks
    errors = [gradient_error(gradient, base_gradient), gradient_error(gradient, exact_gradient),
              gradient_error(fitted_gradient, exact_fitted_gradient)]
    tolerance = 4e-6 if dtype == "float32" else 3e-13
    np.testing.assert_allclose([loss, loss, fitted_loss, fitted_loss],
                               [base_loss, exact_loss, native_loss, exact_fitted_loss], rtol=tolerance, atol=0)
    assert max(errors) < tolerance, (dtype, errors)
    return dict(planes=marks[0], relative_gradient_errors=errors, accepted_updates=updates,
                common_loss_delta=abs(fitted_loss / native_loss - 1.))


def main():
    specs = json.loads((HERE / "target_suite.json").read_text())["cases"]
    names = ("poisson2d-4096", "heat1d-4096")
    cases = {spec["name"]: target_case(spec, 154019, "cuda") for spec in specs if spec["name"] in names}
    source = cases[names[0]]
    u = field()
    residual = .43 * u.d(0, 0) - .67 * u.d(0, 1) + .31 * u.d(1, 1) + .55 * u.d(1) + .18 * u + .3
    cases["mixed-with-drift"] = replace(source, terms=(Term(source.terms[0].points, residual, 2.2),
                                                       *source.terms[1:]))
    with patch("nexde.solver._cuda_xla_combines_affines", return_value=True):
        for name, case in cases.items():
            for dtype in ("float32", "float64"):
                print(name, dtype, json.dumps(verify(case, dtype), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
