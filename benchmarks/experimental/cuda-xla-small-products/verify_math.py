"""Compare the fused CUDA products with the installed and autodiff gradients."""

import json
from unittest.mock import patch

import numpy as np

from compare_nexde import HERE
from matched_adapters import ArrayAD, PublicFit
from nexde import Trainer
from small_products import install_small_products
from target_cases import target_case


def relative_gradient(observed, reference):
    a = np.concatenate([x.ravel() for x in observed]).astype(np.float64)
    b = np.concatenate([x.ravel() for x in reference]).astype(np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def main():
    suite = json.loads((HERE / "target_suite.json").read_text())
    cases = [p for p in suite["cases"] if p["name"] in ("poisson2d-4096", "heat1d-4096")]
    with patch("nexde.solver._cuda_xla_combines_affines", return_value=True):
        for spec in cases:
            case = target_case(spec, 155009, "cuda")
            for dtype in ("float32", "float64"):
                conventional = PublicFit(case, "cpu", "pinnfit-xla", dtype)
                benchmark = ArrayAD(case, "cpu", "jax-jvp", dtype)
                base, grad = conventional.initial()
                expected, derivative = benchmark.initial()
                calls = []
                with patch.object(Trainer, "_loss_and_gradient", Trainer._loss_and_gradient):
                    install_small_products(lambda: calls.append(True))
                    candidate = PublicFit(case, "cpu", "pinnfit-xla", dtype)
                    loss, gradient = candidate.initial()
                    candidate.fit(63, .003)
                    final, final_gradient = candidate.initial()
                    with benchmark.backend.scope():
                        benchmark.params = candidate.model._state()
                    precise, precise_gradient = benchmark.initial()
                assert calls and candidate.completed_updates == 63
                tolerance = 4e-6 if dtype == "float32" else 3e-13
                np.testing.assert_allclose([loss, loss, final], [base, expected, precise], rtol=tolerance, atol=0)
                errors = [relative_gradient(gradient, grad), relative_gradient(gradient, derivative),
                          relative_gradient(final_gradient, precise_gradient)]
                assert max(errors) < tolerance, errors
                print(spec["name"], dtype, json.dumps(errors), flush=True)


if __name__ == "__main__":
    main()
