"""Compare the shared derivative plan with the existing grouped gradient."""

import json

import numpy as np

from compare_nexde import HERE
from matched_adapters import PublicFit
from shared_jets import make_shared_group
from target_cases import target_case


def main():
    manifest = json.loads((HERE / "target_suite.json").read_text())
    for spec in manifest["cases"]:
        case_name = spec["name"]
        if case_name not in ("inverse-diffusion", "poisson1d", "poisson2d-4096", "poisson2d-8192",
                             "heat1d-4096", "heat1d-8192"):
            continue
        case = target_case(spec, 146207, "cuda")
        arm = PublicFit(case, "cpu", "pinnfit-xla", "float32")
        trainer, backend = arm.trainer, arm.backend
        shared = make_shared_group(trainer, trainer.terms)
        if case_name in ("inverse-diffusion", "poisson1d"):
            assert shared is None
            print(case_name, "uses the existing route")
            continue
        assert shared is not None, case_name
        trainer._grouped_affines = True
        with backend.scope():
            state = arm.model.parameters
            loss, gradient = backend.jax.jit(shared.group.loss_and_gradient)(state)
            expected, reference = backend.jax.jit(trainer._loss_and_gradient)(state)
        np.testing.assert_allclose(loss, expected, rtol=1e-5)
        differences = np.concatenate([(np.asarray(a) - np.asarray(b)).ravel()
                                      for a, b in zip(gradient, reference, strict=True)])
        direction = np.concatenate([np.asarray(part).ravel() for part in reference])
        relative = np.linalg.norm(differences) / np.linalg.norm(direction)
        assert relative < 1e-5, (case_name, relative)
        print(case_name, shared.ordinary_rows, shared.combined_rows, f"{relative:.3g}")


if __name__ == "__main__":
    main()
