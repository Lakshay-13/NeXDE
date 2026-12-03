"""Stop an ODE fit after its independent field reaches a specified accuracy."""

import argparse
import json

import numpy as np

from nexde import solver_1d


def run_example(device="cpu"):
    ode = solver_1d(
        (0, 1),
        equations="D(u,x)-2",
        hard_constraints={"u": {"lift": 1, "factor": "x"}},
        reference="1+2*x",
        train_generator={"type": "gauss_legendre", "shape": 12},
        validation_generator={"type": "chebyshev", "shape": 24},
        training={"hidden": [], "optimizer": "readout", "accuracy_target": 1e-6, "record_every": 2},
    )
    fit = ode.fit(20, device=device, stop_on_target=True)
    points = np.array([[.13], [.41], [.76]])
    error = float(np.max(np.abs(fit(points) - (1 + 2*points))))
    if not fit.report["stopped_on_target"] or error > 1e-6:
        raise RuntimeError(f"the early fit did not reproduce the reference field (max error {error:g})")
    return {**fit.report, "max_absolute_error": error}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print(json.dumps(run_example(args.device), indent=2))
