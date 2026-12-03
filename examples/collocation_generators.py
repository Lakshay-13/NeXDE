"""Solve Poisson on a square with an independent Chebyshev validation grid."""

import argparse
import json

import numpy as np

from nexde import Chebyshev, solver_2d


def fit(generator="hammersley", device="cpu"):
    u = "x*(1-x)*y*(1-y)"
    solver = solver_2d(
        (0, 1), (0, 1), "D(u,x,x) + D(u,y,y) + 2*(x*(1-x) + y*(1-y))",
        hard_constraints={"u": {"factor": u}},
        train_generator=generator,
        validation_generator=Chebyshev((11, 9)),
        reference=u,
        training={"hidden": [], "interior": 128, "steps": 30, "optimizer": "lbfgs",
                  "accuracy_target": 1e-4, "seed": 42},
    )
    solution = solver.fit(device=device)
    points = np.array([[.12, .27], [.34, .82], [.52, .61], [0., .35]])
    x, y = points.T
    error = float(np.max(np.abs(solution(points)[:, 0] - x*(1-x)*y*(1-y))))
    if not solution.report["validation"]["target_met"] or error > 1e-5:
        raise RuntimeError(f"analytic Poisson check failed with maximum error {error}")
    return {"generator": generator, "max_absolute_error": error, "report": solution.report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generator", choices=("halton", "hammersley", "sobol"), default="hammersley")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print(json.dumps(fit(args.generator, args.device), allow_nan=False))
