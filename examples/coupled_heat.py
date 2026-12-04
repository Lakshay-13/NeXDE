"""Fit a coupled heat system with one two-output neural field."""

import argparse
import json

import numpy as np

from nexde import Condition, solver_2d


def build_solver():
    """Set both PDEs, a common initial slice, and exact boundary values."""
    return solver_2d(
        (0, 1), (0, 1), axes=("x", "t"), fields=("u", "v"),
        equations=[
            "D(u,t) - D(u,x,x)/pi**2 - 0.5*(v-u)",
            "D(v,t) - D(v,x,x)/pi**2 - 0.5*(u-v)",
        ],
        conditions=[Condition.initial(
            {"t": "low"}, ["u - sin(pi*x)", "v"], name="initial",
            train_generator={"type": "grid", "shape": 31},
            validation_generator={"type": "gauss_legendre", "shape": 29},
        )],
        hard_constraints={name: {"factor": "x*(1-x)"} for name in ("u", "v")},
        train_generator="halton",
        validation_generator={"type": "grid", "shape": [27, 25]},
        reference=[
            "0.5*sin(pi*x)*(exp(-t)+exp(-2*t))",
            "0.5*sin(pi*x)*(exp(-t)-exp(-2*t))",
        ],
        training={"hidden": [20, 20], "interior": 256, "optimizer": "lbfgs",
                  "steps": 200, "seed": 21, "accuracy_target": 0.02},
    )


def independent_error(solution):
    """Check both fields at off-grid points using the sum and difference modes."""
    rng = np.random.default_rng(9569)
    points = rng.uniform(0.01, 0.99, (193, 2))
    x, t = points.T
    total = np.sin(np.pi*x)*np.exp(-t)
    difference = np.sin(np.pi*x)*np.exp(-2*t)
    expected = np.column_stack((total + difference, total - difference)) / 2
    return np.linalg.norm(solution(points) - expected, axis=0) / np.linalg.norm(expected, axis=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--devices", nargs="+", type=int, help="share one compiled XLA fit across local ordinals")
    args = parser.parse_args()
    fit = build_solver().fit(device=args.device, devices=args.devices)
    errors = independent_error(fit)
    if not fit.report["validation"]["target_met"] or np.any(errors > 0.025):
        raise SystemExit(f"Coupled heat did not meet its accuracy targets: {errors.tolist()}")
    print(json.dumps({"heldout_relative_l2": dict(zip(("u", "v"), errors)),
                      "report": fit.report}, allow_nan=False))
