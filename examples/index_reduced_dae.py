"""Fit a point moving on a unit circle from its index-three DAE."""

import argparse
import json

import numpy as np

from nexde import GaussLegendre, dae_solver


def build_solver():
    return dae_solver(
        (0, 0.8),
        rates={"x": "vx", "y": "vy", "vx": "-lam*x", "vy": "-lam*y"},
        constraints="x*x+y*y-1",
        algebraic=("lam",),
        initial={"x": 1, "y": 0, "vx": 0, "vy": 1},
        reference=("cos(t)", "sin(t)", "-sin(t)", "cos(t)", "1"),
        train_generator=GaussLegendre(64),
        training={"hidden": [16, 16], "optimizer": "lbfgs", "steps": 400,
                  "validation": 97, "seed": 1021, "accuracy_target": .001},
    )


def independent_error(solution):
    t = np.random.default_rng(43209).uniform(.002, .798, 107)
    expected = np.column_stack((np.cos(t), np.sin(t), -np.sin(t), np.cos(t), np.ones_like(t)))
    errors = np.max(np.abs(solution(t[:, None]) - expected), axis=0)
    return dict(zip(solution.report["fields"], map(float, errors)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    solution = build_solver().fit(device=parser.parse_args().device)
    errors = independent_error(solution)
    if max(errors.values()) > .002 or not solution.report["validation"]["target_met"]:
        raise SystemExit(f"Index-three DAE exceeded the error bound {errors}")
    print(json.dumps({"held_out_max_absolute_error": errors, "report": solution.report}, allow_nan=False))
