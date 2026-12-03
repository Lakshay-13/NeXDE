"""Solve a coupled wave system with separate first-derivative fields."""

import argparse
import json

import numpy as np

from nexde import example, solver_2d


def build_solver():
    problem = example("first-order-wave")
    problem.pop("version")
    coordinates = problem.pop("coordinates")
    return solver_2d(coordinates["x"], coordinates["t"], axes=("x", "t"), **problem)


def exact_fields(points):
    x, t = np.asarray(points).T
    amplitude = 1 + t + t*t/2
    phase = np.pi*x
    sine, cosine = np.sin(phase), np.cos(phase)
    return np.column_stack((
        amplitude*sine, amplitude*cosine, 1 + np.pi**2*amplitude,
        np.pi*amplitude*cosine, (1+t)*sine, -np.pi*amplitude*sine, (1+t)*cosine,
    ))


def run_example(device="cpu"):
    fit = build_solver().fit(device=device)
    points = np.random.default_rng(7927).uniform(.01, .99, (127, 2))
    truth = exact_fields(points)
    values = fit(points)
    errors = np.linalg.norm(values - truth, axis=0) / np.linalg.norm(truth, axis=0)
    derivatives = fit.model.derivatives(points, ((0, 0), (1, 1)))
    phase = np.pi * points[:, 0]
    forcing = values[:, 2:3] * np.column_stack((np.sin(phase), np.cos(phase)))
    balance = derivatives[1, 1][:, :2] - derivatives[0, 0][:, :2] - forcing
    equation_error = np.linalg.norm(balance, axis=0) / np.linalg.norm(forcing, axis=0)
    if not fit.report["validation"]["target_met"] or max(max(errors), max(equation_error)) > 1e-5:
        raise RuntimeError(f"wave system exceeded the held-out tolerance with field errors {errors.tolist()} "
                           f"and original equation errors {equation_error.tolist()}")
    return {"heldout_relative_l2": dict(zip(fit.report["fields"], errors)),
            "second_order_residual_relative_l2": dict(zip(("u", "v"), equation_error)), "report": fit.report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print(json.dumps(run_example(args.device), allow_nan=False))
