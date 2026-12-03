"""Solve a time-dependent equation with a spatial fractional Laplacian."""

import argparse
import json
import math

import numpy as np

from nexde import Box, HardConstraint, MLP, Term, Trainer, coordinate, field, fractional_laplacian, residual_values


def fractional_equation(points):
    t, x, u = coordinate(0), coordinate(1), field()
    alpha = 1.5
    envelope = (1 - x*x)**(alpha/2)
    coefficient = 2**alpha * math.gamma(1 + alpha/2) * math.gamma((1 + alpha)/2) / math.sqrt(math.pi)
    grid = fractional_laplacian(points, Box([[-1, 1]]), order=alpha, spatial_axes=(1,), resolution=160)
    forcing = envelope + (1 + t)*coefficient
    equation = grid.local(u.d(0) - forcing) + grid.integral(u)
    # This transform imposes both u(0, x) and the zero spatial boundary.
    constraint = HardConstraint(0, envelope, t*envelope)
    return grid, equation, constraint


def fit_fractional_time(device="cpu", dtype=None, compile=None):
    t, x = np.meshgrid(np.linspace(.05, .93, 4), np.linspace(-.66, .66, 9), indexing="ij")
    cloud = np.column_stack((t.ravel(), x.ravel()))
    grid, equation, constraint = fractional_equation(cloud)
    model = MLP((2, 1), seed=10219, device=device, dtype=dtype, hard_constraints=(constraint,))
    Trainer(model, [Term(grid.points, equation)], optimizer="lbfgs", compile=compile).fit(24)

    points = np.random.default_rng(10223).uniform([.02, -.76], [.97, .76], (37, 2))
    exact = (1 + points[:, 0]) * (1 - points[:, 1]**2)**.75
    actual = model.predict(points)[:, 0]
    error = float(np.linalg.norm(actual - exact) / np.linalg.norm(exact))
    validation, residual, _ = fractional_equation(points)
    values, = residual_values(model, validation.points, residual)
    initial = np.column_stack((np.zeros(len(points)), points[:, 1]))
    initial_error = float(np.max(np.abs(model.predict(initial)[:, 0] - (1 - initial[:, 1]**2)**.75)))
    return {"device": model.backend.device, "dtype": model.backend.dtype_name, "field_relative_l2": error,
            "initial_max_absolute": initial_error, "residual_rms": float(np.sqrt(np.mean(values**2)))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype")
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args()
    report = fit_fractional_time(args.device, args.dtype, args.compile)
    assert report["field_relative_l2"] < .015 and report["initial_max_absolute"] < 2e-7
    print(json.dumps(report, allow_nan=False))
