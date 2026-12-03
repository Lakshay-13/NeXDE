"""Fit a positive, normalized time-dependent density with reflecting boundaries."""

import argparse
import json

import numpy as np

from nexde import Condition, coordinate, cos, exp, field, log, quadrature, residual_values, solver_2d


DIFFUSIVITY = .12
INITIAL_AMPLITUDE = .35


def _integration_cloud(times, nodes):
    x, weights = np.polynomial.legendre.leggauss(nodes)
    points = np.column_stack((np.tile(x, len(times)), np.repeat(times, len(x))))
    return points, weights


def run(device="cpu"):
    mass_times = np.linspace(0., 1., 11)
    mass_points, weights = _integration_cloud(mass_times, 16)
    mass_weights = np.broadcast_to(weights, (len(mass_times), len(weights))).copy()
    x, t = coordinate(0), coordinate(1)
    density = exp(field())
    equation = density.d(1) - DIFFUSIVITY*density.d(0, 0)
    conditions = [
        Condition.on_boundary(-DIFFUSIVITY*density.d(0), at={"x": endpoint}, points=40,
                              weight=5., name=f"reflecting-{endpoint}")
        for endpoint in ("low", "high")
    ]
    conditions.append(Condition.at_points(mass_points, quadrature(density, mass_weights) - 1.,
                                         weight=8., name="mass"))
    solver = solver_2d(
        (-1., 1.), (0., 1.), equation, axes=("x", "t"), fields=("log_density",),
        conditions=conditions, train_generator="halton",
        hard_constraints={"log_density": {"lift": log((1 + INITIAL_AMPLITUDE*cos(np.pi*x))/2), "factor": t}},
        training={"optimizer": "lbfgs", "hidden": [20, 20], "steps": 350, "interior": 384, "seed": 19},
    )
    fit = solver.fit(device=device)

    points = np.random.default_rng(13017).uniform((-1., 0.), (1., 1.), (137, 2))
    xs, ts = points.T
    reference = (1 + INITIAL_AMPLITUDE*np.exp(-DIFFUSIVITY*np.pi**2*ts)*np.cos(np.pi*xs))/2
    prediction = np.exp(fit.predict(points)[:, 0])
    relative = float(np.linalg.norm(prediction - reference)/np.linalg.norm(reference))
    held_times = np.linspace(.025, .975, 15)
    grid, independent_weights = _integration_cloud(held_times, 24)
    masses = np.exp(fit.predict(grid)).reshape(len(held_times), -1) @ independent_weights
    mass_error = float(np.max(np.abs(masses - 1.)))
    faces = np.column_stack((np.repeat([-1., 1.], len(held_times)), np.tile(held_times, 2)))
    flux, = residual_values(fit.model, faces, -DIFFUSIVITY*density.d(0))
    flux_error = float(np.max(np.abs(flux)))
    if relative >= .01 or mass_error >= .006 or flux_error >= .012:
        raise RuntimeError(f"density verification missed its thresholds: {relative=}, {mass_error=}, {flux_error=}")
    return {"device": fit.report["device"], "dtype": fit.report["dtype"], "density_relative_l2": relative,
            "mass_max_error": mass_error, "flux_max_error": flux_error,
            "independent_points": len(points), "final_training_loss": fit.report["final_training_loss"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    print(json.dumps(run(parser.parse_args().device), allow_nan=False))
