"""Fit a reflecting diffusion from its drift, noise amplitude and initial density."""

import argparse
import json
import math

import numpy as np

from nexde import fokker_planck_solver


def run(device="cpu"):
    diffusivity = .12
    solver = fokker_planck_solver(
        {"x": (-1., 1.), "t": (0., 1.)},
        drift=0.,
        diffusion=math.sqrt(2 * diffusivity),
        initial="(1+0.35*cos(pi*x))/2",
        boundary_points=24,
        features=("cos(pi*x)", "t*cos(pi*x)", "t**2*cos(pi*x)", "t**3*cos(pi*x)"),
        train_generator="halton",
        training={"hidden": [], "interior": 192, "optimizer": "lbfgs", "steps": 100, "seed": 19},
    )
    fit = solver.fit(device=device)
    points = np.random.default_rng(7391).uniform((-1., 0.), (1., 1.), size=(317, 2))
    x, t = points.T
    exact = (1 + .35*np.exp(-diffusivity*np.pi**2*t)*np.cos(np.pi*x))/2
    predicted = fit.predict(points)[:, 0]
    relative_l2 = np.linalg.norm(predicted - exact)/np.linalg.norm(exact)
    x, w = np.polynomial.legendre.leggauss(24)
    t = np.linspace(.04, .96, 11)
    grid = np.column_stack((np.tile(x, len(t)), np.repeat(t, len(x))))
    mass = fit.predict(grid).reshape(len(t), len(x)) @ w
    mass_error = float(np.max(np.abs(mass - 1.)))
    flux = max(value for rms in fit.report["validation"]["condition_rms"].values() for value in rms)
    if relative_l2 >= .001 or mass_error >= .0001 or flux >= .0001 or np.min(predicted) <= 0.:
        raise RuntimeError(f"density verification missed its thresholds: {relative_l2=}, {mass_error=}, {flux=}")
    return {"device": fit.report["device"], "dtype": fit.report["dtype"], "density_relative_l2": float(relative_l2),
            "mass_max_error": mass_error, "flux_rms_max": float(flux),
            "final_training_loss": fit.report["final_training_loss"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    print(json.dumps(run(parser.parse_args().device), allow_nan=False))
