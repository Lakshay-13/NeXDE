"""Recover drift and diffusion from means and variances of unlabeled trajectories."""

import argparse
import json
import math

import numpy as np

from nexde import sde_solver


DRIFT, DIFFUSION = .27, .18
FREQUENCY = np.pi/2


def reference_moments(times):
    wiener_variance = 2*np.square(np.sin(times*FREQUENCY)/FREQUENCY)
    return 1. + DRIFT*times, DIFFUSION**2*wiener_variance


def run(device="cpu"):
    measured_times = np.linspace(.08, .96, 12)
    measured_mean, measured_variance = reference_moments(measured_times)
    solver = sde_solver(
        (0., 1.), "mu", "exp(log_sigma)", initial=1., modes=1, noise_limit=4.,
        coefficients={"mu": .1, "log_sigma": math.log(.12)},
        moments=({"name": "unlabeled-moments", "times": measured_times, "mean": measured_mean,
                  "variance": measured_variance, "mean_weight": 8., "variance_weight": 200.},),
        # The factor t in the hard initial condition leaves a smooth even time dependence.
        features=("w0_0", "t**2*w0_0", "t**4*w0_0"), train_generator="halton",
        training={"optimizer": "lbfgs", "steps": 350, "hidden": [], "interior": 384, "seed": 71},
    )
    fit = solver.fit(device=device)
    coefficients = fit.report["coefficients"]
    mu, sigma = coefficients["mu"], math.exp(coefficients["log_sigma"])
    independent_times = np.linspace(.03, .985, 19)
    mean, variance = solver.moments(fit, independent_times, quadrature_order=7)
    targets = reference_moments(independent_times)
    errors = [float(np.linalg.norm(actual - expected)/np.linalg.norm(expected))
              for actual, expected in zip((mean[:, 0], variance[:, 0]), targets)]
    if abs(mu - DRIFT) >= .01 or abs(sigma - DIFFUSION) >= .015 or errors[0] >= .005 or errors[1] >= .06:
        raise RuntimeError(f"unlabeled moment verification missed its thresholds: {mu=}, {sigma=}, {errors=}")
    return {"device": fit.report["device"], "dtype": fit.report["dtype"], "drift": mu, "diffusion": sigma,
            "mean_relative_l2": errors[0], "variance_relative_l2": errors[1],
            "final_training_loss": fit.report["final_training_loss"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    print(json.dumps(run(parser.parse_args().device), allow_nan=False))
