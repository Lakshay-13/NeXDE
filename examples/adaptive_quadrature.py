"""Check adaptive cubature against a Gaussian projection and a localized ODE."""

import argparse
import json
import math

import numpy as np

from nexde import AdaptiveQuadrature, GaussLegendre, example, solve, solver_1d


def _gaussian_moments(center, rate):
    scale = math.sqrt(rate)
    area = .5*math.sqrt(math.pi/rate)*(math.erf(scale*(1-center)) + math.erf(scale*center))
    moment = center*area + (math.exp(-rate*center**2) - math.exp(-rate*(1-center)**2))/(2*rate)
    return area, moment


def run(device="cpu"):
    projection = solve(example("cubature"), device=device)
    points = np.random.default_rng(2401).uniform(0., 1., size=(179, 2))
    a0, a1 = _gaussian_moments(.31, 150.)
    b0, b1 = _gaussian_moments(.68, 150.)
    mean = a0*b0
    slopes = 12.*(np.array([a1*b0, a0*b1]) - .5*mean)
    expected = mean + (points - .5) @ slopes
    error = float(np.linalg.norm(projection.predict(points)[:, 0] - expected)/np.linalg.norm(expected))
    refinement = projection.report["adaptation"]["quadrature"]["last_refresh"]["regions"]["residual"]

    bell = "exp(-70*(x-.61)**2)"
    ode = solver_1d((0., 1.), f"D(u,x)-{bell}*(1-140*x*(x-.61))",
                    features=bell, hard_constraints={"u": {"lift": 0., "factor": "x"}},
                    train_generator=GaussLegendre(5), reference=f"x*{bell}",
                    training={"optimizer": "lbfgs", "steps": 25, "hidden": [], "adaptive_every": 5,
                              "adaptive_quadrature": AdaptiveQuadrature(order=3, max_points=200),
                              "seed": 173, "accuracy_target": .002})
    fit = ode.fit(device=device)
    points = np.linspace(.03, .98, 211)[:, None]
    expected = points*np.exp(-70*np.square(points-.61))
    ode_error = float(np.linalg.norm(fit.predict(points) - expected)/np.linalg.norm(expected))

    area, moment = _gaussian_moments(.37, 850.)
    slope = 12*(moment - .5*area)
    narrow = solver_1d((0., 1.), "u-exp(-850*(x-.37)**2)",
                       reference=f"{area}+({slope})*(x-.5)", train_generator=GaussLegendre(5),
                       training={"optimizer": "lbfgs", "steps": 50, "hidden": [], "adaptive_every": 10,
                                 "adaptive_quadrature": AdaptiveQuadrature(max_points=300), "seed": 173})
    narrow_fit = narrow.fit(device=device)
    expected = area + slope*(points-.5)
    narrow_error = float(np.linalg.norm(narrow_fit.predict(points) - expected)/np.linalg.norm(expected))
    narrow_refinement = narrow_fit.report["adaptation"]["quadrature"]["last_refresh"]["regions"]["residual"]
    if error > .008 or not refinement["target_met"] or ode_error > .002 or narrow_error > .008:
        raise RuntimeError(f"adaptive quadrature verification failed with {error=}, {ode_error=}, {narrow_error=}")
    return {"device": fit.report["device"], "dtype": fit.report["dtype"], "projection_relative_l2": error,
            "ode_relative_l2": ode_error, "projection_loss": projection.report["final_training_loss"],
            "ode_loss": fit.report["final_training_loss"], "projection_quadrature": refinement,
            "narrow_relative_l2": narrow_error, "narrow_quadrature": narrow_refinement}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    print(json.dumps(run(parser.parse_args().device), allow_nan=False))
