"""Fit an elliptic Poisson equation and a volume projection on an annulus."""

import argparse
import json

import numpy as np

from nexde import AdaptiveQuadrature, CSG, Ellipsoid, GaussLegendre, example, solve, solver_2d


def run(device="cpu"):
    poisson = solve(example("ellipsoid-poisson"), device=device)

    inner = .45
    shell = CSG(Ellipsoid([0., 0.], [1., 1.]), Ellipsoid([0., 0.], [inner, inner]), "difference")
    mean = (1 + inner**2 + inner**4) / 3
    variance = (1 - inner**10) / (5*(1 - inner**2)) - mean**2
    rule = GaussLegendre((6, 12))
    solver = solver_2d((-1., 1.), (-1., 1.), equations="u-.3*x-(x*x+y*y)**2",
                       geometry=shell, reference=f"{mean}+.3*x",
                       train_generator=rule, validation_generator=rule,
                       training={"hidden": [], "optimizer": "lbfgs", "adaptive_every": 5,
                                 "adaptive_quadrature": AdaptiveQuadrature(rtol=1e-5, max_points=1800),
                                 "accuracy_target": 3e-5, "seed": 481})
    projection = solver.fit(20, device=device)
    angles = np.linspace(0., 2*np.pi, 121, endpoint=False)
    points = .7*np.column_stack((np.cos(angles), np.sin(angles)))
    expected = mean + .3*points[:, 0]
    error = np.linalg.norm(projection.predict(points)[:, 0] - expected) / np.linalg.norm(expected)
    loss = projection.report["final_training_loss"]
    if not poisson.report["validation"]["target_met"] or error > 3e-5 or abs(loss/variance - 1) > 2e-5:
        raise RuntimeError(f"independent curved quadrature check failed with {error=}, {loss=}")
    return {"device": projection.report["device"], "dtype": projection.report["dtype"],
            "poisson_relative_l2": poisson.report["validation"]["relative_l2_error"],
            "annulus_relative_l2": float(error), "annulus_loss": loss, "analytic_annulus_loss": variance,
            "last_refresh": projection.report["adaptation"]["quadrature"]["last_refresh"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    print(json.dumps(run(parser.parse_args().device), allow_nan=False))
