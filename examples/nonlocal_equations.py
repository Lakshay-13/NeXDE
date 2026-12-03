"""Fit manufactured weak, integral, and fractional problems using the Python API."""

import argparse
import json
import math

import numpy as np

from nexde import (Box, Ellipsoid, HardConstraint, MLP, Term, Trainer, caputo,
                     coefficient, coordinate, exp, field, fractional_laplacian,
                     linear, residual_values, volterra)


def fit_examples(device: str = "cpu", dtype: str | None = None, compile: bool | None = None,
                 *, optimizer: str = "lbfgs") -> dict[str, float]:
    x, u = coordinate(0), field()
    validation = np.linspace(.03, .98, 31)[:, None]
    training = np.linspace(.02, .94, 18)[:, None]
    errors = {}

    def fit(name, term, reference, factor=None, points=validation):
        constraints = () if factor is None else (HardConstraint(0, 0, factor),)
        network = MLP((1, 1), device=device, dtype=dtype, hard_constraints=constraints)
        Trainer(network, [term], optimizer=optimizer, compile=compile).fit(24)
        errors[name] = float(np.linalg.norm(network.predict(points) - reference) / np.linalg.norm(reference))

    nodes, weights = np.polynomial.legendre.leggauss(12)
    nodes, weights = (nodes+1)/2, weights/2
    tests = nodes*(1-nodes)
    weak = linear(u.d(0), (1-2*nodes)*weights) - 2 * np.dot(tests, weights)
    weak = (weak, linear(u.d(0), (2*nodes-3*nodes*nodes)*weights) - 2*np.dot(tests*nodes, weights))
    fit("weak_poisson", Term(nodes[:, None], weak), validation*(1-validation), x*(1-x))

    grid = volterra(training, axis=0, lower=0)
    integral = grid.local(u.d(0)) + grid.integral(u) - 1 - .5*grid.local(x)**2
    fit("volterra", Term(grid.points, integral), validation)

    grid = caputo(training, axis=0, order=.5, lower=0)
    fractional = grid.integral(u) - (2/math.gamma(2.5))*grid.local(x)**1.5
    fit("caputo", Term(grid.points, fractional), validation**2, x*x)

    alpha = 1.5
    alpha_rhs = 2**alpha * math.gamma(1+alpha/2) * math.gamma((1+alpha)/2) / math.sqrt(math.pi)
    grid = fractional_laplacian(np.linspace(-.6, .6, 16)[:, None], Box([[-1, 1]]), order=alpha, resolution=160)
    points = np.linspace(-.8, .8, 31)[:, None]
    fit("fractional_laplacian", Term(grid.points, grid.integral(u)-alpha_rhs),
        (1-points**2)**(alpha/2), (1-x*x)**(alpha/2), points)
    return errors


def fit_inverse_order(device: str = "cpu", dtype: str | None = None, compile: bool | None = None,
                      *, reduction: str = "centered", optimizer: str = "lbfgs") -> dict[str, float]:
    """Recover the order of a spatial fractional equation from field observations."""
    x, y, u = coordinate(0), coordinate(1), field()
    alpha = 1 + 1/(1 + exp(-coefficient("raw_order")))
    disk = Ellipsoid([0., 0.], [1., 1.])
    envelope = (1-x*x-y*y)**1.75
    # The exact forcing for (1-|x|²)^1.75 on the disk at alpha=1.5.
    scale = 2**1.5 * math.gamma(1.75) * math.gamma(2.75)
    forcing = scale * (1 - 1.75*(x*x+y*y))

    def equation(points):
        grid = fractional_laplacian(points, disk, order=alpha, resolution=192, directions=8, reduction=reduction)
        return grid.points, grid.integral(u) - grid.local(forcing)

    training = np.random.default_rng(219).uniform(-.4, .4, (13, 2))
    held_out = np.random.default_rng(460).uniform(-.45, .45, (19, 2))
    observations = np.array([[0., 0.], [.3, -.1], [-.1, .3]])
    observed_u = (1-np.square(observations).sum(axis=1))**1.75
    network = MLP((2, 1), device=device, dtype=dtype, parameters=(np.zeros((2, 1)), [.8]),
                  coefficients={"raw_order": -.5}, hard_constraints=(HardConstraint(0, 0, envelope),))
    trainer = Trainer(network, [Term(*equation(training)), Term(observations, u-observed_u, weight=10)],
                      optimizer=optimizer, compile=compile)
    trainer.fit(25)
    recovered = 1 + 1/(1 + math.exp(-network.coefficients["raw_order"]))
    reference = (1-np.square(held_out).sum(axis=1))**1.75
    error = network.predict(held_out)[:, 0] - reference
    residual, = residual_values(network, *equation(held_out))
    return {"order": recovered, "field_relative_l2": float(np.linalg.norm(error)/np.linalg.norm(reference)),
            "residual_rms": float(np.linalg.norm(residual)/math.sqrt(len(residual)))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--optimizer", choices=("lbfgs", "readout"), default="lbfgs")
    args = parser.parse_args()
    options = {"device": args.device, "optimizer": args.optimizer}
    print(json.dumps({**fit_examples(**options), "fractional_inverse": fit_inverse_order(**options)}, allow_nan=False))
