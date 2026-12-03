"""Run a condition bundle, a spherical PDE, and inverse and coupled problems."""

import argparse
import json
import math

import numpy as np

from nexde import Condition, GaussLegendre, Loss, Solver, cos, example, operation, sin, solve


def coupled(device, dtype, compile):
    options = {"device": device, "dtype": dtype, "compile": compile}
    shared = {"coordinates": {"t": (0., 1.)}, "fields": ("y", "z"),
              "training": {"interior": 24, "validation": 83, "hidden": [], "optimizer": "lbfgs",
                           "steps": 65, "accuracy_target": 3e-5}, "train_generator": GaussLegendre(24)}
    dae = Solver(**shared, equations=("D(y,t) + z", "z - y"), features=("exp(-t)", "t"),
                 conditions=[Condition.initial({"t": "low"}, "y - 1")], reference=("exp(-t)", "exp(-t)"))
    complex_ode = Solver(**shared, equations=lambda s: (s["y"].d(0) + s["z"], s["z"].d(0) - s["y"]),
                         features=("sin(t)", "cos(t)"), reference=lambda s: (cos(s["t"]), sin(s["t"])),
                         conditions=[Condition.initial({"t": "low"}, ("y - 1", "z"))])
    grid = np.linspace(.075, .975, 23)[:, None]
    return {"index1_dae": (dae.fit(**options), grid, np.repeat(np.exp(-grid), 2, axis=1)),
            "complex_ode": (complex_ode.fit(**options), grid, np.hstack((np.cos(grid), np.sin(grid))))}


def workflows(device: str = "cpu", dtype: str | None = None, compile: bool | None = None):
    options = {"device": device, "dtype": dtype, "compile": compile}
    reports = {}

    def verify(name, fit, actual, expected, *, check=3e-5, **details):
        validation = fit.report["validation"]
        error = float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))
        if not validation["target_met"] or error > check:
            raise AssertionError(f"{name} missed its independent accuracy target: {error:.4g}")
        reports[name] = {"device": fit.report["device"], "dtype": fit.report["dtype"],
                         "compiled": fit.report["compile"], "field_relative_l2": error, **details}

    bundle = solve(example("bundle"), **options)
    times = np.linspace(0., 1., 19)[:, None]
    families = ((.09, .7, 1.41), (.33, 1.16, .86), (.19, 1.03, 1.73))
    slices = [bundle.bind(start=shift, initial=a, rate=k)(times) for shift, a, k in families]
    expected = [a + k*((1 + shift)*times + .5*times**2) for shift, a, k in families]
    assert np.allclose([values[0, 0] for values in slices], [row[1] for row in families], atol=1e-7)
    verify("bundle", bundle, np.stack(slices), np.stack(expected), cases=len(families))

    spherical = solve(example("spherical"), **options)
    rng = np.random.default_rng(31081)
    points = rng.uniform([.42, .125, -math.pi], [1.18, math.pi-.125, math.pi], (69, 3))
    r, polar, phi = points.T
    xyz = np.column_stack((r*np.sin(polar)*np.cos(phi), r*np.sin(polar)*np.sin(phi), r*np.cos(polar)))
    truth = r*r + xyz @ np.array([1., -.5, .3])
    verify("spherical", spherical, spherical(points)[:, 0], truth)

    inverse = solve(example("inverse-field"), **options)
    x = np.linspace(.03, .97, 67)
    slope = inverse.report["coefficients"]["slope"]
    assert abs(slope - 2.) < 3e-5
    verify("inverse_field", inverse, inverse(x[:, None]), np.column_stack((x+x*x, 1+2*x)), coefficient=slope)

    for name, (fit, points, truth) in coupled(device, dtype, compile).items():
        verify(name, fit, fit(points), truth)

    def response(value):
        return operation("monotone cubic response", lambda xp, x: x + .5*x*x*x,
                         lambda xp, index, args, result: 1 + 1.5*args[0]*args[0], value)

    def quartic_loss(residual, xp):
        square = residual*residual
        return xp.mean(square*(1 + .05*square)), residual*(2 + .2*square)/len(residual)

    custom = Solver(coordinates={"x": (0., 1.)}, equations=lambda s: response(s["u"])-s["x"]-.5*s["x"]**3,
                    hard_constraints={"u": {"factor": "x"}}, reference="x",
                    training={"hidden": [], "interior": 48, "validation": 71, "steps": 35, "optimizer": "lbfgs",
                              "loss": Loss("quartic penalty", quartic_loss), "accuracy_target": 3e-5}).fit(**options)
    q = np.linspace(.025, .975, 39)[:, None]
    verify("custom_objective", custom, custom(q), q)
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype")
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args()
    print(json.dumps(workflows(args.device, args.dtype, args.compile), allow_nan=False))
