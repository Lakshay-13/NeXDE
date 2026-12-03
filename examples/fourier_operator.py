"""Fit a 2D Darcy solution operator on paired grids and a physics residual."""

import argparse
import json

import numpy as np

from nexde import FourierData, fourier_operator_solver


def profiles(parameters, shape):
    x = np.linspace(0, 1, shape[0])[None, :, None]
    y = np.linspace(0, 1, shape[1])[None, None, :]
    a, b, c, kx, ky = np.array(parameters).T[:, :, None, None]
    hx, hy = x * (1 - x), y * (1 - y)
    dx, dy = 1 - 2 * x, 1 - 2 * y
    h = a + b * x + c * y
    conductivity = 1 + kx * x + ky * y
    pressure = hx * hy * h
    ux, uy = b * hx * hy + h * dx * hy, c * hx * hy + h * hx * dy
    laplacian = 2 * (b * dx - h) * hy + 2 * (c * dy - h) * hx
    forcing = -conductivity * laplacian - kx * ux - ky * uy
    return {"k": conductivity, "f": forcing}, {"u": pressure}


def fit_darcy(*, device="cpu", dtype=None, compile=None, steps=300, accuracy_target=.06):
    rng = np.random.default_rng(61830)
    amplitudes = rng.uniform([.4, -.25, -.25, -.2, -.2], [1.6, .25, .25, .2, .2], size=(8, 5))
    train, observations = profiles(amplitudes, (12, 12))
    holdout = [[1.13, -.12, .07, .1, -.13], [.72, .11, -.08, -.15, .08]]
    validation, expected = profiles(holdout, (15, 16))
    solver = fourier_operator_solver(
        {"x": (0, 1), "y": (0, 1)}, ("k", "f"),
        "-D(k*D(u,x),x) - D(k*D(u,y),y) - f",
        modes=(2, 2), width=8, layers=1, equation_weight=.02, observation_weight=100.,
        hard_constraints={"u": {"factor": "x*(1-x)*y*(1-y)"}},
        training={"lr": .006, "seed": 321, "device": device, "dtype": dtype, "compile": compile,
                  "accuracy_target": accuracy_target},
    )
    fit = solver.fit(train, steps, observations=observations, validation=FourierData(validation, expected))
    values = fit.predict(validation)[..., 0]
    assert np.all(values[:, [0, -1], :] == 0) and np.all(values[:, :, [0, -1]] == 0)
    assert fit.report["validation"]["target_met"] is True, fit.report
    return fit.report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float64"))
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--steps", type=int, default=300)
    args = parser.parse_args()
    print(json.dumps(fit_darcy(device=args.device, dtype=args.dtype, compile=args.compile, steps=args.steps),
                     allow_nan=False))
