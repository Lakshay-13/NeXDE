"""Fit a 2D Darcy solution operator on paired grids and a physics residual."""

import argparse
import json

import numpy as np

from nexde import FourierData, fourier_operator_solver


def profiles(parameters, shape, *, include_partials=False):
    x = np.linspace(0, 1, shape[0])[None, :, None]
    y = np.linspace(0, 1, shape[1])[None, None, :]
    a, b, c, kx, ky = np.array(parameters).T[:, :, None, None]
    hx, hy = x * (1 - x), y * (1 - y)
    dx, dy = 1 - 2 * x, 1 - 2 * y
    h = a + b * x + c * y
    conductivity = 1 + kx * x + ky * y
    pressure = hx * hy * h
    ux, uy = b * hx * hy + h * dx * hy, c * hx * hy + h * hx * dy
    uxx, uyy = 2 * (b * dx - h) * hy, 2 * (c * dy - h) * hx
    forcing = -conductivity * (uxx + uyy) - kx * ux - ky * uy
    fields = {"k": conductivity, "f": forcing}, {"u": pressure}
    if include_partials:
        uxy = b * hx * dy + c * dx * hy + h * dx * dy
        return (*fields, {(0,): ux, (1,): uy, (0, 0): uxx, (1, 1): uyy, (0, 1): uxy})
    return fields


def fit_darcy(*, device="cpu", devices=None, dtype=None, compile=None, steps=300, accuracy_target=.06,
              differentiation="grid", decoder_width=None):
    rng = np.random.default_rng(61830)
    amplitudes = rng.uniform([.4, -.25, -.25, -.2, -.2], [1.6, .25, .25, .2, .2], size=(8, 5))
    train, observations = profiles(amplitudes, (12, 12))
    holdout = [[1.13, -.12, .07, .1, -.13], [.72, .11, -.08, -.15, .08]]
    validation, expected, partials = profiles(holdout, (15, 16), include_partials=True)
    solver = fourier_operator_solver(
        {"x": (0, 1), "y": (0, 1)}, ("k", "f"),
        "-D(k*D(u,x),x) - D(k*D(u,y),y) - f",
        modes=(2, 2), width=8, layers=1, equation_weight=.02, observation_weight=100.,
        differentiation=differentiation, decoder_width=decoder_width,
        hard_constraints={"u": {"factor": "x*(1-x)*y*(1-y)"}},
        training={"lr": .006, "seed": 321, "device": device, "dtype": dtype, "compile": compile,
                  "accuracy_target": accuracy_target},
    )
    fit = solver.fit(train, steps, devices=devices, observations=observations, validation=FourierData(validation, expected))
    values = fit.predict(validation)[..., 0]
    assert np.all(values[:, [0, -1], :] == 0) and np.all(values[:, :, [0, -1]] == 0)
    assert fit.report["validation"]["target_met"] is True, fit.report
    if differentiation == "decoder":
        actual = fit.model.derivatives(validation, partials)
        errors = {",".join("xy"[i] for i in key):
                  float(np.linalg.norm(actual[key][..., 0] - exact) / np.linalg.norm(exact))
                  for key, exact in partials.items()}
        assert max(errors.values()) < .20, errors
        return {**fit.report, "independent_partial_relative_errors": errors}
    return fit.report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--devices", type=int, nargs="+", help="Local XLA device ordinals for one fit")
    parser.add_argument("--dtype", choices=("float32", "float64"))
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--differentiation", choices=("grid", "decoder"), default="grid")
    parser.add_argument("--decoder-width", type=int)
    args = parser.parse_args()
    report = fit_darcy(device=args.device, devices=args.devices, dtype=args.dtype, compile=args.compile, steps=args.steps,
                       differentiation=args.differentiation, decoder_width=args.decoder_width)
    print(json.dumps(report, allow_nan=False))
