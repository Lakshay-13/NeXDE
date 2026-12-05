"""Learn a periodic screened Poisson solution operator on Cartesian grids."""

import argparse
import json

import numpy as np

from nexde import FourierData, fourier_operator_solver


def profiles(parameters, shape):
    x = np.linspace(0, 2*np.pi, shape[0], endpoint=False)[None, :, None]
    y = np.linspace(0, 2*np.pi, shape[1], endpoint=False)[None, None, :]
    a, b, phase_x, phase_y = np.asarray(parameters).T[:, :, None, None]
    x, y = x + phase_x, y + phase_y
    first = a*np.sin(x)*np.cos(y)
    second = b*np.cos(2*x)
    # The two spatial modes have distinct screened Poisson eigenvalues.
    return {"f": 3*first + 5*second}, {"u": first + second}, -a*np.cos(x)*np.sin(y)


def fit_screened_poisson(device):
    rng = np.random.default_rng(981)
    samples = rng.uniform([.4, -.2, 0., 0.], [.9, .2, 2*np.pi, 2*np.pi], size=(6, 4))
    train, observations, _ = profiles(samples, (32, 32))
    inputs, expected, mixed = profiles([[.73, .11, .8, 1.3], [.52, -.14, 2.4, .1]], (37, 39))
    solver = fourier_operator_solver(
        {"x": (0, 2*np.pi), "y": (0, 2*np.pi)}, ("f",), "u-D(u,x,x)-D(u,y,y)-f",
        periodic=True, positional_encoding=False, modes=(2, 2), width=6, layers=1,
        activation="identity", differentiation="decoder", decoder_width=6, equation_weight=.02,
        training={"device": device, "seed": 55, "lr": .012, "lr_schedule": [(1000, .003)],
                  "accuracy_target": .04, "stop_on_target": False},
    )
    fit = solver.fit(train, 1500, observations=observations, validation=FourierData(inputs, expected))
    assert fit.report["steps"] == 1500 and fit.report["validation"]["target_met"]
    partial = fit.model.derivatives(inputs, ((0, 1),))[(0, 1)][..., 0]
    error = float(np.linalg.norm(partial-mixed)/np.linalg.norm(mixed))
    assert error < .08, error
    return {**fit.report, "held_out_mixed_partial_l2": error}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print(json.dumps(fit_screened_poisson(args.device), allow_nan=False))
