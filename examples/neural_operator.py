"""Learn a rod solution operator from the values of the applied forcing at three sensors."""

import argparse
import json

import numpy as np

from nexde import operator_solver


def fit_neural_operator(*, device="cpu", dtype=None, compile=None):
    forcing = "(1-x)*(1-2*x)*f0 + 4*x*(1-x)*f1 + x*(2*x-1)*f2"
    solver = operator_solver(
        {"x": (0., 1.)}, {name: (-1.5, 1.5) for name in ("f0", "f1", "f2")},
        f"D(u,x,x) - ({forcing})", rank=4, branch_hidden=(), features=["x", "x**2"],
        hard_constraints={"u": {"factor": "x*(1-x)"}}, train_generator="halton",
        training={"hidden": [], "optimizer": "lbfgs", "interior": 384, "seed": 823},
    )
    fit = solver.fit(110, device=device, dtype=dtype, compile=compile)

    # Each row is a new forcing function observed at x = 0, .5, 1.
    profiles = np.array([[.41, -.26, .8], [-.75, .22, 1.1], [1.4, .7, -.32]])
    x = np.linspace(0., 1., 51)[:, None]
    predictions = fit.model.predict_grid(x, profiles)[..., 0]
    # Independently recover and integrate the forcing polynomials with u(0)=u(1)=0.
    coefficients = np.linalg.solve(np.vander([0., .5, 1.], 3, increasing=True), profiles.T)
    orders = np.arange(2, 5)
    expected = ((x**orders-x)/(orders*(orders-1)) @ coefficients).T
    errors = np.linalg.norm(predictions-expected, axis=1)/np.linalg.norm(expected, axis=1)
    assert np.array_equal(predictions[:, [0, -1]], np.zeros((len(profiles), 2)))
    assert np.all(errors < 8e-4), errors
    return {"device": fit.report["device"], "dtype": fit.report["dtype"], "forcing_samples": profiles.tolist(),
            "held_out_relative_l2": errors.tolist(), "final_loss": fit.report["final_training_loss"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float64"))
    args = parser.parse_args()
    print(json.dumps(fit_neural_operator(device=args.device, dtype=args.dtype), allow_nan=False))
