"""Fit a family of rod solutions from three samples of each forcing function."""

import argparse
import json

import numpy as np

from nexde import bundle_solver


def fit_sensor_bundle(device: str = "cpu", dtype: str | None = None) -> dict:
    # The columns f0, f1 and f2 hold forcing at x=0, x=.5 and x=1.
    forcing = "(1-x)*(1-2*x)*f0 + 4*x*(1-x)*f1 + x*(2*x-1)*f2"
    sampled_values = ("f0", "f1", "f2")
    solver = bundle_solver(
        {"x": (0., 1.)}, dict.fromkeys(sampled_values, (-1.5, 1.5)),
        f"D(u,x,x) - ({forcing})",
        hard_constraints={"u": {"factor": "x*(1-x)"}},
        features=[f"{sensor}*x**{degree}" for sensor in sampled_values for degree in range(3)],
        training={"hidden": [], "optimizer": "lbfgs", "interior": 384, "seed": 823},
    )
    solution = solver.fit(75, device=device, dtype=dtype)

    samples = ((.41, -.26, .8), (-.75, .22, 1.1), (1.4, .7, -.32))
    x = np.linspace(0., 1., 51)
    sensor_x = np.array([0., .5, 1.])
    powers = np.arange(1, 4)
    errors = []
    for forcing_values in samples:
        # Independently reconstruct and twice integrate the forcing polynomial.
        polynomial = np.linalg.solve(np.vander(sensor_x, 3, increasing=True), forcing_values)
        reference = ((x[:, None]**(powers + 1) - x[:, None]) / (powers*(powers + 1))) @ polynomial
        member = solution.bind(**dict(zip(sampled_values, forcing_values)))
        result = member(x[:, None])[:, 0]
        assert np.array_equal(result[[0, -1]], np.zeros(2))
        error = float(np.linalg.norm(result-reference) / np.linalg.norm(reference))
        assert error < 8e-4, (forcing_values, error)
        errors.append(error)
    return {"device": solution.report["device"], "dtype": solution.report["dtype"],
            "forcing_samples": samples, "held_out_relative_l2": errors,
            "final_loss": solution.report["final_training_loss"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float64"))
    arguments = parser.parse_args()
    print(json.dumps(fit_sensor_bundle(arguments.device, arguments.dtype), allow_nan=False))
