"""Fit a Poisson solution operator with learnable activation scales."""

import argparse
import json

import numpy as np

from nexde import operator_solver


def build_solver():
    return operator_solver(
        {"x": (0, 1)}, {"a": (.35, 1.5), "b": (-1.2, 1.2)},
        "D(u,x,x) + pi**2*a*b*sin(pi*x)",
        rank=4, branch_hidden=(10,), branches=(("a",), ("b",)),
        branch_activation="expr:z + 0.01*z**3",
        trunk_adaptive_activation="layerwise", branch_adaptive_activation="shared",
        hard_constraints={"u": {"factor": "x*(1-x)"}},
        reference="a*b*sin(pi*x)", train_generator="halton",
        training={"hidden": [14, 14], "interior": 384, "seed": 187,
                  "lr": .006, "lr_schedule": [[1200, .0015], [1400, .0003]],
                  "steps": 1500, "accuracy_target": .02},
    )


def fit_operator(*, device="cpu", dtype=None):
    fit = build_solver().fit(device=device, dtype=dtype)
    # These profiles and coordinate rows are independent of the collocation cloud.
    profiles = np.array([[.42, -.81], [1.18, .44], [.76, 1.03], [1.37, -.53]])
    x = np.linspace(0, 1, 101)[:, None]
    expected = (profiles[:, :1] * profiles[:, 1:]) * np.sin(np.pi*x.T)
    decoded = fit.model.predict_grid(x, profiles)[..., 0]
    errors = np.linalg.norm(decoded-expected, axis=1)/np.linalg.norm(expected, axis=1)
    scales = fit.report["operator"]["activation_scales"]
    assert np.array_equal(decoded[:, [0, -1]], np.zeros((len(profiles), 2)))
    assert np.all(errors < .02), errors
    assert fit.report["validation"]["target_met"]
    assert fit.report["iterations"] == 1500
    for group in (scales["trunk"], *scales["branches"]):
        assert max(abs(scale - 1) for scale in group) > .005, scales
    return {"device": fit.report["device"], "dtype": fit.report["dtype"], "iterations": fit.report["iterations"],
            "heldout_relative_l2": errors.tolist(), "final_training_loss": fit.report["final_training_loss"],
            "activation_scales": scales}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float64"))
    args = parser.parse_args()
    print(json.dumps(fit_operator(device=args.device, dtype=args.dtype), allow_nan=False))
