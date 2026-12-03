"""Fit an affine solution with equation and boundary losses on different scales."""

import argparse
import json

import numpy as np

from nexde import Condition, solver_1d


def gradient_weight_example(device="cpu", dtype=None, weighting="gradient"):
    solver = solver_1d([0, 1], "5*(D(u,x)-2)", reference="1+2*x",
                       conditions=[Condition.on_boundary("u-1", at={"x": "low"}, name="left")],
                       training={"hidden": [], "optimizer": "adam", "lr": .025, "interior": 23,
                                 "validation": 29, "seed": 6407, "adaptive_every": 20,
                                 "adaptive_weights": weighting, "adaptive_sampling": False})
    fitted = solver.fit(500, device=device, dtype=dtype)
    points = np.linspace(.03, .98, 37)[:, None]
    expected = 1 + 2*points
    relative = np.linalg.norm(fitted(points) - expected) / np.linalg.norm(expected)
    assert relative < 5e-4
    return {"device": fitted.report["device"], "field_relative_l2": float(relative),
            "weighting": fitted.report["adaptation"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype")
    parser.add_argument("--weighting", choices=("gradient", "minimax"), default="gradient")
    args = parser.parse_args()
    print(json.dumps(gradient_weight_example(args.device, args.dtype, args.weighting), allow_nan=False))
