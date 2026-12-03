"""Solve a periodic two-field system with sine and GELU hidden layers."""

import argparse
import json

import numpy as np

from nexde import AdaptiveActivation, cos, sin, solver_2d


def build_solver(adaptive_activation: AdaptiveActivation | None = None):
    def equations(variables):
        x, y, u, v = (variables[name] for name in ("x", "y", "u", "v"))
        return (
            -u.d(0, 0) - u.d(1, 1) + .5*u.d(0, 1) + .25*v - 1.5*sin(x+y) - .125*cos(x-y),
            -v.d(0, 0) - v.d(1, 1) - .5*v.d(0, 1) + .25*u - .75*cos(x-y) - .25*sin(x+y),
        )

    return solver_2d(
        (-np.pi, np.pi), (-np.pi, np.pi), equations, fields=("u", "v"),
        features=lambda vars: (sin(vars["x"]), cos(vars["x"]), sin(vars["y"]), cos(vars["y"])),
        reference=lambda vars: (sin(vars["x"] + vars["y"]), .5*cos(vars["x"] - vars["y"])),
        activation=("sin", "gelu"),
        adaptive_activation=adaptive_activation,
        training={"hidden": (20, 20), "steps": 200, "interior": 144, "validation": 169,
                  "record_every": 50, "seed": 16, "optimizer": "lbfgs", "accuracy_target": .03},
    )


def independent_errors(solution):
    x, y = np.meshgrid(np.linspace(-2.9, 2.9, 19), np.linspace(-2.8, 2.8, 17), indexing="ij")
    points = np.column_stack((x.ravel(), y.ravel()))
    exact = np.column_stack((np.sin(x+y).ravel(), .5*np.cos(x-y).ravel()))
    return np.linalg.norm(solution(points) - exact, axis=0) / np.linalg.norm(exact, axis=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--adaptive-activation", choices=("shared", "layerwise"))
    args = parser.parse_args()
    solution = build_solver(adaptive_activation=args.adaptive_activation).fit(device=args.device)
    result = {"device": solution.report["device"], "dtype": solution.report["dtype"],
              "activation": solution.report["activation"], "steps": solution.report["iterations"],
              "relative_l2_by_field": independent_errors(solution).tolist(),
              "final_training_loss": solution.report["final_training_loss"]}
    if args.adaptive_activation is not None:
        result["adaptive_activation"] = solution.report["adaptive_activation"]
        result["activation_scales"] = solution.report["activation_scales"]
    print(json.dumps(result, indent=2))
