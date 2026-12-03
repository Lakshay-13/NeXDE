"""Recover diffusivity from observations and a one-dimensional Poisson equation."""

import argparse
import json

import numpy as np

from nexde import solve


def build_problem():
    sensors = np.linspace(.04, .96, 65)
    return {
        "coordinates": {"x": [0, 1]},
        "coefficients": {"kappa": 1.25},
        "equations": "kappa * D(u,x,x) / pi**2 + 2*sin(pi*x)",
        "hard_constraints": {"u": {"factor": "x*(1-x)"}},
        "observations": [{"points": sensors[:, None].tolist(), "values": {"u": np.sin(np.pi*sensors).tolist()}}],
        "reference": "sin(pi*x)",
        "train_generator": "halton",
        "training": {"interior": 512, "hidden": [32, 32], "seed": 17},
    }


def run(device="cpu"):
    problem = build_problem()
    warm = solve(problem, device=device, steps=200)
    refinement = {**problem, "coefficients": warm.model.coefficients}
    result = solve(refinement, device=device, optimizer="readout", warm_start=warm, steps=20)
    x = np.linspace(.013, .987, 257)[:, None]
    truth = np.sin(np.pi*x)
    field_error = float(np.linalg.norm(result(x) - truth) / np.linalg.norm(truth))
    return {
        "device": result.report["device"], "dtype": result.report["dtype"],
        "coefficient": result.model.coefficients["kappa"],
        "coefficient_relative_error": abs(result.model.coefficients["kappa"] / 2 - 1),
        "independent_field_relative_l2": field_error,
        "starting_loss": warm.report["final_training_loss"],
        "refined_loss": result.report["final_training_loss"],
        "accepted_steps": result.report["readout"]["accepted_steps"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    print(json.dumps(run(parser.parse_args().device), indent=2, allow_nan=False))
