"""Fit an ODE with a sine-plus-cubic activation and check its analytic solution."""

import argparse
import json

import numpy as np

from nexde import example, solve


def run(device="cpu", *, compile=None):
    options = {} if compile is None else {"compile": compile}
    fit = solve(example("expression-activation"), device=device, **options)
    x = np.linspace(.01, .99, 101)[:, None]
    expected = np.sin(x) + .05*x**3
    relative = float(np.linalg.norm(fit(x) - expected) / np.linalg.norm(expected))
    if not fit.report["validation"]["target_met"] or relative > .0005:
        raise RuntimeError(f"{device} expression activation missed the field target by {relative:.3g}")
    return {"device": fit.report["device"], "dtype": fit.report["dtype"], "compile": fit.report["compile"],
            "loss": fit.report["final_training_loss"], "relative_l2": relative,
            "iterations": fit.report["iterations"], "activation": fit.model.activations}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args()
    print(json.dumps(run(args.device, compile=args.compile)))
