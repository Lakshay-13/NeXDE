"""Fit a forced heat equation on an expanding interval with physical volume weights."""

import argparse
import json

import numpy as np

from nexde import example, solve


def run(device="cpu"):
    fit = solve(example("moving-quadrature"), device=device)
    time = np.linspace(.05, .95, 101)
    left, right = .2*time, 1 + .7*time
    x = left + (.3 + .3*time)*(right - left)
    truth = (x - left)*(right - x)
    error = np.linalg.norm(fit.predict(np.column_stack((time, x)))[:, 0] - truth) / np.linalg.norm(truth)
    boundaries = np.concatenate((np.column_stack((time, left)), np.column_stack((time, right))))
    boundary_error = float(np.max(np.abs(fit.predict(boundaries))))
    report = fit.report
    if not report["validation"]["target_met"] or error > 2e-4 or boundary_error > 3e-7:
        raise RuntimeError(f"moving heat field check failed with {error=}, {boundary_error=}")
    return {"device": report["device"], "dtype": report["dtype"], "relative_l2": float(error),
            "boundary_error": boundary_error, "loss": report["final_training_loss"],
            "last_refresh": report["adaptation"]["quadrature"]["last_refresh"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    print(json.dumps(run(parser.parse_args().device), allow_nan=False))
