"""Fit an ODE with scheduled Adam rates and resume across a rate change."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from nexde import solver_1d


def run_example(device="cpu"):
    solver = solver_1d(
        (0, 1), "D(u,x)-2", reference="1+2*x",
        hard_constraints={"u": {"lift": 1, "factor": "x"}},
        train_generator="halton",
        training={"hidden": [], "interior": 24, "validation": 64, "seed": 21},
    )
    schedule = [(0, .05), (120, .02), (260, .005)]
    first = solver.fit(80, device=device, lr_schedule=schedule)
    with TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "scheduled.npz"
        first.save(checkpoint)
        fit = solver.fit(370, device=device, resume=checkpoint)
    points = np.random.default_rng(101).uniform(.03, .97, (64, 1))
    truth = 1 + 2*points
    relative_error = float(np.linalg.norm(fit(points) - truth) / np.linalg.norm(truth))
    if relative_error >= 1e-5 or fit.report["iterations"] != 450 or fit.report["next_lr"] != .005:
        raise RuntimeError(f"scheduled ODE failed its held-out or resume check, relative error {relative_error:.3g}")
    return {"heldout_relative_l2": relative_error, "report": fit.report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print(json.dumps(run_example(args.device), allow_nan=False))
