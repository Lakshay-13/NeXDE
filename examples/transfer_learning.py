"""Reuse a fitted network on a nearby ODE with a new initial condition."""

import argparse
import json

import numpy as np

from nexde import solver_1d


def run(device="cpu"):
    source = solver_1d((0, 1), "D(u,x)-1.5", reference="1+1.5*x",
                       hard_constraints={"u": {"lift": 1., "factor": "x"}},
                       training={"hidden": [], "optimizer": "lbfgs", "steps": 20})
    target = solver_1d((0, 1), "D(u,x)-1.53", reference="2+1.53*x",
                       hard_constraints={"u": {"lift": 2., "factor": "x"}},
                       training={"hidden": [], "optimizer": "adam", "lr": .002, "seed": 14})
    prefit = source.fit(device=device)
    transferred = target.fit(20, device=device, warm_start=prefit)
    fresh = target.fit(20, device=device)
    points = np.linspace(.04, .96, 83)[:, None]
    expected = 2 + 1.53*points

    def error(fit):
        return float(np.linalg.norm(fit.predict(points) - expected) / np.linalg.norm(expected))

    warm_error, fresh_error = error(transferred), error(fresh)
    if not (warm_error < .005 and warm_error < fresh_error and transferred.report["iterations"] == 20):
        raise RuntimeError(f"transfer missed the independent error check: {warm_error=}, {fresh_error=}")
    return {"device": transferred.report["device"], "dtype": transferred.report["dtype"],
            "warm_start_relative_l2": warm_error, "fresh_relative_l2": fresh_error,
            "warm_start_loss": transferred.report["final_training_loss"],
            "fresh_loss": fresh.report["final_training_loss"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    print(json.dumps(run(parser.parse_args().device), allow_nan=False))
