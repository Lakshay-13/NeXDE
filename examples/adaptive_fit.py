"""Resume a residual-adaptive fit and check its field on independent points."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from nexde import Condition, RandomSampler, Solver


def adaptive_resume(device: str = "cpu", dtype: str | None = None, compile: bool | None = None):
    solver = Solver(coordinates={"x": [0., 1.]}, equations="D(u,x) - 1 - 2*x", reference="x+x*x",
                    hard_constraints={"u": {"factor": "x"}},
                    conditions=[Condition.on_boundary("u-2", at={"x": "high"}, name="right")],
                    train_generator=RandomSampler("latin"),
                    training={"hidden": [], "interior": 40, "validation": 53, "optimizer": "lbfgs",
                              "adaptive_every": 5, "adaptive_weights": True, "seed": 147,
                              "accuracy_target": 3e-5})
    options = {"device": device, "dtype": dtype, "compile": compile}
    uninterrupted = solver.fit(20, **options)
    with TemporaryDirectory(prefix="nexde-adaptive-example-") as directory:
        path = Path(directory)/"fit.npz"
        solver.fit(7, **options).save(path)
        resumed = solver.fit(13, resume=path, **options)
    points = np.linspace(.03, .97, 29)[:, None]
    predicted = resumed(points)
    expected = points + points*points
    err = float(np.linalg.norm(predicted-expected)/np.linalg.norm(expected))
    assert resumed.report["validation"]["target_met"] and err < 3e-5 and resumed.report["iterations"] == 20
    np.testing.assert_array_equal(predicted, uninterrupted(points))
    return {"device": resumed.report["device"], "iterations": resumed.report["iterations"],
            "field_relative_l2": err, "checkpoint_predictions_identical": True,
            "term_weights": resumed.report["adaptation"]["final_weights"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype")
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args()
    print(json.dumps(adaptive_resume(args.device, args.dtype, args.compile), allow_nan=False))
