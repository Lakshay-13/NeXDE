"""Build and fit ODE, space–time, coupled, mixed-derivative and bundle problems."""

import argparse
import json

import numpy as np

from nexde import Condition, Observation, bundle_solver, sample_points, solver_1d, solver_2d, solver_nd


TRAINING = {"hidden": [], "optimizer": "lbfgs", "steps": 35, "accuracy_target": 5e-5}


def build_bundle():
    return bundle_solver({"t": (0, 1)}, {"initial": (1, 2), "rate": (0.5, 2)},
                         "D(u,t) - rate", hard_constraints={"u": {"lift": "initial", "factor": "t"}},
                         features="rate", reference="initial + rate*t", train_generator="halton",
                         validation_generator={"type": "grid", "shape": [9, 4, 4]}, training=TRAINING)


def run_examples(device="cpu"):
    ode = solver_1d((0, 1), "D(u,x)-2", conditions=[Condition.initial({"x": "low"}, "u-1")],
                    train_generator={"type": "gauss_legendre", "shape": 12}, reference="1+2*x", training=TRAINING)
    initial = Condition.initial({"t": "low"}, lambda s: s["u"] - s["x"], name="initial",
                                train_generator={"type": "grid", "shape": 11},
                                validation_generator={"type": "gauss_legendre", "shape": 9})
    spacetime = solver_2d((0, 1), (0, 1), "D(u,t)-1", axes=("x", "t"), conditions=[initial],
                          train_generator="halton", validation_generator={"type": "grid", "shape": [8, 8]},
                          reference="x+t", training=TRAINING)
    mixed = solver_nd({"x": (0, 1), "y": (0, 1), "z": (0, 1)},
                      ["D(u,x,y)-1", "D(u,z)-2"], features=["x*y", "z"],
                      conditions=[Condition.at_points([[0, 0, 0]], "u")],
                      reference="x*y+2*z", train_generator="latin", training=TRAINING)
    low_x = sample_points([(0, 1)], 48, generator="halton", seed=19).points
    fidelities = solver_1d((0, 1), ["D(high,x)-1", "D(high-low,x)-0.25"], fields=("low", "high"),
                           observations=[Observation(points=low_x, values={"low": (0.75*low_x[:, 0]).tolist()},
                                                     name="low-data"),
                                         Observation(points=[[.5]], values={"high": [.7]}, name="high-data")],
                           reference=["0.75*x", "x+0.2"], training=TRAINING)
    bundle = build_bundle()
    checks = (
        ("ode", ode, [[.2], [.6]], [[1.4], [2.2]], None),
        ("space_time", spacetime, [[.25, .5], [.4, .1]], [[.75], [.5]], None),
        ("mixed_3d", mixed, [[.4, .25, .5]], [[1.1]], None),
        ("multi_fidelity", fidelities, [[.3], [.6]], [[.225, .5], [.45, .8]], None),
        ("bundle", bundle, [[0], [.75]], [[1.25], [2.375]], {"initial": 1.25, "rate": 1.5}),
    )
    results = {}
    for name, solver, points, truth, fixed in checks:
        solution = solver.fit(device=device)
        evaluate = solution if fixed is None else solution.bind(**fixed)
        error = float(np.max(np.abs(evaluate(points) - truth)))
        if error > 1e-4 or not solution.report["validation"]["target_met"]:
            raise RuntimeError(f"{name} missed its independent check: {solution.report}")
        results[name] = {"max_absolute_error": error, "validation": solution.report["validation"],
                         "device": solution.report["device"]}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    print(json.dumps(run_examples(parser.parse_args().device), allow_nan=False))
