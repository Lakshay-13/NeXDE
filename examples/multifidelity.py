"""Fit distinct coarse and fine measurements alongside a fine-scale ODE."""

import json

import numpy as np

from nexde import Condition, Grid, Halton, Observation, multifidelity_solver


def fit_multifidelity(*, device="cpu", dtype=None):
    coarse_points = np.array([[.1], [.25], [.5], [.75], [.9]])
    fine_points = np.array([[.2], [.6], [.8]])
    solver = multifidelity_solver(
        {"x": (0., 1.)}, equations="D(fine, x) - 1.2",
        levels=(("coarse",), ("fine",)), low_hidden=(), correction_hidden=((),),
        conditions=(Condition.initial({"x": "low"}, "fine - 0.2", points=1),),
        observations=(Observation(points=coarse_points, values={"coarse": .75*coarse_points[:, 0]}),
                      Observation(points=fine_points, values={"fine": .2+1.2*fine_points[:, 0]})),
        hard_constraints={"coarse": {"factor": "x"}},
        train_generator=Grid(48), validation_generator=Halton(),
        reference=("0.75*x", "0.2+1.2*x"),
        training={"optimizer": "lbfgs", "validation": 73, "accuracy_target": 1e-4},
    )
    fit = solver.fit(70, device=device, dtype=dtype)
    query = np.array([[.17], [.43], [.73], [.97]])
    expected = np.column_stack((.75*query[:, 0], .2+1.2*query[:, 0]))
    prediction = fit(query)
    error = np.max(np.abs(prediction-expected), axis=0)
    if not fit.report["validation"]["target_met"] or not np.all(error < 1e-4):
        raise RuntimeError(f"held-out coarse and fine errors {error} exceed tolerance")
    return {"device": fit.report["device"], "dtype": fit.report["dtype"], "fields": list(solver.problem.fields),
            "max_absolute_held_out_error": error.tolist(), "final_loss": fit.report["final_training_loss"]}


if __name__ == "__main__":
    print(json.dumps(fit_multifidelity(), sort_keys=True))
