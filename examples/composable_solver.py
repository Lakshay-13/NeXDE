"""Fit a transient inverse problem with explicit Python solver components."""

import json

import numpy as np

from nexde import Box, Condition, Grid, Observation, RandomSampler, Region, Solver, normal_derivative


def make_solver() -> Solver:
    def equation(symbols):
        return symbols["u"].d(1) - symbols["rate"]

    def initial_points(request):
        points = np.linspace(.05, .95, request.count)
        return np.column_stack((points, np.zeros_like(points)))

    observations = np.array([[.1, .2], [.3, .45], [.7, .8]])
    values = observations[:, 0] + 2*observations[:, 1]
    return Solver(
        coordinates={"x": (0., 1.), "t": (0., 1.)},
        equations=equation,
        coefficients={"rate": .5},
        conditions=[
            Condition.initial({"t": "low"}, lambda s: s["u"]-s["x"], name="initial",
                              train_generator=initial_points),
            Condition.on_boundary(lambda s: normal_derivative(s["u"]-s["x"], 2),
                                  at={"x": "high"}, name="right_flux"),
        ],
        regions=[Region(name="left", geometry=Box([[0., .5], [0., 1.]]),
                        equations=lambda s: s["u"].d(0)-1, points=20)],
        observations=[Observation(name="measurements", points=observations, values={"u": values})],
        train_generator=RandomSampler("latin"),
        validation_generator=Grid((8, 9)),
        reference=lambda s: s["x"] + 2*s["t"],
        training={"hidden": [], "interior": 40, "validation": 72, "optimizer": "lbfgs",
                  "steps": 30, "accuracy_target": 1e-6},
    )


if __name__ == "__main__":
    fits = make_solver().fit(repeats=3, workers=2, seeds=[19, 27, 41])
    print(json.dumps({"report": fits.report, "predictions": fits.predict([[.5, .4]]).tolist()},
                     allow_nan=False))
