"""Train one IVP family, transfer features to a new ODE, and check an error envelope."""

import json

import numpy as np

from nexde import Observation, bundle_solver, solver_1d


def family():
    return bundle_solver({"t": (0, 1)}, {"start": (0, .2), "a": (.2, 1.), "b": (-1., 1.), "rate": (1., 2.)},
                         "D(u,t,t)-rate", initial_at="start", initial={"u": "a"},
                         initial_derivatives={"u": "b"}, features=["rate"],
                         reference="a + b*(t-start) + rate*(t-start)**2/2",
                         training={"hidden": [], "optimizer": "lbfgs", "steps": 15, "seed": 29})


def source_solver():
    return solver_1d((0, 1), ["D(v,x)-1", "D(w,x)-2*x"], fields=["v", "w"],
                     hard_constraints={"v": {"factor": "x"}, "w": {"factor": "x"}},
                     training={"hidden": [12], "seed": 13, "interior": 64,
                               "optimizer": "lbfgs", "steps": 40})


def target_solver():
    return solver_1d((0, 1), "D(u,x)+u", hard_constraints={"u": {"lift": 1, "factor": "x"}},
                     reference="exp(-x)", training={"interior": 64, "seed": 13})


def run():
    t = np.linspace(0., 1., 101)
    fit = family().fit()
    start, a, b = .13, .4, -.3
    rates = np.array([1.1, 1.4, 1.9])
    bundle = fit.predict_bundle(t[:, None], start=start, a=a, b=b, rate=rates)
    exact = a + b*(t-start) + rates[:, None]*(t-start)**2/2
    np.testing.assert_allclose(bundle[..., 0], exact, atol=1e-8)

    # Sample one member as fixed teacher data for an entirely different network.
    member = fit.bind(start=start, a=a, b=b, rate=1.4)
    samples = Observation.from_solution(member, t[:, None])
    student = solver_1d((0, 1), "D(u,x,x)-1.4", observations=[samples], features=["x", "x**2"],
                        training={"hidden": [], "optimizer": "lbfgs"}).fit(25)
    np.testing.assert_allclose(student(t[:, None]), member(t[:, None]), atol=1e-6)

    source = source_solver().fit()
    transferred = target_solver().transfer(source)
    error = np.abs(transferred(t[:, None])[:, 0] - np.exp(-t))
    assert error.max() < 1e-6
    # Use a deliberately undertrained fit so this bound check is nontrivial.
    rough = target_solver().fit(3, hidden=[5])
    diagnostic = rough.error_bound(t, initial=1.)
    actual = np.abs(rough(t[:, None])[:, 0] - np.exp(-t))
    assert np.all(actual <= diagnostic.bound + 1e-12)
    return {"bundle_shape": list(bundle.shape), "one_shot_max_error": float(error.max()),
            "undertrained_max_error": float(actual.max()), "max_bound": float(diagnostic.bound.max())}


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False))
