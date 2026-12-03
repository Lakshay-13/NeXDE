"""Solve viscous Burgers' equation using a gated Deep Galerkin network."""

import argparse
import json

import numpy as np

from nexde import Halton, dgm_solver


def exact_burgers(points):
    """Cole–Hopf solution from a positive cosine heat mode."""
    t, x = np.asarray(points).T
    envelope = .45 * np.exp(-.05*np.pi**2*t)
    return .1*np.pi*envelope*np.sin(np.pi*x) / (1+envelope*np.cos(np.pi*x))


def fit_burgers(*, device="cpu", dtype=None):
    solver = dgm_solver(
        {"t": (0., .6), "x": (-1., 1.)}, "D(u,t) + u*D(u,x) - 0.05*D(u,x,x)",
        width=12, layers=2, train_generator=Halton(), validation_generator="latin",
        hard_constraints={"u": {"lift": "0.045*pi*sin(pi*x)/(1+0.45*cos(pi*x))", "factor": "t*(1-x*x)"}},
        reference="0.045*pi*exp(-0.05*pi*pi*t)*sin(pi*x)/(1+0.45*exp(-0.05*pi*pi*t)*cos(pi*x))",
        training={"optimizer": "lbfgs", "interior": 128, "validation": 151, "accuracy_target": .015},
    )
    fit = solver.fit(70, device=device, dtype=dtype)
    rng = np.random.default_rng(3107)
    check = rng.uniform([0., -1.], [.6, 1.], (313, 2))
    exact = exact_burgers(check)
    field_error = float(np.linalg.norm(fit(check)[:, 0]-exact)/np.linalg.norm(exact))
    t = np.linspace(0., .6, 31)
    boundary = np.column_stack((np.tile(t, 2), np.repeat((-1., 1.), len(t))))
    max_boundary = float(np.max(np.abs(fit(boundary))))
    if not fit.report["validation"]["target_met"] or field_error > .015 or max_boundary > 1e-6:
        raise RuntimeError(f"independent Burgers checks failed, field {field_error:.3g}, boundary {max_boundary:.3g}")
    return {"device": fit.report["device"], "dtype": fit.report["dtype"], "dgm": fit.report["dgm"],
            "held_out_relative_l2": field_error, "max_boundary": max_boundary,
            "training_loss": fit.report["final_training_loss"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float64"))
    args = parser.parse_args()
    print(json.dumps(fit_burgers(device=args.device, dtype=args.dtype), sort_keys=True))
