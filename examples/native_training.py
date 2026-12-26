"""Fit u' + u = 1.5 with u(0)=0 and check the result on unseen coordinates."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import nexde as nx


def main():
    solver = nx.solver_1d(
        (0, 1), "D(u,x) + u - 1.5", hard_constraints={"u": {"factor": "x"}},
        train_generator="halton",
        training={"hidden": [12, 12], "interior": 128, "optimizer": "lbfgs", "seed": 19},
    )
    fit = solver.fit(25)
    with TemporaryDirectory() as folder:
        path = Path(folder) / "trained.npz"
        fit.save(path)
        resumed = solver.fit(25, resume=path)
    assert resumed.report["resumed_from_iteration"] == 25
    x = (np.arange(103)[:, None] + .5)/103
    residual = resumed(x) - 1.5*(1 - np.exp(-x))
    error = float(np.max(np.abs(residual)))
    assert error < 2e-3

    # A separate, reusable objective can differentiate new measurements.
    loss = nx.compile_value_and_grad(lambda r: (r*r).mean(), residual)
    value, (gradient,) = loss(residual)
    np.testing.assert_allclose(gradient, 2*residual/residual.size, atol=1e-14)
    print(json.dumps(dict(training=resumed.report["execution_engine"], graph=loss.execution_engine,
                          iterations=resumed.report["iterations"], max_error=error, mse=float(value))))


if __name__ == "__main__":
    main()
