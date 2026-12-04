"""Check that installed public fits agree across single and two-process repeats."""
import argparse
import json
from importlib.metadata import version

import numpy as np

from nexde import Condition, solver_1d


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=("cpu", "metal", "cuda-xla"))
    device = parser.parse_args().device
    assert version("nexde") == "0.9.4.dev39"
    dtype = "float64" if device == "cpu" else "float32"
    problem = solver_1d(
        (0, 1),
        equations="D(u,x)-2",
        conditions=[Condition.initial({"x": "low"}, "u-1")],
        train_generator="halton",
        validation_generator={"type": "grid", "shape": 63},
        reference="1+2*x",
        training={"hidden": [], "interior": 40, "lr": .05, "optimizer": "adam",
                  "accuracy_target": .02, "device": device, "dtype": dtype},
    )
    budget, seeds = 153, [97, 101]
    inputs = [[.15], [.43], [.85]]
    direct = problem.fit(budget, seed=seeds[0])
    serial = problem.fit(budget, repeats=2, workers=1, seeds=seeds)
    parallel = problem.fit(budget, repeats=2, workers=2, seeds=seeds, executor="process")
    assert parallel.report["workers"] == 2 and parallel.report["executor"] == "process"
    assert list(parallel.seeds) == list(serial.seeds) == seeds
    for run in (direct, *serial, *parallel):
        assert run.report["device"] == device and run.report["dtype"] == dtype
        assert run.report["iterations"] == budget and run.report["validation"]["target_met"]
    absolute = 1e-11 if dtype == "float64" else 1e-6
    np.testing.assert_allclose(direct(inputs), serial[0](inputs), atol=absolute, rtol=0.)
    np.testing.assert_allclose(parallel(inputs), serial(inputs), atol=absolute, rtol=0.)
    losses = [tuple(run.report["final_training_loss"] for run in fits) for fits in (serial, parallel)]
    np.testing.assert_allclose(losses[0], losses[1], atol=absolute, rtol=0.)
    print(json.dumps({
        "nexde": version("nexde"), "device": device, "dtype": dtype, "seeds": seeds, "updates": budget,
        "workers": [1, 2], "serial_and_parallel_final_loss": losses,
        "prediction_max_delta": float(np.max(np.abs(parallel(inputs)-serial(inputs)))),
        "heldout_relative_l2": [run.report["validation"]["relative_l2_error"] for run in parallel],
    }, allow_nan=False))


if __name__ == "__main__":
    main()
