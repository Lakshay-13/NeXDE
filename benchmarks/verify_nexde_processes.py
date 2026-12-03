"""Verify single, serial repeated, and multiprocess fits on an installed device."""

import argparse
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

from compare_nexde import verify_wheel
from nexde import RepeatResult, bundle_solver, device_info, example, solve


def check(device, workers, executor):
    device = device_info(device)
    if not device["available"]:
        raise RuntimeError(device["message"])
    route = device["device"]
    family = bundle_solver({"t": [0, 1]}, {"rate": [1, 2]}, "D(u,t)-rate", features="rate",
                           hard_constraints={"u": {"lift": 1, "factor": "t"}}, reference="1+rate*t",
                           train_generator="halton", validation_generator={"type": "grid", "shape": [12, 9]},
                           training={"hidden": [], "optimizer": "lbfgs", "accuracy_target": 2e-5})
    seeds = (19, 27, 41)
    start = perf_counter()
    single = family.fit(35, device=route, seed=seeds[0])
    single_seconds = perf_counter() - start
    serial = family.fit(35, device=route, seeds=seeds, workers=1, executor="serial")
    parallel = family.fit(35, device=route, seeds=seeds, workers=workers, executor=executor)
    if not isinstance(parallel, RepeatResult) or (parallel.executor, parallel.workers) != (executor, workers):
        raise RuntimeError(f"unexpected worker route on {route}")
    reports = [single.report, *serial.report["runs"], *parallel.report["runs"]]
    if any(r["device"] != route or r["dtype"] != device["dtype"]
           or not r["validation"]["target_met"] for r in reports):
        raise RuntimeError(f"a seeded fit did not qualify on {route}")
    points = np.array([[.25], [.75]])
    expected = 1 + points*1.5
    values = parallel.bind(rate=1.5)(points)
    np.testing.assert_allclose(values, np.broadcast_to(expected, values.shape), rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(values, serial.bind(rate=1.5)(points), rtol=2e-6, atol=2e-7)
    np.testing.assert_allclose(values[0], single.bind(rate=1.5)(points), rtol=2e-6, atol=2e-7)
    inverse = solve(example("inverse"), device=route, seeds=seeds, workers=workers, executor=executor)
    if not inverse.report["validation"]["target_met"] or any(
            r.report["device"] != route or abs(r.report["coefficients"]["rate"] - 2) > 1e-4 for r in inverse.runs):
        raise RuntimeError(f"a repeated inverse fit did not qualify on {route}")
    return {"status": "passed", "platform": platform.platform(), "device": device, "executor": executor,
            "workers": parallel.workers, "seeds": seeds, "single_seconds": single_seconds,
            "serial_seconds": serial.elapsed_seconds, "parallel_seconds": parallel.elapsed_seconds,
            "maximum_bundle_absolute_error": float(np.max(np.abs(values - expected))),
            "inverse_coefficient": inverse.report["coefficient_summary"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, choices=(2, 3), default=2)
    parser.add_argument("--executor", choices=("process", "ray"), default="process")
    parser.add_argument("--wheel", type=Path, required=True)
    args = parser.parse_args()
    wheel = verify_wheel(args.wheel)
    print(json.dumps({"wheel_sha256": wheel, **check(args.device, args.workers, args.executor)}, allow_nan=False))


if __name__ == "__main__":
    main()
