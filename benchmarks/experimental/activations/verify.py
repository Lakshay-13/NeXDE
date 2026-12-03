"""Verify public activation examples and optional worker processes on an installed wheel."""

import argparse
import json
from pathlib import Path
import runpy
import sys


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "benchmarks"))
from compare_nexde import verify_wheel  # noqa: E402


def check_repeats(device, adaptive_activation):
    import numpy as np

    from nexde import Condition, RepeatResult, cos, sin, solver_1d

    solver = solver_1d(
        (0., 1.), lambda s: s["u"].d(0) - cos(s["x"]),
        conditions=[Condition.initial({"x": "low"}, "u")],
        reference=lambda s: sin(s["x"]), activation="sin",
        **({"adaptive_activation": adaptive_activation} if adaptive_activation is not None else {}),
        training={"hidden": [8], "interior": 36, "validation": 51, "steps": 150,
                  "accuracy_target": .002, "optimizer": "lbfgs"},
    )
    seeds = (172, 211)
    options = {"device": device, "seeds": seeds}
    one = solver.fit(device=device, seed=seeds[0])
    serial = solver.fit(executor="serial", workers=1, **options)
    parallel = solver.fit(executor="process", workers=2, **options)
    queries = np.linspace(.03, .97, 31)[:, None]
    actual = parallel(queries)
    reference = np.broadcast_to(np.sin(queries), actual.shape)
    assert isinstance(parallel, RepeatResult) and (parallel.executor, parallel.workers) == ("process", 2)
    assert all(item.report["device"] == device for item in (*parallel.runs, *serial.runs))
    if adaptive_activation is not None:
        assert all(item.report["adaptive_activation"] == adaptive_activation for item in parallel.runs)
    assert one.report["validation"]["target_met"] and all(run.report["validation"]["target_met"] for run in parallel.runs)
    assert np.max(np.abs(actual-reference)) < .002
    np.testing.assert_allclose(actual, serial(queries), atol=3e-6, rtol=3e-6)
    np.testing.assert_allclose(actual[0], one(queries), atol=3e-6, rtol=3e-6)
    return {"workers": parallel.workers, "executor": parallel.executor, "seeds": seeds,
            "max_difference_serial": float(np.max(np.abs(actual-serial(queries)))),
            "max_sampled_absolute_error": float(np.max(np.abs(actual-reference)))}


def main():
    import numpy as np

    from nexde import device_info

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", required=True, type=Path)
    parser.add_argument("--device", required=True)
    parser.add_argument("--adaptive-activation", choices=("shared", "layerwise"))
    parser.add_argument("--repeats", action="store_true")
    args = parser.parse_args()
    fingerprint = verify_wheel(args.wheel)
    info = device_info(args.device)
    if not info["available"]:
        raise RuntimeError(info["message"])
    app = runpy.run_path(str(ROOT / "examples" / "activation_system.py"))
    options = ({"adaptive_activation": args.adaptive_activation} if args.adaptive_activation is not None else {})
    fit = app["build_solver"](**options).fit(device=args.device)
    error = app["independent_errors"](fit)
    assert fit.report["device"] == args.device and fit.report["dtype"] == info["dtype"]
    assert fit.report["validation"]["target_met"] and np.max(error) < .03
    result = {"status": "passed", "device": info, "wheel_sha256": fingerprint, "field_relative_l2": error.tolist(),
              "final_training_loss": fit.report["final_training_loss"], "steps": fit.report["iterations"]}
    if args.adaptive_activation is not None:
        assert fit.report["adaptive_activation"] == args.adaptive_activation
        scales = fit.model.activation_scales
        assert np.all(np.isfinite(scales)) and np.max(np.abs(np.asarray(scales) - 1)) > .01
        result.update(adaptive_activation=args.adaptive_activation, activation_scales=scales)
    if args.repeats:
        result["repeats"] = check_repeats(args.device, args.adaptive_activation)
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
