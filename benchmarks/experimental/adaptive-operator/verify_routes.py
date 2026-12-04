"""Check the packaged adaptive operator and seeded process repeats on installed device routes."""

from argparse import ArgumentParser
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from nexde import __version__, device_info, example, fit_and_predict


def check_repeats(route):
    seeds, steps = [187, 197], 10
    common = dict(problem=example("adaptive-operator"), points=[[.23, .75, -.8], [.81, 1.14, .4]],
                  device=route, steps=steps, seeds=seeds, repeats=len(seeds))
    parallel = fit_and_predict(**common, workers=2, executor="process")
    serial = fit_and_predict(**common, workers=1, executor="serial")
    reports = parallel["report"]["runs"]
    assert parallel["report"]["workers"] == 2
    assert list(parallel["report"]["seeds"]) == seeds
    assert all((row["device"], row["iterations"]) == (route, steps) for row in reports)
    dtype = reports[0]["dtype"]
    actual = np.asarray(parallel["values"], dtype=dtype)
    expected = np.asarray(serial["values"], dtype=dtype)
    np.testing.assert_array_max_ulp(actual, expected, maxulp=4 if dtype == "float32" else 0)
    losses = np.array([row["final_training_loss"] for row in reports], dtype=dtype)
    reference = np.array([row["final_training_loss"] for row in serial["report"]["runs"]], dtype=dtype)
    np.testing.assert_allclose(losses, reference, rtol=4*np.finfo(dtype).eps, atol=0)
    return {"device": route, "dtype": dtype, "workers": 2, "seeds": seeds, "updates": [steps]*len(seeds),
            "prediction_max_abs_difference": float(np.max(np.abs(actual-expected))),
            "loss_max_abs_difference": float(np.max(np.abs(losses-reference)))}


def invoke(*args):
    result = subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True, timeout=150)
    if result.returncode:
        raise RuntimeError(f"verification failed with arguments {args!r}\n{result.stderr}")
    return json.loads(result.stdout)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path)
    cli.add_argument("--routes", nargs="+", default=[])
    cli.add_argument("--repeat-routes", nargs="+", default=[])
    cli.add_argument("--repeat-route")
    args = cli.parse_args()
    if args.repeat_route:
        print(json.dumps(check_repeats(args.repeat_route), allow_nan=False))
        return
    source = args.source if args.source is not None else Path(__file__).resolve().parents[3]
    script = source / "examples" / "adaptive_operator.py"
    routes, repeats = [], []
    for route in args.routes:
        info = device_info(route)
        if not info["available"]:
            raise RuntimeError(info["message"])
        checked = invoke(script, "--device", route, "--dtype", info["dtype"])
        assert (checked["device"], checked["dtype"], checked["iterations"]) == (route, info["dtype"], 1500)
        routes.append(checked)
    for route in args.repeat_routes:
        repeats.append(invoke(__file__, "--repeat-route", route))
    print(json.dumps({"package": __version__, "routes": routes, "repeats": repeats}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
