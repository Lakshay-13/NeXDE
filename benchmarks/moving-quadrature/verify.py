"""Verify installed moving-volume fits and compare serial and process repeats."""

import argparse
import json
from pathlib import Path
import runpy
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_nexde import verify_wheel  # noqa: E402
from nexde import device_info, example, solve  # noqa: E402


EXAMPLE = Path(__file__).resolve().parents[2] / "examples/moving_quadrature.py"


def repeats(device):
    seeds = (628, 632)
    time = np.linspace(.05, .95, 63)
    left, right = .2*time, 1+.7*time
    x = left + .39*(right-left)
    points = np.column_stack((time, x))
    serial = solve(example("moving-quadrature"), device=device, seeds=seeds, workers=1)
    parallel = solve(example("moving-quadrature"), device=device, seeds=seeds, workers=2, executor="process")
    expected = ((x-left)*(right-x))[:, None]
    if parallel.report["workers"] != 2 or parallel.report["executor"] != "process":
        raise RuntimeError("moving quadrature repeat did not launch two processes")
    for run in parallel.report["runs"]:
        if not run["validation"]["target_met"]:
            raise RuntimeError("moving quadrature repeat missed the independent reference")
    first, second = serial.predict(points), parallel.predict(points)
    np.testing.assert_allclose(second, np.broadcast_to(expected, second.shape), rtol=2e-4, atol=3e-7)
    np.testing.assert_allclose(first, second, rtol=2e-6, atol=3e-7)
    return {"seeds": seeds, "workers": 2, "executor": "process",
            "difference": float(np.max(np.abs(first-second)))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--device", action="append", required=True)
    parser.add_argument("--repeat-device", action="append", default=[])
    args = parser.parse_args()
    if not set(args.repeat_device) <= set(args.device):
        parser.error("repeat devices must also be selected for a single fit")
    version = verify_wheel(args.wheel)
    run = runpy.run_path(str(EXAMPLE))["run"]
    for device in args.device:
        info = device_info(device)
        if not info["available"]:
            raise RuntimeError(info["message"])
        result = run(device)
        if result["device"] != info["device"] or result["dtype"] != info["dtype"]:
            raise RuntimeError("the moving fit used a different route or precision")
        repeat = repeats(device) if device in args.repeat_device else None
        print(json.dumps({"wheel_sha256": version, **result, "repeat": repeat}, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
