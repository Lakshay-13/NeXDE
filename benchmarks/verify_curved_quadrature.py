"""Verify installed curved solvers and serial/process agreement."""

import argparse
import json
from pathlib import Path
import runpy

import numpy as np

from nexde import __version__, example, solve


def check_repeats(device):
    spec = example("ellipsoid-poisson")
    seeds = (271, 273)
    serial = solve(spec, device=device, repeats=2, seeds=seeds, workers=1)
    parallel = solve(spec, device=device, repeats=2, seeds=seeds, workers=2, executor="process")
    points = [[.25, .15], [-.35, .4], [.61, -.13]]
    np.testing.assert_array_equal(serial.predict(points), parallel.predict(points))
    report = parallel.report
    if (report["workers"] != 2 or report["executor"] != "process" or tuple(report["seeds"]) != seeds
            or any(run.report["device"] != device or not run.report["validation"]["target_met"] for run in parallel.runs)):
        raise RuntimeError(f"unexpected device, worker count, or accuracy for the {device} repeats")
    return {"device": device, "workers": 2, "seeds": seeds, "identical_to_serial": True,
            "maximum_relative_l2": max(run.report["validation"]["relative_l2_error"] for run in parallel.runs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", nargs="+", required=True)
    parser.add_argument("--repeat-device", nargs="+", default=())
    parser.add_argument("--example", type=Path,
                        default=Path(__file__).resolve().parents[1] / "examples" / "curved_quadrature.py")
    args = parser.parse_args()
    verify = runpy.run_path(str(args.example))["run"]
    routes = [verify(device) for device in args.device]
    if any(row["device"] != device for row, device in zip(routes, args.device, strict=True)):
        raise RuntimeError("a verification route changed its requested device")
    repeats = [check_repeats(device) for device in args.repeat_device]
    print(json.dumps({"nexde": __version__, "routes": routes, "repeats": repeats}, allow_nan=False))


if __name__ == "__main__":
    main()
