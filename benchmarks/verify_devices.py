"""Verify public fitting and checkpoint round trips on explicitly requested devices."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("MLX_ENABLE_TF32", "0")
os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")

import numpy as np

from pinnfit import MLP, device_info, example, solve


def verify(device, dtype=None, compile=None):
    availability = device_info(device, dtype=dtype)
    if not availability["available"]:
        return {"status": "unavailable", **availability}
    accelerated = {"device": device, "dtype": dtype, "compile": compile}
    results = {}
    for name in ("poisson", "inverse", "beam", "hard-periodic"):
        problem = example(name)
        if name == "poisson":
            problem["training"].update(interior=128, hidden=[16, 16], steps=1600, accuracy_target=.035)
        if name == "beam":
            # Use Adam to exercise the compiled fourth-order training step.
            problem["training"].update(optimizer="adam", lr=.015, steps=700, accuracy_target=.004)
        run = solve(problem, **accelerated)
        points = [[.25], [.65]]
        with TemporaryDirectory(prefix="pinnfit-device-") as directory:
            path = Path(directory) / "check.npz"
            run.save(path)
            weights = MLP.load(path, device=device, dtype=dtype)
            np.testing.assert_array_equal(weights.predict(points), run.predict(points))
        field = run.report["validation"]["relative_l2_error"]
        result = {"field_error": field, "target_met": run.report["validation"]["target_met"]}
        if name == "inverse":
            result["coefficient_error"] = abs(run.model.coefficients["rate"]/2-1)
            result["target_met"] = result["target_met"] and result["coefficient_error"] < .002
        results[name] = result
    return {"status": "passed" if all(r["target_met"] for r in results.values()) else "failed",
            **availability, "compile_override": compile, "examples": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("local", "cpu", "cpu-xla", "metal", "mps", "cuda", "cuda-mlx"),
                        default="local")
    args = parser.parse_args()
    cases = {
        "local": (("cpu", "float64", None), ("cpu", "float32", None), ("cpu-xla", "float64", True),
                  ("cpu-xla", "float32", True), ("metal", "float32", True), ("metal", "float32", False),
                  ("mps", "float32", False)),
        "cuda": (("cuda", "float32", False), ("cuda", "float64", False), ("cuda", "float32", True),
                 ("cuda-mlx", "float32", True), ("cuda-mlx", "float32", False)),
    }
    failed = False
    for device, dtype, compile in cases.get(args.device, ((args.device, None, None),)):
        try:
            report = verify(device, dtype, compile)
        except Exception as error:
            report = {"status": "error", "device": device, "dtype": dtype,
                      "compile_override": compile, "message": f"{type(error).__name__}: {error}"}
        failed |= report["status"] != "passed"
        print(json.dumps(report, allow_nan=False), flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
