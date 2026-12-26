"""Exercise the installed public workflow examples on explicit device and dtype routes."""

import argparse
import json
import os
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

os.environ.setdefault("MLX_ENABLE_TF32", "0")
os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")

import numpy as np

from nexde import MLP, device_info, example, solve
from nexde.problem import EXAMPLES as PACKAGED


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
ROUTES = {
    "native": (("cpu", "float64", None), ("cpu", "float32", None)),
    "local": (("cpu", "float64", False), ("cpu", "float32", False), ("cpu-xla", "float64", True),
              ("cpu-xla", "float32", True), ("metal", "float32", True), ("metal", "float32", False),
              ("mps", "float32", False)),
    "cuda": (("cuda", "float32", False), ("cuda", "float64", False), ("cuda", "float32", True),
             ("cuda-mlx", "float32", True), ("cuda-mlx", "float32", False)),
    "cuda-compiled": (("cuda", "float32", True), ("cuda-xla", "float32", True),
                      ("cuda-xla", "float64", True)),
}


def verify(device, dtype, compiled):
    from verify_devices import verify as basic_devices

    info = device_info(device, dtype=dtype)
    if not info["available"]:
        return {**info, "compiled": compiled, "status": "unavailable"}
    options = {"device": device, "dtype": dtype, "compile": compiled}
    results = {}
    basic = basic_devices(device, dtype, compiled)
    for name, result in basic["examples"].items():
        results[name] = {**result, "status": "passed" if result["target_met"] else "missed_target"}
    for name in PACKAGED:
        if name in results or name in ("bundle", "spherical", "inverse-field"):
            continue
        try:
            definition = example(name)
            result = solve(definition, **options)
            validation = result.report["validation"]
            assert result.report["device"] == device and result.report["dtype"] == dtype
            results[name] = {"field_relative_l2": validation["relative_l2_error"],
                             "status": "passed" if validation["target_met"] else "missed_target"}
        except Exception as error:
            results[name] = {"status": "error", "reason": f"{type(error).__name__}: {error}"}

    advanced = runpy.run_path(str(EXAMPLES / "advanced_workflows.py"))
    try:
        results.update({name: {**value, "status": "passed"}
                        for name, value in advanced["workflows"](device, dtype, compiled).items()})
    except Exception as error:
        results["advanced_workflows"] = {"status": "error", "reason": f"{type(error).__name__}: {error}"}

    nonlocal_cases = runpy.run_path(str(EXAMPLES/"nonlocal_equations.py"))
    try:
        for name, error in nonlocal_cases["fit_examples"](**options).items():
            threshold = .012 if name == "fractional_laplacian" else 1e-5
            results[name] = {"field_relative_l2": error, "status": "passed" if error < threshold else "missed_target"}
        report = nonlocal_cases["fit_inverse_order"](**options, reduction="centered")
        ok = abs(report["order"]-1.5) < .02 and report["field_relative_l2"] < .015 and report["residual_rms"] < .06
        results["inverse_fractional_order"] = {**report, "status": "passed" if ok else "missed_target"}
    except Exception as error:
        results["nonlocal_equations"] = {"status": "error", "reason": f"{type(error).__name__}: {error}"}

    try:
        with TemporaryDirectory(prefix="nexde-workflow-") as directory:
            path = Path(directory)/"bundle.npz"
            part = solve(example("bundle"), steps=13, **options)
            part.save(path)
            resumed = solve(example("bundle"), steps=22, resume=path, **options)
            restored = MLP.load(path, device=device, dtype=dtype)
            query = [[.6, .21, .95, 1.38], [.75, .17, 1.32, 1.08]]
            np.testing.assert_array_equal(restored.predict(query), part.predict(query))
            assert resumed.report["validation"]["target_met"] and resumed.report["iterations"] == 35
        results["bundle_resume"] = {"status": "passed"}
    except Exception as error:
        results["bundle_resume"] = {"status": "error", "reason": f"{type(error).__name__}: {error}"}
    try:
        adaptive = runpy.run_path(str(EXAMPLES/"adaptive_fit.py"))["adaptive_resume"](**options)
        results["adaptive_resume"] = {**adaptive, "status": "passed"}
    except Exception as error:
        results["adaptive_resume"] = {"status": "error", "reason": f"{type(error).__name__}: {error}"}
    return {**info, "compiled": compiled, "workflows": results,
            "status": "passed" if all(r["status"] == "passed" for r in results.values()) else "failed"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=ROUTES, default="local")
    args = parser.parse_args()
    failed = False
    for device, dtype, compiled in ROUTES[args.group]:
        try:
            result = verify(device, dtype, compiled)
        except Exception as error:
            result = {"device": device, "dtype": dtype, "compiled": compiled,
                      "status": "error", "reason": f"{type(error).__name__}: {error}"}
        failed |= result["status"] != "passed"
        print(json.dumps(result, allow_nan=False), flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
