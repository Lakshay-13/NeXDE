"""Compare Apple CPU wheels in the same NumPy environment."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import compare_nexde as bench  # noqa: E402


CASES = ("poisson1d", "heat1d-4096", "poisson2d-8192", "inverse-diffusion", "clamped-beam",
         "condition-bundle", "spherical-shell", "index1-dae")
SEED = 146099


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--reference-python", type=Path, required=True)
    parser.add_argument("--reference-wheel", type=Path, required=True)
    args = parser.parse_args()
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        parser.error("this replay requires Apple silicon")
    args.device, args.dev_steps, args.timeout = "cpu", None, 120.
    args.reference_python = args.reference_python.absolute()
    args.reference_wheel = args.reference_wheel.resolve()
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      VECLIB_MAXIMUM_THREADS="1")
    verify_reference = """
import json, sys, numpy
from pathlib import Path
from compare_nexde import verify_wheel
print(json.dumps(dict(wheel=verify_wheel(Path(sys.argv[1])), numpy=numpy.__version__, python=sys.version.split()[0],
                      blas=numpy.__config__.CONFIG.get("Build Dependencies", {}).get("blas", {}).get("name"))))
"""
    reference = json.loads(subprocess.check_output(
        [args.reference_python, "-c", verify_reference, args.reference_wheel], cwd=bench.HERE, text=True, timeout=30))
    blas = np.__config__.CONFIG.get("Build Dependencies", {}).get("blas", {}).get("name")
    if (np.__version__, sys.version.split()[0], blas) != (reference["numpy"], reference["python"], reference["blas"]):
        raise RuntimeError("match the Python, NumPy, and BLAS configuration when comparing wheels")
    config = json.loads(bench.FROZEN.read_text())
    workloads = bench.HERE / "target_suite.json"
    specs = {spec["name"]: spec for spec in json.loads(workloads.read_text())["cases"]}
    inputs = (bench.FROZEN, workloads, HERE / "PLAN.md", Path(__file__), Path(bench.__file__),
              bench.HERE / "target_cases.py", bench.HERE / "matched_cases.py", bench.HERE / "matched_adapters.py")
    bench.emit({"kind": "metadata", "cases": CASES, "seeds": [SEED], "steps": config["steps"],
                "device": "cpu", "platform": platform.platform(), "cpu_threads": 1,
                "require_observed_updates": True, "wheel": args.wheel.name,
                "wheel_sha256": bench.verify_wheel(args.wheel), "reference_wheel": args.reference_wheel.name,
                "reference_sha256": reference["wheel"], "numpy": np.__version__, "blas": blas,
                "python": sys.version.split()[0], "versions": bench._versions(("nexde", "cloudpickle")),
                "inputs_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in inputs}})
    errors = 0
    with TemporaryDirectory(prefix="nexde-apple-blas-") as scratch:
        for i, case in enumerate(CASES):
            runs, gradients = {}, {}
            order = ("dev41", "dev42") if i % 2 == 0 else ("dev42", "dev41")
            for name in order:
                target = Path(scratch) / (name + ".npy")
                interpreter = args.reference_python if name == "dev41" else None
                row = bench._trial(args, "nexde", case, SEED, target, python=interpreter)
                row["method"] = name
                runs[name] = row
                bench.emit(row)
                if row["status"] == "ok":
                    gradients[name] = np.load(target, allow_pickle=False)
                else:
                    errors += 1
            bench.emit(bench._pair(runs["dev42"], runs["dev41"], gradients, specs[case], config, require_observed=True))
    bench.emit({"kind": "complete", "trials": len(CASES) * 2, "errors": errors})
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
