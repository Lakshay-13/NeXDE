"""Confirm the selected contraction through two installed wheels and compiled JAX."""

from argparse import ArgumentParser
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import compare as runner


HERE = Path(__file__).resolve().parent
METHODS = ("dev52", "dev53", "jax-jvp")


def check_previous(executable, wheel):
    script = ("from pathlib import Path; import sys; sys.path.insert(0, sys.argv[1]); "
              "from compare import verify_wheel; print(verify_wheel(Path(sys.argv[2])))")
    return subprocess.check_output([executable, "-c", script, str(HERE), str(wheel)], text=True, timeout=30).strip()


def trial(method, executable, case, seed, gradient):
    arm = "jax-jvp" if method == "jax-jvp" else "nexde-xla"
    now = perf_counter()
    command = [executable, str(HERE/"compare.py"), "--worker", "--device", "cuda", "--case", case,
               "--seed", str(seed), "--method", arm, "--gradient", str(gradient), "--started", repr(now)]
    env = {**os.environ, "CUDA_CACHE_DISABLE": "1"}
    try:
        result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=180)
        if result.returncode:
            raise RuntimeError(result.stderr[-6000:])
        data = json.loads(result.stdout)
    except (ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        data = {"status": "error", "reason": str(error)}
    return {"kind": "result", "case": case, "device": "cuda", "method": method, "seed": seed, **data}


def main():
    import numpy as np

    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--wheel", type=Path, required=True)
    cli.add_argument("--previous-python", required=True)
    cli.add_argument("--previous-wheel", type=Path, required=True)
    args = cli.parse_args()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not visible or "," in visible:
        cli.error("select one CUDA device in CUDA_VISIBLE_DEVICES")
    plan = json.loads(runner.PLAN.read_text())
    spec, = (case for case in plan["cases"] if case["name"] == "adaptive-poisson-6144")
    files = (*runner.INPUTS, Path(__file__), HERE/"CUDA_CONFIRMATION_PLAN.md")
    versions = runner._versions(("nexde", "numpy", "jax", "jaxlib"))
    if versions["nexde"] != "0.9.4.dev53" or "dev52" not in args.previous_wheel.name:
        cli.error("install the dev53 and dev52 wheels specified in the verification plan")
    inventory = subprocess.check_output(["nvidia-smi", "-i", visible,
                                         "--query-gpu=name,driver_version,memory.used,utilization.gpu",
                                         "--format=csv,noheader"], text=True, timeout=10).strip()
    runner.emit({"kind": "metadata", "plan": spec, "seeds": plan["seeds"], "steps": plan["steps"], "methods": METHODS,
                 "gpu": inventory, "versions": versions, "current_wheel_sha256": runner.verify_wheel(args.wheel),
                 "previous_wheel_sha256": check_previous(args.previous_python, args.previous_wheel),
                 "inputs_sha256": {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in files}})
    errors = 0
    with TemporaryDirectory(prefix="nexde-confirm-cuda-") as directory:
        for index, seed in enumerate(plan["seeds"]):
            results, directions = {}, {}
            for method in METHODS[index:]+METHODS[:index]:
                python = args.previous_python if method == "dev52" else sys.executable
                gradient = Path(directory)/f"{method}.npy"
                row = results[method] = trial(method, python, spec["name"], seed, gradient)
                runner.emit(row)
                if row["status"] == "ok":
                    directions[method] = np.load(gradient, allow_pickle=False)
                else:
                    errors += 1
            for reference in ("dev52", "jax-jvp"):
                runner.emit(runner._pair(results["dev53"], results[reference], directions,
                                         spec, plan, require_observed=True))
    runner.emit({"kind": "complete", "trials": len(plan["seeds"])*len(METHODS), "errors": errors})
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
