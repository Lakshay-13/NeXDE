"""Compare the same installed nexde wheel with NeuralPDE.jl 7.5 on a single CPU thread."""

import argparse
import hashlib
import json
from pathlib import Path
import os
import platform
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from compare_nexde import FROZEN, HERE, _pair, _trial, _versions, emit, verify_wheel
from matched_cases import make_case


JULIA = HERE/"neuralpde_matched.jl"


def neuralpde_trial(args, spec, seed, steps, directory):
    name = spec["name"]
    request = Path(directory)/"julia-request.bin"
    gradient = Path(directory)/"julia-gradient.bin"
    start = perf_counter()
    try:
        case = make_case(spec, seed, "cpu")
        base = case.external
        with request.open("wb") as file:
            for array in (base.points, *[x for x, _ in base.samples], case.validation, case.reference, *case.weights):
                np.ascontiguousarray(array, dtype=np.float64).tofile(file)
        command = [args.julia, "--startup-file=no", "--threads=1", f"--project={args.project}", str(JULIA),
                   name, str(request), str(gradient), str(steps)]
        env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "JULIA_NUM_THREADS": "1"}
        process = subprocess.run(command, capture_output=True, text=True, timeout=args.timeout, env=env)
        if process.returncode:
            raise RuntimeError(f"exit code {process.returncode}\n{process.stderr[-6000:]}")
        result = json.loads(process.stdout)
        if result.get("observed_updates") != steps:
            raise RuntimeError(f"NeuralPDE completed {result.get('observed_updates')} updates, expected {steps}")
        direction = np.fromfile(gradient)
        wall = perf_counter() - start
        overhead = wall - result["total_s"]
        result["total_s"] = wall
        result["setup_s"] += overhead
        if result["time_to_target"] is not None:
            result["time_to_target"]["elapsed_s"] += overhead
    except (OSError, subprocess.TimeoutExpired, RuntimeError, ValueError) as error:
        result, direction = {"status": "error", "reason": str(error)}, None
    return ({"kind": "result", "device": "cpu", "case": name, "seed": seed, "method": "neuralpde",
             "process_wall_s": perf_counter() - start, **result}, direction)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--julia", required=True)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=420.)
    parser.add_argument("--case", choices=("poisson2d", "heat1d-large"))
    parser.add_argument("--dev-steps", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    args.device = "cpu"
    cfg = json.loads(FROZEN.read_text())
    manifest = HERE/"matched_suite.json"
    specs = {r["name"]: r for r in json.loads(manifest.read_text())["cases"]}
    cases = [args.case] if args.case else cfg["published_cases"]
    seeds = [args.seed] if args.seed is not None else cfg["seeds"]
    steps = cfg["steps"] if args.dev_steps is None else args.dev_steps
    resolved = args.project/"Manifest.toml"
    if not resolved.is_file():
        parser.error("the Julia project must have a resolved Manifest.toml")
    julia = subprocess.check_output([args.julia, "--version"], text=True, timeout=30).strip()
    files = [JULIA, Path(__file__), FROZEN, manifest, HERE/"cases.py", HERE/"matched_cases.py", resolved]
    emit({"kind": "metadata", "device": "cpu", "platform": platform.platform(), "python": platform.python_version(),
          "load_average_at_start": os.getloadavg(), "cpu_threads": 1,
          "cases": cases, "seeds": seeds, "library": "neuralpde", "versions": {**_versions(["nexde", "numpy"]),
          "julia": julia, "NeuralPDE.jl": "7.5.0"}, "wheel_sha256": verify_wheel(args.wheel), "wheel": args.wheel.name,
          "inputs_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
          "require_observed_updates": True,
          "frozen_run": all(v is None for v in (args.case, args.dev_steps, args.seed))})
    errors, total = 0, 0
    for index, name in enumerate(cases):
        for round_number, seed in enumerate(seeds):
            with TemporaryDirectory(prefix="nexde-neuralpde-") as directory:
                path = Path(directory)/"gradient.npy"
                methods = ("nexde", "neuralpde") if (index+round_number) % 2 == 0 else ("neuralpde", "nexde")
                samples, gradients = {}, {}
                for method in methods:
                    if method == "neuralpde":
                        row, direction = neuralpde_trial(args, specs[name], seed, steps, directory)
                    else:
                        row = _trial(args, method, name, seed, path)
                        direction = np.load(path, allow_pickle=False) if row["status"] == "ok" else None
                    samples[method], gradients[method] = row, direction
                    errors += row["status"] != "ok"
                    emit(row)
                    total += 1
                emit(_pair(samples["nexde"], samples["neuralpde"], gradients, specs[name], cfg,
                           require_observed=True))
    emit({"kind": "complete", "trials": total, "errors": errors})
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
