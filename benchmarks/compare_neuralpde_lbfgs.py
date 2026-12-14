"""Run the native L-BFGS pair using the locked Julia and NeXDE installations."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import CLOCK_MONOTONIC, clock_gettime_ns, perf_counter

import numpy as np

from audit_cpu_lbfgs import assess_pair, audit_trial, require
from compare_cpu_lbfgs import HERE, PLAN, THREADS, digest, emit, inspect, process
from matched_cases import make_case


JULIA = HERE / "neuralpde_lbfgs.jl"
JULIA_PLAN = PLAN.with_name("neuralpde-plan.json")
LOCK = PLAN.with_name("julia-env")


def fail(error):
    line = next((line for line in str(error).splitlines() if line.startswith("ERROR:")), str(error).strip())
    return {"status": "error", "reason": line}


def julia_trial(args, env, spec, seed, path, plan):
    request = path / "fixture.bin"
    gradient = path / "gradient.bin"
    start = clock_gettime_ns(CLOCK_MONOTONIC)
    try:
        case = make_case(spec, seed, "cpu")
        base = case.external
        with request.open("wb") as stream:
            arrays = (base.points, *(x for x, _ in base.samples), case.validation, case.reference, *case.weights)
            for value in arrays:
                np.ascontiguousarray(value, dtype="<f8").tofile(stream)
        cap = 10 if args.smoke else plan["iteration_cap"]
        command = [str(args.julia), "--startup-file=no", "--threads=1", f"--project={args.project}", str(JULIA),
                   spec["name"], str(request), str(gradient), str(JULIA_PLAN), str(PLAN), str(cap), str(CLOCK_MONOTONIC)]
        child = subprocess.run(command, env=env, capture_output=True, text=True, timeout=args.timeout)
        wall = (clock_gettime_ns(CLOCK_MONOTONIC) - start) / 1e9
        if child.returncode:
            raise RuntimeError(child.stderr)
        row = json.loads(child.stdout.strip().splitlines()[-1])
        startup = (row.pop("launch_clock_ns") - start) / 1e9
        require(0 <= startup <= wall - row["elapsed_to_final_s"], "Python and Julia monotonic clocks did not align")
        row["elapsed_to_final_s"] += startup
        row["setup_s"] += startup
        for check in row["validation"]:
            check["elapsed_s"] += startup
        if row["time_to_target"] is not None:
            row["time_to_target"]["elapsed_s"] += startup
        row["reported_optimizer_wall_s"] = wall
        return row, np.fromfile(gradient, dtype="<f8")
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired, IndexError) as error:
        return fail(error), None


def nexde_trial(args, env, case, seed, path):
    gradient = path / "nexde.npy"
    argv = ["--worker", "--case", case, "--seed", str(seed), "--method", "nexde-native", "--gradient", str(gradient)]
    if args.smoke:
        argv.append("--smoke")
    try:
        started = perf_counter()
        child = process(sys.executable, env, [*argv, "--started", repr(started)], args.timeout)
        if child.returncode:
            raise RuntimeError(child.stderr)
        return json.loads(child.stdout), np.load(gradient, allow_pickle=False)
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
        return fail(error), None


def audit_julia(row, plan):
    if row["status"] != "ok":
        return
    checks = row["validation"]
    previous = (0, 0, 0)
    for check in checks:
        counts = tuple(check[k] for k in ("joint_calls", "value_only_calls", "gradient_only_calls"))
        require(sum(counts) == check["optimizer_evaluations"] and all(a >= b for a, b in zip(counts, previous)),
                "Nonmonotonic NeuralPDE callback counters")
        previous = counts
    require(all(row[k] == checks[-1][k] for k in ("joint_calls", "value_only_calls", "gradient_only_calls",
                                                "optimizer_evaluations")), "Incorrect NeuralPDE call counts")
    # The generic timing checks use the total closure count here. The raw records
    # preserve separate value, gradient and combined requests.
    def normalize(data):
        return {**data, "optimizer_value_gradient_calls": data["optimizer_evaluations"]}
    audit_trial({**normalize(row), "validation": list(map(normalize, checks)),
                 "time_to_target": normalize(row["time_to_target"]) if row["time_to_target"] is not None else None}, plan)


def run(args, plan, julia_plan):
    env = {**os.environ, **dict.fromkeys(THREADS, "1"), "JULIA_NUM_THREADS": "1", "PYTHONHASHSEED": "0",
           "JAX_ENABLE_COMPILATION_CACHE": "false", "JAX_PLATFORMS": "cpu"}
    for file in ("Project.toml", "Manifest.toml"):
        require(digest(args.project / file) == digest(LOCK / file), f"Julia project does not match the lock: {file}")
    julia_version = subprocess.check_output([str(args.julia), "--version"], text=True, env=env, timeout=30).strip()
    require(julia_version == "julia version " + julia_plan["julia"], "wrong Julia version")
    runtime = inspect(args.wheel)
    require(runtime["sha256"] == plan["wheel_sha256"]["cp313"], "wrong NeXDE wheel")
    cases = [args.case] if args.case else list(plan["cases"])
    seeds = [args.seed] if args.seed is not None else plan["seeds"]
    fixture = HERE / "matched_suite.json"
    catalog = {case["name"]: case for case in json.loads(fixture.read_text())["cases"]}
    sources = (Path(__file__), JULIA, PLAN, JULIA_PLAN, LOCK/"Project.toml", LOCK/"Manifest.toml", fixture,
               HERE/"compare_cpu_lbfgs.py", HERE/"compare_nexde.py", HERE/"matched_cases.py", HERE/"cases.py")
    emit({"kind": "metadata", "frozen_run": not (args.smoke or args.case or args.seed), "cases": cases, "seeds": seeds,
          "load_average_at_start": os.getloadavg(), "inputs_sha256": {file.name: digest(file) for file in sources},
          "julia": julia_version, "neuralpde": julia_plan["neuralpde"], "optim": julia_plan["optim"], "nexde": runtime})
    errors = 0
    with TemporaryDirectory(prefix="nexde-neuralpde-lbfgs-") as directory:
        path = Path(directory)
        for i, case in enumerate(cases):
            for j, seed in enumerate(seeds):
                methods = ("nexde-native", "neuralpde-native")
                if (i + j) % 2:
                    methods = methods[::-1]
                runs, grads = {}, {}
                for method in methods:
                    print(f"{case} / {seed} / {method}", file=sys.stderr, flush=True)
                    started = perf_counter()
                    if method == "nexde-native":
                        trial, grad = nexde_trial(args, env, case, seed, path)
                    else:
                        trial, grad = julia_trial(args, env, catalog[case], seed, path, plan)
                    row = {"kind": "result", "case": case, "seed": seed, "method": method,
                           "process_wall_s": trial.pop("reported_optimizer_wall_s", perf_counter() - started), **trial}
                    errors += row["status"] != "ok"
                    runs[method], grads[method] = row, grad
                    emit(row)
                    if row["status"] == "ok" and not args.smoke:
                        if method == "nexde-native":
                            audit_trial(row, plan)
                        else:
                            audit_julia(row, plan)
                a, b = (runs[m] for m in ("nexde-native", "neuralpde-native"))
                g, h = (grads[m] for m in ("nexde-native", "neuralpde-native"))
                start = {}
                if g is not None and h is not None:
                    start = {"loss_relative_difference": abs(a["initial_loss"] / b["initial_loss"] - 1),
                             "gradient_relative_l2": float(np.linalg.norm(g - h) / np.linalg.norm(h))}
                emit({"kind": "pair", "case": case, "initial_match": start,
                      **assess_pair(a, b, [start] if start else [], plan)})
    emit({"kind": "complete", "trials": len(cases) * len(seeds) * 2, "errors": errors})
    return int(errors != 0)


if __name__ == "__main__":
    config = json.loads(PLAN.read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--julia", type=Path, required=True)
    parser.add_argument("--project", type=Path, default=LOCK)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=360.)
    parser.add_argument("--seed", type=int, choices=config["seeds"])
    parser.add_argument("--case", choices=config["cases"])
    parser.add_argument("--smoke", action="store_true")
    raise SystemExit(run(parser.parse_args(), config, json.loads(JULIA_PLAN.read_text())))
