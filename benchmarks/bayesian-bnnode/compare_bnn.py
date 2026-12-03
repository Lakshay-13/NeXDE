"""Paired installed-solver timing for the analytic Bayesian inverse ODE."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
from statistics import median
import subprocess
import sys
from time import perf_counter

import numpy as np

from compare_nexde import verify_wheel
from score_moments import assess


SEEDS = ((106451, 106471), (106453, 106487), (106459, 106501))
MINIMUM_ESS = 100


def effective_sample_size(values):
    width = int(len(values) ** .5)
    count = len(values) // width
    batches = np.asarray(values[:count * width]).reshape(count, width)
    variance = float(np.var(batches, ddof=1))
    mean_variance = float(np.var(batches.mean(axis=1), ddof=1))
    if variance <= 0:
        return 0.
    return float(min(len(values), len(values) * variance / max(width * mean_variance, np.finfo(float).tiny)))


def metrics(row, spec):
    result = assess(row, spec)
    ess = [effective_sample_size(values) for values in (row["coefficient"], *row["fields"])]
    passed = result["qualified"] and min(ess) >= MINIMUM_ESS and row.get("nonfinite", 0) == 0
    return {**result, "batch_means_ess": ess, "qualified": bool(passed)}


def trial(command, artifact, timeout):
    if sys.platform != "darwin":
        raise RuntimeError("this memory-qualified trial uses macOS /usr/bin/time")
    clock = perf_counter()
    proc = subprocess.run(["/usr/bin/time", "-l", *command], timeout=timeout, check=True, capture_output=True)
    elapsed = perf_counter() - clock
    report = proc.stderr.decode(errors="replace")
    memory = re.search(r"^\s*(\d+)\s+maximum resident set size", report, re.MULTILINE)
    if memory is None:
        raise RuntimeError("the trial did not report its peak resident memory")
    artifact.write_bytes(proc.stdout)
    raw = json.loads(proc.stdout)
    return raw, elapsed, int(memory[1]), hashlib.sha256(proc.stdout).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", required=True, type=Path)
    parser.add_argument("--julia", required=True, type=Path)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--timeout", default=180., type=float)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("timeout must be positive")
    args.raw.mkdir(exist_ok=False)
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "1"
    os.environ.update(JAX_ENABLE_COMPILATION_CACHE="false", JULIA_NUM_PRECOMPILE_TASKS="1")
    root = Path(__file__).resolve().parent
    scenario = root / "matched.json"
    spec = json.loads(scenario.read_text())
    wheel = verify_wheel(args.wheel)
    python = (sys.executable, str(root / "probe_nexde.py"), str(scenario))
    julia = (str(args.julia), "--startup-file=no", "--threads=1", f"--project={args.project}",
             str(root / "probe_bnn.jl"), str(scenario))
    arms = {"neuralpde": (julia, ()), "nexde-cpu": (python, ("--device", "cpu")),
            "nexde-cpu-xla": (python, ("--device", "cpu-xla"))}
    files = (scenario, root / "probe_nexde.py", root / "probe_bnn.jl", root / "score_moments.py",
             Path(__file__), args.project / "Project.toml", args.project / "Manifest.toml")
    print(json.dumps({"kind": "metadata", "scope": "frozen paired CPU benchmark", "arms": tuple(arms),
                      "seeds": SEEDS, "precision": "float64", "minimum_batch_means_ess": MINIMUM_ESS,
                      "maximum_sd_relative_error": .15, "maximum_mean_error_in_sd": .15,
                      "wheel_sha256": wheel, "platform": platform.platform(),
                      "processor": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"],
                                                           text=True, timeout=10).strip(),
                      "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}},
                     allow_nan=False), flush=True)
    reports = {}
    for index, (seed, warm_seed) in enumerate(SEEDS):
        order = tuple(arms)
        order = order[index:] + order[:index]
        fresh_order = order if index % 2 == 0 else order[::-1]
        for clock, now in (("fresh", fresh_order), ("warm", fresh_order[::-1])):
            for arm in now:
                command, options = arms[arm]
                seeds = (str(seed),) if clock == "fresh" else (str(seed), str(warm_seed))
                name = f"{arm}-{clock}-{seed}.json"
                raw, elapsed, peak, digest = trial([*command, *seeds, *options], args.raw / name, args.timeout)
                measured = raw if clock == "fresh" else raw["warm"]
                expected = seed if clock == "fresh" else warm_seed
                if measured["seed"] != expected or measured["retained"] + measured["warmup"] != spec["transitions"]:
                    raise RuntimeError("benchmark arm returned a different transition plan")
                row = {"kind": "result", "arm": arm, "clock": clock, "pair_seed": seed,
                       "seed": expected, "elapsed_s": elapsed if clock == "fresh" else measured["solve_s"],
                       "process_s": elapsed, "rss_bytes": peak, "sample_artifact": name,
                       "sample_sha256": digest, **metrics(measured, spec)}
                row["versions"] = {key: measured[key] for key in ("julia", "neuralpde", "advancedhmc", "nexde")
                                   if key in measured}
                reports[arm, clock, seed] = row
                print(json.dumps(row, allow_nan=False), flush=True)
    for arm in ("nexde-cpu", "nexde-cpu-xla"):
        for clock in ("fresh", "warm"):
            timings = []
            for seed, _ in SEEDS:
                candidate, control = reports[arm, clock, seed], reports["neuralpde", clock, seed]
                qualified = candidate["qualified"] and control["qualified"]
                ratio = candidate["elapsed_s"] / control["elapsed_s"]
                if qualified:
                    timings.append(ratio)
                print(json.dumps({"kind": "pair", "arm": arm, "clock": clock, "pair_seed": seed,
                                  "qualified": qualified, "time_ratio": ratio}, allow_nan=False), flush=True)
            print(json.dumps({"kind": "median", "arm": arm, "clock": clock, "qualified": len(timings),
                              "planned": len(SEEDS), "ratio": median(timings) if timings else None}), flush=True)
    print(json.dumps({"kind": "complete", "trials": len(reports)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
