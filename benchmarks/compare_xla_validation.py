"""Measure installed XLA prediction end-to-end on the four large CPU workloads."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

import compare_nexde as comparison
from experimental_mlx_queue import verify_python
from summarize_nexde import read_records, suite, suite_markdown


CASES = ("poisson2d-4096", "poisson2d-8192", "heat1d-4096", "heat1d-8192")
CANDIDATE = "nexde-xla"
PREVIOUS = "nexde-xla-dev8"
CONTROLS = ("jax-jvp", "jax-jet-ad", "pinnx")
SUITE = comparison.FROZEN.with_name("target_suite.json")


def trial(python, method, case, seed, gradient, timeout):
    route = CANDIDATE if method == PREVIOUS else method
    command = [str(python), str(Path(comparison.__file__)), "--worker", "--device", "cpu",
               "--method", route, "--case", case, "--seed", str(seed), "--gradient", str(gradient)]
    start = perf_counter()
    try:
        run = subprocess.run([*command, "--started", repr(start)], text=True, capture_output=True, timeout=timeout)
        if run.returncode:
            raise RuntimeError(f"exit code {run.returncode}\n{run.stderr[-4000:]}")
        row = json.loads(run.stdout)
    except (subprocess.TimeoutExpired, RuntimeError, ValueError) as error:
        row = {"status": "error", "reason": str(error)}
    return {"kind": "result", "device": "cpu", "method": method, "case": case, "seed": seed,
            "process_wall_s": perf_counter()-start, **row}


def summarize(path, markdown):
    records = read_records(path)
    cases = set(records[0]["cases"])
    original = json.loads(SUITE.read_text())
    manifest = {**original, "cases": [spec for spec in original["cases"] if spec["name"] in cases]}
    roster = lambda manifest, device, spec: ("pinnfit-xla", (), CONTROLS, "jax-jvp")
    if cases != set(CASES):
        raise ValueError("record does not contain the frozen large CPU workloads")
    rows = [r for r in records if r["kind"] != "pair" or r["comparator"] != PREVIOUS]
    result = suite(rows, base=manifest, roster_for=roster)
    print(suite_markdown(result) if markdown else json.dumps(result, indent=2, allow_nan=False))


def run(args):
    config = json.loads(comparison.FROZEN.read_text())
    specs = {r["name"]: r for r in json.loads(SUITE.read_text())["cases"]}
    candidate, reference = [[str(Path(x).absolute()) for x in getattr(args, name)]
                            for name in ("candidate", "reference")]
    methods = (CANDIDATE, PREVIOUS, *CONTROLS)
    paths = (Path(__file__), Path(comparison.__file__), SUITE, comparison.FROZEN,
             *[SUITE.with_name(name) for name in ("target_cases.py", "matched_cases.py", "matched_adapters.py",
                                                 "cases.py", "pinnx_control.py", "summarize_matched.py")])
    comparison.emit({"kind": "metadata", "device": "cpu", "cases": CASES, "seeds": config["seeds"],
                     "methods": methods, "frozen_run": True, "library": None, "wheel": Path(candidate[1]).name,
                     "wheel_sha256": verify_python(*candidate), "reference_wheel_sha256": verify_python(*reference),
                     "versions": comparison._versions(("nexde", "numpy", "jax", "jaxlib", "pinnx")),
                     "scope": "four prior frozen large CPU cases and held-out targets",
                     "inputs_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}})
    total = errors = 0
    with TemporaryDirectory(prefix="nexde-xla-validation-") as scratch:
        gradient = Path(scratch)/"gradient.npy"
        for case_index, case in enumerate(CASES):
            for seed_index, seed in enumerate(config["seeds"]):
                offset = (case_index+seed_index) % len(methods)
                order = methods[offset:]+methods[:offset]
                if seed_index % 2:
                    order = order[::-1]
                results, directions = {}, {}
                for method in order:
                    environment = reference if method == PREVIOUS else candidate
                    row = trial(environment[0], method, case, seed, gradient, args.timeout)
                    results[method] = row
                    if row["status"] == "ok":
                        directions[method] = np.load(gradient, allow_pickle=False)
                    else:
                        errors += 1
                    total += 1
                    comparison.emit(row)
                for method in (PREVIOUS, *CONTROLS):
                    comparison.emit(comparison._pair(results[CANDIDATE], results[method], directions,
                                                     specs[case], config))
    comparison.emit({"kind": "complete", "trials": total, "errors": errors})
    return int(errors != 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", nargs=2, metavar=("PYTHON", "WHEEL"))
    parser.add_argument("--reference", nargs=2, metavar=("PYTHON", "WHEEL"))
    parser.add_argument("--timeout", type=float, default=180.)
    parser.add_argument("--summarize", type=Path)
    parser.add_argument("--markdown", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        summarize(args.summarize, args.markdown)
        return 0
    if not args.candidate or not args.reference or args.timeout <= 0:
        parser.error("supply both wheel environments and a positive timeout")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
