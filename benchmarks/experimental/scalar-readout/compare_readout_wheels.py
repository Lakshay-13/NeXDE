"""Pair the native scalar readout pullback with the earlier wheel and JAX."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

import compare_nexde as matched


CASES = ("poisson2d-4096", "poisson2d-8192", "heat1d-4096", "heat1d-8192")
SEEDS = (87581, 87583)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", nargs=2, required=True, metavar=("PYTHON", "WHEEL"))
    parser.add_argument("--candidate", nargs=2, required=True, metavar=("PYTHON", "WHEEL"))
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args()
    driver = Path(matched.__file__).resolve()
    target = matched.HERE / "target_suite.json"
    specs = {row["name"]: row for row in json.loads(target.read_text())["cases"]}
    config = json.loads(matched.FROZEN.read_text())
    reference, candidate = args.reference[0], args.candidate[0]
    hashes = []
    for python, wheel in (args.reference, args.candidate):
        verify = ("import json, sys; from pathlib import Path; from compare_nexde import verify_wheel, _versions; "
                  "print(json.dumps([verify_wheel(Path(sys.argv[1])), _versions(['numpy', 'jax', 'jaxlib', 'nexde'])]))")
        hashes.append(json.loads(subprocess.check_output(
            [python, "-c", verify, wheel], text=True, timeout=30,
            env=dict(os.environ, PYTHONPATH=str(matched.HERE)))))
    assert all(hashes[0][1][name] == hashes[1][1][name] for name in ("numpy", "jax", "jaxlib"))
    methods = (
        ("scalar-readout", candidate, "nexde"),
        ("previous-native", reference, "nexde"),
        ("jax-jvp", reference, "jax-jvp"),
    )
    matched.emit({
        "kind": "metadata", "scope": "development scalar-output CPU pullback",
        "frozen_run": False, "cases": CASES, "seeds": SEEDS,
        "reference": hashes[0], "candidate": hashes[1],
        "inputs_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                          for f in (Path(__file__), driver, matched.FROZEN, target)},
    })
    errors = trials = 0
    with TemporaryDirectory(prefix="nexde-cpu-readout-") as temporary:
        for index, case in enumerate(CASES):
            for j, seed in enumerate(SEEDS):
                offset = (index+j) % len(methods)
                order = methods[offset:] + methods[:offset]
                if j % 2:
                    order = order[::-1]
                rows, directions = {}, {}
                for label, python, method in order:
                    gradient = Path(temporary)/(label + ".npy")
                    start = perf_counter()
                    run = subprocess.run([python, str(driver), "--worker", "--device", "cpu", "--method", method,
                                          "--case", case, "--seed", str(seed), "--gradient", str(gradient),
                                          "--started", repr(start)], text=True, capture_output=True, timeout=args.timeout)
                    if run.returncode:
                        result = {"status": "error", "reason": run.stderr[-1800:]}
                        errors += 1
                    else:
                        result = json.loads(run.stdout)
                        directions[label] = np.load(gradient, allow_pickle=False)
                    row = dict(result, kind="result", method=label, case=case, seed=seed, device="cpu",
                               process_wall_s=perf_counter()-start)
                    rows[label] = row
                    matched.emit(row)
                    trials += 1
                for control in ("previous-native", "jax-jvp"):
                    matched.emit(matched._pair(rows["scalar-readout"], rows[control],
                                               directions, specs[case], config))
    matched.emit({"kind": "complete", "trials": trials, "errors": errors})
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
