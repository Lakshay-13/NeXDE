"""Compare the installed periodic Fourier fit on Apple Metal."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
from random import Random
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

import compare_device_sharing as shared
from compare_linear_trunk import DEPENDENCIES, configure, installed


CANDIDATE, BASELINE, CONTROL = "dev64-single", "dev63-single", "mlx-single"


def trial(args, method, side, seed, path):
    python = args.baseline_python if method == BASELINE else sys.executable
    arm = CONTROL if method == CONTROL else shared.SINGLE
    started = perf_counter()
    command = [python, shared.__file__, "--worker", "--device", "metal", "--arm", arm, "--side", str(side),
               "--dtype", "float32", "--seed", str(seed), "--gradient", str(path), "--started", repr(started)]
    if args.smoke:
        command.append("--smoke")
    try:
        run = subprocess.run(command, capture_output=True, text=True, timeout=180)
        if run.returncode:
            raise RuntimeError(run.stderr[-4500:])
        result = json.loads(run.stdout)
    except (ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        result = {"status": "error", "reason": str(error)}
    return {"kind": "result", "device": "metal", "case": f"grid-{side}-float32", "side": side, "seed": seed,
            "method": method, "process_wall_s": perf_counter() - started, **result}


def suite(args):
    configure("metal")
    candidate = installed(sys.executable, args.wheel, "0.9.4.dev64")
    baseline = installed(args.baseline_python, args.baseline_wheel, "0.9.4.dev63")
    if any(candidate["versions"][name] != baseline["versions"][name] for name in DEPENDENCIES[1:]):
        raise ValueError("both installs need identical array and accelerator dependency versions")
    cases = (16,) if args.smoke else (16, 32, 48, 64)
    seeds = shared.base.SEEDS[:1] if args.smoke else shared.base.SEEDS
    arms = (CANDIDATE, BASELINE, CONTROL)
    paths = (Path(__file__), Path(shared.__file__), shared.HERE/"compare.py", shared.HERE/"AFFINE_BASIS_PLAN.md",
             *(shared.HERE.parent/name for name in ("compare_nexde.py", "matched_targets.py", "summarize_matched.py")))
    shared.emit({"kind": "metadata", "device": "metal", "system": platform.platform(),
                 "load_average": os.getloadavg(), "cases": [(side, "float32") for side in cases],
                 "seeds": seeds, "arms": arms, "steps": 4 if args.smoke else shared.base.STEPS,
                 "frozen_run": not args.smoke, "precision_checks": {**shared.ACCURACY, **shared.MATCH},
                 "dev64": candidate, "dev63": baseline,
                 "inputs_sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in paths}})

    errors = pairs = qualified = 0
    with TemporaryDirectory(prefix="nexde-metal-affine-") as directory:
        for side in cases:
            for seed in seeds:
                order = list(arms)
                Random(seed+side).shuffle(order)
                rows, directions = {}, {}
                for method in order:
                    path = Path(directory)/f"{method}.npy"
                    rows[method] = row = trial(args, method, side, seed, path)
                    shared.emit(row)
                    if row["status"] == "ok":
                        directions[method] = np.load(path, allow_pickle=False)
                    else:
                        errors += 1
                for control in (BASELINE, CONTROL):
                    pair = shared._pair(rows[CANDIDATE], rows[control], directions,
                                        shared.ACCURACY, shared.MATCH, require_observed=True)
                    shared.emit(pair)
                    passed = pair.get("initial_matched") and pair.get("same_updates") if args.smoke else pair["qualified"]
                    qualified += bool(passed)
                    pairs += 1
    shared.emit({"kind": "complete", "trials": len(arms)*len(cases)*len(seeds), "errors": errors,
                 "pairs": pairs, "qualified": qualified})
    return bool(errors or (args.smoke and qualified != pairs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", required=True, type=Path)
    parser.add_argument("--baseline-wheel", required=True, type=Path)
    parser.add_argument("--baseline-python", required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.wheel, args.baseline_wheel = args.wheel.absolute(), args.baseline_wheel.absolute()
    args.baseline_python = os.path.abspath(args.baseline_python)
    raise SystemExit(suite(args))
