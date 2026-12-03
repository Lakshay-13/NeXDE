"""Pair two installed wheels to screen CUDA static-coordinate binding."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
from statistics import median
import sys
from tempfile import TemporaryDirectory

import compare_nexde as matched
from compare_representative_schedules import GPU_DRIVER, READOUT_CASES, READOUT_METHOD
from compare_representative_schedules import REFINEMENT, Run, WARMUP, worker as scheduled_worker


SEEDS = (106381, 106391, 106397)
GATES = {"max_target_ratio": .965, "max_total_ratio": 1., "max_warm_ratio": 1.05,
         "require_all_accuracy_pairs": True}


def worker():
    case = sys.argv[sys.argv.index("--case") + 1]
    index = sys.argv.index("--method") + 1
    sys.argv[index] = READOUT_METHOD if case in READOUT_CASES else "nexde"
    return scheduled_worker()


def replay(args):
    import numpy as np

    legacy = matched.HERE / "experimental" / "joint-readout" / "compare_cache_wheels.py"
    reusable = runpy.run_path(str(legacy))
    clock_trial, verify = reusable["installed_trial"], reusable["verify"]
    paths = {"reference": args.reference, "candidate": args.candidate}
    versions = {arm: verify(*value) for arm, value in paths.items()}
    a, b = versions.values()
    if a["python"] != b["python"] or any(a["versions"][key] != b["versions"][key]
                                        for key in a["versions"] if key != "nexde"):
        raise RuntimeError("the installed wheel pair must share one Python and runtime version")
    if a["wheel_sha256"] == b["wheel_sha256"]:
        raise RuntimeError("the installed wheel pair must differ")
    target = matched.HERE / "target_suite.json"
    plan = json.loads(matched.FROZEN.read_text())
    cases = {spec["name"]: spec for spec in json.loads(target.read_text())["cases"]}
    source = Path(__file__).resolve()
    inputs = (source, Path(matched.__file__), matched.FROZEN, target,
              matched.HERE / "compare_representative_schedules.py",
              matched.HERE / "experimental" / "joint-readout" / "compare.py",
              matched.HERE / "target_cases.py", matched.HERE / "matched_adapters.py", legacy, GPU_DRIVER)
    gpu = runpy.run_path(str(GPU_DRIVER))["physical_gpu"]()
    matched.emit({"kind": "metadata", "scope": "development", "gpu": gpu, "gates": GATES,
                  "inverse_schedule": [WARMUP, REFINEMENT], "seeds": SEEDS, "cases": tuple(cases),
                  "wheel_environments": versions,
                  "inputs_sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in inputs}})
    matched.__file__ = str(source)
    pairs = []
    trials = errors = 0
    for i, (name, spec) in enumerate(cases.items()):
        for j, seed in enumerate(SEEDS):
            order = tuple(paths) if (i + j) % 2 == 0 else tuple(reversed(paths))
            with TemporaryDirectory(prefix="nexde-static-bind-") as temp:
                rows, gradients = {}, {}
                for label in order:
                    python, wheel = paths[label]
                    steps = WARMUP + REFINEMENT if name in READOUT_CASES else None
                    run = Run("cuda", wheel, args.timeout, dev_steps=steps)
                    gradient = Path(temp) / f"{label}.npy"
                    row = clock_trial(python, run, label, name, seed, gradient)
                    matched.emit(row)
                    trials += 1
                    rows[label] = row
                    if row["status"] == "ok":
                        gradients[label] = np.load(gradient, allow_pickle=False)
                    else:
                        errors += 1
                pair = matched._pair(rows["candidate"], rows["reference"], gradients, spec, plan)
                if len(gradients) == len(rows):
                    pair["setup_ratio"] = rows["candidate"]["setup_s"] / rows["reference"]["setup_s"]
                pairs.append(pair)
                matched.emit(pair)
    qualified = [row for row in pairs if row["qualified"] and row["target_qualified"]]
    ratios = {name: median(row[name] for row in qualified) if qualified else None
              for name in ("setup_ratio", "total_ratio", "warm_ratio", "target_ratio")}
    passed = bool(len(qualified) == len(pairs) and ratios["target_ratio"] <= GATES["max_target_ratio"]
                  and ratios["total_ratio"] <= GATES["max_total_ratio"]
                  and ratios["warm_ratio"] <= GATES["max_warm_ratio"])
    matched.emit({"kind": "complete", "trials": trials, "errors": errors, "pairs": len(pairs),
                  "qualified": len(qualified), "passed": passed, **ratios})
    return int(errors > 0)


def main():
    os.environ.update(MLX_ENABLE_TF32="0", NVIDIA_TF32_OVERRIDE="0", CUDA_CACHE_DISABLE="1",
                      JAX_ENABLE_COMPILATION_CACHE="false", XLA_PYTHON_CLIENT_PREALLOCATE="false",
                      OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    if "--worker" in sys.argv:
        return worker()
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("candidate", "reference"):
        parser.add_argument(f"--{name}", type=Path, nargs=2, metavar=("PYTHON", "WHEEL"), required=True)
    parser.add_argument("--timeout", type=float, default=90.)
    args = parser.parse_args()
    if args.timeout <= 0 or any(not path.is_absolute() for path in (*args.candidate, *args.reference)):
        parser.error("provide a positive timeout and absolute interpreter and wheel paths")
    return replay(args)


if __name__ == "__main__":
    raise SystemExit(main())
