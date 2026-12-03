"""Pair installed readout wheels with identical model and update budgets."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))

import compare_nexde as matched  # noqa: E402
from compare_representative_schedules import GPU_DRIVER, Run  # noqa: E402


CASES = {"clamped-beam": 8, "caputo": 2, "condition-bundle": 12, "inverse-field": 20, "index1-dae": 12}
SEEDS = (99707, 99709, 99713)


def worker():
    import matched_adapters

    default_arm, default_emit = matched._arm, matched.emit
    digest = hashlib.sha256()
    metrics = {}

    def build(method, case, device, dtype, controls, rates):
        make_trainer = matched_adapters.Trainer

        def readout(model, terms, **options):
            return make_trainer(model, terms, **{**options, "optimizer": "readout", "compile": device == "cuda"})

        matched_adapters.Trainer = readout
        try:
            arm, peak = default_arm("nexde", case, device, dtype, controls, rates)
        finally:
            matched_adapters.Trainer = make_trainer
        prediction = arm.prediction

        def fit(steps, rate):
            for label, count in (("readout_first_s", 1), ("warm_s", steps-1)):
                start = perf_counter()
                arm.trainer.fit(count)
                metrics[label] = perf_counter() - start
            metrics["accepted_updates"] = arm.trainer._readout.accepted

        def checked_prediction(points):
            values, coefficients = prediction(points)
            digest.update(values.tobytes())
            return values, coefficients

        arm.fit, arm.prediction = fit, checked_prediction
        return arm, peak

    def emit(row):
        default_emit({**row, **metrics, "held_out_predictions_sha256": digest.hexdigest()})

    matched._arm, matched.emit = build, emit
    return matched.main()


def verify(python, wheel):
    program = (
        "import json, platform, sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); "
        "from compare_nexde import verify_wheel, _versions; "
        "print(json.dumps({'wheel_sha256': verify_wheel(Path(sys.argv[2])), "
        "'python': platform.python_version(), "
        "'versions': _versions(['nexde', 'numpy', 'mlx', 'jax', 'jaxlib'])}))"
    )
    return json.loads(subprocess.check_output(
        [str(python), "-I", "-c", program, str(HERE), str(wheel)], text=True, timeout=30))


def installed_trial(python, run, label, case, seed, gradient):
    # The matched worker starts its clock before each fresh interpreter launch.
    executable = sys.executable
    sys.executable = str(python)
    try:
        return matched._trial(run, label, case, seed, gradient)
    finally:
        sys.executable = executable


def replay(args):
    import numpy as np

    config = json.loads(matched.FROZEN.read_text())
    target = HERE / "target_suite.json"
    specs = {row["name"]: row for row in json.loads(target.read_text())["cases"]}
    arms = {"reference": args.reference, "candidate": args.candidate}
    environments = {label: verify(*files) for label, files in arms.items()}
    base, new = environments["reference"], environments["candidate"]
    if base["python"] != new["python"] or any(base["versions"][k] != new["versions"][k]
                                              for k in base["versions"] if k != "nexde"):
        raise RuntimeError("the two installed wheels must use matching interpreter and runtime versions")
    selected_gpu = runpy.run_path(str(GPU_DRIVER))["physical_gpu"]() if args.device == "cuda" else None
    driver = Path(__file__).resolve()
    sources = (driver, Path(matched.__file__), matched.FROZEN, target,
               HERE/"matched_adapters.py", HERE/"target_cases.py", GPU_DRIVER)
    matched.emit({"kind": "metadata", "scope": "affine readout wheel comparison", "frozen_run": False,
                  "device": args.device, "platform": platform.platform(), "selected_gpu": selected_gpu,
                  "cases": CASES, "seeds": SEEDS, "environments": environments,
                  "inputs_sha256": {str(path.relative_to(HERE)): hashlib.sha256(path.read_bytes()).hexdigest()
                                    for path in sources}})
    matched.__file__ = str(driver)
    errors = trials = 0
    with TemporaryDirectory(prefix="nexde-readout-wheels-") as directory:
        for i, (case, steps) in enumerate(CASES.items()):
            for j, seed in enumerate(SEEDS):
                order = tuple(arms) if (i+j)%2 == 0 else tuple(reversed(arms))
                rows, directions = {}, {}
                for label in order:
                    python, wheel = arms[label]
                    run = Run(args.device, wheel, args.timeout, dev_steps=steps)
                    gradient = Path(directory)/(label + ".npy")
                    row = installed_trial(python, run, label, case, seed, gradient)
                    if row["status"] == "ok":
                        directions[label] = np.load(gradient, allow_pickle=False)
                    else:
                        errors += 1
                    trials += 1
                    rows[label] = row
                    matched.emit(row)
                candidate, reference = rows["candidate"], rows["reference"]
                same_fit = all(key in candidate and candidate[key] == reference.get(key)
                               for key in ("initial_loss", "final_loss", "validation", "held_out_predictions_sha256"))
                paired = matched._pair(candidate, reference, directions, specs[case], config)
                matched.emit({**paired, "identical_observed_fit": same_fit})
    matched.emit({"kind": "complete", "trials": trials, "errors": errors})
    return int(bool(errors))


def main():
    if "--worker" in sys.argv:
        return worker()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "metal", "cuda"), required=True)
    parser.add_argument("--reference", type=Path, nargs=2, metavar=("PYTHON", "WHEEL"), required=True)
    parser.add_argument("--candidate", type=Path, nargs=2, metavar=("PYTHON", "WHEEL"), required=True)
    parser.add_argument("--timeout", type=float, default=120.)
    args = parser.parse_args()
    if args.timeout <= 0 or any(not path.is_absolute() for path in (*args.reference, *args.candidate)):
        parser.error("use a positive timeout and absolute interpreter and wheel paths")
    return replay(args)


if __name__ == "__main__":
    os.environ.update(MLX_ENABLE_TF32="0", NVIDIA_TF32_OVERRIDE="0", CUDA_CACHE_DISABLE="1",
                      PYTORCH_ENABLE_MPS_FALLBACK="0", JAX_ENABLE_COMPILATION_CACHE="false",
                      XLA_PYTHON_CLIENT_PREALLOCATE="false", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    raise SystemExit(main())
