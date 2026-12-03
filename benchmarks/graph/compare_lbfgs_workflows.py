"""Pair installed releases through solve on high-order and inverse L-BFGS workloads."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter

from compare_graph import ENTRY, digest, emit, verify_wheel


CASES = {
    "beam": {"rows": 4096, "field_target": .002, "coefficient_target": None},
    "inverse-field": {"rows": 2048, "field_target": .00003, "coefficient_target": .0001},
}
SEEDS = (19437, 42569, 70691)


def worker(args):
    import numpy as np
    from nexde import example, solve

    case = CASES[args.case]
    version = verify_wheel(args.wheel)
    dtype = "float64" if args.device == "cpu" else "float32"
    problem = example(args.case)
    if problem["training"]["optimizer"] != "lbfgs":
        raise ValueError("the frozen packaged workflow must use L-BFGS")
    fit = solve(problem, interior=case["rows"], validation=512, device=args.device, dtype=dtype, seed=args.seed)
    backend = fit.model.backend
    if backend.device != args.device or backend.dtype_name != dtype:
        raise ValueError("the requested device and precision are required")
    points = (np.arange(2049)+.5)/2049
    expected = (points**2*(1-points)**2)[:, None] if args.case == "beam" else np.stack(
        (points+points**2, 1+2*points), axis=1)
    actual = fit.predict(points[:, None])
    backend.synchronize()
    duration = perf_counter() - ENTRY
    relative_error = float(np.linalg.norm(actual.astype(np.float64)-expected)/np.linalg.norm(expected))
    coefficient_error = (None if case["coefficient_target"] is None else
                         abs(fit.report["coefficients"]["slope"]/2-1))
    target_met = relative_error <= case["field_target"]
    target_met &= coefficient_error is None or coefficient_error <= case["coefficient_target"]
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    emit(dict(status="ok", case=args.case, version=version, seed=args.seed, device=backend.device,
              precision=dtype, compiled=fit.trainer.compiled, points=case["rows"],
              validation_rows=len(points), fresh_seconds=duration, solver_seconds=fit.report["training_seconds"],
              objective_loss=fit.report["final_training_loss"], heldout_relative_l2=relative_error,
              coefficient_error=coefficient_error, target_met=target_met, process_peak_bytes=rss *
              (1 if sys.platform == "darwin" else 1024), wheel_sha256=digest(args.wheel),
              steps=fit.report["iterations"]))


def suite(args):
    if args.old_wheel is None or args.old_python is None:
        raise ValueError("suite mode needs both old-wheel and old-python")
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1", "OMP_NUM_THREADS": "1",
           "MKL_NUM_THREADS": "1", "NVIDIA_TF32_OVERRIDE": "0", "MLX_ENABLE_TF32": "0", "CUDA_CACHE_DISABLE": "1",
           "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
    env.pop("PYTHONPATH", None)
    paths = (("dev21", str(args.old_python), args.old_wheel), ("dev22", sys.executable, args.wheel))
    for case in CASES:
        for index, seed in enumerate(SEEDS):
            for label, python, wheel in paths[::1 if index % 2 == 0 else -1]:
                command = [python, __file__, "worker", args.device, str(wheel), "--case", case, "--seed", str(seed)]
                start = perf_counter()
                try:
                    process = subprocess.run(command, capture_output=True, text=True,
                                             env=dict(env, NEXDE_GRAPH_START=str(start)), timeout=120)
                except subprocess.TimeoutExpired:
                    emit(dict(status="error", case=case, seed=seed, device=args.device,
                              label=label, detail="120-second process timeout"))
                    continue
                if process.returncode:
                    emit(dict(status="error", case=case, seed=seed, device=args.device,
                              label=label, detail=process.stderr))
                else:
                    record = json.loads(process.stdout.strip().splitlines()[-1])
                    emit(dict(record, label=label))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("suite", "worker"))
    parser.add_argument("device", choices=("cpu", "metal", "cuda-mlx"))
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--old-python", type=Path)
    parser.add_argument("--old-wheel", type=Path)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    (suite if args.mode == "suite" else worker)(args)
