"""Attribute process fresh CUDA time for the installed matched benchmark arm."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

CASES = ("poisson1d", "heat1d-4096", "damped-oscillator", "clamped-beam",
         "caputo", "spherical-shell", "index1-dae")
SEEDS = (99757, 99767, 99773)


def worker(args):
    marks = {}

    def mark(name):
        marks[name] = perf_counter() - args.started

    mark("process")
    import numpy as np
    mark("numpy")
    from target_cases import target_case
    from matched_adapters import PublicFit
    mark("case_import")
    root = Path(os.environ["PYTHONPATH"])
    specs = json.loads((root / "target_suite.json").read_text())["cases"]
    spec = next(row for row in specs if row["name"] == args.case)
    case = target_case(spec, args.seed, "cuda")
    mark("case")
    import mlx.core as mx
    mark("mlx_import")
    if not mx.is_available(mx.Device(mx.gpu)) or mx.device_count(mx.gpu) != 1:
        raise RuntimeError("requires a single available CUDA device")
    mx.reset_peak_memory()
    mark("device_ready")
    fit = PublicFit(case, "cuda", "pinnfit", "float32")
    fit.synchronize()
    if fit.backend.device != "cuda-mlx":
        raise RuntimeError("expected CUDA MLX")
    mark("model_bind")
    initial, grads = fit.initial()
    fit.synchronize()
    mark("initial_gradient")
    if not np.isfinite(initial) or not all(np.isfinite(x).all() for x in grads):
        raise RuntimeError("nonfinite initial state")
    for label in ("first_50", "second_50", "third_50"):
        fit.fit(50, .003)
        fit.synchronize()
        mark(label)
    pred, _ = fit.prediction(case.validation)
    fit.synchronize()
    mark("predict")
    error = float(np.linalg.norm(pred.astype("float64") - case.reference) / np.linalg.norm(case.reference))
    print(json.dumps({"case": args.case, "seed": args.seed, "phase_ends_s": marks,
                      "initial_loss": initial, "relative_l2_after_150": error,
                      "peak_device_bytes": mx.get_peak_memory()}, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--started", type=float)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.started is not None:
        return worker(args)
    from importlib.metadata import version
    print(json.dumps({"kind": "metadata", "nexde": version("nexde"), "mlx": version("mlx"),
                      "cases": CASES, "seeds": SEEDS}), flush=True)
    for case in CASES:
        for seed in SEEDS:
            cmd = [sys.executable, str(Path(__file__)), "--case", case, "--seed", str(seed)]
            start = perf_counter()
            out = subprocess.run([*cmd, "--started", repr(start)], capture_output=True, text=True, timeout=90)
            if out.returncode:
                raise RuntimeError(out.stderr[-3500:])
            print(json.dumps({"kind": "result", **json.loads(out.stdout)}), flush=True)
    print(json.dumps({"kind": "complete", "trials": len(CASES)*len(SEEDS)}), flush=True)


if __name__ == "__main__":
    main()
