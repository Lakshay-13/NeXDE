"""Measure a 4,096-point CUDA fit with an empty MLX kernel cache for each fresh process."""

import argparse
import hashlib
import json
from pathlib import Path
import os
from tempfile import TemporaryDirectory

import numpy as np

from compare_nexde import FROZEN, HERE, _pair, _trial, _versions, emit, verify_wheel


CASE = "heat1d-4096"
SEEDS = (81761, 81769, 81773)
METHODS = ("nexde", "mlx-ad", "mlx-jet-ad")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=300.)
    args = parser.parse_args()
    args.device, args.dev_steps = "cuda", None
    settings = json.loads(FROZEN.read_text())
    target = HERE/"target_suite.json"
    spec = next(case for case in json.loads(target.read_text())["cases"] if case["name"] == CASE)
    os.environ["CUDA_CACHE_DISABLE"] = "1"
    paths = (Path(__file__), FROZEN, target, HERE/"compare_nexde.py")
    emit({"kind": "metadata", "device": args.device, "cases": [CASE], "seeds": SEEDS,
          "methods": METHODS, "wheel_sha256": verify_wheel(args.wheel), "frozen_run": True,
          "mlx_cache": "new empty directory for each fit", "driver_compute_cache": "disabled",
          "versions": _versions(("nexde", "numpy", "mlx", "mlx-cuda-12", "mlx-cuda-13")),
          "inputs_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}})
    old_cache = os.environ.get("MLX_PTX_CACHE_DIR")
    errors = 0
    try:
        for index, seed in enumerate(SEEDS):
            order = METHODS[index:] + METHODS[:index]
            samples, directions = {}, {}
            for method in order:
                with TemporaryDirectory(prefix="nexde-cold-cuda-") as location:
                    cache = Path(location)/"kernel-cache"
                    cache.mkdir()
                    os.environ["MLX_PTX_CACHE_DIR"] = str(cache.resolve())
                    gradient = Path(location)/"initial.npy"
                    row = _trial(args, method, CASE, seed, gradient)
                    samples[method] = row
                    if row["status"] == "ok":
                        directions[method] = np.load(gradient, allow_pickle=False)
                    else:
                        errors += 1
                    emit(row)
            for control in METHODS[1:]:
                emit(_pair(samples["nexde"], samples[control], directions, spec, settings))
    finally:
        if old_cache is None:
            os.environ.pop("MLX_PTX_CACHE_DIR", None)
        else:
            os.environ["MLX_PTX_CACHE_DIR"] = old_cache
    emit({"kind": "complete", "trials": len(SEEDS)*len(METHODS), "errors": errors})
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
