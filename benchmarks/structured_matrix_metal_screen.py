"""Compare eager and compiled Metal on the frozen small matrix workload."""
import argparse
from functools import partial
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import structured_matrix_benchmark as benchmark


SEEDS = (100791, 100801, 100803)
POINTS = 128
GATES = {"require_all_accuracy_pairs": True, "max_median_fresh_ratio": .85,
         "max_median_time_to_target_ratio": .85}


def run(args):
    import numpy as np

    source = Path(__file__).resolve()
    inputs = (source, Path(benchmark.__file__), source.parents[1] / "examples" / "structured_matrix_ode.py")
    assert f"nexde-{version('nexde')}-" in args.wheel.name
    benchmark.emit({"kind": "metadata", "device": "metal", "nexde": version("nexde"),
                    "mlx": version("mlx"), "wheel_sha256": sha256(args.wheel.read_bytes()).hexdigest(),
                    "workload": "complex isometry", "points": POINTS, "seeds": SEEDS,
                    "gates": GATES, "sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in inputs}})
    for i, seed in enumerate(SEEDS):
        results = {}
        methods = ("compiled", "eager") if i % 2 == 0 else ("eager", "compiled")
        for method in methods:
            cmd = [sys.executable, str(source), "--worker", "--method", method, "--seed", str(seed),
                   "--started", repr(perf_counter())]
            run = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=True)
            row = {"kind": "result", "seed": seed, "method": method, **json.loads(run.stdout)}
            benchmark.emit(row)
            results[method] = row
        benchmark.emit({"kind": "pair", "seed": seed, **benchmark.compare(results["eager"], results["compiled"], np)})
    benchmark.emit({"kind": "complete", "trials": len(SEEDS) * 2})


if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MLX_ENABLE_TF32="0")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--wheel", type=Path)
    cli.add_argument("--worker", action="store_true")
    cli.add_argument("--method", choices=("compiled", "eager"))
    cli.add_argument("--seed", type=int)
    cli.add_argument("--started", type=float)
    options = cli.parse_args()
    if options.worker:
        if options.method == "eager":
            import nexde
            nexde.Trainer = partial(nexde.Trainer, compile=False)
        options.method, options.points, options.device = "tensor", POINTS, "metal"
        benchmark.emit(benchmark.worker(options))
    else:
        run(options)
