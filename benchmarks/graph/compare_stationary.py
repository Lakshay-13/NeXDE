"""Replay two installed releases on the frozen beam and inverse-field problems."""

from argparse import ArgumentParser
from pathlib import Path
import json
import os
import subprocess
import sys
from time import perf_counter

from compare_graph import emit
from compare_lbfgs_workflows import CASES, SEEDS


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=("cpu", "metal", "cuda-mlx"))
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--old-python", type=Path, required=True)
    parser.add_argument("--old-wheel", type=Path, required=True)
    args = parser.parse_args()

    env = {
        **os.environ, "OPENBLAS_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1",
        "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "NVIDIA_TF32_OVERRIDE": "0",
        "MLX_ENABLE_TF32": "0", "CUDA_CACHE_DISABLE": "1",
    }
    env.pop("PYTHONPATH", None)
    worker = Path(__file__).with_name("compare_lbfgs_workflows.py")
    versions = (("dev22", args.old_python, args.old_wheel), ("dev23", sys.executable, args.wheel))
    failed = False
    for case in CASES:
        for index, seed in enumerate(SEEDS):
            ordered = versions if index % 2 == 0 else reversed(versions)
            for label, python, wheel in ordered:
                command = [python, worker, "worker", args.device, wheel, "--case", case, "--seed", str(seed)]
                description = dict(label=label, case=case, seed=seed, device=args.device)
                try:
                    process = subprocess.run(
                        command, capture_output=True, text=True, check=True,
                        env=dict(env, NEXDE_GRAPH_START=str(perf_counter())), timeout=120,
                    )
                    record = json.loads(process.stdout.strip().splitlines()[-1])
                except (subprocess.SubprocessError, IndexError, ValueError) as error:
                    failed = True
                    emit(dict(description, status="error", detail=getattr(error, "stderr", None) or str(error)))
                else:
                    emit(dict(record, label=label))
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
