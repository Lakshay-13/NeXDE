"""Development-only paired mesh screen with separate workers for each arm."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import subprocess
from time import perf_counter


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("driver", type=Path)
    cli.add_argument("platform", choices=("metal", "cuda"))
    cli.add_argument("reference_python")
    cli.add_argument("reference_wheel", type=Path)
    cli.add_argument("candidate_python")
    cli.add_argument("candidate_wheel", type=Path)
    args = cli.parse_args()
    spec = args.driver.with_name("suite.json")
    seeds = (50951, 81049)
    cases = ("triangles-1k", "triangles-5k")
    env = {**os.environ, "PYTORCH_ENABLE_MPS_FALLBACK": "0", "NVIDIA_TF32_OVERRIDE": "0",
           "MLX_ENABLE_TF32": "0", "CUDA_CACHE_DISABLE": "1", "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
           "TORCHINDUCTOR_FORCE_DISABLE_CACHES": "1", "JAX_ENABLE_COMPILATION_CACHE": "0",
           "OPENBLAS_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    env.pop("PYTHONPATH", None)
    arms = [("reference", args.reference_python, args.reference_wheel, "nexde"),
            ("candidate", args.candidate_python, args.candidate_wheel, "nexde"),
            ("mlx", args.reference_python, args.reference_wheel, "mlx")]
    print(json.dumps({"kind": "metadata", "platform": args.platform,
                      "seeds": seeds, "cases": cases,
                      "inputs_sha256": {file.name: sha256(file.read_bytes()).hexdigest()
                                        for file in (args.driver, spec, args.driver.with_name("mesh_workload.py"),
                                                     Path(__file__))}}, allow_nan=False), flush=True)
    errors = 0
    for index, case in enumerate(cases):
        for seed in seeds:
            order = arms.copy()
            random.Random(seed + index).shuffle(order)
            for label, python, wheel, method in order:
                command = [python, str(args.driver), "worker", args.platform, str(wheel),
                           "--spec", str(spec), "--case", case, "--seed", str(seed), "--method", method]
                start = perf_counter()
                try:
                    process = subprocess.run(command, text=True, capture_output=True, timeout=85,
                                             env={**env, "NEXDE_GRAPH_START": str(start)})
                    if process.returncode:
                        raise RuntimeError(process.stderr[-3500:] or f"exit code {process.returncode}")
                    result = json.loads(process.stdout.strip().splitlines()[-1])
                    if result["status"] != "ok":
                        raise RuntimeError(str(result))
                except (RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
                    errors += 1
                    result = {"status": "error", "message": str(error), "case": case, "seed": seed}
                result.update(arm=label, launch_wall_seconds=perf_counter()-start)
                print(json.dumps(result, allow_nan=False), flush=True)
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
