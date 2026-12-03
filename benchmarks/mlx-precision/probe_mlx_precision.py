"""Replay full-float32 NeXDE and compiled MLX using two installed wheels."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np


SEEDS = (93119, 93131)
CONTROLS = {
    "poisson2d-4096": "mlx-ad",
    "heat1d-4096": "mlx-ad",
    "inverse-diffusion": "mlx-ad",
    "clamped-beam": "mlx-jet-ad",
    "caputo": "mlx-ad",
}


def checked_environment(python, wheel, driver, env):
    code = """
from importlib.metadata import version
from pathlib import Path
import json
import sys
sys.path.insert(0, sys.argv[1])
from compare_nexde import verify_wheel
print(json.dumps(dict(python=sys.version.split()[0], numpy=version('numpy'), mlx=version('mlx'),
                      wheel_sha256=verify_wheel(Path(sys.argv[2])))))
"""
    return json.loads(subprocess.check_output(
        [python, "-c", code, str(driver.parent), wheel], env=env, text=True, timeout=30
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver", type=Path)
    parser.add_argument("device", choices=("metal", "cuda"))
    parser.add_argument("old_python")
    parser.add_argument("old_wheel")
    parser.add_argument("new_python")
    parser.add_argument("new_wheel")
    args = parser.parse_args()
    source = args.driver.parent
    sys.path.insert(0, str(source))
    from compare_nexde import _pair, emit

    protocol = source/"nexde_compare.json"
    workload = source/"target_suite.json"
    cfg = json.loads(protocol.read_text())
    specs = {s["name"]: s for s in json.loads(workload.read_text())["cases"]}
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "VECLIB_MAXIMUM_THREADS": "1", "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
           "CUDA_CACHE_DISABLE": "1", "JAX_ENABLE_COMPILATION_CACHE": "0", "PYTORCH_ENABLE_MPS_FALLBACK": "0"}
    for key in ("PYTHONPATH", "MLX_ENABLE_TF32", "NVIDIA_TF32_OVERRIDE"):
        env.pop(key, None)
    full = {**env, "MLX_ENABLE_TF32": "0", "NVIDIA_TF32_OVERRIDE": "0"}
    old = checked_environment(args.old_python, args.old_wheel, args.driver, full)
    new = checked_environment(args.new_python, args.new_wheel, args.driver, env)
    for key in ("python", "numpy", "mlx"):
        if old[key] != new[key]:
            raise ValueError(f"paired runtime versions differ for {key}: {old[key]}, {new[key]}")
    emit(dict(kind="metadata", device=args.device, dtype="float32", cases=CONTROLS, seeds=SEEDS,
              qualification="development seeds", steps=cfg["steps"], old=old, new=new,
              hashes={file.name: sha256(file.read_bytes()).hexdigest()
                      for file in (args.driver, protocol, workload, Path(__file__))}))

    errors = 0
    with TemporaryDirectory(prefix="nexde-scoped-float32-") as tmp:
        for number, (name, control) in enumerate(CONTROLS.items()):
            for seed in SEEDS:
                methods = [("environment", args.old_python, "nexde", full),
                           ("scoped", args.new_python, "nexde", env),
                           ("compiled-mlx", args.old_python, control, full)]
                random.Random(seed + number).shuffle(methods)
                trials, gradients = {}, {}
                for label, python, method, settings in methods:
                    gradient = Path(tmp)/(label + ".npy")
                    command = [python, str(args.driver), "--worker", "--device", args.device, "--case", name,
                               "--seed", str(seed), "--method", method, "--gradient", str(gradient)]
                    start = perf_counter()
                    try:
                        run = subprocess.run([*command, "--started", repr(start)], capture_output=True, text=True,
                                             timeout=120, env=settings)
                        if run.returncode:
                            raise RuntimeError(run.stderr[-3000:])
                        result = json.loads(run.stdout)
                        gradients[label] = np.load(gradient, allow_pickle=False)
                    except (RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
                        result = {"status": "error", "error": str(error)}
                        errors += 1
                    trial = dict(kind="result", device=args.device, case=name, seed=seed, method=label,
                                 implementation=method, process_wall_s=perf_counter()-start, **result)
                    trials[label] = trial
                    emit(trial)
                for other in ("environment", "compiled-mlx"):
                    emit(_pair(trials["scoped"], trials[other], gradients, specs[name], cfg))
    emit(dict(kind="complete", errors=errors))
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
