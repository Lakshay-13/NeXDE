"""Screen CUDA graph encoder settings with an identical installed NeXDE wheel."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from compare_nexde import FROZEN, HERE, _pair, emit, verify_wheel

CASES = ("inverse-diffusion", "poisson2d-8192", "heat1d-8192", "clamped-beam", "caputo")
SEEDS = (94421, 94439, 94447)
SETTINGS = {
    "default": {},
    "nodes256": {"MLX_MAX_OPS_PER_BUFFER": "256"},
    "nodes512": {"MLX_MAX_OPS_PER_BUFFER": "512"},
    "direct": {"MLX_USE_CUDA_GRAPHS": "0"},
}


def run(args):
    manifest = HERE / "target_suite.json"
    driver = HERE / "compare_nexde.py"
    config = json.loads(FROZEN.read_text())
    specs = {spec["name"]: spec for spec in json.loads(manifest.read_text())["cases"]}
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
           "MLX_ENABLE_TF32": "0", "NVIDIA_TF32_OVERRIDE": "0", "CUDA_CACHE_DISABLE": "1"}
    for name in ("MLX_MAX_OPS_PER_BUFFER", "MLX_MAX_MB_PER_BUFFER", "MLX_USE_CUDA_GRAPHS"):
        env.pop(name, None)
    name = env["CUDA_VISIBLE_DEVICES"]
    hardware = subprocess.check_output(
        ["nvidia-smi", "--id", name, "--query-gpu=name,driver_version,utilization.gpu", "--format=csv,noheader"],
        text=True, timeout=10,
    ).strip()
    files = (Path(__file__), driver, FROZEN, manifest, HERE / "matched_adapters.py", HERE / "target_cases.py")
    emit({"kind": "metadata", "device": "cuda", "gpu": hardware, "cases": CASES, "seeds": SEEDS,
          "configuration": SETTINGS, "wheel_sha256": verify_wheel(args.wheel), "version": version("nexde"),
          "mlx": version("mlx"), "file_sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in files}})
    errors = 0
    for case_index, case in enumerate(CASES):
        for seed_index, seed in enumerate(SEEDS):
            arms = tuple(SETTINGS)
            pivot = (case_index + seed_index) % len(arms)
            order = arms[pivot:] + arms[:pivot]
            if seed_index % 2:
                order = order[::-1]
            with TemporaryDirectory() as directory:
                trials, gradients = {}, {}
                for setting in order:
                    gradient = Path(directory, setting + ".npy")
                    cmd = [sys.executable, str(driver), "--worker", "--method", "nexde", "--device", "cuda",
                           "--case", case, "--seed", str(seed), "--gradient", str(gradient)]
                    start = perf_counter()
                    result = subprocess.run([*cmd, "--started", repr(start)], env={**env, **SETTINGS[setting]},
                                            capture_output=True, text=True, timeout=90)
                    if result.returncode == 0:
                        row = json.loads(result.stdout)
                        gradients[setting] = np.load(gradient, allow_pickle=False)
                    else:
                        errors += 1
                        row = {"status": "error", "reason": result.stderr[-2500:]}
                    row.update(kind="result", method=setting, device="cuda", case=case, seed=seed)
                    trials[setting] = row
                    emit(row)
                for setting in arms[1:]:
                    emit(_pair(trials[setting], trials["default"], gradients, specs[case], config))
    emit({"kind": "complete", "errors": errors})
    return int(errors != 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    sys.exit(run(parser.parse_args()))
