"""Replay the periodic Fourier fit from two installed wheels."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

import compare_device_sharing as shared


PANELS = {
    "cpu-xla": ("single", "shared", "jax-single", "jax-shared"),
    "metal": ("single", "mlx-single"),
    "cuda-xla": ("single", "jax-single"),
}
DEPENDENCIES = ("nexde", "numpy", "jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda13-plugin",
                "mlx", "mlx-cuda-12", "mlx-cuda-13")


def installed(python, wheel, expected):
    script = (
        "import json, sys; from pathlib import Path; "
        "from compare_nexde import verify_wheel, _versions; "
        "print(json.dumps({'sha256': verify_wheel(Path(sys.argv[1])), 'versions': _versions(sys.argv[2:])}))"
    )
    report = json.loads(subprocess.check_output(
        [python, "-c", script, str(wheel), *DEPENDENCIES], cwd=shared.HERE.parent, text=True, timeout=30))
    if report["versions"]["nexde"] != expected:
        raise ValueError(f"{python} must run installed NeXDE {expected}")
    return {"wheel": wheel.name, **report}


def configure(device):
    os.environ.pop("PYTHONPATH", None)
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1",
                      MKL_NUM_THREADS="1", BLIS_NUM_THREADS="1", JAX_ENABLE_COMPILATION_CACHE="false",
                      CUDA_CACHE_DISABLE="1", XLA_PYTHON_CLIENT_PREALLOCATE="false", NVIDIA_TF32_OVERRIDE="0",
                      MLX_ENABLE_TF32="0", PYTORCH_ENABLE_MPS_FALLBACK="0")
    if device == "cpu-xla":
        os.environ.update(JAX_PLATFORMS="cpu",
                          XLA_FLAGS="--xla_force_host_platform_device_count=2 --xla_cpu_multi_thread_eigen=false")
    if device == "cuda-xla":
        gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not gpu.startswith("GPU-") or "," in gpu:
            raise ValueError("select one authorized GPU UUID with CUDA_VISIBLE_DEVICES")
        os.environ["JAX_PLATFORMS"] = "cuda"
        return subprocess.check_output(
            ["nvidia-smi", "-i", gpu, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            text=True, timeout=10).strip()
    return None


def measure(args, method, side, dtype, seed, gradient):
    edition, placement = method.split("-", 1)
    python = args.baseline_python if edition == "dev62" else sys.executable
    arm = f"native-{placement}" if edition in ("dev62", "dev63") else method
    started = perf_counter()
    command = [python, shared.__file__, "--worker", "--device", args.device, "--arm", arm, "--side", str(side),
               "--dtype", dtype, "--seed", str(seed), "--gradient", str(gradient), "--started", repr(started)]
    if args.smoke:
        command.append("--smoke")
    try:
        run = subprocess.run(command, capture_output=True, text=True, timeout=args.timeout)
        if run.returncode:
            raise RuntimeError(run.stderr[-4500:])
        result = json.loads(run.stdout)
    except (ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        result = {"status": "error", "reason": str(error)}
    return {"kind": "result", "device": args.device, "case": f"grid-{side}-{dtype}", "side": side, "seed": seed,
            "method": method, "process_wall_s": perf_counter()-started, **result}


def suite(args):
    gpu = configure(args.device)
    candidate = installed(sys.executable, args.wheel, "0.9.4.dev63")
    prior = installed(args.baseline_python, args.baseline_wheel, "0.9.4.dev62")
    if any(candidate["versions"][name] != prior["versions"][name] for name in DEPENDENCIES[1:]):
        raise ValueError("both installs need identical array and accelerator dependency versions")

    placements = tuple(arm for arm in PANELS[args.device] if "-" not in arm)
    controls = tuple(arm for arm in PANELS[args.device] if "-" in arm)
    arms = tuple(f"{edition}-{placement}" for placement in placements for edition in ("dev62", "dev63")) + controls
    dtype = "float64" if args.device == "cpu-xla" else "float32"
    cases = [(side, dtype) for side in (16, 32, 48)]
    if args.device == "cpu-xla":
        cases.append((32, "float32"))
    seeds = shared.base.SEEDS
    if args.smoke:
        cases, seeds = cases[:1], seeds[:1]
    paths = (Path(__file__), Path(shared.__file__), shared.HERE/"compare.py", shared.HERE/"LINEAR_TRUNK_PLAN.md",
             *(shared.HERE.parent/name for name in ("compare_nexde.py", "matched_targets.py", "summarize_matched.py")))
    shared.emit({"kind": "metadata", "device": args.device, "system": platform.platform(), "gpu": gpu,
                 "load_average": os.getloadavg(), "cases": cases, "seeds": seeds, "arms": arms,
                 "frozen_run": not args.smoke, "precision_checks": {**shared.ACCURACY, **shared.MATCH},
                 "dev63": candidate, "dev62": prior, "inputs_sha256": {
                     path.name: sha256(path.read_bytes()).hexdigest() for path in paths}})

    errors = 0
    qualified = 0
    pairs = 0
    with TemporaryDirectory(prefix="nexde-fourier-linear-") as directory:
        for index, (side, dtype) in enumerate(cases):
            for seed in seeds:
                order = list(arms)
                random.Random(seed+index).shuffle(order)
                rows, directions = {}, {}
                for arm in order:
                    gradient = Path(directory)/f"{arm}.npy"
                    rows[arm] = result = measure(args, arm, side, dtype, seed, gradient)
                    shared.emit(result)
                    if result["status"] == "ok":
                        directions[arm] = np.load(gradient, allow_pickle=False)
                    else:
                        errors += 1
                for placement in placements:
                    for control in (f"dev62-{placement}", *controls):
                        pair = shared._pair(rows[f"dev63-{placement}"], rows[control], directions,
                                            shared.ACCURACY, shared.MATCH, require_observed=True)
                        shared.emit(pair)
                        pairs += 1
                        passed = (pair.get("initial_matched") and pair.get("same_updates")
                                  if args.smoke else pair["qualified"])
                        qualified += bool(passed)
    shared.emit({"kind": "complete", "trials": len(seeds)*len(cases)*len(arms), "errors": errors,
                 "pairs": pairs, "qualified": qualified})
    return bool(errors or (args.smoke and qualified != pairs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=PANELS, required=True)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--baseline-wheel", type=Path, required=True)
    parser.add_argument("--baseline-python", required=True)
    parser.add_argument("--timeout", type=float, default=360)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.wheel = args.wheel.absolute()
    args.baseline_wheel = args.baseline_wheel.absolute()
    args.baseline_python = os.path.abspath(args.baseline_python)
    return suite(args)


if __name__ == "__main__":
    raise SystemExit(main())
