"""Compare installed GPU readout paths on fixed scalar PINN workloads."""

import argparse
import ctypes
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import UUID

CASES = ("poisson2d-8192", "heat1d-8192", "clamped-beam", "caputo", "inverse-diffusion")
SEEDS = (94421, 94439, 94447)


def physical_gpu():
    selector = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    expected = UUID(selector.removeprefix("GPU-"))
    if selector != f"GPU-{expected}":
        raise ValueError("CUDA_VISIBLE_DEVICES must select one GPU by its full UUID")
    driver = ctypes.CDLL("libcuda.so.1")
    count, device = ctypes.c_int(), ctypes.c_int()
    actual = (ctypes.c_ubyte * 16)()
    for method, inputs in (("cuInit", (0,)), ("cuDeviceGetCount", (ctypes.byref(count),)),
                           ("cuDeviceGet", (ctypes.byref(device), 0)),
                           ("cuDeviceGetUuid", (ctypes.byref(actual), device))):
        status = getattr(driver, method)(*inputs)
        if status:
            raise RuntimeError(f"{method} failed with CUDA status {status}")
    if count.value != 1 or UUID(bytes=bytes(actual)) != expected:
        raise RuntimeError("the CUDA runtime did not select the requested physical GPU")
    return subprocess.check_output(["nvidia-smi", "--id", selector, "--query-gpu=name,driver_version",
                                    "--format=csv,noheader"], text=True, timeout=10).strip()


def run(args):
    driver = args.driver.resolve()
    sys.path.insert(0, str(driver.parent))
    from compare_nexde import _pair, emit
    from matched_targets import roster

    import numpy as np

    cfg_path = driver.with_name("nexde_compare.json")
    suite_path = driver.with_name("target_suite.json")
    cfg = json.loads(cfg_path.read_text())
    suite = json.loads(suite_path.read_text())
    specs = {spec["name"]: spec for spec in suite["cases"]}
    cases = ("inverse-diffusion",) if args.strict_inverse else CASES
    seeds = tuple(cfg["seeds"]) if args.frozen or args.strict_inverse else SEEDS
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1",
           "NVIDIA_TF32_OVERRIDE": "0", "MLX_ENABLE_TF32": "0", "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
           "CUDA_CACHE_DISABLE": "1", "JAX_ENABLE_COMPILATION_CACHE": "false", "PYTORCH_ENABLE_MPS_FALLBACK": "0"}
    env.pop("PYTHONPATH", None)
    physical = physical_gpu() if args.device == "cuda" else None
    releases = {"candidate": args.candidate, "release": args.release}
    verification = ("import sys; from pathlib import Path; sys.path.insert(0,sys.argv[1]); "
                    "from compare_nexde import verify_wheel; print(verify_wheel(Path(sys.argv[2])))")
    wheels = {name: subprocess.check_output([python, "-I", "-c", verification, str(driver.parent), wheel],
                                             text=True, env=env, timeout=30).strip()
              for name, (python, wheel) in releases.items()}
    sources = (Path(__file__), driver, cfg_path, suite_path,
               *(driver.with_name(name) for name in ("target_cases.py", "matched_cases.py", "matched_adapters.py",
                                                       "pinnx_control.py", "summarize_matched.py")))
    emit({"kind": "metadata", "device": args.device, "platform": platform.platform(), "gpu": physical,
          "cases": cases, "seeds": seeds, "controls": args.controls, "strict_inverse": args.strict_inverse,
          "frozen": args.frozen, "reverse_order": args.reverse_order,
          "wheel_sha256": wheels, "mlx": version("mlx"), "numpy": version("numpy"),
          "file_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in sources}})
    errors = 0
    for i, case in enumerate(cases):
        refs = roster(suite, args.device, specs[case])[2] if args.controls else ()
        methods = [*releases, *refs]
        for j, seed in enumerate(seeds):
            start = (i+j) % len(methods)
            order = methods[start:] + methods[:start]
            if bool(j % 2) != args.reverse_order:
                order.reverse()
            trials, directions = {}, {}
            with TemporaryDirectory(prefix="nexde-readout-match-") as directory:
                for method in order:
                    python, _ = releases.get(method, args.release)
                    gradient = Path(directory)/f"{method}.npy"
                    upstream = "nexde" if method in releases else method
                    command = [python, "-I", "-c", "import runpy,sys; p=sys.argv.pop(1); sys.path.insert(0,p.rsplit('/',1)[0]); runpy.run_path(p,run_name='__main__')",
                               str(driver), "--worker", "--device", args.device, "--case", case,
                               "--seed", str(seed), "--method", upstream, "--gradient", str(gradient)]
                    begin = perf_counter()
                    try:
                        trial = subprocess.run([*command, "--started", repr(begin)], timeout=args.timeout,
                                               env=env, text=True, capture_output=True)
                        if trial.returncode:
                            raise RuntimeError(trial.stderr[-3800:])
                        row = json.loads(trial.stdout)
                        directions[method] = np.load(gradient, allow_pickle=False)
                    except (RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
                        errors += 1
                        row = {"status": "error", "reason": str(error)}
                    row.update(kind="result", method=method, case=case, seed=seed, device=args.device)
                    trials[method] = row
                    emit(row)
                for left, right in (("candidate", "release"), *(("candidate", method) for method in refs),
                                    *(("release", method) for method in refs)):
                    emit(_pair(trials[left], trials[right], directions, specs[case], cfg))
    emit({"kind": "complete", "errors": errors})
    return int(errors != 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--driver", type=Path, required=True)
    parser.add_argument("--device", choices=("metal", "cuda"), required=True)
    parser.add_argument("--release", nargs=2, metavar=("PYTHON", "WHEEL"), required=True)
    parser.add_argument("--candidate", nargs=2, metavar=("PYTHON", "WHEEL"), required=True)
    parser.add_argument("--controls", action="store_true")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--strict-inverse", action="store_true")
    scope.add_argument("--frozen", action="store_true", help="run the original three scored seeds")
    parser.add_argument("--reverse-order", action="store_true")
    parser.add_argument("--timeout", type=float, default=180.)
    raise SystemExit(run(parser.parse_args()))
