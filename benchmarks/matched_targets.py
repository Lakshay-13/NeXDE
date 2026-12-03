"""Pair installed PINN solvers at fixed training budgets and independent held-out targets."""

import argparse
from contextlib import redirect_stdout
from importlib.metadata import PackageNotFoundError, version
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from matched import START, emit, verify_wheel


HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "target_suite.json"
FROZEN_FILES = (MANIFEST, HERE / "target_cases.py", HERE / "pinnx_control.py", Path(__file__),
                HERE / "summarize_targets.py", HERE / "matched_adapters.py", HERE / "matched_cases.py",
                HERE / "cases.py", HERE / "matched.py", HERE / "summarize_matched.py")
LIMITS = {"float64": (1e-10, 2e-9), "float32": (1e-5, 3e-5)}
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


def roster(manifest, device, case):
    platform_config = manifest["platforms"][device]
    compiled_cpu = manifest["compiled_cpu"]
    cpu_large = device == "cpu" and case["points"] >= compiled_cpu["minimum_points"]
    candidate = "pinnfit-xla" if cpu_large else "pinnfit"
    diagnostics = ("pinnfit",) if cpu_large else (
        ("pinnfit-xla",) if device == "cpu" and case["name"] in compiled_cpu["diagnostic_cases"] else ())
    if device == "metal" and case["name"] == "clamped-beam":
        platform_config = manifest["metal_beam"]
    return candidate, diagnostics, platform_config["references"], platform_config["anchor"]


def within_target(check, spec):
    return (check["field_relative_l2"] <= spec["field_error"]
            and max(check["field_relative_by_component"]) <= spec["field_error"]
            and ("coefficient_error" not in spec or
                 (check["coefficient_relative_error"] and
                  max(check["coefficient_relative_error"].values()) <= spec["coefficient_error"])))


def host_peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def worker(args, manifest, spec, *, case_factory=None, arm_factory=None):
    with redirect_stdout(sys.stderr):
        import numpy as np

        from matched_adapters import build
        from target_cases import target_case

        device_peak = lambda: None
        if args.method == "pinnx":
            from pinnx_control import PINNxFit
            import pinnx
        elif args.device != "cpu":
            import mlx.core as mx
            if not mx.is_available(mx.Device(mx.gpu)):
                raise RuntimeError(f"{args.device} is unavailable through MLX")
            mx.reset_peak_memory()
            device_peak = mx.get_peak_memory
        elif args.method.endswith("xla") or args.method.startswith("jax"):
            import jax
        imports = perf_counter() - START
        case = (target_case if case_factory is None else case_factory)(spec, args.seed, args.device)
        dtype = manifest["platforms"][args.device]["dtype"]
        if args.method == "pinnx":
            arm = PINNxFit(case, args.device, dtype, manifest["learning_rates"])
            if args.device == "cuda":
                device_peak = lambda: arm.jax.devices()[0].memory_stats()["peak_bytes_in_use"]
        elif arm_factory is None:
            arm = build(args.method, case, args.device, dtype)
        else:
            arm = arm_factory(args.method, case, args.device, dtype)
        arm.synchronize()
        loss, gradients = arm.initial()
        arm.synchronize()
        gradient = np.concatenate([x.ravel() for x in gradients]).astype(np.float64)
        if not np.isfinite(loss) or not np.isfinite(gradient).all():
            raise FloatingPointError("initial loss and gradient must be finite")
        setup = perf_counter() - START - imports

        steps = args.steps or manifest["steps"]
        cursor, rate, hit = 0, 0., None
        rates = dict(manifest["learning_rates"])
        timing, validation = [], []
        field_norm = np.linalg.norm(case.reference)
        component_norm = np.linalg.norm(case.reference, axis=0)
        while cursor < steps:
            rate = rates.get(cursor, rate)
            batch = min(manifest["batch_updates"], steps - cursor)
            start = perf_counter()
            arm.fit(batch, rate)
            arm.synchronize()
            timing.append(perf_counter() - start)
            cursor += batch
            if cursor % manifest["validation_every"] and cursor != steps:
                continue
            start = perf_counter()
            result, coefficients = arm.prediction(case.validation)
            arm.synchronize()
            if str(result.dtype) != dtype:
                raise RuntimeError(f"prediction dtype {result.dtype} differs from declared {dtype}")
            delta = result.astype(np.float64) - case.reference
            check = {"updates": cursor, "field_relative_l2": float(np.linalg.norm(delta)/field_norm),
                     "field_relative_by_component": (np.linalg.norm(delta, axis=0)/component_norm).tolist(),
                     "coefficient_relative_error": {name: abs(coefficients[name]/value - 1)
                                                    for name, value in case.coefficient_reference.items()},
                     "seconds": perf_counter() - start, "elapsed_s": perf_counter() - START}
            validation.append(check)
            if hit is None and within_target(check, spec):
                hit = {"elapsed_s": check["elapsed_s"], "updates": cursor,
                       "host_peak_rss_bytes": host_peak(), "device_peak_allocated_bytes": device_peak()}
        total = perf_counter() - START
        np.save(args.gradient, gradient, allow_pickle=False)
    emit({"status": "ok", "actual_device": args.device, "dtype": dtype, "steps": steps,
          "widths": case.widths, "train_rows": sum(len(term.points) for term in case.terms),
          "initial_loss": loss, "import_s": imports, "setup_s": setup, "total_s": total,
          "warm_s": sum(timing[1:]), "first_batch_s": timing[0], "batch_s": timing, "validation": validation,
          "time_to_target": hit, "host_peak_rss_bytes": host_peak(), "device_peak_allocated_bytes": device_peak()})


def trial(args, method, case, seed, path, *, script=Path(__file__)):
    command = [sys.executable, str(script), "--worker", "--device", args.device, "--method", method,
               "--case", case, "--seed", str(seed), "--gradient", str(path)]
    if args.steps:
        command += ["--steps", str(args.steps)]
    beginning = perf_counter()
    try:
        job = subprocess.run(command, text=True, capture_output=True, timeout=args.timeout)
        if job.returncode:
            raise RuntimeError(f"exit {job.returncode}: {job.stderr[-4500:]}")
        row = json.loads(job.stdout)
    except (RuntimeError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
        row = {"status": "error", "reason": str(exc)}
    return {"kind": "result", "case": case, "seed": seed, "method": method,
            "process_wall_s": perf_counter() - beginning, **row}


def run(args, manifest, cases):
    import numpy as np

    if not args.wheel:
        raise ValueError("supply the installed pinnfit wheel with --wheel")
    for package, required in (("pinnx", "0.0.4"), ("jax", "0.10.2"), ("numpy", "2.4.6")):
        if args.device != "metal" and version(package) != required:
            raise ValueError(f"{package} {required} is required for matched runs")
    gpu = None
    if args.device == "cuda":
        result = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,compute_cap",
                                 "--format=csv,noheader"], check=True, capture_output=True, text=True, timeout=15)
        gpu = result.stdout.strip().splitlines()
        if not gpu:
            raise RuntimeError("the CUDA suite requires a visible live NVIDIA card")
    versions = {}
    for package in ("pinnfit", "pinnx", "numpy", "jax", "jaxlib", "mlx", "brainstate", "braintools", "saiunit"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    seeds = args.seeds or manifest["seeds"]
    emit({"kind": "metadata", "platform": args.device, "machine": platform.platform(), "gpu_inventory": gpu,
          "python": platform.python_version(), "versions": versions, "start_load_average": os.getloadavg(),
          "seeds": seeds, "cases": [spec["name"] for spec in cases], "wheel_sha256": verify_wheel(args.wheel),
          "frozen_run": not any((args.cases, args.seeds, args.methods, args.steps)),
          "files": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in FROZEN_FILES}})
    errors = 0
    for spec in cases:
        name = spec["name"]
        candidate, diagnostics, controls, anchor = roster(manifest, args.device, spec)
        methods = [candidate, *diagnostics, *controls]
        if args.methods:
            methods = [method for method in methods if method in {*args.methods, anchor}]
        for seed in seeds:
            order = np.random.default_rng(seed + cases.index(spec)*11261).permutation(methods)
            with TemporaryDirectory(prefix="pinnfit-target-") as temp:
                directory = Path(temp)
                rows, arrays = {}, {}
                for method in order:
                    path = directory / f"{method}.npy"
                    rows[method] = trial(args, method, name, seed, path)
                    if rows[method]["status"] == "ok":
                        arrays[method] = np.load(path, allow_pickle=False)
                    else:
                        errors += 1
                if anchor in arrays:
                    ref, ref_loss = arrays[anchor], rows[anchor]["initial_loss"]
                    for method, value in arrays.items():
                        rows[method]["initial_loss_difference"] = abs(rows[method]["initial_loss"]/ref_loss - 1)
                        rows[method]["initial_gradient_difference"] = float(np.linalg.norm(value-ref)/np.linalg.norm(ref))
                        rows[method]["initial_anchor"] = anchor
                for method in order:
                    emit(rows[method])
    emit({"kind": "complete", "errors": errors, "end_load_average": os.getloadavg()})
    return 0 if not errors else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "metal", "cuda"), required=True)
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--case", help=argparse.SUPPRESS)
    parser.add_argument("--method", help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--gradient", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    cases = {spec["name"]: spec for spec in manifest["cases"]}
    if args.worker:
        worker(args, manifest, cases[args.case])
        return 0
    return run(args, manifest, [cases[name] for name in args.cases] if args.cases else list(cases.values()))


if __name__ == "__main__":
    raise SystemExit(main())
