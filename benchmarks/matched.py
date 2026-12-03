"""Run the frozen expanded suite from an installed pinnfit wheel."""

import argparse
from contextlib import redirect_stdout
import hashlib
from importlib.metadata import PackageNotFoundError, distribution, version
import json
from pathlib import Path
import os
import platform
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile


START = perf_counter()
HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "matched_suite.json"
PACKAGES = ("pinnfit", "numpy", "mlx", "torch", "jax", "jaxlib", "deepxde", "neurodiffeq")

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                 "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")
os.environ.update(DDE_BACKEND="pytorch", MLX_ENABLE_TF32="0", NVIDIA_TF32_OVERRIDE="0",
                  PYTHONDONTWRITEBYTECODE="1")


def emit(data):
    print(json.dumps(data, allow_nan=False), flush=True)


def package_versions():
    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def verify_wheel(path: Path):
    installed = distribution("pinnfit")
    with ZipFile(path) as wheel:
        files = [name for name in wheel.namelist() if name.startswith(("pinnfit/", "pinnrun/"))
                 and not name.endswith("/")]
        if not files or any(wheel.read(name) != installed.locate_file(name).read_bytes() for name in files):
            raise ValueError("the installed pinnfit package does not match the supplied wheel")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def worker(args, manifest, spec):
    with redirect_stdout(sys.stderr):
        import numpy as np

        import pinnfit
        from matched_adapters import build
        from matched_cases import make_case

        if (HERE.parent / "src") in Path(pinnfit.__file__).resolve().parents and not args.allow_source:
            raise RuntimeError("the frozen suite requires an installed wheel")
        if version("pinnfit") != pinnfit.__version__:
            raise RuntimeError("pinnfit import and installed distribution versions differ")
        array_runtime = None
        if args.method in ("deepxde", "neurodiffeq", "pinnfit-torch-compiled"):
            import torch
            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
            torch.set_float32_matmul_precision("highest")
            if args.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
                array_runtime = torch.cuda.max_memory_allocated
        elif args.device in ("metal", "cuda"):
            import mlx.core as mx
            mx.reset_peak_memory()
            array_runtime = mx.get_peak_memory
        imports = perf_counter() - START

        before_setup = perf_counter()
        case = make_case(spec, args.seed, args.device)
        expected_dtype = manifest["platforms"][args.device]["dtype"]
        arm = build(args.method, case, args.device, expected_dtype)
        arm.synchronize()
        loss, gradients = arm.initial()
        arm.synchronize()
        initial_grad = np.concatenate([g.ravel() for g in gradients]).astype(np.float64)
        if not np.isfinite(loss) or not np.isfinite(initial_grad).all():
            raise FloatingPointError("nonfinite initial loss or gradient")
        setup = perf_counter() - before_setup

        steps = manifest["steps"] if args.steps is None else args.steps
        cursor, learning_rate = 0, 0.
        rates = dict(manifest["learning_rates"])
        times, validation = [], []
        while cursor < steps:
            learning_rate = rates.get(cursor, learning_rate)
            batch = min(manifest["batch_updates"], steps - cursor)
            begin = perf_counter()
            arm.fit(batch, learning_rate)
            arm.synchronize()
            times.append(perf_counter()-begin)
            cursor += batch
            if cursor % 100 == 0 or cursor == steps:
                validation_start = perf_counter()
                actual, coefficients = arm.prediction(case.validation)
                arm.synchronize()
                actual = actual.astype(np.float64)
                deltas = np.linalg.norm(actual-case.reference, axis=0)
                norms = np.linalg.norm(case.reference, axis=0)
                field = float(np.linalg.norm(deltas) / np.linalg.norm(norms))
                relative_fields = (deltas / norms).tolist()
                error = {name: abs(coefficients[name]/value-1)
                         for name, value in case.coefficient_reference.items()}
                validation.append({"updates": cursor, "field_relative_l2": field, "field_relative_by_component": relative_fields,
                                   "coefficient_relative_error": error,
                                   "seconds": perf_counter()-validation_start})
        total = perf_counter()-START
        bytes_device = array_runtime() if array_runtime is not None else None
        bytes_host = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform != "darwin":
            bytes_host *= 1024
        np.save(args.gradient, initial_grad, allow_pickle=False)
    emit({"status": "ok", "field_limit": spec["field_error"], "coefficient_limit": spec.get("coefficient_error"),
          "interior_points": spec["points"], "train_rows": sum(len(t.points) for t in case.terms),
          "widths": case.widths, "dtype": expected_dtype, "steps": steps, "initial_loss": loss,
          "total_s": total, "warm_s": sum(times[1:]), "first_batch_s": times[0], "setup_s": setup,
          "import_s": imports, "validation": validation, "host_peak_rss_bytes": bytes_host,
          "device_peak_allocated_bytes": bytes_device})


def metadata(args, manifest, methods):
    if args.device == "cuda":
        probe = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,compute_cap", "--format=csv,noheader"],
            check=True, capture_output=True, text=True, timeout=10)
        gpu = probe.stdout.strip().splitlines()
    else:
        gpu = None
    if sys.platform == "darwin":
        cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    else:
        cpu = platform.processor()
    files = (MANIFEST, HERE / "cases.py", HERE / "adapters.py", HERE / "matched_cases.py",
             HERE / "matched_adapters.py", Path(__file__))
    return {"kind": "metadata", "platform": args.device, "machine": platform.platform(),
            "cpu": cpu, "gpu_inventory": gpu, "cpu_threads": 1, "start_load_average": os.getloadavg(),
            "python": platform.python_version(), "versions": package_versions(), "methods": methods,
            "frozen_manifest": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
            "wheel_sha256": verify_wheel(args.wheel) if args.wheel is not None else None,
            "frozen_run": not any((args.cases, args.seeds, args.methods, args.steps, args.allow_source)),
            "seeds": args.seeds or manifest["seeds"], "cases": args.cases or [row["name"] for row in manifest["cases"]]}


def trial(args, method, spec, seed, gradient):
    command = [sys.executable, str(Path(__file__)), "--worker", "--device", args.device,
               "--method", method, "--case", spec["name"], "--seed", str(seed), "--gradient", str(gradient)]
    if args.steps is not None:
        command += ["--steps", str(args.steps)]
    if args.allow_source:
        command.append("--allow-source")
    start = perf_counter()
    try:
        process = subprocess.run(command, text=True, capture_output=True, timeout=args.timeout)
        if process.returncode:
            raise RuntimeError(f"exit {process.returncode}\n{process.stderr[-5000:]}")
        content = json.loads(process.stdout)
    except (subprocess.TimeoutExpired, RuntimeError, json.JSONDecodeError) as error:
        content = {"status": "error", "reason": str(error)}
    return {"kind": "result", "platform": args.device, "case": spec["name"], "seed": seed, "method": method,
            "process_wall_s": perf_counter()-start, **content}


def run(args, manifest):
    import numpy as np
    from matched_adapters import allowed

    setting = manifest["platforms"][args.device]
    roster = [setting["candidate"], *setting["diagnostics"], *setting["comparators"]]
    methods = args.methods or roster
    if any(method not in roster for method in methods) or len(set(methods)) != len(methods):
        raise ValueError(f"methods must be distinct and in {roster}")
    selected = args.cases or [spec["name"] for spec in manifest["cases"]]
    by_name = {spec["name"]: spec for spec in manifest["cases"]}
    if any(case not in by_name for case in selected) or len(set(selected)) != len(selected):
        raise ValueError("unknown or repeated benchmark case")
    emit(metadata(args, manifest, methods))
    counts = {"ok": 0, "error": 0}
    standard = "jax-jvp" if args.device == "cpu" else "mlx-ad"
    for seed in args.seeds or manifest["seeds"]:
        for index, name in enumerate(selected):
            spec = by_name[name]
            eligible = [m for m in methods if allowed(m, spec, setting)]
            order = list(eligible)
            np.random.default_rng(seed + 11711*index).shuffle(order)
            with TemporaryDirectory(prefix="pinnfit-matched-") as directory:
                rows = {}
                gradients = {}
                for method in order:
                    path = Path(directory) / (method + ".npy")
                    row = trial(args, method, spec, seed, path)
                    rows[method] = row
                    counts[row["status"]] += 1
                    if row["status"] == "ok":
                        gradients[method] = np.load(path, allow_pickle=False)
                reference = next((control for control in (standard, "mlx-ad-eager", setting["candidate"])
                                  if control in gradients), None)
                for method, row in rows.items():
                    if method in gradients and reference in gradients:
                        expected = gradients[reference]
                        loss = rows[reference]["initial_loss"]
                        row["initial_control"] = reference
                        row["initial_loss_difference"] = abs(row["initial_loss"]-loss) / max(abs(loss), 1e-300)
                        row["initial_gradient_difference"] = float(np.linalg.norm(gradients[method]-expected)
                                                                   / max(np.linalg.norm(expected), 1e-300))
                    emit(row)
    emit({"kind": "complete", **counts, "end_load_average": os.getloadavg()})
    return int(counts["error"] > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "metal", "cuda"), required=True)
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--steps", type=int, help="development-only shorter run")
    parser.add_argument("--timeout", type=int, default=240, help="timeout per fresh-process trial")
    parser.add_argument("--wheel", type=Path, help="verify and record this installed wheel")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--method", help=argparse.SUPPRESS)
    parser.add_argument("--case", help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--gradient", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--allow-source", action="store_true", help="allow a development run from source")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    if args.timeout < 1 or (args.steps is not None and args.steps < 1):
        parser.error("timeout and steps must be positive")
    if args.worker:
        spec = next(row for row in manifest["cases"] if row["name"] == args.case)
        worker(args, manifest, spec)
        return 0
    if args.wheel is None and not any((args.cases, args.seeds, args.methods, args.steps, args.allow_source)):
        parser.error("a frozen run requires --wheel pointing to the installed wheel")
    return run(args, manifest)


if __name__ == "__main__":
    raise SystemExit(main())
