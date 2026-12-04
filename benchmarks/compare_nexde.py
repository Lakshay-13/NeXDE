"""Measure an installed nexde wheel with matched fixed-budget and accuracy clocks."""

import argparse
from contextlib import redirect_stdout
import hashlib
from importlib.metadata import PackageNotFoundError, distribution, version
import json
from pathlib import Path
import os
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

from matched import emit
from matched_targets import LIMITS, host_peak, roster, within_target
from summarize_matched import _matched_final_loss, _paired_ok, _same_updates


HERE = Path(__file__).resolve().parent
FROZEN = HERE / "nexde_compare.json"
os.environ.update(PYTORCH_ENABLE_MPS_FALLBACK="0", XLA_PYTHON_CLIENT_PREALLOCATE="false")


def verify_wheel(path):
    """Ensure the installed public and compatibility files came from the measured wheel."""
    installed = distribution("nexde")
    import nexde

    if Path(nexde.__file__).resolve() != installed.locate_file("nexde/__init__.py").resolve():
        raise RuntimeError("nexde was imported outside the installed wheel")
    if nexde.__version__ != installed.version:
        raise RuntimeError("nexde import and wheel versions differ")
    with ZipFile(path) as archive:
        names = [name for name in archive.namelist()
                 if name.startswith(("nexde/", "pinnfit/", "pinnrun/")) and not name.endswith("/")]
        if not any(name.startswith("nexde/") for name in names) or any(
                archive.read(name) != installed.locate_file(name).read_bytes() for name in names):
            raise RuntimeError("installed nexde package differs from the supplied wheel")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _arm(method, case, device, dtype, controls, rates):
    from matched_adapters import ArrayAD, PublicFit, PublishedFit

    peak = lambda: None
    if method == "pinnx":
        from pinnx_control import PINNxFit

        fit = PINNxFit(case, device, dtype, rates)
        if device == "cuda":
            peak = lambda: fit.jax.devices()[0].memory_stats().get("peak_bytes_in_use")
    elif method in controls:
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.set_float32_matmul_precision("highest")
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
            peak = torch.cuda.max_memory_allocated
        fit = PublishedFit(case, device, method)
        expected = "mps" if device == "metal" else device
        if any(value.device.type != expected or value.dtype != getattr(torch, dtype)
               for value in fit.solver.parameters):
            raise RuntimeError(f"{method} did not place all parameters on {expected}/{dtype}")
    else:
        if device != "cpu" and method != "nexde-cuda-torch":
            import mlx.core as mx

            if not mx.is_available(mx.Device(mx.gpu)):
                raise RuntimeError(f"MLX has no available {device} GPU")
            mx.reset_peak_memory()
            peak = mx.get_peak_memory
        if method.startswith("nexde"):
            routes = {"nexde": "pinnfit", "nexde-xla": "pinnfit-xla", "nexde-cuda-torch": "pinnfit-torch-compiled"}
            fit = PublicFit(case, device, routes[method], dtype)
            expected = {"cpu": "cpu", "metal": "metal", "cuda": "cuda-mlx"}[device]
            expected = {"nexde-xla": "cpu-xla", "nexde-cuda-torch": "cuda"}.get(method, expected)
            if fit.backend.device != expected or fit.backend.dtype_name != dtype:
                raise RuntimeError(f"nexde did not use {expected}/{dtype}")
            if expected == "cuda":
                fit.backend.xp.cuda.reset_peak_memory_stats()
                peak = fit.backend.xp.cuda.max_memory_allocated
        else:
            fit = ArrayAD(case, device, method, dtype)
    return fit, peak


def _worker(args, cfg, spec):
    with redirect_stdout(sys.stderr):
        import numpy as np

        from target_cases import target_case

        start = args.started
        case = target_case(spec, args.seed, args.device)
        dtype = "float64" if args.device == "cpu" else "float32"
        arm, peak = _arm(args.method, case, args.device, dtype, cfg["published_controls"], cfg["learning_rates"])
        arm.synchronize()
        initial, gradients = arm.initial()
        arm.synchronize()
        direction = np.concatenate([value.ravel() for value in gradients]).astype(np.float64)
        if not np.isfinite(initial) or not np.isfinite(direction).all():
            raise FloatingPointError("initial loss and parameter gradient must be finite")
        setup = perf_counter() - start
        steps = cfg["steps"] if args.dev_steps is None else args.dev_steps
        rates = dict(cfg["learning_rates"])
        norm = np.linalg.norm(case.reference, axis=0)
        cursor, rate, target = 0, 0., None
        times, validation = [], []
        while cursor < steps:
            rate = rates.get(cursor, rate)
            block = min(cfg["batch_updates"], steps - cursor)
            begin = perf_counter()
            arm.fit(block, rate)
            arm.synchronize()
            times.append(perf_counter() - begin)
            cursor += block
            if cursor % cfg["validation_every"] == 0 or cursor == steps:
                values, coefficients = arm.prediction(case.validation)
                arm.synchronize()
                error = np.linalg.norm(values.astype(np.float64) - case.reference, axis=0)
                row = {"updates": cursor, "field_relative_l2": float(np.linalg.norm(error) / np.linalg.norm(norm)),
                       "field_relative_by_component": (error / norm).tolist(),
                       "coefficient_relative_error": {name: abs(coefficients[name] / exact - 1)
                                                      for name, exact in case.coefficient_reference.items()}}
                validation.append(row)
                if target is None and within_target(row, spec):
                    target = {**row, "elapsed_s": perf_counter() - start}
        final_loss, _ = arm.initial()
        arm.synchronize()
        completed = getattr(arm, "completed_updates", None)
        if completed is not None and (type(completed) is not int or completed != steps):
            raise RuntimeError(f"{args.method} completed {completed} updates, expected {steps}")
        observed = {} if completed is None else {"observed_updates": completed}
        total = perf_counter() - start
        if not np.isfinite(final_loss):
            raise FloatingPointError("final loss must be finite")
        np.save(args.gradient, direction, allow_pickle=False)
    emit({"status": "ok", "dtype": dtype, "steps": steps, "widths": case.widths, "initial_loss": initial,
          "final_loss": final_loss, "total_s": total, "warm_s": sum(times[1:]), "first_block_s": times[0],
          "setup_s": setup, "block_times_s": times, "validation": validation, "time_to_target": target,
          "host_peak_rss_bytes": host_peak(), "device_peak_allocated_bytes": peak(), **observed})


def _trial(args, method, name, seed, filename, *, python=None):
    command = [python or sys.executable, str(Path(__file__)), "--worker", "--device", args.device, "--case", name,
               "--seed", str(seed), "--method", method, "--gradient", str(filename)]
    if args.dev_steps is not None:
        command.extend(("--dev-steps", str(args.dev_steps)))
    start = perf_counter()
    try:
        run = subprocess.run([*command, "--started", repr(start)], text=True, capture_output=True, timeout=args.timeout)
        if run.returncode:
            raise RuntimeError(f"exit code {run.returncode}\n{run.stderr[-4500:]}")
        row = json.loads(run.stdout)
    except (subprocess.TimeoutExpired, RuntimeError, ValueError) as error:
        row = {"status": "error", "reason": str(error)}
    return {"kind": "result", "device": args.device, "case": name, "seed": seed, "method": method,
            "process_wall_s": perf_counter() - start, **row}


def _pair(test, control, directions, spec, cfg, *, require_observed=False):
    import numpy as np

    a, b = test["method"], control["method"]
    result = {"kind": "pair", "device": test["device"], "case": test["case"], "seed": test["seed"],
              "candidate": a, "comparator": b, "qualified": False, "target_qualified": False}
    if test["status"] != "ok" or control["status"] != "ok":
        return result
    base = directions[b]
    loss_delta = abs(test["initial_loss"]/control["initial_loss"] - 1)
    grad_delta = float(np.linalg.norm(directions[a] - base) / np.linalg.norm(base))
    loss_tol, grad_tol = LIMITS[test["dtype"]]
    initial = loss_delta <= loss_tol and grad_delta <= grad_tol
    test_accuracy = within_target(test["validation"][-1], spec)
    control_accuracy = within_target(control["validation"][-1], spec)
    paired_accuracy = _paired_ok(test, control, cfg)
    same_updates = _same_updates(test, control, require_observed=require_observed)
    matched_loss = _matched_final_loss(test, control, cfg)
    matched_target = initial and test["time_to_target"] is not None and control["time_to_target"] is not None
    return {**result, "initial_loss_delta": loss_delta, "initial_gradient_delta": grad_delta, "initial_matched": initial,
            "candidate_within_accuracy": bool(test_accuracy), "comparator_within_accuracy": bool(control_accuracy),
            "paired_accuracy": bool(paired_accuracy),
            "same_updates": same_updates, "matched_final_loss": matched_loss,
            "qualified": bool(initial and test_accuracy and control_accuracy and paired_accuracy
                              and same_updates and matched_loss),
            "target_qualified": matched_target,
            "total_ratio": test["total_s"]/control["total_s"],
            "warm_ratio": test["warm_s"]/control["warm_s"] if control["warm_s"] else None,
            "target_ratio": (test["time_to_target"]["elapsed_s"]/control["time_to_target"]["elapsed_s"]
                             if matched_target else None)}


def _versions(names):
    versions = {}
    for name in names:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


def _run(args, cfg, full, specs):
    import numpy as np

    controls = cfg["published_controls"]
    cases = cfg["published_cases"] if args.library else [spec["name"] for spec in full["cases"]]
    if args.library:
        package, expected = controls[args.library]
        if version(package) != expected:
            raise RuntimeError(f"the direct comparison requires {package}=={expected}")
    if args.case is not None:
        if args.case not in cases:
            raise ValueError(f"case must be one of {cases}")
        cases = [args.case]
    seeds = cfg["seeds"] if args.seed is None else [args.seed]
    if args.device == "cuda":
        gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,compute_cap",
                                       "--format=csv,noheader"], text=True, timeout=10).strip().splitlines()
    else:
        gpu = None
    if sys.platform == "darwin":
        processor = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    else:
        processor = platform.machine()
    frozen_paths = [FROZEN, *[HERE / name for name in
                    ("compare_nexde.py", "matched_suite.json", "target_suite.json", "target_cases.py",
                     "matched_cases.py", "cases.py", "matched_adapters.py", "adapters.py", "pinnx_control.py",
                     "matched.py", "matched_targets.py", "summarize_matched.py")]]
    emit({"kind": "metadata", "device": args.device, "platform": platform.platform(), "processor": processor,
          "gpu_inventory": gpu, "python": platform.python_version(), "seeds": seeds, "cases": cases,
          "load_average_at_start": os.getloadavg(), "cpu_threads": 1,
          "wheel_sha256": verify_wheel(args.wheel), "wheel": args.wheel.name, "library": args.library,
          "versions": _versions(["nexde", "numpy", "torch", "mlx", "jax", "jaxlib", *[x[0] for x in controls.values()]]),
          "inputs_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in frozen_paths},
          "require_observed_updates": True,
          "frozen_run": args.case is None and args.seed is None and args.dev_steps is None})
    errors, rows = 0, 0
    with TemporaryDirectory(prefix="nexde-compare-") as directory:
        for case_index, name in enumerate(cases):
            spec = specs[name]
            if args.library:
                candidates, comparators = ["nexde"], [args.library]
            else:
                main, diagnostics, comparators, _ = roster(full, args.device, spec)
                candidates = [method.replace("pinnfit", "nexde") for method in (main, *diagnostics)]
                if args.device == "cuda":
                    candidates.append("nexde-cuda-torch")
            methods = [*candidates, *comparators]
            for seed_index, seed in enumerate(seeds):
                # Rotate and reverse the starting order in each block of matched trials.
                start = (seed_index + case_index) % len(methods)
                order = methods[start:] + methods[:start]
                if seed_index % 2:
                    order.reverse()
                trials, directions = {}, {}
                for method in order:
                    filename = Path(directory) / f"{method}.npy"
                    row = _trial(args, method, name, seed, filename)
                    trials[method] = row
                    if row["status"] == "ok":
                        directions[method] = np.load(filename, allow_pickle=False)
                    else:
                        errors += 1
                    emit(row)
                    rows += 1
                for candidate in candidates:
                    for comparator in comparators:
                        emit(_pair(trials[candidate], trials[comparator], directions, spec, cfg,
                                   require_observed=True))
    emit({"kind": "complete", "trials": rows, "errors": errors})
    return int(bool(errors))


def main():
    cfg = json.loads(FROZEN.read_text())
    full = json.loads((HERE/"target_suite.json").read_text())
    original = json.loads((HERE/"matched_suite.json").read_text())
    specs = {item["name"]: item for item in [*original["cases"], *full["cases"]]}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "metal", "cuda"), required=True)
    parser.add_argument("--library", choices=cfg["published_controls"], help="run the two direct published-library workloads")
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--case", choices=specs)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--dev-steps", type=int)
    parser.add_argument("--timeout", type=float, default=300.)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--gradient", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--method", help=argparse.SUPPRESS)
    parser.add_argument("--started", type=float, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        _worker(args, cfg, specs[args.case])
        return 0
    if args.wheel is None:
        parser.error("supply the installed nexde wheel")
    if args.timeout <= 0 or (args.dev_steps is not None and args.dev_steps < 1):
        parser.error("timeout and dev steps must be positive")
    if args.library == "pinnx" and args.device == "metal":
        parser.error("the matched PINNx adapter requires CPU or CUDA")
    return _run(args, cfg, full, specs)


if __name__ == "__main__":
    raise SystemExit(main())
