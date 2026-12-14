"""Replay the frozen float64 L-BFGS fixtures on one physical NVIDIA device."""

import argparse
from contextlib import redirect_stdout
from functools import wraps
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import compare_cpu_lbfgs as cpu


HERE = cpu.HERE
METHODS = ("nexde", "deepxde", "neurodiffeq", "pina", "torchphysics", "physicsnemo", "pinnx",
           "jax-jvp", "jax-jet-ad", "nexde-native", "nexde-strong-native", "deepxde-native")
REFRESH = {"primary": cpu.PLAN, "poisson-600": cpu.PLAN.with_name("poisson-600-plan.json")}


def check_jax_arrays(arrays, gpu):
    for array in arrays:
        if array.dtype.name != "float64" or array.devices() != {gpu}:
            raise RuntimeError("expected resident float64 arrays on the visible NVIDIA GPU")


def cuda_engine(method, case, plan):
    import numpy as np

    import matched_adapters as adapters
    from nexde import MLP, Trainer
    from nexde.backend import Backend

    if method.startswith("nexde"):
        model = MLP(case.widths, device="cuda-xla", dtype="float64", parameters=case.weights,
                    hard_constraints=case.hard_constraints)
        backend = model.backend
        gpu = backend.jax_device
        if gpu.platform != "gpu" or backend.device != "cuda-xla":
            raise RuntimeError("NeXDE did not select CUDA XLA")
        check_jax_arrays(model._state(), gpu)
        line_search = "strong-wolfe" if method == "nexde-strong-native" else "armijo"
        trainer = Trainer(model, case.terms, optimizer="lbfgs", line_search=line_search,
                          lr=plan["nexde_initial_step"], history_size=plan["history_size"])

        def load(values):
            with backend.scope():
                state = tuple(backend.array(value) for value in values)
                check_jax_arrays(state, gpu)
                model._set_state(state)

        engine = cpu.Engine(load, trainer.loss_and_gradient, model.predict, trainer)
        return engine, backend.synchronize, lambda: (gpu.memory_stats() or {}).get("peak_bytes_in_use")

    if method.startswith("jax-"):
        # The archived adapter selects JAX with its CPU switch. Its model,
        # derivatives and compilation policy stay intact on the CUDA backend.
        backend = Backend("cuda-xla", "float64")
        with patch.object(adapters, "Backend", return_value=backend):
            fit = adapters.ArrayAD(case, "cpu", method, "float64")
        gpu = backend.jax_device
        check_jax_arrays(fit.params, gpu)

        def load(values):
            with backend.scope():
                fit.params = tuple(backend.array(value) for value in values)
                check_jax_arrays(fit.params, gpu)

        engine = cpu.Engine(load, fit.initial, lambda points: fit.prediction(points)[0], fit)
        return engine, fit.synchronize, lambda: (gpu.memory_stats() or {}).get("peak_bytes_in_use")

    if method == "pinnx":
        from compare_nexde import FROZEN
        from pinnx_control import PINNxFit

        fit = PINNxFit(case, "cuda", "float64", json.loads(FROZEN.read_text())["learning_rates"])
        gpu, = fit.jax.devices()

        def load(values):
            for index, arrays in cpu._by_key(fit.parameter_order, values).items():
                state = fit.trainer.params[index]
                updates = {name: fit.jax.device_put(fit.jnp.asarray(value, dtype="float64"), gpu)
                           for name, value in arrays.items()}
                check_jax_arrays(updates.values(), gpu)
                state.value = {**state.value, **updates}

        check_jax_arrays((fit.trainer.params[i].value[name] for i, name in fit.parameter_order), gpu)
        engine = cpu.Engine(load, fit.initial, lambda points: fit.prediction(points)[0], fit)
        return engine, fit.synchronize, lambda: (gpu.memory_stats() or {}).get("peak_bytes_in_use")

    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("PyTorch did not see exactly one CUDA device")
    solver = adapters.PublishedFit(case, "cuda", method.removesuffix("-native")).solver
    if any(value.device.type != "cuda" or value.dtype != torch.float64 for value in solver.parameters):
        raise RuntimeError(f"{method} did not use CUDA float64 parameters")

    def load(values):
        with torch.no_grad():
            for i, layer in enumerate(solver.layers):
                layer.weight.copy_(torch.from_numpy(np.asarray(values[2*i]).T.copy()))
                layer.bias.copy_(torch.from_numpy(np.asarray(values[2*i+1]).copy()))

    engine = cpu.Engine(load, solver.initial, solver.predict, solver)
    return engine, torch.cuda.synchronize, torch.cuda.max_memory_allocated


def worker(args, plan):
    device_sync = None
    memory = None

    def engine_for(method, case, settings):
        nonlocal device_sync, memory
        engine, device_sync, memory = cuda_engine(method, case, settings)
        return engine

    def synchronized(optimizer, record_position=1):
        @wraps(optimizer)
        def optimize(*options):
            record = options[record_position]

            def checkpoint(*args, **kwargs):
                device_sync()
                record(*args, **kwargs)

            result = optimizer(*options[:record_position], checkpoint, *options[record_position + 1:])
            device_sync()
            return result
        return optimize

    with (patch.object(cpu, "engine_for", engine_for),
          patch.object(cpu, "optimize_scipy", synchronized(cpu.optimize_scipy, record_position=3)),
          patch.object(cpu, "optimize_nexde", synchronized(cpu.optimize_nexde)),
          patch.object(cpu, "optimize_torch", synchronized(cpu.optimize_torch))):
        row = cpu.worker(args, plan)
    if args.method == "nexde-strong-native":
        row["optimizer"] = "nexde-strong-wolfe-lbfgs"
    device_sync()
    row["gpu_allocator_peak_bytes"] = memory()
    row["gpu_allocator"] = "XLA in-use" if args.method.startswith(("nexde", "jax-", "pinnx")) else "PyTorch allocated"
    row["precision"] = "float64"
    return row


def run(args, plan):
    import numpy as np

    methods = [args.method] if args.method else METHODS
    cases = [args.case] if args.case else list(plan["cases"])
    seeds = [args.seed] if args.seed is not None else plan["seeds"]
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible.startswith("GPU-") or "," in visible:
        raise ValueError("set CUDA_VISIBLE_DEVICES to one physical NVIDIA GPU UUID")
    env = {**os.environ, **dict.fromkeys(cpu.THREADS, "1"), "JAX_ENABLE_COMPILATION_CACHE": "false",
           "JAX_ENABLE_X64": "true", "JAX_PLATFORMS": "cuda", "PYTHONHASHSEED": "0",
           "XLA_FLAGS": "--xla_gpu_autotune_level=0 --xla_gpu_deterministic_ops=true",
           "XLA_PYTHON_CLIENT_PREALLOCATE": "false", "NVIDIA_TF32_OVERRIDE": "0",
           "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
    releases = json.loads((HERE / "nexde_compare.json").read_text())["published_controls"]
    checks = {}
    for method in methods:
        label = cpu.ENVIRONMENTS.get(method, "main-env")
        if label not in checks:
            python = args.env_root / label / "bin/python"
            result = subprocess.run([str(python), "-B", str(Path(__file__).resolve()), "--inspect", str(args.wheel)],
                                    env=env, capture_output=True, text=True, check=True, timeout=args.timeout)
            runtime = json.loads(result.stdout)
            if runtime["versions"]["scipy"] != plan["scipy_version"] or runtime["sha256"] != cpu.digest(args.wheel):
                raise RuntimeError(f"wheel or SciPy version does not match in {label}")
            checks[label] = (python, runtime)
        release = releases.get(method.removesuffix("-native"))
        if release:
            package, expected = release
            if checks[label][1]["versions"][package] != expected:
                raise RuntimeError(f"{label} must supply {package}=={expected}")
    inventory = subprocess.check_output(["nvidia-smi", "-i", visible,
        "--query-gpu=uuid,name,driver_version,compute_cap,memory.total,memory.used,utilization.gpu",
        "--format=csv,noheader"], text=True, timeout=10).strip()
    paths = (Path(__file__).resolve(), HERE / "compare_cpu_lbfgs.py", REFRESH[args.panel],
             *(HERE / name for name in ("adapters.py", "cases.py", "compare_nexde.py", "matched.py",
               "matched_adapters.py", "matched_cases.py", "matched_suite.json", "matched_targets.py",
               "nexde_compare.json", "pinnx_control.py", "target_cases.py")))
    cpu.emit({"kind": "metadata", "frozen_run": not (args.case or args.seed or args.method or args.smoke),
              "device": "cuda", "panel": args.panel, "precision": "float64", "platform": platform.platform(),
              "cases": cases, "seeds": seeds, "methods": methods, "iteration_cap": plan["iteration_cap"],
              "gpu_inventory": inventory, "load_average_at_start": os.getloadavg(),
              "inputs_sha256": {path.name: cpu.digest(path) for path in paths},
              "environments": {label: runtime for label, (_, runtime) in checks.items()},
              "xla_flags": env["XLA_FLAGS"], "jax_enable_x64": True})
    errors = total = 0
    with TemporaryDirectory(prefix="nexde-cuda-lbfgs-") as directory:
        for case_idx, case in enumerate(cases):
            for seed_idx, seed in enumerate(seeds):
                offset = (case_idx + seed_idx) % len(methods)
                order = methods[offset:] + methods[:offset]
                if (case_idx + seed_idx) % 2:
                    order = order[::-1]
                gradients, trials = {}, {}
                for method in order:
                    print(f"{case} / {seed} / {method}", file=sys.stderr, flush=True)
                    python = checks[cpu.ENVIRONMENTS.get(method, "main-env")][0]
                    gradient = Path(directory) / f"{method}.npy"
                    argv = [str(python), "-B", str(Path(__file__).resolve()), "--worker",
                            "--panel", args.panel, "--case", case, "--seed", str(seed),
                            "--method", method, "--gradient", str(gradient)]
                    if args.smoke:
                        argv.append("--smoke")
                    start = perf_counter()
                    try:
                        child = subprocess.run([*argv, "--started", repr(start)], env=env,
                                               capture_output=True, text=True, timeout=args.timeout)
                        if child.returncode:
                            print(child.stderr[-5000:], file=sys.stderr, flush=True)
                            raise RuntimeError(child.stderr.strip().splitlines()[-1] if child.stderr.strip()
                                               else f"worker exit status {child.returncode}")
                        trial = json.loads(child.stdout)
                        gradients[method] = np.load(gradient, allow_pickle=False)
                    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
                        trial = {"status": "error", "reason": str(exc).replace(directory, "<trial>")}
                    total += 1
                    errors += trial["status"] != "ok"
                    trials[method] = trial
                    cpu.emit({"kind": "result", "case": case, "seed": seed, "method": method,
                              "process_wall_s": perf_counter() - start, **trial})
                if "nexde" in gradients:
                    for method, gradient in gradients.items():
                        if method != "nexde":
                            cpu.emit({"kind": "initial_check", "case": case, "seed": seed, "method": method,
                                      "loss_relative_difference": abs(trials["nexde"]["initial_loss"] /
                                                                      trials[method]["initial_loss"] - 1),
                                      "gradient_relative_l2": float(np.linalg.norm(gradients["nexde"] - gradient)
                                                                    / np.linalg.norm(gradient))})
    cpu.emit({"kind": "complete", "trials": total, "errors": errors})
    return int(errors != 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=REFRESH, default="primary")
    parser.add_argument("--env-root", type=Path)
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--timeout", type=float, default=240.)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--case")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--started", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--gradient", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--inspect", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.inspect:
        with redirect_stdout(sys.stderr):
            row = cpu.inspect(args.inspect)
        cpu.emit(row)
        return 0
    plan = json.loads(REFRESH[args.panel].read_text())
    if (args.case and args.case not in plan["cases"]) or (args.seed is not None and args.seed not in plan["seeds"]):
        parser.error("case and seed must come from the selected frozen plan")
    if args.worker:
        with redirect_stdout(sys.stderr):
            row = worker(args, plan)
        cpu.emit(row)
        return 0
    if not args.env_root or not args.wheel:
        parser.error("provide --env-root and --wheel")
    return run(args, plan)


if __name__ == "__main__":
    sys.exit(main())
