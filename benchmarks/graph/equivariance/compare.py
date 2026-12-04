"""Compare installed rotation-equivariant training against backend autodiff."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


HERE = Path(__file__).resolve().parent
BENCHMARKS = HERE.parents[1]
EXAMPLES = BENCHMARKS.parent / "examples"
sys.path[:0] = [str(BENCHMARKS), str(EXAMPLES)]
from compare_nexde import _pair, _versions, verify_wheel
from matched import emit
from matched_targets import host_peak, within_target


def fit_arm(dimensions, seed, route, dtype, autodiff, rates):
    import numpy as np
    from equivariant_mesh import case
    from nexde import MeshOperator, MeshSolver, Term, Trainer, field
    from nexde._fourier import grid_plan
    from nexde._meshgraph import MeshJets
    from nexde.mesh_operator import _boundary_data, _observations

    class Autodiff(Trainer):
        def _loss_and_gradient(self, parameters, weights=None, *, distributed=True):
            def objective(state):
                return sum(group.loss(state, weights=weights) for group in self.groups)

            runtime = self.backend.jax if self.backend.kind == "jax" else self.backend.xp
            return runtime.value_and_grad(objective)(parameters)

    problem, samples, unrotated, rotated, matrices = case(dimensions, 3)
    solver = MeshSolver(**problem)
    model = MeshOperator(solver.coordinates, solver.input_fields, solver.fields, **solver.architecture,
                         device=route, dtype=dtype, seed=seed)
    backend = model.backend
    if (backend.device, backend.dtype_name) != (route, dtype):
        raise RuntimeError(f"the model did not use {route} and {dtype}")
    train = model.training_points(samples)
    terms = [Term(train, solver.equations, sample_weights=np.concatenate(train.masses))]
    for name, tag, expressions, weight, loss, needs_normal in solver.conditions:
        if needs_normal:
            raise ValueError("the frozen case requires only value conditions")
        weights = [_boundary_data(data, tag, False)[0] for data in train.data]
        terms.append(Term(train, expressions, weight, name, loss=loss, sample_weights=np.concatenate(weights)))
    for name, values, weights in _observations(train.data, train.masses, model.fields):
        terms.append(Term(train, field(model.fields.index(name))-values, solver.observation_weight,
                          sample_weights=weights))
    trainer = (Autodiff if autodiff else Trainer)(model, terms, optimizer="adam", compile=True, lr_schedule=rates)
    test_batch = model.training_points(rotated)
    prediction_batches = (test_batch, model.training_points(unrotated))
    reference = tuple(_observations(test_batch.data, test_batch.masses, model.fields))
    plan = grid_plan((), dimensions)
    with backend.scope():
        predictors = tuple(backend.compile(MeshJets(model, batch, backend.array(batch.points), plan,
                                                       with_input_jets=False).predict, True)
                           for batch in prediction_batches)

    def predict(which):
        with backend.scope():
            return backend.host(predictors[which](model.parameters))[0]

    def errors(values):
        squared, energy, components = [], [], []
        for name, target, weights in reference:
            error = float(weights @ (values[:, model.fields.index(name)].astype(float) - target)**2)
            level = float(weights @ target**2)
            squared.append(error)
            energy.append(level)
            components.append((error/level)**.5)
        return {"field_relative_l2": (sum(squared)/sum(energy))**.5, "field_relative_by_component": components,
                "coefficient_relative_error": {}}

    def frame_error(values):
        standard = predict(1)
        mapped = [np.column_stack((a[:, 0], a[:, 1:] @ matrix.T))
                  for a, matrix in zip(test_batch.split(standard), matrices)]
        return float(np.max(np.abs(values - np.concatenate(mapped))))

    return trainer, predict, errors, frame_error, len(train), len(test_batch)


def worker(args, plan):
    import numpy as np

    route = {"cpu": "cpu-xla", "metal": "metal", "cuda": "cuda-xla"}[args.device]
    dtype = "float64" if args.device == "cpu" else "float32"
    rates = tuple(map(tuple, plan["learning_rates"]))
    trainer, predict, errors, frame_error, train_count, test_count = fit_arm(
        args.dimensions, args.seed, route, dtype, args.method == "autodiff", rates)
    backend = trainer.backend
    initial, gradients = trainer.loss_and_gradient()
    direction = np.concatenate([np.asarray(g).ravel() for g in gradients]).astype(np.float64)
    backend.synchronize()
    setup = perf_counter() - args.started
    steps = 4 if args.smoke else plan["steps"]
    spec = {"field_error": plan["target"]}
    validation, times, target = [], [], None
    for start in range(0, steps, plan["batch_updates"]):
        count = min(steps-start, plan["batch_updates"])
        tick = perf_counter()
        trainer.fit(count, record_every=count)
        backend.synchronize()
        times.append(perf_counter()-tick)
        done = start+count
        if done % plan["validation_every"] == 0 or done == steps:
            predictions = predict(0)
            row = {**errors(predictions), "updates": done}
            validation.append(row)
            if target is None and within_target(row, spec):
                target = {**row, "elapsed_s": perf_counter()-args.started}
    symmetry_delta = frame_error(predictions)
    tolerance = 2e-10 if dtype == "float64" else 1e-5
    final = trainer.loss()
    backend.synchronize()
    end = perf_counter() - args.started
    if not (np.isfinite(direction).all() and np.isfinite(initial) and np.isfinite(final)):
        raise FloatingPointError("nonfinite loss or initial gradient")
    if trainer.iteration != steps or symmetry_delta > tolerance:
        raise RuntimeError(f"incorrect observed budget or frame error {symmetry_delta:g} above {tolerance:g}")
    np.save(args.gradient, direction, allow_pickle=False)
    if backend.kind == "mlx":
        memory = int(backend.xp.get_peak_memory())
    elif args.device == "cuda":
        memory = backend.jax_device.memory_stats().get("peak_bytes_in_use")
    else:
        memory = None
    emit({"status": "ok", "route": route, "dtype": dtype, "steps": steps, "observed_updates": trainer.iteration,
          "training_vertices": train_count, "heldout_vertices": test_count,
          "initial_loss": initial, "final_loss": final, "setup_s": setup, "total_s": end, "first_block_s": times[0],
          "warm_s": sum(times[1:]), "block_times_s": times, "validation": validation, "time_to_target": target,
          "frame_error_max_absolute": symmetry_delta, "frame_error_tolerance": tolerance,
          "host_peak_rss_bytes": host_peak(), "device_peak_allocated_bytes": memory})


def trial(args, dimensions, seed, method, gradient):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    if args.device == "cuda":
        env["CUDA_CACHE_DISABLE"] = "1"
    command = [sys.executable, __file__, "--worker", "--device", args.device, "--dimensions", str(dimensions),
               "--seed", str(seed), "--method", method, "--gradient", str(gradient)]
    if args.smoke:
        command.append("--smoke")
    started = perf_counter()
    try:
        completed = subprocess.run([*command, "--started", repr(started)], env=env, capture_output=True,
                                   text=True, timeout=args.timeout)
        if completed.returncode:
            raise RuntimeError(completed.stderr[-4000:])
        outcome = json.loads(completed.stdout)
    except (ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        outcome = {"status": "error", "reason": str(error)}
    return {"kind": "result", "device": args.device, "case": f"equivariant-{dimensions}d", "seed": seed,
            "method": method, "process_wall_s": perf_counter()-started, **outcome}


def suite(args, plan):
    import numpy as np

    cases = plan["dimensions"][:1] if args.smoke else plan["dimensions"]
    seeds = plan["seeds"][:1] if args.smoke else plan["seeds"]
    gpu = None
    if args.device == "cuda":
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if not visible or "," in visible:
            raise ValueError("select one CUDA device in CUDA_VISIBLE_DEVICES")
        gpu = subprocess.check_output(["nvidia-smi", "-i", visible, "--query-gpu=name,driver_version,memory.total",
                                       "--format=csv,noheader"], text=True, timeout=10).strip()
    files = (Path(__file__), HERE/"plan.json", HERE/"PLAN.md", EXAMPLES/"equivariant_mesh.py",
             EXAMPLES/"mesh_operator.py", BENCHMARKS/"compare_nexde.py", BENCHMARKS/"matched_targets.py")
    emit({"kind": "metadata", "system": platform.platform(), "device": args.device, "gpu": gpu,
          "dimensions": cases, "seeds": seeds, "frozen_run": not args.smoke,
          "versions": _versions(("nexde", "numpy", "jax", "jaxlib", "mlx", "mlx-cuda-12", "jax-cuda12-plugin")),
          "wheel": args.wheel.name, "wheel_sha256": verify_wheel(args.wheel),
          "inputs_sha256": {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in files}})
    errors = 0
    with TemporaryDirectory(prefix="nexde-equivariant-") as directory:
        for dimensions in cases:
            for seed in seeds:
                order = ["native", "autodiff"]
                random.Random(seed+dimensions).shuffle(order)
                results, gradients = {}, {}
                for method in order:
                    gradient = Path(directory)/f"{dimensions}-{seed}-{method}.npy"
                    row = results[method] = trial(args, dimensions, seed, method, gradient)
                    emit(row)
                    if row["status"] == "ok":
                        gradients[method] = np.load(gradient, allow_pickle=False)
                    else:
                        errors += 1
                emit(_pair(results["native"], results["autodiff"], gradients, {"field_error": plan["target"]},
                           plan, require_observed=True))
    emit({"kind": "complete", "trials": len(cases)*len(seeds)*2, "errors": errors})
    return bool(errors)


def main():
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", MKL_NUM_THREADS="1",
                      BLIS_NUM_THREADS="1", MLX_ENABLE_TF32="0", NVIDIA_TF32_OVERRIDE="0",
                      XLA_PYTHON_CLIENT_PREALLOCATE="false", JAX_DEFAULT_MATMUL_PRECISION="highest",
                      JAX_ENABLE_COMPILATION_CACHE="false")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", required=True, choices=("cpu", "metal", "cuda"))
    cli.add_argument("--wheel", type=Path)
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--timeout", type=float, default=300)
    cli.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    cli.add_argument("--dimensions", type=int, help=argparse.SUPPRESS)
    cli.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    cli.add_argument("--method", help=argparse.SUPPRESS)
    cli.add_argument("--gradient", type=Path, help=argparse.SUPPRESS)
    cli.add_argument("--started", type=float, help=argparse.SUPPRESS)
    args = cli.parse_args()
    plan = json.loads((HERE / "plan.json").read_text())
    if args.worker:
        worker(args, plan)
        return 0
    if args.wheel is None:
        cli.error("supply the installed candidate wheel")
    return suite(args, plan)


if __name__ == "__main__":
    raise SystemExit(main())
