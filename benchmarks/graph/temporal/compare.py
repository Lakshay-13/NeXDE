"""Compare the installed temporal mesh adjoint with backend automatic differentiation."""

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


HERE = Path(__file__).resolve().parent
BENCHMARKS = HERE.parents[1]
EXAMPLES = BENCHMARKS.parent / "examples"
sys.path[:0] = [str(BENCHMARKS), str(EXAMPLES)]
from compare_nexde import _pair, _versions, verify_wheel
from matched import emit
from matched_targets import host_peak, within_target


def setup(dimensions, seed, route, dtype, method, rates):
    import numpy as np
    from nexde import MeshOperator, MeshSolver, Trainer
    from nexde._fourier import grid_plan
    from nexde._meshgraph import MeshJets
    from nexde.mesh_operator import _mesh_terms, _observations
    from temporal_mesh import case

    class Autodiff(Trainer):
        def _loss_and_gradient(self, parameters, weights=None, *, distributed=True):
            runtime = self.backend.jax if self.backend.kind == "jax" else self.backend.xp
            return runtime.value_and_grad(lambda state: sum(g.loss(state, weights=weights) for g in self.groups))(parameters)

    problem, meshes, original, moved, transforms = case(dimensions, 3)
    solver = MeshSolver(**problem)
    model = MeshOperator(solver.coordinates, solver.input_fields, solver.fields, **solver.architecture,
                         device=route, dtype=dtype, seed=seed)
    backend = model.backend
    if (backend.device, backend.dtype_name) != (route, dtype):
        raise RuntimeError(f"the model did not use {route} and {dtype}")
    train = model.training_points(meshes)
    terms = _mesh_terms(solver, model, train)
    trainer = (Autodiff if method == "autodiff" else Trainer)(model, terms, optimizer="adam", compile=True,
                                                            lr_schedule=rates)
    check = model.training_points(moved)
    both = model.training_points((*moved, *original))
    reference = tuple(_observations(check.data, check.masses, model.fields, check.frame_weights))
    plan = grid_plan((), len(model.coordinate_names))
    with backend.scope():
        jets = MeshJets(model, both, backend.array(both.points), plan, with_input_jets=False)
        predictor = backend.compile(jets.predict, True)

    def validate():
        with backend.scope():
            values = backend.host(predictor(model.parameters))[0]
        rotated, unrotated = values[:len(check)], values[len(check):]
        squared, energy = [], []
        for name, expected, weights in reference:
            error = rotated[:, model.fields.index(name)].astype(float) - expected
            squared.append(float(weights @ error**2))
            energy.append(float(weights @ expected**2))
        mapped = []
        for trajectory, rotation in zip(check.unpack(unrotated), transforms):
            fields = trajectory.reshape(-1, trajectory.shape[-1])
            mapped.append(np.column_stack((fields[:, 0], fields[:, 1:] @ rotation.T)))
        symmetry = float(np.max(np.abs(rotated - np.concatenate(mapped))))
        return {"field_relative_l2": (sum(squared)/sum(energy))**.5,
                "field_relative_by_component": [(s/e)**.5 for s, e in zip(squared, energy)],
                "coefficient_relative_error": {}, "frame_error_max_absolute": symmetry}

    return trainer, validate, len(train), len(check)


def worker(args, plan):
    import numpy as np

    route = {"cpu": "cpu-xla", "metal": "metal", "cuda": "cuda-xla"}[args.device]
    dtype = "float64" if args.device == "cpu" else "float32"
    trainer, validate, rows, heldout = setup(args.dimensions, args.seed, route, dtype, args.method,
                                             tuple(map(tuple, plan["learning_rates"])))
    backend = trainer.backend
    initial, gradients = trainer.loss_and_gradient()
    direction = np.concatenate([np.asarray(gradient).ravel() for gradient in gradients]).astype(np.float64)
    backend.synchronize()
    setup_time = perf_counter() - args.started
    steps = 4 if args.smoke else plan["steps"]
    spec = {"field_error": plan["target"]}
    validation, block_times, target = [], [], None
    for start in range(0, steps, plan["batch_updates"]):
        count = min(steps-start, plan["batch_updates"])
        tick = perf_counter()
        trainer.fit(count, record_every=count)
        backend.synchronize()
        block_times.append(perf_counter()-tick)
        done = start+count
        if done % plan["validation_every"] == 0 or done == steps:
            check = {**validate(), "updates": done}
            validation.append(check)
            if target is None and within_target(check, spec):
                target = {**check, "elapsed_s": perf_counter()-args.started}
    final = trainer.loss()
    backend.synchronize()
    end = perf_counter()-args.started
    symmetry = max(check["frame_error_max_absolute"] for check in validation)
    tolerance = 2e-10 if dtype == "float64" else 1e-5
    if trainer.iteration != steps or symmetry > tolerance:
        raise RuntimeError(f"observed {trainer.iteration} updates and frame error {symmetry:g}")
    if not (np.isfinite(direction).all() and np.isfinite(initial) and np.isfinite(final)):
        raise FloatingPointError("nonfinite temporal mesh loss or gradient")
    np.save(args.gradient, direction, allow_pickle=False)
    memory = None
    if backend.kind == "mlx":
        memory = int(backend.xp.get_peak_memory())
    elif args.device == "cuda":
        memory = backend.jax_device.memory_stats().get("peak_bytes_in_use")
    emit({"status": "ok", "route": route, "dtype": dtype, "steps": steps, "observed_updates": trainer.iteration,
          "training_rows": rows, "heldout_rows": heldout, "initial_loss": initial, "final_loss": final,
          "setup_s": setup_time, "total_s": end, "first_block_s": block_times[0], "warm_s": sum(block_times[1:]),
          "block_times_s": block_times, "validation": validation, "time_to_target": target,
          "frame_error_max_absolute": symmetry, "frame_error_tolerance": tolerance, "host_peak_rss_bytes": host_peak(),
          "device_peak_allocated_bytes": memory})


def trial(args, dimensions, seed, method, gradient):
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    if args.device == "cuda":
        env["CUDA_CACHE_DISABLE"] = "1"
    command = [sys.executable, __file__, "--worker", "--device", args.device, "--dimensions", str(dimensions),
               "--seed", str(seed), "--method", method, "--gradient", str(gradient)]
    if args.smoke:
        command.append("--smoke")
    started = perf_counter()
    try:
        result = subprocess.run([*command, "--started", repr(started)], env=env, capture_output=True,
                                text=True, timeout=args.timeout)
        if result.returncode:
            raise RuntimeError(result.stderr[-4500:])
        outcome = json.loads(result.stdout)
    except (ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        outcome = {"status": "error", "reason": str(error)}
    return {"kind": "result", "device": args.device, "case": f"temporal-{dimensions}d", "seed": seed,
            "method": method, "process_wall_s": perf_counter()-started, **outcome}


def suite(args, plan):
    import numpy as np

    dimensions = plan["dimensions"][:1] if args.smoke else plan["dimensions"]
    seeds = plan["seeds"][:1] if args.smoke else plan["seeds"]
    gpu = None
    if args.device == "cuda":
        assigned = os.environ.get("CUDA_VISIBLE_DEVICES")
        if not assigned or "," in assigned:
            raise ValueError("select one NVIDIA GPU with CUDA_VISIBLE_DEVICES")
        gpu = subprocess.check_output(["nvidia-smi", "-i", assigned, "--query-gpu=name,driver_version,memory.total",
                                       "--format=csv,noheader"], text=True, timeout=10).strip()
    frozen = (Path(__file__), HERE/"plan.json", HERE/"PLAN.md", EXAMPLES/"temporal_mesh.py",
              EXAMPLES/"equivariant_mesh.py", EXAMPLES/"mesh_operator.py", BENCHMARKS/"compare_nexde.py",
              BENCHMARKS/"matched_targets.py")
    emit({"kind": "metadata", "system": platform.platform(), "device": args.device, "gpu": gpu,
          "dimensions": dimensions, "seeds": seeds, "frozen_run": not args.smoke,
          "wheel": args.wheel.name, "wheel_sha256": verify_wheel(args.wheel),
          "versions": _versions(("nexde", "numpy", "jax", "jaxlib", "mlx", "jax-cuda12-plugin")),
          "inputs_sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in frozen}})
    errors = 0
    with TemporaryDirectory(prefix="nexde-temporal-") as directory:
        for dim in dimensions:
            for seed in seeds:
                order = ["native", "autodiff"]
                random.Random(seed+dim).shuffle(order)
                rows, directions = {}, {}
                for method in order:
                    gradient = Path(directory)/f"{dim}-{seed}-{method}.npy"
                    row = rows[method] = trial(args, dim, seed, method, gradient)
                    emit(row)
                    if row["status"] == "ok":
                        directions[method] = np.load(gradient, allow_pickle=False)
                    else:
                        errors += 1
                emit(_pair(rows["native"], rows["autodiff"], directions, {"field_error": plan["target"]}, plan,
                           require_observed=True))
    emit({"kind": "complete", "trials": 2*len(dimensions)*len(seeds), "errors": errors})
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
    cli.add_argument("--method", choices=("native", "autodiff"), help=argparse.SUPPRESS)
    cli.add_argument("--gradient", type=Path, help=argparse.SUPPRESS)
    cli.add_argument("--started", type=float, help=argparse.SUPPRESS)
    args = cli.parse_args()
    plan = json.loads((HERE/"plan.json").read_text())
    if args.worker:
        worker(args, plan)
        return 0
    if args.wheel is None:
        cli.error("supply the installed candidate wheel")
    return suite(args, plan)


if __name__ == "__main__":
    raise SystemExit(main())
