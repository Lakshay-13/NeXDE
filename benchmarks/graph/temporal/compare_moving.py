"""Run counted, matched moving-mesh fits from an installed wheel."""

import argparse
from hashlib import sha256
import json
import math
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
EXAMPLES = HERE.parents[2] / "examples"
sys.path[:0] = [str(BENCHMARKS), str(EXAMPLES)]
from compare_nexde import _pair, _versions, verify_wheel
from matched import emit
from matched_targets import host_peak, within_target


METHODS = {"cpu": ("native", "numpy", "autodiff"),
           "metal": ("native", "autodiff"),
           "cuda": ("native", "autodiff", "autodiff-value")}


def setup(args, plan):
    import numpy as np
    from moving_mesh import case
    from nexde import MeshOperator, MeshSolver, Trainer
    from nexde._fourier import grid_plan
    from nexde._meshgraph import MeshJets
    from nexde.mesh_operator import _mesh_terms, _observations

    class Autodiff(Trainer):
        def objective(self, state, weights=None):
            return sum(group.loss(state, weights=weights) for group in self.groups)

        def _loss_and_gradient(self, parameters, weights=None, *, distributed=True):
            runtime = self.backend.jax if self.backend.kind == "jax" else self.backend.xp
            return runtime.value_and_grad(lambda state: self.objective(state, weights))(parameters)

        def _compile_steps(self):
            super()._compile_steps()
            if args.method == "autodiff-value":
                self.value = self.backend.compile(self.objective, True)

        def loss(self):
            if args.device != "cuda":
                return super().loss()
            with self.backend.scope():
                if args.method == "autodiff-value":
                    value = self.value(self.model.parameters)
                else:
                    value, _ = self._gradient_arrays()
                result = float(self.backend.host(value))
            if not math.isfinite(result):
                raise FloatingPointError("nonfinite moving-mesh objective")
            return result

    route = "cpu" if args.method == "numpy" else {"cpu": "cpu-xla", "metal": "metal", "cuda": "cuda-xla"}[args.device]
    dtype = "float64" if args.device == "cpu" else "float32"
    problem, data, original, transformed = case(args.dimensions, 3)
    solver = MeshSolver(**problem)
    model = MeshOperator(solver.coordinates, solver.input_fields, solver.fields, **solver.architecture,
                         device=route, dtype=dtype, seed=args.seed)
    backend = model.backend
    if (backend.device, backend.dtype_name) != (route, dtype):
        raise RuntimeError(f"expected {route} with {dtype}")
    train = model.training_points(data)
    trainer_type = Autodiff if args.method.startswith("autodiff") else Trainer
    trainer = trainer_type(model, _mesh_terms(solver, model, train), optimizer="adam", compile=route != "cpu",
                           lr_schedule=tuple(map(tuple, plan["learning_rates"])))
    checked = model.training_points(transformed)
    both = model.training_points((*transformed, *original))
    reference = tuple(_observations(checked.data, checked.masses, model.fields, checked.frame_weights))
    with backend.scope():
        jets = MeshJets(model, both, backend.array(both.points), grid_plan((), len(model.coordinate_names)),
                        with_input_jets=False)
        predict = backend.compile(jets.predict, trainer.compiled)

    def validate():
        with backend.scope():
            result = backend.host(predict(model.parameters))[0]
        actual, base = result[:len(checked)], result[len(checked):]
        errors, magnitudes = [], []
        for name, expected, weights in reference:
            delta = actual[:, model.fields.index(name)].astype(float) - expected
            errors.append(float(weights @ delta**2))
            magnitudes.append(float(weights @ expected**2))
        return {"field_relative_l2": (sum(errors)/sum(magnitudes))**.5,
                "field_relative_by_component": [(e/m)**.5 for e, m in zip(errors, magnitudes)],
                "coefficient_relative_error": {},
                "frame_error_max_absolute": float(np.max(np.abs(actual-base)))}

    return trainer, validate, len(train), len(checked)


def worker(args, plan):
    import numpy as np

    trainer, validate, training, held_out = setup(args, plan)
    backend = trainer.backend
    initial, gradients = trainer.loss_and_gradient()
    direction = np.concatenate([np.asarray(gradient).ravel() for gradient in gradients]).astype(np.float64)
    backend.synchronize()
    prepare = perf_counter() - args.started
    updates = 4 if args.smoke else plan["steps"]
    validation, time_to_target, timings = [], None, []
    spec = {"field_error": plan["target"]}
    for first in range(0, updates, plan["batch_updates"]):
        count = min(plan["batch_updates"], updates-first)
        start = perf_counter()
        trainer.fit(count, record_every=count)
        backend.synchronize()
        timings.append(perf_counter()-start)
        done = first + count
        if done % plan["validation_every"] == 0 or done == updates:
            check = {**validate(), "updates": done}
            validation.append(check)
            if time_to_target is None and within_target(check, spec):
                time_to_target = {**check, "elapsed_s": perf_counter()-args.started}
    final = trainer.loss()
    backend.synchronize()
    total = perf_counter() - args.started
    symmetry = max(row["frame_error_max_absolute"] for row in validation)
    tolerance = 2e-10 if backend.dtype_name == "float64" else 1e-5
    if trainer.iteration != updates or symmetry > tolerance:
        raise RuntimeError(f"observed {trainer.iteration} updates and frame error {symmetry:g}")
    if not (np.isfinite(direction).all() and np.isfinite(initial) and np.isfinite(final)):
        raise FloatingPointError("nonfinite moving-mesh loss or gradient")
    np.save(args.gradient, direction, allow_pickle=False)
    peak = None
    if backend.kind == "mlx":
        peak = int(backend.xp.get_peak_memory())
    elif args.device == "cuda":
        peak = backend.jax_device.memory_stats().get("peak_bytes_in_use")
    emit({"status": "ok", "route": backend.device, "dtype": backend.dtype_name, "steps": updates,
          "observed_updates": trainer.iteration, "training_rows": training, "heldout_rows": held_out,
          "initial_loss": initial, "final_loss": final, "setup_s": prepare, "total_s": total,
          "first_block_s": timings[0], "warm_s": sum(timings[1:]), "block_times_s": timings,
          "validation": validation, "time_to_target": time_to_target, "frame_error_max_absolute": symmetry,
          "frame_error_tolerance": tolerance, "host_peak_rss_bytes": host_peak(), "device_peak_allocated_bytes": peak})


def trial(args, method, dimensions, seed, gradient):
    start = perf_counter()
    command = [sys.executable, __file__, "--worker", "--device", args.device, "--method", method,
               "--dimensions", str(dimensions), "--seed", str(seed), "--gradient", str(gradient),
               "--started", repr(start)]
    if args.smoke:
        command.append("--smoke")
    try:
        run = subprocess.run(command, capture_output=True, text=True, timeout=args.timeout)
        if run.returncode:
            raise RuntimeError(run.stderr[-5000:])
        result = json.loads(run.stdout)
    except (ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        result = {"status": "error", "reason": str(error)}
    return {"kind": "result", "device": args.device, "case": f"moving-{dimensions}d", "method": method,
            "seed": seed, "process_wall_s": perf_counter()-start, **result}


def suite(args, plan):
    import numpy as np

    methods = METHODS[args.device]
    dimensions = plan["dimensions"][:1] if args.smoke else plan["dimensions"]
    seeds = plan["seeds"][:1] if args.smoke else plan["seeds"]
    gpu = None
    if args.device == "cuda":
        selected = os.environ.get("CUDA_VISIBLE_DEVICES")
        if not selected or "," in selected:
            raise ValueError("select one NVIDIA device in CUDA_VISIBLE_DEVICES")
        gpu = subprocess.check_output(["nvidia-smi", "-i", selected, "--query-gpu=name,driver_version,memory.total",
                                       "--format=csv,noheader"], text=True, timeout=10).strip()
    sources = (Path(__file__), HERE/"MOVING_PLAN.md", HERE/"moving_plan.json", EXAMPLES/"moving_mesh.py",
               EXAMPLES/"equivariant_mesh.py", EXAMPLES/"mesh_operator.py", BENCHMARKS/"compare_nexde.py",
               BENCHMARKS/"matched_targets.py")
    emit({"kind": "metadata", "system": platform.platform(), "device": args.device, "gpu": gpu,
          "dimensions": dimensions, "seeds": seeds, "methods": methods, "frozen_run": not args.smoke,
          "wheel": args.wheel.name, "wheel_sha256": verify_wheel(args.wheel),
          "versions": _versions(("nexde", "numpy", "jax", "jaxlib", "mlx", "jax-cuda12-plugin", "jax-cuda13-plugin")),
          "inputs_sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in sources}})
    errors = 0
    with TemporaryDirectory(prefix="nexde-moving-") as directory:
        for dimension in dimensions:
            for seed in seeds:
                order = list(methods)
                random.Random(seed+dimension).shuffle(order)
                rows, directions = {}, {}
                for method in order:
                    gradient = Path(directory)/f"{dimension}-{seed}-{method}.npy"
                    row = rows[method] = trial(args, method, dimension, seed, gradient)
                    emit(row)
                    if row["status"] == "ok":
                        directions[method] = np.load(gradient, allow_pickle=False)
                    else:
                        errors += 1
                for native in (method for method in methods if not method.startswith("autodiff")):
                    for control in (method for method in methods if method.startswith("autodiff")):
                        emit(_pair(rows[native], rows[control], directions, {"field_error": plan["target"]}, plan,
                                   require_observed=True))
    emit({"kind": "complete", "trials": len(dimensions)*len(seeds)*len(methods), "errors": errors})
    return bool(errors)


def main():
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1",
                      BLIS_NUM_THREADS="1", JAX_ENABLE_COMPILATION_CACHE="false", XLA_PYTHON_CLIENT_PREALLOCATE="false",
                      MLX_ENABLE_TF32="0", NVIDIA_TF32_OVERRIDE="0", CUDA_CACHE_DISABLE="1",
                      JAX_DEFAULT_MATMUL_PRECISION="highest")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", required=True, choices=METHODS)
    cli.add_argument("--wheel", type=Path)
    cli.add_argument("--timeout", type=float, default=300)
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    cli.add_argument("--method", choices=("native", "numpy", "autodiff", "autodiff-value"), help=argparse.SUPPRESS)
    cli.add_argument("--dimensions", type=int, help=argparse.SUPPRESS)
    cli.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    cli.add_argument("--gradient", type=Path, help=argparse.SUPPRESS)
    cli.add_argument("--started", type=float, help=argparse.SUPPRESS)
    args = cli.parse_args()
    plan = json.loads((HERE/"moving_plan.json").read_text())
    if args.worker:
        worker(args, plan)
        return 0
    if args.wheel is None:
        cli.error("supply the candidate wheel")
    os.environ.pop("PYTHONPATH", None)
    return suite(args, plan)


if __name__ == "__main__":
    raise SystemExit(main())
