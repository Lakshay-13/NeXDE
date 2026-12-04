"""Compare installed single-device and shared mesh fits with compiled JAX controls."""

import argparse
from copy import copy
from dataclasses import replace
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
EXAMPLES = HERE.parents[2] / "examples"
sys.path[:0] = [str(BENCHMARKS), str(EXAMPLES)]
from compare_nexde import _pair, _versions, verify_wheel
from matched import emit
from matched_targets import host_peak, within_target


ARMS = ("native-single", "native-shared", "jax-single", "jax-shared")


def sharded_autodiff(trainer):
    """Differentiate the local weighted forward objective before one collective."""
    import numpy as np

    parallel = trainer._data_parallel
    backend, jax = trainer.backend, trainer.backend.jax
    group, = trainer.groups
    total_rows = len(group.stack)

    def bind(indices, operator):
        terms = []
        for term in group.terms:
            local, objectives = copy(term), []
            for graph, weights, scale in term.objectives:
                if graph.maps or graph.tensors or graph.row_counts[graph.root] != total_rows:
                    raise ValueError("the compiled pointwise control needs row-independent equations")
                bound = copy(graph)
                bound.fixed = [value if value is None or value.ndim == 0 else backend.host(value)[indices]
                               for value in graph.fixed]
                bound.row_counts = [None if rows is None else len(indices) for rows in graph.row_counts]
                mass = (np.full(total_rows, 1 / total_rows, dtype=backend.dtype_name) if weights is None
                        else backend.host(weights))
                objectives.append((bound, mass[indices], scale))
            local.objectives = tuple(objectives)
            terms.append(local)

        def objective(parameters):
            jets, _ = operator.forward(parameters, retain=False)
            return sum(term.loss(jets, None) for term in terms)

        return jax.value_and_grad(objective)

    branches = tuple(bind(indices, operator) for indices, operator in group.operator.shards)

    def evaluate(parameters):
        rank = jax.lax.axis_index(parallel.axis)
        local = jax.lax.switch(rank, branches, parameters)
        return jax.lax.psum(local, parallel.axis)

    shard_map = getattr(jax, "shard_map", None)
    if shard_map is None:
        from jax.experimental.shard_map import shard_map
    replicated = parallel.replicated.spec
    return shard_map(evaluate, mesh=parallel.mesh, in_specs=(replicated,), out_specs=replicated)


def setup(args, plan, spec):
    from nexde import MeshOperator, Trainer, mesh_operator_solver
    from nexde._fourier import grid_plan
    from nexde._meshgraph import MeshJets
    from nexde.mesh_operator import _mesh_terms, _observations
    from spectral_mesh import _sample, _time_grid, case

    class Autodiff(Trainer):
        def _bind_terms(self, terms):
            super()._bind_terms(terms)
            with self.backend.scope():
                self._autodiff = (self.backend.jax.value_and_grad(
                    lambda state: sum(group.loss(state) for group in self.groups)) if self.devices is None
                    else sharded_autodiff(self))

        def _loss_and_gradient(self, parameters, weights=None, **options):
            return self._autodiff(parameters)

    dimensions = spec["dimensions"]
    problem, train, original, held_out = case(dimensions)
    extra = tuple(replace(_sample(2, 4+i%2, 712+i, _time_grid((15, 17)[i%2], False)), observations=None)
                  for i in range(len(train), spec["training_meshes"]))
    solver = mesh_operator_solver(**problem)
    route, dtype = ("cpu-xla", "float64") if args.device == "cpu" else ("cuda-xla", "float32")
    model = MeshOperator(solver.coordinates, solver.input_fields, solver.fields, **solver.architecture,
                         device=route, dtype=dtype, seed=args.seed)
    backend = model.backend
    visible = backend.jax.local_devices(backend=args.device)
    platforms = {"cpu"} if args.device == "cpu" else {"cuda", "gpu"}
    if len(visible) != 2 or any(device.platform not in platforms for device in visible):
        raise RuntimeError(f"expected exactly two local {args.device} XLA devices")
    batch = model.training_points((*train, *extra))
    if len(batch) != spec["rows"]:
        raise RuntimeError(f"expected {spec['rows']} frozen rows, got {len(batch)}")
    devices = [0, 1] if args.arm.endswith("-shared") else None
    trainer_type = Autodiff if args.arm.startswith("jax-") else Trainer
    trainer = trainer_type(model, _mesh_terms(solver, model, batch), optimizer="adam", compile=True,
                           lr_schedule=plan["learning_rates"], devices=devices)
    checked = model.training_points(held_out)
    combined = model.training_points((*held_out, *original))
    reference = tuple(_observations(checked.data, checked.masses, model.fields, checked.frame_weights))
    with backend.scope():
        bound = MeshJets(model, combined, backend.array(combined.points), grid_plan((), len(model.coordinate_names)),
                         with_input_jets=False)
        predict = backend.compile(bound.predict, True)

    def validate():
        import numpy as np

        with backend.scope():
            values = backend.host(predict(model.parameters))[0]
        actual, base = values[:len(checked)], values[len(checked):]
        errors, magnitudes = [], []
        for column, (_, expected, weights) in enumerate(reference):
            errors.append(float(weights @ (actual[:, column].astype(float)-expected)**2))
            magnitudes.append(float(weights @ expected**2))
        return {"field_relative_l2": (sum(errors)/sum(magnitudes))**.5,
                "field_relative_by_component": [(error/scale)**.5 for error, scale in zip(errors, magnitudes)],
                "coefficient_relative_error": {}, "frame_error_max_absolute": float(np.max(np.abs(actual-base)))}

    sizes = ([len(batch)] if devices is None else [len(rows) for rows, _ in trainer.groups[0].operator.shards])
    return trainer, validate, len(checked), sizes, visible


def worker(args, plan, spec):
    import numpy as np

    trainer, validate, held_out, sizes, visible = setup(args, plan, spec)
    backend = trainer.backend
    initial, gradients = trainer.loss_and_gradient()
    direction = np.concatenate([np.asarray(item).ravel() for item in gradients]).astype(np.float64)
    backend.synchronize()
    prepare = perf_counter()-args.started
    updates = 4 if args.smoke else plan["steps"]
    validation, timings, target = [], [], None
    for first in range(0, updates, plan["batch_updates"]):
        count = min(plan["batch_updates"], updates-first)
        start = perf_counter()
        trainer.fit(count, record_every=count)
        backend.synchronize()
        timings.append(perf_counter()-start)
        done = first+count
        if done % plan["validation_every"] == 0 or done == updates:
            check = {**validate(), "updates": done}
            validation.append(check)
            if target is None and within_target(check, {"field_error": plan["target"]}):
                target = {**check, "elapsed_s": perf_counter()-args.started}
    final, _ = trainer.loss_and_gradient()
    backend.synchronize()
    total = perf_counter()-args.started
    maximum = max(row["frame_error_max_absolute"] for row in validation)
    tolerance = 2e-10 if backend.dtype_name == "float64" else 1e-5
    if trainer.iteration != updates or maximum > tolerance:
        raise RuntimeError(f"observed {trainer.iteration} updates and rigid-motion error {maximum:g}")
    if not (np.isfinite(direction).all() and np.isfinite(initial) and np.isfinite(final)):
        raise FloatingPointError("nonfinite common loss or derivative")
    np.save(args.gradient, direction, allow_pickle=False)
    used = visible[:len(sizes)]
    peaks = [(device.memory_stats() or {}).get("peak_bytes_in_use") for device in used]
    emit({"status": "ok", "route": backend.device, "dtype": backend.dtype_name, "steps": updates,
          "observed_updates": trainer.iteration, "training_rows": sum(sizes), "rows_per_device": sizes,
          "device_platforms": [device.platform for device in used], "heldout_rows": held_out,
          "initial_loss": initial, "final_loss": final, "setup_s": prepare, "total_s": total,
          "warm_s": sum(timings[1:]), "first_block_s": timings[0], "block_times_s": timings,
          "validation": validation, "time_to_target": target, "host_peak_rss_bytes": host_peak(),
          "per_device_peak_allocated_bytes": peaks})


def trial(args, arm, spec, seed, gradient):
    start = perf_counter()
    command = [sys.executable, __file__, "--device", args.device, "--worker", "--arm", arm,
               "--case", spec["name"], "--seed", str(seed), "--gradient", str(gradient), "--started", repr(start)]
    if args.smoke:
        command.append("--smoke")
    try:
        run = subprocess.run(command, capture_output=True, text=True, timeout=args.timeout)
        if run.returncode:
            raise RuntimeError(run.stderr[-4500:])
        row = json.loads(run.stdout)
    except (ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        row = {"status": "error", "reason": str(error)}
    return {"kind": "result", "device": args.device, "case": spec["name"], "seed": seed, "method": arm, **row}


def suite(args, plan):
    import numpy as np

    cases, seeds = (plan["cases"][:1], [882]) if args.smoke else (plan["cases"], plan["seeds"])
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    gpu = None
    if args.device == "cuda":
        if len(devices) != 2 or not all(devices) or len(set(devices)) != 2:
            raise ValueError("select exactly two NVIDIA devices in CUDA_VISIBLE_DEVICES")
        gpu = [subprocess.check_output(["nvidia-smi", "-i", device, "--query-gpu=name,driver_version,memory.total",
                                        "--format=csv,noheader"], text=True, timeout=10).strip() for device in devices]
    names = ("spectral_mesh.py", "moving_mesh.py", "equivariant_mesh.py", "mesh_operator.py")
    sources = (Path(__file__), HERE/"DEVICE_SHARING_PLAN.md", HERE/"device_sharing_plan.json",
               *(EXAMPLES/name for name in names), BENCHMARKS/"compare_nexde.py", BENCHMARKS/"matched_targets.py")
    emit({"kind": "metadata", "system": platform.platform(), "device": args.device, "gpu": gpu,
          "cases": cases, "seeds": seeds, "arms": ARMS, "frozen_run": not args.smoke,
          "wheel": args.wheel.name, "wheel_sha256": verify_wheel(args.wheel),
          "versions": _versions(("nexde", "numpy", "jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda13-plugin")),
          "inputs_sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in sources}})
    errors = 0
    with TemporaryDirectory(prefix="nexde-shared-mesh-") as directory:
        for index, spec in enumerate(cases):
            for seed in seeds:
                arms = list(ARMS)
                random.Random(seed+index).shuffle(arms)
                rows, directions = {}, {}
                for arm in arms:
                    path = Path(directory)/f"{index}-{seed}-{arm}.npy"
                    row = rows[arm] = trial(args, arm, spec, seed, path)
                    emit(row)
                    if row["status"] == "ok":
                        directions[arm] = np.load(path, allow_pickle=False)
                    else:
                        errors += 1
                for other in ("native-single", "jax-single", "jax-shared"):
                    emit(_pair(rows["native-shared"], rows[other], directions, {"field_error": plan["target"]}, plan,
                               require_observed=True))
    emit({"kind": "complete", "trials": len(seeds)*len(cases)*len(ARMS), "errors": errors})
    return bool(errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--timeout", type=float, default=360)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--arm", choices=ARMS, help=argparse.SUPPRESS)
    parser.add_argument("--case", help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--gradient", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--started", type=float, help=argparse.SUPPRESS)
    args = parser.parse_args()
    plan = json.loads((HERE/"device_sharing_plan.json").read_text())
    if args.worker:
        worker(args, plan, next(spec for spec in plan["cases"] if spec["name"] == args.case))
        return 0
    if args.wheel is None:
        parser.error("supply the installed candidate wheel")
    os.environ.pop("PYTHONPATH", None)
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1",
                      BLIS_NUM_THREADS="1", JAX_ENABLE_COMPILATION_CACHE="false", XLA_PYTHON_CLIENT_PREALLOCATE="false",
                      NVIDIA_TF32_OVERRIDE="0", CUDA_CACHE_DISABLE="1", JAX_DEFAULT_MATMUL_PRECISION="highest",
                      JAX_PLATFORMS=args.device)
    if args.device == "cpu":
        os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=2 --xla_cpu_multi_thread_eigen=false"
    return suite(args, plan)


if __name__ == "__main__":
    raise SystemExit(main())
