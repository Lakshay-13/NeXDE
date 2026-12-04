"""Screen bound affine residuals and shared coordinate reductions on CUDA."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

import compact_probe
import coordinate_probe
import compare_nexde as matched


BASE, CAPTURE = "xla-current", "xla-current-capture"
CANDIDATES = ("xla-reduced", "xla-affine", "xla-reduced-affine")
CONTROLS = (compact_probe.JAX, f"{compact_probe.JAX}-capture")
CASES = ("caputo", "clamped-beam", "condition-bundle", "poisson2d-8192", "heat1d-4096", "inverse-diffusion")
SEED = 113039


def pointwise(tables, backend):
    offsets, slopes, weights, masks = tables
    equations = []
    components = slopes.shape[-1]
    for offset, table, weight, mask in zip(offsets, slopes, weights, masks[:, 0]):
        slots = []
        for i in range(table.shape[0] * components):
            if int(mask) & (1 << i):
                plane, component = divmod(i, components)
                scale = table[plane, :, component]
                slots.append((i, backend.array(scale[0] if np.all(scale == scale[0]) else scale)))
        equations.append((backend.array(offset), backend.array(weight), tuple(slots)))
    xp = backend.xp

    def evaluate(jet):
        outputs = [None] * (jet.shape[0] * components)
        loss = 0
        for offset, weights, slots in equations:
            residual = offset
            for i, slope in slots:
                plane, component = divmod(i, components)
                residual = residual + slope * jet[plane, :, component]
            direction = 2 * (weights * residual)
            loss = loss + xp.sum(weights * (residual * residual))
            for i, slope in slots:
                force = slope * direction
                outputs[i] = force if outputs[i] is None else outputs[i] + force
        zero = xp.zeros_like(jet[0, :, 0])
        adjoint = xp.stack([zero if value is None else value for value in outputs])
        return loss, adjoint.reshape((jet.shape[0], components, jet.shape[1])).transpose(0, 2, 1), None

    return evaluate


def quadrature_layout(graph, points):
    from nexde._readout import _affine_residual

    if graph.result_shape or graph.tensors or graph.parameter_slots or not _affine_residual(graph):
        return None
    dependencies = []
    shape = None
    for i, (node, args) in enumerate(graph.nodes):
        path = 0
        for arg in args:
            path |= dependencies[arg]
        if node.op == "field":
            path = 1
        if path and i in graph.maps:
            if node.op == "quadrature" and path == 1 and shape is None:
                shape = node.value.shape
                path = 2
            elif node.op != "select" or graph.row_counts[i] != graph.row_counts[args[0]]:
                return None
        if path and node.op == "pow" and node.value == 0:
            return None
        dependencies.append(path)
    if shape is None or dependencies[graph.root] != 2:
        return None
    if shape[0] != graph.row_counts[graph.root] or shape[0] * shape[1] != points:
        return None
    return shape


def quadrature(group, backend):
    if len(group.terms) != 1:
        return None
    term, = group.terms
    count = term.stack.shape[-2]
    if term.loss_function != "mse" or len(term.graphs) != 1:
        return None
    graph, = term.graphs
    shape = quadrature_layout(graph, count)
    if shape is None or (term.sample_weights is not None and term.sample_weights.shape != shape[:1]):
        return None
    rows, nodes = shape
    planes, components = len(term.plan.keys), term.components
    if planes * count * components > 1 << 19:
        return None
    xp = backend.xp
    zero = backend.array(np.zeros((planes, count, components)))
    transformed = zero if term.transform is None else term.transform.forward(zero)
    values = graph.values(transformed)
    offset = values[graph.root]
    slopes = [[xp.zeros_like(zero[0, :, 0]) for _ in range(components)] for _ in range(planes)]
    for (plane, component), value in graph.gradients(xp.ones_like(offset), values):
        slopes[plane][component] = slopes[plane][component] + value
    slopes = xp.stack([xp.stack(row, axis=1) for row in slopes])
    if term.transform is not None:
        slopes = term.transform.pullback(slopes)
    if not np.isfinite(backend.host(offset)).all() or not np.isfinite(backend.host(slopes)).all():
        return None
    weights = term.weight / rows if term.sample_weights is None else term.weight * term.sample_weights

    def evaluate(jet):
        residual = offset + xp.sum((slopes * jet).reshape(planes, rows, nodes, components), axis=(0, 2, 3))
        direction = (2 * (weights * residual))[None, :, None, None]
        adjoint = (slopes.reshape(planes, rows, nodes, components) * direction).reshape(jet.shape)
        return xp.sum(weights * (residual * residual)), adjoint, None

    return evaluate


def bind_affines():
    from nexde import MLP, Trainer
    from nexde._pointwise_mse import affine_tables
    from nexde.solver import _TermGroup

    original = Trainer._prepare_terms

    def prepare(trainer, inputs):
        terms, groups = original(trainer, inputs)
        backend = trainer.backend
        if (backend.device.startswith("cuda-xla") and trainer.compiled and type(trainer.model) is MLP
                and trainer.optimizer == "adam" and not trainer._dynamic_weights and not trainer.model.coefficient_names):
            with backend.scope():
                for group in groups:
                    if type(group) is not _TermGroup:
                        continue
                    tables = affine_tables(group.terms, group.ranges, backend)
                    group.affine_mse = quadrature(group, backend) if tables is None else pointwise(tables, backend)
        return terms, groups

    Trainer._prepare_terms = prepare


def worker():
    slot = sys.argv.index("--method") + 1
    method = sys.argv[slot]
    if method in CANDIDATES:
        if "reduced" in method:
            coordinate_probe.install()
        if "affine" in method:
            bind_affines()
        sys.argv[slot] = CAPTURE
    return compact_probe.worker()


def main():
    if "--worker" in sys.argv:
        return worker()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=120.)
    args = parser.parse_args()
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not gpu.startswith("GPU-") or "," in gpu or args.timeout <= 0:
        parser.error("select one physical NVIDIA GPU by UUID and a positive timeout")
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      JAX_ENABLE_COMPILATION_CACHE="false", CUDA_CACHE_DISABLE="1",
                      XLA_PYTHON_CLIENT_PREALLOCATE="false", NVIDIA_TF32_OVERRIDE="0")
    args.device, args.dev_steps = "cuda", None
    config = json.loads(matched.FROZEN.read_text())
    suite = matched.HERE / "target_suite.json"
    cases = {row["name"]: row for row in json.loads(suite.read_text())["cases"]}
    methods = (BASE, CAPTURE, *CANDIDATES, *CONTROLS)
    paths = (Path(__file__), Path(compact_probe.__file__), Path(coordinate_probe.__file__), Path(matched.__file__),
             matched.HERE / "matched_adapters.py", matched.FROZEN, suite)
    matched.emit(dict(
        kind="metadata", cases=CASES, seed=SEED, methods=methods, steps=config["steps"],
        gpu=subprocess.check_output(["nvidia-smi", "-i", gpu, "--query-gpu=name,driver_version", "--format=csv,noheader"],
                                    text=True, timeout=10).strip(),
        wheel=args.wheel.name, wheel_sha256=matched.verify_wheel(args.wheel),
        versions=matched._versions(("nexde", "jax", "jaxlib", "numpy")),
        inputs_sha256={file.name: sha256(file.read_bytes()).hexdigest() for file in paths},
        require_observed_updates=True,
    ))
    matched.__file__ = __file__
    errors = 0
    with TemporaryDirectory(prefix="nexde-cuda-affine-residual-") as scratch:
        for i, case in enumerate(CASES):
            order = methods[i:] + methods[:i]
            rows, gradients = {}, {}
            for method in reversed(order) if i % 2 else order:
                path = Path(scratch, f"{method}.npy")
                row = matched._trial(args, method, case, SEED, path)
                if row["status"] == "ok":
                    if row.get("observed_updates") != config["steps"]:
                        raise RuntimeError(f"{method} reported a different optimizer budget")
                    gradients[method] = np.load(path, allow_pickle=False)
                else:
                    errors += 1
                rows[method] = row
                matched.emit(row)
            for candidate in CANDIDATES:
                for reference in (BASE, CAPTURE, *CONTROLS):
                    matched.emit(matched._pair(rows[candidate], rows[reference], gradients, cases[case], config,
                                               require_observed=True))
    matched.emit(dict(kind="complete", trials=len(CASES) * len(methods), errors=errors))
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
