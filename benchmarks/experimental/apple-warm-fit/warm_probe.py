"""Isolate residual, readout, and loop costs using the published matched scorer."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import inspect
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

import compare_nexde as matched


CASES = {
    "cpu": ("poisson2d-4096", "heat1d-8192", "clamped-beam"),
    "metal": ("poisson2d-4096", "clamped-beam"),
}
METHODS = {
    "cpu": ("nexde-xla", "sparse-affine", "dense-readout", "compact-loop", "jax-jet-ad"),
    "metal": ("nexde", "sparse-affine", "mlx-jet-ad"),
}
SEED = 107091


def _typed_term_tables():
    from nexde import _cuda_affine_mse as cuda

    original = inspect.getsource(cuda._bind_term)
    source = original.replace("np.float32", "np.dtype(backend.dtype_name)")
    namespace = vars(cuda).copy()
    exec(compile(source, "<dtype-aware binder>", "exec"), namespace)
    return namespace["_bind_term"]


def _bind_sparse(group, backend, bind):
    if group.operator is not None or group.shared_points:
        return None
    from nexde._readout import _affine_residual

    xp = backend.xp
    planes = len(group.plan.keys)
    components = group.terms[0].components
    selections = []
    for term, (start, stop) in zip(group.terms, group.ranges):
        count = stop - start
        if term.loss_function != "mse" or len(term.graphs) * planes * count * components > 2**19:
            return None
        if any(graph.row_counts[graph.root] != count or graph.maps or graph.tensors or graph.parameter_slots
               or not _affine_residual(graph)
               or any(active and node.op == "pow" and node.value == 0
                      for active, (node, _) in zip(graph.active, graph.nodes))
               for graph in term.graphs):
            return None
        offset, slope, weight, _ = bind(term, backend, (planes, count, components), len(term.graphs))
        if not all(np.isfinite(table).all() for table in (offset, slope, weight)):
            return None
        equations = []
        for eq in range(len(term.graphs)):
            inputs = [(plane, col, values[0].item() if np.all(values == values[0]) else backend.array(values))
                      for plane in range(planes) for col in range(components)
                      if np.any(values := slope[eq, plane, :, col])]
            constant = offset[eq]
            constant = constant[0].item() if np.all(constant == constant[0]) else backend.array(constant)
            equations.append((constant, inputs))
        selections.append((start, stop, term.weight, term.sample_weights, equations))

    def loss(derivatives):
        losses, adjoints = [], []
        for a, b, scale, samples, equations in selections:
            template = derivatives[0, a:b, 0]
            columns = [[None] * components for _ in range(planes)]
            for offset, inputs in equations:
                residual = xp.zeros_like(template) + offset
                for plane, col, slope in inputs:
                    current = derivatives[plane, a:b, col]
                    residual = residual + (current if type(slope) is float and slope == 1 else current * slope)
                sq = residual * residual
                losses.append(scale * (xp.mean(sq) if samples is None else xp.sum(sq * samples)))
                direction = residual * (2 * scale / (b-a)) if samples is None else (2 * scale) * (residual * samples)
                for plane, col, slope in inputs:
                    current = direction if type(slope) is float and slope == 1 else direction * slope
                    previous = columns[plane][col]
                    columns[plane][col] = current if previous is None else previous + current
            zero = xp.zeros_like(template)
            adjoints.append(xp.stack([xp.stack([zero if v is None else v for v in row], axis=1)
                                      for row in columns], axis=0))
        return sum(losses), adjoints[0] if len(adjoints) == 1 else xp.concatenate(adjoints, axis=1), None

    return loss


def _compact_loop(trainer):
    # Retain the original executable for loss inspection. During training use
    # the state-only loop for the first count-1 updates and carry no gradients.
    xp, lax = trainer.backend.xp, trainer.backend.jax.lax
    beta1, beta2 = trainer.betas
    epsilon = trainer.epsilon
    inspect_gradient = trainer._training_block

    def one(state, correction, weights):
        p, m, v = state
        loss, grad = trainer._loss_and_gradient(p, weights)
        m = tuple(beta1 * prev + (1-beta1) * g for prev, g in zip(m, grad))
        v = tuple(beta2 * prev + (1-beta2) * (g*g) for prev, g in zip(v, grad))
        p = tuple(x-correction[0] * a / (xp.sqrt(b) / correction[1] + epsilon)
                  for x, a, b in zip(p, m, v))
        return (p, m, v), loss

    def block(state, corrections, count, weights=None):
        state = lax.fori_loop(0, count-1, lambda index, carry: one(carry, corrections[index], weights)[0], state)
        return one(state, corrections[count-1], weights)

    update = trainer.backend.compile(block, True)

    def combined(state, corrections, count, *weights):
        if count == 1:
            return inspect_gradient(state, corrections, count, *weights)
        state, loss = update(state, corrections, count, *weights)
        return state, loss, None

    trainer._training_block = combined


def _worker(args, cfg, spec):
    if args.method in ("sparse-affine", "dense-readout", "compact-loop"):
        original = matched._arm

        def arm(method, case, device, dtype, controls, rates):
            route = "nexde-xla" if device == "cpu" else "nexde"
            fit, peak = original(route, case, device, dtype, controls, rates)
            if method == "sparse-affine":
                bind = _typed_term_tables()
                with fit.backend.scope():
                    for group in fit.trainer.groups:
                        group.affine_mse = _bind_sparse(group, fit.backend, bind)
                if not any(group.affine_mse is not None for group in fit.trainer.groups):
                    raise RuntimeError("the chosen case did not exercise affine binding")
            elif method == "dense-readout":
                for group in fit.trainer.groups:
                    group.output_slots = None
            else:
                _compact_loop(fit.trainer)
            return fit, peak

        matched._arm = arm
    matched._worker(args, cfg, spec)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", choices=METHODS, required=True)
    parser.add_argument("--case")
    parser.add_argument("--method")
    parser.add_argument("--gradient", type=Path)
    parser.add_argument("--started", type=float)
    parser.add_argument("--timeout", type=float, default=210)
    parser.add_argument("--dev-steps", type=int)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(matched.FROZEN.read_text())
    manifest = matched.HERE / "target_suite.json"
    specs = {item["name"]: item for item in json.loads(manifest.read_text())["cases"]}
    if args.worker:
        return _worker(args, cfg, specs[args.case])
    if args.wheel is None:
        parser.error("supply the installed wheel")
    cases = (args.case,) if args.case else CASES[args.device]
    methods = METHODS[args.device]
    matched.__file__ = __file__
    matched.emit({"kind": "metadata", "cases": cases, "methods": methods, "seed": args.seed,
                  "device": args.device, "steps": cfg["steps"] if args.dev_steps is None else args.dev_steps,
                  "platform": platform.platform(), "processor": subprocess.check_output(
                      ["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
                  "load_average_at_start": os.getloadavg(),
                  "versions": {p: version(p) for p in ("nexde", "numpy", "jax", "jaxlib", "mlx")},
                  "installed_wheel_sha256": matched.verify_wheel(args.wheel),
                  "sources": {p.name: sha256(p.read_bytes()).hexdigest() for p in (Path(__file__), manifest, matched.FROZEN)}})
    errors, ratios = 0, {}
    with TemporaryDirectory(prefix="nexde-warm-") as directory:
        for i, case in enumerate(cases):
            attempts, grads = {}, {}
            order = methods[i:] + methods[:i]
            if i % 2:
                order = order[::-1]
            for method in order:
                path = Path(directory) / (method + ".npy")
                row = matched._trial(args, method, case, args.seed, path)
                matched.emit(row)
                attempts[method] = row
                if row["status"] == "ok":
                    grads[method] = np.load(path, allow_pickle=False)
                else:
                    errors += 1
            for method in methods[1:]:
                for comparator in methods[:1] if method == methods[-1] else (methods[0], methods[-1]):
                    pair = matched._pair(attempts[method], attempts[comparator], grads, specs[case], cfg)
                    matched.emit(pair)
    matched.emit({"kind": "complete", "errors": errors})
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
