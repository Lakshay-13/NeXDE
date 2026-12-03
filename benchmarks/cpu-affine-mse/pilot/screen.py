"""Compare fixed pointwise affine MSE lowering on Apple CPU at 1,500 updates."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import compare_nexde as bench

CASES = ("poisson1d", "poisson2d-8192", "heat1d-4096", "clamped-beam", "condition-bundle", "spherical-shell", "index1-dae")
SEED = 109732
def fixed_mse(group):
    from nexde._readout import _affine_residual
    planes = len(group.plan.keys)
    components = group.terms[0].components
    rows = group.ranges[-1][1]
    equations = max(len(term.graphs) for term in group.terms)
    if equations > 4 or equations * planes * rows * components > (1 << 19):
        return None
    shape = (planes, rows, components)
    offsets = np.zeros((equations, rows), dtype=group.stack.dtype)
    weights = np.zeros_like(offsets)
    slopes = np.zeros((equations, *shape), dtype=group.stack.dtype)
    for term, (start, stop) in zip(group.terms, group.ranges):
        n = stop - start
        if term.loss_function != "mse":
            return None
        zero = np.zeros((planes, n, components), dtype=group.stack.dtype)
        primal = zero if term.transform is None else term.transform.forward(zero)
        for equation, graph in enumerate(term.graphs):
            if (graph.row_counts[graph.root] != n or graph.maps or graph.tensors or graph.parameter_slots
                    or not _affine_residual(graph)
                    or any(active and node.op == "pow" and node.value == 0
                           for active, (node, _) in zip(graph.active, graph.nodes))):
                return None
            values = graph.values(primal)
            offsets[equation, start:stop] = values[graph.root]
            local = np.zeros_like(zero)
            for (slot, comp), slope in graph.gradients(np.ones(n, dtype=zero.dtype), values):
                local[slot, :, comp] += slope
            slopes[equation, :, start:stop] = local if term.transform is None else term.transform.pullback(local)
            weights[equation, start:stop] = (term.weight/n if term.sample_weights is None
                                            else term.weight*term.sample_weights)
    if not all(np.isfinite(array).all() for array in (offsets, slopes, weights)):
        return None
    directions = []
    for table in slopes:
        slots = []
        for k in range(planes):
            for i in range(components):
                scale = np.ascontiguousarray(table[k, :, i])
                if np.any(scale):
                    slots.append((k, i, scale[0] if np.all(scale == scale[0]) else scale))
        directions.append(slots)

    def evaluate(jet):
        bars = np.zeros_like(jet)
        loss = 0.
        for offset, weight, slots in zip(offsets, weights, directions):
            residual = offset.copy()
            for k, i, scale in slots:
                if np.isscalar(scale) and scale == 1:
                    residual += jet[k, :, i]
                else:
                    residual += scale * jet[k, :, i]
            direction = weight * residual
            loss += np.dot(direction, residual)
            direction *= 2
            for k, i, scale in slots:
                bars[k, :, i] += scale * direction
        return loss, bars, None

    return evaluate

def worker(args, config, spec):
    if args.method == "cpu-affine":
        original = bench._arm
        def wrapped(method, case, device, dtype, controls, rates):
            fit, peak = original("nexde", case, device, dtype, controls, rates)
            for group in fit.trainer.groups:
                group.affine_mse = fixed_mse(group)
            return fit, peak
        bench._arm = wrapped
    bench._worker(args, config, spec)

def run(args, config, specs):
    bench.__file__ = __file__
    bench.emit({"kind":"metadata", "device":"cpu", "cases":CASES, "seeds":[SEED], "steps":config["steps"],
                "wheel_sha256":bench.verify_wheel(args.wheel), "platform":sys.platform, "load":os.getloadavg(),
                "input_sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                (Path(__file__), bench.FROZEN, bench.HERE/"target_suite.json")},
                "versions":bench._versions(("nexde","numpy","jax","jaxlib","cloudpickle"))})
    errors = 0
    with TemporaryDirectory() as tmp:
        for index, name in enumerate(CASES):
            methods = ("nexde","cpu-affine") if index%2 == 0 else ("cpu-affine","nexde")
            results, grads = {}, {}
            for method in methods:
                gradient = Path(tmp)/"gradient.npy"
                row = bench._trial(args,method,name,SEED,gradient)
                results[method] = row
                if row["status"] == "ok":
                    grads[method] = np.load(gradient, allow_pickle=False)
                else:
                    errors += 1
                bench.emit(row)
            bench.emit(bench._pair(results["cpu-affine"],results["nexde"],grads,specs[name],config))
    bench.emit({"kind":"complete","trials":2*len(CASES),"errors":errors})
    return int(bool(errors))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel",type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--worker",action="store_true")
    parser.add_argument("--method")
    parser.add_argument("--case")
    parser.add_argument("--seed",type=int)
    parser.add_argument("--gradient",type=Path)
    parser.add_argument("--started",type=float)
    parser.add_argument("--timeout",type=float,default=180.)
    args = parser.parse_args()
    args.dev_steps = None
    cfg = json.loads(bench.FROZEN.read_text())
    specs = {case["name"]:case for case in json.loads((bench.HERE/"target_suite.json").read_text())["cases"]}
    if args.worker:
        worker(args,cfg,specs[args.case])
        return 0
    return run(args,cfg,specs)

if __name__ == "__main__":
    raise SystemExit(main())
