"""Diagnose CUDA MLX objective binding and sparse output projection on an installed wheel."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from compare_nexde import FROZEN, HERE, _pair, _trial, emit, verify_wheel


CASES = ("poisson1d", "poisson2d-4096", "heat1d-8192", "inverse-diffusion", "damped-oscillator",
         "clamped-beam", "caputo", "condition-bundle", "spherical-shell", "index1-dae")
SEEDS = (99833, 99839, 99847)
METHODS = ("stock", "batched-preparation", "packed-readout")


def worker():
    import compare_nexde as matched
    from nexde import Trainer
    from nexde import jets, solver

    method_index = sys.argv.index("--method") + 1
    method = sys.argv[method_index]
    sys.argv[method_index] = "nexde"
    old_prepare = Trainer._prepare_terms
    old_group = solver._TermGroup.__init__
    old_project = jets._sparse_readout
    old_pullback = solver.pullback

    def prepare(self, terms):
        backend = self.backend
        pending = []
        evaluate = backend.evaluate
        backend.evaluate = lambda *arrays: pending.extend(arrays)
        try:
            result = old_prepare(self, terms)
        finally:
            del backend.evaluate
        with backend.scope():
            evaluate(*pending)
        return result

    def group(self, plan, terms, backend, **kwargs):
        old_group(self, plan, terms, backend, **kwargs)
        if (backend.device.startswith("cuda-mlx") and self.operator is None
                and all(term.transform is None for term in self.terms)):
            used = {axes for term in self.terms for graph in term.graphs for _, axes in graph.fields}
            if 0 < len(used) < len(plan.keys):
                self.output_slots = tuple(k for k, axes in enumerate(plan.keys) if axes in used)

    def take(stack, slots, xp):
        start = slots[0]
        if tuple(range(start, start + len(slots))) == slots:
            return stack[start:start + len(slots)]
        return xp.stack([stack[i] for i in slots])

    def lay_out(compact, depth, slots, xp):
        planes = dict(zip(slots, compact))
        zero = xp.zeros_like(compact[0])
        return xp.stack([planes.get(i, zero) for i in range(depth)])

    def project(stack, weight, bias, slots, xp):
        if xp.__name__ != "mlx.core":
            return old_project(stack, weight, bias, slots, xp)
        active = take(stack, slots, xp)
        planes = (active.reshape(-1, stack.shape[-1]) @ weight).reshape(len(slots), stack.shape[1], -1)
        if slots[0] == 0:
            planes = xp.concatenate(((planes[0] + bias)[None], planes[1:]), axis=0)
        return lay_out(planes, stack.shape[0], slots, xp)

    def pullback(direction, tape, plan, xp, *, accelerator=None, output_slots=None, input_adjoint=False):
        if (output_slots is None or xp.__name__ != "mlx.core" or len(tape) == 1 or input_adjoint):
            return old_pullback(direction, tape, plan, xp, accelerator=accelerator,
                                output_slots=output_slots, input_adjoint=input_adjoint)
        features, _, _, weight = tape[-1]
        selected = take(direction, output_slots, xp)
        flat_direction = selected.reshape(-1, selected.shape[-1])
        flat_features = take(features, output_slots, xp).reshape(-1, features.shape[-1])
        readout_weight = flat_features.T @ flat_direction
        readout_bias = xp.sum(direction[0], axis=0)
        hidden_direction = (flat_direction @ weight.T).reshape(len(output_slots), features.shape[1], -1)
        hidden_direction = lay_out(hidden_direction, len(plan.keys), output_slots, xp)
        prior = old_pullback(hidden_direction, tape[:-1], plan, xp, accelerator=accelerator)
        return *prior, readout_weight, readout_bias

    if method == "batched-preparation":
        Trainer._prepare_terms = prepare
    if method == "packed-readout":
        solver._TermGroup.__init__ = group
        solver.pullback = pullback
        jets._sparse_readout = project
    return matched.main()


def run(args):
    import compare_nexde as matched
    import numpy as np

    target = HERE / "target_suite.json"
    cases = {case["name"]: case for case in json.loads(target.read_text())["cases"]}
    cfg = json.loads(FROZEN.read_text())
    sources = (Path(__file__), Path(matched.__file__), FROZEN, target,
               HERE / "target_cases.py", HERE / "matched_adapters.py")
    gpu = subprocess.check_output(
        ["nvidia-smi", "--id", os.environ["CUDA_VISIBLE_DEVICES"], "--query-gpu=name,driver_version",
         "--format=csv,noheader"], text=True, timeout=10).strip()
    emit({"kind": "metadata", "nexde": version("nexde"), "mlx": version("mlx"), "gpu": gpu,
          "wheel_sha256": verify_wheel(args.wheel), "cases": CASES, "seeds": SEEDS, "methods": METHODS,
          "selection": {"all_accuracy_pairs": True, "minimum_pooled_target_saving": .03,
                        "maximum_pooled_warm_ratio": 1.05},
          "sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in sources}})
    params = SimpleNamespace(device="cuda", dev_steps=None, timeout=args.timeout)
    matched.__file__ = str(Path(__file__).resolve())
    errors = trials = 0
    for case_index, case in enumerate(CASES):
        for seed_index, seed in enumerate(SEEDS):
            pivot = (case_index + seed_index) % len(METHODS)
            methods = METHODS[pivot:] + METHODS[:pivot]
            if seed_index % 2:
                methods = methods[::-1]
            with TemporaryDirectory(prefix="nexde-inspection-") as folder:
                rows, gradients = {}, {}
                for method in methods:
                    path = Path(folder, method + ".npy")
                    row = _trial(params, method, case, seed, path)
                    rows[method] = row
                    if row["status"] == "ok":
                        gradients[method] = np.load(path, allow_pickle=False)
                    else:
                        errors += 1
                    emit(row)
                    trials += 1
                if len(gradients) == len(METHODS):
                    for method in METHODS[1:]:
                        emit(_pair(rows[method], rows["stock"], gradients, cases[case], cfg))
    emit({"kind": "complete", "trials": trials, "errors": errors})
    return int(errors != 0)


if __name__ == "__main__":
    if "--worker" in sys.argv:
        sys.exit(worker())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=90.)
    sys.exit(run(parser.parse_args()))
