"""Diagnose CUDA MLX inspection and Adam correction inputs on an installed wheel."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from compare_nexde import FROZEN, HERE, _pair, _trial, emit, verify_wheel


CASES = ("poisson1d", "heat1d-4096", "inverse-diffusion", "damped-oscillator",
         "caputo", "spherical-shell", "index1-dae")
SEEDS = (99781, 99787, 99809)
METHODS = ("stock", "compiled-inspection", "shared-inspection", "batched-corrections")


def worker():
    import compare_nexde as matched
    from nexde import Trainer

    method_index = sys.argv.index("--method") + 1
    method = sys.argv[method_index]
    sys.argv[method_index] = "nexde"
    build = Trainer._compile_steps
    inspect = Trainer.loss_and_gradient

    def compile_steps(self):
        build(self)
        if self.backend.device != "cuda-mlx" or not self.compiled or self.optimizer != "adam":
            return
        backend = self.backend
        if method == "compiled-inspection":
            self._evaluate_loss_gradient = backend.compile(self._loss_and_gradient, True)
        if method == "shared-inspection":
            beta1, beta2 = self.betas
            epsilon = self.epsilon

            def train(parameters, old_m, old_v, corrections, weights=None):
                loss, grad = self._loss_and_gradient(parameters, weights)
                m = tuple(beta1*old + (1-beta1)*g for old, g in zip(old_m, grad))
                v = tuple(beta2*old + (1-beta2)*(g*g) for old, g in zip(old_v, grad))
                updated = tuple(p - corrections[0]*a / (backend.xp.sqrt(b)/corrections[1] + epsilon)
                                for p, a, b in zip(parameters, m, v))
                return updated, m, v, loss, grad

            self._trial_step_with_gradient = backend.compile(train, True)
            self._training_step = lambda *args: self._trial_step_with_gradient(*args)[:4]

    def loss_and_gradient(self):
        if not hasattr(self, "_trial_step_with_gradient"):
            return inspect(self)
        backend = self.backend
        with backend.scope():
            zero_update = backend.array((0., 1.))
            _, _, _, loss, grad = self._trial_step_with_gradient(
                self.model._state(), self.m, self.v, zero_update, *self._weight_inputs)
            backend.evaluate(loss, grad)
            return float(backend.host(loss)), tuple(backend.host(g) for g in grad)

    def advance_with_batch(self, count, *, report, submit=None):
        end = self.iteration + count
        beta1, beta2 = self.betas
        state = (self.model._state(), self.m, self.v)
        initial = state
        values = [(self.lr/(1-beta1**i), math.sqrt(1-beta2**i)) for i in range(self.iteration + 1, end + 1)]
        with self.backend.scope():
            corrections = self.backend.array(values)
            for i in range(count):
                before_update = state
                parameters, m, v, loss = self._training_step(*state, corrections[i], *self._weight_inputs)
                state = (parameters, m, v)
            if report:
                self.backend.evaluate(*state, loss)
                scalar = float(self.backend.host(loss))
                if not math.isfinite(scalar):
                    self._set_adam_state(before_update)
                    self.iteration = end - 1
                    raise FloatingPointError(f"nonfinite loss at iteration {end}")
            elif submit is None:
                self.backend.evaluate(*state)
            else:
                submit(*state)
                self.backend.evaluate(*initial)
            self._set_adam_state(state)
            self.iteration = end
        return scalar if report else None

    if method != "stock":
        Trainer._compile_steps = compile_steps
        if method == "shared-inspection":
            Trainer.loss_and_gradient = loss_and_gradient
        if method == "batched-corrections":
            Trainer._advance = advance_with_batch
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
