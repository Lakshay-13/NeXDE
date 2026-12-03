"""Compare CUDA XLA Adam state layouts and loop forms on fixed PINN workloads."""

import argparse
from hashlib import sha256
from itertools import accumulate
import json
from math import prod
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

import compare_cuda_xla
import compare_nexde as matched


CASES = ("poisson1d", "poisson2d-8192", "heat1d-8192", "inverse-diffusion", "caputo")
SEEDS = (96907, 96931)
BASE = "xla-current"
VARIANTS = (BASE, "xla-dynamic", "xla-packed", "xla-packed-dynamic")
CONTROLS = ("nexde", "mlx-ad", "mlx-jet-ad", "pinnx")


def configure_trainer(self, packed, dynamic):
    xp = self.backend.xp
    lax = self.backend.jax.lax
    beta1, beta2 = self.betas
    epsilon = self.epsilon

    if packed:
        shapes = tuple(value.shape for value in self.model._state())
        offsets = tuple(accumulate((prod(shape) for shape in shapes), initial=0))

        def pack(values):
            return xp.concatenate(tuple(value.reshape(-1) for value in values))

        def unpack(vector):
            return tuple(vector[a:b].reshape(shape) for a, b, shape in zip(offsets, offsets[1:], shapes))

        def encode(values):
            return tuple(map(pack, values))

        def decode(values):
            return tuple(map(unpack, values))

        def loss_gradient(parameters, weights):
            loss, gradient = self._loss_and_gradient(unpack(parameters), weights)
            return loss, pack(gradient)

        def update(p, m, v, correction, gradient):
            m = beta1 * m + (1 - beta1) * gradient
            v = beta2 * v + (1 - beta2) * (gradient * gradient)
            p = p - correction[0] * m / (xp.sqrt(v) / correction[1] + epsilon)
            return p, m, v
    else:
        encode = decode = lambda state: state
        unpack = lambda gradient: gradient
        loss_gradient = self._loss_and_gradient

        def update(p, m, v, correction, gradient):
            m = tuple(beta1 * prev + (1 - beta1) * g for prev, g in zip(m, gradient))
            v = tuple(beta2 * prev + (1 - beta2) * (g * g) for prev, g in zip(v, gradient))
            p = tuple(value - correction[0] * a / (xp.sqrt(b) / correction[1] + epsilon)
                      for value, a, b in zip(p, m, v))
            return p, m, v

    def block(state, corrections, count, weights=None):
        encoded = encode(state)
        initial = encoded, xp.zeros_like(corrections[0, 0]), encoded[1]

        def step(carry, correction):
            (p, m, v), _, _ = carry
            loss, gradient = loss_gradient(p, weights)
            return update(p, m, v, correction, gradient), loss, gradient

        if dynamic:
            state, loss, gradient = lax.fori_loop(
                0, count, lambda index, carry: step(carry, corrections[index]), initial)
        else:
            def scan_step(carry, item):
                index, correction = item
                carry = lax.cond(index < count, lambda old: step(old, correction), lambda old: old, carry)
                return carry, None

            (state, loss, gradient), _ = lax.scan(scan_step, initial, (xp.arange(len(corrections)), corrections))
        return decode(state), loss, unpack(gradient)

    self._training_block = self.backend.compile(block, True)


def worker():
    index = sys.argv.index("--method") + 1
    method = sys.argv[index]
    if method not in VARIANTS:
        return compare_cuda_xla._worker()
    if method != BASE:
        from nexde import Trainer

        original = Trainer._compile_steps

        def compile_steps(self):
            original(self)
            if self._training_block is not None and self.backend.device.startswith("cuda-xla"):
                configure_trainer(self, "packed" in method, "dynamic" in method)

        Trainer._compile_steps = compile_steps
    sys.argv[index] = "nexde-cuda-xla"
    return compare_cuda_xla._worker()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", required=True, type=Path)
    parser.add_argument("--case", action="append")
    parser.add_argument("--variant", action="append", choices=VARIANTS[1:])
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--frozen", action="store_true")
    parser.add_argument("--timeout", type=float, default=180.)
    args = parser.parse_args()
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not device.startswith("GPU-") or "," in device:
        parser.error("select one physical NVIDIA GPU by UUID")
    args.device, args.dev_steps = "cuda", None
    suite_file = matched.HERE / "target_suite.json"
    suite = json.loads(suite_file.read_text())
    config = json.loads(matched.FROZEN.read_text())
    specs = {row["name"]: row for row in suite["cases"]}
    cases = tuple(args.case or CASES)
    if not all(case in specs for case in cases) or args.timeout <= 0:
        parser.error("select workloads from the matched suite and give a positive timeout")
    seeds = tuple(config["seeds"]) if args.frozen else SEEDS
    variants = (BASE, *args.variant) if args.variant else VARIANTS
    controls = CONTROLS if args.controls else ()
    methods = (*variants, *controls)
    files = (Path(__file__), Path(compare_cuda_xla.__file__), Path(matched.__file__),
             suite_file, matched.FROZEN, matched.HERE / "matched_adapters.py", matched.HERE / "target_cases.py")
    gpu = subprocess.check_output(
        ["nvidia-smi", "--id", device, "--query-gpu=name,driver_version", "--format=csv,noheader"],
        text=True, timeout=10).strip()
    matched.emit(dict(kind="metadata", cases=cases, seeds=seeds, methods=methods, device="cuda", gpu=gpu,
                      frozen=args.frozen, wheel_sha256=matched.verify_wheel(args.wheel),
                      versions=matched._versions(("nexde", "numpy", "jax", "jaxlib", "mlx", "pinnx")),
                      inputs_sha256={file.name: sha256(file.read_bytes()).hexdigest() for file in files}))
    matched.__file__ = __file__
    errors = trials = 0
    for i, case in enumerate(cases):
        for j, seed in enumerate(seeds):
            offset = (i + j) % len(methods)
            order = methods[offset:] + methods[:offset]
            if j % 2:
                order = order[::-1]
            with TemporaryDirectory(prefix="nexde-xla-state-") as directory:
                records, gradients = {}, {}
                for method in order:
                    gradient = Path(directory, method + ".npy")
                    row = matched._trial(args, method, case, seed, gradient)
                    records[method] = row
                    if row["status"] == "ok":
                        gradients[method] = np.load(gradient, allow_pickle=False)
                    else:
                        errors += 1
                    trials += 1
                    matched.emit(row)
                refs = (BASE, *controls)
                for method in variants[1:]:
                    for control in refs:
                        matched.emit(matched._pair(records[method], records[control], gradients, specs[case], config))
    matched.emit(dict(kind="complete", trials=trials, errors=errors))
    return int(errors != 0)


if __name__ == "__main__":
    raise SystemExit(worker() if "--worker" in sys.argv else main())
