"""Measure CUDA XLA Adam loops with a shared gradient inspection executable."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

import compare_nexde as matched
import compare_cuda_xla as cuda
from state_probe import configure_trainer


HERE = Path(__file__).resolve().parent
AFFINE_REPLAY = HERE.parent / "cuda-affine-mse"
sys.path.insert(0, str(AFFINE_REPLAY))
from replay_wheels import _configure_independent_controls  # noqa: E402


BASE, DYNAMIC, COMPACT, JAX = "xla-current", "xla-dynamic", "xla-compact", "jax-jet-ad-cuda"
METHODS = (COMPACT, DYNAMIC, BASE, JAX)
CAPTURED = {method + "-capture": method for method in (BASE, DYNAMIC, JAX)}
CAPTURE_METHODS = (BASE, BASE + "-capture", DYNAMIC, DYNAMIC + "-capture", JAX, JAX + "-capture")
CONFIRMATION_METHODS = (BASE, DYNAMIC + "-capture", JAX, JAX + "-capture")
COMMANDS = "FUSION,CUBLAS,CUBLASLT,CUDNN,CUSTOM_CALL,DYNAMIC_SLICE_FUSION,CONDITIONAL,WHILE"
DEVELOPMENT_CASES = ("poisson2d-8192", "heat1d-4096", "inverse-diffusion", "clamped-beam", "caputo", "index1-dae")
DEVELOPMENT_SEED = 108301


def compact_loop(trainer):
    xp, lax = trainer.backend.xp, trainer.backend.jax.lax
    beta1, beta2 = trainer.betas
    epsilon = trainer.epsilon

    def block(state, corrections, count, weights=None):
        inspect = count == 0

        def update(index, carry):
            (parameters, old_m, old_v), _ = carry
            loss, gradient = trainer._loss_and_gradient(parameters, weights)
            correction = corrections[index]
            m = tuple(beta1 * prev + (1 - beta1) * g for prev, g in zip(old_m, gradient))
            v = tuple(beta2 * prev + (1 - beta2) * (g * g) for prev, g in zip(old_v, gradient))
            parameters = tuple(p - correction[0] * a / (xp.sqrt(b) / correction[1] + epsilon)
                               for p, a, b in zip(parameters, m, v))
            # The inspection call discards the optimizer state. Return the raw
            # gradient in the moment buffer without carrying a fourth state.
            output_m = tuple(lax.select(inspect, g, a) for a, g in zip(m, gradient))
            return (parameters, output_m, v), loss

        initial = state, xp.zeros_like(corrections[0, 0])
        return lax.fori_loop(0, xp.maximum(count, 1), update, initial)

    compiled = trainer.backend.compile(block, True)

    def run_block(state, corrections, count, *weights):
        updated, loss = compiled(state, corrections, count, *weights)
        return updated, loss, updated[1] if count == 0 else None

    def inspect():
        with trainer.backend.scope():
            state = trainer.model._state(), trainer.m, trainer.v
            _, loss, gradient = run_block(state, trainer._inspection_corrections, 0, *trainer._weight_inputs)
            trainer.backend.evaluate(loss, gradient)
            return float(trainer.backend.host(loss)), tuple(trainer.backend.host(g) for g in gradient)

    trainer._training_block = run_block
    trainer.loss_and_gradient = inspect


def worker():
    slot = sys.argv.index("--method") + 1
    method = sys.argv[slot]
    if method in CAPTURED:
        from nexde.backend import Backend

        method = CAPTURED[method]
        sys.argv[slot] = method
        original_compile = Backend.compile
        loop_name = "repeat" if method == JAX else "block"

        def compile_with_capture(backend, function, enabled):
            if enabled and backend.device.startswith("cuda-xla") and function.__name__ == loop_name:
                return backend.jax.jit(function, compiler_options={"xla_gpu_enable_command_buffer": COMMANDS})
            return original_compile(backend, function, enabled)

        Backend.compile = compile_with_capture
    if method == JAX:
        from matched_adapters import ArrayAD

        ArrayAD.completed_updates = property(lambda arm: arm.iteration)
        _configure_independent_controls()
        return matched.main()

    if method in (COMPACT, DYNAMIC):
        from nexde import Trainer

        original = Trainer._compile_steps

        def compile_steps(trainer):
            original(trainer)
            if trainer._training_block is None or not trainer.backend.device.startswith("cuda-xla"):
                return
            if method == COMPACT:
                compact_loop(trainer)
            else:
                configure_trainer(trainer, packed=False, dynamic=True)

        Trainer._compile_steps = compile_steps
    sys.argv[slot] = "nexde-cuda-xla"
    return cuda._worker()


def run(args):
    config = json.loads(matched.FROZEN.read_text())
    suite_file = matched.HERE / "target_suite.json"
    specs = {row["name"]: row for row in json.loads(suite_file.read_text())["cases"]}
    cases = tuple(args.case or (tuple(specs) if args.frozen else DEVELOPMENT_CASES))
    seeds = config["seeds"] if args.frozen else (DEVELOPMENT_SEED,)
    enable_capture = args.capture or args.confirm
    if args.confirm:
        methods = CONFIRMATION_METHODS
    elif args.capture:
        methods = CAPTURE_METHODS
    else:
        methods = METHODS
    references = {COMPACT: (BASE, JAX), DYNAMIC: (BASE, JAX)}
    if enable_capture:
        references = {candidate: (BASE, JAX, JAX + "-capture") for candidate in methods[:-2] if candidate != BASE}
    references[BASE] = (JAX, JAX + "-capture") if enable_capture else (JAX,)
    if enable_capture:
        references[JAX + "-capture"] = (JAX,)
    if not set(cases) <= specs.keys():
        raise ValueError("select cases from the representative suite")
    gpu = subprocess.check_output(
        ["nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"], "--query-gpu=name,driver_version",
         "--format=csv,noheader"], text=True, timeout=10).strip()
    sources = (Path(__file__), Path(matched.__file__), Path(cuda.__file__), matched.FROZEN, suite_file,
               HERE / "state_probe.py", AFFINE_REPLAY / "replay_wheels.py", matched.HERE / "target_cases.py",
               matched.HERE / "matched_adapters.py")
    matched.emit({
        "kind": "metadata", "cases": cases, "seeds": seeds, "methods": methods, "steps": config["steps"],
        "frozen": args.frozen, "gpu": gpu, "wheel": args.wheel.name, "wheel_sha256": matched.verify_wheel(args.wheel),
        "command_buffer_options": COMMANDS if enable_capture else None,
        "versions": matched._versions(("nexde", "jax", "jaxlib", "numpy")),
        "inputs_sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in sources},
    })
    matched.__file__ = __file__
    args.device, args.dev_steps = "cuda", None
    trial_count = errors = 0
    with TemporaryDirectory(prefix="nexde-compact-cuda-") as directory:
        for i, case in enumerate(cases):
            for j, seed in enumerate(seeds):
                offset = (i + j) % len(methods)
                order = methods[offset:] + methods[:offset]
                results, gradients = {}, {}
                for method in reversed(order) if j % 2 else order:
                    gradient = Path(directory, f"{method}.npy")
                    row = matched._trial(args, method, case, seed, gradient)
                    if row["status"] == "ok":
                        if row.get("observed_updates") != config["steps"]:
                            raise RuntimeError(f"{method} did not verify the Adam budget")
                        gradients[method] = np.load(gradient, allow_pickle=False)
                    else:
                        errors += 1
                    trial_count += 1
                    results[method] = row
                    matched.emit(row)
                for method, controls in references.items():
                    for reference in controls:
                        matched.emit(matched._pair(results[method], results[reference], gradients, specs[case], config))
    matched.emit({"kind": "complete", "trials": trial_count, "errors": errors})
    return int(bool(errors))


def main():
    if "--worker" in sys.argv:
        return worker()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--case", action="append")
    parser.add_argument("--frozen", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--capture", action="store_true", help="compare optional CUDA loop command buffers")
    group.add_argument("--confirm", action="store_true", help="confirm the dynamic command buffer arm against both JAX controls")
    parser.add_argument("--timeout", type=float, default=160.)
    args = parser.parse_args()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible.startswith("GPU-") or "," in visible or args.timeout <= 0:
        parser.error("select one NVIDIA GPU by UUID and a positive timeout")
    if args.confirm and not args.frozen:
        parser.error("--confirm uses the frozen representative seeds")
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      JAX_ENABLE_COMPILATION_CACHE="false", CUDA_CACHE_DISABLE="1",
                      XLA_PYTHON_CLIENT_PREALLOCATE="false", NVIDIA_TF32_OVERRIDE="0")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
