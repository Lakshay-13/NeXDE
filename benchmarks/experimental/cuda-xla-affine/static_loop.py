"""Screen a static full-size CUDA Adam block and an exact dynamic tail."""

from hashlib import sha256
import os
from pathlib import Path
import sys

import compare as affine


CANDIDATES = ("xla-static", "xla-static-capture", "xla-conditional-capture", "xla-static-affine-capture")


def install(conditional):
    from nexde import Trainer

    original = Trainer._compile_steps

    def compile_steps(trainer):
        original(trainer)
        tail = trainer._training_block
        backend = trainer.backend
        if tail is None or not backend.device.startswith("cuda-xla"):
            return
        xp, lax = backend.xp, backend.jax.lax
        beta1, beta2 = trainer.betas
        epsilon = trainer.epsilon
        length = trainer._inspection_corrections.shape[0]

        def advance(parameters, old_m, old_v, correction, gradient):
            m = tuple(beta1 * prev + (1 - beta1)*g for prev, g in zip(old_m, gradient))
            v = tuple(beta2 * prev + (1 - beta2)*(g*g) for prev, g in zip(old_v, gradient))
            parameters = tuple(p - correction[0]*a / (xp.sqrt(b)/correction[1] + epsilon)
                               for p, a, b in zip(parameters, m, v))
            return parameters, m, v

        if conditional:
            def block(state, corrections, count, weights=None):
                def step(i, carry):
                    current, _, _ = carry
                    loss, gradient = trainer._loss_and_gradient(current[0], weights)
                    next_state = advance(*current, corrections[i], gradient)
                    return next_state, loss, gradient

                initial = state, xp.zeros_like(corrections[0, 0]), state[1]
                return lax.cond(count == length,
                                lambda: lax.fori_loop(0, length, step, initial),
                                lambda: lax.fori_loop(0, count, step, initial))

            trainer._training_block = backend.compile(block, True)
            return

        def block(state, corrections, weights=None):
            def step(i, carry):
                current, _ = carry
                loss, gradient = trainer._loss_and_gradient(current[0], weights)
                return advance(*current, corrections[i], gradient), loss

            return lax.fori_loop(0, length, step, (state, xp.zeros_like(corrections[0, 0])))

        full = backend.compile(block, True)
        inspect = backend.compile(trainer._loss_and_gradient, True)

        def dispatch(state, corrections, count, *weights):
            if count == length:
                updated, loss = full(state, corrections, *weights)
                return updated, loss, None
            if corrections is trainer._inspection_corrections and count == 1:
                loss, gradient = inspect(state[0], *weights)
                return state, loss, gradient
            return tail(state, corrections, count, *weights)

        trainer._training_block = dispatch

    Trainer._compile_steps = compile_steps


def main():
    if "--worker" in sys.argv:
        slot = sys.argv.index("--method") + 1
        method = sys.argv[slot]
        if method in CANDIDATES:
            if "affine" in method:
                affine.bind_affines()
                affine.coordinate_probe.install()
            install("conditional" in method)
            sys.argv[slot] = affine.CAPTURE if method.endswith("-capture") else affine.BASE
        return affine.worker()

    original_script = Path(affine.__file__)
    affine.__file__ = __file__
    affine.CANDIDATES = CANDIDATES
    affine.SEED = 113051
    emit = affine.matched.emit

    def record(row):
        if row.get("kind") == "metadata":
            row["inputs_sha256"][original_script.name] = sha256(original_script.read_bytes()).hexdigest()
            row["ambient_xla_flags"] = os.environ.get("XLA_FLAGS")
        emit(row)

    affine.matched.emit = record
    return affine.main()


if __name__ == "__main__":
    raise SystemExit(main())
