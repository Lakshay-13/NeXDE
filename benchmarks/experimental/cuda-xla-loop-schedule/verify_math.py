"""Check the loop alternatives against the existing CPU-XLA Adam step."""

from inspect import getclosurevars
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from compare_nexde import HERE
from loop_schedule import PAIRED_LOOP, STATIC_SCAN, build_block
from matched_adapters import PublicFit
from nexde import Trainer
from nexde.backend import Backend
from target_cases import target_case


COUNTS = (0, 1, 2, 3, 25, 49, 50)


def state_difference(jax, actual, expected):
    a, b = jax.tree.leaves(actual), jax.tree.leaves(expected)
    assert len(a) == len(b)
    maximum = 0.
    for left, right in zip(a, b, strict=True):
        left, right = np.asarray(left), np.asarray(right)
        assert np.isfinite(left).all() and np.isfinite(right).all()
        maximum = max(maximum, float(np.max(np.abs(left - right))))
    return maximum


def verify_exact_counts(jax):
    xp = jax.numpy
    corrections = xp.arange(1, 101, dtype="int32").reshape(50, 2)
    initial = tuple(xp.asarray(0, dtype="int32") for _ in range(3))

    def advance(state, correction, weights):
        model, moment, squares = state
        left, right = correction
        return ((3 * model + left) % 1009, moment + 1, squares + right), left, right

    for mode in (STATIC_SCAN, PAIRED_LOOP):
        compiled = jax.jit(build_block(jax, advance, mode))
        model, squares, loss, grad = 0, 0, 0, 0
        for count in range(51):
            if count:
                loss, grad = 2 * count - 1, 2 * count
                model = (3 * model + loss) % 1009
                squares += grad
            actual = compiled(initial, corrections, count)
            assert tuple(map(int, jax.tree.leaves(actual))) == (model, count, squares, loss, grad)


def verify(case, dtype):
    candidates = {}
    original_compile = Backend.compile

    def compile_graph(backend, function, enabled, *, compiler_options=None):
        if enabled and function.__name__ == "block":
            advance = getclosurevars(function).nonlocals["advance"]
            candidates.update({mode: backend.jax.jit(build_block(backend.jax, advance, mode))
                               for mode in (STATIC_SCAN, PAIRED_LOOP)})
        return original_compile(backend, function, enabled, compiler_options=compiler_options)

    with patch.object(Backend, "compile", compile_graph):
        solver = PublicFit(case, "cpu", "pinnfit-xla", dtype)
    trainer, backend = solver.trainer, solver.backend
    state = solver.model._state(), trainer.m, trainer.v
    original = trainer._training_block
    with backend.scope():
        corrections = backend.array(list(trainer._adam_corrections(max(COUNTS))))
        maximum = {mode: 0. for mode in candidates}
        for count in COUNTS:
            expected = original(state, corrections, count)
            for mode, candidate in candidates.items():
                difference = state_difference(backend.jax, candidate(state, corrections, count), expected)
                maximum[mode] = max(maximum[mode], difference)
    fit_reference = PublicFit(case, "cpu", "pinnfit-xla", dtype)
    expected_initial = fit_reference.initial()
    fit_reference.fit(153, 0.003)
    expected = fit_reference.model._state(), fit_reference.trainer.m, fit_reference.trainer.v
    expected_loss = fit_reference.trainer.loss()
    loss_differences = {}
    with TemporaryDirectory() as directory:
        for mode, candidate in candidates.items():
            trainer._set_adam_state(state)
            trainer.iteration = 0
            trainer._training_block = candidate
            error = state_difference(backend.jax, solver.initial(), expected_initial)
            assert error < (5e-6 if dtype == "float32" else 2e-13), error
            solver.fit(51, 0.003)
            checkpoint = Path(directory) / f"{mode}.npz"
            trainer.save(checkpoint)
            resumed = Trainer.load(checkpoint, case.terms, device="cpu-xla")
            resumed._training_block = candidate
            resumed.fit(102)
            assert resumed.iteration == 153
            actual = resumed.model._state(), resumed.m, resumed.v
            maximum[mode] = max(maximum[mode], state_difference(backend.jax, actual, expected))
            loss_differences[mode] = abs(resumed.loss() / expected_loss - 1.)
            assert loss_differences[mode] < (1e-4 if dtype == "float32" else 2e-12), loss_differences
    return {"maximum_state_delta": maximum, "relative_final_loss_delta": loss_differences}


def main():
    import jax

    with jax.default_device(jax.devices("cpu")[0]):
        verify_exact_counts(jax)
    print("Every requested update count 0 through 50 checked exactly", flush=True)
    suite = json.loads((HERE / "target_suite.json").read_text())
    for spec in suite["cases"]:
        if spec["name"] not in ("poisson1d", "clamped-beam", "condition-bundle"):
            continue
        for dtype in ("float32", "float64"):
            result = verify(target_case(spec, 153019, "cuda"), dtype)
            print(spec["name"], dtype, json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
