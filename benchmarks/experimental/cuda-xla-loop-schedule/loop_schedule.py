"""Adapt the installed CUDA Adam block for an isolated benchmark worker."""

from inspect import getclosurevars

from nexde.backend import Backend
from nexde.solver import _XLA_BLOCK_UPDATES


STATIC_SCAN = "xla-static-masked"
PAIRED_LOOP = "xla-paired-capture"


def masked_result(jax, keep_current, current, proposed):
    return jax.tree.map(lambda old, new: jax.numpy.where(keep_current, old, new), current, proposed)


def build_block(jax, advance, mode):
    xp, lax = jax.numpy, jax.lax

    def block(state, corrections, count, weights=None):
        initial = state, xp.zeros_like(corrections[0, 0]), state[1]

        if mode == STATIC_SCAN:
            def step(carry, item):
                index, correction = item
                proposed = advance(carry[0], correction, weights)
                return masked_result(jax, index >= count, carry, proposed), None

            return lax.scan(step, initial, (xp.arange(_XLA_BLOCK_UPDATES), corrections))[0]

        def pair(i, carry):
            index = 2 * i
            first = advance(carry[0], corrections[index], weights)
            second = advance(first[0], corrections[index + 1], weights)
            return masked_result(jax, index + 1 >= count, first, second)

        return lax.fori_loop(0, (count + 1) // 2, pair, initial)

    return block


def install_schedule(mode, mark):
    original_compile = Backend.compile

    def compile_graph(backend, function, enabled, *, compiler_options=None):
        flags = compiler_options or {}
        commands = flags.get("xla_gpu_enable_command_buffer", "").split(",")
        if enabled and function.__name__ == "block" and "WHILE" in commands:
            mark()
            advance = getclosurevars(function).nonlocals["advance"]
            function = build_block(backend.jax, advance, mode)
            if mode == STATIC_SCAN:
                commands.remove("WHILE")
                compiler_options = {**flags, "xla_gpu_enable_command_buffer": ",".join(commands)}
        return original_compile(backend, function, enabled, compiler_options=compiler_options)

    Backend.compile = compile_graph
