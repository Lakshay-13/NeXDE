"""Screen exact CUDA Adam blocks and direct tanh derivative propagation."""

from hashlib import sha256
from inspect import getclosurevars
from itertools import accumulate
from math import prod
import sys

from screen import CONTROLS, HERE, STARTUP, startup


PLAN = tuple((case, seed) for case in ("clamped-beam", "condition-bundle") for seed in (156139, 156151))
PLAN += (("inverse-diffusion", 80329),)
CANDIDATES = ("xla-default", "xla-direct-tanh", "xla-exact-block", "xla-packed-state",
              "xla-direct-tanh-exact-block")


def _ordinary_tanh(stack, degree, xp):
    h0 = xp.tanh(stack[0])
    s0 = 1 - h0 * h0
    h1 = s0 * stack[1]
    s1 = -2 * h0 * h1
    if degree == 1:
        return xp.stack((h0, h1)), (s0, s1)
    h2 = s0 * stack[2] + s1 * stack[1]
    s2 = -2 * (h0 * h2 + h1 * h1)
    h3 = s0 * stack[3] + 2 * s1 * stack[2] + s2 * stack[1]
    s3 = -2 * (h0 * h3 + 3 * h1 * h2)
    h4 = s0 * stack[4] + 3 * s1 * stack[3] + 3 * s2 * stack[2] + s3 * stack[1]
    s4 = -2 * (h0 * h4 + 4 * h1 * h3 + 3 * h2 * h2)
    return xp.stack((h0, h1, h2, h3, h4)), (s0, s1, s2, s3, s4)


def _exact_block(jax, advance, size):
    xp, lax = jax.numpy, jax.lax

    def run(state, corrections, count, weights=None):
        initial = state, xp.zeros_like(corrections[0, 0]), state[1]

        def step(index, carry):
            return advance(carry[0], corrections[index], weights)

        return lax.cond(count == size,
                        lambda: lax.fori_loop(0, size, step, initial),
                        lambda: lax.fori_loop(0, count, step, initial))

    return run


def _packed_block(trainer):
    xp, lax = trainer.backend.xp, trainer.backend.jax.lax
    shapes = tuple(array.shape for array in trainer.model._state())
    offsets = tuple(accumulate((prod(shape) for shape in shapes), initial=0))
    beta1, beta2 = trainer.betas
    epsilon = trainer.epsilon

    def pack(blocks):
        return xp.concatenate([array.reshape(-1) for array in blocks])

    def unpack(array):
        return tuple(array[a:b].reshape(shape) for a, b, shape in zip(offsets[:-1], offsets[1:], shapes, strict=True))

    def run(state, corrections, count, weights=None):
        initial = xp.stack(tuple(map(pack, state))), xp.zeros_like(corrections[0, 0]), pack(state[1])

        def step(index, carry):
            (p, m, v), _, _ = carry
            loss, gradient = trainer._loss_and_gradient(unpack(p), weights)
            g = pack(gradient)
            m = beta1 * m + (1 - beta1) * g
            v = beta2 * v + (1 - beta2) * (g * g)
            rate, denominator = corrections[index]
            p = p - rate * m / (xp.sqrt(v) / denominator + epsilon)
            return xp.stack((p, m, v)), loss, g

        packed, loss, gradient = lax.fori_loop(0, count, step, initial)
        return tuple(map(unpack, packed)), loss, unpack(gradient)

    return run


def install(method):
    from nexde import Trainer, jets
    from nexde.backend import Backend
    from nexde.solver import _XLA_BLOCK_UPDATES

    original_steps, original_compile = Trainer._compile_steps, Backend.compile
    original_hidden, original_pullback = jets.hidden, jets.hidden_pullback
    degrees = []
    active = False

    def hidden(stack, plan, xp, name="tanh", *, retain=True):
        degree = len(plan.keys[-1])
        if name != "tanh" or plan.first_count != 1 or degree not in (1, 4) or not active:
            return original_hidden(stack, plan, xp, name, retain=retain)
        if degree not in degrees:
            degrees.append(degree)
        values, slopes = _ordinary_tanh(stack, degree, xp)
        return values, jets._ActivationSlopes(slopes) if retain else None

    def pullback(stack, activation, adjoint, plan, xp):
        if active and isinstance(activation, jets._ActivationSlopes) and len(plan.keys) in (2, 5):
            _, reverse = jets._product_rules(plan.keys)
            return xp.stack([sum(c * adjoint[out] * activation.jets[b] for out, b, c in rule)
                             for rule in reverse])
        return original_pullback(stack, activation, adjoint, plan, xp)

    def compile_steps(trainer):
        nonlocal active
        active = (trainer._cuda_xla_adam and trainer.model._prefers_cuda_vendor_gemm()
                  and len(trainer.groups) == 1 and len(trainer.terms) == 1
                  and trainer.model.output_dimensions == 1 and not trainer.model.coefficient_names
                  and trainer.groups[0].plan.first_count == 1
                  and len(trainer.groups[0].plan.keys[-1]) in (1, 4))
        if not active:
            return original_steps(trainer)

        def compile_graph(backend, function, enabled, *, compiler_options=None):
            if enabled and function.__name__ == "block":
                if "exact-block" in method:
                    advance = getclosurevars(function).nonlocals["advance"]
                    function = _exact_block(backend.jax, advance, _XLA_BLOCK_UPDATES)
                elif "packed-state" in method:
                    function = _packed_block(trainer)
            return original_compile(backend, function, enabled, compiler_options=compiler_options)

        Backend.compile = compile_graph
        try:
            return original_steps(trainer)
        finally:
            Backend.compile = original_compile

    Trainer._compile_steps = compile_steps
    if "direct-tanh" in method:
        jets.hidden, jets.hidden_pullback = hidden, pullback
    emit = startup.effort.matched.emit
    startup.effort.matched.emit = lambda row: emit({**row, "loop_screen_active": active, "direct_tanh_orders": degrees})


def main():
    if "--worker" in sys.argv:
        position = sys.argv.index("--method") + 1
        method = sys.argv[position]
        if method in CANDIDATES[1:]:
            install(method)
            sys.argv[position] = "xla-default"
        return startup.work()

    effort = startup.effort
    effort.__file__ = __file__
    effort.CASES, effort.CANDIDATES, effort.CONTROLS = PLAN, CANDIDATES, CONTROLS
    effort.METHODS = (*CANDIDATES, *CONTROLS)
    emit = effort.matched.emit

    def record(row):
        if row["kind"] == "metadata":
            files = (HERE / "LOOP_PLAN.md", HERE / "screen.py", STARTUP / "replay.py",
                     startup.EFFORT / "shared_control.py")
            row["inputs_sha256"].update({f"{p.parent.name}/{p.name}": sha256(p.read_bytes()).hexdigest()
                                          for p in files})
        emit(row)

    effort.matched.emit = record
    return effort.main()


if __name__ == "__main__":
    raise SystemExit(main())
