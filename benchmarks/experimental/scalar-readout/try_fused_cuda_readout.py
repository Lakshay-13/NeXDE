"""Measure a fused scalar readout and tanh reverse kernel on CUDA MLX."""
import functools
from hashlib import sha256
from pathlib import Path
import sys

import compare_nexde as matched
import try_packed_mlx as pilot


METHOD = "nexde-fused-mlx-readout"


@functools.lru_cache(maxsize=16)
def build_reverse(xp, first_count, pairs):
    from nexde._gpu_jets import _activation_source

    _, transpose = _activation_source("cuda", first_count, pairs)
    declaration = """const unsigned int row = lane / width;
    const unsigned int rows = stride / width;
    const float readout = readout_weight[lane % width];
    const float h = activation[lane];"""
    transpose = transpose.replace("const float h = activation[lane];", declaration)
    transpose = transpose.replace("adjoint[lane]", "(adjoint[row]*readout)")
    for slot in range(1, first_count+len(pairs)+1):
        transpose = transpose.replace(f"adjoint[lane + {slot}*stride]",
                                      f"(adjoint[row + {slot}*rows]*readout)")
    signature = "_".join(map(str, (first_count, *[axis for pair in pairs for axis in pair])))
    return xp.fast.cuda_kernel(f"nexde_trial_readout_{signature}", ("linear", "activation", "adjoint", "readout_weight"),
                               ("out",), transpose)


def worker():
    index = sys.argv.index("--method")+1
    if sys.argv[index] != METHOD:
        return matched.main()
    import nexde.solver as solver
    from nexde._gpu_jets import _launch

    original = solver.pullback
    visits = 0

    def pullback(start, tape, plan, xp, *, accelerator=None, output_slots=None, input_adjoint=False):
        nonlocal visits
        if (accelerator is None or not getattr(xp, "cuda", None) or len(tape) < 3 or start.shape[-1] != 1
                or plan.chain or not 1 <= plan.first_count <= 2 or output_slots is not None or input_adjoint):
            return original(start, tape, plan, xp, accelerator=accelerator, output_slots=output_slots,
                            input_adjoint=input_adjoint)
        incoming, linear, activation, hidden_weight = tape[-2]
        if linear is None or linear.shape[1]*linear.shape[2] < 65536:
            return original(start, tape, plan, xp, accelerator=accelerator)
        visits += 1
        last_input, _, _, readout_weight = tape[-1]
        kernel = build_reverse(xp, plan.first_count, plan.pairs)
        propagated = _launch(kernel, linear, activation, start, readout_weight)
        trimmed = (*tape[:-2], (incoming, linear, None, hidden_weight))
        hidden = original(propagated, trimmed, plan, xp, accelerator=accelerator)
        gradient = last_input.reshape(-1, last_input.shape[-1]).T @ start.reshape(-1, 1)
        return (*hidden, gradient, xp.sum(start[0], axis=0))

    solver.pullback = pullback
    sys.argv[index] = "nexde"
    status = matched.main()
    if not visits:
        raise RuntimeError("the fused CUDA readout did not run")
    return status


if __name__ == "__main__":
    emit = matched.emit
    pilot_file = Path(pilot.__file__)

    def emit_with_scope(record):
        if record.get("kind") == "metadata":
            record["scope"] = "fused scalar readout and tanh reverse kernel on CUDA MLX"
            record["inputs_sha256"][pilot_file.name] = sha256(pilot_file.read_bytes()).hexdigest()
        emit(record)

    matched.emit = emit_with_scope
    pilot.PACKED = METHOD
    pilot.CASES = ("poisson2d-4096", "poisson2d-8192", "heat1d-4096", "heat1d-8192")
    pilot.METHODS = (METHOD, "nexde", "mlx-jet-ad")
    pilot.packed = sys.modules[__name__]
    pilot.__file__ = __file__
    pilot.worker = worker
    raise SystemExit(pilot.main())
