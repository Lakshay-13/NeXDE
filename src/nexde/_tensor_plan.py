"""Pack supported tensor graphs into one native call after tracing."""

from math import prod

import numpy as np

from . import jets

# Ordered as native::tensor::Kernel. Transposes consumed by GEMMs become flags.
_OP = {name: i for i, name in enumerate((
    "add", "sub", "mul", "div", "neg", "square", "cube", "fourth",
    "sin", "cos", "exp", "log", "tanh", "sqrt", "reshape", "broadcast",
    "sum", "matmul", "mt", "tm", "tt", "transpose"))}


def bind(inputs, constants, operations, outputs, dtype):
    extension = jets._cpu_jets
    if (not hasattr(extension, "tensor_plan") or not inputs or len(operations) < 3
            or len(inputs)+len(constants)+len(operations) > 4096 or len(outputs) > 4096):
        return None
    sources = (*inputs, *constants)
    shapes = [x.shape for x in sources] + [x.shape for x, _ in operations]
    if (any(len(s) > 2 or not 0 < prod(s) <= 2**24 for s in shapes)
            or sum(prod(s) for s in shapes[len(inputs):]) > 2**24
            or any(x.dtype != dtype for x in constants)):
        return None

    def record(shape, op=-1, a=0, b=0):
        return (*(1,)*(2-len(shape)), *shape, op, a, b)

    code = [record(x.shape) for x in sources]
    slots, transpose = list(range(len(sources))), {}
    materialize = set(outputs)
    materialize.update(a for node, args in operations if node._op != "matmul" for a in args)
    for i, (node, args) in enumerate(operations, len(sources)):
        op = node._op
        if op == "transpose" and node._attr != (1, 0):
            return None
        if op == "transpose" and i not in materialize:
            transpose[i] = args[0]
            slots.append(slots[args[0]])
            continue
        if op == "matmul" and all(len(shapes[a]) == 2 for a in args):
            op = ("matmul", "mt", "tm", "tt", "transpose")[2*(args[0] in transpose)+(args[1] in transpose)]
        elif op == "matmul" or any(a in transpose for a in args):
            return None
        elif op == "pow":
            op = {1: "reshape", 2: "square", 3: "cube", 4: "fourth"}.get(node._attr)
        if op not in _OP or len(args) not in (1, 2):
            return None
        slots.append(len(code))
        code.append(record(node.shape, _OP[op], slots[args[0]], slots[args[-1]]))
    destinations = tuple(slots[i] for i in outputs)
    plan, size, offsets = extension.tensor_plan(tuple(code), destinations, len(sources))
    views = [(s, shapes[i], slice(offsets[s], offsets[s]+prod(shapes[i])))
             for i, s in zip(outputs, destinations)]
    fixed = tuple(np.require(x, requirements=["A", "C"]) for x in constants)
    expected = tuple(x.shape for x in inputs)

    def evaluate(arrays):
        if any(a.dtype != dtype or a.shape != shape or not a.flags.c_contiguous or not a.flags.aligned
               for a, shape in zip(arrays, expected, strict=True)):
            return None
        data = (*arrays, *fixed)
        memory = np.empty(size, dtype=dtype)
        extension.tensor_run(plan, data, memory)
        return tuple(data[s] if s < len(data) else memory[part].reshape(shape) for s, shape, part in views)

    return evaluate
