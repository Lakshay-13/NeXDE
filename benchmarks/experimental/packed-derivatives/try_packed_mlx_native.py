"""Compare CUDA MLX group packing while keeping the native derivative kernels."""
import sys

import try_packed_mlx as pilot

def pack(arrays, xp):
    return xp.concatenate([x.reshape(-1, x.shape[-1]) for x in arrays], axis=0)


def unpack(matrix, references):
    start = 0
    for ref in references:
        count = ref.size // ref.shape[-1]
        yield matrix[start:start+count].reshape((*ref.shape[:-1], matrix.shape[-1]))
        start += count


def first_jet(value, weight, bias, plan, xp):
    value = value + bias
    slopes = [xp.broadcast_to(weight[axes[0]], value.shape) for axes in plan.keys[1:plan.first_count+1]]
    return xp.stack((value, *slopes, *(xp.zeros_like(value) for _ in plan.keys[plan.first_count+1:])))


def initial_weight_gradient(inputs, adjoints, plans, xp):
    gradient = pack(inputs, xp).T @ xp.concatenate([a[0] for a in adjoints], axis=0)
    parts = [[] for _ in range(gradient.shape[0])]
    for adjoint, plan in zip(adjoints, plans):
        for k, (axis,) in enumerate(plan.keys[1:plan.first_count+1], 1):
            parts[axis].append(xp.sum(adjoint[k], axis=0))
    return xp.stack([row + sum(additions) if additions else row for row, additions in zip(gradient, parts)])


def shared_loss_and_gradient(trainer, parameters, weights=None):
    from nexde.jets import hidden, hidden_pullback

    coefficients = None
    if trainer.model.coefficient_names:
        parameters, coefficients = parameters[:-1], parameters[-1]
    xp = trainer.backend.xp
    groups = trainer.groups
    plans = tuple(group.plan for group in groups)
    kernels = tuple(group.accelerator for group in groups)
    stacks = tuple(group.stack for group in groups)
    tape = []
    for i in range(0, len(parameters), 2):
        weight, bias = parameters[i:i+2]
        last = i+2 == len(parameters)
        packed = pack(stacks, xp)
        projected = tuple(unpack(packed @ weight, stacks))
        fused = tuple(kernel if not last else None for kernel in kernels)
        if stacks[0].ndim == 2:
            linear = tuple(first_jet(value, weight, bias if kernel is None else 0, plan, xp)
                           for value, plan, kernel in zip(projected, plans, fused))
        else:
            linear = tuple(entry if kernel is not None else
                           xp.concatenate(((entry[0]+bias)[None], entry[1:]), axis=0)
                           for entry, kernel in zip(projected, fused))
        if last:
            tape.append((stacks, packed, linear, None, weight))
            stacks = linear
        else:
            def differentiate(entry, plan, kernel):
                if kernel is None:
                    return hidden(entry, plan, xp)
                value = kernel.forward(entry, bias)
                return value, value

            activations = tuple(differentiate(entry, plan, kernel) for entry, plan, kernel in zip(linear, plans, fused))
            tape.append((stacks, packed, linear, tuple(a[1] for a in activations), weight))
            stacks = tuple(a[0] for a in activations)

    loss, coefficient_bar = 0, 0
    adjoints = []
    for group, stack in zip(groups, stacks):
        parts = tuple(term.loss_and_adjoint(stack[:, start:stop], coefficients,
                                           None if weights is None else weights[term.weight_index])
                      for term, (start, stop) in zip(group.terms, group.ranges))
        values, bars, coefficient_bars = zip(*parts)
        loss = loss + sum(values)
        if coefficients is not None:
            coefficient_bar = coefficient_bar + sum(coefficient_bars)
        adjoints.append(bars[0] if len(bars) == 1 else xp.concatenate(bars, axis=1))

    gradients = []
    for i in range(len(tape)-1, -1, -1):
        inputs, packed, linear, activations, weight = tape[i]
        if activations is not None:
            adjoints = tuple(hidden_pullback(item, activation, adjoint, plan, xp) if kernel is None else
                              kernel.pullback(item, activation, adjoint)
                              for item, activation, adjoint, plan, kernel in
                              zip(linear, activations, adjoints, plans, kernels))
        gb = xp.sum(xp.concatenate([x[0] for x in adjoints], axis=0), axis=0)
        if inputs[0].ndim == 2:
            gw = initial_weight_gradient(inputs, adjoints, plans, xp)
        else:
            bars = pack(adjoints, xp)
            gw = packed.T @ bars
            if i:
                adjoints = tuple(unpack(bars @ weight.T, inputs))
        gradients.extend((gb, gw))
    gradients = tuple(reversed(gradients))
    return loss, gradients if coefficients is None else (*gradients, coefficient_bar)



if __name__ == "__main__":
    pilot.PACKED = "nexde-packed-mlx-native"
    pilot.METHODS = (pilot.PACKED, "nexde", "mlx-jet-ad")
    pilot.packed = sys.modules[__name__]
    pilot.__file__ = __file__
    raise SystemExit(pilot.main())
