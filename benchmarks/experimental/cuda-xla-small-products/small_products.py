"""Replace thin affine products with fused reductions in the grouped pullback."""

from nexde import Trainer, jets


def coordinate_gradient(points, adjoints, plans, xp):
    dimensions = points.shape[-1]
    start = 0
    contributions = []
    for adjoint, plan in zip(adjoints, plans, strict=True):
        value = adjoint[0]
        stop = start + len(value)
        x = points[start:stop].T[..., None]
        slopes = {axis: adjoint[k] for k, (axis,) in enumerate(plan.keys[1:plan.first_count + 1], 1)}
        rows = [x[i] * value for i in range(dimensions)]
        for axis, slope in slopes.items():
            rows[axis] = rows[axis] + slope
        contributions.append(xp.stack((*rows, value)))
        start = stop
    gradients = xp.sum(xp.concatenate(contributions, axis=1), axis=1)
    return gradients[:-1], gradients[-1]


def forward(parameters, stacks, plans, xp, *, output_slots):
    tape = []
    for i in range(0, len(parameters), 2):
        weight, bias = parameters[i:i+2]
        last = i+2 == len(parameters)
        inputs = jets._select_grouped_slots(stacks, output_slots, xp) if last else stacks
        shapes = tuple(stack.shape for stack in inputs)
        packed = jets._join_rows(inputs, xp)
        if last:
            projected = xp.sum(packed * weight.T, axis=1, keepdims=True)
        elif not i:
            projected = xp.sum(packed[..., None] * weight, axis=1)
        else:
            projected = packed @ weight
        values = jets._split_rows(projected, shapes)
        if not i:
            linear = tuple(jets._coordinate_jet(value, weight, bias, plan, xp)
                           for value, plan in zip(values, plans, strict=True))
        elif last:
            linear = tuple(jets._affine_bias(value, bias, xp) if active is None or 0 in active else value
                           for value, active in zip(values, output_slots, strict=True))
        else:
            linear = tuple(jets._affine_bias(value, bias, xp) for value in values)
        if last:
            stacks, activation = jets._restore_grouped_slots(linear, output_slots, plans, xp), None
        else:
            stacks, activation = zip(*(jets.hidden(value, plan, xp) for value, plan in zip(linear, plans, strict=True)))
        tape.append((shapes, packed, linear, activation, weight))
    return stacks, tape


def pullback(adjoints, tape, plans, xp, *, output_slots):
    gradients = []
    for i in range(len(tape)-1, -1, -1):
        shapes, packed, linear, activation, weight = tape[i]
        last = i == len(tape)-1
        if activation is not None:
            adjoints = tuple(jets.hidden_pullback(value, active, adjoint, plan, xp)
                             for value, active, adjoint, plan in zip(linear, activation, adjoints, plans, strict=True))
        if not i:
            weight_gradient, bias_gradient = coordinate_gradient(packed, adjoints, plans, xp)
        else:
            values = xp.concatenate([adjoint[0] for adjoint in adjoints], axis=0)
            bias_gradient = xp.sum(values, axis=0)
            active = jets._select_grouped_slots(adjoints, output_slots, xp) if last else adjoints
            packed_bar = jets._join_rows(active, xp)
            if last:
                weight_gradient = xp.sum(packed * packed_bar, axis=0)[:, None]
                propagated = packed_bar * weight.T
            else:
                weight_gradient = packed.T @ packed_bar
                propagated = packed_bar @ weight.T
            adjoints = tuple(jets._split_rows(propagated, shapes))
            if last:
                adjoints = jets._restore_grouped_slots(adjoints, output_slots, plans, xp)
        gradients.extend((bias_gradient, weight_gradient))
    return tuple(reversed(gradients))


def install_small_products(mark):
    import nexde.solver as core

    original_loss = Trainer._loss_and_gradient
    ordinary = core.grouped_forward, core.grouped_pullback

    def loss_and_gradient(trainer, parameters, weights=None):
        if (not trainer._grouped_affines or trainer.model.output_dimensions != 1
                or trainer.model.widths[0] > 4 or any(group.stack.ndim != 2 for group in trainer.groups)
                or not any(group.stack.shape[0] >= 4096 for group in trainer.groups)):
            return original_loss(trainer, parameters, weights)
        core.grouped_forward, core.grouped_pullback = forward, pullback
        mark()
        try:
            return original_loss(trainer, parameters, weights)
        finally:
            core.grouped_forward, core.grouped_pullback = ordinary

    Trainer._loss_and_gradient = loss_and_gradient
