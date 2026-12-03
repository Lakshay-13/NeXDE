"""Lower fixed pointwise residuals once for the CPU and CUDA MSE paths."""

from copy import copy

import numpy as np

from ._readout import _affine_residual


_MAX_EQUATIONS = 4
_MAX_TABLE_ENTRIES = 1 << 19


def _host_operands(device_values, backend):
    if backend.kind == "numpy":
        return iter(device_values)
    present = [value for value in device_values if value is not None]
    if not present:
        return iter([None] * len(device_values))
    flat = backend.host(backend.xp.concatenate([value.reshape(-1) for value in present]))
    boundaries = np.cumsum([value.size for value in present[:-1]])
    arrays = iter(part.reshape(value.shape) for part, value in zip(np.split(flat, boundaries), present))
    return (None if value is None else next(arrays) for value in device_values)


def _bind_term(term, backend, shape, equations):
    planes, rows, components = shape
    dtype = np.dtype(backend.dtype_name)
    transform = term.transform
    constraints = {} if transform is None else transform.constraints
    operands = [value for lift, factor, _ in constraints.values() for value in (*lift, *factor)]
    operands += [value for graph in term.graphs for value in graph.fixed]
    operands += [term.sample_weights]
    host = _host_operands(operands, backend)
    zero = np.zeros(shape, dtype=dtype)
    values_at_zero = zero
    if transform is not None:
        transform = copy(transform)
        transform.xp = np
        transform.constraints = {
            component: (tuple(next(host) for _ in lift), tuple(next(host) for _ in factor), outputs)
            for component, (lift, factor, outputs) in constraints.items()
        }
        values_at_zero = transform.forward(zero)

    offsets = np.zeros((equations, rows), dtype=dtype)
    slopes = np.zeros((equations, *shape), dtype=dtype)
    weights = np.zeros((equations, rows), dtype=dtype)
    masks = np.zeros((equations, rows), dtype=np.uint32)
    unit = np.ones(rows, dtype=dtype)
    for equation, bound in enumerate(term.graphs):
        graph = copy(bound)
        graph.xp = np
        graph.fixed = [next(host) for _ in graph.fixed]
        values = graph.values(values_at_zero)
        offsets[equation] = values[graph.root]
        mask = 0
        for (plane, component), direction in graph.gradients(unit, values):
            slopes[equation, plane, :, component] += direction
            constraint = constraints.get(component)
            inputs = ((b for _, b, _ in transform.rules[plane])
                      if constraint is not None and plane in constraint[2] else (plane,))
            for input_plane in inputs:
                mask |= 1 << (input_plane * components + component)
        if transform is not None:
            slopes[equation] = transform.pullback(slopes[equation])
        masks[equation] = mask
    sample_weights = next(host)
    weights[:len(term.graphs)] = (term.weight / rows if sample_weights is None
                                  else term.weight * sample_weights)
    return offsets, slopes, weights, masks


def affine_tables(terms, ranges, backend):
    """Build bounded tables for scalar, fixed, pointwise least squares."""
    planes, components = len(terms[0].plan.keys), terms[0].components
    equations = max(len(term.graphs) for term in terms)
    rows = ranges[-1][1]
    if (equations > _MAX_EQUATIONS or planes * components > 32
            or equations * planes * rows * components > _MAX_TABLE_ENTRIES):
        return None
    for term, (start, stop) in zip(terms, ranges):
        count = stop - start
        if (term.loss_function != "mse" or
                (term.sample_weights is not None and term.sample_weights.shape != (count,))):
            return None
        for graph in term.graphs:
            if (graph.result_shape or graph.row_counts[graph.root] != count
                    or graph.maps or graph.tensors or graph.parameter_slots or not _affine_residual(graph)
                    or any(active and node.op == "pow" and node.value == 0
                           for active, (node, _) in zip(graph.active, graph.nodes))):
                return None
    dtype = np.dtype(backend.dtype_name)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if any(not 0 < dtype.type(term.weight) <= np.finfo(dtype).max for term in terms):
            return None
        tables = [_bind_term(term, backend, (planes, stop - start, components), equations)
                  for term, (start, stop) in zip(terms, ranges)]
    offsets, slopes, weights, masks = (np.concatenate([table[i] for table in tables], axis=axis)
                                       for i, axis in enumerate((1, 2, 1, 1)))
    if not (np.isfinite(offsets).all() and np.isfinite(slopes).all() and np.isfinite(weights).all()
            and all(np.any(table[2] > 0) for table in tables)):
        return None
    return offsets, slopes, weights, masks


def bind_numpy_affine_mse(terms, ranges, backend):
    dtype = np.dtype(backend.dtype_name)
    # Explicit NumPy scalar weights can promote a float32 residual. Keep that
    # calculation in the expression graph when the bound table would narrow it.
    if any(not isinstance(term.weight, (float, int, np.floating, np.integer))
           or np.result_type(dtype, term.weight) != dtype for term in terms):
        return None
    tables = affine_tables(terms, ranges, backend)
    if tables is None:
        return None
    offsets, slopes, weights, masks = tables
    # A group can contain unrelated terms with the same derivative plan. Do not
    # read a derivative where its equation never used it.
    if not np.all(masks == masks[:, :1]):
        return None
    if np.any((weights > 0) & (weights < np.finfo(dtype).tiny)):
        return None
    components = slopes.shape[-1]
    directions = []
    for table, mask in zip(slopes, masks[:, 0]):
        slots = []
        for position in range(table.shape[0] * components):
            if int(mask) & (1 << position):
                plane, component = divmod(position, components)
                scale = np.ascontiguousarray(table[plane, :, component])
                slots.append((plane, component, scale[0] if np.all(scale == scale[0]) else scale))
        directions.append(slots)
    loss_parts = tuple(zip(offsets, weights, directions))

    def loss_and_adjoint(jet):
        adjoint = np.zeros_like(jet)
        loss = 0
        for offset, weight, slots in loss_parts:
            residual = offset.copy()
            for plane, component, scale in slots:
                residual += scale * jet[plane, :, component]
            loss += np.dot(weight, residual * residual)
            direction = 2 * (weight * residual)
            for plane, component, scale in slots:
                adjoint[plane, :, component] += scale * direction
        return loss, adjoint, None

    return loss_and_adjoint
