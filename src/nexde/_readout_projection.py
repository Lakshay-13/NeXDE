"""Move a fixed affine scalar residual through the network's linear readout."""

import numpy as np

from ._pointwise_mse import _MAX_TABLE_ENTRIES, affine_tables
from ._readout import _affine_residual
from .jets import forward, pullback


def _quadrature_shape(graph, count):
    if graph.result_shape or graph.tensors or graph.parameter_slots or not _affine_residual(graph):
        return None
    paths = []
    shape = None
    for index, (node, args) in enumerate(graph.nodes):
        path = 0
        for arg in args:
            path |= paths[arg]
        if node.op == "field":
            path = 1
        if path and index in graph.maps:
            if node.op == "quadrature" and path == 1 and shape is None:
                shape = node.value.shape
                path = 2
            elif node.op != "select" or graph.row_counts[index] != graph.row_counts[args[0]]:
                return None
        if path and node.op == "pow" and node.value == 0:
            return None
        paths.append(path)
    if shape is None or paths[graph.root] != 2 or shape[0] != graph.row_counts[graph.root]:
        return None
    return shape if shape[0] * shape[1] == count else None


def bind_readout_projection(group, backend):
    """Bind the fixed offset, derivative factors, and normalized loss weights."""
    if len(group.terms) != 1 or group.operator is not None or group.stack.ndim != 2:
        return None
    term, = group.terms
    if term.components != 1 or term.loss_function != "mse" or len(term.graphs) != 1:
        return None
    planes = len(term.plan.keys)
    count = group.stack.shape[0]
    pointwise = affine_tables(group.terms, group.ranges, backend)
    if pointwise is not None:
        offsets, slopes, weights, masks = pointwise
        if not np.all(masks == (1 << planes) - 1):
            return None
        return backend.array(offsets[0]), backend.array(slopes[0]), backend.array(weights[0])

    graph, = term.graphs
    shape = _quadrature_shape(graph, count)
    if (shape is None or planes * count > _MAX_TABLE_ENTRIES
            or (term.sample_weights is not None and term.sample_weights.shape != shape[:1])):
        return None
    xp = backend.xp
    zero = backend.array(np.zeros((planes, count, 1), dtype=backend.dtype_name))
    transformed = zero if term.transform is None else term.transform.forward(zero)
    values = graph.values(transformed)
    offsets = values[graph.root]
    gradients = [xp.zeros_like(zero[0, :, 0]) for _ in range(planes)]
    for (plane, _), value in graph.gradients(xp.ones_like(offsets), values):
        gradients[plane] = gradients[plane] + value
    slopes = xp.stack(gradients)[..., None]
    if term.transform is not None:
        slopes = term.transform.pullback(slopes)
    weights = (xp.ones_like(offsets) * (term.weight / shape[0]) if term.sample_weights is None else
               term.sample_weights * term.weight)
    host_weights = backend.host(weights)
    if (not np.isfinite(host_weights).all() or not np.any(host_weights > 0)
            or not np.isfinite(backend.host(offsets)).all() or not np.isfinite(backend.host(slopes)).all()):
        return None
    return offsets, slopes.reshape(planes, *shape), weights


def projected_loss_and_gradient(group, parameters):
    xp, plan = group.xp, group.plan
    hidden, tape = forward(parameters[:-2], group.stack, plan, xp, readout=False,
                           accelerator=group.accelerator, activations=group.activations)
    offsets, slopes, weights = group.readout_projection
    weight, bias = parameters[-2:]
    features = xp.sum(hidden.reshape(*slopes.shape, hidden.shape[-1]) * slopes[..., None], axis=(0, 2))
    bias_scale = xp.sum(slopes[0], axis=-1)
    residual = (features @ weight)[:, 0] + bias_scale * bias[0] + offsets
    direction = 2 * (weights * residual)
    loss = xp.sum(weights * (residual * residual))
    jet_bar = (slopes * direction[None, :, None])[..., None] * weight[:, 0]
    lower = pullback(jet_bar.reshape(hidden.shape), tape, plan, xp, accelerator=group.accelerator,
                     coordinate_reduction=group.coordinate_reduction)
    return loss, (*lower, features.T @ direction[:, None], xp.sum(bias_scale * direction).reshape(1))
