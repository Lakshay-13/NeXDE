"""Development implementation of moving fixed affine residuals before readout."""

from functools import lru_cache

import numpy as np

from nexde import jets
from nexde._pointwise_mse import affine_tables


def quadrature_shape(graph, count):
    from nexde._readout import _affine_residual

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
    return shape if np.prod(shape) == count else None


def bind_projection(group, backend):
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
    shape = quadrature_shape(graph, count)
    if shape is None or (term.sample_weights is not None and term.sample_weights.shape != shape[:1]):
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
    if not (np.isfinite(backend.host(offsets)).all() and np.isfinite(backend.host(slopes)).all()):
        return None
    weights = (xp.ones_like(offsets) * (term.weight / shape[0]) if term.sample_weights is None else
               term.sample_weights * term.weight)
    host_weights = backend.host(weights)
    if not np.isfinite(host_weights).all() or not np.any(host_weights > 0):
        return None
    return offsets, slopes.reshape(planes, *shape), weights


def hidden_features(group, parameters):
    xp = group.xp
    accelerator = group.accelerator
    hidden = group.stack
    tape = []
    for layer, name in enumerate(group.activations):
        weight, bias = parameters[2*layer:2*layer+2]
        fused = accelerator is not None and name == "tanh"
        if fused and layer == 0 and accelerator.coordinate is not None and hidden.shape[0] * weight.shape[1] >= 65536:
            axes = tuple(i for (i,) in group.plan.keys[1:group.plan.first_count + 1])
            kernel = accelerator.coordinate(axes)
            linear = None
            transformed = kernel.forward(hidden @ weight, weight, bias)
            activation = jets._GPUCoordinateActivation(transformed, kernel)
        else:
            if layer == 0:
                linear = jets._coordinate_affine(hidden, weight, None if fused else bias, group.plan, xp)
            else:
                linear = jets._affine_product(hidden, weight) if fused else jets.affine(hidden, weight, bias, xp)
            if fused:
                transformed = activation = accelerator.forward(linear, bias)
            else:
                transformed, activation = jets.hidden(linear, group.plan, xp, name)
        tape.append((hidden, linear, activation, weight))
        hidden = transformed
    return hidden, tape


def projected_loss_and_gradient(group, parameters, projection):
    xp = group.xp
    hidden, tape = hidden_features(group, parameters)
    offsets, slopes, weights = projection
    weight, bias = parameters[-2:]
    features = xp.sum(hidden.reshape(*slopes.shape, hidden.shape[-1]) * slopes[..., None], axis=(0, 2))
    bias_scale = xp.sum(slopes[0], axis=-1)
    residual = (features @ weight)[:, 0] + bias_scale * bias[0] + offsets
    direction = 2 * (weights * residual)
    loss = xp.sum(weights * (residual * residual))
    jet_bar = (slopes * direction[None, :, None])[..., None] * weight[:, 0]
    lower = jets.pullback(jet_bar.reshape(hidden.shape), tape, group.plan, xp, accelerator=group.accelerator,
                         coordinate_reduction=group.coordinate_reduction)
    return loss, (*lower, features.T @ direction[:, None], xp.sum(bias_scale * direction).reshape(1))


@lru_cache(maxsize=8)
def tanh_product_rules(keys):
    products, reverse = jets._product_rules(keys)
    symmetric = tuple(tuple((a, b, c if a == b else 2*c) for a, b, c in rule if a <= b)
                      for rule in products)
    return symmetric, reverse


def transposed_tanh(activation, adjoint, keys, xp):
    fields, available = activation
    products, reverse = tanh_product_rules(keys)
    slopes = [*available, *(-sum(c * fields[a] * fields[b] for a, b, c in rule)
                            for rule in products[len(available):])]
    return xp.stack([sum(c * adjoint[out] * slopes[b] for out, b, c in rule) for rule in reverse])


def install_projection(device_allows, on_projection):
    """Bind projection only for a single fixed scalar Adam objective."""
    from nexde import MLP, Trainer
    from nexde.solver import _TermGroup

    original_prepare = Trainer._prepare_terms
    original_loss = _TermGroup.loss_and_gradient

    def prepare(trainer, terms):
        original_terms, groups = original_prepare(trainer, terms)
        if (device_allows(trainer) and type(trainer.model) is MLP and trainer.model._has_hidden
                and len(groups) == 1 and type(groups[0]) is _TermGroup
                and not trainer.model.coefficient_names and not trainer._dynamic_weights):
            with trainer.backend.scope():
                groups[0]._readout_projection = bind_projection(groups[0], trainer.backend)
        return original_terms, groups

    def loss_and_gradient(group, parameters, coefficients=None, weights=None):
        projection = getattr(group, "_readout_projection", None)
        if projection is None:
            return original_loss(group, parameters, coefficients, weights)
        on_projection()
        return projected_loss_and_gradient(group, parameters, projection)

    Trainer._prepare_terms = prepare
    _TermGroup.loss_and_gradient = loss_and_gradient
