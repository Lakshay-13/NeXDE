"""Project an affine field through a trainable Grünwald stencil once per cloud."""

from dataclasses import replace
from functools import cache

import numpy as np

from .backend import Backend
from .constraints import _FIXED_OPERATIONS, _fixed_derivatives
from .expression import EquationGraph, Expr, expression, operation
from .jets import JetPlan, derivative_products, initial_jet


class _CannotProject(Exception):
    pass


def _field_basis(model, points, component, axes, host):
    plan = JetPlan.from_derivatives((axes,), model.input_dimensions)
    slots = {key: i for i, key in enumerate(plan.keys)}
    inputs = (model.feature_map.stack(points, plan, host) if model.feature_map is not None
              else initial_jet(points, plan, np))
    bias = np.zeros((*inputs.shape[:2], 1))
    bias[0] = 1.
    affine = np.concatenate((inputs, bias), axis=2)
    for constraint in model.hard_constraints:
        if constraint.component == component:
            lift = _fixed_derivatives(constraint.lift, points, plan, host)[slots[axes]]
            scale = _fixed_derivatives(constraint.factor, points, plan, host)
            design = sum(multiplicity * np.broadcast_to(scale[slots[a]], (len(points),))[:, None]
                         * affine[slots[b]] for a, b, multiplicity in derivative_products(axes))
            return np.column_stack((design, np.broadcast_to(lift, (len(points),))))
    return np.column_stack((affine[slots[axes]], np.zeros(len(points))))


def _project(stencil, features, parameters, backend):
    count, _, resolution = stencil.covered.shape
    samples = features[count:].reshape((*stencil.covered.shape, features.shape[1]))
    centers = features[:count]
    # Center the valid samples before summing the angular quadrature. Combine
    # the exterior and full-tail mass analytically to avoid subtracting two
    # rounded field evaluations inside the training graph.
    weighted = stencil.covered * stencil.angular[:, None]
    exterior = ((~stencil.covered) * stencil.angular[:, None]).sum(axis=1)
    moments = (weighted[..., None] * (samples - centers[:, None, None, :])).sum(axis=1)
    moments -= exterior[..., None] * centers[:, None, :]
    table = backend.array(moments.transpose(0, 2, 1).reshape(-1, resolution))
    tail = backend.array(stencil.angular.sum() * centers)
    backend.evaluate(table, tail)

    def columns(xp, alpha):
        weights, _ = stencil.table(xp, alpha, False)
        ratio = (alpha - resolution + 1) / alpha
        return (table @ weights).reshape(tail.shape) + weights[-1] * ratio * tail

    def combine(xp, matrix, values):
        return xp.sum(matrix[:, :-1] * xp.stack(values, axis=1), axis=1) + matrix[:, -1]

    def value(xp, order, *values):
        return combine(xp, columns(xp, order[0]), values)

    def partials(xp, arguments, result):
        order, *values = arguments
        alpha = order[0]
        weights, slope = stencil.table(xp, alpha, True)
        ratio = (alpha - resolution + 1) / alpha
        tail_derivative = slope[-1] * ratio + weights[-1] * ((resolution - 1) / (alpha * alpha))
        joint = (table @ xp.stack((weights, slope), axis=1)).reshape((*tail.shape, 2))
        projected = joint[..., 0] + weights[-1] * ratio * tail
        direction = joint[..., 1] + tail_derivative * tail
        return (combine(xp, direction, values), *(projected[:, i] for i in range(len(values))))

    def partial(xp, index, arguments, result):
        return partials(xp, arguments, result)[index]

    node = operation("fractional-affine", value, partial, stencil.order, *parameters)
    return replace(node, value=replace(node.value, partials=partials))


def compact(term, model):
    """Lower a supported residual to its center rows and affine parameters."""
    if term.normals is not None or term.paired or not isinstance(term.points, (np.ndarray, list, tuple)):
        return None
    residuals = term.residual if isinstance(term.residual, (tuple, list)) else (term.residual,)
    specs = [node._fractional_stencil[0] for residual in residuals for node, _ in EquationGraph(residual).nodes
             if node._fractional_stencil is not None]
    if not specs:
        return None
    count = len(specs[0].covered)
    cloud = np.asarray(term.points, dtype=model.backend.dtype_name)
    if (cloud.ndim != 2 or cloud.shape[1] != model.input_dimensions
            or any(len(spec.covered) != count or spec.covered.size + count != len(cloud) for spec in specs)):
        return None
    points = cloud.astype(np.float64, copy=False)
    host = Backend()
    inputs, outputs = model.widths
    slots = tuple(range((inputs + 1) * outputs))

    @cache
    def basis(component, axes):
        if not 0 <= component < outputs:
            raise _CannotProject
        return _field_basis(model, points, component, axes, host)

    @cache
    def parameters(component):
        # Public coefficient names are strings, so these private integer slots
        # are disjoint and leave user coefficients in their original order.
        return tuple(Expr("coefficient", value=i * outputs + component) for i in range(inputs + 1))

    @cache
    def lower(node, local=False):
        if not local and node._fractional_stencil is not None:
            stencil, (component, axes) = node._fractional_stencil
            return _project(stencil, basis(component, axes), parameters(component), model.backend)
        if not local and node.op == "select" and node.value == (0, count):
            return lower(node.args[0], True)
        if local and node.op == "field":
            component, axes = node.value
            columns = basis(component, axes)[:count].T
            return sum(parameter * column for parameter, column in zip(parameters(component), columns[:-1])) + columns[-1]
        if node.op == "constant":
            array = np.asarray(node.value)
            if array.ndim == 0:
                return node
            if local and array.shape in ((len(points),), (len(points), 1)):
                return expression(array[:count])
            raise _CannotProject
        if node.op in ("coordinate", "coefficient"):
            if local:
                return node
        elif node.op in _FIXED_OPERATIONS:
            return replace(node, args=tuple(lower(arg, local) for arg in node.args))
        raise _CannotProject

    try:
        projected = tuple(lower(expression(residual)) for residual in residuals)
    except _CannotProject:
        return None
    return replace(term, points=cloud[:count], residual=projected), slots
