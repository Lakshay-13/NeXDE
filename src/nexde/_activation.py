"""Portable scalar activation values and their analytic derivatives."""

from collections.abc import Sequence
from functools import lru_cache
import math
from typing import Literal, get_args

import numpy as np

try:
    from ._cpu_jets import erf as _cpu_erf
except ImportError:
    _cpu_erf = None


Activation = Literal["tanh", "sin", "sigmoid", "softplus", "silu", "swish", "relu", "elu", "selu", "gelu",
                     "identity", "linear"]
ActivationSpec = str | Sequence[str]
AdaptiveActivation = Literal["shared", "layerwise"]
ACTIVATION_NAMES = get_args(Activation)
ADAPTIVE_ACTIVATIONS = get_args(AdaptiveActivation)
_ALIASES = {"swish": "silu", "linear": "identity"}
_EXPRESSION_PREFIX = "expr:"


def activation_name(value, label):
    if isinstance(value, str) and value.startswith(_EXPRESSION_PREFIX):
        source = value[len(_EXPRESSION_PREFIX):].strip()
        try:
            _activation_expression_plan(source, 0)
        except (ValueError, SyntaxError, TypeError, ArithmeticError) as error:
            raise ValueError(f"{label} has an invalid activation expression in z: {error}") from error
        return _EXPRESSION_PREFIX + source
    if not isinstance(value, str) or value not in ACTIVATION_NAMES:
        raise ValueError(f"{label} must be one of {', '.join(ACTIVATION_NAMES)} or an 'expr:' expression in z")
    return _ALIASES.get(value, value)


def activation_schedule(value, layers, label="activation"):
    if isinstance(value, str):
        return (activation_name(value, label),) * layers
    if not isinstance(value, Sequence) or len(value) != layers:
        raise ValueError(f"{label} needs one name or exactly {layers} names, one per layer")
    return tuple(activation_name(name, label) for name in value)


def adaptive_activation_mode(value, layers, label="adaptive_activation"):
    if value is not None:
        if not isinstance(value, str) or value not in ADAPTIVE_ACTIVATIONS:
            raise ValueError(f"{label} must be 'shared', 'layerwise', or None")
        if not layers:
            raise ValueError(f"{label} requires at least one hidden layer")
    return value


def scaled_affines(parameters, mode):
    """Fold each preactivation scale into its affine weights and bias."""
    if mode is None:
        return parameters
    weights, scales = parameters[:-1], parameters[-1]
    effective = []
    for index in range(0, len(weights) - 2, 2):
        scale = scales[0 if mode == "shared" else index // 2]
        effective.extend((weights[index] * scale, weights[index + 1] * scale))
    return (*effective, *weights[-2:])


def scaled_affine_pullback(parameters, gradients, mode, xp):
    weights, scales = parameters[:-1], parameters[-1]
    affine_gradients, scale_gradients = [], []
    for index in range(0, len(weights) - 2, 2):
        scale = scales[0 if mode == "shared" else index // 2]
        weight_bar, bias_bar = gradients[index:index + 2]
        affine_gradients.extend((scale * weight_bar, scale * bias_bar))
        scale_gradients.append(xp.sum(weights[index] * weight_bar) + xp.sum(weights[index + 1] * bias_bar))
    if mode == "shared":
        scale_gradients = [sum(scale_gradients)]
    return (*affine_gradients, *gradients[-2:], xp.stack(scale_gradients))


def stage_activations(value, widths):
    if isinstance(value, str):
        value = (value,) * len(widths)
    if not isinstance(value, Sequence) or len(value) != len(widths):
        raise ValueError("correction_activation needs one name or one activation specification per correction stage")
    return tuple(activation_schedule(spec, len(hidden), f"correction_activation stage {i}")
                 for i, (spec, hidden) in enumerate(zip(value, widths), 1))


@lru_cache(maxsize=32)
def _sigmoid_polynomials(order):
    # The kth derivative is s(1-s) times a polynomial in s of degree k-1.
    polynomials = [(1,)]
    for _ in range(1, order):
        previous = polynomials[-1]
        coefficients = [0] * (len(previous) + 1)
        for degree, coefficient in enumerate(previous):
            coefficients[degree] += (degree + 1) * coefficient
            coefficients[degree + 1] -= (degree + 2) * coefficient
        polynomials.append(tuple(coefficients))
    return tuple(polynomials[:order])


def _sigmoid_derivatives(value, order, xp):
    exp_tail = xp.exp(-xp.abs(value))
    tail = exp_tail / (1 + exp_tail)
    positive = value >= 0
    slope = tail * (1 - tail)
    result = [xp.where(positive, 1 - tail, tail)]
    for derivative, coefficients in enumerate(_sigmoid_polynomials(order), 1):
        polynomial = float(coefficients[-1])
        for coefficient in reversed(coefficients[:-1]):
            polynomial = polynomial * tail + float(coefficient)
        next_slope = slope * polynomial
        result.append(xp.where(positive, -next_slope, next_slope) if derivative % 2 == 0 else next_slope)
    return tuple(result)


def _erf(value, xp):
    if xp is np:
        if _cpu_erf is None:
            return np.fromiter(map(math.erf, value.flat), dtype=value.dtype, count=value.size).reshape(value.shape)
        value = np.ascontiguousarray(value)
        result = np.empty_like(value)
        _cpu_erf(value, result)
        return result
    if xp.__name__ == "jax.numpy":
        from jax.lax import erf

        return erf(value)
    return xp.erf(value)


def _gelu_derivatives(value, order, xp):
    cdf = [(1 + _erf(value / math.sqrt(2), xp)) / 2]
    if order:
        density = xp.exp(-.5 * value * value) / math.sqrt(2 * math.pi)
        previous = xp.zeros_like(density)
        for degree in range(order):
            cdf.append(density)
            if degree + 1 < order:
                previous, density = density, -value * density - degree * previous
    return (value * cdf[0], *(value * cdf[k] + k * cdf[k-1] for k in range(1, order+1)))


@lru_cache(maxsize=32)
def _activation_expression(source):
    from .constraints import fixed_graph
    from .expression import expression
    from .problem import _parse

    parsed = expression(_parse(source, ("z",), (), reference=True))
    fixed_graph(parsed, 1)
    return parsed


@lru_cache(maxsize=64)
def _activation_expression_plan(source, order):
    from .expression import EquationGraph, _evaluate, tensor

    derivatives = [_activation_expression(source)]
    for _ in range(order):
        derivatives.append(derivatives[-1].d(0))
    # One graph shares operations among the activation and its scalar slopes.
    graph = EquationGraph(tensor(derivatives))
    constants = {}
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for index, (node, operands) in enumerate(graph.nodes[:graph.root]):
            if node.op == "constant":
                constants[index] = np.float64(node.value)
            elif node.op != "coordinate" and all(arg in constants for arg in operands):
                constants[index] = np.float64(_evaluate(node, tuple(constants[arg] for arg in operands), np))
    if not all(np.isfinite(number) for number in constants.values()):
        raise ValueError("activation expression has a nonfinite constant or constant derivative")
    return tuple(graph.nodes[:graph.root]), graph.nodes[graph.root][1], {i: float(c) for i, c in constants.items()}


def bind_activation(name, order):
    """Prepare a symbolic activation before passing it into an array compiler."""
    if name.startswith(_EXPRESSION_PREFIX):
        return _activation_expression_plan(name[len(_EXPRESSION_PREFIX):], order)
    return name


def bind_activations(names, order):
    return tuple(bind_activation(name, order) for name in names)


def _expression_derivatives(plan, value, order, xp):
    from .expression import _evaluate

    nodes, roots, constants = plan
    roots = roots[:order+1]
    values = []
    for index, (node, operands) in enumerate(nodes[:max(roots)+1]):
        if index in constants:
            result = constants[index]
        elif node.op == "coordinate":
            result = value
        else:
            result = _evaluate(node, tuple(values[arg] for arg in operands), xp)
        values.append(result)
    return tuple(xp.full_like(value, constants[root]) if root in constants else values[root] for root in roots)


def activation_derivatives(name, value, order, xp):
    """Return derivatives from order zero through order on the supplied array runtime."""
    if isinstance(name, tuple):
        return _expression_derivatives(name, value, order, xp)
    if name == "sin":
        wave = xp.sin(value)
        if not order:
            return (wave,)
        cosine = xp.cos(value)
        cycle = (wave, cosine, -wave, -cosine)
        return tuple(cycle[k % 4] for k in range(order+1))
    if name == "sigmoid":
        return _sigmoid_derivatives(value, order, xp)
    if name == "softplus":
        softplus = xp.where(value > 0, value, xp.zeros_like(value)) + xp.log1p(xp.exp(-xp.abs(value)))
        return (softplus, *_sigmoid_derivatives(value, order-1, xp)) if order else (softplus,)
    if name == "silu":
        sigmoid = _sigmoid_derivatives(value, order, xp)
        return (value * sigmoid[0], *(value * sigmoid[k] + k * sigmoid[k-1] for k in range(1, order+1)))
    if name == "gelu":
        return _gelu_derivatives(value, order, xp)
    # The piecewise choices use the nonpositive branch at zero.
    zero = xp.zeros_like(value)
    positive = value > 0
    if name == "relu":
        result = xp.where(positive, value, zero)
        return (result, xp.where(positive, xp.ones_like(value), zero), *((zero,) * (order-1))) if order else (result,)
    if name in ("elu", "selu"):
        scale, alpha = (1.0507009873554805, 1.6732632423543772) if name == "selu" else (1., 1.)
        negative = xp.where(positive, zero, value)
        result = scale * xp.where(positive, value, alpha * xp.expm1(negative))
        if not order:
            return (result,)
        negative_slope = scale * alpha * xp.exp(negative)
        first = xp.where(positive, scale * xp.ones_like(value), negative_slope)
        higher = (xp.where(positive, zero, negative_slope),) * (order-1) if order > 1 else ()
        return result, first, *higher
    raise ValueError(f"no general activation rule for {name!r}")
