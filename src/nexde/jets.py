"""Exact input derivatives and their parameter pullback through dense layers."""

from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import product
from math import comb, prod
from numbers import Integral

import numpy as np

from ._activation import activation_derivatives

try:
    from . import _cpu_jets
except ImportError:
    _cpu_jets = None


_CPU_DTYPES = (np.dtype("float32"), np.dtype("float64"))
_CPU_TANH = getattr(_cpu_jets, "tanh", None)
_CPU_COORDINATE_PUSH = getattr(_cpu_jets, "coordinate_push", None)
_CPU_COORDINATE_PULL = getattr(_cpu_jets, "coordinate_pull", None)
_CPU_READOUT_PULL = getattr(_cpu_jets, "readout_pull", None)
_CPU_UNIVARIATE_PUSH = getattr(_cpu_jets, "univariate_push", None)
_CPU_UNIVARIATE_PULL = getattr(_cpu_jets, "univariate_pull", None)
_CPU_ACTIVATION_STENCIL = getattr(_cpu_jets, "activation_stencil", None)
_NUMPY_BLAS = getattr(np.__config__, "CONFIG", {}).get("Build Dependencies", {}).get("blas", {})
_APPLE_SYSTEM_GEMM = getattr(_cpu_jets, "apple_gemm", None)
_APPLE_GEMM = _APPLE_SYSTEM_GEMM if "openblas" in _NUMPY_BLAS.get("name", "").lower() else None
_CPU_FUSION_MIN_ELEMENTS = 8192 if _APPLE_SYSTEM_GEMM is not None else 65536


def cpu_acceleration_available():
    return _cpu_jets is not None


def _cpu_compatible(stack):
    return (stack.flags.c_contiguous and stack.flags.aligned and stack.dtype in _CPU_DTYPES)


def derivative_products(axes):
    """Yield the two sub-partials and multiplicity in the Leibniz rule."""
    counts = tuple(sorted(Counter(axes).items()))
    for orders in product(*(range(count + 1) for _, count in counts)):
        left = tuple(axis for (axis, _), order in zip(counts, orders) for _ in range(order))
        right = tuple(axis for (axis, count), order in zip(counts, orders) for _ in range(count - order))
        yield left, right, prod(comb(count, order) for (_, count), order in zip(counts, orders))


@lru_cache(maxsize=64)
def _product_rules(keys):
    indices = {axes: slot for slot, axes in enumerate(keys)}
    rules = tuple(tuple((indices[a], indices[b], c) for a, b, c in derivative_products(axes))
                  for axes in keys)
    reverse = [[] for _ in keys]
    for out, rule in enumerate(rules):
        for a, b, scale in rule:
            reverse[a].append((out, b, scale))
    return rules, tuple(map(tuple, reverse))


@lru_cache(maxsize=64)
def _composition_rules(keys):
    slots = {key: i for i, key in enumerate(keys)}
    return tuple(tuple((slots[a], slots[b + axes[-1:]], c)
                       for a, b, c in derivative_products(axes[:-1])) for axes in keys[1:])


@dataclass(frozen=True)
class JetPlan:
    keys: tuple
    first_count: int
    pairs: tuple
    products: tuple = ()
    chain: tuple = ()
    last_slope: int = 0
    activation_chain: tuple = ()
    activation_pullback: tuple = ()

    def with_activation_rules(self, names, *, retain=True):
        if not self.first_count or all(name in ("tanh", "identity") for name in names):
            return self
        return replace(self, activation_chain=self.chain or _composition_rules(self.keys),
                       activation_pullback=_product_rules(self.keys)[1] if retain else ())

    @property
    def univariate_order(self):
        if self.first_count == 1 and len(self.keys) in (4, 5):
            return len(self.keys) - 1
        return 0

    @classmethod
    def from_derivatives(cls, derivatives, dimensions):
        keys = {()}
        for derivative in derivatives:
            axes = tuple(derivative)
            if any(not isinstance(i, Integral) or not 0 <= i < dimensions for i in axes):
                raise ValueError(f"unsupported input derivative {axes} for dimension {dimensions}")
            axes = tuple(sorted(axes))
            if len(axes) <= 2:
                keys.add(axes)
                keys.update((i,) for i in axes)
            else:
                keys.update(left for left, _, _ in derivative_products(axes))
        ordered = tuple(sorted(keys, key=lambda a: (len(a), a)))
        slots = {key: i for i, key in enumerate(ordered)}
        first_count = sum(len(a) == 1 for a in ordered)
        pairs = tuple((slots[(a[0],)], slots[(a[1],)]) for a in ordered if len(a) == 2)
        if len(ordered[-1]) <= 2:
            return cls(ordered, first_count, pairs)
        # For h = tanh(z), differentiate (1 - h²) times the first partial of z.
        chain = _composition_rules(ordered)
        last_slope = max(a for rule in chain for a, _, _ in rule)
        products = tuple(tuple((slots[a], slots[b], coefficient)
                               for a, b, coefficient in derivative_products(axes))
                         for axes in ordered[:last_slope + 1])
        return cls(ordered, first_count, pairs, products, chain, last_slope)


def _matrix_product(left, right):
    if (_APPLE_GEMM is not None and type(left) is np.ndarray and type(right) is np.ndarray
            and left.ndim == right.ndim == 2 and left.dtype == right.dtype and left.dtype in _CPU_DTYPES
            and left.flags.aligned and right.flags.aligned
            and (left.flags.c_contiguous or left.flags.f_contiguous)
            and (right.flags.c_contiguous or right.flags.f_contiguous)):
        m, k = left.shape
        n = right.shape[1]
        if right.shape[0] == k and 1 < min(m, n, k) and max(m, n, k) < 2**31 and m*n*k >= 65536:
            output = np.empty((m, n), dtype=left.dtype)
            _APPLE_GEMM(left, right, output)
            return output
    return left @ right


def _affine_product(stack, weight):
    shape = stack.shape
    return _matrix_product(stack.reshape(-1, shape[-1]), weight).reshape(shape[0], shape[1], -1)


def affine(stack, weight, bias, xp):
    return _affine_bias(_affine_product(stack, weight), bias, xp)


def _affine_bias(result, bias, xp):
    if xp is np and bias.dtype == result.dtype:
        result[0] += bias
        return result
    if result.shape[0] == 1:
        return result + bias
    return xp.concatenate(((result[0] + bias)[None, ...], result[1:]), axis=0)


def _coordinate_affine(points, weight, bias, plan, xp):
    return _coordinate_jet(_matrix_product(points, weight), weight, bias, plan, xp)


def _coordinate_jet(value, weight, bias, plan, xp):
    if bias is not None:
        value = value + bias
    if len(plan.keys) == 1:
        return value[None, ...]
    slopes = [xp.broadcast_to(weight[axes[0]], value.shape) for axes in plan.keys[1:plan.first_count+1]]
    if len(plan.keys) > plan.first_count+1:
        zero = xp.zeros_like(value)
        slopes.extend([zero] * (len(plan.keys)-plan.first_count-1))
    return xp.stack([value, *slopes], axis=0)


def _coordinate_weight_gradient(points, adjoint, plan, xp):
    gradient = _matrix_product(points.T, adjoint[0])
    if not plan.first_count:
        return gradient
    slopes = xp.sum(adjoint[1:plan.first_count+1], axis=1)
    by_axis = {axes[0]: index for index, axes in enumerate(plan.keys[1:plan.first_count+1])}
    return xp.stack([row + slopes[by_axis[i]] if i in by_axis else row
                     for i, row in enumerate(gradient)])


def _coordinate_weight_and_bias_gradient(points, adjoint, plan, xp):
    """Reduce the value, bias, and selected coordinate contributions together."""
    dimensions = points.shape[1]
    basis = xp.concatenate((points, xp.ones_like(points[:, :1])), axis=1).T
    products = basis[..., None] * adjoint[0][None, ...]
    reductions = xp.sum(xp.concatenate((products, adjoint[1:plan.first_count + 1])), axis=1)
    slopes = {axis: reductions[dimensions + slot + 1]
              for slot, (axis,) in enumerate(plan.keys[1:plan.first_count + 1])}
    weight = xp.stack([reductions[axis] + slopes[axis] if axis in slopes else reductions[axis]
                       for axis in range(dimensions)])
    return weight, reductions[dimensions]


def _add_coordinate_slopes(gradient, adjoints, plans, xp):
    by_axis = {}
    for adjoint, plan in zip(adjoints, plans):
        if plan.first_count:
            end = plan.first_count + 1
            slopes = xp.sum(adjoint[1:end], axis=1)
            for k, (axis,) in enumerate(plan.keys[1:end]):
                by_axis.setdefault(axis, []).append(slopes[k])
    if not by_axis:
        return gradient
    return xp.stack([row + sum(by_axis[i][1:], by_axis[i][0]) if i in by_axis else row
                     for i, row in enumerate(gradient)])


@dataclass(frozen=True)
class _CoordinateActivation:
    field: np.ndarray
    slopes: np.ndarray


@dataclass(frozen=True)
class _GPUCoordinateActivation:
    field: object
    kernel: object


@dataclass(frozen=True)
class _ActivationSlopes:
    jets: tuple | None
    pointwise: bool = False


_IDENTITY_SLOPES = _ActivationSlopes(None)


def _coordinate_hidden(points, weight, bias, plan):
    preactivation = _matrix_product(points, weight)
    preactivation += bias
    field = np.empty((len(plan.keys), *preactivation.shape), dtype=preactivation.dtype)
    if _CPU_TANH is None:
        np.tanh(preactivation, out=field[0])
    else:
        _CPU_TANH(preactivation, field[0])
    slopes = weight[[axes[0] for axes in plan.keys[1:plan.first_count+1]]]
    _CPU_COORDINATE_PUSH(slopes, field, plan.pairs)
    return field, _CoordinateActivation(field, slopes)


def _coordinate_hidden_gradient(points, activation, adjoint, plan):
    primal = np.empty_like(activation.field[0])
    slopes = np.empty_like(activation.slopes)
    _CPU_COORDINATE_PULL(activation.slopes, activation.field, adjoint, primal, slopes, plan.pairs)
    gradient = _matrix_product(points.T, primal)
    for (axis,), contribution in zip(plan.keys[1:plan.first_count+1], slopes):
        gradient[axis] += contribution
    return gradient, np.sum(primal, axis=0)


def hidden(stack, plan, xp, name="tanh", *, retain=True):
    if name == "identity":
        return stack, _IDENTITY_SLOPES
    if name != "tanh":
        return _composed_hidden(stack, plan, xp, name, retain)
    preactivation = stack[0]
    if (xp is np and _CPU_TANH is not None and preactivation.size >= 256
            and _cpu_compatible(preactivation)):
        value = np.empty_like(preactivation)
        _CPU_TANH(preactivation, value)
    else:
        value = xp.tanh(preactivation)
    if plan.chain:
        if xp is np and _CPU_UNIVARIATE_PUSH is not None and plan.univariate_order and _cpu_compatible(stack):
            fields = np.empty_like(stack)
            _CPU_UNIVARIATE_PUSH(stack, value, fields)
            return fields, value
        return _higher_hidden(stack, value, plan, xp)
    if xp is np and _cpu_jets is not None and len(plan.keys) > 1 and _cpu_compatible(stack):
        first = np.empty_like(value)
        fields = np.empty_like(stack)
        _cpu_jets.push(stack, value, first, fields, plan.first_count, plan.pairs)
        return fields, (value, first)
    first = 1 - value * value
    if len(plan.keys) == 1:
        return value[None, ...], (value, first)
    fields = [value, *(first * stack[i] for i in range(1, plan.first_count + 1))]
    second = -2 * value * first
    start = plan.first_count + 1
    fields.extend(first * stack[k] + second * stack[i] * stack[j]
                  for k, (i, j) in enumerate(plan.pairs, start))
    return xp.stack(fields, axis=0), (value, first)


def _native_activation_stencil(stack, plan, derivatives, adjoint=None):
    if _CPU_ACTIVATION_STENCIL is None or not derivatives[0].size:
        return None
    inputs = (stack, *derivatives) if adjoint is None else (stack, adjoint, *derivatives)
    if not all(array.dtype == stack.dtype and _cpu_compatible(array) for array in inputs):
        return None
    result = np.empty_like(stack)
    _CPU_ACTIVATION_STENCIL(stack, derivatives, adjoint, result, plan.first_count, plan.pairs)
    return result


def _low_order_numpy_fields(stack, plan, derivatives):
    native = _native_activation_stencil(stack, plan, derivatives)
    if native is not None:
        return native
    value, first, *remaining = derivatives
    start = plan.first_count + 1
    fields = np.empty(stack.shape, dtype=value.dtype)
    fields[0] = value
    np.multiply(stack[1:start], first, out=fields[1:start])
    for k, (i, j) in enumerate(plan.pairs, start):
        np.multiply(remaining[0], stack[i], out=fields[k])
        np.multiply(fields[k], stack[j], out=fields[k])
        fields[k] += first * stack[k]
    return fields


def _composed_hidden(stack, plan, xp, name, retain):
    degree = len(plan.keys[-1])
    order = degree + retain
    outer = activation_derivatives(name, stack[0], order, xp)
    if xp is np and plan.first_count and not plan.chain:
        # Up to order two, the pullback needs scalar derivatives through order three.
        values = _low_order_numpy_fields(stack, plan, outer[:degree + 1])
        return values, _ActivationSlopes(outer[1:], pointwise=True) if retain else None
    rows = [[value] for value in outer]
    # Compute ∂^axes g^(k)(z) from lower partials of g^(k+1)(z) and z.
    rules = plan.activation_chain
    for axes, rule in zip(plan.keys[1:], rules):
        for k in range(order - len(axes) + 1):
            slopes = rows[k+1]
            rows[k].append(sum(c * slopes[a] * stack[b] for a, b, c in rule))
    values = rows[0][0][None, ...] if len(rows[0]) == 1 else xp.stack(rows[0], axis=0)
    return values, _ActivationSlopes(tuple(rows[1])) if retain else None


def hidden_pullback(stack, activation, adjoint, plan, xp):
    if isinstance(activation, _ActivationSlopes):
        slopes = activation.jets
        if slopes is None:
            return adjoint
        if activation.pointwise:
            native = _native_activation_stencil(stack, plan, slopes, adjoint)
            if native is not None:
                return native
            return _low_order_pullback(stack, adjoint, plan, xp, *slopes)
        if len(slopes) == 1:
            return adjoint * slopes[0]
        # The linearization is the jet product of g'(z) and the change in z.
        reverse = plan.activation_pullback
        return xp.stack([sum(c * adjoint[out] * slopes[b] for out, b, c in rule)
                         for rule in reverse], axis=0)
    if plan.chain:
        if isinstance(activation, np.ndarray):
            if _cpu_compatible(adjoint) and adjoint.dtype == stack.dtype:
                result = np.empty_like(stack)
                _CPU_UNIVARIATE_PULL(stack, activation, adjoint, result)
                return result
            _, activation = _higher_hidden(stack, activation, plan, xp)
        return _higher_pullback(stack, activation, adjoint, plan, xp)
    value, first = activation
    if (xp is np and _cpu_jets is not None and len(plan.keys) > 1
            and all(_cpu_compatible(array) and array.dtype == stack.dtype
                    for array in (stack, value, first, adjoint))):
        result = np.empty_like(stack)
        _cpu_jets.pull(stack, value, first, adjoint, result, plan.first_count, plan.pairs)
        return result
    second = -2 * value * first if plan.first_count else None
    third = (6 * value * value - 2) * first if plan.pairs else None
    return _low_order_pullback(stack, adjoint, plan, xp, first, second, third)


def _low_order_pullback(stack, adjoint, plan, xp, first, second=None, third=None):
    base = first * adjoint[0]
    if not plan.first_count:
        return base[None, ...]
    first_adjoint = [first * adjoint[i] for i in range(1, plan.first_count + 1)]
    for i in range(1, plan.first_count + 1):
        base = base + second * stack[i] * adjoint[i]
    second_adjoint = []
    start = plan.first_count + 1
    for k, (i, j) in enumerate(plan.pairs, start):
        bar = adjoint[k]
        base = base + bar * (second * stack[k] + third * stack[i] * stack[j])
        first_adjoint[i - 1] = first_adjoint[i - 1] + second * stack[j] * bar
        first_adjoint[j - 1] = first_adjoint[j - 1] + second * stack[i] * bar
        second_adjoint.append(first * bar)
    return xp.stack([base, *first_adjoint, *second_adjoint], axis=0)


def _higher_hidden(stack, value, plan, xp):
    fields, slopes = [value], [1 - value * value]
    for slot, rule in enumerate(plan.chain, 1):
        fields.append(sum(coefficient * slopes[a] * stack[b] for a, b, coefficient in rule))
        if slot <= plan.last_slope:
            slopes.append(-sum(coefficient * fields[a] * fields[b]
                               for a, b, coefficient in plan.products[slot]))
    return xp.stack(fields, axis=0), (fields, slopes)


def _higher_pullback(stack, activation, adjoint, plan, xp):
    fields, slopes = activation
    zero = xp.zeros_like(stack[0])
    field_bar = [adjoint[k] for k in range(len(fields))]
    slope_bar = [zero] * len(slopes)
    stack_bar = [zero] * len(fields)
    for k in range(len(fields) - 1, 0, -1):
        if k <= plan.last_slope:
            for a, b, coefficient in plan.products[k]:
                direction = -coefficient * slope_bar[k]
                field_bar[a] = field_bar[a] + direction * fields[b]
                field_bar[b] = field_bar[b] + direction * fields[a]
        for a, b, coefficient in plan.chain[k - 1]:
            direction = coefficient * field_bar[k]
            slope_bar[a] = slope_bar[a] + direction * stack[b]
            stack_bar[b] = stack_bar[b] + direction * slopes[a]
    stack_bar[0] = slopes[0] * (field_bar[0] - 2 * fields[0] * slope_bar[0])
    return xp.stack(stack_bar, axis=0)


def initial_jet(points, plan, xp):
    initial = [points]
    for axes in plan.keys[1:]:
        if len(axes) == 1:
            # Only the coordinate basis enters the first differential.
            i = axes[0]
            line = xp.zeros_like(points)
            one = xp.ones_like(points[:, i:i + 1])
            line = xp.concatenate((line[:, :i], one, line[:, i + 1:]), axis=1)
        else:
            line = xp.zeros_like(points)
        initial.append(line)
    return xp.stack(initial, axis=0)


def _sparse_readout(stack, weight, bias, slots, xp):
    if xp is np:
        result = np.zeros((*stack.shape[:2], weight.shape[1]), dtype=np.result_type(stack, weight, bias))
        for slot in slots:
            np.matmul(stack[slot], weight, out=result[slot])
        if 0 in slots:
            result[0] += bias
        return result
    projected = {slot: stack[slot] @ weight for slot in slots}
    if 0 in projected:
        projected[0] = projected[0] + bias
    zero = xp.zeros((stack.shape[1], weight.shape[1]), dtype=stack.dtype)
    return xp.stack([projected.get(slot, zero) for slot in range(stack.shape[0])])


def forward(parameters, stack, plan, xp, *, retain=True, accelerator=None, output_slots=None, activations=(),
            readout=True):
    tape = []
    for i in range(0, len(parameters), 2):
        weight, bias = parameters[i:i + 2]
        layer_input = stack
        last = readout and i + 2 == len(parameters)
        name = activations[i//2] if activations and not last else "tanh"
        fused = accelerator is not None and not last and name == "tanh"
        if (fused and accelerator.coordinate is not None and stack.ndim == 2
                and stack.shape[0] * weight.shape[1] >= 65536):
            axes = tuple(i for (i,) in plan.keys[1:plan.first_count+1])
            coordinate = accelerator.coordinate(axes)
            stack = coordinate.forward(stack @ weight, weight, bias)
            linear, activation = None, _GPUCoordinateActivation(stack, coordinate)
        elif (xp is np and _cpu_jets is not None and _CPU_COORDINATE_PUSH is not None
                and not last and name == "tanh" and stack.ndim == 2 and not plan.chain and 1 <= plan.first_count <= 2
                and stack.shape[0] * weight.shape[1] >= _CPU_FUSION_MIN_ELEMENTS and _cpu_compatible(stack)):
            linear = None
            stack, activation = _coordinate_hidden(stack, weight, bias, plan)
        else:
            if last and stack.ndim == 3 and output_slots is not None:
                linear = _sparse_readout(stack, weight, bias, output_slots, xp)
            elif stack.ndim == 2:
                linear = _coordinate_affine(stack, weight, None if fused else bias, plan, xp)
            else:
                linear = _affine_product(stack, weight) if fused else affine(stack, weight, bias, xp)
            if last:
                stack, activation = linear, None
            elif fused:
                stack = activation = accelerator.forward(linear, bias)
            else:
                stack, activation = hidden(linear, plan, xp, name, retain=retain)
        if retain:
            tape.append((layer_input, linear, activation, weight))
    return stack, tape


def _join_rows(stacks, xp):
    return xp.concatenate([stack.reshape(-1, stack.shape[-1]) for stack in stacks], axis=0)


def _split_rows(joined, shapes):
    start = 0
    for shape in shapes:
        end = start + prod(shape[:-1])
        yield joined[start:end].reshape((*shape[:-1], joined.shape[-1]))
        start = end


def _select_grouped_slots(stacks, slots, xp):
    return tuple(stack if active is None else xp.stack([stack[k] for k in active])
                 for stack, active in zip(stacks, slots))


def _restore_grouped_slots(stacks, slots, plans, xp):
    restored = []
    for stack, active, plan in zip(stacks, slots, plans):
        if active is not None:
            planes = dict(zip(active, stack))
            zero = xp.zeros_like(stack[0])
            stack = xp.stack([planes.get(k, zero) for k in range(len(plan.keys))])
        restored.append(stack)
    return tuple(restored)


def grouped_forward(parameters, stacks, plans, xp, *, output_slots, narrow_products=False):
    """Share dense products across groups with different local jet plans."""
    tape = []
    for i in range(0, len(parameters), 2):
        weight, bias = parameters[i:i+2]
        last = i+2 == len(parameters)
        inputs = _select_grouped_slots(stacks, output_slots, xp) if last else stacks
        shapes = tuple(stack.shape for stack in inputs)
        packed = _join_rows(inputs, xp)
        if narrow_products and last:
            product = xp.sum(packed * weight.T, axis=1, keepdims=True)
        elif narrow_products and i == 0:
            product = xp.sum(packed[..., None] * weight, axis=1)
        else:
            product = packed @ weight
        projected = _split_rows(product, shapes)
        if len(shapes[0]) == 2:
            linear = tuple(_coordinate_jet(value, weight, bias, plan, xp) for value, plan in zip(projected, plans))
        elif last:
            linear = tuple(_affine_bias(value, bias, xp) if active is None or 0 in active else value
                           for value, active in zip(projected, output_slots))
        else:
            linear = tuple(_affine_bias(value, bias, xp) for value in projected)
        if last:
            stacks, activation = _restore_grouped_slots(linear, output_slots, plans, xp), None
        else:
            stacks, activation = zip(*(hidden(value, plan, xp) for value, plan in zip(linear, plans)))
        tape.append((shapes, packed, linear, activation, weight))
    return stacks, tape


def _grouped_coordinate_weight_and_bias_gradient(points, adjoints, plans, xp):
    start = 0
    contributions = []
    for adjoint, plan in zip(adjoints, plans, strict=True):
        value = adjoint[0]
        stop = start + len(value)
        local = points[start:stop].T[..., None]
        rows = [column * value for column in local]
        for k, (axis,) in enumerate(plan.keys[1:plan.first_count + 1], 1):
            rows[axis] = rows[axis] + adjoint[k]
        contributions.append(xp.stack((*rows, value)))
        start = stop
    gradients = xp.sum(xp.concatenate(contributions, axis=1), axis=1)
    return gradients[:-1], gradients[-1]


def grouped_pullback(adjoints, tape, plans, xp, *, output_slots, narrow_products=False):
    gradients = []
    for i in range(len(tape)-1, -1, -1):
        shapes, packed, linear, activation, weight = tape[i]
        last = i == len(tape)-1
        if activation is not None:
            adjoints = tuple(hidden_pullback(value, active, adjoint, plan, xp)
                             for value, active, adjoint, plan in zip(linear, activation, adjoints, plans))
        if narrow_products and i == 0:
            weight_gradient, bias_gradient = _grouped_coordinate_weight_and_bias_gradient(packed, adjoints, plans, xp)
            gradients.extend((bias_gradient, weight_gradient))
            break
        values = xp.concatenate([adjoint[0] for adjoint in adjoints], axis=0)
        bias_gradient = xp.sum(values, axis=0)
        if len(shapes[0]) == 2:
            weight_gradient = _add_coordinate_slopes(packed.T @ values, adjoints, plans, xp)
        else:
            active = _select_grouped_slots(adjoints, output_slots, xp) if last else adjoints
            packed_bar = _join_rows(active, xp)
            if narrow_products and last:
                weight_gradient = xp.sum(packed * packed_bar, axis=0)[:, None]
                propagated = packed_bar * weight.T
            else:
                weight_gradient = packed.T @ packed_bar
                propagated = packed_bar @ weight.T if i else None
            if i:
                adjoints = tuple(_split_rows(propagated, shapes))
                if last:
                    adjoints = _restore_grouped_slots(adjoints, output_slots, plans, xp)
        gradients.extend((bias_gradient, weight_gradient))
    return tuple(reversed(gradients))


def _scalar_readout_pullback(adjoint, weight, previous, plan, slots):
    _, linear, activation, _ = previous
    if (_cpu_jets is None or _CPU_READOUT_PULL is None or adjoint.shape[-1] != 1
            or not 1 <= plan.first_count <= 2 or plan.chain or not isinstance(activation, tuple)
            or linear.shape[1]*linear.shape[2] < _CPU_FUSION_MIN_ELEMENTS):
        return None
    value, first = activation
    if not all(_cpu_compatible(array) and array.dtype == linear.dtype
               for array in (linear, value, first, adjoint, weight)):
        return None
    result = np.empty_like(linear)
    active = sum(1 << k for k in slots)
    _CPU_READOUT_PULL(linear, value, first, adjoint, weight, result, plan.first_count, plan.pairs, active)
    return result


def pullback(start, tape, plan, xp, *, accelerator=None, output_slots=None, input_adjoint=False,
             coordinate_reduction=False):
    if input_adjoint and (tape[0][0].ndim != 3 or output_slots is not None):
        raise ValueError("input adjoints require dense input and output derivative stacks")
    gradients = []
    adjoint = start
    readout_pulled = False
    for i in range(len(tape) - 1, -1, -1):
        layer_input, linear, activation, weight = tape[i]
        if isinstance(activation, _CoordinateActivation):
            if _cpu_compatible(adjoint) and adjoint.dtype == weight.dtype:
                gradient, bias = _coordinate_hidden_gradient(layer_input, activation, adjoint, plan)
                gradients.extend((bias, gradient))
                continue
            value = activation.field[0]
            linear = _coordinate_affine(layer_input, weight, None, plan, xp)
            activation = (value, 1 - value * value)
        if isinstance(activation, _GPUCoordinateActivation):
            adjoint = activation.kernel.pullback(weight, activation.field, adjoint)
        elif activation is not None and not (readout_pulled and i == len(tape)-2):
            adjoint = (hidden_pullback(linear, activation, adjoint, plan, xp)
                       if accelerator is None or isinstance(activation, _ActivationSlopes)
                       else accelerator.pullback(linear, activation, adjoint))
        if i > 0 and i == len(tape)-1 and output_slots is not None:
            # An unused readout derivative has zero cotangent. Its matrix
            # products are unnecessary even when hidden layers need that derivative.
            bias_gradient = xp.sum(adjoint[0], axis=0)
            weight_gradient = sum(layer_input[k].T @ adjoint[k] for k in output_slots)
            gradients.extend((bias_gradient, weight_gradient))
            if xp is np:
                propagated = _scalar_readout_pullback(adjoint, weight, tape[i-1], plan, output_slots)
                readout_pulled = propagated is not None
                if not readout_pulled:
                    propagated = np.zeros_like(layer_input, dtype=np.result_type(adjoint, weight))
                    product = np.multiply if weight.shape[1] == 1 else np.matmul
                    for k in output_slots:
                        product(adjoint[k], weight.T, out=propagated[k])
                adjoint = propagated
            else:
                active = set(output_slots)
                zero = xp.zeros_like(layer_input[0])
                adjoint = xp.stack([adjoint[k] @ weight.T if k in active else zero for k in range(len(plan.keys))])
            continue
        flat = adjoint.reshape(-1, adjoint.shape[-1])
        if coordinate_reduction and layer_input.ndim == 2 and layer_input.shape[1] <= 4:
            weight_gradient, bias_gradient = _coordinate_weight_and_bias_gradient(layer_input, adjoint, plan, xp)
        else:
            bias_gradient = xp.sum(adjoint[0], axis=0)
            weight_gradient = (_coordinate_weight_gradient(layer_input, adjoint, plan, xp)
                               if layer_input.ndim == 2 else _matrix_product(layer_input.reshape(-1, weight.shape[0]).T, flat))
        gradients.extend((bias_gradient, weight_gradient))
        if i or input_adjoint:
            adjoint = _matrix_product(flat, weight.T).reshape(layer_input.shape)
    gradients = tuple(reversed(gradients))
    return (gradients, adjoint) if input_adjoint else gradients
