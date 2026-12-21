"""Declare a pointwise equation over coordinates, fields, and input partials."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field as dataclass_field
from math import prod
from numbers import Integral, Real
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from ._tensor_residual import BoundTensor, TENSOR_NODES

if TYPE_CHECKING:
    from .problem import Solution
    from .solver import FieldModel

_ROW_OPERATORS = frozenset({"side", "select", "linear", "quadrature", "repeat_rows"})


@dataclass(frozen=True, eq=False)
class Expr:
    op: str
    args: tuple = ()
    value: object = None
    _fractional_stencil: object = dataclass_field(default=None, repr=False)

    def __add__(self, other):
        return Expr("add", (self, expression(other)))

    def __radd__(self, other):
        return expression(other) + self

    def __sub__(self, other):
        return Expr("sub", (self, expression(other)))

    def __rsub__(self, other):
        return expression(other) - self

    def __mul__(self, other):
        return Expr("mul", (self, expression(other)))

    def __rmul__(self, other):
        return expression(other) * self

    def __truediv__(self, other):
        return Expr("div", (self, expression(other)))

    def __rtruediv__(self, other):
        return expression(other) / self

    def __neg__(self):
        return Expr("neg", (self,))

    def __pow__(self, power):
        if not isinstance(power, Real):
            raise TypeError("equation powers must be scalar")
        return Expr("pow", (self,), power)

    def d(self, *axes: int) -> "Expr":
        """Differentiate a pointwise expression with respect to input coordinates."""
        if any(not isinstance(axis, Integral) or axis < 0 for axis in axes):
            raise ValueError("derivative axes must be nonnegative integer coordinate indexes")
        if self.op == "field":
            component, prior = self.value
            return Expr("field", value=(component, tuple(sorted(prior + axes))))
        result = self
        for axis in sorted(axes):
            result = _differentiate(result, axis)
        return result


def expression(value):
    if isinstance(value, TensorExpr):
        raise TypeError("select a tensor entry or use tensor_operation for tensor expressions")
    return value if isinstance(value, Expr) else Expr("constant", value=value)


def field(component=0):
    """Select one output component, starting at zero."""
    return Expr("field", value=(component, ()))


def coordinate(axis):
    """Select one input coordinate, starting at zero."""
    return Expr("coordinate", value=axis)


def coefficient(name: str) -> Expr:
    """Refer to a named, trainable scalar declared on the model or problem."""
    if not isinstance(name, str) or not name:
        raise ValueError("a coefficient needs a nonempty name")
    return Expr("coefficient", value=name)


def normal(axis: int) -> Expr:
    """Read a component of the outward normals supplied with a boundary term."""
    return Expr("normal", value=axis)


def normal_derivative(value: Expr, dimensions: int) -> Expr:
    """Differentiate an expression in the outward unit-normal direction."""
    if type(dimensions) is not int or dimensions < 1:
        raise ValueError("normal_derivative needs a positive number of coordinate dimensions")
    value = expression(value)
    return sum(normal(axis) * value.d(axis) for axis in range(dimensions))


def left(value) -> Expr:
    """Evaluate an expression on the first cloud of a paired term."""
    return Expr("side", (expression(value),), 0)


def right(value) -> Expr:
    """Evaluate an expression on the second cloud of a paired term."""
    return Expr("side", (expression(value),), 1)


def select(value, start: int, stop: int) -> Expr:
    """Select a contiguous range of a term's rows."""
    if (not isinstance(start, Integral) or not isinstance(stop, Integral) or not 0 <= start < stop):
        raise ValueError("selection needs ordered nonnegative row indexes")
    return Expr("select", (expression(value),), (int(start), int(stop)))


def _weights_array(weights):
    array = np.array(weights, dtype=float, copy=True)
    if not np.isfinite(array).all() or not array.size:
        raise ValueError("operator weights must be finite and nonempty")
    array.setflags(write=False)
    return array


def linear(value, weights) -> Expr:
    """Apply a matrix of fixed weights to any pointwise expression."""
    matrix = _weights_array(weights)
    if matrix.ndim == 1:
        matrix = matrix[None, :]
    if matrix.ndim != 2:
        raise ValueError("linear weights need one matrix row per result")
    return Expr("linear", (expression(value),), matrix)


def quadrature(value, weights) -> Expr:
    """Apply one independent quadrature row per contiguous block of input points."""
    matrix = _weights_array(weights)
    if matrix.ndim != 2:
        raise ValueError("quadrature weights must have shape (integrals, nodes per integral)")
    return Expr("quadrature", (expression(value),), matrix)


@dataclass(frozen=True)
class _Operation:
    name: str
    evaluate: Callable
    partial: Callable
    partials: Callable | None = None


def operation(name: str, evaluate: Callable, partial: Callable, *arguments) -> Expr:
    """Apply a custom elementwise operation and specify its argument partials.

    The callables have signatures evaluate(xp, *args) and partial(xp, index, args, value).
    """
    if not isinstance(name, str) or not name or not callable(evaluate) or not callable(partial) or not arguments:
        raise ValueError("custom operations need a stable name, evaluation, partials and at least one argument")
    return Expr("custom", tuple(map(expression, arguments)), _Operation(name, evaluate, partial))


@dataclass(frozen=True, eq=False)
class TensorExpr:
    """A real tensor at each collocation point, with a fixed shape after the point axis."""

    _expr: Expr

    def __post_init__(self):
        if not isinstance(self._expr, Expr) or not self.shape:
            raise ValueError("construct a tensor expression with tensor or tensor_operation")

    @property
    def shape(self) -> tuple[int, ...]:
        return _tensor_shape(self._expr)

    def __getitem__(self, index) -> Expr:
        """Select a scalar entry by its tensor indices, with no point index."""
        index = index if isinstance(index, tuple) else (index,)
        shape = self.shape
        if (len(index) != len(shape) or any(not isinstance(k, Integral) or isinstance(k, bool) or not -n <= k < n
                                            for k, n in zip(index, shape))):
            raise IndexError(f"select one scalar entry of the tensor with shape {shape}")
        offset = int(np.ravel_multi_index(tuple(k % n for k, n in zip(index, shape)), shape))
        if self._expr.op == "tensor_pack":
            return self._expr.args[offset]
        return Expr("tensor_entry", (self._expr,), offset)

    def d(self, *axes: int) -> "TensorExpr":
        """Differentiate each tensor entry with respect to the selected coordinates."""
        return TensorExpr(self._expr.d(*axes))

    def evaluate(self, model: "FieldModel | Solution", points: ArrayLike, *,
                 normals: ArrayLike | None = None, paired: bool = False) -> np.ndarray:
        """Evaluate a fitted model or solution and retain the tensor axes after the point axis."""
        from .solver import residual_values

        values = residual_values(getattr(model, "model", model), points, self, normals=normals, paired=paired)
        return np.stack(values, axis=-1).reshape((-1, *self.shape))


@dataclass(frozen=True)
class _TensorOperation:
    name: str
    shape: tuple[int, ...]
    evaluate: Callable
    pullback: Callable
    derivative: Callable | None
    pushforward: Callable | None


def _tensor_shape(node):
    if node.op == "tensor_pack":
        return node.value
    if node.op == "tensor_call":
        return node.value.shape
    return ()


def tensor(entries: Sequence | np.ndarray | TensorExpr) -> TensorExpr:
    """Pack a nonempty rectangular array of scalar expressions into a shaped field."""
    if isinstance(entries, TensorExpr):
        return entries
    array = np.asarray(entries, dtype=object)
    if not array.ndim or not array.size:
        raise ValueError("tensor entries need a nonempty tensor shape")
    if any(not isinstance(entry, (Expr, Real)) for entry in array.flat):
        raise ValueError("tensor entries must be real numbers or scalar expressions in a rectangular array")
    return TensorExpr(Expr("tensor_pack", tuple(map(expression, array.flat)), array.shape))


def tensor_operation(name: str, evaluate: Callable, pullback: Callable, *arguments: Expr | TensorExpr | Real,
                     shape: Sequence[int], derivative: Callable | None = None,
                     pushforward: Callable | None = None) -> TensorExpr:
    """Apply a pointwise tensor callback and supply its parameter pullback.

    Callbacks are `evaluate(xp, *args)` and `pullback(xp, args, value, cotangent)`.
    Each argument starts with a point axis, and the pullback returns one matching
    array per argument. An optional `derivative(args, tangents)` builds the
    coordinate or state derivative expression. The readout optimizer uses an
    optional `pushforward(xp, args, value, tangents)` for readout derivatives.
    """
    if not isinstance(name, str) or not name or not callable(evaluate) or not callable(pullback) or not arguments:
        raise ValueError("tensor operations need a stable name, evaluation, pullback and at least one argument")
    if not isinstance(shape, Sequence) or not shape or any(type(size) is not int or size < 1 for size in shape):
        raise ValueError("tensor operation shape needs positive integer axis lengths")
    if any(rule is not None and not callable(rule) for rule in (derivative, pushforward)):
        raise ValueError("tensor operation derivative and pushforward must be callable")
    operands = tuple(value._expr if isinstance(value, TensorExpr) else expression(value) for value in arguments)
    return TensorExpr(Expr("tensor_call", operands,
                           _TensorOperation(name, tuple(shape), evaluate, pullback, derivative, pushforward)))


def _unary(op, x):
    if not isinstance(x, (Expr, Real)):
        from .autograd import Tensor
        if isinstance(x, Tensor):
            return getattr(x, op)()
    return Expr(op, (expression(x),))


def sin(x):
    return _unary("sin", x)


def cos(x):
    return _unary("cos", x)


def exp(x):
    return _unary("exp", x)


def log(x):
    return _unary("log", x)


def tanh(x):
    return _unary("tanh", x)


def spherical_to_cartesian(radius, polar, azimuth) -> tuple[Expr, Expr, Expr]:
    """Return Cartesian expressions from radius, colatitude and longitude in radians."""
    planar = expression(radius) * sin(polar)
    return planar * cos(azimuth), planar * sin(azimuth), expression(radius) * cos(polar)


def spherical_laplacian(value, radial: int = 0, polar: int = 1, azimuth: int = 2) -> Expr:
    """Return the scalar Laplacian in a spherical chart away from its singularities."""
    axes = (radial, polar, azimuth)
    if any(isinstance(axis, bool) or not isinstance(axis, Integral) or axis < 0 for axis in axes) or len(set(axes)) != 3:
        raise ValueError("spherical Laplacian needs three distinct nonnegative coordinate indexes")
    u = expression(value)
    r, theta = coordinate(radial), coordinate(polar)
    sine = sin(theta)
    angular = u.d(polar, polar) + cos(theta)/sine*u.d(polar) + u.d(azimuth, azimuth)/sine**2
    return u.d(radial, radial) + 2*u.d(radial)/r + angular/r**2


def _differentiate(expr, axis, *, field_partial=False, field_rates=None):
    derivatives = {}

    def is_zero(value):
        return value.op == "constant" and isinstance(value.value, Real) and value.value == 0

    def scaled(value, factor):
        return value if is_zero(value) else value * factor

    def added(a, b):
        return b if is_zero(a) else a if is_zero(b) else a + b

    def visit(node):
        if node in derivatives:
            return derivatives[node]
        op, args = node.op, node.args
        if op == "field":
            if field_partial:
                component, partial = node.value
                if partial:
                    raise ValueError("a state derivative requires an undifferentiated field")
                value = expression(int(component == axis))
            elif field_rates is not None:
                value = field_rates[node.value[0]]
            else:
                value = node.d(axis)
        elif op == "coordinate":
            value = expression(int(not field_partial and node.value == axis))
        elif op == "coefficient" or (op == "constant" and isinstance(node.value, Real)):
            value = expression(0)
        elif op == "add":
            value = added(visit(args[0]), visit(args[1]))
        elif op == "sub":
            value = added(visit(args[0]), scaled(visit(args[1]), -1))
        elif op == "mul":
            value = added(scaled(visit(args[0]), args[1]), scaled(visit(args[1]), args[0]))
        elif op == "div":
            numerator = added(visit(args[0]), scaled(visit(args[1]), -node))
            value = numerator if is_zero(numerator) else numerator / args[1]
        elif op == "pow":
            value = expression(0) if node.value == 0 else scaled(visit(args[0]), node.value * args[0] ** (node.value - 1))
        elif op in ("neg", "sin", "cos", "exp", "log", "tanh"):
            arg = args[0]
            slope = {"neg": lambda: -1, "sin": lambda: cos(arg), "cos": lambda: -sin(arg),
                     "exp": lambda: node, "log": lambda: 1 / arg, "tanh": lambda: 1 - node*node}
            value = scaled(visit(arg), slope[op]())
        elif op in ("tensor_pack", "tensor_entry"):
            value = Expr(op, tuple(map(visit, args)), node.value)
        elif op == "tensor_call":
            rule = node.value.derivative
            if rule is None:
                raise ValueError(f"tensor operation {node.value.name!r} needs a derivative rule")
            operands = tuple(TensorExpr(arg) if _tensor_shape(arg) else arg for arg in args)
            differentiated = tuple(map(visit, args))
            tangents = tuple(TensorExpr(arg) if _tensor_shape(arg) else arg for arg in differentiated)
            result = rule(operands, tangents)
            if not isinstance(result, TensorExpr) or result.shape != node.value.shape:
                raise ValueError(f"tensor operation {node.value.name!r} derivative must return shape {node.value.shape}")
            value = result._expr
        else:
            label = "state" if field_partial else "coordinate"
            raise ValueError(f"cannot take a {label} derivative through {op!r}")
        derivatives[node] = value
        return value

    return visit(expr)


def _evaluate(node, args, xp):
    if node.op == "add":
        return args[0] + args[1]
    if node.op == "sub":
        return args[0] - args[1]
    if node.op == "mul":
        return args[0] * args[1]
    if node.op == "div":
        return args[0] / args[1]
    if node.op == "neg":
        return -args[0]
    if node.op == "pow":
        return args[0] ** node.value
    if node.op == "custom":
        return node.value.evaluate(xp, *args)
    if node.op == "repeat_rows":
        return xp.repeat(args[0], node.value)
    return getattr(xp, node.op)(args[0])


def _partial(node, argument, args, value, xp):
    if node.op == "add":
        return 1
    if node.op == "sub":
        return 1 if argument == 0 else -1
    if node.op == "mul":
        return args[1 - argument]
    if node.op == "div":
        return (1 if argument == 0 else -value) / args[1]
    if node.op == "neg":
        return -1
    if node.op == "pow":
        power = node.value
        if power in (0, 1):
            return power
        return power * args[0] ** (power - 1)
    if node.op == "sin":
        return xp.cos(args[0])
    if node.op == "cos":
        return -xp.sin(args[0])
    if node.op == "exp":
        return value
    if node.op == "log":
        return 1 / args[0]
    if node.op == "tanh":
        return 1 - value * value
    if node.op == "custom":
        return node.value.partial(xp, argument, args, value)
    raise ValueError(f"unsupported equation operation {node.op}")


class EquationGraph:
    def __init__(self, equation):
        self.nodes = []
        positions = {}

        def visit(node):
            if node not in positions:
                args = tuple(visit(arg) for arg in node.args)
                positions[node] = len(self.nodes)
                self.nodes.append((node, args))
            return positions[node]

        self.result_shape = equation.shape if isinstance(equation, TensorExpr) else ()
        self.result_width = prod(self.result_shape)
        self.root = visit(equation._expr if isinstance(equation, TensorExpr) else expression(equation))
        self.fields = tuple(node.value for node, _ in self.nodes if node.op == "field")
        self.coefficients = tuple(node.value for node, _ in self.nodes if node.op == "coefficient")

    def selected_field_span(self, rows):
        """Return the span of field rows used directly by selections."""
        if self.nodes[self.root][0].op == "field":
            return 0, rows
        start, stop = rows, 0
        for node, args in self.nodes:
            if not any(self.nodes[arg][0].op == "field" for arg in args):
                continue
            if node.op != "select" or node.value[1] > rows:
                return 0, rows
            a, b = node.value
            start, stop = min(start, a), max(stop, b)
        return (start, stop) if start < stop else (0, rows)

    def bind(self, points, backend, plan, components, coefficient_names=(), *, allow_fixed=False,
             normals=None, paired=False, field_span=None):
        self.xp = backend.xp
        # Bind coordinate-only arithmetic on the host in one pass. On CPU XLA
        # this avoids dispatching a sequence of tiny compilations for constants.
        host_bind = backend.kind == "jax" and all(
            node.op not in _ROW_OPERATORS and node.op not in TENSOR_NODES and node.op != "custom"
            for node, _ in self.nodes)
        fixed_xp = self.xp
        if host_bind:
            points = backend.host(points)
            normals = None if normals is None else backend.host(normals)
            fixed_xp = np
        self.fixed = []
        self.active = []
        self.slots = []
        self.parameter_slots = {}
        self.maps = {}
        self.tensors = {}
        row_counts = []
        n = points.shape[0]
        self.coefficient_zeros = (backend.array(np.zeros(n)) if field_span is not None and self.coefficients else None)
        for i, (node, args) in enumerate(self.nodes):
            fixed, slot = None, None
            rows = n
            active = node.op in ("field", "coefficient") or any(self.active[i] for i in args)
            if node.op == "field":
                component, partial = node.value
                if not 0 <= component < components:
                    raise ValueError(f"equation field component {component} is out of range")
                slot = (plan.keys.index(partial), component)
                if field_span is not None:
                    rows = field_span[1] - field_span[0]
            elif node.op == "coefficient":
                if node.value not in coefficient_names:
                    raise ValueError(f"unknown trainable coefficient {node.value!r}")
                self.parameter_slots[len(self.slots)] = coefficient_names.index(node.value)
            elif node.op == "coordinate":
                if not 0 <= node.value < points.shape[1]:
                    raise ValueError(f"coordinate index {node.value} is out of range")
                fixed = points[:, node.value]
            elif node.op == "normal":
                if normals is None or not 0 <= node.value < points.shape[1]:
                    raise ValueError("normal derivatives need an outward normal at every point")
                fixed = normals[:, node.value]
            elif node.op == "constant":
                if node.value is None:
                    raise ValueError("equation constants must be numeric")
                fixed = (np.asarray(node.value, dtype=points.dtype) if host_bind else backend.array(node.value))
                if fixed.ndim == 2 and fixed.shape[1] == 1:
                    fixed = fixed.reshape(-1)
                if fixed.ndim > 0 and fixed.shape != points.shape[:1]:
                    raise ValueError("equation constants must be scalar or one value per point")
                rows = fixed.shape[0] if fixed.ndim else None
            elif node.op in _ROW_OPERATORS:
                source = args[0]
                offset = field_span[0] if field_span is not None and self.slots[source] is not None else 0
                transform, rows = self._bind_map(node, backend, row_counts[source], paired, n, offset)
                self.maps[i] = transform
                if not active:
                    fixed = transform[0](self.fixed[args[0]])
            elif node.op in TENSOR_NODES:
                block = BoundTensor(node, backend, _tensor_shape(node),
                                    tuple(_tensor_shape(self.nodes[arg][0]) for arg in args),
                                    tuple(row_counts[arg] for arg in args), n)
                self.tensors[i] = block
                rows = block.rows
                if not active:
                    fixed = block.forward(tuple(self.fixed[arg] for arg in args))
            else:
                counts = {row_counts[a] for a in args} - {None}
                if len(counts - {1}) > 1:
                    raise ValueError("residual combines operators with incompatible row counts")
                rows = max(counts) if counts else None
                if not active:
                    fixed = _evaluate(node, tuple(self.fixed[a] for a in args), fixed_xp)
            self.fixed.append(fixed)
            self.active.append(active)
            self.slots.append(slot)
            row_counts.append(rows)
        self.row_counts = row_counts
        if host_bind:
            self.fixed = [None if value is None else backend.array(value) for value in self.fixed]
        if not allow_fixed and not self.active[self.root]:
            raise ValueError("each equation must depend on a field or trainable coefficient")

    def _bind_map(self, node, backend, rows, paired, cloud_size, offset):
        xp = self.xp
        if rows is None:
            raise ValueError("a row operator must act on an expression with one value per input row")
        if node.op == "repeat_rows":
            shape = rows, node.value

            def repeat(x):
                tail = x.shape[1:]
                return xp.broadcast_to(x[:, None], (*shape, *tail)).reshape((rows*node.value, *tail))

            return ((repeat, lambda x: xp.sum(x.reshape(shape), axis=1)), rows*node.value)
        if node.op in ("side", "select"):
            if node.op == "side":
                if not paired or rows != cloud_size:
                    raise ValueError("left() and right() require a paired term and an expression on both clouds")
                size = rows // 2
                a, b = node.value*size, (node.value+1)*size
            else:
                a, b = node.value
                a, b = a - offset, b - offset
            if b > rows:
                raise ValueError(f"row selection [{a}, {b}) exceeds its {rows} input rows")
            if a == 0 and b == rows:
                return ((lambda x: x, lambda x: x), rows)
            before = backend.array(np.zeros(a))
            after = backend.array(np.zeros(rows-b))
            return ((lambda x: x[a:b], lambda x: xp.concatenate((before, x, after))), b-a)
        weights = backend.array(node.value)
        backend.evaluate(weights)
        if node.op == "linear":
            if rows != weights.shape[1]:
                raise ValueError(f"linear weights need {rows} input columns")
            return ((lambda x: weights @ x, lambda x: weights.T @ x), weights.shape[0])
        if rows != weights.shape[0]*weights.shape[1]:
            raise ValueError("quadrature inputs need one contiguous block of rows per integral")

        def integrate(x):
            tail = x.shape[1:]
            scales = weights.reshape(weights.shape + (1,) * len(tail))
            return xp.sum(scales * x.reshape((*weights.shape, *tail)), axis=1)

        return ((integrate, lambda x: (weights * x[:, None]).reshape(-1)), weights.shape[0])

    def values(self, jet, coefficients=None):
        values = list(self.fixed)
        for i, (node, args) in enumerate(self.nodes):
            if self.slots[i] is not None:
                k, component = self.slots[i]
                values[i] = jet[k, :, component]
            elif i in self.parameter_slots:
                zeros = self.coefficient_zeros
                if zeros is None:
                    zeros = self.xp.zeros_like(jet[0, :, 0])
                values[i] = coefficients[self.parameter_slots[i]] + zeros
            elif self.active[i] and i in self.maps:
                values[i] = self.maps[i][0](values[args[0]])
            elif self.active[i]:
                operands = tuple(values[j] for j in args)
                values[i] = (self.tensors[i].forward(operands) if node.op in TENSOR_NODES
                             else _evaluate(node, operands, self.xp))
        return values

    def tangents(self, values, field_columns, coefficient_columns):
        """Propagate one column per parameter through the bound residual graph."""
        columns = [None] * len(self.nodes)
        for i, (node, args) in enumerate(self.nodes):
            if not self.active[i]:
                continue
            if self.slots[i] is not None:
                columns[i] = field_columns(*self.slots[i])
            elif i in self.parameter_slots:
                columns[i] = coefficient_columns(self.parameter_slots[i], self.row_counts[i])
            elif i in self.maps:
                columns[i] = self.maps[i][0](columns[args[0]])
            elif node.op in TENSOR_NODES:
                columns[i] = self.tensors[i].columns(tuple(values[j] for j in args), values[i],
                                                     tuple(columns[j] for j in args))
            else:
                args_values = tuple(values[j] for j in args)
                shared = (node.value.partials(self.xp, args_values, values[i])
                          if node.op == "custom" and node.value.partials is not None else None)
                for k, arg in enumerate(args):
                    if columns[arg] is None:
                        continue
                    slope = shared[k] if shared is not None else _partial(node, k, args_values, values[i], self.xp)
                    if getattr(slope, "ndim", 0):
                        slope = slope[:, None]
                    part = slope * columns[arg]
                    columns[i] = part if columns[i] is None else columns[i] + part
                rows = self.row_counts[i]
                if columns[i].shape[0] != rows:
                    columns[i] = self.xp.broadcast_to(columns[i], (rows, columns[i].shape[1]))
        return columns[self.root]

    def gradients(self, initial, values, *, per_row_coefficients=False):
        adjoints = [None] * len(self.nodes)
        adjoints[self.root] = initial
        for i in range(len(self.nodes) - 1, -1, -1):
            bar = adjoints[i]
            if bar is None:
                continue
            slot = self.slots[i]
            if slot is not None:
                yield slot, bar
                continue
            if i in self.parameter_slots:
                coefficient_bar = bar if per_row_coefficients else self.xp.sum(bar)
                yield (None, self.parameter_slots[i]), coefficient_bar
                continue
            node, args = self.nodes[i]
            args_values = tuple(values[j] for j in args)
            tensor_bars = (self.tensors[i].reverse(args_values, values[i], bar) if node.op in TENSOR_NODES else None)
            shared = (node.value.partials(self.xp, args_values, values[i])
                      if node.op == "custom" and node.value.partials is not None else None)
            for k, a in enumerate(args):
                if self.active[a]:
                    if tensor_bars is not None:
                        part = tensor_bars[k]
                    elif shared is not None:
                        part = bar * shared[k]
                    elif i in self.maps:
                        part = self.maps[i][1](bar)
                    else:
                        part = bar * _partial(node, k, args_values, values[i], self.xp)
                    if self.row_counts[a] == 1 and self.row_counts[i] != 1 and part.shape != (1,):
                        part = self.xp.sum(part).reshape(1)
                    adjoints[a] = part if adjoints[a] is None else adjoints[a] + part
