"""Reverse-mode differentiation for real tensor programs, with reusable derivative graphs."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial
import hashlib
import operator

import numpy as np
from numpy.typing import ArrayLike


_TRACING = ContextVar("nexde_tracing", default=False)


@contextmanager
def _tracing():
    token = _TRACING.set(True)
    try:
        with np.errstate(all="ignore"):
            yield
    finally:
        _TRACING.reset(token)


def _array(value):
    a = np.asarray(value)
    if a.dtype.kind not in "iuf":
        raise TypeError("expected real numbers or a real array")
    return a if a.dtype in (np.float32, np.float64) else a.astype(np.float64)


def _constant(value, dtype):
    if isinstance(value, Tensor):
        return value
    return Tensor(_array(value).astype(dtype, copy=False), requires_grad=False)


def _axis(axis, n):
    axis = operator.index(axis)
    if not -n <= axis < n:
        raise ValueError(f"axis {axis} outside tensor with {n} dimensions")
    return axis % n


def _slices(key, shape):
    key = key if isinstance(key, tuple) else (key,)
    if any(not isinstance(k, (slice, int, np.integer)) and k is not None and k is not Ellipsis
           or isinstance(k, bool) for k in key):
        raise IndexError("only basic slices, integers, ellipsis and new axes are supported")
    if key.count(Ellipsis) > 1:
        raise IndexError("at most one ellipsis")
    rest = len(shape) - sum(v is not None and v is not Ellipsis for v in key)
    if rest < 0:
        raise IndexError("too many indices")
    fill = (slice(None),)*rest
    if Ellipsis in key:
        i = key.index(Ellipsis)
        key = (*key[:i], *fill, *key[i+1:])
    else:
        key += fill
    if any(isinstance(k, slice) and k.step is not None and k.step <= 0 for k in key):
        raise IndexError("use positive slice steps")
    return key


def _scatter(xp, spec, g):
    shape, key = spec
    if xp is np:
        out = np.zeros(shape, dtype=g.dtype)
    elif xp.__name__ == "torch":
        out = g.new_zeros(shape)
    else:
        out = xp.zeros(shape, dtype=g.dtype)
        if hasattr(out, "at") and hasattr(out.at[key], "set"):
            return out.at[key].set(g)
    out[key] = g
    return out


_BINARY = {"add": operator.add, "sub": operator.sub, "mul": operator.mul, "div": operator.truediv,
           "matmul": operator.matmul, "power": operator.pow}


def _cpu_unary(name):
    try:
        from . import _cpu_jets
    except ImportError:
        return getattr(np, name)
    kernel = getattr(_cpu_jets, name, None)
    fallback = getattr(np, name)
    if kernel is None:
        return fallback

    def run(x):
        if (x.size < 256 or not x.flags.c_contiguous or not x.flags.aligned or
                x.dtype not in (np.float32, np.float64)):
            return fallback(x)
        out = np.empty_like(x)
        kernel(x, out)
        return out
    return run


_UNARY = {key: _cpu_unary(key) for key in ("sin", "cos", "tanh")}


def _kernel(op, attr, xp):
    if xp is np and op in _UNARY:
        return _UNARY[op]
    if op in _BINARY:
        return _BINARY[op]
    if op == "neg":
        return operator.neg
    if op == "pow":
        if attr == 2:
            return xp.square
        if attr == 1:
            return lambda x: x
        return lambda x: x ** attr
    if op == "reshape":
        return lambda x: x.reshape(attr)
    if op == "transpose":
        return (lambda x: x.permute(attr)) if xp.__name__ == "torch" else (lambda x: xp.transpose(x, attr))
    if op == "broadcast":
        return lambda x: xp.broadcast_to(x, attr)
    if op == "sum":
        return lambda x: xp.sum(x, axis=attr, keepdims=True)
    if op == "slice":
        return operator.itemgetter(attr)
    if op == "scatter":
        return partial(_scatter, xp, attr)
    if op == "cat":
        return lambda *xs: xp.concatenate(xs, axis=attr)
    if op == "positive":
        return lambda x: xp.where(x > 0, xp.ones_like(x), xp.zeros_like(x))
    if op == "where":
        return lambda x, a, b: xp.where(x > 0, a, b)
    return getattr(xp, op)


def _apply(op, *args, attr=None):
    raw = _kernel(op, attr, np)(*(x._value for x in args))
    value = np.asarray(raw)
    return Tensor._node(value, any(x.requires_grad for x in args), op, args, attr)


class Tensor:
    """A real, differentiable array. Use numpy() to get a detached copy."""

    __array_priority__ = 1000
    __slots__ = ("_value", "requires_grad", "_op", "_args", "_attr", "grad")

    def __init__(self, data: ArrayLike, *, requires_grad: bool = True):
        self._value = _array(data).copy()
        self.requires_grad = requires_grad
        self._op, self._args, self._attr, self.grad = None, (), None, None

    @staticmethod
    def _node(value, requires_grad, op, args, attr):
        out = object.__new__(Tensor)
        out._value, out.requires_grad = value, requires_grad
        out._op, out._args, out._attr, out.grad = op, args, attr, None
        return out

    @property
    def shape(self):
        return self._value.shape

    @property
    def ndim(self):
        return self._value.ndim

    @property
    def dtype(self):
        return self._value.dtype

    def __len__(self):
        return len(self._value)

    def __bool__(self):
        raise TypeError("data-dependent Python branches cannot be traced. Use where(condition, a, b)")

    def __array__(self, dtype=None, copy=None):
        raise TypeError("implicit conversion would detach the gradient. Use tensor.numpy() explicitly")

    def numpy(self) -> np.ndarray:
        if _TRACING.get():
            raise TypeError("cannot detach values while tracing a tensor program")
        return self._value.copy()

    def item(self) -> float:
        if _TRACING.get():
            raise TypeError("cannot detach values while tracing a tensor program")
        return self._value.item()

    def detach(self) -> Tensor:
        if _TRACING.get():
            raise TypeError("cannot detach values while tracing a tensor program")
        return Tensor(self._value, requires_grad=False)

    def zero_grad(self):
        self.grad = None

    def backward(self, gradient=None):
        """Accumulate derivatives into the grad arrays of trainable leaves."""
        leaves = [x for x in _order((self,)) if x.requires_grad and not x._args]
        for x, g in zip(leaves, grad(self, leaves, gradient), strict=True):
            x.grad = g.numpy() if x.grad is None else x.grad + g._value

    def _binary(self, other, op, reverse=False):
        b = _constant(other, self.dtype)
        return _apply(op, b, self) if reverse else _apply(op, self, b)

    def __add__(self, other): return self._binary(other, "add")
    def __sub__(self, other): return self._binary(other, "sub")
    def __mul__(self, other): return self._binary(other, "mul")
    def __truediv__(self, other): return self._binary(other, "div")
    def __rsub__(self, other): return self._binary(other, "sub", True)
    def __rtruediv__(self, other): return self._binary(other, "div", True)
    def __rpow__(self, other): return self._binary(other, "power", True)
    def __neg__(self): return _apply("neg", self)
    def __abs__(self): return _apply("abs", self)
    def __gt__(self, other): return _apply("positive", self-other)
    def __lt__(self, other): return _apply("positive", other-self)

    __radd__ = __add__
    __rmul__ = __mul__

    def __pow__(self, other):
        if isinstance(other, (int, float, np.integer, np.floating)):
            return _apply("pow", self, attr=float(other))
        return self._binary(other, "power")

    def __matmul__(self, other):
        b = _constant(other, self.dtype)
        a = self.reshape(1, -1) if self.ndim == 1 else self
        right = b.reshape(-1, 1) if b.ndim == 1 else b
        result = _apply("matmul", a, right)
        if self.ndim == 1:
            result = result.reshape(result.shape[:-2] + (result.shape[-1],))
        if b.ndim == 1:
            result = result.reshape(result.shape[:-1])
        return result

    def __rmatmul__(self, other):
        return _constant(other, self.dtype) @ self

    def __getitem__(self, key):
        return _apply("slice", self, attr=_slices(key, self.shape))

    def reshape(self, *shape):
        shape = tuple(shape[0]) if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
        return self if shape == self.shape else _apply("reshape", self, attr=shape)

    def transpose(self, *axes):
        if len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            axes = tuple(axes[0])
        axes = tuple(_axis(i, self.ndim) for i in axes) or tuple(reversed(range(self.ndim)))
        return _apply("transpose", self, attr=axes)

    @property
    def T(self):
        return self.transpose()

    def swapaxes(self, i, j):
        axes = list(range(self.ndim))
        axes[i], axes[j] = axes[j], axes[i]
        return self.transpose(axes)

    def broadcast_to(self, shape):
        return self if self.shape == tuple(shape) else _apply("broadcast", self, attr=tuple(shape))

    def sum(self, axis=None, keepdims=False):
        axes = tuple(range(self.ndim)) if axis is None else axis if isinstance(axis, tuple) else (axis,)
        if not axes:
            return self
        axes = tuple(_axis(i, self.ndim) for i in axes)
        result = _apply("sum", self, attr=axes)
        return result if keepdims else result.reshape(tuple(n for i, n in enumerate(self.shape) if i not in axes))

    def mean(self, axis=None, keepdims=False):
        total = self.sum(axis, keepdims)
        if not self._value.size:
            raise ValueError("mean of an empty tensor")
        return total / (self._value.size // total._value.size)

    def sin(self): return _apply("sin", self)
    def cos(self): return _apply("cos", self)
    def exp(self): return _apply("exp", self)
    def log(self): return _apply("log", self)
    def log1p(self): return _apply("log1p", self)
    def sqrt(self): return _apply("sqrt", self)
    def tanh(self): return _apply("tanh", self)
    def sigmoid(self): return .5 * ((.5*self).tanh() + 1.)
    def relu(self): return where(self, self, 0.)
    def square(self): return self*self
    def abs(self): return abs(self)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if method != "__call__" or kwargs:
            return NotImplemented
        left = _constant(inputs[0], self.dtype)
        if len(inputs) == 1:
            name = {"negative": "__neg__", "absolute": "abs"}.get(ufunc.__name__, ufunc.__name__)
            if name in {"__neg__", "abs", "cos", "sin", "exp", "log", "log1p", "tanh", "sqrt", "square"}:
                return getattr(left, name)()
        elif len(inputs) == 2:
            fn = {np.add: operator.add, np.subtract: operator.sub, np.multiply: operator.mul,
                  np.divide: operator.truediv, np.power: operator.pow, np.matmul: operator.matmul,
                  np.greater: operator.gt, np.less: operator.lt}.get(ufunc)
            if fn is not None:
                return fn(left, inputs[1])
        return NotImplemented

    def __array_function__(self, func, types, args, kwargs):
        fn = {np.mean: Tensor.mean, np.sum: Tensor.sum, np.reshape: Tensor.reshape, np.transpose: Tensor.transpose,
              np.concatenate: cat, np.stack: stack, np.where: where, np.broadcast_to: Tensor.broadcast_to}.get(func)
        return NotImplemented if fn is None else fn(*args, **kwargs)


def where(condition: Tensor, positive, other) -> Tensor:
    """Select positive where condition > 0. The switching surface has zero derivative."""
    return _apply("where", condition, _constant(positive, condition.dtype), _constant(other, condition.dtype))


def cat(tensors: Sequence[Tensor], axis: int = 0) -> Tensor:
    tensors = tuple(tensors)
    if not tensors or not all(isinstance(x, Tensor) for x in tensors):
        raise ValueError("cat needs a nonempty sequence of tensors")
    return _apply("cat", *tensors, attr=_axis(axis, tensors[0].ndim))


def stack(tensors: Sequence[Tensor], axis: int = 0) -> Tensor:
    tensors = tuple(tensors)
    if not tensors or any(x.shape != tensors[0].shape for x in tensors):
        raise ValueError("stack needs tensors of equal shape")
    axis = _axis(axis, tensors[0].ndim + 1)
    return cat([x.reshape(x.shape[:axis]+(1,)+x.shape[axis:]) for x in tensors], axis)


def _order(outputs):
    seen, order = set(), []
    for output in outputs:
        todo = [(output, False)]
        while todo:
            x, ready = todo.pop()
            if ready:
                order.append(x)
            elif x not in seen:
                seen.add(x)
                todo.append((x, True))
                todo.extend((a, False) for a in reversed(x._args))
    return order


def _unbroadcast(g, shape):
    if g.shape == shape:
        return g
    pad = g.ndim - len(shape)
    axes = tuple(i for i, n in enumerate(g.shape) if i < pad or (shape[i-pad] == 1 and n != 1))
    return g.sum(axes, keepdims=True).reshape(shape)


def _partial(y, i, raw=False):
    op, args, attr = y._op, y._args, y._attr
    if raw:
        y = y._value
        args = tuple(a._value for a in args)
    x = args[0]
    if op == "add": return 1
    if op == "sub": return -1 if i else 1
    if op == "neg": return -1
    if op == "mul": return args[1-i]
    if op == "div": return -y/args[1] if i else 1/args[1]
    if op == "pow":
        if attr == 0: return 0
        if attr == 1: return 1
        return attr*x if attr == 2 else attr*(x**(attr-1))
    if op == "power": return y*(np.log(x) if raw else x.log()) if i else args[1]*(x**(args[1]-1))
    if op == "sin": return _UNARY["cos"](x) if raw else x.cos()
    if op == "cos": return -_UNARY["sin"](x) if raw else -x.sin()
    if op == "log": return 1/x
    if op == "log1p": return 1/(1+x)
    if op == "exp": return y
    if op == "sqrt": return .5/y
    if op == "tanh": return 1-y*y
    if op == "abs": return np.sign(x) if raw else _apply("sign", x)
    if op in ("positive", "sign"): return 0
    if op == "where":
        if i == 0: return 0
        if raw: return (x > 0) if i == 1 else ~(x > 0)
        return where(x, 1., 0.) if i == 1 else where(x, 0., 1.)
    raise ValueError(f"no derivative for {op}")


def _pullback(y, i, g, raw=False):
    op, args, attr = y._op, y._args, y._attr
    x = args[i]
    if op == "reshape": return g.reshape(x.shape)
    if op == "transpose": return g.transpose(tuple(attr.index(k) for k in range(len(attr))))
    if op == "sum": return np.broadcast_to(g, x.shape) if raw else g.broadcast_to(x.shape)
    if op == "slice": return _scatter(np, (x.shape, attr), g) if raw else _apply("scatter", g, attr=(x.shape, attr))
    if op == "scatter": return g[attr[1]]
    if op == "cat":
        start = sum(a.shape[attr] for a in args[:i])
        return g[(slice(None),)*attr + (slice(start, start+x.shape[attr]),)]
    if op == "matmul":
        operand = args[1-i]._value if raw else args[1-i]
        transposed = operand.swapaxes(-1, -2)
        g = transposed @ g if i else g @ transposed
    elif op != "broadcast":
        slope = _partial(y, i, raw)
        if type(slope) is not int or slope != 1:
            g = g * slope
    return _unbroadcast(g, x.shape)


def _reverse(outputs, inputs, seeds, *, raw=False):
    order = _order(outputs)
    active = None
    if not raw or any(x._args for x in inputs):
        active = set(inputs)
        for x in order:
            if any(a in active for a in x._args):
                active.add(x)
    bars = {}
    for y, seed in zip(outputs, seeds, strict=True):
        if seed.shape != y.shape:
            raise ValueError(f"gradient shape {seed.shape} must match output shape {y.shape}")
        if raw:
            seed = seed._value
        bars[y] = bars[y] + seed if y in bars else seed
    for y in reversed(order):
        if y not in bars:
            continue
        for i, x in enumerate(y._args):
            if (x.requires_grad if active is None else x in active):
                part = _pullback(y, i, bars[y], raw)
                bars[x] = bars[x] + part if x in bars else part
    if raw:
        return tuple(Tensor._node(np.asarray(bars[x]).copy() if x in bars else np.zeros_like(x._value),
                                  False, None, (), None) for x in inputs)
    return tuple(bars[x] if x in bars else _constant(0., x.dtype).broadcast_to(x.shape) for x in inputs)


def grad(output: Tensor, inputs: Tensor | Sequence[Tensor], gradient: ArrayLike | Tensor | None = None,
         *, create_graph: bool = False):
    """Return vector-Jacobian products. Set create_graph to differentiate the result again."""
    if not isinstance(output, Tensor):
        raise TypeError("expected a Tensor output")
    if gradient is None and output.ndim:
        raise ValueError("a non-scalar output requires an explicit gradient or a scalar reduction")
    single = isinstance(inputs, Tensor)
    nodes = (inputs,) if single else tuple(inputs)
    if any(not isinstance(x, Tensor) or not x.requires_grad for x in nodes):
        raise ValueError("grad inputs must be tensors with requires_grad=True")
    seed = _constant(1. if gradient is None else gradient, output.dtype)
    if not create_graph and _TRACING.get():
        raise ValueError("use create_graph=True when differentiating inside a traced program")
    result = _reverse((output,), nodes, (seed,), raw=not create_graph)
    return result[0] if single else result


def jacobian(output: Tensor, x: Tensor, *, create_graph: bool = False) -> Tensor:
    """Return the dense output-shape by input-shape Jacobian, one seed at a time."""
    rows = []
    for i in range(output._value.size):
        seed = np.zeros(output.shape, dtype=output.dtype)
        seed.flat[i] = 1
        rows.append(grad(output, x, seed, create_graph=create_graph))
    return stack(rows).reshape(output.shape+x.shape)


def hessian(output: Tensor, x: Tensor) -> Tensor:
    """Return the Hessian of a scalar objective."""
    return jacobian(grad(output, x, create_graph=True), x)


def _jvp(output, tangents):
    """Push one coordinate direction through a graph. Reuse earlier input jets."""
    cache = dict(tangents)
    for y in _order((output,)):
        if y in cache:
            continue
        args, op = y._args, y._op
        parts = []
        for i, x in enumerate(args):
            if x not in cache:
                continue
            dx = cache[x]
            if op in ("sum", "reshape", "transpose", "slice", "scatter", "broadcast"):
                part = _apply(op, dx, attr=y._attr)
            elif op == "cat":
                part = cat([cache[a] if a in cache else _constant(0., a.dtype).broadcast_to(a.shape)
                            for a in args], y._attr)
                parts.append(part)
                break
            elif op == "matmul":
                part = args[0] @ dx if i else dx @ args[1]
            else:
                part = dx * _partial(y, i)
            parts.append(part)
        if parts:
            cache[y] = sum(parts[1:], parts[0]).broadcast_to(y.shape)
    return cache[output] if output in cache else _constant(0., output.dtype).broadcast_to(output.shape)


def jvp(output: Tensor, x: Tensor, tangent: ArrayLike | Tensor) -> Tensor:
    """Apply the Jacobian of output with respect to x to a direction without forming it."""
    tangent = _constant(tangent, x.dtype)
    if tangent.shape != x.shape:
        raise ValueError("the tangent must match the input shape")
    return _jvp(output, {x: tangent})


class _Program:
    """Lower a graph to a fixed sequence of array primitives. No code generation or eval."""

    def __init__(self, inputs, outputs, backend=None):
        xp = np if backend is None else backend.xp
        array = np.asarray if backend is None else backend.array
        slots = {x: i for i, x in enumerate(inputs)}
        self.operations = []
        self.constants = []
        order = _order(outputs)
        for x in order:
            if x._op is None and x not in slots:
                if x.requires_grad:
                    raise ValueError("unbound trainable tensor captured by function. Pass it as an explicit input")
                slots[x] = len(slots)
                self.constants.append(array(x._value))
        for x in order:
            if x in slots:
                continue
            slots[x] = len(slots)
            self.operations.append((_kernel(x._op, x._attr, xp), tuple(slots[a] for a in x._args)))
        self.outputs = tuple(slots[x] for x in outputs)

    def __call__(self, *inputs):
        values = [*inputs, *self.constants]
        for fn, args in self.operations:
            if len(args) == 1:
                v = fn(values[args[0]])
            elif len(args) == 2:
                v = fn(values[args[0]], values[args[1]])
            else:
                v = fn(*(values[i] for i in args))
            values.append(v)
        return tuple(values[i] for i in self.outputs)


def _signature(inputs, outputs):
    """Capture topology and constants independently of parameter values."""
    slots = {x: i for i, x in enumerate(inputs)}
    digest = hashlib.sha256()
    for node in _order(outputs):
        if node in slots:
            continue
        slots[node] = len(slots)
        digest.update(repr((node._op, node._attr, tuple(slots[a] for a in node._args))).encode())
        if node._op is None:
            digest.update(repr((node.shape, node.dtype.str)).encode())
            digest.update(node._value.tobytes())
    digest.update(repr(tuple(slots[x] for x in outputs)).encode())
    return digest.hexdigest()


def compile_value_and_grad(fn: Callable, *examples: ArrayLike) -> Callable:
    """Trace a pure scalar function once. Return a callable producing (value, gradients)."""
    inputs = tuple(Tensor(a) for a in examples)
    if not inputs or len({x.dtype for x in inputs}) != 1:
        raise ValueError("supply one or more examples with the same floating dtype")
    with _tracing():
        value = fn(*inputs)
        gradients = grad(value, inputs, create_graph=True)
    program = _Program(inputs, (value, *gradients))
    specs = tuple((x.shape, x.dtype) for x in inputs)

    def evaluate(*values):
        arrays = tuple(map(_array, values))
        if tuple((a.shape, a.dtype) for a in arrays) != specs:
            raise ValueError(f"compiled input shapes and dtypes must match {specs}")
        result, *bars = program(*arrays)
        return np.asarray(result).copy(), tuple(np.asarray(g).copy() for g in bars)

    return evaluate
