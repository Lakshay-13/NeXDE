"""Reverse-mode differentiation for real tensor programs, with reusable derivative graphs."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache, partial
import hashlib
import operator

import numpy as np
from numpy.typing import ArrayLike


_TRACING = ContextVar("nexde_tracing", default=False)


class _DynamicBranch(TypeError):
    """A tensor value determines Python control flow."""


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


def _axes(axis, n):
    if axis is None:
        return tuple(range(n))
    dims = tuple(_axis(a, n) for a in (axis if isinstance(axis, tuple) else (axis,)))
    if len(dims) != len(set(dims)):
        raise ValueError("duplicate reduction axis")
    return dims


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


# Shared with the portable graph reader. Only these names may reach array backends.
_UNARY_OPS = frozenset("""
    neg sin cos tan arcsin arccos arctan sinh cosh tanh arcsinh arccosh arctanh
    exp expm1 log log1p log2 log10 sqrt abs sign positive floor ceil round erf
""".split())
_COMPARISONS = {"eq": operator.eq, "ne": operator.ne, "le": operator.le, "ge": operator.ge}
_BINARY_OPS = frozenset(_BINARY) | _COMPARISONS.keys() | {"arctan2", "maximum", "minimum", "logaddexp"}
_REDUCTIONS = {"sum", "amax", "amin"}
_NORMALIZE = {"softmax", "log_softmax", "logsumexp"}


def _cpu_unary(name):
    try:
        from . import _cpu_jets
    except ImportError:
        return getattr(np, name)
    kernel = getattr(_cpu_jets, name, None)
    if kernel is None:
        kernel = getattr(_cpu_jets, name + "64", None)
        dtypes = (np.float64,)
    else:
        dtypes = (np.float32, np.float64)
    fallback = getattr(np, name)
    if kernel is None:
        return fallback

    def run(x):
        if (x.size < 256 or not x.flags.c_contiguous or not x.flags.aligned or
                x.dtype not in dtypes):
            return fallback(x)
        out = np.empty_like(x)
        kernel(x, out)
        return out
    return run


_UNARY = {key: _cpu_unary(key) for key in ("sin", "cos", "tanh", "exp", "expm1", "sinh", "cosh", "arctan")}
try:
    from ._cpu_jets import softmax as _row_softmax
except ImportError:
    _row_softmax = None


def _normalize(op, axis, xp):
    if xp.__name__ == "torch":
        if op == "logsumexp":
            return lambda x: xp.logsumexp(x, dim=axis, keepdim=True)
        return partial(getattr(xp, op), dim=axis)
    if xp.__name__ == "mlx.core" and op == "softmax":
        return partial(xp.softmax, axis=axis)

    def run(x):
        if (xp is np and op == "softmax" and axis == x.ndim-1 and _row_softmax is not None
                and x.size >= 64 and x.flags.c_contiguous and x.flags.aligned
                and x.dtype in (np.float32, np.float64)):
            out = np.empty_like(x)
            _row_softmax(x, out)
            return out
        high = xp.max(x, axis=axis, keepdims=True)
        shifted = x-high
        if xp is np and op == "softmax":
            np.exp(shifted, out=shifted)
            shifted /= shifted.sum(axis=axis, keepdims=True)
            return shifted
        weights = xp.exp(shifted)
        total = xp.sum(weights, axis=axis, keepdims=True)
        if op == "softmax":
            return weights/total
        log_sum = xp.log(total)
        return high + log_sum if op == "logsumexp" else shifted-log_sum

    return run


def _softmax_adjoint(axis, y, g):
    if (_row_softmax is not None and axis == y.ndim-1 and y.size >= 64
            and g.flags.c_contiguous and y.flags.c_contiguous and g.flags.aligned and y.flags.aligned
            and y.dtype == g.dtype and y.dtype in (np.float32, np.float64)):
        out = np.empty_like(y)
        _row_softmax(y, out, g)
        return out
    return y*(g-(g*y).sum(axis, keepdims=True))


def _kernel(op, attr, xp):
    if xp is np and op == "softmax_adjoint":
        return partial(_softmax_adjoint, attr)
    if xp is np and op in _UNARY:
        return _UNARY[op]
    if op in _BINARY:
        return _BINARY[op]
    if op in _COMPARISONS:
        compare = _COMPARISONS[op]
        return lambda x, y: xp.where(compare(x, y), xp.ones_like(x), xp.zeros_like(x))
    if op == "neg":
        return operator.neg
    if op == "erf":
        from ._activation import _erf
        return lambda x: _erf(x, xp).reshape(x.shape)
    if op == "pow":
        if attr == 2:
            return xp.square
        if attr == 3:
            return lambda x: x*x*x
        if attr == 4:
            return lambda x: xp.square(xp.square(x))
        if attr == 1:
            return lambda x: x
        return lambda x: x ** attr
    if op == "reshape":
        return lambda x: x.reshape(attr)
    if op == "transpose":
        return (lambda x: x.permute(attr)) if xp.__name__ == "torch" else (lambda x: xp.transpose(x, attr))
    if op == "broadcast":
        return lambda x: xp.broadcast_to(x, attr)
    if op in _REDUCTIONS:
        if xp.__name__ == "torch":
            return partial(getattr(xp, op), dim=attr, keepdim=True)
        fn = getattr(xp, {"amax": "max", "amin": "min"}.get(op, op))
        return partial(fn, axis=attr, keepdims=True)
    if op in _NORMALIZE:
        return _normalize(op, attr, xp)
    if op == "cumsum":
        return partial(xp.cumsum, dim=attr) if xp.__name__ == "torch" else partial(xp.cumsum, axis=attr)
    if op == "flip":
        return partial(xp.flip, dims=attr) if xp.__name__ == "torch" else partial(xp.flip, axis=attr)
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
        if self.ndim:
            raise TypeError("Python branches require a scalar condition. Use where for arrays")
        if _TRACING.get():
            raise _DynamicBranch("data-dependent Python branches require dynamic=True or where(condition, a, b)")
        return bool(self._value)

    def __array__(self, dtype=None, copy=None):
        raise TypeError("implicit conversion would detach the gradient. Use tensor.numpy() explicitly")

    def numpy(self) -> np.ndarray:
        if _TRACING.get():
            raise TypeError("cannot detach values while tracing a tensor program")
        return self._value.copy()

    def item(self) -> float:
        if _TRACING.get():
            raise _DynamicBranch("cannot detach values while tracing a tensor program")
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
    def __ge__(self, other): return self._binary(other, "ge")
    def __le__(self, other): return self._binary(other, "le")
    def __eq__(self, other): return NotImplemented if other is None else self._binary(other, "eq")
    def __ne__(self, other): return NotImplemented if other is None else self._binary(other, "ne")

    # Tape entries are keyed by identity even when values compare equal.
    __hash__ = object.__hash__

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

    def pow(self, exponent):
        return self ** exponent

    matmul = __matmul__

    def dot(self, other):
        other = _constant(other, self.dtype)
        if self.ndim != 1 or self.shape != other.shape:
            raise ValueError("dot requires two vectors of the same length")
        return self @ other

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

    def unsqueeze(self, axis):
        i = _axis(axis, self.ndim + 1)
        return self.reshape(self.shape[:i]+(1,)+self.shape[i:])

    def squeeze(self, axis=None):
        dims = _axes(axis, self.ndim)
        if axis is not None and any(self.shape[i] != 1 for i in dims):
            raise ValueError("can only squeeze axes of size one")
        return self.reshape(tuple(d for i, d in enumerate(self.shape) if d != 1 or i not in dims))

    def flatten(self, start_dim=0, end_dim=-1):
        if not self.ndim:
            return self.reshape(1)
        a, b = _axis(start_dim, self.ndim), _axis(end_dim, self.ndim)
        if a > b:
            raise ValueError("start_dim must not exceed end_dim")
        return self.reshape(self.shape[:a]+(int(np.prod(self.shape[a:b+1])),)+self.shape[b+1:])

    def moveaxis(self, source, destination):
        axes = list(range(self.ndim))
        axes.insert(_axis(destination, self.ndim), axes.pop(_axis(source, self.ndim)))
        return self.transpose(axes)

    def tensordot(self, other, axes=2):
        """Contract arbitrary pairs of axes via a matrix product."""
        other = _constant(other, self.dtype)
        if isinstance(axes, (int, np.integer)):
            if not 0 <= axes <= min(self.ndim, other.ndim):
                raise ValueError("invalid number of contraction axes")
            left, right = tuple(range(self.ndim-axes, self.ndim)), tuple(range(axes))
        else:
            a, b = axes
            left = _axes(tuple(a) if isinstance(a, list) else a, self.ndim)
            right = _axes(tuple(b) if isinstance(b, list) else b, other.ndim)
        contracted = tuple(self.shape[i] for i in left)
        if contracted != tuple(other.shape[i] for i in right):
            raise ValueError("contraction axes must have matching dimensions")
        rows = tuple(i for i in range(self.ndim) if i not in left)
        cols = tuple(i for i in range(other.ndim) if i not in right)
        m = tuple(self.shape[i] for i in rows)
        n = tuple(other.shape[i] for i in cols)
        k = int(np.prod(contracted))
        x = self.transpose(rows+left).reshape(int(np.prod(m)), k)
        y = other.transpose(right+cols).reshape(k, int(np.prod(n)))
        return (x @ y).reshape(m+n)

    def outer(self, other):
        return self.flatten().unsqueeze(1) * _constant(other, self.dtype).flatten()

    def repeat_interleave(self, repeats, axis=None):
        if type(repeats) is not int or repeats < 0:
            raise ValueError("repeats must be a nonnegative integer")
        if axis is None:
            return self.flatten().repeat_interleave(repeats, 0)
        i = _axis(axis, self.ndim)
        expanded = self.shape[:i+1]+(repeats,)+self.shape[i+1:]
        return self.unsqueeze(i+1).broadcast_to(expanded).flatten(i, i+1)

    def flip(self, axis=None):
        axes = _axes(axis, self.ndim)
        return _apply("flip", self, attr=axes) if axes else self

    def unbind(self, axis=0):
        axis = _axis(axis, self.ndim)
        return tuple(self[(slice(None),)*axis+(i,)] for i in range(self.shape[axis]))

    def split(self, size, axis=0):
        axis = _axis(axis, self.ndim)
        if type(size) is not int or size <= 0:
            raise ValueError("split size must be a positive integer")
        return tuple(self[(slice(None),)*axis+(slice(i, i+size),)] for i in range(0, self.shape[axis], size))

    def cumsum(self, axis=None):
        if axis is None:
            return self.flatten().cumsum(0)
        return _apply("cumsum", self, attr=_axis(axis, self.ndim))

    def diff(self, n=1, axis=-1):
        if type(n) is not int or n < 0:
            raise ValueError("difference order must be a nonnegative integer")
        prefix = (slice(None),)*_axis(axis, self.ndim)
        y = self
        for _ in range(n):
            y = y[prefix+(slice(1, None),)] - y[prefix+(slice(None, -1),)]
        return y

    def _reduce(self, op, axis, keepdims):
        axes = _axes(axis, self.ndim)
        if not axes:
            return self
        result = _apply(op, self, attr=axes)
        return result if keepdims else result.reshape(tuple(n for i, n in enumerate(self.shape) if i not in axes))

    def sum(self, axis=None, keepdims=False):
        return self._reduce("sum", axis, keepdims)

    def max(self, axis=None, keepdims=False):
        return self._reduce("amax", axis, keepdims)

    def min(self, axis=None, keepdims=False):
        return self._reduce("amin", axis, keepdims)

    def mean(self, axis=None, keepdims=False):
        total = self.sum(axis, keepdims)
        if not self._value.size:
            raise ValueError("mean of an empty tensor")
        return total / (self._value.size // total._value.size)

    def var(self, axis=None, ddof=0, keepdims=False):
        count = int(np.prod([self.shape[i] for i in _axes(axis, self.ndim)]))
        if not isinstance(ddof, (int, float)) or not count > ddof:
            raise ValueError("ddof must be smaller than the reduction size")
        d = self-self.mean(axis, keepdims=True)
        return d.square().sum(axis, keepdims)/(count-ddof)

    def std(self, axis=None, ddof=0, keepdims=False):
        return _safe_root(self.var(axis, ddof, keepdims))

    def norm(self, axis=None, keepdims=False):
        """Euclidean norm, with a zero subgradient at the origin."""
        return _safe_root(self.square().sum(axis, keepdims))

    def softmax(self, axis=-1):
        return _apply("softmax", self, attr=_axis(axis, self.ndim))

    def log_softmax(self, axis=-1):
        return _apply("log_softmax", self, attr=_axis(axis, self.ndim))

    def logsumexp(self, axis=-1, keepdims=False):
        axis = _axis(axis, self.ndim)
        y = _apply("logsumexp", self, attr=axis)
        return y if keepdims else y.squeeze(axis)

    def sin(self): return _apply("sin", self)
    def cos(self): return _apply("cos", self)
    def exp(self): return _apply("exp", self)
    def log(self): return _apply("log", self)
    def log1p(self): return _apply("log1p", self)
    def sqrt(self): return _apply("sqrt", self)
    def tanh(self): return _apply("tanh", self)
    def sigmoid(self): return .5 * ((.5*self).tanh() + 1.)
    def relu(self): return where(self, self, 0.)
    def tan(self): return _apply("tan", self)
    def asin(self): return _apply("arcsin", self)
    def acos(self): return _apply("arccos", self)
    def atan(self): return _apply("arctan", self)
    def atan2(self, other): return self._binary(other, "arctan2")
    def sinh(self): return _apply("sinh", self)
    def cosh(self): return _apply("cosh", self)
    def asinh(self): return _apply("arcsinh", self)
    def acosh(self): return _apply("arccosh", self)
    def atanh(self): return _apply("arctanh", self)
    def expm1(self): return _apply("expm1", self)
    def erf(self): return _apply("erf", self)
    def log10(self): return _apply("log10", self)
    def log2(self): return _apply("log2", self)
    def logaddexp(self, other): return self._binary(other, "logaddexp")
    def maximum(self, other): return self._binary(other, "maximum")
    def minimum(self, other): return self._binary(other, "minimum")
    def sign(self): return _apply("sign", self)
    def floor(self): return _apply("floor", self)
    def ceil(self): return _apply("ceil", self)
    def round(self): return _apply("round", self)
    def reciprocal(self): return 1/self
    def rsqrt(self): return 1/self.sqrt()
    def softplus(self): return self.logaddexp(0.)
    def silu(self): return self*self.sigmoid()
    def gelu(self): return .5*self*(1+(.7978845608028654*(self + .044715*self**3)).tanh())
    def square(self): return self*self

    def clip(self, min=None, max=None):
        if min is None and max is None:
            raise ValueError("clip requires at least one bound")
        result = self if min is None else self.maximum(min)
        return result if max is None else result.minimum(max)

    clamp = clip
    permute = transpose
    arcsin, arccos, arctan, arctan2 = asin, acos, atan, atan2
    arcsinh, arccosh, arctanh = asinh, acosh, atanh
    amax, amin = max, min

    def abs(self): return abs(self)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if method != "__call__" or kwargs:
            return NotImplemented
        left = _constant(inputs[0], self.dtype)
        if len(inputs) == 1:
            name = {"negative": "__neg__", "absolute": "abs"}.get(ufunc.__name__, ufunc.__name__)
            if name == "positive":
                return left
            if name in _UNARY_OPS or name in ("__neg__", "square", "reciprocal"):
                return getattr(left, name)()
        elif len(inputs) == 2:
            fn = {np.add: operator.add, np.subtract: operator.sub, np.multiply: operator.mul,
                  np.divide: operator.truediv, np.power: operator.pow, np.matmul: operator.matmul,
                  np.greater: operator.gt, np.less: operator.lt, np.greater_equal: operator.ge,
                  np.less_equal: operator.le, np.equal: operator.eq, np.not_equal: operator.ne,
                  np.maximum: Tensor.maximum, np.minimum: Tensor.minimum,
                  np.logaddexp: Tensor.logaddexp, np.arctan2: Tensor.atan2}.get(ufunc)
            if fn is not None:
                return fn(left, inputs[1])
        return NotImplemented

    def __array_function__(self, func, types, args, kwargs):
        if func in (np.tensordot, np.outer):
            fn = Tensor.tensordot if func is np.tensordot else Tensor.outer
            return fn(_constant(args[0], self.dtype), *args[1:], **kwargs)
        fn = {np.repeat: Tensor.repeat_interleave, np.mean: Tensor.mean, np.sum: Tensor.sum, np.reshape: Tensor.reshape, np.transpose: Tensor.transpose,
              np.concatenate: cat, np.stack: stack, np.where: where, np.broadcast_to: Tensor.broadcast_to,
              np.squeeze: Tensor.squeeze, np.expand_dims: Tensor.unsqueeze, np.moveaxis: Tensor.moveaxis,
              np.swapaxes: Tensor.swapaxes, np.flip: Tensor.flip, np.diff: Tensor.diff, np.cumsum: Tensor.cumsum,
              np.max: Tensor.max, np.min: Tensor.min, np.amax: Tensor.max, np.amin: Tensor.min,
              np.clip: Tensor.clip, np.round: Tensor.round, np.var: _var, np.std: _std, np.linalg.norm: _norm}.get(func)
        return NotImplemented if fn is None else fn(*args, **kwargs)


def _var(a, axis=None, *, ddof=0, keepdims=False):
    return a.var(axis, ddof, keepdims)


def _std(a, axis=None, *, ddof=0, keepdims=False):
    return a.std(axis, ddof, keepdims)


def _norm(x, ord=None, axis=None, keepdims=False):
    if ord is not None:
        raise ValueError("only the default Euclidean or Frobenius norm is supported")
    return x.norm(axis, keepdims)


def _safe_root(x):
    return where(x, where(x, x, 1.).sqrt(), 0.)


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
    if op == "tan": return 1+y*y
    if op == "arctan": return 1/(1+x*x)
    if op == "arctan2":
        return (-x if i else args[1])/(x*x+args[1]*args[1])
    if op == "sinh": return _UNARY["cosh"](x) if raw else x.cosh()
    if op == "cosh": return _UNARY["sinh"](x) if raw else x.sinh()
    if op in ("arcsin", "arccos"): return (-1 if op == "arccos" else 1)/np.sqrt(1-x*x)
    if op == "arcsinh": return 1/np.sqrt(1+x*x)
    if op == "arccosh": return 1/np.sqrt(x*x-1)
    if op == "arctanh": return 1/(1-x*x)
    if op == "expm1": return _UNARY["exp"](x) if raw else x.exp()
    if op == "erf": return 1.1283791670955126*np.exp(-x*x)
    if op == "log2": return 1/(x*0.6931471805599453)
    if op == "log10": return 1/(x*2.302585092994046)
    if op == "logaddexp": return np.exp(args[i]-y)
    if op in ("maximum", "minimum"):
        return .5*(1 + np.sign(args[i]-args[1-i])*(1 if op == "maximum" else -1))
    if op in _COMPARISONS or op in ("positive", "sign", "floor", "ceil", "round"): return 0
    if op == "where":
        if i == 0: return 0
        if raw: return (x > 0) if i == 1 else ~(x > 0)
        return where(x, 1., 0.) if i == 1 else where(x, 0., 1.)
    raise ValueError(f"no derivative for {op}")


def _reduction_derivative(y, g, *, raw=False, forward=False):
    """Apply a reduction's Jacobian in either direction without materializing it."""
    op, axis = y._op, y._attr
    x = y._args[0]
    if raw:
        x, y = x._value, y._value
    if op == "softmax":
        if raw:
            return _softmax_adjoint(axis, y, g)
        return y*(g-(g*y).sum(axis, keepdims=True))
    if op == "log_softmax":
        p = np.exp(y)
        if forward:
            return g-(g*p).sum(axis, keepdims=True)
        return g-p*g.sum(axis, keepdims=True)
    if op == "logsumexp":
        weights = np.exp(x-y)
    else:
        mask = 1-abs(np.sign(x-y))
        weights = mask/mask.sum(axis, keepdims=True)
    return (weights*g).sum(axis, keepdims=True) if forward else weights*g


def _pullback(y, i, g, raw=False):
    op, args, attr = y._op, y._args, y._attr
    x = args[i]
    if op == "reshape": return g.reshape(x.shape)
    if op == "transpose": return g.transpose(tuple(attr.index(k) for k in range(len(attr))))
    if op == "sum": return np.broadcast_to(g, x.shape) if raw else g.broadcast_to(x.shape)
    if op in _NORMALIZE or op in ("amax", "amin"):
        return _reduction_derivative(y, g, raw=raw)
    if op == "flip": return np.flip(g, attr)
    if op == "cumsum":
        return np.flip(np.flip(g, attr).cumsum(attr), attr)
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


def _reverse(outputs, inputs, seeds, *, raw=False, fuse_cpu=False):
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
                # Fuse only terminal CPU derivatives. Higher derivatives need the primitive graph.
                if fuse_cpu and y._op == "softmax":
                    part = _apply("softmax_adjoint", y, bars[y], attr=y._attr)
                else:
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
            if op in _NORMALIZE or op in ("amax", "amin"):
                part = _reduction_derivative(y, dx, forward=True)
            elif op in ("sum", "reshape", "transpose", "slice", "scatter", "broadcast", "flip", "cumsum"):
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


def hvp(output: Tensor, x: Tensor, vector: ArrayLike | Tensor) -> Tensor:
    """Compute Hessian times vector without building a dense Hessian."""
    return jvp(grad(output, x, create_graph=True), x, vector)


class _Program:
    """Lower a graph to a fixed sequence of array primitives. No code generation or eval."""

    def __init__(self, inputs, outputs, backend=None):
        xp = np if backend is None else backend.xp
        array = np.asarray if backend is None else backend.array
        slots = {x: i for i, x in enumerate(inputs)}
        self.operations = []
        self.constants = []
        order = _order(outputs)
        literals = {}
        for x in order:
            if x in slots:
                continue
            if x._op is None and x.requires_grad:
                raise ValueError("unbound trainable tensor captured by function. Pass it as an explicit input")
            # Fold scalar-only subgraphs, but keep large broadcast constants as views.
            if x._op is None or (not x.requires_grad and x._value.size == 1):
                key = (x.shape, x.dtype, x._value.tobytes()) if x._value.size == 1 else x
                if key not in literals:
                    literals[key] = len(inputs)+len(self.constants)
                    self.constants.append(array(x._value))
                slots[x] = literals[key]
        offset = len(inputs)+len(self.constants)
        common = {}
        nodes = []
        for x in order:
            if x in slots:
                continue
            args = tuple(slots[a] for a in x._args)
            attr = repr(x._attr) if x._op in ("slice", "scatter") else x._attr
            key = x._op, attr, args
            if key not in common:
                common[key] = offset+len(self.operations)
                nodes.append((x, args))
                self.operations.append((_kernel(x._op, x._attr, xp), args))
            slots[x] = common[key]
        self.outputs = tuple(slots[x] for x in outputs)
        self.native = None
        if xp is np and inputs:
            from ._tensor_plan import bind
            dtype = inputs[0].dtype if backend is None else np.dtype(backend.dtype_name)
            self.native = bind(inputs, self.constants, nodes, self.outputs, dtype)
        # Reuse list slots after their final read. Never mutate a buffer which
        # may still be shared by a view, the caller, or a later evaluation.
        last = {i: step for step, (_, args) in enumerate(self.operations) for i in args}
        last.update(dict.fromkeys(self.outputs, len(self.operations)))
        slots = list(range(offset))
        free = []
        for step, (fn, args) in enumerate(self.operations):
            reads = tuple(slots[i] for i in args)
            free.extend(slots[i] for i in set(args) if last[i] == step)
            dest = free.pop() if free else offset
            if dest == offset:
                offset += 1
            slots.append(dest)
            self.operations[step] = fn, reads, dest
        self.outputs = tuple(slots[i] for i in self.outputs)
        self.scratch = offset-len(inputs)-len(self.constants)

    def __call__(self, *inputs):
        if self.native is not None:
            result = self.native(inputs)
            if result is not None:
                return result
        values = [*inputs, *self.constants, *([None]*self.scratch)]
        for fn, args, dest in self.operations:
            if len(args) == 1:
                v = fn(values[args[0]])
            elif len(args) == 2:
                v = fn(values[args[0]], values[args[1]])
            else:
                v = fn(*(values[i] for i in args))
            values[dest] = v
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


def _arguments(values):
    arrays = tuple(map(_array, values))
    if not arrays or any(x.dtype != arrays[0].dtype for x in arrays):
        raise ValueError("supply one or more examples with the same floating dtype")
    return arrays


def _torch_run(fn, arrays):
    try:
        import torch
    except ImportError as error:
        raise RuntimeError("install nexde[torch] to differentiate this function with PyTorch") from error
    with torch.enable_grad():
        args = tuple(torch.from_numpy(x.copy()).requires_grad_(True) for x in arrays)
        output = fn(*args)
        if not isinstance(output, torch.Tensor) or output.ndim or not output.requires_grad:
            raise ValueError("the PyTorch function must return one differentiable scalar")
        bars = torch.autograd.grad(output, args, allow_unused=True)
        return output.detach().numpy().copy(), tuple(
            g.detach().numpy().copy() if g is not None else np.zeros_like(x)
            for x, g in zip(arrays, bars, strict=True))


def _fallback(error, backend, torch_fn):
    # Retry only a missing tensor method or an explicitly unsupported primitive.
    # A shape error or bug in a callback must not silently change the result.
    return backend == "auto" and (
        isinstance(error, AttributeError) and isinstance(error.obj, Tensor)
        or isinstance(error, NotImplementedError) and torch_fn is not None)


def _check_backend(backend, torch_fn):
    if backend not in ("native", "auto", "torch"):
        raise ValueError("backend must be 'native', 'auto' or 'torch'")
    if torch_fn is not None and (backend == "native" or not callable(torch_fn)):
        raise ValueError("torch_fn needs a callable and the auto or torch backend")


def _eager_value_and_grad(fn, arrays, backend, torch_fn):
    if backend != "torch":
        inputs = tuple(map(Tensor, arrays))
        try:
            y = fn(*inputs)
            bars = grad(y, inputs)
            return "eager", (y.numpy(), tuple(g._value for g in bars))
        except (AttributeError, NotImplementedError) as error:
            if not _fallback(error, backend, torch_fn):
                raise
    return "torch", _torch_run(torch_fn if torch_fn is not None else fn, arrays)


def value_and_grad(fn: Callable, *values: ArrayLike, backend: str = "auto", torch_fn: Callable | None = None):
    """Evaluate a scalar function with eager control flow. Return NumPy value and gradients."""
    _check_backend(backend, torch_fn)
    _, result = _eager_value_and_grad(fn, _arguments(values), backend, torch_fn)
    return result


def _trace_program(fn, specs):
    # The tracer cannot read data-dependent values. Do not retain example arrays in the cache.
    with _tracing():
        inputs = tuple(Tensor(np.ones(shape, dtype=dtype)) for shape, dtype in specs)
        value = fn(*inputs)
        if not isinstance(value, Tensor) or value.ndim:
            raise ValueError("a compiled function must return a scalar Tensor")
        gradients = _reverse((value,), inputs, (_constant(1., value.dtype),), fuse_cpu=True)
    return _Program(inputs, (value, *gradients))


class CompiledFunction:
    """A callable with one native graph per signature or an explicitly reported eager route."""

    def __init__(self, fn, examples, *, dynamic, max_graphs, backend, torch_fn):
        _check_backend(backend, torch_fn)
        if type(max_graphs) is not int or max_graphs < 1:
            raise ValueError("max_graphs must be a positive integer")
        if type(dynamic) is not bool:
            raise TypeError("dynamic must be a boolean")
        self._fn, self._dynamic = fn, dynamic
        self._backend, self._torch_fn = backend, torch_fn
        self._specs = tuple((a.shape, a.dtype) for a in _arguments(examples))
        prepare = partial(self._prepare, fn, dynamic, backend, torch_fn)
        self._cache = lru_cache(maxsize=max_graphs)(prepare)
        self.backend, self._program = self._cache(self._specs)

    @staticmethod
    def _prepare(fn, dynamic, backend, torch_fn, specs):
        if backend != "torch":
            try:
                return "native", _trace_program(fn, specs)
            except _DynamicBranch:
                if not dynamic:
                    raise
                return "eager", None
            except (AttributeError, NotImplementedError) as error:
                if not _fallback(error, backend, torch_fn):
                    raise
        return "torch", None

    @property
    def execution_engine(self) -> str:
        """Preferred engine for the last signature. Strided inputs use array primitives."""
        if self._program is None:
            return self.backend
        return "cpp" if self._program.native is not None else "numpy"

    @property
    def operation_count(self):
        """Number of operations in the last native graph, or zero for an eager route."""
        return len(self._program.operations) if self._program is not None else 0

    def cache_info(self):
        return self._cache.cache_info()

    def clear_cache(self):
        """Forget traced signatures and captured constants."""
        self._cache.cache_clear()
        self._program = None

    def __call__(self, *values):
        arrays = tuple(map(_array, values))
        specs = tuple((a.shape, a.dtype) for a in arrays)
        if len(arrays) != len(self._specs) or not self._dynamic and specs != self._specs:
            raise ValueError(f"compiled input shapes and dtypes must match {self._specs}")
        if self._dynamic and any(x.dtype != arrays[0].dtype for x in arrays):
            raise ValueError("all tensor arguments need the same dtype")
        route, program = self._cache(specs)
        self.backend, self._program = route, program
        if route == "torch":
            return _torch_run(self._torch_fn if self._torch_fn is not None else self._fn, arrays)
        if route == "eager":
            # The same signature can take a different branch on the next call.
            self.backend, result = _eager_value_and_grad(self._fn, arrays, self._backend, self._torch_fn)
            return result
        result, *bars = program(*arrays)
        return np.asarray(result).copy(), tuple(np.asarray(g).copy() for g in bars)


def compile_value_and_grad(fn: Callable, *examples: ArrayLike, dynamic: bool = False, max_graphs: int = 8,
                           backend: str = "auto", torch_fn: Callable | None = None) -> CompiledFunction:
    """Prepare a pure scalar function. Dynamic signatures are cached with a bounded LRU."""
    return CompiledFunction(fn, examples, dynamic=dynamic, max_graphs=max_graphs, backend=backend, torch_fn=torch_fn)
