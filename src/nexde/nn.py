"""Composable networks for independent collocation points."""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextvars import ContextVar
from importlib.util import find_spec
from itertools import count

import numpy as np

from .autograd import Tensor, cat

_rng = ContextVar("nexde_network_rng", default=None)


class Parameter(Tensor):
    """A trainable leaf registered by its containing Module."""

    def __init__(self, data):
        super().__init__(data, requires_grad=True)


class Module:
    """Define forward(x) on a batch of points. Store submodules and Parameters as attributes."""

    def forward(self, x: Tensor) -> Tensor:
        raise NotImplementedError("define forward(self, x) in your Module")

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def named_parameters(self) -> Iterator[tuple[str, Parameter]]:
        """Yield each shared leaf once, in attribute insertion order."""
        seen = set()

        def visit(obj, prefix):
            if id(obj) in seen:
                return
            seen.add(id(obj))
            if isinstance(obj, Parameter):
                yield prefix, obj
                return
            if isinstance(obj, Module):
                items = vars(obj).items()
            elif isinstance(obj, (tuple, list)):
                items = enumerate(obj)
            elif isinstance(obj, Mapping):
                items = obj.items()
            else:
                return
            for name, child in items:
                if not str(name) or "." in str(name):
                    raise ValueError("module keys must be nonempty and contain no dots")
                yield from visit(child, f"{prefix}.{name}" if prefix else str(name))

        yield from visit(self, "")

    def parameters(self) -> Iterator[Parameter]:
        return (p for _, p in self.named_parameters())

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.grad = None

    def state_dict(self) -> dict[str, np.ndarray]:
        return {key: p.numpy() for key, p in self.named_parameters()}

    def load_state_dict(self, state: Mapping) -> None:
        leaves = dict(self.named_parameters())
        if leaves.keys() != state.keys():
            raise ValueError("parameter names differ from module state")
        values = {}
        for key, p in leaves.items():
            x = np.array(state[key], dtype=p.dtype, copy=True)
            if x.shape != p.shape or not np.isfinite(x).all():
                raise ValueError(f"{key} needs finite weights of shape {p.shape}")
            values[key] = x
        for key, p in leaves.items():
            p._value = values[key]
            p.grad = None


class Linear(Module):
    """Affine layer with weight stored as (in_features, out_features)."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True, *, seed: int | None = None):
        if any(type(n) is not int or n < 1 for n in (in_features, out_features)):
            raise ValueError("Linear requires positive integer input and output widths")
        rng = _rng.get() if seed is None else None
        if rng is None:
            rng = np.random.default_rng(seed)
        scale = np.sqrt(6 / (in_features + out_features))
        self.weight = Parameter(rng.uniform(-scale, scale, (in_features, out_features)))
        self.bias = Parameter(np.zeros(out_features)) if bias else None

    def forward(self, x):
        y = x @ self.weight
        return y if self.bias is None else y + self.bias


class Tanh(Module):
    def forward(self, x):
        return x.tanh()


class Sin(Module):
    def forward(self, x):
        return x.sin()


class Sigmoid(Module):
    def forward(self, x):
        return x.sigmoid()


class ReLU(Module):
    def forward(self, x):
        return x.relu()


class SiLU(Module):
    def forward(self, x):
        return x.silu()


class Softplus(Module):
    def forward(self, x):
        return x.softplus()


class GELU(Module):
    """Gaussian error linear unit using the tanh approximation."""

    def forward(self, x):
        return x.gelu()


class Softmax(Module):
    def __init__(self, axis: int = -1):
        self.axis = axis

    def forward(self, x):
        return x.softmax(self.axis)


class Sequential(Module):
    """Apply a sequence of layers from left to right."""

    def __init__(self, *layers: Module):
        if not layers or not all(isinstance(m, Module) for m in layers):
            raise TypeError("Sequential needs one or more Module instances")
        self.layers = layers

    def __getitem__(self, i):
        return self.layers[i]

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class _Fields(Module):
    def __init__(self, models):
        self.models = models

    def forward(self, x):
        values = [model(x) for model in self.models.values()]
        if any(y.shape != (len(x), 1) for y in values):
            raise ValueError("each field model must return one column per point")
        return cat(values, axis=1)


def _materialize(model, models, fields, seed, backend="auto"):
    if model is not None and models is not None:
        raise ValueError("choose model or models, not both")

    def make(m):
        if not isinstance(m, type) and hasattr(m, "named_parameters"):
            return m
        if not callable(m):
            raise TypeError("expected a Module or a zero-argument factory")
        if backend == "native" or isinstance(m, type) and issubclass(m, Module):
            return m()
        # A spawned worker can import torch for the first time inside the factory.
        # Seed before that first call, without invoking a user factory twice.
        if find_spec("torch") is None:
            return m()
        import torch
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(next(seeds))
            return m()

    seeds = count(seed)
    token = _rng.set(np.random.default_rng(seed))
    try:
        if models is None:
            return make(model)
        if not isinstance(models, Mapping) or set(models) != set(fields):
            raise ValueError("models must contain exactly the problem fields")
        values = {field: make(models[field]) for field in fields}
        return _Fields(values) if all(isinstance(m, Module) for m in values.values()) else values
    finally:
        _rng.reset(token)
