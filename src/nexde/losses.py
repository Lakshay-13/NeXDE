"""Collocation losses and their array-runtime pullbacks."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

LOSS_NAMES = ("mse", "mae", "huber", "logcosh")


@dataclass(frozen=True)
class Loss:
    """Custom scalar loss and gradient with respect to its residual vector."""

    name: str
    value_and_gradient: Callable[[Any, Any], tuple[Any, Any]]

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name or not callable(self.value_and_gradient):
            raise ValueError("a custom loss needs a stable name and a value_and_gradient callable")


def normalized_weights(values, size=None):
    weights = np.asarray(values, dtype=np.float64)
    if (weights.ndim != 1 or not weights.size or (size is not None and len(weights) != size)
            or not np.isfinite(weights).all() or (weights < 0).any() or not (weights > 0).any()):
        raise ValueError("sample weights need one finite nonnegative value per residual row and positive total mass")
    weights = weights / weights.max()
    return weights / weights.sum()


def value_and_gradient(loss, residual, xp, sample_weights=None):
    if isinstance(loss, Loss):
        value, direction = loss.value_and_gradient(residual, xp)
        if getattr(value, "ndim", None) != 0 or getattr(direction, "shape", None) != residual.shape:
            raise ValueError(f"loss {loss.name!r} must return a scalar and a gradient matching its residual")
        return value, direction
    if loss == "mse":
        values, direction = residual * residual, 2 * residual
    elif loss == "mae":
        absolute = xp.abs(residual)
        values, direction = absolute, xp.sign(residual)
    elif loss == "huber":
        absolute = xp.abs(residual)
        core = xp.minimum(absolute, xp.ones_like(absolute))
        values, direction = .5*core*core + absolute-core, xp.sign(residual)*core
    else:
        absolute = xp.abs(residual)
        values = absolute + xp.log1p(xp.exp(-2*absolute)) - .6931471805599453
        direction = xp.tanh(residual)
    if sample_weights is not None:
        if sample_weights.shape != residual.shape:
            raise ValueError("sample weights must match the residual output rows")
        return xp.sum(values * sample_weights), direction * sample_weights
    return xp.mean(values), direction / residual.shape[0]
