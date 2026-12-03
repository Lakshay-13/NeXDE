"""Input ordering and callable slices for trained solution families."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from numbers import Real

import numpy as np
from numpy.typing import ArrayLike


def _binding(names: Sequence[str], fixed: Mapping[str, float]):
    if not isinstance(fixed, Mapping) or not fixed or len(fixed) >= len(names) or fixed.keys() - set(names):
        raise ValueError(f"bind needs a nonempty proper subset of the inputs {tuple(names)}")
    if any(isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) for value in fixed.values()):
        raise ValueError("bound coordinates must be finite real scalars")
    varying = tuple(i for i, name in enumerate(names) if name not in fixed)
    bound = tuple((i, float(fixed[name])) for i, name in enumerate(names) if name in fixed)
    return tuple(names[i] for i in varying), varying, bound


@dataclass(frozen=True)
class SolutionSlice:
    """Callable prediction view with chosen coordinates or parameters fixed."""

    coordinates: tuple[str, ...]
    _predict: Callable[[ArrayLike], np.ndarray]
    _varying: tuple[int, ...]
    _fixed: tuple[tuple[int, float], ...]

    def predict(self, points: ArrayLike) -> np.ndarray:
        """Evaluate rows in the order given by coordinates."""
        values = np.asarray(points, dtype=float)
        if values.ndim != 2 or not len(values) or values.shape[1] != len(self.coordinates) or not np.isfinite(values).all():
            raise ValueError(f"slice points must have finite rows with columns {self.coordinates}")
        full = np.empty((len(values), len(self._varying) + len(self._fixed)))
        full[:, self._varying] = values
        for axis, value in self._fixed:
            full[:, axis] = value
        return self._predict(full)

    __call__ = predict


def _bind_prediction(names, predict, fixed):
    coordinates, varying, bound = _binding(names, fixed)
    return SolutionSlice(coordinates, predict, varying, bound)
