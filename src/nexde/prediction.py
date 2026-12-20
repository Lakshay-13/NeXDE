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

    def _points(self, points: ArrayLike) -> np.ndarray:
        values = np.asarray(points, dtype=float)
        if values.ndim != 2 or not len(values) or values.shape[1] != len(self.coordinates) or not np.isfinite(values).all():
            raise ValueError(f"slice points must have finite rows with columns {self.coordinates}")
        full = np.empty((len(values), len(self._varying) + len(self._fixed)))
        full[:, self._varying] = values
        for axis, value in self._fixed:
            full[:, axis] = value
        return full

    def predict(self, points: ArrayLike) -> np.ndarray:
        """Evaluate rows in the order given by coordinates."""
        return self._predict(self._points(points))

    __call__ = predict


def _bind_prediction(names, predict, fixed):
    coordinates, varying, bound = _binding(names, fixed)
    return SolutionSlice(coordinates, predict, varying, bound)


def _predict_bundle(report, predict, points, parameters):
    names = report.get("parameter_order", ())
    if not names or set(names) != parameters.keys():
        raise ValueError(f"provide exactly the bundle parameters {tuple(names)}")
    axes = report["coordinate_order"][:-len(names)]
    rows = np.asarray(points)
    if len(axes) == 1 and rows.ndim == 1:
        rows = rows[:, None]
    if (rows.ndim != 2 or not len(rows) or rows.shape[1] != len(axes)
            or rows.dtype.kind not in "iuf" or not np.isfinite(rows).all()):
        raise ValueError(f"bundle points need finite rows for coordinates {axes}")
    values = [np.asarray(parameters[name]) for name in names]
    if any(v.dtype.kind not in "iuf" or v.size == 0 or not np.isfinite(v).all() for v in values):
        raise ValueError("bundle parameters must be finite real numbers or arrays")
    grid = np.stack(np.broadcast_arrays(*values), axis=-1)
    queries = np.empty((*grid.shape[:-1], len(rows), len(axes) + len(names)))
    queries[..., :len(axes)] = rows
    queries[..., len(axes):] = grid[..., None, :]
    return predict(queries.reshape(-1, queries.shape[-1])).reshape(*queries.shape[:-1], -1)
