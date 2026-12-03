"""Refine tensor Gauss–Legendre rules for volume-averaged residual objectives."""

from collections import deque
from dataclasses import dataclass
from math import isfinite
from numbers import Real

import numpy as np

from .sampling import SampleBatch, _grid_points, _unit_gauss


@dataclass(frozen=True)
class AdaptiveQuadrature:
    """Estimate the error of each equation's volume-averaged squared residual.

    The two tensor rules use `order` and `order + 2` nodes per axis. The
    accepted high-order rules use at most `max_points` nodes per equation region.
    By default, start with up to four cells to cover more of a localized residual.
    """

    order: int = 3
    atol: float = 1e-8
    rtol: float = .005
    max_points: int = 1024
    min_cells: int | None = None

    def __post_init__(self):
        if type(self.order) is not int or self.order < 2:
            raise ValueError("adaptive quadrature order must be an integer of at least 2")
        if type(self.max_points) is not int or self.max_points < 1:
            raise ValueError("adaptive quadrature max_points must be a positive integer")
        if self.min_cells is not None and (type(self.min_cells) is not int or self.min_cells < 1):
            raise ValueError("adaptive quadrature min_cells must be a positive integer or None")
        for name in ("atol", "rtol"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value)
                    or value < 0. or (name == "atol" and value == 0.)):
                raise ValueError("adaptive quadrature needs finite atol > 0 and rtol >= 0")
            object.__setattr__(self, name, float(value))

    def _fine_count(self, dimensions):
        nodes = (self.order + 2)**dimensions
        minimum = nodes*(self.min_cells or 1)
        if minimum > self.max_points:
            raise ValueError(f"adaptive quadrature needs at least {minimum} points for its initial {dimensions}D cells")
        return nodes


def _tensor_rule(order, dimensions):
    nodes, weights = _unit_gauss(order)
    return (_grid_points([nodes] * dimensions), np.prod(_grid_points([weights] * dimensions), axis=1))


@dataclass(frozen=True)
class _Cell:
    lo: np.ndarray
    hi: np.ndarray
    points: np.ndarray
    weights: np.ndarray
    estimate: np.ndarray
    difference: np.ndarray
    mass_difference: float


def _bisect(lo, hi):
    axis = np.argmax(hi - lo)
    middle = .5*(hi[axis] + lo[axis])
    upper, lower = hi.copy(), lo.copy()
    upper[axis] = lower[axis] = middle
    return (lo, upper), (lower, hi)


def _refine_box(bounds, integrand, settings, mapping=None):
    dimensions = len(bounds)
    fine_count = settings._fine_count(dimensions)
    coarse_nodes, coarse_weights = _tensor_rule(settings.order, dimensions)
    fine_nodes, fine_weights = _tensor_rule(settings.order + 2, dimensions)
    nodes = np.concatenate((coarse_nodes, fine_nodes))
    limit = settings.max_points // fine_count
    low, high = bounds.T

    def evaluate(cells):
        unit_points = np.concatenate([lo + (hi - lo)*nodes for lo, hi in cells])
        if mapping is None:
            points = low + (high - low)*unit_points
            densities = (None,) * len(cells)
        else:
            points, density = mapping.points_and_density(unit_points)
            densities = np.split(density, len(cells))
        values = np.asarray(integrand(points), dtype=np.float64)
        if values.ndim != 2 or len(values) != len(points) or not values.shape[1]:
            raise ValueError("adaptive quadrature needs one integrand row per point")
        if not np.isfinite(values).all():
            raise FloatingPointError("nonfinite residual while refining adaptive quadrature")
        chunks = np.split(values, len(cells), axis=0)
        point_chunks = np.split(points, len(cells), axis=0)
        result = []
        for (lo, hi), data, coordinates, density in zip(cells, chunks, point_chunks, densities):
            volume = np.prod(hi - lo)
            count = len(coarse_nodes)
            lower = volume*coarse_weights
            weights = volume*fine_weights
            mass_difference = 0.
            if density is not None:
                lower *= density[:count]
                weights *= density[count:]
                mass_difference = weights.sum() - lower.sum()
            low_rule = lower @ data[:count]
            high_rule = weights @ data[count:]
            result.append(_Cell(lo, hi, coordinates[count:], weights, high_rule, high_rule-low_rule, mass_difference))
        return result

    initial_cells = settings.min_cells or min(4, limit)
    initial = deque([(np.zeros(dimensions), np.ones(dimensions))])
    while len(initial) < initial_cells:
        initial.extend(_bisect(*initial.popleft()))
    leaves = evaluate(initial)
    while True:
        estimate = np.sum([cell.estimate for cell in leaves], axis=0)
        if mapping is None:
            cell_errors = np.abs([cell.difference for cell in leaves])
        else:
            mass = sum(cell.weights.sum() for cell in leaves)
            deltas = np.array([cell.mass_difference for cell in leaves])
            coarse_mass = mass - deltas
            if (not np.isfinite(mass) or mass <= 0
                    or not np.isfinite(coarse_mass).all() or np.any(coarse_mass <= 0)):
                raise FloatingPointError("nonfinite or zero volume estimate while refining adaptive quadrature")
            estimate /= mass
            # Change in the normalized mean when one leaf uses its coarse rule.
            difference = np.array([cell.difference for cell in leaves])
            cell_errors = np.abs(difference - deltas[:, None] * estimate) / coarse_mass[:, None]
        error = np.sum(cell_errors, axis=0)
        tolerance = settings.atol + settings.rtol*np.abs(estimate)
        if not np.isfinite([estimate, error, tolerance]).all():
            raise FloatingPointError("nonfinite error estimate while refining adaptive quadrature")
        converged = bool((error <= tolerance).all())
        if converged or len(leaves) >= limit:
            break
        index = max(range(len(leaves)), key=lambda i: np.max(cell_errors[i]/tolerance))
        cell = leaves[index]
        leaves[index:index+1] = evaluate(_bisect(cell.lo, cell.hi))
    batch = SampleBatch(np.concatenate([c.points for c in leaves]),
                        weights=np.concatenate([c.weights for c in leaves]))
    return batch, {"points": len(batch.points), "cells": len(leaves), "initial_cells": initial_cells,
                   "target_met": converged, "evaluations": (2*len(leaves)-initial_cells)*len(nodes),
                   "mean_squared_residual": estimate.tolist(),
                   "estimated_absolute_error": error.tolist(), "error_tolerance": tolerance.tolist()}
