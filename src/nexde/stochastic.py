"""Fit Itô or Stratonovich trajectories over a finite Wiener expansion."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import TypeAlias

import numpy as np
from numpy.typing import ArrayLike

from .expression import EquationGraph, Expr, _ROW_OPERATORS, _differentiate, coordinate, cos, expression, field, quadrature
from .formulation import Condition
from .losses import normalized_weights
from .problem import (_cloud, _known_keys, _mapping, _number, _parse, _positive_integer, _symbols,
                      Problem, Solution, Solver)
from .repeats import RepeatResult
from .solver import DeepONet, MLP


_Value: TypeAlias = Expr | str | float
_Vector: TypeAlias = _Value | Sequence[_Value]
_Diffusion: TypeAlias = _Value | Sequence[Sequence[_Value]]


@dataclass(frozen=True)
class _WienerBasis:
    time: str
    interval: tuple[float, float]
    drivers: int
    modes: int
    limit: float
    calculus: str

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(f"w{d}_{n}" for d in range(self.drivers) for n in range(self.modes))

    @property
    def frequencies(self) -> tuple[float, ...]:
        length = self.interval[1] - self.interval[0]
        return tuple((n + .5) * math.pi / length for n in range(self.modes))

    def describe(self) -> dict:
        return {"time": self.time, "time_bounds": self.interval, "calculus": self.calculus,
                "drivers": self.drivers, "modes_per_driver": self.modes,
                "noise_order": self.names, "training_noise_bounds": (-self.limit, self.limit)}

    def inputs(self, times: ArrayLike, noise: ArrayLike):
        times = np.atleast_1d(np.asarray(times, dtype=float))
        noise = np.atleast_2d(np.asarray(noise, dtype=float))
        start, stop = self.interval
        if times.ndim != 1 or not times.size or not np.isfinite(times).all() or np.any((times < start) | (times > stop)):
            raise ValueError("times must be a nonempty finite sequence within the SDE time interval")
        if noise.ndim != 2 or not len(noise) or noise.shape[1] != self.drivers * self.modes or not np.isfinite(noise).all():
            raise ValueError(f"noise must be a finite matrix with {self.drivers * self.modes} columns in noise_order")
        return times, noise


def _call(value, variables):
    return value(variables) if callable(value) else value


def _component_values(value, count, label):
    if count == 1 and isinstance(value, (Expr, str, int, float)):
        return (value,)
    if not isinstance(value, (tuple, list)) or len(value) != count:
        raise ValueError(f"SDE {label} needs one expression per field ({count})")
    return tuple(value)


def _pointwise(value, label, axes, fields, coefficients):
    node = (_parse(value, axes, fields, coefficients=coefficients) if isinstance(value, (Expr, str))
            else expression(_number(value, f"SDE {label}")))
    node = expression(node)
    graph = EquationGraph(node)
    if (any(part.op in _ROW_OPERATORS or part.op == "normal" for part, _ in graph.nodes)
            or any(part.op == "coordinate" and not 0 <= part.value < len(axes) for part, _ in graph.nodes)
            or any(not 0 <= component < len(fields) or derivative for component, derivative in graph.fields)
            or set(graph.coefficients) - set(coefficients)):
        raise ValueError(f"SDE {label} must be pointwise in time, states and declared physical parameters")
    return node


def _diffusion_rows(value, dimensions, row_label):
    if dimensions == 1 and isinstance(value, (Expr, str, int, float)):
        return ((value,),)
    if (not isinstance(value, (list, tuple)) or len(value) != dimensions
            or any(not isinstance(row, (list, tuple)) or not row for row in value)
            or len({len(row) for row in value}) != 1):
        raise ValueError(f"SDE diffusion must be rectangular with one row per {row_label} "
                         "and one column per Wiener driver")
    return value


def _lower_sde(spec, axes, interval, fields, coefficients):
    spec = _mapping(spec, "sde")
    options = {"drift", "diffusion", "initial", "modes", "calculus", "noise_limit", "ito_correction", "moments"}
    _known_keys(spec, options, "sde")
    if {"drift", "diffusion", "initial"} - spec.keys():
        raise ValueError("sde requires drift, diffusion, and initial")
    modes = _positive_integer(spec.get("modes", 4), "SDE modes")
    limit = _number(spec.get("noise_limit", 4.), "SDE noise_limit")
    if limit <= 0.:
        raise ValueError("SDE noise_limit must be positive")
    calculus = spec.get("calculus", "ito")
    if calculus not in ("ito", "stratonovich"):
        raise ValueError("SDE calculus must be 'ito' or 'stratonovich'")
    if "ito_correction" in spec and calculus != "ito":
        raise ValueError("SDE ito_correction requires calculus='ito'")
    length = interval[1] - interval[0]
    if not math.isfinite(length) or not math.isfinite(math.pi / length * (modes - .5)):
        raise ValueError("the SDE time interval and Wiener frequencies must be finite")

    variables = MappingProxyType(_symbols(axes, fields, coefficients, False))

    def components(value, label):
        return tuple(_pointwise(x, label, axes, fields, coefficients)
                     for x in _component_values(_call(value, variables), len(fields), label))

    drift = components(spec["drift"], "drift")
    diffusion = _diffusion_rows(_call(spec["diffusion"], variables), len(fields), "field")
    diffusion = tuple(tuple(_pointwise(x, "diffusion", axes, fields, coefficients) for x in row) for row in diffusion)
    basis = _WienerBasis(axes[0], interval, len(diffusion[0]), modes, limit, calculus)
    if set(basis.names) & set((*axes, *fields, *coefficients)):
        raise ValueError("SDE noise coordinate names conflict with a declared coordinate, field or parameter")

    time = coordinate(0) - interval[0]
    scale = math.sqrt(2 / length)
    cosine = tuple(cos(omega * time) for omega in basis.frequencies)
    drivers = tuple(scale * sum(cosine[n] * coordinate(len(axes) + d * modes + n) for n in range(modes))
                    for d in range(basis.drivers))
    if calculus == "stratonovich":
        correction = (0.,) * len(fields)
    elif "ito_correction" in spec:
        correction = components(spec["ito_correction"], "ito_correction")
    else:
        # Smoothing Brownian paths uses the Stratonovich chain rule.
        # Subtract half of the diffusion Jacobian applied to each column.
        correction = []
        for row in diffusion:
            terms = []
            for d, value in enumerate(row):
                for k, other_row in enumerate(diffusion):
                    derivative = _differentiate(value, k, field_partial=True)
                    if derivative.op != "constant" or derivative.value != 0.:
                        terms.append(derivative * other_row[d])
            correction.append(.5 * sum(terms))
    equations = tuple(field(i).d(0) - drift[i] + correction[i]
                      - sum(value * driver for value, driver in zip(row, drivers))
                      for i, row in enumerate(diffusion))
    initial = _component_values(spec["initial"], len(fields), "initial")
    constraints = {name: {"lift": value, "factor": time} for name, value in zip(fields, initial)}
    return basis, equations, constraints


def _moment_vector(values, label, length=None):
    if isinstance(values, np.ndarray) and values.ndim == 1:
        values = values.tolist()
    if not isinstance(values, (list, tuple)) or not values or (length is not None and len(values) != length):
        raise ValueError(f"{label} needs a nonempty numeric vector"
                         if length is None else f"{label} needs {length} values")
    return np.array([_number(value, label) for value in values])


def _normal_noise_rule(dimensions, order):
    order = _positive_integer(order, "SDE quadrature_order", minimum=2)
    if order > 100:
        raise ValueError("SDE quadrature_order must be at most 100 for an automatic Gaussian rule")
    if order**dimensions > 4096:
        raise ValueError("SDE Gaussian quadrature exceeds 4096 nodes. Supply an explicit noise rule or lower the order.")
    nodes, weights = np.polynomial.hermite_e.hermegauss(order)
    indices = np.indices((order,) * dimensions).reshape(dimensions, -1).T
    return nodes[indices], normalized_weights(np.prod(weights[indices], axis=1))


def _moment_conditions(observations, basis, parameters, fields):
    if not isinstance(observations, (list, tuple)):
        raise ValueError("SDE moments must be an array of observations")
    result = []
    for index, raw in enumerate(observations, start=1):
        label = f"SDE moment observation {index}"
        item = _mapping(raw, label)
        _known_keys(item, {"name", "field", "times", "mean", "variance", "mean_weight", "variance_weight",
                           "parameters", "quadrature_order", "noise_rule"}, label)
        component = item.get("field", fields[0] if len(fields) == 1 else None)
        if component not in fields:
            raise ValueError(f"{label} must select a declared field")
        times = _moment_vector(item.get("times"), f"{label} times")
        if np.any((times < basis.interval[0]) | (times > basis.interval[1])):
            raise ValueError(f"{label} times lie outside the SDE time interval")
        specified = _mapping(item.get("parameters", {}), f"{label} parameters")
        if specified.keys() != parameters.keys():
            raise ValueError(f"{label} requires values for physical parameters {tuple(parameters)}")
        physical = [_number(specified[name], f"{label} parameter {name}") for name in parameters]
        if any(not lo <= value <= hi for value, (lo, hi) in zip(physical, parameters.values())):
            raise ValueError(f"{label} parameters lie outside their bounds")
        if not item.keys() & {"mean", "variance"}:
            raise ValueError(f"{label} needs mean or variance observations")
        if "noise_rule" in item:
            if "quadrature_order" in item:
                raise ValueError(f"{label} needs a noise_rule or quadrature_order")
            rule = _mapping(item["noise_rule"], f"{label} noise_rule")
            _known_keys(rule, {"points", "weights"}, f"{label} noise_rule")
            noise = _cloud(rule.get("points"), basis.names, f"{label} noise_rule points")
            weights = normalized_weights(_moment_vector(rule.get("weights"), f"{label} noise_rule weights", len(noise)))
        else:
            noise, weights = _normal_noise_rule(len(basis.names), item.get("quadrature_order", 5))
        if np.any(np.abs(noise) > basis.limit):
            raise ValueError(f"{label} noise nodes exceed noise_limit. Increase noise_limit or choose another noise rule.")

        size = len(times) * len(noise)
        points = np.empty((size, 1 + len(physical) + len(basis.names)))
        points[:, 0] = np.repeat(times, len(noise))
        points[:, 1:1+len(physical)] = physical
        points[:, 1+len(physical):] = np.tile(noise, (len(times), 1))
        rule_weights = np.broadcast_to(weights, (len(times), len(noise)))
        value = field(fields.index(component))
        residuals = []
        for kind in ("mean", "variance"):
            weight_key = f"{kind}_weight"
            if kind not in item:
                if weight_key in item:
                    raise ValueError(f"{label} {weight_key} requires {kind} observations")
                continue
            known = _moment_vector(item[kind], f"{label} {kind}", len(times))
            weight = _number(item.get(weight_key, 10.), f"{label} {weight_key}")
            if weight <= 0:
                raise ValueError(f"{label} {weight_key} must be positive")
            if kind == "mean":
                integrand = value
            else:
                if np.any(known < 0):
                    raise ValueError(f"{label} variance must be nonnegative")
                if np.any(known > 0) and len(np.unique(noise[weights > 0], axis=0)) < 2:
                    raise ValueError(f"{label} positive variance needs at least two distinct nodes with positive weight")
                # Center each population before squaring to avoid subtracting large moments.
                mean = Expr("repeat_rows", (quadrature(value, rule_weights),), len(noise))
                integrand = (value - mean)**2
            residuals.append(math.sqrt(weight) * quadrature(integrand - np.repeat(known, len(noise)), rule_weights))
        result.append(Condition.at_points(points, tuple(residuals), weight=1., name=item.get("name", f"moment_{index}")))
    return tuple(result)


class SDESolver(Solver):
    """An SDE formulation with the normal Solver fitting and checkpoint methods."""

    def __init__(self, problem: Problem | Mapping):
        self.problem = problem if isinstance(problem, Problem) else Problem.from_dict(problem)
        if self.problem.sde is None:
            raise ValueError("SDESolver needs a stochastic problem description")

    @property
    def noise_order(self) -> tuple[str, ...]:
        """Input columns for the independent standard normal Wiener coefficients."""
        return self.problem.sde.names

    def sample_noise(self, paths: int, *, seed: int | None = None) -> np.ndarray:
        """Draw independent standard normal modes for an ensemble of paths."""
        return np.random.default_rng(seed).standard_normal((_positive_integer(paths, "paths"), len(self.noise_order)))

    def brownian_paths(self, times: ArrayLike, noise: ArrayLike) -> np.ndarray:
        """Evaluate the finite Wiener drivers, in path, time and driver order."""
        basis = self.problem.sde
        times, noise = basis.inputs(times, noise)
        start, stop = basis.interval
        omega = np.asarray(basis.frequencies)
        waves = math.sqrt(2 / (stop - start)) * np.sin((times[:, None] - start) * omega) / omega
        return np.einsum("tm,pcm->ptc", waves, noise.reshape(-1, basis.drivers, basis.modes))

    def predict_paths(self, fit: Solution | RepeatResult | MLP | DeepONet, times: ArrayLike,
                      noise: ArrayLike, *, parameters: Mapping[str, float] | None = None) -> np.ndarray:
        """Return field predictions in path, time and field order, with an optional leading repeat axis."""
        layout = fit.runs[0].report if isinstance(fit, RepeatResult) else (
            fit.report if isinstance(fit, Solution) else None)
        if layout is not None and tuple(layout["coordinate_order"]) != self.problem.coordinates:
            raise ValueError("the fit has a different input coordinate order from this SDE")
        times, noise = self.problem.sde.inputs(times, noise)
        names = self.problem.parameters[:-len(self.noise_order)]
        given = {} if parameters is None else _mapping(parameters, "SDE prediction parameters")
        if set(given) != set(names):
            raise ValueError(f"SDE path prediction requires values for physical parameters {names}")
        values = [_number(given[name], name) for name in names]
        points = np.empty((len(noise), len(times), len(self.problem.coordinates)))
        points[:, :, 0] = times
        points[:, :, 1:1 + len(values)] = values
        points[:, :, 1 + len(values):] = noise[:, None, :]
        result = fit.predict(points.reshape(-1, points.shape[-1]))
        return result.reshape(*result.shape[:-2], len(noise), len(times), result.shape[-1])

    def moments(self, fit: Solution | RepeatResult | MLP | DeepONet, times: ArrayLike,
                noise: ArrayLike | None = None, *, weights: ArrayLike | None = None,
                quadrature_order: int | None = None,
                parameters: Mapping[str, float] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return Gaussian quadrature moments or moments over the supplied noise rule."""
        if noise is None:
            if weights is not None:
                raise ValueError("SDE moment weights need explicit noise points")
            noise, weights = _normal_noise_rule(len(self.noise_order), 5 if quadrature_order is None else quadrature_order)
        elif quadrature_order is not None:
            raise ValueError("choose explicit noise points or a quadrature_order")
        predictions = self.predict_paths(fit, times, noise, parameters=parameters)
        if weights is None:
            return predictions.mean(axis=-3), predictions.var(axis=-3)
        weights = normalized_weights(_moment_vector(weights, "SDE moment weights", predictions.shape[-3]))
        mean = np.einsum("n,...ntf->...tf", weights, predictions)
        delta = predictions - np.expand_dims(mean, axis=-3)
        return mean, np.einsum("n,...ntf->...tf", weights, delta**2)


def sde_solver(time_bounds: Sequence[float], drift: _Vector | Callable[[Mapping[str, Expr]], _Vector],
               diffusion: _Diffusion | Callable[[Mapping[str, Expr]], _Diffusion], *, initial: _Vector, modes: int = 4,
               calculus: str = "ito", noise_limit: float = 4., time: str = "t",
               ito_correction: _Vector | Callable[[Mapping[str, Expr]], _Vector] | None = None,
               moments: Sequence[Mapping[str, object]] = (),
               **components) -> SDESolver:
    """Build one neural solution family over time and finite Brownian drivers."""
    spec = {"drift": drift, "diffusion": diffusion, "initial": initial, "modes": modes,
            "calculus": calculus, "noise_limit": noise_limit, "moments": moments}
    if ito_correction is not None:
        spec["ito_correction"] = ito_correction
    return SDESolver({"coordinates": {time: time_bounds}, "sde": spec, **components})
