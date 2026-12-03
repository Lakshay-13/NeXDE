"""Frozen mathematical workloads for the expanded paired benchmark."""

from dataclasses import dataclass
import math

import numpy as np

from cases import CASES, workload
from pinnfit import HardConstraint, Term, caputo, coefficient, coordinate, field, sin


@dataclass(frozen=True)
class MatchedCase:
    terms: tuple[Term, ...]
    widths: tuple[int, ...]
    weights: tuple[np.ndarray, ...]
    coefficients: dict[str, float]
    hard_constraints: tuple[HardConstraint, ...]
    validation: np.ndarray
    reference: np.ndarray
    coefficient_reference: dict[str, float]
    external: object = None


def _weights(widths, rng, dtype):
    result = []
    for left, right in zip(widths, widths[1:]):
        extent = math.sqrt(6/(left+right))
        result.extend((rng.uniform(-extent, extent, (left, right)).astype(dtype), np.zeros(right, dtype)))
    return tuple(result)


def make_case(spec, seed, device):
    name, size = spec["template"], spec["points"]
    if name in CASES:
        base = workload(name, seed, size=size, device=device)
        return MatchedCase(base.terms, base.widths, base.parameters, {}, (), base.validation,
                           base.expected, {}, base)

    dtype = np.float64 if device == "cpu" else np.float32
    width = 32 if device == "cpu" else 48
    rng = np.random.default_rng(seed)
    x = coordinate(0)
    u, v = field(), field(1)
    points = rng.uniform(.005, .995, (size, 1)).astype(dtype)
    independent = np.linspace(0, 1, 321)[:, None]
    constraints, variables, known = (), {}, {}
    widths = (1, width, width, 1)
    if name == "inverse":
        known = {"kappa": 2.}
        variables = {"kappa": 1.25}
        evaluation = np.sin(np.pi*independent)
        measurements = rng.uniform(.025, .975, (64, 1)).astype(dtype)
        residual = coefficient("kappa") * u.d(0, 0) / math.pi**2 + 2*sin(math.pi*x)
        terms = (Term(points, residual),
                 Term(np.array([[0.], [1.]], dtype=dtype), u, 10., "boundary"),
                 Term(measurements, u-np.sin(np.pi*measurements), 10., "observations"))
    elif name == "system":
        widths = (1, width, width, 2)
        evaluation = np.exp(-independent) * np.column_stack((np.cos(independent), -np.sin(independent)))
        terms = (Term(points, (u.d(0)+u-v, v.d(0)+u+v)),
                 Term(np.array([[0.]], dtype=dtype), (u-1, v), 10., "initial"))
    elif name == "beam":
        constraints = (HardConstraint(0, 0., x*x*(1-x)*(1-x)),)
        evaluation = independent**2 * (1-independent)**2
        terms = (Term(points, u.d(0, 0, 0, 0) / 24 - 1),)
    elif name == "caputo":
        constraints = (HardConstraint(0, 0., x*x),)
        grid = caputo(points, axis=0, order=.5, lower=0, nodes=8)
        evaluation = independent**2
        terms = (Term(grid.points.astype(dtype), grid.integral(u) - 2/math.gamma(2.5)*grid.local(x)**1.5),)
    else:
        raise ValueError(f"unknown frozen workload {name!r}")
    weights = _weights(widths, np.random.default_rng(seed+70001), dtype)
    return MatchedCase(terms, widths, weights, variables, constraints, independent.astype(dtype),
                       evaluation, known)
