"""Collocation stencils for integral and fractional residuals."""

from collections.abc import Callable
from dataclasses import dataclass, field as dataclass_field, replace
import math
from numbers import Real

import numpy as np
from numpy.polynomial.legendre import leggauss

from .expression import EquationGraph, Expr, expression, operation, quadrature, select
from .geometry import Geometry


@dataclass(frozen=True)
class _FractionalStencil:
    order: Expr
    covered: np.ndarray
    angular: np.ndarray
    table: Callable
    multiplier: Expr
    mass: Expr | None

    def tag(self, result, values, grid):
        if (values.op == "field" and grid.multiplier is self.multiplier and grid.mass is self.mass
                and grid.count == len(self.covered) and len(grid.points) == grid.count + self.covered.size
                and grid.weights.shape == (grid.count, self.covered.shape[1] * self.covered.shape[2])
                and np.array_equal(grid.weights.reshape(self.covered.shape), self.covered * self.angular[:, None])):
            return replace(result, _fractional_stencil=(self, values.value))
        return result


@dataclass(frozen=True)
class QuadratureGrid:
    """Local collocation rows followed by one block of quadrature rows per point."""

    points: np.ndarray
    weights: np.ndarray
    count: int
    derivative: tuple[int, ...] = ()
    multiplier: Expr | None = None
    mass: Expr | None = None
    _fractional_stencil: _FractionalStencil | None = dataclass_field(default=None, repr=False)

    def local(self, value: Expr) -> Expr:
        """Read an expression at the original collocation points."""
        return select(value, 0, self.count)

    def integral(self, value: Expr) -> Expr:
        """Evaluate the discretized operator at the original collocation points."""
        values = expression(value).d(*self.derivative)
        if self.mass is None:
            weighted = self.multiplier * values if self.multiplier is not None else values
            result = quadrature(select(weighted, self.count, len(self.points)), self.weights)
        else:
            samples = select(values, self.count, len(self.points))
            local = self.local(values)
            samples = samples - Expr("repeat_rows", (local,), self.weights.shape[1])
            if self.multiplier is not None:
                samples = select(self.multiplier, self.count, len(self.points)) * samples
            result = quadrature(samples, self.weights) + self.mass * local
        if self._fractional_stencil is not None:
            result = self._fractional_stencil.tag(result, values, self)
        return result


def _points(points):
    cloud = np.asarray(points, dtype=float)
    if cloud.ndim != 2 or not all(cloud.shape) or not np.isfinite(cloud).all():
        raise ValueError("quadrature needs a nonempty finite point array")
    return cloud


def _interval(points, axis, lower, nodes):
    cloud = _points(points)
    if type(axis) is not int or not 0 <= axis < cloud.shape[1]:
        raise ValueError("quadrature axis is outside the point array")
    if not math.isfinite(lower) or np.any(cloud[:, axis] < lower):
        raise ValueError("quadrature points must lie at or above the finite lower limit")
    if type(nodes) is not int or nodes < 1:
        raise ValueError("quadrature needs a positive integer number of nodes")
    x, w = leggauss(nodes)
    return cloud, (x + 1) / 2, w / 2, cloud[:, axis] - lower


def _grid(cloud, queries, weights, derivative=(), multiplier=None, mass=None):
    if not np.isfinite(weights).all():
        raise ValueError("quadrature produced nonfinite weights")
    return QuadratureGrid(np.concatenate((cloud, queries.reshape(-1, cloud.shape[1]))),
                          weights, len(cloud), derivative, multiplier, mass)


def volterra(points, *, axis: int, lower: float, nodes: int = 16,
             kernel: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None) -> QuadratureGrid:
    """Build Gauss–Legendre weights for the integral from lower to a point's coordinate."""
    cloud, x, w, distance = _interval(points, axis, lower, nodes)
    queries = np.repeat(cloud[:, None, :], nodes, axis=1)
    queries[:, :, axis] = lower + distance[:, None] * x
    weights = distance[:, None] * w
    if kernel is not None:
        values = np.broadcast_to(kernel(cloud[:, None, :], queries), weights.shape)
        weights = weights * values
    return _grid(cloud, queries, weights)


def caputo(points, *, axis: int, order: float, lower: float, nodes: int = 20) -> QuadratureGrid:
    """Build a left-sided Caputo derivative for fixed, noninteger order in (0, 2)."""
    if not 0 < order < 2 or order == 1:
        raise ValueError("Caputo order must be strictly between 0 and 2 and noninteger")
    cloud, x, w, distance = _interval(points, axis, lower, nodes)
    degree = math.ceil(order)
    power = degree - order
    queries = np.repeat(cloud[:, None, :], nodes, axis=1)
    # Substitute (t-s)/(t-lower) = r**(1/(degree-order)) to remove the endpoint singularity.
    queries[:, :, axis] = cloud[:, axis, None] - distance[:, None] * x ** (1 / power)
    weights = distance[:, None]**power * w / math.gamma(1 + power)
    return _grid(cloud, queries, weights, (axis,) * degree)


def _sphere_rule(dimensions, directions):
    if dimensions == 1:
        return np.array([[-1.], [1.]]), np.ones(2)
    angle = np.arange(directions) * (2*np.pi/directions)
    pairs = np.stack((np.cos(angle), np.sin(angle)), axis=1)
    if dimensions == 2:
        return pairs, np.full(directions, 2*np.pi/directions)
    z, w = leggauss(max(2, directions//2))
    xy = pairs[None, :, :] * np.sqrt(1 - z*z)[:, None, None]
    sphere = np.concatenate((xy, np.broadcast_to(z[:, None, None], (*xy.shape[:2], 1))), axis=2)
    return sphere.reshape(-1, 3), np.repeat(w * (2*np.pi/directions), directions)


def _variable_order(order, count, directions, resolution, step, dimensions, *, centered=False):
    graph = EquationGraph(order)
    allowed = {"constant", "coefficient", "add", "sub", "mul", "div", "neg", "pow", "cos", "sin",
               "exp", "log", "tanh"}
    if (not graph.coefficients or any(node.op not in allowed or
            node.op == "constant" and not isinstance(node.value, Real) for node, _ in graph.nodes)):
        raise ValueError("trainable fractional order must be a scalar expression of trainable coefficients")

    if dimensions == 2:
        nodes, weights = leggauss(20)
        nodes = (nodes + 1) / 2
        # The ratio to the 1D normalization is 1 / integral(sin(theta)**alpha, 0, pi).
        # On the half interval, theta = (pi/2) * nodes**4 smooths the endpoint.
        log_sine = np.log(np.sin((math.pi/2) * nodes**4))
        angular_weights = 2 * math.pi * weights * nodes**3
    log_step = math.log(step)

    def table(xp, alpha, derivative, stable):
        settings = {"device": alpha.device} if xp.__name__ == "torch" else {}
        k = xp.arange(1, resolution, dtype=alpha.dtype, **settings)
        leading = xp.ones_like(alpha.reshape(1))
        ratio = (k - 1 - alpha)/k if stable else 1 - (alpha+1)/k
        g = xp.concatenate((leading, xp.cumprod(ratio, 0)))
        angle = alpha * (math.pi/2)
        cosine = xp.cos(angle)
        scale = xp.exp(-alpha * log_step) / (2 * cosine)
        if derivative:
            log_slope = (math.pi/2)*xp.sin(angle)/cosine - log_step
        if dimensions == 2:
            array = getattr(xp, "asarray", None) or xp.array
            logs = array(log_sine, dtype=alpha.dtype, **settings)
            weights = array(angular_weights, dtype=alpha.dtype, **settings)
            mass = weights * xp.exp(alpha * logs)
            integral = xp.sum(mass)
            scale = scale / integral
            if derivative:
                log_slope = log_slope - xp.sum(mass * logs) / integral
        elif dimensions == 3:
            scale = scale * (1 + alpha) / (2 * math.pi)
            if derivative:
                log_slope = log_slope + 1 / (1 + alpha)
        # The derivative is taken with respect to the same scalar order at every row.
        valid = (alpha > 1) & (alpha < 2)
        invalid = xp.full_like(g, float("nan"))
        weights = xp.where(valid, scale*g, invalid)
        if not derivative:
            return weights, None
        chain = xp.concatenate((xp.zeros_like(leading), xp.cumsum(-1/(k-1-alpha), 0)))
        return weights, xp.where(valid, scale * (g * (log_slope + chain)), invalid)

    def stencil(xp, values, derivative):
        weights = table(xp, values[0], derivative, centered)[int(derivative)]
        rows = xp.broadcast_to(weights, (count, directions, resolution)).reshape(-1)
        return xp.concatenate((xp.zeros_like(values[:count]), rows))

    def value(xp, alpha):
        return stencil(xp, alpha, False)

    def partial(xp, index, args, result):
        return stencil(xp, args[0], True)

    name = f"fractional-order-{resolution}-{step:.17g}"
    if dimensions != 1:
        name += f"-{dimensions}d"
    if centered:
        name += "-centered"
    return operation(name, value, partial, order), lambda xp, alpha, derivative: table(xp, alpha, derivative, True)


def fractional_laplacian(points, geometry: Geometry, *, order: float | Expr, spatial_axes=None,
                         resolution: int = 64, directions: int = 12, reduction="direct") -> QuadratureGrid:
    """Build a zero-exterior Grünwald stencil in 1–3 dimensions with fixed or trainable order."""
    variable = isinstance(order, Expr)
    if reduction not in ("direct", "centered"):
        raise ValueError("fractional reduction must be direct or centered")
    if not variable and not 1 < order < 2:
        raise ValueError("fractional Laplacian order must be strictly between 1 and 2")
    if type(resolution) is not int or resolution < 4 or type(directions) is not int or directions < 4:
        raise ValueError("fractional Laplacian resolution and directions must be integers at least four")
    cloud = _points(points)
    axes = tuple(range(cloud.shape[1])) if spatial_axes is None else tuple(spatial_axes)
    dimensions = len(axes)
    if (dimensions not in (1, 2, 3) or len(set(axes)) != dimensions
            or any(type(axis) is not int or not 0 <= axis < cloud.shape[1] for axis in axes)):
        raise ValueError("fractional Laplacian needs one to three distinct spatial columns")
    spatial = cloud[:, axes]
    if geometry.bounds.shape != (dimensions, 2) or not geometry.contains(spatial).all():
        raise ValueError("fractional Laplacian points must lie inside the supplied spatial geometry")
    unit, angular = _sphere_rule(dimensions, directions)
    step = np.linalg.norm(np.ptp(geometry.bounds, axis=1)) / (resolution - 2)
    k = np.arange(resolution)
    offsets = (1 - k[None, :, None]) * step * unit[:, None, :]
    shifted = spatial[:, None, None, :] + offsets
    covered = geometry.contains(shifted.reshape(-1, dimensions)).reshape(shifted.shape[:-1])
    coordinates = np.where(covered[..., None], shifted, spatial[:, None, None, :])
    queries = np.broadcast_to(cloud[:, None, None, :], (*covered.shape, cloud.shape[1])).copy()
    queries[..., list(axes)] = coordinates
    count, stop = len(cloud), len(cloud) + covered.size
    if variable:
        multiplier, table = _variable_order(order, count, len(unit), resolution, step, dimensions,
                                            centered=reduction == "centered")
        mass = None
        if reduction == "centered":
            # The partial sum of the Grünwald weights equals g_N * (alpha-N)/alpha.
            # Subtract omitted exterior weights from that sum without cancelling g0 and g1.
            tail = np.zeros(covered.shape)
            tail[..., -1] = angular
            all_weights = select(multiplier, count, stop)
            alpha = select(order, 0, count)
            exterior = ((~covered) * angular[None, :, None]).reshape(count, -1)
            mass = quadrature(all_weights, tail.reshape(count, -1)) * (alpha - resolution + 1) / alpha
            mass = mass - quadrature(all_weights, exterior)
        grid = _grid(cloud, queries, (covered * angular[None, :, None]).reshape(count, -1),
                     multiplier=multiplier, mass=mass)
        return replace(grid, _fractional_stencil=_FractionalStencil(order, covered, angular, table, multiplier, mass))
    normalization = (math.gamma((1 - order) / 2) * math.gamma((dimensions + order) / 2)
                     / (2 * np.pi ** ((dimensions + 1) / 2)))
    coefficients = np.cumprod(np.r_[1., 1 - (order + 1) / k[1:]])
    weights = normalization * step**(-order) * angular[:, None] * coefficients
    weights = (covered * weights).reshape(count, -1)
    mass = None
    if reduction == "centered":
        mass = select(np.pad(weights.sum(axis=1), (0, covered.size)), 0, count)
    return _grid(cloud, queries, weights, mass=mass)
