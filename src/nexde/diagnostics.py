"""Pointwise defects and stability estimates for one-dimensional differential operators."""

from collections.abc import Sequence
from dataclasses import dataclass
import math
from numbers import Real

import numpy as np
from numpy.typing import ArrayLike

from ._activation import scaled_affines
from .expression import EquationGraph, _ROW_OPERATORS, coordinate, expression, field
from .solver import MLP, residual_values


@dataclass(frozen=True)
class ErrorMap:
    """Residuals and their propagated Euclidean error envelope at the supplied points.

    A sampled envelope is an estimate only. Bounds assume the specified initial or
    boundary data, growth rate and derivative bounds hold, and neglect roundoff.
    """

    points: np.ndarray
    residuals: np.ndarray
    envelope: np.ndarray
    cell_maxima: np.ndarray
    method: str
    source: str
    growth: float | None

    @property
    def bound(self) -> np.ndarray | None:
        """Return the numerical bound, or None when only sampled values were used."""
        return None if self.source == "sampled" else self.envelope

    def to_dict(self) -> dict:
        return {"points": self.points.tolist(), "residuals": self.residuals.tolist(),
                "bound" if self.bound is not None else "estimate": self.envelope.tolist(),
                "cell_maxima": self.cell_maxima.tolist(), "method": self.method,
                "source": self.source, "growth": self.growth}


def _scalar(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} needs a finite real scalar")
    return float(value)


def _array(data, label):
    a = np.asarray(data)
    if a.dtype.kind not in "iuf" or not np.isfinite(a).all() or not a.size:
        raise ValueError(f"{label} must contain finite real numbers")
    return a.astype(float)


def _grid(points):
    x = _array(points, "points")
    if x.ndim == 2 and x.shape[1] == 1:
        x = x[:, 0]
    if x.ndim != 1 or x.size < 2 or not (np.diff(x) > 0).all():
        raise ValueError("supply at least two strictly increasing physical coordinates")
    return x


def _propagate(x, maxima, initial_error, growth):
    # Integrate the constant cell majorant against exp(growth * (t - s)).
    steps = np.diff(x)
    factors = np.exp(growth * steps)
    areas = steps if growth == 0 else np.expm1(growth * steps) / growth
    envelope = np.empty_like(x)
    envelope[0] = initial_error
    for i, (factor, increment) in enumerate(zip(factors, areas * maxima)):
        envelope[i + 1] = factor * envelope[i] + increment
    if not np.isfinite(envelope).all():
        raise FloatingPointError("nonfinite propagated error, check the growth rate and time span")
    return envelope


def residual_error_bound(points: ArrayLike, residuals: ArrayLike, *, growth: float,
                         initial_error: float = 0., residual_lipschitz: ArrayLike | None = None) -> ErrorMap:
    """Propagate normalized y' - f(t,y) defects along time or a characteristic.

    growth bounds the one-sided Lipschitz constant of f in Euclidean norm.
    residual_lipschitz bounds the residual vector's variation per unit time,
    globally or once per cell. Without it this computes a sampled estimate.
    """
    x = _grid(points)
    r = _array(residuals, "residuals")
    if r.ndim == 1:
        r = r[:, None]
    if r.ndim != 2 or len(r) != len(x):
        raise ValueError("residuals need one vector per point")
    growth = _scalar(growth, "growth")
    initial_error = _scalar(initial_error, "initial_error")
    if initial_error < 0:
        raise ValueError("initial_error cannot be negative")
    maxima, source = _cell_maxima(x, r, residual_lipschitz)
    values = _propagate(x, maxima, initial_error, growth)
    return ErrorMap(x, r, values, maxima, "gronwall", source, growth)


def _cell_maxima(x, residuals, lipschitz):
    norms = np.linalg.norm(residuals, axis=1)
    maxima = np.maximum(norms[:-1], norms[1:])
    if lipschitz is None:
        return maxima, "sampled"
    rates = _array(lipschitz, "residual_lipschitz")
    if (rates.ndim and rates.shape != maxima.shape) or np.any(rates < 0):
        raise ValueError("residual_lipschitz needs a nonnegative scalar or one value per cell")
    # Each interior point lies within half a cell of one of its two endpoints.
    return maxima + .5 * np.diff(x) * rates, "supplied-lipschitz"


def poisson_error_bound(axes: Sequence[ArrayLike], residuals: ArrayLike, *, boundary_error: float,
                        residual_lipschitz: float | None = None) -> ErrorMap:
    """Use the maximum principle on a Cartesian box for -Laplacian(u) = f.

    Supply one residual per grid point in indexing="ij" order, an upper bound
    on the error over the *whole* boundary, and optionally a global Euclidean
    Lipschitz bound for the residual. Return rows in flattened grid order.
    """
    grids = tuple(map(_grid, axes))
    values = _array(residuals, "residuals")
    if not grids or values.shape != tuple(map(len, grids)):
        raise ValueError("residuals must have one axis per grid dimension in ij order")
    boundary_error = _scalar(boundary_error, "boundary_error")
    if boundary_error < 0:
        raise ValueError("boundary_error cannot be negative")
    maximum = float(np.max(np.abs(values)))
    source = "sampled"
    if residual_lipschitz is not None:
        slope = _scalar(residual_lipschitz, "residual_lipschitz")
        if slope < 0:
            raise ValueError("residual_lipschitz cannot be negative")
        maximum += .5 * math.hypot(*(np.max(np.diff(x)) for x in grids)) * slope
        source = "supplied-lipschitz"
    points = np.stack(np.meshgrid(*grids, indexing="ij"), axis=-1).reshape(-1, len(grids))
    # Each axis gives a nonnegative barrier with -Laplacian equal to one.
    barrier = np.min([(column-x[0])*(x[-1]-column)*.5 for x, column in zip(grids, points.T)], axis=0)
    envelope = boundary_error + maximum * barrier
    if not np.isfinite(envelope).all():
        raise FloatingPointError("nonfinite Poisson error envelope")
    return ErrorMap(points, values.reshape(-1, 1), envelope, np.array([maximum]), "poisson-box", source, None)


def _poisson(x, maxima, left, right):
    # Integrals of the piecewise linear Dirichlet Green kernel at grid nodes.
    a, b = x[0], x[-1]
    mass = np.diff(x) * maxima
    mid = x[:-1] + .5 * np.diff(x)
    prefix = np.r_[0., np.cumsum((mid - a) * mass)]
    suffix = np.r_[np.cumsum(((b - mid) * mass)[::-1])[::-1], 0.]
    return ((b - x) * (left + prefix) + (x - a) * (right + suffix)) / (b - a)


def _operator(expr, size, order, parameters, coefficients):
    """Extract constant derivative and field coefficients. Reject unrecognized derivative terms."""
    leading = np.zeros(size)
    state = np.zeros(size)
    nonlinear = False

    def constant(node):
        if node.op == "constant" and isinstance(node.value, Real):
            return node.value
        if node.op == "coordinate" and node.value:
            return parameters[node.value - 1]
        if node.op == "coefficient":
            return coefficients[node.value]
        return None

    def visit(node, factor):
        nonlocal nonlinear
        if node.op == "field":
            component, axes = node.value
            if not axes:
                state[component] += factor
            elif axes == (0,) * order:
                leading[component] += factor
            else:
                raise ValueError("error bound requires a first-order system or scalar Dirichlet Poisson equation")
            return
        args = node.args
        if node.op in ("add", "sub"):
            visit(args[0], factor)
            visit(args[1], factor if node.op == "add" else -factor)
            return
        if node.op == "neg":
            return visit(args[0], -factor)
        if node.op == "mul":
            for i in (0, 1):
                scale = constant(args[i])
                if scale is not None:
                    return visit(args[1-i], scale * factor)
        if node.op == "div" and constant(args[1]):
            return visit(args[0], factor / constant(args[1]))
        for part, _ in EquationGraph(node).nodes:
            if part.op == "field":
                if part.value[1]:
                    raise ValueError("a derivative must enter the residual linearly with constant coefficient")
                nonlinear = True

    visit(expr, 1.)
    return leading, state, nonlinear


def _majorant(expr, coords, coeffs, jets):
    """Absolute upper bounds by the triangle and product inequalities, one per cell."""
    values = []
    for node, args in EquationGraph(expr).nodes:
        op = node.op
        a = values[args[0]] if args else None
        if op == "field":
            index, axes = node.value
            result = jets[len(axes)][:, index]
        elif op == "constant":
            result = abs(node.value)
        elif op == "coefficient":
            result = abs(coeffs[node.value])
        elif op == "coordinate":
            result = coords[:, node.value]
        elif op in ("add", "sub"):
            result = a + values[args[1]]
        elif op == "neg":
            result = a
        elif op == "mul":
            result = a * values[args[1]]
        elif op == "div" and node.args[1].op == "constant" and node.args[1].value:
            result = a / abs(node.args[1].value)
        elif op == "pow" and node.value >= 0 and float(node.value).is_integer():
            result = a ** node.value
        elif op in ("sin", "cos", "tanh"):
            result = 1.
        elif op == "exp":
            result = np.exp(a)
        else:
            raise ValueError(f"no automatic derivative envelope for {op!r}. Supply residual_lipschitz")
        values.append(result)
    return np.broadcast_to(values[-1], len(coords))


def _variation(model, points, equations, order):
    """Majorize the derivative of each residual, including input features and hard lifts."""
    if type(model) is not MLP:
        raise ValueError("automatic derivative bounds need a dense MLP. Supply residual_lipschitz")
    coords = np.maximum(np.abs(points[:-1]), np.abs(points[1:]))
    coefficients = model.coefficients
    features = (model.feature_map.features if model.feature_map else
                tuple(coordinate(i) for i in range(model.input_dimensions)))
    orders = range(order + 2)
    jets = [np.column_stack([_majorant(f.d(*([0]*k)), coords, coefficients, ()) for f in features])
            for k in orders]
    params = scaled_affines(tuple(p.astype(float) for p in model.host_parameters()), model.adaptive_activation)
    for i, activation in enumerate((*model.activations, "identity")):
        weight, bias = params[2*i:2*i+2]
        jets = [v @ np.abs(weight) for v in jets]
        jets[0] += np.abs(bias)
        if activation == "identity":
            continue
        if activation not in ("tanh", "sin", "sigmoid"):
            raise ValueError(f"no automatic envelope for {activation!r}. Supply residual_lipschitz")
        jets[0] = np.ones_like(jets[0])
        # Global absolute derivative bounds 1, 2, 6 suffice for all three activations.
        if order == 2:
            jets[3] += 6*jets[1]*jets[2] + 6*jets[1]**3
        jets[2] += 2*jets[1]**2
    for constraint in model.hard_constraints:
        j = constraint.component
        transformed = expression(constraint.lift) + expression(constraint.factor)*field(j)
        for k in reversed(orders):
            jets[k][:, j] = _majorant(transformed.d(*([0]*k)), coords, coefficients, jets)
    return np.column_stack([_majorant(eq.d(0), coords, coefficients, jets) for eq in equations])


def _equations(fit):
    if fit.trainer is None or not fit.report["validation"]["interior_rms"]:
        raise ValueError("a residual map requires pointwise interior equations")
    equations = fit.trainer.terms[0].residual
    for eq in equations:
        if any(node.op in _ROW_OPERATORS or (node.op == "constant" and np.ndim(node.value))
               for node, _ in EquationGraph(eq).nodes):
            raise ValueError("a residual map cannot relocate row-coupled equations or fixed data arrays")
    return equations


def _residual_map(fit, points, bind):
    equations = _equations(fit)
    rows = fit.bind(**bind)._points(points) if bind else points
    values = np.column_stack(residual_values(fit.model, rows, equations))
    if len(values) != len(rows) or not np.isfinite(values).all():
        raise ValueError("expected finite pointwise residuals at every row")
    return values


def _error_bound(fit, points, initial, boundary, bind, growth, residual_lipschitz, sampled):
    x = _grid(points)
    names = fit.report.get("parameter_order", ())
    n = len(fit.report["fields"])
    if len(fit.report["coordinate_order"]) != 1 + len(names) or set(names) != set(bind or {}):
        raise ValueError("use one physical coordinate and bind every bundle parameter")
    if (initial is None) == (boundary is None):
        raise ValueError("supply either initial values or two Dirichlet boundary values")
    if type(sampled) is not bool or (sampled and residual_lipschitz is not None):
        raise ValueError("sampled must be boolean and cannot be combined with residual_lipschitz")
    order = 1 if initial is not None else 2
    if order == 2 and (n != 1 or growth is not None):
        raise ValueError("Dirichlet error bounds require scalar Poisson without a growth parameter")
    rows = fit.bind(**bind)._points(x[:, None]) if bind else x[:, None]
    equations = _equations(fit)
    if len(equations) != n:
        raise ValueError("error bounds require one equation per field")
    operators = [_operator(eq, n, order, rows[0, 1:], fit.model.coefficients) for eq in equations]
    leading, state, nonlinear = map(np.asarray, zip(*operators))
    if np.linalg.matrix_rank(leading) != n:
        raise ValueError("the leading derivative matrix must be invertible")
    if order == 2 and (state.any() or nonlinear.any()):
        raise ValueError("Poisson requires a forcing independent of the field")
    if order == 1:
        if nonlinear.any() and growth is None:
            raise ValueError("nonlinear or variable coefficients require a valid one-sided growth bound")
        if not nonlinear.any():
            dynamics = np.linalg.solve(leading, -state)
            mu = float(np.linalg.eigvalsh((dynamics + dynamics.T) / 2)[-1])
            if growth is None:
                growth = mu
            elif _scalar(growth, "growth") < mu:
                raise ValueError("growth is smaller than the logarithmic norm of the dynamics")
        growth = _scalar(growth, "growth")
    raw = _residual_map(fit, x[:, None], bind)
    r = np.linalg.solve(leading, raw.T).T
    automatic = residual_lipschitz is None and not sampled
    if automatic:
        variation = _variation(fit.model, rows, equations, order)
        inverse = np.linalg.solve(leading, np.eye(n))
        residual_lipschitz = np.linalg.norm(variation @ np.abs(inverse.T), axis=1)
    maxima, source = _cell_maxima(x, r, residual_lipschitz)
    ends = fit.model.predict(rows[[0, -1]]).astype(float)
    if order == 1:
        data = np.atleast_1d(_array(initial, "initial"))
        if data.shape != (n,):
            raise ValueError("initial needs one value per field in field order")
        envelope = _propagate(x, maxima, np.linalg.norm(ends[0] - data), growth)
        method = "gronwall"
    else:
        data = _array(boundary, "boundary")
        if data.shape != (2,):
            raise ValueError("boundary needs the two endpoint values")
        envelope = _poisson(x, maxima, *np.abs(ends[:, 0] - data))
        method = "poisson-green"
    if not np.isfinite(envelope).all():
        raise FloatingPointError("nonfinite error envelope")
    return ErrorMap(x, r, envelope, maxima, method, "analytic-derivative" if automatic else source, growth)
