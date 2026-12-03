"""Analytic output transforms for exact boundary and initial conditions."""

from dataclasses import dataclass
from numbers import Integral, Real
import math

from .expression import EquationGraph, Expr, expression
from .jets import JetPlan, derivative_products


_FIXED_OPERATIONS = frozenset({"constant", "coordinate", "add", "sub", "mul", "div", "pow", "neg",
                               "sin", "cos", "exp", "log", "tanh"})


def fixed_graph(expr, dimensions):
    graph = EquationGraph(expr)
    for node, _ in graph.nodes:
        if node.op not in _FIXED_OPERATIONS:
            raise ValueError("hard constraints require analytic expressions of coordinates only")
        if node.op == "coordinate" and (not isinstance(node.value, Integral) or not 0 <= node.value < dimensions):
            raise ValueError(f"hard constraint coordinate {node.value!r} is out of range")
        if node.op in ("constant", "pow") and (not isinstance(node.value, Real) or not math.isfinite(node.value)):
            raise ValueError("hard constraint constants and powers must be finite scalars")
    return graph


def _encode(expr, dimensions):
    graph = fixed_graph(expr, dimensions)
    return [
        [node.op, list(args),
         int(node.value) if node.op == "coordinate" else float(node.value) if node.value is not None else None]
        for node, args in graph.nodes
    ]


def _decode(items):
    if not isinstance(items, list) or not items:
        raise ValueError("checkpoint is missing a coordinate expression")
    constructed = []
    arity = {"constant": 0, "coordinate": 0, "neg": 1, "pow": 1, "sin": 1, "cos": 1,
             "exp": 1, "log": 1, "tanh": 1, "add": 2, "sub": 2, "mul": 2, "div": 2}
    for op, args, value in items:
        if (op not in arity or len(args) != arity[op] or
                any(type(i) is not int or not 0 <= i < len(constructed) for i in args)):
            raise ValueError("invalid checkpoint coordinate expression")
        constructed.append(Expr(op, tuple(constructed[i] for i in args), value))
    return constructed[-1]


def _fixed_derivatives(expr, points, plan, backend):
    coordinate_plan = JetPlan.from_derivatives((), points.shape[1])
    values = []
    for key in plan.keys:
        graph = EquationGraph(expression(expr).d(*key))
        graph.bind(points, backend, coordinate_plan, 0, allow_fixed=True)
        values.append(graph.fixed[graph.root])
    return values


@dataclass(frozen=True)
class FeatureMap:
    """Map physical coordinates to analytic input features such as sine and cosine."""

    dimensions: int
    features: tuple[Expr, ...]

    def __post_init__(self):
        if type(self.dimensions) is not int or self.dimensions < 1 or not self.features:
            raise ValueError("a feature map needs a positive coordinate dimension and at least one feature")
        object.__setattr__(self, "features", tuple(self.features))
        for value in self.features:
            fixed_graph(value, self.dimensions)

    def stack(self, points, plan, backend):
        xp = backend.xp
        zero = xp.zeros_like(points[:, 0])
        values = [_fixed_derivatives(feature, points, plan, backend) for feature in self.features]
        return xp.stack([xp.stack([v + zero if v.ndim == 0 else v for v in row], axis=1)
                         for row in zip(*values)], axis=0)

    def to_spec(self):
        return {"dimensions": self.dimensions, "features": [_encode(item, self.dimensions) for item in self.features]}

    @classmethod
    def from_spec(cls, spec):
        try:
            return cls(spec["dimensions"], tuple(map(_decode, spec["features"])))
        except (TypeError, KeyError) as error:
            raise ValueError("invalid feature map checkpoint metadata") from error


@dataclass(frozen=True)
class HardConstraint:
    """Replace one raw output by lift + factor times that output."""

    component: int
    lift: Expr | float
    factor: Expr | float

    def to_spec(self, dimensions):
        return {"component": self.component, "lift": _encode(self.lift, dimensions),
                "factor": _encode(self.factor, dimensions)}

    @classmethod
    def from_spec(cls, spec):
        try:
            return cls(spec["component"], _decode(spec["lift"]), _decode(spec["factor"]))
        except (TypeError, KeyError) as error:
            raise ValueError("invalid hard constraint checkpoint metadata") from error


class BoundConstraints:
    def __init__(self, constraints, points, plan, backend, *, fields=None):
        self.xp = backend.xp
        self.constraints = {}
        positions = {key: i for i, key in enumerate(plan.keys)}
        self.rules = tuple(tuple((positions[a], positions[b], c) for a, b, c in derivative_products(key))
                           for key in plan.keys)

        for constraint in constraints:
            outputs = tuple(i for i, key in enumerate(plan.keys)
                            if fields is None or (constraint.component, key) in fields)
            if not outputs:
                continue
            lift = _fixed_derivatives(constraint.lift, points, plan, backend)
            factor = _fixed_derivatives(constraint.factor, points, plan, backend)
            backend.evaluate(lift, factor)
            self.constraints[constraint.component] = (lift, factor, outputs)

    def value_coefficients(self, width):
        """Expose the bound value-only coefficients as arrays for compiled prediction."""
        coefficients = []
        for component in range(width):
            lift, factor, outputs = self.constraints.get(component, (None, None, ()))
            coefficients.append((lift, factor) if 0 in outputs else None)
        return tuple(coefficients)

    def forward(self, jet):
        columns = []
        for component in range(jet.shape[-1]):
            fixed = self.constraints.get(component)
            value = jet[:, :, component]
            if fixed is not None:
                lift, factor, outputs = fixed
                value = self.xp.stack([l + sum(c * factor[a] * value[b] for a, b, c in rule)
                                       if k in outputs else value[k]
                                       for k, (l, rule) in enumerate(zip(lift, self.rules))])
            columns.append(value)
        return self.xp.stack(columns, axis=-1)

    def feature_tangent(self, features, component, slot):
        """Apply the homogeneous part of the output constraint to feature columns."""
        fixed = self.constraints.get(component)
        if fixed is None or slot not in fixed[2]:
            return features[slot]
        _, factor, _ = fixed
        return sum(c * factor[a][..., None] * features[b] for a, b, c in self.rules[slot])

    def pullback(self, adjoint):
        columns = []
        for component in range(adjoint.shape[-1]):
            fixed = self.constraints.get(component)
            value = adjoint[:, :, component]
            if fixed is not None:
                _, factor, outputs = fixed
                parts = [None] * len(self.rules)
                for k in outputs:
                    for a, b, coefficient in self.rules[k]:
                        contribution = coefficient * factor[a] * value[k]
                        parts[b] = contribution if parts[b] is None else parts[b] + contribution
                zero = self.xp.zeros_like(value[0]) if any(part is None for part in parts) else None
                value = self.xp.stack([zero if part is None else part for part in parts])
            columns.append(value)
        return self.xp.stack(columns, axis=-1)
