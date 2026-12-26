"""A human- and machine-readable problem description and one-call solver."""

import ast
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
import json
import keyword
import math
from importlib.resources import files
from pathlib import Path
from time import perf_counter
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from ._activation import (ActivationSpec, AdaptiveActivation, activation_name, activation_schedule,
                          adaptive_activation_mode, stage_activations)
from .adaptive_quadrature import AdaptiveQuadrature, _refine_box
from .backend import Backend, COMPILE_CHOICES, check_precision, normalize_device
from ._checkpoint import checkpoint_info, objective_signature
from ._data_parallel import data_parallel_devices
from ._lbfgs import normalize_line_search
from ._quadrature_geometry import _quadrature_mapping
from .constraints import FeatureMap, HardConstraint, fixed_graph
from .expression import (_ROW_OPERATORS, EquationGraph, Expr, TensorExpr, coefficient, coordinate, cos, exp, expression, field,
                         left, log, normal_derivative, right, sin, spherical_laplacian, tanh)
from .formulation import Condition, Observation, Region, Residual
from .geometry import Box, Extrusion, Geometry, MovingGeometry, geometry_from_dict
from .jets import JetPlan
from .losses import LOSS_NAMES, Loss, normalized_weights
from .prediction import SolutionSlice, _bind_prediction, _predict_bundle
from .repeats import EXECUTORS, RepeatResult, repeat_seeds, run_repeats
from .sampling import GeneratorInput, PointGenerator, _checked_generator, _draw, _grid_count, _validate_generator
from .solver import (OPTIMIZERS, DeepGalerkin, DeepONet, MLP, MultiFidelity, Term, Trainer, _FitTarget, _normalize_lr_schedule,
                     load_model, residual_values)

if TYPE_CHECKING:
    from .diagnostics import ErrorMap
    from ._dae import _DAEReport
    from .stochastic import _WienerBasis


_FUNCTIONS = {"cos": cos, "exp": exp, "log": log, "sin": sin, "tanh": tanh}
_NUMBERS = {"pi": math.pi, "e": math.e}
_RESERVED = {*_FUNCTIONS, *_NUMBERS, "D"}
_DEFAULTS = {"interior": 256, "validation": 256, "steps": 1500, "hidden": [32, 32], "activation": "tanh",
             "adaptive_activation": None,
             "lr": None, "lr_schedule": None, "seed": 0, "device": "cpu", "dtype": None, "record_every": 100,
             "compile": None, "accuracy_target": None, "stop_on_target": False, "optimizer": "adam", "history_size": 10,
             "line_search": None,
             "sampling": "random", "loss": "mse", "adaptive_every": None, "adaptive_weights": False,
             "adaptive_sampling": True, "adaptive_rate": None, "adaptive_quadrature": None,
             "repeats": None, "workers": None, "seeds": None, "executor": "auto", "devices": None}
EXAMPLES = ("poisson", "heat", "inverse", "beam", "disk", "periodic", "hard-periodic", "interface", "mesh", "moving",
            "bundle", "spherical", "inverse-field", "operator", "adaptive-operator",
            "stochastic", "stochastic-moments", "fokker-planck",
            "cubature", "ellipsoid-poisson", "adaptive-readout", "multifidelity", "dgm", "coupled-heat", "activation-system",
            "first-order-wave", "moving-quadrature", "expression-activation", "dae-index3")


def _number(value, label):
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    return float(value)


def _positive_integer(value, label, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer of at least {minimum}")
    return value


def _mapping(value, label):
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value


def _known_keys(obj, allowed, label):
    unexpected = set(obj) - set(allowed)
    if unexpected:
        raise ValueError(f"{label} contains unknown keys {sorted(map(str, unexpected))}")


def _name(x):
    return isinstance(x, str) and x.isascii() and x.isidentifier() and not keyword.iskeyword(x) and x not in _RESERVED


def _power(node):
    if isinstance(node, ast.Constant):
        return _number(node.value, "exponent")
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _power(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
    raise ValueError("exponents must be numeric literals")


def _symbols(axes, fields, coefficients, reference):
    variables = {name: coordinate(i) for i, name in enumerate(axes)}
    if not reference:
        variables.update({name: field(i) for i, name in enumerate(fields)})
        variables.update({name: coefficient(name) for name in coefficients})
    return variables


def _parse(text, axes, fields, *, reference=False, coefficients=()):
    if isinstance(text, TensorExpr):
        if reference:
            raise ValueError("reference fields must use scalar expressions in model field order")
        return text
    if isinstance(text, Expr):
        return text
    if not isinstance(text, str) or not text.strip():
        raise ValueError("each equation must be a nonempty expression string")
    tree = ast.parse(text.strip(), mode="eval")
    variables = {**_NUMBERS, **_symbols(axes, fields, coefficients, reference)}

    def convert(node):
        if isinstance(node, ast.Name) and node.id in variables:
            return variables[node.id]
        if isinstance(node, ast.Constant):
            return _number(node.value, "expression constant")
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = convert(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp):
            a = convert(node.left)
            if isinstance(node.op, ast.Pow):
                return a ** _power(node.right)
            b = convert(node.right)
            for op, f in ((ast.Add, lambda x, y: x + y), (ast.Sub, lambda x, y: x - y),
                          (ast.Mult, lambda x, y: x * y), (ast.Div, lambda x, y: x / y)):
                if isinstance(node.op, op):
                    return f(a, b)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            name, args = node.func.id, node.args
            if name in _FUNCTIONS and len(args) == 1:
                return _FUNCTIONS[name](convert(args[0]))
            if name == "D" and len(args) >= 2:
                if any(not isinstance(a, ast.Name) or a.id not in axes for a in args[1:]):
                    raise ValueError("D needs an expression followed by declared coordinate names")
                return expression(convert(args[0])).d(*(axes.index(a.id) for a in args[1:]))
            if name == "spherical_laplacian" and len(args) == 4:
                if any(not isinstance(a, ast.Name) or a.id not in axes for a in args[1:]):
                    raise ValueError("spherical_laplacian needs an expression followed by radius, polar and azimuth coordinates")
                return spherical_laplacian(convert(args[0]), *(axes.index(a.id) for a in args[1:]))
            if not reference and name == "N" and len(args) == 1:
                return normal_derivative(convert(args[0]), len(axes))
            if not reference and name in ("left", "right") and len(args) == 1:
                return (left if name == "left" else right)(convert(args[0]))
        raise ValueError(f"unsupported syntax {ast.unparse(node)!r}")

    return convert(tree.body)


def _expressions(value, label, axes, fields, *, reference=False, coefficients=(), normals=False, paired=False):
    if callable(value):
        value = value(MappingProxyType(_symbols(axes, fields, coefficients, reference)))
    items = (value,) if isinstance(value, (Expr, TensorExpr, str)) else value
    if not isinstance(items, Sequence) or isinstance(items, (str, bytes)) or not items:
        raise ValueError(f"{label} must provide at least one expression")
    expressions = tuple(_parse(x, axes, fields, reference=reference, coefficients=coefficients) for x in items)
    for expr in expressions:
        graph = EquationGraph(expr)
        if reference and (graph.fields or graph.coefficients):
            raise ValueError(f"{label} cannot depend on a field or trainable coefficient")
        if not reference and not (graph.fields or graph.coefficients):
            raise ValueError(f"{label} must contain a field or trainable coefficient")
        if set(graph.coefficients) - set(coefficients):
            raise ValueError(f"{label} contains an undeclared trainable coefficient")
        if any(not 0 <= c < len(fields) or any(not 0 <= a < len(axes) for a in d)
               for c, d in graph.fields):
            raise ValueError(f"{label} contains an out-of-range field or derivative")
        if any(node.op == "coordinate" and not 0 <= node.value < len(axes) for node, _ in graph.nodes):
            raise ValueError(f"{label} contains an out-of-range coordinate")
        if not normals and any(node.op == "normal" for node, _ in graph.nodes):
            raise ValueError(f"{label} uses N() where unambiguous outward normals are unavailable")
        if not paired and any(node.op == "side" for node, _ in graph.nodes):
            raise ValueError(f"{label} uses left() or right() without a paired condition")
    return expressions


def _motion_transform(time, dimensions, data):
    matrix = data.get("matrix", np.eye(dimensions).tolist())
    offset = data.get("offset", [0.] * dimensions)
    if (not isinstance(matrix, (list, tuple)) or len(matrix) != dimensions
            or any(not isinstance(row, (list, tuple)) or len(row) != dimensions for row in matrix)):
        raise ValueError("moving geometry matrix must be square with one row per spatial axis")
    if not isinstance(offset, (list, tuple)) or len(offset) != dimensions:
        raise ValueError("moving geometry offset must have one entry per spatial axis")

    def component(value):
        return (_parse(value, (time,), (), reference=True) if isinstance(value, (str, Expr))
                else expression(_number(value, "moving geometry component")))

    entries = [value for row in matrix for value in row] + list(offset)
    features = FeatureMap(1, tuple(map(component, entries)))
    plan, backend = JetPlan.from_derivatives((), 1), Backend()

    def transform(times):
        values = features.stack(times[:, None], plan, backend)[0]
        flat_matrix, translations = values[:, :-dimensions], values[:, -dimensions:]
        return flat_matrix.reshape(len(times), dimensions, dimensions), translations

    transform._nexde_motion_spec = features.to_spec()
    return transform


@dataclass(frozen=True)
class _Condition:
    name: str
    residual: tuple
    points: int
    weight: float
    at: tuple = ()
    paired_at: tuple = ()
    boundary: bool = False
    locations: np.ndarray | None = None
    normals: np.ndarray | None = None
    loss: str | Loss = "mse"
    train_generator: PointGenerator | None = None
    validation_generator: PointGenerator | None = None
    validation_points: int | None = None

    def term(self, geometry, count, rng, method, *, validation=False):
        paired = bool(self.paired_at)
        sample_weights = None
        if self.locations is not None:
            points, normals = self.locations, self.normals
        else:
            generator = self.validation_generator if validation else self.train_generator
            sample = _draw(generator, geometry, count, rng, method=method,
                           label=f"generator for condition {self.name!r}", fixed=self.at, boundary=self.boundary)
            points, normals = sample.points, sample.normals
            sample_weights = sample.weights
            if normals is None and not self.boundary:
                normals = _slice_normals(geometry, points, self.at)
            if paired:
                other = points.copy()
                for axis, position in self.paired_at:
                    other[:, axis] = position
                if not geometry.contains(other).all():
                    raise ValueError(f"paired condition {self.name!r} samples outside the geometry")
                other_normals = _slice_normals(geometry, other, self.paired_at)
                normals = np.concatenate((normals, other_normals)) if normals is not None and other_normals is not None else None
                points = np.concatenate((points, other))
        return Term(points, self.residual, self.weight, self.name, normals=normals, paired=paired, loss=self.loss,
                    sample_weights=sample_weights)


def _slice_side(geometry, at):
    if len(at) != 1:
        return None
    axis, x = at[0]
    if isinstance(geometry, Extrusion) and axis in geometry.axes:
        side = _slice_side(geometry.geometry, ((geometry.axes.index(axis), x),))
        return None if side is None else (axis, side[1])
    is_interval = (isinstance(geometry, (Box, Extrusion))
                   or isinstance(geometry, MovingGeometry) and axis == geometry.time_axis)
    if is_interval:
        low, high = geometry.bounds[axis]
        if x == low or x == high:
            return axis, -1 if x == low else 1
    return None


def _slice_normals(geometry, points, at):
    side = _slice_side(geometry, at)
    if side is None:
        return None
    axis, sign = side
    normals = np.zeros_like(points)
    normals[:, axis] = sign
    return normals


def _positions(raw, axes, bounds):
    where = _mapping(raw, "condition slice")
    if not where:
        raise ValueError("condition slice must fix at least one coordinate")
    result = []
    for axis, location in where.items():
        if axis not in axes:
            raise ValueError(f"unknown condition coordinate {axis!r}")
        j = axes.index(axis)
        lo, hi = bounds[j]
        x = lo if location == "low" else hi if location == "high" else _number(location, axis)
        if not lo <= x <= hi:
            raise ValueError(f"condition on {axis} lies outside its interval")
        result.append((j, x))
    return tuple(result)


def _cloud(rows, axes, label):
    if (not isinstance(rows, (list, tuple, np.ndarray)) or (isinstance(rows, np.ndarray) and rows.ndim != 2)
            or len(rows) < 1 or
            any(not isinstance(row, (list, tuple, np.ndarray)) or len(row) != len(axes) for row in rows)):
        raise ValueError(f"{label} needs one column for each coordinate {axes}")
    return np.array([[_number(v.item() if isinstance(v, np.generic) else v, f"{label} {axis}")
                      for axis, v in zip(axes, row)] for row in rows])


def _read_condition(obj, i, axes, bounds, fields, coefficients, geometry):
    if isinstance(obj, Condition):
        obj = obj._spec()
    obj = _mapping(obj, "condition")
    _known_keys(obj, {"at", "boundary", "locations", "normals", "paired", "residual", "name", "points", "weight", "loss",
                      "validation_points", "train_generator", "validation_generator"}, "condition")
    name = obj.get("name", f"condition_{i + 1}")
    train_generator = _checked_generator(obj.get("train_generator"), f"condition {name!r} train_generator")
    validation_generator = _checked_generator(obj.get("validation_generator"), f"condition {name!r} validation_generator")
    selection = {"at", "boundary", "locations", "paired"} & set(obj)
    if len(selection) != 1:
        raise ValueError("each condition needs exactly one of at, boundary, locations or paired")
    kind = next(iter(selection))
    at, to = (), ()
    locations, normals = None, None
    if kind == "at":
        at = _positions(obj["at"], axes, bounds)
    elif kind == "boundary":
        if obj["boundary"] is not True:
            raise ValueError("boundary must be true")
    elif kind == "locations":
        if train_generator is not None or validation_generator is not None:
            raise ValueError("fixed condition locations cannot also use generators")
        locations = _cloud(obj["locations"], axes, "condition locations")
        limits = np.asarray(bounds)
        if np.any((locations < limits[:, 0]) | (locations > limits[:, 1])):
            raise ValueError("condition locations lie outside the coordinate bounds")
        if "normals" in obj:
            normals = _cloud(obj["normals"], axes, "condition normals")
            if len(normals) != len(locations) or not np.allclose(np.linalg.norm(normals, axis=1), 1):
                raise ValueError("condition normals need one unit vector per location")
        if "points" in obj or "validation_points" in obj:
            raise ValueError("locations determines the number of points in a fixed condition")
    else:
        pair = _mapping(obj["paired"], "paired condition")
        _known_keys(pair, {"from", "to"}, "paired condition")
        at = _positions(pair.get("from"), axes, bounds)
        to = _positions(pair.get("to"), axes, bounds)
        if {axis for axis, _ in at} != {axis for axis, _ in to} or dict(at) == dict(to):
            raise ValueError("paired condition needs distinct slices along the same coordinate axes")
    if "normals" in obj and kind != "locations":
        raise ValueError("explicit normals are allowed with condition locations")
    weight = _number(obj.get("weight", 10), "condition weight")
    if weight <= 0 or not isinstance(name, str) or not name:
        raise ValueError("condition needs a positive weight and a nonempty name")
    size = _sample_size(obj, "points", train_generator, f"condition {name!r}") or 32
    validation_size = _sample_size(obj, "validation_points", validation_generator, f"condition {name!r}")
    has_normals = (kind == "boundary" or normals is not None
                   or (kind == "at" and train_generator is not None and validation_generator is not None)
                   or (_slice_side(geometry, at) is not None and (not to or _slice_side(geometry, to) is not None)))
    residual = _expressions(obj.get("residual"), f"condition {name!r}", axes, fields, coefficients=coefficients,
                            normals=has_normals, paired=bool(to))
    return _Condition(name, residual, size, weight, at, to, kind == "boundary", locations, normals,
                      _loss_name(obj.get("loss", "mse")), train_generator, validation_generator, validation_size)


def _sample_size(spec, key, generator, label):
    return _positive_integer(spec[key], f"{label} {key}") if key in spec else _grid_count(generator)


def _loss_name(value):
    if not isinstance(value, Loss) and (not isinstance(value, str) or value not in LOSS_NAMES):
        raise ValueError(f"loss must be a Loss or one of {', '.join(LOSS_NAMES)}")
    return value


def _observation_terms(raw, axes, bounds, fields):
    if not isinstance(raw, (list, tuple)):
        raise ValueError("observations must be an array")
    terms = []
    for i, item in enumerate(raw):
        observation = item._spec() if isinstance(item, Observation) else _mapping(item, "observation")
        _known_keys(observation, {"name", "points", "values", "weight", "loss"}, "observation")
        points = _cloud(observation.get("points"), axes, "observation points")
        limits = np.asarray(bounds)
        if np.any((points < limits[:, 0]) | (points > limits[:, 1])):
            raise ValueError("observation points lie outside the coordinate bounds")
        values = _mapping(observation.get("values"), "observation values")
        if not values or set(values) - set(fields):
            raise ValueError("observation values must name at least one declared field")
        equations = []
        for name, column in values.items():
            if isinstance(column, np.ndarray) and column.ndim == 1:
                column = column.tolist()
            if not isinstance(column, (list, tuple)) or len(column) != len(points):
                raise ValueError(f"observation field {name!r} needs one value per point")
            known = np.array([_number(v, f"observation {name}") for v in column])
            equations.append(field(fields.index(name)) - known)
        name = observation.get("name", f"observation_{i + 1}")
        weight = _number(observation.get("weight", 10), "observation weight")
        if weight <= 0 or not isinstance(name, str) or not name:
            raise ValueError("observation needs a positive weight and a nonempty name")
        terms.append(Term(points, tuple(equations), weight, name, loss=_loss_name(observation.get("loss", "mse"))))
    return tuple(terms)


def _hard_constraints(raw, axes, fields):
    specs = _mapping(raw, "hard_constraints")
    constraints = []
    for name, data in specs.items():
        if name not in fields:
            raise ValueError(f"hard constraint field {name!r} was not declared")
        definition = _mapping(data, f"hard constraint for {name}")
        _known_keys(definition, {"lift", "factor"}, "hard constraint")
        functions = []
        for key, value in (("lift", definition.get("lift", 0)), ("factor", definition.get("factor"))):
            parsed = _number(value, f"hard constraint {key}") if type(value) in (int, float) else (
                _parse(value, axes, fields, reference=True))
            fixed_graph(parsed, len(axes))
            functions.append(parsed)
        constraints.append(HardConstraint(fields.index(name), *functions))
    return tuple(constraints)


@dataclass(frozen=True)
class _Region:
    name: str
    geometry: Geometry
    equations: tuple
    points: int | None
    weight: float
    train_generator: PointGenerator | None = None
    validation_generator: PointGenerator | None = None
    validation_points: int | None = None

    def sample(self, count, rng, method, *, validation=False):
        generator = self.validation_generator if validation else self.train_generator
        return _draw(generator, self.geometry, count, rng, method=method,
                     label=f"generator for region {self.name!r}")

    def term(self, count, rng, method, loss):
        batch = self.sample(count, rng, method)
        return Term(batch.points, self.equations, self.weight, self.name, loss=loss, sample_weights=batch.weights)


def _regions(raw, axes, bounds, fields, coefficients, physical_axes):
    if not isinstance(raw, (list, tuple)):
        raise ValueError("regions must be an array")
    result = []
    for i, data in enumerate(raw):
        if isinstance(data, Region):
            data = data._spec()
        obj = _mapping(data, "region")
        _known_keys(obj, {"name", "geometry", "equations", "points", "weight", "validation_points",
                          "train_generator", "validation_generator"}, "region")
        if "geometry" not in obj:
            raise ValueError("each region needs a geometry")
        name = obj.get("name", f"region_{i + 1}")
        weight = _number(obj.get("weight", 1), "region weight")
        if not isinstance(name, str) or not name or weight <= 0:
            raise ValueError("region needs a positive weight and a nonempty name")
        train_generator = _checked_generator(obj.get("train_generator"), f"region {name!r} train_generator")
        validation_generator = _checked_generator(obj.get("validation_generator"), f"region {name!r} validation_generator")
        size = _sample_size(obj, "points", train_generator, f"region {name!r}")
        validation_size = _sample_size(obj, "validation_points", validation_generator, f"region {name!r}")
        solution = _expressions(obj.get("equations"), f"region {name!r} equations", axes, fields,
                                coefficients=coefficients)
        region = geometry_from_dict(obj["geometry"], axes, bounds, parse_motion=_motion_transform,
                                    default_axes=physical_axes)
        result.append(_Region(name, region, solution, size, weight, train_generator, validation_generator, validation_size))
    return tuple(result)


@dataclass(frozen=True)
class _OperatorConfig:
    rank: int
    branch_hidden: tuple[int, ...]
    branches: tuple[tuple[int, ...], ...]
    branch_activation: tuple[str, ...]
    branch_adaptive_activation: AdaptiveActivation | None

    def report(self, parameters, trunk_adaptive_activation=None):
        report = {"type": "deeponet", "rank": self.rank,
                  "branches": [[parameters[i] for i in group] for group in self.branches]}
        if any(name != "tanh" for name in self.branch_activation):
            report["branch_activation"] = self.branch_activation
        if trunk_adaptive_activation is not None:
            report["trunk_adaptive_activation"] = trunk_adaptive_activation
        if self.branch_adaptive_activation is not None:
            report["branch_adaptive_activation"] = self.branch_adaptive_activation
        return report


def _read_operator(raw, parameters):
    if not parameters:
        raise ValueError("an operator needs at least one declared sensor parameter")
    description = _mapping(raw, "operator")
    _known_keys(description, {"rank", "branch_hidden", "branches", "branch_activation",
                              "branch_adaptive_activation"}, "operator")
    rank = _positive_integer(description.get("rank", 16), "operator rank")
    hidden = description.get("branch_hidden", [32, 32])
    if not isinstance(hidden, (list, tuple)):
        raise ValueError("operator branch_hidden must be an array of layer widths")
    hidden = tuple(_positive_integer(n, "operator branch width") for n in hidden)
    activation = activation_schedule(description.get("branch_activation", "tanh"), len(hidden), "branch_activation")
    adaptive = adaptive_activation_mode(description.get("branch_adaptive_activation"), len(hidden),
                                        "operator.branch_adaptive_activation")
    groups = description.get("branches", (parameters,))
    if (not isinstance(groups, (list, tuple)) or not groups
            or any(not isinstance(group, (list, tuple)) or not group
                   or any(not isinstance(name, str) for name in group) for group in groups)):
        raise ValueError("operator branches must be nonempty arrays of sensor parameter names")
    names = [name for group in groups for name in group]
    if len(names) != len(parameters) or set(names) != set(parameters):
        raise ValueError("operator branches must include every declared sensor parameter exactly once")
    return _OperatorConfig(rank, hidden, tuple(tuple(parameters.index(name) for name in group) for group in groups),
                           activation, adaptive)


@dataclass(frozen=True)
class _MultiFidelityConfig:
    levels: tuple[tuple[str, ...], ...]
    correction_hidden: tuple[tuple[int, ...], ...]
    residual: bool
    trainable: tuple[bool, ...]
    correction_activation: tuple[tuple[str, ...], ...]

    def report(self):
        report = {"levels": self.levels, "correction_hidden": self.correction_hidden,
                  "residual": self.residual, "trainable": self.trainable}
        if any(name != "tanh" for stage in self.correction_activation for name in stage):
            report["correction_activation"] = self.correction_activation
        return report


def _read_multifidelity(raw):
    obj = _mapping(raw, "multifidelity")
    _known_keys(obj, {"levels", "correction_hidden", "residual", "trainable", "correction_activation"}, "multifidelity")
    levels = obj.get("levels")
    if (not isinstance(levels, (list, tuple)) or len(levels) < 2
            or any(not isinstance(group, (list, tuple)) or not group for group in levels)
            or any(len(group) != len(levels[0]) for group in levels)):
        raise ValueError("multifidelity levels need at least two equal-sized arrays of field names")
    corrections = obj.get("correction_hidden", ((24, 24),)*(len(levels)-1))
    if (not isinstance(corrections, (list, tuple)) or len(corrections) != len(levels)-1
            or any(not isinstance(group, (list, tuple)) for group in corrections)):
        raise ValueError("multifidelity correction_hidden needs one width array per higher fidelity")
    hidden = tuple(tuple(_positive_integer(n, "correction width") for n in group) for group in corrections)
    activations = stage_activations(obj.get("correction_activation", "tanh"), hidden)
    residual = obj.get("residual", False)
    if type(residual) is not bool:
        raise ValueError("multifidelity residual must be boolean")
    trainable = obj.get("trainable", (True,)*len(levels))
    if (not isinstance(trainable, (list, tuple)) or len(trainable) != len(levels)
            or any(type(flag) is not bool for flag in trainable)):
        raise ValueError("multifidelity trainable needs one boolean per fidelity")
    return _MultiFidelityConfig(tuple(map(tuple, levels)), hidden, residual, tuple(trainable), activations)


@dataclass(frozen=True)
class _DGMConfig:
    width: int
    layers: int
    gate_activation: str = "tanh"
    candidate_activation: str = "tanh"
    output_activation: str = "identity"

    def report(self):
        defaults = _DGMConfig(self.width, self.layers)
        return {key: value for key, value in asdict(self).items()
                if key in ("width", "layers") or value != getattr(defaults, key)}


def _read_dgm(raw):
    obj = _mapping(raw, "dgm")
    _known_keys(obj, {"width", "layers", "gate_activation", "candidate_activation", "output_activation"}, "dgm")
    return _DGMConfig(_positive_integer(obj.get("width", 32), "dgm width"),
                      _positive_integer(obj.get("layers", 3), "dgm layers"),
                      activation_name(obj.get("gate_activation", "tanh"), "gate_activation"),
                      activation_name(obj.get("candidate_activation", "tanh"), "candidate_activation"),
                      activation_name(obj.get("output_activation", "identity"), "output_activation"))


def _check_network_training(dgm, operator, multifidelity, settings):
    if dgm is not None and settings["activation"] != "tanh" and settings["activation"] != ("tanh",)*len(settings["hidden"]):
        raise ValueError("use dgm gate_activation, candidate_activation, or output_activation instead of training.activation")
    if settings["adaptive_activation"] is not None and (dgm is not None or multifidelity is not None):
        raise ValueError("training.adaptive_activation requires a dense MLP or DeepONet")
    if settings["optimizer"] == "readout" and any(model is not None for model in (dgm, operator, multifidelity)):
        raise ValueError("the readout optimizer requires a dense MLP")


class _InteriorLoss(Term):
    """A loss that follows the main interior points during adaptive resampling."""


@dataclass(frozen=True)
class Problem:
    """Validated description of a differential equation problem."""

    coordinates: tuple
    bounds: tuple
    fields: tuple
    equations: tuple
    conditions: tuple
    reference: tuple | None
    training: dict
    coefficients: tuple[tuple[str, float], ...] = ()
    observations: tuple[Term, ...] = ()
    hard_constraints: tuple[HardConstraint, ...] = ()
    geometry: Geometry | None = None
    regions: tuple[_Region, ...] = ()
    feature_map: FeatureMap | None = None
    train_generator: PointGenerator | None = None
    validation_generator: PointGenerator | None = None
    parameters: tuple[str, ...] = ()
    operator: _OperatorConfig | None = None
    sde: "_WienerBasis | None" = None
    multifidelity: _MultiFidelityConfig | None = None
    dgm: _DGMConfig | None = None
    dae: "_DAEReport | None" = None
    additional_loss: Callable | Mapping | None = None
    model: object | None = None
    models: Mapping | None = None
    backend: str = "auto"

    @classmethod
    def from_dict(cls, description):
        description = _mapping(description, "problem")
        _known_keys(description, {"version", "coordinates", "parameters", "fields", "equations", "conditions",
                                  "reference", "training", "coefficients", "observations", "hard_constraints",
                                  "geometry", "regions", "features", "train_generator", "validation_generator",
                                  "operator", "sde", "fokker_planck", "multifidelity", "dgm", "dae"},
                    "problem")
        if type(description.get("version", 1)) is not int or description.get("version", 1) != 1:
            raise ValueError("problem version must be 1")
        coords = _mapping(description.get("coordinates"), "coordinates")
        if not coords or not all(_name(k) for k in coords):
            raise ValueError("coordinates need valid nonreserved identifiers")
        parameters = _mapping(description.get("parameters", {}), "parameters")
        if any(not _name(name) or name in coords for name in parameters):
            raise ValueError("parameter names must be valid identifiers distinct from coordinates")
        physical_axes = tuple(coords)
        axes = (*physical_axes, *parameters)
        bounds = []
        for axis, edge in (*coords.items(), *parameters.items()):
            if not isinstance(edge, (list, tuple)) or len(edge) != 2:
                raise ValueError(f"coordinate {axis} needs [lower, upper]")
            lo, hi = (_number(v, axis) for v in edge)
            if lo >= hi:
                raise ValueError(f"coordinate {axis} needs lower < upper")
            bounds.append((lo, hi))
        multifidelity = None
        dgm = None
        dae = None
        dae_conditions = ()
        if "dae" in description:
            from ._dae import _dae_fields, _lower_dae

            if len(physical_axes) != 1 or parameters:
                raise ValueError("a DAE needs one time coordinate without bundle parameters")
            if description.keys() & {"equations", "sde", "fokker_planck", "operator", "multifidelity"}:
                raise ValueError("dae supplies its own equations for the declared fields")
            names = _dae_fields(description["dae"], description.get("fields"))
        if "dgm" in description:
            if description.keys() & {"operator", "multifidelity"}:
                raise ValueError("dgm selects its own model architecture")
            dgm = _read_dgm(description["dgm"])
        if "multifidelity" in description:
            if description.keys() & {"operator", "sde", "fokker_planck"}:
                raise ValueError("multifidelity selects its own model architecture")
            multifidelity = _read_multifidelity(description["multifidelity"])
            levels = tuple(name for group in multifidelity.levels for name in group)
            declared = description.get("fields", levels)
            if not isinstance(declared, (tuple, list)) or tuple(declared) != levels:
                raise ValueError("fields must match the flattened multifidelity levels")
            names = levels
        elif "dae" not in description:
            names = description.get("fields", ["p"] if "fokker_planck" in description else ["u"])
        if not isinstance(names, (list, tuple)) or not names or not all(_name(k) for k in names):
            raise ValueError("fields need valid nonreserved identifiers")
        fields = tuple(names)
        if len(set(fields)) != len(fields) or set(fields) & set(axes):
            raise ValueError("field and coordinate names must be unique")
        raw_coefficients = _mapping(description.get("coefficients", {}), "coefficients")
        if not all(_name(k) and k not in axes and k not in fields for k in raw_coefficients):
            raise ValueError("coefficient names must be valid identifiers distinct from fields and coordinates")
        coefficients = {name: _number(value, f"coefficient {name!r}") for name, value in raw_coefficients.items()}
        if "dae" in description:
            equations, hard, dae_conditions, dae = _lower_dae(
                description["dae"], axes, bounds[0][0], fields, coefficients, description.get("hard_constraints", {}))
            description = {**description, "equations": equations, "hard_constraints": hard}
        if "fokker_planck" in description and description.keys() & {"sde", "equations", "hard_constraints"}:
            raise ValueError("fokker_planck supplies the equation and exact initial density")
        sde = None
        moment_conditions = ()
        if "sde" in description:
            from .stochastic import _lower_sde, _moment_conditions

            if len(physical_axes) != 1:
                raise ValueError("an SDE needs one physical time coordinate")
            if description.keys() & {"equations", "hard_constraints"}:
                raise ValueError("an SDE supplies the equations and exact initial constraints")
            sde, equations, constraints = _lower_sde(description["sde"], axes, bounds[0], fields, coefficients)
            moment_conditions = _moment_conditions(description["sde"].get("moments", ()), sde, parameters, fields)
            noise_bounds = (-sde.limit, sde.limit)
            parameters = {**parameters, **dict.fromkeys(sde.names, noise_bounds)}
            axes = (*axes, *sde.names)
            bounds.extend([noise_bounds] * len(sde.names))
            description = {**description, "equations": equations, "hard_constraints": constraints}
        density_conditions = ()
        if "fokker_planck" in description:
            from .density import _lower_fokker_planck

            residual, constraints, geometry, density_conditions = _lower_fokker_planck(
                description["fokker_planck"], physical_axes, axes, bounds, fields, coefficients, description.get("geometry"))
            description = {**description, "equations": residual, "hard_constraints": constraints, "geometry": geometry}
        operator = _read_operator(description["operator"], tuple(parameters)) if "operator" in description else None
        geometry = geometry_from_dict(description.get("geometry"), axes, bounds, parse_motion=_motion_transform,
                                      default_axes=physical_axes)
        regions = _regions(description.get("regions", ()), axes, bounds, fields, coefficients, physical_axes)
        equations = (_expressions(description["equations"], "equations", axes, fields, coefficients=coefficients)
                     if "equations" in description else ())
        raw_conditions = description.get("conditions", ())
        if not isinstance(raw_conditions, (list, tuple)):
            raise ValueError("conditions must be an array")
        conditions = tuple(_read_condition(raw, i, axes, bounds, fields, coefficients, geometry)
                           for i, raw in enumerate((*raw_conditions, *moment_conditions, *density_conditions, *dae_conditions)))
        observations = _observation_terms(description.get("observations", ()), axes, bounds, fields)
        if not (equations or regions or observations):
            raise ValueError("a problem needs equations, regions, or observations")
        hard_constraints = _hard_constraints(description.get("hard_constraints", {}), axes, fields)
        feature_axes = physical_axes if operator is not None else axes
        feature_map = (FeatureMap(len(feature_axes), _expressions(description["features"], "features", feature_axes,
                                                               fields, reference=True))
                       if "features" in description else None)
        term_names = [term.name for term in (*regions, *conditions, *observations)]
        if len(set(term_names)) != len(term_names):
            raise ValueError("region, condition, and observation names must be unique")
        reference = description.get("reference")
        if reference is not None:
            reference = _expressions(reference, "reference", axes, fields, reference=True)
            if len(reference) != len(fields):
                raise ValueError("reference needs one solution expression per field")
        train_generator = _checked_generator(description.get("train_generator"), "train_generator")
        validation_generator = _checked_generator(description.get("validation_generator"), "validation_generator")
        raw_training = dict(_mapping(description.get("training", {}), "training"))
        for key, generator in (("interior", train_generator), ("validation", validation_generator)):
            count = _grid_count(generator)
            if count is not None:
                raw_training.setdefault(key, count)
        settings = _settings(raw_training)
        _check_network_training(dgm, operator, multifidelity, settings)
        if settings["accuracy_target"] is not None and reference is None:
            raise ValueError("an accuracy target needs independent reference expressions")
        return cls(axes, tuple(bounds), fields, equations, conditions, reference, settings,
                   tuple(coefficients.items()), observations, hard_constraints, geometry, regions, feature_map,
                   train_generator=train_generator, validation_generator=validation_generator, parameters=tuple(parameters),
                   operator=operator, sde=sde, multifidelity=multifidelity, dgm=dgm, dae=dae)


def _settings(settings):
    _known_keys(settings, _DEFAULTS, "training")
    new = {**_DEFAULTS, **settings}
    for key in ("interior", "validation", "steps", "record_every", "history_size"):
        _positive_integer(new[key], key)
    _positive_integer(new["seed"], "seed", minimum=0)
    if not isinstance(new["hidden"], (list, tuple)):
        raise ValueError("hidden must be an array of layer widths")
    new["hidden"] = tuple(_positive_integer(d, "width") for d in new["hidden"])
    activation = new["activation"]
    new["activation"] = (activation_name(activation, "training.activation") if isinstance(activation, str)
                         else activation_schedule(activation, len(new["hidden"]), "training.activation"))
    new["adaptive_activation"] = adaptive_activation_mode(
        new["adaptive_activation"], len(new["hidden"]), "training.adaptive_activation")
    if new["optimizer"] not in OPTIMIZERS:
        raise ValueError(f"optimizer must be one of {', '.join(OPTIMIZERS)}")
    normalize_line_search(new["line_search"], new["optimizer"])
    if new["sampling"] not in ("random", "latin"):
        raise ValueError("sampling must be random or latin")
    _loss_name(new["loss"])
    if new["optimizer"] == "readout" and new["loss"] != "mse":
        raise ValueError("the readout optimizer requires MSE training terms")
    if new["adaptive_every"] is not None:
        _positive_integer(new["adaptive_every"], "adaptive_every")
    weighting = new["adaptive_weights"]
    if type(weighting) is not bool and (
            not isinstance(weighting, str) or weighting not in ("residual", "gradient", "minimax", "softadapt", "relobralo")):
        raise ValueError("adaptive_weights must be a boolean, 'residual', 'gradient', 'minimax', 'softadapt', or 'relobralo'")
    if type(new["adaptive_sampling"]) is not bool:
        raise ValueError("adaptive_sampling must be a boolean")
    quadrature = new["adaptive_quadrature"]
    if quadrature is not None:
        if isinstance(quadrature, Mapping):
            _known_keys(quadrature, ("order", "atol", "rtol", "max_points", "min_cells"), "adaptive_quadrature")
            quadrature = AdaptiveQuadrature(**quadrature)
        if not isinstance(quadrature, AdaptiveQuadrature):
            raise ValueError("adaptive_quadrature needs an AdaptiveQuadrature or a settings object")
        if new["adaptive_every"] is None or not new["adaptive_sampling"] or new["loss"] != "mse":
            raise ValueError("adaptive quadrature requires adaptive_every, adaptive_sampling, and an mse equation loss")
        new["adaptive_quadrature"] = quadrature
    new["adaptive_weights"] = True if weighting == "residual" else weighting
    if weighting and new["adaptive_every"] is None:
        raise ValueError("adaptive_weights requires adaptive_every")
    if new["adaptive_every"] is not None and not (new["adaptive_sampling"] or weighting):
        raise ValueError("adaptive_every requires resampling or reweighting")
    if new["adaptive_rate"] is not None:
        if weighting != "minimax":
            raise ValueError("adaptive_rate requires minimax weighting")
        if _number(new["adaptive_rate"], "adaptive_rate") <= 0:
            raise ValueError("adaptive_rate must be positive")
    for key in ("repeats", "workers"):
        if new[key] is not None:
            _positive_integer(new[key], key)
    if new["executor"] not in EXECUTORS:
        raise ValueError(f"executor must be one of {', '.join(EXECUTORS)}")
    if new["seeds"] is not None:
        values = new["seeds"]
        if isinstance(values, np.ndarray) and values.ndim == 1:
            values = values.tolist()
        if not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or not len(values):
            raise ValueError("seeds must be a nonempty array")
        seeds = tuple(_positive_integer(seed, "repeat seed", minimum=0) for seed in values)
        if len(set(seeds)) != len(seeds):
            raise ValueError("repeat seeds must be distinct")
        if new["repeats"] is not None and new["repeats"] != len(seeds):
            raise ValueError("repeats must equal the number of explicit seeds")
        new["seeds"] = seeds
    if new["lr"] is not None and _number(new["lr"], "lr") <= 0:
        raise ValueError("lr must be positive")
    new["lr_schedule"] = _normalize_lr_schedule(new["lr_schedule"])
    if new["accuracy_target"] is not None and _number(new["accuracy_target"], "accuracy_target") <= 0:
        raise ValueError("accuracy_target must be positive")
    if type(new["stop_on_target"]) is not bool:
        raise ValueError("stop_on_target must be a boolean")
    if new["stop_on_target"] and new["accuracy_target"] is None:
        raise ValueError("stop_on_target requires an accuracy_target")
    if new["dtype"] not in (None, "float32", "float64"):
        raise ValueError("dtype must be float32 or float64")
    if new["compile"] is not None and type(new["compile"]) is not bool:
        raise ValueError("compile must be a boolean")
    device = normalize_device(new["device"])
    check_precision(device, new["dtype"])
    if new["compile"] and device in ("cpu", "mps"):
        raise ValueError(COMPILE_CHOICES)
    new["device"] = device
    new["devices"] = data_parallel_devices(new["devices"], device=device, compile=new["compile"],
                                          optimizer=new["optimizer"])
    if new["devices"] is not None and (new["workers"] not in (None, 1) or new["executor"] not in ("auto", "serial")):
        raise ValueError("fits that share devices require serial repeats with at most one worker")
    return new


@dataclass(frozen=True)
class Solution:
    """Trained PINN and its independent validation report."""

    model: MLP | DeepONet | MultiFidelity | DeepGalerkin
    report: dict
    history: tuple
    trainer: Trainer | None = None

    def predict(self, points: ArrayLike) -> np.ndarray:
        return self.model.predict(points)

    def __call__(self, points):
        return self.predict(points)

    def bind(self, **coordinates: float) -> SolutionSlice:
        """Fix parameter or coordinate values to evaluate a slice of this field."""
        return _bind_prediction(self.report["coordinate_order"], self.predict, coordinates)

    def residual_map(self, points: ArrayLike, *, bind: Mapping[str, float] | None = None) -> np.ndarray:
        """Return signed pointwise residuals with one column per interior equation."""
        from .diagnostics import _residual_map

        return _residual_map(self, points, bind)

    def error_bound(self, points: ArrayLike, *, initial: ArrayLike | None = None,
                    boundary: ArrayLike | None = None, bind: Mapping[str, float] | None = None,
                    growth: float | None = None, residual_lipschitz: ArrayLike | None = None,
                    sampled: bool = False) -> "ErrorMap":
        """Bound 1D IVP or Dirichlet Poisson errors. Supply exact data at the ends of the query grid."""
        from .diagnostics import _error_bound

        return _error_bound(self, points, initial, boundary, bind, growth, residual_lipschitz, sampled)

    def predict_bundle(self, points: ArrayLike, **parameters: ArrayLike) -> np.ndarray:
        """Evaluate a broadcast parameter grid. The final two axes are points and fields."""
        return _predict_bundle(self.report, self.predict, points, parameters)

    def save(self, path: str | Path) -> None:
        """Write a checkpoint that supports both prediction and training resume."""
        if self.trainer is None:
            self.model.save(path)
        else:
            self.trainer.save(path)


def _rms(values, weights=None):
    if weights is None:
        return [float(np.linalg.norm(v.astype(np.float64)) / math.sqrt(len(v))) for v in values]
    return [float(np.linalg.norm(v.astype(np.float64) * np.sqrt(normalized_weights(weights, len(v)))))
            for v in values]


def _term_rms(model, term):
    return _rms(residual_values(model, term.points, term.residual, normals=term.normals, paired=term.paired),
                term.sample_weights)


def _gradient_weights(trainer, terms, initial_terms, regions):
    maxima, means = trainer._measure_terms(terms, gradients=True).astype(np.float64).T
    if not np.isfinite(maxima).all() or not np.isfinite(means).all():
        raise FloatingPointError("nonfinite gradient while updating adaptive weights")
    anchor = float(np.mean(maxima[:regions]))
    floor = max(anchor * 1e-12, np.finfo(np.float64).tiny)
    for i in range(regions, len(terms)):
        if anchor > 0 and means[i] > floor:
            scale = float(np.clip(anchor / means[i], 1e-3, 1e3))
            terms[i] = replace(terms[i], weight=.9*terms[i].weight + .1*initial_terms[i].weight*scale)
    return terms


def _minimax_weights(trainer, terms, initial_terms, rate):
    losses = trainer._measure_terms(terms).astype(np.float64)
    if not np.isfinite(losses).all():
        raise FloatingPointError("nonfinite loss while updating minimax weights")
    if losses.max() == losses.min():
        return terms

    initial = np.array([term.weight for term in initial_terms], dtype=np.float64)
    with np.errstate(over="ignore"):
        total = float(initial.sum())
    if not math.isfinite(total):
        raise FloatingPointError("minimax weighting needs a finite sum of initial term weights")
    floor = .001 * (initial / total)
    free = np.array([term.weight / total for term in terms]) - floor
    scaled = losses / np.abs(losses).max()
    # Mirror ascent on the free mass of a fixed-weight simplex.
    with np.errstate(over="ignore", under="ignore"):
        logits = np.log(np.maximum(free, np.finfo(np.float64).tiny)) + rate * (scaled - scaled.max())
        mass = np.exp(logits - logits.max())
    weights = total * (floor + .999 * mass / mass.sum())
    return [replace(term, weight=float(weight)) for term, weight in zip(terms, weights)]


def _progress_losses(trainer, terms):
    losses = trainer._measure_terms(terms).astype(float)
    if not np.isfinite(losses).all() or np.any(losses < 0):
        raise ValueError("relative loss balancing requires finite nonnegative term losses")
    return losses


def _progress_weights(trainer, terms, initial_terms, cfg):
    # Compare unweighted objectives. Preserve the user's original term scales.
    current = _progress_losses(trainer, terms)
    initial, previous = np.asarray(trainer._balance_state)
    base = np.array([t.weight for t in initial_terms])

    def relative(reference):
        ratios = current / (reference + 1e-12)
        if not np.isfinite(ratios).all():
            raise FloatingPointError("nonfinite relative loss ratio")
        mass = np.exp(np.maximum(ratios - ratios.max(), -60.))
        return len(mass) * mass / mass.sum()

    factors = relative(previous)
    if cfg["adaptive_weights"] == "relobralo" and trainer.iteration > cfg["adaptive_every"]:
        # A separate stream keeps lookbacks independent of the sampling workload.
        rng = np.random.default_rng([cfg["seed"], 21703, trainer.iteration])
        anchor = np.array([t.weight for t in terms]) / base if rng.random() < .99 else relative(initial)
        factors = .999 * anchor + .001 * factors
    trainer._balance_state = [initial.tolist(), current.tolist()]
    return [replace(term, weight=float(w)) for term, w in zip(terms, base * factors)]


def _check_gradient_weighting(problem, cfg):
    if cfg["adaptive_weights"] == "gradient" and not (
            (problem.equations or problem.regions) and (problem.conditions or problem.observations)):
        raise ValueError("gradient weighting needs equation terms and conditions or observations")


def _check_adaptive_quadrature(problem, cfg, geometry):
    quadrature = cfg.get("adaptive_quadrature")
    if quadrature is None:
        return
    equations = ((("interior", geometry, problem.equations),) if problem.equations else ())
    equations += tuple((r.name, r.geometry, r.equations) for r in problem.regions)
    if not equations:
        raise ValueError("adaptive quadrature needs an interior or regional equation")
    for name, domain, residuals in equations:
        try:
            _quadrature_mapping(domain)
        except ValueError as error:
            raise ValueError(f"adaptive quadrature for {name!r} {error}") from error
        quadrature._fine_count(len(domain.bounds))
        for residual in residuals:
            graph = EquationGraph(residual)
            if any(node.op in _ROW_OPERATORS or (node.op == "constant" and np.ndim(node.value))
                   for node, _ in graph.nodes):
                raise ValueError(f"adaptive quadrature requires pointwise equations in {name!r} with scalar constants")


def _quadrature_term(model, term, bounds, settings, mapping):
    def integrate(points):
        residuals = residual_values(model, points, term.residual)
        with np.errstate(over="ignore"):
            return np.square(np.column_stack(residuals).astype(np.float64))

    batch, report = _refine_box(bounds, integrate, settings, mapping)
    if mapping is not None:
        report["geometry"] = mapping.geometry
    if np.array_equal(term.points, batch.points) and np.array_equal(term.sample_weights, batch.weights):
        return term, report
    return replace(term, points=batch.points, sample_weights=batch.weights, normals=None), report


def _adaptive_fit(trainer, cfg, interior_regions, initial_terms, target=None, *, quadrature_mappings=()):
    interval = cfg["adaptive_every"]
    if cfg["adaptive_weights"] in ("softadapt", "relobralo") and trainer._balance_state is None:
        if trainer.iteration:
            raise ValueError("checkpoint lacks relative loss history")
        initial = _progress_losses(trainer, trainer.terms).tolist()
        trainer._balance_state = [initial, initial]
    quadrature = cfg["adaptive_quadrature"]
    end = trainer.iteration + cfg["steps"]
    history = []
    while trainer.iteration < end and (target is None or not target.met):
        updates = min(end - trainer.iteration, interval - trainer.iteration % interval)
        history.extend(trainer.fit(updates, record_every=cfg["record_every"], callback=target))
        if trainer.iteration % interval:
            continue
        rng = np.random.default_rng(np.random.SeedSequence([cfg["seed"], 37337, trainer.iteration]))
        terms = list(trainer.terms)
        quadrature_reports = {}
        for i, region in enumerate(interior_regions if cfg["adaptive_sampling"] else ()):
            if quadrature is not None:
                terms[i], quadrature_reports[region.name] = _quadrature_term(
                    trainer.model, terms[i], region.geometry.bounds, quadrature, quadrature_mappings[i])
                continue
            if terms[i].sample_weights is not None or _grid_count(region.train_generator) is not None:
                continue
            count = len(terms[i].points)
            candidates = region.sample(4 * count, rng, cfg["sampling"])
            residuals = residual_values(trainer.model, candidates.points, terms[i].residual)
            score = sum(np.square(a.astype(np.float64)) for a in residuals)
            if not np.isfinite(score).all():
                raise FloatingPointError(f"nonfinite adaptive residual in region {region.name!r}")
            selected = np.argsort(-score, kind="stable")[:count//2]
            explore = region.sample(count - len(selected), rng, cfg["sampling"])
            if candidates.weights is not None or explore.weights is not None:
                raise ValueError(f"generator for region {region.name!r} changed its use of sample weights")
            terms[i] = replace(terms[i], points=np.concatenate((candidates.points[selected], explore.points)))
        if interior_regions and cfg["adaptive_sampling"]:
            for i in range(len(interior_regions), len(terms)):
                if isinstance(terms[i], _InteriorLoss):
                    terms[i] = replace(terms[i], points=terms[0].points)
        if cfg["adaptive_weights"] == "gradient":
            terms = _gradient_weights(trainer, terms, initial_terms, len(interior_regions))
        elif cfg["adaptive_weights"] in ("softadapt", "relobralo"):
            terms = _progress_weights(trainer, terms, initial_terms, cfg)
        elif cfg["adaptive_weights"] == "minimax":
            terms = _minimax_weights(trainer, terms, initial_terms, cfg["adaptive_rate"] or .2)
        elif cfg["adaptive_weights"]:
            rms = np.array([np.linalg.norm(_term_rms(trainer.model, term)) for term in terms])
            if not np.isfinite(rms).all():
                raise FloatingPointError("nonfinite residual while updating adaptive weights")
            floor = max(float(np.max(rms))*1e-6, 1e-16)
            scale = np.sqrt((rms + floor) / (np.median(rms) + floor)).clip(.25, 4)
            terms = [replace(t, weight=.5 * (t.weight + base.weight * float(factor)))
                     for t, base, factor in zip(terms, initial_terms, scale)]
        if quadrature is not None:
            if any(t is not old for t, old in zip(terms, trainer.terms)):
                trainer.replace_terms(terms)
            trainer._checkpoint_adaptation = {"iteration": trainer.iteration, "regions": quadrature_reports}
        elif cfg["adaptive_sampling"]:
            trainer.replace_terms(terms)
        else:
            trainer._update_fixed_weights(term.weight for term in terms)
    return history


# Only restore fit overrides that affect the network or objective. Device, worker
# policy, reporting, stopping and the requested number of *additional* steps stay local.
_REPLAY_KEYS = {"hidden", "activation", "adaptive_activation", "interior", "sampling", "adaptive_every",
                "adaptive_weights", "adaptive_rate", "adaptive_sampling", "adaptive_quadrature", "loss"}


def _fit_settings(training, overrides, resume):
    replay = {}
    start = {}
    if resume is not None:
        path = Path(resume)
        if path.is_dir():
            with (path / "repeat.json").open(encoding="utf8") as stream:
                seeds = json.load(stream).get("seeds")
            if not isinstance(seeds, list) or len(seeds) < 2 or any(type(s) is not int or s < 0 for s in seeds):
                raise ValueError("repeat checkpoint needs a valid seed list")
            if not {"seeds", "seed", "repeats"} & overrides.keys():
                start.update(seeds=seeds, repeats=len(seeds))
            path = path / f"seed-{seeds[0]}.npz"
        state = checkpoint_info(path)["trainer"]
        if state is None:
            raise ValueError("checkpoint contains weights only and cannot resume optimizer state")
        options = state.get("fit_options", {})
        if not isinstance(options, dict):
            raise ValueError("invalid checkpoint fit options")
        replay.update((k, v) for k, v in options.items() if k in _REPLAY_KEYS)
        start.update((k, state.get(k)) for k in ("optimizer", "history_size", "line_search", "lr", "lr_schedule"))
        context = state.get("context")
        if isinstance(context, dict) and "seed" in context:
            start["seed"] = context["seed"]
    cfg = _settings({**training, **replay, **start, **overrides})
    replay_keys = _REPLAY_KEYS.intersection(replay.keys() | overrides.keys())
    cfg["_fit_options"] = {k: asdict(cfg[k]) if isinstance(cfg[k], AdaptiveQuadrature) else cfg[k]
                           for k in sorted(replay_keys) if not isinstance(cfg[k], Loss)}
    return cfg


def solve(problem: Problem | Mapping, *, resume: str | Path | None = None,
          warm_start: str | Path | MLP | DeepONet | MultiFidelity | DeepGalerkin | Solution | None = None,
          transfer: str | Path | MLP | Solution | None = None,
          additional_loss: Callable | Mapping | None = None,
          model: object | None = None, models: Mapping | None = None, backend: str | None = None,
          repeats: int | None = None, workers: int | None = None, seeds: Sequence[int] | None = None,
          executor: str | None = None, devices: Sequence[int] | None = None, activation: ActivationSpec | None = None,
          adaptive_activation: AdaptiveActivation | None = None, stop_on_target: bool | None = None,
          **overrides) -> Solution | RepeatResult:
    """Fit once or by seed, optionally starting with existing network weights."""
    if not isinstance(problem, Problem):
        problem = Problem.from_dict(problem)
    if backend is not None:
        problem = replace(problem, backend=backend)
    if problem.backend not in ("native", "auto", "torch"):
        raise ValueError("backend must be 'native', 'auto' or 'torch'")
    if model is not None or models is not None:
        problem = replace(problem, model=model, models=models)
    if additional_loss is not None:
        problem = replace(problem, additional_loss=additional_loss)
    options = {"repeats": repeats, "workers": workers, "seeds": seeds, "executor": executor, "devices": devices,
               "activation": activation, "adaptive_activation": adaptive_activation, "stop_on_target": stop_on_target}
    overrides.update((name, value) for name, value in options.items() if value is not None)
    if warm_start is not None and resume is not None:
        raise ValueError("choose either a warm start or checkpoint resume")
    if transfer is not None:
        if warm_start is not None or resume is not None:
            raise ValueError("choose only one of transfer, warm_start and resume")
        if overrides.get("steps", 1) != 1 or overrides.get("optimizer", "readout") != "readout":
            raise ValueError("one-shot transfer takes one readout step")
        source = load_model(transfer) if isinstance(transfer, (str, Path)) else transfer
        source = source.model if isinstance(source, Solution) else source
        if type(source) is not MLP:
            raise TypeError("one-shot transfer needs a dense MLP, Solution or checkpoint")
        if (source.feature_map.to_spec() if source.feature_map else None) != (
                problem.feature_map.to_spec() if problem.feature_map else None):
            raise ValueError("one-shot transfer requires the same input feature map")
        overrides.setdefault("hidden", source.widths[1:-1])
        overrides.setdefault("activation", source.activations)
        overrides.setdefault("adaptive_activation", source.adaptive_activation)
        overrides.update(steps=1, optimizer="readout")
        overrides.setdefault("line_search", None)
        warm_start = source
    cfg = _fit_settings(problem.training, overrides, resume)
    if transfer is not None:
        if cfg["adaptive_every"] is not None or cfg["stop_on_target"]:
            raise ValueError("one-shot transfer needs a fixed objective without early stopping")
        cfg["_transfer"] = True
    _check_network_training(problem.dgm, problem.operator, problem.multifidelity, cfg)
    _check_gradient_weighting(problem, cfg)
    if cfg["accuracy_target"] is not None and problem.reference is None:
        raise ValueError("an accuracy target needs independent reference expressions")
    if warm_start is not None:
        source = (load_model(warm_start, model=problem.model or problem.models) if isinstance(warm_start, (str, Path)) else
                  warm_start.model if isinstance(warm_start, Solution) else warm_start)
        if not isinstance(source, (MLP, DeepONet, MultiFidelity, DeepGalerkin)) and not getattr(source, "_custom_module", False):
            raise TypeError("warm_start needs a checkpoint path, field model, or Solution")
        cfg["_initial_weights"] = source._architecture(), tuple(np.array(w, copy=True) for w in source.host_parameters())
    count = cfg["repeats"] or (len(cfg["seeds"]) if cfg["seeds"] is not None else 1)
    seeds = repeat_seeds(count, cfg["seed"], cfg["seeds"])
    if count > 1:
        _sampling_plan(problem, cfg)
        return run_repeats(problem, cfg, resume, seeds)
    return _solve_one(problem, {**cfg, "seed": seeds[0]}, resume)


class Solver:
    """Compose equations, conditions and point generators in Python, then fit."""

    def __init__(self, *, coordinates: Mapping[str, Sequence[float]], equations: Residual | None = None,
                 parameters: Mapping[str, Sequence[float]] | None = None,
                 fields: Sequence[str] | None = None, conditions: Sequence[Condition | Mapping] = (),
                 coefficients: Mapping[str, float] | None = None,
                 observations: Sequence[Observation | Mapping] = (),
                 additional_loss: Callable | Mapping | None = None,
                 model: object | None = None, models: Mapping | None = None, backend: str = "auto",
                 geometry: Geometry | Mapping | None = None, regions: Sequence[Region | Mapping] = (),
                 hard_constraints: Mapping | None = None, features: Residual | None = None,
                 reference: Residual | None = None, training: Mapping | None = None, activation: ActivationSpec | None = None,
                 adaptive_activation: AdaptiveActivation | None = None,
                 train_generator: GeneratorInput | None = None, validation_generator: GeneratorInput | None = None,
                 operator: Mapping | None = None, fokker_planck: Mapping | None = None,
                 multifidelity: Mapping | None = None, dgm: Mapping | None = None, dae: Mapping | None = None):
        options = {"activation": activation, "adaptive_activation": adaptive_activation}
        network_options = {key: value for key, value in options.items() if value is not None}
        if network_options:
            training = {**({} if training is None else _mapping(training, "training")), **network_options}
        description = {"coordinates": coordinates, "conditions": tuple(conditions),
                       "observations": tuple(observations), "regions": tuple(regions), "geometry": geometry,
                       "reference": reference}
        if fields is not None:
            description["fields"] = tuple(fields)
        for name, value in (("equations", equations), ("parameters", parameters), ("coefficients", coefficients), ("features", features),
                            ("hard_constraints", hard_constraints), ("training", training), ("operator", operator),
                            ("fokker_planck", fokker_planck), ("multifidelity", multifidelity), ("dgm", dgm), ("dae", dae),
                            ("train_generator", train_generator), ("validation_generator", validation_generator)):
            if value is not None:
                description[name] = value
        self.problem = replace(Problem.from_dict(description), additional_loss=additional_loss,
                               model=model, models=models, backend=backend)

    def fit(self, steps: int | None = None, *, resume: str | Path | None = None,
            warm_start: str | Path | MLP | DeepONet | MultiFidelity | DeepGalerkin | Solution | None = None,
            repeats: int | None = None, workers: int | None = None, seeds: Sequence[int] | None = None,
            executor: str | None = None, devices: Sequence[int] | None = None,
            stop_on_target: bool | None = None, **overrides) -> Solution | RepeatResult:
        """Fit with new or pretrained weights, or continue an earlier fit."""
        if steps is not None:
            overrides["steps"] = steps
        return solve(self.problem, resume=resume, warm_start=warm_start, repeats=repeats, workers=workers, seeds=seeds,
                     executor=executor, devices=devices, stop_on_target=stop_on_target, **overrides)

    def transfer(self, source: str | Path | MLP | Solution, **options) -> Solution | RepeatResult:
        """Freeze a dense source feature basis and solve a new affine problem in one CPU step."""
        return solve(self.problem, transfer=source, **options)

    def describe(self) -> dict:
        """Check sample sizes and return the input layout and sampling counts."""
        return validate_problem(self.problem)


def _sampling_plan(problem, cfg, geometry=None):
    if geometry is None:
        geometry = problem.geometry if problem.geometry is not None else Box(problem.bounds)
    _check_adaptive_quadrature(problem, cfg, geometry)

    def check(train, valid, domain, counts, label, **selection):
        if counts["train"]:
            _validate_generator(train, domain, counts["train"], f"{label} train_generator", **selection)
        _validate_generator(valid, domain, counts["validation"], f"{label} validation_generator", **selection)
        return counts

    interior = check(problem.train_generator, problem.validation_generator, geometry,
                     {"train": cfg["interior"] if problem.equations else 0, "validation": cfg["validation"]}, "interior")
    regions = {r.name: check(r.train_generator, r.validation_generator, r.geometry,
                             {"train": r.points or cfg["interior"], "validation": r.validation_points or cfg["validation"]},
                             f"region {r.name!r}") for r in problem.regions}
    conditions = {}
    for c in problem.conditions:
        if c.locations is not None:
            conditions[c.name] = {"train": len(c.locations), "validation": len(c.locations)}
        else:
            counts = {"train": c.points, "validation": c.validation_points or cfg["validation"]}
            conditions[c.name] = check(c.train_generator, c.validation_generator, geometry, counts, f"condition {c.name!r}",
                                       fixed=c.at, boundary=c.boundary)
    return {"interior": interior, "regions": regions, "conditions": conditions}


def validate_problem(problem: Problem | Mapping) -> dict:
    """Validate a problem and report its prediction order and samples without training."""
    parsed = problem if isinstance(problem, Problem) else Problem.from_dict(problem)
    _check_gradient_weighting(parsed, parsed.training)
    report = {"version": 1, "status": "valid", "coordinate_order": parsed.coordinates, "fields": parsed.fields,
              "conditions": [c.name for c in parsed.conditions], "sample_counts": _sampling_plan(parsed, parsed.training)}
    if parsed.parameters:
        report["parameter_order"] = parsed.parameters
    if parsed.operator is not None:
        report["operator"] = parsed.operator.report(parsed.parameters, parsed.training["adaptive_activation"])
    if parsed.multifidelity is not None:
        report["multifidelity"] = parsed.multifidelity.report()
    if parsed.dgm is not None:
        report["dgm"] = parsed.dgm.report()
    if parsed.dae is not None:
        report["dae"] = parsed.dae.report()
    activation = activation_schedule(parsed.training["activation"], len(parsed.training["hidden"]))
    if any(name != "tanh" for name in activation):
        report["activation"] = activation
    if parsed.operator is None and parsed.training.get("adaptive_activation") is not None:
        report["adaptive_activation"] = parsed.training["adaptive_activation"]
    if parsed.sde is not None:
        report["stochastic"] = parsed.sde.describe()
    quadrature = parsed.training.get("adaptive_quadrature")
    if quadrature is not None:
        report["adaptive_quadrature"] = asdict(quadrature)
    return report


def _reference_report(model, validation, problem, target):
    rel = None
    rms = None
    fields = None
    if problem.reference is not None:
        points = validation.points
        error = residual_values(model, points, tuple(field(i) - value for i, value in enumerate(problem.reference)))
        estimate = model.predict(points).astype(np.float64)
        delta = np.stack(error, axis=-1).astype(np.float64)
        if validation.weights is not None:
            scale = np.sqrt(len(points) * validation.weights)[:, None]
            estimate *= scale
            delta *= scale
        difference = float(np.linalg.norm(delta))
        exact = estimate - delta
        norm = float(np.linalg.norm(exact))
        rms = difference / math.sqrt(delta.size)
        if norm:
            rel = difference / norm
        fields = {}
        for i, label in enumerate(problem.fields):
            field_error = float(np.linalg.norm(delta[:, i]))
            field_norm = float(np.linalg.norm(exact[:, i]))
            fields[label] = {"rms": field_error / math.sqrt(len(estimate)),
                             "relative_l2": field_error / field_norm if field_norm else None}
    return {"field_errors": fields, "absolute_field_rms": rms, "relative_l2_error": rel, "accuracy_target": target,
            "target_met": None if target is None else rel is not None and rel <= target}


def _solve_one(problem, cfg, resume):
    train_seed, validation_seed = np.random.SeedSequence(cfg["seed"]).spawn(2)
    training = np.random.default_rng(train_seed)
    validating = np.random.default_rng(validation_seed)
    geometry = problem.geometry if problem.geometry is not None else Box(problem.bounds)
    sampling = _sampling_plan(problem, cfg, geometry)
    used_names = {t.name for t in (*problem.conditions, *problem.observations, *problem.regions)}
    name = "residual"
    while name in used_names:
        name = "_" + name
    regions = ((_Region(name, geometry, problem.equations, None, 1., problem.train_generator,
                        problem.validation_generator),) if problem.equations else ())
    regions += problem.regions
    terms = [r.term(r.points or cfg["interior"], training, cfg["sampling"], cfg["loss"]) for r in regions]
    for c in problem.conditions:
        terms.append(c.term(geometry, c.points, training, cfg["sampling"]))
    terms.extend(problem.observations)
    if problem.additional_loss is not None:
        from ._additional import additional_terms
        if cfg["optimizer"] == "readout" or cfg["devices"] is not None:
            raise ValueError("additional_loss requires single-device Adam or L-BFGS")
        if cfg["adaptive_quadrature"] or cfg["adaptive_weights"] in (True, "residual"):
            raise ValueError("additional_loss requires fixed batch size and objective-based loss weighting")
        points = terms[0].points if problem.equations else _draw(
            problem.train_generator, geometry, cfg["interior"], training,
            method=cfg["sampling"], label="train_generator").points
        terms.extend(additional_terms(problem.additional_loss, problem, points, used_names | {name},
                                      _InteriorLoss if problem.equations else Term, training=cfg))
    start = perf_counter()
    dimensions = len(problem.coordinates)
    feature_count = len(problem.feature_map.features) if problem.feature_map is not None else dimensions
    widths = (feature_count, *cfg["hidden"], len(problem.fields))
    operator = problem.operator
    multifidelity = problem.multifidelity
    model_type = MLP
    activation = activation_schedule(cfg["activation"], len(cfg["hidden"]))
    architecture = {"widths": widths, "activation": activation}
    if cfg["adaptive_activation"] is not None:
        architecture["adaptive_activation"] = cfg["adaptive_activation"]
    definition = {**architecture, "feature_map": problem.feature_map}
    if operator is not None:
        sensors = len(problem.parameters)
        model_type = DeepONet
        architecture = {"coordinates": dimensions - sensors, "sensors": sensors, "outputs": len(problem.fields),
                        "rank": operator.rank, "trunk_hidden": cfg["hidden"], "branch_hidden": operator.branch_hidden,
                        "branches": operator.branches, "trunk_activation": activation,
                        "branch_activation": operator.branch_activation}
        if cfg["adaptive_activation"] is not None:
            architecture["trunk_adaptive_activation"] = cfg["adaptive_activation"]
        if operator.branch_adaptive_activation is not None:
            architecture["branch_adaptive_activation"] = operator.branch_adaptive_activation
        definition = {**architecture, "trunk_features": problem.feature_map}
    if multifidelity is not None:
        model_type = MultiFidelity
        architecture = {"dimensions": dimensions, "fields_per_level": len(multifidelity.levels[0]),
                        "low_hidden": cfg["hidden"], "correction_hidden": multifidelity.correction_hidden,
                        "residual": multifidelity.residual, "trainable": multifidelity.trainable,
                        "low_activation": activation, "correction_activation": multifidelity.correction_activation}
        definition = {**architecture, "feature_map": problem.feature_map}
    if problem.dgm is not None:
        model_type = DeepGalerkin
        architecture = {"dimensions": dimensions, "outputs": len(problem.fields), **asdict(problem.dgm)}
        definition = {**architecture, "feature_map": problem.feature_map}
    module = None
    if problem.model is not None or problem.models is not None or problem.backend == "torch":
        from .nn import Module, _materialize
        from ._module import module_definition
        if operator or multifidelity or problem.dgm or cfg["devices"] or cfg["adaptive_activation"]:
            raise ValueError("custom models require a single device and define their own architecture")
        if problem.model is not None or problem.models is not None:
            module = _materialize(problem.model, problem.models, problem.fields, cfg["seed"], problem.backend)
        if problem.backend == "torch" or (problem.backend == "auto" and not isinstance(module, Module)):
            from ._torch_bridge import torch_definition
            if cfg["compile"]:
                raise ValueError("the PyTorch bridge uses eager autograd. Set compile=False")
            model_type, architecture, definition = torch_definition(
                module, widths, activation, problem.feature_map, cfg["seed"])
        else:
            model_type, architecture, definition = module_definition(
                module, feature_count, len(problem.fields), problem.feature_map)
    context = {"coordinates": list(problem.coordinates), "fields": list(problem.fields), "seed": cfg["seed"],
               "adaptive_every": cfg["adaptive_every"], "adaptive_weights": cfg["adaptive_weights"]}
    if not cfg["adaptive_sampling"]:
        context["adaptive_sampling"] = False
    if cfg["adaptive_weights"] == "minimax":
        context["adaptive_rate"] = cfg["adaptive_rate"] or .2
    quadrature = cfg["adaptive_quadrature"]
    quadrature_mappings = ()
    if quadrature is not None:
        context["adaptive_quadrature"] = asdict(quadrature)
        if quadrature.min_cells == 1:
            # This is the original single-cell policy stored in dev9 checkpoints.
            context["adaptive_quadrature"].pop("min_cells")
        quadrature_mappings = tuple(_quadrature_mapping(region.geometry) for region in regions)
        curved_geometry = {region.name: mapping.geometry for region, mapping in zip(regions, quadrature_mappings)
                           if mapping is not None}
        if curved_geometry:
            context["quadrature_geometry"] = curved_geometry
    dynamic_weights = (cfg["optimizer"] != "readout" and not cfg["adaptive_sampling"]
                       and bool(cfg["adaptive_weights"]))
    if resume is None:
        settings = {"device": cfg["device"], "dtype": cfg["dtype"], "seed": cfg["seed"],
                    "coefficients": dict(problem.coefficients), "hard_constraints": problem.hard_constraints}
        if "_initial_weights" in cfg:
            source_architecture, settings["parameters"] = cfg["_initial_weights"]
            expected = architecture
            if multifidelity is not None and isinstance(source_architecture, dict):
                # Pretrained weights can be reused with a different freeze policy.
                expected = {k: v for k, v in architecture.items() if k != "trainable"}
                source_architecture = {k: v for k, v in source_architecture.items() if k != "trainable"}
            if cfg.get("_transfer") and model_type is MLP:
                # The target may have a different number of fields from the training bundle.
                hidden = source_architecture["widths"][:-1]
                source_architecture = {**source_architecture, "widths": (*hidden, len(problem.fields))}
                i = 2 * (len(hidden) - 1)
                weights = settings["parameters"]
                settings["parameters"] = (*weights[:i], np.zeros((hidden[-1], len(problem.fields))),
                                          np.zeros(len(problem.fields)), *weights[i + 2:])
            if source_architecture != expected:
                raise ValueError(f"warm-start architecture {source_architecture} differs from {expected}")
        model = model_type(**definition, **settings)
        lr = cfg["lr"] if cfg["lr"] is not None else (.003 if cfg["optimizer"] == "adam" else 1.)
        trainer = Trainer(model, terms, lr=lr, compile=cfg["compile"], optimizer=cfg["optimizer"],
                          history_size=cfg["history_size"], line_search=cfg["line_search"],
                          lr_schedule=cfg["lr_schedule"], devices=cfg["devices"],
                          _dynamic_weights=dynamic_weights)
    else:
        trainer = Trainer.load(resume, terms, model=module, device=cfg["device"], dtype=cfg["dtype"], compile=cfg["compile"],
                               devices=cfg["devices"], restore_samples=cfg["adaptive_every"] is not None,
                               _dynamic_weights=dynamic_weights)
        model = trainer.model
        matches = isinstance(model, model_type) and model._architecture() == architecture
        if not matches or model.coefficient_names != tuple(name for name, _ in problem.coefficients):
            raise ValueError("checkpoint model architecture or coefficients differ from the problem")
        if ([item.to_spec(dimensions) for item in model.hard_constraints]
                != [item.to_spec(dimensions) for item in problem.hard_constraints]):
            raise ValueError("checkpoint hard constraints differ from the problem")
        if (model.feature_map.to_spec() if model.feature_map is not None else None) != (
                problem.feature_map.to_spec() if problem.feature_map is not None else None):
            raise ValueError("checkpoint features differ from the problem")
        if trainer.optimizer != cfg["optimizer"] or trainer.history_size != cfg["history_size"]:
            raise ValueError("checkpoint optimizer settings differ from the problem")
        if cfg["line_search"] is not None and trainer.line_search != cfg["line_search"]:
            raise ValueError("checkpoint line_search differs from the problem")
        if trainer._checkpoint_context is not None and trainer._checkpoint_context != context:
            raise ValueError("checkpoint coordinate order, fields, seed or adaptation settings differ from the problem")
        if cfg["lr"] is not None:
            trainer.lr = cfg["lr"]
        if cfg["lr_schedule"] is not None:
            trainer.lr_schedule = cfg["lr_schedule"]
    trainer._checkpoint_context = context
    trainer._fit_options = cfg["_fit_options"]
    initial_iteration = trainer.iteration

    def validation_batch():
        return _draw(problem.validation_generator, geometry, cfg["validation"], validating,
                     method=cfg["sampling"], label="validation_generator")

    validation = target = None
    if cfg["stop_on_target"]:
        validation = validation_batch()
        target = _FitTarget(lambda: _reference_report(model, validation, problem, cfg["accuracy_target"]))
    if cfg.get("_transfer"):
        initial_loss = trainer.loss()
        transfer_report = trainer._readout.transfer()
        trainer.iteration = 1
        history = [(1, initial_loss)]
    elif cfg["adaptive_every"] is not None:
        trainer._checkpoint_base_objective = objective_signature(terms)
        history = _adaptive_fit(trainer, cfg, regions, terms, target, quadrature_mappings=quadrature_mappings)
    else:
        history = trainer.fit(cfg["steps"], record_every=cfg["record_every"], callback=target)
    seconds = perf_counter() - start
    if validation is None:
        validation = validation_batch()
    xv = validation.points
    rms = _rms(residual_values(model, xv, problem.equations), validation.weights) if problem.equations else []
    region_rms = {}
    for region in problem.regions:
        batch = region.sample(sampling["regions"][region.name]["validation"], validating, cfg["sampling"], validation=True)
        region_rms[region.name] = _rms(residual_values(model, batch.points, region.equations), batch.weights)
    validation_terms = [c.term(geometry, sampling["conditions"][c.name]["validation"], validating, cfg["sampling"], validation=True)
                        for c in problem.conditions]
    boundary = {t.name: _term_rms(model, t) for t in validation_terms}
    fields = (target.result if target is not None
              else _reference_report(model, validation, problem, cfg["accuracy_target"]))
    updates = trainer.iteration - initial_iteration
    report = {"version": 1, "status": "completed", "device": model.backend.device, "dtype": model.backend.dtype_name,
              "coordinate_order": problem.coordinates, "fields": problem.fields,
              "execution_engine": trainer.execution_engine,
              "compile": trainer.compiled, "steps": updates, "seed": cfg["seed"], "training_seconds": seconds,
              "iterations": trainer.iteration, **trainer._optimizer_report(),
              "final_training_loss": trainer.loss(),
              "validation": {"points_per_term": cfg["validation"], "sample_counts": sampling,
                             "interior_rms": rms, "condition_rms": boundary, **fields}}
    if getattr(model, "_custom_module", False):
        report["backend"] = "torch" if getattr(model, "_torch_backend", False) else "native"
    if trainer.devices is not None:
        report["devices"] = list(trainer.devices)
    if target is not None:
        report.update(target.summary(cfg["steps"], updates))
    if problem.coefficients:
        report["coefficients"] = model.coefficients
    if trainer.optimizer == "readout":
        report["readout"] = {"accepted_steps": trainer._readout.accepted}
    if problem.parameters:
        report["parameter_order"] = problem.parameters
    if operator is not None:
        report["operator"] = operator.report(problem.parameters, cfg["adaptive_activation"])
        if cfg["adaptive_activation"] is not None or operator.branch_adaptive_activation is not None:
            report["operator"]["activation_scales"] = model.activation_scales
    if multifidelity is not None:
        report["multifidelity"] = multifidelity.report()
    if problem.dgm is not None:
        report["dgm"] = problem.dgm.report()
    if problem.dae is not None:
        report["dae"] = problem.dae.report()
    if any(name != "tanh" for name in activation):
        report["activation"] = activation
    if operator is None and cfg["adaptive_activation"] is not None:
        report["adaptive_activation"] = cfg["adaptive_activation"]
        report["activation_scales"] = model.activation_scales
    if problem.sde is not None:
        report["stochastic"] = problem.sde.describe()
    if resume is not None:
        report.update(initialization="checkpoint", resumed_from_iteration=initial_iteration)
    if cfg.get("_transfer"):
        report.update(initialization="one-shot-transfer", transfer=transfer_report)
    elif "_initial_weights" in cfg:
        report["initialization"] = "pretrained-weights"
    if region_rms:
        report["validation"]["region_rms"] = region_rms
    if cfg["adaptive_every"] is not None:
        weighting = cfg["adaptive_weights"]
        report["adaptation"] = {"every": cfg["adaptive_every"],
                                "weighting": "residual" if weighting is True else weighting,
                                "resampling": cfg["adaptive_sampling"],
                                "final_weights": {term.name: term.weight for term in trainer.terms}}
        if weighting == "minimax":
            report["adaptation"]["rate"] = context["adaptive_rate"]
        if quadrature is not None:
            report["adaptation"]["quadrature"] = {"settings": asdict(quadrature),
                                                  "last_refresh": trainer._checkpoint_adaptation}
    if problem.observations:
        report["observation_training_rms"] = {term.name: _rms(residual_values(model, term.points, term.residual))
                                               for term in problem.observations}
    if any(c.locations is not None for c in problem.conditions):
        report["validation"]["fixed_conditions"] = [c.name for c in problem.conditions if c.locations is not None]
    return Solution(model, report, tuple(history), trainer)


def example(name="poisson"):
    """Load a ready-to-run problem description shipped with the package."""
    if name not in EXAMPLES:
        raise ValueError(f"unknown example; choose from {', '.join(EXAMPLES)}")
    return json.loads(files("nexde").joinpath("data", name + ".json").read_text(encoding="utf-8"))


def problem_schema() -> dict:
    """Return a fresh copy of the versioned JSON Schema for problem dictionaries."""
    return json.loads(files("nexde").joinpath("data", "schema.json").read_text(encoding="utf-8"))
