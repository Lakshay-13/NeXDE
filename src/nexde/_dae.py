"""Lower semi-explicit DAEs into native pointwise residuals."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from numbers import Real
from types import MappingProxyType

import numpy as np

from .backend import Backend
from .expression import EquationGraph, Expr, _differentiate, coordinate, expression, field
from .formulation import Condition
from .jets import JetPlan


_SCALAR_OPERATIONS = frozenset({"add", "sub", "mul", "div", "pow", "neg", "sin", "cos", "exp", "log", "tanh",
                                "constant", "coordinate", "field", "coefficient"})


@dataclass(frozen=True)
class _DAEReport:
    differentiations: tuple[int, ...]
    initial: tuple[tuple[str, float], ...]
    algebraic: tuple[str, ...]
    hard_initial_fields: tuple[str, ...]
    estimated_algebraic_initial: bool

    def report(self):
        return {"index": 1 + max(self.differentiations), "constraint_differentiations": self.differentiations,
                "initial_values": dict(self.initial), "algebraic_fields": self.algebraic,
                "hard_initial_fields": self.hard_initial_fields, "estimated_algebraic_initial": self.estimated_algebraic_initial}


def _dae_fields(raw, declared):
    from .problem import _known_keys, _mapping, _name

    spec = _mapping(raw, "dae")
    _known_keys(spec, {"rates", "algebraic", "constraints", "initial", "algebraic_guess",
                       "max_differentiations", "consistency_tolerance"}, "dae")
    rates = _mapping(spec.get("rates"), "dae rates")
    algebraic = spec.get("algebraic")
    if (not isinstance(algebraic, Sequence) or isinstance(algebraic, (str, bytes))
            or not algebraic or not all(map(_name, algebraic))):
        raise ValueError("dae algebraic needs a nonempty array of field names")
    if not rates or not all(map(_name, rates)):
        raise ValueError("dae rates needs a named first-order rate for each differential field")
    names = (*rates, *algebraic)
    if len(set(names)) != len(names):
        raise ValueError("DAE differential and algebraic field names must be distinct")
    if declared is None:
        return names
    if (not isinstance(declared, (list, tuple)) or not all(map(_name, declared))
            or len(declared) != len(names) or set(declared) != set(names)):
        raise ValueError("fields must list every differential and algebraic DAE field exactly once")
    return tuple(declared)


def _dae_graph(expr, fields, coefficients, label):
    if not isinstance(expr, Expr):
        raise ValueError(f"{label} must be a scalar pointwise expression")
    graph = EquationGraph(expr)
    if any(not 0 <= component < len(fields) or partial for component, partial in graph.fields):
        raise ValueError(f"{label} must use undifferentiated declared fields. Put first derivatives in rates.")
    if set(graph.coefficients) - coefficients.keys():
        raise ValueError(f"{label} contains an undeclared trainable coefficient")
    if any(node.op not in _SCALAR_OPERATIONS or (node.op == "coordinate" and node.value != 0)
           or (node.op in {"constant", "pow"} and (not isinstance(node.value, Real) or not isfinite(node.value)))
           for node, _ in graph.nodes):
        raise ValueError(f"{label} must use scalar pointwise arithmetic over time and the declared fields")
    return graph


def _bind_initial(graph, start, fields, coefficients, backend, plan):
    graph.bind(np.array([[start]]), backend, plan, len(fields), tuple(coefficients), allow_fixed=True)
    return graph


def _consistent_algebraic(graphs, state, algebraic_ids, coefficients, tolerance):
    guess = state[algebraic_ids].copy()

    def evaluate(values, *, differentiate=False):
        state[algebraic_ids] = values
        jet = state.reshape(1, 1, -1)
        residual = np.empty(len(graphs))
        jacobian = np.zeros((len(graphs), len(state))) if differentiate else None
        with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
            for row, graph in enumerate(graphs):
                intermediates = graph.values(jet, coefficients)
                residual[row] = intermediates[graph.root].item()
                if differentiate:
                    for (derivative, component), gradient in graph.gradients(np.ones(1), intermediates):
                        if derivative is not None:
                            jacobian[row, component] += gradient.item()
        return residual, None if jacobian is None else jacobian[:, algebraic_ids]

    for _ in range(32):
        residual, jacobian = evaluate(guess, differentiate=True)
        if not (np.isfinite(residual).all() and np.isfinite(jacobian).all()):
            break
        error = np.linalg.norm(residual, ord=np.inf)
        if np.linalg.matrix_rank(jacobian) < len(algebraic_ids):
            raise ValueError("DAE algebraic Jacobian is singular at initialization. "
                             "Check the constraint system or supply another algebraic_guess.")
        if error <= tolerance:
            return
        update = np.linalg.solve(jacobian, residual)
        for factor in 0.5 ** np.arange(16):
            proposal = guess - factor * update
            trial, _ = evaluate(proposal)
            if np.isfinite(trial).all() and np.linalg.norm(trial, ord=np.inf) < error:
                guess = proposal
                break
        else:
            break
    raise ValueError("DAE could not find consistent algebraic initial values. "
                     "Supply a closer algebraic_guess and check the initial values and coefficient estimates.")


def _lower_dae(spec, axes, start, fields, coefficients, raw_hard):
    from .problem import _expressions, _mapping, _number, _parse, _positive_integer, _symbols

    algebraic = tuple(spec["algebraic"])
    differential = tuple(name for name in fields if name in spec["rates"])
    algebraic_ids = [fields.index(name) for name in algebraic]
    raw_initial = _mapping(spec.get("initial"), "dae initial")
    raw_guess = _mapping(spec.get("algebraic_guess", {}), "dae algebraic_guess")
    if raw_initial.keys() != set(differential):
        raise ValueError(f"dae initial must supply exactly the differential fields {differential}")
    if raw_guess.keys() - set(algebraic):
        raise ValueError(f"dae algebraic_guess accepts only the algebraic fields {algebraic}")
    limit = _positive_integer(spec.get("max_differentiations", 2), "dae max_differentiations", minimum=0)
    tolerance = _number(spec.get("consistency_tolerance", 1e-9), "dae consistency_tolerance")
    if tolerance <= 0:
        raise ValueError("dae consistency_tolerance must be positive")
    symbols = MappingProxyType(_symbols(axes, fields, coefficients, False))
    rates = {}
    for name in differential:
        raw = spec["rates"][name]
        raw = raw(symbols) if callable(raw) else raw
        label = f"dae rate for {name!r}"
        rate = (expression(_number(raw, label)) if type(raw) in (int, float)
                else _parse(raw, axes, fields, coefficients=coefficients))
        _dae_graph(rate, fields, coefficients, label)
        rates[fields.index(name)] = rate

    constraints = _expressions(spec.get("constraints"), "dae constraints", axes, fields, coefficients=coefficients)
    if len(constraints) != len(algebraic):
        raise ValueError("dae constraints must provide one scalar residual per algebraic field")
    invariants, terminal, differentiations = [], [], []
    for i, constraint in enumerate(constraints, 1):
        for order in range(limit + 1):
            graph = _dae_graph(constraint, fields, coefficients, f"dae constraint {i}")
            if any(component in algebraic_ids for component, _ in graph.fields):
                terminal.append((constraint, graph))
                differentiations.append(order)
                break
            if order == limit or not graph.fields:
                raise ValueError(f"DAE constraint {i} has no algebraic dependence after {order} differentiations")
            invariants.append((i, order, constraint, graph))
            constraint = _differentiate(constraint, 0, field_rates=rates)

    state = np.array([_number(raw_initial[name] if name in raw_initial else raw_guess.get(name, 0),
                              f"dae initial value for {name!r}") for name in fields])
    backend, plan = Backend(dtype="float64"), JetPlan.from_derivatives((), 1)
    coefficient_values = np.array(tuple(coefficients.values()))
    leading_graphs = [_bind_initial(graph, start, fields, coefficients, backend, plan) for _, graph in terminal]
    _consistent_algebraic(leading_graphs, state, algebraic_ids, coefficient_values, tolerance)
    runtime_initial = []
    jet = state.reshape(1, 1, -1)
    for index, order, constraint, graph in invariants:
        if graph.coefficients:
            runtime_initial.append(constraint)
        else:
            _bind_initial(graph, start, fields, coefficients, backend, plan)
            with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
                residual = graph.values(jet, coefficient_values)[graph.root].item()
            if not np.isfinite(residual) or abs(residual) > tolerance:
                raise ValueError(f"DAE initial data violate constraint {index} at derivative order {order} "
                                 f"(residual {residual:.3g})")

    learned_algebraic = any(graph.coefficients for _, graph in terminal)
    if learned_algebraic:
        runtime_initial.extend(constraint for constraint, _ in terminal)
    initial = tuple((name, float(value)) for name, value in zip(fields, state))
    hard = dict(_mapping(raw_hard, "hard_constraints"))
    exact = []
    for component, (name, value) in enumerate(initial):
        if learned_algebraic and name in algebraic:
            continue
        if name in hard:
            runtime_initial.append(field(component) - value)
        else:
            hard[name] = {"lift": value, "factor": coordinate(0) - start}
            exact.append(name)

    conditions = ((Condition.at_points([[start]], runtime_initial, name="dae-initial-consistency"),)
                  if runtime_initial else ())
    equations = tuple(field(component).d(0) - rate for component, rate in rates.items())
    equations += tuple(expr for _, _, expr, graph in invariants if graph.fields or graph.coefficients)
    equations += tuple(constraint for constraint, _ in terminal)
    report = _DAEReport(tuple(differentiations), initial, algebraic, tuple(exact), learned_algebraic)
    return equations, hard, conditions, report
