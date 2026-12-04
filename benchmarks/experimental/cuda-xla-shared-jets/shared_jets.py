"""Experimental shared derivative plan for a large fixed scalar objective."""

from dataclasses import dataclass
from itertools import chain

import numpy as np

from nexde import MLP, Trainer
from nexde._readout import _affine_residual
from nexde.expression import EquationGraph, TENSOR_NODES, _ROW_OPERATORS
from nexde.jets import JetPlan
from nexde.solver import _PreparedTerm, _TermGroup, _point_array


@dataclass(frozen=True)
class SharedGroup:
    group: _TermGroup
    ordinary_rows: int
    combined_rows: int


def _local_plan(term, dimensions):
    if (not isinstance(term.points, np.ndarray) or term.points.ndim != 2 or term.paired
            or term.normals is not None or term.loss != "mse" or term.sample_weights is not None):
        return None
    expressions = term.residual if isinstance(term.residual, (list, tuple)) else (term.residual,)
    graphs = tuple(EquationGraph(residual) for residual in expressions)
    for graph in graphs:
        if graph.result_shape or graph.coefficients or any(
                node.op in _ROW_OPERATORS or node.op in TENSOR_NODES or node.op == "custom" for node, _ in graph.nodes):
            return None
        graph.active = []
        for node, args in graph.nodes:
            graph.active.append(node.op == "field" or any(graph.active[i] for i in args))
        if not _affine_residual(graph):
            return None
    return JetPlan.from_derivatives((axes for graph in graphs for _, axes in graph.fields), dimensions)


def make_shared_group(trainer, terms):
    model = trainer.model
    if (type(model) is not MLP or not model._has_hidden or model.output_dimensions != 1
            or model.coefficient_names or model.feature_map is not None or model.hard_constraints
            or trainer._dynamic_weights or any(name != "tanh" for name in model.activations) or len(terms) < 2):
        return None
    if not any(isinstance(term.points, np.ndarray) and term.points.ndim == 2 and term.points.shape[0] >= 4096
               for term in terms):
        return None
    plans = tuple(_local_plan(term, model.input_dimensions) for term in terms)
    if any(plan is None for plan in plans) or len(set(plans)) < 2:
        return None
    union = JetPlan.from_derivatives(chain.from_iterable(plan.keys for plan in plans), model.input_dimensions)
    ordinary_rows = sum(len(term.points) * len(plan.keys) for term, plan in zip(terms, plans, strict=True))
    combined_rows = sum(len(term.points) for term in terms) * len(union.keys)
    if 4 * combined_rows > 5 * ordinary_rows:
        return None
    backend = trainer.backend
    with backend.scope():
        prepared = []
        for index, term in enumerate(terms):
            points = _point_array(term.points, backend, model.input_dimensions)
            fitted = _PreparedTerm(term, model, grid_data=(points, union))
            fitted.weight_index = index
            prepared.append(fitted)
        group = _TermGroup(union, prepared, backend, activations=model.activations,
                           coordinate_reduction=trainer._cuda_xla_adam and backend.dtype_name == "float32")
    return SharedGroup(group, ordinary_rows, combined_rows)


def install_shared_plan(mark):
    original = Trainer._prepare_terms

    def prepare(trainer, terms):
        terms = tuple(terms)
        if trainer._cuda_xla_adam:
            result = make_shared_group(trainer, terms)
            if result is not None:
                mark(result)
                return terms, (result.group,)
        return original(trainer, terms)

    Trainer._prepare_terms = prepare
