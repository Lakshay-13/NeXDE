"""Bind differentiable Python objectives to the existing collocation term machinery."""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np

from .autograd import Tensor, _Program, _order, _signature, _tracing, grad, stack
from .expression import Expr, coefficient, coordinate, field, tensor
from .losses import Loss


class LossContext:
    """Tensor views of the current interior batch, in declared field and coordinate order."""

    def __init__(self, problem, rows):
        self._axes = problem.coordinates
        self._inputs = {}
        self._rows = rows
        self.fields = {k: self._input(field(i)) for i, k in enumerate(problem.fields)}
        self.coords = {k: self._input(coordinate(i)) for i, k in enumerate(self._axes)}
        self.coefficients = {k: self._input(coefficient(k))[0] for k, _ in problem.coefficients}
        self._equations = problem.equations
        self._partials = {}

    def _input(self, expr):
        value = Tensor(np.ones(self._rows))
        self._inputs[value] = expr
        return value

    @property
    def residuals(self) -> Tensor:
        """Point-by-equation residual matrix, before applying loss functions or weights."""
        if not self._equations or not all(isinstance(expr, Expr) for expr in self._equations):
            raise ValueError("ctx.residuals requires scalar interior equations")
        if not hasattr(self, "_residuals"):
            self._residuals = stack([self._input(expr) for expr in self._equations], axis=1)
        return self._residuals

    def derivative(self, value: str | Tensor, *axes: str) -> Tensor:
        """Request a coordinate partial of a named field or one of its derivatives."""
        if isinstance(value, str):
            value = self.fields[value]
        if not axes or value not in self._inputs or self._inputs[value].op != "field":
            raise ValueError("derivative needs a field and one or more coordinate names")
        if any(axis not in self._axes for axis in axes):
            raise ValueError(f"unknown derivative coordinate, expected names from {self._axes}")
        expr = self._inputs[value].d(*(self._axes.index(axis) for axis in axes))
        if expr.value not in self._partials:
            self._partials[expr.value] = self._input(expr)
        return self._partials[expr.value]

    @staticmethod
    def mean(value: Tensor) -> Tensor:
        return value.mean()


class _Objective:
    def __init__(self, inputs, output):
        self.inputs = inputs
        self.output = output

    def bind(self, backend):
        with _tracing():
            derivatives = grad(self.output, self.inputs, create_graph=True)
        program = _Program(self.inputs, (self.output, *derivatives), backend)
        width = len(self.inputs)

        def evaluate(residual, xp):
            channels = residual.reshape(-1, width)
            loss, *bars = program(*(channels[:, i] for i in range(width)))
            return loss, xp.stack(bars, axis=1).reshape(-1)

        return evaluate

    def __call__(self, residual, xp):
        raise RuntimeError("additional_loss needs to be bound to the training backend")


def additional_terms(callbacks, problem, points, used_names, term_type):
    if callable(callbacks):
        callbacks = {"additional_loss": callbacks}
    if not isinstance(callbacks, Mapping) or not callbacks:
        raise TypeError("additional_loss needs a function or a nonempty mapping of names to functions")
    for name, fn in callbacks.items():
        if not isinstance(name, str) or not name or name in used_names or not isinstance(fn, Callable):
            raise ValueError("each additional_loss needs a unique nonempty term name and callable")
        ctx = LossContext(problem, len(points))
        with _tracing():
            loss = fn(ctx)
        if not isinstance(loss, Tensor) or loss.ndim != 0:
            raise ValueError(f"additional_loss {name!r} must return one differentiable scalar, e.g. (u**2).mean()")
        used = set(_order((loss,)))
        inputs = tuple(x for x in ctx._inputs if x in used)
        exprs = [ctx._inputs[x] for x in inputs]
        if not any(expr.op != "coordinate" for expr in exprs):
            raise ValueError(f"additional_loss {name!r} must depend on a field, residual or fitted coefficient")
        objective = _Objective(inputs, loss)
        yield term_type(points, tensor(exprs), name=name, loss=Loss(name + ":" + _signature(inputs, (loss,)), objective))


def bind_loss(loss, backend):
    if isinstance(loss, Loss) and isinstance(loss.value_and_gradient, _Objective):
        return Loss(loss.name, loss.value_and_gradient.bind(backend))
    return loss
