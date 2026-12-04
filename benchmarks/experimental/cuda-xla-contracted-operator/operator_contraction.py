"""A constant scalar differential operator as a smaller derivative jet."""

from dataclasses import dataclass

import numpy as np

from nexde import MLP, Trainer, jets
from nexde._pointwise_mse import affine_tables


@dataclass(frozen=True)
class ContractedPlan:
    keys: tuple
    axes: tuple
    drift: tuple
    curvature: tuple

    @property
    def first_count(self):
        return len(self.axes)


@dataclass(frozen=True)
class ContractedGroup:
    plan: ContractedPlan
    stack: object
    xp: object
    offset: object
    value_scale: float
    weight: float

    @property
    def output_slots(self):
        operator_slot = len(self.plan.keys) - 1
        return (0, operator_slot) if self.value_scale else (operator_slot,)

    def loss_and_adjoint(self, jet, coefficients, weights):
        xp = self.xp
        residual = jet[-1, :, 0] + self.offset
        if self.value_scale:
            residual = residual + self.value_scale * jet[0, :, 0]
        direction = residual * (2 * self.weight / residual.shape[0])
        zero = xp.zeros_like(direction)
        value_bar = self.value_scale * direction if self.value_scale else zero
        adjoint = xp.stack((value_bar, *([zero] * self.plan.first_count), direction))[..., None]
        return self.weight * xp.mean(residual * residual), adjoint, None


def contract_group(group, backend):
    if group.stack.ndim != 2 or len(group.terms) != 1 or len(group.plan.keys[-1]) != 2:
        return None
    term, = group.terms
    if (term.components != 1 or len(term.graphs) != 1 or term.transform is not None
            or term.sample_weights is not None):
        return None
    tables = affine_tables(group.terms, group.ranges, backend)
    if tables is None:
        return None
    offsets, slopes, _, _ = tables
    scales = slopes[0, :, :, 0]
    if not np.all(scales == scales[:, :1]):
        return None
    factors = dict(zip(group.plan.keys, map(float, scales[:, 0]), strict=True))
    terms = tuple((axes, factor) for axes, factor in factors.items() if len(axes) == 2 and factor)
    if not terms:
        return None
    axes = tuple(sorted({axis for pair, _ in terms for axis in pair}))
    if len(axes) + 2 >= len(group.plan.keys):
        return None
    slots = {axis: index for index, axis in enumerate(axes, 1)}
    drift = tuple((key[0], factor) for key, factor in factors.items() if len(key) == 1 and factor)
    curvature = tuple((slots[i], slots[j], factor) for (i, j), factor in terms)
    keys = ((), *((axis,) for axis in axes), group.plan.keys[-1])
    plan = ContractedPlan(keys, axes, drift, curvature)
    offset = 0 if not np.any(offsets[0]) else backend.array(offsets[0])
    return ContractedGroup(plan, group.stack, backend.xp, offset, factors[()], term.weight)


def coordinate(value, weight, bias, plan, xp):
    if bias is not None:
        value = value + bias
    first = [xp.broadcast_to(weight[axis], value.shape) for axis in plan.axes]
    operator = (xp.broadcast_to(sum(factor * weight[axis] for axis, factor in plan.drift), value.shape)
                if plan.drift else xp.zeros_like(value))
    return xp.stack((value, *first, operator))


def activate(stack, plan, xp):
    value = xp.tanh(stack[0])
    first = 1 - value * value
    second = -2 * value * first
    quadratic = sum(factor * stack[i] * stack[j] for i, j, factor in plan.curvature)
    operator = first * stack[-1] + second * quadratic
    fields = (value, *(first * stack[i] for i in range(1, len(plan.axes) + 1)), operator)
    return xp.stack(fields), (value, first, quadratic)


def reverse(stack, tape, adjoint, plan, xp):
    value, first, quadratic = tape
    second = -2 * value * first
    third = (6 * value * value - 2) * first
    operator_bar = adjoint[-1]
    value_bar = first * adjoint[0] + operator_bar * (second * stack[-1] + third * quadratic)
    first_bars = [first * adjoint[k] for k in range(1, len(plan.axes) + 1)]
    for k in range(1, len(plan.axes) + 1):
        value_bar = value_bar + second * stack[k] * adjoint[k]
    operator_slope_bar = second * operator_bar
    for i, j, factor in plan.curvature:
        first_bars[i - 1] = first_bars[i - 1] + factor * operator_slope_bar * stack[j]
        first_bars[j - 1] = first_bars[j - 1] + factor * operator_slope_bar * stack[i]
    return xp.stack((value_bar, *first_bars, first * operator_bar))


def install_contraction(mark):
    original_coordinate, original_hidden = jets._coordinate_jet, jets.hidden
    original_reverse, original_slopes = jets.hidden_pullback, jets._add_coordinate_slopes
    original_bind, original_gradient = Trainer._bind_terms, Trainer._loss_and_gradient

    def coordinate_jet(value, weight, bias, plan, xp):
        if isinstance(plan, ContractedPlan):
            return coordinate(value, weight, bias, plan, xp)
        return original_coordinate(value, weight, bias, plan, xp)

    def hidden(stack, plan, xp, name="tanh", *, retain=True):
        if isinstance(plan, ContractedPlan):
            return activate(stack, plan, xp)
        return original_hidden(stack, plan, xp, name, retain=retain)

    def hidden_pullback(stack, activation, adjoint, plan, xp):
        if isinstance(plan, ContractedPlan):
            return reverse(stack, activation, adjoint, plan, xp)
        return original_reverse(stack, activation, adjoint, plan, xp)

    def coordinate_slopes(gradient, adjoints, plans, xp):
        gradient = original_slopes(gradient, adjoints, plans, xp)
        for adjoint, plan in zip(adjoints, plans, strict=True):
            if isinstance(plan, ContractedPlan) and plan.drift:
                bar = xp.sum(adjoint[-1], axis=0)
                drift = dict(plan.drift)
                gradient = xp.stack([row + drift[axis] * bar if axis in drift else row
                                     for axis, row in enumerate(gradient)])
        return gradient

    def bind(trainer, terms):
        original_bind(trainer, terms)
        trainer._contracted_objective = None
        if (not trainer._grouped_affines or trainer._dynamic_weights or trainer._adaptive_activation is not None
                or type(trainer.model) is not MLP or trainer.model.output_dimensions != 1):
            return
        derivative_groups = [group for group in trainer.groups if group.plan.first_count]
        if len(derivative_groups) != 1:
            return
        target, = derivative_groups
        if target.stack.shape[0] < 4096:
            return
        with trainer.backend.scope():
            new = contract_group(target, trainer.backend)
        if new is None:
            return
        trainer._contracted_objective = tuple(new if group is target else group for group in trainer.groups)
        mark(target, new)

    def loss_and_gradient(trainer, parameters, weights=None):
        groups = getattr(trainer, "_contracted_objective", None)
        if groups is None:
            return original_gradient(trainer, parameters, weights)
        original = trainer.groups
        trainer.groups = groups
        try:
            return original_gradient(trainer, parameters, weights)
        finally:
            trainer.groups = original

    jets._coordinate_jet, jets.hidden = coordinate_jet, hidden
    jets.hidden_pullback, jets._add_coordinate_slopes = hidden_pullback, coordinate_slopes
    Trainer._bind_terms, Trainer._loss_and_gradient = bind, loss_and_gradient
