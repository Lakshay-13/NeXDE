"""Coordinate jets for networks with learned corrections between fidelities."""

from dataclasses import replace

import numpy as np

from ._activation import bind_activations
from ._operator import _accelerator
from .constraints import BoundConstraints
from .jets import forward, pullback


class MultiFidelityJets:
    def __init__(self, model, points, plan, kernel_platform=None, *, counts=None):
        backend = model.backend
        self.xp = backend.xp
        self.width, self.residual = model.fields_per_level, model.residual
        self.base = model._base
        self.counts = (len(points),)*model.levels if counts is None else counts
        self.stages = model._stages[:len(self.counts)-1]
        self.trainable = model.trainable
        self.inputs = (points if model.feature_map is None else model.feature_map.stack(points, plan, backend))
        self.coordinates = None
        if self.stages:
            fine_points = points[:self.counts[1]]
            if self.inputs.ndim == 3:
                self.coordinates = self.inputs[:, :len(fine_points)]
            elif not plan.first_count:
                self.coordinates = fine_points[None, ...]
            else:
                identity = backend.array(np.eye(points.shape[1]))
                slopes = [self.xp.broadcast_to(identity[axes[0]], fine_points.shape)
                          for axes in plan.keys[1:1+plan.first_count]]
                zero = self.xp.zeros_like(fine_points)
                self.coordinates = self.xp.stack([fine_points, *slopes, *([zero] * (len(plan.keys)-1-len(slopes)))])
        order = len(plan.keys[-1]) + 1
        self.base_activations = bind_activations(model.low_activations, order)
        self.stage_activations = tuple(bind_activations(names, order)
                                       for names in model.correction_activations[:len(self.stages)])
        self.plan = plan.with_activation_rules((*self.base_activations,
                                                *(name for stage in self.stage_activations for name in stage)))
        self.base_accelerator = _accelerator(backend, kernel_platform, plan, "tanh" in self.base_activations)
        self.stage_accelerators = tuple(_accelerator(backend, kernel_platform, plan, "tanh" in activations)
                                       for activations in self.stage_activations)
        self.zero_bias = backend.array(np.zeros(self.width)) if self.stages else None
        transforms = [[] for _ in range(len(self.stages)+1)]
        for constraint in model.hard_constraints:
            level, component = divmod(constraint.component, self.width)
            if level < len(transforms):
                transforms[level].append(replace(constraint, component=component))
        self.transforms = tuple(BoundConstraints(items, points[:count], plan, backend) if items else None
                                for items, count in zip(transforms, self.counts))
        backend.evaluate(*(x for x in (self.inputs, self.coordinates, self.zero_bias) if x is not None))

    def forward(self, parameters, *, retain=True):
        values, tape = self.forward_levels(parameters, retain=retain)
        return (values[0] if len(values) == 1 else self.xp.concatenate(values, axis=-1)), tape

    def forward_levels(self, parameters, *, retain=True):
        xp, plan = self.xp, self.plan
        base, base_tape = forward(parameters[self.base], self.inputs, plan, xp, retain=retain,
                                  accelerator=self.base_accelerator, activations=self.base_activations)
        transform = self.transforms[0]
        values = [base if transform is None else transform.forward(base)]
        tapes = []
        for (linear, nonlinear, gate_index), accelerator, activations, transform, count in zip(
                self.stages, self.stage_accelerators, self.stage_activations, self.transforms[1:], self.counts[1:]):
            previous = values[-1][:, :count]
            inputs = xp.concatenate((self.coordinates[:, :count], previous), axis=-1)
            affine, affine_tape = forward(parameters[linear], inputs, plan, xp, retain=retain)
            correction, correction_tape = forward((*parameters[nonlinear], self.zero_bias), inputs, plan, xp,
                                                   retain=retain, accelerator=accelerator, activations=activations)
            gates = xp.tanh(parameters[gate_index])
            if self.residual:
                value = previous + .1 * (gates[0] * affine + gates[1] * correction)
            else:
                value = affine + gates[0] * correction
            values.append(value if transform is None else transform.forward(value))
            if retain:
                tapes.append((affine, correction, affine_tape, correction_tape, gates))
        return tuple(values), (parameters, base_tape, tapes) if retain else None

    def pullback(self, adjoint, tape):
        directions = tuple(adjoint[..., i*self.width:(i+1)*self.width] for i in range(len(self.counts)))
        return self.pullback_levels(directions, tape)

    def pullback_levels(self, directions, tape):
        parameters, base_tape, tapes = tape
        xp, plan = self.xp, self.plan
        gradients = [None] * len(parameters)
        propagated = None
        for i in range(len(self.stages)-1, -1, -1):
            linear, nonlinear, gate_index = self.stages[i]
            affine, correction, affine_tape, correction_tape, gates = tapes[i]
            direction = self._accumulate(directions[i+1], propagated)
            transform = self.transforms[i+1]
            if transform is not None:
                direction = transform.pullback(direction)
            if self.residual:
                affine_bar, correction_bar = (.1 * gate * direction for gate in (gates[0], gates[1]))
                gate_bar = .1 * xp.stack((xp.sum(affine * direction), xp.sum(correction * direction)))
            else:
                affine_bar, correction_bar = direction, gates[0] * direction
                gate_bar = xp.sum(correction * direction)[None]
            affine_gradient, affine_input = pullback(affine_bar, affine_tape, plan, xp, input_adjoint=True)
            correction_gradient, correction_input = pullback(correction_bar, correction_tape, plan, xp,
                                                              accelerator=self.stage_accelerators[i],
                                                              input_adjoint=True)
            if self.trainable[i+1]:
                gradients[linear] = affine_gradient
                gradients[nonlinear] = correction_gradient[:-1]
                gradients[gate_index] = (1-gates*gates) * gate_bar
            propagated = affine_input[..., -self.width:] + correction_input[..., -self.width:]
            if self.residual:
                propagated = propagated + direction
        if self.trainable[0]:
            direction = self._accumulate(directions[0], propagated)
            if self.transforms[0] is not None:
                direction = self.transforms[0].pullback(direction)
            gradients[self.base] = pullback(direction, base_tape, plan, xp, accelerator=self.base_accelerator)
        return tuple(xp.zeros_like(param) if gradient is None else gradient
                     for param, gradient in zip(parameters, gradients))

    def _accumulate(self, adjoint, propagated):
        if propagated is None:
            return adjoint
        count = propagated.shape[1]
        if adjoint.shape[1] == count:
            return adjoint + propagated
        return self.xp.concatenate((adjoint[:, :count]+propagated, adjoint[:, count:]), axis=1)
