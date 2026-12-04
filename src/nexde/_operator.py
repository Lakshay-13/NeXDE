"""Coordinate derivatives and parameter pullbacks for separable operator networks."""

from dataclasses import dataclass

import numpy as np

from ._activation import bind_activations
from ._gpu_jets import gpu_activation
from .jets import JetPlan, forward, pullback


def _columns(array, axes, xp):
    first = axes[0]
    if axes == tuple(range(first, first + len(axes))):
        return array[:, first:first + len(axes)]
    return xp.stack([array[:, axis] for axis in axes], axis=1)


def _product(values):
    value, *remaining = values
    for factor in remaining:
        value = value * factor
    return value


def _accelerator(backend, platform, plan, has_hidden):
    return (gpu_activation(backend.xp, platform, plan.first_count, plan.pairs, plan.univariate_order)
            if has_hidden and platform and 1 < len(plan.keys) <= 16
            and (not plan.chain or plan.univariate_order) else None)


def _index(backend, index):
    xp = backend.xp
    if backend.kind == "torch":
        return xp.as_tensor(index, dtype=xp.int64, device=backend.device)
    return xp.array(index, dtype=xp.int32)


def _reused_rows(points, axes, column_array, backend):
    # A balanced grid has one equally sized reduction for each reused input.
    unique, inverse, counts = np.unique(points[:, axes], axis=0, return_inverse=True, return_counts=True)
    if counts[0] == 1 or not np.all(counts == counts[0]):
        return column_array, None, 1
    inverse = inverse.reshape(-1)
    return backend.array(unique), inverse, int(counts[0])


@dataclass(frozen=True)
class _Factor:
    inputs: object
    plan: JetPlan
    projected: tuple[int, ...]
    sources: tuple[tuple[int, ...], ...]
    parameters: slice
    accelerator: object
    activations: tuple
    index: object
    order: object
    copies: int


@dataclass(frozen=True)
class _Cartesian:
    """Index a full sensor-by-coordinate product while keeping the caller's row order."""

    shape: tuple[int, int]
    rows: object = None
    restore: object = None

    @classmethod
    def from_factors(cls, inverses, n, m, backend):
        coordinates, sensors = inverses
        if coordinates is None or sensors is None or len(coordinates) != n*m:
            return None
        positions = sensors.astype(np.int64)*m + coordinates
        if np.any(np.bincount(positions, minlength=n*m) != 1):
            return None
        if np.array_equal(positions, np.arange(n*m)):
            return cls((n, m))
        return cls((n, m), _index(backend, positions), _index(backend, np.argsort(positions)))


class OperatorJets:
    """Bind independently differentiated trunk and branch networks to a point cloud."""

    def __init__(self, model, points, plan, kernel_platform=None, *, reuse_rows=False):
        backend = model.backend
        self.xp = backend.xp
        self.outputs, self.rank = model.output_dimensions, model.rank
        self._scaling_model = model if model._scaled_factors else None
        self.factors = []
        inverses = []
        cursor = 0
        host_points = backend.host(points) if reuse_rows else None
        for axes, widths, feature_map, activations in model._factors:
            local_axes = {axis: index for index, axis in enumerate(axes)}
            keys = tuple(tuple(sorted(local_axes[axis] for axis in key if axis in local_axes))
                         for key in plan.keys)
            local = JetPlan.from_derivatives(keys, len(axes))
            indices = {key: i for i, key in enumerate(local.keys)}
            projected = tuple(indices[key] for key in keys)
            sources = tuple(tuple(i for i, index in enumerate(projected) if index == j)
                            for j in range(len(local.keys)))
            inputs = _columns(points, axes, self.xp)
            inverse, copies = None, 1
            if host_points is not None:
                inputs, inverse, copies = _reused_rows(host_points, axes, inputs, backend)
            inverses.append(inverse)
            index = _index(backend, inverse) if inverse is not None else None
            order = _index(backend, np.argsort(inverse, kind="stable")) if inverse is not None else None
            if feature_map is not None:
                inputs = feature_map.stack(inputs, local, backend)
            stop = cursor + 2 * (len(widths) - 1)
            accelerator = _accelerator(backend, kernel_platform, local, "tanh" in activations)
            bound_activations = bind_activations(activations, len(local.keys[-1]) + 1)
            self.factors.append(_Factor(inputs, local.with_activation_rules(bound_activations), projected, sources,
                                        slice(cursor, stop), accelerator, bound_activations, index, order, copies))
            cursor = stop
        self.factors = tuple(self.factors)
        self.cartesian = None
        if len(self.factors) == 2 and all(inverse is not None for inverse in inverses):
            trunk, branch = self.factors
            self.cartesian = _Cartesian.from_factors(inverses, branch.inputs.shape[-2], trunk.inputs.shape[-2], backend)
        backend.evaluate(tuple(array for factor in self.factors
                               for array in (factor.inputs, factor.index, factor.order) if array is not None))
        if self.cartesian is not None and self.cartesian.rows is not None:
            backend.evaluate(self.cartesian.rows, self.cartesian.restore)

    def forward(self, parameters, *, retain=True):
        raw = parameters if self._scaling_model is not None else None
        effective = parameters if raw is None else self._scaling_model._effective_parameters(raw)
        evaluations = tuple(forward(effective[f.parameters], f.inputs, f.plan, self.xp,
                                    retain=retain, accelerator=f.accelerator, activations=f.activations)
                            for f in self.factors)
        stored, tapes = zip(*evaluations)
        if self.cartesian is not None:
            return self._cartesian_forward(stored, effective[-1]), (stored, tapes, raw) if retain else None
        jets = tuple(value if factor.index is None else value[:, factor.index, :]
                     for value, factor in zip(stored, self.factors))
        rows = []
        for indices in zip(*(factor.projected for factor in self.factors)):
            product = _product([jet[index] for jet, index in zip(jets, indices)])
            rows.append(self.xp.sum(product.reshape(-1, self.outputs, self.rank), axis=-1))
        rows[0] = rows[0] + effective[-1]
        return self.xp.stack(rows), (jets, tapes, raw) if retain else None

    def pullback(self, adjoint, tape):
        jets, tapes, raw = tape
        gradients = (self._cartesian_pullback(adjoint, jets, tapes) if self.cartesian is not None else
                     self._direct_pullback(adjoint, jets, tapes))
        return gradients if raw is None else self._scaling_model._parameter_pullback(raw, gradients)

    def _direct_pullback(self, adjoint, jets, tapes):
        gradients = []
        adjoint = adjoint[..., None]
        for i, factor in enumerate(self.factors):
            others = tuple((other, jet) for j, (other, jet) in enumerate(zip(self.factors, jets)) if j != i)
            shape = jets[i].shape[1:]
            rows = []
            for sources in factor.sources:
                contributions = []
                for source in sources:
                    product = _product([jet[other.projected[source]] for other, jet in others])
                    contributions.append((product.reshape(-1, self.outputs, self.rank)
                                          * adjoint[source]).reshape(shape))
                rows.append(sum(contributions) if contributions else self.xp.zeros_like(jets[i][0]))
            directions = self.xp.stack(rows)
            if factor.order is not None:
                directions = directions[:, factor.order, :].reshape(len(rows), -1, factor.copies, shape[-1])
                directions = self.xp.sum(directions, axis=2)
            gradients.extend(pullback(directions, tapes[i], factor.plan, self.xp,
                                      accelerator=factor.accelerator))
        return (*gradients, self.xp.sum(adjoint[0, ..., 0], axis=0))

    def _cartesian_forward(self, stored, bias):
        xp = self.xp
        trunk, branch = (xp.swapaxes(jet.reshape(len(jet), -1, self.outputs, self.rank), 1, 2)
                         for jet in stored)
        trunk_index, branch_index = (f.projected for f in self.factors)
        fields = [xp.moveaxis(branch[b] @ xp.swapaxes(trunk[t], -1, -2), 0, -1).reshape(-1, self.outputs)
                  for t, b in zip(trunk_index, branch_index)]
        fields[0] = fields[0] + bias
        values = xp.stack(fields)
        return values if self.cartesian.rows is None else values[:, self.cartesian.rows, :]

    def _cartesian_pullback(self, adjoint, stored, tapes):
        xp = self.xp
        field_adjoint = adjoint if self.cartesian.restore is None else adjoint[:, self.cartesian.restore, :]
        direction = xp.moveaxis(field_adjoint.reshape(len(adjoint), *self.cartesian.shape, self.outputs), -1, 1)
        trunk, branch = (xp.swapaxes(jet.reshape(len(jet), -1, self.outputs, self.rank), 1, 2)
                         for jet in stored)
        trunk_factor, branch_factor = self.factors
        trunk_bars, branch_bars = [], []
        for index, (t, b) in enumerate(zip(trunk_factor.projected, branch_factor.projected)):
            bar = direction[index]
            trunk_bars.append(xp.swapaxes(bar, -1, -2) @ branch[b])
            branch_bars.append(bar @ trunk[t])
        gradients = []
        for factor, tape, bars, values in zip(self.factors, tapes, (trunk_bars, branch_bars), stored):
            result = xp.stack([sum(bars[index] for index in sources) if sources else xp.zeros_like(bars[0])
                               for sources in factor.sources])
            result = xp.swapaxes(result, 1, 2).reshape(values.shape)
            gradients.extend(pullback(result, tape, factor.plan, xp, accelerator=factor.accelerator))
        return (*gradients, xp.sum(adjoint[0], axis=0))


def predict_grid(model, coordinates, sensors):
    """Evaluate both sides once before contracting the feature rank."""
    backend, xp = model.backend, model.backend.xp
    parameters = model._effective_parameters(model.parameters)
    (_, trunk_widths, trunk_features, trunk_activations), *branches = model._factors
    plan = JetPlan.from_derivatives((), model.coordinates)
    inputs = coordinates if trunk_features is None else trunk_features.stack(coordinates, plan, backend)
    cursor = 2 * (len(trunk_widths) - 1)
    values, _ = forward(parameters[:cursor], inputs, plan, xp, retain=False,
                        activations=bind_activations(trunk_activations, 0))
    trunk_values = values.reshape(-1, model.output_dimensions, model.rank)
    branch_values = []
    for axes, widths, _, activations in branches:
        local = tuple(axis - model.coordinates for axis in axes)
        inputs = _columns(sensors, local, xp)
        plan = JetPlan.from_derivatives((), len(local))
        stop = cursor + 2 * (len(widths) - 1)
        values, _ = forward(parameters[cursor:stop], inputs, plan, xp, retain=False,
                            activations=bind_activations(activations, 0))
        branch_values.append(values.reshape(-1, model.output_dimensions, model.rank))
        cursor = stop
    readout = xp.swapaxes(_product(branch_values), 0, 1) @ xp.moveaxis(trunk_values, 0, -1)
    return xp.moveaxis(readout, 0, -1) + parameters[-1]
