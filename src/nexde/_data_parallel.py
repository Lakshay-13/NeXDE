"""Shard collocation rows and reduce a single fit's objective and gradients."""

from collections.abc import Sequence
from copy import copy
from dataclasses import replace
import math

import numpy as np

from ._fourier import FourierJets
from ._meshgraph import MeshShardJets
from ._multifidelity import MultiFidelityJets
from ._operator import OperatorJets
from .losses import Loss


def data_parallel_devices(devices, *, device, compile, optimizer):
    if devices is None:
        return None
    if isinstance(devices, np.ndarray) and devices.ndim == 1:
        devices = devices.tolist()
    if (not isinstance(devices, Sequence) or isinstance(devices, (str, bytes)) or len(devices) < 2
            or any(type(index) is not int or index < 0 for index in devices) or len(set(devices)) != len(devices)):
        raise ValueError("devices must contain at least two distinct nonnegative integer ordinals")
    family, _, ordinal = device.partition(":")
    if family not in ("cpu-xla", "cuda-xla"):
        raise ValueError("devices requires device='cpu-xla' or device='cuda-xla'")
    if int(ordinal or 0) not in devices:
        raise ValueError("devices must include the primary device ordinal")
    if compile is False or optimizer not in ("adam", "lbfgs"):
        raise ValueError("devices requires compiled Adam or L-BFGS training")
    return tuple(devices)


def _bound_rows(values, add):
    return tuple((value, None) if value is None or value.ndim == 0 else (None, add(value, 0)) for value in values)


def _local_rows(values, arrays):
    return tuple(value if index is None else arrays[index] for value, index in values)


def _shard_transform(transform, add):
    if transform is None:
        return lambda arrays: None
    bound = tuple((component, _bound_rows(lift, add), _bound_rows(factor, add), outputs)
                  for component, (lift, factor, outputs) in transform.constraints.items())

    def local(arrays):
        result = copy(transform)
        result.constraints = {component: (_local_rows(lift, arrays), _local_rows(factor, arrays), outputs)
                              for component, lift, factor, outputs in bound}
        return result

    return local


def _additive_loss(term, rows):
    return not isinstance(term.loss_function, Loss) and not any(
            graph.maps or graph.tensors or graph.row_counts[graph.root] != rows
            or any(node.op == "custom" for node, _ in graph.nodes)
            or (samples is not None and samples.shape != (rows,))
            for graph, samples, _ in term.objectives)


def _pointwise_loss(term, rows, local_rows, add, dtype):
    """Keep additive scalar losses local, with the full objective's normalization."""
    mass = term.sample_weights
    if mass is None:
        mass = np.full(rows, 1 / rows, dtype=dtype)
    mass_index = add(mass, 0, zero=True)
    fixed_values = tuple(_bound_rows(graph.fixed, add) for graph in term.graphs)
    transform = _shard_transform(term.transform, add)

    def evaluate(jets, coefficients, weights, arrays):
        local = copy(term)
        local.transform = transform(arrays)
        objectives = []
        for (graph, _, scale), fixed in zip(term.objectives, fixed_values):
            bound = copy(graph)
            bound.fixed = _local_rows(fixed, arrays)
            bound.row_counts = [None if count is None else local_rows for count in graph.row_counts]
            objectives.append((bound, arrays[mass_index], scale))
        local.objectives = tuple(objectives)
        weight = None if weights is None else weights[term.weight_index]
        return local.loss_and_adjoint(jets, coefficients, weight)

    return evaluate


def _mesh_tape_layout(jax, operator, parameters):
    _, tape = jax.eval_shape(operator.forward, parameters)
    leaves, tree = jax.tree_util.tree_flatten(tape)
    ends = tuple(map(int, np.cumsum([0, *(math.prod(leaf.shape) for leaf in leaves)])))
    return leaves, tree, ends


def _mesh_jet_branches(jax, xp, operator, rows, layout, max_rows, max_tape):
    leaves, tree, ends = layout

    def forward(parameters):
        jets, tape = operator.forward(parameters)
        flat = xp.concatenate([block.reshape(-1) for block in jax.tree_util.tree_leaves(tape)])
        return xp.pad(jets, ((0, 0), (0, max_rows-rows), (0, 0))), xp.pad(flat, (0, max_tape-ends[-1]))

    def pullback(adjoint, flat):
        blocks = [flat[a:b].reshape(leaf.shape).astype(leaf.dtype)
                  for leaf, a, b in zip(leaves, ends[:-1], ends[1:], strict=True)]
        return operator.pullback(adjoint[:, :rows], jax.tree_util.tree_unflatten(tree, blocks))

    return forward, pullback


class DataParallel:
    axis = "collocation"

    def __init__(self, backend, ordinals):
        self.backend = backend
        self.jax = backend.jax
        self.size = len(ordinals)
        sharding = self.jax.sharding
        platform = "cpu" if backend.device == "cpu-xla" else "cuda"
        visible = self.jax.local_devices(backend=platform)
        if not 0 <= max(ordinals) < len(visible):
            hint = (" Set XLA_FLAGS=--xla_force_host_platform_device_count=N before importing JAX for a logical CPU test."
                    if platform == "cpu" else " Check CUDA_VISIBLE_DEVICES.")
            raise ValueError(f"requested devices {ordinals}, but only {len(visible)} local {platform.upper()} "
                             f"XLA device(s) are visible.{hint}")
        selected = tuple(visible[index] for index in ordinals)
        if backend.jax_device not in selected:
            raise ValueError("the primary XLA device must be local and included in devices")
        self.mesh = sharding.Mesh(np.asarray(selected), (self.axis,))
        self.replicated = sharding.NamedSharding(self.mesh, sharding.PartitionSpec())

    def _shard_rows(self, array, axis, padding, *, zero=False):
        spec = [None] * array.ndim
        spec[axis] = self.axis
        spec = self.jax.sharding.PartitionSpec(*spec)
        if padding:
            widths = [(0, 0)] * array.ndim
            widths[axis] = (0, padding)
            array = np.pad(self.backend.host(array), widths, mode="constant" if zero else "edge")
        sharding = self.jax.sharding.NamedSharding(self.mesh, spec)
        return self.jax.device_put(array, sharding), spec

    def _bind_group(self, group):
        if isinstance(group.operator, MeshShardJets):
            return self._bind_mesh_group(group), (), ()
        if isinstance(group.operator, FourierJets):
            return self._bind_fourier_group(group)
        rows = group.stack.shape[-2]
        local_rows = (rows + self.size - 1) // self.size
        padding = local_rows * self.size - rows
        batches = []

        def add(array, axis, *, zero=False):
            batches.append(self._shard_rows(array, axis, padding, zero=zero))
            return len(batches) - 1

        operator = group.operator
        if isinstance(operator, OperatorJets):
            factors = tuple(add(factor.inputs, -2) for factor in operator.factors)
        else:
            inputs = add(group.stack if operator is None else operator.inputs, -2)
        if isinstance(operator, MultiFidelityJets):
            coordinates = None if operator.coordinates is None else add(operator.coordinates, -2)
            transforms = tuple(_shard_transform(transform, add) for transform in operator.transforms)
        pointwise = None
        if len(group.terms) == 1 and _additive_loss(group.terms[0], rows):
            pointwise = _pointwise_loss(group.terms[0], rows, local_rows, add, self.backend.dtype_name)

        xp, lax = self.backend.xp, self.jax.lax

        def evaluate(parameters, coefficients, weights, rank, arrays):
            local = copy(group)
            if operator is None:
                local.stack = arrays[inputs]
            else:
                local.operator = copy(operator)
                if isinstance(operator, OperatorJets):
                    local.operator.factors = tuple(replace(factor, inputs=arrays[index])
                                                   for factor, index in zip(operator.factors, factors))
                else:
                    local.operator.inputs = arrays[inputs]
                if isinstance(operator, MultiFidelityJets):
                    local.operator.counts = (local_rows,) * len(operator.counts)
                    local.operator.coordinates = None if coordinates is None else arrays[coordinates]
                    local.operator.transforms = tuple(transform(arrays) for transform in transforms)
            jets, tape = local._forward_jets(parameters)
            if pointwise is not None:
                loss, adjoint, coefficient_bar = pointwise(jets, coefficients, weights, arrays)
            else:
                # Row-coupled losses see the original, unpadded cloud. Only
                # output jets cross devices. Each replica retains its own tape.
                full = lax.all_gather(jets, self.axis, axis=1, tiled=True)[:, :rows]
                loss, adjoint, coefficient_bar = group.loss_and_adjoint(full, coefficients, weights)
                loss = xp.where(rank == 0, loss, 0)
                if coefficients is not None:
                    coefficient_bar = xp.where(rank == 0, coefficient_bar, 0)
                if padding:
                    adjoint = xp.pad(adjoint, ((0, 0), (0, padding), (0, 0)))
                adjoint = lax.dynamic_slice_in_dim(adjoint, rank * local_rows, local_rows, axis=1)
            gradients = local._pullback_jets(adjoint, tape)
            if coefficients is not None:
                gradients = (*gradients, coefficient_bar)
            return loss, gradients

        arrays, specs = zip(*batches)
        return evaluate, arrays, specs

    def _bind_fourier_group(self, group):
        operator = group.operator
        samples = operator.shape[0]
        if samples < self.size:
            raise ValueError(f"sharing a Fourier fit across {self.size} devices needs at least "
                             f"{self.size} complete input grids, got {samples}")
        xp, lax = self.backend.xp, self.jax.lax
        grid_size = math.prod(operator.shape[1:])
        rows = samples * grid_size
        per_device, remainder = divmod(samples, self.size)
        local_count = per_device + bool(remainder)
        local_rows = local_count * grid_size
        if remainder:
            complete = np.array_split(np.arange(samples), self.size)
            # Repeat a valid whole grid so padded inputs stay inside the physical domain.
            grid_indices = np.stack([np.pad(part, (0, local_count-len(part)), mode="edge") for part in complete])
            real_grids = np.arange(local_count) < np.array([len(part) for part in complete])[:, None]
            indices = (grid_indices[..., None] * grid_size + np.arange(grid_size)).reshape(self.size, local_rows)
            real = np.repeat(real_grids, grid_size, axis=1)
            order = np.flatnonzero(real.ravel())
        batches = []

        def add(array, axis, *, grids=False, zero=False):
            if remainder:
                take = grid_indices if grids else indices
                array = np.take(self.backend.host(array), take.ravel(), axis=axis)
                if zero:
                    shape = [1] * array.ndim
                    shape[axis] = array.shape[axis]
                    array = np.where((real_grids if grids else real).reshape(shape), array, 0)
            batches.append(self._shard_rows(array, axis, 0))
            return len(batches) - 1

        inputs = add(operator.inputs, 0, grids=True)
        input_modes = None if operator.input_modes is None else add(operator.input_modes, 0, grids=True)
        linear_inputs = None if operator.linear_inputs is None else add(operator.linear_inputs, 1, grids=True)
        fixed = tuple(add(values, 0) for values in operator.fixed)
        boundary = _shard_transform(operator.boundary, add)
        pointwise = (tuple(_pointwise_loss(term, rows, local_rows, add, self.backend.dtype_name)
                           for term in group.terms) if all(_additive_loss(term, rows) for term in group.terms)
                     else None)

        def evaluate(parameters, coefficients, weights, rank, arrays):
            local = copy(operator)
            local.shape = (local_count, *operator.shape[1:])
            local.inputs = arrays[inputs]
            local.input_modes = None if input_modes is None else arrays[input_modes]
            local.linear_inputs = None if linear_inputs is None else arrays[linear_inputs]
            local.fixed = tuple(arrays[index] for index in fixed)
            local.boundary = boundary(arrays)
            jets, tape = local.forward(parameters)
            if pointwise is None:
                full = lax.all_gather(jets, self.axis, axis=1, tiled=True)
                if remainder:
                    full = full[:, order]
                loss, adjoint, direct = group.loss_and_adjoint(full, coefficients, weights)
                if remainder:
                    adjoint = xp.where(xp.asarray(real)[rank][None, :, None], adjoint[:, xp.asarray(indices)[rank]], 0)
                else:
                    adjoint = lax.dynamic_slice_in_dim(adjoint, rank * local_rows, local_rows, axis=1)
                loss = xp.where(rank == 0, loss, 0)
                if coefficients is not None:
                    direct = xp.where(rank == 0, direct, 0)
            else:
                losses, adjoints, direct_parts = zip(*(term(jets, coefficients, weights, arrays)
                                                       for term in pointwise))
                loss, adjoint = sum(losses), sum(adjoints)
                direct = sum(direct_parts) if coefficients is not None else None
            gradients = local.pullback(adjoint, tape)
            if coefficients is not None:
                gradients = (*gradients, direct)
            return loss, gradients

        arrays, specs = zip(*batches)
        return evaluate, arrays, specs

    def _bind_mesh_group(self, group):
        xp, lax = self.backend.xp, self.jax.lax
        shards = group.operator.shards
        rows = group.stack.shape[-2]
        if all(_additive_loss(term, rows) for term in group.terms):
            host = {}

            def bind(indices, operator):
                arrays = []

                def add(array, axis, *, zero=False):
                    if not isinstance(array, np.ndarray):
                        key = id(array)
                        if key not in host:
                            host[key] = self.backend.host(array)
                        array = host[key]
                    arrays.append(np.take(array, indices, axis=axis))
                    return len(arrays) - 1

                terms = tuple(_pointwise_loss(term, rows, len(indices), add, self.backend.dtype_name)
                              for term in group.terms)

                def evaluate(parameters, coefficients, weights):
                    jets, tape = operator.forward(parameters)
                    losses, adjoints, coefficient_bars = zip(*(term(jets, coefficients, weights, arrays)
                                                              for term in terms))
                    gradients = operator.pullback(sum(adjoints), tape)
                    if coefficients is not None:
                        gradients = (*gradients, sum(coefficient_bars))
                    return sum(losses), gradients

                return evaluate

            branches = tuple(bind(indices, operator) for indices, operator in shards)

            def local(parameters, coefficients, weights, rank, arrays):
                return lax.switch(rank, branches, parameters, coefficients, weights)

            return local

        lengths = tuple(len(indices) for indices, _ in shards)
        max_rows = max(lengths)
        layouts = tuple(_mesh_tape_layout(self.jax, operator, group.operator.parameter_shapes)
                        for _, operator in shards)
        max_tape = max(layout[2][-1] for layout in layouts)
        forwards, pullbacks = zip(*(_mesh_jet_branches(self.jax, xp, operator, count, layout, max_rows, max_tape)
                                   for (_, operator), count, layout in zip(shards, lengths, layouts)))
        indices = np.stack([np.pad(order, (0, max_rows-count)) for (order, _), count in zip(shards, lengths)])
        order = np.empty(rows, dtype=np.intp)
        for rank, (global_rows, _) in enumerate(shards):
            order[global_rows] = rank * max_rows + np.arange(len(global_rows))

        def coupled(parameters, coefficients, weights, rank, arrays):
            jet, tape = lax.switch(rank, forwards, parameters)
            gathered = lax.all_gather(jet, self.axis, axis=1, tiled=True)
            loss, adjoint, coefficient_bar = group.loss_and_adjoint(gathered[:, order], coefficients, weights)
            gradients = lax.switch(rank, pullbacks, adjoint[:, xp.asarray(indices)[rank]], tape)
            # The objective and its direct coefficient derivative were replicated by the gather.
            if coefficients is not None:
                gradients = (*gradients, xp.where(rank == 0, coefficient_bar, 0))
            return xp.where(rank == 0, loss, 0), gradients

        return coupled

    def bind(self, groups):
        bound, batches, specs = zip(*(self._bind_group(group) for group in groups))
        lax = self.jax.lax

        def evaluate(parameters, coefficients, weights, arrays):
            rank = lax.axis_index(self.axis)
            losses, contributions = zip(*(operation(parameters, coefficients, weights, rank, batch)
                                          for operation, batch in zip(bound, arrays)))
            gradients = tuple(sum(block) for block in zip(*contributions))
            return lax.psum((sum(losses), gradients), self.axis)

        shard_map = getattr(self.jax, "shard_map", None)
        if shard_map is None:
            from jax.experimental.shard_map import shard_map
        replicated = self.replicated.spec
        mapped = shard_map(evaluate, mesh=self.mesh, in_specs=(replicated, replicated, replicated, specs),
                           out_specs=replicated)
        return lambda parameters, coefficients, weights: mapped(parameters, coefficients, weights, batches)

    def compile(self, function, enabled):
        if not enabled:
            return function
        compiled = self.jax.jit(function, out_shardings=self.replicated)
        device = self.backend.jax_device

        def primary_shard(array):
            return next(shard.data for shard in array.addressable_shards if shard.device == device)

        def run(*arguments):
            inputs = self.jax.device_put(arguments, self.replicated)
            return self.jax.tree_util.tree_map(primary_shard, compiled(*inputs))

        return run
