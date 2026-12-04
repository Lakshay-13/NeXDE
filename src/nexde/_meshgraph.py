"""Native message passing and discrete derivative transposes on simplex graphs."""

from collections import Counter
from dataclasses import dataclass
from itertools import combinations_with_replacement, product
import math
import sys

import numpy as np

from ._activation import activation_derivatives, bind_activation
from ._fourier import grid_plan
from ._gpu_mesh import launch_mesh_kernel, mesh_kernel
from ._mesh_equivariance import _equivariant_features, _VectorReadout
from ._mesh_spectral import _TemporalMix
from .constraints import BoundConstraints
from .jets import JetPlan, _CPU_TANH, _cpu_compatible, _cpu_jets


_scatter_rows = getattr(_cpu_jets, "scatter_rows", None)
_add_edge_endpoints = getattr(_cpu_jets, "add_edge_endpoints", None)
_sum_edge_endpoints = getattr(_cpu_jets, "sum_edge_endpoints", None)
_scale_tanh_gradient = getattr(_cpu_jets, "scale_tanh_gradient", None)
_mesh_stencil_forward = getattr(_cpu_jets, "mesh_stencil_forward", None)
_mesh_stencil_pullback = getattr(_cpu_jets, "mesh_stencil_pullback", None)
_METAL_SEGMENTED_MIN_VERTICES = 4096
_CPU_EDGE_BLOCK_BYTES = 384 * 1024
_XLA_CPU_EDGE_BLOCK_BYTES = 768 * 1024
_XLA_CPU_MAX_BLOCKS = 4


def _index(values, backend):
    xp = backend.xp
    if backend.kind == "torch":
        return xp.tensor(values, dtype=xp.int64, device=backend.device)
    return xp.array(values, dtype=xp.int32)


class _RowSum:
    """Sum edge rows at their destination on the active array runtime."""

    def __init__(self, groups, size, backend):
        self.backend = backend
        self.size = size
        self.groups = _index(groups, backend)
        self.gpu = None
        self.gather = None
        if backend.kind == "jax" and backend.device.startswith("cuda-xla") and len(groups):
            counts = np.bincount(np.asarray(groups, dtype=np.intp), minlength=size)
            width = int(counts.max())
            if width * size <= 2 * len(groups):
                order = np.argsort(groups, kind="stable")
                starts = np.r_[0, np.cumsum(counts[:-1])]
                column = np.arange(len(groups)) - starts[groups[order]]
                # Out-of-range slots contribute zero. Bound the padded table on ragged meshes.
                lookup = np.full((size, width), len(groups), dtype=np.int32)
                lookup[groups[order], column] = order
                self.gather = _index(lookup, backend)
        if size >= _METAL_SEGMENTED_MIN_VERTICES and backend.gpu_kernel == "metal":
            # One thread per destination cell avoids atomics at shared vertices.
            self.gpu = mesh_kernel(backend.xp, "rows")
            counts = np.bincount(np.asarray(groups, dtype=np.intp), minlength=size)
            self.order = _index(np.argsort(groups, kind="stable"), backend)
            self.offsets = _index(np.r_[0, np.cumsum(counts)], backend)
            backend.evaluate(self.order, self.offsets)
        if backend.kind == "numpy" and _scatter_rows is None:
            order = np.argsort(groups, kind="stable")
            self.order = None if np.array_equal(order, np.arange(len(groups))) else order
            self.present, self.starts = np.unique(groups[order], return_index=True)

    def __call__(self, values):
        xp = self.backend.xp
        shape = (self.size, *values.shape[1:])
        if self.gpu is not None:
            flat = values.reshape(values.shape[0], -1)
            return launch_mesh_kernel(self.gpu, shape, flat, self.order, self.offsets)
        if self.gather is not None:
            return xp.sum(xp.take(values, self.gather, axis=0, mode="fill", fill_value=0.), axis=1)
        if self.backend.kind == "numpy":
            if _scatter_rows is not None:
                result = np.empty(shape, dtype=values.dtype)
                _scatter_rows(np.ascontiguousarray(values), self.groups, result)
                return result
            data = values if self.order is None else values[self.order]
            reduced = np.add.reduceat(data, self.starts, axis=0)
            if len(self.present) == self.size:
                return reduced
            result = np.zeros(shape, dtype=values.dtype)
            result[self.present] = reduced
            return result
        if self.backend.kind == "torch":
            return values.new_zeros(shape).index_add(0, self.groups, values)
        return xp.zeros(shape, dtype=values.dtype).at[self.groups].add(values)


def _stencil_weights(points, targets, rows, powers, selected, factors, orders):
    """Solve equal-size Taylor systems without changing the order of any stencil."""
    offsets = points[rows] - points[targets, None]
    distances = np.linalg.norm(offsets, axis=-1)
    scale = distances.max(axis=1)
    invalid = ~np.isfinite(scale) | (scale <= 0)
    if np.any(invalid):
        target = targets[np.flatnonzero(invalid)[0]]
        raise ValueError(f"mesh stencil at vertex {target} has an invalid length scale")
    scaled = offsets / scale[:, None, None]
    influence = 1 / np.sqrt(1 + (distances/scale[:, None])**2)
    basis = np.prod(scaled[:, :, None, :] ** powers[None, None, :, :], axis=-1)
    u, singular, vh = np.linalg.svd(basis * influence[..., None], full_matrices=False)
    valid = singular[:, -1] > 1e-10 * singular[:, 0]
    inverse = (vh[valid].swapaxes(1, 2)[:, selected] / singular[valid, None]) @ u[valid].swapaxes(1, 2)
    scale_factors = factors / scale[valid, None]**orders
    values = inverse * influence[valid, None] * scale_factors[..., None]
    finite = np.isfinite(values).all(axis=(1, 2))
    accepted = np.flatnonzero(valid)[finite]
    quality = singular[accepted, -1] / singular[accepted, 0]
    return accepted, values[finite].swapaxes(1, 2), quality


def _neighborhood(mesh, edges, degree, derivative_keys, degree_limit, rings, *, preferred_condition=0.):
    """Fit local Taylor polynomials and retain only the requested derivative rows."""
    points = mesh.vertices
    dimensions = points.shape[1]
    if math.comb(degree_limit + dimensions, dimensions) > len(points):
        raise ValueError(f"a degree-{degree_limit} derivative stencil needs more vertices than this mesh has")
    powers = np.array([key for key in product(range(degree_limit+1), repeat=dimensions)
                       if 0 < sum(key) <= degree_limit], dtype=int)
    requests = [Counter(key) for key in derivative_keys]
    multiindices = [tuple(counter[i] for i in range(dimensions)) for counter in requests]
    slots = {tuple(power): i for i, power in enumerate(powers)}
    selected = [slots[key] for key in multiindices]
    factors = np.array([math.prod(math.factorial(i) for i in key) for key in multiindices])
    orders = np.array([len(key) for key in derivative_keys])
    splits = np.r_[0, np.cumsum(degree)]
    neighbors = edges[:, 1]
    adjacent = tuple(set(neighbors[a:b]) for a, b in zip(splits, splits[1:]))
    visited = [{target} for target in range(len(points))]
    frontier = list(adjacent)
    best = [None] * len(points)
    best_condition = np.zeros(len(points))
    active = list(range(len(points)))
    target_count = (3*len(powers)+1)//2
    for _ in range(rings):
        groups = {}
        for target in active:
            visited[target].update(frontier[target])
            count = len(visited[target]) - 1
            if count >= len(powers):
                groups.setdefault(count, []).append(target)
        complete = set()
        for count, group in groups.items():
            # Bound the temporary Vandermonde array even for wide or high-order stencils.
            block_size = max(1, min(256, 262144 // (count * powers.size)))
            for start in range(0, len(group), block_size):
                targets = np.asarray(group[start:start+block_size])
                rows = np.array([sorted(visited[target] - {target}) for target in targets], dtype=np.intp)
                accepted, values, quality = _stencil_weights(points, targets, rows, powers, selected, factors, orders)
                for index, weight, condition in zip(accepted, values, quality):
                    target = targets[index]
                    stable = condition >= preferred_condition
                    if stable or condition > best_condition[target]:
                        best[target] = rows[index], weight
                        best_condition[target] = condition
                    if stable and count >= target_count:
                        complete.add(target)
        remaining = []
        for target in active:
            if target not in complete:
                frontier[target] = set().union(*(adjacent[i] for i in frontier[target])) - visited[target]
                if frontier[target]:
                    remaining.append(target)
        active = remaining
        if not active:
            break
    for target, stencil in enumerate(best):
        if stencil is None:
            raise ValueError(f"mesh vertex {target} has no well-conditioned degree-{degree_limit} derivative stencil "
                             f"within {rings} edge rings")
    chosen, weights = zip(*best)
    return np.repeat(np.arange(len(points)), list(map(len, chosen))), np.concatenate(chosen), np.concatenate(weights)


def _spatial_stencil_frames(batch, samples, keys, degree, rings, *, moving=False):
    edge_splits = np.r_[0, np.cumsum(batch.degree)]
    # Transport and time differences can magnify errors from near-singular spatial fits.
    preferred = 1e-4 if moving else 0.
    local = {}
    for sample in samples:
        mesh = batch.data[sample].mesh
        start, stop = batch.offsets[sample:sample+2]
        if id(mesh) not in local:
            edges = batch.edges[edge_splits[start]:edge_splits[stop]] - start
            try:
                local[id(mesh)] = _neighborhood(mesh, edges, batch.degree[start:stop], keys, degree, rings,
                                               preferred_condition=preferred)
            except ValueError as error:
                raise ValueError(f"training or query mesh {sample}: {error}") from error
        yield local[id(mesh)]


def _forward_mesh_stencil_on_host(values, weights, center, neighbor, offsets):
    if _mesh_stencil_forward is not None:
        result = np.empty((1 + weights.shape[1], *values.shape), dtype=values.dtype)
        _mesh_stencil_forward(np.ascontiguousarray(values), weights, offsets, neighbor, result)
        return result
    delta = values[neighbor] - values[center]
    derivatives = np.add.reduceat(weights[..., None] * delta[:, None, :], offsets[:-1], axis=0)
    return np.concatenate((values[None, ...], derivatives.swapaxes(0, 1)), axis=0)


class _MeshDerivatives:
    def __init__(self, batch, plan, backend, degree, rings, *, prescribed=None, stencils=None):
        self.xp = backend.xp
        self.active = len(plan.keys) > 1
        self.fixed = None
        if not self.active:
            if prescribed is not None:
                self.fixed = backend.array(prescribed[None, ...])
            return
        if stencils is None:
            keys = plan.keys[1:]
            order = max(map(len, keys))
            degree = order if degree is None else degree
            if degree < order:
                raise ValueError(f"mesh stencil_degree {degree} cannot evaluate a derivative of order {order}")
            centers, neighbors, weights = [], [], []
            frames = _spatial_stencil_frames(batch, range(len(batch.data)), keys, degree, rings)
            for start, (center, neighbor, weight) in zip(batch.offsets, frames):
                centers.append(center + start)
                neighbors.append(neighbor + start)
                weights.append(weight)
            stencils = np.concatenate(centers), np.concatenate(neighbors), np.concatenate(weights)
        center, neighbor, weights = stencils
        self.center = _RowSum(center, len(batch), backend)
        self.neighbor = _RowSum(neighbor, len(batch), backend)
        self.weights = backend.array(weights[..., None])
        self.gpu = (tuple(mesh_kernel(backend.xp, op)
                          for op in ("stencil", "transpose_edges", "transpose_rows"))
                    if self.center.gpu is not None else None)
        self.cpu_offsets = None
        cpu_stencils = self.xp is np and _mesh_stencil_forward is not None and _mesh_stencil_pullback is not None
        if cpu_stencils or prescribed is not None:
            offsets = np.r_[0, np.cumsum(np.bincount(center, minlength=len(batch)))].astype(np.int32)
        if cpu_stencils:
            self.cpu_offsets = offsets
            self.cpu_weights = np.ascontiguousarray(self.weights[..., 0])
        if prescribed is not None:
            values = np.ascontiguousarray(prescribed, dtype=backend.dtype_name)
            host_weights = np.ascontiguousarray(weights, dtype=backend.dtype_name)
            fixed = _forward_mesh_stencil_on_host(values, host_weights, center, neighbor.astype(np.int32), offsets)
            self.fixed = backend.array(fixed)
        backend.evaluate(self.center.groups, self.neighbor.groups, self.weights)

    def forward(self, values):
        if not self.active:
            return values[None, ...]
        if self.gpu is not None:
            return launch_mesh_kernel(self.gpu[0], (1 + self.weights.shape[1], *values.shape),
                                 values, self.neighbor.groups, self.center.offsets, self.weights)
        if self.cpu_offsets is not None:
            return _forward_mesh_stencil_on_host(values, self.cpu_weights, self.center.groups,
                                                 self.neighbor.groups, self.cpu_offsets)
        delta = values[self.neighbor.groups] - values[self.center.groups]
        differentiated = self.center(self.weights * delta[:, None, :])
        return self.xp.concatenate((values[None, ...], self.xp.swapaxes(differentiated, 0, 1)), axis=0)

    def pullback(self, adjoint):
        if not self.active:
            return adjoint[0]
        if self.gpu is not None:
            edges = launch_mesh_kernel(self.gpu[1], (len(self.center.groups), adjoint.shape[2]),
                                  adjoint, self.center.groups, self.weights)
            return launch_mesh_kernel(self.gpu[2], adjoint.shape[1:], adjoint, edges,
                                 self.center.offsets, self.neighbor.offsets, self.neighbor.order)
        if self.cpu_offsets is not None:
            result = np.empty(adjoint.shape[1:], dtype=adjoint.dtype)
            _mesh_stencil_pullback(np.ascontiguousarray(adjoint), self.cpu_weights, self.cpu_offsets,
                                   self.neighbor.groups, result, np.empty_like(result))
            return result
        directions = self.xp.swapaxes(adjoint[1:], 0, 1)[self.center.groups]
        edge_bar = self.xp.sum(self.weights * directions, axis=1)
        return adjoint[0] + self.neighbor(edge_bar) - self.center(edge_bar)


def _time_stencil(times, order, width):
    count = len(times)
    taps = min(width, count)
    if taps <= order:
        raise ValueError(f"a time derivative of order {order} needs at least {order+1} frames per mesh")
    centers = np.arange(count)
    start = np.clip(centers - taps//2, 0, count - taps)
    neighbors = start[:, None] + np.arange(taps)
    offsets = times[neighbors] - times[:, None]
    scale = np.max(np.abs(offsets), axis=1)
    moments = (offsets[:, None, :] / scale[:, None, None]) ** np.arange(taps)[None, :, None]
    target = np.zeros((count, taps, 1))
    target[:, order, 0] = math.factorial(order)
    try:
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            weights = np.linalg.solve(moments, target)[..., 0] / scale[:, None]**order
    except np.linalg.LinAlgError as error:
        raise ValueError("mesh time samples do not define a stable derivative stencil") from error
    if not np.isfinite(weights).all():
        raise ValueError("mesh time samples do not define finite derivative weights")
    if taps < width:
        extra = np.broadcast_to(centers[:, None], (count, width-taps))
        neighbors = np.concatenate((neighbors, extra), axis=1)
        weights = np.pad(weights, ((0, 0), (0, width-taps)))
    return neighbors, weights


class _TimeDerivative:
    def __init__(self, batch, order, backend):
        width = order + 3
        neighbors, weights = [], []
        for series in batch.timelines:
            rows = len(batch.masses[series.start])
            index, coefficient = _time_stencil(series.times, order, width)
            neighbor = batch.offsets[series.start] + rows * index[:, None, :] + np.arange(rows)[None, :, None]
            neighbors.append(neighbor.reshape(-1))
            weights.append(np.repeat(coefficient, rows, axis=0))
        self.transpose = _RowSum(np.concatenate(neighbors), len(batch), backend)
        self.neighbors = self.transpose.groups.reshape(len(batch), width)
        self.weights = backend.array(np.concatenate(weights)[..., None])
        self.xp = backend.xp
        backend.evaluate(self.neighbors, self.weights)

    def forward(self, values):
        return self.xp.sum(self.weights * (values[self.neighbors] - values[:, None, :]), axis=1)

    def pullback(self, adjoint):
        edge = self.weights * adjoint[:, None, :]
        return self.transpose(edge.reshape(-1, adjoint.shape[1])) - self.xp.sum(edge, axis=1)


class _SpaceTimeDerivatives:
    """Compose spatial Taylor stencils with physical-time nodal differences."""

    def __init__(self, batch, plan, backend, dimensions, degree, rings, *, prescribed=None):
        parts = [(tuple(axis for axis in key if axis < dimensions), key.count(dimensions)) for key in plan.keys]
        spatial_plan = grid_plan((key for key, _ in parts), dimensions)
        self.slots = tuple((spatial_plan.keys.index(key), order) for key, order in parts)
        self.spatial = _MeshDerivatives(batch, spatial_plan, backend, degree, rings, prescribed=prescribed)
        self.time = {order: _TimeDerivative(batch, order, backend) for order in sorted({o for _, o in parts} - {0})}
        self.xp = backend.xp
        self.fixed = None if self.spatial.fixed is None else self._assemble(self.spatial.fixed)

    def _assemble(self, spatial):
        values = [self.time[order].forward(spatial[slot]) if order else spatial[slot] for slot, order in self.slots]
        return self.xp.stack(values)

    def forward(self, values):
        return self._assemble(self.spatial.forward(values))

    def pullback(self, adjoint):
        contributions = [None] * (1 + max(slot for slot, _ in self.slots))
        for index, (slot, order) in enumerate(self.slots):
            value = self.time[order].pullback(adjoint[index]) if order else adjoint[index]
            prior = contributions[slot]
            contributions[slot] = value if prior is None else prior + value
        return self.spatial.pullback(self.xp.stack(contributions))


def _spatial_transport(parts, dimensions, degree, moving):
    """Select the spatial Taylor terms for each space-time derivative."""
    if moving:
        keys = tuple(key for order in range(degree+1)
                     for key in combinations_with_replacement(range(dimensions), order))
    else:
        keys = grid_plan((axes for axes, _ in parts), dimensions).keys
    powers = np.array([[key.count(axis) for axis in range(dimensions)] for key in keys])
    factorial = np.array([math.factorial(i) for i in range(degree+1)], dtype=float)
    transport = []
    for axes, _ in parts:
        base = keys.index(axes)
        difference = powers - powers[base]
        slots = np.flatnonzero(np.all(difference >= 0, axis=1))
        exponent = difference[slots]
        transport.append((base, slots, exponent, np.prod(factorial[exponent], axis=1)))
    return keys[1:], transport


def _temporal_sources(stencils, orders, target):
    """Group the temporal weights by the frame supplying the field values."""
    sources = {target: np.equal(orders, 0).astype(float)}
    for column, order in enumerate(orders):
        if order:
            indices, weights = stencils[order]
            for source, weight in zip(indices[target], weights[target]):
                if weight:
                    sources.setdefault(source, np.zeros(len(orders)))[column] = weight
    return sources


def _transport_rows(center, spatial, transport, offsets, time_weights, displacement):
    """Express the transported partials as weights on nodal differences."""
    edges = np.zeros((len(center), len(transport)))
    vertices = np.zeros((len(offsets)-1, len(transport)))
    for column, ((base, slots, powers, factorial), scale) in enumerate(zip(transport, time_weights)):
        if scale == 0:
            continue
        if displacement is None:
            if base:
                edges[:, column] = scale * spatial[:, base-1]
            else:
                vertices[:, column] = scale
            continue
        factors = scale * np.prod(displacement[:, None, :] ** powers, axis=-1) / factorial
        if slots[0] == 0:
            vertices[:, column] = factors[:, 0]
            slots, factors = slots[1:], factors[:, 1:]
        edges[:, column] = np.einsum("ij,ij->i", spatial[:, slots-1], factors[center])
    if len(center):
        vertices -= np.add.reduceat(edges, offsets[:-1], axis=0)
    return edges, vertices


def _moving_space_time_stencils(batch, plan, dimensions, degree, rings):
    # Reconstruct each neighboring frame at the target vertex's physical location
    # before applying the time difference. All coefficients are fixed during fitting.
    parts = tuple((tuple(axis for axis in key if axis < dimensions), key.count(dimensions))
                  for key in plan.keys[1:])
    orders = tuple(order for _, order in parts)
    spatial_order = max(len(key) for key, _ in parts)
    total_order = max(map(len, plan.keys))
    if degree is not None and degree < total_order:
        raise ValueError(f"moving mesh stencil_degree {degree} cannot evaluate a space-time derivative "
                         f"of order {total_order}")
    centers, neighbors, weights = [], [], []
    for series in batch.timelines:
        samples = range(series.start, series.stop)
        required = total_order if series.moving else spatial_order
        local_degree = required if degree is None else degree
        keys, transport = _spatial_transport(parts, dimensions, local_degree, series.moving)
        time = {order: _time_stencil(series.times, order, order+3) for order in sorted(set(orders) - {0})}
        vertices = tuple(batch.data[sample].mesh.vertices for sample in samples)
        nodes = np.arange(len(vertices[0]))
        frames = []
        if keys:
            spatial_frames = _spatial_stencil_frames(batch, samples, keys, local_degree, rings, moving=series.moving)
            for center, neighbor, spatial in spatial_frames:
                offsets = np.r_[0, np.cumsum(np.bincount(center, minlength=len(nodes)))]
                frames.append((center, neighbor, spatial, offsets))
        else:
            empty = np.empty(0, dtype=np.intp)
            frames = [(empty, empty, np.empty((0, 0)), np.zeros(len(nodes)+1, dtype=np.intp))] * len(samples)
        for target, position in enumerate(vertices):
            target_start = batch.offsets[series.start+target]
            for source, scales in _temporal_sources(time, orders, target).items():
                if not np.any(scales):
                    continue
                source_start = batch.offsets[series.start+source]
                center, neighbor, spatial, offsets = frames[source]
                delta = position - vertices[source] if series.moving and source != target else None
                edges, diagonal = _transport_rows(center, spatial, transport, offsets, scales, delta)
                centers.append(center + target_start)
                neighbors.append(neighbor + source_start)
                weights.append(edges)
                if source != target:
                    centers.append(nodes + target_start)
                    neighbors.append(nodes + source_start)
                    weights.append(diagonal)
    center, neighbor = np.concatenate(centers), np.concatenate(neighbors)
    weight = np.concatenate(weights)
    active = np.any(weight != 0, axis=1)
    center, neighbor, weight = center[active], neighbor[active], weight[active]
    missing = np.flatnonzero(np.bincount(center, minlength=len(batch)) == 0)
    if len(missing):
        # The native stencil format uses one contiguous segment per output row.
        center, neighbor = np.r_[center, missing], np.r_[neighbor, missing]
        weight = np.pad(weight, ((0, len(missing)), (0, 0)))
    order = np.argsort(center, kind="stable")
    return center[order], neighbor[order], weight[order]


@dataclass(frozen=True)
class _MeshLevel:
    parents: np.ndarray
    weights: np.ndarray
    edges: np.ndarray
    size: int


def _pool_mesh_rows(values, parents, weights, size):
    pooled = np.zeros((size, values.shape[1]), dtype=values.dtype)
    np.add.at(pooled, parents, weights[:, None] * values)
    return pooled


def _pool_mass(parents, mass):
    total = np.bincount(parents, weights=mass)
    volume = total[parents]
    equal = 1 / np.bincount(parents)[parents]
    return total, np.divide(mass, volume, out=equal, where=volume > 0)


def _unique_mutual_neighbors(left, right, distances, size):
    nearest = np.full(size, np.inf)
    np.minimum.at(nearest, left, distances)
    np.minimum.at(nearest, right, distances)
    # Mesh coordinates can be rounded to float32 before they arrive as host doubles.
    tolerance = 32 * np.finfo(np.float32).eps * distances
    best_left = distances <= nearest[left] + tolerance
    best_right = distances <= nearest[right] + tolerance
    counts = np.bincount(np.concatenate((left[best_left], right[best_right])), minlength=size)
    chosen = best_left & best_right & (counts[left] == 1) & (counts[right] == 1)
    return left[chosen], right[chosen]


def _coarse_levels(points, edges, mass, count, *, equivariant=False):
    """Contract adjacent pairs and prepare each mass-weighted transfer."""
    anchors = np.arange(len(points))
    if equivariant:
        locations = points - points[:1]
    else:
        order = np.lexsort(points.T[::-1])
        rank = np.empty_like(order)
        rank[order] = anchors
    levels = []
    for _ in range(count - 1):
        if not len(edges):
            break
        a, b = edges[edges[:, 0] < edges[:, 1]].T
        representatives = np.arange(len(anchors))
        if equivariant:
            distance = np.hypot.reduce(locations[a] - locations[b], axis=1)
            left, right = _unique_mutual_neighbors(a, b, distance, len(locations))
            if not len(left):
                break
            representatives[right] = left
            selected, parents = np.unique(representatives, return_inverse=True)
        else:
            first, second = rank[anchors[a]], rank[anchors[b]]
            distance = np.hypot.reduce(points[anchors[a]] - points[anchors[b]], axis=1)
            # Short edges are paired first. Geometry breaks ties independently of vertex IDs.
            sources, targets = np.where(first < second, a, b), np.where(first < second, b, a)
            priority = np.lexsort((np.maximum(first, second), np.minimum(first, second), distance))
            paired = np.zeros(len(anchors), dtype=bool)
            for left, right in zip(sources[priority], targets[priority]):
                if not paired[left] and not paired[right]:
                    representatives[right] = left
                    paired[left] = paired[right] = True
            selected, parents = np.unique(rank[anchors[representatives]], return_inverse=True)
        total, weights = _pool_mass(parents, mass)
        collapsed = parents[edges]
        edges = np.unique(collapsed[collapsed[:, 0] != collapsed[:, 1]], axis=0)
        levels.append(_MeshLevel(parents, weights, edges, len(selected)))
        if equivariant:
            locations = _pool_mesh_rows(locations, parents, weights, len(selected))
            anchors = selected
        else:
            anchors = order[selected]
        mass = total
    return tuple(levels)


def _time_layouts(batch, start, stop, frame_levels):
    return tuple((series.times, frame_levels[series.start-start:series.stop-start]) for series in batch.timelines
                 if start <= series.start and series.stop <= stop)


def _time_edges(layouts):
    for _, levels in layouts:
        for previous, current in zip(levels, levels[1:]):
            for (left, size), (right, _) in zip(previous, current):
                rows = np.arange(size)
                edges = np.column_stack((left + rows, right + rows))
                yield edges
                yield edges[:, ::-1]


def _hierarchical_graph(batch, start, stop, degree_offsets, partitions, graph_levels, *, equivariant=False):
    """Append per-mesh coarse graphs after the fine vertices used for readout."""
    first, last = batch.offsets[start], batch.offsets[stop]
    readout_size = last - first
    fine = np.column_stack((batch.points[first:last], batch.boundary[first:last]))
    nodes, levels = [fine], [np.zeros((readout_size, 1))]
    edges = [batch.edges[degree_offsets[first]:degree_offsets[last]] - first]
    frame_levels = []
    references = {frame: series.start for series in batch.timelines if series.moving
                  for frame in range(series.start, series.stop)}
    offset = readout_size
    for sample in range(start, stop):
        a, b = batch.offsets[sample:sample+2]
        level_start = a - first
        vertices = fine[level_start:b-first]
        frame = [(level_start, len(vertices))]
        reference = references.get(sample, sample)
        mesh = batch.data[reference].mesh
        dims = mesh.vertices.shape[1]
        if equivariant:
            vertices[:, :dims] -= mesh.vertices[0]
        if id(mesh) not in partitions:
            left, right = batch.offsets[reference:reference+2]
            local_edges = batch.edges[degree_offsets[left]:degree_offsets[right]] - left
            partitions[id(mesh)] = _coarse_levels(mesh.vertices, local_edges, batch.masses[reference],
                                                   graph_levels, equivariant=equivariant)
        mass = batch.masses[sample]
        for level, partition in enumerate(partitions[id(mesh)], 1):
            weights = partition.weights
            if reference != sample:
                mass, weights = _pool_mass(partition.parents, mass)
            pooled = _pool_mesh_rows(vertices, partition.parents, weights, partition.size)
            if batch.timelines:
                pooled[:, dims] = vertices[0, dims]
                frame.append((offset, partition.size))
            nodes.append(pooled)
            levels.append(np.full((partition.size, 1), level))
            transfers = np.column_stack((np.arange(level_start, level_start+len(vertices)),
                                         partition.parents + offset))
            edges.extend((partition.edges + offset, transfers, transfers[:, ::-1]))
            vertices, level_start = pooled, offset
            offset += partition.size
        if batch.timelines:
            frame_levels.append(frame)
    layouts = _time_layouts(batch, start, stop, frame_levels)
    edges.extend(_time_edges(layouts))
    edges = np.concatenate(edges)
    degree = np.bincount(edges[:, 0], minlength=offset)
    return np.concatenate(nodes), np.concatenate(levels), edges, degree, layouts


def _mesh_features(model, rows, xp):
    dimensions = model.spatial_dimensions
    positions = rows[:, :dimensions]
    fields = rows[:, len(model.coordinate_names):]
    if model.time_axis is None:
        return (rows if model.positional_encoding else fields), positions, None
    features = xp.concatenate((positions, fields), axis=1) if model.positional_encoding else fields
    return features, positions, rows[:, dimensions:dimensions+1]


def _hierarchical_message(model, batch, start, stop, degree_offsets, partitions):
    equivariant = model._equivariance is not None
    nodes, levels, edges, degree, layouts = _hierarchical_graph(batch, start, stop, degree_offsets, partitions,
                                                                model.graph_levels, equivariant=equivariant)
    backend = model.backend
    if backend.kind == "jax" or equivariant:
        xp = np
    else:
        xp = backend.xp
        nodes, levels = backend.array(nodes), backend.array(levels)
    features, positions, times = _mesh_features(model, nodes, xp)
    readout_size = batch.offsets[stop] - batch.offsets[start]
    return _MessagePassing(model, xp.concatenate((features, levels), axis=1), positions, edges, degree,
                           levels=levels, readout_size=readout_size, times=times, layouts=layouts)


class _MessagePassing:
    def __init__(self, model, nodes, positions, edges, degree, *,
                 levels=None, readout_size=None, times=None, layouts=()):
        backend, self.width = model.backend, model.width
        self.xp, self.layers = backend.xp, model.layers
        self.readout_size = readout_size
        self.activation = bind_activation(model.activation, 1)
        self.temporal = (_TemporalMix(layouts, model.temporal_modes, backend) if model.temporal_modes else None)
        self.receiver = _RowSum(edges[:, 0], len(nodes), backend)
        self.sender = _RowSum(edges[:, 1], len(nodes), backend)
        self.mean_scale = backend.array(1 / degree[:, None])
        equivariance = model._equivariance
        host = backend.kind == "jax" or equivariance is not None
        if host:
            source, target = edges[:, 1], edges[:, 0]
            if equivariance is None:
                positions = np.asarray(positions, dtype=backend.dtype_name)
            xp = np
        else:
            source, target = self.sender.groups, self.receiver.groups
            xp = self.xp
        offsets = positions[source] - positions[target]
        edge_levels = None if levels is None else levels[source] - levels[target]
        self.vector_readout = None
        if equivariance is None:
            length = xp.sqrt(xp.sum(offsets * offsets, axis=1))[:, None]
            geometry = (offsets, length) if edge_levels is None else (offsets, length, edge_levels)
            features = xp.concatenate(geometry, axis=1)
        else:
            nodes, features, node_basis, edge_basis = _equivariant_features(
                equivariance, nodes, offsets, source, target, degree, edge_levels)
            if node_basis is not None:
                self.vector_readout = _VectorReadout(equivariance, backend.array(node_basis), backend.array(edge_basis),
                                                     self.mean_scale, self.receiver, _index)
        if times is not None:
            if host:
                times = np.asarray(times, dtype=positions.dtype)
            nodes = xp.concatenate((nodes, times), axis=1)
            features = xp.concatenate((features, times[source] - times[target]), axis=1)
        self.nodes = backend.array(nodes) if host else nodes
        self.edges = backend.array(features) if host else features
        self.fold_edge_input = (host and backend.device.startswith("cuda-xla") and levels is not None
                                and 2 * self.edges.shape[1] <= self.width)
        backend.evaluate(self.nodes, self.edges, self.mean_scale)

    def _activate(self, update, retain):
        if self.activation == "identity":
            return update, None
        if self.activation != "tanh":
            values = activation_derivatives(self.activation, update, int(retain), self.xp)
            return values[0], values[1] if retain else None
        if self.xp is np and _CPU_TANH is not None and _cpu_compatible(update):
            result = np.empty_like(update)
            _CPU_TANH(update, result)
        else:
            result = self.xp.tanh(update)
        return result, result

    def _activation_transpose(self, cache, adjoint):
        if self.activation == "identity":
            return adjoint
        if self.activation != "tanh":
            return adjoint * cache
        if self.xp is np and _scale_tanh_gradient is not None and _cpu_compatible(cache) and _cpu_compatible(adjoint):
            result = np.empty_like(adjoint)
            _scale_tanh_gradient(cache, adjoint, result)
            return result
        return adjoint * (1 - cache*cache)

    def forward(self, parameters, retain):
        nodes = self.nodes @ parameters[0] + parameters[1]
        encoder, offset = parameters[2:4]
        edges = self.edges @ encoder + offset
        tape, modes = [], []
        source, target = self.sender.groups, self.receiver.groups
        for index, start in enumerate(range(4, 4 + 6*self.layers, 6)):
            link, edge, edge_bias, local, message, node_bias = parameters[start:start+6]
            ends = nodes @ link
            if self.fold_edge_input and start == 4:
                # Compose the linear maps before projecting every edge.
                update = self.edges @ (encoder @ edge)
                edge_bias = offset @ edge + edge_bias
            else:
                update = edges @ edge
            if self.xp is np:
                update += edge_bias
                if _add_edge_endpoints is not None:
                    _add_edge_endpoints(ends, update, source, target)
                else:
                    update += ends[:, :self.width][source]
                    update += ends[:, self.width:][target]
            else:
                update = update + edge_bias + ends[:, :self.width][source] + ends[:, self.width:][target]
            edge_update, edge_cache = self._activate(update, retain)
            next_edges = edges + edge_update
            messages = self.receiver(next_edges) * self.mean_scale
            update = nodes @ local + messages @ message + node_bias
            if self.temporal is not None:
                weight = parameters[4+6*self.layers+index]
                mixed, coefficients = self.temporal.forward(nodes, weight)
                update = update + mixed
                if retain:
                    modes.append((weight, coefficients))
            node_update, node_cache = self._activate(update, retain)
            if retain:
                tape.append((nodes, edges, messages, node_cache, edge_cache, link, edge, local, message))
            nodes, edges = nodes + node_update, next_edges
        if self.readout_size is not None:
            nodes = nodes[:self.readout_size]
        if self.vector_readout is None:
            weight, bias = parameters[-2:]
            output, read = nodes @ weight + bias, weight
        else:
            read = parameters[-4:]
            output = self.vector_readout.forward(nodes, edges, read)
        return output, (tape, nodes, edges, read, encoder, offset, modes)

    def pullback(self, output_bar, tape):
        layers, nodes, edges, read, encoder, offset, modes = tape
        xp = self.xp
        if self.vector_readout is None:
            read_gradients = nodes.T @ output_bar, xp.sum(output_bar, axis=0)
            node_bar = output_bar @ read.T
            edge_bar = xp.zeros_like(edges)
        else:
            node_bar, edge_bar, read_gradients = self.vector_readout.pullback(output_bar, nodes, edges, read)
        gradient, temporal_gradient = [], []
        if self.readout_size is not None:
            padding = xp.broadcast_to(xp.zeros_like(node_bar[:1]), (len(self.nodes)-self.readout_size, self.width))
            node_bar = xp.concatenate((node_bar, padding), axis=0)
        encoded_edge_gradients = None
        for index in range(len(layers) - 1, -1, -1):
            nodes, edges, messages, node_cache, edge_cache, link, edge, local, message = layers[index]
            node_step = self._activation_transpose(node_cache, node_bar)
            local_bar, message_bar = nodes.T @ node_step, messages.T @ node_step
            node_bias = xp.sum(node_step, axis=0)
            incoming = ((node_step @ message.T) * self.mean_scale)[self.receiver.groups]
            if xp is np:
                edge_bar += incoming
            else:
                edge_bar = edge_bar + incoming
            edge_step = self._activation_transpose(edge_cache, edge_bar)
            if xp is np and _sum_edge_endpoints is not None:
                link_step = np.empty((len(nodes), 2*self.width), dtype=edge_step.dtype)
                _sum_edge_endpoints(link_step, edge_step, self.sender.groups, self.receiver.groups)
            else:
                link_step = xp.concatenate((self.sender(edge_step), self.receiver(edge_step)), axis=1)
            edge_bias = xp.sum(edge_step, axis=0)
            if self.fold_edge_input and index == 0:
                # Reduce against the narrow geometry before applying either transpose.
                projected = self.edges.T @ edge_step
                edge_weight = encoder.T @ projected + offset[:, None] * edge_bias
                encoded_edge_gradients = (self.edges.T @ edge_bar + projected @ edge.T,
                                          xp.sum(edge_bar, axis=0) + edge_bias @ edge.T)
            else:
                edge_weight = edges.T @ edge_step
                if xp is np:
                    edge_bar += edge_step @ edge.T
                else:
                    edge_bar = edge_bar + edge_step @ edge.T
            gradient.append((nodes.T @ link_step, edge_weight, edge_bias, local_bar, message_bar, node_bias))
            if xp is np:
                node_bar += node_step @ local.T
                node_bar += link_step @ link.T
            else:
                node_bar = node_bar + node_step @ local.T + link_step @ link.T
            if self.temporal is not None:
                weight, coefficients = modes[index]
                source_bar, weight_bar = self.temporal.pullback(node_step, weight, coefficients)
                node_bar = node_bar + source_bar
                temporal_gradient.append(weight_bar)
        if encoded_edge_gradients is None:
            encoded_edge_gradients = self.edges.T @ edge_bar, xp.sum(edge_bar, axis=0)
        gradient.append((self.nodes.T @ node_bar, xp.sum(node_bar, axis=0), *encoded_edge_gradients))
        graph_gradient = tuple(array for layer in reversed(gradient) for array in layer)
        return (*graph_gradient, *reversed(temporal_gradient), *read_gradients)


def _cpu_edge_block(model):
    backend = model.backend
    if backend.kind == "numpy" and sys.platform == "linux":
        # Keep the repeated edge activations and products in a smaller working set.
        return _CPU_EDGE_BLOCK_BYTES // (model.width * np.dtype(backend.dtype_name).itemsize)
    if backend.device == "cpu-xla" and model.graph_levels > 1:
        return _XLA_CPU_EDGE_BLOCK_BYTES // (model.width * np.dtype(backend.dtype_name).itemsize)
    return None


def _single_level_message(model, batch, nodes, positions, times, start, stop, edge_offsets):
    first, last = batch.offsets[start], batch.offsets[stop]
    edges = batch.edges[edge_offsets[first]:edge_offsets[last]] - first
    degree = batch.degree[first:last]
    layouts = ()
    if times is not None:
        frames = [((batch.offsets[i]-first, len(batch.masses[i])),) for i in range(start, stop)]
        layouts = _time_layouts(batch, start, stop, frames)
        edges = np.concatenate((edges, *_time_edges(layouts)))
        degree = np.bincount(edges[:, 0], minlength=last-first)
    return _MessagePassing(model, nodes[first:last], positions[first:last], edges, degree,
                           times=None if times is None else times[first:last], layouts=layouts)


def _message_blocks(model, batch, nodes, positions, times):
    limit = _cpu_edge_block(model)
    cpu_xla = model.backend.device == "cpu-xla"
    if cpu_xla and limit is not None:
        # Bound the number of ragged graphs unrolled into the XLA executable.
        limit = max(limit, math.ceil(len(batch.edges) / _XLA_CPU_MAX_BLOCKS))
    split = limit is not None and len(batch.edges) > limit and len(batch.data) > 1
    multilevel = model.graph_levels > 1
    if not split and not multilevel and times is None:
        return ((0, len(batch), _MessagePassing(model, nodes, positions, batch.edges, batch.degree)),)
    edges = np.r_[0, np.cumsum(batch.degree)]
    cuts = [0]
    if split:
        boundaries = ((series.start, batch.offsets[series.stop]) for series in batch.timelines)
        if not batch.timelines:
            boundaries = enumerate(batch.offsets[1:])
        for i, end in boundaries:
            if i > cuts[-1] and edges[end] - edges[batch.offsets[cuts[-1]]] > limit:
                cuts.append(i)
                if cpu_xla and len(cuts) == _XLA_CPU_MAX_BLOCKS:
                    break
    cuts.append(len(batch.data))
    partitions = {}
    blocks = []
    for start, stop in zip(cuts, cuts[1:]):
        a, b = batch.offsets[start], batch.offsets[stop]
        message = (_hierarchical_message(model, batch, start, stop, edges, partitions) if multilevel
                   else _single_level_message(model, batch, nodes, positions, times, start, stop, edges))
        blocks.append((a, b, message))
    return tuple(blocks)


class MeshJets:
    """Bind one disconnected batch to a shared message-passing operator."""

    def __init__(self, model, batch, points, plan, *, with_input_jets=True):
        backend = model.backend
        self.xp = backend.xp
        self.outputs = model.output_dimensions
        dimensions = model.spatial_dimensions
        coordinates = len(model.coordinate_names)
        host = backend.kind == "jax"
        nodes = positions = times = None
        if model.graph_levels == 1:
            graph_host = host or model._equivariance is not None
            graph_points = batch.points if graph_host else points
            features, positions, times = _mesh_features(model, graph_points, np if graph_host else self.xp)
            boundary = batch.boundary[:, None]
            nodes = (np.column_stack((features, boundary)) if graph_host else
                     self.xp.concatenate((features, backend.array(boundary)), axis=1))
        self.messages = _message_blocks(model, batch, nodes, positions, times)
        with_fields = with_input_jets and batch.points.shape[1] > coordinates
        prescribed = batch.points[:, coordinates:] if host and with_fields else None
        if batch.moving and any(dimensions in key for key in plan.keys):
            stencils = _moving_space_time_stencils(batch, plan, dimensions, model.stencil_degree, model.stencil_rings)
            self.derivatives = _MeshDerivatives(batch, plan, backend, model.stencil_degree, model.stencil_rings,
                                                prescribed=prescribed, stencils=stencils)
        elif batch.timelines:
            self.derivatives = _SpaceTimeDerivatives(batch, plan, backend, dimensions, model.stencil_degree,
                                                    model.stencil_rings, prescribed=prescribed)
        else:
            self.derivatives = _MeshDerivatives(batch, plan, backend, model.stencil_degree, model.stencil_rings,
                                                prescribed=prescribed)
        self.fixed = self.derivatives.fixed if host else (
            self.derivatives.forward(points[:, coordinates:]) if with_fields else None)
        value_plan = JetPlan.from_derivatives((), coordinates)
        self.boundary = (BoundConstraints(model.hard_constraints, points[:, :coordinates], value_plan, backend)
                         if model.hard_constraints else None)
        if self.fixed is not None:
            backend.evaluate(self.fixed)

    def _network(self, parameters, retain):
        if len(self.messages) == 1:
            output, tape = self.messages[0][2].forward(parameters, retain)
            tapes = (tape,)
        else:
            parts, tapes = zip(*(block.forward(parameters, retain) for _, _, block in self.messages))
            output = self.xp.concatenate(parts, axis=0)
        if self.boundary is not None:
            output = self.boundary.forward(output[None, ...])[0]
        return output, tapes

    def predict(self, parameters):
        output, _ = self._network(parameters, retain=False)
        return self.derivatives.forward(output)

    def forward(self, parameters, retain=True):
        output, tape = self._network(parameters, retain)
        jet = self.derivatives.forward(output)
        if self.fixed is not None:
            jet = self.xp.concatenate((jet, self.fixed), axis=2)
        return jet, tape

    def pullback(self, adjoint, tapes):
        output_bar = self.derivatives.pullback(adjoint[..., :self.outputs])
        if self.boundary is not None:
            output_bar = self.boundary.pullback(output_bar[None, ...])[0]
        if len(self.messages) == 1:
            return self.messages[0][2].pullback(output_bar, tapes[0])
        parts = [block.pullback(output_bar[a:b], tape)
                 for (a, b, block), tape in zip(self.messages, tapes)]
        return tuple(sum(column) for column in zip(*parts))


class MeshShardJets:
    """Bind the disjoint graphs once and retain a primary-device evaluation path."""

    def __init__(self, model, batch, plan, count):
        backend = model.backend
        self.xp = backend.xp
        self.shards = tuple((rows, MeshJets(model, local, backend.array(local.points), plan))
                            for rows, local in batch.shards(count))
        self.parameter_shapes = tuple(backend.jax.ShapeDtypeStruct(value.shape, value.dtype)
                                      for value in model.parameters)
        positions = np.concatenate([rows for rows, _ in self.shards])
        order = np.empty_like(positions)
        order[positions] = np.arange(len(positions))
        self.order = order

    def forward(self, parameters, retain=True):
        jets, tapes = zip(*(operator.forward(parameters, retain=retain) for _, operator in self.shards))
        return self.xp.concatenate(jets, axis=1)[:, self.order], tapes

    def pullback(self, adjoint, tapes):
        parts = (operator.pullback(adjoint[:, rows], tape)
                 for (rows, operator), tape in zip(self.shards, tapes))
        return tuple(sum(column) for column in zip(*parts))
