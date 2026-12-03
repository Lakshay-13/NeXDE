"""Bind CUDA pointwise affine equations to a reusable MSE and adjoint kernel."""

from copy import copy
from functools import cache
from importlib.resources import files

import numpy as np

from ._readout import _affine_residual


_BLOCK_SIZE = 128
_MAX_EQUATIONS = 4
_MAX_TABLE_ENTRIES = 1 << 19


@cache
def _kernel_source():
    path = files(__package__).joinpath("data", "cuda_jets", "nexde_affine_mse.ptx")
    return path.read_bytes() + b"\0" if path.is_file() else None


def _host_operands(device_values, backend):
    present = [value for value in device_values if value is not None]
    if not present:
        return iter([None] * len(device_values))
    flat = backend.host(backend.xp.concatenate([value.reshape(-1) for value in present]))
    boundaries = np.cumsum([value.size for value in present[:-1]])
    arrays = iter(part.reshape(value.shape) for part, value in zip(np.split(flat, boundaries), present))
    return (None if value is None else next(arrays) for value in device_values)


def _bind_term(term, backend, shape, equations):
    planes, rows, components = shape
    transform = term.transform
    constraints = {} if transform is None else transform.constraints
    operands = [value for lift, factor, _ in constraints.values() for value in (*lift, *factor)]
    operands += [value for graph in term.graphs for value in graph.fixed]
    operands += [term.sample_weights]
    host = _host_operands(operands, backend)
    zero = np.zeros(shape, dtype=np.float32)
    values_at_zero = zero
    if transform is not None:
        transform = copy(transform)
        transform.xp = np
        transform.constraints = {
            component: (tuple(next(host) for _ in lift), tuple(next(host) for _ in factor), outputs)
            for component, (lift, factor, outputs) in constraints.items()
        }
        values_at_zero = transform.forward(zero)

    offsets = np.zeros((equations, rows), dtype=np.float32)
    slopes = np.zeros((equations, *shape), dtype=np.float32)
    weights = np.zeros((equations, rows), dtype=np.float32)
    masks = np.zeros((equations, rows), dtype=np.uint32)
    unit = np.ones(rows, dtype=np.float32)
    for equation, bound in enumerate(term.graphs):
        graph = copy(bound)
        graph.xp = np
        graph.fixed = [next(host) for _ in graph.fixed]
        values = graph.values(values_at_zero)
        offsets[equation] = values[graph.root]
        mask = 0
        for (plane, component), direction in graph.gradients(unit, values):
            slopes[equation, plane, :, component] += direction
            constraint = constraints.get(component)
            inputs = ((b for _, b, _ in transform.rules[plane])
                      if constraint is not None and plane in constraint[2] else (plane,))
            for input_plane in inputs:
                mask |= 1 << (input_plane * components + component)
        if transform is not None:
            slopes[equation] = transform.pullback(slopes[equation])
        masks[equation] = mask
    sample_weights = next(host)
    weights[:len(term.graphs)] = (term.weight / rows if sample_weights is None
                                  else term.weight * sample_weights)
    return offsets, slopes, weights, masks


class _AffineMSE:
    def __init__(self, source, backend, offsets, slopes, weights, masks):
        self.xp = backend.xp
        self.source = source
        self.inputs = (*map(backend.array, (offsets, slopes, weights)), self.xp.array(masks, dtype=self.xp.uint32))
        backend.evaluate(self.inputs)
        equations, planes, rows, components = slopes.shape
        self.scalars = rows, components, planes, equations
        self.blocks = (rows + _BLOCK_SIZE - 1) // _BLOCK_SIZE

    def __call__(self, jet):
        adjoints, losses = self.xp.fast.precompiled_cuda_kernel(
            name="nexde_affine_mse", compiled_source=self.source,
            inputs=(jet, *self.inputs), scalars=self.scalars, output_shapes=(jet.shape, (self.blocks,)),
            output_dtypes=(jet.dtype, jet.dtype), grid=(self.blocks * _BLOCK_SIZE, 1, 1),
            threadgroup=(_BLOCK_SIZE, 1, 1), ensure_row_contiguous=True,
        )
        return self.xp.sum(losses), adjoints, None


def bind_affine_mse(terms, ranges, backend):
    """Prepare bounded float32 tables for an affine, pointwise CUDA objective."""
    if not hasattr(backend.xp.fast, "precompiled_cuda_kernel"):
        return None
    planes, components = len(terms[0].plan.keys), terms[0].components
    equations = max(len(term.graphs) for term in terms)
    rows = ranges[-1][1]
    if (equations > _MAX_EQUATIONS or planes * components > 32
            or equations * planes * rows * components > _MAX_TABLE_ENTRIES):
        return None
    for term, (start, stop) in zip(terms, ranges):
        count = stop - start
        if term.loss_function != "mse" or any(
            graph.row_counts[graph.root] != count or graph.maps or graph.tensors or graph.parameter_slots
            or not _affine_residual(graph)
            or any(active and node.op == "pow" and node.value == 0
                   for active, (node, _) in zip(graph.active, graph.nodes))
            for graph in term.graphs
        ):
            return None
    source = _kernel_source()
    if source is None:
        return None
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if any(not 0 < np.float32(term.weight) <= np.finfo(np.float32).max for term in terms):
            return None
        tables = [_bind_term(term, backend, (planes, stop - start, components), equations)
                  for term, (start, stop) in zip(terms, ranges)]
    offsets, slopes, weights, masks = (np.concatenate([table[i] for table in tables], axis=axis)
                                       for i, axis in enumerate((1, 2, 1, 1)))
    if not (np.isfinite(offsets).all() and np.isfinite(slopes).all() and np.isfinite(weights).all()
            and all(np.any(table[2] > 0) for table in tables)):
        return None
    return _AffineMSE(source, backend, offsets, slopes, weights, masks)
