"""Experiment binding pointwise affine MSE residuals to one CUDA kernel per group."""

from copy import copy
from pathlib import Path

import numpy as np

from nexde import MLP, Trainer
from nexde._readout import _affine_residual
from nexde.solver import _TermGroup


BLOCK_SIZE = 128
MAX_EQUATIONS = 4
MAX_ENTRIES = 1 << 19


def _pointwise_affine(graph):
    return (not graph.maps and not graph.tensors and not graph.parameter_slots
            and _affine_residual(graph))


def _host_arrays(arrays, backend):
    """Fetch all fixed operands in one copy while restoring their original shapes."""
    present = [value for value in arrays if value is not None]
    if not present:
        return [None] * len(arrays)
    shapes = [value.shape for value in present]
    lengths = [value.size for value in present]
    flat = backend.host(backend.xp.concatenate([value.reshape(-1) for value in present]))
    operands = iter(array.reshape(shape) for array, shape in zip(np.split(flat, np.cumsum(lengths[:-1])), shapes))
    return [None if value is None else next(operands) for value in arrays]


def _bind_term(term, backend, length, equations, planes, components):
    transform = term.transform
    if transform is not None:
        transform = copy(transform)
        transform.xp = np
        operands = [value for lift, factor, _ in transform.constraints.values() for value in (*lift, *factor)]
        bound = iter(_host_arrays(operands, backend))
        transform.constraints = {component: (tuple(next(bound) for _ in lift), tuple(next(bound) for _ in factor),
                                               outputs)
                                 for component, (lift, factor, outputs) in transform.constraints.items()}
    empty = np.zeros((planes, length, components), dtype=np.float32)
    transformed = empty if transform is None else transform.forward(empty)
    offsets = np.zeros((equations, length), dtype=np.float32)
    slopes = np.zeros((equations, planes, length, components), dtype=np.float32)
    scales = np.zeros((equations, length), dtype=np.float32)
    if term.sample_weights is None:
        weight = term.weight / length
    else:
        weight = term.weight * backend.host(term.sample_weights)
    seed = np.ones(length, dtype=np.float32)
    for equation, original in enumerate(term.graphs):
        graph = copy(original)
        graph.xp = np
        graph.fixed = _host_arrays(original.fixed, backend)
        values = graph.values(transformed)
        offsets[equation] = values[graph.root]
        for (slot, field), direction in graph.gradients(seed, values):
            slopes[equation, slot, :, field] += direction
        if transform is not None:
            slopes[equation] = transform.pullback(slopes[equation])
        scales[equation] = weight
    return offsets, slopes, scales


class BoundAffineMSE:
    def __init__(self, backend, program, offsets, slopes, weights):
        self.xp = backend.xp
        self.program = program
        self.coefficients = tuple(backend.array(x) for x in (offsets, slopes, weights))
        backend.evaluate(self.coefficients)
        equations, planes, rows, width = slopes.shape
        self.blocks = (rows + BLOCK_SIZE - 1) // BLOCK_SIZE
        self.scalars = rows, width, planes, equations

    def __call__(self, jet, coefficients, weights):
        if self.program is None:
            offsets, slopes, weight = self.coefficients
            residual = offsets + self.xp.sum(slopes * jet[None], axis=(1, 3))
            directions = (2 * weight * residual)[:, None, :, None]
            return self.xp.sum((residual * residual) * weight), self.xp.sum(slopes * directions, axis=0), None
        adjoints, losses = self.xp.fast.precompiled_cuda_kernel(
            name="nexde_affine_mse", compiled_source=self.program,
            inputs=(jet, *self.coefficients), scalars=self.scalars,
            output_shapes=(jet.shape, (self.blocks,)), output_dtypes=(jet.dtype, jet.dtype),
            grid=(self.blocks * BLOCK_SIZE, 1, 1), threadgroup=(BLOCK_SIZE, 1, 1),
            ensure_row_contiguous=True,
        )
        return self.xp.sum(losses), adjoints, None


def bind_affines(group, backend, program):
    if type(group) is not _TermGroup or group.operator is not None or group.shared_points:
        return None
    terms = group.terms
    if not all(term.loss_function == "mse" and all(_pointwise_affine(graph) for graph in term.graphs)
               for term in terms):
        return None
    equations = max(len(term.graphs) for term in terms)
    planes, width = len(group.plan.keys), terms[0].components
    rows = group.ranges[-1][-1]
    if equations > MAX_EQUATIONS or equations * planes * rows * width > MAX_ENTRIES:
        return None
    tables = [_bind_term(term, backend, stop - start, equations, planes, width)
              for term, (start, stop) in zip(terms, group.ranges)]
    offsets, slopes, weights = (np.concatenate([table[i] for table in tables], axis=axis)
                                for i, axis in enumerate((1, 2, 1)))
    if not all(np.isfinite(values).all() for values in (offsets, slopes, weights)):
        return None
    return BoundAffineMSE(backend, program, offsets, slopes, weights)


def install(filename):
    """Enable the experimental route in an ordinary installed-wheel Trainer."""
    program = None if filename is None else Path(filename).read_bytes() + b"\0"
    baseline = Trainer._bind_terms
    selected = []

    def bind(trainer, terms):
        baseline(trainer, terms)
        backend = trainer.backend
        if (backend.gpu_kernel != "cuda" or not trainer.compiled or trainer.optimizer != "adam"
                or type(trainer.model) is not MLP or trainer.model.coefficient_names
                or trainer._dynamic_weights):
            return
        with backend.scope():
            for group in trainer.groups:
                operation = bind_affines(group, backend, program)
                if operation is not None:
                    group.loss_and_adjoint = operation
                    selected.append(operation.scalars)

    Trainer._bind_terms = bind
    return selected
