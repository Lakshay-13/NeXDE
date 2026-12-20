"""Joint least-squares updates of a dense network's final layer and coefficients."""

import math

import numpy as np

from ._activation import scaled_affines
from .expression import _ROW_OPERATORS
from .jets import affine, forward, initial_jet


_INITIAL_DAMPING = 1e-4
_MIN_DAMPING = 1e-12
_MAX_DAMPING = 1e12


def _affine_residual(graph):
    """Check whether the bound residual has a constant parameter Jacobian."""
    for index, (node, args) in enumerate(graph.nodes):
        if not graph.active[index]:
            continue
        op = node.op
        if op in ("field", "coefficient", "add", "sub", "neg", "tensor_pack", "tensor_entry") or op in _ROW_OPERATORS:
            continue
        if op == "mul" and not (graph.active[args[0]] and graph.active[args[1]]):
            continue
        if op == "div" and not graph.active[args[1]]:
            continue
        if op == "pow" and node.value in (0, 1):
            continue
        return False
    return True


class _DampedQR:
    """Solve a column-scaled, damped least-squares system on the fitting device."""

    def __init__(self, backend, rows, columns, compiled):
        self.backend = backend
        xp = backend.xp
        self.identity = backend.array(np.eye(columns))
        self.zero = xp.zeros_like(self.identity[0])
        self.portable = backend.kind == "mlx" or backend.device == "mps"
        if not self.portable:
            self.solve = backend.compile(self._solve, compiled)
            return
        self.rows = backend.array(np.arange(rows + columns))
        self.columns = backend.array(np.arange(columns + 1))
        self.positions = self.columns[:-1]
        self.pivots = (tuple(xp.array(k, dtype=xp.int32) for k in range(columns))
                       if backend.kind == "mlx" else tuple(range(columns)))
        enable_compile = compiled and backend.kind == "mlx"
        self.reflect = backend.compile(self._reflect, enable_compile)
        self.substitute = backend.compile(self._substitute, enable_compile)

    def _take(self, matrix, pivot, axis):
        if self.backend.kind == "mlx":
            return self.backend.xp.take(matrix, pivot, axis=axis)
        return matrix[pivot] if axis == 0 else matrix[:, pivot]

    def _reflect(self, matrix, pivot):
        xp = self.backend.xp
        column = xp.where(self.rows >= pivot, self._take(matrix, pivot, 1), 0)
        leading = self._take(column, pivot, 0)
        norm = xp.sqrt(xp.sum(column * column))
        diagonal = xp.where(leading >= 0, -norm, norm)
        vector = xp.where(self.rows == pivot, column - diagonal, column)
        squared_norm = xp.sum(vector * vector)
        factor = 2 / xp.where(squared_norm > 0, squared_norm, 1)
        projection = xp.where(self.columns >= pivot, factor * (vector @ matrix), 0)
        return matrix - vector[:, None] * projection

    def _substitute(self, triangle, rhs, solution, pivot):
        xp = self.backend.xp
        row = self._take(triangle, pivot, 0)
        diagonal = self._take(row, pivot, 0)
        value = (self._take(rhs, pivot, 0) - row @ solution) / diagonal
        return xp.where(self.positions == pivot, value, solution)

    def _solve(self, matrix, rhs):
        backend, xp = self.backend, self.backend.xp
        if backend.kind == "numpy":
            return np.linalg.lstsq(matrix, rhs, rcond=None)[0]
        orthogonal, upper = xp.linalg.qr(matrix, mode="reduced")
        projected = orthogonal.T @ rhs
        if backend.kind == "jax":
            return backend.jax.scipy.linalg.solve_triangular(upper, projected)
        return xp.linalg.solve_triangular(upper, projected[:, None], upper=True)[:, 0]

    def __call__(self, jacobian, residual, damping):
        xp = self.backend.xp
        matrix = xp.concatenate((jacobian, math.sqrt(damping) * self.identity), axis=0)
        rhs = xp.concatenate((-residual, self.zero))
        if not self.portable:
            return self.solve(matrix, rhs)

        augmented = xp.concatenate((matrix, rhs[:, None]), axis=1)
        for pivot in self.pivots:
            augmented = self.reflect(augmented, pivot)
        size = jacobian.shape[1]
        triangle, reduced = augmented[:size, :size], augmented[:size, -1]
        solution = self.zero
        for pivot in reversed(self.pivots):
            solution = self.substitute(triangle, reduced, solution, pivot)
        return solution


class ReadoutLeastSquares:
    """Keep the hidden layers fixed and jointly refine the output and PDE coefficients."""

    def __init__(self, model, groups, compiled, *, projected=()):
        self.model = model
        self.groups = groups
        self.projected = projected
        self.backend = model.backend
        self.xp = self.backend.xp
        self.compiled = compiled
        self.damping = _INITIAL_DAMPING
        self.accepted = 0
        self.readout_start = 2 * (len(model.widths) - 2)
        self.weight_shape = model.parameters[self.readout_start].shape
        self.weight_size = math.prod(self.weight_shape)
        self.bias_end = self.weight_size + self.weight_shape[1]
        self.coefficient_count = len(model.coefficient_names)
        self.column_count = self.bias_end + self.coefficient_count
        self._basis = None
        self._hidden = None
        self._qr = None
        self._column_indices = None
        terms = [term for group in groups for term in group.terms] + [group.term for group in projected]
        if any(term.loss_function != "mse" for term in terms):
            raise ValueError("the readout optimizer requires MSE residuals")
        for term in terms:
            for graph in term.graphs:
                for index, block in graph.tensors.items():
                    if graph.active[index] and block.call is not None and block.call.pushforward is None:
                        raise ValueError(f"the readout optimizer needs a pushforward for tensor operation {block.call.name!r}")
        self._affine = all(_affine_residual(graph) for term in terms for graph in term.graphs)
        self._scaled_jacobian = None
        self._needs_row_columns = bool(projected) or any(graph.maps or graph.tensors for term in terms for graph in term.graphs)

    def _prepare(self, parameters):
        start = self.readout_start
        hidden = (*parameters[:start], *parameters[start + 2:])
        if self._hidden is not None and all(a is b for a, b in zip(hidden, self._hidden, strict=True)):
            return
        xp = self.xp
        effective = scaled_affines(parameters, self.model.adaptive_activation)
        basis = []
        for group in self.groups:
            _, tape = forward(effective, group.stack, group.plan, xp, accelerator=group.accelerator,
                              activations=group.activations)
            features = tape[-1][0]
            if features.ndim == 2:
                features = initial_jet(features, group.plan, xp)
            basis.extend((term, features[:, a:b]) for term, (a, b) in zip(group.terms, group.ranges))
        self.backend.evaluate(tuple(features for _, features in basis))
        self._basis = tuple(basis)
        self._hidden = hidden
        self._scaled_jacobian = None
        if self._needs_row_columns and self._column_indices is None:
            self._column_indices = self.backend.array(np.arange(self.column_count))
            self._component_indices = self.backend.array(np.arange(self.weight_shape[1]))
            self.backend.evaluate(self._column_indices, self._component_indices)

    def _split(self, vector):
        weights = vector[:self.weight_size].reshape(self.weight_shape)
        bias = vector[self.weight_size:self.bias_end]
        coefficients = vector[self.bias_end:] if self.coefficient_count else None
        return weights, bias, coefficients

    def _columns(self, term, features, jets, graph, values, residual):
        xp = self.xp
        parts = {}
        for slot, partial in graph.gradients(xp.ones_like(residual), values, per_row_coefficients=True):
            parts[slot] = parts[slot] + partial if slot in parts else partial
        zero = xp.zeros_like(residual)
        bars = xp.stack([xp.stack([parts.get((slot, output), zero) for output in range(jets.shape[-1])], axis=1)
                         for slot in range(jets.shape[0])])
        if term.transform is not None:
            bars = term.transform.pullback(bars)
        weights = xp.einsum("snj,snc->njc", features, bars).reshape(residual.shape[0], self.weight_size)
        columns = (weights, bars[0])
        if self.coefficient_count:
            columns += (xp.stack([parts.get((None, k), zero) for k in range(self.coefficient_count)], axis=1),)
        return xp.concatenate(columns, axis=1)

    def _row_columns(self, term, features, graph, values):
        xp = self.xp
        offset = 0 if features is None else self.bias_end

        def field_columns(slot, component):
            design = features[slot] if term.transform is None else term.transform.feature_tangent(
                features, component, slot)
            mask = self._component_indices == component
            weights = (design[:, :-1, None] * mask).reshape((-1, self.weight_size))
            columns = (weights, design[:, -1:] * mask)
            if self.coefficient_count:
                zero = xp.zeros_like(self._column_indices[self.bias_end:])
                columns += (xp.broadcast_to(zero, (design.shape[0], self.coefficient_count)),)
            return xp.concatenate(columns, axis=1)

        def coefficient_columns(index, rows):
            which = (self._column_indices == offset + index) * xp.ones_like(self._column_indices)
            return xp.broadcast_to(which, (rows, self.column_count))

        return graph.tangents(values, field_columns, coefficient_columns)

    def _inputs(self, vector):
        weights, bias, coefficients = self._split(vector)
        for term, features in self._basis:
            raw = affine(features, weights, bias, self.xp)
            jets = term.transform.forward(raw) if term.transform is not None else raw
            yield term, features, jets, coefficients
        for group in self.projected:
            yield group.term, None, group.jet, vector

    def _residual_system(self, vector, linearize):
        xp = self.xp
        residuals, matrices = [], []
        for term, features, jets, coefficients in self._inputs(vector):
            design = None
            if linearize and features is not None and any(graph.maps or graph.tensors for graph in term.graphs):
                bias = xp.concatenate((xp.ones_like(features[:1, :, :1]), xp.zeros_like(features[1:, :, :1])), axis=0)
                design = xp.concatenate((features, bias), axis=2)
            for graph, samples, scale in term.objectives:
                values = graph.values(jets, coefficients)
                residual = values[graph.root]
                if samples is None:
                    scales = math.sqrt(term.weight * scale / residual.shape[0]) * xp.ones_like(residual)
                else:
                    if samples.shape != residual.shape:
                        raise ValueError("sample weights must have one entry per residual row")
                    scales = xp.sqrt(term.weight * samples)
                residuals.append(scales * residual)
                if linearize:
                    if features is None or graph.maps or graph.tensors:
                        columns = self._row_columns(term, design, graph, values)
                    else:
                        columns = self._columns(term, features, jets, graph, values, residual)
                    matrices.append(scales[:, None] * columns)
        return xp.concatenate(residuals), xp.concatenate(matrices, axis=0) if linearize else None

    def transfer(self):
        """Solve the affine target's weighted system in one rank-revealing least-squares solve."""
        if not self._affine:
            raise ValueError("one-shot transfer requires affine equations and conditions. "
                             "For nonlinear residuals use warm_start with optimizer='readout'")
        if self.backend.device != "cpu":
            raise ValueError("one-shot transfer uses NumPy on device='cpu'. "
                             "For device-native refinement use warm_start with optimizer='readout'")
        self._prepare(self.model.parameters)
        zero = np.zeros(self.column_count, dtype=self.model.parameters[0].dtype)
        offset, design = self._residual_system(zero, True)
        if not (np.isfinite(offset).all() and np.isfinite(design).all()):
            raise FloatingPointError("nonfinite one-shot transfer system")
        vector, _, rank, singular = np.linalg.lstsq(design, -offset, rcond=None)
        if not np.isfinite(vector).all():
            raise FloatingPointError("nonfinite transferred weights")
        weights, bias, coefficients = self._split(vector)
        i = self.readout_start
        parameters = self.model.parameters
        updated = (*parameters[:i], weights, bias, *parameters[i + 2:])
        self.model._set_state(updated if coefficients is None else (*updated, coefficients))
        self.accepted = 1
        return {"rows": len(offset), "columns": self.column_count, "rank": int(rank),
                "smallest_singular_value": float(singular[-1])}

    def advance(self, parameters, lr):
        xp = self.xp
        count = len(self.model.parameters)
        self._prepare(parameters[:count])
        start = self.readout_start
        columns = (parameters[start].reshape(-1), parameters[start + 1])
        if self.coefficient_count:
            columns += (parameters[-1],)
        vector = xp.concatenate(columns)
        cached = self._scaled_jacobian
        residual, jacobian = self._residual_system(vector, cached is None)
        squared_loss = residual @ residual
        if cached is None:
            norms = xp.sqrt(xp.sum(jacobian * jacobian, axis=0))
            loss, largest_norm = map(float, self.backend.host(xp.stack((squared_loss, xp.max(norms)))))
            if not math.isfinite(loss) or not math.isfinite(largest_norm):
                raise FloatingPointError("nonfinite residual or Jacobian before readout update")
            floor = max(1e-8 * largest_norm, 1e-20)
            scales = xp.where(norms > floor, norms, floor)
            matrix = jacobian / scales
            if self._affine:
                self._scaled_jacobian = matrix, scales
        else:
            loss = float(self.backend.host(squared_loss))
            if not math.isfinite(loss):
                raise FloatingPointError("nonfinite residual before readout update")
            matrix, scales = cached
        if self._qr is None:
            self._qr = _DampedQR(self.backend, residual.shape[0], vector.shape[0], self.compiled)
        delta = self._qr(matrix, residual, self.damping) / scales
        candidate = vector + lr * delta
        trial, _ = self._residual_system(candidate, False)
        candidate_loss = float(self.backend.host(trial @ trial))
        if not math.isfinite(candidate_loss) or candidate_loss >= loss:
            self.damping = min(self.damping * 8, _MAX_DAMPING)
            return parameters, loss
        weights, bias, coefficients = self._split(candidate)
        updated = (*parameters[:start], weights, bias, *parameters[start + 2:count])
        self.accepted += 1
        self.damping = max(self.damping / 4, _MIN_DAMPING)
        return updated if coefficients is None else (*updated, coefficients), loss

    def restore(self, damping, accepted, iteration):
        if (type(damping) not in (float, int) or not _MIN_DAMPING <= damping <= _MAX_DAMPING or
                type(accepted) is not int or not 0 <= accepted <= iteration):
            raise ValueError("invalid readout checkpoint state")
        self.damping, self.accepted = damping, accepted
