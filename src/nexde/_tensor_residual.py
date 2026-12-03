"""Bind pointwise tensor expressions to the selected array runtime."""

from math import prod

import numpy as np


TENSOR_NODES = frozenset(("tensor_pack", "tensor_entry", "tensor_call"))


class BoundTensor:
    """Keep tensor operands shaped in callbacks and flattened in the residual graph."""

    def __init__(self, node, backend, shape, input_shapes, input_rows, cloud_rows):
        self.op = node.op
        self.xp = backend.xp
        self.dtype = backend.dtype
        self.shape = shape
        self.input_shapes = input_shapes
        self.input_points = tuple(None if rows is None else rows // prod(dims)
                                  for rows, dims in zip(input_rows, input_shapes, strict=True))
        counts = set(self.input_points) - {None}
        if len(counts) > 1:
            raise ValueError("tensor operation arguments need the same number of points")
        self.points = next(iter(counts), cloud_rows)
        self.rows = self.points * prod(shape)
        self.entry = node.value if self.op == "tensor_entry" else None
        self.call = node.value if self.op == "tensor_call" else None
        if self.entry is not None:
            mask = np.zeros(prod(input_shapes[0]))
            mask[self.entry] = 1.
            self.entry_mask = backend.array(mask)
            backend.evaluate(self.entry_mask)

    def _arguments(self, flat):
        xp = self.xp
        return tuple(value.reshape((self.points, *shape)) if count is not None else
                     xp.broadcast_to(value, (self.points, *shape))
                     for value, shape, count in zip(flat, self.input_shapes, self.input_points, strict=True))

    def _check(self, value, shape, role):
        if getattr(value, "shape", None) != shape or getattr(value, "dtype", None) != self.dtype:
            raise ValueError(f"tensor operation {self.call.name!r} {role} must return a {self.dtype} array of shape {shape}")
        return value

    def forward(self, flat):
        inputs = self._arguments(flat)
        if self.op == "tensor_pack":
            return self.xp.stack(inputs, axis=1).reshape(-1)
        if self.op == "tensor_entry":
            return inputs[0].reshape(self.points, -1)[:, self.entry]
        value = self.call.evaluate(self.xp, *inputs)
        return self._check(value, (self.points, *self.shape), "evaluation").reshape(-1)

    def reverse(self, flat, value, cotangent):
        if self.op == "tensor_pack":
            bars = cotangent.reshape(self.points, -1)
            return tuple(bars[:, i] for i in range(len(flat)))
        if self.op == "tensor_entry":
            return ((cotangent[:, None] * self.entry_mask).reshape(-1),)
        inputs = self._arguments(flat)
        shape = (self.points, *self.shape)
        bars = self.call.pullback(self.xp, inputs, value.reshape(shape), cotangent.reshape(shape))
        if not isinstance(bars, (tuple, list)) or len(bars) != len(inputs):
            raise ValueError(f"tensor operation {self.call.name!r} pullback must return one array per argument")
        return tuple(self._check(bar, arg.shape, f"pullback argument {i + 1}").reshape(-1)
                     for i, (bar, arg) in enumerate(zip(bars, inputs, strict=True)))

    def columns(self, flat, value, tangents):
        """Move readout Jacobian columns through the pointwise linearization."""
        width = next(column.shape[1] for column in tangents if column is not None)
        xp = self.xp
        if self.op == "tensor_entry":
            return tangents[0].reshape(self.points, -1, width)[:, self.entry]
        inputs = self._arguments(flat)
        columns = tuple(column.reshape((*arg.shape, width)) if column is not None else
                        xp.zeros_like(xp.broadcast_to(arg[..., None], (*arg.shape, width)))
                        for arg, column in zip(inputs, tangents, strict=True))
        if self.op == "tensor_pack":
            return xp.stack(columns, axis=1).reshape(self.rows, width)
        shape = (self.points, *self.shape)
        result = value.reshape(shape)
        forward = self.call.pushforward
        return xp.stack([self._check(forward(xp, inputs, result, tuple(col[..., i] for col in columns)), shape,
                                     "pushforward").reshape(-1) for i in range(width)], axis=1)
