"""Invariant mesh features and covariant vector readout."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TypedDict

import numpy as np


class MeshEquivariance(TypedDict, total=False):
    """Input and output fields that transform as physical vectors."""

    vector_inputs: Sequence[Sequence[str]]
    vector_outputs: Sequence[Sequence[str]]


def _mesh_positional_encoding(value, equivariance):
    if value is None:
        return equivariance is None
    if type(value) is not bool:
        raise ValueError("positional_encoding must be a boolean or None")
    if value and equivariance is not None:
        raise ValueError("equivariant mesh operators require positional_encoding=False")
    return value


def _vector_groups(raw, names, dimensions, label):
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise ValueError(f"equivariance {label} must be an array of vector groups")
    groups, used = [], set()
    for group in raw:
        if (not isinstance(group, Sequence) or isinstance(group, (str, bytes))
                or len(group) != dimensions or any(not isinstance(name, str) or name not in names for name in group)):
            raise ValueError(f"each equivariance {label} group must name {dimensions} fields in coordinate order")
        if len(set(group)) != dimensions or used.intersection(group):
            raise ValueError(f"equivariance {label} components must be distinct across vector groups")
        used.update(group)
        groups.append(tuple(names.index(name) for name in group))
    return tuple(groups), tuple(index for index, name in enumerate(names) if name not in used)


@dataclass(frozen=True)
class _MeshEquivariance:
    vector_inputs: tuple
    scalar_inputs: tuple
    vector_outputs: tuple
    scalar_outputs: tuple

    @classmethod
    def parse(cls, spec, inputs, outputs, dimensions):
        if spec is None:
            return None
        if not isinstance(spec, Mapping) or set(spec) - {"vector_inputs", "vector_outputs"}:
            raise ValueError("equivariance must be an object containing only vector_inputs and vector_outputs")
        return cls(*_vector_groups(spec.get("vector_inputs", ()), inputs, dimensions, "vector_inputs"),
                   *_vector_groups(spec.get("vector_outputs", ()), outputs, dimensions, "vector_outputs"))

    def spec(self, inputs, outputs):
        return {"vector_inputs": tuple(tuple(inputs[index] for index in group) for group in self.vector_inputs),
                "vector_outputs": tuple(tuple(outputs[index] for index in group) for group in self.vector_outputs)}

    @property
    def node_features(self):
        inputs = len(self.vector_inputs)
        return len(self.scalar_inputs) + inputs*(inputs+1)//2 + 1

    @property
    def edge_features(self):
        return 1 + 3*len(self.vector_inputs)

    def head_shapes(self, width):
        coefficients = len(self.vector_outputs) * (1 + len(self.vector_inputs))
        node_outputs = len(self.scalar_outputs) + coefficients
        shapes = ((width, node_outputs), (node_outputs,))
        if coefficients:
            shapes += ((width, coefficients), (coefficients,))
        return shapes


def _equivariant_features(layout, nodes, offsets, source, target, degree, edge_levels):
    """Build scalars from dot products and vectors from relative positions or sampled fields."""
    vectors = nodes[:, layout.vector_inputs] if layout.vector_inputs else None
    boundary_start = -2 if edge_levels is not None else -1
    node_features = [nodes[:, layout.scalar_inputs], nodes[:, boundary_start:]]
    edge_features = [np.sum(offsets*offsets, axis=1, keepdims=True)]
    if edge_levels is not None:
        edge_features.append(edge_levels)
    if vectors is not None:
        gram = vectors @ vectors.swapaxes(1, 2)
        a, b = np.triu_indices(len(layout.vector_inputs))
        node_features.append(gram[:, a, b])
        near, far = vectors[target], vectors[source]
        edge_features.extend((np.sum(near*offsets[:, None, :], axis=2),
                              np.sum(far*offsets[:, None, :], axis=2), np.sum(near*far, axis=2)))
    node_basis = edge_basis = None
    if layout.vector_outputs:
        displacement = np.zeros((len(nodes), offsets.shape[1]), dtype=offsets.dtype)
        np.add.at(displacement, target, offsets)
        node_basis = (displacement/degree[:, None])[:, None, :]
        edge_basis = offsets[:, None, :]
        if vectors is not None:
            node_basis = np.concatenate((node_basis, vectors), axis=1)
            edge_basis = np.concatenate((edge_basis, far), axis=1)
    return np.concatenate(node_features, axis=1), np.concatenate(edge_features, axis=1), node_basis, edge_basis


class _VectorReadout:
    """Learn scalar weights of covariant node and edge vectors."""

    def __init__(self, layout, node_basis, edge_basis, scale, receiver, to_indices):
        self.node_basis = node_basis
        self.edge_basis = edge_basis
        self.scale = scale[:, :, None]
        self.receiver = receiver
        self.scalars = len(layout.scalar_outputs)
        self.vectors = len(layout.vector_outputs)
        self.xp = receiver.backend.xp
        packed = (*layout.scalar_outputs, *(index for vector in layout.vector_outputs for index in vector))
        self.pack = to_indices(packed, receiver.backend)
        self.unpack = to_indices(np.argsort(packed), receiver.backend)

    def forward(self, nodes, edges, parameters):
        node, offset, edge, edge_offset = parameters
        coefficients = nodes @ node + offset
        local = coefficients[:, self.scalars:].reshape(len(nodes), self.vectors, -1) @ self.node_basis[:len(nodes)]
        vectors = (edges @ edge + edge_offset).reshape(len(edges), self.vectors, -1) @ self.edge_basis
        messages = self.receiver(vectors) * self.scale
        vector = (local + messages[:len(nodes)]).reshape(len(nodes), -1)
        output = self.xp.concatenate((coefficients[:, :self.scalars], vector), axis=1)
        return output[:, self.unpack]

    def pullback(self, output_bar, nodes, edges, parameters):
        xp = self.xp
        node, _, edge, _ = parameters
        packed = output_bar[:, self.pack]
        vector_bar = packed[:, self.scalars:].reshape(len(nodes), self.vectors, -1)
        local = vector_bar @ xp.swapaxes(self.node_basis[:len(nodes)], 1, 2)
        node_coefficients = xp.concatenate((packed[:, :self.scalars], local.reshape(len(nodes), -1)), axis=1)
        # Only fine vertices have output cotangents. Coarse vertices still receive gradients through messages.
        padding = (self.receiver.size - len(nodes), self.vectors, self.edge_basis.shape[-1])
        vectors = xp.concatenate((vector_bar, xp.broadcast_to(xp.zeros_like(vector_bar[:1]), padding)), axis=0)
        incoming = (vectors * self.scale)[self.receiver.groups]
        edge_coefficients = (incoming @ xp.swapaxes(self.edge_basis, 1, 2)).reshape(len(edges), -1)
        gradients = (nodes.T @ node_coefficients, xp.sum(node_coefficients, axis=0),
                     edges.T @ edge_coefficients, xp.sum(edge_coefficients, axis=0))
        return node_coefficients @ node.T, edge_coefficients @ edge.T, gradients
