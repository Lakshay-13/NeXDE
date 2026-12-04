"""Fit a coupled screened system on meshes in rotated frames."""

import argparse
from itertools import permutations
import json

import numpy as np

from mesh_operator import triangular_grid
from nexde import MeshData, SimplexMesh, mesh_operator_solver


def tetrahedral_grid(size, seed):
    axis = np.linspace(0., 1., size)
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1)
    grid[1:-1, 1:-1, 1:-1] += np.random.default_rng(seed).uniform(
        -.12, .12, (size-2, size-2, size-2, 3)) / (size-1)
    directions = [np.vstack((np.zeros(3, dtype=int), np.cumsum(steps, axis=0)))
                  for steps in permutations(np.eye(3, dtype=int))]
    cells = [np.ravel_multi_index((corners + origin).T, (size,)*3)
             for origin in np.ndindex(*(size-1,)*3) for corners in directions]
    return SimplexMesh(grid.reshape(-1, 3), cells)


def rotation(dimensions, angle):
    sine, cosine = np.sin(angle), np.cos(angle)
    matrix = np.eye(dimensions)
    matrix[:2, :2] = ((cosine, -sine), (sine, cosine))
    if dimensions == 3:
        other = np.eye(3)
        sine, cosine = np.sin(.7*angle), np.cos(.7*angle)
        other[1:, 1:] = ((cosine, -sine), (sine, cosine))
        matrix = other @ matrix
    return matrix


def sample(dimensions, size, seed):
    mesh = triangular_grid(size, size+1, seed) if dimensions == 2 else tetrahedral_grid(size, seed)
    centered = mesh.vertices - .5
    cross = [centered[:, i]*centered[:, j] for i in range(dimensions) for j in range(i+1, dimensions)]
    basis = np.column_stack((np.ones(len(centered)), centered, centered**2, *cross))
    amplitudes = np.random.default_rng(seed).uniform(-.6, .6, (basis.shape[1], dimensions+1))
    values = basis @ amplitudes
    axes = "xyz"[:dimensions]
    vectors = {f"f{axis}": values[:, i] for i, axis in enumerate(axes)}
    velocity = {f"u{axis}": .7*values[:, i] for i, axis in enumerate(axes)}
    return MeshData(mesh, {"g": values[:, -1], **vectors}, {"p": .35*values[:, -1], **velocity})


def change_frame(sample, matrix, translation, inputs, outputs):
    def mapped(values, group):
        rotated = np.column_stack([values[name] for name in group]) @ matrix.T
        return {**values, **dict(zip(group, rotated.T))}

    mesh = SimplexMesh(sample.mesh.vertices @ matrix.T + translation, sample.mesh.cells)
    return MeshData(mesh, mapped(sample.inputs, inputs), mapped(sample.observations, outputs))


def case(dimensions, levels):
    axes = tuple("xyz"[:dimensions])
    forces, velocity = tuple("f"+axis for axis in axes), tuple("u"+axis for axis in axes)

    def laplacian(name):
        return " + ".join(f"D({name},{axis},{axis})" for axis in axes)

    def divergence(names):
        return " + ".join(f"D({name},{axis})" for axis, name in zip(axes, names))

    equations = [f"{u} - .02*({laplacian(u)}) + .12*D(p,{axis})"
                 f" - .7*({f} - .02*({laplacian(f)})) - .042*D(g,{axis})"
                 for axis, u, f in zip(axes, velocity, forces)]
    equations.append(f"p - .018*({laplacian('p')}) + .08*({divergence(velocity)})"
                     f" - .35*(g - .018*({laplacian('g')})) - .056*({divergence(forces)})")
    conditions = [{"residual": [f"{u} - .7*{f}" for u, f in zip(velocity, forces)] + ["p - .35*g"], "weight": .4}]
    problem = {"coordinates": axes, "input_fields": ("g", *forces), "fields": ("p", *velocity),
               "equations": equations, "conditions": conditions, "width": 10, "layers": 2,
               "graph_levels": levels, "observation_weight": 2.,
               "equivariance": {"vector_inputs": (forces,), "vector_outputs": (velocity,)}}
    small = 5 if dimensions == 2 else 4
    train = tuple(sample(dimensions, small+i%2, 152+i) for i in range(8))
    original = (sample(dimensions, small+2, 262), sample(dimensions, small+1, 445))
    rotations = (rotation(dimensions, .73), rotation(dimensions, -1.17))
    translations = (np.arange(1, dimensions+1)*.6, -np.arange(1, dimensions+1)*.55)
    transformed = tuple(change_frame(data, matrix, offset, forces, velocity)
                        for data, matrix, offset in zip(original, rotations, translations))
    return problem, train, original, transformed, rotations


def fit_mesh(dimensions, device, dtype, steps, compile, graph_levels):
    problem, train, original, rotated, rotations = case(dimensions, graph_levels)
    model = mesh_operator_solver(**problem)
    fit = model.fit(train, steps, validation=rotated, accuracy_target=.10, optimizer="lbfgs", seed=882,
                    device=device, dtype=dtype, compile=compile)
    error = fit.report["validation"]["relative_l2_error"]
    if not fit.report["validation"]["target_met"]:
        raise RuntimeError(f"rotated held-out accuracy missed the target: {error:.6g}")
    errors = []
    for source, result, matrix in zip(fit.predict(original), fit.predict(rotated), rotations):
        expected = np.column_stack((source[:, 0], source[:, 1:] @ matrix.T))
        errors.append(float(np.max(np.abs(result - expected))))
    symmetry_error = max(errors)
    tolerance = 2e-10 if fit.report["dtype"] == "float64" else 1e-5
    if symmetry_error > tolerance:
        raise RuntimeError(f"predicted fields changed under a rigid motion: {symmetry_error:.6g}")
    return {**fit.report, "rigid_motion_max_absolute_error": symmetry_error, "rigid_motion_tolerance": tolerance}


def request(dimensions, device, dtype, steps, compile, graph_levels):
    problem, train, _, rotated, _ = case(dimensions, graph_levels)

    def payload(data):
        return {"mesh": {"vertices": data.mesh.vertices.tolist(), "cells": data.mesh.cells.tolist()},
                "inputs": {name: values.tolist() for name, values in data.inputs.items()},
                "observations": {name: values.tolist() for name, values in data.observations.items()}}

    training = {"optimizer": "lbfgs", "steps": steps, "seed": 882, "accuracy_target": .10, "device": device}
    training.update({key: value for key, value in (("dtype", dtype), ("compile", compile)) if value is not None})
    return {"problem": problem, "train": [payload(data) for data in train], "inputs": [payload(data) for data in rotated],
            "validation": [payload(data) for data in rotated], "training": training}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimensions", type=int, choices=(2, 3), default=2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float64"))
    parser.add_argument("--steps", type=int, default=140)
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--graph-levels", type=int, default=3)
    parser.add_argument("--request", action="store_true", help="emit a request for the JSON CLI or MCP tool")
    args = parser.parse_args()
    action = request if args.request else fit_mesh
    print(json.dumps(action(args.dimensions, args.device, args.dtype, args.steps, args.compile, args.graph_levels),
                     allow_nan=False))


if __name__ == "__main__":
    main()
