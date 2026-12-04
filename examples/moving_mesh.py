"""Fit two coupled diffusion equations on prescribed moving simplex meshes."""

import argparse
from dataclasses import replace
import json

import numpy as np

from equivariant_mesh import rotation, tetrahedral_grid
from mesh_operator import triangular_grid
from nexde import MeshData, SimplexMesh, mesh_operator_solver


AMPLITUDES = ("(.52 + .23*t - .08*t**2)", "(.66 - .24*t + .11*t**2)")
RATES = ("(.23 - .16*t)", "(-.24 + .22*t)")


def trajectory(dimensions, size, seed, times):
    mesh = triangular_grid(size, size+1, seed) if dimensions == 2 else tetrahedral_grid(size, seed)
    rng = np.random.default_rng(seed)
    base = mesh.vertices
    growth = rng.uniform(-.12, .18, dimensions)
    drift = rng.uniform(-.18, .18, dimensions)
    distortion = .055 * (base * np.roll(base, 1, axis=1))
    vertices = np.stack([base * (1+t*growth) + t*t*drift + np.sin(2*t)*distortion for t in times])
    points = vertices - .5
    cross = [points[..., i] * points[..., j] for i in range(dimensions) for j in range(i+1, dimensions)]
    basis = np.stack((np.ones(points.shape[:2]), *points.transpose(2, 0, 1),
                      *(points**2).transpose(2, 0, 1), *cross), axis=-1)
    weights = rng.uniform(-.36, .36, (basis.shape[-1], 2))
    weights[0] += [.52, .63]
    g, h = (basis @ weights).transpose(2, 0, 1)
    t = times[:, None]
    references = {"u": (.52 + .23*t - .08*t*t)*g, "v": (.66 - .24*t + .11*t*t)*h}
    return MeshData(mesh, {"g": g, "h": h}, references, times=times, frame_vertices=vertices)


def case(dimensions, levels):
    axes = tuple("xyz"[:dimensions])
    a, b = AMPLITUDES

    def laplacian(name):
        return " + ".join(f"D({name},{axis},{axis})" for axis in axes)

    def balance(field, source, amplitude, rate, diffusion, own_error, other_error):
        return (f"D({field},t) - {rate}*{source} - {diffusion}*"
                f"(({laplacian(field)}) - {amplitude}*({laplacian(source)}))"
                f" + .17*({own_error}) + .09*({other_error})")

    u, v = f"u - {a}*g", f"v - {b}*h"
    problem = {
        "coordinates": axes, "time_axis": "t", "input_fields": ("g", "h"), "fields": ("u", "v"),
        "equations": [balance("u", "g", a, RATES[0], .02, u, v), balance("v", "h", b, RATES[1], .017, v, u)],
        "conditions": [
            {"time": "initial", "boundary": None, "residual": [u, v], "weight": 3.},
            {"residual": [u, f"{v} + .08*(N(v) - {b}*N(h))"], "weight": 2.},
        ],
        "width": 12, "layers": 2, "graph_levels": levels, "equivariance": {},
    }
    size = 4 if dimensions == 2 else 3
    train_times = (np.array([0., .16, .43, .69, 1.]), np.array([0., .15, .39, .64, .85, 1.]))
    train = tuple(replace(trajectory(dimensions, size+i%2, 961+i, train_times[i%2]), observations=None)
                  for i in range(6))
    check_times = (np.array([0., .092, .26, .48, .75, 1.]), np.array([0., .13, .31, .55, .78, .96]))
    original = tuple(trajectory(dimensions, size+2-i, 321+i, times) for i, times in enumerate(check_times))
    rotations = [rotation(dimensions, .89), rotation(dimensions, -.98)]
    rotations[1][:, 0] *= -1
    shifts = (.26*np.arange(1, dimensions+1), -.32*np.arange(1, dimensions+1))
    transformed = tuple(replace(row, mesh=SimplexMesh(row.mesh.vertices @ matrix.T + shift, row.mesh.cells),
                                frame_vertices=row.frame_vertices @ matrix.T + shift)
                        for row, matrix, shift in zip(original, rotations, shifts))
    return problem, train, original, transformed


def fit(dimensions, levels, *, device="cpu", dtype=None, compile=None, steps=170, seed=882, accuracy_target=.08):
    problem, train, original, transformed = case(dimensions, levels)
    solver = mesh_operator_solver(**problem)
    solution = solver.fit(train, steps, validation=transformed, optimizer="lbfgs", seed=seed, device=device,
                          dtype=dtype, compile=compile, accuracy_target=accuracy_target)
    validation = solution.report["validation"]
    if not validation["target_met"] or any(row["relative_l2_error"] > accuracy_target
                                           for row in validation["fields"].values()):
        raise RuntimeError(f"held-out trajectory accuracy missed {accuracy_target:g}: {validation['fields']}")
    error = max(float(np.max(np.abs(left-right))) for left, right in
                zip(solution.predict(original), solution.predict(transformed)))
    tolerance = 2e-10 if solution.report["dtype"] == "float64" else 1e-5
    if error > tolerance:
        raise RuntimeError(f"the prediction changed by {error:.6g} under a rigid spatial motion")
    return {**solution.report, "rigid_motion_max_absolute_error": error}


def request(dimensions, levels, *, device="cpu", dtype=None, compile=None, steps=170, seed=882, accuracy_target=.08):
    problem, train, _, transformed = case(dimensions, levels)

    def payload(sample):
        result = {"mesh": {"vertices": sample.mesh.vertices.tolist(), "cells": sample.mesh.cells.tolist()},
                  "times": sample.times.tolist(), "frame_vertices": sample.frame_vertices.tolist(),
                  "inputs": {key: value.tolist() for key, value in sample.inputs.items()}}
        if sample.observations is not None:
            result["observations"] = {key: value.tolist() for key, value in sample.observations.items()}
        return result

    training = {"optimizer": "lbfgs", "steps": steps, "seed": seed, "accuracy_target": accuracy_target,
                "device": device}
    training.update({key: value for key, value in (("dtype", dtype), ("compile", compile)) if value is not None})
    checked = [payload(data) for data in transformed]
    return {"problem": problem, "train": [payload(data) for data in train], "validation": checked,
            "inputs": checked, "training": training}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimensions", choices=(2, 3), default=2, type=int)
    parser.add_argument("--levels", default=3, type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float64"))
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--steps", type=int, default=170)
    parser.add_argument("--request", action="store_true", help="emit a JSON request for the CLI and MCP")
    args = vars(parser.parse_args())
    action = request if args.pop("request") else fit
    print(json.dumps(action(**args), allow_nan=False))


if __name__ == "__main__":
    main()
