"""Fit coupled diffusion equations on unstructured mesh trajectories."""

import argparse
import json

import numpy as np

from equivariant_mesh import change_frame, rotation, sample
from nexde import MeshData, mesh_operator_solver


PRESSURE = "(.35 + .18*t - .07*t**2)"
VELOCITY = "(.70 - .26*t + .10*t**2)"


def trajectory(data, times, velocity):
    time = times[:, None]
    targets = {name: (.70 - .26*time + .10*time**2)*data.inputs["f"+name[1:]] for name in velocity}
    targets["p"] = (.35 + .18*time - .07*time**2)*data.inputs["g"]
    return MeshData(data.mesh, data.inputs, targets, times=times)


def case(dimensions, levels):
    axes = tuple("xyz"[:dimensions])
    forces, velocity = tuple("f"+axis for axis in axes), tuple("u"+axis for axis in axes)

    def laplacian(name):
        return " + ".join(f"D({name},{axis},{axis})" for axis in axes)

    def divergence(names):
        return " + ".join(f"D({name},{axis})" for axis, name in zip(axes, names))

    equations = [f"D({u},t) - .02*({laplacian(u)}) + .13*D(p,{axis}) + .11*{u}"
                 f" - (-.26 + .20*t)*{f} - {VELOCITY}*(-.02*({laplacian(f)}) + .11*{f})"
                 f" - .13*{PRESSURE}*D(g,{axis})" for axis, u, f in zip(axes, velocity, forces)]
    equations.append(f"D(p,t) - .014*({laplacian('p')}) + .12*({divergence(velocity)}) + .17*p"
                     f" - (.18 - .14*t)*g - {PRESSURE}*(-.014*({laplacian('g')}) + .17*g)"
                     f" - .12*{VELOCITY}*({divergence(forces)})")
    initial = ["p - .35*g", *(f"{u} - .70*{f}" for u, f in zip(velocity, forces))]
    boundary = [f"p - {PRESSURE}*g", *(f"{u} - {VELOCITY}*{f}" for u, f in zip(velocity, forces))]
    conditions = [{"residual": initial, "name": "initial", "boundary": None, "time": "initial", "weight": 3.},
                  {"residual": boundary, "name": "boundary", "weight": 2.}]
    problem = {"coordinates": axes, "time_axis": "t", "input_fields": ("g", *forces), "fields": ("p", *velocity),
               "equations": equations, "conditions": conditions, "width": 14, "layers": 2, "graph_levels": levels,
               "equivariance": {"vector_inputs": (forces,), "vector_outputs": (velocity,)}}

    size = 4 if dimensions == 2 else 3
    train_times = (np.array([0., .18, .44, .69, 1.]), np.array([0., .16, .38, .60, .83, 1.]))
    meshes = tuple(sample(dimensions, size+i%2, 612+i) for i in range(6))
    train = tuple(MeshData(mesh.mesh, mesh.inputs, times=train_times[i%2]) for i, mesh in enumerate(meshes))
    check_times = (np.array([0., .085, .26, .47, .74, 1.]), np.array([0., .12, .29, .51, .67, .93, 1.]))
    checks = (sample(dimensions, size+2, 823), sample(dimensions, size+1, 715))
    rotations = (rotation(dimensions, .85), rotation(dimensions, -1.12))
    shifts = (np.arange(1, dimensions+1)*.4, -np.arange(1, dimensions+1)*.38)
    original = tuple(trajectory(data, times, velocity) for data, times in zip(checks, check_times))
    turned = tuple(trajectory(change_frame(data, matrix, shift, forces, velocity), times, velocity)
                   for data, times, matrix, shift in zip(checks, check_times, rotations, shifts))
    return problem, train, original, turned, rotations


def fit(dimensions, levels, *, device="cpu", dtype=None, compile=None, steps=170, seed=882, accuracy_target=.10):
    problem, train, original, turned, rotations = case(dimensions, levels)
    solver = mesh_operator_solver(**problem)
    solution = solver.fit(train, steps, validation=turned, optimizer="lbfgs", seed=seed, device=device, dtype=dtype,
                          compile=compile, accuracy_target=accuracy_target)
    if not solution.report["validation"]["target_met"]:
        error = solution.report["validation"]["relative_l2_error"]
        raise RuntimeError(f"the independent trajectory error {error:.6g} missed {accuracy_target:g}")
    difference = max(float(np.max(np.abs(actual - np.concatenate(
        (base[..., :1], base[..., 1:] @ matrix.T), axis=-1)))) for base, actual, matrix in
        zip(solution.predict(original), solution.predict(turned), rotations))
    tolerance = 1e-10 if solution.report["dtype"] == "float64" else 1e-5
    if difference > tolerance:
        raise RuntimeError(f"predictions differed by {difference:.6g} after rotating the spatial frame")
    return {**solution.report, "rigid_motion_max_absolute_error": difference}


def request(dimensions, levels, *, device="cpu", dtype=None, compile=None, steps=170, seed=882, accuracy_target=.10):
    problem, train, _, validation, _ = case(dimensions, levels)

    def payload(sample):
        result = {"mesh": {"vertices": sample.mesh.vertices.tolist(), "cells": sample.mesh.cells.tolist()},
                  "times": sample.times.tolist(), "inputs": {key: value.tolist() for key, value in sample.inputs.items()}}
        if sample.observations is not None:
            result["observations"] = {key: value.tolist() for key, value in sample.observations.items()}
        return result

    training = {"optimizer": "lbfgs", "steps": steps, "seed": seed, "accuracy_target": accuracy_target, "device": device}
    training.update({key: value for key, value in (("dtype", dtype), ("compile", compile)) if value is not None})
    checked = [payload(data) for data in validation]
    return {"problem": problem, "train": [payload(data) for data in train], "validation": checked, "inputs": checked,
            "training": training}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimensions", choices=(2, 3), default=2, type=int)
    parser.add_argument("--levels", default=3, type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float64"))
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--steps", type=int, default=170)
    parser.add_argument("--request", action="store_true", help="emit the JSON request instead of fitting")
    args = vars(parser.parse_args())
    action = request if args.pop("request") else fit
    print(json.dumps(action(**args), allow_nan=False))


if __name__ == "__main__":
    main()
