"""Learn coupled oscillatory trajectories with Fourier mixing along mesh time grids."""

import argparse
from dataclasses import replace
import json

import numpy as np

from equivariant_mesh import rotation
from moving_mesh import trajectory
from nexde import MeshData, SimplexMesh, mesh_operator_solver


PRESSURE = "(.56 + .16*sin(2*pi*t) + .035*cos(4*pi*t))"
TEMPERATURE = "(.61 + .13*cos(2*pi*t) - .04*sin(4*pi*t))"
RATES = ("(.32*pi*cos(2*pi*t) - .14*pi*sin(4*pi*t))",
         "(-.26*pi*sin(2*pi*t) - .16*pi*cos(4*pi*t))")


def _sample(dimensions, size, seed, times):
    moving = trajectory(dimensions, size, seed, times)
    g, h = (moving.inputs[name] if dimensions == 3 else moving.inputs[name][0] for name in ("g", "h"))
    t = times[:, None]
    targets = {"u": (.56 + .16*np.sin(2*np.pi*t) + .035*np.cos(4*np.pi*t))*g,
               "v": (.61 + .13*np.cos(2*np.pi*t) - .04*np.sin(4*np.pi*t))*h}
    return MeshData(moving.mesh, {"g": g, "h": h}, targets, times=times,
                    frame_vertices=moving.frame_vertices if dimensions == 3 else None)


def _time_grid(count, irregular):
    clock = np.linspace(0., 1., count)
    return clock + .062*np.sin(2*np.pi*clock) if irregular else clock


def case(dimensions, levels=3, modes=2):
    axes = tuple("xyz"[:dimensions])

    def laplacian(name):
        return " + ".join(f"D({name},{axis},{axis})" for axis in axes)

    def balance(field, input_field, amplitude, rate, diffusion, own_error, other_error):
        return (f"D({field},t) - {rate}*{input_field} - {diffusion}*"
                f"(({laplacian(field)}) - {amplitude}*({laplacian(input_field)}))"
                f" + .22*({own_error}) + .12*({other_error})")

    u, v = f"u - {PRESSURE}*g", f"v - {TEMPERATURE}*h"
    problem = {
        "coordinates": axes, "time_axis": "t", "input_fields": ("g", "h"), "fields": ("u", "v"),
        "equations": [balance("u", "g", PRESSURE, RATES[0], .018, u, v),
                      balance("v", "h", TEMPERATURE, RATES[1], .019, v, u)],
        "conditions": [{"time": "initial", "boundary": None, "residual": [u, v], "weight": 3.},
                       {"residual": [u, f"{v} + .06*(N(v) - {TEMPERATURE}*N(h))"], "weight": 2.}],
        "width": 14, "layers": 2, "graph_levels": levels, "equivariance": {}, "temporal_modes": modes,
    }
    size = 4 if dimensions == 2 else 3
    frame_counts = (15, 17) if dimensions == 2 else (11, 12)
    train = tuple(replace(_sample(dimensions, size+i%2, 712+i, _time_grid(frame_counts[i%2], dimensions == 3)),
                          observations=None) for i in range(6))
    original = tuple(_sample(dimensions, size+2-i, 961+i, _time_grid(frame_counts[i]+1, dimensions == 3))
                     for i in range(2))
    matrices = [rotation(dimensions, .66), rotation(dimensions, -.91)]
    matrices[1][:, 0] *= -1
    shift = .35*np.arange(1, dimensions+1)
    transformed = tuple(replace(row, mesh=SimplexMesh(row.mesh.vertices @ matrix.T + shift, row.mesh.cells),
                                frame_vertices=None if row.frame_vertices is None else row.frame_vertices @ matrix.T + shift)
                        for row, matrix in zip(original, matrices))
    return problem, train, original, transformed


def fit(dimensions, levels, modes, *, device="cpu", dtype=None, compile=None, steps=240, seed=882,
        accuracy_target=.10):
    problem, train, original, transformed = case(dimensions, levels, modes)
    model = mesh_operator_solver(**problem)
    solution = model.fit(train, steps, validation=transformed, accuracy_target=accuracy_target, optimizer="lbfgs",
                         seed=seed, device=device, dtype=dtype, compile=compile)
    validation = solution.report["validation"]
    if any(row["relative_l2_error"] > accuracy_target for row in validation["fields"].values()):
        raise RuntimeError(f"held-out field error exceeds {accuracy_target:g}: {validation['fields']}")
    error = max(float(np.max(np.abs(left-right))) for left, right in
                zip(solution.predict(original), solution.predict(transformed)))
    tolerance = 2e-10 if solution.report["dtype"] == "float64" else 1e-5
    if error > tolerance:
        raise RuntimeError(f"rigid-motion prediction error is {error:.6g}")
    return {**solution.report, "rigid_motion_max_absolute_error": error}


def request(dimensions, levels, modes, *, device="cpu", dtype=None, compile=None, steps=240, seed=882,
            accuracy_target=.10):
    problem, train, _, transformed = case(dimensions, levels, modes)

    def payload(sample):
        row = {"mesh": {"vertices": sample.mesh.vertices.tolist(), "cells": sample.mesh.cells.tolist()},
               "times": sample.times.tolist(), "inputs": {key: value.tolist() for key, value in sample.inputs.items()}}
        if sample.frame_vertices is not None:
            row["frame_vertices"] = sample.frame_vertices.tolist()
        if sample.observations is not None:
            row["observations"] = {key: value.tolist() for key, value in sample.observations.items()}
        return row

    training = {"optimizer": "lbfgs", "steps": steps, "seed": seed, "device": device,
                "accuracy_target": accuracy_target}
    training.update({key: value for key, value in (("dtype", dtype), ("compile", compile)) if value is not None})
    checked = [payload(data) for data in transformed]
    return {"problem": problem, "train": [payload(data) for data in train], "validation": checked,
            "inputs": checked, "training": training}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimensions", choices=(2, 3), default=2, type=int)
    parser.add_argument("--levels", default=3, type=int)
    parser.add_argument("--modes", default=2, type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float64"))
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--request", action="store_true", help="emit a JSON request for the CLI and MCP")
    args = vars(parser.parse_args())
    action = request if args.pop("request") else fit
    print(json.dumps(action(**args), allow_nan=False))


if __name__ == "__main__":
    main()
