"""Learn a screened diffusion operator on variable unstructured meshes."""

import argparse
import json

import numpy as np

from nexde import MeshCondition, MeshData, SimplexMesh, mesh_operator_solver


def triangular_grid(nx, ny, jitter_seed):
    rng = np.random.default_rng(jitter_seed)
    xx, yy = np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 1, ny), indexing="ij")
    vertices = np.stack((xx, yy), axis=-1)
    vertices[1:-1, 1:-1] += rng.uniform(-.17, .17, (nx-2, ny-2, 2)) / [nx-1, ny-1]
    triangles = []
    for i in range(nx-1):
        for j in range(ny-1):
            a, b = i*ny+j, (i+1)*ny+j
            if rng.random() < .5:
                triangles.extend(((a, b, b+1), (a, b+1, a+1)))
            else:
                triangles.extend(((a, b, a+1), (b, b+1, a+1)))
    return SimplexMesh(vertices.reshape(-1, 2), triangles)


def sample(nx, ny, jitter_seed, parameters):
    mesh = triangular_grid(nx, ny, jitter_seed)
    x, y = mesh.vertices.T
    a, b, c, d, kx, ky = parameters
    pressure = a*x*(1-x) + b*y*(1-y) + c*x*y + d
    diffusivity = 1 + kx*x + ky*y
    ux, uy = a*(1-2*x) + c*y, b*(1-2*y) + c*x
    forcing = pressure - .022*(diffusivity*(-2*(a+b)) + kx*ux + ky*uy)
    prescribed = np.zeros_like(pressure)
    boundary = np.unique(mesh.boundary_facets)
    prescribed[boundary] = pressure[boundary]
    return MeshData(mesh, {"f": forcing, "k": diffusivity, "b": prescribed}, {"u": pressure})


def fit_mesh(device, dtype=None, steps=180, compile=None, graph_levels=1):
    rng = np.random.default_rng(1289)
    coefficients = rng.uniform([-.58, -.58, -.2, .02, -.16, -.16],
                               [.65, .65, .2, .32, .16, .16], (18, 6))
    train = tuple(sample(8+i%4, 8+(3*i)%5, 140+i, row) for i, row in enumerate(coefficients))
    held_out = (sample(14, 11, 281, (.3, .37, .07, .03, .09, -.11)),
                sample(13, 14, 286, (.6, -.24, -.08, .12, .04, .06)))
    solver = mesh_operator_solver(("x", "y"), ("f", "k", "b"),
                                  "u - .022*(D(k*D(u,x),x) + D(k*D(u,y),y)) - f",
                                  conditions=(MeshCondition("u-b", weight=1.),),
                                  width=12, layers=2, graph_levels=graph_levels, observation_weight=5.)
    fit = solver.fit(train, steps, device=device, dtype=dtype, compile=compile, optimizer="lbfgs",
                     seed=882, validation=held_out, accuracy_target=.085)
    if fit.report["validation"]["target_met"] is not True:
        raise RuntimeError(f"held-out pressure target missed: {fit.report['validation']['relative_l2_error']}")
    return fit.report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float64"))
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--graph-levels", type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(fit_mesh(args.device, args.dtype, args.steps, args.compile, args.graph_levels), allow_nan=False))


if __name__ == "__main__":
    main()
