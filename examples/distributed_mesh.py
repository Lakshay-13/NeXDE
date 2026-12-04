"""Fit an oscillatory diffusion system across local XLA devices."""

import argparse
import json

from nexde import mesh_operator_solver
from spectral_mesh import case, request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimensions", type=int, choices=(2, 3), default=2)
    parser.add_argument("--device", choices=("cpu-xla", "cuda-xla"), default="cpu-xla")
    parser.add_argument("--devices", type=int, nargs="+")
    parser.add_argument("--dtype", choices=("float32", "float64"))
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--request", action="store_true", help="emit JSON for the CLI and MCP")
    args = parser.parse_args()
    if args.request:
        payload = request(args.dimensions, 3, 2, device=args.device, dtype=args.dtype, steps=args.steps)
        if args.devices is not None:
            payload["training"]["devices"] = args.devices
        print(json.dumps(payload, allow_nan=False))
        return

    problem, train, _, held_out = case(args.dimensions)
    solver = mesh_operator_solver(**problem)
    fit = solver.fit(train, args.steps, validation=held_out, accuracy_target=.10, seed=882,
                     optimizer="lbfgs", device=args.device, devices=args.devices, dtype=args.dtype)
    errors = fit.report["validation"]["fields"]
    if any(field["relative_l2_error"] > .10 for field in errors.values()):
        raise RuntimeError(f"held-out field error exceeds 10%: {errors}")
    print(json.dumps(fit.report, allow_nan=False))


if __name__ == "__main__":
    main()
