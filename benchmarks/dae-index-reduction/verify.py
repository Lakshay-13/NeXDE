"""Check an installed high-index DAE fit on one explicit device route."""

import argparse
import json

import numpy as np

from nexde import __version__, device_info, example, solve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True)
    parser.add_argument("--dtype", choices=("float32", "float64"))
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction)
    args = parser.parse_args()
    info = device_info(args.device, dtype=args.dtype)
    if not info["available"]:
        raise RuntimeError(info["message"])
    settings = {"device": args.device, "dtype": info["dtype"]}
    if args.compile is not None:
        settings["compile"] = args.compile
    solution = solve(example("dae-index3"), **settings)
    t = np.random.default_rng(68183).uniform(.001, .799, 193)
    radius, tangent = np.cos(t), np.sin(t)
    expected = np.column_stack((radius, tangent, -tangent, radius, np.ones_like(t)))
    predicted = solution(t[:, None])
    error = np.max(np.abs(predicted - expected), axis=0)
    report = solution.report
    assert report["device"] == args.device and report["dtype"] == info["dtype"]
    assert args.compile is None or report["compile"] is args.compile
    assert report["steps"] == report["iterations"] == 400
    assert report["dae"]["constraint_differentiations"] == (2,)
    assert report["validation"]["target_met"] and error.max() < .002
    assert max(report["validation"]["interior_rms"]) < .003
    np.testing.assert_array_equal(solution([[0.]]), [[1., 0., 0., 1., 1.]])
    backend = solution.model.backend
    if backend.kind == "jax":
        platform = "gpu" if args.device.startswith("cuda") else "cpu"
        assert backend.jax_device.platform == platform
        assert all(value.devices() == {backend.jax_device} for value in solution.model.parameters)
    if backend.kind == "torch":
        device = args.device.partition(":")[0]
        assert all(value.device.type == device for value in solution.model.parameters)
    if backend.kind == "mlx":
        assert backend.gpu_kernel == ("cuda" if args.device.startswith("cuda") else "metal")
    print(json.dumps({"nexde": __version__, "device_info": info, "report": report,
                      "held_out_max_absolute_by_field": dict(zip(report["fields"], error.tolist()))},
                     allow_nan=False))


if __name__ == "__main__":
    main()
